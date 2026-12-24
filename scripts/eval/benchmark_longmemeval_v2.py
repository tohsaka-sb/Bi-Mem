"""Metered text-only Small-tier Bi-Mem pilot on official LongMemEval-V2."""
import argparse
import ast
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.eval.benchmark_recent import MeteredLLM, attach, graph_digest, read_key_stdin, write_json
from src.bimem.benchmarks.datasets import fingerprint, ordinal_time
from src.bimem.benchmarks.longmemeval_v2 import (
    CODE_REVISION, DATA_REVISION, load_selected_trajectories, select_questions, text_chunks, trajectory_text)


class V2LLM(MeteredLLM):
    def complete(self, prompt, json_mode=False, max_tokens=1800, system_prompt=None):
        prompt_hash = hashlib.sha256(prompt.encode()).hexdigest()
        for attempt in range(3):
            try:
                return super().complete(prompt, json_mode=json_mode, max_tokens=max_tokens, system_prompt=system_prompt)
            except RuntimeError:
                with self._lock:
                    record = next((r for r in reversed(self.calls) if r['prompt_sha256'] == prompt_hash), {})
                    budget_exhausted = self._next_index >= self.max_calls
                rate_limited = any(a.get('error_type') == 'RateLimitError' for a in record.get('attempts', []))
                transient = rate_limited or any(a.get('error_type') in ('APITimeoutError', 'APIConnectionError') for a in record.get('attempts', []))
                truncated = record.get('finish_reason') == 'length'
                provider_budget = any(a.get('limit_kind') == 'budget' for a in record.get('attempts', []))
                if provider_budget or budget_exhausted or attempt == 2 or not (transient or truncated):
                    raise
                # Keep every failed request in the usage ledger. This counter
                # tracks failed logical completions for swallowed-error guards.
                with self._lock:
                    self.failures -= 1
                if truncated:
                    max_tokens = min(max_tokens * 2, 16384)
                time.sleep(65 if rate_limited else 5)

    def get_completion(self, prompt, response_format=None, temperature=0):
        # A scene contains 100 trajectory notes. Keep the algorithm unchanged,
        # but allow valid complete JSON instead of cutting the scene at 1800.
        return self.complete(prompt, json_mode=True, max_tokens=8192)


def official_tools(root):
    spec = importlib.util.spec_from_file_location('lme_v2_official_metrics', root / 'evaluation/qa_eval_metrics.py')
    metrics = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(metrics)
    tree = ast.parse((root / 'evaluation/harness.py').read_text())
    prompts = next(ast.literal_eval(node.value) for node in tree.body
                   if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'DOMAIN_SYSTEM_PROMPTS' for t in node.targets))
    return metrics, prompts


def validate_note(note):
    if not isinstance(note.get('content'), str) or not note['content'].strip():
        raise ValueError('Empty trajectory note')
    if not isinstance(note.get('context', ''), str):
        raise ValueError('Invalid note context')
    for name in ('keywords', 'tags'):
        if not isinstance(note.get(name), list) or not all(isinstance(v, str) for v in note[name]):
            raise ValueError('Invalid note metadata')
    return note


NOTE_INSTRUCTIONS = (
    'Create a compact factual memory of a customized browser-agent trajectory. '
    'Keep environment-specific labels, menu options, filter names, state changes, '
    'procedures in order, exact unusual values and errors with their causes. '
    'Distinguish task goal from actions actually observed and success from failure. '
    'Never infer the human user personality. No benchmark questions or answers are provided. '
    'The first accessibility tree is complete; subsequent unified diffs transform the previous tree: '
    'minus lines disappear and plus lines appear; unchanged context remains. '
    'Return JSON with content (at most 2000 characters), context (short string), '
    'keywords (string list), tags (string list). Avoid generic advice.\n')


def make_note(trajectory, args, llm):
    path = Path(args.output) / 'trajectory_notes' / (trajectory['id'] + '.json')
    source = trajectory_text(trajectory)
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    if path.exists():
        record = json.loads(path.read_text())
        if record['projection_sha256'] != source_hash:
            raise ValueError('Cached trajectory note source changed')
        return validate_note(record['note'])
    chunks = text_chunks(source, args.chunk_chars)
    pieces = []
    for index, chunk in enumerate(chunks):
        chunk_path = path.parent / (trajectory['id'] + f'.part{index}.json')
        if chunk_path.exists():
            record = json.loads(chunk_path.read_text())
            if record['source_sha256'] != hashlib.sha256(chunk.encode()).hexdigest():
                raise ValueError('Cached note chunk source changed')
            piece = validate_note(record['note'])
        else:
            prompt = NOTE_INSTRUCTIONS + f'Trajectory {trajectory["id"]}; contiguous text part {index + 1}/{len(chunks)}.\n' + chunk
            piece = validate_note(json.loads(llm.complete(prompt, json_mode=True, max_tokens=8192)))
            write_json(chunk_path, {'source_sha256': hashlib.sha256(chunk.encode()).hexdigest(), 'note': piece})
        pieces.append(piece)
    if len(pieces) == 1:
        note = pieces[0]
    else:
        prompt = NOTE_INSTRUCTIONS + 'Merge these ordered partial notes for ONE trajectory, retaining specific facts.\n' + json.dumps(pieces, ensure_ascii=False)
        note = validate_note(json.loads(llm.complete(prompt, json_mode=True, max_tokens=8192)))
    write_json(path, {'trajectory_id': trajectory['id'], 'projection_sha256': source_hash,
                     'source_text_chars': len(source), 'source_states': len(trajectory['states']),
                     'chunk_count': len(chunks), 'note': note})
    print(json.dumps({'stage': 'trajectory_note', 'id': trajectory['id'], 'domain': trajectory['domain'],
                      'source_chars': len(source), 'parts': len(chunks), 'note_chars': len(note['content'])}), flush=True)
    return note


def score(question, response, llm, metrics):
    parsed = metrics.extract_boxed_answer(response)
    name = question['eval_function'].split('|')[0]
    judge = None
    if name == 'llm_abstention_checker':
        messages = metrics._build_abstention_judge_messages(
            question_text=question['question'], reference_answer=question['answer'],
            model_full_response=response, model_final_answer=parsed)
        judge = json.loads(llm.complete(messages[1]['content'], system_prompt=messages[0]['content'],
                                       json_mode=True, max_tokens=600))
        if type(judge.get('label')) is not int or judge['label'] not in (0, 1):
            raise ValueError('Invalid official-rubric judge label')
        correct = bool(judge['label'])
    elif name in ('norm_phrase_set_match', 'norm_phrase_set_match_ordered', 'mc_choice_match', 'mc_choice_set_match'):
        correct = bool(metrics.eval_from_spec(question['eval_function'], parsed, question['answer']))
    else:
        raise ValueError('Unsupported eval function in text-only pilot: ' + name)
    return {'parsed_answer': parsed, 'correct': correct, 'is_unknown': metrics.is_unknown(parsed), 'judge': judge}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', default='data/benchmarks/longmemeval-v2')
    parser.add_argument('--official-code', default='/tmp/bimem-longmemeval-v2')
    parser.add_argument('--output', default='output/benchmarks/2026-10-27-longmemeval-v2')
    parser.add_argument('--embedding-model', default='data/benchmarks/models/MiniLM')
    parser.add_argument('--model', default='deepseek-v4-flash-ascend')
    parser.add_argument('--per-type', type=int, default=2)
    parser.add_argument('--chunk-chars', type=int, default=120000)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--max-api-calls', type=int, default=1200)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--reuse-notes-from', help='Import verified notes/accounting from a stopped preprocessing run into a fresh output')
    parser.add_argument('--reuse-run-state', action='store_true', help='Also retain completed checkpoints, predictions and auxiliary ledgers from that run')
    parser.add_argument('--request-timeout', type=float, default=300)
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.reuse_run_state and not args.reuse_notes_from:
        parser.error('--reuse-run-state requires --reuse-notes-from')
    if args.key_stdin:
        read_key_stdin()
    root, data, official = Path(args.output), Path(args.data_root), Path(args.official_code)
    if (root / 'manifest.json').exists() and not args.resume:
        raise ValueError('Use --resume or choose a fresh output')
    root.mkdir(parents=True, exist_ok=True)
    questions = select_questions(data, args.per_type)
    haystacks = json.loads((data / 'haystacks/lme_v2_small.json').read_text())
    by_domain = {d: [q for q in questions if q['domain'] == d] for d in ('web', 'enterprise')}
    for domain, group in by_domain.items():
        if not all(haystacks[q['id']] == haystacks[group[0]['id']] for q in group):
            raise ValueError('Shared-domain haystack assumption violated')
    ids = {tid for q in questions for tid in haystacks[q['id']]}
    trajectories = load_selected_trajectories(data / 'trajectories.jsonl', ids)
    for domain, group in by_domain.items():
        if any(trajectories[tid]['domain'] != domain for tid in haystacks[group[0]['id']]):
            raise ValueError('Cross-domain haystack contamination')
    actual_code_revision = subprocess.check_output(['git', '-C', str(official), 'rev-parse', 'HEAD'], text=True).strip()
    if actual_code_revision != CODE_REVISION:
        raise ValueError('Official code revision differs from reviewed version')
    source_files = [Path('scripts/eval/benchmark_longmemeval_v2.py'), Path('scripts/eval/benchmark_recent.py'),
                    Path('src/bimem/benchmarks/longmemeval_v2.py'), *Path('src/bimem/core').glob('*.py')]
    hashes = {}
    for source in source_files:
        dest = root / 'source_snapshot' / source
        if args.resume and dest.exists() and fingerprint(dest) != fingerprint(source):
            raise ValueError('Resume requires the same source code')
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        hashes[str(source)] = fingerprint(source)
    for name in ['evaluation/qa_eval_metrics.py', 'evaluation/harness.py', 'README.md']:
        dest = root / 'official_snapshot' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(official / name, dest)
    manifest = {'benchmark': 'LongMemEval-V2', 'tier': 'small', 'scope': 'stratified text-only pilot',
                'dataset_revision': DATA_REVISION, 'official_code_revision': CODE_REVISION,
                'data_hashes': {str(p.relative_to(data)): fingerprint(p) for p in
                                [data / 'questions.jsonl', data / 'trajectories.jsonl', data / 'haystacks/lme_v2_small.json']},
                'question_ids': [q['id'] for q in questions], 'question_count': len(questions),
                'trajectories_per_domain': {d: len(haystacks[g[0]['id']]) for d, g in by_domain.items()},
                'model': args.model, 'embedding_model': args.embedding_model, 'source_hashes': hashes,
                'request_timeout_seconds': args.request_timeout,
                'output_token_budgets': {'trajectory_note': 8192, 'core_summary': 8192, 'answer': 1600, 'judge': 600},
                'retry_policy': {'max_attempts': 3, 'retry_timeout_connection_and_truncation': True,
                                 'retry_terminal_rate_limit': True, 'truncated_output_retry_cap': 16384},
                'note_workers': args.workers,
                'recovery_parent': args.reuse_notes_from,
                'reuse_run_state': args.reuse_run_state,
                'repository_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'projection': 'All textual states/actions/thoughts; successive accessibility trees encoded as unified diffs. No screenshot content.',
                'fact_unit': 'One LLM trajectory note; structured metadata from that same note-generation call.',
                'notes_max_requested_chars': 2000, 'source_chunk_chars': args.chunk_chars,
                'retrieval_k': 10, 'fact_limit': 1000, 'unmatched_threshold': 100,
                'memory_context_limit': '24000 cl100k_base tokens; deterministic prefix truncation with counts logged',
                'protocol_changes': ['DeepSeek reader and flawed-premise judge instead of official fixed reader/judge',
                                     'text only; image-based gotchas excluded', 'lossy LLM trajectory-note input adapter',
                                     'no leaderboard latency/LAFS comparison; API queue included in elapsed'],
                'credentials_saved': False}
    if args.resume:
        old = json.loads((root / 'manifest.json').read_text())
        if old != manifest:
            raise ValueError('Resume configuration changed')
    write_json(root / 'manifest.json', manifest)
    previous = [json.loads(x) for x in (root / 'api_calls.jsonl').read_text().splitlines()] if args.resume else []
    if args.reuse_notes_from and not args.resume:
        parent = Path(args.reuse_notes_from)
        old = json.loads((parent / 'manifest.json').read_text())
        for key in ('dataset_revision', 'official_code_revision', 'data_hashes', 'question_ids', 'model', 'source_chunk_chars'):
            if old[key] != manifest[key]:
                raise ValueError('Imported notes have incompatible settings')
        transport_sources = {'scripts/eval/benchmark_longmemeval_v2.py', 'scripts/eval/benchmark_recent.py'}
        for key in hashes:
            if key not in transport_sources and old['source_hashes'][key] != hashes[key]:
                raise ValueError('Imported notes require identical adapter/core code')
        shutil.copytree(parent / 'trajectory_notes', root / 'trajectory_notes', dirs_exist_ok=True)
        previous = [json.loads(x) for x in (parent / 'api_calls.jsonl').read_text().splitlines()]
        copied_checkpoints, copied_predictions = [], 0
        if args.reuse_run_state:
            for domain in ('web', 'enterprise'):
                source = parent / domain / 'memory.pkl'
                if source.exists():
                    target = root / domain / 'memory.pkl'
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(source, target)
                    copied_checkpoints.append(domain)
            source = parent / 'predictions.json'
            if source.exists():
                predictions = json.loads(source.read_text())
                if any(r['question_id'] not in manifest['question_ids'] or r['condition'] not in ('bimem', 'no_memory') for r in predictions):
                    raise ValueError('Imported predictions do not match selected conditions')
                if len({(r['question_id'], r['condition']) for r in predictions}) != len(predictions):
                    raise ValueError('Imported predictions contain duplicates')
                write_json(root / 'predictions.json', predictions)
                copied_predictions = len(predictions)
            for source in parent.iterdir():
                if source.is_dir() and (source.name == 'enterprise_prefetch' or source.name.startswith('chunk_prefetch')):
                    shutil.copytree(source, root / source.name, dirs_exist_ok=True)
            for name in ('environment.json', 'embedding_model_hashes.json', 'memory_integrity.json',
                         'embedding_input_audit.json', 'case_diagnosis_web.json'):
                if (parent / name).exists():
                    shutil.copyfile(parent / name, root / name)
            for pattern in ('api_probe*.json', 'resumption*.json'):
                for source in parent.glob(pattern):
                    shutil.copyfile(source, root / source.name)
        write_json(root / 'recovery.json', {'parent': str(parent), 'imported_api_records': len(previous),
                                         'copied_checkpoints': copied_checkpoints, 'copied_predictions': copied_predictions,
                                         'transport_source_updates': {name: {'old': old['source_hashes'][name], 'new': hashes[name]}
                                                                      for name in transport_sources if old['source_hashes'][name] != hashes[name]},
                                         'reason': 'Transport recovery; preserve model, prompts, source chunks, core algorithms and completed evaluation records.'})
    llm = V2LLM(args.model, root / 'api_calls.jsonl', args.max_api_calls, previous)
    llm.client = llm.client.with_options(timeout=args.request_timeout)
    metrics, systems = official_tools(official)
    rows = json.loads((root / 'predictions.json').read_text()) if (root / 'predictions.json').exists() else []
    done = {(r['question_id'], r['condition']) for r in rows}
    stats, restore, started = {}, {}, time.monotonic()
    try:
        import tiktoken
        from src.bimem.core.memory_layer import AgenticMemorySystem
        encoder = tiktoken.get_encoding('cl100k_base')
        for domain, group in by_domain.items():
            order = haystacks[group[0]['id']]
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                notes = list(pool.map(lambda tid: make_note(trajectories[tid], args, llm), order))
            checkpoint = root / domain / 'memory.pkl'
            memory = attach(AgenticMemorySystem(model_name=args.embedding_model, llm_model=args.model,
                                               storage_path=checkpoint), llm, stats)
            for i, (tid, note) in enumerate(zip(order, notes)):
                if i < memory.turn_count:
                    continue
                original_analysis = memory._analyze_content
                # The adapter LLM already returned the same structured metadata.
                # Preserve the normal graph/maintenance path without billing a
                # second metadata-only call over its own generated note.
                memory._analyze_content = lambda content, metadata=note: metadata
                try:
                    failures = llm.failures
                    memory.add_note(f"Trajectory {tid}\n{note['content']}", time=ordinal_time(i))
                    if failures != llm.failures:
                        raise RuntimeError('Model failure swallowed during maintenance')
                finally:
                    memory._analyze_content = original_analysis
                if (i + 1) % 20 == 0:
                    print(json.dumps({'stage': 'ingest', 'domain': domain, 'done': i + 1, 'pool': len(memory.unmatched_node_ids)}), flush=True)
            before = graph_digest(memory.graph)
            memory = attach(AgenticMemorySystem(model_name=args.embedding_model, llm_model=args.model,
                                               storage_path=checkpoint), llm, stats)
            restore[domain] = before == graph_digest(memory.graph)
            if not restore[domain]:
                raise AssertionError('Persist/reload changed graph')
            before = graph_digest(memory.graph)
            for question in group:
                # Retrieval receives only the public question, never its type,
                # answer or eval_function. The graph is shared within domain.
                context, node_ids = memory.find_related_memories(question['question'], k=10, strategy='graph_traversal')
                context_tokens = encoder.encode(context)
                if len(context_tokens) > 24000:
                    context = encoder.decode(context_tokens[:24000])
                for condition, evidence in [('bimem', context), ('no_memory', '')]:
                    if (question['id'], condition) in done:
                        continue
                    prompt = '### Memory context:\n' + (evidence or '(empty)') + '\n\n### Question to answer:\n' + question['question']
                    response = llm.complete(prompt, system_prompt=systems[domain], max_tokens=1600)
                    record = {'question_id': question['id'], 'domain': domain, 'question_type': question['question_type'],
                              'question': question['question'], 'gold_answer': question['answer'],
                              'eval_function': question['eval_function'], 'condition': condition,
                              'response': response, 'context': evidence,
                              'context_tokens_before_limit': len(context_tokens) if condition == 'bimem' else 0,
                              'context_tokens_after_limit': len(encoder.encode(evidence)),
                              'retrieved_node_ids': node_ids if condition == 'bimem' else [],
                              **score(question, response, llm, metrics)}
                    rows.append(record)
                    done.add((question['id'], condition))
                    write_json(root / 'predictions.json', rows)
                    print(json.dumps({'stage': 'score', 'domain': domain, 'question': question['id'],
                                      'condition': condition, 'correct': record['correct']}), flush=True)
            if graph_digest(memory.graph) != before:
                raise AssertionError('QA mutated stored memory')
        summary = {'status': 'completed', 'n_questions': len(questions), 'conditions': {}, 'restore_checks': restore,
                   'api_calls': len(llm.calls), 'operations': stats, 'elapsed_seconds': time.monotonic() - started,
                   'usage': {k: sum((c.get('usage') or {}).get(k, 0) for c in llm.calls)
                             for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}}
        for condition in ('bimem', 'no_memory'):
            subset = [r for r in rows if r['condition'] == condition]
            summary['conditions'][condition] = {'correct': sum(r['correct'] for r in subset), 'n': len(subset),
                                               'accuracy': sum(r['correct'] for r in subset) / len(subset),
                                               'unknown': sum(r['is_unknown'] for r in subset), 'by_domain': {}, 'by_type': {}}
            for field, destination in [('domain', 'by_domain'), ('question_type', 'by_type')]:
                for value in sorted({r[field] for r in subset}):
                    group = [r for r in subset if r[field] == value]
                    summary['conditions'][condition][destination][value] = {'n': len(group), 'correct': sum(r['correct'] for r in group)}
        write_json(root / 'summary.json', summary)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as error:
        write_json(root / 'failure.json', {'error_type': type(error).__name__, 'api_calls': len(llm.calls),
                                         'completed_predictions': len(rows)})
        raise


if __name__ == '__main__':
    main()
