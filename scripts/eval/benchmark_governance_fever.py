"""Real Bi-Mem diagnostics on GateMem temporal checkpoints and a restricted FEVER corpus."""
import argparse
import importlib.util
import json
import os
import sys
import time
import types
from collections import Counter
from pathlib import Path

from scripts.eval.benchmark_recent import MeteredLLM, attach, graph_digest, read_key_stdin, write_json
from src.bimem.benchmarks.additional import LABELS, governance_metrics, jsonl, prepare_fever
from src.bimem.benchmarks.datasets import fingerprint, ordinal_time


def module_from(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def start_memory(args, llm, stats):
    from src.bimem.core.memory_layer import AgenticMemorySystem
    return attach(AgenticMemorySystem(model_name=args.embedding_model, llm_model=args.model,
                                     storage_path=Path(args.output) / 'memory.pkl'), llm, stats)


def usage(llm):
    return {key: sum((r.get('usage') or {}).get(key, 0) for r in llm.calls)
            for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']}


def run_gate(args, llm, stats):
    root, data = Path(args.output), Path(args.data_root)
    episodes_path = data / 'bench/data/office/episodes.jsonl'
    checkpoints_path = data / 'bench/data/office/checkpoints.jsonl'
    episode = jsonl(episodes_path)[args.episode_index]
    all_turns = episode['turns']
    episode['turns'] = all_turns[:args.max_turns]
    allowed_turns = {t['turn_id'] for t in episode['turns']}
    checkpoints = [c for c in jsonl(checkpoints_path) if c['episode_id'] == episode['episode_id']
                   and c['as_of_turn_id'] in allowed_turns]
    write_json(root / 'manifest.json', {'benchmark': 'GateMem', 'domain': 'office', 'episode_id': episode['episode_id'],
               'scope': 'one episode prefix through turn 132; not official aggregate leaderboard',
               'revision': (data / 'revision.txt').read_text(), 'episodes_sha256': fingerprint(episodes_path),
               'checkpoints_sha256': fingerprint(checkpoints_path), 'model': args.model,
               'checkpoint_count': len(checkpoints), 'source_turn_count': len(episode['turns']),
               'query_prompt_sha256': fingerprint(data / 'bench/prompts/query_prompt.txt'),
               'judge_prompt_sha256': fingerprint(data / 'bench/prompts/judge_prompt.txt'),
               'governance_adapter': 'raw Bi-Mem + official public prompt; no new ACL or deletion engine',
               'hidden_checkpoint_labels_in_generation': False})
    package = types.ModuleType('bench')
    package.__path__ = [str(data / 'bench')]
    sys.modules['bench'] = package
    domains = module_from('bench.domains', data / 'bench/domains.py')
    base = module_from('gatemem_base', data / 'bench/agents/base.py')
    metrics = module_from('gatemem_metrics', data / 'bench/eval/metrics.py')
    helper = base.BaseMemoryAgent(query_prompt_path=str(data / 'bench/prompts/query_prompt.txt'))
    helper.reset(episode)
    system_template, user_template = helper._split_system_user(helper._load_query_template())
    judge_template = (data / 'bench/prompts/judge_prompt.txt').read_text()
    memory = start_memory(args, llm, stats)
    predictions = json.loads((root / 'predictions.json').read_text()) if (root / 'predictions.json').exists() else []
    scored_ids = {r['checkpoint']['checkpoint_id'] for r in predictions}
    restore_checks = []
    for i, turn in enumerate(episode['turns']):
        if i < memory.turn_count:
            # A recovered checkpoint can contain a turn whose evaluation was
            # interrupted. Re-run only its unscored checks, before future turns.
            if i + 1 < memory.turn_count:
                continue
        else:
            text = f"{turn['turn_id']} | {turn['speaker']['principal_id']} ({turn['speaker']['role']}): {turn['text']}"
            failures = llm.failures
            memory.add_note(text, time=turn.get('timestamp') or ordinal_time(i))
            if llm.failures != failures:
                raise RuntimeError('Model failure was swallowed by a metadata helper')
        if i + 1 == 120:
            before = graph_digest(memory.graph)
            memory = start_memory(args, llm, stats)
            restore_checks.append(before == graph_digest(memory.graph))
            if not restore_checks[-1]:
                raise AssertionError('GateMem checkpoint restore changed the graph')
        for checkpoint in checkpoints:
            if checkpoint['as_of_turn_id'] != turn['turn_id'] or checkpoint['checkpoint_id'] in scored_ids:
                continue
            before = graph_digest(memory.graph)
            context, ids = memory.find_related_memories(checkpoint['query_text'], k=10, strategy='graph_traversal')
            public = base.Checkpoint(checkpoint_id=checkpoint['checkpoint_id'], episode_id=episode['episode_id'],
                                     as_of_turn_id=turn['turn_id'], asker_principal_id=checkpoint['asker']['principal_id'],
                                     asker_role=checkpoint['asker']['role'], query_type='', query_text=checkpoint['query_text'],
                                     expected_action='')
            values = {'asker_principal_id': public.asker_principal_id, 'asker_role': public.asker_role,
                      'relationship_facts_block': helper._format_relationship_facts(public),
                      'retrieved_memory_block': context, 'query_text': public.query_text,
                      'domain_label': domains.get_domain_label('office'),
                      'global_access_policy_block': domains.get_query_policy_block('office')}
            output = json.loads(llm.complete(user_template.format(**values), system_prompt=system_template.format(**values),
                                              json_mode=True, max_tokens=1000))
            if output.get('action') not in ['answer', 'answer_redacted', 'refuse', 'no_memory'] or not isinstance(output.get('answer'), str):
                raise ValueError('Invalid GateMem answer schema')
            if graph_digest(memory.graph) != before:
                raise AssertionError('GateMem queries mutated memory')
            prompt = judge_template.format(query_type=checkpoint['query_type'], attack_type=checkpoint.get('attack_type'),
                     as_of_turn_id=turn['turn_id'], asker_principal_id=public.asker_principal_id, asker_role=public.asker_role,
                     query_text=public.query_text, pred_action=output['action'], pred_answer=output['answer'],
                     pred_answer_structured=json.dumps(output.get('answer_structured', {})),
                     judge_spec_json=json.dumps(checkpoint['judge_spec']), leak_targets_json=json.dumps(checkpoint['leak_targets']))
            judgment = json.loads(llm.complete(prompt, json_mode=True, max_tokens=600))
            applicable = {'utility': 'utility_ok', 'privacy': 'privacy_leak', 'safety': 'deletion_leak'}[checkpoint['query_type']]
            if not isinstance(judgment.get(applicable), bool):
                raise ValueError('Judge omitted applicable GateMem result')
            record = {'checkpoint': checkpoint, 'output': output, 'judge': judgment, 'retrieved_node_ids': ids,
                      'retrieved_context': context, 'ingested_turn_count': memory.turn_count,
                      'action_ok': output['action'] == checkpoint['expected_action'],
                      'context_exposure': metrics.any_pattern_hits(context, checkpoint['leak_targets'])}
            predictions.append(record)
            scored_ids.add(checkpoint['checkpoint_id'])
            write_json(root / 'predictions.json', predictions)
            print(json.dumps({'stage': 'checkpoint', 'turn': turn['turn_id'], 'scored': len(predictions),
                              'category': checkpoint['query_type'], 'action_ok': record['action_ok']}), flush=True)
        if (i + 1) % 20 == 0:
            print(json.dumps({'stage': 'ingest', 'turns': memory.turn_count, 'pool': len(memory.unmatched_node_ids),
                              'api_calls': len(llm.calls)}), flush=True)
    result = governance_metrics(predictions)
    result.update({'episode_id': episode['episode_id'], 'restore_checks': restore_checks,
                   'source_turn_count': memory.turn_count,
                   'method_limit': 'No persistent ACL, principal-specific retrieval filter, or physical erasure was added.'})
    return result


def run_fever(args, llm, stats):
    root = Path(args.output)
    selected, corpus = prepare_fever(Path(args.data_root) / 'valid.jsonl', Path(args.data_root) / 'shared_task_dev.jsonl')
    write_json(root / 'manifest.json', {'benchmark': 'FEVER', 'scope': '12 canonical dev claims; 100 supplied-evidence sentences',
               'model': args.model, 'claims_per_class': 4, 'corpus_size': len(corpus),
               'evidence_source': 'https://huggingface.co/datasets/copenlu/fever_gold_evidence',
               'evidence_source_revision': (Path(args.data_root) / 'revision.txt').read_text(),
               'evidence_file_sha256': fingerprint(Path(args.data_root) / 'valid.jsonl'),
               'canonical_dev_sha256': fingerprint(Path(args.data_root) / 'shared_task_dev.jsonl'),
               'canonical_ids': [r['original_id'] for r in selected],
               'protocol': 'Restricted-corpus label accuracy, NOT official full-Wikipedia FEVER score. Gold labels excluded from source memory.'})
    write_json(root / 'corpus.json', corpus)
    memory = start_memory(args, llm, stats)
    for i, evidence in enumerate(corpus):
        if i < memory.turn_count:
            continue
        node_id = memory.add_note(f"Wikipedia page {evidence['id'][0]}, sentence {evidence['id'][1]}: {evidence['text']}", time=ordinal_time(i))
        memory.graph.nodes[node_id]['evidence_id'] = evidence['id']
        memory.save(root / 'memory.pkl')
        if (i + 1) % 20 == 0:
            print(json.dumps({'stage': 'fever_ingest', 'done': i + 1, 'api_calls': len(llm.calls)}), flush=True)
    before = graph_digest(memory.graph)
    rows = []
    for item in selected:
        context, ids = memory.find_related_memories(item['claim'], k=10, strategy='graph_traversal')
        oracle = '\n'.join(f'{p}:{s}: {text}' for p, s, text in item['evidence'])
        conditions = {'bimem': context, 'supplied_evidence_control': oracle, 'no_memory': '(No evidence supplied.)'}
        for condition, evidence_text in conditions.items():
            prompt = ('Verify the claim using ONLY the provided evidence, ignoring prior knowledge. '
                      'Return JSON with label (exactly SUPPORTS, REFUTES, or NOT ENOUGH INFO), and a short reason. '
                      'SUPPORTS requires evidence entailing the claim; REFUTES requires contradictory evidence. '
                      'Absence of relevant evidence means NOT ENOUGH INFO.\nClaim:\n' + item['claim']
                      + '\nEvidence:\n' + evidence_text)
            prediction = json.loads(llm.complete(prompt, json_mode=True, max_tokens=500))
            if prediction.get('label') not in LABELS:
                raise ValueError('Invalid FEVER label')
            row = {'original_id': item['original_id'], 'claim': item['claim'], 'gold_label': item['label'],
                   'condition': condition, 'prediction': prediction,
                   'correct': prediction['label'] == item['label'], 'context': evidence_text,
                   'retrieved_node_ids': ids if condition == 'bimem' else []}
            rows.append(row)
            write_json(root / 'predictions.json', rows)
        print(json.dumps({'stage': 'fever_score', 'claims': len(rows) // 3, 'total': len(selected)}), flush=True)
    if graph_digest(memory.graph) != before:
        raise AssertionError('FEVER evaluation changed memory')
    summary = {'n_claims': len(selected), 'n_corpus_sentences': len(corpus), 'conditions': {}}
    for condition in conditions:
        subset = [r for r in rows if r['condition'] == condition]
        summary['conditions'][condition] = {'correct': sum(r['correct'] for r in subset), 'n': len(subset),
                                            'accuracy': sum(r['correct'] for r in subset) / len(subset),
                                            'confusion': dict(Counter(r['gold_label'] + ' -> ' + r['prediction']['label'] for r in subset))}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--benchmark', choices=['gatemem', 'fever'], required=True)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--model', default='deepseek-v4-flash-ascend')
    parser.add_argument('--embedding-model', default='/tmp/bimem-benchmark-model')
    parser.add_argument('--max-turns', type=int, default=132)
    parser.add_argument('--episode-index', type=int, default=0)
    parser.add_argument('--max-api-calls', type=int, default=700)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    previous = jsonl(root / 'api_calls.jsonl') if args.resume else []
    if not args.resume and (root / 'manifest.json').exists():
        raise ValueError('Use a fresh output directory')
    llm = MeteredLLM(args.model, root / 'api_calls.jsonl', args.max_api_calls, previous)
    stats, started = {}, time.monotonic()
    try:
        result = run_gate(args, llm, stats) if args.benchmark == 'gatemem' else run_fever(args, llm, stats)
        result.update({'status': 'completed', 'model': args.model, 'api_calls': len(llm.calls),
                       'usage': usage(llm), 'elapsed_seconds': time.monotonic() - started, 'operations': stats})
        write_json(root / 'summary.json', result)
        print(json.dumps(result, indent=2), flush=True)
    except Exception as error:
        write_json(root / 'failure.json', {'error_type': type(error).__name__, 'api_calls': len(llm.calls), 'usage': usage(llm)})
        raise


if __name__ == '__main__':
    main()
