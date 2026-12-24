"""Small, metered real-model evaluation on official AMA-Bench / PerMemBench data."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import threading
import sys
import fcntl
import getpass
from pathlib import Path

from src.bimem.benchmarks.datasets import load_ama, load_permem


def write_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def graph_digest(graph):
    data = {'metadata': graph.graph,
            'nodes': sorted((str(n), attrs) for n, attrs in graph.nodes(data=True)),
            'edges': sorted((str(a), str(b), attrs) for a, b, attrs in graph.edges(data=True))}
    return hashlib.sha256(json.dumps(data, sort_keys=True, default=str).encode()).hexdigest()


def _ustc_rate_slot(cooldown=0):
    """Share a conservative 20-request/minute limiter across local processes.

    The file contains only scheduling timestamps, never credentials or hashes of
    credentials. Requests are serialized by arrival, not by model completion.
    """
    path = Path('/tmp/bimem-ustc-request-schedule.json')
    while True:
        with path.open('a+') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            stream.seek(0)
            try:
                state = json.load(stream)
            except (ValueError, OSError):
                state = {'next': 0}
            now = time.time()
            if cooldown:
                state['next'] = max(state.get('next', 0), now + cooldown)
                stream.seek(0)
                stream.truncate()
                json.dump(state, stream)
                stream.flush()
                return
            wait = state.get('next', 0) - now
            if wait <= 0:
                stream.seek(0)
                stream.truncate()
                json.dump({'next': now + 3.4}, stream)
                stream.flush()
                return
        time.sleep(min(wait, 30))


def api_limit_kind(error):
    """Classify provider failures without storing their potentially sensitive body."""
    body = getattr(error, 'body', None)
    if isinstance(body, dict):
        payload = body.get('error', body)
        message = payload.get('message', '') if isinstance(payload, dict) else str(payload)
    elif isinstance(body, str):
        message = body
    else:
        message = ''
    message = message.lower()
    if 'exceededbudget' in message or ('budget' in message and ('exceed' in message or 'over ' in message)):
        return 'budget'
    if 'tpm' in message or 'tokens per minute' in message or 'tokens/minute' in message:
        return 'tokens_per_minute'
    if 'rpm' in message or 'requests per minute' in message or 'requests/minute' in message:
        return 'requests_per_minute'
    if 'concurrent' in message:
        return 'concurrency'
    return 'unknown'


class MeteredLLM:
    def __init__(self, model, path, max_calls, previous_calls=None):
        from openai import OpenAI
        self.client = OpenAI(api_key=os.environ.get('BIMEM_EVAL_API_KEY') or os.environ.get('OPENAI_API_KEY'),
                             base_url=os.environ.get('BIMEM_EVAL_API_BASE') or os.environ.get('OPENAI_API_BASE') or os.environ.get('OPENAI_BASE_URL'),
                             timeout=120, max_retries=0)
        self._lock = threading.Lock()
        self.model, self.path, self.max_calls = model, Path(path), max_calls
        self.calls = list(previous_calls or [])
        self.failures = sum('error_type' in record for record in self.calls)
        self._next_index = len(self.calls)
        if self.calls:
            self.path.write_text(''.join(json.dumps(record) + '\n' for record in self.calls))

    def complete(self, prompt, json_mode=False, max_tokens=1800, system_prompt=None):
        with self._lock:
            if self._next_index >= self.max_calls:
                self.failures += 1
                raise RuntimeError('Configured API request limit reached')
            call_index = self._next_index
            self._next_index += 1
        started = time.monotonic()
        record = {'index': call_index, 'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                  'prompt_prefix': prompt[:60], 'model': self.model}
        try:
            messages = ([{'role': 'system', 'content': system_prompt}] if system_prompt else []) + [{'role': 'user', 'content': prompt}]
            if system_prompt:
                record['system_prompt_sha256'] = hashlib.sha256(system_prompt.encode()).hexdigest()
            kwargs = {'model': self.model, 'messages': messages,
                      'temperature': 0, 'max_tokens': max_tokens}
            if self.model.startswith('deepseek'):
                kwargs['extra_body'] = {'thinking': {'type': 'disabled'}}
                kwargs['max_tokens'] = max(128, max_tokens)
            if json_mode:
                kwargs['response_format'] = {'type': 'json_object'}
            ustc = str(self.client.base_url).startswith('https://api.llm.ustc.edu.cn/')
            record['attempts'] = []
            for attempt in range(3):
                if ustc:
                    _ustc_rate_slot()
                try:
                    response = self.client.chat.completions.create(**kwargs)
                    record['attempts'].append({'status': 'ok'})
                    break
                except Exception as error:
                    status = getattr(error, 'status_code', None)
                    limit_kind = api_limit_kind(error) if status == 429 else None
                    entry = {'error_type': type(error).__name__, 'status_code': status}
                    if limit_kind is not None:
                        entry['limit_kind'] = limit_kind
                    record['attempts'].append(entry)
                    if limit_kind == 'budget':
                        raise RuntimeError('Provider API budget exhausted') from None
                    if attempt < 2 and (status == 429 or (status and status >= 500)):
                        if ustc:
                            _ustc_rate_slot(cooldown=65 if status == 429 else 10)
                        else:
                            time.sleep(10)
                        continue
                    raise RuntimeError(f'API request failed ({type(error).__name__}, status={status})') from None
            record['usage'] = response.usage.model_dump() if response.usage else None
            record['response_model'] = response.model
            record['finish_reason'] = response.choices[0].finish_reason
            if record['finish_reason'] == 'length':
                raise RuntimeError('Model response truncated')
            content = response.choices[0].message.content or ''
            if os.environ.get('BIMEM_EVAL_SAVE_RESPONSES') == '1':
                record['response_text'] = content
            return content
        except Exception as error:
            with self._lock:
                self.failures += 1
            record['error_type'] = type(error).__name__
            record['status_code'] = getattr(error, 'status_code', None)
            raise RuntimeError(f'Model call failed ({type(error).__name__})') from None
        finally:
            record['seconds'] = time.monotonic() - started
            with self._lock:
                self.calls.append(record)
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(record) + '\n')

    def get_completion(self, prompt, response_format=None, temperature=0):
        return self.complete(prompt, json_mode=True)


def attach(memory, llm, stats):
    memory.llm_controller.llm = llm
    memory.scene_manager.llm = llm
    memory.persona_manager.llm = llm
    for name in ('build_scene', 'update_scene', 'compress_facts'):
        original = getattr(memory.scene_manager, name)
        def count(*args, _original=original, _name=name, **kwargs):
            result = _original(*args, **kwargs)
            stats[_name] = stats.get(_name, 0) + 1
            return result
        setattr(memory.scene_manager, name, count)
    return memory


def judge(llm, prompt):
    value = llm.complete(prompt, max_tokens=8).strip().upper().rstrip('.')
    if value not in ('YES', 'NO'):
        raise ValueError('Judge returned a non-binary answer')
    return int(value == 'YES')


def run(args):
    case = (load_ama(args.dataset, args.case_id or '0', args.max_checks) if args.benchmark == 'ama'
            else load_permem(args.dataset, args.case_id, args.max_sessions, args.max_checks))
    if not case.checks:
        raise ValueError('No eligible evaluation checks')
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise ValueError('Choose a fresh output directory to prevent mixing runs')
    parent_summary, previous_calls = {}, []
    checkpoint = root / 'memory.pkl'
    if args.resume_from:
        parent = Path(args.resume_from)
        if parent.resolve() == root.resolve():
            raise ValueError('Resume into a new output directory; preserve the failed attempt')
        previous = json.loads((parent / 'manifest.json').read_text())
        parent_summary = json.loads((parent / 'summary.json').read_text())
        if parent_summary['status'] != 'failed' or parent_summary.get('completed_checks', 0):
            raise ValueError('Resume currently supports failed ingestion before evaluation only')
        expected = {'benchmark': case.benchmark, 'case_id': case.case_id, 'model': args.model,
                    'input_count': len(case.inputs), 'check_count': len(case.checks),
                    'fact_limit': args.fact_limit, 'retrieval_k': args.retrieve_k,
                    'embedding_model': args.embedding_model,
                    'baseline_no_memory': args.baseline_no_memory}
        if any(previous.get(key) != value for key, value in expected.items()):
            raise ValueError('Resume settings do not match the original run')
        if previous['metadata']['source_sha256'] != case.metadata['source_sha256']:
            raise ValueError('Resume dataset fingerprint changed')
        shutil.copyfile(parent / 'memory.pkl', checkpoint)
        previous_calls = [json.loads(line) for line in (parent / 'api_calls.jsonl').read_text().splitlines()]
    elif checkpoint.exists():
        raise ValueError('A pre-existing memory requires an explicit --resume-from run')
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip()
    manifest = {'benchmark': case.benchmark, 'case_id': case.case_id, 'metadata': case.metadata,
                'input_count': len(case.inputs), 'check_count': len(case.checks),
                'model': args.model, 'embedding_model': args.embedding_model,
                'retrieval_strategy': 'graph_traversal', 'retrieval_k': args.retrieve_k,
                'fact_limit': args.fact_limit, 'unmatched_threshold': 100,
                'baseline_no_memory': args.baseline_no_memory, 'max_api_calls': args.max_api_calls,
                'repository_head': revision,
                'runner_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'adapter_sha256': hashlib.sha256(Path('src/bimem/benchmarks/datasets.py').read_bytes()).hexdigest(),
                'working_tree_diff_sha256': hashlib.sha256(subprocess.check_output(['git', 'diff'])).hexdigest(),
                'protocol': 'local diagnostic; adapted judge/model; not an official leaderboard score',
                'cost_usd': None, 'cost_note': 'Configured API reseller pricing is unknown; actual token usage is recorded.'}
    if args.resume_from:
        manifest['recovery_parent'] = str(Path(args.resume_from))
        manifest['parent_failure'] = parent_summary
    sources = [Path(__file__), Path('src/bimem/benchmarks/datasets.py'),
               *Path('src/bimem/core').glob('*.py')]
    manifest['source_hashes'] = {}
    for source in sources:
        relative = source.resolve().relative_to(Path.cwd().resolve())
        snapshot = root / 'source_snapshot' / relative
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, snapshot)
        manifest['source_hashes'][str(relative)] = hashlib.sha256(source.read_bytes()).hexdigest()
    write_json(root / 'manifest.json', manifest)
    if args.prepare_only:
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return
    from src.bimem.core.memory_layer import AgenticMemorySystem
    llm = MeteredLLM(args.model, root / 'api_calls.jsonl', args.max_api_calls, previous_calls)
    stats, results = {}, []
    started = time.monotonic()
    prior_seconds = parent_summary.get('elapsed_seconds', 0)
    def construct():
        return attach(AgenticMemorySystem(model_name=args.embedding_model, llm_model=args.model,
                                          storage_path=checkpoint, max_fact_nodes=args.fact_limit), llm, stats)
    try:
        memory = construct()
        start_index = memory.turn_count
        restore_verified = False
        if args.resume_from:
            from src.bimem.core.persistence import read_checkpoint
            restore_verified = graph_digest(read_checkpoint(checkpoint)['graph']) == graph_digest(memory.graph)
            if not restore_verified or not 0 <= start_index <= len(case.inputs):
                raise AssertionError('Recovered checkpoint does not match the saved graph')
            print(json.dumps({'stage': 'resume', 'inputs_already_saved': start_index,
                              'previous_api_calls': len(previous_calls)}), flush=True)
        for index, item in enumerate(case.inputs[start_index:], start=start_index):
            prior_failures = llm.failures
            memory.add_note(item.content, time=item.timestamp)
            if llm.failures != prior_failures:
                raise RuntimeError('A model error was swallowed by a metadata helper; run is incomplete')
            if len(memory.fact_node_ids) > args.fact_limit:
                raise AssertionError('Fact capacity exceeded')
            if index + 1 == max(1, len(case.inputs) // 2):
                before = graph_digest(memory.graph)
                memory = construct()
                restore_verified = before == graph_digest(memory.graph)
                if not restore_verified:
                    raise AssertionError('Restore changed the memory graph')
            if (index + 1) % 10 == 0 or index + 1 == len(case.inputs):
                print(json.dumps({'stage': 'ingest', 'done': index + 1, 'total': len(case.inputs),
                                  'facts': len(memory.fact_node_ids), 'pool': len(memory.unmatched_node_ids),
                                  'api_calls': len(llm.calls)}), flush=True)
        ingest_seconds = prior_seconds + time.monotonic() - started
        if memory.turn_count != len(case.inputs):
            raise AssertionError('Restored input count is incorrect')
        # Evaluation is read-only. No forced hierarchy flush below the threshold.
        graph_before = graph_digest(memory.graph)
        for check in case.checks:
            context, ids = memory.find_related_memories(check['question'], k=args.retrieve_k,
                                                        strategy='graph_traversal')
            result = dict(check, retrieved_node_ids=ids, retrieved_context=context)
            if check['kind'] == 'retention':
                result['score'] = judge(llm,
                    'Determine whether the supplied memory text clearly preserves the meaning of the fact. '
                    'Equivalent wording is acceptable. Do not use the fact itself as evidence. '
                    'Return only YES or NO.\nFact:\n' + check['reference'] + '\nMemory text:\n' + context)
            else:
                def answer_prompt(memories):
                    return ('Answer the question using only the provided trajectory memories. '
                            'If necessary evidence is absent, say it is not available. Return JSON with an answer string. '
                            '\nTask:\n' + case.metadata['task'] + '\nMemories:\n' + memories
                            + '\nQuestion:\n' + check['question'])
                prompt = answer_prompt(context)
                result['answer'] = json.loads(llm.complete(prompt, json_mode=True))['answer']
                def grade(answer):
                    return judge(llm, 'Assess the candidate answer for factual accuracy, required detail and relevance. '
                                 'Use the reference as the standard; accept equivalent phrasing but not missing essential facts. '
                                 'Return only YES or NO.\nQuestion:\n' + check['question']
                                 + '\nReference:\n' + check['reference'] + '\nCandidate:\n' + answer)
                result['score'] = grade(result['answer'])
                if args.baseline_no_memory:
                    baseline = json.loads(llm.complete(answer_prompt('(No memory available.)'), json_mode=True))['answer']
                    result['no_memory_answer'] = baseline
                    result['no_memory_score'] = grade(baseline)
            results.append(result)
            write_json(root / 'results.json', results)
            print(json.dumps({'stage': 'evaluate', 'done': len(results), 'total': len(case.checks),
                              'score': result['score']}), flush=True)
        if graph_before != graph_digest(memory.graph):
            raise AssertionError('Evaluation modified the memory graph')
        summary = {'status': 'completed', 'benchmark': case.benchmark, 'case_id': case.case_id,
                   'metric': case.metadata.get('metric', 'binary_qa_accuracy'),
                   'score': sum(r['score'] for r in results) / len(results),
                   'evaluated_checks': len(results), 'input_count': len(case.inputs),
                   'restore_verified': restore_verified, 'read_only_evaluation_verified': True,
                   'ingestion_seconds': ingest_seconds, 'elapsed_seconds': prior_seconds + time.monotonic() - started,
                   'node_counts': {level: sum(d.get('level') == level for _, d in memory.graph.nodes(data=True))
                                   for level in ['fact', 'scene', 'persona']},
                   'unmatched_count': len(memory.unmatched_node_ids), 'operations': stats}
        if args.baseline_no_memory and case.benchmark == 'ama':
            summary['no_memory_score'] = sum(r['no_memory_score'] for r in results) / len(results)
    except Exception as error:
        summary = {'status': 'failed', 'error_type': type(error).__name__,
                   'completed_checks': len(results), 'elapsed_seconds': prior_seconds + time.monotonic() - started}
        write_json(root / 'summary.json', summary)
        raise
    finally:
        if args.resume_from:
            summary['recovered_from_failed_ingestion'] = True
            summary['recovery_parent'] = str(Path(args.resume_from))
            summary['parent_api_calls_included'] = len(previous_calls)
        summary['api_calls'] = len(llm.calls)
        summary['model_failures'] = llm.failures
        summary['usage'] = {key: sum((c.get('usage') or {}).get(key, 0) for c in llm.calls)
                            for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']}
        write_json(root / 'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def read_key_stdin():
    value = getpass.getpass('API key: ').strip() if sys.stdin.isatty() else sys.stdin.readline().strip()
    if not value:
        raise ValueError('No API credential supplied on stdin')
    os.environ['BIMEM_EVAL_API_KEY'] = value
    os.environ['OPENAI_API_KEY'] = value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-stdin', action='store_true')
    parser.add_argument('--benchmark', choices=['ama', 'permem'], required=True)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--case-id')
    parser.add_argument('--max-sessions', type=int, default=12)
    parser.add_argument('--max-checks', type=int, default=20)
    parser.add_argument('--max-api-calls', type=int, default=400)
    parser.add_argument('--fact-limit', type=int, default=1000)
    parser.add_argument('--retrieve-k', type=int, default=10)
    parser.add_argument('--model', default='gpt-4o-mini')
    parser.add_argument('--embedding-model', default='all-MiniLM-L6-v2')
    parser.add_argument('--baseline-no-memory', action='store_true')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume-from', help='Recover a failed ingestion from a previous run directory')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    for name in ['max_sessions', 'max_checks', 'max_api_calls', 'fact_limit', 'retrieve_k']:
        if getattr(args, name) < 1:
            parser.error(name + ' must be positive')
    run(args)


if __name__ == '__main__':
    main()
