"""Resume the authorized V2 experiment after a provider-reported budget reset.

Credentials stay in process memory/environment. No billing limits are changed.
"""
import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from scripts.eval.benchmark_recent import read_key_stdin, write_json


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def verify_sources(manifest, workspace):
    changed = [name for name, expected in manifest['source_hashes'].items()
               if hashlib.sha256((workspace / name).read_bytes()).hexdigest() != expected]
    head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=workspace, text=True).strip()
    if changed or head != manifest['repository_head']:
        raise RuntimeError('Evaluation sources or repository revision changed; automatic resume refused')


def resume_arguments(root, manifest):
    args = ['--official-code', 'data/benchmarks/longmemeval-v2/official_code',
            '--output', str(root), '--model', manifest['model'],
            '--embedding-model', manifest['embedding_model'],
            '--chunk-chars', str(manifest['source_chunk_chars']),
            '--workers', str(manifest['note_workers']),
            '--request-timeout', str(manifest['request_timeout_seconds']), '--resume']
    if manifest.get('recovery_parent'):
        args += ['--reuse-notes-from', manifest['recovery_parent']]
    if manifest.get('reuse_run_state'):
        args += ['--reuse-run-state']
    return args


def probe(root, model):
    import re
    import requests
    key = os.environ['BIMEM_EVAL_API_KEY']
    base = os.environ['BIMEM_EVAL_API_BASE'].rstrip('/')
    response = requests.post(base + '/chat/completions',
                             headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
                             json={'model': model, 'messages': [{'role': 'user', 'content': 'Reply OK.'}],
                                   'max_tokens': 128, 'thinking': {'type': 'disabled'}}, timeout=60)
    body = response.json()
    message = str(body.get('error', {}).get('message', body.get('detail', '')))
    message = re.sub(r'sk-[A-Za-z0-9_-]+', '[redacted]', message.replace(key, '[redacted]'))
    message = re.sub(r'[0-9a-fA-F]{24,}', '[id]', message)
    result = {'time_utc': utc_now(), 'status_code': response.status_code,
              'message': message[:1200], 'usage': body.get('usage'), 'response_model': body.get('model')}
    destination = root / ('api_probe_deferred_' + str(time.time_ns()) + '.json')
    write_json(destination, result)
    return result


def storage_audit(root):
    import pickle
    from collections import Counter
    result = {}
    for domain in ('web', 'enterprise'):
        with (root / domain / 'memory.pkl').open('rb') as stream:
            state = pickle.load(stream)  # Trusted checkpoint produced by this run.
        graph = state['graph']
        facts = {n for n, a in graph.nodes(data=True) if a.get('level') == 'fact'}
        trajectories = set()
        for node in facts:
            content = graph.nodes[node]['content']
            first, body = content.split('\n', 1)
            tid = first.removeprefix('Trajectory ')
            note = json.loads((root / 'trajectory_notes' / (tid + '.json')).read_text())
            if note['note']['content'] != body:
                raise AssertionError('Persisted fact differs from source note')
            trajectories.add(tid)
        if len(trajectories) != 100 or state['turn_count'] != 100:
            raise AssertionError('Incomplete domain checkpoint')
        edges = sum(u in facts and v in facts for u, v in graph.edges())
        result[domain] = {'turn_count': state['turn_count'],
                          'levels': dict(Counter(a.get('level') for _, a in graph.nodes(data=True))),
                          'exact_note_content_preserved': len(facts), 'unique_trajectory_ids': len(trajectories),
                          'fact_edges': edges, 'fact_edge_density': edges / (len(facts) * (len(facts) - 1))}
    write_json(root / 'memory_integrity.json', result)
    from transformers import AutoTokenizer
    manifest = json.loads((root / 'manifest.json').read_text())
    model = Path(manifest['embedding_model'])
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    limit = json.loads((model / 'sentence_bert_config.json').read_text())['max_seq_length']
    embedding_path = root / 'embedding_input_audit.json'
    embedding = json.loads(embedding_path.read_text()) if embedding_path.exists() else {}
    embedding['embedding_input_limit'] = limit
    for domain in ('web', 'enterprise'):
        with (root / domain / 'memory.pkl').open('rb') as stream:
            graph = pickle.load(stream)['graph']
        documents = [f"content: {a.get('content', '')} context: {a.get('context', '')} keywords: {', '.join(a.get('keywords', []))} tags: {', '.join(a.get('tags', []))}"
                     for _, a in graph.nodes(data=True)]
        lengths = [len(ids) for ids in tokenizer(documents, truncation=False, verbose=False)['input_ids']]
        previous = embedding.get(domain, {})
        embedding[domain] = {'documents': len(lengths), 'over_limit': sum(n > limit for n in lengths),
                             'max_tokens': max(lengths), 'mean_tokens': sum(lengths) / len(lengths)}
        if 'q05_target_phrase' in previous:
            embedding[domain]['q05_target_phrase'] = previous['q05_target_phrase']
    write_json(embedding_path, embedding)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/benchmarks/2026-10-28-longmemeval-v2-run4')
    parser.add_argument('--not-before', required=True)
    parser.add_argument('--launch', action='store_true')
    args = parser.parse_args()
    workspace, root = Path.cwd(), Path(args.root).resolve()
    target = datetime.fromisoformat(args.not_before.replace('Z', '+00:00'))
    if target.tzinfo is None:
        raise ValueError('An explicit time zone is required')
    manifest = json.loads((root / 'manifest.json').read_text())
    verify_sources(manifest, workspace)
    if args.launch:
        status_path = root / 'deferred_status.json'
        if status_path.exists():
            old = json.loads(status_path.read_text())
            if old.get('state') in ('waiting', 'probing', 'evaluating', 'postprocessing'):
                try:
                    os.kill(old['pid'], 0)
                except (OSError, KeyError):
                    pass
                else:
                    raise RuntimeError('An automatic continuation is already active')
        read_key_stdin()
        environment = dict(os.environ)
        environment.setdefault('BIMEM_EVAL_API_BASE', 'https://api.llm.ustc.edu.cn/v1')
        environment.setdefault('OPENAI_API_BASE', environment['BIMEM_EVAL_API_BASE'])
        command = [sys.executable, '-u', '-m', 'scripts.maintenance.resume_longmemeval_after_budget',
                   '--root', str(root), '--not-before', args.not_before]
        with (root / 'deferred_worker.log').open('a') as log:
            child = subprocess.Popen(command, cwd=workspace, env=environment, stdin=subprocess.DEVNULL,
                                     stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        plan = {'state': 'waiting', 'pid': child.pid, 'created_at_utc': utc_now(),
                'not_before': target.isoformat(), 'model': manifest['model'],
                'source': 'Provider key/info budget_limits reset_at plus a one-minute buffer',
                'credentials_saved': False,
                'worker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        write_json(root / 'deferred_plan.json', plan)
        write_json(status_path, plan)
        print(json.dumps(plan), flush=True)
        return
    child = None
    def status(state, **details):
        write_json(root / 'deferred_status.json', {'state': state, 'pid': os.getpid(),
                   'updated_at_utc': utc_now(), 'not_before': target.isoformat(), 'model': manifest['model'], **details})
    def cancel(signum, frame):
        if child is not None and child.poll() is None:
            os.killpg(child.pid, signal.SIGTERM)
        status('cancelled')
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    def run(module, module_args, filename):
        nonlocal child
        with (root / filename).open('a') as log:
            child = subprocess.Popen([sys.executable, '-u', '-m', module, *module_args], cwd=workspace,
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ), start_new_session=True)
            heartbeat = 0
            while child.poll() is None:
                time.sleep(5)
                heartbeat += 5
                if heartbeat >= 30:
                    heartbeat = 0
                    current = json.loads((root / 'deferred_status.json').read_text())
                    current['last_heartbeat_utc'] = utc_now()
                    current['completed_notes'] = len([p for p in (root / 'trajectory_notes').glob('*.json') if '.part' not in p.name])
                    try:
                        current['completed_predictions'] = len(json.loads((root / 'predictions.json').read_text()))
                    except (OSError, ValueError):
                        pass
                    write_json(root / 'deferred_status.json', current)
            result = child.returncode
            child = None
            return result
    try:
        while time.time() < target.timestamp():
            status('waiting')
            time.sleep(max(0, min(30, target.timestamp() - time.time())))
        verify_sources(manifest, workspace)
        ready = None
        for attempt in range(3):
            status('probing', attempt=attempt + 1)
            try:
                ready = probe(root, manifest['model'])
            except Exception as error:
                ready = {'status_code': None, 'error_type': type(error).__name__, 'message': 'Probe failed'}
            if ready['status_code'] == 200 and ready['response_model'] == manifest['model']:
                break
            if attempt < 2:
                time.sleep(30)
                time.sleep(30)
        else:
            status('blocked_api', provider_response=ready)
            return
        previous = json.loads((root / 'resumption_2026-10-28.json').read_text())
        write_json(root / 'resumption_2026-10-28.json', {'status': 'resumed', 'resumed_at_utc': utc_now(),
                   'model': manifest['model'], 'probe': ready, 'previous_resumption': previous})
        run('scripts.analysis.report_longmemeval_v2', ['--root', str(root)], 'deferred_analysis.log')
        for attempt in range(3):
            status('evaluating', attempt=attempt + 1)
            code = run('scripts.eval.benchmark_longmemeval_v2', resume_arguments(root, manifest), 'deferred_evaluation.log')
            if code == 0 and (root / 'summary.json').exists():
                break
            ready = probe(root, manifest['model'])
            if ready['status_code'] != 200:
                write_json(root / 'interruption.json', {'status': 'blocked_api', 'time_utc': utc_now(), 'provider_response': ready})
                status('blocked_api', provider_response=ready)
                run('scripts.analysis.report_longmemeval_v2', ['--root', str(root)], 'deferred_analysis.log')
                return
            if attempt < 2:
                time.sleep(30)
                time.sleep(30)
        else:
            status('failed_evaluation')
            return
        status('postprocessing')
        rows = json.loads((root / 'predictions.json').read_text())
        summary = json.loads((root / 'summary.json').read_text())
        if len(rows) != 48 or len({(r['question_id'], r['condition']) for r in rows}) != 48:
            raise AssertionError('Incomplete or duplicate predictions')
        if summary['restore_checks'] != {'web': True, 'enterprise': True}:
            raise AssertionError('Persistence verification failed')
        storage_audit(root)
        if run('scripts.analysis.audit_longmemeval_v2', ['--root', str(root)], 'deferred_analysis.log') != 0:
            raise RuntimeError('Source-evidence audit failed')
        if run('scripts.analysis.report_longmemeval_v2', ['--root', str(root)], 'deferred_analysis.log') != 0:
            raise RuntimeError('Report generation failed')
        status('completed', conditions=summary['conditions'], report='docs/benchmarks/2026-10-27-longmemeval-v2.md')
    except Exception as error:
        status('failed', error_type=type(error).__name__)
        raise RuntimeError('Automatic continuation failed; inspect credential-free run artifacts') from None


if __name__ == '__main__':
    main()
