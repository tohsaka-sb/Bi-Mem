"""Precompute independent, late enterprise notes while the main web run builds."""
import argparse
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.eval.benchmark_longmemeval_v2 import make_note
from scripts.eval.benchmark_recent import MeteredLLM, read_key_stdin, write_json
from src.bimem.benchmarks.datasets import fingerprint
from src.bimem.benchmarks.longmemeval_v2 import load_selected_trajectories


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='output/benchmarks/2026-10-27-longmemeval-v2-run2')
    parser.add_argument('--data-root', default='data/benchmarks/longmemeval-v2')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    parent, data = Path(args.parent), Path(args.data_root)
    manifest = json.loads((parent / 'manifest.json').read_text())
    questions = {r['id']: r for r in map(json.loads, (data / 'questions.jsonl').read_text().splitlines())}
    qid = next(qid for qid in manifest['question_ids'] if questions[qid]['domain'] == 'enterprise')
    order = json.loads((data / 'haystacks/lme_v2_small.json').read_text())[qid][-50:]
    # This separate cache and ledger never writes the running main process's
    # request log. Complete source-verified notes are published atomically.
    args.output = str(parent / 'enterprise_prefetch')
    args.chunk_chars = manifest['source_chunk_chars']
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    if (root / 'manifest.json').exists():
        raise ValueError('Prefetch output already exists')
    trajectories = load_selected_trajectories(data / 'trajectories.jsonl', set(order))
    write_json(root / 'manifest.json', {'parent': str(parent), 'trajectory_ids': order, 'model': manifest['model'],
                                      'source_chunk_chars': args.chunk_chars, 'workers': args.workers,
                                      'source_hashes': {n: fingerprint(Path(n)) for n in [
                                          'scripts/eval/prefetch_longmemeval_v2_notes.py',
                                          'scripts/eval/benchmark_longmemeval_v2.py',
                                          'src/bimem/benchmarks/longmemeval_v2.py']},
                                      'data_hashes': manifest['data_hashes'],
                                      'scope': 'Independent preprocessing of last 50 enterprise trajectories, same prompts/model as main run.'})
    for name in ['scripts/eval/prefetch_longmemeval_v2_notes.py', 'scripts/eval/benchmark_longmemeval_v2.py']:
        target = root / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    llm = MeteredLLM(manifest['model'], root / 'api_calls.jsonl', 600)
    llm.client = llm.client.with_options(timeout=300)
    def work(tid):
        note = make_note(trajectories[tid], args, llm)
        for source in (root / 'trajectory_notes').glob(tid + '*.json'):
            target = parent / 'trajectory_notes' / source.name
            temporary = target.with_name(target.name + '.prefetch.tmp')
            shutil.copyfile(source, temporary)
            os.replace(temporary, target)
        return tid
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            published = list(pool.map(work, order))
        write_json(root / 'summary.json', {'status': 'completed', 'published_ids': published, 'api_calls': len(llm.calls),
                                         'usage': {k: sum((c.get('usage') or {}).get(k, 0) for c in llm.calls)
                                                   for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')}})
        print('Prefetch completed', len(published), flush=True)
    except Exception as error:
        write_json(root / 'failure.json', {'error_type': type(error).__name__, 'api_calls': len(llm.calls)})
        raise


if __name__ == '__main__':
    main()
