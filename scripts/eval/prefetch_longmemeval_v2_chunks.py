"""Prepare independent tail chunks with the unchanged V2 note prompt."""
import argparse
import hashlib
import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.eval.benchmark_longmemeval_v2 import NOTE_INSTRUCTIONS, V2LLM, make_note, validate_note
from scripts.eval.benchmark_recent import read_key_stdin, write_json
from src.bimem.benchmarks.datasets import fingerprint
from src.bimem.benchmarks.longmemeval_v2 import load_selected_trajectories, text_chunks, trajectory_text


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', default='output/benchmarks/2026-10-27-longmemeval-v2-run3')
    parser.add_argument('--data-root', default='data/benchmarks/longmemeval-v2')
    parser.add_argument('--trajectory-ids', nargs='+', required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--name', default='chunk_prefetch')
    parser.add_argument('--include-current', action='store_true', help='Repair a failed worker: also schedule its earliest missing chunk')
    parser.add_argument('--merge-completed', action='store_true', help='Merge only trajectories whose complete chunk set is now cached')
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    parent, data = Path(args.parent), Path(args.data_root)
    manifest = json.loads((parent / 'manifest.json').read_text())
    if Path(args.name).name != args.name or not args.name.startswith('chunk_prefetch'):
        raise ValueError('Use a chunk_prefetch-prefixed directory name')
    root = parent / args.name
    if root.exists():
        raise ValueError('Choose an unused prefetch directory')
    root.mkdir()
    trajectories = load_selected_trajectories(data / 'trajectories.jsonl', set(args.trajectory_ids))
    jobs = []
    for tid in args.trajectory_ids:
        if (parent / 'trajectory_notes' / (tid + '.json')).exists():
            continue
        chunks = text_chunks(trajectory_text(trajectories[tid]), manifest['source_chunk_chars'])
        first_missing = 0
        while (parent / 'trajectory_notes' / f'{tid}.part{first_missing}.json').exists():
            first_missing += 1
        # Leave the current and next chunk to the sequential main worker.
        # Work backward so the two workers approach each other without
        # scheduling the same near-term source fragment.
        stop = first_missing - 1 if args.include_current else first_missing + 1
        jobs.extend((tid, index, len(chunks), chunks[index])
                    for index in range(len(chunks) - 1, stop, -1))
    sources = ['scripts/eval/prefetch_longmemeval_v2_chunks.py',
               'scripts/eval/benchmark_longmemeval_v2.py', 'scripts/eval/benchmark_recent.py',
               'src/bimem/benchmarks/longmemeval_v2.py']
    write_json(root / 'manifest.json', {'parent': str(parent), 'model': manifest['model'], 'workers': args.workers,
               'source_hashes': {name: fingerprint(Path(name)) for name in sources},
               'jobs': [{'trajectory_id': tid, 'index': index, 'source_sha256': hashlib.sha256(chunk.encode()).hexdigest()}
                        for tid, index, total, chunk in jobs],
               'include_current': args.include_current, 'merge_completed': args.merge_completed,
               'protocol': 'Same source chunks, note instructions and model; atomic publish without replacing completed main-worker results.'})
    for name in sources:
        target = root / 'source_snapshot' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(name, target)
    llm = V2LLM(manifest['model'], root / 'api_calls.jsonl', 160)
    llm.client = llm.client.with_options(timeout=manifest['request_timeout_seconds'])
    def work(job):
        tid, index, total, chunk = job
        target = parent / 'trajectory_notes' / f'{tid}.part{index}.json'
        if target.exists():
            return {'trajectory_id': tid, 'index': index, 'cached': True}
        prompt = NOTE_INSTRUCTIONS + f'Trajectory {tid}; contiguous text part {index + 1}/{total}.\n' + chunk
        note = validate_note(json.loads(llm.complete(prompt, json_mode=True, max_tokens=8192)))
        temporary = target.with_name(target.name + '.chunk_prefetch.tmp')
        write_json(temporary, {'source_sha256': hashlib.sha256(chunk.encode()).hexdigest(), 'note': note})
        published = False
        try:
            os.link(temporary, target)
            published = True
        except FileExistsError:
            pass
        finally:
            temporary.unlink(missing_ok=True)
        result = {'trajectory_id': tid, 'index': index, 'published': published}
        print(json.dumps(result), flush=True)
        return result
    try:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(work, jobs))
        merged = []
        if args.merge_completed:
            cache_args = argparse.Namespace(output=str(parent), chunk_chars=manifest['source_chunk_chars'])
            for tid in args.trajectory_ids:
                total = len(text_chunks(trajectory_text(trajectories[tid]), manifest['source_chunk_chars']))
                if all((parent / 'trajectory_notes' / f'{tid}.part{i}.json').exists() for i in range(total)):
                    make_note(trajectories[tid], cache_args, llm)
                    merged.append(tid)
        write_json(root / 'summary.json', {'status': 'completed', 'results': results, 'merged_ids': merged, 'api_calls': len(llm.calls)})
    except Exception as error:
        write_json(root / 'failure.json', {'error_type': type(error).__name__, 'api_calls': len(llm.calls)})
        raise


if __name__ == '__main__':
    main()
