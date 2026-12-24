"""Post-hoc exact phrase presence, never an input to memory/retrieval."""
import argparse
import importlib.util
import json
import re
from pathlib import Path

from scripts.eval.benchmark_recent import write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='output/benchmarks/2026-10-28-longmemeval-v2-run4')
    parser.add_argument('--data-root', default='data/benchmarks/longmemeval-v2')
    args = parser.parse_args()
    root, data = Path(args.root), Path(args.data_root)
    predictions = json.loads((root / 'predictions.json').read_text())
    questions = {q['id']: q for q in map(json.loads, (data / 'questions.jsonl').read_text().splitlines())}
    haystacks = json.loads((data / 'haystacks/lme_v2_small.json').read_text())
    module_spec = importlib.util.spec_from_file_location('v2_frozen_metrics', root / 'official_snapshot/evaluation/qa_eval_metrics.py')
    metrics = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(metrics)
    rows, requested, part_cache = [], {}, {}
    for prediction in predictions:
        if prediction['condition'] != 'bimem':
            continue
        question = questions[prediction['question_id']]
        name = question['eval_function'].split('|')[0]
        if name not in ('norm_phrase_set_match', 'norm_phrase_set_match_ordered'):
            continue
        _, kwargs = metrics.parse_eval_function_spec(question['eval_function'])
        separators = kwargs.pop('separators', metrics.DEFAULT_SEPARATORS)
        kwargs.pop('require_non_empty', None)
        phrases = metrics.split_phrases(question['answer'], separators=separators, **kwargs)
        row = {'question_id': question['id'], 'domain': question['domain'], 'bimem_correct': prediction['correct'],
               'phrases': phrases, 'source_phrase_hits': [False] * len(phrases),
               'part_phrase_hits': [False] * len(phrases),
               'note_phrase_hits': [False] * len(phrases), 'context_phrase_hits': []}
        context = metrics.normalize_phrase(prediction['context'], **kwargs)
        row['context_phrase_hits'] = [bool(re.search(r'\b' + re.escape(p) + r'\b', context)) for p in phrases]
        for tid in haystacks[question['id']]:
            note = json.loads((root / 'trajectory_notes' / (tid + '.json')).read_text())
            text = metrics.normalize_phrase(json.dumps(note['note'], ensure_ascii=False), **kwargs)
            row['note_phrase_hits'] = [old or bool(re.search(r'\b' + re.escape(p) + r'\b', text))
                                       for old, p in zip(row['note_phrase_hits'], phrases)]
            key = (tid, tuple(sorted(kwargs.items())))
            if key not in part_cache:
                part_cache[key] = [metrics.normalize_phrase(
                    json.dumps(json.loads(path.read_text())['note'], ensure_ascii=False), **kwargs)
                    for path in (root / 'trajectory_notes').glob(tid + '.part*.json')]
            for part_text in part_cache[key]:
                row['part_phrase_hits'] = [old or bool(re.search(r'\b' + re.escape(p) + r'\b', part_text))
                                           for old, p in zip(row['part_phrase_hits'], phrases)]
            requested.setdefault(tid, []).append((row, kwargs))
        rows.append(row)
    with (data / 'trajectories.jsonl').open() as stream:
        for line in stream:
            trajectory = json.loads(line)
            jobs = requested.get(trajectory['id'])
            if not jobs:
                continue
            source = '\n'.join([str(trajectory.get('goal', ''))] +
                               [str(s.get(k) or '') for s in trajectory['states']
                                for k in ('url', 'action', 'thought', 'accessibility_tree')])
            # Current official specs share normalization options; cache distinct
            # option sets without joining unrelated trajectories into false phrases.
            cache = {}
            for row, kwargs in jobs:
                key = tuple(sorted(kwargs.items()))
                if key not in cache:
                    cache[key] = metrics.normalize_phrase(source, **kwargs)
                text = cache[key]
                row['source_phrase_hits'] = [old or bool(re.search(r'\b' + re.escape(p) + r'\b', text))
                                             for old, p in zip(row['source_phrase_hits'], row['phrases'])]
    for row in rows:
        for layer in ('source', 'part', 'note', 'context'):
            row[layer + '_all_phrases_present'] = bool(row['phrases']) and all(row[layer + '_phrase_hits'])
    result = {'scope': 'Post-hoc exact normalized phrase occurrence for phrase-matching questions only; NOT semantic entailment or causal proof.',
              'rows': rows,
              'counts': {layer: sum(r[layer + '_all_phrases_present'] for r in rows)
                         for layer in ('source', 'part', 'note', 'context')}, 'n': len(rows)}
    write_json(root / 'phrase_presence_audit.json', result)
    print(json.dumps({'n': len(rows), 'counts': result['counts']}, indent=2))


if __name__ == '__main__':
    main()
