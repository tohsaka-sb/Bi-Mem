"""Change only judge backend, retaining the previous single-question YES/NO prompt."""
import argparse
import json
from pathlib import Path

from scripts.eval.benchmark_recent import MeteredLLM, judge, read_key_stdin, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default='output/benchmarks/2026-10-25/ama_episode0/results.json')
    parser.add_argument('--output', required=True)
    parser.add_argument('--key-stdin', action='store_true')
    args = parser.parse_args()
    if args.key_stdin:
        read_key_stdin()
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    llm = MeteredLLM('deepseek-v4-flash-ascend', root / 'api_calls.jsonl', 24)
    rows = []
    for i, result in enumerate(json.loads(Path(args.source).read_text())):
        for condition, answer_key, old_key in [('bimem', 'answer', 'score'), ('no_memory', 'no_memory_answer', 'no_memory_score')]:
            # Exact prompt used by benchmark_recent.py in the original run.
            prompt = ('Assess the candidate answer for factual accuracy, required detail and relevance. '
                      'Use the reference as the standard; accept equivalent phrasing but not missing essential facts. '
                      'Return only YES or NO.\nQuestion:\n' + result['question']
                      + '\nReference:\n' + result['reference'] + '\nCandidate:\n' + result[answer_key])
            rows.append({'question_index': i, 'condition': condition, 'old_score': result[old_key],
                         'deepseek_score': judge(llm, prompt)})
            write_json(root / 'results.json', rows)
            print(json.dumps({'done': len(rows), 'total': 24}), flush=True)
    summary = {'protocol': 'identical frozen answers and exact original single-item YES/NO prompt; only judge backend changes',
               'model': llm.model, 'n': len(rows), 'api_calls': len(llm.calls), 'conditions': {}}
    for condition in ['bimem', 'no_memory']:
        subset = [r for r in rows if r['condition'] == condition]
        summary['conditions'][condition] = {'n': len(subset), 'old_correct': sum(r['old_score'] for r in subset),
                                             'deepseek_correct': sum(r['deepseek_score'] for r in subset),
                                             'disagreements': sum(r['old_score'] != r['deepseek_score'] for r in subset)}
    write_json(root / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
