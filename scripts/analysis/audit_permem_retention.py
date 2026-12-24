"""Audit source support separately from retrieval-based PerMem scores."""
import argparse
import json
from pathlib import Path

from scripts.eval.benchmark_recent import MeteredLLM, judge, write_json
from src.bimem.benchmarks.datasets import load_permem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--output', help='Defaults to the run directory; existing audits are never overwritten')
    args = parser.parse_args()
    root = Path(args.run)
    output = Path(args.output) if args.output else root
    if (output / 'source_audit.json').exists():
        raise ValueError('Audit already exists; choose a fresh --output for an intentional new run')
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((root / 'manifest.json').read_text())
    if manifest['benchmark'] != 'permem':
        raise ValueError('Source audit requires a PerMem run')
    case = load_permem(args.dataset, manifest['case_id'], manifest['metadata']['selected_sessions'])
    if case.metadata['source_sha256'] != manifest['metadata']['source_sha256']:
        raise ValueError('Source dataset fingerprint does not match the evaluated run')
    results = json.loads((root / 'results.json').read_text())
    llm = MeteredLLM(manifest['model'], output / 'source_audit_api_calls.jsonl', len(results))
    audit = []
    for row in results:
        inputs = [item for item in case.inputs if item.session_id == row['source_session']]
        text = '\n'.join(item.content for item in inputs)
        score = judge(llm,
                      'Determine whether the supplied memory text clearly preserves the meaning of the fact. '
                      'Equivalent wording is acceptable. Do not use the fact itself as evidence. '
                      'Return only YES or NO.\nFact:\n' + row['reference'] + '\nMemory text:\n' + text)
        audit.append({'id': row['id'], 'source_session': row['source_session'],
                      'source_message_ids': [item.source_id for item in inputs],
                      'retrieved_score': row['score'], 'source_session_supported': score,
                      'reference': row['reference']})
        write_json(output / 'source_audit.json', audit)
    write_json(output / 'source_audit_summary.json', {
        'additional_api_calls': len(llm.calls),
        'usage': {key: sum((r.get('usage') or {}).get(key, 0) for r in llm.calls)
                  for key in ['prompt_tokens', 'completion_tokens', 'total_tokens']},
        'note': 'Annotation-source audit only; original benchmark scores unchanged.'})


if __name__ == '__main__':
    main()
