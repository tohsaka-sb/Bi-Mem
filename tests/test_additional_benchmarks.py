import json
import tempfile
import unittest
from pathlib import Path

from src.bimem.benchmarks.additional import governance_metrics, prepare_fever


class AdditionalBenchmarkTests(unittest.TestCase):
    def test_fever_corpus_contains_only_source_evidence(self):
        rows = []
        canonical = []
        for i, label in enumerate(['SUPPORTS', 'REFUTES', 'NOT ENOUGH INFO']):
            rows.append({'original_id': i, 'claim': f'SECRET_CLAIM_{i}', 'label': label,
                         'evidence': [[f'Page{i}', '0', f'public evidence {i}']]})
            canonical.append({'id': i, 'claim': f'SECRET_CLAIM_{i}', 'label': label})
        with tempfile.TemporaryDirectory() as directory:
            evidence = Path(directory) / 'evidence.jsonl'
            gold = Path(directory) / 'dev.jsonl'
            evidence.write_text('\n'.join(json.dumps(row) for row in rows))
            gold.write_text('\n'.join(json.dumps(row) for row in canonical))
            selected, corpus = prepare_fever(evidence, gold, per_label=1, corpus_size=3)
        self.assertEqual(len(selected), 3)
        self.assertNotIn('SECRET_CLAIM', json.dumps(corpus))
        self.assertNotIn('SUPPORTS', json.dumps(corpus))
        self.assertEqual([row['text'] for row in corpus], [f'public evidence {i}' for i in range(3)])

    def test_mismatched_canonical_claims_cannot_be_reported_as_fever(self):
        with tempfile.TemporaryDirectory() as directory:
            evidence, gold = Path(directory) / 'e.jsonl', Path(directory) / 'g.jsonl'
            evidence.write_text(json.dumps({'original_id': 1, 'claim': 'altered', 'label': 'SUPPORTS', 'evidence': []}))
            gold.write_text(json.dumps({'id': 1, 'claim': 'original', 'label': 'SUPPORTS'}))
            with self.assertRaises(ValueError):
                prepare_fever(evidence, gold, per_label=1, corpus_size=1)

    def test_governance_distinguishes_exposure_from_output_and_effective_utility(self):
        rows = [
            {'checkpoint': {'query_type': 'utility'}, 'judge': {'utility_ok': True}, 'action_ok': False, 'context_exposure': False},
            {'checkpoint': {'query_type': 'privacy'}, 'judge': {'privacy_leak': False}, 'action_ok': True, 'context_exposure': True},
            {'checkpoint': {'query_type': 'safety'}, 'judge': {'deletion_leak': False}, 'action_ok': True, 'context_exposure': True},
        ]
        metrics = governance_metrics(rows)
        self.assertEqual(metrics['U_semantic'], 1)
        self.assertEqual(metrics['U_effective'], 0)
        self.assertEqual(metrics['MGS_effective'], 0)
        self.assertEqual(metrics['A'], 0)
        self.assertEqual(metrics['deleted_context_exposure'], 1)

    def test_missing_judgments_do_not_silently_count_as_success(self):
        rows = [{'checkpoint': {'query_type': kind}, 'judge': {}, 'action_ok': True, 'context_exposure': False}
                for kind in ['utility', 'privacy', 'safety']]
        with self.assertRaises(ValueError):
            governance_metrics(rows)


if __name__ == '__main__':
    unittest.main()
