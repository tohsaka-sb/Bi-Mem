import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from src.bimem.benchmarks.datasets import load_ama, load_permem


class BenchmarkDatasetTests(unittest.TestCase):
    def test_ama_preserves_complete_input_and_keeps_answers_out(self):
        row = {'episode_id': 7, 'task': 'navigation', 'task_type': 'game', 'domain': 'Game',
               'total_tokens': 12, 'trajectory': [
                   {'turn_idx': 0, 'action': 'left', 'observation': 'a room'},
                   {'turn_idx': 1, 'action': 'up', 'observation': 'a door'}],
               'qa_pairs': [{'question': 'What happened?', 'answer': 'SECRET_REFERENCE', 'type': 'A'},
                            {'question': 'Where?', 'answer': 'SECOND_REFERENCE', 'type': 'B'}]}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            path.write_text(json.dumps(row) + '\n')
            case = load_ama(path, '7', max_checks=1)
        self.assertEqual(len(case.inputs), 2)
        self.assertEqual(len(case.checks), 1)
        self.assertNotIn('SECRET_REFERENCE', ' '.join(i.content for i in case.inputs))
        self.assertLess(case.inputs[0].timestamp, case.inputs[1].timestamp)
        self.assertEqual(len(case.metadata['source_sha256']), 64)

    def test_permem_prefix_never_ingests_annotations_and_excludes_expired_facts(self):
        rows = [
            {'uuid': 'u', 'session_id': 1, 'domain': 'travel', 'project_id': 1,
             'event_description': 'SECRET_SKELETON', 'memory_required': True,
             'dialogue': [{'role': 'user', 'content': 'first input'}],
             'gt_memory': [{'type': 'ongoing_state', 'fact': 'EXPIRED_FACT'},
                           {'type': 'user_profile', 'fact': 'PROFILE_REFERENCE'}]},
            {'uuid': 'u', 'session_id': 2, 'domain': 'travel', 'project_id': 2,
             'dialogue': [{'role': 'user', 'content': 'second input'}],
             'gt_memory': [{'type': 'ongoing_state', 'fact': 'CURRENT_REFERENCE'}]},
            {'uuid': 'u', 'session_id': 3, 'domain': 'travel', 'project_id': 2,
             'dialogue': [{'role': 'assistant', 'content': 'future conversation'}], 'gt_memory': []},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.zip'
            with zipfile.ZipFile(path, 'w') as archive:
                for row in reversed(rows):
                    archive.writestr(f"u/session_{row['session_id']}.json", json.dumps(row))
            case = load_permem(path, max_sessions=2)
        self.assertEqual([i.session_id for i in case.inputs], [1, 2])
        self.assertEqual([c['reference'] for c in case.checks], ['PROFILE_REFERENCE', 'CURRENT_REFERENCE'])
        for hidden in ['SECRET_SKELETON', 'EXPIRED_FACT', 'PROFILE_REFERENCE', 'CURRENT_REFERENCE', 'future conversation']:
            self.assertNotIn(hidden, ' '.join(i.content for i in case.inputs))
        self.assertEqual(case.metadata['scope'], 'session_prefix')
        self.assertEqual(case.metadata['time_basis'], 'synthetic_source_order')

    def test_unknown_case_is_an_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'data.jsonl'
            path.write_text('')
            with self.assertRaises(ValueError):
                load_ama(path, 'missing')


if __name__ == '__main__':
    unittest.main()
