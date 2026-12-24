import json
import tempfile
import unittest
import threading
import hashlib
from unittest.mock import MagicMock, patch
from pathlib import Path

from src.bimem.benchmarks.longmemeval_v2 import (
    TEXT_TYPES, load_selected_trajectories, select_questions, text_chunks, trajectory_text)
from scripts.eval.benchmark_longmemeval_v2 import V2LLM
from scripts.eval.benchmark_recent import MeteredLLM, api_limit_kind


class LongMemEvalV2AdapterTests(unittest.TestCase):
    def test_provider_limit_categories_do_not_expose_error_body(self):
        cases = [('ExceededBudget: key over 3h budget', 'budget'),
                 ('Limit TPM=500000', 'tokens_per_minute'),
                 ('Maximum requests per minute exceeded', 'requests_per_minute'),
                 ('Too many concurrent requests', 'concurrency'), ('unclassified', 'unknown')]
        for message, expected in cases:
            with self.subTest(message=message):
                error = RuntimeError()
                error.body = {'error': {'message': message}}
                self.assertEqual(api_limit_kind(error), expected)

    def test_budget_429_stops_after_one_http_attempt_and_redacts_body(self):
        class ProviderError(Exception):
            status_code = 429
            body = {'error': {'message': 'ExceededBudget: API key sk-do-not-log over 3h budget'}}
        llm = V2LLM.__new__(V2LLM)
        llm._lock = threading.Lock()
        llm._next_index, llm.max_calls, llm.failures, llm.calls = 0, 10, 0, []
        llm.model = 'deepseek-test'
        llm.client = MagicMock()
        llm.client.base_url = 'https://api.llm.ustc.edu.cn/v1/'
        llm.client.chat.completions.create.side_effect = ProviderError()
        with tempfile.TemporaryDirectory() as directory:
            llm.path = Path(directory) / 'calls.jsonl'
            with patch('scripts.eval.benchmark_recent._ustc_rate_slot'), patch('scripts.eval.benchmark_longmemeval_v2.time.sleep') as sleep:
                with self.assertRaises(RuntimeError):
                    llm.complete('source')
                sleep.assert_not_called()
        self.assertEqual(llm.client.chat.completions.create.call_count, 1)
        self.assertEqual(llm.calls[0]['attempts'][0]['limit_kind'], 'budget')
        self.assertNotIn('sk-do-not-log', json.dumps(llm.calls))

    def test_selection_is_balanced_and_excludes_image_questions(self):
        rows = []
        for domain in ('web', 'enterprise'):
            for kind in TEXT_TYPES:
                for i in range(3):
                    rows.append({'id': f'{domain}-{kind}-{i}', 'domain': domain,
                                 'question_type': kind, 'image': 'image.png' if i == 0 else None,
                                 'answer': f'hidden-{i}'})
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'questions.jsonl').write_text('\n'.join(map(json.dumps, rows)))
            selected = select_questions(root, per_type=1)
        self.assertEqual(len(selected), 12)
        self.assertTrue(all(row['id'].endswith('-1') for row in selected))

    def test_trajectory_projection_preserves_actions_and_changed_values(self):
        trajectory = {'id': 'example', 'goal': 'do work', 'states': [
            {'state_index': 0, 'action': None, 'thought': 'inspect', 'accessibility_tree': 'menu\nold value'},
            {'state_index': 1, 'action': 'click(1)', 'thought': 'change', 'accessibility_tree': 'menu\nnew value'},
            {'state_index': 2, 'action': 'wait', 'thought': 'verify', 'accessibility_tree': 'menu\nnew value'}]}
        text = trajectory_text(trajectory)
        self.assertIn('-old value', text)
        self.assertIn('+new value', text)
        self.assertIn('click(1)', text)
        self.assertIn('verify', text)
        self.assertIn('ACCESSIBILITY TREE UNCHANGED', text)
        self.assertEqual(''.join(text_chunks(text, 23)), text)

    def test_missing_history_fails_instead_of_silently_shortening_haystack(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'trajectories.jsonl'
            path.write_text(json.dumps({'id': 'one'}))
            with self.assertRaises(ValueError):
                load_selected_trajectories(path, {'one', 'two'})

    def test_transient_failure_does_not_trip_swallowed_error_guard_after_recovery(self):
        llm = V2LLM.__new__(V2LLM)
        llm._lock = threading.Lock()
        llm._next_index, llm.max_calls, llm.failures, llm.calls = 0, 10, 0, []
        def fake_complete(instance, prompt, **kwargs):
            instance._next_index += 1
            if not instance.calls:
                instance.calls.append({'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                                       'attempts': [{'error_type': 'APITimeoutError'}]})
                instance.failures += 1
                raise RuntimeError('timeout')
            return 'valid response'
        with patch.object(MeteredLLM, 'complete', fake_complete), patch('scripts.eval.benchmark_longmemeval_v2.time.sleep'):
            self.assertEqual(llm.complete('source'), 'valid response')
        self.assertEqual(llm.failures, 0)
        self.assertEqual(llm._next_index, 2)
        self.assertEqual(len(llm.calls), 1)  # failed attempt remains recorded

    def test_terminal_429_recovers_and_preserves_failed_attempt(self):
        llm = V2LLM.__new__(V2LLM)
        llm._lock = threading.Lock()
        llm._next_index, llm.max_calls, llm.failures, llm.calls = 0, 10, 0, []
        def fake_complete(instance, prompt, **kwargs):
            instance._next_index += 1
            if not instance.calls:
                instance.calls.append({'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(),
                                       'attempts': [{'error_type': 'RateLimitError', 'status_code': 429}]})
                instance.failures += 1
                raise RuntimeError('rate limited')
            return 'recovered'
        with patch.object(MeteredLLM, 'complete', fake_complete), patch('scripts.eval.benchmark_longmemeval_v2.time.sleep') as sleep:
            self.assertEqual(llm.complete('source'), 'recovered')
            sleep.assert_called_once_with(65)
        self.assertEqual(llm.failures, 0)
        self.assertEqual(llm._next_index, 2)
        self.assertEqual(llm.calls[0]['attempts'][0]['status_code'], 429)

    def test_truncated_json_retries_with_larger_budget(self):
        llm = V2LLM.__new__(V2LLM)
        llm._lock = threading.Lock()
        llm._next_index, llm.max_calls, llm.failures, llm.calls = 0, 10, 0, []
        budgets = []
        def fake_complete(instance, prompt, **kwargs):
            instance._next_index += 1
            budgets.append(kwargs['max_tokens'])
            if len(budgets) == 1:
                instance.calls.append({'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest(), 'finish_reason': 'length'})
                instance.failures += 1
                raise RuntimeError('truncated JSON')
            return '{"ok": true}'
        with patch.object(MeteredLLM, 'complete', fake_complete), patch('scripts.eval.benchmark_longmemeval_v2.time.sleep'):
            self.assertEqual(json.loads(llm.complete('source', json_mode=True, max_tokens=8192)), {'ok': True})
        self.assertEqual(budgets, [8192, 16384])
        self.assertEqual(llm.failures, 0)


if __name__ == '__main__':
    unittest.main()
