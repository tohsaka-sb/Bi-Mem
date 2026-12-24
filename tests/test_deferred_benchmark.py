import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.maintenance.resume_longmemeval_after_budget import resume_arguments, verify_sources


class DeferredBenchmarkTests(unittest.TestCase):
    def test_resume_retains_model_workers_and_completed_run_state(self):
        manifest = {'model': 'deepseek-v4-flash-ascend', 'embedding_model': 'local-model',
                    'source_chunk_chars': 120000, 'note_workers': 8, 'request_timeout_seconds': 300,
                    'recovery_parent': 'previous-run', 'reuse_run_state': True}
        args = resume_arguments(Path('saved-run'), manifest)
        self.assertIn('--resume', args)
        self.assertIn('--reuse-run-state', args)
        self.assertEqual(args[args.index('--model') + 1], manifest['model'])
        self.assertEqual(args[args.index('--workers') + 1], '8')
        self.assertNotIn('--key-stdin', args)  # Detached child receives credentials only through environment.

    def test_modified_evaluation_source_blocks_automatic_execution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / 'runner.py'
            source.write_text('original')
            manifest = {'source_hashes': {'runner.py': hashlib.sha256(b'original').hexdigest()},
                        'repository_head': 'original-head'}
            with patch('scripts.maintenance.resume_longmemeval_after_budget.subprocess.check_output', return_value='original-head\n'):
                verify_sources(manifest, root)
                source.write_text('changed')
                with self.assertRaises(RuntimeError):
                    verify_sources(manifest, root)


if __name__ == '__main__':
    unittest.main()
