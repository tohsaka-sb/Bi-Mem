import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from scripts.analysis.audit_locomo_prompt_leakage import run
from scripts.eval.locomo_prompt import PROMPT_VERSION, build_locomo_prompt, check_prompt_version


ROOT = Path(__file__).resolve().parents[1]


class LoCoMoPromptTests(unittest.TestCase):
    def test_empty_retrieval_across_readers(self):
        readers = {
            "test_locomo": "advancedMemAgent",
            "refine_fact_test": "advancedMemAgent",
            "origin_test_locomo": "DirectContextAgent",
        }
        with tempfile.TemporaryDirectory() as tmp:
            for name, cls in readers.items():
                with self.subTest(reader=name), contextlib.redirect_stdout(io.StringIO()):
                    out = Path(tmp) / name
                    run(ROOT / "scripts/eval" / (name + ".py"),
                        ROOT / "data/locomo10.json", out, cls)
                    rows = json.loads((out / "audit.json").read_text())["rows"]
                    self.assertEqual(len(rows), 1540)
                    for row in rows:
                        self.assertFalse(row["sample_id_changes_request"])
                        self.assertFalse(row["instructions_only"]["boundary_ignore_case"], row)
                        self.assertFalse(row["instructions_has_answer_quoted_exactly"], row)
                        expected = build_locomo_prompt(row["question"], row["category"], "")
                        self.assertEqual(row["prompt_sha256"], hashlib.sha256(expected.encode()).hexdigest())

    def test_old_predictions_cannot_be_resumed(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results.jsonl"
            path.write_text(json.dumps({"type": "metadata"}))
            with self.assertRaises(ValueError):
                check_prompt_version(path)
            path.write_text(json.dumps({"type": "metadata", "prompt_version": PROMPT_VERSION}))
            check_prompt_version(path)
