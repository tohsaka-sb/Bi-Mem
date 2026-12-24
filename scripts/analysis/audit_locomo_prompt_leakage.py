"""Audit actual LoCoMo answer prompts offline, with empty retrieval and no API calls.

Execute only the answer_question method extracted by AST from reviewed local
source. Model calls are replaced with a recorder; no original module imports,
memory constructors, embedding downloads, or model completions are executed.
Gold answers are used only after constructing requests, for occurrence checks.
"""

import argparse
import ast
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import runpy
from types import SimpleNamespace


class Recorder:
    def __init__(self):
        self.calls = []

    def get_completion(self, prompt, **kwargs):
        self.calls.append({"prompt": prompt, "kwargs": kwargs})
        return '{"answer": "AUDIT_STUB_NOT_A_MODEL_PREDICTION"}'


def extract_method(path, class_name="advancedMemAgent"):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == class_name)
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "answer_question")
    namespace = {"json": json, "re": re, "Optional": __import__("typing").Optional,
                 "datetime": datetime, "append_jsonl": lambda *args, **kwargs: None}
    if any(isinstance(n, ast.Name) and n.id == "build_locomo_prompt" for n in ast.walk(method)):
        helper = path.with_name("locomo_prompt.py")
        namespace["build_locomo_prompt"] = runpy.run_path(str(helper))["build_locomo_prompt"]
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["answer_question"], method


def occurrences(answer, text):
    if not answer:
        return {"substring_exact": False, "substring_ignore_case": False,
                "boundary_exact": False, "boundary_ignore_case": False}
    pattern = r"(?<!\w)" + re.escape(answer) + r"(?!\w)"
    return {"substring_exact": answer in text,
            "substring_ignore_case": answer.casefold() in text.casefold(),
            "boundary_exact": bool(re.search(pattern, text)),
            "boundary_ignore_case": bool(re.search(pattern, text, re.IGNORECASE))}


def run(source, dataset, output, class_name="advancedMemAgent"):
    output.mkdir(parents=True, exist_ok=True)
    method, node = extract_method(source, class_name)
    recorder = Recorder()
    agent = SimpleNamespace(
        generate_query_llm=lambda question: question,
        retrieve_memory=lambda *args, **kwargs: ("", []),
        memory_system=SimpleNamespace(llm_controller=SimpleNamespace(llm=recorder)),
        llm_controller=SimpleNamespace(llm=recorder),
        empty_answer_retries=0, raw_response_dump_path=None,
        model="audit-stub", backend="offline",
        _extract_prediction=lambda raw: json.loads(raw)["answer"])
    parameters = {arg.arg for arg in node.args.args}

    def capture(question, category, sid, supplied_answer):
        kwargs = {"question": question, "category": category}
        if "answer" in parameters:
            kwargs["answer"] = supplied_answer
        if "sample_id" in parameters:
            kwargs["sample_id"] = sid
        if "context" in parameters:
            kwargs["context"] = ""
        before = len(recorder.calls)
        result = method(agent, **kwargs)
        calls = recorder.calls[before:]
        assert len(calls) == 1, "Expected exactly one captured answer request"
        if class_name == "advancedMemAgent":
            assert result[2] == "" and result[3] == [], "Retrieval was not empty"
            assert calls[0]["prompt"] == result[1]
        return calls[0]

    rows, prompts = [], []
    for sample_index, sample in enumerate(json.loads(dataset.read_text())):
        for qa_index, qa in enumerate(sample["qa"]):
            category = int(qa["category"])
            if category == 5:
                continue  # Excluded by the evaluated public runner.
            # Neither original gold nor any other dataset field is passed as answer.
            call = capture(qa["question"], category, str(sample_index), "AUDIT_GOLD_SENTINEL_A")
            second = capture(qa["question"], category, str(sample_index), "AUDIT_GOLD_SENTINEL_B")
            assert call == second, "The supplied answer parameter changes the request"
            neutral = capture(qa["question"], category, "audit-unseen-sample", "AUDIT_GOLD_SENTINEL_A")
            prompt = call["prompt"]
            instructions = prompt.split("Instructions:", 1)[1]
            answer = str(qa["answer"])
            row = {"sample_id": str(sample_index), "qa_index_zero_based": qa_index,
                   "category": category, "question": qa["question"], "answer": answer,
                   "full_prompt": occurrences(answer, prompt),
                   "instructions_only": occurrences(answer, instructions),
                   "question_only": occurrences(answer, qa["question"]),
                   "generic_yes_no_answer": answer.casefold() in ("yes", "no"),
                   "instructions_has_answer_quoted_exactly": '"' + answer + '"' in instructions,
                   "answer_argument_independent": call == second,
                   "sample_id_changes_request": call != neutral,
                   "neutral_sample_instructions": occurrences(answer, neutral["prompt"].split("Instructions:", 1)[1]),
                   "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
            rows.append(row)
            if category == 3:
                prompts.append({"sample_id": str(sample_index), "qa_index_zero_based": qa_index,
                                "question": qa["question"], "request": call})
    summaries = {}
    for label, group in [("all_evaluated", rows)] + [
            ("category_" + str(cat), [r for r in rows if r["category"] == cat]) for cat in (1, 2, 3, 4)]:
        summaries[label] = {
            "n": len(group),
            "counts": {part: dict(Counter({metric: sum(r[part][metric] for r in group)
                         for metric in ("substring_exact", "substring_ignore_case", "boundary_exact", "boundary_ignore_case")}))
                       for part in ("full_prompt", "instructions_only", "question_only", "neutral_sample_instructions")},
            "instruction_boundary_hits_excluding_generic_yes_no": sum(
                r["instructions_only"]["boundary_ignore_case"] and not r["generic_yes_no_answer"] for r in group),
            "instructions_has_answer_quoted_exactly": sum(r["instructions_has_answer_quoted_exactly"] for r in group),
            "quoted_hits_excluding_generic_yes_no": sum(r["instructions_has_answer_quoted_exactly"]
                and not r["generic_yes_no_answer"] for r in group),
            "sample_id_changes_request": sum(r["sample_id_changes_request"] for r in group)}
    result = {"source": str(source), "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
              "method_ast_sha256": hashlib.sha256(ast.dump(node, include_attributes=False).encode()).hexdigest(),
              "dataset": str(dataset), "dataset_sha256": hashlib.sha256(dataset.read_bytes()).hexdigest(),
              "scope": "Offline request construction; empty retrieval; NO model predictions or accuracy measurement.",
              "boundary_definition": "(?<!\\w) + re.escape(full gold answer) + (?!\\w); no punctuation or whitespace normalization",
              "summaries": summaries, "rows": rows}
    (output / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    (output / "category3_empty_requests.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in prompts))
    print(json.dumps({"source": str(source), "summaries": summaries}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("scripts/eval/test_locomo.py"))
    parser.add_argument("--dataset", type=Path, default=Path("data/locomo10.json"))
    parser.add_argument("--output", type=Path, default=Path("output/benchmarks/2026-12-24-prompt-leakage-audit/format-v1"))
    parser.add_argument("--class-name", default="advancedMemAgent")
    args = parser.parse_args()
    run(args.source, args.dataset, args.output, args.class_name)


if __name__ == "__main__":
    main()
