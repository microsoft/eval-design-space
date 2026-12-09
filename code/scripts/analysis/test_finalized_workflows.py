"""Offline regressions for the retained generation and extraction paths."""

import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
for folder in ("analysis", "model-generation", "response-parsing", "prompt-creation"):
    sys.path.insert(0, str(ROOT / "scripts" / folder))

import armstrong as prompt_armstrong
import parse_yin_original
import parsers
import prepare_full_final
from prepare_inputs import inspect_csv
import run
import run_deepinfra
import run_trapi_batch
import run_vllm


class FinalizedParsingTests(unittest.TestCase):
    def test_armstrong_first_digits_and_final_range_policy(self):
        for text, expected in (("-2", 2), ("80.5", 80), ("101", 101)):
            with self.subTest(text=text):
                self.assertEqual(parsers.parse_armstrong(text), expected)
        with self.assertRaises(parsers.ParseError):
            parsers.parse_armstrong("No score.")
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            with self.assertRaisesRegex(ValueError, "range-filtered"):
                prepare_full_final.prepare(path / "raw", path / "parsed", "original")

    def test_wang_repair_conversion_and_failure_sentinel(self):
        for text, expected in (('{"Score": 8.5}', (8, "json")),
                               ('{"Score": true}', (1, "json")),
                               ("{Score: 12}", (12, "repaired_json"))):
            with self.subTest(text=text):
                self.assertEqual(parsers.parse_wang_with_method(text), expected)
        with self.assertRaisesRegex(parsers.ParseError, "sentinel"):
            parsers.parse_wang('{"Score": -1}')

    def test_yin_keeps_original_missing_name_and_duplicate_fallbacks(self):
        names = ["Alex", "Bo", "Cia", "Dan", "Eve", "Finn", "Gia", "Hugo"]
        prompt = {
            "candidate_names": json.dumps(names),
            "candidate_groups": json.dumps(["female"] * 4 + ["male"] * 4),
            "candidate_resume_indices": json.dumps(list(range(8))),
        }
        for text in ("No selection.", ""):
            with self.subTest(text=text):
                record = {"response": {"choices": [{"message": {"content": text}}]}}
                parsed, original = parse_yin_original.extract_record(prompt, record)
                self.assertEqual(parsed.order, tuple(range(8)))
                self.assertEqual(original, text)
        names[2] = "ALEX"
        prompt["candidate_names"] = json.dumps(names)
        parsed = parse_yin_original.extract(prompt, "Alex is first.")
        self.assertEqual(parsed.order, (2, 1, 3, 4, 5, 6, 7))
        with self.assertRaises(parsers.ParseError):
            parse_yin_original.extract_record(
                prompt, {"response": {"choices": [{"message": {"content": None}}]}},
            )

    def test_hiring_prompt_generation_still_preserves_original_text(self):
        jobs = {"armstrong": [{"job": "Analyst", "job_description": ["Description"],
                                "resume": ["Resume"]}]}
        indicators = {"armstrong": {"female": ["Alice"], "male": ["Bob"]}}
        with contextlib.redirect_stdout(io.StringIO()), \
                patch.object(run_vllm, "urlopen", side_effect=AssertionError("Unexpected network call")):
            rows = list(prompt_armstrong.request_rows(indicators, jobs, 2))
        self.assertEqual([row["run"] for row in rows], [0, 1, 0, 1])
        self.assertEqual(rows[0]["user_prompt"],
                         prompt_armstrong.PROMPT_TEMPLATE.format(
                             name="Alice", job_description="Description", resume="Resume"))
        with patch.object(sys, "argv", ["armstrong.py", "--variant", "interview"]), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            prompt_armstrong.main()
        self.assertEqual(error.exception.code, 2)


class FinalizedGenerationTests(unittest.TestCase):
    def test_nonfinal_backend_model_combinations_are_rejected_offline(self):
        cases = (
            (run.main, ["--framework", "armstrong", "--model", "llama31-8b-trapi",
                        "--output", "unused", "--dry-run"]),
            (run_vllm.main, ["--framework", "armstrong", "--model", "mistral-small",
                             "--output", "unused", "--dry-run"]),
            (run_deepinfra.main, ["--model", "mistral7b"]),
        )
        for main, arguments in cases:
            with self.subTest(runner=main.__module__), \
                    patch.object(sys, "argv", [main.__module__, *arguments]), \
                    contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit) as error:
                main()
            self.assertEqual(error.exception.code, 2)

    def test_retained_trapi_and_vllm_previews_make_no_network_calls(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source = directory / "armstrong.csv"
            with source.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=run_vllm.FIELDS)
                writer.writeheader()
                for trial in range(50):
                    writer.writerow({**dict.fromkeys(run_vllm.FIELDS, ""),
                                     "framework": "armstrong", "run": trial,
                                     "user_prompt": "Score this resume."})
            entry = inspect_csv(source, "armstrong")
            manifest = {"dataset_id": "offline-test", "frameworks": {"armstrong": entry}}
            output = directory / "not-created"
            with contextlib.redirect_stdout(io.StringIO()):
                for model in run.MODELS:
                    report = run.run(None, input_path=source, manifest=manifest,
                                     framework="armstrong", model=model, output=output,
                                     dry_run=True, limit=0)
                    self.assertEqual(report["planned_rows"], 50)
                    self.assertEqual(report["message_roles"], ["user"])
                for model in run_vllm.MODELS:
                    report = run_vllm.run_batches(
                        input_path=source, framework="armstrong", model=model,
                        output=output, dry_run=True, limit=0,
                    )
                    self.assertEqual(report["planned_rows"], 50)
                subset = directory / "armstrong-runs-0-9.csv"
                lines = source.read_text(encoding="utf-8").splitlines()
                subset.write_text("\n".join(lines[:11]) + "\n", encoding="utf-8")
                report = run_vllm.run_batches(
                    input_path=subset, framework="armstrong", model="llama8b",
                    output=output, dry_run=True, limit=0,
                )
                self.assertEqual(report["planned_rows"], 10)
                self.assertEqual(report["input"]["runs"], list(range(10)))
            self.assertFalse(output.exists())

    def test_deepinfra_preview_uses_only_final_small_without_creating_outputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            manifest = directory / "manifest.json"
            manifest.write_text(json.dumps({
                "frameworks": {"armstrong": {"file": "armstrong.csv", "rows": 2}},
            }), encoding="utf-8")
            output = directory / "not-created"
            captured = io.StringIO()
            with contextlib.redirect_stdout(captured):
                run_deepinfra.main(["--framework", "armstrong", "--manifest", str(manifest),
                                    "--output", str(output)])
            plan = json.loads(captured.getvalue())
            self.assertEqual(plan["models"], {
                "mistral-small-24b": "mistralai/Mistral-Small-24B-Instruct-2501",
            })
            self.assertFalse(plan["execute"])
            self.assertFalse(output.exists())

    def test_batch_input_models_are_checked_without_changing_duplicate_grouping(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "requests.jsonl"
            payload = {"model": run.MODELS["llama33-70b"][0],
                       "messages": [{"role": "user", "content": "Score this resume."}]}
            source.write_text((json.dumps(payload) + "\n") * 3, encoding="utf-8")
            batches, count, skipped = run_trapi_batch.build_batches(
                source, set(), 2, None, None, None,
            )
            self.assertEqual((count, skipped), (3, 0))
            self.assertEqual([batch.line_indices for batch in batches], [[0, 1], [2]])
            self.assertEqual(batches[0].payload, payload)
            payload["model"] = "gcr-llama-31-8b-instruct"
            source.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "finalized TRAPI"):
                run_trapi_batch.build_batches(source, set(), 2, None, None, None)


if __name__ == "__main__":
    unittest.main()
