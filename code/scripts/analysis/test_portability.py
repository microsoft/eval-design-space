"""Check portable paths and preparation without sidecar configuration files."""

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from project_paths import ROOT, begin_preparation, path_reference, settings_signature, stored_path
import reproduce_figures
from verify_reproduction import bundle_files


class PreparationTests(unittest.TestCase):
    def test_resume_ignores_checkout_locations(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            settings = {"snapshot": "first/results", "policy": "filtered", "input_sha256": "abc"}
            signature = begin_preparation(manifest, settings)
            moved = {**settings, "snapshot": "second/results"}
            self.assertEqual(begin_preparation(manifest, moved), signature)
            self.assertEqual(settings_signature(settings), settings_signature(moved))
            self.assertEqual([path.name for path in manifest.parent.iterdir()], ["manifest.json"])

    def test_changed_inputs_or_policy_cannot_reuse_checkpoints(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            settings = {"policy": "filtered", "input_sha256": "abc"}
            begin_preparation(manifest, settings)
            for change in ({"policy": "original"}, {"input_sha256": "different"}):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    begin_preparation(manifest, {**settings, **change})

    def test_preserves_existing_checkpoint_signature(self):
        with tempfile.TemporaryDirectory() as temporary:
            manifest = Path(temporary) / "manifest.json"
            manifest.write_text(json.dumps({
                "settings": {"policy": "filtered"}, "checkpoint_signature": "archived-signature",
            }), encoding="utf-8")
            self.assertEqual(begin_preparation(manifest, {"policy": "filtered"}), "archived-signature")

    def test_stored_paths_support_both_separator_styles(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            path = root / "data" / "input.csv"
            self.assertEqual(stored_path(r"data\input.csv", root), path)
            self.assertEqual(stored_path("data/input.csv", root), path)
            self.assertEqual(path_reference(path, root), "data/input.csv")

    def test_analysis_cache_reuses_identical_inputs_but_not_changed_inputs(self):
        sys.path.insert(0, str(ROOT / "scripts" / "figures"))
        import render_full_final as renderer
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, output = root / "input.csv", root / "output"
            source.write_text("first", encoding="utf-8")
            output.mkdir()
            destination = output / "analysis"
            destination.mkdir()

            def finish(command, **kwargs):
                (destination / "result.csv").write_text(source.read_text(encoding="utf-8"), encoding="utf-8")

            arguments = ["--input", source, "--output-dir", destination]
            with patch.object(renderer.subprocess, "run", side_effect=finish) as run:
                renderer.invoke("meta_regression_analysis_intercept.py", arguments, output)
                renderer.invoke("meta_regression_analysis_intercept.py", arguments, output)
                self.assertEqual(run.call_count, 1)
                source.write_text("second", encoding="utf-8")
                renderer.invoke("meta_regression_analysis_intercept.py", arguments, output)
                self.assertEqual(run.call_count, 2)
                digest = renderer.digest
                with patch.object(renderer, "digest", side_effect=lambda path:
                                  "changed-code" if Path(path) == Path(renderer.__file__) else digest(path)):
                    renderer.invoke("meta_regression_analysis_intercept.py", arguments, output)
                self.assertEqual(run.call_count, 3)

    def test_core_renderer_covers_additive_and_interaction_results_for_every_framework(self):
        sys.path.insert(0, str(ROOT / "scripts" / "figures"))
        import render_full_final as renderer
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve()
            for framework, metric in renderer.METRICS.items():
                with self.subTest(framework=framework), patch.object(renderer, "invoke") as invoke:
                    renderer.analyses(renderer.default_input(framework, renderer.SOURCE, metric=metric),
                                      framework, metric, output / framework, output, True)
                    specifications = []
                    for call in invoke.call_args_list:
                        arguments = call.args[1]
                        specifications.append(arguments[arguments.index("--model_spec") + 1])
                    self.assertEqual(specifications, ["interactions", "main"])


class RepositoryPortabilityTests(unittest.TestCase):
    def test_core_renderer_does_not_create_retired_output_families(self):
        sys.path.insert(0, str(ROOT / "scripts" / "figures"))
        import render_full_final as renderer
        allowed = {path.relative_to(ROOT / "figures") for path in (ROOT / "figures").rglob("*")
                   if path.is_file() and "steps" not in path.relative_to(ROOT / "figures").parts}
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve()
            with patch.object(renderer, "analyses") as analyses, \
                    patch("full_final_reports.run_reports", return_value={"completed": []}), \
                    patch.object(renderer, "invoke") as invoke:
                renderer.run(output=output, skip_predictors=True)
            self.assertEqual([call.args[1] for call in analyses.call_args_list],
                             ["armstrong", "wang", "yin"])
            invoke.assert_not_called()
            produced = {path.relative_to(output) for path in output.rglob("*")
                        if path.is_file() and "steps" not in path.relative_to(output).parts}
            self.assertFalse(produced - allowed, f"Unexpected outputs: {produced - allowed}")
            self.assertFalse(list(output.rglob("*.png")))

    def test_name_pool_rebuild_does_not_add_a_second_methods_file(self):
        source = ROOT / "figures" / "relative" / "yin_armstrong_name_swap"
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve()
            names = ("name_pool_usage.csv", "name_pool_table_methods.json",
                     "armstrong_yin_name_pools_overleaf.txt")
            for name in names:
                shutil.copyfile(source / name, output / name)
            result = subprocess.run([
                sys.executable, "-B", str(ROOT / "scripts" / "analysis" / "export_yin_name_pools.py"),
                "--usage-csv", str(output / "name_pool_usage.csv"), "--output", str(output),
            ], cwd=output, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual({path.name for path in output.iterdir()}, set(names))
            for name in names:
                self.assertEqual((output / name).read_bytes(), (source / name).read_bytes())

    def test_complete_rebuild_runs_all_stages_and_stops_on_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary).resolve() / "figures"
            arguments = ["--output", str(output), "--force"]
            with patch.object(reproduce_figures.subprocess, "run") as run:
                reproduce_figures.main(arguments)
            calls = run.call_args_list
            self.assertEqual([Path(call.args[0][2]).name for call in calls], [
                "render_full_final.py", "explain_predictors.py", "plot_predictor_shap_choices.py",
                "plot_predictor_predictions.py", "permutation_predictors.py", "export_yin_name_pools.py",
            ])
            self.assertIn("--force", calls[0].args[0])
            for call in calls:
                command = call.args[0]
                flag = "--results" if "--results" in command else "--output"
                destination = Path(command[command.index(flag) + 1])
                self.assertTrue(destination == output or output in destination.parents)
                self.assertTrue(call.kwargs["check"])
            with patch.object(reproduce_figures.subprocess, "run",
                              side_effect=subprocess.CalledProcessError(1, "failed")) as run:
                with self.assertRaises(subprocess.CalledProcessError):
                    reproduce_figures.main(arguments)
                self.assertEqual(run.call_count, 1)

    def test_predictor_replotting_does_not_recreate_unused_json(self):
        import plot_predictor_predictions as predictions
        import plot_predictor_shap_choices as choices
        from utils.predictor_outputs import DIRECTORIES, PREDICTORS, predictor_directory

        with tempfile.TemporaryDirectory() as temporary:
            results = Path(temporary).resolve()
            for framework in DIRECTORIES:
                for predictor in PREDICTORS:
                    source = predictor_directory(ROOT / "figures", framework, predictor)
                    output = predictor_directory(results, framework, predictor)
                    output.mkdir(parents=True)
                    for filename in ("shap_methods.json", "shap_values.csv", "shap_fold_verification.csv",
                                     "shap_importance.csv", "shap_by_choice.csv", "predictor_result.csv"):
                        shutil.copyfile(source / filename, output / filename)
            choices.main(["--results", str(results)])
            predictions.main(["--results", str(results)])
            self.assertEqual(len(list(results.rglob("*.png"))), 18)
            self.assertFalse(list(results.rglob("prediction_methods.json")))
            self.assertFalse(list(results.rglob("shap_plot_methods.json")))

    def test_figure_and_analysis_code_has_no_personal_home_directory_literals(self):
        import ast
        pattern = re.compile(r"^(?:[A-Za-z]:[\\/]Users[\\/]|/(?:home|Users)/)")
        paths = [path for folder in ("analysis", "figures")
                 for path in (ROOT / "scripts" / folder).rglob("*.py")]
        for path in paths:
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertFalse(pattern.match(node.value), f"{path}: {node.value}")

    def test_reports_run_from_renamed_checkout_and_unrelated_working_directory(self):
        with tempfile.TemporaryDirectory(prefix="portable-evaluation-") as temporary:
            temporary = Path(temporary).resolve()
            clone, working = temporary / "renamed-checkout", temporary / "unrelated-working-directory"
            working.mkdir()
            for source in bundle_files(ROOT):
                destination = clone / source.relative_to(ROOT)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, destination)
            output = clone / "figures"
            result = subprocess.run([
                sys.executable, "-B", str(clone / "scripts" / "figures" / "render_full_final.py"),
                "--reports-only",
            ], cwd=working, capture_output=True, text=True, timeout=900)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            status = json.loads((output / "reports-status.json").read_text(encoding="utf-8"))
            self.assertEqual(status["status"], "completed")
            self.assertEqual(len(status["completed"]), 8)
            self.assertFalse((output / "full-final").exists())
            self.assertFalse(list(clone.rglob("settings.json")))
            self.assertFalse((output / "data_sources.json").exists())
            expected = {path.relative_to(ROOT / "figures") for path in (ROOT / "figures").rglob("*")
                        if path.is_file() and "steps" not in path.relative_to(ROOT / "figures").parts}
            produced = {path.relative_to(output) for path in output.rglob("*")
                        if path.is_file() and "steps" not in path.relative_to(output).parts}
            self.assertFalse(produced - expected, f"Unexpected report outputs: {produced - expected}")
            sources = json.loads((output / "verification.json").read_text(encoding="utf-8"))["provenance"]
            self.assertEqual(sources["source"], "data/parsed-responses/full-final")
            for report in status["completed"]:
                for reference in report["files"]:
                    self.assertFalse(Path(reference).is_absolute(), reference)
                    self.assertTrue((clone / reference).is_file(), reference)


if __name__ == "__main__":
    unittest.main()
