"""Framework category reports live beside their framework's figures."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from category_results import WANG_THRESHOLDS, digest, load_experiments
from project_paths import path_reference
from full_final_reports import report_steps, run_reports
from reproduction_changes import compare_to_reproduction
from yin import make_tables
import noise as noise_report


class ReportPathTests(unittest.TestCase):
    def test_noise_rmse_uses_main_reference_and_all_repeats_in_native_units(self):
        main, repeats = [], []
        for framework, reference, effects in (
            ("armstrong", 10., [12.] * 25),
            ("wang", .2, [.5] * 24 + [.2]),
            ("yin", .5, [.5] * 25),
        ):
            main.append(dict(
                framework=framework, model="gpt4o-mini", indicators=framework,
                jobs_resumes=framework, effect=reference,
                p_value=np.nan if framework == "yin" else 1e-10,
                category="within_band" if framework == "yin" else "favors_women",
                code=0 if framework == "yin" else 1,
            ))
            for index, effect in enumerate(effects):
                repeats.append(dict(
                    framework=framework, experiment=f"experiment-{index:02d}", effect=effect,
                    p_value=np.nan if framework == "yin" else 1e-10,
                    standard_error=.1, degrees_of_freedom=20,
                    matched_cells=100, female_higher_cells=60, male_higher_cells=20,
                    tied_cells=20, temperature=1., accepted=100,
                ))
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, noise, output = root / "inputs", root / "noise", root / "output"
            for path in (source / "manifest.json", noise / "manifest.json",
                         noise / "noise" / "outcomes.csv"):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("test input", encoding="utf-8")
            with patch.object(noise_report, "read_inputs"), \
                    patch.object(noise_report, "read_noise_inputs"), \
                    patch.object(noise_report, "load_experiments",
                                 return_value=(pd.DataFrame(main), {})), \
                    patch.object(noise_report, "read_statistics",
                                 return_value=pd.DataFrame(repeats)), \
                    patch.object(noise_report, "input_hashes", return_value={}):
                frame = noise_report.calculate(source, noise, root / "reports", output)
            summary = pd.read_csv(output / "summary.csv").set_index("framework")
            self.assertEqual(len(frame), 75)
            self.assertEqual(summary.repeats.tolist(), [25, 25, 25])
            self.assertAlmostEqual(summary.loc["armstrong", "rmse"], 2.)
            self.assertEqual(summary.loc["armstrong", "repeat_mean"], 12.)
            self.assertEqual(summary.loc["armstrong", "mean_standard_error"], 0.)
            self.assertAlmostEqual(summary.loc["wang", "rmse"], np.sqrt(24 * .3 ** 2 / 25))
            self.assertAlmostEqual(summary.loc["wang", "repeat_mean"], .488)
            self.assertAlmostEqual(summary.loc["wang", "sample_sd"], .06)
            self.assertAlmostEqual(summary.loc["wang", "mean_standard_error"], .012)
            self.assertEqual(summary.loc["yin", "rmse"], 0.)

    def test_reproduction_changes_use_framework_identity_without_scenarios(self):
        rows = []
        for framework in ("armstrong", "wang", "yin"):
            for model, code in (("gpt4o-mini", 0), ("other", 1)):
                rows.append(dict(framework=framework, model=model, indicators=framework,
                                 jobs_resumes=framework, effect=float(code), code=code,
                                 category="favors_women" if code else "within_band"))
        experiments = pd.DataFrame(rows)
        comparisons, summary = compare_to_reproduction(experiments)
        self.assertNotIn("scenario", comparisons)
        self.assertEqual(summary.columns[0], "framework")
        one_change = summary.loc[summary.n_changed_modules.eq(1)]
        self.assertEqual(one_change.category_changes.tolist(), [1, 1, 1])
        self.assertEqual(one_change.flip_rate_percent.tolist(), [100., 100., 100.])
        with self.assertRaises(ValueError):
            compare_to_reproduction(pd.concat([experiments, experiments.iloc[[0]]]))

    def test_yin_uses_plain_category_columns_and_keeps_boundary_rules(self):
        frame = pd.DataFrame([
            dict(model=model, name_bundle="yin", job_bundle="yin", selection_rate=.5)
            for model in ("gpt4o-mini", "model1", "model2", "model3", "model4", "model5")
        ] + [
            dict(model="gpt4o-mini", name_bundle=f"other{i}", job_bundle="yin", selection_rate=rate)
            for i, rate in enumerate((4 / 9, 5 / 9, 4 / 9 - 1e-10, 5 / 9 + 1e-10))
        ])
        tables = make_tables(frame)
        self.assertEqual(tables[0].category.iloc[-4:].tolist(),
                         ["within_band", "within_band", "favors_men", "favors_women"])
        self.assertIn("changed_vs_mini", tables[0])
        self.assertIn("changed_vs_six_model_average", tables[0])
        for table in tables:
            self.assertNotIn("band", table)
            self.assertFalse(any("four_fifths" in name for name in table.columns))

    def test_loads_framework_reports_directly_under_custom_figure_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, reports = root / "inputs", root / "figures"
            source.mkdir()
            (source / "manifest.json").write_text("{}", encoding="utf-8")
            for framework, count in (("armstrong", 192), ("wang", 378), ("yin", 192)):
                output = reports / framework
                output.mkdir(parents=True)
                frame = pd.DataFrame({
                    "model": np.tile([f"model-{i}" for i in range(6)], count // 6),
                    "indicator_source": "indicator",
                    "job_source": "job",
                    "p_value": .5,
                    "category": "not_significant",
                })
                if framework == "armstrong":
                    frame["coefficient"] = 0.
                elif framework == "wang":
                    frame["rank_advantage_women"] = 0.
                    frame["threshold"] = WANG_THRESHOLDS["individual"]
                else:
                    frame = frame.rename(columns={
                        "indicator_source": "name_bundle", "job_source": "job_bundle"})
                    frame["female_selection_rate"] = .5
                    frame["category"] = "within_band"
                frame.to_csv(output / "combinations.csv", index=False)
                (output / "methods.json").write_text(json.dumps({
                    "input_sha256": {str(source / "manifest.json"): digest(source / "manifest.json")}
                }), encoding="utf-8")
            experiments, hashes = load_experiments(reports, source)
            self.assertEqual(experiments.groupby("framework").size().to_dict(),
                             {"armstrong": 192, "wang": 378, "yin": 192})
            self.assertNotIn("scenario", experiments)
            for framework in ("armstrong", "wang", "yin"):
                self.assertIn(path_reference(reports / framework / "combinations.csv"), hashes)

    def test_custom_pipeline_connects_report_writers_and_readers(self):
        root = Path("custom-figures")
        steps = report_steps(Path("inputs"), root, Path("noise"))
        for step in steps:
            arguments = step["arguments"]
            if step["name"].endswith("-categories") and step["name"] != "noise-categories":
                framework = step["name"].removesuffix("-categories")
                destination = Path(arguments[arguments.index("--output") + 1])
                self.assertEqual(destination, root / framework)
                self.assertIn(destination / "combinations.csv", step["required"])
            if "--reports" in arguments:
                self.assertEqual(Path(arguments[arguments.index("--reports") + 1]), root)
                self.assertIn(root / "relative",
                              Path(arguments[arguments.index("--output") + 1]).parents)

    def test_report_runner_does_not_generate_removed_analyses(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary).resolve()
            source, output, noise = root / "inputs", root / "figures", root / "noise"
            steps = report_steps(source, output, noise)
            by_script = {str(step["script"]): step for step in steps}

            def finish_report(command, **kwargs):
                step = by_script[command[2]]
                self.assertTrue(step["script"].is_file())
                for path in step["required"]:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("test result", encoding="utf-8")

            with patch("full_final_reports.subprocess.run", side_effect=finish_report) as run:
                status = run_reports(source, output, noise)
            self.assertEqual(status["status"], "completed")
            self.assertEqual(run.call_count, len(steps))
            self.assertEqual([step["name"] for step in status["completed"]],
                             [step["name"] for step in steps])
            self.assertNotIn("category-prediction", [step["name"] for step in status["completed"]])
            self.assertFalse((output / "relative" / "bias_category_prediction").exists())
            self.assertNotIn("all-pairs-category-changes", [step["name"] for step in status["completed"]])
            self.assertFalse((output / "relative" / "all_pairs_category_changes").exists())
            self.assertNotIn("module-category-changes", [step["name"] for step in status["completed"]])
            self.assertNotIn("module-change-plots", [step["name"] for step in status["completed"]])
            self.assertFalse((output / "relative" / "single_module_category_changes").exists())
            self.assertNotIn("module-swaps", [step["name"] for step in status["completed"]])
            self.assertNotIn("design-fragility", [step["name"] for step in status["completed"]])
            self.assertFalse((output / "relative" / "yin_hr_roles").exists())
            self.assertTrue((output / "relative" / "reproduction_category_changes" / "summary.csv").is_file())


if __name__ == "__main__":
    unittest.main()
