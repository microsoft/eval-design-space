"""Prepare finite-df Armstrong inference without changing the saved mixed fits."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import pandas as pd
from scipy.stats import norm, t

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
NOISE = SOURCE.with_name("noise-final")
KEYS = ["model", "indicator_source", "job_source"]
GENDER_TERM = 'C(gender, Treatment(reference="male"))[T.female]'
R_SCRIPT = Path(__file__).with_suffix(".R")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def paths(source=SOURCE, noise_source=None):
    directory = Path(source) / "armstrong" if noise_source is None else Path(noise_source)
    stem = "finite-df" if noise_source is None else "armstrong-finite-df"
    return directory / (stem + ".csv"), directory / (stem + "-provenance.json")


def dependencies(source=SOURCE, noise_source=None):
    source = Path(source)
    files = {
        "main_manifest": source / "manifest.json",
        "main_coefficients": source / "mixed-coefficients.csv",
        "main_fits": source / "armstrong" / "gender_occupation.csv",
        "python_code": Path(__file__),
        "r_code": R_SCRIPT,
    }
    if noise_source is not None:
        files.update(noise_manifest=Path(noise_source) / "manifest.json",
                     noise_outcomes=Path(noise_source) / "noise" / "outcomes.csv")
    return files


def finite_inference(effect, standard_error, degrees_of_freedom):
    effect, standard_error, degrees_of_freedom = np.broadcast_arrays(
        np.asarray(effect, dtype=float), np.asarray(standard_error, dtype=float),
        np.asarray(degrees_of_freedom, dtype=float))
    if (not np.isfinite([effect, standard_error, degrees_of_freedom]).all()
            or np.any(standard_error <= 0) or np.any(degrees_of_freedom <= 0)):
        raise ValueError("Finite effects and positive finite SE/df are required.")
    half_width = t.ppf(.975, degrees_of_freedom) * standard_error
    return (2 * t.sf(np.abs(effect / standard_error), degrees_of_freedom),
            effect - half_width, effect + half_width)


def read_inference(source=SOURCE, noise_source=None):
    table, provenance = paths(source, noise_source)
    if not provenance.is_file():
        raise FileNotFoundError(
            "Prepared Armstrong finite-df inference is missing. Run "
            "python -B scripts\\analysis\\prepare_armstrong_inference.py with local score caches.")
    saved = json.loads(provenance.read_text(encoding="utf-8"))
    expected = {key: digest(path) for key, path in dependencies(source, noise_source).items()}
    if (saved.get("schema") != 1 or saved.get("input_sha256") != expected
            or saved.get("table_sha256") != digest(table)):
        raise ValueError("Armstrong finite-df inference or its inputs changed; explicitly rebuild with --force.")
    frame = pd.read_csv(table)
    identity = ["experiment"] if noise_source is not None else KEYS
    if len(frame) != (25 if noise_source is not None else 192) or frame.duplicated(identity).any():
        raise ValueError("Expected complete, unique Armstrong finite-df inference.")
    if noise_source is None and frame.model.nunique() != 6:
        raise ValueError("Expected six Armstrong models.")
    if noise_source is not None and (not frame.model.eq("gpt4o-mini").all()
                                    or not frame.indicator_source.eq("armstrong").all()
                                    or not frame.job_source.eq("armstrong").all()):
        raise ValueError("Noise inference must contain own-module mini repeats only.")
    p_value, low, high = finite_inference(frame.coefficient, frame.standard_error, frame.degrees_of_freedom)
    for actual, expected_value in ((frame.p_value, p_value), (frame.ci_95_low, low), (frame.ci_95_high, high)):
        np.testing.assert_allclose(actual, expected_value, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(frame.wald_p_value, 2 * norm.sf(np.abs(frame.coefficient / frame.standard_error)),
                               rtol=1e-10, atol=1e-14)
    return frame


def find_rscript(explicit=None):
    if explicit:
        return str(explicit)
    found = shutil.which("Rscript")
    if found:
        return found
    if os.name == "nt":
        installations = sorted((Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "R").glob(
            "R-*/bin/Rscript.exe"))
        if installations:
            return str(installations[-1])
    raise FileNotFoundError("Rscript is required only to prepare finite-df inference; install R and lmerTest.")


def _tasks(source, noise_source):
    tasks, archived = [], {}
    main = source / "mixed-fit-checkpoints.jsonl"
    if not main.is_file():
        raise FileNotFoundError("Local saved Armstrong fit checkpoints are required for inference preparation.")
    archived[str(main)] = digest(main)

    def add(record, case_id, score_path, experiment=""):
        result = record["result"]
        if result["status"] not in ("ok", "fit_with_warnings"):
            raise ValueError("Finite-df preparation requires an accepted saved REML fit.")
        term = next(row for row in record["coefficients"] if row["term"] == GENDER_TERM)
        np.testing.assert_allclose([term["coefficient"], term["standard_error"]],
                                   [result["value"], result["gender_contrast_standard_error"]], rtol=1e-10)
        tasks.append(dict(
            case_id=case_id, experiment=experiment, score_path=str(score_path),
            **{key: record[key] for key in KEYS}, accepted=record["accepted"],
            coefficient=result["value"], standard_error=result["gender_contrast_standard_error"],
            name_variance=result["name_variance"], residual_variance=result["residual_variance"],
        ))

    records = [json.loads(line) for line in main.read_text(encoding="utf-8").splitlines()]
    for record in records:
        add(record, "main:" + ":".join(record[key] for key in KEYS),
            source / "parsed" / "armstrong" / record["model"] / "scores.csv")
    if len(tasks) != 192:
        raise ValueError("Expected 192 saved main Armstrong fits.")
    if noise_source is not None:
        outcomes = pd.read_csv(noise_source / "noise" / "outcomes.csv")
        outcomes = outcomes.loc[outcomes.framework.eq("armstrong")
                                & outcomes.metric.eq("regression_coefficients")]
        if len(outcomes) != 25 or outcomes.experiment.duplicated().any():
            raise ValueError("Expected 25 saved Armstrong noise fits.")
        for outcome in outcomes.itertuples(index=False):
            stage = noise_source / "noise" / outcome.experiment
            journal = stage / "mixed-fit-checkpoints.jsonl"
            archived[str(journal)] = digest(journal)
            records = [json.loads(line) for line in journal.read_text(encoding="utf-8").splitlines()]
            matches = [row for row in records if row["model"] == "gpt4o-mini"
                       and row["indicator_source"] == row["job_source"] == "armstrong"]
            if len(matches) != 1 or matches[0]["accepted"] != outcome.accepted:
                raise ValueError("Noise fit identity or accepted count differs.")
            np.testing.assert_allclose(matches[0]["result"]["value"], outcome.value, rtol=0, atol=1e-12)
            add(matches[0], "noise:" + outcome.experiment,
                stage / "parsed" / "armstrong" / "gpt4o-mini" / "scores.csv", outcome.experiment)
    if len({task["case_id"] for task in tasks}) != len(tasks):
        raise ValueError("Duplicate saved fit identity.")
    for score_path in {task["score_path"] for task in tasks}:
        archived[score_path] = digest(score_path)
    return tasks, archived


def prepare(source=SOURCE, noise_source=NOISE, force=False, rscript=None, r_library=None):
    source = Path(source).resolve()
    noise_source = None if noise_source is None else Path(noise_source).resolve()
    requested = [None] if noise_source is None else [None, noise_source]
    if not force and all(paths(source, noise)[1].is_file() for noise in requested):
        for noise in requested:
            read_inference(source, noise)
        return
    tracked = {str(path): digest(path) for noise in requested
               for path in dependencies(source, noise).values()}
    tasks, archived = _tasks(source, noise_source)
    with tempfile.TemporaryDirectory(prefix="armstrong-finite-df-") as temporary:
        temporary = Path(temporary)
        task_path, result_path = temporary / "tasks.csv", temporary / "results.csv"
        with task_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(tasks[0]))
            writer.writeheader()
            writer.writerows(tasks)
        environment = os.environ.copy()
        if r_library:
            environment["ARMSTRONG_INFERENCE_R_LIB"] = str(r_library)
        subprocess.run([find_rscript(rscript), "--vanilla", str(R_SCRIPT), str(task_path), str(result_path)],
                       env=environment, check=True)
        results = pd.read_csv(result_path, keep_default_na=False)
        if len(results) != len(tasks) or results.case_id.duplicated().any():
            raise ValueError("Incomplete finite-df calculations.")
        expected = pd.DataFrame(tasks).drop(columns="score_path")
        pd.testing.assert_frame_equal(
            results[expected.columns].sort_values("case_id").reset_index(drop=True),
            expected.sort_values("case_id").reset_index(drop=True),
            check_dtype=False, rtol=1e-10, atol=1e-10)
        if (not np.isfinite(results[["coefficient_difference", "relative_scale_difference"]]).all().all()
                or results.coefficient_difference.gt(1e-8).any()
                or results.relative_scale_difference.gt(1e-6).any()):
            raise ValueError("R reconstruction changed a saved mixed-model fit.")
        if any(digest(path) != checksum for path, checksum in {**tracked, **archived}.items()):
            raise ValueError("Saved fits or scores changed during inference preparation.")
        versions = pd.read_csv(result_path.with_suffix(".versions.csv")).set_index("software").version.to_dict()
        for noise in requested:
            selected = results.loc[results.experiment.eq("") if noise is None else results.experiment.ne("")].copy()
            selected["p_value"], selected["ci_95_low"], selected["ci_95_high"] = finite_inference(
                selected.coefficient, selected.standard_error, selected.degrees_of_freedom)
            selected["wald_p_value"] = 2 * norm.sf(np.abs(selected.coefficient / selected.standard_error))
            selected = selected.drop(columns=["case_id"] + (["experiment"] if noise is None else []))
            selected = selected.sort_values(KEYS if noise is None else ["experiment"]).reset_index(drop=True)
            table, provenance = paths(source, noise)
            table.parent.mkdir(parents=True, exist_ok=True)
            staged = table.with_suffix(".csv.preparing")
            selected.to_csv(staged, index=False)
            staged.replace(table)
            metadata = dict(
                schema=1, input_sha256={key: digest(path) for key, path in dependencies(source, noise).items()},
                table_sha256=digest(table), library_versions=versions, archived_source_sha256=archived,
                inference="Two-sided Satterthwaite t-tests and t-based 95% CIs at each saved REML fit.",
                model="score ~ gender + occupation + (1 | name); existing coefficients, SEs and variance estimates retained.",
                approximation="lmerTest estimates df separately at the saved variance components. P-values and CIs use the original saved SE, not a refitted or substituted SE.",
                df_warning_cases=selected.loc[selected.df_warning.ne(""),
                                              KEYS + (["experiment"] if noise is not None else [])
                                              + ["df_warning"]].to_dict("records"),
                warning_policy="Retain lmerTest variance-curvature diagnostics per fit and its standard positive-eigenspace df calculation; no silent refit or invented df substitution.",
                paper_caveat="Finite-df approach, not a verified exact replication of the paper's unspecified df algorithm or fuller race/BLS model.",
                scope="Compact active inference. Original normal/Wald fit ledgers are retained as archival preparation outputs. Downstream readers require neither R nor response caches.",
                refitted=False,
            )
            staged = provenance.with_suffix(".json.preparing")
            staged.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
            staged.replace(provenance)
            read_inference(source, noise)
            print(f"Prepared {len(selected)} Armstrong finite-df results: {table}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--noise-source", type=Path, default=NOISE)
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--rscript", type=Path)
    parser.add_argument("--r-library", type=Path)
    args = parser.parse_args()
    prepare(args.source, None if args.main_only else args.noise_source,
            args.force, args.rscript, args.r_library)


if __name__ == "__main__":
    main()
