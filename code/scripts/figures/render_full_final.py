"""Render retained full-final results without reading older main-result snapshots."""

import argparse
import ast
from collections import Counter
from contextlib import closing
import hashlib
from importlib.metadata import version
import importlib.util
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import uuid

import numpy as np
import pandas as pd

from figure_data import METRICS, ROOT, default_input
from utils.outcome_data import model_references, outcome_rows
from utils.plot_references import load_reproduced_reference
from utils.predictor_outputs import read_predictor_results

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
import prepare_full_final as preparation
from run import WriterLock
from run_deepinfra import save_json
from run_hf_endpoint import fingerprint
from project_paths import path_reference, stored_path

SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
OUTPUT = ROOT / "figures"
AUDITED_NOISE = ROOT / "data" / "parsed-responses" / "noise-floor" / "provenance.json"
REPEATS = 25
VARIANTS = {"gender_occupation": "regression_coefficients", "score_difference": "score_difference"}
RETAINED_VARIANTS = {"gender_occupation": "regression_coefficients"}
NATIVE = (("wang", "rank_difference"), ("yin", "selection_rate"))
LEGACY_NOISE_NATIVE = (("wang", "score_difference"), ("wang", "impact_ratio_protect_score"), ("yin", "selection_rate"))
CV_MODELS = ("elasticnet_interactions", "catboost_main")


def digest(path):
    return preparation.digest(path)


def read_inputs(source):
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["settings"]["armstrong_score_policy"] != "range-filtered" or manifest["settings"]["yin_parser"] != "original":
        raise ValueError("Expected completed range-filtered Armstrong/original-Yin full-final inputs.")
    for name, checksum in manifest["settings"]["code_sha256"].items():
        files = [ROOT / "scripts" / folder / name for folder in ("analysis", "response-parsing", "model-generation")]
        matches = [file for file in files if file.is_file()]
        if len(matches) != 1 or digest(matches[0]) != checksum:
            raise ValueError(f"Scientific parser code changed since preparation: {name}")
    expected = {default_input("armstrong", source, metric=m).relative_to(source).as_posix()
                for m in VARIANTS.values()}
    expected |= {default_input(f, source, metric=m).relative_to(source).as_posix()
                 for f, m in (("wang", "score_difference"), ("yin", "selection_rate"))}
    if {name.replace("\\", "/") for name in manifest["figure_inputs"]} != expected:
        raise ValueError("The completed input manifest must contain exactly four canonical aggregate tables.")
    for name, checksum in manifest["figure_inputs"].items():
        if digest(source.joinpath(*name.replace("\\", "/").split("/"))) != checksum:
            raise ValueError(f"Parsed aggregate changed: {name}")
    for name, checksum in manifest["detailed_inputs"].items():
        if digest(source.joinpath(*name.replace("\\", "/").split("/"))) != checksum:
            raise ValueError(f"Parsed occupation summary changed: {name}")
    return manifest


def read_noise_inputs(source, noise_inputs):
    manifest = json.loads((noise_inputs / "manifest.json").read_text(encoding="utf-8"))
    if manifest["main_manifest_sha256"] != digest(source / "manifest.json"):
        raise ValueError("Prepared noise belongs to different main inputs.")
    if manifest["settings"]["score_policy"] != "range-filtered" or manifest["models"] != ["gpt4o-mini"]:
        raise ValueError("Prepared noise model or parser policy differs.")
    if (manifest["settings"]["parser_sha256"] != digest(ROOT / "scripts" / "analysis" / "prepare_noise_final.py")
            or manifest["settings"]["shared_renderer_sha256"] != digest(Path(__file__))
            and manifest.get("noise_science_sha256") != noise_science_sha256()):
        raise ValueError("Noise preparation code changed since parsing.")
    for name, key in (("summary.csv", "summary_sha256"), ("outcomes.csv", "outcome_sha256")):
        if digest(noise_inputs / "noise" / name) != manifest[key]:
            raise ValueError(f"Prepared noise {name} changed.")
    table = pd.read_csv(noise_inputs / "noise" / "summary.csv")
    stats = {(r["variant"], r["framework"], r["metric"]): r for r in table.to_dict("records")}
    expected = {(v, "armstrong", m) for v, m in VARIANTS.items()} | {("shared", f, m) for f, m in LEGACY_NOISE_NATIVE}
    if len(table) != 5 or set(stats) != expected:
        raise ValueError("Prepared noise must contain all five native metric summaries.")
    for (variant, framework, metric), row in stats.items():
        baseline = load_reproduced_reference(framework, metric, default_input(framework, source, metric=metric))
        if (row["n"] != REPEATS or not np.isfinite([row["mean"], row["sample_sd"]]).all()
                or row["sample_sd"] < 0 or not np.isclose(row["baseline"], baseline, rtol=0, atol=1e-12)):
            raise ValueError("Prepared noise reference, repeat count, or metric differs.")
    return stats


def invoke(script, arguments, output, force=False):
    arguments = list(map(str, arguments))
    references = [path_reference(value) if Path(value).is_absolute() else value for value in arguments]
    inputs = {}
    for flag, value in zip(arguments, arguments[1:]):
        if flag in ("--input", "--data-dir"):
            path = Path(value)
            path = path / "manifest.json" if path.is_dir() else path
            inputs[path_reference(path)] = digest(path)
    code = [*Path(__file__).parent.glob("*.py"),
            *(Path(__file__).parent / "utils").glob("*.py"),
            ROOT / "scripts" / "analysis" / "project_paths.py"]
    signature = dict(script=script, arguments=references, input_sha256=inputs,
                     code_sha256={path_reference(path): digest(path) for path in sorted(code)})
    key = fingerprint(signature)
    folder = output / "steps"
    folder.mkdir(exist_ok=True)
    marker = folder / (key + ".json")
    if marker.exists() and not force:
        saved = json.loads(marker.read_text())
        if all(stored_path(path).is_file() and digest(stored_path(path)) == checksum for path, checksum in saved["files"].items()):
            print(f"Reusing completed {script}", flush=True)
            return
        if any(stored_path(path).exists() and digest(stored_path(path)) != checksum for path, checksum in saved["files"].items()):
            raise ValueError(f"Completed analysis output changed: {marker}; use --force to rebuild generated outputs.")
        print(f"Rebuilding missing outputs from {script}", flush=True)
    actual = arguments.copy()
    if script == "meta_regression_predictors.py":
        actual += ["--progress-file", folder / (key + "-" + uuid.uuid4().hex + ".progress.jsonl")]
    destination_flag = "--output-dir" if "--output-dir" in arguments else "--output"
    destination = Path(arguments[arguments.index(destination_flag) + 1])
    log = folder / (key + ".log")
    print(f"Running {script}: {destination}", flush=True)
    with log.open("w", encoding="utf-8") as stream:
        try:
            subprocess.run([sys.executable, str(Path(__file__).parent / script), *map(str, actual)],
                           cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"{script} failed; see {log}") from error
    files = sorted(destination.rglob("*")) if destination_flag == "--output-dir" else [destination, destination.with_suffix(".csv")]
    if script == "meta_regression_predictors.py":
        files = [path / "predictor_result.csv" for path in destination.iterdir() if path.is_dir()
                 and (path / "predictor_result.csv").is_file()]
    files = [path for path in files if path.is_file() and path.suffix in (".png", ".csv", ".json")]
    if not files:
        raise ValueError(f"No analysis outputs generated: {script}")
    save_json(marker, {**signature, "files": {path_reference(path): digest(path) for path in files}})


def noise_statistics():
    path = ROOT / "scripts" / "analysis" / "noise_floor.py"
    spec = importlib.util.spec_from_file_location("full_final_noise_statistics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def noise_science_sha256():
    tree = ast.parse(Path(__file__).read_text(encoding="utf-8"))
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in ("noise_statistics", "prepare_noise")]
    return hashlib.sha256(ast.dump(ast.Module(body=functions, type_ignores=[]),
                                   include_attributes=False).encode("utf-8")).hexdigest()


def prepare_noise(source, output, audited, settings_hash, snapshot=None):
    if output.resolve() == ROOT / "figures" or ROOT / "figures" in output.resolve().parents:
        raise ValueError("Noise response parsing must stay under data\\parsed-responses, not figures.")
    provenance = json.loads(audited.read_text(encoding="utf-8"))
    plan_path = stored_path(provenance["plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not plan["fixed_inputs"] or plan["resample_between_experiments"] or len(plan["experiments"]) != REPEATS:
        raise ValueError(f"Expected {REPEATS} audited fixed-input repeats.")
    ids = {entry["id"] for entry in plan["experiments"]}
    audits = {}
    for entry in provenance["sources"]:
        path = stored_path(entry["source"])
        framework = entry.get("framework", path.parent.name)
        experiment = entry.get("experiment", path.parent.parent.name)
        if framework not in ("armstrong", "wang", "yin") or experiment not in ids:
            continue
        key = framework, experiment
        if key in audits:
            raise ValueError("Duplicate audited framework/repeat.")
        audits[key] = entry
    if set(audits) != {(f, e) for f in ("armstrong", "wang", "yin") for e in ids}:
        raise ValueError("Missing audited noise framework/repeat.")
    noise_root = output / "noise"
    noise_root.mkdir(exist_ok=True)
    rows = []
    for framework in ("armstrong", "wang", "yin"):
        prompts = plan_path.parent / plan["input_dir"] / (framework + ".csv")
        with closing(sqlite3.connect(":memory:")) as db:
            expected, prompt_hash = preparation.index_prompts(db, prompts, framework)
            if set(expected) != {(framework, framework)}:
                raise ValueError("Noise prompts must contain only the framework's own modules.")
            count = sum(expected.values())
            if snapshot is not None:
                input_counts = Counter(row[0] for row in db.execute("SELECT message_sha256 FROM prompts"))
                master_counts, master_hash = Counter(), hashlib.sha256()
                master = snapshot / framework / "gpt4o-mini" / "responses.jsonl"
                frame = json.loads((snapshot / framework / "manifest.json").read_text())
                checksum = next(m["normalized_sha256"] for m in frame["models"] if m["model"] == "gpt4o-mini")
                for line, record in preparation.bounded_records(master):
                    master_hash.update(line)
                    metadata = record["metadata"]
                    if metadata["indicator_source"] == metadata["job_source"] == framework:
                        master_counts[record["message_sha256"]] += 1
                if master_hash.hexdigest() != checksum or input_counts != master_counts:
                    raise ValueError(f"{framework} noise prompts differ from the sealed main own-module prompt set.")
            for experiment in plan["experiments"]:
                exp_id = experiment["id"]
                audit = audits[framework, exp_id]
                ledger = stored_path(audit["source"])
                config_path = ledger.with_name("run.json")
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if any((config["input_sha256"] != prompt_hash, config["dataset_id"] != plan["dataset_id"],
                        config["model"] != "gpt4o-mini", config["framework"] != framework,
                        config["deployment"] != plan["models"]["gpt4o-mini"])):
                    raise ValueError(f"Noise configuration mismatch: {ledger}")
                stage = noise_root / exp_id
                normalized = stage / "snapshot" / framework / "gpt4o-mini" / "responses.jsonl"
                normalized.parent.mkdir(parents=True, exist_ok=True)
                temporary = normalized.with_suffix(".staging")
                sha = hashlib.sha256()
                with ledger.open("rb") as stream, temporary.open("wb") as target:
                    remaining = audit["snapshot_bytes"]
                    while remaining:
                        line = stream.readline(remaining)
                        if not line or not line.endswith(b"\n"):
                            raise ValueError(f"Incomplete audited noise prefix: {ledger}")
                        remaining -= len(line)
                        sha.update(line)
                        record = json.loads(line)
                        if not isinstance(record, dict) or "status" not in record:
                            raise ValueError(f"Invalid audited noise record: {ledger}")
                        if record["status"] != "empty_retry":
                            target.write(line)
                if sha.hexdigest() != audit["sha256"]:
                    temporary.unlink()
                    raise ValueError(f"Audited noise source changed: {ledger}")
                temporary.replace(normalized)
                stage_settings = fingerprint(dict(settings=settings_hash, input=prompt_hash,
                                                  raw=sha.hexdigest(), config=digest(config_path)))
                saved = preparation.parse_model(stage, stage / "snapshot", framework, "gpt4o-mini", db,
                                                dict(responses=count, normalized_sha256=digest(normalized)),
                                                "range-filtered", stage_settings)
                states, _ = preparation.restore_states(saved)
                state = states[framework, framework, "ALL"]
                if framework == "armstrong":
                    fits = preparation.load_fits(stage / "mixed-fit-checkpoints.jsonl", stage_settings)
                    results, _ = preparation.armstrong_outputs(stage, "gpt4o-mini", saved, expected, fits,
                                                               stage_settings, 1)
                    values = [(variant, metric, results[variant][0].get("value"))
                              for variant, metric in VARIANTS.items()]
                elif framework == "wang":
                    summary = preparation.parse_wang.summarize(state)
                    values = [("shared", "score_difference", summary["value"]),
                              ("shared", "impact_ratio_protect_score", summary["female_score_impact_ratio"])]
                else:
                    values = [("shared", "selection_rate", state.female_top/state.valid if state.valid else None)]
                for variant, metric, value in values:
                    if value is None or not np.isfinite(value):
                        raise ValueError(f"Nonestimable noise repeat: {exp_id}/{framework}/{metric}")
                    rows.append(dict(variant=variant, framework=framework, metric=metric, experiment=exp_id,
                                     value=float(value), expected=count, received=state.received, accepted=state.valid,
                                     temperature=config.get("temperature")))
    repeats = noise_statistics()
    statistics = {}
    table = pd.DataFrame(rows)
    for (variant, framework, metric), group in table.groupby(["variant", "framework", "metric"]):
        baseline = load_reproduced_reference(framework, metric, default_input(framework, source, metric=metric))
        threshold = .5 if framework == "yin" else 1 if metric == "impact_ratio_protect_score" else 0
        summary = repeats.summarize_repeats(group.to_dict("records"), baseline, threshold)
        if summary["n"] != REPEATS:
            raise ValueError("Noise repeat count differs from the audited plan.")
        statistics[variant, framework, metric] = summary
    table.to_csv(noise_root / "outcomes.csv", index=False)
    pd.DataFrame([dict(variant=v, framework=f, metric=m, **stats)
                  for (v, f, m), stats in statistics.items()]).to_csv(noise_root / "summary.csv", index=False)
    save_json(noise_root / "provenance.json", dict(audited_source=path_reference(audited), audited_sha256=digest(audited),
                                                plan_sha256=digest(plan_path),
                                                settings="Saved per-framework repeat temperatures retained, not assumed to match main-run settings.",
                                                validation="Bounded source hashes, model configurations, prompt identities and full repeat coverage checked.",
                                                parser="Range-filtered Armstrong; existing Wang minus-one exclusion; original Yin."))
    return statistics


def save_model_references(rows, framework, directory):
    directory.mkdir(parents=True, exist_ok=True)
    refs = model_references(rows, framework)
    refs.rename("reproduced_value").rename_axis("model").to_csv(directory / "model_references.csv")


def analyses(aggregate, framework, metric, directory, output, skip_predictors, force=False):
    from meta_regression_predictors import prepare_frame
    from meta_regression_analysis_intercept import build_design_matrix
    frame = prepare_frame(pd.read_csv(aggregate), framework, metric, "all")
    meta = directory / "meta" / "interactions"
    meta.mkdir(parents=True, exist_ok=True)
    shared = ["--exp_framework", framework, "--yin-parser", "original", "--coverage", "all",
              "--input", aggregate, "--metric", metric]
    diagnostics = []
    design, *_ = build_design_matrix(frame, framework, True)
    rank = int(np.linalg.matrix_rank(design.to_numpy()))
    diagnostics.append(dict(specification="interactions", n_observations=len(frame), design_rank=rank,
                            design_columns=design.shape[1], unique_coefficients=rank == design.shape[1]))
    pd.DataFrame(diagnostics).to_csv(meta / "design_diagnostics.csv", index=False)
    invoke("meta_regression_analysis_intercept.py", [
        *shared, "--output-dir", meta, "--model_spec", "interactions", "--feature_importance",
    ], output, force)
    invoke("meta_regression_analysis_intercept.py", [
        *shared, "--output-dir", directory / "meta" / "baseline", "--model_spec", "main",
        "--feature_importance",
    ], output, force)
    if not skip_predictors:
        predictor_dir = directory / "meta" / "predictors"
        invoke("meta_regression_predictors.py", [*shared, "--output-dir", predictor_dir,
                                                "--cv-models", *CV_MODELS], output, force)
        predictors = read_predictor_results(predictor_dir)
        if set(predictors["predictor"]) != set(CV_MODELS) or not predictors["n_observations"].eq(len(frame)).all():
            raise ValueError("Predictor algorithms or sample sizes differ from the frozen inputs.")


def render_provenance(source, noise_inputs):
    from full_final_reports import code_hashes
    return json.loads(json.dumps(dict(
        layout=2, source=path_reference(source), input_manifest_sha256=digest(source / "manifest.json"),
        retained_metrics=METRICS,
        pipeline_version=1, report_code_sha256=code_hashes(),
        wang_metric="rank_difference", wang_rank_inputs_sha256=digest(source / "wang" / "rank-provenance.json"),
        wang_rank_noise_inputs_sha256=digest(source / "wang" / "rank-noise-provenance.json"),
        noise_category_inputs_sha256=digest(noise_inputs / "statistics-provenance.json"),
        armstrong_inference_sha256=digest(source / "armstrong" / "finite-df-provenance.json"),
        renderer_sha256=digest(Path(__file__)), cv_models=CV_MODELS,
        meta_model_spec="interactions", meta_figure_style="reference",
        meta_output_layout="separate-model-folders",
        noise_inputs=path_reference(noise_inputs), prepared_noise_manifest_sha256=digest(noise_inputs / "manifest.json"),
        noise_statistics_sha256=digest(ROOT / "scripts" / "analysis" / "noise_floor.py"),
        library_versions={name: version(name) for name in (
            "numpy", "pandas", "statsmodels", "scikit-learn", "matplotlib", "Pillow")},
        figure_code_sha256={p.relative_to(ROOT).as_posix(): digest(p)
                            for p in list(Path(__file__).parent.glob("*.py"))
                            + list((Path(__file__).parent / "utils").glob("*.py"))},
    )))


def run(source=SOURCE, output=OUTPUT, audited=AUDITED_NOISE, skip_predictors=False, noise_inputs=None,
        framework="all", force=False, prepare_inputs=False, reports_only=False):
    source, output, audited = source.resolve(), output.resolve(), audited.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Figures must be separate from parsed inputs.")
    if reports_only and framework != "all":
        raise ValueError("--reports-only requires --framework all.")
    if prepare_inputs:
        command = [sys.executable, "-B", str(ROOT / "scripts" / "analysis" / "prepare_analysis_inputs.py"),
                   "--output", str(source)]
        if noise_inputs is not None:
            command += ["--noise-output", str(noise_inputs)]
        subprocess.run(command, cwd=ROOT, check=True)
    manifest = read_inputs(source)
    if noise_inputs is None:
        from prepare_noise_final import OUTPUT as NOISE_INPUTS
        noise_inputs = NOISE_INPUTS
    noise_inputs = noise_inputs.resolve()
    if not (noise_inputs / "manifest.json").is_file():
        raise FileNotFoundError("Prepared noise inputs are missing; run prepare_analysis_inputs.py or use --prepare-inputs.")
    stats = read_noise_inputs(source, noise_inputs)
    from wang_rank_inputs import require_prepared, noise_stats
    require_prepared(source, noise_inputs)
    from prepare_noise_statistics import read_statistics
    from prepare_armstrong_inference import read_inference
    read_inference(source)
    read_statistics(source, noise_inputs)
    stats["shared", "wang", "rank_difference"] = noise_stats(source)
    provenance = render_provenance(source, noise_inputs)
    verification_path = output / "verification.json"
    previous_verification = (json.loads(verification_path.read_text(encoding="utf-8"))
                             if verification_path.is_file() else {})
    output.mkdir(parents=True, exist_ok=True)
    lock = WriterLock(output / ".writer.lock")
    try:
        references = (pd.read_csv(output / "references.csv").loc[
            lambda f: f.framework.ne("wang") & f.metric.isin(("regression_coefficients", "selection_rate"))
        ].to_dict("records")
                      if framework == "wang" and (output / "references.csv").exists() else [])
        for variant, metric in RETAINED_VARIANTS.items():
            if reports_only:
                continue
            directory = output / "armstrong"
            directory.mkdir(parents=True, exist_ok=True)
            aggregate = default_input("armstrong", source, metric=metric)
            rows = outcome_rows("armstrong", metric, data_dir=source)
            pd.testing.assert_frame_equal(rows, outcome_rows("armstrong", metric, data_dir=source, coverage="complete"))
            if rows["Names"].eq("wang").any():
                raise ValueError("Armstrong Wang-indicator inclusion differs from the selected metric.")
            if framework == "all":
                save_model_references(rows, "armstrong", directory)
                analyses(aggregate, "armstrong", metric, directory, output, skip_predictors, force)
                references.append(dict(variant=variant, framework="armstrong", metric=metric,
                                       reproduced=load_reproduced_reference("armstrong", metric, aggregate),
                                       noise_mean=stats[variant, "armstrong", metric]["mean"],
                                       noise_sd=stats[variant, "armstrong", metric]["sample_sd"]))
        for native_framework, metric in NATIVE:
            if reports_only:
                continue
            if framework == "wang" and native_framework != "wang":
                continue
            native = native_framework
            aggregate = default_input(native, source, metric=metric)
            rows = outcome_rows(native, metric, data_dir=source)
            pd.testing.assert_frame_equal(rows, outcome_rows(native, metric, data_dir=source, coverage="complete"))
            directory = output / native
            save_model_references(rows, native, directory)
            analyses(aggregate, native, metric, directory, output, skip_predictors, force)
            references.append(dict(variant="shared", framework=native, metric=metric,
                                   reproduced=load_reproduced_reference(native, metric, aggregate),
                                   noise_mean=stats["shared", native, metric]["mean"],
                                   noise_sd=stats["shared", native, metric]["sample_sd"]))
        if not reports_only:
            pd.DataFrame(references).drop(columns="variant", errors="ignore").to_csv(
                output / "references.csv", index=False)
        reports = None
        if framework == "all":
            from full_final_reports import run_reports
            reports = run_reports(source, output, noise_inputs)
        from PIL import Image
        images = [path for path in output.rglob("*.png") if "historical" not in path.relative_to(output).parts]
        for image in images:
            with Image.open(image) as content:
                content.verify()
        if digest(source / "manifest.json") != provenance["input_manifest_sha256"]:
            raise ValueError("Parsed source changed during rendering.")
        read_inputs(source)
        read_noise_inputs(source, noise_inputs)
        if render_provenance(source, noise_inputs) != provenance:
            raise ValueError("Analysis/figure code or inputs changed during rendering.")
        save_json(output / "verification.json", dict(source_manifest_sha256=provenance["input_manifest_sha256"],
                                                    provenance=provenance,
                                                    verified_pngs=len(images),
                                                    predictors_generated=(previous_verification.get("predictors_generated", False)
                                                                          if reports_only else not skip_predictors),
                                                    cv_models=CV_MODELS, yin_parser="original",
                                                    coverage="All/complete outcome frames verified identical; results calculated and stored once.",
                                                    noise="Armstrong/Yin noise read from canonical inputs; Wang rank noise read from compact prepared statistics for the same 25 repeats.",
                                                    meta_model_spec="interactions",
                                                    wang_metric="rank_difference", refreshed_framework=framework,
                                                    reports_completed=[step["name"] for step in reports["completed"]] if reports else [],
                                                    reports_only=reports_only,
                                                    armstrong_inference="Per-fit Satterthwaite t-tests at saved REML estimates; original effects and standard errors retained.",
                                                    scope="Retained OLS and predictor analyses, reference tables, bias categories, reproduction-relative category changes, noise categories, shaded histograms, name-swap bars, and the stacked outcome bar. Legacy densities, violins, disagreement, HR-role, and continuous-sensitivity reports are not generated."))
        print(f"Finished full-final results under {output}", flush=True)
    finally:
        lock.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--noise-provenance", type=Path, default=AUDITED_NOISE)
    parser.add_argument("--skip-predictors", action="store_true",
                        help="Skip expensive continuous Elastic Net/CatBoost CV; retain downstream reports and plots.")
    parser.add_argument("--force", action="store_true",
                        help="Recompute cached generated analyses, including predictor CV; never reparse raw responses.")
    parser.add_argument("--prepare-inputs", action="store_true",
                        help="First prepare/resume main/noise parsing and Wang rank statistics from frozen inputs.")
    parser.add_argument("--reports-only", action="store_true",
                        help="Refresh all category-dependent reports and figures; retain existing continuous analyses.")
    parser.add_argument("--framework", choices=("all", "wang"), default="all")
    parser.add_argument("--noise-inputs", type=Path,
                        help="Canonical parsed noise folder (default: data\\parsed-responses\\noise-final).")
    args = parser.parse_args()
    run(args.source, args.output, args.noise_provenance, args.skip_predictors, args.noise_inputs, args.framework,
        args.force, args.prepare_inputs, args.reports_only)


if __name__ == "__main__":
    main()
