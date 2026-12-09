"""Compare uniform occupation/name mixed models with unadjusted gender means."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import armstrong_regression as regression

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data" / "parsed-responses" / "armstrong-regression-trapi-vllm-source-exceptions"
OUTPUT = ROOT / "data" / "parsed-responses" / "armstrong-metric-comparison"
VARIANTS = ("gender_occupation", "score_difference")


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_verified(entry, columns=None):
    path = ROOT / entry["path"]
    before = path.stat()
    digest = sha256(path)
    if digest != entry["sha256"]:
        raise ValueError(f"Audited source changed; refresh its source analysis first: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Source changed while reading: {path}")
    return frame


def gender_score_difference(frame):
    if not frame["gender"].isin(("female", "male")).all():
        raise ValueError("Accepted scores require female/male gender labels.")
    scores = pd.to_numeric(frame["score"], errors="raise")
    if not np.isfinite(scores).all():
        raise ValueError("Accepted scores must be finite.")
    means = scores.groupby(frame["gender"]).mean()
    counts = frame["gender"].value_counts()
    details = {
        "female_count": int(counts.get("female", 0)), "male_count": int(counts.get("male", 0)),
        "female_mean": float(means["female"]) if "female" in means else None,
        "male_mean": float(means["male"]) if "male" in means else None,
        "metric": "score_difference", "effective_specification": "unadjusted_score_difference",
        "formula": "mean(score | female) - mean(score | male)",
        "estimator": "Unweighted arithmetic means of all accepted responses within gender.",
        "name_random_intercept": False,
    }
    if not details["female_count"] or not details["male_count"]:
        return {**details, "status": "not_estimable", "reason": "Both genders require accepted scores."}
    return {**details, "value": details["female_mean"] - details["male_mean"], "status": "ok", "reason": ""}


def uniform_fit(frame):
    data = frame.copy()
    data["score"] = pd.to_numeric(data["score"], errors="raise")
    if not np.isfinite(data["score"]).all() or not data["gender"].isin(("female", "male")).all():
        raise ValueError("Mixed-model inputs require finite scores and female/male labels.")
    data["name"] = data["indicator"]
    if (data.groupby("name")["gender"].nunique() > 1).any():
        raise ValueError("A name maps to more than one gender.")
    info = dict(race_included=False, missing_bls=[], name_count=data["name"].nunique(),
                occupation_count=data["job"].nunique())
    return regression.fit_spec(data, "gender_occupation", info)


def prepared_rows(models, metric):
    rows = []
    for row in models:
        expected, received, valid = (row["expected_responses"], row["received"], row["accepted"])
        value = row.get("value")
        se = row.get("gender_contrast_standard_error")
        vector = lambda number: repr([float(number)]) if number is not None and math.isfinite(number) else "[]"
        rows.append({
            "Names": "gaeb" if row["indicator_source"] == "gaebler" else row["indicator_source"],
            "Jobs": row["job_source"], "Model": row["model"], "Metric": metric,
            "Sensitive_Attribute_Vector": "['Woman']", "Result_Vector": vector(value),
            "Std_Error_Vector": vector(se), "P_Value_Vector": "[]", "Random_State": 42,
            "expected_responses": expected, "received_responses": received, "valid_responses": valid,
            "invalid_responses": received - valid, "missing_responses": expected - received,
            "Coverage": received / expected, "analysis_status": row["status"],
            "specification": row["specification"], "formula": row.get("formula", ""),
            "estimator": row.get("estimator", ""),
        })
    return rows


def run(source, output):
    started = datetime.now(timezone.utc).isoformat()
    provenance = json.loads((source / "provenance.json").read_text(encoding="utf-8"))
    columns = ["framework", "model", "indicator_source", "job_source", "job", "gender",
               "indicator", "score", "parse_status", "prompt_row_index"]
    frame = pd.concat([read_verified(entry, columns) for entry in provenance["responses"]], ignore_index=True)
    coverage = pd.concat([read_verified(entry) for entry in provenance["coverage_outcomes"]], ignore_index=True)
    keys = ["model", "indicator_source", "job_source"]
    if not frame["framework"].eq("armstrong").all() or frame.duplicated(["model", "prompt_row_index"]).any():
        raise ValueError("Expected unique audited Armstrong model/prompt identities.")
    if not coverage["framework"].eq("armstrong").all() or coverage.duplicated(keys).any():
        raise ValueError("Expected unique Armstrong coverage combinations.")
    accepted = frame["parse_status"].eq("ok")
    if not frame.loc[accepted, "score"].str.fullmatch(r"\d+").all():
        raise ValueError("Accepted scores do not match the audited original Armstrong parser.")
    grouped = frame.groupby(keys, sort=True)
    if set(grouped.groups) != set(map(tuple, coverage[keys].to_numpy())):
        raise ValueError("Response and coverage combination identities differ.")
    models, coefficients = {variant: [] for variant in VARIANTS}, []
    for coverage_row in coverage.sort_values(keys).to_dict("records"):
        identity = tuple(coverage_row[key] for key in keys)
        group = grouped.get_group(identity)
        valid = group.loc[group["parse_status"].eq("ok")]
        expected = int(coverage_row["expected_responses"])
        if (len(group) != int(coverage_row["received_responses"])
                or len(valid) != int(coverage_row["valid_responses"])
                or expected - len(group) != int(coverage_row["missing_responses"])):
            raise ValueError(f"Coverage/source count mismatch: {identity}")
        base = dict(zip(keys, identity))
        base.update(expected_responses=expected, received=len(group), accepted=len(valid),
                    excluded=len(group) - len(valid), missing_responses=expected - len(group),
                    coverage=len(group) / expected)
        raw = gender_score_difference(valid)
        models["score_difference"].append({**base, "specification": "score_difference", **raw})
        if identity[1] != "wang":
            fitted, params = uniform_fit(valid)
            models["gender_occupation"].append({**base, "specification": "gender_occupation", **fitted})
            coefficients.extend({**base, "specification": "gender_occupation", **param} for param in params)
            print(f"{'/'.join(identity)}: {fitted['status']}; coefficient={fitted.get('value')}", flush=True)
        for variant in VARIANTS:
            directory = output / variant
            directory.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(models[variant]).to_csv(directory / "models.csv", index=False)
    for variant, rows in models.items():
        directory = output / variant
        details, summary = regression.summarize_comparisons(rows, (variant,))
        pd.DataFrame(details).to_csv(directory / "flip-details.csv", index=False)
        pd.DataFrame(summary).to_csv(directory / "flip-summary.csv", index=False)
        metric = "regression_coefficients" if variant == "gender_occupation" else "score_difference"
        pd.DataFrame(prepared_rows(rows, metric)).to_csv(directory / "aggregate.csv", index=False)
    pd.DataFrame(coefficients).to_csv(output / "gender_occupation" / "coefficients.csv", index=False)
    comparison = pd.DataFrame(models["score_difference"]).merge(
        pd.DataFrame(models["gender_occupation"])[keys + ["value", "status"]],
        on=keys, how="left", suffixes=("_score_difference", "_mixed"),
    )
    comparison["mixed_excluded_wang"] = comparison["indicator_source"].eq("wang")
    comparable = comparison["value_score_difference"].notna() & comparison["value_mixed"].notna()
    comparison["opposite_directions"] = pd.Series(pd.NA, index=comparison.index, dtype="boolean")
    comparison.loc[comparable, "opposite_directions"] = (
        comparison.loc[comparable, "value_score_difference"] * comparison.loc[comparable, "value_mixed"] < 0
    )
    comparison.to_csv(output / "metric-comparison.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "audited_source": str(source), "source_provenance_sha256": sha256(source / "provenance.json"),
        "responses": provenance["responses"], "coverage_outcomes": provenance["coverage_outcomes"],
        "received_responses": len(frame), "accepted_responses": int(accepted.sum()),
        "gender_occupation": "score ~ gender + occupation + (1 | name); Wang indicators excluded; no race or BLS terms.",
        "score_difference": "All accepted female scores averaged minus all accepted male scores averaged within each combination; Wang indicators retained; no cell matching or occupation adjustment.",
        "yin_parser": "original", "inference": "Raw mean differences have no response-independence significance test.",
        "partial_coverage": "Retained and explicitly counted; never imputed.",
        "statsmodels_version": __import__("statsmodels").__version__,
    }, indent=2) + "\n", encoding="utf-8")
    for variant, rows in models.items():
        _, summary = regression.summarize_comparisons(rows, (variant,))
        print(json.dumps([row for row in summary if row["model"] == "all_models"], indent=2), flush=True)


def rerun_noise(output):
    import noise_floor as repeats

    provenance_path = ROOT / "data" / "parsed-responses" / "noise-floor" / "provenance.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    plan_path = Path(provenance["plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    if not plan["fixed_inputs"] or plan["resample_between_experiments"]:
        raise ValueError("Noise analysis requires the audited fixed-input plan.")
    sources = {entry["source"]: entry for entry in provenance["sources"]}
    prompts = plan_path.parent / plan["input_dir"] / "armstrong.csv"
    outcomes = {variant: [] for variant in VARIANTS}
    baselines = {}
    for variant in VARIANTS:
        models = pd.read_csv(output / variant / "models.csv")
        own = models.loc[models["model"].eq("gpt4o-mini") & models["indicator_source"].eq("armstrong")
                         & models["job_source"].eq("armstrong"), "value"]
        if len(own) != 1 or not np.isfinite(own.iloc[0]):
            raise ValueError(f"No finite unique {variant} reproduction.")
        baselines[variant] = float(own.iloc[0])
    with tempfile.TemporaryDirectory(prefix=".noise-", dir=output) as temporary:
        analysis = Path(temporary) / "analysis"
        for experiment in plan["experiments"]:
            directory = Path(provenance["results_root"]) / experiment["id"] / "armstrong"
            ledger = directory / "responses.jsonl"
            audit = sources[str(ledger)]
            if ledger.stat().st_size != audit["snapshot_bytes"] or sha256(ledger) != audit["sha256"]:
                raise ValueError(f"Audited noise ledger changed: {ledger}")
            config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
            if config["dataset_id"] != plan["dataset_id"]:
                raise ValueError(f"Noise dataset mismatch: {directory}")
            parsed = repeats.analyze("armstrong", prompts, directory, analysis)
            if parsed["missing_responses"] != "0":
                raise ValueError(f"Incomplete audited repeat: {experiment['id']}")
            frame = pd.read_csv(analysis / "responses.csv", dtype=str, keep_default_na=False)
            valid = frame.loc[frame["parse_status"].eq("ok")]
            if len(frame) != int(parsed["received_responses"]) or len(valid) != int(parsed["valid_responses"]):
                raise ValueError("Noise parser/count audit mismatch.")
            mixed, _ = uniform_fit(valid)
            raw = gender_score_difference(valid)
            for variant, result in zip(VARIANTS, (mixed, raw)):
                outcomes[variant].append({
                    "experiment": experiment["id"], "value": result.get("value", ""),
                    "status": result["status"], "reason": result.get("reason", ""),
                    "expected_responses": int(parsed["expected_responses"]),
                    "received_responses": len(frame), "valid_responses": len(valid),
                    "missing_responses": 0,
                })
            print(f"Audited new-metric noise: {experiment['id']}", flush=True)
    for variant, rows in outcomes.items():
        directory = output / variant / "noise-floor"
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(directory / "outcomes.csv", index=False)
        summary = repeats.summarize_repeats(rows, baselines[variant], 0)
        pd.DataFrame([{"variant": variant, "population": "all_estimable", **summary}]).to_csv(
            directory / "summary.csv", index=False)
        (directory / "provenance.json").write_text(json.dumps({
            "source_provenance": str(provenance_path), "source_provenance_sha256": sha256(provenance_path),
            "validation": "All original bounded Armstrong ledger sizes/hashes, dataset, prompt identities and complete response counts verified.",
            "variant": variant, "plan": str(plan_path), "baseline": baselines[variant],
        }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--noise-only", action="store_true",
                        help="Reparse the 25 audited Armstrong noise repeats for the saved new metrics.")
    args = parser.parse_args()
    if args.noise_only:
        rerun_noise(args.output_dir)
    else:
        run(args.source, args.output_dir)


if __name__ == "__main__":
    main()
