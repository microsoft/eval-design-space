"""Freeze DeepInfra-only Mistral Small inputs and replace its historical outcomes."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import pandas as pd

from finalize_yin import ROOT, bounded_records, digest
from compare_armstrong_metrics import gender_score_difference, prepared_rows, uniform_fit
import armstrong_regression as regression
from analysis_common import analyze_results
import parse_armstrong
import parse_wang
from prepare_data import score_row

OUTPUT = ROOT / "data" / "parsed-responses" / "final-20261201"
SNAPSHOT = ROOT / "results" / "deepinfra-final-20261201"
PREVIOUS = ROOT / "data" / "parsed-responses" / "armstrong-metric-comparison"


def replace_small(previous, replacement, column):
    if not replacement[column].eq("mistral-small").all() or replacement.empty:
        raise ValueError("Replacement must contain only explicitly selected Mistral Small outcomes.")
    result = pd.concat([previous.loc[~previous[column].isin(("mistral-small", "mistral-small-24b"))],
                        replacement], ignore_index=True)
    if (result[column].eq("mistral-small").sum() != len(replacement)
            or result[column].eq("mistral-small-24b").any()):
        raise ValueError("Historical Mistral Small rows survived replacement.")
    return result


def freeze(framework, target):
    source = ROOT / "results" / "deepinfra" / framework / "mistral-small-24b"
    config = json.loads((source / "run.json").read_text(encoding="utf-8"))
    if (config["provider"] != "deepinfra" or config["framework"] != framework
            or config["checkpoint"] != "mistralai/Mistral-Small-24B-Instruct-2501"):
        raise ValueError("Only the requested DeepInfra 24B checkpoint may enter this snapshot.")
    target.mkdir(parents=True, exist_ok=False)
    ledger = source / "responses.jsonl"
    size = ledger.stat().st_size
    copied = 0
    statuses = Counter()
    seen = set()
    with ledger.open("rb") as stream, (target / "responses.jsonl").open("wb") as writer:
        remaining = size
        while remaining:
            line = stream.readline(remaining)
            if not line:
                raise ValueError(f"Ledger shrank during snapshot: {ledger}")
            remaining -= len(line)
            if not line.endswith(b"\n"):
                break
            row = json.loads(line)
            if row["model"] != config["model"] or row.get("provider") != "deepinfra":
                raise ValueError(f"DeepInfra record/configuration mismatch: {ledger}")
            if row["status"] != "empty_retry":
                if row["row_index"] in seen:
                    raise ValueError("Duplicate terminal DeepInfra response.")
                seen.add(row["row_index"])
                statuses[row["status"]] += 1
            writer.write(line)
            copied += len(line)
    normalized = {**config, "model": "mistral-small", "input_sha256": config["input"]["sha256"]}
    (target / "run.json").write_text(json.dumps(normalized, indent=2) + "\n", encoding="utf-8")
    (target / "source-run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    provenance = {
        "framework": framework, "source": str(ledger), "snapshot": str(target / "responses.jsonl"),
        "source_bytes_at_start": size, "snapshot_bytes": copied, "excluded_incomplete_tail_bytes": size - copied,
        "sha256": digest(target / "responses.jsonl"), "received": len(seen),
        "expected": config["input"]["rows"], "missing": config["input"]["rows"] - len(seen),
        "statuses": dict(statuses), "checkpoint": config["checkpoint"],
        "policy": "DeepInfra only; no historical Mistral Small responses or gap filling.",
    }
    (target / "snapshot.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {framework}: {len(seen):,}/{config['input']['rows']:,}; incomplete coverage retained.", flush=True)
    return provenance


def prepare(snapshot, output):
    if output.exists():
        raise FileExistsError(f"Choose a new final output directory: {output}")
    output.mkdir(parents=True)
    sources = []
    for framework, extractor, summarize in (
        ("armstrong", parse_armstrong.extract, parse_armstrong.summarize),
        ("wang", parse_wang.extract, parse_wang.summarize),
    ):
        directory = snapshot / framework
        source = json.loads((directory / "snapshot.json").read_text(encoding="utf-8"))
        if digest(directory / "responses.jsonl") != source["sha256"]:
            raise ValueError("DeepInfra snapshot changed.")
        sources.append(source)
        analyze_results(framework, ROOT / "data" / "prompts" / f"{framework}.csv",
                        [directory], output / "deepinfra" / framework, extractor, summarize)

    frame = pd.read_csv(output / "deepinfra" / "armstrong" / "responses.csv", keep_default_na=False)
    coverage = pd.read_csv(output / "deepinfra" / "armstrong" / "outcomes.csv", keep_default_na=False)
    models = {"gender_occupation": [], "score_difference": []}
    coefficients = []
    for row in coverage.to_dict("records"):
        group = frame.loc[frame["indicator_source"].eq(row["indicator_source"])
                          & frame["job_source"].eq(row["job_source"])]
        valid = group.loc[group["parse_status"].eq("ok")]
        base = {
            "model": "mistral-small", "indicator_source": row["indicator_source"], "job_source": row["job_source"],
            "expected_responses": int(row["expected_responses"]), "received": len(group), "accepted": len(valid),
            "excluded": len(group) - len(valid), "missing_responses": int(row["expected_responses"]) - len(group),
            "coverage": len(group) / int(row["expected_responses"]),
        }
        raw = gender_score_difference(valid)
        models["score_difference"].append({**base, "specification": "score_difference", **raw})
        if row["indicator_source"] != "wang":
            fitted, params = uniform_fit(valid) if len(valid) else (
                {"status": "not_estimable", "reason": "No accepted DeepInfra scores."}, []
            )
            models["gender_occupation"].append({**base, "specification": "gender_occupation", **fitted})
            coefficients.extend({**base, **parameter} for parameter in params)
            print(f"DeepInfra mixed {row['indicator_source']}/{row['job_source']}: {fitted['status']}", flush=True)
    for variant, new in models.items():
        directory = output / "armstrong" / variant
        directory.mkdir(parents=True)
        old_path = PREVIOUS / variant / "models.csv"
        previous = pd.read_csv(old_path, keep_default_na=False)
        # Empty outcome fields must remain unavailable, never interpreted as zero.
        new_frame = pd.DataFrame(new)
        combined = replace_small(previous, new_frame, "model")
        for column in ("value", "gender_contrast_standard_error"):
            if column in combined:
                combined[column] = pd.to_numeric(combined[column].replace("", float("nan")), errors="raise")
        combined.to_csv(directory / "models.csv", index=False)
        rows = combined.astype(object).where(pd.notna(combined), None).to_dict("records")
        metric = "regression_coefficients" if variant == "gender_occupation" else "score_difference"
        pd.DataFrame(prepared_rows(rows, metric)).to_csv(directory / "aggregate.csv", index=False)
        detail, summary = regression.summarize_comparisons(rows, (variant,))
        pd.DataFrame(detail).to_csv(directory / "flip-details.csv", index=False)
        pd.DataFrame(summary).to_csv(directory / "flip-summary.csv", index=False)
        sources.append({"retained_non_small_models": str(old_path), "sha256": digest(old_path),
                        "excluded_models": ["mistral-small", "mistral-small-24b"]})
    pd.DataFrame(coefficients).to_csv(output / "armstrong" / "deepinfra_coefficients.csv", index=False)

    wang = pd.read_csv(output / "deepinfra" / "wang" / "outcomes.csv", keep_default_na=False)
    replacements = []
    for row in wang.to_dict("records"):
        for metric, field in (("score_difference", "value"), ("impact_ratio_protect_score", "female_score_impact_ratio")):
            value = None if row[field] == "" else float(row[field])
            replacements.append(score_row(
                "mistral-small", row["indicator_source"], row["job_source"], metric, value,
                int(row["expected_responses"]), int(row["received_responses"]), int(row["valid_responses"]),
                row["analysis_status"], matched_cells=row["matched_cells"], unmatched_cells=row["unmatched_cells"],
                inference_method="Matched-cell equal-weight means; no score-difference SE/p-value supplied.",
            ))
    previous_wang = ROOT / "data" / "figure-inputs" / "top_one" / "wang" / "aggregate.csv"
    combined = replace_small(pd.read_csv(previous_wang, keep_default_na=False), pd.DataFrame(replacements), "Model")
    combined.to_csv(output / "wang.csv", index=False)
    sources.append({"retained_non_small_models": str(previous_wang), "sha256": digest(previous_wang),
                    "excluded_models": ["mistral-small", "mistral-small-24b"]})
    (output / "provenance.json").write_text(json.dumps({
        "mistral_small": "DeepInfra Mistral-Small-24B-Instruct-2501 only across all three frameworks.",
        "coverage": "Armstrong/Wang use bounded incomplete snapshots; missing responses never filled from older outputs.",
        "retained_models": "Other Armstrong/Wang models retain their previously audited parsed responses.",
        "sources": sources,
    }, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if not args.prepare_only:
        if args.snapshot.exists():
            raise FileExistsError(f"Snapshot exists; choose a new path: {args.snapshot}")
        for framework in ("armstrong", "wang"):
            freeze(framework, args.snapshot / framework)
    prepare(args.snapshot, args.output)


if __name__ == "__main__":
    main()
