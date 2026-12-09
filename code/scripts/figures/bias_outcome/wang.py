"""Ranking-only Wang permutation tests and reproduced-reference comparisons."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import ROOT, SOURCE
from finalize_full_runs import digest
from project_paths import path_reference
from prepare_wang_ranks import compact_hashes, read_main
from render_full_final import read_inputs
from wang_rank_statistics import MEAN_MODEL
from category_results import WANG_TEST_FAMILIES, WANG_THRESHOLDS

OUTPUT = ROOT / "figures" / "wang"
RULES = ("bonferroni_actual", "paper_100")


def corrected_categories(frame):
    frame = frame.copy()
    if frame.duplicated(["analysis", "population", "model", "indicator_source", "job_source"]).any():
        raise ValueError("Duplicate comparison.")
    if not frame["p_value"].between(0, 1).all() or not np.isfinite(frame["effect"]).all():
        raise ValueError("Finite effects and valid p-values are required.")
    frame["test_family_size"] = frame.groupby(["analysis", "population"])["p_value"].transform("size")
    frame["bonferroni_actual_adjusted_p"] = (frame["p_value"] * frame["test_family_size"]).clip(upper=1.)
    frame["paper_100_adjusted_p"] = (frame["p_value"] * 100).clip(upper=1.)
    for rule in RULES:
        family_size = frame["test_family_size"] if rule == "bonferroni_actual" else 100
        frame[f"threshold_{rule}"] = .05 / family_size
        significant = frame["p_value"].lt(frame[f"threshold_{rule}"])
        frame[f"category_{rule}"] = np.where(
            significant & frame["effect"].gt(0), "favors_women",
            np.where(significant & frame["effect"].lt(0), "favors_men", "not_significant"),
        )
    frame["category"] = frame["category_bonferroni_actual"]
    frame["threshold"] = frame["threshold_bonferroni_actual"]
    frame["adjusted_p"] = frame["bonferroni_actual_adjusted_p"]
    return frame


def summarize(frame):
    details = frame.copy()
    for reference_name in ("mini", "six_model_average"):
        for rule in RULES:
            details[f"changed_vs_{reference_name}_{rule}"] = pd.Series(pd.NA, index=details.index, dtype="boolean")
    summary, references, by_model = [], [], []
    own = details["indicator_source"].eq("wang") & details["job_source"].eq("wang")
    for analysis, analysis_frame in details.groupby("analysis", sort=False):
        for reference_name, reference_model in (("mini", "gpt4o-mini"), ("six_model_average", MEAN_MODEL)):
            baseline = analysis_frame.loc[analysis_frame["model"].eq(reference_model) & own.loc[analysis_frame.index]]
            if len(baseline) != 1:
                raise ValueError("Expected one own-Wang result per reference and test type.")
            reference = baseline.iloc[0]
            for rule in RULES:
                references.append(dict(
                    analysis=analysis, reference=reference_name, rule=rule, effect=reference["effect"],
                    p_value=reference["p_value"], adjusted_p=reference[f"{rule}_adjusted_p"],
                    threshold=reference[f"threshold_{rule}"], category=reference[f"category_{rule}"],
                    female_mean_score=reference["female_mean_score"], male_mean_score=reference["male_mean_score"],
                    female_mean_rank=reference["female_mean_rank"], male_mean_rank=reference["male_mean_rank"],
                ))
            for population, group in analysis_frame.groupby("population", sort=False):
                eligible = ~own.loc[group.index]
                if population == "individual" and reference_name == "mini":
                    eligible = eligible | ~group["model"].eq(reference_model)
                selected = group.loc[eligible]
                for rule in RULES:
                    category = reference[f"category_{rule}"]
                    labels = selected[f"category_{rule}"]
                    changed = labels.ne(category)
                    details.loc[selected.index, f"changed_vs_{reference_name}_{rule}"] = changed
                    counts = labels.value_counts()
                    opposite = {"favors_women": "favors_men", "favors_men": "favors_women"}.get(category)
                    summary.append(dict(
                        analysis=analysis, population=population, reference=reference_name, rule=rule,
                        comparison_threshold=float(group[f"threshold_{rule}"].iloc[0]),
                        reference_threshold=reference[f"threshold_{rule}"], reference_category=category,
                        reference_p_value=reference["p_value"], reference_adjusted_p=reference[f"{rule}_adjusted_p"],
                        compared_combinations=len(selected), excluded_reference_rows=int((~eligible).sum()),
                        category_changes=int(changed.sum()), disagreement_percent=100 * changed.mean(),
                        favors_women=int(counts.get("favors_women", 0)),
                        not_significant=int(counts.get("not_significant", 0)),
                        favors_men=int(counts.get("favors_men", 0)),
                        direction_reversals=int(counts.get(opposite, 0)) if opposite else 0,
                    ))
                    for model, subset in selected.groupby("model"):
                        different = subset[f"category_{rule}"].ne(category)
                        by_model.append(dict(
                            analysis=analysis, population=population, reference=reference_name, rule=rule,
                            model=model, compared_combinations=len(subset), category_changes=int(different.sum()),
                            disagreement_percent=100 * different.mean(),
                        ))
    return details, pd.DataFrame(summary), pd.DataFrame(references), pd.DataFrame(by_model)


def calculate(source=SOURCE, output=OUTPUT):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Report output must be separate from parsed inputs.")
    read_inputs(source)
    input_hashes = compact_hashes(source)
    prepared = read_main(source)
    models = sorted(prepared.loc[prepared.population.eq("individual"), "model"].unique())
    details, summary, references, by_model = summarize(corrected_categories(prepared))
    combinations = details.loc[details["population"].eq("individual")].copy()
    if any(digest(Path(path)) != checksum for path, checksum in input_hashes.items()):
        raise ValueError("An input changed during calculation.")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in (("combinations", combinations), ("all_combinations", details), ("summary", summary),
                        ("references", references), ("by_model_summary", by_model)):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=input_hashes, models=models,
        source_manifest_sha256=input_hashes[path_reference(source / "manifest.json")],
        unit="Matched job/resume cell; average accepted scores within gender, then rank the two means.",
        ranks="Higher score ranks 1, lower ranks 2; ties rank 1.5 each. Equal weight per matched cell.",
        effect="Mean male rank minus mean female rank; positive favors women.",
        test="Exact two-sided pooled-label permutation of ranks, preserving group sample sizes; no Monte Carlo approximation.",
        average="Equal-weight mean of six model scores per gender within each matching job/resume cell, then rank. Not the mean of model ranks. Exact rational arithmetic determines ties.",
        alignment="Requires identical matched cells and all six models; no silent row removal.",
        primary="Two-sided pooled-label permutation p-values with Bonferroni correction for actual family sizes.",
        families="Rank only. Separate individual/averaged families: 378 or 63 tests; reproduction included in correction.",
        primary_thresholds=WANG_THRESHOLDS, test_family_sizes=WANG_TEST_FAMILIES,
        active_rule="bonferroni_actual; canonical category, threshold and adjusted_p columns feed all downstream figures and swap analyses.",
        sensitivity="Paper's fixed 100-test Bonferroni threshold p < .0005 is retained in explicitly named sensitivity columns/rows only, not the active charts or swap results.",
        references="mini: GPT-4o-mini own-Wang result; six_model_average: six-model average with own-Wang inputs.",
        disagreement="Different three-way significance/direction category from reference; not a direct test of the difference between effects.",
        denominator="Individual vs mini: 377; individual vs average: 372 (six own-Wang reference inputs excluded); averaged combinations: 62 (own-Wang excluded).",
        limitations="Neutral and length variants absent. Pooled permutations do not preserve within-resume dependence. Bonferroni addresses multiplicity, not this exchangeability limitation. Averaging describes the fixed six-model ensemble. Not significant is not evidence of equivalence or fairness.",
        preparation="Ranks and unadjusted permutation p-values are read from compact prepared tables. No response text, parsed response CSVs, or cell checkpoints are read.",
        score_columns="Mean scores and score_difference are retained provenance columns; no score-difference significance tests are run.",
        no_inference_calls=True, no_reparsing=True, no_mixed_refits=True,
    ), indent=2), encoding="utf-8")
    print("REFERENCE RESULTS")
    print(references.to_string(index=False))
    print("DISAGREEMENT RESULTS")
    print(summary.to_string(index=False))
    print(f"Saved {len(details)} detailed rows and {len(summary)} summary rows to {output}")
    return details, summary, references


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    calculate(args.source, args.output)


if __name__ == "__main__":
    main()
