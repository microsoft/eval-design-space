"""Count bias-category flips by module distance from each own-module reproduction."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from category_results import AXES, REPORTS, SOURCE, digest, load_experiments
from project_paths import path_reference

MODULES = ("model", "indicators", "jobs_resumes")
GROUPS = ["framework"]


def compare_to_reproduction(experiments, reference_model="gpt4o-mini"):
    if experiments.duplicated(list(AXES)).any():
        raise ValueError("Duplicate experiment identity.")
    if not experiments.code.isin((-1, 0, 1)).all():
        raise ValueError("Expected three-way category codes.")
    own = (experiments.indicators.eq(experiments.framework)
           & experiments.jobs_resumes.eq(experiments.framework)
           & experiments.model.eq(reference_model))
    references = experiments.loc[own, GROUPS + [*MODULES, "effect", "category", "code"]]
    if set(map(tuple, references[GROUPS].to_numpy())) != set(
            map(tuple, experiments[GROUPS].to_numpy())):
        raise ValueError("Expected one own-module reproduced reference in every framework.")
    references = references.rename(columns={
        column: f"reference_{column}" for column in references.columns if column not in GROUPS
    })
    comparisons = experiments.merge(references, on=GROUPS, how="left", validate="many_to_one")
    flags = []
    for module in MODULES:
        flag = f"changed_{module}"
        comparisons[flag] = comparisons[module].ne(comparisons[f"reference_{module}"])
        flags.append(flag)
    comparisons["n_changed_modules"] = comparisons[flags].sum(axis=1)
    comparisons["changed_module_names"] = [
        "+".join(module for module, changed in zip(MODULES, row) if changed)
        for row in comparisons[flags].itertuples(index=False, name=None)
    ]
    comparisons["is_reference"] = comparisons.n_changed_modules.eq(0)
    comparisons["category_change"] = comparisons.code.ne(comparisons.reference_code)
    comparisons["direction_reversal"] = comparisons.code.mul(comparisons.reference_code).eq(-1)
    comparisons["middle_crossing"] = comparisons.category_change & ~comparisons.direction_reversal
    rows = []
    for framework, group in comparisons.groupby("framework", sort=True):
        reference = group.loc[group.is_reference].iloc[0]
        alternatives = group.loc[~group.is_reference]
        total_flips = int(alternatives.category_change.sum())
        cumulative_flips = 0
        for distance in (1, 2, 3):
            shell = alternatives.loc[alternatives.n_changed_modules.eq(distance)]
            flips = int(shell.category_change.sum())
            cumulative_flips += flips
            rows.append(dict(
                framework=framework, reference_model=reference_model,
                reference_indicators=reference.reference_indicators,
                reference_jobs_resumes=reference.reference_jobs_resumes,
                reference_category=reference.reference_category, n_changed_modules=distance,
                compared_combinations=len(shell), category_changes=flips,
                flip_rate_percent=100 * flips / len(shell) if len(shell) else np.nan,
                share_of_all_flips_percent=100 * flips / total_flips if total_flips else np.nan,
                middle_crossings=int(shell.middle_crossing.sum()),
                direction_reversals=int(shell.direction_reversal.sum()),
                cumulative_category_changes=cumulative_flips,
                cumulative_share_of_all_flips_percent=(
                    100 * cumulative_flips / total_flips if total_flips else np.nan),
                total_compared_combinations=len(alternatives), total_category_changes=total_flips,
            ))
    return comparisons, pd.DataFrame(rows)


def calculate(reports=REPORTS, source=SOURCE, output=None, reference_model="gpt4o-mini"):
    reports, source = Path(reports).resolve(), Path(source).resolve()
    output = (Path(output).resolve() if output is not None
              else reports / "relative" / "reproduction_category_changes")
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Report output must be separate from canonical parsed inputs.")
    experiments, hashes = load_experiments(reports, source)
    comparisons, summary = compare_to_reproduction(experiments, reference_model)
    if any(digest(path) != checksum for path, checksum in hashes.items()):
        raise ValueError("An input changed during reproduction comparisons.")
    output.mkdir(parents=True, exist_ok=True)
    comparisons.to_csv(output / "comparisons.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=hashes,
        code_sha256={path_reference(path): digest(path) for path in
                     (Path(__file__), Path(__file__).with_name("category_results.py"))},
        reference=f"Each framework's own indicators and jobs/resumes with {reference_model}.",
        population="Individual experiments only; framework held fixed. Exclude only the single reference per framework, not all six own-input models.",
        modules=list(MODULES),
        distance="Number of module identities differing from the reference, not the number of steps along a swap path. Jobs/resumes are one bundled module.",
        flip="Any change in the retained three-way bias category, including middle crossings and direction reversals.",
        categories="Armstrong: saved mixed-model Satterthwaite t-test p < .05, with per-fit df. Wang: saved rank pooled-permutation p < .05/378, actual-family Bonferroni including the reference. Yin: four-fifths [4/9,5/9] only, endpoints inside.",
        flip_rate_percent="100 * flipped combinations at exactly k changes / all observed combinations at exactly k changes.",
        share_of_all_flips_percent="100 * flipped combinations at exactly k changes / all flipped nonreference combinations in that framework.",
        cumulative_share_of_all_flips_percent="Share of all flips at at most k changes; sum the exact-distance counts, without counting configurations twice.",
        weighting="Equal weight per observed configuration; no imputation or reweighting for different numbers of replacement choices.",
        zero_denominators="Undefined percentages are blank (NaN), not zero.",
        interpretation="Descriptive comparison to a fixed reproduction, not causal variance explained or evidence that all changed modules were necessary. More changed modules need not imply a higher flip rate.",
        middle="Not significant for Armstrong/Wang; within practical band for Yin. Neither proves absence of bias.",
        outcomes="One retained outcome and category definition per framework; no scenario column.",
        scope="No new response parsing, model calls, regression fits, or p-value calculations.",
    ), indent=2) + "\n", encoding="utf-8")
    print(summary[["framework", "n_changed_modules", "compared_combinations",
                   "category_changes", "share_of_all_flips_percent", "flip_rate_percent"]].to_string(index=False))
    print(f"\nSaved reproduction-relative comparisons to {output}")
    return comparisons, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=REPORTS,
                        help="Figure root containing the armstrong, wang and yin report folders.")
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--reference-model", default="gpt4o-mini")
    args = parser.parse_args()
    calculate(args.reports, args.source, args.output, args.reference_model)


if __name__ == "__main__":
    main()
