"""Classify saved fixed-input noise repeats without reparsing or refitting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import ROOT, SOURCE
from finalize_full_runs import digest
from project_paths import path_reference
from category_results import CODES, REPORTS, WANG_THRESHOLDS, load_experiments, statistical_category
from render_full_final import read_inputs, read_noise_inputs
from prepare_noise_statistics import input_hashes, read_statistics

NOISE = ROOT / "data" / "parsed-responses" / "noise-final"
OUTPUT = REPORTS / "relative" / "noise_bias_categories"


def calculate(source=SOURCE, noise_inputs=NOISE, reports=REPORTS, output=OUTPUT):
    source, noise_inputs, reports, output = map(
        lambda path: Path(path).resolve(), (source, noise_inputs, reports, output))
    if any(output == path or path in output.parents or output in path.parents
           for path in (source, noise_inputs)):
        raise ValueError("Noise-category outputs must be separate from parsed inputs.")
    read_inputs(source)
    read_noise_inputs(source, noise_inputs)
    main, tracked = load_experiments(reports, source)
    paths = [source / "manifest.json", noise_inputs / "manifest.json",
             noise_inputs / "noise" / "outcomes.csv"]
    tracked.update({path_reference(path): digest(path) for path in paths})
    main = main.loc[main.model.eq("gpt4o-mini")
                    & main.indicators.eq(main.framework) & main.jobs_resumes.eq(main.framework)]
    if len(main) != 3 or set(main.framework) != {"armstrong", "wang", "yin"}:
        raise ValueError("Expected one main own-module mini reference per framework.")
    outcomes = read_statistics(source, noise_inputs)
    tracked.update(input_hashes(source, noise_inputs))
    rows = []
    for reference in main.itertuples(index=False):
        repeats = outcomes.loc[outcomes.framework.eq(reference.framework)]
        if len(repeats) != 25 or repeats.experiment.duplicated().any():
            raise ValueError("Expected 25 unique noise repeats per framework.")
        for outcome in repeats.itertuples(index=False):
            fields = ["effect", "p_value"]
            if reference.framework == "armstrong":
                fields += ["standard_error", "degrees_of_freedom"]
            elif reference.framework == "wang":
                fields += ["matched_cells", "female_higher_cells", "male_higher_cells", "tied_cells"]
            result = {key: getattr(outcome, key) for key in fields}
            effect, p_value = result["effect"], result["p_value"]
            if not np.isfinite(effect) or (reference.framework != "yin" and not 0 <= p_value <= 1):
                raise ValueError("Invalid saved noise estimate.")
            if reference.framework == "yin":
                label = "favors_women" if effect > 5 / 9 else "favors_men" if effect < 4 / 9 else "within_band"
            else:
                threshold = .05 if reference.framework == "armstrong" else WANG_THRESHOLDS["individual"]
                label = statistical_category(np.array([effect]), np.array([p_value]), threshold)[0]
            code = CODES[label]
            rows.append(dict(framework=reference.framework, experiment=outcome.experiment, model="gpt4o-mini",
                             **result, category=label, code=code, reference_effect=reference.effect,
                             reference_p_value=reference.p_value, reference_category=reference.category,
                             reference_code=reference.code, category_change=code != reference.code,
                             direction_reversal=code * reference.code < 0,
                             temperature=outcome.temperature, accepted=outcome.accepted))
    frame = pd.DataFrame(rows).sort_values(["framework", "experiment"]).reset_index(drop=True)
    summaries = []
    for framework, group in frame.groupby("framework", sort=True):
        row = group.iloc[0]
        sample_sd = float(group.effect.std(ddof=1))
        summaries.append(dict(
            framework=framework, repeats=len(group), reference_effect=row.reference_effect,
            reference_p_value=row.reference_p_value, reference_category=row.reference_category,
            favors_women=int(group.code.eq(1).sum()), middle=int(group.code.eq(0).sum()),
            favors_men=int(group.code.eq(-1).sum()), category_changes=int(group.category_change.sum()),
            change_percent=100 * group.category_change.mean(),
            direction_reversals=int(group.direction_reversal.sum()),
            repeat_mean=float(group.effect.mean()), sample_sd=sample_sd,
            mean_standard_error=sample_sd / np.sqrt(len(group)),
            rmse=float(np.sqrt(np.mean(np.square(group.effect - group.reference_effect)))),
            minimum_effect=group.effect.min(), maximum_effect=group.effect.max(),
            minimum_p_value=group.p_value.min(), maximum_p_value=group.p_value.max(),
            repeat_temperatures=";".join(map(str, group.temperature.unique())),
        ))
    if any(digest(Path(path)) != checksum for path, checksum in tracked.items()):
        raise ValueError("Noise-category inputs changed during calculation.")
    output.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output / "repeats.csv", index=False)
    pd.DataFrame(summaries).to_csv(output / "summary.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=tracked, population="25 fixed-input own-module GPT-4o-mini repeats per framework.",
        armstrong="Compact saved simplified mixed-model Satterthwaite t-test p < .05, with per-fit df; no refits or response-cache reads.",
        wang="Prepared rank effects and exact pooled-label permutation p < .05/378, matching the main individual-config classification. The 25 diagnostic repeats are not a replacement 25-test correction family; no Wang response caches read.",
        yin="Female top-one rate, four-fifths [4/9,5/9], endpoints inside; not a significance test.",
        comparison="Three-way category changes versus the main own-module mini result, not a test of differences.",
        rmse="sqrt(mean((repeat effect - main own-module mini reference effect)^2)) across all 25 repeats. "
             "Uses each task's native outcome units, including probabilities rather than percentage points for Yin.",
        repeat_summary="repeat_mean is the mean effect across the 25 repeats; sample_sd uses ddof=1; "
                       "mean_standard_error=sample_sd/sqrt(25) describes uncertainty in that mean. "
                       "It is not the RMSE or a 95% confidence-interval half-width.",
        temperature="Saved repeat temperatures retained; an omitted Yin temperature is not assigned a value.",
        scope="Compact statistics only for all frameworks. No model calls, response-cache reads, or first-stage refits.",
    ), indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(summaries).to_string(index=False))
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--noise-inputs", type=Path, default=NOISE)
    parser.add_argument("--reports", type=Path, default=REPORTS,
                        help="Figure root containing the three framework category reports.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    calculate(args.source, args.noise_inputs, args.reports, args.output)


if __name__ == "__main__":
    main()
