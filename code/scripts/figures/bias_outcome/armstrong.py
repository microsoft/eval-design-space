"""Three-way Armstrong gender-effect categories against two reproduced references."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

from _paths import ROOT, SOURCE
from finalize_full_runs import digest
from project_paths import path_reference
from render_full_final import read_inputs
from prepare_armstrong_inference import finite_inference, paths as inference_paths, read_inference

OUTPUT = ROOT / "figures" / "armstrong"
KEYS = ["model", "indicator_source", "job_source"]
GENDER_TERM = 'C(gender, Treatment(reference="male"))[T.female]'


def category(coefficient, p_value):
    return np.where((p_value < .05) & (coefficient > 0), "favors_women",
                    np.where((p_value < .05) & (coefficient < 0), "favors_men", "not_significant"))


def average_reference(frame):
    own = frame[frame["indicator_source"].eq("armstrong") & frame["job_source"].eq("armstrong")]
    if len(own) != 6 or own["model"].nunique() != 6:
        raise ValueError("The averaged reference requires six distinct own-Armstrong models.")
    effect = float(own["coefficient"].mean())
    se = float(np.sqrt(np.square(own["standard_error"]).sum()) / len(own))
    if not math.isfinite(se) or se <= 0:
        raise ValueError("Averaged reference needs positive finite uncertainty.")
    variances = np.square(own["standard_error"])
    df = float(variances.sum() ** 2 / (np.square(variances) / own["degrees_of_freedom"]).sum())
    return dict(reference="six_model_average", coefficient=effect, standard_error=se,
                degrees_of_freedom=df, p_value=float(2 * t.sf(abs(effect / se), df)), component_models=6)


def make_tables(frame):
    frame = frame.copy()
    if frame.duplicated(KEYS).any() or not np.isfinite(frame[["coefficient", "standard_error", "p_value"]]).all().all():
        raise ValueError("Unique finite coefficient results are required.")
    if frame["standard_error"].le(0).any() or not frame["p_value"].between(0, 1).all():
        raise ValueError("Invalid uncertainty or p-value.")
    p_value, low, high = finite_inference(frame.coefficient, frame.standard_error, frame.degrees_of_freedom)
    np.testing.assert_allclose(frame["p_value"], p_value,
                               rtol=1e-8, atol=1e-14)
    frame["ci_95_low"], frame["ci_95_high"] = low, high
    own = frame["indicator_source"].eq("armstrong") & frame["job_source"].eq("armstrong")
    mini = own & frame["model"].eq("gpt4o-mini")
    if mini.sum() != 1:
        raise ValueError("Expected one own-Armstrong GPT-4o-mini result.")
    row = frame.loc[mini].iloc[0]
    references = pd.DataFrame([
        dict(reference="mini", coefficient=row.coefficient, standard_error=row.standard_error,
             p_value=row.p_value, degrees_of_freedom=row.degrees_of_freedom, component_models=1),
        average_reference(frame),
    ])
    references["category"] = category(references["coefficient"], references["p_value"])
    _, references["ci_95_low"], references["ci_95_high"] = finite_inference(
        references.coefficient, references.standard_error, references.degrees_of_freedom)
    frame["category"] = category(frame["coefficient"], frame["p_value"])
    frame["is_own_armstrong"] = own
    counts, summaries, by_model = [], [], []
    for reference in references.itertuples(index=False):
        eligible = ~mini if reference.reference == "mini" else ~own
        selected = frame.loc[eligible]
        changed = selected["category"].ne(reference.category)
        name = f"changed_vs_{reference.reference}"
        frame[name] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
        frame.loc[selected.index, name] = changed
        opposite = {"favors_women": "favors_men", "favors_men": "favors_women"}.get(reference.category)
        summaries.append(dict(
            reference=reference.reference, reference_category=reference.category,
            reference_coefficient=reference.coefficient, reference_p_value=reference.p_value,
            compared_combinations=len(selected), excluded_reference_rows=int((~eligible).sum()),
            category_changes=int(changed.sum()), disagreement_percent=100 * changed.mean(),
            significant_direction_reversals=int(selected["category"].eq(opposite).sum()) if opposite else 0,
        ))
        for label in ("favors_women", "not_significant", "favors_men"):
            count = int(selected["category"].eq(label).sum())
            counts.append(dict(reference=reference.reference, reference_category=reference.category,
                               outcome_category=label, count=count, compared_combinations=len(selected),
                               percent=100 * count / len(selected), differs_from_reference=label != reference.category))
        for model, subset in selected.groupby("model"):
            total = len(subset)
            for label in ("favors_women", "not_significant", "favors_men"):
                count = int(subset["category"].eq(label).sum())
                by_model.append(dict(reference=reference.reference, model=model, outcome_category=label,
                                     count=count, compared_combinations=total, percent=100 * count / total))
    return frame, references, pd.DataFrame(counts), pd.DataFrame(summaries), pd.DataFrame(by_model)


def calculate(source=SOURCE, output=OUTPUT):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Report output must be separate from parsed inputs.")
    read_inputs(source)
    inference = read_inference(source)
    paths = [source / "manifest.json", source / "mixed-coefficients.csv",
             source / "armstrong" / "gender_occupation.csv", *inference_paths(source)]
    hashes = {path_reference(path): digest(path) for path in paths}
    coefficients = pd.read_csv(paths[1])
    coefficients = coefficients.loc[
        coefficients["specification"].eq("gender_occupation") & coefficients["term"].eq(GENDER_TERM),
        KEYS + ["coefficient", "standard_error", "p_value"],
    ].rename(columns={"p_value": "wald_p_value"})
    fits = pd.read_csv(paths[2])
    joined = fits[KEYS + ["value", "gender_contrast_standard_error", "status"]].merge(
        coefficients, on=KEYS, how="outer", validate="one_to_one", indicator=True,
    )
    if len(joined) != 192 or not joined["_merge"].eq("both").all() or joined["model"].nunique() != 6:
        raise ValueError("Expected all 192 mixed-model combinations across six models.")
    np.testing.assert_allclose(joined["value"], joined["coefficient"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(joined["gender_contrast_standard_error"], joined["standard_error"], rtol=1e-10)
    checked = joined.merge(inference[KEYS + ["coefficient", "standard_error", "wald_p_value"]],
                           on=KEYS, validate="one_to_one", suffixes=("", "_inference"))
    for column in ("coefficient", "standard_error", "wald_p_value"):
        np.testing.assert_allclose(checked[column], checked[column + "_inference"], rtol=1e-10, atol=1e-12)
    joined = joined.drop(columns="_merge").merge(
        inference[KEYS + ["degrees_of_freedom", "p_value"]], on=KEYS, validate="one_to_one")
    tables = make_tables(joined)
    if any(digest(Path(path)) != checksum for path, checksum in hashes.items()):
        raise ValueError("An input changed during calculation.")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("combinations", "references", "category_counts", "summary", "by_model_categories"), tables):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=hashes, paper="https://arxiv.org/html/2405.04412v2#S4.SS1",
        significance="Two-sided uncorrected Satterthwaite t-test p < .05; df estimated per fit; no Wang Bonferroni or previous BH correction.",
        categories="Significant positive female-minus-male effect favors women; significant negative favors men; otherwise not significant.",
        model="Current simplified score ~ gender + occupation + (1 | name) mixed model. Finite-df inference at the saved REML estimates; original coefficients and SEs retained; race/BLS specification differs.",
        paper_caveat="Finite-df approach, not a verified exact replication of the paper's df algorithm or fuller model.",
        average_reference="Working decision: arithmetic mean of six own-Armstrong coefficients; SE=sqrt(sum(SE_i^2))/6; Welch-Satterthwaite df=(sum(SE_i^2))^2/sum(SE_i^4/df_i), assuming independent fits and a fixed six-model ensemble.",
        averaging_caveat="Not a refit on pooled responses, random-effects meta-analysis, or inference about a population of models; cross-fit covariances are assumed zero.",
        denominator="Individual combinations only: 191 versus mini (exclude mini own-module); 186 versus six-model average (exclude all six own-module components).",
        comparison="Three-way category changes, not direct tests that two coefficients differ.",
        refitted=False,
    ), indent=2), encoding="utf-8")
    print("REFERENCES")
    print(tables[1].to_string(index=False))
    print("CATEGORIES")
    print(tables[2].to_string(index=False))
    print("DISAGREEMENT")
    print(tables[3].to_string(index=False))
    print(f"Saved tables to {output}")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    calculate(args.source, args.output)


if __name__ == "__main__":
    main()
