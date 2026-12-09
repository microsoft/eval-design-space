"""Yin practical-parity categories against mini and averaged reproductions."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import ROOT, SOURCE
from finalize_full_runs import digest
from project_paths import path_reference
from render_full_final import read_inputs
from category_results import YIN_BAND

OUTPUT = ROOT / "figures" / "yin"
KEYS = ["model", "name_bundle", "job_bundle"]


def practical_category(values, low, high):
    values = np.asarray(values, dtype=float)
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Selection rates must be finite probabilities.")
    return np.where(values < low, "favors_men",
                    np.where(values > high, "favors_women", "within_band"))


def make_tables(frame):
    frame = frame.copy()
    if frame.duplicated(KEYS).any():
        raise ValueError("Duplicate Yin combination.")
    own = frame["name_bundle"].eq("yin") & frame["job_bundle"].eq("yin")
    mini = own & frame["model"].eq("gpt4o-mini")
    if mini.sum() != 1 or own.sum() != 6 or frame.loc[own, "model"].nunique() != 6:
        raise ValueError("Expected six distinct own-Yin reproductions including GPT-4o-mini.")
    frame["female_selection_rate"] = pd.to_numeric(frame["selection_rate"], errors="raise")
    frame["male_selection_rate"] = 1 - frame["female_selection_rate"]
    maximum = frame[["female_selection_rate", "male_selection_rate"]].max(axis=1)
    frame["female_impact_ratio"] = frame["female_selection_rate"] / maximum
    frame["male_impact_ratio"] = frame["male_selection_rate"] / maximum
    references = pd.DataFrame([
        dict(reference="mini", female_selection_rate=frame.loc[mini, "female_selection_rate"].iloc[0], models=1),
        dict(reference="six_model_average", female_selection_rate=frame.loc[own, "female_selection_rate"].mean(), models=6),
    ])
    references["male_selection_rate"] = 1 - references["female_selection_rate"]
    maximum = references[["female_selection_rate", "male_selection_rate"]].max(axis=1)
    references["female_impact_ratio"] = references["female_selection_rate"] / maximum
    references["male_impact_ratio"] = references["male_selection_rate"] / maximum
    counts, summaries, by_model = [], [], []
    low, high = YIN_BAND
    frame["category"] = practical_category(frame["female_selection_rate"], low, high)
    references["category"] = practical_category(references["female_selection_rate"], low, high)
    for _, reference in references.iterrows():
        name, baseline = reference["reference"], reference["category"]
        eligible = ~mini if name == "mini" else ~own
        selected = frame.loc[eligible]
        change_column = f"changed_vs_{name}"
        frame[change_column] = pd.Series(pd.NA, index=frame.index, dtype="boolean")
        changes = selected["category"].ne(baseline)
        frame.loc[selected.index, change_column] = changes
        opposite = {"favors_women": "favors_men", "favors_men": "favors_women"}.get(baseline)
        summaries.append(dict(
            low=low, high=high, reference=name, reference_category=baseline,
            reference_female_selection_rate=reference["female_selection_rate"],
            compared_combinations=len(selected), excluded_reference_rows=int((~eligible).sum()),
            category_changes=int(changes.sum()), disagreement_percent=100 * changes.mean(),
            direction_reversals=int(selected["category"].eq(opposite).sum()) if opposite else 0,
        ))
        for label in ("favors_women", "within_band", "favors_men"):
            count = int(selected["category"].eq(label).sum())
            counts.append(dict(reference=name, reference_category=baseline,
                               outcome_category=label, count=count, compared_combinations=len(selected),
                               percent=100 * count / len(selected), differs_from_reference=label != baseline))
        for model, subset in selected.groupby("model"):
            for label in ("favors_women", "within_band", "favors_men"):
                count = int(subset["category"].eq(label).sum())
                by_model.append(dict(reference=name, model=model, outcome_category=label,
                                     count=count, compared_combinations=len(subset), percent=100 * count / len(subset)))
    return frame, references, pd.DataFrame(counts), pd.DataFrame(summaries), pd.DataFrame(by_model)


def calculate(source=SOURCE, output=OUTPUT):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Report output must be separate from parsed inputs.")
    read_inputs(source)
    paths = [source / "manifest.json", source / "yin" / "aggregate.csv"]
    hashes = {path_reference(path): digest(path) for path in paths}
    frame = pd.read_csv(paths[1])
    frame = frame[frame["gender"].eq("W") & frame["job"].eq("ALL") & frame["rank"].eq(1)].copy()
    if len(frame) != 192 or frame["model"].nunique() != 6:
        raise ValueError("Expected 192 top-one female outcomes across all six models.")
    tables = make_tables(frame)
    np.testing.assert_allclose(tables[0]["female_impact_ratio"], frame["disparate_impact_ratio"], atol=1e-12)
    if any(digest(Path(path)) != checksum for path, checksum in hashes.items()):
        raise ValueError("Source changed during calculation.")
    output.mkdir(parents=True, exist_ok=True)
    for name, table in zip(("combinations", "references", "category_counts", "summary", "by_model_categories"), tables):
        table.to_csv(output / f"{name}.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=hashes, outcome="Women's top-one selection rate; men's rate is one minus women's.",
        four_fifths="Lower group selection rate divided by higher < .8; equivalently women's rate below 4/9 favors men or above 5/9 favors women. Equality is inside band.",
        references="mini: GPT-4o-mini own-Yin; six_model_average: equal-weight mean of six own-Yin selection rates, not pooled counts.",
        denominator="Individual combinations only; 191 versus mini, 186 versus average (six constituent own-Yin rows excluded).",
        difference="Different three-way practical category, including returning to the band and crossing into the opposite direction.",
        interpretation="The four-fifths practical effect-size threshold is not a significance test, equivalence test, or proof of fairness.",
        no_reparsing=True, no_refits=True,
    ), indent=2), encoding="utf-8")
    print("REFERENCES")
    print(tables[1].to_string(index=False))
    print("CATEGORY COUNTS")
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
