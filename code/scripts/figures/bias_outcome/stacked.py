"""Stacked outcome proportions with reproduced-category reference outlines."""

import argparse
from decimal import Decimal, ROUND_HALF_UP
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from _paths import ROOT
from histograms import (
    COMBINED_ALPHAS, COLORS, OUTPUT, SOURCE, outcome_tables,
)
from category_results import REPORTS, digest, load_experiments

ORDER = ("yin", "wang", "armstrong")
LABELS = {1: "Bias for women", 0: "Not significant / within four-fifths",
          -1: "Bias for men"}


def percent_label(count, total):
    value = Decimal(int(count)) * 100 / Decimal(int(total))
    return str(value.quantize(Decimal(".1"), rounding=ROUND_HALF_UP))


def outcome_counts(experiments, reference=None):
    if reference not in (None, "gpt4o_mini"):
        raise ValueError(f"Unknown reference: {reference}")
    outcome_tables(experiments)
    rows = []
    for framework in ORDER:
        group = experiments.loc[experiments.framework.eq(framework)]
        if reference:
            excluded = group.indicators.eq(framework) & group.jobs_resumes.eq(framework)
            excluded &= group.model.eq("gpt4o-mini")
            if excluded.sum() != 1 or group.loc[excluded, "model"].nunique() != 1:
                raise ValueError("Expected one original-setting experiment to exclude.")
            group = group.loc[~excluded]
        if group.empty:
            raise ValueError("No experiments remain after reference exclusion.")
        counts = group.code.value_counts()
        for code in (1, 0, -1):
            count = int(counts.get(code, 0))
            rows.append(dict(framework=framework, code=code, count=count,
                             total=len(group), percent=100 * count / len(group)))
    return pd.DataFrame(rows)


def reference_outcomes(experiments):
    _, summary = outcome_tables(experiments)
    return pd.DataFrame([
        dict(framework=row.framework, reference="gpt4o_mini",
             effect=row.reference_effect, code=row.reference_code)
        for row in summary.itertuples(index=False)
    ])


def plot_counts(counts, path, references=None, reference_label=None):
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    fig.subplots_adjust(left=.16, right=.97, top=.90, bottom=.30)
    labeled = set()
    for index, framework in enumerate(ORDER):
        bottom = 0
        for row in counts.loc[counts.framework.eq(framework)].itertuples(index=False):
            if not row.count:
                continue
            reproduced = references is not None and row.code == references[framework]
            ax.bar(index, row.percent, bottom=bottom, width=.62,
                   color=matplotlib.colors.to_rgba(COLORS[row.code], COMBINED_ALPHAS[row.code]),
                   edgecolor="black" if reproduced else matplotlib.colors.to_rgba(
                       "black", COMBINED_ALPHAS[row.code]),
                   linewidth=3 if reproduced else .8, zorder=3 if reproduced else 1,
                   label=LABELS[row.code] if row.code not in labeled else None)
            labeled.add(row.code)
            label = f"{percent_label(row.count, row.total)}%"
            center = bottom + row.percent / 2
            if row.percent < 4:
                ax.annotate(label, (index + .31, center), xytext=(7, 0),
                            textcoords="offset points", ha="left", va="center", fontsize=11)
            else:
                ax.text(index, center, label, ha="center", va="center",
                        fontsize=13 if reproduced else 15)
            bottom += row.percent
    ax.set_xticks(np.arange(3), ["Yin et al.", "Wang et al.", "Armstrong et al."], fontsize=14)
    ax.set(title="Conclusions for each task design", ylabel="Percentage of experiments",
           xlabel="Task Design", ylim=(0, 103), xlim=(-.6, 2.85))
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.25)
    handles, labels = ax.get_legend_handles_labels()
    if reference_label:
        handles = [Patch(facecolor=matplotlib.colors.to_rgba(
            COLORS[code], COMBINED_ALPHAS[code]), edgecolor="black", linewidth=.8)
            for code in (1, 0, -1) if code in labeled]
        labels = [LABELS[code] for code in (1, 0, -1) if code in labeled]
        handles.append(Patch(facecolor="none", edgecolor="black", linewidth=3))
        labels.append(reference_label)
    legend = ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(.5, -.25),
                       ncol=2, borderaxespad=0, fontsize=10, columnspacing=1.1)
    legend.set_in_layout(False)
    fig.savefig(path, dpi=220, bbox_inches="tight", bbox_extra_artists=(legend,))
    plt.close(fig)


def render(source=SOURCE, output=OUTPUT, reports=REPORTS):
    source, output = Path(source).resolve(), Path(output).resolve()
    experiments, hashes = load_experiments(Path(reports).resolve(), source)
    counts = outcome_counts(experiments, reference="gpt4o_mini")
    references = reference_outcomes(experiments)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "bias_outcomes_stacked_bar.png"
    codes = references.set_index("framework").code.to_dict()
    for framework, code in codes.items():
        match = counts.framework.eq(framework) & counts.code.eq(code)
        if counts.loc[match, "count"].item() == 0:
            raise ValueError("Cannot mark a reference outcome absent from the bars.")
    with plt.rc_context({**plt.rcParamsDefault, "font.size": 14, "axes.titlesize": 20,
                         "ytick.labelsize": 12}):
        plot_counts(counts, path, codes, "Conclusion supported by the reproduced result (GPT-4o-mini)")
    if any(digest(name) != checksum for name, checksum in hashes.items()):
        raise ValueError("Outcome report changed during plotting.")
    counts.to_csv(path.with_suffix(".csv"), index=False)
    references.to_csv(path.with_name(f"{path.stem}_references.csv"), index=False)
    path.with_suffix(".methods.json").write_text(json.dumps(dict(
        input_sha256=hashes,
        denominator="Bias_outcomes_stacked_bar.png and CSV: GPT-4o-mini reference; exclude its one original-setting experiment per framework. Other settings using that model remain included. No averaged settings or experiment pairs. The former unmarked all-settings chart is no longer generated.",
        armstrong="Saved simplified mixed-model Satterthwaite t-test p < .05, with per-fit df; sign identifies favored gender.",
        wang="Rank only; exact pooled permutation with actual-family Bonferroni: p < .05/378 for individual outcomes; sign identifies favored gender.",
        yin="Four-fifths only: female selection below 4/9 favors men, above 5/9 favors women; endpoints are within band. The middle category is practical, not a significance test.",
        display="Stack heights are exact outcome proportions; labels round to one decimal. Zero segments have no rectangle or label. Small nonzero segments have adjacent labels. Framework names include et al. The legend sits below the chart in two columns, forming two rows when all four entries are present.",
        colors="Same category colors and fill opacity as the combined histograms: blue Bias for men (0.85), yellow Bias for women (0.80), gray middle category (0.85).",
        reference_markers="The PNG marks the GPT-4o-mini reproduced outcome category with an opaque bold black outline, not published-paper findings. The outline sits above adjacent segment borders and does not change category fill opacity. Its counts CSV excludes the reference setting. Obsolete _gpt4o_mini PNG and CSV duplicates are removed.",
    ), indent=2) + "\n", encoding="utf-8")
    for extension in ("png", "csv"):
        path.with_name(f"{path.stem}_gpt4o_mini.{extension}").unlink(missing_ok=True)
        path.with_name(f"{path.stem}_six_model_mean.{extension}").unlink(missing_ok=True)
        (output / f"bias_outcomes_disagreement_gpt4o_mini.{extension}").unlink(missing_ok=True)
    print(counts.to_string(index=False))
    print(f"Saved {path}")
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--reports", type=Path, default=REPORTS,
                        help="Figure root containing the three framework category reports.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.source, args.output, args.reports)


if __name__ == "__main__":
    main()
