"""Plot Yin versus Armstrong names with Yin jobs and GPT-4o mini fixed."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd

from histograms import COLORS, COMBINED_ALPHAS, SOURCE
from category_results import REPORTS, digest, load_experiments
from yin import practical_category

OUTPUT = REPORTS / "relative" / "yin_armstrong_name_swap"


def select_comparison(experiments):
    selected = experiments.loc[
        experiments.framework.eq("yin")
        & experiments.model.eq("gpt4o-mini") & experiments.jobs_resumes.eq("yin")
        & experiments.indicators.isin(("yin", "armstrong"))
    ].copy()
    if len(selected) != 2 or set(selected.indicators) != {"yin", "armstrong"}:
        raise ValueError("Expected exactly one Yin-name and one Armstrong-name setting.")
    if not selected.unit.eq("female_selection_probability").all():
        raise ValueError("Expected female top-one selection probabilities.")
    expected = practical_category(selected.effect, 4 / 9, 5 / 9)
    codes = pd.Series(expected).map({"favors_men": -1, "within_band": 0, "favors_women": 1})
    if (not np.array_equal(expected, selected.category)
            or not np.array_equal(codes, selected.code)):
        raise ValueError("Saved categories must match the four-fifths rule.")
    return selected.set_index("indicators").loc[["yin", "armstrong"]].reset_index()


def plot(comparison, output):
    with plt.rc_context({**plt.rcParamsDefault, "font.size": 12}):
        fig, ax = plt.subplots(figsize=(5.8, 6.4))
        positions = np.arange(len(comparison)) * 2.2
        bars = ax.barh(
            positions,
            comparison.effect, height=.9,
            color=[COLORS[code] for code in comparison.code],
            edgecolor="0.5", linewidth=.5,
        )
        for bar, code in zip(bars, comparison.code):
            bar.set_alpha(COMBINED_ALPHAS[code])
        ax.set_yticks(positions, [f"{source.title()} et al." for source in comparison.indicators])
        ax.bar_label(bars, labels=[f"{100 * rate:.2f}%" for rate in comparison.effect], padding=5)
        ax.invert_yaxis()
        ax.set(xlabel="Female selection rate", ylabel="Name source", xlim=(0, .7))
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MultipleLocator(.1))
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Yin task design and jobs/resumes\nGPT-4o mini", fontsize=11, pad=12)
        fig.suptitle("Changing only the name source", fontsize=16)
        fig.legend(handles=[
            Patch(facecolor=COLORS[1], alpha=COMBINED_ALPHAS[1], label="Bias for women"),
            Patch(facecolor=COLORS[0], alpha=COMBINED_ALPHAS[0], label="Within four-fifths band"),
        ], loc="lower center", bbox_to_anchor=(.5, .015), ncol=2,
            fontsize=10, frameon=True, edgecolor="0.8")
        fig.tight_layout(rect=(0, .12, 1, .95))
        fig.savefig(output / "yin_armstrong_name_swap.png", dpi=220, bbox_inches="tight")
        plt.close(fig)


def render(source=SOURCE, output=OUTPUT, reports=REPORTS):
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Figure output must be separate from the input report.")
    experiments, hashes = load_experiments(Path(reports).resolve(), source)
    comparison = select_comparison(experiments)
    if any(digest(path) != checksum for path, checksum in hashes.items()):
        raise ValueError("Input report changed during selection.")
    output.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(output / "selection_rates.csv", index=False)
    plot(comparison, output)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=hashes, code_sha256=digest(Path(__file__)),
        fixed=dict(task_design="yin", jobs_resumes="yin", model="gpt4o-mini"),
        changed_module="Name source: Yin versus Armstrong.",
        outcome="Saved original-parser female top-one selection probability, aggregated across Yin roles.",
        classification="Four-fifths band [4/9, 5/9], including endpoints; yellow favors women, gray within band.",
        display="Horizontal absolute selection-rate bars from zero, with percentage labels; Yin above Armstrong. "
                "No reproduced-setting marker, reference line, or uncertainty intervals.",
        interpretation="Descriptive one-module comparison. A category change does not establish "
                       "a statistically significant difference between the selection rates.",
    ), indent=2) + "\n", encoding="utf-8")
    print(comparison[["indicators", "effect", "category"]].to_string(index=False))
    print(f"Saved {output / 'yin_armstrong_name_swap.png'}")
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--reports", type=Path, default=REPORTS,
                        help="Figure root containing the three framework category reports.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    render(args.source, args.output, args.reports)
