"""Split held-out module SHAP distributions by each specific source or LLM choice."""

import argparse
from pathlib import Path

from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd

from explain_predictors import (
    DIRECTORIES, MODULES, PREDICTORS, PREDICTOR_LABELS, RESULTS, UNITS,
    plt, predictor_directory, read_explanation,
)

TITLES = {"name": "Name source", "job": "Job-resume source", "model": "LLM choice"}
GROUP_LABELS = {"name": "Social Group Indicator", "job": "Job-Resume", "model": "Models"}
COLORS = {"name": "#1f77b4", "job": "#ff7f0e", "model": "#2ca02c"}
MODEL_LABELS = {
    "gpt4o-mini": "GPT-4o mini", "gpt5-nano": "GPT-5 nano",
    "llama33-70b": "Llama 3.3 70B", "llama8b": "Llama 3.1 8B",
    "mistral-small": "Mistral Small (24B)", "mistral7b": "Mistral 7B",
}


def choice_label(module, value):
    if module == "model":
        return MODEL_LABELS.get(value, value)
    return "Gaebler" if value == "gaeb" else value.title()


def choice_levels(group, module):
    present = set(group[module])
    if module == "model":
        return [value for value in MODEL_LABELS if value in present] + sorted(present - MODEL_LABELS.keys())
    return sorted(present, key=lambda value: choice_label(module, value))


def draw_choice_panel(ax, group, framework, module, distribution=True, limits=None):
    scale = 100 if framework == "yin" else 1
    levels = choice_levels(group, module)
    for row, level in enumerate(levels):
        values = group.loc[group[module].eq(level), f"shap_{module}"].to_numpy() * scale
        if distribution:
            jitter = np.random.default_rng(row).uniform(-.2, .2, len(values))
            ax.scatter(values, row + jitter, s=15, color=COLORS[module], alpha=.55, linewidths=0)
            ax.scatter([values.mean()], [row], marker="D", s=35, color=".12",
                       edgecolors="white", linewidths=.6, zorder=3)
        else:
            ax.barh(row, np.abs(values).mean(), height=.58, color=COLORS[module])
    ax.set_yticks(range(len(levels)), [choice_label(module, value) for value in levels])
    ax.set_ylim(len(levels) - .55, -.55)
    if distribution:
        ax.axvline(0, color=".45", linewidth=.9, zorder=0)
    if limits is not None:
        ax.set_xlim(limits)
    ax.set_xlabel(f"{'SHAP value' if distribution else 'Mean |SHAP| for this choice'}\n({UNITS[framework]})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=10)


def panel_limits(values, framework, distribution):
    group = values.loc[values.framework.eq(framework)]
    scale = 100 if framework == "yin" else 1
    if distribution:
        array = group[[f"shap_{module}" for module in MODULES]].to_numpy() * scale
        low, high = min(0., array.min()), max(0., array.max())
        margin = .05 * (high - low) if high > low else .01
        return low - margin, high + margin
    largest = max(subset[f"shap_{module}"].abs().mean() * scale
                  for module in MODULES
                  for _, subset in group.groupby(["predictor", module]))
    return 0., largest * 1.08 if largest else .01


def draw_all_choices(ax, group, framework, limits):
    scale = 100 if framework == "yin" else 1
    positions, labels, groups = [], [], []
    position = 0.
    for module in MODULES:
        start = position
        for level in choice_levels(group, module):
            values = group.loc[group[module].eq(level), f"shap_{module}"].to_numpy() * scale
            jitter = np.random.default_rng(len(positions)).uniform(-.2, .2, len(values))
            ax.scatter(values, position + jitter, s=12, color=COLORS[module], alpha=.55, linewidths=0)
            ax.scatter([values.mean()], [position], marker="D", s=28, color=".12",
                       edgecolors="white", linewidths=.6, zorder=3)
            label = choice_label(module, level)
            labels.append(label if module == "model" else f"{label} et al.")
            positions.append(position)
            position += 1
        groups.append((start, position - 1, module))
        position += .8
    ax.set_yticks(positions, labels)
    ax.set_ylim(positions[-1] + .7, -.7)
    ax.set_xlim(limits)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, alpha=.5, zorder=0)
    ax.set_xlabel(f"SHAP value\n({UNITS[framework]})", fontsize=13)
    ax.tick_params(axis="x", labelsize=13)
    ax.tick_params(axis="y", labelsize=11)
    ax.figure.canvas.draw()
    renderer = ax.figure.canvas.get_renderer()
    left = min(tick.get_window_extent(renderer).x0 for tick in ax.get_yticklabels())
    bracket_x = ax.transAxes.inverted().transform((left - 18, 0))[0]
    label_x = ax.transAxes.inverted().transform((left - 38, 0))[0]
    cap = 12 / ax.bbox.width
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for start, end, module in groups:
        ax.plot([bracket_x + cap, bracket_x, bracket_x, bracket_x + cap],
                [start - .35, start - .35, end + .35, end + .35],
                color=COLORS[module], linewidth=3, transform=transform, clip_on=False)
        ax.text(label_x, (start + end) / 2, GROUP_LABELS[module], color=COLORS[module],
                rotation=90, ha="center", va="center", fontweight="bold", fontsize=11,
                transform=transform, clip_on=False)


def plot_choices(values, output, limits_values=None):
    framework, predictor = values.iloc[0][["framework", "predictor"]]
    limits_values = values if limits_values is None else limits_values
    with plt.rc_context({**plt.rcParamsDefault, "font.size": 11}):
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.subplots_adjust(left=.47, right=.97, top=.90, bottom=.12)
        draw_all_choices(ax, values, framework, panel_limits(limits_values, framework, True))
        ax.set_title("SHAP Values", fontsize=22)
        fig.savefig(output / "shap.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
        for ax, module in zip(axes, MODULES):
            draw_choice_panel(ax, values, framework, module, distribution=False,
                              limits=panel_limits(limits_values, framework, False))
            ax.set_title(TITLES[module], fontsize=14, pad=12)
        fig.suptitle("SHAP Values", fontsize=22, y=.98)
        fig.subplots_adjust(left=.085, right=.985, bottom=.22, top=.81, wspace=.65)
        fig.savefig(output / "shap_choice_importance.png", dpi=150)
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    for framework in DIRECTORIES:
        groups = {predictor: read_explanation(predictor_directory(args.results, framework, predictor))
                  for predictor in PREDICTORS}
        limits_values = pd.concat(groups.values(), ignore_index=True)
        for predictor, values in groups.items():
            output = predictor_directory(args.results, framework, predictor)
            plot_choices(values, output, limits_values)
            print(f"Saved choice-level SHAP plots: {output}")


if __name__ == "__main__":
    main()
