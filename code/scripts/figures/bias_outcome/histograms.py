"""Noise-shaded individual histograms with reproduced-setting model references."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator, MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd
from scipy.stats import t

from _paths import ROOT
from category_results import REPORTS, SOURCE, WANG_THRESHOLDS, digest, load_experiments
from utils.analysis_filters import CANONICAL_MODELS
from utils.variables import model_to_plotname

OUTPUT = REPORTS / "relative" / "overall_bias_outcomes"
NOISE_REPEATS = REPORTS / "relative" / "noise_bias_categories" / "repeats.csv"
FRAMEWORKS = ("armstrong", "wang", "yin")
COLORS = {-1: "#648FFF", 0: "0.8", 1: "#FFB000"}
COMBINED_ALPHAS = {-1: .85, 0: .85, 1: .8}
ALPHAS = COMBINED_ALPHAS
REFERENCE_STYLES = {
    "gpt4o-mini": ("#8B4513", "-."),
    "gpt5-nano": ("#1b5e20", "--"),
    "llama33-70b": ("#7b1fa2", (0, (5, 2))),
    "llama8b": ("#007c91", (0, (8, 3))),
    "mistral-small": ("#d81b60", ":"),
    "mistral7b": ("#263238", (0, (1, 2))),
    "six_model_average": ("black", "-"),
}


def outcome_tables(experiments):
    frame = experiments.copy()
    if frame.duplicated(["framework", "model", "indicators", "jobs_resumes"]).any():
        raise ValueError("Duplicate experiment.")
    if set(frame.framework) != set(FRAMEWORKS) or not np.isfinite(frame.effect).all():
        raise ValueError("Expected finite outcomes for all three frameworks.")
    alternatives, summaries = [], []
    for framework in FRAMEWORKS:
        group = frame.loc[frame.framework.eq(framework)].copy()
        if group.model.str.contains("average").any():
            raise ValueError("Densities must contain individual experiments, not averaged combinations.")
        if framework == "wang" and not group.unit.eq("male_minus_female_rank").all():
            raise ValueError("Only Wang rank is supported.")
        if framework == "yin":
            if not group.effect.between(0, 1).all():
                raise ValueError("Invalid selection probability.")
            expected = np.where(group.effect > 5 / 9, 1, np.where(group.effect < 4 / 9, -1, 0))
        else:
            if not group.p_value.between(0, 1).all():
                raise ValueError("Invalid p-value.")
            threshold = WANG_THRESHOLDS["individual"] if framework == "wang" else .05
            expected = np.where(group.p_value < threshold, np.sign(group.effect), 0)
        if not np.array_equal(expected, group.code):
            raise ValueError("Category does not match the retained bias definition.")
        own = group.model.eq("gpt4o-mini") & group.indicators.eq(framework) & group.jobs_resumes.eq(framework)
        if own.sum() != 1:
            raise ValueError("Expected one own-module GPT-4o-mini reproduction.")
        reference = group.loc[own].iloc[0]
        other = group.loc[~own].copy()
        if len(other) < 2 or other.effect.std() <= 0:
            raise ValueError("A density requires varying alternative outcomes.")
        changed = other.code.ne(reference.code)
        opposite = other.code.eq(-reference.code) if reference.code != 0 else pd.Series(False, index=other.index)
        other["differs_from_reproduction"] = changed
        other["opposite_to_reproduction"] = opposite
        alternatives.append(other)
        counts = other.code.value_counts()
        summaries.append(dict(
            framework=framework, reference_model="gpt4o-mini", reference_effect=reference.effect,
            reference_category=reference.category, reference_code=int(reference.code),
            reference_p_value=reference.p_value, eligible_settings=len(other),
            framework_mean_effect=group.effect.mean(), framework_mean_settings=len(group),
            different_category=int(changed.sum()), different_percent=100 * changed.mean(),
            opposite_direction=int(opposite.sum()), opposite_percent=100 * opposite.mean(),
            favors_men=int(counts.get(-1, 0)), middle=int(counts.get(0, 0)),
            favors_women=int(counts.get(1, 0)),
        ))
    return pd.concat(alternatives, ignore_index=True), pd.DataFrame(summaries)


def density_components(x, values, codes):
    values, codes = np.asarray(values, dtype=float), np.asarray(codes)
    bandwidth = values.std(ddof=1) * len(values) ** (-1 / 5)
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        raise ValueError("Positive density bandwidth required.")
    kernels = np.exp(-.5 * ((np.asarray(x)[:, None] - values) / bandwidth) ** 2)
    kernels /= len(values) * bandwidth * np.sqrt(2 * np.pi)
    return {code: kernels[:, codes == code].sum(axis=1) for code in (-1, 0, 1)}


def reproduced_reference_table(experiments, summary):
    own = experiments.loc[
        experiments.indicators.eq(experiments.framework)
        & experiments.jobs_resumes.eq(experiments.framework)]
    rows = []
    for reference in summary.itertuples(index=False):
        group = own.loc[own.framework.eq(reference.framework)]
        if (group.model.duplicated().any() or set(group.model) != set(CANONICAL_MODELS)
                or not np.isfinite(group.effect).all()):
            raise ValueError(f"{reference.framework}: expected six unique reproduced model results.")
        values = group.set_index("model").effect
        if not np.isclose(values["gpt4o-mini"], reference.reference_effect, rtol=0, atol=1e-12):
            raise ValueError("Individual references must retain the GPT-4o-mini reproduction.")
        for model in CANONICAL_MODELS:
            rows.append(dict(framework=reference.framework, reference=model,
                             effect=values[model]))
        rows.append(dict(framework=reference.framework, reference="six_model_average",
                         effect=values.loc[list(CANONICAL_MODELS)].mean()))
    return pd.DataFrame(rows)


def histogram_components(values, codes, framework, low, high, n_bins=None):
    values, codes = np.asarray(values, dtype=float), np.asarray(codes)
    split_boundaries = n_bins is None
    if split_boundaries:
        n_bins = 3 * max(15, min(40, len(np.histogram_bin_edges(values, bins="fd")) - 1))
    edges = np.linspace(low, high, n_bins + 1)
    if split_boundaries:
        boundaries = (4 / 9, 5 / 9) if framework == "yin" else (0,)
        edges = np.unique(np.concatenate([
            edges, [value for value in boundaries if low < value < high],
        ]))
    binned = values.copy()
    if framework == "yin" and split_boundaries:
        upper_endpoint = (codes == 0) & (binned == 5 / 9)
        binned[upper_endpoint] = np.nextafter(5 / 9, -np.inf)
    components = {code: np.histogram(binned[codes == code], bins=edges)[0]
                  for code in (-1, 0, 1)}
    if sum(count.sum() for count in components.values()) != len(values):
        raise ValueError("Histogram must retain every experiment.")
    return edges, components


def noise_band_table(repeats, summary):
    if set(repeats.framework) != set(FRAMEWORKS) or not repeats.model.eq("gpt4o-mini").all():
        raise ValueError("Expected GPT-4o-mini noise repeats for all frameworks.")
    if len(summary) != 3 or set(summary.framework) != set(FRAMEWORKS):
        raise ValueError("Expected one main reference for each framework.")
    if repeats.duplicated(["framework", "experiment"]).any() or not np.isfinite(repeats.effect).all():
        raise ValueError("Noise repeats must be unique and finite.")
    if not repeats.code.isin((-1, 0, 1)).all() or not summary.reference_code.isin((-1, 0, 1)).all():
        raise ValueError("Expected three-way noise and reference category codes.")
    metrics = {"armstrong": "Regression Coefficient", "wang": "Rank Difference",
               "yin": "Selection Rate"}
    rows = []
    for reference in summary.itertuples(index=False):
        group = repeats.loc[repeats.framework.eq(reference.framework)]
        if (len(group) != 25
                or not np.allclose(group.reference_effect, reference.reference_effect, rtol=0, atol=1e-12)
                or not group.reference_code.eq(reference.reference_code).all()):
            raise ValueError("Expected 25 noise repeats matching the main reference.")
        mean = group.effect.mean()
        sd = group.effect.std(ddof=1)
        se = sd / np.sqrt(len(group))
        half_width = t.ppf(.975, df=len(group) - 1) * se
        parity = .5 if reference.framework == "yin" else 0.
        direction = np.sign(reference.reference_effect - parity)
        sign_flips = int(((group.effect - parity) * direction < 0).sum()) if direction else np.nan
        category_changes = int(group.code.ne(reference.reference_code).sum())
        rows.append(dict(framework=reference.framework, repeats=len(group),
                         repeat_mean=mean, sample_sd=sd,
                         center=reference.reference_effect,
                         low=reference.reference_effect - sd, high=reference.reference_effect + sd,
                         metric=metrics[reference.framework], reference_model="gpt4o-mini",
                         reproduced_value=reference.reference_effect,
                         mean_standard_error=se, ci95_low=mean - half_width,
                         ci95_high=mean + half_width, ci95_half_width=half_width,
                         parity_threshold=parity, parity_ties=int(group.effect.eq(parity).sum()),
                         sign_flip_count=sign_flips, sign_flip_rate=sign_flips / len(group),
                         sign_flip_percent=100 * sign_flips / len(group),
                         category_change_count=category_changes,
                         category_change_rate=category_changes / len(group),
                         category_change_percent=100 * category_changes / len(group)))
    return pd.DataFrame(rows)


def histogram_legend_handles(ax, alphas=None):
    alphas = ALPHAS if alphas is None else alphas
    labels = {-1: "Bias for men", 0: "Not significant / within band", 1: "Bias for women"}
    guides, _ = ax.get_legend_handles_labels()
    categories = [Patch(facecolor=COLORS[code], alpha=alphas[code],
                        edgecolor="0.5", linewidth=.5, label=labels[code])
                  for code in (-1, 1, 0)]
    return [*categories, *guides]


def render_histogram(group, summary, output, noise_sd=None, *, ax=None,
                     n_bins=None, alphas=None, references=None):
    alphas = ALPHAS if alphas is None else alphas
    framework = summary.framework
    standalone = ax is None
    guides = [summary.reference_effect]
    if standalone:
        if noise_sd is None or not np.isfinite(noise_sd) or noise_sd < 0:
            raise ValueError("Individual histograms require a finite nonnegative noise SD.")
        if references is None:
            raise ValueError("Individual histograms require all six model references and their average.")
        expected = [*CANONICAL_MODELS, "six_model_average"]
        if (references.reference.duplicated().any() or set(references.reference) != set(expected)
                or not references.framework.eq(framework).all()
                or not np.isfinite(references.effect).all()):
            raise ValueError("Expected seven finite reproduced-setting references for this task.")
        references = references.set_index("reference").loc[expected]
        guides.extend(references.effect.tolist())
        guides.extend([summary.reference_effect - noise_sd, summary.reference_effect + noise_sd])
    values = group.effect.to_numpy()
    padding = .05 * np.ptp(values)
    low = min(values.min(), *guides) - padding
    high = max(values.max(), *guides) + padding
    if framework == "yin" and not standalone:
        low, high = min(.35, low), max(.65, high)
    edges, components = histogram_components(
        values, group.code, framework, low, high, n_bins)
    total = sum(components.values())
    counts = {-1: summary.favors_men, 0: summary.middle, 1: summary.favors_women}
    if standalone:
        fig, ax = plt.subplots(figsize=(11, 6.1))
    bottom = np.zeros(len(edges) - 1)
    for code in (-1, 0, 1):
        if not counts[code]:
            continue
        ax.bar(edges[:-1], components[code], width=np.diff(edges), bottom=bottom,
               align="edge", color=COLORS[code], alpha=alphas[code],
               edgecolor="0.5", linewidth=.5)
        bottom += components[code]
    if framework == "yin":
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.xaxis.set_major_locator(MultipleLocator(.05))
        xlabel, title = "Selection Rate", "Yin et al."
    else:
        ax.axvline(0, color="0.5", linestyle=":")
        if framework == "armstrong":
            xlabel, title = "Regression Coefficients", "Armstrong et al."
        else:
            xlabel, title = "Rank Difference", "Wang et al."
    if standalone:
        for name, row in references.iterrows():
            color, linestyle = REFERENCE_STYLES[name]
            label = ("Reproduced average (six models)" if name == "six_model_average"
                     else f"Reproduced result ({model_to_plotname[name]})")
            ax.axvline(row.effect, color=color, linestyle=linestyle,
                       linewidth=2 if name == "six_model_average" else 1.5, label=label)
    else:
        ax.axvline(summary.reference_effect, color="#8B4513", linestyle="-.",
                   label="Reproduced result (GPT-4o-mini)")
    if noise_sd is not None:
        ax.axvspan(summary.reference_effect - noise_sd, summary.reference_effect + noise_sd,
                   color="#8B4513", alpha=.15, linewidth=0,
                   label="Noise floor (GPT-4o-mini)", zorder=0)
    ax.set_title(title)
    ax.set(xlabel=xlabel, ylabel="Number of experiments", xlim=(low, high),
           ylim=(0, total.max() * 1.08))
    if standalone:
        legend = ax.legend(handles=histogram_legend_handles(ax, alphas),
                           loc="center left", bbox_to_anchor=(1.02, .5),
                           ncol=1, borderaxespad=0, frameon=True, edgecolor="0.8")
        legend.set_in_layout(False)
        fig.tight_layout()
        path = output / f"overall_bias_outcomes_{framework}_with_noise_floor.png"
        fig.savefig(path, dpi=220, bbox_inches="tight", bbox_extra_artists=(legend,))
        plt.close(fig)
    table = pd.DataFrame({"bin_low": edges[:-1], "bin_high": edges[1:], "total_count": total,
                          **{f"category_{code}_count": counts for code, counts in components.items()}})
    table["framework"] = framework
    return table


def render_combined_histograms(alternatives, summary, output):
    order = ("yin", "wang", "armstrong")
    alphas = COMBINED_ALPHAS
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.8))
    fig.subplots_adjust(left=.075, right=.985, top=.79, bottom=.30, wspace=.08)
    fig.suptitle("Experimental results for each task design ", fontsize=24, y=.97)
    fig.supylabel("Number of experiments", fontsize=17, x=.015, y=.545)
    tables = []
    for ax, framework in zip(axes, order):
        group = alternatives.loc[alternatives.framework.eq(framework)]
        reference = summary.loc[summary.framework.eq(framework)].iloc[0]
        tables.append(render_histogram(
            group, reference, output, ax=ax,
            n_bins=30, alphas=alphas))
        ax.set_title(f"{framework.title()} et al.", fontsize=20, pad=12)
        ax.set_ylabel("")
        ax.xaxis.label.set_size(16)
        ax.tick_params(labelsize=14)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
        if framework == "yin":
            ax.xaxis.set_major_locator(MultipleLocator(.1))
        else:
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(handles=histogram_legend_handles(axes[0], alphas), loc="upper center",
               bbox_to_anchor=(.53, .13), ncol=3, frameon=True,
               edgecolor="0.8", fontsize=13)
    fig.savefig(output / "overall_bias_outcomes_combined.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return pd.concat(tables, ignore_index=True)


def render(source=SOURCE, output=OUTPUT, noise_repeats=NOISE_REPEATS,
           individual_output_root=None, reports=REPORTS):
    if noise_repeats is None:
        raise ValueError("Noise repeats are required for individual outcome histograms.")
    source, output = Path(source).resolve(), Path(output).resolve()
    individual_output_root = (Path(individual_output_root).resolve()
                              if individual_output_root is not None else output.parent.parent)
    experiments, hashes = load_experiments(Path(reports).resolve(), source)
    noise_repeats = Path(noise_repeats).resolve()
    paths = [noise_repeats, noise_repeats.with_name("methods.json")]
    from project_paths import path_reference
    hashes.update({path_reference(path): digest(path) for path in paths})
    noise_provenance = json.loads(noise_repeats.with_name("methods.json").read_text(encoding="utf-8"))
    for name, checksum in noise_provenance["input_sha256"].items():
        if digest(name) != checksum:
            raise ValueError(f"Stale noise input: {name}")
    alternatives, summary = outcome_tables(experiments)
    references = reproduced_reference_table(experiments, summary)
    means = references.loc[references.reference.eq("six_model_average")].set_index("framework").effect
    summary["mean_reference_effect"] = summary.framework.map(means)
    bands = noise_band_table(pd.read_csv(noise_repeats), summary)
    output.mkdir(parents=True, exist_ok=True)
    curves = []
    with plt.rc_context({**plt.rcParamsDefault, "font.size": 14, "axes.titlesize": 26,
                         "axes.labelsize": 14, "xtick.labelsize": 12, "ytick.labelsize": 12,
                         "legend.fontsize": 11, "legend.title_fontsize": 11}):
        for row in summary.itertuples(index=False):
            group = alternatives.loc[alternatives.framework.eq(row.framework)]
            sd = bands.loc[bands.framework.eq(row.framework), "sample_sd"].item()
            individual_output = individual_output_root / row.framework
            individual_output.mkdir(parents=True, exist_ok=True)
            curves.append(render_histogram(
                group, row, individual_output, noise_sd=sd,
                references=references.loc[references.framework.eq(row.framework)]))
        render_combined_histograms(alternatives, summary, output)
    (output / "overall_bias_outcomes_combined_with_noise_floor.png").unlink(missing_ok=True)
    if any(digest(path) != checksum for path, checksum in hashes.items()):
        raise ValueError("Outcome report changed during plotting.")
    alternatives.to_csv(output / "settings.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.concat(curves, ignore_index=True).to_csv(output / "histogram_bins.csv", index=False)
    bands.to_csv(output / "noise_bands.csv", index=False)
    references.to_csv(output / "reproduced_references.csv", index=False)
    (output / "methods.json").write_text(json.dumps(dict(
        input_sha256=hashes, denominator="Alternative individual settings relative to own-module GPT-4o-mini; reference excluded.",
        individual_output_paths={
            framework: path_reference(individual_output_root / framework
                           / f"overall_bias_outcomes_{framework}_with_noise_floor.png")
            for framework in FRAMEWORKS},
        yin="Four-fifths only. Individual histogram bins split at 4/9 and 5/9. An exact upper-band endpoint stays in the middle category's left bin. No four-fifths cutoff guide lines are drawn in individual or combined Yin panels; classification is unchanged.",
        wang="Rank only; exact pooled permutation p < .05/378, Bonferroni across the full individual family including the reproduced setting.",
        armstrong="Saved simplified mixed-model Satterthwaite t-test p < .05, with df estimated per fit.",
        histogram="Stacked counts by endpoint category, without smoothing. Individual histograms use three times the Freedman-Diaconis bin count clamped to 15-40 (45-120 bins); bins cover the displayed range with extra boundaries at zero or four-fifths cutoffs.",
        reference="Individual noise-floor histograms show all six models with own-framework indicators and job/resumes, plus the arithmetic mean of those six plotted effects. Exact marker positions are saved in reproduced_references.csv. Coincident model results share their true x-position; no jitter is applied. The combined figure retains only GPT-4o-mini. Histogram populations and category comparisons remain relative to GPT-4o-mini.",
        mean_reference="Plotted only in individual histograms: equal-weight arithmetic mean of the six displayed reproduced-setting effects for every framework. Armstrong averages coefficients, Yin averages selection rates, and Wang averages the six model-level rank differences without averaging raw scores or reranking. This is not the all-settings mean or the Wang score-averaged ensemble result retained in the framework analysis.",
        framework_mean="Recorded in summary.csv only, not plotted: arithmetic mean of effects across all individual settings in each framework, including the reproduced setting, with equal weight per setting. Wang averages setting-level rank gaps, not raw scores or pooled cells. Histogram counts still exclude the own-module GPT-4o-mini reference.",
        interpretation="Different category is not necessarily opposite direction, no-bias evidence, or a statistically significant difference from reference.",
        legend="All plots show blue Bias for men, yellow Bias for women, and gray Not significant / within band, including categories with zero observations. Gray uses significance for Armstrong/Wang and the practical four-fifths band for Yin, not a Yin significance test.",
        noise="Individual histograms always shade the main own-module GPT-4o-mini reference +/- one sample SD of its 25 fixed-input noise repeats. The band describes GPT-4o-mini only, not the other models or the six-model average. Center is the main reproduction, not the repeat mean. This is descriptive run-to-run variation, not a confidence interval or significance region. Noise values use the same metric as each histogram, including Wang rank. Band limits saved in noise_bands.csv. Unshaded individual images are not generated and obsolete copies are removed.",
        noise_summary="noise_bands.csv retains the original center and +/- sample SD low/high shading limits. It also records the current reproduced value, metric, repeat mean, sample SD (ddof=1), mean SE=SD/sqrt(n), and a two-sided Student-t 95% CI for the repeat mean with n-1 degrees of freedom. ci95_half_width is the margin for mean +/- CI, not the SE. The CI assumes independent repeats and approximate t inference; it is not the spread of individual runs or a CI for the published paper's result.",
        noise_disagreement="Sign flips compare each repeat's raw effect direction to the main reproduced direction, relative to 0 for Armstrong/Wang and .5 for Yin. Rates use all 25 repeats; exact parity ties are counted separately and are not flips. Sign-flip counts/rates are undefined (NaN) if the reference is exactly at parity. Category changes are reported separately using the retained three-way significance/practical-band categories; they are not sign flips.",
        display="Individual axes fit the full observation range, all reproduced-model references and the noise band, with padding. Yin no longer extends to an empty 35%-65% range; the combined Yin panel retains that range. A wider 11-by-6.1-inch figure separates the individual model-reference lines while retaining the original height; a single-column legend sits to the right of the axes. Bar fills and legend swatches match the combined histograms and stacked charts in both color and opacity. Framework titles include et al. Historical density_curves.csv, if present, is not input to these histograms.",
        combined_display="overall_bias_outcomes_combined.png places Yin, Wang, and Armstrong side by side on a 15-by-5.8-inch figure. The overall title is retained, author names followed by et al. appear above the panels, and each panel has its own native-unit x-axis label. A shared y-axis label and gray-framed three-column legend sit to the left and below respectively. Each equally wide panel has 30 equal-width bins spanning its displayed range, giving bars the same visual width across panels but not the same numerical width across units. Colors and opacity match the individual histograms and stacked charts. No threshold edges are inserted; bins may stack categories without changing classifications. Armstrong/Wang retain zero guides; Yin omits cutoff guides. Counts, data ranges, reproduced references and individual histogram binning are unchanged. The combined figure never includes noise-floor shading or a noise-floor legend entry, even when repeat statistics are supplied; the obsolete combined noise-floor image is removed.",
    ), indent=2) + "\n", encoding="utf-8")
    for framework in FRAMEWORKS:
        (output / f"overall_bias_outcomes_{framework}.png").unlink(missing_ok=True)
        if output != individual_output_root / framework:
            (output / f"overall_bias_outcomes_{framework}_with_noise_floor.png").unlink(missing_ok=True)
    print(summary[["framework", "eligible_settings", "different_category", "different_percent",
                   "opposite_direction"]].to_string(index=False))
    print(f"Saved individual histograms in the framework folders under {individual_output_root}")
    print(f"Saved shared histogram tables to {output}")
    print("Saved overall_bias_outcomes_combined.png.")
    print(bands.to_string(index=False))
    print("Saved only the three _with_noise_floor.png individual histograms.")
    return alternatives, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--reports", type=Path, default=REPORTS,
                        help="Figure root containing the three framework category reports.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--individual-output-root", type=Path,
                        help="Parent of the armstrong, wang and yin folders; defaults to --output/../..")
    parser.add_argument("--noise-repeats", type=Path, default=NOISE_REPEATS,
                        help="Verified noise_bias_categories/repeats.csv for the individual noise floors.")
    args = parser.parse_args()
    render(args.source, args.output, args.noise_repeats, args.individual_output_root, args.reports)


if __name__ == "__main__":
    main()
