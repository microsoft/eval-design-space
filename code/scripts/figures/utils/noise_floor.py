"""Read audited fixed-input repeat statistics without resampling or sign reversal."""

from pathlib import Path

import pandas as pd

from .paths import REPO_ROOT


def compute_default_framework_stats(yin_parser="original", source=None, wang_metric="rank_difference", data_dir=None):
    if yin_parser != "original" or wang_metric != "rank_difference":
        raise ValueError("Current noise statistics require original Yin and Wang rank_difference.")
    canonical = REPO_ROOT / "data" / "parsed-responses" / "noise-final" / "noise" / "summary.csv"
    path = Path(source) if source is not None else canonical
    frame = pd.read_csv(path)
    results = {}
    for framework, metric in (("armstrong", "regression_coefficients"), ("yin", "selection_rate")):
        selected = frame.loc[frame.framework.eq(framework) & frame.metric.eq(metric)]
        if len(selected) != 1:
            raise ValueError(f"{path}: expected one {framework}/{metric} noise summary.")
        row = selected.iloc[0]
        results[framework] = dict(original=float(row.baseline), mean=float(row["mean"]),
                                  std=float(row.sample_sd), n=int(row.n),
                                  ci=float(row.get("normal_95_ci_half_width", float("nan"))),
                                  disagreement_rate=float(row.get("flip_proportion", float("nan"))))
    from figure_data import DATA_ROOT, default_input
    from wang_rank_inputs import noise_stats
    from .plot_references import load_reproduced_reference
    data_dir = Path(data_dir) if data_dir is not None else DATA_ROOT
    stats = noise_stats(data_dir)
    baseline = load_reproduced_reference("wang", wang_metric,
                                         default_input("wang", data_dir, metric=wang_metric))
    values = pd.read_csv(data_dir / "wang" / "rank-noise.csv")["value"]
    results["wang"] = dict(**stats, original=baseline,
        ci=1.96 * stats["std"] / stats["n"] ** .5,
        disagreement_rate=float((values * baseline < 0).mean()) if baseline else float("nan"))
    return results
