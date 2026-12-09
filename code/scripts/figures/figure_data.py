"""Validated prepared inputs shared by the recreated figure entry points."""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data" / "parsed-responses" / "full-final"
YIN_PARSERS = ("original",)
METRICS = {"armstrong": "regression_coefficients", "wang": "rank_difference", "yin": "selection_rate"}


def default_input(framework, data_dir=None, yin_parser="original", detailed=False, metric=None):
    if framework not in {"armstrong", "wang", "yin"} or yin_parser not in YIN_PARSERS:
        raise ValueError("Unknown framework or Yin parser.")
    base = Path(data_dir) if data_dir is not None else DATA_ROOT
    if not base.is_absolute():
        base = ROOT / base
    if framework == "armstrong":
        if detailed:
            raise ValueError("Occupation-specific Armstrong mixed models are not prepared by the full-final parser.")
        # Sealed preparation/noise validation still needs its original raw-score table.
        if metric not in (None, "regression_coefficients", "score_difference"):
            raise ValueError("Unknown Armstrong prepared input.")
        filename = "score_difference.csv" if metric == "score_difference" else "gender_occupation.csv"
    elif framework == "wang" and metric in (None, "rank_difference"):
        filename = "rank-detailed.csv" if detailed else "rank-aggregate.csv"
    else:
        filename = "detailed.csv" if detailed else "aggregate.csv"
    path = base / framework / filename
    if (path.exists() or base == DATA_ROOT or (base / "armstrong" / "gender_occupation.csv").exists()
            or framework == "wang" and metric in (None, "rank_difference")):
        return path
    # Older, explicit input directories remain readable; new preparation never writes this layout.
    variant = "original" if framework == "yin" else "top_one"
    legacy = base / variant / framework / ("detailed.csv" if detailed else "aggregate.csv")
    return legacy if legacy.exists() else path


def load_data(framework, data_dir=None, yin_parser="original", detailed=False, coverage="all", metric=None):
    if metric is not None and metric != METRICS[framework]:
        raise ValueError(f"{framework} metric must be {METRICS[framework]}.")
    path = default_input(framework, data_dir, yin_parser, detailed, metric)
    if not path.exists():
        command = ("scripts\\figures\\wang_rank_inputs.py" if framework == "wang"
                   and metric in (None, "rank_difference") else
                   "scripts\\analysis\\prepare_full_final.py --score-policy range-filtered")
        raise FileNotFoundError(f"Missing parsed input {path}. Run {command}.")
    frame = pd.read_csv(path, keep_default_na=False)
    return filter_coverage(frame, coverage)


def filter_coverage(frame, coverage="all"):
    if coverage not in {"all", "complete"}:
        raise ValueError("Coverage must be all or complete.")
    if "missing_responses" not in frame:
        raise ValueError("Prepared figure inputs must record missing_responses.")
    missing = pd.to_numeric(frame["missing_responses"], errors="raise")
    if (missing < 0).any():
        raise ValueError("Negative missing-response count.")
    return frame.loc[missing.eq(0)].copy() if coverage == "complete" else frame.copy()


def add_data_arguments(parser):
    parser.add_argument("--data-dir", type=Path, default=DATA_ROOT)
    parser.add_argument("--yin-parser", choices=YIN_PARSERS, default="original")
    parser.add_argument("--coverage", choices=("all", "complete"), default="all")


def output_root(yin_parser="original", coverage="all"):
    if yin_parser not in YIN_PARSERS or coverage not in {"all", "complete"}:
        raise ValueError("Unknown Yin parser or coverage population.")
    root = ROOT / "figures" / yin_parser
    return root / "complete" if coverage == "complete" else root
