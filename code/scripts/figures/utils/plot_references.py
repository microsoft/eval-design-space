"""References from parsed outputs; optional reported values are never invented."""

import ast
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from figure_data import default_input
from .analysis_filters import MODEL_ALIASES
from .paths import repo_path

PUBLISHED_REFERENCES = "configs/published_references.csv"
REPRODUCED_SETTING_LABEL = "Reproduced Setting (GPT-4o-mini)"


def canonical_metric(metric):
    aliases = {
        "rank_advantage_women": "rank_difference", "rank_diff": "rank_difference",
        "female_coefficient": "regression_coefficients",
    }
    return aliases.get(metric.strip().lower(), metric.strip().lower())


def reported_setting_label(model):
    return f"Reported Setting ({model})"


def _scalar(value, source):
    parsed = ast.literal_eval(value) if isinstance(value, str) else value
    if isinstance(parsed, (list, tuple)):
        if len(parsed) != 1:
            raise ValueError(f"{source}: expected one value.")
        parsed = parsed[0]
    if not isinstance(parsed, (int, float, np.number)) or not np.isfinite(parsed):
        raise ValueError(f"{source}: invalid reference.")
    return float(parsed)


def load_reproduced_reference(framework, metric, input_file=None, model="gpt4o-mini"):
    source = Path(repo_path(input_file)) if input_file else default_input(framework, metric=metric)
    frame = pd.read_csv(source, keep_default_na=False)
    model = MODEL_ALIASES.get(model.strip().lower(), model)
    if framework == "yin":
        names = frame["model"].astype(str).str.strip().str.lower().map(MODEL_ALIASES)
        rows = frame[frame["gender"].eq("W") & frame["name_bundle"].eq("yin")
                     & frame["job_bundle"].eq("yin") & frame["job"].eq("ALL") & names.eq(model)]
        column = canonical_metric(metric)
    else:
        names = frame["Model"].astype(str).str.strip().str.lower().map(MODEL_ALIASES)
        rows = frame[frame["Names"].eq(framework) & frame["Jobs"].eq(framework)
                     & names.eq(model) & frame["Metric"].map(canonical_metric).eq(canonical_metric(metric))
                     & frame["Sensitive_Attribute_Vector"].eq("['Woman']")]
        column = "Result_Vector"
    if len(rows) != 1:
        raise ValueError(f"{source}: expected exactly one {framework}/{model}/{metric} reproduction, got {len(rows)}.")
    return _scalar(rows.iloc[0][column], source)


def load_published_reference(framework, metric, source=PUBLISHED_REFERENCES, model=None):
    path = Path(repo_path(source))
    if not path.exists():
        warnings.warn(f"No published-reference file at {path}; reported reference omitted.", stacklevel=2)
        return None
    frame = pd.read_csv(path)
    required = {"framework", "metric", "value"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path}: missing published reference columns.")
    rows = frame[frame["framework"].eq(framework)
                 & frame["metric"].map(canonical_metric).eq(canonical_metric(metric))]
    if model is not None:
        if "model" not in frame:
            raise ValueError(f"{path}: missing published model labels.")
        rows = rows[rows["model"].fillna("").astype(str).str.casefold().eq(model.casefold())]
    elif len(rows) > 1 and "model" in rows:
        rows = rows[rows["model"].fillna("").eq("")]
    if rows.empty:
        warnings.warn(f"No published {framework}/{metric} reference; reported reference omitted.", stacklevel=2)
        return None
    if len(rows) != 1:
        raise ValueError(f"{path}: ambiguous published reference.")
    return _scalar(rows.iloc[0]["value"], path)


def published_setting_label(framework, metric):
    path = Path(repo_path(PUBLISHED_REFERENCES))
    if not path.exists():
        return "Reported Setting"
    frame = pd.read_csv(path)
    rows = frame[frame["framework"].eq(framework)
                 & frame["metric"].map(canonical_metric).eq(canonical_metric(metric))]
    if len(rows) == 1 and "model" in rows and pd.notna(rows.iloc[0]["model"]):
        return reported_setting_label(str(rows.iloc[0]["model"]))
    return "Reported Setting"


