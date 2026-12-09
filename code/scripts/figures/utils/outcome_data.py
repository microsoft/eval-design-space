"""Validated outcomes and model-reference tables used by the retained analyses."""

import ast
import math
import warnings

import numpy as np
import pandas as pd

from figure_data import METRICS, filter_coverage, load_data
from .plot_references import canonical_metric


def outcome_rows(framework, metric, data_dir=None, yin_parser="original", coverage="all", input_file=None):
    if canonical_metric(metric) != METRICS[framework]:
        raise ValueError(f"{framework} metric must be {METRICS[framework]}.")
    frame = (filter_coverage(pd.read_csv(input_file, keep_default_na=False), coverage)
             if input_file else load_data(framework, data_dir, yin_parser, coverage=coverage, metric=metric))
    if framework == "yin":
        frame = frame[frame["gender"].eq("W") & frame["job"].eq("ALL") & frame["rank"].eq(1)].copy()
        column, model = canonical_metric(metric), "model"
        identities = ["model", "name_bundle", "job_bundle"]
        frame["value"] = pd.to_numeric(frame[column], errors="coerce")
    else:
        frame = frame[frame["Sensitive_Attribute_Vector"].eq("['Woman']")
                      & frame["Metric"].map(canonical_metric).eq(canonical_metric(metric))].copy()
        identities, model = ["Model", "Names", "Jobs", "Metric"], "Model"
        values = []
        for raw in frame["Result_Vector"]:
            parsed = ast.literal_eval(str(raw))
            if not isinstance(parsed, (list, tuple)) or len(parsed) > 1:
                raise ValueError("Expected one outcome per combination or an empty unavailable vector.")
            values.append(float(parsed[0]) if parsed else np.nan)
        frame["value"] = values
    if frame.duplicated(identities).any():
        raise ValueError(f"Duplicate {framework} combination outcomes.")
    invalid = ~np.isfinite(frame["value"])
    if invalid.any():
        warnings.warn(f"{framework}: omitting {int(invalid.sum())} unavailable outcomes.", stacklevel=2)
    if model != "model" and "model" in frame:
        if not frame["model"].eq(frame[model]).all():
            raise ValueError("Conflicting native and figure model identifiers.")
        frame = frame.drop(columns="model")
    return frame.loc[~invalid].rename(columns={model: "model"})


def model_references(rows, framework):
    """Keep missing own-module reproductions explicit, never as zeroes."""
    from utils.analysis_filters import CANONICAL_MODELS, normalize_model_column

    rows = normalize_model_column(rows, "model")
    names, jobs = ("name_bundle", "job_bundle") if framework == "yin" else ("Names", "Jobs")
    own = rows.loc[rows[names].eq(framework) & rows[jobs].eq(framework)]
    if own["model"].duplicated().any():
        raise ValueError(f"Duplicate {framework} model reproductions.")
    references = own.set_index("model")["value"].reindex(CANONICAL_MODELS)
    if framework == "wang" and "six_model_mean_reference" in own:
        ensemble = own.six_model_mean_reference.unique()
        if len(ensemble) != 1 or not math.isfinite(ensemble[0]):
            raise ValueError("Expected one score-then-rank Wang ensemble reference.")
        references.attrs["ensemble_reference"] = float(ensemble[0])
    if not references.map(lambda value: math.isnan(value) or math.isfinite(value)).all():
        raise ValueError(f"Nonfinite {framework} reproduction.")
    if not references.notna().any():
        raise ValueError(f"No measured {framework} model reproductions; cannot calculate a mean.")
    return references
