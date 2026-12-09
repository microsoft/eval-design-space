"""Shared definitions and validated individual outcomes from framework reports."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from _paths import ROOT
from project_paths import path_reference, stored_path

REPORTS = ROOT / "figures"
SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
AXES = ("framework", "model", "indicators", "jobs_resumes")
YIN_BAND = (4 / 9, 5 / 9)
WANG_TEST_FAMILIES = {"individual": 378, "averaged": 63}
WANG_THRESHOLDS = {population: .05 / size for population, size in WANG_TEST_FAMILIES.items()}
CODES = {"favors_men": -1, "not_significant": 0, "within_band": 0, "favors_women": 1}


def digest(path):
    with stored_path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def statistical_category(effect, p_value, threshold):
    return np.where((p_value < threshold) & (effect > 0), "favors_women",
                    np.where((p_value < threshold) & (effect < 0),
                             "favors_men", "not_significant"))


def load_experiments(reports=REPORTS, source=SOURCE):
    paths = {
        framework: reports / framework / "combinations.csv"
        for framework in ("armstrong", "wang", "yin")
    }
    tracked = [source / "manifest.json", *paths.values()]
    for framework, path in paths.items():
        method = path.with_name("methods.json")
        tracked.append(method)
        provenance = json.loads(method.read_text(encoding="utf-8"))
        expected = provenance["input_sha256"]
        for name, checksum in expected.items():
            if digest(name) != checksum:
                raise ValueError(f"Stale category-report input: {name}")
            tracked.append(stored_path(name))
    hashes = {path_reference(path): digest(path) for path in tracked}
    frames = []
    for framework in paths:
        identity = ["model", "indicator_source", "job_source"]
        if framework == "armstrong":
            raw = pd.read_csv(paths[framework], usecols=identity + ["coefficient", "p_value", "category"])
            raw = raw.rename(columns={"coefficient": "effect"})
            raw["basis"] = "significance"
            raw["unit"] = "adjusted_score_points"
            labels = statistical_category(raw.effect, raw.p_value, .05)
            if not np.array_equal(labels, raw.category):
                raise ValueError("Armstrong categories disagree with saved p < .05 results.")
        elif framework == "wang":
            raw = pd.read_csv(paths[framework], usecols=identity + [
                "rank_advantage_women", "p_value", "category", "threshold"])
            raw = raw.rename(columns={"rank_advantage_women": "effect"})
            np.testing.assert_allclose(raw.threshold, WANG_THRESHOLDS["individual"], rtol=1e-12)
            labels = statistical_category(raw.effect, raw.p_value, WANG_THRESHOLDS["individual"])
            if not np.array_equal(labels, raw.category):
                raise ValueError("Wang categories disagree with actual-family Bonferroni results.")
            raw["basis"] = "significance"
            raw["unit"] = "male_minus_female_rank"
        else:
            identity = ["model", "name_bundle", "job_bundle"]
            raw = pd.read_csv(paths[framework], usecols=identity + [
                "female_selection_rate", "category",
            ])
            raw = raw.rename(columns={"name_bundle": "indicator_source", "job_bundle": "job_source",
                                      "female_selection_rate": "effect"})
            raw["p_value"] = np.nan
            raw["basis"] = "practical_band"
            raw["unit"] = "female_selection_probability"
        if len(raw) != (378 if framework == "wang" else 192) or raw.model.nunique() != 6:
            raise ValueError(f"Unexpected individual-experiment coverage: {framework}")
        if not np.isfinite(raw.effect).all():
            raise ValueError("Nonfinite effect.")
        if framework != "yin" and not raw.p_value.between(0, 1).all():
            raise ValueError("Invalid p-value.")
        frame = raw.copy()
        if framework == "yin":
            if not frame.effect.between(0, 1).all():
                raise ValueError("Invalid Yin selection probability.")
            low, high = YIN_BAND
            labels = np.where(frame.effect < low, "favors_men",
                              np.where(frame.effect > high, "favors_women", "within_band"))
            if not np.array_equal(labels, frame.category):
                raise ValueError("Yin band categories disagree with the retained report.")
        frame = frame.rename(columns={"indicator_source": "indicators", "job_source": "jobs_resumes"})
        frame["indicators"] = frame.indicators.replace({"gaebler": "gaeb"})
        frame["framework"] = framework
        frame["code"] = frame.category.map(CODES)
        frames.append(frame[[*AXES, "effect", "p_value", "basis", "unit", "category", "code"]])
    return pd.concat(frames, ignore_index=True), hashes
