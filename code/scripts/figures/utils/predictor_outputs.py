"""Per-framework, per-algorithm locations for continuous predictor artifacts."""

from pathlib import Path

import pandas as pd

DIRECTORIES = {"armstrong": "", "wang": "", "yin": ""}
PREDICTORS = ("elasticnet_interactions", "catboost_main")


def predictor_directory(results, framework, predictor):
    return (Path(results) / framework / DIRECTORIES[framework] / "meta" / "predictors"
            / predictor.split("_", 1)[0])


def write_predictor_results(frame, directory):
    paths = []
    for family, rows in frame.groupby(frame.predictor.str.split("_").str[0], sort=False):
        destination = Path(directory) / family / "predictor_result.csv"
        destination.parent.mkdir(parents=True, exist_ok=True)
        rows.to_csv(destination, index=False)
        paths.append(destination)
    return paths


def read_predictor_results(directory):
    paths = sorted(path / "predictor_result.csv" for path in Path(directory).iterdir()
                   if path.is_dir() and (path / "predictor_result.csv").is_file())
    if not paths:
        raise FileNotFoundError(f"No per-algorithm predictor results in {directory}")
    return pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
