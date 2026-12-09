"""Observed-versus-predicted figures from the saved outer-fold predictions."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from explain_predictors import (
    DIRECTORIES, METRICS, PREDICTORS, RESULTS, plt,
    predictor_directory, read_explanation,
)

from meta_regression_analysis_intercept import prediction_figure as regression_prediction_figure


def verify_predictions(group, saved):
    n, n_splits = int(saved["n_observations"]), int(saved["n_splits"])
    if len(group) != n or sorted(group.row_id) != list(range(n)):
        raise ValueError("Expected one held-out prediction per observation.")
    if not np.isfinite(group[["observed", "prediction"]].to_numpy()).all():
        raise ValueError("Nonfinite observed or predicted outcomes.")
    expected_rmse, expected_r2 = map(json.loads, (saved["fold_rmse"], saved["fold_r2"]))
    if (set(group.fold) != set(range(1, n_splits + 1))
            or len(expected_rmse) != n_splits or len(expected_r2) != n_splits):
        raise ValueError("Held-out folds do not match the saved comparison.")
    scores, errors = [], []
    splits = KFold(n_splits=n_splits, shuffle=True, random_state=int(saved["random_state"]))
    for fold, (_, test) in enumerate(splits.split(np.arange(n)), 1):
        subset = group.loc[group.fold.eq(fold)]
        if sorted(subset.row_id) != test.tolist():
            raise ValueError("Held-out fold membership differs from the original split.")
        observed, predicted = subset.observed.to_numpy(), subset.prediction.to_numpy()
        rmse = float(np.sqrt(np.mean((observed - predicted) ** 2)))
        if saved["r2_mode"] == "standard":
            score = r2_score(observed, predicted)
        elif saved["r2_mode"] == "modified":
            train_mean = group.loc[~group.fold.eq(fold), "observed"].mean()
            denominator = np.sum((observed - train_mean) ** 2)
            score = 1 - np.sum((observed - predicted) ** 2) / denominator if denominator else np.nan
        else:
            raise ValueError("Unrecognized saved R-squared definition.")
        np.testing.assert_allclose([rmse, score], [expected_rmse[fold - 1], expected_r2[fold - 1]],
                                   rtol=1e-8, atol=1e-10,
                                   err_msg=f"Held-out prediction scores drifted in fold {fold}")
        scores.append(score)
        errors.append(rmse)
    score_std, error_std = np.std(scores, ddof=0), np.std(errors, ddof=0)
    np.testing.assert_allclose([np.mean(scores), np.mean(errors), score_std, error_std],
                               [saved["cv_r2_mean"], saved["cv_rmse_mean"],
                                saved["cv_r2_std"], saved["cv_rmse_std"]],
                               rtol=1e-8, atol=1e-10)
    return dict(n_observations=n, n_splits=n_splits, r2_mode=saved["r2_mode"],
                mean_cv_r2=float(np.mean(scores)), std_cv_r2=float(score_std),
                mean_cv_rmse=float(np.mean(errors)), std_cv_rmse=float(error_std),
                pooled_oof_rmse=float(np.sqrt(np.mean((group.observed - group.prediction) ** 2))))


def prediction_figure(values, framework, scores):
    folds = [subset for _, subset in values.groupby("fold", sort=True)]
    args = SimpleNamespace(color_by="none", metric=METRICS[framework],
                           exp_framework=framework)
    fig, ax = regression_prediction_figure(
        [fold.observed.to_numpy() for fold in folds],
        [fold.prediction.to_numpy() for fold in folds],
        [], scores["mean_cv_r2"], args,
    )
    if framework == "yin":
        ax.xaxis.label.set_size(16)
        ax.yaxis.label.set_size(16)
    ax.tick_params(axis="both", labelsize=16 if framework == "yin" else 13)
    ax.get_legend().get_texts()[-1].set_text(
        f"$R^2 = {scores['mean_cv_r2']:.3f}$ (SD = {scores['std_cv_r2']:.3f})")
    fig.tight_layout()
    return fig, ax


def plot_predictions(values, scores, output):
    framework = values.iloc[0]["framework"]
    with plt.rc_context():
        fig, _ = prediction_figure(values, framework, scores)
        fig.savefig(output / "observed_vs_predicted.png", dpi=150, bbox_inches="tight")
        plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    for framework in DIRECTORIES:
        groups = {predictor: read_explanation(predictor_directory(args.results, framework, predictor))
                  for predictor in PREDICTORS}
        for predictor, values in groups.items():
            output = predictor_directory(args.results, framework, predictor)
            path = output / "predictor_result.csv"
            saved = pd.read_csv(path).loc[lambda frame: frame.predictor.eq(predictor)]
            if len(saved) != 1:
                raise ValueError(f"{path}: expected one {predictor} result")
            scores = verify_predictions(values, saved.iloc[0])
            values[["framework", "predictor", "row_id", "name", "job", "model", "fold",
                    "observed", "prediction"]].to_csv(output / "predictions.csv", index=False)
            pd.DataFrame([dict(framework=framework, predictor=predictor, **scores)]).to_csv(
                output / "prediction_summary.csv", index=False)
            plot_predictions(values, scores, output)
            print(f"Saved observed-versus-predicted figures: {output}")


if __name__ == "__main__":
    main()
