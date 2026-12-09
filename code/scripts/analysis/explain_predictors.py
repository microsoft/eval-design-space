"""Exact module-level interventional SHAP for the saved held-out predictors."""

import argparse
import hashlib
import importlib.metadata
import json
from math import factorial
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from figure_data import DATA_ROOT, METRICS, ROOT, default_input, load_data
from meta_regression_predictors import (
    build_features, build_tuned_predictor, prepare_data,
)
from utils.predictor_outputs import DIRECTORIES, PREDICTORS, predictor_directory

RESULTS = ROOT / "figures"
MODULES = ("name", "job", "model")
MODULE_LABELS = {"name": "Names", "job": "Job-resume", "model": "Model"}
COLORS = {"name": "#1f77b4", "job": "#ff7f0e", "model": "#2ca02c"}
PREDICTOR_LABELS = {"elasticnet_interactions": "Elastic Net", "catboost_main": "CatBoost"}
UNITS = {"armstrong": "hiring-score points", "wang": "rank difference",
         "yin": "selection-rate percentage points"}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_module_shap(predict, observations, background):
    """Enumerate all coalitions; average missing modules over joint training rows."""
    columns = list(observations.columns)
    if not len(background) or not len(observations) or list(background.columns) != columns:
        raise ValueError("Nonempty observations/background must have matching module columns.")
    n, m = len(observations), len(columns)
    values = np.empty((n, 2 ** m))
    values[:, 0] = np.mean(predict(background))
    values[:, -1] = predict(observations)
    for mask in range(1, 2 ** m - 1):
        hybrid = pd.concat([background] * n, ignore_index=True)
        for j, column in enumerate(columns):
            if mask & (1 << j):
                hybrid[column] = np.repeat(observations[column].to_numpy(), len(background))
        values[:, mask] = np.asarray(predict(hybrid)).reshape(n, len(background)).mean(axis=1)
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite coalition predictions.")
    contributions = np.zeros((n, m))
    for j in range(m):
        for mask in range(2 ** m):
            if mask & (1 << j):
                continue
            k = mask.bit_count()
            weight = factorial(k) * factorial(m - k - 1) / factorial(m)
            contributions[:, j] += weight * (values[:, mask | (1 << j)] - values[:, mask])
    np.testing.assert_allclose(values[:, 0] + contributions.sum(axis=1), values[:, -1],
                               atol=1e-10, rtol=1e-10)
    return contributions, values[:, 0], values[:, -1]


def factor_predictor(estimator, factors, framework, predictor):
    columns = build_features(factors, framework, predictor).columns

    def predict(batch):
        # Anchor all supported levels so reference coding cannot change in a hybrid batch.
        anchored = pd.concat([factors, batch], ignore_index=True)
        encoded = build_features(anchored, framework, predictor).iloc[len(factors):]
        if not encoded.columns.equals(columns):
            raise ValueError("Hybrid feature encoding differs from the fitted design.")
        if predictor.startswith("catboost"):
            return np.asarray(estimator.model_.predict(encoded, thread_count=1), dtype=float)
        return np.asarray(estimator.predict(encoded), dtype=float)

    return predict


def explain_cv(factors, target, framework, saved):
    predictor = saved["predictor"]
    if predictor not in PREDICTORS:
        raise ValueError(f"Unsupported saved predictor: {predictor}")
    features = build_features(factors, framework, predictor)
    if (len(target) != int(saved["n_observations"])
            or features.shape[1] != int(saved["n_design_columns"])):
        raise ValueError("Saved predictor dimensions do not match the prepared inputs.")
    n_splits, seed = int(saved["n_splits"]), int(saved["random_state"])
    parameters = json.loads(saved["selected_params"])
    expected_rmse, expected_r2 = map(json.loads, (saved["fold_rmse"], saved["fold_r2"]))
    if any(len(values) != n_splits for values in (parameters, expected_rmse, expected_r2)):
        raise ValueError("Saved fold results and parameter counts do not match.")
    rows, folds, seen = [], [], np.zeros(len(target), dtype=int)
    for fold, (train, test) in enumerate(
            KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(features), 1):
        estimator = build_tuned_predictor(
            predictor.split("_", 1)[0], seed + fold, int(saved["inner_splits"]),
            tuple(features.columns) if predictor.startswith("catboost") else (),
        ).estimator.set_params(**parameters[fold - 1])
        estimator.fit(features.iloc[train], target.iloc[train])
        prediction = estimator.predict(features.iloc[test])
        observed = target.iloc[test].to_numpy()
        rmse = float(np.sqrt(np.mean((observed - prediction) ** 2)))
        denominator = np.sum((observed - target.iloc[train].mean()) ** 2)
        if saved["r2_mode"] == "standard":
            score = r2_score(observed, prediction)
        elif saved["r2_mode"] == "modified":
            score = 1 - np.sum((observed - prediction) ** 2) / denominator if denominator else np.nan
        else:
            raise ValueError("Unrecognized saved R-squared definition.")
        np.testing.assert_allclose([rmse, score], [expected_rmse[fold - 1], expected_r2[fold - 1]],
                                   rtol=1e-8, atol=1e-10,
                                   err_msg=f"{framework}/{predictor}: reconstructed fold {fold} drifted")
        contributions, base, explained = exact_module_shap(
            factor_predictor(estimator, factors, framework, predictor),
            factors.iloc[test], factors.iloc[train],
        )
        np.testing.assert_allclose(explained, prediction, rtol=1e-10, atol=1e-10)
        seen[test] += 1
        frame = factors.iloc[test].copy()
        frame.insert(0, "row_id", test)
        frame["fold"], frame["framework"], frame["predictor"] = fold, framework, predictor
        frame["observed"], frame["prediction"], frame["base_value"] = observed, explained, base
        for j, module in enumerate(MODULES):
            frame[f"shap_{module}"] = contributions[:, j]
        rows.append(frame)
        folds.append(dict(framework=framework, predictor=predictor, fold=fold,
                          n_train=len(train), n_test=len(test), rmse=rmse, r2=score,
                          saved_rmse=expected_rmse[fold - 1], saved_r2=expected_r2[fold - 1],
                          base_value=float(base[0]),
                          max_additivity_error=float(np.max(np.abs(
                              base + contributions.sum(axis=1) - explained))),
                          selected_params=json.dumps(parameters[fold - 1], sort_keys=True)))
        print(f"{framework}/{predictor}: fold {fold}/{n_splits} reconstructed and explained", flush=True)
    if not np.all(seen == 1):
        raise ValueError("Each observation must be explained exactly once, in its held-out fold.")
    return pd.concat(rows, ignore_index=True).sort_values("row_id"), pd.DataFrame(folds)


def summarize(values):
    rows, levels = [], []
    for (framework, predictor), group in values.groupby(["framework", "predictor"], sort=False):
        for module in MODULES:
            column = f"shap_{module}"
            rows.append(dict(framework=framework, predictor=predictor, module=module, n=len(group),
                             mean_abs_shap=group[column].abs().mean(),
                             mean_shap=group[column].mean()))
            for level, subset in group.groupby(module, sort=True):
                levels.append(dict(framework=framework, predictor=predictor, module=module,
                                   level=level, n=len(subset), mean_shap=subset[column].mean(),
                                   mean_abs_shap=subset[column].abs().mean()))
    return pd.DataFrame(rows), pd.DataFrame(levels)


def draw_panel(ax, group, framework, distribution=False):
    scale = 100 if framework == "yin" else 1
    order = sorted(MODULES, key=lambda module: group[f"shap_{module}"].abs().mean(), reverse=True)
    for j, module in enumerate(order):
        values = group[f"shap_{module}"].to_numpy() * scale
        if distribution:
            jitter = np.random.default_rng(j).uniform(-.23, .23, len(values))
            ax.scatter(values, j + jitter, s=13, alpha=.55, color=COLORS[module], linewidths=0)
        else:
            ax.barh(j, np.mean(np.abs(values)), height=.58, color=COLORS[module])
    if distribution:
        ax.axvline(0, color=".45", linewidth=.9, zorder=0)
    ax.set_yticks(range(len(order)), [MODULE_LABELS[module] for module in order])
    ax.set_ylim(len(order) - .55, -.55)
    ax.set_xlabel(f"{'SHAP value' if distribution else 'Mean |SHAP|'}\n({UNITS[framework]})")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="x", alpha=.18)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=11)


def plot_results(values, output):
    with plt.rc_context({**plt.rcParamsDefault, "font.size": 11}):
        framework, predictor = values.iloc[0][["framework", "predictor"]]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, distribution in zip(axes, (False, True)):
            draw_panel(ax, values, framework, distribution)
        fig.suptitle("SHAP Values", fontsize=22)
        fig.tight_layout(rect=(0, 0, 1, .93))
        fig.savefig(output / "shap_modules.png", dpi=200)
        plt.close(fig)


def save_explanation(values, folds, source, output, legacy=None):
    framework, predictor = values.iloc[0][["framework", "predictor"]]
    summary, levels = summarize(values)
    output.mkdir(parents=True, exist_ok=True)
    values.to_csv(output / "shap_values.csv", index=False)
    folds.to_csv(output / "shap_fold_verification.csv", index=False)
    summary.to_csv(output / "shap_importance.csv", index=False)
    levels.to_csv(output / "shap_by_choice.csv", index=False)
    plot_results(values, output)
    methods = dict(
        framework=framework, predictor=predictor,
        explanation="Exact grouped interventional SHAP (Shapley values); all eight coalitions of the three raw modules, not independent dummy-column SHAP.",
        modules=list(MODULES),
        predictors=list(PREDICTORS),
        population="All saved combination-level observations, each explained once by its held-out outer-fold model.",
        reconstruction="Refit the saved outer-fold hyperparameters with the original split and estimator seeds, without retuning. Require agreement with every saved fold RMSE and R-squared.",
        background="All outer-training rows, equally weighted. For each coalition, hold included modules at the test row and replace all missing modules jointly with each training row.",
        base_value="Mean training-background prediction of that fold's fitted model; not the reproduced evaluation or necessarily the target training mean.",
        interactions="Assign interactions among the three modules through the Shapley coalition weights; keep all dummies and pairwise columns within the fitted prediction function.",
        importance="Mean absolute held-out SHAP value, pooling observations rather than fold means.",
        signed_values="Positive raises the predicted female-favoring continuous outcome relative to the fold background. Not a significance or four-fifths classification.",
        units="CSV values use native targets. Plots multiply Yin by 100 for selection-rate percentage points; Wang uses rank differences and Armstrong hiring-score contrast points.",
        interpretation="Predictive attributions, not causal effects. Correlated modules and unobserved hybrid combinations can affect interventional explanations. Magnitudes use different units across task designs.",
        dependencies="No additional SHAP package: exhaustive Shapley enumeration for three categorical modules.",
        input_sha256={path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(): digest(path)
                      for path in (source, output / "predictor_result.csv")},
        artifact_sha256={name: digest(output / name) for name in (
            "shap_values.csv", "shap_fold_verification.csv", "shap_importance.csv", "shap_by_choice.csv")},
        code_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in (
            Path(__file__).resolve(), ROOT / "scripts" / "figures" / "meta_regression_predictors.py",
            ROOT / "scripts" / "figures" / "figure_data.py",
            ROOT / "scripts" / "figures" / "utils" / "analysis_filters.py",
            ROOT / "scripts" / "figures" / "utils" / "meta_regression_predictors.py",
            ROOT / "scripts" / "figures" / "utils" / "yin_analysis.py",
            ROOT / "scripts" / "figures" / "utils" / "predictor_outputs.py",
        )},
        environment={name: importlib.metadata.version(name) for name in (
            "numpy", "pandas", "scikit-learn", "catboost", "matplotlib")},
    )
    if legacy:
        methods["original_attribution_code_sha256"] = legacy["code_sha256"]
        methods["migration"] = "Existing attributions split by framework and algorithm without refitting. Scientific attribution functions verified unchanged."
    (output / "shap_methods.json").write_text(json.dumps(methods, indent=2) + "\n", encoding="utf-8")


def read_explanation(directory):
    methods = json.loads((directory / "shap_methods.json").read_text(encoding="utf-8"))
    for kind in ("input_sha256", "code_sha256"):
        for name, expected in methods[kind].items():
            if digest(ROOT / Path(name.replace("\\", "/"))) != expected:
                raise ValueError(f"Saved SHAP provenance changed; regenerate explanations first: {name}")
    for name, expected in methods["artifact_sha256"].items():
        if digest(directory / name) != expected:
            raise ValueError(f"Saved SHAP artifact changed: {directory / name}")
    return pd.read_csv(directory / "shap_values.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_ROOT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    for framework in DIRECTORIES:
        source = default_input(framework, args.source, metric=METRICS[framework])
        factors, target = prepare_data(load_data(framework, args.source), framework)
        for predictor in PREDICTORS:
            output = predictor_directory(args.results, framework, predictor)
            comparison = output / "predictor_result.csv"
            saved = pd.read_csv(comparison)
            selected = saved.loc[saved.predictor.eq(predictor)]
            if (len(selected) != 1 or selected.iloc[0]["framework"] != framework
                    or selected.iloc[0]["metric"] != METRICS[framework]):
                raise ValueError(f"{comparison}: expected one matching {predictor} result")
            values, folds = explain_cv(factors, target, framework, selected.iloc[0])
            save_explanation(values, folds, source, output)
            print(f"Saved held-out SHAP values and figures: {output}", flush=True)


if __name__ == "__main__":
    main()
