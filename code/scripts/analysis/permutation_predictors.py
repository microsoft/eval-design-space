"""Paired held-out permutation importance, with a fitted numeric noise control by default."""

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from explain_predictors import (
    COLORS, DATA_ROOT, DIRECTORIES, METRICS, PREDICTORS, RESULTS,
    ROOT, UNITS, build_features, build_tuned_predictor, default_input, digest,
    factor_predictor, load_data, plt, predictor_directory, prepare_data, read_explanation,
)
from plot_predictor_predictions import verify_predictions


DIMENSIONS = ("job", "name", "model")
RANDOM_FEATURE = "random_num"
FEATURES = (*DIMENSIONS, RANDOM_FEATURE)
LABELS = {"job": "Job-resume", "name": "Social group indicator", "model": "Model",
          RANDOM_FEATURE: "Random_num"}
PLOT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Inter-Regular", "DejaVu Sans", "Arial", "Liberation Sans"],
    "axes.titlesize": 25, "axes.labelsize": 13, "legend.fontsize": 15,
    "legend.title_fontsize": 15, "xtick.labelsize": 13, "ytick.labelsize": 13,
}


def prediction_scores(observed, prediction, train_mean, r2_mode):
    observed, prediction = np.asarray(observed), np.asarray(prediction)
    if not np.isfinite(prediction).all():
        raise ValueError("Nonfinite predictions.")
    reference = train_mean if r2_mode == "modified" else observed.mean()
    if r2_mode not in ("modified", "standard"):
        raise ValueError("Unknown R-squared definition.")
    denominator = np.sum((observed - reference) ** 2)
    if denominator <= 0:
        raise ValueError("R-squared importance requires a positive reference sum of squares.")
    squared_errors = np.sum((prediction - observed) ** 2, axis=-1)
    return np.sqrt(squared_errors / len(observed)), 1 - squared_errors / denominator


def permuted_batches(test, dimension, n_repeats, seed, fold):
    rng = np.random.default_rng(np.random.SeedSequence([seed, fold, FEATURES.index(dimension)]))
    orders = np.array([rng.permutation(len(test)) for _ in range(n_repeats)])
    batch = pd.concat([test] * n_repeats, ignore_index=True)
    batch[dimension] = test[dimension].to_numpy()[orders].reshape(-1)
    return batch, orders


def permute_fold(predict, test, observed, train_mean, r2_mode, fold, n_repeats, seed):
    baseline = predict(test)
    baseline_rmse, baseline_r2 = prediction_scores(observed, baseline, train_mean, r2_mode)
    rows = []
    for dimension in FEATURES:
        if dimension not in test:
            continue
        batch, orders = permuted_batches(test, dimension, n_repeats, seed, fold)
        predictions = np.asarray(predict(batch)).reshape(n_repeats, len(test))
        rmse, r2 = prediction_scores(observed, predictions, train_mean, r2_mode)
        for repeat in range(n_repeats):
            rows.append(dict(
                fold=fold, dimension=dimension, repeat=repeat + 1, n_test=len(test),
                baseline_rmse=float(baseline_rmse), baseline_r2=float(baseline_r2),
                permuted_rmse=float(rmse[repeat]), permuted_r2=float(r2[repeat]),
                rmse_increase=float(rmse[repeat] - baseline_rmse),
                r2_decrease=float(baseline_r2 - r2[repeat]),
                permutation_sha256=hashlib.sha256(
                    orders[repeat].astype("<i8").tobytes()).hexdigest(),
            ))
    return pd.DataFrame(rows), baseline


def evaluate_permutations(factors, target, framework, saved, cached, n_repeats, seed):
    predictor = saved["predictor"]
    verify_predictions(cached, saved)
    ordered = cached.set_index("row_id").loc[np.arange(len(factors))]
    if any(not ordered[module].reset_index(drop=True).equals(factors[module].reset_index(drop=True))
           for module in DIMENSIONS):
        raise ValueError("Current module choices differ from the saved held-out observations.")
    np.testing.assert_allclose(ordered.observed, target, atol=1e-12, rtol=1e-12)
    features = build_features(factors, framework, predictor)
    if features.shape != (int(saved["n_observations"]), int(saved["n_design_columns"])):
        raise ValueError("Feature dimensions differ from the saved fitted models.")
    parameters = json.loads(saved["selected_params"])
    splits = KFold(n_splits=int(saved["n_splits"]), shuffle=True,
                   random_state=int(saved["random_state"]))
    if len(parameters) != splits.n_splits:
        raise ValueError("Expected one saved hyperparameter set per outer fold.")
    repeats, verification = [], []
    for fold, (train, test) in enumerate(splits.split(features), 1):
        estimator = build_tuned_predictor(
            predictor.split("_", 1)[0], int(saved["random_state"]) + fold,
            int(saved["inner_splits"]),
            tuple(features.columns) if predictor.startswith("catboost") else (),
        ).estimator.set_params(**parameters[fold - 1])
        estimator.fit(features.iloc[train], target.iloc[train])
        predict = factor_predictor(estimator, factors, framework, predictor)
        expected = ordered.loc[test, "prediction"].to_numpy()
        prediction = predict(factors.iloc[test])
        np.testing.assert_allclose(prediction, expected, rtol=1e-8, atol=1e-10,
                                   err_msg=f"{framework}/{predictor}: reconstructed predictions drifted")
        repeated, baseline = permute_fold(
            predict, factors.iloc[test], target.iloc[test].to_numpy(),
            target.iloc[train].mean(), saved["r2_mode"], fold, n_repeats, seed)
        np.testing.assert_allclose(baseline, expected, rtol=1e-8, atol=1e-10)
        repeats.append(repeated)
        verification.append(dict(
            framework=framework, predictor=predictor, fold=fold, n_train=len(train), n_test=len(test),
            baseline_rmse=repeated.baseline_rmse.iloc[0], baseline_r2=repeated.baseline_r2.iloc[0],
            saved_rmse=json.loads(saved["fold_rmse"])[fold - 1],
            saved_r2=json.loads(saved["fold_r2"])[fold - 1],
            max_prediction_error=float(np.max(np.abs(baseline - expected))),
            selected_params=json.dumps(parameters[fold - 1], sort_keys=True),
        ))
        print(f"{framework}/{predictor}: fold {fold}/{splits.n_splits} verified and permuted",
              flush=True)
    repeats = pd.concat(repeats, ignore_index=True)
    repeats.insert(0, "predictor", predictor)
    repeats.insert(0, "framework", framework)
    return repeats, pd.DataFrame(verification)


def add_random_control(factors, seed):
    augmented = factors.copy()
    augmented[RANDOM_FEATURE] = np.random.RandomState(seed).normal(size=len(factors))
    return augmented


def control_features(factors, framework, predictor):
    features = build_features(factors[["name", "job", "model"]], framework, predictor)
    noise = factors[RANDOM_FEATURE].to_numpy(dtype=float)
    if not np.isfinite(noise).all():
        raise ValueError("The random control must be finite numeric values.")
    features[RANDOM_FEATURE] = noise
    return features


def control_predictor(estimator, factors, framework, predictor):
    columns = control_features(factors, framework, predictor).columns

    def predict(batch):
        anchored = pd.concat([factors, batch], ignore_index=True)
        encoded = control_features(anchored, framework, predictor).iloc[len(factors):]
        if not encoded.columns.equals(columns):
            raise ValueError("Shuffled feature encoding differs from the noise-augmented design.")
        if predictor.startswith("catboost"):
            return np.asarray(estimator.model_.predict(encoded, thread_count=1), dtype=float)
        return np.asarray(estimator.predict(encoded), dtype=float)

    return predict


def evaluate_control(factors, target, framework, saved, n_repeats, seed, control_seed):
    predictor = saved["predictor"]
    original = build_features(factors, framework, predictor)
    if original.shape != (int(saved["n_observations"]), int(saved["n_design_columns"])):
        raise ValueError("Prepared observations differ from the original model design.")
    factors = add_random_control(factors, control_seed)
    features = control_features(factors, framework, predictor)
    splits = KFold(n_splits=int(saved["n_splits"]), shuffle=True,
                   random_state=int(saved["random_state"]))
    categorical = tuple(column for column in features if column != RANDOM_FEATURE)
    repeats, verification, predictions = [], [], []
    seen = np.zeros(len(target), dtype=int)
    for fold, (train, test) in enumerate(splits.split(features), 1):
        print(f"{framework}/{predictor}: tuning noise-augmented fold {fold}/{splits.n_splits}",
              flush=True)
        search = build_tuned_predictor(
            predictor.split("_", 1)[0], int(saved["random_state"]) + fold,
            int(saved["inner_splits"]), categorical if predictor.startswith("catboost") else (),
        )
        search.fit(features.iloc[train], target.iloc[train])
        estimator = search.best_estimator_
        predict = control_predictor(estimator, factors, framework, predictor)
        expected = np.asarray(estimator.predict(features.iloc[test]), dtype=float)
        repeated, baseline = permute_fold(
            predict, factors.iloc[test], target.iloc[test].to_numpy(),
            target.iloc[train].mean(), saved["r2_mode"], fold, n_repeats, seed)
        np.testing.assert_allclose(baseline, expected, rtol=1e-10, atol=1e-12)
        repeats.append(repeated)
        verification.append(dict(
            framework=framework, predictor=predictor, fold=fold, n_train=len(train), n_test=len(test),
            n_design_columns=features.shape[1], inner_splits=int(saved["inner_splits"]),
            estimator_seed=int(saved["random_state"]) + fold,
            baseline_rmse=repeated.baseline_rmse.iloc[0], baseline_r2=repeated.baseline_r2.iloc[0],
            original_model_rmse=json.loads(saved["fold_rmse"])[fold - 1],
            original_model_r2=json.loads(saved["fold_r2"])[fold - 1],
            inner_cv_best_rmse=float(-search.best_score_),
            max_prediction_error=float(np.max(np.abs(baseline - expected))),
            selected_params=json.dumps(search.best_params_, sort_keys=True),
        ))
        frame = factors.iloc[test].copy()
        frame.insert(0, "row_id", test)
        frame["framework"], frame["predictor"], frame["fold"] = framework, predictor, fold
        frame["observed"], frame["prediction"] = target.iloc[test].to_numpy(), baseline
        frame["train_mean"], frame["r2_mode"] = target.iloc[train].mean(), saved["r2_mode"]
        predictions.append(frame)
        seen[test] += 1
        print(f"{framework}/{predictor}: fold {fold}/{splits.n_splits} fitted and permuted",
              flush=True)
    if not np.all(seen == 1):
        raise ValueError("Each observation must have exactly one held-out prediction.")
    repeats = pd.concat(repeats, ignore_index=True)
    repeats.insert(0, "predictor", predictor)
    repeats.insert(0, "framework", framework)
    return repeats, pd.DataFrame(verification), pd.concat(predictions).sort_values("row_id")


def summarize(repeats):
    rows = []
    for dimension in FEATURES:
        group = repeats.loc[repeats.dimension.eq(dimension)]
        if group.empty:
            continue
        baselines = group.drop_duplicates("fold")
        rows.append(dict(
            framework=group.framework.iloc[0], predictor=group.predictor.iloc[0],
            dimension=dimension,
            importance_mean=group.r2_decrease.mean(), importance_std=group.r2_decrease.std(ddof=0),
            reference_r2=baselines.baseline_r2.mean(),
            rmse_increase_mean=group.rmse_increase.mean(),
            rmse_increase_std=group.rmse_increase.std(ddof=0),
            reference_rmse=baselines.baseline_rmse.mean(),
            n_folds=group.fold.nunique(), n_repeats_per_fold=group["repeat"].nunique(),
            n_permutations=len(group), r2_importance_metric="decrease_in_r2",
        ))
    return pd.DataFrame(rows)


def plot_limits(tables, framework, metric):
    combined = pd.concat(tables, ignore_index=True)
    mean, std = (("importance_mean", "importance_std") if metric == "r2"
                 else ("rmse_increase_mean", "rmse_increase_std"))
    scale = 100 if framework == "yin" and metric == "rmse" else 1
    low = min(0., float((combined[mean] - combined[std]).min() * scale))
    high = max(0., float((combined[mean] + combined[std]).max() * scale))
    margin = .05 * (high - low) if high > low else .01
    return low - margin, high + margin


def draw_importance(ax, table, framework, metric, limits):
    mean, std = (("importance_mean", "importance_std") if metric == "r2"
                 else ("rmse_increase_mean", "rmse_increase_std"))
    scale = 100 if framework == "yin" and metric == "rmse" else 1
    indexed = table.set_index("dimension")
    dimensions = [dimension for dimension in FEATURES if dimension in indexed.index]
    for position, dimension in enumerate(dimensions):
        ax.errorbar(indexed.loc[dimension, mean] * scale, position,
                    xerr=indexed.loc[dimension, std] * scale, fmt="o",
                    color=COLORS.get(dimension, "gray"), ecolor="gray", capsize=3)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5, alpha=.5)
    ax.set_yticks(range(len(dimensions)), [LABELS[dimension] for dimension in dimensions])
    ax.invert_yaxis()
    ax.set_xlim(limits)
    ax.set_xlabel("Decrease in R\u00b2" if metric == "r2"
                  else f"Increase in RMSE\n({UNITS[framework]})")
    ax.set_title("Permutation Importances (test set)", fontsize=22, pad=12)
    ax.xaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ax.grid(True, alpha=.3, axis="x")


def save_results(repeats, folds, table, source, output, limits, n_repeats, seed, previous=None,
                 predictions=None, control_seed=None):
    framework, predictor = table.iloc[0][["framework", "predictor"]]
    has_control = table.dimension.eq(RANDOM_FEATURE).any()
    with plt.rc_context({**plt.rcParamsDefault, **PLOT_STYLE}):
        for metric in ("r2", "rmse"):
            fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
            draw_importance(ax, table, framework, metric, limits[metric])
            suffix = "" if metric == "r2" else "_rmse"
            fig.savefig(output / f"permutation_importance{suffix}.png",
                        dpi=150, bbox_inches="tight", pad_inches=.3)
            plt.close(fig)
    table[["dimension", "importance_mean", "importance_std", "reference_r2"]].to_csv(
        output / "permutation_importance.csv", index=False)
    table[["dimension", "rmse_increase_mean", "rmse_increase_std", "reference_rmse"]].rename(
        columns={"rmse_increase_mean": "importance_mean",
                 "rmse_increase_std": "importance_std"}).to_csv(
                     output / "permutation_importance_rmse.csv", index=False)
    table.to_csv(output / "permutation_summary.csv", index=False)
    repeats.to_csv(output / "permutation_repeats.csv", index=False)
    folds.to_csv(output / "permutation_fold_verification.csv", index=False)
    if predictions is not None:
        predictions.to_csv(output / "permutation_predictions.csv", index=False)
    if not has_control and previous is None:
        (output / "permutation_predictions.csv").unlink(missing_ok=True)
    artifacts = ["permutation_importance.csv", "permutation_importance_rmse.csv",
                 "permutation_summary.csv", "permutation_repeats.csv",
                 "permutation_fold_verification.csv",
                 *[f"permutation_importance{suffix}.png"
                   for suffix in ("", "_rmse")]]
    inputs = [source, output / "predictor_result.csv"]
    if has_control:
        artifacts.append("permutation_predictions.csv")
    else:
        inputs.extend((output / "shap_values.csv", output / "shap_methods.json"))
    code = [Path(__file__).resolve(), ROOT / "scripts" / "analysis" / "explain_predictors.py",
            ROOT / "scripts" / "analysis" / "plot_predictor_predictions.py",
            ROOT / "scripts" / "figures" / "meta_regression_predictors.py",
            ROOT / "scripts" / "figures" / "figure_data.py",
            ROOT / "scripts" / "figures" / "utils" / "analysis_filters.py",
            ROOT / "scripts" / "figures" / "utils" / "meta_regression_predictors.py",
            ROOT / "scripts" / "figures" / "utils" / "yin_analysis.py",
            ROOT / "scripts" / "figures" / "utils" / "predictor_outputs.py"]
    methods = dict(
        framework=framework, predictor=predictor, n_repeats=n_repeats, permutation_seed=seed,
        reconstruction=(
            "Refit noise-augmented models with the original outer folds, inner folds, estimator seeds "
            "and hyperparameter grids. Rerun each inner search using only its outer-training rows. "
            "These are not the original SHAP/prediction models; their outputs remain unchanged."
            if has_control else
            "Refit saved outer-fold settings with original estimator seeds; no hyperparameter "
            "search. Require agreement with every saved held-out prediction and fold score."),
        modules=list(DIMENSIONS),
        features=table.dimension.tolist(),
        permutation="Shuffle one original categorical column or the fitted numeric control within the "
                    "held-out fold; preserve all other "
                    "columns and column frequencies. Rebuild the complete encoded design, including "
                    "Elastic Net interaction columns, inside the fitted prediction function.",
        pairing="Same folds and exact permutation indices for both predictors within a task design. "
                "NumPy SeedSequence([permutation_seed, outer_fold, dimension_index]); each repeat "
                "also records the SHA256 of its little-endian int64 permutation indices.",
        scores="In permutation_importance.csv, importance_mean/std are decrease in the saved model's "
               "R-squared definition. In permutation_importance_rmse.csv they are RMSE increases "
               "in native target units. The full summary retains rmse_increase_mean/std explicitly. "
               "The modified R-squared denominator uses the original outer-training target mean.",
        aggregation="Equal weight per fold and repeat; population SD across all fold/repeat scores, "
                    "matching the existing OLS importance summary. Whiskers are not confidence intervals "
                    "or standard errors; folds overlap in training and repeats reuse the same test data.",
        plot="Same OLS title, font family, font sizes, 10-by-5-inch constrained-layout canvas, "
             "point/SD whiskers, module labels, orange/blue/green colors, zero line, tick formatting, "
             "grid, and 150-dpi tight export with 0.3-inch padding. The main R-squared CSV uses "
             "the same four columns as OLS; full statistics remain in permutation_summary.csv. "
             "RMSE CSV uses the same mean/std format with reference_rmse. "
             "R-squared-decrease and RMSE-increase figures share limits across the two predictors within "
             "each task design. Only Yin RMSE plots multiply native values by 100 for percentage points.",
        controls=(
            "One independent standard-normal random_num per prepared observation, generated before CV "
            "with NumPy RandomState(control_seed), matching the OLS generator. Identical noise values "
            "for both algorithms within each task design. Elastic Net adds one standardized numeric "
            "main effect (no explicit noise interactions), matching OLS; CatBoost treats it as numeric "
            "and can learn interactions. No refitting after shuffling; no categories or rows discarded. "
            "A single noise feature is a sanity check, not a significance threshold or a "
            "capacity-matched null for multi-level modules."
            if has_control else
            "No added random-feature control: the saved models were not fitted with one. "
            "No refitting after shuffling; no discarded reference configurations or categories."),
        interpretation="Predictive reliance, including interactions involving each shuffled module; "
                       "not isolated interaction strength or a causal effect. Scores can be negative, "
                       "are not clipped, and do not have to add up.",
        input_sha256={path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix(): digest(path)
                      for path in inputs},
        code_sha256={path.relative_to(ROOT).as_posix(): digest(path) for path in code},
        artifact_sha256={name: digest(output / name) for name in artifacts},
        environment={package: importlib.metadata.version(package) for package in (
            "numpy", "pandas", "scikit-learn", "catboost", "matplotlib")},
    )
    if has_control and previous is None:
        methods["control_seed"] = control_seed
        methods["random_feature_sha256"] = hashlib.sha256(
            predictions.sort_values("row_id")[RANDOM_FEATURE].to_numpy(dtype="<f8").tobytes()).hexdigest()
    if previous is not None:
        methods = {
            **previous,
            **{key: methods[key] for key in ("scores", "plot", "artifact_sha256")},
            "plot_code_sha256": {Path(__file__).resolve().relative_to(ROOT).as_posix(): digest(Path(__file__))},
            "plot_environment": methods["environment"],
            "rendering": "Restyled verified saved statistics without fitting models or rerunning shuffles. "
                         "Numerical input/code/environment hashes retain the original computation "
                         "provenance; plot_code_sha256 and plot_environment describe this rendering.",
        }
    (output / "permutation_methods.json").write_text(
        json.dumps(methods, indent=2) + "\n", encoding="utf-8")


def replot_saved(results, frameworks):
    for framework in frameworks:
        cached = []
        for predictor in PREDICTORS:
            output = predictor_directory(results, framework, predictor)
            methods = json.loads((output / "permutation_methods.json").read_text(encoding="utf-8"))
            if methods["framework"] != framework or methods["predictor"] != predictor:
                raise ValueError(f"{output}: mismatched permutation results.")
            # Plot-only edits to upstream code or metadata do not change frozen numerical results.
            for name, expected in methods["input_sha256"].items():
                path = ROOT / Path(name.replace("\\", "/"))
                if path.suffix == ".csv" and digest(path) != expected:
                    raise ValueError(f"Saved numerical input changed: {path}")
            for name, expected in methods["artifact_sha256"].items():
                if digest(output / name) != expected:
                    raise ValueError(f"Saved permutation artifact changed: {output / name}")
            summary_path = output / "permutation_summary.csv"
            if not summary_path.is_file():
                summary_path = output / "permutation_importance.csv"
            table = pd.read_csv(summary_path, float_precision="round_trip")
            repeats = pd.read_csv(output / "permutation_repeats.csv", float_precision="round_trip")
            folds = pd.read_csv(output / "permutation_fold_verification.csv", float_precision="round_trip")
            pd.testing.assert_frame_equal(table, summarize(repeats),
                                          check_exact=False, rtol=1e-10, atol=1e-12)
            source_paths = [ROOT / Path(name.replace("\\", "/")) for name in methods["input_sha256"]
                            if Path(name).name not in (
                                "predictor_result.csv", "shap_values.csv", "shap_methods.json")]
            if len(source_paths) != 1:
                raise ValueError("Expected one prepared scientific input.")
            cached.append((repeats, folds, table, source_paths[0], output, methods))
        limits = {metric: plot_limits([item[2] for item in cached], framework, metric)
                  for metric in ("r2", "rmse")}
        for repeats, folds, table, source, output, methods in cached:
            save_results(repeats, folds, table, source, output, limits, methods["n_repeats"],
                         methods["permutation_seed"], previous=methods)
            print(f"Restyled saved permutation importance: {output}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DATA_ROOT)
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--framework", choices=("all", *DIRECTORIES), default="all")
    parser.add_argument("--n-repeats", type=int, default=30)
    parser.add_argument("--permutation-seed", type=int, default=0)
    parser.add_argument("--control-seed", type=int, default=0)
    parser.add_argument("--no-random-control", action="store_true",
                        help="Reconstruct original three-module models instead of fitting a noise control.")
    parser.add_argument("--plots-only", action="store_true",
                        help="Restyle verified saved results without refitting or new permutations.")
    args = parser.parse_args(argv)
    if args.n_repeats < 1 or args.permutation_seed < 0 or not 0 <= args.control_seed < 2 ** 32:
        parser.error("Require positive repeats, a nonnegative permutation seed and a uint32 control seed.")
    frameworks = tuple(DIRECTORIES) if args.framework == "all" else (args.framework,)
    if args.plots_only:
        replot_saved(args.results, frameworks)
        return
    for framework in frameworks:
        source = default_input(framework, args.source, metric=METRICS[framework])
        factors, target = prepare_data(load_data(framework, args.source), framework)
        results, tables, pair_check = [], [], None
        for predictor in PREDICTORS:
            output = predictor_directory(args.results, framework, predictor)
            saved = pd.read_csv(output / "predictor_result.csv")
            if (len(saved) != 1 or saved.iloc[0].predictor != predictor
                    or saved.iloc[0].framework != framework or saved.iloc[0].metric != METRICS[framework]):
                raise ValueError(f"{output}: expected one matching saved model.")
            predictions = None
            if args.no_random_control:
                cached = read_explanation(output)
                repeats, folds = evaluate_permutations(
                    factors, target, framework, saved.iloc[0], cached,
                    args.n_repeats, args.permutation_seed)
            else:
                repeats, folds, predictions = evaluate_control(
                    factors, target, framework, saved.iloc[0],
                    args.n_repeats, args.permutation_seed, args.control_seed)
            pairing = repeats[["fold", "dimension", "repeat", "n_test", "permutation_sha256"]]
            if pair_check is not None:
                pd.testing.assert_frame_equal(pair_check, pairing)
            pair_check = pairing
            table = summarize(repeats)
            tables.append(table)
            results.append((repeats, folds, table, output, predictions))
        limits = {metric: plot_limits(tables, framework, metric) for metric in ("r2", "rmse")}
        for repeats, folds, table, output, predictions in results:
            save_results(repeats, folds, table, source, output, limits,
                         args.n_repeats, args.permutation_seed,
                         predictions=predictions, control_seed=args.control_seed)
            print(f"Saved permutation importance: {output}", flush=True)


if __name__ == "__main__":
    main()
