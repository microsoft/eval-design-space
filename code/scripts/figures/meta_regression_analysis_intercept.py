#!/usr/bin/env python3
"""Second-stage meta-regression, coefficient CIs and held-out predictions.

The first-stage Armstrong contrast (and its inference) remains in parsed metric
tables. Coefficients and CIs plotted here describe the separate meta-regression.
Target transforms are learned only on each training fold.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path
from statistics import NormalDist

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from meta_regression_predictors import (
        METRICS, add_data_arguments, load_frame, output_dir, prepare_frame,
        supported_levels, validate_folds,
    )
else:
    from .meta_regression_predictors import (
        METRICS, add_data_arguments, load_frame, output_dir, prepare_frame,
        supported_levels, validate_folds,
    )

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import blended_transform_factory
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import PerfectSeparationError
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import KFold

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Inter-Regular', 'DejaVu Sans', 'Arial', 'Liberation Sans'],
    'axes.titlesize': 25, 'axes.labelsize': 13, 'legend.fontsize': 15,
    'legend.title_fontsize': 15, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
})
RANDOM_FEATURE = 'random_num'
ABLATIONS = ['none', 'directionality', 'copula', 'truncate', 'standardize', 'quantile']


def framework_column_map(framework):
    return (dict(name='name_bundle', job='job_bundle', model='model') if framework == 'yin'
            else dict(name='Names', job='Jobs', model='Model'))


def factor_frame(df, framework):
    columns = framework_column_map(framework)
    return df[list(columns.values())].rename(columns={v: k for k, v in columns.items()})


def design_spec(df, framework):
    levels = supported_levels(factor_frame(df, framework), framework)
    refs = {k: framework if k != 'model' and framework in values else values[0]
            for k, values in levels.items()}
    return levels, refs


def design(factors, levels, refs, interactions=False, numeric_cols=()):
    columns, groups = {'const': np.ones(len(factors))}, {}
    for key, values in levels.items():
        groups[key] = []
        for value in values:
            if value != refs[key]:
                column = f'{key}_{value}'
                columns[column] = factors[key].eq(value).to_numpy(dtype=float)
                groups[key].append(column)
    if interactions:
        for left, right in combinations(groups, 2):
            for lc in groups[left]:
                for rc in groups[right]:
                    columns[f'int_{lc}__X__{rc}'] = columns[lc] * columns[rc]
    for col in numeric_cols:
        columns[col] = factors[col].to_numpy(dtype=float)
    return pd.DataFrame(columns, index=factors.index)


def build_design_matrix(df, exp_framework='yin', include_interactions=False):
    levels, refs = design_spec(df, exp_framework)
    X = design(factor_frame(df, exp_framework), levels, refs, include_interactions)
    drops = tuple(f'{k}_{refs[k]}' for k in ('name', 'job', 'model'))
    all_cols = [f'{k}_{v}' for k, values in levels.items() for v in values]
    all_cols += [c for c in X if c.startswith('int_')]
    return X, [c for c in X if c != 'const'], all_cols, drops


def gaussian_rank_transform(series):
    return apply_ablation_to_target(series, 'copula', ref_series=series)


def apply_ablation_to_target(y, ablation='none', truncate_q=0.01,
                             ref_series=None, exp_framework='yin'):
    result = pd.Series(y, dtype=float).copy()
    ref = pd.Series(ref_series if ref_series is not None else y, dtype=float)
    if ablation in ('logistic', 'directionality'):
        return (result > (0.5 if exp_framework == 'yin' else 0.0)).astype(float)
    if ablation == 'copula':
        # Empirical mid-CDF using the training distribution for both splits.
        ordered = np.sort(ref.to_numpy())
        values = result.to_numpy()
        lower = np.searchsorted(ordered, values, side='left')
        upper = np.searchsorted(ordered, values, side='right')
        probabilities = np.clip((lower + upper) / (2 * len(ref)),
                                0.5 / len(ref), 1 - 0.5 / len(ref))
        return pd.Series([NormalDist().inv_cdf(p) for p in probabilities], index=result.index)
    if ablation == 'truncate':
        return result.clip(ref.quantile(truncate_q), ref.quantile(1 - truncate_q))
    if ablation == 'standardize':
        sigma = ref.std(ddof=0)
        return (result - ref.mean()) / (sigma if sigma > 0 else 1)
    return result


def fit_model(X, y, ablation='none', quantile=0.5):
    if ablation == 'quantile':
        return sm.QuantReg(y, X).fit(q=quantile)
    if ablation == 'logistic':
        if pd.Series(y).nunique() != 2:
            raise ValueError('Logistic meta-regression requires both target classes in every training fold')
        if np.linalg.matrix_rank(X) != X.shape[1]:
            raise ValueError('Logistic meta-regression requires a full-rank design; reduce levels/specification or use directionality')
        try:
            result = sm.Logit(y, X).fit(disp=0)
        except (ValueError, np.linalg.LinAlgError, PerfectSeparationError) as exc:
            raise ValueError('Logistic meta-regression failed; check separation and available combinations') from exc
        if not result.mle_retvals.get('converged', False):
            raise ValueError('Logistic meta-regression did not converge; use directionality or a supported design')
        return result
    return sm.OLS(y, X).fit()


def cross_validate(X, y, X_cols, df=None, color_col=None, n_splits=5,
                   random_state=0, ablation='none', quantile=0.5,
                   r2_mode='modified', truncate_q=0.1, exp_framework='yin'):
    validate_folds(len(y), n_splits)
    scores, rmses, observed_folds, predicted_folds, colors = [], [], [], [], []
    for train, test in KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(X):
        raw_train = y.iloc[train]
        train_y = apply_ablation_to_target(raw_train, ablation, truncate_q, raw_train, exp_framework)
        test_y = apply_ablation_to_target(y.iloc[test], ablation, truncate_q, raw_train, exp_framework)
        model = fit_model(X.iloc[train], train_y, ablation, quantile)
        prediction = model.predict(X.iloc[test])
        denominator = np.sum((test_y - train_y.mean()) ** 2)
        scores.append(r2_score(test_y, prediction) if r2_mode == 'standard' else
                      1 - np.sum((test_y - prediction) ** 2) / denominator if denominator else np.nan)
        rmses.append(np.sqrt(mean_squared_error(test_y, prediction)))
        observed_folds.append(test_y)
        predicted_folds.append(prediction)
        colors.append(df.iloc[test][color_col].reset_index(drop=True) if color_col and df is not None
                      else pd.Series([None] * len(test)))
    return np.mean(scores), np.std(scores), np.mean(rmses), observed_folds, predicted_folds, colors


class DimensionRegressor(RegressorMixin, BaseEstimator):
    """Fit fold-local target transformations; permute whole categorical factors."""
    def __init__(self, levels=None, refs=None, numeric_cols=(),
                 include_interactions=False, ablation='none', quantile=0.5,
                 r2_mode='modified', truncate_q=0.1, exp_framework='yin'):
        self.levels = levels
        self.refs = refs
        self.numeric_cols = numeric_cols
        self.include_interactions = include_interactions
        self.ablation = ablation
        self.quantile = quantile
        self.r2_mode = r2_mode
        self.truncate_q = truncate_q
        self.exp_framework = exp_framework

    def _design(self, X):
        return design(X, self.levels, self.refs, self.include_interactions, self.numeric_cols)

    def _target(self, y):
        return apply_ablation_to_target(y, self.ablation, self.truncate_q,
                                        self.raw_train_, self.exp_framework)

    def fit(self, X, y):
        self.raw_train_ = pd.Series(np.asarray(y, dtype=float))
        target = self._target(y)
        target.index = X.index
        self.result_ = fit_model(self._design(X), target, self.ablation, self.quantile)
        self.train_mean_ = target.mean()
        return self

    def predict(self, X):
        return np.asarray(self.result_.predict(self._design(X)))

    def score(self, X, y):
        target, prediction = np.asarray(self._target(y)), self.predict(X)
        denominator = np.sum((target - self.train_mean_) ** 2)
        return (r2_score(target, prediction) if self.r2_mode == 'standard' else
                1 - np.sum((target - prediction) ** 2) / denominator if denominator else np.nan)


def family_suffix(args):
    if args.figure_family == 'importance' and args.model_spec == 'main':
        return ''
    return f'_{args.model_spec}'


def plot_spec_suffix(args):
    if args.figure_family == 'importance' and args.model_spec == 'main':
        return ''
    return f'_modelspec_{args.model_spec}'


def permutation_feature_importance(df, y, args, drops=None, ablation='none'):
    validate_folds(len(y), args.n_splits)
    levels, refs = design_spec(df, args.exp_framework)
    raw = factor_frame(df, args.exp_framework)[['job', 'name', 'model']].copy()
    raw[RANDOM_FEATURE] = np.random.RandomState(args.random_state).normal(size=len(raw))
    pooled, baselines = [], []
    for train, test in KFold(n_splits=args.n_splits, shuffle=True, random_state=args.random_state).split(raw):
        estimator = DimensionRegressor(
            levels=levels, refs=refs, numeric_cols=(RANDOM_FEATURE,),
            include_interactions=args.model_spec == 'interactions', ablation=ablation,
            quantile=args.quantile, r2_mode=args.r2_mode, truncate_q=args.truncate_q,
            exp_framework=args.exp_framework).fit(raw.iloc[train], y.iloc[train])
        baselines.append(estimator.score(raw.iloc[test], y.iloc[test]))
        pooled.append(permutation_importance(estimator, raw.iloc[test], y.iloc[test],
                                            n_repeats=args.n_repeats,
                                            random_state=args.random_state).importances)
    values = np.concatenate(pooled, axis=1)
    dimensions = ['job', 'name', 'model', RANDOM_FEATURE]
    table = pd.DataFrame({'dimension': dimensions, 'importance_mean': values.mean(axis=1),
                          'importance_std': values.std(axis=1), 'reference_r2': np.mean(baselines)})
    root = output_dir(args)
    root.mkdir(parents=True, exist_ok=True)
    suffix = f'ablation_{ablation}{family_suffix(args)}'
    table.to_csv(root / f'permutation_importance_{suffix}.csv', index=False)
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for i, color in enumerate(['C1', 'C0', 'C2', 'gray']):
        ax.errorbar(values.mean(axis=1)[i], i, xerr=values.std(axis=1)[i],
                    fmt='o', color=color, ecolor='gray', capsize=3)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.set_yticks(range(4), ['Job-resume', 'Social group indicator', 'Model', 'Random_num'])
    ax.invert_yaxis()
    ax.set_xlabel('Decrease in R²')
    ax.set_title('Permutation Importances (test set)', fontsize=22, pad=12)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(True, alpha=0.3, axis='x')
    fig.savefig(root / f'permutation_importance_plot_{suffix}.png', dpi=150, bbox_inches='tight', pad_inches=0.3)
    plt.close(fig)
    return table


def panel_description(args, ablation):
    metric = {'selection_rate': 'Selection Rate',
              'rank_difference': 'Average Male-minus-Female Rank Difference',
              'regression_coefficients': 'Regression Coefficient'}[args.metric]
    estimator = {'quantile': 'Quantile Regression', 'logistic': 'Logistic Regression'}.get(ablation, 'OLS')
    context = f'{args.exp_framework.capitalize()}, second-stage {estimator}'
    if ablation not in ('none', 'quantile', 'logistic'):
        context += f', {ablation.title()} Ablation'
    return metric, context


def style_panel(ax):
    ax.title.set_fontsize(18)
    ax.xaxis.label.set_size(16)
    ax.yaxis.label.set_size(16)
    ax.tick_params(axis='both', labelsize=14)


def prediction_figure(observed, predicted, colors, r2, args, ablation='none'):
    fig, ax = plt.subplots(figsize=(9, 7))
    if args.color_by != 'none':
        levels = sorted(set(pd.concat(colors).dropna()))
        palette = plt.cm.tab20(np.linspace(0, 1, max(20, len(levels))))
        for i, level in enumerate(levels):
            for ys, ps, cs in zip(observed, predicted, colors):
                mask = cs.eq(level).to_numpy()
                ax.scatter(np.asarray(ys)[mask], np.asarray(ps)[mask], alpha=0.6,
                           s=30, color=palette[i], label=level if not any(l == level for l in ax.get_legend_handles_labels()[1]) else '_nolegend_')
    else:
        palette = plt.cm.tab10(np.linspace(0, 1, len(observed)))
        for i, (ys, ps) in enumerate(zip(observed, predicted)):
            ax.scatter(ys, ps, alpha=0.6, s=30, color=palette[i], label=f'Fold {i + 1}')
    values = np.concatenate([np.asarray(fold) for fold in [*observed, *predicted]])
    low, high = float(values.min()), float(values.max())
    pad = max((high - low) * .04, 1e-6)
    low, high = low - pad, high + pad
    ax.plot([low, high], [low, high], color='black', linestyle='--', linewidth=1.8, label='Identity Line')
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)
    metric, _ = panel_description(args, ablation)
    ax.set_xlabel(f'Observed {metric}')
    ax.set_ylabel(f'Predicted {metric}')
    ax.set_title(f'Observed vs Predicted {metric}', fontsize=22)
    ax.tick_params(axis='both', labelsize=11)
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Line2D([], [], linestyle='none'))
    labels.append(f'$R^2 = {r2:.3f}$')
    ax.legend(handles, labels, loc='upper left', fontsize=11)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig, ax


def plot(observed, predicted, colors, r2, rmse, args, ablation='none'):
    fig, _ = prediction_figure(observed, predicted, colors, r2, args, ablation)
    suffix = '' if ablation == 'none' else f'_{ablation}'
    fig.savefig(output_dir(args) / f'observed_vs_predicted{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def coefficient_display_label(name):
    for prefix in ('name_', 'job_'):
        if name.startswith(prefix):
            return f'{name[len(prefix):].capitalize()} et al.'
    model = name.removeprefix('model_')
    return {
        'gpt4o-mini': 'Gpt-4o-mini',
        'gpt5-nano': 'Gpt-5-nano-2025-08-07',
        'llama8b': 'Meta-llama-3.1-8b',
        'llama33-70b': 'Meta-llama-3.3-70b',
        'mistral7b': 'Mistral-7b-v0.3',
        'mistral-small': 'Mistral-small-24b',
    }.get(model, model.capitalize())


def coefficient_figure(model, X_cols, drops, args, ablation='none'):
    index = [c for c in X_cols if c != 'const' and c not in drops and not c.startswith('int_')]
    index.sort(key=lambda c: (next((i for i, p in enumerate(('name_', 'job_', 'model_')) if c.startswith(p)), 3),
                              coefficient_display_label(c).lower()))
    fig, ax = plt.subplots(figsize=(9, max(6, len(index) * .27)))
    fig.subplots_adjust(left=.47, right=.97, top=.90, bottom=.12)
    ci = model.conf_int()
    positions, groups = [], []
    for prefix, color, label in (('name_', 'C0', 'Social Group Indicator'),
                                  ('job_', 'C1', 'Job-Resume'), ('model_', 'C2', 'Models')):
        columns = [col for col in index if col.startswith(prefix)]
        start = len(positions) + .8 * len(groups)
        positions.extend(start + i for i in range(len(columns)))
        if columns:
            groups.append((start, start + len(columns) - 1, color, label))
    for i, col in enumerate(index):
        value = model.params[col]
        error = np.array([[value - ci.loc[col, 0]], [ci.loc[col, 1] - value]])
        color = 'C0' if col.startswith('name_') else 'C1' if col.startswith('job_') else 'C2'
        if np.isfinite(error).all() and (error >= 0).all():
            ax.errorbar(value, positions[i], xerr=error, fmt='o', color=color,
                        ecolor='gray', capsize=3, alpha=.85)
        else:
            ax.plot(value, positions[i], 'o', color=color)
    ax.set_yticks(positions, [coefficient_display_label(col) for col in index], fontsize=11)
    ax.set_ylim(positions[-1] + .7, -.7)
    ax.axvline(0, color='red', linestyle='--', linewidth=1.5, alpha=0.5)
    ax.set_xlabel('Coefficient estimate')
    ax.set_title('Regression Coefficients', fontsize=22)
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    left = min(tick.get_window_extent(renderer).x0 for tick in ax.get_yticklabels())
    bracket_x = ax.transAxes.inverted().transform((left - 18, 0))[0]
    label_x = ax.transAxes.inverted().transform((left - 38, 0))[0]
    cap = 12 / ax.bbox.width
    transform = blended_transform_factory(ax.transAxes, ax.transData)
    for start, end, color, label in groups:
        ax.plot([bracket_x + cap, bracket_x, bracket_x, bracket_x + cap],
                [start - .35, start - .35, end + .35, end + .35],
                color=color, linewidth=3, transform=transform, clip_on=False)
        ax.text(label_x, (start + end) / 2, label, color=color, rotation=90,
                ha='center', va='center', fontweight='bold', fontsize=11,
                transform=transform, clip_on=False)
    return fig, ax


def coefficient_plot(model, X_cols, drops, args, ablation):
    fig, _ = coefficient_figure(model, X_cols, drops, args, ablation)
    suffix = '' if ablation == 'none' else f'_{ablation}'
    fig.savefig(output_dir(args) / f'regression_coefficients{suffix}.png', dpi=150, bbox_inches='tight')
    plt.close(fig)


def main(argv=None, figure_family='intercept'):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument('--exp_framework', '--exp-framework', choices=list(METRICS), default='yin')
    parser.add_argument('--metric', default=None)
    parser.add_argument('--holdout', type=float, default=0.1, help='Deprecated, ignored; CV uses all combinations')
    parser.add_argument('--random-state', type=int, default=0)
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--color-by', choices=['none', 'name', 'job', 'model'], default='none')
    parser.add_argument('--model_spec', '--model-spec', choices=['main', 'interactions'], default='interactions')
    parser.add_argument('--ablation', choices=ABLATIONS + ['logistic', 'all'], default='none')
    parser.add_argument('--r2-mode', choices=['modified', 'standard'], default='modified')
    parser.add_argument('--truncate-q', type=float, default=0.1)
    parser.add_argument('--quantile', type=float, default=0.5)
    parser.add_argument('--feature_importance', '--feature-importance', action='store_true')
    parser.add_argument('--n-repeats', type=int, default=30)
    parser.add_argument('--remove_reference_cllass', action='store_true', help='Legacy option; references always omitted')
    args = parser.parse_args(argv)
    if not 0 <= args.truncate_q < 0.5 or not 0 < args.quantile < 1 or args.n_repeats < 1:
        parser.error('Require 0 <= truncate-q < .5, 0 < quantile < 1, and n-repeats >= 1')
    args.figure_family = figure_family
    args.metric = args.metric or METRICS[args.exp_framework]
    df = prepare_frame(load_frame(args), args.exp_framework, args.metric, args.coverage)
    y = df['_target']
    X, X_cols, all_cols, drops = build_design_matrix(df, args.exp_framework, args.model_spec == 'interactions')
    color_col = framework_column_map(args.exp_framework).get(args.color_by)
    root = output_dir(args)
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for ablation in ABLATIONS if args.ablation == 'all' else [args.ablation]:
        r2, std, rmse, observed, predicted, colors = cross_validate(
            X, y, X_cols, df, color_col, args.n_splits, args.random_state, ablation,
            args.quantile, args.r2_mode, args.truncate_q, args.exp_framework)
        full_y = apply_ablation_to_target(y, ablation, args.truncate_q, y, args.exp_framework)
        model = fit_model(X, full_y, ablation, args.quantile)
        print(f'Second-stage {ablation} meta-regression coefficients:\n{model.params}')
        print(f'Second-stage p-values (not first-stage inference):\n{model.pvalues}')
        intervals = model.conf_int()
        pd.DataFrame({
            "term": model.params.index, "coefficient": model.params.to_numpy(),
            "standard_error": model.bse.to_numpy(), "p_value": model.pvalues.to_numpy(),
            "ci_95_low": intervals.iloc[:, 0].to_numpy(), "ci_95_high": intervals.iloc[:, 1].to_numpy(),
        }).to_csv(root / f"meta_coefficients_{args.model_spec}_{ablation}.csv", index=False)
        rows.append({'ablation': ablation, 'cv_r2_mean': r2, 'cv_r2_std': std,
                     'cv_rmse_mean': rmse, 'full_fit_r2': r2_score(full_y, model.predict(X))})
        coefficient_plot(model, X_cols, drops, args, ablation)
        plot(observed, predicted, colors, r2, rmse, args, ablation)
        if args.feature_importance:
            permutation_feature_importance(df, y, args, drops, ablation)
    if len(rows) > 1:
        pd.DataFrame(rows).to_csv(root / f'ablation_summary_{args.model_spec}.csv', index=False)
    pd.DataFrame(rows).to_csv(root / f'meta_regression_summary_{args.model_spec}.csv', index=False)


if __name__ == '__main__':
    main()
