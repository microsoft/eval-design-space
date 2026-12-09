#!/usr/bin/env python3
"""Second-stage prediction of parsed combination-level gender outcomes.

Armstrong targets are first-stage gender contrasts, not raw hiring scores.
Wang differences and Armstrong contrasts are positive when favoring women.
Missing combinations are not imputed or expanded into seed replicates.
"""
import argparse
import ast
import json
import sys
import time
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import ElasticNet, LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from utils.analysis_filters import CANONICAL_MODELS as MODELS, MODEL_ALIASES
from utils.meta_regression_predictors import regression_names
from utils.predictor_outputs import write_predictor_results
from utils.yin_analysis import filter_yin_jobs, job_bundles_for_framework
from figure_data import METRICS, YIN_PARSERS

ROOT = Path(__file__).resolve().parents[2]
JOBS = ['armstrong', 'rozado', 'wen', 'wang', 'karvonen', 'zollo', 'yin']
CV_MODELS = ['elasticnet_interactions', 'catboost_main', 'elasticnet_main',
             'catboost_interactions', 'ols_main', 'ols_interactions']


def repo_path(path):
    path = Path(path).expanduser()
    return path if path.is_absolute() else ROOT / path


def output_dir(args):
    if getattr(args, "output_dir", None):
        return repo_path(args.output_dir)
    root = ROOT / 'figures' / args.yin_parser
    if args.coverage == 'complete':
        root = root / 'complete'
    return root / 'meta' / args.exp_framework


def load_frame(args):
    if args.input:
        return pd.read_csv(repo_path(args.input))
    if __package__:
        from .figure_data import load_data
    else:
        from figure_data import load_data
    return load_data(args.exp_framework, data_dir=args.data_dir,
                     yin_parser=args.yin_parser, coverage=args.coverage, metric=args.metric)


def scalar_result(value):
    if not isinstance(value, (list, tuple)) and pd.isna(value):
        return np.nan
    if isinstance(value, str):
        if not value.strip():
            return np.nan
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError(f'Invalid scalar Result_Vector: {value!r}') from exc
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            return np.nan
        if len(value) != 1:
            raise ValueError('Expected exactly one combination-level outcome')
        value = value[0]
    return float(value)


def prepare_frame(frame, framework, metric=None, coverage='all'):
    """Select one finite aggregate per canonical combination; retain inference."""
    metric = metric or METRICS[framework]
    if metric != METRICS[framework]:
        raise ValueError(f'{framework} meta target must be {METRICS[framework]}')
    df = frame.copy()
    columns = (['name_bundle', 'job_bundle', 'model'] if framework == 'yin'
               else ['Names', 'Jobs', 'Model'])
    name, job, model = columns
    for column in (name, job):
        df[column] = df[column].astype(str).str.strip().str.lower().replace({'gaebler': 'gaeb'})
    df = df.loc[~df[name].eq('seshadri')].copy()
    if coverage == 'complete':
        if 'missing_responses' in df:
            missing = pd.to_numeric(df['missing_responses'], errors='raise')
            if missing.isna().any() or missing.lt(0).any():
                raise ValueError('Invalid missing-response count')
            df = df.loc[missing.eq(0)].copy()
        elif 'Coverage' in df:
            df = df.loc[df['Coverage'].astype(str).str.lower().eq('complete')].copy()
        else:
            raise ValueError('--coverage complete requires missing_responses or categorical Coverage')
    if framework == 'yin':
        df = filter_yin_jobs(df)
        df = df.loc[df['gender'].eq('W') & ~df[name].eq('wang')].copy()
        if 'job' in df:
            df = df.loc[df['job'].astype(str).str.upper().eq('ALL')].copy()
        if 'rank' in df:
            df = df.loc[pd.to_numeric(df['rank'], errors='coerce').eq(1)].copy()
    else:
        df = df.loc[df['Metric'].eq(metric)
                    & df['Sensitive_Attribute_Vector'].eq("['Woman']")].copy()
        if 'Random_State' in df:
            df = df.loc[pd.to_numeric(df['Random_State'], errors='coerce').eq(42)].copy()
    aliases = {str(k).lower(): v for k, v in MODEL_ALIASES.items()}
    aliases.update({str(m).lower(): m for m in MODELS})
    normalized = df[model].astype(str).str.strip().str.lower().map(aliases)
    if normalized.isna().any():
        raise ValueError(f'Unrecognized model identifiers: {df.loc[normalized.isna(), model].unique().tolist()}')
    df[model] = normalized
    if not df[name].isin(regression_names(framework)).all():
        raise ValueError(f'{framework}: unrecognized name module')
    if not df[job].isin(job_bundles_for_framework(framework, JOBS)).all():
        raise ValueError(f'{framework}: unrecognized job module')
    df = df.drop_duplicates(columns, keep='last').sort_values(columns).reset_index(drop=True)
    target = (pd.to_numeric(df[metric], errors='coerce') if framework == 'yin'
              else df['Result_Vector'].map(scalar_result))
    finite = np.isfinite(target)
    df = df.loc[finite].reset_index(drop=True)
    df['_target'] = target.loc[finite].to_numpy()
    if df.empty:
        raise ValueError(f'{framework}: no finite combination-level observations')
    print(f'{framework}: {len(frame)} source rows -> {len(df)} finite combinations; no imputation.')
    return df


def prepare_data(frame, framework, metric=None, coverage='all'):
    df = prepare_frame(frame, framework, metric, coverage)
    columns = (['name_bundle', 'job_bundle', 'model'] if framework == 'yin'
               else ['Names', 'Jobs', 'Model'])
    factors = df[columns].copy()
    factors.columns = ['name', 'job', 'model']
    return factors, df['_target']


def supported_levels(factors, framework):
    preferred = {'name': regression_names(framework),
                 'job': job_bundles_for_framework(framework, JOBS), 'model': list(MODELS)}
    return {key: [v for v in values if factors[key].eq(v).any()]
            for key, values in preferred.items()}


def build_features(factors, framework, model_name):
    interactions = model_name.endswith('_interactions')
    if model_name.startswith('catboost'):
        features = factors.astype(str).copy()
        if interactions:
            for left, right in combinations(factors.columns, 2):
                features[f'{left}_{right}'] = features[left] + '__' + features[right]
        return features
    groups, columns = {}, {'const': np.ones(len(factors))}
    for factor, values in supported_levels(factors, framework).items():
        reference = framework if factor != 'model' and framework in values else values[0]
        groups[factor] = {}
        for value in values:
            if value != reference:
                key = f'{factor}_{value}'
                groups[factor][key] = factors[factor].eq(value).astype(float).to_numpy()
                columns[key] = groups[factor][key]
    if interactions:
        for left, right in combinations(groups, 2):
            for ln, lv in groups[left].items():
                for rn, rv in groups[right].items():
                    columns[f'{ln}__X__{rn}'] = lv * rv
    return pd.DataFrame(columns, index=factors.index)


class SklearnCatBoostRegressor(RegressorMixin, BaseEstimator):
    """Cloneable CatBoost adapter; no implicit optional-dependency fallback."""
    def __init__(self, iterations=250, depth=6, learning_rate=0.1,
                 l2_leaf_reg=3.0, random_state=0, cat_features=()):
        self.iterations = iterations
        self.depth = depth
        self.learning_rate = learning_rate
        self.l2_leaf_reg = l2_leaf_reg
        self.random_state = random_state
        self.cat_features = cat_features

    def fit(self, X, y):
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError('CatBoost selected but unavailable; install catboost or select another --cv-models option') from exc
        self.model_ = CatBoostRegressor(
            iterations=self.iterations, depth=self.depth, learning_rate=self.learning_rate,
            l2_leaf_reg=self.l2_leaf_reg, random_seed=self.random_state,
            cat_features=list(self.cat_features), loss_function='RMSE', verbose=False,
            allow_writing_files=False, thread_count=1)
        self.model_.fit(X, y)
        return self

    def predict(self, X):
        return self.model_.predict(X)


def build_tuned_predictor(predictor, random_state, inner_splits, cat_features=(), n_jobs=1,
                          verbose=0):
    if predictor == 'elasticnet':
        estimator = Pipeline([('scale', StandardScaler()),
                              ('model', ElasticNet(max_iter=200000, tol=1e-3, random_state=random_state))])
        grid = {'model__alpha': [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0],
                'model__l1_ratio': [0.1, 0.5, 0.9]}
    elif predictor == 'catboost':
        estimator = SklearnCatBoostRegressor(random_state=random_state, cat_features=cat_features)
        grid = {'depth': [4, 6], 'learning_rate': [0.03, 0.1], 'l2_leaf_reg': [3.0]}
    else:
        raise ValueError(f'Unsupported tuned predictor: {predictor}')
    return GridSearchCV(estimator, grid, scoring='neg_root_mean_squared_error',
                        cv=KFold(n_splits=inner_splits, shuffle=True, random_state=random_state),
                        n_jobs=n_jobs, refit=True, error_score='raise', verbose=verbose)


def validate_folds(n, n_splits):
    if not 2 <= n_splits <= n // 2:
        raise ValueError('Outer CV requires at least two folds and two test observations per fold')


def evaluate(features, target, model_name, n_splits=5, inner_splits=3,
             random_state=0, r2_mode='modified', n_jobs=1, progress=None):
    validate_folds(len(target), n_splits)
    predictor = model_name.split('_', 1)[0]
    if predictor != 'ols' and not 2 <= inner_splits <= len(target) - int(np.ceil(len(target) / n_splits)):
        raise ValueError('Inner CV folds exceed available outer-training observations')
    r2_values, rmse_values, parameters = [], [], []
    for fold, (train, test) in enumerate(KFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(features), 1):
        started = time.monotonic()
        if progress:
            progress('fold_started', predictor=model_name, fold=fold, n_splits=n_splits)
        model = (LinearRegression(fit_intercept=False) if predictor == 'ols' else
                 build_tuned_predictor(predictor, random_state + fold, inner_splits,
                                       tuple(features.columns) if predictor == 'catboost' else (), n_jobs,
                                       verbose=2 if progress else 0))
        model.fit(features.iloc[train], target.iloc[train])
        prediction = model.predict(features.iloc[test])
        observed = target.iloc[test].to_numpy()
        denominator = np.sum((observed - target.iloc[train].mean()) ** 2)
        score = (r2_score(observed, prediction) if r2_mode == 'standard' else
                 1 - np.sum((observed - prediction) ** 2) / denominator if denominator else np.nan)
        r2_values.append(score)
        rmse_values.append(np.sqrt(mean_squared_error(observed, prediction)))
        parameters.append(model.best_params_ if predictor != 'ols' else {})
        if progress:
            progress('fold_completed', predictor=model_name, fold=fold, n_splits=n_splits,
                     fold_seconds=time.monotonic() - started,
                     fold_r2=list(r2_values), fold_rmse=list(rmse_values),
                     selected_params=list(parameters), test_indices=test.tolist(),
                     observed=observed.tolist(), prediction=np.asarray(prediction).tolist())
    return {'predictor': model_name, 'feature_spec': model_name.split('_', 1)[1],
            'n_observations': len(target), 'n_design_columns': features.shape[1],
            'cv_r2_mean': np.mean(r2_values), 'cv_r2_std': np.std(r2_values),
            'cv_rmse_mean': np.mean(rmse_values), 'cv_rmse_std': np.std(rmse_values),
            'fold_r2': json.dumps(r2_values), 'fold_rmse': json.dumps(rmse_values),
            'selected_params': json.dumps(parameters, sort_keys=True),
            'n_splits': n_splits, 'inner_splits': inner_splits,
            'random_state': random_state, 'r2_mode': r2_mode}


def add_data_arguments(parser):
    parser.add_argument('--data-dir', help='Parsed-data directory')
    parser.add_argument('--yin-parser', choices=YIN_PARSERS, default='original')
    parser.add_argument('--coverage', choices=['all', 'complete'], default='all')
    parser.add_argument('--input', help='Optional legacy-compatible aggregate CSV override')
    parser.add_argument('--output-dir', help='Separate output directory for a metric comparison')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_data_arguments(parser)
    parser.add_argument('--exp_framework', '--exp-framework', choices=list(METRICS), required=True)
    parser.add_argument('--metric', help='Framework native combination-level metric')
    parser.add_argument('--cv-models', nargs='+', choices=CV_MODELS, default=['elasticnet_interactions', 'catboost_main'])
    parser.add_argument('--n-splits', type=int, default=5)
    parser.add_argument('--inner-splits', type=int, default=3)
    parser.add_argument('--random-state', type=int, default=0)
    parser.add_argument('--r2-mode', choices=['modified', 'standard'], default='modified')
    parser.add_argument('--n-jobs', type=int, default=1)
    parser.add_argument('--output', help='Optional combined summary CSV override; default: separate algorithm folders')
    parser.add_argument('--progress-file', help='New JSONL file for timed fold checkpoints; enables fit logging')
    args = parser.parse_args(argv)
    if any(m.startswith('catboost') for m in args.cv_models):
        try:
            import catboost  # noqa: F401
        except ImportError:
            parser.error('CatBoost is missing; install catboost or choose non-CatBoost --cv-models')
    args.metric = args.metric or METRICS[args.exp_framework]
    output = repo_path(args.output) if args.output else output_dir(args)
    if args.input and output.resolve() == repo_path(args.input).resolve():
        parser.error('--output must not overwrite --input')
    progress = None
    if args.progress_file:
        progress_path = repo_path(args.progress_file)
        if progress_path.resolve() == output.resolve() or (
                args.input and progress_path.resolve() == repo_path(args.input).resolve()):
            parser.error('--progress-file must differ from input and output')
        progress_path.parent.mkdir(parents=True, exist_ok=True)
        with progress_path.open('x', encoding='utf-8'):
            pass
        started = time.monotonic()

        def progress(event, **fields):
            record = dict(event=event, timestamp=datetime.now(timezone.utc).isoformat(),
                          elapsed_seconds=time.monotonic() - started, **fields)
            with progress_path.open('a', encoding='utf-8') as stream:
                stream.write(json.dumps(record) + '\n')
            print(json.dumps(record), flush=True)

        progress('run_started', models=list(dict.fromkeys(args.cv_models)),
                 input_csv=str(repo_path(args.input)) if args.input else str(args.data_dir or 'parsed-data'),
                 output_csv=str(output), n_splits=args.n_splits, inner_splits=args.inner_splits,
                 random_state=args.random_state, r2_mode=args.r2_mode)
    factors, target = prepare_data(load_frame(args), args.exp_framework, args.metric, args.coverage)
    rows = []
    for name in dict.fromkeys(args.cv_models):
        row = evaluate(build_features(factors, args.exp_framework, name), target, name,
                       args.n_splits, args.inner_splits, args.random_state, args.r2_mode, args.n_jobs,
                       progress=progress)
        row.update(framework=args.exp_framework, metric=args.metric,
                   input_csv=str(repo_path(args.input)) if args.input else str(args.data_dir or 'parsed-data'))
        rows.append(row)
        if progress:
            progress('predictor_completed', result=row)
    if args.output:
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(output, index=False)
    else:
        write_predictor_results(pd.DataFrame(rows), output)
    if progress:
        progress('run_completed', output_csv=str(output))
    print(f'Second-stage predictor comparison saved: {output}')


if __name__ == '__main__':
    main()
