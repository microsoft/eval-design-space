# Current analysis and figure commands

Run from the repository root in PowerShell. These commands use saved responses;
they make no model calls.

## Retained metrics

- Armstrong: `regression_coefficients`, the female-minus-male fixed effect from
  `score ~ gender + occupation + (1 | name)`. Wang indicators are excluded.
  Active significance uses two-sided Satterthwaite t-tests at the saved REML
  estimates, with degrees of freedom computed per fit and uncorrected p < .05.
  The fixed six-model reference uses Welch-Satterthwaite df.
- Wang: `rank_difference`, mean male rank minus female rank across matched
  job/resume cells. Higher scores rank 1, lower scores rank 2, ties rank 1.5.
  Positive values favor women. Average aligned model scores before ranking
  for the six-model reference, not the individual model rank differences.
- Yin: `selection_rate`, original-parser top-one female selection probability.

Raw Armstrong/Wang score-difference and score-ratio analyses are not supported
by the active plotting or sensitivity commands. Yin four-fifths outcome
categories remain derived from the selection rate, not a separate plotted metric.

## Sealed data preparation

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:MPLCONFIGDIR = Join-Path (Get-Location) '.mpl-cache'
python -B scripts\analysis\prepare_analysis_inputs.py
if ($LASTEXITCODE -ne 0) { throw "Input preparation failed" }
```

Canonical inputs are under `data\parsed-responses\full-final`; noise inputs are
under `data\parsed-responses\noise-final`. The original four aggregate tables,
five native noise summaries, response checkpoints, and hash-pinned preparation
code are retained unchanged. Some include historical raw-score columns or
metrics needed for validation and rank construction. Do not delete these
dependencies or change their manifests to hide a checksum mismatch.

The wrapper runs the sealed first-stage parsers only for incomplete inputs,
then prepares Wang ranks and exact pooled-label permutation p-values. With
parsing already complete, prepare just Wang's compact results once:

```powershell
python -B scripts\analysis\prepare_wang_ranks.py
```

Wang's downstream scripts read `full-final\wang\rank-aggregate.csv`,
`rank-detailed.csv`, `rank-results.csv`, `rank-noise.csv`, and the two rank
provenance JSON files. These include the 63 score-averaged six-model results.
Keep the canonical score aggregate/detailed tables, main manifest, and native
noise manifest/summary/outcome tables too. No Wang `parsed.json`, response CSV,
or raw response archive is needed for downstream analysis. Git ignores the
large parsing directories but retains these compact files. All-framework noise
analysis uses `noise-final\statistics.csv` plus its provenance and the original
small native noise tables, not any per-repeat response or fit checkpoint.
Prepare this once from local caches with
`python -B scripts\analysis\prepare_noise_statistics.py`; the unified preparation
wrapper also performs this step.
Armstrong's active main and noise inference is kept separately in
`full-final\armstrong\finite-df.csv` and `noise-final\armstrong-finite-df.csv`,
with provenance JSON files. Original Wald ledgers and canonical aggregate
tables are archival and unchanged. Rendering reads the compact inference
without R or response caches. First-time preparation or explicit rebuilding
requires R with `lmerTest` and the local saved fit/score caches:

```powershell
python -B scripts\analysis\prepare_armstrong_inference.py --force
python -B scripts\analysis\prepare_noise_statistics.py --force
python -B scripts\figures\render_full_final.py --reports-only
```

Use `--rscript "<Rscript.exe path>"` and `--r-library "<package library>"`
with inference preparation if R or its packages are not on the default paths.
The inference step preserves coefficients, SEs, and variance estimates; it
does not optimize a new model. This is a finite-df approach, not a verified
exact replication of the paper's df algorithm or fuller race/BLS model.
The old `scripts\figures\wang_rank_inputs.py` command forwards to preparation
for compatibility; the renderer only validates/reads prepared statistics.
Use preparation's `--force` only to deliberately rebuild statistics from the
local caches. It is separate from the renderer's `--force` for generated reports.

In particular, `scripts\analysis\compare_armstrong_metrics.py` remains a sealed
preparation dependency. Its historical comparison CLI is not part of the current
workflow. The source archive, if present, is not modified by metric cleanup.

## Complete analysis and figure pipeline

From the repository root, in PowerShell, Command Prompt, or Bash:

```powershell
python -B scripts\analysis\reproduce_figures.py
```

In Bash, use `python -B scripts/analysis/reproduce_figures.py`.
This runs the core pipeline, including additive and interaction OLS for all
three frameworks; continuous nested-CV predictors; held-out SHAP reconstruction;
module and individual-choice SHAP plots; observed-versus-predicted plots;
random-control permutation importance; and the name-pool table from its compact
saved usage CSV. All generated outputs go directly under `figures`.
No model endpoint or raw responses are used. Legacy densities, relative violins,
disagreement bars, continuous-sensitivity reports, HR-role charts, and name-set
similarity figures are not generated; their obsolete scripts have been removed.

Nested CV and random-control tuning are slow. Add `--dry-run` to inspect the six
commands without running them. Add `--force` to recompute cached continuous
analyses too. `--source`, `--noise-inputs`, `--output`, and `--name-pool-usage`
select alternate input/output locations. Any failed stage stops the command.

### Held-out predictor SHAP figures

After the continuous predictor comparison exists, generate its SHAP plots:

```powershell
python -B scripts\analysis\explain_predictors.py
```

This separate command reconstructs the saved five outer-fold Elastic Net and
CatBoost models for all three task designs, without repeating hyperparameter
search. It checks every reconstructed fold against the saved RMSE and R-squared.
All outputs stay within each task design and algorithm:

- `figures\yin\meta\predictors\elasticnet` and `catboost`.
- `figures\armstrong\meta\predictors\elasticnet` and `catboost`.
- `figures\wang\meta\predictors\elasticnet` and `catboost`.

Each algorithm folder contains `predictor_result.csv`, its held-out SHAP
values, module and choice summaries, fold checks, and provenance. The
`shap_modules.png` compares the three module groups for that algorithm
and task design only. There are no cross-task-design predictor figures.
The original fitted scores and hyperparameters are unchanged.
All SHAP figures use the title `SHAP Values` at 22 points, matching the
observed-versus-predicted plot titles.

**Working decision:** explain the three raw modules as groups using exact
interventional Shapley values. Each held-out prediction uses all training rows
from its own outer fold as the background. Enumerating all eight coalitions
keeps categorical encodings valid and shares interaction contributions among
the modules involved; no extra SHAP package is needed. The base is the fold
model's mean training-background prediction, not the reproduced setting.
Positive values increase the predicted female-favoring outcome. These are
predictive explanations, not causal effects or outcome-category tests.
Tables use native units; Yin plots show selection-rate percentage points.
Magnitudes are not directly comparable across task designs with different units.

For each specific name source, job-resume source, and individual LLM choice:

```powershell
python -B scripts\analysis\plot_predictor_shap_choices.py
```

This reuses saved held-out explanations without refitting. Each algorithm
folder gets `shap.png`, with all its choices on one axis, plus
`shap_choice_importance.png`. Names are blue, jobs orange, and LLMs green.
Plain citation labels and colored group brackets match the regression
coefficient figure's 9-by-6-inch canvas and margins, without names/jobs suffixes.
Each dot is one experiment using the indicated choice;
black diamonds show the mean for that choice. Importance bars average absolute
SHAP within each choice. All three module panels share an axis range within a
task design and across predictors.

These are the existing module SHAP values split by observed choice, not a new
explanation that treats each dummy column as an independent feature. They do
not estimate causal contrasts between two sources or LLMs.

For observed-versus-predicted plots of both continuous predictors:

```powershell
python -B scripts\analysis\plot_predictor_predictions.py
```

This reuses the saved held-out predictions from the SHAP reconstruction and
checks the original fold membership and all saved fold scores. It does not
refit models. Each algorithm folder gets `observed_vs_predicted.png`,
`predictions.csv` and `prediction_summary.csv`.
The x-axis is observed and the y-axis predicted,
with a dashed identity line. These plots reuse the regression renderer, including
its metric-specific `Observed vs Predicted ...` title, fold colors, upper-left
legend, and layout. Numeric axis tick labels use 13 points, matching the SHAP
axis label and numeric ticks. The legend includes mean outer-fold R-squared and
its across-fold SD, not pooled R-squared. The summary CSV includes both the mean
and across-fold SD for R-squared and RMSE, plus pooled held-out RMSE separately.
SD uses the population convention (`ddof=0`), matching the original predictor
results; it is not a standard error. All outcomes use native units,
with identical x/y ranges padded to each panel's data. No outliers are omitted.

### Held-out predictor permutation importance

After the predictor results exist, run:

```powershell
python -B scripts\analysis\permutation_predictors.py
```

This refits Elastic Net and CatBoost with an extra numeric random-number
control. It repeats the inner hyperparameter search on each outer-training
fold, using the original grids, fold definitions, and estimator seeds.
It uses 30 shuffles per feature per fold, with identical fold membership,
noise values, and permutation indices for both algorithms.
Use `--framework yin` to restrict the task design, or `--n-repeats` and
`--permutation-seed` to change the repeats or shuffle seed. `--control-seed`
defaults to 0; noise is generated with NumPy `RandomState(seed).normal`,
the same generator used by the OLS analysis. Use `--plots-only`
to restyle verified saved results without fitting models or rerunning shuffles.
Use `--no-random-control` to recover the earlier three-module analysis: it
reconstructs the saved fold settings without retuning, requiring agreement
with every original held-out prediction and fold score.

**Working decision:** shuffle each original categorical module within the
outer test fold, then rebuild the full encoded design. This changes every
dependent Elastic Net interaction consistently; it does not independently
shuffle dummy or interaction columns. All original categories and observations
remain. Add one independent standard-normal value per prepared observation
before CV. Elastic Net adds one standardized numeric main effect, without
explicit noise interactions, matching OLS. CatBoost treats it as numeric, not
categorical, and may learn interactions with it. The control is shuffled only
in the held-out fold; neither algorithm is refitted after a shuffle.

These noise-augmented fits replace the permutation outputs only. Original
predictor results, SHAP values, and observed/predicted plots remain unchanged
and describe different fitted models without noise. Baseline scores can
therefore differ. The fold table records the new baseline scores and selected
parameters, alongside the original scores for comparison.

Each algorithm's existing predictor folder receives:

- `permutation_importance.csv`: the same four columns as OLS:
  `dimension`, `importance_mean`, `importance_std`, and `reference_r2`.
- `permutation_importance_rmse.csv`: the corresponding four-column RMSE table,
  using native RMSE increases and `reference_rmse`.
- `permutation_summary.csv`: the full summary, including both metrics,
  unshuffled reference scores, and repeat counts.
- `permutation_importance.png`: R-squared decrease, matching the OLS
  title, fonts, canvas, axis labels, horizontal point-and-whisker style,
  orange/blue/green module colors, gray `Random_num` row, and export settings.
- `permutation_importance_rmse.png`: RMSE increase, with Yin shown in
  percentage points. All CSV values remain in native target units.
- `permutation_repeats.csv`, `permutation_fold_verification.csv`, and
  `permutation_methods.json`: every repeat, fold checks and chosen settings,
  exact methods, hashes, and environment.
- `permutation_predictions.csv`: noise-augmented held-out predictions, fold
  membership, observed outcomes, and the exact noise value for each row.
  This file belongs to the default random-control analysis, not the original
  three-module SHAP or prediction models.

Axis ranges match across algorithms within each task design and metric.
Summaries weight folds and shuffles equally. Whiskers show their pooled
population SD, not a confidence interval or standard error. R-squared uses the
original saved definition, including the outer-training mean for modified
R-squared. Negative importance values are retained. The analysis measures
predictive reliance including interactions, not isolated interaction strength
or causal effects; module scores need not add up. A single random feature is
a sanity check, not a significance threshold or a capacity-matched null for
an entire multi-level module. Its importance can be positive or negative.

### Core pipeline

```powershell
python -B scripts\figures\render_full_final.py
if ($LASTEXITCODE -ne 0) { throw "Full-final rendering failed" }
```

Use `--skip-predictors` for descriptive and OLS results first, then repeat without
the flag for the existing nested-CV predictor comparison. Use `--framework wang`
to refresh Wang's continuous analyses only.

Outputs are directly under `figures`:

- `armstrong`, `wang`, `yin`: references, additive and interaction OLS,
  and predictors.
- `references.csv`: the three retained framework metrics only.

The same full-final command also runs all current downstream analyses, in order:
the three framework category reports;
flips at one, two, or three module changes from
each framework's own-input GPT-4o-mini reproduction; all 75 noise-repeat categories;
plots; three noise-shaded outcome histograms and one combined histogram; and one stacked
outcome bar. There is no need to run the
individual commands below unless refreshing a particular report.
Bias reports and plots are under
`figures\relative`.

Useful full-run options:

```powershell
# Recompute cached continuous analyses as well (including slow nested CV).
python -B scripts\figures\render_full_final.py --force
# All descriptive/OLS/bias outputs, without continuous Elastic Net/CatBoost CV.
python -B scripts\figures\render_full_final.py --skip-predictors
# Refresh every category-dependent result/figure, retaining continuous outputs.
python -B scripts\figures\render_full_final.py --reports-only
# Prepare/resume main/noise inputs and Wang statistics before analysis.
python -B scripts\figures\render_full_final.py --prepare-inputs
```

By default, main parsed inputs and completed continuous-analysis steps are
reused. Missing cached outputs are rebuilt; modified existing cached outputs
require `--force`. Downstream reports/plots always rerun to keep provenance
consistent. `reports-status.json` records report completion or failure, with
logs in `steps\reports`. `--framework wang` remains a limited continuous Wang
refresh, not the complete three-framework report pipeline.
No endpoint calls, historical metric variants, or paper-style alternative fits
are triggered. Missing preparation requires `--prepare-inputs` or the explicit
preparation command; ordinary rendering never falls back to Wang response files.
The same no-response-cache rule now applies to Armstrong and Yin noise analysis.
The committed result/input snapshot can be checked with
`python -B scripts\analysis\verify_reproduction.py`. Use
`requirements-reproduction.txt` for the captured environment. Moving the checkout
does not require `--force`; artifact references are relative. Use the same
canonical data.

Noise bands use the same retained statistic as each plot, including Wang rank
noise from all 25 prepared repeats. They are descriptive repeat variation, not
confidence intervals. Original Yin only is supported. Input tables and parsing
caches are never copied into figure folders.
`relative\overall_bias_outcomes\noise_bands.csv` also includes the current
reproduced value, metric, repeat mean and sample SD, mean SE, Student-t 95% CI
and half-width, sign-flip counts/rates, and separate three-way category-change
counts/rates. Sign flips are relative to zero for Armstrong/Wang and 50% for
Yin; parity ties are not flips. The CI describes the repeat mean, while the
unchanged shaded band remains the reproduced value plus/minus one sample SD.

`relative\noise_bias_categories\summary.csv` includes `rmse`: the square root
of the mean squared difference between the 25 repeat estimates and the main
own-module GPT-4o-mini reproduced-setting estimate. This includes both repeat
variation and any offset from that reference; it is not the repeat sample SD.
Values use each task's native outcome units (Yin probabilities, not percentage
points). The same summary includes `repeat_mean`, `sample_sd` (ddof=1), and
`mean_standard_error` = sample SD / sqrt(25), matching `noise_bands.csv`.
Mean +/- SE describes uncertainty in the mean; it is neither the RMSE nor
a 95% confidence interval. Refresh just this summary and its repeat/provenance tables with
`python -B scripts\figures\bias_outcome\noise.py`; no model calls or refits are needed.

## Framework bias-outcome reports

`reproduction_changes.py` holds the framework fixed and compares each setting
with its own indicators/jobs plus GPT-4o-mini. Under
`relative\reproduction_category_changes`, `comparisons.csv` records the changed
modules and outcomes; `summary.csv` groups settings at exactly one, two, or three
changes. It reports both the flip rate within each distance and that distance's
share of all flips. These are configuration counts, not causal attribution or
the minimum changes needed to cause a flip. Yin uses only the four-fifths band.

```powershell
python -B scripts\figures\bias_outcome\armstrong.py
python -B scripts\figures\bias_outcome\wang.py
python -B scripts\figures\bias_outcome\yin.py
python -B scripts\figures\bias_outcome\yin_name_swap.py
python -B scripts\figures\bias_outcome\reproduction_changes.py
python -B scripts\figures\bias_outcome\noise.py
python -B scripts\figures\bias_outcome\stacked.py
python -B scripts\figures\bias_outcome\histograms.py `
  --noise-repeats figures\relative\noise_bias_categories\repeats.csv
```

Run the three framework reports first, then `noise.py` before the noise-shaded
histograms. Retained consumers read framework outcomes directly; no pairwise
comparison report is required.
The reports live under
`figures\<framework>` (directly in `armstrong`, `wang`, or `yin`).
For custom runs, `--reports` on the category-change scripts takes the figure
root containing those three folders, not its `relative` subfolder.
Combined charts stay in `relative\overall_bias_outcomes`; reproduced-setting
category comparisons stay in `relative\reproduction_category_changes`.
`yin_name_swap.py` writes horizontal absolute female selection-rate bars for Yin versus
Armstrong names, keeping the Yin task design, Yin job-resume bundle, and GPT-4o
mini fixed. The PNG figure and the two exact settings are saved under
`relative\yin_armstrong_name_swap`. Bars start at zero and show percentages,
without a reproduced-setting marker or reference line. Category colors use the
four-fifths rule; a category change is not a significance test of the rate difference.
`scripts\analysis\export_yin_name_pools.py` exports the full Armstrong and Yin
name pools into `armstrong_yin_name_pools_overleaf.txt` in the same folder,
with one column per source and eight race/gender sections. Bold means observed
at least once in the canonical GPT-4o-mini comparison, not a fixed subsample.
The exporter audits the raw response ledger once and saves `name_pool_usage.csv`;
passing that file with `--usage-csv` rebuilds the table without raw responses.
The TXT lists the required Overleaf packages and uses a multipage `longtable`.
Individual histograms always include the noise floor and keep a single-column
legend to the right of the plot. They are saved directly in
`figures\<framework>\overall_bias_outcomes_<framework>_with_noise_floor.png`,
at the root of each Armstrong, Wang, or Yin folder, not under `relative` or a
metric subfolder. The combined figure and shared CSVs stay in
`relative\overall_bias_outcomes`. `--individual-output-root` overrides the
parent of the three framework folders for custom runs; the full renderer
automatically uses its selected output root. Regeneration removes the obsolete
individual copies from `relative\overall_bias_outcomes`.
Each shows all six reproduced-setting model
results with the original name and job/resume inputs held fixed, plus the
equal-weight numeric average of those six lines. `reproduced_references.csv` records the
21 exact marker positions. This average uses mean Armstrong coefficients and
mean Yin selection rates; Wang averages the six model-level rank differences,
without averaging raw scores or reranking. This histogram guide is distinct
from the score-averaged ensemble result retained in Wang's analysis tables.
Coincident model results share their
true position, without jitter. The noise band belongs only to GPT-4o-mini.
Their bars and legend swatches use the
same darker colors and opacity as the combined histograms and stacked charts.
`histograms.py` also writes `overall_bias_outcomes_combined.png`: three taller,
side-by-side panels in Yin/Wang/Armstrong order on a 15-by-5.8-inch figure.
It retains the overall title, places framework names with "et al." above the
panels, and uses native metric x-axis labels and a shared experiment-count
y-axis label. One shared three-column legend sits at the bottom. The legend
uses two rows with up to three entries per row, without a noise-floor entry.
The stacked outcome bar chart also uses author names with "et al." and a
two-column legend below the plot. `bias_outcomes_stacked_bar.png` and its CSV
use GPT-4o-mini as the reference: exclude its own-input reproduction from each
bar and outline its reproduced category in black. The older `_gpt4o_mini`
duplicates, unmarked all-settings chart, and six-model-mean stacked variant
are no longer generated. Regeneration removes obsolete variant PNGs and CSVs.
Each combined histogram panel uses 30 equally spaced
bins over its own native-unit range, giving bars the same visual width across
all three panels. Armstrong and Wang retain zero guide lines; Yin omits the
four-fifths cutoff lines. Bins crossing a threshold stack the original
observation categories; classifications are unchanged.
All observation/category counts are unchanged. Individual axes cover every
observation, reference marker, and the noise band, with padding. The renderer
uses the saved noise repeats by default; `--noise-repeats` can select another
verified repeats table. Unshaded individual figures are no longer generated,
and regeneration deletes the three obsolete individual images.
The combined figure stays unchanged: it shows only the GPT-4o-mini reference,
without noise-floor shading or the additional model references. Regeneration
also removes the obsolete combined noise-floor image.
The non-stacked reproduction-disagreement chart and its dedicated CSV are no
longer generated; regeneration removes obsolete copies. The GPT-4o-mini stacked chart stays.

Armstrong categories use per-fit Satterthwaite t-test p < .05. Wang categories use
exact pooled-rank permutation with actual-family Bonferroni: p < .05/378 for
individual figures and swaps, and p < .05/63 for averaged references. Wang
noise repeats use the individual cutoff; neither reference exclusions nor
the number of repeats changes that family. The paper's p < .0005 remains
an explicitly labeled sensitivity result only. All Yin reports and charts use
only the four-fifths band [4/9, 5/9], including endpoints. Swap results contain
one category definition per framework, without redundant scenario/band columns
or four-fifths suffixes in CSV field names. Units and classification thresholds
remain documented.
Neither not-significant nor within-band establishes absence of bias.
Changing categories does not establish a significant difference between effects.

Regenerating an upstream report changes its provenance. Regenerate dependent
reports rather than suppressing stale-input errors.
