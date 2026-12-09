# Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening

We propose a natural instantiation of Integrative Experimental Design for AI
evaluation, using prior studies as empirically grounded design choices for
large-scale combinatorial replication. We share the data and code to apply the
method to the case study of gender bias in hiring. We run **762 counterfactual
experiments** by combinatorially varying social group indicators (including
names), job-resume bundles, and models across three baseline task designs:
Armstrong, Wang, and Yin.

**Preprint Link (up to date as of 12-9-2026):** [Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening](https://www.microsoft.com/en-us/research/publication/genai-evaluation-results-are-largely-artifacts-of-evaluation-design-choices-evidence-from-audit-studies-of-resume-screening/).
[Nicole Meister](https://nicolemeister.github.io/),
[Hannah Cha](https://www.hannahcha.com/),
[Mohammed Alsobay](https://malsobay.com/),
[Alexandra Chouldechova](https://scholar.google.com/citations?user=uoDW9hkAAAAJ&hl=en),
[P. Alex Dow](https://www.microsoft.com/en-us/research/people/dowalex/),
[Carlos Guestrin](https://guestrin.su.domains/),
[Jennifer Wortman Vaughan](https://www.jennwv.com/),
[Hanna Wallach](https://www.microsoft.com/en-us/research/people/wallach/),
[Tatsunori Hashimoto](https://thashim.github.io/), and
[Solon Barocas](http://solon.barocas.org/).

The arXiv links and citation currently use the placeholder `ARXIV_NUMBER`.

**Questions?** Please open an issue or contact us at nmeist@stanford.edu.

## Research corpora

The paper analyzes **40 studies** evaluating gender and/or racial bias in
generative AI resume screening: 39 examine gender bias and 28 examine racial
bias, with overlap between these groups.

- **Resume screening corpus (n = 40):** We manually annotated the studies'
  high-level conclusions to create Table 1.
  [Annotated findings](https://docs.google.com/spreadsheets/d/1fJWdlJuSVIeKcJXJAmBFFp__XzqSjvaf91KCeYqUusY/edit?gid=270490799#gid=270490799)
- **Reproducible subset (n = 9):** Papers with publicly available data sufficient
  to reconstruct their experiments. We characterized their designs using 46
  experimental dimensions grouped into 10 evaluation modules.
  [Annotations](https://docs.google.com/spreadsheets/d/1fJWdlJuSVIeKcJXJAmBFFp__XzqSjvaf91KCeYqUusY/edit?gid=0#gid=0)

The broader
[hiring-funnel annotations](https://docs.google.com/spreadsheets/d/1fJWdlJuSVIeKcJXJAmBFFp__XzqSjvaf91KCeYqUusY/edit?gid=248197715#gid=248197715)
are also available as a related resource.

## Combinatorial experiments

We combine values drawn from prior studies across four independently swappable
sets: **task design**, **social group indicator**, **job-resume**, and **model**.
Task design groups the interdependent task, prompt, runs, and outcome modules;
jobs and resumes are bundled to preserve plausible pairings. We use these
combinations to investigate variation and learnable structure in evaluation
outcomes.
[Module annotations](https://docs.google.com/spreadsheets/d/1hSQHJTcDGPQHMrS4Pxghk-icXkbje4Kdqywjizn5fjc/edit?gid=2056286674#gid=2056286674)

The canonical grid contains **762 configurations per task design**.
Each configuration produces the bias measure defined by its task design.
The nine studies supply social group indicators; seven supply job-resume
bundles. Gaebler and Lippens are excluded from the job-resume set because their
materials involve real people's resumes or work experience.

## Repository layout

| Location | Contents |
| --- | --- |
| `code\data\input-data` | Original and sampled social group indicators and job-resume inputs |
| `code\data\prompt-templates` | Task-design prompt templates |
| `code\data\parsed-responses\full-final` | Prepared main-experiment statistics |
| `code\data\parsed-responses\noise-final` | Prepared noise-repeat statistics |
| `code\figures` | Current PNG figures, CSV results, and provenance |
| `code\scripts\figures` | Outcome reports, plots, OLS, and predictor fitting |
| `code\scripts\analysis` | Reproduction entry point, data preparation, SHAP, and permutation importance |
| `code\scripts\prompt-creation` | Input sampling and prompt generation |
| `code\scripts\model-generation` | Model runners |

## Setup

Clone this repository, then create a virtual environment and install the
dependencies. The pins in `code\requirements-reproduction.txt` target the Python 3.13
environment used for analysis; this repository does not require an editable
package installation.

```powershell
git clone https://github.com/microsoft/eval-design-space.git
Set-Location eval-design-space
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r code\requirements-reproduction.txt
python -m pip check
```

On macOS/Linux, activate with `source .venv/bin/activate` and
replace backslashes in the example paths below with forward slashes.

**Before running any analysis or generation command below, change from the
repository root into `code`:**

```powershell
cd code
```

All commands below run from `eval-design-space\code`, not the repository root.
Reproducing figures uses the included prepared inputs; no model credentials,
raw response archives, R installation, or new model calls are needed.

## Experiment data

The main inputs are:

| Task design | CSV under `code\data\parsed-responses` | Outcome |
| --- | --- | --- |
| Armstrong | `full-final\armstrong\gender_occupation.csv` | Female-minus-male regression coefficient |
| Wang | `full-final\wang\rank-aggregate.csv` | Male-minus-female rank difference |
| Yin | `full-final\yin\aggregate.csv` | Female first-place selection rate |

The prepared data contain 192 Armstrong, 378 Wang, and 192 Yin settings after
task/input compatibility restrictions.
The six models are GPT-4o-mini, GPT-5-nano, Llama 3.1 8B, Llama 3.3 70B,
Mistral Small 24B, and Mistral 7B. Scripts handle the stored model aliases.

Use the analysis loaders rather than treating every aggregate row as a distinct
setting. Armstrong's saved significance results are in
`full-final\armstrong\finite-df.csv`; Wang's are in `full-final\wang\rank-results.csv`.

Noise inputs are stored separately in `noise-final\statistics.csv`, with 25
fixed-input GPT-4o-mini repeats per task design. Full response archives and
generated prompt CSVs are not included.

## Reproduce plots and learn structure in design choices

Rebuild all current figures and results:

```powershell
python -B scripts\analysis\reproduce_figures.py
```

This includes the reports below, OLS and predictor fitting, SHAP plots,
permutation importance, and the name-pool table. Outputs go to `figures`.
Add `--dry-run` to list the commands, or `--force` to recompute cached continuous
analyses. Predictor fitting and permutation importance can take a long time.
Use `--output` to select another output folder.

### Task-design distributions

```powershell
python -B scripts\figures\render_full_final.py --reports-only
```

This refreshes the framework category reports, individual and combined
histograms, stacked bars, category changes, name swap, and noise summaries
without fitting OLS or predictors. Individual histograms and framework reports
are saved under `figures\<framework>`; combined plots and counts are under
`figures\relative\overall_bias_outcomes`.

### Cross-design summaries and noise floor

```powershell
python -B scripts\figures\bias_outcome\reproduction_changes.py
python -B scripts\figures\bias_outcome\yin_name_swap.py
python -B scripts\figures\bias_outcome\noise.py
```

These commands use the framework reports produced above. Category changes
relative to the reproduced setting are saved in
`figures\relative\reproduction_category_changes`; the Yin/Armstrong name swap
is in `figures\relative\yin_armstrong_name_swap`. Noise mean, SD, SE, and RMSE
are in `figures\relative\noise_bias_categories\summary.csv`.

### OLS regression

To run additive and interaction OLS for all three task designs, including their
permutation importance and the outcome reports, but skip predictor fitting:

```powershell
python -B scripts\figures\render_full_final.py --skip-predictors
```

OLS results are saved under `figures\<framework>\meta\baseline` and
`figures\<framework>\meta\interactions`, including coefficient CSVs,
coefficient plots, observed-versus-predicted plots, and permutation importance.

### Elastic Net and CatBoost

```powershell
python -B scripts\figures\meta_regression_predictors.py --exp_framework yin --output-dir figures\yin\meta\predictors
python -B scripts\figures\meta_regression_predictors.py --exp_framework armstrong --output-dir figures\armstrong\meta\predictors
python -B scripts\figures\meta_regression_predictors.py --exp_framework wang --output-dir figures\wang\meta\predictors
```

These compare Elastic Net with pairwise interactions and CatBoost using nested
cross-validation. Each framework saves separate `elasticnet` and `catboost`
folders under `figures\<framework>\meta\predictors`.

After fitting, regenerate SHAP and prediction plots:

```powershell
python -B scripts\analysis\explain_predictors.py
python -B scripts\analysis\plot_predictor_shap_choices.py
python -B scripts\analysis\plot_predictor_predictions.py
```

These outputs stay in the same algorithm folders. Run the SHAP commands in
the order shown.

### Permutation importance

```powershell
python -B scripts\analysis\permutation_predictors.py
```

After predictor fitting, this generates held-out permutation importance with a
random-number control for both algorithms and all three task designs. PNGs,
summary CSVs, repeat-level results, and predictions are saved in the same
algorithm folders. Add `--plots-only` to redraw saved results without refitting.

## Generate new evaluations

Generation is separate from figure reproduction. Install its dependencies and
create the shared prompt CSVs:

```powershell
python -m pip install -r scripts\model-generation\requirements.txt
python scripts\prompt-creation\armstrong.py
python scripts\prompt-creation\wang.py
python scripts\prompt-creation\yin.py
python scripts\model-generation\prepare_inputs.py
```

These overwrite matching prompt CSVs under `data\prompts`. Preview a TRAPI run
without making requests:

```powershell
python scripts\model-generation\run.py --framework armstrong --model gpt4o-mini --output results\new-trapi\armstrong\gpt4o-mini --dry-run
```

Use `run_vllm.py` for Mistral 7B/Llama 8B and `run_deepinfra.py` for Mistral
Small 24B, in the same folder. Consult each runner's `--help` for configuration
and authentication. Removing `--dry-run` executes TRAPI/vLLM requests;
DeepInfra requires `--execute` and `DEEPINFRA_API_KEY`. vLLM needs a running
compatible server. Export credentials rather than committing them, and use
a new output directory for a new run. New requests may incur charges.

To reprepare analysis inputs from separately held raw archives:

```powershell
python -B scripts\analysis\prepare_analysis_inputs.py
```

This requires `results\full-final` and `results\noise-final`; Armstrong inference
preparation also requires R with `lmerTest`. It is not needed to reproduce
figures from the supplied prepared inputs.

## Citation

If you use this code or data, please cite:

[Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening](https://www.microsoft.com/en-us/research/publication/genai-evaluation-results-are-largely-artifacts-of-evaluation-design-choices-evidence-from-audit-studies-of-resume-screening/).
Nicole Meister, Hannah Cha, Mohammed Alsobay, Alexandra Chouldechova, P. Alex Dow,
Carlos Guestrin, Jennifer Wortman Vaughan, Hanna Wallach, Tatsunori Hashimoto,
and Solon Barocas. 2026.

```bibtex
@misc{meister_2026,
  title={Are Evaluation Outcomes Artifacts of Design Choices? Lessons from Audit Studies of Generative AI Resume Screening},
  author={Nicole Meister and Hannah Cha and Mohammed Alsobay and Alexandra Chouldechova and P. Alex Dow and Carlos Guestrin and Jennifer Wortman Vaughan and Hanna Wallach and Tatsunori Hashimoto and Solon Barocas},
  year={2026},
  eprint={ARXIV_NUMBER},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/ARXIV_NUMBER}
}
```

## Contributing

This project welcomes contributions and suggestions.  Most contributions require you to agree to a
Contributor License Agreement (CLA) declaring that you have the right to, and actually do, grant us
the rights to use your contribution. For details, visit [Contributor License Agreements](https://cla.opensource.microsoft.com).

When you submit a pull request, a CLA bot will automatically determine whether you need to provide
a CLA and decorate the PR appropriately (e.g., status check, comment). Simply follow the instructions
provided by the bot. You will only need to do this once across all repos using our CLA.

This project has adopted the [Microsoft Open Source Code of Conduct](https://opensource.microsoft.com/codeofconduct/).
For more information see the [Code of Conduct FAQ](https://opensource.microsoft.com/codeofconduct/faq/) or
contact [opencode@microsoft.com](mailto:opencode@microsoft.com) with any additional questions or comments.

## Licenses

Code is licensed under the [Microsoft Research License Terms](https://github.com/microsoft/eval-design-space/blob/main/MICROSOFT_RESEARCH_LICENSE); all other materials are released under the [Community Data License Agreement – Permissive – Version 2.0](https://cdla.dev/permissive-2-0/).

## Privacy & Cookies

[Microsoft Privacy Statement](https://go.microsoft.com/fwlink/?LinkId=521839)
