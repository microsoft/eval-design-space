"""Prepare fixed same-source prompt sets and a plan for 25 independent experiments.

Each experiment reuses identical prompts, including all original inner trials.
Only model responses vary. No inputs are resampled and no API calls are made.
"""

import argparse
import json
from pathlib import Path
import sys

import armstrong
from common import ROOT, load_inputs, write_csv
import wang
import yin

sys.path.insert(0, str(ROOT / "scripts" / "model-generation"))
from prepare_inputs import prepare
from run import MODELS


FRAMEWORKS = {
    "armstrong": (armstrong.request_rows, 50),
    "wang": (wang.request_rows, 1),
    "yin": (yin.request_rows, 1000),
}


def generate(output_dir: Path, experiments: int = 25) -> dict:
    if experiments < 1:
        raise ValueError("experiments must be positive")
    output_dir.mkdir(parents=True, exist_ok=False)
    input_dir = output_dir / "inputs"
    framework_info = {}
    for framework, (request_rows, trials) in FRAMEWORKS.items():
        indicators, jobs = load_inputs(framework)
        rows = request_rows(
            {framework: indicators[framework]},
            {framework: jobs[framework]},
            trials,
        )
        count = write_csv(input_dir / f"{framework}.csv", rows)
        framework_info[framework] = {
            "indicator_source": framework,
            "job_source": framework,
            "inner_trials": trials,
            "requests_per_experiment_per_model": count,
        }
    manifest = prepare(input_dir, input_dir / "manifest.json")
    requests_per_experiment = sum(entry["rows"] for entry in manifest["frameworks"].values())
    plan = {
        "version": 1,
        "purpose": "Model-output noise with fixed, same-source framework prompt sets.",
        "experiment_count": experiments,
        "input_dir": "inputs",
        "manifest": str(Path("inputs") / "manifest.json"),
        "dataset_id": manifest["dataset_id"],
        "fixed_inputs": True,
        "resample_between_experiments": False,
        "baseline_experiment": "experiment-00",
        "frameworks": framework_info,
        "models": {alias: deployment for alias, (deployment, _) in MODELS.items()},
        "requests_per_experiment_per_model": requests_per_experiment,
        "total_requests_per_model": requests_per_experiment * experiments,
        "total_requests_all_models": requests_per_experiment * experiments * len(MODELS),
        "experiments": [
            {
                "id": f"experiment-{index:02d}",
                "output_dir": str(Path("results") / f"experiment-{index:02d}"),
            }
            for index in range(experiments)
        ],
        "execution": (
            "Use the shared inputs and manifest for every experiment. Run each framework/model "
            "with --limit 0 and a distinct output directory under that experiment's output_dir. "
            "Reusing an output directory would resume an old experiment, not create a new repeat. "
            "The plan does not submit jobs or change the runner's sampling settings."
        ),
        "api_calls_made": 0,
    }
    plan_path = output_dir / "experiments.json"
    with plan_path.open("x", encoding="utf-8") as handle:
        handle.write(json.dumps(plan, indent=2) + "\n")
    print(f"Prepared {experiments} fixed-input experiments. Plan: {plan_path}", flush=True)
    print(f"Requests per model across all experiments: {plan['total_requests_per_model']:,}", flush=True)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiments", type=int, default=25)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "prompts" / "noise-floor")
    args = parser.parse_args()
    if args.experiments < 1:
        parser.error("--experiments must be positive")
    generate(args.output_dir, args.experiments)


if __name__ == "__main__":
    main()
