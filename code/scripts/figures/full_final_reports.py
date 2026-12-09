"""Dependency-ordered reports and plots used by the full-final renderer."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys

from figure_data import ROOT
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from project_paths import path_reference


def report_steps(source, output, noise_inputs):
    source, output, noise_inputs = map(Path, (source, output, noise_inputs))
    relative = output / "relative"
    outcomes = relative / "overall_bias_outcomes"
    noise = relative / "noise_bias_categories"
    steps = []

    def add(name, script, arguments, directory, required):
        steps.append(dict(name=name, script=ROOT / "scripts" / script,
                          arguments=list(map(str, arguments)),
                          required=[directory / filename for filename in required]))

    for framework in ("armstrong", "wang", "yin"):
        destination = output / framework
        add(f"{framework}-categories", Path("figures") / "bias_outcome" / f"{framework}.py",
            ["--source", source, "--output", destination], destination,
            ["combinations.csv", "references.csv", "summary.csv", "methods.json"])
    name_swap = relative / "yin_armstrong_name_swap"
    add("yin-armstrong-name-swap", Path("figures") / "bias_outcome" / "yin_name_swap.py",
        ["--source", source, "--reports", output, "--output", name_swap], name_swap,
        ["yin_armstrong_name_swap.png", "selection_rates.csv", "methods.json"])
    reproduction = relative / "reproduction_category_changes"
    add("reproduction-category-changes", Path("figures") / "bias_outcome" / "reproduction_changes.py",
        ["--source", source, "--reports", output, "--output", reproduction], reproduction,
        ["comparisons.csv", "summary.csv", "methods.json"])
    add("noise-categories", Path("figures") / "bias_outcome" / "noise.py",
        ["--source", source, "--noise-inputs", noise_inputs, "--reports", output,
         "--output", noise], noise, ["repeats.csv", "summary.csv", "methods.json"])
    add("outcome-histograms", Path("figures") / "bias_outcome" / "histograms.py",
        ["--source", source, "--reports", output, "--output", outcomes, "--noise-repeats", noise / "repeats.csv",
         "--individual-output-root", output], output,
        [Path(framework) / f"overall_bias_outcomes_{framework}_with_noise_floor.png"
         for framework in ("armstrong", "wang", "yin")]
        + [Path("relative") / "overall_bias_outcomes" / name for name in (
            "overall_bias_outcomes_combined.png", "histogram_bins.csv", "noise_bands.csv",
            "reproduced_references.csv", "methods.json")])
    add("stacked-outcomes", Path("figures") / "bias_outcome" / "stacked.py",
        ["--source", source, "--reports", output, "--output", outcomes], outcomes,
        ["bias_outcomes_stacked_bar.png", "bias_outcomes_stacked_bar.csv",
         "bias_outcomes_stacked_bar.methods.json"])
    return steps


def code_hashes():
    files = [Path(__file__), *sorted((ROOT / "scripts" / "figures" / "bias_outcome").glob("*.py")),
             ROOT / "scripts" / "analysis" / "prepare_wang_ranks.py",
             ROOT / "scripts" / "analysis" / "wang_rank_statistics.py",
             ROOT / "scripts" / "analysis" / "prepare_noise_statistics.py",
             ROOT / "scripts" / "analysis" / "prepare_armstrong_inference.py",
             ROOT / "scripts" / "analysis" / "prepare_armstrong_inference.R",
             ROOT / "scripts" / "analysis" / "prepare_analysis_inputs.py"]
    return {path.relative_to(ROOT).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def run_reports(source, output, noise_inputs):
    output = Path(output)
    logs = output / "steps" / "reports"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = output / "reports-status.json"
    status = dict(status="running", completed=[], source=path_reference(source), noise_inputs=path_reference(noise_inputs),
                  code_sha256=code_hashes())

    def save():
        status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

    save()
    try:
        for step in report_steps(source, output, noise_inputs):
            status["current"] = step["name"]
            save()
            log = logs / (step["name"] + ".log")
            print(f"Running {step['name']}; log: {log}", flush=True)
            with log.open("w", encoding="utf-8") as stream:
                subprocess.run([sys.executable, "-B", str(step["script"]), *step["arguments"]],
                               cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
            missing = [str(path) for path in step["required"] if not path.is_file() or path.stat().st_size == 0]
            if missing:
                raise ValueError(f"{step['name']} did not produce: {missing}")
            status["completed"].append(dict(
                name=step["name"], command=[path_reference(step["script"]), *[
                    path_reference(value) if Path(value).is_absolute() else value for value in step["arguments"]]],
                files={path_reference(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in step["required"]},
            ))
        if status["code_sha256"] != code_hashes():
            raise ValueError("Report code changed during execution.")
        status["status"] = "completed"
        status.pop("current")
        save()
    except Exception as error:
        status.update(status="failed", error=str(error))
        save()
        raise RuntimeError(f"Report {status.get('current')} failed; see {logs}") from error
    return status
