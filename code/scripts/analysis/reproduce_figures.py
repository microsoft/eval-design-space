"""Rebuild all retained figures and analysis results from the compact prepared inputs."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

from project_paths import ROOT


SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
NOISE = ROOT / "data" / "parsed-responses" / "noise-final"
OUTPUT = ROOT / "figures"
NAME_POOL_USAGE = OUTPUT / "relative" / "yin_armstrong_name_swap" / "name_pool_usage.csv"


def commands(source, noise, output, usage, force=False):
    renderer = ["--source", source, "--noise-inputs", noise, "--output", output]
    if force:
        renderer.append("--force")
    analysis = ROOT / "scripts" / "analysis"
    stages = [
        (ROOT / "scripts" / "figures" / "render_full_final.py", renderer),
        (analysis / "explain_predictors.py", ["--source", source, "--results", output]),
        (analysis / "plot_predictor_shap_choices.py", ["--results", output]),
        (analysis / "plot_predictor_predictions.py", ["--results", output]),
        (analysis / "permutation_predictors.py", ["--source", source, "--results", output]),
        (analysis / "export_yin_name_pools.py", [
            "--usage-csv", usage, "--output", output / "relative" / "yin_armstrong_name_swap"]),
    ]
    return [[sys.executable, "-B", str(script), *map(str, arguments)]
            for script, arguments in stages]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--noise-inputs", type=Path, default=NOISE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--name-pool-usage", type=Path, default=NAME_POOL_USAGE,
                        help="Saved compact name-usage table; no raw response ledger is needed.")
    parser.add_argument("--force", action="store_true",
                        help="Recompute cached continuous analyses, including slow nested CV.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print all commands without creating or changing files.")
    args = parser.parse_args(argv)
    source, noise, output, usage = (
        path.resolve() for path in (args.source, args.noise_inputs, args.output, args.name_pool_usage))
    if not args.dry_run and not usage.is_file():
        parser.error(f"Missing compact name-usage table: {usage}; supply --name-pool-usage.")
    environment = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        environment.setdefault(name, "1")
    environment.setdefault("MPLBACKEND", "Agg")
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    for command in commands(source, noise, output, usage, args.force):
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=environment, check=True)
    if not args.dry_run:
        print(f"All figures and results rebuilt under {output}", flush=True)


if __name__ == "__main__":
    main()
