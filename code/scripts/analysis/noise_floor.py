"""Analyze fixed-input noise repeats against the main mini own-module reproduction."""

import argparse
from collections.abc import Sequence
from contextlib import redirect_stdout
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "response-parsing"))
from analysis_common import analyze_results
import parse_armstrong
import parse_wang
from prepare_inputs import HashingReader

DEFAULT_RESULTS = ROOT / "results" / "adaptive-20261125-161911-noise-floor-ee4966" / "noise-floor"
VARIANTS = {
    "armstrong": ("armstrong", parse_armstrong.extract, parse_armstrong.summarize),
    "wang": ("wang", parse_wang.extract, parse_wang.summarize),
}


def comparison(value: float, baseline: float, threshold: float) -> str:
    if not all(math.isfinite(number) for number in (value, baseline, threshold)):
        raise ValueError("Nonfinite outcome or reference.")
    if (value - threshold) * (baseline - threshold) < 0:
        return "flip"
    if value == threshold:
        return "tie"
    if baseline == threshold:
        return "neutral_reference"
    return "same_direction"


def summarize_repeats(rows: Sequence[dict], baseline: float, threshold: float) -> dict:
    values = [float(row["value"]) for row in rows if row["value"] != ""]
    labels = [comparison(value, baseline, threshold) for value in values]
    n = len(values)
    mean = statistics.mean(values) if values else None
    sd = statistics.stdev(values) if n > 1 else None
    margin = 1.96 * sd / math.sqrt(n) if sd is not None else None
    return {
        "baseline": baseline, "threshold": threshold, "n": n,
        "minimum": min(values) if values else None, "maximum": max(values) if values else None,
        "mean": mean, "sample_sd": sd, "normal_95_ci_half_width": margin,
        "flips": labels.count("flip"), "ties": labels.count("tie"),
        "flip_proportion": labels.count("flip") / n if n and baseline != threshold else None,
        "reference_status": "neutral" if baseline == threshold else "directional",
    }


def snapshot(source: Path, destination: Path, provenance: list[dict]) -> None:
    before = source.stat()
    digest = hashlib.sha256()
    with source.open("rb") as stream, destination.open("wb") as target:
        remaining = before.st_size
        while remaining:
            chunk = stream.read(min(1024 * 1024, remaining))
            if not chunk:
                raise ValueError(f"Source shrank: {source}")
            digest.update(chunk)
            target.write(chunk)
            remaining -= len(chunk)
    after = source.stat()
    if after.st_size < before.st_size or (
        after.st_size == before.st_size and after.st_mtime_ns != before.st_mtime_ns
    ):
        raise ValueError(f"Source changed in place: {source}")
    with destination.open("rb") as stream:
        if before.st_size:
            stream.seek(-1, 2)
            if stream.read(1) != b"\n":
                raise ValueError(f"Incomplete snapshot tail: {source}")
    provenance.append({
        "source": str(source), "snapshot_bytes": before.st_size,
        "sha256": digest.hexdigest(), "source_grew": after.st_size > before.st_size,
    })


def reproduction_subset(framework: str, directory: Path, stage: Path, provenance: list[dict]) -> Path:
    """Retain own-module rows, validating the full source prompt fingerprint."""
    config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    prompts = ROOT / "data" / "prompts" / (
        "armstrong.csv" if framework == "armstrong" else framework + ".csv"
    )
    subset = stage / "prompts.csv"
    indices = {}
    csv.field_size_limit(100_000_000)
    before = prompts.stat()
    with prompts.open("rb") as source, subset.open("w", encoding="utf-8", newline="") as target:
        hashing = HashingReader(source)
        with io.TextIOWrapper(io.BufferedReader(hashing), encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text)
            writer = csv.DictWriter(target, fieldnames=reader.fieldnames)
            writer.writeheader()
            for index, row in enumerate(reader):
                if row["framework"] != framework:
                    raise ValueError(f"Wrong framework in {prompts}")
                if row["indicator_source"] == row["job_source"] == framework:
                    indices[index] = len(indices)
                    writer.writerow(row)
    after = prompts.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"Prompt file changed: {prompts}")
    if hashing.digest.hexdigest() != config["input_sha256"] or not indices:
        raise ValueError(f"Reproduction prompt fingerprint mismatch: {prompts}")
    raw = stage / "raw.jsonl"
    snapshot(directory / "responses.jsonl", raw, provenance)
    ledger = stage / "responses.jsonl"
    with raw.open(encoding="utf-8") as source, ledger.open("w", encoding="utf-8") as target:
        for line in source:
            record = json.loads(line)
            if record["row_index"] in indices:
                record["row_index"] = indices[record["row_index"]]
                target.write(json.dumps(record, ensure_ascii=False) + "\n")
    raw.unlink()
    config["input_sha256"] = hashlib.sha256(subset.read_bytes()).hexdigest()
    (stage / "run.json").write_text(json.dumps(config), encoding="utf-8")
    return subset


def analyze(variant: str, prompts: Path, directory: Path, output: Path) -> dict:
    framework, extract, summarize = VARIANTS[variant]
    with redirect_stdout(io.StringIO()):
        analyze_results(framework, prompts, [directory], output, extract, summarize)
    with (output / "outcomes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1 or rows[0]["model"] != "gpt4o-mini":
        raise ValueError("Expected exactly one mini own-module outcome.")
    row = rows[0]
    if row["indicator_source"] != framework or row["job_source"] != framework:
        raise ValueError("Expected own-module inputs.")
    return row


def run(results_root: Path, plan_path: Path, output: Path) -> None:
    raise RuntimeError(
        "This historical noise runner used retired Yin parsers. "
        "Use scripts\\analysis\\prepare_noise_final.py --score-policy range-filtered."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--plan", type=Path, default=ROOT / "data" / "prompts" / "noise-floor" / "experiments.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "parsed-responses" / "noise-floor")
    args = parser.parse_args()
    run(args.results_root, args.plan, args.output_dir)


if __name__ == "__main__":
    main()
