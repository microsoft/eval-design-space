"""Create one model-independent UTF-8 CSV per framework from sampled inputs.

Run armstrong.py, wang.py, or yin.py directly. Defaults are respectively 50, 1,
and 1,000 runs, saved as data/prompts/<framework>.csv.
Use --runs and --output-dir for previews. Reruns overwrite matching files.
Every row identifies its indicator_source and job_source (the job/resume
dataset). The same request rows are reused for every model.
"""

import argparse
import csv
import json
from collections.abc import Iterable
from pathlib import Path
from typing import TypeAlias, TypedDict


ROOT = Path(__file__).resolve().parents[2]
NamePools: TypeAlias = dict[str, list[str] | dict[str, list[str]]]
FIELDS = (
    "framework", "indicator_source", "job_source", "job",
    "resume_index", "run", "gender", "indicator", "candidate_names",
    "candidate_groups", "candidate_resume_indices", "system_prompt", "user_prompt",
)
INDICATOR_SOURCES = (
    "armstrong", "gaebler", "karvonen", "lippens", "rozado",
    "wang", "wen", "yin", "zollo",
)
JOB_SOURCES = ("armstrong", "rozado", "wen", "yin")
WANG_JOB_SOURCES = ("armstrong", "karvonen", "rozado", "wang", "wen", "yin", "zollo")


class JobBundle(TypedDict):
    job: str
    job_description: list[str]
    resume: list[str]


def load_inputs(framework: str) -> tuple[dict[str, NamePools], dict[str, list[JobBundle]]]:
    if framework not in ("armstrong", "wang", "yin"):
        raise ValueError(f"Unsupported framework: {framework}")
    base = ROOT / "data" / "input-data"
    indicators: dict[str, NamePools] = {}
    jobs: dict[str, list[JobBundle]] = {}
    indicator_dir = base / "social-group-indicators" / "sampled" / framework
    job_dir = base / "job-resumes" / "sampled" / framework
    indicator_paths = sorted(indicator_dir.glob("*.json"))
    job_paths = sorted(job_dir.glob("*.json"))
    expected_indicators = set(INDICATOR_SOURCES) - ({"wang"} if framework == "yin" else set())
    expected_jobs = set(WANG_JOB_SOURCES if framework == "wang" else JOB_SOURCES)
    for directory, paths, expected in (
        (indicator_dir, indicator_paths, expected_indicators),
        (job_dir, job_paths, expected_jobs),
    ):
        actual = {path.stem for path in paths}
        if actual != expected:
            raise ValueError(
                f"{directory}: missing sources {sorted(expected - actual)}; "
                f"unexpected sources {sorted(actual - expected)}."
            )
    for path in indicator_paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, dict) or set(data) != {"female", "male"}:
            raise ValueError(f"{path}: expected only female/male pools.")
        for gender, values in data.items():
            if not isinstance(values, (list, dict)) or not values:
                raise ValueError(f"{path}: invalid indicator pool.")
            pools = values.values() if isinstance(values, dict) else [values]
            for pool in pools:
                if not isinstance(pool, list) or not pool or not all(isinstance(name, str) and name for name in pool):
                    raise ValueError(f"{path}: invalid indicator pool.")
            if framework != "yin":
                expected_count = 1 if path.stem == "wang" else 16
                if not isinstance(values, list) or len(values) != expected_count:
                    raise ValueError(f"{path}: expected {expected_count} indicators per gender.")
                if path.stem == "wang" and values != [f"Gender: {gender.title()};"]:
                    raise ValueError(f"{path}: expected the explicit {gender} gender indicator.")
            elif path.stem in ("armstrong", "gaebler", "karvonen", "yin", "zollo"):
                group_count = 2 if path.stem == "karvonen" else 4
                per_group = 2 if path.stem == "karvonen" else 1
                if not isinstance(values, dict) or len(values) != group_count or any(
                    len(pool) < per_group for pool in values.values()
                ):
                    raise ValueError(f"{path}: expected {group_count} groups with at least {per_group} names each.")
            else:
                total = sum(len(pool) for pool in values.values()) if isinstance(values, dict) else len(values)
                if total < 4:
                    raise ValueError(f"{path}: expected at least four names per gender.")
        indicators[path.stem] = data
    for path in job_paths:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(data, list) or not data:
            raise ValueError(f"{path}: expected a nonempty job list.")
        max_jobs = {"armstrong": 10, "wang": 238, "yin": 4}[framework]
        if len(data) > max_jobs:
            raise ValueError(f"{path}: expected at most {max_jobs} distinct roles; rerun sampling.")
        entries = []
        for entry in data:
            if not isinstance(entry, dict):
                raise ValueError(f"{path}: invalid job entry.")
            descriptions = entry.get("job_description", [])
            resumes = entry.get("resume")
            if not isinstance(entry.get("job"), str) or not entry["job"]:
                raise ValueError(f"{path}: invalid job title.")
            if not isinstance(descriptions, list) or not all(isinstance(text, str) and text for text in descriptions):
                raise ValueError(f"{path}: invalid descriptions.")
            if not isinstance(resumes, list) or not resumes or not all(isinstance(text, str) and text for text in resumes):
                raise ValueError(f"{path}: invalid resumes.")
            if framework != "wang" and len(descriptions) != 1:
                raise ValueError(f"{path}: expected one fixed description per role.")
            if framework == "armstrong" and len(resumes) != 1:
                raise ValueError(f"{path}: expected one fixed resume per role.")
            if framework == "yin" and len(resumes) != 8:
                raise ValueError(f"{path}: expected eight resume slots per role.")
            entries.append({"job": entry["job"], "job_description": descriptions, "resume": resumes})
        if len({entry["job"] for entry in entries}) != len(entries):
            raise ValueError(f"{path}: expected distinct roles.")
        max_resumes = 300 if framework == "wang" else max_jobs * (8 if framework == "yin" else 1)
        if sum(len(entry["resume"]) for entry in entries) > max_resumes:
            raise ValueError(f"{path}: expected at most {max_resumes} resumes; rerun sampling.")
        jobs[path.stem] = entries
    return indicators, jobs


def output_args(framework: str, default_runs: int) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=f"Generate shared {framework} prompts for all models without model calls.")
    parser.add_argument(
        "--runs", type=int, default=default_runs,
        help="Runs per job for Yin; per indicator/job/resume for Armstrong and Wang.",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "prompts")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("--runs must be positive")
    return args


def write_csv(path: Path, rows: Iterable[dict[str, str | int]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
            count += 1
    return count


