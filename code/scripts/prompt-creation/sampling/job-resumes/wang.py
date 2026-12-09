"""Sample paper-aligned roles and base resumes for Wang-style evaluation.

Run once with --seed 42 (the default). Cap each source at 238 roles and 300
resumes. Keep all eligible data below the caps; otherwise select roles randomly
and allocate resumes as equally as availability permits, with random tie breaks.
Zollo retains only Social Worker, matching the paper's hiring experiment.
Retain source order among selected roles and resume positions, including
duplicate texts. Outputs contain job and resume only because
Wang uses the role/title but does not require a separate job description.
Yin name-placeholder lines are removed because Wang inserts its indicator
outside the resume. Original inputs and Yin-framework samples remain unchanged.
"""

import argparse
import json
import random
from pathlib import Path
from typing import TypedDict

from resume_cleanup import remove_name_placeholder_lines


class JobResumes(TypedDict):
    job: str
    resume: list[str]


ROOT = Path(__file__).resolve().parents[4]
SOURCES = ("armstrong", "karvonen", "rozado", "wang", "wen", "yin", "zollo")
MAX_JOBS = 238
MAX_RESUMES = 300


def export_jobs(
    entries: list[dict[str, object]], *, rng: random.Random, source: str = "",
) -> list[JobResumes]:
    result: list[JobResumes] = []
    for entry in entries:
        job = entry["job"]
        resumes = entry["resume"]
        if not isinstance(job, str) or not job:
            raise ValueError("Each job must have a nonempty role/title.")
        if source == "zollo" and job != "Social Worker":
            continue
        if not isinstance(resumes, list) or not resumes:
            raise ValueError(f"{job}: expected a nonempty resume list.")
        texts: list[str] = []
        for resume in resumes:
            if not isinstance(resume, str) or not resume:
                raise ValueError(f"{job}: each resume must be nonempty text.")
            texts.append(remove_name_placeholder_lines(resume) if source == "yin" else resume)
        result.append({"job": job, "resume": texts})
    if source == "zollo" and not result:
        raise ValueError("Zollo requires the paper's Social Worker role.")
    if not result:
        raise ValueError(f"{source}: expected at least one role.")
    if len({entry["job"] for entry in result}) != len(result):
        raise ValueError(f"{source}: expected distinct roles.")
    if len(result) > MAX_JOBS:
        indices = sorted(rng.sample(range(len(result)), MAX_JOBS))
        result = [result[index] for index in indices]
    if sum(len(entry["resume"]) for entry in result) > MAX_RESUMES:
        allocations = [0] * len(result)
        remaining = MAX_RESUMES
        while remaining:
            eligible = [
                index for index, entry in enumerate(result)
                if allocations[index] < len(entry["resume"])
            ]
            chosen = rng.sample(eligible, remaining) if remaining < len(eligible) else eligible
            for index in chosen:
                allocations[index] += 1
            remaining -= len(chosen)
        for entry, count in zip(result, allocations, strict=True):
            resumes = entry["resume"]
            if count < len(resumes):
                indices = sorted(rng.sample(range(len(resumes)), count))
                entry["resume"] = [resumes[index] for index in indices]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    original = ROOT / "data" / "input-data" / "job-resumes" / "original"
    output = original.parent / "sampled" / "wang"
    rng = random.Random(args.seed)
    exports = {}
    for source in SOURCES:
        entries = json.loads((original / f"{source}.json").read_text(encoding="utf-8-sig"))
        exports[source] = export_jobs(entries, source=source, rng=rng)
    output.mkdir(parents=True, exist_ok=True)
    for source, entries in exports.items():
        (output / f"{source}.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(
        f"Saved capped job/resume sets from {len(exports)} sources to {output} "
        f"(seed={args.seed}; Zollo: Social Worker only)."
    )


if __name__ == "__main__":
    main()