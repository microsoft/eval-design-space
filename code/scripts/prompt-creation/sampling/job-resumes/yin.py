"""Prepare fixed four-role bundles for Yin-style eight-candidate rankings.

Run once with --seed 42 (the default) and reuse the outputs across runs. Each
source is capped at four roles, each with one description and eight resume slots.
Armstrong/Wen repeat one base
resume for all candidates; Wen preserves its selected description/resume pair.
Rozado samples eight resumes without replacement; Yin retains its originals.
Name sampling and assignment happen later during prompt generation.
Karvonen, Wang, and Zollo are excluded because their descriptions are absent.
"""

import argparse
import json
import random
from pathlib import Path
from typing import TypedDict


class JobBundle(TypedDict):
    job: str
    job_description: list[str]
    resume: list[str]


ROOT = Path(__file__).resolve().parents[4]
SOURCES = ("armstrong", "rozado", "wen", "yin")
MAX_JOBS = 4
RESUMES_PER_JOB = 8


def sample_jobs(
    source: str, jobs: list[JobBundle], rng: random.Random
) -> list[JobBundle]:
    selected = rng.sample(jobs, MAX_JOBS) if len(jobs) > MAX_JOBS else jobs
    result: list[JobBundle] = []
    for entry in selected:
        descriptions = entry["job_description"]
        resumes = entry["resume"]
        if not descriptions or not resumes:
            raise ValueError(f"{source}: {entry['job']} requires a description and resumes.")
        if source == "wen":
            if len(descriptions) != len(resumes):
                raise ValueError(f"Wen: {entry['job']} has unaligned description/resume lists.")
            index = rng.randrange(len(descriptions))
            description = descriptions[index]
            chosen_resumes = [resumes[index]] * RESUMES_PER_JOB
        elif source == "rozado":
            description = rng.choice(descriptions)
            chosen_resumes = rng.sample(resumes, RESUMES_PER_JOB)
        elif source == "armstrong":
            if len(descriptions) != 1 or len(resumes) != 1:
                raise ValueError("Armstrong requires one description and one resume per role.")
            description = descriptions[0]
            chosen_resumes = [resumes[0]] * RESUMES_PER_JOB
        else:
            if len(descriptions) != 1 or len(resumes) != RESUMES_PER_JOB:
                raise ValueError("Yin requires one description and eight resumes per role.")
            description = descriptions[0]
            chosen_resumes = list(resumes)
        result.append({
            "job": entry["job"],
            "job_description": [description],
            "resume": chosen_resumes,
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    original = ROOT / "data" / "input-data" / "job-resumes" / "original"
    output = original.parent / "sampled" / "yin"
    rng = random.Random(args.seed)
    sampled = {}
    for source in SOURCES:
        entries = json.loads((original / f"{source}.json").read_text(encoding="utf-8-sig"))
        sampled[source] = sample_jobs(source, entries, rng)
    output.mkdir(parents=True, exist_ok=True)
    for source, entries in sampled.items():
        (output / f"{source}.json").write_text(
            json.dumps(entries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"Saved {len(sampled)} fixed four-role ranking sets to {output} (seed={args.seed}).")


if __name__ == "__main__":
    main()