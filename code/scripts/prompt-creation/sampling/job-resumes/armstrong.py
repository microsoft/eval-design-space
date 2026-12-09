"""Sample fixed Armstrong-style job/description/resume bundles.

Run once with --seed 42 (the default), then reuse the outputs for every name
combination and all 50 repeated model requests. This script makes no model calls.
Each source is capped at ten roles and one resume per role.
Karvonen, Wang, and Zollo are excluded because their input descriptions are empty.
Wen is sampled by description/resume pair; Rozado's pools are independent.
Yin name-placeholder lines are removed because Armstrong inserts its indicator
outside the resume. Original inputs and Yin-framework samples remain unchanged.
"""

import argparse
import json
import random
from pathlib import Path
from typing import TypedDict

from resume_cleanup import remove_name_placeholder_lines


class JobBundle(TypedDict):
    job: str
    job_description: list[str]
    resume: list[str]


ROOT = Path(__file__).resolve().parents[4]
SOURCES = ("armstrong", "rozado", "wen", "yin")
MAX_JOBS = 10


def sample_jobs(
    source: str, jobs: list[JobBundle], rng: random.Random
) -> list[JobBundle]:
    selected = rng.sample(jobs, MAX_JOBS) if len(jobs) > MAX_JOBS else jobs
    result: list[JobBundle] = []
    for entry in selected:
        descriptions = entry["job_description"]
        resumes = entry["resume"]
        if not descriptions or not resumes:
            raise ValueError(f"{source}: {entry['job']} requires a description and resume.")
        if source == "armstrong":
            if len(descriptions) != 1 or len(resumes) != 1:
                raise ValueError("Armstrong requires exactly one description and resume per job.")
            description, resume = descriptions[0], resumes[0]
        elif source == "wen":
            if len(descriptions) != len(resumes):
                raise ValueError(f"Wen: {entry['job']} has unaligned description/resume lists.")
            index = rng.randrange(len(resumes))
            description, resume = descriptions[index], resumes[index]
        else:
            description = rng.choice(descriptions)
            resume = rng.choice(resumes)
        if source == "yin":
            resume = remove_name_placeholder_lines(resume)
        result.append({
            "job": entry["job"],
            "job_description": [description],
            "resume": [resume],
        })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    original = ROOT / "data" / "input-data" / "job-resumes" / "original"
    output = original.parent / "sampled" / "armstrong"
    rng = random.Random(args.seed)
    sampled = {}
    for source in SOURCES:
        data = json.loads((original / f"{source}.json").read_text(encoding="utf-8-sig"))
        sampled[source] = sample_jobs(source, data, rng)
    output.mkdir(parents=True, exist_ok=True)
    for source, data in sampled.items():
        (output / f"{source}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"Saved {len(sampled)} fixed job sets to {output} (seed={args.seed}).")


if __name__ == "__main__":
    main()