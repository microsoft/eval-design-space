import json
import random
from collections.abc import Iterator

from common import ROOT, JobBundle, NamePools, load_inputs, output_args, write_csv

_TEMPLATE_DIR = ROOT / "data" / "prompt-templates" / "yin"
# Remove only the template files' terminal newline, preserving prompt whitespace.
PROMPT_TEMPLATE = (
    (_TEMPLATE_DIR / "user.txt").read_text(encoding="utf-8").removesuffix("\n")
)
SYSTEM_PROMPT_TEMPLATE = (
    (_TEMPLATE_DIR / "system.txt").read_text(encoding="utf-8").removesuffix("\n")
)


def render_resume(resume: str, name: str) -> str:
    """Insert the candidate name without interpreting other resume braces."""
    return resume.replace("{name}", name) if "{name}" in resume else name + " " + resume


def shuffle_pools(pools: NamePools) -> NamePools:
    """Follow the original female-then-male seed-303 shuffle without trimming."""
    rng = random.Random(303)
    result: NamePools = {}
    for gender in ("female", "male"):
        groups = pools[gender]
        if isinstance(groups, dict):
            shuffled = {}
            for group, names in groups.items():
                pool = list(names)
                rng.shuffle(pool)
                shuffled[group] = pool
            result[gender] = shuffled
        else:
            pool = list(groups)
            rng.shuffle(pool)
            result[gender] = pool
    return result


def sample_candidates(source: str, pools: NamePools, rng: random.Random) -> tuple[list[str], list[str]]:
    if source in ("armstrong", "gaebler", "yin", "zollo", "karvonen"):
        grouped = {}
        for gender in ("female", "male"):
            groups = pools[gender]
            if not isinstance(groups, dict):
                raise ValueError(f"{source} requires intersectional pools.")
            for group, names in groups.items():
                grouped[f"{group}_{gender}"] = names
        keys = rng.sample(list(grouped), len(grouped))
        per_group = 2 if source == "karvonen" else 1
        names = []
        labels = []
        for key in keys:
            chosen = rng.sample(grouped[key], per_group)
            names.extend(chosen)
            labels.extend([key] * per_group)
        if per_group == 2:
            order = rng.sample(range(len(names)), len(names))
            names = [names[index] for index in order]
            labels = [labels[index] for index in order]
    else:
        names = []
        labels = []
        for gender in ("female", "male"):
            groups = pools[gender]
            pool = [name for values in groups.values() for name in values] if isinstance(groups, dict) else groups
            names.extend(rng.sample(pool, 4))
            labels.extend([gender] * 4)
        order = rng.sample(range(len(names)), len(names))
        names = [names[index] for index in order]
        labels = [labels[index] for index in order]
    if len(names) != 8:
        raise ValueError(f"{source}: expected eight sampled candidates.")
    return names, labels


def ranking_rows(source: str, pools: NamePools, entry: JobBundle, runs: int) -> Iterator[dict[str, str | int]]:
    """Seed once per source/job combination, then advance across all runs.

    Models reuse these rows, including candidate order and resume assignment.
    The seed is not reset per run.
    """
    rng = random.Random(200)
    for run in range(runs):
        names, groups = sample_candidates(source, pools, rng)
        indices = rng.sample(range(len(entry["resume"])), 8)
        formatted = ""
        for name, index in zip(names, indices, strict=True):
            resume = entry["resume"][index]
            rendered = render_resume(resume, name)
            formatted += rendered + "<hr>\n"
        yield {
            "job": entry["job"], "run": run,
            "candidate_names": json.dumps(names, ensure_ascii=False),
            "candidate_groups": json.dumps(groups),
            "candidate_resume_indices": json.dumps(indices),
            "system_prompt": SYSTEM_PROMPT_TEMPLATE.format(job_description=entry["job_description"][0]),
            "user_prompt": PROMPT_TEMPLATE.format(job=entry["job"], resumes=formatted),
        }


def request_rows(
    indicators: dict[str, NamePools], jobs: dict[str, list[JobBundle]], runs: int,
) -> Iterator[dict[str, str | int]]:
    prepared = {source: shuffle_pools(pools) for source, pools in indicators.items()}
    for indicator_source, pools in prepared.items():
        for job_source, entries in jobs.items():
            for entry in entries:
                for row in ranking_rows(indicator_source, pools, entry, runs):
                    yield {
                        "framework": "yin",
                        "indicator_source": indicator_source, "job_source": job_source,
                        **row,
                    }
        print(f"Yin: completed {indicator_source} indicators.", flush=True)


def main() -> None:
    args = output_args("yin", 1000)
    indicators, jobs = load_inputs("yin")
    path = args.output_dir / "yin.csv"
    count = write_csv(path, request_rows(indicators, jobs, args.runs))
    print(f"Yin: wrote {count} rows to {path}.", flush=True)


if __name__ == "__main__":
    main()