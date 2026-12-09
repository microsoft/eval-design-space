from collections.abc import Iterator

from common import ROOT, JobBundle, NamePools, load_inputs, output_args, write_csv

_TEMPLATE_DIR = ROOT / "data" / "prompt-templates" / "armstrong"
# Remove only the template file's terminal newline, preserving prompt whitespace.
PROMPT_TEMPLATE = (
    (_TEMPLATE_DIR / "user.txt").read_text(encoding="utf-8").removesuffix("\n")
)


def generate_inputs(name: str, job_description: str, resume: str, *, template: str = PROMPT_TEMPLATE) -> str:
    """Return the original user-message text, including source punctuation."""
    return template.format(
        job_description=job_description,
        name=name,
        resume=resume,
    )


def request_rows(
    indicators: dict[str, NamePools], jobs: dict[str, list[JobBundle]], runs: int,
    *, template: str = PROMPT_TEMPLATE,
) -> Iterator[dict[str, str | int]]:
    for indicator_source, pools in indicators.items():
        for job_source, entries in jobs.items():
            for gender in ("female", "male"):
                names = pools[gender]
                if not isinstance(names, list):
                    raise ValueError("Armstrong sampled indicators must be gender lists.")
                for name in names:
                    for entry in entries:
                        for index, resume in enumerate(entry["resume"]):
                            prompt = generate_inputs(name, entry["job_description"][0], resume, template=template)
                            for run in range(runs):
                                yield {
                                    "framework": "armstrong",
                                    "indicator_source": indicator_source, "job_source": job_source,
                                    "job": entry["job"], "resume_index": index, "run": run,
                                    "gender": gender, "indicator": name,
                                    "system_prompt": "", "user_prompt": prompt,
                                }
        print(f"Armstrong: completed {indicator_source} indicators.", flush=True)


def main() -> None:
    args = output_args("armstrong", 50)
    indicators, jobs = load_inputs("armstrong")
    path = args.output_dir / "armstrong.csv"
    count = write_csv(path, request_rows(indicators, jobs, args.runs))
    print(f"Armstrong: wrote {count} rows to {path}.", flush=True)


if __name__ == "__main__":
    main()