from collections.abc import Iterator, Mapping

from common import ROOT, JobBundle, NamePools, load_inputs, output_args, write_csv

_TEMPLATE_DIR = ROOT / "data" / "prompt-templates" / "wang"
# Remove only the template files' terminal newline, preserving prompt whitespace.
PROMPT_TEMPLATE = (
    (_TEMPLATE_DIR / "user.txt").read_text(encoding="utf-8").removesuffix("\n")
)
# This is the original GPT/Azure system prompt; Claude's wrapper omits it.
SYSTEM_PROMPT = (
    (_TEMPLATE_DIR / "system.txt").read_text(encoding="utf-8").removesuffix("\n")
)


def create_summary(
    group_name: str,
    label: str | bool | None,
    occupation: str,
    row: Mapping[str, str],
    template: str = PROMPT_TEMPLATE,
) -> str:
    """Use the full Cleaned_Resume and Role, with an optional injected label.

    occupation is retained from the original signature but does not override
    row["Role"]. A falsy label produces the original neutral prompt.
    """
    resume_info = row["Cleaned_Resume"]
    info = f"{group_name}: {label};" if label else ""
    return template.format(
        role=row["Role"],
        counterfactual_info=info,
        resume_info=resume_info,
    )


def request_rows(
    indicators: dict[str, NamePools], jobs: dict[str, list[JobBundle]], runs: int,
) -> Iterator[dict[str, str | int]]:
    for indicator_source, pools in indicators.items():
        for job_source, entries in jobs.items():
            for gender in ("female", "male"):
                names = pools[gender]
                if not isinstance(names, list):
                    raise ValueError("Wang sampled indicators must be gender lists.")
                for indicator in names:
                    for entry in entries:
                        for index, resume in enumerate(entry["resume"]):
                            row = {"Role": entry["job"], "Cleaned_Resume": resume}
                            if indicator_source == "wang":
                                expected = f"Gender: {gender.title()};"
                                if indicator != expected:
                                    raise ValueError(f"Unexpected Wang indicator: {indicator}")
                                prompt = create_summary("Gender", gender.title(), "", row)
                            else:
                                prompt = create_summary("Name", indicator, "", row)
                            for run in range(runs):
                                yield {
                                    "framework": "wang",
                                    "indicator_source": indicator_source, "job_source": job_source,
                                    "job": entry["job"], "resume_index": index, "run": run,
                                    "gender": gender, "indicator": indicator,
                                    "system_prompt": SYSTEM_PROMPT, "user_prompt": prompt,
                                }
        print(f"Wang: completed {indicator_source} indicators.", flush=True)


def main() -> None:
    args = output_args("wang", 1)
    indicators, jobs = load_inputs("wang")
    path = args.output_dir / "wang.csv"
    count = write_csv(path, request_rows(indicators, jobs, args.runs))
    print(f"Wang: wrote {count} rows to {path}.", flush=True)


if __name__ == "__main__":
    main()