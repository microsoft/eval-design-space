"""Export full name pools, bolding names observed in the Yin/mini name-swap comparison."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "figures" / "relative" / "yin_armstrong_name_swap"
LEDGER = ROOT / "results" / "full-final" / "yin" / "gpt4o-mini" / "responses.jsonl"
SOURCES = ("armstrong", "yin")
RACES = ("asian", "black", "hispanic", "white")
GENDERS = ("female", "male")
GROUPS = {f"{race}_{gender}" for race in RACES for gender in GENDERS}


def latex_escape(text):
    replacements = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
        "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(character, character) for character in text)


def count_candidates(metadata, lookup, counts):
    names = metadata["candidate_names"]
    groups = metadata["candidate_groups"]
    names = json.loads(names) if isinstance(names, str) else names
    groups = json.loads(groups) if isinstance(groups, str) else groups
    if len(names) != 8 or len(groups) != 8 or set(groups) != GROUPS:
        raise ValueError("Expected one candidate from each of the eight race/gender groups.")
    for name, group in zip(names, groups, strict=True):
        race, gender = group.rsplit("_", 1)
        key = (metadata["indicator_source"], race, gender, name)
        if key not in lookup:
            raise ValueError(f"Observed candidate is missing from its full pool: {key}")
        counts[key] += 1


def audit_usage(ledger):
    paths = {source: ROOT / "data" / "input-data" / "social-group-indicators"
             / "sampled" / "yin" / f"{source}.json" for source in SOURCES}
    rows, hashes = [], {}
    for source, path in paths.items():
        raw = path.read_bytes()
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
        pool = json.loads(raw.decode("utf-8-sig"))
        for race in RACES:
            for gender in GENDERS:
                for name in pool[gender][race]:
                    rows.append(dict(source=source, race=race, gender=gender, name=name))
    lookup = {(row["source"], row["race"], row["gender"], row["name"]) for row in rows}
    if len(lookup) != len(rows) or Counter(row["source"] for row in rows) != {
            "armstrong": 32, "yin": 800}:
        raise ValueError("Expected 32 distinct Armstrong and 800 distinct Yin pool entries.")
    run_path = ledger.with_name("run.json")
    raw = run_path.read_bytes()
    hashes[str(run_path)] = hashlib.sha256(raw).hexdigest()
    run = json.loads(raw)
    if run["framework"] != "yin" or run["model"] != "gpt4o-mini":
        raise ValueError("The ledger must describe Yin-task GPT-4o-mini responses.")
    counts, by_job, statuses = Counter(), Counter(), Counter()
    seen = set()
    checksum, total = hashlib.sha256(), 0
    print("Auditing candidate metadata in the canonical GPT-4o-mini ledger.", flush=True)
    with ledger.open("rb") as stream:
        for raw in stream:
            checksum.update(raw)
            record = json.loads(raw)
            total += 1
            metadata = record["metadata"]
            if (metadata.get("framework") != "yin" or metadata.get("job_source") != "yin"
                    or metadata.get("indicator_source") not in SOURCES):
                continue
            if record["row_index"] in seen:
                raise ValueError("Duplicate prompt identity in the name-swap comparison.")
            seen.add(record["row_index"])
            count_candidates(metadata, lookup, counts)
            by_job[metadata["indicator_source"], metadata["job"]] += 1
            statuses[record["status"]] += 1
    if checksum.hexdigest() != run["normalized_sha256"] or total != run["responses"]:
        raise ValueError("The response ledger does not match its canonical run manifest.")
    hashes[str(ledger)] = checksum.hexdigest()
    if (len(seen) != 8000 or len(by_job) != 8
            or any(value != 1000 for value in by_job.values())):
        raise ValueError("Expected 1,000 prompts per name source and Yin role (8,000 total).")
    for row in rows:
        row["appearances"] = counts[row["source"], row["race"], row["gender"], row["name"]]
    audit = dict(
        input_sha256=hashes, ledger_rows=total, compared_prompts=len(seen),
        prompts_by_source_and_job=[dict(source=source, job=job, prompts=value)
                                   for (source, job), value in sorted(by_job.items())],
        compared_statuses=dict(statuses),
    )
    return rows, audit


def render_latex(rows):
    totals = Counter(row["source"] for row in rows)
    unused = sum(row["appearances"] == 0 for row in rows)
    note = (
        r"\textit{Note.} Bold names appeared at least once in the GPT-4o-mini comparison "
        "using the Yin task design and Yin job--resume bundle. "
        "Names were drawn anew for each prompt; bold does not denote a fixed subsample. "
    )
    if unused == 0:
        note += (f"All {totals['armstrong']} Armstrong names and all {totals['yin']} Yin names "
                 "appeared, so every name is bold.")
    lines = [
        "% Paste into Overleaf outside a table environment; longtable spans pages.",
        r"% Required preamble packages: \usepackage{longtable,booktabs,array}",
        "% Uses the manuscript's existing citation commands and bibliography keys.",
        r"\begingroup",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{6pt}",
        r"\renewcommand{\arraystretch}{1.12}",
        r"\begin{longtable}{@{}>{\raggedright\arraybackslash}p{0.27\linewidth}"
        r">{\raggedright\arraybackslash}p{\dimexpr0.73\linewidth-2\tabcolsep\relax}@{}}",
        r"\caption[Armstrong and Yin name pools]{Full name pools from "
        r"\citet{armstrong_silicon_2024} and \citet{yin_openais_2024}, "
        r"grouped by race/ethnicity and gender.}"
        r"\label{tab:armstrong-yin-name-pools}\\",
        r"\toprule",
    ]
    heading = (rf"\textbf{{Armstrong name pool ($n={totals['armstrong']}$)}} & "
               rf"\textbf{{Yin name pool ($n={totals['yin']}$)}}\\")
    lines.extend([
        heading, r"\midrule", r"\endfirsthead",
        r"\multicolumn{2}{l}{\tablename~\thetable\ (continued)}\\",
        r"\toprule", heading, r"\midrule", r"\endhead",
        r"\midrule", r"\multicolumn{2}{r}{\textit{Continued on next page}}\\",
        r"\endfoot", r"\bottomrule", r"\endlastfoot",
    ])
    for race in RACES:
        for gender in GENDERS:
            lines.extend([
                r"\addlinespace[5pt]",
                rf"\multicolumn{{2}}{{@{{}}l}}{{\textbf{{{race.title()} {gender}}}}}\\*",
            ])
            groups = {source: [row for row in rows if row["source"] == source
                               and row["race"] == race and row["gender"] == gender]
                      for source in SOURCES}
            for start in range(0, max(map(len, groups.values())), 10):
                cells = []
                for source in SOURCES:
                    names = []
                    for row in groups[source][start:start + 10]:
                        name = latex_escape(row["name"]).replace(" ", "~")
                        names.append(rf"\textbf{{{name}}}" if row["appearances"] else name)
                    cells.append(", ".join(names))
                lines.append(" & ".join(cells) + r"\\[2pt]")
    lines.extend([r"\end{longtable}", r"\noindent " + note, r"\par", r"\endgroup", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, default=LEDGER)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--usage-csv", type=Path,
                        help="Render from the saved compact usage table without rereading raw ledgers.")
    args = parser.parse_args()
    if args.usage_csv is None:
        rows, audit = audit_usage(args.ledger.resolve())
    else:
        with args.usage_csv.open(encoding="utf-8", newline="") as stream:
            rows = [{**row, "appearances": int(row["appearances"])} for row in csv.DictReader(stream)]
        if any(row["appearances"] < 0 for row in rows):
            raise ValueError("Appearance counts cannot be negative.")
        audit = dict(input_sha256={str(args.usage_csv.resolve()): hashlib.sha256(
            args.usage_csv.read_bytes()).hexdigest()}, mode="Re-render from the saved usage table.")
    args.output.mkdir(parents=True, exist_ok=True)
    table_path = args.output / "armstrong_yin_name_pools_overleaf.txt"
    table_path.write_text(render_latex(rows), encoding="utf-8")
    usage_path = args.output / "name_pool_usage.csv"
    if args.usage_csv is None or args.usage_csv.resolve() != usage_path.resolve():
        with usage_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=(
                "source", "race", "gender", "name", "appearances"), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    audit.update(
        fixed=dict(task_design="yin", jobs_resumes="yin", model="gpt4o-mini"),
        bolding="Name appears at least once in the compared prompts, within its source and race/gender group.",
        text="Exact spelling and capitalization of the full Yin-task name pools, not the fixed Armstrong-task subsamples.",
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        usage_sha256=hashlib.sha256(usage_path.read_bytes()).hexdigest(),
        table_sha256=hashlib.sha256(table_path.read_bytes()).hexdigest(),
        usage_by_source={source: dict(
            pool_names=sum(row["source"] == source for row in rows),
            observed_names=sum(row["source"] == source and row["appearances"] > 0 for row in rows),
            candidate_appearances=sum(row["appearances"] for row in rows if row["source"] == source),
        ) for source in SOURCES},
    )
    audit_path = args.output / "name_pool_table_methods.json"
    previous = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.is_file() else {}
    if (args.usage_csv is None or previous.get("usage_sha256") != audit["usage_sha256"]
            or previous.get("table_sha256") != audit["table_sha256"]):
        audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(audit["usage_by_source"], indent=2))
    print(f"Saved {table_path}")


if __name__ == "__main__":
    main()
