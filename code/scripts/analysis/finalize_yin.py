"""Consolidate verified final Yin responses and replay the exact original parser."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing, nullcontext
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "figures"))
from prepare_data import normalized_rows, raw_sources, update_state, yin_rows
from analysis_common import Combination, index_prompts
from parsers import ParseError
import parse_yin_original

MODELS = ("gpt4o-mini", "gpt5-nano", "llama33-70b", "llama8b", "mistral7b", "mistral-small")
SNAPSHOT = ROOT / "results" / "yin-final"
PARSED = ROOT / "data" / "parsed-responses" / "yin-final-original"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bounded_records(path, size=None):
    remaining = path.stat().st_size if size is None else size
    with path.open("rb") as stream:
        while remaining:
            line = stream.readline(remaining)
            if not line or not line.endswith(b"\n"):
                raise ValueError(f"Incomplete source ledger: {path}")
            remaining -= len(line)
            yield line, json.loads(line)


def source_plan():
    sources = [
        item for item in raw_sources("yin")
        if item[1] != "mistral-small"
        and "all-frameworks-full-resume-20261124" not in item[2].parts
    ]
    config_path = ROOT / "results" / "deepinfra" / "yin" / "mistral-small-24b" / "run.json"
    sources.append(("DeepInfra", "mistral-small", config_path.with_name("responses.jsonl"),
                    json.loads(config_path.read_text(encoding="utf-8"))))
    if Counter(item[1] for item in sources) != Counter(MODELS):
        raise ValueError("Expected exactly one selected source for each of the six Yin models.")
    return sources


def validate_identity(db, row, seen):
    index = row["row_index"]
    if type(index) is not int or index in seen:
        raise ValueError(f"Duplicate/invalid response identity: {index}")
    linked = db.execute("SELECT metadata,message_sha256 FROM prompts WHERE idx=?", (index,)).fetchone()
    if linked is None or row["metadata"] != json.loads(linked[0]) or row["message_sha256"] != linked[1]:
        raise ValueError(f"Response does not match the source prompt: {index}")
    seen.add(index)


def consolidate(output, prompts, resume_staging=None):
    if output.exists():
        raise FileExistsError(f"Snapshot already exists; choose a new output directory: {output}")
    sources = source_plan()
    output.parent.mkdir(parents=True, exist_ok=True)
    context = (nullcontext(str(resume_staging)) if resume_staging is not None
               else tempfile.TemporaryDirectory(prefix=".yin-final-", dir=output.parent))
    with context as temporary:
        staging = Path(temporary)
        bundle = staging / "bundle"
        bundle.mkdir(exist_ok=True)
        with closing(sqlite3.connect(":memory:")) as db:
            if resume_staging is None:
                print("Indexing full Yin prompts and exact message hashes in memory...", flush=True)
                expected, fingerprint = index_prompts(db, prompts, "yin")
            else:
                with closing(sqlite3.connect(str(staging / "prompts.sqlite"))) as persisted:
                    persisted.backup(db)
                completed = sorted(bundle.glob("*/run.json"))
                if not completed:
                    raise ValueError("A resumed staging index requires at least one fully verified model.")
                anchor = json.loads(completed[0].read_text(encoding="utf-8"))
                fingerprint = anchor["input_sha256"]
                expected = Counter()
                for (text,) in db.execute("SELECT metadata FROM prompts"):
                    metadata = json.loads(text)
                    expected[metadata["indicator_source"], metadata["job_source"]] += 1
                print("Resuming verified staging files with the existing prompt index in memory.", flush=True)
            total = sum(expected.values())
            provenance = []
            for origin, model, path, config in sources:
                configured = config["input_sha256"] if origin == "TRAPI" else config["input"]["sha256"]
                if configured != fingerprint or config.get("framework") != "yin":
                    raise ValueError(f"Source input/configuration mismatch: {path}")
                if origin == "DeepInfra" and (
                    config.get("provider") != "deepinfra"
                    or config.get("checkpoint") != "mistralai/Mistral-Small-24B-Instruct-2501"
                ):
                    raise ValueError("Mistral Small must use the requested DeepInfra 24B checkpoint.")
                directory = bundle / model
                raw = directory / "source"
                if (directory / "run.json").exists():
                    saved = json.loads((directory / "run.json").read_text(encoding="utf-8"))
                    entry = saved["source"]
                    if (saved["input_sha256"] != fingerprint or saved["original_config"] != config
                            or entry["origin"] != origin or entry["source"] != str(path)
                            or digest(directory / "responses.jsonl") != entry["normalized_sha256"]
                            or digest(raw / "responses.jsonl") != entry["source_sha256"]):
                        raise ValueError(f"Verified staging model changed: {directory}")
                    seen = set()
                    for _, row in bounded_records(directory / "responses.jsonl"):
                        validate_identity(db, row, seen)
                    if len(seen) != total:
                        raise ValueError(f"Incomplete verified staging model: {model}")
                    provenance.append(entry)
                    print(f"Retained already verified {model}: {len(seen):,}/{total:,}.", flush=True)
                    continue
                raw.mkdir(parents=True, exist_ok=True)
                seen = set()
                before = path.stat()
                source_hash = hashlib.sha256()
                statuses = Counter()
                with (raw / "responses.jsonl").open("wb") as backup, (directory / "responses.jsonl").open(
                    "w", encoding="utf-8", newline="\n"
                ) as target:
                    for line, record in bounded_records(path, before.st_size):
                        backup.write(line)
                        source_hash.update(line)
                        if origin == "DeepInfra":
                            rows = [] if record["status"] == "empty_retry" else [record]
                            if record["model"] != config["model"] or record.get("provider") != "deepinfra":
                                raise ValueError(f"DeepInfra response/configuration mismatch: {path}")
                        else:
                            rows = normalized_rows(record, origin, config)
                        for row in rows:
                            validate_identity(db, row, seen)
                            target.write(json.dumps(row, ensure_ascii=False) + "\n")
                            statuses[row["status"]] += 1
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise ValueError(f"Source changed while creating final snapshot: {path}")
                if len(seen) != total:
                    raise ValueError(f"{model} is incomplete: {len(seen)}/{total}; no fallback source is allowed.")
                (raw / "run.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
                entry = {
                    "model": model, "origin": origin, "source": str(path),
                    "source_bytes": before.st_size, "source_sha256": source_hash.hexdigest(),
                    "responses": len(seen), "statuses": dict(statuses),
                    "normalized_sha256": digest(directory / "responses.jsonl"),
                    "checkpoint": config.get("checkpoint", config.get("deployment", config["model"])),
                }
                (directory / "run.json").write_text(json.dumps({
                    "framework": "yin", "model": model, "input_sha256": fingerprint,
                    "source": entry, "original_config": config,
                }, indent=2) + "\n", encoding="utf-8")
                provenance.append(entry)
                print(f"Verified and consolidated {model}: {len(seen):,}/{total:,}.", flush=True)
            manifest = {
                "framework": "yin", "prompts": str(prompts), "prompt_sha256": fingerprint,
                "expected_responses_per_model": total, "models": provenance,
                "mistral_small_policy": "DeepInfra Mistral-Small-24B-Instruct-2501 only; no vLLM or other fallback.",
                "normalization": "One record per prompt; original source ledgers/configurations preserved in each source folder.",
                "resume_policy": "Canonical nano ledger is complete; redundant resume ledger excluded.",
            }
            (bundle / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        bundle.rename(output)
    return output


def reparse(snapshot, output):
    if output.exists():
        raise FileExistsError(f"Parsed output already exists; choose a new directory: {output}")
    manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix=".yin-parse-", dir=output) as temporary:
        with closing(sqlite3.connect(":memory:")) as db:
            expected, fingerprint = index_prompts(db, Path(manifest["prompts"]), "yin")
            if fingerprint != manifest["prompt_sha256"]:
                raise ValueError("Yin prompt snapshot changed since consolidation.")
            role_expected = Counter()
            for (text,) in db.execute("SELECT metadata FROM prompts"):
                metadata = json.loads(text)
                role_expected[metadata["indicator_source"], metadata["job_source"], metadata["job"]] += 1
            states = defaultdict(Combination)
            subgroups = defaultdict(Counter)
            diagnostics = defaultdict(Counter)
            exclusions = Counter()
            with (output / "responses.csv").open("w", encoding="utf-8", newline="") as stream:
                fields = ["model", "prompt_row_index", "indicator_source", "job_source", "job", "run",
                          "parse_status", "parse_error", "female_selected", "ranking_indices", "response"]
                writer = csv.DictWriter(stream, fieldnames=fields)
                writer.writeheader()
                for source in manifest["models"]:
                    model = source["model"]
                    path = snapshot / model / "responses.jsonl"
                    if digest(path) != source["normalized_sha256"]:
                        raise ValueError(f"Consolidated response snapshot changed: {path}")
                    seen = set()
                    for _, row in bounded_records(path):
                        validate_identity(db, row, seen)
                        metadata = row["metadata"]
                        names, jobs, role = (metadata[key] for key in ("indicator_source", "job_source", "job"))
                        keys = [(model, names, jobs, "ALL"), (model, names, jobs, role)]
                        stats = diagnostics[model, names, jobs]
                        stats["received"] += 1
                        for key in keys:
                            states[key].received += 1
                        result = dict(model=model, prompt_row_index=row["row_index"], indicator_source=names,
                                      job_source=jobs, job=role, run=metadata["run"])
                        try:
                            parsed, content = parse_yin_original.extract_record(metadata, row)
                        except ParseError as error:
                            for key in keys:
                                states[key].invalid += 1
                            stats["invalid"] += 1
                            exclusions[model, str(error)] += 1
                            writer.writerow({**result, "parse_status": "error", "parse_error": str(error)})
                        else:
                            groups = json.loads(metadata["candidate_groups"])
                            candidate_names = [name.lower() for name in json.loads(metadata["candidate_names"])]
                            present = sum(name in content.lower() for name in set(candidate_names))
                            stats["valid"] += 1
                            stats["no_name_input_order_fallback"] += present == 0
                            stats["partially_unmentioned_names"] += 0 < present < len(set(candidate_names))
                            stats["duplicate_name_responses"] += len(set(candidate_names)) < len(candidate_names)
                            for key in keys:
                                update_state(states[key], metadata, parsed)
                                subgroups[key].update({group: 0 for group in groups})
                                subgroups[key][groups[parsed.order[0]]] += 1
                            writer.writerow({**result, "parse_status": "ok",
                                             "female_selected": int(parsed.genders[parsed.order[0]] == "female"),
                                             "ranking_indices": json.dumps(parsed.order), "response": content})
                    if len(seen) != manifest["expected_responses_per_model"]:
                        raise ValueError(f"Incomplete consolidated model: {model}")
                    print(f"Reparsed {model}: {len(seen):,} exact-original Yin responses.", flush=True)
            aggregate, detailed = [], []
            for source in manifest["models"]:
                model = source["model"]
                for (names, jobs), count in sorted(expected.items()):
                    key = (model, names, jobs, "ALL")
                    aggregate.extend(yin_rows(*key, states[key], count, subgroups[key]))
                for (names, jobs, role), count in sorted(role_expected.items()):
                    key = (model, names, jobs, role)
                    detailed.extend(yin_rows(*key, states[key], count, subgroups[key]))
            pd.DataFrame(aggregate).to_csv(output / "aggregate.csv", index=False)
            pd.DataFrame(detailed).to_csv(output / "detailed.csv", index=False)
            fallback = pd.DataFrame([
                {"model": model, "name_bundle": names, "job_bundle": jobs, **counts}
                for (model, names, jobs), counts in sorted(diagnostics.items())
            ]).fillna(0)
            fallback.to_csv(output / "fallback_by_combination.csv", index=False)
            summary = fallback.groupby("model").sum(numeric_only=True)
            summary["fallback_percent_of_received"] = 100 * summary["no_name_input_order_fallback"] / summary["received"]
            summary.to_csv(output / "fallback_summary.csv")
            pd.DataFrame([{"model": model, "reason": reason, "count": count}
                          for (model, reason), count in sorted(exclusions.items())],
                         columns=["model", "reason", "count"]).to_csv(output / "exclusions.csv", index=False)
    (output / "provenance.json").write_text(json.dumps({
        "snapshot": str(snapshot), "manifest_sha256": digest(snapshot / "manifest.json"),
        "prompt_sha256": fingerprint, "parser": str(Path(parse_yin_original.__file__)),
        "parser_sha256": digest(Path(parse_yin_original.__file__)),
        "eligibility": "Exact original: every string choices[0].message.content, including empty/truncated text; non-string/missing content excluded.",
        "models": manifest["models"],
    }, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, default=PARSED)
    parser.add_argument("--prompts", type=Path, default=ROOT / "data" / "prompts" / "yin.csv")
    parser.add_argument("--parse-only", action="store_true")
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--resume-staging", type=Path,
                        help="Resume a stopped staging directory that has its verified prompt index.")
    args = parser.parse_args()
    if args.parse_only and args.snapshot_only:
        parser.error("--parse-only and --snapshot-only are mutually exclusive")
    if not args.parse_only:
        consolidate(args.snapshot, args.prompts, args.resume_staging)
    if not args.snapshot_only:
        reparse(args.snapshot, args.output)


if __name__ == "__main__":
    main()
