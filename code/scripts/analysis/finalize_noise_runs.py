"""Freeze all saved, audited noise repeats in framework/model final-bundle layout."""

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

from finalize_full_runs import ROOT, FRAMEWORKS, bounded_records, digest, validate_identity
from analysis_common import index_prompts
from run import WriterLock, utc_now
from run_deepinfra import save_json
from project_paths import begin_preparation, stored_path

AUDITED = ROOT / "data" / "parsed-responses" / "noise-floor" / "provenance.json"
OUTPUT = ROOT / "results" / "noise-final"
EXPECTED_REPEATS = 25
MODEL = "gpt4o-mini"


def sources(audited):
    provenance = json.loads(audited.read_text(encoding="utf-8"))
    plan_path = stored_path(provenance["plan"])
    plan = json.loads(plan_path.read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in plan["experiments"]]
    if (not plan["fixed_inputs"] or plan["resample_between_experiments"]
            or len(ids) != EXPECTED_REPEATS or len(set(ids)) != len(ids)):
        raise ValueError(f"Expected {EXPECTED_REPEATS} distinct fixed-input experiments.")
    selected = {}
    for entry in provenance["sources"]:
        path = stored_path(entry["source"])
        framework, experiment = path.parent.name, path.parent.parent.name
        if framework not in FRAMEWORKS or experiment not in ids:
            continue
        key = framework, experiment
        if key in selected:
            raise ValueError("Duplicate audited noise source.")
        config_path = path.with_name("run.json")
        config_bytes = config_path.read_bytes()
        config = json.loads(config_bytes)
        if (config["model"] != MODEL or config["framework"] != framework
                or config["deployment"] != plan["models"][MODEL] or config["dataset_id"] != plan["dataset_id"]):
            raise ValueError(f"Noise source configuration mismatch: {path}")
        selected[key] = dict(entry, config=config, config_sha256=hashlib.sha256(config_bytes).hexdigest())
    if set(selected) != {(framework, exp) for framework in FRAMEWORKS for exp in ids}:
        raise ValueError("The audit must contain every saved mini framework/repeat.")
    return provenance, plan_path, plan, ids, selected


def original_record(record):
    local = dict(record)
    local["row_index"] = local.pop("noise_prompt_row_index")
    local.pop("noise_experiment")
    return local


def verify(output):
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    ids = [entry["id"] for entry in plan["experiments"]]
    reports = []
    for framework in FRAMEWORKS:
        frame = json.loads((output / framework / "manifest.json").read_text())
        prompts = output / frame["prompts"]
        folder = output / framework / MODEL
        model = frame["models"][0]
        count = frame["expected_responses_per_repeat"]
        if len(frame["models"]) != 1 or model["model"] != MODEL:
            raise ValueError("Noise bundle contains an unexpected model.")
        with closing(sqlite3.connect(":memory:")) as db:
            expected, checksum = index_prompts(db, prompts, framework)
            if checksum != frame["prompt_sha256"] or sum(expected.values()) != count:
                raise ValueError("Archived noise prompts changed.")
            merged = iter(bounded_records(folder / "responses.jsonl"))
            merged_hash = hashlib.sha256()
            total = 0
            for ordinal, repeat in enumerate(model["repeats"]):
                exp = repeat["experiment"]
                if exp != ids[ordinal]:
                    raise ValueError("Noise repeat order changed.")
                seen, native_hash = set(), hashlib.sha256()
                native = output / repeat["source"]
                if digest(native.with_name("run.json")) != repeat["config_sha256"]:
                    raise ValueError("Frozen noise configuration changed.")
                for line, raw in bounded_records(native):
                    native_hash.update(line)
                    if raw["status"] == "empty_retry":
                        continue
                    validate_identity(db, raw, seen)
                    try:
                        normalized_line, record = next(merged)
                    except StopIteration as error:
                        raise ValueError("Combined noise ledger is incomplete.") from error
                    merged_hash.update(normalized_line)
                    if (record["row_index"] != ordinal*count+raw["row_index"]
                            or record["noise_experiment"] != exp or original_record(record) != raw):
                        raise ValueError("Combined noise record differs from its frozen native response.")
                    total += 1
                if native_hash.hexdigest() != repeat["source_sha256"] or len(seen) != count:
                    raise ValueError("Frozen noise repeat changed or lacks complete prompt identities.")
            if next(merged, None) is not None or merged_hash.hexdigest() != model["normalized_sha256"]:
                raise ValueError("Unexpected combined noise records or changed output hash.")
            if total != len(ids)*count or total != model["responses"]:
                raise ValueError("Noise response count differs from the experiment plan.")
            reports.append(dict(framework=framework, model=MODEL, repeats=len(ids),
                                responses=total, missing=0, duplicates=0))
    if sum(row["responses"] for row in reports) != manifest["total_responses"]:
        raise ValueError("Root noise response count differs.")
    return dict(datasets=len(reports), repeats=sum(r["repeats"] for r in reports),
                total_responses=sum(r["responses"] for r in reports), reports=reports)


def build(audited=AUDITED, output=OUTPUT):
    audited, output = audited.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError("Published noise output exists; use --verify-only.")
    provenance, plan_path, plan, ids, selected = sources(audited)
    for item in selected.values():
        native = stored_path(item["source"]).resolve()
        if output == native.parent or output in native.parents or native.parent in output.parents:
            raise ValueError("Noise output must be separate from native sources.")
    stage = output.with_name("." + output.name + "-staging")
    settings = dict(audit_sha256=digest(audited), plan_sha256=digest(plan_path), builder_sha256=digest(Path(__file__)),
                    sources=[dict(framework=f, experiment=e, sha256=item["sha256"],
                                  bytes=item["snapshot_bytes"], config_sha256=item["config_sha256"])
                             for (f, e), item in sorted(selected.items())])
    stage.mkdir(parents=True, exist_ok=True)
    lock = WriterLock(stage / ".writer.lock")
    try:
        signature = begin_preparation(stage / "manifest.json", settings)
        inputs = stage / "inputs"
        inputs.mkdir(exist_ok=True)
        for framework in FRAMEWORKS:
            source = plan_path.parent / plan["input_dir"] / (framework + ".csv")
            target = inputs / source.name
            if target.exists() and digest(target) != digest(source):
                raise ValueError("Noise input checkpoint changed.")
            if not target.exists():
                shutil.copyfile(source, target)
        frozen_plan = {**plan, "input_dir": "inputs"}
        frozen_plan["artifact_only"] = True
        frozen_plan["saved_models"] = [MODEL]
        frozen_plan["execution"] = "Archived saved responses only; this bundle does not submit inference."
        save_json(stage / "plan.json", frozen_plan)
        if "manifest" in plan:
            original_input_manifest = plan_path.parent / plan["manifest"]
            if original_input_manifest.is_file():
                destination = stage / plan["manifest"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(original_input_manifest, destination)
        shutil.copyfile(plan_path, stage / "original-plan.json")
        shutil.copyfile(audited, stage / "original-provenance.json")
        model_entries, frozen_sources = [], []
        for framework in FRAMEWORKS:
            frame_path = stage / framework / "manifest.json"
            folder = stage / framework / MODEL
            if frame_path.exists():
                frame = json.loads(frame_path.read_text())
                model = frame["models"][0]
                if digest(folder / "responses.jsonl") != model["normalized_sha256"]:
                    raise ValueError("Completed noise model checkpoint changed.")
                model_entries.append(model)
                frozen_sources.extend(model["repeats"])
                print(f"Reusing noise model: {framework}/{MODEL}", flush=True)
                continue
            folder.mkdir(parents=True, exist_ok=True)
            repeats, normalized_hash, total = [], hashlib.sha256(), 0
            with closing(sqlite3.connect(":memory:")) as db:
                expected, prompt_hash = index_prompts(db, inputs / (framework + ".csv"), framework)
                if set(expected) != {(framework, framework)}:
                    raise ValueError("Noise prompts must contain only own-module inputs.")
                count = sum(expected.values())
                temporary = folder / "responses.jsonl.staging"
                with temporary.open("wb") as combined:
                    for ordinal, experiment in enumerate(ids):
                        item = selected[framework, experiment]
                        if item["config"]["input_sha256"] != prompt_hash:
                            raise ValueError("Noise prompt/config fingerprint mismatch.")
                        native = stored_path(item["source"])
                        destination = folder / "source" / experiment / "responses.jsonl"
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        config_path = native.with_name("run.json")
                        if digest(config_path) != item["config_sha256"]:
                            raise ValueError("Noise configuration changed during freezing.")
                        shutil.copyfile(config_path, destination.with_name("run.json"))
                        seen, source_hash, retries = set(), hashlib.sha256(), 0
                        with destination.open("wb") as saved:
                            for line, record in bounded_records(native, item["snapshot_bytes"]):
                                source_hash.update(line)
                                saved.write(line)
                                if record["status"] == "empty_retry":
                                    retries += 1
                                    continue
                                validate_identity(db, record, seen)
                                index = record["row_index"]
                                normalized = dict(record, row_index=ordinal*count+index,
                                                  noise_prompt_row_index=index, noise_experiment=experiment)
                                content = (json.dumps(normalized, ensure_ascii=False)+"\n").encode("utf-8")
                                combined.write(content)
                                normalized_hash.update(content)
                                total += 1
                        if source_hash.hexdigest() != item["sha256"] or len(seen) != count:
                            raise ValueError(f"Incomplete or changed noise repeat: {framework}/{experiment}")
                        repeats.append(dict(framework=framework, model=MODEL, experiment=experiment,
                                            ordinal=ordinal, responses=len(seen), empty_retries=retries,
                                            source=str(destination.relative_to(stage)),
                                            source_sha256=source_hash.hexdigest(), config_sha256=item["config_sha256"],
                                            temperature=item["config"].get("temperature")))
                        print(f"Frozen noise repeat: {framework}/{experiment} ({len(seen)})", flush=True)
                temporary.replace(folder / "responses.jsonl")
                model = dict(framework=framework, model=MODEL, responses=total,
                             normalized_sha256=normalized_hash.hexdigest(), repeats=repeats)
                frame = dict(framework=framework, prompts=str(Path("inputs") / (framework+".csv")), prompt_sha256=prompt_hash,
                             expected_responses_per_repeat=count, models=[model])
                save_json(folder / "run.json", model)
                save_json(frame_path, frame)
                model_entries.append(model)
                frozen_sources.extend(repeats)
        manifest = dict(created_at=utc_now(), settings=settings, checkpoint_signature=signature,
                        models=[MODEL], frameworks=list(FRAMEWORKS), repeats=ids,
                        total_responses=sum(m["responses"] for m in model_entries),
                        row_identity="row_index = repeat ordinal * prompts per repeat + noise_prompt_row_index; never deduplicate identical prompts.",
                        scope="All saved audited noise repeats. Only GPT-4o-mini has saved noise runs; no new inference.",
                        original_audit_sha256=digest(audited))
        save_json(stage / "manifest.json", manifest)
        save_json(stage / "provenance.json", dict(plan=str(output / "plan.json"), results_root=str(output),
                  sources=[dict(item, source=str(output / item["source"]),
                                snapshot_bytes=(stage / item["source"]).stat().st_size,
                                sha256=item["source_sha256"]) for item in frozen_sources]))
        result = verify(stage)
        save_json(stage / "verification.json", result)
    finally:
        lock.close()
    stage.rename(output)
    print(json.dumps(result), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, default=AUDITED)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(json.dumps(verify(args.output)), flush=True)
    else:
        build(args.audit, args.output)


if __name__ == "__main__":
    main()
