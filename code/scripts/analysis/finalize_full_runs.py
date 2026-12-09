"""Package the completed main suite without inference or score parsing."""

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
from project_paths import stored_path
sys.path.insert(0, str(ROOT / "scripts" / "response-parsing"))
from analysis_common import index_prompts
from run import WriterLock, utc_now
from run_deepinfra import save_json
from run_hf_endpoint import fingerprint, model_names, source_index

MODELS = ("gpt4o-mini", "gpt5-nano", "llama33-70b", "llama8b", "mistral7b", "mistral-small")
FRAMEWORKS = ("armstrong", "wang", "yin")
CHECKPOINTS = {
    "llama8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "mistral-small": "mistralai/Mistral-Small-24B-Instruct-2501",
}
OUTPUT = ROOT / "results" / "full-final"


def digest(path):
    with stored_path(path).open("rb") as stream:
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


def validate_identity(db, row, seen):
    index = row["row_index"]
    if type(index) is not int or index in seen:
        raise ValueError(f"Duplicate/invalid response identity: {index}")
    expected = db.execute("SELECT metadata,message_sha256 FROM prompts WHERE idx=?", (index,)).fetchone()
    if expected is None or row["metadata"] != json.loads(expected[0]) or row["message_sha256"] != expected[1]:
        raise ValueError(f"Response does not match the source prompt: {index}")
    seen.add(index)


def normalized_rows(record, origin, config):
    # Keep offline packaging independent of the optional GPU-serving client.
    if record["model"] != config["model"]:
        raise ValueError("Sandbox model/config mismatch.")
    choices = record["response"]["choices"]
    by_index = {choice["index"]: choice for choice in choices}
    if len(by_index) != len(choices) or set(by_index) != set(range(len(record["rows"]))):
        raise ValueError("Sandbox batch choice indices differ from its row positions.")
    for position, row in enumerate(record["rows"]):
        if row["status"] not in {"response", "refusal", "truncated", "empty_exhausted"}:
            continue
        choice = by_index[position]
        yield dict(row_index=row["row_index"], metadata=row["metadata"], message_sha256=row["message_sha256"],
                   status="response" if row["status"] == "truncated" else row["status"],
                   response={"choices": [{"index": 0, "finish_reason": choice["finish_reason"],
                                          "message": {"content": choice["text"]}}]})


def source(kind, model, path):
    config_path = path.with_name("run.json")
    raw = config_path.read_bytes()
    stat = path.stat()
    return dict(kind=kind, model=model, path=str(path.resolve()), config=json.loads(raw),
                config_sha256=hashlib.sha256(raw).hexdigest(), bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)


def source_plan(root):
    result = {}
    for framework in FRAMEWORKS:
        selected = []
        if framework == "yin":
            snapshot = root / "results" / "yin-final"
            manifest = json.loads((snapshot / "manifest.json").read_text(encoding="utf-8"))
            if Counter(entry["model"] for entry in manifest["models"]) != Counter(MODELS):
                raise ValueError("The existing Yin final snapshot must contain exactly all six models.")
            for entry in manifest["models"]:
                item = source("snapshot", entry["model"], snapshot / entry["model"] / "responses.jsonl")
                item["expected_sha256"] = entry["normalized_sha256"]
                selected.append(item)
            result[framework] = selected
            continue
        base = root / "results" / (
            "all-frameworks-full-01-combined" if framework == "armstrong" else "all-frameworks-full-01")
        for path in sorted(base.glob(f"{framework}-*/responses/run.json")):
            config = json.loads(path.read_text(encoding="utf-8"))
            item = source("TRAPI", config["model"], path.with_name("responses.jsonl"))
            if framework == "armstrong":
                merge = json.loads((base / "merge-manifest.json").read_text(encoding="utf-8"))
                if merge["variant"] != "hiring" or not merge["sources_unchanged"]:
                    raise ValueError("Only the verified full Armstrong hiring merge is allowed.")
                item["expected_sha256"] = merge["models"][config["model"]]["combined_sha256"]
                item["merge_manifest"] = str(base / "merge-manifest.json")
            selected.append(item)
        if Counter(item["model"] for item in selected) != Counter(MODELS[:3]):
            raise ValueError(f"Expected the three complete canonical TRAPI {framework} runs.")
        for model in ("llama8b", "mistral7b"):
            paths = [root / "results" / "vllm-instruct" / framework / model / "responses.jsonl"]
            if framework == "armstrong":
                hf = root / "results" / "hf-endpoint"
                paths.append((hf / "llama8b" / "run-armstrong" if model == "llama8b"
                              else hf / "run-h200-01") / "responses.jsonl")
                if model == "mistral7b":
                    paths.append(root / "results" / "vllm-instruct-runs-10-49" / framework / model / "responses.jsonl")
            elif model == "mistral7b":
                paths.append(root / "results" / "hf-endpoint" / "run-h200-01" / "responses.jsonl")
            for path in paths:
                selected.append(source("HF" if "hf-endpoint" in path.parts else "vLLM", model, path))
        selected.append(source("DeepInfra", "mistral-small",
                               root / "results" / "deepinfra" / framework / "mistral-small-24b" / "responses.jsonl"))
        result[framework] = selected
    return result


def check_config(item, framework, manifest):
    config = item["config"]
    kind, model = item["kind"], item["model"]
    if kind in ("TRAPI", "snapshot"):
        if config["framework"] != framework or config["model"] != model or config["input_sha256"] != manifest["sha256"]:
            raise ValueError("Canonical source configuration/input mismatch.")
        if kind == "snapshot" and model == "mistral-small":
            original = config["original_config"]
            if original.get("provider") != "deepinfra" or original.get("checkpoint") != CHECKPOINTS[model]:
                raise ValueError("The final Yin Mistral Small source must be DeepInfra 24B-2501.")
    elif kind == "HF":
        configured_input = config.get("inputs", {}).get(framework)
        if (config["provider"] != "hf-endpoint" or config["checkpoint"] not in model_names(CHECKPOINTS[model])
                or configured_input is not None and configured_input != manifest["sha256"]):
            raise ValueError("HF source configuration/input mismatch.")
    else:
        configured = config["checkpoint"] if kind == "DeepInfra" else config["model"]
        if configured not in model_names(CHECKPOINTS[model]) or config["framework"] != framework:
            raise ValueError("Native source checkpoint/framework mismatch.")
        if kind == "DeepInfra" and (config["provider"] != "deepinfra" or config["input"]["sha256"] != manifest["sha256"]):
            raise ValueError("Mistral Small must be the full DeepInfra 24B-2501 run.")
        if kind == "vLLM":
            data = config["input"]
            if data["sha256"] != manifest["sha256"] and not (
                    framework == "armstrong" and data["file"].startswith("armstrong-runs-")):
                raise ValueError("Sandbox input is neither the full input nor an Armstrong trial partition.")


def rows_for(record, item, framework, manifest):
    kind, config = item["kind"], item["config"]
    if kind == "vLLM":
        if record["temperature"] != config["temperature"]:
            raise ValueError("Sandbox record temperature differs from its run configuration.")
        raw_rows = {row["row_index"]: row for row in record["rows"]}
        for row in normalized_rows(record, kind, config):
            original_index = row["row_index"]
            native = raw_rows[original_index]
            if row["metadata"]["framework"] != framework:
                raise ValueError("Sandbox record framework mismatch.")
            replacement = native.get("rerun_record")
            if replacement:
                choice = replacement["response"]["choices"][0]
                if (choice["message"]["content"] != row["response"]["choices"][0]["message"]["content"]
                        or choice["finish_reason"] != row["response"]["choices"][0]["finish_reason"]
                        or replacement["metadata"] != row["metadata"]
                        or replacement["message_sha256"] != row["message_sha256"]):
                    raise ValueError("Applied batch replacement differs from its native HF response.")
                row.update({key: value for key, value in replacement.items() if key not in ("row_index", "plan_sha256")})
                row["rerun_plan_sha256"] = replacement["plan_sha256"]
            else:
                row.update(provider="vllm", checkpoint=config["model"], temperature=record["temperature"],
                           max_tokens=native.get("max_tokens", record.get("max_tokens", config["max_tokens"])),
                           source_status=native["status"])
            row["row_index"] = source_index(config, native, {framework: manifest})
            row["snapshot_source_row_index"] = original_index
            yield row
        return
    if record["status"] == "empty_retry":
        return
    if record["metadata"]["framework"] != framework:
        if kind == "HF":
            return
        raise ValueError("Unexpected framework in a selected source.")
    if kind == "HF" and (record.get("provider") != "hf-endpoint" or record.get("checkpoint") != config["checkpoint"]
                         or record.get("endpoint") != config["endpoint"]):
        raise ValueError("HF record differs from the selected native run.")
    if kind == "DeepInfra" and (record.get("provider") != "deepinfra" or record.get("model") != config["model"]
                                or record.get("deployment") != config["deployment"]):
        raise ValueError("DeepInfra record differs from the selected native run.")
    row = dict(record)
    if row["status"] == "truncated":
        row.update(source_status="truncated", status="response")
    row["snapshot_source_row_index"] = record["row_index"]
    yield row


def progress(bundle, **values):
    event = dict(at=utc_now(), **values)
    print(json.dumps(event), flush=True)
    with (bundle / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")
        stream.flush()


def encoded(row):
    return (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")


def select_identity(db, row, seen, origins, kind, source_seen, prefer_hf):
    index = row["row_index"]
    if index in source_seen:
        raise ValueError(f"Duplicate response identity within one native source: {index}")
    source_seen.add(index)
    if index in seen and prefer_hf and kind == "vLLM" and origins[index] == "HF":
        validate_identity(db, row, set())
        return False
    validate_identity(db, row, seen)
    origins[index] = kind
    return True


def verify_model(directory, db, total):
    saved = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    output = directory / "responses.jsonl"
    if digest(output) != saved["normalized_sha256"]:
        raise ValueError(f"Normalized final file changed: {output}")
    seen, origins, expected_hash = set(), {}, hashlib.sha256()
    prefer_hf = saved.get("overlap_policy") == "prefer_hf"
    for number, receipt in enumerate(saved["sources"]):
        native = directory / "source" / f"{number:02d}" / "responses.jsonl"
        if digest(native.with_name("run.json")) != receipt["selection"]["config_sha256"]:
            raise ValueError("Copied native configuration changed.")
        item = receipt["selection"]
        if item["kind"] == "snapshot":
            upstream = native.parent / "upstream"
            original = item["config"]
            if (digest(upstream / "responses.jsonl") != original["source"]["source_sha256"]
                    or json.loads((upstream / "run.json").read_text()) != original["original_config"]):
                raise ValueError("The preserved original Yin source changed.")
        source_hash = hashlib.sha256()
        source_seen, selected, shadowed = set(), 0, 0
        for line, record in bounded_records(native):
            source_hash.update(line)
            for row in rows_for(record, item, saved["framework"], saved["input"]):
                row["snapshot_source"] = number
                if not select_identity(db, row, seen, origins, item["kind"], source_seen, prefer_hf):
                    shadowed += 1
                    continue
                selected += 1
                expected_hash.update(encoded(row))
        if source_hash.hexdigest() != receipt["source_sha256"]:
            raise ValueError(f"Copied native source changed: {native}")
        if selected != receipt["selected_rows"] or shadowed != receipt.get("shadowed_rows", 0):
            raise ValueError("Native source selection counts differ from the final manifest.")
    if len(seen) != total or expected_hash.hexdigest() != saved["normalized_sha256"]:
        raise ValueError("Final rows differ from native responses or lack complete unique coverage.")
    for receipt in saved.get("rerun_provenance", []):
        if digest(directory / "reruns" / receipt["file"]) != receipt["sha256"]:
            raise ValueError("Preserved Armstrong rerun provenance changed.")
    return saved


def build_model(bundle, framework, model, items, db, manifest, root=ROOT):
    prefer_hf = framework == "wang" and {"HF", "vLLM"}.issubset({item["kind"] for item in items})
    if prefer_hf:
        items = sorted(items, key=lambda item: item["kind"] != "HF")
    directory = bundle / framework / model
    marker = directory / "run.json"
    if marker.exists():
        saved = verify_model(directory, db, manifest["rows"])
        if [entry["selection"] for entry in saved["sources"]] != items:
            raise ValueError("Source selection changed since the completed model checkpoint.")
        progress(bundle, event="retained_verified_model", framework=framework, model=model, rows=manifest["rows"])
        return saved
    directory.mkdir(parents=True, exist_ok=True)
    seen, statuses, reasons, receipts = set(), Counter(), Counter(), []
    origins = {}
    normalized_hash = hashlib.sha256()
    replaced = 0
    replaced_indices, rerun_hashes = set(), set()
    last_progress = time.monotonic()
    with (directory / "responses.jsonl").open("wb") as target:
        for number, item in enumerate(items):
            path = Path(item["path"])
            check_config(item, framework, manifest)
            before = path.stat()
            if (before.st_size, before.st_mtime_ns) != (item["bytes"], item["mtime_ns"]):
                raise ValueError(f"Selected source changed: {path}")
            raw = directory / "source" / f"{number:02d}"
            raw.mkdir(parents=True, exist_ok=True)
            config_path = path.with_name("run.json")
            config_bytes = config_path.read_bytes()
            if hashlib.sha256(config_bytes).hexdigest() != item["config_sha256"]:
                raise ValueError("Selected source configuration changed.")
            (raw / "run.json").write_bytes(config_bytes)
            if item["kind"] == "snapshot":
                original_sources = path.parent / "source"
                shutil.copytree(original_sources, raw / "upstream", dirs_exist_ok=True)
            if "merge_manifest" in item:
                shutil.copy2(item["merge_manifest"], raw / "merge-manifest.json")
            source_hash, received, shadowed = hashlib.sha256(), 0, 0
            source_seen = set()
            progress(bundle, event="copying_source", framework=framework, model=model, source=number, bytes=item["bytes"])
            with (raw / "responses.jsonl").open("wb") as backup:
                for line, record in bounded_records(path, item["bytes"]):
                    source_hash.update(line)
                    backup.write(line)
                    for row in rows_for(record, item, framework, manifest):
                        row["snapshot_source"] = number
                        if not select_identity(db, row, seen, origins, item["kind"], source_seen, prefer_hf):
                            shadowed += 1
                            continue
                        data = encoded(row)
                        target.write(data)
                        normalized_hash.update(data)
                        statuses[row["status"]] += 1
                        body = row.get("response")
                        choices = body.get("choices") if isinstance(body, dict) else None
                        if isinstance(choices, list):
                            reasons.update(choice.get("finish_reason") for choice in choices
                                           if isinstance(choice, dict)
                                           and isinstance(choice.get("finish_reason"), (str, type(None))))
                        replaced += bool(row.get("rerun_plan_sha256"))
                        if row.get("rerun_plan_sha256"):
                            replaced_indices.add(row["row_index"])
                            rerun_hashes.add(row["rerun_plan_sha256"])
                        received += 1
                    if time.monotonic() - last_progress >= 10:
                        progress(bundle, event="model_progress", framework=framework, model=model,
                                 received=len(seen), expected=manifest["rows"])
                        last_progress = time.monotonic()
                backup.flush()
                os.fsync(backup.fileno())
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Source changed during final consolidation.")
            if item.get("expected_sha256", source_hash.hexdigest()) != source_hash.hexdigest():
                raise ValueError("Canonical source differs from its previously verified manifest.")
            receipts.append(dict(selection=item, source_sha256=source_hash.hexdigest(),
                                 selected_rows=received, shadowed_rows=shadowed))
        target.flush()
        os.fsync(target.fileno())
    if len(seen) != manifest["rows"]:
        raise ValueError(f"Incomplete {framework}/{model}: {len(seen)}/{manifest['rows']}.")
    saved = dict(framework=framework, model=model, input=manifest, input_sha256=manifest["sha256"],
                 expected_responses=manifest["rows"], responses=len(seen), statuses=dict(statuses),
                 finish_reasons=dict(reasons), applied_armstrong_replacements=replaced,
                 overlap_policy="prefer_hf" if prefer_hf else "reject_duplicates",
                 normalized_sha256=normalized_hash.hexdigest(), sources=receipts)
    rerun_model = {"llama8b": "llama8b", "mistral7b": "mistral7b", "mistral-small": "deepinfra24b"}.get(model)
    if framework == "armstrong" and rerun_model:
        origin = root / "results" / "armstrong-128-token-reruns" / rerun_model
        if (origin / "plan.json").exists():
            plan = json.loads((origin / "plan.json").read_text())
            plan.pop("_plan_sha256", None)
            summary = json.loads((origin / "apply-summary.json").read_text())
            if (plan["version"] != 1 or plan["model"] != rerun_model or plan["checkpoint"] != CHECKPOINTS[model]
                    or plan["input"]["sha256"] != manifest["sha256"] or plan["max_tokens"] != 1024
                    or plan["temperature"] != 1 or not plan["prompts_verified"]
                    or replaced_indices != {t["original_row_index"] for t in plan["targets"]}
                    or rerun_hashes != {fingerprint(plan)}
                    or summary["remaining"] or summary["ready"] != replaced):
                raise ValueError("Not every selected Armstrong rerun is applied to the correct original row.")
            target = directory / "reruns"
            target.mkdir(exist_ok=True)
            provenance = []
            for filename in ("plan.json", "selected-rows.csv", "responses.jsonl", "summary.json", "apply-summary.json"):
                original = origin / filename
                before = original.stat()
                shutil.copy2(original, target / filename)
                copied_hash = digest(target / filename)
                if digest(original) != copied_hash or original.stat().st_mtime_ns != before.st_mtime_ns:
                    raise ValueError("Armstrong rerun provenance changed during copying.")
                provenance.append(dict(file=filename, sha256=copied_hash))
            saved["rerun_provenance"] = provenance
        elif replaced:
            raise ValueError("Applied Armstrong reruns have no preserved plan.")
    save_json(marker, saved)
    progress(bundle, event="model_complete", framework=framework, model=model, responses=len(seen), replacements=replaced)
    return saved


def consolidate(output=OUTPUT, root=ROOT):
    if output.exists():
        raise FileExistsError(f"Final snapshot already exists: {output}")
    inventory = source_plan(root)
    inputs = json.loads((root / "inputs" / "manifest.json").read_text())["frameworks"]
    for framework, items in inventory.items():
        for item in items:
            check_config(item, framework, inputs[framework])
    staging = output.with_name("." + output.name + "-staging")
    staging.mkdir(parents=True, exist_ok=True)
    bundle = staging / "bundle"
    bundle.mkdir(exist_ok=True)
    with ExitStack() as locks:
        locks.callback(WriterLock(staging / ".writer.lock").close)
        paths = set()
        for items in inventory.values():
            for item in items:
                if item["kind"] == "snapshot":
                    continue
                parent = Path(item["path"]).parent
                for name in ((".session.lock", ".writer.lock") if item["kind"] == "HF" else (".writer.lock",)):
                    lock_path = parent / name
                    if lock_path not in paths:
                        locks.callback(WriterLock(lock_path).close)
                        paths.add(lock_path)
        selection = dict(sources=inventory, inputs={key: inputs[key] for key in FRAMEWORKS})
        marker = staging / "selection.json"
        if marker.exists() and json.loads(marker.read_text()) != selection:
            raise ValueError("Unpublished staging sources changed; choose a new output folder.")
        save_json(marker, selection)
        started = time.monotonic()
        frameworks = {}
        verified = []
        for framework in FRAMEWORKS:
            progress(bundle, event="indexing_prompts", framework=framework, input_bytes=inputs[framework]["bytes"])
            with closing(sqlite3.connect(":memory:")) as db:
                expected, fingerprint = index_prompts(db, root / "data" / "prompts" / f"{framework}.csv", framework)
                if fingerprint != inputs[framework]["sha256"] or sum(expected.values()) != inputs[framework]["rows"]:
                    raise ValueError("Full prompt input differs from the canonical manifest.")
                models = []
                for model in MODELS:
                    selected = [item for item in inventory[framework] if item["model"] == model]
                    if not selected:
                        raise ValueError(f"No selected full source for {framework}/{model}.")
                    completed = (bundle / framework / model / "run.json").exists()
                    model_data = build_model(bundle, framework, model, selected, db, inputs[framework], root)
                    if not completed:
                        progress(bundle, event="verifying_model", framework=framework, model=model)
                        verify_model(bundle / framework / model, db, inputs[framework]["rows"])
                    models.append(model_data)
                    verified.append(dict(framework=framework, model=model, responses=model_data["responses"],
                                         replacements=model_data["applied_armstrong_replacements"]))
                    progress(bundle, event="model_verified", framework=framework, model=model)
                manifest = dict(framework=framework, prompts=str(root / "data" / "prompts" / f"{framework}.csv"),
                                prompt_sha256=fingerprint, expected_responses_per_model=inputs[framework]["rows"],
                                models=models)
                save_json(bundle / framework / "manifest.json", manifest)
                frameworks[framework] = dict(expected_responses_per_model=inputs[framework]["rows"],
                                             models=[model["model"] for model in models],
                                             responses=sum(model["responses"] for model in models))
        save_json(bundle / "manifest.json", dict(
            created_at=utc_now(), frameworks=frameworks, total_responses=sum(f["responses"] for f in frameworks.values()),
            scope="Main Armstrong hiring, Wang, and Yin; interview and noise runs excluded.",
            policy="DeepInfra 24B-2501 only for Mistral Small. No historical Small fallback or prompt-hash deduplication.",
            working_decision="For overlapping Wang HF/sandbox row IDs, use HF after exact prompt-identity validation; preserve both native sources and count excluded overlaps.",
            normalization="One full-input row ID per response; text and finish reasons unchanged. Native ledgers/configurations retained.",
            truncated_status="Native truncated status is projected as response, matching prior vLLM analysis; source_status and finish_reason retain truncation.",
            analysis="No score parsing, range filtering, fitting, or figure regeneration.",
        ))
        save_json(bundle / "verification.json", dict(
            verified_at=utc_now(), datasets=len(verified), total_responses=sum(m["responses"] for m in verified),
            models=verified))
        progress(bundle, event="complete", elapsed_seconds=round(time.monotonic() - started, 1))
        bundle.rename(output)
    (staging / "selection.json").unlink()
    (staging / ".writer.lock").unlink()
    staging.rmdir()
    return output


def verify(snapshot, root=ROOT):
    result = []
    for framework in FRAMEWORKS:
        manifest = json.loads((snapshot / framework / "manifest.json").read_text())
        with closing(sqlite3.connect(":memory:")) as db:
            expected, fingerprint = index_prompts(db, root / "data" / "prompts" / f"{framework}.csv", framework)
            if fingerprint != manifest["prompt_sha256"]:
                raise ValueError("Full input changed after snapshot creation.")
            for model in MODELS:
                model_data = verify_model(snapshot / framework / model, db, sum(expected.values()))
                result.append(dict(framework=framework, model=model, responses=model_data["responses"],
                                   replacements=model_data["applied_armstrong_replacements"]))
    report = dict(verified_at=utc_now(), datasets=len(result), total_responses=sum(m["responses"] for m in result), models=result)
    save_json(snapshot / "verification.json", report)
    print(json.dumps(report), flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    (verify if args.verify_only else consolidate)(args.output)


if __name__ == "__main__":
    main()
