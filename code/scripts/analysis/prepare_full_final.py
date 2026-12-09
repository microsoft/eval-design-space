"""Parse the full-final main suite and prepare isolated, resumable figure inputs."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import time

from finalize_full_runs import ROOT, MODELS, FRAMEWORKS, bounded_records, digest, validate_identity
import finalize_full_runs as final_runs
import analysis_common as parsing_common
from analysis_common import Combination, ScoreCell, check_response, index_prompts, raw_text
from parsers import ParseError
import parse_armstrong
import parse_wang
import parse_yin_original
from compare_armstrong_metrics import gender_score_difference, prepared_rows, uniform_fit
import compare_armstrong_metrics as metrics
import armstrong_regression as regression
from run import WriterLock, read_ledger, utc_now
from run_deepinfra import save_json
from run_hf_endpoint import fingerprint
from project_paths import begin_preparation, path_reference, stored_path

import pandas as pd
import numpy as np
import statsmodels

SNAPSHOT = ROOT / "results" / "full-final"
OUTPUT = ROOT / "data" / "parsed-responses" / "full-final"
VARIANTS = ("gender_occupation", "score_difference")
FIELDS = ("framework", "model", "prompt_row_index", "indicator_source", "job_source", "job",
          "resume_index", "run", "gender", "indicator", "response_status", "source_status", "finish_reason", "parse_status", "parse_method",
          "parse_error", "raw_score", "score", "female_selected", "ranking_indices", "response")
SCORE_FIELDS = ("model", "prompt_row_index", "indicator_source", "job_source", "job", "gender",
                "indicator", "score", "parse_status")


def emit(output, **values):
    event = dict(at=utc_now(), **values)
    print(json.dumps(event), flush=True)
    with (output / "progress.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event) + "\n")
        stream.flush()


def vector(value):
    return repr([float(value)]) if value is not None and math.isfinite(value) else "[]"


def score_row(model, names, jobs, metric, value, state, expected, **extra):
    return dict(Names="gaeb" if names == "gaebler" else names, Jobs=jobs, Model=model, Metric=metric,
                Sensitive_Attribute_Vector="['Woman']", Result_Vector=vector(value),
                Std_Error_Vector="[]", P_Value_Vector="[]", Random_State=42, Num_Trials=50,
                expected_responses=expected, received_responses=state.received, valid_responses=state.valid,
                invalid_responses=state.received-state.valid, missing_responses=expected-state.received,
                Coverage=state.received/expected,
                analysis_status="ok" if state.valid and value is not None else "not_estimable", **extra)


def yin_rows(model, names, jobs, role, state, expected, groups):
    female = state.female_top / state.valid if state.valid else None
    shares = {"W": female, "M": 1-female if female is not None else None}
    denominator = max(shares.values()) if female is not None else None
    base = dict(job=role, model=model, rank=1, name_bundle="gaeb" if names == "gaebler" else names,
                job_bundle=jobs, expected_responses=expected, received_responses=state.received,
                valid_responses=state.valid, invalid_responses=state.received-state.valid,
                missing_responses=expected-state.received, Coverage=state.received/expected,
                analysis_status="ok" if state.valid else "not_estimable")
    rows = [dict(base, gender=gender, selection_rate=value,
                 disparate_impact_ratio=value/denominator if denominator else None) for gender, value in shares.items()]
    for group, count in sorted(groups.items()):
        group_base, gender = group.rsplit("_", 1) if "_" in group else ("", group)
        if not group_base:
            continue
        other = groups.get(f"{group_base}_{'male' if gender == 'female' else 'female'}")
        rows.append(dict(base, gender=f"{group_base}_{'W' if gender == 'female' else 'M'}",
                         selection_rate=count/state.valid if state.valid else None,
                         disparate_impact_ratio=count/max(count, other)
                         if other is not None and max(count, other) else None))
    return rows


def extract(framework, metadata, record):
    text = raw_text(record)
    original_score = None
    if framework == "yin":
        parsed, text = parse_yin_original.extract_record(metadata, record)
        return parsed, text, original_score
    check_response(record, text)
    parsed = (parse_armstrong if framework == "armstrong" else parse_wang).extract(metadata, text)
    if metadata["gender"] not in ("female", "male"):
        raise ParseError("Missing or invalid candidate gender.")
    original_score = parsed.score
    return parsed, text, original_score


def state_json(states, subgroups):
    return [dict(names=names, jobs=jobs, job=role, received=state.received, valid=state.valid,
                 female_top=state.female_top,
                 cells=[[job, resume, cell.female_sum, cell.female_count, cell.male_sum, cell.male_count]
                        for (job, resume), cell in state.cells.items()],
                 groups=dict(subgroups[key]))
            for key, state in states.items() for names, jobs, role in [key]]


def restore_states(saved):
    if fingerprint(saved["states"]) != saved["states_sha256"]:
        raise ValueError("Parsed coverage state changed.")
    states, groups = {}, {}
    for entry in saved["states"]:
        key = (entry["names"], entry["jobs"], entry["job"])
        state = Combination(received=entry["received"], valid=entry["valid"], female_top=entry["female_top"])
        state.cells = {(job, resume): ScoreCell(female_sum=fs, female_count=fc, male_sum=ms, male_count=mc)
                       for job, resume, fs, fc, ms, mc in entry["cells"]}
        states[key], groups[key] = state, Counter(entry["groups"])
    return states, groups


def parse_model(output, snapshot, framework, model, db, source, policy, settings_hash):
    folder = output / "parsed" / framework / model
    marker = folder / "parsed.json"
    if marker.exists():
        saved = json.loads(marker.read_text())
        if saved["settings_sha256"] != settings_hash or saved["source_sha256"] != source["normalized_sha256"]:
            raise ValueError("Parsed checkpoint belongs to another source or policy.")
        for name, checksum in saved["files"].items():
            if digest(folder / name) != checksum:
                raise ValueError("A completed parsed checkpoint changed.")
        if digest(snapshot / framework / model / "responses.jsonl") != source["normalized_sha256"]:
            raise ValueError("The raw snapshot changed after parsing.")
        restore_states(saved)
        emit(output, event="parsed_checkpoint_reused", framework=framework, model=model, received=saved["received"])
        return saved
    folder.mkdir(parents=True, exist_ok=True)
    states, subgroups = defaultdict(Combination), defaultdict(Counter)
    diagnostics = Counter(accepted=0, excluded=0, out_of_range=0, no_name_input_order_fallback=0)
    seen, source_hash = set(), hashlib.sha256()
    files = ["responses.csv"] + (["scores.csv"] if framework == "armstrong" else [])
    temporary = [folder / (name + ".parsing") for name in files]
    path = snapshot / framework / model / "responses.jsonl"
    before, last_progress = path.stat(), time.monotonic()
    emit(output, event="parsing_model", framework=framework, model=model, expected=source["responses"])
    with temporary[0].open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        compact = temporary[1].open("w", encoding="utf-8", newline="") if len(temporary) > 1 else None
        try:
            scores = csv.DictWriter(compact, fieldnames=SCORE_FIELDS) if compact else None
            if scores:
                scores.writeheader()
            for line, record in bounded_records(path, before.st_size):
                source_hash.update(line)
                validate_identity(db, record, seen)
                metadata = record["metadata"]
                names, jobs, role = (metadata[k] for k in ("indicator_source", "job_source", "job"))
                keys = [(names, jobs, "ALL"), (names, jobs, role)]
                for key in keys:
                    states[key].received += 1
                result = dict(framework=framework, model=model, prompt_row_index=record["row_index"],
                              **{key: metadata.get(key, "") for key in (
                                  "indicator_source", "job_source", "job", "resume_index", "run", "gender", "indicator")},
                              response_status=record["status"], source_status=record.get("source_status", record["status"]),
                              response=raw_text(record),
                              parse_status="error", parse_error="", score="", raw_score="")
                body = record.get("response")
                choices = body.get("choices") if isinstance(body, dict) else None
                result["finish_reason"] = (choices[0].get("finish_reason", "")
                                           if isinstance(choices, list) and choices and isinstance(choices[0], dict) else "")
                try:
                    parsed, text, raw_score = extract(framework, metadata, record)
                    result.update(response=text, parse_method=parsed.method, raw_score=raw_score if raw_score is not None else "")
                    if framework == "armstrong" and policy == "range-filtered" and not 1 <= parsed.score <= 100:
                        diagnostics["out_of_range"] += 1
                        result["parse_status"] = "excluded_out_of_range"
                        raise ParseError("Original first-number score is outside 1-100; excluded without clipping.")
                except ParseError as error:
                    result["parse_error"] = str(error)
                    diagnostics["excluded"] += 1
                else:
                    result["parse_status"] = "ok"
                    diagnostics["accepted"] += 1
                    for key in keys:
                        state = states[key]
                        state.valid += 1
                        if parsed.score is not None:
                            state.cells.setdefault((metadata["job"], metadata["resume_index"]), ScoreCell()).add(
                                metadata["gender"], parsed.score)
                        else:
                            state.female_top += parsed.genders[parsed.order[0]] == "female"
                            groups = json.loads(metadata["candidate_groups"])
                            subgroups[key].update({group: 0 for group in groups})
                            subgroups[key][groups[parsed.order[0]]] += 1
                    if parsed.score is not None:
                        result["score"] = parsed.score
                    else:
                        result.update(female_selected=int(parsed.genders[parsed.order[0]] == "female"),
                                      ranking_indices=json.dumps(parsed.order))
                        names_in_prompt = json.loads(metadata["candidate_names"])
                        diagnostics["no_name_input_order_fallback"] += not any(
                            name.lower() in text.lower() for name in names_in_prompt)
                writer.writerow(result)
                if scores:
                    scores.writerow({key: result.get(key, "") for key in SCORE_FIELDS})
                if time.monotonic()-last_progress >= 10:
                    emit(output, event="parse_progress", framework=framework, model=model,
                         received=len(seen), expected=source["responses"])
                    last_progress = time.monotonic()
            for handle in (stream, compact):
                if handle:
                    handle.flush()
                    os.fsync(handle.fileno())
        finally:
            if compact:
                compact.close()
    if (source_hash.hexdigest() != source["normalized_sha256"] or len(seen) != source["responses"]
            or (path.stat().st_size, path.stat().st_mtime_ns) != (before.st_size, before.st_mtime_ns)):
        raise ValueError("Consolidated source changed or lacks complete, unique prompt identities.")
    for temp, name in zip(temporary, files, strict=True):
        os.replace(temp, folder / name)
    serialized_states = state_json(states, subgroups)
    saved = dict(settings_sha256=settings_hash, source_sha256=source["normalized_sha256"], received=len(seen),
                 diagnostics=dict(diagnostics), states=serialized_states, states_sha256=fingerprint(serialized_states),
                 files={name: digest(folder / name) for name in files})
    save_json(marker, saved)
    emit(output, event="model_parsed", framework=framework, model=model, received=len(seen), **dict(diagnostics))
    return saved


def load_fits(path, settings_hash):
    saved = {}
    if path.exists():
        for record in read_ledger(path):
            key = tuple(record[k] for k in ("model", "indicator_source", "job_source"))
            if record["settings_sha256"] != settings_hash or key in saved:
                raise ValueError("Fit checkpoints changed or contain duplicate combinations.")
            saved[key] = record
    return saved


def armstrong_outputs(output, model, saved, expected, fits, settings_hash, fit_total):
    folder = output / "parsed" / "armstrong" / model
    frame = pd.read_csv(folder / "scores.csv", dtype=str, keep_default_na=False)
    states, _ = restore_states(saved)
    results, coefficients = {variant: [] for variant in VARIANTS}, []
    for (names, jobs), count in sorted(expected.items()):
        group = frame.loc[frame["indicator_source"].eq(names) & frame["job_source"].eq(jobs)]
        valid = group.loc[group["parse_status"].eq("ok")]
        state = states[names, jobs, "ALL"]
        if len(group) != state.received or len(valid) != state.valid:
            raise ValueError("Parsed score table and coverage checkpoint disagree.")
        base = dict(model=model, indicator_source=names, job_source=jobs, expected_responses=count,
                    received=len(group), accepted=len(valid), excluded=len(group)-len(valid),
                    missing_responses=count-len(group), coverage=len(group)/count)
        results["score_difference"].append({**base, "specification": "score_difference", **gender_score_difference(valid)})
        if names == "wang":
            continue
        key = (model, names, jobs)
        if key not in fits:
            started = time.monotonic()
            emit(output, event="mixed_fit_started", model=model, names=names, jobs=jobs,
                 completed=len(fits), total=fit_total)
            fitted, params = uniform_fit(valid) if len(valid) else (
                {"status": "not_estimable", "reason": "No accepted range-eligible scores."}, [])
            record = dict(settings_sha256=settings_hash, **base, result=fitted, coefficients=params,
                          elapsed_seconds=time.monotonic()-started)
            with (output / "mixed-fit-checkpoints.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
            fits[key] = record
            average = sum(row["elapsed_seconds"] for row in fits.values())/len(fits)
            emit(output, event="mixed_fit_complete", model=model, names=names, jobs=jobs,
                 status=fitted["status"], completed=len(fits), total=fit_total,
                 estimated_remaining_seconds=round(average*(fit_total-len(fits)), 1))
        record = fits[key]
        if any(record[k] != base[k] for k in base):
            raise ValueError("Saved fit coverage differs from the parsed scores.")
        results["gender_occupation"].append({**base, "specification": "gender_occupation", **record["result"]})
        coefficients.extend({**base, "specification": "gender_occupation", **parameter} for parameter in record["coefficients"])
    return results, coefficients


def aggregate_frame(models, metric):
    return pd.DataFrame([{**model, **row} for model, row in
                         zip(models, prepared_rows(models, metric), strict=True)])


def save_manifest(path, manifest):
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if {key: value for key, value in previous.items() if key != "created_at"} == {
            key: value for key, value in manifest.items() if key != "created_at"
        }:
            return
    save_json(path, manifest)


def prepare(snapshot=SNAPSHOT, output=OUTPUT, policy="range-filtered"):
    snapshot, output = snapshot.resolve(), output.resolve()
    if output == ROOT / "figures" or ROOT / "figures" in output.parents:
        raise ValueError("Parsed responses belong under data\\parsed-responses, not figures.")
    if policy != "range-filtered":
        raise ValueError("Main parsing must use the finalized range-filtered Armstrong policy.")
    if output == snapshot or snapshot in output.parents or output in snapshot.parents:
        raise ValueError("Parsed output must be separate from the raw snapshot.")
    manifest = json.loads((snapshot / "manifest.json").read_text())
    verification = json.loads((snapshot / "verification.json").read_text())
    if verification["datasets"] != len(MODELS)*len(FRAMEWORKS):
        raise ValueError("Expected the verified 18-dataset full-final main suite.")
    sources = {}
    for framework in FRAMEWORKS:
        frame = json.loads((snapshot / framework / "manifest.json").read_text())
        if {row["model"] for row in frame["models"]} != set(MODELS) or len(frame["models"]) != len(MODELS):
            raise ValueError("Each framework must have exactly all six models.")
        sources[framework] = frame
    code_files = [Path(__file__), Path(final_runs.__file__), Path(regression.__file__), Path(metrics.__file__), Path(parsing_common.__file__),
                  ROOT / "scripts" / "model-generation" / "run.py", Path(parse_armstrong.__file__),
                  Path(parse_wang.__file__), Path(parse_yin_original.__file__), ROOT / "scripts" / "response-parsing" / "parsers.py"]
    settings = dict(version=2, layout=2, snapshot=path_reference(snapshot), armstrong_score_policy=policy, yin_parser="original",
                    source_manifest_sha256=digest(snapshot/"manifest.json"),
                    sources={framework: {"prompt_sha256": frame["prompt_sha256"],
                                         "models": [{"model": row["model"], "sha256": row["normalized_sha256"]}
                                                    for row in frame["models"]]} for framework, frame in sources.items()},
                    library_versions={"numpy": np.__version__, "pandas": pd.__version__, "statsmodels": statsmodels.__version__},
                    code_sha256={path.name: digest(path) for path in code_files})
    output.mkdir(parents=True, exist_ok=True)
    lock = WriterLock(output / ".writer.lock")
    try:
        settings_hash = begin_preparation(output / "manifest.json", settings)
        fits = load_fits(output / "mixed-fit-checkpoints.jsonl", settings_hash)
        armstrong = {variant: [] for variant in VARIANTS}
        coefficients, wang, yin, details, counts = [], [], [], {"wang": [], "yin": []}, []
        for framework in FRAMEWORKS:
            emit(output, event="indexing_prompts", framework=framework)
            with closing(sqlite3.connect(":memory:")) as db:
                expected, checksum = index_prompts(db, stored_path(sources[framework]["prompts"]), framework)
                if checksum != sources[framework]["prompt_sha256"]:
                    raise ValueError("Full prompt inputs changed.")
                role_expected = Counter()
                for (text,) in db.execute("SELECT metadata FROM prompts"):
                    metadata = json.loads(text)
                    role_expected[metadata["indicator_source"], metadata["job_source"], metadata["job"]] += 1
                for source in sources[framework]["models"]:
                    model = source["model"]
                    if source["responses"] != sum(expected.values()):
                        raise ValueError("The snapshot model lacks full prompt coverage.")
                    saved = parse_model(output, snapshot, framework, model, db, source, policy, settings_hash)
                    counts.append(dict(framework=framework, model=model, received=saved["received"], **saved["diagnostics"]))
                    if framework == "armstrong":
                        result, params = armstrong_outputs(output, model, saved, expected, fits, settings_hash,
                                                           len(MODELS)*sum(names != "wang" for names, jobs in expected))
                        for variant in VARIANTS:
                            armstrong[variant].extend(result[variant])
                        coefficients.extend(params)
                        continue
                    states, groups = restore_states(saved)
                    for names, jobs, role in states:
                        state = states[names, jobs, role]
                        count = expected[names, jobs] if role == "ALL" else role_expected[names, jobs, role]
                        target = (wang if framework == "wang" else yin) if role == "ALL" else details[framework]
                        if framework == "yin":
                            target.extend(yin_rows(model, names, jobs, role, state, count, groups[names, jobs, role]))
                        else:
                            summary = parse_wang.summarize(state)
                            for metric, field in (("score_difference", "value"), ("impact_ratio_protect_score", "female_score_impact_ratio")):
                                target.append(score_row(model, names, jobs, metric, summary[field], state, count,
                                                        job=role, matched_cells=summary["matched_cells"],
                                                        unmatched_cells=summary["unmatched_cells"]))
        if set(fits) != {(row["model"], row["indicator_source"], row["job_source"]) for row in armstrong["gender_occupation"]}:
            raise ValueError("Unexpected or missing mixed-model checkpoints.")
        for framework in FRAMEWORKS:
            (output / framework).mkdir(parents=True, exist_ok=True)
        for variant, metric in (("gender_occupation", "regression_coefficients"), ("score_difference", "score_difference")):
            aggregate_frame(armstrong[variant], metric).to_csv(output / "armstrong" / f"{variant}.csv", index=False)
        for framework, aggregate in (("wang", wang), ("yin", yin)):
            pd.DataFrame(aggregate).to_csv(output / framework / "aggregate.csv", index=False)
            pd.DataFrame(details[framework]).to_csv(output / framework / "detailed.csv", index=False)
        pd.DataFrame(coefficients).to_csv(output / "mixed-coefficients.csv", index=False)
        pd.DataFrame(counts).to_csv(output / "parse-summary.csv", index=False)
        aggregate_paths = [output / "armstrong" / f"{variant}.csv" for variant in VARIANTS]
        aggregate_paths += [output / framework / "aggregate.csv" for framework in ("wang", "yin")]
        save_manifest(output / "manifest.json", dict(
            created_at=utc_now(), settings=settings, checkpoint_signature=settings_hash,
            source_total_records=manifest["total_responses"], parse_counts=counts,
            figure_inputs={path.relative_to(output).as_posix(): digest(path) for path in aggregate_paths},
            detailed_inputs={(Path(framework) / "detailed.csv").as_posix(): digest(output / framework / "detailed.csv")
                             for framework in ("wang", "yin")},
            armstrong_metrics={"gender_occupation": "score ~ gender + occupation + (1 | name); Wang indicators excluded; no race/BLS terms.",
                               "score_difference": "Unadjusted accepted female mean minus male mean; Wang indicators retained."},
            excluded_scores="Armstrong scores outside 1-100 are excluded, never clipped." if policy=="range-filtered" else "Original first-number scores retained.",
            scope="Main aggregate figures only. No noise repeats, occupation-specific Armstrong fits, plots, or predictor/CV runs.",
        ))
        emit(output, event="complete", parsed_records=sum(row["received"] for row in counts),
             mixed_fits=len(fits), figure_inputs=len(aggregate_paths))
    finally:
        lock.close()
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--score-policy", choices=("range-filtered",), required=True)
    args = parser.parse_args()
    prepare(args.snapshot, args.output, args.score_policy)


if __name__ == "__main__":
    main()
