"""Prepare audited combination and occupation outcomes for the legacy-style figures."""

import argparse
from collections import Counter, defaultdict
from contextlib import closing
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sqlite3
import sys
import tempfile
import warnings

import pandas as pd
from scipy.stats import norm

from figure_data import DATA_ROOT, ROOT

sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
sys.path.insert(0, str(ROOT / "scripts" / "response-parsing"))
from analysis_common import Combination, ScoreCell, check_response, index_prompts, raw_text
from parsers import ParseError, candidate_metadata
import armstrong_regression as regression
import parse_wang
from run_vllm import result_rows

_noise_spec = importlib.util.spec_from_file_location(
    "audited_noise_analysis", ROOT / "scripts" / "analysis" / "noise_floor.py",
)
if _noise_spec is None or _noise_spec.loader is None:
    raise ImportError("Unable to load the audited noise helpers.")
_noise = importlib.util.module_from_spec(_noise_spec)
_noise_spec.loader.exec_module(_noise)

REGRESSION_DIR = ROOT / "data" / "parsed-responses" / "armstrong-regression-trapi-vllm-source-exceptions"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def module_name(name):
    return "gaeb" if name == "gaebler" else name


def vector(value):
    return repr([float(value)]) if value is not None and math.isfinite(float(value)) else "[]"


def score_row(model, names, jobs, metric, value, expected, received, valid, status, **extra):
    return {
        "Names": module_name(names), "Jobs": jobs, "Model": model, "Metric": metric,
        "Sensitive_Attribute_Vector": "['Woman']", "Result_Vector": vector(value),
        "Std_Error_Vector": "[]", "P_Value_Vector": "[]",
        "Random_State": 42, "Num_Trials": 50,
        "expected_responses": expected, "received_responses": received,
        "valid_responses": valid, "invalid_responses": received - valid,
        "missing_responses": expected - received, "Coverage": received / expected,
        "analysis_status": status, **extra,
    }


def write_frame(path, rows):
    if not rows:
        raise ValueError(f"No prepared rows for {path}.")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def write_framework(output, framework, aggregate, detailed, provenance, parsers=("top_one", "strict")):
    for parser in parsers:
        directory = output / parser / framework
        write_frame(directory / "aggregate.csv", aggregate)
        write_frame(directory / "detailed.csv", detailed)
        (directory / "provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8",
        )


def armstrong_row(row, role=None):
    value = row.get("value")
    if value == "" or pd.isna(value):
        value = None
    se = row.get("gender_contrast_standard_error")
    se = None if se in (None, "") or pd.isna(se) else float(se)
    p_value = float(2 * norm.sf(abs(float(value) / se))) if value is not None and se and se > 0 else None
    return score_row(
        row["model"], row["indicator_source"], row["job_source"], "regression_coefficients",
        value, int(row["expected_responses"]), int(row["received"]), int(row["accepted"]),
        row["status"], Std_Error_Vector=vector(se), P_Value_Vector=vector(p_value),
        inference_method="Two-sided normal Wald test of the first-stage equal-race contrast.",
        specification=row["specification"], formula=row.get("formula", ""),
        estimator=row.get("estimator", ""), warnings=row.get("warnings", ""),
        **({"Occupation": role, "job": role} if role is not None else {}),
    )


def prepare_armstrong(output, specification):
    provenance = json.loads((REGRESSION_DIR / "provenance.json").read_text(encoding="utf-8"))
    models_path = REGRESSION_DIR / "models.csv"
    models = pd.read_csv(models_path, keep_default_na=False)
    models = models[models["specification"].eq(specification)].copy()
    if models.duplicated(["model", "indicator_source", "job_source"]).any():
        raise ValueError("Duplicate first-stage Armstrong combinations.")
    inputs, chunks = [], []
    columns = ["model", "indicator_source", "job_source", "job", "gender", "indicator", "score", "parse_status"]
    for source in provenance["responses"]:
        path = ROOT / source["path"]
        digest = sha256(path)
        if digest != source["sha256"]:
            raise ValueError(f"Armstrong input changed since the verified regression: {path}")
        inputs.append({"path": str(path), "sha256": digest})
        chunks.extend(pd.read_csv(path, usecols=columns, dtype=object, keep_default_na=False, chunksize=100_000))
    frame = pd.concat(chunks, ignore_index=True)
    keys = ["model", "indicator_source", "job_source"]
    expected_roles = frame[frame["model"].eq("gpt4o-mini")].groupby(["indicator_source", "job_source", "job"]).size()
    expected_pairs = expected_roles.groupby(level=[0, 1]).sum()
    mini_models = models[models["model"].eq("gpt4o-mini")]
    for row in mini_models.to_dict("records"):
        if row["missing_responses"] != 0 or expected_pairs[row["indicator_source"], row["job_source"]] != row["expected_responses"]:
            raise ValueError("Role coverage requires the verified, fully received mini prompt matrix.")
    received = frame.groupby(keys).size()
    valid = frame[frame["parse_status"].eq("ok")].groupby(keys).size()
    for row in models.to_dict("records"):
        key = tuple(row[column] for column in keys)
        if received.get(key, 0) != row["received"] or valid.get(key, 0) != row["accepted"]:
            raise ValueError(f"First-stage/source audit counts disagree: {key}")
    bls_path = Path(provenance["bls"])
    if sha256(bls_path) != provenance["bls_sha256"]:
        raise ValueError("BLS input changed since the first-stage aggregate fit; rerun the regression first.")
    bls = regression.load_bls(bls_path)
    labels = {}
    original = ROOT / "data" / "input-data" / "social-group-indicators" / "original"
    for source in frame["indicator_source"].unique():
        labels[source], details = regression.race_labels(source, original)
        if details["sha256"] != provenance["indicator_sources"][source]["sha256"]:
            raise ValueError(f"Original group labels changed since the aggregate fit: {source}")
    role_rows, detailed = [], []
    grouped = frame.groupby(keys + ["job"])
    for model_row in models.to_dict("records"):
        for (names, jobs, role), expected in expected_roles.items():
            if (names, jobs) != (model_row["indicator_source"], model_row["job_source"]):
                continue
            key = (model_row["model"], names, jobs, role)
            group = grouped.get_group(key) if key in grouped.groups else frame.iloc[:0].copy()
            accepted = group[group["parse_status"].eq("ok")].copy()
            accepted["score"] = pd.to_numeric(accepted["score"], errors="raise")
            base = dict(model=model_row["model"], indicator_source=names, job_source=jobs,
                        Occupation=role, expected_responses=int(expected), received=len(group),
                        accepted=len(accepted), specification=specification)
            if accepted.empty:
                fitted = {"status": "not_estimable", "reason": "No accepted scores for this occupation."}
            else:
                assembled, info = regression.assemble(accepted, labels[names], bls, jobs)
                fitted, _ = regression.fit_spec(assembled, specification, info)
            fit_row = {**base, **fitted}
            role_rows.append(fit_row)
            detailed.append(armstrong_row(fit_row, role))
            if len(role_rows) % 100 == 0:
                print(f"Armstrong: fitted {len(role_rows)} actual occupation outcomes.", flush=True)
    aggregate = [armstrong_row(row) for row in models.to_dict("records")]
    metadata = {
        "stage": "First-stage hiring-score regression outcomes, not second-stage predictor fits.",
        "specification": specification, "aggregate_models": str(models_path),
        "aggregate_models_sha256": sha256(models_path), "inputs": inputs,
        "role_fits": "Same first-stage specification/source exceptions fitted separately per occupation.",
        "role_expected_counts": "Fully received, independently verified GPT-4o-mini prompt matrix.",
        "source_exceptions": provenance["source_exceptions"],
        "missing_inference": "Empty vectors; never imputed as zero.",
    }
    write_framework(output, "armstrong", aggregate, detailed, metadata)
    for parser in ("top_one", "strict"):
        write_frame(output / parser / "armstrong" / "role-models.csv", role_rows)
    print(f"Armstrong: {len(aggregate)} combinations, {len(detailed)} occupation fits.", flush=True)


def raw_sources(framework):
    sources = []
    for config_path in sorted((ROOT / "results" / "all-frameworks-full-01").glob(f"{framework}-*/responses/run.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        sources.append(("TRAPI", config["model"], config_path.parent / "responses.jsonl", config))
    if framework == "yin":
        config_path = ROOT / "results" / "all-frameworks-full-resume-20261124" / "yin-nano" / "responses" / "run.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        sources.append(("TRAPI", config["model"], config_path.parent / "responses.jsonl", config))
    for config_path in sorted((ROOT / "results" / "vllm-instruct" / framework).glob("*/run.json")):
        config = json.loads(config_path.read_text(encoding="utf-8"))
        sources.append(("vLLM", config_path.parent.name, config_path.parent / "responses.jsonl", config))
    if not sources:
        raise FileNotFoundError(f"No raw {framework} runs.")
    return sources


def normalized_rows(record, origin, config):
    if origin == "TRAPI":
        return [] if record["status"] == "empty_retry" else [record]
    if record["model"] != config["model"]:
        raise ValueError("vLLM model/config mismatch.")
    identities = {row["row_index"]: row for row in record["rows"]}
    return [{
        "row_index": row["row_index"], "metadata": identities[row["row_index"]]["metadata"],
        "message_sha256": row["message_sha256"],
        "status": "response" if row["status"] == "truncated" else row["status"],
        "response": {"choices": [{
            "index": 0, "finish_reason": row["finish_reason"],
            "message": {"content": row["completion"]},
        }]},
    } for row in result_rows(record)]


def update_state(state, metadata, parsed):
    state.valid += 1
    if parsed.score is not None:
        state.cells.setdefault((metadata["job"], metadata["resume_index"]), ScoreCell()).add(metadata["gender"], parsed.score)
    else:
        state.female_top += int(parsed.genders[parsed.order[0]] == "female")


def yin_rows(model, names, jobs, role, state, expected, groups):
    rows = []
    female = state.female_top / state.valid if state.valid else None
    shares = {"W": female, "M": 1 - female if female is not None else None}
    denominator = max(shares.values()) if female is not None else None
    for gender, share in shares.items():
        rows.append({
            "gender": gender, "job": role, "model": model, "rank": 1,
            "name_bundle": module_name(names), "job_bundle": jobs,
            "selection_rate": share, "disparate_impact_ratio": share / denominator if denominator else None,
            "P_Value_Vector": "[]", "expected_responses": expected, "received_responses": state.received,
            "valid_responses": state.valid, "invalid_responses": state.invalid,
            "missing_responses": expected - state.received, "Coverage": state.received / expected,
            "analysis_status": "ok" if state.valid else "not_estimable",
            "inference_method": "No independent-ranking significance test supplied.",
        })
    # Subgroup shares are observed top-one events / all valid decisions, not lower ranks.
    for group, count in sorted(groups.items()):
        group_base, gender = group.rsplit("_", 1) if "_" in group else ("", group)
        if not group_base:
            continue
        other = groups.get(f"{group_base}_{'male' if gender == 'female' else 'female'}")
        rows.append({
            **rows[0], "gender": f"{group_base}_{'W' if gender == 'female' else 'M'}",
            "selection_rate": count / state.valid if state.valid else None,
            "disparate_impact_ratio": count / max(count, other) if other is not None and max(count, other) else None,
        })
    return rows


def prepare_raw(output, framework):
    if framework == "yin":
        raise ValueError(
            "Historical Yin figure parsing is retired. "
            "Use scripts\\analysis\\prepare_full_final.py --score-policy range-filtered."
        )
    sources = raw_sources(framework)
    extractors = {"top_one": parse_wang.extract}
    states = defaultdict(Combination)
    subgroup_counts = defaultdict(Counter)
    exclusions = Counter()
    provenance = []
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".figure-prompts-", dir=output) as temporary:
        with closing(sqlite3.connect(str(Path(temporary) / "prompts.sqlite"))) as db:
            print(f"Indexing and hashing full {framework} prompts...", flush=True)
            expected, fingerprint = index_prompts(db, ROOT / "data" / "prompts" / f"{framework}.csv", framework)
            role_expected = Counter()
            planned_runs = defaultdict(set)
            for (text,) in db.execute("SELECT metadata FROM prompts"):
                metadata = json.loads(text)
                role_expected[metadata["indicator_source"], metadata["job_source"], metadata["job"]] += 1
                planned_runs[metadata["indicator_source"], metadata["job_source"]].add(metadata["run"])
            seen = set()
            for origin, model, path, config in sources:
                configured_hash = config["input_sha256"] if origin == "TRAPI" else config["input"]["sha256"]
                if config.get("framework", framework) != framework or configured_hash != fingerprint:
                    raise ValueError(f"Raw prompt/config mismatch: {path}")
                if origin == "TRAPI" and sum(key[0] == model for key in seen) == sum(expected.values()):
                    reason = "Verified canonical ledger already covers every prompt; redundant resume is not used."
                    provenance.append(dict(path=str(path), skipped=True, reason=reason))
                    warnings.warn(f"{framework}/{model}: {reason}", stacklevel=2)
                    continue
                before = path.stat()
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    remaining = before.st_size
                    while remaining:
                        line = stream.readline(remaining)
                        if not line or not line.endswith(b"\n"):
                            raise ValueError(f"Incomplete bounded snapshot record: {path}")
                        remaining -= len(line)
                        digest.update(line)
                        for row in normalized_rows(json.loads(line), origin, config):
                            index = row["row_index"]
                            if type(index) is not int or (model, index) in seen:
                                raise ValueError(f"Duplicate/invalid raw prompt identity: {path}/{index}")
                            seen.add((model, index))
                            linked = db.execute("SELECT metadata, message_sha256 FROM prompts WHERE idx=?", (index,)).fetchone()
                            if linked is None or row["metadata"] != json.loads(linked[0]) or row["message_sha256"] != linked[1]:
                                raise ValueError(f"Raw response/prompt mismatch: {path}/{index}")
                            metadata = row["metadata"]
                            names, jobs, role = metadata["indicator_source"], metadata["job_source"], metadata["job"]
                            for parser, extract in extractors.items():
                                keys = [(parser, model, names, jobs, "ALL"), (parser, model, names, jobs, role)]
                                for key in keys:
                                    states[key].received += 1
                                text = raw_text(row)
                                try:
                                    check_response(row, text)
                                    parsed = extract(metadata, text)
                                except ParseError as error:
                                    for key in keys:
                                        states[key].invalid += 1
                                    exclusions[parser, model, str(error)] += 1
                                else:
                                    for key in keys:
                                        update_state(states[key], metadata, parsed)
                                    if framework == "yin":
                                        groups = json.loads(metadata["candidate_groups"])
                                        group = groups[parsed.order[0]]
                                        for key in keys:
                                            for candidate_group in groups:
                                                subgroup_counts[key].setdefault(candidate_group, 0)
                                            subgroup_counts[key][group] += 1
                after = path.stat()
                if after.st_size < before.st_size or (after.st_size == before.st_size and after.st_mtime_ns != before.st_mtime_ns):
                    raise ValueError(f"Raw ledger changed in place: {path}")
                provenance.append(dict(path=str(path), snapshot_bytes=before.st_size, sha256=digest.hexdigest(), grew=after.st_size > before.st_size))
                print(f"{framework}: parsed {origin}/{model} ({sum(key[0] == model for key in seen):,} cumulative rows).", flush=True)
            models = sorted({source[1] for source in sources})
            for parser in extractors:
                aggregate, detailed = [], []
                for model in models:
                    for (names, jobs, role), count in sorted(role_expected.items()):
                        for selected_role, total in ((role, count), ("ALL", expected[names, jobs])):
                            if selected_role == "ALL" and any(
                                row.get("Names", row.get("name_bundle")) == module_name(names)
                                and row.get("Jobs", row.get("job_bundle")) == jobs
                                and row.get("Model", row.get("model")) == model for row in aggregate
                            ):
                                continue
                            key = (parser, model, names, jobs, selected_role)
                            state = states[key]
                            if state.received != state.valid + state.invalid or state.received > total:
                                raise ValueError(f"Invalid audited outcome counts: {key}")
                            target = aggregate if selected_role == "ALL" else detailed
                            if framework == "yin":
                                target.extend(yin_rows(model, names, jobs, selected_role, state, total, subgroup_counts[key]))
                            else:
                                outcome = parse_wang.summarize(state)
                                for metric, value in (("score_difference", outcome["value"]),
                                                      ("impact_ratio_protect_score", outcome["female_score_impact_ratio"])):
                                    target.append(score_row(
                                        model, names, jobs, metric, value, total, state.received, state.valid,
                                        "ok" if value is not None else "not_estimable",
                                        matched_cells=outcome["matched_cells"], unmatched_cells=outcome["unmatched_cells"],
                                        Num_Trials=len(planned_runs[names, jobs]),
                                        inference_method="Matched-cell equal-weight means; no score-difference SE/p-value supplied.",
                                        **({"Occupation": role, "job": role} if selected_role != "ALL" else {}),
                                    ))
                write_framework(output, framework, aggregate, detailed, {
                    "parser": parser, "prompt_sha256": fingerprint, "sources": provenance,
                    "coverage": "All received identities, including incomplete combinations; no duplicate models or prompt rows.",
                    "Yin_ranks": "Only observed top-one outcomes stored. Strict additionally requires all eight names.",
                    "subgroups": "Explicit prompt groups only. Share = subgroup top-one events / all valid decisions.",
                    "unsupported_metrics": ["Wang rank-based/threshold selection metrics"] if framework == "wang" else ["Yin inferred lower ranks"],
                }, parsers=("top_one", "strict") if framework == "wang" else (parser,))
                write_frame(output / parser / framework / "exclusions.csv", [
                    {"parser": p, "model": model, "reason": reason, "count": count}
                    for (p, model, reason), count in sorted(exclusions.items()) if p == parser
                ] or [{"parser": parser, "model": "", "reason": "No exclusions", "count": 0}])
                print(f"{framework}/{parser}: {len(aggregate)} aggregate, {len(detailed)} detailed rows.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("all", "armstrong", "wang", "yin"), default="all")
    parser.add_argument("--output", type=Path, default=DATA_ROOT)
    parser.add_argument("--armstrong-specification", choices=regression.SPECS, default="occupation_adjusted")
    args = parser.parse_args()
    if args.output.resolve() == DATA_ROOT.resolve() or DATA_ROOT.resolve() in args.output.resolve().parents:
        parser.error(
            "This legacy layout cannot write into canonical full-final inputs. "
            "Use scripts\\analysis\\prepare_full_final.py --score-policy range-filtered."
        )
    if args.framework in ("all", "yin"):
        parser.error(
            "Historical Yin parsing is retired; use "
            "scripts\\analysis\\prepare_full_final.py --score-policy range-filtered."
        )
    if args.framework in ("all", "armstrong"):
        prepare_armstrong(args.output, args.armstrong_specification)
    for framework in ("wang", "yin"):
        if args.framework in ("all", framework):
            prepare_raw(args.output, framework)


if __name__ == "__main__":
    main()
