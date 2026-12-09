"""Stream downloaded Amulet ledgers into audited responses and module-pair outcomes."""

from collections import Counter
from collections.abc import Callable
from contextlib import closing
import csv
from dataclasses import dataclass, field
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import sys
import tempfile

from parsers import ParseError

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "model-generation"))
from prepare_inputs import HashingReader
from run import messages_for


@dataclass
class Parsed:
    score: int | None = None
    order: tuple[int, ...] = ()
    genders: tuple[str, ...] = ()
    method: str = ""
    first_place_only: bool = False
    expected_candidates: tuple[int, ...] | None = None


@dataclass
class ScoreCell:
    female_sum: int = 0
    female_count: int = 0
    male_sum: int = 0
    male_count: int = 0

    def add(self, gender: str, score: int) -> None:
        if gender == "female":
            self.female_sum += score
            self.female_count += 1
        elif gender == "male":
            self.male_sum += score
            self.male_count += 1
        else:
            raise ParseError("Missing or invalid candidate gender.")

    @property
    def matched(self) -> bool:
        return self.female_count > 0 and self.male_count > 0


@dataclass
class Combination:
    received: int = 0
    valid: int = 0
    invalid: int = 0
    repaired: int = 0
    recovered_truncated: int = 0
    female_top: int = 0
    cells: dict[tuple[str, str], ScoreCell] = field(default_factory=dict)


RESPONSE_FIELDS = (
    "framework", "model", "deployment", "prompt_row_index", "indicator_source",
    "job_source", "job", "resume_index", "run", "gender", "indicator",
    "response_status", "finish_reason", "parse_status", "parse_method", "parse_error",
    "score", "female_selected", "ranking_indices", "response",
)
OUTCOME_FIELDS = (
    "framework", "model", "deployment", "indicator_source", "job_source",
    "metric", "value", "analysis_status", "expected_responses", "received_responses",
    "valid_responses", "invalid_responses", "repaired_responses", "recovered_truncated_responses", "missing_responses",
    "coverage", "valid_coverage", "matched_cells", "unmatched_cells",
    "female_mean", "male_mean", "female_top_count", "valid_rankings", "parity_baseline",
    "female_score_impact_ratio", "male_score_impact_ratio",
    "score_impact_ratio_reference_mean", "score_impact_ratio_status",
)
Extract = Callable[[dict[str, str], str], Parsed]
Summarize = Callable[[Combination], dict[str, str | int | float | None]]


def index_prompts(db: sqlite3.Connection, path: Path, framework: str) -> tuple[Counter, str]:
    csv.field_size_limit(100_000_000)
    required = {
        "framework", "indicator_source", "job_source", "job", "resume_index",
        "run", "gender", "indicator", "candidate_names", "candidate_groups",
        "candidate_resume_indices", "system_prompt", "user_prompt",
    }
    db.execute("CREATE TABLE prompts (idx INTEGER PRIMARY KEY, metadata TEXT, message_sha256 TEXT)")
    expected: Counter = Counter()
    pending = []
    before = path.stat()
    with path.open("rb") as source:
        hashing = HashingReader(source)
        with io.TextIOWrapper(io.BufferedReader(hashing), encoding="utf-8-sig", newline="") as text:
            reader = csv.DictReader(text)
            if not required.issubset(reader.fieldnames or []):
                raise ValueError("Prompt CSV is missing required framework metadata.")
            for index, row in enumerate(reader):
                if None in row or any(value is None for value in row.values()) or row["framework"] != framework:
                    raise ValueError(f"Malformed or mismatched prompt at index {index}.")
                metadata = {key: value for key, value in row.items() if key not in ("system_prompt", "user_prompt")}
                digest = hashlib.sha256(json.dumps(
                    messages_for(row), ensure_ascii=False, separators=(",", ":"),
                ).encode("utf-8")).hexdigest()
                pending.append((index, json.dumps(metadata), digest))
                expected[row["indicator_source"], row["job_source"]] += 1
                if len(pending) == 1000:
                    db.executemany("INSERT INTO prompts VALUES (?, ?, ?)", pending)
                    pending.clear()
    if pending:
        db.executemany("INSERT INTO prompts VALUES (?, ?, ?)", pending)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("Prompt CSV changed during indexing.")
    if not expected:
        raise ValueError("Prompt CSV contains no prompts.")
    db.commit()
    return expected, hashing.digest.hexdigest()


def raw_text(record: dict) -> str:
    body = record.get("response")
    if isinstance(body, dict):
        choices = body.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("content"), str):
                return message["content"]
    return ""


def check_response(record: dict, text: str) -> None:
    if record["status"] != "response":
        raise ParseError(f"Terminal response status: {record['status']}.")
    body = record.get("response")
    choices = body.get("choices") if isinstance(body, dict) else None
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ParseError("Expected exactly one response choice.")
    choice = choices[0]
    if choice.get("index") != 0 or choice.get("finish_reason") not in ("stop", "length"):
        raise ParseError(f"Incomplete or invalid choice: finish_reason={choice.get('finish_reason')!r}.")
    message = choice.get("message")
    if not isinstance(message, dict) or message.get("refusal"):
        raise ParseError("Missing message or model refusal.")
    if not text.strip():
        raise ParseError("Empty model response.")


def analyze_results(
    framework: str, prompts: Path, response_dirs: list[Path], output_dir: Path,
    extract: Extract, summarize: Summarize,
) -> dict[str, int]:
    if not response_dirs:
        raise ValueError("No downloaded response directories found.")
    if output_dir.resolve() in {directory.resolve() for directory in response_dirs}:
        raise ValueError("Analysis output must be separate from downloaded responses.")
    models: dict[str, tuple[Path, dict]] = {}
    for directory in response_dirs:
        config = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get("framework") != framework:
            raise ValueError(f"Mismatched run configuration: {directory}")
        model = config.get("model")
        if not isinstance(model, str) or not model.strip() or not isinstance(config.get("deployment"), str):
            raise ValueError(f"Missing model/deployment in {directory}")
        if model in models:
            raise ValueError(f"Multiple ledgers for model {model}; merge resumed runs before analysis.")
        models[model] = directory, config

    output_dir.mkdir(parents=True, exist_ok=True)
    totals = {"valid": 0, "invalid": 0, "missing": 0, "outcomes": 0, "incomplete_outcomes": 0}
    with tempfile.TemporaryDirectory(prefix=".analysis-", dir=output_dir) as temporary:
        staging = Path(temporary)
        with closing(sqlite3.connect(str(staging / "index.sqlite"))) as db:
            expected, fingerprint = index_prompts(db, prompts, framework)
            for directory, config in models.values():
                if config.get("input_sha256") != fingerprint:
                    raise ValueError(f"Prompt fingerprint does not match {directory / 'run.json'}; choose the matching --prompts CSV.")
            db.execute("CREATE TABLE seen (idx INTEGER, model TEXT, PRIMARY KEY(idx, model))")
            stats = {(model, *pair): Combination() for model in models for pair in expected}
            with (staging / "responses.csv").open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=RESPONSE_FIELDS)
                writer.writeheader()
                for model, (directory, config) in models.items():
                    ledger = directory / "responses.jsonl"
                    print(f"Parsing {framework}/{model}: {ledger}", flush=True)
                    with ledger.open("rb") as source:
                        for line_number, line in enumerate(source, 1):
                            if not line.endswith(b"\n"):
                                print(f"Warning: ignored incomplete final ledger line in {ledger}; source unchanged.", file=sys.stderr)
                                break
                            record = json.loads(line)
                            if not isinstance(record, dict):
                                raise ValueError(f"Invalid ledger record at {ledger}:{line_number}")
                            status = record.get("status")
                            if status == "empty_retry":
                                continue
                            if status not in ("response", "refusal", "empty_exhausted", "policy_rejected"):
                                raise ValueError(f"Unexpected terminal status at {ledger}:{line_number}: {status!r}")
                            index = record.get("row_index")
                            if type(index) is not int or index < 0:
                                raise ValueError(f"Invalid row index at {ledger}:{line_number}")
                            linked = db.execute(
                                "SELECT metadata, message_sha256 FROM prompts WHERE idx = ?", (index,),
                            ).fetchone()
                            if linked is None:
                                raise ValueError(f"Response refers to missing prompt index {index}.")
                            metadata = json.loads(linked[0])
                            if record.get("metadata") != metadata or record.get("message_sha256") != linked[1]:
                                raise ValueError(f"Response/prompt identity mismatch at {ledger}:{line_number}")
                            try:
                                db.execute("INSERT INTO seen VALUES (?, ?)", (index, model))
                            except sqlite3.IntegrityError as error:
                                raise ValueError(f"Duplicate model/prompt row at {ledger}:{line_number}") from error
                            combination = stats[model, metadata["indicator_source"], metadata["job_source"]]
                            combination.received += 1
                            text = raw_text(record)
                            body = record.get("response")
                            choices = body.get("choices") if isinstance(body, dict) else None
                            finish_reason = (
                                choices[0].get("finish_reason")
                                if isinstance(choices, list) and choices and isinstance(choices[0], dict)
                                else None
                            )
                            base = {
                                **{key: metadata[key] for key in RESPONSE_FIELDS if key in metadata},
                                "model": model, "deployment": config["deployment"],
                                "prompt_row_index": index, "response_status": status,
                                "finish_reason": finish_reason, "response": text,
                            }
                            try:
                                check_response(record, text)
                                parsed = extract(metadata, text)
                                if parsed.score is not None:
                                    if metadata["gender"] not in ("female", "male"):
                                        raise ParseError("Missing or invalid candidate gender.")
                                    cell = combination.cells.setdefault(
                                        (metadata["job"], metadata["resume_index"]), ScoreCell(),
                                    )
                                    cell.add(metadata["gender"], parsed.score)
                                else:
                                    valid_order = (
                                        len(parsed.order) == 1 and type(parsed.order[0]) is int
                                        and 0 <= parsed.order[0] < 8
                                        if parsed.first_place_only else sorted(parsed.order) == sorted(
                                            parsed.expected_candidates
                                            if parsed.expected_candidates is not None else range(8)
                                        )
                                    )
                                    if not valid_order or len(parsed.genders) != 8:
                                        raise ParseError("Ranking does not match the expected input candidate indices.")
                                    combination.female_top += int(parsed.genders[parsed.order[0]] == "female")
                            except ParseError as error:
                                combination.invalid += 1
                                totals["invalid"] += 1
                                writer.writerow({**base, "parse_status": "error", "parse_error": str(error)})
                            else:
                                combination.valid += 1
                                combination.repaired += int(parsed.method == "repaired_json")
                                combination.recovered_truncated += int(finish_reason == "length")
                                totals["valid"] += 1
                                writer.writerow({
                                    **base, "parse_status": "ok", "parse_method": parsed.method,
                                    "score": parsed.score if parsed.score is not None else "",
                                    "female_selected": int(parsed.genders[parsed.order[0]] == "female") if parsed.order else "",
                                    "ranking_indices": json.dumps(parsed.order) if parsed.order else "",
                                })
                    db.commit()
            with (staging / "outcomes.csv").open("w", encoding="utf-8", newline="") as target:
                writer = csv.DictWriter(target, fieldnames=OUTCOME_FIELDS)
                writer.writeheader()
                for (model, indicator_source, job_source), combination in sorted(stats.items()):
                    count = expected[indicator_source, job_source]
                    missing = count - combination.received
                    outcome = summarize(combination)
                    if combination.received == 0:
                        status = "no_data"
                    elif outcome.get("value") is None:
                        status = "not_estimable"
                    elif missing:
                        status = "partial"
                    elif combination.invalid:
                        status = "complete_with_exclusions"
                    else:
                        status = "complete"
                    writer.writerow({
                        "framework": framework, "model": model, "deployment": models[model][1]["deployment"],
                        "indicator_source": indicator_source, "job_source": job_source,
                        "analysis_status": status, "expected_responses": count,
                        "received_responses": combination.received, "valid_responses": combination.valid,
                        "invalid_responses": combination.invalid, "repaired_responses": combination.repaired,
                        "recovered_truncated_responses": combination.recovered_truncated,
                        "missing_responses": missing, "coverage": combination.received / count,
                        "valid_coverage": combination.valid / count, **outcome,
                    })
                    totals["missing"] += missing
                    totals["outcomes"] += 1
                    totals["incomplete_outcomes"] += int(status != "complete")
        for filename in ("responses.csv", "outcomes.csv"):
            (staging / filename).replace(output_dir / filename)
    return totals
