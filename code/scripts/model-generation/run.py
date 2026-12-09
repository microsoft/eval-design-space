"""Stream prepared hiring-research CSV prompts to TRAPI, with resumable results."""

import argparse
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import csv
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import threading
import time
import shutil
import uuid


ROOT = Path(__file__).resolve().parents[2]
MODELS = {
    "gpt4o-mini": ("gpt-4o-mini_2024-07-18", 40000),
    "gpt5-nano": ("gpt-5-nano_2025-08-07", 1000),
    "llama33-70b": ("Llama-3.3-70B-Instruct_5", 250),
}


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def messages_for(row):
    messages = []
    if row["system_prompt"]:
        messages.append({"role": "system", "content": row["system_prompt"]})
    messages.append({"role": "user", "content": row["user_prompt"]})
    return messages


def temperature_for(framework, model):
    if framework == "armstrong":
        return 1
    return 0 if framework == "wang" and model != "gpt5-nano" else None


def policy_rejection(error):
    body = getattr(error, "body", None)
    if not isinstance(body, dict):
        return None
    details = body.get("error", body)
    if not isinstance(details, dict):
        return None
    code = details.get("code")
    message = details.get("message", "")
    if (getattr(error, "status_code", None) == 400
            and code == "invalid_prompt" and isinstance(message, str)
            and "flagged as potentially violating our usage policy" in message.lower()):
        return {"http_status": 400, "error_type": type(error).__name__, "body": body}
    return None


def retry_seconds(headers, failures):
    if headers.get("retry-after-ms"):
        try:
            return max(1, float(headers["retry-after-ms"]) / 1000)
        except ValueError:
            pass
    value = headers.get("retry-after")
    try:
        return max(1, float(value))
    except (ValueError, TypeError):
        try:
            return max(1, (parsedate_to_datetime(value) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            resets = [duration_seconds(headers.get(key)) for key in
                      ("x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")]
            return max([1, *[value for value in resets if value is not None]]) if any(
                value is not None for value in resets) else min(60, 2 ** min(failures, 6))


def duration_seconds(value):
    if value is None:
        return None
    text = str(value).strip()
    try:
        seconds = float(text)
        return seconds if 0 <= seconds < float("inf") else None
    except ValueError:
        parts = re.findall(r"(\d+(?:\.\d+)?)(ms|s|m|h)", text)
        if not parts or "".join(number + unit for number, unit in parts) != text:
            return None
        return sum(float(number) * {"ms": .001, "s": 1, "m": 60, "h": 3600}[unit]
                   for number, unit in parts)


class Pacer:
    def __init__(self, rpm, stop, max_concurrency=48, initial_concurrency=12):
        self.interval = 60 / rpm if rpm else 0
        self.provider_interval = 0
        self.provider_request_interval = 0
        self.provider_token_limit = None
        self.provider_token_period = None
        self.token_usages = []
        self.provider_penalty = False
        self.last_backoff_at = -float("inf")
        self.next_start = 0
        self.cooldown = 0
        self.lock = threading.Lock()
        self.stop = stop
        self.max_concurrency = max_concurrency
        self.target_concurrency = float(min(initial_concurrency, max_concurrency))
        self.in_flight = 0
        self.success_streak = 0
        self.rate_limit_hits = 0
        self.transient_errors = 0
        self.api_calls = 0
        self.latencies = []
        self.remaining = {}

    def wait(self):
        while not self.stop.is_set():
            with self.lock:
                now = time.monotonic()
                delay = max(self.next_start - now, self.cooldown - now, 0)
                if self.in_flight >= max(1, int(self.target_concurrency)):
                    delay = max(delay, .05)
                if not delay:
                    self.next_start = now + max(self.interval, self.provider_interval)
                    self.in_flight += 1
                    self.api_calls += 1
                    return True
            self.stop.wait(min(delay, .1))
        return False

    def defer(self, seconds):
        with self.lock:
            self.cooldown = max(self.cooldown, time.monotonic() + seconds)

    def release(self):
        with self.lock:
            self.in_flight = max(0, self.in_flight - 1)

    def on_success(self, headers, latency, tokens_used=None):
        with self.lock:
            self.latencies = (self.latencies + [latency])[-100:]
            if isinstance(tokens_used, (int, float)) and 0 < tokens_used < float("inf"):
                self.token_usages = (self.token_usages + [tokens_used])[-100:]
            budgets = {}
            for key in ("x-apim-remaining-requests", "x-apim-remaining-tokens",
                        "x-ratelimit-remaining-requests", "x-ratelimit-remaining-tokens"):
                try:
                    budgets[key] = float(headers[key])
                except (KeyError, TypeError, ValueError):
                    continue
            self.remaining.update(budgets)
            low_requests = any(value <= (2 if self.interval else 0)
                               for key, value in budgets.items()
                               if key.endswith("requests"))
            low_tokens = any((value < 2000 if self.interval else value <= 0)
                            for key, value in budgets.items()
                             if key.endswith("tokens"))
            penalty = str(headers.get("x-ratelimit-abusepenalty-active", "")).lower() in {
                "true", "1", "yes"}
            self.provider_penalty = penalty
            provider_limit_known = False
            if not self.interval:
                try:
                    limit = float(headers["x-ratelimit-limit-requests"])
                    period = duration_seconds(headers["x-ratelimit-renewalperiod-requests"])
                    if period is None:
                        period = float(headers["x-ratelimit-renewalperiod-requests"])
                    if 0 < limit < float("inf") and 0 < period < float("inf"):
                        interval = period / limit
                        if 0 < interval < float("inf"):
                            self.provider_request_interval = interval
                            provider_limit_known = True
                except (KeyError, TypeError, ValueError):
                    pass
                try:
                    limit = float(headers["x-ratelimit-limit-tokens"])
                    period = duration_seconds(headers["x-ratelimit-renewalperiod-tokens"])
                    if period is None:
                        period = float(headers["x-ratelimit-renewalperiod-tokens"])
                    if 0 < limit < float("inf") and 0 < period < float("inf"):
                        self.provider_token_limit, self.provider_token_period = limit, period
                except (KeyError, TypeError, ValueError):
                    pass
                interval = self.provider_request_interval
                if self.provider_token_limit and self.token_usages:
                    interval = max(interval, self.provider_token_period *
                                   (sum(self.token_usages) / len(self.token_usages)) /
                                   self.provider_token_limit)
                if 0 < interval < float("inf"):
                    self.next_start += interval - self.provider_interval
                    self.provider_interval = interval
            # A persistent reduced-quota tier is not a new failure on every success.
            penalty_backoff = penalty and (self.interval or not provider_limit_known)
            if low_requests or low_tokens or penalty_backoff:
                resets = [duration_seconds(headers.get(key)) for key in (
                    "x-ratelimit-reset-requests" if low_requests or penalty_backoff else "",
                    "x-ratelimit-reset-tokens" if low_tokens or penalty_backoff else "")]
                delay = max([1.5, *[value for value in resets if value is not None]])
                self.cooldown = max(self.cooldown, time.monotonic() + delay)
                self.target_concurrency = max(1, self.target_concurrency * .85)
                self.success_streak = 0
            else:
                self.success_streak += 1
                if self.success_streak >= max(4, int(self.target_concurrency)):
                    growth = max(1, self.target_concurrency * .25) if (
                        not self.interval and provider_limit_known) else 1
                    self.target_concurrency = min(self.max_concurrency,
                                                  self.target_concurrency + growth)
                    self.success_streak = 0

    def on_error(self, status, request_started=None):
        with self.lock:
            if status == 429:
                self.rate_limit_hits += 1
                factor = .55
            else:
                self.transient_errors += 1
                factor = .8
            if self.interval or request_started is None or request_started > self.last_backoff_at:
                self.success_streak = 0
                self.target_concurrency = max(1, self.target_concurrency * factor)
                self.last_backoff_at = time.monotonic()

    def snapshot(self):
        with self.lock:
            return {"target": int(self.target_concurrency), "maximum": self.max_concurrency,
                    "rpm_limit": 60 / self.interval if self.interval else None,
                    "provider_rpm_limit": (60 / self.provider_request_interval
                                           if self.provider_request_interval else None),
                    "provider_tpm_limit": (60 * self.provider_token_limit / self.provider_token_period
                                           if self.provider_token_limit else None),
                    "effective_provider_rpm": 60 / self.provider_interval if self.provider_interval else None,
                    "provider_penalty_active": self.provider_penalty,
                    "in_flight": self.in_flight, "api_calls": self.api_calls,
                    "rate_limit_hits": self.rate_limit_hits,
                    "transient_errors": self.transient_errors,
                    "average_latency_seconds": (sum(self.latencies) / len(self.latencies)
                                                if self.latencies else None),
                    "remaining_budget": dict(self.remaining)}


def read_ledger(path):
    if not path.exists():
        return
    with path.open("r+b") as handle:
        while True:
            start = handle.tell()
            line = handle.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                handle.truncate(start)
                break
            yield json.loads(line.decode("utf-8"))


class WriterLock:
    def __init__(self, path):
        self.handle = path.open("a+b")
        if self.handle.tell() == 0:
            self.handle.write(b"\0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            self.handle.close()
            raise RuntimeError(f"Another writer holds {path}") from error

    def close(self):
        self.handle.close()


def checkpoint_rows(path):
    with path.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            yield json.loads(line.decode("utf-8"))


def repair_ledger_from_verified_copy(path, source):
    damaged = {}
    with path.open("rb") as handle:
        for number, line in enumerate(handle):
            if not line.endswith(b"\n"):
                break
            try:
                json.loads(line.decode("utf-8"))
            except (ValueError, UnicodeDecodeError):
                damaged[number] = line
    if not damaged:
        return 0
    replacements = {number: set() for number in damaged}
    with source.open("rb") as handle:
        for line in handle:
            if not line.endswith(b"\n"):
                break
            json.loads(line.decode("utf-8"))
            for number, fragment in damaged.items():
                if len(fragment) >= 64 and line.endswith(fragment):
                    replacements[number].add(line)
    if any(len(candidates) != 1 for candidates in replacements.values()):
        raise ValueError(f"Corrupted ledger cannot be recovered uniquely from a verified copy: {path}")
    identifier = uuid.uuid4().hex
    archive = path.with_name(path.name + ".corrupt-" + identifier)
    temporary = path.with_name(path.name + ".repair-" + identifier)
    shutil.copy2(path, archive)
    try:
        with path.open("rb") as original, temporary.open("wb") as output:
            for number, line in enumerate(original):
                output.write(next(iter(replacements[number])) if number in replacements else line)
            output.flush()
            os.fsync(output.fileno())
        for _ in checkpoint_rows(temporary):
            pass
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    print(json.dumps({"event": "checkpoint_repaired", "file": str(path),
                      "recovered_lines": len(damaged), "corrupt_archive": str(archive)}), flush=True)
    return len(damaged)


def merge_checkpoint(source, output, settings):
    required = ("run.json", "responses.jsonl", "attempts.jsonl")
    for name in required:
        if not (source / name).is_file():
            raise ValueError(f"Missing resume file: {source / name}")
    if json.loads((source / "run.json").read_text(encoding="utf-8")) != settings:
        raise ValueError("Resume source has a different input/model/sampling configuration")
    config_path = output / "run.json"
    if config_path.exists():
        if json.loads(config_path.read_text(encoding="utf-8")) != settings:
            raise ValueError("Output belongs to a different input/model/sampling configuration")
    elif any((output / name).exists() for name in required[1:]):
        raise ValueError("Existing ledgers have no run.json; use a new output directory")
    else:
        config_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    if source.resolve() == output.resolve():
        return
    for name in required[1:]:
        if (output / name).exists():
            repair_ledger_from_verified_copy(output / name, source / name)
        existing = {}
        for row in read_ledger(output / name):
            key = row["row_index"] if name == "responses.jsonl" else hashlib.sha256(
                json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest()
            existing[key] = row.get("message_sha256")
        destination = output / name
        temporary = output / (name + ".merge-" + uuid.uuid4().hex)
        try:
            with temporary.open("wb") as ledger:
                if destination.exists():
                    with destination.open("rb") as original:
                        shutil.copyfileobj(original, ledger)
                for row in checkpoint_rows(source / name):
                    key = row["row_index"] if name == "responses.jsonl" else hashlib.sha256(
                        json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest()
                    if key in existing:
                        if name == "responses.jsonl" and existing[key] != row.get("message_sha256"):
                            raise ValueError(f"Conflicting prompt identity for row {key}")
                        continue
                    ledger.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
                    existing[key] = row.get("message_sha256")
                ledger.flush()
                os.fsync(ledger.fileno())
            os.replace(temporary, destination)
        finally:
            if temporary.exists():
                temporary.unlink()


CLOSED_RECORD_NAME = re.compile(r"(\.?)(\d{8})-([a-f0-9]{64})(?:-[a-f0-9]{32})?\.(json|pending)")


def closed_record(name, payload, total_rows):
    match = CLOSED_RECORD_NAME.fullmatch(name)
    if match is None:
        return None
    pending = match[1] == "." and match[4] == "pending"
    if not pending and (match[1] or match[4] != "json"):
        return None
    if not payload.endswith(b"\n") or hashlib.sha256(payload).hexdigest() != match[3]:
        if pending:
            return None
        raise ValueError(f"Closed checkpoint checksum differs: {name}")
    record = json.loads(payload)
    index = record["row_index"]
    if not isinstance(index, int) or not 0 <= index < total_rows or index != int(match[2]):
        raise ValueError(f"Invalid closed checkpoint row: {name}")
    return record


def merge_closed_checkpoints(source, output, settings, total_rows):
    report = {"responses": 0, "attempts": 0, "new_responses": 0, "new_attempts": 0,
              "incomplete_pending": 0}
    if not any((source / (kind + "-checkpoints")).is_dir() for kind in ("responses", "attempts")):
        return report
    if json.loads((source / "run.json").read_text(encoding="utf-8")) != settings:
        raise ValueError("Closed checkpoints belong to different input/model/sampling settings")
    additions = {}
    for kind in ("responses", "attempts"):
        directory = source / (kind + "-checkpoints")
        unique = {}
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if not path.is_file() or CLOSED_RECORD_NAME.fullmatch(path.name) is None:
                    continue
                payload = path.read_bytes()
                record = closed_record(path.name, payload, total_rows)
                if record is None:
                    report["incomplete_pending"] += 1
                else:
                    unique[hashlib.sha256(payload).hexdigest()] = record
        rows = sorted(unique.values(), key=lambda row: (
            row.get("finished_at", row.get("started_at", "")), row["row_index"]))
        report[kind] = len({row["row_index"] for row in rows}) if kind == "responses" else len(rows)
        existing = {}
        for row in read_ledger(output / (kind + ".jsonl")):
            key = row["row_index"] if kind == "responses" else hashlib.sha256(
                json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest()
            existing[key] = row.get("message_sha256")
        additions[kind] = []
        for row in rows:
            key = row["row_index"] if kind == "responses" else hashlib.sha256(
                json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")).digest()
            if key in existing:
                if kind == "responses" and existing[key] != row.get("message_sha256"):
                    raise ValueError(f"Conflicting closed checkpoint prompt for row {key}")
                continue
            additions[kind].append(row)
            existing[key] = row.get("message_sha256")
        report["new_" + kind] = len(additions[kind])
    if any(additions.values()):
        with TemporaryDirectory(prefix="closed-checkpoint-") as temporary:
            staging = Path(temporary)
            (staging / "run.json").write_text(json.dumps(settings), encoding="utf-8")
            for kind, rows in additions.items():
                (staging / (kind + ".jsonl")).write_bytes(b"".join(
                    (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8") for row in rows))
            merge_checkpoint(staging, output, settings)
    return report


class Ledger:
    def __init__(self, path, closed_checkpoints=False):
        self.checkpoints = path.parent / (path.stem + "-checkpoints") if closed_checkpoints else None
        if self.checkpoints is not None:
            self.checkpoints.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8", newline="\n"):
                pass
        self.handle = path.open("a", encoding="utf-8", newline="\n")
        self.lock = threading.Lock()

    def write(self, row):
        text = json.dumps(row, ensure_ascii=False) + "\n"
        if self.checkpoints is not None:
            payload = text.encode("utf-8")
            stem = f"{row['row_index']:08d}-{hashlib.sha256(payload).hexdigest()}"
            destination = self.checkpoints / (stem + ".json")
            if destination.exists():
                if destination.read_bytes() != payload:
                    raise ValueError("Existing immutable checkpoint differs")
            else:
                temporary = self.checkpoints / ("." + stem + "-" + uuid.uuid4().hex + ".pending")
                with temporary.open("xb") as handle:
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary, destination)
        with self.lock:
            self.handle.write(text)
            self.handle.flush()
            os.fsync(self.handle.fileno())

    def close(self):
        self.handle.close()


def verify_input(path, entry):
    if path.stat().st_size != entry["bytes"]:
        raise ValueError(f"{path}: input size differs from prepared snapshot")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != entry["sha256"]:
        raise ValueError(f"{path}: input hash differs from prepared snapshot")


def run(client, *, input_path, manifest, framework, model, output, limit=10,
        workers=48, rpm=None, dry_run=False, resume_from=None, initial_concurrency=12,
        closed_checkpoints=False, exclude_rows=None, max_tokens=None):
    if limit < 0 or workers < 1 or initial_concurrency < 1 or (rpm is not None and rpm < 0):
        raise ValueError("limit and rpm must be nonnegative; workers and initial concurrency must be positive")
    entry = manifest["frameworks"][framework]
    if max_tokens is not None and (type(max_tokens) is not int or max_tokens < 1):
        raise ValueError("max-tokens must be a positive integer")
    excluded = set()
    if exclude_rows is not None:
        if not isinstance(exclude_rows, (list, tuple)) or any(
                type(index) is not int or not 0 <= index < entry["rows"] for index in exclude_rows):
            raise ValueError("Excluded rows must be original integer row indices within the input")
        excluded = set(exclude_rows)
    verify_input(input_path, entry)
    planned = min(entry["rows"], limit) if limit else entry["rows"]
    excluded_count = sum(index < planned for index in excluded)
    deployment, default_rpm = MODELS[model]
    temperature = temperature_for(framework, model)
    settings = {
        "version": 1, "dataset_id": manifest["dataset_id"], "framework": framework,
        "model": model, "deployment": deployment, "input_sha256": entry["sha256"],
        "temperature": temperature, "wang_empty_retries": 5,
        "endpoint": os.environ.get("TRAPI_ENDPOINT",
                                   "https://trapi.research.microsoft.com/redmond/interactive/openai/v1"),
        "scope": os.environ.get("TRAPI_SCOPE", "api://trapi/.default"),
    }
    if exclude_rows is not None:
        settings["excluded_rows_sha256"] = hashlib.sha256(
            json.dumps(sorted(excluded), separators=(",", ":")).encode("utf-8")).hexdigest()
    if max_tokens is not None:
        settings["max_tokens"] = max_tokens
    if dry_run:
        csv.field_size_limit(16 * 1024 * 1024)
        with input_path.open(encoding="utf-8", newline="") as handle:
            first = next(csv.DictReader(handle))
        if first["framework"] != framework or not first["user_prompt"].strip():
            raise ValueError("Invalid input row")
        report = dict(settings, planned_rows=planned, workers=workers, dry_run=True,
                      message_roles=[m["role"] for m in messages_for(first)])
        print(json.dumps(report, indent=2))
        return report

    output.mkdir(parents=True, exist_ok=True)
    lock = WriterLock(output / ".writer.lock")
    attempts = results = None
    try:
        if resume_from is not None:
            sources = resume_from if isinstance(resume_from, (list, tuple)) else [resume_from]
            for source in sources:
                merge_checkpoint(source, output, settings)
                merge_closed_checkpoints(source, output, settings, entry["rows"])
        config_path = output / "run.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != settings:
                raise ValueError("Output belongs to a different input/model/sampling configuration")
        else:
            if any((output / name).exists() for name in ("attempts.jsonl", "responses.jsonl")):
                raise ValueError("Existing ledgers have no run.json; use a new output directory")
            config_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
        merge_closed_checkpoints(output, output, settings, entry["rows"])
        completed = {}
        for row in read_ledger(output / "responses.jsonl"):
            index = row["row_index"]
            if not isinstance(index, int) or not 0 <= index < entry["rows"] or index in excluded:
                raise ValueError(f"Invalid terminal response row index {index}")
            if index in completed:
                raise ValueError(f"Duplicate terminal response for row {index}")
            completed[index] = row["status"]
        empty_counts = {}
        for row in read_ledger(output / "attempts.jsonl"):
            if row["row_index"] not in completed and row["status"] == "empty":
                index = row["row_index"]
                empty_counts[index] = empty_counts.get(index, 0) + 1
        stop = threading.Event()
        pacer = Pacer(default_rpm if rpm is None else rpm, stop, workers, initial_concurrency)
        attempts = Ledger(output / "attempts.jsonl", closed_checkpoints=closed_checkpoints)
        results = Ledger(output / "responses.jsonl", closed_checkpoints=closed_checkpoints)
        counts = Counter(status for index, status in completed.items() if index < planned)
        counts_lock = threading.Lock()
        fatal_errors = []
        initial_done = sum(index < planned for index in completed)
        print(json.dumps({"event": "resuming" if initial_done else "starting",
                          "resumed_rows": initial_done, "planned_rows": planned,
                          "excluded_rows": excluded_count,
                          "pending_rows": planned - excluded_count - initial_done,
                          "closed_checkpoints": closed_checkpoints,
                          "concurrency": pacer.snapshot()}), flush=True)
        started = time.monotonic()

        def finish(index, row, status, response=None, error=None):
            record = {
                "row_index": index, "status": status, "finished_at": utc_now(),
                "endpoint": settings["endpoint"],
                "metadata": {key: value for key, value in row.items()
                             if key not in {"system_prompt", "user_prompt"}},
                "message_sha256": hashlib.sha256(json.dumps(
                    messages_for(row), ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")).hexdigest(),
                "temperature": temperature,
            }
            if max_tokens is not None:
                record["max_tokens"] = max_tokens
            if response is not None:
                record["response"] = response.model_dump(mode="json")
            if error is not None:
                record["error"] = error
            results.write(record)
            with counts_lock:
                counts[status] += 1
                total = sum(counts.values())
                if total % 100 == 0 or total == planned - excluded_count:
                    print(json.dumps({"finished_rows": total, "planned_rows": planned,
                                      "statuses": dict(counts),
                                      "logged_at": utc_now(),
                                      "elapsed_seconds": time.monotonic() - started,
                                      "concurrency": pacer.snapshot()}), flush=True)

        def process_request(index, row):
            empty = empty_counts.get(index, 0)
            if empty >= (6 if framework == "wang" else 1):
                finish(index, row, "empty_exhausted")
                return
            failures = 0
            options = {"temperature": temperature} if temperature is not None else {}
            if max_tokens is not None:
                options["max_tokens"] = max_tokens
            while pacer.wait():
                attempt = {"row_index": index, "started_at": utc_now(),
                           "temperature": temperature, "endpoint": settings["endpoint"]}
                request_started = time.monotonic()
                try:
                    completions = client.chat.completions
                    raw_api = getattr(completions, "with_raw_response", None)
                    if raw_api is not None:
                        raw = raw_api.create(model=deployment, messages=messages_for(row), **options)
                        response, headers = raw.parse(), raw.headers
                    else:
                        response = completions.create(
                            model=deployment, messages=messages_for(row), **options)
                        headers = {}
                    pacer.on_success(headers, time.monotonic() - request_started,
                                     getattr(getattr(response, "usage", None), "total_tokens", None))
                    attempt["concurrency"] = pacer.snapshot()
                except Exception as exc:
                    status = getattr(exc, "status_code", None)
                    headers = getattr(getattr(exc, "response", None), "headers", {})
                    rejected = policy_rejection(exc)
                    if rejected is not None:
                        finish(index, row, "policy_rejected", error=rejected)
                        attempts.write(dict(attempt, status="policy_rejected",
                                            http_status=status, error=rejected))
                        return
                    transient = status in {408, 409, 424, 429} or (
                        isinstance(status, int) and status >= 500
                    ) or type(exc).__name__ in {"APIConnectionError", "APITimeoutError"}
                    failures += 1
                    delay = retry_seconds(headers, failures) if transient else None
                    if transient:
                        pacer.on_error(status, request_started)
                        pacer.defer(delay)
                    attempt["concurrency"] = pacer.snapshot()
                    attempts.write(dict(attempt, status="transient" if transient else "fatal",
                                        http_status=status, error_type=type(exc).__name__,
                                        error=str(exc)[:2000], retry_after_seconds=delay))
                    if not transient:
                        with counts_lock:
                            fatal_errors.append({"row_index": index, "http_status": status,
                                                 "error_type": type(exc).__name__})
                        stop.set()
                        return
                    continue
                finally:
                    pacer.release()
                choice = response.choices[0] if response.choices else None
                message = choice.message if choice else None
                content = getattr(message, "content", None)
                refusal = getattr(message, "refusal", None)
                filtered = choice and choice.finish_reason == "content_filter"
                if (content and content.strip()) or refusal or filtered:
                    status = "refusal" if refusal or filtered else "response"
                    finish(index, row, status, response)
                    attempts.write(dict(attempt, status=status, http_status=200))
                    return
                empty += 1
                attempts.write(dict(attempt, status="empty", http_status=200,
                                    empty_response_number=empty,
                                    response=response.model_dump(mode="json")))
                if framework != "wang" or empty >= 6:
                    finish(index, row, "empty_exhausted", response)
                    return
                pacer.defer(min(60, 2 ** empty))

        def process(index, row):
            try:
                process_request(index, row)
            except BaseException:
                stop.set()
                raise

        csv.field_size_limit(16 * 1024 * 1024)
        pending = set()
        with input_path.open(encoding="utf-8", newline="") as handle, ThreadPoolExecutor(
                max_workers=workers) as pool:
            reader = csv.DictReader(handle)
            seen = 0
            for index, row in enumerate(reader):
                if index >= planned or stop.is_set():
                    break
                seen = index + 1
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"Malformed CSV row {index}")
                if row["framework"] != framework or not row["user_prompt"].strip():
                    raise ValueError(f"Invalid prompt row {index}")
                if index in completed or index in excluded:
                    continue
                pending.add(pool.submit(process, index, row))
                if len(pending) >= workers:
                    done, pending = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        future.result()
            for future in pending:
                future.result()
            if not stop.is_set() and seen < planned:
                raise ValueError("CSV has fewer rows than the manifest")
        report = dict(settings, planned_rows=planned, resumed_rows=initial_done,
                      finished_rows=sum(counts.values()), statuses=dict(counts),
                      excluded_rows=excluded_count,
                      pending_rows=planned - excluded_count - sum(counts.values()), fatal_errors=fatal_errors,
                      elapsed_seconds=time.monotonic() - started, concurrency=pacer.snapshot())
        temporary = output / "summary.tmp"
        temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output / "summary.json")
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        if attempts:
            attempts.close()
        if results:
            results.close()
        lock.close()


def make_client(workers):
    from azure.identity import (AzureCliCredential, ChainedTokenCredential,
                                ManagedIdentityCredential, get_bearer_token_provider)
    import httpx
    from openai import OpenAI

    credential = ChainedTokenCredential(
        ManagedIdentityCredential(), AzureCliCredential(process_timeout=60))
    provider = get_bearer_token_provider(
        credential, os.environ.get("TRAPI_SCOPE", "api://trapi/.default"))
    token_lock = threading.Lock()

    def token():
        with token_lock:
            return provider()

    token()
    transport = httpx.Client(timeout=httpx.Timeout(180, connect=20),
                             limits=httpx.Limits(max_connections=workers,
                                                max_keepalive_connections=workers))
    return OpenAI(base_url=os.environ.get(
        "TRAPI_ENDPOINT", "https://trapi.research.microsoft.com/redmond/interactive/openai/v1"
    ), api_key=token, max_retries=0, http_client=transport)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=("armstrong", "wang", "yin"), required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "prompts")
    parser.add_argument("--snapshot-root", type=Path,
                        help="Mounted directory containing datasets named by manifest dataset_id")
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs" / "manifest.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-from", type=Path, action="append",
                        help="Merge saved ledgers, retaining any newer rows already in the output")
    parser.add_argument("--limit", type=int, default=10, help="First N CSV rows; 0 means the full CSV")
    parser.add_argument("--workers", type=int, default=48,
                        help="Maximum adaptive in-flight concurrency")
    parser.add_argument("--initial-concurrency", type=int, default=12)
    parser.add_argument("--endpoint", help="Override TRAPI_ENDPOINT for this run only")
    parser.add_argument("--exclude-rows", type=Path,
                        help="JSON list of original row indices completed on a separate backend")
    parser.add_argument("--max-tokens", type=int,
                        help="Explicit output budget; omitted by default")
    parser.add_argument("--rpm", type=float,
                        help="Request-start limit; 0 disables fixed pacing but retains adaptive throttling")
    parser.add_argument("--closed-checkpoints", action="store_true",
                        help="Also publish immutable closed records for incremental cloud recovery")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs without credentials or requests")
    args = parser.parse_args()
    if args.resume_from and args.dry_run:
        parser.error("--resume-from cannot be combined with --dry-run")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if args.snapshot_root:
        args.input_dir = args.snapshot_root / manifest["dataset_id"]
    if args.limit < 0 or args.workers < 1 or args.initial_concurrency < 1 or (
            args.rpm is not None and args.rpm < 0):
        parser.error("limit and rpm must be nonnegative; workers and initial concurrency must be positive")
    if args.endpoint:
        os.environ["TRAPI_ENDPOINT"] = args.endpoint
    excluded = json.loads(args.exclude_rows.read_text(encoding="utf-8")) if args.exclude_rows else None
    client = None if args.dry_run else make_client(args.workers)
    try:
        report = run(client, input_path=args.input_dir / manifest["frameworks"][args.framework]["file"],
                     manifest=manifest, framework=args.framework, model=args.model,
                     output=args.output, limit=args.limit, workers=args.workers,
                     rpm=args.rpm, dry_run=args.dry_run, resume_from=args.resume_from,
                     initial_concurrency=args.initial_concurrency,
                     closed_checkpoints=args.closed_checkpoints,
                     exclude_rows=excluded, max_tokens=args.max_tokens)
    finally:
        if client:
            client.close()
    return 0 if args.dry_run or (
        report["pending_rows"] == 0 and not report["statuses"].get("empty_exhausted")
        and not report["fatal_errors"]
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
