"""Stream framework CSVs to vLLM in batches, with a durable journal and live CSV.

Rerun the same command to resume. Armstrong uses the full 50-trial input.
"""

import argparse
from collections import Counter, deque
from concurrent.futures import CancelledError, Future
from contextlib import contextmanager
import csv
import errno
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import traceback
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_inputs import inspect_csv
from run import ROOT, messages_for, read_ledger, retry_seconds, temperature_for, utc_now

sys.path.insert(0, str(ROOT / "scripts" / "prompt-creation"))
from common import FIELDS

MODELS = {
    "mistral7b": "mistralai/Mistral-7B-Instruct-v0.3",
    "llama8b": "meta-llama/Meta-Llama-3.1-8B-Instruct",
}
PORT_MAP = {
    MODELS["mistral7b"]: 8001,
    MODELS["llama8b"]: 8003,
}
DEFAULT_INPUTS = {"armstrong": "armstrong.csv", "wang": "wang.csv", "yin": "yin.csv"}
DEFAULT_BATCH_SIZE = 2000
DEFAULT_TIMEOUT = 7200
DEFAULT_TOKENIZER_WORKERS = 4
DEFAULT_PREFETCH_BATCHES = 2
MAX_TOKENS = {"armstrong": 128, "wang": 1024, "yin": 1024}
METADATA_FIELDS = tuple(field for field in FIELDS if field not in {"system_prompt", "user_prompt"})
RESULT_FIELDS = (
    "row_index", "model", "status", "finish_reason", "completed_at",
    *METADATA_FIELDS, "completion", "message_sha256", "temperature",
    "batch_id", "response_id", "batch_completion_tokens",
)
TERMINAL = {"response", "refusal", "truncated", "empty_exhausted"}


def ordered_choices(response, expected):
    choices = response.get("choices") if isinstance(response, dict) else None
    if not isinstance(choices, list) or len(choices) != expected:
        raise ValueError("Completion choice count differs from the batch size")
    indexed = {}
    for choice in choices:
        if not isinstance(choice, dict) or type(choice.get("index")) is not int:
            raise ValueError("Completion choices require integer indices")
        index = choice["index"]
        if index in indexed or not isinstance(choice.get("text"), str):
            raise ValueError("Duplicate completion index or nonstring text")
        indexed[index] = choice
    if set(indexed) != set(range(expected)):
        raise ValueError("Completion indices differ from the batch positions")
    usage = response.get("usage") or {}
    tokens = usage.get("completion_tokens", 0) if isinstance(usage, dict) else None
    if type(tokens) is not int or tokens < 0:
        raise ValueError("Invalid completion token count")
    return [indexed[index] for index in range(expected)], tokens


def post_json(url, payload, timeout):
    request = Request(
        url, data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class Ledger:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        with path.open("ab"):
            pass

    def write(self, row):
        data = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
        with self.lock:
            start = self.path.stat().st_size
            for attempt in range(3):
                offset = 0
                if attempt:
                    with self.path.open("rb") as saved:
                        saved.seek(start)
                        appended = saved.read(len(data) + 1)
                    if self.path.stat().st_size < start or not data.startswith(appended):
                        raise ValueError("Journal changed during append; refusing an unsafe retry")
                    offset = len(appended)
                try:
                    # OneDrive can invalidate a handle while a model request is in flight.
                    with self.path.open("ab", buffering=0) as handle:
                        self.write_bytes(handle, memoryview(data)[offset:])
                        os.fsync(handle.fileno())
                    return
                except OSError as error:
                    if os.name != "nt" or error.errno != errno.EINVAL:
                        raise
                    if attempt == 2:
                        self.replace_append(start, data)
                        return
                    time.sleep(0.25 * 2 ** attempt)

    def replace_append(self, start, data):
        with self.path.open("rb") as original:
            original.seek(start)
            appended = original.read(len(data) + 1)
        if self.path.stat().st_size < start or not data.startswith(appended):
            raise ValueError("Journal changed during append; refusing an unsafe replacement")
        temporary = self.path.with_name(self.path.name + ".append-" + uuid4().hex)
        prefix_hash = hashlib.sha256()
        with self.path.open("rb") as original, temporary.open("xb", buffering=0) as staged:
            copied = 0
            while copied < start:
                block = original.read(min(65536, start - copied))
                if not block:
                    raise ValueError("Journal prefix changed during recovery")
                prefix_hash.update(block)
                self.write_bytes(staged, block)
                copied += len(block)
            self.write_bytes(staged, data)
            os.fsync(staged.fileno())
        current_hash = hashlib.sha256()
        with self.path.open("rb") as current:
            remaining = start
            while remaining:
                block = current.read(min(65536, remaining))
                if not block:
                    raise ValueError("Journal prefix changed during recovery")
                current_hash.update(block)
                remaining -= len(block)
            current_tail = current.read(len(data) + 1)
        if current_hash.digest() != prefix_hash.digest() or current_tail != appended:
            raise ValueError("Journal changed during recovery; staged responses were retained")
        temporary.replace(self.path)

    @staticmethod
    def write_bytes(handle, data):
        offset = 0
        while offset < len(data):
            written = handle.write(memoryview(data)[offset:offset + 65536])
            if not written:
                raise OSError("Journal append made no progress")
            offset += written

    def close(self):
        pass


@contextmanager
def writer_lock(path):
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Another writer holds {path}; do not run two processes on this output") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def save_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(value, indent=2) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


class VllmClient:
    def __init__(self, model, endpoint_url, framework, max_tokens, timeout):
        parsed = urlsplit(endpoint_url)
        if (
            parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.port is not None
            or parsed.path.rstrip("/") or parsed.query or parsed.fragment
            or parsed.username or parsed.password
        ):
            raise ValueError("--endpoint-url must be an HTTP(S) host URL without a port or API path")
        self.model = MODELS[model]
        self.base_url = f"{endpoint_url.rstrip('/')}:{PORT_MAP[self.model]}"
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.temperature = temperature_for(framework, model)
        self.token_cache = None
        self.cache_locks = [threading.Lock() for _ in range(32)]
        self.cached_tokenize = lru_cache(maxsize=128)(self.tokenize)

    def enable_token_cache(self, directory):
        directory.mkdir(parents=True, exist_ok=True)
        self.token_cache = directory
        self.cached_tokenize.cache_clear()

    def tokenize(self, serialized_messages):
        url = self.base_url + "/tokenize"
        request = {"model": self.model, "messages": json.loads(serialized_messages),
                   "add_generation_prompt": True}
        key = hashlib.sha256(json.dumps(
            [url, request], ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest()
        with self.cache_locks[int(key[:2], 16) % len(self.cache_locks)]:
            path = self.token_cache / key[:2] / (key + ".json") if self.token_cache else None
            result = None
            if path is not None and path.exists():
                try:
                    cached = json.loads(path.read_text(encoding="utf-8"))
                    candidate = cached["response"]
                    digest = hashlib.sha256(json.dumps(
                        candidate, sort_keys=True, separators=(",", ":"),
                    ).encode("utf-8")).hexdigest()
                    if cached["request_sha256"] == key and cached["response_sha256"] == digest:
                        self.validate_tokens(candidate)
                        result = candidate
                except (ValueError, KeyError, TypeError):
                    pass
            if result is None:
                result = post_json(url, request, self.timeout)
                self.validate_tokens(result)
                if path is not None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    temporary = path.with_name(path.name + "." + uuid4().hex + ".tmp")
                    try:
                        cached = {
                            "request_sha256": key,
                            "response_sha256": hashlib.sha256(json.dumps(
                                result, sort_keys=True, separators=(",", ":"),
                            ).encode("utf-8")).hexdigest(),
                            "response": result,
                        }
                        with temporary.open("x", encoding="utf-8") as handle:
                            json.dump(cached, handle, separators=(",", ":"))
                            handle.write("\n")
                            handle.flush()
                            os.fsync(handle.fileno())
                        temporary.replace(path)
                    finally:
                        if temporary.exists():
                            temporary.unlink()
            return self.validate_tokens(result)

    def validate_tokens(self, result):
        if not isinstance(result, dict):
            raise ValueError("Invalid /tokenize response")
        tokens = result.get("tokens")
        maximum = result.get("max_model_len")
        if (
            not isinstance(tokens, list) or not tokens
            or any(type(token) is not int or token < 0 for token in tokens)
            or type(result.get("count")) is not int or result["count"] != len(tokens)
            or type(maximum) is not int or maximum <= 0
        ):
            raise ValueError("Invalid /tokenize tokens or context length")
        if len(tokens) + self.max_tokens > maximum:
            raise ValueError(
                f"Prompt has {len(tokens)} tokens plus {self.max_tokens} output tokens, exceeding {maximum}"
            )
        return tokens

    def format_prompt(self, row):
        serialized = json.dumps(messages_for(row), ensure_ascii=False, separators=(",", ":"))
        return self.cached_tokenize(serialized)

    def complete(self, prompts):
        payload = {
            "model": self.model, "prompt": prompts, "max_tokens": self.max_tokens, "n": 1,
            "add_special_tokens": False,
        }
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        return post_json(self.base_url + "/v1/completions", payload, self.timeout)


class TokenizationBuffer:
    def __init__(self, network, workers):
        self.network = network
        self.tasks = queue.Queue()
        self.stopped = threading.Event()
        self.threads = []

        def prepare():
            while not self.stopped.is_set():
                try:
                    row, future = self.tasks.get(timeout=0.1)
                except queue.Empty:
                    continue
                try:
                    if self.stopped.is_set():
                        future.cancel()
                    elif future.set_running_or_notify_cancel():
                        try:
                            future.set_result(network.format_prompt(row))
                        except BaseException as error:
                            future.set_exception(error)
                finally:
                    self.tasks.task_done()

        for index in range(workers):
            thread = threading.Thread(target=prepare, name=f"vllm-tokenize-{index}", daemon=True)
            thread.start()
            self.threads.append(thread)

    def submit(self, batch):
        futures = []
        for _, row in batch:
            future = Future()
            futures.append(future)
            self.tasks.put((row, future))
        return futures

    def result(self, futures):
        prompts = []
        try:
            for future in futures:
                while not future.done():
                    if self.stopped.wait(0.1):
                        raise CancelledError()
                prompts.append(future.result())
        except BaseException:
            for future in futures:
                future.cancel()
            raise
        return prompts

    def cancel(self):
        self.stopped.set()
        while True:
            try:
                _, future = self.tasks.get_nowait()
            except queue.Empty:
                break
            future.cancel()
            self.tasks.task_done()
        # In-flight tokenizer HTTP calls must not hold up Ctrl+C.
        for thread in self.threads:
            thread.join(timeout=0.1)


def result_rows(record):
    choices, tokens = ordered_choices(record["response"], len(record["rows"]))
    for row, choice in zip(record["rows"], choices, strict=True):
        if row["status"] not in TERMINAL:
            continue
        replacement = row.get("rerun_record")
        response = replacement["response"] if replacement else record["response"]
        yield {
            "row_index": row["row_index"], "model": record["model"], "status": row["status"],
            "finish_reason": choice["finish_reason"],
            "completed_at": replacement["finished_at"] if replacement else record["completed_at"],
            **row["metadata"], "completion": choice["text"],
            "message_sha256": row["message_sha256"], "temperature": record["temperature"],
            "batch_id": record["batch_id"], "response_id": response.get("id", ""),
            "batch_completion_tokens": response.get("usage", {}).get("completion_tokens", 0) if replacement else tokens,
        }


def restore_csv(journal_path, csv_path, input_rows):
    completed = {}
    empty_counts = {}
    temporary = csv_path.with_name(csv_path.name + ".rebuilding")
    original_size = journal_path.stat().st_size
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        for record in read_ledger(journal_path):
            for row in record["rows"]:
                index = row["row_index"]
                if type(index) is not int or not 0 <= index < input_rows or index in completed:
                    raise ValueError(f"Invalid or duplicate journal row index: {index}")
                if row["status"] == "empty_retry":
                    number = row["empty_response_number"]
                    if type(number) is not int or not 1 <= number <= 5:
                        raise ValueError("Invalid empty-response retry count in journal")
                    empty_counts[index] = number
                elif row["status"] in TERMINAL:
                    completed[index] = row["status"]
                    empty_counts.pop(index, None)
                else:
                    raise ValueError(f"Unknown journal status: {row['status']}")
            writer.writerows(result_rows(record))
        handle.flush()
        os.fsync(handle.fileno())
    if journal_path.stat().st_size != original_size:
        print("Discarded an incomplete final journal record; that unsaved batch remains pending.", file=sys.stderr)
    temporary.replace(csv_path)
    return completed, empty_counts


def run_batches(
    *, input_path, framework, model, output, endpoint_url="http://GCRSANDBOX468",
    batch_size=DEFAULT_BATCH_SIZE, limit=32, max_tokens=None, timeout=DEFAULT_TIMEOUT, dry_run=False, client=None,
    tokenizer_workers=DEFAULT_TOKENIZER_WORKERS, prefetch_batches=DEFAULT_PREFETCH_BATCHES,
):
    if framework not in DEFAULT_INPUTS or model not in MODELS:
        raise ValueError("Unsupported framework or model")
    if batch_size < 1 or limit < 0 or timeout <= 0:
        raise ValueError("batch-size/timeout must be positive and limit must be nonnegative")
    if tokenizer_workers < 1 or prefetch_batches < 1:
        raise ValueError("tokenizer-workers and prefetch-batches must be positive")
    max_tokens = MAX_TOKENS[framework] if max_tokens is None else max_tokens
    if max_tokens < 1:
        raise ValueError("max-tokens must be positive")
    network = client or VllmClient(model, endpoint_url, framework, max_tokens, timeout)
    armstrong_runs = {"armstrong.csv": 50, "armstrong-runs-0-9.csv": 10}
    allowed_runs = (range(armstrong_runs[input_path.name])
                    if framework == "armstrong" and input_path.name in armstrong_runs else None)
    print(f"Validating input CSV and fingerprint: {input_path}", flush=True)
    entry = inspect_csv(input_path, framework, allowed_runs)
    source_stat = input_path.stat()
    with input_path.open(encoding="utf-8", newline="") as handle:
        if tuple(next(csv.reader(handle))) != FIELDS:
            raise ValueError("Input must use the standard framework prompt CSV columns")
    planned = min(limit, entry["rows"]) if limit else entry["rows"]
    settings = {
        "version": 1, "framework": framework, "model": MODELS[model],
        "endpoint_url": endpoint_url.rstrip("/"), "port": PORT_MAP[MODELS[model]],
        "input": entry, "temperature": temperature_for(framework, model), "max_tokens": max_tokens,
        "prompt_format": "server_chat_template_token_ids",
    }
    if dry_run:
        report = dict(settings, planned_rows=planned, batch_size=batch_size, dry_run=True)
        print(json.dumps(report, indent=2), flush=True)
        return report

    output.mkdir(parents=True, exist_ok=True)
    journal_path = output / "responses.jsonl"
    csv_path = output / "results.csv"
    with writer_lock(output / ".writer.lock"):
        config_path = output / "run.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != settings:
                raise ValueError("Output has a different input/model/prompt format/sampling configuration; use a new output")
            if csv_path.exists() and not journal_path.exists():
                raise ValueError("Cannot resume results.csv without its authoritative responses.jsonl")
        else:
            if any((output / name).exists() for name in ("results.csv", "responses.jsonl", "attempts.jsonl")):
                raise ValueError("Existing results have no run.json; use a new output directory")
            save_json(config_path, settings)

        journal = Ledger(journal_path)
        attempts = None
        try:
            print(f"Restoring live CSV from the durable journal: {journal_path}", flush=True)
            completed, empty_counts = restore_csv(journal_path, csv_path, entry["rows"])
            attempts_path = output / "attempts.jsonl"
            if attempts_path.exists():
                previous_size = attempts_path.stat().st_size
                for _ in read_ledger(attempts_path):
                    pass
                if attempts_path.stat().st_size != previous_size:
                    print("Discarded an incomplete final attempt-log record.", file=sys.stderr)
            attempts = Ledger(attempts_path)
            initial_done = sum(index < planned for index in completed)
            finished = initial_done
            print(f"Planned {planned:,} rows; resuming {initial_done:,} completed rows; batch size {batch_size}.", flush=True)
            if isinstance(network, VllmClient):
                network.enable_token_cache(output / "token-cache")
            print(
                f"Prefetch enabled: {tokenizer_workers} tokenizer workers, "
                f"up to {prefetch_batches} next batches; prepared tokens cached for resume.",
                flush=True,
            )
            with csv_path.open("a", encoding="utf-8", newline="") as live:
                writer = csv.DictWriter(live, fieldnames=RESULT_FIELDS)

                def process(batch, prefetched, start_next):
                    nonlocal finished
                    current = input_path.stat()
                    if (current.st_size, current.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                        raise ValueError("Input changed during inference; stop editing the source CSV")
                    pending = batch
                    prompts = None
                    prefetch_started = False
                    while pending:
                        failures = 0
                        response = None
                        while True:
                            try:
                                if prompts is None:
                                    if prefetched is not None:
                                        prepared = prefetched
                                        prefetched = None
                                        prompts = tokenizer.result(prepared)
                                    else:
                                        prompts = tokenizer.result(tokenizer.submit(pending))
                                if not prefetch_started:
                                    start_next()
                                    prefetch_started = True
                                response = network.complete(prompts)
                                choices, _ = ordered_choices(response, len(pending))
                                if any(choice.get("finish_reason") not in {"stop", "length", "content_filter"} for choice in choices):
                                    raise ValueError("Invalid completion finish_reason")
                                break
                            except (HTTPError, URLError, TimeoutError, OSError, ValueError) as error:
                                status = error.code if isinstance(error, HTTPError) else None
                                transient = (
                                    isinstance(error, (URLError, TimeoutError)) and not isinstance(error, HTTPError)
                                ) or status in {408, 409, 424, 429} or (status is not None and status >= 500)
                                failures += 1
                                headers = getattr(error, "headers", None) or {}
                                delay = retry_seconds(headers, failures) if transient else None
                                detail = error.read().decode("utf-8", errors="replace") if isinstance(error, HTTPError) else str(error)
                                attempts.write({
                                    "at": utc_now(), "row_indices": [index for index, _ in pending],
                                    "status": "transient" if transient else "fatal", "http_status": status,
                                    "error": detail[:2000], "retry_after_seconds": delay, "raw_response": response,
                                })
                                print(f"Batch request failed: {detail[:1000]}", file=sys.stderr, flush=True)
                                if not transient:
                                    raise
                                print(f"Waiting {delay:g}s, then retrying the same pending rows.", file=sys.stderr, flush=True)
                                time.sleep(delay)
                        rows = []
                        retry = []
                        retry_prompts = []
                        for (index, row), choice, prompt in zip(pending, choices, prompts, strict=True):
                            number = empty_counts.get(index, 0)
                            if choice["finish_reason"] == "content_filter":
                                status = "refusal"
                            elif choice["finish_reason"] == "length":
                                status = "truncated"
                            elif choice["text"].strip():
                                status = "response"
                            else:
                                number += 1
                                status = "empty_retry" if framework == "wang" and number <= 5 else "empty_exhausted"
                            item = {
                                "row_index": index, "status": status, "empty_response_number": number,
                                "metadata": {field: row[field] for field in METADATA_FIELDS},
                                "message_sha256": hashlib.sha256(json.dumps(
                                    messages_for(row), ensure_ascii=False, separators=(",", ":"),
                                ).encode("utf-8")).hexdigest(),
                            }
                            rows.append(item)
                            if status == "empty_retry":
                                empty_counts[index] = number
                                retry.append((index, row))
                                retry_prompts.append(prompt)
                            else:
                                completed[index] = status
                                empty_counts.pop(index, None)
                        record = {
                            "batch_id": uuid4().hex, "completed_at": utc_now(), "model": MODELS[model],
                            "temperature": settings["temperature"], "rows": rows, "response": response,
                        }
                        journal.write(record)
                        writer.writerows(result_rows(record))
                        live.flush()
                        os.fsync(live.fileno())
                        finished += sum(item["status"] in TERMINAL for item in rows)
                        for item in rows:
                            if item["status"] in TERMINAL and item["status"] != "response":
                                print(
                                    f"Row {item['row_index']}: {item['status']}; raw response retained.",
                                    file=sys.stderr, flush=True,
                                )
                        print(f"Saved {finished:,}/{planned:,} rows to {csv_path}", flush=True)
                        pending = retry
                        prompts = retry_prompts
                        if pending:
                            time.sleep(min(60, 2 ** max(empty_counts[index] for index, _ in pending)))

                with input_path.open(encoding="utf-8", newline="") as source:
                    def batches():
                        batch = []
                        for index, row in enumerate(csv.DictReader(source)):
                            if index >= planned:
                                break
                            if index in completed:
                                continue
                            if None in row or any(value is None for value in row.values()):
                                raise ValueError(f"Malformed CSV row {index}")
                            batch.append((index, row))
                            if len(batch) == batch_size:
                                yield batch
                                batch = []
                        if batch:
                            yield batch

                    iterator = iter(batches())
                    tokenizer = TokenizationBuffer(network, tokenizer_workers)
                    buffered = deque()
                    try:
                        batch = next(iterator, None)
                        prefetched = None
                        source_error = None
                        while batch is not None:
                            def start_next():
                                nonlocal source_error
                                try:
                                    while len(buffered) < prefetch_batches and source_error is None:
                                        following = next(iterator, None)
                                        if following is None:
                                            break
                                        buffered.append((following, tokenizer.submit(following)))
                                except Exception as error:
                                    source_error = error

                            process(batch, prefetched, start_next)
                            if buffered:
                                batch, prefetched = buffered.popleft()
                            elif source_error is not None:
                                raise source_error
                            else:
                                batch = None
                    finally:
                        tokenizer.cancel()
                current = input_path.stat()
                if (current.st_size, current.st_mtime_ns) != (source_stat.st_size, source_stat.st_mtime_ns):
                    raise ValueError("Input changed during inference; restore the original source before resuming")
            statuses = Counter(status for index, status in completed.items() if index < planned)
            report = dict(settings, planned_rows=planned, resumed_rows=initial_done,
                          finished_rows=sum(statuses.values()), pending_rows=planned - sum(statuses.values()),
                          statuses=dict(statuses), batch_size=batch_size)
            save_json(output / "summary.json", report)
            print(json.dumps(report, indent=2), flush=True)
            return report
        finally:
            journal.close()
            if attempts:
                attempts.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework", choices=DEFAULT_INPUTS, required=True)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--input", type=Path, help="Override the framework's default CSV")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint-url", default="http://GCRSANDBOX468")
    parser.add_argument(
        "--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
        help="Prompts per request, not server concurrency (default: 2000)",
    )
    parser.add_argument("--limit", type=int, default=32, help="First N CSV rows; 0 means all rows")
    parser.add_argument("--max-tokens", type=int, help="Defaults: Armstrong 128, Wang/Yin 1024")
    parser.add_argument("--tokenizer-workers", type=int, default=DEFAULT_TOKENIZER_WORKERS,
                        help="Concurrent server tokenizer requests (default: 4)")
    parser.add_argument("--prefetch-batches", type=int, default=DEFAULT_PREFETCH_BATCHES,
                        help="Maximum next batches to tokenize ahead (default: 2)")
    parser.add_argument(
        "--timeout", type=float, default=DEFAULT_TIMEOUT,
        help="HTTP timeout in seconds (default: 7200 for large requests)",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    input_path = args.input or ROOT / "data" / "prompts" / DEFAULT_INPUTS[args.framework]
    try:
        report = run_batches(
            input_path=input_path, framework=args.framework, model=args.model, output=args.output,
            endpoint_url=args.endpoint_url, batch_size=args.batch_size, limit=args.limit,
            max_tokens=args.max_tokens, timeout=args.timeout, dry_run=args.dry_run,
            tokenizer_workers=args.tokenizer_workers, prefetch_batches=args.prefetch_batches,
        )
    except KeyboardInterrupt:
        print("Stopped. Rerun the same command to resume from durably saved responses.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as error:
        if isinstance(error, OSError) and error.errno == errno.EINVAL:
            traceback.print_exc()
        print(f"Inference stopped: {error}. Saved journal/CSV results are retained.", file=sys.stderr)
        return 1
    return 0 if args.dry_run or (
        report["pending_rows"] == 0
        and not report["statuses"].get("truncated") and not report["statuses"].get("empty_exhausted")
    ) else 1


if __name__ == "__main__":
    raise SystemExit(main())
