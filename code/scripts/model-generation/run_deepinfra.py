"""Concurrent DeepInfra inference; preview by default, --execute to spend money."""

import argparse
import asyncio
from collections import Counter
from contextlib import AsyncExitStack, ExitStack
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time
from urllib.request import urlopen

from run import ROOT, WriterLock, messages_for, read_ledger, retry_seconds, temperature_for, utc_now, verify_input


BASE_URL = "https://api.deepinfra.com/v1/openai"
CATALOG_URL = "https://api.deepinfra.com/models/list"
MODELS = {
    "mistral-small-24b": "mistralai/Mistral-Small-24B-Instruct-2501",
}
MAX_TOKENS = {"armstrong": 1024, "wang": 1024, "yin": 1024}
TERMINAL = {"response", "refusal", "empty_exhausted"}


def emit(record):
    print(json.dumps(record, ensure_ascii=True), flush=True)


def message_hash(row):
    return hashlib.sha256(json.dumps(
        messages_for(row), ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def saved_token_budget_matches(framework, saved, requested):
    return type(saved) is int and (
        saved == requested or framework == "armstrong" and saved == 128 and requested == 1024
    )


def resume_settings_match(saved, requested):
    if saved == requested:
        return True
    legacy = {**requested}
    if requested.get("provider") == "deepinfra" and requested.get("framework") == "armstrong":
        if requested.get("max_tokens") != 1024:
            return False
        legacy["max_tokens"] = 128
    else:
        return False
    return saved == legacy


def check_models(models, deployments, catalog=None):
    if catalog is None:
        with urlopen(CATALOG_URL, timeout=30) as response:
            catalog = json.load(response)
    available = {item["model_name"]: item for item in catalog}
    for model in models:
        if model in deployments:
            continue
        item = available.get(MODELS[model])
        if item is None or item.get("deprecated"):
            raise ValueError(
                f"{MODELS[model]} is absent or deprecated in DeepInfra's public catalog. "
                "No checkpoint substitution is allowed. Create a private deployment "
                "of this exact checkpoint and pass "
                f"--deployment {model}=YOUR_DEPLOYMENT_ID."
            )


class Gate:
    """One adaptive concurrency budget shared by all frameworks for a model."""

    def __init__(self, maximum, initial):
        self.maximum = maximum
        self.target = min(initial, maximum)
        self.active = 0
        self.cooldown = 0
        self.last_backoff = -math.inf
        self.streak = 0
        self.condition = asyncio.Condition()

    async def acquire(self):
        async with self.condition:
            while True:
                delay = self.cooldown - time.monotonic()
                if delay <= 0 and self.active < self.target:
                    self.active += 1
                    return time.monotonic()
                try:
                    await asyncio.wait_for(self.condition.wait(), timeout=max(0.01, delay) if delay > 0 else None)
                except asyncio.TimeoutError:
                    pass

    async def release(self, started, delay=None):
        async with self.condition:
            self.active -= 1
            if delay is not None:
                now = time.monotonic()
                self.cooldown = max(self.cooldown, now + delay)
                # Failures already in flight belong to the same throttled cohort.
                if started > self.last_backoff:
                    self.target = max(1, int(self.target * 0.7))
                    self.last_backoff = now
                self.streak = 0
            else:
                self.streak += 1
                if self.streak >= self.target:
                    self.target = min(self.maximum, self.target + max(1, self.target // 4))
                    self.streak = 0
            self.condition.notify_all()


class State:
    def __init__(self, output, settings, planned):
        self.output = output
        self.settings = settings
        self.planned = planned
        self.completed = {}
        self.empty_counts = Counter()
        self.counts = Counter()
        self.new = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.started = time.monotonic()
        self.last_progress = self.started
        self.handles = {}
        config = output / "run.json"
        update_config = False
        if config.exists():
            saved = json.loads(config.read_text(encoding="utf-8"))
            if not resume_settings_match(saved, settings):
                raise ValueError(f"{output}: input, provider, checkpoint, or sampling settings differ.")
            update_config = saved != settings
        elif any((output / name).exists() for name in ("responses.jsonl", "attempts.jsonl")):
            raise ValueError(f"{output}: existing ledgers have no run.json.")
        else:
            save_json(config, settings)
        for record in read_ledger(output / "responses.jsonl"):
            index = record["row_index"]
            if (type(index) is not int or not 0 <= index < settings["input"]["rows"]
                    or index in self.completed or record["status"] not in TERMINAL
                    or record.get("provider") != "deepinfra"
                    or record.get("deployment") != settings["deployment"]
                    or not saved_token_budget_matches(
                        settings["framework"], record.get("max_tokens"), settings["max_tokens"],
                    )):
                raise ValueError(f"{output}: invalid or duplicate saved response.")
            self.completed[index] = record["message_sha256"]
            if index < planned:
                self.counts[record["status"]] += 1
        for record in read_ledger(output / "attempts.jsonl"):
            if record["status"] == "empty" and record["row_index"] not in self.completed:
                self.empty_counts[record["row_index"]] += 1
        self.initial = sum(self.counts.values())
        if update_config:
            save_json(config, settings)

    def report(self):
        elapsed = time.monotonic() - self.started
        return {
            "provider": "deepinfra", "model": self.settings["model"],
            "framework": self.settings["framework"], "planned_rows": self.planned,
            "resumed_rows": self.initial, "new_rows": self.new,
            "finished_rows": sum(self.counts.values()), "statuses": dict(self.counts),
            "pending_rows": self.planned - sum(self.counts.values()),
            "new_prompt_tokens": self.input_tokens, "new_completion_tokens": self.output_tokens,
            "elapsed_seconds": round(elapsed, 2),
            "new_rows_per_second": round(self.new / elapsed, 3) if elapsed else 0,
        }

    def close(self):
        for handle in self.handles.values():
            handle.close()


def commit(records):
    touched = set()
    for state, ledger, record in records:
        if ledger not in state.handles:
            state.handles[ledger] = (state.output / ledger).open("a", encoding="utf-8", newline="\n")
        handle = state.handles[ledger]
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        touched.add(handle)
    for handle in touched:
        handle.flush()
        os.fsync(handle.fileno())


async def write_loop(queue):
    stopping = False
    while not stopping:
        item = await queue.get()
        if item is None:
            queue.task_done()
            return
        batch = [item]
        for _ in range(63):
            try:
                item = queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if item is None:
                stopping = True
                queue.task_done()
                break
            batch.append(item)
        await asyncio.to_thread(commit, batch)
        for state, ledger, record in batch:
            if ledger == "responses.jsonl":
                index = record["row_index"]
                if index in state.completed:
                    raise ValueError(f"Duplicate completed row {index}")
                state.completed[index] = record["message_sha256"]
                state.counts[record["status"]] += 1
                state.new += 1
                usage = record.get("response", {}).get("usage") or {}
                state.input_tokens += usage.get("prompt_tokens", 0)
                state.output_tokens += usage.get("completion_tokens", 0)
                now = time.monotonic()
                if now - state.last_progress >= 10 or sum(state.counts.values()) == state.planned:
                    emit({"event": "progress", **state.report()})
                    state.last_progress = now
            queue.task_done()


def next_rows(reader, start, stop, count=64):
    result = []
    for index in range(start, min(start + count, stop)):
        try:
            row = next(reader)
        except StopIteration:
            raise ValueError("CSV has fewer rows than its manifest.") from None
        if (None in row or any(value is None for value in row.values())
                or not row.get("user_prompt", "").strip()):
            raise ValueError(f"Malformed prompt at original row {index}")
        result.append((index, row))
    return result


async def produce(states, queues, paths):
    csv.field_size_limit(16 * 1024 * 1024)
    with ExitStack() as stack:
        readers = {}
        offsets = {}
        snapshots = {}
        for framework, path in paths.items():
            readers[framework] = csv.DictReader(stack.enter_context(path.open(encoding="utf-8-sig", newline="")))
            offsets[framework] = 0
            info = path.stat()
            snapshots[framework] = info.st_size, info.st_mtime_ns
        while readers:
            for framework in list(readers):
                info = paths[framework].stat()
                if (info.st_size, info.st_mtime_ns) != snapshots[framework]:
                    raise ValueError(f"{paths[framework]} changed during inference.")
                selected = [state for (fw, _), state in states.items() if fw == framework]
                planned = selected[0].planned
                rows = await asyncio.to_thread(next_rows, readers[framework], offsets[framework], planned)
                for index, row in rows:
                    if row["framework"] != framework:
                        raise ValueError(f"Unexpected framework at row {index}")
                    digest = message_hash(row)
                    for state in selected:
                        if index in state.completed:
                            if state.completed[index] != digest:
                                raise ValueError(f"Saved prompt identity differs at row {index}")
                            continue
                        await queues[state.settings["model"]].put((state, index, row, digest))
                offsets[framework] += len(rows)
                if offsets[framework] == planned:
                    del readers[framework]


class ProviderFailure(RuntimeError):
    pass


async def request_one(client, gate, state, index, row, digest, records, timeout, retries):
    import httpx

    settings = state.settings
    payload = {
        "model": settings["deployment"], "messages": messages_for(row),
        "max_tokens": settings["max_tokens"],
    }
    if settings["temperature"] is not None:
        payload["temperature"] = settings["temperature"]
    body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if len(body) >= 1024:
        body = gzip.compress(body, compresslevel=1)
        headers["Content-Encoding"] = "gzip"
    base = {
        "row_index": index, "provider": "deepinfra", "endpoint": BASE_URL,
        "model": settings["model"], "deployment": settings["deployment"],
        "temperature": settings["temperature"], "max_tokens": settings["max_tokens"],
        "metadata": {key: value for key, value in row.items() if key not in {"system_prompt", "user_prompt"}},
        "message_sha256": digest,
    }
    failures = 0
    empty = state.empty_counts[index]
    empty_limit = 6 if settings["framework"] == "wang" else 1
    while empty < empty_limit:
        started = await gate.acquire()
        delay = None
        retry = False
        try:
            response = await asyncio.wait_for(
                client.post(BASE_URL + "/chat/completions", content=body, headers=headers),
                timeout=timeout,
            )
            status = response.status_code
            if status != 200:
                retry = status in {408, 409, 424, 429} or status >= 500
                failures += 1
                if retry:
                    delay = retry_seconds(response.headers, failures) + random.uniform(0, 0.5)
                await records.put((state, "attempts.jsonl", {
                    "row_index": index, "at": utc_now(), "http_status": status,
                    "status": "transient" if retry else "fatal", "retry_after_seconds": delay,
                }))
                if not retry or failures > retries:
                    raise ProviderFailure(f"{settings['model']}: HTTP {status}; stopped with unfinished rows resumable.")
            else:
                data = response.json()
        except (httpx.RequestError, asyncio.TimeoutError) as error:
            failures += 1
            retry = True
            delay = min(60, 2 ** min(failures, 6)) + random.uniform(0, 0.5)
            await records.put((state, "attempts.jsonl", {
                "row_index": index, "at": utc_now(), "status": "transient",
                "error_type": type(error).__name__, "retry_after_seconds": delay,
            }))
            if failures > retries:
                raise ProviderFailure(f"{settings['model']}: network retry limit reached; resume the same command.") from None
        finally:
            await gate.release(started, delay)
        if retry:
            continue
        choices = data.get("choices") if isinstance(data, dict) else None
        if (not isinstance(choices, list) or len(choices) != 1
                or choices[0].get("index") != 0
                or choices[0].get("finish_reason") not in {"stop", "length", "content_filter"}):
            raise ProviderFailure("Unexpected completion response; refusing to mark the prompt completed.")
        choice = choices[0]
        message = choice.get("message") or {}
        content = message.get("content")
        refusal = bool(message.get("refusal")) or choice["finish_reason"] == "content_filter"
        if refusal or isinstance(content, str) and content.strip():
            await records.put((state, "responses.jsonl", {
                **base, "finished_at": utc_now(), "status": "refusal" if refusal else "response",
                "response": data,
            }))
            return
        empty += 1
        await records.put((state, "attempts.jsonl", {
            "row_index": index, "at": utc_now(), "status": "empty",
            "empty_response_number": empty, "response": data,
        }))
    await records.put((state, "responses.jsonl", {
        **base, "finished_at": utc_now(), "status": "empty_exhausted",
        **({"response": data} if "data" in locals() else {}),
    }))


async def execute(states, paths, key, concurrency, initial, timeout, retries, client_factory=None):
    import httpx

    models = sorted({model for _, model in states})
    queues = {model: asyncio.Queue(maxsize=concurrency * 2) for model in models}
    records = asyncio.Queue(maxsize=concurrency * len(models) * 2)
    gates = {model: Gate(concurrency, initial) for model in models}
    async with AsyncExitStack() as stack:
        clients = {}
        for model in models:
            clients[model] = []
            # httpx caps HTTP/2 multiplexing at 100 streams per connection.
            for _ in range(math.ceil(concurrency / 100)):
                client = (client_factory(model) if client_factory else httpx.AsyncClient(
                    http2=True, headers={"Authorization": f"Bearer {key}"},
                    timeout=httpx.Timeout(timeout, connect=10, pool=30),
                    follow_redirects=False,
                ))
                clients[model].append(await stack.enter_async_context(client))

        async def worker(model, client):
            while True:
                item = await queues[model].get()
                try:
                    if item is None:
                        return
                    state, index, row, digest = item
                    await request_one(client, gates[model], state, index, row, digest, records, timeout, retries)
                finally:
                    queues[model].task_done()

        async def feed():
            await produce(states, queues, paths)
            for model in models:
                for _ in range(concurrency):
                    await queues[model].put(None)

        writer = asyncio.create_task(write_loop(records))
        tasks = [asyncio.create_task(feed())]
        tasks.extend(
            asyncio.create_task(worker(model, clients[model][index % len(clients[model])]))
            for model in models for index in range(concurrency)
        )
        network = asyncio.gather(*tasks)
        try:
            done, _ = await asyncio.wait((network, writer), return_when=asyncio.FIRST_COMPLETED)
            if writer in done:
                await writer
                raise RuntimeError("The journal writer stopped unexpectedly.")
            await network
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await asyncio.gather(network, return_exceptions=True)
            # Drain received responses even after authentication/retry/interrupt failure.
            if not writer.done():
                stopping = asyncio.create_task(records.put(None))
                await asyncio.wait((stopping, writer), return_when=asyncio.FIRST_COMPLETED)
                if not stopping.done():
                    stopping.cancel()
                await asyncio.gather(stopping, return_exceptions=True)
            await writer
    return [state.report() for state in states.values()]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append", help="Repeat; default: both requested models")
    parser.add_argument("--framework", choices=MAX_TOKENS, action="append", help="Repeat; default: all three")
    parser.add_argument("--manifest", type=Path, default=ROOT / "inputs" / "manifest.json")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "prompts")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "deepinfra")
    parser.add_argument("--limit", type=int, default=10, help="First N original rows per framework and model; 0 = full experiment")
    parser.add_argument("--concurrency", type=int, default=200, help="Combined per-model ceiling across all frameworks")
    parser.add_argument("--initial-concurrency", type=int, default=32)
    parser.add_argument("--timeout", type=float, default=120, help="Whole-request deadline in seconds")
    parser.add_argument("--retries", type=int, default=8, help="Bounded transient retries per prompt")
    parser.add_argument("--deployment", action="append", default=[], metavar="MODEL=ID",
                        help="Private deployment of the exact selected checkpoint, not a substitute model")
    parser.add_argument("--check-models", action="store_true", help="Check public availability without generating responses")
    parser.add_argument("--execute", action="store_true", help="Authorize paid requests; otherwise preview only")
    args = parser.parse_args(argv)
    if (args.limit < 0 or args.concurrency < 1 or args.initial_concurrency < 1
            or not math.isfinite(args.timeout) or args.timeout <= 0 or args.retries < 0):
        parser.error("Invalid limit, concurrency, timeout, or retry count")
    return args


def main(argv=None):
    args = parse_args(argv)
    models = list(dict.fromkeys(args.model or MODELS))
    frameworks = list(dict.fromkeys(args.framework or MAX_TOKENS))
    deployments = {}
    for item in args.deployment:
        model, separator, identifier = item.partition("=")
        if (not separator or model not in models or not identifier
                or any(not (char.isalnum() or char in "-_") for char in identifier)
                or model in deployments):
            raise ValueError("--deployment must be a selected MODEL=ID with a plain deployment identifier")
        deployments[model] = identifier
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries, paths = {}, {}
    for framework in frameworks:
        entry = manifest["frameworks"][framework]
        if (Path(entry["file"]).name != entry["file"] or "/" in entry["file"] or "\\" in entry["file"]
                or type(entry["rows"]) is not int or entry["rows"] < 1):
            raise ValueError("Invalid input manifest")
        entries[framework] = entry
        paths[framework] = args.input_dir / entry["file"]
    if args.check_models or args.execute:
        check_models(models, deployments)
    planned = {framework: min(entry["rows"], args.limit) if args.limit else entry["rows"]
               for framework, entry in entries.items()}
    emit({"event": "plan", "execute": args.execute, "models": {model: MODELS[model] for model in models},
          "rows_per_model": planned, "total_planned_requests": sum(planned.values()) * len(models),
          "per_model_max_concurrency": args.concurrency, "output": str(args.output),
          "sampling": {fw: {"temperature": temperature_for(fw, ""),
                            "max_tokens": MAX_TOKENS[fw]} for fw in frameworks}})
    if not args.execute:
        return
    key = os.environ.get("DEEPINFRA_API_KEY", "").strip()
    if not key:
        raise ValueError("Set DEEPINFRA_API_KEY in the environment. Never pass it on the command line.")
    for framework in frameworks:
        verify_input(paths[framework], entries[framework])
    states = {}
    with ExitStack() as locks:
        try:
            args.output.mkdir(parents=True, exist_ok=True)
            for model in models:
                lock = WriterLock(args.output / f".{model}.writer.lock")
                locks.callback(lock.close)
            for framework in frameworks:
                for model in models:
                    directory = args.output / framework / model
                    directory.mkdir(parents=True, exist_ok=True)
                    lock = WriterLock(directory / ".writer.lock")
                    locks.callback(lock.close)
                    settings = {
                        "version": 1, "provider": "deepinfra", "endpoint": BASE_URL,
                        "framework": framework, "model": model, "checkpoint": MODELS[model],
                        "deployment": "deploy_id:" + deployments[model] if model in deployments else MODELS[model],
                        "input": entries[framework], "temperature": temperature_for(framework, model),
                        "max_tokens": MAX_TOKENS[framework], "wang_empty_retries": 5,
                        "prompt_format": "provider_chat_template", "service_tier": "default",
                    }
                    states[framework, model] = State(directory, settings, planned[framework])
            asyncio.run(execute(states, paths, key, args.concurrency, args.initial_concurrency,
                                args.timeout, args.retries))
        finally:
            for state in states.values():
                state.close()
                save_json(state.output / "summary.json", state.report())


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Stopped. Rerun the same command to resume durable responses.", flush=True)
        raise SystemExit(130)
    except (ValueError, RuntimeError, OSError, KeyError) as error:
        print(f"Stopped: {error}", flush=True)
        raise SystemExit(1)
