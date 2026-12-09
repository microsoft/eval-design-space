#!/usr/bin/env python3
"""Scalable, resumable async harness for running JSONL(.gz) chat-completion jobs on TRAPI.

Features:
- Groups identical payloads into batches of up to --max-n (default 40) to leverage
  shared-prefill parallel decoding, while expanding results 1-to-1 per original line_index.
- Crash-safe, append-only JSONL output with automatic resume (skips completed line_index).
- Adaptive AIMD concurrency + header-aware pacing using TRAPI / APIM rate-limit headers
  and Retry-After so the job runs as fast as the endpoint allows without triggering abuse penalties.
- Explicit per-request timeouts, bounded retries with jitter, and graceful SIGINT/SIGTERM handling.
"""

from __future__ import annotations

import argparse
import asyncio
import gzip
import hashlib
import json
import os
import random
import signal
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from azure.identity import (
    AzureCliCredential,
    ChainedTokenCredential,
    ManagedIdentityCredential,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    RateLimitError,
)

from run import MODELS

DEPLOYMENTS = tuple(deployment for deployment, _ in MODELS.values())

TRAPI_SCOPE = "api://trapi/.default"
DEFAULT_HOST = "https://trapi.research.microsoft.com"
DEFAULT_ENDPOINT_PATH = "/redmond/interactive/openai/v1"


class AsyncEntraTokenProvider:
    """Caches an Entra access token and refreshes it off the event loop before expiry."""

    def __init__(self, scope: str = TRAPI_SCOPE, refresh_margin_s: float = 300.0) -> None:
        self._scope = scope
        self._refresh_margin_s = refresh_margin_s
        self._credential = ChainedTokenCredential(
            AzureCliCredential(process_timeout=120),
            ManagedIdentityCredential(
                managed_identity_client_id=os.environ.get("DEFAULT_IDENTITY_CLIENT_ID"),
            ),
        )
        self._lock = asyncio.Lock()
        self._token: str | None = None
        self._expires_on: float = 0.0

    async def __call__(self) -> str:
        now = time.time()
        if self._token is not None and now < self._expires_on - self._refresh_margin_s:
            return self._token
        async with self._lock:
            now = time.time()
            if self._token is not None and now < self._expires_on - self._refresh_margin_s:
                return self._token
            access_token = await asyncio.to_thread(self._credential.get_token, self._scope)
            self._token = access_token.token
            self._expires_on = float(access_token.expires_on)
            return self._token


@dataclass
class BatchJob:
    batch_id: int
    payload: dict[str, Any]
    line_indices: list[int]
    attempts: int = 0


@dataclass
class RateState:
    """Tracks adaptive concurrency, global cooldowns, and live TRAPI rate-limit telemetry."""

    min_concurrency: int
    max_concurrency: int
    target_concurrency: float
    in_flight: int = 0
    pause_until: float = 0.0
    success_streak: int = 0

    completed_batches: int = 0
    completed_lines: int = 0
    failed_batches: int = 0
    failed_lines: int = 0
    rate_limit_hits: int = 0
    transient_errors: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_api_calls: int = 0

    last_apim_rem_req: int | None = None
    last_apim_rem_tok: int | None = None
    last_rl_rem_req: int | None = None
    last_rl_rem_tok: int | None = None
    last_abuse_penalty: str | None = None

    recent_latencies: list[float] = field(default_factory=list)
    _cond: asyncio.Condition = field(default_factory=asyncio.Condition)

    async def acquire(self, stop_event: asyncio.Event) -> bool:
        async with self._cond:
            while True:
                if stop_event.is_set():
                    return False
                now = time.monotonic()
                if now < self.pause_until:
                    wait_s = min(self.pause_until - now, 1.0)
                    try:
                        await asyncio.wait_for(self._cond.wait(), timeout=wait_s)
                    except asyncio.TimeoutError:
                        pass
                    continue
                if self.in_flight < max(self.min_concurrency, int(self.target_concurrency)):
                    self.in_flight += 1
                    return True
                try:
                    await asyncio.wait_for(self._cond.wait(), timeout=0.5)
                except asyncio.TimeoutError:
                    pass

    async def release(self) -> None:
        async with self._cond:
            self.in_flight = max(0, self.in_flight - 1)
            self._cond.notify_all()

    async def notify_stop(self) -> None:
        async with self._cond:
            self._cond.notify_all()

    def _parse_int(self, headers: Any, key: str) -> int | None:
        val = headers.get(key)
        if val is None:
            return None
        try:
            return int(float(val))
        except (ValueError, TypeError):
            return None

    async def on_success(self, headers: Any, latency_s: float) -> None:
        async with self._cond:
            self.recent_latencies.append(latency_s)
            if len(self.recent_latencies) > 100:
                self.recent_latencies = self.recent_latencies[-100:]

            apim_req = self._parse_int(headers, "x-apim-remaining-requests")
            apim_tok = self._parse_int(headers, "x-apim-remaining-tokens")
            rl_req = self._parse_int(headers, "x-ratelimit-remaining-requests")
            rl_tok = self._parse_int(headers, "x-ratelimit-remaining-tokens")
            abuse = headers.get("x-ratelimit-abusepenalty-active")

            if apim_req is not None:
                self.last_apim_rem_req = apim_req
            if apim_tok is not None:
                self.last_apim_rem_tok = apim_tok
            if rl_req is not None:
                self.last_rl_rem_req = rl_req
            if rl_tok is not None:
                self.last_rl_rem_tok = rl_tok
            if abuse is not None:
                self.last_abuse_penalty = str(abuse)

            # Proactive micro-pacing when remaining budget is nearly exhausted
            rem_reqs = [x for x in (apim_req, rl_req) if x is not None]
            rem_toks = [x for x in (apim_tok, rl_tok) if x is not None]
            min_rem_req = min(rem_reqs) if rem_reqs else None
            min_rem_tok = min(rem_toks) if rem_toks else None

            if (min_rem_req is not None and min_rem_req <= 2) or (
                min_rem_tok is not None and min_rem_tok < 2000
            ):
                reset_s = self._parse_int(headers, "x-ratelimit-reset-requests") or 0
                pace_s = max(0.5, min(float(reset_s), 5.0)) if reset_s > 0 else 1.5
                self.pause_until = max(self.pause_until, time.monotonic() + pace_s)
                self.target_concurrency = max(
                    float(self.min_concurrency), self.target_concurrency * 0.85
                )
                self.success_streak = 0
            else:
                # AIMD additive increase: +1 concurrency per full window of successes
                self.success_streak += 1
                if self.success_streak >= max(4, int(self.target_concurrency)):
                    self.target_concurrency = min(
                        float(self.max_concurrency), self.target_concurrency + 1.0
                    )
                    self.success_streak = 0

            self._cond.notify_all()

    async def on_rate_limit(self, headers: Any, attempt: int) -> float:
        async with self._cond:
            self.rate_limit_hits += 1
            self.success_streak = 0
            self.target_concurrency = max(
                float(self.min_concurrency), self.target_concurrency * 0.55
            )

            retry_after = None
            if headers is not None:
                for hdr in (
                    "retry-after",
                    "retry-after-ms",
                    "x-ratelimit-reset-requests",
                    "x-ratelimit-reset-tokens",
                ):
                    raw = headers.get(hdr)
                    if raw is not None:
                        try:
                            val = float(raw)
                            if hdr == "retry-after-ms":
                                val /= 1000.0
                            if val > 0:
                                retry_after = val
                                break
                        except ValueError:
                            pass

            if retry_after is None:
                retry_after = min(30.0, 2.0 * (1.7 ** min(attempt, 6)))
            wait_s = min(60.0, retry_after) + random.uniform(0.25, 1.25)
            self.pause_until = max(self.pause_until, time.monotonic() + wait_s)
            self._cond.notify_all()
            return wait_s

    async def on_transient_error(self, attempt: int) -> float:
        async with self._cond:
            self.transient_errors += 1
            self.success_streak = 0
            self.target_concurrency = max(
                float(self.min_concurrency), self.target_concurrency * 0.8
            )
            wait_s = min(30.0, 1.0 * (2.0 ** min(attempt, 5))) + random.uniform(0.1, 0.8)
            self._cond.notify_all()
            return wait_s


def open_text_maybe_gzip(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def load_completed_indices(output_path: Path) -> set[int]:
    completed: set[int] = set()
    if not output_path.exists():
        return completed

    corrupt_lines = 0
    with output_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                idx = obj.get("line_index")
                if isinstance(idx, int):
                    completed.add(idx)
            except json.JSONDecodeError:
                corrupt_lines += 1

    if corrupt_lines:
        print(
            f"[resume] Ignored {corrupt_lines} malformed/truncated line(s) in {output_path}",
            file=sys.stderr,
        )
    return completed


def build_batches(
    input_path: Path,
    completed: set[int],
    max_n: int,
    limit_lines: int | None,
    limit_batches: int | None,
    model_override: str | None,
) -> tuple[list[BatchJob], int, int]:
    """Reads input JSONL(.gz), filters out completed lines, and groups identical payloads."""
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    payload_by_key: dict[str, dict[str, Any]] = {}
    total_input_lines = 0
    skipped_completed = 0

    with open_text_maybe_gzip(input_path) as f:
        for line_index, raw_line in enumerate(f):
            if limit_lines is not None and line_index >= limit_lines:
                break
            raw_line = raw_line.strip()
            if not raw_line:
                continue
            total_input_lines += 1
            if line_index in completed:
                skipped_completed += 1
                continue

            payload = json.loads(raw_line)
            if model_override:
                payload["model"] = model_override
            if payload.get("model") not in DEPLOYMENTS:
                raise ValueError(f"Input line {line_index}: model is not a finalized TRAPI deployment.")

            canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            if key not in payload_by_key:
                payload_by_key[key] = payload
            grouped_indices[key].append(line_index)

    batches: list[BatchJob] = []
    batch_id = 0
    for key, indices in grouped_indices.items():
        payload = payload_by_key[key]
        for start in range(0, len(indices), max_n):
            chunk = indices[start : start + max_n]
            batches.append(BatchJob(batch_id=batch_id, payload=payload, line_indices=chunk))
            batch_id += 1
            if limit_batches is not None and len(batches) >= limit_batches:
                return batches, total_input_lines, skipped_completed

    return batches, total_input_lines, skipped_completed


async def run_harness(args: argparse.Namespace) -> int:
    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()
    error_path = output_path.with_suffix(output_path.suffix + ".errors.jsonl")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    host = os.environ.get("TRAPI_HOST", DEFAULT_HOST)
    endpoint = args.base_url or os.environ.get("OPENAI_BASE_URL", f"{host}{DEFAULT_ENDPOINT_PATH}")

    t_load = time.perf_counter()
    completed = load_completed_indices(output_path) if not args.no_resume else set()
    batches, total_input_lines, skipped_completed = build_batches(
        input_path=input_path,
        completed=completed,
        max_n=args.max_n,
        limit_lines=args.limit_lines,
        limit_batches=args.limit_batches,
        model_override=args.model,
    )
    remaining_lines = sum(len(b.line_indices) for b in batches)
    print(
        f"[init] Input: {input_path.name} ({total_input_lines:,} lines scanned in {time.perf_counter() - t_load:.2f}s)"
    )
    print(
        f"[init] Output: {output_path} | Already completed: {skipped_completed:,} | "
        f"Remaining: {remaining_lines:,} lines in {len(batches):,} API batches (max_n={args.max_n})"
    )
    print(
        f"[init] Endpoint: {endpoint} | Concurrency: init={args.initial_concurrency}, "
        f"range=[{args.min_concurrency}, {args.max_concurrency}] | Timeout: {args.timeout}s"
    )

    if not batches:
        print("[done] Nothing left to run.")
        return 0

    token_provider = AsyncEntraTokenProvider()
    # Warm up auth once before spawning workers so auth errors fail fast.
    await token_provider()

    client = AsyncOpenAI(
        base_url=endpoint,
        api_key=token_provider,
        timeout=args.timeout,
        max_retries=0,
    )

    state = RateState(
        min_concurrency=args.min_concurrency,
        max_concurrency=args.max_concurrency,
        target_concurrency=float(args.initial_concurrency),
    )

    queue: asyncio.Queue[BatchJob] = asyncio.Queue()
    for b in batches:
        queue.put_nowait(b)

    stop_event = asyncio.Event()
    write_lock = asyncio.Lock()
    start_time = time.monotonic()

    loop = asyncio.get_running_loop()
    sig_count = 0

    def handle_signal(sig_name: str) -> None:
        nonlocal sig_count
        sig_count += 1
        if sig_count == 1:
            print(
                f"\n[signal] Received {sig_name}; draining in-flight requests and flushing output...",
                file=sys.stderr,
            )
            stop_event.set()
            loop.create_task(state.notify_stop())
        else:
            print(f"\n[signal] Second {sig_name}; exiting immediately.", file=sys.stderr)
            os._exit(130)

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, handle_signal, sig.name)
        except NotImplementedError:
            pass

    out_mode = "w" if args.no_resume else "a"
    out_file = output_path.open(out_mode, encoding="utf-8")
    err_file = error_path.open("a", encoding="utf-8")

    async def write_results(records: list[dict[str, Any]]) -> None:
        payload_text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
        async with write_lock:
            out_file.write(payload_text)
            out_file.flush()

    async def write_error(record: dict[str, Any]) -> None:
        payload_text = json.dumps(record, ensure_ascii=False) + "\n"
        async with write_lock:
            err_file.write(payload_text)
            err_file.flush()

    async def worker() -> None:
        while not stop_event.is_set():
            try:
                job = queue.get_nowait()
            except asyncio.QueueEmpty:
                return

            try:
                while not stop_event.is_set():
                    acquired = await state.acquire(stop_event)
                    if not acquired:
                        return

                    req_kwargs = dict(job.payload)
                    n_req = len(job.line_indices)
                    if n_req > 1:
                        req_kwargs["n"] = n_req
                    if args.max_tokens is not None:
                        req_kwargs["max_tokens"] = args.max_tokens

                    t0 = time.perf_counter()
                    sleep_s = 0.0
                    done_job = False
                    try:
                        state.total_api_calls += 1
                        raw = await client.chat.completions.with_raw_response.create(**req_kwargs)
                        latency_s = time.perf_counter() - t0
                        parsed = raw.parse()
                        await state.on_success(raw.headers, latency_s)

                        choices = sorted(parsed.choices, key=lambda c: c.index)
                        if len(choices) != n_req:
                            raise RuntimeError(
                                f"Expected {n_req} choices, got {len(choices)}"
                            )

                        usage = parsed.usage
                        p_tok = usage.prompt_tokens if usage else None
                        c_tok = usage.completion_tokens if usage else None
                        t_tok = usage.total_tokens if usage else None
                        if p_tok:
                            state.total_prompt_tokens += p_tok
                        if c_tok:
                            state.total_completion_tokens += c_tok

                        ts = datetime.now(timezone.utc).isoformat()
                        records = [
                            {
                                "line_index": line_idx,
                                "model": job.payload.get("model"),
                                "response_model": parsed.model,
                                "request_id": parsed.id,
                                "choice_index": choice.index,
                                "batch_n": n_req,
                                "content": choice.message.content,
                                "finish_reason": choice.finish_reason,
                                "latency_s": round(latency_s, 3),
                                "prompt_tokens": p_tok,
                                "completion_tokens": c_tok,
                                "total_tokens": t_tok,
                                "timestamp": ts,
                            }
                            for line_idx, choice in zip(job.line_indices, choices)
                        ]
                        if getattr(args, "save_raw_response", False):
                            raw_response = parsed.model_dump(mode="json")
                            for record in records:
                                record["raw_response"] = raw_response
                        await write_results(records)
                        state.completed_batches += 1
                        state.completed_lines += n_req
                        done_job = True

                    except RateLimitError as e:
                        job.attempts += 1
                        headers = e.response.headers if getattr(e, "response", None) is not None else None
                        wait_s = await state.on_rate_limit(headers, job.attempts)
                        if job.attempts > args.max_retries:
                            state.failed_batches += 1
                            state.failed_lines += n_req
                            await write_error(
                                {
                                    "batch_id": job.batch_id,
                                    "line_indices": job.line_indices,
                                    "error_type": type(e).__name__,
                                    "error": str(e),
                                    "attempts": job.attempts,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                }
                            )
                            done_job = True
                        else:
                            sleep_s = wait_s

                    except (APITimeoutError, APIConnectionError, APIStatusError, RuntimeError) as e:
                        # Non-retryable 4xx (except 408/429)
                        status_code = getattr(e, "status_code", None)
                        if isinstance(e, APIStatusError) and status_code is not None and 400 <= status_code < 500 and status_code not in (408, 429):
                            state.failed_batches += 1
                            state.failed_lines += n_req
                            await write_error(
                                {
                                    "batch_id": job.batch_id,
                                    "line_indices": job.line_indices,
                                    "status_code": status_code,
                                    "body": getattr(e, "body", None),
                                    "error_type": type(e).__name__,
                                    "error": str(e),
                                    "attempts": job.attempts + 1,
                                    "timestamp": datetime.now(timezone.utc).isoformat(),
                                }
                            )
                            done_job = True
                        else:
                            job.attempts += 1
                            wait_s = await state.on_transient_error(job.attempts)
                            if job.attempts > args.max_retries:
                                state.failed_batches += 1
                                state.failed_lines += n_req
                                await write_error(
                                    {
                                        "batch_id": job.batch_id,
                                        "line_indices": job.line_indices,
                                        "status_code": status_code,
                                        "error_type": type(e).__name__,
                                        "error": str(e),
                                        "attempts": job.attempts,
                                        "timestamp": datetime.now(timezone.utc).isoformat(),
                                    }
                                )
                                done_job = True
                            else:
                                sleep_s = wait_s

                    finally:
                        await state.release()

                    if done_job:
                        break
                    if sleep_s > 0 and not stop_event.is_set():
                        await asyncio.sleep(sleep_s)
            finally:
                queue.task_done()

    async def reporter() -> None:
        while not stop_event.is_set():
            await asyncio.sleep(args.report_interval)
            elapsed = max(time.monotonic() - start_time, 1e-6)
            done_b = state.completed_batches + state.failed_batches
            done_l = state.completed_lines + state.failed_lines
            pct = (100.0 * done_l / remaining_lines) if remaining_lines else 100.0
            rpm = state.completed_batches / elapsed * 60.0
            lps = state.completed_lines / elapsed
            avg_lat = (
                sum(state.recent_latencies) / len(state.recent_latencies)
                if state.recent_latencies
                else 0.0
            )
            eta_s = (remaining_lines - done_l) / lps if lps > 0 else float("inf")
            eta_str = f"{eta_s / 60.0:.1f}m" if eta_s < 360000 else "?"
            print(
                f"[progress] lines={done_l:,}/{remaining_lines:,} ({pct:5.1f}%) | "
                f"batches={done_b:,}/{len(batches):,} | "
                f"rpm={rpm:5.1f} | lines/s={lps:6.1f} | avg_lat={avg_lat:.2f}s | "
                f"conc={int(state.target_concurrency)} (inflight={state.in_flight}) | "
                f"rem_req={state.last_apim_rem_req}/{state.last_rl_rem_req} | "
                f"429s={state.rate_limit_hits} errs={state.transient_errors} fail={state.failed_batches} | "
                f"eta={eta_str}",
                flush=True,
            )

    worker_count = min(args.max_concurrency, len(batches))
    reporter_task = asyncio.create_task(reporter())
    workers = [asyncio.create_task(worker()) for _ in range(worker_count)]

    try:
        await asyncio.gather(*workers)
    finally:
        stop_event.set()
        reporter_task.cancel()
        try:
            await reporter_task
        except asyncio.CancelledError:
            pass
        out_file.flush()
        out_file.close()
        err_file.flush()
        err_file.close()
        await client.close()

    elapsed = max(time.monotonic() - start_time, 1e-6)
    rpm = state.completed_batches / elapsed * 60.0
    lps = state.completed_lines / elapsed
    print(
        f"[summary] Finished in {elapsed:.1f}s | "
        f"lines_ok={state.completed_lines:,} lines_fail={state.failed_lines:,} | "
        f"batches_ok={state.completed_batches:,}/{len(batches):,} | "
        f"avg_rpm={rpm:.1f} | avg_lines/s={lps:.1f} | "
        f"tokens_in={state.total_prompt_tokens:,} tokens_out={state.total_completion_tokens:,} | "
        f"429s={state.rate_limit_hits} transient_errs={state.transient_errors}"
    )
    if state.failed_batches > 0:
        print(f"[summary] Failed batches logged to {error_path}", file=sys.stderr)
        return 1
    return 0


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scalable async TRAPI runner for JSONL(.gz) chat-completion jobs."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Input .jsonl or .jsonl.gz file",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output expanded .jsonl file (1 line per original line_index)",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="Override TRAPI base URL (defaults to OPENAI_BASE_URL or redmond/interactive/openai/v1)",
    )
    parser.add_argument(
        "--model",
        choices=DEPLOYMENTS,
        default=None,
        help="Optional model override (defaults to the model field in each input record)",
    )
    parser.add_argument(
        "--max-n",
        type=int,
        default=40,
        help="Max duplicate prompts to pack into a single n=X request (set to 1 to disable batching)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional max_tokens cap to pass on each request",
    )
    parser.add_argument(
        "--save-raw-response",
        action="store_true",
        help="Retain provider responses for exact-ID checkpoint imports",
    )
    parser.add_argument(
        "--initial-concurrency",
        type=int,
        default=12,
        help="Starting number of concurrent in-flight requests",
    )
    parser.add_argument(
        "--min-concurrency",
        type=int,
        default=1,
        help="Minimum concurrency floor after backoffs",
    )
    parser.add_argument(
        "--max-concurrency",
        type=int,
        default=48,
        help="Maximum concurrency ceiling for AIMD ramp-up",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=45.0,
        help="Per-request timeout in seconds",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=8,
        help="Max retries per batch on 429 / 5xx / timeout",
    )
    parser.add_argument(
        "--report-interval",
        type=float,
        default=5.0,
        help="Seconds between progress log lines",
    )
    parser.add_argument(
        "--limit-lines",
        type=int,
        default=None,
        help="Only scan the first N input lines (useful for smoke tests)",
    )
    parser.add_argument(
        "--limit-batches",
        type=int,
        default=None,
        help="Only run the first N API batches (useful for smoke tests)",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Overwrite output file instead of resuming from completed line_index entries",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    if args.max_n < 1:
        raise SystemExit("--max-n must be >= 1")
    if args.min_concurrency < 1 or args.min_concurrency > args.max_concurrency:
        raise SystemExit("Require 1 <= --min-concurrency <= --max-concurrency")
    raise SystemExit(asyncio.run(run_harness(args)))


if __name__ == "__main__":
    main()
