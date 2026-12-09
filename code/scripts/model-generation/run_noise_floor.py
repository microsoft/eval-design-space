"""Resume each fixed-input noise-floor repeat independently, without batching."""

import argparse
import json
from pathlib import Path

import run as runner


def run_repeats(client, manifest, snapshot_root, output, sources=(), rpm=13333):
    reports = []
    for repeat in range(25):
        for framework in ("armstrong", "wang", "yin"):
            relative = Path(f"experiment-{repeat:02d}") / framework
            checkpoints = []
            for root in sources:
                source = root / relative
                files = [source / name for name in ("run.json", "responses.jsonl", "attempts.jsonl")]
                if any(path.exists() for path in files):
                    if not all(path.is_file() for path in files):
                        raise ValueError(f"Incomplete noise-floor checkpoint: {source}")
                    checkpoints.append(source)
            print(json.dumps({"event": "noise_floor_framework", "repeat": repeat,
                              "framework": framework}), flush=True)
            report = runner.run(
                client, input_path=snapshot_root / manifest["dataset_id"]
                / manifest["frameworks"][framework]["file"], manifest=manifest,
                framework=framework, model="gpt4o-mini", output=output / relative,
                limit=0, rpm=rpm, resume_from=checkpoints)
            reports.append(report)
            if report["pending_rows"] or report["fatal_errors"] or report["statuses"].get("empty_exhausted"):
                raise RuntimeError(f"Noise-floor run incomplete: {relative}")
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--snapshot-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume-root", type=Path, action="append", default=[])
    parser.add_argument("--rpm", type=float, default=13333)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    client = runner.make_client(48)
    try:
        run_repeats(client, manifest, args.snapshot_root, args.output, args.resume_root, args.rpm)
    finally:
        client.close()


if __name__ == "__main__":
    main()
