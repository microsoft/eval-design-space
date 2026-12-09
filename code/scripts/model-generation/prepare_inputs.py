"""Validate CSVs and fingerprint the exact, model-independent input snapshot."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
FRAMEWORKS = ("armstrong", "wang", "yin")


class HashingReader(io.RawIOBase):
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
        return size


def inspect_csv(path, framework, allowed_runs=None):
    csv.field_size_limit(16 * 1024 * 1024)
    before = path.stat()
    with path.open("rb") as source:
        hashing = HashingReader(source)
        with io.TextIOWrapper(io.BufferedReader(hashing), encoding="utf-8", newline="") as text:
            reader = csv.DictReader(text)
            required = {"framework", "system_prompt", "user_prompt"}
            if not reader.fieldnames or not required.issubset(reader.fieldnames):
                raise ValueError(f"{path}: missing required CSV columns")
            count = 0
            seen_runs = set()
            for count, row in enumerate(reader, 1):
                if None in row or any(value is None for value in row.values()):
                    raise ValueError(f"{path}: malformed CSV row {count}")
                if row["framework"] != framework or not row["user_prompt"].strip():
                    raise ValueError(f"{path}: invalid framework or empty prompt at row {count}")
                if allowed_runs is not None:
                    try:
                        run = int(row["run"])
                    except (KeyError, ValueError):
                        raise ValueError(f"{path}: invalid run at row {count}") from None
                    if run not in allowed_runs:
                        raise ValueError(f"{path}: unexpected run {run} at row {count}")
                    seen_runs.add(run)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError(f"{path}: changed during validation")
    if not count:
        raise ValueError(f"{path}: no prompts")
    if allowed_runs is not None and seen_runs != set(allowed_runs):
        raise ValueError(f"{path}: missing runs {sorted(set(allowed_runs) - seen_runs)}")
    entry = {"file": path.name, "rows": count, "bytes": before.st_size,
             "sha256": hashing.digest.hexdigest()}
    if allowed_runs is not None:
        entry["runs"] = sorted(allowed_runs)
    return entry


def prepare(input_dir, output, check=False, frameworks=FRAMEWORKS,
            armstrong_file=None, armstrong_runs_0_9=False):
    existing = json.loads(output.read_text(encoding="utf-8")) if check else None
    files = {}
    for framework in frameworks:
        previous = existing["frameworks"][framework] if existing else {}
        filename = previous.get("file", f"{framework}.csv")
        allowed_runs = previous.get("runs")
        if framework == "armstrong":
            filename = armstrong_file or filename
            if armstrong_runs_0_9:
                allowed_runs = range(10)
        if Path(filename).name != filename:
            raise ValueError("Input file overrides must be filenames inside --input-dir")
        files[framework] = inspect_csv(input_dir / filename, framework, allowed_runs)
        print(f"{framework}: {files[framework]['rows']:,} rows validated", flush=True)
    dataset_id = hashlib.sha256(
        json.dumps(files, sort_keys=True).encode("utf-8")
    ).hexdigest()
    manifest = {"version": 1, "dataset_id": dataset_id, "frameworks": files}
    if check:
        if any(existing["frameworks"][name] != entry for name, entry in files.items()):
            raise ValueError("Inputs differ from the prepared manifest; prepare a new snapshot")
        manifest = existing
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(output)
    print(f"Snapshot: {manifest['dataset_id']}\nSelected requests per model: {sum(f['rows'] for f in files.values()):,}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=ROOT / "data" / "prompts")
    parser.add_argument("--output", type=Path, default=ROOT / "inputs" / "manifest.json")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--framework", choices=FRAMEWORKS, action="append",
                        help="Prepare/check only this framework; repeat to select several")
    parser.add_argument("--armstrong-file", help="Alternate Armstrong CSV filename in --input-dir")
    parser.add_argument("--armstrong-runs-0-9", action="store_true",
                        help="Require Armstrong runs to be exactly 0 through 9")
    args = parser.parse_args()
    prepare(args.input_dir, args.output, args.check, args.framework or FRAMEWORKS,
            args.armstrong_file, args.armstrong_runs_0_9)


if __name__ == "__main__":
    main()
