"""Verify the committed compact analysis inputs and full-final result bundle."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = "reproduction-manifest.json"
ROOTS = (Path("data") / "parsed-responses" / "full-final",
         Path("data") / "parsed-responses" / "noise-final",
         Path("figures"))


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle_files(root):
    paths = []
    for directory in ROOTS:
        for path in (root / directory).rglob("*"):
            relative = path.relative_to(root / directory)
            if (not path.is_file() or any(part in ("parsed", "steps", "__pycache__")
                                         or part.startswith("experiment-") for part in relative.parts)
                    or path.name.startswith(".") or path.suffix == ".log"):
                continue
            paths.append(path)
    paths.extend(path for path in (root / "scripts").rglob("*")
                 if path.is_file() and "__pycache__" not in path.parts
                 and path.suffix in (".py", ".R", ".ps1", ".txt", ".md"))
    paths.extend(root / name for name in ("requirements-reproduction.txt", ".gitattributes"))
    return sorted(set(paths))


def write_manifest(root=ROOT):
    files = bundle_files(root)
    oversized = [str(path) for path in files if path.stat().st_size >= 90 * 1024 ** 2]
    if oversized:
        raise ValueError(f"Unexpected large files in compact bundle: {oversized}")
    saved = dict(
        schema=1,
        scope="Reproduce current analyses and figures from frozen prepared statistics; no raw archives, response caches, model calls or first-stage refits required.",
        excluded="Local response/fit checkpoints, writer locks, figure step caches and logs. Historical raw data is not removed from Git history.",
        files={path.relative_to(root).as_posix(): dict(sha256=digest(path), bytes=path.stat().st_size)
               for path in files},
    )
    (root / MANIFEST).write_text(json.dumps(saved, indent=2) + "\n", encoding="utf-8")
    return saved


def verify(root=ROOT):
    saved = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if saved.get("schema") != 1 or not saved["files"]:
        raise ValueError("Invalid reproduction manifest.")
    failures = []
    for name, metadata in saved["files"].items():
        relative = PurePosixPath(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid reproduction path: {name}")
        path = root.joinpath(*relative.parts)
        if (not path.is_file() or path.stat().st_size != metadata["bytes"]
                or digest(path) != metadata["sha256"]):
            failures.append(name)
    if failures:
        raise ValueError(f"Missing or changed reproduction files: {failures}")
    return saved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--write-manifest", action="store_true",
                        help="Record a new snapshot after deliberately regenerating the results.")
    args = parser.parse_args()
    saved = write_manifest(args.root) if args.write_manifest else verify(args.root)
    total = sum(item["bytes"] for item in saved["files"].values())
    print(f"Verified compact reproduction bundle: {len(saved['files'])} files, {total / 1024 ** 2:.2f} MiB.")


if __name__ == "__main__":
    main()
