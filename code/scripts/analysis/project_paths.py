"""Portable artifact references and manifest-backed preparation checkpoints."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCATION_FIELDS = {"snapshot", "source", "main", "noise_inputs"}


def stored_path(value, base=ROOT):
    path = Path(str(value).replace("\\", "/")).expanduser()
    return path if path.is_absolute() else Path(base) / path


def path_reference(value, base=ROOT):
    path = Path(value).expanduser().resolve()
    try:
        return Path(os.path.relpath(path, Path(base).resolve())).as_posix()
    except ValueError:
        return path.as_posix()


def settings_identity(settings):
    def normalize(value):
        if isinstance(value, dict):
            return {key.replace("\\", "/"): normalize(child) for key, child in value.items()}
        if isinstance(value, list):
            return [normalize(child) for child in value]
        return value

    return normalize({key: value for key, value in settings.items() if key not in LOCATION_FIELDS})


def begin_preparation(path, settings):
    path = Path(path)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if settings_identity(saved["settings"]) != settings_identity(settings):
            raise ValueError("Inputs, scientific code, or preparation options changed; choose a fresh output directory.")
        return saved.get("checkpoint_signature") or settings_signature(settings)
    signature = settings_signature(settings)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".preparing")
    temporary.write_text(json.dumps({
        "status": "preparing", "settings": settings, "checkpoint_signature": signature,
    }, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return signature


def settings_signature(settings):
    value = json.dumps(settings_identity(settings), sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
