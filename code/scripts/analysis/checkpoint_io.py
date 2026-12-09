"""Read and validate archived parsing checkpoints."""

import json

from finalize_full_runs import digest


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def verify_parsed(root, marker, signatures):
    import prepare_full_final as preparation
    saved = read_json(marker)
    if saved["settings_sha256"] not in signatures:
        raise ValueError(f"Unrecognized parsing checkpoint: {marker}")
    for name, checksum in saved["files"].items():
        if digest(marker.parent / name) != checksum:
            raise ValueError(f"Changed parsed response file: {marker.parent / name}")
    preparation.restore_states(saved)
    return saved
