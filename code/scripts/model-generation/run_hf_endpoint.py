"""Compatibility utilities for sealed checkpoints, not the removed HF runner."""

import hashlib
import json
import re


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def model_names(checkpoint):
    if checkpoint == "meta-llama/Meta-Llama-3.1-8B-Instruct":
        return {checkpoint, "meta-llama/Llama-3.1-8B-Instruct"}
    return {checkpoint}


def source_index(settings, row, expected_inputs):
    if expected_inputs is None:
        return None
    fw = row["metadata"]["framework"]
    source = settings["input"]
    expected = expected_inputs[fw]
    index = row["row_index"]
    if type(index) is not int or not 0 <= index < source["rows"]:
        raise ValueError("Invalid source row index.")
    if source["sha256"] == expected["sha256"]:
        return index
    subset = re.fullmatch(r"armstrong-runs-(\d+)-(\d+)\.csv", source["file"])
    if fw == "armstrong" and subset:
        first, last = map(int, subset.groups())
        width = last - first + 1
        if (not 0 <= first <= last <= 49 or expected["rows"] % 50
                or source["rows"] != expected["rows"] // 50 * width
                or int(row["metadata"]["run"]) != first + index % width):
            raise ValueError("Armstrong subset ordering differs from the original 50-trial input.")
        return index // width * 50 + int(row["metadata"]["run"])
    raise ValueError("Source input does not match the full CSV or a supported Armstrong trial subset.")
