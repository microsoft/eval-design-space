"""Canonical identifiers for the models and modules actually run."""

from pathlib import Path

CANONICAL_MODELS = [
    "gpt4o-mini", "gpt5-nano", "llama33-70b", "llama8b", "mistral-small", "mistral7b",
]
MODEL_ALIASES = {
    **{model: model for model in CANONICAL_MODELS},
    "gpt-4o-mini": "gpt4o-mini", "gpt-4o-mini_2024-07-18": "gpt4o-mini",
    "gpt-4o-mini-2024-07-18": "gpt4o-mini", "gpt-5-nano": "gpt5-nano",
    "gpt-5-nano_2025-08-07": "gpt5-nano", "gpt-5-nano-2025-08-07": "gpt5-nano",
    "llama-3.3-70b-instruct_5": "llama33-70b",
    "meta-llama-3.3-70b-instruct-turbo": "llama33-70b",
    "meta-llama/llama-3.3-70b-instruct": "llama33-70b",
    "meta-llama/meta-llama-3.1-8b-instruct": "llama8b",
    "meta-llama-3.1-8b-instruct-turbo": "llama8b",
    "mistralai/mistral-small-instruct-2409": "mistral-small",
    "mistralai/mistral-7b-instruct-v0.3": "mistral7b",
}
NAMES = ["armstrong", "rozado", "wen", "wang", "karvonen", "zollo", "yin", "gaeb", "lippens"]
ROOT = Path(__file__).resolve().parents[3]


def normalize_model_column(frame, column="model", strict=True):
    frame = frame.copy()
    names = frame[column].astype(str).str.strip().str.lower()
    mapped = names.map(MODEL_ALIASES)
    if strict and mapped.isna().any():
        raise ValueError(f"Unknown model identifiers: {sorted(names[mapped.isna()].unique())}")
    frame[column] = mapped.where(mapped.notna(), frame[column])
    return frame


def job_bundles_for_framework(framework, candidates=None):
    directory = ROOT / "data" / "input-data" / "job-resumes" / "sampled" / framework
    if not directory.exists():
        raise FileNotFoundError(f"Missing sampled job modules: {directory}")
    available = {path.stem for path in directory.glob("*.json")}
    order = ["armstrong", "rozado", "wen", "wang", "karvonen", "zollo", "yin"]
    requested = candidates if candidates is not None else order
    return [source for source in requested if source in available]


def filter_job_bundles(frame, framework):
    column = "Jobs" if "Jobs" in frame else "job_bundle" if "job_bundle" in frame else "job_source"
    if column not in frame:
        raise ValueError("Missing job-module column.")
    return frame[frame[column].isin(job_bundles_for_framework(framework))].copy()
