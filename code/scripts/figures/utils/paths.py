from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]


def repo_path(path):
    value = Path(path).expanduser()
    return str(value if value.is_absolute() else REPO_ROOT / value)
