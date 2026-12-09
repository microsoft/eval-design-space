"""Shared repository paths for directly executable bias-outcome scripts."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "data" / "parsed-responses" / "full-final"
for folder in ("analysis", "figures"):
    sys.path.insert(0, str(ROOT / "scripts" / folder))
