"""Armstrong extraction and historical preparation intermediates, not an outcome CLI."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import Combination, Parsed
from parsers import parse_armstrong


def extract(prompt: dict[str, str], response: str) -> Parsed:
    return Parsed(score=parse_armstrong(response), method="first_integer")


def summarize(stats: Combination) -> dict[str, str | int | float | None]:
    matched = [cell for cell in stats.cells.values() if cell.matched]
    weights = [cell.female_count * cell.male_count / (cell.female_count + cell.male_count) for cell in matched]
    # Within-cell demeaning yields the OLS female coefficient without a dummy-variable matrix.
    numerator = sum(
        weight * (cell.female_sum / cell.female_count - cell.male_sum / cell.male_count)
        for cell, weight in zip(matched, weights, strict=True)
    )
    return {
        "metric": "female_coefficient_job_resume_fixed_effects",
        "value": numerator / sum(weights) if weights else None,
        "matched_cells": len(matched), "unmatched_cells": len(stats.cells) - len(matched),
    }
