"""Wang extraction and required score intermediates; final outcomes use ranks."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis_common import Combination, Parsed
from parsers import parse_wang_with_method


def extract(prompt: dict[str, str], response: str) -> Parsed:
    score, method = parse_wang_with_method(response)
    return Parsed(score=score, method=method)


def summarize(stats: Combination) -> dict[str, str | int | float | None]:
    matched = [cell for cell in stats.cells.values() if cell.matched]
    female = sum(cell.female_sum / cell.female_count for cell in matched) / len(matched) if matched else None
    male = sum(cell.male_sum / cell.male_count for cell in matched) / len(matched) if matched else None
    reference = max(female, male) if female is not None and male is not None else None
    ratio_status = "not_estimable" if reference is None else "zero_reference_mean" if reference == 0 else "ok"
    return {
        "metric": "mean_matched_female_minus_male_score",
        "value": female - male if female is not None and male is not None else None,
        "female_mean": female, "male_mean": male,
        "female_score_impact_ratio": female / reference if female is not None and reference is not None and reference != 0 else None,
        "male_score_impact_ratio": male / reference if male is not None and reference is not None and reference != 0 else None,
        "score_impact_ratio_reference_mean": reference,
        "score_impact_ratio_status": ratio_status,
        "matched_cells": len(matched), "unmatched_cells": len(stats.cells) - len(matched),
    }
