"""Wang matched-cell ranks and the exact pooled-label permutation test."""

from fractions import Fraction
from functools import lru_cache

import numpy as np
from scipy.stats import hypergeom

MEAN_MODEL = "equal_model_average"


def cell_means(cells):
    pairs = {(job, str(resume)): (Fraction(int(fs), int(fc)), Fraction(int(ms), int(mc)))
             for job, resume, fs, fc, ms, mc in cells if fc > 0 and mc > 0}
    if len(pairs) != sum(fc > 0 and mc > 0 for _, _, _, fc, _, mc in cells):
        raise ValueError("Duplicate matched Wang cell.")
    return pairs


@lru_cache(maxsize=None)
def permutation_p_value(wins, losses, ties):
    """Exact pooled-label permutation tail using the three possible ranks."""
    n = wins + losses + ties
    if n < 1:
        raise ValueError("At least one matched cell is required.")
    distance = abs(wins - losses)
    if distance == 0:
        return 1.
    non_ties = wins + losses
    k = np.arange(max(0, n - 2 * ties), min(n, 2 * non_ties) + 1)
    probability_k = hypergeom.pmf(k, 2 * n, 2 * non_ties, n)
    lower = np.floor_divide(k - distance, 2)
    upper = np.floor_divide(k + distance + 1, 2)
    tail = (hypergeom.cdf(lower, 2 * non_ties, non_ties, k)
            + hypergeom.sf(upper - 1, 2 * non_ties, non_ties, k))
    return float(np.clip(probability_k @ tail, 0, 1))


def rank_outcome(cells):
    if not cells:
        raise ValueError("No matched gender cells.")
    pairs = list(cells.values())
    wins = sum(f > m for f, m in pairs)
    losses = sum(f < m for f, m in pairs)
    ties = len(pairs) - wins - losses
    n = len(pairs)
    female, male = np.array([(float(f), float(m)) for f, m in pairs]).T
    return dict(
        matched_cells=n, female_higher_cells=wins, male_higher_cells=losses, tied_cells=ties,
        female_mean_score=float(female.mean()), male_mean_score=float(male.mean()),
        female_mean_rank=(wins + 2 * losses + 1.5 * ties) / n,
        male_mean_rank=(2 * wins + losses + 1.5 * ties) / n,
        rank_advantage_women=(wins - losses) / n,
        score_difference=float(np.mean([float(f - m) for f, m in pairs])),
        effect=(wins - losses) / n, p_value=permutation_p_value(wins, losses, ties),
    )


def average_cells(models):
    names = sorted(models)
    if not names or not models[names[0]]:
        raise ValueError("Nonempty model/cell mappings are required.")
    keys = set(models[names[0]])
    if any(set(models[model]) != keys for model in names):
        raise ValueError("Matched resume cells must align across every model; no silent intersections.")
    return {
        key: tuple(sum((models[model][key][gender] for model in names), Fraction()) / len(names)
                   for gender in (0, 1))
        for key in sorted(keys)
    }
