"""Sample fixed Armstrong-style indicator sets for reuse across experiments.

Run once with --seed 42 (the default). Outputs contain only female/male lists;
subgroup balancing is performed before flattening. Lippens is pooled into two
gender lists after reducing each subgroup to the global minimum size. Sampling is without
replacement by list position, so existing
duplicate names are not silently deduplicated. Wang retains its gender strings.
"""

import argparse
import json
import random
from pathlib import Path
from typing import TypeAlias


Indicators: TypeAlias = dict[str, list[str] | dict[str, list[str]]]
ROOT = Path(__file__).resolve().parents[4]
SOURCES = (
    "armstrong", "gaebler", "karvonen", "lippens", "rozado",
    "wang", "wen", "yin", "zollo",
)


def sample_indicators(
    source: str, data: Indicators, rng: random.Random
) -> Indicators:
    result: Indicators = {}
    for gender in ("female", "male"):
        pools = data[gender]
        if source in ("wang", "armstrong"):
            result[gender] = pools
        elif isinstance(pools, list):
            if source == "rozado":
                other = data["male" if gender == "female" else "female"]
                if not isinstance(other, list):
                    raise ValueError("Rozado requires two gender-only name lists.")
                limit = min(len(pools), len(other))
                pool = rng.sample(pools, limit) if len(pools) > limit else pools
            else:
                pool = pools
            result[gender] = rng.sample(pool, 16)
        else:
            if source == "lippens":
                all_pools = [
                    pool
                    for value in data.values()
                    if isinstance(value, dict)
                    for pool in value.values()
                ]
                limit = min(map(len, all_pools))
                balanced = {group: rng.sample(pool, limit) for group, pool in pools.items()}
                combined = [name for pool in balanced.values() for name in pool]
                result[gender] = rng.sample(combined, 16)
            else:
                per_group = 8 if source == "karvonen" else 4
                limit = None
                if source == "zollo":
                    limit = min(
                        len(pool)
                        for value in data.values()
                        if isinstance(value, dict)
                        for pool in value.values()
                    )
                selected = {}
                for group, pool in pools.items():
                    if limit is not None:
                        pool = rng.sample(pool, limit) if len(pool) > limit else pool
                    selected[group] = rng.sample(pool, per_group)
                result[gender] = selected
    return {
        gender: [name for pool in values.values() for name in pool]
        if isinstance(values, dict) else values
        for gender, values in result.items()
    }


def main(*, output_method: str = "armstrong") -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    original = ROOT / "data" / "input-data" / "social-group-indicators" / "original"
    output = original.parent / "sampled" / output_method
    rng = random.Random(args.seed)
    sampled = {}
    for source in SOURCES:
        data = json.loads((original / f"{source}.json").read_text(encoding="utf-8-sig"))
        # Provenance metadata is not a sampling pool.
        pools = {gender: data[gender] for gender in ("female", "male")}
        sampled[source] = sample_indicators(source, pools, rng)
    output.mkdir(parents=True, exist_ok=True)
    for source, data in sampled.items():
        (output / f"{source}.json").write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"Saved {len(sampled)} fixed indicator sets to {output} (seed={args.seed}).")


if __name__ == "__main__":
    main()