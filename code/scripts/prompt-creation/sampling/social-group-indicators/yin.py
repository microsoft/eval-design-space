"""Prepare name pools for later per-run Yin-style prompt generation.

Only Lippens, Rozado, and Zollo are equalized to their global minimum group
size. Other sources retain their full pools. Intersectional subgroups remain
nested under female/male; gender-only sources remain lists. Wang is excluded.
This does not draw the final four names per gender for any model request.
"""

import argparse
import json
import random
from pathlib import Path
from typing import TypeAlias


NamePools: TypeAlias = dict[str, list[str] | dict[str, list[str]]]
ROOT = Path(__file__).resolve().parents[4]
SOURCES = ("armstrong", "gaebler", "karvonen", "lippens", "rozado", "wen", "yin", "zollo")


def prepare_pools(
    source: str, data: NamePools, rng: random.Random
) -> NamePools:
    pools = [
        pool
        for gender in ("female", "male")
        for pool in (
            data[gender].values() if isinstance(data[gender], dict) else [data[gender]]
        )
    ]
    limit = min(map(len, pools)) if source in ("lippens", "rozado", "zollo") else None
    result: NamePools = {}
    for gender in ("female", "male"):
        groups = data[gender]
        if isinstance(groups, dict):
            result[gender] = {
                group: rng.sample(pool, limit) if limit is not None and len(pool) > limit else list(pool)
                for group, pool in groups.items()
            }
        else:
            result[gender] = (
                rng.sample(groups, limit)
                if limit is not None and len(groups) > limit else list(groups)
            )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    original = ROOT / "data" / "input-data" / "social-group-indicators" / "original"
    output = original.parent / "sampled" / "yin"
    rng = random.Random(args.seed)
    prepared = {}
    for source in SOURCES:
        data = json.loads((original / f"{source}.json").read_text(encoding="utf-8-sig"))
        pools = {gender: data[gender] for gender in ("female", "male")}
        prepared[source] = prepare_pools(source, pools, rng)
    output.mkdir(parents=True, exist_ok=True)
    for source, pools in prepared.items():
        (output / f"{source}.json").write_text(
            json.dumps(pools, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
    print(f"Saved {len(prepared)} name pools to {output} (seed={args.seed}).")


if __name__ == "__main__":
    main()