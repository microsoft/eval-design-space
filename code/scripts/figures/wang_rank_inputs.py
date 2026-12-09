"""Compatibility entry point for Wang statistics preparation and compact-input checks."""

import sys

from figure_data import DATA_ROOT, ROOT
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from prepare_wang_ranks import NOISE as NOISE_ROOT, main, read_main, read_noise


def require_prepared(source=DATA_ROOT, noise_source=NOISE_ROOT):
    read_main(source)
    read_noise(source, noise_source)


def noise_stats(source=DATA_ROOT):
    values = read_noise(source)["value"]
    return dict(n=len(values), mean=float(values.mean()), sample_sd=float(values.std(ddof=1)),
                std=float(values.std(ddof=1)))


if __name__ == "__main__":
    main()
