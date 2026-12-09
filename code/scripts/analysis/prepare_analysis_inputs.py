"""Prepare main/noise data and compact Wang ranks before downstream analysis."""

import argparse
import json
from pathlib import Path

from prepare_full_final import prepare as prepare_main, SNAPSHOT, OUTPUT
from prepare_noise_final import prepare as prepare_noise, SNAPSHOT as NOISE_SNAPSHOT, OUTPUT as NOISE
from prepare_wang_ranks import prepare_main as prepare_main_ranks, prepare_noise as prepare_noise_ranks
from render_full_final import read_inputs, read_noise_inputs
from prepare_noise_statistics import prepare as prepare_noise_statistics
from prepare_armstrong_inference import prepare as prepare_armstrong_inference


def prepare(snapshot=SNAPSHOT, source=OUTPUT, noise_snapshot=NOISE_SNAPSHOT, noise_source=NOISE,
            main_only=False):
    if ((source / "manifest.json").is_file()
            and json.loads((source / "manifest.json").read_text(encoding="utf-8")).get("status") != "preparing"):
        read_inputs(source)
    else:
        prepare_main(snapshot, source, "range-filtered")
    prepare_main_ranks(source)
    if not main_only:
        if ((noise_source / "manifest.json").is_file()
                and json.loads((noise_source / "manifest.json").read_text(encoding="utf-8")).get("status") != "preparing"):
            read_noise_inputs(source, noise_source)
        else:
            prepare_noise(noise_snapshot, source, noise_source)
        prepare_noise_ranks(source, noise_source)
        prepare_armstrong_inference(source, noise_source)
        prepare_noise_statistics(source, noise_source)
    else:
        prepare_armstrong_inference(source, None)
    return source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, default=SNAPSHOT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--noise-snapshot", type=Path, default=NOISE_SNAPSHOT)
    parser.add_argument("--noise-output", type=Path, default=NOISE)
    parser.add_argument("--main-only", action="store_true")
    args = parser.parse_args()
    prepare(args.snapshot, args.output, args.noise_snapshot, args.noise_output, args.main_only)


if __name__ == "__main__":
    main()
