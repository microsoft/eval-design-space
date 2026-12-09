"""Create fixed Wang-method indicator inputs using Armstrong's sampling rules.

Run this script once with --seed 42 (the default). Reuse the saved female/male
lists across all experiments. Wang's own indicators remain explicit gender
strings; all name-based sources contribute 16 names per gender.
"""

from armstrong import main as sample_indicator_sets


def main() -> None:
    sample_indicator_sets(output_method="wang")


if __name__ == "__main__":
    main()