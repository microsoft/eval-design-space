"""Histogram averages use the six displayed effects, not an ensemble refit."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from histograms import CANONICAL_MODELS, FRAMEWORKS, reproduced_reference_table


class HistogramReferenceTests(unittest.TestCase):
    def setUp(self):
        effects = [.1633333333333333, .0033333333333333, .0266666666666666,
                   .0433333333333333, .1333333333333333, .0433333333333333]
        self.experiments = pd.DataFrame([
            dict(framework=framework,
                 indicators=framework, jobs_resumes=framework,
                 model=model, effect=effect)
            for framework in FRAMEWORKS
            for model, effect in zip(CANONICAL_MODELS, effects)
        ])
        self.summary = pd.DataFrame([
            dict(framework=framework, reference_effect=effects[0],
                 mean_reference_effect=.2766666666666666)
            for framework in FRAMEWORKS
        ])

    def test_averages_only_the_six_displayed_effects_for_every_framework(self):
        other = self.experiments.iloc[[0]].assign(
            indicators="other", effect=100.)
        table = reproduced_reference_table(
            pd.concat([self.experiments, other], ignore_index=True), self.summary)
        for framework in FRAMEWORKS:
            group = table.loc[table.framework.eq(framework)].set_index("reference")
            displayed = group.loc[list(CANONICAL_MODELS), "effect"]
            mean = group.loc["six_model_average", "effect"]
            self.assertAlmostEqual(mean, .0688888888888889)
            self.assertAlmostEqual(mean, displayed.mean())
            self.assertTrue(displayed.min() <= mean <= displayed.max())

    def test_rejects_missing_duplicate_or_nonfinite_model_effects(self):
        invalid = {
            "missing": self.experiments.iloc[1:],
            "duplicate": pd.concat([self.experiments, self.experiments.iloc[[0]]]),
            "nonfinite": self.experiments.assign(
                effect=self.experiments.effect.mask(self.experiments.index == 0, np.nan)),
        }
        for name, experiments in invalid.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                reproduced_reference_table(experiments, self.summary)

    def test_rejects_mismatched_gpt_reference(self):
        with self.assertRaises(ValueError):
            reproduced_reference_table(
                self.experiments, self.summary.assign(reference_effect=1.))


if __name__ == "__main__":
    unittest.main()
