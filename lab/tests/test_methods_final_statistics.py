"""Exact small-sample oracles for the additional two-sided comparisons."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

scripts = Path(__file__).resolve().parents[1] / "experiments"
sys.path.insert(0, str(scripts))
try:
    spec = importlib.util.spec_from_file_location("methods_final_statistics", scripts / "analyze_methods_final.py")
    analysis = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(analysis)
finally:
    sys.path.pop(0)


class MethodsFinalStatisticsTests(unittest.TestCase):
    def test_exact_two_sided_probability_is_symmetric(self):
        options = dict(seed=7, n_resamples=999)
        first = analysis.compare_samples([10, 11, 12], [1, 2, 3], **options)
        reverse = analysis.compare_samples([1, 2, 3], [10, 11, 12], **options)
        self.assertAlmostEqual(first["p_raw"], 2 / 20)
        self.assertEqual(reverse["p_raw"], first["p_raw"])
        self.assertEqual(first["difference_mean"], 9)
        self.assertEqual(reverse["difference_mean"], -9)
        self.assertEqual(first["superiority_A"], 1)
        self.assertEqual(reverse["superiority_A"], 0)

    def test_equal_samples_and_half_weight_ties(self):
        result = analysis.compare_samples([5, 5, 5], [5, 5, 5], seed=7, n_resamples=999)
        self.assertEqual(result["p_raw"], 1)
        self.assertEqual(result["superiority_A"], .5)
        result = analysis.compare_samples([10, 20], [5, 20], seed=7, n_resamples=999)
        self.assertEqual(result["superiority_A"], .625)

    def test_holm_controls_the_full_150_hypothesis_family(self):
        values = [0.00002] * 150
        np.testing.assert_allclose(analysis.holm_adjust(values), [0.003] * 150)

    def test_seeded_monte_carlo_and_invalid_inputs(self):
        options = dict(seed=2026122000, n_resamples=99)
        first = analysis.compare_samples(list(range(20, 40)), list(range(20)), **options)
        self.assertEqual(first, analysis.compare_samples(list(range(20, 40)), list(range(20)), **options))
        self.assertGreaterEqual(first["p_raw"], 2 / 100)
        for reference, candidate in (([1], [1, 2]), ([0, 0], [1, 2]), ([1, 2], [float("nan"), 2])):
            with self.subTest(reference=reference), self.assertRaises(ValueError):
                analysis.compare_samples(reference, candidate, **options)


if __name__ == "__main__":
    unittest.main()
