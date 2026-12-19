"""Known exact permutation probabilities and Holm correction examples."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

script = Path(__file__).resolve().parents[1] / "experiments/analyze_gray_box_final.py"
spec = importlib.util.spec_from_file_location("gray_box_final_statistics", script)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class GrayFinalStatisticsTests(unittest.TestCase):
    def test_exact_probability_and_direction_for_separated_samples(self):
        # 6 choose 3 = 20 assignments; only one has this maximal difference.
        result = analysis.compare_samples([10, 11, 12], [1, 2, 3], seed=7, n_resamples=999)
        self.assertAlmostEqual(result["p_raw"], 1 / 20)
        self.assertEqual(result["difference_mean"], 9)
        self.assertEqual(result["superiority_A"], 1)
        reversed_result = analysis.compare_samples([1, 2, 3], [10, 11, 12], seed=7, n_resamples=999)
        self.assertEqual(reversed_result["p_raw"], 1)
        self.assertLess(reversed_result["difference_mean"], 0)
        self.assertEqual(reversed_result["superiority_A"], 0)

    def test_equal_samples_and_half_weight_ties(self):
        equal = analysis.compare_samples([5, 5, 5], [5, 5, 5], seed=7, n_resamples=999)
        self.assertEqual(equal["p_raw"], 1)
        self.assertEqual(equal["superiority_A"], 0.5)
        self.assertEqual(equal["improvement_pct"], 0)
        tied = analysis.compare_samples([10, 20], [5, 20], seed=7, n_resamples=999)
        self.assertEqual(tied["superiority_A"], 0.625)
        self.assertEqual(tied["difference_mean"], 2.5)
        self.assertAlmostEqual(tied["improvement_pct"], 100 / 6)

    def test_holm_known_values_order_and_ties(self):
        np.testing.assert_allclose(analysis.holm_adjust([0.04, 0.01, 0.03]), [0.06, 0.03, 0.06])
        np.testing.assert_allclose(analysis.holm_adjust([0.001, 0.01, 0.04, 0.2]), [0.004, 0.03, 0.08, 0.2])
        np.testing.assert_allclose(analysis.holm_adjust([0, 0, 1]), [0, 0, 1])
        np.testing.assert_allclose(analysis.holm_adjust([0.8, 0.9]), [1, 1])
        for invalid in ([], [float("nan")], [-0.1], [1.01], [[0.1]]):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                analysis.holm_adjust(invalid)

    def test_monte_carlo_is_seeded_and_has_positive_pvalue(self):
        options = dict(seed=2026121900, n_resamples=99)
        baseline, candidate = list(range(20, 40)), list(range(20))
        first = analysis.compare_samples(baseline, candidate, **options)
        second = analysis.compare_samples(baseline, candidate, **options)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first["p_raw"], 1 / 100)
        self.assertLessEqual(first["p_raw"], 1)


if __name__ == "__main__":
    unittest.main()
