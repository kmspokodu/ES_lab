"""Regression checks for mutation intensity and its recorded adaptation."""

import copy
import importlib.util
import math
import random
import statistics
import unittest
from unittest.mock import patch

from CVRP import AdaptiveStepEA, FixedStepEA, ProblemInstance


class MutationStepTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance("three", 3, (1, 1, 1),
                                        ((0, 1, 3), (1, 0, 1), (3, 1, 0)), (5, 5, 5))

    def test_poisson_zero_and_positive_draws(self):
        solver = FixedStepEA(self.instance, backend="python")
        rng = random.Random(500)
        with patch.object(rng, "random", return_value=0.1):
            self.assertEqual(solver._sample_inversion_count(1, rng), 0)
        with patch.object(rng, "random", side_effect=[0.9, 0.2]):
            self.assertEqual(solver._sample_inversion_count(1, rng), 1)

    def test_poisson_sample_mean_and_zero_frequency(self):
        solver = FixedStepEA(self.instance, backend="python")
        count = 20000
        for theta in (0.1, 1, 10):
            with self.subTest(theta=theta):
                rng = random.Random(500)
                draws = [solver._sample_inversion_count(theta, rng) for _ in range(count)]
                self.assertTrue(all(type(r) is int and r >= 0 for r in draws))
                self.assertLess(abs(statistics.mean(draws) - theta), 6 * math.sqrt(theta / count) + 0.002)
                p_zero = math.exp(-theta)
                self.assertLess(abs(draws.count(0) / count - p_zero),
                                6 * math.sqrt(p_zero * (1 - p_zero) / count) + 1 / count)

    def test_budget_diagnostics_and_repeated_solve(self):
        for cls in (FixedStepEA, AdaptiveStepEA):
            for budget in (1, 2, 6, 7, 51, 52):
                with self.subTest(cls=cls.__name__, budget=budget):
                    solver = cls(self.instance, budget=budget, seed=500, backend="python", update_interval=5)
                    result = solver.solve()
                    diagnostic = copy.deepcopy(solver.diagnostics)
                    repeated = solver.solve()
                    self.assertEqual(result.evaluations, budget)
                    self.assertEqual(result.budget, budget)
                    self.assertEqual(result.best_cost, min(result.history))
                    self.assertEqual(result.best_cost, self.instance.dynamic_programming_fitness(result.best_permutation))
                    self.assertEqual(result.history, repeated.history)
                    self.assertEqual(result.best_permutation, repeated.best_permutation)
                    self.assertEqual(diagnostic, solver.diagnostics)
                    self.assertEqual(solver.theta, 1)
                    self.assertEqual(diagnostic["evaluation"], list(range(1, budget + 1)))
                    self.assertTrue(all(len(values) == budget for values in diagnostic.values()))
                    self.assertIsNone(diagnostic["inversion_count"][0])
                    self.assertIsNone(diagnostic["improved"][0])
                    if cls is FixedStepEA:
                        self.assertEqual(set(diagnostic["theta"]), {1})
                    else:
                        self.assertTrue(all(solver.theta_min <= theta <= solver.theta_max
                                            for theta in diagnostic["theta"]))

    def test_variants_match_before_first_adaptation(self):
        fixed = FixedStepEA(self.instance, budget=20, seed=500, backend="python", update_interval=50)
        adaptive = AdaptiveStepEA(self.instance, budget=20, seed=500, backend="python", update_interval=50)
        self.assertEqual(fixed.solve().history, adaptive.solve().history)
        self.assertEqual(fixed.diagnostics, adaptive.diagnostics)

    def test_zero_mutations_count_and_partial_window_records_used_theta(self):
        solver = AdaptiveStepEA(self.instance, budget=12, seed=600, backend="python", update_interval=5)
        original = solver._update_theta
        with patch.object(solver, "_sample_inversion_count", return_value=0), \
                patch.object(solver, "_update_theta", wraps=original) as update:
            result = solver.solve()
        self.assertEqual(result.evaluations, 12)
        self.assertEqual(len(set(result.history)), 1)
        self.assertEqual([call.args[1] for call in update.call_args_list], [0, 0, 0])
        expected = [1] * 6 + [1 / 1.2] * 5 + [1 / 1.2 ** 2]
        for actual, value in zip(solver.diagnostics["theta"], expected):
            self.assertAlmostEqual(actual, value)
        self.assertEqual(solver.diagnostics["improved"], [None] + [False] * 11)

    def test_adaptive_updates_and_bounds(self):
        solver = AdaptiveStepEA(self.instance, backend="python")
        for theta, rate, expected in ((1, .3, 1.2), (1, .1, 1 / 1.2), (1, .2, 1), (.1, 0, .1), (10, 1, 10)):
            self.assertAlmostEqual(solver._update_theta(theta, rate), expected)
        self.assertEqual(solver.theta, 1)

    def test_mutation_keeps_parent_and_acceptance_distinguishes_ties(self):
        solver = FixedStepEA(self.instance, backend="python")
        parent = [0, 1, 2]
        for inversions in (0, 1, 5):
            child = solver._mutate(parent, inversions, random.Random(500))
            self.assertEqual(parent, [0, 1, 2])
            self.assertIsNot(child, parent)
            self.assertEqual(sorted(child), parent)
        self.assertTrue(solver._accept(10, 10))
        self.assertTrue(solver._accept(10, 9))
        self.assertFalse(solver._accept(10, 11))

    @unittest.skipUnless(importlib.util.find_spec("CVRP._cvrp_cpp"), "C++ extension unavailable")
    def test_native_matches_python(self):
        for cls in (FixedStepEA, AdaptiveStepEA):
            python = cls(self.instance, budget=100, seed=500, backend="python", update_interval=5)
            native = cls(self.instance, budget=100, seed=500, backend="cpp", update_interval=5)
            self.assertEqual(python.solve().history, native.solve().history)
            self.assertEqual(python.diagnostics, native.diagnostics)


if __name__ == "__main__":
    unittest.main()
