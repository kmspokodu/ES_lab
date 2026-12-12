"""Behavioral regression checks for the independently implemented algorithms."""

import importlib.util
import math
import random
import unittest
from unittest.mock import patch

from CVRP import NonElitistEA, ProblemInstance, SimulatedAnnealing


class StudentAlgorithmTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance(
            "three-clients", 3, (1, 1, 1),
            ((0, 1, 3), (1, 0, 1), (3, 1, 0)), (5, 5, 5))

    def test_budget_and_repeated_solve_for_both_algorithms(self):
        for cls in (NonElitistEA, SimulatedAnnealing):
            for budget in (1, 2, 3, 5, 6, 10, 300):
                with self.subTest(algorithm=cls.__name__, budget=budget):
                    solver = cls(self.instance, budget=budget, seed=300, backend="python")
                    first, second = solver.solve(), solver.solve()
                    self.assertEqual(first.evaluations, budget)
                    self.assertEqual(len(first.history), budget)
                    self.assertEqual(first.budget, budget)
                    self.assertEqual(first.best_cost, min(first.history))
                    self.assertEqual(first.best_cost, self.instance.dynamic_programming_fitness(first.best_permutation))
                    self.assertEqual(sorted(first.best_permutation), [0, 1, 2])
                    self.assertEqual(first.history, second.history)
                    self.assertEqual(first.best_permutation, second.best_permutation)

    def test_mutation_preserves_input_and_permutation(self):
        for cls in (NonElitistEA, SimulatedAnnealing):
            solver = cls(self.instance, backend="python")
            for n in (1, 2, 10):
                for seed in range(10):
                    with self.subTest(algorithm=cls.__name__, n=n, seed=seed):
                        parent = solver._initial_permutation(n, random.Random(seed))
                        before = parent.copy()
                        child = solver._mutate(parent, random.Random(seed))
                        self.assertEqual(sorted(parent), list(range(n)))
                        self.assertEqual(parent, before)
                        self.assertIsNot(child, parent)
                        self.assertEqual(sorted(child), list(range(n)))

    def test_non_elitist_generations_accept_worsening_and_use_partial_remainder(self):
        solver = NonElitistEA(self.instance, budget=4, seed=300, backend="python", offspring_count=2)
        parents, sizes, costs = [], [], []
        candidates = iter(([0, 2, 1], [0, 2, 1], [0, 1, 2]))
        original_select = solver._select_next_parent

        def mutate(parent, rng):
            parents.append(parent.copy())
            return next(candidates)

        def select(generation):
            sizes.append(len(generation))
            result = original_select(generation)
            costs.append(result[1])
            return result

        with patch.object(solver, "_initial_permutation", return_value=[0, 1, 2]), \
                patch.object(solver, "_mutate", side_effect=mutate), \
                patch.object(solver, "_select_next_parent", side_effect=select):
            result = solver.solve()
        self.assertEqual(parents, [[0, 1, 2], [0, 1, 2], [0, 2, 1]])
        self.assertEqual(sizes, [2, 1])
        self.assertEqual(costs, [14, 12])
        self.assertEqual(result.best_permutation, (0, 1, 2))
        self.assertEqual(result.best_cost, 12)

    def test_non_elitist_generation_sizes_for_various_lambda(self):
        for count in (1, 4, 10):
            for budget in (1, 2, 5, 6, 10):
                with self.subTest(count=count, budget=budget):
                    solver = NonElitistEA(self.instance, budget=budget, seed=300,
                                         backend="python", offspring_count=count)
                    sizes = []
                    original = solver._select_next_parent

                    def select(children):
                        sizes.append(len(children))
                        return original(children)

                    with patch.object(solver, "_select_next_parent", side_effect=select):
                        solver.solve()
                    self.assertEqual(sum(sizes), budget - 1)
                    self.assertTrue(all(size == count for size in sizes[:-1]))
                    self.assertTrue(not sizes or 1 <= sizes[-1] <= count)

    def test_annealing_schedule_matches_candidate_evaluation_order(self):
        for budget in (1, 2, 3, 7):
            solver = SimulatedAnnealing(self.instance, budget=budget, seed=400,
                                        backend="python", initial_temperature=100, final_temperature=1)
            calls, values = [], []
            original = solver._temperature

            def temperature(evaluations, limit):
                calls.append(evaluations)
                value = original(evaluations, limit)
                values.append(value)
                return value

            with patch.object(solver, "_temperature", side_effect=temperature):
                solver.solve()
            self.assertEqual(calls, list(range(1, budget)))
            if values:
                self.assertAlmostEqual(values[0], 100)
                self.assertTrue(all(math.isfinite(value) and value > 0 for value in values))
            if budget > 2:
                self.assertAlmostEqual(values[-1], 1)
                self.assertTrue(all(a >= b for a, b in zip(values, values[1:])))

    def test_annealing_accepts_improvements_and_uses_probability_for_worsening(self):
        solver = SimulatedAnnealing(self.instance, backend="python")
        rng = random.Random(400)
        with patch.object(rng, "random", return_value=0.999):
            self.assertTrue(solver._accept(100, 90, 10, rng))
            self.assertTrue(solver._accept(100, 100, 10, rng))
        with patch.object(rng, "random", return_value=0.1):
            self.assertTrue(solver._accept(100, 110, 10, rng))
        with patch.object(rng, "random", return_value=0.9):
            self.assertFalse(solver._accept(100, 110, 10, rng))

    def test_annealing_keeps_global_best_after_accepting_worse_current_solution(self):
        solver = SimulatedAnnealing(self.instance, budget=2, seed=400, backend="python")
        with patch.object(solver, "_initial_permutation", return_value=[0, 1, 2]), \
                patch.object(solver, "_mutate", return_value=[0, 2, 1]), \
                patch.object(solver, "_accept", return_value=True):
            result = solver.solve()
        self.assertEqual(list(result.history), [12, 14])
        self.assertEqual(result.best_cost, 12)
        self.assertEqual(result.best_permutation, (0, 1, 2))

    def test_annealing_preserves_current_state_when_candidate_rejected(self):
        solver = SimulatedAnnealing(self.instance, budget=3, seed=400, backend="python")
        with patch.object(solver, "_initial_permutation", return_value=[0, 1, 2]), \
                patch.object(solver, "_mutate", return_value=[0, 2, 1]) as mutate, \
                patch.object(solver, "_accept", return_value=False) as accept:
            solver.solve()
        self.assertTrue(all(call.args[0] == [0, 1, 2] for call in mutate.call_args_list))
        self.assertTrue(all(call.args[0] == 12 for call in accept.call_args_list))

    @unittest.skipUnless(importlib.util.find_spec("CVRP._cvrp_cpp"), "C++ extension unavailable")
    def test_native_and_python_backends_produce_identical_search(self):
        for cls in (NonElitistEA, SimulatedAnnealing):
            python = cls(self.instance, budget=100, seed=300, backend="python").solve()
            native = cls(self.instance, budget=100, seed=300, backend="cpp").solve()
            self.assertEqual(python.history, native.history)
            self.assertEqual(python.best_permutation, native.best_permutation)


if __name__ == "__main__":
    unittest.main()
