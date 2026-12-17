"""EDA invariants and weighted sampling checks."""

import copy
from collections import Counter
import importlib.util
import math
import random
import unittest
from unittest.mock import patch

from CVRP import EdgeHistogramEDA, ProblemInstance


class EDATests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance('three', 3, (1, 1, 1),
                                        ((0, 1, 3), (1, 0, 1), (3, 1, 0)), (5, 5, 5))

    def solver(self, **parameters):
        return EdgeHistogramEDA(self.instance, backend='python', seed=700, **parameters)

    def test_initial_population_independent_and_reproducible(self):
        solver = self.solver()
        for n in (1, 2, 10):
            population = solver._initial_population(n, 12, random.Random(700))
            self.assertEqual(len(population), 12)
            self.assertEqual(len({id(p) for p in population}), 12)
            self.assertTrue(all(sorted(p) == list(range(n)) for p in population))
            self.assertEqual(population, solver._initial_population(n, 12, random.Random(700)))

    def test_stable_elite_selection_and_unchanged_input(self):
        solver = self.solver(population_size=4, elite_size=3)
        population = [([0, 1, 2], 8.), ([1, 0, 2], 4.), ([2, 1, 0], 4.), ([0, 2, 1], 9.)]
        before = copy.deepcopy(population)
        self.assertEqual(solver._select_elite(population), [population[1], population[2], population[0]])
        self.assertEqual(population, before)
        self.assertEqual(solver._select_elite(population[:1]), population[:1])

    def test_model_matches_hand_calculation(self):
        solver = self.solver()
        elite = [([0, 1, 2], 1.), ([0, 2, 1], 2.)]
        before = copy.deepcopy(elite)
        model = solver._fit_model(elite, 3)
        self.assertEqual(model, [[0., 1.1, 1.1], [.1, 0., 1.1], [.1, 1.1, 0.]])
        self.assertEqual(elite, before)
        self.assertEqual(len({id(row) for row in model}), 3)
        model[0][1] = 999
        self.assertEqual(solver._fit_model(elite, 3)[0][1], 1.1)
        self.assertEqual(solver._fit_model([([0], 5.)], 1), [[0.]])

    def test_generation_valid_reproducible_and_model_unchanged(self):
        solver = self.solver()
        for n in (1, 2, 10):
            elite = [(p, float(i)) for i, p in enumerate(solver._initial_population(n, 5, random.Random(700)))]
            model = solver._fit_model(elite, n)
            before = copy.deepcopy(model)
            for seed in range(50):
                permutation = solver._sample_permutation(model, random.Random(seed))
                self.assertEqual(sorted(permutation), list(range(n)))
                self.assertEqual(permutation, solver._sample_permutation(model, random.Random(seed)))
                self.assertEqual(model, before)

    def test_prepared_model_reconstructs_weights_and_stays_sparse(self):
        solver = self.solver()
        rng = random.Random(700)
        elite = [(p, float(i)) for i, p in enumerate(solver._initial_population(50, 3, rng))]
        model = solver._fit_model(elite, 50)
        before = copy.deepcopy(model)
        prepared = solver._prepare_model(model)
        for i, (background, additions) in enumerate(prepared.rows):
            self.assertLessEqual(len(additions), len(elite))
            extras = dict(additions)
            for j in range(50):
                if i != j:
                    self.assertAlmostEqual(background + extras.get(j, 0), model[i][j])
        self.assertEqual(model, before)
        self.assertEqual(solver._sample_permutation(model, random.Random(700)),
                         solver._sample_permutation(prepared, random.Random(700)))
        self.assertEqual(prepared, solver._prepare_model(before))

    def test_conditional_sampling_probabilities_on_uniform_grid(self):
        solver = self.solver()
        model = [[0.] * 4 for _ in range(4)]
        for i in range(4):
            for j, weight in zip((j for j in range(4) if j != i), (1., 2., 7.)):
                model[i][j] = weight
        prepared = solver._prepare_model(model)

        class GridRNG:
            def __init__(self, first, values):
                self.first, self.values = first, iter(values)
            def randrange(self, n):
                return self.first
            def random(self):
                return next(self.values, .5)

        # Midpoints of 1000 equally spaced uniforms: masses 1:2:7 exactly.
        for first in range(4):
            counts = Counter()
            for i in range(1000):
                permutation = solver._sample_permutation(prepared, GridRNG(first, [(i + .5) / 1000]))
                self.assertEqual(sorted(permutation), list(range(4)))
                counts[permutation[1]] += 1
            self.assertEqual(counts, {node: int(100 * weight)
                                     for node, weight in enumerate(model[first]) if node != first})

        # Given prefix [0, 3], already used nodes must have no weight.
        counts = Counter()
        for i in range(900):
            permutation = solver._sample_permutation(prepared, GridRNG(0, [0., (i + .5) / 900]))
            self.assertEqual(permutation[:2], [0, 3])
            counts[permutation[2]] += 1
        self.assertEqual(counts, {1: 200, 2: 700})

    def test_uniform_rows_zero_background_and_rounding_boundary(self):
        solver = self.solver()
        for n in (0, 1, 2, 10):
            model = [[float(i != j) for j in range(n)] for i in range(n)]
            self.assertEqual(sorted(solver._sample_permutation(model, random.Random(700))), list(range(n)))
        model = [[0., 1., 0.], [0., 0., 1.], [1., 0., 0.]]
        for seed in range(10):
            self.assertEqual(sorted(solver._sample_permutation(model, random.Random(seed))), [0, 1, 2])
        rng = random.Random(700)
        with patch.object(rng, 'random', return_value=math.nextafter(1., 0.)):
            self.assertEqual(sorted(solver._sample_permutation([[0., 5e-324], [5e-324, 0.]], rng)), [0, 1])

    def test_invalid_models_are_rejected(self):
        solver = self.solver()
        for model in ([[0., 1.]], [[0., -1.], [1., 0.]],
                      [[0., math.inf], [1., 0.]], [[0., math.nan], [1., 0.]]):
            with self.assertRaises(ValueError):
                solver._prepare_model(model)
        with self.assertRaises(ValueError):
            solver._sample_permutation([[0., 0.], [0., 0.]], random.Random(700))

    def test_budget_boundaries_reset_and_valid_global_best(self):
        for population_size, elite_size in ((1, 1), (4, 2), (50, 10)):
            for budget in (1, 2, 49, 50, 51, 101):
                with self.subTest(population_size=population_size, budget=budget):
                    solver = self.solver(budget=budget, population_size=population_size, elite_size=elite_size)
                    initial = solver.solve()
                    repeated = solver.solve()
                    self.assertEqual(initial.evaluations, budget)
                    self.assertEqual(initial.best_cost, min(initial.history))
                    self.assertEqual(initial.best_cost, self.instance.dynamic_programming_fitness(initial.best_permutation))
                    self.assertEqual(initial.history, repeated.history)
                    self.assertEqual(initial.best_permutation, repeated.best_permutation)

    def test_single_client_with_multiple_generations(self):
        instance = ProblemInstance('one', 1, (1,), ((0,),), (5,))
        solver = EdgeHistogramEDA(instance, backend='python', seed=700, budget=7, population_size=2, elite_size=1)
        result = solver.solve()
        self.assertEqual(result.best_permutation, (0,))
        self.assertEqual(result.evaluations, 7)
        self.assertTrue(all(math.isfinite(v) for v in result.history))

    def test_new_generation_replaces_population_and_best_survives(self):
        solver = self.solver(budget=7, population_size=2, elite_size=1)
        evaluated_populations = []
        original_select = solver._select_elite
        def select(population):
            evaluated_populations.append(copy.deepcopy(population))
            return original_select(population)
        with patch.object(solver, '_initial_population', return_value=[[0, 1, 2], [0, 1, 2]]), \
             patch.object(solver, '_sample_permutation', return_value=[0, 2, 1]) as sample, \
             patch.object(solver, '_select_elite', side_effect=select):
            result = solver.solve()
        self.assertEqual(sample.call_count, 5)
        self.assertEqual([len(p) for p in evaluated_populations], [2, 2, 2])
        self.assertTrue(all(individual[0] == [0, 2, 1] for p in evaluated_populations[1:] for individual in p))
        self.assertEqual(list(result.history), [12., 12.] + [14.] * 5)
        self.assertEqual(result.best_permutation, (0, 1, 2))
        self.assertEqual(result.best_cost, 12.)

    @unittest.skipUnless(importlib.util.find_spec('CVRP._cvrp_cpp'), 'C++ extension unavailable')
    def test_cpp_matches_python(self):
        python = self.solver(budget=101).solve()
        native = EdgeHistogramEDA(self.instance, backend='cpp', seed=700, budget=101).solve()
        self.assertEqual(python.history, native.history)
        self.assertEqual(python.best_permutation, native.best_permutation)


if __name__ == '__main__':
    unittest.main(verbosity=2)
