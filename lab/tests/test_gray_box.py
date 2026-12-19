"""Behavioral checks for distance-guided gray-box mutations and inherited search."""

import importlib.util
import itertools
import random
import unittest
from unittest.mock import Mock, call, patch

from CVRP import (
    GreedyInitializedEA, GuidedMutationEA, MixedMutationEA, ProblemInstance,
    load_instance, nearest_neighbor_permutation,
)


class GuidedMutationTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance(
            "five-clients", 3, (1, 1, 1, 1, 1),
            tuple(tuple(abs(i - j) for j in range(5)) for i in range(5)),
            (5, 6, 7, 8, 9),
        )

    def test_neighbors_rank_ties_and_cap(self):
        solver = GuidedMutationEA(self.instance, neighbor_count=2, backend="python")
        self.assertEqual(solver._build_neighbors(), ((1, 2), (0, 2), (1, 3), (2, 4), (3, 2)))
        for count in (1, 2, 20):
            solver.neighbor_count = count
            neighbors = solver._build_neighbors()
            self.assertIsInstance(neighbors, tuple)
            self.assertEqual(len(neighbors), self.instance.n)
            for a, row in enumerate(neighbors):
                self.assertIsInstance(row, tuple)
                self.assertNotIn(a, row)
                self.assertEqual(len(row), min(count, self.instance.n - 1))
                self.assertEqual(len(set(row)), len(row))
                distances = [(self.instance.dist[a][b], b) for b in row]
                self.assertEqual(distances, sorted(distances))
        tied = ProblemInstance("ties", 5, (1,) * 4, ((0, 1, 1, 1), (1, 0, 1, 1),
                                                     (1, 1, 0, 1), (1, 1, 1, 0)), (1,) * 4)
        self.assertEqual(
            GuidedMutationEA(tied, neighbor_count=2)._build_neighbors(),
            ((1, 2), (0, 2), (0, 1), (0, 1)),
        )

    def test_greedy_start_matches_prototype(self):
        expected = nearest_neighbor_permutation(self.instance)
        for seed in (1500, 1501, 42):
            solver = GuidedMutationEA(self.instance, budget=1, seed=seed, backend="python")
            parent = solver._initial_permutation(self.instance.n, random.Random(seed))
            self.assertEqual(parent, expected)
            gray = solver.solve()
            prototype = GreedyInitializedEA(self.instance, budget=1, seed=seed, backend="python").solve()
            self.assertEqual(gray.history, prototype.history)
            self.assertEqual(gray.best_permutation, prototype.best_permutation)
            self.assertEqual(gray.evaluations, 1)

    def test_guided_moves_adjacency_copy_and_relative_order(self):
        solver = GuidedMutationEA(self.instance, backend="python")
        for kind in (list, tuple):
            parent = kind([4, 0, 3, 1, 2])
            for i, j in itertools.permutations(range(5), 2):
                for method in ("_guided_inversion", "_guided_relocate"):
                    with self.subTest(kind=kind, method=method, i=i, j=j):
                        child = getattr(solver, method)(parent, i, j)
                        self.assertEqual(list(parent), [4, 0, 3, 1, 2])
                        self.assertIsNot(child, parent)
                        self.assertIsInstance(child, list)
                        self.assertEqual(sorted(child), list(range(5)))
                        if method == "_guided_relocate":
                            self.assertEqual(child.index(parent[j]), child.index(parent[i]) + 1)
                            self.assertEqual(
                                [x for x in child if x != parent[j]],
                                [x for x in parent if x != parent[j]],
                            )
                        else:
                            self.assertEqual(abs(child.index(parent[i]) - child.index(parent[j])), 1)
                            lo, hi = sorted((i, j))
                            self.assertEqual(child[:lo + 1], list(parent[:lo + 1]))
                            self.assertEqual(child[hi + 1:], list(parent[hi + 1:]))

    def test_directed_move_examples_and_single_client(self):
        solver = GuidedMutationEA(self.instance, backend="python")
        self.assertEqual(solver._guided_inversion([0, 1, 2, 3, 4], 1, 4), [0, 1, 4, 3, 2])
        self.assertEqual(solver._guided_inversion([0, 1, 2, 3, 4], 4, 1), [0, 1, 4, 3, 2])
        self.assertEqual(solver._guided_relocate([0, 1, 2, 3], 1, 3), [0, 1, 3, 2])
        self.assertEqual(solver._guided_relocate([0, 1, 2, 3], 3, 1), [0, 2, 3, 1])
        for method in ("_guided_inversion", "_guided_relocate"):
            parent = [0, 1, 2, 3]
            child = getattr(solver, method)(parent, 1, 2)
            self.assertEqual(child, parent)
            self.assertIsNot(child, parent)
            single = [0]
            result = getattr(solver, method)(single, 0, 0)
            self.assertEqual(result, single)
            self.assertIsNot(result, single)

    def test_mutation_uses_client_ids_then_positions(self):
        solver = GuidedMutationEA(self.instance, guided_probability=1, backend="python")
        solver.neighbors = ((2,), (0,), (1,), (4,), (3,))
        parent = [4, 0, 3, 1, 2]
        for choice in (0, 1):
            rng = Mock(spec=random.Random)
            rng.random.return_value = 0.999999
            rng.randrange.side_effect = [0, 0, choice]  # client a=0, b=2; positions 1 and 4
            with patch.object(solver, "_guided_inversion", return_value=[10]) as inverse, \
                    patch.object(solver, "_guided_relocate", return_value=[20]) as relocate:
                child = solver._mutate(parent, rng)
                if choice == 0:
                    self.assertEqual(child, [10])
                    inverse.assert_called_once_with(parent, 1, 4)
                    relocate.assert_not_called()
                else:
                    self.assertEqual(child, [20])
                    relocate.assert_called_once_with(parent, 1, 4)
                    inverse.assert_not_called()
            self.assertEqual(rng.randrange.call_args_list, [call(5), call(1), call(2)])
        self.assertEqual(parent, [4, 0, 3, 1, 2])

    def test_guided_probability_boundaries_and_fallback(self):
        parent = [4, 0, 3, 1, 2]
        for probability, draw, guided in ((0, 0, False), (0.8, 0.8, False),
                                           (0.8, 0.799999, True), (1, 0.999999, True)):
            solver = GuidedMutationEA(self.instance, guided_probability=probability, backend="python")
            solver.neighbors = ((2,), (0,), (1,), (4,), (3,))
            rng = Mock(spec=random.Random)
            rng.random.return_value = draw
            rng.randrange.side_effect = [0, 0, 0]
            with patch.object(MixedMutationEA, "_mutate", return_value=[99]) as fallback, \
                    patch.object(solver, "_guided_inversion", return_value=[10]) as inverse:
                result = solver._mutate(parent, rng)
                if guided:
                    self.assertEqual(result, [10])
                    inverse.assert_called_once_with(parent, 1, 4)
                    fallback.assert_not_called()
                else:
                    self.assertEqual(result, [99])
                    fallback.assert_called_once_with(parent, rng)
                    inverse.assert_not_called()
                    rng.randrange.assert_not_called()

    def test_budget_and_repeated_solve(self):
        single = ProblemInstance("single", 1, (1,), ((0,),), (2,))
        pair = ProblemInstance("pair", 1, (1, 1), ((0, 2), (2, 0)), (1, 1))
        for instance in (single, pair, self.instance):
            for probability in (0, 0.8, 1):
                for budget in (1, 2, 3, 9, 25):
                    with self.subTest(n=instance.n, probability=probability, budget=budget):
                        solver = GuidedMutationEA(
                            instance, budget=budget, seed=1500, backend="python",
                            guided_probability=probability, stagnation_limit=2,
                        )
                        first = solver.solve()
                        solver.neighbors = ((999,),)  # Must be rebuilt on the next solve.
                        second = solver.solve()
                        self.assertEqual(first.evaluations, budget)
                        self.assertEqual(len(first.history), budget)
                        self.assertEqual(first.best_cost, min(first.history))
                        self.assertEqual(sorted(first.best_permutation), list(range(instance.n)))
                        self.assertEqual(first.best_cost, instance.dynamic_programming_fitness(first.best_permutation))
                        self.assertEqual(first.history, second.history)
                        self.assertEqual(first.best_permutation, second.best_permutation)
                        self.assertEqual(len(solver.neighbors), instance.n)
                        if instance.n == 1:
                            self.assertEqual(solver.neighbors, ((),))

    def test_perturb_uses_gray_mutations_and_rebuilds_neighbors(self):
        instance = ProblemInstance("single", 1, (1,), ((0,),), (2,))
        solver = GuidedMutationEA(instance, budget=9, seed=1500, backend="python", stagnation_limit=2)
        with patch.object(solver, "_build_neighbors", wraps=solver._build_neighbors) as build, \
                patch.object(solver, "_mutate", wraps=solver._mutate) as mutate, \
                patch.object(solver, "_perturb", wraps=solver._perturb) as perturb:
            result = solver.solve()
        build.assert_called_once_with()
        self.assertEqual(perturb.call_count, 2)
        self.assertEqual(mutate.call_count, 6 + 2 * solver.perturbation_strength)
        self.assertEqual(result.evaluations, 9)
        self.assertEqual(list(result.history), [4] * 9)

    @unittest.skipUnless(importlib.util.find_spec("CVRP._cvrp_cpp"), "C++ extension unavailable")
    def test_native_matches_python(self):
        instance = load_instance("X-n101-k25")
        for probability in (0, 0.8, 1):
            for count in (1, 20):
                with self.subTest(probability=probability, count=count):
                    options = dict(budget=200, seed=1500, guided_probability=probability,
                                   neighbor_count=count, stagnation_limit=2)
                    python = GuidedMutationEA(instance, backend="python", **options).solve()
                    native = GuidedMutationEA(instance, backend="cpp", **options).solve()
                    self.assertEqual(python.history, native.history)
                    self.assertEqual(python.best_permutation, native.best_permutation)


if __name__ == "__main__":
    unittest.main()
