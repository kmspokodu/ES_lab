"""Behavioral checks for mixed mutations, stagnation and black-box restarts."""

import importlib.util
import random
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from CVRP import BudgetedObjective, MixedMutationEA, ProblemInstance, load_instance


class MixedMutationTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance(
            "five-clients", 3, (1, 1, 1, 1, 1),
            tuple(tuple(abs(i - j) for j in range(5)) for i in range(5)),
            (5, 6, 7, 8, 9),
        )

    def test_operator_examples_and_input_immutability(self):
        solver = MixedMutationEA(self.instance, backend="python")
        examples = (
            ("_invert", [1, 3], [0, 4, 3, 2, 1]),
            ("_invert", [4, 1], [0, 4, 3, 2, 1]),
            ("_invert", [0, 3], [4, 3, 2, 1, 0]),
            ("_relocate", [1, 3], [0, 2, 3, 4, 1]),
            ("_relocate", [4, 1], [0, 4, 1, 2, 3]),
            ("_relocate", [1, 1], [0, 2, 1, 3, 4]),
            ("_swap", [1, 3], [0, 4, 2, 3, 1]),
            ("_swap", [4, 1], [0, 4, 2, 3, 1]),
        )
        for method, draws, expected in examples:
            for kind in (list, tuple):
                with self.subTest(method=method, draws=draws, kind=kind):
                    parent = kind(range(5))
                    rng = Mock(spec=random.Random)
                    rng.randrange.side_effect = draws
                    child = getattr(solver, method)(parent, rng)
                    self.assertEqual(child, expected)
                    self.assertEqual(list(parent), list(range(5)))
                    self.assertIsNot(child, parent)

    def test_mutations_valid_reproducible_and_single_client_safe(self):
        solver = MixedMutationEA(self.instance, backend="python")
        for n in (1, 2, 5, 20):
            for seed in range(20):
                parent = solver._initial_permutation(n, random.Random(seed))
                self.assertEqual(sorted(parent), list(range(n)))
                self.assertEqual(
                    parent, solver._initial_permutation(n, random.Random(seed))
                )
                for method in ("_invert", "_relocate", "_swap", "_mutate", "_perturb"):
                    with self.subTest(n=n, seed=seed, method=method):
                        before = parent.copy()
                        child = getattr(solver, method)(parent, random.Random(seed))
                        self.assertEqual(sorted(child), list(range(n)))
                        self.assertEqual(parent, before)
                        self.assertIsNot(child, parent)
                        self.assertEqual(
                            child, getattr(solver, method)(parent, random.Random(seed))
                        )
                        if n >= 2 and method != "_perturb":
                            self.assertNotEqual(child, parent)

    def test_mixed_dispatch_and_inversion_only(self):
        solver = MixedMutationEA(self.instance, backend="python")
        parent = list(range(5))
        methods = ("_invert", "_relocate", "_swap")
        with patch.object(solver, "_invert", return_value=[1]) as invert, \
                patch.object(solver, "_relocate", return_value=[2]) as relocate, \
                patch.object(solver, "_swap", return_value=[3]) as swap:
            operators = (invert, relocate, swap)
            for choice in range(3):
                for operator in operators:
                    operator.reset_mock()
                rng = Mock(spec=random.Random)
                rng.randrange.return_value = choice
                self.assertEqual(solver._mutate(parent, rng), [choice + 1])
                rng.randrange.assert_called_once_with(3)
                for index, operator in enumerate(operators):
                    self.assertEqual(operator.call_count, int(index == choice), methods[index])
            solver.mutation_mode = "inversion"
            rng = Mock(spec=random.Random)
            invert.reset_mock()
            self.assertEqual(solver._mutate(parent, rng), [1])
            invert.assert_called_once_with(parent, rng)
            rng.randrange.assert_not_called()

    def test_acceptance_and_sequential_perturbation(self):
        solver = MixedMutationEA(self.instance, backend="python", perturbation_strength=3)
        self.assertTrue(solver._accept(10, 9))
        self.assertTrue(solver._accept(10, 10))
        self.assertFalse(solver._accept(10, 11))
        best = tuple(range(5))
        steps = [[1, 0, 2, 3, 4], [1, 2, 0, 3, 4], [1, 2, 3, 0, 4]]
        rng = random.Random(1100)
        with patch.object(solver, "_mutate", side_effect=steps) as mutate:
            child = solver._perturb(best, rng)
        self.assertEqual(child, steps[-1])
        self.assertEqual(best, tuple(range(5)))
        self.assertEqual(
            mutate.call_args_list,
            [call(list(best), rng), call(steps[0], rng), call(steps[1], rng)],
        )

    def test_restart_strategy_dispatch(self):
        best = tuple(range(5))
        rng = random.Random(1100)
        for strategy in ("random", "best"):
            solver = MixedMutationEA(self.instance, backend="python", restart_strategy=strategy)
            with patch.object(solver, "_initial_permutation", return_value=[1]) as initial, \
                    patch.object(solver, "_perturb", return_value=[2]) as perturb:
                result = solver._restart_permutation(5, best, rng)
                if strategy == "random":
                    self.assertEqual(result, [1])
                    initial.assert_called_once_with(5, rng)
                    perturb.assert_not_called()
                else:
                    self.assertEqual(result, [2])
                    perturb.assert_called_once_with(best, rng)
                    initial.assert_not_called()

    def test_restarts_use_global_best_and_accept_worse_current(self):
        solver = MixedMutationEA(self.instance, backend="python", stagnation_limit=1)
        # During search the instance exposes n only; routes and other data are absent.
        solver.instance = SimpleNamespace(n=5)
        objective = BudgetedObjective(self.instance, budget=7, backend="python")
        values = iter((10, 5, 5, 20, 19, 19, 30))
        objective._fitness = lambda permutation: next(values)
        initial = [0, 1, 2, 3, 4]
        best = [1, 0, 2, 3, 4]
        equal = [2, 0, 1, 3, 4]
        restart = [3, 0, 1, 2, 4]
        improved_current = [4, 0, 1, 2, 3]
        equal_again = [4, 1, 0, 2, 3]
        rng = random.Random(1100)
        with patch.object(solver, "_initial_permutation", return_value=initial), \
                patch.object(solver, "_mutate", side_effect=[best, equal, improved_current, equal_again]) as mutate, \
                patch.object(solver, "_restart_permutation", side_effect=[restart, initial]) as restart_method:
            solver._optimize(objective, rng)
        self.assertEqual(list(objective.history), [10, 5, 5, 20, 19, 19, 30])
        self.assertEqual(objective.evaluations, 7)
        self.assertEqual(objective.remaining, 0)
        self.assertEqual(objective.best_permutation, tuple(best))
        self.assertEqual(objective.best_cost, 5)
        self.assertEqual(
            mutate.call_args_list,
            [call(initial, rng), call(best, rng), call(restart, rng), call(improved_current, rng)],
        )
        self.assertEqual(
            restart_method.call_args_list,
            [call(5, tuple(best), rng), call(5, tuple(best), rng)],
        )

    def test_rejected_offspring_preserve_parent_and_count_toward_stagnation(self):
        solver = MixedMutationEA(self.instance, backend="python", stagnation_limit=2)
        objective = BudgetedObjective(self.instance, budget=4, backend="python")
        values = iter((10, 12, 11, 20))
        objective._fitness = lambda permutation: next(values)
        parent = list(range(5))
        candidate = parent[::-1]
        rng = random.Random(1100)
        with patch.object(solver, "_initial_permutation", return_value=parent), \
                patch.object(solver, "_mutate", return_value=candidate) as mutate, \
                patch.object(solver, "_restart_permutation", return_value=candidate) as restart:
            solver._optimize(objective, rng)
        self.assertEqual(mutate.call_args_list, [call(parent, rng), call(parent, rng)])
        restart.assert_called_once_with(5, tuple(parent), rng)
        self.assertEqual(objective.evaluations, 4)
        self.assertEqual(objective.best_cost, 10)

    def test_budget_repeated_solve_and_one_client_for_all_modes(self):
        single = ProblemInstance("single", 1, (1,), ((0,),), (2,))
        for instance in (single, self.instance):
            for mutation in ("inversion", "mixed"):
                for restart in ("random", "best"):
                    for budget in (1, 2, 3, 9, 25):
                        with self.subTest(n=instance.n, mutation=mutation, restart=restart, budget=budget):
                            solver = MixedMutationEA(
                                instance, budget=budget, seed=1100, backend="python",
                                mutation_mode=mutation, restart_strategy=restart,
                                stagnation_limit=2,
                            )
                            first, second = solver.solve(), solver.solve()
                            self.assertEqual(first.evaluations, budget)
                            self.assertEqual(len(first.history), budget)
                            self.assertEqual(first.best_cost, min(first.history))
                            self.assertEqual(sorted(first.best_permutation), list(range(instance.n)))
                            self.assertEqual(
                                first.best_cost, instance.dynamic_programming_fitness(first.best_permutation)
                            )
                            self.assertEqual(first.history, second.history)
                            self.assertEqual(first.best_permutation, second.best_permutation)

    @unittest.skipUnless(importlib.util.find_spec("CVRP._cvrp_cpp"), "C++ extension unavailable")
    def test_native_matches_python_on_debug_instance(self):
        instance = load_instance("X-n101-k25")
        for mutation in ("inversion", "mixed"):
            for restart in ("random", "best"):
                options = dict(
                    budget=200, seed=1100, mutation_mode=mutation,
                    restart_strategy=restart, stagnation_limit=2,
                )
                with self.subTest(mutation=mutation, restart=restart):
                    python = MixedMutationEA(instance, backend="python", **options).solve()
                    native = MixedMutationEA(instance, backend="cpp", **options).solve()
                    self.assertEqual(python.history, native.history)
                    self.assertEqual(python.best_permutation, native.best_permutation)


if __name__ == "__main__":
    unittest.main()
