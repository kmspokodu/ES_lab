"""Behavioral regression checks for the route-count QD implementation."""

import copy
import importlib.util
import json
import random
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from CVRP import RouteCountQD, QDArchiveEntry, ProblemInstance

spec = importlib.util.spec_from_file_location('qd_reporting', Path(__file__).parents[1] / 'experiments/plot_qd_archive.py')
reporting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporting)


class QualityDiversityTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance('three', 3, (1, 1, 1), ((0, 1, 30), (1, 0, 1), (30, 1, 0)), (5, 5, 5))

    def solver(self, **parameters):
        return RouteCountQD(self.instance, seed=800, backend='python', **parameters)

    def test_initial_and_inversion_copy_validity(self):
        solver = self.solver()
        for n in (1, 2, 8):
            for seed in range(25):
                parent = tuple(solver._initial_permutation(n, random.Random(seed)))
                self.assertEqual(sorted(parent), list(range(n)))
                before = tuple(parent)
                child = solver._mutate(parent, random.Random(seed))
                self.assertEqual(parent, before)
                self.assertIsInstance(child, list)
                self.assertEqual(sorted(child), list(range(n)))
                expected = list(parent)
                if n >= 2:
                    rng = random.Random(seed)
                    lo, hi = sorted((rng.randrange(n), rng.randrange(n)))
                    expected[lo:hi + 1] = reversed(expected[lo:hi + 1])
                self.assertEqual(child, expected)

    def test_archive_strict_improvement_new_worse_cell_and_no_alias(self):
        solver = self.solver()
        archive = {}
        candidate = [0, 1, 2]
        self.assertTrue(solver._update_archive(archive, candidate, 12., 1))
        original = archive[1]
        candidate[0] = 99
        self.assertEqual(original.permutation, (0, 1, 2))
        self.assertFalse(solver._update_archive(archive, [2, 1, 0], 12., 1))
        self.assertIs(archive[1], original)
        self.assertFalse(solver._update_archive(archive, [2, 1, 0], 13., 1))
        self.assertTrue(solver._update_archive(archive, [2, 1, 0], 11., 1))
        self.assertEqual(archive[1].cost, 11.)
        self.assertTrue(solver._update_archive(archive, [0, 2, 1], 21., 2))
        self.assertEqual(set(archive), {1, 2})

    def test_parent_selection_uniform_and_insertion_order_independent(self):
        solver = self.solver()
        archive = {3: QDArchiveEntry((2, 1, 0), 30.), 1: QDArchiveEntry((0, 1, 2), 10.), 2: QDArchiveEntry((1, 0, 2), 20.)}
        before = copy.deepcopy(archive)
        reversed_archive = dict(reversed(list(archive.items())))
        rng1, rng2 = random.Random(800), random.Random(800)
        sequence = [solver._select_parent(archive, rng1) for _ in range(9000)]
        self.assertEqual(sequence, [solver._select_parent(reversed_archive, rng2) for _ in range(9000)])
        counts = Counter(sequence)
        self.assertEqual(set(counts), set(archive.values()))
        self.assertTrue(all(abs(count - 3000) < 6 * (9000 * (1/3) * (2/3)) ** .5 for count in counts.values()))
        self.assertEqual(archive, before)

    def test_export_sorted_independent_json_snapshot(self):
        solver = self.solver()
        archive = {2: QDArchiveEntry((0, 2, 1), 21.), 1: QDArchiveEntry((0, 1, 2), 12.)}
        exported = solver._export_archive(archive)
        self.assertEqual([entry['route_count'] for entry in exported], [1, 2])
        json.dumps(exported, allow_nan=False)
        exported[0]['permutation'][0] = 99
        exported[0]['cost'] = -1
        self.assertEqual(archive[1], QDArchiveEntry((0, 1, 2), 12.))

    def check_result(self, solver, result):
        self.assertEqual(result.evaluations, solver.budget)
        self.assertEqual(len(result.history), solver.budget)
        self.assertEqual(result.best_cost, min(result.history))
        self.assertEqual(min(entry.cost for entry in solver.archive.values()), result.best_cost)
        for routes, entry in solver.archive.items():
            self.assertEqual(self.instance.dynamic_programming_fitness(entry.permutation), entry.cost)
            self.assertEqual(len(self.instance.routes(entry.permutation)), routes)
        record = {'spec': {'n': self.instance.n}, 'evaluations': result.evaluations,
                  'history': list(result.history), 'quality': result.best_cost,
                  'diagnostics': solver.diagnostics}
        reporting.validate_diagnostics(record)
        self.assertEqual(solver.diagnostics['archive'], solver._export_archive(solver.archive))

    def test_budget_boundaries_reset_and_diagnostics(self):
        for initial in (1, 20, 50):
            for budget in (1, 2, 19, 20, 21, 41):
                with self.subTest(initial=initial, budget=budget):
                    solver = self.solver(budget=budget, initial_samples=initial)
                    first = solver.solve()
                    diagnostic, archive = copy.deepcopy(solver.diagnostics), copy.deepcopy(solver.archive)
                    self.check_result(solver, first)
                    solver.archive[999] = QDArchiveEntry((0, 1, 2), -999.)
                    solver.diagnostics['junk'] = [999]
                    repeated = solver.solve()
                    self.assertEqual(first.history, repeated.history)
                    self.assertEqual(first.best_permutation, repeated.best_permutation)
                    self.assertEqual(diagnostic, solver.diagnostics)
                    self.assertEqual(archive, solver.archive)

    def test_new_worse_cell_keeps_global_best(self):
        solver = self.solver(budget=2, initial_samples=1)
        with patch.object(solver, '_initial_permutation', return_value=[0, 1, 2]), \
             patch.object(solver, '_mutate', return_value=[0, 2, 1]):
            result = solver.solve()
        self.assertEqual(list(result.history), [12., 21.])
        self.assertEqual(result.best_cost, 12.)
        self.assertEqual(result.best_permutation, (0, 1, 2))
        self.assertEqual(set(solver.archive), {1, 2})
        self.assertEqual(solver.diagnostics['archive_changed'], [True, True])
        self.check_result(solver, result)

    def test_single_client_noop_still_spends_budget(self):
        instance = ProblemInstance('one', 1, (1,), ((0,),), (5,))
        solver = RouteCountQD(instance, budget=7, initial_samples=1, seed=800, backend='python')
        result = solver.solve()
        self.assertEqual(result.evaluations, 7)
        self.assertEqual(result.best_permutation, (0,))
        self.assertEqual(solver.diagnostics['archive_size'], [1] * 7)
        self.assertEqual(solver.diagnostics['archive_changed'], [True] + [False] * 6)
        self.assertEqual(solver.diagnostics['evaluation'], list(range(1, 8)))

    @unittest.skipUnless(importlib.util.find_spec('CVRP._cvrp_cpp'), 'C++ extension unavailable')
    def test_cpp_matches_python(self):
        python = self.solver(budget=101)
        native = RouteCountQD(self.instance, budget=101, seed=800, backend='cpp')
        py_result, native_result = python.solve(), native.solve()
        self.assertEqual(py_result.history, native_result.history)
        self.assertEqual(py_result.best_permutation, native_result.best_permutation)
        self.assertEqual(python.archive, native.archive)
        self.assertEqual(python.diagnostics, native.diagnostics)


if __name__ == '__main__':
    unittest.main(verbosity=2)
