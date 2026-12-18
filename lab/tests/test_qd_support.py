"""Checks for the QD evaluation service and archive-report data contract."""

import copy
import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch

from CVRP import BudgetedObjective, BudgetExhausted, ProblemInstance

spec = importlib.util.spec_from_file_location('plot_qd_archive', Path(__file__).parents[1] / 'experiments/plot_qd_archive.py')
reporting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reporting)


class QDSupportTests(unittest.TestCase):
    def setUp(self):
        self.instance = ProblemInstance('three', 3, (1, 1, 1),
                                        ((0, 1, 3), (1, 0, 1), (3, 1, 0)), (5, 5, 5))

    def test_one_evaluation_before_route_recovery_and_scalar_api_preserved(self):
        objective = BudgetedObjective(self.instance, budget=2, backend='python')
        original = ProblemInstance.routes
        def routes(instance, permutation):
            self.assertEqual(objective.evaluations, 1)
            self.assertEqual(objective.best_permutation, tuple(permutation))
            return original(instance, permutation)
        with patch.object(ProblemInstance, 'routes', routes):
            cost, count = objective.evaluate_with_route_count([0, 1, 2])
        self.assertEqual((cost, count), (12., 1))
        self.assertEqual(objective.remaining, 1)
        self.assertEqual(objective([0, 1, 2]), 12.)
        self.assertEqual(objective.evaluations, 2)
        with patch.object(ProblemInstance, 'routes', side_effect=AssertionError('Unevaluated route query')) as recover:
            with self.assertRaises(BudgetExhausted):
                objective.evaluate_with_route_count([0, 1, 2])
            recover.assert_not_called()

    def test_invalid_permutation_does_not_query_routes_or_spend_budget(self):
        objective = BudgetedObjective(self.instance, budget=1, backend='python')
        with patch.object(ProblemInstance, 'routes', side_effect=AssertionError('Invalid route query')) as recover:
            with self.assertRaises(ValueError):
                objective.evaluate_with_route_count([0, 0, 2])
            recover.assert_not_called()
        self.assertEqual(objective.evaluations, 0)

    def test_descriptor_follows_provided_tie_breaking(self):
        instance = ProblemInstance('tie', 3, (1, 1, 1), ((0, 0, 0),) * 3, (0, 0, 0))
        backends = ['python']
        if importlib.util.find_spec('CVRP._cvrp_cpp'):
            backends.append('cpp')
        for backend in backends:
            objective = BudgetedObjective(instance, budget=1, backend=backend)
            cost, count = objective.evaluate_with_route_count([0, 1, 2])
            self.assertEqual(cost, 0)
            self.assertEqual(count, len(instance.routes([0, 1, 2])))
            self.assertEqual(count, 3)  # Cheapest split is tied; route count is not minimized.
            self.assertEqual(objective.evaluations, 1)

    def record(self):
        return {'spec': {'n': 3}, 'evaluations': 4, 'history': [20., 25., 19., 19.], 'quality': 19.,
                'diagnostics': {'evaluation': [1, 2, 3, 4], 'route_count': [2, 3, 2, 2],
                                'archive_size': [1, 2, 2, 2], 'archive_changed': [True, True, True, False],
                                'archive': [{'route_count': 2, 'cost': 19., 'permutation': [0, 1, 2]},
                                            {'route_count': 3, 'cost': 25., 'permutation': [0, 2, 1]}]}}

    def test_reporting_accepts_aligned_archive_and_does_not_mutate(self):
        record = self.record()
        before = copy.deepcopy(record)
        self.assertEqual(reporting.validate_diagnostics(record), record['diagnostics']['archive'])
        self.assertEqual(record, before)

    def test_reporting_rejects_inconsistent_diagnostics(self):
        mutations = [lambda d: d['evaluation'].pop(),
                     lambda d: d['archive_size'].__setitem__(1, 1),
                     lambda d: d['archive_changed'].__setitem__(3, True),
                     lambda d: d['route_count'].__setitem__(0, True),
                     lambda d: d['archive'][0].__setitem__('cost', 20.),
                     lambda d: d['archive'][0].__setitem__('permutation', [0, 0, 1]),
                     lambda d: d['archive'].reverse()]
        for mutate in mutations:
            record = self.record()
            mutate(record['diagnostics'])
            with self.assertRaises(ValueError):
                reporting.validate_diagnostics(record)


if __name__ == '__main__':
    unittest.main()
