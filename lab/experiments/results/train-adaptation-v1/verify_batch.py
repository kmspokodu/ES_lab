"""Validate complete training results and aggregate mutation diagnostics."""
import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from CVRP import load_instance, make_fitness
from CVRP.experiments.runner import iter_records, load_manifest, provenance, read_record, record_name

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('batch', type=Path)
parser.add_argument('--commit', required=True)
parser.add_argument('--baseline-reference', type=Path)
args = parser.parse_args()
batch = args.batch
manifest = load_manifest(batch)
plan = manifest['identity']['plan']
assert plan['profile'] == 'train' and plan['split'] == 'train'
assert manifest['identity']['provenance'] == provenance('cpp')
assert manifest['identity']['provenance']['git_revision'] == args.commit
assert manifest['identity']['provenance']['git_dirty'] is False
assert len(plan['runs']) == 400
assert not (batch / '.lock').exists()
expected = Counter((s['instance'], s['algorithm']) for s in plan['runs'])
actual = Counter()
instances, fitness = {}, {}
seconds = 0.0
reference_matches = 0
diagnostic_groups = defaultdict(lambda: Counter(runs=0, candidates=0, zero_mutations=0,
                                               strict_improvements=0, at_theta_min=0,
                                               theta_sum=0.0, last_theta_sum=0.0))
for record in iter_records(batch, manifest):
    spec = record['spec']
    name, algorithm = spec['instance'], spec['algorithm']
    assert name in plan['selection']['train'] and name not in plan['selection']['test']
    assert record['evaluations'] == spec['budget'] == 100 * spec['n']
    if name not in instances:
        instances[name] = load_instance(name)
        fitness[name] = make_fitness(instances[name], backend='cpp')
    instance = instances[name]
    permutation = record['best_permutation']
    assert fitness[name](permutation) == record['quality'] == min(record['history'])
    routes = instance.routes(permutation)
    assert all(sum(instance.node_q[i] for i in route) <= instance.capacity for route in routes)
    actual[(name, algorithm)] += 1
    seconds += record['elapsed_seconds']
    if algorithm not in ('fixed-step', 'adaptive-step'):
        if args.baseline_reference:
            previous = read_record(args.baseline_reference / 'runs' / record_name(spec))
            assert all(record[key] == previous[key] for key in
                       ('spec', 'quality', 'best_permutation', 'history', 'evaluations'))
            reference_matches += 1
        continue
    diagnostic = record['diagnostics']
    n_eval = record['evaluations']
    assert set(diagnostic) == {'evaluation', 'theta', 'inversion_count', 'improved'}
    assert all(len(values) == n_eval for values in diagnostic.values())
    assert all(type(v) is int for v in diagnostic['evaluation'])
    assert diagnostic['evaluation'] == list(range(1, n_eval + 1))
    assert diagnostic['inversion_count'][0] is None
    assert diagnostic['improved'][0] is None
    theta = spec['parameters']['theta']
    assert diagnostic['theta'][0] == theta
    window_count = window_successes = 0
    parent_cost = record['history'][0]
    aggregate = diagnostic_groups[(name, algorithm)]
    aggregate['runs'] += 1
    for cost, used_theta, inversions, improved in zip(record['history'][1:],
            diagnostic['theta'][1:], diagnostic['inversion_count'][1:], diagnostic['improved'][1:]):
        assert type(used_theta) in (int, float) and math.isfinite(used_theta) and used_theta > 0
        assert math.isclose(used_theta, theta, rel_tol=1e-14)
        assert type(inversions) is int and inversions >= 0
        assert type(improved) is bool and improved == (cost < parent_cost)
        if inversions == 0:
            assert cost == parent_cost and not improved
        aggregate['candidates'] += 1
        aggregate['zero_mutations'] += inversions == 0
        aggregate['strict_improvements'] += improved
        aggregate['theta_sum'] += used_theta
        if algorithm == 'adaptive-step':
            lower, upper = spec['parameters']['theta_min'], spec['parameters']['theta_max']
            assert lower <= used_theta <= upper
            aggregate['at_theta_min'] += used_theta == lower
        else:
            assert used_theta == spec['parameters']['theta']
        parent_cost = min(parent_cost, cost)
        window_count += 1
        window_successes += improved
        if window_count == spec['parameters']['update_interval']:
            if algorithm == 'adaptive-step':
                rate = window_successes / window_count
                target, factor = spec['parameters']['target_success_rate'], spec['parameters']['adaptation_factor']
                if rate > target:
                    theta *= factor
                elif rate < target:
                    theta /= factor
                theta = min(upper, max(lower, theta))
            window_count = window_successes = 0
    aggregate['last_theta_sum'] += diagnostic['theta'][-1]
assert actual == expected and all(count == 20 for count in actual.values())
rows = []
for (name, algorithm), values in sorted(diagnostic_groups.items()):
    count = values['candidates']
    rows.append({'instance': name, 'algorithm': algorithm, 'runs': values['runs'],
                 'candidate_evaluations': count, 'zero_mutations': values['zero_mutations'],
                 'zero_mutation_fraction': values['zero_mutations'] / count,
                 'strict_improvements': values['strict_improvements'],
                 'strict_improvement_fraction': values['strict_improvements'] / count,
                 'mean_used_theta': values['theta_sum'] / count,
                 'mean_last_used_theta': values['last_theta_sum'] / values['runs'],
                 'fraction_at_theta_min': values['at_theta_min'] / count if algorithm == 'adaptive-step' else ''})
report_dir = batch / 'reports'
report_dir.mkdir(exist_ok=True)
with (report_dir / 'diagnostics-summary.csv').open('w', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
report = {'runs': sum(actual.values()), 'groups': len(actual), 'repeats_per_group': 20,
          'train_instances': list(instances), 'backend': 'cpp', 'budget': '100*n',
          'source_commit': args.commit, 'source_matches_manifest': True,
          'best_costs_recomputed': True, 'route_capacities_verified': True,
          'test_instances_used': False, 'sum_solver_seconds': seconds,
          'diagnostic_runs_checked': sum(v['runs'] for v in diagnostic_groups.values()),
          'diagnostic_alignment_verified': True, 'strict_success_flags_verified': True,
          'zero_mutations_spend_budget': True, 'theta_window_updates_verified': True,
          'diagnostic_summary': 'reports/diagnostics-summary.csv',
          'baseline_reference_runs_matched': reference_matches}
(batch / 'VALIDATION.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps(report, indent=2))
