"""Validate complete QD training histories, every archive cell, and baselines."""
import argparse
import csv
import importlib.util
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import CVRP
from CVRP import load_instance, make_fitness
from CVRP.experiments.runner import iter_records, load_manifest, provenance, read_record, record_name

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('batch', type=Path)
parser.add_argument('--commit', required=True)
parser.add_argument('--baseline-reference', type=Path, required=True)
parser.add_argument('--prior-control', type=Path)
args = parser.parse_args()
batch = args.batch
control_dir = args.prior_control or batch / 'control_reference'
manifest = load_manifest(batch)
plan = manifest['identity']['plan']
assert plan['profile'] == plan['split'] == 'train'
assert manifest['identity']['provenance'] == provenance('cpp')
assert manifest['identity']['provenance']['git_revision'] == args.commit
assert manifest['identity']['provenance']['git_dirty'] is False
assert len(plan['runs']) == 300 and not (batch / '.lock').exists()
helper_path = Path(CVRP.__file__).resolve().parents[1] / 'experiments/plot_qd_archive.py'
module_spec = importlib.util.spec_from_file_location('qd_validation', helper_path)
plotter = importlib.util.module_from_spec(module_spec)
module_spec.loader.exec_module(plotter)
expected = Counter((s['instance'], s['algorithm']) for s in plan['runs'])
actual = Counter()
instances, fitness = {}, {}
seconds = 0.
reference_matches = archive_points = qd_runs = 0
control_matched = False
archive_rows = []
cell_counts = defaultdict(list)
observed = defaultdict(set)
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
    best_routes = instance.routes(permutation)
    assert all(sum(instance.node_q[i] for i in route) <= instance.capacity for route in best_routes)
    actual[(name, algorithm)] += 1
    seconds += record['elapsed_seconds']
    if algorithm in ('baseline', 'greedy-ea'):
        previous = read_record(args.baseline_reference / 'runs' / record_name(spec))
        assert all(record[key] == previous[key] for key in ('spec', 'quality', 'history', 'evaluations', 'best_permutation'))
        reference_matches += 1
        continue
    assert algorithm == 'qd'
    archive = plotter.validate_diagnostics(record)
    for entry in archive:
        assert fitness[name](entry['permutation']) == entry['cost']
        routes = instance.routes(entry['permutation'])
        assert len(routes) == entry['route_count']
        assert all(sum(instance.node_q[i] for i in route) <= instance.capacity for route in routes)
        observed[name].add(entry['route_count'])
        archive_points += 1
    assert min(entry['cost'] for entry in archive) == record['quality']
    qd_runs += 1
    cell_counts[name].append(len(archive))
    archive_rows.append({'instance': name, 'seed': spec['seed'], 'n': spec['n'],
                         'archive_cells': len(archive),
                         'min_route_count': min(e['route_count'] for e in archive),
                         'max_route_count': max(e['route_count'] for e in archive),
                         'best_route_count': len(best_routes), 'quality': record['quality'],
                         'elapsed_seconds': record['elapsed_seconds']})
    if name == 'X-n979-k58' and spec['seed'] == 800:
        control = read_record(control_dir / 'runs' / record_name(spec))
        assert all(record[key] == control[key] for key in
                   ('spec', 'quality', 'history', 'evaluations', 'best_permutation', 'diagnostics'))
        control_matched = True
assert actual == expected and all(count == 20 for count in actual.values())
assert reference_matches == 200 and qd_runs == 100 and control_matched
report_dir = batch / 'reports'
report_dir.mkdir(exist_ok=True)
archive_rows.sort(key=lambda row: (row['instance'], row['seed']))
with (report_dir / 'qd-archives.csv').open('w', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(archive_rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(archive_rows)
summary_rows = []
for name in plan['selection']['train']:
    counts = cell_counts[name]
    summary_rows.append({'instance': name, 'runs': len(counts), 'min_cells': min(counts),
                         'mean_cells': statistics.mean(counts), 'max_cells': max(counts),
                         'sample_std_cells': statistics.stdev(counts),
                         'union_cells': len(observed[name]),
                         'union_route_counts': ' '.join(map(str, sorted(observed[name])) )})
with (report_dir / 'qd-archive-summary.csv').open('w', encoding='utf-8', newline='') as stream:
    writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(summary_rows)
execution = json.loads((batch / 'execution.json').read_text())
report = {'runs': sum(actual.values()), 'groups': len(actual), 'repeats_per_group': 20,
          'train_instances': list(instances), 'source_commit': args.commit,
          'backend': 'cpp', 'budget': '100*n', 'workers': execution['workers'],
          'source_matches_manifest': True, 'best_costs_recomputed': True,
          'route_capacities_verified': True, 'test_instances_used': False,
          'baseline_reference_runs_matched': reference_matches,
          'qd_diagnostic_histories_verified': qd_runs,
          'qd_archive_points_recomputed': archive_points,
          'qd_archive_route_counts_verified': True, 'prior_control_reproduced': control_matched,
          'sum_run_elapsed_seconds': seconds,
          'validated_utc': datetime.now(timezone.utc).isoformat()}
(batch / 'VALIDATION.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
