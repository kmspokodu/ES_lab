"""Verify the complete EDA training batch against its frozen source and baselines."""
import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from CVRP import load_instance, make_fitness
from CVRP.experiments.runner import iter_records, load_manifest, provenance, read_record, record_name

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('batch', type=Path)
parser.add_argument('--baseline-reference', type=Path, required=True)
args = parser.parse_args()
batch = args.batch
manifest = load_manifest(batch)
plan = manifest['identity']['plan']
assert plan['profile'] == plan['split'] == 'train'
assert manifest['identity']['provenance'] == provenance('cpp')
assert manifest['identity']['provenance']['git_revision'] == '4ae1709a905d280bcabf29baa366b864d00eaa2e'
assert manifest['identity']['provenance']['git_dirty'] is False
assert len(plan['runs']) == 300 and not (batch / '.lock').exists()
expected = Counter((s['instance'], s['algorithm']) for s in plan['runs'])
actual = Counter()
instances, fitness = {}, {}
seconds = 0.
reference_matches = 0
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
    assert all(sum(instance.node_q[i] for i in route) <= instance.capacity for route in instance.routes(permutation))
    actual[(name, algorithm)] += 1
    seconds += record['elapsed_seconds']
    if algorithm in ('baseline', 'greedy-ea'):
        previous = read_record(args.baseline_reference / 'runs' / record_name(spec))
        assert all(record[key] == previous[key] for key in ('spec', 'quality', 'history', 'evaluations', 'best_permutation'))
        reference_matches += 1
assert actual == expected and all(count == 20 for count in actual.values())
assert reference_matches == 200
execution = json.loads((batch / 'execution.json').read_text())
report = {'runs': sum(actual.values()), 'groups': len(actual), 'repeats_per_group': 20,
          'train_instances': list(instances), 'source_commit': manifest['identity']['provenance']['git_revision'],
          'backend': 'cpp', 'budget': '100*n', 'workers': execution['workers'],
          'source_matches_manifest': True, 'best_costs_recomputed': True,
          'route_capacities_verified': True, 'test_instances_used': False,
          'baseline_reference_runs_matched': reference_matches,
          'sum_run_elapsed_seconds': seconds,
          'validated_utc': datetime.now(timezone.utc).isoformat()}
(batch / 'VALIDATION.json').write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
