"""Plot occupied QD archive cells and occupancy over fitness evaluations."""

import argparse
import csv
import math
from pathlib import Path

from CVRP.experiments.runner import load_manifest, read_record, record_name, validate_record


def validate_diagnostics(record: dict) -> list[dict]:
    """Check that archive diagnostics agree with every recorded fitness call."""
    diagnostic = record.get('diagnostics')
    count, n = record['evaluations'], record['spec']['n']
    keys = ('evaluation', 'route_count', 'archive_size', 'archive_changed')
    if (not isinstance(diagnostic, dict)
            or any(not isinstance(diagnostic.get(key), list) or len(diagnostic[key]) != count for key in keys)
            or any(type(i) is not int for i in diagnostic['evaluation'])
            or diagnostic['evaluation'] != list(range(1, count + 1))):
        raise ValueError('Expected aligned QD diagnostics for every evaluation')
    best = {}
    for cost, routes, size, changed in zip(record['history'], diagnostic['route_count'],
                                          diagnostic['archive_size'], diagnostic['archive_changed']):
        if (type(routes) is not int or not 1 <= routes <= n
                or type(size) is not int or type(changed) is not bool):
            raise ValueError('Invalid route count, archive size or change flag')
        expected = routes not in best or cost < best[routes]
        if changed != expected:
            raise ValueError('Archive change flags disagree with recorded costs')
        if expected:
            best[routes] = cost
        if size != len(best):
            raise ValueError('Archive occupancy disagrees with observed route counts')
    archive = diagnostic.get('archive')
    if not isinstance(archive, list) or len(archive) != len(best):
        raise ValueError('Expected a final archive entry for every observed route count')
    seen = []
    for entry in archive:
        if not isinstance(entry, dict):
            raise ValueError('Expected archive entry objects')
        routes, cost, permutation = entry.get('route_count'), entry.get('cost'), entry.get('permutation')
        if (type(routes) is not int or routes not in best or routes in seen
                or type(cost) not in (int, float) or not math.isfinite(cost) or cost != best[routes]
                or not isinstance(permutation, list) or len(permutation) != n
                or any(type(i) is not int for i in permutation) or sorted(permutation) != list(range(n))):
            raise ValueError('Invalid final archive entry')
        seen.append(routes)
    if seen != sorted(best) or min(best.values()) != record['quality']:
        raise ValueError('Archive keys or global best disagree with the run')
    return archive


def plot_run(batch: Path, instance: str, seed: int, algorithm: str = 'qd') -> Path:
    manifest = load_manifest(batch)
    matches = [spec for spec in manifest['identity']['plan']['runs']
               if (spec['algorithm'], spec['instance'], spec['seed']) == (algorithm, instance, seed)]
    if len(matches) != 1:
        raise ValueError('Exactly one matching run must exist in the saved plan')
    spec = matches[0]
    record = read_record(batch / 'runs' / record_name(spec))
    validate_record(record, spec, manifest['fingerprint'])
    archive = validate_diagnostics(record)

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, axes = plt.subplots(2, 1, figsize=(9, 7))
    axes[0].bar([e['route_count'] for e in archive], [e['cost'] for e in archive], width=.6)
    axes[0].set(xlabel='Route count (occupied cells)', ylabel='Best cost in cell',
                title=f"{instance} | {algorithm} | seed={seed} | {record['evaluations']}/{spec['budget']}")
    axes[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].step(record['diagnostics']['evaluation'], record['diagnostics']['archive_size'], where='post')
    axes[1].set(xlabel='Fitness evaluations', ylabel='Occupied archive cells')
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))
    for ax in axes:
        ax.grid(axis='y', alpha=.25)
        ax.set_axisbelow(True)
    fig.tight_layout()
    report = batch / 'reports'
    report.mkdir(exist_ok=True)
    target = report / f'qd-archive--{algorithm}--{instance}--{seed}.png'
    fig.savefig(target, dpi=150)
    plt.close(fig)
    with target.with_suffix('.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['route_count', 'cost'], lineterminator='\n')
        writer.writeheader()
        writer.writerows({'route_count': e['route_count'], 'cost': e['cost']} for e in archive)
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=Path, required=True)
    parser.add_argument('--instance', required=True)
    parser.add_argument('--seed', type=int, default=800)
    parser.add_argument('--algorithm', default='qd')
    args = parser.parse_args()
    try:
        print(plot_run(args.batch, args.instance, args.seed, args.algorithm))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f'error: {error}\n')
