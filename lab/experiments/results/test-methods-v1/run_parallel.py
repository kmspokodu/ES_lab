"""Run a frozen experiment plan, with bounded workers and one atomic writer."""
from __future__ import annotations

import argparse
import concurrent.futures as futures
import multiprocessing
import os
from datetime import datetime, timezone
from pathlib import Path

from CVRP import load_instance
from CVRP.evaluation import evaluate_optimizer
from CVRP.experiments.protocol import SCHEMA_VERSION, SOLVERS, digest, load_plan, read_json
from CVRP.experiments.runner import (atomic_json, batch_lock, iter_records, load_manifest,
                                     provenance, record_name, validate_record)

_instances = {}


def execute(spec: dict) -> dict:
    name = spec['instance']
    if name not in _instances:
        _instances[name] = load_instance(name)
    instance = _instances[name]
    if instance.n != spec['n']:
        raise ValueError('Instance customer count does not match plan')
    solver = SOLVERS[spec['solver']](instance, budget=spec['budget'], seed=spec['seed'],
                                   backend=spec['backend'], **spec['parameters'])
    report = evaluate_optimizer(solver)
    result = report.result
    return {'schema_version': SCHEMA_VERSION, 'spec': spec, 'quality': report.quality,
            'best_cost': result.best_cost, 'evaluations': result.evaluations,
            'elapsed_seconds': result.elapsed_seconds, 'best_permutation': list(result.best_permutation),
            'history': list(result.history), 'diagnostics': getattr(solver, 'diagnostics', {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--profile', choices=('smoke', 'train', 'test'), default='train')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--source-provenance', type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    plan = load_plan(args.config, args.profile)
    source = provenance(plan['runs'][0]['backend'])
    if args.source_provenance and source != read_json(args.source_provenance):
        raise ValueError('Frozen source or environment does not match the saved provenance')
    identity = {'plan': plan, 'provenance': source}
    fingerprint = digest(identity)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    with batch_lock(output):
        manifest_path = output / 'manifest.json'
        if manifest_path.exists():
            manifest = load_manifest(output)
            if manifest['fingerprint'] != fingerprint:
                raise ValueError('Plan, source or environment changed; use a new output directory')
        else:
            if any(p.name != '.lock' for p in output.iterdir()):
                raise ValueError('Output directory is not empty')
            manifest = {'schema_version': SCHEMA_VERSION, 'identity': identity,
                        'fingerprint': fingerprint, 'created_utc': datetime.now(timezone.utc).isoformat()}
            atomic_json(manifest_path, manifest)
        completed = {record_name(record['spec']) for record in iter_records(output, manifest)}
        count = len(completed)
        atomic_json(output / 'execution.json', {'workers': args.workers, 'writer_pid': os.getpid(),
                    'scheduling': 'mixed-best first, descending customer count, at most workers active jobs',
                    'started_utc': datetime.now(timezone.utc).isoformat(),
                    'note': 'Per-run elapsed times include concurrent CPU load; use Q_B for quality comparison.'})

        def save(record):
            nonlocal count
            if record['evaluations'] != record['spec']['budget']:
                raise ValueError('Run did not use the full budget')
            record['fingerprint'] = fingerprint
            validate_record(record, record['spec'], fingerprint)
            atomic_json(output / 'runs' / record_name(record['spec']), record, compressed=True)
            completed.add(record_name(record['spec']))
            count += 1
            spec = record['spec']
            print(f"[{count}/{len(plan['runs'])}] {spec['algorithm']} {spec['instance']} "
                  f"seed={spec['seed']} Q_B={record['quality']:g} "
                  f"evaluations={record['evaluations']}/{spec['budget']} "
                  f"seconds={record['elapsed_seconds']:.2f}", flush=True)

        pending = [spec for spec in plan['runs'] if record_name(spec) not in completed]
        pending.sort(key=lambda spec: (spec['algorithm'] == 'mixed-best', spec['n']), reverse=True)
        queue = iter(pending)
        print(f'START: {len(pending)} pending runs, {args.workers} workers', flush=True)
        context = multiprocessing.get_context('spawn')
        with futures.ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:
            active = {}
            for _ in range(args.workers):
                spec = next(queue, None)
                if spec is not None:
                    active[pool.submit(execute, spec)] = spec
            while active:
                ready, _ = futures.wait(active, return_when=futures.FIRST_COMPLETED)
                for future in ready:
                    expected = active.pop(future)
                    record = future.result()
                    if record['spec'] != expected:
                        raise ValueError('Worker returned another run')
                    save(record)
                    spec = next(queue, None)
                    if spec is not None:
                        active[pool.submit(execute, spec)] = spec
        assert count == len(plan['runs'])
        execution = read_json(output / 'execution.json')
        execution['finished_utc'] = datetime.now(timezone.utc).isoformat()
        execution['completed_runs'] = count
        atomic_json(output / 'execution.json', execution)
        print(f'COMPLETE: {count} saved runs', flush=True)


if __name__ == '__main__':
    main()
