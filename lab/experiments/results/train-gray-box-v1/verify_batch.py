"""Validate complete gray-box training records, both prototypes and prior control."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path

from CVRP import load_instance, make_fitness
from CVRP.experiments.runner import (
    iter_records, load_manifest, provenance, read_record, record_name,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--baseline-reference", type=Path, required=True)
    parser.add_argument("--prior-control", type=Path)
    args = parser.parse_args()
    batch = args.batch
    control_dir = args.prior_control or batch / "control_reference"
    manifest = load_manifest(batch)
    plan = manifest["identity"]["plan"]
    assert plan["profile"] == plan["split"] == "train"
    assert manifest["identity"]["provenance"] == provenance("cpp")
    assert manifest["identity"]["provenance"]["git_revision"] == args.commit
    assert manifest["identity"]["provenance"]["git_dirty"] is False
    assert len(plan["runs"]) == 400 and not (batch / ".lock").exists()
    expected = Counter((s["instance"], s["algorithm"]) for s in plan["runs"])
    actual = Counter()
    instances, fitness = {}, {}
    reference_matches = evaluations = 0
    control_matched = False
    seconds = 0.0
    for record in iter_records(batch, manifest):
        spec = record["spec"]
        name, algorithm = spec["instance"], spec["algorithm"]
        assert name in plan["selection"]["train"] and name not in plan["selection"]["test"]
        assert record["evaluations"] == len(record["history"]) == spec["budget"] == 100 * spec["n"]
        if name not in instances:
            instances[name] = load_instance(name)
            fitness[name] = make_fitness(instances[name], backend="cpp")
        instance = instances[name]
        permutation = record["best_permutation"]
        assert sorted(permutation) == list(range(instance.n))
        assert fitness[name](permutation) == record["quality"] == record["best_cost"] == min(record["history"])
        assert instance.dynamic_programming_fitness(permutation) == record["quality"]
        routes = instance.routes(permutation)
        assert [node for route in routes for node in route] == permutation
        assert all(sum(instance.node_q[node] for node in route) <= instance.capacity for route in routes)
        recovered_cost = sum(
            instance.depot_dist[route[0]] + instance.depot_dist[route[-1]]
            + sum(instance.dist[a][b] for a, b in zip(route, route[1:]))
            for route in routes
        )
        assert recovered_cost == record["quality"]
        actual[(name, algorithm)] += 1
        evaluations += record["evaluations"]
        seconds += record["elapsed_seconds"]
        if algorithm in ("baseline", "greedy-ea"):
            previous = read_record(args.baseline_reference / "runs" / record_name(spec))
            assert all(record[key] == previous[key] for key in (
                "spec", "quality", "history", "evaluations", "best_permutation",
            ))
            reference_matches += 1
        if algorithm == "guided" and name == "X-n979-k58" and spec["seed"] == 1500:
            control = read_record(control_dir / "runs" / record_name(spec))
            assert all(record[key] == control[key] for key in (
                "spec", "quality", "history", "evaluations", "best_permutation", "diagnostics",
            ))
            control_matched = True
    assert actual == expected and len(actual) == 20 and all(count == 20 for count in actual.values())
    assert reference_matches == 200 and control_matched
    execution = json.loads((batch / "execution.json").read_text())
    wall_seconds = (
        datetime.fromisoformat(execution["finished_utc"])
        - datetime.fromisoformat(execution["started_utc"])
    ).total_seconds()
    report = {
        "runs": sum(actual.values()), "groups": len(actual), "repeats_per_group": 20,
        "train_instances": list(instances), "algorithms": list(dict.fromkeys(s["algorithm"] for s in plan["runs"])),
        "source_commit": args.commit, "source_matches_manifest": True,
        "backend": "cpp", "budget": "100*n", "total_evaluations": evaluations,
        "workers": execution["workers"], "best_costs_recomputed_cpp": True,
        "best_costs_recomputed_python": True, "route_costs_and_capacities_verified": True,
        "test_instances_used": False, "prototype_reference_runs_matched": reference_matches,
        "prior_control_reproduced": control_matched, "sum_run_elapsed_seconds": seconds,
        "wall_seconds": wall_seconds, "validated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (batch / "VALIDATION.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
