"""Independently validate a complete preregistered held-out black-box batch."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess

import CVRP
from CVRP import load_instance, make_fitness
from CVRP.experiments.protocol import digest
from CVRP.experiments.runner import iter_records, load_manifest, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--commit", required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.batch)
    plan = manifest["identity"]["plan"]
    assert plan["profile"] == plan["split"] == "test"
    assert manifest["identity"]["provenance"] == provenance("cpp")
    assert manifest["identity"]["provenance"]["git_revision"] == args.commit
    assert manifest["identity"]["provenance"]["git_dirty"] is False
    assert len(plan["runs"]) == 400 and not (args.batch / ".lock").exists()
    lab = Path(CVRP.__file__).resolve().parents[1]
    protocol_bytes = (lab / "experiments/black-box-final-protocol.json").read_bytes()
    assert protocol_bytes == subprocess.check_output(
        ["git", "show", f"{args.commit}:lab/experiments/black-box-final-protocol.json"], cwd=lab,
    )
    protocol = json.loads(protocol_bytes)
    assert digest(plan["config"]) == protocol["config_digest"]
    assert digest(plan["selection"]) == protocol["selection_digest"]
    commit_time = int(subprocess.check_output(["git", "show", "-s", "--format=%ct", args.commit], cwd=lab))
    assert datetime.fromtimestamp(commit_time, timezone.utc) <= datetime.fromisoformat(manifest["created_utc"])
    expected = Counter((s["instance"], s["algorithm"]) for s in plan["runs"])
    actual = Counter()
    instances, fitness = {}, {}
    evaluations = 0
    for record in iter_records(args.batch, manifest):
        spec = record["spec"]
        name, algorithm = spec["instance"], spec["algorithm"]
        assert name in plan["selection"]["test"] and name not in plan["selection"]["train"]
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
        assert sum(
            instance.depot_dist[route[0]] + instance.depot_dist[route[-1]]
            + sum(instance.dist[a][b] for a, b in zip(route, route[1:]))
            for route in routes
        ) == record["quality"]
        actual[(name, algorithm)] += 1
        evaluations += record["evaluations"]
    assert actual == expected and len(actual) == 20 and all(count == 20 for count in actual.values())
    execution = json.loads((args.batch / "execution.json").read_text())
    wall = (datetime.fromisoformat(execution["finished_utc"])
            - datetime.fromisoformat(execution["started_utc"])).total_seconds()
    result = {
        "runs": sum(actual.values()), "groups": len(actual), "repeats_per_group": 20,
        "test_instances": protocol["instances"], "training_instances_used": False,
        "source_commit": args.commit, "source_matches_manifest": True,
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "protocol_committed_before_run": True, "backend": "cpp", "budget": "100*n",
        "total_evaluations": evaluations, "workers": execution["workers"],
        "best_costs_recomputed_cpp": True, "best_costs_recomputed_python": True,
        "route_costs_and_capacities_verified": True, "wall_seconds": wall,
        "validated_utc": datetime.now(timezone.utc).isoformat(),
    }
    (args.batch / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
