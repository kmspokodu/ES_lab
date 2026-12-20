"""Independently verify final costs, capacity, QD archives and mutation diagnostics."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess

from analyze_methods_final import load_inputs
from plot_qd_archive import validate_diagnostics
from CVRP import load_instance
from CVRP.problem import make_fitness
from CVRP.experiments.runner import iter_records, load_manifest


def verify(batch, references, protocol_path):
    protocol, manifest, groups = load_inputs(batch, references, protocol_path)
    revision = manifest["identity"]["provenance"]["git_revision"]
    committed_at = subprocess.check_output(["git", "show", "-s", "--format=%cI", revision], text=True).strip()
    if datetime.fromisoformat(committed_at) > datetime.fromisoformat(manifest["created_utc"]):
        raise ValueError("The source commit must precede the batch")
    instances, fitnesses = {}, {}

    def check(name, permutation, cost, route_count=None):
        if name not in instances:
            instances[name] = load_instance(name)
            fitnesses[name] = make_fitness(instances[name], "cpp")
        instance = instances[name]
        if sorted(permutation) != list(range(instance.n)):
            raise ValueError("Invalid permutation")
        if fitnesses[name](permutation) != cost or instance.dynamic_programming_fitness(permutation) != cost:
            raise ValueError("Saved cost differs from C++ or Python fitness")
        routes = instance.routes(permutation)
        if route_count is not None and len(routes) != route_count:
            raise ValueError("QD cell differs from the official route count")
        if [v for route in routes for v in route] != list(permutation):
            raise ValueError("Routes do not reproduce the permutation")
        if any(not route or sum(instance.node_q[v] for v in route) > instance.capacity for route in routes):
            raise ValueError("Infeasible route")
        actual = sum(instance.depot_dist[route[0]] + instance.depot_dist[route[-1]]
                     + sum(instance.dist[a][b] for a, b in zip(route, route[1:])) for route in routes)
        if actual != cost:
            raise ValueError("Recovered routes differ from the saved cost")

    runs = evaluations = archives = 0
    adaptation = []
    for path in [batch, *references.values()]:
        current = load_manifest(path)
        for record in iter_records(path, current):
            spec = record["spec"]
            check(spec["instance"], record["best_permutation"], record["quality"])
            runs += 1
            evaluations += record["evaluations"]
            if spec["algorithm"] == "qd":
                for entry in validate_diagnostics(record):
                    check(spec["instance"], entry["permutation"], entry["cost"], entry["route_count"])
                    archives += 1
            if spec["algorithm"] in ("fixed-step", "adaptive-step"):
                diagnostic = record["diagnostics"]
                count = record["evaluations"]
                if (diagnostic["evaluation"] != list(range(1, count + 1))
                        or any(len(diagnostic[key]) != count for key in ("theta", "inversion_count", "improved"))):
                    raise ValueError("Misaligned mutation diagnostics")
                theta = diagnostic["theta"]
                if spec["algorithm"] == "fixed-step" and any(t != spec["parameters"]["theta"] for t in theta):
                    raise ValueError("Fixed intensity changed")
                if spec["algorithm"] == "adaptive-step":
                    lo, hi = spec["parameters"]["theta_min"], spec["parameters"]["theta_max"]
                    if any(not lo <= t <= hi for t in theta):
                        raise ValueError("Adaptive intensity outside its bounds")
                    adaptation.append({"instance": spec["instance"], "seed": spec["seed"],
                                       "fraction_theta_min": sum(t == lo for t in theta[1:]) / (count - 1),
                                       "fraction_zero_inversions": sum(r == 0 for r in diagnostic["inversion_count"][1:]) / (count - 1),
                                       "final_theta_used": theta[-1]})
    if runs != 2000 or len(groups) != 100:
        raise ValueError("Expected 2000 observations in 100 groups")
    result = {"validated_utc": datetime.now(timezone.utc).isoformat(),
              "source_commit": revision, "protocol_committed_before_new_runs": True,
              "new_runs": protocol["new_runs"], "reused_runs": runs - protocol["new_runs"],
              "total_runs": runs, "total_evaluations": evaluations, "qd_archive_entries": archives,
              "cpp_and_python_costs_verified": True, "route_costs_and_capacities_verified": True,
              "qd_diagnostics_verified": True, "mutation_diagnostics_verified": True,
              "adaptive_runs": adaptation}
    (batch / "VALIDATION.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "adaptive_runs"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--black-reference", type=Path, required=True)
    parser.add_argument("--gray-reference", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("methods-final-protocol.json"))
    args = parser.parse_args()
    verify(args.batch, {"test-black-box-v1": args.black_reference,
                        "test-gray-box-v1": args.gray_reference}, args.protocol)
