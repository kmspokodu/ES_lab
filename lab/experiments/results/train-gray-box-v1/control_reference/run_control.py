"""One full-budget training control; preserve source and validate the saved result."""

import hashlib
import importlib.util
import json
from pathlib import Path
from shutil import copy2
from tempfile import mkdtemp

import CVRP
from CVRP import load_instance
from CVRP.experiments.protocol import load_plan
from CVRP.experiments.reporting import summarize
from CVRP.experiments.runner import (
    atomic_json, load_manifest, load_records, provenance, run_batch,
)


def main():
    output = Path(mkdtemp(prefix="gray-box-control-", dir="results")).resolve()
    print(f"Control directory: {output}", flush=True)
    plan = load_plan(Path("experiments/config-gray-box.json"), "train")
    plan["runs"] = [
        spec for spec in plan["runs"]
        if spec["algorithm"] == "guided"
        and spec["instance"] == "X-n979-k58" and spec["seed"] == 1500
    ]
    assert len(plan["runs"]) == 1
    plan["profile"] = "control"
    plan["control"] = {
        "source_profile": "train",
        "selection": "guided; X-n979-k58; seed=1500",
        "purpose": "Single full-budget correctness and runtime control, not a statistical comparison",
    }
    before = provenance("cpp")
    package = Path(CVRP.__file__).resolve().parent
    snapshot = output / "source_snapshot" / "CVRP"
    source_bytes = {}
    for relative, expected in before["files_sha256"].items():
        if relative == "native_extension":
            source = Path(importlib.util.find_spec("CVRP._cvrp_cpp").origin)
            destination = snapshot / source.name
        else:
            source = package / relative
            destination = snapshot / relative
        data = source.read_bytes()
        assert hashlib.sha256(data).hexdigest() == expected
        source_bytes[destination] = data

    stats = run_batch(plan, output)
    assert stats == {"executed": 1, "skipped": 0, "total": 1}
    atomic_json(output / "control-plan.json", plan)
    copy2(__file__, output / "run_control.py")
    for destination, data in source_bytes.items():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    manifest = load_manifest(output)
    assert manifest["identity"]["provenance"] == before == provenance("cpp")
    record, = load_records(output, manifest)
    spec = record["spec"]
    instance = load_instance(spec["instance"])
    permutation = record["best_permutation"]
    assert record["evaluations"] == len(record["history"]) == spec["budget"] == 100 * instance.n
    assert sorted(permutation) == list(range(instance.n))
    assert record["best_cost"] == min(record["history"]) == record["quality"]
    recomputed = instance.dynamic_programming_fitness(permutation)
    assert recomputed == record["best_cost"]
    routes = instance.routes(permutation)
    assert [node for route in routes for node in route] == permutation
    assert all(sum(instance.node_q[node] for node in route) <= instance.capacity for route in routes)
    recovered_cost = sum(
        instance.depot_dist[route[0]] + instance.depot_dist[route[-1]]
        + sum(instance.dist[a][b] for a, b in zip(route, route[1:]))
        for route in routes
    )
    assert recovered_cost == recomputed
    validation = {
        "instance": instance.name, "n": instance.n,
        "budget": spec["budget"], "evaluations": record["evaluations"],
        "seed": spec["seed"], "best_cost": record["best_cost"],
        "initial_cost": record["history"][0], "elapsed_seconds": record["elapsed_seconds"],
        "python_recomputed_cost": recomputed, "recovered_routes_cost": recovered_cost,
        "route_count_for_validation_only": len(routes),
        "all_route_capacities_valid": True, "source_unchanged": True,
        "git_dirty": before["git_dirty"], "source_sha256": before["source_sha256"],
    }
    atomic_json(output / "validation.json", validation)
    print(json.dumps(validation, indent=2), flush=True)
    print(json.dumps(summarize(output), indent=2), flush=True)
    (output / "README.md").write_text(
        "# Контрольный запуск GuidedMutationEA\n\n"
        f"Экземпляр: {instance.name}, n={instance.n}; seed={spec['seed']}; "
        f"бюджет: {spec['budget']}; выполнено: {record['evaluations']}.\n\n"
        f"Начальная стоимость: {record['history'][0]:g}; лучшая: {recomputed:g}; "
        f"время оптимизации: {record['elapsed_seconds']:.2f} с.\n\n"
        "Параметры, история и лучшая перестановка сохранены в manifest.json и runs/. "
        "Стоимость независимо пересчитана Python DP и по восстановленным маршрутам; "
        "вместимости проверены после поиска. Поиск использовал разрешённые gray-box данные экземпляра; все оценки выполнялись через objective.\n\n"
        "Исходники на момент контроля не закоммичены (git_dirty=true); "
        "точные файлы и нативное расширение сохранены в source_snapshot/, "
        "их SHA-256 — в manifest.json. Контроль выбран фильтром из тренировочного "
        "плана; test-набор не запускался. Полный контрольный план — control-plan.json.\n\n"
        "График: [reports/X-n979-k58.png](reports/X-n979-k58.png). "
        "Один запуск не устанавливает преимущество над прототипом.\n",
        encoding="utf-8",
    )
    print(f"Validated control saved: {output}", flush=True)


if __name__ == "__main__":
    main()
