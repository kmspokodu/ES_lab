"""Command-line example: python -m CVRP --instance X-n101-k25."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .baseline import GreedyInitializedEA, OnePlusOneEA
from .black_box import MixedMutationEA
from .adaptive_step import AdaptiveStepEA
from .fixed_step import FixedStepEA
from .cvrp_solver import CVRPSolver
from .eda import EdgeHistogramEDA
from .evaluation import evaluate_optimizer
from .greedy import GreedyNearestNeighbor
from .gray_box import GuidedMutationEA
from .metrics import BestSoFarCost
from .non_elitist import NonElitistEA
from .problem import available_instances, load_instance
from .quality_diversity import RouteCountQD
from .simulated_annealing import SimulatedAnnealing


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Запуск алгоритма для CVRP")
    parser.add_argument(
        "--instance", default="X-n101-k25", help="Имя инстанса или путь к XML"
    )
    parser.add_argument(
        "--solver",
        choices=("baseline", "greedy", "greedy-ea", "student", "non-elitist", "annealing",
                 "fixed-step", "adaptive-step", "eda", "qd", "black-box", "gray-box"),
        default="baseline",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--backend", choices=("cpp", "python"), default="cpp")
    parser.add_argument(
        "--budget", type=int, help="Число вычислений fitness; по умолчанию 100*n"
    )
    parser.add_argument("--plot", type=Path, help="Сохранить график качества в файл")
    parser.add_argument(
        "--list-instances", action="store_true", help="Показать имена всех инстансов"
    )
    args = parser.parse_args(argv)
    try:
        if args.list_instances:
            print("\n".join(available_instances()))
            return 0
        instance = load_instance(args.instance)
        solver_class = {
            "baseline": OnePlusOneEA,
            "greedy": GreedyNearestNeighbor,
            "greedy-ea": GreedyInitializedEA,
            "student": CVRPSolver,
            "non-elitist": NonElitistEA,
            "annealing": SimulatedAnnealing,
            "fixed-step": FixedStepEA,
            "adaptive-step": AdaptiveStepEA,
            "eda": EdgeHistogramEDA,
            "qd": RouteCountQD,
            "black-box": MixedMutationEA,
            "gray-box": GuidedMutationEA,
        }[args.solver]
        optimizer = solver_class(
            instance, budget=args.budget, seed=args.seed, backend=args.backend
        )
        metric = BestSoFarCost()
        report = evaluate_optimizer(optimizer, metric)
        if args.plot is not None:
            import matplotlib.pyplot as plt

            axes = metric.plot(report.result.history)
            axes.set_title(instance.name)
            args.plot.parent.mkdir(parents=True, exist_ok=True)
            axes.figure.savefig(args.plot, bbox_inches="tight")
            plt.close(axes.figure)
        print(json.dumps(report.as_dict(), ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, ImportError, NotImplementedError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
