"""Compare dense and compact EDA sampling; no optimization or test instances."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import statistics
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from CVRP import EdgeHistogramEDA
from CVRP import eda


def dense_sample(model: list[list[float]], rng: random.Random) -> list[int]:
    """Original sequential sampler used as the performance reference."""
    n = len(model)
    if n < 2:
        return list(range(n))
    last = rng.randrange(n)
    permutation = [last]
    used = [False] * n
    used[last] = True
    for _ in range(n - 1):
        available = [j for j in range(n) if not used[j]]
        weights = [model[last][j] for j in available]
        last = rng.choices(available, weights=weights, k=1)[0]
        permutation.append(last)
        used[last] = True
    return permutation


def timed_samples(sample, model, n: int, count: int, seed: int) -> float:
    rng = random.Random(seed)
    started = perf_counter()
    permutations = [sample(model, rng) for _ in range(count)]
    elapsed = perf_counter() - started
    # Validation is outside the timed interval for both implementations.
    expected = list(range(n))
    if any(sorted(p) != expected for p in permutations):
        raise ValueError("Sampler returned an invalid permutation")
    return elapsed


def benchmark(n: int, count: int, trials: int, seed: int) -> dict:
    solver = EdgeHistogramEDA(SimpleNamespace(n=n), seed=seed, backend="python")
    elite = [(p, float(i)) for i, p in enumerate(
        solver._initial_population(n, solver.elite_size, random.Random(seed)))]
    timings = {name: [] for name in ("fit", "prepare", "dense", "compact")}
    for trial in range(trials):
        started = perf_counter()
        model = solver._fit_model(elite, n)
        timings["fit"].append(perf_counter() - started)
        started = perf_counter()
        prepared = solver._prepare_model(model)
        timings["prepare"].append(perf_counter() - started)
        samplers = [("dense", dense_sample, model),
                    ("compact", solver._sample_permutation, prepared)]
        if trial % 2:
            samplers.reverse()
        for name, sample, source in samplers:
            timings[name].append(timed_samples(sample, source, n, count, seed + trial))
    fit, prepare, dense, compact = (statistics.median(timings[name])
                                    for name in ("fit", "prepare", "dense", "compact"))
    generation_size = solver.population_size
    return {"n": n, "samples_per_trial": count, "trials": trials,
            "elite_size": solver.elite_size, "smoothing": solver.smoothing,
            "fit_seconds": fit, "prepare_seconds": prepare,
            "dense_sample_seconds": dense / count,
            "compact_sample_seconds": compact / count,
            "sampling_speedup": dense / compact,
            "estimated_generation_50_speedup": (fit + generation_size * dense / count)
                / (fit + prepare + generation_size * compact / count),
            "note": "Median timings. Generation estimate includes fit and preparation, excludes fitness."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[255, 978])
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=700)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(*args.sizes, args.samples, args.trials) <= 0:
        parser.error("sizes, samples and trials must be positive")
    report = {"python": platform.python_version(), "platform": platform.platform(),
              "numpy": np.__version__, "seed": args.seed,
              "eda_source_sha256": hashlib.sha256(Path(eda.__file__).read_bytes()).hexdigest(),
              "results": [benchmark(n, args.samples, args.trials, args.seed) for n in args.sizes]}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
