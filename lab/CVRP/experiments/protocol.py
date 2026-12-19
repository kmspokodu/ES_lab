"""Frozen instance selection and explicit experiment plans."""

from __future__ import annotations

import hashlib
import inspect
import json
import random
import re
from importlib import resources
from pathlib import Path

from ..baseline import GreedyInitializedEA, OnePlusOneEA
from ..black_box import MixedMutationEA
from ..adaptive_step import AdaptiveStepEA
from ..eda import EdgeHistogramEDA
from ..fixed_step import FixedStepEA
from ..gray_box import GuidedMutationEA
from ..non_elitist import NonElitistEA
from ..quality_diversity import RouteCountQD
from ..simulated_annealing import SimulatedAnnealing

SCHEMA_VERSION = 1
SOLVERS = {
    "baseline": OnePlusOneEA,
    "greedy-ea": GreedyInitializedEA,
    "non-elitist": NonElitistEA,
    "annealing": SimulatedAnnealing,
    "fixed-step": FixedStepEA,
    "adaptive-step": AdaptiveStepEA,
    "eda": EdgeHistogramEDA,
    "qd": RouteCountQD,
    "black-box": MixedMutationEA,
    "gray-box": GuidedMutationEA,
}
BANDS = ((100, 299), (300, 499), (500, 699), (700, 899), (900, 1000))
DEBUG_INSTANCES = ["X-n101-k25"]


def canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def digest(value) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def positive_int(value, label: str) -> int:
    if type(value) is not int or value <= 0:
        raise ValueError(f"{label} must be a positive integer")
    return value


def customer_count(name: str) -> int:
    match = re.fullmatch(r"X-n(\d+)-k\d+", name)
    if match is None:
        raise ValueError(f"Unsupported bundled instance name: {name}")
    return int(match[1]) - 1


def make_selection(seed: int) -> dict:
    """Draw from sorted names, using one seeded generator for all five bands."""
    if type(seed) is not int or seed < 0:
        raise ValueError("selection seed must be a nonnegative integer")
    dataset = resources.files("CVRP").joinpath("dataset")
    names = sorted(p.name[:-4] for p in dataset.iterdir() if p.name.endswith(".xml"))
    pool = {name: hashlib.sha256(dataset.joinpath(name + ".xml").read_bytes()).hexdigest()
            for name in names}
    rng = random.Random(seed)
    bands, train, test = [], [], []
    for lower, upper in BANDS:
        candidates = [name for name in names if lower <= customer_count(name) <= upper
                      and name not in DEBUG_INSTANCES]
        if len(candidates) < 3:
            raise ValueError(f"Not enough instances in band {lower}..{upper}")
        drawn = rng.sample(candidates, 3)
        train.extend(drawn[:1])
        test.extend(drawn[1:])
        bands.append({"min_n": lower, "max_n": upper, "candidates": candidates,
                      "train": drawn[:1], "test": drawn[1:]})
    return {"schema_version": SCHEMA_VERSION, "seed": seed,
            "method": "sorted names; random.Random(seed); sample 3 per band; first train, next two test",
            "dataset_sha256": digest(pool), "debug": DEBUG_INSTANCES,
            "bands": bands, "train": train, "test": test}


def load_plan(config_path: Path, profile: str, backend: str | None = None) -> dict:
    config = read_json(config_path)
    if config.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported configuration schema")
    selection = read_json(config_path.parent / config["selection"])
    # Detect accidental edits, overlapping splits and changed input data before running.
    if selection != make_selection(selection["seed"]):
        raise ValueError("Selection or dataset changed; restore the frozen selection")
    if profile not in config["profiles"]:
        raise ValueError(f"Unknown profile: {profile}")
    options = config["profiles"][profile]
    split = options["split"]
    if split not in ("train", "test", "debug"):
        raise ValueError("split must be train, test or debug")
    factor = positive_int(options["budget_per_customer"], "budget_per_customer")
    repeats = positive_int(options["repeats"], "repeats")
    if (split == "test") != (profile == "test"):
        raise ValueError("Test instances are reserved for the test profile")
    if profile == "test" and factor != 100:
        raise ValueError("The test profile requires budget 100*n")
    instances = selection[split][:]
    if "instance_limit" in options:
        if split == "test":
            raise ValueError("The test profile must use the whole frozen test set")
        instances = instances[:positive_int(options["instance_limit"], "instance_limit")]
    chosen_backend = backend or config["backend"]
    if chosen_backend not in ("cpp", "python"):
        raise ValueError("backend must be cpp or python")
    algorithms = config["algorithms"]
    if not algorithms:
        raise ValueError("At least one algorithm is required")
    ids, runs = set(), []
    for algorithm in algorithms:
        name, solver = algorithm["id"], algorithm["solver"]
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", name) or name in ids:
            raise ValueError("Algorithm IDs must be unique filename-safe strings")
        ids.add(name)
        if solver not in SOLVERS:
            raise ValueError(f"Unknown solver {solver}; add it to protocol.SOLVERS")
        parameters = algorithm["parameters"]
        if not isinstance(parameters, dict) or set(parameters) & {"instance", "seed", "budget", "backend"}:
            raise ValueError("parameters must be an object without reserved constructor arguments")
        inspect.signature(SOLVERS[solver]).bind(
            object(), budget=1, seed=0, backend=chosen_backend, **parameters)
        seeds = algorithm["seeds"]
        if (not isinstance(seeds, list) or len(seeds) < repeats
                or any(type(seed) is not int or seed < 0 for seed in seeds)
                or len(set(seeds)) != len(seeds)):
            raise ValueError("Supply enough distinct nonnegative integer seeds per algorithm")
        for name_instance in instances:
            n = customer_count(name_instance)
            for seed in seeds[:repeats]:
                runs.append({"algorithm": name, "solver": solver, "parameters": parameters,
                             "instance": name_instance, "n": n, "seed": seed,
                             "budget": factor * n, "backend": chosen_backend})
    return {"schema_version": SCHEMA_VERSION, "profile": profile, "split": split,
            "config": config, "selection": selection, "runs": runs}
