"""Plot the theta used for each evaluation and the best-so-far cost of one run."""

import argparse
import math
from pathlib import Path

from CVRP.experiments.runner import load_manifest, read_record, record_name, validate_record


def plot_run(batch: Path, instance: str, seed: int, algorithm: str = "adaptive-step") -> Path:
    manifest = load_manifest(batch)
    matches = [spec for spec in manifest["identity"]["plan"]["runs"]
               if (spec["algorithm"], spec["instance"], spec["seed"]) == (algorithm, instance, seed)]
    if len(matches) != 1:
        raise ValueError("Exactly one matching run must exist in the saved plan")
    spec = matches[0]
    record = read_record(batch / "runs" / record_name(spec))
    validate_record(record, spec, manifest["fingerprint"])
    diagnostics = record.get("diagnostics", {})
    if not isinstance(diagnostics, dict):
        raise ValueError("Expected a diagnostics object with evaluation and theta lists")
    x, theta = diagnostics.get("evaluation"), diagnostics.get("theta")
    if (not isinstance(x, list) or not isinstance(theta, list)
            or any(type(i) is not int for i in x)
            or x != list(range(1, record["evaluations"] + 1))
            or len(theta) != len(x)
            or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in theta)):
        raise ValueError("Expected aligned diagnostics.evaluation and positive diagnostics.theta for every evaluation")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].step(x, theta, where="post")
    axes[0].set_ylabel(r"Mutation intensity $\theta$")
    axes[0].set_title(f'{instance} | {algorithm} | seed={seed} | {record["evaluations"]}/{spec["budget"]}')
    axes[1].step(x, np.minimum.accumulate(record["history"]), where="post")
    axes[1].set(xlabel="Fitness evaluations", ylabel="Best-so-far cost")
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    destination = batch / "reports" / f"mutation-step--{algorithm}--{instance}--{seed}.png"
    destination.parent.mkdir(exist_ok=True)
    fig.savefig(destination, dpi=150)
    plt.close(fig)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--instance", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--algorithm", default="adaptive-step")
    args = parser.parse_args()
    try:
        print(plot_run(args.batch, args.instance, args.seed, args.algorithm))
    except (ValueError, KeyError, TypeError, OSError) as error:
        parser.exit(2, f"error: {error}\n")
