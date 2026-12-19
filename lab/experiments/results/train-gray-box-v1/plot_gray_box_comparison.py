"""Plot the complete training comparison relative to GreedyInitializedEA."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from CVRP.experiments.runner import load_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    manifest = load_manifest(args.batch)
    plan = manifest["identity"]["plan"]
    report = args.batch / "reports"
    with (report / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    groups = {(row["instance"], row["algorithm"]): row for row in rows}
    expected = {}
    for spec in plan["runs"]:
        key = (spec["instance"], spec["algorithm"])
        expected[key] = expected.get(key, 0) + 1
    if len(groups) != len(rows) or set(groups) != set(expected):
        raise ValueError("Summary groups do not match the saved plan")
    if any(int(groups[key]["completed"]) != count or int(groups[key]["planned"]) != count
           for key, count in expected.items()):
        raise ValueError("Complete the planned runs and summarize before comparing")
    names = list(dict.fromkeys(spec["instance"] for spec in plan["runs"]))
    algorithms = ("greedy-mixed", "guided")
    result = []
    for name in names:
        baseline = float(groups[(name, "greedy-ea")]["mean_Q_B"])
        control = float(groups[(name, "greedy-mixed")]["mean_Q_B"])
        if min(baseline, control) <= 0:
            raise ValueError("Relative improvement needs positive reference costs")
        for algorithm in algorithms:
            mean = float(groups[(name, algorithm)]["mean_Q_B"])
            result.append({
                "instance": name, "algorithm": algorithm, "mean_Q_B": mean,
                "greedy_ea_mean_Q_B": baseline, "greedy_mixed_mean_Q_B": control,
                "improvement_vs_greedy_ea_pct": (baseline - mean) / baseline * 100,
                "improvement_vs_greedy_mixed_pct": (control - mean) / control * 100,
            })
    with (report / "gray-box-comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(result[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(result)
    x = np.arange(len(names))
    width = 0.35
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, algorithm in enumerate(algorithms):
        values = [row["improvement_vs_greedy_ea_pct"] for row in result if row["algorithm"] == algorithm]
        ax.bar(x + (index - 0.5) * width, values, width=width, label=algorithm)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, names, rotation=15)
    ax.set_ylabel("Improvement in mean Q_B vs GreedyInitializedEA (%)")
    ax.set_title(f'{plan["profile"]}: positive = lower mean cost; {len(plan["runs"])} completed runs')
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(report / "gray-box-comparison.png", dpi=150)
    plt.close(fig)
    print(report / "gray-box-comparison.png")
    for row in result:
        if row["algorithm"] == "guided":
            print(f'{row["instance"]}: guided {row["improvement_vs_greedy_ea_pct"]:+.3f}% vs greedy-ea; '
                  f'{row["improvement_vs_greedy_mixed_pct"]:+.3f}% vs greedy-mixed')


if __name__ == "__main__":
    main()
