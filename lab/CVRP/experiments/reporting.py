"""Descriptive tables and convergence plots, with no optimizer calls."""

from __future__ import annotations

import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

from .runner import iter_records, load_manifest


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(output: Path) -> dict:
    manifest = load_manifest(output)
    plan = manifest["identity"]["plan"]
    # Reporting works from the snapshot even if current source/config has changed.
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    destination = output / "reports"
    destination.mkdir(exist_ok=True)
    groups, expected, rows = defaultdict(list), defaultdict(int), []
    moments, completed = {}, 0
    for spec in plan["runs"]:
        expected[(spec["instance"], spec["algorithm"])] += 1
    for record in iter_records(output, manifest):
        spec = record["spec"]
        key = (spec["instance"], spec["algorithm"])
        groups[key].append({"quality": record["quality"], "elapsed_seconds": record["elapsed_seconds"]})
        # Welford's online mean/variance avoids retaining every run's history.
        curve = np.minimum.accumulate(np.asarray(record["history"], dtype=float))
        curve = np.pad(curve, (0, spec["budget"] - len(curve)), mode="edge")
        if key not in moments:
            moments[key] = (1, curve, np.zeros_like(curve))
        else:
            count, mean, m2 = moments[key]
            delta = curve - mean
            mean += delta / (count + 1)
            m2 += delta * (curve - mean)
            moments[key] = (count + 1, mean, m2)
        completed += 1
        rows.append({**{key: spec[key] for key in ("algorithm", "solver", "instance", "n", "seed", "budget", "backend")},
                     "profile": plan["profile"], "Q_B": record["quality"],
                     "parameters": json.dumps(spec["parameters"], sort_keys=True),
                     "evaluations": record["evaluations"], "elapsed_seconds": record["elapsed_seconds"],
                     "git_revision": manifest["identity"]["provenance"]["git_revision"]})
    if not rows:
        raise ValueError("No completed runs to summarize")
    write_csv(destination / "runs.csv", list(rows[0]), rows)
    summary_rows = []
    # Include groups with no completed runs so partial reports cannot hide them.
    for (instance, algorithm), planned in sorted(expected.items()):
        runs = groups[(instance, algorithm)]
        scores = [run["quality"] for run in runs]
        summary_rows.append({"instance": instance, "algorithm": algorithm,
                             "completed": len(runs), "planned": planned,
                             "mean_Q_B": statistics.mean(scores) if scores else "",
                             "median_Q_B": statistics.median(scores) if scores else "",
                             "sd_Q_B": statistics.stdev(scores) if len(scores) > 1 else "",
                             "min_Q_B": min(scores) if scores else "",
                             "max_Q_B": max(scores) if scores else "",
                             "mean_seconds": statistics.mean(run["elapsed_seconds"] for run in runs) if runs else ""})
    write_csv(destination / "summary.csv", list(summary_rows[0]), summary_rows)
    names = list(dict.fromkeys(spec["instance"] for spec in plan["runs"]))
    for instance in names:
        fig, ax = plt.subplots(figsize=(9, 4.5))
        plotted = False
        for algorithm in sorted({spec["algorithm"] for spec in plan["runs"]}):
            runs = groups[(instance, algorithm)]
            if not runs:
                continue
            count, mean, m2 = moments[(instance, algorithm)]
            budget = len(mean)
            x = np.arange(1, budget + 1)
            line, = ax.step(x, mean, where="post", label=f"{algorithm} ({len(runs)}/{expected[(instance, algorithm)]})")
            if len(runs) > 1:
                sd = np.sqrt(np.maximum(m2, 0) / (count - 1))
                ax.fill_between(x, mean - sd, mean + sd, step="post", alpha=0.15, color=line.get_color())
            plotted = True
        if plotted:
            ax.set(title=f'{instance} | {plan["profile"]} | completed {completed}/{len(plan["runs"])}',
                   xlabel="Fitness evaluations", ylabel="Best-so-far cost")
            ax.grid(alpha=0.25)
            ax.legend()
            fig.tight_layout()
            fig.savefig(destination / f"{instance}.png", dpi=140)
        else:
            (destination / f"{instance}.png").unlink(missing_ok=True)
        plt.close(fig)
    complete = completed == len(plan["runs"])
    (destination / "README.md").write_text(
        f'# Experiment summary\n\nProfile: `{plan["profile"]}`. '
        f'Completed: **{completed}/{len(plan["runs"])}**. '
        f'Status: **{"complete" if complete else "PARTIAL"}**.\n\n'
        'Tables are descriptive; they do not establish statistical significance. '
        'Shaded bands show one sample standard deviation, not confidence intervals. '
        'An empty SD means fewer than two completed runs.\n\n'
        'Only the test profile uses the held-out test instances. '
        'Smoke results use a reduced budget and cannot support final comparisons.\n', encoding="utf-8")
    return {"completed": completed, "planned": len(plan["runs"]),
            "complete": complete, "reports": str(destination)}
