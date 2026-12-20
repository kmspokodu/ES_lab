"""Analyze the frozen final comparisons, reusing two verified reference batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import scipy
from scipy.stats import permutation_test

from analyze_black_box_final import holm_adjust, mean_difference
from CVRP.experiments.protocol import digest
from CVRP.experiments.runner import iter_records, load_manifest


def records_digest(batch):
    return digest({p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in sorted((batch / "runs").glob("*.json.gz"))})


def compare_samples(reference, candidate, *, seed, n_resamples):
    reference, candidate = np.asarray(reference, dtype=float), np.asarray(candidate, dtype=float)
    if any(v.ndim != 1 or len(v) < 2 or not np.isfinite(v).all()
           for v in (reference, candidate)) or reference.mean() <= 0:
        raise ValueError("Two finite samples and a positive reference mean are required")
    result = permutation_test(
        (reference, candidate), mean_difference, permutation_type="independent",
        vectorized=True, n_resamples=n_resamples, batch=4096,
        alternative="two-sided", rng=np.random.default_rng(seed))
    pairs = candidate[:, None] - reference[None, :]
    return {"reference_mean": float(reference.mean()), "candidate_mean": float(candidate.mean()),
            "reference_median": float(np.median(reference)), "candidate_median": float(np.median(candidate)),
            "reference_sd": float(reference.std(ddof=1)), "candidate_sd": float(candidate.std(ddof=1)),
            "difference_mean": float(result.statistic),
            "improvement_pct": float(result.statistic / reference.mean() * 100),
            "superiority_A": float(np.mean(pairs < 0) + .5 * np.mean(pairs == 0)),
            "p_raw": float(result.pvalue)}


def check_batch(batch, selection, repeats):
    manifest = load_manifest(batch)
    plan = manifest["identity"]["plan"]
    if (plan["profile"] != "test" or plan["split"] != "test"
            or plan["selection"] != selection
            or manifest["identity"]["provenance"]["git_dirty"] is not False):
        raise ValueError("Expected the frozen test selection and clean optimizer source")
    expected = {(s["instance"], s["algorithm"], s["seed"]): s for s in plan["runs"]}
    actual, groups = set(), {}
    for record in iter_records(batch, manifest):
        spec = record["spec"]
        key = (spec["instance"], spec["algorithm"], spec["seed"])
        if (key in actual or key not in expected or spec["budget"] != 100 * spec["n"]
                or record["evaluations"] != spec["budget"] or spec["backend"] != "cpp"):
            raise ValueError("Duplicate observation, unexpected spec, backend or incomplete budget")
        actual.add(key)
        groups.setdefault(key[:2], {})[key[2]] = record["quality"]
    if actual != set(expected) or any(len(group) != repeats for group in groups.values()):
        raise ValueError("All planned groups must have exactly the frozen repeat count")
    return manifest, groups


def load_inputs(batch, references, protocol_path):
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    manifest = load_manifest(batch)
    revision = manifest["identity"]["provenance"]["git_revision"]
    committed = subprocess.check_output(
        ["git", "show", f"{revision}:lab/experiments/methods-final-protocol.json"],
        cwd=Path(__file__).resolve().parent)
    if committed != protocol_bytes:
        raise ValueError("Protocol differs from the pre-run commit")
    for name, expected in protocol["analysis_files_sha256"].items():
        if hashlib.sha256((protocol_path.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Analysis or helper changed: {name}")
    plan = manifest["identity"]["plan"]
    if (digest(plan["config"]) != protocol["config_digest"]
            or digest(plan["selection"]) != protocol["selection_digest"]
            or len(plan["runs"]) != protocol["new_runs"]):
        raise ValueError("Plan differs from the protocol")
    source = manifest["identity"]["provenance"]
    for name, expected in protocol["optimizer_files_sha256"].items():
        if source["files_sha256"].get(name) != expected:
            raise ValueError(f"Optimizer source changed: {name}")
    _, groups = check_batch(batch, plan["selection"], protocol["repeats"])
    if set(references) != set(protocol["reference_batches"]):
        raise ValueError("Exactly the two prespecified reference batches are required")
    for name, path in references.items():
        reference_manifest, reference_groups = check_batch(path, plan["selection"], protocol["repeats"])
        expected = protocol["reference_batches"][name]
        if (reference_manifest["fingerprint"] != expected["fingerprint"]
                or records_digest(path) != expected["records_sha256"]):
            raise ValueError("Saved reference results changed")
        ref_source = reference_manifest["identity"]["provenance"]
        for filename in protocol["shared_reference_files"]:
            if source["files_sha256"][filename] != ref_source["files_sha256"][filename]:
                raise ValueError(f"Reference implementation differs: {filename}")
        present = {algorithm for _, algorithm in reference_groups}
        for algorithm, filename in (("mixed-best", "black_box.py"), ("guided", "gray_box.py")):
            if algorithm in present and source["files_sha256"][filename] != ref_source["files_sha256"][filename]:
                raise ValueError(f"Reused candidate implementation differs: {filename}")
        if groups.keys() & reference_groups.keys():
            raise ValueError("An algorithm group occurs in multiple batches")
        groups.update(reference_groups)
    return protocol, manifest, groups


def summarize_groups(groups):
    rows = []
    for (instance, algorithm), observations in sorted(groups.items()):
        values = np.asarray(list(observations.values()), dtype=float)
        rows.append({"instance": instance, "algorithm": algorithm, "repeats": len(values),
                     "mean_Q_B": float(values.mean()), "median_Q_B": float(np.median(values)),
                     "sd_Q_B": float(values.std(ddof=1)), "min_Q_B": float(values.min()),
                     "max_Q_B": float(values.max())})
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_summary(output, groups, names):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    candidates = ["non-elitist", "annealing", "fixed-step", "adaptive-step", "eda", "qd", "mixed-best", "guided"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    x = np.arange(len(names))
    width = .1
    for ax, reference in zip(axes, ("baseline", "greedy-ea")):
        means = np.array([np.mean(list(groups[(n, reference)].values())) for n in names])
        for i, candidate in enumerate(candidates):
            values = np.array([np.mean(list(groups[(n, candidate)].values())) for n in names])
            ax.bar(x + (i - 3.5) * width, (means - values) / means * 100,
                   width=width, label=candidate)
        ax.axhline(0, color="black", linewidth=.8)
        ax.set_ylabel(f"Mean Q_B improvement vs {reference} (%)")
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    axes[0].set_title("Final comparison: 10 instances; 20 runs per algorithm; budget 100*n")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    axes[-1].set_xticks(x, names, rotation=20, ha="right")
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def analyze(batch, references, protocol_path):
    protocol, manifest, groups = load_inputs(batch, references, protocol_path)
    rows = []
    for pair in protocol["comparisons"]:
        reference, candidate = pair["reference"], pair["candidate"]
        for name in protocol["instances"]:
            vectors = [[v for _, v in sorted(groups[(name, a)].items())]
                       for a in (reference, candidate)]
            seed = protocol["permutation_seed_base"] + len(rows)
            row = {"instance": name, "reference": reference, "candidate": candidate,
                   "repeats": protocol["repeats"], "permutation_seed": seed}
            row.update(compare_samples(*vectors, seed=seed, n_resamples=protocol["n_resamples"]))
            rows.append(row)
    if len(rows) != protocol["hypotheses"]:
        raise ValueError("Wrong comparison family size")
    for row, p in zip(rows, holm_adjust([r["p_raw"] for r in rows])):
        row["p_holm"] = float(p)
        row["conclusion"] = ("lower" if row["difference_mean"] > 0 else "higher") if p <= protocol["alpha"] else "inconclusive"
    observations = {name: {a: {"seeds": sorted(g), "quality": [g[s] for s in sorted(g)]}
                           for (n, a), g in groups.items() if n == name}
                    for name in protocol["instances"]}
    result = {"source_commit": manifest["identity"]["provenance"]["git_revision"],
              "batch_fingerprint": manifest["fingerprint"],
              "protocol_sha256": hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
              "numpy": np.__version__, "scipy": scipy.__version__,
              "test": "independent permutation; mean reference minus mean candidate; two-sided",
              "correction": "Holm over all 150 additional comparisons; alpha=0.05",
              "alpha": protocol["alpha"], "n_resamples": protocol["n_resamples"],
              "reference_batches": protocol["reference_batches"], "rows": rows, "observations": observations}
    output = batch / "reports"
    output.mkdir(exist_ok=True)
    (output / "STATISTICS.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_csv(output / "statistics.csv", rows)
    write_csv(output / "all-algorithms-summary.csv", summarize_groups(groups))
    lines = ["# Итоговые сравнения остальных методов", "",
             "1200 новых запусков и 800 сохранённых: 10 задач, 10 алгоритмов, по 20 повторов, B=100n.", "",
             f"Протокол до новых запусков: `{result['source_commit']}`.", "",
             "H0 для каждой пары и задачи: распределения Q_B совпадают, метки обменны. "
             "Использован независимый двусторонний перестановочный тест разности средних: "
             "99 999 случайных перестановок, batch=4096, фиксированные seeds, поправка +1. "
             "Нормальность не требуется. Holm применяется совместно ко всем 150 дополнительным проверкам при alpha=0.05.", "",
             "Положительное улучшение означает меньшую среднюю стоимость кандидата. A — доля попарных "
             "сравнений, где кандидат лучше, с половинным весом равенств; это описательный эффект, "
             "400 попарных сравнений не считаются независимыми запусками. Нулевая гипотеза не сводится "
             "к равенству средних при произвольных разных распределениях. Отсутствие значимости не доказывает равенство.", "",
             "Параметры взяты из тренировочных серий без изменений. Выборка была выбрана заранее, "
             "но результаты прежних black-box и gray-box серий уже были известны до этого протокола. "
             "Это расширение сравнения на том же тестовом наборе, а не новая независимая выборка задач. "
             "Двадцать основных односторонних проверок превосходства остаются в прежних отчётах; "
             "их поправки не объединены с новой семьёй. Общий FWER для всей лабораторной не заявляется.", "",
             "В таблице указано число задач с подтверждённо меньшей/большей средней стоимостью "
             "после Holm и число задач без подтверждённого различия. Диапазон эффектов описательный.", "",
             "| Кандидат | Сравнение с | Ниже | Выше | Не подтверждено | Улучшение среднего, % |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for pair in protocol["comparisons"]:
        selected = [r for r in rows if (r["reference"], r["candidate"]) == (pair["reference"], pair["candidate"])]
        counts = {c: sum(r["conclusion"] == c for r in selected) for c in ("lower", "higher", "inconclusive")}
        effects = [r["improvement_pct"] for r in selected]
        lines.append(f"| {pair['candidate']} | {pair['reference']} | {counts['lower']} | {counts['higher']} | {counts['inconclusive']} | {min(effects):+.2f}…{max(effects):+.2f} |")
    lines += ["", "Все 150 p-value, эффекты, средние, медианы и SD: [statistics.csv](statistics.csv). "
              "Исходные значения и seeds: [STATISTICS.json](STATISTICS.json). "
              "[Сводка всех алгоритмов](all-algorithms-summary.csv), [график](comparison.png).", "",
              "Выводы относятся к выбранным задачам, параметрам и бюджету. "
              "Превосходство на всей библиотеке или в каждом будущем запуске не утверждается.", ""]
    (output / "STATISTICS.md").write_text("\n".join(lines), encoding="utf-8")
    plot_summary(output, groups, protocol["instances"])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--black-reference", type=Path, required=True)
    parser.add_argument("--gray-reference", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("methods-final-protocol.json"))
    args = parser.parse_args()
    result = analyze(args.batch, {"test-black-box-v1": args.black_reference,
                                  "test-gray-box-v1": args.gray_reference}, args.protocol)
    print(f"Analyzed {len(result['rows'])} additional comparisons")
