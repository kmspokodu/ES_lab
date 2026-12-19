"""Analyze the preregistered independent gray-box comparison on held-out data."""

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

from CVRP.experiments.protocol import digest
from CVRP.experiments.runner import iter_records, load_manifest


def holm_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not len(values) or not np.all(np.isfinite(values)):
        raise ValueError("p-values must be a nonempty finite vector")
    if np.any((values < 0) | (values > 1)):
        raise ValueError("p-values must lie in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.minimum(1, np.maximum.accumulate(values[order] * np.arange(len(values), 0, -1)))
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def mean_difference(baseline, candidate, axis=0):
    return np.mean(baseline, axis=axis) - np.mean(candidate, axis=axis)


def compare_samples(baseline, candidate, *, seed, n_resamples):
    baseline, candidate = np.asarray(baseline, dtype=float), np.asarray(candidate, dtype=float)
    if any(values.ndim != 1 or len(values) < 2 or not np.all(np.isfinite(values))
           for values in (baseline, candidate)):
        raise ValueError("Each sample must contain at least two finite observations")
    if baseline.mean() <= 0:
        raise ValueError("Relative improvement requires a positive baseline mean")
    result = permutation_test(
        (baseline, candidate), mean_difference, permutation_type="independent",
        vectorized=True, n_resamples=n_resamples, batch=4096,
        alternative="greater", rng=np.random.default_rng(seed),
    )
    comparisons = candidate[:, None] - baseline[None, :]
    return {
        "baseline_mean": float(baseline.mean()), "candidate_mean": float(candidate.mean()),
        "baseline_median": float(np.median(baseline)), "candidate_median": float(np.median(candidate)),
        "baseline_sd": float(baseline.std(ddof=1)), "candidate_sd": float(candidate.std(ddof=1)),
        "difference_mean": float(result.statistic),
        "improvement_pct": float(result.statistic / baseline.mean() * 100),
        "superiority_A": float(np.mean(comparisons < 0) + 0.5 * np.mean(comparisons == 0)),
        "p_raw": float(result.pvalue),
    }


def plot_effects(output, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(x, [row["improvement_pct"] for row in rows])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, [row["instance"] for row in rows], rotation=15)
    ax.set_ylabel("Improvement in mean Q_B vs GreedyInitializedEA (%)")
    ax.set_title("test: 10 instances; 20 runs per algorithm; budget 100*n")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output / "comparison.png", dpi=150)
    plt.close(fig)


def analyze(batch: Path, protocol_path: Path):
    protocol_bytes = protocol_path.read_bytes()
    protocol = json.loads(protocol_bytes)
    manifest = load_manifest(batch)
    plan = manifest["identity"]["plan"]
    revision = manifest["identity"]["provenance"]["git_revision"]
    # Verify that this exact plan and analysis were committed before the batch.
    committed = subprocess.check_output(
        ["git", "show", f"{revision}:lab/experiments/gray-box-final-protocol.json"],
        cwd=Path(__file__).resolve().parent,
    )
    if protocol_bytes != committed:
        raise ValueError("Analysis protocol differs from the pre-run source commit")
    if plan["profile"] != "test" or plan["split"] != "test":
        raise ValueError("This analysis requires the held-out test profile")
    if digest(plan["config"]) != protocol["config_digest"] or digest(plan["selection"]) != protocol["selection_digest"]:
        raise ValueError("Configuration or selection differs from the preregistered protocol")
    if plan["selection"]["test"] != protocol["instances"] or len(plan["runs"]) != protocol["total_runs"]:
        raise ValueError("Test instances or run count differs from the protocol")
    source = manifest["identity"]["provenance"]
    if source["git_dirty"] is not False:
        raise ValueError("Final comparison requires committed optimizer source")
    for name, expected in protocol["optimizer_files_sha256"].items():
        if source["files_sha256"][name] != expected:
            raise ValueError(f"Optimizer source changed: {name}")
    for name, expected in protocol["analysis_files_sha256"].items():
        if hashlib.sha256((protocol_path.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Preregistered analysis or runner changed: {name}")
    if hashlib.sha256((protocol_path.parent / "GRAY_BOX_FINAL_PROTOCOL.md").read_bytes()).hexdigest() != protocol["protocol_markdown_sha256"]:
        raise ValueError("Written analysis protocol changed")
    names = protocol["instances"]
    baseline, candidate = protocol["baseline_id"], protocol["candidate_id"]
    samples = {(name, algorithm): {} for name in names for algorithm in (baseline, candidate)}
    expected_specs = {(spec["instance"], spec["algorithm"], spec["seed"]) for spec in plan["runs"]}
    actual_specs = set()
    for record in iter_records(batch, manifest):
        spec = record["spec"]
        key = (spec["instance"], spec["algorithm"], spec["seed"])
        if key in actual_specs or key not in expected_specs:
            raise ValueError("Duplicate or unexpected test observation")
        if record["evaluations"] != spec["budget"] or spec["budget"] != 100 * spec["n"]:
            raise ValueError("All final runs must use the full 100*n budget")
        actual_specs.add(key)
        samples[key[:2]][key[2]] = record["quality"]
    if actual_specs != expected_specs:
        raise ValueError("All preregistered test runs must finish before analysis")
    rows = []
    observations = {}
    for index, name in enumerate(names):
        groups = [samples[(name, algorithm)] for algorithm in (baseline, candidate)]
        if any(len(group) != protocol["repeats"] for group in groups):
            raise ValueError("Each algorithm needs exactly the preregistered number of repeats")
        vectors = [[group[seed] for seed in sorted(group)] for group in groups]
        observations[name] = {algorithm: {"seeds": sorted(group), "quality": vector}
                              for algorithm, group, vector in zip((baseline, candidate), groups, vectors)}
        seed = protocol["permutation_seed_base"] + index
        row = {"instance": name, "repeats": protocol["repeats"], "permutation_seed": seed}
        row.update(compare_samples(*vectors, seed=seed, n_resamples=protocol["n_resamples"]))
        rows.append(row)
    corrected = holm_adjust([row["p_raw"] for row in rows])
    for row, adjusted in zip(rows, corrected):
        row["p_holm"] = float(adjusted)
        row["confirmed_win"] = bool(adjusted <= protocol["alpha"] and row["difference_mean"] > 0)
    wins = sum(row["confirmed_win"] for row in rows)
    result = {
        "source_commit": revision, "batch_fingerprint": manifest["fingerprint"],
        "protocol_sha256": hashlib.sha256(protocol_bytes).hexdigest(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "alpha": protocol["alpha"], "n_resamples": protocol["n_resamples"],
        "test": "independent permutation; mean greedy-ea minus mean guided; greater",
        "correction": "Holm over all 10 prespecified instances",
        "confirmed_wins": wins, "instances": len(rows),
        "multiple_instance_criterion_met": wins >= protocol["required_confirmed_wins"],
        "rows": rows, "observations": observations,
    }
    output = batch / "reports"
    output.mkdir(exist_ok=True)
    (output / "STATISTICS.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    with (output / "statistics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Итоговая проверка gray-box на отложенных экземплярах", "",
        f"Завершены все {protocol['total_runs']} запусков: 10 экземпляров, "
        f"по {protocol['repeats']} запусков greedy-ea и guided, бюджет 100n.", "",
        f"Коммит до расчёта: `{revision}`. Протокол зафиксирован до просмотра тестовых результатов.", "",
        "## Метод", "",
        "Для каждого экземпляра H0: распределения Q_B совпадают и метки алгоритмов обменны. "
        "Направление альтернативы: меньшая стоимость guided. Статистика — среднее greedy-ea "
        "минус среднее guided. Использован независимый односторонний перестановочный тест "
        "с 99 999 случайных перестановок, p-value с поправкой +1; нормальность не требуется.", "",
        "Общий уровень значимости 0.05, поправка Holm на все 10 сравнений. Решение о выигрыше "
        "требует положительной разности средних и p_Holm <= 0.05. Для критерия нескольких "
        "экземпляров заранее установлено не менее двух подтверждённых выигрышей.", "",
        "[План до запуска](../GRAY_BOX_FINAL_PROTOCOL.md), "
        "[SciPy permutation_test](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html), "
        "[Holm / R stats](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/p.adjust.html).", "",
        "## Результаты", "",
        "A — доля попарных сравнений, где guided лучше greedy-ea, с половинным весом равенств.", "",
        "| Экземпляр | Среднее greedy-ea | Среднее guided | Улучшение, % | A | p | p Holm | Выигрыш |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['instance']} | {row['baseline_mean']:.2f} | {row['candidate_mean']:.2f} | "
            f"{row['improvement_pct']:+.2f} | {row['superiority_A']:.3f} | "
            f"{row['p_raw']:.5g} | {row['p_holm']:.5g} | {'да' if row['confirmed_win'] else 'нет'} |"
        )
    lines += ["", "## Вывод", "",
              f"Подтверждённый выигрыш получен на **{wins}/10** экземплярах после поправки Holm.", "",
              ("Заранее заданный критерий превосходства на нескольких экземплярах выполнен."
               if result["multiple_instance_criterion_met"] else
               "Заранее заданный критерий превосходства на нескольких экземплярах не выполнен."), "",
              "Вывод относится к выбранным экземплярам, этим параметрам и бюджету 100n. "
              "Он не означает выигрыша в каждом запуске или на всей библиотеке. "
              "Равенство средних при произвольных разных распределениях не является H0 этого теста; "
              "полное стохастическое доминирование не утверждается.", "",
              "Минимальный Monte Carlo p-value при этом числе перестановок — 0.00001; "
              "значения не равны нулю. Все десять p-value скорректированы вместе. "
              "Статистики разных экземпляров не объединялись в одну выборку.", "",
              "Медианы, SD, абсолютные разности средних и эффекты сохранены в statistics.csv. "
              "Все исходные наблюдения, seeds и точные численные результаты — в STATISTICS.json. "
              "Параметры, seeds и полный план — в manifest.json; истории — в runs/.", ""]
    (output / "STATISTICS.md").write_text("\n".join(lines), encoding="utf-8")
    plot_effects(output, rows)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    parser.add_argument("--protocol", type=Path,
                        default=Path(__file__).with_name("gray-box-final-protocol.json"))
    args = parser.parse_args()
    summary = analyze(args.batch, args.protocol)
    print(json.dumps({key: value for key, value in summary.items() if key not in ("rows", "observations")}, indent=2))
