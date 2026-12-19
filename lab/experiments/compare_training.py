"""Export a descriptive comparison after CVRP.experiments summarize."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from CVRP.experiments.runner import load_manifest


def export_comparison(batch: Path) -> Path:
    manifest = load_manifest(batch)
    plan = manifest["identity"]["plan"]
    report = batch / "reports"
    with (report / "summary.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {}
    for spec in plan["runs"]:
        key = (spec["instance"], spec["algorithm"])
        expected[key] = expected.get(key, 0) + 1
    groups = {(row["instance"], row["algorithm"]): row for row in rows}
    if len(groups) != len(rows) or set(groups) != set(expected):
        raise ValueError("Summary groups do not match the saved plan; rerun summarize")
    if any(int(groups[key]["completed"]) != count or int(groups[key]["planned"]) != count
           for key, count in expected.items()):
        raise ValueError("Comparison requires all planned runs; resume and summarize first")
    instances = list(dict.fromkeys(spec["instance"] for spec in plan["runs"]))
    algorithms = list(dict.fromkeys(spec["algorithm"] for spec in plan["runs"]))
    if "baseline" not in algorithms:
        raise ValueError("A baseline group is required")
    if len(algorithms) < 2:
        raise ValueError("At least one algorithm besides baseline is required")
    references = [name for name in ("baseline", "greedy-ea") if name in algorithms]
    reference_fields = {"baseline": "improvement_vs_baseline_pct",
                        "greedy-ea": "improvement_vs_greedy_ea_pct"}
    means = {key: float(row["mean_Q_B"]) for key, row in groups.items()}

    def improvement(instance, algorithm, reference):
        cost = means[(instance, reference)]
        if cost <= 0:
            raise ValueError("Relative improvement requires a positive reference cost")
        return (cost - means[(instance, algorithm)]) / cost * 100

    table = ["| Экземпляр | " + " | ".join(algorithms) + " |",
             "| --- | " + " | ".join("---:" for _ in algorithms) + " |"]
    for name in instances:
        table.append("| " + name + " | " + " | ".join(f"{means[(name, algorithm)]:.1f}" for algorithm in algorithms) + " |")
    comparisons = []
    for instance in instances:
        for algorithm in algorithms:
            comparisons.append({"instance": instance, "algorithm": algorithm,
                                "mean_Q_B": means[(instance, algorithm)]})
            for reference in references:
                comparisons[-1][reference_fields[reference]] = improvement(instance, algorithm, reference)
            if "fixed-step" in algorithms:
                comparisons[-1]["improvement_vs_fixed_step_pct"] = improvement(instance, algorithm, "fixed-step")
    with (report / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(comparisons[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(comparisons)
    own = [name for name in algorithms if name not in ("baseline", "greedy-ea")]
    lines = ["# Сравнение средних результатов", "",
             f'Профиль: **{plan["profile"]}**, набор: **{plan["split"]}**. '
             f'Завершены все **{len(plan["runs"])}** запусков.', "",
             f'Коммит исходников: `{manifest["identity"]["provenance"]["git_revision"]}`.', "",
             "## Среднее Q_B", "", "Меньшая стоимость лучше. Средние считаются отдельно для каждого экземпляра.", "",
             *table, "", "## Относительное улучшение", "",
             "Положительное значение означает меньшую среднюю стоимость у алгоритма; отрицательное — большую.", "",
             "Формула: `(среднее прототипа − среднее алгоритма) / среднее прототипа × 100%`.", "",
             "| Экземпляр | Алгоритм | " + " | ".join(f"К {name}, %" for name in references) + " |",
             "| --- | --- | " + " | ".join("---:" for _ in references) + " |"]
    for row in comparisons:
        if row["algorithm"] in own:
            values = " | ".join(f"{row[reference_fields[name]]:+.2f}" for name in references)
            lines.append(f'| {row["instance"]} | {row["algorithm"]} | {values} |')
    lines += ["", "## Наблюдения", ""]
    for algorithm in own:
        for reference in references:
            count = sum(means[(name, algorithm)] < means[(name, reference)] for name in instances)
            lines.append(f"- `{algorithm}` имеет меньшее среднее Q_B, чем `{reference}`, на **{count}/{len(instances)}** экземплярах.")
    if {"fixed-step", "adaptive-step"} <= set(algorithms):
        lines += ["", "## Адаптивный и фиксированный варианты", "",
                  "Положительный процент означает меньшую среднюю стоимость у адаптивного варианта.", "",
                  "| Экземпляр | fixed-step | adaptive-step | Улучшение, % |",
                  "| --- | ---: | ---: | ---: |"]
        for name in instances:
            lines.append(f'| {name} | {means[(name, "fixed-step")]:.1f} | '
                         f'{means[(name, "adaptive-step")]:.1f} | '
                         f'{improvement(name, "adaptive-step", "fixed-step"):+.2f} |')
        count = sum(means[(name, "adaptive-step")] < means[(name, "fixed-step")] for name in instances)
        lines += ["", f"Адаптивный вариант имеет меньшее среднее Q_B на **{count}/{len(instances)}** экземплярах."]
    context = (
        "Это отложенная тестовая выборка. Параметры выбраны до просмотра её результатов. "
        "Статистический анализ оформляется отдельно от этой описательной сводки."
        if plan["split"] == "test" else
        "Тренировочная выборка используется для анализа и настройки. Итоговое сравнение требует "
        "отдельного запуска на зафиксированной тестовой выборке после выбора параметров."
    )
    lines += ["", "Это описательное сравнение текущих параметров. Статистические тесты здесь не выполняются; "
              "по этой таблице не заявляется статистически доказанное превосходство.", "",
              context, "",
              "## Параметры и повторение анализа", ""]
    for algorithm in plan["config"]["algorithms"]:
        lines.append(f'- `{algorithm["id"]}`: параметры `{algorithm["parameters"]}`, seed `{algorithm["seeds"]}`.')
    lines += ["", "Полные конфигурация, выборка и план находятся в `../manifest.json`, "
              "индивидуальные результаты и истории — в `../runs/`. Таблицы `runs.csv`, `summary.csv` "
              "и графики по экземплярам получены командой `python -m CVRP.experiments summarize --output <batch>`.", "",
              "Этот документ, `comparison.csv` и общий график воспроизводятся из `lab/`:", "",
              "```bash", "python experiments/compare_training.py --batch <batch>", "```", ""]
    target = report / "COMPARISON.md"
    target.write_text("\n".join(lines), encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    plotted = [name for name in algorithms if name != "baseline"]
    x = np.arange(len(instances))
    width = 0.8 / len(plotted)
    fig, ax = plt.subplots(figsize=(11, 5))
    for index, algorithm in enumerate(plotted):
        ax.bar(x + (index - (len(plotted) - 1) / 2) * width,
               [improvement(name, algorithm, "baseline") for name in instances],
               width=width, label=algorithm)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x, instances, rotation=15)
    ax.set_ylabel("Improvement in mean Q_B vs baseline (%)")
    ax.set_title(f'{plan["profile"]}: positive = lower mean cost; {len(plan["runs"])} completed runs')
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    fig.savefig(report / "comparison.png", dpi=150)
    plt.close(fig)
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True)
    args = parser.parse_args()
    print(export_comparison(args.batch))
