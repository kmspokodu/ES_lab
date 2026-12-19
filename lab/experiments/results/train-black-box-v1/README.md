# Black-box: смешанные мутации и рестарты

Завершены все 400 тренировочных запусков: исходный OnePlusOneEA и три варианта MixedMutationEA, пять экземпляров, по 20 повторов и бюджет 100n.

Коммит исходников: `4402544b2e0c4d24ae8a1845041a92253e87a78e`. Расчёт выполнен из архивного снимка файлов этого коммита с тем же C++-расширением. Рабочие правки не меняли код серии.

## Среднее качество

Меньшая стоимость лучше. Основной кандидат — mixed-best.

| Экземпляр | baseline | single-inversion | mixed-random | mixed-best | Улучшение mixed-best к baseline, % |
| --- | ---: | ---: | ---: | ---: | ---: |
| X-n256-k16 | 32385.5 | 28618.3 | 28699.5 | 28474.5 | +12.08 |
| X-n420-k130 | 131380.7 | 127347.4 | 126852.9 | 127573.3 | +2.90 |
| X-n561-k42 | 83302.7 | 74182.4 | 73737.9 | 73102.0 | +12.25 |
| X-n819-k171 | 209562.5 | 200789.5 | 198254.5 | 198116.0 | +5.46 |
| X-n979-k58 | 198249.8 | 182913.3 | 177136.0 | 177339.2 | +10.55 |

У mixed-best средняя стоимость ниже baseline на 5/5 экземплярах.

[Полное сравнение](reports/COMPARISON.md), [относительные улучшения](reports/comparison.csv), [сводная таблица](reports/summary.csv), [отдельные запуски](reports/runs.csv), [общий график](reports/comparison.png).

single-inversion и mixed-random имеют одинаковый случайный рестарт, но разные мутации. mixed-random и mixed-best различаются способом рестарта. Seed у вариантов разные; это раздельные серии, специально парный эксперимент не задан. По этим результатам не утверждается статистическая значимость или доказанный причинный вклад каждого компонента.

## Параметры

- baseline: исходная реализация без изменений, seed 100–119.
- single-inversion: mutation_mode=inversion, restart_strategy=random, seed 900–919.
- mixed-random: mutation_mode=mixed, restart_strategy=random, seed 1000–1019.
- mixed-best: mutation_mode=mixed, restart_strategy=best, perturbation_strength=4, seed 1100–1119.
- Во всех новых вариантах stagnation_limit=None означает max(100, 5*n); perturbation_strength при случайном рестарте не используется.

Параметры взяты из config-black-box.json без изменения во время серии. Тестовые экземпляры не использовались. Итоговое сравнение требует фиксации алгоритма, параметров и статистического плана до запуска test.

## Выполнение и проверка

Серия выполнена в четырёх процессах за 6.05 минуты по настенным часам. Один процесс атомарно записывал результаты. План и формат совместимы со стандартным runner; времена включают параллельную нагрузку.

- Сохранены все 400 историй и лучших перестановок, выполнено ровно 24 240 000 оценок.
- Все лучшие стоимости пересчитаны через C++, Python DP и восстановленные маршруты; вместимости и перестановки проверены после поиска.
- Все 100 историй и лучших решений baseline точно воспроизводят train-student-v1.
- X-n979-k58, seed=1100 точно воспроизводит предыдущий контроль: всю историю и лучшее решение.
- Все 65 тестов проекта прошли перед фиксацией исходников; журнал — tests.log.

manifest.json содержит план, конфигурацию, выборку, seed, коммит, SHA-256 исходников и нативного расширения, версии окружения. VALIDATION.json — независимые проверки; execution.json и execution.log — сведения о выполнении. Предыдущий контроль с его исходным незакоммиченным методом сохранён в control_reference/.

## Воспроизведение

Из lab/ коммита исходников с C++-расширением и версиями окружения из manifest:

```bash
python -m CVRP.experiments run --config experiments/config-black-box.json --profile train --output results/train-black-box-v1-rerun
```

Параллельное исполнение того же плана:

```bash
PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python <путь-к-результатам>/run_parallel.py --config experiments/config-black-box.json --output results/train-black-box-v1-rerun --workers 4
```

Повторный анализ сохранённой серии без оптимизации:

```bash
python -m CVRP.experiments summarize --output experiments/results/train-black-box-v1
python experiments/compare_training.py --batch experiments/results/train-black-box-v1
```

Для строгой проверки provenance нужен коммит исходников и то же окружение. Запускайте из его lab/, передав пути к сохранённым сериям:

```bash
PYTHONPATH=. python <путь-к-результатам>/verify_batch.py <путь-к-результатам> --commit 4402544b2e0c4d24ae8a1845041a92253e87a78e --baseline-reference <путь-к-train-student-v1>
```

После нового коммита строгое продолжение старого batch требует восстановления исходного коммита; повторный анализ таблиц доступен из текущего кода.
