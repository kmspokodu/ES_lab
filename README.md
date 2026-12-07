# ES Lab — эволюционные алгоритмы для CVRP

Исходный комплект лабораторной расположен в [`lab/`](lab/).
Полные инструкции находятся в [`lab/README.md`](lab/README.md),
задание и шаблон отчёта — в [`lab/report/Assignment_26_27.tex`](lab/report/Assignment_26_27.tex).

## Быстрый запуск на macOS и Linux

Нужен Python 3.10 или новее. Для сборки ускоренной функции оценки нужен
компилятор C++17; на macOS его можно установить командой `xcode-select --install`.

```bash
cd lab
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[notebook]"
python -m ipykernel install --user --name cvrp-lab --display-name "Python (CVRP Lab)"
python -m notebook examples/baseline.ipynb
```

В ноутбуке выберите ядро **Python (CVRP Lab)**. Он автоматически использует
C++-бэкенд, если расширение собрано, и Python в остальных случаях.

Проверка прототипов из папки `lab/` с активированным окружением:

```bash
python -m CVRP --solver baseline --instance X-n101-k25 --seed 2026
python -m CVRP --solver greedy-ea --instance X-n101-k25 --seed 2026
```

При отсутствии C++-расширения добавьте к этим командам `--backend python`.
Виртуальное окружение и скомпилированные файлы создаются локально и не входят в Git.

## Эксперименты

Выборка, конфигурация и команды описаны в
[`lab/experiments/README.md`](lab/experiments/README.md).
После активации окружения из папки `lab/`:

```bash
python -m CVRP.experiments run --profile smoke --output results/smoke-cpp
python -m CVRP.experiments summarize --output results/smoke-cpp
```
