"""EDA с моделью направленных соседств в перестановке."""

from __future__ import annotations

import random
from dataclasses import dataclass
from math import isfinite

import numpy as np

from .optimization import BudgetedObjective, Optimizer, _positive_integer

Individual = tuple[list[int], float]


@dataclass(frozen=True)
class _SamplingModel:
    """Строки: общий фоновый вес и пары (клиент, добавочный вес)."""

    rows: tuple[tuple[float, tuple[tuple[int, float], ...]], ...]


class EdgeHistogramEDA(Optimizer):
    """Обучение модели на лучших решениях и генерация нового поколения.

    Режим black-box: из self.instance разрешено читать только n.
    Модель подготавливается один раз на поколение и используется без изменений.
    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        population_size: int = 50,
        elite_size: int = 10,
        smoothing: float = 0.1,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        self.population_size = _positive_integer(population_size, "population_size")
        self.elite_size = _positive_integer(elite_size, "elite_size")
        if self.elite_size > self.population_size:
            raise ValueError("elite_size must not exceed population_size")
        if isinstance(smoothing, bool) or not isinstance(smoothing, (int, float)):
            raise ValueError("smoothing must be a positive finite number")
        try:
            self.smoothing = float(smoothing)
        except (ValueError, OverflowError) as error:
            raise ValueError("smoothing must be a positive finite number") from error
        if not isfinite(self.smoothing) or self.smoothing <= 0:
            raise ValueError("smoothing must be a positive finite number")

    def _initial_population(
        self, n: int, size: int, rng: random.Random
    ) -> list[list[int]]:
        """size независимых случайных перестановок range(n)."""
        population: list[list[int]] = []
        for _ in range(size):
            permutation = list(range(n))
            rng.shuffle(permutation)
            population.append(permutation)
        return population

    def _select_elite(self, population: list[Individual]) -> list[Individual]:
        """min(elite_size, len(population)) лучших по стоимости.

        Входной список и перестановки не изменяются. При равной стоимости
        сохраняется порядок особей во входной популяции (stable sort).
        """
        k = min(self.elite_size, len(population))
        ordered = sorted(population, key=lambda individual: individual[1])
        return ordered[:k]

    def _fit_model(self, elite: list[Individual], n: int) -> list[list[float]]:
        """Матрица n x n весов направленных соседств C[i][j] + epsilon.

        C[i][j] — число появлений j сразу после i в перестановках elite.
        Замыкание конца на начало не учитывается.
        При n > 1: epsilon = smoothing * len(elite) / (n - 1).
        При n == 1 возвращается [[0.0]].
        """
        if n == 1:
            return [[0.0]]

        counts = [[0 for _ in range(n)] for _ in range(n)]
        for permutation, _cost in elite:
            for position in range(len(permutation) - 1):
                source = permutation[position]
                target = permutation[position + 1]
                counts[source][target] += 1

        epsilon = self.smoothing * len(elite) / (n - 1)

        model = [[0.0 for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    model[i][j] = 0.0
                else:
                    model[i][j] = counts[i][j] + epsilon
        return model

    @staticmethod
    def _prepare_model(model: list[list[float]]) -> _SamplingModel:
        """Разложить веса на равномерный фон и разреженные добавки.

        В моделях EDA добавочных соседей не больше elite_size на строку.
        Плотная матрица не меняется. Результат переиспользуется поколением.
        """
        n = len(model)
        if n == 0:
            return _SamplingModel(())
        weights = np.array(model, dtype=float, copy=True)
        if weights.shape != (n, n):
            raise ValueError("model must be a square matrix")
        if not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("model weights must be finite and nonnegative")
        if n == 1:
            return _SamplingModel(((0.0, ()),))

        # Диагональ никогда не участвует в выборе следующего клиента.
        np.fill_diagonal(weights, np.inf)
        background = weights.min(axis=1)
        weights -= background[:, None]
        np.fill_diagonal(weights, 0.0)
        rows = []
        for base, row in zip(background, weights):
            neighbours = np.flatnonzero(row > 0)
            additions = tuple(zip(neighbours.tolist(), row[neighbours].tolist()))
            rows.append((float(base), additions))
        return _SamplingModel(tuple(rows))

    def _sample_permutation(
        self, model: list[list[float]] | _SamplingModel, rng: random.Random
    ) -> list[int]:
        """Перестановка по матрице направленных соседств; model не меняется.

        Первый клиент — равномерно. Следующий — среди неиспользованных
        с весами model[last][j]. Компактная модель ускоряет повторные выборки.
        """
        if not isinstance(model, _SamplingModel):
            model = self._prepare_model(model)
        n = len(model.rows)
        if n == 0:
            return []
        if n == 1:
            return [0]

        remaining = list(range(n))
        positions = list(range(n))
        last = rng.randrange(n)
        permutation = [last]
        remaining[last] = remaining[-1]
        positions[remaining[-1]] = last
        remaining.pop()
        positions[last] = -1

        while remaining:
            background, neighbours = model.rows[last]
            eligible = [(node, weight) for node, weight in neighbours
                        if positions[node] >= 0]
            uniform_mass = background * len(remaining)
            total = uniform_mass + sum(weight for _, weight in eligible)
            if not isfinite(total) or total <= 0:
                raise ValueError("available model weights must have a positive finite sum")
            threshold = rng.random() * total
            if threshold < uniform_mass or not eligible:
                # Равномерная часть: каждый доступный клиент имеет вес background.
                index = min(int(threshold / background), len(remaining) - 1)
                chosen = remaining[index]
            else:
                threshold -= uniform_mass
                # Последний сосед также покрывает округление порога до total.
                chosen = eligible[-1][0]
                for node, weight in eligible:
                    threshold -= weight
                    if threshold < 0:
                        chosen = node
                        break
            permutation.append(chosen)
            # Удаление за O(1), без пересборки списка доступных клиентов.
            position = positions[chosen]
            tail = remaining.pop()
            if position < len(remaining):
                remaining[position] = tail
                positions[tail] = position
            positions[chosen] = -1
            last = chosen

        return permutation

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Заполнить бюджет: начальная популяция + поколения EDA."""
        n = self.instance.n

        initial_size = min(self.population_size, objective.remaining)
        population: list[Individual] = []
        for permutation in self._initial_population(n, initial_size, rng):
            cost = objective.evaluate(permutation)
            population.append((permutation, cost))

        while objective.remaining > 0:
            elite = self._select_elite(population)
            model = self._prepare_model(self._fit_model(elite, n))

            generation_size = min(self.population_size, objective.remaining)
            new_population: list[Individual] = []
            for _ in range(generation_size):
                # Ограничение размера вычислено до начала поколения,
                # поэтому каждая особь гарантированно имеет бюджет.
                permutation = self._sample_permutation(model, rng)
                cost = objective.evaluate(permutation)
                new_population.append((permutation, cost))

            # Новое поколение полностью заменяет старое; элита не копируется.
            population = new_population
