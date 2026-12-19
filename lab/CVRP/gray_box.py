"""Gray-box (1+1)-ЭА с мутациями по ближайшим клиентам."""

from __future__ import annotations

import random
from collections.abc import Sequence
from math import isfinite

from .black_box import MixedMutationEA
from .optimization import BudgetedObjective, _positive_integer


class GuidedMutationEA(MixedMutationEA):
    """Жадный старт, направленные мутации и возмущение лучшего при застое.

    При поиске разрешены данные ProblemInstance. Учёт оценок, принятие
    и основной цикл наследуются от уже проверенного MixedMutationEA.
    Направленная часть использует таблицу ближайших клиентов.
    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        neighbor_count: int = 20,
        guided_probability: float = 0.8,
        stagnation_limit: int | None = None,
        perturbation_strength: int = 4,
    ):
        super().__init__(
            instance, budget=budget, seed=seed, backend=backend,
            mutation_mode="mixed", restart_strategy="best",
            stagnation_limit=stagnation_limit,
            perturbation_strength=perturbation_strength,
        )
        self.neighbor_count = _positive_integer(neighbor_count, "neighbor_count")
        if (
            isinstance(guided_probability, bool)
            or not isinstance(guided_probability, (int, float))
            or not isfinite(guided_probability)
            or not 0 <= guided_probability <= 1
        ):
            raise ValueError("guided_probability must be a finite number in [0, 1]")
        self.guided_probability = float(guided_probability)
        self.neighbors: tuple[tuple[int, ...], ...] = ()



    def _build_neighbors(self) -> tuple[tuple[int, ...], ...]:
        """Для каждого клиента — ближайшие другие клиенты.

        Длина n; neighbors[a] содержит min(neighbor_count, n-1) индексов,
        отсортированных по (dist[a][b], b). Сам a исключён.
        При n == 1 результат — ((),).
        """
        n = self.instance.n
        if n <= 1:
            return tuple(() for _ in range(n))

        dist = self.instance.dist
        k = min(self.neighbor_count, n - 1)

        result: list[tuple[int, ...]] = []
        for a in range(n):
            candidates = [b for b in range(n) if b != a]
            candidates.sort(key=lambda b: (dist[a][b], b))
            result.append(tuple(candidates[:k]))
        return tuple(result)

    def _initial_permutation(self, n: int, rng: random.Random) -> list[int]:
        """Жадное начальное решение из .greedy; детерминировано, fitness не оценивает."""
        from .greedy import nearest_neighbor_permutation

        return nearest_neighbor_permutation(self.instance)


    def _guided_inversion(
        self, parent: Sequence[int], i: int, j: int
    ) -> list[int]:
        """Инверсией сделать клиентов на позициях i и j соседями.

        Для lo = min(i, j), hi = max(i, j) развернуть отрезок [lo+1, hi].
        Тогда parent[lo] и parent[hi] окажутся соседями.
        Пример: [0,1,2,3,4], i=1, j=4 -> [0,1,4,3,2].
        """
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        lo, hi = (i, j) if i < j else (j, i)
        if hi - lo <= 1:
            return child
        child[lo + 1 : hi + 1] = child[lo + 1 : hi + 1][::-1]
        return child

    def _guided_relocate(
        self, parent: Sequence[int], i: int, j: int
    ) -> list[int]:
        """Перенести клиента с позиции j сразу после клиента-якоря на позиции i.

        i и j — различные позиции до удаления. Запоминаем якорь parent[i],
        удаляем parent[j], находим якорь в укороченной копии и вставляем
        удалённого клиента сразу после него.
        Примеры: [0,1,2,3], i=1,j=3 -> [0,1,3,2];
                  [0,1,2,3], i=3,j=1 -> [0,2,3,1].
        """
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        anchor_value = child[i]
        item = child.pop(j)
        anchor_pos = child.index(anchor_value)
        child.insert(anchor_pos + 1, item)
        return child



    def _mutate(self, parent: Sequence[int], rng: random.Random) -> list[int]:
        """Одна направленная (с guided_probability) или обычная мутация."""
        n = len(parent)
        if n < 2:
            return list(parent)


        if rng.random() < self.guided_probability:
            a = rng.randrange(n)
            neighbor_row = self.neighbors[a]
            b = neighbor_row[rng.randrange(len(neighbor_row))]

            i = parent.index(a)
            j = parent.index(b)

            if rng.randrange(2) == 0:
                return self._guided_inversion(parent, i, j)
            return self._guided_relocate(parent, i, j)


        return super()._mutate(parent, rng)


    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Подготовить соседей и запустить унаследованный цикл."""
        self.neighbors = self._build_neighbors()
        super()._optimize(objective, rng)
