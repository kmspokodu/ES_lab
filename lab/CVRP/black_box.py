"""(1+1)-ЭА со смешанными мутациями и рестартами."""

from __future__ import annotations

import random
from collections.abc import Sequence

from .optimization import BudgetedObjective, Optimizer, _positive_integer


class MixedMutationEA(Optimizer):
    """Black-box поиск с инверсией, переносом, обменом и рестартами.

    При поиске доступны только n, перестановки и их официальные стоимости.
    Все случайные решения принимаются через rng, переданный в _optimize.
    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        mutation_mode: str = "mixed",
        restart_strategy: str = "best",
        stagnation_limit: int | None = None,
        perturbation_strength: int = 4,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        if mutation_mode not in ("inversion", "mixed"):
            raise ValueError("mutation_mode must be inversion or mixed")
        if restart_strategy not in ("random", "best"):
            raise ValueError("restart_strategy must be random or best")
        self.mutation_mode = mutation_mode
        self.restart_strategy = restart_strategy
        self.stagnation_limit = (
            max(100, 5 * instance.n)
            if stagnation_limit is None
            else _positive_integer(stagnation_limit, "stagnation_limit")
        )
        self.perturbation_strength = _positive_integer(
            perturbation_strength, "perturbation_strength"
        )


    def _initial_permutation(self, n: int, rng: random.Random) -> list[int]:
        """Новая случайная перестановка range(n), перемешанная через rng."""
        permutation = list(range(n))
        rng.shuffle(permutation)
        return permutation


    def _invert(self, parent: Sequence[int], rng: random.Random) -> list[int]:
        """Копия parent с инверсией включительного отрезка [i, j].

        При n >= 2 выбираются две различные позиции; границы упорядочиваются,
        отрезок разворачивается вместе с концами. При n < 2 — неизменённая копия.
        """
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        lo, hi = (i, j) if i < j else (j, i)
        child[lo : hi + 1] = child[lo : hi + 1][::-1]
        return child

    def _relocate(self, parent: Sequence[int], rng: random.Random) -> list[int]:
        """Копия parent с переносом клиента с позиции i на итоговую позицию j.

        i и j — различные позиции из range(n). Удаляем элемент на i, затем
        вставляем его на позицию j уже укороченного списка (j — итоговая
        позиция, уменьшать её не нужно). Пример: [0,1,2,3], i=1, j=3 -> [0,2,3,1].
        """
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        item = child.pop(i)
        child.insert(j, item)
        return child

    def _swap(self, parent: Sequence[int], rng: random.Random) -> list[int]:
        """Копия parent с обменом двух равномерно выбранных разных позиций."""
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        i = rng.randrange(n)
        j = rng.randrange(n - 1)
        if j >= i:
            j += 1
        child[i], child[j] = child[j], child[i]
        return child

    def _mutate(self, parent: Sequence[int], rng: random.Random) -> list[int]:
        """Одна мутация согласно self.mutation_mode; parent не изменяется.

        inversion — только _invert.
        mixed — равновероятно (1/3) один из _invert, _relocate, _swap.
        """
        if self.mutation_mode == "inversion":
            return self._invert(parent, rng)
        # mixed
        choice = rng.randrange(3)
        if choice == 0:
            return self._invert(parent, rng)
        if choice == 1:
            return self._relocate(parent, rng)
        return self._swap(parent, rng)


    def _accept(self, parent_cost: float, candidate_cost: float) -> bool:
        """Принимать обычного потомка при candidate_cost <= parent_cost."""
        return candidate_cost <= parent_cost

    def _perturb(self, best: Sequence[int], rng: random.Random) -> list[int]:
        """Последовательно применить _mutate perturbation_strength раз.

        Промежуточные точки не оцениваются; итог может совпасть с best.
        best (в т.ч. tuple из objective) не изменяется.
        """
        current = list(best)
        for _ in range(self.perturbation_strength):
            current = self._mutate(current, rng)
        return current

    def _restart_permutation(
        self, n: int, best: Sequence[int], rng: random.Random
    ) -> list[int]:
        """Точка рестарта согласно self.restart_strategy; без оценки fitness."""
        if self.restart_strategy == "random":
            return self._initial_permutation(n, rng)
        # best
        return self._perturb(best, rng)


    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Начальное решение и поиск до исчерпания общего бюджета."""
        n = self.instance.n


        parent = self._initial_permutation(n, rng)
        parent_cost = objective.evaluate(parent)
        stagnant = 0

        if objective.remaining == 0:
            return


        while objective.remaining > 0:
            if stagnant >= self.stagnation_limit:
                restart = self._restart_permutation(
                    n, objective.best_permutation, rng
                )
                parent = restart
                parent_cost = objective.evaluate(restart)
                stagnant = 0
                continue

            candidate = self._mutate(parent, rng)
            candidate_cost = objective.evaluate(candidate)

            if candidate_cost < parent_cost:
                stagnant = 0
            else:
                stagnant += 1

            if self._accept(parent_cost, candidate_cost):
                parent = candidate
                parent_cost = candidate_cost
