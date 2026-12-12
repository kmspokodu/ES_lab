"""Неэлитический (1, lambda)-ЭА на перестановках."""

from __future__ import annotations

import random

from .optimization import BudgetedObjective, Optimizer


class NonElitistEA(Optimizer):
    """Один родитель, несколько потомков; следующий родитель — из потомков.

    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        offspring_count: int = 4,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        if type(offspring_count) is not int or offspring_count <= 0:
            raise ValueError("offspring_count must be a positive integer")
        self.offspring_count = offspring_count

    def _initial_permutation(self, n: int, rng: random.Random) -> list[int]:

        permutation = list(range(n))
        rng.shuffle(permutation)
        return permutation

    def _mutate(self, current: list[int], rng: random.Random) -> list[int]:

        inversion_indexes = (rng.choice(current),rng.choice(current))
        i,j = inversion_indexes
        copy = current.copy()
        max_ = max(i,j)
        min_ = min(i,j)
        copy[min_:max_+1] = copy[min_:max_+1][::-1]

        return copy

    def _select_next_parent(
        self, offspring: list[tuple[list[int], float]]
    ) -> tuple[list[int], float]:

        idx_by_col = min(range(len(offspring)), key=lambda i: offspring[i][1])

        return offspring[idx_by_col]


    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:

        parent = self._initial_permutation(self.instance.n, rng)

        cost = objective.evaluate(parent)

        if objective.budget == 1:
            return


        while objective.remaining:
            children = []
            for _ in range(self.offspring_count):
               if objective.remaining != 0:
                   mutated = self._mutate(parent,rng)
                   cost = objective.evaluate(mutated)
                   children.append((mutated,cost))
            parent,_ = self._select_next_parent(children)
