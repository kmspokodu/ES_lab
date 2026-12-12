"""Симуляция отжига на перестановках с геометрическим охлаждением."""

from __future__ import annotations

import random
import math
from math import isfinite

from .optimization import BudgetedObjective, Optimizer


class SimulatedAnnealing(Optimizer):
    """Отжиг на перестановках в режиме black-box.

    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        initial_temperature: float = 1.0,
        final_temperature: float = 0.001,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        for name, value in (("initial_temperature", initial_temperature),
                            ("final_temperature", final_temperature)):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be a positive finite number")
        if final_temperature > initial_temperature:
            raise ValueError("final_temperature must not exceed initial_temperature")
        self.initial_temperature = float(initial_temperature)
        self.final_temperature = float(final_temperature)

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


    def _temperature(self, evaluations: int, budget: int) -> float:

        if budget == 1:
            return self.initial_temperature
        if budget == 2:
            return self.initial_temperature
        if budget > 2:
            s = (evaluations-1)/(budget-2)
            t = self.initial_temperature*(self.final_temperature/self.initial_temperature)**s
            return t




    def _accept(
        self,
        current_cost: float,
        candidate_cost: float,
        temperature: float,
        rng: random.Random,
    ) -> bool:

        delta = candidate_cost-current_cost
        if delta < 0:
            p = 1
        if delta >=0:
            p = math.exp(-delta/temperature)

        return p>rng.random()



    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:

        n = self.instance.n
        perm = self._initial_permutation(n,rng)
        cost = objective.evaluate(perm)

        while objective.remaining:
            mutation = self._mutate(perm,rng)
            temp = self._temperature(objective.evaluations,objective.budget)
            candidate_cost = objective.evaluate(mutation)
            if self._accept(cost,candidate_cost,temp,rng):
                cost = candidate_cost
                perm = mutation
