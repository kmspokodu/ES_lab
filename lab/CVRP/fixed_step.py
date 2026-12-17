"""(1+1)-ЭА с фиксированной интенсивностью мутации."""

from __future__ import annotations

import random
from math import exp, isfinite

from .optimization import BudgetedObjective, Optimizer


def _positive_float(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a positive finite number")
    try:
        result = float(value)
    except (ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive finite number") from error
    if not isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be a positive finite number")
    return result


class FixedStepEA(Optimizer):
    """Общая основа фиксированного и адаптивного вариантов (1+1)-ЭА.

    Число инверсий R имеет распределение Пуассона с параметром theta.
    Режим black-box: из self.instance доступно только n.
    """
    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        theta: float = 1.0,
        update_interval: int = 50,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        self.theta = _positive_float(theta, "theta")
        if type(update_interval) is not int or update_interval <= 0:
            raise ValueError("update_interval must be a positive integer")
        self.update_interval = update_interval
        self.diagnostics: dict[str, list] = {}



    def _initial_permutation(self, n: int, rng: random.Random) -> list[int]:
        permutation = list(range(n))
        rng.shuffle(permutation)
        return permutation

    def _sample_inversion_count(self, theta: float, rng: random.Random) -> int:

        if theta <= 0.0:
            return 0
        # Метод Кнута: R = max k, для которого prod_{i=1..k} U_i > exp(-theta).
        limit = exp(-theta)
        k = 0
        p = 1.0
        while True:
            p *= rng.random()
            if p <= limit:
                return k
            k += 1

    def _mutate(
        self, parent: list[int], inversion_count: int, rng: random.Random
    ) -> list[int]:

        child = parent.copy()
        n = len(child)
        if n < 2 or inversion_count == 0:
            return child
        for _ in range(inversion_count):
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i == j:
                continue
            lo, hi = (i, j) if i < j else (j, i)
            child[lo : hi + 1] = child[lo : hi + 1][::-1]
        return child


    def _accept(self, parent_cost: float, candidate_cost: float) -> bool:
        return candidate_cost <= parent_cost

    def _update_theta(self, theta: float, success_rate: float) -> float:
        return theta


    def _record_diagnostics(
        self,
        evaluation: int,
        theta: float,
        inversion_count: int | None,
        improved: bool | None,
    ) -> None:
        self.diagnostics.setdefault("evaluation", []).append(int(evaluation))
        self.diagnostics.setdefault("theta", []).append(float(theta))
        self.diagnostics.setdefault("inversion_count", []).append(
            None if inversion_count is None else int(inversion_count)
        )
        self.diagnostics.setdefault("improved", []).append(
            None if improved is None else bool(improved)
        )


    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        self.diagnostics = {}

        theta = self.theta
        parent = self._initial_permutation(self.instance.n, rng)
        parent_cost = objective.evaluate(parent)

        self._record_diagnostics(
            evaluation=objective.evaluations,
            theta=theta,
            inversion_count=None,
            improved=None,
        )

        if objective.remaining == 0:
            return

        window_successes = 0
        window_count = 0

        while objective.remaining > 0:
            r = self._sample_inversion_count(theta, rng)
            candidate = self._mutate(parent, r, rng)
            candidate_cost = objective.evaluate(candidate)

            strictly_improved = candidate_cost < parent_cost
            accepted = self._accept(parent_cost, candidate_cost)

            self._record_diagnostics(
                evaluation=objective.evaluations,
                theta=theta,
                inversion_count=r,
                improved=strictly_improved,
            )

            window_count += 1
            if strictly_improved:
                window_successes += 1

            if accepted:
                parent = candidate
                parent_cost = candidate_cost

            window_finished = window_count >= self.update_interval
            budget_exhausted = objective.remaining == 0
            if window_count > 0 and (window_finished or budget_exhausted):
                success_rate = window_successes / window_count
                theta = self._update_theta(theta, success_rate)
                theta = _positive_float(theta, "theta")
                window_successes = 0
                window_count = 0
