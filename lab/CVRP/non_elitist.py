"""Каркас неэлитического (1, lambda)-ЭА для самостоятельной реализации."""

from __future__ import annotations

import random

from .optimization import BudgetedObjective, Optimizer


class NonElitistEA(Optimizer):
    """Один родитель, несколько потомков; следующий родитель — из потомков.

    Режим black-box: из self.instance используй только n.
    Конструктор готов; все алгоритмические методы ниже нужно реализовать.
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
        """Верни случайную перестановку 0, ..., n - 1; депо в неё не входит."""
        # TODO: Создай начальное решение, используя только переданный rng.
        raise NotImplementedError("TODO: реализуй NonElitistEA._initial_permutation")

    def _mutate(self, parent: list[int], rng: random.Random) -> list[int]:
        """Верни потомка — корректную перестановку; parent не изменяй."""
        # TODO: Реализуй мутацию перестановки, например случайную инверсию.
        # Не используй расстояния, спрос, вместимость или восстановление маршрутов.
        raise NotImplementedError("TODO: реализуй NonElitistEA._mutate")

    def _select_next_parent(
        self, offspring: list[tuple[list[int], float]]
    ) -> tuple[list[int], float]:
        """Выбери следующего родителя из непустого списка (перестановка, стоимость)."""
        # TODO: Реализуй отбор среди уже оценённых потомков.
        # Для (1, lambda)-ЭА старый родитель в отборе не участвует:
        # новый родитель может оказаться хуже старого. Повторно fitness не считай.
        raise NotImplementedError("TODO: реализуй NonElitistEA._select_next_parent")

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Организуй поиск в рамках objective.budget; solve() уже готов в Optimizer."""
        # TODO: Свяжи начальное решение, мутацию и отбор в цикл поиска.
        # Все оценки, в том числе начальную, делай через objective.evaluate(...).
        # Число потомков задаёт self.offspring_count; остаток — objective.remaining.
        # Продумай последнее неполное поколение, когда остаток меньше числа потомков.
        # Лучшее решение и историю уже сохраняет objective; возвращать результат не нужно.
        raise NotImplementedError("TODO: реализуй NonElitistEA._optimize")
