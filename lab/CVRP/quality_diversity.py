"""QD с архивом по числу маршрутов оптимального разбиения."""

from __future__ import annotations

import random
from dataclasses import dataclass

from .optimization import BudgetedObjective, Optimizer, _positive_integer


@dataclass(frozen=True)
class QDArchiveEntry:
    """Неизменяемый снимок официально оценённой перестановки и её стоимости."""

    permutation: tuple[int, ...]
    cost: float


class RouteCountQD(Optimizer):
    """Архив: число маршрутов -> лучшая встреченная особь этой ячейки.

    Во время поиска доступны n, оценённые перестановки, их стоимости
    и число маршрутов.
    """

    def __init__(
        self,
        instance,
        budget: int | None = None,
        seed: int | None = None,
        backend: str = "cpp",
        *,
        initial_samples: int = 20,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend)
        self.initial_samples = _positive_integer(initial_samples, "initial_samples")
        self.archive: dict[int, QDArchiveEntry] = {}
        self.diagnostics: dict[str, list] = {}

    def _initial_permutation(self, n: int, rng: random.Random) -> list[int]:
        """Случайная перестановка range(n) через переданный rng."""
        permutation = list(range(n))
        rng.shuffle(permutation)
        return permutation

    def _select_parent(
        self, archive: dict[int, QDArchiveEntry], rng: random.Random
    ) -> QDArchiveEntry:
        """Равномерно выбрать одну занятую ячейку; ключи по возрастанию."""

        keys = sorted(archive.keys())
        key = keys[rng.randrange(len(keys))]
        return archive[key]

    def _mutate(self, parent: tuple[int, ...], rng: random.Random) -> list[int]:
        """Копия parent после инверсии включительного отрезка.

        Позиции выбираются независимо; совпадение даёт неизменённую копию.
        Родитель (tuple) не изменяется.
        """
        child = list(parent)
        n = len(child)
        if n < 2:
            return child
        i = rng.randrange(n)
        j = rng.randrange(n)
        lo, hi = (i, j) if i < j else (j, i)
        child[lo : hi + 1] = child[lo : hi + 1][::-1]
        return child

    def _update_archive(
        self,
        archive: dict[int, QDArchiveEntry],
        permutation: list[int],
        cost: float,
        route_count: int,
    ) -> bool:
        """Вставить новую ячейку или строго улучшить занятую.

        Возвращает True при изменении архива. При равной стоимости
        сохраняется старая запись (строгое улучшение). Снимок хранит tuple.
        """
        entry = archive.get(route_count)
        if entry is None:
            archive[route_count] = QDArchiveEntry(
                permutation=tuple(permutation),
                cost=cost,
            )
            return True
        if cost < entry.cost:
            archive[route_count] = QDArchiveEntry(
                permutation=tuple(permutation),
                cost=cost,
            )
            return True
        return False

    def _record_diagnostics(
        self,
        evaluation: int,
        route_count: int,
        archive_size: int,
        archive_changed: bool,
    ) -> None:
        """Добавить одну запись после обновления архива на каждой оценке."""
        self.diagnostics.setdefault("evaluation", []).append(int(evaluation))
        self.diagnostics.setdefault("route_count", []).append(int(route_count))
        self.diagnostics.setdefault("archive_size", []).append(int(archive_size))
        self.diagnostics.setdefault("archive_changed", []).append(bool(archive_changed))

    def _export_archive(self, archive: dict[int, QDArchiveEntry]) -> list[dict]:
        """Снимок архива по возрастанию ключей для сохранения runner."""
        exported: list[dict] = []
        for route_count in sorted(archive.keys()):
            entry = archive[route_count]
            exported.append(
                {
                    "route_count": int(route_count),
                    "cost": float(entry.cost),
                    "permutation": list(entry.permutation),
                }
            )
        return exported

    def _optimize(self, objective: BudgetedObjective, rng: random.Random) -> None:
        """Инициализация архива и поиск до исчерпания общего бюджета."""

        self.archive = {}
        self.diagnostics = {}

        n = self.instance.n

        initial_count = min(self.initial_samples, objective.remaining)
        for _ in range(initial_count):
            permutation = self._initial_permutation(n, rng)
            cost, route_count = objective.evaluate_with_route_count(permutation)
            changed = self._update_archive(
                self.archive, permutation, cost, route_count
            )
            self._record_diagnostics(
                evaluation=objective.evaluations,
                route_count=route_count,
                archive_size=len(self.archive),
                archive_changed=changed,
            )


        while objective.remaining > 0:
            parent = self._select_parent(self.archive, rng)
            child = self._mutate(parent.permutation, rng)
            cost, route_count = objective.evaluate_with_route_count(child)
            changed = self._update_archive(
                self.archive, child, cost, route_count
            )
            self._record_diagnostics(
                evaluation=objective.evaluations,
                route_count=route_count,
                archive_size=len(self.archive),
                archive_changed=changed,
            )

        self.diagnostics["archive"] = self._export_archive(self.archive)
