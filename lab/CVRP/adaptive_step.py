"""Каркас адаптации интенсивности мутации с общей основой FixedStepEA."""

from __future__ import annotations

from .fixed_step import FixedStepEA, _positive_float


class AdaptiveStepEA(FixedStepEA):
    """Тот же поиск и мутация, но другое обновление theta.

    Параметры конструктора — начальные настройки для реализации, не результат
    экспериментов. Правило адаптации нужно выбрать, реализовать и описать.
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
        target_success_rate: float = 0.2,
        adaptation_factor: float = 1.2,
        theta_min: float = 0.1,
        theta_max: float = 10.0,
    ):
        super().__init__(instance, budget=budget, seed=seed, backend=backend,
                         theta=theta, update_interval=update_interval)
        self.target_success_rate = _positive_float(target_success_rate, "target_success_rate")
        self.adaptation_factor = _positive_float(adaptation_factor, "adaptation_factor")
        self.theta_min = _positive_float(theta_min, "theta_min")
        self.theta_max = _positive_float(theta_max, "theta_max")
        if self.target_success_rate >= 1:
            raise ValueError("target_success_rate must be less than 1")
        if self.adaptation_factor <= 1:
            raise ValueError("adaptation_factor must exceed 1")
        if not self.theta_min <= self.theta <= self.theta_max:
            raise ValueError("Require theta_min <= theta <= theta_max")

    def _update_theta(self, theta: float, success_rate: float) -> float:
        """Верни новое theta по доле строгих улучшений в завершённом окне."""
        # TODO: Выбери правило изменения theta через target_success_rate
        # и adaptation_factor. Обоснуй направление изменения при успехах/неудачах.
        # Результат ограничь диапазоном [theta_min, theta_max].
        # Не меняй self.theta: это начальный параметр повторного запуска solve().
        # Начальное решение не является попыткой мутации и не входит в success_rate.
        raise NotImplementedError("TODO: реализуй AdaptiveStepEA._update_theta")
