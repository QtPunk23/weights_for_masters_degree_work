"""
Модуль адаптации порогов (Threshold Adapter).

В реальной сети паттерны трафика меняются со временем.
То, что сегодня считается "нормальным", через неделю может стать аномальным,
и наоборот. Поэтому пороги детекции должны АДАПТИРОВАТЬСЯ.

Идея:
- Отслеживать статистику нормального трафика во времени
- Вычислять динамический порог на основе среднего и стандартного отклонения
- Обновлять пороги с помощью экспоненциального сглаживания (EWMA)

Формула динамического порога:
    τ(t) = μ(t) + k * σ(t)

где:
    μ(t) — экспоненциальное скользящее среднее
    σ(t) — стандартное отклонение
    k — коэффициент (обычно 3.0, что соответствует 99.7% доверительному интервалу)

EWMA (Exponential Weighted Moving Average):
    μ(t) = α * x(t) + (1 - α) * μ(t-1)

где α — коэффициент сглаживания (0..1).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# =============================================================================
# КЛАСС ДЛЯ ХРАНЕНИЯ СТАТИСТИКИ ПРИЗНАКА
# =============================================================================

@dataclass
class FeatureStats:
    """
    Статистика одного признака во времени.

    Используется для вычисления динамических порогов.
    """
    # Название признака
    name: str

    # Текущее экспоненциальное скользящее среднее
    ewma_mean: float = 0.0

    # Текущее экспоненциальное скользящее стандартное отклонение
    ewma_std: float = 0.0

    # Коэффициент сглаживания
    alpha: float = 0.3

    # Количество наблюдений
    count: int = 0

    # История значений (ограниченная, для отладки)
    history: list[float] = field(default_factory=list)

    # Максимальный размер истории
    max_history: int = 1000

    def update(self, value: float):
        """
        Обновление статистики новым значением.

        Использует экспоненциальное сглаживание (EWMA).

        Аргументы:
            value: новое значение признака
        """
        self.count += 1

        if self.count == 1:
            # Первое наблюдение
            self.ewma_mean = value
            self.ewma_std = 0.0
        else:
            # EWMA для среднего
            delta = value - self.ewma_mean
            self.ewma_mean = self.alpha * value + (1 - self.alpha) * self.ewma_mean

            # EWMA для стандартного отклонения
            self.ewma_std = math.sqrt(
                (1 - self.alpha) * (self.ewma_std ** 2) +
                self.alpha * (delta ** 2)
            )

        # Сохраняем историю (ограниченную)
        self.history.append(value)
        if len(self.history) > self.max_history:
            self.history.pop(0)

    def get_threshold(self, k: float = 3.0) -> float:
        """
        Вычисление динамического порога.

        Аргументы:
            k: коэффициент (количество стандартных отклонений)

        Возвращает:
            Порог: τ = μ + k * σ
        """
        return self.ewma_mean + k * self.ewma_std

    def get_stats(self) -> dict[str, float]:
        """
        Получение текущей статистики.

        Возвращает:
            Словарь с текущими значениями статистики
        """
        return {
            "mean": self.ewma_mean,
            "std": self.ewma_std,
            "threshold_3sigma": self.get_threshold(k=3.0),
            "count": self.count,
        }


# =============================================================================
# КЛАСС ДЛЯ АДАПТАЦИИ ПОРОГОВ
# =============================================================================

class ThresholdAdapter:
    """
    Адаптер порогов для всех признаков.

    Отслеживает статистику нормального трафика и вычисляет
    динамические пороги для каждого признака.

    Пример использования:
        adapter = ThresholdAdapter(feature_names=["ra_count", "ns_to_na_ratio"])
        adapter.update("ra_count", 15.0)  # Обновляем статистику
        threshold = adapter.get_threshold("ra_count")  # Получаем порог
    """

    def __init__(
        self,
        feature_names: list[str],
        alpha: float = 0.3,
        k: float = 3.0,
    ):
        """
        Инициализация адаптера.

        Аргументы:
            feature_names: список названий признаков для отслеживания
            alpha: коэффициент сглаживания (0..1)
            k: коэффициент для порога (количество стандартных отклонений)
        """
        self.alpha = alpha
        self.k = k

        # Создаём статистику для каждого признака
        self.feature_stats: dict[str, FeatureStats] = {}
        for name in feature_names:
            self.feature_stats[name] = FeatureStats(
                name=name,
                alpha=alpha,
            )

        print(f"[ThresholdAdapter] Инициализирован для {len(feature_names)} признаков")

    def update(self, feature_name: str, value: float):
        """
        Обновление статистики одного признака.

        Аргументы:
            feature_name: название признака
            value: новое значение
        """
        if feature_name in self.feature_stats:
            self.feature_stats[feature_name].update(value)

    def update_batch(self, features: dict[str, float]):
        """
        Обновление статистики для нескольких признаков сразу.

        Аргументы:
            features: словарь {название_признака: значение}
        """
        for name, value in features.items():
            self.update(name, value)

    def get_threshold(self, feature_name: str) -> float | None:
        """
        Получение динамического порога для признака.

        Аргументы:
            feature_name: название признака

        Возвращает:
            Порог или None если признак не отслеживается
        """
        if feature_name in self.feature_stats:
            return self.feature_stats[feature_name].get_threshold(k=self.k)
        return None

    def get_all_thresholds(self) -> dict[str, float]:
        """
        Получение всех динамических порогов.

        Возвращает:
            Словарь {название_признака: порог}
        """
        return {
            name: stats.get_threshold(k=self.k)
            for name, stats in self.feature_stats.items()
        }

    def is_anomaly(self, feature_name: str, value: float) -> bool:
        """
        Проверка, является ли значение аномальным (превышает порог).

        Аргументы:
            feature_name: название признака
            value: значение для проверки

        Возвращает:
            True если значение превышает динамический порог
        """
        threshold = self.get_threshold(feature_name)
        if threshold is None:
            return False
        return value > threshold

    def get_stats_summary(self) -> dict[str, dict[str, float]]:
        """
        Получение сводной статистики по всем признакам.

        Возвращает:
            Словарь {название_признака: {статистика}}
        """
        return {
            name: stats.get_stats()
            for name, stats in self.feature_stats.items()
        }

    def print_summary(self):
        """Вывод сводной статистики в консоль."""
        print("\n[ThresholdAdapter] Статистика порогов:")
        print("-" * 70)
        print(f"{'Признак':<30} {'Среднее':>12} {'Стд.откл.':>12} {'Порог (3σ)':>12}")
        print("-" * 70)
        for name, stats in self.feature_stats.items():
            s = stats.get_stats()
            print(f"{name:<30} {s['mean']:>12.4f} {s['std']:>12.4f} {s['threshold_3sigma']:>12.4f}")
        print()


# ======================================================================
