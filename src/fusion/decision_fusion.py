"""
Модуль Decision Fusion — слияние решений нескольких детекторов.

У нас есть три независимых источника информации:
1. Random Forest → P_RF (вероятность атаки, 0..1)
2. Isolation Forest → S_IF (оценка аномалии, 0..1)
3. Signature Engine → S_SIG (оценка сигнатур, 0..1)

Decision Fusion объединяет эти три сигнала в один итоговый Risk Score.

Формула:
    R = w_RF * P_RF + w_IF * S_IF + w_SIG * S_SIG

где w_RF + w_IF + w_SIG = 1.0

Итоговый Risk Score используется для принятия решения:
    R < 0.30 → Normal
    0.30 ≤ R < 0.70 → Suspicious
    R ≥ 0.70 → Attack
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# =============================================================================
# КЛАСС ДЛЯ ИТОГОВОГО РЕЗУЛЬТАТА
# =============================================================================

@dataclass
class FusionResult:
    """
    Результат Decision Fusion.

    Содержит итоговый Risk Score и решение системы.
    """
    # Итоговый Risk Score (0..1)
    risk_score: float

    # Решение системы: "Normal", "Suspicious", "Attack"
    decision: str

    # Вклад каждого детектора
    rf_contribution: float = 0.0
    if_contribution: float = 0.0
    sig_contribution: float = 0.0

    # Исходные значения от детекторов
    rf_probability: float = 0.0
    if_score: float = 0.0
    sig_score: float = 0.0

    # Дополнительная информация
    details: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# КЛАСС ДЛЯ DECISION FUSION
# =============================================================================

class DecisionFusion:
    """
    Слияние решений нескольких детекторов.

    Принимает выходы от Random Forest, Isolation Forest и Signature Engine,
    и вычисляет итоговый Risk Score.

    Пример использования:
        fusion = DecisionFusion(weight_rf=0.4, weight_if=0.3, weight_sig=0.3)
        result = fusion.fuse(rf_probability=0.9, if_score=0.8, sig_score=1.0)
    """

    def __init__(
        self,
        weight_rf: float = 0.4,
        weight_if: float = 0.3,
        weight_sig: float = 0.3,
        normal_threshold: float = 0.30,
        attack_threshold: float = 0.70,
    ):
        """
        Инициализация Decision Fusion.

        Аргументы:
            weight_rf: вес Random Forest (0..1)
            weight_if: вес Isolation Forest (0..1)
            weight_sig: вес Signature Engine (0..1)
            normal_threshold: порог ниже которого считаем трафик нормальным
            attack_threshold: порог выше которого считаем что это атака
        """
        # Проверяем, что веса в сумме дают 1.0
        total_weight = weight_rf + weight_if + weight_sig
        if not np.isclose(total_weight, 1.0):
            raise ValueError(
                f"Сумма весов должна быть равна 1.0, получено: {total_weight}"
            )

        self.weight_rf = weight_rf
        self.weight_if = weight_if
        self.weight_sig = weight_sig

        self.normal_threshold = normal_threshold
        self.attack_threshold = attack_threshold

    def fuse(
        self,
        rf_probability: float,
        if_score: float,
        sig_score: float,
    ) -> FusionResult:
        """
        Слияние решений детекторов.

        Аргументы:
            rf_probability: вероятность атаки от Random Forest (0..1)
            if_score: оценка аномалии от Isolation Forest (0..1)
            sig_score: оценка от Signature Engine (0..1)

        Возвращает:
            FusionResult с итоговым Risk Score и решением
        """
        # Вычисляем вклад каждого детектора
        rf_contribution = self.weight_rf * rf_probability
        if_contribution = self.weight_if * if_score
        sig_contribution = self.weight_sig * sig_score

        # Итоговый Risk Score
        risk_score = rf_contribution + if_contribution + sig_contribution

        # Ограничиваем диапазон [0, 1]
        risk_score = np.clip(risk_score, 0.0, 1.0)

        # Принимаем решение
        if risk_score < self.normal_threshold:
            decision = "Normal"
        elif risk_score < self.attack_threshold:
            decision = "Suspicious"
        else:
            decision = "Attack"

        return FusionResult(
            risk_score=float(risk_score),
            decision=decision,
            rf_contribution=rf_contribution,
            if_contribution=if_contribution,
            sig_contribution=sig_contribution,
            rf_probability=rf_probability,
            if_score=if_score,
            sig_score=sig_score,
            details={
                "weights": {
                    "rf": self.weight_rf,
                    "if": self.weight_if,
                    "sig": self.weight_sig,
                },
                "thresholds": {
                    "normal": self.normal_threshold,
                    "attack": self.attack_threshold,
                },
            }
        )

    def fuse_batch(
        self,
        rf_probabilities: np.ndarray,
        if_scores: np.ndarray,
        sig_scores: np.ndarray,
    ) -> list[FusionResult]:
        """
        Пакетное слияние решений (для нескольких окон сразу).

        Аргументы:
            rf_probabilities: массив вероятностей от RF (n_samples,)
            if_scores: массив score от IF (n_samples,)
            sig_scores: массив score от SIG (n_samples,)

        Возвращает:
            Список FusionResult
        """
        results = []
        for rf_p, if_s, sig_s in zip(rf_probabilities, if_scores, sig_scores, strict=False):
            result = self.fuse(
                rf_probability=float(rf_p),
                if_score=float(if_s),
                sig_score=float(sig_s),
            )
            results.append(result)
        return results

    def update_weights(self, weight_rf: float, weight_if: float, weight_sig: float):
        """
        Обновление весов (например, после оптимизации на validation set).

        Аргументы:
            weight_rf: новый вес Random Forest
            weight_if: новый вес Isolation Forest
            weight_sig: новый вес Signature Engine
        """
        total_weight = weight_rf + weight_if + weight_sig
        if not np.isclose(total_weight, 1.0):
            raise ValueError(f"Сумма весов должна быть равна 1.0, получено: {total_weight}")

        self.weight_rf = weight_rf
        self.weight_if = weight_if
        self.weight_sig = weight_sig

        print(f"[DecisionFusion] Веса обновлены: RF={weight_rf}, IF={weight_if}, SIG={weight_sig}")

    def update_thresholds(self, normal_threshold: float, attack_threshold: float):
        """
        Обновление порогов классификации.

        Аргументы:
            normal_threshold: новый порог для Normal
            attack_threshold: новый порог для Attack
        """
        self.normal_threshold = normal_threshold
        self.attack_threshold = attack_threshold

        print(
            f"[DecisionFusion] Пороги обновлены: Normal<{normal_threshold}, "
            f"Attack>={attack_threshold}"
        )


# ======================================================================
