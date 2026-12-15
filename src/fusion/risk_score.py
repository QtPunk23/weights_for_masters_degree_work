"""
Модуль вычисления итогового Risk Score.

Risk Score — это итоговая оценка уровня риска для каждого временного окна.
Он объединяет выходы всех детекторов и используется для принятия решения.

Диапазон Risk Score: [0, 1]
    0.0 — полностью нормальный трафик
    1.0 — точно атака

Классификация:
    R < 0.30 → Normal (нормальный трафик)
    0.30 ≤ R < 0.70 → Suspicious (подозрительный, требует внимания)
    R ≥ 0.70 → Attack (атака)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# =============================================================================
# КЛАСС ДЛЯ ИТОГОВОГО СОБЫТИЯ ОБНАРУЖЕНИЯ
# =============================================================================

@dataclass
class DetectionEvent:
    """
    Событие обнаружения — полная информация об одном временном окне.

    Используется для логирования, анализа и передачи в Adaptive Module.
    """
    # Метка времени начала окна
    timestamp: float

    # Исходный вектор признаков (для анализа)
    features: list[float] = field(default_factory=list)

    # Решение системы
    prediction: str = "Normal"  # "Normal", "Suspicious", "Attack"

    # Итоговый Risk Score
    risk_score: float = 0.0

    # Выходы отдельных детекторов
    rf_probability: float = 0.0
    isolation_score: float = 0.0
    signature_match: bool = False
    signature_score: float = 0.0

    # Сработавшие правила
    matched_rules: list[str] = field(default_factory=list)

    # Флаги для Adaptive Module
    is_anomaly: bool = False           # Это аномалия?
    is_unknown_anomaly: bool = False   # Это неизвестная аномалия? (нет сигнатуры, но высокий IF)
    adaptation_candidate: bool = False  # Кандидат для генерации новой сигнатуры?

    # Дополнительная информация
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Сериализация в словарь (для сохранения в JSON)."""
        return {
            "timestamp": self.timestamp,
            "prediction": self.prediction,
            "risk_score": self.risk_score,
            "rf_probability": self.rf_probability,
            "isolation_score": self.isolation_score,
            "signature_match": self.signature_match,
            "signature_score": self.signature_score,
            "matched_rules": self.matched_rules,
            "is_anomaly": self.is_anomaly,
            "is_unknown_anomaly": self.is_unknown_anomaly,
            "adaptation_candidate": self.adaptation_candidate,
            "metadata": self.metadata,
        }

    def to_json(self) -> str:
        """Сериализация в JSON-строку."""
        import json
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


# =============================================================================
# КЛАСС ДЛЯ ВЫЧИСЛЕНИЯ RISK SCORE
# =============================================================================

class RiskScoreCalculator:
    """
    Вычисление итогового Risk Score на основе выходов детекторов.

    Этот класс является обёрткой над Decision Fusion, которая добавляет:
    - Классификацию (Normal/Suspicious/Attack)
    - Формирование DetectionEvent
    - Логику для Adaptive Module
    """

    def __init__(
        self,
        normal_threshold: float = 0.30,
        attack_threshold: float = 0.70,
        unknown_anomaly_threshold: float = 0.80,
    ):
        """
        Инициализация калькулятора.

        Аргументы:
            normal_threshold: порог для Normal
            attack_threshold: порог для Attack
            unknown_anomaly_threshold: порог для определения неизвестной аномалии
                                   (используется когда сигнатуры нет, но IF высокий)
        """
        self.normal_threshold = normal_threshold
        self.attack_threshold = attack_threshold
        self.unknown_anomaly_threshold = unknown_anomaly_threshold

    def calculate(
        self,
        timestamp: float,
        features: list[float],
        rf_probability: float,
        if_score: float,
        sig_score: float,
        matched_rules: list[str] = None,
    ) -> DetectionEvent:
        """
        Вычисление Risk Score и формирование события обнаружения.

        Аргументы:
            timestamp: метка времени окна
            features: вектор признаков
            rf_probability: вероятность атаки от RF
            if_score: оценка аномалии от IF
            sig_score: оценка от сигнатурного движка
            matched_rules: список сработавших правил

        Возвращает:
            DetectionEvent с полной информацией
        """
        if matched_rules is None:
            matched_rules = []

        # Вычисляем итоговый Risk Score
        # (здесь используются те же веса, что и в DecisionFusion)
        risk_score = 0.4 * rf_probability + 0.3 * if_score + 0.3 * sig_score
        risk_score = float(np.clip(risk_score, 0.0, 1.0))

        # Классифицируем
        if risk_score < self.normal_threshold:
            prediction = "Normal"
        elif risk_score < self.attack_threshold:
            prediction = "Suspicious"
        else:
            prediction = "Attack"

        # Определяем флаги для Adaptive Module
        is_anomaly = prediction in ("Suspicious", "Attack")

        # Неизвестная аномалия: нет сигнатуры, но IF высокий
        # Это самый интересный случай для адаптации
        is_unknown_anomaly = (
            len(matched_rules) == 0 and
            if_score >= self.unknown_anomaly_threshold
        )

        # Кандидат для генерации новой сигнатуры
        adaptation_candidate = is_unknown_anomaly

        return DetectionEvent(
            timestamp=timestamp,
            features=features,
            prediction=prediction,
            risk_score=risk_score,
            rf_probability=rf_probability,
            isolation_score=if_score,
            signature_match=len(matched_rules) > 0,
            signature_score=sig_score,
            matched_rules=matched_rules,
            is_anomaly=is_anomaly,
            is_unknown_anomaly=is_unknown_anomaly,
            adaptation_candidate=adaptation_candidate,
        )

    def calculate_batch(
        self,
        timestamps: list[float],
        features_list: list[list[float]],
        rf_probabilities: list[float],
        if_scores: list[float],
        sig_scores: list[float],
        matched_rules_list: list[list[str]] = None,
    ) -> list[DetectionEvent]:
        """
        Пакетное вычисление Risk Score (для нескольких окон).

        Аргументы:
            timestamps: список меток времени
            features_list: список векторов признаков
            rf_probabilities: список вероятностей от RF
            if_scores: список score от IF
            sig_scores: список score от SIG
            matched_rules_list: список списков сработавших правил

        Возвращает:
            Список DetectionEvent
        """
        if matched_rules_list is None:
            matched_rules_list = [[] for _ in range(len(timestamps))]

        events = []
        for i in range(len(timestamps)):
            event = self.calculate(
                timestamp=timestamps[i],
                features=features_list[i],
                rf_probability=rf_probabilities[i],
                if_score=if_scores[i],
                sig_score=sig_scores[i],
                matched_rules=matched_rules_list[i],
            )
            events.append(event)

        return events


# ======================================================================
