"""
Модуль оценки системы (Evaluation).

Здесь происходит полная оценка качества системы обнаружения атак:
- Загрузка обученных моделей
- Прогон тестовых данных через все детекторы
- Слияние решений
- Вычисление метрик качества
- Сравнение разных конфигураций системы

Также здесь реализованы три варианта обучения (для экспериментального раздела):
- Вариант A: обучение только на публичном dataset
- Вариант B: обучение только на собственной лаборатории
- Вариант C: обучение на комбинации публичного + собственного
"""

from __future__ import annotations

import numpy as np

from src.evaluation.metrics import QualityMetrics, calculate_metrics, print_metrics
from src.fusion.decision_fusion import DecisionFusion
from src.fusion.risk_score import DetectionEvent, RiskScoreCalculator
from src.models.isolation_forest import IsolationForestDetector
from src.models.random_forest import RandomForestDetector
from src.signatures.engine import SignatureEngine

# =============================================================================
# КЛАСС ДЛЯ ОЦЕНКИ СИСТЕМЫ
# =============================================================================

class SystemEvaluator:
    """
    Оценщик качества системы обнаружения атак.

    Координирует работу всех компонентов и вычисляет итоговые метрики.

    Пример использования:
        evaluator = SystemEvaluator()
        evaluator.load_models()
        results = evaluator.evaluate(X_test, y_test)
    """

    def __init__(
        self,
        rf_detector: RandomForestDetector | None = None,
        if_detector: IsolationForestDetector | None = None,
        sig_engine: SignatureEngine | None = None,
        fusion: DecisionFusion | None = None,
        risk_calculator: RiskScoreCalculator | None = None,
    ):
        """
        Инициализация оценщика.

        Аргументы:
            rf_detector: обученный Random Forest
            if_detector: обученный Isolation Forest
            sig_engine: сигнатурный движок
            fusion: модуль Decision Fusion
            risk_calculator: калькулятор Risk Score
        """
        self.rf_detector = rf_detector
        self.if_detector = if_detector
        self.sig_engine = sig_engine
        self.fusion = fusion or DecisionFusion()
        self.risk_calculator = risk_calculator or RiskScoreCalculator()

        # Результаты оценки
        self.last_events: list[DetectionEvent] = []
        self.last_metrics: QualityMetrics | None = None

    def evaluate(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> QualityMetrics:
        """
        Полная оценка системы на тестовых данных.

        Аргументы:
            X_test: тестовые признаки (n_samples, n_features)
            y_test: истинные метки (0 = Normal, 1 = Attack)
            feature_names: названия признаков

        Возвращает:
            QualityMetrics с метриками качества
        """
        print(f"\n[Evaluation] Начало оценки на {len(X_test)} образцах...")

        # Получаем выходы от всех детекторов
        rf_probs = self._get_rf_scores(X_test)
        if_scores = self._get_if_scores(X_test)
        sig_scores = self._get_sig_scores(X_test, feature_names)

        # Слияние решений
        risk_scores = []
        predictions = []
        events = []

        for i in range(len(X_test)):
            # Слияние
            fusion_result = self.fusion.fuse(
                rf_probability=rf_probs[i],
                if_score=if_scores[i],
                sig_score=sig_scores[i],
            )

            risk_scores.append(fusion_result.risk_score)
            predictions.append(1 if fusion_result.decision == "Attack" else 0)

            # Формируем событие
            event = DetectionEvent(
                timestamp=float(i),
                features=X_test[i].tolist(),
                prediction=fusion_result.decision,
                risk_score=fusion_result.risk_score,
                rf_probability=rf_probs[i],
                isolation_score=if_scores[i],
                signature_score=sig_scores[i],
                matched_rules=[],
            )
            events.append(event)

        # Вычисляем метрики
        y_pred = np.array(predictions)
        metrics = calculate_metrics(y_test, y_pred)

        # Сохраняем результаты
        self.last_events = events
        self.last_metrics = metrics

        # Выводим метрики
        print_metrics(metrics, "Итоговые метрики системы")

        return metrics

    def _get_rf_scores(self, X: np.ndarray) -> np.ndarray:
        """Получение выходов от Random Forest."""
        if self.rf_detector is None:
            return np.zeros(len(X))
        return self.rf_detector.predict_proba(X)

    def _get_if_scores(self, X: np.ndarray) -> np.ndarray:
        """Получение выходов от Isolation Forest."""
        if self.if_detector is None:
            return np.zeros(len(X))
        return self.if_detector.anomaly_score(X)

    def _get_sig_scores(
        self,
        X: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> np.ndarray:
        """Получение выходов от сигнатурного движка."""
        if self.sig_engine is None:
            return np.zeros(len(X))

        scores = []
        for features in X:
            result = self.sig_engine.check(features.tolist(), feature_names)
            scores.append(result.signature_score)
        return np.array(scores)

    def evaluate_individual_detectors(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> dict[str, QualityMetrics]:
        """
        Оценка каждого детектора отдельно (для сравнения).

        Аргументы:
            X_test: тестовые признаки
            y_test: истинные метки
            feature_names: названия признаков

        Возвращает:
            Словарь {название_детектора: QualityMetrics}
        """
        results = {}

        # Оценка Random Forest
        if self.rf_detector is not None:
            rf_preds = self.rf_detector.predict(X_test)
            results["Random Forest"] = calculate_metrics(y_test, rf_preds)

        # Оценка Isolation Forest (порог 0.5)
        if self.if_detector is not None:
            if_scores = self.if_detector.anomaly_score(X_test)
            if_preds = (if_scores >= 0.5).astype(int)
            results["Isolation Forest"] = calculate_metrics(y_test, if_preds)

        # Оценка сигнатурного движка (порог 0.5)
        if self.sig_engine is not None:
            sig_scores = self._get_sig_scores(X_test, feature_names)
            sig_preds = (sig_scores >= 0.5).astype(int)
            results["Signature Engine"] = calculate_metrics(y_test, sig_preds)

        return results

    def compare_configurations(
        self,
        X_test: np.ndarray,
        y_test: np.ndarray,
        feature_names: list[str] | None = None,
    ) -> dict[str, QualityMetrics]:
        """
        Сравнение разных конфигураций системы:
        - Только Random Forest
        - Random Forest + Isolation Forest
        - Random Forest + Isolation Forest + Signature Engine (полная система)

        Аргументы:
            X_test: тестовые признаки
            y_test: истинные метки
            feature_names: названия признаков

        Возвращает:
            Словарь {конфигурация: QualityMetrics}
        """
        results = {}

        rf_probs = self._get_rf_scores(X_test)
        if_scores = self._get_if_scores(X_test)
        sig_scores = self._get_sig_scores(X_test, feature_names)

        # Конфигурация 1: Только RF
        fusion1 = DecisionFusion(weight_rf=1.0, weight_if=0.0, weight_sig=0.0)
        preds1 = []
        for i in range(len(X_test)):
            r = fusion1.fuse(rf_probs[i], if_scores[i], sig_scores[i])
            preds1.append(1 if r.decision == "Attack" else 0)
        results["Только Random Forest"] = calculate_metrics(y_test, np.array(preds1))

        # Конфигурация 2: RF + IF
        fusion2 = DecisionFusion(weight_rf=0.5, weight_if=0.5, weight_sig=0.0)
        preds2 = []
        for i in range(len(X_test)):
            r = fusion2.fuse(rf_probs[i], if_scores[i], sig_scores[i])
            preds2.append(1 if r.decision == "Attack" else 0)
        results["Random Forest + Isolation Forest"] = calculate_metrics(y_test, np.array(preds2))

        # Конфигурация 3: Полная система
        preds3 = []
        for i in range(len(X_test)):
            r = self.fusion.fuse(rf_probs[i], if_scores[i], sig_scores[i])
            preds3.append(1 if r.decision == "Attack" else 0)
        results["Полная система (RF+IF+SIG)"] = calculate_metrics(y_test, np.array(preds3))

        return results


# ======================================================================
