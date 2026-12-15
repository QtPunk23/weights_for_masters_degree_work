"""
Модуль метрик качества (Metrics).

Для оценки качества системы обнаружения атак используются стандартные метрики:

1. Precision (Точность) — доля правильно обнаруженных атак среди всех обнаруженных
2. Recall (Полнота) — доля обнаруженных атак среди всех реальных атак
3. F1-Score — гармоническое среднее Precision и Recall
4. False Positive Rate (FPR) — доля ложных срабатываний
5. Detection Time — время обнаружения атаки

Формулы:
    TP = True Positives (правильно обнаруженные атаки)
    FP = False Positives (ложные срабатывания)
    TN = True Negatives (правильно пропущенный нормальный трафик)
    FN = False Negatives (пропущенные атаки)

    Precision = TP / (TP + FP)
    Recall = TP / (TP + FN)
    F1 = 2 * (Precision * Recall) / (Precision + Recall)
    FPR = FP / (FP + TN)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# =============================================================================
# КЛАСС ДЛЯ МЕТРИК КАЧЕСТВА
# =============================================================================

@dataclass
class QualityMetrics:
    """
    Метрики качества системы обнаружения.
    """
    # Количество образцов
    total_samples: int = 0

    # Матрица ошибок
    true_positives: int = 0   # TP: атака обнаружена правильно
    false_positives: int = 0  # FP: нормальный трафик помечен как атака
    true_negatives: int = 0   # TN: нормальный трафик пропущен правильно
    false_negatives: int = 0  # FN: атака пропущена

    # Метрики
    precision: float = 0.0
    recall: float = 0.0
    f1_score: float = 0.0
    fpr: float = 0.0  # False Positive Rate

    # Accuracy (общая точность)
    accuracy: float = 0.0

    # Дополнительные метрики
    specificity: float = 0.0  # True Negative Rate
    balanced_accuracy: float = 0.0

    def to_dict(self) -> dict[str, float]:
        """Сериализация в словарь (для сохранения в JSON)."""
        return {
            "total_samples": self.total_samples,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "true_negatives": self.true_negatives,
            "false_negatives": self.false_negatives,
            "precision": self.precision,
            "recall": self.recall,
            "f1_score": self.f1_score,
            "fpr": self.fpr,
            "accuracy": self.accuracy,
            "specificity": self.specificity,
            "balanced_accuracy": self.balanced_accuracy,
        }


# =============================================================================
# ФУНКЦИЯ ДЛЯ ВЫЧИСЛЕНИЯ МЕТРИК
# =============================================================================

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> QualityMetrics:
    """
    Вычисление метрик качества.

    Аргументы:
        y_true: истинные метки (0 = Normal, 1 = Attack)
        y_pred: предсказанные метки (0 = Normal, 1 = Attack)

    Возвращает:
        QualityMetrics с вычисленными метриками
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    y_pred = np.asarray(y_pred, dtype=np.int32)

    # Вычисляем матрицу ошибок
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))

    # Вычисляем метрики
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    accuracy = (tp + tn) / len(y_true) if len(y_true) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    balanced_accuracy = (recall + specificity) / 2

    return QualityMetrics(
        total_samples=len(y_true),
        true_positives=tp,
        false_positives=fp,
        true_negatives=tn,
        false_negatives=fn,
        precision=precision,
        recall=recall,
        f1_score=f1_score,
        fpr=fpr,
        accuracy=accuracy,
        specificity=specificity,
        balanced_accuracy=balanced_accuracy,
    )


# =============================================================================
# ФУНКЦИЯ ДЛЯ ВЫВОДА МЕТРИК
# =============================================================================

def print_metrics(metrics: QualityMetrics, title: str = "Метрики качества"):
    """
    Красивый вывод метрик в консоль.

    Аргументы:
        metrics: метрики для вывода
        title: заголовок
    """
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")
    print(f"  Всего образцов:      {metrics.total_samples:>8}")
    print(f"  True Positives (TP): {metrics.true_positives:>8}")
    print(f"  False Positives (FP):{metrics.false_positives:>8}")
    print(f"  True Negatives (TN): {metrics.true_negatives:>8}")
    print(f"  False Negatives (FN):{metrics.false_negatives:>8}")
    print(f"{'-'*60}")
    print(f"  Precision:           {metrics.precision:>8.4f}")
    print(f"  Recall:              {metrics.recall:>8.4f}")
    print(f"  F1-Score:            {metrics.f1_score:>8.4f}")
    print(f"  FPR:                 {metrics.fpr:>8.4f}")
    print(f"  Accuracy:            {metrics.accuracy:>8.4f}")
    print(f"{'='*60}\n")


# =============================================================================
# ФУНКЦИЯ ДЛЯ СРАВНЕНИЯ МОДЕЛЕЙ
# =============================================================================

def compare_models(results: dict[str, QualityMetrics]) -> str:
    """
    Сравнение нескольких моделей по метрикам.

    Аргументы:
        results: словарь {название_модели: QualityMetrics}

    Возвращает:
        Строка с таблицей сравнения
    """
    header = f"{'Модель':<25} {'Precision':>10} {'Recall':>10} {'F1':>10} {'FPR':>10}"
    lines = [
        "=" * 70,
        "  Сравнение моделей",
        "=" * 70,
        header,
        "-" * 70,
    ]

    for name, metrics in results.items():
        lines.append(
            f"{name:<25} {metrics.precision:>10.4f} {metrics.recall:>10.4f} "
            f"{metrics.f1_score:>10.4f} {metrics.fpr:>10.4f}"
        )

    lines.append("=" * 70)
    return "\n".join(lines)


# ======================================================================
