"""
Модуль Local Outlier Factor (LOF) для сравнительного анализа.

LOF — это алгоритм UNSUPERVISED anomaly detection,
который сравнивает "плотность" точки с плотностью её соседей.

Идея:
- Для каждого объекта вычисляется локальная плотность
- Если плотность объекта сильно ниже плотности его соседей,
  то объект считается аномалией (outlier)

ВАЖНО: В основной системе используется Random Forest + Isolation Forest.
LOF используется ТОЛЬКО для сравнительного эксперимента.

LOF требует масштабирования признаков (как и One-Class SVM).
"""

from __future__ import annotations

import numpy as np


class LOFDetector:
    """
    Детектор аномалий на основе Local Outlier Factor.

    Используется для сравнительного эксперимента.
    Обучается только на нормальных данных.

    Пример использования:
        detector = LOFDetector(n_neighbors=20, contamination=0.05)
        detector.fit(X_normal)
        score = detector.anomaly_score(X_new)
    """

    def __init__(
        self,
        n_neighbors: int = 20,
        contamination: float = 0.05,
    ):
        """
        Инициализация детектора.

        Аргументы:
            n_neighbors: количество соседей для вычисления плотности
            contamination: ожидаемая доля выбросов (0..1)
        """
        self.n_neighbors = n_neighbors
        self.contamination = contamination

        # Сама модель
        self.model = None

        # Масштабировщик (критически важен для LOF)
        self.scaler = None

        # Флаг: обучена ли модель
        self.is_fitted = False

    def fit(self, X: np.ndarray):
        """
        Обучение LOF на нормальном трафике.

        ВАЖНО: Обучаемся ТОЛЬКО на нормальных данных!
        Также масштабируем данные перед обучением.

        Аргументы:
            X: массив признаков нормального трафика формы (n_samples, n_features)
        """
        from sklearn.neighbors import LocalOutlierFactor

        from src.preprocessing.scaler import StandardScaler

        X = np.asarray(X, dtype=np.float64)

        # Масштабирование данных
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Создаём и обучаем модель
        # novelty=True позволяет использовать predict() для новых данных
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True,
            n_jobs=-1,
        )

        self.model.fit(X_scaled)
        self.is_fitted = True

        print("[LOF] Обучение завершено")
        print(f"[LOF] Обучающих образцов (только нормальные): {X.shape[0]}")
        print(
            f"[LOF] Параметры: n_neighbors={self.n_neighbors}, "
            f"contamination={self.contamination}"
        )

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Вычисление расстояния до границы решения.

        Положительные значения = нормальные
        Отрицательные значения = аномальные

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив расстояний
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена")

        X = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler.transform(X)

        return self.model.decision_function(X_scaled)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Вычисление нормализованного score аномалии в диапазоне [0, 1].

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив score в диапазоне [0, 1]:
            - Близко к 0: нормальный трафик
            - Близко к 1: аномальный трафик
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена")

        X = np.asarray(X, dtype=np.float64)

        # Получаем расстояние до границы
        raw_score = self.decision_function(X)

        # Нормализуем в [0, 1]
        min_score = float(np.min(raw_score))
        max_score = float(np.max(raw_score))

        score_range = max_score - min_score
        if score_range == 0:
            score_range = 1.0

        # Нормализуем и инвертируем
        normalized = (raw_score - min_score) / score_range
        anomaly_scores = 1.0 - normalized

        return np.clip(anomaly_scores, 0.0, 1.0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание: аномалия (1) или норма (0).

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив: 0 = нормально, 1 = аномалия
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена")

        X = np.asarray(X, dtype=np.float64)
        X_scaled = self.scaler.transform(X)

        # LOF возвращает 1 для нормальных и -1 для аномалий
        predictions = self.model.predict(X_scaled)
        return np.where(predictions == -1, 1, 0)


# =============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ/ЗАГРУЗКИ МОДЕЛИ
# =============================================================================

def save_model(detector: LOFDetector, filepath: str):
    """Сохранение обученной модели в файл."""
    import joblib
    joblib.dump(detector, filepath)
    print(f"[LOF] Модель сохранена: {filepath}")


def load_model(filepath: str) -> LOFDetector:
    """Загрузка модели из файла."""
    import joblib
    detector = joblib.load(filepath)
    print(f"[LOF] Модель загружена: {filepath}")
    return detector


# ======================================================================
