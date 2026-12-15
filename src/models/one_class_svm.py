"""
Модуль One-Class SVM для сравнительного анализа.

One-Class SVM — это алгоритм UNSUPERVISED anomaly detection,
который строит границу вокруг нормальных данных.

ВАЖНО: В основной системе используется Random Forest + Isolation Forest.
One-Class SVM используется ТОЛЬКО для сравнительного эксперимента
чтобы показать что наша архитектура работает лучше (или не хуже).

Идея алгоритма:
- Обучается только на нормальных данных
- Строит гиперсферу (или другую поверхность) вокруг нормальных данных
- Точки за пределами поверхности считаются аномалиями

Для One-Class SVM КРИТИЧЕСКИ важно масштабирование признаков,
поэтому мы используем StandardScaler перед обучением.
"""

from __future__ import annotations

import numpy as np


class OneClassSVMDetector:
    """
    Детектор аномалий на основе One-Class SVM.

    Используется для сравнительного эксперимента.
    Обучается только на нормальных данных.

    Пример использования:
        detector = OneClassSVMDetector(nu=0.05, gamma=0.1)
        detector.fit(X_normal)
        score = detector.anomaly_score(X_new)
    """

    def __init__(
        self,
        nu: float = 0.05,
        kernel: str = "rbf",
        gamma: float = 0.1,
    ):
        """
        Инициализация детектора.

        Аргументы:
            nu: параметр, контролирующий долю выбросов (0..1)
                Меньшее значение = строже граница (меньше ложных срабатываний,
                но больше пропущенных атак)
            kernel: тип ядра ("rbf", "linear", "poly")
            gamma: коэффициент gamma для RBF-ядра
                   Большее значение = более сложная граница (риск переобучения)
        """
        self.nu = nu
        self.kernel = kernel
        self.gamma = gamma

        # Сама модель
        self.model = None

        # Масштабировщик (критически важен для SVM)
        self.scaler = None

        # Флаг: обучена ли модель
        self.is_fitted = False

    def fit(self, X: np.ndarray):
        """
        Обучение One-Class SVM на нормальном трафике.

        ВАЖНО: Обучаемся ТОЛЬКО на нормальных данных!
        Также масштабируем данные перед обучением (обязательно для SVM).

        Аргументы:
            X: массив признаков нормального трафика формы (n_samples, n_features)
        """
        from sklearn.svm import OneClassSVM

        from src.preprocessing.scaler import StandardScaler

        X = np.asarray(X, dtype=np.float64)

        # Масштабирование данных (КРИТИЧЕСКИ важно для SVM)
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)

        # Создаём и обучаем модель
        self.model = OneClassSVM(
            nu=self.nu,
            kernel=self.kernel,
            gamma=self.gamma,
        )

        self.model.fit(X_scaled)
        self.is_fitted = True

        print("[One-Class SVM] Обучение завершено")
        print(f"[One-Class SVM] Обучающих образцов (только нормальные): {X.shape[0]}")
        print(f"[One-Class SVM] Параметры: nu={self.nu}, kernel={self.kernel}, gamma={self.gamma}")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Вычисление расстояния до границы решения.

        Положительные значения = внутри границы (нормальные)
        Отрицательные значения = за границей (аномальные)

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив расстояний
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена")

        X = np.asarray(X, dtype=np.float64)

        # Масштабируем данные тем же масштабировщиком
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
        # Чем более отрицательный score, тем более аномалия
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

        # One-Class SVM возвращает 1 для нормальных и -1 для аномалий
        # Преобразуем: -1 → 1 (аномалия), 1 → 0 (нормально)
        predictions = self.model.predict(X_scaled)
        return np.where(predictions == -1, 1, 0)


# =============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ/ЗАГРУЗКИ МОДЕЛИ
# =============================================================================

def save_model(detector: OneClassSVMDetector, filepath: str):
    """Сохранение обученной модели в файл."""
    import joblib
    joblib.dump(detector, filepath)
    print(f"[One-Class SVM] Модель сохранена: {filepath}")


def load_model(filepath: str) -> OneClassSVMDetector:
    """Загрузка модели из файла."""
    import joblib
    detector = joblib.load(filepath)
    print(f"[One-Class SVM] Модель загружена: {filepath}")
    return detector


# ======================================================================
