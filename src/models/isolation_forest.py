"""
Модуль Isolation Forest для обнаружения аномалий.

Isolation Forest — это алгоритм UNSUPERVISED anomaly detection.
В отличие от Random Forest, он обучается ТОЛЬКО на нормальном трафике
и находит объекты, которые сильно отличаются от нормальных.

Идея алгоритма:
- Аномалии — это "редкие" и "отличные" объекты
- Они быстрее "изолируются" (отделяются) от остальных в дереве разбиений
- Чем короче путь до изоляции объекта, тем более аномальным он считается

В нашей системе Isolation Forest нужен для обнаружения НЕИЗВЕСТНЫХ атак:
если Random Forest не уверен (обучен только на известных атаках),
Isolation Forest может сказать "это очень необычно" даже для новых типов атак.
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# КЛАСС ДЛЯ ОБУЧЕННОЙ МОДЕЛИ ISOLATION FOREST
# =============================================================================

class IsolationForestDetector:
    """
    Детектор аномалий на основе Isolation Forest.

    Обучается ТОЛЬКО на нормальном трафике (без атак).
    Для новых данных вычисляет anomaly score в диапазоне [0, 1].

    Пример использования:
        detector = IsolationForestDetector(n_estimators=100, contamination=0.05)
        detector.fit(X_normal)  # Обучаемся только на нормальных данных!
        score = detector.anomaly_score(X_new)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        contamination: float = 0.05,
        random_state: int = 42,
    ):
        """
        Инициализация детектора.

        Аргументы:
            n_estimators: количество деревьев
            contamination: ожидаемая доля выбросов (0..1)
                          Это примерная доля атак в данных (для калибровки)
            random_state: seed для воспроизводимости
        """
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state

        # Сама модель
        self.model = None

        # Флаг: обучена ли модель
        self.is_fitted = False

        # Сдвиг для нормализации score в [0, 1]
        self.score_shift = 0.0
        self.score_scale = 1.0

    def fit(self, X: np.ndarray):
        """
        Обучение Isolation Forest на нормальном трафике.

        ВАЖНО: Обучаемся ТОЛЬКО на нормальных данных (без атак)!

        Аргументы:
            X: массив признаков нормального трафика формы (n_samples, n_features)
        """
        from sklearn.ensemble import IsolationForest

        X = np.asarray(X, dtype=np.float64)

        # Создаём и обучаем модель
        self.model = IsolationForest(
            n_estimators=self.n_estimators,
            contamination=self.contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )

        self.model.fit(X)
        self.is_fitted = True

        # Вычисляем параметры нормализации score
        # decision_function возвращает отрицательные значения для аномалий
        # и положительные для нормальных объектов
        scores = self.model.decision_function(X)

        # Сдвигаем и масштабируем, чтобы получить значения в [0, 1]
        # где 1 = очень аномально, 0 = нормально
        self.score_shift = float(np.max(scores))  # Нормализуем максимум до 1.0
        self.score_scale = float(np.max(scores) - np.min(scores))

        if self.score_scale == 0:
            self.score_scale = 1.0  # Защита от деления на ноль

        print(f"[Isolation Forest] Обучение завершено: {self.n_estimators} деревьев")
        print(f"[Isolation Forest] Обучающих образцов (только нормальные): {X.shape[0]}")
        print(f"[Isolation Forest] Параметр contamination: {self.contamination}")

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Вычисление исходного score аномалии.

        Возвращает отрицательные значения для аномалий
        и положительные для нормальных объектов.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив score (положительные = нормальные, отрицательные = аномальные)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")

        X = np.asarray(X, dtype=np.float64)
        return self.model.decision_function(X)

    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Вычисление нормализованного score аномалии в диапазоне [0, 1].

        Это значение используется в Decision Fusion как S_IF.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив score в диапазоне [0, 1]:
            - Близко к 0: нормальный трафик
            - Близко к 1: аномальный трафик (возможно атака)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")

        X = np.asarray(X, dtype=np.float64)

        # Получаем исходный score
        raw_score = self.decision_function(X)

        # Нормализуем в [0, 1]
        # Инвертируем: чем выше raw_score (положительный), тем БОЛЬШЕ похоже на нормальное
        # Значит аномальный score = 1 - normalized(raw_score)
        normalized = (raw_score - self.score_shift) / self.score_scale

        # Инвертируем, чтобы 1 = аномалия, 0 = нормально
        anomaly_scores = 1.0 - normalized

        # Ограничиваем диапазон [0, 1]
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
        return self.model.predict(X)

    def get_params(self) -> dict:
        """
        Получение параметров модели (для логирования/сохранения).

        Возвращает:
            Словарь с параметрами
        """
        return {
            "n_estimators": self.n_estimators,
            "contamination": self.contamination,
            "random_state": self.random_state,
            "is_fitted": self.is_fitted,
            "score_shift": self.score_shift,
            "score_scale": self.score_scale,
        }


# =============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ/ЗАГРУЗКИ МОДЕЛИ
# =============================================================================

def save_model(detector: IsolationForestDetector, filepath: str):
    """
    Сохранение обученной модели в файл.

    Аргументы:
        detector: обученный IsolationForestDetector
        filepath: путь к файлу (.joblib)
    """
    import joblib
    joblib.dump(detector, filepath)
    print(f"[Isolation Forest] Модель сохранена: {filepath}")


def load_model(filepath: str) -> IsolationForestDetector:
    """
    Загрузка модели из файла.

    Аргументы:
        filepath: путь к файлу (.joblib)

    Возвращает:
        Загруженный IsolationForestDetector
    """
    import joblib
    detector = joblib.load(filepath)
    print(f"[Isolation Forest] Модель загружена: {filepath}")
    return detector


# ======================================================================
