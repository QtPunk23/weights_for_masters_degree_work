"""
Модуль предобработки данных (Preprocessing).

Здесь происходит нормализация признаков перед подачей в ML-модели.
Разные модели требуют разной предобработки:

- Random Forest: обычно не требует масштабирования (работает с исходными значениями)
- Isolation Forest: лучше работает с нормализованными данными
- One-Class SVM: критически важно масштабирование (иначе доминируют признаки с большими значениями)
- LOF: тоже чувствителен к масштабу

Поэтому мы создаём отдельные pipeline для каждого типа модели.
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# БАЗОВЫЙ КЛАСС ДЛЯ МАСШТАБИРОВАНИЯ
# =============================================================================

class BaseScaler:
    """
    Базовый класс для всех масштабировщиков.

    Определяет интерфейс: fit (обучение на данных) и transform (преобразование).
    """

    def fit(self, X: np.ndarray):
        """
        Обучение масштабировщика на данных.

        Вычисляет параметры (среднее, стандартное отклонение и т.д.)
        на обучающей выборке.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)
        """
        raise NotImplementedError("Метод fit должен быть реализован в подклассе")

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Преобразование данных с использованием вычисленных параметров.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Масштабированный массив той же формы
        """
        raise NotImplementedError("Метод transform должен быть реализован в подклассе")

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """
        Комбинация fit + transform для удобства.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Масштабированный массив
        """
        self.fit(X)
        return self.transform(X)


# =============================================================================
# STANDART SCALER (Z-НОРМАЛИЗАЦИЯ)
# =============================================================================

class StandardScaler(BaseScaler):
    """
    Стандартная нормализация (z-score normalization).

    Формула: x' = (x - mean) / std

    После преобразования данные имеют:
    - Среднее значение = 0
    - Стандартное отклонение = 1

    Используется для: One-Class SVM, LOF
    """

    def __init__(self):
        self.mean_ = None      # Средние значения для каждого признака
        self.std_ = None       # Стандартные отклонения для каждого признака
        self.fitted = False    # Флаг: обучен ли масштабировщик

    def fit(self, X: np.ndarray):
        """
        Вычисление среднего и стандартного отклонения для каждого признака.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)
        """
        X = np.asarray(X, dtype=np.float64)

        # Среднее по каждому признаку (axis=0 — по столбцам)
        self.mean_ = np.mean(X, axis=0)

        # Стандартное отклонение по каждому признаку
        self.std_ = np.std(X, axis=0)

        # Защита от деления на ноль: если std == 0, заменяем на 1
        self.std_ = np.where(self.std_ == 0, 1.0, self.std_)

        self.fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Z-нормализация данных.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Нормализованный массив
        """
        if not self.fitted:
            raise RuntimeError("Масштабировщик не обучен. Сначала вызовите fit()")

        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean_) / self.std_

    def inverse_transform(self, X_scaled: np.ndarray) -> np.ndarray:
        """
        Обратное преобразование (из нормализованных данных обратно в исходные).

        Аргументы:
            X_scaled: нормализованный массив

        Возвращает:
            Исходные значения
        """
        if not self.fitted:
            raise RuntimeError("Масштабировщик не обучен")

        X_scaled = np.asarray(X_scaled, dtype=np.float64)
        return X_scaled * self.std_ + self.mean_


# =============================================================================
# MIN-MAX SCALER
# =============================================================================

class MinMaxScaler(BaseScaler):
    """
    Масштабирование в диапазон [0, 1].

    Формула: x' = (x - min) / (max - min)

    Используется когда нужно сохранить распределение, но ограничить диапазон.
    """

    def __init__(self, feature_range=(0, 1)):
        """
        Аргументы:
            feature_range: целевой диапазон (по умолчанию [0, 1])
        """
        self.feature_range = feature_range
        self.min_ = None
        self.max_ = None
        self.scale_ = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        """Вычисление min и max для каждого признака."""
        X = np.asarray(X, dtype=np.float64)
        self.min_ = np.min(X, axis=0)
        self.max_ = np.max(X, axis=0)

        # Защита от деления на ноль
        self.scale_ = self.max_ - self.min_
        self.scale_ = np.where(self.scale_ == 0, 1.0, self.scale_)

        self.fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Масштабирование в диапазон feature_range."""
        if not self.fitted:
            raise RuntimeError("МасSCALEрщик не обучен")

        X = np.asarray(X, dtype=np.float64)

        # Масштабирование в [0, 1]
        X_std = (X - self.min_) / self.scale_

        # Масштабирование в нужный диапазон
        min_val, max_val = self.feature_range
        return X_std * (max_val - min_val) + min_val


# =============================================================================
# ROBUST SCALER
# =============================================================================

class RobustScaler(BaseScaler):
    """
    Робастное масштабирование (устойчивое к выбросам).

    Использует медиану и межквартильный размах (IQR) вместо среднего и std.

    Формула: x' = (x - median) / IQR

    Полезно когда в данных есть выбросы (атаки), которые не должны
    влиять на масштабирование.
    """

    def __init__(self):
        self.median_ = None
        self.iqr_ = None
        self.fitted = False

    def fit(self, X: np.ndarray):
        """
        Вычисление медианы и IQR для каждого признака.

        IQR = Q3 - Q1 (75-й перцентиль минус 25-й перцентиль)
        """
        X = np.asarray(X, dtype=np.float64)

        # Медиана (50-й перцентиль)
        self.median_ = np.median(X, axis=0)

        # 25-й и 75-й перцентили
        q25 = np.percentile(X, 25, axis=0)
        q75 = np.percentile(X, 75, axis=0)

        # Межквартильный размах
        self.iqr_ = q75 - q25

        # Защита от деления на ноль
        self.iqr_ = np.where(self.iqr_ == 0, 1.0, self.iqr_)

        self.fitted = True

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Робастное масштабирование."""
        if not self.fitted:
            raise RuntimeError("Масштабировщик не обучен")

        X = np.asarray(X, dtype=np.float64)
        return (X - self.median_) / self.iqr_


# =============================================================================
# ФАБРИКА МАСШТАБИРОВЩИКОВ
# =============================================================================

class ScalerFactory:
    """
    Фабрика для создания масштабировщиков.

    Удобно использовать когда нужно переключаться между разными
    типами масштабирования.
    """

    SCALERS = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "none": None,  # Без масштабирования (для Random Forest)
    }

    @staticmethod
    def create(scaler_type: str) -> BaseScaler | None:
        """
        Создание масштабировщика по названию.

        Аргументы:
            scaler_type: "standard", "minmax", "robust", "none"

        Возвращает:
            Экземпляр масштабировщика или None (для "none")
        """
        if scaler_type not in ScalerFactory.SCALERS:
            raise ValueError(
                f"Неизвестный тип масштабировщика: {scaler_type}. "
                f"Доступные: {list(ScalerFactory.SCALERS.keys())}"
            )

        scaler_class = ScalerFactory.SCALERS[scaler_type]
        if scaler_class is None:
            return None

        return scaler_class()


# =============================================================================
# ФУНКЦИЯ ДЛЯ СОХРАНЕНИЯ/ЗАГРУЗКИ МАСШТАБИРОВЩИКА
# =============================================================================

def save_scaler(scaler: BaseScaler, filepath: str):
    """
    Сохранение обученного масштабировщика в файл (joblib).

    Аргументы:
        scaler: обученный масштабировщик
        filepath: путь к файлу
    """
    import joblib
    joblib.dump(scaler, filepath)


def load_scaler(filepath: str) -> BaseScaler:
    """
    Загрузка масштабировщика из файла.

    Аргументы:
        filepath: путь к файлу

    Возвращает:
        Загруженный масштабировщик
    """
    import joblib
    return joblib.load(filepath)


# ======================================================================
