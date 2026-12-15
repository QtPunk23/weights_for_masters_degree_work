"""
Модуль Random Forest для обнаружения атак.

Random Forest — это ансамбль деревьев решений.
Каждое дерево обучается на случайной подвыборке данных,
а итоговое решение принимается голосованием.

В нашей системе Random Forest используется для SUPERVISED detection:
мы обучаем модель на размеченных данных (Normal/Attack) и она
предсказывает класс для новых данных.

Преимущества для нашей задачи:
- Хорошо работает на табличных признаках
- Показывает важность признаков (feature importance)
- Не требует сложной настройки
- Устойчив к переобучению
"""

from __future__ import annotations

import numpy as np

# =============================================================================
# КЛАСС ДЛЯ ОБУЧЕННОЙ МОДЕЛИ RANDOM FOREST
# =============================================================================

class RandomForestDetector:
    """
    Детектор на основе Random Forest.

    Обучается на размеченных данных (feature vectors + labels)
    и предсказывает вероятность атаки для новых данных.

    Пример использования:
        detector = RandomForestDetector(n_estimators=100)
        detector.fit(X_train, y_train)
        probability = detector.predict_proba(X_test)
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 20,
        random_state: int = 42,
    ):
        """
        Инициализация детектора.

        Аргументы:
            n_estimators: количество деревьев в лесу
            max_depth: максимальная глубина каждого дерева
            random_state: seed для воспроизводимости результатов
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        # Сама модель (создаётся при импорте sklearn)
        self.model = None

        # Флаг: обучена ли модель
        self.is_fitted = False

        # Важность признаков (вычисляется после обучения)
        self.feature_importances_ = None

        # Названия признаков (для интерпретации важности)
        self.feature_names = None

    def fit(self, X: np.ndarray, y: np.ndarray, feature_names: list[str] | None = None):
        """
        Обучение Random Forest на размеченных данных.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)
            y: метки классов (0 = Normal, 1 = Attack) формы (n_samples,)
            feature_names: названия признаков (для анализа важности)
        """
        from sklearn.ensemble import RandomForestClassifier

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int32)

        # Создаём и обучаем модель
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            random_state=self.random_state,
            n_jobs=-1,  # Используем все ядра процессора
        )

        self.model.fit(X, y)

        # Сохраняем важность признаков
        self.feature_importances_ = self.model.feature_importances_
        self.feature_names = feature_names

        self.is_fitted = True

        print(f"[Random Forest] Обучение завершено: {self.n_estimators} деревьев")
        print(f"[Random Forest] Количество признаков: {X.shape[1]}")
        print(f"[Random Forest] Количество образцов: {X.shape[0]}")

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание класса (0 или 1).

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив предсказанных классов (0 или 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")

        X = np.asarray(X, dtype=np.float64)
        return self.model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Предсказание вероятности атаки.

        Возвращает вероятность класса 1 (Attack) для каждого образца.
        Это значение используется в Decision Fusion как P_RF.

        Аргументы:
            X: массив признаков формы (n_samples, n_features)

        Возвращает:
            Массив вероятностей (значения от 0 до 1)
        """
        if not self.is_fitted:
            raise RuntimeError("Модель не обучена. Сначала вызовите fit()")

        X = np.asarray(X, dtype=np.float64)

        # predict_proba возвращает вероятности для каждого класса
        # [P(class=0), P(class=1)]
        # Нам нужна только P(class=1) — вероятность атаки
        proba = self.model.predict_proba(X)

        # Возвращаем вероятность класса 1 (Attack)
        return proba[:, 1]

    def get_feature_importances(self) -> dict | None:
        """
        Получение важности признаков в виде словаря.

        Возвращает:
            Словарь {название_признака: важность} или None если модель не обучена
        """
        if not self.is_fitted or self.feature_importances_ is None:
            return None

        if self.feature_names is None:
            # Если названия не заданы, используем индексы
            return {
                f"feature_{i}": importance
                for i, importance in enumerate(self.feature_importances_)
            }

        return {
            name: importance
            for name, importance in zip(self.feature_names, self.feature_importances_, strict=False)
        }

    def print_feature_importances(self, top_n: int = 10):
        """
        Вывод наиболее важных признаков.

        Аргументы:
            top_n: сколько признаков показать
        """
        importances = self.get_feature_importances()

        if importances is None:
            print("[Random Forest] Модель не обучена")
            return

        # Сортируем по убыванию важности
        sorted_importances = sorted(
            importances.items(),
            key=lambda x: x[1],
            reverse=True
        )

        print(f"\n[Random Forest] Топ-{top_n} важных признаков:")
        print("-" * 50)
        for i, (name, importance) in enumerate(sorted_importances[:top_n], 1):
            print(f"  {i:2d}. {name:<30} {importance:.4f}")
        print()


# =============================================================================
# ФУНКЦИИ ДЛЯ СОХРАНЕНИЯ/ЗАГРУЗКИ МОДЕЛИ
# =============================================================================

def save_model(detector: RandomForestDetector, filepath: str):
    """
    Сохранение обученной модели в файл.

    Аргументы:
        detector: обученный RandomForestDetector
        filepath: путь к файлу (.joblib)
    """
    import joblib
    joblib.dump(detector, filepath)
    print(f"[Random Forest] Модель сохранена: {filepath}")


def load_model(filepath: str) -> RandomForestDetector:
    """
    Загрузка модели из файла.

    Аргументы:
        filepath: путь к файлу (.joblib)

    Возвращает:
        Загруженный RandomForestDetector
    """
    import joblib
    detector = joblib.load(filepath)
    print(f"[Random Forest] Модель загружена: {filepath}")
    return detector


# ======================================================================
