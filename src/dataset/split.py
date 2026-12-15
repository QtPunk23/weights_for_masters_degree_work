"""
Загрузка таблицы признаков и разделение на обучающую/тестовую выборки.

Источник — CSV, который собирает ``generate_dataset.py``.

Служебные столбцы ``label``, ``window_start`` и ``source`` в признаки не
попадают. Отдельно про ``source``: это имя PCAP-файла, а файл создаётся
генератором одного класса, поэтому ``source`` является точным предиктором
метки. Если допустить его в признаки, точность будет завышена до 100 % за
счёт утечки, а не за счёт качества модели.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.features.feature_extractor import FeatureSchema

# Служебные столбцы CSV — в признаки не входят
SERVICE_COLUMNS = ("label", "window_start", "source")

# Бинарная постановка: 0 — легитимный трафик, 1 — любая атака
BENIGN_LABEL = "benign"


@dataclass
class DatasetSplit:
    """Результат разделения таблицы признаков на train/test."""

    # Признаки
    X_train: np.ndarray
    X_test: np.ndarray

    # Бинарные метки: 0 = benign, 1 = attack
    y_train: np.ndarray
    y_test: np.ndarray

    # Исходные названия классов (benign, nd_flood, ...) для отчётов
    labels_train: list[str]
    labels_test: list[str]

    # Названия признаков в порядке столбцов X
    feature_names: list[str]

    @property
    def n_features(self) -> int:
        """Число признаков."""
        return len(self.feature_names)

    def class_balance(self, split: str = "train") -> dict[str, int]:
        """
        Распределение классов в выбранной части выборки.

        Аргументы:
            split: "train" или "test"
        """
        labels = self.labels_train if split == "train" else self.labels_test
        balance: dict[str, int] = {}
        for label in labels:
            balance[label] = balance.get(label, 0) + 1
        return balance


def load_feature_table(csv_path: str | Path) -> pd.DataFrame:
    """
    Загрузка таблицы признаков из CSV.

    Аргументы:
        csv_path: путь к CSV, собранному ``generate_dataset.py``

    Возвращает:
        Таблицу pandas

    Raises:
        FileNotFoundError: файла нет
        ValueError: нет служебных столбцов
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Таблица признаков не найдена: {path}\n"
            "Сначала сгенерируйте данные: python generate_dataset.py"
        )

    frame = pd.read_csv(path)
    missing = [column for column in SERVICE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            f"В таблице {path} нет служебных столбцов {missing}. "
            "Ожидается CSV от generate_dataset.py."
        )
    return frame


def split_dataset(
    csv_path: str | Path,
    test_size: float = 0.2,
    seed: int = 42,
) -> DatasetSplit:
    """
    Загрузка таблицы и стратифицированное разделение на train/test.

    Стратификация сохраняет долю классов в обеих частях. Признаки берутся
    строго по ``FeatureSchema`` — тот же порядок, что и при обучении.

    Аргументы:
        csv_path: путь к CSV с признаками
        test_size: доля тестовой выборки, в интервале (0, 1)
        seed: зерно разделения (воспроизводимость)

    Возвращает:
        DatasetSplit с матрицами признаков и метками

    Raises:
        FileNotFoundError: таблица не найдена
        ValueError: нет признаков из схемы, есть NaN/inf или только один класс
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size должен быть в интервале (0, 1), получено {test_size}")

    frame = load_feature_table(csv_path)
    feature_names = list(FeatureSchema().feature_names)

    missing = [name for name in feature_names if name not in frame.columns]
    if missing:
        raise ValueError(
            f"В таблице отсутствуют признаки из FeatureSchema: {missing}. "
            "Перегенерируйте данные: python generate_dataset.py"
        )

    X = frame[feature_names].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        invalid = int(np.size(X) - np.isfinite(X).sum())
        raise ValueError(
            f"В признаках найдено {invalid} значений NaN/inf — обучение на них невозможно"
        )

    labels = frame["label"].astype(str).tolist()
    y = np.array(
        [0 if label == BENIGN_LABEL else 1 for label in labels],
        dtype=np.int32,
    )

    if len(np.unique(y)) < 2:
        raise ValueError(
            "В таблице только один класс — разделение и обучение невозможны. "
            "Сгенерируйте данные всеми классами: python generate_dataset.py"
        )

    # Стратифицируем, только если в каждом классе минимум по 2 образца
    counts = np.bincount(y)
    stratify = y if counts.min() >= 2 else None

    indices = np.arange(len(y))
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X,
        y,
        indices,
        test_size=test_size,
        random_state=seed,
        stratify=stratify,
    )

    return DatasetSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        labels_train=[labels[index] for index in idx_train],
        labels_test=[labels[index] for index in idx_test],
        feature_names=feature_names,
    )
