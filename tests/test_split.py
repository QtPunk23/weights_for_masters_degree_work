"""
Тесты загрузки таблицы признаков и разделения на train/test.

Эти тесты НЕ обучают модели: здесь только чтение CSV, валидация и
stratified split. Тесты, вызывающие fit(), лежат в test_training.py
и помечены маркером `training`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.dataset.split import SERVICE_COLUMNS, load_feature_table, split_dataset
from src.features.feature_extractor import FeatureSchema

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_TABLE = REPO_ROOT / "data" / "features" / "synthetic.csv"
FEATURE_COUNT = 62


def _make_table(
    path: Path,
    labels: list[str],
    drop_feature: str | None = None,
    nan_index: int | None = None,
) -> Path:
    """Собрать CSV в формате generate_dataset.py (метка + служебные + признаки)."""
    names = FeatureSchema().feature_names
    frame = pd.DataFrame(
        {name: np.arange(len(labels), dtype=float) for name in names}
    )
    frame.insert(0, "label", labels)
    frame.insert(1, "window_start", np.arange(len(labels), dtype=float))
    frame.insert(
        2,
        "source",
        ["benign.pcap" if label == "benign" else "attack.pcap" for label in labels],
    )

    if drop_feature is not None:
        frame = frame.drop(columns=[drop_feature])
    if nan_index is not None:
        frame.loc[nan_index, names[0]] = np.nan

    frame.to_csv(path, index=False)
    return path


def _labels(count: int) -> list[str]:
    """Ровно половина benign, половина атаки."""
    half = count // 2
    return ["benign"] * half + ["icmpv6_flood"] * (count - half)


# =============================================================================
# ЗАГРУЗКА
# =============================================================================


def test_missing_table_gives_helpful_error(tmp_path: Path):
    """Отсутствующий CSV объясняет, как сгенерировать данные."""
    with pytest.raises(FileNotFoundError, match="python generate_dataset.py"):
        load_feature_table(tmp_path / "nope.csv")


def test_service_columns_are_required(tmp_path: Path):
    """CSV без служебных столбцов отклоняется, а не читается молча."""
    path = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1, 2]}).to_csv(path, index=False)

    with pytest.raises(ValueError, match="служебных столбцов"):
        load_feature_table(path)


# =============================================================================
# РАЗДЕЛЕНИЕ
# =============================================================================


def test_feature_names_come_from_schema_not_from_csv(tmp_path: Path):
    """
    Служебные столбцы не должны попасть в признаки.

    `source` — имя PCAP-файла, а файл создаётся генератором одного класса.
    Он является точным предиктором метки: попадание в признаки дало бы
    утечку и искусственную точность 100 %.
    """
    path = _make_table(tmp_path / "ok.csv", _labels(40))

    split = split_dataset(path)

    assert split.feature_names == FeatureSchema().feature_names
    assert len(split.feature_names) == FEATURE_COUNT
    for column in SERVICE_COLUMNS:
        assert column not in split.feature_names


def test_binary_labels_map_benign_to_zero(tmp_path: Path):
    """benign -> 0, любая атака -> 1."""
    path = _make_table(tmp_path / "ok.csv", ["benign", "nd_flood", "benign", "ra_spoofing"])

    split = split_dataset(path, test_size=0.5)

    assert set(np.unique(split.y_train)) | set(np.unique(split.y_test)) == {0, 1}
    for label, binary in zip(split.labels_train, split.y_train, strict=True):
        assert binary == (0 if label == "benign" else 1)
    for label, binary in zip(split.labels_test, split.y_test, strict=True):
        assert binary == (0 if label == "benign" else 1)


def test_split_is_stratified(tmp_path: Path):
    """Доля классов сохраняется и в train, и в test."""
    path = _make_table(tmp_path / "ok.csv", _labels(40))

    split = split_dataset(path, test_size=0.25, seed=0)

    assert len(split.y_train) == 30
    assert len(split.y_test) == 10
    # Стратификация: по 15/15 в train и 5/5 в test
    assert int((split.y_train == 0).sum()) == 15
    assert int((split.y_test == 0).sum()) == 5
    assert int((split.y_test == 1).sum()) == 5


def test_split_is_reproducible(tmp_path: Path):
    """Одинаковый seed даёт одинаковое разделение."""
    path = _make_table(tmp_path / "ok.csv", _labels(40))

    first = split_dataset(path, seed=7)
    second = split_dataset(path, seed=7)

    np.testing.assert_array_equal(first.X_train, second.X_train)
    np.testing.assert_array_equal(first.y_test, second.y_test)
    assert first.labels_train == second.labels_train


def test_class_balance_helper(tmp_path: Path):
    """class_balance считает окна по классам."""
    path = _make_table(tmp_path / "ok.csv", _labels(40))

    balance = split_dataset(path, test_size=0.25, seed=0).class_balance("train")

    assert balance["benign"] == 15
    assert balance["icmpv6_flood"] == 15


# =============================================================================
# ВАЛИДАЦИЯ
# =============================================================================


def test_invalid_test_size_rejected(tmp_path: Path):
    """test_size вне (0, 1) — ошибка, а не пустая выборка."""
    path = _make_table(tmp_path / "ok.csv", _labels(40))

    with pytest.raises(ValueError, match="test_size"):
        split_dataset(path, test_size=0.0)
    with pytest.raises(ValueError, match="test_size"):
        split_dataset(path, test_size=1.0)


def test_single_class_rejected(tmp_path: Path):
    """Таблица только из benign не даёт обучить бинарный классификатор."""
    path = _make_table(tmp_path / "one.csv", ["benign"] * 20)

    with pytest.raises(ValueError, match="только один класс"):
        split_dataset(path)


def test_nan_values_rejected(tmp_path: Path):
    """NaN в признаках отклоняется до обучения."""
    path = _make_table(tmp_path / "nan.csv", _labels(40), nan_index=3)

    with pytest.raises(ValueError, match="NaN/inf"):
        split_dataset(path)


def test_missing_feature_column_rejected(tmp_path: Path):
    """Нет признака из FeatureSchema — ошибка, а не тихое сокращение вектора."""
    path = _make_table(
        tmp_path / "short.csv", _labels(40), drop_feature="echo_request_count"
    )

    with pytest.raises(ValueError, match="echo_request_count"):
        split_dataset(path)


# =============================================================================
# ИНТЕГРАЦИЯ С РЕАЛЬНОЙ ТАБЛИЦЕЙ
# =============================================================================


@pytest.mark.skipif(not REAL_TABLE.exists(), reason="synthetic.csv ещё не сгенерирован")
def test_real_table_is_well_formed():
    """Реальная таблица: 62 признака, 240 окон, без NaN и без утечки метки."""
    split = split_dataset(REAL_TABLE)

    assert split.n_features == FEATURE_COUNT
    assert len(split.y_train) + len(split.y_test) == 240
    assert set(np.unique(split.y_train)) == {0, 1}
    assert set(np.unique(split.y_test)) == {0, 1}

    frame = load_feature_table(REAL_TABLE)
    assert not frame.isna().any().any()
    assert "source" not in split.feature_names
    assert "window_start" not in split.feature_names
