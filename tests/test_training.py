"""
Тесты обучения и оценки: ``train_models`` / ``evaluate_system``.

Эти тесты вызывают ``fit()`` — то есть технически запускают обучение,
хоть и на крошечной случайной выборке (80 образцов, без обращения к
датасету и без чтения PCAP).

Поэтому они помечены маркером ``training`` и исключены из обычного
прогона (см. ``addopts`` в pyproject.toml). Запускаются только явно:

    pytest -m training
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from src.dataset.split import DatasetSplit
from src.evaluation.metrics import QualityMetrics
from src.models.isolation_forest import IsolationForestDetector
from src.models.random_forest import RandomForestDetector

pytestmark = pytest.mark.training

FEATURE_COUNT = 62


def _components() -> dict:
    """Свежая, НЕ обученная система (импорт из main не запускает обучение)."""
    from main import initialize_system

    return initialize_system()


def _random_split(n: int = 80) -> DatasetSplit:
    """
    Случайная выборка с двумя классами.

    Чётные индексы идут в train, каждый четвёртый — в test: оба класса
    гарантированно присутствуют и в train, и в test.
    """
    rng = np.random.default_rng(0)
    half = n // 2

    X = rng.normal(size=(n, FEATURE_COUNT))
    X[half:] += 4.0  # атаки смещаем, чтобы классы различались

    y = np.array([0] * half + [1] * (n - half), dtype=np.int32)
    labels = ["benign"] * half + ["icmpv6_flood"] * (n - half)

    indices = np.arange(n)
    test_idx = indices[1::4]
    train_idx = np.setdiff1d(indices, test_idx)

    return DatasetSplit(
        X_train=X[train_idx],
        X_test=X[test_idx],
        y_train=y[train_idx],
        y_test=y[test_idx],
        labels_train=[labels[i] for i in train_idx],
        labels_test=[labels[i] for i in test_idx],
        feature_names=[f"feature_{i}" for i in range(FEATURE_COUNT)],
    )


# =============================================================================
# ОБУЧЕНИЕ
# =============================================================================


def test_train_models_fits_both_detectors():
    """train_models обучает RF на метках и IF только на норме."""
    from main import train_models

    components = _components()
    split = _random_split()
    X_normal = split.X_train[split.y_train == 0]

    train_models(
        components,
        split.X_train,
        split.y_train,
        X_normal,
        feature_names=split.feature_names,
    )

    assert components["rf_detector"].is_fitted
    assert components["if_detector"].is_fitted
    # fit() запоминает имена признаков — без них правила срабатывать не будут
    assert components["rf_detector"].feature_names == split.feature_names


def test_if_is_trained_only_on_normal_traffic():
    """
    Isolation Forest учится на норме и отличает от неё атаки.

    Обучение идёт строго по ``X_normal`` (подмножество без меток). Проверяем
    поведением, а не внутренними полями: ``decision_function`` возвращает
    положительные значения для нормальных объектов и отрицательные для
    аномалий, поэтому среднее по норме должно быть выше, чем по атакам,
    смещённым во всех измерениях на +4.
    """
    from main import train_models

    components = _components()
    split = _random_split()
    X_normal = split.X_train[split.y_train == 0]
    X_attack = split.X_train[split.y_train == 1]

    # Норма — строгое подмножество обучающей выборки
    assert len(X_normal) < len(split.X_train)
    assert set(np.unique(split.y_train)) == {0, 1}

    train_models(
        components, split.X_train, split.y_train, X_normal,
        feature_names=split.feature_names,
    )

    detector = components["if_detector"]
    assert detector.is_fitted

    normal_raw = detector.decision_function(X_normal)
    attack_raw = detector.decision_function(X_attack)

    assert normal_raw.mean() > attack_raw.mean()


def test_train_rejects_single_class():
    """Один класс в обучающей выборке — понятная ошибка, а не обучение."""
    from main import train_models

    components = _components()
    split = _random_split()
    y_single = np.zeros_like(split.y_train)

    with pytest.raises(ValueError, match="один класс"):
        train_models(
            components, split.X_train, y_single,
            split.X_train[y_single == 0],
            feature_names=split.feature_names,
        )


def test_train_rejects_empty_normal_set():
    """Пустой набор нормальных данных нельзя передавать в Isolation Forest."""
    from main import train_models

    components = _components()
    split = _random_split()

    with pytest.raises(ValueError, match="нормальных"):
        train_models(
            components, split.X_train, split.y_train, np.empty((0, FEATURE_COUNT)),
            feature_names=split.feature_names,
        )


def test_train_rejects_empty_dataset():
    """Пустая обучающая выборка отклоняется до вызова fit()."""
    from main import train_models

    components = _components()

    with pytest.raises(ValueError, match="пуста"):
        train_models(
            components, np.empty((0, FEATURE_COUNT)), np.empty((0,), dtype=np.int32),
            np.empty((0, FEATURE_COUNT)),
        )


def test_train_saves_models(tmp_path: Path):
    """При save_dir обе модели пишутся на диск (.joblib идут через Git LFS)."""
    from main import train_models

    components = _components()
    split = _random_split()

    train_models(
        components,
        split.X_train,
        split.y_train,
        split.X_train[split.y_train == 0],
        feature_names=split.feature_names,
        save_dir=str(tmp_path),
    )

    assert (tmp_path / "random_forest.joblib").exists()
    assert (tmp_path / "isolation_forest.joblib").exists()


def test_trained_models_can_be_reloaded(tmp_path: Path):
    """save_model -> load_model: детектор остаётся работоспособным."""
    from main import train_models
    from src.models.isolation_forest import load_model as load_if
    from src.models.random_forest import load_model as load_rf

    components = _components()
    split = _random_split()
    train_models(
        components, split.X_train, split.y_train,
        split.X_train[split.y_train == 0],
        feature_names=split.feature_names,
        save_dir=str(tmp_path),
    )

    reloaded_rf = load_rf(str(tmp_path / "random_forest.joblib"))
    reloaded_if = load_if(str(tmp_path / "isolation_forest.joblib"))

    assert isinstance(reloaded_rf, RandomForestDetector)
    assert isinstance(reloaded_if, IsolationForestDetector)
    assert reloaded_rf.is_fitted
    assert reloaded_if.is_fitted
    np.testing.assert_array_equal(
        reloaded_rf.predict(split.X_test), components["rf_detector"].predict(split.X_test)
    )


# =============================================================================
# ОЦЕНКА
# =============================================================================


def test_evaluate_without_training_raises():
    """Оценка без обучения падает с понятной ошибкой, а не нулевыми метриками."""
    from main import evaluate_system

    components = _components()
    split = _random_split()

    with pytest.raises(RuntimeError, match="не обучен"):
        evaluate_system(components, split.X_test, split.y_test)


def test_evaluate_returns_metrics_for_full_system():
    """evaluate_system считает метрики полной системы (RF + IF + SIG)."""
    from main import evaluate_system, train_models

    components = _components()
    split = _random_split()
    train_models(
        components, split.X_train, split.y_train,
        split.X_train[split.y_train == 0],
        feature_names=split.feature_names,
    )

    result = evaluate_system(
        components, split.X_test, split.y_test, feature_names=split.feature_names
    )

    metrics = result["metrics"]
    assert isinstance(metrics, QualityMetrics)
    assert metrics.total_samples == len(split.y_test)
    assert 0.0 <= metrics.precision <= 1.0
    assert 0.0 <= metrics.recall <= 1.0
    assert 0.0 <= metrics.f1_score <= 1.0
    assert result["individual"] == {}
    assert result["configurations"] == {}


def test_evaluate_compare_gives_three_configurations():
    """compare=True считает три конфигурации: только RF, RF+IF и полную."""
    from main import evaluate_system, train_models

    components = _components()
    split = _random_split()
    train_models(
        components, split.X_train, split.y_train,
        split.X_train[split.y_train == 0],
        feature_names=split.feature_names,
    )

    result = evaluate_system(
        components,
        split.X_test,
        split.y_test,
        feature_names=split.feature_names,
        compare=True,
    )

    assert set(result["configurations"]) == {
        "Только Random Forest",
        "Random Forest + Isolation Forest",
        "Полная система (RF+IF+SIG)",
    }
    assert set(result["individual"]) == {
        "Random Forest",
        "Isolation Forest",
        "Signature Engine",
    }
    for metrics in result["configurations"].values():
        assert isinstance(metrics, QualityMetrics)


def test_evaluate_works_without_feature_names():
    """
    evaluate_system не падает, когда feature_names не переданы.

    Random Forest от названий признаков не зависит, поэтому его вклад в
    итоговую метрику совпадает. Сигнатурный движок в этом случае сам
    строит имена ``feature_0..feature_n`` (см. ``SignatureEngine.check``),
    правила с такими именами не находят своих признаков и не срабатывают.
    """
    from main import evaluate_system, train_models

    components = _components()
    split = _random_split()
    train_models(
        components, split.X_train, split.y_train,
        split.X_train[split.y_train == 0],
        feature_names=split.feature_names,
    )

    with_names = evaluate_system(
        components, split.X_test, split.y_test, feature_names=split.feature_names
    )
    without_names = evaluate_system(components, split.X_test, split.y_test)

    assert isinstance(without_names["metrics"], QualityMetrics)
    assert without_names["metrics"].total_samples == len(split.y_test)
    assert without_names["metrics"].f1_score == with_names["metrics"].f1_score
