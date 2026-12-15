"""
Главный файл системы обнаружения атак на IPv6.

Это точка входа для запуска системы. Здесь:
1. Загружаются конфигурации
2. Инициализируются все компоненты системы
3. Обучаются модели (или загружаются из файлов)
4. Запускается оценка системы

Обучение и оценка НЕ запускаются автоматически. По умолчанию
``python main.py`` только инициализирует систему. Чтобы обучить или
оценить модели, явно укажите флаги ``--train`` и/или ``--evaluate``.

Примеры:
    python main.py                                   # только инициализация
    python main.py --train                           # обучение на собранном датасете
    python main.py --train --evaluate                # обучение и оценка
    python main.py --train --evaluate --compare --save-models
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

# =============================================================================
# КРИТИЧНО: Настройка кодировки консоли Windows
# =============================================================================
# Консоль Windows по умолчанию может быть в cp1251, а символы UTF-8
# (например, русский текст) превращаются в мусор.
# Настраиваем stdout на UTF-8.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# =============================================================================
# ИМПОРТЫ
# =============================================================================

from config import CONFIG
from src.dataset.split import DatasetSplit, split_dataset
from src.evaluation.evaluation import SystemEvaluator
from src.evaluation.metrics import compare_models
from src.fusion.decision_fusion import DecisionFusion
from src.fusion.risk_score import RiskScoreCalculator
from src.models.isolation_forest import IsolationForestDetector
from src.models.isolation_forest import save_model as save_if_model
from src.models.random_forest import RandomForestDetector
from src.models.random_forest import save_model as save_rf_model
from src.signatures.engine import SignatureEngine

# =============================================================================
# ФУНКЦИЯ ДЛЯ ИНИЦИАЛИЗАЦИИ СИСТЕМЫ
# =============================================================================

def initialize_system() -> dict:
    """
    Инициализация всех компонентов системы.

    Возвращает:
        Словарь со всеми компонентами системы
    """
    print("=" * 70)
    print("  IPv6 Adaptive Intrusion Detection System")
    print(f"  Версия: {CONFIG.version}")
    print("=" * 70)
    print()

    # 1. Инициализация Random Forest
    print("[Init] Инициализация Random Forest...")
    rf_detector = RandomForestDetector(
        n_estimators=CONFIG.models.rf_n_estimators,
        max_depth=CONFIG.models.rf_max_depth,
        random_state=CONFIG.models.rf_random_state,
    )

    # 2. Инициализация Isolation Forest
    print("[Init] Инициализация Isolation Forest...")
    if_detector = IsolationForestDetector(
        n_estimators=CONFIG.models.if_n_estimators,
        contamination=CONFIG.models.if_contamination,
        random_state=CONFIG.models.if_random_state,
    )

    # 3. Инициализация сигнатурного движка
    print("[Init] Инициализация сигнатурного движка...")
    sig_engine = SignatureEngine(rules_dir=CONFIG.paths.rules_manual)
    sig_engine.load_rules()

    # 4. Инициализация Decision Fusion
    print("[Init] Инициализация Decision Fusion...")
    fusion = DecisionFusion(
        weight_rf=CONFIG.fusion.weight_rf,
        weight_if=CONFIG.fusion.weight_if,
        weight_sig=CONFIG.fusion.weight_sig,
        normal_threshold=CONFIG.thresholds.normal_threshold,
        attack_threshold=CONFIG.thresholds.attack_threshold,
    )

    # 5. Инициализация калькулятора Risk Score
    print("[Init] Инициализация калькулятора Risk Score...")
    risk_calculator = RiskScoreCalculator(
        normal_threshold=CONFIG.thresholds.normal_threshold,
        attack_threshold=CONFIG.thresholds.attack_threshold,
    )

    # 6. Инициализация оценщика
    print("[Init] Инициализация оценщика системы...")
    evaluator = SystemEvaluator(
        rf_detector=rf_detector,
        if_detector=if_detector,
        sig_engine=sig_engine,
        fusion=fusion,
        risk_calculator=risk_calculator,
    )

    print()
    print("[Init] Система инициализирована успешно!")
    print()

    return {
        "rf_detector": rf_detector,
        "if_detector": if_detector,
        "sig_engine": sig_engine,
        "fusion": fusion,
        "risk_calculator": risk_calculator,
        "evaluator": evaluator,
    }


# =============================================================================
# ФУНКЦИЯ ДЛЯ ОБУЧЕНИЯ МОДЕЛЕЙ
# =============================================================================

def train_models(
    components: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_normal: np.ndarray,
    feature_names: list[str] | None = None,
    save_dir: str | None = None,
) -> dict:
    """
    Обучение моделей системы.

    Random Forest обучается на размеченных данных (0 = норма, 1 = атака).
    Isolation Forest обучается ТОЛЬКО на нормальном трафике: он unsupervised,
    и наличие атак в обучающей выборке исказило бы его представление о норме.

    Функция не вызывается сама по себе — только из main() при флаге --train.

    Аргументы:
        components: словарь с компонентами системы
        X_train: обучающие признаки формы (n_samples, n_features)
        y_train: метки (0 = Normal, 1 = Attack)
        X_normal: только нормальный трафик (подмножество X_train)
        feature_names: названия признаков — нужны для важности признаков
        save_dir: если задан, обученные модели сохраняются сюда (.joblib)

    Возвращает:
        Тот же словарь components с обученными моделями

    Raises:
        ValueError: пустая выборка, только один класс или нет нормальных данных
    """
    X_train = np.asarray(X_train, dtype=np.float64)
    y_train = np.asarray(y_train, dtype=np.int32)
    X_normal = np.asarray(X_normal, dtype=np.float64)

    if X_train.size == 0:
        raise ValueError("Обучающая выборка пуста")
    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "В обучающей выборке только один класс — Random Forest не обучится. "
            "Проверь состав датасета и stratify."
        )
    if X_normal.size == 0:
        raise ValueError("Нет нормальных образцов для обучения Isolation Forest")

    print("\n[Train] Обучение Random Forest...")
    components["rf_detector"].fit(X_train, y_train, feature_names=feature_names)

    print("[Train] Обучение Isolation Forest (только нормальный трафик)...")
    components["if_detector"].fit(X_normal)

    if feature_names:
        components["rf_detector"].print_feature_importances(top_n=10)

    if save_dir:
        _save_models(components, save_dir)

    print("[Train] Обучение завершено.")
    return components


def _save_models(components: dict, save_dir: str) -> None:
    """Сохранение обученных моделей (веса .joblib идут через Git LFS)."""
    target = Path(save_dir)
    target.mkdir(parents=True, exist_ok=True)
    save_rf_model(components["rf_detector"], str(target / "random_forest.joblib"))
    save_if_model(components["if_detector"], str(target / "isolation_forest.joblib"))


# =============================================================================
# ФУНКЦИЯ ДЛЯ ОЦЕНКИ СИСТЕМЫ
# =============================================================================

def evaluate_system(
    components: dict,
    X_test: np.ndarray,
    y_test: np.ndarray,
    feature_names: list[str] | None = None,
    compare: bool = False,
) -> dict:
    """
    Оценка системы на тестовых данных.

    Считает метрики полной системы (слияние Random Forest + Isolation Forest +
    сигнатурный движок). При ``compare=True`` дополнительно считается вклад
    каждого детектора по отдельности и трёх конфигураций: только RF, RF+IF
    и полная система — это основа для экспериментального раздела работы.

    Функция не вызывается сама по себе — только из main() при флаге --evaluate.

    Аргументы:
        components: словарь с компонентами системы
        X_test: тестовые признаки формы (n_samples, n_features)
        y_test: истинные метки (0 = Normal, 1 = Attack)
        feature_names: названия признаков; без них правила проверяются
            по числовым индексам и срабатывать не будут
        compare: считать ли сравнение детекторов и конфигураций

    Возвращает:
        Словарь с ключами:
        - "metrics": QualityMetrics полной системы
        - "individual": {название детектора: QualityMetrics} (при compare=True)
        - "configurations": {конфигурация: QualityMetrics} (при compare=True)

    Raises:
        RuntimeError: модели не обучены
    """
    if not components["rf_detector"].is_fitted:
        raise RuntimeError(
            "Random Forest не обучен: сначала запусти main.py --train"
        )

    evaluator = components["evaluator"]
    metrics = evaluator.evaluate(X_test, y_test, feature_names)

    result: dict = {"metrics": metrics, "individual": {}, "configurations": {}}

    if compare:
        result["individual"] = evaluator.evaluate_individual_detectors(
            X_test, y_test, feature_names
        )
        result["configurations"] = evaluator.compare_configurations(
            X_test, y_test, feature_names
        )
        print(compare_models(result["configurations"]))

    return result


# =============================================================================
# РАЗБОР АРГУМЕНТОВ КОМАНДНОЙ СТРОКИ
# =============================================================================

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """
    Разбор флагов запуска.

    Без флагов система только инициализируется — обучение не запускается.
    """
    parser = argparse.ArgumentParser(
        description="IPv6 Adaptive Intrusion Detection System",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--train",
        action="store_true",
        help="обучить Random Forest и Isolation Forest на собранном датасете",
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="оценить систему на тестовой выборке",
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(CONFIG.paths.data_features) / "synthetic.csv",
        help="CSV с признаками (см. generate_dataset.py)",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="доля тестовой выборки",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="зерно разделения train/test",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="сохранить обученные модели в models/checkpoints/",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="при оценке дополнительно сравнить детекторы и конфигурации",
    )
    return parser.parse_args(argv)


def _print_split(split: DatasetSplit) -> None:
    """Краткая сводка по разделению данных."""
    train_normal = int((split.y_train == 0).sum())
    train_attack = int((split.y_train == 1).sum())
    test_normal = int((split.y_test == 0).sum())
    test_attack = int((split.y_test == 1).sum())

    print(f"\n[Data] Признаков:          {split.n_features}")
    print(f"[Data] Обучающая выборка:  {len(split.y_train):>4} окон "
          f"(норма {train_normal}, атаки {train_attack})")
    print(f"[Data] Тестовая выборка:   {len(split.y_test):>4} окон "
          f"(норма {test_normal}, атаки {test_attack})")

    balance = split.class_balance("train")
    summary = ", ".join(f"{name}={count}" for name, count in sorted(balance.items()))
    print(f"[Data] Классы (train):     {summary}")


# =============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# =============================================================================

def main(argv: list[str] | None = None) -> int:
    """
    Главная функция программы.

    Без флагов только инициализирует систему. Обучение и оценка выполняются
    исключительно при явном указании ``--train`` и/или ``--evaluate``.
    """
    args = parse_args(argv)
    components = initialize_system()

    # Оценка без обучения бессмысленна — проверяем до чтения данных
    if args.evaluate and not args.train and not components["rf_detector"].is_fitted:
        print("\n[x] Модели не обучены: запустите сначала с --train.", file=sys.stderr)
        return 1

    if not args.train and not args.evaluate:
        print("\n" + "=" * 70)
        print("  Система инициализирована. Обучение НЕ запускалось.")
        print("  Обучение:    python main.py --train")
        print("  Обучение + оценка: python main.py --train --evaluate")
        print("=" * 70)
        return 0

    # === Данные ===
    print(f"[Data] Чтение таблицы признаков: {args.data}")
    split = split_dataset(args.data, test_size=args.test_size, seed=args.seed)
    _print_split(split)

    # === Обучение ===
    if args.train:
        X_normal = split.X_train[split.y_train == 0]
        train_models(
            components,
            split.X_train,
            split.y_train,
            X_normal,
            feature_names=split.feature_names,
            save_dir=str(Path(CONFIG.paths.models_dir) / "checkpoints")
            if args.save_models
            else None,
        )

    # === Оценка ===
    if args.evaluate:
        evaluate_system(
            components,
            split.X_test,
            split.y_test,
            feature_names=split.feature_names,
            compare=args.compare,
        )

    return 0


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

if __name__ == "__main__":
    sys.exit(main())


# ======================================================================
