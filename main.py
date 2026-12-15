"""
Главный файл системы обнаружения атак на IPv6.

Это точка входа для запуска системы. Здесь:
1. Загружаются конфигурации
2. Инициализируются все компоненты системы
3. Обучаются модели (или загружаются из файлов)
4. Запускается оценка системы

ВАЖНО: В этом файле мы НЕ запускаем обучение, чтобы не перегружать память.
Код написан для демонстрации структуры проекта.
"""

from __future__ import annotations

import sys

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
from src.evaluation.evaluation import SystemEvaluator
from src.fusion.decision_fusion import DecisionFusion
from src.fusion.risk_score import RiskScoreCalculator
from src.models.isolation_forest import IsolationForestDetector
from src.models.random_forest import RandomForestDetector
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
# ФУНКЦИЯ ДЛЯ ОБУЧЕНИЯ МОДЕЛЕЙ (ПУСТАЯ ЗАГОТОВКА)
# =============================================================================

def train_models(components: dict, X_train: np.ndarray, y_train: np.ndarray, X_normal: np.ndarray):
    """
    Обучение моделей системы.

    ВАЖНО: Эта функция НЕ вызывается автоматически, чтобы не перегружать память.
    Раскомментируйте код ниже для реального обучения.

    Аргументы:
        components: словарь с компонентами системы
        X_train: обучающие признаки (размеченные)
        y_train: метки (0 = Normal, 1 = Attack)
        X_normal: только нормальный трафик (для Isolation Forest)
    """
    print("\n[Train] ОБУЧЕНИЕ МОДЕЛЕЙ (пропущено для экономии памяти)")
    print("[Train] Для запуска обучения раскомментируйте код в main.py")
    print()

    # === Обучение Random Forest ===
    # components["rf_detector"].fit(X_train, y_train)

    # === Обучение Isolation Forest (только на нормальных данных!) ===
    # components["if_detector"].fit(X_normal)

    # === Сохранение моделей ===
    # save_model(components["rf_detector"], "models/random_forest.joblib")
    # save_model(components["if_detector"], "models/isolation_forest.joblib")

    return components


# =============================================================================
# ФУНКЦИЯ ДЛЯ ОЦЕНКИ СИСТЕМЫ (ПУСТАЯ ЗАГОТОВКА)
# =============================================================================

def evaluate_system(components: dict, X_test: np.ndarray, y_test: np.ndarray):
    """
    Оценка системы на тестовых данных.

    ВАЖНО: Эта функция НЕ вызывается автоматически.
    Раскомментируйте код ниже для реальной оценки.

    Аргументы:
        components: словарь с компонентами системы
        X_test: тестовые признаки
        y_test: истинные метки
    """
    print("\n[Evaluate] ОЦЕНКА СИСТЕМЫ (пропущена для экономии памяти)")
    print("[Evaluate] Для запуска оценки раскомментируйте код в main.py")
    print()

    # === Оценка полной системы ===
    # metrics = components["evaluator"].evaluate(X_test, y_test)

    # === Сравнение разных конфигураций ===
    # results = components["evaluator"].compare_configurations(X_test, y_test)

    return None


# =============================================================================
# ГЛАВНАЯ ФУНКЦИЯ
# =============================================================================

def main():
    """
    Главная функция программы.

    Инициализирует систему, но НЕ запускает обучение/оценку
    (чтобы не перегрузить память).
    """
    # Инициализация системы. Результат нужен ниже — в закомментированных
    # примерах обучения и оценки; сейчас они не запускаются.
    components = initialize_system()  # noqa: F841 — используется в примерах ниже

    # Пример: обучение моделей (ПРОПУЩЕНО)
    # components = train_models(components, X_train, y_train, X_normal)

    # Пример: оценка системы (ПРОПУЩЕНО)
    # metrics = evaluate_system(components, X_test, y_test)

    print("\n" + "=" * 70)
    print("  Система готова к работе!")
    print("  Обучение и оценка пропущены для экономии памяти.")
    print("  Раскомментируйте соответствующий код в main.py для запуска.")
    print("=" * 70)

    return 0


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

if __name__ == "__main__":
    sys.exit(main())


# ======================================================================
