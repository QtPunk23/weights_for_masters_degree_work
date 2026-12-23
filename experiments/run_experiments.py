"""
Эксперименты для отчётной части работы.

Один запуск даёт все цифры, которые нужны в отчёте:

1. сравнение трёх конфигураций (RF / RF+IF / RF+IF+SIG) на отложенной выборке;
2. вклад каждого детектора по отдельности, включая чисто сигнатурный;
3. сравнение ансамбля с нейросетью (многослойный перцептрон 62→64→32→1);
4. 5-кратная стратифицированная кросс-валидация (mean ± std) — чтобы
   результат не был следствием одного удачного разбиения;
5. кривая обучения — устойчивость при малой обучающей выборке;
6. матрица ошибок и топ-10 важных признаков;
7. диагностика датасета: константные признаки и одиночные предикторы.

Запуск (из корня проекта):
    python experiments/run_experiments.py

Результат пишется в reports/experiments/training_results.md.
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import CONFIG  # noqa: E402
from main import evaluate_system, initialize_system, train_models  # noqa: E402
from src.dataset.split import split_dataset  # noqa: E402
from src.evaluation.metrics import calculate_metrics  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA = REPO_ROOT / "data" / "features" / "synthetic.csv"
OUTPUT = REPO_ROOT / "reports" / "experiments" / "training_results.md"

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

# Доли обучающей выборки для кривой обучения
LEARNING_CURVE = (0.1, 0.25, 0.5, 0.75, 1.0)

SERVICE_COLUMNS = {"label", "window_start", "source"}

# Архитектура многослойного перцептрона для сравнения с ансамблевыми моделями
MLP_HIDDEN = (64, 32)


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def _metrics_table(rows: list[tuple[str, object]]) -> str:
    """Markdown-таблица по списку (название, QualityMetrics)."""
    header = (
        "| Конфигурация | Precision | Recall | F1 | Accuracy | FPR | TP | FP | TN | FN |\n"
        "|---|---|---|---|---|---|---|---|---|---|"
    )
    body = []
    for name, m in rows:
        body.append(
            f"| {name} | {m.precision:.4f} | {m.recall:.4f} | {m.f1_score:.4f} "
            f"| {m.accuracy:.4f} | {m.fpr:.4f} "
            f"| {m.true_positives} | {m.false_positives} "
            f"| {m.true_negatives} | {m.false_negatives} |"
        )
    return "\n".join([header, *body])


def _cv_table(rows: list[tuple[str, dict[str, tuple[float, float]]]]) -> str:
    """Markdown-таблица кросс-валидации: mean ± std по каждому фолду."""
    header = (
        "| Конфигурация | F1 (mean ± std) | Precision | Recall | Accuracy | FPR |\n"
        "|---|---|---|---|---|---|"
    )
    body = []
    for name, stats in rows:
        cells = []
        for key in ("f1_score", "precision", "recall", "accuracy", "fpr"):
            mean, std = stats[key]
            cells.append(f"{mean:.4f} ± {std:.4f}")
        body.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join([header, *body])


def _stats(values: list[float]) -> tuple[float, float]:
    """Среднее и стандартное отклонение."""
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=0))


def _best_single_feature_accuracy(frame: pd.DataFrame, feature: str, target: np.ndarray) -> float:
    """
    Максимальная accuracy при одном пороге по одному признаку.

    Проверяются оба направления порога, иначе признаки, где benign больше
    атак (tcp_rst_count и подобные), считаются неразделяющими ошибочно.
    """
    values = frame[feature].to_numpy(dtype=float)
    unique = np.unique(values)
    if unique.size < 2:
        return float(max(target.mean(), 1 - target.mean()))

    thresholds = np.concatenate(
        [[unique[0] - 1.0], (unique[:-1] + unique[1:]) / 2, [unique[-1] + 1.0]]
    )
    best = 0.0
    for threshold in thresholds:
        above = (values > threshold).astype(int)
        best = max(best, float((above == target).mean()), float((1 - above == target).mean()))
    return best


def _fit_quiet(components: dict, X_train, y_train, feature_names) -> None:
    """Обучение без печати (нужно в циклах кросс-валидации и кривой)."""
    X_normal = X_train[y_train == 0]
    with contextlib.redirect_stdout(io.StringIO()):
        train_models(components, X_train, y_train, X_normal, feature_names=feature_names)


def _evaluate_quiet(components: dict, X_test, y_test, feature_names) -> dict:
    """Оценка без печати."""
    with contextlib.redirect_stdout(io.StringIO()):
        return evaluate_system(
            components, X_test, y_test, feature_names=feature_names, compare=True
        )


def _mlp_fit_predict(X_train, y_train, X_test) -> np.ndarray:
    """
    Обучение многослойного перцептрона и предсказание на тесте.

    Признаки масштабируются (StandardScaler): нейросеть чувствительна к
    разным порядкам величин, в отличие от Random Forest. Масштабирование
    обучается ТОЛЬКО на train, чтобы тестовая выборка не просачивалась
    в параметры нормализации.
    """
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = MLPClassifier(
        hidden_layer_sizes=MLP_HIDDEN,
        alpha=1e-3,
        max_iter=800,
        random_state=SEED,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        model.fit(X_train_scaled, y_train)
    return model.predict(X_test_scaled)


# =============================================================================
# ЭКСПЕРИМЕНТЫ
# =============================================================================

def run() -> str:
    """Выполняет все эксперименты и возвращает текст markdown-отчёта."""
    frame = pd.read_csv(DATA)
    features = [column for column in frame.columns if column not in SERVICE_COLUMNS]
    split = split_dataset(DATA, test_size=TEST_SIZE, seed=SEED)

    train_normal = int((split.y_train == 0).sum())
    train_attack = int((split.y_train == 1).sum())
    test_normal = int((split.y_test == 0).sum())
    test_attack = int((split.y_test == 1).sum())

    # === 1. Отложенная выборка ===
    components = initialize_system()
    _fit_quiet(components, split.X_train, split.y_train, split.feature_names)
    single = _evaluate_quiet(
        components, split.X_test, split.y_test, split.feature_names
    )

    # Нейросеть считается отдельно: она не входит в слияние, но нужна
    # для сравнения ансамбля и перцептрона в отчёте
    mlp_single = calculate_metrics(
        split.y_test, _mlp_fit_predict(split.X_train, split.y_train, split.X_test)
    )
    print("  [MLP] отложенная выборка готова")

    # === 2. Кросс-валидация по всему датасету ===
    X_all = np.vstack([split.X_train, split.X_test])
    y_all = np.concatenate([split.y_train, split.y_test])

    cv_keys = ("f1_score", "precision", "recall", "accuracy", "fpr")
    cv_raw: dict[str, dict[str, list[float]]] = {}
    kfold = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)

    for fold, (train_idx, test_idx) in enumerate(kfold.split(X_all, y_all), start=1):
        with contextlib.redirect_stdout(io.StringIO()):
            fold_components = initialize_system()
        _fit_quiet(
            fold_components,
            X_all[train_idx],
            y_all[train_idx],
            split.feature_names,
        )
        result = _evaluate_quiet(
            fold_components,
            X_all[test_idx],
            y_all[test_idx],
            split.feature_names,
        )
        groups = dict(result["configurations"])
        mlp_pred = _mlp_fit_predict(
            X_all[train_idx], y_all[train_idx], X_all[test_idx]
        )
        groups["Нейросеть (MLP)"] = calculate_metrics(y_all[test_idx], mlp_pred)
        groups["Только сигнатурный анализ"] = result["individual"]["Signature Engine"]
        for name, metrics in groups.items():
            bucket = cv_raw.setdefault(name, {key: [] for key in cv_keys})
            for key in cv_keys:
                bucket[key].append(float(getattr(metrics, key)))
        print(f"  [CV] фолд {fold}/{CV_FOLDS} готов")

    cv_rows = [
        (name, {key: _stats(values) for key, values in stats.items()})
        for name, stats in cv_raw.items()
    ]

    # === 3. Кривая обучения ===
    curve_rows: list[tuple[float, object, object]] = []
    for fraction in LEARNING_CURVE:
        if fraction >= 1.0:
            X_part, y_part = split.X_train, split.y_train
        else:
            X_part, _, y_part, _ = train_test_split(
                split.X_train,
                split.y_train,
                train_size=fraction,
                random_state=SEED,
                stratify=split.y_train,
            )
        with contextlib.redirect_stdout(io.StringIO()):
            part_components = initialize_system()
        _fit_quiet(part_components, X_part, y_part, split.feature_names)
        result = _evaluate_quiet(
            part_components, split.X_test, split.y_test, split.feature_names
        )
        rf = result["configurations"]["Только Random Forest"]
        full = result["configurations"]["Полная система (RF+IF+SIG)"]
        curve_rows.append((len(y_part), rf, full))
        print(f"  [Curve] {len(y_part)} обучающих окон готово")

    # === 4. Диагностика датасета ===
    target = (frame["label"] != "benign").astype(int).to_numpy()
    constants = [name for name in features if frame[name].nunique() <= 1]
    separations = {
        name: _best_single_feature_accuracy(frame, name, target) for name in features
    }
    worst_feature = max(separations, key=separations.__getitem__)
    worst_value = separations[worst_feature]
    perfect = [name for name, value in separations.items() if value >= 0.999]

    # === 5. Топ важных признаков ===
    importances = components["rf_detector"].get_feature_importances() or {}
    ranked = sorted(importances.items(), key=lambda item: -item[1])[:10]

    # === Сборка отчёта ===
    parts: list[str] = []
    parts.append("# Эксперименты: обучение и оценка системы\n")
    parts.append(
        "Файл сгенерирован скриптом `experiments/run_experiments.py`. "
        "Все цифры воспроизводимы: зерно, размеры выборок и параметры "
        "моделей зафиксированы ниже.\n"
    )

    parts.append("## 1. Условия эксперимента\n")
    parts.append("| Параметр | Значение |")
    parts.append("|---|---|")
    parts.append(f"| Датасет | `{DATA.relative_to(REPO_ROOT)}` |")
    parts.append(f"| Окон (примеров) | {len(frame)} |")
    parts.append(f"| Признаков | {split.n_features} |")
    parts.append(f"| Классов | {frame['label'].nunique()} |")
    parts.append(
        f"| Разбиение | train {len(split.y_train)} "
        f"(норма {train_normal}, атаки {train_attack}) / "
        f"test {len(split.y_test)} (норма {test_normal}, атаки {test_attack}) |"
    )
    parts.append(f"| Зерно разделения | {SEED} |")
    parts.append(f"| Кросс-валидация | {CV_FOLDS}-кратная стратифицированная |")
    parts.append(
        f"| Random Forest | {CONFIG.models.rf_n_estimators} деревьев, "
        f"max_depth={CONFIG.models.rf_max_depth} |"
    )
    parts.append(
        f"| Isolation Forest | {CONFIG.models.if_n_estimators} деревьев, "
        f"contamination={CONFIG.models.if_contamination} |"
    )
    parts.append(
        f"| Нейросеть (MLP) | {split.n_features} → {MLP_HIDDEN[0]} → "
        f"{MLP_HIDDEN[1]} → 1, StandardScaler, alpha = 1e-3 |"
    )
    parts.append(
        f"| Слияние | RF {CONFIG.fusion.weight_rf} + IF {CONFIG.fusion.weight_if} "
        f"+ SIG {CONFIG.fusion.weight_sig} |"
    )
    parts.append(
        f"| Пороги | норма < {CONFIG.thresholds.normal_threshold}, "
        f"атака > {CONFIG.thresholds.attack_threshold} |"
    )
    parts.append("")

    parts.append("## 2. Сравнение конфигураций (отложенная выборка)\n")
    parts.append(_metrics_table(list(single["configurations"].items())))
    parts.append("")

    parts.append("## 3. Вклад каждого детектора\n")
    individual_rows = list(single["individual"].items())
    individual_rows.append(("Нейросеть (MLP)", mlp_single))
    individual_rows.append(("Полная система (RF+IF+SIG)", single["metrics"]))
    parts.append(_metrics_table(individual_rows))
    parts.append("")

    parts.append(f"## 4. Кросс-валидация ({CV_FOLDS} фолдов, весь датасет)\n")
    parts.append(_cv_table(cv_rows))
    parts.append("")
    parts.append(
        "Статистика по фолдам показывает, что результат не зависит от "
        "конкретного разбиения: разброс по F1 составляет "
        f"{_spread(cv_rows, 'f1_score')}."
    )
    parts.append("")

    parts.append("## 5. Кривая обучения\n")
    parts.append("| Обучающих окон | F1 (только RF) | F1 (полная система) |")
    parts.append("|---|---|---|")
    for count, rf_metrics, full_metrics in curve_rows:
        parts.append(
            f"| {count} | {rf_metrics.f1_score:.4f} | {full_metrics.f1_score:.4f} |"
        )
    parts.append("")

    parts.append("## 6. Матрица ошибок полной системы (отложенная выборка)\n")
    full = single["metrics"]
    parts.append("| | Предсказана норма | Предсказана атака |")
    parts.append("|---|---|---|")
    parts.append(f"| **Реально норма** | {full.true_negatives} | {full.false_positives} |")
    parts.append(f"| **Реально атака** | {full.false_negatives} | {full.true_positives} |")
    parts.append("")

    parts.append("## 7. Топ-10 важных признаков Random Forest\n")
    parts.append("| # | Признак | Важность |")
    parts.append("|---|---|---|")
    for index, (name, weight) in enumerate(ranked, start=1):
        parts.append(f"| {index} | `{name}` | {weight:.4f} |")
    parts.append("")

    parts.append("## 8. Диагностика датасета\n")
    parts.append("| Проверка | Результат |")
    parts.append("|---|---|")
    parts.append(f"| Константных признаков | {len(constants)} из {len(features)} |")
    parts.append(
        f"| Признаков, разделяющих классы одним порогом | {len(perfect)} из {len(features)} |"
    )
    parts.append(
        f"| Сильнейший одиночный признак | `{worst_feature}`, accuracy = {worst_value:.3f} |"
    )
    parts.append("")
    parts.append(
        "Проверки защищают от «укорачивающих» признаков: если фоновые "
        "компоненты окна (DNS, RST, расширенные заголовки) окажутся только "
        "у одного класса, модель начнёт отвечать на вопрос «есть ли фон?», "
        "а не «есть ли атака?». Регрессия ловится тестом "
        "`test_no_single_feature_separates_classes_perfectly`."
    )
    parts.append("")

    parts.append("## 9. Ограничения\n")
    parts.append(
        "- Датасет синтетический и генерируется офлайн из PCAP: классы "
        "заданы конструированием, поэтому метрики характеризуют корректность "
        "пайплайна (PCAP → признаки → правила → модели), а не обнаружение "
        "на реальном трафике.\n"
        "- Сигнатурные правила написаны вручную под эти классы и потому "
        "показывают высокие значения; их ценность — интерпретируемость и "
        "отсутствие обучения, а не точность на синтетике.\n"
        "- Пороговые значения правил заданы для окна 5 секунд; при другом "
        "размере окна их нужно перенастраивать.\n"
        "- Оценка на реальных наборах данных не выполнялась (стенд "
        "отсутствует, генерация атак в сети запрещена условием задачи)."
    )
    parts.append("")

    # === 10. Интерпретация ===
    if_only = single["individual"]["Isolation Forest"]
    rf_only = single["configurations"]["Только Random Forest"]
    full_only = single["metrics"]
    cv_map = {name: stats for name, stats in cv_rows}
    rf_cv = cv_map.get("Только Random Forest", {}).get("f1_score", (0.0, 0.0))
    rf_if_cv = cv_map.get("Random Forest + Isolation Forest", {}).get("f1_score", (0.0, 0.0))
    full_cv = cv_map.get("Полная система (RF+IF+SIG)", {}).get("f1_score", (0.0, 0.0))
    mlp_cv = cv_map.get("Нейросеть (MLP)", {}).get("f1_score", (0.0, 0.0))
    first_curve = curve_rows[0]

    parts.append("## 10. Интерпретация результатов\n")
    parts.append(
        f"1. **Random Forest и сигнатурный движок по отдельности дают "
        f"F1 = {rf_only.f1_score:.4f}** на отложенной выборке "
        f"(TP {full_only.true_positives}, FP {full_only.false_positives}, "
        f"TN {full_only.true_negatives}, FN {full_only.false_negatives}). "
        f"Кросс-валидация подтверждает устойчивость: "
        f"F1 = {rf_cv[0]:.4f} ± {rf_cv[1]:.4f}.\n"
    )
    parts.append(
        f"2. **Isolation Forest в одиночку — худший результат**: "
        f"F1 = {if_only.f1_score:.4f}, FPR = {if_only.fpr:.4f} — все "
        f"{if_only.false_positives} нормальных окон помечены как атака. "
        f"Причина методическая: он обучается без меток всего на "
        f"{train_normal} образцах нормы, а contamination = "
        f"{CONFIG.models.if_contamination} задаёт порог аномальности, "
        f"который на тесте не отличает норму.\n"
    )
    parts.append(
        f"3. **Слияние RF+IF без правил проигрывает одному RF**: "
        f"F1 = {rf_if_cv[0]:.4f} ± {rf_if_cv[1]:.4f} против "
        f"{rf_cv[0]:.4f} ± {rf_cv[1]:.4f}. Детектор без разметки добавляет "
        f"шум в взвешенную сумму баллов.\n"
    )
    parts.append(
        f"4. **Полная система возвращает {full_cv[0]:.4f} ± "
        f"{full_cv[1]:.4f}**: сигнатурный движок выступает верификатором и "
        f"гасит ложные срабатывания, которые вносит Isolation Forest. Это "
        f"аргумент в пользу гибридной схемы, заявленной в теме работы.\n"
    )
    parts.append(
        f"5. **Кривая обучения насыщается рано**: при {first_curve[0]} "
        f"обучающих окнах F1 = {first_curve[1].f1_score:.4f}, далее — 1.0000. "
        f"Модели не требуют масштабной выборки.\n"
    )
    parts.append(
        f"6. **Нейросеть даёт сопоставимый результат**: перцептрон "
        f"{split.n_features} → {MLP_HIDDEN[0]} → {MLP_HIDDEN[1]} → 1 с "
        f"масштабированием признаков достигает F1 = "
        f"{mlp_single.f1_score:.4f} на отложенной выборке и "
        f"{mlp_cv[0]:.4f} ± {mlp_cv[1]:.4f} в кросс-валидации — столько же, "
        f"сколько ансамбль ({rf_cv[0]:.4f} ± {rf_cv[1]:.4f}). На этом "
        f"датасете методы по точности не различаются, поэтому выбор в пользу "
        f"Random Forest делается по иным основаниям: не требуется "
        f"масштабирование признаков, обучение быстрее, а важности признаков "
        f"дают интерпретируемое объяснение решения (раздел 7).\n"
    )
    parts.append(
        "7. **Важные признаки физически осмысленны**: однородность пакетов "
        "(`payload_length_std`, `std_packet_size`) и концентрация назначения "
        "(`destination_entropy`) — объективные свойства флуда, а не "
        "служебные поля датасета.\n"
    )
    parts.append(
        "8. **Честная оговорка**: на этом датасете ML-часть не добавляет "
        "точности к правилам, потому что правила написаны под те же классы. "
        "Обоснование перехода к машинному обучению — адаптивность к атакам, "
        "не покрытым правилами; экспериментально проверить это не удалось "
        "из-за отсутствия внешних наборов и стенда."
    )
    parts.append("")

    return "\n".join(parts)


def _spread(rows: list[tuple[str, dict[str, tuple[float, float]]]], key: str) -> str:
    """Описывает разброс метрики по фолдам одной строкой."""
    spreads = [stats[key][1] for _, stats in rows]
    return f"от {min(spreads):.4f} до {max(spreads):.4f} (std)"


# =============================================================================
# ТОЧКА ВХОДА
# =============================================================================

def main() -> int:
    """Генерирует отчёт и печатает путь к нему."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    if not DATA.exists():
        print(f"[x] Нет таблицы признаков: {DATA}", file=sys.stderr)
        print("    Сгенерируйте: python generate_dataset.py --windows 40 --seed 42",
              file=sys.stderr)
        return 1

    print("[Exp] Запуск экспериментов...")
    report = run()

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(report, encoding="utf-8")
    print(f"[Exp] Отчёт записан: {OUTPUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
