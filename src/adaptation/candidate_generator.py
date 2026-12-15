"""
Модуль генерации кандидатов сигнатур (Candidate Generator).

Это одна из самых интересных частей системы. Идея:

1. Система обнаружила неизвестную аномалию (нет сигнатуры, но IF высокий)
2. Система сохраняет такую аномалию
3. Если похожие аномалии повторяются — формируется кандидат сигнатуры
4. Кандидат проходит валидацию (проверку на исторических данных)
5. Если валидация успешна — сигнатура активируется

Формула для проверки повторяемости:
    Если N аномалий имеют похожие значения признаков,
    то мы можем сформировать новое правило.

Пример:
    Обнаружено 5 аномалий, у всех:
    - ra_count > 80
    - unique_ra_sources > 3
    - router_lifetime_mean < 10

    → Кандидат сигнатуры:
    IF ra_count > 80 AND unique_ra_sources > 3 AND router_lifetime_mean < 10
    THEN alert
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.fusion.risk_score import DetectionEvent
from src.signatures.rule_loader import SignatureRule

# =============================================================================
# КЛАСС ДЛЯ ХРАНЕНИЯ АНОМАЛИИ
# =============================================================================

@dataclass
class AnomalyRecord:
    """
    Запись об одной аномалии (для анализа повторяемости).
    """
    # Время обнаружения
    timestamp: float

    # Вектор признаков
    features: list[float]

    # Названия признаков
    feature_names: list[str] = field(default_factory=list)

    # Оценка аномалии
    anomaly_score: float = 0.0

    # Сработавшие правила (если есть)
    matched_rules: list[str] = field(default_factory=list)


# =============================================================================
# КЛАСС ДЛЯ КАНДИДАТА СИГНАТУРЫ
# =============================================================================

@dataclass
class CandidateSignature:
    """
    Кандидат в сигнатуры (проходит валидацию перед активацией).
    """
    # Уникальный идентификатор кандидата
    candidate_id: str

    # Название
    name: str

    # Описание
    description: str

    # Протокол
    protocol: str

    # Условия (формат как у SignatureRule)
    conditions: list[dict[str, Any]] = field(default_factory=list)

    # Критичность (по умолчанию medium)
    severity: str = "medium"

    # Сколько раз кандидат обнаружен
    occurrence_count: int = 0

    # Обнаружен ли кандидат впервые
    first_seen: float | None = None

    # Последний раз обнаружен
    last_seen: float | None = None

    # Результат валидации
    validation_result: dict[str, Any] | None = None

    # Статус: "pending", "validated", "rejected", "active"
    status: str = "pending"

    def to_rule(self) -> SignatureRule:
        """
        Преобразование кандидата в полноценное правило.

        Возвращает:
            SignatureRule для добавления в систему
        """
        return SignatureRule(
            id=self.candidate_id,
            name=self.name,
            description=self.description,
            protocol=self.protocol,
            conditions=self.conditions,
            severity=self.severity,
            enabled=False,  # Пока не активировано
            version=1,
            source="generated",
        )


# =============================================================================
# КЛАСС ДЛЯ ГЕНЕРАЦИИ КАНДИДАТОВ
# =============================================================================

class CandidateGenerator:
    """
    Генератор кандидатов сигнатур из повторяющихся аномалий.

    Логика работы:
    1. Собираем аномалии (DetectionEvent с adaptation_candidate=True)
    2. Анализируем какие признаки повторяются
    3. Формируем кандидат сигнатуры
    4. Валидируем на исторических данных
    5. Если валидация успешна — активируем

    Пример использования:
        generator = CandidateGenerator(min_occurrences=5)
        generator.add_anomaly(event)
        candidates = generator.generate_candidates()
    """

    def __init__(
        self,
        min_occurrences: int = 5,
        feature_names: list[str] | None = None,
    ):
        """
        Инициализация генератора.

        Аргументы:
            min_occurrences: минимальное количество повторений для генерации кандидата
            feature_names: названия признаков
        """
        self.min_occurrences = min_occurrences
        self.feature_names = feature_names or []

        # Список всех собранных аномалий
        self.anomalies: list[AnomalyRecord] = []

        # Сгенерированные кандидаты
        self.candidates: list[CandidateSignature] = []

        print(f"[CandidateGenerator] Инициализирован (min_occurrences={min_occurrences})")

    def add_anomaly(self, event: DetectionEvent, feature_names: list[str]):
        """
        Добавление новой аномалии для анализа.

        Аргументы:
            event: событие обнаружения
            feature_names: названия признаков
        """
        if not event.adaptation_candidate:
            return  # Не кандидат для адаптации

        # Создаём запись об аномалии
        record = AnomalyRecord(
            timestamp=event.timestamp,
            features=event.features,
            feature_names=feature_names,
            anomaly_score=event.isolation_score,
            matched_rules=event.matched_rules,
        )

        self.anomalies.append(record)
        self.feature_names = feature_names

        print(f"[CandidateGenerator] Добавлена аномалия #{len(self.anomalies)} "
              f"(isolation_score={event.isolation_score:.4f})")

    def generate_candidates(self) -> list[CandidateSignature]:
        """
        Генерация кандидатов сигнатур из собранных аномалий.

        Анализирует все собранные аномалии и ищет повторяющиеся паттерны.

        Возвращает:
            Список сгенерированных кандидатов
        """
        if len(self.anomalies) < self.min_occurrences:
            print(f"[CandidateGenerator] Недостаточно аномалий: "
                  f"{len(self.anomalies)}/{self.min_occurrences}")
            return []

        print(f"[CandidateGenerator] Анализ {len(self.anomalies)} аномалий...")

        # Находим повторяющиеся паттерны
        patterns = self._find_common_patterns()

        # Формируем кандидатов
        new_candidates = []
        for pattern in patterns:
            if pattern["count"] >= self.min_occurrences:
                candidate = self._create_candidate(pattern)
                if candidate:
                    new_candidates.append(candidate)
                    self.candidates.append(candidate)

        print(f"[CandidateGenerator] Сгенерировано кандидатов: {len(new_candidates)}")
        return new_candidates

    def _find_common_patterns(self) -> list[dict[str, Any]]:
        """
        Поиск повторяющихся паттернов среди аномалий.

        Возвращает:
            Список паттернов с указанием количества повторений
        """
        if not self.anomalies or not self.feature_names:
            return []

        patterns = []

        # Для каждого признака ищем диапазон значений
        for i, name in enumerate(self.feature_names):
            # Собираем все значения этого признака
            values = [a.features[i] for a in self.anomalies if len(a.features) > i]

            if not values:
                continue

            # Вычисляем среднее и стандартное отклонение
            mean_val = np.mean(values)
            std_val = np.std(values)

            # Если значения достаточно похожи (низкий коэффициент вариации)
            # и они аномально высокие
            cv = std_val / mean_val if mean_val > 0 else float('inf')

            if cv < 0.5 and mean_val > 0:  # Коэффициент вариации < 50%
                patterns.append({
                    "feature_name": name,
                    "feature_index": i,
                    "mean": mean_val,
                    "std": std_val,
                    "count": len(values),
                    "operator": ">",
                    "threshold": mean_val - std_val,  # Порог чуть ниже среднего
                })

        return patterns

    def _create_candidate(self, pattern: dict[str, Any]) -> CandidateSignature | None:
        """
        Создание кандидата сигнатуры из найденного паттерна.

        Аргументы:
            pattern: найденный паттерн

        Возвращает:
            CandidateSignature или None
        """
        if pattern["count"] < self.min_occurrences:
            return None

        # Формируем уникальный идентификатор
        candidate_id = f"GENERATED-{pattern['feature_name'].upper()}-{pattern['count']}"

        # Создаём условие
        condition = {
            "feature": pattern["feature_name"],
            "operator": pattern["operator"],
            "value": pattern["threshold"],
        }

        # Создаём кандидата
        candidate = CandidateSignature(
            candidate_id=candidate_id,
            name=f"Auto-generated rule for {pattern['feature_name']}",
            description=f"Автоматически сгенерировано из {pattern['count']} повторяющихся аномалий",
            protocol="IPv6",
            conditions=[condition],
            severity="high",
            occurrence_count=pattern["count"],
            first_seen=self.anomalies[0].timestamp if self.anomalies else None,
            last_seen=self.anomalies[-1].timestamp if self.anomalies else None,
        )

        print(f"[CandidateGenerator] Создан кандидат: {candidate_id}")
        return candidate

    def validate_candidate(
        self,
        candidate: CandidateSignature,
        X_normal: np.ndarray,
        X_attack: np.ndarray,
        feature_names: list[str],
        min_detection_rate: float = 0.8,
        max_fpr: float = 0.05,
    ) -> dict[str, Any]:
        """
        Валидация кандидата на исторических данных.

        Проверяем:
        - Насколько часто кандидат срабатывает на атаке (detection rate)
        - Насколько часто кандидат срабатывает на нормальном трафике (false positive rate)

        Аргументы:
            candidate: кандидат для валидации
            X_normal: нормальный трафик (признаки)
            X_attack: атакующий трафик (признаки)
            feature_names: названия признаков
            min_detection_rate: минимальный detection rate для активации
            max_fpr: максимальный FPR для активации

        Возвращает:
            Словарь с результатами валидации
        """
        # Находим индекс признака
        feature_idx = None
        for cond in candidate.conditions:
            fname = cond.get("feature")
            if fname in feature_names:
                feature_idx = feature_names.index(fname)
                break

        if feature_idx is None:
            return {"valid": False, "reason": "Признак не найден"}

        # Проверяем на нормальном трафике
        normal_values = X_normal[:, feature_idx] if len(X_normal) > 0 else np.array([])
        normal_matches = np.sum(normal_values > candidate.conditions[0]["value"])
        fpr = normal_matches / len(normal_values) if len(normal_values) > 0 else 0.0

        # Проверяем на атакующем трафике
        attack_values = X_attack[:, feature_idx] if len(X_attack) > 0 else np.array([])
        attack_matches = np.sum(attack_values > candidate.conditions[0]["value"])
        detection_rate = attack_matches / len(attack_values) if len(attack_values) > 0 else 0.0

        # Принимаем решение
        is_valid = detection_rate >= min_detection_rate and fpr <= max_fpr

        result = {
            "valid": is_valid,
            "detection_rate": float(detection_rate),
            "false_positive_rate": float(fpr),
            "normal_matches": int(normal_matches),
            "attack_matches": int(attack_matches),
            "min_detection_rate": min_detection_rate,
            "max_fpr": max_fpr,
        }

        candidate.validation_result = result

        if is_valid:
            candidate.status = "validated"
            print(f"[CandidateGenerator] Кандидат {candidate.candidate_id} ВАЛИДИРОВАН")
            print(f"  Detection rate: {detection_rate:.2%}")
            print(f"  FPR: {fpr:.2%}")
        else:
            candidate.status = "rejected"
            print(f"[CandidateGenerator] Кандидат {candidate.candidate_id} ОТКЛОНЁН")
            print(f"  Detection rate: {detection_rate:.2%} (требуется ≥{min_detection_rate:.2%})")
            print(f"  FPR: {fpr:.2%} (допускается ≤{max_fpr:.2%})")

        return result

    def get_active_candidates(self) -> list[CandidateSignature]:
        """
        Получение всех валидированных кандидатов (готовых к активации).

        Возвращает:
            Список кандидатов со статусом "validated"
        """
        return [c for c in self.candidates if c.status == "validated"]


# ======================================================================
