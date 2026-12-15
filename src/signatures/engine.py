"""
Модуль сигнатурного движка (Signature Engine).

Сигнатурный движок — это детерминированный детектор, который проверяет
соответствие трафика заранее определённым правилам (сигнатурам).

В отличие от ML-моделей, сигнатурный движок:
- Не обучается
- Работает по явным правилам (if-then)
- Даёт бинарный результат: совпадение (1) или нет (0)
- Легко интерпретируется

В нашей системе сигнатурный движок дополняет ML-модели:
- ML находит сложные паттерны
- Сигнатуры быстро ловят известные атаки
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.signatures.rule_loader import RuleLoader, SignatureRule, create_default_rules

# =============================================================================
# КЛАСС ДЛЯ РЕЗУЛЬТАТА ПРОВЕРКИ СИГНАТУР
# =============================================================================

@dataclass
class SignatureMatch:
    """
    Результат проверки сигнатур.

    Содержит информацию о том, какое правило сработало,
    и с какой критичностью.
    """
    # Сработало ли какое-либо правило
    matched: bool = False

    # Список сработавших правил
    matched_rules: list[SignatureRule] = field(default_factory=list)

    # Максимальная критичность среди сработавших правил
    max_severity: str = "none"

    # Общая оценка сигнатурного движка (0..1)
    # Вычисляется на основе критичности сработавших правил
    signature_score: float = 0.0

    # Подробная информация (для логирования)
    details: dict[str, Any] = field(default_factory=dict)


# =============================================================================
# КЛАСС СИГНАТУРНОГО ДВИЖКА
# =============================================================================

class SignatureEngine:
    """
    Сигнатурный движок для обнаружения известных атак.

    Принимает вектор признаков и проверяет его по всем загруженным правилам.
    Возвращает SignatureMatch с результатами.

    Пример использования:
        engine = SignatureEngine()
        engine.load_rules()
        result = engine.check(features)
    """

    # Маппинг критичности на числовые значения
    SEVERITY_SCORES = {
        "none": 0.0,
        "low": 0.25,
        "medium": 0.5,
        "high": 0.75,
        "critical": 1.0,
    }

    def __init__(self, rules_dir: str = "rules/manual"):
        """
        Инициализация сигнатурного движка.

        Аргументы:
            rules_dir: путь к директории с JSON-файлами правил
        """
        self.rules_dir = rules_dir
        self.rules: list[SignatureRule] = []
        self.rule_loader = RuleLoader(rules_dir)

        # Счётчики
        self.check_count = 0
        self.match_count = 0

    def load_rules(self):
        """
        Загрузка правил из JSON-файлов.

        Если файлы не найдены, используются правила по умолчанию.
        """
        self.rules = self.rule_loader.load_all()

        # Если правила не загружены, используем правила по умолчанию
        if not self.rules:
            print(
                "[SignatureEngine] Правила не загружены из файлов, "
                "используем правила по умолчанию"
            )
            self.rules = create_default_rules()

        print(f"[SignatureEngine] Загружено правил: {len(self.rules)}")

    def add_rule(self, rule: SignatureRule):
        """
        Добавление нового правила (например, сгенерированного Adaptive Module).

        Аргументы:
            rule: новое правило
        """
        self.rules.append(rule)
        self.rule_loader.add_rule(rule)
        print(f"[SignatureEngine] Добавлено правило: {rule.id}")

    def check(
        self, features: list[float], feature_names: list[str] | None = None
    ) -> SignatureMatch:
        """
        Проверка вектора признаков по всем правилам.

        Аргументы:
            features: вектор признаков (список чисел)
            feature_names: названия признаков (если не заданы, используются индексы)

        Возвращает:
            SignatureMatch с результатами проверки
        """
        self.check_count += 1

        # Если названия признаков не заданы, создаём индексы
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(features))]

        # Создаём словарь признаков для быстрого доступа
        feature_dict = dict(zip(feature_names, features, strict=False))

        # Проверяем по всем правилам
        matched_rules = []
        max_severity = "none"

        for rule in self.rules:
            if not rule.enabled:
                continue

            if self._check_rule(rule, feature_dict):
                matched_rules.append(rule)

                # Обновляем максимальную критичность
                if (
                    self.SEVERITY_SCORES.get(rule.severity, 0)
                    > self.SEVERITY_SCORES.get(max_severity, 0)
                ):
                    max_severity = rule.severity

        # Вычисляем общую оценку
        if matched_rules:
            self.match_count += 1
            signature_score = self.SEVERITY_SCORES.get(max_severity, 0.5)
        else:
            signature_score = 0.0

        return SignatureMatch(
            matched=len(matched_rules) > 0,
            matched_rules=matched_rules,
            max_severity=max_severity,
            signature_score=signature_score,
            details={
                "total_rules_checked": len(self.rules),
                "matched_rules_count": len(matched_rules),
                "matched_rule_ids": [r.id for r in matched_rules],
            }
        )

    def _check_rule(self, rule: SignatureRule, feature_dict: dict[str, float]) -> bool:
        """
        Проверка одного правила.

        Все условия правила должны выполняться (логика AND).

        Аргументы:
            rule: правило для проверки
            feature_dict: словарь признаков {название: значение}

        Возвращает:
            True если все условия выполнены, иначе False
        """
        for condition in rule.conditions:
            feature_name = condition.get("feature")
            operator = condition.get("operator")
            value = condition.get("value")

            # Получаем значение признака
            feature_value = feature_dict.get(feature_name)

            if feature_value is None:
                # Признак не найден — правило не срабатывает
                return False

            # Проверяем условие
            if not self._evaluate_condition(feature_value, operator, value):
                return False

        # Все условия выполнены
        return True

    def _evaluate_condition(self, value: float, operator: str, threshold: Any) -> bool:
        """
        Вычисление одного условия.

        Аргументы:
            value: значение признака
            operator: оператор сравнения (">", "<", "==", ">=", "<=", "in")
            threshold: пороговое значение

        Возвращает:
            True если условие выполнено, иначе False
        """
        if operator == ">":
            return value > threshold
        elif operator == "<":
            return value < threshold
        elif operator == "==":
            return value == threshold
        elif operator == ">=":
            return value >= threshold
        elif operator == "<=":
            return value <= threshold
        elif operator == "in":
            # Проверка вхождения в список/диапазон
            if isinstance(threshold, (list, tuple)):
                return value in threshold
            return False
        else:
            # Неизвестный оператор — условие не выполнено
            return False

    def get_stats(self) -> dict[str, Any]:
        """
        Получение статистики работы движка.

        Возвращает:
            Словарь со статистикой
        """
        return {
            "total_checks": self.check_count,
            "total_matches": self.match_count,
            "match_rate": self.match_count / self.check_count if self.check_count > 0 else 0.0,
            "rules_loaded": len(self.rules),
        }


# ======================================================================
