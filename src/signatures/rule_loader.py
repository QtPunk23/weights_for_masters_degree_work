"""
Модуль загрузки сигнатур (правил) из JSON-файлов.

Сигнатуры хранятся в виде JSON-файлов в директории rules/.
Каждый файл содержит список правил для определённого типа атак.

Преимущества хранения правил в JSON:
- Легко добавлять новые правила без изменения кода
- Легко версионировать
- Легко проверять и тестировать
- Можно генерировать автоматически (Adaptive Module)
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Any

# =============================================================================
# КЛАСС ДЛЯ ПРЕДСТАВЛЕНИЯ ОДНОГО ПРАВИЛА
# =============================================================================

@dataclass
class SignatureRule:
    """
    Одно сигнатурное правило.

    Правило состоит из:
    - Уникальный идентификатор
    - Название и описание
    - Условия (все должны выполняться — логика AND)
    - Уровень критичности (severity)
    - Флаг включения/выключения
    """
    # Уникальный идентификатор правила (например, "RA-001")
    id: str

    # Человекочитаемое название
    name: str

    # Описание что обнаруживает правило
    description: str

    # Протокол (например, "ICMPv6", "TCP", "UDP")
    protocol: str

    # Список условий (все должны выполняться)
    # Каждое условие — словарь с полями:
    #   - feature: название признака
    #   - operator: оператор сравнения (">", "<", "==", ">=", "<=", "in")
    #   - value: пороговое значение
    conditions: list[dict[str, Any]] = field(default_factory=list)

    # Уровень критичности: "low", "medium", "high", "critical"
    severity: str = "medium"

    # Включено ли правило
    enabled: bool = True

    # Версия правила (для отслеживания изменений)
    version: int = 1

    # Источник правила ("manual" или "generated")
    source: str = "manual"

    def to_dict(self) -> dict[str, Any]:
        """Сериализация правила в словарь (для сохранения в JSON)."""
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "protocol": self.protocol,
            "conditions": self.conditions,
            "severity": self.severity,
            "enabled": self.enabled,
            "version": self.version,
            "source": self.source,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> SignatureRule:
        """Создание правила из словаря (при загрузке из JSON)."""
        return SignatureRule(
            id=data["id"],
            name=data.get("name", ""),
            description=data.get("description", ""),
            protocol=data.get("protocol", ""),
            conditions=data.get("conditions", []),
            severity=data.get("severity", "medium"),
            enabled=data.get("enabled", True),
            version=data.get("version", 1),
            source=data.get("source", "manual"),
        )


# =============================================================================
# КЛАСС ДЛЯ ЗАГРУЗКИ ПРАВИЛ ИЗ ФАЙЛОВ
# =============================================================================

class RuleLoader:
    """
    Загрузка сигнатурных правил из JSON-файлов.

    Поддерживает:
    - Загрузку из одного файла
    - Загрузку всех правил из директории
    - Фильтрацию по протоколу, критичности, источнику
    """

    def __init__(self, rules_dir: str = "rules/manual"):
        """
        Инициализация загрузчика.

        Аргументы:
            rules_dir: путь к директории с JSON-файлами правил
        """
        self.rules_dir = rules_dir
        self.rules: list[SignatureRule] = []

    def load_all(self) -> list[SignatureRule]:
        """
        Загрузка всех правил из директории.

        Возвращает:
            Список всех загруженных правил
        """
        self.rules = []

        if not os.path.isdir(self.rules_dir):
            print(f"[RuleLoader] Директория не найдена: {self.rules_dir}")
            return self.rules

        # Ищем все JSON-файлы в директории
        for filename in os.listdir(self.rules_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(self.rules_dir, filename)
                self._load_file(filepath)

        print(f"[RuleLoader] Загружено правил: {len(self.rules)}")
        return self.rules

    def _load_file(self, filepath: str):
        """
        Загрузка правил из одного JSON-файла.

        Аргументы:
            filepath: путь к JSON-файлу
        """
        try:
            with open(filepath, encoding='utf-8') as f:
                data = json.load(f)

            # Файл может содержать одно правило или список правил
            if isinstance(data, list):
                for rule_data in data:
                    rule = SignatureRule.from_dict(rule_data)
                    self.rules.append(rule)
            elif isinstance(data, dict):
                rule = SignatureRule.from_dict(data)
                self.rules.append(rule)

            print(f"[RuleLoader] Загружен файл: {filepath}")

        except json.JSONDecodeError as e:
            print(f"[RuleLoader] Ошибка парсинга JSON в {filepath}: {e}")
        except Exception as e:
            print(f"[RuleLoader] Ошибка загрузки {filepath}: {e}")

    def get_rules(
        self,
        protocol: str | None = None,
        severity: str | None = None,
        source: str | None = None,
        enabled_only: bool = True,
    ) -> list[SignatureRule]:
        """
        Получение правил с фильтрацией.

        Аргументы:
            protocol: фильтр по протоколу
            severity: фильтр по критичности
            source: фильтр по источнику ("manual" или "generated")
            enabled_only: возвращать только включённые правила

        Возвращает:
            Список правил, удовлетворяющих фильтрам
        """
        filtered = self.rules

        if enabled_only:
            filtered = [r for r in filtered if r.enabled]

        if protocol:
            filtered = [r for r in filtered if r.protocol == protocol]

        if severity:
            filtered = [r for r in filtered if r.severity == severity]

        if source:
            filtered = [r for r in filtered if r.source == source]

        return filtered

    def get_rule_by_id(self, rule_id: str) -> SignatureRule | None:
        """
        Поиск правила по идентификатору.

        Аргументы:
            rule_id: идентификатор правила (например, "RA-001")

        Возвращает:
            Найденное правило или None
        """
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None

    def add_rule(self, rule: SignatureRule):
        """
        Добавление нового правила (например, сгенерированного Adaptive Module).

        Аргументы:
            rule: новое правило
        """
        self.rules.append(rule)
        print(f"[RuleLoader] Добавлено правило: {rule.id}")

    def save_rule(self, rule: SignatureRule, filepath: str):
        """
        Сохранение правила в JSON-файл.

        Аргументы:
            rule: правило для сохранения
            filepath: путь к файлу
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(rule.to_dict(), f, indent=2, ensure_ascii=False)
        print(f"[RuleLoader] Правило сохранено: {filepath}")


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def create_default_rules() -> list[SignatureRule]:
    """
    Создание набора правил по умолчанию.

    Эти правила используются как стартовый набор для системы.
    В реальной системе они загружаются из JSON-файлов.

    Возвращает:
        Список правил по умолчанию
    """
    rules = [
        # === ICMPv6 Flood ===
        SignatureRule(
            id="ICMPv6-FLOOD-001",
            name="ICMPv6 Echo Request Flood",
            description="Обнаружение флуд-атаки на основе ICMPv6 Echo Request",
            protocol="ICMPv6",
            conditions=[
                {"feature": "echo_request_count", "operator": ">", "value": 1000},
                {"feature": "echo_ratio", "operator": ">", "value": 10.0},
            ],
            severity="high",
        ),

        # === Neighbor Discovery Anomaly ===
        SignatureRule(
            id="ND-ANOMALY-001",
            name="Neighbor Solicitation Flood",
            description="Обнаружение аномального количества Neighbor Solicitation",
            protocol="ICMPv6",
            conditions=[
                {"feature": "neighbor_solicitation_count", "operator": ">", "value": 500},
                {"feature": "ns_to_na_ratio", "operator": ">", "value": 5.0},
            ],
            severity="high",
        ),

        # === Router Advertisement Anomaly ===
        SignatureRule(
            id="RA-ANOMALY-001",
            name="Router Advertisement Flood",
            description="Обнаружение флуд-атаки на основе Router Advertisement",
            protocol="ICMPv6",
            conditions=[
                {"feature": "ra_count", "operator": ">", "value": 100},
                {"feature": "unique_ra_sources", "operator": ">", "value": 5},
            ],
            severity="critical",
        ),

        # === Fragmentation Attack ===
        SignatureRule(
            id="FRAG-ATTACK-001",
            name="Abnormal Fragmentation",
            description="Обнаружение аномальной фрагментации пакетов",
            protocol="IPv6",
            conditions=[
                {"feature": "fragment_rate", "operator": ">", "value": 0.5},
                {"feature": "fragment_count", "operator": ">", "value": 100},
            ],
            severity="high",
        ),

        # === Scanning ===
        SignatureRule(
            id="SCAN-001",
            name="IPv6 Network Scanning",
            description="Обнаружение сканирования сети",
            protocol="IPv6",
            conditions=[
                {"feature": "unique_destination_ports", "operator": ">", "value": 100},
                {"feature": "destinations_per_source", "operator": ">", "value": 50},
            ],
            severity="medium",
        ),
    ]

    return rules
