"""
Конфигурация системы обнаружения атак на IPv6.

Здесь собраны все настройки: размер временного окна, веса для Decision Fusion,
пороги классификации, пути к файлам. Всё в одном месте для удобства настройки.
"""

from dataclasses import dataclass, field

# =============================================================================
# НАСТРОЙКИ ВРЕМЕННЫХ ОКОН
# =============================================================================

@dataclass
class WindowConfig:
    """
    Параметры временных окон для агрегации трафика.

    Идея: мы не анализируем каждый пакет отдельно, а собираем статистику
    за определённый временной интервал (окно). Например, за 5 секунд
    считаем количество пакетов, уникальных адресов и т.д.

    Размер окна можно экспериментировать: 1, 5, 10 секунд.
    """
    # Размер временного окна в секундах
    window_size_sec: float = 5.0

    # Сдвиг окна в секундах (если равен размеру окна — окна не пересекаются)
    window_step_sec: float = 5.0

    # Допустимые размеры окна для экспериментов
    allowed_window_sizes: list[float] = field(default_factory=lambda: [1.0, 5.0, 10.0])


# =============================================================================
# НАСТРОЙКИ DECISION FUSION
# =============================================================================

@dataclass
class FusionConfig:
    """
    Веса для слияния решений трёх детекторов.

    Итоговый Risk Score вычисляется как взвешенная сумма:
        R = w_RF * P_RF + w_IF * S_IF + w_SIG * S_SIG

    где:
        P_RF  — вероятность атаки от Random Forest (0..1)
        S_IF  — оценка аномалии от Isolation Forest (0..1)
        S_SIG — оценка от сигнатурного движка (0..1)

    Веса должны в сумме давать 1.0.
    """
    # Вес Random Forest (supervised detection)
    weight_rf: float = 0.4

    # Вес Isolation Forest (unsupervised anomaly detection)
    weight_if: float = 0.3

    # Вес сигнатурного движка (deterministic detection)
    weight_sig: float = 0.3


# =============================================================================
# ПОРОГИ КЛАССИФИКАЦИИ
# =============================================================================

@dataclass
class ThresholdConfig:
    """
    Пороги для итогового Risk Score.

    Три зоны:
        R < normal_threshold      → Normal (нормальный трафик)
        normal_threshold <= R < attack_threshold → Suspicious (подозрительный)
        R >= attack_threshold     → Attack (атака)
    """
    # Порог ниже которого считаем трафик нормальным
    normal_threshold: float = 0.30

    # Порог выше которого считаем что это атака
    attack_threshold: float = 0.70


# =============================================================================
# НАСТРОЙКИ МОДЕЛЕЙ
# =============================================================================

@dataclass
class ModelConfig:
    """
    Параметры обучения моделей машинного обучения.
    """
    # Random Forest
    rf_n_estimators: int = 100          # Количество деревьев
    rf_max_depth: int = 20             # Максимальная глубина дерева
    rf_random_state: int = 42          # Seed для воспроизводимости

    # Isolation Forest
    if_n_estimators: int = 100         # Количество деревьев
    if_contamination: float = 0.05     # Ожидаемая доля выбросов
    if_random_state: int = 42

    # One-Class SVM (сравнительная 模型)
    svm_nu: float = 0.05               # Параметр nu (доля выбросов)
    svm_kernel: str = "rbf"            # Ядро
    svm_gamma: float = 0.1             # Коэффициент gamma

    # LOF (сравнительная модель)
    lof_n_neighbors: int = 20          # Количество соседей
    lof_contamination: float = 0.05    # Доля выбросов


# =============================================================================
# НАСТРОЙКИ АДАПТИВНОГО МОДУЛЯ
# =============================================================================

@dataclass
class AdaptationConfig:
    """
    Параметры адаптации порогов и генерации новых сигнатур.
    """
    # Коэффициент экспоненциального сглаживания (0..1)
    # Чем ближе к 1, тем быстрее система реагирует на изменения
    ewma_alpha: float = 0.3

    # Количество стандартных отклонений для порога (tau = mu + k*sigma)
    threshold_k: float = 3.0

    # Минимальное количество аномалий для формирования кандидата сигнатуры
    min_anomalies_for_candidate: int = 5

    # Минимальная частота обнаружения для активации нового правила
    min_detection_rate_for_activation: float = 0.8

    # Максимальный уровень ложных срабатываний для активации
    max_false_positive_rate: float = 0.05


# =============================================================================
# ПУТИ К ФАЙЛАМ
# =============================================================================

@dataclass
class PathConfig:
    """
    Пути к директориям и файлам проекта.
    """
    # Директории данных
    data_raw_public: str = "data/raw/public_ipv6"
    data_raw_lab: str = "data/raw/laboratory"
    data_processed: str = "data/processed"
    data_features: str = "data/features"

    # Директория моделей
    models_dir: str = "models"

    # Директория preprocessing
    preprocessing_dir: str = "preprocessing"

    # Директории сигнатур
    rules_manual: str = "rules/manual"
    rules_generated: str = "rules/generated"

    # Директории атак (для генерации трафика)
    attacks_icmpv6: str = "attacks/icmpv6"
    attacks_nd: str = "attacks/nd"
    attacks_ra: str = "attacks/ra"
    attacks_fragmentation: str = "attacks/fragmentation"
    attacks_scanning: str = "attacks/scanning"

    # Директории результатов
    notebooks_dir: str = "notebooks"
    experiments_dir: str = "experiments"


# =============================================================================
# ОСНОВНОЙ КЛАСС КОНФИГУРАЦИИ
# =============================================================================

@dataclass
class SystemConfig:
    """
    Главный конфигуратор системы.

    Объединяет все настройки в одном месте для удобства.
    """
    # Название системы
    system_name: str = "IPv6 Adaptive Intrusion Detection System"

    # Версия
    version: str = "0.1.0"

    # Подсистемы
    window: WindowConfig = field(default_factory=WindowConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    adaptation: AdaptationConfig = field(default_factory=AdaptationConfig)
    paths: PathConfig = field(default_factory=PathConfig)

    # Отладочный режим (больше логов)
    debug: bool = True


# Создаём глобальный экземпляр конфигурации (синглтон)
# Импортируйте config в любом модуле:  from config import CONFIG
CONFIG = SystemConfig()


# ======================================================================
