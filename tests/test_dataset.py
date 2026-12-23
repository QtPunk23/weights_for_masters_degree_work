"""
Тесты построения датасета: генерация PCAP, нарезка окон, сборка признаков.

Интеграционный тест генерирует маленький датасет (2 окна на класс) и
проверяет, что правила из ``rules/manual`` срабатывают ровно так, как
зафиксировано в ``EXPECTED_RULES``.
"""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from src.dataset.builder import build_dataset
from src.dataset.generator import DatasetGenerator, load_manifest, save_manifest
from src.dataset.synthesis import (
    EXPECTED_RULES,
    WINDOW_BUILDERS,
    solicited_node,
    stamp_window,
)
from src.dataset.windows import make_windows
from src.parsing.packet_parser import ParsedPacket
from src.signatures.engine import SignatureEngine

REPO_ROOT = Path(__file__).resolve().parents[1]
RULES_DIR = REPO_ROOT / "rules" / "manual"

# Длина вектора признаков: FeatureSchema
FEATURE_COUNT = 62


def _packet(timestamp: float) -> ParsedPacket:
    """Минимальный ParsedPacket для тестов нарезки окон."""
    return ParsedPacket(
        timestamp=timestamp,
        src_ipv6="2001:db8::1",
        dst_ipv6="2001:db8::2",
        next_header="UDP",
        hop_limit=64,
        payload_length=0,
    )


class _Stampable:
    """Объект с полем time — для проверки stamp_window без Scapy."""

    time: float = 0.0


# =============================================================================
# ГЕНЕРАЦИЯ И МАНИФЕСТ
# =============================================================================

def test_solicited_node_uses_last_24_bits():
    """Solicited-Node multicast берёт последние 24 бита цели (RFC 4861)."""
    assert solicited_node("2001:db8:1::40") == "ff02::1:ff00:0040"
    assert solicited_node("fe80::1") == "ff02::1:ff00:0001"


def test_manifest_roundtrip(tmp_path: Path):
    """Манифест переживает сохранение и загрузку без потерь."""
    generator = DatasetGenerator(tmp_path / "ds", seed=7, window_size_sec=5.0)
    written = generator.generate({"benign": 3, "nd_flood": 2})

    loaded = load_manifest(tmp_path / "ds" / "manifest.json")

    assert loaded.seed == 7
    assert loaded.window_size_sec == 5.0
    assert loaded.labels == ["benign", "nd_flood"]
    assert loaded.total_windows == 5
    assert loaded.total_packets == written.total_packets
    assert (tmp_path / "ds" / "benign.pcap").exists()
    assert (tmp_path / "ds" / "nd_flood.pcap").exists()


def test_unknown_class_rejected(tmp_path: Path):
    """Генерация по несуществующему классу падает с понятной ошибкой."""
    with pytest.raises(ValueError, match="Неизвестные классы"):
        DatasetGenerator(tmp_path / "ds").generate({"no_such_class": 1})


def test_invalid_window_size_rejected(tmp_path: Path):
    """Нулевой размер окна недопустим."""
    with pytest.raises(ValueError, match="window_size_sec"):
        DatasetGenerator(tmp_path / "ds", window_size_sec=0)


def test_same_seed_gives_same_manifest(tmp_path: Path):
    """Одинаковый seed даёт одинаковое число пакетов (воспроизводимость)."""
    first = DatasetGenerator(tmp_path / "a", seed=3).generate({"benign": 2})
    second = DatasetGenerator(tmp_path / "b", seed=3).generate({"benign": 2})
    assert first.total_packets == second.total_packets


# =============================================================================
# ОКНА И ВРЕМЯ
# =============================================================================

def test_make_windows_aligns_to_grid():
    """Окна выравниваются по сетке от t0, пустые окна не возвращаются."""
    packets = [_packet(t) for t in (10.0, 11.0, 16.5, 21.0)]

    windows = make_windows(packets, 5.0, t0=10.0)

    assert [start for start, _ in windows] == [10.0, 15.0, 20.0]
    assert [len(items) for _, items in windows] == [2, 1, 1]


def test_make_windows_without_t0_falls_back_to_first_packet():
    """Без t0 сетка выравнивается по моменту первого пакета."""
    packets = [_packet(t) for t in (100.0, 101.0, 106.0)]

    windows = make_windows(packets, 5.0)

    assert windows[0][0] == 100.0
    assert [len(items) for _, items in windows] == [2, 1]


def test_make_windows_rejects_non_positive_size():
    """Нулевой размер окна — ошибка, а не деление на ноль."""
    with pytest.raises(ValueError, match="window_size_sec"):
        make_windows([_packet(1.0)], 0.0)


def test_stamp_window_keeps_packets_inside_window():
    """Времена пакетов лежат в [start, start + window_size) и отсортированы."""
    rng = random.Random(0)
    packets = [_Stampable() for _ in range(50)]

    stamp_window(packets, rng, start=100.0, window_size=5.0)

    times = [packet.time for packet in packets]
    assert times == sorted(times)
    assert all(100.0 <= stamp < 105.0 for stamp in times)


# =============================================================================
# СБОРКА ДАТАСЕТА
# =============================================================================

@pytest.fixture(scope="module")
def small_dataset(tmp_path_factory: pytest.TempPathFactory):
    """Маленький датасет: 2 окна на каждый класс."""
    output = tmp_path_factory.mktemp("synthetic")
    DatasetGenerator(output, seed=1).generate({label: 2 for label in WINDOW_BUILDERS})
    return build_dataset(output / "manifest.json")


def test_dataset_shape(small_dataset):
    """Все окна нарезаны, векторы одинаковой длины, классы на месте."""
    assert len(small_dataset) == 2 * len(WINDOW_BUILDERS)
    assert len(small_dataset.feature_names) == FEATURE_COUNT
    assert set(small_dataset.classes) == set(WINDOW_BUILDERS)
    assert all(len(row) == FEATURE_COUNT for row in small_dataset.features)
    assert len(small_dataset.window_starts) == len(small_dataset)
    assert len(small_dataset.sources) == len(small_dataset)


def test_frame_has_label_column_first(small_dataset):
    """CSV начинается с метки, затем время окна, источник и признаки."""
    frame = small_dataset.to_frame()
    assert frame.columns[0] == "label"
    assert list(frame["label"]) == small_dataset.labels
    assert len(frame) == len(small_dataset)


def test_rules_fire_exactly_as_expected(small_dataset):
    """
    Каждый класс срабатывает ровно по ожидаемым правилам.

    На легитимном трафике — ни одного правила. На атаках — именно те,
    что перечислены в EXPECTED_RULES, без лишних.
    """
    engine = SignatureEngine(rules_dir=str(RULES_DIR))
    engine.load_rules()

    fired: dict[str, set[str]] = {}
    for features, label in zip(
        small_dataset.features, small_dataset.labels, strict=True
    ):
        match = engine.check(features, small_dataset.feature_names)
        fired.setdefault(label, set()).update(rule.id for rule in match.matched_rules)

    assert set(fired) == set(WINDOW_BUILDERS)
    for label, expected in EXPECTED_RULES.items():
        assert fired[label] == set(expected), (
            f"{label}: сработали {sorted(fired[label])}, ожидалось {sorted(expected)}"
        )


def test_build_dataset_reports_missing_pcap(tmp_path: Path):
    """Манифест на несуществующий PCAP даёт FileNotFoundError."""
    generator = DatasetGenerator(tmp_path / "ds")
    generator.generate({"benign": 1})

    # Подменяем файл на несуществующий
    (tmp_path / "ds" / "benign.pcap").unlink()
    with pytest.raises(FileNotFoundError, match="PCAP из манифеста не найден"):
        build_dataset(tmp_path / "ds" / "manifest.json")


def test_save_manifest_writes_utf8(tmp_path: Path):
    """Манифест сохраняется в UTF-8 и читается обратно."""
    generator = DatasetGenerator(tmp_path / "ds")
    manifest = generator.generate({"benign": 1})

    path = save_manifest(manifest, tmp_path / "copy.json")
    assert path.read_text(encoding="utf-8").lstrip().startswith("{")
    assert load_manifest(path).labels == ["benign"]


# =============================================================================
# ОТСУТСТВИЕ УКОРАЧИВАЮЩИХ ПРИЗНАКОВ
# =============================================================================

# Реальная таблица: python generate_dataset.py --windows 40 --seed 42
REAL_TABLE = REPO_ROOT / "data" / "features" / "synthetic.csv"

# Служебные столбцы — в признаки не входят (label — цель, source — утечка)
_SERVICE_COLUMNS = {"label", "window_start", "source"}

# Порог «идеального одиночного предиктора».
#
# До правки генератора 19 признаков из 62 разделяли benign и атаку одним
# порогом с accuracy = 1.0. Причины были две: (1) benign всегда содержал
# меньше пакетов, чем любая атака; (2) фоновые компоненты (DNS, RST,
# расширенные заголовки, RS) были ТОЛЬКО у benign. Модель в таком случае
# отвечала на вопрос «есть ли фон в окне?», а не «есть ли атака?».
_PERFECT_SEPARATION = 0.99


def _best_single_feature_accuracy(frame: pd.DataFrame, feature: str, target: np.ndarray) -> float:
    """
    Максимальная accuracy при одном пороге по одному признаку.

    Проверяются ОБА направления («выше порога = атака» и «ниже порога =
    атака»): иначе признаки, где benign больше атак (tcp_rst_count,
    has_hop_by_hop), ошибочно считаются неразделяющими.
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


@pytest.mark.skipif(not REAL_TABLE.exists(), reason="synthetic.csv ещё не сгенерирован")
def test_no_single_feature_separates_classes_perfectly():
    """
    Ни один признак не должен ОДИН разделять benign и атаку.

    Регрессия к дефекту генератора: раньше таких признаков было 19 из 62,
    и обученная модель различала классы по фоновым свойствам окна, а не
    по признакам атаки — отсюда F1 = 1.0, ничего не говорящий о системе.
    """
    frame = pd.read_csv(REAL_TABLE)
    features = [column for column in frame.columns if column not in _SERVICE_COLUMNS]
    target = (frame["label"] != "benign").astype(int).to_numpy()

    scores = {name: _best_single_feature_accuracy(frame, name, target) for name in features}
    worst_feature = max(scores, key=scores.__getitem__)
    worst = scores[worst_feature]

    assert worst < _PERFECT_SEPARATION, (
        f"Признак {worst_feature!r} один разделяет классы "
        f"(accuracy = {worst:.3f} >= {_PERFECT_SEPARATION}): модель научится "
        f"отвечать на вопрос «что в окне?», а не «есть ли атака?».\n"
        f"Топ-5: {sorted(scores.items(), key=lambda item: -item[1])[:5]}"
    )
