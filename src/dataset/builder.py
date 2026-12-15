"""
Сборка матрицы признаков из PCAP-файлов по манифесту.

Конвейер: ``PCAPReader`` -> ``PacketParser`` -> ``make_windows`` ->
``FeatureExtractor``. Раньше эти три компонента существовали по отдельности,
но не были соединены — модуль закрывает этот разрыв.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.capture.pcap_reader import PCAPReader
from src.dataset.generator import Manifest, load_manifest
from src.dataset.windows import make_windows
from src.features.feature_extractor import FeatureExtractor, FeatureSchema
from src.parsing.packet_parser import PacketParser


@dataclass
class DatasetBundle:
    """Матрица признаков с метками и служебной информацией."""

    # Строки — окна, столбцы — признаки
    features: list[list[float]]

    # Метка каждого окна (класс трафика)
    labels: list[str]

    # Названия признаков в порядке столбцов
    feature_names: list[str]

    # Время начала каждого окна (Unix timestamp)
    window_starts: list[float]

    # Имя PCAP-файла, из которого взято окно
    sources: list[str]

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def classes(self) -> list[str]:
        """Уникальные классы в порядке появления."""
        return list(dict.fromkeys(self.labels))

    def to_frame(self) -> pd.DataFrame:
        """Таблица: метка, время окна, источник, затем признаки."""
        frame = pd.DataFrame(self.features, columns=self.feature_names)
        frame.insert(0, "label", self.labels)
        frame.insert(1, "window_start", self.window_starts)
        frame.insert(2, "source", self.sources)
        return frame


def build_dataset(manifest_path: str | Path) -> DatasetBundle:
    """
    Прочитать PCAP из манифеста и собрать признаки по окнам.

    Аргументы:
        manifest_path: путь к manifest.json (PCAP ищутся рядом с ним)

    Возвращает:
        DatasetBundle с признаками, метками и служебными полями

    Raises:
        FileNotFoundError: если указанный в манифесте PCAP отсутствует
        ValueError: если число окон в PCAP не совпало с манифестом
    """
    manifest_path = Path(manifest_path)
    manifest: Manifest = load_manifest(manifest_path)
    base_dir = manifest_path.parent

    schema = FeatureSchema()
    extractor = FeatureExtractor(window_size_sec=manifest.window_size_sec)
    parser = PacketParser()

    features: list[list[float]] = []
    labels: list[str] = []
    window_starts: list[float] = []
    sources: list[str] = []

    for entry in manifest.files:
        path = base_dir / entry.file
        if not path.exists():
            raise FileNotFoundError(f"PCAP из манифеста не найден: {path}")

        parsed = [parser.parse(info) for info in PCAPReader(str(path))]
        windows = make_windows(parsed, manifest.window_size_sec, t0=entry.t0)

        if len(windows) != entry.windows:
            raise ValueError(
                f"{entry.file}: в манифесте окон {entry.windows}, "
                f"при нарезке получено {len(windows)}. "
                "Манифест не соответствует содержимому PCAP."
            )

        for start, window_packets in windows:
            features.append(extractor.extract(window_packets))
            labels.append(entry.label)
            window_starts.append(start)
            sources.append(entry.file)

    return DatasetBundle(
        features=features,
        labels=labels,
        feature_names=list(schema.feature_names),
        window_starts=window_starts,
        sources=sources,
    )
