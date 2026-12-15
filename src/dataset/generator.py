"""
Запись окон трафика в PCAP-файлы и манифест с метками.

Метки известны по построению: файл создаётся генератором одного класса,
поэтому все окна внутри файла получают один и тот же label. Метка не
восстанавливается из трафика, а фиксируется в ``manifest.json`` рядом
с PCAP.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from scapy.utils import wrpcap

from src.dataset.synthesis import WINDOW_BUILDERS, stamp_window

# Фиксированная эпоха, чтобы файлы были воспроизводимы байт в байт
DEFAULT_BASE_TIME = 1_700_000_000.0
MANIFEST_VERSION = 1


@dataclass
class FileEntry:
    """Один PCAP-файл датасета."""

    # Имя файла относительно каталога манифеста
    file: str

    # Метка класса (ключ из WINDOW_BUILDERS)
    label: str

    # Число временных окон в файле
    windows: int

    # Число пакетов в файле
    packets: int

    # Время начала первого окна (Unix timestamp)
    t0: float


@dataclass
class Manifest:
    """Манифест сгенерированного датасета."""

    version: int = MANIFEST_VERSION
    seed: int = 42
    window_size_sec: float = 5.0
    base_time: float = DEFAULT_BASE_TIME
    generated_at: str = ""
    files: list[FileEntry] = field(default_factory=list)

    @property
    def labels(self) -> list[str]:
        """Список классов, представленных в датасете."""
        return [entry.label for entry in self.files]

    @property
    def total_windows(self) -> int:
        """Общее число окон (примеров) во всём датасете."""
        return sum(entry.windows for entry in self.files)

    @property
    def total_packets(self) -> int:
        """Общее число пакетов во всех файлах."""
        return sum(entry.packets for entry in self.files)

    def to_dict(self) -> dict[str, Any]:
        """Словарь для сериализации в JSON."""
        data = asdict(self)
        data["files"] = [asdict(entry) for entry in self.files]
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        """Восстановление манифеста из словаря."""
        payload = dict(data)
        payload["files"] = [FileEntry(**entry) for entry in payload.get("files", [])]
        return cls(**payload)


def save_manifest(manifest: Manifest, path: str | Path) -> Path:
    """Сохранить манифест в JSON (UTF-8, без экранирования кириллицы)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def load_manifest(path: str | Path) -> Manifest:
    """Загрузить манифест из JSON."""
    source = Path(path)
    return Manifest.from_dict(json.loads(source.read_text(encoding="utf-8")))


class DatasetGenerator:
    """
    Генератор PCAP-файлов по классам трафика.

    Работает офлайн: пакеты конструируются Scapy и пишутся на диск через
    ``wrpcap``. Сетевые сокеты не используются.

    Пример:
        generator = DatasetGenerator("data/processed/synthetic")
        manifest = generator.generate({"benign": 40, "icmpv6_flood": 40})
    """

    def __init__(
        self,
        output_dir: str | Path,
        window_size_sec: float = 5.0,
        seed: int = 42,
        base_time: float = DEFAULT_BASE_TIME,
    ) -> None:
        """
        Аргументы:
            output_dir: каталог для PCAP-файлов и manifest.json
            window_size_sec: размер временного окна (секунды)
            seed: зерно генерации — одинаковый seed даёт одинаковые файлы
            base_time: время начала первого окна (Unix timestamp)
        """
        if window_size_sec <= 0:
            raise ValueError(f"window_size_sec должен быть > 0, получено {window_size_sec}")

        self.output_dir = Path(output_dir)
        self.window_size_sec = window_size_sec
        self.seed = seed
        self.base_time = base_time

    def generate(self, classes: dict[str, int]) -> Manifest:
        """
        Сгенерировать PCAP-файлы и записать манифест.

        Аргументы:
            classes: соответствие «класс -> число окон в этом классе»

        Возвращает:
            Записанный манифест
        """
        unknown = sorted(set(classes) - set(WINDOW_BUILDERS))
        if unknown:
            raise ValueError(
                f"Неизвестные классы: {unknown}. Доступны: {sorted(WINDOW_BUILDERS)}"
            )

        self.output_dir.mkdir(parents=True, exist_ok=True)
        entries: list[FileEntry] = []

        for label, num_windows in classes.items():
            if num_windows <= 0:
                raise ValueError(f"Класс {label!r}: число окон должно быть > 0")

            # Зерно зависит от класса, но не от порядка перебора словаря
            rng = random.Random(f"{self.seed}:{label}")
            builder = WINDOW_BUILDERS[label]
            packets: list[Any] = []

            for window_index in range(num_windows):
                start = self.base_time + window_index * self.window_size_sec
                packets += stamp_window(
                    builder(rng), rng, start, self.window_size_sec
                )

            filename = f"{label}.pcap"
            wrpcap(str(self.output_dir / filename), packets)
            entries.append(
                FileEntry(
                    file=filename,
                    label=label,
                    windows=num_windows,
                    packets=len(packets),
                    t0=self.base_time,
                )
            )

        manifest = Manifest(
            seed=self.seed,
            window_size_sec=self.window_size_sec,
            base_time=self.base_time,
            generated_at=datetime.now(UTC).isoformat(),
            files=entries,
        )
        save_manifest(manifest, self.output_dir / "manifest.json")
        return manifest
