"""
Построение датасета для обучения модели обнаружения атак на IPv6.

Пакет разделён на четыре модуля:

- :mod:`src.dataset.synthesis` — конструирование пакетов (offline, без сети);
- :mod:`src.dataset.generator` — запись окон трафика в PCAP + манифест меток;
- :mod:`src.dataset.windows` — нарезка потока пакетов на временные окна;
- :mod:`src.dataset.builder` — чтение PCAP и сборка матрицы признаков с метками.
"""

from src.dataset.builder import DatasetBundle, build_dataset
from src.dataset.generator import DatasetGenerator, Manifest, load_manifest, save_manifest
from src.dataset.synthesis import EXPECTED_RULES, WINDOW_BUILDERS, stamp_window
from src.dataset.windows import make_windows

__all__ = [
    "DatasetBundle",
    "DatasetGenerator",
    "EXPECTED_RULES",
    "Manifest",
    "WINDOW_BUILDERS",
    "build_dataset",
    "load_manifest",
    "make_windows",
    "save_manifest",
    "stamp_window",
]
