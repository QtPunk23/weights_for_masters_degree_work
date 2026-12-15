"""
Нарезка потока пакетов на временные окна.

Сигнатурные правила и :class:`~src.features.feature_extractor.FeatureExtractor`
работают не с отдельными пакетами, а с окнами: признаки считаются по всем
пакетам, попавшим в интервал ``[start, start + window_size)``.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from src.parsing.packet_parser import ParsedPacket


def make_windows(
    packets: Iterable[ParsedPacket],
    window_size_sec: float,
    t0: float | None = None,
) -> list[tuple[float, list[ParsedPacket]]]:
    """
    Группировка пакетов по временным окнам.

    Аргументы:
        packets: пакеты (не обязаны быть отсортированы по времени)
        window_size_sec: размер окна в секундах
        t0: начало сетки окон. Если не задано — берётся момент первого
            пакета, округлённый вниз до размера окна (окна выровнены по
            границам кратным ``window_size_sec``)

    Возвращает:
        Список кортежей ``(start_time, packets)`` по возрастанию времени.
        Пустые окна в результат не попадают.
    """
    if window_size_sec <= 0:
        raise ValueError(f"window_size_sec должен быть > 0, получено {window_size_sec}")

    ordered = sorted(packets, key=lambda p: p.timestamp)
    if not ordered:
        return []

    if t0 is None:
        t0 = math.floor(ordered[0].timestamp / window_size_sec) * window_size_sec

    buckets: dict[int, list[ParsedPacket]] = {}
    for packet in ordered:
        index = math.floor((packet.timestamp - t0) / window_size_sec)
        buckets.setdefault(index, []).append(packet)

    return [(t0 + index * window_size_sec, buckets[index]) for index in sorted(buckets)]
