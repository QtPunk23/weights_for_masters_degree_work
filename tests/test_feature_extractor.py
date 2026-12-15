"""
Тесты исправленных дефектов FeatureExtractor.

До правки:
- ``echo_ratio`` / ``ns_to_na_ratio`` / ``ra_to_rs_ratio`` при нулевом
  знаменателе возвращали 0.0 — флуд, на который не ответили ни разу,
  правила не видели;
- ``duration`` подставлял ``window_size_sec``, поэтому был константой,
  а ``packets_per_second`` / ``bytes_per_second`` превращались в копии
  ``packet_count`` / ``byte_count``.

Здесь проверяется, что дефекты устранены. Обучение не запускается —
только расчёт признаков на рукотворных ParsedPacket.
"""

from __future__ import annotations

import pytest
from src.features.feature_extractor import FeatureExtractor, FeatureSchema
from src.parsing.packet_parser import ParsedPacket

WINDOW = 5.0


def _packet(timestamp: float, icmp_type: int | None = None, size: int = 64) -> ParsedPacket:
    """Минимальный ParsedPacket: ICMPv6-сообщение либо фоновый UDP."""
    return ParsedPacket(
        timestamp=timestamp,
        src_ipv6="2001:db8::1",
        dst_ipv6="2001:db8::2",
        next_header="ICMPv6" if icmp_type is not None else "UDP",
        hop_limit=64,
        payload_length=size,
        is_icmpv6=icmp_type is not None,
        icmpv6_type=icmp_type,
    )


def _extract(packets: list[ParsedPacket]) -> dict[str, float]:
    """Расчёт признаков окна и упаковка в словарь {имя: значение}."""
    features = FeatureExtractor(window_size_sec=WINDOW).extract(packets)
    return dict(zip(FeatureSchema().feature_names, features, strict=True))


# =============================================================================
# ОТНОШЕНИЯ ПРИ НУЛЕВОМ ЗНАМЕНАТЕЛЕ
# =============================================================================


def test_echo_ratio_is_not_zero_when_no_replies():
    """Флуд без единого ответа должен быть виден, а не равен 0."""
    packets = [_packet(100.0 + index * 0.01, 128) for index in range(100)]

    named = _extract(packets)

    # Раньше здесь было бы 0.0, и правило ICMPv6-FLOOD-001 не сработало бы
    assert named["echo_ratio"] == 100.0


def test_echo_ratio_counts_replies_when_they_exist():
    """При ненулевом числе ответов отношение считается как раньше."""
    packets = [_packet(100.0 + index * 0.01, 128) for index in range(100)]
    packets += [_packet(200.0 + index * 0.01, 129) for index in range(10)]

    assert _extract(packets)["echo_ratio"] == 10.0


def test_echo_ratio_is_zero_without_requests():
    """Нет запросов — отношение нулевое, а не «бесконечность»."""
    packets = [_packet(100.0 + index * 0.01, 129) for index in range(10)]

    assert _extract(packets)["echo_ratio"] == 0.0


def test_ns_to_na_ratio_is_not_zero_when_no_na():
    """Чистый NS-флуд без NA-ответов виден правилу ND-ANOMALY-001."""
    packets = [_packet(100.0 + index * 0.01, 135) for index in range(50)]

    assert _extract(packets)["ns_to_na_ratio"] == 50.0


def test_ra_to_rs_ratio_is_not_zero_when_no_rs():
    """RA-флуд без RS-запросов виден — тот же дефект с нулём."""
    packets = [_packet(100.0 + index * 0.01, 134) for index in range(10)]

    assert _extract(packets)["ra_to_rs_ratio"] == 10.0


def test_ratios_stay_finite():
    """Значения конечны — иначе CSV и модели ломаются на inf."""
    packets = [_packet(100.0 + index * 0.01, 128) for index in range(1000)]

    named = _extract(packets)

    for name in ("echo_ratio", "ns_to_na_ratio", "ra_to_rs_ratio"):
        assert named[name] != float("inf")
        assert named[name] < 1e6


# =============================================================================
# ДЛИТЕЛЬНОСТЬ ОКНА И СКОРОСТИ
# =============================================================================


def test_duration_is_actual_time_spread_not_window_size():
    """duration — реальный разброс времени, а не константа окна."""
    # 10 пакетов за 0.45 с внутри 5-секундного окна
    packets = [_packet(100.0 + index * 0.05) for index in range(10)]

    named = _extract(packets)

    assert named["duration"] == pytest.approx(0.45, abs=1e-9)
    assert named["duration"] != WINDOW


def test_rates_are_derived_from_actual_duration():
    """packets_per_second / bytes_per_second делятся на фактический разброс."""
    packets = [_packet(100.0 + index * 0.05, size=64) for index in range(10)]

    named = _extract(packets)

    assert named["packets_per_second"] == pytest.approx(10 / 0.45)
    assert named["bytes_per_second"] == pytest.approx(10 * 64 / 0.45)


def test_rates_are_not_mere_copies_of_counts():
    """Скорости не должны быть линейно зависимы от счётчиков."""
    short = [_packet(100.0 + index * 0.05) for index in range(10)]
    long = [_packet(100.0 + index * 0.50) for index in range(10)]

    short_named = _extract(short)
    long_named = _extract(long)

    # Одинаковое число пакетов, но разный разброс по времени
    assert short_named["packet_count"] == long_named["packet_count"]
    assert short_named["packets_per_second"] > long_named["packets_per_second"]


def test_single_packet_falls_back_to_window_for_rate():
    """Один пакет: duration = 0, но скорость считается по окну, а не нулевая."""
    named = _extract([_packet(100.0)])

    assert named["duration"] == 0.0
    assert named["packets_per_second"] == pytest.approx(1.0 / WINDOW)
    assert named["bytes_per_second"] == pytest.approx(64.0 / WINDOW)


def test_empty_window_gives_zero_duration():
    """Пустое окно не падает и даёт нулевые длительность и скорости."""
    named = _extract([])

    assert named["duration"] == 0.0
    assert named["packets_per_second"] == 0.0
    assert named["bytes_per_second"] == 0.0
