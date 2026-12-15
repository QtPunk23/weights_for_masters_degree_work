"""
Конструирование синтетического IPv6-трафика (offline).

Здесь создаются *объекты* пакетов Scapy, которые затем записываются в файл
PCAP через ``wrpcap``. Сетевые сокеты не открываются, интерфейсы не
используются, в сеть не отправляется ничего: в модуле нет ``send``,
``sendp``, ``sr``, ``sr1`` или ``sniff``.

Используются только документируемые адреса:

- ``2001:db8::/32`` (RFC 3849) — префикс для примеров, не маршрутизируется;
- ``fe80::/10`` — link-local;
- ``ff02::/16`` — link-local multicast.

Каждый класс трафика описывает одно окно. Пороги в
``rules/manual/*.json`` заданы для окна 5 секунд, поэтому количество
пакетов подобрано так, чтобы правила срабатывали на атаках и НЕ
срабатывали на легитимном трафике. Соответствие классов и ожидаемых
правил зафиксировано в :data:`EXPECTED_RULES` и проверяется при сборке
датасета.
"""

from __future__ import annotations

import ipaddress
import random
from collections.abc import Callable
from typing import Any

from scapy.layers.inet import TCP, UDP
from scapy.layers.inet6 import (
    ICMPv6EchoReply,
    ICMPv6EchoRequest,
    ICMPv6ND_NA,
    ICMPv6ND_NS,
    ICMPv6ND_RA,
    ICMPv6ND_RS,
    ICMPv6NDOptPrefixInfo,
    IPv6,
    IPv6ExtHdrDestOpt,
    IPv6ExtHdrFragment,
    IPv6ExtHdrHopByHop,
    IPv6ExtHdrRouting,
)
from scapy.packet import Raw

# Документационный префикс RFC 3849 — не маршрутизируется в интернете
DOC_PREFIX = "2001:db8"

# Link-local адрес «нашего» маршрутизатора и адреса участников
ROUTER_LL = "fe80::aa"
ALL_NODES = "ff02::1"
ALL_ROUTERS = "ff02::2"
DNS_SERVER = f"{DOC_PREFIX}:2::53"

# Адреса сценария атаки
VICTIM = f"{DOC_PREFIX}:1::20"
ATTACKER = f"{DOC_PREFIX}:ff::1"

# Стандартные TCP-флаги потока: SYN, SYN-ACK, ACK, данные, FIN, ACK
_TCP_HANDSHAKE = ("S", "SA", "A", "PA", "A", "FA", "A")


def host(subnet: int, ident: int) -> str:
    """
    Адрес узла внутри документационного префикса.

    Аргументы:
        subnet: номер подсети (в шестнадцатеричном виде)
        ident: номер узла внутри подсети (в шестнадцатеричном виде)
    """
    return f"{DOC_PREFIX}:{subnet:x}::{ident:x}"


def solicited_node(target: str) -> str:
    """
    Solicited-Node multicast адрес цели (RFC 4861, раздел 4.3).

    Формируется из последних 24 бит целевого адреса.
    """
    last_24_bits = ipaddress.IPv6Address(target).packed[-3:]
    return f"ff02::1:ff{last_24_bits[0]:02x}:{last_24_bits[1]:02x}{last_24_bits[2]:02x}"


def stamp_window(
    packets: list[Any],
    rng: random.Random,
    start: float,
    window_size: float,
) -> list[Any]:
    """
    Распределение времени пакетов внутри окна ``[start, start + window_size)``.

    Времена сортируются и назначаются пакетам по порядку, поэтому случайный
    порядок следования пакетов в окне не зависит от порядка их создания.
    """
    if not packets:
        return packets
    stamps = sorted(rng.random() * window_size for _ in packets)
    for packet, stamp in zip(packets, stamps, strict=True):
        packet.time = start + stamp
    return packets


def _background_tcp(count: int, rng: random.Random) -> list[Any]:
    """
    Фоновые TCP-потоки: рукопожатие, обмен данными, корректное завершение.

    Даёт «нормальный» фон, на котором атака выделяется, и наполняет
    признаки TCP-группы (``tcp_syn_count``, ``tcp_ack_count`` и т.д.).
    Порты берутся случайно, чтобы окна внутри одного класса не были
    побайтово идентичны.
    """
    packets: list[Any] = []
    flows = max(1, count // len(_TCP_HANDSHAKE))
    for flow in range(flows):
        src = host(1, 0x10 + flow)
        dst = host(2, 0x64)
        sport = rng.randint(1024, 60000)
        dport = rng.choice((80, 443, 8080))
        for flags in _TCP_HANDSHAKE:
            packets.append(
                IPv6(src=src, dst=dst, hlim=64)
                / TCP(sport=sport, dport=dport, flags=flags, seq=flow * 1000)
            )
    return packets


def _dns_exchange(rng: random.Random) -> list[Any]:
    """Пары DNS-запрос/ответ по UDP/53."""
    packets: list[Any] = []
    for index in range(10):
        client = host(1, 0x20 + index % 5)
        sport = rng.randint(1024, 60000)
        query = IPv6(src=client, dst=DNS_SERVER, hlim=64) / UDP(
            sport=sport, dport=53
        ) / Raw(b"\x12\x34\x01\x00\x00\x01\x00\x00\x00\x00\x00\x00")
        answer = IPv6(src=DNS_SERVER, dst=client, hlim=64) / UDP(
            sport=53, dport=sport
        ) / Raw(b"\x12\x34\x81\x80\x00\x01\x00\x01\x00\x00\x00\x00")
        packets += [query, answer]
    return packets


def _tcp_reset_flow(index: int, rng: random.Random) -> list[Any]:
    """
    Соединение, прерванное RST — штатный сброс TCP.

    Без таких пакетов признаки ``tcp_rst_count``, ``rst_ratio`` и
    ``connection_failure_ratio`` оставались бы нулевыми во всём датасете.
    """
    src = host(1, 0x90 + index)
    dst = host(2, 0x65)
    sport = rng.randint(1024, 60000)
    return [
        IPv6(src=src, dst=dst, hlim=64) / TCP(sport=sport, dport=443, flags="S", seq=1),
        IPv6(src=dst, dst=src, hlim=64)
        / TCP(sport=443, dport=sport, flags="SA", seq=100, ack=2),
        IPv6(src=src, dst=dst, hlim=64)
        / TCP(sport=sport, dport=443, flags="A", seq=2, ack=101),
        IPv6(src=dst, dst=src, hlim=64)
        / TCP(sport=443, dport=sport, flags="RA", seq=101, ack=2),
    ]


def _extension_header_traffic() -> list[Any]:
    """
    Пакеты с расширенными заголовками IPv6.

    Hop-by-Hop, Destination Options и Routing Header — штатная часть IPv6
    (RFC 8200, раздел 4.1). Без них признаки ``has_hop_by_hop``,
    ``has_destination_options`` и ``has_routing_header`` были бы
    нулевыми во всём датасете.
    """
    return [
        # Hop-by-Hop с опцией Router Alert — обычный мультикаст DNS
        IPv6(src=host(1, 0xB0), dst=DNS_SERVER, hlim=64)
        / IPv6ExtHdrHopByHop()
        / UDP(sport=5353, dport=5353)
        / Raw(b"\x00\x00\x00\x00"),
        # Destination Options перед TCP
        IPv6(src=host(1, 0xB1), dst=host(2, 0xB1), hlim=64)
        / IPv6ExtHdrDestOpt()
        / TCP(sport=12345, dport=8080, flags="PA", seq=1),
        # Routing Header (RH2, RFC 6554) — маршрутизация в mesh-сети
        IPv6(src=host(1, 0xB2), dst=host(2, 0xB2), hlim=64)
        / IPv6ExtHdrRouting(type=2, addresses=[host(2, 0xB3)])
        / UDP(sport=1234, dport=1234),
    ]


def _router_advertisement(src: str, lifetime: int, with_prefix: bool = True) -> Any:
    """Router Advertisement с заданным ``routerlifetime`` (RFC 4861, 4.2)."""
    advertisement = (
        IPv6(src=src, dst=ALL_NODES, hlim=255)
        / ICMPv6ND_RA(chlim=64, routerlifetime=lifetime, reachabletime=0, retranstimer=0)
    )
    if with_prefix:
        advertisement = advertisement / ICMPv6NDOptPrefixInfo(
            prefixlen=64,
            L=1,
            A=1,
            validlifetime=2592000,
            preferredlifetime=604800,
            prefix=f"{DOC_PREFIX}:1::",
        )
    return advertisement


# =============================================================================
# ОКНО ЛЕГИТИМНОГО ТРАФИКА
# =============================================================================

def build_benign(rng: random.Random) -> list[Any]:
    """
    Обычный трафик сети: TCP, DNS, немного ICMPv6 и ND, один RA.

    Пороги правил далеки от срабатывания: 6 Echo Request (порог 500),
    6 NS (порог 200), 1 RA (порог 50), 0 фрагментов.
    """
    packets: list[Any] = _background_tcp(42, rng)
    packets += _dns_exchange(rng)

    # Часть соединений прерывается RST — иначе tcp_rst_count и rst_ratio
    # были бы нулевыми во всём датасете
    for index in range(3):
        packets += _tcp_reset_flow(index, rng)

    # Штатные расширенные заголовки IPv6 (Hop-by-Hop, Dest Options, RH2)
    packets += _extension_header_traffic()

    # Пары Echo Request/Reply: echo_ratio около 1
    for index in range(6):
        src, dst = host(1, 0x30 + index % 3), host(2, 1)
        packets.append(IPv6(src=src, dst=dst, hlim=64) / ICMPv6EchoRequest(id=1, seq=index))
        packets.append(IPv6(src=dst, dst=src, hlim=64) / ICMPv6EchoReply(id=1, seq=index))

    # Несколько NS/NA: ns_to_na_ratio около 1
    for index in range(6):
        target = host(1, 0x40 + index)
        packets.append(
            IPv6(src=host(1, 0x50 + index), dst=solicited_node(target), hlim=255)
            / ICMPv6ND_NS(tgt=target)
        )
        packets.append(
            IPv6(src=host(1, 0x60 + index), dst=host(1, 0x50 + index), hlim=255)
            / ICMPv6ND_NA(tgt=target, R=1)
        )

    # RS от узла и RA от легитимного маршрутизатора (lifetime 1800)
    packets.append(IPv6(src=host(1, 0x70), dst=ALL_ROUTERS, hlim=255) / ICMPv6ND_RS())
    packets.append(_router_advertisement(ROUTER_LL, lifetime=1800))
    return packets


# =============================================================================
# ОКНА АТАК
# =============================================================================

def build_icmpv6_flood(rng: random.Random) -> list[Any]:
    """
    Флуд Echo Request с одного адреса (ICMPv6-FLOOD-001/002).

    1200 запросов при 50 ответах: ``echo_request_count`` = 1200 > 1000,
    ``echo_ratio`` = 24 > 10.

    Жертва отвечает на часть запросов не случайно: ``echo_ratio`` считается
    как ``echo_requests / echo_replies``, а при нуле ответов возвращается 0.0
    (см. :meth:`FeatureExtractor._extract_icmpv6_features`). Без ответов
    самого сильного флуда правило бы не увидело.
    """
    packets: list[Any] = [
        IPv6(src=ATTACKER, dst=VICTIM, hlim=64) / ICMPv6EchoRequest(id=0xDEAD, seq=index)
        for index in range(1200)
    ]
    packets += [
        IPv6(src=VICTIM, dst=ATTACKER, hlim=64) / ICMPv6EchoReply(id=0xDEAD, seq=index)
        for index in range(50)
    ]
    packets += _background_tcp(20, rng)
    return packets


def build_nd_flood(rng: random.Random) -> list[Any]:
    """
    Флуд Neighbor Solicitation по многим адресам (ND-ANOMALY-001).

    700 NS к 700 разным целям и 100 NA-ответов:
    ``neighbor_solicitation_count`` = 700 > 500, ``ns_to_na_ratio`` = 7 > 5.

    Цели разные, поэтому ``unique_ns_targets`` = 700 и правило
    ND-ANOMALY-002 (``unique_ns_targets < 5``) не срабатывает.
    """
    packets: list[Any] = []
    for index in range(700):
        target = host(3, 0x1000 + index)
        packets.append(
            IPv6(src=host(4, 0x100 + index % 50), dst=solicited_node(target), hlim=255)
            / ICMPv6ND_NS(tgt=target)
        )
    for index in range(100):
        target = host(3, 0x1000 + index)
        packets.append(
            IPv6(src=host(5, 0x100 + index), dst=host(4, 0x100 + index % 50), hlim=255)
            / ICMPv6ND_NA(tgt=target, R=1)
        )
    packets += _background_tcp(20, rng)
    return packets


def build_nd_dad(rng: random.Random) -> list[Any]:
    """
    Атака на Duplicate Address Detection (ND-ANOMALY-002).

    300 NS с разных источников на ОДИН адрес:
    ``neighbor_solicitation_count`` = 300 > 200, ``unique_ns_targets`` = 1 < 5.

    Порог 500 для ND-ANOMALY-001 не достигнут, поэтому правило не срабатывает.
    """
    target = host(6, 0x99)
    packets: list[Any] = [
        IPv6(src=host(6, 0x100 + index), dst=solicited_node(target), hlim=255)
        / ICMPv6ND_NS(tgt=target)
        for index in range(300)
    ]
    packets += _background_tcp(20, rng)
    return packets


def build_ra_spoofing(rng: random.Random) -> list[Any]:
    """
    Подделанные Router Advertisement (RA-ANOMALY-001/002).

    150 RA от 20 разных источников с ``routerlifetime`` = 0:
    ``ra_count`` = 150 > 100, ``unique_ra_sources`` = 20 > 5,
    ``router_lifetime_mean`` = 0 < 10.
    """
    packets: list[Any] = [
        _router_advertisement(
            f"fe80::{0xAA00 + index % 20:x}",
            lifetime=0,
            with_prefix=index % 3 == 0,
        )
        for index in range(150)
    ]
    packets += _background_tcp(20, rng)
    return packets


def build_fragmentation(rng: random.Random) -> list[Any]:
    """
    Поток мелких фрагментов (FRAG-ATTACK-001/002).

    200 первых фрагментов с 24 байтами данных (размер полезной нагрузки
    32 байта) и ~98 фоновых TCP-пакетов:
    ``fragment_rate`` = 200/298 ≈ 0.67 > 0.5, ``fragment_count`` = 200 > 100,
    ``mean_fragment_size`` = 32 < 100.
    """
    packets: list[Any] = [
        IPv6(src=ATTACKER, dst=VICTIM, hlim=64)
        / IPv6ExtHdrFragment(offset=0, m=1, id=index)
        / bytes((index + offset) % 256 for offset in range(24))
        for index in range(200)
    ]
    packets += _background_tcp(100, rng)
    return packets


# =============================================================================
# РЕЕСТР КЛАССОВ
# =============================================================================

WINDOW_BUILDERS: dict[str, Callable[[random.Random], list[Any]]] = {
    "benign": build_benign,
    "icmpv6_flood": build_icmpv6_flood,
    "nd_flood": build_nd_flood,
    "nd_dad": build_nd_dad,
    "ra_spoofing": build_ra_spoofing,
    "fragmentation": build_fragmentation,
}

# Классы, которые обязаны считаться атакой (метка 1 в бинарной постановке)
ATTACK_CLASSES = frozenset(WINDOW_BUILDERS) - {"benign"}

# Минимальное ожидание по сработавшим правилам для каждого класса.
# Проверяется при сборке датасета: если правило не сработало — данные
# не соответствуют правилам из rules/manual/*.json.
EXPECTED_RULES: dict[str, list[str]] = {
    "benign": [],
    "icmpv6_flood": ["ICMPv6-FLOOD-001", "ICMPv6-FLOOD-002"],
    "nd_flood": ["ND-ANOMALY-001"],
    "nd_dad": ["ND-ANOMALY-002"],
    "ra_spoofing": ["RA-ANOMALY-001", "RA-ANOMALY-002"],
    "fragmentation": ["FRAG-ATTACK-001", "FRAG-ATTACK-002"],
}
