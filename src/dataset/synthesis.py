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


def _dns_exchange(rng: random.Random, pairs: int = 10) -> list[Any]:
    """
    Пары DNS-запрос/ответ по UDP/53.

    ``pairs`` делает число UDP-пакетов и набор уникальных портов разными
    от окна к окну: при фиксированных 10 парах признаки ``udp_packet_count``
    и ``unique_destination_ports`` были константами во всём датасете.
    """
    packets: list[Any] = []
    for index in range(pairs):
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


def _extension_header_traffic(rng: random.Random) -> list[Any]:
    """
    Пакеты с расширенными заголовками IPv6 — случайное подмножество.

    Hop-by-Hop, Destination Options и Routing Header — штатная часть IPv6
    (RFC 8200, раздел 4.1). Подмножество выбирается случайно, чтобы
    признаки ``has_hop_by_hop``, ``has_destination_options`` и
    ``has_routing_header`` варьировались от окна к окну, а не были
    константой (раньше они были 1 только у benign — укорачивающий признак,
    теперь 1 у всех, но без разброса).
    """
    candidates = [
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
    return [packet for packet in candidates if rng.random() < 0.5]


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
# ОБЩИЙ ФОНОВЫЙ НАБОР ТРАФИКА
# =============================================================================
#
# Раньше этот набор был ТОЛЬКО у benign, а атаки состояли почти из одной
# сигнатуры. Из-за этого признаки has_hop_by_hop, tcp_rst_count,
# udp_packet_count, rs_count и ряд других были ненулевыми исключительно
# у benign: одного порога по ним хватало для accuracy = 1.0, и модель
# отвечала на вопрос «есть ли фоновые компоненты?», а не «есть ли атака?».
#
# Теперь набор общий для всех классов, поэтому он перестаёт быть
# предиктором метки. У каждой атаки остаётся только её избыток
# (echo-флуд, NS-флуд, RA-флуд, фрагменты) — именно он и должен
# детектироваться.

# Состав набора ВАРЬИРУЕТСЯ от окна к окну, но одинаково распределён у
# всех классов: иначе признаки вроде udp_packet_count или tcp_rst_count
# становились константами (10 из 62 после выравнивания состава). Случайность
# НЕ зависит от класса, поэтому эти признаки не предсказывают метку.

# Диапазон числа пар Echo Request/Reply в наборе
_KIT_ECHO_PAIRS = (0, 3)

# Диапазон числа пар NS/NA в наборе, то есть числа РАЗНЫХ целей, которые
# он добавляет.
#
# Потолок обусловлен правилом ND-ANOMALY-002 (``unique_ns_targets < 5``):
# у nd_dad 300 NS идут на ОДНУ собственную цель, поэтому набор имеет
# право добавить не больше 3 новых целей (3 + 1 = 4 < 5).
_KIT_NS_PAIRS = (0, 3)

# Диапазон числа пар DNS (udp_packet_count) и RST-потоков (tcp_rst_count)
_KIT_DNS_PAIRS = (0, 15)
_KIT_RST_FLOWS = (0, 6)

# Вероятность того, что окно содержит RS от узла (rs_count)
_KIT_RS_PROBABILITY = 0.5

# Целевой объём окна (число пакетов) для benign и «обычных» атак.
#
# Диапазон перекрывает итоговые объёмы ВСЕХ классов, включая
# icmpv6_flood (минимум ~1388 пакетов из-за 1200 Echo Request). Если бы
# benign всегда был меньше любой атаки, packet_count и byte_count сами по
# себе делили бы классы.
_BACKGROUND_PACKETS = (150, 2200)

# Фон для fragmentation. Правило FRAG-ATTACK-001 требует
# ``fragment_rate > 0.5`` при ``fragment_count`` = 200, поэтому суммарный
# объём окна обязан остаться ниже 400 пакетов: при самом «пухлом» наборе
# (TCP 98 + компоненты 71 + фрагменты 200 = 369) отношение равно 0.542.
_FRAGMENT_BACKGROUND_PACKETS = (40, 100)


def _background_tcp_packets(rng: random.Random) -> int:
    """Случайный объём фонового TCP в пределах :data:`_BACKGROUND_PACKETS`."""
    return rng.randint(*_BACKGROUND_PACKETS)


def _background_kit(
    rng: random.Random,
    *,
    tcp_packets: int,
    with_router_advertisement: bool = True,
) -> list[Any]:
    """
    Фоновый набор трафика, общий для ВСЕХ классов окна.

    Аргументы:
        rng: генератор случайных чисел окна
        tcp_packets: сколько пакетов фонового TCP сгенерировать
        with_router_advertisement: добавлять ли легитимный RA (lifetime 1800)

    Состав (DNS, RST, расширенные заголовки, Echo, NS/NA, RS, RA)
    выбирается случайно, но ОДИНАКОВО распределён у всех классов: так
    признаки этой группы варьируются и при этом не предсказывают метку.

    ``with_router_advertisement=False`` нужен только классу
    ``ra_spoofing``: правило RA-ANOMALY-002 требует
    ``router_lifetime_mean < 10``, а один RA с lifetime 1800 поднял бы
    среднее по 151 рекламе до ~11.9, и правило перестало бы срабатывать.
    """
    packets: list[Any] = _background_tcp(tcp_packets, rng)
    packets += _dns_exchange(rng, pairs=rng.randint(*_KIT_DNS_PAIRS))

    # Часть соединений прерывается RST — иначе tcp_rst_count и rst_ratio
    # оставались бы нулевыми (и, что хуже, ненулевыми ТОЛЬКО у benign)
    for index in range(rng.randint(*_KIT_RST_FLOWS)):
        packets += _tcp_reset_flow(index, rng)

    # Штатные расширенные заголовки IPv6 (Hop-by-Hop, Dest Options, RH2)
    packets += _extension_header_traffic(rng)

    # Пары Echo Request/Reply: echo_ratio около 1
    for index in range(rng.randint(*_KIT_ECHO_PAIRS)):
        src, dst = host(1, 0x30 + index % 3), host(2, 1)
        packets.append(IPv6(src=src, dst=dst, hlim=64) / ICMPv6EchoRequest(id=1, seq=index))
        packets.append(IPv6(src=dst, dst=src, hlim=64) / ICMPv6EchoReply(id=1, seq=index))

    # Пары NS/NA по РАЗНЫМ целям: ns_to_na_ratio около 1
    for index in range(rng.randint(*_KIT_NS_PAIRS)):
        target = host(1, 0x40 + index)
        packets.append(
            IPv6(src=host(1, 0x50 + index), dst=solicited_node(target), hlim=255)
            / ICMPv6ND_NS(tgt=target)
        )
        packets.append(
            IPv6(src=host(1, 0x60 + index), dst=host(1, 0x50 + index), hlim=255)
            / ICMPv6ND_NA(tgt=target, R=1)
        )

    # RS от узла — есть не в каждом окне, чтобы rs_count не выдавал класс
    if rng.random() < _KIT_RS_PROBABILITY:
        packets.append(IPv6(src=host(1, 0x70), dst=ALL_ROUTERS, hlim=255) / ICMPv6ND_RS())

    if with_router_advertisement:
        # Префикс у RA делается случайным: RA с Prefix Information даёт
        # payload 48 байт, и без разброса max_packet_size был бы константой
        packets.append(
            _router_advertisement(ROUTER_LL, lifetime=1800, with_prefix=rng.random() < 0.5)
        )
    return packets


# =============================================================================
# ОКНО ЛЕГИТИМНОГО ТРАФИКА
# =============================================================================

def build_benign(rng: random.Random) -> list[Any]:
    """
    Обычный трафик сети: TCP, DNS, немного ICMPv6 и ND, один RA.

    Состоит ТОЛЬКО из общего фонового набора — отдельной части нет. Поэтому
    benign не отличается от атак составом признаков, а лишь отсутствием
    их избытка.

    Пороги правил далеки от срабатывания: 3 Echo Request (порог 500),
    3 NS (порог 200), 1 RA (порог 50), 0 фрагментов. Эти счётчики не
    зависят от объёма фонового TCP, поэтому его можно варьировать свободно
    — и это не приведёт к срабатыванию правил.
    """
    return _background_kit(rng, tcp_packets=_background_tcp_packets(rng))


# =============================================================================
# ОКНА АТАК
# =============================================================================

def build_icmpv6_flood(rng: random.Random) -> list[Any]:
    """
    Флуд Echo Request с одного адреса (ICMPv6-FLOOD-001/002).

    1200 запросов при 50 ответах поверх общего набора (в нём ещё
    3 пары Echo): ``echo_request_count`` = 1203 > 1000,
    ``echo_ratio`` = 1203 / 53 ≈ 22.7 > 10.

    Ответы жертвы здесь для реализма, а не чтобы «достать» порог: после
    правки ``echo_ratio = echo_requests / max(echo_replies, 1)`` флуд без
    единого ответа тоже сработал бы.
    """
    packets: list[Any] = _background_kit(rng, tcp_packets=_background_tcp_packets(rng))
    packets += [
        IPv6(src=ATTACKER, dst=VICTIM, hlim=64) / ICMPv6EchoRequest(id=0xDEAD, seq=index)
        for index in range(1200)
    ]
    packets += [
        IPv6(src=VICTIM, dst=ATTACKER, hlim=64) / ICMPv6EchoReply(id=0xDEAD, seq=index)
        for index in range(50)
    ]
    return packets


def build_nd_flood(rng: random.Random) -> list[Any]:
    """
    Флуд Neighbor Solicitation по многим адресам (ND-ANOMALY-001).

    700 NS к 700 разным целям и 100 NA-ответов поверх общего набора
    (в нём ещё 3 NS): ``neighbor_solicitation_count`` = 703 > 500,
    ``ns_to_na_ratio`` = 703 / 103 ≈ 6.8 > 5.

    Цели разные, поэтому ``unique_ns_targets`` = 703 и правило
    ND-ANOMALY-002 (``unique_ns_targets < 5``) не срабатывает.
    """
    packets: list[Any] = _background_kit(rng, tcp_packets=_background_tcp_packets(rng))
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
    return packets


def build_nd_dad(rng: random.Random) -> list[Any]:
    """
    Атака на Duplicate Address Detection (ND-ANOMALY-002).

    300 NS с разных источников на ОДИН адрес поверх общего набора:
    ``neighbor_solicitation_count`` = 303 > 200,
    ``unique_ns_targets`` = 4 < 5 (своя цель + 3 цели набора).

    Порог 500 для ND-ANOMALY-001 не достигнут (303), поэтому правило
    не срабатывает.

    Именно поэтому число пар NS/NA в наборе зафиксировано в
    :data:`_KIT_NS_PAIRS` = 3: при 4 и более собственных целей правило
    ND-ANOMALY-002 перестало бы срабатывать на этом классе.
    """
    target = host(6, 0x99)
    packets: list[Any] = _background_kit(rng, tcp_packets=_background_tcp_packets(rng))
    packets += [
        IPv6(src=host(6, 0x100 + index), dst=solicited_node(target), hlim=255)
        / ICMPv6ND_NS(tgt=target)
        for index in range(300)
    ]
    return packets


def build_ra_spoofing(rng: random.Random) -> list[Any]:
    """
    Подделанные Router Advertisement (RA-ANOMALY-001/002).

    150 RA от 20 разных источников с ``routerlifetime`` = 0 поверх общего
    набора: ``ra_count`` = 150 > 100, ``unique_ra_sources`` = 20 > 5,
    ``router_lifetime_mean`` = 0 < 10.

    Набор добавляется БЕЗ легитимного RA: один RA с lifetime 1800 поднял бы
    среднее по 151 рекламе до ~11.9, и RA-ANOMALY-002 перестало бы
    срабатывать. RS набор при этом добавляет — он есть у всех классов.
    """
    packets: list[Any] = _background_kit(
        rng,
        tcp_packets=_background_tcp_packets(rng),
        with_router_advertisement=False,
    )
    packets += [
        _router_advertisement(
            f"fe80::{0xAA00 + index % 20:x}",
            lifetime=0,
            with_prefix=index % 3 == 0,
        )
        for index in range(150)
    ]
    return packets


def build_fragmentation(rng: random.Random) -> list[Any]:
    """
    Поток мелких фрагментов (FRAG-ATTACK-001/002).

    200 первых фрагментов с 24 байтами данных (размер полезной нагрузки
    32 байта) поверх общего набора: ``fragment_count`` = 200 > 100,
    ``mean_fragment_size`` = 32 < 100.

    Фон TCP уменьшен намеренно (см. :data:`_FRAGMENT_BACKGROUND_PACKETS`):
    ``fragment_rate`` = 200 / объём_окна должен остаться > 0.5, а значит
    суммарный объём окна обязан быть меньше 400 пакетов.
    """
    packets: list[Any] = _background_kit(
        rng, tcp_packets=rng.randint(*_FRAGMENT_BACKGROUND_PACKETS)
    )
    packets += [
        IPv6(src=ATTACKER, dst=VICTIM, hlim=64)
        / IPv6ExtHdrFragment(offset=0, m=1, id=index)
        / bytes((index + offset) % 256 for offset in range(24))
        for index in range(200)
    ]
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
