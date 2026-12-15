"""
Модуль глубокого разбора сетевых пакетов.

Здесь происходит детальный анализ каждого пакета:
- Разбор ICMPv6 сообщений (типы, коды, опции)
- Разбор TCP/UDP (порты, флаги)
- Извлечение IPv6-адресов (включая extension headers)
- Определение типа трафика (ND, RA, NS, NA и т.д.)
"""

from __future__ import annotations

import ipaddress
from dataclasses import dataclass, field
from enum import Enum

# =============================================================================
# ТИПЫ ICMPV6 СООБЩЕНИЙ
# =============================================================================

class ICMPv6Type(Enum):
    """
    Перечисление типов ICMPv6 сообщений.

    Полный список типов можно найти в RFC 4443.
    Здесь перечислены наиболее важные для обнаружения атак.
    """
    DESTINATION_UNREACHABLE = 1
    PACKET_TOO_BIG = 2
    TIME_EXCEEDED = 3
    PARAMETER_PROBLEM = 4

    ECHO_REQUEST = 128
    ECHO_REPLY = 129

    ROUTER_SOLICITATION = 133
    ROUTER_ADVERTISEMENT = 134
    NEIGHBOR_SOLICITATION = 135
    NEIGHBOR_ADVERTISEMENT = 136
    REDIRECT = 137


# =============================================================================
# КЛАСС ДЛЯ ХРАНЕНИЯ РАЗОБРАННОГО ПАКЕТА
# =============================================================================

@dataclass
class ParsedPacket:
    """
    Результат глубокого разбора одного пакета.

    Содержит всю извлечённую информацию, необходимую для
    дальнейшего анализа и извлечения признаков.
    """
    # Базовая информация из PacketInfo
    timestamp: float
    src_ipv6: str
    dst_ipv6: str
    next_header: str
    hop_limit: int
    payload_length: int

    # Тип трафика (определяется автоматически)
    traffic_type: str = "unknown"

    # ICMPv6-специфичные поля
    icmpv6_type: int | None = None
    icmpv6_code: int | None = None
    icmpv6_target_address: str | None = None
    icmpv6_source_address: str | None = None

    # Поля для Router Advertisement
    router_lifetime: int | None = None
    reachable_time: int | None = None
    retrans_timer: int | None = None

    # Опции префикса (для RA)
    prefix_info_list: list[dict] = field(default_factory=list)

    # Поля для Neighbor Discovery
    nd_target_address: str | None = None
    nd_source_link_layer_address: str | None = None
    nd_target_link_layer_address: str | None = None

    # TCP/UDP-поля
    src_port: int | None = None
    dst_port: int | None = None
    tcp_flags: str | None = None
    tcp_sequence: int | None = None
    tcp_acknowledgment: int | None = None

    # Фрагментация
    is_fragment: bool = False
    fragment_offset: int = 0
    fragment_identification: int = 0
    more_fragments: bool = False

    # Extension Headers
    extension_headers: list[str] = field(default_factory=list)

    # Флаги для быстрой фильтрации
    is_icmpv6: bool = False
    is_tcp: bool = False
    is_udp: bool = False

    # Метаданные (для отладки)
    raw_payload: bytes = b""


# =============================================================================
# КЛАСС ДЛЯ РАЗБОРА ПАКЕТОВ
# =============================================================================

class PacketParser:
    """
    Глубокий разбор сетевых пакетов.

    Принимает объект PacketInfo (сырые данные пакета)
    и возвращает ParsedPacket с извлечённой информацией.

    Пример использования:
        parser = PacketParser()
        parsed = parser.parse(packet_info)
    """

    # Маппинг номеров протоколов на названия
    PROTOCOL_MAP = {
        0: "hop_by_hop",
        43: "routing",
        44: "fragment",
        51: "ah",
        60: "destination_options",
        58: "icmpv6",
        6: "tcp",
        17: "udp",
    }

    def __init__(self):
        """Инициализация парсера."""
        # Счётчики для статистики
        self.parsed_count = 0
        self.error_count = 0

    def parse(self, packet_info) -> ParsedPacket:
        """
        Разбор одного пакета.

        Аргументы:
            packet_info: объект PacketInfo из PCAPReader

        Возвращает:
            ParsedPacket с извлечённой информацией
        """
        parsed = ParsedPacket(
            timestamp=packet_info.timestamp,
            src_ipv6=packet_info.src_ipv6,
            dst_ipv6=packet_info.dst_ipv6,
            next_header=packet_info.next_header,
            hop_limit=packet_info.hop_limit,
            payload_length=packet_info.payload_length,
            extension_headers=packet_info.extension_headers or [],
            is_fragment=packet_info.is_fragment,
            fragment_offset=packet_info.fragment_offset,
            src_port=packet_info.src_port,
            dst_port=packet_info.dst_port,
            tcp_flags=packet_info.tcp_flags,
            raw_payload=packet_info.payload,
        )

        # Определяем тип трафика
        parsed.traffic_type = self._classify_traffic(packet_info)

        # Разбираем ICMPv6
        if packet_info.icmpv6_type is not None:
            parsed.is_icmpv6 = True
            parsed.icmpv6_type = packet_info.icmpv6_type
            self._parse_icmpv6(parsed, packet_info)

        # Разбираем TCP
        if packet_info.next_header == "TCP":
            parsed.is_tcp = True
            self._parse_tcp(parsed, packet_info)

        # Разбираем UDP
        if packet_info.next_header == "UDP":
            parsed.is_udp = True
            self._parse_udp(parsed, packet_info)

        self.parsed_count += 1
        return parsed

    def _classify_traffic(self, packet_info) -> str:
        """
        Классификация типа трафика.

        Возвращает строку с типом:
        - "nd" (Neighbor Discovery)
        - "ra" (Router Advertisement)
        - "icmpv6_echo" (Echo Request/Reply)
        - "tcp", "udp"
        - "other"
        """
        if packet_info.next_header == "ICMPv6":
            if packet_info.icmpv6_type == ICMPv6Type.NEIGHBOR_SOLICITATION.value:
                return "nd_ns"
            elif packet_info.icmpv6_type == ICMPv6Type.NEIGHBOR_ADVERTISEMENT.value:
                return "nd_na"
            elif packet_info.icmpv6_type == ICMPv6Type.ROUTER_ADVERTISEMENT.value:
                return "ra"
            elif packet_info.icmpv6_type == ICMPv6Type.ROUTER_SOLICITATION.value:
                return "rs"
            elif packet_info.icmpv6_type == ICMPv6Type.ECHO_REQUEST.value:
                return "icmpv6_echo_request"
            elif packet_info.icmpv6_type == ICMPv6Type.ECHO_REPLY.value:
                return "icmpv6_echo_reply"
            else:
                return "icmpv6_other"
        elif packet_info.next_header == "TCP":
            return "tcp"
        elif packet_info.next_header == "UDP":
            return "udp"
        else:
            return "other"

    def _parse_icmpv6(self, parsed: ParsedPacket, packet_info):
        """
        Разбор ICMPv6 сообщения.

        packet_info.payload — это сырые байты ICMPv6-сообщения без
        заголовка IPv6: общий заголовок занимает 4 байта
        (Type, Code, Checksum), далее идут поля конкретного сообщения.

        Извлекает:
        - Код сообщения
        - Target Address (для NS/NA, RFC 4861)
        - Router Lifetime / Reachable Time / Retrans Timer и опции
          префиксов (для RA, RFC 4861)

        Раньше здесь стояли заглушки с ``pass``: из-за этого
        ``icmpv6_target_address`` и ``router_lifetime`` оставались None,
        признак ``unique_ns_targets`` всегда был 0, а
        ``router_lifetime_mean`` — всегда 0.0. В результате правило
        RA-ANOMALY-002 (``router_lifetime_mean < 10``) срабатывало на
        ЛЮБОМ окне с 50+ RA, включая легитимный трафик маршрутизатора.
        """
        parsed.icmpv6_type = packet_info.icmpv6_type

        data = packet_info.payload or b""
        msg_type = parsed.icmpv6_type
        if msg_type is None or len(data) < 4:
            return

        # Код сообщения — второй байт общего заголовка ICMPv6
        parsed.icmpv6_code = data[1]

        if msg_type in (
            ICMPv6Type.NEIGHBOR_SOLICITATION.value,
            ICMPv6Type.NEIGHBOR_ADVERTISEMENT.value,
        ):
            # RFC 4861: 4 байта ICMPv6-заголовка + 4 байта Reserved/флагов
            # (R,S,O для NA), затем Target Address (16 байт) -> байты 8..24
            if len(data) >= 24:
                target = str(ipaddress.IPv6Address(data[8:24]))
                parsed.icmpv6_target_address = target
                parsed.nd_target_address = target

        elif msg_type == ICMPv6Type.ROUTER_ADVERTISEMENT.value:
            # RFC 4861, формат RA:
            #   Cur Hop Limit(1) | Flags(1) | Router Lifetime(2)
            #   | Reachable Time(4) | Retransmission Timer(4)
            if len(data) >= 16:
                parsed.router_lifetime = int.from_bytes(data[6:8], "big")
                parsed.reachable_time = int.from_bytes(data[8:12], "big")
                parsed.retrans_timer = int.from_bytes(data[12:16], "big")
                parsed.prefix_info_list = self._parse_ra_options(data[16:])

    @staticmethod
    def _parse_ra_options(options: bytes) -> list[dict]:
        """
        Разбор опций Router Advertisement (RFC 4861, раздел 4.6.2).

        Каждая опция начинается с Type(1) и Length(1), где Length —
        длина опции в 8-октетных единицах. Нам интересна опция
        Prefix Information (Type = 3).
        """
        result: list[dict] = []
        offset = 0
        while offset + 2 <= len(options):
            opt_type = options[offset]
            opt_len = options[offset + 1] * 8
            # Некорректная длина — дальше не разбираем
            if opt_len < 8 or offset + opt_len > len(options):
                break

            if opt_type == 3 and opt_len >= 32:
                # Prefix Information: PrefixLen(1) Flags(1) Valid(4)
                # Preferred(4) Reserved(4) Prefix(16)
                result.append(
                    {
                        "prefix_length": options[offset + 2],
                        "flags": options[offset + 3],
                        "valid_lifetime": int.from_bytes(
                            options[offset + 4:offset + 8], "big"
                        ),
                        "preferred_lifetime": int.from_bytes(
                            options[offset + 8:offset + 12], "big"
                        ),
                        "prefix": str(
                            ipaddress.IPv6Address(options[offset + 16:offset + 32])
                        ),
                    }
                )
            offset += opt_len
        return result

    def _parse_tcp(self, parsed: ParsedPacket, packet_info):
        """Разбор TCP-сегмента."""
        parsed.src_port = packet_info.src_port
        parsed.dst_port = packet_info.dst_port
        parsed.tcp_flags = packet_info.tcp_flags

    def _parse_udp(self, parsed: ParsedPacket, packet_info):
        """Разбор UDP-дейтаграммы."""
        parsed.src_port = packet_info.src_port
        parsed.dst_port = packet_info.dst_port


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def is_ipv6_address(address: str) -> bool:
    """
    Проверяет, является строка валидным IPv6-адресом.

    Аргументы:
        address: строка с адресом

    Возвращает:
        True если адрес валидный, иначе False
    """
    try:
        ipaddress.IPv6Address(address)
        return True
    except ValueError:
        return False


def normalize_ipv6(address: str) -> str:
    """
    Нормализация IPv6-адреса (приведение к нижнему регистру, сокращение).

    Аргументы:
        address: строка с адресом

    Возвращает:
        Нормализованный адрес
    """
    try:
        addr = ipaddress.IPv6Address(address)
        return str(addr)
    except ValueError:
        return address


# ======================================================================
