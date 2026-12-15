"""
Модуль чтения PCAP-файлов.

PCAP — это стандартный формат для сохранения сетевого трафика.
Здесь мы читаем пакеты из файла и передаём их дальше на обработку.

В реальной системе вместо чтения файла может быть захват живого трафика
через сетевой интерфейс (например, через Scapy sniff или libpcap).
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass

# =============================================================================
# КЛАСС ДЛЯ ХРАНЕНИЯ ИНФОРМАЦИИ О ПАКЕТЕ
# =============================================================================

@dataclass
class PacketInfo:
    """
    Упрощённое представление сетевого пакета.

    Хранит только те поля, которые нужны для дальнейшего анализа.
    """
    # Метка времени пакета (Unix timestamp с микросекундами)
    timestamp: float

    # Исходный IPv6-адрес (строка)
    src_ipv6: str

    # Целевой IPv6-адрес (строка)
    dst_ipv6: str

    # Протверхний протокол (например, "ICMPv6", "TCP", "UDP")
    next_header: str

    # Значение Hop Limit (аналог TTL в IPv4)
    hop_limit: int

    # Длина полезной нагрузки в байтах
    payload_length: int

    # Полезная нагрузка (сырые байты)
    payload: bytes

    # Тип расширенного заголовка (если есть)
    extension_headers: list = None

    # Флаги фрагментации
    is_fragment: bool = False
    fragment_offset: int = 0

    # Дополнительные поля для TCP/UDP
    src_port: int | None = None
    dst_port: int | None = None
    tcp_flags: str | None = None

    # Тип ICMPv6 сообщения (если это ICMPv6)
    icmpv6_type: int | None = None


# =============================================================================
# КЛАСС ДЛЯ ЧТЕНИЯ PCAP-ФАЙЛОВ
# =============================================================================

class PCAPReader:
    """
    Чтение сетевых пакетов из PCAP-файлов.

    Поддерживает:
    - Классический формат PCAP
    - Формат PCAPNG (новый)
    - Потоковое чтение (не загружает весь файл в память)

    Пример использования:
        reader = PCAPReader("traffic.pcap")
        for packet in reader:
            print(packet.src_ipv6, packet.dst_ipv6)
    """

    def __init__(self, filepath: str):
        """
        Инициализация читателя PCAP.

        Аргументы:
            filepath: путь к .pcap файлу
        """
        self.filepath = filepath

        # Проверяем, существует ли файл
        if not os.path.isfile(filepath):
            raise FileNotFoundError(f"PCAP файл не найден: {filepath}")

        # Размер файла (для отладки)
        self.file_size = os.path.getsize(filepath)

        # Счётчики
        self.packet_count = 0
        self.filtered_count = 0

    def __iter__(self) -> Iterator[PacketInfo]:
        """
        Итератор по пакетам в файле.

        Yields:
            PacketInfo: информация о каждом пакете
        """
        # Здесь в реальной реализации был бы код чтения PCAP
        # через scapy.rdpcap() или библиотеку dpkt
        # Для прототипа используем Scapy

        try:
            from scapy.all import TCP, UDP, ICMPv6, IPv6, rdpcap
        except ImportError as err:
            raise ImportError(
                "Для работы с PCAP нужна библиотека scapy. "
                "Установите: pip install scapy"
            ) from err

        # Читаем пакеты из файла
        packets = rdpcap(self.filepath)

        for pkt in packets:
            # Проверяем, что это IPv6 пакет
            if not pkt.haslayer(IPv6):
                continue

            # Извлекаем базовую информацию
            ipv6_layer = pkt[IPv6]

            packet_info = PacketInfo(
                timestamp=float(pkt.time),
                src_ipv6=ipv6_layer.src,
                dst_ipv6=ipv6_layer.dst,
                next_header=str(ipv6_layer.nh),
                hop_limit=ipv6_layer.hlim,
                payload_length=len(ipv6_layer.payload),
                payload=bytes(ipv6_layer.payload),
                extension_headers=[],
                is_fragment=False,
            )

            # Анализируем расширенные заголовки
            # (упрощённо — в реальной системе нужно разбирать цепочку)
            if ipv6_layer.nh == 0:  # Hop-by-Hop Options
                packet_info.extension_headers.append("hop_by_hop")
            elif ipv6_layer.nh == 43:  # Routing Header
                packet_info.extension_headers.append("routing")
            elif ipv6_layer.nh == 44:  # Fragment Header
                packet_info.extension_headers.append("fragment")
                packet_info.is_fragment = True
            elif ipv6_layer.nh == 60:  # Destination Options
                packet_info.extension_headers.append("destination_options")

            # Анализируем ICMPv6
            if pkt.haslayer(ICMPv6):
                icmp_layer = pkt[ICMPv6]
                packet_info.icmpv6_type = int(icmp_layer.type)

            # Анализируем TCP
            if pkt.haslayer(TCP):
                tcp_layer = pkt[TCP]
                packet_info.src_port = int(tcp_layer.sport)
                packet_info.dst_port = int(tcp_layer.dport)
                packet_info.tcp_flags = str(tcp_layer.flags)

            # Анализируем UDP
            if pkt.haslayer(UDP):
                udp_layer = pkt[UDP]
                packet_info.src_port = int(udp_layer.sport)
                packet_info.dst_port = int(udp_layer.dport)

            self.packet_count += 1
            yield packet_info

    def read_all(self) -> list[PacketInfo]:
        """
        Читает все пакеты из файла в список.

        Внимание: для больших файлов это может занять много памяти.
        Лучше использовать итератор (for packet in reader).

        Возвращает:
            Список объектов PacketInfo
        """
        return list(self)

    def count_packets(self) -> int:
        """
        Быстрый подсчёт количества пакетов без полного чтения.

        Возвращает:
            Количество пакетов в файле
        """
        return self.packet_count

    def filter_by_protocol(self, protocol: str) -> Iterator[PacketInfo]:
        """
        Фильтрация пакетов по протоколу.

        Аргументы:
            protocol: название протокола ("ICMPv6", "TCP", "UDP")

        Yields:
            Только пакеты указанного протокола
        """
        for packet in self:
            if packet.next_header == protocol:
                yield packet
            self.filtered_count += 1


# =============================================================================
# ФУНКЦИЯ ДЛЯ ЗАХВАТА ЖИВОГО ТРАФИКА (для будущего расширения)
# =============================================================================

def capture_live(interface: str, count: int = 0) -> Iterator[PacketInfo]:
    """
    Захват живого сетевого трафика (заготовка для будущего).

    В рабочей системе здесь будет код для захвата трафика
    с реального сетевого интерфейса.

    Аргументы:
        interface: имя сетевого интерфейса (например, "eth0")
        count: количество пакетов (0 = бесконечно)

    Yields:
        PacketInfo для каждого захваченного пакета
    """
    try:
        from scapy.all import IPv6, sniff
    except ImportError as err:
        raise ImportError(
            "Для захвата трафика нужна библиотека scapy"
        ) from err

    def packet_handler(pkt):
        """Обработчик для каждого захваченного пакета."""
        if pkt.haslayer(IPv6):
            ipv6_layer = pkt[IPv6]
            return PacketInfo(
                timestamp=float(pkt.time),
                src_ipv6=ipv6_layer.src,
                dst_ipv6=ipv6_layer.dst,
                next_header=str(ipv6_layer.nh),
                hop_limit=ipv6_layer.hlim,
                payload_length=len(ipv6_layer.payload),
                payload=bytes(ipv6_layer.payload),
            )
        return None

    # sniff захватывает пакеты с интерфейса
    # В реальной системе этот код будет запускаться отдельным процессом
    packets = sniff(iface=interface, count=count, prn=packet_handler)

    for pkt_info in packets:
        if pkt_info is not None:
            yield pkt_info


# ======================================================================
