"""
Модуль извлечения признаков (Feature Extraction).

Это самая важная часть системы. Здесь мы преобразуем сырые сетевые пакеты
в числовой вектор признаков, который подаётся на вход ML-моделям.

Признаки делятся на группы:
1. Общие статистические (pps, bps, размеры пакетов)
2. IPv6-специфичные (hop limit, extension headers)
3. ICMPv6-признаки (Echo, NS, NA, RS, RA)
4. Neighbor Discovery признаки
5. Router Advertisement признаки
6. TCP/UDP признаки
7. Признаки сканирования
8. Поведенческие признаки (энтропия)
"""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

# =============================================================================
# СХЕМА ПРИЗНАКОВ
# =============================================================================

@dataclass
class FeatureSchema:
    """
    Схема признаков — список всех признаков, извлекаемых из трафика.

    Используется для:
    - Проверки что все признаки извлечены корректно
    - Сохранения/загрузки модели (порядок признаков важен)
    - Документации
    """
    # Список названий признаков (порядок важен!)
    feature_names: list[str] = field(default_factory=lambda: [
        # === Общие статистические ===
        "packet_count",
        "byte_count",
        "duration",
        "packets_per_second",
        "bytes_per_second",
        "mean_packet_size",
        "std_packet_size",
        "min_packet_size",
        "max_packet_size",
        "mean_inter_arrival_time",
        "std_inter_arrival_time",

        # === IPv6-признаки ===
        "unique_src_ipv6",
        "unique_dst_ipv6",
        "src_dst_ratio",
        "hop_limit_mean",
        "hop_limit_std",
        "payload_length_mean",
        "payload_length_std",

        # === Extension Headers ===
        "extension_header_count",
        "has_hop_by_hop",
        "has_routing_header",
        "has_fragment_header",
        "has_destination_options",
        "fragment_count",
        "fragment_rate",
        "mean_fragment_size",

        # === ICMPv6-признаки ===
        "icmpv6_total",
        "echo_request_count",
        "echo_reply_count",
        "echo_ratio",
        "neighbor_solicitation_count",
        "neighbor_advertisement_count",
        "ns_to_na_ratio",
        "router_solicitation_count",
        "router_advertisement_count",
        "ra_to_rs_ratio",

        # === Neighbor Discovery (NS/NA) ===
        # Отдельная группа: здесь считаются уникальные цели NS/NA и
        # количество сообщений на источник. Признак unique_ns_targets
        # необходим правилу ND-ANOMALY-002 (rules/manual/nd.json).
        "unique_ns_targets",
        "unique_na_targets",
        "ns_per_source",
        "na_per_source",

        # === Router Advertisement признаки ===
        "ra_count",
        "rs_count",
        "unique_ra_sources",
        "ra_interval_mean",
        "ra_interval_std",
        "router_lifetime_mean",
        "prefix_count_mean",

        # === Признаки сканирования ===
        "unique_destination_ports",
        "connection_attempts",
        "connection_failure_ratio",
        "destinations_per_source",

        # === TCP/UDP-признаки ===
        "tcp_packet_count",
        "udp_packet_count",
        "tcp_syn_count",
        "tcp_ack_count",
        "tcp_rst_count",
        "tcp_fin_count",
        "syn_ack_ratio",
        "rst_ratio",

        # === Поведенческие признаки ===
        "source_entropy",
        "destination_entropy",
        "port_entropy",
    ])

    def get_feature_count(self) -> int:
        """Возвращает общее количество признаков."""
        return len(self.feature_names)

    def get_feature_index(self, name: str) -> int:
        """Возвращает индекс признака по названию."""
        return self.feature_names.index(name)

    def to_dict(self) -> dict[str, Any]:
        """Сериализация в словарь (для сохранения в JSON)."""
        return {
            "feature_names": self.feature_names,
            "feature_count": self.get_feature_count(),
        }


# =============================================================================
# КЛАСС ДЛЯ ИЗВЛЕЧЕНИЯ ПРИЗНАКОВ
# =============================================================================

class FeatureExtractor:
    """
    Извлечение признаков из временного окна сетевого трафика.

    Принимает список ParsedPacket (пакеты за один временной интервал)
    и возвращает числовой вектор признаков.

    Пример использования:
        extractor = FeatureExtractor(window_size_sec=5.0)
        features = extractor.extract(packets_in_window)
    """

    def __init__(self, window_size_sec: float = 5.0):
        """
        Инициализация экстрактора.

        Аргументы:
            window_size_sec: размер временного окна в секундах
        """
        self.window_size_sec = window_size_sec
        self.schema = FeatureSchema()

    def extract(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков из списка пакетов.

        Аргументы:
            packets: список ParsedPacket за один временной интервал

        Возвращает:
            Список чисел (вектор признаков) фиксированной длины
        """
        if not packets:
            # Если нет пакетов — возвращаем нули
            return [0.0] * self.schema.get_feature_count()

        features = []

        # === 1. Общие статистические признаки ===
        features.extend(self._extract_general_stats(packets))

        # === 2. IPv6-признаки ===
        features.extend(self._extract_ipv6_features(packets))

        # === 3. Extension Headers ===
        features.extend(self._extract_extension_headers(packets))

        # === 4. ICMPv6-признаки ===
        features.extend(self._extract_icmpv6_features(packets))

        # === 5. Neighbor Discovery ===
        features.extend(self._extract_nd_features(packets))

        # === 6. Router Advertisement ===
        features.extend(self._extract_ra_features(packets))

        # === 7. Признаки сканирования ===
        features.extend(self._extract_scanning_features(packets))

        # === 8. TCP/UDP-признаки ===
        features.extend(self._extract_tcp_udp_features(packets))

        # === 9. Поведенческие признаки (энтропия) ===
        features.extend(self._extract_behavioral_features(packets))

        # Проверяем, что количество признаков соответствует схеме
        assert len(features) == self.schema.get_feature_count(), (
            f"Количество признаков ({len(features)}) не соответствует "
            f"схеме ({self.schema.get_feature_count()})"
        )

        return features

    # =========================================================================
    # МЕТОДЫ ИЗВЛЕЧЕНИЯ ПРИЗНАКОВ ПО ГРУППАМ
    # =========================================================================

    def _extract_general_stats(self, packets: list[Any]) -> list[float]:
        """
        Извлечение общих статистических признаков.

        Считаем: количество пакетов, байт, средние размеры и т.д.
        """
        packet_count = len(packets)

        # Общее количество байт (payload_length каждого пакета)
        byte_count = sum(p.payload_length for p in packets)

        # Фактическая длительность окна — разброс времени пакетов.
        #
        # Раньше здесь подставлялся self.window_size_sec: duration был
        # константой, а packets_per_second и bytes_per_second превращались
        # в копии packet_count и byte_count — линейно зависимые признаки,
        # не несущие дополнительной информации.
        if packet_count > 1:
            timestamps = [p.timestamp for p in packets]
            duration = max(timestamps) - min(timestamps)
        else:
            duration = 0.0

        # Наблюдаемый интервал для расчёта скорости: фактический разброс
        # времени, а если пакет один — всё окно, чтобы скорость не
        # обращалась в ноль при ненулевом числе пакетов
        observation = duration if duration > 0 else self.window_size_sec

        # Пакеты в секунду
        packets_per_second = packet_count / observation if observation > 0 else 0.0

        # Байты в секунду
        bytes_per_second = byte_count / observation if observation > 0 else 0.0

        # Статистика по размерам пакетов
        sizes = [p.payload_length for p in packets]
        mean_packet_size = statistics.mean(sizes) if sizes else 0.0
        std_packet_size = statistics.stdev(sizes) if len(sizes) > 1 else 0.0
        min_packet_size = min(sizes) if sizes else 0.0
        max_packet_size = max(sizes) if sizes else 0.0

        # Время между пакетами (inter-arrival time)
        timestamps = [p.timestamp for p in packets]
        if len(timestamps) > 1:
            iat_list = [timestamps[i+1] - timestamps[i] for i in range(len(timestamps)-1)]
            mean_iat = statistics.mean(iat_list)
            std_iat = statistics.stdev(iat_list) if len(iat_list) > 1 else 0.0
        else:
            mean_iat = 0.0
            std_iat = 0.0

        return [
            float(packet_count),
            float(byte_count),
            duration,
            packets_per_second,
            bytes_per_second,
            mean_packet_size,
            std_packet_size,
            min_packet_size,
            max_packet_size,
            mean_iat,
            std_iat,
        ]

    def _extract_ipv6_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение IPv6-специфичных признаков.

        Уникальные адреса, hop limit, длины полезной нагрузки.
        """
        # Уникальные исходные и целевые адреса
        unique_src = len(set(p.src_ipv6 for p in packets))
        unique_dst = len(set(p.dst_ipv6 for p in packets))

        # Отношение уникальных источников к целям
        # (полезно для обнаружения сканирования: 1 источник → много целей)
        src_dst_ratio = unique_src / unique_dst if unique_dst > 0 else 0.0

        # Статистика Hop Limit
        hop_limits = [p.hop_limit for p in packets]
        hop_limit_mean = statistics.mean(hop_limits) if hop_limits else 0.0
        hop_limit_std = statistics.stdev(hop_limits) if len(hop_limits) > 1 else 0.0

        # Статистика длины полезной нагрузки
        payload_lengths = [p.payload_length for p in packets]
        payload_length_mean = statistics.mean(payload_lengths) if payload_lengths else 0.0
        payload_length_std = statistics.stdev(payload_lengths) if len(payload_lengths) > 1 else 0.0

        return [
            float(unique_src),
            float(unique_dst),
            src_dst_ratio,
            hop_limit_mean,
            hop_limit_std,
            payload_length_mean,
            payload_length_std,
        ]

    def _extract_extension_headers(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков расширенных заголовков (Extension Headers).

        IPv6 может иметь цепочку расширенных заголовков между основным
        заголовком и данными. Аномальное количество заголовков или их
        комбинации могут указывать на атаку.
        """
        # Количество пакетов с extension headers
        packets_with_eh = sum(1 for p in packets if p.extension_headers)
        extension_header_count = packets_with_eh / len(packets) if packets else 0.0

        # Флаги наличия конкретных типов заголовков
        has_hop_by_hop = 1.0 if any("hop_by_hop" in p.extension_headers for p in packets) else 0.0
        has_routing = 1.0 if any("routing" in p.extension_headers for p in packets) else 0.0
        has_fragment = 1.0 if any("fragment" in p.extension_headers for p in packets) else 0.0
        has_dest_options = (
            1.0 if any("destination_options" in p.extension_headers for p in packets) else 0.0
        )

        # Признаки фрагментации
        fragments = [p for p in packets if p.is_fragment]
        fragment_count = len(fragments)
        fragment_rate = fragment_count / len(packets) if packets else 0.0

        # Средний размер фрагментов
        frag_sizes = [p.payload_length for p in fragments]
        mean_fragment_size = statistics.mean(frag_sizes) if frag_sizes else 0.0

        return [
            extension_header_count,
            has_hop_by_hop,
            has_routing,
            has_fragment,
            has_dest_options,
            float(fragment_count),
            fragment_rate,
            mean_fragment_size,
        ]

    def _extract_icmpv6_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков ICMPv6.

        Считаем количество каждого типа ICMPv6 сообщений и их отношения.
        """
        # Фильтруем только ICMPv6 пакеты
        icmpv6_packets = [p for p in packets if p.is_icmpv6]
        icmpv6_total = len(icmpv6_packets)

        # Считаем по типам
        echo_requests = sum(1 for p in icmpv6_packets if p.icmpv6_type == 128)
        echo_replies = sum(1 for p in icmpv6_packets if p.icmpv6_type == 129)

        # Отношение Echo Request / Echo Reply
        # При флуде атаки: много запросов, мало ответов.
        #
        # Раньше при нуле ответов здесь возвращалось 0.0 — и флуд, на который
        # жертва не ответила НИ РАЗУ, правило ICMPv6-FLOOD-001 не видело:
        # чем сильнее атака, тем хуже она детектируется.
        # max(..., 1) даёт конечное значение (равное числу запросов) вместо
        # inf, чтобы признак оставался пригодным для CSV и моделей.
        echo_ratio = echo_requests / max(echo_replies, 1)

        # Neighbor Discovery
        ns_count = sum(1 for p in icmpv6_packets if p.icmpv6_type == 135)
        na_count = sum(1 for p in icmpv6_packets if p.icmpv6_type == 136)

        # Отношение NS / NA (та же проблема с нулём, что у echo_ratio:
        # чистый NS-флуд без ответов правила ND-ANOMALY-001 не видел)
        ns_to_na_ratio = ns_count / max(na_count, 1)

        # Router Discovery
        rs_count = sum(1 for p in icmpv6_packets if p.icmpv6_type == 133)
        ra_count = sum(1 for p in icmpv6_packets if p.icmpv6_type == 134)

        # Отношение RA / RS (тот же дефект с нулевым знаменателем)
        ra_to_rs_ratio = ra_count / max(rs_count, 1)

        return [
            float(icmpv6_total),
            float(echo_requests),
            float(echo_replies),
            echo_ratio,
            float(ns_count),
            float(na_count),
            ns_to_na_ratio,
            float(rs_count),
            float(ra_count),
            ra_to_rs_ratio,
        ]

    def _extract_nd_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков Neighbor Discovery (NS/NA).

        ND — это протокол IPv6 для определения адресов канального уровня
        (аналог ARP в IPv4). Аномалии в ND могут указывать на атаку.
        """
        # Фильтруем ND-пакеты
        nd_packets = [p for p in packets if p.traffic_type in ("nd_ns", "nd_na")]
        ns_packets = [p for p in packets if p.traffic_type == "nd_ns"]
        na_packets = [p for p in packets if p.traffic_type == "nd_na"]

        # Уникальные адреса в NS и NA
        unique_ns_targets = len(set(
            p.icmpv6_target_address for p in ns_packets if p.icmpv6_target_address
        ))
        unique_na_targets = len(set(
            p.icmpv6_target_address for p in na_packets if p.icmpv6_target_address
        ))

        # Количество NS/NA на один исходный адрес
        sources = [p.src_ipv6 for p in nd_packets]
        unique_sources = len(set(sources))
        ns_per_source = len(ns_packets) / unique_sources if unique_sources > 0 else 0.0
        na_per_source = len(na_packets) / unique_sources if unique_sources > 0 else 0.0

        # Возвращаем только признаки, которых ещё нет в ICMPv6-группе:
        # количество NS/NA уже даёт _extract_icmpv6_features как
        # neighbor_solicitation_count / neighbor_advertisement_count.
        # Раньше здесь возвращалось 6 значений, которых не было в FeatureSchema,
        # из-за чего extract() падал на assert о длине вектора.
        return [
            float(unique_ns_targets),
            float(unique_na_targets),
            ns_per_source,
            na_per_source,
        ]

    def _extract_ra_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков Router Advertisement (RA).

        RA сообщения используются для объявления маршрутизаторов и
        конфигурации сети. Аномальные RA могут указывать на атаку
        (например, RA flood или rogue router).
        """
        # Фильтруем RA-пакеты
        ra_packets = [p for p in packets if p.traffic_type == "ra"]
        rs_packets = [p for p in packets if p.traffic_type == "rs"]

        ra_count = len(ra_packets)
        rs_count = len(rs_packets)

        # Уникальные источники RA
        unique_ra_sources = len(set(p.src_ipv6 for p in ra_packets))

        # Средний интервал между RA (в секундах)
        if ra_count > 1:
            ra_timestamps = sorted([p.timestamp for p in ra_packets])
            ra_intervals = [
                ra_timestamps[i + 1] - ra_timestamps[i] for i in range(len(ra_timestamps) - 1)
            ]
            ra_interval_mean = statistics.mean(ra_intervals)
            ra_interval_std = statistics.stdev(ra_intervals) if len(ra_intervals) > 1 else 0.0
        else:
            ra_interval_mean = 0.0
            ra_interval_std = 0.0

        # Среднее значение router_lifetime
        lifetimes = [p.router_lifetime for p in ra_packets if p.router_lifetime is not None]
        router_lifetime_mean = statistics.mean(lifetimes) if lifetimes else 0.0

        # Среднее количество префикс-опций
        prefix_counts = [len(p.prefix_info_list) for p in ra_packets]
        prefix_count_mean = statistics.mean(prefix_counts) if prefix_counts else 0.0

        return [
            float(ra_count),
            float(rs_count),
            float(unique_ra_sources),
            ra_interval_mean,
            ra_interval_std,
            router_lifetime_mean,
            prefix_count_mean,
        ]

    def _extract_scanning_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение признаков сканирования.

        Сканирование сети — это попытка обнаружить активные хосты
        или открытые порты. Характеризуется большим количеством
        уникальных адресов/портов от одного источника.
        """
        # Уникальные целевые порты
        dst_ports = [p.dst_port for p in packets if p.dst_port is not None]
        unique_destination_ports = len(set(dst_ports))

        # Количество попыток соединений (SYN без ACK)
        tcp_packets = [p for p in packets if p.is_tcp]
        syn_packets = [p for p in tcp_packets if p.tcp_flags and "S" in p.tcp_flags]
        connection_attempts = len(syn_packets)

        # Отношение неудачных соединений (RST / SYN)
        rst_packets = [p for p in tcp_packets if p.tcp_flags and "R" in p.tcp_flags]
        connection_failure_ratio = (
            len(rst_packets) / connection_attempts if connection_attempts > 0 else 0.0
        )

        # Количество целей на один источник
        src_to_dst = defaultdict(set)
        for p in packets:
            src_to_dst[p.src_ipv6].add(p.dst_ipv6)
        destinations_per_source = statistics.mean(
            [len(dst) for dst in src_to_dst.values()]
        ) if src_to_dst else 0.0

        return [
            float(unique_destination_ports),
            float(connection_attempts),
            connection_failure_ratio,
            destinations_per_source,
        ]

    def _extract_tcp_udp_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение TCP/UDP признаков.

        Даже если основная тема — IPv6, внутри могут идти TCP/UDP потоки.
        """
        tcp_packets = [p for p in packets if p.is_tcp]
        udp_packets = [p for p in packets if p.is_udp]

        tcp_count = len(tcp_packets)
        udp_count = len(udp_packets)

        # Считаем TCP флаги
        syn_count = sum(1 for p in tcp_packets if p.tcp_flags and "S" in p.tcp_flags)
        ack_count = sum(1 for p in tcp_packets if p.tcp_flags and "A" in p.tcp_flags)
        rst_count = sum(1 for p in tcp_packets if p.tcp_flags and "R" in p.tcp_flags)
        fin_count = sum(1 for p in tcp_packets if p.tcp_flags and "F" in p.tcp_flags)

        # Отношение SYN/ACK (при атаке SYN flood: много SYN, мало ACK)
        syn_ack_ratio = syn_count / ack_count if ack_count > 0 else 0.0

        # Отношение RST
        rst_ratio = rst_count / tcp_count if tcp_count > 0 else 0.0

        return [
            float(tcp_count),
            float(udp_count),
            float(syn_count),
            float(ack_count),
            float(rst_count),
            float(fin_count),
            syn_ack_ratio,
            rst_ratio,
        ]

    def _extract_behavioral_features(self, packets: list[Any]) -> list[float]:
        """
        Извлечение поведенческих признаков (энтропия).

        Энтропия показывает, насколько "случайно" распределены адреса/порты.
        Низкая энтропия = трафик идёт на один адрес (нормально для клиента).
        Высокая энтропия = трафик идёт на много адресов (возможно сканирование).
        """
        if not packets:
            return [0.0, 0.0, 0.0]

        # Энтропия исходных адресов
        src_addresses = [p.src_ipv6 for p in packets]
        source_entropy = self._calculate_entropy(src_addresses)

        # Энтропия целевых адресов
        dst_addresses = [p.dst_ipv6 for p in packets]
        destination_entropy = self._calculate_entropy(dst_addresses)

        # Энтропия портов
        ports = [p.dst_port for p in packets if p.dst_port is not None]
        port_entropy = self._calculate_entropy(ports) if ports else 0.0

        return [source_entropy, destination_entropy, port_entropy]

    def _calculate_entropy(self, values: list[Any]) -> float:
        """
        Вычисление энтропии Шеннона для списка значений.

        H(X) = -Σ p_i * log2(p_i)

        где p_i — вероятность значения i.

        Аргументы:
            values: список значений (адреса, порты и т.д.)

        Возвращает:
            Энтропию в битах
        """
        if not values:
            return 0.0

        # Считаем частоту каждого значения
        counter = Counter(values)
        total = len(values)

        # Вычисляем энтропию
        entropy = 0.0
        for count in counter.values():
            probability = count / total
            if probability > 0:
                entropy -= probability * math.log2(probability)

        return entropy


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def extract_features_from_windows(
    windows: list[list[Any]],
    window_size_sec: float = 5.0,
) -> list[list[float]]:
    """
    Извлечение признаков из нескольких временных окон.

    Аргументы:
        windows: список списков пакетов (каждое окно — один список)
        window_size_sec: размер окна в секундах

    Возвращает:
        Список векторов признаков (по одному на каждое окно)
    """
    extractor = FeatureExtractor(window_size_sec=window_size_sec)
    return [extractor.extract(window) for window in windows]


# ======================================================================
