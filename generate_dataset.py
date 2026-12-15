#!/usr/bin/env python3
"""
Генерация синтетического датасета и проверка его сигнатурами.

Шаги:
1. Генерирует PCAP-файлы по классам (offline — в сеть ничего не отправляется).
2. Собирает матрицу признаков из PCAP по временным окнам.
3. Проверяет, что правила из ``rules/manual`` срабатывают так, как ожидается:
   на легитимном трафике — ни одного правила, на атаках — хотя бы те,
   что указаны в ``EXPECTED_RULES``.
4. Сохраняет таблицу признаков с метками в CSV.

Метки известны по построению: файл создаётся генератором одного класса.

Пример:
    python generate_dataset.py --windows 40 --seed 42
    python generate_dataset.py --rebuild --windows 40
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

from src.dataset.builder import DatasetBundle, build_dataset
from src.dataset.generator import DatasetGenerator, load_manifest
from src.dataset.synthesis import EXPECTED_RULES, WINDOW_BUILDERS
from src.signatures.engine import SignatureEngine

DEFAULT_OUT = Path("data/processed/synthetic")
DEFAULT_FEATURES = Path("data/features/synthetic.csv")
DEFAULT_RULES = Path("rules/manual")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Разбор аргументов командной строки."""
    parser = argparse.ArgumentParser(
        description="Генерация синтетического IPv6-датасета и проверка сигнатурами",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--windows",
        type=int,
        default=40,
        help="число временных окон на каждый класс",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="зерно генерации (одинаковый seed -> одинаковые файлы)",
    )
    parser.add_argument(
        "--window-size",
        type=float,
        default=5.0,
        help="размер временного окна в секундах (пороги правил заданы для 5 с)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=sorted(WINDOW_BUILDERS),
        choices=sorted(WINDOW_BUILDERS),
        help="классы, которые нужно сгенерировать",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="каталог для PCAP-файлов и manifest.json",
    )
    parser.add_argument(
        "--features-out",
        type=Path,
        default=DEFAULT_FEATURES,
        help="куда сохранить CSV с признаками и метками",
    )
    parser.add_argument(
        "--rules-dir",
        type=Path,
        default=DEFAULT_RULES,
        help="каталог с JSON-правилами сигнатур",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="не генерировать PCAP, а пересобрать признаки из уже существующих",
    )
    return parser.parse_args(argv)


def verify_signatures(
    bundle: DatasetBundle,
    rules_dir: Path,
) -> tuple[list[str], list[str], dict[str, Counter]]:
    """
    Проверка: какие правила срабатывают на каждом классе.

    Возвращает:
        (ошибки, предупреждения, счётчик сработавших правил по классам)

    Ошибка ставится, если:
    - на легитимном трафике сработало хоть одно правило;
    - атака не сработала ни по одному из ожидаемых правил.

    Лишние правила (сработавшие, но не ожидающиеся) — предупреждение.
    """
    engine = SignatureEngine(rules_dir=str(rules_dir))
    engine.load_rules()

    fired: dict[str, Counter] = {}
    for features, label in zip(bundle.features, bundle.labels, strict=True):
        match = engine.check(features, bundle.feature_names)
        fired.setdefault(label, Counter())
        fired[label].update(rule.id for rule in match.matched_rules)

    errors: list[str] = []
    warnings: list[str] = []

    for label in sorted(fired):
        expected = set(EXPECTED_RULES.get(label, []))
        seen = set(fired[label])

        if label not in EXPECTED_RULES:
            warnings.append(f"{label}: класса нет в EXPECTED_RULES — проверь ожидания")
            continue

        if not expected and seen:
            errors.append(
                f"{label}: на легитимном трафике сработали правила {sorted(seen)}"
            )

        missing = sorted(expected - seen)
        if missing:
            errors.append(f"{label}: не сработали ожидаемые правила {missing}")

        extra = sorted(seen - expected)
        if extra and expected:
            warnings.append(f"{label}: сработали дополнительные правила {extra}")

    return errors, warnings, fired


def print_report(
    bundle: DatasetBundle,
    fired: dict[str, Counter],
    errors: list[str],
    warnings: list[str],
) -> None:
    """Вывод сводной таблицы по датасету."""
    counts = Counter(bundle.labels)

    print()
    print("=" * 70)
    print("  СВОДКА ПО ДАТАСЕТУ")
    print("=" * 70)
    print(f"  Окон (примеров): {len(bundle)}")
    print(f"  Признаков:        {len(bundle.feature_names)}")
    print(f"  Классов:          {len(counts)}")
    print()
    print(f"  {'класс':<20} {'окон':>6}  сработавшие правила")
    print("  " + "-" * 66)
    for label in sorted(counts):
        rules = ", ".join(sorted(fired.get(label, {}))) or "—"
        marker = "ATK" if label in EXPECTED_RULES and EXPECTED_RULES[label] else "ben"
        print(f"  {label:<20} {counts[label]:>6}  [{marker}] {rules}")

    print()
    for warning in warnings:
        print(f"  [!] {warning}")
    for error in errors:
        print(f"  [x] {error}")

    if errors:
        print("\n  ПРОВЕРКА НЕ ПРОЙДЕНА")
    else:
        print("\n  Проверка пройдена: правила срабатывают в соответствии с ожиданиями.")
    print("=" * 70)


def main(argv: list[str] | None = None) -> int:
    """Точка входа CLI."""
    args = parse_args(argv)
    manifest_path = args.out / "manifest.json"

    if args.rebuild:
        if not manifest_path.exists():
            print(f"[x] Манифест не найден: {manifest_path}", file=sys.stderr)
            return 1
        print(f"[1/3] Пересборка признаков из {manifest_path}")
        manifest = load_manifest(manifest_path)
        print(f"      найдено файлов: {len(manifest.files)}, окон: {manifest.total_windows}")
    else:
        print(f"[1/3] Генерация PCAP в {args.out}")
        generator = DatasetGenerator(
            output_dir=args.out,
            window_size_sec=args.window_size,
            seed=args.seed,
        )
        manifest = generator.generate({label: args.windows for label in args.classes})
        for entry in manifest.files:
            print(f"      {entry.file:<24} окон: {entry.windows:>4}  пакетов: {entry.packets:>6}")
        print(
            f"      итого: файлов {len(manifest.files)}, "
            f"окон {manifest.total_windows}, пакетов {manifest.total_packets}"
        )

    print("[2/3] Сборка матрицы признаков")
    bundle = build_dataset(manifest_path)
    print(f"      окон: {len(bundle)}, признаков: {len(bundle.feature_names)}")

    print(f"[3/3] Проверка сигнатур по {args.rules_dir}")
    errors, warnings, fired = verify_signatures(bundle, args.rules_dir)

    print_report(bundle, fired, errors, warnings)

    args.features_out.parent.mkdir(parents=True, exist_ok=True)
    bundle.to_frame().to_csv(args.features_out, index=False, encoding="utf-8")
    print(f"\n  Таблица признаков: {args.features_out}")

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
