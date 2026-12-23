"""Генерация схем и формул для отчёта по НИР.

Выход:
    reports/schemes/*.png   — схемы (архитектура, методы, MLP, адаптация)
    reports/formulas/*.png  — формулы (метрики, слияние, адаптация, признаки)

Запуск: python reports/make_report_assets.py
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ROOT / "reports" / "schemes"
FORMULAS = ROOT / "reports" / "formulas"

plt.rcParams["font.family"] = ["Times New Roman", "Segoe UI", "Arial"]
plt.rcParams["mathtext.fontset"] = "stix"

# Палитра
C_DATA = "#dbe9f7"      # блоки данных
C_DETECT = "#e4f0e0"    # детекторы
C_FUSE = "#fdeeda"      # слияние
C_ADAPT = "#f3e3f3"     # адаптация
C_BORDER = "#4a5568"
C_ARROW = "#2d3748"


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def box(ax, x, y, w, h, text, fc, fs=10, weight="normal", wrap=22):
    """Прямоугольный блок с многострочным текстом."""
    ax.add_patch(
        FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.06,rounding_size=0.12",
            linewidth=1.4, edgecolor=C_BORDER, facecolor=fc,
        )
    )
    lines = []
    for part in text.split("\n"):
        lines.extend(textwrap.wrap(part, wrap) or [""])
    ax.text(
        x + w / 2, y + h / 2, "\n".join(lines),
        ha="center", va="center", fontsize=fs, weight=weight, linespacing=1.35,
    )


def arrow(ax, x1, y1, x2, y2, style="-|>", color=C_ARROW, lw=1.6, ls="-"):
    """Стрелка между блоками."""
    ax.add_patch(
        FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle=style, mutation_scale=16,
            color=color, lw=lw, linestyle=ls, shrinkA=2, shrinkB=2,
        )
    )


def new_axes(width=16, height=9):
    """Пустое полотно без осей."""
    fig, ax = plt.subplots(figsize=(width, height))
    ax.set_xlim(0, width)
    ax.set_ylim(0, height)
    ax.axis("off")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    return fig, ax


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {path.relative_to(ROOT)}")


# =============================================================================
# СХЕМА 1. ОБЩАЯ АРХИТЕКТУРА МЕТОДА
# =============================================================================

def scheme_architecture() -> None:
    fig, ax = new_axes(16, 9)

    # Заголовки этапов
    for x, title in ((0.4, "Этап 1. Подготовка данных (офлайн)"),
                     (5.6, "Этап 2. Детекторы"),
                     (10.9, "Этап 3. Слияние и решение")):
        ax.text(x + 2.1, 8.55, title, ha="center", fontsize=13, weight="bold")

    # Этап 1
    box(ax, 0.4, 6.6, 4.3, 1.4,
        "Генератор трафика Scapy\nwrpcap(), без сокетов\n2001:db8::/32, fe80::/10", C_DATA)
    box(ax, 0.4, 4.7, 4.3, 1.3, "PCAP-файлы: 6 классов\nокна по 5 с", C_DATA)
    box(ax, 0.4, 2.8, 4.3, 1.3, "Нарезка окон\nsrc/dataset/windows.py", C_DATA)
    box(ax, 0.4, 0.9, 4.3, 1.3, "Извлечение признаков\n62 признака", C_DATA, weight="bold")

    arrow(ax, 2.55, 6.6, 2.55, 6.05)
    arrow(ax, 2.55, 4.7, 2.55, 4.15)
    arrow(ax, 2.55, 2.8, 2.55, 2.25)

    # Этап 2
    box(ax, 5.6, 6.4, 4.4, 1.6,
        "Сигнатурный движок\n8 правил rules/manual/*.json\nдетерминированный, 0/1", C_DETECT)
    box(ax, 5.6, 3.9, 4.4, 1.6,
        "Random Forest\n100 деревьев, depth=20\nобучение по меткам", C_DETECT, weight="bold")
    box(ax, 5.6, 1.4, 4.4, 1.6,
        "Isolation Forest\n100 деревьев, contam=0.05\nобучение только на норме", C_DETECT)

    # Этап 3
    box(ax, 10.9, 5.6, 4.7, 1.7,
        "Взвешенная сумма\ns = 0.4·s_RF + 0.3·s_IF + 0.3·s_SIG", C_FUSE, weight="bold")
    box(ax, 10.9, 3.3, 4.7, 1.4,
        "Пороги:\ns < 0.30 → Normal\n0.30..0.70 → Suspicious\ns > 0.70 → Attack", C_FUSE, fs=9)
    box(ax, 10.9, 1.1, 4.7, 1.3,
        "Risk Score / DetectionEvent\nотчёт и журнал событий", C_FUSE)

    arrow(ax, 4.75, 1.55, 5.55, 7.0)   # признаки -> сигнатуры
    arrow(ax, 4.75, 1.55, 5.55, 4.7)   # признаки -> RF
    arrow(ax, 4.75, 1.55, 5.55, 2.2)   # признаки -> IF
    arrow(ax, 10.05, 7.2, 10.85, 6.6)
    arrow(ax, 10.05, 4.7, 10.85, 6.3)
    arrow(ax, 10.05, 2.2, 10.85, 6.0)
    arrow(ax, 13.25, 5.6, 13.25, 4.75)
    arrow(ax, 13.25, 3.3, 13.25, 2.45)

    # Этап 4 (адаптация, перспектива) — пунктир
    box(ax, 5.6, 0.15, 4.4, 0.9,
        "Адаптация: EWMA-пороги + кандидаты сигнатур", C_ADAPT, fs=9)
    arrow(ax, 10.9, 1.6, 10.05, 0.9, ls="--", color="#805ad5")
    arrow(ax, 5.55, 0.6, 4.8, 0.6, ls="--", color="#805ad5")

    save(fig, SCHEMES / "01_architecture.png")


# =============================================================================
# СХЕМА 2. КЛАССИФИКАЦИЯ МЕТОДОВ ОБНАРУЖЕНИЯ (для теории)
# =============================================================================

def scheme_methods() -> None:
    fig, ax = new_axes(16, 8)

    box(ax, 5.6, 6.7, 4.8, 1.1, "Методы обнаружения сетевых атак", C_FUSE,
        fs=13, weight="bold", wrap=34)

    branches = [
        (0.3, "Сигнатурные\n(Snort, Suricata)\nправила и пороги,\nточно, но ручные", C_DATA),
        (4.3, "Статистические /\nаномальные\nEWMA-пороги,\nбез разметки", C_DATA),
        (8.3, "Машинное обучение\nsupervised: RF, MLP\n"
              "unsupervised: IF, LOF,\nOne-Class SVM", C_DETECT),
        (12.3, "Гибридные\nправила + ML\nинтерпретируемость\n+ адаптивность", C_ADAPT),
    ]
    for x, text, fc in branches:
        box(ax, x, 4.4, 3.4, 1.8, text, fc, fs=10)
        arrow(ax, 8.0, 6.7, x + 1.7, 6.25)

    box(ax, 4.3, 1.6, 7.4, 1.5,
        "Разработанный метод: RF + Isolation Forest + сигнатурный движок\n"
        "со слиянием решений и адаптивными порогами",
        "#d6f5d6", fs=12, weight="bold", wrap=52)
    arrow(ax, 14.0, 4.4, 11.0, 3.15, ls="--", color="#805ad5")
    arrow(ax, 10.0, 4.4, 9.5, 3.15)
    arrow(ax, 6.0, 4.4, 7.5, 3.15, ls="--", color="#805ad5")

    save(fig, SCHEMES / "02_detection_methods.png")


# =============================================================================
# СХЕМА 3. АРХИТЕКТУРА МНОГОСЛОЙНОГО ПЕРЦЕПТРОНА
# =============================================================================

def scheme_mlp() -> None:
    fig, ax = new_axes(16, 8)

    ax.text(8, 7.5, "Многослойный перцептрон (сравнительный эксперимент)",
            ha="center", fontsize=14, weight="bold")

    layers = [
        ("Вход\n62 признака\n(StandardScaler)", 1.6, C_DATA),
        ("Скрытый 1\n64 нейрона\nReLU", 5.6, C_DETECT),
        ("Скрытый 2\n32 нейрона\nReLU", 9.6, C_DETECT),
        ("Выход\n1 нейрон\nsigmoid", 13.6, C_FUSE),
    ]
    # Сколько кружков рисуем (для 62 входов — сокращаем, иначе слипаются)
    counts = [12, 12, 8, 3]
    centers = {}

    for (label, x, fc), n in zip(layers, counts, strict=True):
        box(ax, x - 0.4, 0.9, 2.6, 5.4, "", fc)  # рамка слоя
        ax.text(x + 0.9, 6.75, label, ha="center", va="bottom",
                fontsize=10, weight="bold")
        ys = [1.35 + i * (4.5 / (n - 1)) for i in range(n)] if n > 1 else [3.6]
        centers[x] = ys
        for y in ys:
            ax.add_patch(
                plt.Circle((x + 0.9, y), 0.15, facecolor="white",
                           edgecolor=C_BORDER, lw=1.3, zorder=3)
            )

    # Связи (каждый нейрон предыдущего слоя — к первым четырём следующего)
    xs = sorted(centers)
    for i in range(len(xs) - 1):
        for y1 in centers[xs[i]]:
            for y2 in centers[xs[i + 1]][:4]:
                arrow(ax, xs[i] + 1.05, y1, xs[i + 1] + 0.75, y2,
                      lw=0.6, color="#a0aec0")

    ax.text(8, 0.35,
            "Метрика: F1 = 1.0000 ± 0.0000 (5-fold CV) — сопоставима с Random Forest",
            ha="center", fontsize=11, style="italic")

    save(fig, SCHEMES / "03_mlp.png")


# =============================================================================
# СХЕМА 4. АДАПТИВНЫЙ КОНТУР ОБНАРУЖЕНИЯ
# =============================================================================

def scheme_adaptive() -> None:
    fig, ax = new_axes(16, 8)

    ax.text(8, 7.5, "Адаптивный контур обнаружения (EWMA-пороги и кандидаты правил)",
            ha="center", fontsize=14, weight="bold")

    # Левая ветвь: адаптация порогов
    box(ax, 0.5, 5.4, 3.6, 1.3, "Поток оценок\nнормального трафика s(t)", C_DATA)
    box(ax, 0.5, 3.4, 3.6, 1.4, "EWMA:\nμ(t) = α·x(t) + (1−α)·μ(t−1)\nσ(t) — скользящее отклонение",
        C_DATA, fs=9)
    box(ax, 0.5, 1.4, 3.6, 1.3, "Динамический порог\nτ(t) = μ(t) + k·σ(t), k = 3", C_ADAPT, fs=10)
    arrow(ax, 2.3, 5.4, 2.3, 4.85)
    arrow(ax, 2.3, 3.4, 2.3, 2.75)

    # Центр: решение
    box(ax, 5.6, 3.4, 4.2, 1.6, "Текущая оценка s(t)\nсравнение с τ(t)\n→ Normal / Attack", C_FUSE,
        weight="bold")
    arrow(ax, 4.15, 2.05, 5.55, 3.7)
    arrow(ax, 4.15, 6.05, 5.55, 4.6)

    # Правая ветвь: кандидаты сигнатур
    box(ax, 11.0, 5.4, 4.6, 1.3, "Аномалия без сигнатуры\n(s_IF высокий, правил нет)", C_DETECT)
    box(ax, 11.0, 3.4, 4.6, 1.4, "Повторяемость признаков\n≥ N раз → кандидат правила", C_DETECT)
    box(ax, 11.0, 1.4, 4.6, 1.3, "Валидация на истории\n→ активация сигнатуры", "#d6f5d6")
    arrow(ax, 13.3, 5.4, 13.3, 4.85)
    arrow(ax, 13.3, 3.4, 13.3, 2.75)

    # Обратные связи
    arrow(ax, 11.0, 6.05, 9.85, 4.7, ls="--", color="#805ad5")
    arrow(ax, 11.0, 2.05, 9.85, 3.7, ls="--", color="#805ad5")

    ax.text(8, 0.6,
            "Реализовано как модули src/adaptation/ (кандидаты, EWMA-пороги) — "
            "интеграция в контур, перспектива работы",
            ha="center", fontsize=11, style="italic", color="#555555")

    save(fig, SCHEMES / "04_adaptive_loop.png")


# =============================================================================
# ФОРМУЛЫ
# =============================================================================

def _formula_figure(lines: list[str], height: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(13, height))
    ax.axis("off")
    ax.set_xlim(0, 13)
    ax.set_ylim(0, height)
    n = len(lines)
    for i, line in enumerate(lines):
        y = height - (i + 0.7) * (height / n)
        ax.text(6.5, y, line, ha="center", va="center", fontsize=17)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    return fig


def formulas() -> None:
    # Метрики качества
    fig = _formula_figure([
        r"$\mathrm{Precision} = \dfrac{TP}{TP + FP}$",
        r"$\mathrm{Recall} = \dfrac{TP}{TP + FN}$",
        r"$F_1 = 2 \cdot \dfrac{\mathrm{Precision} \cdot \mathrm{Recall}}"
        r"{\mathrm{Precision} + \mathrm{Recall}}$",
        r"$\mathrm{FPR} = \dfrac{FP}{FP + TN}$",
        r"$\mathrm{Accuracy} = \dfrac{TP + TN}{TP + TN + FP + FN}$",
        r"$\mathrm{Specificity} = \dfrac{TN}{TN + FP}, \qquad"
        r"\mathrm{Balanced\ Accuracy} = \dfrac{\mathrm{Recall} + \mathrm{Specificity}}{2}$",
    ], height=9)
    save(fig, FORMULAS / "metrics.png")

    # Слияние решений
    fig = _formula_figure([
        r"$s = w_{RF}\, s_{RF} + w_{IF}\, s_{IF} + w_{SIG}\, s_{SIG}$",
        r"$= 0.4 \cdot s_{RF} + 0.3 \cdot s_{IF} + 0.3 \cdot s_{SIG}$",
        r"$\hat{y} = \mathrm{Normal}$, если $s < 0.30$",
        r"$\hat{y} = \mathrm{Suspicious}$, если $0.30 \leq s \leq 0.70$",
        r"$\hat{y} = \mathrm{Attack}$, если $s > 0.70$",
    ], height=7)
    save(fig, FORMULAS / "fusion.png")

    # Адаптация порогов
    fig = _formula_figure([
        r"$\mu(t) = \alpha \, x(t) + (1 - \alpha)\, \mu(t-1)$",
        r"$\tau(t) = \mu(t) + k \, \sigma(t), \qquad k = 3$",
        r"$\mathrm{Attack}$, если $s(t) > \tau(t)$",
    ], height=5)
    save(fig, FORMULAS / "ewma.png")

    # Признаки
    fig = _formula_figure([
        r"$H(X) = - \sum_{i=1}^{n} p_i \log_2 p_i$",
        r"$r_{echo} = \dfrac{N_{req}}{\max(N_{reply},\, 1)}$",
        r"$r_{frag} = \dfrac{N_{frag}}{\max(N_{all},\, 1)}$",
    ], height=5.5)
    save(fig, FORMULAS / "features.png")


# =============================================================================

def main() -> int:
    print("[Assets] Схемы:")
    scheme_architecture()
    scheme_methods()
    scheme_mlp()
    scheme_adaptive()
    print("[Assets] Формулы:")
    formulas()
    print("[Assets] Готово.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
