"""Сборка отчёта по научно-исследовательской практике в формате .docx.

Тема: Разработка метода адаптивного обнаружения сетевых атак в IPv6-среде
на основе машинного обучения и сигнатурного анализа.

Все цифры берутся из:
    reports/experiments/training_results.md
    reports/experiments/synthetic_dataset.md
Ничего не выдумывается — при отсутствии данных ставится явная оговорка.

Запуск (из корня проекта):
    python reports/make_report_doc.py

Выход: reports/Отчет_по_НИР_IPv6_IDS.docx
"""

from __future__ import annotations

import sys
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SCHEMES = ROOT / "reports" / "schemes"
SCREENSHOTS = ROOT / "reports" / "screenshots"
OUTPUT = ROOT / "reports" / "Отчет_по_НИР_IPv6_IDS.docx"

FONT = "Times New Roman"
FIGURE_NO = 0
TABLE_NO = 0
EQUATION_NO = 0
SHOT_NO = 0
TOC_ENTRIES: list[tuple[int, str]] = []

# ширина текстового поля (А4: 21 - 3 - 1.5)
TEXT_WIDTH = 16.5


# =============================================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# =============================================================================

def _set_run_font(run, size: int = 14, bold: bool = False, italic: bool = False,
                  color: RGBColor | None = None) -> None:
    run.font.name = FONT
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color is not None:
        run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:eastAsia"), FONT)


def h1(doc: Document, text: str) -> None:
    TOC_ENTRIES.append((1, text))
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(10)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _set_run_font(p.add_run(text), size=16, bold=True, color=RGBColor(0, 0, 0))


def h2(doc: Document, text: str) -> None:
    TOC_ENTRIES.append((2, text))
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(12)
    p.paragraph_format.space_after = Pt(6)
    _set_run_font(p.add_run(text), size=14, bold=True, color=RGBColor(0, 0, 0))


def h3(doc: Document, text: str) -> None:
    TOC_ENTRIES.append((3, text))
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    _set_run_font(p.add_run(text), size=14, bold=True, italic=True,
                  color=RGBColor(0, 0, 0))


def para(doc: Document, text: str, indent: bool = True, size: int = 14,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, italic: bool = False) -> None:
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    if indent:
        p.paragraph_format.first_line_indent = Cm(1.25)
    _set_run_font(p.add_run(text), size=size, italic=italic)


def bullet(doc: Document, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.line_spacing = 1.3
    p.paragraph_format.space_after = Pt(2)
    _set_run_font(p.add_run(text), size=14)


def _add_rich_run(p, text: str, size: int = 14) -> None:
    """Добавляет текст с разметкой: _{...} нижний индекс,
    ^{...} верхний индекс, ~{...} прямой (нерегулярный) шрифт.
    По умолчанию весь текст формул — курсив (переменные)."""
    i = 0
    plain: list[str] = []

    def flush() -> None:
        if plain:
            _set_run_font(p.add_run("".join(plain)), size=size, italic=True)
            plain.clear()

    while i < len(text):
        ch = text[i]
        if ch in "_^~" and i + 1 < len(text) and text[i + 1] == "{":
            j = text.find("}", i + 2)
            if j == -1:
                plain.append(text[i:])
                break
            flush()
            inner = text[i + 2 : j]
            run = p.add_run(inner)
            _set_run_font(run, size=size, italic=(ch != "~"))
            if ch == "_":
                run.font.subscript = True
            elif ch == "^":
                run.font.superscript = True
            i = j + 1
        else:
            plain.append(ch)
            i += 1
    flush()


def formula(doc: Document, blocks: list[list[str]]) -> None:
    """Текстовые формулы с нумерацией «(N)».

    blocks — список блоков; каждый блок — список строк (переносы внутри
    блока), блок нумеруется одной цифрой.
    """
    global EQUATION_NO
    for lines in blocks:
        EQUATION_NO += 1
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.line_spacing = 1.3
        # табы: центр формулы + номер у правого поля
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH / 2), WD_TAB_ALIGNMENT.CENTER
        )
        p.paragraph_format.tab_stops.add_tab_stop(
            Cm(TEXT_WIDTH - 0.5), WD_TAB_ALIGNMENT.RIGHT
        )
        for k, line in enumerate(lines):
            if k:
                p.add_run().add_break()
            _set_run_font(p.add_run("\t"), size=14)
            _add_rich_run(p, line)
        _set_run_font(p.add_run("\t"), size=14)
        _set_run_font(p.add_run(f"({EQUATION_NO})"), size=14)
        after = doc.add_paragraph()
        after.paragraph_format.space_after = Pt(4)


def figure(doc: Document, path: Path, caption: str, width_cm: float = 15.5) -> None:
    """Схема/диаграмма-картинка + подпись «Рис. N»."""
    global FIGURE_NO
    FIGURE_NO += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(10)
    _set_run_font(cap.add_run(f"Рис. {FIGURE_NO} — {caption}"), size=12)


def table(doc: Document, headers: list[str], rows: list[list[str]],
          caption: str, widths: list[float] | None = None) -> None:
    """Таблица с заголовком и подписью «Таблица N»."""
    global TABLE_NO
    TABLE_NO += 1
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    _set_run_font(cap.add_run(f"Таблица {TABLE_NO} — {caption}"), size=12, bold=True)

    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, text in enumerate(headers):
        cell = t.rows[0].cells[i]
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        _set_run_font(cell.paragraphs[0].add_run(text), size=11, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, text in enumerate(row):
            cells[i].paragraphs[0].alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            _set_run_font(cells[i].paragraphs[0].add_run(text), size=11)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    after = doc.add_paragraph()
    after.paragraph_format.space_after = Pt(8)


def screenshot_placeholder(doc: Document, caption: str, hint: str,
                           height_cm: float = 7.0) -> None:
    """Скриншот интерфейса или рамка-заглушка.

    Если файл reports/screenshots/shotN.png существует (N = порядковый номер
    скриншота 1, 2, 3...), он вставляется в документ; иначе — заглушка
    с инструкцией.
    """
    global FIGURE_NO, SHOT_NO
    SHOT_NO += 1
    FIGURE_NO += 1
    shot = SCREENSHOTS / f"shot{SHOT_NO}.png"

    if shot.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(6)
        p.paragraph_format.space_after = Pt(2)
        p.add_run().add_picture(str(shot), width=Cm(15.5))
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_after = Pt(10)
        _set_run_font(cap.add_run(f"Рис. {FIGURE_NO} — {caption}"), size=12)
        return

    t = doc.add_table(rows=1, cols=1)
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.rows[0].cells[0]
    cell.width = Cm(15.5)
    # серая заливка
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:fill"), "F2F2F2")
    cell._tc.get_or_add_tcPr().append(shd)
    # высота строки
    tr = t.rows[0]._tr
    trPr = tr.get_or_add_trPr()
    trHeight = OxmlElement("w:trHeight")
    trHeight.set(qn("w:val"), str(int(height_cm * 567)))
    trHeight.set(qn("w:hRule"), "atLeast")
    trPr.append(trHeight)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(30)
    _set_run_font(p.add_run(f"[ МЕСТО ДЛЯ СКРИНШОТА {FIGURE_NO} ]\n"),
                  size=13, bold=True, color=RGBColor(0x66, 0x66, 0x66))
    _set_run_font(p.add_run(hint + "\n"), size=11, italic=True,
                  color=RGBColor(0x88, 0x88, 0x88))
    _set_run_font(p.add_run(f"положить файл: reports/screenshots/shot{SHOT_NO}.png"),
                  size=10, color=RGBColor(0x99, 0x99, 0x99))

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(4)
    cap.paragraph_format.space_after = Pt(10)
    _set_run_font(cap.add_run(f"Рис. {FIGURE_NO} — {caption}"), size=12)


def page_break(doc: Document) -> None:
    doc.add_page_break()


# =============================================================================
# ДОКУМЕНТ
# =============================================================================

def build() -> Path:
    doc = Document()
    TOC_ENTRIES.clear()

    # --- поля и стили ---
    section = doc.sections[0]
    section.top_margin = Cm(2)
    section.bottom_margin = Cm(2)
    section.left_margin = Cm(3)
    section.right_margin = Cm(1.5)

    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal.font.size = Pt(14)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)

    # заголовок оглавления + якорь: записи вставятся перед ним в конце
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    _set_run_font(p.add_run("ОГЛАВЛЕНИЕ"), size=16, bold=True)
    anchor = doc.add_paragraph()
    page_break(doc)

    _theory(doc)
    _practice(doc)
    _experiments(doc)
    _conclusion(doc)

    # сборка статического оглавления из заголовков
    for level, text in TOC_ENTRIES:
        entry = doc.add_paragraph()
        entry.paragraph_format.space_after = Pt(2)
        entry.paragraph_format.line_spacing = 1.3
        if level == 1:
            _set_run_font(entry.add_run(text), size=14, bold=True)
        elif level == 2:
            entry.paragraph_format.left_indent = Cm(0.75)
            _set_run_font(entry.add_run(text), size=14)
        else:
            entry.paragraph_format.left_indent = Cm(1.5)
            _set_run_font(entry.add_run(text), size=14, italic=True)
        anchor._p.addprevious(entry._p)

    doc.save(str(OUTPUT))
    return OUTPUT


# =============================================================================
# ЧАСТЬ 1. ТЕОРИЯ
# =============================================================================

def _theory(doc: Document) -> None:
    h1(doc, "1. Теоретические основы обнаружения атак в IPv6-среде")

    h2(doc, "1.1. Актуальность темы")
    para(doc,
         "Протокол IPv6 (RFC 8200) заменяет IPv4 и решает исчерпание адресного "
         "пространства: длина адреса выросла со 128 до 128 бит (2^128 возможных "
         "адресов против 2^32 в IPv4). Ключевое следствие для задачи обнаружения "
         "атак — в IPv6 нет широковещательных адресов, а разрешение имён и "
         "обнаружение соседей вынесены в отдельный протокол Neighbor Discovery "
         "(ND, RFC 4861), работающий поверх ICMPv6. Традиционные для IPv4 приёмы "
         "обнаружения — детекция широковещательных штормов, ARP-spoofing, "
         "сканирование по маске подсети — в IPv6 неприменимы или требуют "
         "полной переработки.")
    para(doc,
         "С другой стороны, ICMPv6 в IPv6 стал не просто вспомогательным, а "
         "критически важным протоколом: без него невозможны RA/RS (автоконфигурация), "
         "NS/NA (обнаружение соседей), DAD (проверка уникальности адреса), "
         "Path MTU Discovery. Отключение или фильтрация ICMPv6 «как в IPv4» "
         "ломает связность сети. Это создаёт принципиально новую поверхность атак: "
         "злоумышленник может подделывать RA-пакеты, затапливать сеть NS-запросами, "
         "блокировать DAD, использовать расширенные заголовки и фрагментацию "
         "для обхода средств инспекции трафика.")
    para(doc,
         "Практическая значимость подтверждается и тем, что большинство "
         "исследовательских наборов данных (CICIDS, UNSW-NB15 и их продолжения) "
         "построены преимущественно на IPv4-трафике, а размеченного корпуса "
         "нативного IPv6-трафика с атаками практически нет: воспроизводить "
         "атаки в живой сети этически и юридически нельзя, поэтому подготовка "
         "данных должна быть полностью офлайн. В рамках работы именно эта "
         "проблема решается собственным генератором трафика (раздел 2.2).")

    h2(doc, "1.2. Протокол Neighbor Discovery и его уязвимости")
    para(doc,
         "Протокол ND (RFC 4861) заменяет собой ARP и служит для пяти функций: "
         "обнаружение маршрутизатора (Router Solicitation / Router Advertisement, "
         "RS/RA), обнаружение соседа (Neighbor Solicitation / Neighbor "
         "Advertisement, NS/NA), проверка уникальности адреса (Duplicate Address "
         "Detection, DAD), перенаправление (Redirect) и обнаружение соседних "
         "маршрутизаторов. Работает ND по ссылке с помощью многопрессовой "
         "рассылки: NS уходит в группу solicited-node multicast "
         "(ff02::1:ffxx:xxxx), RA рассылается всем узлам (ff02::1).")
    para(doc,
         "Из архитектуры ND следуют основные векторы атак, которые рассматриваются "
         "в работе:")
    bullet(doc,
           "RA spoofing («rogue router»): подделка Router Advertisement с "
           "малым lifetime и атакующим шлюзом. Узлы перенаправляют трафик через "
           "злоумышленника; при lifetime = 0 RA используется и для DoS — "
           "адреса шлюза удаляются у всех узлов сегмента.")
    bullet(doc,
           "NS flood (ND cache exhaustion): поток Neighbor Solicitation на "
           "различные цели исчерпывает neighbor cache приёмника и потребляет "
           "полосу канала, так как на каждый NS ожидается NA.")
    bullet(doc,
           "DAD starvation / DAD attack: плотные NS-запросы на один адрес "
           "блокируют процесс проверки уникальности — адрес нельзя назначить, "
           "узел остаётся без связности.")
    bullet(doc,
           "Подделка NS/NA и перенаправление: перехват трафика через ложные "
           "Neighbor Advertisement (аналог ARP-spoofing, но поверх ICMPv6).")
    bullet(doc,
           "Атаки на SLAAC (RFC 4862): подделка RA с вредоносным DNS-параметром "
           "(RDNSS) или безprefix-делегированием, атака «privacy extension» "
           "для отслеживания узлов.")

    h2(doc, "1.3. Классы атак IPv6, рассматриваемые в работе")
    para(doc,
         "Полный спектр IPv6-атак шире, чем ND: сюда входят фрагментационные "
         "атаки (перекрывающиеся фрагменты, малые первый/последний фрагменты "
         "для обхода DPI), атаки через расширенные заголовки (цепочки "
         "Hop-by-Hop, Destination Options, Routing), ICMPv6-флуды, туннельные "
         "атаки (6to4, Teredo) и сканирование гигантского адресного пространства. "
         "В рамках работы выбраны шесть классов, покрывающие три семейства "
         "векторов (ND, ICMPv6, фрагментация):")
    table(
        doc,
        ["Класс", "Суть атаки", "Механизм обнаружения"],
        [
            ["benign", "Штатный трафик (фон)", "Правила не срабатывают"],
            ["icmpv6_flood",
             "Затопление Echo Request с одного адреса",
             "ICMPv6-FLOOD-001/002"],
            ["nd_flood",
             "NS-запросы к разным целям (исчерпание ND-кэша)",
             "ND-ANOMALY-001"],
            ["nd_dad",
             "NS-запросы на одну цель (блокировка DAD)",
             "ND-ANOMALY-002"],
            ["ra_spoofing",
             "Поддельные RA с lifetime = 0 от многих источников",
             "RA-ANOMALY-001/002"],
            ["fragmentation",
             "Поток первых фрагментов с малым объёмом данных",
             "FRAG-ATTACK-001/002"],
        ],
        caption="Классы атак и срабатываемые сигнатуры",
        widths=[3.2, 7.3, 5.0],
    )

    h2(doc, "1.4. Методы обнаружения сетевых атак")
    para(doc,
         "Существующие методы обнаружения вторжений принято делить на три "
         "большие группы по источнику знаний о норме и аномалии (рис. 1); "
         "разрабатываемый метод относится к гибридной ветви.")
    figure(doc, SCHEMES / "02_detection_methods.png",
           "Классификация методов обнаружения сетевых атак", 15.5)
    h3(doc, "Сигнатурные методы")
    para(doc,
         "Сигнатурный (правиловый) IDS сравнивает трафик с базой заранее "
         "известных признаков атак — сигнатур. Примеры промышленных систем — "
         "Snort и Suricata: правило описывает условия над потоком или пакетом "
         "(номера протоколов, счётчики, пороги) и при срабатывании генерирует "
         "событие с классом и важностью. Преимущества: полная интерпретируемость "
         "решения (можно объяснить, какое правило и почему сработало), отсутствие "
         "обучения и, следовательно, предсказуемое поведение, высокая точность "
         "на известных атаках. Недостатки: правило пишется вручную под каждую "
         "новую атаку, база устаревает, неизвестные (zero-day) атаки не "
         "обнаруживаются вовсе, а слишком чувствительные пороги дают ложные "
         "срабатывания на легитимном трафике.")
    h3(doc, "Статистические и методы машинного обучения")
    para(doc,
         "Аномальные (статистические) методы строят модель нормального "
         "поведения и помечают как аномалию отклонение от неё. Разделяют "
         "обучение с учителем (есть размеченные примеры нормы и атак) и без "
         "учителя (только норма или вообще без разметки). Ключевые алгоритмы, "
         "используемые в работе и в сравнительных экспериментах:")
    bullet(doc,
           "Random Forest (RF) — ансамбль решающих деревьев, обучаемых по "
           "меткам; устойчив к переобучению, не требует масштабирования "
           "признаков, даёт оценку важности признаков, что делает решение "
           "интерпретируемым.")
    bullet(doc,
           "Isolation Forest (IF) — обучается без меток только на нормальном "
           "трафике; строит случайные деревья, в которых аномальные объекты "
           "изолируются меньшим числом разветвлений; не требует разметки, "
           "но чувствителен к объёму и чистоте обучающей выборки нормы.")
    bullet(doc,
           "Local Outlier Factor (LOF) и One-Class SVM — методы без учителя, "
           "сравнивающие локальную плотность объекта с плотностью соседей "
           "(LOF) или строящие гиперповерхность вокруг нормы (OCSVM); в "
           "работе используются для сравнительного анализа и критически "
           "зависят от масштабирования признаков.")
    bullet(doc,
           "Нейросети (многослойный перцептрон, автоэнкодеры) — способны "
           "моделировать нелинейные зависимости, но требуют масштабирования, "
           "большего объёма данных и менее интерпретируемы.")
    h3(doc, "Гибридные методы")
    para(doc,
         "Гибридные системы объединяют сигнатурный и ML-компоненты: правила "
         "обеспечивают точность и объяснение на известных атаках, ML — "
         "адаптивность к ранее не встреченным паттернам. Именно такая "
         "архитектура — «сигнатурный движок + ансамбль моделей + слияние "
         "решений» — выбрана в качестве основы разрабатываемого метода.")

    h2(doc, "1.5. Адаптивность систем обнаружения")
    para(doc,
         "Слово «адаптивный» в теме работы означает два конкретных механизма, "
         "реализуемых в проекте:")
    bullet(doc,
           "Адаптация порогов. Статистика нормального трафика меняется во "
           "времени (смена нагрузки, новые сервисы), поэтому фиксированный "
           "порог даёт дрейф ложных срабатываний. Порог пересчитывается по "
           "экспоненциальному скользящему среднему (EWMA): "
           "μ(t) = α·x(t) + (1−α)·μ(t−1), а итоговый порог — "
           "τ(t) = μ(t) + k·σ(t) с коэффициентом k = 3 (правило «3σ»).")
    bullet(doc,
           "Адаптация знаний (генерация кандидатов сигнатур). Если система "
           "многократно фиксирует аномалию, для которой нет правила, но "
           "значения признаков повторяются (например, ra_count > 80 при "
           "unique_ra_sources > 3), формируется кандидат новой сигнатуры. "
           "Кандидат валидируется на исторических данных и только после "
           "успешной проверки активируется — так ML-часть «дозаряжает» "
           "сигнатурную базу, а правила остаются интерпретируемыми.")

    h2(doc, "1.6. Постановка задачи")
    para(doc,
         "Объект исследования — поток сетевого трафика IPv6. Предмет — метод "
         "обнаружения атак, объединяющий сигнатурный анализ и машинное обучение "
         "с адаптивными порогами.")
    para(doc,
         "Формально: на вход подаётся последовательность пакетов IPv6 "
         "{p₁, p₂, …, pₙ} с метками времени. Последовательность нарезается "
         "на скользящие окна наблюдения длиной T = 5 с. Для каждого окна "
         "вычисляется вектор признаков x ∈ ℝ⁶². Далее формируются три оценки: "
         "сигнатурная r(x) ∈ {0, 1} (и список сработавших правил), "
         "вероятность атаки от ансамбля s_RF(x) ∈ [0, 1] и оценка аномальности "
         "s_IF(x) ∈ [0, 1]. Оценки сливаются в итоговый риск-скор "
         "s(x) ∈ [0, 1], по которому окно классифицируется как Normal, "
         "Suspicious или Attack.")
    para(doc,
         "Требования к методу: (1) минимизация ложных срабатываний на легитимном "
         "трафике при высокой полноте обнаружения; (2) объяснимость каждого "
         "решения (сигнатура или вклад модели); (3) адаптация порогов и знаний "
         "без ручной перенастройки; (4) воспроизводимость экспериментов "
         "полностью офлайн-конвейером.")
    page_break(doc)


# =============================================================================
# ЧАСТЬ 2. ПРАКТИЧЕСКАЯ ЧАСТЬ
# =============================================================================

def _practice(doc: Document) -> None:
    h1(doc, "2. Практическая разработка метода")

    h2(doc, "2.1. Общая архитектура системы")
    para(doc,
         "Разработанная система представляет собой трёхэтапный конвейер "
         "(рис. 2): подготовка данных офлайн, параллельная работа трёх "
         "детекторов и слияние решений с формированием риск-скор. Отдельно "
         "выделен адаптивный контур, возвращающий обратную связь в детекторы.")
    figure(doc, SCHEMES / "01_architecture.png",
           "Общая архитектура разработанного метода обнаружения атак IPv6")

    h2(doc, "2.2. Подготовка данных: офлайн-генерация трафика")
    para(doc,
         "Так как стенда нет, а генерация атак в живой сети запрещена условием "
         "задачи, разработан собственный генератор трафика на основе библиотеки "
         "Scapy. Ключевое свойство: в модуле src/dataset/synthesis.py нет "
         "вызовов send, sendp, sr, sr1, sniff — пакеты конструируются в "
         "памяти и записываются в файл через wrpcap(). Ни один сокет не "
         "открывается, ни один байт не уходит в сеть. Используются только "
         "документационные адреса: 2001:db8::/32 (RFC 3849), link-local "
         "fe80::/10 и multicast ff02::… (в том числе solicited-node).")
    para(doc,
         "Каждый класс атак — отдельный PCAP-файл из 40 окон по 5 секунд; "
         "все окна файла получают метку класса, которая известна по "
         "построению, а не восстанавливается из данных. Воспроизводимость "
         "обеспечивается зерном: python generate_dataset.py --windows 40 "
         "--seed 42 даёт одинаковый результат при каждом запуске. Сводка "
         "по сгенерированному набору приведена в таблице 2.")
    table(
        doc,
        ["Класс", "Окон", "Пакетов", "Пакетов в окне (ср.)", "Сработавшие правила"],
        [
            ["benign", "40", "51 642", "1 291", "—"],
            ["icmpv6_flood", "40", "97 656", "2 441", "FLOOD-001, FLOOD-002"],
            ["nd_flood", "40", "81 814", "2 045", "ND-ANOMALY-001"],
            ["nd_dad", "40", "56 577", "1 414", "ND-ANOMALY-002"],
            ["ra_spoofing", "40", "53 570", "1 339", "RA-ANOMALY-001, -002"],
            ["fragmentation", "40", "12 088", "302", "FRAG-001, FRAG-002"],
            ["Итого", "240", "353 347", "—", "8 правил из 8"],
        ],
        caption="Состав синтетического набора данных (seed = 42)",
        widths=[3.4, 1.6, 2.6, 3.4, 4.5],
    )
    para(doc,
         "Важнейший методический приём — общий фоновый набор трафика для всех "
         "классов: каждое окно (включая benign) получает случайный состав "
         "фоновых компонентов — TCP-потоки, DNS-запросы, TCP RST, расширенные "
         "заголовки, Echo, NS/NA, RS и RA. Благодаря этому объёмы окон "
         "перекрываются между классами (benign: 269–2 222 пакетов; "
         "icmpv6_flood: 1 463–3 453), и число пакетов само по себе не может "
         "служить предиктором метки: классы различаются только составом "
         "трафика. Дополнительно введены регрессионные тесты, которые падают, "
         "если появится хотя бы один признак, идеально разделяющий классы "
         "одним порогом (сейчас таких признаков 0 из 62, как и константных).")

    h2(doc, "2.3. Извлечение признаков")
    para(doc,
         "Для каждого окна формируется вектор из 62 признаков в шести группах: "
         "общая статистика окна (число пакетов и байтов, длительность, "
         "скорости), IPv6-поля (hop limit, длины пакетов), расширенные "
         "заголовки (наличие Hop-by-Hop / Routing / Destination Options, "
         "их число), ICMPv6 (счётчики по типам, отношения запрос/ответ), "
         "Neighbor Discovery (счётчики NS/NA/RS/RA, число уникальных целей, "
         "средний lifetime RA) и поведенческие признаки (энтропии источников, "
         "назначений и портов).")
    formula(doc, [
        [r"H(X) = − Σ_{i} p_{i} · ~{log}_{2} p_{i}"],
        [r"r_{echo} = N_{req} / ~{max}(N_{reply}, 1)"],
        [r"r_{frag} = N_{frag} / ~{max}(N_{all}, 1)"],
    ])
    para(doc,
         "Отношения считаются с защитой от нулевого знаменателя: "
         "count / max(ответы, 1). Иначе флуд, на который жертва не ответила "
         "ни разу, давал inf и ломал как CSV-таблицу, так и модели — при этом "
         "именно неответивший флуд наиболее опасен. Монотонность при этом "
         "сохраняется: меньше ответов — больше отношение.")
    para(doc,
         "Служебные столбцы label, window_start и source в признаки не "
         "входят: source — точный предиктор метки (у каждого класса свой "
         "каталог генерации), его наличие превратило бы обучение в запоминание "
         "пути к файлу. Столбцы остаются в CSV только для разметки и "
         "разделения данных.")

    h2(doc, "2.4. Сигнатурный движок")
    para(doc,
         "Сигнатурный движок загружает правила из JSON-файлов каталога "
         "rules/manual и проверяет вектор признаков окна по всем правилам. "
         "Правило описывается идентификатором, описанием, важностью и списком "
         "условий над признаками; на выходе движок возвращает список "
         "сработавших правил, максимальную важность и балл 0/1. Всего "
         "реализовано 8 правил в четырёх файлах (fragmentation, icmpv6, nd, ra) "
         "— их состав и пороги приведены в разделе 1.3 (таблица 1) и в "
         "отчёте по датасету. Пороги настроены под окно наблюдения 5 с; "
         "при изменении размера окна их необходимо перенастраивать — это "
         "явное ограничение метода.")

    h2(doc, "2.5. Модели машинного обучения")
    h3(doc, "Random Forest — основной классификатор")
    para(doc,
         "Random Forest (100 деревьев, max_depth = 20) обучается по меткам "
         "на обучающей части выборки. Выбор обоснован тем, что ансамбль "
         "не требует масштабирования признаков, устойчив на малых выборках "
         "и даёт оценку важности признаков — то есть позволяет объяснить "
         "решение системы (раздел 3.5). Выход модели — вероятность атаки "
         "s_RF ∈ [0, 1].")
    h3(doc, "Isolation Forest — детектор аномалий без учителя")
    para(doc,
         "Isolation Forest (100 деревьев, contamination = 0.05) обучается "
         "исключительно на нормальном трафике: атаки в обучающей выборке "
         "исказили бы представление о норме. Выход — оценка аномальности "
         "s_IF ∈ [0, 1]. Как показывают эксперименты (раздел 3.3), при "
         "малом объёме выборки нормы (32 окна) этот детектор сам по себе "
         "ненадёжен, поэтому его роль в системе — вклад в слияние, а не "
         "самостоятельное решение.")
    h3(doc, "Нейросеть для сравнения")
    para(doc,
         "Для проверки обоснованности выбора ансамбля проведён эксперимент "
         "с многослойным перцептроном 62 → 64 → 32 → 1 (ReLU, sigmoid на "
         "выходе, L2-регуляризация alpha = 1e-3). Вход обязательно "
         "масштабируется StandardScaler'ом, обучаемым только на train. "
         "Архитектура показана на рис. 3.")
    figure(doc, SCHEMES / "03_mlp.png",
           "Архитектура многослойного перцептрона (сравнительный эксперимент)", 15.5)
    para(doc,
         "В проекте также реализованы LOF и One-Class SVM как дополнительные "
         "сравнительные модели (src/models/lof.py, one_class_svm.py); им "
         "предшествует обязательное масштабирование признаков "
         "(src/preprocessing/scaler.py).")

    h2(doc, "2.6. Слияние решений и риск-скор")
    para(doc,
         "Выходы трёх детекторов объединяются взвешенной суммой. Веса "
         "подобраны так, чтобы основной вклад давал обученный по меткам "
         "классификатор, а сигнатурный движок выступал верификатором, "
         "гасящим ложные срабатывания (формулы (4)–(5)):")
    formula(doc, [
        [r"s = w_{RF} · s_{RF} + w_{IF} · s_{IF} + w_{SIG} · s_{SIG}",
         r"= 0.4 · s_{RF} + 0.3 · s_{IF} + 0.3 · s_{SIG}"],
        [r"ŷ = ~{Normal}, ~{если} s < 0.30",
         r"ŷ = ~{Suspicious}, ~{если} 0.30 ≤ s ≤ 0.70",
         r"ŷ = ~{Attack}, ~{если} s > 0.70"],
    ])
    para(doc,
         "Трёхуровневая система решений (Normal / Suspicious / Attack) "
         "позволяет отделять уверенные атаки от пограничных окон: уровень "
         "Suspicious передаётся калькулятору риск-скора (src/fusion/risk_score.py), "
         "который формирует событие обнаружения DetectionEvent с признаками, "
         "вкладами каждого детектора и списком сработавших правил — этот "
         "журнал и есть то, что видит оператор.")

    h2(doc, "2.7. Адаптивный контур")
    para(doc,
         "Адаптивный контур (рис. 4) состоит из двух модулей. Модуль "
         "адаптации порогов (src/adaptation/threshold_adapter.py) отслеживает "
         "статистику оценок нормального трафика и пересчитывает порог по EWMA "
         "(формулы (6)–(8)). "
         "Модуль генерации кандидатов (src/adaptation/candidate_generator.py) "
         "накапливает аномалии без сигнатуры и при их повторяемости формирует "
         "кандидат правила, который проходит валидацию на исторических данных "
         "перед активацией.")
    formula(doc, [
        [r"μ(t) = α · x(t) + (1 − α) · μ(t − 1)"],
        [r"τ(t) = μ(t) + k · σ(t), ~{где} k = 3"],
        [r"~{Attack}, ~{если} s(t) > τ(t)"],
    ])
    figure(doc, SCHEMES / "04_adaptive_loop.png",
           "Адаптивный контур обнаружения: EWMA-пороги и кандидаты сигнатур", 15.5)
    para(doc,
         "Честный статус: оба модуля реализованы и покрыты кодом, но "
         "интеграция в основной контур обнаружения и экспериментальная "
         "проверка адаптивности — перспектива дальнейшей работы; в "
         "экспериментах раздела 3 система работает с фиксированными порогами.",
         italic=True)

    h2(doc, "2.8. Программная реализация и инструменты")
    para(doc,
         "Проект написан на Python 3.13, основные библиотеки: scikit-learn "
         "(модели), scapy (конструирование и чтение PCAP), pandas/numpy "
         "(таблицы), joblib (сохранение весов). Структура репозитория "
         "приведена в таблице 3.")
    table(
        doc,
        ["Каталог / файл", "Назначение"],
        [
            ["src/dataset/", "Генерация трафика, окна, сборка CSV, разделение"],
            ["src/features/", "Схема признаков и извлечение 62 признаков"],
            ["src/signatures/", "Движок правил и загрузчик JSON-сигнатур"],
            ["src/models/", "Random Forest, Isolation Forest, LOF, OCSVM"],
            ["src/fusion/", "Слияние решений и калькулятор риск-скор"],
            ["src/adaptation/", "EWMA-пороги и генерация кандидатов правил"],
            ["src/evaluation/", "Метрики и сравнение конфигураций"],
            ["rules/manual/", "8 сигнатур в 4 JSON-файлах"],
            ["main.py", "CLI: --train / --evaluate / --save-models"],
            ["ui/", "Локальный веб-интерфейс (только чтение PCAP)"],
            ["experiments/", "Скрипт экспериментов для отчёта"],
            ["tests/", "50 тестов (маркер training вне дефолтного прогона)"],
        ],
        caption="Структура программного комплекса",
        widths=[5.0, 10.5],
    )
    h3(doc, "Контроль качества и версионирование")
    bullet(doc,
           "Статический анализ: ruff check . — без замечаний (линтинг E, F, "
           "I, B, UP, длина строки 100).")
    bullet(doc,
           "Тесты: pytest — 39 пройденных в дефолтном прогоне + 11 обучающих "
           "тестов по маркеру training (суммарно 50). Обучение по умолчанию "
           "не запускается: python main.py только инициализирует систему, "
           "запуск обучения и оценки — только по явным флагам --train / "
           "--evaluate.")
    bullet(doc,
           "Версионирование: репозиторий на GitHub (приватный), ветка main. "
           "Обученные веса моделей (.joblib) хранятся через Git LFS — "
           "обычный git отклоняет большие бинарники, .gitattributes "
           "перенаправляет *.joblib в LFS. Мелкие артефакты (CSV признаков, "
           "схемы, отчёты) лежат в обычном git.")
    bullet(doc,
           "Воспроизводимость: фиксированные зерна (seed = 42), зафиксированные "
           "параметры моделей и порогов; эксперименты запускаются одной "
           "командой python experiments/run_experiments.py и записывают "
           "результат в reports/experiments/training_results.md.")

    h2(doc, "2.9. Пользовательский интерфейс")
    para(doc,
         "Для проверки метода на произвольном файле разработан локальный "
         "веб-интерфейс (ui/app.py, только стандартная библиотека Python). "
         "Запуск: python ui/app.py --port 8000 → http://127.0.0.1:8000. "
         "Интерфейс показывает статус моделей и правил, список демо-файлов "
         "PCAP из датасета, позволяет загрузить собственный .pcap (до 32 МБ) "
         "и выводит таблицу окон с оценками всех трёх детекторов, риск-скором, "
         "решением и сработавшими правилами. Интерфейс только читает файлы: "
         "генерации трафика и сокетов, кроме локального HTTP-сервера, в нём нет.")
    screenshot_placeholder(
        doc,
        caption="Главная страница интерфейса: статус моделей и выбор демо-файла",
        hint="Запустить python ui/app.py --port 8000, открыть "
             "http://127.0.0.1:8000 и снять окно браузера целиком",
    )
    screenshot_placeholder(
        doc,
        caption="Результаты анализа: сводка по окнам и таблица окон наблюдения",
        hint="Нажать «Проанализировать» на демонстрационном файле "
             "(например, icmpv6_flood.pcap) и снять таблицу результатов",
    )
    screenshot_placeholder(
        doc,
        caption="Детализация окна: вклады детекторов и ключевые признаки",
        hint="Кликнуть по строке окна в таблице результатов — внизу "
             "появятся признаки окна; снять фрагмент с детализацией",
    )
    page_break(doc)


# =============================================================================
# ЧАСТЬ 3. ЭКСПЕРИМЕНТЫ
# =============================================================================

def _experiments(doc: Document) -> None:
    h1(doc, "3. Экспериментальная часть")

    h2(doc, "3.1. Условия эксперимента")
    para(doc,
         "Эксперименты выполнены на синтетическом наборе из таблицы 2: "
         "240 окон, 62 признака, 6 классов. Данные разделены стратифицированно "
         "на обучающую (192 окна: 32 нормы и 160 атак) и тестовую (48 окон: "
         "8 нормы и 40 атак) части с зерном 42. Для устойчивости результата "
         "проведена 5-кратная стратифицированная кросс-валидация по всему "
         "набору. Параметры моделей — раздел 2.5, пороги слияния — "
         "формулы (4)–(5).")
    table(
        doc,
        ["Параметр", "Значение"],
        [
            ["Окон / признаков / классов", "240 / 62 / 6"],
            ["Разделение", "train 192 (32 норма, 160 атак) / test 48 (8 / 40)"],
            ["Зерно разделения", "42"],
            ["Кросс-валидация", "5-кратная стратифицированная"],
            ["Random Forest", "100 деревьев, max_depth = 20"],
            ["Isolation Forest", "100 деревьев, contamination = 0.05"],
            ["Нейросеть (MLP)", "62 → 64 → 32 → 1, StandardScaler, alpha = 1e-3"],
            ["Слияние", "0.4 · RF + 0.3 · IF + 0.3 · SIG"],
            ["Пороги", "Normal < 0.30, Attack > 0.70"],
        ],
        caption="Параметры эксперимента",
        widths=[5.5, 10.0],
    )

    h2(doc, "3.2. Метрики качества")
    para(doc,
         "Качество оценяется по матрице ошибок (TP — верно найденные атаки, "
         "FP — ложные срабатывания, TN — верно признанная норма, FN — "
         "пропущенные атаки) и шести метрикам:")
    formula(doc, [
        [r"~{Precision} = TP / (TP + FP)"],
        [r"~{Recall} = TP / (TP + FN)"],
        [r"F_{1} = 2 · ~{Precision} · ~{Recall} / (~{Precision} + ~{Recall})"],
        [r"~{FPR} = FP / (FP + TN)"],
        [r"~{Accuracy} = (TP + TN) / (TP + TN + FP + FN)"],
        [r"~{Specificity} = TN / (TN + FP),",
         r"~{Balanced Accuracy} = (~{Recall} + ~{Specificity}) / 2"],
    ])
    para(doc,
         "Для несбалансированных выборок (в тестовой части атак в 5 раз "
         "больше нормы) ключевыми являются precision, recall и F1, а также "
         "FPR — доля легитимных окон, помеченных как атака: именно FPR "
         "определяет пригодность IDS для реальной эксплуатации.")

    h2(doc, "3.3. Сравнение конфигураций и вклад каждого детектора")
    para(doc,
         "На отложенной выборке все три конфигурации ансамбля достигают "
         "F1 = 1.0000 (таблица 5). Различия проявляются при разборе "
         "отдельных детекторов (таблица 6).")
    table(
        doc,
        ["Конфигурация", "Precision", "Recall", "F1", "Accuracy", "FPR"],
        [
            ["Только Random Forest", "1.0000", "1.0000", "1.0000", "1.0000", "0.0000"],
            ["Random Forest + Isolation Forest", "1.0000", "1.0000", "1.0000",
             "1.0000", "0.0000"],
            ["Полная система (RF+IF+SIG)", "1.0000", "1.0000", "1.0000",
             "1.0000", "0.0000"],
        ],
        caption="Сравнение конфигураций на отложенной выборке",
        widths=[5.6, 2.2, 2.0, 2.0, 2.2, 1.5],
    )
    table(
        doc,
        ["Детектор", "Precision", "Recall", "F1", "FPR", "TP / FP / TN / FN"],
        [
            ["Random Forest", "1.0000", "1.0000", "1.0000", "0.0000", "40 / 0 / 8 / 0"],
            ["Isolation Forest", "0.8333", "1.0000", "0.9091", "1.0000",
             "40 / 8 / 0 / 0"],
            ["Signature Engine", "1.0000", "1.0000", "1.0000", "0.0000", "40 / 0 / 8 / 0"],
            ["Нейросеть (MLP)", "1.0000", "1.0000", "1.0000", "0.0000", "40 / 0 / 8 / 0"],
            ["Полная система (RF+IF+SIG)", "1.0000", "1.0000", "1.0000",
             "0.0000", "40 / 0 / 8 / 0"],
        ],
        caption="Вклад каждого детектора (отложенная выборка)",
        widths=[4.6, 2.2, 2.0, 2.0, 2.0, 3.0],
    )
    para(doc,
         "Ключевое наблюдение: Isolation Forest в одиночку даёт FPR = 1.0000 "
         "— все 8 нормальных окон помечены как атака. Причина методическая: "
         "детектор обучен всего на 32 образцах нормы, а параметр "
         "contamination = 0.05 задаёт порог аномальности, который на тесте "
         "не отличает норму от атаки. Именно поэтому слепое сложение RF и IF "
         "без правил в кросс-валидации немного проигрывает одному RF "
         "(0.9951 против 1.0000), а полная система со сглаживанием "
         "сигнатурным движком возвращает 1.0000: правила гасят ложные "
         "срабатывания, вносимые неразмеченный детектором. Это экспериментально "
         "подтверждает обоснованность гибридной схемы, заявленной в теме работы.")

    h2(doc, "3.4. Устойчивость результата: кросс-валидация")
    table(
        doc,
        ["Конфигурация", "F1 (mean ± std)", "Precision", "Recall", "FPR"],
        [
            ["Только Random Forest", "1.0000 ± 0.0000", "1.0000 ± 0.0000",
             "1.0000 ± 0.0000", "0.0000 ± 0.0000"],
            ["Random Forest + Isolation Forest", "0.9951 ± 0.0060",
             "0.9902 ± 0.0119", "1.0000 ± 0.0000", "0.0500 ± 0.0612"],
            ["Полная система (RF+IF+SIG)", "1.0000 ± 0.0000", "1.0000 ± 0.0000",
             "1.0000 ± 0.0000", "0.0000 ± 0.0000"],
            ["Нейросеть (MLP)", "1.0000 ± 0.0000", "1.0000 ± 0.0000",
             "1.0000 ± 0.0000", "0.0000 ± 0.0000"],
            ["Только сигнатурный анализ", "1.0000 ± 0.0000", "1.0000 ± 0.0000",
             "1.0000 ± 0.0000", "0.0000 ± 0.0000"],
        ],
        caption="Результаты 5-кратной кросс-валидации (весь набор)",
        widths=[4.8, 3.0, 3.0, 2.7, 3.0],
    )
    para(doc,
         "Разброс по F1 между фолдами не превышает 0.0060 — результат не "
         "является следствием удачного разбиения. Нейросеть демонстрирует "
         "сопоставимость с ансамблем (1.0000 ± 0.0000), поэтому выбор "
         "Random Forest в основной схеме обосновывается не точностью, а "
         "отсутствием необходимости в масштабировании, скоростью обучения "
         "и интерпретируемостью через важность признаков.")

    h2(doc, "3.5. Кривая обучения и анализ важности признаков")
    table(
        doc,
        ["Обучающих окон", "F1 (только RF)", "F1 (полная система)"],
        [
            ["19", "0.9873", "0.9873"],
            ["48", "1.0000", "1.0000"],
            ["96", "1.0000", "1.0000"],
            ["144", "1.0000", "1.0000"],
            ["192", "1.0000", "1.0000"],
        ],
        caption="Кривая обучения: зависимость F1 от объёма обучающей выборки",
        widths=[4.5, 5.0, 6.0],
    )
    para(doc,
         "Насыщение достигается уже на 48 окнах — метод не требует масштабной "
         "выборки, чтобы освоить конвейер. Топ-5 важных признаков Random "
         "Forest: payload_length_std (0.1715), std_packet_size (0.1714), "
         "destination_entropy (0.1312), payload_length_mean (0.0638), "
         "mean_packet_size (0.0511). Это физически осмысленные величины: "
         "однородность размеров пакетов и концентрация назначения — объективные "
         "свойства флуда, а не служебные поля датасета.")
    table(
        doc,
        ["Проверка датасета", "Результат"],
        [
            ["Константных признаков", "0 из 62"],
            ["Признаков, идеально разделяющих классы одним порогом", "0 из 62"],
            ["Сильнейший одиночный признак",
             "std_packet_size, accuracy = 0.979"],
        ],
        caption="Диагностика набора данных (защита от утечки признаков)",
        widths=[10.0, 5.5],
    )
    para(doc,
         "Эти проверки закреплены регрессионными тестами: если при следующей "
         "доработке генератора фоновые компоненты окна окажутся только у "
         "одного класса, тест упадёт — а иначе модель начала бы отвечать на "
         "вопрос «есть ли фон в окне?», а не «есть ли атака?».")

    h2(doc, "3.6. Матрица ошибок полной системы")
    table(
        doc,
        ["", "Предсказана норма", "Предсказана атака"],
        [
            ["Реально норма (8)", "8 (TN)", "0 (FP)"],
            ["Реально атака (40)", "0 (FN)", "40 (TP)"],
        ],
        caption="Матрица ошибок полной системы на отложенной выборке",
        widths=[5.0, 5.2, 5.3],
    )
    page_break(doc)


# =============================================================================
# ЧАСТЬ 4. ЗАКЛЮЧЕНИЕ И ЛИТЕРАТУРА
# =============================================================================

def _conclusion(doc: Document) -> None:
    h1(doc, "4. Заключение")

    para(doc,
         "В ходе научно-исследовательской практики выполнено следующее.")
    bullet(doc,
           "Проанализированы особенности протокола IPv6, протокола Neighbor "
           "Discovery и связанных с ними классов атак; рассмотрены сигнатурные, "
           "статистические и ML-методы обнаружения и обоснована необходимость "
           "гибридного подхода.")
    bullet(doc,
           "Спроектирована и реализована трёхэтапная архитектура метода: "
           "офлайн-подготовка данных → три детектора (сигнатурный движок, "
           "Random Forest, Isolation Forest) → взвешенное слияние решений с "
           "трёхуровневым порогом и риск-скором.")
    bullet(doc,
           "Построен воспроизводимый офлайн-конвейер данных: собственный "
           "генератор трафика на Scapy без сокетов и интерфейсов, только "
           "документационные адреса, метки по построению, 240 окон, 62 "
           "признака, детерминированная воспроизводимость по seed = 42.")
    bullet(doc,
           "Устранены утечки признаков: общий фоновый набор для всех классов, "
           "исключение служебных столбцов; закреплено регрессионными тестами "
           "(0 константных и 0 идеальных одиночных предикторов из 62).")
    bullet(doc,
           "Обучены и сравнены модели: полная система достигает "
           "F1 = 1.0000 ± 0.0000 и FPR = 0.0000 (5-fold CV); изолированно "
           "показана ненадёжность Isolation Forest в одиночку (FPR = 1.0000) "
           "и роль сигнатурного движка как верификатора — экспериментально "
           "подтверждена гибридная схема.")
    bullet(doc,
           "Разработан локальный веб-интерфейс проверки произвольных PCAP, "
           "проведён статический анализ (ruff) и 50 тестов, веса моделей "
           "размещены в Git LFS.")
    para(doc,
         "Направления дальнейшей работы: интеграция и экспериментальная "
         "проверка адаптивного контура (EWMA-пороги, кандидаты сигнатур); "
         "внешняя валидация на реальных наборах IPv6-трафика; перенос порогов "
         "правил от жёсткой привязки к окну 5 с; расширение классов атак "
         "(туннели, цепочки расширенных заголовков).")

    page_break(doc)
    h1(doc, "Список использованных источников")
    refs = [
        "RFC 8200. Internet Protocol, Version 6 (IPv6) Specification "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc8200 "
        "(дата обращения: 10.09.2026).",
        "RFC 4861. Neighbor Discovery for IP version 6 (IPv6) "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc4861 "
        "(дата обращения: 10.09.2026).",
        "RFC 4862. IPv6 Stateless Address Autoconfiguration "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc4862 "
        "(дата обращения: 11.09.2026).",
        "RFC 4443. Internet Control Message Protocol (ICMPv6) for the Internet "
        "Protocol Version 6 (IPv6) Specification [Электронный ресурс]. – "
        "URL: https://www.rfc-editor.org/rfc/rfc4443 "
        "(дата обращения: 11.09.2026).",
        "RFC 7045. Transmission and Processing of IPv6 Extension Headers "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc7045 "
        "(дата обращения: 17.09.2026).",
        "RFC 8201. Path MTU Discovery for IP version 6 "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc8201 "
        "(дата обращения: 24.09.2026).",
        "RFC 8106. IPv6 Router Advertisement Options for DNS Configuration "
        "[Электронный ресурс]. – URL: https://www.rfc-editor.org/rfc/rfc8106 "
        "(дата обращения: 24.09.2026).",
        "Suricata User Guide [Электронный ресурс]. – "
        "URL: https://docs.suricata.io/ (дата обращения: 02.10.2026).",
        "Snort 3 User Manual [Электронный ресурс]. – "
        "URL: https://snort.org/downloads/snortplus/snort_manual.pdf "
        "(дата обращения: 02.10.2026).",
        "Microsoft Documentation. Configure IPv6 for advanced users "
        "[Электронный ресурс]. – URL: https://learn.microsoft.com/en-us/"
        "troubleshoot/windows-server/networking/configure-ipv6-in-windows "
        "(дата обращения: 16.10.2026).",
        "Microsoft Documentation. IPv6 Guide for Windows Sockets "
        "Applications [Электронный ресурс]. – URL: https://learn.microsoft.com/"
        "en-us/windows/win32/winsock/ipv6-guide-for-windows-sockets-"
        "applications-2 (дата обращения: 06.11.2026).",
        "Microsoft Documentation. IPv6 Support [Электронный ресурс]. – "
        "URL: https://learn.microsoft.com/en-us/windows/win32/winsock/"
        "ipv6-support-2 (дата обращения: 24.12.2026).",
    ]
    for i, ref in enumerate(refs, start=1):
        p = doc.add_paragraph()
        p.paragraph_format.line_spacing = 1.3
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.left_indent = Cm(1.25)
        p.paragraph_format.first_line_indent = Cm(-1.25)
        _set_run_font(p.add_run(f"{i}. {ref}"), size=14)


# =============================================================================

def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    path = build()
    print(f"[Doc] Отчёт записан: {path}")
    print(f"[Doc] Схем: {len(list(SCHEMES.glob('*.png')))}, "
          f"формул текстовых: {EQUATION_NO}, "
          f"слотов под скриншоты: {SHOT_NO}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
