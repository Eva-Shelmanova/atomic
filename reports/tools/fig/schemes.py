"""Схемы для отчётов (архитектура, конвейеры, модели). Запуск:

    uv run --with matplotlib python reports/tools/fig/schemes.py [имя ...]
"""
import sys

from style import (ARROW, CRIT, GOOD, INK, OUTCOME, ROLE, SEC, WARN, arrow, box, canvas, lane, pill, pill_w, poly,
                   save)

FIGS = {}


def fig(fn):
    FIGS[fn.__name__] = fn
    return fn


@fig
def s_pipeline():
    fig, ax = canvas(4.3)
    box(ax, 1.3, 3.6, 5.15, 0.5, "Память о событии: исходное состояние и первые 120 с после начала события",
        role="data", fs=8.6, bold=False)
    y0 = 2.45
    box(ax, 0.05, y0, 1.05, 0.8, "Окно\n120 с", "все параметры", role="data", fs=9)
    box(ax, 1.3, y0, 1.15, 0.8, "Проверка\nотклонения", "от исходного\nсостояния", role="new", fs=9)
    box(ax, 2.65, y0, 1.15, 0.8, "Генератор", "6 параметров →\n3 гипотезы", role="new", fs=9)
    box(ax, 4.0, y0, 1.15, 0.8, "Верификатор", "82 параметра →\nсвидетельства", role="new", fs=9)
    box(ax, 5.35, y0, 1.1, 0.8, "Проверка\nновизны", "расстояние\nдо обучения", role="new", fs=9)
    for x in (1.1, 2.45, 3.8, 5.15):
        arrow(ax, (x, y0 + 0.4), (x + 0.2, y0 + 0.4))
    for x in (1.875, 4.575, 5.9):
        arrow(ax, (x, 3.6), (x, y0 + 0.8))
    box(ax, 1.3, 1.25, 5.15, 0.55, "Правило выбора итога (всегда одинаково при одинаковых данных)", role="new", fs=9)
    for x, t in [(1.875, "отклонение\nесть?"), (4.575, "доли\nподтверждений"), (5.9, "событие\nновое?")]:
        arrow(ax, (x, y0), (x, 1.8))
        ax.text(x + 0.06, 2.12, t, fontsize=7.4, color=SEC, style="italic", va="center", linespacing=1.05)
    xs = [0.6, 1.95, 3.3, 4.65, 5.9]
    keys = ["no_anomaly", "novel", "unconfirmed", "ambiguous", "identified"]
    texts = ["отклонений\nне обнаружено", "не похожа ни на\nодин сценарий", "ни одна гипотеза\nне подтверждена",
             "лидер не опережает\nвторую на 0,1", "вероятна\nситуация X"]
    for x, k, t in zip(xs, keys, texts):
        c, lab = OUTCOME[k]
        pill(ax, x, 0.72, k.upper(), c, fs=7.2, tc=INK if k == "ambiguous" else "white", h=0.22)
        ax.text(x, 0.5, t, ha="center", va="top", fontsize=7.6, color=INK, linespacing=1.1)
        poly(ax, [(min(max(x, 1.45), 6.3), 1.25), (min(max(x, 1.45), 6.3), 1.0), (x, 1.0), (x, 0.84)]
             if x < 1.45 else [(x, 1.25), (x, 0.84)], lw=0.9)
    save(fig, "s_pipeline")


@fig
def s_evolution():
    fig, ax = canvas(3.05)
    stages = [
        ("1", "Информационный\nслой", "ответы по документам\nсо ссылками", "6-й семестр"),
        ("2", "Мягкая\nинтерпретация", "несколько вариантов\nс уверенностью", "эта работа"),
        ("3", "Похожие\nсобытия", "события прошлого\nбез советов", "эта работа (частично)"),
        ("4", "Подсказки\nпо процедурам", "подсказка шага\nинструкции", "перспектива"),
        ("5", "Сопровождение\nдействий", "помощь при\nвыполнении действий", "перспектива"),
    ]
    w, gap, x0, y = 1.17, 0.12, 0.07, 1.05
    for i, (n, t, b, who) in enumerate(stages):
        x = x0 + i * (w + gap)
        role = "old" if i == 0 else ("new" if i < 3 else "plain")
        box(ax, x, y, w, 1.35, f"{n}. {t}", b, role=role, fs=8.5, bfs=7.5, ls="-" if i < 3 else (0, (3, 2)))
        c = {"6-й семестр": "#8c8c8c", "эта работа": "#257de0", "эта работа (частично)": "#257de0"}.get(who, "#b5b5b5")
        ax.text(x + w / 2, y + 0.1, who, ha="center", va="bottom", fontsize=7.6, color=c, weight="bold")
        if i < 4:
            arrow(ax, (x + w, y + 0.68), (x + w + gap, y + 0.68), ms=7)
    ax.add_patch(__import__("matplotlib").patches.FancyBboxPatch((0.07, 0.12), 6.36, 0.68,
                 boxstyle="round,pad=0,rounding_size=0.06", fc="#fff3dc", ec="#d28e05", lw=1.0))
    ax.text(3.25, 0.66, "Правила, которые не нарушаются ни на одном этапе", ha="center", va="center", fontsize=8.8, weight="bold")
    ax.text(3.25, 0.44, "система ничем не управляет  ·  решение принимает человек  ·  ничего не выполняется автоматически",
            ha="center", va="center", fontsize=8.0, color="#333")
    ax.text(3.25, 0.24, "данные станции только читаются  ·  каждый вывод можно объяснить",
            ha="center", va="center", fontsize=8.0, color="#333")
    ax.text(0.07, 2.88, "Этапы развития системы поддержки оператора", fontsize=9, weight="bold", va="top")
    ax.add_patch(__import__("matplotlib").patches.Rectangle((2.3, 2.62), 0.18, 0.12, fc="#e6f0fc", ec="#257de0"))
    ax.text(2.53, 2.68, "эта работа", fontsize=7.8, va="center")
    ax.add_patch(__import__("matplotlib").patches.Rectangle((3.33, 2.62), 0.18, 0.12, fc="#f2f2f2", ec="#8c8c8c"))
    ax.text(3.56, 2.68, "реализовано ранее", fontsize=7.8, va="center")
    ax.add_patch(__import__("matplotlib").patches.Rectangle((4.83, 2.62), 0.18, 0.12, fc="white", ec="#8c8c8c", ls=(0, (3, 2))))
    ax.text(5.06, 2.68, "вне работы", fontsize=7.8, va="center")
    save(fig, "s_evolution")


def _gantt(name, rows, months, marks, now=None, h=2.9):
    import matplotlib.patches as mp
    fig, ax = canvas(h)
    left, right, top = 2.25, 6.42, h - 0.42
    mw = (right - left) / len(months)
    for i, m in enumerate(months):
        x = left + i * mw
        ax.add_patch(mp.Rectangle((x, 0.3), mw, top - 0.3, fc="#fafafa" if i % 2 else "white", ec="none", zorder=0))
        ax.text(x + mw / 2, top + 0.12, m, ha="center", va="center", fontsize=7.8, color=SEC)
    rh = (top - 0.4) / len(rows)
    for j, (lab, a, b, role, note) in enumerate(rows):
        y = top - (j + 1) * rh + 0.05
        ax.text(0.07, y + rh / 2 - 0.03, lab, ha="left", va="center", fontsize=8.4)
        fc, ec = ROLE[role]
        ax.add_patch(mp.FancyBboxPatch((left + a * mw, y + 0.06), (b - a) * mw, rh - 0.16,
                     boxstyle="round,pad=0,rounding_size=0.04", fc=fc, ec=ec, lw=1.0,
                     ls="-" if role != "plain" else (0, (3, 2)), zorder=2))
        if note:
            ax.text(left + a * mw + 0.06, y + rh / 2 - 0.03, note, ha="left", va="center", fontsize=7.2, color="#333", zorder=3)
    for t, x, lab in marks:
        X = left + x * mw
        ax.plot([X, X], [0.3, top], color=CRIT if t == "now" else "#d28e05", lw=1.0, ls="-" if t == "now" else (0, (2, 2)), zorder=4)
        ax.text(X, 0.18, lab, ha="center", va="center", fontsize=7.2, color=CRIT if t == "now" else "#9a6a00",
                weight="bold" if t == "now" else "normal")
    save(fig, name)


@fig
def s_roadmap():
    months = ["сен", "окт", "ноя", "дек", "янв", "фев", "мар", "апр", "май"]
    rows = [
        ("A. Модель данных и методы", 1.0, 2.0, "new", ""),
        ("B. Формирование и проверка гипотез", 1.0, 3.7, "new", ""),
        ("C. Встраивание в ассистент, эксперименты", 3.0, 3.7, "new", ""),
        ("D. Отчёт и защита практики", 3.68, 3.95, "ext", ""),
        ("E. Доводка и «заморозка» версии", 4.0, 5.85, "plain", ""),
        ("F. Преддипломная практика, ВКР", 6.0, 9.0, "plain", ""),
    ]
    marks = [("cp", 2.0, "31.10\nэтап A"), ("cp", 3.75, "22–28.12\nзащита практики"), ("cp", 5.85, "26.02\nзаморозка")]
    _gantt("s_roadmap", rows, months, marks, h=2.9)


@fig
def s_roadmap_full():
    months = ["сен", "окт", "ноя", "дек", "янв", "фев", "мар", "апр", "май", "июн"]
    rows = [
        ("A. Модель данных и методы", 1.0, 2.0, "new", ""),
        ("B. Формирование и проверка гипотез", 1.0, 3.7, "new", ""),
        ("C. Встраивание в ассистент, эксперименты", 3.0, 3.7, "new", ""),
        ("D. Отчёт и защита практики", 3.68, 3.95, "ext", ""),
        ("E. Доводка и «заморозка» версии", 4.0, 5.85, "new", ""),
        ("F. Преддипломная практика, ВКР", 6.0, 9.6, "ext", ""),
    ]
    marks = [("cp", 2.0, "31.10\nэтап A"), ("cp", 3.75, "дек.\nпрактика"), ("cp", 5.85, "26.02\nзаморозка"),
             ("cp", 9.5, "защита\nВКР")]
    _gantt("s_roadmap_full", rows, months, marks, h=2.9)


@fig
def s_split():
    import matplotlib.patches as mp
    fig, ax = canvas(2.45)
    cols = {"train": "#257de0", "val": "#f2a600", "test": "#00b894"}

    def run(x, y, parts, w=2.65):
        n = len(parts)
        for i, p in enumerate(parts):
            ax.add_patch(mp.Rectangle((x + i * w / n, y), w / n - 0.012, 0.2, fc=cols[p], ec="white", lw=0.4))

    ax.text(0.1, 2.3, "Неверно: разбиение по окнам", fontsize=9, weight="bold", va="top", color=CRIT)
    ax.text(3.5, 2.3, "Принято: разбиение по прогонам", fontsize=9, weight="bold", va="top", color="#008a17")
    import random
    random.seed(3)
    for k in range(4):
        y = 1.72 - k * 0.36
        ax.text(0.1, y + 0.1, f"прогон {k + 1}", fontsize=7.6, va="center", color=SEC)
        run(0.75, y, random.choices(["train", "val", "test"], weights=[6, 2, 2], k=16), w=2.45)
        ax.text(3.5, y + 0.1, f"прогон {k + 1}", fontsize=7.6, va="center", color=SEC)
        run(4.15, y, [["train", "train", "val", "test"][k]] * 16, w=2.25)
    ax.text(1.97, 0.22, "соседние окна одного прогона в обучении\nи в проверке — завышенная оценка",
            ha="center", fontsize=7.6, color=SEC, style="italic")
    ax.text(5.27, 0.22, "667 / 222 / 222 прогона (11 классов),\nстратификация по сценарию",
            ha="center", fontsize=7.6, color=SEC, style="italic")
    for i, (k, lab) in enumerate([("train", "обучение"), ("val", "настройка"), ("test", "тест")]):
        ax.add_patch(mp.Rectangle((1.6 + i * 1.25, 2.02), 0.14, 0.11, fc=cols[k]))
    for i, (k, lab) in enumerate([("train", "обучение"), ("val", "настройка"), ("test", "тест")]):
        pass
    for x in [(0.0)]:
        pass
    ax.cla(); ax.set_xlim(0, 6.5); ax.set_ylim(0, 2.45); ax.axis("off")
    ax.text(0.1, 2.36, "Неверно: разбиение по окнам", fontsize=9, weight="bold", va="top", color=CRIT)
    ax.text(3.55, 2.36, "Принято: разбиение по прогонам", fontsize=9, weight="bold", va="top", color="#008a17")
    random.seed(3)
    for k in range(4):
        y = 1.62 - k * 0.32
        ax.text(0.1, y + 0.1, f"прогон {k + 1}", fontsize=7.6, va="center", color=SEC)
        run(0.72, y, random.choices(["train", "val", "test"], weights=[6, 2, 2], k=16), w=2.45)
        ax.text(3.55, y + 0.1, f"прогон {k + 1}", fontsize=7.6, va="center", color=SEC)
        run(4.17, y, [["train", "train", "val", "test"][k]] * 16, w=2.25)
    ax.text(1.95, 0.42, "соседние окна одного прогона попадают и в обучение,\nи в проверку — оценка завышена",
            ha="center", va="top", fontsize=7.6, color=SEC, style="italic")
    ax.text(5.3, 0.42, "667 / 222 / 222 прогона; в каждой части\nвсе виды аварий в той же пропорции",
            ha="center", va="top", fontsize=7.6, color=SEC, style="italic")
    for i, (k, lab) in enumerate([("train", "обучение"), ("val", "настройка"), ("test", "тест")]):
        ax.add_patch(mp.Rectangle((1.75 + i * 1.15, 1.97), 0.15, 0.11, fc=cols[k]))
        ax.text(1.95 + i * 1.15, 2.025, lab, fontsize=7.8, va="center")
    save(fig, "s_split")


@fig
def s_semantic():
    import matplotlib.patches as mp
    fig, ax = canvas(4.1)
    N = {
        "Канал": (0.65, 3.55, "data"), "Окно": (0.65, 2.45, "data"), "Прогон": (0.65, 1.35, "data"),
        "Сценарий": (2.3, 1.35, "new"), "Гипотеза": (2.3, 2.45, "new"), "Свидетельство": (2.3, 3.55, "new"),
        "Историческое\nсобытие": (4.0, 3.55, "data"), "Документ": (4.0, 0.45, "data"), "Фрагмент": (4.0, 1.35, "data"),
        "Утверждение": (4.0, 2.45, "verify"), "Правило": (5.75, 3.55, "verify"), "Пакет правил": (5.75, 2.45, "verify"),
        "Решение\nполитики": (5.75, 1.35, "verify"),
    }
    w, h = 1.18, 0.5
    for k, (x, y, r) in N.items():
        box(ax, x - w / 2, y - h / 2, w, h, k, role=r, fs=8.4)

    def e(a, b, lab, rad=0.0, off=(0, 0.02), side=None):
        (x1, y1, _), (x2, y2, _) = N[a], N[b]
        dx, dy = x2 - x1, y2 - y1
        sx = (w / 2) if abs(dx) > 0.01 else 0
        sy = (h / 2) if abs(dy) > 0.01 else 0
        p1 = (x1 + (sx if dx > 0 else -sx) * (abs(dx) > abs(dy) or dy == 0), y1 + (sy if dy > 0 else -sy) * (abs(dy) >= abs(dx) or dx == 0))
        p2 = (x2 - (sx if dx > 0 else -sx) * (abs(dx) > abs(dy) or dy == 0), y2 - (sy if dy > 0 else -sy) * (abs(dy) >= abs(dx) or dx == 0))
        arrow(ax, p1, p2, label=lab, rad=rad, fs=7.2, loff=off, ms=7, lw=0.9)

    e("Окно", "Канал", "наблюдает", off=(0.28, -0.05))
    e("Окно", "Прогон", "часть", off=(0.18, -0.05))
    e("Гипотеза", "Окно", "о чём", off=(0, 0.0))
    e("Гипотеза", "Сценарий", "предлагает", off=(0.32, -0.05))
    e("Свидетельство", "Гипотеза", "за / против", off=(0.33, -0.05))
    e("Свидетельство", "Канал", "ссылается", off=(0, 0.0))
    e("Историческое\nсобытие", "Свидетельство", "ссылается", off=(0, 0.0))
    e("Фрагмент", "Документ", "часть", off=(0.18, -0.05))
    e("Утверждение", "Свидетельство", "опирается", off=(0.3, -0.12))
    e("Утверждение", "Фрагмент", "ссылается", off=(0.3, -0.05))
    e("Правило", "Пакет правил", "часть", off=(0.18, -0.05))
    e("Утверждение", "Пакет правил", "проверено", off=(0, 0.0))
    e("Решение\nполитики", "Пакет правил", "применяет", off=(0.3, -0.05))
    e("Решение\nполитики", "Утверждение", "решает", off=(0, -0.2))
    ax.text(0.07, 4.02, "Узлы хранят происхождение (источник, версия, время); недопустимая связь — ошибка",
            fontsize=7.8, color=SEC, style="italic", va="top")
    save(fig, "s_semantic")


@fig
def s_contracts():
    fig, ax = canvas(2.45)
    items = [
        ("ObservationWindow", "все каналы", "data"),
        ("RestrictedWindow", "6 каналов, без меток", "new"),
        ("HypothesisSet", "top-3, Σ ≤ 1", "new"),
        ("HypothesisVerdict", "за / против, статус", "new"),
        ("DiagnosticReport", "исход, аналоги", "new"),
        ("VerificationBundle", "Claim, решение", "verify"),
    ]
    w, gap = 0.97, 0.115
    for i, (t, b, r) in enumerate(items):
        x = 0.05 + i * (w + gap)
        box(ax, x, 1.4, w, 0.6, t, b, role=r, fs=7.6, bfs=7.0)
        if i < len(items) - 1:
            arrow(ax, (x + w, 1.7), (x + w + gap, 1.7), ms=7)
    labels = ["барьер", "генератор", "верификатор", "правило\nвыбора", "верификатор\nответа"]
    for i, l in enumerate(labels):
        x = 0.05 + (i + 1) * (w + gap) - gap / 2
        ax.text(x, 1.3, l, ha="center", va="top", fontsize=7.2, color=SEC, style="italic", linespacing=1.05)
    box(ax, 0.05, 0.25, 2.0, 0.55, "EpisodeContext", "память о событии: только прошлые точки", role="data", fs=7.8, bfs=6.9)
    box(ax, 2.25, 0.25, 2.0, 0.55, "ChannelEvidence", "ссылка <окно>#<канал>, вес, направление", role="new", fs=7.8, bfs=6.9)
    box(ax, 4.45, 0.25, 2.0, 0.55, "EventAnalogue", "«в аналогичных случаях наблюдалось…»", role="data", fs=7.8, bfs=6.9)
    ax.text(0.05, 2.38, "Каждый контракт проверяет инварианты при создании и сериализуется в JSON для трасс",
            fontsize=7.8, color=SEC, style="italic", va="top")
    save(fig, "s_contracts")


@fig
def s_decision():
    import matplotlib.patches as mp
    fig, ax = canvas(4.0)

    def diamond(x, y, t, w=1.55, h=0.62):
        ax.add_patch(mp.Polygon([(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)], closed=True,
                                fc=ROLE["new"][0], ec=ROLE["new"][1], lw=1.1, zorder=2))
        ax.text(x, y, t, ha="center", va="center", fontsize=7.8, zorder=3, linespacing=1.05)

    xs = 1.15
    qs = [(3.55, "есть\nотклонение?"), (2.75, "событие\nновое?"), (1.95, "подтверждена\nхотя бы одна?"),
          (1.15, "лидер опережает\nвторую ≥ 0,1?")]
    for y, t in qs:
        diamond(xs, y, t)
    for (y1, _), (y2, _) in zip(qs, qs[1:]):
        arrow(ax, (xs, y1 - 0.31), (xs, y2 + 0.31), label="да" if y1 in (3.55,) else ("нет" if y1 == 2.75 else "да"),
              loff=(0.15, -0.08), fs=7.4, lha="left", label_bg=False)
    outs = [(3.55, "no_anomaly", "нет"), (2.75, "novel", "да"), (1.95, "unconfirmed", "нет"), (1.15, "ambiguous", "нет")]
    for y, k, lab in outs:
        c, t = OUTCOME[k]
        arrow(ax, (xs + 0.775, y), (3.0, y), label=lab, fs=7.4, loff=(0, 0.02), label_bg=False)
        pill(ax, 3.75, y, k.upper(), c, fs=7.4, tc=INK if k == "ambiguous" else "white", h=0.24)
        ax.text(4.55, y, t.split("— ")[1], fontsize=8, va="center")
    arrow(ax, (xs, 1.15 - 0.31), (xs, 0.42), label="да", loff=(0.15, 0.05), fs=7.4, lha="left", label_bg=False)
    c, t = OUTCOME["identified"]
    pill(ax, xs, 0.3, "IDENTIFIED", c, fs=7.4, h=0.24)
    ax.text(xs + 0.65, 0.3, "вероятна ситуация X — диагноз выпускается без оговорки", fontsize=8, va="center")
    ax.text(0.05, 3.98, "Правило применяется к каждому окну; пороги и допуск — в конфигурации", fontsize=7.8,
            color=SEC, style="italic", va="top")
    save(fig, "s_decision")


@fig
def s_modes():
    fig, ax = canvas(1.75)
    modes = [("off", "проверки нет", "базовое поведение\nассистента", "plain"),
             ("shadow", "решение вычисляется\nи пишется в трассу", "текст ответа\nне меняется", "verify"),
             ("enforce", "решение применяется", "BLOCK → заглушка;\nREQUIRE_HUMAN → пометка;\nв память — только выпущенное",
              "verify")]
    for i, (m, a, b, r) in enumerate(modes):
        x = 0.05 + i * 2.15
        box(ax, x, 0.08, 2.0, 1.35, m, a + "\n\n" + b, role=r, fs=10, bfs=7.8)
    ax.text(2.15 + 1.05, 1.7, "по умолчанию для чата", ha="center", fontsize=7.6, color=SEC, style="italic", va="top")
    ax.text(4.3 + 1.05, 1.7, "всегда для диагностики", ha="center", fontsize=7.6, color=SEC, style="italic", va="top")
    save(fig, "s_modes")


@fig
def s_sequence():
    fig, ax = canvas(4.6)
    actors = ["Оператор", "API\n/diagnose", "AtomicWorkflow", "Диагностический\nконвейер", "AnalystAgent", "Верификатор\nответа",
              "Langfuse"]
    xs = [0.42 + i * 0.94 for i in range(len(actors))]
    for x, a in zip(xs, actors):
        box(ax, x - 0.43, 4.05, 0.86, 0.45, a, role="ext" if a in ("Оператор", "Langfuse") else
            ("verify" if "Вериф" in a else ("new" if "конвейер" in a or "Analyst" in a else "old")), fs=7.4)
        ax.plot([x, x], [0.1, 4.05], color="#b5b5b5", lw=0.8, ls=(0, (3, 2)), zorder=0)
    msgs = [
        (0, 1, "run_id, t"), (1, 2, "diagnose(источник, t)"), (2, 3, "окно ≤ t, память"),
        (3, 2, "DiagnosticReport", True), (2, 4, "explain_diagnosis"), (4, 2, "текст + утверждения", True),
        (2, 5, "verify(ответ)"), (5, 2, "PolicyDecision", True), (2, 6, "трасса atomic.diagnose"),
        (2, 1, "ответ, исход, решение", True), (1, 0, "JSON", True),
    ]
    y = 3.78
    for m in msgs:
        a, b, t = m[:3]
        ret = len(m) > 3
        arrow(ax, (xs[a], y), (xs[b], y), label=t, ls=(0, (3, 2)) if ret else "-", lw=0.9, fs=7.0, loff=(0, 0.02),
              ms=7)
        y -= 0.33
    save(fig, "s_sequence")


@fig
def s_tests():
    fig, ax = canvas(2.75)
    lv = [("Регрессия базового ассистента", "маршрутизация, код, поиск по базе знаний", "с Ollama", "old"),
          ("Модульные", "загрузчик, генератор, сигнатуры, верификатор, новизна, правила, политика", "быстрый", "new"),
          ("Контрактные", "информационный барьер; ответ без данных проверки не выпускается", "быстрый", "verify"),
          ("Сквозные", "окно → гипотезы → проверка → ответ → решение; HTTP API", "быстрый", "new"),
          ("Качество текста", "LLM-as-a-Judge — вспомогательная оценка", "полный", "plain")]
    for i, (t, b, mode, r) in enumerate(lv):
        y = 2.2 - i * 0.5
        box(ax, 0.05, y, 1.9, 0.42, t, role=r, fs=8.4)
        ax.text(2.1, y + 0.21, b, fontsize=8, va="center")
        ax.text(6.45, y + 0.21, mode, fontsize=7.8, va="center", ha="right", color=SEC, style="italic")
    save(fig, "s_tests")


@fig
def s_trace():
    fig, ax = canvas(2.75)
    box(ax, 0.05, 2.15, 2.55, 0.5, "trace: atomic.diagnose", role="ext", fs=8.6)
    spans = ["span: генератор (top-3)", "span: верификатор гипотез", "span: новизна", "span: справка / аналоги",
             "span: верификатор ответа"]
    for i, s_ in enumerate(spans):
        y = 1.7 - i * 0.38
        box(ax, 0.45, y, 2.15, 0.3, s_, role="plain", fs=7.6, bold=False)
        poly(ax, [(0.25, 2.15), (0.25, y + 0.15), (0.45, y + 0.15)], lw=0.8, ms=6)
    box(ax, 3.0, 0.15, 3.45, 2.5, "metadata", "VerificationBundle: утверждения,\nссылки, результаты правил,\nрешение, версия пакета правил\n\n"
        "исход, гипотезы, доли подтверждений\n\nпаспорт версий: генератор,\nверификатор, новизна, данные\n\nзадержки этапов",
        role="verify", fs=8.8, bfs=8.0, align="left")
    arrow(ax, (2.6, 2.4), (3.0, 2.4))
    save(fig, "s_trace")


@fig
def s_onset_fsm():
    fig, ax = canvas(2.65)
    box(ax, 0.15, 0.75, 2.0, 1.05, "Нет события", "станция стационарна;\nисходное состояние\nобновляется", role="plain", fs=9.5, bfs=7.8)
    box(ax, 4.3, 0.75, 2.05, 1.05, "Событие", "начало = последняя\nстационарная точка;\nпамять о событии копится", role="new", fs=9.5, bfs=7.8)
    arrow(ax, (2.15, 1.55), (4.3, 1.55), label="канал изменился > 1 % за 60 с", loff=(0, 0.05), fs=7.6)
    arrow(ax, (4.3, 1.0), (2.15, 1.0), label="стационар 120 с и возврат\nк исходному состоянию", loff=(0, -0.42), fs=7.6)
    arrow(ax, (5.0, 1.8), (5.65, 1.8), rad=-1.6, lw=0.9, ms=7)
    ax.text(5.33, 2.42, "новое стационарное состояние ≠ исходного:\nсобытие продолжается (защёлка)", ha="center",
            fontsize=7.4, color=SEC, style="italic", va="center")
    ax.text(3.22, 0.22, "без защёлки событие «закрывалось» на послеаварийном плато в 25,6 % окон val, с защёлкой — в 1,1 %",
            ha="center", fontsize=7.6, color=INK)
    save(fig, "s_onset_fsm")


@fig
def s_scope():
    """Где находится работа: физика — в симуляторе (вне работы), работа — анализ записей сигналов."""
    fig, ax = canvas(3.35)
    ys, h = 1.25, 1.35
    box(ax, 0.05, ys, 1.45, h, "Симулятор PCTRAN", "готовая программа\nдругих авторов:\nмоделирует реактор,\nконтуры и защиты",
        role="plain", fs=8.8, bfs=7.6, ls=(0, (3, 2)))
    box(ax, 1.72, ys, 1.45, h, "Набор записей\nNPPAD", "1217 записей аварий,\n96 измеряемых\nпараметров,\nшаг 10 с",
        role="data", fs=8.8, bfs=7.6)
    box(ax, 3.39, ys, 1.6, h, "Программа анализа\nданных", "обучение на примерах,\nгипотезы, их проверка,\nпроверенный ответ",
        role="new", fs=8.8, bfs=7.6, lw=1.8)
    box(ax, 5.21, ys, 1.24, h, "Оператор", "получает подсказку\nсо ссылками;\nрешение принимает\nсам", role="ext", fs=8.8, bfs=7.6)
    for x in (1.5, 3.17, 4.99):
        arrow(ax, (x, ys + h / 2), (x + 0.22, ys + h / 2))
    # подписи зон
    ax.text(0.775, 3.2, "физика процессов", ha="center", va="top", fontsize=8.2, weight="bold", color=SEC)
    ax.text(0.775, 2.98, "вне работы", ha="center", va="top", fontsize=7.8, color=SEC, style="italic")
    ax.text(2.445, 3.2, "исходные данные", ha="center", va="top", fontsize=8.2, weight="bold", color=ROLE["data"][1])
    ax.text(2.445, 2.98, "открытые, готовые", ha="center", va="top", fontsize=7.8, color=SEC, style="italic")
    ax.text(4.19, 3.2, "ПРЕДМЕТ РАБОТЫ", ha="center", va="top", fontsize=8.6, weight="bold", color=ROLE["new"][1])
    ax.text(4.19, 2.98, "обработка данных", ha="center", va="top", fontsize=7.8, color=SEC, style="italic")
    ax.text(5.83, 3.2, "человек", ha="center", va="top", fontsize=8.2, weight="bold", color=ROLE["ext"][1])
    ax.text(5.83, 2.98, "принимает решения", ha="center", va="top", fontsize=7.8, color=SEC, style="italic")
    ax.text(0.05, 0.95, "Не изучается в работе:", fontsize=8.2, weight="bold", va="top")
    ax.text(0.05, 0.72, "почему параметры меняются именно так\n(теплогидравлика, нейтронная физика),\n"
            "устройство датчиков и систем защиты,\nдействия оператора по инструкциям", fontsize=7.8, va="top", color="#333",
            linespacing=1.2)
    ax.text(3.39, 0.95, "Изучается в работе:", fontsize=8.2, weight="bold", va="top", color=ROLE["new"][1])
    ax.text(3.39, 0.72, "как по записям параметров узнать знакомую\nаварию, проверить вывод и честно сказать\n«не знаю», если ситуация незнакома",
            fontsize=7.8, va="top", color="#333", linespacing=1.2)
    save(fig, "s_scope")


@fig
def s_learning():
    """Обучение на примерах: обучающие записи → модель → ответ на новую запись; проверка на отложенных."""
    import matplotlib.patches as mp
    fig, ax = canvas(3.4)

    def rec(x, y, label, color):
        ax.add_patch(mp.FancyBboxPatch((x, y), 1.0, 0.3, boxstyle="round,pad=0,rounding_size=0.04",
                                       fc="white", ec="#9c9c9c", lw=0.8, zorder=3))
        xs = [x + 0.05 + i * 0.045 for i in range(12)]
        import math
        ys = [y + 0.15 + 0.08 * math.sin(i * 0.9 + len(label)) * (1 if i < 6 else 0.4) - (0.06 if i > 5 else 0) for i in range(12)]
        ax.plot(xs, ys, color=color, lw=1.0, zorder=4)
        ax.text(x + 1.08, y + 0.15, label, fontsize=7.6, va="center", zorder=4)

    ax.text(0.05, 3.33, "1. Обучение", fontsize=9, weight="bold", va="top")
    box(ax, 0.05, 1.82, 2.35, 1.3, None, role="data")
    ax.text(0.15, 3.03, "Записи с известным ответом", fontsize=8, weight="bold", va="top")
    rec(0.15, 2.4, "→ течь", "#257de0")
    rec(0.15, 2.0, "→ разрыв трубки ПГ", "#f47230")
    ax.text(2.3, 2.72, "…", fontsize=9, ha="right", va="center")
    arrow(ax, (2.4, 2.47), (2.75, 2.47))
    box(ax, 2.75, 1.82, 1.55, 1.3, "Обучение", "программа подбирает\nправила, по которым\nаварии отличаются\nдруг от друга", role="new",
        fs=8.6, bfs=7.4)
    arrow(ax, (4.3, 2.47), (4.65, 2.47))
    box(ax, 4.65, 1.82, 1.8, 1.3, "Модель", "найденные правила\n(сотни простых\n«если … то …»)", role="new", fs=9,
        bfs=7.4, lw=1.6)
    ax.text(0.05, 1.55, "2. Применение и проверка", fontsize=9, weight="bold", va="top")
    box(ax, 0.05, 0.1, 2.35, 1.2, None, role="plain")
    ax.text(0.15, 1.2, "Запись, которой модель не видела", fontsize=8, weight="bold", va="top")
    rec(0.15, 0.45, "→ ?", "#257de0")
    arrow(ax, (2.4, 0.75), (4.65, 0.75), label="подаётся на вход модели", fs=7.4)
    box(ax, 4.65, 0.1, 1.8, 1.2, "Ответ модели", "«похоже на течь,\nуверенность 65 %»", role="ext", fs=8.6, bfs=7.6)
    arrow(ax, (5.55, 1.82), (5.55, 1.3))
    ax.text(3.52, 0.62, "для отложенных записей ответ\nизвестен: сравнив его с ответом\nмодели, получаем долю верных", ha="center",
            va="top", fontsize=7.4, color=SEC, style="italic", linespacing=1.15)
    save(fig, "s_learning")


@fig
def s_check():
    """Как проверяется гипотеза: типичный диапазон признака для аварии и текущее значение."""
    import matplotlib.patches as mp
    fig, ax = canvas(3.25)
    box(ax, 0.05, 1.2, 1.35, 1.1, "Гипотеза", "«течь в горячей\nнитке»", role="new", fs=9, bfs=8)
    arrow(ax, (1.4, 1.75), (1.65, 1.75))
    ax.text(1.7, 3.18, "Для каждого признака: типичный диапазон при этой аварии (по обучающим записям)\n"
            "и значение в текущем окне", fontsize=7.8, va="top", color=SEC, style="italic", linespacing=1.15)
    rows = [("давление 1-го контура, конец окна", 0.30, 0.62, 0.45, True),
            ("средняя температура, наклон", 0.20, 0.55, 0.38, True),
            ("уровень в компенсаторе давления", 0.42, 0.78, 0.60, True),
            ("давление в оболочке, среднее", 0.15, 0.40, 0.70, False)]
    x0, x1 = 3.55, 5.15
    for i, (name, lo, hi, v, ok) in enumerate(rows):
        y = 2.45 - i * 0.48
        ax.text(1.7, y, name, fontsize=7.8, va="center")
        ax.plot([x0, x1], [y, y], color="#d0d0d0", lw=1.0, zorder=1)
        ax.add_patch(mp.Rectangle((x0 + lo * (x1 - x0), y - 0.09), (hi - lo) * (x1 - x0), 0.18, fc="#cfe2f8",
                                  ec="#257de0", lw=0.7, zorder=2))
        ax.plot([x0 + v * (x1 - x0)], [y], "o", ms=5.5, color=INK, zorder=3)
        ax.text(5.3, y, "за" if ok else "против", fontsize=8, va="center", weight="bold", color=GOOD if ok else CRIT)
    ax.add_patch(mp.Rectangle((x0, 0.38), 0.22, 0.13, fc="#cfe2f8", ec="#257de0", lw=0.7))
    ax.text(x0 + 0.28, 0.445, "типичный диапазон", fontsize=7.4, va="center")
    ax.plot([x0 + 1.5], [0.445], "o", ms=5, color=INK)
    ax.text(x0 + 1.6, 0.445, "текущее значение", fontsize=7.4, va="center")
    box(ax, 0.05, 0.1, 3.2, 0.75, "Итог: 3 «за», 1 «против»", "доля подтверждений 0,75 ≥ порога → гипотеза подтверждена",
        role="verify", fs=8.6, bfs=7.6)
    save(fig, "s_check")


@fig
def s_overview():
    """Система в одной картинке: окно → варианты → проверка → решение → ответ → оператор."""
    fig, ax = canvas(2.3)
    steps = [
        ("Окно данных", "последние 2 мин\nвсех параметров", "data"),
        ("1. Варианты", "«на что похоже?»\n3 варианта\nс уверенностью", "new"),
        ("2. Проверка", "каждый вариант\nсверяется со\nвсеми параметрами", "new"),
        ("3. Решение", "диагноз, «не\nподтверждено» или\n«ситуация новая»", "new"),
        ("4. Ответ", "со ссылками на\nданные; проверен\nправилами", "verify"),
        ("Оператор", "сам принимает\nрешение", "ext"),
    ]
    w, gap, y = 0.93, 0.13, 0.55
    for i, (t, b, r) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        box(ax, x, y, w, 1.3, t, b, role=r, fs=8.6, bfs=7.4)
        if i < len(steps) - 1:
            arrow(ax, (x + w, y + 0.65), (x + w + gap, y + 0.65), ms=7)
    ax.text(0.05, 2.25, "Каждые 10 с система берёт свежее окно данных и проходит четыре шага", fontsize=8, color=SEC,
            style="italic", va="top")
    ax.text(3.25, 0.38, "система только читает данные: она ничем не управляет и не советует, что делать", ha="center",
            va="top", fontsize=7.8, color=SEC, style="italic")
    save(fig, "s_overview")


@fig
def s_barrier():
    fig, ax = canvas(3.55)
    box(ax, 0.07, 1.2, 1.5, 1.3, "Полное окно", "96 параметров\n+ ответ (название\nаварии), тяжесть,\nвремя, номер записи",
        role="data", fs=9, bfs=7.6)
    levels = [
        ("1. Урезанная копия окна", "ответ, время и номер записи\nв неё просто не копируются"),
        ("2. Только 6 разрешённых параметров", "параметры-подсказки,\nвыдающие ответ, запрещены"),
        ("3. Ответы хранятся отдельно", "номера записей зашифрованы;\nтест запрещает генератору\nобращаться к хранилищу ответов"),
    ]
    for i, (t, b) in enumerate(levels):
        y = 2.42 - i * 0.82
        box(ax, 1.85, y, 2.5, 0.72, t, b, role="new", fs=8.4, bfs=7.4, align="left")
    arrow(ax, (1.57, 1.85), (1.85, 1.85))
    box(ax, 4.65, 1.3, 1.8, 1.1, "Генератор гипотез", "видит только: мощность,\nср. температуру, давления\nв ПГ, 1-м контуре,\nоболочке, уровень в КД",
        role="new", fs=8.8, bfs=7.2)
    arrow(ax, (4.35, 1.85), (4.65, 1.85))
    box(ax, 4.65, 0.12, 1.8, 0.72, "Автоматические тесты", "проверяют все три\nуровня при каждой сборке", role="verify",
        fs=8.4, bfs=7.3)
    arrow(ax, (5.55, 0.84), (5.55, 1.3), ls=(0, (3, 2)))
    ax.text(3.25, 3.42, "Информационный барьер: генератор не может «подсмотреть» ответ", ha="center", va="top", fontsize=9,
            weight="bold")
    box(ax, 0.07, 0.12, 1.5, 0.72, "Хранилище ответов", "доступно только\nобучению и оценке", role="hidden", fs=8.4, bfs=7.4)
    arrow(ax, (0.82, 1.2), (0.82, 0.84), color=CRIT)
    save(fig, "s_barrier")


@fig
def s_dataprep():
    fig, ax = canvas(2.8)
    steps = [
        ("Чтение\nфайлов", "1217 записей,\n18 видов\nситуаций", "data"),
        ("Описание\nпараметров", "96 параметров:\nединицы,\nсистемы", "new"),
        ("Проверка\nвремени", "шаг 10 с,\nпропуски", "new"),
        ("Скрытие\nответов", "номера записей\nшифруются,\nответы отдельно", "new"),
        ("Деление\nзаписей", "60 % обучение,\n20 % настройка,\n20 % тест", "new"),
        ("Единый\nмасштаб", "по обучающим\nзаписям", "new"),
    ]
    w, gap, y = 0.97, 0.115, 1.2
    for i, (t, b, r) in enumerate(steps):
        x = 0.05 + i * (w + gap)
        box(ax, x, y, w, 1.2, t, b, role=r, fs=8.4, bfs=7.2)
        if i < len(steps) - 1:
            arrow(ax, (x + w, y + 0.6), (x + w + gap, y + 0.6), ms=7)
    box(ax, 4.0, 0.1, 2.45, 0.72, "Подготовленные данные", "значения и время + паспорт: версия\nисточника, контрольная сумма",
        role="data", fs=8.4, bfs=7.2)
    box(ax, 1.25, 0.1, 2.45, 0.72, "Ответы", "название аварии и тяжесть — только\nдля обучения и оценки", role="hidden",
        fs=8.4, bfs=7.2)
    poly(ax, [(5.96, 1.2), (5.96, 0.82)], lw=0.9)
    poly(ax, [(3.79, 1.2), (3.79, 1.0), (2.47, 1.0), (2.47, 0.82)], lw=0.9, color=CRIT)
    ax.text(6.45, 2.75, "запускается одной командой, ≈ 15 с", ha="right", va="top", fontsize=8, color=SEC, style="italic")
    save(fig, "s_dataprep")


@fig
def s_generator():
    import matplotlib.patches as mp
    fig, ax = canvas(2.85)
    chans = ["мощность", "ср. температура", "давление в ПГ A", "давление 1-го к.", "давление в обол.", "уровень в КД"]
    for i, c in enumerate(chans):
        y = 2.1 - i * 0.36
        box(ax, 0.05, y, 1.08, 0.28, c, role="data", fs=7.4, bold=False)
        arrow(ax, (1.13, y + 0.14), (1.3, y + 0.14), ms=6, lw=0.8)
    box(ax, 1.3, 0.3, 1.25, 2.08, "42 признака", "для каждого\nпараметра 7 чисел:\nв начале, в конце,\nсреднее, разброс,\nминимум, максимум,\nнаклон",
        role="new", fs=8.6, bfs=7.3)
    arrow(ax, (2.55, 1.34), (2.75, 1.34))
    box(ax, 2.75, 0.75, 1.3, 1.18, "Классификатор", "градиентный\nбустинг:\n300 деревьев\nрешений", role="new", fs=8.6, bfs=7.3)
    arrow(ax, (4.05, 1.34), (4.25, 1.34))
    box(ax, 4.25, 0.75, 1.0, 1.18, "Калибровка\nуверенности", "T = 1,67", role="new", fs=8.4, bfs=7.6)
    arrow(ax, (5.25, 1.34), (5.42, 1.34))
    probs = [("течь (гор.)", 0.65), ("течь (хол.)", 0.34), ("разрыв ПГ", 0.01)]
    for i, (n, p) in enumerate(probs):
        y = 1.72 - i * 0.33
        ax.text(5.45, y + 0.13, n, fontsize=7.2, va="center")
        ax.add_patch(mp.Rectangle((5.45, y - 0.1), 0.6 * p / 0.65, 0.12, fc="#257de0", ec="none"))
        ax.text(5.5 + 0.6 * p / 0.65, y - 0.04, f"{p:.2f}".replace(".", ","), fontsize=7.2, va="center", color=SEC)
    ax.text(5.45, 0.66, "3 варианта\nс уверенностью", fontsize=7.2, color=SEC, style="italic", va="top")
    ax.text(0.05, 2.8, "Вход: 12 точек (2 минуты) по 6 разрешённым параметрам", fontsize=7.8, color=SEC, style="italic", va="top")
    save(fig, "s_generator")


@fig
def s_answer_verifier():
    fig, ax = canvas(3.4)
    box(ax, 0.05, 1.6, 1.35, 1.3, "Ответ\nассистента", "текст и список\nутверждений", role="old", fs=8.8, bfs=7.4)
    box(ax, 1.62, 1.6, 1.35, 1.3, "Утверждение", "что именно\nсказано\n(Claim)", role="verify", fs=8.8, bfs=7.4)
    box(ax, 3.19, 1.6, 1.4, 1.3, "Ссылка на\nисточник", "на какой параметр\nили документ\nопирается\n(EvidenceRef)", role="verify",
        fs=8.8, bfs=7.2)
    box(ax, 4.81, 1.6, 1.64, 1.3, "Набор правил", "есть ли ссылка?\nсуществует ли\nисточник? нет ли\nуказаний к действию?",
        role="verify", fs=8.8, bfs=7.2)
    for x in (1.4, 2.97, 4.59):
        arrow(ax, (x, 2.25), (x + 0.22, 2.25))
    box(ax, 2.6, 0.12, 2.5, 1.05, "Решение", "уверенность = самое слабое\nзвено цепочки «утверждение →\nисточник»", role="verify", fs=8.8,
        bfs=7.3)
    poly(ax, [(5.63, 1.6), (5.63, 0.64), (5.1, 0.64)])
    arrow(ax, (3.89, 1.6), (3.89, 1.17), ls=(0, (3, 2)))
    outs = [("ВЫПУСТИТЬ", GOOD, "white"), ("ПЕРЕДАТЬ ЧЕЛОВЕКУ", WARN, INK), ("ЗАБЛОКИРОВАТЬ", CRIT, "white")]
    for i, (t, c, tc) in enumerate(outs):
        y = 1.0 - i * 0.38
        pw = pill_w(t, 7.2)
        if i == 0:
            poly(ax, [(2.6, 0.64), (2.2, 0.64), (2.2, y), (2.02, y)], lw=0.8)
        else:
            poly(ax, [(2.2, 0.64), (2.2, y), (2.02, y)], lw=0.8)
        pill(ax, 2.0 - pw / 2, y, t, c, fs=7.2, tc=tc, h=0.22)
    ax.text(0.05, 3.35, "Решение о выпуске принимают правила; языковая модель может только сформулировать текст",
            fontsize=7.8, color=SEC, style="italic", va="top")
    save(fig, "s_answer_verifier")


@fig
def s_architecture():
    fig, ax = canvas(5.25)
    lane(ax, 0.05, 2.78, 6.4, 2.42, "Диагностический контур (новый, разработан в работе)", role="new")
    box(ax, 0.2, 3.85, 1.2, 0.8, "Данные", "записи NPPAD,\nтолько чтение", role="data")
    box(ax, 1.62, 3.85, 1.2, 0.8, "Барьер", "6 параметров,\nбез ответов", role="new")
    box(ax, 3.04, 3.85, 1.42, 0.8, "Генератор\nгипотез", "3 варианта\nс уверенностью", role="new", fs=9)
    box(ax, 4.68, 3.85, 1.62, 0.8, "Верификатор\nгипотез", "все 82 параметра,\nпамять о начале события", role="new", fs=9)
    box(ax, 4.68, 2.92, 1.62, 0.66, "Новизна и правило\nвыбора исхода", role="new", fs=9)
    box(ax, 3.04, 2.92, 1.42, 0.66, "Похожие события", "мировая база ETHZ", role="data", bfs=7.6)
    box(ax, 0.2, 2.92, 1.2, 0.66, "Ответы", "генератору\nнедоступны", role="hidden", bfs=7.6)
    box(ax, 1.62, 2.92, 1.2, 0.66, "Оценка качества", "единственная\nвидит ответы", role="hidden", fs=8.6, bfs=7.6)
    arrow(ax, (1.4, 4.25), (1.62, 4.25))
    arrow(ax, (2.82, 4.25), (3.04, 4.25))
    arrow(ax, (4.46, 4.25), (4.68, 4.25))
    poly(ax, [(0.8, 4.65), (0.8, 4.8), (5.49, 4.8), (5.49, 4.65)], ls=(0, (3, 2)), label="все параметры, кроме подсказок",
         loff=(-0.9, 0.06))
    arrow(ax, (5.49, 3.85), (5.49, 3.58))
    arrow(ax, (4.46, 3.25), (4.68, 3.25))
    arrow(ax, (1.4, 3.25), (1.62, 3.25), color=CRIT)
    lane(ax, 0.05, 0.05, 6.4, 2.55, "Ассистент 6-го семестра (сохранён) и верификатор ответа", role="old")
    box(ax, 0.2, 1.2, 1.0, 0.6, "Оператор", role="ext")
    box(ax, 1.42, 1.2, 1.05, 0.6, "Интерфейс", "запрос/ответ", role="old")
    box(ax, 2.69, 1.02, 1.55, 0.98, "Оркестратор", "выбирает, какой\nагент отвечает", role="old", fs=9)
    box(ax, 4.46, 1.02, 1.84, 0.98, "Верификатор ответа", "проверяет каждое\nутверждение по правилам", role="verify", fs=9)
    box(ax, 2.69, 0.18, 1.55, 0.56, "Поиск по документам", "база знаний", role="data", fs=8.6)
    box(ax, 4.46, 0.18, 1.84, 0.56, "Журнал (трассы)", "путь от данных до решения", role="ext", fs=8.6)
    arrow(ax, (1.2, 1.5), (1.42, 1.5))
    arrow(ax, (2.47, 1.5), (2.69, 1.5))
    arrow(ax, (4.24, 1.51), (4.46, 1.51))
    arrow(ax, (3.465, 1.02), (3.465, 0.74), style="<|-|>")
    arrow(ax, (5.38, 1.02), (5.38, 0.74))
    poly(ax, [(5.38, 2.0), (5.38, 2.17), (0.7, 2.17), (0.7, 1.8)])
    for x, t, c, tc in [(1.35, "ВЫПУСТИТЬ", GOOD, "white"), (2.35, "ЧЕЛОВЕКУ", WARN, INK), (3.25, "БЛОК", CRIT, "white")]:
        pill(ax, x, 2.17, t, c, fs=7.2, tc=tc, h=0.2)
    poly(ax, [(4.95, 2.92), (4.95, 2.69), (3.85, 2.69), (3.85, 2.0)], lw=1.4, color=ROLE["new"][1])
    ax.text(3.93, 2.4, "гипотезы,\nсвидетельства,\nпохожие события", fontsize=7.4, color=ROLE["new"][1],
            style="italic", va="center", linespacing=1.05, bbox=dict(fc="white", ec="none", pad=0.5, alpha=0.9))
    save(fig, "s_architecture")


@fig
def s_narrative():
    fig, ax = canvas(3.1)
    box(ax, 0.05, 1.95, 1.5, 0.9, "Ответ по шаблону", "оценка, гипотезы,\nссылки на данные", role="new", fs=8.4, bfs=7.4)
    box(ax, 0.05, 0.55, 1.5, 0.9, "Пояснение языковой\nмодели", "необязательно,\nпо запросу", role="old", fs=8.4, bfs=7.4)
    box(ax, 1.85, 0.55, 1.55, 0.9, "Разбор по\nпредложениям", "каждое предложение —\nотдельное утверждение", role="verify",
        fs=8.4, bfs=7.0)
    arrow(ax, (1.55, 1.0), (1.85, 1.0))
    box(ax, 3.7, 1.25, 1.2, 0.9, "Верификатор\nответа", "набор правил", role="verify", fs=8.4, bfs=7.4)
    poly(ax, [(1.55, 2.4), (4.3, 2.4), (4.3, 2.15)])
    poly(ax, [(3.4, 1.0), (3.55, 1.0), (3.55, 1.55), (3.7, 1.55)])
    pill(ax, 5.6, 2.35, "ВЫПУСТИТЬ", GOOD, fs=7, h=0.22)
    ax.text(5.6, 2.1, "ответ целиком", ha="center", fontsize=7.4, color=SEC, va="top")
    pill(ax, 5.6, 1.2, "ЗАБЛОКИРОВАТЬ", CRIT, fs=7, h=0.22)
    arrow(ax, (4.9, 1.85), (5.15, 2.25), ms=7, lw=0.9)
    arrow(ax, (4.9, 1.45), (5.1, 1.25), ms=7, lw=0.9)
    box(ax, 4.35, 0.08, 2.1, 0.88, "Запасной путь", "пояснение отбрасывается,\nответ по шаблону\nпроверяется заново", role="new",
        fs=8.4, bfs=7.2)
    arrow(ax, (5.6, 1.08), (5.6, 0.96))
    ax.text(0.05, 3.02, "Сбой необязательной части не лишает оператора проверенного диагноза",
            fontsize=7.6, color=SEC, style="italic", va="top")
    save(fig, "s_narrative")


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
