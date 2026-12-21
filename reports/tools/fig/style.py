"""Общий стиль рисунков отчётов: шрифт, цвета, блоки и стрелки схем.

Геометрия схем задаётся в дюймах печатного размера (ширина полосы набора ≈ 6,5″),
поэтому размер шрифта на рисунке равен размеру при печати.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "src" / "fig"
OUT.mkdir(parents=True, exist_ok=True)
W = 6.5  # ширина рисунка, дюймы

INK = "#191919"
SEC = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
ARROW = "#3d3d3d"

# роли блоков схем: (заливка, контур)
ROLE = {
    "new": ("#e6f0fc", "#257de0"),      # диагностический контур (новое)
    "old": ("#f2f2f2", "#8c8c8c"),      # ассистент 6-го семестра (сохранён)
    "data": ("#ddf4ee", "#00a383"),     # данные, хранилища
    "verify": ("#ece8fc", "#6a4ce2"),   # верификатор ответа, правила
    "ext": ("#fff3dc", "#d28e05"),      # внешние системы, человек
    "plain": ("#ffffff", "#8c8c8c"),
    "hidden": ("#fde9e9", "#dc3c3d"),   # скрытое от генератора
}
# категориальная палитра (фиксированный порядок)
CAT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
# статусы
GOOD, WARN, SERIOUS, CRIT = "#0aac23", "#fbb315", "#f18a59", "#dc3c3d"
OUTCOME = {  # исходы диагностики: цвет, подпись
    "identified": (GOOD, "IDENTIFIED — установлено"),
    "ambiguous": (WARN, "AMBIGUOUS — неоднозначно"),
    "unconfirmed": (SERIOUS, "UNCONFIRMED — не подтверждено"),
    "novel": ("#6a4ce2", "NOVEL — новая ситуация"),
    "no_anomaly": ("#9c9c9c", "NO_ANOMALY — отклонений нет"),
}

plt.rcParams.update({
    "font.family": ["PT Sans", "Arial Unicode MS"],
    "font.size": 9.5,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": INK,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.linewidth": 0.8,
    "xtick.color": SEC,
    "ytick.color": SEC,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.grid": False,
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "legend.fontsize": 8.5,
    "savefig.dpi": 300,
    "figure.dpi": 100,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "mathtext.fontset": "custom",
    "mathtext.rm": "PT Sans",
    "mathtext.it": "PT Sans:italic",
    "mathtext.bf": "PT Sans:bold",
})


def canvas(h, w=W):
    fig = plt.figure(figsize=(w, h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def save(fig, name):
    path = OUT / f"{name}.png"
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)
    print("saved", path.name)


def box(ax, x, y, w, h, title=None, body=None, role="new", fs=9.5, bfs=8.3, lw=1.1, r=0.06,
        align="center", ls="-", bold=True, title_color=INK, z=2):
    """Блок схемы: (x, y) — левый нижний угол. Заголовок жирный, тело мельче."""
    fc, ec = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=lw, ls=ls, zorder=z))
    cx = x + w / 2 if align == "center" else x + 0.09
    ha = "center" if align == "center" else "left"
    if title and body:
        th = (title.count("\n") + 1) * fs * 1.2 / 72
        bh = (body.count("\n") + 1) * bfs * 1.22 / 72
        gap = 0.07
        top = y + h / 2 + (th + gap + bh) / 2
        ax.text(cx, top, title, ha=ha, va="top", fontsize=fs,
                weight="bold" if bold else "normal", color=title_color, zorder=z + 1, linespacing=1.1)
        ax.text(cx, top - th - gap, body, ha=ha, va="top",
                fontsize=bfs, color="#333333", zorder=z + 1, linespacing=1.18)
    elif title:
        ax.text(cx, y + h / 2, title, ha=ha, va="center", fontsize=fs,
                weight="bold" if bold else "normal", color=title_color, zorder=z + 1, linespacing=1.15)
    return (x, y, w, h)


def lane(ax, x, y, w, h, label, role="old", fs=9, ls=(0, (4, 2.5))):
    fc, ec = ROLE[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                fc=fc, ec=ec, lw=0.9, ls=ls, alpha=0.55, zorder=0))
    ax.text(x + 0.1, y + h - 0.08, label, ha="left", va="top", fontsize=fs, weight="bold", color=ec, zorder=1)


def arrow(ax, p1, p2, label=None, rad=0.0, color=ARROW, lw=1.1, ls="-", fs=7.8, loff=(0, 0.07),
          style="-|>", ms=9, lha="center", z=3, label_bg=True):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls,
                        connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=z)
    ax.add_patch(a)
    if label:
        mx, my = (p1[0] + p2[0]) / 2 + loff[0], (p1[1] + p2[1]) / 2 + loff[1]
        ax.text(mx, my, label, ha=lha, va="bottom", fontsize=fs, color=SEC, style="italic", zorder=z + 1,
                bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.9) if label_bg else None)


def poly(ax, pts, color=ARROW, lw=1.1, ls="-", ms=9, z=3, label=None, **kw):
    """Ломаная со стрелкой на последнем отрезке."""
    if len(pts) > 2:
        xs, ys = zip(*pts[:-1])
        ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_joinstyle="miter")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, ms=ms, z=z, label=label, **kw)


def pill_w(text, fs=8, pad=0.12):
    return 0.062 * len(text) * fs / 8 + 2 * pad


def pill(ax, x, y, text, color, fs=8, tc="white", h=0.24, pad=0.12, z=4):
    """Метка-«таблетка» со статусом: цвет + текст (цвет не несёт смысл в одиночку)."""
    w = pill_w(text, fs, pad)
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h/2}",
                                fc=color, ec="none", zorder=z))
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color=tc, weight="bold", zorder=z + 1)
    return w


def chart_axes(ax, grid="y"):
    ax.spines["left"].set_color(AXIS)
    ax.spines["bottom"].set_color(AXIS)
    if grid:
        ax.grid(True, axis=grid, color=GRID, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    ax.tick_params(length=2.5, width=0.6, color=AXIS)
