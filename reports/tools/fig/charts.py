"""Графики по данным проекта (NPPAD, модели, результаты оценки). Запуск из корня репозитория:

    uv run --with matplotlib python reports/tools/fig/charts.py [имя ...]

Тяжёлые расчёты (конвейер на test, пробах и Variable_Power) кэшируются в reports/tools/fig/.cache.
"""
import json
import pickle
import sys
import tomllib
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))

import matplotlib.patches as mp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from style import AXIS, CAT, CRIT, GOOD, GRID, INK, OUTCOME, SEC, WARN, W, chart_axes, save  # noqa: E402

TR = ROOT / "docs" / "test-results"
CACHE = HERE / ".cache"
CACHE.mkdir(exist_ok=True)
FIGS = {}
TRAIN11 = ["FLB", "LLB", "LOCA", "LOCAC", "LR", "RI", "RW", "SGATR", "SGBTR", "SLBIC", "SLBOC"]
RU = lambda x, d=2: f"{x:.{d}f}".replace(".", ",")  # noqa: E731


def fig(fn):
    FIGS[fn.__name__] = fn
    return fn


def load(name):
    return json.loads((TR / name).read_text(encoding="utf-8"))


def comma_axis(ax, axis="y", d=1, pct=False):
    from matplotlib.ticker import FuncFormatter
    f = FuncFormatter(lambda v, _: (RU(v * 100, 0) + " %") if pct else RU(v, d))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(f)


_ctx = {}


def ctx():
    if not _ctx:
        from atomic.diagnostics.config import default_config
        from atomic.diagnostics.labels import LabelStore
        from atomic.diagnostics.nppad import NPPADDataset
        from atomic.diagnostics.pipeline import DiagnosticPipeline
        ds = NPPADDataset()
        _ctx.update(cfg=default_config(), ds=ds, labels=LabelStore.load(ds.directory), pipe=DiagnosticPipeline.load())
    return _ctx


def cached(name, fn):
    p = CACHE / f"{name}.pkl"
    if p.exists():
        return pickle.loads(p.read_bytes())
    v = fn()
    p.write_bytes(pickle.dumps(v))
    return v


# ---------------------------------------------------------------- данные
@fig
def c_classes():
    c = ctx()
    labels, ds = c["labels"], c["ds"]
    cnt = Counter(labels.scenario(r) for r in ds.run_ids)
    no_event = {"MD", "ATWS", "SP"}
    order = sorted(cnt, key=lambda k: (-(k in TRAIN11), -(k in no_event), -cnt[k], k))
    fig, ax = plt.subplots(figsize=(W, 3.0))
    col = {"train": CAT[0], "noev": "#9c9c9c", "ood": CAT[6]}
    for i, k in enumerate(order):
        g = "train" if k in TRAIN11 else ("noev" if k in no_event else "ood")
        ax.bar(i, cnt[k], color=col[g], width=0.72, zorder=2)
        ax.text(i, cnt[k] + 2, str(cnt[k]), ha="center", va="bottom", fontsize=7.4, color=INK)
    ax.set_xticks(range(len(order)), order, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("прогонов")
    chart_axes(ax)
    ax.set_ylim(0, 185)
    hs = [mp.Patch(color=col["train"], label="обучаемые классы (11)"),
          mp.Patch(color=col["noev"], label="события нет — эталон NO_ANOMALY"),
          mp.Patch(color=col["ood"], label="вне обучаемого множества — пробы NOVEL")]
    ax.legend(handles=hs, loc="upper right", ncol=1)
    fig.tight_layout()
    save(fig, "c_classes")


@fig
def c_audit():
    rows = {"ATWS": 0.0, "FLB": 15.457, "LACP": 2028.315, "LLB": 2.681, "LOCA": 17.254, "LOCAC": 17.126, "LOF": 12.064,
            "LR": 4.388, "MD": 0.0, "Normal": 16.927, "RI": 4.408, "RW": 15.447, "SGATR": 5.638, "SGBTR": 7.548,
            "SLBIC": 4.997, "SLBOC": 0.0, "SP": 0.0, "TT": 196.043}
    order = sorted(rows, key=lambda k: rows[k])
    fig, ax = plt.subplots(figsize=(W, 3.3))
    for i, k in enumerate(order):
        v = rows[k]
        zero = v < 0.01
        ax.barh(i, max(v, 0.012), color="#c2c2c2" if zero else (CAT[0] if k in TRAIN11 else CAT[6]), height=0.68, zorder=2)
        ax.text(max(v, 0.012) * 1.15, i, "0 — нет события" if zero else RU(v, 1), va="center", fontsize=7.4,
                color=CRIT if zero else INK)
    ax.set_xscale("log")
    ax.set_xlim(0.01, 2e4)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel("отличие от прогона без события, σ (медиана по прогонам, логарифмическая шкала)")
    chart_axes(ax, grid="x")
    hs = [mp.Patch(color=CAT[0], label="обучаемый класс"), mp.Patch(color=CAT[6], label="однопрогонный класс"),
          mp.Patch(color="#c2c2c2", label="изменений нет")]
    ax.legend(handles=hs, loc="lower right")
    fig.tight_layout()
    save(fig, "c_audit")


@fig
def c_channels():
    reg = tomllib.loads((ROOT / "config" / "channels.toml").read_text(encoding="utf-8"))["channel"]
    names = {"primary": "первый контур", "secondary": "второй контур", "radiation": "радиационный контроль",
             "core": "активная зона", "fuel": "топливо", "containment": "защитная оболочка", "eccs": "САОЗ",
             "severe_accident": "тяжёлая авария", "pressurizer": "КД", "break": "течи и разрывы"}
    tot = Counter(c["subsystem"] for c in reg)
    prox = Counter(c["subsystem"] for c in reg if c.get("label_proxy"))
    order = sorted(tot, key=lambda k: tot[k])
    fig, ax = plt.subplots(figsize=(W, 2.7))
    for i, k in enumerate(order):
        ax.barh(i, tot[k] - prox[k], color=CAT[0], height=0.66, zorder=2)
        if prox[k]:
            ax.barh(i, prox[k], left=tot[k] - prox[k] + 0.08, color=CRIT, height=0.66, zorder=2)
        ax.text(tot[k] + 0.35, i, str(tot[k]), va="center", fontsize=7.6)
    ax.set_yticks(range(len(order)), [names.get(k, k) for k in order], fontsize=8.2)
    ax.set_xlabel("каналов")
    from matplotlib.ticker import MaxNLocator
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    chart_axes(ax, grid="x")
    ax.legend(handles=[mp.Patch(color=CAT[0], label="наблюдаемые каналы"),
                       mp.Patch(color=CRIT, label="каналы-подсказки (исключены)")], loc="lower right")
    fig.tight_layout()
    save(fig, "c_channels")


@fig
def c_ethz():
    d = json.loads((ROOT / "data" / "processed" / "ethz" / "events.json").read_text(encoding="utf-8"))
    cnt = Counter(e["initiating_event"] for e in d["events"] if e.get("initiating_event"))
    top = cnt.most_common(9)
    ru = {"Transient": "переходный процесс", "LOOP": "потеря внешнего электропитания",
          "Loss of offsite power": "потеря внешнего электропитания",
          "LOMFW": "потеря основной питательной воды", "Loss of main feedwater": "потеря основной питательной воды",
          "SGTR": "разрыв трубки ПГ", "Steam Generator Tube Rupture": "разрыв трубки ПГ",
          "SBLOCA": "малая течь первого контура", "Small LOCA": "малая течь первого контура",
          "Loss of Main Feedwater": "потеря основной питательной воды",
          "Loss of Condenser Heat Sink": "потеря теплоотвода конденсатора", "Fire Internal": "внутренний пожар",
          "Reactivity Induced Accident (RIA)": "реактивностная авария (RIA)",
          "Loss of Service Water": "потеря технической воды", "Loss of Offsite Power": "потеря внешнего электропитания",
          "Steam Generator Tube Rupture (SGTR)": "разрыв трубки ПГ (SGTR)", "General Transient": "переходный процесс",
          "Loss of Offsite Power (LOOP)": "потеря внешнего электропитания (LOOP)"}
    labs = [f"{ru.get(k, k)}" for k, _ in top][::-1]
    vals = [v for _, v in top][::-1]
    fig, ax = plt.subplots(figsize=(W, 2.8))
    ax.barh(range(len(vals)), vals, color=CAT[2], height=0.66, zorder=2)
    for i, v in enumerate(vals):
        ax.text(v + 1.2, i, str(v), va="center", fontsize=7.6)
    ax.set_yticks(range(len(vals)), labs, fontsize=8)
    ax.set_xlabel(f"событий ({sum(cnt.values())} из {len(d['events'])} PWR-событий имеют размеченный тип)")
    chart_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, "c_ethz")


def _repr_run(scen, severity=None):
    c = ctx()
    runs = [r for r in c["ds"].split("train") if c["labels"].scenario(r) == scen]
    if severity is not None:
        runs.sort(key=lambda r: abs((c["labels"].get(r).severity or 0) - severity))
    return runs[0]


@fig
def c_timeseries():
    c = ctx()
    ds = c["ds"]
    allowed = list(c["cfg"].allowed_channels)
    units = {"PWNT": "%", "TAVG": "°C", "PSGA": "бар", "P": "бар", "PRB": "бар", "LVPZ": "%"}
    title = {"PWNT": "мощность (нейтр.)", "TAVG": "ср. температура т/н", "PSGA": "давление в ПГ A",
             "P": "давление 1-го контура", "PRB": "давление в здании реактора", "LVPZ": "уровень в КД"}
    scen = ["LOCA", "LOCAC", "SGBTR", "LR"]
    runs = {s: _repr_run(s, 50) for s in scen}
    fig, axs = plt.subplots(2, 3, figsize=(W, 3.9), sharex=True)
    for ax, ch in zip(axs.flat, allowed):
        j = ds.channels.index(ch)
        for k, s in enumerate(scen):
            t, raw = ds.run_raw(runs[s])
            m = t <= 600
            ax.plot(t[m], raw[m, j], color=CAT[k], lw=1.3, label=s)
        ax.set_title(f"{ch} — {title[ch]}, {units[ch]}", fontsize=8.2, weight="bold", loc="left")
        chart_axes(ax)
        ax.tick_params(labelsize=7.6)
    for ax in axs[1]:
        ax.set_xlabel("время, с", fontsize=8)
    handles, labs = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labs, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.005))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save(fig, "c_timeseries")


@fig
def c_windows():
    c = ctx()
    ds = c["ds"]
    r = _repr_run("LOCA", 50)
    t, raw = ds.run_raw(r)
    j = ds.channels.index("P")
    m = t <= 420
    fig, ax = plt.subplots(figsize=(W, 2.6))
    ax.plot(t[m], raw[m, j], color=CAT[0], lw=1.6, zorder=3)
    y0, y1 = raw[m, j].min(), raw[m, j].max()
    pad = (y1 - y0) * 0.08
    for k, start in enumerate(range(0, 360, 60)):
        yb = y0 - pad - (k % 2) * pad * 1.4 - pad * 0.6
        ax.add_patch(mp.FancyBboxPatch((start, yb), 110, pad * 0.9, boxstyle="round,pad=0,rounding_size=2",
                                       fc="#e6f0fc", ec="#257de0", lw=0.8, zorder=2))
        if k < 2:
            ax.text(start + 55, yb + pad * 0.45, f"окно {k + 1}", ha="center", va="center", fontsize=7, color=INK)
    ax.axvspan(0, 120, color="#ddf4ee", zorder=0)
    ax.text(4, y0 + (y1 - y0) * 0.12, "память о событии:\nпервые 120 с", ha="left", va="bottom", fontsize=7.6,
            color="#00866a", weight="bold")
    for dt in (30, 60, 120):
        v = np.interp(dt, t, raw[:, j])
        ax.plot([dt], [v], "o", ms=5, color=CAT[1], zorder=4, mec="white", mew=1)
        ax.annotate(f"d{dt}", (dt, v), xytext=(0, -13) if dt < 100 else (6, 2), textcoords="offset points",
                    fontsize=7.6, color=CAT[1], weight="bold", ha="center" if dt < 100 else "left")
    ax.plot([0], [raw[0, j]], "s", ms=5, color=INK, zorder=4)
    ax.annotate("исходное состояние (опорная точка)", (0, raw[0, j]), xytext=(8, 7), textcoords="offset points",
                fontsize=7.4, color=INK)
    ax.set_xlabel("время от начала события, с")
    ax.set_ylabel("давление 1-го контура, бар")
    ax.set_ylim(y0 - pad * 4.2, y1 + pad * 2.6)
    ax.set_xlim(-8, 420)
    chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_windows")


# ---------------------------------------------------------------- генератор
def _gen_test():
    def compute():
        from atomic.diagnostics.features import batch_features
        c = ctx()
        ds, pipe, labels = c["ds"], c["pipe"], c["labels"]
        classes = list(pipe.generator.classes)
        W_, y = [], []
        for r in ds.split("test"):
            for w in ds.windows(r):
                W_.append(pipe.barrier.restrict(w).values)
                y.append(classes.index(labels.scenario(r)))
        X = batch_features(W_)
        return {"classes": classes, "y": np.array(y), "raw": pipe.generator.predict_proba(X, calibrated=False),
                "cal": pipe.generator.predict_proba(X)}
    return cached("gen_test", compute)


@fig
def c_confusion():
    g = _gen_test()
    cl, y, p = g["classes"], g["y"], g["cal"]
    pred = p.argmax(1)
    n = len(cl)
    M = np.zeros((n, n))
    for a, b in zip(y, pred):
        M[a, b] += 1
    M = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(W * 0.82, W * 0.72))
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("b", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    ax.imshow(M, cmap=cmap, vmin=0, vmax=1)
    for i in range(n):
        for j in range(n):
            if M[i, j] >= 0.005:
                ax.text(j, i, RU(M[i, j] * 100, 0), ha="center", va="center", fontsize=7.2,
                        color="white" if M[i, j] > 0.55 else INK)
    ax.set_xticks(range(n), cl, rotation=45, ha="right", fontsize=7.8)
    ax.set_yticks(range(n), cl, fontsize=7.8)
    ax.set_xlabel("первая гипотеза генератора")
    ax.set_ylabel("истинный сценарий")
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xticks(np.arange(-0.5, n), minor=True)
    ax.set_yticks(np.arange(-0.5, n), minor=True)
    ax.grid(which="minor", color="white", lw=1.2)
    ax.tick_params(which="both", length=0)
    fig.tight_layout()
    save(fig, "c_confusion")


def _reliability(p, y, bins=10):
    conf = p.max(1)
    acc = (p.argmax(1) == y).astype(float)
    edges = np.linspace(0, 1, bins + 1)
    xs, ys, ns = [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.sum() >= 20:
            xs.append(conf[m].mean()); ys.append(acc[m].mean()); ns.append(m.sum())  # noqa: E702
    return np.array(xs), np.array(ys), np.array(ns)


@fig
def c_reliability():
    from atomic.diagnostics.generator import expected_calibration_error
    g = _gen_test()
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1, ls=(0, (3, 2)), label="идеальная калибровка")
    for key, col, lab in (("raw", CAT[1], "до калибровки"), ("cal", CAT[0], "после калибровки (T = 1,67)")):
        xs, ys, _ = _reliability(g[key], g["y"])
        e = expected_calibration_error(g[key], g["y"])
        ax.plot(xs, ys, "o-", color=col, lw=1.6, ms=4.5, mec="white", mew=0.8, label=f"{lab}, ECE {RU(e, 3)}")
    ax.set_xlabel("заявленная уверенность первой гипотезы")
    ax.set_ylabel("доля верных")
    ax.set_xlim(0.2, 1.0)
    ax.set_ylim(0.2, 1.02)
    comma_axis(ax, "x"); comma_axis(ax, "y")  # noqa: E702
    chart_axes(ax, grid="both")
    ax.legend(loc="upper left", fontsize=7.4)
    ax = axs[1]
    conf = g["cal"].max(1)
    ax.hist(conf, bins=20, range=(0, 1), color=CAT[0], zorder=2, rwidth=0.86)
    ax.set_xlabel("уверенность первой гипотезы")
    ax.set_ylabel("окон тестовой выборки")
    comma_axis(ax, "x")
    chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_reliability")


@fig
def c_generator_compare():
    rows = [("логистическая\nрегрессия", 0.652, 0.977, 0.057, 0.050), ("градиентный\nбустинг", 0.786, 0.998, 0.055, 0.029)]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3))
    x = np.arange(2)
    for k, (name, i_) in enumerate([("top-1", 1), ("top-3", 2)]):
        axs[0].bar(x + (k - 0.5) * 0.36, [r[i_] for r in rows], 0.34, color=CAT[k], label=name, zorder=2)
        for xi, r in zip(x, rows):
            axs[0].text(xi + (k - 0.5) * 0.36, r[i_] + 0.015, RU(r[i_], 3), ha="center", fontsize=7.2)
    axs[0].set_xticks(x, [r[0] for r in rows], fontsize=8)
    axs[0].set_ylim(0, 1.34)
    axs[0].set_title("точность на валидационной выборке (выше — лучше)", fontsize=8.4, loc="left")
    axs[0].legend(loc="upper left", ncol=2)
    for k, (name, i_) in enumerate([("до калибровки", 3), ("после", 4)]):
        axs[1].bar(x + (k - 0.5) * 0.36, [r[i_] for r in rows], 0.34, color=[CAT[1], CAT[0]][k], label=name, zorder=2)
        for xi, r in zip(x, rows):
            axs[1].text(xi + (k - 0.5) * 0.36, r[i_] + 0.0015, RU(r[i_], 3), ha="center", fontsize=7.2)
    axs[1].set_xticks(x, [r[0] for r in rows], fontsize=8)
    axs[1].set_ylim(0, 0.082)
    axs[1].set_title("ошибка калибровки ECE (ниже — лучше)", fontsize=8.4, loc="left")
    axs[1].legend(loc="upper left", ncol=2)
    for ax in axs:
        chart_axes(ax)
        comma_axis(ax, "y", 2)
    fig.tight_layout()
    save(fig, "c_generator_compare")


# ---------------------------------------------------------------- вклад памяти о событии по классам
@fig
def c_memory_classes():
    o = _bench()["outcomes"]
    wo, wm = o["window_only"]["per_class"], o["with_memory"]["per_class"]
    order = sorted(wm, key=lambda k: wm[k]["identified"] - wo[k]["identified"])
    fig, ax = plt.subplots(figsize=(W, 3.2))
    for i, k in enumerate(order):
        a, b = wo[k]["identified"], wm[k]["identified"]
        ax.plot([a, b], [i, i], color="#c9c9c9", lw=2.2, zorder=1, solid_capstyle="round")
        ax.plot([a], [i], "o", ms=6.5, color=CAT[1], mec="white", mew=1, zorder=3)
        ax.plot([b], [i], "o", ms=6.5, color=CAT[0], mec="white", mew=1, zorder=3)
        if b - a > 0.08:
            ax.text(a - 0.015, i, RU(a * 100, 1), ha="right", va="center", fontsize=7)
        ax.text(b + 0.015, i, RU(b * 100, 1), ha="left", va="center", fontsize=7)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlim(-0.08, 1.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    comma_axis(ax, "x", pct=True)
    ax.set_xlabel("доля окон тестовой выборки с диагнозом (IDENTIFIED)")
    chart_axes(ax, grid="x")
    ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=CAT[1], label="только текущее окно"),
                       plt.Line2D([], [], marker="o", ls="", color=CAT[0], label="окно + память о событии")],
              loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2, frameon=False)
    fig.tight_layout()
    save(fig, "c_memory_classes")


# ---------------------------------------------------------------- верификатор
@fig
def c_sweep():
    d = load("2026-10-24-verifier-sweep-val-onset.json")
    rows = d["rows"]
    fig, ax = plt.subplots(figsize=(W, 2.9))
    for mem, col, lab in ((False, CAT[1], "только окно"), (True, CAT[0], "окно + память о событии")):
        rr = [r for r in rows if bool(r.get("episode_memory")) == mem]
        ax.scatter([r["wrong_confirmed"] for r in rr], [r["true_confirmed"] for r in rr], s=22, color=col, alpha=0.8,
                   lw=0.6, ec="white", label=lab, zorder=3)
    ax.axvline(0.10, color=CRIT, lw=1, ls=(0, (3, 2)), zorder=2)
    ax.text(0.103, 0.13, "ограничение: неверных\nподтверждено ≤ 10 %", fontsize=7.4, color=CRIT, va="bottom")
    ax.axvspan(0.10, 0.6, color="#fde9e9", alpha=0.5, zorder=0)
    for key, col in (("selected_window_only", CAT[1]), ("selected_with_memory", CAT[0])):
        s = d[key]
        ax.scatter([s["wrong_confirmed"]], [s["true_confirmed"]], s=110, facecolor="none", edgecolor=INK, lw=1.4, zorder=4)
        ax.annotate(f"выбрано: {RU(s['true_confirmed'] * 100, 1)} % / {RU(s['wrong_confirmed'] * 100, 1)} %",
                    (s["wrong_confirmed"], s["true_confirmed"]), xytext=(18, -14 if key.endswith("only") else 6),
                    textcoords="offset points", fontsize=7.6, arrowprops=dict(arrowstyle="-", color=SEC, lw=0.7))
    ax.scatter([0.30], [0.95], marker="x", s=40, color=SEC, zorder=4)
    ax.text(0.31, 0.95, "исходные параметры:\n30 % неверных подтверждено", fontsize=7.4, color=SEC, va="center")
    ax.set_xlabel("доля подтверждённых неверных гипотез (валидационная выборка)")
    ax.set_ylabel("доля подтверждённых\nверных гипотез")
    ax.set_xlim(0, 0.45)
    ax.set_ylim(0.1, 1.02)
    comma_axis(ax, "x", pct=True); comma_axis(ax, "y", pct=True)  # noqa: E702
    chart_axes(ax, grid="both")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "c_sweep")


@fig
def c_margin():
    m = [0, 0.05, 0.1, 0.2, 0.3]
    prec = [0.978, 0.995, 0.996, 0.996, 0.996]
    cov = [0.923, 0.886, 0.882, 0.847, 0.823]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2))
    for ax, v, t, col in ((axs[0], prec, "точность исхода IDENTIFIED", CAT[0]), (axs[1], cov, "доля окон с IDENTIFIED", CAT[2])):
        ax.plot(m, v, "o-", color=col, lw=1.6, ms=5, mec="white", mew=0.8, zorder=3)
        ax.axvline(0.1, color=INK, lw=0.8, ls=(0, (3, 2)))
        for x, y in zip(m, v):
            ax.text(x, y + (0.004 if ax is axs[0] else 0.006), RU(y, 3), ha="center", fontsize=7.2)
        ax.set_title(t, fontsize=8.6, loc="left")
        ax.set_xlabel("допуск правила выбора")
        comma_axis(ax, "x", 2); comma_axis(ax, "y", 2)  # noqa: E702
        chart_axes(ax)
    axs[0].set_ylim(0.97, 1.0)
    axs[1].set_ylim(0.8, 0.94)
    axs[0].text(0.105, 0.972, "выбрано 0,1", fontsize=7.4)
    fig.tight_layout()
    save(fig, "c_margin")


def _bench(final=True):
    return load("2026-10-25-benchmark-final.json" if final else "2026-10-25-benchmark-test.json")["metrics"]


@fig
def c_outcomes():
    pc = _bench()["outcomes"]["with_memory"]["per_class"]
    keys = ["identified", "ambiguous", "unconfirmed", "novel", "no_anomaly"]
    order = sorted(pc, key=lambda k: pc[k]["identified"])
    fig, ax = plt.subplots(figsize=(W, 3.3))
    for i, c in enumerate(order):
        left = 0
        for k in keys:
            v = pc[c][k]
            if v <= 0:
                continue
            ax.barh(i, v - 0.003, left=left, color=OUTCOME[k][0], height=0.7, zorder=2)
            left += v
        ax.text(1.01, i, f"{RU(pc[c]['identified'] * 100, 1)} %  точн. {RU(pc[c]['identified_precision'], 3)}",
                va="center", fontsize=7.2)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlim(0.7, 1.0)
    comma_axis(ax, "x", pct=True)
    ax.set_xlabel("доля окон тестовой выборки (ось начинается с 70 %)")
    chart_axes(ax, grid="x")
    hs = [mp.Patch(color=OUTCOME[k][0], label=OUTCOME[k][1].split(" — ")[0]) for k in keys[:4]]
    ax.legend(handles=hs, loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=4)
    fig.subplots_adjust(left=0.1, right=0.78, top=0.97, bottom=0.25)
    save(fig, "c_outcomes")


@fig
def c_memory():
    b = _bench()
    wm, wo = b["verifier"]["with_memory"], b["verifier"]["window_only"]
    om, oo = b["outcomes"]["with_memory"], b["outcomes"]["window_only"]
    rows = [("верных гипотез\nподтверждено", wo["true_confirmed"], wm["true_confirmed"]),
            ("верный сценарий\nпервым после проверки", wo["top1_after_verification"], wm["top1_after_verification"]),
            ("окон с исходом\nIDENTIFIED", oo["identified_coverage"], om["identified_coverage"]),
            ("неверных гипотез\nподтверждено", wo["wrong_confirmed"], wm["wrong_confirmed"]),
            ("неверных диагнозов\nот всех окон", oo["identified_wrong_share_of_all"], om["identified_wrong_share_of_all"])]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw={"width_ratios": [3, 2]})
    for ax, rr, pct_d in ((axs[0], rows[:3], 1), (axs[1], rows[3:], 2)):
        x = np.arange(len(rr))
        for k, (lab, col) in enumerate((("только окно", CAT[1]), ("с памятью о событии", CAT[0]))):
            vals = [r[1 + k] for r in rr]
            ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=lab, zorder=2)
            for xi, v in zip(x, vals):
                ax.text(xi + (k - 0.5) * 0.38, v + max(vals) * 0.02 + 0.002, RU(v * 100, pct_d) + " %", ha="center",
                        fontsize=6.9)
        ax.set_xticks(x, [r[0] for r in rr], fontsize=7.4)
        comma_axis(ax, "y", pct=True)
        chart_axes(ax)
    axs[0].set_ylim(0, 1.32)
    axs[0].set_title("выше — лучше", fontsize=8.2, loc="left")
    axs[1].set_title("ниже — лучше", fontsize=8.2, loc="left")
    axs[1].set_ylim(0, 0.055)
    axs[0].legend(loc="upper left", ncol=2, fontsize=7.6)
    fig.tight_layout()
    save(fig, "c_memory")


# ---------------------------------------------------------------- новизна
def _novelty_scores():
    def compute():
        c = ctx()
        ds, pipe, labels = c["ds"], c["pipe"], c["labels"]
        out = {}
        groups = {"test": ds.split("test"),
                  "ood": [r for r in ds.split("probe") if labels.scenario(r) in ("LACP", "LOF", "Normal", "TT")]}
        for g, runs in groups.items():
            W_, E_ = [], []
            for r in runs:
                for w in ds.windows(r):
                    W_.append(w)
                    E_.append(ds.episode(r, w.t_end))
            reps = pipe.run_batch(W_, E_)
            out[g] = (np.array([x.novelty.window_score for x in reps]),
                      np.array([np.nan if x.novelty.episode_score is None else x.novelty.episode_score for x in reps]),
                      reps[0].novelty.window_threshold, reps[0].novelty.episode_threshold)
        return out
    return cached("novelty", compute)


@fig
def c_novelty():
    d = _novelty_scores()
    from matplotlib.ticker import FixedLocator, NullLocator
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.75))
    floor = 1e-3
    for ax, idx, t in ((axs[0], 0, "а) по текущему окну"), (axs[1], 1, "б) по ранней фазе события")):
        thr = d["test"][2 + idx]
        bins = np.logspace(-3, 4, 36)
        for g, col, lab in (("test", CAT[0], "знакомые сценарии (тестовая выборка)"),
                            ("ood", CAT[6], "незнакомые ситуации (LACP, LOF, Normal, TT)")):
            v = d[g][idx]
            v = np.clip(v[np.isfinite(v)], floor, None)
            ax.hist(v, bins=bins, color=col, alpha=0.7, weights=np.full(len(v), 1 / len(v)), label=lab, zorder=2)
        ax.axvline(thr, color=CRIT, lw=1.1, ls=(0, (3, 2)), zorder=3)
        ax.text(thr * 1.25, 0.62, f"порог {RU(thr, 2)}", fontsize=7.4, color=CRIT, va="top")
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-1, 1e1, 1e3]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels(["≤0,001", "0,1", "10", "1000"])
        ax.set_ylim(0, 0.66)
        ax.set_title(t, fontsize=8.4, loc="left")
        ax.set_xlabel("расстояние до обучающих примеров", fontsize=8)
        comma_axis(ax, "y", pct=True)
        chart_axes(ax)
    axs[0].set_ylabel("доля окон группы")
    h, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h, l_, loc="lower center", ncol=2, fontsize=7.6)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "c_novelty")


@fig
def c_loco():
    d = load("2026-10-25-novelty-loco-val.json")["per_class"]
    order = sorted(d, key=lambda k: d[k]["detected_as_novel"])
    fig, ax = plt.subplots(figsize=(W, 2.6))
    for i, k in enumerate(order):
        ax.bar(i, d[k]["detected_as_novel"], color=CAT[6], width=0.7, zorder=2)
        ax.text(i, d[k]["detected_as_novel"] + 0.02, RU(d[k]["detected_as_novel"] * 100, 0), ha="center", fontsize=7.2)
    mean = np.mean([d[k]["detected_as_novel"] for k in d])
    ax.axhline(mean, color=INK, lw=0.9, ls=(0, (3, 2)))
    ax.text(-0.4, mean + 0.03, f"среднее {RU(mean * 100, 0)} %", fontsize=7.4)
    ax.set_xticks(range(len(order)), order, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("окон класса признано\nновыми, %")
    ax.set_ylim(0, 1.12)
    comma_axis(ax, "y", pct=True)
    chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_loco")


# ---------------------------------------------------------------- стресс-тест и начало события
def _vp():
    def compute():
        from atomic.diagnostics.variable_power import load_vp_runs, segment_start, vp_episode, vp_windows
        c = ctx()
        ds, pipe = c["ds"], c["pipe"]
        out = {}
        for run in load_vp_runs():
            ws = vp_windows(run, ds)
            on = pipe.onset_track(run.raw, segment_start(run))
            rr = pipe.run_batch(ws, [vp_episode(run, ds, w.t_end, onsets=on) for w in ws])
            out[run.scenario] = dict(time=run.time, pwnt=run.raw[:, ds.channels.index("PWNT")], onset=on,
                                     t_end=np.array([w.t_end for w in ws]), outcome=[r.outcome.value for r in rr],
                                     inj=run.injection_time_s, fault=run.fault_code, seg=segment_start(run))
        return out
    return cached("vp", compute)


@fig
def c_vp():
    d = _vp()
    pick = ["NORM_100_to_80", "SGATR_100_to_80"]
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.5), sharex=False)
    for ax, k in zip(axs, pick):
        r = d[k]
        t = r["time"] - r["time"][0]
        ax.plot(t, r["pwnt"], color=INK, lw=1.3, zorder=3)
        y0, y1 = np.nanmin(r["pwnt"]), np.nanmax(r["pwnt"])
        band = y0 - (y1 - y0) * 0.22 - 2
        for te, oc in zip(r["t_end"] - r["time"][0], r["outcome"]):
            ax.add_patch(mp.Rectangle((te - 60, band), 60, (y1 - y0) * 0.14 + 1.2, color=OUTCOME[oc][0], lw=0, zorder=2))
        if r["inj"] is not None:
            ax.axvline(r["inj"] - r["time"][0], color=CRIT, lw=1, ls=(0, (3, 2)))
            ax.text(r["inj"] - r["time"][0] + 8, y1, "ввод неисправности", fontsize=7.2, color=CRIT, va="top")
        ax.set_title({"NORM_100_to_80": "нормальное снижение мощности 100 → 80 %",
                      "SGATR_100_to_80": "разрыв трубки ПГ A на фоне снижения мощности"}[k], fontsize=8.4, loc="left")
        ax.set_ylabel("мощность, %", fontsize=8)
        ax.set_ylim(band - 1, y1 + (y1 - y0) * 0.12 + 1)
        chart_axes(ax)
    axs[1].set_xlabel("время, с")
    present = sorted({o for k in pick for o in d[k]["outcome"]}, key=list(OUTCOME).index)
    hs = [mp.Patch(color=OUTCOME[o][0], label=OUTCOME[o][1]) for o in present]
    fig.legend(handles=hs, loc="lower center", ncol=3, fontsize=7.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    save(fig, "c_vp")


@fig
def c_onset():
    d = _vp()
    r = d["NORM_100_to_80"]
    t = r["time"] - r["time"][0]
    on = r["onset"].astype(int)
    m = t <= 1300
    latch = t[on[-1]]
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.1]})
    ax = axs[0]
    ax.axvspan(latch, 1300, color="#e6f0fc", zorder=0)
    ax.plot(t[m], r["pwnt"][m], color=INK, lw=1.4, zorder=3)
    ax.axvline(latch, color=CAT[0], lw=1.1, ls=(0, (3, 2)), zorder=2)
    ax.text(latch + 15, 89.5, "событие открыто:\nначало зафиксировано", fontsize=7.4, color=CAT[0], va="bottom")
    ax.set_ylabel("мощность, %", fontsize=8)
    ax.set_title("плановое снижение мощности 100 → 80 % (прогон вне обучения)", fontsize=8.4, loc="left")
    chart_axes(ax)
    ax = axs[1]
    ax.plot([0, 1300], [0, 1300], color=AXIS, lw=0.9, ls=(0, (2, 2)), zorder=1)
    ax.text(1290, 690, "пунктир: начало = текущий момент", fontsize=7.2, color=SEC, ha="right")
    ax.text(280, 30, "до 260 с — пусковой переходный процесс\nзаписи, событие закрыто после 120 с стационара", fontsize=7, color=SEC, va="bottom")
    ax.step(t[m], t[on[m]], where="post", color=CAT[0], lw=1.8, zorder=3)
    ax.annotate("пока режим стационарен,\nоценка идёт за временем", (390, 390), xytext=(80, 820),
                textcoords="data", fontsize=7.4, arrowprops=dict(arrowstyle="-", color=SEC, lw=0.7))
    ax.annotate(f"отклонение подтверждено —\nзащёлка на {int(round(latch))} с", (820, latch), xytext=(700, 180),
                textcoords="data", fontsize=7.4, arrowprops=dict(arrowstyle="-", color=SEC, lw=0.7))
    ax.set_ylabel("найденное начало\nсобытия, с", fontsize=8)
    ax.set_xlabel("время, с")
    ax.set_ylim(-40, 1300)
    ax.set_xlim(0, 1300)
    chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_onset")


# ---------------------------------------------------------------- ответ, аналоги, задержка
@fig
def c_answer():
    a = _bench()["answer_verifier"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.3), gridspec_kw={"width_ratios": [1.25, 1]})
    ax = axs[0]
    rows = [("identified", "IDENTIFIED"), ("unconfirmed", "UNCONFIRMED"), ("novel", "NOVEL"), ("ambiguous", "AMBIGUOUS")]
    for i, (k, lab) in enumerate(rows):
        dd = a["decisions_by_outcome"].get(k, {})
        left = 0
        for dk, col in (("allow", GOOD), ("require_human", WARN)):
            v = dd.get(dk, 0)
            if v:
                ax.barh(i, v, left=left, color=col, height=0.62, zorder=2)
                left += v
        ax.text(left + 8, i, str(left), va="center", fontsize=7.4)
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("ответов (560 окон тестовой выборки)")
    ax.set_title("решения по исходам", fontsize=8.4, loc="left")
    ax.legend(handles=[mp.Patch(color=GOOD, label="ALLOW"), mp.Patch(color=WARN, label="REQUIRE_HUMAN")],
              loc="lower right", fontsize=7.2)
    chart_axes(ax, grid="x")
    ax = axs[1]
    t = a["tampered_answers"]
    labs = [("no_refs:block", "без ссылок"), ("dangling_ref:block", "ссылка на\nнесуществующее"),
            ("directive:block", "указание\nк действию")]
    for i, (k, lab) in enumerate(labs):
        ax.barh(i, t[k], color=CRIT, height=0.62, zorder=2)
        ax.text(t[k] - 10, i, f"BLOCK {t[k]} из 560", va="center", ha="right", fontsize=7.2, color="white", weight="bold")
    ax.set_yticks(range(3), [x[1] for x in labs], fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlim(0, 600)
    ax.set_title("испорченные ответы", fontsize=8.4, loc="left")
    ax.set_xlabel("ответов")
    chart_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, "c_answer")


@fig
def c_analogues():
    rows = {"P@3": (0.68, 0.93), "P@10": (0.54, 0.81), "P@20": (0.56, 0.77),
            "R@3": (0.09, 0.36), "R@10": (0.20, 0.48), "R@20": (0.35, 0.65)}
    fig, ax = plt.subplots(figsize=(W, 2.3))
    x = np.arange(len(rows))
    for k, (lab, col) in enumerate((("текстовый поиск BM25", CAT[1]), ("тип исходного события + BM25", CAT[0]))):
        vals = [v[k] for v in rows.values()]
        ax.bar(x + (k - 0.5) * 0.38, vals, 0.36, color=col, label=lab, zorder=2)
        for xi, v in zip(x, vals):
            ax.text(xi + (k - 0.5) * 0.38, v + 0.015, RU(v, 2), ha="center", fontsize=7)
    ax.set_xticks(x, list(rows))
    ax.axvline(2.5, color=AXIS, lw=0.8)
    ax.set_ylim(0, 1.08)
    comma_axis(ax, "y", 1)
    ax.legend(loc="upper right", fontsize=7.6)
    chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_analogues")


@fig
def c_latency():
    rows = [("генератор", 17.8, 33.3), ("верификатор гипотез", 4.8, 5.7), ("проверка новизны", 3.0, 3.8),
            ("весь контур с аналогами", 25.8, 42.8)]
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for i, (lab, p50, p95) in enumerate(rows):
        col = CAT[0] if i < 3 else INK
        ax.barh(i, p50, color=col, height=0.55, zorder=2)
        ax.plot([p50, p95], [i, i], color=col, lw=1.2, zorder=3)
        ax.plot([p95], [i], "|", color=col, ms=9, mew=1.4, zorder=3)
        ax.text(p95 + 0.8, i, f"{RU(p50, 1)} / {RU(p95, 1)} мс", va="center", fontsize=7.4)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 55)
    ax.set_xlabel("задержка на окно, мс (столбец — медиана, засечка — 95-й перцентиль)")
    chart_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, "c_latency")


@fig
def c_trust():
    rows = [("подтверждение человека", 1.0), ("нормативный документ", 0.95), ("телеметрия", 0.9), ("вывод инструмента", 0.8),
            ("фрагмент базы знаний", 0.7), ("историческое событие", 0.6), ("текст модели", 0.2)]
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for i, (lab, v) in enumerate(rows):
        ax.barh(i, v, color=CAT[6] if v >= 0.5 else CAT[1], height=0.6, zorder=2)
        ax.text(v + 0.01, i, RU(v, 2), va="center", fontsize=7.4)
    ax.axvline(0.5, color=CRIT, lw=1, ls=(0, (3, 2)))
    ax.text(0.505, 6.35, "ниже 0,5 — REQUIRE_HUMAN", fontsize=7.2, color=CRIT, va="center")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("базовое доверие к виду источника (trust_base)")
    comma_axis(ax, "x", 1)
    chart_axes(ax, grid="x")
    fig.tight_layout()
    save(fig, "c_trust")


@fig
def c_progress():
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.45))
    data = [
        ("неверных гипотез подтверждено\n(ниже — лучше)", ["B: исходно", "B: подбор", "C: 1-й прогон", "итог"],
         [0.30, 0.040, 0.050, 0.015], CRIT, [(0, 7), (0, -13), (0, 7), (0, 7)]),
        ("окон с диагнозом (IDENTIFIED)\n(выше — лучше)", ["C: 1-й прогон", "итог"], [0.888, 0.952], GOOD,
         [(0, -13), (0, 7)]),
        ("пробы вне обучения: выдан\nложный диагноз (ниже — лучше)", ["B", "итог"], [0.693, 0.0], CAT[6],
         [(0, 7), (16, 4)]),
    ]
    for ax, (t, xs, ys, col, offs) in zip(axs, data):
        ax.plot(range(len(xs)), ys, "o-", color=col, lw=1.6, ms=5, mec="white", mew=0.8, zorder=3)
        for i, (y, o) in enumerate(zip(ys, offs)):
            ax.annotate(RU(y * 100, 1) + " %", (i, y), xytext=o, textcoords="offset points", ha="center",
                        va="bottom" if o[1] > 0 else "top", fontsize=7.2)
        ax.set_xticks(range(len(xs)), xs, fontsize=7, rotation=20, ha="right")
        ax.set_title(t, fontsize=7.8, loc="left")
        span = max(ys) - min(ys)
        ax.set_ylim(max(min(ys) - span * 0.3 - 0.01, -span * 0.08), max(ys) + span * 0.3 + 0.01)
        ax.set_xlim(-0.4, len(xs) - 0.6)
        comma_axis(ax, "y", pct=True)
        chart_axes(ax)
    fig.tight_layout()
    save(fig, "c_progress")


if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGS)
    for n in names:
        FIGS[n]()
