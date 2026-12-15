#!/usr/bin/env python3
"""Experiment 1: severity interpolation (P1) and extrapolation (P2), PROTOCOL section 4 + addendum A4.

    uv run python paper/exp1_severity.py [--data a5|a2]            # run P1 and P2; a5 is primary (addendum A5)
    uv run python paper/exp1_severity.py [--data a5|a2] --report   # tables vs matched control (exp0_a5; exp0_a2 for --data a2)

Writes paper/results/exp1_a5/ (primary) or paper/results/exp1/ (A2 data, sensitivity).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import exp0  # noqa: E402

OUT = ROOT / "paper/results/exp1"
CONTROL = ROOT / "paper/results/exp0_a2"
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
B, SEED = 2000, 20261215


def percentiles(d: exp0.Data) -> dict[str, float]:
    labels = json.loads((d.ds.directory / "labels.json").read_text())
    pct = {}
    for sc in d.classes:
        runs = sorted((r for r, v in labels.items() if v["scenario"] == sc), key=lambda r: abs(labels[r]["severity"]))
        for i, r in enumerate(runs):
            pct[r] = 100.0 * i / (len(runs) - 1)
    return pct


def designs(d: exp0.Data):
    pct = percentiles(d)
    dev = {j: d.folds[j] for j in range(5)}
    band = lambda r: 40 <= pct[r] <= 60  # noqa: E731
    p1 = {"test": [r for j in range(5) for r in dev[j] if band(r)],
          "fit": [r for j in (0, 2, 3, 4) for r in dev[j] if not band(r)],
          "tune": [r for r in dev[1] if not band(r)]}
    p2 = {"test": [r for j in range(5) for r in dev[j] if pct[r] > 70],
          "fit": [r for j in (0, 2, 3, 4) for r in dev[j] if pct[r] <= 60],
          "tune": [r for r in dev[1] if pct[r] <= 60]}
    return {"P1": p1, "P2": p2}, pct


def run(data: str):
    OUT.mkdir(parents=True, exist_ok=True)
    d = exp0.Data(exp0.exclude_a5() if data == "a5" else exp0.EXCLUDE_A2)
    (OUT / "meta.json").write_text(json.dumps({"data": data, **exp0.provenance(d, "paper/exp1_severity.py")},
                                              indent=1))
    des, pct = designs(d)
    for name, ds in des.items():
        t0 = time.time()
        out, meta = exp0.fit_score(d, ds["fit"], ds["tune"], {"test": ds["test"]}, d.classes, check=False, tag=name)
        meta = {"design": name, **meta, "runs": d.runs, "seconds": round(time.time() - t0)}
        np.savez_compressed(OUT / f"{name}.npz", **out)
        (OUT / f"{name}.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"{name} done in {meta['seconds']} s ({len(ds['fit'])} fit / {len(ds['tune'])} tune / "
              f"{len(ds['test'])} test runs)", flush=True)


def summarise(y, run_ids, run_sc, anomaly, novel, diag, wrong, rng):
    """Point estimates and run-level bootstrap (within scenario) for one arm."""
    runs, inv = np.unique(run_ids, return_inverse=True)
    n = np.bincount(inv)
    dsum = np.bincount(inv, weights=diag)
    wsum = np.bincount(inv, weights=diag & wrong)
    groups = {}
    for i, r in enumerate(runs):
        groups.setdefault(run_sc[r], []).append(i)
    idx_b = [np.concatenate([np.array(g)[rng.integers(0, len(g), len(g))] for g in groups.values()]) for _ in range(B)]
    cov_b = [dsum[i].sum() / n[i].sum() for i in idx_b]
    woa_b = [wsum[i].sum() / n[i].sum() for i in idx_b]
    return {"coverage": float(dsum.sum() / n.sum()), "coverage_ci": [float(np.percentile(cov_b, q)) for q in (2.5, 97.5)],
            "selective_risk": float(wsum.sum() / max(dsum.sum(), 1)),
            "wrong_of_all": float(wsum.sum() / n.sum()), "wrong_of_all_ci": [float(np.percentile(woa_b, q)) for q in (2.5, 97.5)],
            "no_event": float((~anomaly).mean()), "new": float((anomaly & novel).mean()),
            "abstained": float((anomaly & ~novel & ~diag).mean()), "runs_with_wrong": int((wsum > 0).sum()),
            "windows": int(n.sum()), "runs": int(len(runs))}


def report():
    meta0 = json.loads((CONTROL / "meta.json").read_text())
    ctrl = [dict(np.load(CONTROL / f"fold{k}.npz")) for k in range(5)]
    cat = {k: np.concatenate([c[k] for c in ctrl]) for k in ctrl[0]}
    ctrl_ids = np.array(meta0["runs"])[cat["run_test"]]
    run_sc_of = dict(zip(meta0["runs"], meta0["run_scenarios"]))
    res = {}
    for name in ("P1", "P2"):
        z = dict(np.load(OUT / f"{name}.npz"))
        m = json.loads((OUT / f"{name}.json").read_text())
        ids = np.array(m["runs"])[z["run_test"]]
        sel = np.isin(ctrl_ids, np.unique(ids))  # matched control: the same runs, scored out-of-fold in experiment 0
        res[name] = {}
        for tgt in ("0.01", "0.001"):
            for arm in ARMS:
                key = f"{arm}__pred_test" if arm.startswith("GBM") else f"{arm}__{tgt}__pred_test"
                for label, src, idv, mask in (("exp", z, ids, slice(None)), ("ctrl", cat, ctrl_ids, sel)):
                    rng = np.random.default_rng(SEED)
                    y = src["y_test"][mask]
                    s = summarise(y, idv[mask] if label == "ctrl" else idv,
                                  run_sc_of, src["anomaly_test"][mask], src["novel_test"][mask],
                                  src[f"{arm}__{tgt}__diag_test"][mask].astype(bool), src[key][mask] != y, rng)
                    res[name].setdefault(tgt, {}).setdefault(arm, {})[label] = s
    (OUT / "report.json").write_text(json.dumps(res, indent=1))
    for name, title in (("P1", "P1: middle severity band (40-60th pct) held out of training"),
                        ("P2", "P2: train on severity <= 60th pct, test on > 70th")):
        r0 = res[name]["0.01"]["GBM_82_WM"]
        print(f"\n{title}  [{r0['exp']['runs']} runs, {r0['exp']['windows']} windows]; operating point risk <= 1 %")
        print(f"{'arm':10s} | {'coverage':>8s} {'ctrl':>6s} | {'wrong/all':>9s} {'95% CI':>16s} {'ctrl':>7s} | "
              f"{'no ev':>5s} {'new':>5s} {'abst':>5s} | runs w/ err")
        for arm in ARMS:
            e, c = res[name]["0.01"][arm]["exp"], res[name]["0.01"][arm]["ctrl"]
            print(f"{arm:10s} | {e['coverage']:8.3f} {c['coverage']:6.3f} | {e['wrong_of_all']:9.4f} "
                  f"[{e['wrong_of_all_ci'][0]:.4f}, {e['wrong_of_all_ci'][1]:.4f}] {c['wrong_of_all']:7.4f} | "
                  f"{e['no_event']:5.3f} {e['new']:5.3f} {e['abstained']:5.3f} | {e['runs_with_wrong']}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--data", choices=("a5", "a2"), default="a5")
    a = ap.parse_args()
    OUT = ROOT / ("paper/results/exp1_a5" if a.data == "a5" else "paper/results/exp1")
    CONTROL = ROOT / ("paper/results/exp0_a5" if a.data == "a5" else "paper/results/exp0_a2")  # A5 item 4
    report() if a.report else run(a.data)
