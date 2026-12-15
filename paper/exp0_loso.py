#!/usr/bin/env python3
"""Leave-one-scenario-out for all experiment 0 arms (PROTOCOL addendum A3).

    uv run python paper/exp0_loso.py [--data a5|a2]            # run; a5 (A2 + collapsed duplicates) is primary
    uv run python paper/exp0_loso.py [--data a5|a2] --report   # tables + run-level bootstrap

Writes paper/results/loso_a5/ (primary, addendum A5) or paper/results/loso/ (A2 data, sensitivity):
<scenario>.npz|json, meta.json and report.json.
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

OUT = ROOT / "paper/results/loso"
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
B, SEED = 2000, 20261215


def run(data: str, only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    d = exp0.Data(exp0.exclude_a5() if data == "a5" else exp0.EXCLUDE_A2)
    (OUT / "meta.json").write_text(json.dumps({"data": data, **exp0.provenance(d, "paper/exp0_loso.py")}, indent=1))
    dev = [r for v in d.folds.values() for r in v]
    for L in d.classes:
        if only and L not in only:
            continue
        t0 = time.time()
        classes = tuple(c for c in d.classes if c != L)
        fit = [r for j in (2, 3, 4) for r in d.folds[j] if d.scenario[r] != L]
        tune = [r for r in d.folds[1] if d.scenario[r] != L]
        loso = [r for r in dev if d.scenario[r] == L]
        test = [r for r in d.folds[0] if d.scenario[r] != L]
        out, meta = exp0.fit_score(d, fit, tune, {"loso": loso, "test": test}, classes, check=False, tag=f"LOSO {L}")
        meta = {"left_out": L, **meta, "seconds": round(time.time() - t0)}
        np.savez_compressed(OUT / f"{L}.npz", **out)
        (OUT / f"{L}.json").write_text(json.dumps(meta, indent=1, default=str))
        print(f"LOSO {L} done in {meta['seconds']} s", flush=True)


def report():
    d_runs = None
    files = sorted(OUT.glob("*.npz"))
    assert len(files) == 11, f"expected 11 scenarios, found {len(files)}"
    rng = np.random.default_rng(SEED)
    rows, pooled = {}, {a: [] for a in ARMS}
    for f in files:
        L = f.stem
        z = dict(np.load(f))
        ru = z["run_loso"]
        runs = np.unique(ru)
        n = np.bincount(np.searchsorted(runs, ru), minlength=len(runs))
        rows[L] = {"windows": int(len(ru)), "runs": int(len(runs)),
                   "no_event": float((~z["anomaly_loso"]).mean()),
                   "new": float((z["anomaly_loso"] & z["novel_loso"]).mean())}
        for a in ARMS:
            dg = z[f"{a}__0.01__diag_loso"].astype(bool)
            k = np.bincount(np.searchsorted(runs, ru), weights=dg, minlength=len(runs))
            rows[L][a] = float(dg.mean())
            rows[L][f"{a}_test_cov"] = float(z[f"{a}__0.01__diag_test"].mean())
            pooled[a].append((n, k))
    out = {"per_scenario": rows, "pooled": {}}
    for a in ARMS:
        N = np.concatenate([p[0] for p in pooled[a]])
        K = np.concatenate([p[1] for p in pooled[a]])
        # bootstrap runs within each left-out scenario
        groups, start = [], 0
        for p in pooled[a]:
            groups.append(np.arange(start, start + len(p[0])))
            start += len(p[0])
        bs = []
        for _ in range(B):
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
            bs.append(K[idx].sum() / N[idx].sum())
        out["pooled"][a] = {"wrong_share": float(K.sum() / N.sum()),
                            "ci": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                            "mean_over_scenarios": float(np.mean([rows[L][a] for L in rows])),
                            "worst_scenario": max(rows, key=lambda L: rows[L][a]),
                            "worst_share": float(max(rows[L][a] for L in rows)),
                            "test_coverage_mean": float(np.mean([rows[L][f"{a}_test_cov"] for L in rows]))}
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    print("Share of windows of the left-out (unknown) scenario that got a diagnosis (all wrong):")
    print(f"{'arm':10s} {'pooled':>7s} {'95% CI':>16s} {'mean/scen':>9s} {'worst':>16s} {'in-dist cov':>11s}")
    for a in ARMS:
        p = out["pooled"][a]
        print(f"{a:10s} {p['wrong_share']:7.3f} [{p['ci'][0]:.3f}, {p['ci'][1]:.3f}] {p['mean_over_scenarios']:9.3f} "
              f"{p['worst_scenario']:>8s} {p['worst_share']:.3f} {p['test_coverage_mean']:11.3f}")
    print("\nper left-out scenario (share diagnosed = wrong); shared gate/novelty: no-event, new")
    print(f"{'L':6s} {'runs':>4s} {'noev':>5s} {'new':>5s} " + " ".join(f"{a:>9s}" for a in ARMS))
    for L, r in rows.items():
        print(f"{L:6s} {r['runs']:4d} {r['no_event']:5.2f} {r['new']:5.2f} " + " ".join(f"{r[a]:9.3f}" for a in ARMS))
    return d_runs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--data", choices=("a5", "a2"), default="a5")
    a = ap.parse_args()
    OUT = ROOT / ("paper/results/loso_a5" if a.data == "a5" else "paper/results/loso")
    report() if a.report else run(a.data, a.only)
