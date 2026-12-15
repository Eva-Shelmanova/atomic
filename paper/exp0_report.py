#!/usr/bin/env python3
"""Experiment 0 report: pooled out-of-fold results, run-level bootstrap, decision rule.

    uv run python paper/exp0_report.py

Reads paper/results/exp0/fold*.npz; writes paper/results/exp0/report.json and prints tables.
Decision rule as fixed in PROTOCOL.md section 3 (thesis system T vs GBM_82_WM).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "paper/results/exp0"
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
TARGETS = ("0.01", "0.001")
B, SEED = 2000, 20261215


def load():
    meta = json.loads((RES / "meta.json").read_text())
    folds = sorted(RES.glob("fold*.npz"))
    assert len(folds) == 5, f"expected 5 folds, found {len(folds)}"
    parts = [dict(np.load(f)) for f in folds]
    cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return meta, cat


def per_run(run_idx, diag, wrong, n_runs):
    n = np.bincount(run_idx, minlength=n_runs)
    d = np.bincount(run_idx, weights=diag, minlength=n_runs)
    w = np.bincount(run_idx, weights=diag & wrong, minlength=n_runs)
    return n, d, w


def bootstrap_index(run_ids, run_sc, rng):
    """Resample runs within scenario; returns (B, n_runs) multiplicity matrix over run_ids."""
    groups = {}
    for i, r in enumerate(run_ids):
        groups.setdefault(run_sc[r], []).append(i)
    M = np.zeros((B, len(run_ids)), dtype=np.int32)
    for idx in groups.values():
        idx = np.array(idx)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            np.add.at(M[b], idx[draws[b]], 1)
    return M


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="paper/results/exp0")
    global RES
    RES = ROOT / ap.parse_args().res
    meta, c = load()
    run_sc = np.array(meta["run_scenarios"])
    n_all = len(meta["runs"])
    test_runs = np.unique(c["run_test"])
    y = c["y_test"]
    rng = np.random.default_rng(SEED)
    M = bootstrap_index(test_runs, run_sc, rng)  # (B, R_test)

    report = {"n_test_windows": int(len(y)), "n_test_runs": int(len(test_runs)), "B": B, "arms": {}}
    stats = {}
    for arm in ARMS:
        report["arms"][arm] = {}
        for t in TARGETS:
            diag = c[f"{arm}__{t}__diag_test"].astype(bool)
            pred = c[f"{arm}__{t}__pred_test"] if f"{arm}__{t}__pred_test" in c else c[f"{arm}__pred_test"]
            wrong = pred != y
            n, d, w = (v[test_runs] for v in per_run(c["run_test"], diag, wrong, n_all))
            Nb, Db, Wb = M @ n, M @ d, M @ w
            cov_b, risk_b, wall_b = Db / Nb, np.where(Db > 0, Wb / np.maximum(Db, 1), 0), Wb / Nb
            stats[(arm, t)] = cov_b
            report["arms"][arm][t] = {
                "coverage": float(d.sum() / n.sum()), "coverage_ci": ci(cov_b),
                "selective_risk": float(w.sum() / max(d.sum(), 1)), "selective_risk_ci": ci(risk_b),
                "wrong_of_all": float(w.sum() / n.sum()), "wrong_of_all_ci": ci(wall_b),
                "wrong_windows": int(w.sum()), "runs_with_wrong": int((w > 0).sum()),
            }

    # decision rule (PROTOCOL section 3), primary point
    diff = stats[("T", "0.01")] - stats[("GBM_82_WM", "0.01")]
    point = report["arms"]["T"]["0.01"]["coverage"] - report["arms"]["GBM_82_WM"]["0.01"]["coverage"]
    lo, hi = ci(diff)
    if lo > 0 and point >= 0.02:
        verdict = "baseline clearly worse -> variant B viable"
    elif hi < 0 and -point >= 0.02:
        verdict = "thesis system clearly worse on coverage -> protocol 'otherwise' branch: variant A only"
    else:
        verdict = "neither clearly better on coverage -> decided by probes/LOSO (B reframed or A)"
    report["decision"] = {"coverage_diff_T_minus_GBM82WM": point, "ci": [lo, hi], "verdict": verdict}

    # all paired differences vs T, for the record
    report["paired_vs_T"] = {a: {"diff": report["arms"]["T"]["0.01"]["coverage"] - report["arms"][a]["0.01"]["coverage"],
                                 "ci": ci(stats[("T", "0.01")] - stats[(a, "0.01")])} for a in ARMS if a != "T"}

    # probes: share of windows diagnosed (any diagnosis there is wrong)
    probe_sc = run_sc[c["run_probe"]]
    report["probes"] = {}
    for arm in ARMS:
        diag = c[f"{arm}__0.01__diag_probe"].astype(bool)
        report["probes"][arm] = {s: float(diag[probe_sc == s].mean()) for s in sorted(set(probe_sc))}
        report["probes"][arm]["all"] = float(diag.mean())

    (RES / "report.json").write_text(json.dumps(report, indent=1))
    print(f"{report['n_test_windows']} windows, {report['n_test_runs']} runs (pooled out-of-fold), bootstrap B={B}")
    for t in TARGETS:
        print(f"\noperating point: tuned for selective risk <= {float(t):.1%}")
        print(f"{'arm':10s} {'coverage':>8s} {'95% CI':>17s} {'sel.risk':>9s} {'95% CI':>17s} {'wrong/all':>9s} {'runs w/ err':>11s}")
        for arm in ARMS:
            r = report["arms"][arm][t]
            print(f"{arm:10s} {r['coverage']:8.3f} [{r['coverage_ci'][0]:.3f}, {r['coverage_ci'][1]:.3f}] "
                  f"{r['selective_risk']:9.4f} [{r['selective_risk_ci'][0]:.4f}, {r['selective_risk_ci'][1]:.4f}] "
                  f"{r['wrong_of_all']:9.4f} {r['runs_with_wrong']:11d}")
    print("\npaired coverage difference T - arm (risk <= 1 %):")
    for a, v in report["paired_vs_T"].items():
        print(f"  {a:10s} {v['diff']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]")
    print("\nprobe windows diagnosed (all wrong by construction):")
    for arm in ARMS:
        print(f"  {arm:10s} " + " ".join(f"{k}={v:.3f}" for k, v in report["probes"][arm].items()))
    print("\nDECISION:", report["decision"])


if __name__ == "__main__":
    main()
