#!/usr/bin/env python3
"""Report for Experiment 3: run-level vs window-level 5-fold split across GBM, 1D-CNN, GRU (PROTOCOL A15).

    uv run python -I paper/exp3_report.py

Reads paper/results/exp3/{run,win}/fold{0..4}.{npz,json}, computes pooled out-of-fold accuracy, macro-F1,
selective coverage/risk at 1 % and 0.1 % (variants 'all' and 'own'), and paired inflation (win - run) with
95 % run-level bootstrap CIs (B = 2000, seed 20261215). Writes paper/results/exp3/report.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402

RES = ROOT / "paper/results/exp3"
B, SEED = 2000, 20261215
ARMS = ("GBM_82_W", "GBM_82_WM", "CNN_82_W", "CNN_82_WM", "GRU_82_W", "GRU_82_WM")
VARIANTS = ("all", "own")
TARGETS = ("0.01", "0.001")


def load_protocol(proto: str):
    d = RES / proto
    meta = json.loads((d / "meta.json").read_text())
    parts = [dict(np.load(d / f"fold{k}.npz")) for k in range(5)]
    jsons = [json.loads((d / f"fold{k}.json").read_text()) for k in range(5)]
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    # Sort by win_idx_test so run and win protocols align window-for-window
    order = np.argsort(c["win_idx_test"])
    c = {k: v[order] for k, v in c.items()}
    return meta, c, jsons


def macro_f1(y: np.ndarray, pred: np.ndarray, K: int) -> float:
    f1s = []
    for c in range(K):
        tp = int(((y == c) & (pred == c)).sum())
        fp = int(((y != c) & (pred == c)).sum())
        fn = int(((y == c) & (pred != c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom else 0.0)
    return float(np.mean(f1s))


def boot_macro_f1(y: np.ndarray, pred: np.ndarray, run_ids: np.ndarray, test_runs: np.ndarray,
                  n_all: int, M: np.ndarray, K: int) -> np.ndarray:
    """Exact run-level bootstrap of macro-F1 via per-run per-class TP, FP, FN counts."""
    f1_sum = np.zeros(M.shape[0], dtype=np.float64)
    for c in range(K):
        tp = np.bincount(run_ids, weights=(y == c) & (pred == c), minlength=n_all)[test_runs]
        fp = np.bincount(run_ids, weights=(y != c) & (pred == c), minlength=n_all)[test_runs]
        fn = np.bincount(run_ids, weights=(y == c) & (pred != c), minlength=n_all)[test_runs]
        TP, FP, FN = M @ tp, M @ fp, M @ fn
        denom = 2 * TP + FP + FN
        f1_sum += np.where(denom > 0, 2 * TP / np.maximum(denom, 1), 0.0)
    return f1_sum / K


def main():
    meta_r, cr, jr = load_protocol("run")
    meta_w, cw, jw = load_protocol("win")
    assert np.array_equal(cr["win_idx_test"], cw["win_idx_test"]), "protocols evaluated on different windows"
    assert np.array_equal(cr["y_test"], cw["y_test"]), "labels differ between protocols"
    assert np.array_equal(cr["run_test"], cw["run_test"]), "run IDs differ between protocols"

    y = cr["y_test"]
    runs = cr["run_test"]
    K = len(meta_r["classes"])
    run_sc = np.array(meta_r["run_scenarios"])
    test_runs = np.unique(runs)
    n_all = len(run_sc)
    M = bootstrap_index(test_runs, run_sc, np.random.default_rng(SEED))
    n_win_per_run = np.bincount(runs, minlength=n_all)[test_runs]
    Nb = M @ n_win_per_run

    out = {
        "n_windows": int(len(y)), "n_runs": int(len(test_runs)), "B": B,
        "shared_fit_test_runs_per_fold": {
            "run": [j["shared_fit_test_runs"] for j in jr],
            "win": [j["shared_fit_test_runs"] for j in jw],
        },
        "arms": {},
    }

    print(f"Experiment 3 (NPPAD A5, {len(y)} windows, {len(test_runs)} runs, B={B})")
    print(f"Shared fit/test runs per fold: run={out['shared_fit_test_runs_per_fold']['run']}, "
          f"win={out['shared_fit_test_runs_per_fold']['win']}\n")

    print("=== PLAIN CLOSED-SET CLASSIFICATION (accuracy & macro-F1) ===")
    for arm in ARMS:
        pr_r, pr_w = cr[f"{arm}__pred_test"], cw[f"{arm}__pred_test"]
        acc_r = float((pr_r == y).mean())
        acc_w = float((pr_w == y).mean())
        cr_r = np.bincount(runs, weights=(pr_r == y), minlength=n_all)[test_runs]
        cr_w = np.bincount(runs, weights=(pr_w == y), minlength=n_all)[test_runs]
        ab_r, ab_w = (M @ cr_r) / Nb, (M @ cr_w) / Nb
        f1_r, f1_w = macro_f1(y, pr_r, K), macro_f1(y, pr_w, K)
        fb_r = boot_macro_f1(y, pr_r, runs, test_runs, n_all, M, K)
        fb_w = boot_macro_f1(y, pr_w, runs, test_runs, n_all, M, K)
        entry = {
            "accuracy": {
                "run": acc_r, "run_ci": ci(ab_r),
                "win": acc_w, "win_ci": ci(ab_w),
                "diff_win_minus_run": acc_w - acc_r, "diff_ci": ci(ab_w - ab_r),
            },
            "macro_f1": {
                "run": f1_r, "run_ci": ci(fb_r),
                "win": f1_w, "win_ci": ci(fb_w),
                "diff_win_minus_run": f1_w - f1_r, "diff_ci": ci(fb_w - fb_r),
            },
            "selective": {},
        }
        print(f"  {arm:10s} | acc: run {acc_r:.4f} -> win {acc_w:.4f} ({100*(acc_w-acc_r):+.2f} pp "
              f"[{100*entry['accuracy']['diff_ci'][0]:+.2f}, {100*entry['accuracy']['diff_ci'][1]:+.2f}]) "
              f"| macro-F1: run {f1_r:.4f} -> win {f1_w:.4f} ({100*(f1_w-f1_r):+.2f} pp)")
        for v in VARIANTS:
            for t in TARGETS:
                dr = cr[f"{arm}__{v}__{t}__diag_test"].astype(bool)
                dw = cw[f"{arm}__{v}__{t}__diag_test"].astype(bool)
                wr = dr & (pr_r != y)
                ww = dw & (pr_w != y)
                cov_r, cov_w = float(dr.mean()), float(dw.mean())
                rk_r = float(wr.sum() / dr.sum()) if dr.sum() else 0.0
                rk_w = float(ww.sum() / dw.sum()) if dw.sum() else 0.0
                cb_r = (M @ np.bincount(runs, weights=dr, minlength=n_all)[test_runs]) / Nb
                cb_w = (M @ np.bincount(runs, weights=dw, minlength=n_all)[test_runs]) / Nb
                entry["selective"][f"{v}|{t}"] = {
                    "run_cov": cov_r, "run_cov_ci": ci(cb_r), "run_risk": rk_r,
                    "win_cov": cov_w, "win_cov_ci": ci(cb_w), "win_risk": rk_w,
                    "cov_diff_win_minus_run": cov_w - cov_r, "cov_diff_ci": ci(cb_w - cb_r),
                }
        out["arms"][arm] = entry

    for v in VARIANTS:
        for t in TARGETS:
            print(f"\n=== SELECTIVE COVERAGE (variant={v}, target risk <= {float(t):.1%}) ===")
            for arm in ARMS:
                s = out["arms"][arm]["selective"][f"{v}|{t}"]
                print(f"  {arm:10s} | run cov {s['run_cov']:.3f} (risk {s['run_risk']:.4f}) -> "
                      f"win cov {s['win_cov']:.3f} (risk {s['win_risk']:.4f}) | "
                      f"diff {100*s['cov_diff_win_minus_run']:+.1f} pp "
                      f"[{100*s['cov_diff_ci'][0]:+.1f}, {100*s['cov_diff_ci'][1]:+.1f}]")

    (RES / "report.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
