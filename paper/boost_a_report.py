#!/usr/bin/env python3
"""Report for Boost A (Detected-Onset & Onset-Jitter-Aware Memory on NPPAD & TEP, A19).

    uv run python -I paper/boost_a_report.py

Writes paper/results/boost_a/report.json and prints comparison tables for W, WM_oracle, DOM, OJM,
OJM_ENS, and OJM_GATE across NPPAD (m0..m2 + m1_dd, including LOCA<->LOCAC swap) and TEP (online kp=2 + SP).
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402
from tep_exp import L, N_GRID, STRIDE  # noqa: E402

RES = ROOT / "paper/results/boost_a"
B, SEED = 2000, 20261215
ARMS = ("W", "WM_oracle", "DOM", "OJM", "OJM_ENS", "OJM_GATE")
STARTS = np.arange(0, N_GRID - L + 1, STRIDE)
ENDS = STARTS + L - 1
TIMES = 0.05 * np.arange(1, N_GRID + 1)
POST_W = TIMES[ENDS] > 30.0
N_WIN = len(STARTS)


def report_nppad():
    nd = RES / "nppad"
    if not (nd / "meta.json").exists():
        return None
    meta = json.loads((nd / "meta.json").read_text())
    classes = meta["classes"]
    loca_i, locac_i = classes.index("LOCA"), classes.index("LOCAC")
    parts = [dict(np.load(nd / f"fold{k}.npz")) for k in range(5)]
    offsets, tot_r, rc_l = [], 0, []
    for p in parts:
        offsets.append(tot_r)
        rc_l.append(p["test_run_y"])
        tot_r += len(p["test_run_y"])
    run_cls = np.concatenate(rc_l)
    r0 = np.concatenate([p["m0__run_i"] + offsets[i] for i, p in enumerate(parts)])
    test_runs = np.unique(r0)
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
    Nb = M @ np.bincount(r0, minlength=len(run_cls))[test_runs]

    out = {}
    print("=== BOOST A (NPPAD, causal robust_z detected onset, 1 % target) ===")
    for c in meta["conditions"]:
        y = np.concatenate([p[f"{c}__y"] for p in parts])
        r = np.concatenate([p[f"{c}__run_i"] + offsets[i] for i, p in enumerate(parts)])
        loca_m = (y == loca_i) | (y == locac_i)
        out[c] = {}
        print(f"\n  [{c}]")
        for a in ARMS:
            pred = np.concatenate([p[f"{c}__{a}__pred"] for p in parts])
            for t in ("0.01", "0.001"):
                diag = np.concatenate([p[f"{c}__{a}__{t}__diag"] for p in parts]).astype(bool)
                wr = diag & (pred != y)
                cb = (M @ np.bincount(r, weights=diag, minlength=len(run_cls))[test_runs]) / Nb
                wb = (M @ np.bincount(r, weights=wr, minlength=len(run_cls))[test_runs]) / Nb
                ld = diag & loca_m
                lswap = ld & (((y == loca_i) & (pred == locac_i)) | ((y == locac_i) & (pred == loca_i)))
                out[c][f"{a}|{t}"] = {
                    "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                    "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                    "wrong_of_all": float(wr.sum() / len(y)), "wrong_of_all_ci": ci(wb),
                    "loca_cov": float(ld.sum() / max(loca_m.sum(), 1)),
                    "loca_swap": float(lswap.sum() / max(ld.sum(), 1)),
                }
            e = out[c][f"{a}|0.01"]
            print(f"    {a:10s} | cov {e['coverage']:.3f} [{e['coverage_ci'][0]:.3f},{e['coverage_ci'][1]:.3f}] "
                  f"risk {e['selective_risk']:.4f} | wrong/all {e['wrong_of_all']:.4f} | LOCA cov {e['loca_cov']:.3f} swap {e['loca_swap']:.4f}")
    return out


def report_tep():
    td = RES / "tep"
    if not (td / "meta.json").exists():
        return None
    meta = json.loads((td / "meta.json").read_text())
    run_cls = np.array(meta["run_classes"])
    n_all = len(run_cls)
    parts = [dict(np.load(td / f"fold{k}.npz")) for k in range(5)]
    r_ids = np.concatenate([p["test_run_ids"] for p in parts])
    test_runs = np.unique(r_ids)
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
    n_post_per_run = np.full(len(test_runs), int(POST_W.sum()), dtype=np.float64)
    Nb = M @ n_post_per_run
    n_post_tot = len(r_ids) * int(POST_W.sum())
    n_pre_tot = len(r_ids) * int((~POST_W).sum())
    n_sp = len(meta["sp_runs"])
    n_sp_w = n_sp * N_WIN

    out = {"online": {}, "sp": {}}
    print("\n=== BOOST A (TEP, causal k_persist=2 detected onset + 54 SP runs, 1 % target) ===")
    for a in ARMS:
        for v in ("shared", "own"):
            for t in ("0.01", "0.001"):
                post_d = post_w = pre_d = 0
                run_d = np.zeros(n_all)
                sp_wr_f, sp_rr_f = [], []
                for p in parts:
                    ri_map, ry_map = p["test_run_ids"], p["test_run_y"]
                    ar, aw = p["test__act_r"], p["test__act_w"]
                    diag = p[f"test__{a}__{v}__{t}__diag"].astype(bool)
                    pred = p[f"test__{a}__pred"]
                    is_post = POST_W[aw]
                    dp = diag & is_post
                    wp = dp & (pred != ry_map[ar])
                    post_d += int(dp.sum()); post_w += int(wp.sum()); pre_d += int((diag & ~is_post).sum())
                    if dp.any():
                        np.add.at(run_d, ri_map[ar[dp]], 1)
                    sar = p["sp__act_r"]
                    sdiag = p[f"sp__{a}__{v}__{t}__diag"].astype(bool)
                    sp_wr_f.append(float(sdiag.sum() / max(n_sp_w, 1)))
                    sp_rr_f.append(float(len(np.unique(sar[sdiag])) / max(n_sp, 1)) if len(sar) else 0.0)
                cb = (M @ run_d[test_runs]) / Nb
                out["online"][f"{a}|{v}|{t}"] = {
                    "post_coverage": post_d / n_post_tot, "post_coverage_ci": ci(cb),
                    "post_selective_risk": post_w / max(post_d, 1),
                    "post_wrong_of_all": post_w / n_post_tot,
                    "pre_false_diag_share": pre_d / n_pre_tot,
                }
                out["sp"][f"{a}|{v}|{t}"] = {
                    "window_false_diag": float(np.mean(sp_wr_f)),
                    "run_false_diag": float(np.mean(sp_rr_f)),
                }
        es = out["online"][f"{a}|shared|0.01"]
        eo = out["online"][f"{a}|own|0.01"]
        sp_s = out["sp"][f"{a}|shared|0.01"]
        sp_o = out["sp"][f"{a}|own|0.01"]
        print(f"  {a:10s} | shared: cov {es['post_coverage']:.3f} [{es['post_coverage_ci'][0]:.3f},{es['post_coverage_ci'][1]:.3f}] "
              f"risk {es['post_selective_risk']:.4f} SP_win {sp_s['window_false_diag']:.4f} (runs {sp_s['run_false_diag']:.3f}) | "
              f"own: cov {eo['post_coverage']:.3f} risk {eo['post_selective_risk']:.4f} SP_runs {sp_o['run_false_diag']:.3f}")
    return out


def main():
    rep = {"nppad": report_nppad(), "tep": report_tep()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
