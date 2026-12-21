#!/usr/bin/env python3
"""Report for Tennessee Eastman Phase 2 (PROTOCOL addendum A16):
  - online causal onset detection (delay, false alarms, downstream coverage/risk) + all_WM_smooth check;
  - setpoint-change false alarms (gate and classifiers);
  - magnitude interpolation (M1) and extrapolation (M2) vs Phase 1 matched control;
  - 1D-CNN vs Phase 1 GBM (all_W and all_WM).

    uv run python -I paper/tep_phase2_report.py

Writes paper/results/tep_phase2/report.json.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402
from tep_exp import CLASSES, L, N_GRID, STRIDE  # noqa: E402

RES = ROOT / "paper/results/tep_phase2"
P1 = ROOT / "paper/results/tep/indist"
B, SEED = 2000, 20261215
STARTS = np.arange(0, N_GRID - L + 1, STRIDE)
ENDS = STARTS + L - 1
TIMES = 0.05 * np.arange(1, N_GRID + 1)
POST_W = TIMES[ENDS] > 30.0   # (199,) bool; 140 True, 59 False
N_WIN = len(STARTS)


def report_onset_sp():
    od = RES / "onset"
    if not (od / "meta.json").exists():
        return None
    meta = json.loads((od / "meta.json").read_text())
    run_cls = np.array(meta["run_classes"])
    n_all = len(run_cls)
    parts = [dict(np.load(od / f"fold{k}.npz")) for k in range(5)]

    # 1. Onset-given comparison: all_W vs all_WM vs all_WM_smooth
    y_te = np.concatenate([p["y_test"] for p in parts])
    r_te = np.concatenate([p["run_test"] for p in parts])
    test_runs = np.unique(r_te)
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
    Nb = M @ np.bincount(r_te, minlength=n_all)[test_runs]
    given = {}
    print("=== TEP PHASE 2.1: ONSET-GIVEN SMOOTHED MEMORY CHECK (shared, 1 % & 0.1 %) ===")
    for cell in ("all_W", "all_WM", "all_WM_smooth"):
        pred = np.concatenate([p[f"given_{cell}__pred_test"] for p in parts])
        for v in ("shared", "own"):
            for t in ("0.01", "0.001"):
                diag = np.concatenate([p[f"given_{cell}__{v}__{t}__diag_test"] for p in parts]).astype(bool)
                wr = diag & (pred != y_te)
                cb = (M @ np.bincount(r_te, weights=diag, minlength=n_all)[test_runs]) / Nb
                given[f"{cell}|{v}|{t}"] = {
                    "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                    "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                    "wrong_of_all": float(wr.sum() / len(y_te)),
                }
        g = given[f"{cell}|shared|0.01"]
        g01 = given[f"{cell}|shared|0.001"]
        print(f"  {cell:15s} | 1% cov {g['coverage']:.3f} [{g['coverage_ci'][0]:.3f},{g['coverage_ci'][1]:.3f}] "
              f"risk {g['selective_risk']:.4f} | 0.1% cov {g01['coverage']:.3f} risk {g01['selective_risk']:.4f}")

    # 2. Online causal onset detection metrics + downstream diagnosis
    online = {}
    print("\n=== TEP PHASE 2.2: ONLINE CAUSAL ONSET DETECTION (2,220 fault runs) ===")
    for kp in (1, 2):
        w_hats = np.concatenate([p[f"test__kp{kp}__w_hat"] for p in parts])
        r_ids = np.concatenate([p["test_run_ids"] for p in parts])
        r_y = np.concatenate([p["test_run_y"] for p in parts])
        # Detection time = time at the end of detected window w_hat (when detection becomes available causally)
        detected = w_hats >= 0
        det_t = np.where(detected, TIMES[ENDS[np.maximum(w_hats, 0)]], np.nan)
        false_pre = detected & (det_t <= 30.0)
        true_post = detected & (det_t > 30.0)
        delays = det_t[true_post] - 30.0
        missed = ~detected

        # Normal-operation 100 h runs (averaged across 5 folds)
        norm_fa_runs = [float((p[f"norm__kp{kp}__w_hat"] >= 0).mean()) for p in parts]
        norm_fa_wins = [float(p["norm__gate_anom"].mean()) for p in parts]

        # Downstream diagnosis on post-activation windows and false diagnoses on pre-activation windows
        n_post_tot = len(r_ids) * int(POST_W.sum())
        n_pre_tot = len(r_ids) * int((~POST_W).sum())
        down = {}
        for cell in ("all_W", "all_WM", "all_WM_smooth"):
            for v in ("shared", "own"):
                for t in ("0.01", "0.001"):
                    post_d = post_w = pre_d = 0
                    run_d = np.zeros(n_all)
                    run_w = np.zeros(n_all)
                    for p in parts:
                        ri_map = p["test_run_ids"]
                        ry_map = p["test_run_y"]
                        ar = p[f"test__kp{kp}__act_r"]
                        aw = p[f"test__kp{kp}__act_w"]
                        if len(ar) == 0:
                            continue
                        diag = p[f"test__kp{kp}__{cell}__{v}__{t}__diag"].astype(bool)
                        pred = p[f"test__kp{kp}__{cell}__pred"]
                        is_post = POST_W[aw]
                        is_wrong = pred != ry_map[ar]
                        dp = diag & is_post
                        wp = dp & is_wrong
                        post_d += int(dp.sum())
                        post_w += int(wp.sum())
                        pre_d += int((diag & ~is_post).sum())
                        if dp.any():
                            np.add.at(run_d, ri_map[ar[dp]], 1)
                        if wp.any():
                            np.add.at(run_w, ri_map[ar[wp]], 1)
                    cb = (M @ run_d[test_runs]) / Nb
                    down[f"{cell}|{v}|{t}"] = {
                        "post_coverage": post_d / n_post_tot, "post_coverage_ci": ci(cb),
                        "post_selective_risk": post_w / max(post_d, 1),
                        "post_wrong_of_all": post_w / n_post_tot,
                        "pre_false_diag_share": pre_d / n_pre_tot,
                    }
        online[f"kp{kp}"] = {
            "pre_onset_false_alarm_runs": float(false_pre.mean()),
            "post_onset_detected_runs": float(true_post.mean()),
            "missed_runs": float(missed.mean()),
            "delay_hours_median": float(np.median(delays)) if len(delays) else None,
            "delay_hours_iqr": [float(np.percentile(delays, 25)), float(np.percentile(delays, 75))] if len(delays) else None,
            "delay_hours_p90": float(np.percentile(delays, 90)) if len(delays) else None,
            "normal_100h_runs_any_trigger": float(np.mean(norm_fa_runs)),
            "normal_100h_window_gate_rate": float(np.mean(norm_fa_wins)),
            "downstream": down,
        }
        o = online[f"kp{kp}"]
        print(f"  k_persist={kp}: false-onset runs {o['pre_onset_false_alarm_runs']:.3f}, "
              f"post-detected {o['post_onset_detected_runs']:.3f}, missed {o['missed_runs']:.3f}, "
              f"median delay {o['delay_hours_median']:.2f} h (IQR {o['delay_hours_iqr'][0]:.2f}-{o['delay_hours_iqr'][1]:.2f} h), "
              f"100h normal runs triggered {o['normal_100h_runs_any_trigger']:.2f}")
        for cell in ("all_W", "all_WM", "all_WM_smooth"):
            for v in ("shared", "own"):
                d1 = down[f"{cell}|{v}|0.01"]
                print(f"    {cell:15s} ({v:6s}, 1%): post cov {d1['post_coverage']:.3f} "
                      f"[{d1['post_coverage_ci'][0]:.3f},{d1['post_coverage_ci'][1]:.3f}] "
                      f"risk {d1['post_selective_risk']:.4f} | pre false-diag {d1['pre_false_diag_share']:.5f}")

    # 3. Setpoint-change false alarms (54 runs x 199 windows, averaged across 5 folds)
    sp = {}
    if meta.get("sp_runs"):
        n_sp = len(meta["sp_runs"])
        n_sp_w = n_sp * N_WIN
        print(f"\n=== TEP PHASE 2.3: SETPOINT-CHANGE TRANSIENT FALSE ALARMS ({n_sp} runs, {n_sp_w} windows, mean over 5 folds) ===")
        gate_win = float(np.mean([p["sp__gate_anom"].mean() for p in parts]))
        gate_run = float(np.mean([p["sp__gate_anom"].any(1).mean() for p in parts]))
        sp["gate"] = {"window_rate": gate_win, "run_rate": gate_run}
        print(f"  Gate flagged: {gate_win:.3f} of windows, {gate_run:.3f} of runs")
        for kp in (1, 2):
            sp[f"kp{kp}"] = {}
            for cell in ("all_W", "all_WM", "all_WM_smooth"):
                for v in ("shared", "own"):
                    for t in ("0.01", "0.001"):
                        wr_f, rr_f = [], []
                        for p in parts:
                            ar = p[f"sp__kp{kp}__act_r"]
                            if len(ar) == 0:
                                wr_f.append(0.0); rr_f.append(0.0)
                                continue
                            diag = p[f"sp__kp{kp}__{cell}__{v}__{t}__diag"].astype(bool)
                            wr_f.append(float(diag.sum() / n_sp_w))
                            rr_f.append(float(len(np.unique(ar[diag])) / n_sp))
                        sp[f"kp{kp}"][f"{cell}|{v}|{t}"] = {
                            "window_false_diag": float(np.mean(wr_f)),
                            "run_false_diag": float(np.mean(rr_f)),
                        }
            for cell in ("all_W", "all_WM", "all_WM_smooth"):
                s_sh = sp[f"kp{kp}"][f"{cell}|shared|0.01"]
                s_ow = sp[f"kp{kp}"][f"{cell}|own|0.01"]
                print(f"  kp={kp} {cell:15s} (1%): shared win {s_sh['window_false_diag']:.4f} (runs {s_sh['run_false_diag']:.3f}) | "
                      f"own win {s_ow['window_false_diag']:.4f} (runs {s_ow['run_false_diag']:.3f})")
    return {"given": given, "online": online, "sp": sp}


def report_mag():
    md = RES / "mag"
    if not (md / "meta.json").exists():
        return None
    meta = json.loads((md / "meta.json").read_text())
    run_cls = np.array(meta["run_classes"])
    n_all = len(run_cls)
    # Load Phase 1 indist as matched control
    p1_meta = json.loads((P1 / "meta.json").read_text())
    p1_parts = [dict(np.load(P1 / f"fold{k}.npz")) for k in range(5)]
    p1 = {k: np.concatenate([p[k] for p in p1_parts]) for k in p1_parts[0] if k.endswith("_test")}
    p1_run_names = np.array(p1_meta["runs"])[p1["run_test"]]
    p1_y = p1["y_test"]

    out = {}
    print("\n=== TEP PHASE 2.4: MAGNITUDE INTERPOLATION (M1: 50% held out) & EXTRAPOLATION (M2: 25+50% -> 100%) ===")
    for name in ("M1", "M2"):
        if not (md / f"{name}.npz").exists():
            continue
        z = dict(np.load(md / f"{name}.npz"))
        j = json.loads((md / f"{name}.json").read_text())
        y = z["y_test"]
        r = z["run_test"]
        r_names = np.array(meta["runs"])[r]
        sel = np.isin(p1_run_names, np.unique(r_names))
        test_runs = np.unique(r)
        M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
        Nb = M @ np.bincount(r, minlength=n_all)[test_runs]
        out[name] = {"n_test_runs": int(len(test_runs)), "n_test_windows": int(len(y)),
                     "no_event": float((~z["anomaly_test"].astype(bool)).mean()),
                     "new": float((z["anomaly_test"].astype(bool) & z["novel_test"].astype(bool)).mean()),
                     "arms": {}}
        print(f"\n  {name} [{len(test_runs)} runs, {len(y)} win] | gate missed={out[name]['no_event']:.3f}, novel={out[name]['new']:.3f}")
        for arm in ("MSP_all_W", "MSP_all_WM", "ENERGY_all_W", "ENERGY_all_WM", "CONF_all_W", "CONF_all_WM"):
            for v in ("shared", "own"):
                for t in ("0.01", "0.001"):
                    diag = z[f"{arm}__{v}__{t}__diag_test"].astype(bool)
                    pk = f"{arm}__{v}__{t}__pred_test" if arm.startswith("CONF") else f"{arm}__pred_test"
                    wr = diag & (z[pk] != y)
                    cb = (M @ np.bincount(r, weights=diag, minlength=n_all)[test_runs]) / Nb
                    wb = (M @ np.bincount(r, weights=wr, minlength=n_all)[test_runs]) / Nb
                    # Matched control from Phase 1
                    c_diag = p1[f"{arm}__{v}__{t}__diag_test"][sel].astype(bool)
                    c_pk = f"{arm}__{v}__{t}__pred_test" if arm.startswith("CONF") else f"{arm}__pred_test"
                    c_wr = c_diag & (p1[c_pk][sel] != p1_y[sel])
                    out[name]["arms"][f"{arm}|{v}|{t}"] = {
                        "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                        "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                        "wrong_of_all": float(wr.sum() / len(y)), "wrong_of_all_ci": ci(wb),
                        "ctrl_coverage": float(c_diag.mean()),
                        "ctrl_selective_risk": float(c_wr.sum() / max(c_diag.sum(), 1)),
                        "ctrl_wrong_of_all": float(c_wr.sum() / sel.sum()),
                    }
            e = out[name]["arms"][f"{arm}|shared|0.01"]
            print(f"    {arm:14s} (shared 1%): cov {e['coverage']:.3f} (ctrl {e['ctrl_coverage']:.3f}) | "
                  f"risk {e['selective_risk']:.4f} (ctrl {e['ctrl_selective_risk']:.4f}) | "
                  f"wrong/all {e['wrong_of_all']:.4f} (ctrl {e['ctrl_wrong_of_all']:.4f})")
    return out


def report_cnn():
    cd = RES / "cnn"
    if not (cd / "meta.json").exists():
        return None
    meta = json.loads((cd / "meta.json").read_text())
    run_cls = np.array(meta["run_classes"])
    n_all = len(run_cls)
    parts = [dict(np.load(cd / f"fold{k}.npz")) for k in range(5)]
    y = np.concatenate([p["y_test"] for p in parts])
    r = np.concatenate([p["run_test"] for p in parts])
    anom = np.concatenate([p["anomaly_test"] for p in parts]).astype(bool)
    nov = np.concatenate([p["novel_test"] for p in parts]).astype(bool)
    elig = anom & ~nov
    test_runs = np.unique(r)
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
    Nb = M @ np.bincount(r, minlength=n_all)[test_runs]
    out = {}
    print("\n=== TEP PHASE 2.5: 1D-CNN IN DISTRIBUTION (5 folds, seed 42) ===")
    for cell in ("all_W", "all_WM"):
        name = f"CNN_{cell}"
        pred = np.concatenate([p[f"{name}__pred_test"] for p in parts])
        acc_anom = float((pred[anom] == y[anom]).mean())
        acc_elig = float((pred[elig] == y[elig]).mean())
        out[name] = {"acc_given_gate": acc_anom, "acc_given_elig": acc_elig}
        for v in ("shared", "own"):
            for t in ("0.01", "0.001"):
                diag = np.concatenate([p[f"{name}__{v}__{t}__diag_test"] for p in parts]).astype(bool)
                wr = diag & (pred != y)
                cb = (M @ np.bincount(r, weights=diag, minlength=n_all)[test_runs]) / Nb
                out[name][f"{v}|{t}"] = {
                    "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                    "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                    "wrong_of_all": float(wr.sum() / len(y)),
                }
        s1 = out[name]["shared|0.01"]
        s01 = out[name]["shared|0.001"]
        print(f"  {name:12s} | acc|elig {acc_elig:.3f} | shared 1% cov {s1['coverage']:.3f} "
              f"[{s1['coverage_ci'][0]:.3f},{s1['coverage_ci'][1]:.3f}] risk {s1['selective_risk']:.4f} | "
              f"0.1% cov {s01['coverage']:.3f} risk {s01['selective_risk']:.4f}")
    return out


def main():
    rep = {"onset_sp": report_onset_sp(), "mag": report_mag(), "cnn": report_cnn()}
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
