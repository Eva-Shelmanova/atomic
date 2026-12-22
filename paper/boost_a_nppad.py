#!/usr/bin/env python3
"""Boost A on NPPAD: Detected-Onset & Onset-Jitter-Aware Memory (DOM, OJM, OJM_ENS, OJM_GATE; A19).

Evaluates fixes for the onset-memory fragility discovered in Experiment 2 across m in {m0, m0.5, m1, m2, m1_dd}
under causal onset detection (robust_z, k_persist=2) on the exact Experiment 2 primary folds (854 runs, 5 folds):
  - W         : window-only baseline (onset-invariant)
  - WM_oracle : smoothed memory trained on oracle true onset, evaluated on detected onset (Exp 2 failure baseline)
  - DOM       : smoothed memory + elapsed-steps tau trained & tuned strictly on causally detected onsets
  - OJM       : DOM augmented with K_jit=3 causal anchors sampled from inner-fold empirical detection-error distribution
  - OJM_ENS   : calibrated probability average 0.5 * (p_OJM + p_W), threshold tuned on detected-onset tuning windows
  - OJM_GATE  : agreement-gated dual head (score = p_OJM if argmax(OJM)==argmax(W) else 0.5 * p_OJM), threshold tuned

    uv run python -I paper/boost_a_nppad.py [--folds 0 1 2 3 4]

Holdout runs are never read. Outputs go to paper/results/boost_a/nppad/.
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
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
import exp2  # noqa: E402
from exp_baselines import TARGETS, pick, sweep  # noqa: E402

from atomic.diagnostics.channels import default_registry  # noqa: E402
from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

OUT = ROOT / "paper/results/boost_a/nppad"
SEED = 42
K_JIT = 3  # extra jittered anchors per fitting run in OJM
COND_SEED = {name: i for i, (name, _, _) in enumerate(exp2.CONDITIONS)}  # A21: stable across processes


def extract_with_tau(
    pref: np.ndarray, t_true: int, t_anchor: int, t_detect: int,
    m_ch: np.ndarray, s_ch: np.ndarray, ch_idx: np.ndarray,
):
    """Returns (Xg, Xon_sm_with_tau, elig, t_since) where tau = (end - t_anchor)/100.0 is strictly causal."""
    Xg, _, Xs, elig, t_since = exp2.trace_window_features(pref, t_true, t_anchor, t_detect, m_ch, s_ch, ch_idx)
    nw = len(Xg)
    if nw == 0:
        return Xg, np.zeros((0, Xs.shape[1] + 1)), elig, t_since
    starts = np.arange(t_true, len(pref) - exp2.L + 1, exp2.STRIDE)
    ends = starts + exp2.L - 1
    if t_anchor >= 0:
        tau = np.where(elig, (ends - t_anchor) / 100.0, np.nan)[:, None]
    else:
        tau = np.full((nw, 1), np.nan)
    return Xg, np.concatenate([Xs, tau], axis=1), elig, t_since


def tune_score(sc_t: np.ndarray, pd_t: np.ndarray, y_t: np.ndarray, ok_t: np.ndarray) -> dict:
    pts = sweep(sc_t, pd_t != y_t, ok_t)
    th = {}
    for tgt in TARGETS:
        (cv, rk, val), feas = pick(pts, tgt)
        th[str(tgt)] = {"threshold": val, "tune_cov": cv, "tune_risk": rk, "feasible": feas}
    return th


def run_fold(fold_k: int, folds, raws, cls_of, classes, channels, a_pct, is_rad):
    reg = default_registry()
    obs_names = set(reg.observable())
    fit_runs = [r for j in range(5) if j not in (fold_k, (fold_k + 1) % 5) for r in folds[j]]
    tune_runs = list(folds[(fold_k + 1) % 5])
    test_runs = list(folds[fold_k])
    cls_i = {c: i for i, c in enumerate(classes)}

    span = exp2.compute_span(raws, fit_runs, len(channels))
    fit_cat = np.concatenate([raws[r] for r in fit_runs], axis=0)
    m_ch, s_ch = fit_cat.mean(0), fit_cat.std(0)
    active = np.array([c in obs_names for c in channels], dtype=bool) & (s_ch > 1e-6)
    ch_idx = np.flatnonzero(active)
    mon_idx = np.flatnonzero(active & ~np.array([c in exp2.ARTEFACT7 for c in channels], dtype=bool))

    out_arrays = {"test_run_y": np.array([cls_i[cls_of[r]] for r in test_runs], dtype=np.int16)}
    log_dict = {"fold": fold_k, "test_runs": test_runs, "conditions": {}}

    for cname, mv, dd in exp2.CONDITIONS:
        tc = time.time()
        def make_prefs(rlist):
            return [(r, exp2.corrupt_trace(raws[r], exp2.prefix_length(r), span, a_pct, is_rad, mv, dd,
                                           f"exp2-{cname}-{r}"), exp2.prefix_length(r)) for r in rlist]

        fit_p = make_prefs(fit_runs)
        tune_p = make_prefs(tune_runs)
        test_p = make_prefs(test_runs)

        # Fit causal robust_z detector strictly on inner fitting+tuning prefixes (identical to exp2.py)
        sigma, thr_z = exp2.fit_robust_detector([(p, Lr) for _, p, Lr in fit_p], [(p, Lr) for _, p, Lr in tune_p],
                                                mon_idx, span, a_pct, mv)

        def detect_all(plist):
            tds, tas = [], []
            for _, p, _ in plist:
                sc = exp2.robust_z_scores(p, mon_idx, sigma)
                d, a = exp2.detect_from_scores(sc, thr_z, k_persist=2)
                tds.append(d); tas.append(a)
            return np.array(tds, dtype=np.int32), np.array(tas, dtype=np.int32)

        td_f, ta_f = detect_all(fit_p)
        td_t, ta_t = detect_all(tune_p)
        td_e, ta_e = detect_all(test_p)

        # Stack helper for oracle or detected anchors
        def stack(plist, tds, tas, use_oracle: bool = False):
            Xg_l, Xst_l, el_l, y_l, ri_l, ts_l = [], [], [], [], [], []
            for i, (r, p, Lr) in enumerate(plist):
                td_i = Lr if use_oracle else int(tds[i])
                ta_i = Lr if use_oracle else int(tas[i])
                xg, xst, el, ts = extract_with_tau(p, Lr, ta_i, td_i, m_ch, s_ch, ch_idx)
                Xg_l.append(xg); Xst_l.append(xst); el_l.append(el)
                y_l.append(np.full(len(xg), cls_i[cls_of[r]], dtype=np.int16))
                ri_l.append(np.full(len(xg), i, dtype=np.int32))
                ts_l.append(ts)
            return (np.concatenate(Xg_l), np.concatenate(Xst_l), np.concatenate(el_l),
                    np.concatenate(y_l), np.concatenate(ri_l), np.concatenate(ts_l))

        # Oracle fit/tune (for W and WM_oracle baseline)
        Xg_f_or, Xst_f_or, _, y_f, _, _ = stack(fit_p, td_f, ta_f, use_oracle=True)
        Xg_t_or, Xst_t_or, _, y_t, _, _ = stack(tune_p, td_t, ta_t, use_oracle=True)
        # Detected fit/tune/test (for DOM, OJM, and realistic deployment test!)
        Xg_f_det, Xst_f_det, el_f_det, _, _, _ = stack(fit_p, td_f, ta_f, use_oracle=False)
        Xg_t_det, Xst_t_det, el_t_det, _, _, _ = stack(tune_p, td_t, ta_t, use_oracle=False)
        Xg_e_det, Xst_e_det, el_e_det, y_e, ri_e, ts_e = stack(test_p, td_e, ta_e, use_oracle=False)

        # Jittered fitting dataset for OJM: real detected anchor + K_JIT anchors drawn from inner-fold empirical errors
        fit_errs = np.array([int(ta_f[i] - fit_p[i][2]) for i in range(len(fit_p)) if ta_f[i] >= 0], dtype=np.int32)
        if len(fit_errs) == 0:
            fit_errs = np.array([0], dtype=np.int32)
        rng = np.random.default_rng(SEED + fold_k * 100 + COND_SEED[cname])
        ojm_X_l = [np.concatenate([Xg_f_det[el_f_det], Xst_f_det[el_f_det]], axis=1)]
        ojm_y_l = [y_f[el_f_det]]
        for j in range(K_JIT):
            deltas = rng.choice(fit_errs, size=len(fit_p), replace=True)
            ta_j = np.array([int(np.clip(fit_p[i][2] + deltas[i], 0, len(fit_p[i][1]) - 1)) for i in range(len(fit_p))])
            td_j = np.array([int(np.clip(ta_j[i] + 4, 0, len(fit_p[i][1]) - 1)) for i in range(len(fit_p))])
            xgj, xstj, elj, yj, _, _ = stack(fit_p, td_j, ta_j, use_oracle=False)
            if elj.any():
                ojm_X_l.append(np.concatenate([xgj[elj], xstj[elj]], axis=1))
                ojm_y_l.append(yj[elj])
        X_ojm_f = np.concatenate(ojm_X_l, axis=0)
        y_ojm_f = np.concatenate(ojm_y_l, axis=0)

        # Fit 4 models: W, WM_oracle (no tau, exact Exp 2 baseline), DOM, OJM
        def fit_cal(Xf, yf, Xt, yt, Xe, ok_t):
            mdl = make_model("hgb", SEED)
            mdl.fit(Xf, yf)
            pr_t = mdl.predict_proba(Xt)
            # Fit temperature only on eligible tuning windows
            T = fit_temperature(pr_t[ok_t], yt[ok_t])
            cal_t = softmax_temperature(pr_t, T)
            cal_e = softmax_temperature(mdl.predict_proba(Xe), T)
            th = tune_score(cal_t.max(1), cal_t.argmax(1), yt, ok_t)
            return cal_t, cal_e, th, T

        all_true_t = np.ones(len(y_t), dtype=bool)
        cal_W_t, cal_W_e, th_W, T_W = fit_cal(Xg_f_or, y_f, Xg_t_or, y_t, Xg_e_det, el_t_det)
        # WM_oracle: trained & tuned on oracle (exact Exp 2 failure mode!), evaluated on detected test
        cal_or_t, cal_or_e, th_or, T_or = fit_cal(
            np.concatenate([Xg_f_or, Xst_f_or[:, :-1]], 1), y_f,
            np.concatenate([Xg_t_or, Xst_t_or[:, :-1]], 1), y_t,
            np.concatenate([Xg_e_det, Xst_e_det[:, :-1]], 1), all_true_t,
        )
        # DOM: trained on detected eligible fitting windows, tuned on detected eligible tuning windows
        cal_dom_t, cal_dom_e, th_dom, T_dom = fit_cal(
            np.concatenate([Xg_f_det[el_f_det], Xst_f_det[el_f_det]], 1), y_f[el_f_det],
            np.concatenate([Xg_t_det, Xst_t_det], 1), y_t,
            np.concatenate([Xg_e_det, Xst_e_det], 1), el_t_det,
        )
        # OJM: jitter-augmented memory, tuned on detected eligible tuning windows
        cal_ojm_t, cal_ojm_e, th_ojm, T_ojm = fit_cal(
            X_ojm_f, y_ojm_f,
            np.concatenate([Xg_t_det, Xst_t_det], 1), y_t,
            np.concatenate([Xg_e_det, Xst_e_det], 1), el_t_det,
        )

        # Dual-head OJM_ENS (0.5 * (p_OJM + p_W)) & OJM_GATE (agreement-gated score)
        cal_ens_t = 0.5 * (cal_ojm_t + cal_W_t)
        cal_ens_e = 0.5 * (cal_ojm_e + cal_W_e)
        th_ens = tune_score(cal_ens_t.max(1), cal_ens_t.argmax(1), y_t, el_t_det)

        pd_ojm_t, pd_W_t = cal_ojm_t.argmax(1), cal_W_t.argmax(1)
        sc_gate_t = np.where(pd_ojm_t == pd_W_t, cal_ojm_t.max(1), 0.5 * cal_ojm_t.max(1))
        th_gate = tune_score(sc_gate_t, pd_ojm_t, y_t, el_t_det)
        pd_ojm_e, pd_W_e = cal_ojm_e.argmax(1), cal_W_e.argmax(1)
        sc_gate_e = np.where(pd_ojm_e == pd_W_e, cal_ojm_e.max(1), 0.5 * cal_ojm_e.max(1))

        # Save outputs
        out_arrays[f"{cname}__y"] = y_e
        out_arrays[f"{cname}__run_i"] = ri_e
        out_arrays[f"{cname}__t_since"] = ts_e
        out_arrays[f"{cname}__elig"] = el_e_det
        arms_data = {
            "W": (cal_W_e.max(1), cal_W_e.argmax(1), th_W),
            "WM_oracle": (cal_or_e.max(1), cal_or_e.argmax(1), th_or),
            "DOM": (cal_dom_e.max(1), cal_dom_e.argmax(1), th_dom),
            "OJM": (cal_ojm_e.max(1), cal_ojm_e.argmax(1), th_ojm),
            "OJM_ENS": (cal_ens_e.max(1), cal_ens_e.argmax(1), th_ens),
            "OJM_GATE": (sc_gate_e, pd_ojm_e, th_gate),
        }
        log_dict["conditions"][cname] = {"thr_z": thr_z, "n_ojm_fit": int(len(y_ojm_f)), "thresholds": {},
                                         "seconds": round(time.time() - tc)}
        for aname, (sc_e, pd_e, th) in arms_data.items():
            out_arrays[f"{cname}__{aname}__pred"] = pd_e.astype(np.int16)
            log_dict["conditions"][cname]["thresholds"][aname] = th
            for tgt in TARGETS:
                val = th[str(tgt)]["threshold"]
                out_arrays[f"{cname}__{aname}__{tgt}__diag"] = el_e_det & (sc_e >= val)
        print(f"boost_a nppad fold {fold_k} {cname}: {time.time() - tc:.0f} s", flush=True)
    return out_arrays, log_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    a = ap.parse_args()
    channels, folds, raws, cls_of, classes, _ = exp2.load_nppad_raws(exclude_slbic125=True)
    a_pct, is_rad, _ = exp2.build_channel_specs(channels)
    OUT.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/boost_a_nppad.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "meta.json").write_text(json.dumps({
        "git_commit": commit, "code_uncommitted": bool(dirty), "classes": classes,
        "conditions": [c[0] for c in exp2.CONDITIONS], "seed": SEED, "k_jit": K_JIT,
    }, indent=1))
    for k in a.folds:
        t0 = time.time()
        arr, log = run_fold(k, folds, raws, cls_of, classes, channels, a_pct, is_rad)
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(OUT / f"fold{k}.npz", **arr)
        (OUT / f"fold{k}.json").write_text(json.dumps(log, indent=1))
        print(f"boost_a nppad fold {k} done in {log['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
