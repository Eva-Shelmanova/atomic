#!/usr/bin/env python3
"""Boost A on TEP: Detected-Onset & Onset-Jitter-Aware Memory under causal k_persist=2 onset detection (A19).

Compares W, WM_oracle (all_WM_smooth trained at t=30.0h), DOM, OJM, OJM_ENS, and OJM_GATE on:
  - 2,220 fault test runs (online post-activation coverage/risk + pre-onset false diagnoses);
  - 54 development setpoint-change runs (shared and own false diagnoses).

    uv run python -I paper/boost_a_tep.py [--keys 0 1 2 3 4]

Holdout runs are never read. Outputs go to paper/results/boost_a/tep/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.covariance import LedoitWolf

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
import tep_exp  # noqa: E402
import tep_phase2 as tp2  # noqa: E402
from exp_baselines import TARGETS, VARIANTS, pick, sweep  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402
from atomic.diagnostics.novelty import fit_novelty  # noqa: E402

OUT = ROOT / "paper/results/boost_a/tep"
SEED = 42
KP = 2
K_JIT = 2  # extra jittered anchors per fitting run (TEP has 1,332 fit runs/fold -> ~4x windows kept manageable)
STARTS = np.arange(0, tep_exp.N_GRID - tep_exp.L + 1, tep_exp.STRIDE)
ENDS = STARTS + tep_exp.L - 1
N_WIN = len(STARTS)
TIMES = 0.05 * np.arange(1, tep_exp.N_GRID + 1)
POST_W = TIMES[ENDS] > 30.0


def run_tep_boost_a(d: tep_exp.TEPData, keys):
    sp_runs, sp_raws, sp_gen7, sp_wrun = tp2.load_sp_runs()
    raw_cache = {r: d.raw(r)[1] for r in d.runs}
    OUT.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/boost_a_tep.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (OUT / "meta.json").write_text(json.dumps({
        "git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": tep_exp.FOLDS_SHA256,
        "runs": d.runs, "run_classes": list(d.run_cls), "sp_runs": sp_runs,
        "classes": tep_exp.CLASSES, "seed": SEED, "kp": KP, "k_jit": K_JIT,
    }, indent=1))

    cls_i = {c: i for i, c in enumerate(tep_exp.CLASSES)}

    for k in keys:
        t0 = time.time()
        fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "indist", k)
        test_runs = evals["test"]
        ctx = tep_exp.prepare(d, fit_runs, tune_runs, evals, classes, with_normal=True)
        m, s, idx = ctx["m"], ctx["s"], ctx["idx"]

        # Exact Phase 1 Mahalanobis gate
        W_fitN = exp0.z_gen7(d, m, s, idx, ctx["masks"]["fitN"])
        mu_g = W_fitN.mean(0)
        Lc_g = np.linalg.cholesky(LedoitWolf().fit(W_fitN).precision_)
        gate_thr = ctx["gate_threshold"]
        del W_fitN

        def gen7_of(r):
            return d.gen7[d.wrun == d.run_index[r]]

        def gate_anom(g_run):
            X = tp2.z_gen7_arr(g_run, m, s, idx)
            return (((X - mu_g) @ Lc_g) ** 2).sum(1) > gate_thr

        # Run causal kp=2 onset detector on fit, tune, test, and SP runs
        def detect_runs(rlist, g_fn):
            anoms, whs, ths = [], [], []
            for r in rlist:
                an = gate_anom(g_fn(r))
                wh = tp2.detect_onset_window(an, KP)
                th = tp2.onset_sample_for_window(wh, KP) if wh >= 0 else -1
                anoms.append(an); whs.append(wh); ths.append(th)
            return np.stack(anoms), np.array(whs, dtype=np.int32), np.array(ths, dtype=np.int32)

        an_f, wh_f, th_f = detect_runs(fit_runs, gen7_of)
        an_t, wh_t, th_t = detect_runs(tune_runs, gen7_of)
        an_e, wh_e, th_e = detect_runs(test_runs, gen7_of)
        sp_i = {r: i for i, r in enumerate(sp_runs)}
        an_s, wh_s, th_s = detect_runs(sp_runs, lambda r: sp_gen7[sp_wrun == sp_i[r]])

        # Novelty detector (smoothed episode features fitted on oracle fitting episodes, same as Phase 2)
        nov_cfg = d.cfg.raw["novelty"]
        qn = float(nov_cfg["threshold_quantile"])
        E_sm_fit = []
        for r in fit_runs:
            _, ep = tp2.smoothed_onset_features(raw_cache[r], ENDS, tep_exp.ONSET_IDX, POST_W)
            E_sm_fit.append((ep[idx] / s[idx][:, None]).reshape(-1))
        E_sm_fit = np.stack(E_sm_fit)
        Fw_fit = exp0.z_levelslope(d, m, s, idx, ctx["masks"]["fit"])
        Fw_tune = exp0.z_levelslope(d, m, s, idx, ctx["masks"]["tune"])
        det_sm = fit_novelty(E_sm_fit, np.array([d.cls[r] for r in fit_runs]), Fw_fit, d.wcls[ctx["masks"]["fit"]],
                             window_stride=int(nov_cfg["window_stride"]))
        wd_t_or, _ = det_sm.window_distances(Fw_tune)
        # Episode distance on oracle tuning post-activation windows
        ed_t_or = []
        for r in tune_runs:
            on_s, _ = tp2.smoothed_onset_features(raw_cache[r], ENDS, tep_exp.ONSET_IDX, POST_W)
            oz = (on_s[POST_W][:, idx, :] / s[idx][None, :, None]).reshape(-1, len(idx) * 3)
            ed_t_or.append(np.array([det_sm.episode_distance(o)[0] for o in oz]))
        ed_t_or = np.concatenate(ed_t_or)
        det_sm.window_threshold = float(np.quantile(wd_t_or, qn))
        det_sm.episode_threshold = float(np.quantile(ed_t_or, qn))

        # Helper to extract active windows (w >= w_hat & anom[w]) with smoothed memory + causal tau + novelty
        def build_active(rlist, g_fn, r_fn, anoms, whs, ths, is_fault: bool, stride_sub: int = 1):
            Xg_l, Xm_l, tau_l, y_l, ri_l, wi_l, nov_l = [], [], [], [], [], [], []
            for i, r in enumerate(rlist):
                wh, th = int(whs[i]), int(ths[i])
                if wh < 0:
                    continue
                ws = np.flatnonzero(anoms[i])
                ws = ws[ws >= wh]
                if is_fault and stride_sub > 1:
                    ws = ws[::stride_sub]
                if len(ws) == 0:
                    continue
                g = g_fn(r)[ws]
                Xg_l.append(tp2.z_gen7_arr(g, m, s, idx))
                mask_w = np.zeros(N_WIN, dtype=bool)
                mask_w[ws] = True
                on_s, _ = tp2.smoothed_onset_features(r_fn(r), ENDS, th, mask_w)
                oz = (on_s[ws][:, idx, :] / s[idx][None, :, None]).reshape(len(ws), -1)
                Xm_l.append(oz)
                tau_l.append(((ENDS[ws] - th) / 1000.0)[:, None])
                wd, _ = det_sm.window_distances(tp2.z_levelslope_arr(g, m, s, idx))
                ed = np.array([det_sm.episode_distance(o)[0] for o in oz])
                nov_l.append((wd > det_sm.window_threshold) | (ed > det_sm.episode_threshold))
                if is_fault:
                    y_l.append(np.full(len(ws), cls_i[d.cls[r]], dtype=np.int16))
                ri_l.append(np.full(len(ws), i, dtype=np.int32))
                wi_l.append(ws.astype(np.int16))
            if not Xg_l:
                return (np.zeros((0, len(idx) * 7)), np.zeros((0, len(idx) * 3)), np.zeros((0, 1)),
                        np.zeros(0, np.int16), np.zeros(0, np.int32), np.zeros(0, np.int16), np.zeros(0, bool))
            return (np.concatenate(Xg_l), np.concatenate(Xm_l), np.concatenate(tau_l),
                    np.concatenate(y_l) if is_fault else np.zeros(0, np.int16),
                    np.concatenate(ri_l), np.concatenate(wi_l), np.concatenate(nov_l))

        # Build detected-onset active windows for fit (subsampled every 2nd window like FIT_EVERY), tune, test, SP
        Xg_fd, Xm_fd, tau_fd, y_fd, ri_fd, wi_fd, _ = build_active(
            fit_runs, gen7_of, lambda r: raw_cache[r], an_f, wh_f, th_f, True, stride_sub=tep_exp.FIT_EVERY)
        # Keep only true post-activation windows for fitting labels (pre-onset false-alarm windows are not faults!)
        post_fd = POST_W[wi_fd]
        Xg_fd, Xm_fd, tau_fd, y_fd = Xg_fd[post_fd], Xm_fd[post_fd], tau_fd[post_fd], y_fd[post_fd]

        Xg_td, Xm_td, tau_td, y_td, ri_td, wi_td, nov_td = build_active(
            tune_runs, gen7_of, lambda r: raw_cache[r], an_t, wh_t, th_t, True)
        post_td = POST_W[wi_td]

        Xg_ed, Xm_ed, tau_ed, y_ed, ri_ed, wi_ed, nov_ed = build_active(
            test_runs, gen7_of, lambda r: raw_cache[r], an_e, wh_e, th_e, True)
        Xg_sd, Xm_sd, tau_sd, _, ri_sd, wi_sd, nov_sd = build_active(
            sp_runs, lambda r: sp_gen7[sp_wrun == sp_i[r]], lambda r: sp_raws[r], an_s, wh_s, th_s, False)

        # Jittered fitting dataset for OJM: detected + K_JIT anchors drawn from inner-fold empirical detection errors
        fit_errs = np.array([int(th_f[i] - tep_exp.ONSET_IDX) for i in range(len(fit_runs)) if th_f[i] >= 0], dtype=np.int32)
        rng = np.random.default_rng(SEED + k * 37)
        ojm_X_l = [np.concatenate([Xg_fd, Xm_fd, tau_fd], 1)]
        ojm_y_l = [y_fd]
        for j in range(K_JIT):
            deltas = rng.choice(fit_errs, size=len(fit_runs), replace=True)
            th_j = np.clip(tep_exp.ONSET_IDX + deltas, 0, tep_exp.N_GRID - 1)
            wh_j = np.clip((th_j - tep_exp.L + 1) // tep_exp.STRIDE + KP, 0, N_WIN - 1)
            xgj, xmj, tauj, yj, _, wij, _ = build_active(
                fit_runs, gen7_of, lambda r: raw_cache[r], an_f, wh_j, th_j, True, stride_sub=tep_exp.FIT_EVERY * 2)
            pj = POST_W[wij]
            if pj.any():
                ojm_X_l.append(np.concatenate([xgj[pj], xmj[pj], tauj[pj]], 1))
                ojm_y_l.append(yj[pj])
        X_ojm_f = np.concatenate(ojm_X_l, 0)
        y_ojm_f = np.concatenate(ojm_y_l, 0)

        # Oracle fit/tune for W and WM_oracle (reproducing Phase 2)
        Xg_fo = exp0.z_gen7(d, m, s, idx, ctx["masks"]["fit"])
        Xg_to = exp0.z_gen7(d, m, s, idx, ctx["masks"]["tune"])
        Xm_fo = np.concatenate([
            (tp2.smoothed_onset_features(raw_cache[r], ENDS, tep_exp.ONSET_IDX, POST_W)[0][POST_W][::tep_exp.FIT_EVERY][:, idx, :] / s[idx][None, :, None]).reshape(-1, len(idx) * 3)
            for r in fit_runs
        ])
        Xm_to = np.concatenate([
            (tp2.smoothed_onset_features(raw_cache[r], ENDS, tep_exp.ONSET_IDX, POST_W)[0][POST_W][:, idx, :] / s[idx][None, :, None]).reshape(-1, len(idx) * 3)
            for r in tune_runs
        ])
        y_fo, y_to = ctx["y"]["fit"], ctx["y"]["tune"]
        # Oracle novelty mask on tuning windows (aligned with POST_W)
        nov_to = (wd_t_or > det_sm.window_threshold) | (ed_t_or > det_sm.episode_threshold)
        an_to = ctx["anomaly"]["tune"]

        def fit_eval_model(Xf, yf, Xt, yt, ok_t_by_v, Xe, Xs):
            mdl = make_model("hgb", SEED)
            mdl.fit(Xf, yf)
            pr_t = mdl.predict_proba(Xt)
            # Calibrate on own eligible tuning windows
            T = fit_temperature(pr_t[ok_t_by_v["own"]], yt[ok_t_by_v["own"]])
            cal_t = softmax_temperature(pr_t, T)
            cal_e = softmax_temperature(mdl.predict_proba(Xe), T)
            cal_s = softmax_temperature(mdl.predict_proba(Xs), T) if len(Xs) else np.zeros((0, len(classes)))
            th = {}
            for v in VARIANTS:
                pts = sweep(cal_t.max(1), cal_t.argmax(1) != yt, ok_t_by_v[v])
                th[v] = {}
                for tgt in TARGETS:
                    (cv, rk, val), feas = pick(pts, tgt)
                    th[v][str(tgt)] = {"threshold": val, "tune_cov": cv, "tune_risk": rk, "feasible": feas}
            return cal_t, cal_e, cal_s, th

        ok_td = {"shared": post_td & ~nov_td, "own": post_td}
        ok_to = {"shared": an_to & ~nov_to, "own": an_to}

        cal_W_t, cal_W_e, cal_W_s, th_W = fit_eval_model(Xg_fo, y_fo, Xg_td, y_td, ok_td, Xg_ed, Xg_sd)
        cal_or_t, cal_or_e, cal_or_s, th_or = fit_eval_model(
            np.concatenate([Xg_fo, Xm_fo], 1), y_fo, np.concatenate([Xg_to, Xm_to], 1), y_to, ok_to,
            np.concatenate([Xg_ed, Xm_ed], 1), np.concatenate([Xg_sd, Xm_sd], 1),
        )
        cal_dom_t, cal_dom_e, cal_dom_s, th_dom = fit_eval_model(
            np.concatenate([Xg_fd, Xm_fd, tau_fd], 1), y_fd, np.concatenate([Xg_td, Xm_td, tau_td], 1), y_td, ok_td,
            np.concatenate([Xg_ed, Xm_ed, tau_ed], 1), np.concatenate([Xg_sd, Xm_sd, tau_sd], 1),
        )
        cal_ojm_t, cal_ojm_e, cal_ojm_s, th_ojm = fit_eval_model(
            X_ojm_f, y_ojm_f, np.concatenate([Xg_td, Xm_td, tau_td], 1), y_td, ok_td,
            np.concatenate([Xg_ed, Xm_ed, tau_ed], 1), np.concatenate([Xg_sd, Xm_sd, tau_sd], 1),
        )

        # Dual-head OJM_ENS & OJM_GATE
        cal_ens_t = 0.5 * (cal_ojm_t + cal_W_t)
        cal_ens_e = 0.5 * (cal_ojm_e + cal_W_e)
        cal_ens_s = 0.5 * (cal_ojm_s + cal_W_s) if len(cal_W_s) else cal_W_s
        th_ens, th_gate = {}, {}
        sc_gate_t = np.where(cal_ojm_t.argmax(1) == cal_W_t.argmax(1), cal_ojm_t.max(1), 0.5 * cal_ojm_t.max(1))
        sc_gate_e = np.where(cal_ojm_e.argmax(1) == cal_W_e.argmax(1), cal_ojm_e.max(1), 0.5 * cal_ojm_e.max(1))
        sc_gate_s = np.where(cal_ojm_s.argmax(1) == cal_W_s.argmax(1), cal_ojm_s.max(1), 0.5 * cal_ojm_s.max(1)) if len(cal_W_s) else np.zeros(0)
        for v in VARIANTS:
            th_ens[v], th_gate[v] = {}, {}
            pts_e = sweep(cal_ens_t.max(1), cal_ens_t.argmax(1) != y_td, ok_td[v])
            pts_g = sweep(sc_gate_t, cal_ojm_t.argmax(1) != y_td, ok_td[v])
            for tgt in TARGETS:
                (cv, rk, val), feas = pick(pts_e, tgt)
                th_ens[v][str(tgt)] = {"threshold": val, "tune_cov": cv, "tune_risk": rk, "feasible": feas}
                (cv, rk, val), feas = pick(pts_g, tgt)
                th_gate[v][str(tgt)] = {"threshold": val, "tune_cov": cv, "tune_risk": rk, "feasible": feas}

        out = {
            "test_run_ids": np.array([d.run_index[r] for r in test_runs], dtype=np.int32),
            "test_run_y": np.array([cls_i[d.cls[r]] for r in test_runs], dtype=np.int16),
            "test__act_r": ri_ed, "test__act_w": wi_ed, "test__nov": nov_ed,
            "sp__act_r": ri_sd, "sp__act_w": wi_sd, "sp__nov": nov_sd,
        }
        arms = {
            "W": (cal_W_e.max(1), cal_W_e.argmax(1), cal_W_s.max(1) if len(cal_W_s) else np.zeros(0), th_W),
            "WM_oracle": (cal_or_e.max(1), cal_or_e.argmax(1), cal_or_s.max(1) if len(cal_or_s) else np.zeros(0), th_or),
            "DOM": (cal_dom_e.max(1), cal_dom_e.argmax(1), cal_dom_s.max(1) if len(cal_dom_s) else np.zeros(0), th_dom),
            "OJM": (cal_ojm_e.max(1), cal_ojm_e.argmax(1), cal_ojm_s.max(1) if len(cal_ojm_s) else np.zeros(0), th_ojm),
            "OJM_ENS": (cal_ens_e.max(1), cal_ens_e.argmax(1), cal_ens_s.max(1) if len(cal_ens_s) else np.zeros(0), th_ens),
            "OJM_GATE": (sc_gate_e, cal_ojm_e.argmax(1), sc_gate_s, th_gate),
        }
        log = {"fold": k, "n_ojm_fit": int(len(y_ojm_f)), "thresholds": {}, "seconds": 0}
        for aname, (sc_e, pd_e, sc_s, th) in arms.items():
            out[f"test__{aname}__pred"] = pd_e.astype(np.int16)
            log["thresholds"][aname] = th
            for v in VARIANTS:
                ok_e = ~nov_ed if v == "shared" else np.ones(len(sc_e), dtype=bool)
                ok_s = ~nov_sd if v == "shared" else np.ones(len(sc_s), dtype=bool)
                for tgt in TARGETS:
                    val = th[v][str(tgt)]["threshold"]
                    out[f"test__{aname}__{v}__{tgt}__diag"] = ok_e & (sc_e >= val)
                    out[f"sp__{aname}__{v}__{tgt}__diag"] = ok_s & (sc_s >= val)
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(OUT / f"fold{k}.npz", **out)
        (OUT / f"fold{k}.json").write_text(json.dumps(log, indent=1))
        print(f"boost_a tep fold {k} done in {log['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keys", nargs="*", type=int, default=list(range(5)))
    a = ap.parse_args()
    run_tep_boost_a(tep_exp.TEPData(), a.keys)


if __name__ == "__main__":
    main()
