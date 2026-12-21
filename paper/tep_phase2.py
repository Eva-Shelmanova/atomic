#!/usr/bin/env python3
"""Tennessee Eastman, phase 2 (PROTOCOL addendum A16):
  1. onset + sp : online causal onset detection (k_persist in {1, 2}), smoothed onset reference
                  (all_WM_smooth), and setpoint-change transient false alarms on the 5 folds;
  2. mag        : magnitude interpolation (M1: 50 % held out) and extrapolation (M2: train 25+50 %, test 100 %);
  3. cnn        : 1D-CNN on raw 20 x 53 windows (all_W, all_WM) across the 5 folds + setpoint-change runs.

    uv run python -I paper/tep_phase2.py onset [--keys 0 1 2 3 4]
    uv run python -I paper/tep_phase2.py mag   [--keys M1 M2]
    uv run python -I paper/tep_phase2.py cnn   [--keys 0 1 2 3 4]

Holdout runs are never read. Outputs go to paper/results/tep_phase2/{onset,mag,cnn}/.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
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
from exp_baselines import (CNN, TARGETS, VARIANTS, conformal_arms, cov_risk, pick, tune_apply)  # noqa: E402
from tep_exp import (CLASSES, FIT_EVERY, FOLDS_SHA256, GATE_Q, L, N_GRID, ONSET_IDX, ONSET_K, RUNS, STRIDE,  # noqa: E402
                     TEPData)

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402
from atomic.diagnostics.novelty import fit_novelty  # noqa: E402

OUT = ROOT / "paper/results/tep_phase2"
SEED = 42
SMOOTH_W = 5  # trailing average length for smoothed delta endpoints (<= min(ONSET_K)=5, strictly causal)


# ---------------------------------------------------------------- smoothed memory & causal onset helpers
def smoothed_onset_features(raw: np.ndarray, ends: np.ndarray, onset_idx: int, active_mask: np.ndarray):
    """Causal smoothed memory features: change from 20-sample pre-onset window mean (ending at onset_idx)
    to trailing 5-sample mean ending at onset_idx + k for k in ONSET_K = (5, 10, 20). Missing until observed."""
    C = raw.shape[1]
    base = raw[max(0, onset_idx - L + 1):onset_idx + 1].mean(0)
    out = np.full((len(ends), C, 3), np.nan, dtype=np.float64)
    ep = np.full((C, 3), np.nan, dtype=np.float64)
    for j, k in enumerate(ONSET_K):
        t_end = onset_idx + k
        if t_end < len(raw):
            val = raw[max(0, t_end - SMOOTH_W + 1):t_end + 1].mean(0) - base
            ep[:, j] = val
            seen = active_mask & (t_end <= ends)
            out[seen, :, j] = val
    return out, ep


def detect_onset_window(anom_seq: np.ndarray, k_persist: int) -> int:
    """First window index w where k_persist consecutive windows (ending at w) are anomalous; -1 if never."""
    run = 0
    for w, a in enumerate(anom_seq):
        run = run + 1 if a else 0
        if run >= k_persist:
            return w
    return -1


def onset_sample_for_window(w_hat: int, k_persist: int) -> int:
    """Strictly causal pre-onset sample index immediately preceding the k_persist trigger streak."""
    prev_w = w_hat - k_persist
    return (prev_w * STRIDE + L - 1) if prev_w >= 0 else 0


def raw_memory_at_onset(raw: np.ndarray, ends: np.ndarray, onset_idx: int, active_mask: np.ndarray):
    """Causal single-sample onset memory deltas from onset_idx to onset_idx + k (same formula as tep_exp)."""
    C = raw.shape[1]
    out = np.full((len(ends), C, 3), np.nan, dtype=np.float64)
    for j, k in enumerate(ONSET_K):
        t_end = onset_idx + k
        if t_end < len(raw):
            val = raw[t_end] - raw[onset_idx]
            seen = active_mask & (t_end <= ends)
            out[seen, :, j] = val
    return out


def check_phase2_causality(d: TEPData, n_runs: int = 12):
    """Guard 3 for smoothed memory features and causal onset detection."""
    rng = np.random.default_rng(20261221)
    dev = [r for r in d.runs if d.cls[r] is not None]
    starts = np.arange(0, N_GRID - L + 1, STRIDE)
    ends = starts + L - 1
    for r in rng.choice(dev, n_runs, replace=False):
        time_, raw = d.raw(str(r))
        post = time_[ends] > 30.0
        base_s, _ = smoothed_onset_features(raw, ends, ONSET_IDX, post)
        for w in rng.choice(len(starts), 4, replace=False):
            end = int(ends[w])
            bad = raw.copy()
            bad[end + 1:] = rng.normal(0, 1e6, bad[end + 1:].shape)
            alt_s, _ = smoothed_onset_features(bad, ends, ONSET_IDX, post)
            assert np.array_equal(base_s[w], alt_s[w], equal_nan=True), "guard 3: smoothed memory leaks future"
            # Causal onset detector check: window features & onset detection up to w cannot change
            g0, _, _, _, _ = TEPData.run_features(time_, raw, True)
            g1, _, _, _, _ = TEPData.run_features(time_, bad, True)
            assert np.allclose(g0[:w + 1], g1[:w + 1], rtol=1e-9, atol=1e-12), "guard 3: onset prefix leaks future"


def load_sp_runs():
    """Load the 54 fetched development step-profile setpoint-change runs; holdout never read."""
    mp = ROOT / "paper/splits/tep_sp_subset.json"
    if not mp.exists():
        return [], {}, np.zeros((0, 53, 7), np.float32), np.zeros(0, int)
    man = json.loads(mp.read_text())
    hold = set(man["holdout"])
    sp_runs = list(man["dev"])
    G, WRUN, RAWS = [], [], {}
    for i, r in enumerate(sp_runs):
        assert r not in hold, "guard 1: holdout SP run accessed"
        p = RUNS / f"SPV_{r.replace('/', '-')}.npz"
        assert p.exists(), f"missing SP run {p}; run paper/tep_fetch_sp.py first"
        with np.load(p, allow_pickle=False) as z:
            pd, idv = z["processdata"], z["idv_init"]
        if len(pd) == N_GRID + 1:
            assert pd[0, 0] == 0.0
            pd = pd[1:]
        assert pd.shape == (N_GRID, 54)
        assert np.allclose(pd[:, 0], 0.05 * np.arange(1, N_GRID + 1), atol=1e-6)
        assert len(np.flatnonzero(idv[1] != 0)) == 0, f"SP run {r} has active fault"
        raw = pd[:, 1:].astype(np.float64)
        RAWS[r] = raw
        g, _, _, _, _ = TEPData.run_features(pd[:, 0], raw, False)
        G.append(g.astype(np.float32))
        WRUN.append(np.full(len(g), i))
    return sp_runs, RAWS, np.concatenate(G), np.concatenate(WRUN)


def z_gen7_arr(gen7: np.ndarray, m: np.ndarray, s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    g = gen7[:, idx, :].astype(np.float64)
    g[:, :, exp0.LEVEL_LIKE] -= m[idx][None, :, None]
    g /= s[idx][None, :, None]
    return g.reshape(len(g), -1)


def z_levelslope_arr(gen7: np.ndarray, m: np.ndarray, s: np.ndarray, idx: np.ndarray) -> np.ndarray:
    g = gen7[:, idx, :]
    lvl = (g[:, :, 2].astype(np.float64) - m[idx]) / s[idx]
    slp = g[:, :, 6].astype(np.float64) / s[idx]
    return np.stack([lvl, slp], 2).reshape(len(g), -1)


# ---------------------------------------------------------------- Part 1: onset detected + smoothed memory + SP false alarms
def run_onset_sp(d: TEPData, keys):
    check_phase2_causality(d)
    sp_runs, sp_raws, sp_gen7, sp_wrun = load_sp_runs()
    print(f"Loaded {len(sp_runs)} setpoint-change development runs ({len(sp_wrun)} windows)", flush=True)

    # Precompute smoothed onset features for all TEP development fault runs (onset given at ONSET_IDX)
    starts = np.arange(0, N_GRID - L + 1, STRIDE)
    ends = starts + L - 1
    n_win = len(starts)
    raw_cache = {}
    SM_ON, SM_EP = [], []
    for r in d.runs:
        time_, raw = d.raw(r)
        raw_cache[r] = raw
        if d.cls[r] is not None:
            post = time_[ends] > 30.0
            on, ep = smoothed_onset_features(raw, ends, ONSET_IDX, post)
        else:
            on = np.full((n_win, d.n_channels, 3), np.nan)
            ep = np.full((d.n_channels, 3), np.nan)
        SM_ON.append(on.astype(np.float32))
        SM_EP.append(ep)
    sm_onset = np.concatenate(SM_ON)
    sm_ep = np.stack(SM_EP)

    out_dir = OUT / "onset"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/tep_phase2.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out_dir / "meta.json").write_text(json.dumps({
        "git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256,
        "runs": d.runs, "run_classes": list(d.run_cls), "run_groups": [d.group[r] for r in d.runs],
        "sp_runs": sp_runs, "classes": CLASSES, "seed": SEED, "smooth_w": SMOOTH_W,
    }, indent=1))

    for k in keys:
        t0 = time.time()
        fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "indist", k)
        test_runs = evals["test"]
        ctx = tep_exp.prepare(d, fit_runs, tune_runs, evals, classes, with_normal=True)
        m, s, idx, K = ctx["m"], ctx["s"], ctx["idx"], ctx["K"]
        y = ctx["y"]

        # Refit the gate precision & novelty detector handles so we can score ALL 199 windows of test, normal, and SP runs
        mk_fitN = ctx["masks"]["fitN"]
        W_fitN = exp0.z_gen7(d, m, s, idx, mk_fitN)
        mu_g = W_fitN.mean(0)
        lw_g = LedoitWolf().fit(W_fitN)
        Lc_g = np.linalg.cholesky(lw_g.precision_)
        gate_thr = ctx["gate_threshold"]
        del W_fitN

        def gate_run_anom(gen7_run: np.ndarray) -> np.ndarray:
            X = z_gen7_arr(gen7_run, m, s, idx)
            t2 = (((X - mu_g) @ Lc_g) ** 2).sum(1)
            return t2 > gate_thr

        # Novelty detector (raw deltas for all_W/all_WM; smoothed deltas for all_WM_smooth)
        nov = d.cfg.raw["novelty"]
        qn = float(nov["threshold_quantile"])
        fit_ri = np.array([d.run_index[r] for r in fit_runs])
        E_raw = (d.episode[fit_ri][:, idx] / s[idx][:, None]).reshape(len(fit_ri), -1)
        E_sm = (sm_ep[fit_ri][:, idx] / s[idx][:, None]).reshape(len(fit_ri), -1)
        Fw_fit = exp0.z_levelslope(d, m, s, idx, ctx["masks"]["fit"])
        Fw_tune = exp0.z_levelslope(d, m, s, idx, ctx["masks"]["tune"])
        assert np.allclose(z_levelslope_arr(d.gen7[ctx["masks"]["tune"]], m, s, idx), Fw_tune, atol=1e-12), "z_levelslope_arr mismatch"
        det_raw = fit_novelty(E_raw, d.run_cls[fit_ri], Fw_fit, d.wcls[ctx["masks"]["fit"]],
                              window_stride=int(nov["window_stride"]))
        det_sm = fit_novelty(E_sm, d.run_cls[fit_ri], Fw_fit, d.wcls[ctx["masks"]["fit"]],
                             window_stride=int(nov["window_stride"]))
        # Thresholds on tuning post-activation windows
        wd_t, _ = det_raw.window_distances(Fw_tune)
        ed_raw_t = np.array([det_raw.episode_distance(o)[0] for o in exp0.z_onset(d, s, idx, ctx["masks"]["tune"])])
        sm_tune_z = (sm_onset[ctx["masks"]["tune"]][:, idx, :].astype(np.float64) / s[idx][None, :, None]).reshape(-1, len(idx) * 3)
        ed_sm_t = np.array([det_sm.episode_distance(o)[0] for o in sm_tune_z])
        det_raw.window_threshold = float(np.quantile(wd_t, qn))
        det_raw.episode_threshold = float(np.quantile(ed_raw_t, qn))
        det_sm.window_threshold = det_raw.window_threshold
        det_sm.episode_threshold = float(np.quantile(ed_sm_t, qn))
        assert np.allclose([det_raw.window_threshold, det_raw.episode_threshold], ctx["novelty_thresholds"], atol=1e-9)

        # Fit 3 models: all_W, all_WM, all_WM_smooth (seed 42)
        def get_X(cell: str, mask: np.ndarray) -> np.ndarray:
            x = exp0.z_gen7(d, m, s, idx, mask)
            if cell == "all_WM":
                x = np.concatenate([x, exp0.z_onset(d, s, idx, mask)], 1)
            elif cell == "all_WM_smooth":
                o = (sm_onset[mask][:, idx, :].astype(np.float64) / s[idx][None, :, None]).reshape(int(mask.sum()), -1)
                x = np.concatenate([x, o], 1)
            return x

        models, temps, thrs = {}, {}, {}
        novel_sm_tune = (wd_t > det_sm.window_threshold) | (ed_sm_t > det_sm.episode_threshold)
        ok_tune_cell = {
            "all_W": ctx["ok"],
            "all_WM": ctx["ok"],
            "all_WM_smooth": {"shared": {"tune": ctx["anomaly"]["tune"] & ~novel_sm_tune},
                              "own": {"tune": ctx["anomaly"]["tune"]}},
        }
        out = {
            "y_test": y["test"], "run_test": d.wrun[ctx["masks"]["test"]],
            "anomaly_test": ctx["anomaly"]["test"], "novel_test": ctx["novel"]["test"],
        }
        log = {"fold": k, "gate_threshold": gate_thr, "models": {}, "onset_given": {}, "onset_detected": {}, "sp": {}}

        for cell in ("all_W", "all_WM", "all_WM_smooth"):
            tc = time.time()
            Xf, Xt = get_X(cell, ctx["masks"]["fit"]), get_X(cell, ctx["masks"]["tune"])
            mdl = make_model("hgb", SEED)
            mdl.fit(Xf, y["fit"])
            pr_t = mdl.predict_proba(Xt)
            T = fit_temperature(pr_t, y["tune"])
            cal_t = softmax_temperature(pr_t, T)
            models[cell], temps[cell], thrs[cell] = mdl, T, {}
            sc_t, pd_t = cal_t.max(1), cal_t.argmax(1)
            for v in VARIANTS:
                ok_t = ok_tune_cell[cell][v]["tune"]
                from exp_baselines import sweep
                sp_pts = sweep(sc_t, pd_t != y["tune"], ok_t)
                thrs[cell][v] = {}
                for tgt in TARGETS:
                    (cv, rk, th), feas = pick(sp_pts, tgt)
                    thrs[cell][v][str(tgt)] = {"threshold": th, "tune_coverage": cv, "tune_risk": rk, "feasible": feas}
            log["models"][cell] = {"temperature": T, "n_iter": int(mdl.n_iter_), "thresholds": thrs[cell],
                                   "seconds": round(time.time() - tc)}
            # Score onset-given test windows (all 3 cells; checks all_WM_smooth vs all_W and all_WM)
            Xte = get_X(cell, ctx["masks"]["test"])
            cal_te = softmax_temperature(mdl.predict_proba(Xte), T)
            sc_te, pd_te = cal_te.max(1), cal_te.argmax(1)
            if cell == "all_WM_smooth":
                Fw_te = exp0.z_levelslope(d, m, s, idx, ctx["masks"]["test"])
                wd_te, _ = det_sm.window_distances(Fw_te)
                sm_te_z = (sm_onset[ctx["masks"]["test"]][:, idx, :].astype(np.float64) / s[idx][None, :, None]).reshape(-1, len(idx) * 3)
                ed_te = np.array([det_sm.episode_distance(o)[0] for o in sm_te_z])
                nov_te = (wd_te > det_sm.window_threshold) | (ed_te > det_sm.episode_threshold)
                out["novel_sm_test"] = nov_te
            else:
                nov_te = ctx["novel"]["test"]
            out[f"given_{cell}__pred_test"] = pd_te
            out[f"given_{cell}__score_test"] = sc_te
            for v in VARIANTS:
                ok_te = ctx["anomaly"]["test"] & (~nov_te if v == "shared" else True)
                for tgt in TARGETS:
                    th = thrs[cell][v][str(tgt)]["threshold"]
                    out[f"given_{cell}__{v}__{tgt}__diag_test"] = ok_te & (sc_te >= th)
            print(f"tep_p2 onset fold {k} {cell}: {time.time() - tc:.0f} s", flush=True)

        # Online causal onset detection on all 444 test runs (199 windows each) + 4 normal runs + 54 SP runs
        cls_i = {c: i for i, c in enumerate(CLASSES)}

        def eval_stream(run_list, gen7_by_run, raw_by_run, is_fault: bool, prefix: str):
            n_r = len(run_list)
            # Precompute window gate & window-level novelty distance per run
            anoms, wds = [], []
            for r in run_list:
                g = gen7_by_run(r)
                anoms.append(gate_run_anom(g))
                wd, _ = det_raw.window_distances(z_levelslope_arr(g, m, s, idx))
                wds.append(wd)
            anoms = np.stack(anoms)  # (R, 199)
            wds = np.stack(wds)      # (R, 199)
            out[f"{prefix}__gate_anom"] = anoms

            for kp in (1, 2):
                w_hats = np.array([detect_onset_window(anoms[i], kp) for i in range(n_r)], dtype=np.int32)
                t_hats = np.array([onset_sample_for_window(int(w), kp) if w >= 0 else -1 for w in w_hats], dtype=np.int32)
                out[f"{prefix}__kp{kp}__w_hat"] = w_hats
                out[f"{prefix}__kp{kp}__t_hat"] = t_hats

                # Build feature arrays for all active windows (w >= w_hat & anom[w]) across runs
                act = np.zeros((n_r, n_win), dtype=bool)
                for i, w in enumerate(w_hats):
                    if w >= 0:
                        act[i, w:] = anoms[i, w:]
                # Collect memory features at detected onset for all active windows
                r_idx, w_idx = np.nonzero(act)
                n_act = len(r_idx)
                out[f"{prefix}__kp{kp}__act_r"] = r_idx.astype(np.int32)
                out[f"{prefix}__kp{kp}__act_w"] = w_idx.astype(np.int16)
                if n_act == 0:
                    continue
                Xg_list, Xraw_list, Xsm_list = [], [], []
                nov_raw_act = np.zeros(n_act, dtype=bool)
                nov_sm_act = np.zeros(n_act, dtype=bool)
                pos = 0
                for i, r in enumerate(run_list):
                    ws = w_idx[r_idx == i]
                    if len(ws) == 0:
                        continue
                    g = gen7_by_run(r)[ws]
                    Xg_list.append(z_gen7_arr(g, m, s, idx))
                    raw = raw_by_run(r)
                    osamp = int(t_hats[i])
                    mask_w = np.zeros(n_win, dtype=bool)
                    mask_w[ws] = True
                    on_r = raw_memory_at_onset(raw, ends, osamp, mask_w)[ws][:, idx, :] / s[idx][None, :, None]
                    on_s, _ = smoothed_onset_features(raw, ends, osamp, mask_w)
                    on_s = on_s[ws][:, idx, :] / s[idx][None, :, None]
                    on_r2 = on_r.reshape(len(ws), -1)
                    on_s2 = on_s.reshape(len(ws), -1)
                    Xraw_list.append(on_r2)
                    Xsm_list.append(on_s2)
                    ed_r = np.array([det_raw.episode_distance(o)[0] for o in on_r2])
                    ed_s = np.array([det_sm.episode_distance(o)[0] for o in on_s2])
                    wd_i = wds[i, ws]
                    nov_raw_act[pos:pos + len(ws)] = (wd_i > det_raw.window_threshold) | (ed_r > det_raw.episode_threshold)
                    nov_sm_act[pos:pos + len(ws)] = (wd_i > det_sm.window_threshold) | (ed_s > det_sm.episode_threshold)
                    pos += len(ws)
                Xg_act = np.concatenate(Xg_list)
                Xraw_act = np.concatenate(Xraw_list)
                Xsm_act = np.concatenate(Xsm_list)
                out[f"{prefix}__kp{kp}__nov_raw"] = nov_raw_act
                out[f"{prefix}__kp{kp}__nov_sm"] = nov_sm_act

                for cell, X_act, nov_a in (
                    ("all_W", Xg_act, nov_raw_act),
                    ("all_WM", np.concatenate([Xg_act, Xraw_act], 1), nov_raw_act),
                    ("all_WM_smooth", np.concatenate([Xg_act, Xsm_act], 1), nov_sm_act),
                ):
                    cal_a = softmax_temperature(models[cell].predict_proba(X_act), temps[cell])
                    sc_a, pd_a = cal_a.max(1), cal_a.argmax(1)
                    out[f"{prefix}__kp{kp}__{cell}__pred"] = pd_a.astype(np.int16)
                    for v in VARIANTS:
                        ok_a = ~nov_a if v == "shared" else np.ones(n_act, dtype=bool)
                        for tgt in TARGETS:
                            th = thrs[cell][v][str(tgt)]["threshold"]
                            out[f"{prefix}__kp{kp}__{cell}__{v}__{tgt}__diag"] = ok_a & (sc_a >= th)

        def tep_gen7_of(r):
            ri = d.run_index[r]
            return d.gen7[d.wrun == ri]

        eval_stream(test_runs, tep_gen7_of, lambda r: raw_cache[r], True, "test")
        out["test_run_ids"] = np.array([d.run_index[r] for r in test_runs], dtype=np.int32)
        out["test_run_y"] = np.array([cls_i[d.cls[r]] for r in test_runs], dtype=np.int16)
        eval_stream(d.normal_runs, tep_gen7_of, lambda r: raw_cache[r], False, "norm")
        if sp_runs:
            sp_i = {r: i for i, r in enumerate(sp_runs)}
            eval_stream(sp_runs, lambda r: sp_gen7[sp_wrun == sp_i[r]], lambda r: sp_raws[r], False, "sp")

        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(out_dir / f"fold{k}.npz", **out)
        (out_dir / f"fold{k}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"tep_p2 onset+sp fold {k} done in {log['seconds']} s", flush=True)


# ---------------------------------------------------------------- Part 2: Magnitude interpolation (M1) & extrapolation (M2)
def run_mag(d: TEPData, keys):
    out_dir = OUT / "mag"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/tep_phase2.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out_dir / "meta.json").write_text(json.dumps({
        "git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256,
        "runs": d.runs, "run_classes": list(d.run_cls), "run_groups": [d.group[r] for r in d.runs],
        "classes": CLASSES, "seed": SEED,
    }, indent=1))

    def mag_of(r: str) -> int:
        return int(r.split("/")[0].split("_")[1])

    dev_by_fold = {j: d.folds[j] for j in range(5)}
    designs = {
        "M1": {
            "fit": [r for j in (0, 2, 3, 4) for r in dev_by_fold[j] if mag_of(r) != 50],
            "tune": [r for r in dev_by_fold[1] if mag_of(r) != 50],
            "test": [r for j in range(5) for r in dev_by_fold[j] if mag_of(r) == 50],
            "classes": CLASSES,
        },
        "M2": {
            "fit": [r for j in (0, 2, 3, 4) for r in dev_by_fold[j] if mag_of(r) in (25, 50) and d.cls[r] != "IDV6"],
            "tune": [r for r in dev_by_fold[1] if mag_of(r) in (25, 50) and d.cls[r] != "IDV6"],
            "test": [r for j in range(5) for r in dev_by_fold[j] if mag_of(r) == 100],  # 27 faults (IDV6_100 empty, A10)
            "classes": tuple(c for c in CLASSES if c != "IDV6"),
        },
    }

    for name in keys:
        t0 = time.time()
        ds = designs[name]
        ctx = tep_exp.prepare(d, ds["fit"], ds["tune"], {"test": ds["test"]}, ds["classes"], with_normal=False)
        parts = ("tune", "test")
        y, K = ctx["y"], ctx["K"]
        out = {f"{a}_{p}": ctx[a][p] for a in ("anomaly", "novel", "elig") for p in parts}
        out.update({"y_tune": y["tune"], "y_test": y["test"], "run_test": d.wrun[ctx["masks"]["test"]]})
        log = {"design": name, "classes": ds["classes"], "n_fit_runs": len(ds["fit"]),
               "n_tune_runs": len(ds["tune"]), "n_test_runs": len(ds["test"]),
               "gate_threshold": ctx["gate_threshold"], "novelty_thresholds": ctx["novelty_thresholds"], "arms": {}}
        for cell in ("all_W", "all_WM"):
            tc = time.time()
            X = tep_exp.features(d, ctx, cell, ("fit", *parts))
            mdl = make_model("hgb", SEED)
            mdl.fit(X["fit"], y["fit"])
            pr = {p: mdl.predict_proba(X[p]) for p in parts}
            logit = {p: mdl.decision_function(X[p]) for p in parts}
            T = fit_temperature(pr["tune"], y["tune"])
            cal = {p: softmax_temperature(pr[p], T) for p in parts}
            pred = {p: cal[p].argmax(1) for p in parts}
            tune_apply(f"MSP_{cell}", {p: cal[p].max(1) for p in parts}, pred, ctx, out, log["arms"])
            lg = {p: logit[p].max(1, keepdims=True) for p in parts}
            tune_apply(f"ENERGY_{cell}", {p: lg[p][:, 0] + np.log(np.exp(logit[p] - lg[p]).sum(1)) for p in parts},
                       pred, ctx, out, log["arms"])
            conformal_arms(cell, pr, ctx, out, log["arms"], sizes=True)
            print(f"tep_p2 mag {name} {cell}: {time.time() - tc:.0f} s", flush=True)
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(out_dir / f"{name}.npz", **out)
        (out_dir / f"{name}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"tep_p2 mag {name} done in {log['seconds']} s", flush=True)


# ---------------------------------------------------------------- Part 3: 1D-CNN on TEP
def train_tep_cnn(Xw: dict, Xm: dict | None, y: dict, K: int, seed: int, parts):
    import torch
    from torch import nn
    torch.set_num_threads(CNN["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C, Wlen = Xw["fit"].shape[1], Xw["fit"].shape[2]
    mem = 0 if Xm is None else Xm["fit"].shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = CNN["width"]
            self.conv = nn.Sequential(nn.Conv1d(C, w, 3, padding=1), nn.ReLU(), nn.Conv1d(w, w, 3, padding=1), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(w * Wlen + mem, CNN["hidden"]), nn.ReLU(), nn.Dropout(CNN["dropout"]),
                                      nn.Linear(CNN["hidden"], K))

        def forward(self, x, m):
            h = self.conv(x).flatten(1)
            return self.head(h if m is None else torch.cat([h, m], 1))

    T = {p: torch.from_numpy(Xw[p].astype(np.float32)) for p in ("fit", *parts)}
    M = {p: None if Xm is None else torch.from_numpy(Xm[p].astype(np.float32)) for p in ("fit", *parts)}
    yf, yt = torch.from_numpy(y["fit"]), torch.from_numpy(y["tune"])
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=CNN["lr"], weight_decay=CNN["weight_decay"])
    lossf = nn.CrossEntropyLoss()

    def logits(p):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(T[p][i:i + 4096], None if M[p] is None else M[p][i:i + 4096])
                              for i in range(0, len(T[p]), 4096)])

    best, state, best_ep, wait, ep = np.inf, None, -1, 0, 0
    n = len(yf)
    for ep in range(CNN["max_epochs"]):
        net.train()
        perm = torch.from_numpy(rng.permutation(n))
        for b in range(0, n, CNN["batch"]):
            i = perm[b:b + CNN["batch"]]
            loss = lossf(net(T["fit"][i], None if M["fit"] is None else M["fit"][i]), yf[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(lossf(logits("tune"), yt))
        if val < best:
            best, state, best_ep, wait = val, copy.deepcopy(net.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= CNN["patience"]:
                break
    net.load_state_dict(state)
    proba = {p: torch.softmax(logits(p), 1).numpy().astype(np.float64) for p in parts}
    return proba, {"best_epoch": best_ep, "epochs_run": ep + 1, "tune_ce": best}


def run_cnn(d: TEPData, keys):
    out_dir = OUT / "cnn"
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/tep_phase2.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out_dir / "meta.json").write_text(json.dumps({
        "git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256,
        "runs": d.runs, "run_classes": list(d.run_cls), "classes": CLASSES, "cnn": CNN, "seed": SEED,
    }, indent=1))

    # Build raw 20-sample windows on demand per fold to keep RAM low (~4 GB instead of ~15 GB)
    starts = np.arange(0, N_GRID - L + 1, STRIDE)

    def raw_windows_for_mask(mask: np.ndarray, m: np.ndarray, s: np.ndarray, idx: np.ndarray) -> np.ndarray:
        """Returns (N_masked, C, L) standardised float32 windows matching d.wrun order."""
        # Map each run to its window positions inside mask
        r_of = d.wrun[mask]
        # Window local index within each 199-window run
        w_global = np.flatnonzero(mask)
        w_local = w_global % len(starts)
        out_arr = np.empty((len(w_global), len(idx), L), dtype=np.float32)
        m_i, s_i = m[idx].astype(np.float32), s[idx].astype(np.float32)
        pos = 0
        # d.wrun is monotonically non-decreasing by run index
        uniq_r, split_pts = np.unique(r_of, return_index=True)
        split_pts = list(split_pts) + [len(r_of)]
        for ui, r_i in enumerate(uniq_r):
            a, b = split_pts[ui], split_pts[ui + 1]
            _, raw = d.raw(d.runs[int(r_i)])
            raw_i = ((raw[:, idx].astype(np.float32) - m_i) / s_i)  # (2000, C)
            locs = w_local[a:b]
            for j, lw in enumerate(locs):
                st = int(starts[lw])
                out_arr[pos + j] = raw_i[st:st + L].T
            pos += (b - a)
        return out_arr

    for k in keys:
        t0 = time.time()
        fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "indist", k)
        ctx = tep_exp.prepare(d, fit_runs, tune_runs, evals, classes, with_normal=False)
        parts = ("tune", "test")
        y, K, m, s, idx = ctx["y"], ctx["K"], ctx["m"], ctx["s"], ctx["idx"]
        # Assert bit-equality of shared parts with Phase 1
        p1 = dict(np.load(ROOT / f"paper/results/tep/indist/fold{k}.npz"))
        assert np.array_equal(p1["anomaly_test"], ctx["anomaly"]["test"]), "CNN shared gate differs from Phase 1"
        assert np.array_equal(p1["novel_test"], ctx["novel"]["test"]), "CNN shared novelty differs from Phase 1"

        Xw = {p: raw_windows_for_mask(ctx["masks"][p], m, s, idx) for p in ("fit", "tune", "test")}
        out = {"y_test": y["test"], "run_test": d.wrun[ctx["masks"]["test"]],
               "anomaly_test": ctx["anomaly"]["test"], "novel_test": ctx["novel"]["test"]}
        log = {"fold": k, "classes": classes, "cnn": CNN, "arms": {}, "training": {}}
        for cell in ("all_W", "all_WM"):
            tc = time.time()
            Xm = None if cell == "all_W" else {
                p: np.nan_to_num(exp0.z_onset(d, s, idx, ctx["masks"][p]), nan=0.0) for p in ("fit", "tune", "test")
            }
            pr, tr = train_tep_cnn(Xw, Xm, y, K, SEED, parts)
            T = fit_temperature(pr["tune"], y["tune"])
            cal = {p: softmax_temperature(pr[p], T) for p in parts}
            name = f"CNN_{cell}"
            tune_apply(name, {p: cal[p].max(1) for p in parts}, {p: cal[p].argmax(1) for p in parts},
                       ctx, out, log["arms"])
            log["training"][name] = {**tr, "temperature": T, "seconds": round(time.time() - tc)}
            print(f"tep_p2 cnn fold {k} {name}: epochs {tr['epochs_run']} (best {tr['best_epoch']}), {time.time() - tc:.0f} s", flush=True)
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(out_dir / f"fold{k}.npz", **out)
        (out_dir / f"fold{k}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"tep_p2 cnn fold {k} done in {log['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("onset", "mag", "cnn"))
    ap.add_argument("--keys", nargs="*")
    a = ap.parse_args()
    d = TEPData()
    if a.part == "onset":
        run_onset_sp(d, [int(x) for x in (a.keys or range(5))])
    elif a.part == "mag":
        run_mag(d, a.keys or ["M1", "M2"])
    else:
        run_cnn(d, [int(x) for x in (a.keys or range(5))])


if __name__ == "__main__":
    main()
