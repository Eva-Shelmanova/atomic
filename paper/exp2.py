#!/usr/bin/env python3
"""Experiment 2: onset detection and downstream diagnosis under instrument noise (PROTOCOL section 5, A7, A17).

    uv run python -I paper/exp2.py main [--folds 0 1 2 3 4]
    uv run python -I paper/exp2.py sens [--folds 0 1 2 3 4]

Conditions:
  - Noise multipliers m in {0, 0.5, 1.0, 2.0} plus m=1 with linear drift and 1 % channel dropout (m1_dd).
  - Random steady-state prefix L ~ U{5..60} per run.
  - Training regimes: clean_train (fit on m=0, test on all noise levels) and noisy_train (fit & test at same noise).
  - Onset detectors: oracle true onset, frozen thesis 1 % relative-threshold detector (thesis_rel1),
    and noise-robust causal top-5 z-score detector with k_persist=2 (robust_z).
  - Classifiers: MSP_82_W, MSP_82_WM, MSP_82_WM_smooth (prefix-mean memory reference).
  - Sensitivity runs at m=1: include SLBIC/1-25, include 7 start-up artefact channels in onset detector,
    and plant-measurable channels only (67 channels).

Holdout runs are never read. Outputs go to paper/results/exp2/.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
from exp_baselines import TARGETS, pick, sweep  # noqa: E402

from atomic.diagnostics.channels import default_registry  # noqa: E402
from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402
from atomic.diagnostics.novelty import AnomalyGate, fit_novelty  # noqa: E402
from atomic.diagnostics.nppad import NPPADDataset  # noqa: E402
from atomic.diagnostics.onset import stationary_points  # noqa: E402

OUT = ROOT / "paper/results/exp2"
SEED = 42
L, STRIDE, ONSET_K = exp0.L, exp0.STRIDE, exp0.ONSET_K  # 12, 6, (3, 6, 12)
ARTEFACT7 = ("WECS", "HTR", "RHMT", "RHFL", "RH", "WCHG", "RBLK")  # PROTOCOL A7
SMOOTH_W = 3  # trailing 3-step mean for smoothed memory endpoints (<= min(ONSET_K)=3, strictly causal)

# Instrument accuracy classes (2-sigma % of calibrated span; Radiation is 20 % relative), from noise_model_proposal.md / A17
NOISE_CLASSES = {
    "pressure":    (1.0,  ("P", "PSGA", "PSGB", "PRB", "PRBA")),
    "temperature": (1.0,  ("TAVG", "THA", "THB", "TCA", "TCB", "TRB")),
    "level":       (2.0,  ("LVPZ", "LSGA", "LSGB", "NSGA", "NSGB", "LVCR", "LWRB", "TKLV")),
    "flow":        (2.0,  ("WRCA", "WRCB", "WFWA", "WFWB", "WSTA", "WSTB", "WHPI", "WECS", "WSPY", "WCSP",
                           "WCFT", "WLPI", "WCHG", "WLD", "WUP", "WRLA", "WRLB")),
    "power":       (2.0,  ("PWNT", "PWR", "QMWT", "TBLD", "QMGA", "QMGB", "HTR", "QRHR", "QFCL")),
    "radiation":   (20.0, ("RM1", "RM2", "RM3", "RM4", "RC87", "RC131", "STRB", "STSG", "STTB", "DTHY", "DWB")),
    "computed":    (5.0,  ("SCMA", "SCMB", "TSAT", "VOL", "VOID", "DNBR", "RRCA", "RRCB", "RRCO", "PPM", "CNH2")),
    "unmeasured":  (5.0,  ("RHBR", "RHMT", "RHFL", "RHRD", "RH", "TF", "TFSB", "TFPK", "TPCT", "FRCL", "FRZR",
                           "MH2", "HUP", "RBLK", "SGLK", "MDBR", "MCRT", "MGAS", "TDBR", "TSLP", "TCRT")),
}
RAD_SET = frozenset(NOISE_CLASSES["radiation"][1])
UNMEASURED_SET = frozenset(NOISE_CLASSES["unmeasured"][1])
CONDITIONS = (
    ("m0", 0.0, False),
    ("m0.5", 0.5, False),
    ("m1", 1.0, False),
    ("m2", 2.0, False),
    ("m1_dd", 1.0, True),
)


def build_channel_specs(channels: tuple[str, ...]):
    reg = default_registry()
    obs = set(reg.observable())
    seen, acc = {}, {}
    for cls_name, (a, names) in NOISE_CLASSES.items():
        for nm in names:
            assert nm not in seen, f"duplicate channel in NOISE_CLASSES: {nm}"
            seen[nm] = cls_name
            acc[nm] = a
    assert set(seen) == obs, f"NOISE_CLASSES mismatch with observable(): diff={set(seen) ^ obs}"
    a_pct = np.array([acc.get(c, 0.0) for c in channels], dtype=np.float64)
    is_rad = np.array([c in RAD_SET for c in channels], dtype=bool)
    is_unmeas = np.array([c in UNMEASURED_SET for c in channels], dtype=bool)
    return a_pct, is_rad, is_unmeas


def run_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode()).digest()[:8], "little")


def prefix_length(run_id: str) -> int:
    rng = np.random.default_rng(run_seed(f"exp2-prefix-{run_id}"))
    return int(rng.integers(5, 61))  # U{5..60} inclusive


def compute_span(raws: dict[str, np.ndarray], fit_runs: list[str], n_ch: int) -> np.ndarray:
    arr = np.concatenate([raws[r] for r in fit_runs], axis=0)
    span = np.percentile(arr, 99.9, axis=0) - np.percentile(arr, 0.1, axis=0)
    return np.where(span < 1e-12, 0.0, span)


def corrupt_trace(
    raw: np.ndarray, pref_len: int, span: np.ndarray, a_pct: np.ndarray, is_rad: np.ndarray,
    m: float, drift_dropout: bool, seed_tag: str,
) -> np.ndarray:
    """Prepend pref_len copies of raw[0], then add per-channel noise (and optional drift + 1 % dropout)."""
    pref = np.concatenate([np.repeat(raw[:1], pref_len, axis=0), raw], axis=0).astype(np.float64)
    T, C = pref.shape
    if m == 0.0 and not drift_dropout:
        return pref
    rng = np.random.default_rng(run_seed(seed_tag))
    if m > 0.0:
        # Additive Gaussian for non-radiation channels: sigma = m * (a / 200) * span
        add = ~is_rad
        sig = m * (a_pct[add] / 200.0) * span[add]
        if sig.any():
            pref[:, add] += rng.normal(0.0, sig[None, :], size=(T, int(add.sum())))
        # Multiplicative log-normal for radiation channels with 1 % span near-zero floor
        if is_rad.any():
            rad_idx = np.flatnonzero(is_rad)
            for c in rad_idx:
                if span[c] <= 0.0:
                    continue
                floor = 0.01 * span[c]
                s_log = m * np.log(1.0 + a_pct[c] / 100.0) / 2.0
                v = pref[:, c]
                small = np.abs(v) < floor
                v_out = v.copy()
                if (~small).any():
                    v_out[~small] = v[~small] * np.exp(rng.normal(0.0, s_log, size=int((~small).sum())))
                if small.any():
                    v_out[small] = v[small] + rng.normal(0.0, m * (a_pct[c] / 200.0) * floor, size=int(small.sum()))
                pref[:, c] = v_out
    if drift_dropout:
        t_frac = np.linspace(0.0, 1.0, T)[:, None]
        signs = rng.choice([-1.0, 1.0], size=C)
        # Drift: linear ramp to +/- a % of span (or multiplicative exp(+/- ln(1+a)) for radiation)
        add = ~is_rad
        pref[:, add] += t_frac * (signs[add] * (a_pct[add] / 100.0) * span[add])[None, :]
        for c in np.flatnonzero(is_rad):
            if span[c] > 0.0:
                pref[:, c] *= np.exp(t_frac[:, 0] * signs[c] * np.log(1.0 + a_pct[c] / 100.0))
        # Dropout: each channel freezes from a random step with probability 1 % per run
        drop = rng.random(C) < 0.01
        for c in np.flatnonzero(drop):
            td = int(rng.integers(1, T))
            pref[td:, c] = pref[td - 1, c]
    return pref


# ---------------------------------------------------------------- causal onset detectors
def detect_thesis_rel1(pref: np.ndarray, gate: AnomalyGate, lookback: int = 6) -> tuple[int, int]:
    """Frozen thesis stationary-point detector: returns (t_detect, t_anchor). (-1, -1) if never triggered."""
    st = stationary_points(pref, gate, start=0, lookback=lookback)
    bad = np.flatnonzero(~st)
    if len(bad) == 0:
        return -1, -1
    td = int(bad[0])
    return td, max(0, td - 1)


def robust_z_scores(pref: np.ndarray, mon_idx: np.ndarray, sigma: np.ndarray, top_k: int = 5) -> np.ndarray:
    """Strictly causal top-k mean squared z-score comparing trailing 3-step mean to running prefix mean.
    Returns scores array of length T (0.0 for t < 4)."""
    T = len(pref)
    scores = np.zeros(T, dtype=np.float64)
    if T < 5:
        return scores
    X = pref[:, mon_idx]
    csum = np.cumsum(X, axis=0)
    k = min(top_k, len(mon_idx))
    inv_sig2 = 1.0 / (sigma ** 2)
    for t in range(4, T):
        # Trailing 3 steps: t-2, t-1, t; running baseline: 0 .. t-3 (n_base = t-2 >= 2)
        n_b = t - 2
        m_cur = (csum[t] - csum[t - 3]) / 3.0
        m_base = csum[t - 3] / n_b
        var_fac = 1.0 / 3.0 + 1.0 / n_b
        z2 = ((m_cur - m_base) ** 2) * inv_sig2 / var_fac
        if k < len(z2):
            scores[t] = float(np.partition(z2, -k)[-k:].mean())
        else:
            scores[t] = float(z2.mean())
    return scores


def detect_from_scores(scores: np.ndarray, threshold: float, k_persist: int = 2) -> tuple[int, int]:
    """First step t >= 4 with k_persist consecutive scores > threshold. Anchor is strictly before trigger."""
    run = 0
    for t in range(4, len(scores)):
        run = run + 1 if scores[t] > threshold else 0
        if run >= k_persist:
            # First trigger step is t - k_persist + 1; its trailing 3-step window starts at t - k_persist - 1
            anchor = max(0, t - k_persist - 2)
            return t, anchor
    return -1, -1


def fit_robust_detector(
    fit_prefs: list[tuple[np.ndarray, int]], tune_prefs: list[tuple[np.ndarray, int]],
    mon_idx: np.ndarray, span: np.ndarray, a_pct: np.ndarray, m_train: float, k_persist: int = 2,
) -> tuple[np.ndarray, float]:
    """Fit per-channel prefix noise scale on fitting prefixes and threshold on tuning prefixes (<= 1 % FA)."""
    if m_train == 0.0:
        # Clean training: use documented nominal m=1 instrument accuracy spec for scale (no test peeking)
        sigma = np.maximum((a_pct[mon_idx] / 200.0) * span[mon_idx], 1e-4 * np.maximum(span[mon_idx], 1.0))
        # Calibrate threshold analytically via simulated Gaussian prefixes matching nominal spec on fitting prefix lengths
        rng = np.random.default_rng(20261221)
        max_s = []
        for _, Lr in tune_prefs:
            syn = rng.normal(0.0, 1.0, size=(Lr + 1, len(mon_idx)))
            sc = robust_z_scores(syn, np.arange(len(mon_idx)), np.ones(len(mon_idx)))
            if Lr >= 4 + k_persist - 1:
                pair = np.minimum(sc[4:Lr], sc[5:Lr + 1]) if k_persist == 2 else sc[4:Lr + 1]
                max_s.append(float(pair.max()) if len(pair) else 0.0)
        thr = float(np.quantile(max_s, 0.99)) if max_s else 10.0
        return sigma, thr
    # Noisy training: estimate per-channel noise std from step-to-step differences inside fitting prefixes
    diffs = np.concatenate([np.diff(p[:Lr + 1, mon_idx], axis=0) for p, Lr in fit_prefs], axis=0)
    sigma = diffs.std(axis=0) / np.sqrt(2.0)
    sigma = np.maximum(sigma, 1e-4 * np.maximum(span[mon_idx], 1.0))
    # Tune threshold on tuning prefixes for <= 1 % per-run false-onset rate
    max_s = []
    for p, Lr in tune_prefs:
        sc = robust_z_scores(p[:Lr + 1], mon_idx, sigma)
        if Lr >= 4 + k_persist - 1:
            pair = np.minimum(sc[4:Lr], sc[5:Lr + 1]) if k_persist == 2 else sc[4:Lr + 1]
            max_s.append(float(pair.max()) if len(pair) else 0.0)
    thr = float(np.quantile(max_s, 0.99)) if max_s else 10.0
    return sigma, thr


# ---------------------------------------------------------------- feature extraction from prefixed trace
def trace_window_features(
    pref: np.ndarray, t_true: int, t_anchor: int, t_detect: int,
    m_ch: np.ndarray, s_ch: np.ndarray, ch_idx: np.ndarray,
):
    """Extract standardized window (gen7), raw onset memory (WM), and smoothed onset memory (WM_smooth)
    for all post-fault windows starting at t_true + 0, 6, 12, ... Returns (Xg, Xon_raw, Xon_sm, eligible, t_since_s)."""
    T = len(pref)
    starts = np.arange(t_true, T - L + 1, STRIDE)
    ends = starts + L - 1
    nw = len(starts)
    C = len(ch_idx)
    if nw == 0:
        return (np.zeros((0, C * 7)), np.zeros((0, C * 3)), np.zeros((0, C * 3)),
                np.zeros(0, bool), np.zeros(0, int))
    m_i, s_i = m_ch[ch_idx], s_ch[ch_idx]
    Xraw = pref[:, ch_idx]
    # Window gen7 features (same 7 stats as exp0: first, last, mean, std, min, max, slope)
    Xg = np.empty((nw, C, 7), dtype=np.float64)
    tc = np.arange(L, dtype=np.float64) - (L - 1) / 2.0
    tc_ss = float((tc ** 2).sum())
    for i, st in enumerate(starts):
        w = Xraw[st:st + L]
        Xg[i, :, 0] = (w[0] - m_i) / s_i
        Xg[i, :, 1] = (w[-1] - m_i) / s_i
        Xg[i, :, 2] = (w.mean(0) - m_i) / s_i
        Xg[i, :, 3] = w.std(0) / s_i
        Xg[i, :, 4] = (w.min(0) - m_i) / s_i
        Xg[i, :, 5] = (w.max(0) - m_i) / s_i
        Xg[i, :, 6] = ((tc[:, None] * w).sum(0) / tc_ss) / s_i
    Xg = Xg.reshape(nw, -1)

    Xon_r = np.full((nw, C, 3), np.nan, dtype=np.float64)
    Xon_s = np.full((nw, C, 3), np.nan, dtype=np.float64)
    elig = np.zeros(nw, dtype=bool)
    if t_anchor >= 0 and t_detect >= 0:
        elig = ends >= t_detect
        base_r = Xraw[t_anchor]
        base_s = Xraw[:t_anchor + 1].mean(0)
        for j, k in enumerate(ONSET_K):
            te = t_anchor + k
            if te < T:
                seen = elig & (te <= ends)
                if seen.any():
                    Xon_r[seen, :, j] = (Xraw[te] - base_r) / s_i
                    Xon_s[seen, :, j] = (Xraw[max(0, te - SMOOTH_W + 1):te + 1].mean(0) - base_s) / s_i
    t_since = ((ends - t_true) * 10).astype(np.int32)
    return Xg, Xon_r.reshape(nw, -1), Xon_s.reshape(nw, -1), elig, t_since


def check_exp2_causality(raws: dict[str, np.ndarray], runs: list[str], span, a_pct, is_rad, ch_idx):
    """Guard 3 check: corrupting samples after step t cannot alter robust_z_scores[:t+1] or window features."""
    rng = np.random.default_rng(20261221)
    m_ch = np.zeros(len(span))
    s_ch = np.maximum(span, 1.0)
    sigma = np.maximum(0.01 * span[ch_idx], 1.0)
    for r in rng.choice(runs, min(10, len(runs)), replace=False):
        Lr = prefix_length(str(r))
        pref = corrupt_trace(raws[str(r)], Lr, span, a_pct, is_rad, 1.0, False, f"g3-{r}")
        sc0 = robust_z_scores(pref, ch_idx, sigma)
        Xg0, Xr0, Xs0, _, _ = trace_window_features(pref, Lr, Lr, Lr, m_ch, s_ch, ch_idx)
        for t in rng.choice(np.arange(Lr + L, len(pref) - 1), 3, replace=False):
            bad = pref.copy()
            bad[t + 1:] = rng.normal(0, 1e6, bad[t + 1:].shape)
            sc1 = robust_z_scores(bad, ch_idx, sigma)
            assert np.allclose(sc0[:t + 1], sc1[:t + 1], rtol=1e-10, atol=1e-12), "guard 3: robust_z leaks future"
            Xg1, Xr1, Xs1, _, _ = trace_window_features(bad, Lr, Lr, Lr, m_ch, s_ch, ch_idx)
            w_ok = (Lr + np.arange(len(Xg0)) * STRIDE + L - 1) <= t
            assert np.allclose(Xg0[w_ok], Xg1[w_ok], equal_nan=True), "guard 3: gen7 leaks future"
            assert np.array_equal(Xr0[w_ok], Xr1[w_ok], equal_nan=True), "guard 3: raw memory leaks future"
            assert np.array_equal(Xs0[w_ok], Xs1[w_ok], equal_nan=True), "guard 3: smooth memory leaks future"


# ---------------------------------------------------------------- run engine
def load_nppad_raws(exclude_slbic125: bool = True):
    folds_j = json.loads((ROOT / "paper/splits/folds.json").read_text())
    holdout = set(folds_j["holdout"])
    excl = set(exp0.exclude_a5())
    ds = NPPADDataset()
    labels = json.loads((ds.directory / "labels.json").read_text())
    channels = tuple(ds.channels)
    folds = [[r for r in folds_j["folds"][str(k)] if r not in excl] for k in range(5)]
    if exclude_slbic125:
        slbic125 = {r for r, m in labels.items() if m["scenario"] == "SLBIC" and 1 <= int(m["severity"]) <= 25}
        folds = [[r for r in f if r not in slbic125] for f in folds]
    dev_runs = [r for f in folds for r in f]
    # Normal probe run for secondary check (PROTOCOL section 5)
    normal_runs = [r for r, m in labels.items() if m["scenario"] == "Normal" and r not in holdout]
    raws = {}
    for r in dev_runs + normal_runs:
        assert r not in holdout, "guard 1: holdout run accessed"
        _, raw = ds.run_raw(r)
        raws[r] = raw.astype(np.float64)
    cls_of = {r: labels[r]["scenario"] for r in dev_runs}
    classes = sorted({cls_of[r] for r in dev_runs})
    return channels, folds, raws, cls_of, classes, normal_runs


def evaluate_fold(
    fold_k: int, folds, raws, cls_of, classes, normal_runs, channels, a_pct, is_rad, is_unmeas,
    conditions, regimes, plant_only: bool = False, inc_artefact7: bool = False,
):
    reg = default_registry()
    obs_names = set(reg.observable())
    fit_runs = [r for j in range(5) if j not in (fold_k, (fold_k + 1) % 5) for r in folds[j]]
    tune_runs = list(folds[(fold_k + 1) % 5])
    test_runs = list(folds[fold_k])
    cls_i = {c: i for i, c in enumerate(classes)}

    # Per-fold channel span & clean normalisation on fitting runs only
    span = compute_span(raws, fit_runs, len(channels))
    fit_cat = np.concatenate([raws[r] for r in fit_runs], axis=0)
    m_ch = fit_cat.mean(0)
    s_ch = fit_cat.std(0)
    active = np.array([c in obs_names for c in channels], dtype=bool) & (s_ch > 1e-6)
    if plant_only:
        active &= ~is_unmeas
    ch_idx = np.flatnonzero(active)
    mon_mask = active.copy()
    if not inc_artefact7:
        mon_mask &= ~np.array([c in ARTEFACT7 for c in channels], dtype=bool)
    mon_idx = np.flatnonzero(mon_mask)
    drift_names = () if inc_artefact7 else ARTEFACT7
    gate = AnomalyGate(ch_idx, tuple(channels[i] for i in ch_idx), rel_threshold=0.01,
                       max_quiet_channels=0, abs_floor=1e-3, drift_channels=drift_names)

    # Helper to build prefixed & corrupted traces for a condition
    def make_prefs(run_list, cond_name, m_val, dd):
        out_p = []
        for r in run_list:
            Lr = prefix_length(r)
            p = corrupt_trace(raws[r], Lr, span, a_pct, is_rad, m_val, dd, f"exp2-{cond_name}-{r}")
            out_p.append((r, p, Lr))
        return out_p

    # Helper to stack features for a list of (run, pref, Lr) with oracle true onset
    def stack_true(prefs):
        Xg_l, Xr_l, Xs_l, y_l, ri_l, ts_l = [], [], [], [], [], []
        for i, (r, p, Lr) in enumerate(prefs):
            xg, xr, xs, _, ts = trace_window_features(p, Lr, Lr, Lr, m_ch, s_ch, ch_idx)
            Xg_l.append(xg); Xr_l.append(xr); Xs_l.append(xs)
            y_l.append(np.full(len(xg), cls_i[cls_of[r]], dtype=np.int16))
            ri_l.append(np.full(len(xg), i, dtype=np.int32))
            ts_l.append(ts)
        return (np.concatenate(Xg_l), np.concatenate(Xr_l), np.concatenate(Xs_l),
                np.concatenate(y_l), np.concatenate(ri_l), np.concatenate(ts_l))

    # Helper to fit the 3 GBM classifiers + thresholds for a given training condition
    def fit_bundle(cond_name, m_val, dd):
        fit_p = make_prefs(fit_runs, cond_name, m_val, dd)
        tune_p = make_prefs(tune_runs, cond_name, m_val, dd)
        Xg_f, Xr_f, Xs_f, y_f, _, _ = stack_true(fit_p)
        Xg_t, Xr_t, Xs_t, y_t, _, _ = stack_true(tune_p)
        sigma, thr_z = fit_robust_detector([(p, Lr) for _, p, Lr in fit_p], [(p, Lr) for _, p, Lr in tune_p],
                                           mon_idx, span, a_pct, m_val)
        bundle = {"sigma": sigma, "thr_z": thr_z, "models": {}}
        for cell, Xf, Xt in (
            ("82_W", Xg_f, Xg_t),
            ("82_WM", np.concatenate([Xg_f, Xr_f], 1), np.concatenate([Xg_t, Xr_t], 1)),
            ("82_WM_smooth", np.concatenate([Xg_f, Xs_f], 1), np.concatenate([Xg_t, Xs_t], 1)),
        ):
            mdl = make_model("hgb", SEED)
            mdl.fit(Xf, y_f)
            pr_t = mdl.predict_proba(Xt)
            T = fit_temperature(pr_t, y_t)
            cal_t = softmax_temperature(pr_t, T)
            sc_t, pd_t = cal_t.max(1), cal_t.argmax(1)
            pts = sweep(sc_t, pd_t != y_t, np.ones(len(y_t), dtype=bool))
            th = {}
            for tgt in TARGETS:
                (cv, rk, val), feas = pick(pts, tgt)
                th[str(tgt)] = {"threshold": val, "tune_cov": cv, "tune_risk": rk, "feasible": feas}
            bundle["models"][cell] = {"mdl": mdl, "T": T, "th": th}
        return bundle

    # Helper to evaluate a bundle on a test condition across all 3 onset modes (true, thesis_rel1, robust_z)
    def eval_bundle(bundle, cond_name, m_val, dd, prefix_key: str, out_arrays: dict, log_dict: dict):
        test_p = make_prefs(test_runs, cond_name, m_val, dd)
        sigma, thr_z = bundle["sigma"], bundle["thr_z"]
        # Run both causal onset detectors on test runs
        td_rel, ta_rel, td_z, ta_z, t_trues = [], [], [], [], []
        for r, p, Lr in test_p:
            t_trues.append(Lr)
            d1, a1 = detect_thesis_rel1(p, gate)
            td_rel.append(d1); ta_rel.append(a1)
            sc = robust_z_scores(p, mon_idx, sigma)
            d2, a2 = detect_from_scores(sc, thr_z, k_persist=2)
            td_z.append(d2); ta_z.append(a2)
        t_trues = np.array(t_trues, dtype=np.int32)
        out_arrays[f"{prefix_key}__t_true"] = t_trues
        out_arrays[f"{prefix_key}__rel1__t_detect"] = np.array(td_rel, dtype=np.int32)
        out_arrays[f"{prefix_key}__rel1__t_anchor"] = np.array(ta_rel, dtype=np.int32)
        out_arrays[f"{prefix_key}__robz__t_detect"] = np.array(td_z, dtype=np.int32)
        out_arrays[f"{prefix_key}__robz__t_anchor"] = np.array(ta_z, dtype=np.int32)

        # Normal run secondary check
        norm_res = {}
        for nr in normal_runs:
            Lr = prefix_length(nr)
            npref = corrupt_trace(raws[nr], Lr, span, a_pct, is_rad, m_val, dd, f"exp2-{cond_name}-{nr}")
            nd1, _ = detect_thesis_rel1(npref, gate)
            nd2, _ = detect_from_scores(robust_z_scores(npref, mon_idx, sigma), thr_z, k_persist=2)
            norm_res[nr] = {"L": Lr, "rel1_detect": nd1, "robz_detect": nd2}
        log_dict[prefix_key] = {"thr_z": thr_z, "normal_probe": norm_res}

        # Score downstream classifiers under each onset mode
        for mode, tds, tas in (
            ("true", t_trues, t_trues),
            ("rel1", td_rel, ta_rel),
            ("robz", td_z, ta_z),
        ):
            Xg_l, Xr_l, Xs_l, el_l, y_l, ri_l, ts_l = [], [], [], [], [], [], []
            for i, (r, p, Lr) in enumerate(test_p):
                xg, xr, xs, el, ts = trace_window_features(p, Lr, int(tas[i]), int(tds[i]), m_ch, s_ch, ch_idx)
                Xg_l.append(xg); Xr_l.append(xr); Xs_l.append(xs); el_l.append(el)
                y_l.append(np.full(len(xg), cls_i[cls_of[r]], dtype=np.int16))
                ri_l.append(np.full(len(xg), i, dtype=np.int32))
                ts_l.append(ts)
            Xg = np.concatenate(Xg_l); Xr = np.concatenate(Xr_l); Xs = np.concatenate(Xs_l)
            el = np.concatenate(el_l)
            if mode == "true":
                out_arrays[f"{prefix_key}__y"] = np.concatenate(y_l)
                out_arrays[f"{prefix_key}__run_i"] = np.concatenate(ri_l)
                out_arrays[f"{prefix_key}__t_since"] = np.concatenate(ts_l)
            out_arrays[f"{prefix_key}__{mode}__elig"] = el
            for cell, X in (
                ("82_W", Xg),
                ("82_WM", np.concatenate([Xg, Xr], 1)),
                ("82_WM_smooth", np.concatenate([Xg, Xs], 1)),
            ):
                b = bundle["models"][cell]
                cal = softmax_temperature(b["mdl"].predict_proba(X), b["T"])
                sc, pd = cal.max(1), cal.argmax(1)
                out_arrays[f"{prefix_key}__{mode}__{cell}__pred"] = pd.astype(np.int16)
                for tgt in TARGETS:
                    th = b["th"][str(tgt)]["threshold"]
                    out_arrays[f"{prefix_key}__{mode}__{cell}__{tgt}__diag"] = el & (sc >= th)

    out_arrays = {"test_run_y": np.array([cls_i[cls_of[r]] for r in test_runs], dtype=np.int16)}
    log_dict = {"fold": fold_k, "n_channels": len(ch_idx), "n_monitored": len(mon_idx),
                "test_runs": test_runs, "runs": {}}

    clean_bundle = None
    if "clean" in regimes:
        tc = time.time()
        clean_bundle = fit_bundle("m0", 0.0, False)
        print(f"exp2 fold {fold_k} clean_train fit: {time.time() - tc:.0f} s", flush=True)
        for cname, mv, dd in conditions:
            eval_bundle(clean_bundle, cname, mv, dd, f"clean__{cname}", out_arrays, log_dict["runs"])
    if "noisy" in regimes:
        for cname, mv, dd in conditions:
            if cname == "m0":
                continue
            tc = time.time()
            nb = fit_bundle(cname, mv, dd)
            eval_bundle(nb, cname, mv, dd, f"noisy__{cname}", out_arrays, log_dict["runs"])
            print(f"exp2 fold {fold_k} noisy_train {cname}: {time.time() - tc:.0f} s", flush=True)
    return out_arrays, log_dict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=("main", "sens"))
    ap.add_argument("--folds", nargs="*", type=int, default=list(range(5)))
    a = ap.parse_args()

    channels, folds, raws, cls_of, classes, normal_runs = load_nppad_raws(exclude_slbic125=True)
    a_pct, is_rad, is_unmeas = build_channel_specs(channels)
    # Guard 3 check
    fit0 = [r for j in (2, 3, 4) for r in folds[j]]
    span0 = compute_span(raws, fit0, len(channels))
    obs_set = set(default_registry().observable())
    ch0 = np.flatnonzero([c in obs_set and span0[i] > 0 for i, c in enumerate(channels)])
    check_exp2_causality(raws, folds[0], span0, a_pct, is_rad, ch0)

    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/exp2.py"],
                                cwd=ROOT, capture_output=True, text=True).stdout.strip()

    if a.part == "main":
        out_dir = OUT / "main"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "meta.json").write_text(json.dumps({
            "git_commit": commit, "code_uncommitted": bool(dirty), "classes": classes,
            "conditions": [c[0] for c in CONDITIONS], "seed": SEED, "artefact7": ARTEFACT7,
        }, indent=1))
        for k in a.folds:
            t0 = time.time()
            arr, log = evaluate_fold(k, folds, raws, cls_of, classes, normal_runs, channels,
                                     a_pct, is_rad, is_unmeas, CONDITIONS, ("clean", "noisy"))
            log["seconds"] = round(time.time() - t0)
            np.savez_compressed(out_dir / f"fold{k}.npz", **arr)
            (out_dir / f"fold{k}.json").write_text(json.dumps(log, indent=1))
            print(f"exp2 main fold {k} done in {log['seconds']} s", flush=True)
    else:
        # Three sensitivity runs at m=1: inc_slbic125, inc_artefact7, plant_only
        m1 = (("m1", 1.0, False),)
        specs = [
            ("inc_slbic125", False, False, False),
            ("inc_artefact7", True, False, True),
            ("plant_only", True, True, False),
        ]
        for sname, excl_slbic, plant_only, inc_art in specs:
            out_dir = OUT / f"sens_{sname}"
            out_dir.mkdir(parents=True, exist_ok=True)
            ch_s, fl_s, rw_s, cl_s, cls_s, nr_s = load_nppad_raws(exclude_slbic125=excl_slbic)
            (out_dir / "meta.json").write_text(json.dumps({
                "git_commit": commit, "code_uncommitted": bool(dirty), "classes": cls_s,
                "sensitivity": sname, "seed": SEED,
            }, indent=1))
            for k in a.folds:
                t0 = time.time()
                arr, log = evaluate_fold(k, fl_s, rw_s, cl_s, cls_s, nr_s, ch_s,
                                         a_pct, is_rad, is_unmeas, m1, ("clean", "noisy"),
                                         plant_only=plant_only, inc_artefact7=inc_art)
                log["seconds"] = round(time.time() - t0)
                np.savez_compressed(out_dir / f"fold{k}.npz", **arr)
                (out_dir / f"fold{k}.json").write_text(json.dumps(log, indent=1))
                print(f"exp2 sens {sname} fold {k} done in {log['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
