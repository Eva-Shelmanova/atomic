#!/usr/bin/env python3
"""Petrobras 3W v2.0 Real Offshore Oil-Well External Validity Benchmark (PROTOCOL Addendum A20).

100% real industrial subsea/topside sensor telemetry (WELL-*.parquet only; zero simulated/hand-drawn).
Holdout runs (100 fault, 2 OOD, 118 normal) are never checked out or read.

Three pre-registered real-world benchmarks:
  1. `split`   : Three-tier leakage hierarchy (`win` vs `run` vs `well`) on 415 real dev fault runs.
  2. `boost_b` : Detectability-Aware Conformal Prediction (`DACP_S`/`DACP_A` vs `CONF`/`MCONF`/`MSP`)
                 under real 31:1 fault imbalance + real unseen OOD faults (`class 1`, `class 6`) +
                 7-class real LOFO + 100 out-of-sample real normal runs (`class 0`).
  3. `boost_a` : Causal online onset detection (`robust_z`, `k_persist=2`) + onset-memory fragility
                 & Boost A (`DOM`, `OJM`, `OJM_ENS`, `OJM_GATE`) on real pre-onset offshore transients.

    .venv/bin/python -I paper/w3_exp.py all
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.covariance import LedoitWolf
from sklearn.model_selection import GroupKFold, StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import boost_b as bb  # noqa: E402
import exp_baselines as eb  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

CACHE_PATH = pathlib.Path.home() / "Documents" / "datasets" / "3w_dev_cache.npz"
REPO = pathlib.Path.home() / "Documents" / "datasets" / "3w_repo"
SPLIT_PATH = ROOT / "paper/splits/w3_split.json"
OUT = ROOT / "paper/results/w3"

WIN_LEN = 12   # 12 x 5s = 60s window (same step geometry as NPPAD)
STRIDE = 6     # 6 x 5s = 30s stride
MEM_HS = (6, 12, 24)  # +30s, +60s, +120s post-anchor horizons (5s steps)
SEED = 42
TARGETS_W3 = (0.01, 0.05)  # 1% primary + 5% secondary for natural small-n real well telemetry
TRAIN_CLASSES = [2, 3, 4, 5, 7, 8, 9]
CLS_TO_IDX = {c: i for i, c in enumerate(TRAIN_CLASSES)}
K = len(TRAIN_CLASSES)


# ---------------------------------------------------------------- loading & guards
def load_cache() -> tuple[dict, dict[int, np.ndarray]]:
    assert CACHE_PATH.exists(), f"Missing {CACHE_PATH}; run w3_fetch_dev.py first."
    split = json.loads(SPLIT_PATH.read_text())
    split_sha = hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()[:16]
    # HARD GUARD: confirm zero holdout files exist on disk in 3w_repo
    holdout_paths = [
        x["path"]
        for k in ("holdout_fault", "holdout_ood", "holdout_normal")
        for x in split[k]
    ]
    present = [p for p in holdout_paths if (REPO / p).exists()]
    assert not present, f"HOLDOUT GUARD VIOLATED: {len(present)} holdout files on disk!"

    z = np.load(CACHE_PATH, allow_pickle=False)
    meta = json.loads(str(z["meta_json"]))
    assert meta["split_sha"] == split_sha, "Split hash mismatch between cache and w3_split.json!"
    Xs = {r["rid"]: z[f"X_{r['rid']}"].astype(np.float32) for r in meta["runs"]}
    return meta, Xs


# ---------------------------------------------------------------- NaN-safe causal features
def fit_scaler_nan(X_list: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit per-channel mean/std strictly on fitting runs, handling real sensor NaNs."""
    cat = np.concatenate(X_list, axis=0)
    n_fin = np.sum(np.isfinite(cat), axis=0)
    mu = np.zeros(cat.shape[1], dtype=np.float64)
    sd = np.ones(cat.shape[1], dtype=np.float64)
    keep = np.zeros(cat.shape[1], dtype=bool)
    for j in range(cat.shape[1]):
        if n_fin[j] >= 20:
            v = cat[:, j][np.isfinite(cat[:, j])]
            m = float(np.mean(v))
            s = float(np.std(v))
            if s > 1e-8:
                mu[j] = m
                sd[j] = s
                keep[j] = True
    return mu, sd, keep


def scale_run(X: np.ndarray, mu: np.ndarray, sd: np.ndarray, keep: np.ndarray) -> np.ndarray:
    # C-contiguous so later reductions do not depend on column-slice strides (A22 Guard 3).
    return np.ascontiguousarray(((X[:, keep] - mu[keep]) / sd[keep]).astype(np.float32))


def fit_hgb_finite(W_fit: np.ndarray, y_fit: np.ndarray, n_classes: int):
    """Fit HGB after dropping columns that are entirely non-finite on the fitting windows (A23).

    sklearn 1.9.1 HistGradientBoosting binning crashes on all-NaN columns. A channel can be
    kept by the raw-trace scaler and still be unobserved in post-onset fitting windows.
    The mask is computed on the fitting matrix only and reused at prediction time.
    """
    mask = np.any(np.isfinite(W_fit), axis=0)
    if not np.any(mask):
        raise RuntimeError("HGB fitting matrix has no finite feature columns")
    clf = make_model("hgb", SEED)
    y_fit = np.asarray(y_fit)
    if len(y_fit) == 0 or int(np.min(y_fit)) < 0 or int(np.max(y_fit)) >= n_classes:
        raise RuntimeError(f"HGB labels must lie in 0..{n_classes - 1}")
    clf.fit(np.ascontiguousarray(W_fit[:, mask]), y_fit)
    return clf, mask, n_classes


def align_proba(proba: np.ndarray, classes: np.ndarray, n_classes: int) -> np.ndarray:
    """Pad HGB probabilities onto the closed label set 0..n_classes-1 (A24).

    Detected-onset fitting windows can omit a class even when that class has fitting runs,
    because the causal detector misses those runs. sklearn then returns one column per seen
    class. Absent classes receive probability 0 and cannot be predicted.
    """
    classes = np.asarray(classes, dtype=int)
    if proba.shape[1] == n_classes and np.array_equal(classes, np.arange(n_classes)):
        return proba
    out = np.zeros((proba.shape[0], n_classes), dtype=np.float64)
    out[:, classes] = proba
    return out


def predict_hgb_finite(clf, mask: np.ndarray, n_classes: int, W: np.ndarray) -> np.ndarray:
    proba = clf.predict_proba(np.ascontiguousarray(W[:, mask]))
    return align_proba(proba, clf.classes_, n_classes)


def z_gen7_nan(W: np.ndarray) -> np.ndarray:
    """NaN-safe 7 window statistics per channel (mean, std, min, max, last, slope, diff_std).
    W has shape (WIN_LEN, C), already standardised on fitting runs. Strictly causal.
    """
    L, C = W.shape
    out = np.full(7 * C, np.nan, dtype=np.float32)
    t_grid = np.arange(L, dtype=np.float64)
    for j in range(C):
        col = W[:, j].astype(np.float64)
        fin = np.isfinite(col)
        nf = int(fin.sum())
        if nf == 0:
            continue
        v = col[fin]
        out[j] = float(np.mean(v))
        out[C + j] = float(np.std(v)) if nf >= 2 else 0.0
        out[2 * C + j] = float(np.min(v))
        out[3 * C + j] = float(np.max(v))
        out[4 * C + j] = float(v[-1])
        if nf >= 2:
            tg = t_grid[fin]
            tm = tg.mean()
            denom = float(np.sum((tg - tm) ** 2))
            out[5 * C + j] = float(np.sum((tg - tm) * (v - v.mean())) / denom) if denom > 0 else 0.0
            # Consecutive differences where both adjacent samples are finite
            both = fin[1:] & fin[:-1]
            if int(both.sum()) >= 1:
                d = col[1:][both] - col[:-1][both]
                out[6 * C + j] = float(np.std(d)) if len(d) >= 2 else 0.0
    return out


def z_mem_smooth_nan(Xz: np.ndarray, anchor: int, end_idx: int) -> np.ndarray:
    """Strictly causal smoothed event-onset memory at horizons MEM_HS (+30s, +60s, +120s).
    Baseline = nanmean of up to 12 steps ending at anchor (60s causal pre-onset mean).
    Endpoint at anchor + h = trailing 3-step nanmean (15s) if end_idx >= anchor + h else NaN.
    """
    C = Xz.shape[1]
    out = np.full(len(MEM_HS) * C, np.nan, dtype=np.float32)
    b0 = max(0, anchor - 12)
    b1 = min(len(Xz), anchor + 1)
    if b1 <= b0:
        return out
    base_slice = Xz[b0:b1]
    fin_b = np.sum(np.isfinite(base_slice), axis=0)
    base = np.where(fin_b > 0, np.nansum(base_slice, axis=0) / np.maximum(fin_b, 1), np.nan)
    for hi, h in enumerate(MEM_HS):
        idx = anchor + h
        if end_idx >= idx and idx < len(Xz):
            e0 = max(0, idx - 2)
            ep_slice = Xz[e0 : idx + 1]
            fin_e = np.sum(np.isfinite(ep_slice), axis=0)
            ep = np.where(fin_e > 0, np.nansum(ep_slice, axis=0) / np.maximum(fin_e, 1), np.nan)
            out[hi * C : (hi + 1) * C] = (ep - base).astype(np.float32)
    return out


def extract_windows(
    runs: list[dict],
    Xs: dict[int, np.ndarray],
    mu: np.ndarray,
    sd: np.ndarray,
    keep: np.ndarray,
    mode: str = "post",
    anchors: dict[int, int] | None = None,
    include_mem: bool = False,
    include_tau: bool = False,
) -> dict[str, np.ndarray]:
    """Extract causal windows from runs.
    mode='post'   : fault windows ending strictly at or after onset (end >= onset).
    mode='normal' : all windows of normal runs (or pre-onset windows of fault runs with end < onset).
    mode='detected': windows starting from detected anchor (end >= anchor + 1).
    """
    feats_w, feats_m, taus, ys, rids, ends = [], [], [], [], [], []
    for r in runs:
        Xz = scale_run(Xs[r["rid"]], mu, sd, keep)
        T = len(Xz)
        if T < WIN_LEN:
            continue
        onset = r["onset"]
        if mode == "post":
            w_starts = [s for s in range(0, T - WIN_LEN + 1, STRIDE) if (s + WIN_LEN - 1) >= onset]
        elif mode == "normal":
            if r["kind"] == "normal":
                w_starts = list(range(0, T - WIN_LEN + 1, STRIDE))
            else:
                w_starts = [s for s in range(0, T - WIN_LEN + 1, STRIDE) if (s + WIN_LEN - 1) < onset]
        elif mode == "detected":
            anc = anchors[r["rid"]]
            if anc < 0:
                continue
            w_starts = [s for s in range(0, T - WIN_LEN + 1, STRIDE) if (s + WIN_LEN - 1) >= anc]
        else:
            raise ValueError(mode)

        anc_use = anchors[r["rid"]] if (anchors is not None and r["rid"] in anchors) else max(0, onset)
        y_val = CLS_TO_IDX.get(r["cls"], -1)
        for s in w_starts:
            e = s + WIN_LEN - 1
            feats_w.append(z_gen7_nan(Xz[s : e + 1]))
            if include_mem:
                feats_m.append(z_mem_smooth_nan(Xz, anc_use, e))
            if include_tau:
                taus.append(float(e - anc_use))
            ys.append(y_val)
            rids.append(r["rid"])
            ends.append(e)

    if not feats_w:
        C = int(keep.sum())
        return {
            "W": np.empty((0, 7 * C), np.float32),
            "M": np.empty((0, len(MEM_HS) * C), np.float32) if include_mem else None,
            "tau": np.empty((0, 1), np.float32) if include_tau else None,
            "y": np.empty((0,), np.int32),
            "rid": np.empty((0,), np.int32),
            "end": np.empty((0,), np.int32),
        }
    return {
        "W": np.stack(feats_w, axis=0),
        "M": np.stack(feats_m, axis=0) if include_mem else None,
        "tau": np.array(taus, np.float32)[:, None] if include_tau else None,
        "y": np.array(ys, np.int32),
        "rid": np.array(rids, np.int32),
        "end": np.array(ends, np.int32),
    }


def verify_causality(meta: dict, Xs: dict[int, np.ndarray]) -> dict:
    """Guard 3: perturb future samples strictly after end_idx and verify bit-identical features."""
    fault_runs = [r for r in meta["runs"] if r["kind"] == "fault" and r["pre_len"] >= 18][:10]
    mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fault_runs])
    rng = np.random.default_rng(12345)
    for r in fault_runs:
        X = Xs[r["rid"]].copy()
        Xz = scale_run(X, mu, sd, keep)
        anc = r["onset"]
        end = min(len(Xz) - 1, anc + 18)
        if end < WIN_LEN:
            continue
        w0 = z_gen7_nan(Xz[end - WIN_LEN + 1 : end + 1])
        m0 = z_mem_smooth_nan(Xz, anc, end)
        Xz_pert = Xz.copy()
        if end + 1 < len(Xz_pert):
            Xz_pert[end + 1 :] = rng.normal(0, 50.0, size=Xz_pert[end + 1 :].shape).astype(np.float32)
        w1 = z_gen7_nan(Xz_pert[end - WIN_LEN + 1 : end + 1])
        m1 = z_mem_smooth_nan(Xz_pert, anc, end)
        # float32 reductions: exact equality is too strict; match paper Guard 3 allclose practice (A22).
        assert np.allclose(w0, w1, rtol=1e-5, atol=1e-6, equal_nan=True), "Guard 3 VIOLATED in z_gen7_nan!"
        assert np.allclose(m0, m1, rtol=1e-5, atol=1e-6, equal_nan=True), "Guard 3 VIOLATED in z_mem_smooth_nan!"
    return {"checked_runs": len(fault_runs), "passed": True}


# ---------------------------------------------------------------- NaN-safe Mahalanobis gate & novelty
def fit_maha_model(W_fit: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Median-impute NaNs using fitting medians, drop zero-variance columns, fit LedoitWolf Mahalanobis."""
    med = np.nanmedian(W_fit, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Z = np.where(np.isfinite(W_fit), W_fit, med[None, :])
    sd = np.std(Z, axis=0)
    col_ok = sd > 1e-6
    Z = (Z[:, col_ok] - np.mean(Z[:, col_ok], axis=0)) / sd[col_ok]
    mu_z = np.mean(Z, axis=0)
    lw = LedoitWolf().fit(Z)
    return med, col_ok, np.mean(np.where(np.isfinite(W_fit), W_fit, med[None, :])[:, col_ok], axis=0), sd[col_ok], lw.precision_, mu_z


def score_maha(W: np.ndarray, params: tuple) -> np.ndarray:
    med, col_ok, raw_mu, raw_sd, prec, mu_z = params
    if len(W) == 0:
        return np.empty((0,), dtype=np.float64)
    Z = np.where(np.isfinite(W), W, med[None, :])[:, col_ok]
    Z = (Z - raw_mu[None, :]) / raw_sd[None, :]
    D = Z - mu_z[None, :]
    return np.einsum("ij,jk,ik->i", D, prec, D)


# ---------------------------------------------------------------- selective threshold helpers
def tune_msp_threshold(p_tune: np.ndarray, y_tune: np.ndarray, ok_tune: np.ndarray, target: float) -> tuple[float, float, float, bool]:
    """Exact A1 rule: max tuning coverage with tuning selective risk <= target."""
    conf = p_tune.max(1)
    err = p_tune.argmax(1) != y_tune
    cands = np.unique(np.concatenate([[0.0], np.quantile(conf[ok_tune], np.linspace(0, 1, 401))])) if ok_tune.any() else np.array([1.0])
    pts = []
    for thr in cands:
        diag = ok_tune & (conf >= thr)
        cv, rk = eb.cov_risk(diag, err)
        pts.append((cv, rk, float(thr)))
    (cv, rk, thr), feas = eb.pick(pts, target)
    return float(thr), float(cv), float(rk), bool(feas)


def eval_diag(diag: np.ndarray, pred: np.ndarray, y: np.ndarray, rids: np.ndarray | None = None) -> dict:
    err = pred != y
    n = len(y)
    cov = float(diag.mean()) if n else 0.0
    n_diag = int(diag.sum())
    risk = float((diag & err).sum() / n_diag) if n_diag else 0.0
    woa = float((diag & err).mean()) if n else 0.0
    acc = float((pred == y).mean()) if n else 0.0
    res = {"n": n, "n_diag": n_diag, "cov": cov, "risk": risk, "wrong_of_all": woa, "acc": acc}
    if rids is not None and n > 0:
        # Run-level macro coverage & wrong share
        u_rids = np.unique(rids)
        res["n_runs"] = int(len(u_rids))
    return res


def bootstrap_ci_by_run(diag: np.ndarray, err: np.ndarray, rids: np.ndarray, y: np.ndarray, B: int = 1000, seed: int = 20261215) -> dict:
    """Stratified run-level bootstrap CI for coverage, selective risk, and accuracy."""
    rng = np.random.default_rng(seed)
    by_cls_runs: dict[int, list[np.ndarray]] = defaultdict(list)
    for rid in np.unique(rids):
        m = rids == rid
        c = int(y[m][0])
        by_cls_runs[c].append(np.where(m)[0])
    covs, risks, accs = [], [], []
    for _ in range(B):
        idxs = []
        for c, run_idxs in by_cls_runs.items():
            pick = rng.integers(0, len(run_idxs), size=len(run_idxs))
            for pi in pick:
                idxs.append(run_idxs[pi])
        ii = np.concatenate(idxs)
        d = diag[ii]
        e = err[ii]
        covs.append(float(d.mean()))
        risks.append(float((d & e).sum() / d.sum()) if d.any() else 0.0)
        accs.append(float((~e).mean()))
    q = lambda a: [float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))]
    return {"cov_ci": q(covs), "risk_ci": q(risks), "acc_ci": q(accs)}


# ---------------------------------------------------------------- PART 1: Three-tier split leakage (win vs run vs well)
def run_split_hierarchy(meta: dict, Xs: dict[int, np.ndarray]) -> dict:
    t0 = time.time()
    fault_runs = [r for r in meta["runs"] if r["kind"] == "fault"]
    # 1) RUN-LEVEL 5-fold CV (grouped by real fault instance)
    run_oof_y, run_oof_rid, run_oof_pred, run_oof_diag = [], [], [], {t: [] for t in TARGETS_W3}
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [r for r in fault_runs if r["fold"] not in (k, tune_f)]
        tune_r = [r for r in fault_runs if r["fold"] == tune_f]
        test_r = [r for r in fault_runs if r["fold"] == k]
        assert not ({r["rid"] for r in fit_r} & {r["rid"] for r in test_r})
        mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fit_r])
        d_fit = extract_windows(fit_r, Xs, mu, sd, keep, "post")
        d_tune = extract_windows(tune_r, Xs, mu, sd, keep, "post")
        d_test = extract_windows(test_r, Xs, mu, sd, keep, "post")

        clf, mask, n_classes = fit_hgb_finite(d_fit["W"], d_fit["y"], K)
        p_tune = predict_hgb_finite(clf, mask, n_classes, d_tune["W"])
        p_test = predict_hgb_finite(clf, mask, n_classes, d_test["W"])
        T = fit_temperature(p_tune, d_tune["y"])
        cp_tune = softmax_temperature(p_tune, T)
        cp_test = softmax_temperature(p_test, T)

        run_oof_y.append(d_test["y"])
        run_oof_rid.append(d_test["rid"])
        run_oof_pred.append(cp_test.argmax(1))
        for tgt in TARGETS_W3:
            thr, _, _, _ = tune_msp_threshold(cp_tune, d_tune["y"], np.ones(len(d_tune["y"]), bool), tgt)
            run_oof_diag[tgt].append(cp_test.max(1) >= thr)

    ry = np.concatenate(run_oof_y)
    rrid = np.concatenate(run_oof_rid)
    rpred = np.concatenate(run_oof_pred)
    run_res = {
        "n_windows": int(len(ry)),
        "n_runs": int(len(np.unique(rrid))),
        "acc": float((rpred == ry).mean()),
        "overlap_runs_per_fold": 0,
        "targets": {},
    }
    for tgt in TARGETS_W3:
        rd = np.concatenate(run_oof_diag[tgt])
        ev = eval_diag(rd, rpred, ry, rrid)
        ev.update(bootstrap_ci_by_run(rd, rpred != ry, rrid, ry))
        run_res["targets"][str(tgt)] = ev

    # 2) WINDOW-LEVEL 5-fold CV (StratifiedKFold over exact same windows, scaling fit on fit windows only)
    # Build raw unscaled windows once per run using raw Xs -> then scale strictly per fold!
    raw_W_list, raw_y_list, raw_rid_list = [], [], []
    # To avoid any scaling leakage across folds, extract raw slices (L, 27) and compute z_gen7_nan per fold
    raw_slices = []
    for r in fault_runs:
        X = Xs[r["rid"]]
        Tlen = len(X)
        onset = r["onset"]
        for s in range(0, Tlen - WIN_LEN + 1, STRIDE):
            if s + WIN_LEN - 1 >= onset:
                raw_slices.append(X[s : s + WIN_LEN])
                raw_y_list.append(CLS_TO_IDX[r["cls"]])
                raw_rid_list.append(r["rid"])
    raw_slices = np.stack(raw_slices, axis=0)  # (N_win, 12, 27)
    wy = np.array(raw_y_list, np.int32)
    wrid = np.array(raw_rid_list, np.int32)
    assert len(wy) == len(ry), f"Window count mismatch {len(wy)} vs {len(ry)}"

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=20261215)
    w_folds = np.zeros(len(wy), np.int32)
    for fi, (_, te_idx) in enumerate(skf.split(np.zeros(len(wy)), wy)):
        w_folds[te_idx] = fi

    win_oof_pred = np.zeros(len(wy), np.int32)
    win_oof_diag = {t: np.zeros(len(wy), bool) for t in TARGETS_W3}
    overlaps = []
    for k in range(5):
        tune_f = (k + 1) % 5
        m_fit = (w_folds != k) & (w_folds != tune_f)
        m_tune = w_folds == tune_f
        m_test = w_folds == k
        overlaps.append(len(set(wrid[m_fit].tolist()) & set(wrid[m_test].tolist())))

        # Fit channel mean/std strictly on fit windows
        fit_flat = raw_slices[m_fit].reshape(-1, raw_slices.shape[2])
        mu, sd, keep = fit_scaler_nan([fit_flat])

        def feat_batch(sl: np.ndarray) -> np.ndarray:
            Z = ((sl[:, :, keep] - mu[keep]) / sd[keep]).astype(np.float32)
            return np.stack([z_gen7_nan(Z[i]) for i in range(len(Z))], axis=0)

        W_fit = feat_batch(raw_slices[m_fit])
        W_tune = feat_batch(raw_slices[m_tune])
        W_test = feat_batch(raw_slices[m_test])

        clf, mask, n_classes = fit_hgb_finite(W_fit, wy[m_fit], K)
        p_tune = predict_hgb_finite(clf, mask, n_classes, W_tune)
        p_test = predict_hgb_finite(clf, mask, n_classes, W_test)
        T = fit_temperature(p_tune, wy[m_tune])
        cp_tune = softmax_temperature(p_tune, T)
        cp_test = softmax_temperature(p_test, T)

        win_oof_pred[m_test] = cp_test.argmax(1)
        for tgt in TARGETS_W3:
            thr, _, _, _ = tune_msp_threshold(cp_tune, wy[m_tune], np.ones(int(m_tune.sum()), bool), tgt)
            win_oof_diag[tgt][m_test] = cp_test.max(1) >= thr

    win_res = {
        "n_windows": int(len(wy)),
        "n_runs": int(len(np.unique(wrid))),
        "acc": float((win_oof_pred == wy).mean()),
        "overlap_runs_per_fold_mean": float(np.mean(overlaps)),
        "overlap_runs_share": float(np.mean(overlaps) / len(np.unique(wrid))),
        "targets": {},
    }
    for tgt in TARGETS_W3:
        wd = win_oof_diag[tgt]
        ev = eval_diag(wd, win_oof_pred, wy, wrid)
        ev.update(bootstrap_ci_by_run(wd, win_oof_pred != wy, wrid, wy))
        win_res["targets"][str(tgt)] = ev

    # 3) WELL-LEVEL 5-fold GroupKFold (unseen physical offshore oil wells!)
    wells = np.array([r["well"] for r in fault_runs])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault_runs), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault_runs)), groups=wells)):
        well_fold[te_i] = fi

    well_oof_y, well_oof_rid, well_oof_pred = [], [], []
    well_oof_diag = {t: [] for t in TARGETS_W3}
    well_unseen_cls_wins = 0
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault_runs[i] for i in range(len(fault_runs)) if well_fold[i] not in (k, tune_f)]
        tune_r = [fault_runs[i] for i in range(len(fault_runs)) if well_fold[i] == tune_f]
        test_r = [fault_runs[i] for i in range(len(fault_runs)) if well_fold[i] == k]
        assert not ({r["well"] for r in fit_r} & {r["well"] for r in test_r}), "Well leakage!"

        mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fit_r])
        d_fit = extract_windows(fit_r, Xs, mu, sd, keep, "post")
        d_tune = extract_windows(tune_r, Xs, mu, sd, keep, "post")
        d_test = extract_windows(test_r, Xs, mu, sd, keep, "post")

        seen_classes = sorted(set(d_fit["y"].tolist()))
        remap = {c: i for i, c in enumerate(seen_classes)}
        y_fit_m = np.array([remap[c] for c in d_fit["y"]], np.int32)

        # Restrict tuning and test windows cleanly to classes present in fitting wells (report unseen separately)
        tune_seen = np.isin(d_tune["y"], seen_classes)
        test_seen = np.isin(d_test["y"], seen_classes)
        well_unseen_cls_wins += int((~test_seen).sum())
        if not test_seen.any() or not tune_seen.any():
            continue
        y_tune_m = np.array([remap[c] for c in d_tune["y"][tune_seen]], np.int32)
        y_test_m = np.array([remap[c] for c in d_test["y"][test_seen]], np.int32)

        clf, mask, n_classes = fit_hgb_finite(d_fit["W"], y_fit_m, len(seen_classes))
        p_tune = predict_hgb_finite(clf, mask, n_classes, d_tune["W"][tune_seen])
        p_test = predict_hgb_finite(clf, mask, n_classes, d_test["W"][test_seen])
        T = fit_temperature(p_tune, y_tune_m)
        cp_tune = softmax_temperature(p_tune, T)
        cp_test = softmax_temperature(p_test, T)

        well_oof_y.append(y_test_m)
        well_oof_rid.append(d_test["rid"][test_seen])
        well_oof_pred.append(cp_test.argmax(1))
        for tgt in TARGETS_W3:
            thr, _, _, _ = tune_msp_threshold(cp_tune, y_tune_m, np.ones(len(y_tune_m), bool), tgt)
            well_oof_diag[tgt].append(cp_test.max(1) >= thr)

    wy2 = np.concatenate(well_oof_y)
    wrid2 = np.concatenate(well_oof_rid)
    wpred2 = np.concatenate(well_oof_pred)
    well_res = {
        "n_windows_eval": int(len(wy2)),
        "n_windows_unseen_class_in_well_split": int(well_unseen_cls_wins),
        "n_runs_eval": int(len(np.unique(wrid2))),
        "acc": float((wpred2 == wy2).mean()),
        "overlap_wells_per_fold": 0,
        "targets": {},
    }
    for tgt in TARGETS_W3:
        wd2 = np.concatenate(well_oof_diag[tgt])
        ev = eval_diag(wd2, wpred2, wy2, wrid2)
        ev.update(bootstrap_ci_by_run(wd2, wpred2 != wy2, wrid2, wy2))
        well_res["targets"][str(tgt)] = ev

    print(
        f"[split] done in {time.time()-t0:.1f}s | acc: win={win_res['acc']:.4f}, run={run_res['acc']:.4f}, well={well_res['acc']:.4f}",
        flush=True,
    )
    return {"win": win_res, "run": run_res, "well": well_res}


# ---------------------------------------------------------------- PART 2: Boost B (DACP under real 31:1 imbalance + OOD + LOFO + normal FA)
def eval_conformal_bundle(
    p_tune: np.ndarray,
    y_tune: np.ndarray,
    ok_tune: np.ndarray,
    parts: dict[str, tuple[np.ndarray, np.ndarray]],  # name -> (p_part, ok_part)
    targets: tuple[float, ...] = TARGETS_W3,
) -> dict:
    """Evaluate MSP, MCONF, CONF/CONFX, DACP_S/DACPX_S, DACP_A/DACPX_A on identical probabilities."""
    T = fit_temperature(p_tune, y_tune)
    cp_tune = softmax_temperature(p_tune, T)
    cp_parts = {name: softmax_temperature(p, T) for name, (p, _) in parts.items()}

    out = {}

    # 1. MSP
    out["MSP"] = {}
    for tgt in targets:
        thr, cv, rk, feas = tune_msp_threshold(cp_tune, y_tune, ok_tune, tgt)
        res = {"tune_cov": cv, "tune_risk": rk, "feasible": feas, "thr": thr, "parts": {}}
        for name, (_, ok_p) in parts.items():
            cp = cp_parts[name]
            res["parts"][name] = (ok_p & (cp.max(1) >= thr), cp.argmax(1))
        out["MSP"][str(tgt)] = res

    # Helper for tuned-alpha conformal variants
    def _run_conf(method: str, fn):
        pts = []
        for a in bb.ALPHAS:
            one, pr, *_ = fn(p_tune, a)
            pts.append((*eb.cov_risk(ok_tune & one, pr != y_tune), float(a)))
        out[method] = {}
        for tgt in targets:
            (cv, rk, a), feas = eb.pick(pts, tgt)
            res = {"alpha": a, "tune_cov": cv, "tune_risk": rk, "feasible": feas, "parts": {}}
            for name, (p_p, ok_p) in parts.items():
                one, pr, *_ = fn(p_p, a)
                res["parts"][name] = (ok_p & one, pr)
            out[method][str(tgt)] = res

    def _run_fixed(method: str, fn):
        out[method] = {}
        for tgt in targets:
            a = float(tgt)
            res = {"alpha": a, "parts": {}}
            for name, (p_p, ok_p) in parts.items():
                one, pr, *_ = fn(p_p, a)
                res["parts"][name] = (ok_p & one, pr)
            out[method][str(tgt)] = res

    fn_mconf = lambda p_new, a: bb.mconf(p_tune, y_tune, ok_tune, p_new, a)
    fn_conf = lambda p_new, a: eb.conformal(p_tune, y_tune, ok_tune, p_new, a)
    fn_ds = lambda p_new, a: bb.dacp(p_tune, y_tune, ok_tune, p_new, a, "shrink")
    fn_da = lambda p_new, a: bb.dacp(p_tune, y_tune, ok_tune, p_new, a, "abstain")

    _run_conf("MCONF", fn_mconf)
    _run_conf("CONF", fn_conf)
    _run_fixed("CONFX", fn_conf)
    _run_conf("DACP_S", fn_ds)
    _run_fixed("DACPX_S", fn_ds)
    _run_conf("DACP_A", fn_da)
    _run_fixed("DACPX_A", fn_da)
    return out


def run_boost_b(meta: dict, Xs: dict[int, np.ndarray]) -> dict:
    t0 = time.time()
    fault_runs = [r for r in meta["runs"] if r["kind"] == "fault"]
    ood_runs = [r for r in meta["runs"] if r["kind"] == "ood"]
    norm_runs = [r for r in meta["runs"] if r["kind"] == "normal"]
    # Assign 100 normal runs deterministically to 5 folds so normal FA is 100% out-of-sample
    for idx, r in enumerate(norm_runs):
        r["nfold"] = idx % 5

    methods = ["MSP", "MCONF", "CONF", "CONFX", "DACP_S", "DACPX_S", "DACP_A", "DACPX_A"]
    variants = ["all", "own", "shared"]

    # Accumulators across 5 folds
    ind_store = {v: {m: {str(t): {"diag": [], "pred": [], "y": [], "rid": []} for t in TARGETS_W3} for m in methods} for v in variants}
    ood_store = {v: {m: {str(t): {"diag": [], "rid": []} for t in TARGETS_W3} for m in methods} for v in variants}
    nrm_store = {v: {m: {str(t): {"diag": [], "rid": []} for t in TARGETS_W3} for m in methods} for v in variants}
    fold_collapse = {v: {m: {str(t): 0 for t in TARGETS_W3} for m in methods} for v in variants}
    gate_stats = {"fault_pass": [], "ood_pass": [], "norm_fa": [], "norm_run_fa": [], "cal_class_counts": []}

    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [r for r in fault_runs if r["fold"] not in (k, tune_f)]
        tune_r = [r for r in fault_runs if r["fold"] == tune_f]
        test_r = [r for r in fault_runs if r["fold"] == k]
        fit_n = [r for r in norm_runs if r["nfold"] not in (k, tune_f)]
        tune_n = [r for r in norm_runs if r["nfold"] == tune_f]
        test_n = [r for r in norm_runs if r["nfold"] == k]

        mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fit_r + fit_n])
        d_fit = extract_windows(fit_r, Xs, mu, sd, keep, "post")
        d_tune = extract_windows(tune_r, Xs, mu, sd, keep, "post")
        d_test = extract_windows(test_r, Xs, mu, sd, keep, "post")
        d_ood = extract_windows(ood_runs, Xs, mu, sd, keep, "post")

        # Normal windows for gate fitting / tuning / OOS testing
        dn_fit = extract_windows(fit_n + fit_r, Xs, mu, sd, keep, "normal")
        dn_tune = extract_windows(tune_n + tune_r, Xs, mu, sd, keep, "normal")
        dn_test = extract_windows(test_n, Xs, mu, sd, keep, "normal")

        # Gate (Mahalanobis distance from normal windows, 0.99 quantile on tuning normal windows)
        gate_params = fit_maha_model(dn_fit["W"])
        g_thr = float(np.quantile(score_maha(dn_tune["W"], gate_params), 0.99))
        g_tune = score_maha(d_tune["W"], gate_params) > g_thr
        g_test = score_maha(d_test["W"], gate_params) > g_thr
        g_ood = score_maha(d_ood["W"], gate_params) > g_thr
        g_norm = score_maha(dn_test["W"], gate_params) > g_thr

        gate_stats["fault_pass"].append(float(g_test.mean()))
        gate_stats["ood_pass"].append(float(g_ood.mean()))
        gate_stats["norm_fa"].append(float(g_norm.mean()))
        # Run-level normal gate FA
        rfa = [bool(g_norm[dn_test["rid"] == rid].any()) for rid in np.unique(dn_test["rid"])]
        gate_stats["norm_run_fa"].append(float(np.mean(rfa)))

        # Shared novelty detector (Ledoit-Wolf Mahalanobis distance to fitting fault windows, 0.99 quantile on tune fault)
        nov_params = fit_maha_model(d_fit["W"])
        n_thr = float(np.quantile(score_maha(d_tune["W"], nov_params), 0.99))
        n_tune = score_maha(d_tune["W"], nov_params) <= n_thr
        n_test = score_maha(d_test["W"], nov_params) <= n_thr
        n_ood = score_maha(d_ood["W"], nov_params) <= n_thr
        n_norm = score_maha(dn_test["W"], nov_params) <= n_thr

        # Record eligible calibration counts per class in tuning fold (illustrates Prop 1!)
        counts_all = {str(TRAIN_CLASSES[c]): int((d_tune["y"] == c).sum()) for c in range(K)}
        counts_sh = {str(TRAIN_CLASSES[c]): int(((d_tune["y"] == c) & g_tune & n_tune).sum()) for c in range(K)}
        gate_stats["cal_class_counts"].append({"fold": k, "all": counts_all, "shared": counts_sh})

        clf, mask, n_classes = fit_hgb_finite(d_fit["W"], d_fit["y"], K)
        p_tune = predict_hgb_finite(clf, mask, n_classes, d_tune["W"])
        p_test = predict_hgb_finite(clf, mask, n_classes, d_test["W"])
        p_ood = predict_hgb_finite(clf, mask, n_classes, d_ood["W"])
        p_norm = predict_hgb_finite(clf, mask, n_classes, dn_test["W"])

        ok_map = {
            "all": (np.ones(len(p_tune), bool), np.ones(len(p_test), bool), np.ones(len(p_ood), bool), np.ones(len(p_norm), bool)),
            "own": (g_tune, g_test, g_ood, g_norm),
            "shared": (g_tune & n_tune, g_test & n_test, g_ood & n_ood, g_norm & n_norm),
        }

        for v in variants:
            ok_tu, ok_te, ok_oo, ok_nr = ok_map[v]
            res = eval_conformal_bundle(
                p_tune, d_tune["y"], ok_tu,
                {"test": (p_test, ok_te), "ood": (p_ood, ok_oo), "norm": (p_norm, ok_nr)},
            )
            for m in methods:
                for t in TARGETS_W3:
                    ts = str(t)
                    dg_te, pr_te = res[m][ts]["parts"]["test"]
                    dg_oo, _ = res[m][ts]["parts"]["ood"]
                    dg_nr, _ = res[m][ts]["parts"]["norm"]
                    if int(dg_te.sum()) == 0:
                        fold_collapse[v][m][ts] += 1
                    ind_store[v][m][ts]["diag"].append(dg_te)
                    ind_store[v][m][ts]["pred"].append(pr_te)
                    ind_store[v][m][ts]["y"].append(d_test["y"])
                    ind_store[v][m][ts]["rid"].append(d_test["rid"])
                    ood_store[v][m][ts]["diag"].append(dg_oo)
                    ood_store[v][m][ts]["rid"].append(d_ood["rid"])
                    nrm_store[v][m][ts]["diag"].append(dg_nr)
                    nrm_store[v][m][ts]["rid"].append(dn_test["rid"])

    # Aggregate in-dist, OOD probe, and normal FA
    summary_ind = {v: {m: {} for m in methods} for v in variants}
    summary_ood = {v: {m: {} for m in methods} for v in variants}
    summary_nrm = {v: {m: {} for m in methods} for v in variants}
    for v in variants:
        for m in methods:
            for t in TARGETS_W3:
                ts = str(t)
                dg = np.concatenate(ind_store[v][m][ts]["diag"])
                pr = np.concatenate(ind_store[v][m][ts]["pred"])
                yy = np.concatenate(ind_store[v][m][ts]["y"])
                rr = np.concatenate(ind_store[v][m][ts]["rid"])
                ev = eval_diag(dg, pr, yy, rr)
                ev["collapsed_folds"] = int(fold_collapse[v][m][ts])
                ev.update(bootstrap_ci_by_run(dg, pr != yy, rr, yy))
                summary_ind[v][m][ts] = ev

                dg_oo = np.concatenate(ood_store[v][m][ts]["diag"])
                summary_ood[v][m][ts] = {
                    "n_win_x5folds": int(len(dg_oo)),
                    "wrong_share": float(dg_oo.mean()),
                }

                dg_nr = np.concatenate(nrm_store[v][m][ts]["diag"])
                rr_nr = np.concatenate(nrm_store[v][m][ts]["rid"])
                run_fa = [bool(dg_nr[rr_nr == rid].any()) for rid in np.unique(rr_nr)]
                summary_nrm[v][m][ts] = {
                    "n_win": int(len(dg_nr)),
                    "n_runs": int(len(run_fa)),
                    "win_fa_rate": float(dg_nr.mean()),
                    "run_fa_rate": float(np.mean(run_fa)),
                }

    # Real 7-class LOFO (Leave-One-Fault-Out across all 7 trainable real offshore fault classes!)
    lofo_store = {v: {m: {str(t): {"ood_diag": [], "id_diag": [], "id_err": []} for t in TARGETS_W3} for m in methods} for v in variants}
    lofo_per_cls = {}
    for held_cls in TRAIN_CLASSES:
        rem_classes = [c for c in TRAIN_CLASSES if c != held_cls]
        remap = {CLS_TO_IDX[c]: i for i, c in enumerate(rem_classes)}
        fit_r = [r for r in fault_runs if r["cls"] != held_cls and r["fold"] in (2, 3, 4)]
        tune_r = [r for r in fault_runs if r["cls"] != held_cls and r["fold"] == 1]
        id_test_r = [r for r in fault_runs if r["cls"] != held_cls and r["fold"] == 0]
        ood_test_r = [r for r in fault_runs if r["cls"] == held_cls]
        fit_n = [r for r in norm_runs if r["nfold"] in (2, 3, 4)]
        tune_n = [r for r in norm_runs if r["nfold"] == 1]

        mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fit_r + fit_n])
        d_fit = extract_windows(fit_r, Xs, mu, sd, keep, "post")
        d_tune = extract_windows(tune_r, Xs, mu, sd, keep, "post")
        d_id = extract_windows(id_test_r, Xs, mu, sd, keep, "post")
        d_oo = extract_windows(ood_test_r, Xs, mu, sd, keep, "post")
        dn_fit = extract_windows(fit_n + fit_r, Xs, mu, sd, keep, "normal")
        dn_tune = extract_windows(tune_n + tune_r, Xs, mu, sd, keep, "normal")

        yf = np.array([remap[y] for y in d_fit["y"]], np.int32)
        yt = np.array([remap[y] for y in d_tune["y"]], np.int32)
        yi = np.array([remap[y] for y in d_id["y"]], np.int32)

        gp = fit_maha_model(dn_fit["W"])
        g_thr = float(np.quantile(score_maha(dn_tune["W"], gp), 0.99))
        g_tu = score_maha(d_tune["W"], gp) > g_thr
        g_id = score_maha(d_id["W"], gp) > g_thr
        g_oo = score_maha(d_oo["W"], gp) > g_thr

        np_ = fit_maha_model(d_fit["W"])
        n_thr = float(np.quantile(score_maha(d_tune["W"], np_), 0.99))
        n_tu = score_maha(d_tune["W"], np_) <= n_thr
        n_id = score_maha(d_id["W"], np_) <= n_thr
        n_oo = score_maha(d_oo["W"], np_) <= n_thr

        clf, mask, n_classes = fit_hgb_finite(d_fit["W"], yf, len(rem_classes))
        p_tu = predict_hgb_finite(clf, mask, n_classes, d_tune["W"])
        p_id = predict_hgb_finite(clf, mask, n_classes, d_id["W"])
        p_oo = predict_hgb_finite(clf, mask, n_classes, d_oo["W"])

        ok_map = {
            "all": (np.ones(len(p_tu), bool), np.ones(len(p_id), bool), np.ones(len(p_oo), bool)),
            "own": (g_tu, g_id, g_oo),
            "shared": (g_tu & n_tu, g_id & n_id, g_oo & n_oo),
        }
        lofo_per_cls[str(held_cls)] = {"n_runs": len(ood_test_r), "n_win": int(len(p_oo))}
        for v in variants:
            ok_tu, ok_id, ok_oo = ok_map[v]
            res = eval_conformal_bundle(p_tu, yt, ok_tu, {"id": (p_id, ok_id), "oo": (p_oo, ok_oo)})
            for m in methods:
                for t in TARGETS_W3:
                    ts = str(t)
                    dg_oo, _ = res[m][ts]["parts"]["oo"]
                    dg_id, pr_id = res[m][ts]["parts"]["id"]
                    lofo_store[v][m][ts]["ood_diag"].append(dg_oo)
                    lofo_store[v][m][ts]["id_diag"].append(dg_id)
                    lofo_store[v][m][ts]["id_err"].append(pr_id != yi)

    summary_lofo = {v: {m: {} for m in methods} for v in variants}
    for v in variants:
        for m in methods:
            for t in TARGETS_W3:
                ts = str(t)
                oo = np.concatenate(lofo_store[v][m][ts]["ood_diag"])
                idd = np.concatenate(lofo_store[v][m][ts]["id_diag"])
                ide = np.concatenate(lofo_store[v][m][ts]["id_err"])
                summary_lofo[v][m][ts] = {
                    "ood_wrong_share": float(oo.mean()),
                    "ood_wrong_macro_class": float(np.mean([float(a.mean()) for a in lofo_store[v][m][ts]["ood_diag"]])),
                    "id_cov": float(idd.mean()),
                    "id_risk": float((idd & ide).sum() / idd.sum()) if idd.any() else 0.0,
                }

    print(
        f"[boost_b] done in {time.time()-t0:.1f}s | all@1% cov: "
        f"MSP={summary_ind['all']['MSP']['0.01']['cov']:.3f}, "
        f"CONF={summary_ind['all']['CONF']['0.01']['cov']:.3f} (collapsed={summary_ind['all']['CONF']['0.01']['collapsed_folds']}/5), "
        f"DACP_S={summary_ind['all']['DACP_S']['0.01']['cov']:.3f}, "
        f"DACP_A={summary_ind['all']['DACP_A']['0.01']['cov']:.3f}",
        flush=True,
    )
    return {
        "gate_stats": gate_stats,
        "indist": summary_ind,
        "ood_probe_cls1_6": summary_ood,
        "normal_fa": summary_nrm,
        "lofo": summary_lofo,
        "lofo_per_cls": lofo_per_cls,
    }


# ---------------------------------------------------------------- PART 3: Causal Onset + Boost A on Real Pre-Onset Transients
def compute_robust_z_trace(Xz: np.ndarray, sig: np.ndarray, topk: int = 5) -> np.ndarray:
    """Causal top-k channel variance-normalised running-prefix z-score (exact Exp 2 formulation, NaN-safe)."""
    T, C = Xz.shape
    scores = np.zeros(T, dtype=np.float64)
    if T < 6:
        return scores
    # Running mean of prefix Xz[:t-2] vs trailing 3-step mean Xz[t-2:t+1], strictly causal
    for t in range(5, T):
        pre = Xz[: t - 2]
        trl = Xz[t - 2 : t + 1]
        n_pre = np.sum(np.isfinite(pre), axis=0)
        n_trl = np.sum(np.isfinite(trl), axis=0)
        ok = (n_pre >= 3) & (n_trl >= 1) & (sig > 1e-6)
        if not ok.any():
            continue
        m_pre = np.where(ok, np.nansum(pre, axis=0) / np.maximum(n_pre, 1), 0.0)
        m_trl = np.where(ok, np.nansum(trl, axis=0) / np.maximum(n_trl, 1), 0.0)
        var_f = (1.0 / np.maximum(n_trl, 1)) + (1.0 / np.maximum(n_pre, 1))
        z2 = np.where(ok, ((m_trl - m_pre) ** 2) / (sig ** 2 * var_f), 0.0)
        k_use = min(topk, int(ok.sum()))
        top_vals = np.partition(z2[ok], -k_use)[-k_use:]
        scores[t] = float(np.mean(top_vals))
    return scores


def detect_onset_kp2(scores: np.ndarray, thr: float, min_t: int = 6) -> int:
    """First step t >= min_t with k_persist = 2 consecutive score > thr; returns -1 if undetected."""
    T = len(scores)
    for t in range(max(min_t, 1), T):
        if scores[t] > thr and scores[t - 1] > thr:
            return int(t)
    return -1


def fit_prefix_sigma(runs: list[dict], Xs: dict[int, np.ndarray], mu: np.ndarray, sd: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Estimate per-channel steady-state noise sigma from real normal prefixes of fitting runs."""
    C = int(keep.sum())
    diffs = []
    for r in runs:
        Xz = scale_run(Xs[r["rid"]], mu, sd, keep)
        pre = Xz[: r["onset"]] if r["kind"] == "fault" else Xz
        if len(pre) >= 6:
            d = pre[1:] - pre[:-1]
            diffs.append(d)
    if not diffs:
        return np.ones(C, dtype=np.float64)
    D = np.concatenate(diffs, axis=0)
    # Robust MAD-based sigma of single-step diffs divided by sqrt(2)
    sig = np.full(C, 1.0, dtype=np.float64)
    for j in range(C):
        v = D[:, j][np.isfinite(D[:, j])]
        if len(v) >= 20:
            mad = float(np.median(np.abs(v - np.median(v))))
            s = 1.4826 * mad / np.sqrt(2.0)
            sig[j] = max(s, 0.05)  # floor prevents division blow-up on quantized valves
    return sig


def run_boost_a(meta: dict, Xs: dict[int, np.ndarray]) -> dict:
    t0 = time.time()
    # Select real fault runs with genuine pre-onset normal prefix (>= 18 steps = >= 90s)
    pre_runs = [r for r in meta["runs"] if r["kind"] == "fault" and r["pre_len"] >= 18]
    norm_runs = [r for r in meta["runs"] if r["kind"] == "normal"]
    for idx, r in enumerate(norm_runs):
        r["nfold"] = idx % 5

    # Keep only classes with >= 5 pre-onset runs so 5-fold CV is stratified cleanly
    by_cls = defaultdict(list)
    for r in pre_runs:
        by_cls[r["cls"]].append(r)
    valid_cls = sorted([c for c, lst in by_cls.items() if len(lst) >= 5])
    sub_runs = [r for r in pre_runs if r["cls"] in valid_cls]
    # Re-assign clean stratified 5 folds within sub_runs
    sub_fold = {}
    for c in valid_cls:
        lst = sorted(by_cls[c], key=lambda d: (d["well"], d["file"]))
        for idx, r in enumerate(lst):
            sub_fold[r["rid"]] = idx % 5
    sub_cls_map = {c: i for i, c in enumerate(valid_cls)}

    print(
        f"[boost_a] real pre-onset subset: {len(sub_runs)} runs across {len(valid_cls)} classes "
        f"{ {c: len(by_cls[c]) for c in valid_cls} }",
        flush=True,
    )

    arms = ["W_orc", "WM_orc_on_orc", "W_det", "WM_orc_on_det", "DOM", "OJM", "OJM_ENS", "OJM_GATE"]
    oof = {a: {str(t): {"diag": [], "pred": [], "y": [], "rid": []} for t in TARGETS_W3} for a in arms}
    onset_stats = {"fa_pre": [], "missed": [], "abs_err": [], "signed_err": [], "norm_fa": []}

    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [r for r in sub_runs if sub_fold[r["rid"]] not in (k, tune_f)]
        tune_r = [r for r in sub_runs if sub_fold[r["rid"]] == tune_f]
        test_r = [r for r in sub_runs if sub_fold[r["rid"]] == k]
        fit_n = [r for r in norm_runs if r["nfold"] not in (k, tune_f)]
        tune_n = [r for r in norm_runs if r["nfold"] == tune_f]
        test_n = [r for r in norm_runs if r["nfold"] == k]

        mu, sd, keep = fit_scaler_nan([Xs[r["rid"]] for r in fit_r + fit_n])
        sig = fit_prefix_sigma(fit_r + fit_n, Xs, mu, sd, keep)

        # Tune robust_z threshold strictly on inner tuning prefixes (+ tune normal runs) for <= 5% per-run FA
        # (5% on real field telemetry with genuine operational shifts; also record exact test FA!)
        tune_pre_peaks = []
        for r in tune_r:
            Xz = scale_run(Xs[r["rid"]], mu, sd, keep)
            sc = compute_robust_z_trace(Xz[: r["onset"]], sig)
            # Peak of min(sc[t], sc[t-1]) for k_persist = 2
            kp2 = np.minimum(sc[6:], sc[5:-1]) if len(sc) > 6 else np.array([0.0])
            tune_pre_peaks.append(float(np.max(kp2)) if len(kp2) else 0.0)
        for r in tune_n:
            Xz = scale_run(Xs[r["rid"]], mu, sd, keep)
            sc = compute_robust_z_trace(Xz[:120], sig)
            kp2 = np.minimum(sc[6:], sc[5:-1]) if len(sc) > 6 else np.array([0.0])
            tune_pre_peaks.append(float(np.max(kp2)) if len(kp2) else 0.0)
        thr_rz = float(np.quantile(tune_pre_peaks, 0.95))

        def detect_for_runs(rlist: list[dict]) -> dict[int, int]:
            ancs = {}
            for r in rlist:
                Xz = scale_run(Xs[r["rid"]], mu, sd, keep)
                sc = compute_robust_z_trace(Xz, sig)
                t_hat = detect_onset_kp2(sc, thr_rz, min_t=6)
                ancs[r["rid"]] = (t_hat - 2) if t_hat >= 2 else -1
            return ancs

        anc_fit = detect_for_runs(fit_r)
        anc_tune = detect_for_runs(tune_r)
        anc_test = detect_for_runs(test_r)
        anc_test_n = detect_for_runs(test_n)

        # Onset metrics on test fold
        for r in test_r:
            a = anc_test[r["rid"]]
            t_true = r["onset"]
            if a < 0:
                onset_stats["missed"].append(1)
                onset_stats["fa_pre"].append(0)
            else:
                onset_stats["missed"].append(0)
                onset_stats["fa_pre"].append(1 if (a + 2) < t_true else 0)
                onset_stats["abs_err"].append(abs((a + 2) - t_true))
                onset_stats["signed_err"].append((a + 2) - t_true)
        for r in test_n:
            onset_stats["norm_fa"].append(1 if anc_test_n[r["rid"]] >= 0 else 0)

        # Inner-fold empirical detection error distribution (for OJM jitter augmentation!)
        inner_errs = [(anc_fit[r["rid"]] - r["onset"]) for r in fit_r if anc_fit[r["rid"]] >= 0]
        if not inner_errs:
            inner_errs = [0, 4, 8]

        def remap_y(y_raw: np.ndarray) -> np.ndarray:
            return np.array([sub_cls_map[TRAIN_CLASSES[int(v)]] for v in y_raw], np.int32)

        # 1) Oracle datasets (fit/tune/test on true onset)
        d_fit_orc = extract_windows(fit_r, Xs, mu, sd, keep, "post", include_mem=True)
        d_tune_orc = extract_windows(tune_r, Xs, mu, sd, keep, "post", include_mem=True)
        d_test_orc = extract_windows(test_r, Xs, mu, sd, keep, "post", include_mem=True)

        # 2) Detected-onset datasets (windows starting at detected anchor; falls back to nothing if missed)
        d_fit_det = extract_windows(fit_r, Xs, mu, sd, keep, "detected", anchors=anc_fit, include_mem=True, include_tau=True)
        d_tune_det = extract_windows(tune_r, Xs, mu, sd, keep, "detected", anchors=anc_tune, include_mem=True, include_tau=True)
        d_test_det = extract_windows(test_r, Xs, mu, sd, keep, "detected", anchors=anc_test, include_mem=True, include_tau=True)
        if len(d_test_det["y"]) == 0 or len(d_tune_det["y"]) == 0 or len(d_fit_det["y"]) == 0:
            continue

        # Train W (window-only) & WM_oracle (oracle onset memory)
        n_sub = len(valid_cls)
        clf_w, mask_w, n_w = fit_hgb_finite(d_fit_orc["W"], remap_y(d_fit_orc["y"]), n_sub)
        X_fit_wm = np.hstack([d_fit_orc["W"], d_fit_orc["M"]])
        clf_wm_orc, mask_wm, n_wm = fit_hgb_finite(X_fit_wm, remap_y(d_fit_orc["y"]), n_sub)

        # Train DOM (detected onset + tau)
        X_fit_dom = np.hstack([d_fit_det["W"], d_fit_det["M"], d_fit_det["tau"]])
        X_tune_dom = np.hstack([d_tune_det["W"], d_tune_det["M"], d_tune_det["tau"]])
        X_test_dom = np.hstack([d_test_det["W"], d_test_det["M"], d_test_det["tau"]])
        clf_dom, mask_dom, n_dom = fit_hgb_finite(X_fit_dom, remap_y(d_fit_det["y"]), n_sub)

        # Train OJM (detected + K_jit=2 inner-fold empirical error jittered anchors)
        rng_j = np.random.default_rng(SEED + 100 * k)
        ojm_X_parts = [X_fit_dom]
        ojm_y_parts = [remap_y(d_fit_det["y"])]
        for _ in range(2):
            jit_anc = {}
            for r in fit_r:
                shift = int(rng_j.choice(inner_errs))
                a_j = int(np.clip(r["onset"] + shift, 0, max(0, len(Xs[r["rid"]]) - WIN_LEN)))
                jit_anc[r["rid"]] = a_j
            dj = extract_windows(fit_r, Xs, mu, sd, keep, "detected", anchors=jit_anc, include_mem=True, include_tau=True)
            if len(dj["y"]):
                ojm_X_parts.append(np.hstack([dj["W"], dj["M"], dj["tau"]]))
                ojm_y_parts.append(remap_y(dj["y"]))
        clf_ojm, mask_ojm, n_ojm = fit_hgb_finite(np.vstack(ojm_X_parts), np.concatenate(ojm_y_parts), n_sub)

        # Helper to calibrate + tune + evaluate an arm
        def _eval_arm(arm_name: str, p_tu_raw: np.ndarray, y_tu: np.ndarray, p_te_raw: np.ndarray, y_te: np.ndarray, r_te: np.ndarray, already_cal: bool = False):
            if already_cal:
                cp_tu, cp_te = p_tu_raw, p_te_raw
            else:
                T = fit_temperature(p_tu_raw, y_tu)
                cp_tu = softmax_temperature(p_tu_raw, T)
                cp_te = softmax_temperature(p_te_raw, T)
            for tgt in TARGETS_W3:
                thr, _, _, _ = tune_msp_threshold(cp_tu, y_tu, np.ones(len(y_tu), bool), tgt)
                oof[arm_name][str(tgt)]["diag"].append(cp_te.max(1) >= thr)
                oof[arm_name][str(tgt)]["pred"].append(cp_te.argmax(1))
                oof[arm_name][str(tgt)]["y"].append(y_te)
                oof[arm_name][str(tgt)]["rid"].append(r_te)
            return cp_tu, cp_te

        # Oracle-evaluated baselines
        y_tu_o, y_te_o = remap_y(d_tune_orc["y"]), remap_y(d_test_orc["y"])
        _eval_arm("W_orc", predict_hgb_finite(clf_w, mask_w, n_w, d_tune_orc["W"]), y_tu_o, predict_hgb_finite(clf_w, mask_w, n_w, d_test_orc["W"]), y_te_o, d_test_orc["rid"])
        _eval_arm("WM_orc_on_orc",
                  predict_hgb_finite(clf_wm_orc, mask_wm, n_wm, np.hstack([d_tune_orc["W"], d_tune_orc["M"]])), y_tu_o,
                  predict_hgb_finite(clf_wm_orc, mask_wm, n_wm, np.hstack([d_test_orc["W"], d_test_orc["M"]])), y_te_o, d_test_orc["rid"])

        # Detected-onset evaluation (note: WM_orc_on_det uses its oracle-tuned T & threshold, matching real deployment!)
        y_tu_d, y_te_d = remap_y(d_tune_det["y"]), remap_y(d_test_det["y"])
        cp_w_tu, cp_w_te = _eval_arm("W_det", predict_hgb_finite(clf_w, mask_w, n_w, d_tune_det["W"]), y_tu_d, predict_hgb_finite(clf_w, mask_w, n_w, d_test_det["W"]), y_te_d, d_test_det["rid"])

        # WM_orc_on_det: temperature & threshold fitted on oracle tuning set, applied to detected-onset test windows
        p_wm_tu_orc = predict_hgb_finite(clf_wm_orc, mask_wm, n_wm, np.hstack([d_tune_orc["W"], d_tune_orc["M"]]))
        T_wm = fit_temperature(p_wm_tu_orc, y_tu_o)
        cp_wm_tu_orc = softmax_temperature(p_wm_tu_orc, T_wm)
        cp_wm_te_det = softmax_temperature(predict_hgb_finite(clf_wm_orc, mask_wm, n_wm, np.hstack([d_test_det["W"], d_test_det["M"]])), T_wm)
        for tgt in TARGETS_W3:
            thr, _, _, _ = tune_msp_threshold(cp_wm_tu_orc, y_tu_o, np.ones(len(y_tu_o), bool), tgt)
            oof["WM_orc_on_det"][str(tgt)]["diag"].append(cp_wm_te_det.max(1) >= thr)
            oof["WM_orc_on_det"][str(tgt)]["pred"].append(cp_wm_te_det.argmax(1))
            oof["WM_orc_on_det"][str(tgt)]["y"].append(y_te_d)
            oof["WM_orc_on_det"][str(tgt)]["rid"].append(d_test_det["rid"])

        # Boost A arms: DOM, OJM, OJM_ENS, OJM_GATE
        _eval_arm("DOM", predict_hgb_finite(clf_dom, mask_dom, n_dom, X_tune_dom), y_tu_d, predict_hgb_finite(clf_dom, mask_dom, n_dom, X_test_dom), y_te_d, d_test_det["rid"])
        cp_ojm_tu, cp_ojm_te = _eval_arm("OJM", predict_hgb_finite(clf_ojm, mask_ojm, n_ojm, X_tune_dom), y_tu_d, predict_hgb_finite(clf_ojm, mask_ojm, n_ojm, X_test_dom), y_te_d, d_test_det["rid"])

        # OJM_ENS: 0.5 * (p_OJM + p_W)
        p_ens_tu = 0.5 * (cp_ojm_tu + cp_w_tu)
        p_ens_te = 0.5 * (cp_ojm_te + cp_w_te)
        _eval_arm("OJM_ENS", p_ens_tu, y_tu_d, p_ens_te, y_te_d, d_test_det["rid"], already_cal=True)

        # OJM_GATE: agreement-gated score (p_OJM if argmax matches W else 0.5 * p_OJM)
        ag_tu = cp_ojm_tu.argmax(1) == cp_w_tu.argmax(1)
        ag_te = cp_ojm_te.argmax(1) == cp_w_te.argmax(1)
        sc_tu = np.where(ag_tu, cp_ojm_tu.max(1), 0.5 * cp_ojm_tu.max(1))
        sc_te = np.where(ag_te, cp_ojm_te.max(1), 0.5 * cp_ojm_te.max(1))
        pr_tu = cp_ojm_tu.argmax(1)
        pr_te = cp_ojm_te.argmax(1)
        for tgt in TARGETS_W3:
            cands = np.unique(np.concatenate([[0.0], np.quantile(sc_tu, np.linspace(0, 1, 401))]))
            pts = [(*eb.cov_risk(sc_tu >= thr, pr_tu != y_tu_d), float(thr)) for thr in cands]
            (_, _, thr), _ = eb.pick(pts, tgt)
            oof["OJM_GATE"][str(tgt)]["diag"].append(sc_te >= thr)
            oof["OJM_GATE"][str(tgt)]["pred"].append(pr_te)
            oof["OJM_GATE"][str(tgt)]["y"].append(y_te_d)
            oof["OJM_GATE"][str(tgt)]["rid"].append(d_test_det["rid"])

    res_arms = {}
    for a in arms:
        res_arms[a] = {}
        for t in TARGETS_W3:
            ts = str(t)
            if not oof[a][ts]["y"]:
                continue
            dg = np.concatenate(oof[a][ts]["diag"])
            pr = np.concatenate(oof[a][ts]["pred"])
            yy = np.concatenate(oof[a][ts]["y"])
            rr = np.concatenate(oof[a][ts]["rid"])
            ev = eval_diag(dg, pr, yy, rr)
            ev.update(bootstrap_ci_by_run(dg, pr != yy, rr, yy))
            res_arms[a][ts] = ev

    abs_e = np.array(onset_stats["abs_err"], np.float64)
    sig_e = np.array(onset_stats["signed_err"], np.float64)
    det_summary = {
        "n_pre_runs": len(sub_runs),
        "classes": {str(c): len(by_cls[c]) for c in valid_cls},
        "fa_pre_rate": float(np.mean(onset_stats["fa_pre"])) if onset_stats["fa_pre"] else 0.0,
        "missed_rate": float(np.mean(onset_stats["missed"])) if onset_stats["missed"] else 0.0,
        "norm_run_fa_rate": float(np.mean(onset_stats["norm_fa"])) if onset_stats["norm_fa"] else 0.0,
        "abs_err_steps_median": float(np.median(abs_e)) if len(abs_e) else None,
        "abs_err_steps_iqr": [float(np.quantile(abs_e, 0.25)), float(np.quantile(abs_e, 0.75))] if len(abs_e) else None,
        "abs_err_sec_median": float(5.0 * np.median(abs_e)) if len(abs_e) else None,
        "signed_err_steps_median": float(np.median(sig_e)) if len(sig_e) else None,
    }
    print(f"[boost_a] done in {time.time()-t0:.1f}s | det={det_summary}", flush=True)
    return {"onset_detector": det_summary, "arms": res_arms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["all", "split", "boost_b", "boost_a"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    meta, Xs = load_cache()
    guard3 = verify_causality(meta, Xs)
    report_path = OUT / "report.json"
    rep = json.loads(report_path.read_text()) if report_path.exists() else {}
    rep["guard3_causality"] = guard3
    rep["dataset"] = "Petrobras 3W v2.0.0 (real WELL-*.parquet only, dev split)"
    rep["split_sha"] = meta["split_sha"]

    if args.part in ("all", "split"):
        rep["split_hierarchy"] = run_split_hierarchy(meta, Xs)
        report_path.write_text(json.dumps(rep, indent=2) + "\n")
    if args.part in ("all", "boost_b"):
        rep["boost_b"] = run_boost_b(meta, Xs)
        report_path.write_text(json.dumps(rep, indent=2) + "\n")
    if args.part in ("all", "boost_a"):
        rep["boost_a"] = run_boost_a(meta, Xs)
        report_path.write_text(json.dumps(rep, indent=2) + "\n")

    print(f"Saved {report_path}", flush=True)


if __name__ == "__main__":
    main()
