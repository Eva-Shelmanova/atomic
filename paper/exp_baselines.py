#!/usr/bin/env python3
"""Standard baselines, a 1D-CNN and model-seed spread on NPPAD (PROTOCOL addenda A8 and A12). A5 data.

    uv run python paper/exp_baselines.py base indist [--keys 0 1 2 3 4]      # score baselines, exp0 folds + probes
    uv run python paper/exp_baselines.py base loso [--keys FLB ...]          # leave-one-scenario-out (A3 design)
    uv run python paper/exp_baselines.py cnn indist|loso [--seeds 42 ...]    # 1D-CNN arms
    uv run python paper/exp_baselines.py seeds indist|loso --seeds 43 44 45 46  # all exp0 arms, other model seeds

Every arm diagnoses only windows that pass the shared deviation gate. Variant "shared" also requires the
shared novelty detector to pass, as every experiment 0 arm does; variant "own" does not, so the arm's
own score is its only check for an unknown situation. Thresholds are tuned on the tuning runs only
(exp0.pick: maximum tuning coverage with tuning selective risk <= target).

The shared part of exp0.fit_score is recomputed here and asserted equal to the stored experiment 0 (A5)
and LOSO (A5) outputs; the seed-42 MSP arms are asserted equal to the stored GBM arms.
Writes paper/results/base_a5/, base_loso_a5/, seeds_a5/s<seed>/, seeds_loso_a5/s<seed>/.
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
from sklearn.neighbors import NearestNeighbors

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
import exp0  # noqa: E402
from exp0 import TARGETS, cov_risk, pick, z_gen7, z_onset  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

RES = ROOT / "paper/results"
OUT = {"indist": RES / "base_a5", "loso": RES / "base_loso_a5"}
OUT_CONF = {"indist": RES / "conf_a5", "loso": RES / "conf_loso_a5"}  # A13
CONTROL = {"indist": RES / "exp0_a5", "loso": RES / "loso_a5"}
SEEDS = (42, 43, 44, 45, 46)          # A8 item 3; the ensemble uses all five, single-model arms use 42
VARIANTS = ("shared", "own")
KNN_K = 50                            # Sun et al. 2022, training set of ~50k
ALPHAS = (0.0005, 0.001, 0.002, 0.005) + tuple(float(a) for a in np.round(np.arange(0.01, 0.5001, 0.01), 2))
CNN = {"width": 64, "hidden": 128, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4, "batch": 256,
       "max_epochs": 60, "patience": 8, "threads": 4}


# ---------------------------------------------------------------- splits and the shared part
def splits(d: exp0.Data, mode: str, key):
    """Exactly the fold designs of exp0.run_fold (indist) and exp0_loso.run (loso)."""
    if mode == "indist":
        k = int(key)
        fit = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
        return fit, d.folds[(k + 1) % 5], {"test": d.folds[k], "probe": d.probe_runs}, d.classes
    L = key
    dev = [r for v in d.folds.values() for r in v]
    fit = [r for j in (2, 3, 4) for r in d.folds[j] if d.scenario[r] != L]
    tune = [r for r in d.folds[1] if d.scenario[r] != L]
    evals = {"loso": [r for r in dev if d.scenario[r] == L], "test": [r for r in d.folds[0] if d.scenario[r] != L]}
    return fit, tune, evals, tuple(c for c in d.classes if c != L)


def prepare(d: exp0.Data, fit_runs, tune_runs, evals: dict, classes) -> dict:
    """The shared part of exp0.fit_score, line for line: guards 1, 1b, 4, deviation gate, novelty detector."""
    from atomic.diagnostics.novelty import fit_novelty
    classes = tuple(classes)
    parts_eval = list(evals)
    every = [set(fit_runs), set(tune_runs)] + [set(v) for v in evals.values()]
    assert not (every[0] & every[1]), "guard 1: fit/tune overlap"
    for e in every[2:]:
        assert not (e & every[0]) and not (e & every[1]), "guard 1: evaluation run used for fitting or tuning"
    assert not (set().union(*every) & d.holdout), "guard 1: holdout run used"
    assert {d.scenario[r] for r in fit_runs} == set(classes) == {d.scenario[r] for r in tune_runs}

    m, s, constant = d.normalisation(fit_runs)
    proxies = d.reg.label_proxies()
    observable = set(d.reg.observable())
    V = [c for i, c in enumerate(d.channels) if c in observable and not constant[i]]
    A = list(d.cfg.allowed_channels)
    assert not (set(V) | set(A)) & proxies, "guard 4: hint channel in model input"
    P = {6: np.array([d.channels.index(c) for c in A]), 82: np.array([d.channels.index(c) for c in V])}

    masks = {"fit": d.win_mask(fit_runs), "tune": d.win_mask(tune_runs),
             **{p: d.win_mask(evals[p]) for p in parts_eval}}
    hs = {p: set(d.whash[mk].tolist()) for p, mk in masks.items()}
    names = list(hs)
    shared_windows = sum(len(hs[a] & hs[b]) for i, a in enumerate(names) for b in names[i + 1:])
    assert shared_windows == 0, f"guard 1b: {shared_windows} identical windows in two parts"
    cls_index = {c: i for i, c in enumerate(classes)}
    y = {part: np.array([cls_index.get(sc, -1) for sc in d.wsc[mk]]) for part, mk in masks.items()}

    nov = d.cfg.raw["novelty"]
    drift = set(nov.get("drift_channels", ()))
    gate_idx = np.array([d.channels.index(c) for c in V if c not in drift])
    anomaly = {}
    for part, mk in masks.items():
        cur, b = d.last[mk][:, gate_idx], d.base[mk][:, gate_idx]
        rel = np.abs(cur - b) / np.maximum(np.abs(b), 1e-3)
        anomaly[part] = (rel > float(nov["rel_threshold"])).sum(1) > int(nov["max_quiet_channels"])

    fit_ri = np.array([d.run_index[r] for r in fit_runs])
    idxV = P[82]
    E = (d.episode[fit_ri][:, idxV] / s[idxV][:, None]).reshape(len(fit_ri), -1)
    Fw = {part: exp0.z_levelslope(d, m, s, idxV, mk) for part, mk in masks.items()}
    Fo = {part: z_onset(d, s, idxV, mk) for part, mk in masks.items()}
    det = fit_novelty(E, d.run_sc[fit_ri], Fw["fit"], d.wsc[masks["fit"]], window_stride=int(nov["window_stride"]))
    epd = {}
    for part in ("tune", *parts_eval):
        wd, _ = det.window_distances(Fw[part])
        epd[part] = (wd, np.array([det.episode_distance(o)[0] for o in Fo[part]]))
    qn = float(nov["threshold_quantile"])
    det.window_threshold = float(np.quantile(epd["tune"][0], qn))
    det.episode_threshold = float(np.quantile(epd["tune"][1], qn))
    novel = {p: (epd[p][0] > det.window_threshold) | (epd[p][1] > det.episode_threshold) for p in ("tune", *parts_eval)}
    elig = {p: anomaly[p] & ~novel[p] for p in ("tune", *parts_eval)}
    ok = {"shared": elig, "own": {p: anomaly[p] for p in ("tune", *parts_eval)}}
    return {"classes": classes, "K": len(classes), "parts_eval": parts_eval, "m": m, "s": s, "P": P, "masks": masks,
            "y": y, "anomaly": anomaly, "novel": novel, "elig": elig, "ok": ok, "V": V,
            "novelty_thresholds": [det.window_threshold, det.episode_threshold],
            "fit_runs": list(fit_runs), "tune_runs": list(tune_runs), **{f"{p}_runs": list(evals[p]) for p in parts_eval}}


def check_shared(ctx: dict, d: exp0.Data, control: dict):
    """The recomputed shared part must equal the stored experiment 0 / LOSO (A5) arrays."""
    for p in ctx["parts_eval"]:
        assert np.array_equal(control[f"run_{p}"], d.wrun[ctx["masks"][p]]), f"check: windows of {p} differ"
        assert np.array_equal(control[f"y_{p}"], ctx["y"][p]), f"check: labels of {p} differ"
        for a in ("anomaly", "novel", "elig"):
            assert np.array_equal(control[f"{a}_{p}"], ctx[a][p]), f"check: {a} of {p} differs"


# ---------------------------------------------------------------- thresholds
def sweep(score: np.ndarray, wrong: np.ndarray, ok: np.ndarray):
    """Points (coverage, risk, t) of 'diagnose iff ok and score >= t' for every unique score of an ok window,
    plus t = inf (no diagnosis). Same points as the loop in exp0.fit_score, in vectorised form."""
    n = len(score)
    se, we = score[ok], wrong[ok]
    order = np.argsort(-se, kind="stable")
    ss, wc = se[order], np.cumsum(we[order])
    pts = [(0.0, 0.0, float("inf"))]
    if len(ss):
        last = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(ss) - 1]
        pts += [(int(i + 1) / n, int(wc[i]) / int(i + 1), float(ss[i])) for i in last]
    return pts


def tune_apply(name: str, score: dict, pred: dict, ctx: dict, out: dict, log: dict):
    """Tune the threshold of a continuous score on the tuning runs, per variant and target; apply it."""
    y = ctx["y"]
    for p in ("tune", *ctx["parts_eval"]):
        out[f"{name}__pred_{p}"] = pred[p]
        out[f"{name}__score_{p}"] = score[p]
    log[name] = {}
    for v in VARIANTS:
        ok = ctx["ok"][v]
        pts = sweep(score["tune"], pred["tune"] != y["tune"], ok["tune"])
        log[name][v] = {}
        for tgt in TARGETS:
            (cv, rk, t), feasible = pick(pts, tgt)
            log[name][v][str(tgt)] = {"threshold": t, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible}
            for p in ctx["parts_eval"]:
                out[f"{name}__{v}__{tgt}__diag_{p}"] = ok[p] & (score[p] >= t)


def conformal(p_cal, y_cal, cal, p_new, alpha):
    """Class-conditional split conformal, nonconformity 1 - p_y. Returns (singleton, its class, quantiles, set size)."""
    K = p_cal.shape[1]
    q = np.full(K, np.inf)
    for c in range(K):
        sc = np.sort(1.0 - p_cal[cal & (y_cal == c), c])
        r = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
        if r <= len(sc):
            q[c] = sc[r - 1]
    S = (1.0 - p_new) <= q[None, :]
    size = S.sum(1)
    return size == 1, S.argmax(1), q, size


def conformal_arms(cell: str, praw: dict, ctx: dict, out: dict, log: dict, tag: str = "", sizes: bool = False):
    """CONF: alpha tuned on the tuning runs (which also calibrate); CONFX: alpha fixed at the target.
    tag names a model seed other than 42 (A13); sizes stores the prediction-set size of every window."""
    y = ctx["y"]
    for name, tuned in ((f"CONF{tag}_{cell}", True), (f"CONFX{tag}_{cell}", False)):
        log[name] = {}
        for v in VARIANTS:
            ok = ctx["ok"][v]
            cal = ok["tune"]
            log[name][v] = {}
            if tuned:
                pts = []
                for a in ALPHAS:
                    one, pr, _, _ = conformal(praw["tune"], y["tune"], cal, praw["tune"], a)
                    pts.append((*cov_risk(ok["tune"] & one, pr != y["tune"]), a))
            for tgt in TARGETS:
                if tuned:
                    (cv, rk, a), feasible = pick(pts, tgt)
                else:
                    a, feasible = float(tgt), None
                    one, pr, _, _ = conformal(praw["tune"], y["tune"], cal, praw["tune"], a)
                    cv, rk = cov_risk(ok["tune"] & one, pr != y["tune"])
                _, _, q, _ = conformal(praw["tune"], y["tune"], cal, praw["tune"], a)
                log[name][v][str(tgt)] = {"alpha": a, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible,
                                          "classes_never_singleton": int(np.isinf(q).sum())}
                for p in ctx["parts_eval"]:
                    one, pr, _, size = conformal(praw["tune"], y["tune"], cal, praw[p], a)
                    out[f"{name}__{v}__{tgt}__diag_{p}"] = ok[p] & one
                    out[f"{name}__{v}__{tgt}__pred_{p}"] = pr
                    if sizes:
                        out[f"{name}__{v}__{tgt}__size_{p}"] = size.astype(np.int8)


# ---------------------------------------------------------------- score baselines
def cell_features(d, ctx, ni, f, parts):
    X = {}
    for p in parts:
        x = z_gen7(d, ctx["m"], ctx["s"], ctx["P"][ni], ctx["masks"][p])
        if f == "WM":
            x = np.concatenate([x, z_onset(d, ctx["s"], ctx["P"][ni], ctx["masks"][p])], 1)
        X[p] = x
    return X


def standardise(X: dict, parts) -> dict:
    """Missing memory deltas (not yet observed) -> 0, then per-feature z-scores on fitting windows."""
    F = np.nan_to_num(X["fit"], nan=0.0)
    mu, sd = F.mean(0), F.std(0)
    keep = sd > 1e-9
    Z = {p: ((np.nan_to_num(X[p], nan=0.0) - mu)[:, keep] / sd[keep]) for p in ("fit", *parts)}
    assert all(np.isfinite(z).all() for z in Z.values())
    return Z


def mahalanobis(Z: dict, yfit: np.ndarray, K: int, parts):
    mu = np.stack([Z["fit"][yfit == c].mean(0) for c in range(K)])
    lw = LedoitWolf(assume_centered=True).fit(Z["fit"] - mu[yfit])
    Lc = np.linalg.cholesky(lw.precision_)
    Mw = mu @ Lc
    sc = {}
    for p in parts:
        W = Z[p] @ Lc
        d2 = (W ** 2).sum(1)[:, None] - 2.0 * W @ Mw.T + (Mw ** 2).sum(1)[None, :]
        sc[p] = -d2.min(1)
    return sc, float(lw.shrinkage_)


def knn(Z: dict, parts):
    nn = NearestNeighbors(n_neighbors=KNN_K, algorithm="brute").fit(Z["fit"])
    return {p: -nn.kneighbors(Z[p], return_distance=True)[0][:, -1] for p in parts}


def entropy(q):
    return -(q * np.log(np.clip(q, 1e-12, 1.0))).sum(-1)


def run_base(d, mode, key, control: dict, fold_json: dict):
    t0 = time.time()
    fit, tune, evals, classes = splits(d, mode, key)
    ctx = prepare(d, fit, tune, evals, classes)
    check_shared(ctx, d, control)
    parts = ("tune", *ctx["parts_eval"])
    y, K = ctx["y"], ctx["K"]
    out = {f"{a}_{p}": ctx[a][p] for a in ("y", "anomaly", "novel", "elig") for p in parts}
    out.update({f"run_{p}": d.wrun[ctx["masks"][p]] for p in parts})
    log = {"key": key, "classes": classes, "knn_k": KNN_K, "seeds": SEEDS, "arms": {}, "members": {},
           **{k: v for k, v in ctx.items() if k.endswith("_runs") or k == "novelty_thresholds"}}
    for (ni, f) in exp0.CELLS:
        cell = f"{ni}_{f}"
        tc = time.time()
        X = cell_features(d, ctx, ni, f, ("fit", *parts))
        cal, raw42, logit42 = {}, None, None
        for seed in SEEDS:
            model = make_model("hgb", seed)
            model.fit(X["fit"], y["fit"])
            assert list(model.classes_) == list(range(K))
            pr = {p: model.predict_proba(X[p]) for p in parts}
            T = fit_temperature(pr["tune"], y["tune"])
            cal[seed] = {p: softmax_temperature(pr[p], T) for p in parts}
            log["members"][f"{cell}_s{seed}"] = {"temperature": T, "n_iter": int(model.n_iter_)}
            if seed == 42:
                raw42 = pr
                logit42 = {p: model.decision_function(X[p]) for p in parts}
            name = f"MSP_{cell}" if seed == 42 else f"MSPs{seed}_{cell}"
            tune_apply(name, {p: cal[seed][p].max(1) for p in parts}, {p: cal[seed][p].argmax(1) for p in parts},
                       ctx, out, log["arms"])
        # seed 42 MSP, shared variant == the stored experiment 0 GBM arm
        g = f"GBM_{cell}"
        for p in ctx["parts_eval"]:
            assert np.array_equal(out[f"MSP_{cell}__pred_{p}"], control[f"{g}__pred_{p}"]), f"check: {g} pred {p}"
            assert np.array_equal(out[f"MSP_{cell}__score_{p}"], control[f"{g}__score_{p}"]), f"check: {g} score {p}"
            for tgt in TARGETS:
                assert np.array_equal(out[f"MSP_{cell}__shared__{tgt}__diag_{p}"],
                                      control[f"{g}__{tgt}__diag_{p}"].astype(bool)), f"check: {g} diag {p} {tgt}"
        for tgt in TARGETS:
            stored = fold_json["arms"][g]["params"][str(tgt)]
            mine = log["arms"][f"MSP_{cell}"]["shared"][str(tgt)]
            assert (mine["tune_coverage"], mine["tune_risk"]) == (stored["tune_coverage"], stored["tune_risk"]), \
                f"check: {g} tuning point {tgt}"
        pred42 = {p: cal[42][p].argmax(1) for p in parts}
        # energy (Liu et al. 2020), T = 1, on the raw multiclass outputs of the seed-42 model
        lg = {p: logit42[p].max(1, keepdims=True) for p in parts}
        energy = {p: (lg[p][:, 0] + np.log(np.exp(logit42[p] - lg[p]).sum(1))) for p in parts}
        tune_apply(f"ENERGY_{cell}", energy, pred42, ctx, out, log["arms"])
        # Mahalanobis (shared covariance, Ledoit-Wolf) and kNN distance on standardised features
        Z = standardise(X, parts)
        maha, shrink = mahalanobis(Z, y["fit"], K, parts)
        tune_apply(f"MAHA_{cell}", maha, pred42, ctx, out, log["arms"])
        log["arms"][f"MAHA_{cell}"]["ledoit_wolf_shrinkage"] = shrink
        log["arms"][f"MAHA_{cell}"]["n_features"] = int(Z["fit"].shape[1])
        tune_apply(f"KNN_{cell}", knn(Z, parts), pred42, ctx, out, log["arms"])
        # ensemble of the five seeds
        Pm = {p: np.mean([cal[s][p] for s in SEEDS], 0) for p in parts}
        mi = {p: entropy(Pm[p]) - np.mean([entropy(cal[s][p]) for s in SEEDS], 0) for p in parts}
        pm = {p: Pm[p].argmax(1) for p in parts}
        tune_apply(f"ENSMI_{cell}", {p: -mi[p] for p in parts}, pm, ctx, out, log["arms"])
        tune_apply(f"ENSMSP_{cell}", {p: Pm[p].max(1) for p in parts}, pm, ctx, out, log["arms"])
        # split conformal on the uncalibrated seed-42 probabilities
        conformal_arms(cell, raw42, ctx, out, log["arms"])
        print(f"{mode} {key} cell {cell}: {time.time() - tc:.0f} s", flush=True)
    log["seconds"] = round(time.time() - t0)
    return out, log


# ---------------------------------------------------------------- A13: conformal seed check
def run_conf(d, mode, key, control: dict, base: dict, cells, seeds):
    """CONF/CONFX and the MSP reference at each model seed (PROTOCOL A13, part 1). Seed 42 must reproduce the
    stored A12 conformal outputs; MSP at every seed must reproduce the stored experiment 0 GBM arm of that seed."""
    t0 = time.time()
    fit, tune, evals, classes = splits(d, mode, key)
    ctx = prepare(d, fit, tune, evals, classes)
    check_shared(ctx, d, control)
    parts = ("tune", *ctx["parts_eval"])
    y, K = ctx["y"], ctx["K"]
    stem = f"fold{key}" if mode == "indist" else key
    out = {f"{a}_{p}": ctx[a][p] for a in ("y", "anomaly", "novel", "elig") for p in parts}
    out.update({f"run_{p}": d.wrun[ctx["masks"][p]] for p in parts})
    log = {"key": key, "classes": classes, "seeds": list(seeds), "cells": list(cells), "arms": {}, "members": {},
           **{k: v for k, v in ctx.items() if k.endswith("_runs") or k == "novelty_thresholds"}}
    for cell in cells:
        ni, f = int(cell.split("_")[0]), cell.split("_")[1]
        X = cell_features(d, ctx, ni, f, ("fit", *parts))
        for seed in seeds:
            tc = time.time()
            model = make_model("hgb", seed)
            model.fit(X["fit"], y["fit"])
            assert list(model.classes_) == list(range(K))
            pr = {p: model.predict_proba(X[p]) for p in parts}
            T = fit_temperature(pr["tune"], y["tune"])
            cal = {p: softmax_temperature(pr[p], T) for p in parts}
            log["members"][f"{cell}_s{seed}"] = {"temperature": T, "n_iter": int(model.n_iter_)}
            tag = "" if seed == 42 else f"s{seed}"
            tune_apply(f"MSP{tag}_{cell}", {p: cal[p].max(1) for p in parts}, {p: cal[p].argmax(1) for p in parts},
                       ctx, out, log["arms"])
            conformal_arms(cell, pr, ctx, out, log["arms"], tag=tag, sizes=True)
            ref = control if seed == 42 else dict(np.load(
                RES / ("seeds_a5" if mode == "indist" else "seeds_loso_a5") / f"s{seed}" / f"{stem}.npz"))
            g = f"GBM_{cell}"
            for p in ctx["parts_eval"]:
                assert np.array_equal(out[f"MSP{tag}_{cell}__pred_{p}"], ref[f"{g}__pred_{p}"]), f"check: {g} s{seed}"
                assert np.array_equal(out[f"MSP{tag}_{cell}__score_{p}"], ref[f"{g}__score_{p}"]), f"check: {g} s{seed}"
                for tgt in TARGETS:
                    assert np.array_equal(out[f"MSP{tag}_{cell}__shared__{tgt}__diag_{p}"],
                                          ref[f"{g}__{tgt}__diag_{p}"].astype(bool)), f"check: {g} s{seed} {p} {tgt}"
                if seed == 42:
                    for a in (f"CONF_{cell}", f"CONFX_{cell}"):
                        for v in VARIANTS:
                            for tgt in TARGETS:
                                for kind in ("diag", "pred"):
                                    k = f"{a}__{v}__{tgt}__{kind}_{p}"
                                    assert np.array_equal(out[k], base[k]), f"check: {k} differs from A12"
            print(f"{mode} {key} {cell} seed {seed}: {time.time() - tc:.0f} s", flush=True)
    log["seconds"] = round(time.time() - t0)
    return out, log


# ---------------------------------------------------------------- 1D-CNN
def window_tensor(d: exp0.Data) -> np.ndarray:
    """Raw 12-point windows of every run in d.wrun order, (N, 12, all channels); checked against guard-1b hashes."""
    W = []
    for r in d.runs:
        _, raw = d.raw(r)
        starts = range(0, len(raw) - exp0.L + 1, exp0.STRIDE)
        W.extend(raw[s:s + exp0.L] for s in starts)
    W = np.stack(W)
    assert len(W) == len(d.wrun)
    h = np.array([int.from_bytes(hashlib.blake2b(np.ascontiguousarray(w).tobytes(), digest_size=8).digest(), "little")
                  for w in W], dtype=np.uint64)
    assert np.array_equal(h, d.whash), "CNN windows differ from the experiment 0 windows"
    assert np.isfinite(W).all()
    return W


def train_cnn(Xw: dict, Xm: dict, y: dict, K: int, seed: int, parts):
    import torch
    from torch import nn
    torch.set_num_threads(CNN["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = Xw["fit"].shape[1]
    mem = 0 if Xm is None else Xm["fit"].shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            w = CNN["width"]
            self.conv = nn.Sequential(nn.Conv1d(C, w, 3, padding=1), nn.ReLU(), nn.Conv1d(w, w, 3, padding=1), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(w * exp0.L + mem, CNN["hidden"]), nn.ReLU(), nn.Dropout(CNN["dropout"]),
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


def run_cnn(d, mode, key, control: dict, W: np.ndarray, seeds, cells):
    t0 = time.time()
    fit, tune, evals, classes = splits(d, mode, key)
    ctx = prepare(d, fit, tune, evals, classes)
    check_shared(ctx, d, control)
    parts = ("tune", *ctx["parts_eval"])
    y, K, m, s = ctx["y"], ctx["K"], ctx["m"], ctx["s"]
    out = {f"run_{p}": d.wrun[ctx["masks"][p]] for p in parts}
    log = {"key": key, "classes": classes, "cnn": CNN, "arms": {}, "training": {},
           **{k: v for k, v in ctx.items() if k.endswith("_runs") or k == "novelty_thresholds"}}
    for (ni, f) in [c for c in exp0.CELLS if f"{c[0]}_{c[1]}" in cells]:
        idx = ctx["P"][ni]
        Xw = {p: np.transpose((W[ctx["masks"][p]][:, :, idx].astype(np.float64) - m[idx]) / s[idx], (0, 2, 1))
              for p in ("fit", *parts)}
        Xm = None if f == "W" else {p: np.nan_to_num(z_onset(d, s, idx, ctx["masks"][p]), nan=0.0)
                                    for p in ("fit", *parts)}
        for seed in seeds:
            tc = time.time()
            proba, tr = train_cnn(Xw, Xm, y, K, seed, parts)
            Tm = fit_temperature(proba["tune"], y["tune"])
            cal = {p: softmax_temperature(proba[p], Tm) for p in parts}
            name = f"CNN_{ni}_{f}" if seed == 42 else f"CNNs{seed}_{ni}_{f}"
            tune_apply(name, {p: cal[p].max(1) for p in parts}, {p: cal[p].argmax(1) for p in parts},
                       ctx, out, log["arms"])
            log["training"][name] = {**tr, "temperature": Tm, "seconds": round(time.time() - tc)}
            print(f"{mode} {key} {name}: epochs {tr['epochs_run']} (best {tr['best_epoch']}), "
                  f"{time.time() - tc:.0f} s", flush=True)
    log["seconds"] = round(time.time() - t0)
    return out, log


# ---------------------------------------------------------------- exp0 arms with other model seeds
def run_seeds(d, mode, keys, seeds):
    orig = exp0.make_model
    for seed in seeds:
        assert seed != 42, "seed 42 is experiment 0 itself"
        exp0.make_model = lambda kind, _seed, seed=seed: orig(kind, seed)  # exp0.fit_score calls make_model("hgb", 42)
        out_dir = RES / ("seeds_a5" if mode == "indist" else "seeds_loso_a5") / f"s{seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {"data": "a5", "model_seed": seed, **exp0.provenance(d, "paper/exp_baselines.py"),
                "classes": d.classes, "runs": d.runs, "run_scenarios": list(d.run_sc), "probe_runs": d.probe_runs,
                "targets": TARGETS}
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
        for key in keys:
            t0 = time.time()
            fit, tune, evals, classes = splits(d, mode, key)
            out, fold = exp0.fit_score(d, fit, tune, evals, classes, check=False, tag=f"seed {seed} {key}")
            stem = f"fold{key}" if mode == "indist" else key
            fold = {("fold" if mode == "indist" else "left_out"): key, **fold, "seconds": round(time.time() - t0)}
            np.savez_compressed(out_dir / f"{stem}.npz", **out)
            (out_dir / f"{stem}.json").write_text(json.dumps(fold, indent=1, default=str))
            print(f"seed {seed} {key} done in {fold['seconds']} s", flush=True)
    exp0.make_model = orig


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("base", "cnn", "seeds", "conf"))
    ap.add_argument("mode", choices=("indist", "loso"))
    ap.add_argument("--keys", nargs="*", help="folds (indist) or left-out scenarios (loso); default all")
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--cells", nargs="*", help="CNN cells (default all four); conf cells (default 6_WM 82_WM)")
    a = ap.parse_args()
    d = exp0.Data(exp0.exclude_a5())
    keys = a.keys or ([str(k) for k in range(5)] if a.mode == "indist" else list(d.classes))
    if a.what == "seeds":
        run_seeds(d, a.mode, keys, a.seeds or [43, 44, 45, 46])
        return
    out_dir = OUT_CONF[a.mode] if a.what == "conf" else OUT[a.mode]
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"meta_{a.what}.json").write_text(json.dumps(
        {"data": "a5", **exp0.provenance(d, "paper/exp_baselines.py"), "classes": d.classes, "runs": d.runs,
         "run_scenarios": list(d.run_sc), "probe_runs": d.probe_runs, "targets": TARGETS}, indent=1, default=str))
    W = window_tensor(d) if a.what == "cnn" else None
    for key in keys:
        stem = f"fold{key}" if a.mode == "indist" else key
        control = dict(np.load(CONTROL[a.mode] / f"{stem}.npz"))
        if a.what == "base":
            fold_json = json.loads((CONTROL[a.mode] / f"{stem}.json").read_text())
            out, log = run_base(d, a.mode, key, control, fold_json)
            tag = stem
        elif a.what == "conf":
            base = dict(np.load(OUT[a.mode] / f"{stem}.npz"))
            out, log = run_conf(d, a.mode, key, control, base, a.cells or ["6_WM", "82_WM"], a.seeds or list(SEEDS))
            tag = stem
        else:
            seeds = a.seeds or [42]
            out, log = run_cnn(d, a.mode, key, control, W, seeds, a.cells or ["6_W", "6_WM", "82_W", "82_WM"])
            tag = f"{stem}_cnn_s{'-'.join(map(str, seeds))}"
        np.savez_compressed(out_dir / f"{tag}.npz", **out)
        (out_dir / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"{a.what} {a.mode} {key} done in {log['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
