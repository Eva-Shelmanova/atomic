#!/usr/bin/env python3
"""Tennessee Eastman, phase 1: in distribution and leave-one-fault-out, onset given (PROTOCOL A8-A11, A13, A14).

    uv run python -I paper/tep_exp.py indist [--keys 0 1 2 3 4] [--seeds 42 43 44 45 46]
    uv run python -I paper/tep_exp.py lofo   [--keys IDV1 ...]  [--seeds 42 43 44 45 46]

Reads development runs from ~/Documents/datasets/tep/runs (fetched by tep_fetch.py; holdout runs are never
read). Windows of 20 samples, stride 10, on the common grid t = 0.05 ... 100 h (A11). Arms as in A12 on the
NPPAD side, through the same scoring code (`exp_baselines`). Writes paper/results/tep/{indist,lofo}/.
"""
from __future__ import annotations

import argparse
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
from exp_baselines import (ALPHAS, KNN_K, TARGETS, VARIANTS, conformal, conformal_arms, cov_risk, entropy,  # noqa: E402
                           knn, mahalanobis, pick, standardise, tune_apply)

from atomic.diagnostics.config import default_config  # noqa: E402
from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402
from atomic.diagnostics.novelty import fit_novelty  # noqa: E402

RUNS = pathlib.Path.home() / "Documents/datasets/tep/runs"
OUT = ROOT / "paper/results/tep"
FOLDS_SHA256 = "3988a33a57b34b183affe675e7c8d2a859c59798c0965d3380023abd8d421c2e"
L, STRIDE = 20, 10                 # A9: 60 min windows, 30 min stride
ONSET_K = (5, 10, 20)              # A9: change since activation at 15, 30, 60 min
N_GRID = 2000                      # A11: t = 0.05 ... 100 h
ONSET_IDX = 599                    # the sample stamped 30.0 h (activation instant, A11)
FIT_EVERY = 4                      # A14: fitting uses every 4th window of the grid
GATE_Q = 0.99                      # A14: gate threshold quantile on normal tuning windows
SEEDS = (42, 43, 44, 45, 46)
CELLS = ("all_W", "all_WM")
PRIMARY = "all_WM"
CLASSES = tuple(f"IDV{i}" for i in range(1, 29))
FAMILIES = {  # PROTOCOL A10
    "step": tuple(f"IDV{i}" for i in range(1, 8)),
    "random variation": tuple(f"IDV{i}" for i in (8, 9, 10, 11, 12, 21, 22, 23, 24, 25, 26, 27, 28)),
    "slow drift": ("IDV13",),
    "sticking": ("IDV14", "IDV15"),
    "unknown": tuple(f"IDV{i}" for i in range(16, 21)),
}


def run_file(run_id: str) -> pathlib.Path:
    group, run = run_id.split("/", 1)
    return RUNS / f"{group}_{run.replace('/', '-')}.npz"


class TEPData:
    """Window features of every development fault run and the distinct normal-operation runs."""

    def __init__(self):
        fp = ROOT / "paper/splits/tep_folds.json"
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert sha == FOLDS_SHA256, f"tep_folds.json changed: {sha}"
        meta = json.loads(fp.read_text())
        self.folds = {int(k): v for k, v in meta["folds"].items()}
        self.normal_runs = list(meta["normal_runs"])
        manifest = json.loads((ROOT / "paper/splits/tep_subset.json").read_text())
        self.holdout = frozenset(f"{g}/{r}" for g, v in manifest["groups"].items() for r in v["holdout"])
        dev = [r for v in self.folds.values() for r in v]
        assert not (set(dev) | set(self.normal_runs)) & self.holdout, "guard 1: holdout run listed"
        self.runs = dev + self.normal_runs
        self.cls = {r: (r.split("_")[0] if not r.startswith("NORMAL/") else None) for r in self.runs}
        self.group = {r: r.split("/")[0] for r in self.runs}
        self.classes = CLASSES
        self.cfg = default_config()
        self._load()

    def raw(self, run_id: str):
        """(time, values) on the A11 grid; the time column is never a model input (A10)."""
        assert run_id not in self.holdout, "holdout run accessed"
        with np.load(run_file(run_id), allow_pickle=False) as z:
            pd, idv = z["processdata"], z["idv_init"]
        if len(pd) == N_GRID + 1:
            assert pd[0, 0] == 0.0
            pd = pd[1:]
        assert pd.shape == (N_GRID, 54), f"{run_id}: {pd.shape}"
        assert np.allclose(pd[:, 0], 0.05 * np.arange(1, N_GRID + 1), atol=1e-6), f"{run_id}: time grid"
        assert abs(pd[ONSET_IDX, 0] - 30.0) < 1e-6
        active = np.flatnonzero(idv[1] != 0)
        if self.cls[run_id] is None:
            assert len(active) == 0, f"{run_id}: fault active in a normal-operation run"
        else:
            k = int(self.cls[run_id][3:]) - 1
            assert list(active) == [k] and abs(idv[2, k] - 30.0) < 1e-9, f"{run_id}: idv_init disagrees with label"
        return pd[:, 0].copy(), pd[:, 1:].astype(np.float64)

    @staticmethod
    def run_features(time_: np.ndarray, raw: np.ndarray, faulty: bool):
        T, C = raw.shape
        v = np.lib.stride_tricks.sliding_window_view(raw, L, axis=0)[::STRIDE]   # (N, C, L)
        v = np.transpose(v, (0, 2, 1))                                           # (N, L, C)
        t = np.arange(L, dtype=np.float64)
        tc = t - t.mean()
        slope = np.einsum("t,ntc->nc", tc, v - v.mean(1, keepdims=True)) / float((tc ** 2).sum())
        gen7 = np.stack([v[:, 0], v[:, -1], v.mean(1), v.std(1), v.min(1), v.max(1), slope], axis=2)
        starts = np.arange(0, T - L + 1, STRIDE)
        ends = starts + L - 1
        post = (time_[ends] > 30.0) if faulty else np.zeros(len(starts), bool)   # A11: strictly after 30 h
        onset = np.full((len(starts), C, 3), np.nan)
        episode = np.full((C, 3), np.nan)
        if faulty:
            for j, k in enumerate(ONSET_K):
                episode[:, j] = raw[ONSET_IDX + k] - raw[ONSET_IDX]
                seen = post & (ONSET_IDX + k <= ends)
                onset[seen, :, j] = episode[:, j]
        return gen7, onset, episode, post, starts

    def _causality_check(self, n_runs: int = 12):
        """Guard 3: a window's features must not change when the samples after it are corrupted."""
        rng = np.random.default_rng(1)
        dev = [r for r in self.runs if self.cls[r] is not None]
        for r in rng.choice(dev, n_runs, replace=False):
            time_, raw = self.raw(str(r))
            base = self.run_features(time_, raw, True)
            for w in rng.choice(len(base[0]), 4, replace=False):
                end = w * STRIDE + L - 1
                bad = raw.copy()
                bad[end + 1:] = rng.normal(0, 1e6, bad[end + 1:].shape)
                alt = self.run_features(time_, bad, True)
                assert np.allclose(base[0][w], alt[0][w], rtol=1e-9, atol=1e-12), "guard 3: future leaks (window)"
                assert np.array_equal(base[1][w], alt[1][w], equal_nan=True), "guard 3: future leaks (memory)"

    def _load(self):
        t0 = time.time()
        G, ON, EP, POST, WRUN, WH, FIT = [], [], [], [], [], [], []
        for i, r in enumerate(self.runs):
            time_, raw = self.raw(r)
            g, on, ep, post, starts = self.run_features(time_, raw, self.cls[r] is not None)
            G.append(g.astype(np.float32)); ON.append(on.astype(np.float32)); EP.append(ep); POST.append(post)
            WRUN.append(np.full(len(g), i)); FIT.append((starts // STRIDE) % FIT_EVERY == 0)
            WH.append(np.array([int.from_bytes(hashlib.blake2b(np.ascontiguousarray(raw[s:s + L]).tobytes(),
                                                               digest_size=8).digest(), "little") for s in starts],
                               dtype=np.uint64))
            if i == 0:
                self.n_channels = raw.shape[1]
        self.gen7 = np.concatenate(G)        # (N, 53, 7), float32 storage; scaled in float64 per fold
        self.onset = np.concatenate(ON)      # (N, 53, 3), NaN until observed / before activation
        self.episode = np.stack(EP)          # (R, 53, 3)
        self.post = np.concatenate(POST)     # window ends strictly after 30 h in a fault run
        self.wrun = np.concatenate(WRUN)
        self.wfit = np.concatenate(FIT)
        self.whash = np.concatenate(WH)
        self.run_index = {r: i for i, r in enumerate(self.runs)}
        self.run_cls = np.array([self.cls[r] or "NORMAL" for r in self.runs])
        self.wcls = self.run_cls[self.wrun]
        self.channels = [f"v{j + 1}" for j in range(self.n_channels)]
        self._causality_check()
        print(f"TEP features: {len(self.wrun)} windows, {len(self.runs)} runs, {time.time() - t0:.0f} s", flush=True)

    def win_mask(self, runs) -> np.ndarray:
        return np.isin(self.wrun, np.array([self.run_index[r] for r in runs]))

    def normalisation(self, fit_runs):
        rows = np.concatenate([self.raw(r)[1] for r in fit_runs])
        mean, std = rows.mean(0), rows.std(0)
        constant = std < 1e-9
        return mean, np.where(constant, 1.0, std), constant


def splits(d: TEPData, mode: str, key):
    """indist: the experiment 0 fold design; lofo: the A3 design with faults in place of scenarios (A14)."""
    if mode == "indist":
        k = int(key)
        fit = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
        return fit, d.folds[(k + 1) % 5], {"test": d.folds[k]}, d.classes
    F = key
    dev = [r for v in d.folds.values() for r in v]
    fit = [r for j in (2, 3, 4) for r in d.folds[j] if d.cls[r] != F]
    tune = [r for r in d.folds[1] if d.cls[r] != F]
    evals = {"lofo": [r for r in dev if d.cls[r] == F], "test": [r for r in d.folds[0] if d.cls[r] != F]}
    return fit, tune, evals, tuple(c for c in d.classes if c != F)


def prepare(d: TEPData, fit_runs, tune_runs, evals: dict, classes, with_normal: bool) -> dict:
    """Shared parts (A14): normalisation, statistical deviation gate, novelty detector (thesis method)."""
    classes = tuple(classes)
    parts_eval = list(evals)
    every = [set(fit_runs), set(tune_runs)] + [set(v) for v in evals.values()]
    assert not (every[0] & every[1]), "guard 1: fit/tune overlap"
    for e in every[2:]:
        assert not (e & every[0]) and not (e & every[1]), "guard 1: evaluation run used for fitting or tuning"
    assert not (set().union(*every) & d.holdout), "guard 1: holdout run used"
    assert {d.cls[r] for r in fit_runs} == set(classes) == {d.cls[r] for r in tune_runs}

    m, s, constant = d.normalisation(fit_runs)
    idx = np.flatnonzero(~constant)
    mk = {"fit": d.win_mask(fit_runs) & d.post & d.wfit, "fitN": d.win_mask(fit_runs) & ~d.post,
          "tune": d.win_mask(tune_runs) & d.post, "tuneN": d.win_mask(tune_runs) & ~d.post}
    for p in parts_eval:
        mk[p] = d.win_mask(evals[p]) & d.post
        mk[f"{p}N"] = d.win_mask(evals[p]) & ~d.post
    if with_normal:
        mk["normal"] = d.win_mask(d.normal_runs)
    # guard 1b: no window content in two of fitting / tuning / evaluation runs
    run_parts = {"fit": mk["fit"] | mk["fitN"], "tune": mk["tune"] | mk["tuneN"],
                 **{p: mk[p] | mk[f"{p}N"] for p in parts_eval}}
    hs = {p: set(d.whash[v].tolist()) for p, v in run_parts.items()}
    names = list(hs)
    shared_windows = sum(len(hs[a] & hs[b]) for i, a in enumerate(names) for b in names[i + 1:])
    assert shared_windows == 0, f"guard 1b: {shared_windows} identical windows in two parts"
    cls_index = {c: i for i, c in enumerate(classes)}
    y = {p: (np.array([cls_index.get(c, -1) for c in d.wcls[v]]) if not (p.endswith("N") or p == "normal")
             else np.full(int(v.sum()), -1)) for p, v in mk.items()}  # windows before activation are normal
    for p in ("fit", "tune"):
        assert (y[p] >= 0).all()

    # statistical deviation gate (A14): Mahalanobis distance of the window features from normal operation
    W = {p: exp0.z_gen7(d, m, s, idx, v) for p, v in mk.items() if p != "fit"}
    mu = W["fitN"].mean(0)
    lw = LedoitWolf().fit(W["fitN"])
    Lc = np.linalg.cholesky(lw.precision_)
    t2 = {p: (((x - mu) @ Lc) ** 2).sum(1) for p, x in W.items() if p not in ("fit", "fitN")}
    del W
    gate_thr = float(np.quantile(t2["tuneN"], GATE_Q))
    anomaly = {p: v > gate_thr for p, v in t2.items()}

    # novelty detector: the thesis method, unchanged (A14)
    nov = d.cfg.raw["novelty"]
    fit_ri = np.array([d.run_index[r] for r in fit_runs])
    E = (d.episode[fit_ri][:, idx] / s[idx][:, None]).reshape(len(fit_ri), -1)
    Fw = {p: exp0.z_levelslope(d, m, s, idx, mk[p]) for p in ("fit", "tune", *parts_eval)}
    Fo = {p: exp0.z_onset(d, s, idx, mk[p]) for p in ("tune", *parts_eval)}
    det = fit_novelty(E, d.run_cls[fit_ri], Fw["fit"], d.wcls[mk["fit"]], window_stride=int(nov["window_stride"]))
    epd = {}
    for p in ("tune", *parts_eval):
        wd, _ = det.window_distances(Fw[p])
        epd[p] = (wd, np.array([det.episode_distance(o)[0] for o in Fo[p]]))
    qn = float(nov["threshold_quantile"])
    det.window_threshold = float(np.quantile(epd["tune"][0], qn))
    det.episode_threshold = float(np.quantile(epd["tune"][1], qn))
    novel = {p: (epd[p][0] > det.window_threshold) | (epd[p][1] > det.episode_threshold) for p in ("tune", *parts_eval)}
    elig = {p: anomaly[p] & ~novel[p] for p in ("tune", *parts_eval)}
    ok = {"shared": elig, "own": {p: anomaly[p] for p in ("tune", *parts_eval)}}
    return {"classes": classes, "K": len(classes), "parts_eval": parts_eval, "m": m, "s": s, "idx": idx,
            "masks": mk, "y": y, "anomaly": anomaly, "novel": novel, "elig": elig, "ok": ok, "t2": t2,
            "gate_threshold": gate_thr, "gate_shrinkage": float(lw.shrinkage_),
            "novelty_thresholds": [det.window_threshold, det.episode_threshold],
            "constant_channels": [int(j) for j in np.flatnonzero(constant)], "shared_window_contents": shared_windows,
            "fit_runs": list(fit_runs), "tune_runs": list(tune_runs), **{f"{p}_runs": list(evals[p]) for p in parts_eval}}


def features(d, ctx, cell, parts):
    X = {}
    for p in parts:
        x = exp0.z_gen7(d, ctx["m"], ctx["s"], ctx["idx"], ctx["masks"][p])
        if cell.endswith("_WM"):
            x = np.concatenate([x, exp0.z_onset(d, ctx["s"], ctx["idx"], ctx["masks"][p])], 1)
        X[p] = x
    return X


def perclass_arm(name, praw, ctx, out, log):
    """PCT (A14, descriptive): diagnose the argmax class c if p_c >= 1 - q_c, with the conformal class quantiles
    q_c of CONF and alpha tuned by the A1 rule; CONF without its single-class condition."""
    y = ctx["y"]
    log[name] = {}
    pred = {p: praw[p].argmax(1) for p in praw}
    for p in praw:
        out[f"{name}__pred_{p}"] = pred[p]
    for v in VARIANTS:
        ok = ctx["ok"][v]
        cal = ok["tune"]
        pts = []
        for a in ALPHAS:
            q = conformal(praw["tune"], y["tune"], cal, praw["tune"], a)[2]
            acc = 1.0 - praw["tune"][np.arange(len(pred["tune"])), pred["tune"]] <= q[pred["tune"]]
            pts.append((*cov_risk(ok["tune"] & acc, pred["tune"] != y["tune"]), a))
        log[name][v] = {}
        for tgt in TARGETS:
            (cv, rk, a), feasible = pick(pts, tgt)
            q = conformal(praw["tune"], y["tune"], cal, praw["tune"], a)[2]
            log[name][v][str(tgt)] = {"alpha": a, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible}
            for p in ctx["parts_eval"]:
                acc = 1.0 - praw[p][np.arange(len(pred[p])), pred[p]] <= q[pred[p]]
                out[f"{name}__{v}__{tgt}__diag_{p}"] = ok[p] & acc


def run_key(d: TEPData, mode: str, key, seeds):
    t0 = time.time()
    fit, tune, evals, classes = splits(d, mode, key)
    ctx = prepare(d, fit, tune, evals, classes, with_normal=(mode == "indist"))
    parts = ("tune", *ctx["parts_eval"])
    y, K = ctx["y"], ctx["K"]
    out = {f"{a}_{p}": ctx[a][p] for a in ("anomaly", "novel", "elig") for p in parts}
    out.update({f"y_{p}": y[p] for p in parts})
    out.update({f"run_{p}": d.wrun[v] for p, v in ctx["masks"].items() if p not in ("fit", "fitN")})
    out.update({f"gate_{p}": ctx["anomaly"][p] for p in ctx["anomaly"] if p.endswith("N") or p == "normal"})
    log = {"key": key, "classes": classes, "seeds": list(seeds), "cells": CELLS, "arms": {}, "members": {},
           "n_fit_windows": int(ctx["masks"]["fit"].sum()), "n_fitN_windows": int(ctx["masks"]["fitN"].sum()),
           **{k: v for k, v in ctx.items() if k.endswith("_runs") or k in (
               "gate_threshold", "gate_shrinkage", "novelty_thresholds", "constant_channels", "shared_window_contents")}}
    print(f"{mode} {key}: shared parts {time.time() - t0:.0f} s, {log['n_fit_windows']} fitting windows", flush=True)
    for cell in CELLS:
        X = features(d, ctx, cell, ("fit", *parts))
        cell_seeds = seeds if cell == PRIMARY else [s for s in seeds if s == 42]
        cal, raw42, logit42 = {}, None, None
        for seed in cell_seeds:
            tc = time.time()
            model = make_model("hgb", seed)
            model.fit(X["fit"], y["fit"])
            assert list(model.classes_) == list(range(K))
            pr = {p: model.predict_proba(X[p]) for p in parts}
            T = fit_temperature(pr["tune"], y["tune"])
            cal[seed] = {p: softmax_temperature(pr[p], T) for p in parts}
            log["members"][f"{cell}_s{seed}"] = {"temperature": T, "n_iter": int(model.n_iter_)}
            tag = "" if seed == 42 else f"s{seed}"
            tune_apply(f"MSP{tag}_{cell}", {p: cal[seed][p].max(1) for p in parts},
                       {p: cal[seed][p].argmax(1) for p in parts}, ctx, out, log["arms"])
            conformal_arms(cell, pr, ctx, out, log["arms"], tag=tag, sizes=True)
            perclass_arm(f"PCT{tag}_{cell}", pr, ctx, out, log["arms"])
            if seed == 42:
                raw42 = pr
                logit42 = {p: model.decision_function(X[p]) for p in parts}
            print(f"{mode} {key} {cell} seed {seed}: {time.time() - tc:.0f} s", flush=True)
        if 42 not in cal:
            continue
        tc = time.time()
        pred42 = {p: cal[42][p].argmax(1) for p in parts}
        lg = {p: logit42[p].max(1, keepdims=True) for p in parts}
        tune_apply(f"ENERGY_{cell}", {p: lg[p][:, 0] + np.log(np.exp(logit42[p] - lg[p]).sum(1)) for p in parts},
                   pred42, ctx, out, log["arms"])
        Z = standardise(X, parts)
        maha, shrink = mahalanobis(Z, y["fit"], K, parts)
        tune_apply(f"MAHA_{cell}", maha, pred42, ctx, out, log["arms"])
        log["arms"][f"MAHA_{cell}"]["ledoit_wolf_shrinkage"] = shrink
        tune_apply(f"KNN_{cell}", knn(Z, parts), pred42, ctx, out, log["arms"])
        if len(cal) == len(SEEDS):
            Pm = {p: np.mean([cal[s][p] for s in SEEDS], 0) for p in parts}
            mi = {p: entropy(Pm[p]) - np.mean([entropy(cal[s][p]) for s in SEEDS], 0) for p in parts}
            pm = {p: Pm[p].argmax(1) for p in parts}
            tune_apply(f"ENSMI_{cell}", {p: -mi[p] for p in parts}, pm, ctx, out, log["arms"])
            tune_apply(f"ENSMSP_{cell}", {p: Pm[p].max(1) for p in parts}, pm, ctx, out, log["arms"])
        print(f"{mode} {key} {cell} score baselines: {time.time() - tc:.0f} s", flush=True)
    log["seconds"] = round(time.time() - t0)
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("indist", "lofo"))
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    a = ap.parse_args()
    d = TEPData()
    keys = a.keys or ([str(k) for k in range(5)] if a.mode == "indist" else list(d.classes))
    out_dir = OUT / a.mode
    out_dir.mkdir(parents=True, exist_ok=True)
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", "paper/tep_exp.py", "paper/exp_baselines.py",
                                 "paper/exp0.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (out_dir / "meta.json").write_text(json.dumps(
        {"git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256, "seeds": a.seeds,
         "runs": d.runs, "run_classes": list(d.run_cls), "run_groups": [d.group[r] for r in d.runs],
         "classes": d.classes, "fit_every": FIT_EVERY, "gate_quantile": GATE_Q, "knn_k": KNN_K}, indent=1))
    for key in keys:
        stem = f"fold{key}" if a.mode == "indist" else key
        out, log = run_key(d, a.mode, key, a.seeds)
        np.savez_compressed(out_dir / f"{stem}.npz", **out)
        (out_dir / f"{stem}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"{a.mode} {key} done in {log['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
