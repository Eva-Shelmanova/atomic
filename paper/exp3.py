#!/usr/bin/env python3
"""Experiment 3: model families (GBM, 1D-CNN, GRU) under run-level vs window-level 5-fold splits (PROTOCOL section 6, A15).

    uv run python -I paper/exp3.py --protocol run|win [--keys 0 1 2 3 4]

Evaluates GBM, 1D-CNN, and GRU on NPPAD A5 development data (82 observable channels, cells 82_W and 82_WM)
under:
  - run: pre-registered grouped run-level 5-fold split (paper/splits/folds.json, guards 1 and 1b)
  - win: stratified window-level random 5-fold split (seed 20261215), intentionally mixing windows of the
         same run across fitting, tuning, and test folds to measure split-leakage inflation.

Holdout runs are never read. Outputs go to paper/results/exp3/{run,win}/fold{k}.{npz,json}.
"""
from __future__ import annotations

import argparse
import copy
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.model_selection import StratifiedKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
from exp0 import TARGETS, pick, z_gen7, z_onset  # noqa: E402
from exp_baselines import CNN, sweep, train_cnn, window_tensor  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

OUT = ROOT / "paper/results/exp3"
SPLIT_SEED = 20261215
MODEL_SEED = 42
CELLS = ("W", "WM")
GRU = {"hidden": 64, "layers": 2, "fc": 128, "dropout": 0.2, "lr": 1e-3, "weight_decay": 1e-4,
       "batch": 256, "max_epochs": 60, "patience": 8, "threads": 4}


def train_gru(Xw: dict, Xm: dict, y: dict, K: int, seed: int, parts):
    """2-layer GRU on raw (N, C, L) windows (transposed to (N, L, C)); optional memory deltas appended."""
    import torch
    from torch import nn
    torch.set_num_threads(GRU["threads"])
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = Xw["fit"].shape[1]
    mem = 0 if Xm is None else Xm["fit"].shape[1]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(C, GRU["hidden"], num_layers=GRU["layers"], batch_first=True,
                              dropout=GRU["dropout"] if GRU["layers"] > 1 else 0.0)
            self.head = nn.Sequential(
                nn.Linear(GRU["hidden"] + mem, GRU["fc"]), nn.ReLU(), nn.Dropout(GRU["dropout"]),
                nn.Linear(GRU["fc"], K),
            )

        def forward(self, x, m):
            # x: (B, C, L) -> (B, L, C)
            _, h = self.rnn(x.transpose(1, 2))
            z = h[-1]
            return self.head(z if m is None else torch.cat([z, m], 1))

    T = {p: torch.from_numpy(Xw[p].astype(np.float32)) for p in ("fit", *parts)}
    M = {p: None if Xm is None else torch.from_numpy(Xm[p].astype(np.float32)) for p in ("fit", *parts)}
    yf, yt = torch.from_numpy(y["fit"]), torch.from_numpy(y["tune"])
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=GRU["lr"], weight_decay=GRU["weight_decay"])
    lossf = nn.CrossEntropyLoss()

    def logits(p):
        net.eval()
        with torch.no_grad():
            return torch.cat([net(T[p][i:i + 4096], None if M[p] is None else M[p][i:i + 4096])
                              for i in range(0, len(T[p]), 4096)])

    best, state, best_ep, wait, ep = np.inf, None, -1, 0, 0
    n = len(yf)
    for ep in range(GRU["max_epochs"]):
        net.train()
        perm = torch.from_numpy(rng.permutation(n))
        for b in range(0, n, GRU["batch"]):
            i = perm[b:b + GRU["batch"]]
            loss = lossf(net(T["fit"][i], None if M["fit"] is None else M["fit"][i]), yf[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        val = float(lossf(logits("tune"), yt))
        if val < best:
            best, state, best_ep, wait = val, copy.deepcopy(net.state_dict()), ep, 0
        else:
            wait += 1
            if wait >= GRU["patience"]:
                break
    net.load_state_dict(state)
    proba = {p: torch.softmax(logits(p), 1).numpy().astype(np.float64) for p in parts}
    return proba, {"best_epoch": best_ep, "epochs_run": ep + 1, "tune_ce": best}


def dev_window_mask(d: exp0.Data) -> np.ndarray:
    dev_runs = [r for v in d.folds.values() for r in v]
    return d.win_mask(dev_runs)


def window_folds(d: exp0.Data) -> np.ndarray:
    """Assign each development window (indexed over d.wrun) to a stratified random fold 0..4; -1 for probes."""
    dev_mk = dev_window_mask(d)
    idx = np.flatnonzero(dev_mk)
    cls_i = {c: i for i, c in enumerate(d.classes)}
    y = np.array([cls_i[sc] for sc in d.wsc[idx]])
    fold_of = np.full(len(d.wrun), -1, dtype=np.int8)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SPLIT_SEED)
    for k, (_, test_i) in enumerate(skf.split(idx, y)):
        fold_of[idx[test_i]] = k
    assert (fold_of[idx] >= 0).all()
    return fold_of


def fit_norm_from_windows(W: np.ndarray, fit_mask: np.ndarray):
    """Per-channel mean, std, constant mask computed on fitting windows only (for window-level split)."""
    X = W[fit_mask].astype(np.float64).reshape(-1, W.shape[2])
    m = X.mean(0)
    s = X.std(0)
    constant = s < 1e-12
    s = np.where(constant, 1.0, s)
    return m, s, constant


def tune_and_store(name: str, cal: dict, y: dict, ok_variants: dict, out: dict, log: dict):
    pred = {p: cal[p].argmax(1) for p in ("tune", "test")}
    score = {p: cal[p].max(1) for p in ("tune", "test")}
    for p in ("tune", "test"):
        out[f"{name}__pred_{p}"] = pred[p]
        out[f"{name}__score_{p}"] = score[p]
    log[name] = {}
    for v, ok in ok_variants.items():
        pts = sweep(score["tune"], pred["tune"] != y["tune"], ok["tune"])
        log[name][v] = {}
        for tgt in TARGETS:
            (cv, rk, t), feasible = pick(pts, tgt)
            log[name][v][str(tgt)] = {"threshold": t, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible}
            out[f"{name}__{v}__{tgt}__diag_test"] = ok["test"] & (score["test"] >= t)


def run_fold(d: exp0.Data, W: np.ndarray, protocol: str, k: int, win_fold: np.ndarray):
    t0 = time.time()
    cls_i = {c: i for i, c in enumerate(d.classes)}
    K = len(d.classes)
    if protocol == "run":
        fit_runs = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
        tune_runs = d.folds[(k + 1) % 5]
        test_runs = d.folds[k]
        assert not (set(fit_runs) & set(tune_runs)) and not (set(fit_runs) & set(test_runs)) and not (set(tune_runs) & set(test_runs))
        assert not ((set(fit_runs) | set(tune_runs) | set(test_runs)) & d.holdout), "guard 1: holdout"
        masks = {"fit": d.win_mask(fit_runs), "tune": d.win_mask(tune_runs), "test": d.win_mask(test_runs)}
        hs = {p: set(d.whash[mk].tolist()) for p, mk in masks.items()}
        assert not (hs["fit"] & hs["tune"]) and not (hs["fit"] & hs["test"]) and not (hs["tune"] & hs["test"]), "guard 1b"
        m, s, constant = d.normalisation(fit_runs)
        shared_runs = 0
    else:
        masks = {
            "test": win_fold == k,
            "tune": win_fold == ((k + 1) % 5),
            "fit": (win_fold >= 0) & (win_fold != k) & (win_fold != ((k + 1) % 5)),
        }
        assert not (masks["fit"] & masks["tune"]).any() and not (masks["fit"] & masks["test"]).any()
        assert not (masks["tune"] & masks["test"]).any()
        # Holdout was never loaded into Data; assert again via run IDs
        used_runs = {d.runs[i] for p in ("fit", "tune", "test") for i in np.unique(d.wrun[masks[p]])}
        assert not (used_runs & d.holdout), "guard 1: holdout"
        fit_r = set(np.unique(d.wrun[masks["fit"]]).tolist())
        test_r = set(np.unique(d.wrun[masks["test"]]).tolist())
        shared_runs = len(fit_r & test_r)
        m, s, constant = fit_norm_from_windows(W, masks["fit"])

    proxies = d.reg.label_proxies()
    observable = set(d.reg.observable())
    V = [c for i, c in enumerate(d.channels) if c in observable and not constant[i]]
    assert not (set(V) & proxies), "guard 4: hint channel in input"
    idx = np.array([d.channels.index(c) for c in V])

    y = {p: np.array([cls_i[sc] for sc in d.wsc[masks[p]]], dtype=np.int64) for p in ("fit", "tune", "test")}
    # Deviation gate (identical rule to exp0) + unfiltered variant for apples-to-apples comparison
    nov = d.cfg.raw["novelty"]
    drift = set(nov.get("drift_channels", ()))
    gate_idx = np.array([d.channels.index(c) for c in V if c not in drift])
    anom = {}
    for p in ("tune", "test"):
        cur, b = d.last[masks[p]][:, gate_idx], d.base[masks[p]][:, gate_idx]
        rel = np.abs(cur - b) / np.maximum(np.abs(b), 1e-3)
        anom[p] = (rel > float(nov["rel_threshold"])).sum(1) > int(nov["max_quiet_channels"])
    ok_variants = {
        "all": {"tune": np.ones(len(y["tune"]), bool), "test": np.ones(len(y["test"]), bool)},
        "own": {"tune": anom["tune"], "test": anom["test"]},
    }

    out = {
        "y_tune": y["tune"], "y_test": y["test"],
        "run_tune": d.wrun[masks["tune"]], "run_test": d.wrun[masks["test"]],
        "win_idx_test": np.flatnonzero(masks["test"]),
        "anomaly_tune": anom["tune"], "anomaly_test": anom["test"],
    }
    log = {
        "protocol": protocol, "fold": k, "classes": d.classes, "n_channels": len(V),
        "n_windows": {p: int(masks[p].sum()) for p in ("fit", "tune", "test")},
        "shared_fit_test_runs": shared_runs, "arms": {}, "training": {},
    }

    Xw_raw = {p: np.transpose((W[masks[p]][:, :, idx].astype(np.float64) - m[idx]) / s[idx], (0, 2, 1))
              for p in ("fit", "tune", "test")}

    for f in CELLS:
        # 1. GBM
        tc = time.time()
        Xg = {p: z_gen7(d, m, s, idx, masks[p]) for p in ("fit", "tune", "test")}
        if f == "WM":
            Xg = {p: np.concatenate([Xg[p], z_onset(d, s, idx, masks[p])], 1) for p in ("fit", "tune", "test")}
        model = make_model("hgb", MODEL_SEED)
        model.fit(Xg["fit"], y["fit"])
        pr = {p: model.predict_proba(Xg[p]) for p in ("tune", "test")}
        T = fit_temperature(pr["tune"], y["tune"])
        cal = {p: softmax_temperature(pr[p], T) for p in ("tune", "test")}
        tune_and_store(f"GBM_82_{f}", cal, y, ok_variants, out, log["arms"])
        log["training"][f"GBM_82_{f}"] = {"temperature": T, "n_iter": int(model.n_iter_), "seconds": round(time.time() - tc)}
        print(f"exp3 {protocol} fold {k} GBM_82_{f}: {time.time() - tc:.0f} s", flush=True)

        Xm = None if f == "W" else {p: np.nan_to_num(z_onset(d, s, idx, masks[p]), nan=0.0) for p in ("fit", "tune", "test")}

        # 2. 1D-CNN
        tc = time.time()
        pr, tr = train_cnn(Xw_raw, Xm, y, K, MODEL_SEED, ("tune", "test"))
        T = fit_temperature(pr["tune"], y["tune"])
        cal = {p: softmax_temperature(pr[p], T) for p in ("tune", "test")}
        tune_and_store(f"CNN_82_{f}", cal, y, ok_variants, out, log["arms"])
        log["training"][f"CNN_82_{f}"] = {**tr, "temperature": T, "seconds": round(time.time() - tc)}
        print(f"exp3 {protocol} fold {k} CNN_82_{f}: epochs {tr['epochs_run']} (best {tr['best_epoch']}), {time.time() - tc:.0f} s", flush=True)

        # 3. GRU
        tc = time.time()
        pr, tr = train_gru(Xw_raw, Xm, y, K, MODEL_SEED, ("tune", "test"))
        T = fit_temperature(pr["tune"], y["tune"])
        cal = {p: softmax_temperature(pr[p], T) for p in ("tune", "test")}
        tune_and_store(f"GRU_82_{f}", cal, y, ok_variants, out, log["arms"])
        log["training"][f"GRU_82_{f}"] = {**tr, "temperature": T, "seconds": round(time.time() - tc)}
        print(f"exp3 {protocol} fold {k} GRU_82_{f}: epochs {tr['epochs_run']} (best {tr['best_epoch']}), {time.time() - tc:.0f} s", flush=True)

    log["seconds"] = round(time.time() - t0)
    return out, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("run", "win"), required=True)
    ap.add_argument("--keys", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    a = ap.parse_args()
    d = exp0.Data(exp0.exclude_a5())
    W = window_tensor(d)
    win_fold = window_folds(d)
    out_dir = OUT / a.protocol
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "data": "a5", "protocol": a.protocol, "split_seed": SPLIT_SEED, "model_seed": MODEL_SEED,
        "cnn": CNN, "gru": GRU, **exp0.provenance(d, "paper/exp3.py"),
        "classes": d.classes, "runs": d.runs, "run_scenarios": list(d.run_sc), "targets": TARGETS,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for k in a.keys:
        out, log = run_fold(d, W, a.protocol, k, win_fold)
        np.savez_compressed(out_dir / f"fold{k}.npz", **out)
        (out_dir / f"fold{k}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"exp3 {a.protocol} fold {k} done in {log['seconds']} s", flush=True)


if __name__ == "__main__":
    main()
