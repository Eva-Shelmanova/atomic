#!/usr/bin/env python3
"""A32 locked 3W claim analyses: ABS re-score, risk-coverage, within-well, label shuffle.

Holdout parquet files are not read.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import asset_inv as ai  # noqa: E402
import w3_exp as w3  # noqa: E402

from atomic.diagnostics.generator import make_model  # noqa: E402

OUT = ROOT / "paper/results/w3_claim"
SEED = 42
N_SHUFFLE = 20
SHUFFLE_SEED = 20261222
B_BOOT = 1000
MULTI_EVAL_WELL = "WELL-00014"


def metrics(y, pred, wells) -> dict:
    y = np.asarray(y)
    pred = np.asarray(pred)
    wells = np.asarray(wells)
    recalls = []
    per_well = []
    for c in sorted(set(y.tolist())):
        m = y == c
        recalls.append(float((pred[m] == y[m]).mean()) if m.any() else 0.0)
    well_acc = {}
    for w in sorted(set(wells.tolist())):
        m = wells == w
        well_acc[str(w)] = float((pred[m] == y[m]).mean()) if m.any() else 0.0
        per_well.append(well_acc[str(w)])
    return {
        "n_windows": int(len(y)),
        "acc_window": float((pred == y).mean()) if len(y) else 0.0,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "mean_per_well_acc": float(np.mean(per_well)) if per_well else 0.0,
        "per_well_acc": well_acc,
        "n_wells": int(len(per_well)),
    }


def fit_abs_fold(fit_r, tune_r, test_r, Xs, well_split: bool):
    mu, sd, keep = w3.fit_scaler_nan([Xs[r["rid"]] for r in fit_r])
    Xf, yf, _, _ = ai.w3_windows(fit_r, Xs, mu, sd, keep, False, False)
    Xt, yt, _, _ = ai.w3_windows(tune_r, Xs, mu, sd, keep, False, False)
    Xe, ye, rid_e, _ = ai.w3_windows(test_r, Xs, mu, sd, keep, False, False)
    well_of = {r["rid"]: r["well"] for r in test_r}
    if well_split:
        seen = sorted(set(yf.tolist()))
        remap = {c: i for i, c in enumerate(seen)}
        tune_seen = np.isin(yt, seen)
        test_seen = np.isin(ye, seen)
        yf_m = np.array([remap[c] for c in yf], np.int32)
        yt_m = np.array([remap[c] for c in yt[tune_seen]], np.int32)
        ye_m = np.array([remap[c] for c in ye[test_seen]], np.int32)
        Xf_s, Xt_s, Xe_s = ai.col_standardize(Xf, Xt[tune_seen], Xe[test_seen])
        cp_tune, cp_test = ai.fit_predict(Xf_s, yf_m, Xt_s, yt_m, Xe_s, len(seen), True)
        inv = {i: c for c, i in remap.items()}
        pred = np.array([inv[int(p)] for p in cp_test.argmax(1)], np.int32)
        return {
            "y": ye[test_seen],
            "pred": pred,
            "well": np.array([well_of[int(r)] for r in rid_e[test_seen]]),
            "rid": rid_e[test_seen],
            "score": cp_test.max(1),
            "tune_score": cp_tune.max(1),
            "tune_y": yt[tune_seen],
            "tune_pred": np.array([inv[int(p)] for p in cp_tune.argmax(1)], np.int32),
            "n_dropped": int((~test_seen).sum()),
        }
    Xf_s, Xt_s, Xe_s = ai.col_standardize(Xf, Xt, Xe)
    cp_tune, cp_test = ai.fit_predict(Xf_s, yf, Xt_s, yt, Xe_s, w3.K, True)
    return {
        "y": ye,
        "pred": cp_test.argmax(1).astype(np.int32),
        "well": np.array([well_of[int(r)] for r in rid_e]),
        "rid": rid_e,
        "score": cp_test.max(1),
        "tune_score": cp_tune.max(1),
        "tune_y": yt,
        "tune_pred": cp_tune.argmax(1).astype(np.int32),
        "n_dropped": 0,
    }


def risk_coverage(score, pred, y, n_pts: int = 21) -> list[dict]:
    order = np.argsort(-score)
    rows = []
    n = len(y)
    for cov in np.linspace(0.05, 1.0, n_pts):
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        rows.append({
            "coverage": float(k / n),
            "risk": float((pred[idx] != y[idx]).mean()),
        })
    return rows


def well_bootstrap_rc(score, pred, y, wells, B=B_BOOT, seed=SHUFFLE_SEED) -> dict:
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(wells.tolist())))
    by = {w: np.flatnonzero(wells == w) for w in uniq}
    base = risk_coverage(score, pred, y)
    boots = [[] for _ in base]
    for _ in range(B):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[w] for w in draw])
        rc = risk_coverage(score[idx], pred[idx], y[idx])
        for i, row in enumerate(rc):
            boots[i].append(row["risk"])
    out = []
    for i, row in enumerate(base):
        lo, hi = np.quantile(boots[i], [0.025, 0.975])
        out.append({**row, "risk_ci": [float(lo), float(hi)]})
    return {"curve": out, "B": B}


def run_locked_rescore(fault, Xs) -> dict:
    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te_i] = fi
    run_fold = np.array([r["fold"] for r in fault], np.int32)

    def collect(split, fold_ids):
        parts = []
        for k in range(5):
            tune_f = (k + 1) % 5
            fit_r = [fault[i] for i in range(len(fault)) if fold_ids[i] not in (k, tune_f)]
            tune_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == tune_f]
            test_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == k]
            rec = fit_abs_fold(fit_r, tune_r, test_r, Xs, well_split=(split == "well"))
            rec["fold"] = k
            rec["fit_wells_by_cls"] = None
            if split == "well":
                fit_wells_by_cls = defaultdict(set)
                for r in fit_r:
                    fit_wells_by_cls[r["cls"]].add(r["well"])
                rec["support"] = np.array(
                    [len(fit_wells_by_cls[w3.TRAIN_CLASSES[int(c)]]) for c in rec["y"]], np.int32
                )
            parts.append(rec)
            print(f"rescore {split} fold {k}: acc {(rec['pred']==rec['y']).mean():.3f} n={len(rec['y'])}", flush=True)
        y = np.concatenate([p["y"] for p in parts])
        pred = np.concatenate([p["pred"] for p in parts])
        well = np.concatenate([p["well"] for p in parts])
        score = np.concatenate([p["score"] for p in parts])
        out = metrics(y, pred, well)
        out["n_dropped"] = int(sum(p["n_dropped"] for p in parts))
        if split == "well":
            support = np.concatenate([p["support"] for p in parts])
            out["acc_support_1"] = float((pred[support == 1] == y[support == 1]).mean()) if np.any(support == 1) else None
            out["acc_support_ge2"] = float((pred[support >= 2] == y[support >= 2]).mean()) if np.any(support >= 2) else None
            out["n_support_1"] = int(np.sum(support == 1))
            out["n_support_ge2"] = int(np.sum(support >= 2))
            out["risk_coverage"] = well_bootstrap_rc(score, pred, y, well)
        np.savez_compressed(
            OUT / f"{split}_abs.npz",
            y=y, pred=pred, well=well, score=score,
        )
        return out

    return {
        "run": collect("run", run_fold),
        "well": collect("well", well_fold),
    }


def run_within_well(fault, Xs) -> dict:
    runs = [r for r in fault if r["well"] == MULTI_EVAL_WELL]
    y_all, pred_all = [], []
    for i, held in enumerate(runs):
        fit_r = [r for j, r in enumerate(runs) if j != i]
        # tune on the held-out run is forbidden; use a second left-out run when possible
        if len(fit_r) < 3:
            continue
        tune_r = [fit_r[0]]
        fit_r = fit_r[1:]
        rec = fit_abs_fold(fit_r, tune_r, [held], Xs, well_split=False)
        y_all.append(rec["y"])
        pred_all.append(rec["pred"])
        print(f"within {MULTI_EVAL_WELL} leave {held['rid']}: acc {(rec['pred']==rec['y']).mean():.3f}", flush=True)
    y = np.concatenate(y_all)
    pred = np.concatenate(pred_all)
    wells = np.array([MULTI_EVAL_WELL] * len(y))
    out = metrics(y, pred, wells)
    out["well"] = MULTI_EVAL_WELL
    out["protocol"] = "leave-one-run-out; first remaining run used for tuning"
    return out


def run_shuffle(fault, Xs) -> dict:
    single_wells = []
    cls_by_well = defaultdict(set)
    for r in fault:
        cls_by_well[r["well"]].add(r["cls"])
    single_wells = sorted(w for w, cs in cls_by_well.items() if len(cs) == 1)
    well_label = {w: next(iter(cls_by_well[w])) for w in single_wells}
    rng = np.random.default_rng(SHUFFLE_SEED)
    run_fold = np.array([r["fold"] for r in fault], np.int32)
    null = []
    labels = [well_label[w] for w in single_wells]
    for b in range(N_SHUFFLE):
        shuffled = labels.copy()
        rng.shuffle(shuffled)
        mapping = dict(zip(single_wells, shuffled))
        fault_b = []
        for r in fault:
            rr = dict(r)
            if r["well"] in mapping:
                rr["cls"] = mapping[r["well"]]
            fault_b.append(rr)
        ys, ps = [], []
        for k in range(5):
            tune_f = (k + 1) % 5
            fit_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] not in (k, tune_f)]
            tune_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] == tune_f]
            test_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] == k]
            rec = fit_abs_fold(fit_r, tune_r, test_r, Xs, well_split=False)
            ys.append(rec["y"])
            ps.append(rec["pred"])
        y = np.concatenate(ys)
        p = np.concatenate(ps)
        acc = float((p == y).mean())
        null.append(acc)
        print(f"shuffle {b+1}/{N_SHUFFLE}: run acc {acc:.3f}", flush=True)
    real = 0.964549578742709
    return {
        "B": N_SHUFFLE,
        "seed": SHUFFLE_SEED,
        "null_acc": null,
        "null_mean": float(np.mean(null)),
        "null_min": float(np.min(null)),
        "null_max": float(np.max(null)),
        "real_run_acc": real,
        "real_inside_null_range": bool(min(null) <= real <= max(null)),
        "n_null_ge_real": int(sum(a >= real for a in null)),
    }


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    report = {
        "rescore": run_locked_rescore(fault, Xs),
        "within_well": run_within_well(fault, Xs),
        "shuffle": run_shuffle(fault, Xs),
        "seconds": None,
    }
    report["seconds"] = round(time.time() - t0)
    path = OUT / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "run": {k: report["rescore"]["run"][k] for k in ("acc_window", "macro_recall", "mean_per_well_acc")},
        "well": {k: report["rescore"]["well"][k] for k in ("acc_window", "macro_recall", "mean_per_well_acc", "acc_support_1", "acc_support_ge2")},
        "within_well_acc": report["within_well"]["acc_window"],
        "shuffle_null_mean": report["shuffle"]["null_mean"],
        "real_inside_null": report["shuffle"]["real_inside_null_range"],
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
