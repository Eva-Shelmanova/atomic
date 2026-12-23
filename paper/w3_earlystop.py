#!/usr/bin/env python3
"""A38: rerun 3W ABS claim rows with early stopping off, plus leave-one-well-out.

Holdout parquet files are not read. Frozen atomic.make_model is not modified.
"""
from __future__ import annotations

import json
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import asset_inv as ai  # noqa: E402
import w3_claim as wc  # noqa: E402
import w3_exp as w3  # noqa: E402

OUT = ROOT / "paper/results/w3_earlystop"
SEED = 42


def make_hgb():
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.1, random_state=SEED, early_stopping=False
    )


def fit_predict(X_fit, y_fit, X_tune, y_tune, X_test, n_classes: int):
    mask = np.any(np.isfinite(X_fit), axis=0)
    clf = make_hgb()
    clf.fit(np.ascontiguousarray(X_fit[:, mask]), y_fit)
    def proba(W):
        raw = clf.predict_proba(np.ascontiguousarray(W[:, mask]))
        return w3.align_proba(raw, clf.classes_, n_classes)
    from atomic.diagnostics.generator import fit_temperature, softmax_temperature
    p_tune = proba(X_tune)
    p_test = proba(X_test)
    T = fit_temperature(p_tune, y_tune)
    return softmax_temperature(p_test, T), int(clf.n_iter_), bool(clf.do_early_stopping_)


def eval_fold(fit_r, tune_r, test_r, Xs, well_split: bool):
    mu, sd, keep = w3.fit_scaler_nan([Xs[r["rid"]] for r in fit_r])
    Xf, yf, _, _ = ai.w3_windows(fit_r, Xs, mu, sd, keep, False, False)
    Xt, yt, _, _ = ai.w3_windows(tune_r, Xs, mu, sd, keep, False, False)
    Xe, ye, rid_e, _ = ai.w3_windows(test_r, Xs, mu, sd, keep, False, False)
    well_of = {r["rid"]: r["well"] for r in test_r}
    if well_split:
        seen = sorted(set(yf.tolist()))
        if not seen:
            return None
        remap = {c: i for i, c in enumerate(seen)}
        tune_seen = np.isin(yt, seen)
        test_seen = np.isin(ye, seen)
        if not tune_seen.any() or not test_seen.any():
            return {
                "y": np.array([], np.int32), "pred": np.array([], np.int32),
                "well": np.array([], dtype=object), "rid": np.array([], np.int32),
                "n_dropped": int((~test_seen).sum()) if len(ye) else 0,
                "n_iter": None, "early": None,
            }
        yf_m = np.array([remap[c] for c in yf], np.int32)
        yt_m = np.array([remap[c] for c in yt[tune_seen]], np.int32)
        Xf_s, Xt_s, Xe_s = ai.col_standardize(Xf, Xt[tune_seen], Xe[test_seen])
        cp, n_iter, early = fit_predict(Xf_s, yf_m, Xt_s, yt_m, Xe_s, len(seen))
        inv = {i: c for c, i in remap.items()}
        pred = np.array([inv[int(p)] for p in cp.argmax(1)], np.int32)
        rid = rid_e[test_seen]
        return {
            "y": ye[test_seen], "pred": pred,
            "well": np.array([well_of[int(r)] for r in rid]),
            "rid": rid, "n_dropped": int((~test_seen).sum()),
            "n_iter": n_iter, "early": early,
        }
    Xf_s, Xt_s, Xe_s = ai.col_standardize(Xf, Xt, Xe)
    cp, n_iter, early = fit_predict(Xf_s, yf, Xt_s, yt, Xe_s, w3.K)
    return {
        "y": ye, "pred": cp.argmax(1).astype(np.int32),
        "well": np.array([well_of[int(r)] for r in rid_e]),
        "rid": rid_e, "n_dropped": 0, "n_iter": n_iter, "early": early,
    }


def pool(parts):
    y = np.concatenate([p["y"] for p in parts if len(p["y"])])
    pred = np.concatenate([p["pred"] for p in parts if len(p["y"])])
    well = np.concatenate([p["well"] for p in parts if len(p["y"])])
    rid = np.concatenate([p["rid"] for p in parts if len(p["y"])])
    out = wc.metrics(y, pred, well)
    out["n_dropped"] = int(sum(p["n_dropped"] for p in parts))
    out["n_iter"] = [p["n_iter"] for p in parts]
    out["early"] = [p["early"] for p in parts]
    return out, y, pred, well, rid


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te] = fi
    run_fold = np.array([r["fold"] for r in fault], np.int32)

    def run_split(fold_ids, well_split):
        parts = []
        for k in range(5):
            tune_f = (k + 1) % 5
            fit_r = [fault[i] for i in range(len(fault)) if fold_ids[i] not in (k, tune_f)]
            tune_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == tune_f]
            test_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == k]
            rec = eval_fold(fit_r, tune_r, test_r, Xs, well_split)
            parts.append(rec)
            acc = float((rec["pred"] == rec["y"]).mean()) if len(rec["y"]) else None
            print(f"{'well' if well_split else 'run'} fold {k}: acc {acc} n_iter {rec['n_iter']}", flush=True)
        return pool(parts)

    run_m, y_run, p_run, w_run, rid_run = run_split(run_fold, False)
    well_m, y_well, p_well, w_well, rid_well = run_split(well_fold, True)

    checks = json.loads((ROOT / "paper/results/w3_claim/checks.json").read_text())
    target = {int(r["rid"]) for r in checks["test_runs_without_same_well_fit"]}
    # same-run: well-split evaluated windows of those rids
    m = np.isin(rid_well, list(target))
    same = {
        "n_windows": int(m.sum()),
        "acc_window": float((p_well[m] == y_well[m]).mean()) if m.any() else None,
        "n_runs": int(len(set(rid_well[m].tolist()))) if m.any() else 0,
    }
    m_run = np.isin(rid_run, list(target))
    same["run_split_acc_on_target_runs"] = float((p_run[m_run] == y_run[m_run]).mean()) if m_run.any() else None

    # Leave-one-well-out
    well_names = sorted(set(wells.tolist()))
    lowo_parts = []
    for i, held in enumerate(well_names):
        tune_well = well_names[(i + 1) % len(well_names)]
        fit_r = [r for r in fault if r["well"] not in (held, tune_well)]
        tune_r = [r for r in fault if r["well"] == tune_well]
        test_r = [r for r in fault if r["well"] == held]
        rec = eval_fold(fit_r, tune_r, test_r, Xs, well_split=True)
        if rec is None:
            continue
        lowo_parts.append(rec)
        acc = float((rec["pred"] == rec["y"]).mean()) if len(rec["y"]) else None
        print(f"lowo {held}: acc {acc} n {len(rec['y'])} dropped {rec['n_dropped']}", flush=True)
    lowo_m, *_ = pool(lowo_parts)

    report = {
        "early_stopping": False,
        "run": run_m,
        "well": well_m,
        "same_run": same,
        "lowo": lowo_m,
        "recorded_a32_well_acc": 0.15186746591133654,
        "seconds": round(time.time() - t0),
    }
    path = OUT / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "run_acc": run_m["acc_window"],
        "well_acc": well_m["acc_window"],
        "well_macro": well_m["macro_recall"],
        "well_per_well": well_m["mean_per_well_acc"],
        "same_run_well_acc": same["acc_window"],
        "lowo_acc": lowo_m["acc_window"],
        "lowo_macro": lowo_m["macro_recall"],
        "lowo_per_well": lowo_m["mean_per_well_acc"],
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
