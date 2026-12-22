#!/usr/bin/env python3
"""Window-referenced features against asset-confounded diagnosis (PROTOCOL Addendum A26).

    .venv/bin/python -I paper/asset_inv.py w3|nppad|tep|all

Holdout runs are never read. ABS is the current absolute-level window representation.
WINREF subtracts each window's own channel mean after fitting-run scaling.
SHAPE keeps only level-invariant window statistics.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
import tep_exp  # noqa: E402
import w3_exp as w3  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

OUT = ROOT / "paper/results/asset_inv"
SEED = 42
ARMS = ("ABS", "WINREF", "SHAPE")


def col_standardize(fit: np.ndarray, *parts: np.ndarray) -> tuple[np.ndarray, ...]:
    mu = np.nanmean(fit, axis=0)
    sd = np.nanstd(fit, axis=0)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    sd = np.where(np.isfinite(sd) & (sd > 1e-8), sd, 1.0)
    out = []
    for P in (fit, *parts):
        Z = (P - mu) / sd
        out.append(np.nan_to_num(Z, nan=0.0).astype(np.float32))
    return tuple(out)


def demean_window(W: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        mu = np.nanmean(W, axis=0, keepdims=True)
    mu = np.where(np.isfinite(mu), mu, 0.0)
    return W - mu


def impute_scaled(Xz: np.ndarray) -> np.ndarray:
    """A28: replace NaNs with the fitting-run scaled median, which is 0 after scaling."""
    return np.where(np.isfinite(Xz), Xz, 0.0).astype(np.float32)


def gen7_nppad_like(W: np.ndarray) -> np.ndarray:
    """W: (L, C) -> (C, 7) with order first, last, mean, std, min, max, slope."""
    L, C = W.shape
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    denom = float((tc ** 2).sum())
    out = np.empty((C, 7), np.float64)
    for j in range(C):
        v = W[:, j].astype(np.float64)
        out[j, 0] = v[0]
        out[j, 1] = v[-1]
        out[j, 2] = v.mean()
        out[j, 3] = v.std()
        out[j, 4] = v.min()
        out[j, 5] = v.max()
        out[j, 6] = float(np.dot(tc, v - v.mean()) / denom) if denom > 0 else 0.0
    return out


def shape_from_gen7(G: np.ndarray, dataset: str) -> np.ndarray:
    # G is (N, C, 7)
    if dataset == "w3":
        # 3W order: mean, std, min, max, last, slope, diff_std
        keep = G[:, :, [1, 5, 6]]
    else:
        # NPPAD/TEP order: first, last, mean, std, min, max, slope
        keep = G[:, :, [3, 6]]
    return keep.reshape(len(G), -1)


def fit_predict(X_fit, y_fit, X_tune, y_tune, X_test, n_classes: int, nan_safe: bool):
    if nan_safe:
        clf, mask, n_classes = w3.fit_hgb_finite(X_fit, y_fit, n_classes)
        p_tune = w3.predict_hgb_finite(clf, mask, n_classes, X_tune)
        p_test = w3.predict_hgb_finite(clf, mask, n_classes, X_test)
    else:
        clf = make_model("hgb", SEED)
        clf.fit(X_fit, y_fit)
        p_tune = w3.align_proba(clf.predict_proba(X_tune), clf.classes_, n_classes)
        p_test = w3.align_proba(clf.predict_proba(X_test), clf.classes_, n_classes)
    T = fit_temperature(p_tune, y_tune)
    cp_tune = softmax_temperature(p_tune, T)
    cp_test = softmax_temperature(p_test, T)
    return cp_tune, cp_test


def selective_metrics(cp_tune, y_tune, cp_test, y_test, target: float) -> dict:
    thr, _, _, _ = w3.tune_msp_threshold(cp_tune, y_tune, np.ones(len(y_tune), bool), target)
    pred = cp_test.argmax(1)
    diag = cp_test.max(1) >= thr
    n_diag = int(diag.sum())
    return {
        "acc": float((pred == y_test).mean()) if len(y_test) else 0.0,
        "coverage": float(diag.mean()) if len(y_test) else 0.0,
        "risk": float((pred[diag] != y_test[diag]).mean()) if n_diag else 0.0,
        "n": int(len(y_test)),
        "n_diag": n_diag,
        "threshold": float(thr),
    }


def majority_acc(y: np.ndarray) -> float:
    if len(y) == 0:
        return 0.0
    vals, cnt = np.unique(y, return_counts=True)
    return float(cnt.max() / cnt.sum())


def summarize_folds(rows: list[dict], y_all: np.ndarray) -> dict:
    acc = float(np.mean([r["acc"] for r in rows]))  # overwritten below with pooled
    # pooled from stored preds if present
    return {
        "folds": rows,
        "acc_macro_fold": acc,
        "majority_acc": majority_acc(y_all),
    }


# ---------------------------------------------------------------- 3W
def w3_windows(runs, Xs, mu, sd, keep, ref: bool, impute: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats, ys, rids, wells = [], [], [], []
    well_ids = {w: i for i, w in enumerate(sorted({r["well"] for r in runs}))}
    for r in runs:
        Xz = w3.scale_run(Xs[r["rid"]], mu, sd, keep)
        if impute:
            Xz = impute_scaled(Xz)
        T = len(Xz)
        if T < w3.WIN_LEN:
            continue
        onset = r["onset"]
        for s in range(0, T - w3.WIN_LEN + 1, w3.STRIDE):
            e = s + w3.WIN_LEN - 1
            if e < onset:
                continue
            W = Xz[s : e + 1]
            if ref:
                W = demean_window(W)
            feats.append(w3.z_gen7_nan(W))
            ys.append(w3.CLS_TO_IDX[r["cls"]])
            rids.append(r["rid"])
            wells.append(well_ids[r["well"]])
    if not feats:
        C = int(keep.sum())
        return (np.empty((0, 7 * C), np.float32), np.empty(0, np.int32),
                np.empty(0, np.int32), np.empty(0, np.int32))
    G = np.stack(feats, 0)
    return G, np.array(ys, np.int32), np.array(rids, np.int32), np.array(wells, np.int32)


def run_w3(impute: bool = False) -> dict:
    t0 = time.time()
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te_i] = fi

    arms = ("ABS_IMP", "WINREF_IMP", "SHAPE_IMP") if impute else ARMS
    abs_name, ref_name, shape_name = arms
    out = {"well": {a: [] for a in arms}, "run": {a: [] for a in arms}, "well_probe": []}
    pooled = {split: {a: {"y": [], "pred": []} for a in arms} for split in ("well", "run")}

    def eval_split(split: str, fold_ids: np.ndarray):
        for k in range(5):
            tune_f = (k + 1) % 5
            fit_r = [fault[i] for i in range(len(fault)) if fold_ids[i] not in (k, tune_f)]
            tune_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == tune_f]
            test_r = [fault[i] for i in range(len(fault)) if fold_ids[i] == k]
            if split == "well":
                assert not ({r["well"] for r in fit_r} & {r["well"] for r in test_r})
            mu, sd, keep = w3.fit_scaler_nan([Xs[r["rid"]] for r in fit_r])
            packs = {}
            for arm, ref in ((abs_name, False), (ref_name, True), (shape_name, False)):
                packs[arm] = {
                    "fit": w3_windows(fit_r, Xs, mu, sd, keep, ref, impute),
                    "tune": w3_windows(tune_r, Xs, mu, sd, keep, ref, impute),
                    "test": w3_windows(test_r, Xs, mu, sd, keep, ref, impute),
                }
            # SHAPE uses ABS windows, then drops level stats
            for part in ("fit", "tune", "test"):
                G, y, rid, well = packs[abs_name][part]
                C = G.shape[1] // 7
                packs[shape_name][part] = (shape_from_gen7(G.reshape(len(G), C, 7), "w3"), y, rid, well)

            seen = sorted(set(packs[abs_name]["fit"][1].tolist()))
            remap = {c: i for i, c in enumerate(seen)}
            for arm in arms:
                Xf, yf, _, wf = packs[arm]["fit"]
                Xt, yt, _, _ = packs[arm]["tune"]
                Xe, ye, _, we = packs[arm]["test"]
                tune_seen = np.isin(yt, seen)
                test_seen = np.isin(ye, seen)
                if split == "well" and (not test_seen.any() or not tune_seen.any()):
                    continue
                if split == "run":
                    tune_seen = np.ones(len(yt), bool)
                    test_seen = np.ones(len(ye), bool)
                    seen = list(range(w3.K))
                    remap = {c: c for c in seen}
                yf_m = np.array([remap[c] for c in yf], np.int32)
                yt_m = np.array([remap[c] for c in yt[tune_seen]], np.int32)
                ye_m = np.array([remap[c] for c in ye[test_seen]], np.int32)
                Xf_s, Xt_s, Xe_s = col_standardize(Xf, Xt[tune_seen], Xe[test_seen])
                cp_tune, cp_test = fit_predict(Xf_s, yf_m, Xt_s, yt_m, Xe_s, len(seen), True)
                met = selective_metrics(cp_tune, yt_m, cp_test, ye_m, 0.01)
                met["fold"] = k
                met["n_unseen_dropped"] = int((~test_seen).sum())
                out[split][arm].append(met)
                pooled[split][arm]["y"].append(ye_m)
                pooled[split][arm]["pred"].append(cp_test.argmax(1))
                print(f"w3 {split} fold {k} {arm}: acc {met['acc']:.3f} cov {met['coverage']:.3f} risk {met['risk']:.3f}",
                      flush=True)

            if split == "run":
                # Descriptive well-identity probe on the same run split.
                for arm, ref in ((abs_name, False), (ref_name, True)):
                    Xf, _, _, wf = packs[arm]["fit"]
                    Xe, _, _, we = packs[arm]["test"]
                    # remap well ids present in fit
                    well_seen = sorted(set(wf.tolist()))
                    wmap = {c: i for i, c in enumerate(well_seen)}
                    te_ok = np.isin(we, well_seen)
                    if not te_ok.any():
                        continue
                    Xf_s, Xe_s = col_standardize(Xf, Xe[te_ok])
                    clf = make_model("hgb", SEED)
                    clf.fit(Xf_s, np.array([wmap[c] for c in wf], np.int32))
                    pred = clf.predict(Xe_s)
                    acc = float((pred == np.array([wmap[c] for c in we[te_ok]], np.int32)).mean())
                    out["well_probe"].append({"fold": k, "arm": arm, "acc": acc, "n": int(te_ok.sum())})
                    print(f"w3 run fold {k} well-probe {arm}: acc {acc:.3f}", flush=True)

    run_fold = np.array([r["fold"] for r in fault], np.int32)
    eval_split("run", run_fold)
    eval_split("well", well_fold)

    summary = {"seconds": round(time.time() - t0), "well_probe": out["well_probe"]}
    for split in ("well", "run"):
        summary[split] = {}
        for arm in arms:
            y = np.concatenate(pooled[split][arm]["y"]) if pooled[split][arm]["y"] else np.array([], np.int32)
            p = np.concatenate(pooled[split][arm]["pred"]) if pooled[split][arm]["pred"] else np.array([], np.int32)
            summary[split][arm] = {
                "acc": float((p == y).mean()) if len(y) else 0.0,
                "majority_acc": majority_acc(y),
                "n": int(len(y)),
                "folds": out[split][arm],
            }
    print(
        f"[w3] well {abs_name} {summary['well'][abs_name]['acc']:.3f} {ref_name} {summary['well'][ref_name]['acc']:.3f} "
        f"{shape_name} {summary['well'][shape_name]['acc']:.3f} majority {summary['well'][abs_name]['majority_acc']:.3f}",
        flush=True,
    )
    if impute:
        probe = [r["acc"] for r in out["well_probe"] if r["arm"] == ref_name]
        summary["h6"] = {
            "winref_imp_well_acc": summary["well"][ref_name]["acc"],
            "majority_acc": summary["well"][ref_name]["majority_acc"],
            "probe_mean": float(np.mean(probe)) if probe else None,
        }
    return summary


# ---------------------------------------------------------------- NPPAD / TEP helpers
def nppad_raw_windows(d: exp0.Data, runs, idx, m, s, ref: bool):
    feats, ys, rids = [], [], []
    cls_i = {c: i for i, c in enumerate(d.classes)}
    for r in runs:
        _, raw = d.raw(r)
        raw = raw.astype(np.float64)
        T = len(raw)
        if T < exp0.L:
            continue
        Z = (raw[:, idx] - m[idx]) / s[idx]
        for start in range(0, T - exp0.L + 1, exp0.STRIDE):
            W = Z[start : start + exp0.L]
            if ref:
                W = demean_window(W)
            feats.append(gen7_nppad_like(W).reshape(-1))
            ys.append(cls_i[d.scenario[r]])
            rids.append(d.run_index[r])
    return np.stack(feats, 0).astype(np.float32), np.array(ys, np.int32), np.array(rids, np.int32)


def run_nppad() -> dict:
    t0 = time.time()
    d = exp0.Data(exp0.exclude_a5())
    pooled = {a: {"y": [], "pred": []} for a in ARMS}
    folds = {a: [] for a in ARMS}
    for k in range(5):
        fit_runs = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
        tune_runs = d.folds[(k + 1) % 5]
        test_runs = d.folds[k]
        m, s, constant = d.normalisation(fit_runs)
        observable = set(d.reg.observable())
        V = [c for i, c in enumerate(d.channels) if c in observable and not constant[i]]
        idx = np.array([d.channels.index(c) for c in V])

        def abs_xy(runs):
            mask = d.win_mask(runs)
            X = exp0.z_gen7(d, m, s, idx, mask)
            y = np.array([d.classes.index(sc) for sc in d.wsc[mask]], np.int32)
            return X, y

        Xf_abs, yf = abs_xy(fit_runs)
        Xt_abs, yt = abs_xy(tune_runs)
        Xe_abs, ye = abs_xy(test_runs)
        Xf_ref, yf2, _ = nppad_raw_windows(d, fit_runs, idx, m, s, True)
        Xt_ref, yt2, _ = nppad_raw_windows(d, tune_runs, idx, m, s, True)
        Xe_ref, ye2, _ = nppad_raw_windows(d, test_runs, idx, m, s, True)
        assert np.array_equal(yf, yf2) and np.array_equal(yt, yt2) and np.array_equal(ye, ye2)

        # SHAPE from ABS gen7 (N, C, 7)
        def abs_gen7(runs):
            mask = d.win_mask(runs)
            g = d.gen7[mask][:, idx]
            g = np.where(exp0.LEVEL_LIKE, (g - m[idx][:, None]) / s[idx][:, None], g / s[idx][:, None])
            return shape_from_gen7(g, "nppad")

        packs = {
            "ABS": (Xf_abs, Xt_abs, Xe_abs),
            "WINREF": col_standardize(Xf_ref, Xt_ref, Xe_ref),
            "SHAPE": (abs_gen7(fit_runs), abs_gen7(tune_runs), abs_gen7(test_runs)),
        }
        for arm in ARMS:
            Xf, Xt, Xe = packs[arm]
            cp_tune, cp_test = fit_predict(Xf, yf, Xt, yt, Xe, len(d.classes), False)
            met = selective_metrics(cp_tune, yt, cp_test, ye, 0.01)
            met["fold"] = k
            folds[arm].append(met)
            pooled[arm]["y"].append(ye)
            pooled[arm]["pred"].append(cp_test.argmax(1))
            print(f"nppad fold {k} {arm}: acc {met['acc']:.3f} cov {met['coverage']:.3f} risk {met['risk']:.3f}",
                  flush=True)

    summary = {"seconds": round(time.time() - t0)}
    for arm in ARMS:
        y = np.concatenate(pooled[arm]["y"])
        p = np.concatenate(pooled[arm]["pred"])
        summary[arm] = {"acc": float((p == y).mean()), "n": int(len(y)), "folds": folds[arm]}
    print(f"[nppad] ABS {summary['ABS']['acc']:.3f} WINREF {summary['WINREF']['acc']:.3f} SHAPE {summary['SHAPE']['acc']:.3f}",
          flush=True)
    return summary


def tep_raw_windows(d: tep_exp.TEPData, runs, idx, m, s, ref: bool):
    feats, ys = [], []
    cls_i = {c: i for i, c in enumerate(d.classes)}
    for r in runs:
        time_, raw = d.raw(r)
        Z = (raw[:, idx] - m[idx]) / s[idx]
        T = len(Z)
        for start in range(0, T - tep_exp.L + 1, tep_exp.STRIDE):
            end = start + tep_exp.L - 1
            if not (time_[end] > 30.0):
                continue
            W = Z[start : start + tep_exp.L]
            if ref:
                W = demean_window(W)
            feats.append(gen7_nppad_like(W).reshape(-1))
            ys.append(cls_i[d.cls[r]])
    return np.stack(feats, 0).astype(np.float32), np.array(ys, np.int32)


def run_tep() -> dict:
    t0 = time.time()
    d = tep_exp.TEPData()
    pooled = {a: {"y": [], "pred": []} for a in ARMS}
    folds = {a: [] for a in ARMS}
    for k in range(5):
        fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "indist", k)
        test_runs = evals["test"]
        m, s, constant = d.normalisation(fit_runs)
        idx = np.flatnonzero(~constant)

        def abs_xy(runs, fit_subsample=False):
            mask = d.win_mask(runs) & d.post
            if fit_subsample:
                mask = mask & d.wfit
            X = exp0.z_gen7(d, m, s, idx, mask)
            y = np.array([d.classes.index(d.cls[d.runs[i]]) for i in d.wrun[mask]], np.int32)
            return X, y

        # Fitting uses every 4th window, matching A14; tune/test use all post windows.
        Xf_abs, yf = abs_xy(fit_runs, True)
        Xt_abs, yt = abs_xy(tune_runs, False)
        Xe_abs, ye = abs_xy(test_runs, False)

        def ref_xy(runs, fit_subsample=False):
            X, y = tep_raw_windows(d, runs, idx, m, s, True)
            if fit_subsample:
                # rebuild with FIT_EVERY
                feats, ys = [], []
                cls_i = {c: i for i, c in enumerate(d.classes)}
                for r in runs:
                    time_, raw = d.raw(r)
                    Z = (raw[:, idx] - m[idx]) / s[idx]
                    starts = np.arange(0, len(Z) - tep_exp.L + 1, tep_exp.STRIDE)
                    for wi, start in enumerate(starts):
                        end = start + tep_exp.L - 1
                        if not (time_[end] > 30.0):
                            continue
                        if (start // tep_exp.STRIDE) % tep_exp.FIT_EVERY != 0:
                            continue
                        W = demean_window(Z[start : start + tep_exp.L])
                        feats.append(gen7_nppad_like(W).reshape(-1))
                        ys.append(cls_i[d.cls[r]])
                return np.stack(feats, 0).astype(np.float32), np.array(ys, np.int32)
            return X, y

        Xf_ref, yf2 = ref_xy(fit_runs, True)
        Xt_ref, yt2 = ref_xy(tune_runs, False)
        Xe_ref, ye2 = ref_xy(test_runs, False)
        assert len(yf) == len(yf2) and len(yt) == len(yt2) and len(ye) == len(ye2)

        def shape_xy(runs, fit_subsample=False):
            mask = d.win_mask(runs) & d.post
            if fit_subsample:
                mask = mask & d.wfit
            g = d.gen7[mask][:, idx]
            g = np.where(exp0.LEVEL_LIKE, (g - m[idx][:, None]) / s[idx][:, None], g / s[idx][:, None])
            return shape_from_gen7(g, "tep")

        packs = {
            "ABS": (Xf_abs, Xt_abs, Xe_abs),
            "WINREF": col_standardize(Xf_ref, Xt_ref, Xe_ref),
            "SHAPE": (shape_xy(fit_runs, True), shape_xy(tune_runs), shape_xy(test_runs)),
        }
        for arm in ARMS:
            Xf, Xt, Xe = packs[arm]
            cp_tune, cp_test = fit_predict(Xf, yf, Xt, yt, Xe, len(classes), False)
            met = selective_metrics(cp_tune, yt, cp_test, ye, 0.01)
            met["fold"] = k
            folds[arm].append(met)
            pooled[arm]["y"].append(ye)
            pooled[arm]["pred"].append(cp_test.argmax(1))
            print(f"tep fold {k} {arm}: acc {met['acc']:.3f} cov {met['coverage']:.3f} risk {met['risk']:.3f}",
                  flush=True)

    summary = {"seconds": round(time.time() - t0)}
    for arm in ARMS:
        y = np.concatenate(pooled[arm]["y"])
        p = np.concatenate(pooled[arm]["pred"])
        summary[arm] = {"acc": float((p == y).mean()), "n": int(len(y)), "folds": folds[arm]}
    print(f"[tep] ABS {summary['ABS']['acc']:.3f} WINREF {summary['WINREF']['acc']:.3f} SHAPE {summary['SHAPE']['acc']:.3f}",
          flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["all", "w3", "nppad", "tep", "mask"])
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT / "report.json"
    rep = json.loads(report_path.read_text()) if report_path.exists() else {}
    if args.part in ("all", "w3"):
        rep["w3"] = run_w3()
        (OUT / "w3.json").write_text(json.dumps(rep["w3"], indent=2) + "\n")
    if args.part in ("all", "nppad"):
        rep["nppad"] = run_nppad()
        (OUT / "nppad.json").write_text(json.dumps(rep["nppad"], indent=2) + "\n")
    if args.part in ("all", "tep"):
        rep["tep"] = run_tep()
        (OUT / "tep.json").write_text(json.dumps(rep["tep"], indent=2) + "\n")
    if args.part == "mask":
        mask = run_w3(impute=True)
        (OUT / "mask.json").write_text(json.dumps(mask, indent=2) + "\n")
        a26 = json.loads((OUT / "w3.json").read_text())
        h6 = {
            "a_gain_ge_20pp": (mask["well"]["WINREF_IMP"]["acc"] - a26["well"]["ABS"]["acc"]) >= 0.20,
            "gain_vs_a26_abs": mask["well"]["WINREF_IMP"]["acc"] - a26["well"]["ABS"]["acc"],
            "b_beats_majority": mask["well"]["WINREF_IMP"]["acc"] > mask["well"]["WINREF_IMP"]["majority_acc"],
            "c_probe_drop_ge_20pp": (0.510 - mask["h6"]["probe_mean"]) >= 0.20,
            "probe_mean": mask["h6"]["probe_mean"],
        }
        h6["supported"] = bool(h6["a_gain_ge_20pp"] and h6["b_beats_majority"] and h6["c_probe_drop_ge_20pp"])
        mask["h6_criteria"] = h6
        (OUT / "mask.json").write_text(json.dumps(mask, indent=2) + "\n")
        print(f"[H6] {h6}", flush=True)
        print(f"Saved {OUT / 'mask.json'}", flush=True)
        return

    for part in ("w3", "nppad", "tep"):
        part_path = OUT / f"{part}.json"
        if part not in rep and part_path.exists():
            rep[part] = json.loads(part_path.read_text())

    if all(k in rep for k in ("w3", "nppad", "tep")):
        w3s, npd, tep = rep["w3"], rep["nppad"], rep["tep"]
        h5 = {
            "a_well_gain_ge_20pp": (w3s["well"]["WINREF"]["acc"] - w3s["well"]["ABS"]["acc"]) >= 0.20,
            "well_gain": w3s["well"]["WINREF"]["acc"] - w3s["well"]["ABS"]["acc"],
            "b_well_beats_majority": w3s["well"]["WINREF"]["acc"] > w3s["well"]["WINREF"]["majority_acc"],
            "c_nppad_drop_le_10pp": npd["WINREF"]["acc"] >= npd["ABS"]["acc"] - 0.10,
            "nppad_drop": npd["ABS"]["acc"] - npd["WINREF"]["acc"],
            "d_tep_drop_le_10pp": tep["WINREF"]["acc"] >= tep["ABS"]["acc"] - 0.10,
            "tep_drop": tep["ABS"]["acc"] - tep["WINREF"]["acc"],
        }
        h5["supported"] = bool(h5["a_well_gain_ge_20pp"] and h5["b_well_beats_majority"]
                               and h5["c_nppad_drop_le_10pp"] and h5["d_tep_drop_le_10pp"])
        rep["h5"] = h5
        report_path.write_text(json.dumps(rep, indent=2) + "\n")
        print(f"[H5] {h5}", flush=True)
        print(f"Saved {report_path}", flush=True)
    else:
        print(f"Saved partial results under {OUT}", flush=True)


if __name__ == "__main__":
    main()
