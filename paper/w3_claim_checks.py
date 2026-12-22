#!/usr/bin/env python3
"""A34 diagnostic checks for the provisional 3W claim.

Holdout parquet files are not read.
"""
from __future__ import annotations

import json
import pathlib
import sys
from collections import Counter, defaultdict

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import asset_inv as ai  # noqa: E402
import w3_claim as wc  # noqa: E402
import w3_exp as w3  # noqa: E402

OUT = ROOT / "paper/results/w3_claim"
SPLIT_PATH = ROOT / "paper/splits/w3_split.json"
A32 = OUT


def post_window_meta(run, X):
    T = len(X)
    if T < w3.WIN_LEN:
        return []
    onset = run["onset"]
    rows = []
    for s in range(0, T - w3.WIN_LEN + 1, w3.STRIDE):
        if (s + w3.WIN_LEN - 1) >= onset:
            rows.append(run)
    return rows


def rebuild_run_split_meta(fault, Xs):
    run_fold = np.array([r["fold"] for r in fault], np.int32)
    rows = []
    unseen = []
    fold_match = []
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault[i] for i in range(len(fault)) if run_fold[i] not in (k, tune_f)]
        test_r = [fault[i] for i in range(len(fault)) if run_fold[i] == k]
        fit_wells = {r["well"] for r in fit_r}
        fold_match.append({
            "fold": k,
            "n_fit": len(fit_r),
            "n_test": len(test_r),
            "n_test_no_same_well_fit": int(sum(r["well"] not in fit_wells for r in test_r)),
        })
        for r in test_r:
            no_fit = r["well"] not in fit_wells
            if no_fit:
                unseen.append({
                    "rid": r["rid"], "well": r["well"], "cls": r["cls"],
                    "fold": k, "file": r["file"], "n_windows": len(post_window_meta(r, Xs[r["rid"]])),
                })
            for _ in post_window_meta(r, Xs[r["rid"]]):
                rows.append({"rid": r["rid"], "well": r["well"], "cls": r["cls"], "fold": k, "no_same_well_fit": no_fit})
    return rows, unseen, fold_match


def per_class_recall(y, pred):
    out = {}
    for c in sorted(set(y.tolist())):
        m = y == c
        out[str(w3.TRAIN_CLASSES[int(c)])] = {
            "n_windows": int(m.sum()),
            "recall": float((pred[m] == c).mean()) if m.any() else None,
        }
    return out


def main() -> None:
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    split = json.loads(SPLIT_PATH.read_text())
    run_npz = dict(np.load(A32 / "run_abs.npz"))
    well_npz = dict(np.load(A32 / "well_abs.npz"))

    rows, unseen_runs, fold_match = rebuild_run_split_meta(fault, Xs)
    y_meta = np.array([w3.CLS_TO_IDX[r["cls"]] for r in rows], np.int32)
    well_meta = np.array([r["well"] for r in rows])
    order_ok = bool(np.array_equal(y_meta, run_npz["y"]) and np.array_equal(well_meta, run_npz["well"]))

    mask = np.array([r["no_same_well_fit"] for r in rows], bool)
    sensor_unseen = {
        "n_runs": len(unseen_runs),
        "n_wells": len({r["well"] for r in unseen_runs}),
        "n_windows": int(mask.sum()),
        "acc_window": float((run_npz["pred"][mask] == run_npz["y"][mask]).mean()) if mask.any() else None,
        "runs": unseen_runs,
    }
    sensor_seen = {
        "n_windows": int((~mask).sum()),
        "acc_window": float((run_npz["pred"][~mask] == run_npz["y"][~mask]).mean()) if (~mask).any() else None,
    }

    # Well-split class recalls and prediction mix.
    y_w, p_w, well_w = well_npz["y"], well_npz["pred"], well_npz["well"]
    class_wells = defaultdict(set)
    for yy, ww in zip(y_w, well_w):
        class_wells[int(yy)].add(str(ww))
    well_recall = per_class_recall(y_w, p_w)
    for c, rec in well_recall.items():
        rec["n_wells"] = len(class_wells[w3.CLS_TO_IDX[int(c)]])
    pred_share = {
        str(w3.TRAIN_CLASSES[int(c)]): float((p_w == c).mean())
        for c in sorted(set(np.concatenate([y_w, p_w]).tolist()))
    }
    true_share = {
        str(w3.TRAIN_CLASSES[int(c)]): float((y_w == c).mean())
        for c in sorted(set(y_w.tolist()))
    }

    # Top 5% confidence, pooled and per fold. Fold ids are not in the npz; rebuild well-split order.
    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te_i] = fi
    well_rows = []
    for k in range(5):
        test_r = [fault[i] for i in range(len(fault)) if well_fold[i] == k]
        # A32 drops unseen-class windows; rebuild all test windows then keep those present in npz order.
        for r in test_r:
            for _ in post_window_meta(r, Xs[r["rid"]]):
                well_rows.append({"well": r["well"], "cls": r["cls"], "fold": k})
    # The saved well npz omitted dropped unseen windows, so fold reconstruction must drop them too.
    # Recompute dropped mask from A32 logic.
    kept = []
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault[i] for i in range(len(fault)) if well_fold[i] not in (k, tune_f)]
        test_r = [fault[i] for i in range(len(fault)) if well_fold[i] == k]
        seen = {r["cls"] for r in fit_r}
        for r in test_r:
            if r["cls"] not in seen:
                continue
            for _ in post_window_meta(r, Xs[r["rid"]]):
                kept.append({"well": r["well"], "cls": r["cls"], "fold": k})
    well_order_ok = (
        len(kept) == len(y_w)
        and np.array_equal(np.array([w3.CLS_TO_IDX[r["cls"]] for r in kept]), y_w)
        and np.array_equal(np.array([r["well"] for r in kept]), well_w)
    )
    score = well_npz["score"]
    n_top = max(1, int(round(0.05 * len(score))))
    top_idx = np.argsort(-score)[:n_top]
    top_wells = sorted(set(well_w[top_idx].tolist()))
    pooled_top = {
        "n_windows": int(n_top),
        "n_wells": len(top_wells),
        "wells": top_wells,
        "risk": float((p_w[top_idx] != y_w[top_idx]).mean()),
        "acc": float((p_w[top_idx] == y_w[top_idx]).mean()),
    }
    fold_top = []
    if well_order_ok:
        folds = np.array([r["fold"] for r in kept], np.int32)
        for k in range(5):
            m = folds == k
            sc, yy, pp, ww = score[m], y_w[m], p_w[m], well_w[m]
            nt = max(1, int(round(0.05 * len(sc))))
            idx = np.argsort(-sc)[:nt]
            fold_top.append({
                "fold": k,
                "n_windows": int(nt),
                "n_wells": int(len(set(ww[idx].tolist()))),
                "risk": float((pp[idx] != yy[idx]).mean()),
                "acc": float((pp[idx] == yy[idx]).mean()),
            })

    # WELL-00014 timestamps from filenames.
    periods = defaultdict(list)
    for r in fault:
        if r["well"] != "WELL-00014":
            continue
        stamp = r["file"].split("_", 1)[1].replace(".parquet", "")
        periods[str(r["cls"])].append(stamp)
    well14 = {
        c: {"n": len(v), "min": min(v), "max": max(v), "stamps": sorted(v)}
        for c, v in sorted(periods.items())
    }

    # Holdout unseen-well classes from split metadata.
    holdout = []
    for key in ("holdout_fault", "holdout_ood", "holdout_normal"):
        holdout.extend(split[key])
    unseen_holdout = ["WELL-00008", "WELL-00009", "WELL-00025", "WELL-00028",
                      "WELL-00033", "WELL-00034", "WELL-00035", "WELL-00038"]
    holdout_cover = {}
    for w in unseen_holdout:
        files = [x for x in holdout if x["well"] == w]
        holdout_cover[w] = {
            "n_files": len(files),
            "classes": sorted({int(x["cls"]) for x in files}),
        }

    # Shuffle with macro / per-well. Same seed and protocol as A32.
    print("rerunning shuffle with macro and per-well metrics", flush=True)
    fault_runs = fault
    cls_by_well = defaultdict(set)
    for r in fault_runs:
        cls_by_well[r["well"]].add(r["cls"])
    single_wells = sorted(w for w, cs in cls_by_well.items() if len(cs) == 1)
    well_label = {w: next(iter(cls_by_well[w])) for w in single_wells}
    rng = np.random.default_rng(wc.SHUFFLE_SEED)
    run_fold = np.array([r["fold"] for r in fault_runs], np.int32)
    labels = [well_label[w] for w in single_wells]
    shuffle_rows = []
    for b in range(wc.N_SHUFFLE):
        shuffled = labels.copy()
        rng.shuffle(shuffled)
        mapping = dict(zip(single_wells, shuffled))
        fault_b = []
        for r in fault_runs:
            rr = dict(r)
            if r["well"] in mapping:
                rr["cls"] = mapping[r["well"]]
            fault_b.append(rr)
        ys, ps, ws = [], [], []
        for k in range(5):
            tune_f = (k + 1) % 5
            fit_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] not in (k, tune_f)]
            tune_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] == tune_f]
            test_r = [fault_b[i] for i in range(len(fault_b)) if run_fold[i] == k]
            rec = wc.fit_abs_fold(fit_r, tune_r, test_r, Xs, well_split=False)
            ys.append(rec["y"]); ps.append(rec["pred"]); ws.append(rec["well"])
        y = np.concatenate(ys); p = np.concatenate(ps); w = np.concatenate(ws)
        met = wc.metrics(y, p, w)
        shuffle_rows.append({
            "draw": b,
            "acc_window": met["acc_window"],
            "macro_recall": met["macro_recall"],
            "mean_per_well_acc": met["mean_per_well_acc"],
        })
        print(
            f"shuffle {b+1}/{wc.N_SHUFFLE}: acc {met['acc_window']:.3f} "
            f"macro {met['macro_recall']:.3f} per-well {met['mean_per_well_acc']:.3f}",
            flush=True,
        )

    report = {
        "run_split_order_matches_a32": order_ok,
        "well_split_order_matches_a32": well_order_ok,
        "run_fold_match": fold_match,
        "a30_run_fold_counts": [
            {"fold": 0, "n_fit_runs": 224, "n_test_runs": 80},
            {"fold": 1, "n_fit_runs": 229, "n_test_runs": 76},
            {"fold": 2, "n_fit_runs": 230, "n_test_runs": 75},
            {"fold": 3, "n_fit_runs": 231, "n_test_runs": 75},
            {"fold": 4, "n_fit_runs": 226, "n_test_runs": 74},
        ],
        "test_runs_without_same_well_fit": unseen_runs,
        "sensor_on_no_same_well_fit": sensor_unseen,
        "sensor_on_same_well_fit": sensor_seen,
        "well_split_per_class_recall": well_recall,
        "well_split_true_share": true_share,
        "well_split_pred_share": pred_share,
        "top5_pooled": pooled_top,
        "top5_per_fold": fold_top,
        "well14_periods": well14,
        "pipeline_diff_a20_vs_a26": {
            "a20_well_acc": 0.18190501284500363,
            "a26_well_acc": 0.15186746591133654,
            "same_eval_windows": 30362,
            "differences": [
                "A26/A32 standardise feature columns on the fitting windows; A20 feeds raw z_gen7_nan to HGB.",
                "A26/A32 remap well-split labels onto the classes present in the fitting wells; A20 does the same restriction.",
                "A20 uses HistGradientBoosting without the A26 column-standardisation wrapper.",
            ],
        },
        "holdout_unseen_well_classes": holdout_cover,
        "shuffle_null": shuffle_rows,
    }
    path = OUT / "checks.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "order_ok": order_ok and well_order_ok,
        "n_unseen_runs": sensor_unseen["n_runs"],
        "n_unseen_wells": sensor_unseen["n_wells"],
        "sensor_acc_unseen_runs": sensor_unseen["acc_window"],
        "sensor_acc_seen_runs": sensor_seen["acc_window"],
        "top5_wells": pooled_top["n_wells"],
        "top5_risk": pooled_top["risk"],
        "class4_recall": well_recall.get("4", {}).get("recall"),
        "pred_share_class4": pred_share.get("4"),
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
