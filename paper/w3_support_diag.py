#!/usr/bin/env python3
"""A30 diagnostic: 3W class/well support and no-sensor well-majority predictors.

No sensor classifier is fitted. Holdout parquet files are not read.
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
import w3_exp as w3  # noqa: E402

OUT = ROOT / "paper/results/w3_support"
SPLIT_PATH = ROOT / "paper/splits/w3_split.json"


def post_windows(run: dict, X: np.ndarray) -> int:
    T = len(X)
    if T < w3.WIN_LEN:
        return 0
    onset = run["onset"]
    return sum(1 for s in range(0, T - w3.WIN_LEN + 1, w3.STRIDE) if (s + w3.WIN_LEN - 1) >= onset)


def majority_label(labels: list[int]) -> int | None:
    if not labels:
        return None
    return Counter(labels).most_common(1)[0][0]


def summarize_preds(y: np.ndarray, pred: np.ndarray, wells: np.ndarray, classes: np.ndarray) -> dict:
    acc = float((pred == y).mean()) if len(y) else 0.0
    recalls = []
    for c in sorted(set(y.tolist())):
        m = y == c
        recalls.append(float((pred[m] == c).mean()) if m.any() else 0.0)
    per_well = []
    for w in sorted(set(wells.tolist())):
        m = wells == w
        per_well.append(float((pred[m] == y[m]).mean()) if m.any() else 0.0)
    return {
        "n_windows": int(len(y)),
        "acc_window": acc,
        "macro_recall": float(np.mean(recalls)) if recalls else 0.0,
        "mean_per_well_acc": float(np.mean(per_well)) if per_well else 0.0,
        "n_wells": int(len(per_well)),
        "n_classes": int(len(set(classes.tolist()))) if len(classes) else 0,
    }


def main() -> None:
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    split = json.loads(SPLIT_PATH.read_text())

    wells_by_cls = defaultdict(set)
    cls_by_well = defaultdict(set)
    runs_by_well = Counter()
    for r in fault:
        wells_by_cls[r["cls"]].add(r["well"])
        cls_by_well[r["well"]].add(r["cls"])
        runs_by_well[r["well"]] += 1
    multi = sorted(w for w, cs in cls_by_well.items() if len(cs) > 1)

    nwin = {r["rid"]: post_windows(r, Xs[r["rid"]]) for r in fault}

    # Well split, matching A20/A26.
    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te_i] = fi

    well_rows = []
    support_counts = Counter()
    support_correct_majority = Counter()
    support_n = Counter()
    y_well, pred_well, well_ids, cls_ids = [], [], [], []
    dropped_unseen = 0
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault[i] for i in range(len(fault)) if well_fold[i] not in (k, tune_f)]
        test_r = [fault[i] for i in range(len(fault)) if well_fold[i] == k]
        fit_wells_by_cls = defaultdict(set)
        fit_labels = []
        for r in fit_r:
            fit_wells_by_cls[r["cls"]].add(r["well"])
            fit_labels.append(w3.CLS_TO_IDX[r["cls"]])
        global_maj = majority_label(fit_labels)
        fold_support = {str(c): len(fit_wells_by_cls[c]) for c in w3.TRAIN_CLASSES}
        well_rows.append({
            "fold": k,
            "n_fit_wells": len({r["well"] for r in fit_r}),
            "n_test_wells": len({r["well"] for r in test_r}),
            "fit_wells_per_class": fold_support,
            "fit_majority_class": int(w3.TRAIN_CLASSES[global_maj]) if global_maj is not None else None,
        })
        for r in test_r:
            nw = nwin[r["rid"]]
            support = len(fit_wells_by_cls[r["cls"]])
            y = w3.CLS_TO_IDX[r["cls"]]
            if support == 0:
                dropped_unseen += nw
                support_counts["0"] += nw
                continue
            pred = global_maj
            for _ in range(nw):
                y_well.append(y)
                pred_well.append(pred)
                well_ids.append(r["well"])
                cls_ids.append(r["cls"])
                key = "1" if support == 1 else ">=2"
                support_counts[key] += 1
                support_n[key] += 1
                support_correct_majority[key] += int(pred == y)

    y_well = np.array(y_well, np.int32)
    pred_well = np.array(pred_well, np.int32)
    well_ids = np.array(well_ids)
    cls_ids = np.array(cls_ids)

    # Run split: no-sensor well-majority from fitting runs of the same well.
    run_fold = np.array([r["fold"] for r in fault], np.int32)
    y_run, pred_run, pred_gmaj, run_wells, run_cls = [], [], [], [], []
    run_fold_rows = []
    missing_well_train = 0
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault[i] for i in range(len(fault)) if run_fold[i] not in (k, tune_f)]
        test_r = [fault[i] for i in range(len(fault)) if run_fold[i] == k]
        fit_labels = [w3.CLS_TO_IDX[r["cls"]] for r in fit_r]
        global_maj = majority_label(fit_labels)
        well_train_cls = defaultdict(list)
        for r in fit_r:
            well_train_cls[r["well"]].append(w3.CLS_TO_IDX[r["cls"]])
        run_fold_rows.append({
            "fold": k,
            "fit_majority_class": int(w3.TRAIN_CLASSES[global_maj]),
            "n_fit_runs": len(fit_r),
            "n_test_runs": len(test_r),
        })
        for r in test_r:
            nw = nwin[r["rid"]]
            y = w3.CLS_TO_IDX[r["cls"]]
            maj = majority_label(well_train_cls[r["well"]])
            if maj is None:
                missing_well_train += 1
                maj = global_maj
            for _ in range(nw):
                y_run.append(y)
                pred_run.append(maj)
                pred_gmaj.append(global_maj)
                run_wells.append(r["well"])
                run_cls.append(r["cls"])

    y_run = np.array(y_run, np.int32)
    pred_run = np.array(pred_run, np.int32)
    pred_gmaj = np.array(pred_gmaj, np.int32)
    run_wells = np.array(run_wells)
    run_cls = np.array(run_cls)

    # Holdout well metadata only.
    def well_of(path: str) -> str:
        name = pathlib.Path(path).name
        return name.split("_")[0]

    dev_wells = {r["well"] for r in fault}
    holdout_paths = [x["path"] for key in ("holdout_fault", "holdout_ood", "holdout_normal") for x in split[key]]
    holdout_wells = sorted({well_of(p) for p in holdout_paths})
    unseen_holdout_wells = sorted(set(holdout_wells) - dev_wells)

    # H6 feature recheck: imputed missing channel -> constant window -> std=slope=0.
    sample = next(r for r in fault if nwin[r["rid"]] > 0)
    import asset_inv as ai  # noqa: E402
    mu, sd, keep = w3.fit_scaler_nan([Xs[r["rid"]] for r in fault[:40]])
    Xz = ai.impute_scaled(w3.scale_run(Xs[sample["rid"]], mu, sd, keep))
    # Force one kept channel to the imputed constant and confirm shape stats vanish.
    Xz_force = Xz.copy()
    Xz_force[:, 0] = 0.0
    W = Xz_force[sample["onset"] : sample["onset"] + w3.WIN_LEN]
    feat = w3.z_gen7_nan(W)
    C = Xz.shape[1]
    h6 = {
        "forced_constant_channel_std": float(feat[1 * C + 0]),
        "forced_constant_channel_slope": float(feat[5 * C + 0]),
        "forced_constant_channel_diff_std": float(feat[6 * C + 0]),
        "shape_features_zero": bool(
            abs(feat[1 * C + 0]) < 1e-12 and abs(feat[5 * C + 0]) < 1e-12 and abs(feat[6 * C + 0]) < 1e-12
        ),
    }

    report = {
        "n_fault_runs": len(fault),
        "n_dev_wells": len(cls_by_well),
        "wells_per_class": {str(c): sorted(wells_by_cls[c]) for c in w3.TRAIN_CLASSES},
        "n_wells_per_class": {str(c): len(wells_by_cls[c]) for c in w3.TRAIN_CLASSES},
        "classes_per_well": {w: sorted(cls_by_well[w]) for w in sorted(cls_by_well)},
        "multi_class_wells": multi,
        "n_single_class_wells": int(sum(1 for cs in cls_by_well.values() if len(cs) == 1)),
        "well_split_folds": well_rows,
        "well_split_support_window_counts": dict(support_counts),
        "well_split_unseen_windows_dropped": int(dropped_unseen),
        "well_split_eval_windows": int(len(y_well)),
        "well_split_no_sensor_global_majority": summarize_preds(y_well, pred_well, well_ids, cls_ids),
        "well_split_support_majority_acc": {
            k: float(support_correct_majority[k] / support_n[k]) if support_n[k] else None
            for k in ("1", ">=2")
        },
        "run_split_folds": run_fold_rows,
        "run_split_test_runs_without_same_well_fit": int(missing_well_train),
        "run_split_no_sensor_well_majority": summarize_preds(y_run, pred_run, run_wells, run_cls),
        "run_split_no_sensor_global_majority": summarize_preds(y_run, pred_gmaj, run_wells, run_cls),
        "a20_well_acc": 0.18190501284500363,
        "a26_well_acc": 0.15186746591133654,
        "a26_run_acc": 0.964549578742709,
        "holdout_files": len(holdout_paths),
        "holdout_wells": holdout_wells,
        "holdout_wells_outside_dev": unseen_holdout_wells,
        "h6_feature_recheck": h6,
    }

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "report.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "n_wells_per_class": report["n_wells_per_class"],
        "multi_class_wells": multi,
        "well_support_counts": report["well_split_support_window_counts"],
        "well_eval_windows": report["well_split_eval_windows"],
        "well_no_sensor_majority_acc": report["well_split_no_sensor_global_majority"]["acc_window"],
        "run_no_sensor_well_majority_acc": report["run_split_no_sensor_well_majority"]["acc_window"],
        "run_no_sensor_global_majority_acc": report["run_split_no_sensor_global_majority"]["acc_window"],
        "holdout_wells_outside_dev": unseen_holdout_wells,
        "h6_shape_zero": h6["shape_features_zero"],
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
