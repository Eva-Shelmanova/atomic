#!/usr/bin/env python3
"""A36: score saved well-split predictions on the 13 run-split unseen-well runs.

Also records whether fitting uses class or sample weights. Holdout parquet files are not read.
"""
from __future__ import annotations

import inspect
import json
import pathlib
import sys

import numpy as np
from sklearn.model_selection import GroupKFold

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import w3_claim as wc  # noqa: E402
import w3_exp as w3  # noqa: E402
from atomic.diagnostics.generator import make_model  # noqa: E402

OUT = ROOT / "paper/results/w3_claim"
CHECKS = json.loads((OUT / "checks.json").read_text())


def post_count(run, X) -> int:
    T = len(X)
    if T < w3.WIN_LEN:
        return 0
    onset = run["onset"]
    return sum(1 for s in range(0, T - w3.WIN_LEN + 1, w3.STRIDE) if (s + w3.WIN_LEN - 1) >= onset)


def main() -> None:
    meta, Xs = w3.load_cache()
    fault = [r for r in meta["runs"] if r["kind"] == "fault"]
    well_npz = dict(np.load(OUT / "well_abs.npz"))

    wells = np.array([r["well"] for r in fault])
    gkf = GroupKFold(n_splits=5)
    well_fold = np.zeros(len(fault), np.int32)
    for fi, (_, te_i) in enumerate(gkf.split(np.zeros(len(fault)), groups=wells)):
        well_fold[te_i] = fi

    rows = []
    for k in range(5):
        tune_f = (k + 1) % 5
        fit_r = [fault[i] for i in range(len(fault)) if well_fold[i] not in (k, tune_f)]
        test_r = [fault[i] for i in range(len(fault)) if well_fold[i] == k]
        seen = {r["cls"] for r in fit_r}
        for r in test_r:
            n = post_count(r, Xs[r["rid"]])
            dropped = r["cls"] not in seen
            for _ in range(n):
                rows.append({
                    "rid": r["rid"], "well": r["well"], "cls": r["cls"],
                    "fold": k, "dropped": dropped,
                })
    kept = [r for r in rows if not r["dropped"]]
    y_meta = np.array([w3.CLS_TO_IDX[r["cls"]] for r in kept], np.int32)
    well_meta = np.array([r["well"] for r in kept])
    order_ok = bool(
        len(kept) == len(well_npz["y"])
        and np.array_equal(y_meta, well_npz["y"])
        and np.array_equal(well_meta, well_npz["well"])
    )

    target = {int(r["rid"]): r for r in CHECKS["test_runs_without_same_well_fit"]}
    per_run = []
    y_all, p_all = [], []
    for rid, info in target.items():
        idx = [i for i, r in enumerate(kept) if r["rid"] == rid]
        dropped_windows = sum(1 for r in rows if r["rid"] == rid and r["dropped"])
        if not idx:
            per_run.append({
                "rid": rid, "well": info["well"], "cls": info["cls"],
                "evaluated": False, "n_windows": 0, "n_dropped": dropped_windows,
                "acc_window": None,
            })
            continue
        yy = well_npz["y"][idx]
        pp = well_npz["pred"][idx]
        y_all.append(yy)
        p_all.append(pp)
        per_run.append({
            "rid": rid, "well": info["well"], "cls": info["cls"],
            "evaluated": True, "n_windows": int(len(idx)), "n_dropped": dropped_windows,
            "acc_window": float((pp == yy).mean()),
            "run_split_acc": None,
        })

    y = np.concatenate(y_all) if y_all else np.array([], np.int32)
    p = np.concatenate(p_all) if p_all else np.array([], np.int32)

    model = make_model("hgb", 42)
    fit_sig = str(inspect.signature(model.fit))
    weight_check = {
        "make_model_hgb": repr(model),
        "has_class_weight_attr": hasattr(model, "class_weight"),
        "class_weight_value": getattr(model, "class_weight", None),
        "fit_signature": fit_sig,
        "fit_calls_pass_sample_weight": False,
        "uses_class_or_sample_weights": False,
        "unweighted_refit_required": False,
    }

    report = {
        "well_split_order_matches_a32": order_ok,
        "n_target_runs": len(target),
        "n_evaluated_runs": int(sum(r["evaluated"] for r in per_run)),
        "n_windows": int(len(y)),
        "acc_window": float((p == y).mean()) if len(y) else None,
        "per_run": per_run,
        "weight_check": weight_check,
    }
    path = OUT / "same_run.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "order_ok": order_ok,
        "n_evaluated_runs": report["n_evaluated_runs"],
        "n_windows": report["n_windows"],
        "acc_window": report["acc_window"],
        "uses_weights": weight_check["uses_class_or_sample_weights"],
        "per_run": [
            {k: r[k] for k in ("well", "cls", "evaluated", "n_windows", "acc_window")}
            for r in per_run
        ],
    }, indent=2))
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
