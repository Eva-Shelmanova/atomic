#!/usr/bin/env python3
"""Report for Experiment 2: NPPAD onset detection under instrument noise (PROTOCOL section 5, A7, A17).

    uv run python -I paper/exp2_report.py

Writes paper/results/exp2/report.json and prints summary tables:
  1. Onset detector performance (false onsets in prefix, missed onsets, |t_hat - t_true| median/IQR/p90)
     for thesis_rel1 vs robust_z across m in {0, 0.5, 1, 2, m1_dd} and clean vs noisy training.
  2. Downstream selective coverage and risk (true vs rel1 vs robz onset; 82_W vs 82_WM vs 82_WM_smooth).
  3. LOCA vs LOCAC separation under true vs detected onset.
  4. Errors by time since onset (0-120 s, 120-300 s, 300-600 s, >600 s).
  5. Sensitivity checks at m=1 (inc_slbic125, inc_artefact7, plant_only) and Normal probe run.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402

RES = ROOT / "paper/results/exp2"
B, SEED = 2000, 20261215
TIME_BINS = (("0-120s", 0, 120), ("120-300s", 121, 300), ("300-600s", 301, 600), (">600s", 601, 10**9))


def onset_stats(t_true: np.ndarray, t_det: np.ndarray, t_anc: np.ndarray) -> dict:
    missed = t_det < 0
    false_pref = (~missed) & (t_det <= t_true)
    true_post = (~missed) & (t_det > t_true)
    abs_err = np.abs(t_anc[~missed] - t_true[~missed])
    delay = t_det[true_post] - t_true[true_post]
    return {
        "n_runs": int(len(t_true)),
        "false_in_prefix": float(false_pref.mean()),
        "missed": float(missed.mean()),
        "detected_post": float(true_post.mean()),
        "abs_err_median": float(np.median(abs_err)) if len(abs_err) else None,
        "abs_err_iqr": [float(np.percentile(abs_err, 25)), float(np.percentile(abs_err, 75))] if len(abs_err) else None,
        "abs_err_p90": float(np.percentile(abs_err, 90)) if len(abs_err) else None,
        "post_delay_median": float(np.median(delay)) if len(delay) else None,
    }


def load_dir(d: pathlib.Path):
    meta = json.loads((d / "meta.json").read_text())
    parts = [dict(np.load(d / f"fold{k}.npz")) for k in range(5)]
    logs = [json.loads((d / f"fold{k}.json").read_text()) for k in range(5)]
    # Offset run_i per fold so global run indices are unique
    offsets, total_r = [], 0
    run_cls = []
    for p in parts:
        offsets.append(total_r)
        rc = p["test_run_y"]
        run_cls.append(rc)
        total_r += len(rc)
    run_cls = np.concatenate(run_cls)
    return meta, parts, logs, offsets, run_cls


def summarize_key(parts, offsets, run_cls, classes, key: str, M, Nb, test_runs):
    n_all = len(run_cls)
    t_true = np.concatenate([p[f"{key}__t_true"] for p in parts])
    onsets = {
        "rel1": onset_stats(t_true, np.concatenate([p[f"{key}__rel1__t_detect"] for p in parts]),
                            np.concatenate([p[f"{key}__rel1__t_anchor"] for p in parts])),
        "robz": onset_stats(t_true, np.concatenate([p[f"{key}__robz__t_detect"] for p in parts]),
                            np.concatenate([p[f"{key}__robz__t_anchor"] for p in parts])),
    }
    y = np.concatenate([p[f"{key}__y"] for p in parts])
    r = np.concatenate([p[f"{key}__run_i"] + offsets[i] for i, p in enumerate(parts)])
    ts = np.concatenate([p[f"{key}__t_since"] for p in parts])
    loca_i, locac_i = classes.index("LOCA"), classes.index("LOCAC")
    loca_mask = (y == loca_i) | (y == locac_i)

    down = {}
    for mode in ("true", "rel1", "robz"):
        for cell in ("82_W", "82_WM", "82_WM_smooth"):
            pred = np.concatenate([p[f"{key}__{mode}__{cell}__pred"] for p in parts])
            for tgt in ("0.01", "0.001"):
                diag = np.concatenate([p[f"{key}__{mode}__{cell}__{tgt}__diag"] for p in parts]).astype(bool)
                wr = diag & (pred != y)
                cb = (M @ np.bincount(r, weights=diag, minlength=n_all)[test_runs]) / Nb
                wb = (M @ np.bincount(r, weights=wr, minlength=n_all)[test_runs]) / Nb
                # LOCA vs LOCAC separation
                ld = diag & loca_mask
                lw = wr & loca_mask
                lswap = ld & (((y == loca_i) & (pred == locac_i)) | ((y == locac_i) & (pred == loca_i)))
                # Errors by time since onset (1 % target only)
                by_t = {}
                if tgt == "0.01":
                    for bname, lo, hi in TIME_BINS:
                        bm = (ts >= lo) & (ts <= hi)
                        bd, bw = diag & bm, wr & bm
                        by_t[bname] = {
                            "n": int(bm.sum()), "coverage": float(bd.sum() / max(bm.sum(), 1)),
                            "risk": float(bw.sum() / max(bd.sum(), 1)), "wrong_of_all": float(bw.sum() / max(bm.sum(), 1)),
                        }
                down[f"{mode}|{cell}|{tgt}"] = {
                    "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                    "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                    "wrong_of_all": float(wr.sum() / len(y)), "wrong_of_all_ci": ci(wb),
                    "loca_cov": float(ld.sum() / max(loca_mask.sum(), 1)),
                    "loca_risk": float(lw.sum() / max(ld.sum(), 1)),
                    "loca_swap_share": float(lswap.sum() / max(ld.sum(), 1)),
                    "by_time": by_t,
                }
    return {"onsets": onsets, "downstream": down}


def main():
    rep = {"main": {}, "sens": {}}
    md = RES / "main"
    if (md / "meta.json").exists():
        meta, parts, logs, offsets, run_cls = load_dir(md)
        classes = meta["classes"]
        r0 = np.concatenate([p["clean__m0__run_i"] + offsets[i] for i, p in enumerate(parts)])
        test_runs = np.unique(r0)
        M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
        Nb = M @ np.bincount(r0, minlength=len(run_cls))[test_runs]
        keys = [f"clean__{c}" for c in meta["conditions"]] + [f"noisy__{c}" for c in meta["conditions"] if c != "m0"]
        print("=== EXPERIMENT 2: ONSET DETECTION UNDER INSTRUMENT NOISE (854 runs, 5 folds) ===")
        for key in keys:
            s = summarize_key(parts, offsets, run_cls, classes, key, M, Nb, test_runs)
            rep["main"][key] = s
            o1, o2 = s["onsets"]["rel1"], s["onsets"]["robz"]
            print(f"\n[{key}]")
            print(f"  thesis_rel1: false_prefix={o1['false_in_prefix']:.3f}, missed={o1['missed']:.3f}, |err| med={o1['abs_err_median']}")
            print(f"  robust_z   : false_prefix={o2['false_in_prefix']:.3f}, missed={o2['missed']:.3f}, |err| med={o2['abs_err_median']} (p90={o2['abs_err_p90']})")
            for mode in ("true", "rel1", "robz"):
                row = []
                for cell in ("82_W", "82_WM", "82_WM_smooth"):
                    d = s["downstream"][f"{mode}|{cell}|0.01"]
                    row.append(f"{cell}: cov={d['coverage']:.3f} risk={d['selective_risk']:.4f} LOCA_swap={d['loca_swap_share']:.4f}")
                print(f"  {mode:4s} (1%) | " + " | ".join(row))

    for sname in ("inc_slbic125", "inc_artefact7", "plant_only"):
        sd = RES / f"sens_{sname}"
        if not (sd / "meta.json").exists():
            continue
        meta, parts, logs, offsets, run_cls = load_dir(sd)
        classes = meta["classes"]
        r0 = np.concatenate([p["clean__m1__run_i"] + offsets[i] for i, p in enumerate(parts)])
        test_runs = np.unique(r0)
        M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
        Nb = M @ np.bincount(r0, minlength=len(run_cls))[test_runs]
        rep["sens"][sname] = {}
        print(f"\n=== SENSITIVITY ({sname}, m=1) ===")
        for key in ("clean__m1", "noisy__m1"):
            s = summarize_key(parts, offsets, run_cls, classes, key, M, Nb, test_runs)
            rep["sens"][sname][key] = s
            o1, o2 = s["onsets"]["rel1"], s["onsets"]["robz"]
            d_wm = s["downstream"]["robz|82_WM_smooth|0.01"]
            print(f"  {key:10s} | rel1 FA={o1['false_in_prefix']:.3f} | robz FA={o2['false_in_prefix']:.3f} med_err={o2['abs_err_median']} | "
                  f"robz+WM_smooth cov={d_wm['coverage']:.3f} risk={d_wm['selective_risk']:.4f}")

    (RES / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
