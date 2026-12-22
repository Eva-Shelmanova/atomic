#!/usr/bin/env python3
"""Report for Boost B (Detectability-Aware Selective Conformal Prediction, A19).

    uv run python -I paper/boost_b_report.py

Writes paper/results/boost_b/report.json and prints comparative tables for NPPAD and TEP
(in-distribution coverage/risk, LOSO/LOFO wrong-diagnosis share, paired differences vs MSP & CONF,
and TEP M1/M2 magnitude shift).
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402

RES = ROOT / "paper/results/boost_b"
B, SEED = 2000, 20261215
METHODS = ("MSP", "MCONF", "CONF", "CONFX", "DACP_S", "DACPX_S", "DACP_A", "DACPX_A")


def pred_key(arm: str, v: str, t: str, part: str) -> str:
    return f"{arm}__pred_{part}" if arm.startswith("MSP") else f"{arm}__{v}__{t}__pred_{part}"


def summarize_domain(indist_dir: pathlib.Path, ood_dir: pathlib.Path, cells: tuple[str, ...], ood_part: str, ood_label: str):
    if not (indist_dir / "meta.json").exists():
        return None
    meta = json.loads((indist_dir / "meta.json").read_text())
    rc_key = "run_scenarios" if "run_scenarios" in meta else "run_classes"
    run_cls = np.array(meta[rc_key])
    n_all = len(run_cls)
    parts = [dict(np.load(indist_dir / f"fold{k}.npz")) for k in range(5)]
    logs = [json.loads((indist_dir / f"fold{k}.json").read_text()) for k in range(5)]
    y = np.concatenate([p["y_test"] for p in parts])
    r = np.concatenate([p["run_test"] for p in parts])
    test_runs = np.unique(r)
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
    Nb = M @ np.bincount(r, minlength=n_all)[test_runs]

    # OOD (LOSO / LOFO)
    ood_loaded = None
    if (ood_dir / "meta.json").exists():
        ometa = json.loads((ood_dir / "meta.json").read_text())
        classes = ometa["scenarios"] if "scenarios" in ometa else ometa["classes"]
        oparts = [dict(np.load(ood_dir / f"{c}.npz")) for c in classes if (ood_dir / f"{c}.npz").exists()]
        if len(oparts) == len(classes):
            orun = np.concatenate([p[f"run_{ood_part}"] for p in oparts])
            o_runs = np.unique(orun)
            o_cls = np.array(ometa[rc_key])
            Mo = bootstrap_index(o_runs, o_cls, np.random.default_rng(SEED))
            Nbo = Mo @ np.bincount(orun, minlength=len(o_cls))[o_runs]
            ood_loaded = (oparts, orun, o_runs, Mo, Nbo, len(o_cls))

    out = {"indist": {}, "ood": {}, "paired_vs_msp": {}}
    print(f"\n=== BOOST B: {indist_dir.name.upper()} + {ood_label} (shared, 1 % target) ===")
    for cell in cells:
        print(f"  -- cell: {cell} --")
        # Cache MSP boot vectors for paired diffs
        msp_cov_b = {}
        msp_ood_b = {}
        for m in METHODS:
            arm = f"{m}_{cell}"
            for v in ("shared", "own"):
                for t in ("0.01", "0.001"):
                    diag = np.concatenate([p[f"{arm}__{v}__{t}__diag_test"] for p in parts]).astype(bool)
                    pred = np.concatenate([p[pred_key(arm, v, t, "test")] for p in parts])
                    wr = diag & (pred != y)
                    cb = (M @ np.bincount(r, weights=diag, minlength=n_all)[test_runs]) / Nb
                    wb = (M @ np.bincount(r, weights=wr, minlength=n_all)[test_runs]) / Nb
                    if m == "MSP":
                        msp_cov_b[(v, t)] = cb
                    zero_folds = sum(int(not p[f"{arm}__{v}__{t}__diag_test"].any()) for p in parts)
                    out["indist"][f"{arm}|{v}|{t}"] = {
                        "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                        "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                        "wrong_of_all": float(wr.sum() / len(y)), "wrong_of_all_ci": ci(wb),
                        "zero_cov_folds": zero_folds,
                    }
                    if ood_loaded is not None:
                        oparts, orun, o_runs, Mo, Nbo, n_o = ood_loaded
                        odiag = np.concatenate([p[f"{arm}__{v}__{t}__diag_{ood_part}"] for p in oparts]).astype(bool)
                        ob = (Mo @ np.bincount(orun, weights=odiag, minlength=n_o)[o_runs]) / Nbo
                        if m == "MSP":
                            msp_ood_b[(v, t)] = ob
                        out["ood"][f"{arm}|{v}|{t}"] = {
                            "wrong_share": float(odiag.mean()), "wrong_share_ci": ci(ob),
                        }
                        if m != "MSP":
                            dc = cb - msp_cov_b[(v, t)]
                            do = ob - msp_ood_b[(v, t)]
                            out["paired_vs_msp"][f"{arm}|{v}|{t}"] = {
                                "d_cov": float(diag.mean() - out["indist"][f"MSP_{cell}|{v}|{t}"]["coverage"]),
                                "d_cov_ci": ci(dc),
                                "d_ood": float(odiag.mean() - out["ood"][f"MSP_{cell}|{v}|{t}"]["wrong_share"]),
                                "d_ood_ci": ci(do),
                            }
            e = out["indist"][f"{arm}|shared|0.01"]
            oo = out["ood"].get(f"{arm}|shared|0.01", {})
            pd = out["paired_vs_msp"].get(f"{arm}|shared|0.01", {})
            o_str = f" | {ood_label} wrong {oo['wrong_share']:.3f} [{oo['wrong_share_ci'][0]:.3f},{oo['wrong_share_ci'][1]:.3f}]" if oo else ""
            d_str = f" | vs MSP: dCov {pd['d_cov']*100:+.1f}pp, dOOD {pd['d_ood']*100:+.1f}pp" if pd else ""
            print(f"    {arm:15s} | cov {e['coverage']:.3f} [{e['coverage_ci'][0]:.3f},{e['coverage_ci'][1]:.3f}] "
                  f"(0-folds={e['zero_cov_folds']}) risk {e['selective_risk']:.4f}{o_str}{d_str}")
    return out


def summarize_tep_mag():
    md = RES / "tep_mag"
    if not (md / "meta.json").exists():
        return None
    meta = json.loads((md / "meta.json").read_text())
    run_cls = np.array(meta["run_classes"])
    n_all = len(run_cls)
    out = {}
    print("\n=== BOOST B: TEP MAGNITUDE SHIFT (M1 interpolation, M2 extrapolation; shared, 1 %) ===")
    for name in ("M1", "M2"):
        if not (md / f"{name}.npz").exists():
            continue
        z = dict(np.load(md / f"{name}.npz"))
        y, r = z["y_test"], z["run_test"]
        test_runs = np.unique(r)
        M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))
        Nb = M @ np.bincount(r, minlength=n_all)[test_runs]
        out[name] = {}
        print(f"  -- {name} --")
        for cell in ("all_W", "all_WM"):
            for m in ("MSP", "MCONF", "CONF", "DACP_S", "DACP_A"):
                arm = f"{m}_{cell}"
                diag = z[f"{arm}__shared__0.01__diag_test"].astype(bool)
                pred = z[pred_key(arm, "shared", "0.01", "test")]
                wr = diag & (pred != y)
                cb = (M @ np.bincount(r, weights=diag, minlength=n_all)[test_runs]) / Nb
                out[name][arm] = {
                    "coverage": float(diag.mean()), "coverage_ci": ci(cb),
                    "selective_risk": float(wr.sum() / max(diag.sum(), 1)),
                    "wrong_of_all": float(wr.sum() / len(y)),
                }
                e = out[name][arm]
                print(f"    {arm:15s} | cov {e['coverage']:.3f} [{e['coverage_ci'][0]:.3f},{e['coverage_ci'][1]:.3f}] "
                      f"risk {e['selective_risk']:.4f} wrong/all {e['wrong_of_all']:.4f}")
    return out


def main():
    rep = {
        "nppad": summarize_domain(RES / "nppad", RES / "nppad_loso", ("82_W", "82_WM"), "unseen", "LOSO"),
        "tep": summarize_domain(RES / "tep_indist", RES / "tep_lofo", ("all_W", "all_WM"), "unseen", "LOFO"),
        "tep_mag": summarize_tep_mag(),
    }
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "report.json").write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
