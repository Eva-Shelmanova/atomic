#!/usr/bin/env python3
"""Boost B: Detectability-Aware Selective Conformal Prediction (DACP, PROTOCOL Addendum A19).

Evaluates Proposition 1's small-n_c collapse fixes across NPPAD (indist + LOSO) and TEP (indist + LOFO + M1/M2):
  - MSP          : temperature-scaled maximum softmax probability (reference baseline)
  - MCONF        : pooled (marginal) split conformal singleton rule (q_c = q_pool for all c)
  - CONF / CONFX : standard class-conditional (Mondrian) split conformal (reproduces Phase 1 / A12)
  - DACP_S / DACPX_S : Empirical-Bayes shrinkage Mondrian conformal (finite q_c for n_c < n_min(alpha))
  - DACP_A / DACPX_A : Certified feasible-set Mondrian conformal (exact q_c on K_+, pooled blocking on K_-,
                       explicit abstention on K_- singletons)

    uv run python -I paper/boost_b.py nppad [--keys 0 1 2 3 4]
    uv run python -I paper/boost_b.py nppad_loso [--keys FLB ...]
    uv run python -I paper/boost_b.py tep_indist [--keys 0 1 2 3 4]
    uv run python -I paper/boost_b.py tep_lofo [--keys IDV1 ...]
    uv run python -I paper/boost_b.py tep_mag [--keys M1 M2]

Holdout runs are never read. Outputs go to paper/results/boost_b/.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
sys.path.insert(0, str(ROOT))
import exp0  # noqa: E402
import exp_baselines as eb  # noqa: E402
import tep_exp  # noqa: E402

from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402

OUT = ROOT / "paper/results/boost_b"
ALPHAS = eb.ALPHAS
TARGETS = eb.TARGETS
VARIANTS = eb.VARIANTS
SEED = 42


# ---------------------------------------------------------------- core DACP primitives
def mconf(p_cal: np.ndarray, y_cal: np.ndarray, cal: np.ndarray, p_new: np.ndarray, alpha: float):
    """Pooled (marginal) split conformal singleton rule: single global quantile q_pool."""
    sc = np.sort(1.0 - p_cal[cal, y_cal[cal]])
    r = int(np.ceil((len(sc) + 1) * (1.0 - alpha)))
    q_pool = float(sc[r - 1]) if 0 < r <= len(sc) else 1.0
    S = (1.0 - p_new) <= q_pool
    size = S.sum(1)
    return size == 1, S.argmax(1), q_pool, size


def dacp(p_cal: np.ndarray, y_cal: np.ndarray, cal: np.ndarray, p_new: np.ndarray, alpha: float, mode: str):
    """Detectability-Aware Selective Conformal Prediction (A19).
    mode='shrink'  : empirical-Bayes shrinkage between class empirical quantile and q_pool for n_c < n_min(alpha).
    mode='abstain' : exact class-conditional q_c on K_+ = {c : n_c >= n_min(alpha)}, q_pool blocking on K_-,
                     and explicit abstention when the singleton class is in K_-.
    """
    K = p_cal.shape[1]
    sc_pool = np.sort(1.0 - p_cal[cal, y_cal[cal]])
    r_pool = int(np.ceil((len(sc_pool) + 1) * (1.0 - alpha)))
    q_pool = float(sc_pool[r_pool - 1]) if 0 < r_pool <= len(sc_pool) else 1.0
    n_min = int(np.ceil((1.0 - alpha) / max(alpha, 1e-12)))

    q = np.empty(K, dtype=np.float64)
    feas = np.zeros(K, dtype=bool)
    n_counts = np.zeros(K, dtype=np.int32)
    for c in range(K):
        sc = np.sort(1.0 - p_cal[cal & (y_cal == c), c])
        nc = len(sc)
        n_counts[c] = nc
        r = int(np.ceil((nc + 1) * (1.0 - alpha)))
        if nc > 0 and r <= nc:
            q[c] = float(sc[r - 1])
            feas[c] = True
        else:
            if mode == "shrink":
                if nc > 0:
                    q_emp = float(sc[min(nc - 1, int(np.floor(nc * (1.0 - alpha))))])
                    lam = nc / (nc + n_min)
                    q[c] = lam * q_emp + (1.0 - lam) * q_pool
                else:
                    q[c] = q_pool
            elif mode == "abstain":
                q[c] = q_pool
            else:
                raise ValueError(mode)
    S = (1.0 - p_new) <= q[None, :]
    size = S.sum(1)
    pred = S.argmax(1)
    one = size == 1
    if mode == "abstain":
        one = one & feas[pred]
    return one, pred, q, size, feas, n_counts


def run_all_conformal_arms(cell: str, praw: dict, ctx: dict, out: dict, log: dict, seed_tag: str = ""):
    """Run MSP, MCONF, CONF/CONFX, DACP_S/DACPX_S, and DACP_A/DACPX_A on identical probabilities."""
    y = ctx["y"]
    parts = ctx["parts_eval"]
    # 1. MSP (temperature-scaled)
    T = fit_temperature(praw["tune"], y["tune"])
    cal_p = {p: softmax_temperature(praw[p], T) for p in ("tune", *parts)}
    eb.tune_apply(f"MSP{seed_tag}_{cell}", {p: cal_p[p].max(1) for p in ("tune", *parts)},
                  {p: cal_p[p].argmax(1) for p in ("tune", *parts)}, ctx, out, log)

    # 2. Standard CONF & CONFX (exact exp_baselines implementation)
    eb.conformal_arms(cell, praw, ctx, out, log, tag=seed_tag, sizes=True)

    # 3. Pooled marginal conformal MCONF (tuned alpha)
    mname = f"MCONF{seed_tag}_{cell}"
    log[mname] = {}
    for v in VARIANTS:
        ok = ctx["ok"][v]
        cal = ok["tune"]
        pts = []
        for a in ALPHAS:
            one, pr, _, _ = mconf(praw["tune"], y["tune"], cal, praw["tune"], a)
            pts.append((*eb.cov_risk(ok["tune"] & one, pr != y["tune"]), a))
        log[mname][v] = {}
        for tgt in TARGETS:
            (cv, rk, a), feasible = eb.pick(pts, tgt)
            log[mname][v][str(tgt)] = {"alpha": a, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible}
            for p in parts:
                one, pr, _, size = mconf(praw["tune"], y["tune"], cal, praw[p], a)
                out[f"{mname}__{v}__{tgt}__diag_{p}"] = ok[p] & one
                out[f"{mname}__{v}__{tgt}__pred_{p}"] = pr.astype(np.int16)

    # 4. DACP-Shrink and DACP-Abstain (tuned + fixed alpha)
    for mode, tag_m in (("shrink", "S"), ("abstain", "A")):
        for name, tuned in ((f"DACP_{tag_m}{seed_tag}_{cell}", True), (f"DACPX_{tag_m}{seed_tag}_{cell}", False)):
            log[name] = {}
            for v in VARIANTS:
                ok = ctx["ok"][v]
                cal = ok["tune"]
                log[name][v] = {}
                if tuned:
                    pts = []
                    for a in ALPHAS:
                        one, pr, _, _, _, _ = dacp(praw["tune"], y["tune"], cal, praw["tune"], a, mode)
                        pts.append((*eb.cov_risk(ok["tune"] & one, pr != y["tune"]), a))
                for tgt in TARGETS:
                    if tuned:
                        (cv, rk, a), feasible = eb.pick(pts, tgt)
                    else:
                        a, feasible = float(tgt), None
                        one, pr, _, _, _, _ = dacp(praw["tune"], y["tune"], cal, praw["tune"], a, mode)
                        cv, rk = eb.cov_risk(ok["tune"] & one, pr != y["tune"])
                    _, _, q, _, feas, nc = dacp(praw["tune"], y["tune"], cal, praw["tune"], a, mode)
                    log[name][v][str(tgt)] = {
                        "alpha": a, "tune_coverage": cv, "tune_risk": rk, "feasible": feasible,
                        "n_feasible_classes": int(feas.sum()), "n_undersampled_classes": int((~feas).sum()),
                        "min_nc": int(nc.min()),
                    }
                    for p in parts:
                        one, pr, _, size, _, _ = dacp(praw["tune"], y["tune"], cal, praw[p], a, mode)
                        out[f"{name}__{v}__{tgt}__diag_{p}"] = ok[p] & one
                        out[f"{name}__{v}__{tgt}__pred_{p}"] = pr.astype(np.int16)
                        out[f"{name}__{v}__{tgt}__size_{p}"] = size.astype(np.int8)


def git_meta(script: str) -> dict:
    commit = exp0.subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = exp0.subprocess.run(["git", "status", "--porcelain", script], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"git_commit": commit, "code_uncommitted": bool(dirty)}


# ---------------------------------------------------------------- NPPAD runner
def run_nppad(kind: str, keys):
    d = exp0.Data(exp0.exclude_a5())
    out_dir = OUT / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps({
        **git_meta("paper/boost_b.py"), "kind": kind, "runs": d.runs,
        "run_scenarios": list(d.run_sc), "scenarios": list(d.classes), "seed": SEED,
    }, indent=1))
    all_keys = list(range(5)) if kind == "nppad" else list(d.classes)
    for key in (keys or all_keys):
        t0 = time.time()
        if kind == "nppad":
            k = int(key)
            fit_runs, tune_runs, evals, classes = eb.splits(d, "indist", k)
            tag = f"fold{k}"
        else:
            fit_runs, tune_runs, evals, classes = eb.splits(d, "loso", str(key))
            tag = str(key)
        ctx = eb.prepare(d, fit_runs, tune_runs, evals, classes)
        parts = ("tune", *ctx["parts_eval"])
        out = {f"{a}_{p}": ctx[a][p] for a in ("anomaly", "novel", "elig") for p in parts}
        for p in ctx["parts_eval"]:
            out[f"y_{p}"] = ctx["y"][p]
            out[f"run_{p}"] = d.wrun[ctx["masks"][p]]
        log = {"key": key, "classes": classes, "arms": {}}
        for f in ("W", "WM"):
            cell = f"82_{f}"
            X = eb.cell_features(d, ctx, 82, f, ("fit", *parts))
            mdl = make_model("hgb", SEED)
            mdl.fit(X["fit"], ctx["y"]["fit"])
            praw = {p: mdl.predict_proba(X[p]) for p in parts}
            run_all_conformal_arms(cell, praw, ctx, out, log["arms"])
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(out_dir / f"{tag}.npz", **out)
        (out_dir / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"boost_b {kind} {tag} done in {log['seconds']} s", flush=True)


# ---------------------------------------------------------------- TEP runner (indist, lofo, mag)
def run_tep(kind: str, keys, seeds=(42,)):
    d = tep_exp.TEPData()
    out_dir = OUT / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps({
        **git_meta("paper/boost_b.py"), "kind": kind, "folds_sha256": tep_exp.FOLDS_SHA256,
        "runs": d.runs, "run_classes": list(d.run_cls), "classes": tep_exp.CLASSES, "seeds": list(seeds),
    }, indent=1))

    def mag_of(r: str) -> int:
        return int(r.split("/")[0].split("_")[1])

    if kind == "tep_indist":
        all_keys = [str(k) for k in range(5)]
    elif kind == "tep_lofo":
        all_keys = list(tep_exp.CLASSES)
    else:
        all_keys = ["M1", "M2"]

    for key in (keys or all_keys):
        t0 = time.time()
        if kind == "tep_indist":
            k = int(key)
            fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "indist", k)
            tag = f"fold{k}"
        elif kind == "tep_lofo":
            fit_runs, tune_runs, evals, classes = tep_exp.splits(d, "lofo", str(key))
            tag = str(key)
        else:
            dev_by_fold = {j: d.folds[j] for j in range(5)}
            if key == "M1":
                fit_runs = [r for j in (0, 2, 3, 4) for r in dev_by_fold[j] if mag_of(r) != 50]
                tune_runs = [r for r in dev_by_fold[1] if mag_of(r) != 50]
                evals = {"test": [r for j in range(5) for r in dev_by_fold[j] if mag_of(r) == 50]}
                classes = tep_exp.CLASSES
            else:
                fit_runs = [r for j in (0, 2, 3, 4) for r in dev_by_fold[j] if mag_of(r) in (25, 50) and d.cls[r] != "IDV6"]
                tune_runs = [r for r in dev_by_fold[1] if mag_of(r) in (25, 50) and d.cls[r] != "IDV6"]
                evals = {"test": [r for j in range(5) for r in dev_by_fold[j] if mag_of(r) == 100]}
                classes = tuple(c for c in tep_exp.CLASSES if c != "IDV6")
            tag = str(key)

        ctx = tep_exp.prepare(d, fit_runs, tune_runs, evals, classes, with_normal=False)
        parts = ("tune", *ctx["parts_eval"])
        out = {f"{a}_{p}": ctx[a][p] for a in ("anomaly", "novel", "elig") for p in parts}
        for p in ctx["parts_eval"]:
            out[f"y_{p}"] = ctx["y"][p]
            out[f"run_{p}"] = d.wrun[ctx["masks"][p]]
        log = {"key": key, "classes": classes, "arms": {}}

        for cell in ("all_W", "all_WM"):
            X = tep_exp.features(d, ctx, cell, ("fit", *parts))
            for sd in seeds:
                stag = "" if sd == 42 else f"s{sd}"
                mdl = make_model("hgb", sd)
                mdl.fit(X["fit"], ctx["y"]["fit"])
                praw = {p: mdl.predict_proba(X[p]) for p in parts}
                run_all_conformal_arms(cell, praw, ctx, out, log["arms"], seed_tag=stag)
        log["seconds"] = round(time.time() - t0)
        np.savez_compressed(out_dir / f"{tag}.npz", **out)
        (out_dir / f"{tag}.json").write_text(json.dumps(log, indent=1, default=str))
        print(f"boost_b {kind} {tag} done in {log['seconds']} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("nppad", "nppad_loso", "tep_indist", "tep_lofo", "tep_mag"))
    ap.add_argument("--keys", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int, default=[42])
    a = ap.parse_args()
    if a.kind.startswith("nppad"):
        run_nppad(a.kind, a.keys)
    else:
        run_tep(a.kind, a.keys, tuple(a.seeds))


if __name__ == "__main__":
    main()
