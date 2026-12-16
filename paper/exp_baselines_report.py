#!/usr/bin/env python3
"""Report for the A8 additions on NPPAD (PROTOCOL addendum A12). A5 data.

    uv run python paper/exp_baselines_report.py

Reads paper/results/{base_a5, base_loso_a5, exp0_a5, loso_a5, seeds_a5, seeds_loso_a5}; writes
paper/results/base_a5/report.json and prints tables. Measures as fixed in A12:
- in distribution: pooled out-of-fold coverage, selective risk, wrong-of-all at 1 % and 0.1 %, 95 % CI by the
  run-level bootstrap of exp0_report.py (same resamples), paired coverage difference to GBM_82_WM;
- probes: share of probe runs with any diagnosis, and share of windows;
- LOSO: wrong share with paired run-level bootstrap within each left-out scenario, the A6 family split, and
  coverage on fold-0 runs of the trained scenarios;
- seeds: mean, SD, min, max over model seeds 42-46; T - GBM_82_WM per seed.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402
from loso_families import FAMILY_OF  # noqa: E402

RES = ROOT / "paper/results"
B, SEED = 2000, 20261215
TARGETS = ("0.01", "0.001")
VARIANTS = ("shared", "own")
CELLS = ("6_W", "6_WM", "82_W", "82_WM")
SCORES = ("MSP", "ENERGY", "MAHA", "KNN", "ENSMI", "ENSMSP", "CONF", "CONFX", "CNN")
EXP0_ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
REF = "MSP_82_WM"  # = experiment 0 arm GBM_82_WM (asserted bit-equal in exp_baselines.py)
MODEL_SEEDS = (42, 43, 44, 45, 46)


def merged(files):
    """One dict from several npz files of the same fold / scenario; shared arrays must agree."""
    z = {}
    for f in files:
        for k, v in np.load(f).items():
            if k in z:
                assert np.array_equal(z[k], v), f"{f.name}: {k} disagrees between files"
            else:
                z[k] = v
    return z


def get_pred(z, name, v, t, part):
    k = f"{name}__{v}__{t}__pred_{part}"
    return z[k] if k in z else z[f"{name}__pred_{part}"]


def exp0_view(z: dict, part: str) -> dict:
    """Experiment 0 arm outputs in the naming of this report (variant 'shared')."""
    out = {}
    for a in EXP0_ARMS:
        for t in TARGETS:
            out[f"{a}__shared__{t}__diag_{part}"] = z[f"{a}__{t}__diag_{part}"]
            k = f"{a}__{t}__pred_{part}"
            out[f"{a}__shared__{t}__pred_{part}"] = z[k] if k in z else z[f"{a}__pred_{part}"]
    return out


# ---------------------------------------------------------------- in distribution and probes
def indist_tables(c: dict, names, run_sc, n_all, M, test_runs, ref_arm: str = REF, same_variant: bool = False):
    """same_variant=False: every row against the reference arm's shared variant (A12: the experiment 0 arm);
    True: against the reference arm in the row's own variant (A13)."""
    y = c["y_test"]
    rows, cov_b = {}, {}
    for name in names:
        for v in VARIANTS:
            if f"{name}__{v}__0.01__diag_test" not in c:
                continue
            for t in TARGETS:
                diag = c[f"{name}__{v}__{t}__diag_test"].astype(bool)
                wrong = get_pred(c, name, v, t, "test") != y
                n = np.bincount(c["run_test"], minlength=n_all)[test_runs]
                dd = np.bincount(c["run_test"], weights=diag, minlength=n_all)[test_runs]
                w = np.bincount(c["run_test"], weights=diag & wrong, minlength=n_all)[test_runs]
                Nb, Db, Wb = M @ n, M @ dd, M @ w
                cb = Db / Nb
                cov_b[(name, v, t)] = cb
                pdiag = c[f"{name}__{v}__{t}__diag_probe"].astype(bool)
                pr = c["run_probe"]
                probe_runs = np.unique(pr)
                any_diag = np.array([pdiag[pr == r].any() for r in probe_runs])
                rows[(name, v, t)] = {
                    "coverage": float(dd.sum() / n.sum()), "coverage_ci": ci(cb),
                    "selective_risk": float(w.sum() / max(dd.sum(), 1)),
                    "selective_risk_ci": ci(np.where(Db > 0, Wb / np.maximum(Db, 1), 0)),
                    "wrong_of_all": float(w.sum() / n.sum()), "wrong_of_all_ci": ci(Wb / Nb),
                    "runs_with_wrong": int((w > 0).sum()),
                    "probe_runs_diagnosed": int(any_diag.sum()), "probe_runs": int(len(probe_runs)),
                    "probe_window_share": float(pdiag.mean()),
                }
    for key, r in rows.items():
        ref = (ref_arm, key[1] if same_variant else "shared", key[2])
        r["coverage_minus_ref"] = r["coverage"] - rows[ref]["coverage"]
        r["coverage_minus_ref_ci"] = ci(cov_b[key] - cov_b[ref])
    return rows, cov_b


# ---------------------------------------------------------------- LOSO
def loso_tables(per_L: dict, names, rng, ref_arm: str = REF, same_variant: bool = False):
    """per_L: scenario -> (dict of arrays, classes). Paired run-level bootstrap within each left-out scenario."""
    groups, start, draws = [], 0, []
    order = sorted(per_L)
    for L in order:
        runs = np.unique(per_L[L][0]["run_loso"])
        groups.append(np.arange(start, start + len(runs)))
        start += len(runs)
    for _ in range(B):
        draws.append(np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]))
    rows, boots = {}, {}
    for name in names:
        for v in VARIANTS:
            if f"{name}__{v}__0.01__diag_loso" not in per_L[order[0]][0]:
                continue
            N, K, IN, OUT, per, test_cov = [], [], [], [], {}, []
            for L in order:
                z, classes = per_L[L]
                runs, inv = np.unique(z["run_loso"], return_inverse=True)
                dg = z[f"{name}__{v}__0.01__diag_loso"].astype(bool)
                pred = get_pred(z, name, v, "0.01", "loso")
                sib = np.array([FAMILY_OF[cl] == FAMILY_OF[L] for cl in classes])[pred]
                N.append(np.bincount(inv, minlength=len(runs)))
                K.append(np.bincount(inv, weights=dg, minlength=len(runs)))
                IN.append(np.bincount(inv, weights=dg & sib, minlength=len(runs)))
                OUT.append(np.bincount(inv, weights=dg & ~sib, minlength=len(runs)))
                per[L] = float(dg.mean())
                test_cov.append(float(z[f"{name}__{v}__0.01__diag_test"].mean()))
            N, K, IN, OUT = (np.concatenate(x) for x in (N, K, IN, OUT))
            bk = np.array([K[i].sum() / N[i].sum() for i in draws])
            boots[(name, v)] = bk
            rows[(name, v)] = {
                "wrong_share": float(K.sum() / N.sum()), "ci": ci(bk),
                "in_family": float(IN.sum() / N.sum()),
                "in_family_ci": ci(np.array([IN[i].sum() / N[i].sum() for i in draws])),
                "out_of_family": float(OUT.sum() / N.sum()),
                "out_of_family_ci": ci(np.array([OUT[i].sum() / N[i].sum() for i in draws])),
                "per_scenario": per, "worst": max(per, key=per.get),
                "test_coverage_mean": float(np.mean(test_cov)),
            }
    for key, r in rows.items():
        rk = (ref_arm, key[1] if same_variant else "shared")
        if rk in boots:
            r["minus_ref"] = r["wrong_share"] - rows[rk]["wrong_share"]
            r["minus_ref_ci"] = ci(boots[key] - boots[rk])
    return rows


def load_loso(base_dir: pathlib.Path, ctrl_dir: pathlib.Path | None, cnn=True):
    per = {}
    for f in sorted(base_dir.glob("*.npz")):
        if "_cnn_" in f.stem:
            continue
        L = f.stem
        files = [f] + (sorted(base_dir.glob(f"{L}_cnn_*.npz")) if cnn else [])
        z = merged(files)
        classes = json.loads((base_dir / f"{L}.json").read_text())["classes"]
        if ctrl_dir is not None:
            zc = dict(np.load(ctrl_dir / f"{L}.npz"))
            z.update(exp0_view(zc, "loso"))
            z.update({k: v for k, v in exp0_view(zc, "test").items()})
        per[L] = (z, classes)
    assert len(per) == 11, f"expected 11 left-out scenarios, found {len(per)}"
    return per


def seed_runs(kind: str):
    """Experiment 0 arm outputs per model seed: 42 from exp0_a5 / loso_a5, 43-46 from seeds_*."""
    out = {}
    for s in MODEL_SEEDS:
        if kind == "indist":
            d = RES / "exp0_a5" if s == 42 else RES / f"seeds_a5/s{s}"
            files = sorted(d.glob("fold*.npz"))
            if len(files) != 5:
                continue
            parts = [dict(np.load(f)) for f in files]
            z = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            z.update(exp0_view(z, "test"))
            z.update(exp0_view(z, "probe"))
            out[s] = z
        else:
            d = RES / "loso_a5" if s == 42 else RES / f"seeds_loso_a5/s{s}"
            if len(list(d.glob("*.npz"))) != 11:
                continue
            per = {}
            for f in sorted(d.glob("*.npz")):
                zc = dict(np.load(f))
                z = {"run_loso": zc["run_loso"], **exp0_view(zc, "loso"), **exp0_view(zc, "test")}
                per[f.stem] = (z, json.loads((d / f"{f.stem}.json").read_text())["classes"])
            out[s] = per
    return out


def spread(x):
    x = np.asarray(x, dtype=float)
    return {"values": x.tolist(), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
            "min": float(x.min()), "max": float(x.max())}


# ---------------------------------------------------------------- main
def main():
    base = RES / "base_a5"
    meta = json.loads((base / "meta_base.json").read_text())
    run_sc = np.array(meta["run_scenarios"])
    n_all = len(meta["runs"])
    folds = []
    for k in range(5):
        files = [base / f"fold{k}.npz"] + sorted(base.glob(f"fold{k}_cnn_*.npz"))
        folds.append(merged([f for f in files if f.exists()]))
    keys = set.intersection(*(set(f) for f in folds))
    c = {k: np.concatenate([f[k] for f in folds]) for k in keys}
    # experiment 0 arms (seed 42) in the same table, from the stored experiment 0 (A5) outputs
    e0 = seed_runs("indist")[42]
    assert np.array_equal(e0["run_test"], c["run_test"]) and np.array_equal(e0["y_test"], c["y_test"])
    c.update({k: v for k, v in e0.items() if "__shared__" in k})
    test_runs = np.unique(c["run_test"])
    M = bootstrap_index(test_runs, run_sc, np.random.default_rng(SEED))  # = exp0_report resamples
    names = [f"{s}_{cell}" for s in SCORES for cell in CELLS] + EXP0_ARMS
    rows, _ = indist_tables(c, names, run_sc, n_all, M, test_runs)

    per_L = load_loso(RES / "base_loso_a5", RES / "loso_a5")
    lrows = loso_tables(per_L, names, np.random.default_rng(SEED))

    # seeds: every experiment 0 arm, the MSP arms and the CNN 82-parameter arms
    seeds_in, seeds_lo = seed_runs("indist"), seed_runs("loso")
    seed_rep = {"indist_coverage_0.01": {}, "loso_wrong_share": {}, "T_minus_GBM_82_WM": {}}
    for s, z in seeds_in.items():
        if s != 42:  # cross-check: exp0 GBM arms at seed s == the single-seed MSP arms of the baseline run
            for cell in CELLS:
                key = f"MSPs{s}_{cell}__shared__0.01__diag_test"
                if key in c:
                    assert np.array_equal(z[f"GBM_{cell}__shared__0.01__diag_test"].astype(bool),
                                          c[key].astype(bool)), f"seed {s} GBM_{cell} != MSPs{s}_{cell}"
    for a in EXP0_ARMS:
        cov = {}
        for s, z in seeds_in.items():
            diag = z[f"{a}__shared__0.01__diag_test"].astype(bool)
            cov[s] = float(diag.mean())
        seed_rep["indist_coverage_0.01"][a] = {"seeds": sorted(cov), **spread([cov[s] for s in sorted(cov)])}
        lo = {}
        for s, per in seeds_lo.items():
            lo[s] = float(np.concatenate([per[L][0][f"{a}__shared__0.01__diag_loso"] for L in sorted(per)]).mean())
        if lo:
            seed_rep["loso_wrong_share"][a] = {"seeds": sorted(lo), **spread([lo[s] for s in sorted(lo)])}
    for s, z in seeds_in.items():
        dT = z["T__shared__0.01__diag_test"].astype(bool)
        dG = z["GBM_82_WM__shared__0.01__diag_test"].astype(bool)
        n = np.bincount(z["run_test"], minlength=n_all)[test_runs]
        nT = np.bincount(z["run_test"], weights=dT, minlength=n_all)[test_runs]
        nG = np.bincount(z["run_test"], weights=dG, minlength=n_all)[test_runs]
        diff_b = (M @ nT - M @ nG) / (M @ n)
        seed_rep["T_minus_GBM_82_WM"][s] = {"diff": float((nT.sum() - nG.sum()) / n.sum()), "ci": ci(diff_b)}
    # exploratory, not specified in A12 (added after the A12 report was read): T - GBM_82_WM in LOSO per seed,
    # paired run-level bootstrap within each left-out scenario
    seed_rep["exploratory_loso_T_minus_GBM_82_WM"] = {}
    for s, per in sorted(seeds_lo.items()):
        sub = {L: ({"run_loso": z["run_loso"], "T__shared__0.01__diag_loso": z["T__shared__0.01__diag_loso"],
                    "T__shared__0.01__pred_loso": z["T__shared__0.01__pred_loso"],
                    "T__shared__0.01__diag_test": z["T__shared__0.01__diag_test"],
                    **{k.replace("GBM_82_WM", REF): v for k, v in z.items() if k.startswith("GBM_82_WM__")}}, cl)
               for L, (z, cl) in per.items()}
        r = loso_tables(sub, ["T", REF], np.random.default_rng(SEED))[("T", "shared")]
        seed_rep["exploratory_loso_T_minus_GBM_82_WM"][s] = {"T": r["wrong_share"], "diff": r["minus_ref"],
                                                             "ci": r["minus_ref_ci"]}
    for stem in ("MSP", "CNN"):
        for cell in ("82_W", "82_WM"):
            vals = {}
            for s in MODEL_SEEDS:
                name = f"{stem}_{cell}" if s == 42 else f"{stem}s{s}_{cell}"
                k = f"{name}__shared__0.01__diag_test"
                if k in c:
                    vals[s] = float(c[k].astype(bool).mean())
            if vals:
                seed_rep["indist_coverage_0.01"][f"{stem}_{cell}"] = {"seeds": sorted(vals),
                                                                      **spread([vals[s] for s in sorted(vals)])}

    report = {"n_test_windows": int(len(c["y_test"])), "n_test_runs": int(len(test_runs)), "B": B,
              "reference": f"{REF} (= GBM_82_WM)",
              "indist": {f"{n}|{v}|{t}": r for (n, v, t), r in rows.items()},
              "loso": {f"{n}|{v}": r for (n, v), r in lrows.items()},
              "seeds": seed_rep}
    (base / "report.json").write_text(json.dumps(report, indent=1, default=str))

    for v in VARIANTS:
        for t in TARGETS:
            print(f"\nIN DISTRIBUTION, variant {v}, tuned for selective risk <= {float(t):.1%} "
                  f"({report['n_test_windows']} windows, {report['n_test_runs']} runs)")
            print(f"{'arm':14s} {'coverage':>8s} {'95% CI':>15s} {'risk':>7s} {'wrong/all':>9s} "
                  f"{'cov-ref':>7s} {'95% CI':>17s} {'probe runs':>10s}")
            for n in names:
                r = rows.get((n, v, t))
                if r is None:
                    continue
                print(f"{n:14s} {r['coverage']:8.3f} [{r['coverage_ci'][0]:.3f},{r['coverage_ci'][1]:.3f}] "
                      f"{r['selective_risk']:7.4f} {r['wrong_of_all']:9.4f} {r['coverage_minus_ref']:+7.3f} "
                      f"[{r['coverage_minus_ref_ci'][0]:+.3f},{r['coverage_minus_ref_ci'][1]:+.3f}] "
                      f"{r['probe_runs_diagnosed']:4d}/{r['probe_runs']}")
    for v in VARIANTS:
        print(f"\nLOSO, variant {v}: share of left-out windows diagnosed (all wrong), risk target 1 %")
        print(f"{'arm':14s} {'wrong':>6s} {'95% CI':>15s} {'in-fam':>6s} {'out-fam':>7s} {'-ref':>7s} "
              f"{'95% CI':>17s} {'worst':>12s} {'test cov':>8s}")
        for n in names:
            r = lrows.get((n, v))
            if r is None:
                continue
            print(f"{n:14s} {r['wrong_share']:6.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] {r['in_family']:6.3f} "
                  f"{r['out_of_family']:7.3f} {r.get('minus_ref', float('nan')):+7.3f} "
                  f"[{r.get('minus_ref_ci', [np.nan, np.nan])[0]:+.3f},{r.get('minus_ref_ci', [np.nan, np.nan])[1]:+.3f}] "
                  f"{r['worst']:>6s} {r['per_scenario'][r['worst']]:.3f} {r['test_coverage_mean']:8.3f}")
    print("\nSEEDS (model seeds 42-46): in-distribution coverage at 1 %, LOSO wrong share")
    for a, r in seed_rep["indist_coverage_0.01"].items():
        lo = seed_rep["loso_wrong_share"].get(a)
        print(f"  {a:12s} cov {r['mean']:.3f} sd {r['sd']:.4f} [{r['min']:.3f}, {r['max']:.3f}] n={len(r['seeds'])}"
              + (f" | LOSO {lo['mean']:.3f} sd {lo['sd']:.4f} [{lo['min']:.3f}, {lo['max']:.3f}]" if lo else ""))
    for s, r in seed_rep["T_minus_GBM_82_WM"].items():
        lo = seed_rep["exploratory_loso_T_minus_GBM_82_WM"].get(s)
        print(f"  seed {s}: in distribution T - GBM_82_WM = {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
              + (f" | LOSO wrong share (exploratory) {lo['diff']:+.3f} [{lo['ci'][0]:+.3f}, {lo['ci'][1]:+.3f}]"
                 if lo else ""))


if __name__ == "__main__":
    main()
