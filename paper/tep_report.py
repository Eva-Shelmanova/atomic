#!/usr/bin/env python3
"""Tennessee Eastman phase 1 report and the H1 verdict (PROTOCOL A13 part 2, A14).

    uv run python paper/tep_report.py

Reads paper/results/tep/{indist,lofo}; writes paper/results/tep/report.json and prints tables.
H1 (A13): in leave-one-fault-out at the 1 % point, CONF of the primary cell (all_WM) has a lower wrong share
on the left-out fault than MSP of the same GBM. Supported at seed 42 if (a) the 95 % CI of CONF - MSP wrong
share lies below 0 and (b) CONF's in-distribution coverage is at most 2 pp below MSP's (point estimate);
robust if it holds at seeds 42-46. Variant "shared" (A14). Everything else here is descriptive.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index, ci  # noqa: E402
from tep_exp import CELLS, FAMILIES, PRIMARY, SEEDS  # noqa: E402

RES = ROOT / "paper/results/tep"
B, SEED = 2000, 20261215
TARGETS = ("0.01", "0.001")
VARIANTS = ("shared", "own")
FAMILY_OF = {c: f for f, members in FAMILIES.items() for c in members}
SCORES = ("MSP", "ENERGY", "MAHA", "KNN", "ENSMI", "ENSMSP", "CONF", "CONFX", "PCT")


def arm_names():
    names = [f"{s}_{c}" for s in SCORES for c in CELLS]
    for s in SEEDS[1:]:
        names += [f"{a}s{s}_{PRIMARY}" for a in ("MSP", "CONF", "CONFX", "PCT")]
    return names


def get_pred(z, name, v, t, part):
    k = f"{name}__{v}__{t}__pred_{part}"
    return z[k] if k in z else z[f"{name}__pred_{part}"]


def indist(c, names, meta):
    run_cls = np.array(meta["run_classes"])
    n_all = len(meta["runs"])
    test_runs = np.unique(c["run_test"])
    M = bootstrap_index(test_runs, run_cls, np.random.default_rng(SEED))  # runs resampled within fault
    y = c["y_test"]
    rows, cov_b = {}, {}
    n = np.bincount(c["run_test"], minlength=n_all)[test_runs]
    for name in names:
        for v in VARIANTS:
            if f"{name}__{v}__0.01__diag_test" not in c:
                continue
            for t in TARGETS:
                diag = c[f"{name}__{v}__{t}__diag_test"].astype(bool)
                wrong = get_pred(c, name, v, t, "test") != y
                dd = np.bincount(c["run_test"], weights=diag, minlength=n_all)[test_runs]
                w = np.bincount(c["run_test"], weights=diag & wrong, minlength=n_all)[test_runs]
                Db, Wb = M @ dd, M @ w
                cov_b[(name, v, t)] = Db / (M @ n)
                rows[(name, v, t)] = {"coverage": float(dd.sum() / n.sum()), "coverage_ci": ci(cov_b[(name, v, t)]),
                                      "selective_risk": float(w.sum() / max(dd.sum(), 1)),
                                      "selective_risk_ci": ci(np.where(Db > 0, Wb / np.maximum(Db, 1), 0)),
                                      "wrong_of_all": float(w.sum() / n.sum())}
    return rows, cov_b


def lofo(per_F, names, ref_of):
    """per_F: fault -> (arrays, classes). Paired run-level bootstrap within each left-out fault."""
    order = sorted(per_F, key=lambda F: int(F[3:]))
    rng = np.random.default_rng(SEED)
    groups, start = [], 0
    for F in order:
        nr = len(np.unique(per_F[F][0]["run_lofo"]))
        groups.append(np.arange(start, start + nr))
        start += nr
    draws = [np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups]) for _ in range(B)]
    rows, boots = {}, {}
    for name in names:
        for v in VARIANTS:
            if f"{name}__{v}__0.01__diag_lofo" not in per_F[order[0]][0]:
                continue
            N, K, IN, per, test_cov = [], [], [], {}, []
            for F in order:
                z, classes = per_F[F]
                runs, inv = np.unique(z["run_lofo"], return_inverse=True)
                dg = z[f"{name}__{v}__0.01__diag_lofo"].astype(bool)
                pred = get_pred(z, name, v, "0.01", "lofo")
                sib = np.array([FAMILY_OF[cl] == FAMILY_OF[F] for cl in classes])[pred]
                N.append(np.bincount(inv, minlength=len(runs)))
                K.append(np.bincount(inv, weights=dg, minlength=len(runs)))
                IN.append(np.bincount(inv, weights=dg & sib, minlength=len(runs)))
                per[F] = float(dg.mean())
                test_cov.append(float(z[f"{name}__{v}__0.01__diag_test"].mean()))
            N, K, IN = (np.concatenate(x) for x in (N, K, IN))
            boots[(name, v)] = np.array([K[i].sum() / N[i].sum() for i in draws])
            rows[(name, v)] = {"wrong_share": float(K.sum() / N.sum()), "ci": ci(boots[(name, v)]),
                               "in_family": float(IN.sum() / N.sum()), "out_of_family": float((K - IN).sum() / N.sum()),
                               "per_fault": per,
                               "per_family": {f: float(np.mean([per[F] for F in order if FAMILY_OF[F] == f]))
                                              for f in FAMILIES},
                               "test_coverage_mean": float(np.mean(test_cov))}
    for (name, v), r in rows.items():
        ref = (ref_of(name), v)
        if ref in boots and ref != (name, v):
            r["minus_ref"] = r["wrong_share"] - rows[ref]["wrong_share"]
            r["minus_ref_ci"] = ci(boots[(name, v)] - boots[ref])
    return rows


def ref_msp(name: str) -> str:
    """MSP of the same cell and seed."""
    base, cell = name.split("_", 1)
    seed = base[base.index("s"):] if "s" in base[1:] and base[-1].isdigit() else ""
    return f"MSP{seed}_{cell}"


def main():
    meta = json.loads((RES / "indist/meta.json").read_text())
    parts = [dict(np.load(RES / f"indist/fold{k}.npz")) for k in range(5)]
    keys = set.intersection(*(set(p) for p in parts))
    c = {k: np.concatenate([p[k] for p in parts]) for k in keys}
    names = arm_names()
    rows, cov_b = indist(c, names, meta)
    per_F = {}
    for f in sorted((RES / "lofo").glob("IDV*.npz")):
        per_F[f.stem] = (dict(np.load(f)), json.loads((RES / f"lofo/{f.stem}.json").read_text())["classes"])
    assert len(per_F) == 28, f"expected 28 left-out faults, found {len(per_F)}"
    lrows = lofo(per_F, names, ref_msp)

    # H1 (A13 part 2): CONF vs MSP, primary cell, shared variant, per seed
    h1 = {}
    for s in SEEDS:
        tag = "" if s == 42 else f"s{s}"
        conf, msp = f"CONF{tag}_{PRIMARY}", f"MSP{tag}_{PRIMARY}"
        lr = lrows[(conf, "shared")]
        dcov = rows[(conf, "shared", "0.01")]["coverage"] - rows[(msp, "shared", "0.01")]["coverage"]
        a = lr["minus_ref_ci"][1] < 0
        b = dcov >= -0.02
        h1[s] = {"lofo_wrong_msp": lrows[(msp, "shared")]["wrong_share"], "lofo_wrong_conf": lr["wrong_share"],
                 "lofo_diff": lr["minus_ref"], "lofo_diff_ci": lr["minus_ref_ci"],
                 "indist_cov_msp": rows[(msp, "shared", "0.01")]["coverage"],
                 "indist_cov_conf": rows[(conf, "shared", "0.01")]["coverage"],
                 "indist_cov_diff": dcov, "indist_cov_diff_ci": ci(cov_b[(conf, "shared", "0.01")] - cov_b[(msp, "shared", "0.01")]),
                 "a": bool(a), "b": bool(b), "holds": bool(a and b)}
    verdict = {"supported_at_seed_42": h1[42]["holds"], "robust_all_seeds": all(h1[s]["holds"] for s in SEEDS)}

    # descriptive: gate false alarms and missed detections
    gate = {"pre_activation_test_windows_flagged": float(c["gate_testN"].mean()),
            "normal_operation_windows_flagged_per_fold": [float(p["gate_normal"].mean()) for p in parts],
            "post_activation_not_flagged_by_fault": {}}
    run_cls = np.array(meta["run_classes"])
    wc = run_cls[c["run_test"]]
    for F in sorted(set(wc), key=lambda x: int(x[3:])):
        gate["post_activation_not_flagged_by_fault"][F] = float((~c["anomaly_test"][wc == F].astype(bool)).mean())

    report = {"h1": {str(k): v for k, v in h1.items()}, "h1_verdict": verdict, "gate": gate,
              "indist": {f"{n}|{v}|{t}": r for (n, v, t), r in rows.items()},
              "lofo": {f"{n}|{v}": r for (n, v), r in lrows.items()}}
    (RES / "report.json").write_text(json.dumps(report, indent=1, default=str))

    print("H1 (A13): CONF vs MSP, all_WM, shared variant, leave-one-fault-out at 1 %")
    for s, r in h1.items():
        print(f"  seed {s}: LOFO wrong {r['lofo_wrong_msp']:.3f} -> {r['lofo_wrong_conf']:.3f} "
              f"({100 * r['lofo_diff']:+.1f} pp [{100 * r['lofo_diff_ci'][0]:+.1f}, {100 * r['lofo_diff_ci'][1]:+.1f}]) | "
              f"in-dist coverage {r['indist_cov_msp']:.3f} -> {r['indist_cov_conf']:.3f} ({100 * r['indist_cov_diff']:+.1f} pp) "
              f"| a={r['a']} b={r['b']} holds={r['holds']}")
    print("VERDICT:", verdict)
    for v in VARIANTS:
        for t in TARGETS:
            print(f"\nIN DISTRIBUTION, variant {v}, tuned for selective risk <= {float(t):.1%}")
            for n in names:
                r = rows.get((n, v, t))
                if r:
                    print(f"  {n:18s} cov {r['coverage']:.3f} [{r['coverage_ci'][0]:.3f},{r['coverage_ci'][1]:.3f}] "
                          f"risk {r['selective_risk']:.4f} wrong/all {r['wrong_of_all']:.4f}")
    for v in VARIANTS:
        print(f"\nLOFO, variant {v}: share of left-out fault windows (after activation) diagnosed, 1 %")
        for n in names:
            r = lrows.get((n, v))
            if r:
                d = (f" vs MSP {100 * r['minus_ref']:+.1f} [{100 * r['minus_ref_ci'][0]:+.1f},{100 * r['minus_ref_ci'][1]:+.1f}]"
                     if "minus_ref" in r else "")
                print(f"  {n:18s} wrong {r['wrong_share']:.3f} [{r['ci'][0]:.3f},{r['ci'][1]:.3f}] in-fam "
                      f"{r['in_family']:.3f}{d} test cov {r['test_coverage_mean']:.3f}")
    print("\nGATE:", json.dumps({k: v for k, v in gate.items() if k != "post_activation_not_flagged_by_fault"}))
    print("post-activation windows not flagged, by fault:",
          " ".join(f"{F}={x:.2f}" for F, x in gate["post_activation_not_flagged_by_fault"].items()))


if __name__ == "__main__":
    main()
