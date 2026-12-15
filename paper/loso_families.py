#!/usr/bin/env python3
"""Exploratory family-level reading of leave-one-scenario-out (PROTOCOL addendum A6).

    uv run python paper/loso_families.py [--data a5|a2]

For each arm and left-out scenario L, splits the windows of L that got a (necessarily wrong)
diagnosis into: diagnosed as a member of L's physical family, and diagnosed outside it.
Families are fixed in A6 from the NPPAD scenario definitions. Reads paper/results/loso_a5/
(or loso/ for --data a2); writes families.json there.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
FAMILIES = {  # PROTOCOL addendum A6
    "primary coolant leak": ("LOCA", "LOCAC", "LLB"),
    "steam generator tube rupture": ("SGATR", "SGBTR"),
    "secondary-side pipe break": ("SLBIC", "SLBOC", "FLB"),
    "control rods": ("RI", "RW"),
    "load rejection": ("LR",),
}
FAMILY_OF = {s: f for f, members in FAMILIES.items() for s in members}
B, SEED = 2000, 20261215


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=("a5", "a2"), default="a5")
    res = ROOT / ("paper/results/loso_a5" if ap.parse_args().data == "a5" else "paper/results/loso")
    files = sorted(res.glob("*.npz"))
    assert len(files) == 11, f"expected 11 left-out scenarios, found {len(files)}"
    assert set(FAMILY_OF) == {f.stem for f in files}
    rng = np.random.default_rng(SEED)
    per = {a: {} for a in ARMS}
    parts = {a: [] for a in ARMS}  # per L: (windows per run, in-family per run, out-of-family per run)
    for f in files:
        L = f.stem
        z = dict(np.load(f))
        classes = json.loads((res / f"{L}.json").read_text())["classes"]
        sib = np.array([FAMILY_OF[c] == FAMILY_OF[L] for c in classes])
        runs, inv = np.unique(z["run_loso"], return_inverse=True)
        n = np.bincount(inv, minlength=len(runs))
        for a in ARMS:
            dg = z[f"{a}__0.01__diag_loso"].astype(bool)
            pred = z[f"{a}__pred_loso"] if a.startswith("GBM") else z[f"{a}__0.01__pred_loso"]
            inside = dg & sib[pred]
            outside = dg & ~sib[pred]
            per[a][L] = {"diagnosed": float(dg.mean()), "in_family": float(inside.mean()),
                         "out_of_family": float(outside.mean()), "has_sibling": bool(sib.any())}
            parts[a].append((n, np.bincount(inv, weights=inside, minlength=len(runs)),
                             np.bincount(inv, weights=outside, minlength=len(runs))))
    pooled = {}
    for a in ARMS:
        N = np.concatenate([p[0] for p in parts[a]])
        I = np.concatenate([p[1] for p in parts[a]])
        O = np.concatenate([p[2] for p in parts[a]])
        groups, s = [], 0
        for p in parts[a]:
            groups.append(np.arange(s, s + len(p[0])))
            s += len(p[0])
        bi, bo = [], []
        for _ in range(B):
            idx = np.concatenate([g[rng.integers(0, len(g), len(g))] for g in groups])
            bi.append(I[idx].sum() / N[idx].sum())
            bo.append(O[idx].sum() / N[idx].sum())
        pooled[a] = {"in_family": float(I.sum() / N.sum()), "in_family_ci": [float(np.percentile(bi, q)) for q in (2.5, 97.5)],
                     "out_of_family": float(O.sum() / N.sum()),
                     "out_of_family_ci": [float(np.percentile(bo, q)) for q in (2.5, 97.5)]}
    (res / "families.json").write_text(json.dumps({"families": FAMILIES, "pooled": pooled, "per_scenario": per},
                                                  indent=1))
    print("Windows of the left-out scenario diagnosed as a sibling (same family) / outside the family; "
          "pooled over the 11 left-out scenarios, 95 % CI by run-level bootstrap")
    print(f"{'arm':10s} {'in family':>9s} {'95% CI':>16s} {'outside':>8s} {'95% CI':>16s}")
    for a in ARMS:
        p = pooled[a]
        print(f"{a:10s} {p['in_family']:9.3f} [{p['in_family_ci'][0]:.3f}, {p['in_family_ci'][1]:.3f}] "
              f"{p['out_of_family']:8.3f} [{p['out_of_family_ci'][0]:.3f}, {p['out_of_family_ci'][1]:.3f}]")
    print("\nper left-out scenario, outside-family share (the safety-relevant part):")
    print(f"{'L':6s} {'family':30s} " + " ".join(f"{a:>9s}" for a in ARMS))
    for L in sorted(FAMILY_OF, key=lambda s: (FAMILY_OF[s], s)):
        print(f"{L:6s} {FAMILY_OF[L]:30s} " + " ".join(f"{per[a][L]['out_of_family']:9.3f}" for a in ARMS))


if __name__ == "__main__":
    main()
