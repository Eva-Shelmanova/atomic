#!/usr/bin/env python3
"""Report for the conformal seed check on NPPAD (PROTOCOL addendum A13, part 1). A5 data.

    uv run python paper/exp_conf_report.py

Reads paper/results/conf_a5 and conf_loso_a5 (written by `exp_baselines.py conf`); writes conf_a5/report.json.
Per model seed 42-46 and cell (82_WM primary, 6_WM): CONF and CONFX against MSP of the same cell and seed,
in distribution (paired exp0_report resamples) and in LOSO (paired run bootstrap within left-out scenario).
Reading fixed in A13: the 82_WM conformal LOSO advantage is seed-robust if at all five seeds (a) the CI of
CONF - MSP LOSO wrong share lies below 0 and (b) CONF - MSP in-distribution coverage at 1 % is >= -2 pp.
Descriptive: abstentions of eligible windows split into empty set and two-or-more classes.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from exp0_report import bootstrap_index  # noqa: E402
from exp_baselines_report import SEED, indist_tables, loso_tables  # noqa: E402

RES = ROOT / "paper/results"
SEEDS = (42, 43, 44, 45, 46)
CELLS = ("82_WM", "6_WM")


def main():
    meta = json.loads((RES / "conf_a5/meta_conf.json").read_text())
    run_sc = np.array(meta["run_scenarios"])
    n_all = len(meta["runs"])
    parts = [dict(np.load(RES / f"conf_a5/fold{k}.npz")) for k in range(5)]
    c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    test_runs = np.unique(c["run_test"])
    M = bootstrap_index(test_runs, run_sc, np.random.default_rng(SEED))
    per_L = {}
    for f in sorted((RES / "conf_loso_a5").glob("*.npz")):
        per_L[f.stem] = (dict(np.load(f)), json.loads((RES / f"conf_loso_a5/{f.stem}.json").read_text())["classes"])
    assert len(per_L) == 11, f"expected 11 left-out scenarios, found {len(per_L)}"

    rep = {"per_seed": {}, "set_sizes": {}}
    for cell in CELLS:
        for s in SEEDS:
            tag = "" if s == 42 else f"s{s}"
            ref = f"MSP{tag}_{cell}"
            names = [ref, f"CONF{tag}_{cell}", f"CONFX{tag}_{cell}"]
            rows, _ = indist_tables(c, names, run_sc, n_all, M, test_runs, ref_arm=ref, same_variant=True)
            lrows = loso_tables(per_L, names, np.random.default_rng(SEED), ref_arm=ref, same_variant=True)
            for arm in names[1:]:
                for v in ("shared", "own"):
                    r = {"indist": {t: {k: rows[(arm, v, t)][k] for k in
                                        ("coverage", "selective_risk", "coverage_minus_ref", "coverage_minus_ref_ci")}
                                    for t in ("0.01", "0.001")},
                         "ref_indist_coverage_0.01": rows[(ref, v, "0.01")]["coverage"],
                         "loso": {k: lrows[(arm, v)][k] for k in ("wrong_share", "ci", "minus_ref", "minus_ref_ci",
                                                                  "in_family", "out_of_family")},
                         "ref_loso_wrong_share": lrows[(ref, v)]["wrong_share"]}
                    r["criterion_a_loso_ci_below_0"] = r["loso"]["minus_ref_ci"][1] < 0
                    r["criterion_b_indist_cost_le_2pp"] = r["indist"]["0.01"]["coverage_minus_ref"] >= -0.02
                    rep["per_seed"][f"{arm.replace(tag, '') if tag else arm}|{v}|s{s}"] = r
            # why CONF abstains (shared, 1 %): eligible windows not diagnosed, by prediction-set size
            arm = f"CONF{tag}_{cell}"
            sz = {}
            for part, src in (("test", c), ("loso", None)):
                if src is None:
                    size = np.concatenate([per_L[L][0][f"{arm}__shared__0.01__size_loso"] for L in sorted(per_L)])
                    dg = np.concatenate([per_L[L][0][f"{arm}__shared__0.01__diag_loso"] for L in sorted(per_L)])
                    el = np.concatenate([per_L[L][0]["elig_loso"] for L in sorted(per_L)])
                else:
                    size, dg, el = src[f"{arm}__shared__0.01__size_test"], src[f"{arm}__shared__0.01__diag_test"], src["elig_test"]
                ab = el.astype(bool) & ~dg.astype(bool)
                sz[part] = {"eligible": int(el.sum()), "abstained": int(ab.sum()),
                            "empty_set": float((size[ab] == 0).mean()) if ab.any() else None,
                            "two_or_more": float((size[ab] >= 2).mean()) if ab.any() else None}
            rep["set_sizes"][f"{cell}|s{s}"] = sz
    verdict = {}
    for arm in ("CONF_82_WM", "CONFX_82_WM"):
        ok = [rep["per_seed"][f"{arm}|shared|s{s}"]["criterion_a_loso_ci_below_0"]
              and rep["per_seed"][f"{arm}|shared|s{s}"]["criterion_b_indist_cost_le_2pp"] for s in SEEDS]
        verdict[arm] = {"passes_per_seed": dict(zip(map(str, SEEDS), ok)),
                        "seed_robust": all(ok)}
    rep["verdict_A13_part1"] = verdict
    (RES / "conf_a5/report.json").write_text(json.dumps(rep, indent=1, default=str))

    for cell in CELLS:
        for v in ("shared", "own"):
            print(f"\ncell {cell}, variant {v}: arm - MSP of the same seed (pp); in distribution at 1 % / 0.1 %, LOSO at 1 %")
            print(f"{'arm':6s} {'seed':>4s} {'MSP cov':>7s} {'cov':>6s} {'d cov 1%':>9s} {'95% CI':>15s} {'d cov 0.1%':>10s} "
                  f"{'MSP loso':>8s} {'loso':>6s} {'d loso':>7s} {'95% CI':>15s} {'a':>2s} {'b':>2s}")
            for base in ("CONF", "CONFX"):
                for s in SEEDS:
                    r = rep["per_seed"][f"{base}_{cell}|{v}|s{s}"]
                    i1, i2, lo = r["indist"]["0.01"], r["indist"]["0.001"], r["loso"]
                    print(f"{base:6s} {s:4d} {r['ref_indist_coverage_0.01']:7.3f} {i1['coverage']:6.3f} "
                          f"{100 * i1['coverage_minus_ref']:+9.1f} [{100 * i1['coverage_minus_ref_ci'][0]:+.1f},"
                          f"{100 * i1['coverage_minus_ref_ci'][1]:+.1f}] {100 * i2['coverage_minus_ref']:+10.1f} "
                          f"{r['ref_loso_wrong_share']:8.3f} {lo['wrong_share']:6.3f} {100 * lo['minus_ref']:+7.1f} "
                          f"[{100 * lo['minus_ref_ci'][0]:+.1f},{100 * lo['minus_ref_ci'][1]:+.1f}] "
                          f"{'y' if r['criterion_a_loso_ci_below_0'] else 'n':>2s} "
                          f"{'y' if r['criterion_b_indist_cost_le_2pp'] else 'n':>2s}")
    print("\nwhy CONF abstains (shared, 1 %): share of abstained eligible windows with an empty set / two or more classes")
    for k, sz in rep["set_sizes"].items():
        print(f"  {k:12s} " + " | ".join(f"{p}: {d['abstained']}/{d['eligible']} abstained, empty {d['empty_set']:.3f}, "
                                          f"2+ {d['two_or_more']:.3f}" for p, d in sz.items()))
    print("\nVERDICT (A13 part 1, 82_WM, shared):", json.dumps(verdict))


if __name__ == "__main__":
    main()
