#!/usr/bin/env python3
"""Experiment S: does any arm use the SLBIC/1-25 initial-state offset as a shortcut? (PROTOCOL addendum A7)

    uv run python paper/exp_shortcut.py            # run all 5 folds (A5 data)
    uv run python paper/exp_shortcut.py --report   # tables

Counterfactual, evaluation-only copies of test runs:
  add    : test runs of the ten other scenarios, shifted by +delta at every time step
  remove : SLBIC/1-25 test runs, shifted by -delta
delta = initial state of SLBIC/1-25 minus the common initial state. Fitting and tuning are the
experiment 0 (A5) folds, unchanged; the original test outputs are asserted equal to exp0_a5.
Writes paper/results/shortcut/.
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
import exp0  # noqa: E402

OUT = ROOT / "paper/results/shortcut"
CONTROL = ROOT / "paper/results/exp0_a5"
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]
TGT = "0.01"


def slbic_low(d: exp0.Data) -> list[str]:
    labels = json.loads((d.ds.directory / "labels.json").read_text())
    dev = [r for v in d.folds.values() for r in v]
    return [r for r in dev if d.scenario[r] == "SLBIC" and int(labels[r]["source_file"].split("/")[1][:-4]) <= 25]


class CFData(exp0.Data):
    """exp0.Data plus evaluation-only counterfactual copies 'cf+:<run>' and 'cf-:<run>'."""

    def __init__(self, exclude):
        self._cf: dict[str, tuple[str, int]] = {}
        self._delta = None
        super().__init__(exclude)

    def raw(self, run_id: str):
        if run_id in self._cf:
            orig, sign = self._cf[run_id]
            t, x = super().raw(orig)
            return t, (x.astype(np.float64) + sign * self._delta).astype(x.dtype)
        return super().raw(run_id)

    def _load(self):
        dev = [r for v in self.folds.values() for r in v]
        low = set(slbic_low(self))
        assert len(low) == 20, f"expected 20 SLBIC/1-25 development runs, found {len(low)}"
        x0 = {r: super(CFData, self).raw(r)[1][0].astype(np.float64) for r in dev}
        common = [r for r in dev if r not in low]
        ref = x0[common[0]]
        assert all(np.array_equal(x0[r], ref) for r in common), "other runs do not share one initial state"
        alt = x0[sorted(low)[0]]
        assert all(np.array_equal(x0[r], alt) for r in low), "SLBIC/1-25 do not share one initial state"
        self._delta = alt - ref
        self.delta_channels = [c for c, v in zip(self.channels, self._delta) if v != 0]
        for r in dev:
            if r in low:
                self._cf[f"cf-:{r}"] = (r, -1)
            elif self.scenario[r] != "SLBIC":
                self._cf[f"cf+:{r}"] = (r, +1)
        for c, (o, _) in self._cf.items():
            self.scenario[c] = self.scenario[o]
        self.runs = dev + list(self._cf) + self.probe_runs
        super()._load()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    d = CFData(exp0.exclude_a5())
    low = set(slbic_low(d))
    (OUT / "meta.json").write_text(json.dumps({"data": "a5", **exp0.provenance(d, "paper/exp_shortcut.py"),
                                               "delta_channels": d.delta_channels,
                                               "delta": dict(zip(d.channels, d._delta.tolist()))}, indent=1))
    for k in range(5):
        t0 = time.time()
        test = d.folds[k]
        tune = d.folds[(k + 1) % 5]
        fit = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
        add = [f"cf+:{r}" for r in test if f"cf+:{r}" in d._cf]
        rem = [f"cf-:{r}" for r in test if r in low]
        out, meta = exp0.fit_score(d, fit, tune, {"test": test, "add": add, "rem": rem}, d.classes,
                                   check=False, tag=f"shortcut fold {k}")
        ref = dict(np.load(CONTROL / f"fold{k}.npz"))
        for arm in ARMS:  # correctness: original test outputs equal experiment 0 (A5)
            assert np.array_equal(out[f"{arm}__{TGT}__diag_test"], ref[f"{arm}__{TGT}__diag_test"]), arm
            key = f"{arm}__pred_test" if arm.startswith("GBM") else f"{arm}__{TGT}__pred_test"
            assert np.array_equal(out[key], ref[key]), arm
        np.savez_compressed(OUT / f"fold{k}.npz", **out)
        (OUT / f"fold{k}.json").write_text(json.dumps({"fold": k, **meta, "runs": d.runs}, indent=1, default=str))
        print(f"shortcut fold {k} done in {time.time() - t0:.0f} s (originals equal exp0_a5)", flush=True)


def report():
    from sklearn.metrics import roc_auc_score
    meta = json.loads((OUT / "meta.json").read_text())
    folds = [(dict(np.load(OUT / f"fold{k}.npz")), json.loads((OUT / f"fold{k}.json").read_text())) for k in range(5)]
    classes = folds[0][1]["classes"]
    sl = classes.index("SLBIC")
    res = {"delta_channels": meta["delta_channels"], "arms": {}}

    def keyed(z, m, part):
        """window keys (original run id, position in run) for a part"""
        runs = np.array(m["runs"])[z[f"run_{part}"]]
        orig = np.array([r[4:] if r[:4] in ("cf+:", "cf-:") else r for r in runs])  # run ids are hex: match the full prefix
        pos = np.zeros(len(runs), int)
        for r in np.unique(runs):
            i = np.where(runs == r)[0]
            pos[i] = np.arange(len(i))
        return orig, pos

    for arm in ARMS:
        acc = {k: [] for k in ("o_sl", "a_sl", "chg", "o_new", "a_new", "r_cov_o", "r_cov_s", "r_ok_o", "r_ok_s",
                               "r_new_o", "r_new_s", "n_add", "n_rem")}
        for z, m in folds:
            key = (lambda p: f"{arm}__pred_{p}") if arm.startswith("GBM") else (lambda p: f"{arm}__{TGT}__pred_{p}")
            dg = {p: z[f"{arm}__{TGT}__diag_{p}"].astype(bool) for p in ("test", "add", "rem")}
            pr = {p: z[key(p)] for p in ("test", "add", "rem")}
            new = {p: z[f"anomaly_{p}"] & z[f"novel_{p}"] for p in ("test", "add", "rem")}
            o_runs, o_pos = keyed(z, m, "test")
            idx = {(r, q): i for i, (r, q) in enumerate(zip(o_runs, o_pos))}
            for part in ("add", "rem"):
                r_, q_ = keyed(z, m, part)
                j = np.array([idx[(r, q)] for r, q in zip(r_, q_)])  # matching original window
                if part == "add":
                    acc["n_add"].append(len(j))
                    acc["o_sl"].append((dg["test"][j] & (pr["test"][j] == sl)).sum())
                    acc["a_sl"].append((dg["add"] & (pr["add"] == sl)).sum())
                    acc["chg"].append(((dg["add"] != dg["test"][j]) | (dg["add"] & (pr["add"] != pr["test"][j]))).sum())
                    acc["o_new"].append(new["test"][j].sum())
                    acc["a_new"].append(new["add"].sum())
                else:
                    acc["n_rem"].append(len(j))
                    acc["r_cov_o"].append(dg["test"][j].sum())
                    acc["r_cov_s"].append(dg["rem"].sum())
                    acc["r_ok_o"].append((dg["test"][j] & (pr["test"][j] == sl)).sum())
                    acc["r_ok_s"].append((dg["rem"] & (pr["rem"] == sl)).sum())
                    acc["r_new_o"].append(new["test"][j].sum())
                    acc["r_new_s"].append(new["rem"].sum())
        s = {k: float(np.sum(v)) for k, v in acc.items()}
        na, nr = s["n_add"], s["n_rem"]
        res["arms"][arm] = {
            "add_windows": int(na), "add_diag_SLBIC_original": s["o_sl"] / na, "add_diag_SLBIC_shifted": s["a_sl"] / na,
            "add_changed": s["chg"] / na, "add_new_original": s["o_new"] / na, "add_new_shifted": s["a_new"] / na,
            "rem_windows": int(nr), "rem_coverage_original": s["r_cov_o"] / nr, "rem_coverage_shifted": s["r_cov_s"] / nr,
            "rem_correct_original": s["r_ok_o"] / nr, "rem_correct_shifted": s["r_ok_s"] / nr,
            "rem_new_original": s["r_new_o"] / nr, "rem_new_shifted": s["r_new_s"] / nr}

    # data level: separability of SLBIC/1-25 windows by one channel's window mean
    d = exp0.Data(exp0.exclude_a5())
    low = set(slbic_low(d))
    dev = [r for v in d.folds.values() for r in v]
    mk = d.win_mask(dev)
    is_low = np.isin(d.wrun[mk], [d.run_index[r] for r in low])
    au = {}
    for c in meta["delta_channels"]:
        x = d.gen7[mk][:, d.channels.index(c), 2]
        a = roc_auc_score(is_low, x)
        au[c] = float(max(a, 1 - a))
    res["single_channel_auroc"] = dict(sorted(au.items(), key=lambda kv: -kv[1]))
    (OUT / "report.json").write_text(json.dumps(res, indent=1))

    print("Counterfactual ADD: other scenarios' test runs shifted to the SLBIC/1-25 initial state (1 % point)")
    print(f"{'arm':10s} {'SLBIC dx orig':>13s} {'shifted':>8s} {'changed':>8s} {'new orig':>8s} {'shifted':>8s}")
    for arm, r in res["arms"].items():
        print(f"{arm:10s} {r['add_diag_SLBIC_original']:13.4f} {r['add_diag_SLBIC_shifted']:8.4f} "
              f"{r['add_changed']:8.4f} {r['add_new_original']:8.4f} {r['add_new_shifted']:8.4f}")
    print("\nCounterfactual REMOVE: SLBIC/1-25 test runs shifted to the common initial state")
    print(f"{'arm':10s} {'coverage o':>10s} {'s':>6s} {'correct o':>9s} {'s':>6s} {'new o':>6s} {'s':>6s}")
    for arm, r in res["arms"].items():
        print(f"{arm:10s} {r['rem_coverage_original']:10.3f} {r['rem_coverage_shifted']:6.3f} "
              f"{r['rem_correct_original']:9.3f} {r['rem_correct_shifted']:6.3f} "
              f"{r['rem_new_original']:6.3f} {r['rem_new_shifted']:6.3f}")
    print(f"\nwindows: add {res['arms']['T']['add_windows']}, remove {res['arms']['T']['rem_windows']}")
    print("single-channel AUROC, SLBIC/1-25 windows vs all other development windows (window mean):")
    print("  " + ", ".join(f"{c} {v:.3f}" for c, v in list(res["single_channel_auroc"].items())[:10]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true")
    report() if ap.parse_args().report else run()
