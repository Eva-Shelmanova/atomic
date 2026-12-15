#!/usr/bin/env python3
"""Guard 6 aid: trace one development run from the original CSV to the experiment 0 outcome.

    uv run python paper/walkthrough.py [--file LOCA/51.csv] [--window 5]

Every step is recomputed here with plain code (csv module, explicit formulas) and compared
with what paper/exp0.py used. Writes paper/results/walkthrough.md. Reads one development run;
refuses holdout runs.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "paper"))
import exp0  # noqa: E402

RAW_CSV = pathlib.Path("/Users/evashelmanova/Documents/atomic/NPPAD/raw/Operation_csv_data")
ARMS = ["GBM_6_W", "GBM_6_WM", "GBM_82_W", "GBM_82_WM", "GV_6_W", "GV_6_WM", "GV_82_W", "GV_82_WM", "T"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default="LOCA/51.csv")
    ap.add_argument("--window", type=int, default=5)
    a = ap.parse_args()
    md: list[str] = []
    say = md.append

    d = exp0.Data()
    labels = json.loads((d.ds.directory / "labels.json").read_text())
    run = next(r for r, v in labels.items() if v["source_file"] == a.file)
    info = labels[run]
    assert run not in d.holdout, "this run is in the holdout; pick another"
    k = next(f for f, runs in d.folds.items() if run in runs)
    tune = d.folds[(k + 1) % 5]
    fit = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]

    say(f"# Walkthrough: `{a.file}`, window {a.window}\n")
    say("## 1. Split\n")
    say(f"- run id `{run}`, scenario **{info['scenario']}**, severity {info['severity']:g}, "
        f"simulator malfunction code {info['malfunction']}")
    say(f"- test fold **{k}**; tuning fold {(k + 1) % 5}; fitting folds "
        f"{[j for j in range(5) if j not in (k, (k + 1) % 5)]}")
    say(f"- in test fold: {run in d.folds[k]}; in tuning runs: {run in tune}; in fitting runs: {run in fit}; "
        f"in holdout: {run in d.holdout}\n")
    assert run not in tune and run not in fit

    # 2. original CSV, read independently of atomic/diagnostics/nppad.py
    with (RAW_CSV / a.file).open(newline="") as fh:
        rows = list(csv.reader(fh))
    header, body = rows[0], [r for r in rows[1:] if r]
    arr = np.array(body, dtype=np.float64)
    arr = arr[np.argsort(arr[:, header.index("TIME")], kind="stable")]
    time_csv = arr[:, header.index("TIME")]
    time_p, raw_p = d.ds.run_raw(run)
    raw_csv = arr[:, [header.index(c) for c in d.channels]]
    dt = float(np.abs(time_csv - time_p).max())
    dv = float(np.abs(raw_csv - raw_p.astype(np.float64)).max())
    rel = float((np.abs(raw_csv - raw_p) / np.maximum(np.abs(raw_csv), 1e-9)).max())
    A = list(d.cfg.allowed_channels)
    say("## 2. Original CSV vs processed data\n")
    say(f"- CSV `{RAW_CSV / a.file}`: {len(body)} rows, {len(header)} columns; "
        f"processed run: {len(time_p)} rows, {len(d.channels)} channels")
    say(f"- max |time difference| = {dt:g} s; max |value difference| = {dv:.3g} "
        f"(largest relative {rel:.1e}: processed data are stored as float32)\n")
    say("First three rows, the six generator parameters:\n")
    say("| TIME | " + " | ".join(A) + " |")
    say("|---" * (len(A) + 1) + "|")
    for i in range(3):
        say(f"| {time_csv[i]:g} | " + " | ".join(f"{arr[i, header.index(c)]:.4f}" for c in A) + " |")
    assert dt == 0 and rel < 1e-6

    # 3. the window
    w = a.window
    s0, e0 = w * exp0.STRIDE, w * exp0.STRIDE + exp0.L - 1
    say(f"\n## 3. Window {w}: rows {s0}-{e0}, t = {time_csv[s0]:g}-{time_csv[e0]:g} s\n")
    say("The decision for this window may only use rows 0 to " f"{e0} (t <= {time_csv[e0]:g} s).\n")

    # 4. normalisation of this fold (fitted on fitting runs only)
    m, s, const = d.normalisation(fit)
    iP = d.channels.index("P")
    say("## 4. Normalisation (fitted on this fold's fitting runs only)\n")
    say(f"- primary pressure P: mean {m[iP]:.4f}, std {s[iP]:.4f} over {len(fit)} fitting runs")
    say(f"- constant (dropped) channels in this fold: {[c for c, f in zip(d.channels, const) if f]}\n")

    # 5. window features by hand, channel P
    v = raw_csv[s0:e0 + 1, iP]
    z = (v - m[iP]) / s[iP]
    t = np.arange(len(z), dtype=float)
    tc = t - t.mean()
    hand = {"first": z[0], "last": z[-1], "mean": z.mean(), "std": np.sqrt(((z - z.mean()) ** 2).mean()),
            "min": z.min(), "max": z.max(), "slope": (tc * (z - z.mean())).sum() / (tc ** 2).sum()}
    gidx = np.where(d.wrun == d.run_index[run])[0][w]
    mask = np.zeros(len(d.wrun), dtype=bool)
    mask[gidx] = True
    used = exp0.z_gen7(d, m, s, np.array([iP]), mask)[0]
    say("## 5. Window features, channel P (by hand vs experiment)\n")
    say("| feature | by hand | experiment |")
    say("|---|---|---|")
    for j, f in enumerate(exp0.GEN7):
        say(f"| {f} | {hand[f]:.6f} | {used[j]:.6f} |")
        assert abs(hand[f] - used[j]) < 1e-6 * max(1, abs(hand[f]))

    # 6. event memory by hand
    t_end = time_csv[e0]
    say("\n## 6. Event memory, channel P (by hand vs experiment)\n")
    say(f"Onset = start of record (t = {time_csv[0]:g} s). Memory = change of P at 30, 60, 120 s after onset, "
        f"usable only if that moment is <= t_end = {t_end:g} s.\n")
    used_on = exp0.z_onset(d, s, np.array([iP]), mask)[0]
    say("| offset | known at t_end? | by hand (in std units) | experiment |")
    say("|---|---|---|---|")
    for j, off in enumerate((30, 60, 120)):
        known = time_csv[0] + off <= min(t_end, time_csv[0] + 120)
        hv = (raw_csv[off // 10, iP] - raw_csv[0, iP]) / s[iP] if known else float("nan")
        say(f"| {off} s | {known} | {hv:.6f} | {used_on[j]:.6f} |")
        assert (np.isnan(hv) and np.isnan(used_on[j])) or abs(hv - used_on[j]) < 1e-9 * max(1, abs(hv))

    # 7. outcomes recorded by experiment 0 for this window
    f = np.load(ROOT / f"paper/results/exp0/fold{k}.npz")
    tmask = d.win_mask(d.folds[k])
    pos = int(np.where(np.where(tmask)[0] == gidx)[0][0])
    assert f["run_test"][pos] == d.run_index[run]
    truth = d.classes[int(f["y_test"][pos])]
    say("\n## 7. What experiment 0 decided for this window (as-published data, risk <= 1 % operating point)\n")
    say(f"- deviation gate: {'event' if f['anomaly_test'][pos] else 'no event'}; "
        f"novelty check: {'NEW' if f['novel_test'][pos] else 'familiar'}; truth: **{truth}**\n")
    say("| arm | diagnosis given | diagnosed scenario | correct |")
    say("|---|---|---|---|")
    for arm in ARMS:
        dg = bool(f[f"{arm}__0.01__diag_test"][pos])
        key = f"{arm}__pred_test" if arm.startswith("GBM") else f"{arm}__0.01__pred_test"
        pr = d.classes[int(f[key][pos])]
        say(f"| {arm} | {'yes' if dg else 'no (abstains)'} | {pr if dg else '-'} | "
            f"{('yes' if pr == truth else 'NO') if dg else '-'} |")

    say("\n## 8. Code to read\n")
    src = (ROOT / "paper/exp0.py").read_text().splitlines()
    start = next(i for i, x in enumerate(src) if x.startswith("def run_fold")) + 1
    end = next(i for i, x in enumerate(src) if x.startswith("def main")) - 1
    say("- `paper/make_folds.py` (whole file): how runs are assigned to holdout and folds")
    say(f"- `paper/exp0.py` lines {start}-{end} (`run_fold`): what is fitted on which runs")
    say("- this file's checks: steps 2, 5 and 6 assert that the experiment used exactly these values")
    out = ROOT / "paper/results/walkthrough.md"
    out.write_text("\n".join(md) + "\n")
    print(f"written {out}")


if __name__ == "__main__":
    main()
