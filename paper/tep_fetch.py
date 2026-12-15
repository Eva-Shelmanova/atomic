#!/usr/bin/env python3
"""Fetch the Tennessee Eastman development subset (PROTOCOL addendum A9), one run at a time.

    uv run python -I paper/tep_fetch.py

Reads TEP_Mode1.h5 remotely (paper/tep_remote.py). Per fault and magnitude: the 25 completed
runs with the smallest run numbers; the 5th, 10th, ..., 25th are holdout and are never fetched.
Normal operation: SpVariation SP1 / tRamp_0 / SpMagnitude100, same rule.
Order is round-robin over classes, so an interrupted fetch stays balanced.
Writes runs to ~/Documents/datasets/tep/runs/*.npz (outside the repository) and the subset
manifest (names only) to paper/splits/tep_subset.json.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
import time

import h5py
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from tep_remote import RemoteFile  # noqa: E402

DATA = pathlib.Path.home() / "Documents/datasets/tep"
RUNS = DATA / "runs"
N_TAKE, HOLD_EVERY = 25, 5
MAGS = (100, 75, 50, 25)


def run_no(name: str) -> int:
    return int(re.fullmatch(r"Run(\d+)", name).group(1))


def pick(names) -> tuple[list[str], list[str]]:
    ordered = sorted(names, key=run_no)[:N_TAKE]
    hold = [r for i, r in enumerate(ordered, 1) if i % HOLD_EVERY == 0]
    dev = [r for r in ordered if r not in hold]
    return dev, hold


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rf = RemoteFile("TEP_Mode1.h5", str(DATA / "cache"), block=1 << 18)
    f = h5py.File(rf, "r")

    def say(*a):
        print(f"[{time.time() - t0:6.0f}s, {rf.fetched / 1e6:7.1f} MB]", *a, flush=True)

    manifest_p = ROOT / "paper/splits/tep_subset.json"
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text())
    else:
        manifest = {"source": "TEP_Mode1.h5 (doi:10.11583/DTU.13385936)", "rule": "PROTOCOL A9", "groups": {}}
        sf = f["Mode1/SingleFault/SimulationCompleted"]
        for k in range(1, 29):
            for m in MAGS:
                path = f"Mode1/SingleFault/SimulationCompleted/IDV{k}/Mode1_IDVInfo_{k}_{m}"
                if f"IDV{k}" in sf and f"Mode1_IDVInfo_{k}_{m}" in sf[f"IDV{k}"]:
                    dev, hold = pick(list(f[path].keys()))
                    manifest["groups"][f"IDV{k}_{m}"] = {"path": path, "dev": dev, "holdout": hold}
                    say(f"IDV{k} {m}%: {len(dev)} dev, {len(hold)} holdout")
                else:
                    manifest["groups"][f"IDV{k}_{m}"] = {"path": path, "dev": [], "holdout": [], "missing": True}
                    say(f"IDV{k} {m}%: missing")
        npath = "Mode1/SpVariation/SimulationCompleted/SP1/tRamp_0/SpMagnitude100"
        if npath in f:
            dev, hold = pick(list(f[npath].keys()))
            manifest["groups"]["NORMAL"] = {"path": npath, "dev": dev, "holdout": hold}
        else:
            say("normal-operation group not found:", npath, "available:", list(f["Mode1/SpVariation/SimulationCompleted/SP1/tRamp_0"].keys()))
            manifest["groups"]["NORMAL"] = {"path": npath, "dev": [], "holdout": [], "missing": True}
        manifest_p.write_text(json.dumps(manifest, indent=1))
        say("manifest written:", sum(len(g["dev"]) for g in manifest["groups"].values()), "development runs")

    groups = manifest["groups"]
    order = ["NORMAL"] + [g for g in groups if g != "NORMAL"]
    first = True
    for rank in range(N_TAKE - N_TAKE // HOLD_EVERY):  # round-robin: rank 0 of every class, then rank 1, ...
        for g in order:
            info = groups[g]
            if rank >= len(info["dev"]):
                continue
            run = info["dev"][rank]
            assert run not in info["holdout"], "holdout run requested"
            out = RUNS / f"{g}_{run}.npz"
            if out.exists():
                continue
            try:
                grp = f[f"{info['path']}/{run}"]
                arrays = {"processdata": grp["processdata"][()]}
                for extra in ("idv_init", "setpoint_init"):
                    if extra in grp:
                        arrays[extra] = grp[extra][()]
                np.savez_compressed(out, **arrays)
                if first:
                    pd = arrays["processdata"]
                    say(f"first run {g}/{run}: processdata {pd.shape} {pd.dtype}; items {list(grp.keys())}")
                    say("idv_init:", np.asarray(arrays.get("idv_init"))[:3] if "idv_init" in arrays else None)
                    first = False
            except Exception as e:  # keep going; a later pass retries
                say(f"FAILED {g}/{run}: {type(e).__name__}: {str(e)[:120]}")
        say(f"rank {rank + 1} done; files: {len(list(RUNS.glob('*.npz')))}")
    say("ALL DONE")


if __name__ == "__main__":
    main()
