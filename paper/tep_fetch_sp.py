#!/usr/bin/env python3
"""Fetch the Tennessee Eastman step-profile setpoint-change development runs (PROTOCOL A9, A16).

    uv run python -I paper/tep_fetch_sp.py [--list-only] [--part 0/4]

Reads Mode1/SpVariation/SimulationCompleted/SP*/tRamp_0/SpMagnitude* (excluding SpMagnitude100) from
TEP_Mode1.h5 via paper/tep_remote.py. Ordered by (SP index, numeric magnitude); every 5th run is holdout
and is never fetched. Writes ~/Documents/datasets/tep/runs/SPV_*.npz and paper/splits/tep_sp_subset.json.
"""
from __future__ import annotations

import argparse
import json
import os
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
SPV = "Mode1/SpVariation/SimulationCompleted"
HOLD_EVERY = 5


def sp_sort_key(path: str):
    sp, _, mag = path.split("/")
    return int(sp[2:]), int(re.fullmatch(r"SpMagnitude(\d+)", mag).group(1))


def out_path(run: str) -> pathlib.Path:
    return RUNS / f"SPV_{run.replace('/', '-')}.npz"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--part", default="0/1")
    args = ap.parse_args()
    k_part, n_part = map(int, args.part.split("/"))
    assert 0 <= k_part < n_part

    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rf = RemoteFile("TEP_Mode1.h5", str(DATA / "cache"), block=1 << 18)
    f = h5py.File(rf, "r")

    manifest_p = ROOT / "paper/splits/tep_sp_subset.json"
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text())
    else:
        assert n_part == 1, "build the manifest with a single process first (--list-only)"
        spv = f[SPV]
        ordered = []
        for sp in sorted(spv.keys(), key=lambda s: int(s[2:])):
            if "tRamp_0" in spv[sp]:
                for m in spv[f"{sp}/tRamp_0"].keys():
                    if m != "SpMagnitude100":
                        ordered.append(f"{sp}/tRamp_0/{m}")
        ordered.sort(key=sp_sort_key)
        hold = [r for i, r in enumerate(ordered, 1) if i % HOLD_EVERY == 0]
        dev = [r for r in ordered if r not in hold]
        manifest = {
            "source": "TEP_Mode1.h5 (doi:10.11583/DTU.13385936)",
            "path": SPV, "rule": "PROTOCOL A9 & A16 (tRamp_0 non-100, every 5th holdout)",
            "dev": dev, "holdout": hold,
        }
        manifest_p.write_text(json.dumps(manifest, indent=1))
        print(f"SP manifest written: {len(dev)} dev, {len(hold)} holdout", flush=True)
    if args.list_only:
        return

    hold_set = set(manifest["holdout"])
    for idx, run in enumerate(manifest["dev"]):
        if idx % n_part != k_part:
            continue
        assert run not in hold_set, "holdout SP run requested"
        out = out_path(run)
        if out.exists():
            continue
        grp = f[f"{SPV}/{run}"]
        arrays = {"processdata": grp["processdata"][()]}
        for extra in ("idv_init", "setpoint_init"):
            if extra in grp:
                arrays[extra] = grp[extra][()]
        tmp = out.parent / f"{out.name}.tmp{os.getpid()}"
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **arrays)
        os.replace(tmp, out)
        print(f"[{time.time() - t0:5.0f}s, {rf.fetched / 1e6:6.1f} MB] {run} {arrays['processdata'].shape}", flush=True)
    print(f"part {args.part} done in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
