#!/usr/bin/env python3
"""Fetch the Tennessee Eastman development subset (PROTOCOL addendum A9), one run at a time.

    uv run python -I paper/tep_fetch.py --list-only --part 0/4   # optional: fill the block cache, parts 0-3 in parallel
    uv run python -I paper/tep_fetch.py --list-only              # build the subset manifest (fast once cached)
    uv run python -I paper/tep_fetch.py --part 0/4               # fetch every 4th run, from the 1st; 1/4 .. 3/4 in parallel

Reads TEP_Mode1.h5 remotely (paper/tep_remote.py). Per fault and magnitude: the 25 completed
runs with the smallest run numbers; the 5th, 10th, ..., 25th are holdout and are never fetched.
Normal operation: SpVariation SP1 / tRamp_0 / SpMagnitude100, same rule.
Order is round-robin over classes, so an interrupted fetch stays balanced.
Writes runs to ~/Documents/datasets/tep/runs/*.npz (outside the repository) and the subset
manifest (names only) to paper/splits/tep_subset.json.
"""
from __future__ import annotations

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
N_TAKE, HOLD_EVERY = 25, 5
MAGS = (100, 75, 50, 25)


def run_no(name: str) -> int:
    return int(re.fullmatch(r"Run(\d+)", name).group(1))


def pick(names) -> tuple[list[str], list[str]]:
    ordered = sorted(names, key=run_no)[:N_TAKE]
    hold = [r for i, r in enumerate(ordered, 1) if i % HOLD_EVERY == 0]
    dev = [r for r in ordered if r not in hold]
    return dev, hold


SPV = "Mode1/SpVariation/SimulationCompleted"


def normal_entry(f) -> dict:
    """PROTOCOL A10: the magnitude-100 setpoint-variation simulations, ordered by SP number then ramp
    time; holdout = every 5th in this order (the ramp-40 one of each SP)."""
    ordered = []
    for sp in sorted(f[SPV].keys(), key=lambda s: int(s[2:])):
        for tr in sorted(f[f"{SPV}/{sp}"].keys(), key=lambda s: int(s.split("_")[1])):
            if "SpMagnitude100" in f[f"{SPV}/{sp}/{tr}"]:
                ordered.append(f"{sp}/{tr}/SpMagnitude100")
    hold = [r for i, r in enumerate(ordered, 1) if i % HOLD_EVERY == 0]
    return {"path": SPV, "dev": [r for r in ordered if r not in hold], "holdout": hold, "rule": "PROTOCOL A10"}


def out_path(group: str, run: str) -> pathlib.Path:
    return RUNS / f"{group}_{run.replace('/', '-')}.npz"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--list-only", action="store_true", help="build the manifest and stop")
    ap.add_argument("--part", default="0/1", help="k/n: fetch only every n-th run of the round-robin order, from the k-th")
    ap.add_argument("--only", default=None, help="fetch only this manifest group (e.g. NORMAL)")
    args = ap.parse_args()
    k_part, n_part = map(int, args.part.split("/"))
    assert 0 <= k_part < n_part

    RUNS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rf = RemoteFile("TEP_Mode1.h5", str(DATA / "cache"), block=1 << 18)
    f = h5py.File(rf, "r")

    def say(*a):
        print(f"[{time.time() - t0:6.0f}s, {rf.fetched / 1e6:7.1f} MB, {rf.requests:5d} req]", *a, flush=True)

    manifest_p = ROOT / "paper/splits/tep_subset.json"
    warm = args.list_only and n_part > 1  # list a share of the groups only, to fill the shared block cache
    if manifest_p.exists():
        manifest = json.loads(manifest_p.read_text())
    else:
        assert args.list_only or n_part == 1, "build the manifest first (--list-only)"
        manifest = {"source": "TEP_Mode1.h5 (doi:10.11583/DTU.13385936)", "rule": "PROTOCOL A9", "groups": {}}
        sf = f["Mode1/SingleFault/SimulationCompleted"]
        for k in range(1, 29):
            for m in MAGS:
                if warm and (4 * (k - 1) + MAGS.index(m)) % n_part != k_part:
                    continue
                path = f"Mode1/SingleFault/SimulationCompleted/IDV{k}/Mode1_IDVInfo_{k}_{m}"
                if f"IDV{k}" in sf and f"Mode1_IDVInfo_{k}_{m}" in sf[f"IDV{k}"]:
                    dev, hold = pick(list(f[path].keys()))
                    manifest["groups"][f"IDV{k}_{m}"] = {"path": path, "dev": dev, "holdout": hold}
                    say(f"IDV{k} {m}%: {len(dev)} dev, {len(hold)} holdout")
                else:
                    manifest["groups"][f"IDV{k}_{m}"] = {"path": path, "dev": [], "holdout": [], "missing": True}
                    say(f"IDV{k} {m}%: missing")
        if warm:
            say(f"cache warm-up part {args.part} done; run --list-only without --part to write the manifest")
            return
        manifest["groups"]["NORMAL"] = normal_entry(f)
        manifest_p.write_text(json.dumps(manifest, indent=1))
        say("manifest written:", sum(len(g["dev"]) for g in manifest["groups"].values()), "development runs")
    if "pending" in manifest["groups"].get("NORMAL", {}):  # manifest written before PROTOCOL A10
        assert n_part == 1, "update the manifest with a single process"
        manifest["groups"]["NORMAL"] = normal_entry(f)
        manifest_p.write_text(json.dumps(manifest, indent=1))
        n = manifest["groups"]["NORMAL"]
        say(f"manifest: normal operation per A10, {len(n['dev'])} development, {len(n['holdout'])} holdout")
    if args.list_only:
        return

    groups = manifest["groups"]
    order = ["NORMAL"] + [g for g in groups if g != "NORMAL"]
    if args.only:
        order = [args.only]
    first = True
    item = -1
    for rank in range(max(len(groups[g]["dev"]) for g in order)):  # round-robin: rank 0 of every class, then rank 1, ...
        for g in order:
            info = groups[g]
            if rank >= len(info["dev"]):
                continue
            item += 1
            if item % n_part != k_part:
                continue
            run = info["dev"][rank]
            assert run not in info["holdout"], "holdout run requested"
            out = out_path(g, run)
            if out.exists():
                continue
            try:
                grp = f[f"{info['path']}/{run}"]
                arrays = {"processdata": grp["processdata"][()]}
                for extra in ("idv_init", "setpoint_init"):
                    if extra in grp:
                        arrays[extra] = grp[extra][()]
                tmp = out.parent / f"{out.name}.tmp{os.getpid()}"
                with open(tmp, "wb") as fh:
                    np.savez_compressed(fh, **arrays)
                os.replace(tmp, out)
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
