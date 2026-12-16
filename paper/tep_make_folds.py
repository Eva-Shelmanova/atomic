#!/usr/bin/env python3
"""Fix the Tennessee Eastman development folds (PROTOCOL A9, A14) from run names only.

Per fault-magnitude group, in manifest order: the development runs (ascending run number) are dealt
round-robin into 5 folds by rank, starting at an offset drawn from the seed, as `make_folds.py` does for
NPPAD scenarios. Normal-operation runs are not in folds (A10, A11: false-alarm counts only).
Output: paper/splits/tep_folds.json; its SHA-256 is recorded in PROTOCOL A14.
"""
import hashlib
import json
import pathlib
import re

import numpy as np

SEED = 20261215
root = pathlib.Path(__file__).resolve().parents[1]
m = json.loads((root / "paper/splits/tep_subset.json").read_text())
normal = json.loads((root / "paper/splits/tep_normal_distinct.json").read_text())
rng = np.random.default_rng(SEED)
folds = {k: [] for k in range(5)}
groups = [g for g in m["groups"] if g != "NORMAL"]
empty = []
for g in groups:
    dev = m["groups"][g]["dev"]
    if not dev:
        empty.append(g)
        continue
    nums = [int(re.fullmatch(r"Run(\d+)", r).group(1)) for r in dev]
    assert nums == sorted(nums), f"{g}: development runs not in run-number order"
    offset = int(rng.integers(5))
    for j, run in enumerate(dev):
        folds[(j + offset) % 5].append(f"{g}/{run}")
out = {"seed": SEED, "rule": "PROTOCOL A9, A14", "empty_groups": empty,
       "folds": {str(k): sorted(v) for k, v in folds.items()},
       "normal_runs": [f"NORMAL/{r}" for r in normal["distinct"]]}
ids = [r for v in out["folds"].values() for r in v]
assert len(ids) == len(set(ids)) == 2220
holdout = {f"{g}/{r}" for g in groups for r in m["groups"][g]["holdout"]}
assert not set(ids) & holdout
p = root / "paper/splits/tep_folds.json"
p.write_text(json.dumps(out, indent=1, sort_keys=True))
print([len(v) for v in out["folds"].values()], "empty:", empty, "normal:", len(out["normal_runs"]),
      hashlib.sha256(p.read_bytes()).hexdigest())
