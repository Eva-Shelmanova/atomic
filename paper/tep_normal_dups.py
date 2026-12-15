#!/usr/bin/env python3
"""PROTOCOL A10: duplicate check of the Tennessee Eastman normal-operation development runs.

    uv run python -I paper/tep_normal_dups.py

Hashes `processdata` of each development normal run (values used only for equality), in manifest
order (SP number, then ramp time). Identical simulations collapse to the first in this order.
Writes paper/splits/tep_normal_distinct.json. Holdout normal runs are not touched (hashed at section 7).
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "paper"))
from tep_fetch import out_path  # noqa: E402


def main():
    groups = json.loads((ROOT / "paper/splits/tep_subset.json").read_text())["groups"]
    normal = groups["NORMAL"]
    assert normal.get("rule") == "PROTOCOL A10", "manifest predates A10"
    first_of: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    for run in normal["dev"]:
        assert run not in normal["holdout"]
        p = out_path("NORMAL", run)
        if not p.exists():
            sys.exit(f"missing {p.name}: fetch with tep_fetch.py --only NORMAL first")
        pd = np.load(p)["processdata"]
        h = hashlib.blake2b(np.ascontiguousarray(pd).tobytes() + str(pd.shape).encode(), digest_size=16).hexdigest()
        first_of.setdefault(h, run)
        members.setdefault(first_of[h], []).append(run)
    distinct = [r for r in normal["dev"] if r in members]
    out = {"rule": "PROTOCOL A10", "n_development": len(normal["dev"]), "n_distinct": len(distinct),
           "distinct": distinct, "collapsed": {k: v[1:] for k, v in members.items() if len(v) > 1},
           "use_for_fitting": len(distinct) >= 5}
    (ROOT / "paper/splits/tep_normal_distinct.json").write_text(json.dumps(out, indent=1))
    print(f"{len(normal['dev'])} development normal runs, {len(distinct)} distinct; "
          f"used for fitting: {out['use_for_fitting']}")


if __name__ == "__main__":
    main()
