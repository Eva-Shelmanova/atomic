#!/usr/bin/env python3
"""Build deterministic 80/20 dev/holdout split manifest for Petrobras 3W v2.0 real offshore wells.

Uses ONLY `git ls-tree --name-only` on the treeless clone at ~/Documents/datasets/3w_repo.
Zero Parquet blobs are downloaded or read when building this manifest.
Holdout files are never checked out until Section 7 freeze.
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

REPO = Path.home() / "Documents" / "datasets" / "3w_repo"
OUT = Path(__file__).resolve().parent / "splits" / "w3_split.json"

TRAIN_CLASSES = [2, 3, 4, 5, 7, 8, 9]
OOD_CLASSES = [1, 6]
NORMAL_CLASS = 0
N_NORMAL_DEV_SUBSET = 100

CLASS_NAMES = {
    0: "NORMAL",
    1: "ABRUPT_INCREASE_OF_BSW",
    2: "SPURIOUS_CLOSURE_OF_DHSV",
    3: "SEVERE_SLUGGING",
    4: "FLOW_INSTABILITY",
    5: "RAPID_PRODUCTIVITY_LOSS",
    6: "QUICK_RESTRICTION_IN_PCK",
    7: "SCALING_IN_PCK",
    8: "HYDRATE_IN_PRODUCTION_LINE",
    9: "HYDRATE_IN_SERVICE_LINE",
}


def main() -> None:
    commit = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    out = subprocess.check_output(
        ["git", "-C", str(REPO), "ls-tree", "-r", "--name-only", "HEAD", "dataset"],
        text=True,
    )

    by_cls: dict[int, list[dict]] = defaultdict(list)
    pat = re.compile(r"^dataset/(\d+)/(WELL-(\d+)_.*\.parquet)$")
    for line in sorted(out.splitlines()):
        m = pat.match(line)
        if not m:
            continue
        cls = int(m.group(1))
        fname = m.group(2)
        well = f"WELL-{m.group(3)}"
        by_cls[cls].append({"path": line, "file": fname, "well": well, "cls": cls})

    dev_fault: list[dict] = []
    holdout_fault: list[dict] = []
    for cls in TRAIN_CLASSES:
        items = sorted(by_cls[cls], key=lambda d: (d["well"], d["file"]))
        dev_c = []
        for idx, it in enumerate(items):
            if idx % 5 == 4:
                holdout_fault.append(it)
            else:
                dev_c.append(it)
        for d_idx, it in enumerate(dev_c):
            it["fold"] = d_idx % 5
            dev_fault.append(it)

    dev_ood: list[dict] = []
    holdout_ood: list[dict] = []
    for cls in OOD_CLASSES:
        items = sorted(by_cls[cls], key=lambda d: (d["well"], d["file"]))
        for idx, it in enumerate(items):
            if idx == len(items) - 1:
                holdout_ood.append(it)
            else:
                dev_ood.append(it)

    norm_items = sorted(by_cls[NORMAL_CLASS], key=lambda d: (d["well"], d["file"]))
    dev_normal_all: list[dict] = []
    holdout_normal: list[dict] = []
    for idx, it in enumerate(norm_items):
        if idx % 5 == 4:
            holdout_normal.append(it)
        else:
            dev_normal_all.append(it)

    # Deterministic stratified-by-well subset of N_NORMAL_DEV_SUBSET dev normal runs
    n_norm = len(dev_normal_all)
    pick_idxs = sorted({round(i * (n_norm - 1) / (N_NORMAL_DEV_SUBSET - 1)) for i in range(N_NORMAL_DEV_SUBSET)})
    assert len(pick_idxs) == N_NORMAL_DEV_SUBSET
    dev_normal_subset = [dev_normal_all[i] for i in pick_idxs]

    payload = {
        "dataset": "Petrobras 3W v2.0.0 (real WELL-*.parquet only)",
        "upstream_commit": commit,
        "train_classes": TRAIN_CLASSES,
        "ood_classes": OOD_CLASSES,
        "class_names": {str(k): v for k, v in CLASS_NAMES.items()},
        "split_rule": (
            "Sorted by (well, filename) within each class. Trainable fault classes {2,3,4,5,7,8,9} "
            "and normal class 0 hold out every 5th instance (idx % 5 == 4); OOD probe classes {1,6} "
            "hold out the last instance per class. Dev fault runs assigned to 5 stratified folds by "
            "dev_idx % 5. 100 dev normal runs sampled uniformly across sorted dev normal runs."
        ),
        "counts": {
            "dev_fault": len(dev_fault),
            "holdout_fault": len(holdout_fault),
            "dev_ood": len(dev_ood),
            "holdout_ood": len(holdout_ood),
            "dev_normal_all": len(dev_normal_all),
            "dev_normal_subset": len(dev_normal_subset),
            "holdout_normal": len(holdout_normal),
            "dev_fault_by_class": {str(c): sum(1 for x in dev_fault if x["cls"] == c) for c in TRAIN_CLASSES},
            "dev_fault_by_fold": {str(f): sum(1 for x in dev_fault if x["fold"] == f) for f in range(5)},
        },
        "dev_fault": dev_fault,
        "holdout_fault": holdout_fault,
        "dev_ood": dev_ood,
        "holdout_ood": holdout_ood,
        "dev_normal_subset": dev_normal_subset,
        "holdout_normal": holdout_normal,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(payload, indent=2) + "\n"
    OUT.write_text(raw)
    sha = hashlib.sha256(raw.encode()).hexdigest()[:16]
    print(f"wrote {OUT} (sha256[:16]={sha})")
    print(json.dumps(payload["counts"], indent=2))
    print("dev normal subset wells:", dict(sorted(Counter(x["well"] for x in dev_normal_subset).items())))


if __name__ == "__main__":
    main()
