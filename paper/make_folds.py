"""Fix the paper's run-level splits before any experiment is run.

Holdout: 20 % of runs per scenario, stratified by scenario and by severity rank
(every 5th run in severity order, random phase), so the holdout covers the full
severity range. The rest is assigned to 5 grouped folds the same way.
Output: paper/splits/folds.json and its SHA-256, recorded in PROTOCOL.md.
"""
import hashlib, json, pathlib
import numpy as np

SEED = 20261215
TRAINABLE = ["FLB", "LLB", "LOCA", "LOCAC", "LR", "RI", "RW", "SGATR", "SGBTR", "SLBIC", "SLBOC"]
root = pathlib.Path(__file__).resolve().parents[1]
labels = json.loads((root / "data/processed/nppad/labels.json").read_text())
rng = np.random.default_rng(SEED)

holdout, folds = [], {k: [] for k in range(5)}
for sc in TRAINABLE:
    runs = sorted((r for r in labels.values() if r["scenario"] == sc), key=lambda r: abs(r["severity"]))
    ids = [r["run_id"] for r in runs]
    phase = int(rng.integers(5))
    ho = set(ids[phase::5])
    holdout += sorted(ho)
    rest = [i for i in ids if i not in ho]          # still in severity order
    offset = int(rng.integers(5))
    for j, rid in enumerate(rest):                   # round-robin over severity rank
        folds[(j + offset) % 5].append(rid)

out = {"seed": SEED, "scenarios": TRAINABLE, "holdout": sorted(holdout),
       "folds": {str(k): sorted(v) for k, v in folds.items()}}
all_ids = out["holdout"] + [i for v in out["folds"].values() for i in v]
assert len(all_ids) == len(set(all_ids)), "a run appears in two splits"
assert set(all_ids) == {r["run_id"] for r in labels.values() if r["scenario"] in TRAINABLE}
p = root / "paper/splits/folds.json"
p.write_text(json.dumps(out, indent=1, sort_keys=True))
print(len(out["holdout"]), [len(v) for v in out["folds"].values()],
      hashlib.sha256(p.read_bytes()).hexdigest())
