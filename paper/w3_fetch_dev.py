#!/usr/bin/env python3
"""Checkout ONLY the 523 pre-registered development real WELL-*.parquet files from ~/Documents/datasets/3w_repo
and cache downsampled 1 Hz -> compact per-run float32 arrays at ~/Documents/datasets/3w_dev_cache.npz.

HARD GUARD: asserts zero holdout paths are checked out or present on disk.
Run via: `uv run --no-sync --with pyarrow python -I paper/w3_fetch_dev.py`
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = Path.home() / "Documents" / "datasets" / "3w_repo"
SPLIT_PATH = Path(__file__).resolve().parent / "splits" / "w3_split.json"
CACHE_PATH = Path.home() / "Documents" / "datasets" / "3w_dev_cache.npz"

# Exact 27 process sensor columns from dataset/dataset.ini (excluding timestamp, class, state)
SENSOR_COLS = [
    "ABER-CKGL", "ABER-CKP",
    "ESTADO-DHSV", "ESTADO-M1", "ESTADO-M2", "ESTADO-PXO",
    "ESTADO-SDV-GL", "ESTADO-SDV-P", "ESTADO-W1", "ESTADO-W2", "ESTADO-XO",
    "P-ANULAR", "P-JUS-BS", "P-JUS-CKGL", "P-JUS-CKP",
    "P-MON-CKGL", "P-MON-CKP", "P-MON-SDV-P", "P-PDG", "PT-P", "P-TPT",
    "QBS", "QGL",
    "T-JUS-CKP", "T-MON-CKP", "T-PDG", "T-TPT",
]

# Downsample 1 Hz -> 5 s bins (mean of 5 samples, ignoring NaN) so memory & windowing stay fast
# while preserving fine transient dynamics. 60 s window = 12 steps, 30 s stride = 6 steps
# (matching NPPAD's exact 12-step window, stride 6!).
BIN_SEC = 5
MAX_PRE_STEPS = 120   # up to 10 min of pre-onset normal prefix immediately before onset
MAX_POST_STEPS = 500  # up to ~41.7 min after onset (~80 fault windows at len=12, stride=6)
MAX_NORM_STEPS = 300  # up to 25 min per normal-operation run (~49 windows)


def downsample_5s(X: np.ndarray, cls_arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Causal 5-second non-overlapping block average for sensors and last valid label per block."""
    n = len(cls_arr)
    nb = n // BIN_SEC
    if nb == 0:
        return np.empty((0, X.shape[1]), np.float32), np.empty((0,), np.float32)
    X_trim = X[: nb * BIN_SEC].reshape(nb, BIN_SEC, X.shape[1]).astype(np.float64)
    # Treat unphysical overflow sentinels (|x| > 1e30) as missing NaN
    X_trim = np.where(np.isfinite(X_trim) & (np.abs(X_trim) <= 1e30), X_trim, np.nan)
    valid_cnt = np.sum(np.isfinite(X_trim), axis=1)
    X_sum = np.nansum(X_trim, axis=1)
    X_ds = np.where(valid_cnt > 0, X_sum / np.maximum(valid_cnt, 1), np.nan).astype(np.float32)

    c_trim = cls_arr[: nb * BIN_SEC].reshape(nb, BIN_SEC)
    # A 5s block is faulted if ANY sample in the block has fault label (> 0); normal if finite 0; else NaN
    has_fault = np.any(np.isfinite(c_trim) & (c_trim > 0), axis=1)
    has_zero = np.any(np.isfinite(c_trim) & (c_trim == 0), axis=1)
    c_ds = np.full(nb, np.nan, np.float32)
    c_ds[has_zero] = 0.0
    # Use the actual fault label present in the block (transient 100+k or steady k)
    for i in np.where(has_fault)[0]:
        vals = c_trim[i][np.isfinite(c_trim[i]) & (c_trim[i] > 0)]
        c_ds[i] = float(vals[-1])
    return X_ds, c_ds


def read_run(fpath: Path, expected_cls: int, is_normal: bool) -> dict | None:
    tbl = pq.read_table(fpath, columns=SENSOR_COLS + ["class"])
    n = tbl.num_rows
    if n < BIN_SEC * 12:
        return None
    X = np.empty((n, len(SENSOR_COLS)), np.float64)
    for j, col in enumerate(SENSOR_COLS):
        X[:, j] = tbl[col].to_numpy(zero_copy_only=False).astype(np.float64)
    c_raw = tbl["class"].to_numpy(zero_copy_only=False).astype(np.float32)

    X_ds, c_ds = downsample_5s(X, c_raw)
    if len(c_ds) < 12:
        return None

    if is_normal:
        # Keep only labeled normal rows (class == 0)
        ok = np.isfinite(c_ds) & (c_ds == 0)
        X_ds = X_ds[ok][:MAX_NORM_STEPS]
        c_ds = c_ds[ok][:MAX_NORM_STEPS]
        if len(c_ds) < 12:
            return None
        return {"X": X_ds, "c": c_ds, "onset": -1, "pre_len": len(c_ds), "post_len": 0}

    # Fault run: true onset = first 5s step with class in {expected_cls, 100 + expected_cls}
    is_f = np.isfinite(c_ds) & ((c_ds == expected_cls) | (c_ds == 100 + expected_cls))
    f_idx = np.where(is_f)[0]
    if len(f_idx) < 12:
        return None
    onset_raw = int(f_idx[0])

    # Pre-onset normal segment immediately preceding onset_raw (keep last MAX_PRE_STEPS normal steps)
    pre_start = max(0, onset_raw - MAX_PRE_STEPS)
    pre_mask = np.isfinite(c_ds[pre_start:onset_raw]) & (c_ds[pre_start:onset_raw] == 0)
    # Keep contiguous normal prefix ending at onset_raw (or all normal steps before onset)
    pre_X = X_ds[pre_start:onset_raw][pre_mask]
    pre_c = c_ds[pre_start:onset_raw][pre_mask]

    # Post-onset segment starting at onset_raw, keeping labeled fault/transient steps up to MAX_POST_STEPS
    post_slice_X = X_ds[onset_raw:]
    post_slice_c = c_ds[onset_raw:]
    post_ok = np.isfinite(post_slice_c) & ((post_slice_c == expected_cls) | (post_slice_c == 100 + expected_cls))
    post_X = post_slice_X[post_ok][:MAX_POST_STEPS]
    post_c = post_slice_c[post_ok][:MAX_POST_STEPS]
    if len(post_c) < 12:
        return None

    X_cat = np.concatenate([pre_X, post_X], axis=0) if len(pre_X) > 0 else post_X
    c_cat = np.concatenate([pre_c, post_c], axis=0) if len(pre_c) > 0 else post_c
    return {
        "X": X_cat.astype(np.float32),
        "c": c_cat.astype(np.float32),
        "onset": int(len(pre_X)),
        "pre_len": int(len(pre_X)),
        "post_len": int(len(post_X)),
    }


def main() -> None:
    t0 = time.time()
    split = json.loads(SPLIT_PATH.read_text())
    split_sha = hashlib.sha256(SPLIT_PATH.read_bytes()).hexdigest()[:16]

    holdout_paths = {
        x["path"]
        for k in ("holdout_fault", "holdout_ood", "holdout_normal")
        for x in split[k]
    }
    dev_entries = (
        [(x, "fault") for x in split["dev_fault"]]
        + [(x, "ood") for x in split["dev_ood"]]
        + [(x, "normal") for x in split["dev_normal_subset"]]
    )
    dev_paths = [x["path"] for x, _ in dev_entries]
    assert not (set(dev_paths) & holdout_paths), "LEAK: dev intersects holdout!"

    # Checkout ONLY development files in batches of 50 with retry and gc.auto=0
    missing = [p for p in dev_paths if (not (REPO / p).exists()) or ((REPO / p).stat().st_size == 0)]
    if missing:
        print(f"Checking out {len(missing)} dev Parquet files from 3w_repo...", flush=True)
        for i in range(0, len(missing), 50):
            batch = missing[i : i + 50]
            for attempt in range(4):
                try:
                    subprocess.check_call(
                        ["git", "-c", "gc.auto=0", "-C", str(REPO), "checkout", "HEAD", "--"] + batch
                    )
                    break
                except subprocess.CalledProcessError:
                    if attempt == 3:
                        raise
                    time.sleep(3 * (attempt + 1))
            print(f"  checked out {min(i + 50, len(missing))}/{len(missing)} ({time.time()-t0:.0f}s)", flush=True)

    # HARD GUARD: confirm ZERO holdout files exist on disk
    present_holdout = [p for p in holdout_paths if (REPO / p).exists()]
    assert not present_holdout, f"HOLDOUT GUARD VIOLATED: {len(present_holdout)} holdout files present!"

    arrays = {}
    meta_runs = []
    skipped = 0
    for idx, (entry, kind) in enumerate(dev_entries):
        fpath = REPO / entry["path"]
        res = read_run(fpath, expected_cls=entry["cls"], is_normal=(kind == "normal"))
        if res is None:
            skipped += 1
            continue
        rid = len(meta_runs)
        arrays[f"X_{rid}"] = res["X"]
        arrays[f"c_{rid}"] = res["c"]
        meta_runs.append({
            "rid": rid,
            "kind": kind,
            "path": entry["path"],
            "file": entry["file"],
            "well": entry["well"],
            "cls": entry["cls"],
            "fold": entry.get("fold", -1),
            "onset": res["onset"],
            "pre_len": res["pre_len"],
            "post_len": res["post_len"],
        })

    arrays["meta_json"] = np.array(json.dumps({
        "split_sha": split_sha,
        "sensor_cols": SENSOR_COLS,
        "bin_sec": BIN_SEC,
        "max_pre_steps": MAX_PRE_STEPS,
        "max_post_steps": MAX_POST_STEPS,
        "max_norm_steps": MAX_NORM_STEPS,
        "skipped": skipped,
        "runs": meta_runs,
    }))
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **arrays)

    # Print structural summary (counts only, zero model/eval inspection)
    n_f = sum(1 for r in meta_runs if r["kind"] == "fault")
    n_f_pre = sum(1 for r in meta_runs if r["kind"] == "fault" and r["pre_len"] >= 18)
    n_ood = sum(1 for r in meta_runs if r["kind"] == "ood")
    n_norm = sum(1 for r in meta_runs if r["kind"] == "normal")
    print(f"Cached {len(meta_runs)} dev runs (skipped={skipped}) to {CACHE_PATH} in {time.time()-t0:.1f}s")
    print(f"  fault={n_f} (with >=90s pre-onset normal prefix: {n_f_pre}), ood={n_ood}, normal={n_norm}")


if __name__ == "__main__":
    main()
