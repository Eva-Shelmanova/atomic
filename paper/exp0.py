#!/usr/bin/env python3
"""Experiment 0: where does the gain come from (PROTOCOL.md section 3 + addendum A1).

    uv run python paper/exp0.py [--folds 0 1 2 3 4]

Per test fold: fit everything on the fitting runs, tune on the tuning runs, score the
test fold and the probe runs. Writes per-window outputs to paper/results/exp0/.
The frozen `atomic/` code is imported read-only; the holdout runs are never read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atomic.contracts.hypothesis import VerdictStatus  # noqa: E402
from atomic.diagnostics.channels import default_registry  # noqa: E402
from atomic.diagnostics.config import default_config  # noqa: E402
from atomic.diagnostics.generator import fit_temperature, make_model, softmax_temperature  # noqa: E402
from atomic.diagnostics.hypothesis_verifier import HypothesisVerifier  # noqa: E402
from atomic.diagnostics.novelty import fit_novelty  # noqa: E402
from atomic.diagnostics.nppad import NPPADDataset  # noqa: E402
from atomic.diagnostics.signatures import ONSET_FEATURES, ScenarioSignatures  # noqa: E402

FOLDS_SHA256 = "44c01f69f8f05046e1861686413ccdd75a40726e2d0ef7657b7fba118937f80a"
OUT = ROOT / "paper/results/exp0"  # overridden by --out
EXCLUDE_A2 = frozenset({"7763026eb508"})  # PROTOCOL addendum A2: LOCAC/26.csv is an SLBIC trace
# PROTOCOL addendum A5: identical recordings collapse to the member with the smallest |severity|.
# RI/-83 (35bda4aca5fb) is kept; these 14 identical 11-point RI recordings are dropped. MD probe groups are
# collapsed by the same rule in exclude_a5(); the RI list is fixed here so the rule can be audited.
A5_RI_DROPPED = frozenset({"0224b74f0485", "a45ba0c2b125", "c81d55b192e4", "fbb8e7be8176", "474f82f43ec8",
                           "4c7f3274a153", "7e07a40931fb", "9d620f028a76", "a5248b6013d2", "2f13f4f2d915",
                           "2f6953e6556c", "37fe0a3c611e", "dc80a15b750f", "c3bed25206c8"})
L, STRIDE, ONSET_K = 12, 6, (3, 6, 12)  # window 120 s / 60 s; d30, d60, d120
TARGETS = (0.01, 0.001)
S_GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
MARGINS = (0.05, 0.1, 0.2)
MW_GRID, ONSET_TOP_GRID = (0.3, 0.5, 0.7), (15, 30)
CELLS = [(6, "W"), (6, "WM"), (82, "W"), (82, "WM")]
GEN7 = ("first", "last", "mean", "std", "min", "max", "slope")
LEVEL_LIKE = np.array([1, 1, 1, 0, 1, 1, 0], dtype=bool)  # affine in z vs scale-only


# ---------------------------------------------------------------- data access
def content_hash(time_: np.ndarray, raw: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(time_).tobytes() + np.ascontiguousarray(raw).tobytes()).hexdigest()


def exclude_a5() -> frozenset:
    """Addendum A5: A2 plus every non-representative member of a group of identical recordings.

    Only development and probe runs are hashed; the holdout is not read (its rule is in PROTOCOL A5)."""
    folds = json.loads((ROOT / "paper/splits/folds.json").read_text())
    holdout = set(folds["holdout"])
    ds = NPPADDataset()
    labels = json.loads((ds.directory / "labels.json").read_text())
    groups: dict[str, list[str]] = {}
    for r in sorted(labels):
        if r in holdout or r in EXCLUDE_A2:
            continue
        groups.setdefault(content_hash(*ds.run_raw(r)), []).append(r)
    drop = set()
    for g in groups.values():
        if len(g) > 1:
            assert len({labels[r]["scenario"] for r in g}) == 1, f"identical recordings with different labels: {g}"
            keep = min(g, key=lambda r: (abs(labels[r]["severity"]), r))
            drop |= set(g) - {keep}
    ri = {r for r in drop if labels[r]["scenario"] == "RI"}
    assert ri == A5_RI_DROPPED, "A5: RI duplicate set differs from the audited list"
    assert {labels[r]["scenario"] for r in drop} == {"RI", "MD"}, "A5: unexpected scenario with duplicates"
    return frozenset(drop) | EXCLUDE_A2


def provenance(d: "Data", script: str) -> dict:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "paper/exp0.py", script], cwd=ROOT,
                           capture_output=True, text=True).stdout.strip()
    return {"git_commit": commit, "code_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256,
            "config_fingerprint": d.cfg.fingerprint(), "seed": d.cfg.seed, "excluded_runs": sorted(d.exclude)}


class Data:
    """Raw-domain features of every development and probe run; holdout is never read."""

    def __init__(self, exclude: frozenset = frozenset()):
        fp = ROOT / "paper/splits/folds.json"
        sha = hashlib.sha256(fp.read_bytes()).hexdigest()
        assert sha == FOLDS_SHA256, f"folds.json changed: {sha}"
        self.folds_meta = json.loads(fp.read_text())
        self.holdout = frozenset(self.folds_meta["holdout"])
        self.exclude = frozenset(exclude)
        self.folds = {int(k): [r for r in v if r not in self.exclude] for k, v in self.folds_meta["folds"].items()}
        dev = [r for v in self.folds.values() for r in v]
        assert len(dev) == len(set(dev)) and not (set(dev) & self.holdout), "guard 1: run in two splits"

        self.cfg = default_config()
        self.reg = default_registry()
        self.ds = NPPADDataset()
        labels = json.loads((self.ds.directory / "labels.json").read_text())
        self.scenario = {r: v["scenario"] for r, v in labels.items()}
        self.classes = tuple(sorted(self.folds_meta["scenarios"]))
        assert self.classes == tuple(sorted(self.cfg.benchmark_scenarios))
        probe_sc = set(self.cfg.probe_scenarios)
        self.probe_runs = sorted(r for r, s in self.scenario.items() if s in probe_sc and r not in self.exclude)
        self.channels = self.ds.channels
        self.runs = dev + self.probe_runs
        self._load()

    def raw(self, run_id: str):
        assert run_id not in self.holdout, "holdout run accessed"
        return self.ds.run_raw(run_id)

    @staticmethod
    def run_features(time_: np.ndarray, raw: np.ndarray):
        raw = raw.astype(np.float64)
        T = len(raw)
        episode = np.full((raw.shape[1], 3), np.nan)
        for j, k in enumerate(ONSET_K):
            if k < min(13, T):
                episode[:, j] = raw[k] - raw[0]
        if T < L:  # shorter than one window: no windows, but its onset vector is used (as in the thesis)
            C = raw.shape[1]
            return np.zeros((0, C, 7)), np.zeros((0, C)), raw[0].copy(), np.zeros((0, C, 3)), episode
        v = np.lib.stride_tricks.sliding_window_view(raw, L, axis=0)[::STRIDE]  # (N, C, L)
        v = np.transpose(v, (0, 2, 1))  # (N, L, C)
        t = np.arange(L, dtype=np.float64)
        tc = t - t.mean()
        slope = np.einsum("t,ntc->nc", tc, v - v.mean(1, keepdims=True)) / float((tc**2).sum())
        gen7 = np.stack([v[:, 0], v[:, -1], v.mean(1), v.std(1), v.min(1), v.max(1), slope], axis=2)  # (N, C, 7)
        starts = np.arange(0, T - L + 1, STRIDE)
        onset = np.full((len(starts), raw.shape[1], 3), np.nan)
        for i, s in enumerate(starts):  # thesis NPPADDataset.episode with onset = 0
            limit = min(float(time_[s + L - 1]), float(time_[0]) + 120.0)
            n = int(np.searchsorted(time_, limit, side="right"))
            for j, k in enumerate(ONSET_K):
                if k < max(n, 1):
                    onset[i, :, j] = raw[k] - raw[0]
        return gen7, v[:, -1].copy(), raw[0].copy(), onset, episode

    def _causality_check(self, n_runs: int = 20):
        """Guard 3: window and memory features of a window must not change if the future is corrupted."""
        rng = np.random.default_rng(1)
        for r in rng.choice(self.runs[:-len(self.probe_runs)], n_runs, replace=False):
            time_, raw = self.raw(str(r))
            base = self.run_features(time_, raw)
            if len(base[0]) < 3:
                continue
            for w in rng.choice(len(base[0]), 3, replace=False):
                end = w * STRIDE + L - 1
                bad = raw.astype(np.float64).copy()
                bad[end + 1:] = rng.normal(0, 1e6, bad[end + 1:].shape)
                alt = self.run_features(time_, bad)
                cut = self.run_features(time_[: end + 1], raw[: end + 1])  # data ends at this window
                for other in (alt, cut):
                    # window statistics: equal up to float rounding of vectorised reductions (~1e-15);
                    # a leak of the corrupted future (values ~1e6) would differ by orders of magnitude
                    assert np.allclose(base[0][w], other[0][w], rtol=1e-9, atol=1e-12), "guard 3: future leaks"
                    for j in (1, 3):  # last value and event memory are exact indexing
                        assert np.array_equal(base[j][w], other[j][w], equal_nan=True), "guard 3: future leaks"
                    assert np.array_equal(base[2], other[2]), "guard 3: baseline changed"

    def _load(self):
        t0 = time.time()
        G, LAST, BASE, ON, WRUN, EP, WH = [], [], [], [], [], [], []
        self.run_rows = {}
        for i, r in enumerate(self.runs):
            time_, raw = self.raw(r)
            g, last, base, on, ep = self.run_features(time_, raw)
            G.append(g); LAST.append(last); ON.append(on); EP.append(ep)
            # guard 1b (A5): content hash of each window's raw values, as stored (8-byte digest)
            WH.append(np.array([int.from_bytes(hashlib.blake2b(np.ascontiguousarray(raw[s:s + L]).tobytes(),
                                                               digest_size=8).digest(), "little")
                                for s in range(0, len(raw) - L + 1, STRIDE)], dtype=np.uint64))
            assert len(WH[-1]) == len(g)
            BASE.append(np.repeat(base[None], len(g), 0))
            WRUN.append(np.full(len(g), i))
        self.gen7 = np.concatenate(G)            # (N, C, 7) raw
        self.last = np.concatenate(LAST)         # (N, C) raw
        self.base = np.concatenate(BASE)         # (N, C) raw at onset (t = 0)
        self.onset = np.concatenate(ON)          # (N, C, 3) raw deltas, NaN until observed
        self.wrun = np.concatenate(WRUN)         # (N,) run index
        self.whash = np.concatenate(WH)          # (N,) window content hash
        self.episode = np.stack(EP)              # (R, C, 3)
        self.run_index = {r: i for i, r in enumerate(self.runs)}
        self.run_sc = np.array([self.scenario[r] for r in self.runs])
        self.wsc = self.run_sc[self.wrun]
        self._causality_check()
        print(f"features: {len(self.wrun)} windows, {len(self.runs)} runs, {time.time() - t0:.0f} s", flush=True)

    def win_mask(self, runs) -> np.ndarray:
        idx = np.array([self.run_index[r] for r in runs])
        return np.isin(self.wrun, idx)

    def normalisation(self, fit_runs):
        rows = np.concatenate([self.raw(r)[1].astype(np.float64) for r in fit_runs])
        mean, std = rows.mean(0), rows.std(0)
        constant = std < 1e-9
        return mean, np.where(constant, 1.0, std), constant


# ---------------------------------------------------------------- feature views
def z_gen7(d: Data, m, s, ch_idx, wmask):
    g = d.gen7[wmask][:, ch_idx]  # (N, C, 7)
    out = np.where(LEVEL_LIKE, (g - m[ch_idx][:, None]) / s[ch_idx][:, None], g / s[ch_idx][:, None])
    return out.reshape(len(g), -1)  # channel-major, as thesis window_features


def z_onset(d: Data, s, ch_idx, wmask):
    o = d.onset[wmask][:, ch_idx] / s[ch_idx][:, None]
    return o.reshape(len(o), -1)  # channel-major, as thesis onset_features


def z_levelslope(d: Data, m, s, ch_idx, wmask):
    g = d.gen7[wmask][:, ch_idx]
    lvl = (g[:, :, 2] - m[ch_idx]) / s[ch_idx]
    slp = g[:, :, 6] / s[ch_idx]
    return np.stack([lvl, slp], 2).reshape(len(g), -1)  # as signatures.window_matrix_features


# ---------------------------------------------------------------- vectorised verifier
def family_sums(sig: ScenarioSignatures, F: np.ndarray, hyps: np.ndarray, top_n: int, mw: float, contrast: str):
    """Support and total weight per (window, hypothesis), same logic as frozen _evidence/_status."""
    N = len(F)
    sup, tot = np.zeros((N, 3)), np.zeros((N, 3))
    q, spec = sig.quantiles, sig.specificity
    unk_rows, mask_id = np.unique(np.isnan(F), axis=0, return_inverse=True)
    mask_id = mask_id.reshape(-1)
    for j in range(3):
        s = hyps[:, j]
        o = np.sort(np.delete(hyps, j, axis=1), axis=1)
        keys = np.stack([s, o[:, 0], o[:, 1], mask_id], 1)
        uk, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        for g, (si, o1, o2, mid) in enumerate(uk):
            rows = np.where(inv == g)[0]
            unknown = unk_rows[mid] | np.isnan(q[si, :, 1])
            if contrast == "pairwise":
                per = max(1, top_n // 2)
                chosen: dict[int, float] = {}
                for oc in (o1, o2):
                    wo = np.where(unknown, 0.0, spec[si, oc])
                    for p in np.argsort(-wo, kind="stable")[:per]:
                        if wo[p] >= mw:
                            chosen[int(p)] = max(chosen.get(int(p), 0.0), float(wo[p]))
                ps = np.array(sorted(chosen), dtype=int)
                wv = np.array([chosen[p] for p in ps])
            else:
                w = np.where(unknown, 0.0, spec[si, [o1, o2]].mean(axis=0))
                ps = np.array([p for p in np.argsort(-w, kind="stable")[:top_n] if w[p] >= mw], dtype=int)
                wv = w[ps]
            if len(ps) == 0:
                continue
            wr = np.array([round(float(x), 4) for x in wv])
            wh = np.array([round(float(x) / 2, 4) for x in wv])
            x = F[np.ix_(rows, ps)]
            q01, q05, q95, q99 = (q[si, ps, k] for k in (0, 1, 3, 4))
            ins = (q05 <= x) & (x <= q95)
            edge = ~ins & (q01 <= x) & (x <= q99)
            out = ~ins & ~edge
            sp = ins @ wr
            sup[rows, j] += sp
            tot[rows, j] += sp + edge @ wh + out @ wr
    return sup, tot


def ratios(sig, osig, Fw, Fo, hyps, params, memory: bool):
    if memory:
        a, b = family_sums(sig, Fw, hyps, 15, params["mw"], "pairwise")
        c, e = family_sums(osig, Fo, hyps, params["onset_top"], params["mw"], "pairwise")
        sup, tot = a + c, b + e
    else:
        sup, tot = family_sums(sig, Fw, hyps, 15, params["mw"], "mean")
    return np.where(tot > 0, sup / np.where(tot > 0, tot, 1), 0.0)


def check_against_frozen(sig, osig, Fw, Fo, hyps, classes, n=2000, seed=0):
    """Addendum A1: vectorised verifier must equal frozen HypothesisVerifier.verify_one."""
    rng = np.random.default_rng(seed)
    checked = 0
    for memory in (True, False):
        for mw in MW_GRID:
            for ot in (ONSET_TOP_GRID if memory else (15,)):
                params = {"mw": mw, "onset_top": ot}
                fz = {"min_weight": mw, "top_channels": 15, "onset_top_channels": ot, "confirm_threshold": 0.7,
                      "reject_threshold": 0.4, "fallback_min_weight": mw, "fallback_confirm_threshold": 0.7,
                      "contrast": "pairwise", "fallback_contrast": "mean"}
                ver = HypothesisVerifier(sig, fz, onset_signatures=osig)
                rows = rng.choice(len(Fw), max(1, n // 9), replace=False)
                R = ratios(sig, osig, Fw[rows], Fo[rows], hyps[rows], params, memory)
                for k, i in enumerate(rows):
                    names = [classes[c] for c in hyps[i]]
                    for j in range(3):
                        st, ratio, *_ = ver.verify_one(names[j], Fw[i], "w", names, Fo[i] if memory else None, "o")
                        assert abs(ratio - R[k, j]) < 1e-9, ("verifier mismatch", memory, mw, ot, ratio, R[k, j])
                        if abs(ratio - 0.7) > 1e-9:
                            assert (st is VerdictStatus.CONFIRMED) == (R[k, j] >= 0.7)
                        checked += 1
    return checked


# ---------------------------------------------------------------- decisions
def gv_decide(R, s, m):
    order = np.argsort(-R, axis=1, kind="stable")  # ties -> higher generator confidence (lower rank)
    lead = order[:, 0]
    r1 = np.take_along_axis(R, order[:, :1], 1)[:, 0]
    r2 = np.take_along_axis(R, order[:, 1:2], 1)[:, 0]
    gap = np.round(r1, 4) - np.round(r2, 4)
    return lead, (r1 >= s) & ((r2 < s) | (gap >= m))


def cov_risk(diag, wrong):
    n, k = len(diag), int(diag.sum())
    return k / n, (int((diag & wrong).sum()) / k if k else 0.0)


def pick(points, target):
    """points: list of (coverage, risk, key). Max coverage with risk <= target; else min risk."""
    ok = [p for p in points if p[1] <= target]
    if ok:
        return max(ok, key=lambda p: (p[0], -p[1])), True
    return min(points, key=lambda p: (p[1], -p[0])), False


# ---------------------------------------------------------------- one fold
def run_fold(d: Data, k: int, check: bool):
    t0 = time.time()
    test_runs = d.folds[k]
    tune_runs = d.folds[(k + 1) % 5]
    fit_runs = [r for j in range(5) if j not in (k, (k + 1) % 5) for r in d.folds[j]]
    out, fold = fit_score(d, fit_runs, tune_runs, {"test": test_runs, "probe": d.probe_runs}, d.classes,
                          check, f"fold {k}")
    fold = {"fold": k, **fold}
    np.savez_compressed(OUT / f"fold{k}.npz", **out)
    fold["seconds"] = round(time.time() - t0)
    (OUT / f"fold{k}.json").write_text(json.dumps(fold, indent=1))
    print(f"fold {k} done in {fold['seconds']} s", flush=True)


def fit_score(d: Data, fit_runs, tune_runs, evals: dict, classes, check: bool, tag: str):
    """Fit all arms on fit_runs, tune on tune_runs, score every run list in evals.

    classes: the scenarios the models are trained on; windows of other scenarios get y = -1.
    """
    classes = tuple(classes)
    parts_eval = list(evals)
    every = [set(fit_runs), set(tune_runs)] + [set(v) for v in evals.values()]
    assert not (every[0] & every[1]), "guard 1: fit/tune overlap"
    for e in every[2:]:
        assert not (e & every[0]) and not (e & every[1]), "guard 1: evaluation run used for fitting or tuning"
    assert not (set().union(*every) & d.holdout), "guard 1: holdout run used"
    assert {d.scenario[r] for r in fit_runs} == set(classes) == {d.scenario[r] for r in tune_runs}

    m, s, constant = d.normalisation(fit_runs)
    proxies = d.reg.label_proxies()
    observable = set(d.reg.observable())
    V = [c for i, c in enumerate(d.channels) if c in observable and not constant[i]]
    A = list(d.cfg.allowed_channels)
    assert not (set(V) | set(A)) & proxies, "guard 4: hint channel in model input"
    idxV = np.array([d.channels.index(c) for c in V])
    idxA = np.array([d.channels.index(c) for c in A])
    P = {6: idxA, 82: idxV}

    masks = {"fit": d.win_mask(fit_runs), "tune": d.win_mask(tune_runs),
             **{p: d.win_mask(evals[p]) for p in parts_eval}}
    # guard 1b (A5): no window content in two of fit / tune / evaluation parts. Asserted on corrected data;
    # the as-published replay (no A2 exclusion) only records the count (LOCAC/26 repeats SLBIC/26).
    hs = {p: set(d.whash[mk].tolist()) for p, mk in masks.items()}
    names = list(hs)
    shared_windows = sum(len(hs[a] & hs[b]) for i, a in enumerate(names) for b in names[i + 1:])
    if EXCLUDE_A2 <= d.exclude:
        assert shared_windows == 0, f"guard 1b: {shared_windows} identical windows in two parts"
    cls_index = {c: i for i, c in enumerate(classes)}
    y = {part: np.array([cls_index.get(sc, -1) for sc in d.wsc[mk]]) for part, mk in masks.items()}

    # shared: deviation gate (thesis values) and novelty detector
    nov = d.cfg.raw["novelty"]
    drift = set(nov.get("drift_channels", ()))
    gate_idx = np.array([d.channels.index(c) for c in V if c not in drift])
    anomaly = {}
    for part, mk in masks.items():
        cur, b = d.last[mk][:, gate_idx], d.base[mk][:, gate_idx]
        rel = np.abs(cur - b) / np.maximum(np.abs(b), 1e-3)
        anomaly[part] = (rel > float(nov["rel_threshold"])).sum(1) > int(nov["max_quiet_channels"])

    fit_ri = np.array([d.run_index[r] for r in fit_runs])
    E = (d.episode[fit_ri][:, idxV] / s[idxV][:, None]).reshape(len(fit_ri), -1)
    Fw = {part: z_levelslope(d, m, s, idxV, mk) for part, mk in masks.items()}
    Fo = {part: z_onset(d, s, idxV, mk) for part, mk in masks.items()}
    det = fit_novelty(E, d.run_sc[fit_ri], Fw["fit"], d.wsc[masks["fit"]], window_stride=int(nov["window_stride"]))
    novel = {}
    epd = {}
    for part in ("tune", *parts_eval):
        wd, _ = det.window_distances(Fw[part])
        ed = np.array([det.episode_distance(o)[0] for o in Fo[part]])
        epd[part] = (wd, ed)
    qn = float(nov["threshold_quantile"])
    det.window_threshold = float(np.quantile(epd["tune"][0], qn))
    det.episode_threshold = float(np.quantile(epd["tune"][1], qn))
    for part in ("tune", *parts_eval):
        wd, ed = epd[part]
        novel[part] = (wd > det.window_threshold) | (ed > det.episode_threshold)
    elig = {p: anomaly[p] & ~novel[p] for p in ("tune", *parts_eval)}

    # verifier signatures on fitting runs
    by_sc = {c: Fw["fit"][d.wsc[masks["fit"]] == c] for c in classes}
    sig = ScenarioSignatures.build(by_sc, tuple(V), idxV)
    E_sc = {c: E[d.run_sc[fit_ri] == c] for c in classes}
    osig = ScenarioSignatures.build(E_sc, tuple(V), idxV, feature_labels=ONSET_FEATURES)
    assert sig.scenarios == classes == osig.scenarios

    fold = {"classes": classes, "fit_runs": fit_runs, "tune_runs": tune_runs,
            **{f"{p}_runs": list(evals[p]) for p in parts_eval},
            "shared_window_contents": shared_windows,
            "n_verifier_channels": len(V), "constant_channels": [c for i, c in enumerate(d.channels) if constant[i]],
            "novelty_thresholds": [det.window_threshold, det.episode_threshold], "arms": {}}
    out = {}
    for p in parts_eval:
        out.update({f"y_{p}": y[p], f"run_{p}": d.wrun[masks[p]], f"elig_{p}": elig[p],
                    f"anomaly_{p}": anomaly[p], f"novel_{p}": novel[p]})

    for (ni, f) in CELLS:
        tc = time.time()
        X = {}
        for part in ("fit", "tune", *parts_eval):
            x = z_gen7(d, m, s, P[ni], masks[part])
            if f == "WM":
                x = np.concatenate([x, z_onset(d, s, P[ni], masks[part])], 1)
            X[part] = x
        model = make_model("hgb", d.cfg.seed)
        model.fit(X["fit"], y["fit"])
        assert list(model.classes_) == list(range(len(classes)))
        T = fit_temperature(model.predict_proba(X["tune"]), y["tune"])
        proba = {p: softmax_temperature(model.predict_proba(X[p]), T) for p in ("tune", *parts_eval)}
        name = f"GBM_{ni}_{f}"
        # GBM with abstention
        pmax_t, pred_t = proba["tune"].max(1), proba["tune"].argmax(1)
        cands = np.unique(np.concatenate([pmax_t[elig["tune"]], [1.01]]))
        arm = {"temperature": T, "params": {}}
        pts_all = [(*cov_risk(elig["tune"] & (pmax_t >= tau), pred_t != y["tune"]), float(tau)) for tau in cands]
        for tgt in TARGETS:
            (cv, rk, tau), ok = pick(pts_all, tgt)
            arm["params"][str(tgt)] = {"tau": tau, "tune_coverage": cv, "tune_risk": rk, "feasible": ok}
            for part in parts_eval:
                out[f"{name}__{tgt}__diag_{part}"] = elig[part] & (proba[part].max(1) >= tau)
        for part in parts_eval:
            out[f"{name}__pred_{part}"] = proba[part].argmax(1)
            out[f"{name}__score_{part}"] = proba[part].max(1)
        fold["arms"][name] = arm
        print(f"{tag} {name}: T={T:.2f} tau@1%={arm['params']['0.01']['tau']:.4f} "
              f"tune cov {arm['params']['0.01']['tune_coverage']:.3f} ({time.time() - tc:.0f} s)", flush=True)

        # GV arms (and T, which reuses GBM_6_W hypotheses with the memory verifier)
        hyps = {p: np.argsort(-proba[p], axis=1, kind="stable")[:, :3] for p in ("tune", *parts_eval)}
        variants = [(f"GV_{ni}_{f}", f == "WM")]
        if (ni, f) == (6, "W"):
            variants.append(("T", True))
        if check and (ni, f) == (6, "W"):
            n_ok = check_against_frozen(sig, osig, Fw["tune"], Fo["tune"], hyps["tune"], classes)
            fold["frozen_verifier_check"] = n_ok
            print(f"{tag}: vectorised verifier equals frozen verify_one on {n_ok} cases", flush=True)
        for vname, memory in variants:
            grid = [{"mw": mw, "onset_top": ot} for mw in MW_GRID for ot in (ONSET_TOP_GRID if memory else (15,))]
            cache = {}
            pts = []
            for gi, prm in enumerate(grid):
                Rt = ratios(sig, osig, Fw["tune"], Fo["tune"], hyps["tune"], prm, memory)
                cache[gi] = Rt
                for mg in MARGINS:
                    for sv in S_GRID:
                        lead, dg = gv_decide(Rt, sv, mg)
                        pred = np.take_along_axis(hyps["tune"], lead[:, None], 1)[:, 0]
                        pts.append((*cov_risk(elig["tune"] & dg, pred != y["tune"]), (gi, mg, float(sv))))
            arm = {"params": {}}
            for tgt in TARGETS:
                (cv, rk, (gi, mg, sv)), ok = pick(pts, tgt)
                arm["params"][str(tgt)] = {**grid[gi], "margin": mg, "s": sv, "tune_coverage": cv, "tune_risk": rk,
                                           "feasible": ok}
                for part in parts_eval:
                    R = ratios(sig, osig, Fw[part], Fo[part], hyps[part], grid[gi], memory)
                    lead, dg = gv_decide(R, sv, mg)
                    out[f"{vname}__{tgt}__diag_{part}"] = elig[part] & dg
                    out[f"{vname}__{tgt}__pred_{part}"] = np.take_along_axis(hyps[part], lead[:, None], 1)[:, 0]
                    if tgt == TARGETS[0]:
                        out[f"{vname}__R_{part}"] = R
                        out[f"{vname}__hyps_{part}"] = hyps[part]
            fold["arms"][vname] = arm
            p1 = arm["params"]["0.01"]
            print(f"{tag} {vname}: mw={p1['mw']} ot={p1['onset_top']} m={p1['margin']} s={p1['s']} "
                  f"tune cov {p1['tune_coverage']:.3f} risk {p1['tune_risk']:.4f}", flush=True)
    return out, fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--exclude-a2", action="store_true", help="apply the addendum A2 exclusion list")
    ap.add_argument("--exclude-a5", action="store_true", help="A2 plus collapsed identical recordings (A5)")
    ap.add_argument("--out", default=None, help="output directory (default paper/results/exp0)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / args.out
    OUT.mkdir(parents=True, exist_ok=True)
    d = Data(exclude_a5() if args.exclude_a5 else EXCLUDE_A2 if args.exclude_a2 else frozenset())
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "paper/exp0.py"], cwd=ROOT, capture_output=True,
                           text=True).stdout.strip()
    meta = {"git_commit": commit, "exp0_uncommitted": bool(dirty), "folds_sha256": FOLDS_SHA256,
            "config_fingerprint": d.cfg.fingerprint(),
            "seed": d.cfg.seed, "classes": d.classes, "runs": d.runs, "run_scenarios": list(d.run_sc),
            "probe_runs": d.probe_runs, "targets": TARGETS,
            "excluded_runs": sorted(d.exclude)}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    for k in args.folds:
        run_fold(d, k, check=not args.no_check)


if __name__ == "__main__":
    main()
