#!/usr/bin/env python3
"""
Вычисление доверительных интервалов (стратифицированный бутстрэп по прогонам, B = 2000)
для замороженной версии v1.0 без изменения моделей и кода диагностики (PROTOCOL.md, раздел 8).

    uv run python -I scripts/benchmark_ci.py

Сохраняет пооконные выходы (docs/test-results/2026-12-21-benchmark-per-window.npz) и
сводку с 95 %-ными доверительными интервалами (docs/test-results/2026-12-21-benchmark-ci.json).
Проверяет точное совпадение точечных оценок с docs/test-results/2026-10-25-benchmark-final.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from atomic.contracts.hypothesis import DiagnosisOutcome, VerdictStatus  # noqa: E402
from atomic.diagnostics.config import default_config  # noqa: E402
from atomic.diagnostics.features import batch_features  # noqa: E402
from atomic.diagnostics.labels import LabelStore  # noqa: E402
from atomic.diagnostics.nppad import NPPADDataset  # noqa: E402
from atomic.diagnostics.pipeline import DiagnosticPipeline  # noqa: E402

B = 2000
SEED = 20261215


def bootstrap_matrix(run_ids: np.ndarray, run_cls: np.ndarray, B: int, seed: int) -> np.ndarray:
    """Стратифицированный по классам бутстрэп по прогонам: матрица весов (B, R)."""
    rng = np.random.default_rng(seed)
    R = len(run_ids)
    M = np.zeros((B, R), dtype=np.int32)
    for c in np.unique(run_cls):
        idx = np.flatnonzero(run_cls == c)
        draws = rng.integers(0, len(idx), size=(B, len(idx)))
        for b in range(B):
            M[b, idx] = np.bincount(draws[b], minlength=len(idx))
    return M


def ci95(arr: np.ndarray) -> list[float]:
    return [round(float(np.percentile(arr, 2.5)), 4), round(float(np.percentile(arr, 97.5)), 4)]


def ratio_ci(M: np.ndarray, num_per_run: np.ndarray, den_per_run: np.ndarray) -> dict:
    pt = float(num_per_run.sum() / max(den_per_run.sum(), 1))
    nb = M @ num_per_run
    db = np.maximum(M @ den_per_run, 1e-12)
    return {"point": round(pt, 4), "ci95": ci95(nb / db)}


def clopper_pearson_zero_upper(n: int, alpha: float = 0.05) -> float:
    """Точная верхняя граница (1 - alpha) для 0 успехов из n независимых испытаний: 1 - alpha^(1/n)."""
    return round(float(1.0 - alpha ** (1.0 / n)), 4)


def main() -> None:
    t0 = time.time()
    cfg = default_config()
    ds = NPPADDataset()
    labels = LabelStore.load(ds.directory)
    pipe = DiagnosticPipeline.load()
    classes = list(pipe.generator.classes)
    cls_i = {c: i for i, c in enumerate(classes)}

    test_runs = list(ds.split("test"))
    run_i_map = {r: i for i, r in enumerate(test_runs)}
    run_cls = np.array([cls_i[labels.scenario(r)] for r in test_runs], dtype=np.int32)

    W, E, runs = [], [], []
    for r in test_runs:
        for w in ds.windows(r):
            W.append(w)
            E.append(ds.episode(r, w.t_end))
            runs.append(r)

    y = np.array([cls_i[labels.scenario(r)] for r in runs], dtype=np.int16)
    wrun = np.array([run_i_map[r] for r in runs], dtype=np.int32)
    R = len(test_runs)
    n_win_run = np.bincount(wrun, minlength=R).astype(np.float64)

    # Генератор
    X = batch_features([pipe.barrier.restrict(w).values for w in W])
    cal = pipe.generator.predict_proba(X)
    order = np.argsort(-cal, axis=1)
    gen_top1 = (order[:, 0] == y).astype(np.int8)
    gen_top3 = np.any(order[:, : pipe.generator.top_k] == y[:, None], axis=1).astype(np.int8)

    # Полный контур с памятью и без памяти (как в scripts/benchmark.py)
    reps_mem = pipe.run_batch(W, E)
    reps_nomem = pipe.run_batch(W, [None] * len(W))

    def extract(reps):
        oc_map = {o.value: i for i, o in enumerate(DiagnosisOutcome)}
        out_code = np.array([oc_map[r.outcome.value] for r in reps], dtype=np.int8)
        ident = np.array([r.outcome is DiagnosisOutcome.IDENTIFIED for r in reps], dtype=bool)
        sel = np.array([cls_i[r.selected.scenario] if r.selected is not None else -1 for r in reps], dtype=np.int16)
        novel = np.array([bool(r.novelty.novel) for r in reps], dtype=bool)
        top1_v = np.zeros(len(reps), dtype=np.int8)
        tc = np.zeros(len(reps), dtype=np.int16)
        tn = np.zeros(len(reps), dtype=np.int16)
        wc = np.zeros(len(reps), dtype=np.int16)
        wn = np.zeros(len(reps), dtype=np.int16)
        for i, (rep, yi) in enumerate(zip(reps, y, strict=True)):
            best = max(rep.verdicts, key=lambda v: (v.support_ratio, v.hypothesis.confidence))
            top1_v[i] = int(cls_i[best.hypothesis.scenario] == yi)
            for v in rep.verdicts:
                ok = int(v.status is VerdictStatus.CONFIRMED)
                if cls_i[v.hypothesis.scenario] == yi:
                    tn[i] += 1
                    tc[i] += ok
                else:
                    wn[i] += 1
                    wc[i] += ok
        return {
            "outcome": out_code, "identified": ident, "selected": sel, "novel": novel,
            "top1_after_ver": top1_v, "tc": tc, "tn": tn, "wc": wc, "wn": wn,
        }

    em = extract(reps_mem)
    en = extract(reps_nomem)

    # Сверка с замороженным эталоном 2026-10-25-benchmark-final.json
    ref = json.loads((ROOT / "docs/test-results/2026-10-25-benchmark-final.json").read_text(encoding="utf-8"))["metrics"]
    assert round(float(gen_top1.mean()), 4) == ref["generator"]["top1"], "generator top1 mismatch"
    assert round(float(gen_top3.mean()), 4) == ref["generator"]["top3"], "generator top3 mismatch"
    assert round(float(em["identified"].mean()), 4) == ref["outcomes"]["with_memory"]["identified_coverage"], "cov mismatch"
    assert round(float(((em["selected"] == y) & em["identified"]).sum() / em["identified"].sum()), 4) == ref["outcomes"]["with_memory"]["identified_precision"], "prec mismatch"
    assert round(float(en["identified"].mean()), 4) == ref["outcomes"]["window_only"]["identified_coverage"], "nomem cov mismatch"

    # Сохранение пооконных выходов
    npz_path = ROOT / "docs/test-results/2026-12-21-benchmark-per-window.npz"
    np.savez_compressed(
        npz_path,
        y=y, wrun=wrun, run_cls=run_cls, gen_top1=gen_top1, gen_top3=gen_top3,
        **{f"mem_{k}": v for k, v in em.items()},
        **{f"nomem_{k}": v for k, v in en.items()},
    )

    # Бутстрэп по прогонам (стратифицированный по 11 классам)
    M = bootstrap_matrix(np.arange(R), run_cls, B, SEED)

    def block_ci(e):
        ident_r = np.bincount(wrun, weights=e["identified"], minlength=R)
        corr_r = np.bincount(wrun, weights=e["identified"] & (e["selected"] == y), minlength=R)
        wrong_r = np.bincount(wrun, weights=e["identified"] & (e["selected"] != y), minlength=R)
        nov_r = np.bincount(wrun, weights=e["novel"], minlength=R)
        top1_r = np.bincount(wrun, weights=e["top1_after_ver"], minlength=R)
        tc_r = np.bincount(wrun, weights=e["tc"], minlength=R)
        tn_r = np.bincount(wrun, weights=e["tn"], minlength=R)
        wc_r = np.bincount(wrun, weights=e["wc"], minlength=R)
        wn_r = np.bincount(wrun, weights=e["wn"], minlength=R)
        per_class = {}
        for ci_idx, cname in enumerate(classes):
            mask_r = run_cls == ci_idx
            nr = n_win_run[mask_r]
            Mc = M[:, mask_r]
            per_class[cname] = {
                "runs": int(mask_r.sum()),
                "windows": int(nr.sum()),
                "identified_coverage": ratio_ci(Mc, ident_r[mask_r], nr),
                "identified_precision": ratio_ci(Mc, corr_r[mask_r], ident_r[mask_r]),
            }
        return {
            "true_confirmed": ratio_ci(M, tc_r, tn_r),
            "wrong_confirmed": ratio_ci(M, wc_r, wn_r),
            "top1_after_verification": ratio_ci(M, top1_r, n_win_run),
            "identified_coverage": ratio_ci(M, ident_r, n_win_run),
            "identified_precision": ratio_ci(M, corr_r, ident_r),
            "identified_wrong_share_of_all": ratio_ci(M, wrong_r, n_win_run),
            "novelty_false_alarm": ratio_ci(M, nov_r, n_win_run),
            "per_class": per_class,
        }

    out = {
        "protocol_ref": "PROTOCOL.md section 8",
        "matches_frozen_v1_0": True,
        "test_runs": R,
        "test_windows": len(y),
        "bootstrap_replicates": B,
        "bootstrap_seed": SEED,
        "generator": {
            "top1": ratio_ci(M, np.bincount(wrun, weights=gen_top1, minlength=R), n_win_run),
            "top3": ratio_ci(M, np.bincount(wrun, weights=gen_top3, minlength=R), n_win_run),
        },
        "with_memory": block_ci(em),
        "window_only": block_ci(en),
        "zero_false_diagnosis_upper_bounds_95": {
            "4_out_of_scope_probe_runs": {"k": 0, "n": 4, "upper_95": clopper_pearson_zero_upper(4)},
            "7_probe_scenarios": {"k": 0, "n": 7, "upper_95": clopper_pearson_zero_upper(7)},
            "12_variable_power_runs": {"k": 0, "n": 12, "upper_95": clopper_pearson_zero_upper(12)},
        },
        "runtime_s": round(time.time() - t0, 1),
    }
    json_path = ROOT / "docs/test-results/2026-12-21-benchmark-ci.json"
    json_path.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
