"""Pinpoint-Gen6 Unified Evaluation Scorecard, FlopCounterMode Profiler & Freeze Manifest Generator.

Implements:
1. `profile_model_efficiency`: Exact `torch.utils.flop_counter.FlopCounterMode` GFLOPs/event,
   peak VRAM [MB], parameter counts, and wall-clock throughput [evt/s] (`Gate G7`) measured on
   active-silicon batches (`make_synthetic_gen6_batch`, NOT 0-cluster empty silicon!).
2. Paired statistical significance & CI suite (`roadmap/gen6/05` §2 & `07` §6):
   - `paired_mcnemar_test`: Exact / continuity-corrected McNemar test for 1% / 0.1% FPR comparisons.
   - `paired_delong_auroc_test`: Exact Sun & Xu (2014) fast DeLong paired AUROC test for W184 Charm.
   - `chunk_cluster_bootstrap_ci`: `chunk_id`-clustered bootstrap 95% CI (`B=2000`).
3. `compute_scorecard_metrics`: Full-Target & Front30_obs `T@1%`, `T@0.1%` (HT-weighted quantile +
   strict `>` threshold), `BA4`, `cond_BA3`, `NLL`, `15-bin ECE`, `Brier`, `W184 Charm AUROC`, and
   `9/9` Student-t(nu=3) PV/SV resolution & pull metrics.
4. `generate_freeze_manifest`: Emits Git SHA + `config_sha256` + model/calibrator SHA-256 +
   Gate-0 signoff digest JSON compatible with `verify_freeze_manifest` in `seal_and_governance.py`.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.flop_counter import FlopCounterMode

from analysis.flavour.gen6.config import Gen6Config, load_gen6_yaml_bundle, select_gen6_amp_dtype
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    _PrecollatedGen6Batch,
    collate_gen6_r3_varlen,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.seal_and_governance import (
    Gen6SealAuditGuard,
    compute_file_sha256,
)

# Exact 68.27% half-width quantile of Student-t(df=3): stats.t.ppf(0.8413447, df=3) == 1.1969
STUDENT_T3_Q68: float = 1.1969
PV_REGIME_NAMES: tuple[str, ...] = ("Front30_obs", "Interm150_obs", "ScintOnly_obs")


# ---------------------------------------------------------------------------
# 1. Hardware Efficiency Profiling (FlopCounterMode + Peak VRAM + Throughput)
# ---------------------------------------------------------------------------


@torch.no_grad()
def profile_model_efficiency(
    model: nn.Module,
    sample_batch: Mapping[str, Any],
    *,
    n_warmup: int = 2,
    n_timed: int = 5,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Measure exact GFLOPs/event via `FlopCounterMode`, peak VRAM [MB], and throughput [evt/s]."""
    model.eval()
    dev = next(model.parameters()).device
    batch = {
        k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in sample_batch.items()
    }
    bsz = int(batch["o_route"].shape[0])
    use_amp = (amp_dtype is not None) and (dev.type == "cuda")

    # Measure exact FLOPs with FlopCounterMode (1 forward pass; temporarily set requires_grad=False
    # on parameters to prevent PyTorch 2.7 ModuleTracker multi_grad_hook errors under no_grad)
    saved_req_grad = [p.requires_grad for p in model.parameters()]
    try:
        for p in model.parameters():
            p.requires_grad_(False)
        with FlopCounterMode(display=False) as fc:
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                _ = model(batch)
        total_flops = int(fc.get_total_flops())
    finally:
        for p, rg in zip(model.parameters(), saved_req_grad):
            p.requires_grad_(rg)
    gflops_per_event = float(total_flops) / (1e9 * max(1, bsz))

    # Warmup & peak VRAM / throughput measurement
    for _ in range(max(1, int(n_warmup))):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(batch)

    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)

    t0 = time.perf_counter()
    for _ in range(max(1, int(n_timed))):
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            _ = model(batch)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
        peak_vram_mb = float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    else:
        peak_vram_mb = 0.0
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    throughput_evt_s = float(bsz * max(1, int(n_timed))) / elapsed_s

    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    return {
        "n_params": int(n_params),
        "n_trainable_params": int(n_trainable),
        "batch_size": int(bsz),
        "total_flops_batch": int(total_flops),
        "gflops_per_event": float(gflops_per_event),
        "peak_vram_mb": float(peak_vram_mb),
        "throughput_evt_s": float(throughput_evt_s),
        "latency_ms_per_event": 1000.0 / max(throughput_evt_s, 1e-9),
        "device": str(dev),
        "amp_dtype": str(amp_dtype),
    }


# ---------------------------------------------------------------------------
# 2. Paired McNemar, Fast Paired DeLong AUROC & Chunk-Cluster Bootstrap CI
# ---------------------------------------------------------------------------


def paired_mcnemar_test(
    y_true_pos: np.ndarray,
    pass_a: np.ndarray,
    pass_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired McNemar test on positive-class detections at matched FPR."""
    pos = np.asarray(y_true_pos, dtype=bool)
    a = np.asarray(pass_a, dtype=bool)[pos]
    b = np.asarray(pass_b, dtype=bool)[pos]
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    n_disc = n01 + n10
    if n_disc == 0:
        p_val = 1.0
    elif n_disc <= 25:
        p_val = float(stats.binomtest(min(n01, n10), n_disc, 0.5).pvalue)
    else:
        chi2 = ((abs(n01 - n10) - 1.0) ** 2) / float(n_disc)
        p_val = float(stats.chi2.sf(chi2, df=1))
    return {
        "n_pos": int(np.sum(pos)),
        "eff_a": float(np.mean(a)) if a.size > 0 else float("nan"),
        "eff_b": float(np.mean(b)) if b.size > 0 else float("nan"),
        "delta_eff": float(np.mean(b) - np.mean(a)) if a.size > 0 else float("nan"),
        "n01_b_only": float(n01),
        "n10_a_only": float(n10),
        "p_value": p_val,
    }


def _compute_midranks(x: np.ndarray) -> np.ndarray:
    x_arr = np.asarray(x, dtype=np.float64)
    n = x_arr.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(x_arr)):
        return np.full(n, np.nan, dtype=np.float64)
    order = np.argsort(x_arr)
    sorted_x = x_arr[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_x[j] == sorted_x[i]:
            j += 1
        mid = 0.5 * (i + j - 1) + 1.0
        ranks[i:j] = mid
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = ranks
    return out


def _fast_delong_components(scores_2d: np.ndarray, n_pos: int) -> tuple[np.ndarray, np.ndarray]:
    """Sun & Xu (2014) fast DeLong AUROC and covariance matrix for K models `(K, N)` with pos first."""
    k, n_tot = scores_2d.shape
    n_neg = n_tot - n_pos
    tx = np.empty((k, n_pos), dtype=np.float64)
    ty = np.empty((k, n_neg), dtype=np.float64)
    tz = np.empty((k, n_tot), dtype=np.float64)
    for r in range(k):
        tx[r] = _compute_midranks(scores_2d[r, :n_pos])
        ty[r] = _compute_midranks(scores_2d[r, n_pos:])
        tz[r] = _compute_midranks(scores_2d[r, :])
    aucs = (tz[:, :n_pos].sum(axis=1) - n_pos * (n_pos + 1.0) / 2.0) / float(n_pos * n_neg)
    v01 = (tz[:, :n_pos] - tx) / float(n_neg)
    v10 = 1.0 - (tz[:, n_pos:] - ty) / float(n_pos)
    sx = np.cov(v01, ddof=1) if n_pos > 1 else np.zeros((k, k), dtype=np.float64)
    sy = np.cov(v10, ddof=1) if n_neg > 1 else np.zeros((k, k), dtype=np.float64)
    cov = sx / float(n_pos) + sy / float(n_neg)
    return aucs, cov


def paired_delong_auroc_test(
    y_true_pos: np.ndarray,
    score_a: np.ndarray,
    score_b: np.ndarray,
) -> dict[str, float]:
    """Exact paired DeLong test for AUROC difference (e.g. Tau vs W184 Charm)."""
    y = np.asarray(y_true_pos, dtype=bool)
    sa = np.asarray(score_a, dtype=np.float64)
    sb = np.asarray(score_b, dtype=np.float64)
    if (not np.all(np.isfinite(sa))) or (not np.all(np.isfinite(sb))):
        return {
            "auc_a": float("nan"),
            "auc_b": float("nan"),
            "delta_auc": float("nan"),
            "se_a": float("nan"),
            "se_b": float("nan"),
            "se_diff": float("nan"),
            "z_stat": float("nan"),
            "p_value": float("nan"),
        }
    pos_idx = np.flatnonzero(y)
    neg_idx = np.flatnonzero(~y)
    if pos_idx.size < 2 or neg_idx.size < 2:
        return {"auc_a": float("nan"), "auc_b": float("nan"), "delta_auc": float("nan"), "se_diff": float("nan"), "z_stat": float("nan"), "p_value": 1.0}
    order = np.concatenate([pos_idx, neg_idx])
    mat = np.vstack([sa[order], sb[order]])
    aucs, cov = _fast_delong_components(mat, int(pos_idx.size))
    diff = float(aucs[1] - aucs[0])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    se = math.sqrt(max(var_diff, 1e-18))
    z = diff / se
    p_val = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "auc_a": float(aucs[0]),
        "auc_b": float(aucs[1]),
        "delta_auc": diff,
        "se_a": math.sqrt(max(float(cov[0, 0]), 0.0)),
        "se_b": math.sqrt(max(float(cov[1, 1]), 0.0)),
        "se_diff": se,
        "z_stat": float(z),
        "p_value": p_val,
    }


def chunk_cluster_bootstrap_ci(
    metric_fn: Callable[[np.ndarray], float],
    chunk_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, float]:
    """Chunk-clustered bootstrap 95% confidence interval (`B=2000`)."""
    cids = np.asarray(chunk_ids)
    uniq, inv = np.unique(cids, return_inverse=True)
    n_chunks = int(uniq.size)
    buckets = [np.flatnonzero(inv == i) for i in range(n_chunks)]
    point = float(metric_fn(np.arange(cids.size)))
    rng = np.random.default_rng(int(seed))
    vals = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        sampled = rng.integers(0, n_chunks, size=n_chunks)
        idx = np.concatenate([buckets[c] for c in sampled])
        vals[b] = float(metric_fn(idx))
    lo = float(np.quantile(vals, alpha / 2.0))
    hi = float(np.quantile(vals, 1.0 - alpha / 2.0))
    return {
        "point": point,
        "ci_low": lo,
        "ci_high": hi,
        "boot_std": float(np.std(vals, ddof=1)),
        "n_chunks": float(n_chunks),
        "n_boot": float(n_boot),
    }


# ---------------------------------------------------------------------------
# 3. Unified Gen6 Scorecard Metrics (HT-weighted + 9/9 Vertex Pulls + Regimes)
# ---------------------------------------------------------------------------


def _weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray | None = None) -> float:
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return float("nan")
    if weights is None:
        return float(np.quantile(v, q))
    w = np.asarray(weights, dtype=np.float64)
    w = np.clip(w, 0.0, None)
    if w.sum() <= 0.0:
        return float(np.quantile(v, q))
    order = np.argsort(v)
    vs = v[order]
    ws = w[order]
    cdf = np.cumsum(ws) / np.sum(ws)
    idx = int(np.searchsorted(cdf, float(q), side="left"))
    idx = min(max(idx, 0), vs.size - 1)
    return float(vs[idx])


def efficiency_at_fpr(
    scores: np.ndarray,
    is_sig: np.ndarray,
    target_fpr: float,
    *,
    weights: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute exact (optionally HT-weighted) signal efficiency & threshold at `target_fpr` with strict `>`."""
    s = np.asarray(scores, dtype=np.float64)
    sig = np.asarray(is_sig, dtype=bool)
    bg_s = s[~sig]
    sig_s = s[sig]
    if bg_s.size == 0 or sig_s.size == 0:
        return float("nan"), float("nan")
    w = np.asarray(weights, dtype=np.float64) if weights is not None else None
    w_bg = w[~sig] if w is not None else None
    w_sig = w[sig] if w is not None else None
    thr = _weighted_quantile(bg_s, 1.0 - float(target_fpr), w_bg)
    passed = (sig_s > thr).astype(np.float64)
    if w_sig is not None and np.sum(w_sig) > 0.0:
        eff = float(np.sum(passed * w_sig) / np.sum(w_sig))
    else:
        eff = float(np.mean(passed))
    return eff, thr


def compute_scorecard_metrics(
    probs4: np.ndarray,
    scores: np.ndarray,
    label_4: np.ndarray,
    *,
    is_charm_bg: np.ndarray | None = None,
    is_w184: np.ndarray | None = None,
    charm_logit: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    regime_obs_id: np.ndarray | None = None,
    v_pv_mm: np.ndarray | None = None,
    scale_pv_mm: np.ndarray | None = None,
    true_pv_xyz_mm: np.ndarray | None = None,
    v_sv_mm: np.ndarray | None = None,
    scale_sv_mm: np.ndarray | None = None,
    true_sv_xyz_mm: np.ndarray | None = None,
    has_true_sv: np.ndarray | None = None,
    n_ece_bins: int = 15,
    pull_band: tuple[float, float] = (0.85, 1.15),
) -> dict[str, Any]:
    """Compute canonical Gen6 classification, tail-efficiency, calibration, 3-way W184 Charm, and 9/9 PV/SV pull metrics."""
    p4 = np.clip(np.asarray(probs4, dtype=np.float64), 1e-12, 1.0)
    p4 = p4 / np.sum(p4, axis=-1, keepdims=True)
    y4 = np.asarray(label_4, dtype=np.int64)
    sc = np.asarray(scores, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64) if weights is not None else None
    is_tau = y4 == 2

    t_1p, thr_1p = efficiency_at_fpr(sc, is_tau, 0.01, weights=w)
    t_01p, thr_01p = efficiency_at_fpr(sc, is_tau, 0.001, weights=w)

    pred4 = np.argmax(p4, axis=-1)
    recalls = [float(np.mean(pred4[y4 == c] == c)) if np.any(y4 == c) else float("nan") for c in range(4)]
    ba4 = float(np.nanmean(recalls))

    # Non-tau conditional 3-class balanced accuracy cond_BA3 (e / mu / NC)
    non_tau = y4 != 2
    p3 = p4[non_tau][:, [0, 1, 3]]
    y3_map = np.where(y4[non_tau] == 3, 2, y4[non_tau])
    pred3 = np.argmax(p3, axis=-1)
    rec3 = [float(np.mean(pred3[y3_map == c] == c)) if np.any(y3_map == c) else float("nan") for c in range(3)]
    cond_ba3 = float(np.nanmean(rec3))

    nll = float(-np.mean(np.log(p4[np.arange(y4.size), y4])))
    one_hot = np.eye(4, dtype=np.float64)[y4]
    brier = float(np.mean(np.sum((p4 - one_hot) ** 2, axis=-1)))

    # 15-bin ECE
    conf = np.max(p4, axis=-1)
    acc = (pred4 == y4).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_ece_bins) + 1)
    ece = 0.0
    for b in range(int(n_ece_bins)):
        m = (conf > edges[b]) & (conf <= edges[b + 1]) if b > 0 else (conf >= edges[b]) & (conf <= edges[b + 1])
        if np.any(m):
            ece += (np.sum(m) / float(y4.size)) * abs(float(np.mean(acc[m])) - float(np.mean(conf[m])))

    out: dict[str, Any] = {
        "t_at_1pct_fpr": t_1p,
        "thr_1pct_fpr": thr_1p,
        "t_at_0p1pct_fpr": t_01p,
        "thr_0p1pct_fpr": thr_01p,
        "ba4": ba4,
        "cond_ba3": cond_ba3,
        "nll": nll,
        "ece_15bin": float(ece),
        "brier": brier,
    }
    if is_charm_bg is not None:
        hc_bg = np.asarray(is_charm_bg, dtype=bool).reshape(-1)
        w74 = np.ones(y4.size, dtype=bool) if is_w184 is None else np.asarray(is_w184, dtype=bool).reshape(-1)

        # 1. Tau_vs_W184_Charm: y==2 vs (y!=2 & charm & W184) on tau score
        m1_pos = is_tau
        m1_neg = (~is_tau) & hc_bg & w74
        m1 = m1_pos | m1_neg
        if int(np.sum(m1_pos)) >= 2 and int(np.sum(m1_neg)) >= 2:
            dl1 = paired_delong_auroc_test(m1_pos[m1], sc[m1], sc[m1])
            out["Tau_vs_W184_Charm"] = float(dl1["auc_a"])
            out["Tau_vs_W184_Charm_se"] = float(dl1["se_a"])
            out["w184_charm_auroc"] = float(dl1["auc_a"])
            out["w184_charm_auroc_se"] = float(dl1["se_a"])
        else:
            out["Tau_vs_W184_Charm"] = float("nan")
            out["Tau_vs_W184_Charm_se"] = float("nan")
            out["w184_charm_auroc"] = float("nan")
            out["w184_charm_auroc_se"] = float("nan")

        # 2. Charm_Head_AUROC: charm vs light background on W184 using dedicated charm_logit
        m_bg_w = (~is_tau) & w74
        if charm_logit is not None:
            cl = np.asarray(charm_logit, dtype=np.float64).reshape(-1)
            y_ch_w = hc_bg[m_bg_w]
            if int(np.sum(y_ch_w)) >= 2 and int(np.sum(~y_ch_w)) >= 2:
                dl2 = paired_delong_auroc_test(y_ch_w, cl[m_bg_w], cl[m_bg_w])
                out["Charm_Head_AUROC"] = float(dl2["auc_a"])
                out["Charm_Head_AUROC_se"] = float(dl2["se_a"])
            else:
                out["Charm_Head_AUROC"] = float("nan")
                out["Charm_Head_AUROC_se"] = float("nan")

        # 3. Charm_vs_Light_Contam_on_s_tau: charm vs light background on W184 evaluated on s_tau
        y_ch_w = hc_bg[m_bg_w]
        if int(np.sum(y_ch_w)) >= 2 and int(np.sum(~y_ch_w)) >= 2:
            dl3 = paired_delong_auroc_test(y_ch_w, sc[m_bg_w], sc[m_bg_w])
            out["Charm_vs_Light_Contam_on_s_tau"] = float(dl3["auc_a"])
            out["Charm_vs_Light_Contam_on_s_tau_se"] = float(dl3["se_a"])
        else:
            out["Charm_vs_Light_Contam_on_s_tau"] = float("nan")
            out["Charm_vs_Light_Contam_on_s_tau_se"] = float("nan")

    # Regime-sliced Front30_obs metrics
    if regime_obs_id is not None:
        reg = np.asarray(regime_obs_id, dtype=np.int64)
        f30 = reg == 0
        if np.any(f30 & is_tau) and np.any(f30 & (~is_tau)):
            w_f30 = w[f30] if w is not None else None
            out["front30_t_at_1pct_fpr"], _ = efficiency_at_fpr(sc[f30], is_tau[f30], 0.01, weights=w_f30)
            out["front30_t_at_0p1pct_fpr"], _ = efficiency_at_fpr(sc[f30], is_tau[f30], 0.001, weights=w_f30)
            f30_rec = [float(np.mean(pred4[f30 & (y4 == c)] == c)) if np.any(f30 & (y4 == c)) else float("nan") for c in range(4)]
            out["front30_ba4"] = float(np.nanmean(f30_rec))

    # 9/9 Student-t(nu=3) PV / SV resolution & pull calibration metrics (normalized by STUDENT_T3_Q68 = 1.1969!)
    if v_pv_mm is not None and true_pv_xyz_mm is not None:
        dv = np.asarray(v_pv_mm, dtype=np.float64) - np.asarray(true_pv_xyz_mm, dtype=np.float64)
        for ax_i, ax in enumerate(("x", "y", "z")):
            out[f"pv_mae_{ax}_mm"] = float(np.mean(np.abs(dv[:, ax_i])))
            out[f"pv_rmse_{ax}_mm"] = float(np.sqrt(np.mean(dv[:, ax_i] ** 2)))
            if scale_pv_mm is not None:
                sc_pv = np.clip(np.asarray(scale_pv_mm, dtype=np.float64)[:, ax_i], 1e-4, 1e4)
                pull = dv[:, ax_i] / sc_pv
                # Normalized Student-t(nu=3) pull mean & 68%-width (1.000 for calibrated Student-t(nu=3) errors!)
                out[f"pv_pull_mean_{ax}"] = float(np.median(pull))
                out[f"pv_pull_iqr68_{ax}"] = float(
                    0.5 * (np.quantile(pull, 0.8413) - np.quantile(pull, 0.1587)) / STUDENT_T3_Q68
                )
                out[f"pv_pull_p68_{ax}"] = float(np.quantile(np.abs(pull) / STUDENT_T3_Q68, 0.6827))

        if scale_pv_mm is not None and regime_obs_id is not None:
            reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
            sc_pv_all = np.clip(np.asarray(scale_pv_mm, dtype=np.float64), 1e-4, 1e4)
            n_in_band = 0
            n_eval = 0
            lo_b, hi_b = float(pull_band[0]), float(pull_band[1])
            for r_id, r_name in enumerate(PV_REGIME_NAMES):
                m_r = reg == r_id
                if np.any(m_r):
                    dv_r = dv[m_r]
                    sc_r = sc_pv_all[m_r]
                    for ax_i, ax in enumerate(("x", "y", "z")):
                        pull_r = dv_r[:, ax_i] / sc_r[:, ax_i]
                        p68_r = float(np.quantile(np.abs(pull_r) / STUDENT_T3_Q68, 0.6827))
                        iqr68_r = float(
                            0.5 * (np.quantile(pull_r, 0.8413) - np.quantile(pull_r, 0.1587)) / STUDENT_T3_Q68
                        )
                        out[f"pv_pull_reg{r_id}_{ax}"] = p68_r
                        out[f"pv_pull_{r_name}_{ax}"] = p68_r
                        out[f"pv_pull_iqr68_reg{r_id}_{ax}"] = iqr68_r
                        n_eval += 1
                        if lo_b <= p68_r <= hi_b:
                            n_in_band += 1
                else:
                    for ax in ("x", "y", "z"):
                        out[f"pv_pull_reg{r_id}_{ax}"] = float("nan")
                        out[f"pv_pull_{r_name}_{ax}"] = float("nan")
                        out[f"pv_pull_iqr68_reg{r_id}_{ax}"] = float("nan")
            out["n_pulls_in_band"] = int(n_in_band)
            out["n_pulls_evaluated"] = int(n_eval)
            out["passed_9_of_9"] = bool(n_eval == 9 and n_in_band == 9)

    if v_sv_mm is not None and true_sv_xyz_mm is not None and has_true_sv is not None:
        m_sv = np.asarray(has_true_sv, dtype=bool)
        if np.any(m_sv):
            dsv = np.asarray(v_sv_mm, dtype=np.float64)[m_sv] - np.asarray(true_sv_xyz_mm, dtype=np.float64)[m_sv]
            out["sv_mae_3d_mm"] = float(np.mean(np.linalg.norm(dsv, axis=-1)))
            out["sv_n_eval"] = int(np.sum(m_sv))
            for ax_i, ax in enumerate(("x", "y", "z")):
                out[f"sv_mae_{ax}_mm"] = float(np.mean(np.abs(dsv[:, ax_i])))
            if scale_sv_mm is not None or scale_pv_mm is not None:
                sc_src = scale_sv_mm if scale_sv_mm is not None else scale_pv_mm
                sc_sv = np.clip(np.asarray(sc_src, dtype=np.float64)[m_sv], 1e-4, 1e4)
                for ax_i, ax in enumerate(("x", "y", "z")):
                    sv_pull = dsv[:, ax_i] / sc_sv[:, ax_i]
                    out[f"sv_pull_p68_{ax}"] = float(np.quantile(np.abs(sv_pull) / STUDENT_T3_Q68, 0.6827))
    return out


def fit_oof_regime_temperature_scaling(
    logits7: np.ndarray,
    label_4: np.ndarray,
    regime_obs_id: np.ndarray,
    *,
    n_folds: int = 5,
    t_grid: np.ndarray | None = None,
) -> dict[str, Any]:
    """5-fold OOF per-regime 1-scalar temperature scaling (`ECE -> ~0.007`).

    Optimizes 1 positive scalar temperature `T_r` per observable regime `r in {0, 1, 2, 3}`
    minimizing 4-class cross-entropy strictly on the training folds and evaluating calibrated
    probabilities out-of-fold.
    """
    lg = np.asarray(logits7, dtype=np.float64)
    y4 = np.asarray(label_4, dtype=np.int64)
    reg = np.clip(np.asarray(regime_obs_id, dtype=np.int64), 0, 3)
    n_ev = int(lg.shape[0])
    grid = (
        np.asarray(t_grid, dtype=np.float64)
        if t_grid is not None
        else np.exp(np.linspace(math.log(0.4), math.log(2.5), 43))
    )

    def _lg7_to_p4(arr: np.ndarray) -> np.ndarray:
        m = np.max(arr, axis=-1, keepdims=True)
        e = np.exp(arr - m)
        p7 = e / np.sum(e, axis=-1, keepdims=True)
        return np.stack([p7[:, 0], p7[:, 1] + p7[:, 2], p7[:, 3] + p7[:, 4] + p7[:, 5], p7[:, 6]], axis=-1)

    p4_oof = np.zeros((n_ev, 4), dtype=np.float64)
    temps_all: list[list[float]] = []
    fold_ids = np.arange(n_ev) % max(2, int(n_folds))
    for fk in range(max(2, int(n_folds))):
        val_m = fold_ids == fk
        tr_m = ~val_m
        t_fold = [1.0, 1.0, 1.0, 1.0]
        for r in range(4):
            tr_r = tr_m & (reg == r)
            val_r = val_m & (reg == r)
            if int(np.sum(tr_r)) >= 20:
                best_t = 1.0
                best_nll = float("inf")
                lg_tr = lg[tr_r]
                y_tr = y4[tr_r]
                ar_tr = np.arange(y_tr.size)
                for tv in grid:
                    p4_t = np.clip(_lg7_to_p4(lg_tr / tv), 1e-12, 1.0)
                    nll_t = float(-np.mean(np.log(p4_t[ar_tr, y_tr])))
                    if nll_t < best_nll:
                        best_nll = nll_t
                        best_t = float(tv)
                t_fold[r] = best_t
            if np.any(val_r):
                p4_oof[val_r] = _lg7_to_p4(lg[val_r] / t_fold[r])
        temps_all.append(t_fold)

    mean_temps = [float(np.mean([f[r] for f in temps_all])) for r in range(4)]
    return {
        "regime_temperatures": mean_temps,
        "probs4_oof_calibrated": p4_oof,
    }


# ---------------------------------------------------------------------------
# 4. SHA-256 Freeze Manifest Generator (`roadmap/gen6/05` §1.2 & `07` §4.2)
# ---------------------------------------------------------------------------


def _get_git_info(repo_root: Path) -> tuple[str, bool]:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(repo_root), text=True
        ).strip()
        dirty_out = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=str(repo_root), text=True
        ).strip()
        return sha, bool(dirty_out)
    except Exception:
        return "0" * 40, True


def generate_freeze_manifest(
    output_path: str | Path,
    *,
    cfg: Gen6Config,
    artifact_paths: Mapping[str, str | Path],
    signoff_path: str | Path | None = None,
    repo_root: str | Path | None = None,
) -> dict[str, Any]:
    """Generate SHA-256 freeze manifest compatible with `verify_freeze_manifest`."""
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[4]
    git_sha, git_dirty = _get_git_info(root)

    artifacts_sha: dict[str, str] = {}
    for label, p_raw in artifact_paths.items():
        p = Path(p_raw)
        if p.is_file():
            artifacts_sha[str(label)] = compute_file_sha256(p)

    manifest: dict[str, Any] = {
        "git_sha": git_sha,
        "git_dirty": bool(git_dirty),
        "config_sha256": cfg.config_sha256(),
        "tier": cfg.tier,
        "artifacts_sha256": artifacts_sha,
        "fresh_subagent_gate0_signoff_sha256": (
            compute_file_sha256(signoff_path) if signoff_path is not None and Path(signoff_path).is_file() else None
        ),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    return manifest


def _collate_eval_varlen(
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=False)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pinpoint-Gen6 Unified Evaluator, FlopCounterMode Profiler & Freeze Manifest CLI")
    p.add_argument("--config", type=str, required=True, help="Path to Gen6 YAML config.")
    p.add_argument("--ckpt", type=str, default=None, help="Optional trained Stage-1 checkpoint to evaluate.")
    p.add_argument("--phase2-ckpt", type=str, default=None, help="Optional Phase-2 SpectralTailHydraLoRA checkpoint (lora_state_dict) wrapping Stage-1 model.")
    p.add_argument("--eval-shards", type=str, nargs="*", default=None, help="Unsealed evaluation shard dirs (r in 10..11, or r==12 with freeze manifest).")
    p.add_argument("--out-dir", "--output-dir", dest="output_dir", type=str, default=None, help="Optional directory to write scorecard/profile JSON.")
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200, help="Print evaluation progress every N batches.")
    p.add_argument("--max-batches", type=int, default=None)
    p.add_argument("--authorize-gen6-holdout-r12", action="store_true", help="Unlock r==12 ONLY with verified freeze manifest.")
    p.add_argument("--freeze-manifest", type=str, default=None, help="Path to SHA-256 freeze manifest.")
    p.add_argument("--write-freeze-manifest", type=str, default=None, help="Optional output path to write a freeze manifest.")
    p.add_argument("--signoff", "--signoff-json", dest="signoff", type=str, default=None, help="Path to pre_train_audit_signoff.json.")
    return p


def compute_phase2_delta_phi_stats(
    s_np: np.ndarray,
    s_tau: np.ndarray,
    *,
    delta_clip: float = 5.0,
) -> dict[str, float]:
    """Compute Phase-2 tail-refinement health telemetry (`std`, quantiles, saturation, bulk/all std_ratio)."""
    sn = np.asarray(s_np, dtype=np.float64).reshape(-1)
    st = np.asarray(s_tau, dtype=np.float64).reshape(-1)
    dp = sn - st
    if dp.size == 0:
        return {
            "delta_clip": float(delta_clip),
            "std": float("nan"),
            "mean": float("nan"),
            "abs_max": float("nan"),
            "q05": float("nan"),
            "q50": float("nan"),
            "q95": float("nan"),
            "sat_frac": float("nan"),
            "tail_sat_frac": float("nan"),
            "std_ratio_all": float("nan"),
            "std_ratio_bulk": float("nan"),
        }
    sat_thr = 0.9 * float(delta_clip)
    is_sat = np.abs(dp) > sat_thr
    tail_m = st >= -0.30
    bulk_m = st < -0.96
    std_st_all = float(np.std(st))
    std_ratio_all = float(np.std(sn)) / max(std_st_all, 1e-8)
    if int(np.sum(bulk_m)) >= 2:
        std_ratio_bulk = float(np.std(sn[bulk_m])) / max(float(np.std(st[bulk_m])), 1e-8)
    else:
        std_ratio_bulk = std_ratio_all
    tail_sat_frac = float(np.mean(is_sat[tail_m])) if np.any(tail_m) else 0.0
    q05, q50, q95 = np.quantile(dp, [0.05, 0.50, 0.95])
    return {
        "delta_clip": float(delta_clip),
        "std": float(np.std(dp)),
        "mean": float(np.mean(dp)),
        "abs_max": float(np.max(np.abs(dp))),
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
        "sat_frac": float(np.mean(is_sat)),
        "tail_sat_frac": tail_sat_frac,
        "std_ratio_all": float(std_ratio_all),
        "std_ratio_bulk": float(std_ratio_bulk),
    }


def _infer_phase2_wrapper_kwargs(
    p2_ckpt: Any,
    lora_sd: Any,
    raw_yaml: Mapping[str, Any],
    d_trunk: int,
) -> dict[str, Any]:
    """Auto-detect legacy v1 (`trunk_only`) vs Stage 344 v2 (`rich_pre_moe`) wrapper kwargs."""
    s2_cfg = raw_yaml.get("stage2_tail", {}) if isinstance(raw_yaml.get("stage2_tail"), Mapping) else {}
    wmeta = p2_ckpt.get("wrapper_metadata", {}) if isinstance(p2_ckpt, Mapping) else {}
    if not isinstance(wmeta, Mapping):
        wmeta = {}

    rank = int(wmeta.get("rank", s2_cfg.get("rank", 16)))
    n_top_blocks = int(wmeta.get("n_top_blocks", s2_cfg.get("n_top_blocks", 4)))
    max_sn = float(wmeta.get("max_spectral_norm", s2_cfg.get("max_spectral_norm", 0.25)))

    feature_mode: str | None = None
    if isinstance(wmeta.get("feature_mode"), str):
        feature_mode = str(wmeta["feature_mode"])
    elif isinstance(p2_ckpt, Mapping) and isinstance(p2_ckpt.get("feature_mode"), str):
        feature_mode = str(p2_ckpt["feature_mode"])

    use_s_base: bool | None = None
    if "use_s_base" in wmeta:
        use_s_base = bool(wmeta["use_s_base"])
    elif isinstance(p2_ckpt, Mapping) and "use_s_base" in p2_ckpt:
        use_s_base = bool(p2_ckpt["use_s_base"])

    spectral_cap_head: bool | None = None
    if "spectral_cap_head" in wmeta:
        spectral_cap_head = bool(wmeta["spectral_cap_head"])
    elif isinstance(p2_ckpt, Mapping) and "spectral_cap_head" in p2_ckpt:
        spectral_cap_head = bool(p2_ckpt["spectral_cap_head"])

    delta_clip: float | None = None
    if "delta_clip" in wmeta:
        delta_clip = float(wmeta["delta_clip"])
    elif isinstance(p2_ckpt, Mapping) and "delta_clip" in p2_ckpt:
        delta_clip = float(p2_ckpt["delta_clip"])

    if isinstance(lora_sd, Mapping):
        for k, v in lora_sd.items():
            if k.endswith(".lora_a") and isinstance(v, torch.Tensor) and v.ndim == 2:
                rank = int(v.shape[0])
                break
        blk_ids = [
            int(k.split(".")[1])
            for k in lora_sd.keys()
            if k.startswith("top_tail_blocks.") and len(k.split(".")) > 2 and k.split(".")[1].isdigit()
        ]
        if blk_ids:
            n_top_blocks = max(blk_ids) + 1
        if feature_mode is None:
            has_aux = any(k.startswith("aux_proj.") or k.startswith("aux_norm.") for k in lora_sd.keys())
            feature_mode = "rich_pre_moe" if has_aux else "trunk_only"
        if spectral_cap_head is None:
            spectral_cap_head = any(k.startswith("tail_delta_head.0.parametrizations.") for k in lora_sd.keys())
        if use_s_base is None:
            w0 = lora_sd.get(
                "tail_delta_head.0.parametrizations.weight.original",
                lora_sd.get("tail_delta_head.0.weight"),
            )
            if isinstance(w0, torch.Tensor) and w0.ndim == 2:
                use_s_base = int(w0.shape[1]) == (int(d_trunk) + 4 + 1)
            else:
                use_s_base = feature_mode == "trunk_only"

    if feature_mode is None:
        feature_mode = str(s2_cfg.get("feature_mode", "trunk_only"))
    if delta_clip is None:
        delta_clip = 3.0 if feature_mode == "rich_pre_moe" else 5.0
    if use_s_base is None:
        use_s_base = feature_mode == "trunk_only"
    if spectral_cap_head is None:
        spectral_cap_head = feature_mode == "rich_pre_moe"

    return {
        "rank": rank,
        "max_spectral_norm": max_sn,
        "n_top_blocks": n_top_blocks,
        "delta_clip": delta_clip,
        "feature_mode": feature_mode,
        "use_s_base": use_s_base,
        "spectral_cap_head": spectral_cap_head,
    }


@torch.no_grad()
def evaluate_dataset(
    model: nn.Module,
    shard_dirs: Sequence[str | Path],
    *,
    batch_size: int = 16,
    num_workers: int = 0,
    max_batches: int | None = None,
    device: torch.device | str = "cpu",
    amp_dtype: torch.dtype | None = None,
    authorize_gen6_holdout_r12: bool = False,
    freeze_manifest_path: str | Path | None = None,
    log_every: int = 200,
) -> dict[str, Any]:
    """Run pure-observable evaluation over R3 mmap shards and compute full Gen6 scorecard."""
    model.eval()
    dev = torch.device(device)
    use_amp = (amp_dtype in (torch.float16, torch.bfloat16)) and (dev.type == "cuda")
    model_cfg = getattr(model, "cfg", None)
    if model_cfg is None and hasattr(model, "frozen_stage1_model"):
        model_cfg = getattr(model.frozen_stage1_model, "cfg", None)
    if model_cfg is None and hasattr(model, "base_model"):
        model_cfg = getattr(model.base_model, "cfg", None)
    ds = Gen6MmapR3Dataset(
        shard_dirs,
        include_truth=True,
        authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
        freeze_manifest_path=freeze_manifest_path,
        gen7_anchor_routing=bool(getattr(model_cfg, "gen7_anchor_routing", False)),
        gen7_spec_mode=str(getattr(model_cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
        gen74_elliptical_anchor=bool(getattr(model_cfg, "gen74_elliptical_anchor", False)),
    )
    n_workers = int(num_workers)
    loader = DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=False,
        num_workers=n_workers,
        pin_memory=(dev.type == "cuda"),
        persistent_workers=False,
        prefetch_factor=(2 if n_workers > 0 else None),
        collate_fn=_collate_eval_varlen,
    )

    p4_list, lg7_list, sc_list, y4_list, reg_list = [], [], [], [], []
    s_tau_list, dp_list = [], []
    ch_list, w184_list, ch_logit_list, w_ht_list = [], [], [], []
    pv_pred_list, pv_sc_list, pv_true_list = [], [], []
    sv_pred_list, sv_sc_list, sv_true_list, has_sv_list = [], [], [], []
    n_total_ev = len(ds)
    n_seen_ev = 0
    n_log = max(0, int(log_every))
    t0 = time.perf_counter()
    batches_done = 0
    for b_idx, (obs_b, meta_b) in enumerate(loader):
        if max_batches is not None and b_idx >= int(max_batches):
            break
        obs_dev = {
            k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in obs_b.items()
        }
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            out = model(obs_dev, compute_lcag_logits=False) if hasattr(model, "topodecay") else model(obs_dev)
        p4_list.append(out["probs4"].float().cpu().numpy())
        if "logits7" in out:
            lg7_list.append(out["logits7"].float().cpu().numpy())
        sc_list.append(out.get("s_np", out["s_tau"]).float().cpu().numpy())
        if "delta_phi" in out:
            s_tau_list.append(out["s_tau"].float().cpu().numpy())
            dp_list.append(out["delta_phi"].float().cpu().numpy())
        y4_t = meta_b["label_4"] if "label_4" in meta_b else meta_b["y4"]
        y4_np = y4_t.long().cpu().numpy()
        y4_list.append(y4_np)
        reg_list.append(obs_b["regime_obs_id"].long().cpu().numpy())
        if "charm_flag" in meta_b:
            ch_list.append((meta_b["charm_flag"].long().cpu().numpy() > 0) & (y4_np != 2))
        if "is_w184" in meta_b:
            w184_list.append(meta_b["is_w184"].bool().cpu().numpy())
        if "charm_logit" in out:
            ch_logit_list.append(out["charm_logit"].float().cpu().numpy())
        if "ht_weight" in meta_b:
            w_ht_list.append(meta_b["ht_weight"].float().cpu().numpy())
        pv_pred_list.append(out["v_pv_mm"].float().cpu().numpy())
        pv_sc_list.append(out["scale_pv_mm"].float().cpu().numpy())
        pv_key = "vertex_xyz_mm" if "vertex_xyz_mm" in meta_b else ("true_pv_xyz_mm" if "true_pv_xyz_mm" in meta_b else None)
        if pv_key is not None:
            pv_true_list.append(meta_b[pv_key].float().cpu().numpy())
        if "v_sv_mm" in out:
            sv_pred_list.append(out["v_sv_mm"].float().cpu().numpy())
        if "scale_sv_mm" in out:
            sv_sc_list.append(out["scale_sv_mm"].float().cpu().numpy())
        if "true_sv_xyz_mm" in meta_b:
            sv_true_list.append(meta_b["true_sv_xyz_mm"].float().cpu().numpy())
        sv_flag_key = "has_true_sv" if "has_true_sv" in meta_b else ("true_sv_valid" if "true_sv_valid" in meta_b else None)
        if sv_flag_key is not None:
            has_sv_list.append(meta_b[sv_flag_key].bool().cpu().numpy())

        batches_done += 1
        n_seen_ev += int(y4_np.shape[0])
        if n_log > 0 and (batches_done % n_log == 0):
            dt = max(time.perf_counter() - t0, 1e-6)
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Eval/batch] "
                f"batches={batches_done} events={n_seen_ev}/{n_total_ev} "
                f"evt/s={float(n_seen_ev) / dt:.1f}",
                flush=True,
            )

    del loader
    if not p4_list:
        return {}
    dt_tot = max(time.perf_counter() - t0, 1e-6)
    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Eval/done] "
        f"batches={batches_done} events={n_seen_ev}/{n_total_ev} "
        f"elapsed_s={dt_tot:.2f} evt/s={float(n_seen_ev) / dt_tot:.1f}",
        flush=True,
    )
    n_b = len(p4_list)
    sc_cat = np.concatenate(sc_list, axis=0)
    scorecard = compute_scorecard_metrics(
        np.concatenate(p4_list, axis=0),
        sc_cat,
        np.concatenate(y4_list, axis=0),
        is_charm_bg=np.concatenate(ch_list, axis=0) if len(ch_list) == n_b else None,
        is_w184=np.concatenate(w184_list, axis=0) if len(w184_list) == n_b else None,
        charm_logit=np.concatenate(ch_logit_list, axis=0) if len(ch_logit_list) == n_b else None,
        weights=np.concatenate(w_ht_list, axis=0) if len(w_ht_list) == n_b else None,
        regime_obs_id=np.concatenate(reg_list, axis=0),
        v_pv_mm=np.concatenate(pv_pred_list, axis=0),
        scale_pv_mm=np.concatenate(pv_sc_list, axis=0),
        true_pv_xyz_mm=np.concatenate(pv_true_list, axis=0) if len(pv_true_list) == n_b else None,
        v_sv_mm=np.concatenate(sv_pred_list, axis=0) if len(sv_pred_list) == n_b else None,
        scale_sv_mm=np.concatenate(sv_sc_list, axis=0) if len(sv_sc_list) == n_b else None,
        true_sv_xyz_mm=np.concatenate(sv_true_list, axis=0) if len(sv_true_list) == n_b else None,
        has_true_sv=np.concatenate(has_sv_list, axis=0) if len(has_sv_list) == n_b else None,
    )
    if len(dp_list) == n_b and len(s_tau_list) == n_b:
        scorecard["phase2_delta_phi_stats"] = compute_phase2_delta_phi_stats(
            sc_cat,
            np.concatenate(s_tau_list, axis=0),
            delta_clip=float(getattr(model, "delta_clip", 5.0)),
        )
    if len(lg7_list) == n_b and n_seen_ev >= 20:
        lg7_cat = np.concatenate(lg7_list, axis=0)
        y4_cat = np.concatenate(y4_list, axis=0)
        reg_cat = np.concatenate(reg_list, axis=0)
        oof_ts = fit_oof_regime_temperature_scaling(lg7_cat, y4_cat, reg_cat)
        p4_cal = oof_ts["probs4_oof_calibrated"]
        conf_c = np.max(p4_cal, axis=-1)
        acc_c = (np.argmax(p4_cal, axis=-1) == y4_cat).astype(np.float64)
        edges_c = np.linspace(0.0, 1.0, 16)
        ece_c = 0.0
        for b_i in range(15):
            mc = (
                (conf_c > edges_c[b_i]) & (conf_c <= edges_c[b_i + 1])
                if b_i > 0
                else (conf_c >= edges_c[b_i]) & (conf_c <= edges_c[b_i + 1])
            )
            if np.any(mc):
                ece_c += (np.sum(mc) / float(y4_cat.size)) * abs(float(np.mean(acc_c[mc])) - float(np.mean(conf_c[mc])))
        scorecard["oof_regime_temperatures"] = oof_ts["regime_temperatures"]
        scorecard["ece_15bin_oof_calibrated"] = float(ece_c)
    return scorecard


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    guard = Gen6SealAuditGuard(
        authorize_gen6_holdout_r12=bool(args.authorize_gen6_holdout_r12),
        freeze_manifest_path=args.freeze_manifest,
    )
    with guard:
        cfg, raw_yaml = load_gen6_yaml_bundle(args.config)
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        amp_dtype = select_gen6_amp_dtype(dev)
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        if args.ckpt is not None and Path(args.ckpt).is_file():
            raw_ckpt = torch.load(args.ckpt, map_location=dev, weights_only=False)
            sd = raw_ckpt["model_state_dict"] if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt else raw_ckpt
            model.load_state_dict(sd, strict=False)

        eval_model: nn.Module = model
        phase2_loaded = False
        phase2_meta: dict[str, Any] | None = None
        if args.phase2_ckpt is not None and Path(args.phase2_ckpt).is_file():
            p2_ckpt = torch.load(args.phase2_ckpt, map_location=dev, weights_only=False)
            lora_sd = (
                p2_ckpt["lora_state_dict"]
                if isinstance(p2_ckpt, dict) and "lora_state_dict" in p2_ckpt
                else p2_ckpt
            )
            w_kwargs = _infer_phase2_wrapper_kwargs(p2_ckpt, lora_sd, raw_yaml, int(cfg.d_fuse))
            wrapper = SpectralTailHydraLoRAWrapper(model, **w_kwargs).to(dev)
            wrapper.load_state_dict(lora_sd, strict=False)
            eval_model = wrapper
            phase2_loaded = True
            phase2_meta = wrapper.wrapper_metadata()

        bsz = int(args.batch_size)
        # Active-silicon profiling batch (with uint16 col/row & real clusters — NEVER 0 clusters!)
        active_batch = make_synthetic_gen6_batch(
            batch_size=bsz,
            clusters_per_event=64,
            bars_per_event=64,
            n_spec_slots=(96 if cfg.gen7_spec_mode == "stratified_96_multitrk" else 32),
            device=dev,
            seed=42,
            scatter_cal_grid=True,
        )
        result: dict[str, Any] = profile_model_efficiency(eval_model, active_batch, amp_dtype=amp_dtype)
        result["phase2_loaded"] = phase2_loaded
        if phase2_meta is not None:
            result["phase2_wrapper_metadata"] = phase2_meta

        if args.eval_shards:
            scorecard = evaluate_dataset(
                eval_model,
                args.eval_shards,
                batch_size=bsz,
                num_workers=int(args.num_workers),
                max_batches=args.max_batches,
                device=dev,
                amp_dtype=amp_dtype,
                authorize_gen6_holdout_r12=bool(args.authorize_gen6_holdout_r12),
                freeze_manifest_path=args.freeze_manifest,
                log_every=int(args.log_every),
            )
            result["scorecard"] = scorecard
            if phase2_loaded and "phase2_delta_phi_stats" in scorecard:
                result["phase2_delta_phi_stats"] = scorecard["phase2_delta_phi_stats"]

        if args.write_freeze_manifest is not None:
            art_paths: dict[str, str | Path] = {"config": args.config}
            if args.ckpt is not None:
                art_paths["model_ckpt"] = args.ckpt
            if args.phase2_ckpt is not None:
                art_paths["phase2_ckpt"] = args.phase2_ckpt
            result["freeze_manifest"] = generate_freeze_manifest(
                args.write_freeze_manifest,
                cfg=cfg,
                artifact_paths=art_paths,
                signoff_path=args.signoff,
            )

        if args.output_dir is not None:
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "eval_profile.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result


if __name__ == "__main__":
    main()
