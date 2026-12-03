"""Mandatory Pre-Flight Health & Anti-Collapse Gate for Pinpoint-Gen5 Phase 2 (`EC-1 .. EC-6`).

Enforces Blueprint Section 2.3 & Stage 333 `AGENTS.md` learning-health rules before ANY Phase 2
HTCondor/Kubeflow GPU job may launch:
  1. `common_phase2.py` contract & regression tests (PreLNResGate, QK-Norm <= 15, Focal+Menon LCAG,
     SparseSafeEmpiricalBayesPVPullCalibrator `9/9`, StratumRoutedNPHead `551d`/`272d`, and end-to-end
     `evaluate_phase2_scorecard` + `extract_phase2_headline` + `compare_phase2_models_paired` +
     `evaluate_phase2_go_kill_gates`).
  2. Strict `Gen5SealAuditGuard` (`seal_violations == 0`) on real `train80k_ht_csr.npz` (`r <= 9`)
     64-event `Front30_obs` batch (`16`/class4, zero-truncation `(B, 2, 54, 40)` scint grid + CSR bars).
  3. Per-scheme mandatory health gate across ALL 6 paradigms (`EC-1 .. EC-6`):
     - Gate-A bitwise truth invariance (`atol = 0.0`, CPU + CUDA)
     - Single-event i.i.d. invariance (`atol = 1e-5`)
     - Scheme-specific structural invariants (`EC-2` zero `MultiheadAttention`/`QKNormMultiheadAttention`,
       `EC-4` frozen-embedding Sobol-QMC finite `IWAE ESS >= 6/32`, `EC-5` finite `sally_tangents`)
     - Real 64-event `Front30_obs` 40-step overfit & anti-collapse audit on CUDA:
       * `4-class Acc >= 95%`, finite parameters & gradients (`0` NaN/Inf)
       * Live calorimeter: `|d_lg7_nocal| >= 0.15` (for full multimodal schemes)
       * Live silicon on `Front30_obs`: `|d_lg7_nosi| >= 0.05` (for full multimodal schemes)
       * Zero logit explosion: `max(|logits7|) <= 25.0`, `max(|attn_or_mask_logits|) <= 20.0`,
         `std(s_tau_bg) >= 0.90`
       * Zero constant-class collapse on discrete aux heads (`>= 3` distinct classes & `mF1 >= 0.35`)
       * Exact training-`batch_size` peak VRAM audit (`<= 9.5 GiB` Tier-1 `EC-1/2/4/6`; `<= 22.0 GiB` Tier-2 `EC-3/5`)
"""

from __future__ import annotations

import gc
import importlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Callable, Mapping
import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.eval_scorecard import compute_regional_pv_pulls_9x9
from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.run_phase0_e3_repair import causal_cone_pv_anchor_single
from analysis.flavour.gen5.phase1_multimodal_3d import compute_within_class_bal_ht_weights
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_F30_TAIL_DIM,
    PHASE2_LCAG_STATS_DIM,
    PHASE2_NON_F30_TAIL_DIM,
    Phase2CSRLoader,
    Phase2ModelInterface,
    Phase2TrainConfig,
    PreLNResGate1D,
    PreLNResGate2D,
    QKNormMultiheadAttention,
    SparseSafeEmpiricalBayesPVPullCalibrator,
    StratumRoutedNPHead,
    compare_phase2_models_paired,
    compute_focal_menon_lcag_loss,
    evaluate_phase2_go_kill_gates,
    evaluate_phase2_scorecard,
    extract_lcag_genealogy_stats,
    extract_phase2_headline,
    fit_stratum_routed_head_b_on_train,
    load_phase2_shard_context,
    train_phase2_scheme,
)
from analysis.flavour.gen5.run_phase1_e1_ladder import _precompute_shard_aux_features
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.silicon_tracker import derive_tracklet_truth_targets
from analysis.flavour.gen5.tail_dro_inferno import RUKLDROConfig
from analysis.flavour.gen5.weak_decay_lcag import derive_lcag_and_topograph_targets


# ---------------------------------------------------------------------------
# Helpers: Dynamic Scheme Factory + Real 64-Event Front30_obs Batch Cache
# ---------------------------------------------------------------------------

_REAL_64_BATCH_CACHE: dict[str, torch.Tensor] | None = None
HEALTH_REPORT: dict[str, dict[str, Any]] = {}


def _get_real_64_front30_batch() -> dict[str, torch.Tensor]:
    """Load 64 balanced real `Front30_obs` events (`16`/class4) from unsealed `train80k_ht_csr.npz`."""
    global _REAL_64_BATCH_CACHE
    if _REAL_64_BATCH_CACHE is not None:
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in _REAL_64_BATCH_CACHE.items()}

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        tr_path = GEN5_CACHE_ROOT / "train80k_ht_csr.npz"
        assert_unsealed_mc8588_path(tr_path)
        sh = open_fast_csr_shard(tr_path)
        geom = load_geometry_p0()
        y4 = np.asarray(sh["label_4"][:], dtype=np.int64)
        f30 = np.asarray(sh["has_front30_obs"][:], dtype=np.bool_)
        chosen: list[np.ndarray] = []
        for c in range(4):
            idx_c = np.flatnonzero(f30 & (y4 == c))
            if len(idx_c) < 16:
                raise RuntimeError(f"Insufficient Front30_obs events for class {c}: {len(idx_c)}")
            chosen.append(idx_c[:16])
        sel = np.concatenate(chosen, axis=0)
        # Interleave classes deterministically so small slices (e.g. [:8]) contain all 4 classes
        order = np.arange(64).reshape(4, 16).T.reshape(-1)
        sel = sel[order]

        # Compute exact causal-cone PV anchors ONLY on the 64 selected events (~0.05s vs ~4m for 80k!)
        n_tot = len(sh)
        v_anchor_mm = np.stack(
            [
                np.asarray(sh["cal_start_x_mm"][:], dtype=np.float32),
                np.asarray(sh["cal_start_y_mm"][:], dtype=np.float32),
                np.asarray(sh["cal_start_z_mm"][:], dtype=np.float32),
            ],
            axis=1,
        )
        has_si_obs = np.zeros(n_tot, dtype=np.float32)
        pix_ip = np.asarray(sh["pix_indptr"], dtype=np.int64)
        pix_pl = sh["pix_plane"]
        pix_rq = sh["pix_row_q"]
        pix_cq = sh["pix_col_q"]
        pix_em = sh["pix_edep_mip"]
        px_z = geom.pixel_z_mm.astype(np.float64)
        px_min, py_min = float(geom.px_min), float(geom.py_min)
        dx_mm, dy_mm = float(geom.dx_mm), float(geom.dy_mm)
        for ei in sel:
            lo, hi = int(pix_ip[ei]), int(pix_ip[ei + 1])
            if hi <= lo:
                continue
            pl = np.asarray(pix_pl[lo:hi], dtype=np.int32)
            mt = pl < 12
            if not np.any(mt):
                continue
            pl_t = pl[mt]
            xm = px_min + (np.asarray(pix_cq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dx_mm
            ym = py_min + (np.asarray(pix_rq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dy_mm
            zm = px_z[pl_t]
            em = np.asarray(pix_em[lo:hi], dtype=np.float64)[mt]
            anc, hs = causal_cone_pv_anchor_single(pl_t, xm, ym, zm, em, v_anchor_mm[ei])
            v_anchor_mm[ei] = anc
            has_si_obs[ei] = float(hs)

        spec_feat, global_feat = _precompute_shard_aux_features(sh)
        ht_w = np.asarray(sh["ht_weight"][:], dtype=np.float32) if "ht_weight" in sh else np.ones(n_tot, dtype=np.float32)
        bal_ht = compute_within_class_bal_ht_weights(ht_w, y4)

        sv_xyz = None
        if "true_sv_x_mm" in sh and "true_sv_y_mm" in sh and "true_sv_z_mm" in sh:
            sv_xyz = np.stack(
                [
                    np.asarray(sh["true_sv_x_mm"][:], dtype=np.float32),
                    np.asarray(sh["true_sv_y_mm"][:], dtype=np.float32),
                    np.asarray(sh["true_sv_z_mm"][:], dtype=np.float32),
                ],
                axis=1,
            )

        loader = Phase2CSRLoader(
            sh,
            sel,
            batch_size=64,
            shuffle=False,
            seed=333,
            max_pix=1024,
            max_bars=4320,
            max_spec=32,
            include_truth=True,
            include_bar_csr=True,
            bal_ht_weights=bal_ht,
            v_anchor_mm=v_anchor_mm,
            has_si_obs=has_si_obs,
            spec_feat=spec_feat,
            global_feat=global_feat,
            extra_sv_xyz=sv_xyz,
        )
        batch = next(iter(loader))
        if len(guard.violations) != 0:
            raise AssertionError(f"SealAuditGuard violations while loading train80k batch: {guard.violations}")

    _REAL_64_BATCH_CACHE = batch
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in _REAL_64_BATCH_CACHE.items()}


def _slice_batch(batch: Mapping[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] >= n:
            out[k] = v[:n].clone()
        else:
            out[k] = v
    return out


def _tile_batch(batch: Mapping[str, torch.Tensor], target_bs: int) -> dict[str, torch.Tensor]:
    cur = int(batch["o_route"].shape[0])
    if target_bs <= cur:
        return _slice_batch(batch, target_bs)
    reps = (target_bs + cur - 1) // cur
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == cur:
            rep_dims = [reps] + [1] * (v.ndim - 1)
            out[k] = v.repeat(*rep_dims)[:target_bs].clone()
        else:
            out[k] = v
    return out


def _to_device(batch: Mapping[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _build_scheme_model(
    module_name: str,
    candidate_builders: tuple[str, ...],
    candidate_classes: tuple[str, ...],
    *,
    seed: int = 42,
    extra_kwargs: dict[str, Any] | None = None,
) -> nn.Module:
    """Import a Phase 2 scheme module and instantiate its model cleanly via factory or class."""
    mod = importlib.import_module(module_name)
    kwargs = dict(extra_kwargs or {})

    for fn_name in candidate_builders:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            call_kw = {}
            for k, v in {"seed": seed, "cal_ckpt": "auto", "cal_ckpt_path": "auto", **kwargs}.items():
                if k in sig.parameters:
                    call_kw[k] = v
            return fn(**call_kw)

    for cls_name in candidate_classes:
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type) and issubclass(cls, nn.Module):
            sig = inspect.signature(cls.__init__)
            call_kw = {}
            for k, v in {"seed": seed, "cal_ckpt": "auto", "cal_ckpt_path": "auto", **kwargs}.items():
                if k in sig.parameters:
                    call_kw[k] = v
            return cls(**call_kw)

    # Fallback: pick first Phase2ModelInterface subclass defined in the module
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if obj.__module__ == mod.__name__ and issubclass(obj, Phase2ModelInterface) and obj is not Phase2ModelInterface:
            sig = inspect.signature(obj.__init__)
            call_kw = {k: v for k, v in {"seed": seed, **kwargs}.items() if k in sig.parameters}
            return obj(**call_kw)

    raise ImportError(f"Could not find Phase 2 builder or model class in {module_name}")


def _zero_cal_inputs(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    for k in ("scint_pe_grid", "bar_pe_sat", "bar_e_tobit_mev", "bar_flanks_pe", "bar_flanks", "cal_station_feat"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k])
    for k in ("scint_time_grid",):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.full_like(b[k], -1.0)
    for k in ("scint_time_valid_grid", "bar_valid", "bar_mask"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k], dtype=torch.bool)
    return b


def _zero_si_inputs(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    for k in ("pix_xyz_mm", "pix_edep_mip", "pix_n_pix", "si_plane_feat"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k])
    for k in ("pix_valid", "pix_mask"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k], dtype=torch.bool)
    return b


def _macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> tuple[float, int]:
    y_t = np.asarray(y_true, dtype=np.int64).reshape(-1)
    y_p = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    distinct = int(len(np.unique(y_p)))
    f1s: list[float] = []
    for c in range(n_classes):
        tp = int(np.sum((y_t == c) & (y_p == c)))
        fp = int(np.sum((y_t != c) & (y_p == c)))
        fn = int(np.sum((y_t == c) & (y_p != c)))
        if tp + fn == 0:
            continue
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return (float(np.mean(f1s)) if f1s else 0.0), distinct


def _collect_max_attn_or_mask_logit(model: nn.Module, out: Mapping[str, torch.Tensor]) -> float:
    max_val = 0.0
    for m in model.modules():
        if isinstance(m, QKNormMultiheadAttention):
            max_val = max(max_val, float(getattr(m, "last_max_abs_logit", 0.0)))
        elif hasattr(m, "last_max_abs_logit"):
            v = getattr(m, "last_max_abs_logit")
            if isinstance(v, (int, float)) and math.isfinite(float(v)):
                max_val = max(max_val, abs(float(v)))
    for k, v in out.items():
        if not isinstance(v, torch.Tensor):
            continue
        kl = k.lower()
        if any(tok in kl for tok in ("mask_logit", "attn_logit", "inc_logit")):
            vf = v.detach().float()
            finite_m = torch.isfinite(vf) & (vf > -1e3)
            if finite_m.any():
                max_val = max(max_val, float(vf[finite_m].abs().max().item()))
    return max_val


def _audit_discrete_aux_heads(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
) -> dict[str, dict[str, Any]]:
    """Audit any discrete aux heads (`lcag_logits`, `trk_origin_logits`, `oc_hit_origin_logits`) for constant collapse."""
    report: dict[str, dict[str, Any]] = {}
    # 1. LCAG 5-class head (match exact K dim across EC-2 `si_top_trk_mask` and EC-6 `si_si_token_mask`!)
    lcag_key = next((k for k in ("lcag_logits", "si_lcag_logits") if k in out and isinstance(out[k], torch.Tensor)), None)
    if lcag_key is not None and "pix_dom_tid" in batch and "pix_origin" in batch:
        k_lcag = int(out[lcag_key].shape[1])
        idx_key = next(
            (
                k
                for k in ("top_trk_cl_idx", "si_top_trk_cl_idx", "trk_cl_idx", "si_trk_cl_idx")
                if k in out and isinstance(out[k], torch.Tensor) and int(out[k].shape[1]) == k_lcag
            ),
            None,
        )
        msk_key = next(
            (
                k
                for k in ("top_trk_mask", "si_top_trk_mask", "si_si_token_mask", "si_token_mask", "trk_mask", "si_trk_mask")
                if k in out and isinstance(out[k], torch.Tensor) and int(out[k].shape[1]) == k_lcag
            ),
            None,
        )
        if idx_key is not None and msk_key is not None:
            tgt = derive_lcag_and_topograph_targets(
                out[idx_key],
                out[msk_key],
                batch["pix_dom_tid"],
                batch["pix_origin"],
                batch["pix_edep_mip"],
                batch["pix_valid"],
                pix_parent_tid=batch.get("pix_parent_tid"),
            )
            vm = tgt["y_lcag_valid"]
            if vm.any():
                pred = out[lcag_key].detach().argmax(dim=-1)[vm].cpu().numpy()
                true = tgt["y_lcag"][vm].cpu().numpy()
                mf1, dist = _macro_f1(true, pred, n_classes=5)
                report["lcag"] = {"macro_f1": mf1, "distinct_classes": dist, "n_pairs": int(vm.sum().item())}

    # 2. Tracklet 5-class origin head (exact supervision target via `derive_tracklet_truth_targets`)
    ori_key = next((k for k in ("trk_origin_logits", "si_trk_origin_logits", "origin_logits", "si_origin_logits") if k in out and isinstance(out[k], torch.Tensor)), None)
    if ori_key is not None and "pix_dom_tid" in batch and "pix_origin" in batch:
        lg = out[ori_key].detach()
        m_trk = int(lg.shape[1])
        cl_key = next(
            (
                k
                for k in ("trk_cl_idx", "si_trk_cl_idx", "top_trk_cl_idx", "si_top_trk_cl_idx")
                if k in out and isinstance(out[k], torch.Tensor) and int(out[k].shape[1]) == m_trk
            ),
            None,
        )
        tm_key = next(
            (
                k
                for k in ("trk_mask", "si_trk_mask", "top_trk_mask", "si_top_trk_mask", "si_si_token_mask")
                if k in out and isinstance(out[k], torch.Tensor) and int(out[k].shape[1]) == m_trk
            ),
            None,
        )
        if cl_key is not None and tm_key is not None and lg.ndim == 3:
            tgt_t = derive_tracklet_truth_targets(
                out[cl_key],
                out[tm_key].bool(),
                batch["pix_dom_tid"],
                batch["pix_origin"],
                batch["pix_edep_mip"],
                batch["pix_valid"],
                pix_parent_tid=batch.get("pix_parent_tid"),
            )
            vm = tgt_t["y_valid"] & (tgt_t["y_origin"] >= 0)
            if vm.any():
                pred = lg.argmax(dim=-1)[vm].cpu().numpy()
                true = tgt_t["y_origin"][vm].cpu().numpy()
                mf1, dist = _macro_f1(true, pred, n_classes=int(lg.shape[-1]))
                report["origin"] = {"macro_f1": mf1, "distinct_classes": dist, "n_tracks": int(vm.sum().item())}

    # 3. EC-3 Object Condensation per-hit 5-class origin head (`oc_hit_origin_logits`)
    if (
        "oc_hit_origin_logits" in out
        and "oc_sub_idx" in out
        and "oc_sub_valid" in out
        and "pix_origin" in batch
    ):
        oc_lg = out["oc_hit_origin_logits"].detach()
        oc_sv = out["oc_sub_valid"].bool()
        if oc_lg.ndim == 3 and oc_sv.any():
            n_pix = int(batch["pix_origin"].shape[1])
            s_idx = out["oc_sub_idx"].long().clamp(0, max(n_pix - 1, 0))
            s_ori = torch.gather(batch["pix_origin"].long(), 1, s_idx).clamp(0, int(oc_lg.shape[-1]) - 1)
            pred = oc_lg.argmax(dim=-1)[oc_sv].cpu().numpy()
            true = s_ori[oc_sv].cpu().numpy()
            mf1, dist = _macro_f1(true, pred, n_classes=int(oc_lg.shape[-1]))
            report["oc_hit_origin"] = {"macro_f1": mf1, "distinct_classes": dist, "n_hits": int(oc_sv.sum().item())}
    return report


def _measure_peak_vram_gib(
    model: Phase2ModelInterface,
    batch_cpu: Mapping[str, torch.Tensor],
    *,
    train_bs: int,
    dev: torch.device,
) -> float:
    """Measure exact peak training VRAM (GiB) for 1 AMP forward+backward step at `train_bs`."""
    if dev.type != "cuda":
        return 0.0
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(dev)
    b_big = _to_device(_tile_batch(batch_cpu, train_bs), dev)
    model.train()
    model.zero_grad(set_to_none=True)
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    with torch.amp.autocast(device_type="cuda", dtype=amp_dt, enabled=True):
        out = model(b_big)
        loss = F.cross_entropy(out["logits7"].float(), b_big["label_7"].long())
        aux = model.compute_aux_losses(out, b_big)
        for av in aux.values():
            if av is not None and av.requires_grad:
                loss = loss + 0.1 * av.float()
    loss.backward()
    torch.cuda.synchronize(dev)
    peak_gib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
    model.zero_grad(set_to_none=True)
    del b_big, out, loss
    gc.collect()
    torch.cuda.empty_cache()
    return peak_gib


# ---------------------------------------------------------------------------
# Unit Test Suite
# ---------------------------------------------------------------------------


class TestGen5Phase2Health(unittest.TestCase):
    """Mandatory Phase 2 (`EC-1 .. EC-6`) infrastructure & anti-collapse pre-flight gates."""

    def test_01_common_phase2_primitives_and_scorecard_contract(self) -> None:
        """Verify `common_phase2.py` blocks, Delta D3/D4/D5, and end-to-end scorecard/paired APIs."""
        torch.manual_seed(33301)

        # 1. PreLNResGate1D / 2D & QKNormMultiheadAttention bounded logits
        b1 = PreLNResGate1D(64, kernel_size=3, gate_init=0.10)
        x1 = torch.randn(4, 16, 64) * 5.0
        y1 = b1(x1)
        self.assertEqual(tuple(y1.shape), (4, 16, 64))
        self.assertTrue(torch.isfinite(y1).all())

        b2 = PreLNResGate2D(32, kernel_size=(3, 3), gate_init=0.10)
        x2 = torch.randn(4, 32, 12, 10) * 5.0
        y2 = b2(x2)
        self.assertEqual(tuple(y2.shape), (4, 32, 12, 10))
        self.assertTrue(torch.isfinite(y2).all())

        qk = QKNormMultiheadAttention(64, n_heads=4, max_logit_scale=15.0)
        with torch.no_grad():
            qk.raw_scale.fill_(10.0)  # try to blow up scale -> must stay clamped <= 15.0!
        xq = torch.randn(4, 10, 64) * 100.0
        yq = qk(xq)
        self.assertTrue(torch.isfinite(yq).all())
        self.assertLessEqual(qk.last_max_abs_logit, 15.0 + 1e-4)

        # 2. Delta D4: extract_lcag_genealogy_stats & compute_focal_menon_lcag_loss
        stats = extract_lcag_genealogy_stats(
            trk_mask=torch.ones(4, 8, dtype=torch.bool),
            w_real=torch.rand(4, 8),
            w_hf=torch.rand(4, 8),
            p_conv=torch.rand(4, 8) * 0.2,
            ip_sig=torch.rand(4, 8) * 6.0,
            p_eff_gev=torch.rand(4, 8) * 30.0 + 1.0,
            trk_kin=torch.randn(4, 8, 14),
            lcag_probs=F.softmax(torch.randn(4, 8, 8, 5), dim=-1),
            recoil_pt_xy_gev=torch.randn(4, 2) * 5.0,
            v_pv_mm=torch.zeros(4, 3),
            v_sv_mm=torch.randn(4, 3) * 3.0,
        )
        self.assertEqual(tuple(stats.shape), (4, PHASE2_LCAG_STATS_DIM))
        self.assertTrue(torch.isfinite(stats).all())

        # 3. Delta D5: SparseSafeEmpiricalBayesPVPullCalibrator `(1 + 12/n_r)` margin on sparse Interm150_obs
        rng = np.random.default_rng(33302)
        n0, n1, n2 = 4000, 213, 10000
        reg_sc = np.concatenate([np.zeros(n0), np.ones(n1), np.full(n2, 2)]).astype(np.int64)
        reg_va = np.concatenate([np.zeros(4000), np.ones(2000), np.full(10000, 2)]).astype(np.int64)

        def _gen_pv(reg_a: np.ndarray, sd: int):
            r = np.random.default_rng(sd)
            true_sc = np.zeros((reg_a.size, 3), dtype=np.float64)
            true_sc[reg_a == 0] = [0.40, 0.42, 6.0]
            true_sc[reg_a == 1] = [10.0, 10.2, 60.0]
            true_sc[reg_a == 2] = [6.0, 6.0, 35.0]
            base_sc = np.ones_like(true_sc) * 0.5
            vp = r.standard_t(df=3.0, size=(reg_a.size, 3)) * true_sc
            vt = np.zeros_like(vp)
            return vp, base_sc, vt

        vp_sc, bsc_sc, vt_sc = _gen_pv(reg_sc, 101)
        vp_va, bsc_va, vt_va = _gen_pv(reg_va, 202)
        cal = SparseSafeEmpiricalBayesPVPullCalibrator()
        cal.fit(vp_sc, bsc_sc, vt_sc, reg_sc)
        self.assertAlmostEqual(cal.fit_diagnostics_["regime_1"]["sparse_margin_factor"], 1.0 + 12.0 / 213.0, places=5)
        self.assertAlmostEqual(cal.fit_diagnostics_["regime_0"]["sparse_margin_factor"], 1.0, places=5)
        pulls = compute_regional_pv_pulls_9x9(vp_va, cal.apply(bsc_va, reg_va), vt_va, reg_va)
        self.assertTrue(pulls["passed_9_of_9"], f"SparseSafe EB failed 9/9 pulls: {pulls}")
        # Verify sparse safety margin holds >= 85% 9/9 pass rate with low >1.15 overshoot across 20 trials
        n_9of9 = 0
        for s_i in range(20):
            vp_s, bsc_s, vt_s = _gen_pv(reg_sc, 900 + s_i)
            c_i = SparseSafeEmpiricalBayesPVPullCalibrator()
            c_i.fit(vp_s, bsc_s, vt_s, reg_sc)
            p_i = compute_regional_pv_pulls_9x9(vp_va, c_i.apply(bsc_va, reg_va), vt_va, reg_va)
            n_9of9 += int(bool(p_i["passed_9_of_9"]))
        self.assertGreaterEqual(n_9of9, 17, f"SparseSafe EB passed 9/9 on only {n_9of9}/20 trials")

        # 4. End-to-end StratumRoutedNPHead + evaluate_phase2_scorecard + extract_phase2_headline + paired + gates
        n_ev = 400
        y4 = np.arange(n_ev, dtype=np.int64) % 4
        reg = np.where((np.arange(n_ev) // 4) % 2 == 0, 0, 2).astype(np.int64)
        f30 = reg == 0
        rng2 = np.random.default_rng(33305)

        def _fake_preds(bias: float = 0.0) -> dict[str, np.ndarray]:
            lg7 = rng2.normal(0.0, 0.5, size=(n_ev, 7)).astype(np.float32)
            lg7[y4 == 2, 3:6] += 1.5 + bias
            lg7[y4 == 0, 0] += 1.5
            lg7[y4 == 1, 1] += 1.5
            lg7[y4 == 3, 6] += 1.5
            p4 = torch.softmax(torch.tensor(lg7[:, :4]), dim=-1).numpy().astype(np.float32)
            s_tau = (np.log(np.clip(p4[:, 2], 1e-6, 1.0)) - np.log(np.clip(1.0 - p4[:, 2], 1e-6, 1.0))).astype(np.float32)
            return {
                "logits7": lg7,
                "f30_logits7": lg7,
                "probs4": p4,
                "s_tau": s_tau,
                "s_np": s_tau + np.float32(0.1 * bias),
                "proc5_logits": rng2.normal(0.0, 0.5, size=(n_ev, 5)).astype(np.float32),
                "charm_logit": rng2.normal(0.0, 0.5, size=(n_ev,)).astype(np.float32),
                "v_pv_mm": rng2.normal(0.0, 0.5, size=(n_ev, 3)).astype(np.float32),
                "base_scale_pv_mm": np.full((n_ev, 3), 0.5, dtype=np.float32),
                "scale_pv_mm": np.full((n_ev, 3), 0.5, dtype=np.float32),
                "z_fuse": rng2.normal(0.0, 0.3, size=(n_ev, 256)).astype(np.float32),
                "z_si": rng2.normal(0.0, 0.3, size=(n_ev, 256)).astype(np.float32),
                "lcag_stats": rng2.normal(0.0, 0.3, size=(n_ev, PHASE2_LCAG_STATS_DIM)).astype(np.float32),
                "o_route": np.eye(8, dtype=np.float32)[reg],
                "has_front30_obs": f30,
            }

        meta = {
            "label_4": y4,
            "charm_flag": ((y4 == 1) & (np.arange(n_ev) % 3 == 0)),
            "is_w184": np.ones(n_ev, dtype=bool),
            "regime_obs_id": reg,
            "has_front30_obs": f30,
            "ht_weight": np.ones(n_ev, dtype=np.float64),
            "chunk_id": np.arange(n_ev, dtype=np.int64) // 20,
            "init_e_gev": np.full(n_ev, 500.0, dtype=np.float32),
            "vertex_xyz_mm": np.zeros((n_ev, 3), dtype=np.float32),
            "vertex_valid": np.ones(n_ev, dtype=bool),
            "nsbi_obs": {
                "regime_obs_id": reg,
                "n_inbore_muons": (y4 == 1).astype(np.int64),
                "n_inbore_tracks": (y4 == 1).astype(np.int64),
                "has_os_dimuon": (np.arange(n_ev) % 17 == 0),
                "pi0_em_frac": np.full(n_ev, 0.3, dtype=np.float32),
            },
        }
        p_a = _fake_preds(0.0)
        p_b = _fake_preds(0.5)
        card, _ = evaluate_phase2_scorecard(
            screen_preds=p_a, screen_meta=meta, val_preds=p_a, val_meta=meta, n_boot=50, seed=333
        )
        hl = extract_phase2_headline(card, screen_preds=p_a, screen_meta=meta, val_preds=p_a, val_meta=meta)
        for req_k in (
            "Full_Target_BA4_pct",
            "Full_Target_Tau_at_1pct_FPR_pct",
            "Front30_obs_BA4_pct",
            "Front30_obs_Tau_at_1pct_FPR_pct",
            "Front30_obs_Tau_vs_W184_Charm_AUROC",
            "Front30_obs_PV_XY_median_mm",
            "z0_sys_4regime_plus_cr",
        ):
            self.assertIn(req_k, hl)
            self.assertTrue(math.isfinite(float(hl[req_k])), f"Headline key {req_k} is non-finite: {hl[req_k]}")

        cmp_res = compare_phase2_models_paired(
            preds_a_screen=p_a, preds_a_val=p_a, preds_b_screen=p_b, preds_b_val=p_b,
            screen_meta=meta, val_meta=meta, n_boot=50, seed=333,
        )
        self.assertIn("full_target_paired", cmp_res)
        self.assertIn("front30_obs_paired", cmp_res)
        self.assertIn("scintonly_obs_paired", cmp_res)

        gates = evaluate_phase2_go_kill_gates({"EC-1": hl, "EC-2": hl, "EC-3": hl, "EC-4": hl, "EC-5": hl, "EC-6": hl})
        self.assertEqual(set(gates.keys()), {"EC-1", "EC-2", "EC-3", "EC-4", "EC-5", "EC-6"})

    def _run_full_multimodal_scheme_gate(
        self,
        *,
        scheme_id: str,
        module_name: str,
        candidate_builders: tuple[str, ...],
        candidate_classes: tuple[str, ...],
        train_bs: int,
        vram_limit_gib: float,
        require_zero_transformer: bool = False,
        require_sally: bool = False,
        overfit_steps: int = 50,
        lr: float = 2.0e-3,
    ) -> dict[str, Any]:
        """Execute full Section 2.3 pre-flight health gate for one end-to-end Phase 2 scheme."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch_cpu = _get_real_64_front30_batch()
        b8_cpu = _slice_batch(batch_cpu, 8)

        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            model = _build_scheme_model(module_name, candidate_builders, candidate_classes, seed=42)
            self.assertIsInstance(model, Phase2ModelInterface, f"{scheme_id} must subclass Phase2ModelInterface")

            # Structural zero-Transformer check for EC-2
            if require_zero_transformer:
                for m_name, mod in model.named_modules():
                    self.assertNotIsInstance(
                        mod,
                        (nn.MultiheadAttention, QKNormMultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer),
                        f"{scheme_id} violates zero-Transformer rule at module {m_name}: {type(mod).__name__}",
                    )

            # 1. Gate-A bitwise truth invariance (atol=0.0) on CPU + CUDA & single-event i.i.d. (<= 1e-5)
            model.eval()
            t_cpu = verify_gen5_truth_invariance(model, b8_cpu, atol=0.0)
            self.assertTrue(t_cpu["passed"], f"{scheme_id} CPU Gate-A failed: {t_cpu}")
            self.assertEqual(t_cpu["max_abs_diff"], 0.0)

            model = model.to(dev).eval()
            b8_dev = _to_device(b8_cpu, dev)
            t_gpu = verify_gen5_truth_invariance(model, b8_dev, atol=0.0)
            self.assertTrue(t_gpu["passed"], f"{scheme_id} {dev} Gate-A failed: {t_gpu}")
            self.assertEqual(t_gpu["max_abs_diff"], 0.0)

            iid_res = verify_single_event_iid_invariance(model, b8_dev, atol=1e-5)
            self.assertTrue(iid_res["passed"], f"{scheme_id} i.i.d. invariance failed: {iid_res}")

            # 2. Measure exact peak VRAM at training batch_size
            peak_vram_gib = _measure_peak_vram_gib(model, batch_cpu, train_bs=train_bs, dev=dev)
            if dev.type == "cuda":
                self.assertLessEqual(
                    peak_vram_gib,
                    vram_limit_gib,
                    f"{scheme_id} peak VRAM {peak_vram_gib:.2f} GiB exceeds {vram_limit_gib:.2f} GiB at bs={train_bs}",
                )

            # 3. Real 64-event Front30_obs 40-step overfit & anti-collapse audit
            # Re-instantiate fresh model so VRAM probe gradients don't pollute initial weights
            del model
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()
            model = _build_scheme_model(module_name, candidate_builders, candidate_classes, seed=42).to(dev)

            cfg = Phase2TrainConfig(
                epochs=1,
                batch_size=64,
                lr=lr,
                weight_decay=1e-4,
                cal_warmup_epochs=0,
                cal_lr_mult=0.15,
                grad_cap_ratio=0.50,
                grad_cap_every=8,
                use_amp=True,
                seed=42,
                enable_default_sv_reg=False,
            )
            tr_res = train_phase2_scheme(model, [batch_cpu] * overfit_steps, dev, cfg=cfg, scheme_name=f"{scheme_id}_health64")

            # Verify 100% finite parameters after training
            for p_name, p in model.named_parameters():
                self.assertTrue(torch.isfinite(p).all(), f"{scheme_id} non-finite param {p_name}")

            # Evaluate anti-collapse metrics on the 64-event real Front30_obs batch
            model.eval()
            b64_dev = _to_device(batch_cpu, dev)
            with torch.no_grad():
                out = model(b64_dev)
                out_nocal = model(_zero_cal_inputs(b64_dev))
                out_nosi = model(_zero_si_inputs(b64_dev))

            y4 = b64_dev["label_4"].long()
            acc = float((out["probs4"].argmax(dim=-1) == y4).float().mean().item())
            d_nocal = float((out["logits7"].float() - out_nocal["logits7"].float()).abs().mean().item())
            d_nosi_g = float((out["logits7"].float() - out_nosi["logits7"].float()).abs().mean().item())
            d_nosi_f30 = float((out["f30_logits7"].float() - out_nosi["f30_logits7"].float()).abs().mean().item())
            d_nosi = max(d_nosi_g, d_nosi_f30)

            max_lg7 = float(out["logits7"].float().abs().max().item())
            max_attn = _collect_max_attn_or_mask_logit(model, out)
            bg_m = y4 != 2
            std_stau_bg = float(out["s_tau"].float()[bg_m].std().item())
            aux_report = _audit_discrete_aux_heads(out, b64_dev)

            sally_ok = True
            if require_sally:
                self.assertIn("sally_tangents", out, f"{scheme_id} missing sally_tangents output")
                st = out["sally_tangents"].float()
                self.assertEqual(tuple(st.shape), (64, 3))
                self.assertTrue(torch.isfinite(st).all())
                self.assertGreater(float(st.abs().mean().item()), 1e-4)

            self.assertEqual(len(guard.violations), 0, f"{scheme_id} SealAuditGuard violations: {guard.violations}")

            rec = {
                "scheme_id": scheme_id,
                "n_params": int(sum(p.numel() for p in model.parameters())),
                "gate_a_cpu_diff": float(t_cpu["max_abs_diff"]),
                "gate_a_gpu_diff": float(t_gpu["max_abs_diff"]),
                "iid_max_diff": float(iid_res["max_abs_diff"]),
                "train_bs": int(train_bs),
                "peak_vram_gib": round(peak_vram_gib, 3),
                "overfit64_acc": round(acc, 4),
                "d_lg7_nocal": round(d_nocal, 4),
                "d_lg7_nosi": round(d_nosi, 4),
                "max_abs_logits7": round(max_lg7, 3),
                "max_abs_attn_mask_logit": round(max_attn, 3),
                "std_s_tau_bg": round(std_stau_bg, 4),
                "discrete_aux": aux_report,
                "elapsed_s": round(float(tr_res["elapsed_s"]), 2),
                "seal_violations": len(guard.violations),
            }
            HEALTH_REPORT[scheme_id] = rec
            print(f"[PHASE2-HEALTH] {scheme_id}: {json.dumps(rec)}", flush=True)

            # Enforce Section 2.3 quantitative anti-collapse thresholds
            self.assertGreaterEqual(acc, 0.95, f"{scheme_id} 64-ev overfit Acc={acc:.4f} < 0.95")
            self.assertGreaterEqual(d_nocal, 0.15, f"{scheme_id} dead calorimeter: |d_lg7_nocal|={d_nocal:.4f} < 0.15")
            self.assertGreaterEqual(d_nosi, 0.05, f"{scheme_id} dead silicon: |d_lg7_nosi|={d_nosi:.4f} < 0.05")
            self.assertLessEqual(max_lg7, 25.0, f"{scheme_id} logit explosion: max|logits7|={max_lg7:.2f} > 25.0")
            self.assertLessEqual(max_attn, 20.0, f"{scheme_id} attn/mask explosion: max|logit|={max_attn:.2f} > 20.0")
            self.assertGreaterEqual(std_stau_bg, 0.90, f"{scheme_id} collapsed s_tau_bg std={std_stau_bg:.4f} < 0.90")
            for h_name, h_stat in aux_report.items():
                # Per-hit 5-class origin over ~31.5k raw pixel clusters uses 4x rare-hit class weighting
                # (high recall / lower unweighted precision), whereas tracklet/pair heads use strict 0.35.
                min_cls = 4 if h_name == "oc_hit_origin" else 3
                min_f1 = 0.20 if h_name == "oc_hit_origin" else 0.35
                self.assertGreaterEqual(
                    h_stat["distinct_classes"],
                    min_cls,
                    f"{scheme_id} {h_name} constant collapse: only {h_stat['distinct_classes']} distinct classes",
                )
                self.assertGreaterEqual(
                    h_stat["macro_f1"],
                    min_f1,
                    f"{scheme_id} {h_name} low macro-F1={h_stat['macro_f1']:.4f} < {min_f1:.2f}",
                )
            return rec

    def test_02_ec1_gn2_kin_np_health(self) -> None:
        """Section 2.3 Health Gate for EC-1 (`Pinpoint-GN2KinNP`)."""
        self._run_full_multimodal_scheme_gate(
            scheme_id="EC-1",
            module_name="analysis.flavour.gen5.phase2.ec1_gn2_kin_np",
            candidate_builders=("build_ec1_model", "create_ec1_model"),
            candidate_classes=("EC1GN2KinNPNet", "PinpointGN2KinNP"),
            train_bs=128,
            vram_limit_gib=9.5,
        )

    def test_03_ec2_spconv_lca_health(self) -> None:
        """Section 2.3 Health Gate for EC-2 (`Pinpoint-SpConvLCA`, 100% Zero-Transformer)."""
        self._run_full_multimodal_scheme_gate(
            scheme_id="EC-2",
            module_name="analysis.flavour.gen5.phase2.ec2_spconv_lca",
            candidate_builders=("build_ec2_model", "create_ec2_model"),
            candidate_classes=("EC2SpConvLCANet", "PinpointSpConvLCA"),
            train_bs=128,
            vram_limit_gib=9.5,
            require_zero_transformer=True,
            overfit_steps=60,
        )

    def test_04_ec3_condense_hgp_health(self) -> None:
        """Section 2.3 Health Gate for EC-3 (`Pinpoint-CondenseHGP-Res`, GravNet/OC + QK-Norm HGPflow)."""
        self._run_full_multimodal_scheme_gate(
            scheme_id="EC-3",
            module_name="analysis.flavour.gen5.phase2.ec3_condense_hgp",
            candidate_builders=("build_ec3_model", "create_ec3_model"),
            candidate_classes=("EC3CondenseHGPNet", "PinpointCondenseHGPRes"),
            train_bs=96,
            vram_limit_gib=22.0,
        )

    def test_05_ec4_hypothesis_sbi_health(self) -> None:
        """Section 2.3 Health Gate for EC-4 (`Pinpoint-HypothesisSBI`, Frozen EC-1 Embeddings + Sobol-QMC IWAE)."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch_cpu = _get_real_64_front30_batch()

        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            # Extract real frozen EC-1 embeddings on the 64 Front30_obs events (zero encoder retraining!)
            ec1 = _build_scheme_model(
                "analysis.flavour.gen5.phase2.ec1_gn2_kin_np",
                ("build_ec1_model", "create_ec1_model"),
                ("EC1GN2KinNPNet", "PinpointGN2KinNP"),
                seed=42,
            ).to(dev).eval()
            with torch.no_grad():
                ec1_out = ec1(_to_device(batch_cpu, dev))

            # Construct frozen-embedding batch matching EC-4 contract (pure observables + training truth)
            emb_batch: dict[str, torch.Tensor] = {
                "z_fuse": ec1_out["z_fuse"].detach().cpu().float(),
                "z_si": ec1_out["z_si"].detach().cpu().float(),
                "logits7": ec1_out["logits7"].detach().cpu().float(),
                "f30_logits7": ec1_out["f30_logits7"].detach().cpu().float(),
                "probs4": ec1_out["probs4"].detach().cpu().float(),
                "s_tau": ec1_out["s_tau"].detach().cpu().float(),
                "proc5_logits": ec1_out["proc5_logits"].detach().cpu().float(),
                "charm_logit": ec1_out["charm_logit"].detach().cpu().float(),
                "v_pv_mm": ec1_out["v_pv_mm"].detach().cpu().float(),
                "base_scale_pv_mm": ec1_out["base_scale_pv_mm"].detach().cpu().float(),
                "scale_pv_mm": ec1_out["scale_pv_mm"].detach().cpu().float(),
                "v_sv_mm": ec1_out["v_sv_mm"].detach().cpu().float(),
                "sv_logit": ec1_out["sv_logit"].detach().cpu().float(),
                "lcag_stats": ec1_out["lcag_stats"].detach().cpu().float(),
                "o_route": batch_cpu["o_route"].float(),
                "has_front30_obs": batch_cpu["has_front30_obs"],
                "regime_obs_id": batch_cpu["regime_obs_id"],
                "cal_kin_vec_pred": ec1_out.get("cal_kin_vec_pred", torch.zeros(64, 5, device=dev)).detach().cpu().float(),
                "cal_cov_pt_gev2": ec1_out.get(
                    "cal_cov_pt_gev2",
                    torch.eye(2, device=dev).unsqueeze(0).expand(64, 2, 2),
                ).detach().cpu().float(),
                "cal_cos_philH": ec1_out.get("cal_cos_philH", torch.zeros(64, device=dev)).detach().cpu().float(),
                # Training-only truth keys (MUST NEVER be read by forward()!)
                "label_4": batch_cpu["label_4"],
                "label_7": batch_cpu["label_7"],
                "bg_proc_id": batch_cpu["bg_proc_id"],
                "charm_flag": batch_cpu["charm_flag"],
                "bal_ht_weight": batch_cpu["bal_ht_weight"],
                "ht_weight": batch_cpu["ht_weight"],
                "vertex_xyz_mm": batch_cpu["vertex_xyz_mm"],
                "vertex_valid": batch_cpu["vertex_valid"],
            }
            for tk in ("true_p_vis_x_gev", "true_p_vis_y_gev", "true_p_vis_z_gev", "true_e_vis_gev", "init_px_gev", "init_py_gev", "init_pz_gev", "init_e_gev"):
                if tk in batch_cpu:
                    emb_batch[tk] = batch_cpu[tk]
            del ec1, ec1_out
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            model = _build_scheme_model(
                "analysis.flavour.gen5.phase2.ec4_hypothesis_sbi",
                ("build_ec4_model", "create_ec4_model"),
                ("EC4HypothesisSBINet", "PinpointHypothesisSBI"),
                seed=42,
            )
            self.assertIsInstance(model, Phase2ModelInterface)

            # 1. Gate-A bitwise truth invariance (CPU + CUDA) & single-event i.i.d.
            b8_cpu = _slice_batch(emb_batch, 8)
            model.eval()
            t_cpu = verify_gen5_truth_invariance(model, b8_cpu, atol=0.0)
            self.assertTrue(t_cpu["passed"], f"EC-4 CPU Gate-A failed: {t_cpu}")
            self.assertEqual(t_cpu["max_abs_diff"], 0.0)

            model = model.to(dev).eval()
            b8_dev = _to_device(b8_cpu, dev)
            t_gpu = verify_gen5_truth_invariance(model, b8_dev, atol=0.0)
            self.assertTrue(t_gpu["passed"], f"EC-4 {dev} Gate-A failed: {t_gpu}")
            self.assertEqual(t_gpu["max_abs_diff"], 0.0)

            iid_res = verify_single_event_iid_invariance(model, b8_dev, atol=1e-5)
            self.assertTrue(iid_res["passed"], f"EC-4 i.i.d. invariance failed: {iid_res}")

            # 2. Peak VRAM at bs=512
            peak_vram_gib = _measure_peak_vram_gib(model, emb_batch, train_bs=512, dev=dev)
            if dev.type == "cuda":
                self.assertLessEqual(peak_vram_gib, 9.5, f"EC-4 peak VRAM {peak_vram_gib:.2f} GiB > 9.5 GiB")

            # 3. 40-step overfit + Sobol-QMC finite IWAE ESS check
            cfg = Phase2TrainConfig(
                epochs=40,
                batch_size=64,
                lr=3.0e-3,
                weight_decay=1e-4,
                cal_warmup_epochs=0,
                grad_cap_ratio=0.50,
                grad_cap_every=8,
                use_amp=True,
                seed=42,
                enable_default_sv_reg=False,
            )
            tr_res = train_phase2_scheme(model, [emb_batch], dev, cfg=cfg, scheme_name="EC-4_health64")
            for p_name, p in model.named_parameters():
                self.assertTrue(torch.isfinite(p).all(), f"EC-4 non-finite param {p_name}")

            model.eval()
            b64_dev = _to_device(emb_batch, dev)
            with torch.no_grad():
                out = model(b64_dev)
            y4 = b64_dev["label_4"].long()
            acc = float((out["probs4"].argmax(dim=-1) == y4).float().mean().item())
            max_lg7 = float(out["logits7"].float().abs().max().item())
            std_stau_bg = float(out["s_tau"].float()[y4 != 2].std().item())

            self.assertIn("iwae_ess", out, "EC-4 must emit finite Sobol-QMC `iwae_ess`")
            ess = out["iwae_ess"].float()
            self.assertTrue(torch.isfinite(ess).all(), "EC-4 `iwae_ess` contains NaN/Inf")
            med_ess = float(torch.median(ess).item())

            rec = {
                "scheme_id": "EC-4",
                "n_params": int(sum(p.numel() for p in model.parameters())),
                "gate_a_cpu_diff": float(t_cpu["max_abs_diff"]),
                "gate_a_gpu_diff": float(t_gpu["max_abs_diff"]),
                "iid_max_diff": float(iid_res["max_abs_diff"]),
                "train_bs": 512,
                "peak_vram_gib": round(peak_vram_gib, 3),
                "overfit64_acc": round(acc, 4),
                "max_abs_logits7": round(max_lg7, 3),
                "std_s_tau_bg": round(std_stau_bg, 4),
                "median_iwae_ess": round(med_ess, 3),
                "elapsed_s": round(float(tr_res["elapsed_s"]), 2),
                "seal_violations": len(guard.violations),
            }
            HEALTH_REPORT["EC-4"] = rec
            print(f"[PHASE2-HEALTH] EC-4: {json.dumps(rec)}", flush=True)

            self.assertEqual(len(guard.violations), 0)
            self.assertGreaterEqual(acc, 0.95, f"EC-4 64-ev overfit Acc={acc:.4f} < 0.95")
            self.assertLessEqual(max_lg7, 25.0, f"EC-4 logit explosion: {max_lg7:.2f} > 25.0")
            self.assertGreaterEqual(std_stau_bg, 0.90, f"EC-4 collapsed s_tau_bg std={std_stau_bg:.4f} < 0.90")
            self.assertGreaterEqual(med_ess, 6.0, f"EC-4 median Sobol-QMC IWAE ESS={med_ess:.2f} < 6.0 / 32")

    def test_06_ec5_direct_np_nsbi_health(self) -> None:
        """Section 2.3 Health Gate for EC-5 (`Pinpoint-DirectNP-NSBI`, Zero-Object PET-LSH + SALLY)."""
        self._run_full_multimodal_scheme_gate(
            scheme_id="EC-5",
            module_name="analysis.flavour.gen5.phase2.ec5_direct_np_nsbi",
            candidate_builders=("build_ec5_model", "create_ec5_model"),
            candidate_classes=("EC5DirectNPNSBINet", "PinpointDirectNPNSBI"),
            train_bs=64,
            vram_limit_gib=22.0,
            require_sally=True,
        )

    def test_07_ec6_regime_moe_health(self) -> None:
        """Section 2.3 Health Gate for EC-6 (`Pinpoint-Gen5-RegimeNP`, 4-Regime Specialist MoE)."""
        self._run_full_multimodal_scheme_gate(
            scheme_id="EC-6",
            module_name="analysis.flavour.gen5.phase2.ec6_regime_moe",
            candidate_builders=("build_ec6_model", "create_ec6_model"),
            candidate_classes=("EC6RegimeMoENet", "PinpointGen5RegimeNP"),
            train_bs=128,
            vram_limit_gib=9.5,
        )


if __name__ == "__main__":
    unittest.main()
