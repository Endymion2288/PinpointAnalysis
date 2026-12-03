"""Universal Phase 2 (`EC-1 .. EC-6`) Infrastructure, Model Contract & Anti-Collapse Harness.

Implements Section 2 & Deltas D1–D5 of the Stage 333 Phase 2 Engineering Blueprint:
  1. Zero-truncation pure-observable `Phase2CSRLoader` with strictly bounded `deque(maxlen=2)`
     prefetch (peak RSS <= 3.5 GB), `(B, 2, 54, 40)` scintillator grids + optional 0%-truncation
     CSR bar arrays (`max_bars = 4320`, for zero-object `EC-5`) + `true_bar_edep_grid` when
     `include_truth=True` for `e1_desat` supervision.
  2. Universal `Phase2ModelInterface` enforcing identical pure-observable outputs, zero truth
     leakage (`Gate-A atol=0.0`), single-event i.i.d. (`<= 1e-5`), dedicated head exclusion from
     shared-trunk gradient capping (`gamma_head == 1.0`), and warm-started `E1-E` co-adaptation
     (`2`-epoch freeze -> `0.15x` LR, Delta D5).
  3. Reusable anti-collapse building blocks:
       - `QKNormMultiheadAttention` (QK-LayerNorm + bounded scale `<= 15.0`)
       - `PreLNResGate1D` / `PreLNResGate2D` (Pre-Norm + `<= 0.1`-init residual gate)
       - `compute_focal_menon_lcag_loss` (Focal gamma=2 + Menon pair-prior logit adjustment, D4)
       - `extract_lcag_genealogy_stats` (16d pure-observable LCAG + 1-prong isolated high-IP summary)
  4. Delta D3 `StratumRoutedNPHead`: Stage-2 frozen-backbone observable-stratum-routed dual
     `SpectralNormNPHead(L <= 2.0)` (`Front30_obs` head reading `[z_fuse, z_si, logits7, f30_logits7,
     charm_logit, lcag_stats, o_route]` (551d) + `Non-Front30` exact-HT head reading `[z_fuse,
     logits7, charm_logit, o_route]` (272d)), ending the 96.68% non-Front30 dilution with zero
     truth leakage.
  5. Delta D5 `SparseSafeEmpiricalBayesPVPullCalibrator`: applies `(1 + 12.0 / n_r)` safety margin
     on sparse strata (`N_r < 500`, e.g. `Interm150_obs` `N=213` -> `+5.63%`) to lock `9/9` pulls.
  6. Unified Stage-1/Stage-2 training, frozen `EC-1` embedding cache (for `EC-4`), CARL-calibrated
     7-group scorecard evaluation, paired McNemar/DeLong/chunk-bootstrap comparison, and formal
     Phase 2 Go/Kill gate evaluator.

Strict Blinding (`Gen5SealAuditGuard`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY (`train80k_ht_csr.npz`,
  `dev_screen_csr.npz`, `dev_val_csr.npz`). ZERO reads/touches of `r >= 15` (`dev_holdout`,
  `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`), `MC 10081-10084`, or `v6_clean_v3`.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    CalorimeterDesatConfig,
)
from analysis.flavour.gen5.eval_scorecard import (
    compare_models_paired,
)
from analysis.flavour.gen5.fast_csr_loader import (
    FastCSRShard,
    open_fast_csr_shard,
)
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.losses_and_health import (
    PerBranchEMAGradCapper,
    canonical_tau_log_odds,
    marginal_four_from_seven_fp32,
    menon_logit_adjusted_ce,
    symmetric_focus_process_ratio_loss,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.nsbi_atlas import NSBISystematicsConfig
from analysis.flavour.gen5.phase1_multimodal_3d import (
    EmpiricalBayesPVPullCalibrator,
    _amp_dtype_for_device,
    compute_within_class_bal_ht_weights,
    evaluate_rung_full_scorecard,
)
from analysis.flavour.gen5.run_phase1_e1_ladder import (
    _precompute_shard_aux_features,
    _precompute_shard_pv_anchors,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    assert_unsealed_mc8588_path,
)
from analysis.flavour.gen5.tail_conformal_np import (
    paired_delong_test,
    paired_mcnemar_exact,
    weighted_upper_tail_threshold,
)
from analysis.flavour.gen5.tail_dro_inferno import (
    RUKLDROConfig,
    SpectralNormNPHead,
    finetune_frozen_tail_head,
)
from analysis.flavour.gen5.weak_decay_lcag import (
    LCAG_CLASSES,
    derive_lcag_and_topograph_targets,
)


# ---------------------------------------------------------------------------
# Canonical Phase 2 Constants & Paths
# ---------------------------------------------------------------------------

PHASE2_RESULTS_ROOT: Path = GEN5_RESULTS_ROOT / "phase2"
PHASE2_RUNS_DIR: Path = PHASE2_RESULTS_ROOT / "runs"
PHASE2_CKPT_DIR: Path = PHASE2_RESULTS_ROOT / "checkpoints"
PHASE2_FIGURES_DIR: Path = PHASE2_RESULTS_ROOT / "figures"
PHASE2_SCORECARD_JSON: Path = PHASE2_RESULTS_ROOT / "phase2_6scheme_scorecard.json"
PHASE1_E1_CKPT_TEMPLATE: str = str(GEN5_RESULTS_ROOT / "phase1" / "checkpoints" / "e1_e_s{seed}.pt")

PHASE2_SCHEMES: tuple[str, ...] = ("EC-1", "EC-2", "EC-3", "EC-4", "EC-5", "EC-6")

PHASE2_Z_DIM: int = 256
PHASE2_LCAG_STATS_DIM: int = 16
PHASE2_ROUTE_DIM: int = 8
# Front30_obs Stage-2 Head B input: [z_fuse(256), z_si(256), logits7(7), f30_logits7(7), charm_logit(1), lcag_stats(16), o_route(8)]
PHASE2_F30_TAIL_DIM: int = PHASE2_Z_DIM + PHASE2_Z_DIM + 7 + 7 + 1 + PHASE2_LCAG_STATS_DIM + PHASE2_ROUTE_DIM  # 551
# Non-Front30 Stage-2 Head B input: [z_fuse(256), logits7(7), charm_logit(1), o_route(8)]
PHASE2_NON_F30_TAIL_DIM: int = PHASE2_Z_DIM + 7 + 1 + PHASE2_ROUTE_DIM  # 272

# Standard dedicated task-head parameter name substrings excluded from shared-trunk gradient capping
# so task heads ALWAYS receive exact 1.0x unthrottled gradients!
STANDARD_HEAD_SUBSTRINGS: tuple[str, ...] = (
    "pv_sv_fitter.",
    "origin_head.",
    "purity_head.",
    "hf_head.",
    "conv_head.",
    "lcag_head.",
    "acorn_edge_head.",
    "condensation_head.",
    "beta_head.",
    "cond_coord_head.",
    "hgp_inc_head.",
    "desat_head.",
    "excess_head.",
    "alpha_head.",
    "kappa_em_mod.",
    "kappa_had_mod.",
    "kin_head.",
    "sally_head.",
    "parent_exist_head.",
    "moe_router.",
    "top2_router.",
    "expert_aux_cls_heads.",
    "cls_stem.",
    "proj_logits7.",
    "proj_proc5.",
    "proj_charm.",
    "pv_head_si.",
    "pv_head_scint.",
    "sv_head.",
    "f30_cls_head.",
    "stratum_tail_head.",
    "tail_head.",
)


# ---------------------------------------------------------------------------
# 1. Anti-Collapse Reusable Building Blocks (Pre-LN Gate + QK-Norm Attention)
# ---------------------------------------------------------------------------


class PreLNResGate1D(nn.Module):
    """Pre-LayerNorm 1D Conv residual block with small-init residual gate (`<= 0.1`, `[L3]`)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: int = 3,
        dilation: int = 1,
        gate_init: float = 0.10,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.norm = nn.LayerNorm(channels)
        self.conv = nn.Conv1d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)
        self.res_gate = nn.Parameter(torch.full((1, 1, channels), float(min(gate_init, 0.10))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, C)
        h = self.norm(x).transpose(1, 2)
        h = F.silu(self.conv(h)).transpose(1, 2)
        return x + self.res_gate * self.drop(h)


class PreLNResGate2D(nn.Module):
    """Single-event i.i.d. Pre-GroupNorm 2D Conv residual block with `<= 0.1`-init residual gate."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: tuple[int, int] = (3, 5),
        dilation: tuple[int, int] = (1, 1),
        gate_init: float = 0.10,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        g = 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)
        pad = (((kernel_size[0] - 1) * dilation[0]) // 2, ((kernel_size[1] - 1) * dilation[1]) // 2)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, dilation=dilation, bias=False)
        self.drop = nn.Dropout(dropout)
        self.res_gate = nn.Parameter(torch.full((1, channels, 1, 1), float(min(gate_init, 0.10))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.drop(self.conv2(F.silu(self.norm2(h))))
        return x + self.res_gate * h


class QKNormMultiheadAttention(nn.Module):
    """QK-LayerNorm Multi-Head Attention with temperature strictly clamped `<= max_logit_scale` (`<= 15.0`).

    Guarantees bounded dot-product attention logits (`|attn_logit| <= max_logit_scale`, `[L1]`),
    single-event i.i.d. operation, and exposes `self.last_max_abs_logit` for health auditing.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        *,
        dropout: float = 0.10,
        max_logit_scale: float = 15.0,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by n_heads ({n_heads})")
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.max_logit_scale = float(min(max_logit_scale, 15.0))

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)
        # Learnable per-head log-scale initialized at ~4.0, strictly clamped to [0.5, max_logit_scale]
        self.raw_scale = nn.Parameter(torch.full((1, n_heads, 1, 1), math.log(4.0)))
        self.last_max_abs_logit: float = 0.0

    def forward(
        self,
        q_in: torch.Tensor,
        k_in: torch.Tensor | None = None,
        v_in: torch.Tensor | None = None,
        *,
        key_padding_mask: torch.Tensor | None = None,
        attn_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if k_in is None:
            k_in = q_in
        if v_in is None:
            v_in = k_in
        bsz, lq, _ = q_in.shape
        lk = k_in.shape[1]

        q = self.q_norm(self.q_proj(q_in).view(bsz, lq, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(k_in).view(bsz, lk, self.n_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(v_in).view(bsz, lk, self.n_heads, self.head_dim).transpose(1, 2)

        q_unit = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6)
        k_unit = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6)
        scale = self.raw_scale.float().exp().clamp(0.5, self.max_logit_scale)
        logits = torch.matmul(q_unit, k_unit.transpose(-2, -1)) * scale
        if attn_bias is not None:
            logits = logits + attn_bias.float()
        # Hard bounded soft-cap so |logit| never exceeds max_logit_scale even with attn_bias
        cap = self.max_logit_scale
        logits = cap * torch.tanh(logits / cap)
        self.last_max_abs_logit = float(logits.detach().abs().max().item()) if logits.numel() > 0 else 0.0

        if key_padding_mask is not None:
            # key_padding_mask: True = ignored
            mask = key_padding_mask.bool()[:, None, None, :]
            # Prevent all-True row NaN by keeping index 0 unmasked if an entire row is masked
            all_masked = mask.all(dim=-1, keepdim=True)
            if all_masked.any():
                safe_mask = mask.clone()
                safe_mask[..., 0] = safe_mask[..., 0] & (~all_masked[..., 0])
                mask = safe_mask
            logits = logits.masked_fill(mask, -1e4)

        attn = self.attn_drop(F.softmax(logits, dim=-1)).to(v.dtype)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, lq, self.d_model)
        return self.out_proj(out)


# ---------------------------------------------------------------------------
# 2. Warm-Start Audited E1-E Calorimeter Encoder Loader (Delta D5)
# ---------------------------------------------------------------------------


def resolve_e1_ckpt_path(seed: int = 42, override: str | Path | None = None) -> Path:
    """Resolve audited Phase-1 `E1-E` checkpoint for `seed` (falling back to `s42` if needed)."""
    if override is not None and str(override).lower() not in ("", "auto", "none"):
        p = Path(override)
        if not p.is_file():
            raise FileNotFoundError(f"Explicit E1-E checkpoint not found: {p}")
        return p
    p_seed = Path(PHASE1_E1_CKPT_TEMPLATE.format(seed=int(seed)))
    if p_seed.is_file():
        return p_seed
    p_fallback = Path(PHASE1_E1_CKPT_TEMPLATE.format(seed=42))
    if p_fallback.is_file():
        return p_fallback
    raise FileNotFoundError(f"Audited E1-E checkpoint not found at {p_seed} or {p_fallback}")


def load_pretrained_e1_cal_encoder(
    *,
    seed: int = 42,
    ckpt_path: str | Path | None = None,
) -> tuple[CalorimeterDesat3DEncoder, CalorimeterDesatConfig, Path]:
    """Load audited Phase-1 `E1-E` `CalorimeterDesat3DEncoder` (`strict=True`) onto CPU."""
    p = resolve_e1_ckpt_path(seed=seed, override=ckpt_path)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    cal_cfg = CalorimeterDesatConfig(**ck["cal_cfg"])
    cal_enc = CalorimeterDesat3DEncoder(cal_cfg, load_geometry_p0())
    sd = ck["model_state_dict"]
    cal_sd = {
        k[len("cal_encoder."):]: v
        for k, v in sd.items()
        if k.startswith("cal_encoder.")
    }
    cal_enc.load_state_dict(cal_sd, strict=True)
    return cal_enc, cal_cfg, p


# ---------------------------------------------------------------------------
# 3. Delta D4: Focal + Menon Pair-Prior LCAG Loss & 16d Pure-Observable Stats
# ---------------------------------------------------------------------------


def extract_lcag_genealogy_stats(
    *,
    trk_mask: torch.Tensor,
    w_real: torch.Tensor,
    w_hf: torch.Tensor,
    p_conv: torch.Tensor,
    ip_sig: torch.Tensor,
    p_eff_gev: torch.Tensor,
    trk_kin: torch.Tensor | None = None,
    lcag_probs: torch.Tensor | None = None,
    recoil_pt_xy_gev: torch.Tensor | None = None,
    v_pv_mm: torch.Tensor | None = None,
    v_sv_mm: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute canonical 16d pure-observable LCAG + 1-prong isolated high-IP weak summary (`Delta D3/D4`).

    Strictly single-event i.i.d. and zero-truth (`Gate-A atol=0.0`). Works cleanly both with
    full `lcag_probs (B, K, K, 5)` (`EC-2`, `EC-6`) and without `lcag_probs` (`EC-1`, `EC-3`,
    where LCAG pair slots default cleanly to 0 while 1-prong track/IP/recoil slots stay populated).
    """
    dev = trk_mask.device
    bsz, k = trk_mask.shape
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        mf = trk_mask.float()
        wr = w_real.float().clamp(0.0, 1.0) * mf
        whf = w_hf.float().clamp(0.0, 1.0) * mf
        pcv = p_conv.float().clamp(0.0, 1.0) * mf
        ip = ip_sig.float().clamp(0.0, 40.0) * mf
        peff = p_eff_gev.float().clamp(0.0, 250.0) * mf
        non_conv = (1.0 - pcv).clamp(0.0, 1.0)

        # Effective 1-prong weak-decay track score: real & non-conversion & high-IP / HF-tagged
        ip_high = torch.sigmoid((ip - 2.5) * 1.2)
        weak_node_score = wr * non_conv * (0.5 * whf + 0.5 * ip_high)
        n_real = wr.sum(dim=1)
        n_conv = (wr * pcv).sum(dim=1)
        n_high_ip = (wr * non_conv * (ip >= 2.5).float()).sum(dim=1)
        sum_whf = (wr * non_conv * whf).sum(dim=1)
        max_whf = (wr * non_conv * whf).amax(dim=1)

        # Top-1 and Top-2 IP significance among real non-conversion tracks (captures 1-prong & 3-prong)
        ip_real = ip * (wr >= 0.35).float() * non_conv
        if k >= 2:
            top2_ip, top2_idx = torch.topk(ip_real, k=2, dim=1)
            max_ip = top2_ip[:, 0]
            second_ip = top2_ip[:, 1]
            lead_idx = top2_idx[:, 0]
        else:
            max_ip = ip_real[:, 0]
            second_ip = torch.zeros_like(max_ip)
            lead_idx = torch.zeros(bsz, dtype=torch.long, device=dev)

        max_weak_node = weak_node_score.amax(dim=1)
        lead_weak_idx = weak_node_score.argmax(dim=1)

        # Recoil-referenced azimuthal isolation cos(Delta_phi(track, p_T_had)) (Delta D2/D4)
        # tau decays recoil OPPOSITE to hadronic jet (cos ~ -1); charm is embedded INSIDE jet (cos ~ +1)!
        # Use smooth sqrt(x^2 + y^2 + eps) everywhere so backward at (0, 0) on padded tracks is exact 0.0 (never NaN!)
        if trk_kin is not None and recoil_pt_xy_gev is not None:
            tx = trk_kin[..., 3].float()
            ty = trk_kin[..., 4].float()
            t_mag = torch.sqrt(tx * tx + ty * ty + 1e-10)
            rx = recoil_pt_xy_gev[:, 0].float()
            ry = recoil_pt_xy_gev[:, 1].float()
            r_mag = torch.sqrt(rx * rx + ry * ry + 1e-8)
            has_r = (r_mag > 0.15).float()
            cos_trk_rec = ((tx * rx[:, None] + ty * ry[:, None]) / (t_mag * r_mag[:, None])).clamp(-1.0, 1.0)
            cos_trk_rec = cos_trk_rec * mf * has_r[:, None]
            cos_lead_ip = torch.gather(cos_trk_rec, 1, lead_idx[:, None]).squeeze(1)
            cos_lead_weak = torch.gather(cos_trk_rec, 1, lead_weak_idx[:, None]).squeeze(1)
            w_rec = weak_node_score + 1e-6
            cos_mean_weak = (cos_trk_rec * weak_node_score).sum(dim=1) / w_rec.sum(dim=1)
            # Isolated high-IP 1-prong indicator: strong weak score AND opposite to recoil (cos < 0)
            iso_1prong = (weak_node_score * (-cos_trk_rec).clamp_min(0.0)).amax(dim=1)
        else:
            cos_lead_ip = torch.zeros(bsz, dtype=torch.float32, device=dev)
            cos_lead_weak = torch.zeros(bsz, dtype=torch.float32, device=dev)
            cos_mean_weak = torch.zeros(bsz, dtype=torch.float32, device=dev)
            iso_1prong = max_weak_node * 0.5

        # Pairwise LCAG class summary (4 slots: mean/max same_PV, same_weak_parent, parent_daughter, gamma_conv)
        if lcag_probs is not None:
            pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
            eye = torch.eye(k, dtype=torch.bool, device=dev)[None, :, :]
            off_m = (pair_m & (~eye)).float()
            denom = off_m.sum(dim=(1, 2)).clamp_min(1.0)
            p_lp = lcag_probs.float() * off_m.unsqueeze(-1)
            sum_pv_pairs = p_lp[..., 1].sum(dim=(1, 2)) / denom
            max_weak_pair = p_lp[..., 2].amax(dim=(1, 2))
            sum_weak_pairs = torch.log1p(p_lp[..., 2].sum(dim=(1, 2))) / 3.0
            max_pd_pair = p_lp[..., 3].amax(dim=(1, 2))
        else:
            sum_pv_pairs = torch.zeros(bsz, dtype=torch.float32, device=dev)
            max_weak_pair = torch.zeros(bsz, dtype=torch.float32, device=dev)
            sum_weak_pairs = torch.zeros(bsz, dtype=torch.float32, device=dev)
            max_pd_pair = torch.zeros(bsz, dtype=torch.float32, device=dev)

        # PV->SV flight length summary (smooth sqrt so dv == 0 has exact 0.0 gradient!)
        if v_pv_mm is not None and v_sv_mm is not None:
            dv = v_sv_mm.float() - v_pv_mm.float()
            dv_norm = torch.sqrt((dv * dv).sum(dim=-1) + 1e-6)
            flight_3d = torch.log1p(dv_norm.clamp(0.0, 200.0)) / 5.0
        else:
            flight_3d = torch.zeros(bsz, dtype=torch.float32, device=dev)

        lead_p_norm = torch.log1p(torch.gather(peff, 1, lead_weak_idx[:, None]).squeeze(1)) / 5.0

        stats = torch.stack(
            [
                torch.log1p(n_real) / 3.0,
                torch.log1p(n_conv) / 3.0,
                torch.log1p(n_high_ip) / 2.5,
                torch.log1p(sum_whf) / 2.5,
                max_whf,
                torch.log1p(max_ip) / 3.5,
                torch.log1p(second_ip) / 3.5,
                max_weak_node,
                iso_1prong,
                cos_lead_ip,
                cos_lead_weak,
                cos_mean_weak,
                sum_pv_pairs,
                max_weak_pair,
                sum_weak_pairs,
                0.5 * (max_pd_pair + flight_3d) + 0.1 * lead_p_norm,
            ],
            dim=-1,
        )  # (B, 16)
        return torch.nan_to_num(stats, nan=0.0, posinf=5.0, neginf=-5.0)


def compute_focal_menon_lcag_loss(
    lcag_logits: torch.Tensor,
    top_trk_cl_idx: torch.Tensor,
    trk_mask: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
    *,
    gamma_focal: float = 2.0,
    tau_menon: float = 0.35,
    prior_probs: Sequence[float] = (0.78, 0.14, 0.015, 0.015, 0.05),
) -> tuple[torch.Tensor, dict[str, float]]:
    """Focal (`gamma=2`) + Menon pair-prior logit-adjusted 5-class symmetric LCAG loss (`Delta D4`).

    Replaces static `LCAG` CE weights to overcome the severe class imbalance of
    `same_weak_parent` (cls 2, ~1.5% of valid pairs) while preserving well-calibrated
    unadjusted inference logits (`lcag_logits` without training-time prior shift).
    """
    dev = lcag_logits.device
    if "pix_dom_tid" not in batch or "pix_origin" not in batch:
        return lcag_logits.sum() * 0.0, {"lcag_focal_loss": 0.0}

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        tgt = derive_lcag_and_topograph_targets(
            top_trk_cl_idx,
            trk_mask,
            batch["pix_dom_tid"],
            batch["pix_origin"],
            batch["pix_edep_mip"],
            batch["pix_valid"],
            pix_parent_tid=batch.get("pix_parent_tid"),
        )
        vm = tgt["y_lcag_valid"]
        if not vm.any():
            return lcag_logits.sum() * 0.0, {"lcag_focal_loss": 0.0}

        logits_v = lcag_logits.float()[vm]  # (N_p, 5)
        y_v = tgt["y_lcag"][vm].long()      # (N_p,)

        # Menon logit adjustment: z_adj = z + tau * log(pi_c)
        pi = torch.as_tensor(prior_probs, dtype=torch.float32, device=dev).clamp_min(1e-4)
        pi = pi / pi.sum()
        log_pi = torch.log(pi)
        logits_adj = logits_v + float(tau_menon) * log_pi[None, :]

        log_p = F.log_softmax(logits_adj, dim=-1)
        p = log_p.exp()
        pt = p.gather(1, y_v[:, None]).squeeze(1).clamp(1e-6, 1.0)
        log_pt = log_p.gather(1, y_v[:, None]).squeeze(1)

        # Balanced mild class weights on top of Menon prior + Focal(gamma=2) so cls 2/3 get crisp
        # gradients without triple-counting imbalance into false-positive flooding.
        # Normalize by (1 + 0.75 * gamma_focal) = 2.5x at gamma=2.0 for O(1) parity with CE!
        cls_w = torch.as_tensor([0.75, 1.25, 2.25, 1.75, 1.10], dtype=torch.float32, device=dev)
        w_i = cls_w[y_v]
        focal = ((1.0 - pt) ** float(gamma_focal)) * (-log_pt)
        focal_norm = 1.0 + 0.75 * max(float(gamma_focal), 0.0)
        loss = focal_norm * (focal * w_i).sum() / w_i.sum().clamp_min(1e-6)
        return loss, {"lcag_focal_loss": float(loss.detach().item())}


# ---------------------------------------------------------------------------
# 4. Delta D5: Sparse-Stratum Safe Empirical-Bayes PV Pull Calibrator
# ---------------------------------------------------------------------------


class SparseSafeEmpiricalBayesPVPullCalibrator(EmpiricalBayesPVPullCalibrator):
    """Empirical-Bayes Student-t(nu=3) PV scale calibrator with finite-sample sparse safety margin.

    Implements Delta D5: for any observable stratum with `0 < n_r < sparse_n_threshold`
    (specifically `Interm150_obs`, `N = 213` on Dev-Screen where `1-sigma` sample-std noise is
    `+/-0.048`), multiplies the EB scale by `(1 + sparse_margin_k / n_r)` (`+5.63%` at `N=213`,
    `k=12.0`), closing marginal `z = 1.157-1.211` overshoots cleanly inside `[0.85, 1.15]`!
    """

    def __init__(
        self,
        *,
        mle_prior_n: float = 300.0,
        xy_pool_prior_n: float = 400.0,
        min_mult: float = 0.05,
        max_mult: float = 5000.0,
        sparse_n_threshold: int = 500,
        sparse_margin_k: float = 12.0,
    ) -> None:
        super().__init__(
            mle_prior_n=mle_prior_n,
            xy_pool_prior_n=xy_pool_prior_n,
            min_mult=min_mult,
            max_mult=max_mult,
        )
        self.sparse_n_threshold = int(sparse_n_threshold)
        self.sparse_margin_k = float(sparse_margin_k)

    def fit(
        self,
        v_pred_mm: np.ndarray,
        base_scale_mm: np.ndarray,
        v_true_mm: np.ndarray,
        regime_obs_id: np.ndarray,
        vertex_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        mult = super().fit(v_pred_mm, base_scale_mm, v_true_mm, regime_obs_id, vertex_valid=vertex_valid)
        for r in range(4):
            key = f"regime_{r}"
            info = self.fit_diagnostics_.get(key, {})
            n_r = int(info.get("n_screen", 0))
            if 0 < n_r < self.sparse_n_threshold:
                factor = 1.0 + self.sparse_margin_k / float(n_r)
                mult[r] = np.clip(mult[r] * factor, self.min_mult, self.max_mult)
                info["sparse_margin_factor"] = float(factor)
                info["eb_mult_xyz"] = [float(x) for x in mult[r]]
            else:
                info["sparse_margin_factor"] = 1.0
        self.multipliers_ = mult.astype(np.float32)
        return self.multipliers_

    def apply_to_model(self, model: nn.Module) -> None:
        buf = getattr(model, "regime_scale_mult", None)
        if buf is None and hasattr(model, "net"):
            buf = getattr(model.net, "regime_scale_mult", None)
        if buf is None:
            raise AttributeError(f"Model {type(model).__name__} has no `regime_scale_mult` buffer")
        with torch.no_grad():
            buf.copy_(torch.as_tensor(self.multipliers_, dtype=torch.float32, device=buf.device))


# ---------------------------------------------------------------------------
# 5. Delta D3: Observable-Stratum-Routed Stage-2 Frozen SpectralNormNPHead
# ---------------------------------------------------------------------------


class StratumRoutedNPHead(nn.Module):
    """Observable-stratum-routed Stage-2 frozen-backbone `SpectralNormNPHead` (`Delta D3`).

    Routes purely on deterministic observable `has_front30_obs` (zero truth leakage,
    `Gate-A atol=0.0`, single-event i.i.d.):
      - `has_front30_obs == 1`: `head_front30` (`in_dim = 551`: `z_fuse + z_si + logits7 +
        f30_logits7 + charm_logit + lcag_stats + o_route`), trained strictly on `Front30_obs`
        events so silicon/LCAG features are NEVER diluted by `96.68%` non-`Front30_obs` `yield_w`!
      - `has_front30_obs == 0`: `head_non_front30` (`in_dim = 272`: `z_fuse + logits7 +
        charm_logit + o_route`), trained strictly with exact physical HT weights.
    """

    def __init__(
        self,
        *,
        f30_in_dim: int = PHASE2_F30_TAIL_DIM,
        non_f30_in_dim: int = PHASE2_NON_F30_TAIL_DIM,
        head_front30: SpectralNormNPHead | None = None,
        head_non_front30: SpectralNormNPHead | None = None,
        use_f30_head: bool = True,
        use_non_f30_head: bool = True,
    ) -> None:
        super().__init__()
        self.f30_in_dim = int(f30_in_dim)
        self.non_f30_in_dim = int(non_f30_in_dim)
        self.head_front30 = head_front30 or SpectralNormNPHead(self.f30_in_dim, hidden_dim=128, max_lipschitz=2.0)
        self.head_non_front30 = head_non_front30 or SpectralNormNPHead(self.non_f30_in_dim, hidden_dim=128, max_lipschitz=2.0)
        self.register_buffer("use_f30_head", torch.tensor(bool(use_f30_head), dtype=torch.bool))
        self.register_buffer("use_non_f30_head", torch.tensor(bool(use_non_f30_head), dtype=torch.bool))

    def forward(
        self,
        feat_f30: torch.Tensor,
        feat_non_f30: torch.Tensor,
        s_ref: torch.Tensor,
        has_front30_obs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s_ref_f = s_ref.detach().float()
        is_f30 = has_front30_obs.bool()
        s_f30 = (
            self.head_front30(feat_f30.detach().float(), s_ref=s_ref_f)["s_np"]
            if bool(self.use_f30_head.item())
            else s_ref_f
        )
        s_non = (
            self.head_non_front30(feat_non_f30.detach().float(), s_ref=s_ref_f)["s_np"]
            if bool(self.use_non_f30_head.item())
            else s_ref_f
        )
        s_np = torch.where(is_f30, s_f30, s_non)
        return {
            "s_np": s_np,
            "s_np_f30": s_f30,
            "s_np_non_f30": s_non,
        }


def build_stratum_tail_features_np(preds: Mapping[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact `(feat_f30 [N, 551], feat_non_f30 [N, 272])` arrays from inference dicts."""
    z_fuse = np.asarray(preds["z_fuse"], dtype=np.float32)
    n = z_fuse.shape[0]
    z_si = (
        np.asarray(preds["z_si"], dtype=np.float32)
        if "z_si" in preds
        else np.zeros((n, z_fuse.shape[1]), dtype=np.float32)
    )
    logits7 = np.asarray(preds["logits7"], dtype=np.float32)
    f30_logits7 = (
        np.asarray(preds["f30_logits7"], dtype=np.float32)
        if "f30_logits7" in preds
        else logits7
    )
    charm = np.asarray(preds["charm_logit"], dtype=np.float32).reshape(n, 1)
    lcag_stats = (
        np.asarray(preds["lcag_stats"], dtype=np.float32)
        if "lcag_stats" in preds
        else np.zeros((n, PHASE2_LCAG_STATS_DIM), dtype=np.float32)
    )
    o_route = np.asarray(preds["o_route"], dtype=np.float32)

    feat_f30 = np.concatenate([z_fuse, z_si, logits7, f30_logits7, charm, lcag_stats, o_route], axis=-1).astype(np.float32)
    feat_non_f30 = np.concatenate([z_fuse, logits7, charm, o_route], axis=-1).astype(np.float32)
    return feat_f30, feat_non_f30


def fit_stratum_routed_head_b_on_train(
    model: "Phase2ModelInterface",
    train_preds: Mapping[str, np.ndarray],
    *,
    label_4_train: np.ndarray,
    ht_weight_train: np.ndarray,
    bg_proc_id_train: np.ndarray,
    has_front30_obs_train: np.ndarray,
    device: torch.device,
    dro_cfg: RUKLDROConfig | None = None,
    enable_inferno: bool = True,
    lambda_inferno: float = 0.08,
) -> tuple[StratumRoutedNPHead, dict[str, Any]]:
    """Fit Stage-2 observable-stratum-routed `StratumRoutedNPHead` (`Delta D3`) and attach to `model`."""
    feat_f30, feat_non_f30 = build_stratum_tail_features_np(train_preds)
    s_tau = np.asarray(train_preds["s_tau"], dtype=np.float32).reshape(-1)
    y4 = np.asarray(label_4_train, dtype=np.int64).reshape(-1)
    w_ht = np.asarray(ht_weight_train, dtype=np.float32).reshape(-1)
    bg_p = np.asarray(bg_proc_id_train, dtype=np.int64).reshape(-1)
    pid6 = np.where(y4 == 2, 0, np.clip(bg_p + 1, 1, 5)).astype(np.int64)
    is_f30 = np.asarray(has_front30_obs_train, dtype=np.bool_).reshape(-1)

    base_cfg = dro_cfg or RUKLDROConfig(
        fpr_bands=(0.01, 0.001),
        band_alphas=(0.55, 0.45),
        band_lambdas=(1.50, 1.50),
        lambda_kl=1.50,
        lr=1.5e-3,
        epochs=12,
        batch_size=1024,
        seed=42,
    )

    def _make_yield_w(mask: np.ndarray, total_scale: float = 1.0) -> np.ndarray:
        sub_pid = pid6[mask]
        sub_w = w_ht[mask].astype(np.float64)
        yw = np.zeros(len(sub_pid), dtype=np.float32)
        target_y = (
            40.0 * total_scale,
            0.160 * 13300.0 * total_scale,
            0.010 * 13300.0 * total_scale,
            0.540 * 13300.0 * total_scale,
            0.040 * 13300.0 * total_scale,
            0.250 * 13300.0 * total_scale,
        )
        for c_id, ty in enumerate(target_y):
            mc = sub_pid == c_id
            if np.any(mc):
                wc = sub_w[mc]
                yw[mc] = (ty * wc / max(float(wc.sum()), 1e-12)).astype(np.float32)
        return yw

    hist_out: dict[str, Any] = {}
    head_f30: SpectralNormNPHead | None = None
    use_f30 = False
    if int(is_f30.sum()) >= 32 and int((y4[is_f30] == 2).sum()) >= 4 and int((y4[is_f30] != 2).sum()) >= 16:
        yw_f30 = _make_yield_w(is_f30, total_scale=0.04)
        head_f30, h_f30 = finetune_frozen_tail_head(
            torch.as_tensor(feat_f30[is_f30], dtype=torch.float32),
            torch.as_tensor(s_tau[is_f30], dtype=torch.float32),
            torch.as_tensor(y4[is_f30] == 2, dtype=torch.bool),
            weights_train=torch.as_tensor(w_ht[is_f30], dtype=torch.float32),
            proc_id_6_train=torch.as_tensor(pid6[is_f30], dtype=torch.long),
            yield_weights_train=torch.as_tensor(yw_f30, dtype=torch.float32),
            enable_inferno=enable_inferno,
            lambda_inferno=lambda_inferno,
            cfg=base_cfg,
            device=device,
        )
        use_f30 = True
        hist_out["front30"] = h_f30
    else:
        hist_out["front30"] = {"skipped": True, "n_events": int(is_f30.sum())}

    non_m = ~is_f30
    head_non: SpectralNormNPHead | None = None
    use_non = False
    if int(non_m.sum()) >= 32 and int((y4[non_m] == 2).sum()) >= 4 and int((y4[non_m] != 2).sum()) >= 16:
        yw_non = _make_yield_w(non_m, total_scale=0.96)
        head_non, h_non = finetune_frozen_tail_head(
            torch.as_tensor(feat_non_f30[non_m], dtype=torch.float32),
            torch.as_tensor(s_tau[non_m], dtype=torch.float32),
            torch.as_tensor(y4[non_m] == 2, dtype=torch.bool),
            weights_train=torch.as_tensor(w_ht[non_m], dtype=torch.float32),
            proc_id_6_train=torch.as_tensor(pid6[non_m], dtype=torch.long),
            yield_weights_train=torch.as_tensor(yw_non, dtype=torch.float32),
            enable_inferno=enable_inferno,
            lambda_inferno=lambda_inferno,
            cfg=base_cfg,
            device=device,
        )
        use_non = True
        hist_out["non_front30"] = h_non
    else:
        hist_out["non_front30"] = {"skipped": True, "n_events": int(non_m.sum())}

    routed = StratumRoutedNPHead(
        f30_in_dim=feat_f30.shape[1],
        non_f30_in_dim=feat_non_f30.shape[1],
        head_front30=head_f30,
        head_non_front30=head_non,
        use_f30_head=use_f30,
        use_non_f30_head=use_non,
    ).to(device)
    routed.eval()
    model.attach_stratum_tail_head(routed)
    return routed, hist_out


# ---------------------------------------------------------------------------
# 6. Universal Phase 2 Model Base Contract (`Phase2ModelInterface`)
# ---------------------------------------------------------------------------


class Phase2ModelInterface(nn.Module):
    """Universal base class / contract implemented by all 6 Phase 2 schemes (`EC-1 .. EC-6`).

    Every subclass MUST:
      - Call `super().__init__(scheme_id="EC-X", z_dim=256)`
      - Produce strictly pure-observable outputs in `forward(batch)` (zero MC truth keys read,
        `Gate-A atol=0.0`, single-event i.i.d. `<= 1e-5`), passing the output dict through
        `self.finalize_phase2_outputs(out, batch)` so ALL mandatory keys are guaranteed present
        and Stage-2 `StratumRoutedNPHead` + `regime_scale_mult` apply uniformly!
      - Override `compute_aux_losses(out, batch)` to return any scheme-specific training-only
        auxiliary losses (e.g. `e1_desat`, `e1_kin`, `e2_track`, `e2_lcag`, `ec3_oc`, `ec5_sally`).
      - Override `shared_branch_groups()` (or rely on default filtering via `STANDARD_HEAD_SUBSTRINGS`)
        so dedicated heads ALWAYS receive `1.0x` unmodified gradients.
      - Override `cal_coadapt_parameters()` if the scheme warm-starts `E1-E`'s `cal_encoder` so
        `train_phase2_scheme` automatically applies Delta D5 (`2`-ep freeze -> `0.15x` LR)!
    """

    def __init__(self, *, scheme_id: str, z_dim: int = PHASE2_Z_DIM) -> None:
        super().__init__()
        self.scheme_id = str(scheme_id)
        self.z_dim = int(z_dim)
        self.register_buffer("regime_scale_mult", torch.ones((4, 3), dtype=torch.float32))
        self.stratum_tail_head: StratumRoutedNPHead | None = None

    def attach_stratum_tail_head(self, head: StratumRoutedNPHead) -> None:
        self.stratum_tail_head = head
        self.stratum_tail_head.eval()
        for p in self.stratum_tail_head.parameters():
            p.requires_grad_(False)

    def build_tail_features(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o_route = batch["o_route"].float()
        z_fuse = out["z_fuse"].float()
        bsz = z_fuse.shape[0]
        dev = z_fuse.device
        z_si = out.get("z_si", torch.zeros_like(z_fuse)).float()
        logits7 = out["logits7"].float()
        f30_logits7 = out.get("f30_logits7", logits7).float()
        charm = out["charm_logit"].float().reshape(bsz, 1)
        lcag_stats = out.get(
            "lcag_stats",
            torch.zeros((bsz, PHASE2_LCAG_STATS_DIM), dtype=torch.float32, device=dev),
        ).float()
        feat_f30 = torch.cat([z_fuse, z_si, logits7, f30_logits7, charm, lcag_stats, o_route], dim=-1)
        feat_non_f30 = torch.cat([z_fuse, logits7, charm, o_route], dim=-1)
        return feat_f30, feat_non_f30

    def finalize_phase2_outputs(
        self,
        out: dict[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Standardize mandatory FP32 keys, apply EB PV multipliers, and apply Stage-2 `StratumRoutedNPHead`."""
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            logits7 = out["logits7"].float()
            out["logits7"] = logits7
            if "probs4" not in out:
                probs4 = marginal_four_from_seven_fp32(logits7) if logits7.shape[-1] == 7 else F.softmax(logits7, dim=-1)
                out["probs4"] = probs4
            else:
                probs4 = out["probs4"].float()
                out["probs4"] = probs4
            if "s_tau" not in out:
                out["s_tau"] = canonical_tau_log_odds(probs4)
            else:
                out["s_tau"] = out["s_tau"].float()

            out["proc5_logits"] = out["proc5_logits"].float()
            out["charm_logit"] = out["charm_logit"].float().reshape(bsz)
            out["v_pv_mm"] = out["v_pv_mm"].float()
            base_sc = out.get("base_scale_pv_mm", out.get("scale_pv_mm")).float().clamp_min(0.05)
            out["base_scale_pv_mm"] = base_sc

            has_f30 = (
                batch["has_front30_obs"].bool()
                if "has_front30_obs" in batch
                else (o_route[:, 0] > 0.5)
            )
            reg_id = (
                batch["regime_obs_id"].long().clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(has_f30, 0, 2).long()
            )
            mult = self.regime_scale_mult[reg_id]
            out["scale_pv_mm"] = (base_sc * mult).clamp_min(0.05)

            if "v_sv_mm" not in out:
                out["v_sv_mm"] = out["v_pv_mm"].clone()
            else:
                out["v_sv_mm"] = out["v_sv_mm"].float()
            if "sv_logit" not in out:
                out["sv_logit"] = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            else:
                out["sv_logit"] = out["sv_logit"].float().reshape(bsz)

            if "z_si" not in out:
                out["z_si"] = torch.zeros((bsz, self.z_dim), dtype=torch.float32, device=dev)
            if "f30_logits7" not in out:
                out["f30_logits7"] = logits7
            else:
                out["f30_logits7"] = out["f30_logits7"].float()
            if "lcag_stats" not in out:
                out["lcag_stats"] = torch.zeros((bsz, PHASE2_LCAG_STATS_DIM), dtype=torch.float32, device=dev)
            else:
                out["lcag_stats"] = out["lcag_stats"].float()

            if self.stratum_tail_head is not None:
                feat_f30, feat_non = self.build_tail_features(out, batch)
                t_out = self.stratum_tail_head(feat_f30, feat_non, out["s_tau"], has_f30)
                out["s_np"] = t_out["s_np"]
            else:
                out["s_np"] = out["s_tau"]

        return out

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Override in subclasses to return training-only auxiliary losses (`e1_desat`, `e2_track`, etc.)."""
        del out, batch
        return {}

    def cal_coadapt_parameters(self) -> list[nn.Parameter]:
        """Override to return warm-started `cal_encoder` params for 2-ep freeze -> `0.15x` LR co-adaptation."""
        return []

    def set_cal_coadapt_frozen(self, frozen: bool) -> None:
        """Freeze or unfreeze warm-started `cal_encoder` parameters (Delta D5)."""
        for p in self.cal_coadapt_parameters():
            p.requires_grad_(not frozen)
        cal_mod = getattr(self, "cal_encoder", None)
        if cal_mod is None and hasattr(self, "net"):
            cal_mod = getattr(self.net, "cal_encoder", None)
        if cal_mod is not None:
            cal_mod.eval() if frozen else cal_mod.train()

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        """Return named shared trunk parameter groups (EXCLUDING all dedicated task heads!)."""
        groups: dict[str, list[nn.Parameter]] = {
            "cal_encoder": [],
            "si_encoder": [],
            "spec_encoder": [],
            "fusion": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(hs in name for hs in STANDARD_HEAD_SUBSTRINGS):
                continue
            if "cal_encoder" in name or "desat" in name or "hgp" in name or "spconv" in name:
                groups["cal_encoder"].append(p)
            elif "si_encoder" in name or "tracker" in name or "acorn" in name or "lcag" in name or "condense" in name:
                groups["si_encoder"].append(p)
            elif "spec_encoder" in name:
                groups["spec_encoder"].append(p)
            else:
                groups["fusion"].append(p)
        return {k: v for k, v in groups.items() if len(v) > 0}


# ---------------------------------------------------------------------------
# 7. Zero-Truncation Bounded-Prefetch Phase 2 Loader (`Phase2CSRLoader`)
# ---------------------------------------------------------------------------


def _np_batch_to_torch(
    np_batch: dict[str, np.ndarray],
    *,
    bal_ht_weights: np.ndarray | None = None,
    idx_slice: np.ndarray | None = None,
    include_truth: bool = False,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in np_batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
    if "pix_mask" in out and "pix_valid" not in out:
        out["pix_valid"] = out["pix_mask"]
    if "bar_mask" in out and "bar_valid" not in out:
        out["bar_valid"] = out["bar_mask"]
    if "spec_mask" in out and "spec_valid" not in out:
        out["spec_valid"] = out["spec_mask"]
    if include_truth:
        if "vertex_xyz_mm" in out and "vertex_valid" not in out:
            out["vertex_valid"] = torch.isfinite(out["vertex_xyz_mm"]).all(dim=-1)
        if bal_ht_weights is not None and idx_slice is not None:
            out["bal_ht_weight"] = torch.from_numpy(bal_ht_weights[idx_slice].astype(np.float32, copy=False))
    return out


class Phase2CSRLoader:
    """Zero-truncation, bounded `deque(maxlen=2)` thread-prefetched loader for Phase 2 (`EC-1..EC-6`).

    Emits:
      - Zero-truncation `(B, 2, 54, 40)` `scint_pe_grid`, `scint_time_grid`, `scint_time_valid_grid`
      - Optional 0%-truncation CSR `bar_*` arrays (`include_bar_csr=True`, `max_bars=4320`, for `EC-5`)
      - Precomputed pure-observable `v_anchor_mm`, `has_si_obs`, `spec_feat (B, 24)`, `global_feat (B, 32)`
      - When `include_truth=True`: `true_bar_edep_grid (B, 2, 54, 40)` & `true_bar_edep_mev_sum (B,)`
        so `compute_dampe_desat_loss` runs with 0% truncation alongside silicon/kinematic truth!
    """

    def __init__(
        self,
        shard: FastCSRShard,
        indices: np.ndarray,
        *,
        batch_size: int = 128,
        shuffle: bool = False,
        seed: int = 42,
        max_pix: int = 2048,
        max_bars: int = 4320,
        max_spec: int = 32,
        include_truth: bool = False,
        include_bar_csr: bool = False,
        bal_ht_weights: np.ndarray | None = None,
        v_anchor_mm: np.ndarray | None = None,
        has_si_obs: np.ndarray | None = None,
        spec_feat: np.ndarray | None = None,
        global_feat: np.ndarray | None = None,
        extra_sv_xyz: np.ndarray | None = None,
    ) -> None:
        self.shard = shard
        self.indices = np.asarray(indices, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch_counter = 0
        self.max_pix = int(max_pix)
        self.max_bars = int(max_bars)
        self.max_spec = int(max_spec)
        self.include_truth = bool(include_truth)
        self.include_bar_csr = bool(include_bar_csr)
        self.bal_ht_weights = bal_ht_weights
        self.v_anchor_mm = v_anchor_mm
        self.has_si_obs = has_si_obs
        self.spec_feat = spec_feat
        self.global_feat = global_feat
        self.extra_sv_xyz = extra_sv_xyz

    def __len__(self) -> int:
        return max(1, math.ceil(len(self.indices) / self.batch_size))

    def _build_one_batch(self, idx_chunk: np.ndarray) -> dict[str, torch.Tensor]:
        raw = self.shard.get_batch(
            idx_chunk,
            max_pix=self.max_pix,
            max_bars=self.max_bars if self.include_bar_csr else 1,
            max_spec=self.max_spec,
            include_cal_grid=False,
            include_flanks=False,
            include_truth=self.include_truth,
        )
        if not self.include_bar_csr:
            for drop_k in (
                "bar_station", "bar_view", "bar_idx", "bar_pe_sat", "bar_e_tobit_mev",
                "bar_is_sat", "bar_time_ns", "bar_flanks_pe", "bar_mask", "bar_true_edep_mev",
            ):
                raw.pop(drop_k, None)

        # Always assemble exact zero-truncation (B, 2, 54, 40) scintillator grids directly from CSR
        bsz = len(idx_chunk)
        _, full_g, full_lens = self.shard._gather_csr(self.shard["bar_indptr"], idx_chunk, max_len=None)
        pe_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32)
        time_grid = np.full((bsz, 2, 54, 40), -1.0, dtype=np.float32)
        tv_grid = np.zeros((bsz, 2, 54, 40), dtype=np.bool_)
        has_true_bar = self.include_truth and ("bar_true_edep_mev" in self.shard)
        true_bar_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32) if has_true_bar else None
        true_bar_sum = np.zeros((bsz,), dtype=np.float32) if has_true_bar else None

        if len(full_g) > 0:
            ev_b = np.repeat(np.arange(bsz, dtype=np.int32), full_lens)
            st_b = np.asarray(self.shard["bar_station"][full_g], dtype=np.int32)
            vi_b = np.asarray(self.shard["bar_view_idx"][full_g], dtype=np.uint8)
            vw_b = ((vi_b >> 6) & 1).astype(np.int32)
            bi_b = (vi_b & 0x3F).astype(np.int32)
            pe_b = np.asarray(self.shard["bar_pe_sat"][full_g], dtype=np.float32)
            tm_b = np.asarray(self.shard["bar_time_ns"][full_g], dtype=np.float32)
            has_t = (pe_b >= 3.0) & np.isfinite(tm_b) & (tm_b >= 0.0)
            pe_grid[ev_b, vw_b, st_b, bi_b] = pe_b
            time_grid[ev_b, vw_b, st_b, bi_b] = np.where(has_t, tm_b, -1.0)
            tv_grid[ev_b, vw_b, st_b, bi_b] = has_t
            if has_true_bar and true_bar_grid is not None and true_bar_sum is not None:
                te_b = np.maximum(np.asarray(self.shard["bar_true_edep_mev"][full_g], dtype=np.float32), 0.0)
                true_bar_grid[ev_b, vw_b, st_b, bi_b] = te_b
                np.add.at(true_bar_sum, ev_b, te_b)

        raw["scint_pe_grid"] = pe_grid
        raw["scint_time_grid"] = time_grid
        raw["scint_time_valid_grid"] = tv_grid
        if has_true_bar and true_bar_grid is not None and true_bar_sum is not None:
            raw["true_bar_edep_grid"] = true_bar_grid
            raw["true_bar_edep_mev_sum"] = true_bar_sum

        if self.v_anchor_mm is not None:
            raw["v_anchor_mm"] = self.v_anchor_mm[idx_chunk]
        if self.has_si_obs is not None:
            raw["has_si_obs"] = self.has_si_obs[idx_chunk]
        if self.spec_feat is not None:
            raw["spec_feat"] = self.spec_feat[idx_chunk]
        if self.global_feat is not None:
            raw["global_feat"] = self.global_feat[idx_chunk]
        if self.include_truth and self.extra_sv_xyz is not None and "true_sv_xyz_mm" not in raw:
            raw["true_sv_xyz_mm"] = self.extra_sv_xyz[idx_chunk]

        return _np_batch_to_torch(
            raw,
            bal_ht_weights=self.bal_ht_weights,
            idx_slice=idx_chunk,
            include_truth=self.include_truth,
        )

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        order = self.indices.copy()
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch_counter * 1009)
            rng.shuffle(order)
            self.epoch_counter += 1

        chunks = [order[st : st + self.batch_size] for st in range(0, len(order), self.batch_size)]
        prefetch = 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            q: deque = deque(maxlen=prefetch)
            next_sub = 0
            while next_sub < min(prefetch, len(chunks)):
                q.append(pool.submit(self._build_one_batch, chunks[next_sub]))
                next_sub += 1
            while q:
                fut = q.popleft()
                batch_out = fut.result()
                del fut
                if next_sub < len(chunks):
                    q.append(pool.submit(self._build_one_batch, chunks[next_sub]))
                    next_sub += 1
                yield batch_out


def load_phase2_shard_context(
    split_name: str,
    *,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Open an unsealed Phase-0 shard (`train80k`, `dev_screen`, `dev_val`) + pure-obs aux tables."""
    root = Path(cache_root) if cache_root is not None else GEN5_CACHE_ROOT
    fname_map = {
        "train80k": "train80k_ht_csr.npz",
        "dev_screen": "dev_screen_csr.npz",
        "dev_val": "dev_val_csr.npz",
    }
    if split_name not in fname_map:
        raise ValueError(f"Unknown unsealed split {split_name!r}; allowed: {tuple(fname_map)}")
    path = root / fname_map[split_name]
    assert_unsealed_mc8588_path(path)
    shard = open_fast_csr_shard(path)
    geom = load_geometry_p0()
    v_anchor_mm, has_si_obs = _precompute_shard_pv_anchors(shard, geom)
    spec_feat, global_feat = _precompute_shard_aux_features(shard)
    ctx: dict[str, Any] = {
        "path": path,
        "shard": shard,
        "v_anchor_mm": v_anchor_mm,
        "has_si_obs": has_si_obs,
        "spec_feat": spec_feat,
        "global_feat": global_feat,
    }
    if split_name == "train80k":
        ht_w = np.asarray(shard["ht_weight"][:], dtype=np.float32) if "ht_weight" in shard else np.ones(len(shard), dtype=np.float32)
        y4 = np.asarray(shard["label_4"][:], dtype=np.int64)
        ctx["bal_ht_weights"] = compute_within_class_bal_ht_weights(ht_w, y4)
    return ctx


def extract_phase2_meta(shard: FastCSRShard, indices: np.ndarray | None = None) -> dict[str, Any]:
    """Load compact event-level metadata & NSBI routing observables for Phase 2 scorecard evaluation."""
    idx = np.arange(len(shard), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    v_xyz = np.asarray(shard["vertex_xyz_mm"][idx], dtype=np.float32)
    scint_pe = np.asarray(shard["scint_pe_sum"][idx], dtype=np.float64)
    scint_front_pe = np.asarray(shard["scint_front_pe_sum"][idx], dtype=np.float64)
    pi0_em_frac = np.clip(scint_front_pe / np.maximum(scint_pe, 1.0), 0.0, 1.0).astype(np.float32)
    n_inbore = np.asarray(shard["n_inbore_tracks"][idx], dtype=np.int64)
    return {
        "label_4": np.asarray(shard["label_4"][idx], dtype=np.int64),
        "label_7": np.asarray(shard["label_7"][idx], dtype=np.int64),
        "bg_proc_id": np.asarray(shard["bg_proc_id"][idx], dtype=np.int64),
        "charm_flag": np.asarray(shard["charm_flag"][idx], dtype=np.bool_),
        "is_w184": np.asarray(shard["is_w184"][idx], dtype=np.bool_),
        "regime_obs_id": np.asarray(shard["regime_obs_id"][idx], dtype=np.int64),
        "has_front30_obs": np.asarray(shard["has_front30_obs"][idx], dtype=np.bool_),
        "ht_weight": np.asarray(shard["ht_weight"][idx], dtype=np.float64) if "ht_weight" in shard else np.ones(len(idx), dtype=np.float64),
        "chunk_id": np.asarray(shard["chunk_id"][idx], dtype=np.int64),
        "init_e_gev": np.asarray(shard["init_e_gev"][idx], dtype=np.float32),
        "vertex_xyz_mm": v_xyz,
        "vertex_valid": np.all(np.isfinite(v_xyz), axis=1),
        "nsbi_obs": {
            "regime_obs_id": np.asarray(shard["regime_obs_id"][idx], dtype=np.int64),
            "n_inbore_muons": n_inbore,
            "n_inbore_tracks": n_inbore,
            "has_os_dimuon": np.asarray(shard["has_os_dimuon"][idx], dtype=np.bool_),
            "pi0_em_frac": pi0_em_frac,
            "lead_inbore_p_gev": np.asarray(shard["lead_inbore_p_gev"][idx], dtype=np.float32),
            "scint_pe_sum": scint_pe.astype(np.float32),
            "scint_front_pe_sum": scint_front_pe.astype(np.float32),
            "n_sat_bars": np.asarray(shard["n_sat_bars"][idx], dtype=np.int64),
        },
    }


def attach_nsbi_pred_obs(
    meta: Mapping[str, Any],
    preds: Mapping[str, np.ndarray],
    *,
    use_tail_score: bool = True,
) -> dict[str, Any]:
    """Attach pure model-predicted routing observables (`tau_llr`, `charm_prob`, `has_prompt_e`)."""
    out_meta = dict(meta)
    obs = dict(meta.get("nsbi_obs", {}))
    score_key = "s_np" if (use_tail_score and "s_np" in preds) else "s_tau"
    obs["tau_llr"] = np.asarray(preds[score_key], dtype=np.float64).reshape(-1)
    if "charm_logit" in preds:
        ch_l = np.clip(np.asarray(preds["charm_logit"], dtype=np.float64).reshape(-1), -30.0, 30.0)
        obs["charm_prob"] = 1.0 / (1.0 + np.exp(-ch_l))
    if "probs4" in preds:
        p4 = np.asarray(preds["probs4"], dtype=np.float64)
        obs["has_prompt_e"] = (p4[:, 0] >= 0.50)
    out_meta["nsbi_obs"] = obs
    return out_meta


# ---------------------------------------------------------------------------
# 8. Unified Stage-1 Training (with 2-Ep Freeze -> 0.15x LR Co-Adaptation)
# ---------------------------------------------------------------------------


@dataclass
class Phase2TrainConfig:
    epochs: int = 16
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 2e-4
    cal_warmup_epochs: int = 2
    cal_lr_mult: float = 0.15
    grad_cap_ratio: float = 0.50
    grad_cap_every: int = 8
    use_amp: bool = True
    seed: int = 42
    ratio_loss_weight: float = 0.15
    charm_loss_weight: float = 0.18
    f30_aux_weight: float = 0.40
    pv_loss_weight: float = 0.25
    sv_loss_weight: float = 0.10
    aux_custom_weight: float = 0.25
    enable_default_sv_reg: bool = True


def train_phase2_scheme(
    model: Phase2ModelInterface,
    train_loader: Any,
    device: torch.device,
    *,
    cfg: Phase2TrainConfig | None = None,
    extra_aux_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]] | None = None,
    extra_primary_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], torch.Tensor | None] | None = None,
    scheme_name: str | None = None,
) -> dict[str, Any]:
    """Train one Phase 2 scheme with exact anti-collapse protections (Section 2.2 + D3/D5).

    Features:
      - Warm-started `E1-E` `cal_encoder` stays frozen for `cal_warmup_epochs=2`, then unfreezes
        smoothly at `cal_lr_mult=0.15` LR (`Delta D5`).
      - Unweighted `Front30_obs` `0.40 * CE` on `out["f30_logits7"]` inside `l_primary`.
      - 2-pass shared-trunk gradient capping (`gamma_head == 1.0` strictly on dedicated heads).
      - `/ 10.0 mm` SV coordinate scaling and strictly FP32 proper losses.
    """
    cfg = cfg or Phase2TrainConfig()
    name = scheme_name or getattr(model, "scheme_id", "phase2_scheme")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device)
    cal_params = model.cal_coadapt_parameters()
    cal_param_ids = {id(p) for p in cal_params}
    main_params = [p for p in model.parameters() if id(p) not in cal_param_ids]

    param_groups: list[dict[str, Any]] = [
        {"params": main_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
    ]
    if cal_params:
        param_groups.append(
            {"params": cal_params, "lr": cfg.lr * cfg.cal_lr_mult, "weight_decay": cfg.weight_decay}
        )

    # Apply initial warm-start freeze if cal_warmup_epochs > 0
    cal_unfroze_at_epoch: int | None = None
    if cal_params and cfg.cal_warmup_epochs > 0:
        model.set_cal_coadapt_frozen(True)
    elif cal_params:
        model.set_cal_coadapt_frozen(False)
        cal_unfroze_at_epoch = 0

    branch_groups = {bn: plist for bn, plist in model.shared_branch_groups().items() if len(plist) > 0}
    capper = PerBranchEMAGradCapper(cap_ratio=cfg.grad_cap_ratio, ema_beta=0.85, project_conflicts=True)
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs * steps_per_ep), eta_min=cfg.lr * 0.03)

    amp_dtype = _amp_dtype_for_device(device, cfg.use_amp)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    last_aux_gammas: dict[str, float] = {}
    last_branch_gamma: dict[str, float] = {}
    max_observed_post_cap_ratio = 0.0
    n_cap_steps = 0
    t0 = time.time()
    history: list[dict[str, float]] = []

    for ep in range(cfg.epochs):
        model.train()
        if cal_params:
            if ep < cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(True)
            elif ep == cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(False)
                cal_unfroze_at_epoch = ep
                branch_groups = {bn: plist for bn, plist in model.shared_branch_groups().items() if len(plist) > 0}

        ep_prim = 0.0
        ep_aux = 0.0
        n_steps = 0
        for step_i, raw_batch in enumerate(train_loader):
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            y4 = batch["label_4"].long()
            y7 = batch["label_7"].long() if "label_7" in batch else y4
            bg_pid = batch["bg_proc_id"].long() if "bg_proc_id" in batch else torch.where(y4 == 3, 4, y4.clamp(0, 3))
            pid6 = torch.where(y4 == 2, 0, (bg_pid + 1).clamp(1, 5))
            ch = batch["charm_flag"].float() if "charm_flag" in batch else torch.zeros_like(y4, dtype=torch.float32)
            w_key = "bal_ht_weight" if "bal_ht_weight" in batch else "ht_weight"
            w = batch[w_key].float().clamp_min(1e-6) if w_key in batch else torch.ones_like(y4, dtype=torch.float32)
            w_norm = w / w.mean().clamp_min(1e-6)
            vv = batch["vertex_valid"] > 0 if "vertex_valid" in batch else torch.ones_like(y4, dtype=torch.bool)
            has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else (batch["o_route"][:, 0] > 0.5).float()
            has_f30 = (
                batch["has_front30_obs"].bool()
                if "has_front30_obs" in batch
                else (batch["o_route"][:, 0] > 0.5)
            )

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch)

            with torch.amp.autocast(device_type=device.type, enabled=False):
                l_ce = menon_logit_adjusted_ce(
                    out["logits7"].float(),
                    y7,
                    marginal_7_to_4=(out["logits7"].shape[-1] == 7),
                    label_4=y4,
                    tau_adjust=0.0,
                    sample_weight=w_norm,
                )
                focus_w = torch.sigmoid(out["s_tau"].detach().float()).unsqueeze(-1).expand(-1, 5) + 0.15
                l_ratio, _ = symmetric_focus_process_ratio_loss(
                    out["proc5_logits"].float(),
                    pid6,
                    sample_weight=w_norm,
                    focus_weights_5=focus_w,
                )
                l_charm = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float(),
                    ch,
                    pos_weight=torch.tensor(3.0, device=device),
                )
                l_primary = l_ce + cfg.ratio_loss_weight * l_ratio + cfg.charm_loss_weight * l_charm

                # Unweighted Front30_obs representation CE inside l_primary (14x silicon Fisher boost)
                if cfg.f30_aux_weight > 0.0 and "f30_logits7" in out and has_f30.any():
                    f30_lg = out["f30_logits7"].float()[has_f30]
                    if f30_lg.requires_grad:
                        l_f30 = menon_logit_adjusted_ce(
                            f30_lg,
                            y7[has_f30],
                            marginal_7_to_4=(f30_lg.shape[-1] == 7),
                            label_4=y4[has_f30],
                            tau_adjust=0.0,
                        )
                        l_primary = l_primary + cfg.f30_aux_weight * l_f30

                if extra_primary_loss_fn is not None:
                    l_ext_p = extra_primary_loss_fn(out, batch)
                    if l_ext_p is not None and l_ext_p.requires_grad:
                        l_primary = l_primary + l_ext_p.float()

                aux_dict: dict[str, torch.Tensor] = {}
                if "vertex_xyz_mm" in batch:
                    f30_vv = vv & (has_si > 0.5)
                    sc_vv = vv & (has_si <= 0.5)
                    l_pv_si = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        f30_vv,
                        df=3.0,
                        min_scale_mm=0.05,
                    )
                    l_pv_sc = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        sc_vv,
                        df=3.0,
                        min_scale_mm=1.00,
                    )
                    l_pv = 0.65 * l_pv_si + 0.35 * l_pv_sc
                    if ep < 3 and f30_vv.any():
                        l_pv = l_pv + 0.35 * F.smooth_l1_loss(
                            out["v_pv_mm"][f30_vv].float(),
                            batch["vertex_xyz_mm"][f30_vv].float(),
                            beta=0.25,
                        )
                    if l_pv.requires_grad:
                        aux_dict["aux_pv"] = cfg.pv_loss_weight * l_pv

                if cfg.enable_default_sv_reg and ("has_true_sv" in batch) and ("true_sv_xyz_mm" in batch):
                    sv_m = batch["has_true_sv"] > 0
                    l_sv_cls = F.binary_cross_entropy_with_logits(out["sv_logit"].float(), sv_m.float())
                    if sv_m.any():
                        l_sv_reg = F.smooth_l1_loss(
                            out["v_sv_mm"][sv_m].float() / 10.0,
                            batch["true_sv_xyz_mm"][sv_m].float() / 10.0,
                            beta=1.0,
                        )
                    else:
                        l_sv_reg = out["v_sv_mm"].sum() * 0.0
                    l_sv = cfg.sv_loss_weight * (l_sv_cls + 0.5 * l_sv_reg)
                    if l_sv.requires_grad:
                        aux_dict["aux_sv"] = l_sv

                # Model-native scheme-specific aux losses
                model_aux = model.compute_aux_losses(out, batch)
                for ak, av in model_aux.items():
                    if av is not None and av.requires_grad:
                        aux_dict[ak] = cfg.aux_custom_weight * av.float()

                if extra_aux_loss_fn is not None:
                    ext = extra_aux_loss_fn(out, batch)
                    for ek, ev in ext.items():
                        if ev is not None and ev.requires_grad:
                            aux_dict[ek] = cfg.aux_custom_weight * ev.float()

            if aux_dict and branch_groups and (step_i % cfg.grad_cap_every == 0):
                prim_for_cap = scaler.scale(l_primary) if use_scaler else l_primary
                aux_for_cap = {ak: (scaler.scale(av) if use_scaler else av) for ak, av in aux_dict.items()}
                tel = capper.backward_with_cap(model, prim_for_cap, aux_for_cap, branch_groups=branch_groups)
                n_cap_steps += 1
                max_observed_post_cap_ratio = max(max_observed_post_cap_ratio, float(tel["max_post_cap_ratio"]))
                for ak in aux_dict:
                    ak_gammas = [
                        float(tel["branches"][bn]["aux"][ak]["gamma"])
                        for bn in branch_groups
                        if bn in tel["branches"] and ak in tel["branches"][bn].get("aux", {})
                    ]
                    if ak_gammas:
                        last_aux_gammas[ak] = min(ak_gammas)
                for bn in branch_groups:
                    b_aux = tel.get("branches", {}).get(bn, {}).get("aux", {})
                    if b_aux:
                        b_gammas = [float(info["gamma"]) for info in b_aux.values() if "gamma" in info]
                        if b_gammas:
                            last_branch_gamma[bn] = float(min(max(min(b_gammas), 0.05), 1.0))
                if use_scaler:
                    scaler.unscale_(opt)
            else:
                if aux_dict:
                    aux_sum = sum(aux_dict.values())
                    (scaler.scale(aux_sum) if use_scaler else aux_sum).backward(retain_graph=True)
                    with torch.no_grad():
                        scaled_ids: set[int] = set()
                        for bn, plist in branch_groups.items():
                            g_b = float(last_branch_gamma.get(bn, cfg.grad_cap_ratio))
                            for p in plist:
                                pid = id(p)
                                if p.grad is not None and pid not in scaled_ids:
                                    p.grad.mul_(g_b)
                                    scaled_ids.add(pid)
                    (scaler.scale(l_primary) if use_scaler else l_primary).backward()
                    if use_scaler:
                        scaler.unscale_(opt)
                else:
                    (scaler.scale(l_primary) if use_scaler else l_primary).backward()
                    if use_scaler:
                        scaler.unscale_(opt)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()

            ep_prim += float(l_primary.detach().item())
            ep_aux += float(sum(v.detach().item() for v in aux_dict.values())) if aux_dict else 0.0
            n_steps += 1

        history.append(
            {
                "epoch": ep + 1,
                "primary_loss": ep_prim / max(n_steps, 1),
                "aux_loss": ep_aux / max(n_steps, 1),
                "cal_unfrozen": 1.0 if (not cal_params or ep >= cfg.cal_warmup_epochs) else 0.0,
            }
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "scheme_name": name,
        "elapsed_s": float(time.time() - t0),
        "epochs": cfg.epochs,
        "amp_dtype": str(amp_dtype),
        "peak_vram_mb": peak_vram_mb,
        "cal_unfroze_at_epoch": cal_unfroze_at_epoch,
        "n_grad_cap_steps": int(n_cap_steps),
        "max_post_cap_ratio": float(max_observed_post_cap_ratio),
        "final_aux_gammas": {k: float(v) for k, v in last_aux_gammas.items()},
        "final_branch_gammas": {k: float(v) for k, v in last_branch_gamma.items()},
        "history": history,
    }


# ---------------------------------------------------------------------------
# 9. Pure-Observable Inference & Frozen EC-1 Embedding Cache (for EC-4)
# ---------------------------------------------------------------------------


_CORE_INFER_KEYS: tuple[str, ...] = (
    "logits7",
    "probs4",
    "s_tau",
    "s_np",
    "proc5_logits",
    "charm_logit",
    "v_pv_mm",
    "scale_pv_mm",
    "base_scale_pv_mm",
    "v_sv_mm",
    "sv_logit",
    "z_fuse",
    "z_si",
    "f30_logits7",
    "lcag_stats",
)
_OPT_INFER_KEYS: tuple[str, ...] = (
    "cal_kin_vec_pred",
    "cal_cov_pt_gev2",
    "cal_pt_had_gev",
    "cal_cos_philH",
    "sally_tangents",
    "iwae_ess",
)


@torch.no_grad()
def infer_phase2_model(
    model: Phase2ModelInterface,
    loader: Any,
    device: torch.device,
    *,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Run strictly pure-observable inference collecting ALL Delta D3 & optional EC-4/EC-5 keys."""
    model.eval()
    amp_dtype = _amp_dtype_for_device(device, use_amp)
    chunks: dict[str, list[np.ndarray]] = {k: [] for k in _CORE_INFER_KEYS}
    chunks["o_route"] = []
    chunks["has_front30_obs"] = []
    opt_chunks: dict[str, list[np.ndarray]] = {}

    for raw_batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_batch.items()
        }
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(batch)
        for k in _CORE_INFER_KEYS:
            chunks[k].append(out[k].float().cpu().numpy())
        o_r = batch["o_route"].float()
        chunks["o_route"].append(o_r.cpu().numpy())
        has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_r[:, 0] > 0.5)
        chunks["has_front30_obs"].append(has_f30.cpu().numpy())
        for ok in _OPT_INFER_KEYS:
            if ok in out and isinstance(out[ok], torch.Tensor):
                opt_chunks.setdefault(ok, []).append(out[ok].float().cpu().numpy())

    res = {k: np.concatenate(v, axis=0) for k, v in chunks.items()}
    for ok, ov in opt_chunks.items():
        if len(ov) == len(chunks["logits7"]):
            res[ok] = np.concatenate(ov, axis=0)
    return res


def save_frozen_ec1_embeddings(
    path: Path,
    *,
    train_preds: Mapping[str, np.ndarray],
    screen_preds: Mapping[str, np.ndarray],
    val_preds: Mapping[str, np.ndarray],
) -> Path:
    """Persist frozen `EC-1` embeddings + `E1-E` `(kin_vec_pred, cov_pt_gev2)` for `EC-4` probe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    keep_keys = (
        "z_fuse",
        "z_si",
        "logits7",
        "f30_logits7",
        "probs4",
        "s_tau",
        "s_np",
        "proc5_logits",
        "charm_logit",
        "v_pv_mm",
        "scale_pv_mm",
        "base_scale_pv_mm",
        "v_sv_mm",
        "sv_logit",
        "lcag_stats",
        "o_route",
        "has_front30_obs",
        "cal_kin_vec_pred",
        "cal_cov_pt_gev2",
        "cal_cos_philH",
    )
    payload: dict[str, np.ndarray] = {}
    for split, preds in (("train", train_preds), ("screen", screen_preds), ("val", val_preds)):
        for k in keep_keys:
            if k in preds:
                arr = np.asarray(preds[k])
                if arr.dtype == np.float64:
                    arr = arr.astype(np.float32)
                payload[f"{split}_{k}"] = arr
    np.savez(path, **payload)
    return path


def load_frozen_ec1_embeddings(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """Load frozen `EC-1` embeddings split into `{'train': ..., 'screen': ..., 'val': ...}`."""
    assert_unsealed_mc8588_path(path)
    z = np.load(path, allow_pickle=False)
    out: dict[str, dict[str, np.ndarray]] = {"train": {}, "screen": {}, "val": {}}
    for k in z.files:
        for split in ("train", "screen", "val"):
            pref = f"{split}_"
            if k.startswith(pref):
                out[split][k[len(pref):]] = z[k]
                break
    return out


# ---------------------------------------------------------------------------
# 10. Universal Phase 2 Scorecard, Paired Tests & Formal Go/Kill Gate Evaluator
# ---------------------------------------------------------------------------


def evaluate_phase2_scorecard(
    *,
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, Any],
    use_tail_score: bool = True,
    eb_calibrator: SparseSafeEmpiricalBayesPVPullCalibrator | None = None,
    syst_cfg: NSBISystematicsConfig | None = None,
    n_boot: int = 2000,
    seed: int = 2026333,
) -> tuple[dict[str, Any], SparseSafeEmpiricalBayesPVPullCalibrator]:
    """Evaluate one Phase 2 run with Delta D5 sparse-safe EB PV calibrator + 7-group scorecard."""
    cal = eb_calibrator or SparseSafeEmpiricalBayesPVPullCalibrator()
    sc_meta = attach_nsbi_pred_obs(screen_meta, screen_preds, use_tail_score=use_tail_score)
    va_meta = attach_nsbi_pred_obs(val_meta, val_preds, use_tail_score=use_tail_score)
    card = evaluate_rung_full_scorecard(
        screen_preds=screen_preds,
        screen_meta=sc_meta,
        val_preds=val_preds,
        val_meta=va_meta,
        use_tail_score=use_tail_score,
        eb_calibrator=cal,
        syst_cfg=syst_cfg or NSBISystematicsConfig(),
        n_boot=n_boot,
        seed=seed,
    )
    return card, cal


def extract_phase2_headline(
    card: Mapping[str, Any],
    *,
    screen_preds: Mapping[str, np.ndarray] | None = None,
    screen_meta: Mapping[str, Any] | None = None,
    val_preds: Mapping[str, np.ndarray] | None = None,
    val_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract canonical flat headline dict across Full-Target, `Front30_obs`, and `ScintOnly_obs`."""
    g1 = card.get("group1_bulk_calibration", {})
    g2 = card.get("group2_extreme_tail", {})
    g4 = card.get("group4_three_way_charm_auroc", {})
    g5 = card.get("group5_physics_reconstruction", {})
    g6 = card.get("group6_dual_track_regions", {})
    g7 = card.get("group7_matched_sys_nsbi", {})

    full_g6 = g6.get("Full-Target", {})
    f30_g6 = g6.get("Front30_obs", {})
    sc_g6 = g6.get("ScintOnly_obs", {})
    pv_9 = g5.get("pv_9x9", {})
    pv_f30 = pv_9.get("regions", {}).get("Front30_obs", {})
    op_pts = g2.get("operating_points", {})

    def _f(d: Mapping[str, Any], *keys: str, default: float = float("nan")) -> float:
        cur: Any = d
        for k in keys:
            if not isinstance(cur, Mapping) or k not in cur:
                return default
            cur = cur[k]
        try:
            return float(cur)
        except Exception:
            return default

    full_ba4 = _f(full_g6, "ba4_pct")
    if math.isnan(full_ba4):
        full_ba4 = _f(g1, "ba4_pct")
    full_nll = _f(full_g6, "nll")
    if math.isnan(full_nll):
        full_nll = _f(g1, "nll_temp_scaled")
    full_t1 = _f(full_g6, "tau_at_1pct_fpr_pct")
    if math.isnan(full_t1):
        full_t1 = _f(op_pts, "0.01", "tpr_pct")
    full_t01 = _f(full_g6, "tau_at_0p1pct_fpr_pct")
    if math.isnan(full_t01):
        full_t01 = _f(op_pts, "0.001", "tpr_pct")
    full_ch = _f(full_g6, "Tau_vs_W184_Charm_AUROC")
    if math.isnan(full_ch):
        full_ch = _f(g4, "Tau_vs_W184_Charm_AUROC", "auroc")

    n_in = int(pv_9.get("n_pulls_in_band", 0))
    n_ev = int(pv_9.get("n_pulls_evaluated", 0))

    headline: dict[str, Any] = {
        "Full_Target_BA4_pct": full_ba4,
        "Full_Target_NLL": full_nll,
        "Full_Target_Tau_at_1pct_FPR_pct": full_t1,
        "Full_Target_Tau_at_0p1pct_FPR_pct": full_t01,
        "Full_Target_Tau_vs_W184_Charm_AUROC": full_ch,
        "Front30_obs_BA4_pct": _f(f30_g6, "ba4_pct"),
        "Front30_obs_NLL": _f(f30_g6, "nll"),
        "Front30_obs_Tau_at_1pct_FPR_pct": _f(f30_g6, "tau_at_1pct_fpr_pct"),
        "Front30_obs_Tau_at_0p1pct_FPR_pct": _f(f30_g6, "tau_at_0p1pct_fpr_pct"),
        "Front30_obs_Tau_vs_W184_Charm_AUROC": _f(f30_g6, "Tau_vs_W184_Charm_AUROC"),
        "Front30_obs_Charm_Head_AUROC": _f(f30_g6, "Charm_Head_AUROC"),
        "ScintOnly_obs_BA4_pct": _f(sc_g6, "ba4_pct"),
        "ScintOnly_obs_Tau_at_1pct_FPR_pct": _f(sc_g6, "tau_at_1pct_fpr_pct"),
        "Front30_obs_PV_XY_median_mm": _f(pv_f30, "median_d_xy_mm"),
        "Front30_obs_PV_abs_dZ_median_mm": _f(pv_f30, "median_abs_dz_mm"),
        "pv_pulls_in_band": f"{n_in}/{n_ev}",
        "pv_pulls_passed_9_of_9": bool(pv_9.get("passed_9_of_9", False)),
        "z0_sys_4regime_plus_cr": _f(g7, "z0_sys_4regime_plus_cr"),
    }

    # Optional Head-A (`s_tau`) reference TPR at locked Dev-Screen 1% FPR
    if screen_preds is not None and screen_meta is not None and val_preds is not None and val_meta is not None:
        s_sc_a = np.asarray(screen_preds["s_tau"], dtype=np.float64)
        s_va_a = np.asarray(val_preds["s_tau"], dtype=np.float64)
        y_sc = np.asarray(screen_meta["label_4"], dtype=np.int64)
        y_va = np.asarray(val_meta["label_4"], dtype=np.int64)
        w_sc = np.asarray(screen_meta["ht_weight"], dtype=np.float64)
        w_va = np.asarray(val_meta["ht_weight"], dtype=np.float64)
        f30_sc = np.asarray(screen_meta["has_front30_obs"], dtype=np.bool_)
        f30_va = np.asarray(val_meta["has_front30_obs"], dtype=np.bool_)

        thr_full = weighted_upper_tail_threshold(s_sc_a[y_sc != 2], 0.01, weights_bg=w_sc[y_sc != 2])
        m_tau = y_va == 2
        headline["HeadA_Full_Tau_at_1pct_FPR_pct"] = float(
            100.0 * np.sum(w_va[m_tau] * (s_va_a[m_tau] > thr_full)) / max(float(np.sum(w_va[m_tau])), 1e-12)
        )
        m_sc_f30_bg = f30_sc & (y_sc != 2)
        m_va_f30_tau = f30_va & (y_va == 2)
        if np.any(m_sc_f30_bg) and np.any(m_va_f30_tau):
            thr_f30 = weighted_upper_tail_threshold(s_sc_a[m_sc_f30_bg], 0.01, weights_bg=None)
            headline["HeadA_F30_Tau_at_1pct_FPR_pct"] = float(100.0 * np.mean(s_va_a[m_va_f30_tau] > thr_f30))
    return headline


def compare_phase2_models_paired(
    *,
    preds_a_screen: Mapping[str, np.ndarray],
    preds_a_val: Mapping[str, np.ndarray],
    preds_b_screen: Mapping[str, np.ndarray],
    preds_b_val: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_meta: Mapping[str, Any],
    n_boot: int = 2000,
    seed: int = 2026333,
) -> dict[str, Any]:
    """Exact paired McNemar (`s_np`), paired DeLong (`Global` & `Front30_obs`), and chunk-bootstrap."""
    full_cmp = compare_models_paired(
        probs4_screen_a=preds_a_screen["probs4"],
        probs4_val_a=preds_a_val["probs4"],
        probs4_screen_b=preds_b_screen["probs4"],
        probs4_val_b=preds_b_val["probs4"],
        labels_screen=screen_meta["label_4"],
        labels_val=val_meta["label_4"],
        has_charm_val=val_meta["charm_flag"],
        is_w184_val=val_meta["is_w184"],
        weights_screen=screen_meta["ht_weight"],
        weights_val=val_meta["ht_weight"],
        chunk_ids_val=val_meta["chunk_id"],
        n_boot=n_boot,
        seed=seed,
    )

    y_sc = np.asarray(screen_meta["label_4"], dtype=np.int64)
    y_va = np.asarray(val_meta["label_4"], dtype=np.int64)
    w_sc = np.asarray(screen_meta["ht_weight"], dtype=np.float64)
    f30_sc = np.asarray(screen_meta["has_front30_obs"], dtype=np.bool_)
    f30_va = np.asarray(val_meta["has_front30_obs"], dtype=np.bool_)
    sc_sc = np.asarray(screen_meta["regime_obs_id"], dtype=np.int64) == 2
    sc_va = np.asarray(val_meta["regime_obs_id"], dtype=np.int64) == 2
    ch_va = np.asarray(val_meta["charm_flag"], dtype=np.bool_)
    w184_va = np.asarray(val_meta["is_w184"], dtype=np.bool_)

    sa_sc = np.asarray(preds_a_screen.get("s_np", preds_a_screen["s_tau"]), dtype=np.float64)
    sa_va = np.asarray(preds_a_val.get("s_np", preds_a_val["s_tau"]), dtype=np.float64)
    sb_sc = np.asarray(preds_b_screen.get("s_np", preds_b_screen["s_tau"]), dtype=np.float64)
    sb_va = np.asarray(preds_b_val.get("s_np", preds_b_val["s_tau"]), dtype=np.float64)

    def _stratum_paired(m_sc: np.ndarray, m_va: np.ndarray, use_ht: bool) -> dict[str, Any]:
        bg_sc = m_sc & (y_sc != 2)
        tau_va = m_va & (y_va == 2)
        w_bg = w_sc[bg_sc] if use_ht else None
        res_mcn: dict[str, Any] = {}
        if np.any(bg_sc) and np.any(tau_va):
            for fpr in (0.01, 0.001):
                ta = weighted_upper_tail_threshold(sa_sc[bg_sc], fpr, weights_bg=w_bg)
                tb = weighted_upper_tail_threshold(sb_sc[bg_sc], fpr, weights_bg=w_bg)
                mc = paired_mcnemar_exact(sa_va[tau_va] > ta, sb_va[tau_va] > tb)
                mc["tpr_a_pct"] = 100.0 * float(mc["rate_a"])
                mc["tpr_b_pct"] = 100.0 * float(mc["rate_b"])
                mc["delta_tpr_pp"] = 100.0 * float(mc["delta_b_minus_a"])
                res_mcn[f"fpr_{fpr:g}"] = mc

        out_s: dict[str, Any] = {"paired_mcnemar_s_np": res_mcn}
        c_neg = m_va & (y_va != 2) & ch_va & w184_va
        if np.any(tau_va) and np.any(c_neg):
            sel = tau_va | c_neg
            out_s["paired_delong_tau_vs_w184_charm"] = paired_delong_test(
                sa_va[sel], sb_va[sel], (y_va[sel] == 2).astype(np.int64)
            )
        return out_s

    return {
        "full_target_paired": {
            **full_cmp,
            **_stratum_paired(np.ones_like(f30_sc), np.ones_like(f30_va), use_ht=True),
        },
        "front30_obs_paired": _stratum_paired(f30_sc, f30_va, use_ht=False),
        "scintonly_obs_paired": _stratum_paired(sc_sc, sc_va, use_ht=True),
    }


def evaluate_phase2_go_kill_gates(
    rungs_mean: Mapping[str, Mapping[str, float]],
    *,
    e1_e_baseline: Mapping[str, float] | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate all 6 formal Phase 2 Go/Kill gates from Section 3.1 of the Blueprint."""
    e1 = e1_e_baseline or {
        "Full_Target_BA4_pct": 53.52,
        "Full_Target_Tau_at_1pct_FPR_pct": 4.26,
        "Front30_obs_Tau_at_1pct_FPR_pct": 4.07,
        "Front30_obs_Tau_vs_W184_Charm_AUROC": 0.6966,
    }
    verdicts: dict[str, dict[str, Any]] = {}
    ec1 = rungs_mean.get("EC-1", {})
    ec2 = rungs_mean.get("EC-2", {})

    if ec1:
        d_full = float(ec1.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - e1["Full_Target_Tau_at_1pct_FPR_pct"])
        d_f30 = float(ec1.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0) - e1["Front30_obs_Tau_at_1pct_FPR_pct"])
        go = (d_full >= 0.5) and (d_f30 >= 2.5)
        verdicts["EC-1"] = {
            "verdict": "PASS_ANCHOR" if go else "AUDIT_FUSION_NEEDED",
            "delta_full_tau1_vs_e1e_pp": d_full,
            "delta_f30_tau1_vs_e1e_pp": d_f30,
        }

    if ec2 and ec1:
        d_ch = float(ec2.get("Front30_obs_Tau_vs_W184_Charm_AUROC", 0.0) - ec1.get("Front30_obs_Tau_vs_W184_Charm_AUROC", 0.0))
        d_full = float(ec2.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - ec1.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        pv_xy = float(ec2.get("Front30_obs_PV_XY_median_mm", 9.9))
        pulls_ok = bool(ec2.get("pv_pulls_passed_9_of_9", False))
        go = (d_ch >= 0.025) or ((d_full >= -0.5) and (pv_xy <= 0.35) and pulls_ok)
        verdicts["EC-2"] = {
            "verdict": "KEEP_SPCONVLCA" if go else "BACKUP_OR_GRAFT_F30",
            "delta_f30_charm_vs_ec1": d_ch,
            "delta_full_tau1_vs_ec1_pp": d_full,
            "front30_pv_xy_mm": pv_xy,
            "pv_pulls_passed_9_of_9": pulls_ok,
        }

    if "EC-3" in rungs_mean and ec1:
        ec3 = rungs_mean["EC-3"]
        ref_f30 = max(float(ec1.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0)), float(ec2.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0)))
        ref_full = max(float(ec1.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0)), float(ec2.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0)))
        d_f30 = float(ec3.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0) - ref_f30)
        d_full = float(ec3.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - ref_full)
        go = (d_f30 >= 1.5) or (d_full >= 1.0)
        verdicts["EC-3"] = {
            "verdict": "KEEP_CONDENSE_HGP" if go else "KILL_PF_DECONVOLUTION",
            "delta_f30_tau1_vs_best12_pp": d_f30,
            "delta_full_tau1_vs_best12_pp": d_full,
        }

    if "EC-4" in rungs_mean and ec1:
        ec4 = rungs_mean["EC-4"]
        d_full = float(ec4.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - ec1.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        ess = float(ec4.get("median_iwae_ess", float("nan")))
        go = (d_full >= 1.0) and (not math.isnan(ess)) and (ess >= 6.0)
        verdicts["EC-4"] = {
            "verdict": "KEEP_HYPOTHESIS_SBI" if go else "KILL_LATENT_MARGINALIZATION",
            "delta_full_tau1_vs_ec1_pp": d_full,
            "median_iwae_ess": ess,
        }

    if "EC-5" in rungs_mean and ec1:
        ec5 = rungs_mean["EC-5"]
        d_sc = float(ec5.get("ScintOnly_obs_Tau_at_1pct_FPR_pct", 0.0) - ec1.get("ScintOnly_obs_Tau_at_1pct_FPR_pct", 0.0))
        d_01 = float(ec5.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0) - ec1.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0))
        z_rel = float(ec5.get("z0_sys_4regime_plus_cr", 0.0)) / max(float(ec1.get("z0_sys_4regime_plus_cr", 1.0)), 1e-6) - 1.0
        go = (d_sc >= 1.0) or (d_01 >= 0.8) or (z_rel >= 0.10)
        verdicts["EC-5"] = {
            "verdict": "KEEP_DIRECT_NP_NSBI" if go else "SALVAGE_SALLY_CARL_ONLY",
            "delta_scintonly_tau1_vs_ec1_pp": d_sc,
            "delta_full_tau0p1_vs_ec1_pp": d_01,
            "rel_z0_sys_gain_vs_ec1": z_rel,
        }

    if "EC-6" in rungs_mean and ec1:
        ec6 = rungs_mean["EC-6"]
        d_f30 = float(ec6.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0) - ec1.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0))
        d_full = float(ec6.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - ec1.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        go = (d_f30 >= 2.0) and (d_full >= 0.8)
        verdicts["EC-6"] = {
            "verdict": "KEEP_REGIME_MOE" if go else ("SALVAGE_HEAD_B_NSBI" if d_f30 < 1.5 else "BORDERLINE_REVIEW"),
            "delta_f30_tau1_vs_ec1_pp": d_f30,
            "delta_full_tau1_vs_ec1_pp": d_full,
        }

    return verdicts


__all__ = [
    "PHASE1_E1_CKPT_TEMPLATE",
    "PHASE2_CKPT_DIR",
    "PHASE2_F30_TAIL_DIM",
    "PHASE2_FIGURES_DIR",
    "PHASE2_LCAG_STATS_DIM",
    "PHASE2_NON_F30_TAIL_DIM",
    "PHASE2_RESULTS_ROOT",
    "PHASE2_ROUTE_DIM",
    "PHASE2_RUNS_DIR",
    "PHASE2_SCHEMES",
    "PHASE2_SCORECARD_JSON",
    "PHASE2_Z_DIM",
    "Phase2CSRLoader",
    "Phase2ModelInterface",
    "Phase2TrainConfig",
    "PreLNResGate1D",
    "PreLNResGate2D",
    "QKNormMultiheadAttention",
    "STANDARD_HEAD_SUBSTRINGS",
    "SparseSafeEmpiricalBayesPVPullCalibrator",
    "StratumRoutedNPHead",
    "attach_nsbi_pred_obs",
    "build_stratum_tail_features_np",
    "compare_phase2_models_paired",
    "compute_focal_menon_lcag_loss",
    "evaluate_phase2_go_kill_gates",
    "evaluate_phase2_scorecard",
    "extract_lcag_genealogy_stats",
    "extract_phase2_headline",
    "extract_phase2_meta",
    "fit_stratum_routed_head_b_on_train",
    "infer_phase2_model",
    "load_frozen_ec1_embeddings",
    "load_phase2_shard_context",
    "load_pretrained_e1_cal_encoder",
    "resolve_e1_ckpt_path",
    "save_frozen_ec1_embeddings",
    "train_phase2_scheme",
]
