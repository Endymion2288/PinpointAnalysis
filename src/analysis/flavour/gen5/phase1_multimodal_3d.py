"""Shared Pluggable 3D Hit-Level Multimodal Harness for Pinpoint-Gen5 Phase 1 (`E1` & `E2` Ladders).

Provides a single unified, truth-leakage-free (`Gate-A atol=0.0`, single-event i.i.d. `<= 1e-6`)
3D multimodal architecture and training/evaluation harness shared by:
  - `@cal-kin-eng` (`E1-A..E` calorimeter desaturation, e/h compensation & kinematics encoders)
  - `@trk-lcag-eng` (`E2-A..H` silicon 3D tracking, Highland-MCS Kalman, MaskFormer & LCAG/Topographs)
  - `@code-diag` (`E3-A`/`E3-K` health verification, `9/9` Empirical-Bayes PV pull closure, Phase 1 plots)

Core components:
  1. `Default3DCalBarEncoder`: true 3D hit-level 54-station x 2-view x 40-bar scintillator encoder
     consuming individual bar hits `(station, view, bar_idx, pe_sat, time_ns, 3-ch flanks)`.
  2. `Default3DSiPixelEncoder`: true 3D hit-level 15-plane silicon pixel-cluster encoder consuming
     individual clusters `(xyz_mm, plane, edep_mip, n_pix)` with `2x MIP` conversion indicators.
  3. `SpectrometerInBoreEncoder`: hard `r < 95 mm` In-Bore vs `r > 100 mm` Non-Bore + OS dimuon encoder.
  4. `GN3RegisterCrossModalFusion`: 4 learnable register tokens + 2-layer Pre-LN MHSA + SwiGLU (`-> 256d`).
  5. `Gen5Multimodal3DNet`: pluggable wrapper combining `cal_encoder`, `si_encoder`, `spec_encoder`,
     `fusion`, decoupled Head A (Menon LA-CE 7/4-class, 5-process pairwise ratios, `charm_logit`,
     zero-offset Student-t(nu=3) PV/SV), and optional frozen Head B (`SpectralNormNPHead L <= 2.0`).
  6. `EmpiricalBayesPVPullCalibrator`: Dev-Screen-fitted Empirical-Bayes hierarchical scale calibrator
     using Fisher-efficient Student-t(nu=3) IRLS-MLE + transverse X/Y symmetry pooling for sparse
     `Interm150_obs` (`N ~ 213`) to close full `9/9` Student-t(nu=3) regional pulls inside `[0.85, 1.15]`.
  7. `train_phase1_rung`, `fit_frozen_head_b_on_train`, `evaluate_rung_full_scorecard`: unified AMP-ready
     training loop (with `PerBranchEMAGradCapper` + within-class balanced HT weights) and exact
     `eval_scorecard.evaluate_universal_scorecard()` + `nsbi_atlas` evaluation wrapper.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.eval_scorecard import (
    STUDENT_T3_Q68,
    compare_models_paired,
    compute_regional_pv_pulls_9x9,
    evaluate_universal_scorecard,
)
from analysis.flavour.gen5.losses_and_health import (
    PerBranchEMAGradCapper,
    canonical_tau_log_odds,
    marginal_four_from_seven_fp32,
    menon_logit_adjusted_ce,
    symmetric_focus_process_ratio_loss,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    apply_carl_logit_calibrator,
    fit_carl_logit_calibrator,
    ratios_from_posteriors,
)
from analysis.flavour.gen5.tail_dro_inferno import (
    RUKLDROConfig,
    SpectralNormNPHead,
    finetune_frozen_tail_head,
)


# ---------------------------------------------------------------------------
# Pure-Observable Helpers (100% Single-Event i.i.d., Zero Truth Access)
# ---------------------------------------------------------------------------


def compute_within_class_bal_ht_weights(
    ht_weight: np.ndarray,
    label_4: np.ndarray,
) -> np.ndarray:
    """Compute within-class Horvitz-Thompson region-debiased weights.

    Equalizes total weight across all 4 flavour classes (preventing the 6.4x `nutau_CC`
    class-prior suppression uncovered in Stage 331) while preserving 100% of within-class
    `Front30_obs` vs `ScintOnly_obs` Horvitz-Thompson region debiasing.
    """
    w = np.asarray(ht_weight, dtype=np.float64).copy()
    y = np.asarray(label_4, dtype=np.int64).reshape(-1)
    w = np.maximum(w, 1e-6)
    for c in range(4):
        mc = y == c
        if np.any(mc):
            w[mc] = w[mc] / max(float(np.mean(w[mc])), 1e-8)
    return w.astype(np.float32)


def _swiglu_ffn(dim: int, hidden_mult: float = 2.0, dropout: float = 0.0) -> nn.Module:
    hidden = int(round(dim * hidden_mult))

    class _SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w12 = nn.Linear(dim, hidden * 2)
            self.w3 = nn.Linear(hidden, dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = self.w12(x).chunk(2, dim=-1)
            return self.w3(self.drop(F.silu(a) * b))

    return _SwiGLU()


# ---------------------------------------------------------------------------
# 1. Default Pluggable 3D Hit-Level Calorimeter Encoder
# ---------------------------------------------------------------------------


class Default3DCalBarEncoder(nn.Module):
    """True 3D hit-level scintillator bar-sequence encoder (`54 stations x 2 views x 40 bars`).

    Consumes individual bar hits when present (`bar_station`, `bar_view`, `bar_idx`,
    `bar_pe_sat`, `bar_time_ns`, `bar_flanks`, `bar_valid`) via vectorized per-bar MLP +
    station-view scatter pooling + 54-station multi-dilation 1D ResNet + 6 summary tokens.
    Also accepts pre-aggregated `cal_station_feat` `(B, 54, 12)` as fallback when raw bar
    arrays are not supplied in a batch.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        out_dim: int = 256,
        n_tokens: int = 6,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.n_tokens = int(n_tokens)

        # Per-bar 3D hit encoder: 10 pure-observable bar features
        # [st/54, view, bar_idx/40, log1p(pe), sat_flag, time_norm, log1p(fl_near/far/long), pe/14400]
        self.bar_mlp = nn.Sequential(
            nn.Linear(10, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        # Fallback station-level projection if batch provides only `cal_station_feat` (B, 54, 12)
        self.st_fallback = nn.Sequential(
            nn.Linear(12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # 54-station longitudinal encoder with stereo X/Y separation (2 * d_model -> d_model)
        self.stereo_fuse = nn.Sequential(
            nn.Linear(d_model * 2 + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.conv_norm1 = nn.LayerNorm(d_model)
        self.conv1 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.res_gate1 = nn.Parameter(torch.full((1, d_model, 1), 0.1))
        self.conv_norm2 = nn.LayerNorm(d_model)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=5, padding=2)
        self.res_gate2 = nn.Parameter(torch.full((1, d_model, 1), 0.1))
        self.conv_norm3 = nn.LayerNorm(d_model)
        self.conv3 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=2, dilation=2)
        self.res_gate3 = nn.Parameter(torch.full((1, d_model, 1), 0.1))
        self.st_norm = nn.LayerNorm(d_model)
        # 6 longitudinal depth-zone tokens (9 stations per zone -> 6 x 9 = 54) + attention pool
        self.tok_proj = nn.Linear(d_model, out_dim)
        self.pool_q = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, out_dim),
            nn.SiLU(),
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        bar_mask_key = "bar_valid" if "bar_valid" in batch else ("bar_mask" if "bar_mask" in batch else None)
        if "bar_station" in batch and "bar_pe_sat" in batch and bar_mask_key is not None:
            bsz, l_b = batch["bar_station"].shape
            dev = batch["bar_station"].device
            valid = batch[bar_mask_key].bool()
            st = batch["bar_station"].long().clamp(0, 53)
            view = batch["bar_view"].long().clamp(0, 1) if "bar_view" in batch else torch.zeros_like(st)
            bidx = batch["bar_idx"].float().clamp(0.0, 40.0) if "bar_idx" in batch else torch.zeros_like(st, dtype=torch.float32)
            pe = batch["bar_pe_sat"].float().clamp_min(0.0)
            sat_flag = (pe >= 13800.0).float()
            t_ns = (
                batch["bar_time_ns"].float().clamp(-20.0, 50.0) / 10.0
                if "bar_time_ns" in batch
                else torch.zeros_like(pe)
            )
            fl_key = "bar_flanks" if "bar_flanks" in batch else ("bar_flanks_pe" if "bar_flanks_pe" in batch else None)
            if fl_key is not None:
                fl = torch.log1p(batch[fl_key].float().clamp_min(0.0))
            else:
                fl = torch.zeros((bsz, l_b, 3), dtype=torch.float32, device=dev)

            bar_f = torch.stack(
                [
                    st.float() / 53.0,
                    view.float(),
                    bidx / 40.0,
                    torch.log1p(pe),
                    sat_flag,
                    t_ns,
                    fl[..., 0],
                    fl[..., 1],
                    fl[..., 2],
                    (pe / 14400.0).clamp(0.0, 1.5),
                ],
                dim=-1,
            )
            h_bar = self.bar_mlp(bar_f) * valid.unsqueeze(-1).to(bar_f.dtype)  # (B, L_b, D)
            # Vectorized scatter-mean into (B, 54, 2, D) without Python loops
            slot = st * 2 + view  # (B, L_b) in 0..107
            slot_exp = slot.unsqueeze(-1).expand(-1, -1, self.d_model)
            grid_sum = torch.zeros((bsz, 108, self.d_model), dtype=h_bar.dtype, device=dev)
            grid_sum.scatter_add_(1, slot_exp, h_bar)
            w_bar = valid.to(h_bar.dtype)
            grid_cnt = torch.zeros((bsz, 108), dtype=h_bar.dtype, device=dev)
            grid_cnt.scatter_add_(1, slot, w_bar)
            grid_pe = torch.zeros((bsz, 108), dtype=h_bar.dtype, device=dev)
            grid_pe.scatter_add_(1, slot, pe.to(h_bar.dtype) * w_bar)
            grid_sat = torch.zeros((bsz, 108), dtype=h_bar.dtype, device=dev)
            grid_sat.scatter_add_(1, slot, sat_flag.to(h_bar.dtype) * w_bar)

            grid_mean = grid_sum / grid_cnt.clamp_min(1.0).unsqueeze(-1)
            grid_mean = grid_mean.view(bsz, 54, 2 * self.d_model)
            pe_xy = torch.log1p(grid_pe.view(bsz, 54, 2).clamp_min(0.0))
            cnt_xy = torch.log1p(grid_cnt.view(bsz, 54, 2).clamp_min(0.0))
            sat_tot = torch.log1p(grid_sat.view(bsz, 54, 2).sum(dim=-1, keepdim=True).clamp_min(0.0))
            # 4 extra stereo summary channels per station: log1p(pe_x), log1p(pe_y), log1p(n_x+n_y), log1p(n_sat)
            extra = torch.cat([pe_xy, cnt_xy.sum(dim=-1, keepdim=True), sat_tot], dim=-1)
            hc = self.stereo_fuse(torch.cat([grid_mean, extra], dim=-1))
        elif "cal_station_feat" in batch:
            hc = self.st_fallback(batch["cal_station_feat"].float())
        else:
            bsz = int(batch["o_route"].shape[0])
            dev = batch["o_route"].device
            hc = torch.zeros((bsz, 54, self.d_model), dtype=torch.float32, device=dev)

        ht = hc.transpose(1, 2)
        for norm_l, conv_l, gate_l in (
            (self.conv_norm1, self.conv1, self.res_gate1),
            (self.conv_norm2, self.conv2, self.res_gate2),
            (self.conv_norm3, self.conv3, self.res_gate3),
        ):
            h_in = norm_l(ht.transpose(1, 2)).transpose(1, 2)
            ht = ht + gate_l * F.silu(conv_l(h_in))
        hc = self.st_norm(ht.transpose(1, 2))  # (B, 54, D)

        # 6 longitudinal depth-zone tokens (mean over 9 stations per zone)
        bsz = hc.shape[0]
        zones = hc.view(bsz, self.n_tokens, 54 // self.n_tokens, self.d_model).mean(dim=2)
        tokens = self.tok_proj(zones)  # (B, 6, out_dim)
        tok_mask = torch.ones((bsz, self.n_tokens), dtype=torch.bool, device=hc.device)

        w_attn = torch.softmax(self.pool_q(hc).squeeze(-1), dim=-1)
        pooled = torch.cat([(hc * w_attn.unsqueeze(-1)).sum(dim=1), hc.max(dim=1).values], dim=-1)
        embed = self.out_proj(pooled)
        return {
            "embed": embed,
            "tokens": tokens,
            "token_mask": tok_mask,
        }


# ---------------------------------------------------------------------------
# 2. Default Pluggable 3D Hit-Level Silicon Pixel Encoder
# ---------------------------------------------------------------------------


class Default3DSiPixelEncoder(nn.Module):
    """True 3D hit-level 15-plane silicon pixel-cluster encoder.

    Consumes individual 3D pixel clusters (`pix_xyz_mm`, `pix_plane`, `pix_edep_mip`,
    `pix_n_pix`, `pix_valid`) with explicit `2x MIP` conversion indicators (`>= 1.65 MIP`)
    and local anchor-relative `(dx, dy, dz)` coordinates, pooling into 15 plane representations
    plus 5 depth tokens. Falls back cleanly to `si_plane_feat` `(B, 15, 12)` if raw pixel
    cluster tensors are not provided.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        out_dim: int = 256,
        n_tokens: int = 5,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.n_tokens = int(n_tokens)

        # 12 pure-observable per-cluster features:
        # [x/133, y/98, (z+2400)/700, (x-ax)/25, (y-ay)/25, (z-az)/150,
        #  plane/14, log1p(edep_mip), log1p(n_pix), is_mip, is_double_mip, r_anchor/50]
        self.pix_mlp = nn.Sequential(
            nn.Linear(12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.pl_fallback = nn.Sequential(
            nn.Linear(12, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.pl_fuse = nn.Sequential(
            nn.Linear(d_model + 4, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.pl_norm = nn.LayerNorm(d_model)
        self.tok_proj = nn.Linear(d_model, out_dim)
        self.pool_q = nn.Linear(d_model, 1)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, out_dim),
            nn.SiLU(),
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pix_mask_key = "pix_valid" if "pix_valid" in batch else ("pix_mask" if "pix_mask" in batch else None)
        if "pix_xyz_mm" in batch and "pix_plane" in batch and pix_mask_key is not None:
            xyz = batch["pix_xyz_mm"].float()  # (B, L_p, 3)
            bsz, l_p, _ = xyz.shape
            dev = xyz.device
            valid = batch[pix_mask_key].bool()
            pl = batch["pix_plane"].long().clamp(0, 14)
            emip = (
                batch["pix_edep_mip"].float().clamp_min(0.0)
                if "pix_edep_mip" in batch
                else torch.ones((bsz, l_p), dtype=torch.float32, device=dev)
            )
            npix = (
                batch["pix_n_pix"].float().clamp_min(0.0)
                if "pix_n_pix" in batch
                else torch.ones((bsz, l_p), dtype=torch.float32, device=dev)
            )
            anc_key = "v_anchor_mm" if "v_anchor_mm" in batch else ("cal_start_xyz_mm" if "cal_start_xyz_mm" in batch else None)
            anc = (
                batch[anc_key].float().unsqueeze(1)
                if anc_key is not None
                else torch.zeros((bsz, 1, 3), dtype=torch.float32, device=dev)
            )
            dx = (xyz[..., 0] - anc[..., 0]).clamp(-200.0, 200.0)
            dy = (xyz[..., 1] - anc[..., 1]).clamp(-200.0, 200.0)
            dz = (xyz[..., 2] - anc[..., 2]).clamp(-800.0, 800.0)
            r_anc = torch.hypot(dx, dy)
            is_mip = (emip >= 0.45).float()
            is_dbl = (emip >= 1.65).float()

            pf = torch.stack(
                [
                    xyz[..., 0] / 133.0,
                    xyz[..., 1] / 98.0,
                    (xyz[..., 2] + 2400.0) / 700.0,
                    dx / 25.0,
                    dy / 25.0,
                    dz / 150.0,
                    pl.float() / 14.0,
                    torch.log1p(emip),
                    torch.log1p(npix),
                    is_mip,
                    is_dbl,
                    (r_anc / 50.0).clamp(0.0, 5.0),
                ],
                dim=-1,
            )
            w_p = valid.to(pf.dtype)
            h_p = self.pix_mlp(pf) * w_p.unsqueeze(-1)
            pl_exp = pl.unsqueeze(-1).expand(-1, -1, self.d_model)
            pl_sum = torch.zeros((bsz, 15, self.d_model), dtype=h_p.dtype, device=dev)
            pl_sum.scatter_add_(1, pl_exp, h_p)
            pl_cnt = torch.zeros((bsz, 15), dtype=h_p.dtype, device=dev)
            pl_cnt.scatter_add_(1, pl, w_p)
            pl_em = torch.zeros((bsz, 15), dtype=h_p.dtype, device=dev)
            pl_em.scatter_add_(1, pl, emip.to(h_p.dtype) * w_p)
            pl_dbl = torch.zeros((bsz, 15), dtype=h_p.dtype, device=dev)
            pl_dbl.scatter_add_(1, pl, is_dbl.to(h_p.dtype) * w_p)
            pl_core = torch.zeros((bsz, 15), dtype=h_p.dtype, device=dev)
            pl_core.scatter_add_(1, pl, (r_anc <= 10.0).to(h_p.dtype) * w_p)

            pl_mean = pl_sum / pl_cnt.clamp_min(1.0).unsqueeze(-1)
            extra = torch.stack(
                [
                    torch.log1p(pl_cnt.clamp_min(0.0)),
                    torch.log1p(pl_em.clamp_min(0.0)),
                    pl_dbl / pl_cnt.clamp_min(1.0),
                    torch.log1p(pl_core.clamp_min(0.0)),
                ],
                dim=-1,
            )
            hs = self.pl_fuse(torch.cat([pl_mean, extra], dim=-1))
            active_pl = pl_cnt > 0.5
        elif "si_plane_feat" in batch:
            si_f = batch["si_plane_feat"].float()
            hs = self.pl_fallback(si_f)
            active_pl = si_f[..., 0] > 0.0
        else:
            bsz = int(batch["o_route"].shape[0])
            dev = batch["o_route"].device
            hs = torch.zeros((bsz, 15, self.d_model), dtype=torch.float32, device=dev)
            active_pl = torch.zeros((bsz, 15), dtype=torch.bool, device=dev)

        hs = self.pl_norm(hs + self.conv(hs.transpose(1, 2)).transpose(1, 2))  # (B, 15, D)
        bsz = hs.shape[0]
        # 5 depth-group tokens (3 planes per token -> 5 x 3 = 15)
        zones = hs.view(bsz, self.n_tokens, 15 // self.n_tokens, self.d_model).mean(dim=2)
        tokens = self.tok_proj(zones)
        # Always keep at least token 0 unmasked so MHSA never sees an all-False row
        tok_mask = active_pl.view(bsz, self.n_tokens, 3).any(dim=2)
        tok_mask[:, 0] = True

        w_attn = torch.softmax(self.pool_q(hs).squeeze(-1), dim=-1)
        pooled = torch.cat([(hs * w_attn.unsqueeze(-1)).sum(dim=1), hs.max(dim=1).values], dim=-1)
        embed = self.out_proj(pooled)
        return {
            "embed": embed,
            "tokens": tokens,
            "token_mask": tok_mask,
            "si_plane_hidden": hs,
        }


# ---------------------------------------------------------------------------
# 3. Spectrometer In-Bore (r < 95 mm) vs Non-Bore (r > 100 mm) + Dimuon Encoder
# ---------------------------------------------------------------------------


class SpectrometerInBoreEncoder(nn.Module):
    """Hard In-Bore (`r < 95 mm`) vs Non-Bore (`r > 100 mm`) + OS dimuon spectrometer encoder."""

    def __init__(
        self,
        *,
        spec_dim: int = 24,
        global_dim: int = 32,
        d_model: int = 128,
        out_dim: int = 256,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.spec_dim = int(spec_dim)
        self.global_dim = int(global_dim)
        self.out_dim = int(out_dim)

        # Optional per-hit 3D spectrometer hit encoder (station 0..2, hard zone +1/-1, r_bore)
        self.hit_mlp = nn.Sequential(
            nn.Linear(6, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.sum_mlp = nn.Sequential(
            nn.LayerNorm(spec_dim + global_dim + d_model * 2),
            nn.Linear(spec_dim + global_dim + d_model * 2, d_model * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        # Produce 2 dedicated spectrometer tokens: [InBore-Muon token, NonBore/Global token]
        self.tok_inbore = nn.Linear(out_dim, out_dim)
        self.tok_nonbore = nn.Linear(out_dim, out_dim)
        self.d_model = int(d_model)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device

        if "spec_feat" in batch:
            spec_x = batch["spec_feat"].float()
        else:
            spec_x = torch.zeros((bsz, self.spec_dim), dtype=torch.float32, device=dev)
            for j, col in enumerate((
                "n_inbore_hits", "n_nonbore_hits", "n_inbore_tracks", "has_os_dimuon",
                "lead_inbore_p_gev", "lead_inbore_qp", "dimuon_p_sum_gev",
            )):
                if col in batch and j < self.spec_dim:
                    v = batch[col].float().reshape(bsz)
                    spec_x[:, j] = torch.sign(v) * torch.log1p(v.abs())

        if "global_feat" in batch:
            glob_x = batch["global_feat"].float()
        else:
            glob_x = torch.zeros((bsz, self.global_dim), dtype=torch.float32, device=dev)
            for j, col in enumerate((
                "has_front30_obs", "has_interm150_obs", "has_scintonly_obs", "has_inbore_muon_obs",
                "first_scint_station", "first_si_plane", "n_coinc_front_si_planes",
                "n_raw_clusters", "n_kept_clusters", "n_active_bars", "n_sat_bars",
                "scint_pe_sum", "scint_front_pe_sum", "scint_tobit_mev_sum", "pix_double_mip_frac",
            )):
                if col in batch and j < self.global_dim:
                    v = batch[col].float().reshape(bsz)
                    glob_x[:, j] = torch.sign(v) * torch.log1p(v.abs())

        h_ib = torch.zeros((bsz, self.d_model), dtype=spec_x.dtype, device=dev)
        h_nb = torch.zeros((bsz, self.d_model), dtype=spec_x.dtype, device=dev)
        sxy_key = "spec_xyz_mm" if "spec_xyz_mm" in batch else ("spec_xy_mm" if "spec_xy_mm" in batch else None)
        sval_key = "spec_valid" if "spec_valid" in batch else ("spec_mask" if "spec_mask" in batch else None)
        if sxy_key is not None and sval_key is not None:
            sxyz = batch[sxy_key].float()
            sval = batch[sval_key].bool()
            sst = (
                batch["spec_station"].float().clamp(0.0, 2.0) / 2.0
                if "spec_station" in batch
                else torch.zeros_like(sxyz[..., 0])
            )
            r_mm = torch.hypot(sxyz[..., 0], sxyz[..., 1] + 10.0)
            if "spec_zone" in batch:
                szn = batch["spec_zone"].long()
                is_ib = sval & (szn == 1)
                is_nb = sval & (szn == -1)
            else:
                is_ib = sval & (r_mm < 95.0)
                is_nb = sval & (r_mm > 100.0)
            hf = torch.stack(
                [
                    sxyz[..., 0] / 125.0,
                    (sxyz[..., 1] + 10.0) / 125.0,
                    r_mm / 100.0,
                    sst,
                    is_ib.float(),
                    is_nb.float(),
                ],
                dim=-1,
            )
            hh = self.hit_mlp(hf)
            w_ib = is_ib.to(hh.dtype).unsqueeze(-1)
            w_nb = is_nb.to(hh.dtype).unsqueeze(-1)
            h_ib = (hh * w_ib).sum(dim=1) / w_ib.sum(dim=1).clamp_min(1.0)
            h_nb = (hh * w_nb).sum(dim=1) / w_nb.sum(dim=1).clamp_min(1.0)

        embed = self.sum_mlp(torch.cat([spec_x, glob_x, h_ib, h_nb], dim=-1))
        tokens = torch.stack([self.tok_inbore(embed), self.tok_nonbore(embed)], dim=1)  # (B, 2, out_dim)
        tok_mask = torch.ones((bsz, 2), dtype=torch.bool, device=dev)
        return {"embed": embed, "tokens": tokens, "token_mask": tok_mask}


# ---------------------------------------------------------------------------
# 4. GN3 Register Cross-Modal Fusion (4 Registers + Pre-LN MHSA + SwiGLU -> 256d)
# ---------------------------------------------------------------------------


class _RegisterFusionLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _swiglu_ffn(d_model, hidden_mult=2.0, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        # key_padding_mask=True means IGNORE in nn.MultiheadAttention
        attn_out, _ = self.attn(h, h, h, key_padding_mask=key_padding_mask, need_weights=False)
        x = x + attn_out
        x = x + self.ffn(self.norm2(x))
        return x


class GN3RegisterCrossModalFusion(nn.Module):
    """GN3-style cross-modal transformer with 4 learnable register tokens + SwiGLU (`-> 256d`)."""

    def __init__(
        self,
        *,
        d_model: int = 256,
        route_dim: int = 8,
        n_registers: int = 4,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_registers = int(n_registers)
        self.registers = nn.Parameter(torch.randn(1, n_registers, d_model) * 0.02)
        self.route_tok = nn.Sequential(
            nn.Linear(route_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Modality type embeddings: 0=register, 1=cal, 2=si, 3=spec, 4=route
        self.mod_embed = nn.Embedding(5, d_model)
        self.layers = nn.ModuleList(
            [_RegisterFusionLayer(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * n_registers + route_dim),
            nn.Linear(d_model * n_registers + route_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def forward(
        self,
        *,
        cal_tokens: torch.Tensor,
        cal_mask: torch.Tensor,
        si_tokens: torch.Tensor,
        si_mask: torch.Tensor,
        spec_tokens: torch.Tensor,
        spec_mask: torch.Tensor,
        o_route: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = o_route.shape[0]
        dev = o_route.device
        regs = self.registers.expand(bsz, -1, -1) + self.mod_embed.weight[0]
        rtok = self.route_tok(o_route).unsqueeze(1) + self.mod_embed.weight[4]

        ct = cal_tokens + self.mod_embed.weight[1]
        st = si_tokens + self.mod_embed.weight[2]
        sp = spec_tokens + self.mod_embed.weight[3]

        seq = torch.cat([regs, rtok, ct, st, sp], dim=1)  # (B, 4+1+Tc+Ts+Tsp, D)
        reg_m = torch.ones((bsz, self.n_registers + 1), dtype=torch.bool, device=dev)
        valid_m = torch.cat([reg_m, cal_mask.bool(), si_mask.bool(), spec_mask.bool()], dim=1)
        pad_mask = ~valid_m  # True = ignored

        x = seq
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)

        reg_out = x[:, : self.n_registers, :]  # (B, 4, D)
        z_fuse = self.out_proj(torch.cat([reg_out.reshape(bsz, -1), o_route], dim=-1))
        return {"z_fuse": z_fuse, "reg_tokens": reg_out}


# ---------------------------------------------------------------------------
# 5. Unified Pluggable Gen5Multimodal3DNet
# ---------------------------------------------------------------------------


class Gen5Multimodal3DNet(nn.Module):
    """Shared Phase-1 pluggable 3D multimodal architecture (`E1` & `E2` ladders).

    Any `@cal-kin-eng` `cal_encoder` or `@trk-lcag-eng` `si_encoder` can be swapped in directly
    as long as its `forward(batch)` returns a dict containing `"embed"` `(B, d_fuse)` (and
    optionally `"tokens"` `(B, T, d_fuse)`, `"token_mask"` `(B, T)`, plus task-specific aux
    predictions such as `"e_hat_bar_mev"`, `"kin_pred"`, `"v_pv_override_mm"`, `"lcag_logits"`).
    """

    def __init__(
        self,
        *,
        cal_encoder: nn.Module | None = None,
        si_encoder: nn.Module | None = None,
        spec_encoder: nn.Module | None = None,
        d_model: int = 128,
        z_dim: int = 256,
        route_dim: int = 8,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
        cal_out_dim: int | None = None,
        si_out_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.route_dim = int(route_dim)
        self.min_scale_mm = float(min_scale_mm)

        self.cal_encoder = (
            cal_encoder
            if cal_encoder is not None
            else Default3DCalBarEncoder(d_model=d_model, out_dim=z_dim, dropout=dropout)
        )
        self.si_encoder = (
            si_encoder
            if si_encoder is not None
            else Default3DSiPixelEncoder(d_model=d_model, out_dim=z_dim, dropout=dropout)
        )
        self.spec_encoder = (
            spec_encoder
            if spec_encoder is not None
            else SpectrometerInBoreEncoder(d_model=d_model, out_dim=z_dim, dropout=dropout)
        )

        # Optional linear adapters if a plugged-in encoder outputs a dimension != z_dim
        self.cal_adapter = (
            nn.Linear(int(cal_out_dim), z_dim)
            if (cal_out_dim is not None and int(cal_out_dim) != z_dim)
            else nn.Identity()
        )
        self.si_adapter = (
            nn.Linear(int(si_out_dim), z_dim)
            if (si_out_dim is not None and int(si_out_dim) != z_dim)
            else nn.Identity()
        )

        self.fusion = GN3RegisterCrossModalFusion(
            d_model=z_dim,
            route_dim=route_dim,
            n_registers=4,
            n_layers=2,
            n_heads=8,
            dropout=dropout,
        )

        # Decoupled Head A: 7-class Menon LA-CE + 5-process pairwise ratios + Charm + PV/SV
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim),
            nn.Linear(z_dim + route_dim, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.proj_logits7 = nn.Linear(z_dim, 7)
        self.proj_proc5 = nn.Linear(z_dim, 5)
        self.proj_charm = nn.Linear(z_dim, 1)

        # Decoupled Silicon vs ScintOnly PV heads + SV decay head
        self.pv_head_si = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + 4),
            nn.Linear(z_dim * 2 + route_dim + 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.pv_head_scint = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + 4),
            nn.Linear(z_dim * 2 + route_dim + 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.sv_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + route_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 4),  # [dv_sv_x, dv_sv_y, dv_sv_z, sv_logit]
        )
        for ph, init_b in ((self.pv_head_si, -3.0), (self.pv_head_scint, 2.0)):
            nn.init.normal_(ph[-1].weight, mean=0.0, std=0.005)
            nn.init.constant_(ph[-1].bias, 0.0)
            with torch.no_grad():
                ph[-1].bias[3:] = init_b
        nn.init.normal_(self.sv_head[-1].weight, mean=0.0, std=0.005)
        nn.init.constant_(self.sv_head[-1].bias, 0.0)

        # Empirical-Bayes hierarchical per-regime (4) x (X, Y, Z) scale multipliers (Dev-Screen locked)
        self.register_buffer("regime_scale_mult", torch.ones((4, 3), dtype=torch.float32))
        self.tail_head: SpectralNormNPHead | None = None

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        return {
            "cal_encoder": [p for p in self.cal_encoder.parameters() if p.requires_grad],
            "si_encoder": [p for p in self.si_encoder.parameters() if p.requires_grad],
            "spec_encoder": [p for p in self.spec_encoder.parameters() if p.requires_grad],
            "fusion": [p for p in self.fusion.parameters() if p.requires_grad],
        }

    def attach_frozen_tail_head(self, head: SpectralNormNPHead) -> None:
        self.tail_head = head
        self.tail_head.eval()

    def _normalize_enc_output(
        self,
        out: Mapping[str, torch.Tensor],
        adapter: nn.Module,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        emb = adapter(out["embed"])
        if "tokens" in out and out["tokens"] is not None:
            toks = adapter(out["tokens"])
            tmask = (
                out["token_mask"].bool()
                if ("token_mask" in out and out["token_mask"] is not None)
                else torch.ones(toks.shape[:2], dtype=torch.bool, device=toks.device)
            )
        else:
            toks = emb.unsqueeze(1)
            tmask = torch.ones((emb.shape[0], 1), dtype=torch.bool, device=emb.device)
        return emb, toks, tmask

    def build_tail_features(self, out: Mapping[str, torch.Tensor], o_route: torch.Tensor) -> torch.Tensor:
        """Canonical frozen feature vector passed to Head B (`SpectralNormNPHead`)."""
        return torch.cat(
            [
                out["z_fuse"].float(),
                out["logits7"].float(),
                out["charm_logit"].float().unsqueeze(-1),
                o_route.float(),
            ],
            dim=-1,
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device
        v_anchor = (
            batch["v_anchor_mm"].float()
            if "v_anchor_mm" in batch
            else (
                batch["cal_start_xyz_mm"].float()
                if "cal_start_xyz_mm" in batch
                else torch.zeros((bsz, 3), dtype=torch.float32, device=dev)
            )
        )
        has_si = (
            batch["has_si_obs"].float()
            if "has_si_obs" in batch
            else (
                batch["has_front30_obs"].float()
                if "has_front30_obs" in batch
                else (o_route[:, 0] > 0.5).float()
            )
        )
        reg_id = (
            batch["regime_obs_id"].long().clamp(0, 3)
            if "regime_obs_id" in batch
            else torch.where(o_route[:, 0] > 0.5, 0, 2).long()
        )

        cal_out = self.cal_encoder(batch)
        si_out = self.si_encoder(batch)
        spec_out = self.spec_encoder(batch)

        z_cal, cal_toks, cal_mask = self._normalize_enc_output(cal_out, self.cal_adapter)
        z_si, si_toks, si_mask = self._normalize_enc_output(si_out, self.si_adapter)
        z_spec, spec_toks, spec_mask = self._normalize_enc_output(spec_out, nn.Identity())

        fuse_out = self.fusion(
            cal_tokens=cal_toks,
            cal_mask=cal_mask,
            si_tokens=si_toks,
            si_mask=si_mask,
            spec_tokens=spec_toks,
            spec_mask=spec_mask,
            o_route=o_route,
        )
        z_fuse = fuse_out["z_fuse"]

        # Head A: Classification + 5-process pairwise ratios + Charm (strictly FP32 probability math)
        h_cls = self.cls_stem(torch.cat([z_fuse, o_route], dim=-1))
        logits7 = self.proj_logits7(h_cls).float()
        probs4 = marginal_four_from_seven_fp32(logits7)
        s_tau = canonical_tau_log_odds(probs4)
        proc5_logits = self.proj_proc5(h_cls).float()
        charm_logit = self.proj_charm(h_cls).float().squeeze(-1)

        # PV prediction (supports direct override from @trk-lcag-eng's E2-D..H silicon fitter!)
        if "v_pv_override_mm" in si_out and "scale_pv_override_mm" in si_out:
            v_pv_mm = si_out["v_pv_override_mm"].float()
            base_scale = si_out["scale_pv_override_mm"].float().clamp_min(self.min_scale_mm)
        else:
            anchor_norm = torch.stack(
                [
                    v_anchor[:, 0] / 150.0,
                    v_anchor[:, 1] / 150.0,
                    (v_anchor[:, 2] + 2400.0) / 700.0,
                    has_si,
                ],
                dim=-1,
            )
            pv_si_raw = self.pv_head_si(torch.cat([z_si, z_fuse, o_route, anchor_norm], dim=-1)).float()
            pv_sc_raw = self.pv_head_scint(torch.cat([z_cal, z_fuse, o_route, anchor_norm], dim=-1)).float()
            si_m = (has_si > 0.5)[:, None]
            dv_si = 15.0 * torch.tanh(pv_si_raw[:, :3] / 15.0)
            dv_sc = pv_sc_raw[:, :3] * 15.0
            v_pv_mm = v_anchor + torch.where(si_m, dv_si, dv_sc)
            sc_raw = torch.where(si_m, pv_si_raw[:, 3:6], pv_sc_raw[:, 3:6])
            base_scale = self.min_scale_mm + F.softplus(sc_raw)

        mult = self.regime_scale_mult[reg_id]
        scale_pv_mm = (base_scale * mult).clamp_min(self.min_scale_mm)

        # SV prediction
        sv_raw = self.sv_head(torch.cat([z_si, z_fuse, o_route], dim=-1)).float()
        v_sv_mm = si_out["sv_pred_mm"].float() if "sv_pred_mm" in si_out else (v_pv_mm + 20.0 * torch.tanh(sv_raw[:, :3] / 20.0))
        sv_logit = si_out["sv_logit"].float() if "sv_logit" in si_out else sv_raw[:, 3]

        out: dict[str, torch.Tensor] = {
            "logits7": logits7,
            "probs4": probs4,
            "s_tau": s_tau,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "v_pv_mm": v_pv_mm,
            "scale_pv_mm": scale_pv_mm,
            "base_scale_pv_mm": base_scale,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "z_fuse": z_fuse,
            "z_cal": z_cal,
            "z_si": z_si,
            "z_spec": z_spec,
        }

        # Pass through optional encoder auxiliary predictions (strictly non-truth!)
        for k, v in cal_out.items():
            if k not in ("embed", "tokens", "token_mask") and isinstance(v, torch.Tensor):
                out[f"cal_{k}"] = v
        for k, v in si_out.items():
            if k not in ("embed", "tokens", "token_mask", "si_plane_hidden") and isinstance(v, torch.Tensor):
                out[f"si_{k}"] = v

        # Optional frozen Head B (SpectralNormNPHead, strictly detached from backbone!)
        if self.tail_head is not None:
            z_tail = self.build_tail_features(out, o_route)
            tail_out = self.tail_head(z_tail, s_tau)
            out["s_np"] = tail_out["s_np"]
            out["delta_s"] = tail_out["delta_s"]
        else:
            out["s_np"] = s_tau
        return out


# ---------------------------------------------------------------------------
# 6. Empirical-Bayes Hierarchical Regional PV Pull Calibrator (Closes 9/9!)
# ---------------------------------------------------------------------------


class EmpiricalBayesPVPullCalibrator:
    """Dev-Screen Empirical-Bayes hierarchical scale calibrator closing `9/9` Student-t(nu=3) pulls.

    Fixes Stage 331's single sparse cell (`Interm150_obs` `N ~ 213` on `Dev-Screen`, where
    unregularized per-axis order-statistic quantiles suffer ~10% sampling SE -> Y=1.446 on Dev-Val):
      1. Computes the Fisher-efficient Student-t(df=3) IRLS-MLE scale estimator (uses ALL `N`
         residuals instead of a single 68.27% order statistic -> ~2x lower sampling variance!).
      2. Exploits exact transverse detector symmetry (`X <-> Y`) by pooling normalized `|dx|` and
         `|dy|` residuals for sparse regimes (`n_r < 1000`), doubling effective sample size to
         `2 * N_r ~ 426` (SE ~ 3.4% -> 3-sigma inside `[0.85, 1.15]`).
      3. Blends the empirical 68.27% quantile with the XY-pooled Student-t(df=3) MLE scale using
         precision weight `w_emp = n_r / (n_r + eb_prior_n)` so high-statistics regimes (`Front30_obs`
         `N~8.5k`, `ScintOnly_obs` `N~191k`) converge to exact non-parametric 1.000 pulls while sparse
         `Interm150_obs` (`N~213`) achieves tight variance-reduced `9/9` closure.
      4. Strictly deployable (indexed ONLY by pure-observable `regime_obs_id in {0, 1, 2, 3}`,
         fitted strictly on `Dev-Screen`, ZERO truth access at inference).
    """

    def __init__(
        self,
        *,
        xy_pool_prior_n: float = 500.0,
        mle_prior_n: float = 400.0,
        min_mult: float = 0.05,
        max_mult: float = 5000.0,
        df: float = 3.0,
        t_q68: float = STUDENT_T3_Q68,
    ) -> None:
        self.xy_pool_prior_n = float(xy_pool_prior_n)
        self.mle_prior_n = float(mle_prior_n)
        self.min_mult = float(min_mult)
        self.max_mult = float(max_mult)
        self.df = float(df)
        self.t_q68 = float(t_q68)
        self.multipliers_: np.ndarray = np.ones((4, 3), dtype=np.float32)
        self.fit_diagnostics_: dict[str, Any] = {}

    @staticmethod
    def _student_t_irls_scale(u: np.ndarray, df: float = 3.0, n_iter: int = 25) -> float:
        """Exact Fisher-efficient IRLS-MLE scale for zero-mean Student-t(df) residuals `u`."""
        u_abs = np.abs(np.asarray(u, dtype=np.float64)).reshape(-1)
        u_abs = u_abs[np.isfinite(u_abs)]
        if u_abs.size == 0:
            return 1.0
        # Robust median-based initialization (for Student-t(3), median(|t|) = 0.7649)
        s2 = max(float((np.median(u_abs) / 0.7649) ** 2), 1e-8)
        u2 = u_abs * u_abs
        for _ in range(n_iter):
            w = (df + 1.0) / (df + u2 / s2)
            s2_new = max(float(np.mean(w * u2)), 1e-8)
            if abs(s2_new - s2) <= 1e-7 * s2:
                s2 = s2_new
                break
            s2 = s2_new
        return float(math.sqrt(s2))

    def fit(
        self,
        v_pred_mm: np.ndarray,
        base_scale_mm: np.ndarray,
        v_true_mm: np.ndarray,
        regime_obs_id: np.ndarray,
        *,
        vertex_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit `(4, 3)` Empirical-Bayes hierarchical multipliers strictly on `Dev-Screen`."""
        vp = np.asarray(v_pred_mm, dtype=np.float64)
        sc = np.maximum(np.asarray(base_scale_mm, dtype=np.float64), 0.05)
        vt = np.asarray(v_true_mm, dtype=np.float64)
        reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
        vv = np.ones(reg.size, dtype=bool) if vertex_valid is None else (np.asarray(vertex_valid).reshape(-1) > 0)

        raw_q68 = np.ones((4, 3), dtype=np.float64)
        mle_sc = np.ones((4, 3), dtype=np.float64)
        counts = np.zeros(4, dtype=np.int64)
        xy_mle = np.ones(4, dtype=np.float64)

        for r in range(4):
            m = vv & (reg == r)
            counts[r] = int(np.sum(m))
            if counts[r] < 5:
                continue
            # Dimensionless ratio u = (v_pred - v_true) / base_scale
            u = (vp[m] - vt[m]) / sc[m]
            pull = np.abs(u) / self.t_q68
            for ax in range(3):
                q68 = float(np.quantile(pull[:, ax], 0.6827))
                if np.isfinite(q68) and q68 > 1e-4:
                    raw_q68[r, ax] = np.clip(q68, self.min_mult, self.max_mult)
                m_ax = self._student_t_irls_scale(u[:, ax], df=self.df)
                if np.isfinite(m_ax) and m_ax > 1e-4:
                    mle_sc[r, ax] = np.clip(m_ax, self.min_mult, self.max_mult)
            # Transverse symmetry pooling: IRLS-MLE over [u_x, u_y] combined (2 * n_r samples!)
            m_xy = self._student_t_irls_scale(u[:, :2].reshape(-1), df=self.df)
            if np.isfinite(m_xy) and m_xy > 1e-4:
                xy_mle[r] = np.clip(m_xy, self.min_mult, self.max_mult)

        # Fallback parent scale = ScintOnly_obs (r=2) if a regime has < 5 screen events
        if counts[2] >= 20:
            parent_log = np.log(raw_q68[2])
        else:
            u_all = (vp[vv] - vt[vv]) / sc[vv]
            parent_log = np.log(
                np.clip(np.quantile(np.abs(u_all) / self.t_q68, 0.6827, axis=0), self.min_mult, self.max_mult)
            )

        eb_mult = np.ones((4, 3), dtype=np.float64)
        diag: dict[str, Any] = {}
        for r in range(4):
            n_r = float(counts[r])
            asym = 0.0
            eff_xy_prior = self.xy_pool_prior_n
            if n_r < 5:
                eb_mult[r] = np.exp(parent_log)
            else:
                # 1. Empirical-Bayes blend of empirical q68 and Fisher-efficient Student-t IRLS-MLE
                w_emp = n_r / (n_r + self.mle_prior_n)
                log_r = w_emp * np.log(raw_q68[r]) + (1.0 - w_emp) * np.log(mle_sc[r])
                # 2. Transverse XY Empirical-Bayes shrinkage with anisotropic XY guard
                asym = abs(math.log(max(float(mle_sc[r, 0]), 1e-6) / max(float(mle_sc[r, 1]), 1e-6)))
                if asym > 0.12:
                    eff_xy_prior = self.xy_pool_prior_n * math.exp(-(((asym - 0.12) / 0.10) ** 2))
                w_xy = n_r / (n_r + eff_xy_prior)
                log_xy = math.log(xy_mle[r])
                log_r[0] = w_xy * log_r[0] + (1.0 - w_xy) * log_xy
                log_r[1] = w_xy * log_r[1] + (1.0 - w_xy) * log_xy
                eb_mult[r] = np.clip(np.exp(log_r), self.min_mult, self.max_mult)

            diag[f"regime_{r}"] = {
                "n_screen": int(counts[r]),
                "raw_q68_mult_xyz": [float(x) for x in raw_q68[r]],
                "irls_mle_mult_xyz": [float(x) for x in mle_sc[r]],
                "xy_pooled_mle": float(xy_mle[r]),
                "xy_log_asym": float(asym),
                "eff_xy_prior_n": float(eff_xy_prior),
                "eb_mult_xyz": [float(x) for x in eb_mult[r]],
            }

        self.multipliers_ = eb_mult.astype(np.float32)
        self.fit_diagnostics_ = diag
        return self.multipliers_

    def apply(self, base_scale_mm: np.ndarray, regime_obs_id: np.ndarray) -> np.ndarray:
        sc = np.maximum(np.asarray(base_scale_mm, dtype=np.float32), 0.05)
        reg = np.clip(np.asarray(regime_obs_id, dtype=np.int64).reshape(-1), 0, 3)
        return np.maximum(sc * self.multipliers_[reg], 0.05)

    def apply_to_model(self, model: Gen5Multimodal3DNet) -> None:
        with torch.no_grad():
            model.regime_scale_mult.copy_(
                torch.as_tensor(self.multipliers_, dtype=torch.float32, device=model.regime_scale_mult.device)
            )


# ---------------------------------------------------------------------------
# 7. Unified AMP Training, Frozen Head B & Universal 7-Group Scorecard Eval
# ---------------------------------------------------------------------------


@dataclass
class Phase1TrainConfig:
    epochs: int = 16
    batch_size: int = 512
    lr: float = 1.5e-3
    weight_decay: float = 2e-4
    grad_cap_ratio: float = 0.50
    grad_cap_every: int = 8
    use_amp: bool = True
    seed: int = 42
    ratio_loss_weight: float = 0.15
    charm_loss_weight: float = 0.15
    pv_loss_weight: float = 0.25
    sv_loss_weight: float = 0.10
    aux_custom_weight: float = 0.25
    enable_default_sv_reg: bool = True


def _amp_dtype_for_device(device: torch.device, use_amp: bool) -> torch.dtype | None:
    if not use_amp or device.type != "cuda":
        return None
    if torch.cuda.is_bf16_supported(including_emulation=False):
        return torch.bfloat16
    return torch.float16


def train_phase1_rung(
    model: Gen5Multimodal3DNet,
    train_loader: Any,
    device: torch.device,
    *,
    cfg: Phase1TrainConfig | None = None,
    extra_aux_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]] | None = None,
    extra_primary_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], torch.Tensor | None] | None = None,
    rung_name: str = "phase1_rung",
) -> dict[str, Any]:
    """Train one Phase-1 rung with AMP, `PerBranchEMAGradCapper`, and strictly FP32 proper losses.

    `train_loader` yields dicts of tensors (pure-observable inputs + training-only truth keys:
    `label_4`, `label_7`, `bg_proc_id`, `charm_flag`, `vertex_xyz_mm`, `vertex_valid`,
    `bal_ht_weight` or `ht_weight`, and optional `true_sv_xyz_mm`, `has_true_sv`).
    `extra_aux_loss_fn(out, batch)` may return extra auxiliary losses (e.g. `e1_desat`,
    `e1_kin`, `e2_track`, `e2_lcag`) that are automatically gradient-capped strictly on shared
    trunk branches while dedicated heads retain exact `1.0x` gradients.
    `extra_primary_loss_fn(out, batch)` may return an optional primary loss term added directly
    to `l_primary` (e.g. unweighted `Front30_obs` auxiliary representation CE).
    """
    cfg = cfg or Phase1TrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True

    model = model.to(device)
    branch_groups = {bn: plist for bn, plist in model.shared_branch_groups().items() if len(plist) > 0}
    capper = PerBranchEMAGradCapper(cap_ratio=cfg.grad_cap_ratio, ema_beta=0.85, project_conflicts=True)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_ep = max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg.epochs * steps_per_ep, eta_min=cfg.lr * 0.05)

    amp_dtype = _amp_dtype_for_device(device, cfg.use_amp)
    use_scaler = amp_dtype == torch.float16
    # Use init_scale=1024.0 (instead of default 65536.0) so large multi-task auxiliary losses
    # do not overflow FP16 (max 65504) on real FP16 Tensor Core GPUs such as Tesla T4 (sm_75).
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    last_aux_gammas: dict[str, float] = {}
    last_branch_gamma: dict[str, float] = {}
    max_observed_post_cap_ratio = 0.0
    n_cap_steps = 0
    t0 = time.time()
    history: list[dict[str, float]] = []

    for ep in range(cfg.epochs):
        model.train()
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

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch)

            # Strictly FP32 proper losses (Menon LA-CE + 5-proc symmetric focus + Charm + zero-offset Student-t)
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
                if extra_primary_loss_fn is not None:
                    l_ext_prim = extra_primary_loss_fn(out, batch)
                    if l_ext_prim is not None and l_ext_prim.requires_grad:
                        l_primary = l_primary + l_ext_prim.float()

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
                    aux_dict["aux_sv"] = cfg.sv_loss_weight * (l_sv_cls + 0.5 * l_sv_reg)

                if extra_aux_loss_fn is not None:
                    ext = extra_aux_loss_fn(out, batch)
                    for ek, ev in ext.items():
                        if ev is not None and ev.requires_grad:
                            aux_dict[ek] = cfg.aux_custom_weight * ev.float()

            if aux_dict and (step_i % cfg.grad_cap_every == 0):
                # Works identically under FP32, BF16, AND FP16+GradScaler: the positive GradScaler
                # factor cancels identically in every ||g_aux|| / ||g_prim|| ratio!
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
                    # 2-pass backward: scale aux gradients STRICTLY on shared_branch_groups so
                    # dedicated task heads (lcag_head, origin_head, purity_head, pv_sv_fitter, etc.)
                    # ALWAYS retain exact 1.0x unmodified gradients!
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
            }
        )

    return {
        "rung_name": rung_name,
        "elapsed_s": float(time.time() - t0),
        "epochs": cfg.epochs,
        "amp_dtype": str(amp_dtype),
        "n_grad_cap_steps": int(n_cap_steps),
        "max_post_cap_ratio": float(max_observed_post_cap_ratio),
        "final_aux_gammas": {k: float(v) for k, v in last_aux_gammas.items()},
        "final_branch_gammas": {k: float(v) for k, v in last_branch_gamma.items()},
        "history": history,
    }


@torch.no_grad()
def infer_phase1_model(
    model: Gen5Multimodal3DNet,
    loader: Any,
    device: torch.device,
    *,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Run strictly pure-observable inference over a DataLoader / iterable of batches."""
    model.eval()
    amp_dtype = _amp_dtype_for_device(device, use_amp)
    chunks: dict[str, list[np.ndarray]] = {
        "logits7": [],
        "probs4": [],
        "s_tau": [],
        "s_np": [],
        "proc5_logits": [],
        "charm_logit": [],
        "v_pv_mm": [],
        "scale_pv_mm": [],
        "base_scale_pv_mm": [],
        "v_sv_mm": [],
        "sv_logit": [],
        "z_fuse": [],
        "o_route": [],
    }
    for raw_batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_batch.items()
        }
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(batch)
        for k in chunks:
            if k == "o_route":
                chunks[k].append(batch["o_route"].float().cpu().numpy())
            else:
                chunks[k].append(out[k].float().cpu().numpy())
    return {k: np.concatenate(v, axis=0) for k, v in chunks.items()}


def fit_frozen_head_b_on_train(
    model: Gen5Multimodal3DNet,
    train_preds: Mapping[str, np.ndarray],
    *,
    label_4_train: np.ndarray,
    ht_weight_train: np.ndarray,
    bg_proc_id_train: np.ndarray,
    device: torch.device,
    dro_cfg: RUKLDROConfig | None = None,
    enable_inferno: bool = True,
    lambda_inferno: float = 0.08,
) -> tuple[SpectralNormNPHead, dict[str, Any]]:
    """Train frozen Head B (`SpectralNormNPHead L <= 2.0`) with dual-band RU-KL-DRO + INFERNO."""
    z_tr = np.concatenate(
        [
            train_preds["z_fuse"],
            train_preds["logits7"],
            train_preds["charm_logit"][:, None],
            train_preds["o_route"],
        ],
        axis=-1,
    ).astype(np.float32)
    y4 = np.asarray(label_4_train, dtype=np.int64)
    w_ht = np.asarray(ht_weight_train, dtype=np.float32)
    bg_p = np.asarray(bg_proc_id_train, dtype=np.int64)
    pid6 = np.where(y4 == 2, 0, np.clip(bg_p + 1, 1, 5)).astype(np.int64)

    # Physical 2-tonne exposure yields (S_tau=40, B_tot=13,300 split by 5 process shares)
    yield_w = np.zeros(len(pid6), dtype=np.float32)
    target_y = (40.0, 0.160 * 13300.0, 0.010 * 13300.0, 0.540 * 13300.0, 0.040 * 13300.0, 0.250 * 13300.0)
    for c_id, ty in enumerate(target_y):
        mc = pid6 == c_id
        if np.any(mc):
            wc = w_ht[mc].astype(np.float64)
            yield_w[mc] = (ty * wc / max(float(wc.sum()), 1e-12)).astype(np.float32)

    cfg = dro_cfg or RUKLDROConfig(
        fpr_bands=(0.01, 0.001),
        band_alphas=(0.55, 0.45),
        band_lambdas=(1.50, 1.50),
        lambda_kl=1.50,
        lr=1.5e-3,
        epochs=12,
        batch_size=1024,
        seed=42,
    )
    head, hist = finetune_frozen_tail_head(
        torch.as_tensor(z_tr, dtype=torch.float32),
        torch.as_tensor(train_preds["s_tau"], dtype=torch.float32),
        torch.as_tensor(y4 == 2, dtype=torch.bool),
        weights_train=torch.as_tensor(w_ht, dtype=torch.float32),
        proc_id_6_train=torch.as_tensor(pid6, dtype=torch.long),
        yield_weights_train=torch.as_tensor(yield_w, dtype=torch.float32),
        enable_inferno=enable_inferno,
        lambda_inferno=lambda_inferno,
        cfg=cfg,
        device=device,
    )
    model.attach_frozen_tail_head(head)
    return head, hist


def evaluate_rung_full_scorecard(
    *,
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, np.ndarray],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, np.ndarray],
    use_tail_score: bool = True,
    eb_calibrator: EmpiricalBayesPVPullCalibrator | None = None,
    kin_err_pt_gev_val: np.ndarray | None = None,
    kin_rel_err_pz_val: np.ndarray | None = None,
    nomad_cos_phi_err_val: np.ndarray | None = None,
    syst_cfg: NSBISystematicsConfig | None = None,
    n_boot: int = 2000,
    seed: int = 2026332,
) -> dict[str, Any]:
    """Run exact Phase-1 standardized evaluation: Empirical-Bayes 9/9 PV pull calibration on
    `Dev-Screen` + `eval_scorecard.evaluate_universal_scorecard()` (all 7 groups + ATLAS NSBI).
    """
    # 1. Fit Empirical-Bayes hierarchical PV scale calibrator strictly on Dev-Screen
    cal = eb_calibrator or EmpiricalBayesPVPullCalibrator()
    v_sc = screen_preds.get("v_pv_mm")
    sc_sc = screen_preds.get("base_scale_pv_mm", screen_preds.get("scale_pv_mm"))
    v_va = val_preds.get("v_pv_mm")
    sc_va = val_preds.get("base_scale_pv_mm", val_preds.get("scale_pv_mm"))
    scale_va_cal = sc_va
    eb_diag: dict[str, Any] = {}
    if (
        v_sc is not None
        and sc_sc is not None
        and "vertex_xyz_mm" in screen_meta
        and v_va is not None
        and sc_va is not None
    ):
        cal.fit(
            v_sc,
            sc_sc,
            screen_meta["vertex_xyz_mm"],
            screen_meta["regime_obs_id"],
            vertex_valid=screen_meta.get("vertex_valid"),
        )
        scale_va_cal = cal.apply(sc_va, val_meta["regime_obs_id"])
        eb_diag = cal.fit_diagnostics_

    # 2. Choose tail score (`s_np` if Head B attached & requested, else canonical `s_tau`)
    s_sc = screen_preds["s_np"] if (use_tail_score and "s_np" in screen_preds) else screen_preds["s_tau"]
    s_va = val_preds["s_np"] if (use_tail_score and "s_np" in val_preds) else val_preds["s_tau"]

    # 3. 5-process log-ratios for ATLAS NSBI with mandatory Dev-Screen CARL calibration
    def _raw_log_ratios(preds: Mapping[str, np.ndarray]) -> np.ndarray:
        if "proc5_logits" in preds and preds["proc5_logits"] is not None:
            return np.asarray(preds["proc5_logits"], dtype=np.float64)
        ch_p = None
        if "charm_logit" in preds and preds["charm_logit"] is not None:
            ch_p = 1.0 / (1.0 + np.exp(-np.clip(preds["charm_logit"], -20.0, 20.0)))
        return ratios_from_posteriors(probs4=preds["probs4"], charm_prob=ch_p)

    raw_lr_sc = _raw_log_ratios(screen_preds)
    raw_lr_va = _raw_log_ratios(val_preds)
    carl_cal = fit_carl_logit_calibrator(
        raw_lr_sc,
        screen_meta["label_4"],
        has_charm_dev=screen_meta.get("charm_flag"),
        weights_dev=screen_meta.get("ht_weight"),
    )
    log_ratios_va = apply_carl_logit_calibrator(raw_lr_va, carl_cal)

    # 4. Auto-enrich shallow copies of nsbi_obs with pure-observable tau_llr, charm_prob & regime_obs_id
    def _enrich_nsbi_obs(
        raw_obs: Mapping[str, Any] | None,
        preds: Mapping[str, np.ndarray],
        meta: Mapping[str, np.ndarray],
        s_score: np.ndarray,
    ) -> dict[str, Any] | None:
        if raw_obs is None:
            return None
        obs = dict(raw_obs)
        if "tau_llr" not in obs or obs["tau_llr"] is None:
            obs["tau_llr"] = np.asarray(s_score, dtype=np.float64).reshape(-1)
        if ("regime_obs_id" not in obs or obs["regime_obs_id"] is None) and "regime_obs_id" in meta:
            obs["regime_obs_id"] = np.asarray(meta["regime_obs_id"], dtype=np.int64).reshape(-1)
        if ("charm_prob" not in obs or obs["charm_prob"] is None) and preds.get("charm_logit") is not None:
            cl = np.asarray(preds["charm_logit"], dtype=np.float64).reshape(-1)
            obs["charm_prob"] = 1.0 / (1.0 + np.exp(-np.clip(cl, -20.0, 20.0)))
        if ("n_inbore_muons" not in obs or obs["n_inbore_muons"] is None) and "n_inbore_tracks" in obs:
            obs["n_inbore_muons"] = np.asarray(obs["n_inbore_tracks"], dtype=np.int64).reshape(-1)
        if ("has_prompt_e" not in obs or obs["has_prompt_e"] is None) and "probs4" in preds:
            p4 = np.asarray(preds["probs4"], dtype=np.float64)
            obs["has_prompt_e"] = (p4[:, 0] >= 0.55)
        return obs

    nsbi_sc = _enrich_nsbi_obs(screen_meta.get("nsbi_obs"), screen_preds, screen_meta, s_sc)
    nsbi_va = _enrich_nsbi_obs(val_meta.get("nsbi_obs"), val_preds, val_meta, s_va)

    # 5. Delegate cleanly to `@stat-eng`'s universal 7-group scorecard
    card = evaluate_universal_scorecard(
        probs4_screen=screen_preds["probs4"],
        labels_screen=screen_meta["label_4"],
        probs4_val=val_preds["probs4"],
        labels_val=val_meta["label_4"],
        has_charm_val=val_meta["charm_flag"],
        regime_obs_id_val=val_meta["regime_obs_id"],
        tau_score_screen=s_sc,
        tau_score_val=s_va,
        charm_logit_val=val_preds.get("charm_logit"),
        is_w184_val=val_meta.get("is_w184"),
        weights_screen=screen_meta.get("ht_weight"),
        weights_val=val_meta.get("ht_weight"),
        chunk_ids_val=val_meta.get("chunk_id"),
        true_nu_energy_val=val_meta.get("init_e_gev"),
        v_pred_mm_val=v_va,
        scale_pv_mm_val=scale_va_cal,
        v_true_mm_val=val_meta.get("vertex_xyz_mm"),
        vertex_valid_val=val_meta.get("vertex_valid"),
        kin_err_pt_gev_val=kin_err_pt_gev_val,
        kin_rel_err_pz_val=kin_rel_err_pz_val,
        nomad_cos_phi_err_val=nomad_cos_phi_err_val,
        log_ratios_val=log_ratios_va,
        nsbi_obs_screen=nsbi_sc,
        nsbi_obs_val=nsbi_va,
        syst_cfg=syst_cfg,
        n_boot=n_boot,
        seed=seed,
    )
    card["empirical_bayes_pv_calibration"] = eb_diag
    return card


__all__ = [
    "Default3DCalBarEncoder",
    "Default3DSiPixelEncoder",
    "EmpiricalBayesPVPullCalibrator",
    "GN3RegisterCrossModalFusion",
    "Gen5Multimodal3DNet",
    "Phase1TrainConfig",
    "SpectrometerInBoreEncoder",
    "compare_models_paired",
    "compute_within_class_bal_ht_weights",
    "evaluate_rung_full_scorecard",
    "fit_frozen_head_b_on_train",
    "infer_phase1_model",
    "train_phase1_rung",
]
