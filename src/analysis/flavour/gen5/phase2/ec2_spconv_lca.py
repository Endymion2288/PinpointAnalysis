"""Phase 2 EC-2 (`Pinpoint-SpConvLCA`): 100% Zero-Transformer Architecture.

Strict Engineering & Physics Contract (Stage 333 Blueprint Section 3.1 & Deltas D2/D4/D5):
  1. **100% ZERO Transformer**: ZERO `nn.MultiheadAttention` and ZERO `QKNormMultiheadAttention`
     anywhere in the module hierarchy (`Topographs` DROPPED per Delta D2).
  2. **Calorimeter (`SpConvNuGraph2CalEncoder`)**:
     - Warm-starts audited Phase-1 `E1-E` `CalorimeterDesat3DEncoder` (`2`-ep freeze -> `0.15x` LR
       co-adaptation, Delta D5), retaining exact DAMPE flank-halo desaturation, non-compensating
       tungsten `e/h` decomposition, heteroscedastic Cholesky `Sigma_pT`, and analytical NOMAD.
     - Feeds `E1-E` desaturated bar energies `e_hat_grid (B, 2, 54, 40)` + `e/h` + timing into a
       **Pre-LN Zero-Init-Gate Anisotropic 2D XZ/YZ Masked Sparse-Conv + `NuGraph2` Stereo Nexus**
       (`gate_init <= 0.10`, zero BatchNorm, single-event i.i.d.).
  3. **Silicon (`AcornRecoilLCAGSiEncoder`)**:
     - **Acorn Double-Metric-Learning (DML)** directed edge scorer (`u_src, v_dst in R^24`,
       `arXiv:2605.14131`) trained with contrastive margin loss on causal same-`pix_dom_tid` edges.
     - Annular GPU tracklets enriched by Acorn directed edge affinities -> Zero-MHA Pre-LN Gated
       Skew-DCA Relational Encoder -> Directed Highland-MCS Kalman Factor Graph + GNC Pruner +
       Differentiable Billoir/GNC PV/SV Fitter (`<= 0.35 mm` Front30 PV XY).
     - **Recoil-Referenced Zero-MHA SO(2)_z x Z_2 `LCAG`** ingesting `E1-E`'s hadronic recoil
       transverse vector `p_T_had` (`cos Delta_phi_iso`) + **Focal (`gamma=2`) / Menon pair-prior
       logit adjustment** (`Delta D4`) + **1-prong isolated high-IP weak-track node summary**.
  4. **Zero-MHA Cross-Modal Fusion (`GatedResidualMultimodalFusion`)**:
     - Pre-LN small-init-gate (`<= 0.10`) bilinear cross-modal gating + SwiGLU residual stack.
  5. **Strict Blinding & Anti-Collapse**:
     - `Gate-A atol=0.0` (zero truth keys read in `forward()`), single-event i.i.d. (`<= 1e-5`),
       complete `head_substrings` exclusion in `shared_branch_groups()` (`gamma_head == 1.0`),
       `/10.0 mm` SV loss scaling, `~5.4M` params, `<= 3.8 GiB` VRAM at `bs=128`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    compute_dampe_desat_loss,
    compute_kinematic_nomad_loss,
    e1_rung_cal_config,
)
from analysis.flavour.gen5.geometry_p0 import (
    PIXEL_DOUBLE_MIP_THR,
    SIPM_NPIX,
    load_geometry_p0,
)
from analysis.flavour.gen5.phase1_multimodal_3d import SpectrometerInBoreEncoder
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_LCAG_STATS_DIM,
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    PHASE2_F30_TAIL_DIM,
    PHASE2_NON_F30_TAIL_DIM,
    Phase2ModelInterface,
    PreLNResGate1D,
    PreLNResGate2D,
    STANDARD_HEAD_SUBSTRINGS,
    compute_focal_menon_lcag_loss,
    extract_lcag_genealogy_stats,
    load_pretrained_e1_cal_encoder,
)
from analysis.flavour.gen5.silicon_tracker import (
    HF_POS_WEIGHT,
    P0_PIXEL_X0,
    PAIR_DCA_DIM,
    PURITY_POS_WEIGHT,
    SILICON_ORIGIN_CLASSES,
    TRK_KIN_DIM,
    TRK_MORPH_DIM,
    DifferentiablePVSVFitter,
    HighlandKalmanFactorGraph,
    _safe_hypot,
    compute_silicon_tracker_loss,
    extract_tracklets_gpu,
    fista_em_core_peeling,
    gpu_causal_cone_pv_anchor,
    pairwise_skew_dca_fp64,
)
from analysis.flavour.gen5.weak_decay_lcag import LCAG_CLASSES


# Dedicated EC-2 task-head parameter substrings excluded from shared-trunk gradient capping
EC2_HEAD_SUBSTRINGS: tuple[str, ...] = STANDARD_HEAD_SUBSTRINGS + (
    "acorn_src_head.",
    "acorn_dst_head.",
    "acorn_edge_head.",
    "cov_out.",
    "p_eff_head.",
    "state_delta.",
    "alpha_head.",
    "kappa_em_mod.",
    "kappa_had_mod.",
    "nomad_fuse.",
    "nomad_tok_proj.",
    "one_prong_head.",
    "bilin_proj.",
)


# ---------------------------------------------------------------------------
# 1. Zero-Transformer Pre-LN Gated Building Blocks
# ---------------------------------------------------------------------------


class _PreLNGatedSwiGLU(nn.Module):
    """Pre-LayerNorm SwiGLU FFN with small-init (`<= 0.1`) residual gate."""

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        *,
        gate_init: float = 0.08,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        hid = int(hidden_dim or (dim * 2))
        self.norm = nn.LayerNorm(dim)
        self.w12 = nn.Linear(dim, hid * 2)
        self.w3 = nn.Linear(hid, dim)
        self.drop = nn.Dropout(dropout)
        self.res_gate = nn.Parameter(torch.full((1, dim), float(min(gate_init, 0.10))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(self.norm(x)).chunk(2, dim=-1)
        h = self.w3(self.drop(F.silu(a) * b))
        shape = [1] * (x.ndim - 1) + [x.shape[-1]]
        return x + self.res_gate.view(*shape) * h


class _MaskedPreLNResGate2D(nn.Module):
    """Submanifold-style masked anisotropic 2D Pre-GroupNorm Conv block (`gate_init <= 0.10`)."""

    def __init__(
        self,
        channels: int,
        *,
        kernel_size: tuple[int, int] = (3, 5),
        dilation: tuple[int, int] = (1, 1),
        gate_init: float = 0.08,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.block = PreLNResGate2D(
            channels,
            kernel_size=kernel_size,
            dilation=dilation,
            gate_init=min(gate_init, 0.10),
            dropout=dropout,
        )

    def forward(self, x: torch.Tensor, support_mask: torch.Tensor) -> torch.Tensor:
        # Mask keeps empty air voxels strictly zeroed (submanifold sparse conv semantics)
        return self.block(x) * support_mask


# ---------------------------------------------------------------------------
# 2. Calorimeter: Pre-LN Zero-Init-Gate Anisotropic 3D/2D XZ-YZ NuGraph2 Nexus
# ---------------------------------------------------------------------------


class SpConvNuGraph2CalEncoder(nn.Module):
    """Pre-LN Zero-Init-Gate Anisotropic 2D XZ-YZ + 54-Station 3D `NuGraph2` Stereo Nexus.

    100% Zero-Transformer (`0` MultiheadAttention). Consumes `E1-E` desaturated bar energies
    `e_hat_grid (B, 2, 54, 40)`, non-compensating tungsten `e/h`, and analytical NOMAD invariants.
    """

    def __init__(
        self,
        e1_cal: CalorimeterDesat3DEncoder,
        *,
        plane_ch: int = 48,
        nexus_dim: int = 128,
        out_dim: int = PHASE2_Z_DIM,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.e1_cal = e1_cal
        self.plane_ch = int(plane_ch)
        self.nexus_dim = int(nexus_dim)
        self.out_dim = int(out_dim)

        # 12 pure-observable per-(view, station, bar) channels fed from E1-E desaturated outputs
        self.xz_stem = nn.Conv2d(12, plane_ch, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.yz_stem = nn.Conv2d(12, plane_ch, kernel_size=(3, 5), padding=(1, 2), bias=False)

        # Stage 1 anisotropic masked 2D residual stacks per stereo view (XZ and YZ)
        self.xz_s1 = nn.ModuleList([
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(3, 5), dilation=(1, 1), gate_init=0.05, dropout=dropout),
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(5, 3), dilation=(2, 1), gate_init=0.05, dropout=dropout),
        ])
        self.yz_s1 = nn.ModuleList([
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(3, 5), dilation=(1, 1), gate_init=0.05, dropout=dropout),
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(5, 3), dilation=(2, 1), gate_init=0.05, dropout=dropout),
        ])

        # 54-station 3D Stereo Nexus initialized from E1-E station tokens + stereo summaries
        e1_st_dim = int(e1_cal.cfg.d_model)
        self.nexus_in = nn.Sequential(
            nn.LayerNorm(e1_st_dim + plane_ch * 4 + 8),
            nn.Linear(e1_st_dim + plane_ch * 4 + 8, nexus_dim),
            nn.SiLU(),
            nn.Linear(nexus_dim, nexus_dim),
        )

        # 2 rounds of NuGraph2 Planar <-> 3D Stereo Nexus message passing (ZERO MHA!)
        self.n_nexus_rounds = 2
        self.p2n_proj = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(plane_ch * 4),
                nn.Linear(plane_ch * 4, nexus_dim),
                nn.SiLU(),
                nn.Linear(nexus_dim, nexus_dim),
            )
            for _ in range(self.n_nexus_rounds)
        ])
        self.p2n_gate = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, nexus_dim), 0.08))
            for _ in range(self.n_nexus_rounds)
        ])
        self.nexus_convs = nn.ModuleList([
            nn.ModuleList([
                PreLNResGate1D(nexus_dim, kernel_size=3, dilation=1, gate_init=0.08, dropout=dropout),
                PreLNResGate1D(nexus_dim, kernel_size=5, dilation=1, gate_init=0.08, dropout=dropout),
                PreLNResGate1D(nexus_dim, kernel_size=3, dilation=2, gate_init=0.08, dropout=dropout),
            ])
            for _ in range(self.n_nexus_rounds)
        ])
        self.nexus_ffns = nn.ModuleList([
            _PreLNGatedSwiGLU(nexus_dim, hidden_dim=int(nexus_dim * 1.5), gate_init=0.08, dropout=dropout)
            for _ in range(self.n_nexus_rounds)
        ])
        # Nexus -> Planar broadcast modulation + masked anisotropic refinement
        self.n2p_xz = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(nexus_dim), nn.Linear(nexus_dim, plane_ch))
            for _ in range(self.n_nexus_rounds)
        ])
        self.n2p_yz = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(nexus_dim), nn.Linear(nexus_dim, plane_ch))
            for _ in range(self.n_nexus_rounds)
        ])
        self.n2p_gate_xz = nn.ParameterList([
            nn.Parameter(torch.full((1, plane_ch, 1, 1), 0.05))
            for _ in range(self.n_nexus_rounds)
        ])
        self.n2p_gate_yz = nn.ParameterList([
            nn.Parameter(torch.full((1, plane_ch, 1, 1), 0.05))
            for _ in range(self.n_nexus_rounds)
        ])
        self.xz_refine = nn.ModuleList([
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(3, 5), dilation=(1, 1), gate_init=0.05, dropout=dropout)
            for _ in range(self.n_nexus_rounds)
        ])
        self.yz_refine = nn.ModuleList([
            _MaskedPreLNResGate2D(plane_ch, kernel_size=(3, 5), dilation=(1, 1), gate_init=0.05, dropout=dropout)
            for _ in range(self.n_nexus_rounds)
        ])

        # Gated pooling (pure scalar gate MLP, zero MHA) + depth zones + E1-E/NOMAD fusion -> 256d
        self.nexus_norm = nn.LayerNorm(nexus_dim)
        self.pool_gate = nn.Sequential(
            nn.Linear(nexus_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )
        e1_out_dim = int(e1_cal.cfg.d_out)
        # [2*nexus_dim (gated pools) + 3*nexus_dim (Front30/Mid/Rear zones) + e1_out_dim + 8 nomad + 5 kin + 4 eh]
        readout_in = nexus_dim * 5 + e1_out_dim + 17
        self.out_proj = nn.Sequential(
            nn.LayerNorm(readout_in),
            nn.Linear(readout_in, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    @staticmethod
    def _plane_station_summary(feat_2d: torch.Tensor, e_bar: torch.Tensor) -> torch.Tensor:
        """Energy-weighted mean + max over 40 bars per station -> `(B, 54, 2*C)`."""
        # feat_2d: (B, C, 54, 40), e_bar: (B, 54, 40)
        w = (e_bar / e_bar.sum(dim=-1, keepdim=True).clamp_min(1e-5)).to(feat_2d.dtype)
        # (B, C, 54, 40) * (B, 1, 54, 40) -> sum over bar dim -> (B, C, 54) -> (B, 54, C)
        w_mean = (feat_2d * w.unsqueeze(1)).sum(dim=-1).transpose(1, 2)
        p_max = feat_2d.amax(dim=-1).transpose(1, 2)
        return torch.cat([w_mean, p_max], dim=-1)  # (B, 54, 2*C)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        e1_out = self.e1_cal(batch)
        e_hat = e1_out["e_hat_grid"].float()         # (B, 2, 54, 40) MeV
        e_floor = e1_out["e_floor_grid"].float()     # (B, 2, 54, 40) MeV
        sat_m = e1_out["sat_mask_grid"].float()      # (B, 2, 54, 40)
        bsz, _, n_st, n_b = e_hat.shape
        dev = e_hat.device

        # Support mask: active bars + 1-cell halo so submanifold conv propagates local flanks cleanly
        act = (e_hat > 0.0).float()
        sup_xz = F.max_pool2d(act[:, 0:1], kernel_size=3, stride=1, padding=1)
        sup_yz = F.max_pool2d(act[:, 1:2], kernel_size=3, stride=1, padding=1)

        # Build 12-ch pure-observable desaturated + e/h bar tensor per view
        alpha_em = e1_out["alpha_em_station"].float()[:, None, :, None].expand(bsz, 2, n_st, n_b)
        e_em_st = torch.log1p(e1_out["e_em_station_gev"].float().clamp_min(0.0))[:, None, :, None].expand(bsz, 2, n_st, n_b) / 6.0
        e_had_st = torch.log1p(e1_out["e_had_station_gev"].float().clamp_min(0.0))[:, None, :, None].expand(bsz, 2, n_st, n_b) / 6.0
        st_valid_f = e1_out["station_valid"].float()[:, None, :, None].expand(bsz, 2, n_st, n_b)
        bar_coord = self.e1_cal.desat.bar_coord_map[None].expand(bsz, -1, -1, -1)
        x0_map = self.e1_cal.desat.x0_map[None].expand(bsz, -1, -1, -1)
        has_y = self.e1_cal.desat.has_y_map[None].expand(bsz, -1, -1, -1)

        excess = (e_hat - e_floor).clamp_min(0.0)
        plane_in = torch.stack(
            [
                act,
                torch.log1p(e_hat.clamp_min(0.0)) / 8.0,
                torch.log1p(e_floor.clamp_min(0.0)) / 6.0,
                torch.log1p(excess) / 7.0,
                sat_m,
                alpha_em,
                e_em_st,
                e_had_st,
                st_valid_f,
                bar_coord,
                x0_map,
                has_y,
            ],
            dim=2,
        )  # (B, 2, 12, 54, 40)

        h_xz = self.xz_stem(plane_in[:, 0]) * sup_xz
        h_yz = self.yz_stem(plane_in[:, 1]) * sup_yz

        def _s1_fn(hx: torch.Tensor, hy: torch.Tensor, mx: torch.Tensor, my: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            for blk in self.xz_s1:
                hx = blk(hx, mx)
            for blk in self.yz_s1:
                hy = blk(hy, my)
            return hx, hy

        use_ckpt = self.training and torch.is_grad_enabled() and h_xz.requires_grad
        if use_ckpt:
            h_xz, h_yz = grad_checkpoint(_s1_fn, h_xz, h_yz, sup_xz, sup_yz, use_reentrant=False)
        else:
            h_xz, h_yz = _s1_fn(h_xz, h_yz, sup_xz, sup_yz)

        ex_bar = e_hat[:, 0]  # (B, 54, 40)
        ey_bar = e_hat[:, 1]
        sum_xz = self._plane_station_summary(h_xz, ex_bar)  # (B, 54, 2*C)
        sum_yz = self._plane_station_summary(h_yz, ey_bar)

        st_phys = torch.stack(
            [
                e1_out["station_valid"].float(),
                e1_out["alpha_em_station"].float(),
                torch.log1p(e1_out["e_em_station_gev"].float().clamp_min(0.0)) / 6.0,
                torch.log1p(e1_out["e_had_station_gev"].float().clamp_min(0.0)) / 6.0,
                torch.log1p(e1_out["e_cal_station_gev"].float().clamp_min(0.0)) / 6.0,
                (e1_out["station_xyz_mm"][..., 0].float()) / 210.0,
                (e1_out["station_xyz_mm"][..., 1].float()) / 210.0,
                (e1_out["station_xyz_mm"][..., 2].float() + 2350.0) / 700.0,
            ],
            dim=-1,
        )  # (B, 54, 8)
        h_nex = self.nexus_in(torch.cat([e1_out["station_tokens"], sum_xz, sum_yz, st_phys], dim=-1))

        # 2 rounds of NuGraph2 Planar <-> 3D Stereo Nexus message passing (ZERO MHA)
        for r_idx in range(self.n_nexus_rounds):
            def _round_fn(
                hn: torch.Tensor,
                hx: torch.Tensor,
                hy: torch.Tensor,
                ex: torch.Tensor,
                ey: torch.Tensor,
                mx: torch.Tensor,
                my: torch.Tensor,
                _r: int = r_idx,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                p_cat = torch.cat(
                    [
                        self._plane_station_summary(hx, ex),
                        self._plane_station_summary(hy, ey),
                    ],
                    dim=-1,
                )
                hn = hn + self.p2n_gate[_r] * self.p2n_proj[_r](p_cat)
                for c_blk in self.nexus_convs[_r]:
                    hn = c_blk(hn)
                hn = self.nexus_ffns[_r](hn)

                b_xz = self.n2p_xz[_r](hn).transpose(1, 2).unsqueeze(-1)
                b_yz = self.n2p_yz[_r](hn).transpose(1, 2).unsqueeze(-1)
                hx = (hx + self.n2p_gate_xz[_r] * b_xz) * mx
                hy = (hy + self.n2p_gate_yz[_r] * b_yz) * my
                hx = self.xz_refine[_r](hx, mx)
                hy = self.yz_refine[_r](hy, my)
                return hn, hx, hy

            if use_ckpt:
                h_nex, h_xz, h_yz = grad_checkpoint(
                    _round_fn, h_nex, h_xz, h_yz, ex_bar, ey_bar, sup_xz, sup_yz, use_reentrant=False
                )
            else:
                h_nex, h_xz, h_yz = _round_fn(h_nex, h_xz, h_yz, ex_bar, ey_bar, sup_xz, sup_yz)

        h_nex = self.nexus_norm(h_nex)

        # Gated pooling + 3 longitudinal depth zones (Front30: 0..5, Mid: 6..26, Rear: 27..53)
        st_val = e1_out["station_valid"].bool()
        any_st = st_val.any(dim=1, keepdim=True)
        use_st = torch.where(any_st, st_val, torch.ones_like(st_val))
        g_logits = self.pool_gate(h_nex).float().masked_fill(~use_st.unsqueeze(-1), -1e4)
        g_w = F.softmax(g_logits, dim=1)  # (B, 54, 2)
        p0 = (h_nex.float() * g_w[..., 0:1]).sum(dim=1)
        p1 = (h_nex.float() * g_w[..., 1:2]).sum(dim=1)
        z_front = h_nex[:, 0:6].float().mean(dim=1)
        z_mid = h_nex[:, 6:27].float().mean(dim=1)
        z_rear = h_nex[:, 27:54].float().mean(dim=1)

        eh_glob = torch.stack(
            [
                torch.log1p(e1_out["e_cal_sum_gev"].float().clamp_min(0.0)) / 8.0,
                torch.log1p(e1_out["e_hat_sum_mev"].float().clamp_min(0.0)) / 12.0,
                e1_out["em_frac_global"].float(),
                torch.log1p(e1_out["chi2_pt_miss"].float().clamp_min(0.0)) / 4.0,
            ],
            dim=-1,
        )
        z_cal = self.out_proj(
            torch.cat(
                [
                    p0,
                    p1,
                    z_front,
                    z_mid,
                    z_rear,
                    e1_out["cal_emb"].float(),
                    e1_out["nomad_feat"].float(),
                    e1_out["kin_vec_pred"].float() / 10.0,
                    eh_glob,
                ],
                dim=-1,
            )
        )

        out = dict(e1_out)
        out["embed"] = z_cal
        out["nexus_tokens"] = h_nex
        return out


# ---------------------------------------------------------------------------
# 3. Silicon: Acorn Double-Metric-Learning + Zero-MHA Kalman-GNC + Recoil-LCAG
# ---------------------------------------------------------------------------


class AcornDoubleMetricLearning(nn.Module):
    """Acorn Double-Metric-Learning (DML) directed edge scorer (`arXiv:2605.14131`).

    Maps up to `max_points = 384` annular-prioritized silicon clusters into asymmetric directed
    source/destination embeddings `(u_src, v_dst) in R^24` (`100%` zero-MHA, single-event i.i.d.).
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 96,
        metric_dim: int = 24,
        max_points: int = 384,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.metric_dim = int(metric_dim)
        self.max_points = int(max_points)

        self.cl_in = nn.Sequential(
            nn.Linear(12, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.cl_ffn1 = _PreLNGatedSwiGLU(hidden_dim, hidden_dim=hidden_dim * 2, gate_init=0.08, dropout=dropout)
        self.cl_ffn2 = _PreLNGatedSwiGLU(hidden_dim, hidden_dim=hidden_dim * 2, gate_init=0.08, dropout=dropout)

        # Dedicated asymmetric source/destination metric heads (excluded from shared-trunk cap!)
        self.acorn_src_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, metric_dim),
        )
        self.acorn_dst_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, metric_dim),
        )
        self.acorn_edge_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 32),
            nn.SiLU(),
        )
        self.log_dml_scale = nn.Parameter(torch.tensor(math.log(2.0), dtype=torch.float32))

    def forward(
        self,
        pix_xyz_mm: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep_mip: torch.Tensor,
        pix_n_pix: torch.Tensor,
        pix_valid: torch.Tensor,
        anchor_xyz_mm: torch.Tensor,
        em_core_rho: torch.Tensor,
        r_mip_peeled: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_p = pix_plane.shape
        dev = pix_xyz_mm.device
        k_sub = min(n_p, self.max_points)

        if k_sub == 0:
            return {
                "sub_idx": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                "sub_valid": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
                "sub_plane": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                "sub_xyz_mm": torch.zeros((bsz, 0, 3), dtype=torch.float32, device=dev),
                "u_src": torch.zeros((bsz, 0, self.metric_dim), dtype=torch.float32, device=dev),
                "v_dst": torch.zeros((bsz, 0, self.metric_dim), dtype=torch.float32, device=dev),
                "cl_emb32": torch.zeros((bsz, 0, 32), dtype=torch.float32, device=dev),
            }

        ax = anchor_xyz_mm[:, None, 0].float()
        ay = anchor_xyz_mm[:, None, 1].float()
        az = anchor_xyz_mm[:, None, 2].float()
        r_ax = _safe_hypot(pix_xyz_mm[..., 0].float() - ax, pix_xyz_mm[..., 1].float() - ay)
        is_f30_pl = (pix_plane <= 5).float()
        prio = r_ax - 140.0 * is_f30_pl + 8.0 * (1.0 - r_mip_peeled.float()) + 1e-5 * pix_xyz_mm[..., 0].float().abs()
        prio = torch.where(pix_valid.bool(), prio, torch.full_like(prio, 1e9))
        _, sub_idx = torch.topk(prio, k=k_sub, dim=1, largest=False, sorted=True)

        sv = torch.gather(pix_valid.bool(), 1, sub_idx)
        s_xyz = torch.gather(pix_xyz_mm.float(), 1, sub_idx.unsqueeze(-1).expand(-1, -1, 3))
        s_pl = torch.gather(pix_plane.long(), 1, sub_idx).clamp(0, 14)
        s_e = torch.gather(pix_edep_mip.float().clamp(0.0, 20.0), 1, sub_idx)
        s_np = torch.gather(pix_n_pix.float().clamp(1.0, 64.0), 1, sub_idx)
        s_rho = torch.gather(em_core_rho.float(), 1, sub_idx)
        s_rmip = torch.gather(r_mip_peeled.float(), 1, sub_idx)

        x0_lut = torch.tensor(P0_PIXEL_X0, dtype=torch.float32, device=dev)
        s_x0 = x0_lut[s_pl]
        dz_anc = (s_xyz[..., 2] - az + 15.0).clamp(5.0, 1500.0)
        u_proj = ((s_xyz[..., 0] - ax) / dz_anc).clamp(-1.5, 1.5)
        v_proj = ((s_xyz[..., 1] - ay) / dz_anc).clamp(-1.5, 1.5)

        cl_feat = torch.stack(
            [
                u_proj,
                v_proj,
                (s_xyz[..., 0] - ax) / 50.0,
                (s_xyz[..., 1] - ay) / 50.0,
                (s_xyz[..., 2] - az) / 200.0,
                s_x0 / 160.0,
                s_pl.float() / 14.0,
                torch.log1p(s_e),
                (s_e >= PIXEL_DOUBLE_MIP_THR).float(),
                torch.log1p(s_np) / 4.0,
                torch.log1p(s_rho) / 4.0,
                s_rmip,
            ],
            dim=-1,
        ) * sv.unsqueeze(-1).float()

        h = self.cl_in(cl_feat) * sv.unsqueeze(-1).float()
        h = self.cl_ffn1(h) * sv.unsqueeze(-1).float()
        h = self.cl_ffn2(h) * sv.unsqueeze(-1).float()

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scale = self.log_dml_scale.float().exp().clamp(0.5, 4.0)
            u_src = F.normalize(self.acorn_src_head(h.float()), p=2.0, dim=-1, eps=1e-6) * scale
            v_dst = F.normalize(self.acorn_dst_head(h.float()), p=2.0, dim=-1, eps=1e-6) * scale
            u_src = u_src * sv.unsqueeze(-1).float()
            v_dst = v_dst * sv.unsqueeze(-1).float()

        cl_emb32 = self.acorn_edge_head(h) * sv.unsqueeze(-1).to(h.dtype)
        return {
            "sub_idx": sub_idx,
            "sub_valid": sv,
            "sub_plane": s_pl,
            "sub_xyz_mm": s_xyz,
            "u_src": u_src,
            "v_dst": v_dst,
            "cl_emb32": cl_emb32,
        }


def compute_acorn_dml_loss(
    acorn_out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    margin: float = 1.0,
) -> torch.Tensor:
    """Training-only Acorn Double-Metric-Learning contrastive margin loss on causal silicon edges."""
    u_src = acorn_out["u_src"]
    v_dst = acorn_out["v_dst"]
    dev = u_src.device
    if ("pix_dom_tid" not in batch) or (u_src.shape[1] < 2):
        return (u_src.sum() + v_dst.sum()) * 0.0

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        sub_idx = acorn_out["sub_idx"]
        sv = acorn_out["sub_valid"].bool()
        s_pl = acorn_out["sub_plane"].long()
        s_xyz = acorn_out["sub_xyz_mm"].float()
        s_tid = torch.gather(batch["pix_dom_tid"].to(dev, dtype=torch.long), 1, sub_idx)

        # Causal downstream pairs (0 < pl_j - pl_i <= 2) inside 0.30-slope geometric cone
        dpl = s_pl[:, None, :] - s_pl[:, :, None]  # (B, K, K)
        causal = sv[:, :, None] & sv[:, None, :] & (dpl >= 1) & (dpl <= 2)
        dz = (s_xyz[:, None, :, 2] - s_xyz[:, :, None, 2]).clamp_min(1.0)
        dx = s_xyz[:, None, :, 0] - s_xyz[:, :, None, 0]
        dy = s_xyz[:, None, :, 1] - s_xyz[:, :, None, 1]
        sl2 = (dx * dx + dy * dy) / (dz * dz)
        cone = causal & (sl2 <= 0.30 * 0.30)

        same_tid = (s_tid[:, :, None] > 0) & (s_tid[:, :, None] == s_tid[:, None, :])
        pos_m = cone & same_tid
        neg_m = cone & (~same_tid)
        if not (pos_m.any() and neg_m.any()):
            return (u_src.sum() + v_dst.sum()) * 0.0

        # Exact smooth directed pairwise Euclidean distances via cuBLAS bmm (0/0 NaN-free!)
        uf = u_src.float()
        vf = v_dst.float()
        d2 = (
            uf.square().sum(dim=-1, keepdim=True)
            + vf.square().sum(dim=-1).unsqueeze(1)
            - 2.0 * torch.bmm(uf, vf.transpose(1, 2))
        ).clamp_min(0.0)
        l_pos = d2[pos_m].mean()
        dist_neg = torch.sqrt(d2[neg_m] + 1e-6)
        hinge = F.relu(float(margin) - dist_neg)
        l_neg = hinge.square().mean()
        return l_pos + 1.25 * l_neg


class ZeroMHARelationalTrackEncoder(nn.Module):
    """2-layer Zero-MHA Pre-LN Gated Skew-DCA Edge-Conv Tracklet Encoder (`gate_init <= 0.10`)."""

    def __init__(self, hidden_dim: int = 128, edge_dim: int = 32, n_layers: int = 2, dropout: float = 0.05) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.n_layers = int(n_layers)
        self.geo_proj = nn.Linear(PAIR_DCA_DIM, edge_dim)
        self.src_projs = nn.ModuleList([nn.Linear(hidden_dim, edge_dim) for _ in range(n_layers)])
        self.dst_projs = nn.ModuleList([nn.Linear(hidden_dim, edge_dim) for _ in range(n_layers)])
        self.gate_outs = nn.ModuleList([nn.Linear(edge_dim, 1) for _ in range(n_layers)])
        self.val_projs = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(n_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(n_layers)])
        self.upd_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden_dim * 2),
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(n_layers)
        ])
        self.res_gates = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, hidden_dim), 0.08))
            for _ in range(n_layers)
        ])
        self.ffns = nn.ModuleList([
            _PreLNGatedSwiGLU(hidden_dim, hidden_dim=hidden_dim * 2, gate_init=0.08, dropout=dropout)
            for _ in range(n_layers)
        ])

    def forward(
        self,
        trk_emb: torch.Tensor,
        trk_mask: torch.Tensor,
        pair_dca: torch.Tensor,
    ) -> torch.Tensor:
        b, m, _ = trk_emb.shape
        dev = trk_emb.device
        h = trk_emb
        mf = trk_mask.to(h.dtype)
        pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
        eye = torch.eye(m, dtype=torch.bool, device=dev)[None, :, :]
        off_m = (pair_m & (~eye)).to(h.dtype)
        e_geo = self.geo_proj(pair_dca.to(h.dtype))

        for i in range(self.n_layers):
            hn = self.norms[i](h)
            u_i = self.src_projs[i](hn)
            u_j = self.dst_projs[i](hn)
            gate = torch.sigmoid(self.gate_outs[i](F.silu(u_i[:, :, None, :] + u_j[:, None, :, :] + e_geo)).squeeze(-1)) * off_m
            gate_norm = gate / gate.sum(dim=2, keepdim=True).clamp_min(1.0)
            agg = torch.bmm(gate_norm, self.val_projs[i](hn))
            h = (h + self.res_gates[i] * self.upd_mlps[i](torch.cat([hn, agg], dim=-1))) * mf.unsqueeze(-1)
            h = self.ffns[i](h) * mf.unsqueeze(-1)
        return h


class RecoilWeakDecayLCAG(nn.Module):
    """Recoil-Referenced Zero-MHA SO(2)_z x Z_2 `LCAG` + 1-Prong Isolated High-IP Weak Summary.

    Ingests `E1-E`'s desaturated hadronic recoil transverse vector `p_T_had (B, 2)` to compute
    exact SO(2)_z x Z_2 invariant azimuthal isolation (`cos Delta_phi_iso`, `|sin Delta_phi_iso|`)
    for every track and pair, plus an explicit 1-prong isolated high-IP weak-track node summary!
    100% Zero-Transformer (`0` MultiheadAttention), Pre-LN + small-init (`<= 0.1`) residual gates.
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        *,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_layers = int(n_layers)

        # Track node input: trk_emb(128) + 11 base + 4 recoil invariants = in_dim + 15
        self.node_in = nn.Sequential(
            nn.Linear(in_dim + 15, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Pairwise SO(2)_z x Z_2 invariants: PAIR_DCA(14) + 6 base + 3 recoil-pair = 23
        self.pair_inv_dim = PAIR_DCA_DIM + 9
        self.edge_mlps = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(2 * hidden_dim + self.pair_inv_dim + 1),
                nn.Linear(2 * hidden_dim + self.pair_inv_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim + 2),
            )
            for _ in range(self.n_layers)
        ])
        self.node_updates = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(2 * hidden_dim + 1),
                nn.Linear(2 * hidden_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(self.n_layers)
        ])
        self.node_res_gates = nn.ParameterList([
            nn.Parameter(torch.full((1, 1, hidden_dim), 0.08))
            for _ in range(self.n_layers)
        ])

        # Symmetric 5-class LCAG head (dedicated head -> excluded from shared-trunk cap!)
        self.bilin_proj = nn.Linear(hidden_dim, hidden_dim)
        self.lcag_head = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim + self.pair_inv_dim),
            nn.Linear(3 * hidden_dim + self.pair_inv_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, LCAG_CLASSES),
        )

        # 1-prong isolated high-IP weak-track node summary + full genealogy projection
        self.one_prong_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + 6),
            nn.Linear(hidden_dim + 6, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + PHASE2_LCAG_STATS_DIM),
            nn.Linear(hidden_dim * 2 + PHASE2_LCAG_STATS_DIM, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(
        self,
        trk_emb: torch.Tensor,
        trk_kin: torch.Tensor,
        trk_mask: torch.Tensor,
        *,
        w_real: torch.Tensor,
        w_hf: torch.Tensor,
        p_conv: torch.Tensor,
        ip_sig: torch.Tensor,
        p_eff_gev: torch.Tensor,
        orig_probs: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
        v_pv_mm: torch.Tensor,
        v_sv_mm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, k, _ = trk_emb.shape
        dev = trk_emb.device
        d = self.hidden_dim
        mf = trk_mask.float()

        tx = trk_kin[..., 3].float()
        ty = trk_kin[..., 4].float()
        v_perp = torch.stack([tx, ty], dim=-1) * mf.unsqueeze(-1)
        v_norm0 = _safe_hypot(tx, ty)

        # Exact SO(2)_z x Z_2 invariants wrt E1-E hadronic recoil vector p_T_had
        rx = recoil_pt_xy_gev[:, 0].float()
        ry = recoil_pt_xy_gev[:, 1].float()
        r_mag = _safe_hypot(rx, ry, eps=1e-4)
        has_rec = torch.sigmoid((r_mag - 0.15) * 12.0)
        denom_tr = (v_norm0 * r_mag[:, None]).clamp_min(1e-4)
        cos_iso = ((tx * rx[:, None] + ty * ry[:, None]) / denom_tr).clamp(-1.0, 1.0) * mf * has_rec[:, None]
        abs_sin_iso = ((tx * ry[:, None] - ty * rx[:, None]).abs() / denom_tr).clamp(0.0, 1.0) * mf * has_rec[:, None]
        log_rmag = (torch.log1p(r_mag) / 3.5)[:, None].expand(b, k) * mf
        rec_flag = has_rec[:, None].expand(b, k) * mf

        node_feat = torch.cat(
            [
                trk_emb.float(),
                w_real.float().unsqueeze(-1),
                w_hf.float().unsqueeze(-1),
                p_conv.float().unsqueeze(-1),
                (torch.log1p(ip_sig.float().clamp_min(0.0)) / 3.5).unsqueeze(-1),
                (torch.log1p(p_eff_gev.float().clamp_min(0.5)) / 5.0).unsqueeze(-1),
                (v_norm0 * 10.0).unsqueeze(-1),
                orig_probs.float(),
                cos_iso.unsqueeze(-1),
                abs_sin_iso.unsqueeze(-1),
                log_rmag.unsqueeze(-1),
                rec_flag.unsqueeze(-1),
            ],
            dim=-1,
        )
        h = self.node_in(node_feat) * mf.unsqueeze(-1)

        # Build SO(2)_z x Z_2 + recoil pairwise invariants (B, K, K, 23)
        pair_dca = pairwise_skew_dca_fp64(trk_kin, trk_mask)
        pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
        eye = torch.eye(k, dtype=torch.bool, device=dev)[None, :, :]
        off_m = (pair_m & (~eye)).float()

        t_dot = (tx[:, :, None] * tx[:, None, :] + ty[:, :, None] * ty[:, None, :]) * 50.0
        dtx = tx[:, :, None] - tx[:, None, :]
        dty = ty[:, :, None] - ty[:, None, :]
        p = p_eff_gev.float().clamp(0.5, 200.0)
        m_pair = torch.sqrt((p[:, :, None] * p[:, None, :] * (dtx * dtx + dty * dty)).clamp_min(1e-8))
        ip = ip_sig.float().clamp(0.0, 30.0)
        extra = torch.stack(
            [
                torch.tanh(t_dot) * off_m,
                torch.log1p(m_pair) / 3.0 * off_m,
                torch.log1p(ip[:, :, None] + ip[:, None, :]) / 4.0 * off_m,
                torch.log1p((ip[:, :, None] - ip[:, None, :]).abs()) / 3.5 * off_m,
                torch.log1p(ip[:, :, None] * ip[:, None, :]) / 5.0 * off_m,
                (w_real.float()[:, :, None] * w_real.float()[:, None, :]) * off_m,
                (cos_iso[:, :, None] * cos_iso[:, None, :]) * off_m,
                (cos_iso[:, :, None] - cos_iso[:, None, :]).abs() * off_m,
                (0.5 * (cos_iso[:, :, None] + cos_iso[:, None, :])) * off_m,
            ],
            dim=-1,
        )
        pair_inv = torch.cat([pair_dca, extra], dim=-1)

        for layer_idx in range(self.n_layers):
            v_dot = (v_perp[:, :, None, :] * v_perp[:, None, :, :]).sum(dim=-1, keepdim=True) * 25.0
            hi = h[:, :, None, :].expand(-1, -1, k, -1)
            hj = h[:, None, :, :].expand(-1, k, -1, -1)
            e_in = torch.cat([hi, hj, pair_inv, torch.tanh(v_dot) * off_m.unsqueeze(-1)], dim=-1)
            e_out = self.edge_mlps[layer_idx](e_in)
            msg = e_out[..., :d]
            gate = torch.sigmoid(e_out[..., d : d + 1]) * off_m.unsqueeze(-1)
            vec_c = 0.25 * torch.tanh(e_out[..., d + 1 : d + 2]) * gate

            denom = gate.sum(dim=2).clamp_min(1.0)
            agg_msg = (gate * msg).sum(dim=2) / denom
            dv = v_perp[:, None, :, :] - v_perp[:, :, None, :]
            v_perp = (v_perp + (vec_c * dv).sum(dim=2) / denom) * mf.unsqueeze(-1)
            v_n = _safe_hypot(v_perp[..., 0], v_perp[..., 1]).unsqueeze(-1) * 10.0

            h_upd = self.node_updates[layer_idx](torch.cat([h, agg_msg, v_n], dim=-1))
            h = (h + self.node_res_gates[layer_idx] * h_upd) * mf.unsqueeze(-1)

        # Strictly symmetric 5-class LCAG logits
        u = self.bilin_proj(h)
        pair_sym = 0.5 * (pair_inv + pair_inv.transpose(1, 2))
        lcag_in = torch.cat(
            [
                h[:, :, None, :] + h[:, None, :, :],
                (h[:, :, None, :] - h[:, None, :, :]).abs(),
                u[:, :, None, :] * u[:, None, :, :],
                pair_sym,
            ],
            dim=-1,
        )
        lcag_logits = self.lcag_head(lcag_in)
        lcag_logits = 0.5 * (lcag_logits + lcag_logits.transpose(1, 2))
        lcag_probs = F.softmax(lcag_logits.float(), dim=-1) * off_m.unsqueeze(-1)

        # Canonical 16d pure-observable LCAG + recoil-isolated 1-prong genealogy summary
        lcag_stats = extract_lcag_genealogy_stats(
            trk_mask=trk_mask,
            w_real=w_real,
            w_hf=w_hf,
            p_conv=p_conv,
            ip_sig=ip_sig,
            p_eff_gev=p_eff_gev,
            trk_kin=trk_kin,
            lcag_probs=lcag_probs,
            recoil_pt_xy_gev=recoil_pt_xy_gev,
            v_pv_mm=v_pv_mm,
            v_sv_mm=v_sv_mm,
        )

        # Explicit 1-prong isolated high-IP weak-track node summary
        deg_pv = lcag_probs[..., 1].sum(dim=-1)
        deg_wk = lcag_probs[..., 2].sum(dim=-1)
        iso_feat = torch.stack(
            [
                w_real.float(),
                w_hf.float(),
                1.0 - p_conv.float(),
                torch.log1p(ip_sig.float().clamp_min(0.0)) / 3.5,
                -cos_iso,
                1.0 / (1.0 + deg_pv),
            ],
            dim=-1,
        )
        one_prong_score = torch.sigmoid(self.one_prong_head(torch.cat([h, iso_feat], dim=-1)).squeeze(-1)) * mf
        w_1p = (one_prong_score * (w_real.float() * (1.0 - 0.7 * p_conv.float()) + 0.05) + 1e-4) * mf
        h_1prong = (h * w_1p.unsqueeze(-1)).sum(dim=1) / w_1p.sum(dim=1, keepdim=True).clamp_min(1e-3)

        w_pool = (w_real.float() * (1.0 - 0.5 * p_conv.float()) + 0.25 * deg_wk + 0.05) * mf
        h_pool = (h * w_pool.unsqueeze(-1)).sum(dim=1) / w_pool.sum(dim=1, keepdim=True).clamp_min(1.0)
        lcag_event_emb = self.summary_proj(torch.cat([h_pool, h_1prong, lcag_stats], dim=-1))

        return {
            "lcag_logits": lcag_logits,
            "lcag_probs": lcag_probs,
            "lcag_trk_emb": h,
            "lcag_stats": lcag_stats,
            "lcag_event_emb": lcag_event_emb,
            "one_prong_score": one_prong_score,
        }


class AcornRecoilLCAGSiEncoder(nn.Module):
    """100% Zero-Transformer Silicon Encoder: Acorn DML -> Zero-MHA Tracklets -> Kalman-GNC -> Recoil-LCAG."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        out_dim: int = PHASE2_Z_DIM,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.max_tracklets = int(max_tracklets)
        self.top_k_tokens = int(top_k_tokens)

        self.plane_ctx_enc = nn.Sequential(
            nn.Linear(15 * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.acorn = AcornDoubleMetricLearning(hidden_dim=96, metric_dim=24, max_points=384, dropout=dropout)

        # Tracklet input: kin(14) + morph(10) + acorn_edge(4: d01, d12, s01, s12) + acorn_cl_emb(32) = 60
        self.trk_in_proj = nn.Sequential(
            nn.Linear(TRK_KIN_DIM + TRK_MORPH_DIM + 4 + 32, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.rel_enc = ZeroMHARelationalTrackEncoder(hidden_dim=hidden_dim, edge_dim=32, n_layers=2, dropout=dropout)

        self.origin_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, SILICON_ORIGIN_CLASSES),
        )
        self.purity_head = nn.Linear(hidden_dim, 1)
        self.hf_head = nn.Linear(hidden_dim, 1)
        self.conv_head = nn.Linear(hidden_dim, 1)

        self.cov_node_proj = nn.Linear(hidden_dim, 32)
        self.cov_geo_proj = nn.Linear(PAIR_DCA_DIM, 32)
        self.cov_out = nn.Linear(32, 1)

        self.kalman_fg = HighlandKalmanFactorGraph(hidden_dim=hidden_dim, n_bp_iters=4)
        self.pv_sv_fitter = DifferentiablePVSVFitter(hidden_dim=hidden_dim, use_gnc_schedule=True)

        self.post_pv_proj = nn.Sequential(
            nn.Linear(hidden_dim + 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lcag = RecoilWeakDecayLCAG(in_dim=hidden_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, n_layers=3)

        self.event_out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4 + 16),
            nn.Linear(hidden_dim * 4 + 16, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def _encode_plane_summary(
        self,
        pix_xyz_mm: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep_mip: torch.Tensor,
        pix_valid: torch.Tensor,
        anchor_xyz_mm: torch.Tensor,
        em_core_rho: torch.Tensor,
    ) -> torch.Tensor:
        b, n = pix_plane.shape
        dev = pix_xyz_mm.device
        if n == 0:
            return self.plane_ctx_enc(torch.zeros((b, 15 * 6), dtype=torch.float32, device=dev))
        pl = pix_plane.long().clamp(0, 14)
        v = pix_valid.bool() & (pix_plane >= 0) & (pix_plane < 15)
        vf = v.float()
        e = pix_edep_mip.float().clamp(0.0, 20.0)
        dbl = (e >= PIXEL_DOUBLE_MIP_THR).float()
        dx = (pix_xyz_mm[..., 0].float() - anchor_xyz_mm[:, None, 0].float()).clamp(-150.0, 150.0) / 50.0
        dy = (pix_xyz_mm[..., 1].float() - anchor_xyz_mm[:, None, 1].float()).clamp(-150.0, 150.0) / 50.0
        r = _safe_hypot(dx, dy)
        oh = F.one_hot(pl, num_classes=15).float() * vf.unsqueeze(-1)
        cnt = oh.sum(dim=1)
        cnt_s = cnt.clamp_min(1.0)
        feats = torch.stack(
            [
                torch.log1p(cnt) / 6.0,
                torch.log1p((oh * e.unsqueeze(-1)).sum(dim=1)) / 6.0,
                (oh * dbl.unsqueeze(-1)).sum(dim=1) / cnt_s,
                (oh * r.unsqueeze(-1)).sum(dim=1) / cnt_s,
                torch.sqrt(((oh * (r * r).unsqueeze(-1)).sum(dim=1) / cnt_s).clamp_min(1e-6)),
                (oh * torch.log1p(em_core_rho.float()).unsqueeze(-1)).sum(dim=1) / cnt_s / 4.0,
            ],
            dim=-1,
        ).reshape(b, 15 * 6)
        return self.plane_ctx_enc(feats)

    @staticmethod
    def _normalize_trk_kin(trk_kin: torch.Tensor, anchor_xyz_mm: torch.Tensor, trk_mask: torch.Tensor) -> torch.Tensor:
        k = trk_kin.float()
        anc = anchor_xyz_mm.float()
        mf = trk_mask.float().unsqueeze(-1)
        return torch.stack(
            [
                (k[..., 0] - anc[:, None, 0]) / 40.0,
                (k[..., 1] - anc[:, None, 1]) / 40.0,
                (k[..., 2] - anc[:, None, 2]) / 150.0,
                k[..., 3] * 10.0,
                k[..., 4] * 10.0,
                torch.log1p(k[..., 5].clamp_min(0.0) * 1e3) / 5.0,
                torch.log1p(k[..., 6].clamp_min(0.0) * 1e3) / 5.0,
                torch.log1p(k[..., 7].clamp_min(0.0) * 1e4) / 5.0,
                torch.log1p(k[..., 8].clamp_min(0.0) * 1e4) / 5.0,
                torch.log1p(k[..., 9].clamp_min(0.0)) / 3.0,
                k[..., 10] / 40.0,
                k[..., 11] / 150.0,
                k[..., 12] / 3.0,
                k[..., 13],
            ],
            dim=-1,
        ) * mf

    @staticmethod
    def _gather_acorn_tracklet_features(
        trk_cl_idx: torch.Tensor,  # (B, M, 3) into 0..N_p-1
        trk_mask: torch.Tensor,    # (B, M)
        n_pix_total: int,
        acorn_out: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map tracklet constituent hits into Acorn directed edge distances `(B, M, 4)` + node emb `(B, M, 32)`."""
        bsz, m, _ = trk_cl_idx.shape
        dev = trk_cl_idx.device
        u_src = acorn_out["u_src"]      # (B, K_sub, 24)
        v_dst = acorn_out["v_dst"]      # (B, K_sub, 24)
        cl_e = acorn_out["cl_emb32"]    # (B, K_sub, 32)
        k_sub = int(u_src.shape[1])
        if k_sub == 0 or n_pix_total == 0:
            return (
                torch.zeros((bsz, m, 4), dtype=torch.float32, device=dev),
                torch.zeros((bsz, m, 32), dtype=cl_e.dtype, device=dev),
            )

        # Reverse lookup map: orig pixel index -> position in 0..k_sub-1 (-1 if not in Acorn subset)
        rev = torch.full((bsz, n_pix_total), -1, dtype=torch.long, device=dev)
        ar = torch.arange(k_sub, dtype=torch.long, device=dev)[None, :].expand(bsz, -1)
        sv = acorn_out["sub_valid"].bool()
        sub_idx = acorn_out["sub_idx"].clamp(0, n_pix_total - 1)
        rev.scatter_(1, sub_idx, torch.where(sv, ar, torch.full_like(ar, -1)))

        cl_safe = trk_cl_idx.clamp(0, n_pix_total - 1)
        in_range = (trk_cl_idx >= 0) & (trk_cl_idx < n_pix_total) & trk_mask.unsqueeze(-1)
        loc = torch.gather(rev, 1, cl_safe.reshape(bsz, m * 3)).view(bsz, m, 3)
        has_loc = in_range & (loc >= 0)
        loc_c = loc.clamp(0, k_sub - 1)

        d_m = u_src.shape[-1]
        u0 = torch.gather(u_src, 1, loc_c[..., 0:1].expand(-1, -1, d_m))
        v1 = torch.gather(v_dst, 1, loc_c[..., 1:2].expand(-1, -1, d_m))
        u1 = torch.gather(u_src, 1, loc_c[..., 1:2].expand(-1, -1, d_m))
        v2 = torch.gather(v_dst, 1, loc_c[..., 2:3].expand(-1, -1, d_m))

        ok01 = (has_loc[..., 0] & has_loc[..., 1]).float()
        ok12 = (has_loc[..., 1] & has_loc[..., 2]).float()
        d01 = torch.sqrt(((u0 - v1).square().sum(dim=-1) + 1e-6)) * ok01
        d12 = torch.sqrt(((u1 - v2).square().sum(dim=-1) + 1e-6)) * ok12
        s01 = torch.exp(-d01 * d01) * ok01
        s12 = torch.exp(-d12 * d12) * ok12
        edge_f = torch.stack([d01.clamp_max(5.0) / 2.0, d12.clamp_max(5.0) / 2.0, s01, s12], dim=-1)

        e0 = torch.gather(cl_e, 1, loc_c[..., 0:1].expand(-1, -1, 32)) * has_loc[..., 0:1].to(cl_e.dtype)
        e1 = torch.gather(cl_e, 1, loc_c[..., 1:2].expand(-1, -1, 32)) * has_loc[..., 1:2].to(cl_e.dtype)
        e2 = torch.gather(cl_e, 1, loc_c[..., 2:3].expand(-1, -1, 32)) * has_loc[..., 2:3].to(cl_e.dtype)
        cnt_e = has_loc.to(cl_e.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_e = (e0 + e1 + e2) / cnt_e
        return edge_f, mean_e

    def _forward_active(
        self,
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_npix: torch.Tensor,
        pix_valid: torch.Tensor,
        cal_start: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_p = pix_plane.shape
        anchor_xyz, has_si_anchor = gpu_causal_cone_pv_anchor(
            pix_xyz, pix_plane, pix_edep, pix_valid, cal_start, use_dedx=True
        )
        em_core_rho, r_mip_peeled, is_em_core = fista_em_core_peeling(
            pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz
        )
        plane_ctx = self._encode_plane_summary(pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz, em_core_rho)

        # 1. Acorn Double-Metric-Learning directed edge scorer
        acorn_out = self.acorn(
            pix_xyz, pix_plane, pix_edep, pix_npix, pix_valid, anchor_xyz, em_core_rho, r_mip_peeled
        )

        # 2. Annular GPU tracklets enriched by Acorn directed edge affinities
        tr = extract_tracklets_gpu(
            pix_xyz,
            pix_plane,
            pix_edep,
            pix_npix,
            pix_valid,
            anchor_xyz,
            em_core_rho=em_core_rho,
            r_mip_peeled=r_mip_peeled,
            max_tracklets=self.max_tracklets,
            use_dedx=True,
            use_em_peel=True,
            non_exclusive=True,
            include_2hit=True,
        )
        trk_kin = tr["trk_kin"]
        trk_morph = tr["trk_morph"]
        trk_mask = tr["trk_mask"]
        trk_cl_idx = tr["trk_cl_idx"]

        ac_edge, ac_emb = self._gather_acorn_tracklet_features(trk_cl_idx, trk_mask, n_p, acorn_out)
        kin_feat = self._normalize_trk_kin(trk_kin, anchor_xyz, trk_mask)
        trk_emb = self.trk_in_proj(
            torch.cat([kin_feat, trk_morph, ac_edge.to(kin_feat.dtype), ac_emb.to(kin_feat.dtype)], dim=-1)
        ) * trk_mask.unsqueeze(-1).float()

        pair_dca = pairwise_skew_dca_fp64(trk_kin, trk_mask)
        use_si_ckpt = self.training and torch.is_grad_enabled() and trk_emb.requires_grad
        if use_si_ckpt:
            trk_emb = grad_checkpoint(self.rel_enc, trk_emb, trk_mask, pair_dca, use_reentrant=False)
        else:
            trk_emb = self.rel_enc(trk_emb, trk_mask, pair_dca)

        pur_offset = math.log(PURITY_POS_WEIGHT)
        hf_offset = math.log(HF_POS_WEIGHT)
        w_real0 = torch.sigmoid(self.purity_head(trk_emb).squeeze(-1) - pur_offset) * trk_mask.float()

        # 3. Directed Highland-MCS Kalman Factor Graph (Zero-MHA) + GNC Pruner
        if use_si_ckpt:
            trk_kin, trk_emb, p_eff_gev = grad_checkpoint(
                self.kalman_fg, trk_kin, trk_emb, trk_mask, pair_dca, w_real0, use_reentrant=False
            )
        else:
            trk_kin, trk_emb, p_eff_gev = self.kalman_fg(trk_kin, trk_emb, trk_mask, pair_dca, w_real0)
        origin_logits = self.origin_head(trk_emb)
        purity_logit = self.purity_head(trk_emb).squeeze(-1)
        hf_logit = self.hf_head(trk_emb).squeeze(-1)
        conv_logit = self.conv_head(trk_emb).squeeze(-1)
        w_real = torch.sigmoid(purity_logit - pur_offset) * trk_mask.float()
        w_hf = torch.sigmoid(hf_logit - hf_offset) * trk_mask.float()
        p_conv = torch.sigmoid(conv_logit) * trk_mask.float()
        pair_dca = pairwise_skew_dca_fp64(trk_kin, trk_mask)

        c_u = self.cov_node_proj(trk_emb)
        pair_dca_sym = 0.5 * (pair_dca + pair_dca.transpose(1, 2))
        cov_act = F.silu(c_u[:, :, None, :] + c_u[:, None, :, :] + self.cov_geo_proj(pair_dca_sym.to(c_u.dtype)))
        pair_covertex_logit = self.cov_out(cov_act).squeeze(-1)

        # 4. Differentiable Billoir/GNC PV & SV Fitter
        vtx = self.pv_sv_fitter(
            trk_kin,
            trk_emb,
            trk_mask,
            anchor_xyz,
            has_si_anchor,
            purity_gate=w_real,
            conv_veto=p_conv,
        )

        orig_probs = F.softmax(origin_logits.float(), dim=-1)
        enrich = torch.cat(
            [
                trk_emb,
                vtx["trk_ip_feat"],
                w_real.unsqueeze(-1),
                w_hf.unsqueeze(-1),
                p_conv.unsqueeze(-1),
                torch.log1p(p_eff_gev).unsqueeze(-1) / 5.0,
            ],
            dim=-1,
        )
        trk_out_emb = self.post_pv_proj(enrich) * trk_mask.unsqueeze(-1).float()

        # 5. Select top-K purified tracks for Recoil-Referenced Zero-MHA LCAG
        k_tok = min(self.top_k_tokens, int(trk_kin.shape[1]))
        sel_score = w_real * (1.0 - 0.7 * p_conv) + 0.35 * w_hf
        sel_score = torch.where(trk_mask, sel_score + 1e-6 * trk_kin[..., 0].abs(), torch.full_like(sel_score, -1e9))
        _, topk_idx = torch.topk(sel_score, k=k_tok, dim=1, largest=True, sorted=True)

        top_mask = torch.gather(trk_mask, 1, topk_idx)
        top_emb = torch.gather(trk_out_emb, 1, topk_idx.unsqueeze(-1).expand(-1, -1, self.hidden_dim))
        top_kin = torch.gather(trk_kin, 1, topk_idx.unsqueeze(-1).expand(-1, -1, TRK_KIN_DIM))
        top_cl_idx = torch.gather(trk_cl_idx, 1, topk_idx.unsqueeze(-1).expand(-1, -1, 3))
        top_w_real = torch.gather(w_real, 1, topk_idx)
        top_w_hf = torch.gather(w_hf, 1, topk_idx)
        top_p_conv = torch.gather(p_conv, 1, topk_idx)
        top_ip_sig = torch.gather(vtx["trk_ip_sig"], 1, topk_idx)
        top_p_eff = torch.gather(p_eff_gev, 1, topk_idx)
        top_orig_probs = torch.gather(orig_probs, 1, topk_idx.unsqueeze(-1).expand(-1, -1, SILICON_ORIGIN_CLASSES))

        lcag_out = self.lcag(
            top_emb,
            top_kin,
            top_mask,
            w_real=top_w_real,
            w_hf=top_w_hf,
            p_conv=top_p_conv,
            ip_sig=top_ip_sig,
            p_eff_gev=top_p_eff,
            orig_probs=top_orig_probs,
            recoil_pt_xy_gev=recoil_pt_xy_gev,
            v_pv_mm=vtx["v_pv_mm"],
            v_sv_mm=vtx["v_sv_mm"],
        )

        # Event-level silicon readout
        mf_all = trk_mask.float()
        w_ev = (w_real * (1.0 - 0.5 * p_conv) + 0.05) * mf_all
        pool_mean = (trk_out_emb * w_ev.unsqueeze(-1)).sum(dim=1) / w_ev.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_disp = (w_hf * torch.sigmoid(vtx["trk_ip_sig"] - 1.5) + 0.02) * mf_all
        pool_hf = (trk_out_emb * w_disp.unsqueeze(-1)).sum(dim=1) / w_disp.sum(dim=1, keepdim=True).clamp_min(1.0)

        sv_l3d = torch.sqrt((vtx["sv_disp_mm"].float().square().sum(dim=-1)) + 1e-6)
        n_trk = mf_all.sum(dim=1)
        em_core_frac = is_em_core.float().sum(dim=1) / pix_valid.float().sum(dim=1).clamp_min(1.0)
        topo_vec = torch.stack(
            [
                torch.log1p(n_trk) / 5.0,
                torch.log1p(w_real.sum(dim=1)) / 4.0,
                torch.log1p((w_real * w_hf).sum(dim=1)) / 3.0,
                torch.log1p(p_conv.sum(dim=1)) / 4.0,
                torch.log1p(((vtx["trk_ip_sig"] >= 2.5).float() * w_real).sum(dim=1)) / 3.0,
                torch.log1p(torch.where(trk_mask, vtx["trk_ip_sig"], torch.zeros_like(vtx["trk_ip_sig"])).amax(dim=1)) / 4.0,
                torch.log1p(sv_l3d) / 4.0,
                torch.asinh(vtx["sv_disp_mm"][:, 2] / 5.0) / 3.0,
                torch.log1p(vtx["delta_chi2_2v"].squeeze(-1)) / 4.0,
                has_si_anchor,
                em_core_frac,
                (orig_probs[..., 1] * mf_all).sum(dim=1) / n_trk.clamp_min(1.0),
                (orig_probs[..., 2] * mf_all).sum(dim=1) / n_trk.clamp_min(1.0),
                (orig_probs[..., 3] * mf_all).sum(dim=1) / n_trk.clamp_min(1.0),
                (orig_probs[..., 0] * mf_all).sum(dim=1) / n_trk.clamp_min(1.0),
                torch.log1p(vtx["scale_pv_mm"][:, 0] + vtx["scale_pv_mm"][:, 1]) / 4.0,
            ],
            dim=-1,
        )
        z_si = self.event_out_proj(torch.cat([pool_mean, pool_hf, plane_ctx, lcag_out["lcag_event_emb"], topo_vec], dim=-1))

        return {
            "embed": z_si,
            "has_si_anchor": has_si_anchor,
            "v_pv_mm": vtx["v_pv_mm"],
            "scale_pv_mm": vtx["scale_pv_mm"],
            "v_sv_mm": vtx["v_sv_mm"],
            "trk_cl_idx": trk_cl_idx,
            "trk_mask": trk_mask,
            "trk_origin_logits": origin_logits,
            "trk_purity_logit": purity_logit,
            "trk_hf_logit": hf_logit,
            "trk_conv_logit": conv_logit,
            "pair_covertex_logit": pair_covertex_logit,
            "trk_d0_mm": vtx["trk_d0_mm"],
            "trk_sigma_ip_mm": vtx["trk_sigma_ip_mm"],
            "w_real": w_real,
            "w_hf": w_hf,
            "p_conv": p_conv,
            "top_trk_cl_idx": top_cl_idx,
            "top_trk_mask": top_mask,
            "lcag_logits": lcag_out["lcag_logits"],
            "lcag_stats": lcag_out["lcag_stats"],
            "acorn_sub_idx": acorn_out["sub_idx"],
            "acorn_sub_valid": acorn_out["sub_valid"],
            "acorn_sub_plane": acorn_out["sub_plane"],
            "acorn_sub_xyz_mm": acorn_out["sub_xyz_mm"],
            "acorn_u_src": acorn_out["u_src"],
            "acorn_v_dst": acorn_out["v_dst"],
        }

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        recoil_pt_xy_gev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        pix_xyz = batch["pix_xyz_mm"]
        pix_plane = batch["pix_plane"]
        bsz, n_p = pix_plane.shape
        dev = pix_xyz.device
        pix_edep = batch.get("pix_edep_mip", torch.ones((bsz, n_p), dtype=torch.float32, device=dev))
        pix_npix = batch.get("pix_n_pix", torch.ones((bsz, n_p), dtype=torch.float32, device=dev))
        mask_key = "pix_valid" if "pix_valid" in batch else "pix_mask"
        pix_valid = batch[mask_key].bool()
        cal_start = (
            batch["cal_start_xyz_mm"]
            if "cal_start_xyz_mm" in batch
            else batch.get("v_anchor_mm", torch.zeros((bsz, 3), dtype=torch.float32, device=dev))
        )

        # Bitwise-identical active-silicon compaction (cuts ScintOnly compute/VRAM >2x!)
        active_si = pix_valid.sum(dim=1) >= 2
        if not active_si.any():
            return {
                "embed": torch.zeros((bsz, self.out_dim), dtype=torch.float32, device=dev),
                "has_si_anchor": torch.zeros((bsz,), dtype=torch.float32, device=dev),
                "v_pv_mm": cal_start.float().clone(),
                "scale_pv_mm": torch.full((bsz, 3), 25.0, dtype=torch.float32, device=dev),
                "v_sv_mm": cal_start.float().clone(),
                "trk_cl_idx": torch.full((bsz, self.max_tracklets, 3), -1, dtype=torch.long, device=dev),
                "trk_mask": torch.zeros((bsz, self.max_tracklets), dtype=torch.bool, device=dev),
                "trk_origin_logits": torch.zeros((bsz, self.max_tracklets, SILICON_ORIGIN_CLASSES), dtype=torch.float32, device=dev),
                "trk_purity_logit": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "trk_hf_logit": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "trk_conv_logit": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "pair_covertex_logit": torch.zeros((bsz, self.max_tracklets, self.max_tracklets), dtype=torch.float32, device=dev),
                "trk_d0_mm": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "trk_sigma_ip_mm": torch.ones((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "w_real": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "w_hf": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "p_conv": torch.zeros((bsz, self.max_tracklets), dtype=torch.float32, device=dev),
                "top_trk_cl_idx": torch.full((bsz, self.top_k_tokens, 3), -1, dtype=torch.long, device=dev),
                "top_trk_mask": torch.zeros((bsz, self.top_k_tokens), dtype=torch.bool, device=dev),
                "lcag_logits": torch.zeros((bsz, self.top_k_tokens, self.top_k_tokens, LCAG_CLASSES), dtype=torch.float32, device=dev),
                "lcag_stats": torch.zeros((bsz, PHASE2_LCAG_STATS_DIM), dtype=torch.float32, device=dev),
                "acorn_sub_idx": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                "acorn_sub_valid": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
                "acorn_sub_plane": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                "acorn_sub_xyz_mm": torch.zeros((bsz, 0, 3), dtype=torch.float32, device=dev),
                "acorn_u_src": torch.zeros((bsz, 0, 24), dtype=torch.float32, device=dev),
                "acorn_v_dst": torch.zeros((bsz, 0, 24), dtype=torch.float32, device=dev),
            }

        if not active_si.all():
            idx_act = torch.nonzero(active_si, as_tuple=False).squeeze(-1)
            sub_out = self._forward_active(
                pix_xyz.index_select(0, idx_act),
                pix_plane.index_select(0, idx_act),
                pix_edep.index_select(0, idx_act),
                pix_npix.index_select(0, idx_act),
                pix_valid.index_select(0, idx_act),
                cal_start.index_select(0, idx_act),
                recoil_pt_xy_gev.index_select(0, idx_act),
            )
            full_out: dict[str, torch.Tensor] = {}
            for k_o, v_o in sub_out.items():
                shp = (bsz,) + tuple(v_o.shape[1:])
                if k_o in ("trk_cl_idx", "top_trk_cl_idx"):
                    buf = torch.full(shp, -1, dtype=v_o.dtype, device=dev)
                elif k_o in ("v_pv_mm", "v_sv_mm"):
                    buf = cal_start.to(v_o.dtype).clone()
                elif k_o == "scale_pv_mm":
                    buf = torch.full(shp, 25.0, dtype=v_o.dtype, device=dev)
                elif k_o == "trk_sigma_ip_mm":
                    buf = torch.ones(shp, dtype=v_o.dtype, device=dev)
                else:
                    buf = torch.zeros(shp, dtype=v_o.dtype, device=dev)
                buf.index_copy_(0, idx_act, v_o)
                full_out[k_o] = buf
            return full_out

        return self._forward_active(pix_xyz, pix_plane, pix_edep, pix_npix, pix_valid, cal_start, recoil_pt_xy_gev)


# ---------------------------------------------------------------------------
# 4. Zero-Transformer Cross-Modal Gated Fusion
# ---------------------------------------------------------------------------


class GatedResidualMultimodalFusion(nn.Module):
    """100% Zero-Transformer Cross-Modal Bilinear Gating + Pre-LN SwiGLU Residual Fusion (`-> 256d`)."""

    def __init__(
        self,
        *,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        lcag_dim: int = PHASE2_LCAG_STATS_DIM,
        nomad_dim: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.cal_from_si = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, z_dim))
        self.si_from_cal = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, z_dim))
        self.cal_from_spec = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, z_dim))
        self.gate_c_si = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.gate_s_cal = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.gate_c_sp = nn.Parameter(torch.full((1, z_dim), 0.10))

        in_tot = z_dim * 3 + route_dim + lcag_dim + nomad_dim
        self.stem = nn.Sequential(
            nn.LayerNorm(in_tot),
            nn.Linear(in_tot, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim, z_dim),
        )
        self.blocks = nn.ModuleList([
            _PreLNGatedSwiGLU(z_dim, hidden_dim=int(z_dim * 1.5), gate_init=0.08, dropout=dropout)
            for _ in range(2)
        ])
        self.out_norm = nn.LayerNorm(z_dim)

    def forward(
        self,
        z_cal: torch.Tensor,
        z_si: torch.Tensor,
        z_spec: torch.Tensor,
        o_route: torch.Tensor,
        lcag_stats: torch.Tensor,
        nomad_feat: torch.Tensor,
    ) -> torch.Tensor:
        c_mod = z_cal + self.gate_c_si * (z_cal * torch.tanh(self.cal_from_si(z_si))) + self.gate_c_sp * (
            z_cal * torch.tanh(self.cal_from_spec(z_spec))
        )
        s_mod = z_si + self.gate_s_cal * (z_si * torch.tanh(self.si_from_cal(z_cal)))
        h = self.stem(torch.cat([c_mod, s_mod, z_spec, o_route, lcag_stats, nomad_feat], dim=-1))
        for blk in self.blocks:
            h = blk(h)
        return F.silu(self.out_norm(h))


# ---------------------------------------------------------------------------
# 5. Full Phase 2 EC-2 Model (`PinpointSpConvLCANet`)
# ---------------------------------------------------------------------------


class PinpointSpConvLCANet(Phase2ModelInterface):
    """Phase 2 `EC-2`: `Pinpoint-SpConvLCA` (100% Zero-Transformer SpConv/NuGraph2 + Acorn DML + Recoil-LCAG)."""

    def __init__(
        self,
        *,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        use_pretrained_e1: bool = True,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
    ) -> None:
        super().__init__(scheme_id="EC-2", z_dim=z_dim)
        self.route_dim = int(route_dim)
        self.min_scale_mm = float(min_scale_mm)
        self.use_pretrained_e1 = bool(use_pretrained_e1)
        self.e1_ckpt_resolved: str | None = None

        if self.use_pretrained_e1:
            e1_cal, _, p_ckpt = load_pretrained_e1_cal_encoder(seed=seed, ckpt_path=cal_ckpt_path)
            self.e1_ckpt_resolved = str(p_ckpt)
        else:
            e1_cal = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-E"), load_geometry_p0())

        self.cal_encoder = SpConvNuGraph2CalEncoder(
            e1_cal=e1_cal,
            plane_ch=40,
            nexus_dim=128,
            out_dim=z_dim,
            dropout=dropout,
        )
        self.si_encoder = AcornRecoilLCAGSiEncoder(
            hidden_dim=128,
            out_dim=z_dim,
            max_tracklets=96,
            top_k_tokens=20,
            dropout=dropout,
        )
        self.spec_encoder = SpectrometerInBoreEncoder(d_model=128, out_dim=z_dim, dropout=dropout)
        self.fusion = GatedResidualMultimodalFusion(
            z_dim=z_dim,
            route_dim=route_dim,
            lcag_dim=PHASE2_LCAG_STATS_DIM,
            nomad_dim=8,
            dropout=dropout,
        )

        # Decoupled Head A + Unweighted Front30_obs Aux Head
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_LCAG_STATS_DIM + route_dim),
            nn.Linear(z_dim * 2 + PHASE2_LCAG_STATS_DIM + route_dim, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.proj_logits7 = nn.Linear(z_dim, 7)
        self.proj_proc5 = nn.Linear(z_dim, 5)
        self.proj_charm = nn.Linear(z_dim, 1)

        self.f30_cls_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_LCAG_STATS_DIM),
            nn.Linear(z_dim * 2 + PHASE2_LCAG_STATS_DIM, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, 7),
        )

        # Decoupled Silicon-anchored (Interm150_obs) vs ScintOnly_obs PV heads + SV head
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
            nn.Linear(128, 4),
        )
        for ph, init_b in ((self.pv_head_si, -3.0), (self.pv_head_scint, 2.0)):
            nn.init.normal_(ph[-1].weight, mean=0.0, std=0.005)
            nn.init.constant_(ph[-1].bias, 0.0)
            with torch.no_grad():
                ph[-1].bias[3:] = init_b
        nn.init.normal_(self.sv_head[-1].weight, mean=0.0, std=0.005)
        nn.init.constant_(self.sv_head[-1].bias, 0.0)

        # Enforce zero-Transformer architectural invariant at construction time
        for m in self.modules():
            if isinstance(m, nn.MultiheadAttention):
                raise RuntimeError("EC-2 (Pinpoint-SpConvLCA) strictly prohibits nn.MultiheadAttention!")

    def cal_coadapt_parameters(self) -> list[nn.Parameter]:
        if not self.use_pretrained_e1:
            return []
        return [p for p in self.cal_encoder.e1_cal.parameters()]

    def set_cal_coadapt_frozen(self, frozen: bool) -> None:
        if not self.use_pretrained_e1:
            return
        for p in self.cal_encoder.e1_cal.parameters():
            p.requires_grad_(not frozen)
        self.cal_encoder.e1_cal.eval() if frozen else self.cal_encoder.e1_cal.train()

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {
            "cal_encoder": [],
            "si_encoder": [],
            "spec_encoder": [],
            "fusion": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(hs in name for hs in EC2_HEAD_SUBSTRINGS):
                continue
            if name.startswith("cal_encoder."):
                groups["cal_encoder"].append(p)
            elif name.startswith("si_encoder."):
                groups["si_encoder"].append(p)
            elif name.startswith("spec_encoder."):
                groups["spec_encoder"].append(p)
            else:
                groups["fusion"].append(p)
        return {k: v for k, v in groups.items() if len(v) > 0}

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
        has_f30 = (
            batch["has_front30_obs"].bool()
            if "has_front30_obs" in batch
            else (o_route[:, 0] > 0.5)
        )
        has_si = (
            batch["has_si_obs"].float()
            if "has_si_obs" in batch
            else has_f30.float()
        )

        # 1. Calorimeter (E1-E + Pre-LN SpConv NuGraph2 Stereo Nexus) -> provides p_T_had recoil!
        cal_out = self.cal_encoder(batch)
        z_cal = cal_out["embed"]
        recoil_pt_xy = cal_out["pt_had_gev"]

        # 2. Silicon (Acorn DML + Zero-MHA Kalman-GNC + Recoil-Referenced LCAG)
        si_out = self.si_encoder(batch, recoil_pt_xy_gev=recoil_pt_xy)
        z_si = si_out["embed"]
        lcag_stats = si_out["lcag_stats"]

        # 3. Spectrometer
        spec_out = self.spec_encoder(batch)
        z_spec = spec_out["embed"]

        # 4. Zero-Transformer Cross-Modal Gated Fusion
        z_fuse = self.fusion(
            z_cal=z_cal,
            z_si=z_si,
            z_spec=z_spec,
            o_route=o_route,
            lcag_stats=lcag_stats,
            nomad_feat=cal_out["nomad_feat"].float(),
        )

        # 5. Head A + Front30_obs Aux Head
        h_cls = self.cls_stem(torch.cat([z_fuse, z_si, lcag_stats, o_route], dim=-1))
        logits7 = self.proj_logits7(h_cls).float()
        proc5_logits = self.proj_proc5(h_cls).float()
        charm_logit = self.proj_charm(h_cls).float().squeeze(-1)
        f30_logits7 = self.f30_cls_head(torch.cat([z_si, z_fuse, lcag_stats], dim=-1)).float()

        # 6. Regime-appropriate PV/SV (Billoir/GNC on Front30_obs, pv_head_si on Interm150, pv_head_scint on ScintOnly)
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
        v_pv_head = v_anchor + torch.where(
            si_m,
            15.0 * torch.tanh(pv_si_raw[:, :3] / 15.0),
            pv_sc_raw[:, :3] * 15.0,
        )
        sc_head = self.min_scale_mm + F.softplus(torch.where(si_m, pv_si_raw[:, 3:6], pv_sc_raw[:, 3:6]))

        use_si_billoir = (has_f30 & (si_out["has_si_anchor"] > 0.5))[:, None]
        v_pv_mm = torch.where(use_si_billoir, si_out["v_pv_mm"].float(), v_pv_head)
        base_scale_pv_mm = torch.where(
            use_si_billoir,
            si_out["scale_pv_mm"].float().clamp_min(self.min_scale_mm),
            sc_head,
        )

        sv_raw = self.sv_head(torch.cat([z_si, z_fuse, o_route], dim=-1)).float()
        v_sv_mm = torch.where(
            use_si_billoir,
            si_out["v_sv_mm"].float(),
            v_pv_mm + 20.0 * torch.tanh(sv_raw[:, :3] / 20.0),
        )
        sv_logit = sv_raw[:, 3]

        out: dict[str, torch.Tensor] = {
            "logits7": logits7,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "f30_logits7": f30_logits7,
            "v_pv_mm": v_pv_mm,
            "base_scale_pv_mm": base_scale_pv_mm,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "z_fuse": z_fuse,
            "z_cal": z_cal,
            "z_si": z_si,
            "z_spec": z_spec,
            "lcag_stats": lcag_stats,
            # Calorimeter E1-E aux keys
            "cal_e_hat_grid": cal_out["e_hat_grid"],
            "cal_e_hat_sum_mev": cal_out["e_hat_sum_mev"],
            "cal_sat_mask_grid": cal_out["sat_mask_grid"],
            "cal_e_cal_sum_gev": cal_out["e_cal_sum_gev"],
            "cal_kin_vec_pred": cal_out["kin_vec_pred"],
            "cal_cov_pt_gev2": cal_out["cov_pt_gev2"],
            "cal_cos_philH": cal_out["cos_philH"],
            "cal_pt_had_gev": cal_out["pt_had_gev"],
            # Silicon + Acorn + LCAG aux keys
            "si_has_si_anchor": si_out["has_si_anchor"],
            "si_v_pv_mm": si_out["v_pv_mm"],
            "si_scale_pv_mm": si_out["scale_pv_mm"],
            "si_v_sv_mm": si_out["v_sv_mm"],
            "si_trk_cl_idx": si_out["trk_cl_idx"],
            "si_trk_mask": si_out["trk_mask"],
            "si_trk_origin_logits": si_out["trk_origin_logits"],
            "si_trk_purity_logit": si_out["trk_purity_logit"],
            "si_trk_hf_logit": si_out["trk_hf_logit"],
            "si_trk_conv_logit": si_out["trk_conv_logit"],
            "si_pair_covertex_logit": si_out["pair_covertex_logit"],
            "si_trk_d0_mm": si_out["trk_d0_mm"],
            "si_trk_sigma_ip_mm": si_out["trk_sigma_ip_mm"],
            "si_w_real": si_out["w_real"],
            "si_w_hf": si_out["w_hf"],
            "si_p_conv": si_out["p_conv"],
            "si_top_trk_cl_idx": si_out["top_trk_cl_idx"],
            "si_top_trk_mask": si_out["top_trk_mask"],
            "si_lcag_logits": si_out["lcag_logits"],
            "acorn_sub_idx": si_out["acorn_sub_idx"],
            "acorn_sub_valid": si_out["acorn_sub_valid"],
            "acorn_sub_plane": si_out["acorn_sub_plane"],
            "acorn_sub_xyz_mm": si_out["acorn_sub_xyz_mm"],
            "acorn_u_src": si_out["acorn_u_src"],
            "acorn_v_dst": si_out["acorn_v_dst"],
        }
        return self.finalize_phase2_outputs(out, batch)

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Training-only EC-2 auxiliary losses: `e1_desat`, `e1_kin`, `e2_acorn_dml`, `e2_track`, `e2_lcag_focal`."""
        aux: dict[str, torch.Tensor] = {}
        w_key = "bal_ht_weight" if "bal_ht_weight" in batch else ("ht_weight" if "ht_weight" in batch else None)
        w = batch[w_key].float().clamp_min(1e-6) if w_key is not None else None

        # 1. Calorimeter E1-E desaturation & kinematics co-adaptation losses
        if ("true_bar_edep_grid" in batch or "bar_true_edep_mev" in batch or "true_bar_edep_mev_sum" in batch):
            l_desat = compute_dampe_desat_loss(out, batch, sample_weight=w)
            if l_desat.requires_grad:
                aux["e1_desat"] = l_desat
        if any(k in batch for k in ("true_p_vis_x_gev", "true_p_vis_gev")):
            l_kin = compute_kinematic_nomad_loss(out, batch, sample_weight=w, enable_eh_loss=True)
            if l_kin.requires_grad:
                aux["e1_kin"] = l_kin

        # 2. Acorn Double-Metric-Learning contrastive margin loss
        if "pix_dom_tid" in batch and "acorn_u_src" in out and out["acorn_u_src"].shape[1] >= 2:
            l_acorn = compute_acorn_dml_loss(
                {
                    "sub_idx": out["acorn_sub_idx"],
                    "sub_valid": out["acorn_sub_valid"],
                    "sub_plane": out["acorn_sub_plane"],
                    "sub_xyz_mm": out["acorn_sub_xyz_mm"],
                    "u_src": out["acorn_u_src"],
                    "v_dst": out["acorn_v_dst"],
                },
                batch,
                margin=1.0,
            )
            if l_acorn.requires_grad:
                aux["e2_acorn_dml"] = l_acorn

        # 3. Silicon tracker origin/purity/HF/conv/co-vertex/IP-pull/SV loss (PV handled by common harness)
        if "vertex_xyz_mm" in batch and "si_trk_cl_idx" in out:
            si_view = {
                "v_pv_mm": out["si_v_pv_mm"],
                "scale_pv_mm": out["si_scale_pv_mm"],
                "v_sv_mm": out["si_v_sv_mm"],
                "has_si_anchor": out["si_has_si_anchor"],
                "trk_cl_idx": out["si_trk_cl_idx"],
                "trk_mask": out["si_trk_mask"],
                "trk_origin_logits": out["si_trk_origin_logits"],
                "trk_purity_logit": out["si_trk_purity_logit"],
                "trk_hf_logit": out["si_trk_hf_logit"],
                "trk_conv_logit": out["si_trk_conv_logit"],
                "pair_covertex_logit": out["si_pair_covertex_logit"],
                "trk_d0_mm": out["si_trk_d0_mm"],
                "trk_sigma_ip_mm": out["si_trk_sigma_ip_mm"],
            }
            l_trk, _ = compute_silicon_tracker_loss(
                si_view,
                batch,
                mode="e2e_kalman_gnc",
                sample_weight=None,
                include_pv_loss=False,
            )
            if l_trk.requires_grad:
                aux["e2_track"] = 1.6 * l_trk

        # 4. Delta D4 Focal (gamma=2) + Menon pair-prior logit-adjusted symmetric LCAG loss
        if "si_lcag_logits" in out and "pix_dom_tid" in batch and "pix_origin" in batch:
            l_lcag, _ = compute_focal_menon_lcag_loss(
                out["si_lcag_logits"],
                out["si_top_trk_cl_idx"],
                out["si_top_trk_mask"],
                batch,
                gamma_focal=2.0,
            )
            if l_lcag.requires_grad:
                aux["e2_lcag_focal"] = l_lcag

        return aux


def build_ec2_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    use_pretrained_e1: bool = True,
    dropout: float = 0.10,
) -> PinpointSpConvLCANet:
    """Canonical factory for Phase 2 `EC-2` (`Pinpoint-SpConvLCA`)."""
    return PinpointSpConvLCANet(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        use_pretrained_e1=use_pretrained_e1,
        dropout=dropout,
    )


__all__ = [
    "AcornDoubleMetricLearning",
    "AcornRecoilLCAGSiEncoder",
    "EC2_HEAD_SUBSTRINGS",
    "GatedResidualMultimodalFusion",
    "PinpointSpConvLCANet",
    "RecoilWeakDecayLCAG",
    "SpConvNuGraph2CalEncoder",
    "ZeroMHARelationalTrackEncoder",
    "build_ec2_model",
    "compute_acorn_dml_loss",
]
