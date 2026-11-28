"""Phase 2 EC-3 (`Pinpoint-CondenseHGP-Res`): Hungarian-Free Object Condensation (`GravNet/OC`)
+ QK-Normalized Fractional `HGPflow` + Raw Residual Highway (`30%` channel dropout).

Strict Engineering & Physics Contract (Stage 333 Blueprint Section 3.1 & Delta D1):
  1. **Unconditional Pivot from Killed `MaskFormer` (`Delta D1`)**:
     - ZERO Hungarian matching, ZERO unnormalized dot-product mask inner products!
  2. **Silicon (`GravNetObjectCondensationSiEncoder`)**:
     - Top-`512` annular cluster selection + full 15-plane DPI-safe context.
     - 3-layer Pre-LN small-init-gate (`<= 0.10`) `GravNet` backbone (`k=16` dynamic gravitational
       kNN in bounded latent space -> zero dot-product explosion).
     - Exact Kieseler **Object Condensation (`arXiv:2002.03605`)** predicting condensation score
       `beta_i in (0, 1)` and latent cluster coordinates `x_cond_i in R^4`, trained with 100%
       GPU-vectorized exact attractive + repulsive potential loss + coward/noise `beta` loss +
       5-class hit origin/HF/conversion supervision.
     - Dynamic local-`beta`-maxima NMS prong condensation (`M_oc = 24`) -> RBF soft assignment ->
       differentiable WLS 3D track rays -> Billoir/GNC PV/SV fitter (`DifferentiablePVSVFitter`).
  3. **Calorimeter (`QKNormHGPFlowCalEncoder`)**:
     - Warm-starts audited Phase-1 `E1-E` `CalorimeterDesat3DEncoder` (`2`-ep freeze -> `0.15x` LR
       co-adaptation, Delta D5).
     - Deconvolves top-`192` desaturated active bars (`e_hat_grid`) into `K = 16` EM/hadronic flow
       candidates via 3 rounds of **QK-Normalized Fractional `HGPflow` (`arXiv:2410.23236`)**:
         `I_ma = softmax_a(cap_15(tau * <Norm(LN(h_m) W_K), Norm(LN(q_a) W_Q)>))` (`sum_a I_ma == 1`,
       exact fractional energy conservation, `|logit| <= 15.0` exposed via `last_max_abs_logit`).
  4. **Raw Residual Highway (`30%` Channel Dropout During Training)**:
     - Fuses `K=16` HGPflow candidates + `M=24` OC prongs + spectrometer tokens via QK-Normalized
       cross-modal fusion -> `z_pf (256d)`.
     - Combines `z_pf` with Raw Residual Highway `z_raw (256d)` undergoing `30%` channel dropout
       during training so `z_hybrid` cannot ignore `z_pf`, plus diagnostic `logits7_raw_only` head
       to verify `z_hybrid > z_raw_only`.
  5. **Strict Blinding & Anti-Collapse**:
     - `Gate-A atol=0.0`, single-event i.i.d. (`<= 1e-5`), complete `head_substrings` exclusion in
       `shared_branch_groups()`, `/10.0 mm` SV loss scaling, `~8.2M` params, `<= 7.5 GiB` VRAM at `bs=96`.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    compute_dampe_desat_loss,
    compute_kinematic_nomad_loss,
    e1_rung_cal_config,
)
from analysis.flavour.gen5.geometry_p0 import (
    PIXEL_DOUBLE_MIP_THR,
    load_geometry_p0,
)
from analysis.flavour.gen5.losses_and_health import menon_logit_adjusted_ce
from analysis.flavour.gen5.phase1_multimodal_3d import SpectrometerInBoreEncoder
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_LCAG_STATS_DIM,
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    Phase2ModelInterface,
    QKNormMultiheadAttention,
    STANDARD_HEAD_SUBSTRINGS,
    extract_lcag_genealogy_stats,
    load_pretrained_e1_cal_encoder,
)
from analysis.flavour.gen5.silicon_tracker import (
    DEFAULT_ORIGIN_CLASS_WEIGHTS,
    P0_PIXEL_X0,
    SILICON_ORIGIN_CLASSES,
    TRK_KIN_DIM,
    TRK_MORPH_DIM,
    DifferentiablePVSVFitter,
    _safe_hypot,
    fista_em_core_peeling,
    gpu_causal_cone_pv_anchor,
    highland_mcs_theta_torch,
)


EC3_HEAD_SUBSTRINGS: tuple[str, ...] = STANDARD_HEAD_SUBSTRINGS + (
    "beta_head.",
    "cond_coord_head.",
    "condensation_head.",
    "hgp_inc_head.",
    "hgp_cand_head.",
    "hgp_q_proj.",
    "hgp_k_proj.",
    "hgp_logit_scale",
    "raw_aux_logits7.",
    "alpha_head.",
    "kappa_em_mod.",
    "kappa_had_mod.",
    "nomad_fuse.",
    "nomad_tok_proj.",
)


# ---------------------------------------------------------------------------
# 1. Pre-LN Gated Building Blocks (Zero Unnormalized Residuals / Dot Products)
# ---------------------------------------------------------------------------


class _PreLNGatedSwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, *, gate_init: float = 0.08, dropout: float = 0.08) -> None:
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


class _QKNormTransformerBlock(nn.Module):
    """Pre-LN QK-Normalized Self-Attention (`<= 15.0`) + small-init residual gates (`<= 0.10`)."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        *,
        dropout: float = 0.10,
        gate_init: float = 0.08,
        max_logit_scale: float = 15.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = QKNormMultiheadAttention(
            d_model,
            n_heads=n_heads,
            dropout=dropout,
            max_logit_scale=min(max_logit_scale, 15.0),
        )
        self.res_gate1 = nn.Parameter(torch.full((1, 1, d_model), float(min(gate_init, 0.10))))
        self.ffn = _PreLNGatedSwiGLU(d_model, hidden_dim=d_model * 2, gate_init=gate_init, dropout=dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
        x = x + self.res_gate1 * h
        x = self.ffn(x)
        return x


# ---------------------------------------------------------------------------
# 2. Silicon: Hungarian-Free GravNet / Object Condensation (`arXiv:2002.03605`)
# ---------------------------------------------------------------------------


class _PreLNGatedGravNetBlock(nn.Module):
    """Pre-LN small-init-gate `GravNet` dynamic kNN layer (`k = 16`, bounded latent coords)."""

    def __init__(
        self,
        dim: int = 160,
        *,
        space_dim: int = 4,
        prop_dim: int = 64,
        k_nn: int = 16,
        gate_init: float = 0.08,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.space_dim = int(space_dim)
        self.prop_dim = int(prop_dim)
        self.k_nn = int(k_nn)

        self.norm = nn.LayerNorm(dim)
        self.space_proj = nn.Linear(dim, space_dim)
        self.feat_proj = nn.Linear(dim, prop_dim)
        self.out_mlp = nn.Sequential(
            nn.LayerNorm(dim + prop_dim * 2),
            nn.Linear(dim + prop_dim * 2, dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )
        self.res_gate = nn.Parameter(torch.full((1, 1, dim), float(min(gate_init, 0.10))))
        self.ffn = _PreLNGatedSwiGLU(dim, hidden_dim=dim * 2, gate_init=gate_init, dropout=dropout)

    def forward(self, x: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        if n == 0:
            return x
        k = min(self.k_nn, n)
        vf = valid.to(x.dtype)
        hn = self.norm(x)
        # Bounded latent GravNet spatial coordinates -> smooth Gaussian potential
        s = 4.0 * torch.tanh(self.space_proj(hn).float() / 4.0)  # (B, N, S)
        f_prop = self.feat_proj(hn) * vf.unsqueeze(-1)           # (B, N, P)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            # Exact elementwise 4D squared distance: 0.0 ULP batch-size drift (i.i.d.) & 0/0 NaN-free!
            d2 = torch.zeros((b, n, n), dtype=torch.float32, device=x.device)
            for dim_i in range(self.space_dim):
                si = s[..., dim_i]
                diff = si[:, :, None] - si[:, None, :]
                d2 = d2 + diff * diff
            # Mask invalid keys to large distance so only valid neighbors enter top-k
            d2_masked = d2.masked_fill(~valid[:, None, :], 1e6)
            top_d2, top_idx = torch.topk(d2_masked, k=k, dim=-1, largest=False)  # (B, N, k)
            nb_valid = torch.gather(valid[:, None, :].expand(-1, n, -1), 2, top_idx)
            w_grav = torch.exp(-10.0 * top_d2.clamp_max(5.0)) * nb_valid.float()  # (B, N, k)

        # Gather neighbor propagation features: (B, N, k, P)
        flat_idx = top_idx.reshape(b, n * k)
        nb_f = torch.gather(f_prop, 1, flat_idx.unsqueeze(-1).expand(-1, -1, self.prop_dim)).view(b, n, k, self.prop_dim)
        w_t = w_grav.to(nb_f.dtype).unsqueeze(-1)
        wf = nb_f * w_t
        agg_mean = wf.sum(dim=2) / w_t.sum(dim=2).clamp_min(1e-4)
        agg_max = wf.amax(dim=2)

        upd = self.out_mlp(torch.cat([hn, agg_mean, agg_max], dim=-1))
        x = (x + self.res_gate * upd) * vf.unsqueeze(-1)
        x = self.ffn(x) * vf.unsqueeze(-1)
        return x


class GravNetObjectCondensationSiEncoder(nn.Module):
    """Hungarian-free Object Condensation (`GravNet/OC`) over top-512 annular clusters + Billoir/GNC PV.

    Predicts per-cluster condensation score `beta_i in (0, 1)` and latent coordinates
    `x_cond_i in R^4`, dynamically condenses local-`beta`-maxima into `M_oc = 24` 3D prongs
    via bounded RBF assignment + differentiable WLS 3D ray fitting, then runs Billoir/GNC PV/SV.
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 160,
        out_dim: int = PHASE2_Z_DIM,
        max_points: int = 512,
        n_cond_prongs: int = 24,
        n_gravnet_layers: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.max_points = int(max_points)
        self.n_cond_prongs = int(n_cond_prongs)

        # DPI-safe 15-plane global context reading ALL <= 4,096 clusters
        self.plane_ctx_enc = nn.Sequential(
            nn.Linear(15 * 6, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Per-cluster input encoder (14 pure-observable features)
        self.hit_embed = nn.Sequential(
            nn.Linear(14, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gravnet_layers = nn.ModuleList([
            _PreLNGatedGravNetBlock(hidden_dim, space_dim=4, prop_dim=64, k_nn=16, gate_init=0.08, dropout=dropout)
            for _ in range(int(n_gravnet_layers))
        ])
        self.hit_norm = nn.LayerNorm(hidden_dim)

        # Dedicated Object Condensation heads (excluded from shared-trunk gradient cap!)
        self.beta_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.cond_coord_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        self.origin_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, SILICON_ORIGIN_CLASSES),
        )
        self.hf_head = nn.Linear(hidden_dim, 1)
        self.conv_head = nn.Linear(hidden_dim, 1)

        # Condensed prong representation + Billoir/GNC PV/SV fitter
        self.prong_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim + TRK_KIN_DIM + TRK_MORPH_DIM + 4),
            nn.Linear(hidden_dim + TRK_KIN_DIM + TRK_MORPH_DIM + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pv_sv_fitter = DifferentiablePVSVFitter(hidden_dim=hidden_dim, use_gnc_schedule=True)
        self.post_pv_tok = nn.Sequential(
            nn.LayerNorm(hidden_dim + 8),
            nn.Linear(hidden_dim + 8, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.event_out_proj = nn.Sequential(
            nn.LayerNorm(out_dim * 2 + hidden_dim + PHASE2_LCAG_STATS_DIM + 10),
            nn.Linear(out_dim * 2 + hidden_dim + PHASE2_LCAG_STATS_DIM + 10, out_dim),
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

    def _select_top512_annular(
        self,
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_valid: torch.Tensor,
        anchor_xyz: torch.Tensor,
        r_mip_peeled: torch.Tensor,
    ) -> torch.Tensor:
        """Deterministic single-event i.i.d. two-zone annular cluster quota (up to `max_points = 512`)."""
        b, n = pix_plane.shape
        dev = pix_xyz.device
        k_sub = min(n, self.max_points)
        ax = anchor_xyz[:, None, 0].float()
        ay = anchor_xyz[:, None, 1].float()
        r_ax = _safe_hypot(pix_xyz[..., 0].float() - ax, pix_xyz[..., 1].float() - ay)
        is_f30_pl = (pix_plane <= 5).float()
        is_clean_mip = ((pix_edep.float() >= 0.45) & (pix_edep.float() < PIXEL_DOUBLE_MIP_THR)).float()

        # Zone 1 (40%): innermost Front30/core hits; Zone 2 (60%): isolated peeled-MIP annular hits
        k_core = min(int(round(0.40 * k_sub)), k_sub)
        k_iso = k_sub - k_core
        core_score = r_ax - 150.0 * is_f30_pl + 1e-5 * pix_xyz[..., 0].float().abs()
        core_score = torch.where(pix_valid.bool(), core_score, torch.full_like(core_score, 1e9))
        v1, idx1 = torch.topk(core_score, k=k_core, dim=1, largest=False, sorted=True)
        if k_iso > 0:
            taken = torch.zeros((b, n), dtype=torch.bool, device=dev)
            taken.scatter_(1, idx1, v1 < 1e8)
            rem = pix_valid.bool() & (~taken)
            iso_score = -150.0 * is_f30_pl - 20.0 * r_mip_peeled.float() * is_clean_mip + 0.35 * r_ax + 1e-5 * pix_xyz[..., 0].float().abs()
            iso_score = torch.where(rem, iso_score, torch.full_like(iso_score, 1e9))
            _, idx2 = torch.topk(iso_score, k=k_iso, dim=1, largest=False, sorted=True)
            return torch.cat([idx1, idx2], dim=1)
        return idx1

    def _condense_local_maxima_prongs(
        self,
        h_hit: torch.Tensor,          # (B, K, D)
        beta: torch.Tensor,           # (B, K) in (0, 1)
        x_cond: torch.Tensor,         # (B, K, 4)
        s_xyz: torch.Tensor,          # (B, K, 3)
        s_e: torch.Tensor,            # (B, K)
        s_np: torch.Tensor,           # (B, K)
        s_rho: torch.Tensor,          # (B, K)
        s_rmip: torch.Tensor,         # (B, K)
        sv: torch.Tensor,             # (B, K) bool
        sub_idx: torch.Tensor,        # (B, K) long
        hit_orig_probs: torch.Tensor, # (B, K, 5)
        hit_w_hf: torch.Tensor,       # (B, K)
        hit_p_conv: torch.Tensor,     # (B, K)
        anchor_xyz: torch.Tensor,     # (B, 3)
    ) -> dict[str, torch.Tensor]:
        """Dynamic local-beta-maxima NMS condensation -> RBF soft weights -> differentiable WLS 3D rays."""
        b, k_sub, d = h_hit.shape
        dev = h_hit.device
        m_oc = min(self.n_cond_prongs, max(k_sub, 1))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            bf = beta.float() * sv.float()
            xc = x_cond.float()
            # Deterministic tiny tie-break for strict NMS ordering
            ar = torch.arange(k_sub, dtype=torch.float32, device=dev)[None, :]
            b_tie = bf + 1e-6 * (1.0 - ar / float(max(k_sub, 1)))

            # Scale-invariant smooth local-beta-maxima NMS in R^4 (zero exp(-N) underflow & zero hard-step flips!)
            d2_nms = torch.zeros((b, k_sub, k_sub), dtype=torch.float32, device=dev)
            for dim_i in range(4):
                xci = xc[..., dim_i]
                diff = xci[:, :, None] - xci[:, None, :]
                d2_nms = d2_nms + diff * diff
            nb_w = torch.exp(-d2_nms / (2.0 * 0.45 * 0.45)) * sv[:, None, :].float()
            eye_k = torch.eye(k_sub, dtype=torch.bool, device=dev)[None, :, :]
            nb_w = nb_w.masked_fill(eye_k, 0.0)
            higher_prob = torch.sigmoid(15.0 * (bf[:, None, :] - bf[:, :, None])) * nb_w
            # Exact fraction in [0, 1] of nearby neighbors with strictly higher beta (100% underflow-free!)
            higher_frac = higher_prob.sum(dim=-1) / (nb_w.sum(dim=-1) + 1.0)
            local_max_factor = (1.0 - higher_frac).clamp(0.05, 1.0)
            seed_rank = torch.where(sv, bf * local_max_factor, torch.full_like(bf, -1e4))
            _, seed_loc = torch.topk(seed_rank, k=m_oc, dim=1, largest=True, sorted=True)  # (B, M)
            seed_valid = torch.gather(sv, 1, seed_loc)
            seed_beta = torch.gather(bf, 1, seed_loc)
            seed_xc = torch.gather(xc, 1, seed_loc.unsqueeze(-1).expand(-1, -1, 4))        # (B, M, 4)

            # Bounded RBF soft cluster-to-prong assignment (ZERO dot-product explosion!)
            d2_mk = ((seed_xc[:, :, None, :] - xc[:, None, :, :]) ** 2).sum(dim=-1)         # (B, M, K)
            rbf_logits = (-d2_mk / (2.0 * 0.45 * 0.45)).clamp(-20.0, 0.0)
            rbf_logits = rbf_logits.masked_fill(~seed_valid[:, :, None], -20.0)
            # Soft assignment across active seeds modulated by radial cutoff exp(-d^2 / (2*0.75^2))
            p_assign = F.softmax(rbf_logits, dim=1) * torch.exp(-d2_mk / (2.0 * 0.75 * 0.75))
            w_m = p_assign * sv[:, None, :].float() * seed_valid[:, :, None].float()       # (B, M, K)
            w_sum = w_m.sum(dim=-1).clamp_min(1e-4)

            # Differentiable WLS 3D track ray extraction in FP32
            xs = s_xyz[:, None, :, 0].float()
            ys = s_xyz[:, None, :, 1].float()
            zs = s_xyz[:, None, :, 2].float()
            xm = (w_m * xs).sum(dim=-1) / w_sum
            ym = (w_m * ys).sum(dim=-1) / w_sum
            zm = (w_m * zs).sum(dim=-1) / w_sum
            dz = zs - zm[:, :, None]
            szz = (w_m * dz * dz).sum(dim=-1).clamp_min(25.0)
            tx = ((w_m * dz * (xs - xm[:, :, None])).sum(dim=-1) / szz).clamp(-0.30, 0.30)
            ty = ((w_m * dz * (ys - ym[:, :, None])).sum(dim=-1) / szz).clamp(-0.30, 0.30)

            z_span = (2.0 * torch.sqrt((szz / w_sum).clamp_min(1.0))).clamp(15.0, 240.0)
            z0 = zm - 0.5 * z_span
            x0 = xm + tx * (z0 - zm)
            y0 = ym + ty * (z0 - zm)
            rx = xs - (xm[:, :, None] + tx[:, :, None] * dz)
            ry = ys - (ym[:, :, None] + ty[:, :, None] * dz)
            chi2 = ((w_m * (rx * rx + ry * ry)).sum(dim=-1) / w_sum).clamp(0.0, 25.0)

            dx0_q = (z_span / 30.0 * 2.85).clamp(0.5, 45.0)
            th_q = highland_mcs_theta_torch(dx0_q, p_gev=8.0)
            sxx = (4e-4 + (0.6 * th_q * (0.5 * z_span).clamp_max(40.0)).square()).clamp(4e-5, 25.0)
            syy = sxx.clone()
            stx = (1e-4 / (z_span * z_span) + th_q.square()).clamp(1e-7, 0.25)
            sty = stx.clone()

            e_mean = (w_m * s_e[:, None, :].float()).sum(dim=-1) / w_sum
            dbl_frac = (w_m * (s_e[:, None, :] >= PIXEL_DOUBLE_MIP_THR).float()).sum(dim=-1) / w_sum
            rho_mean = (w_m * s_rho[:, None, :].float()).sum(dim=-1) / w_sum
            rmip_mean = (w_m * s_rmip[:, None, :].float()).sum(dim=-1) / w_sum
            np_mean = (w_m * s_np[:, None, :].float()).sum(dim=-1) / w_sum

            trk_mask = seed_valid & (w_sum > 0.08)
            trk_kin = torch.stack(
                [
                    x0, y0, z0, tx, ty,
                    sxx, syy, stx, sty,
                    chi2, dx0_q, z_span,
                    torch.log1p(e_mean),
                    (dbl_frac >= 0.35).float(),
                ],
                dim=-1,
            ) * trk_mask.unsqueeze(-1).float()

            trk_morph = torch.stack(
                [
                    (w_sum >= 2.0).float(),
                    (z0 > -1800.0).float(),
                    torch.log1p(np_mean) / 4.0,
                    torch.log1p(e_mean) / 3.0,
                    dbl_frac,
                    torch.zeros_like(x0),
                    torch.zeros_like(x0),
                    torch.log1p(rho_mean) / 4.0,
                    rmip_mean,
                    seed_beta,
                ],
                dim=-1,
            ) * trk_mask.unsqueeze(-1).float()

            # Aggregate hit embeddings and hit origin/HF/conv probabilities per condensed prong
            w_norm = w_m / w_sum.unsqueeze(-1)
            prong_h = torch.einsum("bmk,bkd->bmd", w_norm, h_hit.float())
            prong_orig_probs = torch.einsum("bmk,bkc->bmc", w_norm, hit_orig_probs.float())
            prong_w_hf = (w_norm * hit_w_hf[:, None, :].float()).sum(dim=-1) * trk_mask.float()
            prong_p_conv = (w_norm * hit_p_conv[:, None, :].float()).sum(dim=-1) * trk_mask.float()
            prong_w_real = seed_beta * trk_mask.float()

            # Relative normalized kinematic features for prong embedding enrichment
            anc = anchor_xyz.float()
            kin_rel = torch.stack(
                [
                    (x0 - anc[:, None, 0]) / 40.0,
                    (y0 - anc[:, None, 1]) / 40.0,
                    (z0 - anc[:, None, 2]) / 150.0,
                    tx * 10.0, ty * 10.0,
                    torch.log1p(sxx * 1e3) / 5.0, torch.log1p(syy * 1e3) / 5.0,
                    torch.log1p(stx * 1e4) / 5.0, torch.log1p(sty * 1e4) / 5.0,
                    torch.log1p(chi2) / 3.0, dx0_q / 40.0, z_span / 150.0,
                    torch.log1p(e_mean) / 3.0, (dbl_frac >= 0.35).float(),
                ],
                dim=-1,
            ) * trk_mask.unsqueeze(-1).float()

            # Map top-3 highest-weight condensed clusters back to original cluster indices (for purity audit!)
            k3 = min(3, k_sub)
            _, top3_loc = torch.topk(w_m, k=k3, dim=-1, largest=True)
            trk_cl_idx = torch.full((b, m_oc, 3), -1, dtype=torch.long, device=dev)
            g_orig = torch.gather(sub_idx[:, None, :].expand(-1, m_oc, -1), 2, top3_loc)
            g_v = torch.gather(sv[:, None, :].expand(-1, m_oc, -1), 2, top3_loc)
            trk_cl_idx[:, :, :k3] = torch.where(g_v & trk_mask.unsqueeze(-1), g_orig, torch.full_like(g_orig, -1))

        prong_in = torch.cat(
            [
                prong_h,
                kin_rel,
                trk_morph,
                prong_w_real.unsqueeze(-1),
                prong_w_hf.unsqueeze(-1),
                prong_p_conv.unsqueeze(-1),
                torch.log1p(w_sum).unsqueeze(-1) / 3.0,
            ],
            dim=-1,
        )
        prong_emb = self.prong_proj(prong_in) * trk_mask.unsqueeze(-1).float()
        return {
            "trk_kin": trk_kin,
            "trk_morph": trk_morph,
            "trk_emb": prong_emb,
            "trk_mask": trk_mask,
            "trk_cl_idx": trk_cl_idx,
            "w_real": prong_w_real,
            "w_hf": prong_w_hf,
            "p_conv": prong_p_conv,
            "orig_probs": prong_orig_probs,
        }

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
        dev = pix_xyz.device
        anchor_xyz, has_si_anchor = gpu_causal_cone_pv_anchor(
            pix_xyz, pix_plane, pix_edep, pix_valid, cal_start, use_dedx=True
        )
        em_core_rho, r_mip_peeled, _ = fista_em_core_peeling(
            pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz
        )
        plane_ctx = self._encode_plane_summary(pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz, em_core_rho)

        # Select top-512 annular clusters
        sub_idx = self._select_top512_annular(pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz, r_mip_peeled)
        sv = torch.gather(pix_valid.bool(), 1, sub_idx)
        s_xyz = torch.gather(pix_xyz.float(), 1, sub_idx.unsqueeze(-1).expand(-1, -1, 3))
        s_pl = torch.gather(pix_plane.long(), 1, sub_idx).clamp(0, 14)
        s_e = torch.gather(pix_edep.float().clamp(0.0, 20.0), 1, sub_idx)
        s_np = torch.gather(pix_npix.float().clamp(1.0, 64.0), 1, sub_idx)
        s_rho = torch.gather(em_core_rho.float(), 1, sub_idx)
        s_rmip = torch.gather(r_mip_peeled.float(), 1, sub_idx)

        ax, ay, az = anchor_xyz[:, None, 0].float(), anchor_xyz[:, None, 1].float(), anchor_xyz[:, None, 2].float()
        x0_lut = torch.tensor(P0_PIXEL_X0, dtype=torch.float32, device=dev)
        s_x0 = x0_lut[s_pl]
        dz_anc = (s_xyz[..., 2] - az + 15.0).clamp(5.0, 1500.0)
        u_proj = ((s_xyz[..., 0] - ax) / dz_anc).clamp(-1.5, 1.5)
        v_proj = ((s_xyz[..., 1] - ay) / dz_anc).clamp(-1.5, 1.5)
        r_ax = _safe_hypot(s_xyz[..., 0] - ax, s_xyz[..., 1] - ay)

        hit_feat = torch.stack(
            [
                u_proj,
                v_proj,
                (s_xyz[..., 0] - ax) / 50.0,
                (s_xyz[..., 1] - ay) / 50.0,
                (s_xyz[..., 2] - az) / 200.0,
                s_x0 / 160.0,
                s_pl.float() / 14.0,
                torch.log1p(s_e),
                (s_e >= 0.45).float(),
                (s_e >= PIXEL_DOUBLE_MIP_THR).float(),
                torch.log1p(s_np) / 4.0,
                torch.log1p(s_rho) / 4.0,
                s_rmip,
                (r_ax / 50.0).clamp(0.0, 5.0),
            ],
            dim=-1,
        ) * sv.unsqueeze(-1).float()

        h_hit = self.hit_embed(hit_feat) * sv.unsqueeze(-1).float()
        for g_blk in self.gravnet_layers:
            h_hit = g_blk(h_hit, sv)
        h_hit = self.hit_norm(h_hit) * sv.unsqueeze(-1).to(h_hit.dtype)

        # Object Condensation outputs in FP32
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf_32 = h_hit.float()
            beta = torch.sigmoid(self.beta_head(hf_32).squeeze(-1)).clamp(1e-4, 1.0 - 1e-4) * sv.float()
            x_cond = 4.0 * torch.tanh(self.cond_coord_head(hf_32) / 4.0) * sv.unsqueeze(-1).float()
            hit_origin_logits = self.origin_head(hf_32)
            hit_hf_logit = self.hf_head(hf_32).squeeze(-1)
            hit_conv_logit = self.conv_head(hf_32).squeeze(-1)
            hit_orig_probs = F.softmax(hit_origin_logits, dim=-1)
            hit_w_hf = torch.sigmoid(hit_hf_logit) * sv.float()
            hit_p_conv = torch.sigmoid(hit_conv_logit) * sv.float()

        # Dynamic local-beta-maxima condensation -> WLS 3D prongs
        cond = self._condense_local_maxima_prongs(
            h_hit=h_hit,
            beta=beta,
            x_cond=x_cond,
            s_xyz=s_xyz,
            s_e=s_e,
            s_np=s_np,
            s_rho=s_rho,
            s_rmip=s_rmip,
            sv=sv,
            sub_idx=sub_idx,
            hit_orig_probs=hit_orig_probs,
            hit_w_hf=hit_w_hf,
            hit_p_conv=hit_p_conv,
            anchor_xyz=anchor_xyz,
        )

        # Billoir / GNC PV & SV Fitter in anchor-centered coordinates (eliminates FP32 z ~ -2950 mm cancellation!)
        trk_kin_loc = cond["trk_kin"].clone()
        trk_kin_loc[..., 0:3] = (cond["trk_kin"][..., 0:3] - anchor_xyz[:, None, :]) * cond["trk_mask"].unsqueeze(-1).float()
        vtx_loc = self.pv_sv_fitter(
            trk_kin_loc,
            cond["trk_emb"],
            cond["trk_mask"],
            torch.zeros_like(anchor_xyz),
            has_si_anchor,
            purity_gate=cond["w_real"],
            conv_veto=cond["p_conv"],
        )
        vtx = dict(vtx_loc)
        vtx["v_pv_mm"] = vtx_loc["v_pv_mm"] + anchor_xyz
        vtx["v_sv_mm"] = vtx_loc["v_sv_mm"] + anchor_xyz

        p_eff_est = torch.full_like(cond["w_real"], 10.0)
        lcag_stats = extract_lcag_genealogy_stats(
            trk_mask=cond["trk_mask"],
            w_real=cond["w_real"],
            w_hf=cond["w_hf"],
            p_conv=cond["p_conv"],
            ip_sig=vtx["trk_ip_sig"],
            p_eff_gev=p_eff_est,
            trk_kin=cond["trk_kin"],
            lcag_probs=None,
            recoil_pt_xy_gev=recoil_pt_xy_gev,
            v_pv_mm=vtx["v_pv_mm"],
            v_sv_mm=vtx["v_sv_mm"],
        )

        enrich = torch.cat(
            [
                cond["trk_emb"],
                vtx["trk_ip_feat"],
                cond["w_real"].unsqueeze(-1),
                cond["w_hf"].unsqueeze(-1),
                cond["p_conv"].unsqueeze(-1),
                torch.log1p(vtx["trk_ip_sig"].clamp_min(0.0)).unsqueeze(-1) / 3.5,
            ],
            dim=-1,
        )
        prong_tokens = self.post_pv_tok(enrich) * cond["trk_mask"].unsqueeze(-1).float()

        # Event-level silicon embedding (z_si) + raw plane context
        mf = cond["trk_mask"].float()
        w_ev = (cond["w_real"] * (1.0 - 0.5 * cond["p_conv"]) + 0.05) * mf
        pool_mean = (prong_tokens * w_ev.unsqueeze(-1)).sum(dim=1) / w_ev.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_hf_p = (cond["w_hf"] * torch.sigmoid(vtx["trk_ip_sig"] - 1.5) + 0.02) * mf
        pool_hf = (prong_tokens * w_hf_p.unsqueeze(-1)).sum(dim=1) / w_hf_p.sum(dim=1, keepdim=True).clamp_min(1.0)
        sv_l3d = torch.sqrt((vtx["sv_disp_mm"].float().square().sum(dim=-1)) + 1e-6)
        extra_oc = torch.stack(
            [
                torch.log1p(mf.sum(dim=1)) / 3.5,
                torch.log1p(beta.sum(dim=1)) / 4.0,
                beta.amax(dim=1),
                torch.log1p(sv_l3d) / 4.0,
                torch.asinh(vtx["sv_disp_mm"][:, 2] / 5.0) / 3.0,
                torch.log1p(vtx["delta_chi2_2v"].squeeze(-1)) / 4.0,
                has_si_anchor,
                (hit_orig_probs[..., 1] * sv.float()).sum(dim=1) / sv.float().sum(dim=1).clamp_min(1.0),
                (hit_orig_probs[..., 2] * sv.float()).sum(dim=1) / sv.float().sum(dim=1).clamp_min(1.0),
                torch.log1p(vtx["scale_pv_mm"][:, 0] + vtx["scale_pv_mm"][:, 1]) / 4.0,
            ],
            dim=-1,
        )
        z_si = self.event_out_proj(torch.cat([pool_mean, pool_hf, plane_ctx, lcag_stats, extra_oc], dim=-1))

        # Pad prong tokens cleanly to fixed n_cond_prongs when n_p < n_cond_prongs
        m_cur = int(prong_tokens.shape[1])
        if m_cur < self.n_cond_prongs:
            pad_m = self.n_cond_prongs - m_cur
            prong_tokens = F.pad(prong_tokens, (0, 0, 0, pad_m))
            prong_mask = F.pad(cond["trk_mask"], (0, pad_m), value=False)
            trk_cl_idx = F.pad(cond["trk_cl_idx"], (0, 0, 0, pad_m), value=-1)
        else:
            prong_mask = cond["trk_mask"]
            trk_cl_idx = cond["trk_cl_idx"]

        return {
            "embed": z_si,
            "plane_ctx": plane_ctx,
            "prong_tokens": prong_tokens,
            "prong_mask": prong_mask,
            "has_si_anchor": has_si_anchor,
            "v_pv_mm": vtx["v_pv_mm"],
            "scale_pv_mm": vtx["scale_pv_mm"],
            "v_sv_mm": vtx["v_sv_mm"],
            "lcag_stats": lcag_stats,
            "oc_sub_idx": sub_idx,
            "oc_sub_valid": sv,
            "oc_beta": beta,
            "oc_x_cond": x_cond,
            "oc_hit_origin_logits": hit_origin_logits,
            "oc_hit_hf_logit": hit_hf_logit,
            "oc_hit_conv_logit": hit_conv_logit,
            "oc_trk_cl_idx": trk_cl_idx,
            "oc_trk_mask": prong_mask,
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

        active_si = pix_valid.sum(dim=1) >= 2
        if not active_si.any():
            return {
                "embed": torch.zeros((bsz, self.out_dim), dtype=torch.float32, device=dev),
                "plane_ctx": torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev),
                "prong_tokens": torch.zeros((bsz, self.n_cond_prongs, self.out_dim), dtype=torch.float32, device=dev),
                "prong_mask": torch.zeros((bsz, self.n_cond_prongs), dtype=torch.bool, device=dev),
                "has_si_anchor": torch.zeros((bsz,), dtype=torch.float32, device=dev),
                "v_pv_mm": cal_start.float().clone(),
                "scale_pv_mm": torch.full((bsz, 3), 25.0, dtype=torch.float32, device=dev),
                "v_sv_mm": cal_start.float().clone(),
                "lcag_stats": torch.zeros((bsz, PHASE2_LCAG_STATS_DIM), dtype=torch.float32, device=dev),
                "oc_sub_idx": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
                "oc_sub_valid": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
                "oc_beta": torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
                "oc_x_cond": torch.zeros((bsz, 0, 4), dtype=torch.float32, device=dev),
                "oc_hit_origin_logits": torch.zeros((bsz, 0, SILICON_ORIGIN_CLASSES), dtype=torch.float32, device=dev),
                "oc_hit_hf_logit": torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
                "oc_hit_conv_logit": torch.zeros((bsz, 0), dtype=torch.float32, device=dev),
                "oc_trk_cl_idx": torch.full((bsz, self.n_cond_prongs, 3), -1, dtype=torch.long, device=dev),
                "oc_trk_mask": torch.zeros((bsz, self.n_cond_prongs), dtype=torch.bool, device=dev),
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
                if k_o == "oc_trk_cl_idx":
                    buf = torch.full(shp, -1, dtype=v_o.dtype, device=dev)
                elif k_o in ("v_pv_mm", "v_sv_mm"):
                    buf = cal_start.to(v_o.dtype).clone()
                elif k_o == "scale_pv_mm":
                    buf = torch.full(shp, 25.0, dtype=v_o.dtype, device=dev)
                else:
                    buf = torch.zeros(shp, dtype=v_o.dtype, device=dev)
                buf.index_copy_(0, idx_act, v_o)
                full_out[k_o] = buf
            return full_out

        return self._forward_active(pix_xyz, pix_plane, pix_edep, pix_npix, pix_valid, cal_start, recoil_pt_xy_gev)


def compute_object_condensation_loss(
    oc_out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    q_min: float = 0.10,
    q_max: float = 16.0,
    s_b: float = 0.50,
    max_rep_centers: int = 24,
) -> tuple[torch.Tensor, dict[str, float]]:
    """100% GPU-vectorized Kieseler Object Condensation potential + origin/HF/conv loss (`arXiv:2002.03605`).

    STRICTLY training-only (never called inside `forward()`). Zero Hungarian matching, zero CPU loops.
    """
    beta = oc_out["oc_beta"]
    x_cond = oc_out["oc_x_cond"]
    dev = beta.device
    zero = (beta.sum() + x_cond.sum()) * 0.0
    if ("pix_dom_tid" not in batch) or ("pix_origin" not in batch) or (beta.shape[1] < 2):
        return zero, {"loss_oc_att": 0.0, "loss_oc_rep": 0.0, "loss_oc_beta": 0.0}

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        b, k_sub = beta.shape
        sub_idx = oc_out["oc_sub_idx"]
        sv = oc_out["oc_sub_valid"].bool()
        s_tid = torch.gather(batch["pix_dom_tid"].to(dev, dtype=torch.long), 1, sub_idx)
        s_ori = torch.gather(batch["pix_origin"].to(dev, dtype=torch.long), 1, sub_idx).clamp(0, SILICON_ORIGIN_CLASSES - 1)
        s_edep = torch.gather(batch["pix_edep_mip"].to(dev, dtype=torch.float32), 1, sub_idx)

        bf = beta.float().clamp(1e-4, 1.0 - 1e-4)
        xc = x_cond.float()
        # Object Condensation charge q_i = arctanh^2(beta_i) + q_min (bounded <= q_max for stability)
        q = (torch.atanh(bf.clamp(1e-4, 0.995)).square() + float(q_min)).clamp_max(float(q_max)) * sv.float()

        # Pairwise same-truth-particle incidence matrix (B, K, K)
        same_tid = (s_tid[:, :, None] == s_tid[:, None, :]) & (s_tid[:, :, None] > 0) & sv[:, :, None] & sv[:, None, :]
        cnt_i = same_tid.sum(dim=-1)  # (B, K)
        is_obj_hit = sv & (s_tid > 0) & (cnt_i >= 2)

        # Unique condensation point alpha(t) = argmax_{i in t} beta_i per particle
        ar = torch.arange(k_sub, dtype=torch.float32, device=dev)[None, :]
        b_tie = bf + 1e-6 * (1.0 - ar / float(max(k_sub, 1)))
        beta_in_same = torch.where(same_tid, b_tie[:, None, :], torch.full((b, k_sub, k_sub), -1.0, device=dev))
        alpha_idx = beta_in_same.argmax(dim=-1)  # (B, K)
        is_alpha = is_obj_hit & (alpha_idx == torch.arange(k_sub, device=dev)[None, :])

        has_ev_obj = is_alpha.any(dim=1)
        l_att = zero
        l_rep = zero
        l_beta = zero
        if has_ev_obj.any():
            n_obj = is_alpha.float().sum(dim=1).clamp_min(1.0)  # (B,)

            # 1. Exact Attractive Potential V_att: pulls all hits i in t toward x_cond[alpha(t)]
            x_alpha_for_i = torch.gather(xc, 1, alpha_idx.unsqueeze(-1).expand(-1, -1, 4))
            q_alpha_for_i = torch.gather(q, 1, alpha_idx)
            d2_att = (xc - x_alpha_for_i).square().sum(dim=-1)  # (B, K)
            w_att = is_obj_hit.float() / cnt_i.float().clamp_min(1.0)
            v_att_ev = (w_att * q * q_alpha_for_i * d2_att).sum(dim=1) / n_obj
            l_att = v_att_ev[has_ev_obj].mean()

            # 2. Exact Repulsive Potential V_rep: pushes hits i not in t outside radius 1.0 of alpha(t)
            k_rep = min(int(max_rep_centers), k_sub)
            # Prioritize weak-decay (ori in {1,2}) and PV (ori == 0) condensation centers
            is_wk_a = (s_ori == 1) | (s_ori == 2)
            a_prio = torch.where(
                is_alpha,
                cnt_i.float() + 20.0 * is_wk_a.float() + 5.0 * (s_ori == 0).float(),
                torch.full_like(bf, -1e4),
            )
            a_val, a_loc = torch.topk(a_prio, k=k_rep, dim=1, largest=True)
            a_valid = a_val > 0.0                                                               # (B, K_rep)
            x_a = torch.gather(xc, 1, a_loc.unsqueeze(-1).expand(-1, -1, 4))                    # (B, K_rep, 4)
            q_a = torch.gather(q, 1, a_loc)                                                     # (B, K_rep)
            tid_a = torch.gather(s_tid, 1, a_loc)                                               # (B, K_rep)

            dist_ik = torch.sqrt(((xc[:, :, None, :] - x_a[:, None, :, :]).square().sum(dim=-1)) + 1e-6)  # (B, K, K_rep)
            not_same = sv[:, :, None] & a_valid[:, None, :] & (s_tid[:, :, None] != tid_a[:, None, :])
            hinge = F.relu(1.0 - dist_ik) * not_same.float()
            rep_per_k = (q[:, :, None] * q_a[:, None, :] * hinge).sum(dim=1) / not_same.float().sum(dim=1).clamp_min(1.0)
            v_rep_ev = (rep_per_k * a_valid.float()).sum(dim=1) / a_valid.float().sum(dim=1).clamp_min(1.0)
            l_rep = v_rep_ev[has_ev_obj].mean()

            # 3. Coward + Noise beta loss
            l_coward_ev = ((1.0 - bf) * is_alpha.float()).sum(dim=1) / n_obj
            is_bg = sv & (~is_obj_hit)
            bg_cnt = is_bg.float().sum(dim=1).clamp_min(1.0)
            l_noise_ev = (bf * is_bg.float()).sum(dim=1) / bg_cnt
            non_peak = is_obj_hit & (~is_alpha)
            l_nonpeak_ev = (bf * non_peak.float()).sum(dim=1) / non_peak.float().sum(dim=1).clamp_min(1.0)
            l_beta = (l_coward_ev + float(s_b) * l_noise_ev + 0.15 * l_nonpeak_ev)[has_ev_obj].mean()

        # 4. Per-hit 5-class origin CE, HF BCE, conversion veto BCE on all valid hits
        l_ori = zero
        l_hf = zero
        l_conv = zero
        if sv.any():
            cls_w = torch.tensor(DEFAULT_ORIGIN_CLASS_WEIGHTS, dtype=torch.float32, device=dev)
            l_ori = F.cross_entropy(oc_out["oc_hit_origin_logits"].float()[sv], s_ori[sv], weight=cls_w)
            y_hf = ((s_ori == 1) | (s_ori == 2)).float()
            l_hf = F.binary_cross_entropy_with_logits(
                oc_out["oc_hit_hf_logit"].float()[sv],
                y_hf[sv],
                pos_weight=torch.tensor(4.0, device=dev),
            )
            y_conv = ((s_ori == 3) | ((s_ori == 4) & (s_edep >= PIXEL_DOUBLE_MIP_THR))).float()
            l_conv = F.binary_cross_entropy_with_logits(oc_out["oc_hit_conv_logit"].float()[sv], y_conv[sv])

        total = 0.35 * l_att + 0.35 * l_rep + 0.50 * l_beta + 1.00 * l_ori + 0.45 * l_hf + 0.30 * l_conv
        return total, {
            "loss_oc_att": float(l_att.detach().item()),
            "loss_oc_rep": float(l_rep.detach().item()),
            "loss_oc_beta": float(l_beta.detach().item()),
            "loss_oc_ori": float(l_ori.detach().item()),
        }


# ---------------------------------------------------------------------------
# 3. Calorimeter: QK-Normalized Fractional `HGPflow` (`arXiv:2410.23236`)
# ---------------------------------------------------------------------------


class _QKNormHGPFlowRound(nn.Module):
    """One bipartite Bar <-> Hyperedge Fractional `HGPflow` deconvolution round (`|logit| <= 15.0`)."""

    def __init__(
        self,
        d_pf: int = 192,
        *,
        n_heads: int = 6,
        dropout: float = 0.08,
        max_logit_scale: float = 15.0,
    ) -> None:
        super().__init__()
        self.d_pf = int(d_pf)
        self.max_logit_scale = float(min(max_logit_scale, 15.0))

        # QK-Normalized incidence projections
        self.hgp_k_norm = nn.LayerNorm(d_pf)
        self.hgp_q_norm = nn.LayerNorm(d_pf)
        self.hgp_k_proj = nn.Linear(d_pf, d_pf, bias=False)
        self.hgp_q_proj = nn.Linear(d_pf, d_pf, bias=False)
        self.hgp_logit_scale = nn.Parameter(torch.tensor(math.log(6.0), dtype=torch.float32))
        self.last_max_abs_logit: float = 0.0

        # Hyperedge update + QK-Norm candidate self-attention
        self.cand_upd = nn.Sequential(
            nn.LayerNorm(d_pf * 2 + 6),
            nn.Linear(d_pf * 2 + 6, d_pf),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_pf, d_pf),
        )
        self.cand_res_gate = nn.Parameter(torch.full((1, 1, d_pf), 0.08))
        self.cand_sa = _QKNormTransformerBlock(d_pf, n_heads=n_heads, dropout=dropout, gate_init=0.08, max_logit_scale=max_logit_scale)

        # Hyperedge -> Bar feedback
        self.bar_upd = nn.Sequential(
            nn.LayerNorm(d_pf * 2),
            nn.Linear(d_pf * 2, d_pf),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_pf, d_pf),
        )
        self.bar_res_gate = nn.Parameter(torch.full((1, 1, d_pf), 0.08))

    def forward(
        self,
        h_bar: torch.Tensor,      # (B, M, D)
        bar_valid: torch.Tensor,  # (B, M) bool
        bar_e_mev: torch.Tensor,  # (B, M) MeV
        bar_xyz: torch.Tensor,    # (B, M, 3) normalized coords
        bar_em: torch.Tensor,     # (B, M) alpha_em
        q_cand: torch.Tensor,     # (B, K, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = h_bar.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            k_unit = F.normalize(self.hgp_k_proj(self.hgp_k_norm(h_bar.float())), p=2.0, dim=-1, eps=1e-6)
            q_unit = F.normalize(self.hgp_q_proj(self.hgp_q_norm(q_cand.float())), p=2.0, dim=-1, eps=1e-6)
            scale = self.hgp_logit_scale.float().exp().clamp(0.5, self.max_logit_scale)
            raw_l = torch.einsum("bmd,bkd->bmk", k_unit, q_unit) * scale
            cap = self.max_logit_scale
            inc_logits = cap * torch.tanh(raw_l / cap)
            self.last_max_abs_logit = float(inc_logits.detach().abs().max().item()) if inc_logits.numel() > 0 else 0.0
            # Exact fractional incidence matrix I_{ma}: sum_a I_{ma} == 1 for every active bar!
            inc = F.softmax(inc_logits, dim=-1) * bar_valid.float().unsqueeze(-1)  # (B, M, K)

            # Energy-conserving hyperedge aggregation
            w_me = inc * bar_e_mev.float().clamp_min(0.0).unsqueeze(-1)            # (B, M, K) MeV
            e_cand = w_me.sum(dim=1)                                               # (B, K) MeV
            e_tot = bar_e_mev.float().clamp_min(0.0).sum(dim=1, keepdim=True).clamp_min(1e-4)
            w_norm = w_me / e_cand.unsqueeze(1).clamp_min(1e-4)                    # (B, M, K)
            h_agg = torch.einsum("bmk,bmd->bkd", w_norm, h_bar.float())
            xyz_cand = torch.einsum("bmk,bmc->bkc", w_norm, bar_xyz.float())       # (B, K, 3)
            em_cand = (w_norm * bar_em.float().unsqueeze(-1)).sum(dim=1)           # (B, K)
            frac_e = (e_cand / e_tot).clamp(0.0, 1.0)                              # (B, K)
            cand_phys = torch.cat(
                [
                    torch.log1p(e_cand).unsqueeze(-1) / 10.0,
                    frac_e.unsqueeze(-1),
                    em_cand.unsqueeze(-1),
                    xyz_cand,
                ],
                dim=-1,
            )  # (B, K, 6)

        q_cand = q_cand + self.cand_res_gate * self.cand_upd(
            torch.cat([q_cand, h_agg.to(q_cand.dtype), cand_phys.to(q_cand.dtype)], dim=-1)
        )
        q_cand = self.cand_sa(q_cand, key_padding_mask=None)

        # Hyperedge -> Bar fractional feedback
        fb_bar = torch.einsum("bmk,bkd->bmd", inc.to(q_cand.dtype), q_cand)
        h_bar = (h_bar + self.bar_res_gate * self.bar_upd(torch.cat([h_bar, fb_bar], dim=-1))) * bar_valid.unsqueeze(-1).to(h_bar.dtype)
        return h_bar, q_cand, inc, h_agg.to(q_cand.dtype)


class QKNormHGPFlowCalEncoder(nn.Module):
    """QK-Normalized Fractional `HGPflow` Calorimeter Deconvolver (`K = 16` EM/hadronic flow candidates)."""

    def __init__(
        self,
        e1_cal: CalorimeterDesat3DEncoder,
        *,
        d_pf: int = 192,
        out_dim: int = PHASE2_Z_DIM,
        max_active_bars: int = 192,
        n_candidates: int = 16,
        n_rounds: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.e1_cal = e1_cal
        self.d_pf = int(d_pf)
        self.out_dim = int(out_dim)
        self.max_active_bars = int(max_active_bars)
        self.n_candidates = int(n_candidates)

        # 12 pure-observable desaturated bar features -> d_pf
        self.bar_in = nn.Sequential(
            nn.Linear(12, d_pf),
            nn.LayerNorm(d_pf),
            nn.SiLU(),
            nn.Linear(d_pf, d_pf),
        )
        # 16 learnable EM/hadronic hyperedge queries (8 EM-seeded + 8 Had-seeded)
        self.cand_queries = nn.Parameter(torch.randn(1, n_candidates, d_pf) * 0.03)
        self.rounds = nn.ModuleList([
            _QKNormHGPFlowRound(d_pf=d_pf, n_heads=6, dropout=dropout, max_logit_scale=15.0)
            for _ in range(int(n_rounds))
        ])

        # Dedicated HGPflow candidate readout head (excluded from shared-trunk cap!)
        self.hgp_cand_head = nn.Sequential(
            nn.LayerNorm(d_pf * 2 + 4),
            nn.Linear(d_pf * 2 + 4, 96),
            nn.SiLU(),
            nn.Linear(96, 3),  # [exist_logit, em_logit, log_scale_mod]
        )
        self.cand_tok_proj = nn.Sequential(
            nn.LayerNorm(d_pf * 2 + 7),
            nn.Linear(d_pf * 2 + 7, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.cal_pf_out = nn.Sequential(
            nn.LayerNorm(out_dim * 2 + 13),
            nn.Linear(out_dim * 2 + 13, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.last_max_abs_logit: float = 0.0

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        e1_out = self.e1_cal(batch)
        e_hat = e1_out["e_hat_grid"].float()        # (B, 2, 54, 40) MeV
        e_floor = e1_out["e_floor_grid"].float()    # (B, 2, 54, 40) MeV
        sat_m = e1_out["sat_mask_grid"].float()     # (B, 2, 54, 40)
        bsz, n_v, n_st, n_b = e_hat.shape
        dev = e_hat.device

        # Vectorized selection of top-M highest-energy desaturated active bars (0 Python loops)
        n_cells = n_v * n_st * n_b
        m_bar = min(self.max_active_bars, n_cells)
        e_flat = e_hat.reshape(bsz, n_cells)
        # Tiny deterministic tie-break on cell index
        tie = torch.arange(n_cells, dtype=torch.float32, device=dev)[None, :] * 1e-7
        score_bar = torch.where(e_flat > 0.0, e_flat + tie, torch.full_like(e_flat, -1.0))
        top_e, top_cell = torch.topk(score_bar, k=m_bar, dim=1, largest=True, sorted=True)
        bar_valid = top_e > 0.0

        bar_e = torch.gather(e_flat, 1, top_cell) * bar_valid.float()
        bar_efl = torch.gather(e_floor.reshape(bsz, n_cells), 1, top_cell) * bar_valid.float()
        bar_sat = torch.gather(sat_m.reshape(bsz, n_cells), 1, top_cell) * bar_valid.float()

        vw = (top_cell // (n_st * n_b)).long()
        rem = top_cell % (n_st * n_b)
        st = (rem // n_b).long()
        bi = (rem % n_b).long()

        bar_coord = torch.gather(self.e1_cal.desat.bar_coord_map.reshape(1, n_cells).expand(bsz, -1), 1, top_cell)
        bar_x0 = torch.gather(self.e1_cal.desat.x0_map.reshape(1, n_cells).expand(bsz, -1), 1, top_cell)
        bar_has_y = torch.gather(self.e1_cal.desat.has_y_map.reshape(1, n_cells).expand(bsz, -1), 1, top_cell)
        bar_alpha = torch.gather(e1_out["alpha_em_station"].float(), 1, st)
        bar_kem = torch.gather(e1_out["kappa_em_station"].float(), 1, st)
        bar_khad = torch.gather(e1_out["kappa_had_station"].float(), 1, st)
        st_xyz = torch.gather(e1_out["station_xyz_mm"].float(), 1, st.unsqueeze(-1).expand(-1, -1, 3))

        # Normalized 3D bar coordinates (x/210, y/210, (z+2350)/700)
        bx_n = torch.where(vw == 0, bar_coord, st_xyz[..., 0] / 210.0)
        by_n = torch.where(vw == 1, bar_coord, st_xyz[..., 1] / 210.0)
        bz_n = (st_xyz[..., 2] + 2350.0) / 700.0
        bar_xyz = torch.stack([bx_n, by_n, bz_n], dim=-1) * bar_valid.unsqueeze(-1).float()

        bar_feat = torch.stack(
            [
                bar_valid.float(),
                vw.float(),
                st.float() / 53.0,
                bi.float() / 39.0,
                bx_n,
                by_n,
                bz_n,
                bar_x0,
                torch.log1p(bar_e.clamp_min(0.0)) / 8.0,
                torch.log1p((bar_e - bar_efl).clamp_min(0.0)) / 7.0,
                bar_sat,
                bar_alpha * bar_has_y.clamp_min(0.5),
            ],
            dim=-1,
        ) * bar_valid.unsqueeze(-1).float()

        h_bar = self.bar_in(bar_feat) * bar_valid.unsqueeze(-1).float()
        q_cand = self.cand_queries.expand(bsz, -1, -1).clone()
        inc = torch.zeros((bsz, m_bar, self.n_candidates), dtype=torch.float32, device=dev)
        h_agg_last = torch.zeros((bsz, self.n_candidates, self.d_pf), dtype=h_bar.dtype, device=dev)
        max_l = 0.0
        for rnd in self.rounds:
            h_bar, q_cand, inc, h_agg_last = rnd(h_bar, bar_valid, bar_e, bar_xyz, bar_alpha, q_cand)
            max_l = max(max_l, rnd.last_max_abs_logit)
        self.last_max_abs_logit = max_l

        # Compute exact energy-conserving candidate kinematics & calibrated GeV energies
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_bar_gev_em = (bar_e * 1e-3) * bar_alpha * bar_kem
            e_bar_gev_had = (bar_e * 1e-3) * (1.0 - bar_alpha) * bar_khad
            e_bar_gev_tot = e_bar_gev_em + e_bar_gev_had
            e_cand_em = (inc * e_bar_gev_em.unsqueeze(-1)).sum(dim=1)
            e_cand_had = (inc * e_bar_gev_had.unsqueeze(-1)).sum(dim=1)
            e_cand_gev = e_cand_em + e_cand_had  # exact sum_a e_cand_gev == sum_m e_bar_gev_tot!
            cand_em_frac = e_cand_em / e_cand_gev.clamp_min(1e-4)
            w_c = (inc * bar_e.unsqueeze(-1)) / (inc * bar_e.unsqueeze(-1)).sum(dim=1, keepdim=True).clamp_min(1e-4)
            cand_xyz = torch.einsum("bmk,bmc->bkc", w_c, bar_xyz)

            c_phys = torch.cat([torch.log1p(e_cand_gev).unsqueeze(-1) / 8.0, cand_em_frac.unsqueeze(-1), cand_xyz[:, :, :2]], dim=-1)
            c_head = self.hgp_cand_head(torch.cat([q_cand.float(), h_agg_last.float(), c_phys], dim=-1))
            cand_exist = torch.sigmoid(c_head[..., 0])
            cand_em_p = torch.sigmoid(c_head[..., 1])
            cand_e_cal = e_cand_gev * torch.exp(0.35 * torch.tanh(c_head[..., 2]))

        cand_tok_in = torch.cat(
            [
                q_cand.float(),
                h_agg_last.float(),
                torch.log1p(cand_e_cal).unsqueeze(-1) / 8.0,
                cand_em_frac.unsqueeze(-1),
                cand_exist.unsqueeze(-1),
                cand_em_p.unsqueeze(-1),
                cand_xyz,
            ],
            dim=-1,
        )
        cand_tokens = self.cand_tok_proj(cand_tok_in)  # (B, 16, out_dim)
        cand_mask = torch.ones((bsz, self.n_candidates), dtype=torch.bool, device=dev)

        # Energy-weighted + max candidate summary
        w_e = cand_e_cal / cand_e_cal.sum(dim=1, keepdim=True).clamp_min(1e-4)
        pf_mean = (cand_tokens * w_e.unsqueeze(-1)).sum(dim=1)
        pf_max = cand_tokens.amax(dim=1)
        z_cal_pf = self.cal_pf_out(
            torch.cat(
                [
                    pf_mean,
                    pf_max,
                    e1_out["nomad_feat"].float(),
                    e1_out["kin_vec_pred"].float() / 10.0,
                ],
                dim=-1,
            )
        )

        out = dict(e1_out)
        out["embed"] = z_cal_pf
        out["raw_cal_embed"] = e1_out["cal_emb"]
        out["cand_tokens"] = cand_tokens
        out["cand_mask"] = cand_mask
        out["hgp_incidence"] = inc
        out["hgp_bar_valid"] = bar_valid
        out["hgp_cand_e_gev"] = cand_e_cal
        out["hgp_cand_exist"] = cand_exist
        return out


def compute_hgpflow_aux_loss(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Training-only HGPflow energy-sum closure & incidence entropy diversity regularization."""
    cand_e = out["hgp_cand_e_gev"]
    inc = out["hgp_incidence"]
    bar_valid = out["hgp_bar_valid"]
    dev = cand_e.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        loss = cand_e.sum() * 0.0
        # 1. Total candidate energy closure against true calorimetric energy
        if "true_e_had_gev" in batch and "true_e_lep_gev" in batch:
            t_had = batch["true_e_had_gev"].to(dev, dtype=torch.float32).clamp_min(0.0)
            t_lep = batch["true_e_lep_gev"].to(dev, dtype=torch.float32).clamp_min(0.0)
            if "label_4" in batch:
                y4 = batch["label_4"].to(dev, dtype=torch.long)
                e_tgt = torch.where(y4 == 1, t_had, t_had + t_lep)
            else:
                e_tgt = t_had + t_lep
            e_pred = cand_e.float().sum(dim=1).clamp_min(0.0)
            err = F.smooth_l1_loss(torch.log1p(e_pred), torch.log1p(e_tgt), beta=0.30, reduction="none")
            if sample_weight is not None:
                w = sample_weight.to(dev, dtype=torch.float32).clamp_min(0.0)
                loss = loss + (err * w).sum() / w.sum().clamp_min(1e-8)
            else:
                loss = loss + err.mean()

        # 2. Encourage sharp per-bar assignment (low bar entropy) + diverse slot usage across K=16 candidates
        if bar_valid.any():
            inc_f = inc.float().clamp(1e-6, 1.0)
            bar_ent = -(inc_f * torch.log(inc_f)).sum(dim=-1)  # (B, M)
            l_sharp = bar_ent[bar_valid].mean() / math.log(float(inc.shape[-1]))
            # Slot usage distribution per event (avoid collapsing all bars to 1 candidate slot)
            slot_p = (inc_f * bar_valid.float().unsqueeze(-1)).sum(dim=1)
            slot_p = slot_p / slot_p.sum(dim=-1, keepdim=True).clamp_min(1e-5)
            slot_ent = -(slot_p * torch.log(slot_p.clamp_min(1e-6))).sum(dim=-1).mean() / math.log(float(inc.shape[-1]))
            loss = loss + 0.10 * l_sharp + 0.15 * (1.0 - slot_ent)
        return loss


# ---------------------------------------------------------------------------
# 4. QK-Normalized PF Fusion + Raw Residual Highway (30% Channel Dropout)
# ---------------------------------------------------------------------------


class QKNormPFCrossModalFusion(nn.Module):
    """QK-Normalized cross-modal transformer over `16` HGPflow + `24` OC prongs + `2` Spec + `4` Registers."""

    def __init__(
        self,
        *,
        d_model: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        n_registers: int = 4,
        n_layers: int = 3,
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
        # Modality embeddings: 0=reg, 1=hgp_cal, 2=oc_si, 3=spec, 4=route
        self.mod_embed = nn.Embedding(5, d_model)
        self.layers = nn.ModuleList([
            _QKNormTransformerBlock(d_model, n_heads=n_heads, dropout=dropout, gate_init=0.08, max_logit_scale=15.0)
            for _ in range(int(n_layers))
        ])
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * (n_registers + 2) + route_dim),
            nn.Linear(d_model * (n_registers + 2) + route_dim, d_model),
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
    ) -> torch.Tensor:
        bsz = o_route.shape[0]
        dev = o_route.device
        regs = self.registers.expand(bsz, -1, -1) + self.mod_embed.weight[0]
        rtok = self.route_tok(o_route).unsqueeze(1) + self.mod_embed.weight[4]
        ct = cal_tokens + self.mod_embed.weight[1]
        st = si_tokens + self.mod_embed.weight[2]
        sp = spec_tokens + self.mod_embed.weight[3]

        seq = torch.cat([regs, rtok, ct, st, sp], dim=1)
        reg_m = torch.ones((bsz, self.n_registers + 1), dtype=torch.bool, device=dev)
        valid_m = torch.cat([reg_m, cal_mask.bool(), si_mask.bool(), spec_mask.bool()], dim=1)
        pad_mask = ~valid_m

        x = seq
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)
        n_c = cal_tokens.shape[1]
        n_s = si_tokens.shape[1]
        off_c = self.n_registers + 1
        off_s = off_c + n_c
        reg_out = x[:, : self.n_registers, :]
        # Direct masked pool over refined HGPflow cal & OC silicon tokens (token 0 = global z_si gets 50% weight)
        cm = cal_mask.to(x.dtype).unsqueeze(-1)
        cal_pool = (x[:, off_c:off_s, :] * cm).sum(dim=1) / cm.sum(dim=1).clamp_min(1.0)
        x_si_all = x[:, off_s : off_s + n_s, :]
        if n_s > 1:
            sm_p = si_mask[:, 1:].to(x.dtype).unsqueeze(-1)
            prong_pool = (x_si_all[:, 1:, :] * sm_p).sum(dim=1) / sm_p.sum(dim=1).clamp_min(1.0)
            si_pool = 0.5 * x_si_all[:, 0, :] + 0.5 * prong_pool
        else:
            si_pool = x_si_all[:, 0, :]
        return self.out_proj(torch.cat([reg_out.reshape(bsz, -1), cal_pool, si_pool, o_route], dim=-1))


# ---------------------------------------------------------------------------
# 5. Full Phase 2 EC-3 Model (`PinpointCondenseHGPNet`)
# ---------------------------------------------------------------------------


class PinpointCondenseHGPNet(Phase2ModelInterface):
    """Phase 2 `EC-3`: `Pinpoint-CondenseHGP-Res` (GravNet/OC + QK-Norm HGPflow + 30%-Drop Raw Highway)."""

    def __init__(
        self,
        *,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        use_pretrained_e1: bool = True,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        raw_highway_dropout: float = 0.30,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
    ) -> None:
        super().__init__(scheme_id="EC-3", z_dim=z_dim)
        self.route_dim = int(route_dim)
        self.raw_highway_dropout = float(raw_highway_dropout)
        self.min_scale_mm = float(min_scale_mm)
        self.use_pretrained_e1 = bool(use_pretrained_e1)
        self.e1_ckpt_resolved: str | None = None

        if self.use_pretrained_e1:
            e1_cal, _, p_ckpt = load_pretrained_e1_cal_encoder(seed=seed, ckpt_path=cal_ckpt_path)
            self.e1_ckpt_resolved = str(p_ckpt)
        else:
            e1_cal = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-E"), load_geometry_p0())

        self.cal_encoder = QKNormHGPFlowCalEncoder(
            e1_cal=e1_cal,
            d_pf=192,
            out_dim=z_dim,
            max_active_bars=192,
            n_candidates=16,
            n_rounds=3,
            dropout=dropout,
        )
        self.si_encoder = GravNetObjectCondensationSiEncoder(
            hidden_dim=160,
            out_dim=z_dim,
            max_points=512,
            n_cond_prongs=24,
            n_gravnet_layers=3,
            dropout=dropout,
        )
        self.spec_encoder = SpectrometerInBoreEncoder(d_model=128, out_dim=z_dim, dropout=dropout)

        self.pf_fusion = QKNormPFCrossModalFusion(
            d_model=z_dim,
            route_dim=route_dim,
            n_registers=4,
            n_layers=3,
            n_heads=8,
            dropout=dropout,
        )

        # Raw Residual Highway (30% channel dropout during training -> z_hybrid cannot ignore z_pf!)
        e1_out_dim = int(e1_cal.cfg.d_out)
        raw_in_dim = e1_out_dim + 160 + z_dim + route_dim + 13
        self.raw_highway = nn.Sequential(
            nn.LayerNorm(raw_in_dim),
            nn.Linear(raw_in_dim, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(),
        )
        # Hybrid combiner anchored on z_pf with small-init residual gate from z_raw_drop
        self.hybrid_proj = nn.Sequential(
            nn.LayerNorm(z_dim * 3),
            nn.Linear(z_dim * 3, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
        )
        self.hybrid_res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.hybrid_norm = nn.LayerNorm(z_dim)

        # Diagnostic raw-only classification head (trained strictly on detached z_raw to verify z_hybrid > z_raw_only!)
        self.raw_aux_logits7 = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim),
            nn.Linear(z_dim + route_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 7),
        )

        # Decoupled Head A + Front30_obs Aux Head
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + route_dim, z_dim),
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

        # Decoupled Silicon-anchored vs ScintOnly PV heads + SV head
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
            if any(hs in name for hs in EC3_HEAD_SUBSTRINGS):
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

    def max_abs_attn_logit(self) -> float:
        """Report maximum observed |attn/incidence logit| across all QK-Norm & HGPflow layers (`<= 15.0`)."""
        m = float(self.cal_encoder.last_max_abs_logit)
        for mod in self.modules():
            if isinstance(mod, QKNormMultiheadAttention):
                m = max(m, float(mod.last_max_abs_logit))
        return m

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

        # 1. Calorimeter: E1-E + QK-Normalized Fractional HGPflow (K = 16 candidates)
        cal_out = self.cal_encoder(batch)
        recoil_pt_xy = cal_out["pt_had_gev"]

        # 2. Silicon: Hungarian-free GravNet/OC (top-512 annular -> 24 dynamic local-beta prongs + Billoir/GNC PV)
        si_out = self.si_encoder(batch, recoil_pt_xy_gev=recoil_pt_xy)
        z_si = si_out["embed"]
        lcag_stats = si_out["lcag_stats"]

        # 3. Spectrometer
        spec_out = self.spec_encoder(batch)
        z_spec = spec_out["embed"]

        # 4. Particle-Flow Cross-Modal Fusion -> z_pf (256d)
        # Keep token 0 unmasked when all silicon prongs are inactive so QK-Norm attention is safe
        si_toks = torch.cat([z_si.unsqueeze(1), si_out["prong_tokens"]], dim=1)  # (B, 25, 256)
        si_tmask = torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=dev), si_out["prong_mask"]], dim=1)
        z_pf = self.pf_fusion(
            cal_tokens=cal_out["cand_tokens"],
            cal_mask=cal_out["cand_mask"],
            si_tokens=si_toks,
            si_mask=si_tmask,
            spec_tokens=spec_out["tokens"],
            spec_mask=spec_out["token_mask"],
            o_route=o_route,
        )

        # 5. Raw Residual Highway with 30% Channel Dropout during training
        z_raw = self.raw_highway(
            torch.cat(
                [
                    cal_out["raw_cal_embed"].float(),
                    si_out["plane_ctx"].float(),
                    z_spec.float(),
                    o_route,
                    cal_out["nomad_feat"].float(),
                    cal_out["kin_vec_pred"].float() / 10.0,
                ],
                dim=-1,
            )
        )
        z_raw_drop = F.dropout(z_raw, p=self.raw_highway_dropout, training=self.training)
        delta_hyb = self.hybrid_proj(torch.cat([z_pf, z_raw_drop, z_pf * z_raw_drop], dim=-1))
        z_hybrid = F.silu(self.hybrid_norm(z_pf + self.hybrid_res_gate * delta_hyb))

        # Diagnostic raw-only logits (detached from backbone so raw highway doesn't get shortcut gradients)
        logits7_raw_only = self.raw_aux_logits7(torch.cat([z_raw.detach(), o_route], dim=-1)).float()

        # 6. Head A + Front30_obs Aux Head
        h_cls = self.cls_stem(torch.cat([z_hybrid, z_si, o_route], dim=-1))
        logits7 = self.proj_logits7(h_cls).float()
        proc5_logits = self.proj_proc5(h_cls).float()
        charm_logit = self.proj_charm(h_cls).float().squeeze(-1)
        f30_logits7 = self.f30_cls_head(torch.cat([z_si, z_hybrid, lcag_stats], dim=-1)).float()

        # 7. Regime-appropriate PV & SV
        anchor_norm = torch.stack(
            [
                v_anchor[:, 0] / 150.0,
                v_anchor[:, 1] / 150.0,
                (v_anchor[:, 2] + 2400.0) / 700.0,
                has_si,
            ],
            dim=-1,
        )
        pv_si_raw = self.pv_head_si(torch.cat([z_si, z_hybrid, o_route, anchor_norm], dim=-1)).float()
        pv_sc_raw = self.pv_head_scint(torch.cat([cal_out["embed"], z_hybrid, o_route, anchor_norm], dim=-1)).float()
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

        sv_raw = self.sv_head(torch.cat([z_si, z_hybrid, o_route], dim=-1)).float()
        v_sv_mm = torch.where(
            use_si_billoir,
            si_out["v_sv_mm"].float(),
            v_pv_mm + 20.0 * torch.tanh(sv_raw[:, :3] / 20.0),
        )
        sv_logit = sv_raw[:, 3]

        out: dict[str, torch.Tensor] = {
            "logits7": logits7,
            "logits7_raw_only": logits7_raw_only,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "f30_logits7": f30_logits7,
            "v_pv_mm": v_pv_mm,
            "base_scale_pv_mm": base_scale_pv_mm,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "z_fuse": z_hybrid,
            "z_pf": z_pf,
            "z_raw": z_raw,
            "z_cal": cal_out["embed"],
            "z_si": z_si,
            "z_spec": z_spec,
            "lcag_stats": lcag_stats,
            # Calorimeter E1-E + HGPflow aux keys
            "cal_e_hat_grid": cal_out["e_hat_grid"],
            "cal_e_hat_sum_mev": cal_out["e_hat_sum_mev"],
            "cal_sat_mask_grid": cal_out["sat_mask_grid"],
            "cal_e_cal_sum_gev": cal_out["e_cal_sum_gev"],
            "cal_kin_vec_pred": cal_out["kin_vec_pred"],
            "cal_cov_pt_gev2": cal_out["cov_pt_gev2"],
            "cal_cos_philH": cal_out["cos_philH"],
            "cal_pt_had_gev": cal_out["pt_had_gev"],
            "hgp_incidence": cal_out["hgp_incidence"],
            "hgp_bar_valid": cal_out["hgp_bar_valid"],
            "hgp_cand_e_gev": cal_out["hgp_cand_e_gev"],
            # Silicon GravNet/OC aux keys
            "si_has_si_anchor": si_out["has_si_anchor"],
            "si_v_pv_mm": si_out["v_pv_mm"],
            "si_scale_pv_mm": si_out["scale_pv_mm"],
            "si_v_sv_mm": si_out["v_sv_mm"],
            "oc_sub_idx": si_out["oc_sub_idx"],
            "oc_sub_valid": si_out["oc_sub_valid"],
            "oc_beta": si_out["oc_beta"],
            "oc_x_cond": si_out["oc_x_cond"],
            "oc_hit_origin_logits": si_out["oc_hit_origin_logits"],
            "oc_hit_hf_logit": si_out["oc_hit_hf_logit"],
            "oc_hit_conv_logit": si_out["oc_hit_conv_logit"],
            "oc_trk_cl_idx": si_out["oc_trk_cl_idx"],
            "oc_trk_mask": si_out["oc_trk_mask"],
        }
        return self.finalize_phase2_outputs(out, batch)

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Training-only EC-3 auxiliary losses: `e1_desat`, `e1_kin`, `ec3_oc`, `ec3_hgpflow`, `ec3_raw_diag`."""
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

        # 2. Hungarian-free Object Condensation potential + origin/HF/conv loss
        if "oc_beta" in out and out["oc_beta"].shape[1] >= 2 and "pix_dom_tid" in batch and "pix_origin" in batch:
            l_oc, _ = compute_object_condensation_loss(out, batch)
            if l_oc.requires_grad:
                aux["ec3_oc"] = l_oc

        # 3. Fractional HGPflow candidate energy closure + diversity loss
        if "hgp_cand_e_gev" in out:
            l_hgp = compute_hgpflow_aux_loss(out, batch, sample_weight=w)
            if l_hgp.requires_grad:
                aux["ec3_hgpflow"] = l_hgp

        # 4. Detached diagnostic raw-only CE head (zero backbone gradient, verifies z_hybrid > z_raw_only!)
        if "logits7_raw_only" in out and "label_4" in batch:
            y4 = batch["label_4"].long()
            y7 = batch["label_7"].long() if "label_7" in batch else y4
            l_raw_diag = menon_logit_adjusted_ce(
                out["logits7_raw_only"].float(),
                y7,
                marginal_7_to_4=(out["logits7_raw_only"].shape[-1] == 7),
                label_4=y4,
                tau_adjust=0.0,
                sample_weight=w,
            )
            if l_raw_diag.requires_grad:
                aux["ec3_raw_diag"] = l_raw_diag

        return aux


def build_ec3_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    use_pretrained_e1: bool = True,
    raw_highway_dropout: float = 0.30,
    dropout: float = 0.10,
) -> PinpointCondenseHGPNet:
    """Canonical factory for Phase 2 `EC-3` (`Pinpoint-CondenseHGP-Res`)."""
    return PinpointCondenseHGPNet(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        use_pretrained_e1=use_pretrained_e1,
        raw_highway_dropout=raw_highway_dropout,
        dropout=dropout,
    )


__all__ = [
    "EC3_HEAD_SUBSTRINGS",
    "GravNetObjectCondensationSiEncoder",
    "PinpointCondenseHGPNet",
    "QKNormHGPFlowCalEncoder",
    "QKNormPFCrossModalFusion",
    "build_ec3_model",
    "compute_hgpflow_aux_loss",
    "compute_object_condensation_loss",
]
