r"""Pinpoint-Gen5 Stage 334 (Phase 3): `Pinpoint-Gen5-Unified` (`E4-A..E`) & `0`-MHA `SpConvLCARawPET` (`E4-F`).

Implements Section 3 of the audited Stage 334 Engineering Blueprint (strictly enforcing `C1–C7`):
  1. **Zero-MHA Shared Trunk (`EC-2` Donor, Warm-Started `2`-ep Freeze -> `0.15x` LR)**:
       - `SpConvNuGraph2CalEncoder` (`E1-E` DAMPE desat + tungsten `e/h` + anisotropic `(3,5)/(5,3)`
         masked XZ/YZ sparse convs + 2-round 54-station 3D Stereo Nexus + NOMAD kinematics);
       - `SpectrometerInBoreEncoder` (`In-Bore` `q/p`, OS dimuon CR);
       - `GatedResidualMultimodalFusion` (Zero-MHA Pre-LN small-init-gate bilinear + SwiGLU).
  2. **Dual-Stream Silicon Expert $E_1$ (`active_si` Compacted `pix_valid.sum(1) >= 2` -> `0` FLOPs on `ScintOnly_obs`)**:
       - **Stream A (`AcornRecoilLCAGStreamA`)**: `EC-2` `Acorn DML` (`24d`) + Highland-MCS
         `Kalman-GNC` + **anchor-centered Billoir/GNC PV** + **`EC-3` Plane-Z Residual Refiner**
         (`12*3 -> 32 -> 1`, `\Delta z \in [-5, +5] mm`) + **`C4` Bayes-shifted zero-MHA Recoil-LCAG**
         (`extract_lcag_genealogy_stats_v3`, `lcag_logits + 0.35 * log_pi` BEFORE `F.softmax`, `24d`)
         + **FP32 closed-form `FastMTT_4d`** (`0` MC samples) -> `z_si_trk (B, 128)`.
       - **Stream B (`RawPixelPETMicroJetStreamB`, `EC-5` Donor — `0` Bar Tokens, `0` MHA)**:
         Deterministic annular `top-512` raw P0 pixels around `v_anchor_mm` (`256` inner `r <= 8 mm`
         + `256` outer `r in (8, 45] mm`) -> projective ray order -> `4:1` gated local pooling
         (`128` tokens) -> 2-layer `_ProjectivePETEdgeConv(d_model=128, d_edge=64, k_nn=16)`
         + explicit **`40d` 12-Plane Multiplicity-Jump & `\pi^0`-Dipole Descriptor**
         -> `z_si_rawpet (B, 128)`.
       - **Anti-Co-Adaptation Modality DropPath (`15%` drop `trk`, `15%` drop `rawpet`, `70%` both
         during training)** + gated `DualSiFusion -> z_si (B, 256)` + auxiliary linear heads
         `f30_trk_logits7` & `f30_rawpet_logits7` (`0.15 * CE` each inside `l_primary` on `Front30_obs`).
  3. **Observable Top-2 4-Regime MoE Spine (`EC-6` Winner Donor) + Calibrated `SALLY` Tangents (`3d`)**:
       - `PinpointGen5UnifiedNet` (`E4-A..E`): adds deterministic pure-observable Top-2 routing over
         4 regime specialists (`E1: Front30`, `E2: Interm150`, `E3: ScintOnly`, `E4: InBore-Muon`)
         + `3d` `SALLY` nuisance tangents (`E_scale`, `charm_norm`, `pix_eff`).
       - `SpConvLCARawPETNet` (`E4-F`): 100% Zero-Transformer (`0` `MultiheadAttention`) single-spine
         heterogeneous ensemble partner sharing the exact `SpConvNuGraph2` trunk + `Dual-Si` +
         `GatedResidualMultimodalFusion` + `SALLY`.

Strict Blinding & Safety:
  - Pure-observable `forward()` (`Gate-A atol=0.0`, single-event i.i.d. `<= 1e-5`).
  - Zero `nn.MultiheadAttention` / `QKNormMultiheadAttention` anywhere in `E4-F` (and `PinpointGen5UnifiedNet`).
  - Complete dedicated-head exclusion in `shared_branch_groups()` (`gamma_head == 1.0`), with
    decoupled `"si_stream_a"` and `"si_stream_b"` capper groups so Stream A aux losses never cap Stream B.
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
    load_geometry_p0,
)
from analysis.flavour.gen5.losses_and_health import (
    menon_logit_adjusted_ce,
    sally_tangent_mse_loss,
)
from analysis.flavour.gen5.phase1_multimodal_3d import SpectrometerInBoreEncoder
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    PreLNResGate1D,
    QKNormMultiheadAttention,
    compute_focal_menon_lcag_loss,
    load_pretrained_e1_cal_encoder,
)
from analysis.flavour.gen5.phase2.ec2_spconv_lca import (
    AcornDoubleMetricLearning,
    EC2_HEAD_SUBSTRINGS,
    GatedResidualMultimodalFusion,
    SpConvNuGraph2CalEncoder,
    ZeroMHARelationalTrackEncoder,
    _PreLNGatedSwiGLU,
    compute_acorn_dml_loss,
)
from analysis.flavour.gen5.phase2.ec5_direct_np_nsbi import (
    SALLY_NUISANCE_NAMES,
    _ProjectivePETEdgeConv,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    LCAG_BAYES_PRIOR_PROBS,
    LCAG_BAYES_TAU_MENON,
    PHASE3_HEAD_SUBSTRINGS,
    PHASE3_LCAG_STATS_DIM,
    PHASE3_SALLY_DIM,
    Phase3ModelInterface,
    extract_lcag_genealogy_stats_v3,
)
from analysis.flavour.gen5.silicon_tracker import (
    HF_POS_WEIGHT,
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


UNIFIED_HEAD_SUBSTRINGS: tuple[str, ...] = tuple(
    dict.fromkeys(
        PHASE3_HEAD_SUBSTRINGS
        + EC2_HEAD_SUBSTRINGS
        + (
            "plane_z_refiner.",
            "f30_trk_cls_head.",
            "f30_rawpet_cls_head.",
            "sally_head.",
            "expert_aux_cls_heads.",
            "top2_router.",
        )
    )
)

M_TAU_GEV: float = 1.77686
M_PI_GEV: float = 0.13957


def _assert_zero_mha(module: nn.Module, name: str) -> None:
    """Enforce zero-Transformer invariant (zero `MultiheadAttention` / `Transformer*Layer`)."""
    forbidden = (
        nn.MultiheadAttention,
        QKNormMultiheadAttention,
        nn.TransformerEncoderLayer,
        nn.TransformerDecoderLayer,
    )
    for mod_name, sub in module.named_modules():
        if isinstance(sub, forbidden):
            raise RuntimeError(
                f"{name} strictly prohibits Transformer/MultiheadAttention modules; "
                f"found {type(sub).__name__} at '{mod_name}'."
            )


# ---------------------------------------------------------------------------
# 1. C4 Bayes-Calibrated Zero-MHA Recoil-Referenced LCAG & Closed-Form FastMTT
# ---------------------------------------------------------------------------


class RecoilWeakDecayLCAGV3(nn.Module):
    """Phase 3 Zero-MHA $SO(2)_z \\rtimes \\mathbb{Z}_2$ Recoil-LCAG with `C4` Bayes-Calibrated Softmax.

    Identical message-passing core to `EC-2`'s `RecoilWeakDecayLCAG`, upgraded with Correction `C4`:
    applies `lcag_logits + 0.35 * log_pi` BEFORE `F.softmax` via `extract_lcag_genealogy_stats_v3`
    (`33x` fewer false `same_weak_parent` activations, `+44%` mF1) and outputs `24d` `lcag_stats`.
    """

    def __init__(
        self,
        in_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        *,
        n_layers: int = 3,
        tau_menon: float = LCAG_BAYES_TAU_MENON,
        prior_probs: tuple[float, ...] = LCAG_BAYES_PRIOR_PROBS,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_layers = int(n_layers)
        self.tau_menon = float(tau_menon)
        self.prior_probs = tuple(float(p) for p in prior_probs)

        self.node_in = nn.Sequential(
            nn.Linear(in_dim + 15, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.pair_inv_dim = PAIR_DCA_DIM + 9
        self.edge_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(2 * hidden_dim + self.pair_inv_dim + 1),
                    nn.Linear(2 * hidden_dim + self.pair_inv_dim + 1, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim + 2),
                )
                for _ in range(self.n_layers)
            ]
        )
        self.node_updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(2 * hidden_dim + 1),
                    nn.Linear(2 * hidden_dim + 1, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(self.n_layers)
            ]
        )
        self.node_res_gates = nn.ParameterList(
            [nn.Parameter(torch.full((1, 1, hidden_dim), 0.08)) for _ in range(self.n_layers)]
        )

        self.bilin_proj = nn.Linear(hidden_dim, hidden_dim)
        self.lcag_head = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim + self.pair_inv_dim),
            nn.Linear(3 * hidden_dim + self.pair_inv_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, LCAG_CLASSES),
        )

        self.one_prong_head = nn.Sequential(
            nn.LayerNorm(hidden_dim + 6),
            nn.Linear(hidden_dim + 6, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.summary_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2 + PHASE3_LCAG_STATS_DIM),
            nn.Linear(hidden_dim * 2 + PHASE3_LCAG_STATS_DIM, out_dim),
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

        # Smooth SO(2)_z x Z_2 invariants wrt E1-E hadronic recoil vector p_T_had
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

        # Symmetric 5-class raw Menon logits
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

        # Correction C4: Bayes-calibrated softmax (`lcag_logits + 0.35 * log_pi`) -> 24d stats!
        lcag_stats, lcag_probs = extract_lcag_genealogy_stats_v3(
            trk_mask=trk_mask,
            w_real=w_real,
            w_hf=w_hf,
            p_conv=p_conv,
            ip_sig=ip_sig,
            p_eff_gev=p_eff_gev,
            trk_kin=trk_kin,
            lcag_logits=lcag_logits,
            recoil_pt_xy_gev=recoil_pt_xy_gev,
            v_pv_mm=v_pv_mm,
            v_sv_mm=v_sv_mm,
            tau_menon=self.tau_menon,
            prior_probs=self.prior_probs,
            return_calibrated_probs=True,
        )
        assert lcag_probs is not None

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
        lcag_event_emb = self.summary_proj(torch.cat([h_pool, h_1prong, lcag_stats.to(h.dtype)], dim=-1))

        return {
            "lcag_logits": lcag_logits,
            "lcag_probs": lcag_probs,
            "lcag_trk_emb": h,
            "lcag_stats": lcag_stats,
            "lcag_event_emb": lcag_event_emb,
            "one_prong_score": one_prong_score,
        }


def compute_closed_form_fastmtt_4d(
    *,
    top_trk_kin: torch.Tensor,        # (B, K, 14)
    top_trk_mask: torch.Tensor,       # (B, K) bool
    top_w_real: torch.Tensor,         # (B, K)
    top_w_hf: torch.Tensor,           # (B, K)
    top_p_conv: torch.Tensor,         # (B, K)
    top_ip_sig: torch.Tensor,         # (B, K)
    top_p_eff_gev: torch.Tensor,      # (B, K)
    recoil_pt_xy_gev: torch.Tensor,   # (B, 2)
    cal_cov_pt_gev2: torch.Tensor,    # (B, 2, 2)
    e_cal_sum_gev: torch.Tensor,      # (B,)
) -> torch.Tensor:
    """Deterministic FP32 closed-form `FastMTT_4d` (`EC-4` salvage, `0` MC samples).

    Computes `[m_vis_wk_had, m_T_wk_miss, x_tau_coll, chi2_mtau]` strictly under
    `autocast(enabled=False)` with smooth norms (`0/0` NaN-free, single-event i.i.d.).
    """
    dev = top_trk_kin.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        mf = top_trk_mask.float()
        any_trk = top_trk_mask.any(dim=1).float()
        wr = top_w_real.float().clamp(0.0, 1.0) * mf
        whf = top_w_hf.float().clamp(0.0, 1.0) * mf
        non_conv = (1.0 - top_p_conv.float().clamp(0.0, 1.0)) * mf
        ip = top_ip_sig.float().clamp(0.0, 40.0) * mf
        p_eff = top_p_eff_gev.float().clamp(0.5, 250.0) * mf

        # Smooth soft-argmax selection of leading weak-decay tracklet (immune to argmax tie flips!)
        weak_score = wr * non_conv * (0.5 * whf + 0.5 * torch.sigmoid((ip - 2.5) * 1.2))
        sel_logits = (8.0 * weak_score).masked_fill(~top_trk_mask, -1e4)
        sel_w = F.softmax(sel_logits, dim=1) * mf
        sel_w = sel_w / sel_w.sum(dim=1, keepdim=True).clamp_min(1e-6)

        tx = top_trk_kin[..., 3].float()
        ty = top_trk_kin[..., 4].float()
        inv_norm = torch.rsqrt(1.0 + tx * tx + ty * ty)
        px_k = p_eff * tx * inv_norm
        py_k = p_eff * ty * inv_norm
        pz_k = p_eff * inv_norm

        p_wk_x = (sel_w * px_k).sum(dim=1)
        p_wk_y = (sel_w * py_k).sum(dim=1)
        p_wk_z = (sel_w * pz_k).sum(dim=1).clamp_min(0.1)
        p_wk_t = torch.sqrt(p_wk_x * p_wk_x + p_wk_y * p_wk_y + 1e-4)
        e_wk = torch.sqrt(p_wk_x * p_wk_x + p_wk_y * p_wk_y + p_wk_z * p_wk_z + M_PI_GEV * M_PI_GEV)

        pt_had_x = recoil_pt_xy_gev[:, 0].float()
        pt_had_y = recoil_pt_xy_gev[:, 1].float()
        pt_had_sq = pt_had_x * pt_had_x + pt_had_y * pt_had_y
        e_cal = e_cal_sum_gev.float().clamp(1.0, 5000.0)
        pz_had = (e_cal - e_wk).clamp(1.0, 5000.0)
        e_had = torch.sqrt(pt_had_sq + pz_had * pz_had + 0.5 * 0.5)

        # 1. Visible invariant mass proxy m_vis(wk, had)
        dot_3 = p_wk_x * pt_had_x + p_wk_y * pt_had_y + p_wk_z * pz_had
        m_vis_sq = (2.0 * (e_wk * e_had - dot_3) + M_PI_GEV * M_PI_GEV).clamp_min(1e-4)
        m_vis_feat = torch.log1p(torch.sqrt(m_vis_sq)) / 3.0

        # Missing transverse momentum balance proxy: pT_miss = -(pT_wk + pT_had)
        pt_miss_x = -(p_wk_x + pt_had_x)
        pt_miss_y = -(p_wk_y + pt_had_y)
        pt_miss_mag = torch.sqrt(pt_miss_x * pt_miss_x + pt_miss_y * pt_miss_y + 1e-4)

        # 2. Transverse mass m_T(wk, pT_miss)
        dot_t = p_wk_x * pt_miss_x + p_wk_y * pt_miss_y
        mt_sq = (2.0 * (p_wk_t * pt_miss_mag - dot_t)).clamp_min(0.0)
        m_t = torch.sqrt(mt_sq + 1e-4)
        mt_feat = torch.log1p(m_t) / 2.5

        # 3. Collinear tau visible momentum fraction x_tau_coll in (0, 1]
        u_wk_x = p_wk_x / p_wk_t
        u_wk_y = p_wk_y / p_wk_t
        pt_miss_proj = (pt_miss_x * u_wk_x + pt_miss_y * u_wk_y).clamp_min(0.0)
        x_tau_coll = (p_wk_t / (p_wk_t + pt_miss_proj + 0.10)).clamp(0.05, 1.0)

        # 4. Mahalanobis chi2 compatibility with m_tau = 1.777 GeV under E1-E Sigma_pT
        nu_ratio = ((1.0 - x_tau_coll) / x_tau_coll.clamp_min(0.15)).clamp(0.0, 6.0)
        res_x = pt_miss_x - nu_ratio * p_wk_x
        res_y = pt_miss_y - nu_ratio * p_wk_y

        cov = cal_cov_pt_gev2.float()
        c00 = cov[:, 0, 0].clamp(0.05, 500.0) + 0.25
        c11 = cov[:, 1, 1].clamp(0.05, 500.0) + 0.25
        max_off = 0.90 * torch.sqrt(c00 * c11)
        c01 = cov[:, 0, 1].clamp(-max_off, max_off)
        det = (c00 * c11 - c01 * c01).clamp_min(1e-3)
        mahal = ((c11 * res_x * res_x - 2.0 * c01 * res_x * res_y + c00 * res_y * res_y) / det).clamp(0.0, 200.0)
        mt_pen = ((m_t - M_TAU_GEV) / 0.55).square().clamp(0.0, 200.0)
        chi2_mtau = torch.log1p(mahal + mt_pen) / 4.0

        out = torch.stack([m_vis_feat, mt_feat, x_tau_coll, chi2_mtau], dim=-1) * any_trk[:, None]
        return torch.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)


# ---------------------------------------------------------------------------
# 2. Stream A: Acorn DML + Kalman-GNC + Anchor-Centered Billoir/PlaneZ + C4 LCAG + FastMTT
# ---------------------------------------------------------------------------


class AcornRecoilLCAGStreamA(nn.Module):
    """Stream A (`Front30_obs`): `EC-2` Acorn-Kalman-GNC + Anchor-Centered Billoir + Plane-Z + C4 LCAG + FastMTT."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        out_dim: int = 128,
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

        # EC-3 salvage: 12-plane MIP-weighted Z-profile MLP (12*3 -> 32 -> 1), bounded dz in [-5, +5] mm
        self.plane_z_refiner = nn.Sequential(
            nn.LayerNorm(12 * 3),
            nn.Linear(12 * 3, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.plane_z_refiner[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.plane_z_refiner[-1].bias)

        self.post_pv_proj = nn.Sequential(
            nn.Linear(hidden_dim + 8, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.lcag = RecoilWeakDecayLCAGV3(in_dim=hidden_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, n_layers=3)

        # [pool_mean(128), pool_hf(128), plane_ctx(128), lcag_event_emb(128), topo_vec(16), fast_mtt(4)]
        self.event_out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 4 + 20),
            nn.Linear(hidden_dim * 4 + 20, out_dim),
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
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(plane_ctx (B, hidden_dim), plane_z_profile_36 (B, 36))`."""
        b, n = pix_plane.shape
        dev = pix_xyz_mm.device
        if n == 0:
            return (
                self.plane_ctx_enc(torch.zeros((b, 15 * 6), dtype=torch.float32, device=dev)),
                torch.zeros((b, 12 * 3), dtype=torch.float32, device=dev),
            )
        pl = pix_plane.long().clamp(0, 14)
        v = pix_valid.bool() & (pix_plane >= 0) & (pix_plane < 15)
        vf = v.float()
        e = pix_edep_mip.float().clamp(0.0, 20.0)
        dbl = (e >= PIXEL_DOUBLE_MIP_THR).float()
        dx_mm = (pix_xyz_mm[..., 0].float() - anchor_xyz_mm[:, None, 0].float()).clamp(-150.0, 150.0)
        dy_mm = (pix_xyz_mm[..., 1].float() - anchor_xyz_mm[:, None, 1].float()).clamp(-150.0, 150.0)
        r_mm = _safe_hypot(dx_mm, dy_mm)
        r_n = r_mm / 50.0
        in_core10 = (r_mm <= 10.0).float()

        oh = F.one_hot(pl, num_classes=15).float() * vf.unsqueeze(-1)
        cnt = oh.sum(dim=1)
        cnt_s = cnt.clamp_min(1.0)
        e_sum = (oh * e.unsqueeze(-1)).sum(dim=1)
        feats = torch.stack(
            [
                torch.log1p(cnt) / 6.0,
                torch.log1p(e_sum) / 6.0,
                (oh * dbl.unsqueeze(-1)).sum(dim=1) / cnt_s,
                (oh * r_n.unsqueeze(-1)).sum(dim=1) / cnt_s,
                torch.sqrt(((oh * (r_n * r_n).unsqueeze(-1)).sum(dim=1) / cnt_s).clamp_min(1e-6)),
                (oh * torch.log1p(em_core_rho.float()).unsqueeze(-1)).sum(dim=1) / cnt_s / 4.0,
            ],
            dim=-1,
        ).reshape(b, 15 * 6)

        # 12-plane MIP-weighted longitudinal profile (planes 0..11, 12 * 3 = 36d) for Plane-Z Refiner
        z_prof = torch.stack(
            [
                torch.log1p(cnt[:, :12]) / 5.0,
                torch.log1p(e_sum[:, :12]) / 5.0,
                (oh[:, :, :12] * in_core10.unsqueeze(-1)).sum(dim=1) / cnt_s[:, :12],
            ],
            dim=-1,
        ).reshape(b, 12 * 3)
        return self.plane_ctx_enc(feats), z_prof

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
        trk_cl_idx: torch.Tensor,
        trk_mask: torch.Tensor,
        n_pix_total: int,
        acorn_out: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, m, _ = trk_cl_idx.shape
        dev = trk_cl_idx.device
        u_src = acorn_out["u_src"]
        v_dst = acorn_out["v_dst"]
        cl_e = acorn_out["cl_emb32"]
        k_sub = int(u_src.shape[1])
        if k_sub == 0 or n_pix_total == 0:
            return (
                torch.zeros((bsz, m, 4), dtype=torch.float32, device=dev),
                torch.zeros((bsz, m, 32), dtype=cl_e.dtype, device=dev),
            )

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
        d01 = torch.sqrt((u0 - v1).square().sum(dim=-1) + 1e-6) * ok01
        d12 = torch.sqrt((u1 - v2).square().sum(dim=-1) + 1e-6) * ok12
        s01 = torch.exp(-d01 * d01) * ok01
        s12 = torch.exp(-d12 * d12) * ok12
        edge_f = torch.stack([d01.clamp_max(5.0) / 2.0, d12.clamp_max(5.0) / 2.0, s01, s12], dim=-1)

        e0 = torch.gather(cl_e, 1, loc_c[..., 0:1].expand(-1, -1, 32)) * has_loc[..., 0:1].to(cl_e.dtype)
        e1 = torch.gather(cl_e, 1, loc_c[..., 1:2].expand(-1, -1, 32)) * has_loc[..., 1:2].to(cl_e.dtype)
        e2 = torch.gather(cl_e, 1, loc_c[..., 2:3].expand(-1, -1, 32)) * has_loc[..., 2:3].to(cl_e.dtype)
        cnt_e = has_loc.to(cl_e.dtype).sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean_e = (e0 + e1 + e2) / cnt_e
        return edge_f, mean_e

    def forward_active(
        self,
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_npix: torch.Tensor,
        pix_valid: torch.Tensor,
        cal_start: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
        cal_cov_pt_gev2: torch.Tensor,
        e_cal_sum_gev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, n_p = pix_plane.shape
        dev = pix_xyz.device
        anchor_xyz, has_si_anchor = gpu_causal_cone_pv_anchor(
            pix_xyz, pix_plane, pix_edep, pix_valid, cal_start, use_dedx=True
        )
        em_core_rho, r_mip_peeled, is_em_core = fista_em_core_peeling(
            pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz
        )
        plane_ctx, plane_z_prof = self._encode_plane_summary(
            pix_xyz, pix_plane, pix_edep, pix_valid, anchor_xyz, em_core_rho
        )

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

        # 3. Directed Highland-MCS Kalman Factor Graph + GNC Pruner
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

        # 4. Anchor-Centered Differentiable Billoir/GNC PV & SV Fitter (eliminates z0 ~ -2950 mm FP32 cancellation!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            anc_f = anchor_xyz.float()
            trk_kin_loc = trk_kin.float().clone()
            trk_kin_loc[..., 0:3] = (trk_kin_loc[..., 0:3] - anc_f[:, None, :]) * trk_mask.float().unsqueeze(-1)
            zero_anc = torch.zeros_like(anc_f)
            vtx = self.pv_sv_fitter(
                trk_kin_loc,
                trk_emb.float(),
                trk_mask,
                zero_anc,
                has_si_anchor,
                purity_gate=w_real,
                conv_veto=p_conv,
            )
            v_pv_world = vtx["v_pv_mm"].float() + anc_f
            v_sv_world = vtx["v_sv_mm"].float() + anc_f

            # EC-3 Plane-Z Residual Refiner: bounded delta_z in [-5, +5] mm on active Si anchors
            dz_pv = 5.0 * torch.tanh(self.plane_z_refiner(plane_z_prof.float()).squeeze(-1) / 5.0) * has_si_anchor.float()
            v_pv_refined = torch.stack([v_pv_world[:, 0], v_pv_world[:, 1], v_pv_world[:, 2] + dz_pv], dim=-1)

        orig_probs = F.softmax(origin_logits.float(), dim=-1)
        enrich = torch.cat(
            [
                trk_emb,
                vtx["trk_ip_feat"].to(trk_emb.dtype),
                w_real.to(trk_emb.dtype).unsqueeze(-1),
                w_hf.to(trk_emb.dtype).unsqueeze(-1),
                p_conv.to(trk_emb.dtype).unsqueeze(-1),
                (torch.log1p(p_eff_gev) / 5.0).to(trk_emb.dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        trk_out_emb = self.post_pv_proj(enrich) * trk_mask.unsqueeze(-1).to(trk_emb.dtype)

        # 5. Select top-K purified tracks for C4 Bayes-Shifted Recoil-LCAG + FastMTT_4d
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
            v_pv_mm=v_pv_refined,
            v_sv_mm=v_sv_world,
        )

        fast_mtt_4d = compute_closed_form_fastmtt_4d(
            top_trk_kin=top_kin,
            top_trk_mask=top_mask,
            top_w_real=top_w_real,
            top_w_hf=top_w_hf,
            top_p_conv=top_p_conv,
            top_ip_sig=top_ip_sig,
            top_p_eff_gev=top_p_eff,
            recoil_pt_xy_gev=recoil_pt_xy_gev,
            cal_cov_pt_gev2=cal_cov_pt_gev2,
            e_cal_sum_gev=e_cal_sum_gev,
        )

        mf_all = trk_mask.float()
        w_ev = (w_real * (1.0 - 0.5 * p_conv) + 0.05) * mf_all
        pool_mean = (trk_out_emb.float() * w_ev.unsqueeze(-1)).sum(dim=1) / w_ev.sum(dim=1, keepdim=True).clamp_min(1.0)
        w_disp = (w_hf * torch.sigmoid(vtx["trk_ip_sig"] - 1.5) + 0.02) * mf_all
        pool_hf = (trk_out_emb.float() * w_disp.unsqueeze(-1)).sum(dim=1) / w_disp.sum(dim=1, keepdim=True).clamp_min(1.0)

        sv_disp = v_sv_world - v_pv_refined
        sv_l3d = torch.sqrt(sv_disp.square().sum(dim=-1) + 1e-6)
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
                torch.asinh(sv_disp[:, 2] / 5.0) / 3.0,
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
        z_si_trk = self.event_out_proj(
            torch.cat(
                [
                    pool_mean,
                    pool_hf,
                    plane_ctx.float(),
                    lcag_out["lcag_event_emb"].float(),
                    topo_vec,
                    fast_mtt_4d,
                ],
                dim=-1,
            )
        )

        return {
            "z_si_trk": z_si_trk,
            "has_si_anchor": has_si_anchor,
            "v_pv_mm": v_pv_refined,
            "scale_pv_mm": vtx["scale_pv_mm"],
            "v_sv_mm": v_sv_world,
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
            "lcag_probs": lcag_out["lcag_probs"],
            "lcag_stats": lcag_out["lcag_stats"],
            "fast_mtt_4d": fast_mtt_4d,
            "acorn_sub_idx": acorn_out["sub_idx"],
            "acorn_sub_valid": acorn_out["sub_valid"],
            "acorn_sub_plane": acorn_out["sub_plane"],
            "acorn_sub_xyz_mm": acorn_out["sub_xyz_mm"],
            "acorn_u_src": acorn_out["u_src"],
            "acorn_v_dst": acorn_out["v_dst"],
        }


# ---------------------------------------------------------------------------
# 3. Stream B: Raw-Pixel PET Micro-Jet Encoder (`EC-5` Donor — 0 Bar Tokens, 0 MHA)
# ---------------------------------------------------------------------------


class RawPixelPETMicroJetStreamB(nn.Module):
    """Stream B (`Front30_obs`): Raw P0 Pixel Projective-PET Micro-Jet + 40d 12-Plane Descriptor.

    - Zero bar tokens, ZERO `MultiheadAttention`!
    - Deterministic annular selection of `top-512` raw P0 pixels around `v_anchor_mm`:
        * `256` inner core (`r <= 8 mm`) + `256` outer annulus (`r in (8, 45] mm`);
        * sorted in projective ray order -> `4:1` gated local pool (`512 -> 128` tokens, `d=128`);
        * 2 layers of `_ProjectivePETEdgeConv(d_model=128, d_edge=64, k_nn=16)` + SwiGLU FFN;
        * explicit `40d` 12-plane multiplicity-jump & `pi^0`-dipole descriptor `[P3-L2]`.
    """

    def __init__(
        self,
        *,
        d_model: int = 128,
        d_edge: int = 64,
        k_nn: int = 16,
        n_inner: int = 256,
        n_outer: int = 256,
        n_tokens: int = 128,
        out_dim: int = 128,
        dropout: float = 0.06,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.k_nn = int(k_nn)
        self.n_inner = int(n_inner)
        self.n_outer = int(n_outer)
        self.n_raw = self.n_inner + self.n_outer
        self.n_tokens = int(n_tokens)
        self.out_dim = int(out_dim)
        if self.n_raw % self.n_tokens != 0:
            raise ValueError(f"n_raw ({self.n_raw}) must be divisible by n_tokens ({self.n_tokens})")

        self.pix_in_mlp = nn.Sequential(
            nn.Linear(13, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
            nn.SiLU(),
        )
        self.pix_pool_gate = nn.Linear(d_model, 1)
        self.pix_tok_proj = nn.Sequential(
            nn.LayerNorm(d_model + 5),
            nn.Linear(d_model + 5, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 2-layer Zero-MHA Projective PET EdgeConv + Pre-LN Gated SwiGLU
        self.pet_layers = nn.ModuleList(
            [_ProjectivePETEdgeConv(d_model, d_edge=d_edge, k_nn=k_nn) for _ in range(2)]
        )
        self.pet_ffns = nn.ModuleList(
            [_PreLNGatedSwiGLU(d_model, hidden_dim=d_model * 2, gate_init=0.08, dropout=dropout) for _ in range(2)]
        )
        self.tok_out_norm = nn.LayerNorm(d_model)
        self.pool_q = nn.Linear(d_model, 1)

        # 40d 12-Plane Multiplicity-Jump & pi^0-Dipole Descriptor encoder
        self.desc40_proj = nn.Sequential(
            nn.LayerNorm(40),
            nn.Linear(40, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * 2 + 64),
            nn.Linear(d_model * 2 + 64, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    @staticmethod
    def _compute_12plane_dipole_descriptor_40d(
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_valid: torch.Tensor,
        v_anchor: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
    ) -> torch.Tensor:
        """Compute explicit `40d` 12-plane multiplicity-jump & `pi^0`-dipole descriptor `[P3-L2]`."""
        bsz, n_p = pix_plane.shape
        dev = pix_xyz.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if n_p == 0:
                return torch.zeros((bsz, 40), dtype=torch.float32, device=dev)

            v12 = pix_valid.bool() & (pix_plane >= 0) & (pix_plane < 12)
            vf = v12.float()
            pl12 = pix_plane.long().clamp(0, 11)
            em = pix_edep.float().clamp(0.0, 20.0)
            is_2mip = (em >= PIXEL_DOUBLE_MIP_THR).float()

            oh = F.one_hot(pl12, num_classes=12).float() * vf.unsqueeze(-1)  # (B, N, 12)
            cnt = oh.sum(dim=1)                                             # (B, 12)
            log_n = torch.log1p(cnt)                                        # (B, 12)
            dlog_n = log_n[:, 1:] - log_n[:, :-1]                           # (B, 11)
            f_2mip = (oh * is_2mip.unsqueeze(-1)).sum(dim=1) / cnt.clamp_min(1.0)  # (B, 12)
            peak_jump = dlog_n.amax(dim=1, keepdim=True)                    # (B, 1)

            # Transverse coordinates relative to v_anchor_mm
            dx = (pix_xyz[..., 0].float() - v_anchor[:, None, 0].float()).clamp(-150.0, 150.0)
            dy = (pix_xyz[..., 1].float() - v_anchor[:, None, 1].float()).clamp(-150.0, 150.0)
            w_e = vf * (em.clamp_min(0.25))
            m_early = (pl12 < 6).float() * w_e
            m_late = (pl12 >= 6).float() * w_e
            s_early = m_early.sum(dim=1).clamp_min(1e-4)
            s_late = m_late.sum(dim=1).clamp_min(1e-4)
            has_both = ((m_early.sum(dim=1) > 0.1) & (m_late.sum(dim=1) > 0.1)).float()

            cx_e = (m_early * dx).sum(dim=1) / s_early
            cy_e = (m_early * dy).sum(dim=1) / s_early
            cx_l = (m_late * dx).sum(dim=1) / s_late
            cy_l = (m_late * dy).sum(dim=1) / s_late

            dcx = (cx_l - cx_e) * has_both / 20.0
            dcy = (cy_l - cy_e) * has_both / 20.0

            # Recoil-projected SO(2)_z x Z_2 invariant centroid dipole (2d)
            rx = recoil_pt_xy_gev[:, 0].float()
            ry = recoil_pt_xy_gev[:, 1].float()
            r_mag = torch.sqrt(rx * rx + ry * ry + 1e-4)
            has_rec = torch.sigmoid((r_mag - 0.15) * 12.0)
            urx = rx / r_mag
            ury = ry / r_mag
            dip_par = (dcx * urx + dcy * ury).clamp(-5.0, 5.0) * has_rec
            dip_perp = (dcx * ury - dcy * urx).abs().clamp(0.0, 5.0) * has_rec

            # Transverse shower RMS width on planes 0..5 vs 6..11 (2d)
            var_e = (m_early * ((dx - cx_e[:, None]).square() + (dy - cy_e[:, None]).square())).sum(dim=1) / s_early
            var_l = (m_late * ((dx - cx_l[:, None]).square() + (dy - cy_l[:, None]).square())).sum(dim=1) / s_late
            rms_e = torch.sqrt(var_e.clamp_min(0.0) + 1e-4) / 25.0 * (m_early.sum(dim=1) > 0.1).float()
            rms_l = torch.sqrt(var_l.clamp_min(0.0) + 1e-4) / 25.0 * (m_late.sum(dim=1) > 0.1).float()

            desc40 = torch.cat(
                [
                    log_n / 5.0,                             # 12
                    dlog_n / 2.0,                            # 11
                    f_2mip,                                  # 12
                    peak_jump / 2.0,                         # 1
                    torch.stack([dip_par, dip_perp, rms_e.clamp_max(5.0), rms_l.clamp_max(5.0)], dim=-1),  # 4
                ],
                dim=-1,
            )  # (B, 40)
            return torch.nan_to_num(desc40, nan=0.0, posinf=5.0, neginf=-5.0)

    @torch.no_grad()
    def _compute_projective_knn(
        self,
        proj_xyz: torch.Tensor,   # (B, L, 3)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact deterministic `k=16` projective kNN graph on `L=128` tokens (`0/0` NaN-free)."""
        bsz, seq_len, _ = proj_xyz.shape
        pos = proj_xyz.float()
        pw = torch.stack([pos[..., 0], pos[..., 1], 0.35 * pos[..., 2]], dim=-1)
        # Smooth cuBLAS squared distance matrix (B, L, L)
        sq_n = pw.square().sum(dim=-1, keepdim=True)
        dist2 = (sq_n + sq_n.transpose(1, 2) - 2.0 * torch.bmm(pw, pw.transpose(1, 2))).clamp_min(0.0)
        inv_k = (~valid_mask.bool())[:, None, :].expand(-1, seq_len, -1)
        dist2 = dist2.masked_fill(inv_k, 1e6)
        tie = torch.arange(seq_len, device=pos.device, dtype=torch.float32)[None, None, :] * 1e-7
        k_use = min(self.k_nn, seq_len)
        _, knn_idx = torch.topk(dist2 + tie, k=k_use, dim=-1, largest=False)

        flat_idx = knn_idx.reshape(bsz, seq_len * k_use)
        nb_pos = torch.gather(pos, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(bsz, seq_len, k_use, 3)
        rel_xyz = nb_pos - pos.unsqueeze(2)
        rel_r = torch.sqrt(rel_xyz.square().sum(dim=-1, keepdim=True) + 1e-6)
        knn_rel = torch.cat([rel_xyz, rel_r], dim=-1)

        nb_val = torch.gather(valid_mask.bool(), 1, flat_idx).view(bsz, seq_len, k_use)
        knn_valid = valid_mask.bool().unsqueeze(-1) & nb_val
        return knn_idx, knn_rel, knn_valid

    def forward_active(
        self,
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_npix: torch.Tensor,
        pix_valid: torch.Tensor,
        v_anchor: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, l_p = pix_plane.shape
        dev = pix_xyz.device
        if l_p == 0:
            return {
                "z_si_rawpet": torch.zeros((bsz, self.out_dim), dtype=torch.float32, device=dev),
                "desc40": torch.zeros((bsz, 40), dtype=torch.float32, device=dev),
            }

        xyz = pix_xyz.float()
        valid = pix_valid.bool()
        pl = pix_plane.long().clamp(0, 14)
        emip = pix_edep.float().clamp(0.0, 20.0)
        npix = pix_npix.float().clamp(0.0, 64.0)

        dx = (xyz[..., 0] - v_anchor[:, None, 0].float()).clamp(-200.0, 200.0)
        dy = (xyz[..., 1] - v_anchor[:, None, 1].float()).clamp(-200.0, 200.0)
        dz = (xyz[..., 2] - v_anchor[:, None, 2].float()).clamp(-800.0, 800.0)
        r_anc = torch.sqrt(dx * dx + dy * dy + 1e-4)

        # Deterministic annular selection: 256 inner core (r <= 8 mm) + 256 outer annulus (8 < r <= 45 mm)
        tie = torch.arange(l_p, device=dev, dtype=torch.float32)[None, :] * 1e-6
        base_prio = -r_anc - 0.35 * pl.float() + 1.5 * (emip >= 0.45).float() - tie

        in_core_mask = valid & (r_anc <= 8.0)
        in_outer_mask = valid & (r_anc > 8.0) & (r_anc <= 45.0)

        def _select_ring(ring_mask: torch.Tensor, k_target: int) -> tuple[torch.Tensor, torch.Tensor]:
            prio = torch.where(ring_mask, base_prio, torch.full_like(base_prio, -1e6))
            k_take = min(k_target, l_p)
            _, idx = torch.topk(prio, k=k_take, dim=1)
            val = torch.gather(ring_mask, 1, idx)
            if k_take < k_target:
                pad_n = k_target - k_take
                idx = F.pad(idx, (0, pad_n), value=0)
                val = F.pad(val, (0, pad_n), value=False)
            return idx, val

        idx_in, val_in = _select_ring(in_core_mask, self.n_inner)
        idx_out, val_out = _select_ring(in_outer_mask, self.n_outer)

        sel_idx = torch.cat([idx_in, idx_out], dim=1)  # (B, 512)
        val_s = torch.cat([val_in, val_out], dim=1)    # (B, 512) bool

        xyz_s = torch.gather(xyz, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
        dx_s = torch.gather(dx, 1, sel_idx)
        dy_s = torch.gather(dy, 1, sel_idx)
        dz_s = torch.gather(dz, 1, sel_idx)
        r_s = torch.gather(r_anc, 1, sel_idx)
        pl_s = torch.gather(pl, 1, sel_idx)
        em_s = torch.gather(emip, 1, sel_idx)
        np_s = torch.gather(npix, 1, sel_idx)

        # Deterministic projective ray ordering so every 4-hit group is spatially local
        z_den = dz_s.abs() + 50.0
        proj_p = torch.stack([dx_s / z_den, dy_s / z_den, (xyz_s[..., 2] + 2400.0) / 700.0], dim=-1)
        tie_raw = torch.arange(self.n_raw, device=dev, dtype=torch.float32)[None, :] * 1e-6
        sort_key = pl_s.float() * 4.0 + (dx_s / z_den).clamp(-2.0, 2.0) + 0.5 * (dy_s / z_den).clamp(-2.0, 2.0) + tie_raw
        sort_key = torch.where(val_s, sort_key, torch.full_like(sort_key, 1e4) + tie_raw)
        ord_p = torch.argsort(sort_key, dim=1)
        ord_3 = ord_p.unsqueeze(-1).expand(-1, -1, 3)

        xyz_s = torch.gather(xyz_s, 1, ord_3)
        proj_p = torch.gather(proj_p, 1, ord_3)
        dx_s = torch.gather(dx_s, 1, ord_p)
        dy_s = torch.gather(dy_s, 1, ord_p)
        dz_s = torch.gather(dz_s, 1, ord_p)
        r_s = torch.gather(r_s, 1, ord_p)
        pl_s = torch.gather(pl_s, 1, ord_p)
        em_s = torch.gather(em_s, 1, ord_p)
        np_s = torch.gather(np_s, 1, ord_p)
        val_s = torch.gather(val_s, 1, ord_p)

        is_mip = (em_s >= 0.45).float()
        is_dbl = (em_s >= PIXEL_DOUBLE_MIP_THR).float()
        is_core = (r_s <= 8.0).float()

        pf = torch.stack(
            [
                xyz_s[..., 0] / 133.0,
                xyz_s[..., 1] / 98.0,
                (xyz_s[..., 2] + 2400.0) / 700.0,
                dx_s / 25.0,
                dy_s / 25.0,
                dz_s / 150.0,
                pl_s.float() / 14.0,
                torch.log1p(em_s),
                torch.log1p(np_s),
                is_mip,
                is_dbl,
                (r_s / 45.0).clamp(0.0, 4.0),
                is_core,
            ],
            dim=-1,
        )  # (B, 512, 13)
        hp = self.pix_in_mlp(pf) * val_s.to(pf.dtype).unsqueeze(-1)

        # Exact 4:1 gated local pooling -> 128 tokens
        grp = self.n_raw // self.n_tokens
        hp_g = hp.view(bsz, self.n_tokens, grp, self.d_model)
        val_g = val_s.view(bsz, self.n_tokens, grp)
        pos_g = proj_p.view(bsz, self.n_tokens, grp, 3)
        em_g = em_s.view(bsz, self.n_tokens, grp)
        dbl_g = is_dbl.view(bsz, self.n_tokens, grp)
        r_g = r_s.view(bsz, self.n_tokens, grp)

        tok_valid = val_g.any(dim=-1)  # (B, 128)
        g_logits = self.pix_pool_gate(hp_g).squeeze(-1).float().clamp(-12.0, 12.0)
        g_logits = g_logits.masked_fill(~val_g, -1e4)
        g_w = F.softmax(g_logits, dim=-1) * val_g.float()
        g_w = g_w / g_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        hp_pool = (hp_g.float() * g_w.unsqueeze(-1)).sum(dim=2)
        pos_pool = (pos_g.float() * g_w.unsqueeze(-1)).sum(dim=2)
        extra_g = torch.stack(
            [
                val_g.float().sum(dim=-1) / float(grp),
                torch.log1p((em_g * val_g.float()).sum(dim=-1)),
                (dbl_g * val_g.float()).mean(dim=-1),
                (r_g * g_w).sum(dim=-1).clamp(0.0, 100.0) / 45.0,
                pos_pool[..., 2],
            ],
            dim=-1,
        )
        x = self.pix_tok_proj(torch.cat([hp_pool, extra_g], dim=-1)) * tok_valid.float().unsqueeze(-1)

        # 2-layer Zero-MHA Projective PET EdgeConv (k=16 on 128 tokens!)
        knn_idx, knn_rel, knn_valid = self._compute_projective_knn(pos_pool, tok_valid)
        for pet_blk, ffn_blk in zip(self.pet_layers, self.pet_ffns):
            x = pet_blk(x, knn_idx, knn_rel, knn_valid)
            x = ffn_blk(x) * tok_valid.to(x.dtype).unsqueeze(-1)
        x = self.tok_out_norm(x) * tok_valid.to(x.dtype).unsqueeze(-1)

        # Multi-scale gated mean + max pool
        any_t = tok_valid.any(dim=1, keepdim=True)
        safe_t = torch.where(any_t, tok_valid, torch.ones_like(tok_valid))
        q_w = self.pool_q(x.float()).squeeze(-1).clamp(-12.0, 12.0).masked_fill(~safe_t, -1e4)
        a_w = F.softmax(q_w, dim=1) * any_t.float()
        p_mean = (x.float() * a_w.unsqueeze(-1)).sum(dim=1)
        x_for_max = x.float().masked_fill(~tok_valid.unsqueeze(-1), -1e4)
        p_max = torch.where(any_t, x_for_max.amax(dim=1), torch.zeros_like(p_mean))

        # 40d 12-Plane Multiplicity-Jump & pi^0-Dipole Descriptor
        desc40 = self._compute_12plane_dipole_descriptor_40d(
            pix_xyz, pix_plane, pix_edep, pix_valid, v_anchor, recoil_pt_xy_gev
        )
        h_desc = self.desc40_proj(desc40)
        z_si_rawpet = self.out_proj(torch.cat([p_mean, p_max, h_desc.float()], dim=-1)) * any_t.float()
        return {
            "z_si_rawpet": z_si_rawpet,
            "desc40": desc40,
        }


# ---------------------------------------------------------------------------
# 4. Dual-Stream Silicon Encoder (`Stream A` + `Stream B` + DropPath + DualSiFusion)
# ---------------------------------------------------------------------------


class DualStreamSiliconEncoder(nn.Module):
    """Compacted Dual-Stream Silicon Expert (`active_si` only -> `0` FLOPs on `ScintOnly_obs`).

    Unifies Stream A (`AcornRecoilLCAGStreamA`, `128d`) and Stream B (`RawPixelPETMicroJetStreamB`,
    `128d`) via:
      - Anti-co-adaptation Modality DropPath during training (`15%` drop `trk`, `15%` drop `rawpet`,
        `70%` keep both; deterministically OFF in `eval()`);
      - Direct-highway + Pre-LN gated `DualSiFusion -> z_si (B, 256)` so neither stream is attenuated;
      - Dedicated auxiliary heads `f30_trk_cls_head` (`f30_trk_logits7`) & `f30_rawpet_cls_head`
        (`f30_rawpet_logits7`) supervised inside `l_primary` (`0.15 * CE` each on `Front30_obs`).
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        z_dim: int = PHASE2_Z_DIM,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        dropout: float = 0.08,
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.z_dim = int(z_dim)
        self.max_tracklets = int(max_tracklets)
        self.top_k_tokens = int(top_k_tokens)
        self.enable_stream_a = bool(enable_stream_a)
        self.enable_stream_b = bool(enable_stream_b)
        self.drop_stream_prob = float(drop_stream_prob)

        self.stream_a = AcornRecoilLCAGStreamA(
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            max_tracklets=max_tracklets,
            top_k_tokens=top_k_tokens,
            dropout=dropout,
        )
        self.stream_b = RawPixelPETMicroJetStreamB(
            d_model=hidden_dim,
            d_edge=64,
            k_nn=16,
            n_inner=256,
            n_outer=256,
            n_tokens=128,
            out_dim=hidden_dim,
            dropout=dropout,
        )

        # DualSiFusion: direct [z_trk, z_rawpet] highway (256d) + Pre-LN small-init cross-stream interaction
        cat_dim = hidden_dim * 2
        self.dual_in_proj = nn.Linear(cat_dim, z_dim) if cat_dim != z_dim else nn.Identity()
        self.cross_mlp = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim, z_dim),
        )
        self.cross_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.dual_out_norm = nn.LayerNorm(z_dim)

        # Dedicated stream auxiliary linear heads (exact PHASE3_HEAD_SUBSTRINGS names!)
        self.f30_trk_cls_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 7))
        self.f30_rawpet_cls_head = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, 7))

    def _empty_outputs(self, bsz: int, cal_start: torch.Tensor, dev: torch.device) -> dict[str, torch.Tensor]:
        return {
            "embed": torch.zeros((bsz, self.z_dim), dtype=torch.float32, device=dev),
            "z_si_trk": torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev),
            "z_si_rawpet": torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev),
            "f30_trk_logits7": torch.zeros((bsz, 7), dtype=torch.float32, device=dev),
            "f30_rawpet_logits7": torch.zeros((bsz, 7), dtype=torch.float32, device=dev),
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
            "lcag_probs": torch.zeros((bsz, self.top_k_tokens, self.top_k_tokens, LCAG_CLASSES), dtype=torch.float32, device=dev),
            "lcag_stats": torch.zeros((bsz, PHASE3_LCAG_STATS_DIM), dtype=torch.float32, device=dev),
            "fast_mtt_4d": torch.zeros((bsz, 4), dtype=torch.float32, device=dev),
            "desc40": torch.zeros((bsz, 40), dtype=torch.float32, device=dev),
            "acorn_sub_idx": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
            "acorn_sub_valid": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
            "acorn_sub_plane": torch.zeros((bsz, 0), dtype=torch.long, device=dev),
            "acorn_sub_xyz_mm": torch.zeros((bsz, 0, 3), dtype=torch.float32, device=dev),
            "acorn_u_src": torch.zeros((bsz, 0, 24), dtype=torch.float32, device=dev),
            "acorn_v_dst": torch.zeros((bsz, 0, 24), dtype=torch.float32, device=dev),
        }

    def _forward_active(
        self,
        pix_xyz: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep: torch.Tensor,
        pix_npix: torch.Tensor,
        pix_valid: torch.Tensor,
        cal_start: torch.Tensor,
        v_anchor: torch.Tensor,
        recoil_pt_xy_gev: torch.Tensor,
        cal_cov_pt_gev2: torch.Tensor,
        e_cal_sum_gev: torch.Tensor,
        *,
        ablate_stream: str | None = None,
    ) -> dict[str, torch.Tensor]:
        bsz = pix_plane.shape[0]
        dev = pix_xyz.device
        use_a = self.enable_stream_a and (ablate_stream != "trk")
        use_b = self.enable_stream_b and (ablate_stream != "rawpet")

        if use_a:
            out_a = self.stream_a.forward_active(
                pix_xyz,
                pix_plane,
                pix_edep,
                pix_npix,
                pix_valid,
                cal_start,
                recoil_pt_xy_gev,
                cal_cov_pt_gev2,
                e_cal_sum_gev,
            )
            z_trk = out_a["z_si_trk"]
        else:
            out_a = self._empty_outputs(bsz, cal_start, dev)
            z_trk = out_a["z_si_trk"]

        if use_b:
            out_b = self.stream_b.forward_active(
                pix_xyz,
                pix_plane,
                pix_edep,
                pix_npix,
                pix_valid,
                v_anchor,
                recoil_pt_xy_gev,
            )
            z_pet = out_b["z_si_rawpet"]
            desc40 = out_b["desc40"]
        else:
            z_pet = torch.zeros((bsz, self.hidden_dim), dtype=torch.float32, device=dev)
            desc40 = torch.zeros((bsz, 40), dtype=torch.float32, device=dev)

        # Dedicated stream auxiliary logits on un-dropped embeddings (supervised on Front30_obs)
        f30_trk_logits7 = self.f30_trk_cls_head(z_trk) if use_a else torch.zeros((bsz, 7), dtype=torch.float32, device=dev)
        f30_rawpet_logits7 = self.f30_rawpet_cls_head(z_pet) if use_b else torch.zeros((bsz, 7), dtype=torch.float32, device=dev)

        # Anti-co-adaptation Modality DropPath during training (15% drop trk, 15% drop rawpet, 70% both)
        z_trk_eff = z_trk
        z_pet_eff = z_pet
        if self.training and use_a and use_b and self.drop_stream_prob > 0.0:
            p_d = self.drop_stream_prob
            inv_keep = 1.0 / max(1.0 - p_d, 1e-4)
            u = torch.rand((bsz, 1), device=dev, dtype=z_trk.dtype)
            drop_a = u < p_d
            drop_b = (u >= p_d) & (u < 2.0 * p_d)
            m_a = torch.where(drop_a, torch.zeros_like(u), torch.where(drop_b, torch.full_like(u, inv_keep), torch.ones_like(u)))
            m_b = torch.where(drop_b, torch.zeros_like(u), torch.where(drop_a, torch.full_like(u, inv_keep), torch.ones_like(u)))
            z_trk_eff = z_trk * m_a
            z_pet_eff = z_pet * m_b

        z_cat = self.dual_in_proj(torch.cat([z_trk_eff, z_pet_eff], dim=-1))
        z_si = self.dual_out_norm(z_cat + self.cross_gate * self.cross_mlp(z_cat))

        res = dict(out_a)
        res["embed"] = z_si
        res["z_si_trk"] = z_trk
        res["z_si_rawpet"] = z_pet
        res["f30_trk_logits7"] = f30_trk_logits7
        res["f30_rawpet_logits7"] = f30_rawpet_logits7
        res["desc40"] = desc40
        return res

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        recoil_pt_xy_gev: torch.Tensor,
        cal_cov_pt_gev2: torch.Tensor,
        e_cal_sum_gev: torch.Tensor,
        ablate_stream: str | None = None,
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
        v_anchor = batch["v_anchor_mm"] if "v_anchor_mm" in batch else cal_start

        # Bitwise-identical active-silicon compaction: 0 FLOPs on ScintOnly_obs!
        active_si = pix_valid.sum(dim=1) >= 2
        if not active_si.any():
            return self._empty_outputs(bsz, cal_start, dev)

        if not active_si.all():
            idx_act = torch.nonzero(active_si, as_tuple=False).squeeze(-1)
            sub_out = self._forward_active(
                pix_xyz.index_select(0, idx_act),
                pix_plane.index_select(0, idx_act),
                pix_edep.index_select(0, idx_act),
                pix_npix.index_select(0, idx_act),
                pix_valid.index_select(0, idx_act),
                cal_start.index_select(0, idx_act),
                v_anchor.index_select(0, idx_act),
                recoil_pt_xy_gev.index_select(0, idx_act),
                cal_cov_pt_gev2.index_select(0, idx_act),
                e_cal_sum_gev.index_select(0, idx_act),
                ablate_stream=ablate_stream,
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

        return self._forward_active(
            pix_xyz,
            pix_plane,
            pix_edep,
            pix_npix,
            pix_valid,
            cal_start,
            v_anchor,
            recoil_pt_xy_gev,
            cal_cov_pt_gev2,
            e_cal_sum_gev,
            ablate_stream=ablate_stream,
        )


# ---------------------------------------------------------------------------
# 5. Shared SALLY Nuisance-Tangent Supervision Helper (`E_scale`, `charm_norm`, `pix_eff`)
# ---------------------------------------------------------------------------


def _compute_sally_aux_loss(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
) -> torch.Tensor | None:
    if ("sally_tangents" not in out) or ("label_4" not in batch):
        return None
    sally_pred = out["sally_tangents"]
    dev = sally_pred.device
    bsz = sally_pred.shape[0]
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        y4 = batch["label_4"].long().to(dev).reshape(bsz)
        ch = (
            batch["charm_flag"].float().to(dev).reshape(bsz)
            if "charm_flag" in batch
            else torch.zeros(bsz, device=dev)
        )
        # (a) E_scale tangent
        if "init_e_gev" in batch:
            e_nu = batch["init_e_gev"].float().to(dev).reshape(bsz).clamp_min(1.0)
            t_esc = ((torch.log(e_nu) - 5.5) * 0.35).clamp(-3.0, 3.0)
        elif "true_bar_edep_mev_sum" in batch:
            e_bar = (batch["true_bar_edep_mev_sum"].float().to(dev).reshape(bsz) / 1000.0).clamp_min(0.1)
            t_esc = ((torch.log(e_bar) - 2.0) * 0.35).clamp(-3.0, 3.0)
        else:
            t_esc = torch.zeros(bsz, device=dev)

        # (b) charm_norm tangent (background + Front30 tau)
        is_bg = (y4 != 2).float()
        t_charm = is_bg * (1.0 * ch - 0.08 * (1.0 - ch))

        # (c) pix_eff tangent (silicon cluster multiplicity on Front30_obs)
        has_f30 = (
            batch["has_front30_obs"].float().to(dev).reshape(bsz)
            if "has_front30_obs" in batch
            else (batch["o_route"].to(dev)[:, 0] > 0.5).float()
        )
        if "n_kept_clusters" in batch:
            n_cl = batch["n_kept_clusters"].float().to(dev).reshape(bsz).clamp_min(0.0)
        elif "pix_valid" in batch:
            n_cl = batch["pix_valid"].to(dev).float().sum(dim=1).clamp_min(0.0)
        else:
            n_cl = torch.zeros(bsz, device=dev)
        t_pix = has_f30 * ((torch.log1p(n_cl) - 5.0) * 0.25).clamp(-3.0, 3.0)

        true_tangents = torch.stack([t_esc, t_charm, t_pix], dim=-1)  # (B, 3)
        return sally_tangent_mse_loss(sally_pred.float(), true_tangents, sample_weight=None)


# ---------------------------------------------------------------------------
# 6. Shared Base Spine for `PinpointGen5UnifiedNet` (`E4-A..E`) & `SpConvLCARawPETNet` (`E4-F`)
# ---------------------------------------------------------------------------


class _Phase3DualSiSpConvBase(Phase3ModelInterface):
    """Shared Zero-MHA SpConv/NuGraph2 + Dual-Si (`Stream A` + `Stream B`) + SALLY Base."""

    def __init__(
        self,
        *,
        scheme_id: str,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        use_pretrained_e1: bool = True,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
    ) -> None:
        super().__init__(scheme_id=scheme_id, z_dim=z_dim)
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
        self.spec_encoder = SpectrometerInBoreEncoder(d_model=128, out_dim=z_dim, dropout=dropout)
        self.si_encoder = DualStreamSiliconEncoder(
            hidden_dim=128,
            z_dim=z_dim,
            max_tracklets=96,
            top_k_tokens=20,
            dropout=min(dropout, 0.08),
            enable_stream_a=enable_stream_a,
            enable_stream_b=enable_stream_b,
            drop_stream_prob=drop_stream_prob,
        )
        self.base_fusion = GatedResidualMultimodalFusion(
            z_dim=z_dim,
            route_dim=route_dim,
            lcag_dim=PHASE3_LCAG_STATS_DIM,
            nomad_dim=8,
            dropout=dropout,
        )

        # Head A + Calibrated SALLY Tangents + Front30 Aux + Decoupled PV/SV
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + route_dim),
            nn.Linear(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + route_dim, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.proj_logits7 = nn.Linear(z_dim, 7)
        self.proj_proc5 = nn.Linear(z_dim, 5)
        self.proj_charm = nn.Linear(z_dim, 1)

        self.sally_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + route_dim, 128),
            nn.SiLU(),
            nn.Linear(128, PHASE3_SALLY_DIM),
        )

        self.f30_cls_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4),
            nn.Linear(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim, 7),
        )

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
            nn.LayerNorm(z_dim * 2 + route_dim + PHASE3_LCAG_STATS_DIM),
            nn.Linear(z_dim * 2 + route_dim + PHASE3_LCAG_STATS_DIM, 128),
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

    @property
    def enable_stream_a(self) -> bool:
        return self.si_encoder.enable_stream_a

    @enable_stream_a.setter
    def enable_stream_a(self, value: bool) -> None:
        self.si_encoder.enable_stream_a = bool(value)

    @property
    def enable_stream_b(self) -> bool:
        return self.si_encoder.enable_stream_b

    @enable_stream_b.setter
    def enable_stream_b(self, value: bool) -> None:
        self.si_encoder.enable_stream_b = bool(value)

    def cal_coadapt_parameters(self) -> list[nn.Parameter]:
        if not self.use_pretrained_e1:
            return []
        return list(self.cal_encoder.e1_cal.parameters())

    def set_cal_coadapt_frozen(self, frozen: bool) -> None:
        if not self.use_pretrained_e1:
            return
        for p in self.cal_encoder.e1_cal.parameters():
            p.requires_grad_(not frozen)
        self.cal_encoder.e1_cal.eval() if frozen else self.cal_encoder.e1_cal.train()

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        """Explicit shared-trunk parameter groups excluding ALL dedicated task heads.

        Decouples `"si_stream_a"` and `"si_stream_b"` so Stream A auxiliary losses (Acorn DML,
        tracker, LCAG) NEVER throttle primary classification gradients into Stream B!
        """
        groups: dict[str, list[nn.Parameter]] = {
            "cal_encoder": [],
            "si_stream_a": [],
            "si_stream_b": [],
            "spec_encoder": [],
            "fusion": [],
        }
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(hs in name for hs in UNIFIED_HEAD_SUBSTRINGS):
                continue
            if name.startswith("cal_encoder."):
                groups["cal_encoder"].append(p)
            elif name.startswith("si_encoder.stream_a."):
                groups["si_stream_a"].append(p)
            elif name.startswith("si_encoder.stream_b."):
                groups["si_stream_b"].append(p)
            elif name.startswith("spec_encoder."):
                groups["spec_encoder"].append(p)
            else:
                groups["fusion"].append(p)
        return {k: v for k, v in groups.items() if len(v) > 0}

    def _run_shared_trunk(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ablate_stream: str | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor], torch.Tensor]:
        o_route = batch["o_route"].float()
        cal_out = self.cal_encoder(batch)
        z_cal = cal_out["embed"]

        si_out = self.si_encoder(
            batch,
            recoil_pt_xy_gev=cal_out["pt_had_gev"],
            cal_cov_pt_gev2=cal_out["cov_pt_gev2"],
            e_cal_sum_gev=cal_out["e_cal_sum_gev"],
            ablate_stream=ablate_stream,
        )
        z_si = si_out["embed"]
        lcag_stats = si_out["lcag_stats"]

        spec_out = self.spec_encoder(batch)
        z_spec = spec_out["embed"]

        z_base = self.base_fusion(
            z_cal=z_cal,
            z_si=z_si,
            z_spec=z_spec,
            o_route=o_route,
            lcag_stats=lcag_stats,
            nomad_feat=cal_out["nomad_feat"].float(),
        )
        return cal_out, si_out, spec_out, z_base

    def _assemble_outputs(
        self,
        batch: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        si_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        z_fuse: torch.Tensor,
        z_f30_ctx: torch.Tensor,
        extra_out: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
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
        has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5)
        has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else has_f30.float()

        z_cal = cal_out["embed"]
        z_si = si_out["embed"]
        z_spec = spec_out["embed"]
        lcag_stats = si_out["lcag_stats"]
        fast_mtt = si_out["fast_mtt_4d"]

        # Head A + SALLY + Front30 Aux
        h_cls = self.cls_stem(
            torch.cat(
                [z_fuse, z_si, lcag_stats.to(z_fuse.dtype), fast_mtt.to(z_fuse.dtype), o_route.to(z_fuse.dtype)],
                dim=-1,
            )
        )
        logits7 = self.proj_logits7(h_cls).float()
        proc5_logits = self.proj_proc5(h_cls).float()
        charm_logit = self.proj_charm(h_cls).float().squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            sally_tangents = 6.0 * torch.tanh(
                self.sally_head(torch.cat([z_fuse.float(), z_si.float(), o_route.float()], dim=-1)) / 6.0
            )

        f30_logits7 = self.f30_cls_head(
            torch.cat(
                [z_si, z_f30_ctx, lcag_stats.to(z_si.dtype), fast_mtt.to(z_si.dtype)],
                dim=-1,
            )
        ).float()

        # Regime-appropriate PV/SV (Billoir + Plane-Z on Front30_obs when Stream A active; neural PV otherwise)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            anchor_norm = torch.stack(
                [
                    v_anchor[:, 0] / 150.0,
                    v_anchor[:, 1] / 150.0,
                    (v_anchor[:, 2] + 2400.0) / 700.0,
                    has_si,
                ],
                dim=-1,
            )
            pv_si_raw = self.pv_head_si(torch.cat([z_si.float(), z_fuse.float(), o_route.float(), anchor_norm], dim=-1))
            pv_sc_raw = self.pv_head_scint(torch.cat([z_cal.float(), z_fuse.float(), o_route.float(), anchor_norm], dim=-1))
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

            sv_raw = self.sv_head(
                torch.cat([z_si.float(), z_fuse.float(), o_route.float(), lcag_stats.float()], dim=-1)
            )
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
            "f30_trk_logits7": si_out["f30_trk_logits7"].float(),
            "f30_rawpet_logits7": si_out["f30_rawpet_logits7"].float(),
            "sally_tangents": sally_tangents,
            "v_pv_mm": v_pv_mm,
            "base_scale_pv_mm": base_scale_pv_mm,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "z_fuse": z_fuse,
            "z_cal": z_cal,
            "z_si": z_si,
            "z_si_trk": si_out["z_si_trk"],
            "z_si_rawpet": si_out["z_si_rawpet"],
            "z_spec": z_spec,
            "lcag_stats": lcag_stats,
            "fast_mtt_4d": fast_mtt,
            # Calorimeter E1-E aux keys
            "cal_e_hat_grid": cal_out["e_hat_grid"],
            "cal_e_hat_sum_mev": cal_out["e_hat_sum_mev"],
            "cal_sat_mask_grid": cal_out["sat_mask_grid"],
            "cal_e_cal_sum_gev": cal_out["e_cal_sum_gev"],
            "cal_kin_vec_pred": cal_out["kin_vec_pred"],
            "cal_cov_pt_gev2": cal_out["cov_pt_gev2"],
            "cal_cos_philH": cal_out["cos_philH"],
            "cal_pt_had_gev": cal_out["pt_had_gev"],
            # Silicon + Acorn + Bayes-LCAG aux keys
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
            "si_lcag_probs": si_out["lcag_probs"],
            "acorn_sub_idx": si_out["acorn_sub_idx"],
            "acorn_sub_valid": si_out["acorn_sub_valid"],
            "acorn_sub_plane": si_out["acorn_sub_plane"],
            "acorn_sub_xyz_mm": si_out["acorn_sub_xyz_mm"],
            "acorn_u_src": si_out["acorn_u_src"],
            "acorn_v_dst": si_out["acorn_v_dst"],
        }
        if extra_out is not None:
            out.update(extra_out)
        return self.finalize_phase2_outputs(out, batch)

    def _compute_base_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Shared Phase 3 aux losses: `e1_desat`, `e1_kin`, `e2_acorn_dml`, `e2_track`, `e2_lcag_focal`, `e4_sally`."""
        aux: dict[str, torch.Tensor] = {}

        if any(p.requires_grad for p in self.cal_encoder.e1_cal.parameters()):
            if "true_bar_edep_grid" in batch or "bar_true_edep_mev" in batch or "true_bar_edep_mev_sum" in batch:
                l_desat = compute_dampe_desat_loss(out, batch, sample_weight=None)
                if l_desat.requires_grad:
                    aux["e1_desat"] = l_desat
            if any(k in batch for k in ("true_p_vis_x_gev", "true_p_vis_gev")):
                l_kin = compute_kinematic_nomad_loss(out, batch, sample_weight=None, enable_eh_loss=True)
                if l_kin.requires_grad:
                    aux["e1_kin"] = l_kin

        if self.enable_stream_a:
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

        l_sally = _compute_sally_aux_loss(out, batch)
        if l_sally is not None and l_sally.requires_grad:
            aux["e4_sally"] = l_sally

        return aux


# ---------------------------------------------------------------------------
# 7. Flagship Phase 3 Model: `PinpointGen5UnifiedNet` (`E4-A..E`)
# ---------------------------------------------------------------------------


class PinpointGen5UnifiedNet(_Phase3DualSiSpConvBase):
    """Phase 3 Flagship (`E4-A..E`): `Pinpoint-Gen5-Unified` (`SpConv-RegimeMoE-PVSi`).

    Unifies:
      - `EC-2` Zero-MHA `SpConvNuGraph2CalEncoder` + `GatedResidualMultimodalFusion`
      - Dual-Stream Silicon Expert $E_1$ (`AcornRecoilLCAGStreamA` + `RawPixelPETMicroJetStreamB`
        + `C4` Bayes-shifted `24d` `LCAG` + `EC-3` Plane-Z Refiner + FP32 closed-form `FastMTT_4d`)
      - `EC-6` Deterministic Pure-Observable Top-2 4-Regime Specialist MoE Spine (`E1..E4`)
      - `EC-5` Calibrated `3d` `SALLY` Nuisance Tangents (`E_scale`, `charm_norm`, `pix_eff`)
    `~7.6M` params, `<= 6.8 GiB` peak VRAM at `bs=128`, `0` `MultiheadAttention`.
    """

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
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
    ) -> None:
        super().__init__(
            scheme_id="E4-Unified",
            seed=seed,
            cal_ckpt_path=cal_ckpt_path,
            use_pretrained_e1=use_pretrained_e1,
            z_dim=z_dim,
            route_dim=route_dim,
            dropout=dropout,
            min_scale_mm=min_scale_mm,
            enable_stream_a=enable_stream_a,
            enable_stream_b=enable_stream_b,
            drop_stream_prob=drop_stream_prob,
        )
        nex_dim = int(self.cal_encoder.nexus_dim)  # 128
        exp_hid = 384

        # 4 Observable Specialist Experts (`EC-6` Winner Donor)
        # E1: Front30_obs (Dual-Si + Bayes-LCAG + FastMTT + kinematics)
        self.expert_e1_front30 = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + 5),
            nn.Linear(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + 5, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        # E2: Interm150_obs (early 18 stations sandwich shower-start + silicon activity)
        self.e2_early_conv = PreLNResGate1D(nex_dim, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.expert_e2_interm = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + nex_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + nex_dim * 2 + route_dim, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        # E3: ScintOnly_obs (deep 54-station multi-dilation EM/hadronic cascade + NOMAD)
        self.e3_deep_1 = PreLNResGate1D(nex_dim, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.e3_deep_2 = PreLNResGate1D(nex_dim, kernel_size=5, dilation=2, gate_init=0.10, dropout=dropout)
        self.e3_pool_q = nn.Linear(nex_dim, 2)
        self.expert_e3_scint = nn.Sequential(
            nn.LayerNorm(z_dim + nex_dim * 3 + 13),
            nn.Linear(z_dim + nex_dim * 3 + 13, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        # E4: InBore-Muon_obs (sagitta q/p + OS dimuon CR + NOMAD recoil)
        self.expert_e4_inbore = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + 24 + 13),
            nn.Linear(z_dim * 2 + 24 + 13, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )

        self.moe_res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.top2_router = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim),
            nn.Linear(z_dim + route_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        self.expert_aux_cls_heads = nn.ModuleList([nn.Linear(z_dim, 7) for _ in range(4)])

        _assert_zero_mha(self, "PinpointGen5UnifiedNet")

    @staticmethod
    def _deterministic_top2_mask(batch: Mapping[str, torch.Tensor], o_route: torch.Tensor) -> torch.Tensor:
        """Pure-observable deterministic Top-2 active specialist mask `(B, 4)` (exact 2 experts/event)."""
        has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5)
        reg_id = (
            batch["regime_obs_id"].long().clamp(0, 3)
            if "regime_obs_id" in batch
            else torch.where(has_f30, 0, torch.where(o_route[:, 3] > 0.5, 3, 2)).long()
        )
        mask = F.one_hot(reg_id, num_classes=4).bool()
        has_inb = o_route[:, 3] > 0.5
        has_i150 = o_route[:, 1] > 0.5
        sec = torch.where(
            (reg_id != 3) & has_inb,
            torch.full_like(reg_id, 3),
            torch.where(
                reg_id == 3,
                torch.where(
                    has_f30,
                    torch.zeros_like(reg_id),
                    torch.where(has_i150, torch.ones_like(reg_id), torch.full_like(reg_id, 2)),
                ),
                torch.where(reg_id == 2, torch.full_like(reg_id, 3), torch.full_like(reg_id, 2)),
            ),
        )
        return mask | F.one_hot(sec, num_classes=4).bool()

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ablate_stream: str | None = None,
    ) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device

        cal_out, si_out, spec_out, z_base = self._run_shared_trunk(batch, ablate_stream=ablate_stream)
        z_si = si_out["embed"]
        z_spec = spec_out["embed"]
        lcag_stats = si_out["lcag_stats"]
        fast_mtt = si_out["fast_mtt_4d"]
        st_h = cal_out["nexus_tokens"]  # (B, 54, 128)

        kin_vec = cal_out.get("kin_vec_pred", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float() / 10.0
        nomad_f = cal_out.get("nomad_feat", torch.zeros((bsz, 8), dtype=torch.float32, device=dev)).float()
        if nomad_f.shape[-1] < 8:
            nomad_f = F.pad(nomad_f, (0, 8 - nomad_f.shape[-1]))
        elif nomad_f.shape[-1] > 8:
            nomad_f = nomad_f[:, :8]
        kin_nomad_13 = torch.cat([kin_vec, nomad_f], dim=-1)  # (B, 13)

        # 4 Observable Specialist Experts
        z_e1 = self.expert_e1_front30(
            torch.cat(
                [z_base, z_si, lcag_stats.to(z_base.dtype), fast_mtt.to(z_base.dtype), kin_vec.to(z_base.dtype)],
                dim=-1,
            )
        )
        st_early = self.e2_early_conv(st_h[:, :18, :])
        e2_st_pool = torch.cat([st_early.mean(dim=1), st_early.amax(dim=1)], dim=-1)
        z_e2 = self.expert_e2_interm(
            torch.cat([z_base, z_si, e2_st_pool.to(z_base.dtype), o_route.to(z_base.dtype)], dim=-1)
        )
        st_deep = self.e3_deep_2(self.e3_deep_1(st_h))
        w_e3 = torch.softmax(self.e3_pool_q(st_deep), dim=1)
        p_e3 = torch.einsum("bsk,bsd->bkd", w_e3, st_deep).reshape(bsz, -1)
        e3_pool = torch.cat([p_e3, st_deep.amax(dim=1)], dim=-1)
        z_e3 = self.expert_e3_scint(
            torch.cat([z_base, e3_pool.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )
        spec_f = batch["spec_feat"].float() if "spec_feat" in batch else torch.zeros((bsz, 24), dtype=torch.float32, device=dev)
        if spec_f.shape[-1] < 24:
            spec_f = F.pad(spec_f, (0, 24 - spec_f.shape[-1]))
        elif spec_f.shape[-1] > 24:
            spec_f = spec_f[:, :24]
        z_e4 = self.expert_e4_inbore(
            torch.cat([z_base, z_spec, spec_f.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )

        experts_stack = torch.stack([z_e1, z_e2, z_e3, z_e4], dim=1)  # (B, 4, z_dim)
        expert_logits7 = torch.stack(
            [self.expert_aux_cls_heads[i](z_base + self.moe_res_gate * experts_stack[:, i, :]) for i in range(4)],
            dim=1,
        )  # (B, 4, 7)

        # Deterministic pure-observable Top-2 gating
        top2_mask = self._deterministic_top2_mask(batch, o_route)
        r_logits = self.top2_router(torch.cat([z_base, o_route.to(z_base.dtype)], dim=-1)).float()
        r_logits = r_logits.masked_fill(~top2_mask, -1e4)
        top2_weights = F.softmax(r_logits, dim=-1).to(z_base.dtype)
        z_moe_delta = torch.einsum("be,bed->bd", top2_weights, experts_stack)
        z_fuse = z_base + self.moe_res_gate * z_moe_delta
        z_f30_ctx = z_base + self.moe_res_gate * z_e1

        return self._assemble_outputs(
            batch,
            cal_out,
            si_out,
            spec_out,
            z_fuse,
            z_f30_ctx,
            extra_out={
                "moe_top2_weights": top2_weights,
                "expert_logits7": expert_logits7,
            },
        )

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aux = self._compute_base_aux_losses(out, batch)

        # Dedicated per-regime specialist auxiliary CE losses (RN-LA consistent when rn_log_u7 present!)
        if "expert_logits7" in out and "label_4" in batch:
            exp_lg = out["expert_logits7"]  # (B, 4, 7)
            dev = exp_lg.device
            y4 = batch["label_4"].long().to(dev)
            y7 = batch["label_7"].long().to(dev) if "label_7" in batch else y4
            o_route = batch["o_route"].to(dev)
            reg_id = (
                batch["regime_obs_id"].long().to(dev).clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(o_route[:, 0] > 0.5, 0, torch.where(o_route[:, 3] > 0.5, 3, 2)).long()
            )
            has_inb = (o_route[:, 3] > 0.5) if o_route.shape[1] >= 4 else (reg_id == 3)
            rn_shift = batch["rn_log_u7"].float().to(dev) if "rn_log_u7" in batch else None
            spec_losses = []
            for e_idx in range(4):
                m_e = has_inb if e_idx == 3 else (reg_id == e_idx)
                if m_e.any():
                    lg_e = exp_lg[m_e, e_idx, :].float()
                    if rn_shift is not None:
                        lg_e = lg_e + rn_shift[m_e]
                    spec_losses.append(
                        menon_logit_adjusted_ce(
                            lg_e,
                            y7[m_e],
                            marginal_7_to_4=True,
                            label_4=y4[m_e],
                            tau_adjust=0.0,
                        )
                    )
            if spec_losses:
                aux["e4_expert_spec"] = sum(spec_losses) / float(len(spec_losses))

        return aux


# ---------------------------------------------------------------------------
# 8. Zero-MHA Single-Spine Backup & Ensemble Partner: `SpConvLCARawPETNet` (`E4-F`)
# ---------------------------------------------------------------------------


class SpConvLCARawPETNet(_Phase3DualSiSpConvBase):
    """Phase 3 `E4-F` (`SpConvLCARawPET`): 100% Zero-Transformer Single-Spine Unified Model.

    Shares the exact `SpConvNuGraph2` trunk + `Dual-Si (Stream A + Stream B)` + `GatedResidualMultimodalFusion`
    + `C4` Bayes-LCAG + `FastMTT_4d` + `SALLY` without the 4-Regime MoE spine, serving as both
    a lean zero-Transformer backup and a heterogeneous ensemble partner for `PinpointGen5UnifiedNet`.
    """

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
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
    ) -> None:
        super().__init__(
            scheme_id="E4-F",
            seed=seed,
            cal_ckpt_path=cal_ckpt_path,
            use_pretrained_e1=use_pretrained_e1,
            z_dim=z_dim,
            route_dim=route_dim,
            dropout=dropout,
            min_scale_mm=min_scale_mm,
            enable_stream_a=enable_stream_a,
            enable_stream_b=enable_stream_b,
            drop_stream_prob=drop_stream_prob,
        )
        _assert_zero_mha(self, "SpConvLCARawPETNet")

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ablate_stream: str | None = None,
    ) -> dict[str, torch.Tensor]:
        cal_out, si_out, spec_out, z_base = self._run_shared_trunk(batch, ablate_stream=ablate_stream)
        return self._assemble_outputs(
            batch,
            cal_out,
            si_out,
            spec_out,
            z_fuse=z_base,
            z_f30_ctx=z_base,
        )

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        return self._compute_base_aux_losses(out, batch)


# ---------------------------------------------------------------------------
# 9. Canonical Factory Functions
# ---------------------------------------------------------------------------


def build_unified_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    use_pretrained_e1: bool = True,
    dropout: float = 0.10,
    enable_stream_a: bool = True,
    enable_stream_b: bool = True,
    drop_stream_prob: float = 0.15,
) -> PinpointGen5UnifiedNet:
    """Canonical factory for Phase 3 Flagship `Pinpoint-Gen5-Unified` (`E4-A..E`)."""
    return PinpointGen5UnifiedNet(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        use_pretrained_e1=use_pretrained_e1,
        dropout=dropout,
        enable_stream_a=enable_stream_a,
        enable_stream_b=enable_stream_b,
        drop_stream_prob=drop_stream_prob,
    )


def build_e4f_zero_mha_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    use_pretrained_e1: bool = True,
    dropout: float = 0.10,
    enable_stream_a: bool = True,
    enable_stream_b: bool = True,
    drop_stream_prob: float = 0.15,
) -> SpConvLCARawPETNet:
    """Canonical factory for Phase 3 `E4-F` `0`-MHA `SpConvLCARawPETNet`."""
    return SpConvLCARawPETNet(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        use_pretrained_e1=use_pretrained_e1,
        dropout=dropout,
        enable_stream_a=enable_stream_a,
        enable_stream_b=enable_stream_b,
        drop_stream_prob=drop_stream_prob,
    )


__all__ = [
    "AcornRecoilLCAGStreamA",
    "DualStreamSiliconEncoder",
    "PinpointGen5UnifiedNet",
    "RawPixelPETMicroJetStreamB",
    "RecoilWeakDecayLCAGV3",
    "SALLY_NUISANCE_NAMES",
    "SpConvLCARawPETNet",
    "UNIFIED_HEAD_SUBSTRINGS",
    "build_e4f_zero_mha_model",
    "build_unified_model",
    "compute_closed_form_fastmtt_4d",
]
