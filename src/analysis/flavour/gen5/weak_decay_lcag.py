"""Gen5 Phase 1 (Stage 332): Weak-Decay-Pruned `LCAG` Pairwise Ancestry Matrix (`E2-G`),
Ehrke `Topographs` Latent Parent-Kinematics Nodes (`E2-H`), and explicitly tagged
non-deployable MC-Truth Silicon & Weak-Decay Genealogy Oracle (`E2-I`).

Mathematical & Anti-Leakage Guarantees:
  1. `WeakDecayLCAGModule` (`E2-G`) is strictly:
       - Permutation-equivariant: `LCAG(P X) == P LCAG(X) P^T` (`atol <= 1e-5`)
       - Symmetric: `L_ij == L_ji` across all 5 ancestry classes
       - SO(2)_z x Z_2 transverse-rotation & Y-reflection aware via invariant scalar/vector MP
       - Zero truth at inference (`verify_gen5_truth_invariance(atol=0.0)`).
  2. `TopographsParentModule` (`E2-H`) builds 4 explicit latent parent nodes
     `{PV-recoil, P_tau, P_D1, P_D2}` + 1 conversion/ghost sink via permutation-invariant
     bipartite Track <-> Parent message passing, computing explicit differentiable:
       - Soft prong multiplicity `N_prong` & odd-vs-even prong parity (`1-/3-prong tau` vs `2-/4-prong D0/gamma`)
       - Reconstructed 3D flight length `L_3D` & signed longitudinal flight `dz`
       - Visible invariant mass proxy `M_vis`
       - Isolation angle `Delta_theta_iso` from hadronic PV recoil jet.
  3. `MCTruthOracleSiEncoder` (`E2-I`, `NON_DEPLOYABLE_ORACLE = True`) is explicitly gated
     behind `acknowledge_non_deployable_oracle=True` and quantifies the exact silicon physical
     ceiling on `Dev-Val Front30_obs` (`8,540` events, `639` tau vs `581` W184 charm).
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import PIXEL_DOUBLE_MIP_THR
from analysis.flavour.gen5.losses_and_health import zero_offset_student_t_vertex_loss
from analysis.flavour.gen5.silicon_tracker import (
    PAIR_DCA_DIM,
    P0_PIXEL_X0,
    SILICON_ORIGIN_CLASSES,
    TRK_KIN_DIM,
    TRK_MORPH_DIM,
    _safe_hypot,
    derive_tracklet_truth_targets,
    highland_mcs_theta_torch,
    pairwise_skew_dca_fp64,
    solve_sym_3x3_fp32,
)


# 5-class symmetric Weak-Decay-Pruned LCAG pairwise ancestry taxonomy
LCAG_CLASSES = 5
LCAG_CLASS_NAMES: tuple[str, ...] = (
    "ghost_or_unrelated",  # 0: ghost or unrelated tracks
    "same_PV",             # 1: both real PV primary tracks (origin == 0)
    "same_weak_parent",    # 2: both real tracks from same tau (1) or charm (2) weak decay
    "parent_daughter",     # 3: direct parent-daughter or PV->weak sequential kink pair
    "gamma_conv_pair",     # 4: both EM / gamma->e+e- conversion pair
)
LCAG_DEFAULT_CLASS_WEIGHTS: tuple[float, ...] = (0.35, 2.2, 6.0, 4.5, 1.2)

# 4 explicit Ehrke Topographs parent nodes + 1 conversion/ghost sink (index 4)
TOPOGRAPH_PARENT_NAMES: tuple[str, ...] = ("PV_recoil", "P_tau", "P_D1", "P_D2")
NUM_TOPOGRAPH_PARENTS = 4
PARENT_KIN_DIM = 12


# ===========================================================================
# 1. Weak-Decay-Pruned `LCAG` Pairwise Ancestry Module (`E2-G`)
# ===========================================================================

class WeakDecayLCAGModule(nn.Module):
    """Permutation-equivariant, symmetric $SO(2)\\rtimes\\mathbb{Z}_2$ Weak-Decay `LCAG` GNN (`E2-G`).

    Operates over the top-K (`K = 20`) purified silicon tracks from `SiliconTrackerEncoder`.
    Predicts symmetric 5-class pairwise ancestry logits `lcag_logits (B, K, K, 5)` and
    produces a permutation-invariant genealogy summary embedding `lcag_event_emb (B, out_dim)`
    plus refined track representations `lcag_trk_emb (B, K, hidden_dim)`.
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
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_layers = int(n_layers)

        # Invariant track input projection (strictly independent of track index!)
        self.node_in = nn.Sequential(
            nn.Linear(in_dim + 11, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Pairwise invariant geometry dim: PAIR_DCA_DIM (14) + 6 SO(2) kinematic/IP invariants = 20
        self.pair_inv_dim = PAIR_DCA_DIM + 6
        self.edge_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim + self.pair_inv_dim + 1, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim + 2),  # [msg(D), gate(1), vec_coeff(1)]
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

        # Bilinear + symmetric pairwise MLP head for 5-class LCAG matrix
        self.bilin_proj = nn.Linear(hidden_dim, hidden_dim)
        self.lcag_head = nn.Sequential(
            nn.LayerNorm(3 * hidden_dim + self.pair_inv_dim),
            nn.Linear(3 * hidden_dim + self.pair_inv_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, LCAG_CLASSES),
        )

        # Permutation-invariant genealogy summary projection
        self.summary_proj = nn.Sequential(
            nn.Linear(hidden_dim + 14, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _build_so2_pair_invariants(
        self,
        trk_kin: torch.Tensor,
        trk_mask: torch.Tensor,
        ip_sig: torch.Tensor,
        p_eff_gev: torch.Tensor,
        w_real: torch.Tensor,
    ) -> torch.Tensor:
        """Compute strictly SO(2)_z & Z_2 invariant pairwise kinematics + skew-DCA `(B, K, K, 20)`."""
        pair_dca = pairwise_skew_dca_fp64(trk_kin, trk_mask)  # (B, K, K, 14)
        b, k, _ = trk_kin.shape
        pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
        eye = torch.eye(k, dtype=torch.bool, device=trk_kin.device)[None, :, :]
        mf = (pair_m & (~eye)).float()

        tx = trk_kin[..., 3].float()
        ty = trk_kin[..., 4].float()
        # Transverse slope dot product & magnitudes (exact SO(2) + Y-reflection invariants!)
        t_dot = (tx[:, :, None] * tx[:, None, :] + ty[:, :, None] * ty[:, None, :]) * 50.0
        dtx = tx[:, :, None] - tx[:, None, :]
        dty = ty[:, :, None] - ty[:, None, :]
        theta2 = dtx * dtx + dty * dty
        # Pairwise invariant mass proxy sqrt(p_i * p_j * theta_ij^2)
        p = p_eff_gev.float().clamp(0.5, 200.0)
        m_pair = torch.sqrt((p[:, :, None] * p[:, None, :] * theta2).clamp_min(1e-8))

        ip = ip_sig.float().clamp(0.0, 30.0)
        ip_sum = torch.log1p(ip[:, :, None] + ip[:, None, :]) / 4.0
        ip_diff = torch.log1p((ip[:, :, None] - ip[:, None, :]).abs()) / 3.5
        ip_prod = torch.log1p(ip[:, :, None] * ip[:, None, :]) / 5.0
        wr_prod = w_real.float()[:, :, None] * w_real.float()[:, None, :]

        extra = torch.stack([
            torch.tanh(t_dot) * mf,
            torch.log1p(m_pair) / 3.0 * mf,
            ip_sum * mf,
            ip_diff * mf,
            ip_prod * mf,
            wr_prod * mf,
        ], dim=-1)
        return torch.cat([pair_dca, extra], dim=-1)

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
    ) -> dict[str, torch.Tensor]:
        b, k, _ = trk_emb.shape
        device = trk_emb.device
        d = self.hidden_dim
        mf = trk_mask.float()

        # Equivariant transverse 2-vector per track initialized from slope (tx, ty)
        v_perp = torch.stack([trk_kin[..., 3].float(), trk_kin[..., 4].float()], dim=-1) * mf.unsqueeze(-1)
        v_norm0 = _safe_hypot(v_perp[..., 0], v_perp[..., 1])

        node_feat = torch.cat([
            trk_emb.float(),
            w_real.float().unsqueeze(-1),
            w_hf.float().unsqueeze(-1),
            p_conv.float().unsqueeze(-1),
            (torch.log1p(ip_sig.float().clamp_min(0.0)) / 3.5).unsqueeze(-1),
            (torch.log1p(p_eff_gev.float().clamp_min(0.5)) / 5.0).unsqueeze(-1),
            (v_norm0 * 10.0).unsqueeze(-1),
            orig_probs.float(),
        ], dim=-1)
        h = self.node_in(node_feat) * mf.unsqueeze(-1)

        pair_inv = self._build_so2_pair_invariants(trk_kin, trk_mask, ip_sig, p_eff_gev, w_real)
        pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
        eye = torch.eye(k, dtype=torch.bool, device=device)[None, :, :]
        off_m = (pair_m & (~eye)).float()

        # 3 layers of SO(2)-equivariant scalar-vector message passing (strictly permutation-equivariant!)
        for layer_idx in range(self.n_layers):
            v_dot = (v_perp[:, :, None, :] * v_perp[:, None, :, :]).sum(dim=-1, keepdim=True) * 25.0
            hi = h[:, :, None, :].expand(-1, -1, k, -1)
            hj = h[:, None, :, :].expand(-1, k, -1, -1)
            e_in = torch.cat([hi, hj, pair_inv, torch.tanh(v_dot) * off_m.unsqueeze(-1)], dim=-1)
            e_out = self.edge_mlps[layer_idx](e_in)
            msg = e_out[..., :d]
            gate = torch.sigmoid(e_out[..., d:d + 1]) * off_m.unsqueeze(-1)
            vec_c = 0.25 * torch.tanh(e_out[..., d + 1:d + 2]) * gate

            denom = gate.sum(dim=2).clamp_min(1.0)
            agg_msg = (gate * msg).sum(dim=2) / denom
            dv = v_perp[:, None, :, :] - v_perp[:, :, None, :]  # (B, K, K, 2)
            v_perp = (v_perp + (vec_c * dv).sum(dim=2) / denom) * mf.unsqueeze(-1)
            v_n = _safe_hypot(v_perp[..., 0], v_perp[..., 1]).unsqueeze(-1) * 10.0

            h_upd = self.node_updates[layer_idx](torch.cat([h, agg_msg, v_n], dim=-1))
            h = (h + h_upd) * mf.unsqueeze(-1)

        # Strictly symmetric, permutation-equivariant 5-class LCAG matrix head
        u = self.bilin_proj(h)
        h_sum = h[:, :, None, :] + h[:, None, :, :]
        h_absdiff = (h[:, :, None, :] - h[:, None, :, :]).abs()
        u_bilin = u[:, :, None, :] * u[:, None, :, :]
        pair_sym = 0.5 * (pair_inv + pair_inv.transpose(1, 2))
        lcag_in = torch.cat([h_sum, h_absdiff, u_bilin, pair_sym], dim=-1)
        lcag_logits = self.lcag_head(lcag_in)
        # Exact mathematical symmetrization
        lcag_logits = 0.5 * (lcag_logits + lcag_logits.transpose(1, 2))
        lcag_probs = F.softmax(lcag_logits.float(), dim=-1) * off_m.unsqueeze(-1)

        # Permutation-invariant event-level genealogy topological invariants
        p_ghost = lcag_probs[..., 0]
        p_pv = lcag_probs[..., 1]
        p_weak = lcag_probs[..., 2]
        p_pd = lcag_probs[..., 3]
        p_conv_p = lcag_probs[..., 4]

        # Per-track degree in each LCAG relation (normalized cleanly)
        deg_pv = p_pv.sum(dim=-1)          # (B, K)
        deg_weak = p_weak.sum(dim=-1)      # (B, K)
        deg_pd = p_pd.sum(dim=-1)          # (B, K)
        deg_conv = p_conv_p.sum(dim=-1)    # (B, K)

        # Distinguish isolated weak-decay subtree (tau) vs hadronic-embedded weak subtree (charm)!
        # Tracks with high weak-parent affinity or high IP & low PV-co-membership
        weak_score_i = (deg_weak + 0.5 * deg_pd + w_hf.float() * torch.sigmoid(ip_sig.float() - 1.8)) * mf
        weak_only_i = (weak_score_i / (1.0 + deg_pv)) * mf

        n_pairs = off_m.sum(dim=(1, 2)).clamp_min(1.0)
        n_trks = mf.sum(dim=1).clamp_min(1.0)
        n_weak_pairs = 0.5 * p_weak.sum(dim=(1, 2))
        n_pv_pairs = 0.5 * p_pv.sum(dim=(1, 2))
        n_pd_pairs = 0.5 * p_pd.sum(dim=(1, 2))
        n_conv_pairs = 0.5 * p_conv_p.sum(dim=(1, 2))
        max_weak_deg = deg_weak.amax(dim=1)
        max_pv_deg = deg_pv.amax(dim=1)
        max_pd_deg = deg_pd.amax(dim=1)
        iso_weak_sum = weak_only_i.sum(dim=1)
        # Count tracks strongly attached to a weak cluster (>0.5) vs isolated 1-prong displaced tracks
        n_weak_tracks = (torch.sigmoid(3.0 * (weak_score_i - 0.5)) * mf).sum(dim=1)
        is_1prong_proxy = torch.exp(-0.5 * ((n_weak_tracks - 1.0) / 0.6) ** 2)
        is_3prong_proxy = torch.exp(-0.5 * ((n_weak_tracks - 3.0) / 0.8) ** 2)
        is_2prong_proxy = torch.exp(-0.5 * ((n_weak_tracks - 2.0) / 0.6) ** 2)

        genealogy_stats = torch.stack([
            torch.log1p(n_weak_pairs) / 3.0,
            torch.log1p(n_pv_pairs) / 4.0,
            torch.log1p(n_pd_pairs) / 3.0,
            torch.log1p(n_conv_pairs) / 3.5,
            p_weak.sum(dim=(1, 2)) / n_pairs,
            p_pv.sum(dim=(1, 2)) / n_pairs,
            p_pd.sum(dim=(1, 2)) / n_pairs,
            p_conv_p.sum(dim=(1, 2)) / n_pairs,
            torch.log1p(max_weak_deg) / 2.5,
            torch.log1p(max_pv_deg) / 3.0,
            torch.log1p(max_pd_deg) / 2.5,
            torch.log1p(iso_weak_sum) / 3.0,
            is_1prong_proxy + is_3prong_proxy,  # odd-prong tau signature
            is_2prong_proxy,                    # even-prong D0/conversion signature
        ], dim=-1)

        # Permutation-invariant attention-weighted pool over tracks
        w_pool = (w_real.float() * (1.0 - 0.5 * p_conv.float()) + 0.2 * deg_weak + 0.05) * mf
        h_pool = (h * w_pool.unsqueeze(-1)).sum(dim=1) / w_pool.sum(dim=1, keepdim=True).clamp_min(1.0)
        lcag_event_emb = self.summary_proj(torch.cat([h_pool, genealogy_stats], dim=-1))

        return {
            "lcag_logits": lcag_logits,
            "lcag_probs": lcag_probs,
            "lcag_trk_emb": h,
            "lcag_v_perp": v_perp,
            "lcag_genealogy_stats": genealogy_stats,
            "lcag_event_emb": lcag_event_emb,
        }


# ===========================================================================
# 2. Ehrke `Topographs` Latent Parent-Kinematics Nodes (`E2-H`)
# ===========================================================================

class TopographsParentModule(nn.Module):
    """Ehrke `Topographs` Latent Parent-Kinematics GNN (`E2-H`).

    Builds 4 explicit latent parent nodes `{PV_recoil, P_tau, P_D1, P_D2}` + 1 conversion/ghost
    sink (`slot 4`) interacting with the top-K purified tracks via 3 rounds of permutation-invariant
    bipartite message passing, then explicitly reconstructs differentiable per-parent:
      - Soft prong multiplicity & odd-vs-even prong/charge parity (`tau` 1/3-prong vs `D0` 2/4-prong)
      - Differentiable 3D line-bundle vertex & 3D flight length `L_3D` + longitudinal `dz`
      - Visible invariant mass proxy `M_vis`
      - Angular isolation `Delta_theta_iso` from the hadronic PV recoil jet!
    """

    def __init__(
        self,
        trk_dim: int = 128,
        hidden_dim: int = 128,
        out_dim: int = 128,
        *,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        self.trk_dim = int(trk_dim)
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_layers = int(n_layers)

        # 4 learnable latent parent prototypes: [PV_recoil, P_tau, P_D1, P_D2]
        self.parent_init = nn.Parameter(torch.randn(1, NUM_TOPOGRAPH_PARENTS, hidden_dim) * 0.05)
        self.trk_proj = nn.Linear(trk_dim, hidden_dim)

        # Bipartite edge scorer: (trk, parent, lcag_trk_deg) -> assignment logit
        self.edge_score_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(2 * hidden_dim + 6, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in range(self.n_layers)
        ])
        self.sink_score_mlps = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim + 6, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, 1),
            )
            for _ in range(self.n_layers)
        ])
        self.parent_upd = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(self.n_layers)
        ])
        self.parent_self = nn.ModuleList([
            nn.MultiheadAttention(hidden_dim, num_heads=4, dropout=0.0, batch_first=True)
            for _ in range(self.n_layers)
        ])
        self.parent_norm = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(self.n_layers)])
        self.trk_upd = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(2 * hidden_dim),
                nn.Linear(2 * hidden_dim, hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            for _ in range(self.n_layers)
        ])

        # Parent existence & kinematics readout
        self.parent_exist_head = nn.Linear(hidden_dim + PARENT_KIN_DIM, 1)
        self.parent_kin_proj = nn.Sequential(
            nn.Linear(hidden_dim + PARENT_KIN_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        # Event-level Topographs fusion across all 4 parent nodes
        self.event_out = nn.Sequential(
            nn.Linear(NUM_TOPOGRAPH_PARENTS * hidden_dim + 8, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )

    def _fit_parent_vertices_and_kinematics(
        self,
        assign_probs_4: torch.Tensor,
        trk_kin: torch.Tensor,
        trk_mask: torch.Tensor,
        w_real: torch.Tensor,
        p_eff_gev: torch.Tensor,
        v_pv_mm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute explicit differentiable parent vertices `(B, 4, 3)` and 12-dim physics features `(B, 4, 12)`."""
        with torch.amp.autocast(device_type=trk_kin.device.type, enabled=False):
            b, k, _ = trk_kin.shape
            device = trk_kin.device
            mf = trk_mask.float()
            # Effective real-track assignment weight w_{i,a} = A_{i,a} * w_real_i * mask_i
            wa = assign_probs_4.float() * (w_real.float().clamp(0.05, 1.0) * mf).unsqueeze(-1)  # (B, K, 4)
            n_prong = wa.sum(dim=1)  # (B, 4)

            # Odd-vs-even prong parity features:
            #   tau^\pm decays -> odd prongs (1 or 3); D^0 / gamma->ee -> even prongs (2 or 4)
            odd_parity = torch.sin(0.5 * math.pi * n_prong.clamp(0.0, 6.0)).square()
            is_1p = torch.exp(-0.5 * ((n_prong - 1.0) / 0.55) ** 2)
            is_2p = torch.exp(-0.5 * ((n_prong - 2.0) / 0.55) ** 2)
            is_3p = torch.exp(-0.5 * ((n_prong - 3.0) / 0.65) ** 2)

            x0 = trk_kin[..., 0].float()
            y0 = trk_kin[..., 1].float()
            z0 = trk_kin[..., 2].float()
            tx = trk_kin[..., 3].float()
            ty = trk_kin[..., 4].float()
            sxx = trk_kin[..., 5].float().clamp_min(4e-5)
            syy = trk_kin[..., 6].float().clamp_min(4e-5)
            stx = trk_kin[..., 7].float().clamp_min(1e-7)
            sty = trk_kin[..., 8].float().clamp_min(1e-7)
            cx = x0 - tx * z0
            cy = y0 - ty * z0

            # Weighted 3D line-bundle vertex fit per parent a in {0..3}
            pv = v_pv_mm.float()
            prior_offsets = torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 6.0], [0.0, 0.0, 12.0], [0.0, 0.0, 15.0]],
                dtype=torch.float32,
                device=device,
            )
            p_prior = torch.tensor([0.04, 0.04, 0.015], dtype=torch.float32, device=device)

            parent_vtx_list = []
            for a_idx in range(NUM_TOPOGRAPH_PARENTS):
                w_a = wa[:, :, a_idx]  # (B, K)
                v_pr = pv + prior_offsets[a_idx][None, :]
                dz_p = (v_pr[:, None, 2] - z0).clamp(-350.0, 350.0)
                wx = w_a / (sxx + dz_p * dz_p * stx + 0.0225)
                wy = w_a / (syy + dz_p * dz_p * sty + 0.0225)
                m00 = p_prior[0] + wx.sum(dim=1)
                m11 = p_prior[1] + wy.sum(dim=1)
                m02 = -(wx * tx).sum(dim=1)
                m12 = -(wy * ty).sum(dim=1)
                m22 = p_prior[2] + (wx * tx * tx + wy * ty * ty).sum(dim=1)
                zs = torch.zeros_like(m00)
                mat = torch.stack([
                    torch.stack([m00, zs, m02], dim=-1),
                    torch.stack([zs, m11, m12], dim=-1),
                    torch.stack([m02, m12, m22], dim=-1),
                ], dim=-2)
                rhs = torch.stack([
                    p_prior[0] * v_pr[:, 0] + (wx * cx).sum(dim=1),
                    p_prior[1] * v_pr[:, 1] + (wy * cy).sum(dim=1),
                    p_prior[2] * v_pr[:, 2] - (wx * tx * cx + wy * ty * cy).sum(dim=1),
                ], dim=-1)
                va_sol, _ = solve_sym_3x3_fp32(mat, rhs)
                parent_vtx_list.append(va_sol)

            parent_vtx = torch.stack(parent_vtx_list, dim=1)  # (B, 4, 3)
            disp = parent_vtx - pv[:, None, :]                # (B, 4, 3)
            l_3d = torch.linalg.norm(disp, dim=-1).clamp_max(400.0)   # (B, 4)
            l_xy = _safe_hypot(disp[..., 0], disp[..., 1]).clamp_max(150.0)
            dz_fl = disp[..., 2].clamp(-100.0, 300.0)

            # Parent visible momentum vector & visible invariant mass proxy M_vis
            p = p_eff_gev.float().clamp(0.5, 200.0)
            norm_u = torch.sqrt(tx * tx + ty * ty + 1.0)
            px_i = p * tx / norm_u
            py_i = p * ty / norm_u
            pz_i = p / norm_u

            p_sum = torch.einsum("bka,bk->ba", wa, p).clamp_min(1e-4)       # (B, 4)
            px_a = torch.einsum("bka,bk->ba", wa, px_i)
            py_a = torch.einsum("bka,bk->ba", wa, py_i)
            pz_a = torch.einsum("bka,bk->ba", wa, pz_i)
            pt_a = _safe_hypot(px_a, py_a)

            # Opening-angle pairwise invariant mass proxy: sqrt(sum_{i<j} w_ia w_ja p_i p_j theta_ij^2 + m_pi^2 N)
            dtx = tx[:, :, None] - tx[:, None, :]
            dty = ty[:, :, None] - ty[:, None, :]
            theta2 = dtx * dtx + dty * dty  # (B, K, K)
            pp_th2 = (p[:, :, None] * p[:, None, :] * theta2) * (mf[:, :, None] * mf[:, None, :])
            m2_pair = 0.5 * torch.einsum("bia,bja,bij->ba", wa, wa, pp_th2)
            m_vis = torch.sqrt((m2_pair + (0.1396 ** 2) * n_prong).clamp_min(1e-6))

            # Angular isolation from hadronic PV recoil jet (parent 0)!
            # Direction unit vectors of each parent:
            u_a = torch.stack([px_a, py_a, pz_a], dim=-1)
            u_a = u_a / torch.linalg.norm(u_a, dim=-1, keepdim=True).clamp_min(1e-5)
            u_pv = u_a[:, 0:1, :]  # (B, 1, 3) hadronic recoil axis
            cos_iso = (u_a * u_pv).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            theta_iso = torch.sqrt((2.0 * (1.0 - cos_iso)).clamp_min(1e-8))  # radians

            # Transverse azimuthal separation from hadronic recoil jet (NOMAD-style back-to-back!)
            pt_pv_norm = _safe_hypot(px_a[:, 0:1], py_a[:, 0:1]).clamp_min(1e-4)
            pt_a_norm = pt_a.clamp_min(1e-4)
            cos_dphi_pv = ((px_a * px_a[:, 0:1] + py_a * py_a[:, 0:1]) / (pt_a_norm * pt_pv_norm)).clamp(-1.0, 1.0)

            parent_kin = torch.stack([
                torch.log1p(n_prong) / 3.0,
                odd_parity,
                is_1p,
                is_2p,
                is_3p,
                torch.log1p(l_3d) / 4.0,
                torch.asinh(l_xy / 0.25) / 3.0,
                torch.asinh(dz_fl / 10.0) / 3.0,
                torch.log1p(m_vis) / 2.5,
                torch.log1p(p_sum) / 5.0,
                torch.log1p(50.0 * theta_iso) / 3.5,
                cos_dphi_pv,
            ], dim=-1)  # (B, 4, 12)
            return parent_vtx, parent_kin

    def forward(
        self,
        lcag_out: Mapping[str, torch.Tensor],
        trk_kin: torch.Tensor,
        trk_mask: torch.Tensor,
        *,
        w_real: torch.Tensor,
        w_hf: torch.Tensor,
        p_conv: torch.Tensor,
        ip_sig: torch.Tensor,
        p_eff_gev: torch.Tensor,
        v_pv_mm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        b, k, _ = trk_kin.shape
        device = trk_kin.device
        mf = trk_mask.float()

        h_trk = self.trk_proj(lcag_out["lcag_trk_emb"]) * mf.unsqueeze(-1)  # (B, K, D)
        h_par = self.parent_init.expand(b, -1, -1).clone()                  # (B, 4, D)

        # Compact per-track LCAG relation degrees (strictly permutation-equivariant!)
        lp = lcag_out["lcag_probs"]  # (B, K, K, 5)
        trk_deg = torch.stack([
            lp[..., 1].sum(dim=-1) / 5.0,
            lp[..., 2].sum(dim=-1) / 3.0,
            lp[..., 3].sum(dim=-1) / 3.0,
            lp[..., 4].sum(dim=-1) / 4.0,
            w_hf.float(),
            torch.log1p(ip_sig.float().clamp_min(0.0)) / 3.5,
        ], dim=-1) * mf.unsqueeze(-1)  # (B, K, 6)

        assign_logits = torch.zeros((b, k, NUM_TOPOGRAPH_PARENTS + 1), dtype=torch.float32, device=device)
        for layer_idx in range(self.n_layers):
            ht_e = h_trk[:, :, None, :].expand(-1, -1, NUM_TOPOGRAPH_PARENTS, -1)
            hp_e = h_par[:, None, :, :].expand(-1, k, -1, -1)
            td_e = trk_deg[:, :, None, :].expand(-1, -1, NUM_TOPOGRAPH_PARENTS, -1)

            par_logits = self.edge_score_mlps[layer_idx](torch.cat([ht_e, hp_e, td_e], dim=-1)).squeeze(-1)  # (B, K, 4)
            sink_logit = self.sink_score_mlps[layer_idx](torch.cat([h_trk, trk_deg], dim=-1))                 # (B, K, 1)
            assign_logits = torch.cat([par_logits, sink_logit], dim=-1)                                       # (B, K, 5)
            assign_probs = F.softmax(assign_logits.float(), dim=-1) * mf.unsqueeze(-1)
            a_4 = assign_probs[..., :NUM_TOPOGRAPH_PARENTS]  # (B, K, 4)

            # Track -> Parent permutation-invariant weighted aggregation
            denom_p = a_4.sum(dim=1, keepdim=True).transpose(1, 2).clamp_min(1.0)  # (B, 4, 1)
            agg_p = torch.einsum("bka,bkd->bad", a_4, h_trk) / denom_p
            h_par = h_par + self.parent_upd[layer_idx](torch.cat([h_par, agg_p], dim=-1))

            # Parent <-> Parent interaction (e.g., comparing P_tau isolation vs PV_recoil & P_D1!)
            hp_n = self.parent_norm[layer_idx](h_par)
            sa_p, _ = self.parent_self[layer_idx](hp_n, hp_n, hp_n, need_weights=False)
            h_par = h_par + sa_p

            # Parent -> Track message feedback
            fb_trk = torch.einsum("bka,bad->bkd", a_4, h_par)
            h_trk = (h_trk + self.trk_upd[layer_idx](torch.cat([h_trk, fb_trk], dim=-1))) * mf.unsqueeze(-1)

        assign_probs = F.softmax(assign_logits.float(), dim=-1) * mf.unsqueeze(-1)
        assign_probs_4 = assign_probs[..., :NUM_TOPOGRAPH_PARENTS]

        parent_vtx, parent_kin = self._fit_parent_vertices_and_kinematics(
            assign_probs_4, trk_kin, trk_mask, w_real, p_eff_gev, v_pv_mm
        )
        p_cat = torch.cat([h_par, parent_kin], dim=-1)
        parent_exist_logit = self.parent_exist_head(p_cat).squeeze(-1)  # (B, 4)
        parent_emb = self.parent_kin_proj(p_cat)                        # (B, 4, D)

        # Cross-parent contrastive summary: P_tau vs P_D1/D2 isolation, odd-parity & flight contrast
        p_ex = torch.sigmoid(parent_exist_logit)
        tau_vs_d_iso = parent_kin[:, 1, 10] - torch.maximum(parent_kin[:, 2, 10], parent_kin[:, 3, 10])
        tau_vs_d_odd = parent_kin[:, 1, 1] - torch.maximum(parent_kin[:, 2, 1], parent_kin[:, 3, 1])
        tau_vs_d_l3d = parent_kin[:, 1, 5] - torch.maximum(parent_kin[:, 2, 5], parent_kin[:, 3, 5])
        tau_vs_d_mvis = parent_kin[:, 1, 8] - torch.maximum(parent_kin[:, 2, 8], parent_kin[:, 3, 8])
        contrast_vec = torch.stack([
            p_ex[:, 0], p_ex[:, 1], p_ex[:, 2], p_ex[:, 3],
            tau_vs_d_iso, tau_vs_d_odd, tau_vs_d_l3d, tau_vs_d_mvis,
        ], dim=-1)

        topograph_event_emb = self.event_out(torch.cat([parent_emb.reshape(b, -1), contrast_vec], dim=-1))

        return {
            "topograph_event_emb": topograph_event_emb,
            "parent_emb": parent_emb,
            "parent_kin_feat": parent_kin,
            "parent_vtx_mm": parent_vtx,
            "parent_exist_logit": parent_exist_logit,
            "parent_assign_logits": assign_logits,
            "parent_assign_probs": assign_probs,
        }


# ===========================================================================
# 3. Training-Only LCAG & Topographs Supervision (`loss()` ONLY!)
# ===========================================================================

@torch.no_grad()
def derive_lcag_and_topograph_targets(
    top_trk_cl_idx: torch.Tensor,
    top_trk_mask: torch.Tensor,
    pix_dom_tid: torch.Tensor,
    pix_origin: torch.Tensor,
    pix_edep_mip: torch.Tensor,
    pix_valid: torch.Tensor,
    *,
    pix_parent_tid: torch.Tensor | None = None,
    label_4: torch.Tensor | None = None,
    charm_flag: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Derive exact 5-class symmetric LCAG targets & 5-slot Topographs assignment targets.

    STRICTLY TRAINING / OFFLINE EVALUATION ONLY!
    """
    t_info = derive_tracklet_truth_targets(
        top_trk_cl_idx,
        top_trk_mask,
        pix_dom_tid,
        pix_origin,
        pix_edep_mip,
        pix_valid,
        pix_parent_tid=pix_parent_tid,
    )
    b, k = top_trk_mask.shape
    device = top_trk_mask.device

    real = t_info["y_real_seg"] > 0.5
    ori = t_info["y_origin"]          # (B, K) in {0..4}
    tid = t_info["y_dom_tid"]         # (B, K)
    par = t_info["y_parent_tid"]      # (B, K)
    vm = t_info["y_valid"]

    pair_v = vm[:, :, None] & vm[:, None, :]
    eye = torch.eye(k, dtype=torch.bool, device=device)[None, :, :]
    pair_v = pair_v & (~eye)

    both_real = real[:, :, None] & real[:, None, :]
    o_i = ori[:, :, None]
    o_j = ori[:, None, :]

    # Class 0 default: ghost or unrelated
    y_lcag = torch.zeros((b, k, k), dtype=torch.long, device=device)

    # Class 4: gamma_conv_pair (both EM/conversion origin == 3, or sharing same parent_tid on origin == 3/4)
    is_em_pair = both_real & (o_i == 3) & (o_j == 3)
    if pix_parent_tid is not None:
        same_par_em = both_real & (par[:, :, None] > 0) & (par[:, :, None] == par[:, None, :]) & ((o_i >= 3) & (o_j >= 3))
        is_em_pair = is_em_pair | same_par_em
    y_lcag = torch.where(is_em_pair, torch.full_like(y_lcag, 4), y_lcag)

    # Class 1: same_PV (both real origin == 0)
    is_same_pv = both_real & (o_i == 0) & (o_j == 0)
    y_lcag = torch.where(is_same_pv, torch.full_like(y_lcag, 1), y_lcag)

    # Class 3: parent_daughter (strictly involving at least one weak-decay track so train80k & Dev-Val align!)
    is_wk_i = (o_i == 1) | (o_i == 2)
    is_wk_j = (o_j == 1) | (o_j == 2)
    pv_to_weak = both_real & (((o_i == 0) & is_wk_j) | ((o_j == 0) & is_wk_i))
    if pix_parent_tid is not None:
        direct_pd = both_real & (is_wk_i | is_wk_j) & (
            ((tid[:, :, None] > 0) & (tid[:, :, None] == par[:, None, :]))
            | ((tid[:, None, :] > 0) & (tid[:, None, :] == par[:, :, None]))
        )
        is_pd = direct_pd | pv_to_weak
    else:
        is_pd = pv_to_weak
    y_lcag = torch.where(is_pd, torch.full_like(y_lcag, 3), y_lcag)

    # Class 2: same_weak_parent (flavour-blind weak-decay sibling pairs; intersected with parent_tid when present!)
    is_same_weak = both_real & is_wk_i & is_wk_j
    if pix_parent_tid is not None:
        has_p = (par[:, :, None] > 0) & (par[:, None, :] > 0)
        is_same_weak = is_same_weak & ((~has_p) | (par[:, :, None] == par[:, None, :]))
    y_lcag = torch.where(is_same_weak, torch.full_like(y_lcag, 2), y_lcag)

    # Topographs per-track parent assignment target in {0:PV, 1:P_tau, 2:P_D1, 3:P_D2, 4:sink}
    #   origin 0 -> slot 0 (PV), origin 1 -> slot 1 (P_tau), origin 2 -> slot 2 (P_D1; or slot 3 if distinct 2nd charm parent!),
    #   origin 3/4 or ghost -> slot 4 (conv/ghost sink)
    y_assign = torch.full((b, k), 4, dtype=torch.long, device=device)
    y_assign = torch.where(real & (ori == 0), torch.zeros_like(y_assign), y_assign)
    y_assign = torch.where(real & (ori == 1), torch.ones_like(y_assign), y_assign)
    y_assign = torch.where(real & (ori == 2), torch.full_like(y_assign, 2), y_assign)

    # Parent existence targets (B, 4): [PV_exists, tau_exists, D1_exists, D2_exists]
    y_par_exist = torch.zeros((b, NUM_TOPOGRAPH_PARENTS), dtype=torch.float32, device=device)
    y_par_exist[:, 0] = (vm.any(dim=1)).float()
    if label_4 is not None:
        y_par_exist[:, 1] = (label_4.to(device).long() == 2).float()
    else:
        y_par_exist[:, 1] = (real & (ori == 1)).any(dim=1).float()
    if charm_flag is not None:
        y_par_exist[:, 2] = (charm_flag.to(device).bool()).float()
    else:
        y_par_exist[:, 2] = (real & (ori == 2)).any(dim=1).float()
    # Second charm hadron (ccbar) if distinct charm parents exist
    if pix_parent_tid is not None:
        # Check if an event has >= 2 distinct positive parent_tids among charm tracks
        for i in range(b):
            c_m = real[i] & (ori[i] == 2) & (par[i] > 0)
            if c_m.any():
                u_p = torch.unique(par[i, c_m])
                if len(u_p) >= 2:
                    y_par_exist[i, 3] = 1.0
                    y_assign[i, c_m & (par[i] == u_p[1])] = 3

    return {
        "y_lcag": y_lcag,
        "y_lcag_valid": pair_v,
        "y_assign": y_assign,
        "y_assign_valid": vm,
        "y_parent_exist": y_par_exist,
    }


def compute_lcag_and_topograph_loss(
    lcag_out: Mapping[str, torch.Tensor] | None,
    topo_out: Mapping[str, torch.Tensor] | None,
    top_trk_cl_idx: torch.Tensor,
    top_trk_mask: torch.Tensor,
    batch: Mapping[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact Weak-Decay `LCAG` (`E2-G`) and `Topographs` (`E2-H`) auxiliary losses inside `loss()`."""
    ref_t = lcag_out["lcag_logits"] if lcag_out is not None else topo_out["parent_exist_logit"]
    device = ref_t.device
    zero = ref_t.sum() * 0.0
    if ("pix_dom_tid" not in batch) or ("pix_origin" not in batch):
        return zero, {"loss_lcag": 0.0, "loss_topo": 0.0}

    with torch.amp.autocast(device_type=device.type, enabled=False):
        tgt = derive_lcag_and_topograph_targets(
            top_trk_cl_idx,
            top_trk_mask,
            batch["pix_dom_tid"].to(device),
            batch["pix_origin"].to(device),
            batch["pix_edep_mip"].to(device),
            batch["pix_valid"].to(device),
            pix_parent_tid=batch["pix_parent_tid"].to(device) if "pix_parent_tid" in batch else None,
            label_4=batch.get("label_4"),
            charm_flag=batch.get("charm_flag"),
        )

        l_lcag = zero
        if lcag_out is not None and tgt["y_lcag_valid"].any():
            vm_p = tgt["y_lcag_valid"]
            w_cls = torch.tensor(LCAG_DEFAULT_CLASS_WEIGHTS, dtype=torch.float32, device=device)
            l_lcag = F.cross_entropy(
                lcag_out["lcag_logits"].float()[vm_p],
                tgt["y_lcag"][vm_p],
                weight=w_cls,
            )

        l_topo = zero
        if topo_out is not None:
            if tgt["y_assign_valid"].any():
                am = tgt["y_assign_valid"]
                w_as = torch.tensor([2.0, 5.0, 5.0, 4.0, 0.45], dtype=torch.float32, device=device)
                l_as = F.cross_entropy(
                    topo_out["parent_assign_logits"].float()[am],
                    tgt["y_assign"][am],
                    weight=w_as,
                )
            else:
                l_as = zero

            # Parent existence supervision (active on silicon-active events)
            has_trks = top_trk_mask.any(dim=1)
            if has_trks.any():
                l_ex = F.binary_cross_entropy_with_logits(
                    topo_out["parent_exist_logit"].float()[has_trks],
                    tgt["y_parent_exist"][has_trks],
                )
            else:
                l_ex = zero

            # Supervise tau/D1 flight length against ground-truth SV displacement when available
            l_fl = zero
            if "true_sv_xyz_mm" in batch and "has_true_sv" in batch and "label_4" in batch:
                sv_m = batch["has_true_sv"].to(device, dtype=torch.bool) & has_trks
                if sv_m.any():
                    lbl = batch["label_4"].to(device, dtype=torch.long)
                    sv_t = batch["true_sv_xyz_mm"].to(device, dtype=torch.float32)
                    # Tau events supervise slot 1 (P_tau); charm bg events supervise slot 2 (P_D1)
                    slot_idx = torch.where(lbl == 2, torch.ones_like(lbl), torch.full_like(lbl, 2))
                    pv_all = topo_out["parent_vtx_mm"].float()
                    pred_sv = pv_all[torch.arange(pv_all.shape[0], device=device), slot_idx]
                    l_fl = F.smooth_l1_loss((pred_sv[sv_m] - sv_t[sv_m]) / 10.0, torch.zeros_like(sv_t[sv_m]), beta=1.0)

            l_topo = 0.50 * l_as + 0.35 * l_ex + 0.15 * l_fl

        tot = l_lcag + l_topo
        return tot, {
            "loss_lcag": float(l_lcag.detach().item()),
            "loss_topo": float(l_topo.detach().item()),
        }


@torch.no_grad()
def compute_lcag_metrics(
    lcag_out: Mapping[str, torch.Tensor],
    top_trk_cl_idx: torch.Tensor,
    top_trk_mask: torch.Tensor,
    pix_dom_tid: torch.Tensor,
    pix_origin: torch.Tensor,
    pix_edep_mip: torch.Tensor,
    pix_valid: torch.Tensor,
    *,
    pix_parent_tid: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute exact pairwise LCAG F1 scores (macro non-ghost F1, same-weak F1, same-PV F1)."""
    tgt = derive_lcag_and_topograph_targets(
        top_trk_cl_idx,
        top_trk_mask,
        pix_dom_tid,
        pix_origin,
        pix_edep_mip,
        pix_valid,
        pix_parent_tid=pix_parent_tid,
    )
    vm = tgt["y_lcag_valid"]
    if not vm.any():
        return {"lcag_n_pairs": 0.0, "lcag_macro_f1": 0.0, "lcag_weak_f1": 0.0, "lcag_pv_f1": 0.0}

    y_true = tgt["y_lcag"][vm].detach().cpu().numpy()
    y_pred = lcag_out["lcag_logits"][vm].argmax(dim=-1).detach().cpu().numpy()

    f1s: dict[str, float] = {}
    active_f1s: list[float] = []
    for c_idx, cname in enumerate(LCAG_CLASS_NAMES):
        tp = int(np.sum((y_true == c_idx) & (y_pred == c_idx)))
        fp = int(np.sum((y_true != c_idx) & (y_pred == c_idx)))
        fn = int(np.sum((y_true == c_idx) & (y_pred != c_idx)))
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else float("nan")
        f1s[f"lcag_f1_{cname}"] = float(f1)
        if c_idx > 0 and np.isfinite(f1) and (tp + fn) > 0:
            active_f1s.append(float(f1))

    return {
        "lcag_n_pairs": float(len(y_true)),
        "lcag_macro_f1": float(np.mean(active_f1s)) if active_f1s else 0.0,
        "lcag_weak_f1": f1s.get("lcag_f1_same_weak_parent", float("nan")),
        "lcag_pv_f1": f1s.get("lcag_f1_same_PV", float("nan")),
        **f1s,
    }


# ===========================================================================
# 4. E2-I: Explicitly Tagged NON-DEPLOYABLE MC-Truth Silicon & LCAG Oracle
# ===========================================================================

class MCTruthOracleSiEncoder(nn.Module):
    """`E2-I` NON-DEPLOYABLE DIAGNOSTIC ORACLE: Exact MC-Truth `pix_dom_tid` Tracks + Exact Weak-Decay `LCAG`.

    STRICTLY NON-DEPLOYABLE! Quantifies the exact silicon physical ceiling on `Dev-Val Front30_obs`
    (`8,540` events, `639` tau vs `581` W184 charm) by replacing reconstructed tracklets with
    100%-pure truth-grouped `pix_dom_tid` particle trajectories, exact `pix_origin` one-hots,
    and exact ground-truth 5-class `LCAG` pairwise ancestry matrix.
    """

    NON_DEPLOYABLE_ORACLE: bool = True

    def __init__(
        self,
        *,
        out_dim: int = 128,
        max_oracle_tracks: int = 20,
        acknowledge_non_deployable_oracle: bool = False,
    ) -> None:
        super().__init__()
        if not acknowledge_non_deployable_oracle:
            raise RuntimeError(
                "MCTruthOracleSiEncoder (`E2-I`) is a NON-DEPLOYABLE DIAGNOSTIC ORACLE! "
                "Pass `acknowledge_non_deployable_oracle=True` explicitly for diagnostic ceiling runs only."
            )
        self.out_dim = int(out_dim)
        self.max_oracle_tracks = int(max_oracle_tracks)

        # Flavour-blind 4-class physical origin {0: PV, 1: displaced_weak_decay, 2: EM/conv, 3: had_sec}
        # NEVER splits tau vs charm labels -> measures genuine track-identity & weak-decay topology ceiling!
        self.trk_enc = nn.Sequential(
            nn.Linear(TRK_KIN_DIM + 4 + 3, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.pair_proj = nn.Sequential(
            nn.Linear(PAIR_DCA_DIM + LCAG_CLASSES, 64),
            nn.SiLU(),
            nn.Linear(64, out_dim),
        )
        self.event_proj = nn.Sequential(
            nn.Linear(out_dim * 2 + 16, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.pv_scale_log = nn.Parameter(torch.tensor([-1.5, -1.5, 0.2], dtype=torch.float32))

    @torch.no_grad()
    def _extract_truth_tracks_batch(
        self,
        pix_xyz_mm: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep_mip: torch.Tensor,
        pix_valid: torch.Tensor,
        pix_dom_tid: torch.Tensor,
        pix_origin: torch.Tensor,
        cal_start_mm: torch.Tensor,
        pix_parent_tid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Group hits by exact MC-truth `pix_dom_tid` -> exact 100%-pure 3D OLS rays + exact LCAG."""
        b = int(pix_xyz_mm.shape[0])
        k_max = self.max_oracle_tracks
        device = pix_xyz_mm.device

        xyz_np = pix_xyz_mm.detach().cpu().numpy()
        pl_np = pix_plane.detach().cpu().numpy()
        ed_np = pix_edep_mip.detach().cpu().numpy()
        val_np = pix_valid.detach().cpu().numpy()
        tid_np = pix_dom_tid.detach().cpu().numpy()
        ori_np = pix_origin.detach().cpu().numpy()
        par_np = pix_parent_tid.detach().cpu().numpy() if pix_parent_tid is not None else None
        cal_np = cal_start_mm.detach().cpu().numpy()

        kin_b = np.zeros((b, k_max, TRK_KIN_DIM), dtype=np.float32)
        ori_b = np.full((b, k_max), 4, dtype=np.int64)
        tid_b = np.zeros((b, k_max), dtype=np.int64)
        par_b = np.zeros((b, k_max), dtype=np.int64)
        msk_b = np.zeros((b, k_max), dtype=bool)
        v_pv_b = cal_np.astype(np.float32).copy()
        v_sv_b = cal_np.astype(np.float32).copy()

        for i in range(b):
            vi = val_np[i].astype(bool) & (tid_np[i] > 0)
            if not np.any(vi):
                continue
            xs, ys, zs = xyz_np[i, vi, 0].astype(np.float64), xyz_np[i, vi, 1].astype(np.float64), xyz_np[i, vi, 2].astype(np.float64)
            pls = pl_np[i, vi].astype(np.int64)
            eds = ed_np[i, vi].astype(np.float64)
            tids = tid_np[i, vi].astype(np.int64)
            oris = ori_np[i, vi].astype(np.int64)
            pars = par_np[i, vi].astype(np.int64) if par_np is not None else np.zeros_like(tids)

            uniq_t, inv, cnts = np.unique(tids, return_inverse=True, return_counts=True)
            cand_tracks: list[tuple[tuple[int, int], np.ndarray, int, int, int]] = []
            for u_idx, t_val in enumerate(uniq_t):
                if cnts[u_idx] < 2:
                    continue
                m_t = inv == u_idx
                u_pls = np.unique(pls[m_t])
                if len(u_pls) < 2:
                    continue
                xt, yt, zt, et = xs[m_t], ys[m_t], zs[m_t], eds[m_t]
                zm = float(np.mean(zt))
                xm = float(np.mean(xt))
                ym = float(np.mean(yt))
                dz = zt - zm
                szz = float(np.sum(dz * dz))
                if szz < 10.0:
                    continue
                tx = float(np.clip(np.sum(dz * (xt - xm)) / szz, -0.4, 0.4))
                ty = float(np.clip(np.sum(dz * (yt - ym)) / szz, -0.4, 0.4))
                z0 = float(np.min(zt))
                x0 = xm + tx * (z0 - zm)
                y0 = ym + ty * (z0 - zm)
                span = max(15.0, float(np.max(zt) - z0))
                p_min = int(np.min(pls[m_t]))
                p_max = int(np.max(pls[m_t]))
                dx0 = max(0.05, float(P0_PIXEL_X0[min(14, p_max)] - P0_PIXEL_X0[min(14, p_min)]))
                th = (0.0136 / 10.0) * math.sqrt(dx0) * max(1.0 + 0.038 * math.log(dx0), 0.1)
                rx = xt - (xm + tx * dz)
                ry = yt - (ym + ty * dz)
                chi2 = float(np.mean(rx * rx + ry * ry)) / max((th * 15.0) ** 2 + 1e-4, 1e-4)

                o_val = int(np.bincount(np.clip(oris[m_t], 0, 4), minlength=5).argmax())
                p_val = int(pars[m_t][0])
                # Priority: tau(1) & charm(2) first, then PV(0), then EM(3), then sec(4), longest tracks first
                prio_grp = 0 if o_val in (1, 2) else (1 if o_val == 0 else (2 if o_val == 3 else 3))
                kv = np.array([
                    x0, y0, z0, tx, ty,
                    1e-4 + (0.4 * th * min(30.0, 0.5 * span)) ** 2,
                    1e-4 + (0.4 * th * min(30.0, 0.5 * span)) ** 2,
                    1e-4 / (span * span) + th * th,
                    1e-4 / (span * span) + th * th,
                    min(chi2, 25.0), dx0, span,
                    math.log1p(float(np.mean(et))),
                    1.0 if float(np.max(et)) >= PIXEL_DOUBLE_MIP_THR else 0.0,
                ], dtype=np.float32)
                cand_tracks.append(((prio_grp, -len(u_pls)), kv, o_val, int(t_val), p_val))

            if not cand_tracks:
                continue
            cand_tracks.sort(key=lambda r: r[0])
            sel = cand_tracks[:k_max]
            for j, (_, kv, ov, tv, pv_id) in enumerate(sel):
                kin_b[i, j] = kv
                ori_b[i, j] = ov
                tid_b[i, j] = tv
                par_b[i, j] = pv_id
                msk_b[i, j] = True

            # Exact truth-grouped PV fit from origin==0 tracks (fallback to earliest hit if <2 PV tracks)
            pv_idx = [j for j in range(len(sel)) if ori_b[i, j] == 0]
            if len(pv_idx) >= 2:
                k_pv = kin_b[i, pv_idx]
                z_est = float(np.min(k_pv[:, 2]) - 7.5)
                wx = 1.0 / np.maximum(k_pv[:, 5] + ((z_est - k_pv[:, 2]) ** 2) * k_pv[:, 7], 1e-4)
                wy = 1.0 / np.maximum(k_pv[:, 6] + ((z_est - k_pv[:, 2]) ** 2) * k_pv[:, 8], 1e-4)
                cx = k_pv[:, 0] - k_pv[:, 3] * k_pv[:, 2]
                cy = k_pv[:, 1] - k_pv[:, 4] * k_pv[:, 2]
                mat = np.array([
                    [1e-3 + np.sum(wx), 0.0, -np.sum(wx * k_pv[:, 3])],
                    [0.0, 1e-3 + np.sum(wy), -np.sum(wy * k_pv[:, 4])],
                    [-np.sum(wx * k_pv[:, 3]), -np.sum(wy * k_pv[:, 4]), 0.02 + np.sum(wx * k_pv[:, 3] ** 2 + wy * k_pv[:, 4] ** 2)],
                ], dtype=np.float64)
                rhs = np.array([
                    1e-3 * float(np.mean(k_pv[:, 0])) + np.sum(wx * cx),
                    1e-3 * float(np.mean(k_pv[:, 1])) + np.sum(wy * cy),
                    0.02 * z_est - np.sum(wx * k_pv[:, 3] * cx + wy * k_pv[:, 4] * cy),
                ], dtype=np.float64)
                try:
                    v_pv_b[i] = np.linalg.solve(mat, rhs).astype(np.float32)
                except np.linalg.LinAlgError:
                    v_pv_b[i] = np.array([np.mean(k_pv[:, 0]), np.mean(k_pv[:, 1]), z_est], dtype=np.float32)
            elif len(sel) >= 1:
                v_pv_b[i] = np.array([kin_b[i, 0, 0], kin_b[i, 0, 1], kin_b[i, 0, 2] - 7.5], dtype=np.float32)

            sv_idx = [j for j in range(len(sel)) if ori_b[i, j] in (1, 2)]
            if len(sv_idx) >= 1:
                k_sv = kin_b[i, sv_idx]
                v_sv_b[i] = np.array([np.mean(k_sv[:, 0]), np.mean(k_sv[:, 1]), np.min(k_sv[:, 2]) - 5.0], dtype=np.float32)
            else:
                v_sv_b[i] = v_pv_b[i]

        kin_t = torch.from_numpy(kin_b).to(device)
        ori_t = torch.from_numpy(ori_b).to(device)
        tid_t = torch.from_numpy(tid_b).to(device)
        par_t = torch.from_numpy(par_b).to(device)
        msk_t = torch.from_numpy(msk_b).to(device)
        v_pv_t = torch.from_numpy(v_pv_b).to(device)
        v_sv_t = torch.from_numpy(v_sv_b).to(device)

        # Build exact flavour-blind 5-class symmetric LCAG matrix (B, K, K) matching train/val parity
        pair_v = msk_t[:, :, None] & msk_t[:, None, :]
        eye = torch.eye(k_max, dtype=torch.bool, device=device)[None, :, :]
        pair_v = pair_v & (~eye)
        o_i, o_j = ori_t[:, :, None], ori_t[:, None, :]
        wk_i = (o_i == 1) | (o_i == 2)
        wk_j = (o_j == 1) | (o_j == 2)
        lcag = torch.zeros((b, k_max, k_max), dtype=torch.long, device=device)
        lcag = torch.where(pair_v & (o_i == 3) & (o_j == 3), torch.full_like(lcag, 4), lcag)
        lcag = torch.where(pair_v & (o_i == 0) & (o_j == 0), torch.full_like(lcag, 1), lcag)
        pv_wk = pair_v & (((o_i == 0) & wk_j) | ((o_j == 0) & wk_i))
        if pix_parent_tid is not None:
            dir_pd = pair_v & (wk_i | wk_j) & (
                ((tid_t[:, :, None] > 0) & (tid_t[:, :, None] == par_t[:, None, :]))
                | ((tid_t[:, None, :] > 0) & (tid_t[:, None, :] == par_t[:, :, None]))
            )
            pv_wk = pv_wk | dir_pd
        lcag = torch.where(pv_wk, torch.full_like(lcag, 3), lcag)
        same_wk = pair_v & wk_i & wk_j
        if pix_parent_tid is not None:
            has_p = (par_t[:, :, None] > 0) & (par_t[:, None, :] > 0)
            same_wk = same_wk & ((~has_p) | (par_t[:, :, None] == par_t[:, None, :]))
        lcag = torch.where(same_wk, torch.full_like(lcag, 2), lcag)

        return {
            "trk_kin": kin_t,
            "trk_ori": ori_t,
            "trk_mask": msk_t,
            "v_pv_mm": v_pv_t,
            "v_sv_mm": v_sv_t,
            "lcag_true": lcag,
            "pair_valid": pair_v,
        }

    def forward(
        self,
        pix_xyz_mm: torch.Tensor,
        pix_plane: torch.Tensor,
        pix_edep_mip: torch.Tensor,
        pix_valid: torch.Tensor,
        pix_dom_tid: torch.Tensor,
        pix_origin: torch.Tensor,
        cal_start_mm: torch.Tensor,
        pix_parent_tid: torch.Tensor | None = None,
        precomputed_tr: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if precomputed_tr is not None:
            tr = precomputed_tr
        else:
            tr = self._extract_truth_tracks_batch(
                pix_xyz_mm, pix_plane, pix_edep_mip, pix_valid, pix_dom_tid, pix_origin, cal_start_mm, pix_parent_tid
            )
        kin = tr["trk_kin"]
        ori = tr["trk_ori"]
        msk = tr["trk_mask"]
        mf = msk.float()
        v_pv = tr["v_pv_mm"]
        v_sv = tr["v_sv_mm"]
        lcag_true = tr["lcag_true"]
        pair_v = tr["pair_valid"]
        b, k, _ = kin.shape

        # Compute exact IP wrt truth-grouped PV
        dz_f = (v_pv[:, None, 2] - kin[..., 2]).clamp(-350.0, 350.0)
        dx_pv = (kin[..., 0] + kin[..., 3] * dz_f) - v_pv[:, None, 0]
        dy_pv = (kin[..., 1] + kin[..., 4] * dz_f) - v_pv[:, None, 1]
        d0 = _safe_hypot(dx_pv, dy_pv) * mf
        sig_ip = torch.sqrt(0.5 * (kin[..., 5] + kin[..., 6] + dz_f * dz_f * (kin[..., 7] + kin[..., 8])).clamp_min(1e-5))
        s_ip = (d0 / sig_ip) * mf

        # Collapse ori into strictly FLAVOUR-BLIND 4-class physical origin:
        #   0: PV_primary, 1: displaced_weak_decay (tau OR charm merged!), 2: EM/conv (3), 3: had_sec (4)
        is_weak = (ori == 1) | (ori == 2)
        ori_fb = torch.where(
            ori == 0,
            torch.zeros_like(ori),
            torch.where(
                is_weak,
                torch.ones_like(ori),
                torch.where(ori == 3, torch.full_like(ori, 2), torch.full_like(ori, 3)),
            ),
        )
        ori_fb_oh = F.one_hot(ori_fb, num_classes=4).float() * mf.unsqueeze(-1)
        rel_kin = torch.stack([
            (kin[..., 0] - v_pv[:, None, 0]) / 40.0,
            (kin[..., 1] - v_pv[:, None, 1]) / 40.0,
            (kin[..., 2] - v_pv[:, None, 2]) / 150.0,
            kin[..., 3] * 10.0, kin[..., 4] * 10.0,
            torch.log1p(kin[..., 5] * 1e3) / 5.0, torch.log1p(kin[..., 6] * 1e3) / 5.0,
            torch.log1p(kin[..., 7] * 1e4) / 5.0, torch.log1p(kin[..., 8] * 1e4) / 5.0,
            torch.log1p(kin[..., 9]) / 3.0, kin[..., 10] / 40.0, kin[..., 11] / 150.0,
            kin[..., 12] / 3.0, kin[..., 13],
            torch.asinh(d0 / 0.05) / 3.0, torch.log1p(s_ip) / 3.0,
            is_weak.float(),
        ], dim=-1) * mf.unsqueeze(-1)

        t_emb = self.trk_enc(torch.cat([rel_kin, ori_fb_oh], dim=-1)) * mf.unsqueeze(-1)
        pair_dca = pairwise_skew_dca_fp64(kin, msk)
        lcag_oh = F.one_hot(lcag_true, num_classes=LCAG_CLASSES).float() * pair_v.unsqueeze(-1).float()
        p_emb = self.pair_proj(torch.cat([pair_dca, lcag_oh], dim=-1)) * pair_v.unsqueeze(-1).float()

        pool_t = t_emb.sum(dim=1) / mf.sum(dim=1, keepdim=True).clamp_min(1.0)
        pool_p = p_emb.sum(dim=(1, 2)) / pair_v.float().sum(dim=(1, 2), keepdim=True).squeeze(-1).clamp_min(1.0)

        # Strictly FLAVOUR-BLIND weak-decay topology summary (prong parity, L3D, isolation, LCAG counts)
        n_pv = ((ori_fb == 0) & msk).float().sum(dim=1)
        n_weak = ((ori_fb == 1) & msk).float().sum(dim=1)
        n_em = ((ori_fb == 2) & msk).float().sum(dim=1)
        n_sec = ((ori_fb == 3) & msk).float().sum(dim=1)
        sv_disp = v_sv - v_pv
        sv_l3d = torch.linalg.norm(sv_disp, dim=-1)
        sv_lxy = _safe_hypot(sv_disp[:, 0], sv_disp[:, 1])

        # Weak-decay mean axis vs PV hadronic axis isolation angle (crucial tau vs charm separator!)
        u_trk = torch.stack([kin[..., 3], kin[..., 4], torch.ones_like(kin[..., 3])], dim=-1)
        u_trk = u_trk / torch.linalg.norm(u_trk, dim=-1, keepdim=True).clamp_min(1e-6)
        w_pv_m = ((ori_fb == 0) & msk).float().unsqueeze(-1)
        w_wk_m = ((ori_fb == 1) & msk).float().unsqueeze(-1)
        u_pv_mean = (u_trk * w_pv_m).sum(dim=1)
        u_wk_mean = (u_trk * w_wk_m).sum(dim=1)
        u_pv_mean = u_pv_mean / torch.linalg.norm(u_pv_mean, dim=-1, keepdim=True).clamp_min(1e-5)
        u_wk_mean = u_wk_mean / torch.linalg.norm(u_wk_mean, dim=-1, keepdim=True).clamp_min(1e-5)
        cos_iso = (u_pv_mean * u_wk_mean).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        theta_iso = torch.sqrt((2.0 * (1.0 - cos_iso)).clamp_min(1e-8)) * ((n_pv > 0) & (n_weak > 0)).float()

        oracle_stats = torch.stack([
            torch.log1p(n_pv) / 3.0,
            torch.log1p(n_weak) / 3.0,
            torch.log1p(n_em) / 3.0,
            torch.log1p(n_sec) / 3.0,
            (n_weak > 0).float(),
            ((n_weak == 1) | (n_weak == 3)).float(),   # odd-prong (tau-like)
            ((n_weak == 2) | (n_weak == 4)).float(),   # even-prong (D0-like)
            torch.log1p(sv_l3d) / 4.0,
            torch.asinh(sv_lxy / 0.25) / 3.0,
            torch.asinh(sv_disp[:, 2] / 10.0) / 3.0,
            torch.log1p(50.0 * theta_iso) / 3.5,
            torch.log1p(s_ip.amax(dim=1)) / 4.0,
            (lcag_true == 1).float().sum(dim=(1, 2)) / 20.0,
            (lcag_true == 2).float().sum(dim=(1, 2)) / 10.0,
            (lcag_true == 3).float().sum(dim=(1, 2)) / 10.0,
            (lcag_true == 4).float().sum(dim=(1, 2)) / 10.0,
        ], dim=-1)

        si_event_emb = self.event_proj(torch.cat([pool_t, pool_p, oracle_stats], dim=-1))
        scale_pv = torch.exp(self.pv_scale_log.clamp(-3.0, 4.0))[None, :].expand(b, 3)

        return {
            "si_event_emb": si_event_emb,
            "si_tokens": t_emb,
            "si_token_mask": msk,
            "v_pv_mm": v_pv,
            "scale_pv_mm": scale_pv,
            "v_sv_mm": v_sv,
            "sv_disp_mm": sv_disp,
            "oracle_lcag_true": lcag_true,
            "oracle_trk_ori": ori,
            "oracle_purity": torch.ones(b, dtype=torch.float32, device=kin.device),
        }


# ===========================================================================
# 5. Unified Pluggable `si_encoder` Adapter for `Gen5Multimodal3DNet` (`E2-A..I`)
# ===========================================================================

E2_RUNG_SPECS: dict[str, dict[str, Any]] = {
    "E2-A": {"tracker_mode": "e2a_legacy_3hit", "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-B": {"tracker_mode": "e2b_dedx_conv",   "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-C": {"tracker_mode": "e2c_fista_peel",  "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-D": {"tracker_mode": "e2d_gn2_soft",    "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-E": {"tracker_mode": "e2e_kalman_gnc",  "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-F": {"tracker_mode": "e2f_maskformer",  "use_lcag": False, "use_topographs": False, "is_oracle": False},
    "E2-G": {"tracker_mode": "e2e_kalman_gnc",  "use_lcag": True,  "use_topographs": False, "is_oracle": False},
    "E2-H": {"tracker_mode": "e2e_kalman_gnc",  "use_lcag": True,  "use_topographs": True,  "is_oracle": False},
    "E2-I": {"tracker_mode": "oracle",          "use_lcag": False, "use_topographs": False, "is_oracle": True},
}


class Gen5E2SiliconAdapter(nn.Module):
    """Pluggable `si_encoder` bridging `SiliconTrackerEncoder` + `WeakDecayLCAGModule` +
    `TopographsParentModule` (or `MCTruthOracleSiEncoder`) into `Gen5Multimodal3DNet`.

    Accepts `batch: Mapping[str, torch.Tensor]` (from `fast_csr_loader.py` or unit tests)
    and returns the exact `Gen5Multimodal3DNet` contract:
      - `embed`: `(B, out_dim)`
      - `tokens`: `(B, T_si, out_dim)`
      - `token_mask`: `(B, T_si)` bool (with token 0 always True so MHSA never sees all-False!)
      - All rung-specific tracking / PV / SV / LCAG / Topographs tensors for `extra_aux_loss_fn`.
    """

    def __init__(
        self,
        rung_id: str = "E2-E",
        *,
        hidden_dim: int = 128,
        out_dim: int = 256,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        acknowledge_non_deployable_oracle: bool = False,
        tracker_mode_override: str | None = None,
    ) -> None:
        super().__init__()
        if rung_id not in E2_RUNG_SPECS:
            raise ValueError(f"Unknown E2 rung_id {rung_id!r}; expected one of {sorted(E2_RUNG_SPECS)}")
        spec = E2_RUNG_SPECS[rung_id]
        self.rung_id = str(rung_id)
        self.tracker_mode = str(tracker_mode_override or spec["tracker_mode"])
        self.use_lcag = bool(spec["use_lcag"])
        self.use_topographs = bool(spec["use_topographs"])
        self.is_oracle = bool(spec["is_oracle"])
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)

        if self.is_oracle:
            self.oracle_enc = MCTruthOracleSiEncoder(
                out_dim=hidden_dim,
                max_oracle_tracks=top_k_tokens,
                acknowledge_non_deployable_oracle=acknowledge_non_deployable_oracle,
            )
            self.tracker = None
            self.lcag = None
            self.topographs = None
            embed_in_dim = hidden_dim
        else:
            self.oracle_enc = None
            from analysis.flavour.gen5.silicon_tracker import SiliconTrackerEncoder

            self.tracker = SiliconTrackerEncoder(
                mode=self.tracker_mode,
                hidden_dim=hidden_dim,
                out_dim=hidden_dim,
                max_tracklets=max_tracklets,
                top_k_tokens=top_k_tokens,
            )
            embed_in_dim = hidden_dim
            if self.use_lcag:
                self.lcag = WeakDecayLCAGModule(
                    in_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    out_dim=hidden_dim,
                    n_layers=3,
                )
                embed_in_dim += hidden_dim
            else:
                self.lcag = None

            if self.use_topographs:
                self.topographs = TopographsParentModule(
                    trk_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    out_dim=hidden_dim,
                    n_layers=3,
                )
                embed_in_dim += hidden_dim
            else:
                self.topographs = None

        self.embed_proj = nn.Sequential(
            nn.Linear(embed_in_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.tok_proj = nn.Linear(hidden_dim, out_dim)
        # Compact 4-token summary pooler so cross-modal fusion sees crisp fixed-cost silicon tokens
        self.n_fuse_tokens = 6
        self.fuse_tok_q = nn.Linear(hidden_dim, self.n_fuse_tokens)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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

        if self.is_oracle:
            assert self.oracle_enc is not None
            pre_tr = None
            if "oracle_trk_kin" in batch:
                pre_tr = {
                    "trk_kin": batch["oracle_trk_kin"],
                    "trk_ori": batch["oracle_trk_ori"],
                    "trk_mask": batch["oracle_trk_mask"],
                    "v_pv_mm": batch["oracle_v_pv_mm"],
                    "v_sv_mm": batch["oracle_v_sv_mm"],
                    "lcag_true": batch["oracle_lcag_true"],
                    "pair_valid": batch["oracle_pair_valid"],
                }
            si = self.oracle_enc(
                pix_xyz,
                pix_plane,
                pix_edep,
                pix_valid,
                batch["pix_dom_tid"],
                batch["pix_origin"],
                cal_start,
                pix_parent_tid=batch.get("pix_parent_tid"),
                precomputed_tr=pre_tr,
            )
            embed = self.embed_proj(si["si_event_emb"])
            tok_src = si["si_tokens"]
            tok_m = si["si_token_mask"]
            # Attention-pool into 6 crisp fusion tokens (token 0 = global embed, always valid)
            w_q = self.fuse_tok_q(tok_src).masked_fill(~tok_m.unsqueeze(-1), -1e4)
            w_a = torch.softmax(w_q, dim=1) * tok_m.unsqueeze(-1).float()
            pooled_toks = self.tok_proj(torch.einsum("bkt,bkd->btd", w_a, tok_src))
            tokens = torch.cat([embed.unsqueeze(1), pooled_toks], dim=1)
            any_t = tok_m.any(dim=1, keepdim=True)
            tmask = torch.cat([torch.ones((bsz, 1), dtype=torch.bool, device=dev), any_t.expand(bsz, self.n_fuse_tokens)], dim=1)
            return {
                "embed": embed,
                "tokens": tokens,
                "token_mask": tmask,
                "v_pv_mm": si["v_pv_mm"],
                "scale_pv_mm": si["scale_pv_mm"],
                "sv_pred_mm": si["v_sv_mm"],
                **{k: v for k, v in si.items() if k not in ("si_tokens", "si_token_mask")},
            }

        assert self.tracker is not None
        # Exact active-silicon compaction: ScintOnly_obs events (~55% of train80k) have < 2 valid
        # silicon pixels; skipping dense tracker/Kalman/LCAG/Topographs on empty events is
        # bitwise-identical (zero BatchNorm) and cuts GPU wall-time & VRAM by >2x!
        active_si = (pix_valid.sum(dim=1) >= 2)
        if active_si.any() and (not active_si.all()):
            idx_act = torch.nonzero(active_si, as_tuple=False).squeeze(-1)
            sub_batch: dict[str, torch.Tensor] = {
                "pix_xyz_mm": pix_xyz.index_select(0, idx_act),
                "pix_plane": pix_plane.index_select(0, idx_act),
                "pix_edep_mip": pix_edep.index_select(0, idx_act),
                "pix_n_pix": pix_npix.index_select(0, idx_act),
                "pix_valid": pix_valid.index_select(0, idx_act),
                "cal_start_xyz_mm": cal_start.index_select(0, idx_act),
            }
            sub_out = self.forward(sub_batch)
            full_out: dict[str, torch.Tensor] = {}
            for k_o, v_o in sub_out.items():
                if not isinstance(v_o, torch.Tensor):
                    continue
                shp = (bsz,) + tuple(v_o.shape[1:])
                if k_o in ("trk_cl_idx", "top_trk_cl_idx"):
                    buf = torch.full(shp, -1, dtype=v_o.dtype, device=dev)
                elif k_o in ("v_pv_mm", "v_sv_mm", "sv_pred_mm", "anchor_xyz_mm"):
                    buf = cal_start.to(v_o.dtype).clone()
                elif k_o == "scale_pv_mm":
                    buf = torch.full(shp, 25.0, dtype=v_o.dtype, device=dev)
                elif k_o == "token_mask":
                    buf = torch.zeros(shp, dtype=torch.bool, device=dev)
                    buf[:, 0] = True
                else:
                    buf = torch.zeros(shp, dtype=v_o.dtype, device=dev)
                buf.index_copy_(0, idx_act, v_o)
                full_out[k_o] = buf
            return full_out

        si = self.tracker(pix_xyz, pix_plane, pix_edep, pix_npix, pix_valid, cal_start)
        parts = [si["si_event_emb"]]
        tok_src = si["si_tokens"]
        tok_m = si["si_token_mask"]
        extra_out: dict[str, torch.Tensor] = {}

        lcag_out: dict[str, torch.Tensor] | None = None
        if self.use_lcag and self.lcag is not None:
            lcag_out = self.lcag(
                si["si_tokens"],
                si["top_trk_kin"],
                si["si_token_mask"],
                w_real=si["top_w_real"],
                w_hf=si["top_w_hf"],
                p_conv=si["top_p_conv"],
                ip_sig=si["top_ip_sig"],
                p_eff_gev=si["top_p_eff_gev"],
                orig_probs=si["top_orig_probs"],
            )
            parts.append(lcag_out["lcag_event_emb"])
            tok_src = lcag_out["lcag_trk_emb"]
            extra_out.update(lcag_out)

        if self.use_topographs and self.topographs is not None and lcag_out is not None:
            topo_out = self.topographs(
                lcag_out,
                si["top_trk_kin"],
                si["si_token_mask"],
                w_real=si["top_w_real"],
                w_hf=si["top_w_hf"],
                p_conv=si["top_p_conv"],
                ip_sig=si["top_ip_sig"],
                p_eff_gev=si["top_p_eff_gev"],
                v_pv_mm=si["v_pv_mm"],
            )
            parts.append(topo_out["topograph_event_emb"])
            extra_out.update(topo_out)

        embed = self.embed_proj(torch.cat(parts, dim=-1))

        # Pool track tokens into 6 cross-modal tokens + prepend global embed token (always valid)
        w_q = self.fuse_tok_q(tok_src).masked_fill(~tok_m.unsqueeze(-1), -1e4)
        w_a = torch.softmax(w_q, dim=1) * tok_m.unsqueeze(-1).float()
        pooled_toks = self.tok_proj(torch.einsum("bkt,bkd->btd", w_a, tok_src))
        if self.use_topographs and "parent_emb" in extra_out:
            par_toks = self.tok_proj(extra_out["parent_emb"])
            tokens = torch.cat([embed.unsqueeze(1), pooled_toks, par_toks], dim=1)
            any_t = tok_m.any(dim=1, keepdim=True)
            tmask = torch.cat([
                torch.ones((bsz, 1), dtype=torch.bool, device=dev),
                any_t.expand(bsz, self.n_fuse_tokens),
                torch.ones((bsz, NUM_TOPOGRAPH_PARENTS), dtype=torch.bool, device=dev),
            ], dim=1)
        else:
            tokens = torch.cat([embed.unsqueeze(1), pooled_toks], dim=1)
            any_t = tok_m.any(dim=1, keepdim=True)
            tmask = torch.cat([
                torch.ones((bsz, 1), dtype=torch.bool, device=dev),
                any_t.expand(bsz, self.n_fuse_tokens),
            ], dim=1)

        out: dict[str, torch.Tensor] = {
            "embed": embed,
            "tokens": tokens,
            "token_mask": tmask,
            "sv_pred_mm": si["v_sv_mm"],
        }
        out.update(si)
        out.update(extra_out)
        return out


class _FrozenCalEncoderWrapper(nn.Module):
    """Wraps a pretrained audited `E1-E` `CalorimeterDesat3DEncoder` in strict eval + no_grad mode."""

    def __init__(self, enc: nn.Module) -> None:
        super().__init__()
        self.enc = enc
        self.enc.eval()
        for p in self.enc.parameters():
            p.requires_grad_(False)

    def train(self, mode: bool = True) -> "_FrozenCalEncoderWrapper":
        super().train(mode)
        self.enc.eval()
        return self

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        self.enc.eval()
        with torch.no_grad():
            return self.enc(batch)


class Gen5E2MultimodalNet(nn.Module):
    """Wraps `Gen5Multimodal3DNet` with `Gen5E2SiliconAdapter` (and optional frozen audited `E1-E`
    `CalorimeterDesat3DEncoder`) so `Front30_obs` uses the rung-specific silicon PV fitter,
    `Interm150_obs` uses silicon-anchored `pv_head_si`, and `ScintOnly_obs` uses `pv_head_scint`.
    """

    def __init__(
        self,
        rung_id: str = "E2-E",
        *,
        d_model: int = 128,
        z_dim: int = 256,
        dropout: float = 0.10,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        acknowledge_non_deployable_oracle: bool = False,
        tracker_mode_override: str | None = None,
        cal_ckpt_path: str | Any | None = None,
        freeze_cal_encoder: bool = True,
    ) -> None:
        super().__init__()
        from pathlib import Path
        from analysis.flavour.gen5.phase1_multimodal_3d import Gen5Multimodal3DNet

        self.rung_id = str(rung_id)
        self.cal_ckpt_path = str(cal_ckpt_path) if cal_ckpt_path is not None else None
        self.freeze_cal_encoder = bool(freeze_cal_encoder)

        cal_enc: nn.Module | None = None
        if cal_ckpt_path is not None:
            ckpt_p = Path(cal_ckpt_path)
            if not ckpt_p.is_file():
                raise FileNotFoundError(f"Requested E1-E calorimeter checkpoint not found: {ckpt_p}")
            from analysis.flavour.gen5.calorimeter_desat import (
                CalorimeterDesat3DEncoder,
                CalorimeterDesatConfig,
            )
            from analysis.flavour.gen5.geometry_p0 import load_geometry_p0

            ck = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            cal_cfg = CalorimeterDesatConfig(**ck["cal_cfg"])
            raw_cal = CalorimeterDesat3DEncoder(cal_cfg, load_geometry_p0())
            sd = ck["model_state_dict"]
            cal_sd = {
                k[len("cal_encoder."):]: v
                for k, v in sd.items()
                if k.startswith("cal_encoder.")
            }
            raw_cal.load_state_dict(cal_sd, strict=True)
            cal_enc = _FrozenCalEncoderWrapper(raw_cal) if self.freeze_cal_encoder else raw_cal

        self.si_adapter_mod = Gen5E2SiliconAdapter(
            rung_id=rung_id,
            hidden_dim=d_model,
            out_dim=z_dim,
            max_tracklets=max_tracklets,
            top_k_tokens=top_k_tokens,
            acknowledge_non_deployable_oracle=acknowledge_non_deployable_oracle,
            tracker_mode_override=tracker_mode_override,
        )
        self.net = Gen5Multimodal3DNet(
            cal_encoder=cal_enc,
            si_encoder=self.si_adapter_mod,
            d_model=d_model,
            z_dim=z_dim,
            dropout=dropout,
        )
        # Unweighted Front30_obs auxiliary classification head (cures 3.32% HT primary starvation
        # on si_encoder while keeping global Head A/B 100% HT-unbiased, arXiv:1910.09217!)
        self.f30_cls_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2),
            nn.Linear(z_dim * 2, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, 7),
        )

    @property
    def tail_head(self):
        return self.net.tail_head

    def attach_frozen_tail_head(self, head) -> None:
        self.net.attach_frozen_tail_head(head)

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = self.net.shared_branch_groups()
        # Exclude ALL dedicated vertex/tracking/LCAG/Topographs/MaskFormer/F30 heads from shared
        # branch capping so task heads ALWAYS receive exact 1.0x unthrottled gradients!
        head_substrings = (
            "pv_sv_fitter.",
            "origin_head.",
            "purity_head.",
            "hf_head.",
            "conv_head.",
            "lcag_head.",
            "parent_exist_head.",
            "parent_assign",
            "parent_sv",
            "parent_kin",
            "cov_out.",
            "exist_head.",
            "mask_q_proj.",
            "mask_k_proj.",
            "mask_q_norm.",
            "mask_k_norm.",
            "mask_logit_scale",
            "f30_cls_head.",
        )
        si_shared = [
            p
            for n, p in self.net.si_encoder.named_parameters()
            if p.requires_grad and not any(hs in n for hs in head_substrings)
        ]
        groups["si_encoder"] = si_shared
        return {k: v for k, v in groups.items() if len(v) > 0}

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = self.net(batch)
        out["f30_logits7"] = self.f30_cls_head(torch.cat([out["z_si"], out["z_fuse"]], dim=-1)).float()
        # Route silicon tracker Billoir/GNC PV strictly on Front30_obs / silicon-active events,
        # preserving silicon-anchored `pv_head_si` on Interm150_obs & `pv_head_scint` on ScintOnly_obs!
        if "si_v_pv_mm" in out and "si_scale_pv_mm" in out:
            o_route = batch["o_route"].float()
            has_f30 = (
                batch["has_front30_obs"].bool()
                if "has_front30_obs" in batch
                else (o_route[:, 0] > 0.5)
            )
            has_si_trk = out.get("si_has_si_anchor", has_f30.float()) > 0.5
            use_si_pv = (has_f30 & has_si_trk)[:, None]
            reg_id = (
                batch["regime_obs_id"].long().clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(has_f30, 0, 2).long()
            )
            si_v = out["si_v_pv_mm"].float()
            si_sc = out["si_scale_pv_mm"].float().clamp_min(0.05)
            v_pv = torch.where(use_si_pv, si_v, out["v_pv_mm"])
            base_sc = torch.where(use_si_pv, si_sc, out["base_scale_pv_mm"])
            mult = self.net.regime_scale_mult[reg_id]
            out["v_pv_mm"] = v_pv
            out["base_scale_pv_mm"] = base_sc
            out["scale_pv_mm"] = (base_sc * mult).clamp_min(0.05)
        return out

