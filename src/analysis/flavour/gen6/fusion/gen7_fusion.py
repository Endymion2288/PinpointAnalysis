"""Gen7 Module E: Hardware-Native Stage III & Stage IV Fusion (`M = 32` Static-Bias BF16
`MIParT` & `Flash-L-GATr` — ZERO `(B, 64, 64, 64)` HBM Edge Tensors!).

Implements:
1. `Gen7CrossModalFlexFusion` (Stage III):
   - Cross-attends `M = 32` learned particle queries directly to
     `[si_trks (M_trk, masked by has_vtx_si_obs) || cal_sub_2d (K_sub) || spec_slots (8) || ipt_trks (4)]`
     via 2 layers of BF16 `F.scaled_dot_product_attention` with static additive Highland-MCS
     (`O(1)` exact cumulative `X0(z)` table from `load_exact_slab_stack_105()`) + Magnet-0 bend
     (`dy_M0 = 221.1295 GeV*mm`, `dty_M0 = 0.256323 GeV*rad`) bias.
   - Eliminates legacy 5-step FP32 Sinkhorn UOT while preserving canonical `part_out` contract.
2. `Gen7StaticBiasMIParT` (`gen7_fusion_mode == "static_mipart_32"`):
   - Computes 18D pairwise skew-DCA + light-cone `Cl(1,3)` inner product + spatial Plücker `d0^2`
     ONCE on `M = 32` tokens in centered FP32 (`0.94 MB` @ `B=128`).
   - Projects ONCE (`18 -> 32 -> n_heads`) into a STATIC BF16 attention bias `B_phys (B, H, 32, 32)`
     (`2.0 MB` @ `B=128` vs `19.05 GB` Evoformer -> `>1,000x` smaller, MIParT `arXiv:2407.08682`!).
   - Runs natively on `F.scaled_dot_product_attention` with ZERO `triton` dependency.
3. `Gen7FlashLGATr` (`gen7_fusion_mode == "flash_lgatr_32"`):
   - Pre-multiplies `Q_mv` by `Cl(1,3)` metric signature `inner_sig` so multivector inner-product
     attention maps 100% onto standard BF16 SDPA (`arXiv:2411.00446` Eq. 12), with grade-sparse
     bilinear geometric product (`64` ops vs `4,096` Cayley!).
4. `Gen7TopoDecayReasoner`:
   - Wraps `Gen7StaticBiasMIParT` or `Gen7FlashLGATr`, 7-Node Topographs, `CleanFastMTTv2`
     (consuming generalized `cos_phi_eH` / `cos_phi_mipH` / `rear_mip_trail_st_frac`), and
     Anti-Drowning Orthogonal Subspace Readout `[z_iso || z_bulk || z_kin]`.
   - Gates orphan `true_lcag_logits` OFF cleanly (`compute_lcag_logits=False` -> 0 extra alloc).

Zero BatchNorm, zero `.item()`/`.any()` host syncs, `torch.compile(mode="default", dynamic=True)` clean.
"""

from __future__ import annotations

import math
from typing import Literal, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen5.geometry_p0 import (
    MAGNET_BORE_X_MM,
    MAGNET_BORE_Y_MM,
    TRACKER_Z_MM,
    X0_AIR_MM,
    load_exact_slab_stack_105,
)
from analysis.flavour.gen6.digitizer_and_stress import (
    MAGNET0_DTY_G7_GEV_RAD,
    MAGNET0_DY_G7_GEV_MM,
)
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import (
    RMSNorm,
    SwiGLUFFN,
)
from analysis.flavour.gen6.fusion.topodecay import (
    CleanFastMTTv2,
    cl13_spatial_bivector_d0_sq_fp32,
)

_HIGHLAND_C = 0.0136


def _build_cum_x0_knots() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sorted `O(1)` cumulative radiation length `I0(z) = integral dX/X0` from `load_exact_slab_stack_105()`."""
    slabs = load_exact_slab_stack_105()
    z_lo = slabs[:, 0]
    z_hi = slabs[:, 1]
    inv_x0 = 1.0 / np.maximum(slabs[:, 3], 1e-6)
    knots = np.unique(np.concatenate([z_lo, z_hi]))
    mids = 0.5 * (knots[:-1] + knots[1:])
    rho = np.full(len(mids), 1.0 / X0_AIR_MM, dtype=np.float64)
    for s in range(slabs.shape[0]):
        rho[(mids >= z_lo[s]) & (mids <= z_hi[s])] = inv_x0[s]
    i0 = np.concatenate([[0.0], np.cumsum(rho * (knots[1:] - knots[:-1]))])
    return knots.astype(np.float32), rho.astype(np.float32), i0[:-1].astype(np.float32)


def compute_pairwise_invariants_18d_fp32(
    part_xyz: torch.Tensor,    # (B, M, 3) float32 [mm]
    part_dir: torch.Tensor,    # (B, M, 3) float32
    part_p4: torch.Tensor,     # (B, M, 4) float32 [E, px, py, pz] [GeV]
    part_charge: torch.Tensor, # (B, M) float32
    v_pv_mm: torch.Tensor,     # (B, 3) float32 [mm]
    part_mask: torch.Tensor,   # (B, M) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass centered-FP32 18D pairwise skew-DCA + light-cone `Cl(1,3)` + Plücker `d0^2`
    invariants on `M = 32` particle tokens (`0.94 MB` @ `B=128`, ZERO FP64 slowdown!).
    """
    dev = part_xyz.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        v0 = v_pv_mm.float()
        # Center coordinates at PV so |r| < 200 mm -> sub-0.02 um FP32 precision
        r = part_xyz.float() - v0.unsqueeze(1)  # (B, M, 3)
        u = F.normalize(part_dir.float(), dim=-1, eps=1e-6)
        p4 = part_p4.float()
        q = part_charge.float()
        m_f = part_mask.float()
        pair_m = m_f[:, :, None] * m_f[:, None, :]

        # Skew-line closest approach between rays (r_i, u_i) and (r_j, u_j)
        # Use exact ||u_i x u_j||^2 (ZERO FP32 cancellation at dtheta < 1 mrad) + smooth parallel-ray blend!
        dr = r[:, :, None, :] - r[:, None, :, :]          # (B, M, M, 3)
        ui = u[:, :, None, :]
        uj = u[:, None, :, :]
        b_dot = (ui * uj).sum(dim=-1).clamp(-1.0, 1.0)
        d_u = (dr * ui).sum(dim=-1)
        e_u = (dr * uj).sum(dim=-1)
        du_vec = ui - uj
        du_sq = (du_vec * du_vec).sum(dim=-1).clamp_min(0.0)
        du_norm = torch.sqrt(du_sq + 1e-16)
        u_cross = torch.cross(ui.expand_as(dr), uj.expand_as(dr), dim=-1)
        delta = (u_cross * u_cross).sum(dim=-1).clamp_min(0.0)
        reg = 1e-10
        denom = delta + reg
        alpha = delta / denom  # -> 0 smoothly when rays are collinear, -> 1 otherwise
        s_skew = (b_dot * e_u - d_u) / denom
        t_skew = (e_u - b_dot * d_u) / denom
        s_par = -0.5 * d_u
        t_par = 0.5 * e_u
        s_star = (alpha * s_skew + (1.0 - alpha) * s_par).clamp(-500.0, 500.0)
        t_star = (alpha * t_skew + (1.0 - alpha) * t_par).clamp(-500.0, 500.0)

        p_i = r[:, :, None, :] + s_star.unsqueeze(-1) * ui
        p_j = r[:, None, :, :] + t_star.unsqueeze(-1) * uj
        dca_vec = p_i - p_j
        dca_mm = torch.sqrt((dca_vec * dca_vec).sum(dim=-1).clamp_min(0.0) + 1e-10)
        v_mid = 0.5 * (p_i + p_j)  # centered wrt PV!
        v_mid_z = v_mid[..., 2]
        v_mid_r = torch.sqrt((v_mid * v_mid).sum(dim=-1).clamp_min(0.0) + 1e-10)

        # Cancellation-free light-cone Cl(1,3) inner product & invariant mass (exact at 3 TeV, 0.01 mrad!)
        pmag = torch.sqrt((p4[..., 1:4] * p4[..., 1:4]).sum(dim=-1).clamp_min(1e-12))
        e_raw = torch.maximum(p4[..., 0].clamp_min(1e-4), pmag)
        up = p4[..., 1:4] / pmag.unsqueeze(-1)
        dup_sq = (up[:, :, None, :] - up[:, None, :, :]).pow(2).sum(dim=-1).clamp_min(0.0)
        de_mass = (e_raw - pmag).clamp_min(0.0)
        e_i = e_raw[:, :, None]
        e_j = e_raw[:, None, :]
        pm_i = pmag[:, :, None]
        pm_j = pmag[:, None, :]
        # Exact identity: E_i E_j - p_i . p_j = (E_i - |p_i|) E_j + |p_i| (E_j - |p_j|) + 0.5 |p_i| |p_j| ||u_i - u_j||^2 >= 0
        mink_ij = (de_mass[:, :, None] * e_j + pm_i * de_mass[:, None, :] + 0.5 * pm_i * pm_j * dup_sq).clamp_min(0.0)
        m2_self = (de_mass * (e_raw + pmag)).clamp_min(0.0)
        m2_ij = (m2_self[:, :, None] + m2_self[:, None, :] + 2.0 * mink_ij).clamp_min(0.0)
        m_ij = torch.sqrt(m2_ij + 1e-12)

        e_min = torch.minimum(e_i, e_j)
        e_sum = (e_i + e_j).clamp_min(1e-4)
        z_frac = e_min / e_sum
        # Cancellation-free small-angle dtheta = 2 * asin(0.5 * ||u_i - u_j||) (resolves << 1 mrad tau/pi0!)
        dtheta = 2.0 * torch.asin((0.5 * du_norm).clamp(0.0, 1.0 - 1e-6))
        kt = e_min * torch.sqrt(delta + 1e-16)

        # Spatial Plücker d0^2 per particle
        _, d0_sq_mm2 = cl13_spatial_bivector_d0_sq_fp32(r, p4[..., 1:4])
        d0_i = torch.sqrt(d0_sq_mm2.clamp_min(0.0) + 1e-10)

        # Charge product & relative transverse separation
        qq = q[:, :, None] * q[:, None, :]
        q_sum = q[:, :, None] + q[:, None, :]
        dxy_start = torch.sqrt(dr[..., 0].pow(2) + dr[..., 1].pow(2) + 1e-10)
        dz_start = dr[..., 2]

        pair_18 = torch.stack(
            [
                torch.log1p(dca_mm * 100.0),
                torch.asinh(dca_mm),
                torch.asinh(v_mid_z / 50.0),
                torch.log1p(v_mid_r / 10.0),
                b_dot,
                dtheta,
                torch.log1p(m_ij),
                torch.asinh(mink_ij / 10.0),
                torch.log1p(kt),
                z_frac,
                torch.log1p(e_sum),
                qq,
                q_sum,
                torch.asinh(s_star / 100.0),
                torch.asinh(t_star / 100.0),
                torch.log1p(dxy_start / 10.0),
                torch.asinh(dz_start / 200.0),
                torch.log1p((d0_i[:, :, None] + d0_i[:, None, :]) * 100.0),
            ],
            dim=-1,
        ) * pair_m.unsqueeze(-1)  # (B, M, M, 18)
        return pair_18, d0_sq_mm2


# ---------------------------------------------------------------------------
# 1. Stage III: Gen7CrossModalFlexFusion (M = 32, Highland-MCS + M0 Static Bias)
# ---------------------------------------------------------------------------


class Gen7CrossModalFlexFusion(nn.Module):
    """Gen7 Stage III cross-modal particle fusion (`M = 32` particle queries, 2 BF16 SDPA layers,
    exact `O(1)` Highland-MCS + Magnet-0 bend additive bias, ZERO 5-step Sinkhorn UOT!).
    """

    def __init__(
        self,
        d_si: int = 128,
        d_cal: int = 128,
        d_spec: int = 128,
        d_fuse: int = 256,
        *,
        n_particle_slots: int = 32,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.08,
        gen74_hgpflow_mu_iso: bool = False,
        gen74_uncollapse_si_slots: bool = False,
        gen741_siclean: bool = False,
    ) -> None:
        super().__init__()
        self.d_fuse = int(d_fuse)
        self.n_particle_slots = int(n_particle_slots)
        self.n_heads = n_heads if d_fuse % n_heads == 0 else 4
        self.head_dim = d_fuse // self.n_heads
        self.gen74_hgpflow_mu_iso = bool(gen74_hgpflow_mu_iso)
        self.gen74_uncollapse_si_slots = bool(gen74_uncollapse_si_slots)
        self.gen741_siclean = bool(gen741_siclean)

        knots, rho, i0 = _build_cum_x0_knots()
        self.register_buffer("_x0_knots", torch.tensor(knots, dtype=torch.float32), persistent=False)
        self.register_buffer("_x0_rho", torch.tensor(rho, dtype=torch.float32), persistent=False)
        self.register_buffer("_x0_i0", torch.tensor(i0, dtype=torch.float32), persistent=False)

        # Modality input projections -> d_fuse
        # Gen7.4.1 G741-A appends ONLY pure-geometric asinh(trk_signed_ip_sig/2) (+1 dim, NO trk_gn2_probs shortcut!)
        si_in_d = d_si + (14 if self.gen74_uncollapse_si_slots else (8 if self.gen741_siclean else 7))
        spec_in_d = d_spec + (9 if self.gen74_hgpflow_mu_iso else 8)
        self.si_proj = nn.Sequential(RMSNorm(si_in_d), nn.Linear(si_in_d, d_fuse), RMSNorm(d_fuse))
        self.cal_proj = nn.Sequential(RMSNorm(d_cal + 9), nn.Linear(d_cal + 9, d_fuse), RMSNorm(d_fuse))
        self.spec_proj = nn.Sequential(RMSNorm(spec_in_d), nn.Linear(spec_in_d, d_fuse), RMSNorm(d_fuse))
        self.ipt_proj = nn.Sequential(RMSNorm(d_si + 6), nn.Linear(d_si + 6, d_fuse), RMSNorm(d_fuse))
        self.mod_emb = nn.Embedding(4, d_fuse)

        self.part_queries = nn.Parameter(torch.randn(1, self.n_particle_slots, d_fuse) * (1.0 / math.sqrt(d_fuse)))
        # Static per-head physics bias projector: 6D source-query compatibility -> n_heads
        self.phys_bias_mlp = nn.Sequential(
            nn.Linear(6, 24),
            nn.SiLU(),
            nn.Linear(24, self.n_heads),
        )
        nn.init.zeros_(self.phys_bias_mlp[-1].weight)
        nn.init.zeros_(self.phys_bias_mlp[-1].bias)
        self.q_z_focus = nn.Parameter(torch.linspace(-2950.0, -1700.0, self.n_particle_slots))

        self.layers = nn.ModuleList()
        n_l = max(1, int(n_layers))
        for _ in range(n_l):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "q_norm": RMSNorm(d_fuse),
                        "kv_norm": RMSNorm(d_fuse),
                        "q_proj": nn.Linear(d_fuse, d_fuse, bias=False),
                        "k_proj": nn.Linear(d_fuse, d_fuse, bias=False),
                        "v_proj": nn.Linear(d_fuse, d_fuse, bias=False),
                        "q_head_norm": RMSNorm(self.head_dim),
                        "k_head_norm": RMSNorm(self.head_dim),
                        "o_proj": nn.Linear(d_fuse, d_fuse, bias=False),
                        "attn_post_norm": RMSNorm(d_fuse),
                        "ffn_norm": RMSNorm(d_fuse),
                        "ffn": SwiGLUFFN(d_fuse, hidden_dim=d_fuse * 2, dropout=dropout),
                        "ffn_post_norm": RMSNorm(d_fuse),
                    }
                )
            )
        self.res_attn = nn.ParameterList([nn.Parameter(torch.full((d_fuse,), 0.2)) for _ in range(n_l)])
        self.res_ffn = nn.ParameterList([nn.Parameter(torch.full((d_fuse,), 0.2)) for _ in range(n_l)])
        self.out_norm = RMSNorm(d_fuse)
        # Particle physical parameter & PID heads
        self.part_phys_head = nn.Linear(d_fuse, 10)  # [dx, dy, dz, tx, ty, log_e, q_logit, exist_logit, neut_logit, pi0_logit]
        self.part_pid_head = nn.Linear(d_fuse, 6)
        # Joint shared PID fusion
        self.joint_shared_proj = nn.Sequential(
            RMSNorm(d_si + d_cal + d_spec),
            nn.Linear(d_si + d_cal + d_spec, d_fuse),
            nn.SiLU(),
            nn.Linear(d_fuse, d_fuse),
            RMSNorm(d_fuse),
        )

    def _eval_cum_x0(self, z_mm: torch.Tensor) -> torch.Tensor:
        n_int = int(self._x0_rho.shape[0])
        zc = z_mm.clamp(self._x0_knots[0], self._x0_knots[-1])
        idx = (torch.searchsorted(self._x0_knots, zc, right=True) - 1).clamp(0, n_int - 1)
        t0 = self._x0_knots[idx]
        t1 = self._x0_knots[idx + 1]
        return self._x0_i0[idx] + self._x0_rho[idx] * (zc.clamp(t0, t1) - t0)

    def forward(
        self,
        si_out: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        *,
        v_anchor_mm: torch.Tensor | None = None,
        has_downstream_si_obs: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cal_sub_feat = cal_out["cal_sub_feat"]
        bsz = int(cal_sub_feat.shape[0])
        dev = cal_sub_feat.device
        dtype = cal_sub_feat.dtype
        va = (
            v_anchor_mm.float()
            if v_anchor_mm is not None
            else torch.tensor([[0.0, 0.0, -2400.0]], dtype=torch.float32, device=dev).expand(bsz, 3)
        )
        has_vtx_b = has_si_obs.to(device=dev, dtype=torch.bool)
        has_down_b = (
            has_downstream_si_obs.to(device=dev, dtype=torch.bool)
            if has_downstream_si_obs is not None
            else has_vtx_b
        )

        # 1. Build unified source tokens: [si_trks || cal_sub_2d || spec_slots || ipt_trks]
        # (a) Vertex Si tracks (masked strictly by has_vtx_si_obs)
        trk_f = si_out["trk_feat"].to(dtype)
        trk_st = si_out["trk_state_0"].float()
        trk_m = si_out["trk_mask"].bool() & has_vtx_b.unsqueeze(1)
        trk_ip = si_out.get("trk_ip_sig", torch.zeros_like(trk_m, dtype=torch.float32)).float()
        trk_2x = si_out.get("trk_is_2xmip_prob", torch.zeros_like(trk_m, dtype=torch.float32)).float()
        si_g = torch.stack(
            [
                (trk_st[..., 0] - va[:, 0:1]) / 100.0,
                (trk_st[..., 1] - va[:, 1:2]) / 100.0,
                (trk_st[..., 2] - va[:, 2:3]) / 500.0,
                trk_st[..., 3].clamp(-0.6, 0.6),
                trk_st[..., 4].clamp(-0.6, 0.6),
                torch.log1p(trk_ip.clamp_min(0.0)),
                trk_2x,
            ],
            dim=-1,
        )
        if self.gen74_uncollapse_si_slots:
            trk_sip = si_out.get("trk_signed_ip_sig", torch.zeros_like(trk_ip)).float()
            trk_gn2 = si_out.get(
                "trk_gn2_probs",
                torch.zeros((bsz, int(trk_m.shape[1]), 6), dtype=torch.float32, device=dev),
            ).float()
            si_g = torch.cat([si_g, torch.asinh(trk_sip / 2.0).unsqueeze(-1), trk_gn2], dim=-1)
        elif self.gen741_siclean:
            trk_sip = si_out.get("trk_signed_ip_sig", torch.zeros_like(trk_ip)).float()
            si_g = torch.cat([si_g, torch.asinh(trk_sip / 2.0).unsqueeze(-1)], dim=-1)
        h_si = self.si_proj(torch.cat([trk_f, si_g.to(dtype)], dim=-1)) + self.mod_emb.weight[0].to(dtype)
        h_si = h_si * trk_m.to(dtype).unsqueeze(-1)
        z_si = trk_st[..., 2]

        # (b) Sparse 2D bar-level calorimeter sub-showers
        c_xyz = cal_out["cal_sub_xyz_mm"].float()
        c_e = cal_out["cal_sub_e_mev"].float()
        c_m = cal_out["cal_sub_mask"].bool()
        c_tp = cal_out.get(
            "cal_sub_type_probs",
            torch.full((bsz, int(c_e.shape[1]), 4), 0.25, dtype=torch.float32, device=dev),
        ).float()
        c_g = torch.cat(
            [
                (c_xyz[..., 0:1] - va[:, 0:1, None]) / 150.0,
                (c_xyz[..., 1:2] - va[:, 1:2, None]) / 150.0,
                (c_xyz[..., 2:3] - va[:, 2:3, None]) / 500.0,
                torch.log1p(c_e.clamp_min(0.0)).unsqueeze(-1) / 8.0,
                c_m.float().unsqueeze(-1),
                c_tp,
            ],
            dim=-1,
        )  # (B, K_sub, 9)
        h_cal = self.cal_proj(torch.cat([cal_sub_feat, c_g.to(dtype)], dim=-1)) + self.mod_emb.weight[1].to(dtype)
        h_cal = h_cal * c_m.to(dtype).unsqueeze(-1)
        z_cal = c_xyz[..., 2]

        # (c) Spectrometer track slots (8)
        s_f = spec_out["spec_feat"].to(dtype)
        s_xyz = spec_out["spec_xyz_mm"].float()
        s_dir = spec_out["spec_dir"].float()
        s_p4 = spec_out["spec_p4_gev"].float()
        s_qp = spec_out["spec_qp"].float()
        s_m = spec_out["spec_mask"].bool()
        s_g = torch.stack(
            [
                (s_xyz[..., 0] - MAGNET_BORE_X_MM) / 100.0,
                (s_xyz[..., 1] - MAGNET_BORE_Y_MM) / 100.0,
                s_dir[..., 0],
                s_dir[..., 1],
                s_dir[..., 2],
                torch.log1p(s_p4[..., 0].clamp_min(0.0)) / 8.0,
                s_qp.clamp(-0.5, 0.5),
                s_m.float(),
            ],
            dim=-1,
        )
        if self.gen74_hgpflow_mu_iso:
            g_iso_sp = spec_out.get("g_mu_iso", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float()
            s_g = torch.cat([s_g, g_iso_sp.view(bsz, 1, 1).expand(bsz, int(s_m.shape[1]), 1)], dim=-1)
        h_spec = self.spec_proj(torch.cat([s_f, s_g.to(dtype)], dim=-1)) + self.mod_emb.weight[2].to(dtype)
        h_spec = h_spec * s_m.to(dtype).unsqueeze(-1)
        z_spec = s_xyz[..., 2]

        # (d) IPT exit tracklets (4, masked strictly by has_downstream_si_obs)
        if "ipt_trk_feat" in si_out:
            i_f = si_out["ipt_trk_feat"].to(dtype)
            i_xyz = si_out["ipt_trk_xyz_mm"].float()
            i_dir = si_out["ipt_trk_dir"].float()
            i_m = si_out["ipt_trk_mask"].bool() & has_down_b.unsqueeze(1)
        else:
            d_si_in = int(trk_f.shape[-1])
            i_f = torch.zeros((bsz, 4, d_si_in), dtype=dtype, device=dev)
            i_xyz = torch.zeros((bsz, 4, 3), dtype=torch.float32, device=dev)
            i_dir = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(bsz, 4, 3)
            i_m = torch.zeros((bsz, 4), dtype=torch.bool, device=dev)
        i_g = torch.cat(
            [
                (i_xyz[..., 0:1] - va[:, 0:1, None]) / 150.0,
                (i_xyz[..., 1:2] - va[:, 1:2, None]) / 150.0,
                (i_xyz[..., 2:3] + 1705.0) / 100.0,
                i_dir[..., 0:2],
                i_m.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        h_ipt = self.ipt_proj(torch.cat([i_f, i_g.to(dtype)], dim=-1)) + self.mod_emb.weight[3].to(dtype)
        h_ipt = h_ipt * i_m.to(dtype).unsqueeze(-1)
        z_ipt = i_xyz[..., 2]

        src_h = torch.cat([h_si, h_cal, h_spec, h_ipt], dim=1)          # (B, N_src, d_fuse)
        src_mask = torch.cat([trk_m, c_m, s_m, i_m], dim=1)             # (B, N_src) bool
        src_z = torch.cat([z_si, z_cal, z_spec, z_ipt], dim=1)          # (B, N_src)
        n_si, n_cal, n_sp, n_ip = int(h_si.shape[1]), int(h_cal.shape[1]), int(h_spec.shape[1]), int(h_ipt.shape[1])
        n_src = int(src_h.shape[1])

        # 2. Static additive Highland-MCS + Magnet-0 bend bias `(B, H, M, N_src)` in FP32
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            x0_src = self._eval_cum_x0(src_z)                              # (B, N_src)
            x0_q = self._eval_cum_x0(self.q_z_focus.view(1, -1))           # (1, M)
            dx0 = (x0_src[:, None, :] - x0_q[:, :, None]).abs().clamp_min(1e-4)  # (B, M, N_src)
            theta_mcs = (_HIGHLAND_C / 10.0) * torch.sqrt(dx0) * (1.0 + 0.038 * torch.log(dx0)).clamp_min(0.25)

            dz_qs = (src_z[:, None, :] - self.q_z_focus.view(1, -1, 1)) / 1000.0
            # Signed Magnet-0 bend & deflection on spectrometer columns (preserves mu+/mu- sign; active across M0; out-of-place F.pad)
            is_spec_col = F.pad(torch.ones((1, 1, n_sp), dtype=torch.float32, device=dev), (n_si + n_cal, n_ip))
            q_cross_m0 = (self.q_z_focus.view(1, -1, 1) < -100.0).float()  # queries upstream of M0
            m0_bend = F.pad(
                (float(MAGNET0_DY_G7_GEV_MM) * s_qp).clamp(-50.0, 50.0) / 50.0,
                (n_si + n_cal, n_ip),
            )
            m0_dty = F.pad(
                (float(MAGNET0_DTY_G7_GEV_RAD) * s_qp).clamp(-0.2, 0.2) / 0.2,
                (n_si + n_cal, n_ip),
            )
            mod_norm = torch.cat(
                [
                    torch.zeros((n_si,), dtype=torch.float32, device=dev),
                    torch.full((n_cal,), 0.33, dtype=torch.float32, device=dev),
                    torch.full((n_sp,), 0.67, dtype=torch.float32, device=dev),
                    torch.ones((n_ip,), dtype=torch.float32, device=dev),
                ],
                dim=0,
            ).view(1, 1, n_src).expand(bsz, self.n_particle_slots, n_src)

            bias_in = torch.stack(
                [
                    torch.log1p(dx0) / 5.0,
                    torch.log1p(theta_mcs * 100.0),
                    dz_qs.clamp(-3.0, 3.0),
                    is_spec_col.expand(bsz, self.n_particle_slots, n_src),
                    m0_bend[:, None, :] * q_cross_m0,
                    m0_dty[:, None, :] * q_cross_m0 + 0.1 * mod_norm,
                ],
                dim=-1,
            )  # (B, M, N_src, 6)
            any_src = src_mask.float().sum(dim=1, keepdim=True) > 0.5
            src_safe = torch.cat([src_mask[:, :1] | (~any_src), src_mask[:, 1:]], dim=1)

        # Evaluate `phys_bias_mlp` outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        phys_bias_raw = self.phys_bias_mlp(bias_in.to(dtype))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            phys_bias = (6.0 * torch.tanh(phys_bias_raw.float() / 6.0)).permute(0, 3, 1, 2)  # (B, H, M, N_src)
            attn_bias = torch.where(
                src_safe[:, None, None, :],
                phys_bias,
                torch.full_like(phys_bias, -1e4),
            )

        # 3. 2-layer BF16 SDPA cross-attention w/ QK-RMSNorm + Sandwich-RMSNorm + res_scale=0.2
        q_h = self.part_queries.to(dtype).expand(bsz, -1, -1)
        attn_bias_d = attn_bias.to(dtype)
        for l_idx, layer in enumerate(self.layers):
            qn = layer["q_norm"](q_h)
            kvn = layer["kv_norm"](src_h)
            v = layer["v_proj"](kvn).view(bsz, n_src, self.n_heads, self.head_dim).transpose(1, 2)
            q = layer["q_head_norm"](layer["q_proj"](qn).view(bsz, self.n_particle_slots, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
            k = layer["k_head_norm"](layer["k_proj"](kvn).view(bsz, n_src, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias_d.to(v.dtype))
            attn_delta = layer["attn_post_norm"](layer["o_proj"](ao.transpose(1, 2).reshape(bsz, self.n_particle_slots, self.d_fuse)))
            q_h = q_h + self.res_attn[l_idx].to(dtype) * attn_delta
            ffn_delta = layer["ffn_post_norm"](layer["ffn"](layer["ffn_norm"](q_h)))
            q_h = q_h + self.res_ffn[l_idx].to(dtype) * ffn_delta
        part_feat = self.out_norm(q_h)

        # 4. Decode physical particle kinematics & canonical `part_out` contract in FP32
        # Evaluate linear heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        pr_raw = self.part_phys_head(part_feat)  # (B, M, 10)
        part_pid_raw = self.part_pid_head(part_feat)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pr = pr_raw.float()
            part_xyz_mm = va.unsqueeze(1) + torch.stack(
                [
                    120.0 * torch.tanh(pr[..., 0] / 3.0),
                    120.0 * torch.tanh(pr[..., 1] / 3.0),
                    500.0 * torch.tanh(pr[..., 2] / 3.0),
                ],
                dim=-1,
            )
            tx = 0.6 * torch.tanh(pr[..., 3])
            ty = 0.6 * torch.tanh(pr[..., 4])
            inv_n = torch.rsqrt(1.0 + tx * tx + ty * ty)
            part_dir = torch.stack([tx * inv_n, ty * inv_n, inv_n], dim=-1)
            e_p = torch.exp((2.0 + 4.5 * torch.tanh(pr[..., 5] / 2.0))).clamp(0.05, 2500.0)
            part_p4_gev = torch.cat([e_p.unsqueeze(-1), e_p.unsqueeze(-1) * part_dir], dim=-1)
            part_charge = torch.tanh(pr[..., 6])
            exist_prob = torch.sigmoid(pr[..., 7])
            part_mask = any_src & (exist_prob > 0.20)
            part_mask = part_mask | (F.one_hot(torch.zeros((bsz,), dtype=torch.long, device=dev), num_classes=self.n_particle_slots).bool() & any_src)
            part_p4_gev = part_p4_gev * part_mask.float().unsqueeze(-1)
            cal_neutral_frac = torch.sigmoid(pr[..., 8]) * part_mask.float()
            conv_pi0_score = torch.sigmoid(pr[..., 9]) * part_mask.float()
            part_pid_logits = part_pid_raw.float()
            trk_e_over_p = torch.ones((bsz, self.n_particle_slots), dtype=torch.float32, device=dev) * part_mask.float()
            # Compact row-stochastic placeholder matching canonical `uot_incidence` contract
            uot_incidence = torch.full(
                (bsz, n_src, self.n_particle_slots + 1),
                1.0 / float(self.n_particle_slots + 1),
                dtype=torch.float32,
                device=dev,
            )

        part_feat = part_feat * part_mask.to(dtype).unsqueeze(-1)

        # Global PID [Shared || Unique] fusion + mild orthogonality regularizer
        z_si_s = si_out["z_si_s"].to(dtype)
        z_si_u = si_out["z_si_u"].to(dtype)
        z_cal_s = cal_out["z_cal_s"].to(dtype)
        z_cal_u = cal_out["z_cal_u"].to(dtype)
        z_spec_s = spec_out["z_spec_s"].to(dtype)
        z_spec_u = spec_out["z_spec_u"].to(dtype)
        z_joint_shared = self.joint_shared_proj(torch.cat([z_si_s, z_cal_s, z_spec_s], dim=-1))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            c_si = (F.normalize(z_si_s.float(), dim=-1, eps=1e-6) * F.normalize(z_si_u.float(), dim=-1, eps=1e-6)).sum(dim=-1).pow(2)
            c_ca = (F.normalize(z_cal_s.float(), dim=-1, eps=1e-6) * F.normalize(z_cal_u.float(), dim=-1, eps=1e-6)).sum(dim=-1).pow(2)
            c_sp = (F.normalize(z_spec_s.float(), dim=-1, eps=1e-6) * F.normalize(z_spec_u.float(), dim=-1, eps=1e-6)).sum(dim=-1).pow(2)
            pid_orth_loss = (c_si * has_vtx_b.float() + c_ca + c_sp).mean()

        return {
            "part_feat": part_feat,
            "part_p4_gev": part_p4_gev,
            "part_xyz_mm": part_xyz_mm,
            "part_dir": part_dir,
            "part_charge": part_charge,
            "part_mask": part_mask,
            "part_pid_logits": part_pid_logits,
            "uot_incidence": uot_incidence,
            "cal_neutral_frac": cal_neutral_frac,
            "conv_pi0_score": conv_pi0_score,
            "trk_e_over_p": trk_e_over_p,
            "z_joint_shared": z_joint_shared,
            "pid_orth_loss": pid_orth_loss,
            "z_si_s": z_si_s,
            "z_si_u": z_si_u,
            "z_cal_s": z_cal_s,
            "z_cal_u": z_cal_u,
            "z_spec_s": z_spec_s,
            "z_spec_u": z_spec_u,
        }


# ---------------------------------------------------------------------------
# 2. Stage IV Backbones: Gen7StaticBiasMIParT & Gen7FlashLGATr (M = 32, 0 Evoformer!)
# ---------------------------------------------------------------------------


class Gen7StaticBiasMIParT(nn.Module):
    """True MIParT (`arXiv:2407.08682`): projects 18D pairwise invariants ONCE (`18 -> 32 -> H`)
    into a static BF16 attention bias `B_phys (B, H, 32, 32)` -> fused `F.scaled_dot_product_attention`!
    ZERO `(B, M, M, 64)` Evoformer edge tensors, ZERO `triton` dependency!
    """

    def __init__(self, d_fuse: int = 256, n_layers: int = 2, n_heads: int = 8, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_fuse = int(d_fuse)
        self.n_heads = n_heads if d_fuse % n_heads == 0 else 4
        self.head_dim = d_fuse // self.n_heads

        self.in_norm = RMSNorm(d_fuse)
        # Project 18D pairwise invariants ONCE -> static (B, H, M, M) bias
        self.bias_proj = nn.Sequential(
            nn.Linear(18, 32),
            RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, self.n_heads),
        )
        self.layers = nn.ModuleList()
        n_l = max(1, int(n_layers))
        for _ in range(n_l):
            self.layers.append(
                nn.ModuleDict(
                    {
                        "norm1": RMSNorm(d_fuse),
                        "qkv": nn.Linear(d_fuse, 3 * d_fuse, bias=False),
                        "q_head_norm": RMSNorm(self.head_dim),
                        "k_head_norm": RMSNorm(self.head_dim),
                        "proj": nn.Linear(d_fuse, d_fuse, bias=False),
                        "attn_post_norm": RMSNorm(d_fuse),
                        "norm2": RMSNorm(d_fuse),
                        "ffn": SwiGLUFFN(d_fuse, hidden_dim=d_fuse * 3, dropout=dropout),
                        "ffn_post_norm": RMSNorm(d_fuse),
                    }
                )
            )
        self.res_attn = nn.ParameterList([nn.Parameter(torch.full((d_fuse,), 0.2)) for _ in range(n_l)])
        self.res_ffn = nn.ParameterList([nn.Parameter(torch.full((d_fuse,), 0.2)) for _ in range(n_l)])
        self.out_norm = RMSNorm(d_fuse)

    def forward(
        self,
        part_feat: torch.Tensor,  # (B, M, d_fuse)
        pair_18: torch.Tensor,    # (B, M, M, 18) float32
        part_mask: torch.Tensor,  # (B, M) bool
    ) -> torch.Tensor:
        bsz, n_p, _ = part_feat.shape
        dev = part_feat.device
        dtype = part_feat.dtype

        b_phys_raw = self.bias_proj(pair_18.to(dtype))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            b_phys = (6.0 * torch.tanh(b_phys_raw.float() / 6.0)).permute(0, 3, 1, 2)  # (B, H, M, M)
            any_p = part_mask.float().sum(dim=1, keepdim=True) > 0.5
            pm_safe = torch.cat([part_mask[:, :1] | (~any_p), part_mask[:, 1:]], dim=1)
            eff_bias = torch.where(
                pm_safe[:, None, None, :],
                b_phys,
                torch.full_like(b_phys, -1e4),
            ).to(dtype)

        h = self.in_norm(part_feat) * part_mask.to(dtype).unsqueeze(-1)
        for l_idx, layer in enumerate(self.layers):
            qkv = layer["qkv"](layer["norm1"](h)).view(bsz, n_p, 3, self.n_heads, self.head_dim)
            v = qkv[:, :, 2].transpose(1, 2)
            q = layer["q_head_norm"](qkv[:, :, 0]).to(v.dtype).transpose(1, 2)
            k = layer["k_head_norm"](qkv[:, :, 1]).to(v.dtype).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=eff_bias.to(v.dtype))
            attn_delta = layer["attn_post_norm"](layer["proj"](ao.transpose(1, 2).reshape(bsz, n_p, self.d_fuse)))
            h = h + self.res_attn[l_idx].to(dtype) * attn_delta
            ffn_delta = layer["ffn_post_norm"](layer["ffn"](layer["norm2"](h)))
            h = h + self.res_ffn[l_idx].to(dtype) * ffn_delta
            h = h * part_mask.to(dtype).unsqueeze(-1)
        return self.out_norm(h) * part_mask.to(dtype).unsqueeze(-1)


class Cl13EquivariantMVRMSNorm(nn.Module):
    """Exact per-grade `Cl(1,3)` Multivector RMSNorm with Cartan-involution Euclidean spurion guard.

    Computes per-grade `.abs()` Minkowski quadratic forms in IEEE-FP32 (eliminating cross-grade sign
    cancellation) plus lab-frame timelike spurion term `alpha_null * ||X||_E^2 / 16` (`arXiv:2411.00446`
    §2.3) so even strictly massless/null 4-vectors (`p^2 == 0`) remain tightly bounded in native FP16:
      - `alpha_null == 0.0`: exact `SO^+(1,3)` Lorentz-equivariant (`< 1e-5` FP32).
      - `alpha_null == 0.05`: exact `SO(3)` rotation-equivariant + spurion-covariant `SO^+(1,3)`,
        with `|q_sig · k_sd| <= 640 << 65,504` (>100x FP16 margin).
    """

    def __init__(self, c_mv: int, *, eps: float = 1.0, alpha_null: float = 0.05) -> None:
        super().__init__()
        self.c_mv = int(c_mv)
        self.eps = float(eps)
        self.alpha_null = float(alpha_null)
        # Blade-independent channel gain (4D -> automatically routed to AdamW, commutes with all Cl(1,3) rotors!)
        self.gamma = nn.Parameter(torch.ones(1, 1, self.c_mv, 1, dtype=torch.float32))
        inner_sig = torch.tensor(
            [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
            dtype=torch.float32,
        )
        self.register_buffer("_inner_sig", inner_sig, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Normalize multivector `x: (B, M, C, 16)` strictly in IEEE-FP32."""
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            sq = xf * xf
            ms = sq * self._inner_sig.view(1, 1, 1, 16)
            # Per-grade absolute Minkowski quadratic forms (zero cross-grade sign cancellation!)
            g0 = ms[..., 0:1].abs()
            g1 = ms[..., 1:5].sum(dim=-1, keepdim=True).abs()
            g2 = ms[..., 5:11].sum(dim=-1, keepdim=True).abs()
            g3 = ms[..., 11:15].sum(dim=-1, keepdim=True).abs()
            g4 = ms[..., 15:16].abs()
            s_mink = (g0 + g1 + g2 + g3 + g4).mean(dim=-2, keepdim=True)  # (B, M, 1, 1)
            s_spur = sq.mean(dim=(-2, -1), keepdim=True)                  # (B, M, 1, 1)
            inv_rms = torch.rsqrt(s_mink + self.alpha_null * s_spur + self.eps)
            return xf * (self.gamma.float() * inv_rms)                    # (B, M, C, 16) float32


class Gen7FlashLGATr(nn.Module):
    """Hardware-native `Cl(1,3)` Flash-L-GATr (`arXiv:2411.00446` Eq. 12):
    pre-multiplies `Q_mv` by `Cl(1,3)` inner-product metric signature `inner_sig` so multivector
    attention maps 100% onto standard BF16/FP16 `F.scaled_dot_product_attention`, paired with a
    grade-sparse bilinear geometric product (`64` ops vs `4,096` Cayley!).
    """

    def __init__(
        self,
        d_fuse: int = 256,
        c_mv: int = 8,
        n_layers: int = 2,
        n_heads: int = 4,
        dropout: float = 0.08,
        mv_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        self.d_fuse = int(d_fuse)
        self.c_mv = int(c_mv)
        self.n_heads = n_heads if c_mv % n_heads == 0 else 2
        self.c_per_head = c_mv // self.n_heads
        self.mv_dim = self.c_mv * 16
        self.mv_rmsnorm = bool(mv_rmsnorm)

        # Exact Cl(1,3) (+,-,-,-) inner-product metric signature <x ~y>_0 across 16 basis blades
        # (verified vs arXiv:2411.00446 Eq. 12 & CL13_BASIS_MASKS in topodecay.py):
        # [1 (s); e0..e3 (+,-,-,-); e01..e23 (-,-,-,+,+,+); e012,e013,e023,e123 (+,+,+,-); e0123 (-)]
        inner_sig = torch.tensor(
            [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
            dtype=torch.float32,
        )
        self.register_buffer("_inner_sig", inner_sig, persistent=False)

        self.bias_proj = nn.Sequential(nn.Linear(18, 32), RMSNorm(32), nn.SiLU(), nn.Linear(32, self.n_heads))
        # Blade-independent channel-equivariant linear projections (commute with every Lorentz transformation)
        self.in_s_proj = nn.Linear(d_fuse, d_fuse)
        self.in_mv_scale = nn.Linear(d_fuse, c_mv * 3)  # scales for [scalar, p4-vec, dr-vec]

        self.layers = nn.ModuleList()
        for _ in range(max(1, int(n_layers))):
            layer_dict: dict[str, nn.Module] = {
                "s_norm": RMSNorm(d_fuse),
                "mv_q": nn.Linear(c_mv, c_mv, bias=False),
                "mv_k": nn.Linear(c_mv, c_mv, bias=False),
                "mv_v": nn.Linear(c_mv, c_mv, bias=False),
                "mv_o": nn.Linear(c_mv, c_mv, bias=False),
                "gp_l": nn.Linear(c_mv, c_mv, bias=False),
                "gp_r": nn.Linear(c_mv, c_mv, bias=False),
                "gp_o": nn.Linear(c_mv, c_mv, bias=False),
                "s_mix": nn.Linear(d_fuse + c_mv * 4, d_fuse),
                "s_ffn_norm": RMSNorm(d_fuse),
                "s_ffn": SwiGLUFFN(d_fuse, hidden_dim=d_fuse * 2, dropout=dropout),
            }
            if self.mv_rmsnorm:
                layer_dict["mv_norm_attn"] = Cl13EquivariantMVRMSNorm(self.c_mv)
                layer_dict["q_mv_norm"] = Cl13EquivariantMVRMSNorm(self.c_per_head)
                layer_dict["k_mv_norm"] = Cl13EquivariantMVRMSNorm(self.c_per_head)
                layer_dict["mv_norm_gp_in"] = Cl13EquivariantMVRMSNorm(self.c_mv)
                layer_dict["mv_norm_gp_out"] = Cl13EquivariantMVRMSNorm(self.c_mv)
            self.layers.append(nn.ModuleDict(layer_dict))
        if self.mv_rmsnorm:
            self.mv_out_norm: Cl13EquivariantMVRMSNorm | None = Cl13EquivariantMVRMSNorm(self.c_mv)
        else:
            self.mv_out_norm = None
        self.out_proj = nn.Sequential(RMSNorm(d_fuse + c_mv * 4), nn.Linear(d_fuse + c_mv * 4, d_fuse), RMSNorm(d_fuse))

    @staticmethod
    def _grade_sparse_gp_fp32(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Grade-sparse `Cl(1,3)` bilinear product (`64` ops vs `4,096` full Cayley table!) in FP32.
        Inputs `a, b: (B, M, C, 16)` with blades `[s(0), v(1..4), b0i(5..7), bij(8..10), t(11..14), ps(15)]`.
        """
        sa, sb = a[..., 0:1], b[..., 0:1]
        va, vb = a[..., 1:5], b[..., 1:5]
        # Minkowski vector dot product: a0*b0 - a1*b1 - a2*b2 - a3*b3
        v_dot = (va[..., 0:1] * vb[..., 0:1] - (va[..., 1:4] * vb[..., 1:4]).sum(dim=-1, keepdim=True))
        # Vector wedge -> 6 bivector components [01, 02, 03, 12, 13, 23]
        b01 = va[..., 0] * vb[..., 1] - va[..., 1] * vb[..., 0]
        b02 = va[..., 0] * vb[..., 2] - va[..., 2] * vb[..., 0]
        b03 = va[..., 0] * vb[..., 3] - va[..., 3] * vb[..., 0]
        b12 = va[..., 1] * vb[..., 2] - va[..., 2] * vb[..., 1]
        b13 = va[..., 1] * vb[..., 3] - va[..., 3] * vb[..., 1]
        b23 = va[..., 2] * vb[..., 3] - va[..., 3] * vb[..., 2]
        biv_w = torch.stack([b01, b02, b03, b12, b13, b23], dim=-1)

        ba, bb = a[..., 5:11], b[..., 5:11]
        # Exact geometric-product scalar part of bivectors in Cl(1,3): (e0i)^2 = +1, (eij)^2 = -1
        b_dot = (
            (ba[..., 0:3] * bb[..., 0:3]).sum(dim=-1, keepdim=True)
            - (ba[..., 3:6] * bb[..., 3:6]).sum(dim=-1, keepdim=True)
        )
        # Bivector-vector contraction (grade 1)
        bv0 = -(ba[..., 0] * vb[..., 1] + ba[..., 1] * vb[..., 2] + ba[..., 2] * vb[..., 3])
        bv1 = -(ba[..., 0] * vb[..., 0] + ba[..., 3] * vb[..., 2] + ba[..., 4] * vb[..., 3])
        bv2 = -(ba[..., 1] * vb[..., 0] - ba[..., 3] * vb[..., 1] + ba[..., 5] * vb[..., 3])
        bv3 = -(ba[..., 2] * vb[..., 0] - ba[..., 4] * vb[..., 1] - ba[..., 5] * vb[..., 2])
        bv_vec = torch.stack([bv0, bv1, bv2, bv3], dim=-1)

        out_s = sa * sb + v_dot + b_dot
        out_v = sa * vb + sb * va + bv_vec
        out_b = sa * bb + sb * ba + biv_w
        out_t = sa * b[..., 11:15] + sb * a[..., 11:15]
        # Full symmetric Lorentz-equivariant grade-4 pseudoscalar wedge (all 6 e0i*ejk + ejk*e0i terms!)
        out_ps = sa * b[..., 15:16] + sb * a[..., 15:16] + (
            ba[..., 0:1] * bb[..., 5:6]
            - ba[..., 1:2] * bb[..., 4:5]
            + ba[..., 2:3] * bb[..., 3:4]
            + ba[..., 3:4] * bb[..., 2:3]
            - ba[..., 4:5] * bb[..., 1:2]
            + ba[..., 5:6] * bb[..., 0:1]
        )
        return torch.cat([out_s, out_v, out_b, out_t, out_ps], dim=-1)

    @staticmethod
    def _mv_grade_invariants_fp32(mv: torch.Tensor) -> torch.Tensor:
        """Extract 4 Lorentz-invariant grade norms per channel `(B, M, C*4)` in FP32."""
        s = mv[..., 0]
        v = mv[..., 1:5]
        v2 = v[..., 0].pow(2) - (v[..., 1:4].pow(2)).sum(dim=-1)
        b = mv[..., 5:11]
        b2 = (b[..., 3:6].pow(2)).sum(dim=-1) - (b[..., 0:3].pow(2)).sum(dim=-1)
        ps = mv[..., 15]
        return torch.stack([s, torch.asinh(v2), torch.asinh(b2), ps], dim=-1).flatten(-2)

    def forward(
        self,
        part_feat: torch.Tensor,
        part_p4: torch.Tensor,
        part_xyz: torch.Tensor,
        v_pv_mm: torch.Tensor,
        pair_18: torch.Tensor,
        part_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, n_p, _ = part_feat.shape
        dev = part_feat.device
        dtype = part_feat.dtype

        # Evaluate linear projections outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        sc_raw = self.in_mv_scale(part_feat)
        b_phys_raw = self.bias_proj(pair_18.to(dtype))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if self.mv_rmsnorm:
                # Gen7.5 Rung 1A-i: FP32 asinh radial/energy compression (linear <50 mm/GeV, O(0..4.8) at 3 TeV)
                # preserves exact null 4-momentum direction & SO(3) equivariance while bounding dr^p << FP16 max!
                sc = 4.0 * torch.tanh(sc_raw.float() / 4.0).view(bsz, n_p, self.c_mv, 3)
                dr_raw = part_xyz.float() - v_pv_mm.float().unsqueeze(1)
                dr_norm = torch.sqrt((dr_raw * dr_raw).sum(dim=-1, keepdim=True) + 1e-12)
                dr = torch.asinh(dr_norm / 50.0) * (dr_raw / (dr_norm + 1e-6))
                e0 = part_p4.float()[..., 0:1].clamp_min(0.0)
                p4_n = torch.asinh(e0 / 50.0) * (part_p4.float() / (e0 + 1e-4))
            else:
                # Embed 4-momentum (linear Lorentz-equivariant scaling!) & centered displacement into Cl(1,3)
                p4_n = part_p4.float() / 100.0                                  # (B, M, 4)
                dr = (part_xyz.float() - v_pv_mm.float().unsqueeze(1)) / 100.0  # (B, M, 3)
                sc = sc_raw.float().view(bsz, n_p, self.c_mv, 3)
            dr_4 = torch.cat([torch.zeros((bsz, n_p, 1), dtype=torch.float32, device=dev), dr], dim=-1)

            # Construct 16-blade Cl(1,3) multivector strictly out-of-place (ZERO select_scatter_default!)
            mv_s = sc[..., 0:1]                                                           # (B, M, C, 1)  blade 0
            mv_v = sc[..., 1:2] * p4_n.unsqueeze(2) + sc[..., 2:3] * dr_4.unsqueeze(2)    # (B, M, C, 4)  blades 1..4
            z3 = torch.zeros((bsz, n_p, self.c_mv, 3), dtype=torch.float32, device=dev)   # (B, M, C, 3)  blades 5..7
            # Bivector dr ^ p (angular momentum / spatial Plücker moment!)
            b12 = (sc[..., 2] * (dr[..., 0] * p4_n[..., 2] - dr[..., 1] * p4_n[..., 1]).unsqueeze(-1)).unsqueeze(-1)
            b13 = (sc[..., 2] * (dr[..., 0] * p4_n[..., 3] - dr[..., 2] * p4_n[..., 1]).unsqueeze(-1)).unsqueeze(-1)
            b23 = (sc[..., 2] * (dr[..., 1] * p4_n[..., 3] - dr[..., 2] * p4_n[..., 2]).unsqueeze(-1)).unsqueeze(-1)
            z5 = torch.zeros((bsz, n_p, self.c_mv, 5), dtype=torch.float32, device=dev)   # (B, M, C, 5)  blades 11..15
            mv = torch.cat([mv_s, mv_v, z3, b12, b13, b23, z5], dim=-1) * part_mask.float().view(bsz, n_p, 1, 1)

            b_phys = (6.0 * torch.tanh(b_phys_raw.float() / 6.0)).permute(0, 3, 1, 2)  # (B, H, M, M)
            any_p = part_mask.float().sum(dim=1, keepdim=True) > 0.5
            pm_safe = torch.cat([part_mask[:, :1] | (~any_p), part_mask[:, 1:]], dim=1)
            eff_bias = torch.where(pm_safe[:, None, None, :], b_phys, torch.full_like(b_phys, -1e4)).to(dtype)

        s_h = self.in_s_proj(part_feat) * part_mask.to(dtype).unsqueeze(-1)
        sig = self._inner_sig.view(1, 1, 1, 16)
        pm_f = part_mask.float().view(bsz, n_p, 1, 1)

        for layer in self.layers:
            if self.mv_rmsnorm:
                # Pre-attention FP32 MV-RMSNorm -> channel-equivariant Q/K/V (OUTSIDE autocast(False)!)
                mv_in = layer["mv_norm_attn"](mv)
                mv_t = mv_in.transpose(-1, -2).to(dtype)
                q_mv = layer["mv_q"](mv_t).transpose(-1, -2)  # (B, M, C, 16)
                k_mv = layer["mv_k"](mv_t).transpose(-1, -2)
                v_mv = layer["mv_v"](mv_t).transpose(-1, -2)

                # Per-head FP32 QK MV-RMSNorm bounds |q_sig . k_sd| << 65,504 even on pure null 4-vectors!
                q_h = (
                    q_mv.reshape(bsz, n_p, self.n_heads, self.c_per_head, 16)
                    .transpose(1, 2)
                    .reshape(bsz * self.n_heads, n_p, self.c_per_head, 16)
                )
                k_h = (
                    k_mv.reshape(bsz, n_p, self.n_heads, self.c_per_head, 16)
                    .transpose(1, 2)
                    .reshape(bsz * self.n_heads, n_p, self.c_per_head, 16)
                )
                q_h = layer["q_mv_norm"](q_h)
                k_h = layer["k_mv_norm"](k_h)
                v_sd = v_mv.reshape(bsz, n_p, self.n_heads, self.c_per_head * 16).transpose(1, 2)
                q_sig = (q_h * sig).to(v_sd.dtype).reshape(bsz, self.n_heads, n_p, self.c_per_head * 16)
                k_sd = k_h.to(v_sd.dtype).reshape(bsz, self.n_heads, n_p, self.c_per_head * 16)
                ao = F.scaled_dot_product_attention(q_sig, k_sd, v_sd, attn_mask=eff_bias.to(v_sd.dtype))
                ao_mv = ao.transpose(1, 2).reshape(bsz, n_p, self.c_mv, 16)
                ao_mv = layer["mv_o"](ao_mv.transpose(-1, -2)).transpose(-1, -2).float()
                mv = (mv + 0.25 * ao_mv) * pm_f

                # Grade-sparse geometric product in strict IEEE-FP32 with pre/post MV-RMSNorm
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    mv_gp = layer["mv_norm_gp_in"](mv)
                    w_l = layer["gp_l"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    w_r = layer["gp_r"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    w_o = layer["gp_o"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    ga = (mv_gp.unsqueeze(2) * w_l).sum(dim=3)
                    gb = (mv_gp.unsqueeze(2) * w_r).sum(dim=3)
                    gp = self._grade_sparse_gp_fp32(ga, gb)
                    gp_scaled = layer["mv_norm_gp_out"](gp)
                    gp_out = (gp_scaled.unsqueeze(2) * w_o).sum(dim=3)
                    mv = (mv + 0.25 * gp_out) * pm_f
                    inv_4c = self._mv_grade_invariants_fp32(mv)
            else:
                # Channel-equivariant linear projections on multivector blades: (B, M, 16, C) -> (B, M, C, 16)
                mv_t = mv.transpose(-1, -2).to(dtype)
                q_mv = layer["mv_q"](mv_t).transpose(-1, -2)  # (B, M, C, 16)
                k_mv = layer["mv_k"](mv_t).transpose(-1, -2)
                v_mv = layer["mv_v"](mv_t).transpose(-1, -2)

                # Pre-multiply Q_mv by Cl(1,3) metric signature -> exact Flash/SDPA inner-product attention!
                k_sd = k_mv.reshape(bsz, n_p, self.n_heads, self.c_per_head * 16).transpose(1, 2)
                v_sd = v_mv.reshape(bsz, n_p, self.n_heads, self.c_per_head * 16).transpose(1, 2)
                q_sig = (q_mv.float() * sig).to(k_sd.dtype).reshape(bsz, n_p, self.n_heads, self.c_per_head * 16).transpose(1, 2)
                ao = F.scaled_dot_product_attention(q_sig, k_sd, v_sd, attn_mask=eff_bias.to(k_sd.dtype))
                ao_mv = ao.transpose(1, 2).reshape(bsz, n_p, self.c_mv, 16)
                ao_mv = layer["mv_o"](ao_mv.transpose(-1, -2)).transpose(-1, -2).float()
                mv = (mv + 0.25 * ao_mv) * pm_f

                # Grade-sparse geometric product in strict IEEE-FP32 light-cone guard: apply the tiny (C, C)
                # channel-equivariant weights via pure FP32 pointwise broadcast-mul-sum (0 `nn.Linear`/`addmm`
                # inside `autocast(False)` -> immune to PyTorch 2.7.1 sm_90 bug, 0 state_dict change, AND
                # preserves 1 TeV boost invariance without 7-bit BF16 E^2-pz^2 cancellation!).
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    w_l = layer["gp_l"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    w_r = layer["gp_r"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    w_o = layer["gp_o"].weight.float().view(1, 1, self.c_mv, self.c_mv, 1)
                    ga = (mv.unsqueeze(2) * w_l).sum(dim=3)
                    gb = (mv.unsqueeze(2) * w_r).sum(dim=3)
                    gp = self._grade_sparse_gp_fp32(ga, gb)
                    # Strict Lorentz-invariant Minkowski inner-product normalization: |<gp ~gp>_0|
                    gp_mink_sq = ((gp * gp) * sig).sum(dim=-1, keepdim=True).abs()
                    gp_norm = torch.rsqrt(gp_mink_sq + 1.0)
                    gp_scaled = gp * gp_norm
                    gp_out = (gp_scaled.unsqueeze(2) * w_o).sum(dim=3)
                    mv = (mv + 0.25 * gp_out) * pm_f
                    inv_4c = self._mv_grade_invariants_fp32(mv)

            s_h = s_h + layer["s_mix"](torch.cat([layer["s_norm"](s_h), inv_4c.to(dtype)], dim=-1))
            s_h = (s_h + layer["s_ffn"](layer["s_ffn_norm"](s_h))) * part_mask.to(dtype).unsqueeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mv_out = self.mv_out_norm(mv) if self.mv_out_norm is not None else mv
            inv_final = self._mv_grade_invariants_fp32(mv_out)
        return self.out_proj(torch.cat([s_h, inv_final.to(dtype)], dim=-1)) * part_mask.to(dtype).unsqueeze(-1)


# ---------------------------------------------------------------------------
# 3. Stage IV Unified Module: Gen7TopoDecayReasoner
# ---------------------------------------------------------------------------


class Gen7TopoDecayReasoner(nn.Module):
    """Gen7 Stage IV Decay Reasoner wrapping `Gen7StaticBiasMIParT` or `Gen7FlashLGATr`,
    7-Node Topographs, generalized `CleanFastMTTv2`, and Anti-Drowning Orthogonal Readout.
    """

    def __init__(
        self,
        d_fuse: int = 256,
        *,
        n_layers: int = 2,
        n_heads: int = 8,
        gen7_fusion_mode: Literal["static_mipart_32", "flash_lgatr_32"] = "static_mipart_32",
        compute_lcag_logits: bool = False,
        dropout: float = 0.08,
        gen74_uncollapse_si_slots: bool = False,
        gen741_siclean: bool = False,
        gen75_lgatr_mv_rmsnorm: bool = False,
    ) -> None:
        super().__init__()
        self.d_fuse = int(d_fuse)
        self.gen7_fusion_mode = str(gen7_fusion_mode)
        self.compute_lcag_logits = bool(compute_lcag_logits)
        self.gen74_uncollapse_si_slots = bool(gen74_uncollapse_si_slots)
        self.gen741_siclean = bool(gen741_siclean)
        self.gen75_lgatr_mv_rmsnorm = bool(gen75_lgatr_mv_rmsnorm)
        self._use_signed_ip_asym = bool(self.gen74_uncollapse_si_slots or self.gen741_siclean)

        if gen7_fusion_mode == "flash_lgatr_32":
            self.backbone: nn.Module = Gen7FlashLGATr(
                d_fuse=d_fuse,
                c_mv=8,
                n_layers=n_layers,
                n_heads=4,
                dropout=dropout,
                mv_rmsnorm=self.gen75_lgatr_mv_rmsnorm,
            )
            self._is_lgatr = True
        else:
            self.backbone = Gen7StaticBiasMIParT(
                d_fuse=d_fuse, n_layers=n_layers, n_heads=n_heads, dropout=dropout
            )
            self._is_lgatr = False

        # Optional lightweight LCAG head only if explicitly enabled (default OFF in Gen7!)
        if self.compute_lcag_logits:
            self.lcag_proj = nn.Sequential(RMSNorm(d_fuse), nn.Linear(d_fuse, 32))
            self.lcag_head = nn.Linear(32 + 18, 7)
            self.register_buffer("lcag_omega", torch.linspace(0.0, 1.0, 7, dtype=torch.float32), persistent=False)
        else:
            self.lcag_proj = None
            self.lcag_head = None

        # 7-Node Topographs latent parent hypotheses
        self.parent_queries = nn.Parameter(torch.randn(1, 7, d_fuse) * 0.02)
        self.topo_part_proj = nn.Linear(d_fuse, min(d_fuse, 192), bias=False)
        self.topo_parent_proj = nn.Linear(d_fuse, min(d_fuse, 192), bias=False)
        self.topo_parent_ffn = SwiGLUFFN(d_fuse, hidden_dim=d_fuse * 2, dropout=dropout)
        self.topo_parent_norm = RMSNorm(d_fuse)
        self.topo_parent_post_norm = RMSNorm(d_fuse)
        self.topo_parent_res = nn.Parameter(torch.full((d_fuse,), 0.2))

        self.fastmtt_v2 = CleanFastMTTv2()
        self.kin_par_in_norm = RMSNorm(d_fuse)
        self.kin_par_compress = nn.Linear(d_fuse, 32)
        self.kin_par_flat_norm = RMSNorm(7 * 32)
        kin_scal_dim = 15 if self._use_signed_ip_asym else 11
        self.kin_scal_norm = RMSNorm(kin_scal_dim)
        # 7*32 + 8 (fastmtt) + 3 (cos_phi_eH, cos_phi_mipH, rear_mip_trail_st_frac) [+ 4 signed IP asym] -> 128
        self.kin_proj = nn.Sequential(
            RMSNorm(7 * 32 + kin_scal_dim),
            nn.Linear(7 * 32 + kin_scal_dim, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            RMSNorm(128),
        )

        # Anti-Drowning Orthogonal Subspace Readout [z_iso || z_bulk || z_kin]
        self.pre_pool_norm = RMSNorm(d_fuse)
        self.iso_gate_params = nn.Linear(3, 1)
        self.iso_query = nn.Linear(d_fuse, 1, bias=False)
        self.p_iso = nn.Linear(d_fuse, d_fuse, bias=False)
        self.p_bulk = nn.Linear(d_fuse, d_fuse, bias=False)
        self.iso_norm = RMSNorm(d_fuse)
        self.bulk_norm = RMSNorm(d_fuse)

    def forward(
        self,
        part_dict: Mapping[str, torch.Tensor],
        vtx_dict: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        *,
        compute_lcag_logits: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        part_feat = part_dict["part_feat"]
        part_p4 = part_dict["part_p4_gev"].float()
        part_xyz = part_dict["part_xyz_mm"].float()
        part_dir = part_dict["part_dir"].float()
        part_charge = part_dict["part_charge"].float()
        part_mask = part_dict["part_mask"].to(torch.bool)

        bsz, n_p, _ = part_feat.shape
        dev = part_feat.device
        dtype = part_feat.dtype

        if "vtx_xyz_mm" in vtx_dict:
            v_pv_mm = vtx_dict["vtx_xyz_mm"][:, 0, :].float()
        elif "v_pv_mm" in vtx_dict:
            v_pv_mm = vtx_dict["v_pv_mm"].float()
        else:
            v_pv_mm = torch.zeros((bsz, 3), dtype=torch.float32, device=dev)

        # 1. Centered-FP32 18D pairwise invariants computed ONCE on M = 32 tokens
        pair_18, d0_sq_mm2 = compute_pairwise_invariants_18d_fp32(
            part_xyz, part_dir, part_p4, part_charge, v_pv_mm, part_mask
        )

        # 2. Static-Bias BF16 MIParT OR Flash-L-GATr
        if self._is_lgatr:
            h_part = self.backbone(part_feat, part_p4, part_xyz, v_pv_mm, pair_18, part_mask)
        else:
            h_part = self.backbone(part_feat, pair_18, part_mask)

        # 3. Orphan LCAG gated OFF by default (0 extra bytes!)
        eff_lcag = (self.compute_lcag_logits if compute_lcag_logits is None else bool(compute_lcag_logits)) and (
            self.lcag_head is not None and self.lcag_proj is not None
        )
        if eff_lcag:
            np_e = self.lcag_proj(h_part)
            e_sym = 0.5 * (np_e[:, :, None, :] + np_e[:, None, :, :])
            lcag_raw = self.lcag_head(torch.cat([e_sym, pair_18.to(e_sym.dtype)], dim=-1))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                lcag_f = lcag_raw.float()
                true_lcag_logits = 0.5 * (lcag_f + lcag_f.transpose(1, 2))
                ultrametric_penalty = torch.zeros((), dtype=torch.float32, device=dev)
        else:
            true_lcag_logits = torch.zeros((1, 1, 1, 7), dtype=torch.float32, device=dev).expand(bsz, n_p, n_p, 7)
            ultrametric_penalty = torch.zeros((), dtype=torch.float32, device=dev)

        # 4. 7-Node Topographs bipartite soft assignment (2 rounds):
        #    FP32 cosine/softmax/normalization + native AMP BF16/FP16 Tensor-Core `topo_parent_ffn`!
        q_par = self.parent_queries.expand(bsz, -1, -1).float()
        p_key = F.normalize(self.topo_part_proj(h_part).float(), dim=-1, eps=1e-6)
        for _ in range(2):
            par_q_raw = self.topo_parent_proj(q_par.to(dtype))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                par_q = F.normalize(par_q_raw.float(), dim=-1, eps=1e-6)
                topograph_assign = F.softmax(torch.einsum("bmd,bad->bma", p_key, par_q) * 5.0, dim=-1)
                a_m = topograph_assign * part_mask.float().unsqueeze(-1)
                a_col = a_m / a_m.sum(dim=1, keepdim=True).clamp_min(1e-5)
                agg_par = torch.einsum("bma,bmd->bad", a_col, h_part.float())
                par_in = q_par + agg_par
            # Dense FFN runs in native AMP (BF16/FP16 TC) w/ Sandwich-RMSNorm + res_scale=0.2
            q_delta = self.topo_parent_post_norm(self.topo_parent_ffn(self.topo_parent_norm(par_in.to(dtype)))).float()
            q_par = q_par + self.topo_parent_res.float() * q_delta

        # 5. CleanFastMTT-v2 + Generalized cos(phi_eH) / cos(phi_mipH) / rear_mip_trail_st_frac (strict FP32)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fastmtt_v2_feat, nomad_cos_mtt = self.fastmtt_v2(
                part_p4, part_charge, part_mask, topograph_assign, cal_out, spec_out
            )
            cos_eH = cal_out.get("cos_phi_eH", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float()
            cos_mipH = cal_out.get("cos_phi_mipH", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float()
            rear_mip = cal_out.get("rear_mip_trail_st_frac", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float()
            nomad_cos_unified = cal_out.get("nomad_cos_philH", nomad_cos_mtt).float()

            # 6. Anti-Drowning Orthogonal Subspace Readout geometry (strict FP32)
            s_ip = torch.sqrt(d0_sq_mm2.clamp_min(0.0) + 1e-12) / 0.015
            pv_had_p3 = torch.einsum("bm,bmd->bd", topograph_assign[:, :, 0] * part_mask.float(), part_p4[..., 1:4])
            pv_had_dir = F.normalize(pv_had_p3, dim=-1, eps=1e-6)
            cos_to_had = (part_dir * pv_had_dir.unsqueeze(1)).sum(dim=-1).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
            dtheta_had = torch.acos(cos_to_had)
            p_weak = (topograph_assign[:, :, 2] + topograph_assign[:, :, 3] + topograph_assign[:, :, 4]).clamp(1e-4, 1.0 - 1e-4)
            logit_weak = torch.log(p_weak / (1.0 - p_weak))
            gate_in = torch.stack([torch.log1p(s_ip.clamp_max(1e3)), dtheta_had, logit_weak], dim=-1)

        # Evaluate linear/norm readout heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 guard).
        rho_logits = self.iso_gate_params(gate_in.to(dtype)).squeeze(-1)
        h_normed = self.pre_pool_norm(h_part)
        q_sc_raw = self.iso_query(h_normed).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            rho = torch.sigmoid(rho_logits.float()) * part_mask.float()
            h_f = h_normed.float() * part_mask.float().unsqueeze(-1)
            q_sc = q_sc_raw.float().clamp(-15.0, 15.0)
            q_m = torch.where(part_mask, q_sc, torch.full_like(q_sc, -1e4))
            w_iso_a = F.softmax(q_m, dim=-1) * rho
            w_iso = w_iso_a / w_iso_a.sum(dim=-1, keepdim=True).clamp_min(1e-5)
            w_bulk_a = (1.0 - rho) * part_mask.float()
            w_bulk = w_bulk_a / w_bulk_a.sum(dim=-1, keepdim=True).clamp_min(1e-5)

            pooled_iso = torch.einsum("bm,bmd->bd", w_iso, h_f)
            pooled_bulk = torch.einsum("bm,bmd->bd", w_bulk, h_f)
            kin_scalars = torch.cat(
                [fastmtt_v2_feat, cos_eH.unsqueeze(-1), cos_mipH.unsqueeze(-1), rear_mip.unsqueeze(-1)],
                dim=-1,
            )
            if self._use_signed_ip_asym:
                if "trk_signed_ip_sig" in vtx_dict and "trk_mask" in vtx_dict:
                    sip = vtx_dict["trk_signed_ip_sig"].float()
                    tm_v = vtx_dict["trk_mask"].bool()
                    tm_f = tm_v.float()
                    n_tv = tm_f.sum(dim=1)
                    has_tv = (n_tv > 0.5).float()
                    sip_mean = (sip * tm_f).sum(dim=1) / n_tv.clamp_min(1.0)
                    sip_max = torch.where(tm_v, sip, torch.full_like(sip, -1e4)).amax(dim=1) * has_tv
                    sip_min = torch.where(tm_v, sip, torch.full_like(sip, 1e4)).amin(dim=1) * has_tv
                    sip_pos_frac = ((sip > 0.0) & tm_v).float().sum(dim=1) / n_tv.clamp_min(1.0)
                    sip_sum4 = torch.stack(
                        [
                            sip_mean.clamp(-30.0, 30.0) / 10.0,
                            sip_max.clamp(-30.0, 30.0) / 10.0,
                            sip_min.clamp(-30.0, 30.0) / 10.0,
                            sip_pos_frac,
                        ],
                        dim=-1,
                    ) * has_tv.unsqueeze(-1)
                else:
                    sip_sum4 = torch.zeros((bsz, 4), dtype=torch.float32, device=dev)
                kin_scalars = torch.cat([kin_scalars, sip_sum4], dim=-1)

            w_i_n = F.normalize(self.p_iso.weight.float(), dim=-1, eps=1e-6)
            w_b_n = F.normalize(self.p_bulk.weight.float(), dim=-1, eps=1e-6)
            orth_penalty = torch.matmul(w_i_n, w_b_n.transpose(0, 1)).pow(2).mean()

        # Purely dense MLP projections run in native AMP (BF16/FP16 Tensor Cores!) w/ separated norms to prevent z_kin collapse!
        kin_par = self.kin_par_flat_norm(self.kin_par_compress(self.kin_par_in_norm(q_par.to(dtype))).reshape(bsz, -1))
        kin_sc_n = self.kin_scal_norm(torch.asinh(kin_scalars.clamp(-1e3, 1e3)).to(kin_par.dtype))
        z_kin = self.kin_proj(torch.cat([kin_par, kin_sc_n], dim=-1))
        z_iso = self.iso_norm(self.p_iso(pooled_iso.to(dtype)))
        z_bulk = self.bulk_norm(self.p_bulk(pooled_bulk.to(dtype)))

        return {
            "part_feat_refined": h_part.to(dtype),
            "true_lcag_logits": true_lcag_logits,
            "ultrametric_penalty": ultrametric_penalty,
            "topograph_assign": topograph_assign,
            "fastmtt_v2_feat": fastmtt_v2_feat,
            "nomad_cos_philH": nomad_cos_unified,
            "z_iso": z_iso.to(dtype),
            "z_bulk": z_bulk.to(dtype),
            "z_kin": z_kin.to(dtype),
            "orth_penalty": orth_penalty,
        }
