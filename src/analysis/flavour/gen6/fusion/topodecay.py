"""Stage IV: TopoDecayReasoner (Single-pass FP64 64x64 Skew-DCA, MIParT / Light-Cone FP32
Broken-Cl(1,3)-GATr, Ultrametric True-LCAG, 7-Node Topographs, CleanFastMTT-v2 & Anti-Drowning).

Strict precision contracts:
- Pairwise 64x64 skew-line DCA & virtual-vertex geometry locked to IEEE-FP64 (`torch.float64`).
- Light-cone `Cl(1,3)` geometric product & magnetic rotor `B_x gamma_2 gamma_3` locked to FP32
  (`autocast(enabled=False)`) with light-cone parameterization avoiding 3 TeV cancellation.
- Zero BatchNorm, zero `.item()`/`.any()` host syncs, strictly single-event i.i.d.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.fusion.mcs_hgpf_uot import MAGNET_BX_TESLA, RMSNorm, SwiGLUFFN

M_TAU_GEV: float = 1.77686
M_D_GEV: float = 1.86966

# ---------------------------------------------------------------------------
# 1. Single-Pass IEEE-FP64 64x64 Pairwise Skew-Line DCA & Invariant Geometry
# ---------------------------------------------------------------------------


def compute_pairwise_skew_dca_fp64(
    pos_mm: torch.Tensor,
    dir_unit: torch.Tensor,
    p4_gev: torch.Tensor,
    charge: torch.Tensor,
    v_pv_mm: torch.Tensor,
    mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute single-pass IEEE-FP64 64x64 pairwise skew-line DCA and invariant features.

    Smoothly regularized for collinear / parallel tracks (opening angle < 0.5 mrad at 2 TeV)
    so forward values and autograd derivatives remain strictly finite everywhere.

    Args:
        pos_mm: (B, M, 3) particle reference position [mm].
        dir_unit: (B, M, 3) particle unit direction vector.
        p4_gev: (B, M, 4) particle 4-momentum (E, px, py, pz) [GeV].
        charge: (B, M) particle charge estimate in [-1, 1].
        v_pv_mm: (B, 3) primary vertex position [mm].
        mask: (B, M) bool valid particle mask.

    Returns:
        pair_feat: (B, M, M, 18) float32 SO(2)_z-invariant pairwise geometry & kinematics.
        dca_mm: (B, M, M) float64 exact skew-line closest approach distance [mm].
        vtx_mid_mm: (B, M, M, 3) float64 midpoint of closest approach segment [mm].
    """
    dev = pos_mm.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        o = pos_mm.to(torch.float64)  # (B, M, 3)
        u = dir_unit.to(torch.float64)
        u = u / torch.sqrt((u * u).sum(dim=-1, keepdim=True) + 1e-18)
        p4 = p4_gev.to(torch.float64)
        q = charge.to(torch.float64)
        pv = v_pv_mm.to(torch.float64)
        m_bool = mask.to(torch.bool)
        pair_m = (m_bool[:, :, None] & m_bool[:, None, :]).to(torch.float64)

        # Pairwise line parameters: r_i(s) = o_i + s u_i, r_j(t) = o_j + t u_j
        w = o[:, :, None, :] - o[:, None, :, :]  # (B, M, M, 3)
        ui = u[:, :, None, :]
        uj = u[:, None, :, :]

        b = (ui * uj).sum(dim=-1).clamp(-1.0, 1.0)  # (B, M, M)
        d = (ui * w).sum(dim=-1)
        e = (uj * w).sum(dim=-1)

        # Smooth collinearity-safe denominator: Delta = 1 - b^2 >= 0
        delta = (1.0 - b * b).clamp_min(0.0)
        reg = 1e-10
        denom = delta + reg

        # Non-parallel solution blended smoothly with parallel limit (s_par = -0.5*d, t_par = 0.5*e)
        alpha = delta / denom  # -> 0 smoothly when tracks are collinear, -> 1 otherwise
        s_skew = (b * e - d) / denom
        t_skew = (e - b * d) / denom
        s_par = -0.5 * d
        t_par = 0.5 * e

        s = (alpha * s_skew + (1.0 - alpha) * s_par).clamp(-1500.0, 1500.0)
        t = (alpha * t_skew + (1.0 - alpha) * t_par).clamp(-1500.0, 1500.0)

        p_i = o[:, :, None, :] + s.unsqueeze(-1) * ui
        p_j = o[:, None, :, :] + t.unsqueeze(-1) * uj
        diff = p_i - p_j
        dca_mm = torch.sqrt((diff * diff).sum(dim=-1) + 1e-14)  # (B, M, M) fp64
        vtx_mid_mm = 0.5 * (p_i + p_j)  # (B, M, M, 3) fp64

        # Relative displacement from PV
        dv = vtx_mid_mm - pv[:, None, None, :]
        dz_pv = dv[..., 2]
        dr_xy_pv = torch.sqrt(dv[..., 0].pow(2) + dv[..., 1].pow(2) + 1e-12)
        flight_3d = torch.sqrt((dv * dv).sum(dim=-1) + 1e-12)

        # Pairwise 4-momentum invariants (computed cleanly in FP64)
        e_i = p4[:, :, None, 0].clamp_min(0.0)
        e_j = p4[:, None, :, 0].clamp_min(0.0)
        p3_i = p4[:, :, None, 1:4]
        p3_j = p4[:, None, :, 1:4]
        e_sum = e_i + e_j
        p3_sum = p3_i + p3_j
        p3_sum_sq = (p3_sum * p3_sum).sum(dim=-1)
        m_ij_sq = (e_sum * e_sum - p3_sum_sq).clamp_min(0.0)
        m_ij = torch.sqrt(m_ij_sq + 1e-12)

        # Opening angle & Lund-like k_T
        cos_theta = b.clamp(-1.0 + 1e-12, 1.0 - 1e-12)
        sin_half = torch.sqrt(((1.0 - cos_theta) * 0.5).clamp_min(0.0) + 1e-14)
        theta_ij = 2.0 * torch.asin(sin_half.clamp(0.0, 1.0 - 1e-7))
        pt_i = torch.sqrt(p3_i[..., 0].pow(2) + p3_i[..., 1].pow(2) + 1e-12)
        pt_j = torch.sqrt(p3_j[..., 0].pow(2) + p3_j[..., 1].pow(2) + 1e-12)
        kt_ij = torch.minimum(pt_i, pt_j) * theta_ij
        z_frac = torch.minimum(e_i, e_j) / e_sum.clamp_min(1e-6)

        # Azimuthal difference in transverse plane
        phi_i = torch.atan2(p3_i[..., 1], p3_i[..., 0] + 1e-12)
        phi_j = torch.atan2(p3_j[..., 1], p3_j[..., 0] + 1e-12)
        dphi = phi_i - phi_j
        cos_dphi = torch.cos(dphi)
        sin_dphi = torch.sin(dphi)

        # 2-track virtual vertex chi2 proxy (normalized by 20 um + scattering scale)
        p_min = torch.minimum(e_i, e_j).clamp(0.5, 2500.0)
        sigma_vtx_mm = torch.sqrt((0.020 ** 2) + (0.0136 / p_min).pow(2) * (dz_pv.abs().clamp_max(200.0)).pow(2) * 0.05)
        chi2_2trk = (dca_mm / sigma_vtx_mm.clamp_min(0.005)).pow(2).clamp_max(1e4)

        # Charge product & longitudinal tungsten-plate phase (exact 10.0 mm W-plate module periodicity)
        qq = q[:, :, None] * q[:, None, :]
        w_phase_sin = torch.sin(2.0 * math.pi * vtx_mid_mm[..., 2] / 10.0)
        w_phase_cos = torch.cos(2.0 * math.pi * vtx_mid_mm[..., 2] / 10.0)

        # Transverse distance at reference planes
        r_ref = torch.sqrt((w * w).sum(dim=-1) + 1e-12)

        feats = torch.stack(
            [
                torch.log1p(dca_mm * 100.0) / 8.0,
                torch.log1p(dca_mm) / 5.0,
                torch.tanh(dz_pv / 50.0),
                torch.log1p(dr_xy_pv * 20.0) / 6.0,
                torch.log1p(flight_3d * 10.0) / 7.0,
                torch.log1p(chi2_2trk) / 9.0,
                torch.log1p(m_ij) / 5.0,
                torch.log1p(kt_ij) / 5.0,
                torch.log1p(theta_ij * 1000.0) / 7.0,
                cos_theta,
                z_frac,
                cos_dphi,
                sin_dphi,
                qq,
                w_phase_sin,
                w_phase_cos,
                torch.log1p(r_ref) / 6.0,
                torch.tanh((s + t) / 100.0),
            ],
            dim=-1,
        )  # (B, M, M, 18) fp64

        feats = (feats * pair_m.unsqueeze(-1)).to(torch.float32)
        dca_mm = dca_mm * pair_m
        return feats, dca_mm, vtx_mid_mm


# ---------------------------------------------------------------------------
# 2. Exact Light-Cone FP32 Cl(1,3) Algebra & Broken-Cl(1,3)-GATr (Beyond-3)
# ---------------------------------------------------------------------------


def _build_cl13_cayley_table() -> torch.Tensor:
    """Construct exact 16x16x16 structure constants of Cl(1,3) with metric (+1, -1, -1, -1).

    Basis bitmasks (bit k corresponds to gamma_k, k in {0, 1, 2, 3}):
      0:  1        (grade 0, scalar)
      1..4:  g0, g1, g2, g3 (grade 1, 4-vectors)
      5..10: g01, g02, g03, g12, g13, g23 (grade 2, bivectors; g23 is index 10!)
      11..14: g012, g013, g023, g123 (grade 3, trivectors)
      15: g0123    (grade 4, pseudoscalar gamma_5)
    """
    basis_masks = [
        0b0000,  # 0: 1
        0b0001,  # 1: g0
        0b0010,  # 2: g1
        0b0100,  # 3: g2
        0b1000,  # 4: g3
        0b0011,  # 5: g01
        0b0101,  # 6: g02
        0b1001,  # 7: g03
        0b0110,  # 8: g12
        0b1010,  # 9: g13
        0b1100,  # 10: g23  <-- magnetic rotor B_x * gamma_2 gamma_3!
        0b0111,  # 11: g012
        0b1011,  # 12: g013
        0b1101,  # 13: g023
        0b1110,  # 14: g123
        0b1111,  # 15: g0123
    ]
    mask_to_idx = {m: i for i, m in enumerate(basis_masks)}
    metric = (1.0, -1.0, -1.0, -1.0)
    table = torch.zeros((16, 16, 16), dtype=torch.float32)

    for i, mi in enumerate(basis_masks):
        for j, mj in enumerate(basis_masks):
            # Compute sign from sorting basis vectors of mi followed by mj
            sign = 1.0
            for b_j in range(4):
                if (mj >> b_j) & 1:
                    # Count bits in mi strictly greater than b_j (anticommutation swaps)
                    swaps = bin(mi >> (b_j + 1)).count("1")
                    if swaps % 2 == 1:
                        sign = -sign
                    # Contraction if bit b_j is also in mi
                    if (mi >> b_j) & 1:
                        sign *= metric[b_j]
            k = mask_to_idx[mi ^ mj]
            table[i, j, k] = sign
    return table


CL13_CAYLEY_FP32: torch.Tensor = _build_cl13_cayley_table()
CL13_GRADE_SLICES: tuple[slice, ...] = (
    slice(0, 1),   # grade 0: scalar (1)
    slice(1, 5),   # grade 1: vector (4)
    slice(5, 11),  # grade 2: bivector (6)
    slice(11, 15), # grade 3: trivector (4)
    slice(15, 16), # grade 4: pseudoscalar (1)
)
CL13_IDX_G23: int = 10  # Exact index of gamma_2 gamma_3 magnetic bivector


def make_lightcone_4vec_fp32(
    px: torch.Tensor,
    py: torch.Tensor,
    pz: torch.Tensor,
    mass: torch.Tensor,
) -> torch.Tensor:
    """Construct exact cancellation-free light-cone 4-vector (p+, p-, px, py) in FP32.

    At 3 TeV (pz = 3000 GeV, m = 0.14 GeV), naive E^2 - pz^2 suffers total catastrophic
    cancellation in FP32, whereas p+ = E + |pz| and p- = (m^2 + pT^2) / p+ preserves
    p+ * p- - px^2 - py^2 == m^2 to ~1e-7 relative error!
    """
    dev = px.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        px_f = px.float()
        py_f = py.float()
        pz_f = pz.float()
        m_f = mass.float().clamp_min(0.0)
        mt2 = m_f * m_f + px_f * px_f + py_f * py_f
        abs_pz = pz_f.abs()
        # Stable sqrt(pz^2 + mt^2) + |pz| without overflow, cancellation, or zero-input SqrtBackward0 NaN
        e_f = torch.hypot(abs_pz, torch.sqrt(mt2.clamp_min(0.0) + 1e-24))
        big = (e_f + abs_pz).clamp_min(1e-12)
        small = mt2 / big
        p_plus = torch.where(pz_f >= 0.0, big, small)
        p_minus = torch.where(pz_f >= 0.0, small, big)
        return torch.stack([p_plus, p_minus, px_f, py_f], dim=-1)


def lightcone_minkowski_inner_fp32(p_lc: torch.Tensor, q_lc: torch.Tensor) -> torch.Tensor:
    """Compute exact Minkowski inner product p . q = 0.5*(p+ q- + p- q+) - px qx - py qy in FP32.

    For p == q constructed by `make_lightcone_4vec_fp32`, returns m^2 with < 1e-6 relative error
    even at 3 TeV (zero FP32 catastrophic cancellation!).
    """
    dev = p_lc.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        p = p_lc.float()
        q = q_lc.float()
        return 0.5 * (p[..., 0] * q[..., 1] + p[..., 1] * q[..., 0]) - (
            p[..., 2] * q[..., 2] + p[..., 3] * q[..., 3]
        )


def cl13_spatial_bivector_d0_sq_fp32(
    dr_xyz_mm: torch.Tensor,
    p_xyz_gev: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute lab-projected spatial angular-momentum bivector M_{spatial} = dr ^ p in Cl(1,3)
    and verify exact identity `-<M_{spatial}^2>_0 / ||p||^2 == d_0^2` in FP32.

    In Cl(1,3) with metric (+, -, -, -):
      M_spatial = L_z * g12 - L_y * g13 + L_x * g23
      where (L_x, L_y, L_z) = dr x p.
      Because (g_a g_b)^2 = -1 for spatial a != b, <M_spatial^2>_0 = -(L_x^2 + L_y^2 + L_z^2),
      hence -<M_spatial^2>_0 / ||p||^2 = ||dr x p||^2 / ||p||^2 = d_0^2!
    """
    dev = dr_xyz_mm.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        dr = dr_xyz_mm.float()
        p = p_xyz_gev.float()
        # Spatial wedge components:
        # g12: dr_x * p_y - dr_y * p_x  (= L_z)
        # g13: dr_x * p_z - dr_z * p_x  (= -L_y)
        # g23: dr_y * p_z - dr_z * p_y  (= L_x)
        m12 = dr[..., 0] * p[..., 1] - dr[..., 1] * p[..., 0]
        m13 = dr[..., 0] * p[..., 2] - dr[..., 2] * p[..., 0]
        m23 = dr[..., 1] * p[..., 2] - dr[..., 2] * p[..., 1]

        mv = torch.zeros(dr.shape[:-1] + (16,), dtype=torch.float32, device=dev)
        mv[..., 8] = m12   # g12
        mv[..., 9] = m13   # g13
        mv[..., 10] = m23  # g23

        # Scalar part of M_spatial^2 in Cl(1,3) is -(m12^2 + m13^2 + m23^2)
        scalar_m2 = -(m12 * m12 + m13 * m13 + m23 * m23)
        p_norm_sq = (p * p).sum(dim=-1).clamp_min(1e-8)
        d0_sq_mm2 = (-scalar_m2) / p_norm_sq
        return mv, d0_sq_mm2


class _Cl13EquivLinear(nn.Module):
    """Grade-preserving Cl(1,3) equivariant linear map (5 grade-wise mixing matrices)."""

    def __init__(self, c_in: int, c_out: int) -> None:
        super().__init__()
        self.weights = nn.ParameterList(
            [nn.Parameter(torch.randn(c_out, c_in) / math.sqrt(c_in)) for _ in range(5)]
        )
        self.scalar_bias = nn.Parameter(torch.zeros(c_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, N, C_in, 16) float32
        parts = []
        for g_idx, sl in enumerate(CL13_GRADE_SLICES):
            yg = torch.einsum("oi,bnig->bnog", self.weights[g_idx], x[..., sl])
            if g_idx == 0:
                yg = yg + self.scalar_bias.view(1, 1, -1, 1)
            parts.append(yg)
        return torch.cat(parts, dim=-1)


class _BrokenCl13GATrBlock(nn.Module):
    """Single FP32 Cl(1,3) geometric-algebra transformer block with geometric bilinear product."""

    def __init__(self, c_mv: int, c_sc: int, n_heads: int = 4, dropout: float = 0.08) -> None:
        super().__init__()
        self.c_mv = c_mv
        self.c_sc = c_sc
        self.n_heads = n_heads
        self.sc_norm1 = RMSNorm(c_sc)
        self.mv_lin_q = _Cl13EquivLinear(c_mv, c_mv)
        self.mv_lin_k = _Cl13EquivLinear(c_mv, c_mv)
        self.mv_lin_v = _Cl13EquivLinear(c_mv, c_mv)
        self.mv_lin_out = _Cl13EquivLinear(c_mv, c_mv)

        self.sc_q = nn.Linear(c_sc, c_sc, bias=False)
        self.sc_k = nn.Linear(c_sc, c_sc, bias=False)
        self.sc_v = nn.Linear(c_sc, c_sc, bias=False)
        self.sc_out = nn.Linear(c_sc, c_sc, bias=False)

        # Geometric bilinear product layer: EquivLin_1(X) *_Cl EquivLin_2(X)
        self.gp_left = _Cl13EquivLinear(c_mv, c_mv)
        self.gp_right = _Cl13EquivLinear(c_mv, c_mv)
        self.gp_out = _Cl13EquivLinear(c_mv, c_mv)
        self.mv_to_sc = nn.Linear(c_mv * 2, c_sc)
        self.sc_to_mv_gate = nn.Linear(c_sc, c_mv)

        self.sc_norm2 = RMSNorm(c_sc)
        self.sc_ffn = SwiGLUFFN(c_sc, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        # Signature weights for Cl(1,3) inner product <A~ B>_0
        # Reverse signs for grades 0,1,2,3,4 are (+, +, -, -, +); metric squares of basis blades:
        # g0^2=+1, g1^2=g2^2=g3^2=-1, g0i^2=+1, gij^2=-1, g0ij^2=-1, g123^2=+1, g0123^2=-1
        # So <e_a~ e_a>_0:
        inner_sig = torch.tensor(
            [1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0],
            dtype=torch.float32,
        )
        self.register_buffer("inner_sig", inner_sig, persistent=False)
        self.register_buffer("cayley", CL13_CAYLEY_FP32.clone(), persistent=False)

    @staticmethod
    def _mv_norm(x: torch.Tensor) -> torch.Tensor:
        # Equivariant Frobenius-type multivector stabilization (preserves grade structure)
        rms = torch.rsqrt(x.pow(2).mean(dim=(-2, -1), keepdim=True) + 1e-5)
        return x * rms

    def forward(
        self,
        mv: torch.Tensor,
        sc: torch.Tensor,
        token_mask: torch.Tensor,
        edge_bias: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # Strictly FP32
        bsz, seq_len, _, _ = mv.shape
        mv_n = self._mv_norm(mv)
        sc_n = self.sc_norm1(sc)

        q_mv = self.mv_lin_q(mv_n)  # (B, N, Cmv, 16)
        k_mv = self.mv_lin_k(mv_n)
        v_mv = self.mv_lin_v(mv_n)

        q_sc = self.sc_q(sc_n)
        k_sc = self.sc_k(sc_n)
        v_sc = self.sc_v(sc_n)

        # Combined Cl(1,3) inner-product + scalar attention scores
        q_mv_w = q_mv * self.inner_sig.view(1, 1, 1, 16)
        mv_attn = torch.einsum("bicg,bjcg->bij", q_mv_w, k_mv) / math.sqrt(self.c_mv * 16.0)
        sc_attn = torch.einsum("bid,bjd->bij", q_sc, k_sc) / math.sqrt(self.c_sc)
        scores = (mv_attn + sc_attn).clamp(-30.0, 30.0)
        if edge_bias is not None:
            scores = scores + edge_bias

        eye = torch.eye(seq_len, dtype=torch.bool, device=mv.device).unsqueeze(0)
        allow = token_mask.unsqueeze(1) | eye
        scores = scores.masked_fill(~allow, -1e4)
        attn = self.drop(F.softmax(scores, dim=-1))

        mv_agg = torch.einsum("bij,bjcg->bicg", attn, v_mv)
        sc_agg = torch.einsum("bij,bjd->bid", attn, v_sc)

        mv = mv + self.mv_lin_out(mv_agg)
        sc = sc + self.drop(self.sc_out(sc_agg))

        # Geometric bilinear product in Cl(1,3)
        mv_n2 = self._mv_norm(mv)
        gl = self.gp_left(mv_n2)  # (B, N, Cmv, 16)
        gr = self.gp_right(mv_n2)
        gp = torch.einsum("bnci,bncj,ijk->bnck", gl, gr, self.cayley)
        gate = torch.sigmoid(self.sc_to_mv_gate(self.sc_norm2(sc))).unsqueeze(-1)
        mv = mv + self.gp_out(gp * gate)

        # Extract scalar (grade-0) & pseudoscalar (grade-4, gamma_5 parity-sensitive!) invariants to scalar stream
        mv_inv = torch.cat([mv[..., 0], mv[..., 15]], dim=-1)  # (B, N, 2*Cmv)
        sc = sc + self.drop(self.sc_ffn(self.sc_norm2(sc)) + self.mv_to_sc(mv_inv))

        m_f = token_mask.float()
        mv = mv * m_f[:, :, None, None]
        sc = sc * m_f[:, :, None]
        return mv, sc


class BrokenCl13GATr(nn.Module):
    """Light-cone FP32 Broken-Cl(1,3)-GATr decay-graph backbone (`decay_equiv="broken_plucker_gatr"`).

    Embeds:
    - Grade-0 invariant mass & lab-projected spatial d_0^2 = -<M_{spatial}^2>_0 / ||p||^2;
    - Grade-1 4-momentum (with cancellation-free light-cone mass extraction);
    - Grade-2 spatial Plücker angular-momentum bivector M_{i,spatial} = Delta r_i ^ p_i;
    - 2 global symmetry-breaking reference tokens:
        R_beam = gamma_0 + gamma_3
        R_mag  = B_x * gamma_2 gamma_3 + margin_Si(v_PV) * 1
    Locked strictly to FP32 under `autocast(enabled=False)`.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        *,
        c_mv: int = 8,
        n_layers: int = 3,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.c_mv = c_mv
        self.d_out = d_out
        self.in_sc_proj = nn.Linear(d_in + 3, d_out)
        self.mv_in_lift = _Cl13EquivLinear(2, c_mv)
        self.edge_bias_proj = nn.Linear(18, 1)
        self.ref_sc_emb = nn.Parameter(torch.randn(2, d_out) * 0.02)
        self.blocks = nn.ModuleList(
            [_BrokenCl13GATrBlock(c_mv=c_mv, c_sc=d_out, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_norm = RMSNorm(d_out)

    def forward(
        self,
        part_feat: torch.Tensor,
        part_p4_gev: torch.Tensor,
        part_xyz_mm: torch.Tensor,
        v_pv_mm: torch.Tensor,
        part_mask: torch.Tensor,
        pair_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns updated particle embeddings (B, M, d_out) and spatial d0_sq_mm2 (B, M)."""
        # Strictly FP32 from top to bottom; caller (`PinpointGen6UnifiedNet.forward`) disables autocast
        # OUTSIDE compiled `self.topodecay(...)` when `decay_equiv == "broken_plucker_gatr"` so
        # TorchInductor traces pure IEEE-FP32 with ZERO nested autocast toggle around `nn.Linear`.
        dev = part_feat.device
        bsz, n_p, _ = part_feat.shape
        p4 = part_p4_gev.float()
        xyz = part_xyz_mm.float()
        pv = v_pv_mm.float()
        dr = xyz - pv.unsqueeze(1)  # (B, M, 3) [mm]

        # Cancellation-free mass & 4-momentum embedding (FP64 (E-|p|)(E+|p|) avoids TeV FP32 cancellation)
        p4_64 = part_p4_gev.to(torch.float64)
        e_64 = p4_64[..., 0].clamp_min(0.0)
        p3_64 = p4_64[..., 1:4]
        p_norm_64 = torch.sqrt((p3_64 * p3_64).sum(dim=-1) + 1e-12)
        m_sq_64 = ((e_64 - p_norm_64).clamp_min(0.0) * (e_64 + p_norm_64)).clamp_min(0.0)
        m_est = torch.sqrt(m_sq_64 + 1e-12).float()
        e_f = p4[..., 0].clamp_min(0.0)
        p3 = p4[..., 1:4]
        p_norm = p_norm_64.float()
        p_lc = make_lightcone_4vec_fp32(p3[..., 0], p3[..., 1], p3[..., 2], m_est)
        m_lc_sq = lightcone_minkowski_inner_fp32(p_lc, p_lc).clamp_min(0.0)

        # Lab-projected spatial Plücker bivector M_spatial = dr ^ p and exact d0^2
        mv_biv, d0_sq_mm2 = cl13_spatial_bivector_d0_sq_fp32(dr, p3)
        scale_p = torch.log1p(e_f).unsqueeze(-1) / e_f.clamp_min(1e-3).unsqueeze(-1)
        scale_l = 1.0 / (p_norm.clamp_min(1.0) * 10.0)  # ~10 mm scale

        # Build 2 input multivector channels per particle: [p4 + M_spatial, dr + lightcone]
        mv_ch0 = torch.zeros((bsz, n_p, 16), dtype=torch.float32, device=dev)
        mv_ch0[..., 0] = torch.log1p(torch.sqrt(m_lc_sq + 1e-8))
        mv_ch0[..., 1:5] = p4 * scale_p
        mv_ch0[..., 8:11] = mv_biv[..., 8:11] * scale_l.unsqueeze(-1)

        mv_ch1 = torch.zeros((bsz, n_p, 16), dtype=torch.float32, device=dev)
        mv_ch1[..., 0] = torch.log1p(d0_sq_mm2.clamp_max(1e4))
        mv_ch1[..., 2:5] = dr / 100.0

        mv_part = torch.stack([mv_ch0, mv_ch1], dim=2)  # (B, M, 2, 16)

        # Append 2 global symmetry-breaking reference tokens: R_beam and R_mag (B_x * gamma_2 gamma_3)
        r_beam = torch.zeros((bsz, 1, 2, 16), dtype=torch.float32, device=dev)
        r_beam[:, :, 0, 1] = 1.0  # gamma_0
        r_beam[:, :, 0, 4] = 1.0  # gamma_3

        si_margin_x = (133.0 - pv[:, 0].abs()) / 133.0
        # Silicon active Y window is centered at y = -12.0 mm (Pinpoint_G4 geom.mac)
        si_margin_y = (98.0 - (pv[:, 1] + 12.0).abs()) / 98.0
        si_margin = torch.minimum(si_margin_x, si_margin_y).clamp(-1.0, 1.0)
        r_mag = torch.zeros((bsz, 1, 2, 16), dtype=torch.float32, device=dev)
        r_mag[:, :, 0, CL13_IDX_G23] = MAGNET_BX_TESLA  # Exact B_x * gamma_2 gamma_3!
        r_mag[:, :, 0, 0] = si_margin[:, None]          # margin_Si(v_PV) * 1

        mv_all = self.mv_in_lift(torch.cat([mv_part, r_beam, r_mag], dim=1))  # (B, M+2, Cmv, 16)

        sc_extra = torch.stack(
            [
                torch.log1p(d0_sq_mm2.clamp_max(1e4)) / 9.0,
                torch.log1p(m_lc_sq.clamp_max(1e4)) / 9.0,
                torch.log1p(p_norm) / 8.0,
            ],
            dim=-1,
        )
        sc_part = self.in_sc_proj(torch.cat([part_feat.float(), sc_extra], dim=-1))
        sc_ref = self.ref_sc_emb.unsqueeze(0).expand(bsz, -1, -1)
        sc_all = torch.cat([sc_part, sc_ref], dim=1)  # (B, M+2, d_out)

        ref_mask = torch.ones((bsz, 2), dtype=torch.bool, device=dev)
        all_mask = torch.cat([part_mask.to(torch.bool), ref_mask], dim=1)

        edge_b = self.edge_bias_proj(pair_feat.float()).squeeze(-1)  # (B, M, M)
        edge_b_pad = F.pad(edge_b, (0, 2, 0, 2), value=0.0)

        for blk in self.blocks:
            mv_all, sc_all = blk(mv_all, sc_all, all_mask, edge_bias=edge_b_pad)

        out_sc = self.out_norm(sc_all[:, :n_p, :]) * part_mask.float().unsqueeze(-1)
        return out_sc, d0_sq_mm2


# ---------------------------------------------------------------------------
# 3. MIParT Pairwise Interaction Spine (`decay_equiv="mipart"`)
# ---------------------------------------------------------------------------


class _MIParTBlock(nn.Module):
    """More-Interaction Particle Transformer block with QK-Norm, Sandwich-RMSNorm,
    small-init residual scales (0.1), and FP32 attention/edge-product stability."""

    def __init__(
        self,
        dim: int,
        edge_dim: int = 64,
        n_heads: int = 8,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = 128 if dim >= 512 else min(dim, 256)
        self.n_heads = n_heads if self.inner_dim % n_heads == 0 else 4
        self.head_dim = self.inner_dim // self.n_heads

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * self.inner_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.edge_in_norm = RMSNorm(edge_dim)
        self.edge_to_bias = nn.Linear(edge_dim, self.n_heads)
        self.edge_to_val = nn.Linear(edge_dim, self.head_dim)
        self.proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.attn_post_norm = RMSNorm(dim)
        self.res_scale_attn = nn.Parameter(torch.full((dim,), 0.1))
        self.drop = nn.Dropout(dropout)

        # Edge residual update strictly from RMSNorm(x) (never raw unnormalized x!)
        self.edge_node_norm = RMSNorm(dim)
        self.node_to_edge_l = nn.Linear(dim, edge_dim, bias=False)
        self.node_to_edge_r = nn.Linear(dim, edge_dim, bias=False)
        self.edge_norm = RMSNorm(edge_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
        )
        self.edge_post_norm = RMSNorm(edge_dim)
        self.res_scale_edge = nn.Parameter(torch.full((edge_dim,), 0.1))

        self.norm2 = RMSNorm(dim)
        ffn_h = 512 if dim <= 256 else (256 if dim <= 384 else 128)
        self.ffn = SwiGLUFFN(dim, hidden_dim=ffn_h, dropout=dropout)
        self.ffn_post_norm = RMSNorm(dim)
        self.res_scale_ffn = nn.Parameter(torch.full((dim,), 0.1))

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        v = qkv[:, :, 2].transpose(1, 2)
        e_in = self.edge_in_norm(e)

        # QK-Norm attention logits + edge bias strictly in FP32 (eliminates MI100 fp16 65,504 overflow!)
        # Evaluate RMSNorm & Linear outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 guard).
        q_n = self.q_norm(qkv[:, :, 0])
        k_n = self.k_norm(qkv[:, :, 1])
        e_bias_raw = self.edge_to_bias(e_in)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = q_n.float().transpose(1, 2)  # (B, H, M, Dh)
            k_f = k_n.float().transpose(1, 2)
            scores = torch.matmul(q_f, k_f.transpose(-2, -1)) / math.sqrt(self.head_dim)
            e_bias = e_bias_raw.float().permute(0, 3, 1, 2).clamp(-30.0, 30.0)  # (B, H, M, M)
            scores = scores + e_bias

            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device)[None, None, :, :]
            allow = mask[:, None, None, :] | eye
            scores = scores.masked_fill(~allow, -1e4)
            attn = self.drop(F.softmax(scores, dim=-1)).to(v.dtype)

        # Standard node value aggregation + edge-weighted interaction readout
        out_node = torch.matmul(attn, v)  # (B, H, M, Dh)
        e_val = self.edge_to_val(e_in)  # (B, M, M, Dh)
        attn_mean = attn.mean(dim=1)  # (B, M, M)
        out_edge = torch.einsum("bij,bijd->bid", attn_mean, e_val)  # (B, M, Dh)
        out_node = out_node + out_edge.unsqueeze(1) / math.sqrt(self.n_heads)

        out = out_node.transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        x = x + self.res_scale_attn.to(x.dtype) * self.drop(self.attn_post_norm(self.proj(out)))
        x = x + self.res_scale_ffn.to(x.dtype) * self.drop(self.ffn_post_norm(self.ffn(self.norm2(x))))
        x = x * mask.to(x.dtype).unsqueeze(-1)

        # Symmetric edge co-evolution on RMSNorm(x) (keep Linear/Norm outside nested autocast(False))
        x_e = self.edge_node_norm(x)
        el_raw = self.node_to_edge_l(x_e)
        er_raw = self.node_to_edge_r(x_e)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            el = el_raw.float()
            er = er_raw.float()
            e_upd = (
                0.5 * (el[:, :, None, :] * er[:, None, :, :] + er[:, :, None, :] * el[:, None, :, :])
                / math.sqrt(float(dim))
            )
            e_pre = (e.float() + e_upd).to(e.dtype)
        e_delta = self.edge_post_norm(self.edge_mlp(self.edge_norm(e_pre)))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            e = (e.float() + self.res_scale_edge.float() * self.drop(e_delta.float())).to(e.dtype)
        pair_m = (mask[:, :, None] & mask[:, None, :]).to(e.dtype).unsqueeze(-1)
        e = e * pair_m
        return x, e


# ---------------------------------------------------------------------------
# 4. Track-Subtracted Multi-Prong Asymmetric Jacobian CleanFastMTT-v2
# ---------------------------------------------------------------------------


class CleanFastMTTv2(nn.Module):
    """Parameter-free physics-exact multi-prong CleanFastMTT-v2 + 3D NOMAD extractor.

    Eliminates all 3 Gen5 FastMTT_4d bugs:
    1. Multi-prong visible tau 4-momentum from soft Topograph assignment A_{i, tau}
       (detects m_vis > m_tau heavy charm/hadron systems).
    2. Track-subtracted recoil (zero pT double-counting across tau, primary lepton, PV-had).
    3. Asymmetric one-sided Jacobian shell potential (penalizes ONLY m_T > m_tau and
       m_vis > m_tau; never penalizes physical low-m_T tau events!).
    4. Full 3D NOMAD azimuthal angle cos(phi_{l, H}) using true non-zero 3D (pmu_x, pmu_y, pmu_z).
    """

    def __init__(self, sigma_mvis: float = 0.25, sigma_mt: float = 0.30) -> None:
        super().__init__()
        self.sigma_mvis = float(sigma_mvis)
        self.sigma_mt = float(sigma_mt)

    def forward(
        self,
        part_p4_gev: torch.Tensor,
        part_charge: torch.Tensor,
        part_mask: torch.Tensor,
        topograph_assign: torch.Tensor,
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns:
            fastmtt_v2_feat: (B, 8) float32
                [m_vis_tau, m_T_clean, ell_jacobian, z_vis_pol, cos_phi_tauH, cos_phi_lH, Q_l*Q_D1, pT_miss]
            nomad_cos_philH: (B,) float32
        """
        dev = part_p4_gev.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Compute invariant mass & transverse mass in IEEE-FP64 to prevent FP32 E^2 - |p|^2 cancellation!
            p4 = part_p4_gev.to(torch.float64)  # (B, M, 4)
            q = part_charge.to(torch.float64)  # (B, M)
            m_f = part_mask.to(torch.float64).unsqueeze(-1)  # (B, M, 1)
            a = topograph_assign.to(torch.float64) * m_f  # (B, M, 7): [0:PV-had, 1:l-prim, 2:tau, 3:D1, 4:D2, 5:gamma, 6:W]

            # Four-momentum-conserving aggregation per parent hypothesis
            p_alpha = torch.einsum("bma,bmd->bad", a, p4)
            q_alpha = torch.einsum("bma,bm->ba", a, q)  # (B, 7)

            p_pv_had = p_alpha[:, 0, :]
            p_l_prim = p_alpha[:, 1, :]
            p_tau = p_alpha[:, 2, :]
            p_d1 = p_alpha[:, 3, :]
            p_d2 = p_alpha[:, 4, :]

            # Incorporate smeared 3D spectrometer muon momentum if available (fixes NOMAD pmu_xy == 0!)
            if "pmu_xyz_gev" in spec_out:
                pmu_xyz = spec_out["pmu_xyz_gev"].to(torch.float64)  # (B, 3)
            elif "spec_tok_p_gev" in spec_out and "spec_tok_dir" in spec_out:
                sp_p = spec_out["spec_tok_p_gev"].to(torch.float64)
                sp_m = spec_out.get("spec_tok_mask", torch.ones_like(sp_p, dtype=torch.bool)).to(torch.float64)
                sp_d = spec_out["spec_tok_dir"].to(torch.float64)
                pmu_xyz = (sp_d * (sp_p * sp_m).unsqueeze(-1)).sum(dim=1)
            else:
                pmu_xyz = p_l_prim[:, 1:4]

            # Multi-prong visible invariant mass m_vis,tau via exact cancellation-free sum-of-squares identity:
            # (sum w_i E_i)^2 - ||sum w_i E_i u_i||^2 = 0.5 * sum_{i,j} (w_i E_i)(w_j E_j) ||u_i - u_j||^2 >= 0
            # Eliminates catastrophic E^2 - |p|^2 cancellation at 100 GeV - 3 TeV!
            e_tau = p_tau[:, 0].clamp_min(0.0)
            w_tau_e = a[:, :, 2] * p4[:, :, 0].clamp_min(0.0)  # (B, M)
            p3_all = p4[:, :, 1:4]
            u_all = p3_all / torch.sqrt((p3_all * p3_all).sum(dim=-1, keepdim=True) + 1e-12)  # (B, M, 3)
            du_sq = (u_all[:, :, None, :] - u_all[:, None, :, :]).pow(2).sum(dim=-1)  # (B, M, M) >= 0
            m_vis_sq = 0.5 * torch.einsum("bi,bj,bij->b", w_tau_e, w_tau_e, du_sq).clamp_min(0.0)
            m_vis_tau = torch.sqrt(m_vis_sq + 1e-4)

            # Track-subtracted clean hadronic recoil & pT_miss (ZERO muon double-subtraction, includes gamma!)
            pt_tau = p_tau[:, 1:3]
            pt_l = p_l_prim[:, 1:3]
            pt_had = p_pv_had[:, 1:3]
            pt_d = p_d1[:, 1:3] + p_d2[:, 1:3]
            pt_gam = p_alpha[:, 5, 1:3]
            pt_non_tau_part = pt_had + pt_l + pt_d + pt_gam

            if "cal_pt_tot_gev" in cal_out:
                # `cal_pt_tot_gev` from CleanDAMPEDesat already equals `cal_pt_had_gev + pmu_xyz_gev[:, :2]`
                # (encoders/calorimeter.py:593-596); do NOT re-add pmu_xyz here!
                pt_vis_tot = cal_out["cal_pt_tot_gev"].to(torch.float64)
                pt_rec_clean = 0.5 * (pt_vis_tot - pt_tau) + 0.5 * pt_non_tau_part
            elif "cal_pt_had_gev" in cal_out:
                cal_pt_had = cal_out["cal_pt_had_gev"].to(torch.float64)
                has_pmu = pmu_xyz[:, :2].pow(2).sum(dim=-1, keepdim=True) > 1e-4
                pt_vis_tot = cal_pt_had + torch.where(has_pmu, pmu_xyz[:, :2], torch.zeros_like(cal_pt_had))
                pt_rec_clean = 0.5 * (pt_vis_tot - pt_tau) + 0.5 * pt_non_tau_part
            else:
                pt_rec_clean = pt_non_tau_part

            pt_miss = -(pt_tau + pt_rec_clean)
            pt_tau_mag = torch.sqrt((pt_tau * pt_tau).sum(dim=-1) + 1e-2)
            pt_miss_mag = torch.sqrt((pt_miss * pt_miss).sum(dim=-1) + 1e-2)
            pt_had_mag = torch.sqrt((pt_had * pt_had).sum(dim=-1) + 1e-2)

            # Generalized multi-prong transverse mass m_T
            et_tau = torch.sqrt(m_vis_tau * m_vis_tau + pt_tau_mag * pt_tau_mag + 1e-2)
            mt_sq = (
                m_vis_tau * m_vis_tau
                + 2.0 * (et_tau * pt_miss_mag - (pt_tau * pt_miss).sum(dim=-1))
            ).clamp_min(0.0)
            m_t = torch.sqrt(mt_sq + 1e-2)

            # Exact one-sided asymmetric Jacobian shell potential (log1p-stabilized Lipschitz O(1), zero penalty for m_T < m_tau!)
            pen_mvis = torch.log1p(F.softplus((m_vis_tau - M_TAU_GEV) / self.sigma_mvis).pow(2))
            pen_mt = torch.log1p(F.softplus((m_t - M_TAU_GEV) / self.sigma_mt).pow(2))
            jac_num = (mt_sq - m_vis_tau * m_vis_tau).clamp_min(1e-2)
            mt_clamped = mt_sq.clamp_max(M_TAU_GEV ** 2 - 1e-3)
            jac_den = torch.sqrt((M_TAU_GEV ** 2 - mt_clamped).pow(2) + 4.0 * (M_TAU_GEV * self.sigma_mt) ** 2)
            ell_jac = (pen_mvis + pen_mt - 0.5 * torch.log((jac_num / jac_den).clamp_min(1e-4))).clamp(-10.0, 25.0)

            # Visible energy polarization fraction z_vis
            e_tot = p_alpha[:, :5, 0].sum(dim=-1).clamp_min(1e-3)
            z_vis = (e_tau / e_tot).clamp(0.0, 1.0)

            # Azimuthal correlations: tau vs hadronic recoil & 3D NOMAD lepton vs hadronic recoil
            cos_phi_tau_h = ((pt_tau * pt_had).sum(dim=-1) / (pt_tau_mag * pt_had_mag + 1e-4)).clamp(-1.0, 1.0)
            pt_lep_3d = torch.where(
                (pmu_xyz[:, :2].pow(2).sum(dim=-1, keepdim=True) > 1e-4),
                pmu_xyz[:, :2],
                pt_l,
            )
            pt_lep_mag = torch.sqrt((pt_lep_3d * pt_lep_3d).sum(dim=-1) + 1e-6)
            nomad_cos_phil_h = ((pt_lep_3d * pt_had).sum(dim=-1) / (pt_lep_mag * pt_had_mag + 1e-4)).clamp(-1.0, 1.0)

            # Opposite-sign dimuon / lepton-charm charge product Q_l * Q_D1
            qq_ld = (q_alpha[:, 1] * q_alpha[:, 3]).clamp(-4.0, 4.0)

            fastmtt_v2_feat = torch.stack(
                [
                    torch.log1p(m_vis_tau),
                    torch.log1p(m_t),
                    ell_jac / 5.0,
                    z_vis,
                    cos_phi_tau_h,
                    nomad_cos_phil_h,
                    qq_ld,
                    torch.log1p(pt_miss_mag),
                ],
                dim=-1,
            ).to(torch.float32)  # (B, 8) float32
            return fastmtt_v2_feat, nomad_cos_phil_h.to(torch.float32)


# ---------------------------------------------------------------------------
# 5. Stage IV Unified Module: TopoDecayReasoner
# ---------------------------------------------------------------------------


class TopoDecayReasoner(nn.Module):
    """Stage IV: Single-pass FP64 64x64 skew-DCA -> MIParT (or FP32 Broken-Cl(1,3)-GATr)
    -> Ultrametric 7-class True-LCAG + 7-Node Topographs -> CleanFastMTT-v2 + Anti-Drowning Readout.
    """

    def __init__(
        self,
        d_fuse: int = 384,
        *,
        edge_dim: int = 64,
        n_layers: int = 3,
        n_heads: int = 8,
        decay_equiv: str = "mipart",
        decay_mode: str = "topodecay_mipart",
        compute_lcag_logits: bool = True,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_fuse = d_fuse
        self.decay_equiv = decay_equiv
        self.decay_mode = decay_mode
        self.compute_lcag_logits = bool(compute_lcag_logits)

        self.edge_in_mlp = nn.Sequential(
            nn.Linear(18, edge_dim),
            RMSNorm(edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, edge_dim),
            RMSNorm(edge_dim),
        )
        self.part_in_norm = RMSNorm(d_fuse)
        self.part_out_norm = RMSNorm(d_fuse)

        self.use_cl13 = decay_equiv == "broken_plucker_gatr"
        if self.use_cl13:
            self.cl13_backbone = BrokenCl13GATr(
                d_in=d_fuse, d_out=d_fuse, c_mv=8, n_layers=n_layers, dropout=dropout
            )
            self.mipart_blocks = nn.ModuleList()
        else:
            self.cl13_backbone = None
            n_mipart = n_layers if decay_mode == "topodecay_mipart" else max(1, n_layers - 1)
            self.mipart_blocks = nn.ModuleList(
                [
                    _MIParTBlock(d_fuse, edge_dim=edge_dim, n_heads=n_heads, dropout=dropout)
                    for _ in range(n_mipart)
                ]
            )

        # Ultrametric 7-class True-LCAG head
        self.lcag_node_proj = nn.Linear(d_fuse, edge_dim, bias=False)
        self.lcag_head = nn.Sequential(
            RMSNorm(edge_dim),
            nn.Linear(edge_dim, edge_dim),
            nn.SiLU(),
            nn.Linear(edge_dim, 7),
        )
        # Monotonic tree distance weights omega_0 < ... < omega_6 in [0, 1]
        self.register_buffer(
            "lcag_omega", torch.linspace(0.0, 1.0, 7, dtype=torch.float32), persistent=False
        )

        # 7-Node Topographs latent parent hypotheses: [PV-had, l-prim, tau, D1, D2, gamma, W]
        self.parent_queries = nn.Parameter(torch.randn(1, 7, d_fuse) * 0.02)
        self.topo_part_proj = nn.Linear(d_fuse, min(d_fuse, 256), bias=False)
        self.topo_parent_proj = nn.Linear(d_fuse, min(d_fuse, 256), bias=False)
        topo_ffn_h = 512 if d_fuse <= 256 else (256 if d_fuse <= 384 else 128)
        self.topo_parent_ffn = SwiGLUFFN(d_fuse, hidden_dim=topo_ffn_h, dropout=dropout)
        self.topo_parent_norm = RMSNorm(d_fuse)

        self.fastmtt_v2 = CleanFastMTTv2()

        # Kinematic summary projection -> z_kin (B, 128)
        self.kin_par_compress = nn.Linear(d_fuse, 32)
        self.kin_proj = nn.Sequential(
            RMSNorm(7 * 32 + 8),
            nn.Linear(7 * 32 + 8, 128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 128),
            RMSNorm(128),
        )

        # Anti-Drowning Orthogonal Subspace Readout: Pre-RMSNorm + P_iso, P_bulk with ||P_iso P_bulk^T||_F^2
        self.pre_pool_norm = RMSNorm(d_fuse)
        self.iso_gate_params = nn.Linear(3, 1)
        self.iso_query = nn.Linear(d_fuse, 1, bias=False)
        self.p_iso = nn.Linear(d_fuse, d_fuse, bias=False)
        self.p_bulk = nn.Linear(d_fuse, d_fuse, bias=False)
        self.iso_norm = RMSNorm(d_fuse)
        self.bulk_norm = RMSNorm(d_fuse)

    def compute_ultrametric_penalty(
        self,
        true_lcag_logits: torch.Tensor,
        part_mask: torch.Tensor,
        tau_s: float = 0.05,
    ) -> torch.Tensor:
        """Differentiable Ultrametric strong-triangle-inequality regularizer:
        u_{ik} <= max(u_{ij}, u_{jk}) approximated smoothly via tau_s * log(e^{u_ij/tau_s} + e^{u_jk/tau_s}).
        Subsamples top-K valid particles (K <= 16) for O(B * K^3) speed with exact i.i.d. behavior.
        """
        dev = true_lcag_logits.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            probs = F.softmax(true_lcag_logits.float(), dim=-1)  # (B, M, M, 7)
            u_mat = (probs * self.lcag_omega.view(1, 1, 1, 7)).sum(dim=-1)  # (B, M, M)
            bsz_u, m_tot = part_mask.shape
            k = min(16, m_tot)
            # Zero-sync selection of top-k VALID particle slots (never blind [:16]!)
            ar = torch.arange(m_tot, device=dev, dtype=torch.long).unsqueeze(0).expand(bsz_u, -1)
            sort_key = (~part_mask.to(torch.bool)).long() * m_tot + ar
            top_idx = torch.argsort(sort_key, dim=1)[:, :k]  # (B, k)
            u_row = torch.gather(u_mat, 1, top_idx.unsqueeze(-1).expand(-1, -1, m_tot))
            u = torch.gather(u_row, 2, top_idx.unsqueeze(1).expand(-1, k, -1))  # (B, k, k)
            m = torch.gather(part_mask.float(), 1, top_idx)  # (B, k)
            # Broadcast (B, k, k, k): i, j, l -> u_il <= smooth_max(u_ij, u_jl)
            u_ij = u[:, :, :, None]
            u_jl = u[:, None, :, :]
            u_il = u[:, :, None, :]
            # Stable smooth max
            m_pair = torch.maximum(u_ij, u_jl)
            s_max = m_pair + tau_s * torch.log(
                torch.exp((u_ij - m_pair) / tau_s) + torch.exp((u_jl - m_pair) / tau_s)
            )
            viol = F.relu(u_il - s_max).pow(2)
            tri_m = m[:, :, None, None] * m[:, None, :, None] * m[:, None, None, :]
            return (viol * tri_m).sum() / tri_m.sum().clamp_min(1.0)

    def forward(
        self,
        part_dict: Mapping[str, torch.Tensor],
        vtx_dict: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        *,
        compute_lcag_logits: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        part_feat = part_dict["part_feat"]  # (B, M, d_fuse)
        part_p4 = part_dict["part_p4_gev"].float()  # (B, M, 4)
        part_xyz = part_dict["part_xyz_mm"].float()  # (B, M, 3)
        part_dir = part_dict["part_dir"].float()  # (B, M, 3)
        part_charge = part_dict["part_charge"].float()  # (B, M)
        part_mask = part_dict["part_mask"].to(torch.bool)  # (B, M)

        bsz, n_p, _ = part_feat.shape
        dev = part_feat.device
        dtype = part_feat.dtype

        if "vtx_xyz_mm" in vtx_dict:
            v_pv_mm = vtx_dict["vtx_xyz_mm"][:, 0, :].float()
        elif "v_pv_mm" in vtx_dict:
            v_pv_mm = vtx_dict["v_pv_mm"].float()
        else:
            v_pv_mm = torch.zeros((bsz, 3), dtype=torch.float32, device=dev)

        # 1. Single-pass IEEE-FP64 64x64 pairwise skew-line DCA
        pair_feat, dca_mm_fp64, _ = compute_pairwise_skew_dca_fp64(
            part_xyz, part_dir, part_p4, part_charge, v_pv_mm, part_mask
        )

        # 2. Interaction backbone: MIParT or Light-Cone FP32 Broken-Cl(1,3)-GATr
        edge_h = self.edge_in_mlp(pair_feat.to(dtype))
        if self.use_cl13 and self.cl13_backbone is not None:
            h_part_f32, d0_sq_mm2 = self.cl13_backbone(
                part_feat, part_p4, part_xyz, v_pv_mm, part_mask, pair_feat
            )
            h_part = h_part_f32.to(dtype)
        else:
            h_part = self.part_in_norm(part_feat) * part_mask.to(dtype).unsqueeze(-1)
            for blk in self.mipart_blocks:
                h_part, edge_h = blk(h_part, edge_h, part_mask)
            h_part = self.part_out_norm(h_part) * part_mask.to(dtype).unsqueeze(-1)
            # Compute lab-projected spatial d0^2 from dr x p for isolation gate
            _, d0_sq_mm2 = cl13_spatial_bivector_d0_sq_fp32(
                part_xyz - v_pv_mm.unsqueeze(1), part_p4[..., 1:4]
            )

        # 3. Ultrametric 7-class symmetric True-LCAG logits (gated behind compute_lcag_logits; state_dict intact!)
        # Keep Linear/Norm projections outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 guard).
        eff_compute_lcag = self.compute_lcag_logits if compute_lcag_logits is None else bool(compute_lcag_logits)
        if eff_compute_lcag:
            n_edge = self.lcag_node_proj(h_part)
            e_sym_amp = edge_h.to(n_edge.dtype) + 0.5 * (
                n_edge[:, :, None, :] + n_edge[:, None, :, :]
            )
            e_sym_amp = 0.5 * (e_sym_amp + e_sym_amp.transpose(1, 2))
            lcag_raw = self.lcag_head(e_sym_amp)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                lcag_f = lcag_raw.float()
                true_lcag_logits = 0.5 * (lcag_f + lcag_f.transpose(1, 2))
                ultrametric_penalty = self.compute_ultrametric_penalty(true_lcag_logits, part_mask)
        else:
            # Zero-stride view preserves exact (B, M, M, 7) Gen6Output contract with 0 extra allocation
            true_lcag_logits = torch.zeros((1, 1, 1, 7), dtype=torch.float32, device=dev).expand(
                bsz, n_p, n_p, 7
            )
            ultrametric_penalty = torch.zeros((), dtype=torch.float32, device=dev)

        # 4. 7-Node Topographs bipartite soft assignment (2 refinement rounds)
        q_par = self.parent_queries.expand(bsz, -1, -1).float()  # (B, 7, d_fuse)
        p_key_raw = self.topo_part_proj(h_part)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            p_key = F.normalize(p_key_raw.float(), dim=-1, eps=1e-6)
        for _ in range(2):
            par_q_raw = self.topo_parent_proj(q_par.to(dtype))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                par_q = F.normalize(par_q_raw.float(), dim=-1, eps=1e-6)
                assign_logits = torch.einsum("bmd,bad->bma", p_key, par_q) * 5.0  # (B, M, 7)
                topograph_assign = F.softmax(assign_logits, dim=-1)  # sum_alpha A_{i,alpha} == 1
                a_masked = topograph_assign * part_mask.float().unsqueeze(-1)
                a_col = a_masked / a_masked.sum(dim=1, keepdim=True).clamp_min(1e-5)
                agg_par = torch.einsum("bma,bmd->bad", a_col, h_part.float())
                par_in = q_par + agg_par
            q_par_delta = self.topo_parent_ffn(self.topo_parent_norm(par_in.to(dtype)))
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                q_par = q_par + q_par_delta.float()

        # 5. Track-subtracted multi-prong asymmetric Jacobian CleanFastMTT-v2 + 3D NOMAD
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fastmtt_v2_feat, nomad_cos_phil_h = self.fastmtt_v2(
                part_p4, part_charge, part_mask, topograph_assign, cal_out, spec_out
            )
            # 6. Anti-Drowning Isolation-Gated Orthogonal Readout geometry (strict FP32)
            # IP significance proxy S_IP from exact d0 / 0.015 mm (+1e-12 prevents SqrtBackward0 NaN at d0=0!)
            s_ip = torch.sqrt(d0_sq_mm2.clamp_min(0.0) + 1e-12) / 0.015
            # Angular distance from PV-hadron recoil axis
            pv_had_p3 = torch.einsum("bm,bmd->bd", topograph_assign[:, :, 0] * part_mask.float(), part_p4[..., 1:4])
            pv_had_dir = F.normalize(pv_had_p3, dim=-1, eps=1e-6)
            cos_to_had = (part_dir * pv_had_dir.unsqueeze(1)).sum(dim=-1).clamp(-1.0, 1.0)
            dtheta_had = torch.acos(cos_to_had.clamp(-1.0 + 1e-6, 1.0 - 1e-6))
            p_weak = (topograph_assign[:, :, 2] + topograph_assign[:, :, 3] + topograph_assign[:, :, 4]).clamp(1e-4, 1.0 - 1e-4)
            logit_weak = torch.log(p_weak / (1.0 - p_weak))
            gate_in = torch.stack([torch.log1p(s_ip.clamp_max(1e3)), dtheta_had, logit_weak], dim=-1)

        z_kin = self.kin_proj(
            torch.cat(
                [self.kin_par_compress(q_par.to(dtype)).reshape(bsz, -1), fastmtt_v2_feat.to(dtype)],
                dim=-1,
            )
        )  # (B, 128)
        rho_logits = self.iso_gate_params(gate_in.to(dtype)).squeeze(-1)
        h_normed = self.pre_pool_norm(h_part)
        q_score_raw = self.iso_query(h_normed).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            rho = torch.sigmoid(rho_logits.float()) * part_mask.float()  # (B, M)
            h_f = h_normed.float() * part_mask.float().unsqueeze(-1)
            q_score = q_score_raw.float().clamp(-15.0, 15.0)
            q_masked = torch.where(part_mask, q_score, torch.full_like(q_score, -1e4))
            q_max = q_masked.max(dim=-1, keepdim=True).values
            w_iso_unnorm = rho * torch.exp((q_masked - q_max).clamp_max(0.0))
            w_iso = w_iso_unnorm / w_iso_unnorm.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            pooled_iso = torch.einsum("bm,bmd->bd", w_iso, h_f)

            e_w = (1.0 - rho) * part_p4[..., 0].clamp_min(0.05) * part_mask.float()
            w_bulk = e_w / e_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            pooled_bulk = torch.einsum("bm,bmd->bd", w_bulk, h_f)

            # Explicit row orthogonality penalty ||P_iso P_bulk^T||_F^2 (normalized by D^2)
            w_i_n = F.normalize(self.p_iso.weight.float(), dim=-1, eps=1e-6)
            w_b_n = F.normalize(self.p_bulk.weight.float(), dim=-1, eps=1e-6)
            orth_penalty = torch.matmul(w_i_n, w_b_n.transpose(0, 1)).pow(2).mean()

        z_iso = self.iso_norm(self.p_iso(pooled_iso.to(dtype)))
        z_bulk = self.bulk_norm(self.p_bulk(pooled_bulk.to(dtype)))

        return {
            "z_iso": z_iso.to(dtype),
            "z_bulk": z_bulk.to(dtype),
            "z_kin": z_kin.to(dtype),
            "part_feat_refined": h_part,
            "true_lcag_logits": true_lcag_logits,
            "topograph_assign": topograph_assign,
            "fastmtt_v2_feat": fastmtt_v2_feat,
            "nomad_cos_philH": nomad_cos_phil_h,
            "orth_penalty": orth_penalty,
            "ultrametric_penalty": ultrametric_penalty,
            "dca_mm_fp64": dca_mm_fp64,
        }
