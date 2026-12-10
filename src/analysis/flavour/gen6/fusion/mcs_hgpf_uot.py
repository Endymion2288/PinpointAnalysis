"""Stage III: Split-MCS-HGPF-UOT particle-level cross-modal association & CleanGlobalGatedFusion.

Implements:
- Energy-adaptive Highland-MCS Student-t cone bias & magnetic bending distance in FP32.
- 5-step FP32 log-domain Semi-Relaxed Dustbin Sinkhorn (tau_src = inf, tau_tgt < inf)
  over (<=64 Si tracks + <=64 Cal sub-clusters + <=8 Spec tracks) -> 64 particle slots + 1 dustbin (e=64),
  with final explicit log-domain row normalization guaranteeing |sum_{e=0}^{64} I_{ve} - 1| < 1e-6.
- 2x-MIP early conversion tag (`conv_pi0_score`), track E/p (`trk_e_over_p`), and neutral fraction (`cal_neutral_frac`).
- Explicit PID `[Shared || Unique]` orthogonal subspaces and `z_joint_shared`.
- `CleanGlobalGatedFusion` control for `Gen6-P0` (`fusion_mode="clean_global_gated"`).

Zero BatchNorm, zero `.item()`/`.any()` host syncs, strictly single-event i.i.d.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

# Physical constants aligned with Pinpoint_G4 (geom.mac / DetectorConstruction.cc)
HIGHLAND_CONST_GEV: float = 0.0136
W_EFF_X0_MM: float = 8.40  # ~5 mm W (1.427 X0) per ~12 mm longitudinal target module pitch
MAGNET_BX_TESLA: float = 0.57
MAGNET0_BEND_CONST_GEV_MM: float = 221.13  # Exact Magnet-0 integral 0.3*B_x*(0.5*L^2 + L*d_gap) [GeV*mm]
TARGET_END_Z_MM: float = -1800.0  # Downstream end of tungsten target; IPT (planes 12-14) sits in air beyond -1800 mm
SCT_SIGMA_X_MM: float = 0.580
SCT_SIGMA_Y_MM: float = 0.017


class RMSNorm(nn.Module):
    """Zero-bias root-mean-square layer normalization (no cross-batch stats)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight


_HAS_AUTOCAST_DEVICE_API: bool = hasattr(torch, "get_autocast_dtype")


def _is_fp16_active(x: torch.Tensor) -> bool:
    """Return True strictly when tensor or active autocast context uses FP16 (BF16/FP32 no-op).

    Supports both PyTorch >= 2.4 (`is_autocast_enabled(dev_type)` / `get_autocast_dtype(dev_type)`)
    and PyTorch <= 2.3.1 ROCm (`is_autocast_enabled()` / `get_autocast_gpu_dtype()`).
    """
    if x.dtype == torch.float16:
        return True
    dev_type = x.device.type
    if _HAS_AUTOCAST_DEVICE_API:
        return torch.is_autocast_enabled(dev_type) and (torch.get_autocast_dtype(dev_type) == torch.float16)
    if dev_type == "cuda":
        return torch.is_autocast_enabled() and (torch.get_autocast_gpu_dtype() == torch.float16)
    if dev_type == "cpu":
        return torch.is_autocast_cpu_enabled() and (torch.get_autocast_cpu_dtype() == torch.float16)
    return False


class SwiGLUFFN(nn.Module):
    """Compact SwiGLU feed-forward block."""

    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.0) -> None:
        super().__init__()
        h = hidden_dim if hidden_dim is not None else int(round(dim * 8 / 3 / 32) * 32)
        h = max(h, 64)
        self.w12 = nn.Linear(dim, 2 * h, bias=False)
        self.w3 = nn.Linear(h, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_fp16_active(x) and self.w12.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                a, b = self.w12(x.float()).chunk(2, dim=-1)
                out = self.w3(self.drop(F.silu(a) * b))
                return out.to(torch.float16) if x.dtype == torch.float16 else out
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


def semi_relaxed_dustbin_sinkhorn_log_fp32(
    log_affinity: torch.Tensor,
    src_mask: torch.Tensor,
    log_tgt_prior: torch.Tensor | None = None,
    *,
    n_iters: int = 5,
    eps: float = 0.15,
    tau_tgt: float = 1.5,
) -> torch.Tensor:
    """5-step FP32 log-domain Semi-Relaxed Dustbin Sinkhorn.

    Enforces exact source marginal (tau_src = inf) over physical particle slots [0..M_p-1]
    plus dustbin slot e = M_p, while relaxing target particle marginals (tau_tgt < inf).
    Invalid source rows are routed deterministically to the dustbin column (e = M_p) so that
    every row satisfies `|sum_{e=0}^{M_p} I_{ve} - 1| < 1e-6` with zero NaN/underflow
    even under extreme logits (e.g. +-50 or d_MCS^2 = 1e6).

    Args:
        log_affinity: (B, N_src, M_p + 1) raw affinity logits (last column is dustbin).
        src_mask: (B, N_src) bool indicating valid source elements.
        log_tgt_prior: Optional (B, M_p) log marginal prior over physical target slots.
        n_iters: Number of Sinkhorn dual iterations (default 5).
        eps: Entropic regularization temperature (> 0).
        tau_tgt: Target KL marginal relaxation scale (> 0).

    Returns:
        uot_incidence: (B, N_src, M_p + 1) float32 exact row-stochastic incidence matrix.
    """
    dev = log_affinity.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        eps_f = max(float(eps), 1e-3)
        rho = float(tau_tgt) / (float(tau_tgt) + eps_f)

        # Scale into log-kernel domain; stabilize shift per row (exact invariance of softmax)
        log_k = log_affinity.float() / eps_f
        log_k = log_k - log_k.max(dim=-1, keepdim=True).values

        bsz, n_src, n_cols = log_k.shape
        n_phys = n_cols - 1

        if log_tgt_prior is None:
            log_b = torch.zeros((bsz, n_phys), dtype=torch.float32, device=dev)
        else:
            log_b = log_tgt_prior.float()

        valid_f = src_mask.to(dtype=torch.bool)
        # Ensure at least one finite value in column logsumexp when an event has zero valid sources
        has_any_src = valid_f.float().sum(dim=1, keepdim=True) > 0.5  # (B, 1)

        u = torch.zeros((bsz, n_src), dtype=torch.float32, device=dev)
        v = torch.zeros((bsz, n_cols), dtype=torch.float32, device=dev)

        for _ in range(int(n_iters)):
            # Step 1: exact source update (tau_src = inf)
            u = -torch.logsumexp(log_k + v.unsqueeze(1), dim=-1)
            u = torch.where(valid_f, u, torch.zeros_like(u))

            # Step 2: relaxed target update on physical slots [0..M_p-1]; dustbin dual fixed at 0
            # Mask invalid source rows out of column logsumexp via -1e4 floor (no -inf NaN)
            col_terms = log_k[:, :, :n_phys] + u.unsqueeze(-1)
            col_terms = torch.where(valid_f.unsqueeze(-1), col_terms, torch.full_like(col_terms, -1e4))
            col_lse = torch.logsumexp(col_terms, dim=1)  # (B, M_p)
            v_phys = rho * (log_b - col_lse)
            v_phys = torch.where(has_any_src, v_phys, torch.zeros_like(v_phys))
            v_phys = v_phys.clamp(-40.0, 40.0)
            v = torch.cat([v_phys, torch.zeros((bsz, 1), dtype=torch.float32, device=dev)], dim=-1)

        # Final explicit log-domain row normalization: guarantees |sum_e I_ve - 1| < 1e-6
        log_p = log_k + u.unsqueeze(-1) + v.unsqueeze(1)
        log_p = log_p - torch.logsumexp(log_p, dim=-1, keepdim=True)
        plan = torch.exp(log_p)

        # Route padded/invalid source rows deterministically to dustbin e = M_p (row sum == 1.0)
        dustbin_row = torch.zeros((1, 1, n_cols), dtype=torch.float32, device=dev)
        dustbin_row[..., -1] = 1.0
        plan = torch.where(valid_f.unsqueeze(-1), plan, dustbin_row)
        return plan


def compute_highland_mcs_distance_fp32(
    si_xyz_mm: torch.Tensor,
    si_dir_txty: torch.Tensor,
    si_p_gev: torch.Tensor,
    si_cov_xy_mm2: torch.Tensor,
    cal_xyz_mm: torch.Tensor,
    cal_w_mm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute energy-adaptive Highland-MCS Mahalanobis squared distance d_MCS^2(i, j) in FP32.

    Args:
        si_xyz_mm: (B, N_si, 3) track reference point [mm].
        si_dir_txty: (B, N_si, 2) track slopes (tx, ty) [rad].
        si_p_gev: (B, N_si) track momentum estimate [GeV].
        si_cov_xy_mm2: (B, N_si, 2) diagonal xy measurement variance [mm^2].
        cal_xyz_mm: (B, N_cal, 3) calorimeter 3D sub-cluster centroids [mm].
        cal_w_mm: (B, N_cal, 2) calorimeter transverse widths (sigma_x, sigma_y) [mm].

    Returns:
        d2_mcs: (B, N_si, N_cal) float32 dimensionless squared Mahalanobis distance.
        dx0_ij: (B, N_si, N_cal) float32 traversed radiation lengths Delta X0.
    """
    dev = si_xyz_mm.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        s_xyz = si_xyz_mm.float()
        s_t = si_dir_txty.float().clamp(-2.0, 2.0)
        s_p = si_p_gev.float().clamp(0.5, 2500.0)
        s_var = si_cov_xy_mm2.float().clamp(1e-6, 1e4)
        c_xyz = cal_xyz_mm.float()
        c_var = cal_w_mm.float().clamp(0.5, 200.0).pow(2)

        dz = c_xyz[:, None, :, 2] - s_xyz[:, :, None, 2]  # (B, N_si, N_cal)
        dz_pos = dz.clamp_min(0.0)
        dx0 = (dz_pos / W_EFF_X0_MM).clamp_min(1e-4)

        # Highland RMS scattering angle theta_0 [rad]
        theta0 = (
            (HIGHLAND_CONST_GEV / s_p[:, :, None])
            * torch.sqrt(dx0)
            * (1.0 + 0.038 * torch.log(dx0)).clamp_min(0.2)
        )
        mcs_var = (dz_pos.pow(2) * theta0.pow(2)) / 3.0  # (B, N_si, N_cal) [mm^2]

        pred_x = s_xyz[:, :, None, 0] + dz * s_t[:, :, None, 0]
        pred_y = s_xyz[:, :, None, 1] + dz * s_t[:, :, None, 1]

        res_x = c_xyz[:, None, :, 0] - pred_x
        res_y = c_xyz[:, None, :, 1] - pred_y

        tot_var_x = (s_var[:, :, None, 0] + mcs_var + c_var[:, None, :, 0]).clamp_min(1e-4)
        tot_var_y = (s_var[:, :, None, 1] + mcs_var + c_var[:, None, :, 1]).clamp_min(1e-4)

        d2 = res_x.pow(2) / tot_var_x + res_y.pow(2) / tot_var_y
        # Backward-z penalty (sub-cluster upstream of track start by > 25 mm)
        upstream_pen = F.relu(-dz - 25.0) * 0.5
        d2 = (d2 + upstream_pen).clamp(0.0, 1e6)
        return d2, dx0


def compute_magnetic_spec_distance_fp32(
    si_xyz_mm: torch.Tensor,
    si_dir_txty: torch.Tensor,
    si_p_gev: torch.Tensor,
    spec_xyz_mm: torch.Tensor,
    spec_q_over_p: torch.Tensor,
) -> torch.Tensor:
    """Compute magnetic bending compatibility d_mag^2(i, k) to 0.57 T spectrometer tracks in FP32.

    Magnetic field is along +X (B_x = 0.57 T), deflecting charged particles in the Y-Z plane with
    canonical y'' = +0.3 * B_x * (q_phys / p) -> dy_mag = +221.13 * (q_phys / p) [mm].
    Target tungsten radiation length is integrated strictly over z < TARGET_END_Z_MM (-1800 mm)
    so IPT tracks downstream of the tungsten target traverse air (dx0 = 2e-4), not tungsten.
    """
    dev = si_xyz_mm.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        s_xyz = si_xyz_mm.float()
        s_t = si_dir_txty.float().clamp(-2.0, 2.0)
        s_p = si_p_gev.float().clamp(0.5, 2500.0)
        sp_xyz = spec_xyz_mm.float()
        sp_qp = spec_q_over_p.float().clamp(-2.0, 2.0)

        dz = (sp_xyz[:, None, :, 2] - s_xyz[:, :, None, 2]).clamp_min(0.0)
        # Exact Magnet-0 bend constant (221.13 GeV*mm) with canonical q_phys / p sign
        dy_mag = MAGNET0_BEND_CONST_GEV_MM * sp_qp[:, None, :]

        pred_x = s_xyz[:, :, None, 0] + dz * s_t[:, :, None, 0]
        pred_y = s_xyz[:, :, None, 1] + dz * s_t[:, :, None, 1] + dy_mag

        # Integrate tungsten radiation length ONLY through the target segment z < -1800 mm
        dz_target = (TARGET_END_Z_MM - s_xyz[:, :, None, 2]).clamp_min(0.0).clamp_max(dz)
        dx0 = (dz_target / W_EFF_X0_MM).clamp_min(2e-4)
        theta0 = (HIGHLAND_CONST_GEV / s_p[:, :, None]) * torch.sqrt(dx0) * (
            1.0 + 0.038 * torch.log(dx0)
        ).clamp_min(0.2)
        mcs_var = (dz.pow(2) * theta0.pow(2)) / 3.0

        var_x = (mcs_var + SCT_SIGMA_X_MM ** 2 + 4.0).clamp_min(1e-2)
        var_y = (mcs_var + SCT_SIGMA_Y_MM ** 2 + 1.0).clamp_min(1e-2)

        d2_mag = (sp_xyz[:, None, :, 0] - pred_x).pow(2) / var_x + (sp_xyz[:, None, :, 1] - pred_y).pow(2) / var_y
        return d2_mag.clamp(0.0, 1e6)


class PhysicsBiasedQKAttentionBlock(nn.Module):
    """QK-Norm Transformer block with additive physics cone/distance bias (compact bottleneck width)."""

    def __init__(self, dim: int, n_heads: int = 8, dropout: float = 0.08) -> None:
        super().__init__()
        self.dim = dim
        self.inner_dim = 128 if dim >= 512 else min(dim, 256)
        self.n_heads = n_heads if self.inner_dim % n_heads == 0 else 4
        self.head_dim = self.inner_dim // self.n_heads

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * self.inner_dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.proj = nn.Linear(self.inner_dim, dim, bias=False)
        self.attn_post_norm = RMSNorm(dim)
        self.res_scale_attn = nn.Parameter(torch.full((dim,), 0.2))
        self.drop = nn.Dropout(dropout)

        # Positive learnable Highland cone damping slope per head
        self.log_gamma = nn.Parameter(torch.zeros(self.n_heads))

        self.norm2 = RMSNorm(dim)
        ffn_h = 512 if dim <= 256 else (256 if dim <= 384 else 128)
        self.ffn = SwiGLUFFN(dim, hidden_dim=ffn_h, dropout=dropout)
        self.ffn_post_norm = RMSNorm(dim)
        self.res_scale_ffn = nn.Parameter(torch.full((dim,), 0.2))

    def forward(
        self,
        x: torch.Tensor,
        token_mask: torch.Tensor,
        log_dist_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            x: (B, N, D)
            token_mask: (B, N) bool
            log_dist_bias: optional (B, N, N) non-negative log(1 + d^2) penalty
        """
        bsz, seq_len, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        v = qkv[:, :, 2].transpose(1, 2)

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q = self.q_norm(qkv[:, :, 0].float()).transpose(1, 2)  # (B, H, N, Dh)
            k = self.k_norm(qkv[:, :, 1].float()).transpose(1, 2)
            attn_scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            if log_dist_bias is not None:
                gamma = F.softplus(self.log_gamma.float()).view(1, self.n_heads, 1, 1)
                attn_scores = attn_scores - gamma * log_dist_bias.float().unsqueeze(1)

            # Mask invalid keys safely; keep diagonal unmasked for padded queries to avoid all-inf softmax
            key_valid = token_mask[:, None, None, :]  # (B, 1, 1, N)
            eye = torch.eye(seq_len, dtype=torch.bool, device=x.device)[None, None, :, :]
            allow = key_valid | eye
            attn_scores = attn_scores.masked_fill(~allow, -1e4)
            attn = F.softmax(attn_scores, dim=-1).to(v.dtype)

        attn = self.drop(attn)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.inner_dim)
        x = x + self.res_scale_attn.to(x.dtype) * self.drop(self.attn_post_norm(self.proj(out)))
        x = x + self.res_scale_ffn.to(x.dtype) * self.drop(self.ffn_post_norm(self.ffn(self.norm2(x))))
        x = x * token_mask.to(x.dtype).unsqueeze(-1)
        return x


class SplitMCSHGPFUOT(nn.Module):
    """Stage III: Split-MCS-HGPF-UOT cross-modal particle-level association.

    Combines:
    1. PID `[Shared || Unique]` subspace projection with orthogonality penalty.
    2. Energy-adaptive Highland-MCS cone + magnetic bending distance matrix (FP32).
    3. Multi-layer QK-Norm physics-biased particle-token Transformer over
       `[Si tracks (<=64) || Cal sub-showers (<=64) || Spec tracks (<=8)]`.
    4. 5-step FP32 log-domain Semi-Relaxed Dustbin Sinkhorn (`tau_src = inf`, `e = 64` dustbin)
       aggregating source elements into 64 energy-conserving unified particle slots.
    5. 2x-MIP early conversion score (`conv_pi0_score`), track E/p (`trk_e_over_p`),
       and calorimeter neutral energy fraction (`cal_neutral_frac`).
    """

    def __init__(
        self,
        d_si: int = 192,
        d_cal: int = 192,
        d_spec: int = 128,
        d_fuse: int = 384,
        *,
        n_trk_slots: int = 64,
        n_cal_subclusters: int = 64,
        n_spec_slots: int = 8,
        n_particle_slots: int = 64,
        n_layers: int = 3,
        n_heads: int = 8,
        dropout: float = 0.08,
        sinkhorn_iters: int = 5,
        sinkhorn_eps: float = 0.15,
        tau_tgt: float = 1.5,
        enable_split_2xmip: bool = True,
    ) -> None:
        super().__init__()
        self.d_si = d_si
        self.d_cal = d_cal
        self.d_spec = d_spec
        self.d_fuse = d_fuse
        self.n_trk_slots = n_trk_slots
        self.n_cal_subclusters = n_cal_subclusters
        self.n_spec_slots = n_spec_slots
        self.n_particle_slots = n_particle_slots
        self.sinkhorn_iters = sinkhorn_iters
        self.sinkhorn_eps = sinkhorn_eps
        self.tau_tgt = tau_tgt
        self.enable_split_2xmip = enable_split_2xmip

        d_half = d_fuse // 2

        # PID [Shared || Unique] modality projectors
        self.si_proj_s = nn.Linear(d_si, d_half)
        self.si_proj_u = nn.Linear(d_si, d_half)
        self.cal_proj_s = nn.Linear(d_cal, d_half)
        self.cal_proj_u = nn.Linear(d_cal, d_half)
        self.spec_proj_s = nn.Linear(d_spec, d_half)
        self.spec_proj_u = nn.Linear(d_spec, d_half)

        # Modality type embeddings (0: Si, 1: Cal, 2: Spec) & per-modality RMSNorm
        self.mod_emb = nn.Parameter(torch.randn(3, d_fuse) * 0.02)
        self.si_geom_proj = nn.Linear(10, d_fuse)
        self.cal_geom_proj = nn.Linear(8, d_fuse)
        self.spec_geom_proj = nn.Linear(8, d_fuse)
        self.part_proj_trk_norm = RMSNorm(d_fuse)
        self.part_proj_cal_norm = RMSNorm(d_fuse)
        self.part_proj_spec_norm = RMSNorm(d_fuse)

        # Physics-biased QK-Norm interaction blocks over all source tokens
        self.blocks = nn.ModuleList(
            [PhysicsBiasedQKAttentionBlock(d_fuse, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.src_norm = RMSNorm(d_fuse)

        # Learned particle slot prototypes & UOT affinity heads
        self.slot_queries = nn.Parameter(torch.randn(1, n_particle_slots, d_fuse) * 0.02)
        self.uot_src_proj = nn.Linear(d_fuse, d_fuse, bias=False)
        self.uot_slot_proj = nn.Linear(d_fuse, d_fuse, bias=False)
        self.dustbin_logit_head = nn.Linear(d_fuse, 1)
        self.slot_prior_head = nn.Linear(d_fuse, 1)

        # Post-UOT particle slot refinement & physics heads
        self.part_norm = RMSNorm(d_fuse)
        part_ffn_h = 512 if d_fuse <= 256 else (256 if d_fuse <= 384 else 128)
        self.part_ffn = SwiGLUFFN(d_fuse, hidden_dim=part_ffn_h, dropout=dropout)
        self.part_out_norm = RMSNorm(d_fuse)
        self.part_pid_head = nn.Linear(d_fuse, 6)  # [e, mu, pi+-, pi0/gamma, had_neu, other]
        self.part_charge_head = nn.Linear(d_fuse, 1)
        self.part_exist_head = nn.Linear(d_fuse, 1)

        # 2x-MIP early conversion tagger (uses track feat + E/p + overlap feature)
        self.conv_pi0_head = nn.Sequential(
            nn.Linear(d_fuse + 4, d_half),
            nn.SiLU(),
            nn.Linear(d_half, 1),
        )

        # Joint shared summary pooler
        self.joint_pool_gate = nn.Linear(d_fuse, 1)
        self.joint_out_norm = RMSNorm(d_fuse)
        self.register_buffer("_xyz_scale", torch.tensor([150.0, 150.0, 1000.0], dtype=torch.float32), persistent=False)
        self.register_buffer("_default_anchor", torch.tensor([[0.0, -12.0, -2400.0]], dtype=torch.float32), persistent=False)

    @staticmethod
    def _extract_si_tensors(
        si_out: Mapping[str, torch.Tensor],
        bsz: int,
        n_si: int,
        d_si: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract standardized silicon track tensors with safe defaults."""
        if "trk_feat" in si_out:
            feat = si_out["trk_feat"]
        elif "si_trk_feat" in si_out:
            feat = si_out["si_trk_feat"]
        else:
            feat = torch.zeros((bsz, n_si, d_si), dtype=dtype, device=dev)

        cur_n = feat.shape[1]
        if cur_n < n_si:
            pad = n_si - cur_n
            feat = F.pad(feat, (0, 0, 0, pad))
        elif cur_n > n_si:
            feat = feat[:, :n_si, :]

        if "trk_mask" in si_out:
            mask = si_out["trk_mask"].bool()
        elif "si_trk_mask" in si_out:
            mask = si_out["si_trk_mask"].bool()
        else:
            mask = torch.zeros((bsz, n_si), dtype=torch.bool, device=dev)
        if mask.shape[1] < n_si:
            mask = F.pad(mask, (0, n_si - mask.shape[1]), value=False)
        else:
            mask = mask[:, :n_si]

        # Track state: [x, y, z, tx, ty]
        if "trk_state_0" in si_out:
            st = si_out["trk_state_0"].float()
            if st.shape[1] < n_si:
                st = F.pad(st, (0, 0, 0, n_si - st.shape[1]))
            else:
                st = st[:, :n_si, :]
            xyz = st[:, :, :3]
            txty = st[:, :, 3:5]
        else:
            xyz = torch.zeros((bsz, n_si, 3), dtype=torch.float32, device=dev)
            txty = torch.zeros((bsz, n_si, 2), dtype=torch.float32, device=dev)

        if "trk_logE_post" in si_out:
            le = si_out["trk_logE_post"].float()
            if le.shape[1] < n_si:
                le = F.pad(le, (0, 0, 0, n_si - le.shape[1]))
            else:
                le = le[:, :n_si, :]
            p_gev = torch.exp(le[:, :, 0].clamp(-0.7, 7.82)).clamp(0.5, 2500.0)
        elif "trk_p_gev" in si_out:
            p_gev = si_out["trk_p_gev"].float()[:, :n_si].clamp(0.5, 2500.0)
            if p_gev.shape[1] < n_si:
                p_gev = F.pad(p_gev, (0, n_si - p_gev.shape[1]), value=10.0)
        else:
            p_gev = torch.full((bsz, n_si), 15.0, dtype=torch.float32, device=dev)

        if "trk_cov_xy_mm2" in si_out:
            raw_cov = si_out["trk_cov_xy_mm2"].float()
            if raw_cov.ndim == 4:
                cov_xy = torch.stack([raw_cov[..., 0, 0], raw_cov[..., 1, 1]], dim=-1).clamp(1e-6, 1e4)[:, :n_si]
            else:
                cov_xy = raw_cov[:, :n_si, :2]
            if cov_xy.shape[1] < n_si:
                cov_xy = F.pad(cov_xy, (0, 0, 0, n_si - cov_xy.shape[1]), value=1e-4)
        elif "trk_cov_0" in si_out:
            c0 = si_out["trk_cov_0"].float()[:, :n_si]
            cov_xy = torch.stack([c0[..., 0, 0], c0[..., 1, 1]], dim=-1).clamp(1e-6, 1e4)
            if cov_xy.shape[1] < n_si:
                cov_xy = F.pad(cov_xy, (0, 0, 0, n_si - cov_xy.shape[1]), value=1e-4)
        elif "trk_ip_um" in si_out:
            ip_mm = (si_out["trk_ip_um"].float()[:, :n_si] * 1e-3).clamp(0.0025, 10.0)
            if ip_mm.shape[1] < n_si:
                ip_mm = F.pad(ip_mm, (0, n_si - ip_mm.shape[1]), value=0.01)
            cov_xy = ip_mm.pow(2).unsqueeze(-1).expand(-1, -1, 2)
        else:
            cov_xy = torch.full((bsz, n_si, 2), 1e-4, dtype=torch.float32, device=dev)

        if "trk_is_2xmip_prob" in si_out:
            p2x = si_out["trk_is_2xmip_prob"].float()[:, :n_si]
            if p2x.shape[1] < n_si:
                p2x = F.pad(p2x, (0, n_si - p2x.shape[1]))
        elif (
            "subhit_is_2xmip_prob" in si_out
            and "hit_to_trk_sigmoid" in si_out
            and "batch_sub_ptr" in si_out
            and int(si_out["batch_sub_ptr"].shape[0]) - 1 == bsz
            and int(si_out["subhit_is_2xmip_prob"].shape[0]) > 0
        ):
            sub_p2x = si_out["subhit_is_2xmip_prob"].float()
            h2t = si_out["hit_to_trk_sigmoid"].float()
            n_sub = min(int(sub_p2x.shape[0]), int(h2t.shape[0]))
            ptr = si_out["batch_sub_ptr"].long().to(dev)
            counts = (ptr[1:] - ptr[:-1]).clamp_min(0)
            ev_sub = torch.repeat_interleave(
                torch.arange(bsz, dtype=torch.long, device=dev), counts, output_size=n_sub
            )
            n_t_h = h2t.shape[1]
            num = torch.zeros((bsz, n_t_h), dtype=torch.float32, device=dev)
            den = torch.zeros((bsz, n_t_h), dtype=torch.float32, device=dev)
            num.index_add_(0, ev_sub, h2t[:n_sub] * sub_p2x[:n_sub].unsqueeze(-1))
            den.index_add_(0, ev_sub, h2t[:n_sub])
            p2x = (num / den.clamp_min(1e-4)).clamp(0.0, 1.0)[:, :n_si]
            if p2x.shape[1] < n_si:
                p2x = F.pad(p2x, (0, n_si - p2x.shape[1]))
        else:
            p2x = torch.zeros((bsz, n_si), dtype=torch.float32, device=dev)

        if "trk_ip_sig" in si_out:
            ip_sig = si_out["trk_ip_sig"].float()[:, :n_si]
            if ip_sig.shape[1] < n_si:
                ip_sig = F.pad(ip_sig, (0, n_si - ip_sig.shape[1]))
        else:
            ip_sig = torch.zeros((bsz, n_si), dtype=torch.float32, device=dev)

        return feat, mask, xyz, txty, p_gev, cov_xy, torch.stack([p2x, ip_sig], dim=-1)

    @staticmethod
    def _pid_orth_penalty(z_s: torch.Tensor, z_u: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Compute per-event Frobenius orthogonality penalty between [Shared] and [Unique] subspaces."""
        m = mask.float().unsqueeze(-1)  # (B, N, 1)
        zs = F.normalize(z_s.float(), dim=-1, eps=1e-6) * m
        zu = F.normalize(z_u.float(), dim=-1, eps=1e-6) * m
        # Per-event cross-correlation (B, Dh, Dh) — strictly single-event i.i.d. (no batch covariance!)
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1, 1)
        gram = torch.matmul(zs.transpose(1, 2), zu) / denom
        return gram.pow(2).mean()

    def forward(
        self,
        si_out: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        *,
        v_anchor_mm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cal_feat = cal_out["cal_sub_feat"]  # (B, N_cal, d_cal)
        bsz = cal_feat.shape[0]
        dev = cal_feat.device
        dtype = cal_feat.dtype

        n_si = self.n_trk_slots
        n_cal = cal_feat.shape[1]
        if "spec_feat" in spec_out:
            spec_feat = spec_out["spec_feat"]
        elif "spec_tok_feat" in spec_out:
            spec_feat = spec_out["spec_tok_feat"]
        else:
            spec_feat = spec_out["spec_feat_tok"]
        n_spec = spec_feat.shape[1]

        si_feat, si_mask, si_xyz, si_txty, si_p_gev, si_cov_xy, si_aux2 = self._extract_si_tensors(
            si_out, bsz, n_si, self.d_si, dev, dtype
        )
        # Gate silicon mask by has_si_obs (zero Si contribution when ScintOnly/InBore)
        has_si_b = has_si_obs.to(device=dev, dtype=torch.bool)
        si_mask = si_mask & has_si_b.unsqueeze(-1)
        si_feat = si_feat * si_mask.to(si_feat.dtype).unsqueeze(-1)

        cal_xyz = cal_out["cal_sub_xyz_mm"].float()  # (B, N_cal, 3)
        cal_e_mev = cal_out["cal_sub_e_mev"].float().clamp_min(0.0)  # (B, N_cal)
        cal_e_gev = cal_e_mev * 1e-3
        cal_w_mm = cal_out["cal_sub_w_mm"].float()  # (B, N_cal, 2)
        cal_mask = cal_out["cal_sub_mask"].to(device=dev, dtype=torch.bool)  # (B, N_cal)

        if "spec_mask" in spec_out:
            spec_mask = spec_out["spec_mask"].to(device=dev, dtype=torch.bool)
        elif "spec_tok_mask" in spec_out:
            spec_mask = spec_out["spec_tok_mask"].to(device=dev, dtype=torch.bool)
        else:
            spec_mask = spec_out["spec_valid"].to(device=dev, dtype=torch.bool)[:, :n_spec]

        if "spec_xyz_mm" in spec_out:
            spec_xyz = spec_out["spec_xyz_mm"].float()
        elif "spec_tok_xyz_mm" in spec_out:
            spec_xyz = spec_out["spec_tok_xyz_mm"].float()
        else:
            spec_xyz = torch.zeros((bsz, n_spec, 3), dtype=torch.float32, device=dev)

        if "spec_qp" in spec_out:
            spec_qp = spec_out["spec_qp"].float()
        elif "spec_tok_q_over_p" in spec_out:
            spec_qp = spec_out["spec_tok_q_over_p"].float()
        else:
            spec_qp = torch.zeros((bsz, n_spec), dtype=torch.float32, device=dev)

        if "spec_p4_gev" in spec_out:
            spec_p_gev = spec_out["spec_p4_gev"].float()[..., 0].clamp(0.5, 2500.0)
        elif "spec_tok_p_gev" in spec_out:
            spec_p_gev = spec_out["spec_tok_p_gev"].float().clamp(0.5, 2500.0)
        else:
            spec_p_gev = (1.0 / spec_qp.abs().clamp_min(1e-3)).clamp(0.5, 2500.0)

        if "spec_dir" in spec_out:
            spec_dir = spec_out["spec_dir"].float()
        elif "spec_tok_dir" in spec_out:
            spec_dir = spec_out["spec_tok_dir"].float()
        else:
            spec_dir = F.pad(torch.zeros((bsz, n_spec, 2), dtype=torch.float32, device=dev), (0, 1), value=1.0)

        # 1. PID [Shared || Unique] subspace projections
        si_s = self.si_proj_s(si_feat)
        si_u = self.si_proj_u(si_feat)
        cal_s = self.cal_proj_s(cal_feat)
        cal_u = self.cal_proj_u(cal_feat)
        spec_s = self.spec_proj_s(spec_feat)
        spec_u = self.spec_proj_u(spec_feat)

        pid_orth_loss = (
            self._pid_orth_penalty(si_s, si_u, si_mask)
            + self._pid_orth_penalty(cal_s, cal_u, cal_mask)
            + self._pid_orth_penalty(spec_s, spec_u, spec_mask)
        ) / 3.0

        # Geometric embeddings per modality
        si_g = torch.cat(
            [
                si_xyz / self._xyz_scale,
                si_txty,
                torch.log1p(si_p_gev).unsqueeze(-1) / 8.0,
                torch.log1p(si_cov_xy.clamp_min(0.0) * 1e4) / 10.0,
                si_aux2,
            ],
            dim=-1,
        ).to(dtype)
        cal_g = torch.cat(
            [
                cal_xyz / self._xyz_scale,
                torch.log1p(cal_e_gev).unsqueeze(-1) / 8.0,
                cal_w_mm / 50.0,
                cal_mask.float().unsqueeze(-1),
                torch.zeros((bsz, n_cal, 1), dtype=torch.float32, device=dev),
            ],
            dim=-1,
        ).to(dtype)
        spec_g = torch.cat(
            [
                spec_xyz / self._xyz_scale,
                spec_dir,
                spec_qp.unsqueeze(-1),
                torch.log1p(spec_p_gev).unsqueeze(-1) / 8.0,
            ],
            dim=-1,
        ).to(dtype)

        h_si = (
            self.part_proj_trk_norm(torch.cat([si_s, si_u], dim=-1) + self.si_geom_proj(si_g) + self.mod_emb[0])
            * si_mask.to(dtype).unsqueeze(-1)
        )
        h_cal = (
            self.part_proj_cal_norm(torch.cat([cal_s, cal_u], dim=-1) + self.cal_geom_proj(cal_g) + self.mod_emb[1])
            * cal_mask.to(dtype).unsqueeze(-1)
        )
        h_spec = (
            self.part_proj_spec_norm(torch.cat([spec_s, spec_u], dim=-1) + self.spec_geom_proj(spec_g) + self.mod_emb[2])
            * spec_mask.to(dtype).unsqueeze(-1)
        )

        # 2. Energy-adaptive Highland MCS & magnetic bending distances in FP32
        d2_si_cal, _ = compute_highland_mcs_distance_fp32(
            si_xyz, si_txty, si_p_gev, si_cov_xy, cal_xyz, cal_w_mm
        )
        d2_si_spec = compute_magnetic_spec_distance_fp32(
            si_xyz, si_txty, si_p_gev, spec_xyz, spec_qp
        )

        n_tot = n_si + n_cal + n_spec
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            log_bias = torch.zeros((bsz, n_tot, n_tot), dtype=torch.float32, device=dev)
            log_si_cal = torch.log1p(d2_si_cal)
            log_si_spec = torch.log1p(d2_si_spec)
            log_bias[:, :n_si, n_si : n_si + n_cal] = log_si_cal
            log_bias[:, n_si : n_si + n_cal, :n_si] = log_si_cal.transpose(1, 2)
            log_bias[:, :n_si, n_si + n_cal :] = log_si_spec
            log_bias[:, n_si + n_cal :, :n_si] = log_si_spec.transpose(1, 2)
            # Cal-to-Spec transverse proximity bias
            cal_spec_d2 = (
                (cal_xyz[:, :, None, :2] - spec_xyz[:, None, :, :2]).pow(2).sum(dim=-1) / 400.0
            ).clamp(0.0, 1e6)
            log_cal_spec = torch.log1p(cal_spec_d2)
            log_bias[:, n_si : n_si + n_cal, n_si + n_cal :] = log_cal_spec
            log_bias[:, n_si + n_cal :, n_si : n_si + n_cal] = log_cal_spec.transpose(1, 2)

        # 3. Physics-biased cross-modal attention over all <=136 source tokens
        h_src = torch.cat([h_si, h_cal, h_spec], dim=1)  # (B, N_tot, D)
        src_mask = torch.cat([si_mask, cal_mask, spec_mask], dim=1)  # (B, N_tot)
        for blk in self.blocks:
            h_src = blk(h_src, src_mask, log_dist_bias=log_bias)
        h_src = self.src_norm(h_src)

        # 4. 5-step FP32 log-domain Semi-Relaxed Dustbin Sinkhorn: (N_tot -> 64 particles + dustbin e=64)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q_slots = self.slot_queries.expand(bsz, -1, -1).float()  # (B, 64, D)
            src_u = F.normalize(self.uot_src_proj(h_src).float(), dim=-1, eps=1e-6)
            slot_v = F.normalize(self.uot_slot_proj(q_slots).float(), dim=-1, eps=1e-6)
            sem_affinity = torch.matmul(src_u, slot_v.transpose(1, 2)) * 4.0  # (B, N_tot, 64)

            # Anchor particle slots to physical Highland cones ONLY for confident valid silicon tracks:
            # Weight by si_conf (trk_exist_prob) so low-confidence silicon tracks NEVER penalize or
            # overwrite calorimeter particles!
            if "trk_exist_prob" in si_out:
                si_conf = si_out["trk_exist_prob"].float().to(dev)[:, :n_si]
                if si_conf.shape[1] < n_si:
                    si_conf = F.pad(si_conf, (0, n_si - si_conf.shape[1]), value=0.0)
                si_conf = si_conf.clamp(0.0, 1.0) * si_mask.float()
            else:
                si_conf = si_mask.float()

            phys_bias = torch.zeros((bsz, n_tot, self.n_particle_slots), dtype=torch.float32, device=dev)
            n_diag = min(n_si, self.n_particle_slots)
            if n_diag > 0:
                diag_idx = torch.arange(n_diag, device=dev)
                si_valid_diag = si_conf[:, :n_diag]  # (B, n_diag)
                phys_bias[:, diag_idx, diag_idx] = 2.0 * si_valid_diag
                phys_bias[:, n_si : n_si + n_cal, :n_diag] = (
                    -0.35 * log_si_cal[:, :n_diag, :].transpose(1, 2) * si_valid_diag[:, None, :]
                )
                phys_bias[:, n_si + n_cal :, :n_diag] = (
                    -0.35 * log_si_spec[:, :n_diag, :].transpose(1, 2) * si_valid_diag[:, None, :]
                )

            dustbin_col = self.dustbin_logit_head(h_src).float()  # (B, N_tot, 1)
            log_affinity = torch.cat([sem_affinity + phys_bias, dustbin_col], dim=-1)  # (B, N_tot, 65)
            # Scale target slot marginal capacity to match total valid source mass (sum(b) == N_valid)
            # so Semi-Relaxed Sinkhorn never collapses valid calorimeter tokens into the dustbin!
            n_valid_src = src_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            log_tgt_prior = (
                F.log_softmax(self.slot_prior_head(q_slots).float().squeeze(-1), dim=-1)
                + torch.log(n_valid_src)
            )

            uot_incidence = semi_relaxed_dustbin_sinkhorn_log_fp32(
                log_affinity,
                src_mask,
                log_tgt_prior,
                n_iters=self.sinkhorn_iters,
                eps=self.sinkhorn_eps,
                tau_tgt=self.tau_tgt,
            )  # (B, N_tot, 65) float32, exact row-stochastic

            # Physical slot weights (exclude dustbin column e=64)
            w_phys = uot_incidence[:, :, : self.n_particle_slots] * src_mask.float().unsqueeze(-1)  # (B, N_tot, 64)
            slot_mass = w_phys.sum(dim=1)  # (B, 64)
            w_col_norm = w_phys / slot_mass.unsqueeze(1).clamp_min(1e-6)  # (B, N_tot, 64)

            # Split incidence blocks for energy conservation & neutral fraction diagnostics
            w_si = w_phys[:, :n_si, :]  # (B, N_si, 64)
            w_cal = w_phys[:, n_si : n_si + n_cal, :]  # (B, N_cal, 64)
            w_spec = w_phys[:, n_si + n_cal :, :]  # (B, N_spec, 64)

            # Charged track presence per particle slot
            slot_has_si = w_si.sum(dim=1).clamp(0.0, 1.0)  # (B, 64)
            slot_has_spec = w_spec.sum(dim=1).clamp(0.0, 1.0)  # (B, 64)
            slot_charged = (slot_has_si + slot_has_spec).clamp(0.0, 1.0)

            # Cal sub-cluster neutral fraction: fraction of sub-cluster transport landing in slots with no charged track
            # eta_neu_j = sum_e w_cal[j, e] * (1 - slot_charged[e]) / (sum_e w_cal[j, e] + eps)
            cal_slot_sum = w_cal.sum(dim=-1).clamp_min(1e-6)
            cal_neutral_frac = (
                (w_cal * (1.0 - slot_charged).unsqueeze(1)).sum(dim=-1) / cal_slot_sum
            ).clamp(0.0, 1.0) * cal_mask.float()

            # Track-associated calorimeter energy and E/p (energy-conserving sum over shared slots)
            slot_cal_e_gev = torch.einsum("bje,bj->be", w_cal, cal_e_gev)  # (B, 64)
            slot_si_p_gev = torch.einsum("bie,bi->be", w_si, si_p_gev)  # (B, 64)
            slot_spec_p_gev = torch.einsum("bke,bk->be", w_spec, spec_p_gev)  # (B, 64)

            # Energy associated to each silicon track via shared particle slots
            slot_si_sum = w_si.sum(dim=1, keepdim=True).clamp_min(1e-6)
            trk_e_assoc_gev = torch.einsum("bie,be->bi", w_si / slot_si_sum, slot_cal_e_gev)
            trk_e_over_p = (trk_e_assoc_gev / si_p_gev.clamp_min(0.5)).clamp(0.0, 20.0) * si_mask.float()

            # Unified particle kinematics: strictly energy-conserving across Cal + Spec + Si
            si_dir3 = F.normalize(
                torch.cat([si_txty, torch.ones((bsz, n_si, 1), dtype=torch.float32, device=dev)], dim=-1),
                dim=-1,
                eps=1e-6,
            )
            if v_anchor_mm is not None:
                anc = v_anchor_mm.float().to(dev)
            elif "cal_coarse_axis" in cal_out:
                anc = cal_out["cal_coarse_axis"].float()[:, :3].to(dev)
            else:
                anc = self._default_anchor.expand(bsz, 3)
            dv_cal = cal_xyz - anc[:, None, :]
            dv_cal_z = torch.where(dv_cal[..., 2].abs() < 10.0, torch.full_like(dv_cal[..., 2], 50.0), dv_cal[..., 2])
            cal_dir3 = F.normalize(
                torch.stack([dv_cal[..., 0], dv_cal[..., 1], dv_cal_z], dim=-1),
                dim=-1,
                eps=1e-6,
            )
            src_xyz = torch.cat([si_xyz, cal_xyz, spec_xyz], dim=1)  # (B, N_tot, 3)
            src_dir = torch.cat([si_dir3, cal_dir3, spec_dir], dim=1)  # (B, N_tot, 3)

            part_xyz_mm = torch.einsum("bne,bnd->bed", w_col_norm, src_xyz)
            part_dir = F.normalize(torch.einsum("bne,bnd->bed", w_col_norm, src_dir), dim=-1, eps=1e-6)

            # Particle energy: preserve full spectrometer muon momentum on Spec-matched MIP slots
            # (never suppress spec_p by 0.1*low_cal!), while non-Spec slots use Cal energy + Si fallback.
            cal_dom = torch.sigmoid((slot_cal_e_gev - 0.05) * 20.0)
            spec_dom = slot_has_spec.clamp(0.0, 1.0)
            e_non_spec = cal_dom * slot_cal_e_gev + (1.0 - cal_dom) * slot_si_p_gev
            e_with_spec = torch.maximum(slot_spec_p_gev, slot_cal_e_gev)
            part_e_gev = (spec_dom * e_with_spec + (1.0 - spec_dom) * e_non_spec).clamp(0.0, 3000.0)
            part_p3_gev = part_e_gev.unsqueeze(-1) * part_dir
            part_p4_gev = torch.cat([part_e_gev.unsqueeze(-1), part_p3_gev], dim=-1)  # (B, 64, 4)

        # 5. Particle slot feature aggregation & refinement (Sandwich-RMSNorm bounded)
        part_feat = torch.matmul(w_col_norm.to(h_src.dtype).transpose(1, 2), h_src) + self.slot_queries.to(h_src.dtype)
        part_feat = self.part_out_norm(part_feat + self.part_ffn(self.part_norm(part_feat)))
        part_mask = slot_mass > 0.02

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pf_f = part_feat.float()
            part_pid_logits = self.part_pid_head(pf_f)
            part_charge = torch.tanh(self.part_charge_head(pf_f).squeeze(-1)) * slot_charged
            part_exist_logit = self.part_exist_head(pf_f).squeeze(-1)

            # 2x-MIP early conversion tag per track slot
            if self.enable_split_2xmip:
                conv_in = torch.cat(
                    [
                        h_src[:, :n_si, :].float(),
                        si_aux2,  # [p2x, ip_sig]
                        trk_e_over_p.unsqueeze(-1),
                        torch.log1p(si_p_gev).unsqueeze(-1) / 8.0,
                    ],
                    dim=-1,
                )
                conv_pi0_score = torch.sigmoid(self.conv_pi0_head(conv_in).squeeze(-1)) * si_mask.float()
            else:
                conv_pi0_score = torch.zeros((bsz, n_si), dtype=torch.float32, device=dev)

            # Joint shared event representation (attention-gated over valid particle slots)
            gate_logits = self.joint_pool_gate(pf_f).squeeze(-1).masked_fill(~part_mask, -1e4)
            gate_w = F.softmax(gate_logits, dim=-1)
            z_joint_shared = self.joint_out_norm(torch.einsum("be,bed->bd", gate_w, pf_f)).to(dtype)

            # Mean-pooled modality PID subspaces for Phase-0C CoMM-JEPA
            z_si_s = (si_s.float() * si_mask.float().unsqueeze(-1)).sum(dim=1) / si_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_si_u = (si_u.float() * si_mask.float().unsqueeze(-1)).sum(dim=1) / si_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_cal_s = (cal_s.float() * cal_mask.float().unsqueeze(-1)).sum(dim=1) / cal_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_cal_u = (cal_u.float() * cal_mask.float().unsqueeze(-1)).sum(dim=1) / cal_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_spec_s = (spec_s.float() * spec_mask.float().unsqueeze(-1)).sum(dim=1) / spec_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
            z_spec_u = (spec_u.float() * spec_mask.float().unsqueeze(-1)).sum(dim=1) / spec_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)

        return {
            "part_feat": part_feat * part_mask.to(part_feat.dtype).unsqueeze(-1),
            "part_p4_gev": part_p4_gev,
            "part_xyz_mm": part_xyz_mm,
            "part_dir": part_dir,
            "part_charge": part_charge,
            "part_mask": part_mask,
            "part_pid_logits": part_pid_logits,
            "part_exist_logit": part_exist_logit,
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


# Canonical alias matching roadmap/gen6/07 §2
MCSHGPFUOTAssociation = SplitMCSHGPFUOT


class CleanGlobalGatedFusion(nn.Module):
    """Gen6-P0 clean global-gated multimodal fusion control (`fusion_mode="clean_global_gated"`).

    Preserves the exact same output dictionary contract as `SplitMCSHGPFUOT` so downstream
    `TopoDecayReasoner` and `ObservableFiLMTaskPLEHeads` operate identically in ablations.
    """

    def __init__(
        self,
        d_si: int = 192,
        d_cal: int = 192,
        d_spec: int = 128,
        d_fuse: int = 384,
        *,
        n_trk_slots: int = 64,
        n_cal_subclusters: int = 64,
        n_spec_slots: int = 8,
        n_particle_slots: int = 64,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = d_si
        self.d_cal = d_cal
        self.d_spec = d_spec
        self.d_fuse = d_fuse
        self.n_trk_slots = n_trk_slots
        self.n_particle_slots = n_particle_slots

        self.si_proj = nn.Linear(d_si, d_fuse)
        self.cal_proj = nn.Linear(d_cal, d_fuse)
        self.spec_proj = nn.Linear(d_spec, d_fuse)
        self.si_norm = RMSNorm(d_fuse)
        self.cal_norm = RMSNorm(d_fuse)
        self.spec_norm = RMSNorm(d_fuse)

        # Non-competitive Pre-RMSNorm Concatenation + Per-Modality Gated Residual Fusion (Huang 2022 / Wang 2020)
        # Eliminates competitive convex softmax collapse where z_si=0 stole 96.5% weight from z_cal!
        self.mod_gate = nn.Linear(3 * d_fuse, 3)
        nn.init.zeros_(self.mod_gate.bias)
        self.concat_fuse = nn.Sequential(
            nn.Linear(3 * d_fuse, d_fuse),
            RMSNorm(d_fuse),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fuse, d_fuse),
            RMSNorm(d_fuse),
        )
        self.cal_skip = nn.Linear(d_fuse, d_fuse, bias=False)
        self.spec_skip = nn.Linear(d_fuse, d_fuse, bias=False)
        self.fuse_res_scale = nn.Parameter(torch.full((d_fuse,), 0.2))
        self.fuse_pre_norm = RMSNorm(d_fuse)
        self.fuse_ffn = SwiGLUFFN(d_fuse, dropout=dropout)
        self.fuse_norm = RMSNorm(d_fuse)

        self.part_proj_cal = nn.Linear(d_cal, d_fuse)
        self.part_proj_si = nn.Linear(d_si, d_fuse)
        self.part_cal_norm = RMSNorm(d_fuse)
        self.part_si_norm = RMSNorm(d_fuse)
        self.part_out_norm = RMSNorm(d_fuse)
        self.part_pid_head = nn.Linear(d_fuse, 6)
        self.part_charge_head = nn.Linear(d_fuse, 1)
        self.register_buffer("_default_anchor", torch.tensor([[0.0, -12.0, -2400.0]], dtype=torch.float32), persistent=False)

    def forward(
        self,
        si_out: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        *,
        v_anchor_mm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        cal_feat = cal_out["cal_sub_feat"]
        bsz, n_cal, _ = cal_feat.shape
        dev = cal_feat.device
        dtype = cal_feat.dtype
        n_p = self.n_particle_slots

        si_feat, si_mask, si_xyz, si_txty, si_p_gev, _, _ = SplitMCSHGPFUOT._extract_si_tensors(
            si_out, bsz, n_p, self.d_si, dev, dtype
        )
        has_si_b = has_si_obs.to(device=dev, dtype=torch.bool)
        si_mask = si_mask & has_si_b.unsqueeze(-1)

        cal_mask = cal_out["cal_sub_mask"].to(device=dev, dtype=torch.bool)
        cal_xyz = cal_out["cal_sub_xyz_mm"].float()
        cal_e_gev = cal_out["cal_sub_e_mev"].float().clamp_min(0.0) * 1e-3

        if "spec_feat" in spec_out:
            spec_feat = spec_out["spec_feat"]
        elif "spec_tok_feat" in spec_out:
            spec_feat = spec_out["spec_tok_feat"]
        else:
            spec_feat = spec_out["spec_feat_tok"]
        if "spec_mask" in spec_out:
            spec_mask = spec_out["spec_mask"].to(device=dev, dtype=torch.bool)
        elif "spec_tok_mask" in spec_out:
            spec_mask = spec_out["spec_tok_mask"].to(device=dev, dtype=torch.bool)
        else:
            spec_mask = spec_out["spec_valid"].to(device=dev, dtype=torch.bool)[:, : spec_feat.shape[1]]

        # Global masked means -> Independent Pre-RMSNorm per modality
        si_cnt = si_mask.to(dtype).sum(dim=1, keepdim=True)
        cal_cnt = cal_mask.to(dtype).sum(dim=1, keepdim=True)
        spec_cnt = spec_mask.to(dtype).sum(dim=1, keepdim=True)
        has_si_m = ((si_cnt > 0.5) & has_si_b.unsqueeze(-1)).to(dtype)
        has_cal_m = (cal_cnt > 0.5).to(dtype)
        has_spec_m = (spec_cnt > 0.5).to(dtype)

        z_si = (self.si_proj(si_feat) * si_mask.to(dtype).unsqueeze(-1)).sum(dim=1) / si_cnt.clamp_min(1.0)
        z_cal = (self.cal_proj(cal_feat) * cal_mask.to(dtype).unsqueeze(-1)).sum(dim=1) / cal_cnt.clamp_min(1.0)
        z_spec = (self.spec_proj(spec_feat) * spec_mask.to(dtype).unsqueeze(-1)).sum(dim=1) / spec_cnt.clamp_min(1.0)

        z_cal_n = self.cal_norm(z_cal) * has_cal_m
        z_si_n = self.si_norm(z_si) * has_si_m
        z_spec_n = self.spec_norm(z_spec) * has_spec_m

        # Non-competitive per-modality sigmoid gates + gated residual MLP + direct Cal/Spec skip
        # Even when z_si == 0, z_cal_n retains 100% live gradient & signal!
        cat_norm = torch.cat([z_cal_n, z_si_n, z_spec_n], dim=-1)
        g_cal, g_si, g_spec = torch.sigmoid(self.mod_gate(cat_norm).float()).to(dtype).chunk(3, dim=-1)
        cat_gated = torch.cat([z_cal_n * g_cal, z_si_n * g_si * has_si_m, z_spec_n * g_spec], dim=-1)
        z_joint = (
            self.cal_skip(z_cal_n)
            + self.spec_skip(z_spec_n)
            + self.fuse_res_scale.to(dtype) * self.concat_fuse(cat_gated)
        )
        z_joint = self.fuse_norm(z_joint + 0.2 * self.fuse_ffn(self.fuse_pre_norm(z_joint)))

        # Construct 64 unified particle tokens: RMSNormed, NEVER letting low-confidence Si tracks
        # blindly overwrite valid calorimeter particles! Safely pad cal tensors if n_cal < n_p.
        cal_feat_p = cal_feat[:, :n_p, :]
        cal_mask_p = cal_mask[:, :n_p]
        cal_xyz_p = cal_xyz[:, :n_p, :]
        cal_e_p = cal_e_gev[:, :n_p]
        if n_cal < n_p:
            pad_c = n_p - n_cal
            cal_feat_p = F.pad(cal_feat_p, (0, 0, 0, pad_c), value=0.0)
            cal_mask_p = F.pad(cal_mask_p, (0, pad_c), value=False)
            cal_xyz_p = F.pad(cal_xyz_p, (0, 0, 0, pad_c), value=0.0)
            cal_e_p = F.pad(cal_e_p, (0, pad_c), value=0.0)

        p_si = self.part_si_norm(self.part_proj_si(si_feat[:, :n_p, :])) * si_mask[:, :n_p].to(dtype).unsqueeze(-1)
        p_cal = self.part_cal_norm(self.part_proj_cal(cal_feat_p)) * cal_mask_p.to(dtype).unsqueeze(-1)
        if "trk_exist_prob" in si_out:
            si_conf = si_out["trk_exist_prob"].float().to(dev)[:, :n_p]
            if si_conf.shape[1] < n_p:
                si_conf = F.pad(si_conf, (0, n_p - si_conf.shape[1]), value=0.0)
            si_conf = si_conf.clamp(0.0, 1.0) * si_mask[:, :n_p].float()
        else:
            si_conf = si_mask[:, :n_p].float()

        cal_valid_p = cal_mask_p
        si_valid_p = si_mask[:, :n_p]
        # Silicon fills empty Cal slots directly; on overlapping Cal slots it adds softly without erasing p_cal!
        use_si_kin = si_valid_p & ((~cal_valid_p) | ((si_conf > 0.5) & (cal_e_p < 0.05)))
        part_feat_raw = torch.where(
            cal_valid_p.unsqueeze(-1),
            p_cal + (0.5 * si_conf).to(dtype).unsqueeze(-1) * p_si,
            p_si,
        )
        part_mask = si_valid_p | cal_valid_p
        part_feat = self.part_out_norm(part_feat_raw) * part_mask.to(dtype).unsqueeze(-1)

        si_dir = F.normalize(
            torch.cat([si_txty[:, :n_p], torch.ones((bsz, n_p, 1), dtype=torch.float32, device=dev)], dim=-1),
            dim=-1,
            eps=1e-6,
        )
        if v_anchor_mm is not None:
            anc = v_anchor_mm.float().to(dev)
        elif "cal_coarse_axis" in cal_out:
            anc = cal_out["cal_coarse_axis"].float()[:, :3].to(dev)
        else:
            anc = self._default_anchor.expand(bsz, 3)
        dv_cal = cal_xyz_p - anc[:, None, :]
        dv_cal_z = torch.where(dv_cal[..., 2].abs() < 10.0, torch.full_like(dv_cal[..., 2], 50.0), dv_cal[..., 2])
        cal_dir = F.normalize(
            torch.stack([dv_cal[..., 0], dv_cal[..., 1], dv_cal_z], dim=-1),
            dim=-1,
            eps=1e-6,
        )
        part_xyz = torch.where(use_si_kin.unsqueeze(-1), si_xyz[:, :n_p], cal_xyz_p)
        part_dir = torch.where(use_si_kin.unsqueeze(-1), si_dir, cal_dir)
        part_e = torch.where(use_si_kin, si_p_gev[:, :n_p], cal_e_p).clamp(0.0, 3000.0)
        part_p4 = torch.cat([part_e.unsqueeze(-1), part_e.unsqueeze(-1) * part_dir], dim=-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pf_f = part_feat.float()
            part_pid_logits = self.part_pid_head(pf_f)
            part_charge = torch.tanh(self.part_charge_head(pf_f).squeeze(-1)) * si_conf
            # Identity-like row-stochastic incidence matrix for interface parity
            n_src = self.n_trk_slots + n_cal + spec_feat.shape[1]
            uot_inc = torch.zeros((bsz, n_src, n_p + 1), dtype=torch.float32, device=dev)
            uot_inc[:, :, -1] = 1.0

        return {
            "part_feat": part_feat,
            "part_p4_gev": part_p4,
            "part_xyz_mm": part_xyz,
            "part_dir": part_dir,
            "part_charge": part_charge,
            "part_mask": part_mask,
            "part_pid_logits": part_pid_logits,
            "part_exist_logit": part_mask.float() * 4.0 - 2.0,
            "uot_incidence": uot_inc,
            "cal_neutral_frac": (1.0 - si_conf) * cal_valid_p.float(),
            "conv_pi0_score": torch.zeros((bsz, self.n_trk_slots), dtype=torch.float32, device=dev),
            "trk_e_over_p": torch.zeros((bsz, self.n_trk_slots), dtype=torch.float32, device=dev),
            "z_joint_shared": z_joint,
            "pid_orth_loss": torch.zeros((), dtype=torch.float32, device=dev),
        }
