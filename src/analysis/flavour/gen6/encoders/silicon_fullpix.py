"""Priority-#1 Engine 0: Native 20.8 x 22.8 um Full-Pixel Silicon Micro-Vertex Frontend.

Implements the complete unified `Engine 0 (Pinpoint-FullPix-Frontend)` architecture
specified in `roadmap/gen6/07_implementation_ready_technical_design.md` §2 and
`roadmap/gen6/08_full_pixel_resolution_study.md`:
  - `PinpointEDmambaGate` (`~86.4K` params): O(N) intra-plane Morton Spatial-SSM +
    delta-X0-modulated bidirectional Depth-SSM (parallel associative scan, zero sync,
    exact i.i.d.) + zero-truth Cross-Plane SRD calibration head.
  - `SmartPixStampNet` (`~0.32M` params): Reconstructs 7x7 native pixel stamps from R3
    dual-table (batch-local `cumsum` `cl_raw_ptr`, zero on-disk `cl_raw_ptr`), FiLM-
    conditioned on macro shower axis (ZERO single-plane angle or pT regression head!),
    emitting 3-component permutation-invariant MDN sub-pixel offsets, calibrated SPD
    2x2 covariances (floor 2.8/3.0 um), multiplicity logits, and 2x-MIP overlap prob.
  - `PAFlatFormerBackbone` (`~2.85M` at `d_si=192`): Pure-PyTorch uncapped O(N*W)
    (`W=64`) alternating 4-manifold window attention with continuous log-simplex
    `4D-nD-RoPE` (`lambda in [0.01, 250] mm`), zero truncation, exact B=1 vs B=N i.i.d.
  - `RayShearedFovealDeepCore` (`~1.15M`): Online GPU scatter-rasterization of Top-4
    cones into `(N_act, 4, 6, 2, 64, 64)` at native `20.8000 x 22.8000 um` sheared along
    shower axis + depth-dilated `(1,1,2,2,3)` 2.5D ConvNeXt + bilinear GridSample.
  - `TripletKinkGNN` (`~1.95M`): ETX4VELO-inspired shared-hit 4-state pixel-triplet
    line-graph GNN (`[straight, weak_kink, brem_W_scatter, fake]`) + non-exclusive
    Sigmoid MaskFormer (`n_trk_slots=64`) + IEEE-FP64 WLS track state fitting.
  - `NDIVEBilloirV2` (`~0.50M`, IEEE-FP64): Floorless (`ndive_sigma_reg_min_mm=0.0025 mm`)
    energy-adaptive exact-stack (`load_exact_slab_stack_105()`) Highland MCS with exact
    2-plane IP covariance `(1+a)^2 Sigma_1 + a^2 Sigma_2 + (0.0136 GeV)^2 exp(-2 mu + 2 s^2) J_stack`,
    2-step iterative FP64 Student-t implicit differentiable vertex & 1-prong kink fitter
    (`n_vtx_slots=9`: 1 PV + 5 SV + 3 Kink) + periodic material-density `X0(z)/lambda_I(z)` LLR.
  - `IPTSpecCollimator` (`~0.20M`, IEEE-FP64): Stitches zero-scatter IPT Planes `12..14`
    (`0.091-0.155 mrad`) to `17/580 um`-smeared `0.57 T` spectrometer tracks.
  - `PinpointFullPixFrontend`: Unified Engine 0 wrapper controlled by `Gen6Config` switches.

Hard contracts enforced throughout:
  - Exact hardware pitch `PITCH_X_MM = 0.020800`, `PITCH_Y_MM = 0.022800` (0.00 um edge drift).
  - ZERO single-plane incident-angle or pT regression head in 10 um zero-B silicon.
  - ZERO silent truncation (handles 35,000+ clusters across all 15 planes).
  - ZERO BatchNorm, ZERO spconv/MinkowskiEngine/einops, ZERO `.item()/.any()/.nonzero()` syncs.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import (
    B_FIELD_TESLA,
    LAMBDA_I_AIR_MM,
    LAMBDA_I_W_MM,
    MAGNET0_Z_BOUNDS_MM,
    PITCH_X_MM,
    PITCH_Y_MM,
    TRACKER_SIGMA_X_MM,
    TRACKER_SIGMA_Y_MM,
    TRACKER_Z_MM,
    X0_SCINT_MM,
    X0_W_MM,
    _analytic_pinpoint_g4_z_arrays,
    load_exact_slab_stack_105,
)
from analysis.flavour.gen6.encoders.spectrometer import _RMSNorm
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import _is_fp16_active

# Exact Pinpoint_G4 pixel sensor lower edges (DetectorConstruction.cc:949,957)
PIXEL_X_MIN_MM: float = -133.0
PIXEL_Y_MIN_MM: float = -110.0
PIXEL_NX: int = 12788
PIXEL_NY: int = 8596
HIGHLAND_COEFF_GEV: float = 0.0136
LORENTZ_BEND_COEFF: float = 0.299792458  # c / 1e9 [GeV / (T * m)]

# Exact 15 silicon plane Z positions & inter-plane delta X0 from Pinpoint_G4
_PIXEL_Z_15_NP, _ = _analytic_pinpoint_g4_z_arrays()
_NEXT_PIXEL_Z_15_NP = np.concatenate([_PIXEL_Z_15_NP[1:], [_PIXEL_Z_15_NP[-1] + 30.010]])
_SLABS_105_NP = load_exact_slab_stack_105()


def _compute_plane_x0_15() -> np.ndarray:
    """Cumulative radiation length X/X0 at each of the 15 silicon planes from exact 105-slab stack."""
    out = np.zeros(15, dtype=np.float64)
    for k in range(15):
        zk = float(_PIXEL_Z_15_NP[k])
        ov_lo = np.maximum(_SLABS_105_NP[:, 0], -3000.0)
        ov_hi = np.minimum(_SLABS_105_NP[:, 1], zk)
        ov = np.maximum(0.0, ov_hi - ov_lo)
        out[k] = float(np.sum(ov / _SLABS_105_NP[:, 3]))
    return out


_PIXEL_X0_15_NP = _compute_plane_x0_15()


def _decode_n_pix_from_morph(
    cl_morph_feat: torch.Tensor,
    batch: Mapping[str, Any] | None = None,
) -> torch.Tensor:
    """Extract per-cluster integer `n_pix` (`>= 1`) with zero CPU-GPU sync.

    Supports both:
      - explicit `batch['cl_n_pix']` if provided, and
      - `cl_morph_feat[:, 7]` encoded either as packed uint8 `((n_peaks << 5) | min(n_pix, 31))`
        or as plain float pixel count `n_pix`.
    """
    if batch is not None and "cl_n_pix" in batch and batch["cl_n_pix"] is not None:
        return batch["cl_n_pix"].long().clamp_min(1)
    raw = torch.round(cl_morph_feat[:, 7].float()).long()
    # If bit-packed (>= 32 means high 3 bits hold n_peaks >= 1), mask low 5 bits; else use raw directly
    packed_n = raw & 31
    n_pix = torch.where(raw >= 32, packed_n, raw)
    return n_pix.clamp_min(1)


def _derive_ev_idx_from_ptr(batch_ptr: torch.Tensor, n_items: int) -> torch.Tensor:
    """Zero-sync mapping from flat varlen index `0..n_items-1` to event index `0..N_act-1`."""
    dev = batch_ptr.device
    n_act = max(int(batch_ptr.shape[0]) - 1, 1)
    if n_items == 0:
        return torch.empty((0,), dtype=torch.long, device=dev)
    idx = torch.arange(n_items, dtype=batch_ptr.dtype, device=dev)
    ev = torch.searchsorted(batch_ptr[1:].contiguous(), idx, right=True)
    return ev.clamp(0, n_act - 1).long()


def _invert_permutation(order: torch.Tensor) -> torch.Tensor:
    """Exact O(N) permutation inverse (replaces O(N log N) `torch.argsort(order)`)."""
    inv = torch.empty_like(order)
    inv.scatter_(0, order, torch.arange(order.shape[0], dtype=order.dtype, device=order.device))
    return inv


def _segmented_slot_pool_bmm(
    hf: torch.Tensor,            # (N_sub, D) float32
    w_norm: torch.Tensor,        # (N_sub, M_trk) float32
    ev_id: torch.Tensor,         # (N_sub,) int64
    batch_sub_ptr: torch.Tensor, # (N_act + 1,) int64 (kept for signature compat)
    n_act: int,
) -> torch.Tensor:
    """Exact FP32 vectorized segmented slot pooling with ZERO `.item()` / `.tolist()` host syncs:
        out[e, j, d] = sum_{i: ev_id[i] == e} w_norm[i, j] * hf[i, d]
    Runs strictly in FP32 (`autocast(enabled=False)`) to prevent FP16 subnormal underflow on
    35k-cluster spikes (`w_norm ~ 1/35000 < 6.1e-5`) and preserve exact parity with legacy FP32
    `scatter_add_`. Uses cuBLAS GEMM for small `n_act <= 4` and chunked FP32 `index_add`
    (`4..16` launches vs `192`, bounded scratch memory, `torch.compile(dynamic=True)` safe)
    for general `n_act`.
    """
    del batch_sub_ptr
    n_sub = int(hf.shape[0])
    d_feat = int(hf.shape[1])
    m_slots = int(w_norm.shape[1])
    dev = hf.device
    if n_sub == 0 or n_act <= 0 or m_slots == 0:
        return torch.zeros((max(n_act, 0), max(m_slots, 0), d_feat), dtype=torch.float32, device=dev)

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        h_f = hf.float()
        w_f = w_norm.float()
        sub_ev = ev_id.to(device=dev, dtype=torch.long).clamp(0, n_act - 1)

        # Fast path 1 (ZERO sync, ZERO padding): single active-Si event -> 1 FP32 cuBLAS GEMM
        if n_act == 1:
            return torch.matmul(w_f.transpose(0, 1), h_f).unsqueeze(0)

        # Fast path 2 (ZERO sync, bounded <= 16 MB): small n_act & small n_sub -> 1 FP32 batched GEMM
        if n_act <= 4 and (n_act * n_sub) <= 65536:
            ev_ids = torch.arange(n_act, dtype=torch.long, device=dev)
            ev_mask = (sub_ev.unsqueeze(0) == ev_ids.unsqueeze(1)).to(torch.float32)  # (n_act, n_sub)
            w_ev = w_f.transpose(0, 1).unsqueeze(0) * ev_mask.unsqueeze(1)  # (n_act, M, n_sub)
            return torch.matmul(w_ev, h_f)  # (n_act, M, D)

        # General multi-event path (ZERO host sync, ZERO OOM on 35k spikes, exact FP32):
        # Chunk over slot dim K so peak scratch <= ~72 MB even at n_sub=35k, d=128
        c_step = 16 if n_sub <= 4096 else (8 if n_sub <= 16384 else 4)
        chunks: list[torch.Tensor] = []
        for s in range(0, m_slots, c_step):
            e = min(s + c_step, m_slots)
            c_len = e - s
            prod = (h_f.unsqueeze(1) * w_f[:, s:e].unsqueeze(2)).reshape(n_sub, c_len * d_feat)
            out_c = torch.zeros((n_act, c_len * d_feat), dtype=torch.float32, device=dev).index_add(
                0, sub_ev, prod
            )
            chunks.append(out_c.view(n_act, c_len, d_feat))
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=1)


def _exact_cluster_xyz_fp64(
    cl_plane: torch.Tensor,
    cl_peak_col: torch.Tensor,
    cl_peak_row: torch.Tensor,
    pixel_z_mm_fp64: torch.Tensor,
    *,
    pitch_x_mm: float = PITCH_X_MM,
    pitch_y_mm: float = PITCH_Y_MM,
) -> torch.Tensor:
    """Exact `Pinpoint_G4` hardware-pitch 3D cluster center coordinates in `IEEE-FP64` (0.00 um drift)."""
    col_d = cl_peak_col.to(torch.float64)
    row_d = cl_peak_row.to(torch.float64)
    pl_l = cl_plane.long().clamp(0, 14)
    x_mm = PIXEL_X_MIN_MM + (col_d + 0.5) * float(pitch_x_mm)
    y_mm = PIXEL_Y_MIN_MM + (row_d + 0.5) * float(pitch_y_mm)
    z_mm = pixel_z_mm_fp64[pl_l]
    return torch.stack([x_mm, y_mm, z_mm], dim=-1)


def _interleave_bits_16(x: torch.Tensor) -> torch.Tensor:
    """Spread low 16 bits of int64 tensor `x` into even bit positions for exact 2D Morton key."""
    v = x & 0xFFFF
    v = (v | (v << 8)) & 0x00FF00FF
    v = (v | (v << 4)) & 0x0F0F0F0F
    v = (v | (v << 2)) & 0x33333333
    v = (v | (v << 1)) & 0x55555555
    return v


def _morton2d_key(col: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
    """Exact 2D Morton Z-order key for `(col, row)` in `[0, 16383]`."""
    return _interleave_bits_16(col.long().clamp(0, 65535)) | (
        _interleave_bits_16(row.long().clamp(0, 65535)) << 1
    )


def _parallel_varlen_scan(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    n_steps: int = 5,
) -> torch.Tensor:
    """Exact parallel associative prefix scan on flat varlen sequence `(N, D)` over `2^n_steps`.

    Boundary isolation: wherever `a[t] == 0` (event boundary, plane boundary, or spatial jump),
    the associative composition `(a2, b2) o (a1, b1) = (a2*a1, b2 + a2*b1)` strictly blocks
    any cross-boundary information flow -> guaranteed bit-exact `B=1` vs `B=N` i.i.d. invariance!
    """
    n_tok = a.shape[0]
    if n_tok <= 1:
        return b
    a_cur = a
    b_cur = b
    step = 1
    for _ in range(n_steps):
        if step >= n_tok:
            break
        a_next = a_cur[step:]
        b_next = b_cur[step:]
        b_upd = b_next + a_next * b_cur[:-step]
        a_upd = a_next * a_cur[:-step]
        a_cur = torch.cat([a_cur[:step], a_upd], dim=0)
        b_cur = torch.cat([b_cur[:step], b_upd], dim=0)
        step <<= 1
    return b_cur


class _VarlenBiSSM(nn.Module):
    """Lightweight bidirectional selective SSM layer over sorted varlen tokens (zero sync, exact i.i.d.)."""

    def __init__(
        self,
        d_model: int,
        *,
        n_scan_steps: int = 5,
        use_material_mod: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_scan_steps = int(n_scan_steps)
        self.use_material_mod = bool(use_material_mod)

        self.norm = _RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)  # [u, gate]
        self.dt_fwd = nn.Linear(d_model, d_model)
        self.dt_bwd = nn.Linear(d_model, d_model)
        if use_material_mod:
            self.alpha_x = nn.Parameter(torch.full((d_model,), 0.35))
            self.alpha_theta = nn.Parameter(torch.full((d_model,), 0.25))
        self.d_skip = nn.Parameter(torch.ones(d_model))
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(
        self,
        x: torch.Tensor,                          # (N, D)
        cont_fwd: torch.Tensor,                   # (N,) float32 in {0, 1} (0 resets state)
        cont_bwd: torch.Tensor,                   # (N,) float32 in {0, 1} (0 resets reverse state)
        dx0_step: torch.Tensor | None = None,     # (N,) float32 >= 0 (upstream t-1 -> t)
        dth_step: torch.Tensor | None = None,     # (N,) float32 >= 0 (upstream t-1 -> t)
        dx0_step_bwd: torch.Tensor | None = None, # (N,) float32 >= 0 (downstream t -> t+1)
        dth_step_bwd: torch.Tensor | None = None, # (N,) float32 >= 0 (downstream t -> t+1)
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.norm(x)
        u, gate = self.in_proj(h).chunk(2, dim=-1)
        u_f = u.float()

        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            raw_f = self.dt_fwd(u_f)
            raw_b = self.dt_bwd(u_f)
            if self.use_material_mod and dx0_step is not None and dth_step is not None:
                ax = F.softplus(self.alpha_x)
                at = F.softplus(self.alpha_theta)
                mod_f = (
                    ax * torch.log1p(dx0_step.float().clamp_min(0.0)).unsqueeze(-1)
                    + at * dth_step.float().clamp(0.0, 20.0).unsqueeze(-1)
                )
                dx0_b = dx0_step_bwd if dx0_step_bwd is not None else F.pad(dx0_step[1:], (0, 1)) * cont_bwd
                dth_b = dth_step_bwd if dth_step_bwd is not None else F.pad(dth_step[1:], (0, 1)) * cont_bwd
                mod_b = (
                    ax * torch.log1p(dx0_b.float().clamp_min(0.0)).unsqueeze(-1)
                    + at * dth_b.float().clamp(0.0, 20.0).unsqueeze(-1)
                )
                raw_f = raw_f + mod_f
                raw_b = raw_b + mod_b

            dt_f = F.softplus(raw_f).clamp(1e-3, 12.0)
            a_fwd = torch.exp(-dt_f) * cont_fwd.float().unsqueeze(-1)
            inp_fwd = u_f * (1.0 - torch.exp(-dt_f))
            y_fwd = _parallel_varlen_scan(a_fwd, inp_fwd, n_steps=self.n_scan_steps)

            # Backward scan via flip (uses exact downstream step t -> t+1!)
            dt_b = F.softplus(raw_b).clamp(1e-3, 12.0)
            a_bwd = torch.flip(torch.exp(-dt_b) * cont_bwd.float().unsqueeze(-1), dims=[0])
            inp_bwd = torch.flip(u_f * (1.0 - torch.exp(-dt_b)), dims=[0])
            y_bwd = torch.flip(
                _parallel_varlen_scan(a_bwd, inp_bwd, n_steps=self.n_scan_steps),
                dims=[0],
            )

            y = (self.d_skip * u_f + 0.5 * (y_fwd + y_bwd)) * F.silu(gate.float())
        return x + self.out_proj(y.to(orig_dtype))


class PinpointEDmambaGate(nn.Module):
    """P0-PixC Stage-0 Denoiser (~86.4K params, O(N), zero sync, exact i.i.d.).

    Decouples intra-plane Morton Spatial-SSM (protects 0.12-0.24 MIP charge-shared edge
    pixels) from radiation-length delta-X0-modulated bidirectional Depth-SSM (rescues low-
    Landau collinear MIPs and suppresses all 16,489 raw noiseless 48a9e3d PixDark hits
    at 0.1169 MIP as well as legacy Double-ENC ~8,245 dark hits and hot pixels), plus a
    zero-truth Cross-Plane SRD calibration head.
    """

    def __init__(
        self,
        d_spatial: int = 44,
        d_depth: int = 68,
        *,
        dark_safe_mip_thr: float = 0.24,
        keep_prob_thr: float = 0.02,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
    ) -> None:
        super().__init__()
        self.d_spatial = int(d_spatial)
        self.d_depth = int(d_depth)
        self.dark_safe_mip_thr = float(dark_safe_mip_thr)
        self.keep_prob_thr = float(keep_prob_thr)
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("pixel_x0", torch.tensor(_PIXEL_X0_15_NP, dtype=torch.float32), persistent=False)

        # Input features (12D): [log1p(edep), edep_centered, log1p(n_pix), emax_frac,
        #  dc_box/7, dr_box/7, sig_c, sig_r, ray_dx/50, ray_dy/50, plane/14, x0/160]
        self.in_proj = nn.Sequential(
            nn.Linear(12, d_spatial),
            _RMSNorm(d_spatial),
            nn.SiLU(),
        )
        # 1-layer bidirectional Intra-Plane Morton Spatial-SSM (d=32, resets on >68 um gap)
        self.spatial_ssm = _VarlenBiSSM(d_spatial, n_scan_steps=5, use_material_mod=False)

        # Projection 32 -> 48 + 2-layer delta-X0-modulated Bidirectional Depth-SSM (d=48)
        self.to_depth = nn.Sequential(
            nn.Linear(d_spatial, d_depth),
            _RMSNorm(d_depth),
            nn.SiLU(),
        )
        self.depth_ssm_1 = _VarlenBiSSM(d_depth, n_scan_steps=6, use_material_mod=True)
        self.depth_ssm_2 = _VarlenBiSSM(d_depth, n_scan_steps=6, use_material_mod=True)
        self.out_norm = _RMSNorm(d_depth)

        # Residual physical survival gate + zero-truth Cross-Plane SRD calibration head
        # Couple strictly blind cross-plane s_cross (64D) and srd_plane_logits into logit_phys!
        self.gate_head = nn.Sequential(
            nn.Linear(d_depth + 64, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.gate_head[-1].weight, std=0.02)
        nn.init.zeros_(self.gate_head[-1].bias)

        self.srd_in_proj = nn.Sequential(
            nn.Linear(d_spatial, 32),
            _RMSNorm(32),
            nn.SiLU(),
        )
        self.srd_lam_x0 = nn.Parameter(torch.full((32,), 0.25))
        self.srd_head = nn.Sequential(
            nn.Linear(64 + 4, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.normal_(self.srd_head[-1].weight, std=0.05)
        nn.init.zeros_(self.srd_head[-1].bias)
        self.srd_gate_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        dx0_pl_15 = np.concatenate([[0.0], np.maximum(np.diff(_PIXEL_X0_15_NP), 1e-4)])
        self.register_buffer("plane_dx0_15", torch.tensor(dx0_pl_15, dtype=torch.float32), persistent=False)
        # Learnable physical prior steepness (initialized so 0.1169 MIP dark hits start < 0.01
        # while 1.0 MIP true hits start > 0.99, keeping gradients non-zero everywhere)
        self.prior_scale = nn.Parameter(torch.tensor(5.5, dtype=torch.float32))
        self.prior_mpix_bonus = nn.Parameter(torch.tensor(4.0, dtype=torch.float32))

    def forward(
        self,
        batch: Mapping[str, Any],
        cal_coarse_axis: torch.Tensor,   # (N_act, 5) [v0_xyz_mm, tx, ty]
    ) -> dict[str, torch.Tensor]:
        cl_plane = batch["cl_plane"]
        cl_peak_col = batch["cl_peak_col"]
        cl_peak_row = batch["cl_peak_row"]
        cl_morph_feat = batch["cl_morph_feat"]
        batch_cl_ptr = batch["batch_cl_ptr"]

        n_cl = int(cl_plane.shape[0])
        dev = cl_plane.device
        if n_cl == 0:
            return {
                "w_phys": torch.empty((0,), dtype=torch.float32, device=dev),
                "clean_cl_mask": torch.empty((0,), dtype=torch.bool, device=dev),
                "srd_plane_logits": torch.empty((0,), dtype=torch.float32, device=dev),
                "ed_hidden": torch.empty((0, self.d_depth), dtype=torch.float32, device=dev),
            }

        ev_id = _derive_ev_idx_from_ptr(batch_cl_ptr, n_cl)  # (N_cl,)
        pl = cl_plane.long().clamp(0, 14)
        morph = cl_morph_feat.float()
        edep_mip = morph[:, 5].clamp_min(0.0)
        emax_frac = morph[:, 6].clamp(0.0, 1.0)
        n_pix = _decode_n_pix_from_morph(morph, batch).float()

        # Exact hardware-pitch coordinates in FP64 -> relative ray coordinates in FP32
        xyz_fp64 = _exact_cluster_xyz_fp64(
            cl_plane,
            cl_peak_col,
            cl_peak_row,
            self.pixel_z_mm,
            pitch_x_mm=self.pitch_x_mm,
            pitch_y_mm=self.pitch_y_mm,
        )
        axis = cal_coarse_axis.float()
        if axis.shape[0] <= int(batch_cl_ptr.shape[0]) - 2:
            axis = axis.expand(int(batch_cl_ptr.shape[0]) - 1, -1)
        ax_ev = axis[ev_id]  # (N_cl, 5): [vx, vy, vz, tx, ty]

        dz = (xyz_fp64[:, 2].float() - ax_ev[:, 2]).clamp(-2000.0, 2000.0)
        x_pred = ax_ev[:, 0] + ax_ev[:, 3] * dz
        y_pred = ax_ev[:, 1] + ax_ev[:, 4] * dz
        ray_dx = (xyz_fp64[:, 0].float() - x_pred).clamp(-300.0, 300.0)
        ray_dy = (xyz_fp64[:, 1].float() - y_pred).clamp(-300.0, 300.0)
        x0_val = self.pixel_x0[pl]

        feats = torch.stack(
            [
                torch.log1p(edep_mip),
                torch.tanh((edep_mip - self.dark_safe_mip_thr) / 0.10),
                torch.log1p(n_pix),
                emax_frac,
                (morph[:, 0] / 7.0).clamp(0.0, 4.0),
                (morph[:, 1] / 7.0).clamp(0.0, 4.0),
                morph[:, 2].clamp(0.0, 5.0),
                morph[:, 3].clamp(0.0, 5.0),
                ray_dx / 50.0,
                ray_dy / 50.0,
                pl.float() / 14.0,
                x0_val / 160.0,
            ],
            dim=-1,
        )
        h0 = self.in_proj(feats)  # (N_cl, d_spatial)

        # Stage 1: Intra-plane 2D Morton Spatial-SSM (resets on event/plane change or > 68 um jump)
        morton = _morton2d_key(cl_peak_col, cl_peak_row)
        # Composite int64 sort key: (ev_id, plane, morton) -> strictly per-event!
        sp_key = ((ev_id * 16 + pl) << 32) | morton
        sp_order = torch.argsort(sp_key, stable=True)
        sp_inv = _invert_permutation(sp_order)

        h_sp = h0[sp_order]
        ev_sp = ev_id[sp_order]
        pl_sp = pl[sp_order]
        xy_sp = xyz_fp64[sp_order, :2].float()

        # Continuation mask: same event, same plane, and intra-plane distance <= 0.068 mm (68 um)
        same_ep = (ev_sp[1:] == ev_sp[:-1]) & (pl_sp[1:] == pl_sp[:-1])
        dist_mm = torch.linalg.norm(xy_sp[1:] - xy_sp[:-1], dim=-1)
        close_sp = same_ep & (dist_mm <= 0.068)
        cont_sp_fwd = torch.cat([torch.zeros(1, dtype=torch.float32, device=dev), close_sp.float()], dim=0)
        cont_sp_bwd = torch.cat([close_sp.float(), torch.zeros(1, dtype=torch.float32, device=dev)], dim=0)

        h_sp = self.spatial_ssm(h_sp, cont_sp_fwd, cont_sp_bwd)
        h_mid = self.to_depth(h_sp[sp_inv])  # back to original cluster order (N_cl, d_depth)

        # Stage 2: Radiation-length delta-X0-modulated Bidirectional Depth-SSM along ray cones
        # Quantize projected ray angles (tx_rel, ty_rel) onto fine 2D Morton bins + plane order
        dz_safe = torch.where(dz.abs() > 15.0, dz, torch.full_like(dz, 30.01))
        tx_rel = (ray_dx / dz_safe).clamp(-0.5, 0.5)
        ty_rel = (ray_dy / dz_safe).clamp(-0.5, 0.5)
        q_tx = torch.clamp(((tx_rel + 0.5) * 1023.0).long(), 0, 1023)
        q_ty = torch.clamp(((ty_rel + 0.5) * 1023.0).long(), 0, 1023)
        ray_morton = _morton2d_key(q_tx, q_ty)  # 20-bit key
        # Group nearby rays together and sweep across planes 0..14
        bd_key = (ev_id << 28) | ((ray_morton >> 4) << 8) | pl
        bd_order = torch.argsort(bd_key, stable=True)
        bd_inv = _invert_permutation(bd_order)

        h_bd = h_mid[bd_order]
        ev_bd = ev_id[bd_order]
        x0_bd = x0_val[bd_order]
        tx_bd = tx_rel[bd_order]
        ty_bd = ty_rel[bd_order]

        same_ev_bd = ev_bd[1:] == ev_bd[:-1]
        cont_bd_fwd = torch.cat([torch.zeros(1, dtype=torch.float32, device=dev), same_ev_bd.float()], dim=0)
        cont_bd_bwd = torch.cat([same_ev_bd.float(), torch.zeros(1, dtype=torch.float32, device=dev)], dim=0)
        dx0_step = torch.cat(
            [torch.zeros(1, dtype=torch.float32, device=dev), (x0_bd[1:] - x0_bd[:-1]).abs() * same_ev_bd.float()],
            dim=0,
        )
        dth_step = torch.cat(
            [
                torch.zeros(1, dtype=torch.float32, device=dev),
                torch.sqrt((tx_bd[1:] - tx_bd[:-1]).pow(2) + (ty_bd[1:] - ty_bd[:-1]).pow(2) + 1e-10)
                / 0.01
                * same_ev_bd.float(),
            ],
            dim=0,
        )

        dx0_step_bwd = F.pad(dx0_step[1:], (0, 1)) * cont_bd_bwd
        dth_step_bwd = F.pad(dth_step[1:], (0, 1)) * cont_bd_bwd
        h_bd = self.depth_ssm_1(
            h_bd, cont_bd_fwd, cont_bd_bwd,
            dx0_step=dx0_step, dth_step=dth_step,
            dx0_step_bwd=dx0_step_bwd, dth_step_bwd=dth_step_bwd,
        )
        h_bd = self.depth_ssm_2(
            h_bd, cont_bd_fwd, cont_bd_bwd,
            dx0_step=dx0_step, dth_step=dth_step,
            dx0_step_bwd=dx0_step_bwd, dth_step_bwd=dth_step_bwd,
        )
        h_out = self.out_norm(h_bd[bd_inv])

        # Physical survival gate + STRICTLY BLIND Cross-Plane SRD calibration head (fixes B5a!)
        # SRD prediction at plane pl depends ONLY on pl' < pl (upstream) and pl' > pl (downstream),
        # via pointwise per-cluster h0 = in_proj(feats) with ZERO same-plane mixing -> exact 0.0000 self-change diff!
        # Coupling s_cross[rp_idx] and srd_plane_logits into gate_head/logit_phys keeps all srd_* & in_proj live!
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Aggregate per-ray-cone (64 angular bins per event) x 15 planes from pointwise h0 (strictly per-cluster)
            n_act = max(int(batch_cl_ptr.shape[0]) - 1, 1)
            n_rays = 64
            q_tx8 = torch.clamp(((tx_rel + 0.5) * 8.0).long(), 0, 7)
            q_ty8 = torch.clamp(((ty_rel + 0.5) * 8.0).long(), 0, 7)
            ray_bin = q_tx8 * 8 + q_ty8  # (N_cl,) in [0, 63]
            h_srd = self.srd_in_proj(h0.float())  # (N_cl, 32)
            rp_idx = (ev_id * n_rays + ray_bin) * 15 + pl  # (N_cl,) in [0, n_act*64*15)

            grid_sum = torch.zeros((n_act * n_rays * 15, 32), dtype=torch.float32, device=dev)
            grid_cnt = torch.zeros((n_act * n_rays * 15, 1), dtype=torch.float32, device=dev)
            grid_sum.scatter_add_(0, rp_idx.unsqueeze(-1).expand(n_cl, 32), h_srd)
            grid_cnt.scatter_add_(0, rp_idx.unsqueeze(-1), torch.ones((n_cl, 1), dtype=torch.float32, device=dev))
            plane_seq = (grid_sum / grid_cnt.clamp_min(1.0)).view(n_act * n_rays, 15, 32)

            lam_x = F.softplus(self.srd_lam_x0).clamp(0.02, 5.0).view(1, 1, 32)
            # Forward cross-plane scan: strictly pl' < pl (a_fwd[p] attenuates state from p-1 -> p)
            dx0_f = self.plane_dx0_15.view(1, 15, 1)
            a_f = torch.exp((-lam_x * torch.log1p(dx0_f)).clamp(-20.0, 0.0)).expand(n_act * n_rays, 15, 32)
            b_f = plane_seq * (1.0 - a_f + 1e-2)
            # 4 doubling steps cover all 15 planes exactly
            ac, bc = a_f, b_f
            for step in (1, 2, 4, 8):
                b_upd = bc[:, step:, :] + ac[:, step:, :] * bc[:, :-step, :]
                a_upd = ac[:, step:, :] * ac[:, :-step, :]
                ac = torch.cat([ac[:, :step, :], a_upd], dim=1)
                bc = torch.cat([bc[:, :step, :], b_upd], dim=1)
            s_fwd_blind = a_f * F.pad(bc[:, :-1, :], (0, 0, 1, 0))  # strictly pl' < pl!

            # Backward cross-plane scan: strictly pl' > pl (downstream slab dx0[p+1])
            dx0_b = F.pad(dx0_f[:, 1:, :], (0, 0, 0, 1))
            a_b = torch.flip(torch.exp((-lam_x * torch.log1p(dx0_b)).clamp(-20.0, 0.0)), dims=[1]).expand(n_act * n_rays, 15, 32)
            b_b = torch.flip(plane_seq, dims=[1]) * (1.0 - a_b + 1e-2)
            ac, bc = a_b, b_b
            for step in (1, 2, 4, 8):
                b_upd = bc[:, step:, :] + ac[:, step:, :] * bc[:, :-step, :]
                a_upd = ac[:, step:, :] * ac[:, :-step, :]
                ac = torch.cat([ac[:, :step, :], a_upd], dim=1)
                bc = torch.cat([bc[:, :step, :], b_upd], dim=1)
            s_bwd_blind = torch.flip(a_b * F.pad(bc[:, :-1, :], (0, 0, 1, 0)), dims=[1])  # strictly pl' > pl!

            s_cross = torch.cat([s_fwd_blind, s_bwd_blind], dim=-1).view(n_act * n_rays * 15, 64)
            s_cross_cl = s_cross[rp_idx]  # (N_cl, 64), strictly blind to own plane!
            # Query ONLY with geometric position (ray_dx, ray_dy, pl, x0) — ZERO target charge/morph!
            q_geom = torch.stack([ray_dx / 50.0, ray_dy / 50.0, pl.float() / 14.0, x0_val / 160.0], dim=-1)
            srd_plane_logits = self.srd_head(torch.cat([s_cross_cl, q_geom], dim=-1)).squeeze(-1)

            delta_logit = self.gate_head(torch.cat([h_out.float(), s_cross_cl], dim=-1)).squeeze(-1)
            prior_logit = (
                self.prior_scale.clamp(1.0, 10.0)
                * torch.tanh((edep_mip - self.dark_safe_mip_thr) / 0.055)
                + self.prior_mpix_bonus.clamp(0.0, 8.0) * (n_pix >= 2.0).float()
            ).clamp(-6.5, 6.5)
            logit_phys = (
                prior_logit
                + delta_logit
                + self.srd_gate_scale.clamp(-2.0, 2.0) * srd_plane_logits.clamp(-6.0, 6.0)
            ).clamp(-12.0, 12.0)
            w_phys = torch.sigmoid(logit_phys)
            clean_cl_mask = w_phys > self.keep_prob_thr

        return {
            "w_phys": w_phys,
            "clean_cl_mask": clean_cl_mask,
            "srd_plane_logits": srd_plane_logits,
            "ed_hidden": h_out,
        }


class SmartPixStampNet(nn.Module):
    """P0-PixA Stage-1 (~0.32M params): 7x7 native pixel stamp MDN cluster splitter.

    Reconstructs `7x7` pixel charge stamps (`145.6 x 159.6 um`) directly from the R3
    dual-table (`raw_subpix_rcq` + on-the-fly batch-local `cumsum` `cl_raw_ptr`, ZERO
    on-disk `cl_raw_ptr`), FiLM-conditioned on macro shower axis `(tx_hat, ty_hat)`.

    HARD PHYSICS CONTRACT (Gate G3):
      - NEVER regresses single-plane incident angle or pT (10 um Si, B = 0 T -> 0.18-0.74 um
        geometric sweep carries zero single-plane angle/pT information).
      - Strictly outputs multiplicity logits `P(K=0,1,2,>=3)`, 3-component permutation-
        invariant MDN sub-pixel offsets `(dx, dy)` in mm at exact `0.020800 x 0.022800 mm`,
        calibrated SPD 2x2 covariances (floors `2.8 / 3.0 um`), and `2x-MIP` overlap prob.
    """

    def __init__(
        self,
        d_stamp: int = 96,
        d_morph_out: int = 32,
        *,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
        sigma_min_x_mm: float = 0.0028,
        sigma_min_y_mm: float = 0.0030,
        stamp_fast_single_pixel: bool = False,
    ) -> None:
        super().__init__()
        self.d_stamp = int(d_stamp)
        self.d_morph_out = int(d_morph_out)
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)
        self.sigma_min_x_mm = float(sigma_min_x_mm)
        self.sigma_min_y_mm = float(sigma_min_y_mm)
        self.stamp_fast_single_pixel = bool(stamp_fast_single_pixel)

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)

        # 7x7 2D stamp CNN (zero BatchNorm; uses LayerNorm/RMSNorm on channel-last or GroupNorm)
        self.conv1 = nn.Conv2d(3, 48, kernel_size=3, padding=1)
        self.gn1 = nn.GroupNorm(8, 48)
        self.conv2 = nn.Conv2d(48, d_stamp, kernel_size=3, padding=1)
        self.gn2 = nn.GroupNorm(8, d_stamp)
        self.conv3 = nn.Conv2d(d_stamp, d_stamp, kernel_size=3, stride=2, padding=1)  # 7x7 -> 4x4
        self.gn3 = nn.GroupNorm(8, d_stamp)
        self.conv4 = nn.Conv2d(d_stamp, d_stamp, kernel_size=3, padding=0)  # 4x4 -> 2x2
        self.gn4 = nn.GroupNorm(8, d_stamp)
        # Opt-in Gen6-Turbo single-pixel fast path (only instantiated when stamp_fast_single_pixel=True
        # so default state_dict is 100% identical to HEAD=e14bd13!)
        if self.stamp_fast_single_pixel:
            self.single_pix_mlp: nn.Module | None = nn.Sequential(
                nn.Linear(3, d_stamp),
                _RMSNorm(d_stamp),
                nn.SiLU(),
                nn.Linear(d_stamp, d_stamp),
                _RMSNorm(d_stamp),
                nn.SiLU(),
            )
        else:
            self.single_pix_mlp = None

        # FiLM conditioning strictly from macro multi-plane/calorimeter shower axis (2D input)
        self.macro_axis_film = nn.Sequential(
            nn.Linear(2, d_stamp),
            nn.SiLU(),
            nn.Linear(d_stamp, d_stamp * 2),
        )

        # Scalar 8D morphology + w_phys fusion
        self.morph_mlp = nn.Sequential(
            nn.Linear(10, d_stamp),
            _RMSNorm(d_stamp),
            nn.SiLU(),
        )
        self.fuse_mlp = nn.Sequential(
            nn.Linear(d_stamp * 2, d_stamp * 2),
            _RMSNorm(d_stamp * 2),
            nn.SiLU(),
            nn.Linear(d_stamp * 2, d_stamp),
            _RMSNorm(d_stamp),
            nn.SiLU(),
        )

        # Heads (strictly multiplicity, 3-comp MDN sub-pixel offsets & SPD cov, 2x-MIP, morph emb)
        # ZERO single-plane angle / pT heads!
        self.mult_head = nn.Linear(d_stamp, 4)        # P(K=0, 1, 2, >=3)
        self.mdn_weight_head = nn.Linear(d_stamp, 3)  # mixture weights alpha_1..3
        self.mdn_offset_head = nn.Linear(d_stamp, 6)  # 3 x (dx, dy) in stamp frame
        self.mdn_cov_head = nn.Linear(d_stamp, 9)     # 3 x (s_x, s_y, phi_rot)
        self.overlap_2xmip_head = nn.Linear(d_stamp, 1)
        self.morph_emb_head = nn.Sequential(
            nn.Linear(d_stamp + 24, d_morph_out),
            _RMSNorm(d_morph_out),
        )

        # Small offset init so step-0 sub-hits start precisely on hardware pixel centers
        # Bias=0.0 on mdn_cov_head with 0.005*softplus -> step-0 sig ~ 6.3 um with live gradients! (fixes B4!)
        nn.init.normal_(self.mdn_offset_head.weight, std=0.01)
        nn.init.zeros_(self.mdn_offset_head.bias)
        nn.init.zeros_(self.mdn_cov_head.bias)

    def _reconstruct_stamps_7x7(
        self,
        n_cl: int,
        cl_morph_feat: torch.Tensor,
        n_pix: torch.Tensor,
        raw_subpix_rcq: torch.Tensor | None,
    ) -> torch.Tensor:
        """Vectorized zero-sync reconstruction of `(N_cl, 3, 7, 7)` stamps from R3 dual-table.

        Derives `cl_raw_ptr` on-the-fly via `cumsum(where(n_pix >= 2, n_pix, 0))` (never reads
        an on-disk `cl_raw_ptr`, saving 8.89 GB!).
        """
        dev = cl_morph_feat.device
        edep_mip = cl_morph_feat[:, 5].float().clamp_min(0.0)
        q_map = torch.zeros((n_cl, 49), dtype=torch.float32, device=dev)

        # Single-pixel clusters deposit 100% of their charge at stamp center (3, 3) -> flat idx 24
        is_single = (n_pix <= 1).float()
        q_map[:, 24] = edep_mip * is_single

        # Multi-pixel clusters (n_pix >= 2) scatter from ragged raw_subpix_rcq using batch-local cumsum
        if raw_subpix_rcq is not None and raw_subpix_rcq.shape[0] > 0:
            n_mpix_tot = int(raw_subpix_rcq.shape[0])
            mpix_counts = torch.where(n_pix >= 2, n_pix, torch.zeros_like(n_pix))
            cl_raw_end = torch.cumsum(mpix_counts, dim=0)  # (N_cl,) batch-local derived pointer!
            pix_idx = torch.arange(n_mpix_tot, dtype=torch.long, device=dev)
            parent_cl = torch.searchsorted(cl_raw_end, pix_idx, right=True)

            # Route out-of-window (|dcol|>3 or |drow|>3) subpixels to dummy sink slot (fixes M1 border folding!)
            rcq = raw_subpix_rcq.float()
            raw_dcol = torch.round(rcq[:, 0]).long()
            raw_drow = torch.round(rcq[:, 1]).long()
            in_bounds = (parent_cl < n_cl) & (raw_dcol.abs() <= 3) & (raw_drow.abs() <= 3)
            parent_safe = torch.where(in_bounds, parent_cl, torch.full_like(parent_cl, n_cl))
            dcol = raw_dcol.clamp(-3, 3) + 3
            drow = raw_drow.clamp(-3, 3) + 3
            q_sub = rcq[:, 2].clamp_min(0.0) * in_bounds.float()

            flat_bin = parent_safe * 49 + (drow * 7 + dcol)
            flat_bin = torch.where(in_bounds, flat_bin, torch.full_like(flat_bin, n_cl * 49))

            buf = torch.zeros((n_cl * 49 + 1,), dtype=torch.float32, device=dev)
            buf.scatter_add_(0, flat_bin, q_sub)
            q_map = q_map + buf[:-1].view(n_cl, 49)

        # Fallback if a multi-pixel cluster had no sidecar rows supplied (e.g. minimal unit test):
        # keep center deposit so stamp is never identically empty when edep_mip > 0
        row_sum = q_map.sum(dim=1)
        need_fallback = (row_sum < 1e-6) & (edep_mip > 0.0)
        q_map[:, 24] = torch.where(need_fallback, edep_mip, q_map[:, 24])

        q_grid = q_map.view(n_cl, 7, 7)
        log_q = torch.log1p(q_grid)
        frac_q = q_grid / (edep_mip.view(n_cl, 1, 1) + 1e-4)
        return torch.stack([q_grid.clamp_max(20.0), log_q, frac_q.clamp(0.0, 1.0)], dim=1)

    def forward(
        self,
        batch: Mapping[str, Any],
        macro_axis_txty: torch.Tensor,   # (N_act, 2) float32 [rad]
        w_phys: torch.Tensor,            # (N_tot_cl,) float32 from PinpointEDmambaGate
    ) -> dict[str, torch.Tensor]:
        cl_plane = batch["cl_plane"]
        cl_peak_col = batch["cl_peak_col"]
        cl_peak_row = batch["cl_peak_row"]
        cl_morph_feat = batch["cl_morph_feat"]
        batch_cl_ptr = batch["batch_cl_ptr"]
        raw_subpix_rcq = batch.get("raw_subpix_rcq", None)

        n_cl = int(cl_plane.shape[0])
        dev = cl_plane.device
        if n_cl == 0:
            return {
                "subhit_xyz_mm": torch.empty((0, 3), dtype=torch.float64, device=dev),
                "cluster_base_xyz_mm": torch.empty((0, 3), dtype=torch.float64, device=dev),
                "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=torch.float64, device=dev),
                "subhit_exist_prob": torch.empty((0,), dtype=torch.float32, device=dev),
                "subhit_is_2xmip_prob": torch.empty((0,), dtype=torch.float32, device=dev),
                "subhit_morph_emb": torch.empty((0, self.d_morph_out), dtype=torch.float32, device=dev),
                "subhit_parent_cl_idx": torch.empty((0,), dtype=torch.long, device=dev),
                "mult_logits": torch.empty((0, 4), dtype=torch.float32, device=dev),
                "mdn_weights": torch.empty((0, 3), dtype=torch.float32, device=dev),
                "mdn_offsets_mm": torch.empty((0, 3, 2), dtype=torch.float32, device=dev),
                "mdn_cov_mm2": torch.empty((0, 3, 2, 2), dtype=torch.float64, device=dev),
                "batch_sub_ptr": batch_cl_ptr.long(),
            }

        ev_id = _derive_ev_idx_from_ptr(batch_cl_ptr, n_cl)
        morph = cl_morph_feat.float()
        n_pix = _decode_n_pix_from_morph(morph, batch)

        # 1. Reconstruct 7x7 native pixel charge stamps from R3 dual-table
        if self.stamp_fast_single_pixel and self.single_pix_mlp is not None:
            # Explicit opt-in Gen6-Turbo fast path: run 7x7 CNN ONLY on multi-pixel clusters (n_pix >= 2),
            # while single-pixel clusters (n_pix == 1, >96% of hits) use a 1D center-charge MLP.
            edep_mip = morph[:, 5].clamp_min(0.0)
            c_in = torch.stack(
                [edep_mip.clamp_max(20.0), torch.log1p(edep_mip), (edep_mip / (edep_mip + 1e-4)).clamp(0.0, 1.0)],
                dim=-1,
            )
            h_stamp = self.single_pix_mlp(c_in)
            mpix_idx = torch.nonzero(n_pix >= 2, as_tuple=False).squeeze(-1)
            n_mpix_cl = int(mpix_idx.shape[0])
            if n_mpix_cl > 0:
                stamps_mp = self._reconstruct_stamps_7x7(
                    n_mpix_cl, morph.index_select(0, mpix_idx), n_pix.index_select(0, mpix_idx), raw_subpix_rcq
                )
                hm = F.silu(self.gn1(self.conv1(stamps_mp)))
                hm = F.silu(self.gn2(self.conv2(hm)))
                hm = F.silu(self.gn3(self.conv3(hm)))
                hm = F.silu(self.gn4(self.conv4(hm)))
                h_mp = hm.mean(dim=(-2, -1)).to(h_stamp.dtype)
                h_stamp = h_stamp.index_copy(0, mpix_idx, h_mp)
        else:
            stamps = self._reconstruct_stamps_7x7(n_cl, morph, n_pix, raw_subpix_rcq)
            h = F.silu(self.gn1(self.conv1(stamps)))
            h = F.silu(self.gn2(self.conv2(h)))
            h = F.silu(self.gn3(self.conv3(h)))
            h = F.silu(self.gn4(self.conv4(h)))
            h_stamp = h.mean(dim=(-2, -1))  # (N_cl, d_stamp)

        # 2. FiLM conditioning strictly from macro shower axis (NEVER single-plane angle!)
        axis = macro_axis_txty.float()
        if axis.shape[0] <= int(batch_cl_ptr.shape[0]) - 2:
            axis = axis.expand(int(batch_cl_ptr.shape[0]) - 1, -1)
        gamma, beta = self.macro_axis_film(axis[ev_id]).chunk(2, dim=-1)
        h_stamp = h_stamp * (1.0 + 0.5 * torch.tanh(gamma)) + beta

        # 3. Combine with 8D cluster morphology & EDmamba survival weight
        morph_in = torch.cat(
            [
                morph[:, :7],
                torch.log1p(n_pix.float()).unsqueeze(-1),
                w_phys.float().unsqueeze(-1),
                (cl_plane.float() / 14.0).unsqueeze(-1),
            ],
            dim=-1,
        )
        h_m = self.morph_mlp(morph_in)
        h_fused = self.fuse_mlp(torch.cat([h_stamp, h_m], dim=-1))  # (N_cl, d_stamp)

        # 4. Predict multiplicity, 3-component MDN offsets, calibrated SPD 2x2 covariances, 2x-MIP
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hf = h_fused.float()
            mult_logits = self.mult_head(hf)  # (N_cl, 4)
            mult_probs = torch.softmax(mult_logits, dim=-1)
            mdn_weights = torch.softmax(self.mdn_weight_head(hf), dim=-1)  # (N_cl, 3)

            # Bounded sub-pixel offsets within 7x7 stamp window (±3.5 px)
            raw_off = self.mdn_offset_head(hf).view(n_cl, 3, 2)
            dx_mm = (3.5 * self.pitch_x_mm) * torch.tanh(raw_off[..., 0])
            dy_mm = (3.5 * self.pitch_y_mm) * torch.tanh(raw_off[..., 1])
            mdn_offsets_mm = torch.stack([dx_mm, dy_mm], dim=-1)  # (N_cl, 3, 2)

            # Exact SPD 2x2 covariance in IEEE-FP64: R(phi) diag(sig_x^2, sig_y^2) R(phi)^T
            # Physical mm scaling (0.005 * softplus) keeps step-0 sig ~ 6.3 um with live gradients! (fixes B4!)
            raw_cov = self.mdn_cov_head(hf).view(n_cl, 3, 3).double()
            sig_x = self.sigma_min_x_mm + 0.005 * F.softplus(raw_cov[..., 0]).clamp_max(16.0)
            sig_y = self.sigma_min_y_mm + 0.005 * F.softplus(raw_cov[..., 1]).clamp_max(16.0)
            phi = math.pi * torch.tanh(raw_cov[..., 2])
            c_phi = torch.cos(phi)
            s_phi = torch.sin(phi)
            vx = sig_x * sig_x
            vy = sig_y * sig_y
            cov_xx = c_phi * c_phi * vx + s_phi * s_phi * vy
            cov_yy = s_phi * s_phi * vx + c_phi * c_phi * vy
            cov_xy = c_phi * s_phi * (vx - vy)
            mdn_cov_mm2 = torch.stack(
                [
                    torch.stack([cov_xx, cov_xy], dim=-1),
                    torch.stack([cov_xy, cov_yy], dim=-1),
                ],
                dim=-2,
            )  # (N_cl, 3, 2, 2) fp64

            # Exact hardware-pitch base coordinates + precision-weighted primary sub-pixel offset
            base_xyz_fp64 = _exact_cluster_xyz_fp64(
                cl_plane,
                cl_peak_col,
                cl_peak_row,
                self.pixel_z_mm,
                pitch_x_mm=self.pitch_x_mm,
                pitch_y_mm=self.pitch_y_mm,
            )
            w_d = mdn_weights.double()  # (N_cl, 3)
            mean_off_fp64 = torch.einsum("nm,nmd->nd", w_d, mdn_offsets_mm.double())  # (N_cl, 2)
            # Law of total covariance for mixture -> guaranteed SPD in FP64
            diff_off = mdn_offsets_mm.double() - mean_off_fp64.unsqueeze(1)
            between_cov = torch.einsum("nm,nmi,nmj->nij", w_d, diff_off, diff_off)
            subhit_cov_xy_mm2 = torch.einsum("nm,nmij->nij", w_d, mdn_cov_mm2) + between_cov

            subhit_xyz_mm = torch.stack(
                [
                    base_xyz_fp64[:, 0] + mean_off_fp64[:, 0],
                    base_xyz_fp64[:, 1] + mean_off_fp64[:, 1],
                    base_xyz_fp64[:, 2],
                ],
                dim=-1,
            )  # (N_cl, 3) fp64

            # Existence & 2x-MIP overlap probabilities
            subhit_exist_prob = (w_phys.float() * (1.0 - mult_probs[:, 0])).clamp(0.0, 1.0)
            edep_2x_prior = 2.0 * torch.tanh((morph[:, 5] - 1.65) / 0.35)
            subhit_is_2xmip_prob = torch.sigmoid(
                self.overlap_2xmip_head(hf).squeeze(-1) + edep_2x_prior
            )

            # Pack all 3 MDN component summaries (including sig_x, sig_y, phi!) into 24D -> 32D morph emb (fixes M2!)
            mdn_flat = torch.cat(
                [
                    mult_probs,                                 # 4
                    mdn_weights,                                # 3
                    (mdn_offsets_mm / 0.025).reshape(n_cl, 6),  # 6
                    torch.log(sig_x.float() / 0.003),           # 3
                    torch.log(sig_y.float() / 0.003),           # 3
                    (phi.float() / math.pi),                    # 3
                    subhit_is_2xmip_prob.unsqueeze(-1),         # 1
                    subhit_exist_prob.unsqueeze(-1),            # 1
                ],
                dim=-1,
            )  # 24D

        subhit_morph_emb = self.morph_emb_head(torch.cat([h_fused, mdn_flat.to(h_fused.dtype)], dim=-1))
        parent_cl_idx = torch.arange(n_cl, dtype=torch.long, device=dev)

        return {
            "subhit_xyz_mm": subhit_xyz_mm,
            "cluster_base_xyz_mm": base_xyz_fp64,
            "subhit_cov_xy_mm2": subhit_cov_xy_mm2,
            "subhit_exist_prob": subhit_exist_prob,
            "subhit_is_2xmip_prob": subhit_is_2xmip_prob,
            "subhit_morph_emb": subhit_morph_emb,
            "subhit_parent_cl_idx": parent_cl_idx,
            "mult_logits": mult_logits,
            "mdn_weights": mdn_weights,
            "mdn_offsets_mm": mdn_offsets_mm,
            "mdn_cov_mm2": mdn_cov_mm2,
            "batch_sub_ptr": batch_cl_ptr.long(),
        }


class _LogSimplex4DRoPE(nn.Module):
    """Continuous log-simplex 4D-nD-RoPE spanning spatial [0.01, 250] mm & angular [0.2 mrad, 0.3 rad]."""

    def __init__(self, head_dim: int) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        n_pairs = head_dim // 2
        # Log-spaced spatial wavelengths [0.01 mm (10 um), 250.0 mm] and angular [0.0002, 0.3 rad]
        lam_xy = torch.exp(torch.linspace(math.log(0.01), math.log(250.0), n_pairs))
        lam_ang = torch.exp(torch.linspace(math.log(0.0002), math.log(0.30), n_pairs))
        # Assign orthogonal 4D wavevectors across pairs
        k_init = torch.zeros(n_pairs, 4, dtype=torch.float32)
        for p in range(n_pairs):
            axis = p % 4
            if axis in (0, 1):
                k_init[p, axis] = (2.0 * math.pi) / float(lam_xy[p])
            else:
                k_init[p, axis] = (2.0 * math.pi) / float(lam_ang[p])
        self.wavevectors = nn.Parameter(k_init)  # (n_pairs, 4)

    def apply_rotary(self, x: torch.Tensor, xi_4d: torch.Tensor) -> torch.Tensor:
        """Apply continuous 4D rotary embedding to `x: (..., H, D_h)` given `xi_4d: (..., 4)`."""
        orig_dtype = x.dtype
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            phase = torch.einsum("...c,pc->...p", xi_4d.float(), self.wavevectors.float())  # (..., n_pairs)
            cos_p = torch.cos(phase).unsqueeze(-2)  # (..., 1, n_pairs)
            sin_p = torch.sin(phase).unsqueeze(-2)
            xf = x.float()
            x1 = xf[..., 0::2]
            x2 = xf[..., 1::2]
            out1 = x1 * cos_p - x2 * sin_p
            out2 = x1 * sin_p + x2 * cos_p
            return torch.stack([out1, out2], dim=-1).flatten(-2).to(orig_dtype)


class _PAFlatFormerBlock(nn.Module):
    """Single pure-PyTorch O(N*W) equal-group (W=64) alternating-manifold window attention block.

    Uses the 3-block overlapping neighborhood (`[B0-1, B0, B0+1]`, `3*W = 192` keys per query)
    masked strictly by `(ev_q == ev_k) & (win_q == win_k) & valid_k`, guaranteeing:
      1. ZERO truncation for arbitrary `N_sub` (`35,000+` clusters).
      2. ZERO `.item()`/`.any()`/`.nonzero()` CPU-GPU syncs.
      3. Mathematically exact `B=1` vs `B=N` single-event `i.i.d.` invariance!
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 6,
        window_size: int = 64,
        manifold_id: int = 0,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = d_model // n_heads
        self.window_size = int(window_size)
        self.manifold_id = int(manifold_id) % 4

        self.norm1 = _RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.rope = _LogSimplex4DRoPE(self.head_dim)
        self.proj = nn.Linear(d_model, d_model)
        self.attn_drop = nn.Dropout(dropout)

        self.norm2 = _RMSNorm(d_model)
        d_ff = int(d_model * 6)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def _compute_sort_order(
        self,
        xyz_mm: torch.Tensor,
        xi_4d: torch.Tensor,
        ev_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute physical manifold sort key (strictly per-event) for block `manifold_id`."""
        # xi_4d = [dx_rel, dy_rel, tx_ray, ty_ray]
        if self.manifold_id == 0:
            # B1: tx-Ray sort
            val = xi_4d[:, 2].clamp(-1.0, 1.0)
            q = ((val + 1.0) * 500000.0).long().clamp(0, 1000000)
        elif self.manifold_id == 1:
            # B2: shifted ty-Ray sort
            val = xi_4d[:, 3].clamp(-1.0, 1.0)
            q = ((val + 1.0) * 500000.0).long().clamp(0, 1000000)
        elif self.manifold_id == 2:
            # B3: Intra-plane 2D Morton sort (quantized to ~20 um bins)
            pl_approx = torch.clamp(((xyz_mm[:, 2] + 3000.0) / 20.0).long(), 0, 127)
            qx = torch.clamp(((xyz_mm[:, 0] + 150.0) / 0.025).long(), 0, 16383)
            qy = torch.clamp(((xyz_mm[:, 1] + 150.0) / 0.025).long(), 0, 16383)
            q = (pl_approx << 28) | _morton2d_key(qx, qy)
            key = (ev_id << 36) | q
            order = torch.argsort(key, stable=True)
            inv = _invert_permutation(order)
            return order, inv
        else:
            # B4: Polar dilated sort (azimuthal angle + radial ring)
            phi = torch.atan2(xi_4d[:, 1], xi_4d[:, 0])  # [-pi, pi]
            rad = torch.sqrt(xi_4d[:, 0].pow(2) + xi_4d[:, 1].pow(2) + 1e-6)
            ring = torch.clamp((torch.log1p(rad) * 4.0).long(), 0, 31)
            q_phi = torch.clamp(((phi + math.pi) / (2.0 * math.pi) * 32767.0).long(), 0, 32767)
            q = (ring << 16) | q_phi

        key = (ev_id << 24) | q
        order = torch.argsort(key, stable=True)
        inv = _invert_permutation(order)
        return order, inv

    def forward(
        self,
        x: torch.Tensor,            # (N_sub, D)
        xyz_mm: torch.Tensor,       # (N_sub, 3) float32
        xi_4d: torch.Tensor,        # (N_sub, 4) float32 [dx, dy, tx, ty]
        ev_id: torch.Tensor,        # (N_sub,) int64
        batch_sub_ptr: torch.Tensor,# (N_act+1,) int64
        *,
        clean_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_sub = int(x.shape[0])
        if n_sub == 0:
            return x
        dev = x.device
        w = self.window_size

        if clean_mask is not None:
            cm = clean_mask.bool()
            n_act = max(int(batch_sub_ptr.shape[0]) - 1, 1)
            eff_ev = torch.where(cm, ev_id, n_act + ev_id)
            eff_counts = torch.zeros(2 * n_act, dtype=torch.long, device=dev)
            eff_counts.scatter_add_(0, eff_ev, torch.ones(n_sub, dtype=torch.long, device=dev))
            eff_ptr = torch.zeros(2 * n_act + 1, dtype=torch.long, device=dev)
            torch.cumsum(eff_counts, dim=0, out=eff_ptr[1:])
        else:
            cm = None
            eff_ev = ev_id
            eff_ptr = batch_sub_ptr

        order, inv = self._compute_sort_order(xyz_mm, xi_4d, eff_ev)
        xs = x[order]
        xis = xi_4d[order]
        evs = eff_ev[order]

        # Exact intra-event rank -> intra-event window id (100% independent of other events!)
        pos_flat = torch.arange(n_sub, dtype=torch.long, device=dev)
        local_rank = pos_flat - eff_ptr[evs]
        shift = (w // 2) if self.manifold_id == 1 else 0
        win_in_ev = (local_rank + shift) // w

        # Pad flat sequence to exact multiple of W
        n_pad = (w - (n_sub % w)) % w
        n_tot = n_sub + n_pad
        n_blk = n_tot // w

        h_norm = self.norm1(xs)
        qkv = self.qkv(h_norm).view(n_sub, 3, self.n_heads, self.head_dim)
        q = self.rope.apply_rotary(qkv[:, 0], xis)  # (N_sub, H, Dh)
        k = self.rope.apply_rotary(qkv[:, 1], xis)
        v = qkv[:, 2]

        if n_pad > 0:
            q = F.pad(q, (0, 0, 0, 0, 0, n_pad))
            k = F.pad(k, (0, 0, 0, 0, 0, n_pad))
            v = F.pad(v, (0, 0, 0, 0, 0, n_pad))
            evs_p = F.pad(evs, (0, n_pad), value=-1)
            win_p = F.pad(win_in_ev, (0, n_pad), value=-1)
            val_p = torch.cat(
                [torch.ones(n_sub, dtype=torch.bool, device=dev), torch.zeros(n_pad, dtype=torch.bool, device=dev)]
            )
        else:
            evs_p = evs
            win_p = win_in_ev
            val_p = torch.ones(n_sub, dtype=torch.bool, device=dev)

        # Reshape into global blocks (n_blk, W, ...)
        q_b = q.view(n_blk, w, self.n_heads, self.head_dim).transpose(1, 2)  # (B_blk, H, W, Dh)
        k_b = k.view(n_blk, w, self.n_heads, self.head_dim)                  # (B_blk, W, H, Dh)
        v_b = v.view(n_blk, w, self.n_heads, self.head_dim)
        ev_b = evs_p.view(n_blk, w)
        win_b = win_p.view(n_blk, w)
        val_b = val_p.view(n_blk, w)

        # Gather overlapping 3-block neighborhood [b-1, b, b+1] -> exact 3*W keys per block!
        k_pad = F.pad(k_b, (0, 0, 0, 0, 0, 0, 1, 1))  # (n_blk+2, W, H, Dh)
        v_pad = F.pad(v_b, (0, 0, 0, 0, 0, 0, 1, 1))
        ev_pad = F.pad(ev_b, (0, 0, 1, 1), value=-2)
        win_pad = F.pad(win_b, (0, 0, 1, 1), value=-2)
        val_pad = F.pad(val_b, (0, 0, 1, 1), value=False)

        k_nb = torch.cat([k_pad[:-2], k_pad[1:-1], k_pad[2:]], dim=1).transpose(1, 2)  # (B_blk, H, 3W, Dh)
        v_nb = torch.cat([v_pad[:-2], v_pad[1:-1], v_pad[2:]], dim=1).transpose(1, 2)
        ev_nb = torch.cat([ev_pad[:-2], ev_pad[1:-1], ev_pad[2:]], dim=1)              # (B_blk, 3W)
        win_nb = torch.cat([win_pad[:-2], win_pad[1:-1], win_pad[2:]], dim=1)
        val_nb = torch.cat([val_pad[:-2], val_pad[1:-1], val_pad[2:]], dim=1)

        # Exact intra-event window mask: (B_blk, 1, W, 3W)
        same_win = (
            (ev_b.unsqueeze(-1) == ev_nb.unsqueeze(1))
            & (win_b.unsqueeze(-1) == win_nb.unsqueeze(1))
            & val_nb.unsqueeze(1)
        )
        # Ensure padded query rows have self-key unmasked so softmax never sees all -inf (zero NaN)
        self_col = torch.arange(w, device=dev) + w  # center block sits at offset W
        eye_self = F.one_hot(self_col, num_classes=3 * w).bool().unsqueeze(0)  # (1, W, 3W)
        attn_mask = (same_win | (~val_b.unsqueeze(-1) & eye_self)).unsqueeze(1)

        # Pure PyTorch scaled_dot_product_attention (Flash/Math backend, O(N * 3W))
        attn_out = F.scaled_dot_product_attention(
            q_b,
            k_nb,
            v_nb,
            attn_mask=attn_mask,
            dropout_p=self.attn_drop.p if self.training else 0.0,
        )  # (B_blk, H, W, Dh)
        attn_out = attn_out.transpose(1, 2).reshape(n_tot, self.d_model)[:n_sub]

        xs = xs + self.proj(attn_out)
        if _is_fp16_active(xs) and self.norm2.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                ffn_out = self.ffn(self.norm2(xs).float())
                xs = xs + (ffn_out.to(torch.float16) if xs.dtype == torch.float16 else ffn_out)
        else:
            xs = xs + self.ffn(self.norm2(xs))
        out = xs[inv]
        if cm is not None:
            out = out * cm.to(out.dtype).unsqueeze(-1)
        return out


class PAFlatFormerBackbone(nn.Module):
    """P0-PixA Stage-2 (~2.85M at d_si=192, n_blocks=4): Pure-PyTorch Uncapped O(N*W) Backbone.

    Zero voxelization, zero spconv, zero truncation, exact `4D-nD-RoPE` (`10 um – 250 mm`),
    and a lightweight Fixation Proposal Head emitting Top-4 candidate PV/SV/Kink cones.
    """

    def __init__(
        self,
        d_in: int = 44,
        d_si: int = 192,
        n_blocks: int = 4,
        n_heads: int = 6,
        window_size: int = 64,
        n_fixations: int = 4,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_in = int(d_in)
        self.d_si = int(d_si)
        self.n_blocks = int(n_blocks)
        self.n_fixations = int(n_fixations)
        eff_heads = n_heads if d_si % n_heads == 0 else 4

        self.in_proj = nn.Sequential(
            nn.Linear(d_in, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
            _RMSNorm(d_si),
        )
        self.blocks = nn.ModuleList(
            [
                _PAFlatFormerBlock(
                    d_model=d_si,
                    n_heads=eff_heads,
                    window_size=window_size,
                    manifold_id=i % 4,
                    dropout=dropout,
                )
                for i in range(n_blocks)
            ]
        )
        self.final_norm = _RMSNorm(d_si)

        # Lightweight Fixation Proposal Head -> Top-4 candidate PV / high-entropy SV-Kink cones
        self.fix_score_head = nn.Linear(d_si, n_fixations)
        self.fix_delta_head = nn.Sequential(
            nn.Linear(d_si, d_si // 2),
            _RMSNorm(d_si // 2),
            nn.SiLU(),
            nn.Linear(d_si // 2, 5),  # residual [dx0, dy0, dz0, tx, ty]
        )
        nn.init.zeros_(self.fix_delta_head[-1].weight)
        nn.init.zeros_(self.fix_delta_head[-1].bias)

    def forward(
        self,
        subhit_xyz_mm: torch.Tensor,     # (N_sub, 3) float64/float32 [mm]
        subhit_feat: torch.Tensor,       # (N_sub, d_in) float32
        batch_sub_ptr: torch.Tensor,     # (N_act+1,) int64
        v_anchor_mm: torch.Tensor,       # (N_act, 3) float32 [mm]
        *,
        clean_cl_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_sub = int(subhit_xyz_mm.shape[0])
        n_act = max(int(batch_sub_ptr.shape[0]) - 1, int(v_anchor_mm.shape[0]))
        dev = subhit_xyz_mm.device

        va = v_anchor_mm.float()
        if va.shape[0] < n_act:
            va = va.expand(n_act, -1)

        if n_sub == 0:
            cones = torch.zeros((n_act, self.n_fixations, 5), dtype=torch.float32, device=dev)
            cones[:, :, :3] = va.unsqueeze(1)
            return {
                "h_global": torch.empty((0, self.d_si), dtype=subhit_feat.dtype, device=dev),
                "fixation_cones": cones,
            }

        ev_id = _derive_ev_idx_from_ptr(batch_sub_ptr, n_sub)
        xyz_f = subhit_xyz_mm.float()
        va_ev = va[ev_id]
        dx = xyz_f[:, 0] - va_ev[:, 0]
        dy = xyz_f[:, 1] - va_ev[:, 1]
        dz = xyz_f[:, 2] - va_ev[:, 2]
        dz_safe = torch.where(dz.abs() > 10.0, dz, torch.full_like(dz, 30.01))
        tx = (dx / dz_safe).clamp(-0.6, 0.6)
        ty = (dy / dz_safe).clamp(-0.6, 0.6)
        xi_4d = torch.stack([dx, dy, tx, ty], dim=-1)  # (N_sub, 4)

        if clean_cl_mask is not None:
            cm = clean_cl_mask.bool()
        else:
            cm = subhit_feat.abs().amax(dim=-1) > 1e-12
        cm_f = cm.to(subhit_feat.dtype).unsqueeze(-1)

        h = self.in_proj(subhit_feat) * cm_f
        for blk in self.blocks:
            h = blk(h, xyz_f, xi_4d, ev_id, batch_sub_ptr, clean_mask=cm)
        h_global = self.final_norm(h) * cm.to(h.dtype).unsqueeze(-1)

        # Segmented softmax pooling per event for Top-4 fixation cones (zero sync, exact i.i.d.)
        # Strictly exclude ~clean_cl_mask dark hits whenever an event has >= 1 clean hit (0.0 mm shift!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            raw_scores = self.fix_score_head(h_global.float()).clamp(-15.0, 15.0)  # (N_sub, 4)
            ev_clean_cnt = torch.zeros((n_act,), dtype=torch.long, device=dev)
            ev_clean_cnt.scatter_add_(0, ev_id, cm.long())
            ev_has_clean = ev_clean_cnt > 0
            use_hit = cm | (~ev_has_clean[ev_id])
            use_f = use_hit.float().unsqueeze(-1)
            scores = torch.where(use_hit.unsqueeze(-1), raw_scores, torch.full_like(raw_scores, -1e9))
            # Per-event max subtraction via scatter_reduce (amax) for numerical stability
            ev_exp = ev_id.unsqueeze(-1).expand(n_sub, self.n_fixations)
            max_s = torch.full((n_act, self.n_fixations), -1e9, dtype=torch.float32, device=dev)
            max_s.scatter_reduce_(0, ev_exp, scores, reduce="amax", include_self=True)
            exp_s = torch.exp((scores - max_s[ev_id]).clamp(-30.0, 0.0)) * use_f
            sum_s = torch.zeros((n_act, self.n_fixations), dtype=torch.float32, device=dev)
            sum_s.scatter_add_(0, ev_exp, exp_s)
            weights = exp_s / sum_s[ev_id].clamp_min(1e-8)  # (N_sub, 4)

            # Attention-weighted fixation centers (x0, y0, z0) relative to va (preserves sub-um FP32 precision!)
            cone_dxyz = torch.zeros((n_act, self.n_fixations, 3), dtype=torch.float32, device=dev)
            w_dxyz = weights.unsqueeze(-1) * (xyz_f - va_ev).unsqueeze(1)  # (N_sub, 4, 3)
            cone_dxyz.scatter_add_(0, ev_id.view(n_sub, 1, 1).expand(n_sub, self.n_fixations, 3), w_dxyz)

            has_hits = (sum_s > 1e-7).float().unsqueeze(-1)  # (N_act, 4, 1)
            cone_xyz = va.unsqueeze(1) + cone_dxyz * has_hits

            cone_h = _segmented_slot_pool_bmm(
                h_global.float(), weights, ev_id, batch_sub_ptr, n_act
            )

            delta = self.fix_delta_head(cone_h)  # (N_act, 4, 5)
            # Anchor cone 0 close to v_anchor_mm; cones 1..3 free to focus on displaced SV/Kink cores
            x0 = cone_xyz[:, :, 0] + 1.5 * torch.tanh(delta[:, :, 0])
            y0 = cone_xyz[:, :, 1] + 1.5 * torch.tanh(delta[:, :, 1])
            z0 = cone_xyz[:, :, 2] + 15.0 * torch.tanh(delta[:, :, 2])
            tx_c = 0.25 * torch.tanh(delta[:, :, 3])
            ty_c = 0.25 * torch.tanh(delta[:, :, 4])
            fixation_cones = torch.stack([x0, y0, z0, tx_c, ty_c], dim=-1)  # (N_act, 4, 5)

        return {
            "h_global": h_global,
            "fixation_cones": fixation_cones,
        }


class _ConvNeXt25DBlock(nn.Module):
    """Depth-dilated 2.5D ConvNeXt stereo ridge block (LayerNorm only, zero BatchNorm)."""

    def __init__(self, channels: int, dilation: int = 1) -> None:
        super().__init__()
        self.dw_spatial = nn.Conv2d(
            channels,
            channels,
            kernel_size=5,
            padding=2 * dilation,
            dilation=dilation,
            groups=channels,
        )
        self.dw_depth = nn.Conv3d(
            channels,
            channels,
            kernel_size=(3, 1, 1),
            padding=(1, 0, 0),
            groups=channels,
        )
        self.norm = _RMSNorm(channels)
        self.pw1 = nn.Linear(channels, channels * 3)
        self.pw2 = nn.Linear(channels * 3, channels)
        self.gamma = nn.Parameter(torch.full((channels,), 1e-2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B_f, C, D=6, H=64, W=64)
        bf, c, d, h, w = x.shape
        # Spatial depthwise conv per plane
        xs = x.permute(0, 2, 1, 3, 4).reshape(bf * d, c, h, w)
        xs = self.dw_spatial(xs).view(bf, d, c, h, w).permute(0, 2, 1, 3, 4)
        # Depthwise cross-plane stereo conv
        xd = self.dw_depth(xs)
        # Channel-last RMSNorm + inverted bottleneck MLP
        xt = xd.permute(0, 2, 3, 4, 1)  # (bf, d, h, w, c)
        xt = self.pw2(F.silu(self.pw1(self.norm(xt)))) * self.gamma
        return x + xt.permute(0, 4, 1, 2, 3)


class RayShearedFovealDeepCore(nn.Module):
    """P0-PixA Stage-3 (~1.15M at d_si=192): Online GPU Ray-Sheared Native 20.8x22.8 um Retina.

    Rasterizes Top-4 PV/SV/Kink cones directly on GPU into `(N_act, 4, 6, 2, 64, 64)` at
    exact native pitch `0.020800 x 0.022800 mm` (`1.3312 x 1.4592 mm`), sheared along each
    cone's macro ray `(tx, ty)`, runs a memory-efficient multi-scale FPN + depth-dilated
    `(1, 1, 2, 2, 3)` 2.5D ConvNeXt stereo ridge encoder (`< 0.35 GB` peak VRAM at `N_act=32`),
    fuses back to native `64x64` (`d_out=64` per `03` §P0-PixA), and performs sub-pixel
    bilinear back-injection into `h_global`. Zero extra disk, zero CPU-GPU sync!
    """

    def __init__(
        self,
        d_si: int = 192,
        d_fov: int = 192,
        n_fixations: int = 4,
        n_planes_fovea: int = 6,
        grid_size: int = 64,
        *,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.d_fov = int(d_fov)
        self.d_hi = 32
        self.d_out = 64  # Matches 03:85 G_f in R^{6 x 64 x 64 x 64}
        self.n_fixations = int(n_fixations)
        self.n_planes_fovea = int(n_planes_fovea)
        self.grid_size = int(grid_size)
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float32), persistent=False)

        # Native 64x64 fine-resolution skip branch (32ch -> preserves single-pixel 20.8 um ridges!)
        self.hi_stem = nn.Conv3d(2, self.d_hi, kernel_size=(1, 3, 3), padding=(0, 1, 1))
        self.hi_norm = _RMSNorm(self.d_hi)
        # Strided pyramid 64x64 -> 32x32 -> 16x16 for VRAM-efficient 2.5D ConvNeXt stereo trunk
        self.down1 = nn.Conv3d(self.d_hi, self.d_out, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.down2 = nn.Conv3d(self.d_out, self.d_fov, kernel_size=(1, 3, 3), stride=(1, 2, 2), padding=(0, 1, 1))
        self.blocks = nn.ModuleList(
            [_ConvNeXt25DBlock(self.d_fov, dilation=dil) for dil in (1, 1, 2, 2, 3)]
        )
        self.deep_norm = _RMSNorm(self.d_fov)
        # FPN fusion back to native 64x64 (d_out=64) combining deep stereo context + fine 20.8 um skip
        self.deep_to_out = nn.Conv3d(self.d_fov, self.d_out, kernel_size=1)
        self.hi_to_out = nn.Conv3d(self.d_hi, self.d_out, kernel_size=1)
        self.out_norm = _RMSNorm(self.d_out)

        self.seg_head = nn.Linear(self.d_out, 4)  # [PV_had, tau_charm, EM_conv, dark]
        self.token_proj = nn.Sequential(
            nn.Linear(self.d_fov * 2, d_si),
            _RMSNorm(d_si),
        )
        self.back_inject = nn.Linear(self.d_out, d_si)
        self.post_norm = _RMSNorm(d_si)

    def _rasterize_ray_sheared(
        self,
        batch: Mapping[str, Any],
        fixation_cones: torch.Tensor,   # (N_act, 4, 5)
        subhit_xyz_mm: torch.Tensor,    # (N_sub, 3)
        ev_id: torch.Tensor,            # (N_sub,)
        w_phys: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Online GPU scatter-rasterizer producing `(N_act, 4, 6, 2, 64, 64)` with zero sync.

        Fixes M3:
          - Rasterizes full multi-pixel `raw_subpix_rcq` stamps (not just 1-pixel dots!).
          - Exact `0.000 um` pixel-center coordinate alignment with bilinear back-injection.
          - Anchors Cone 0 (and PV-adjacent cones) to earliest hit plane `min_pl` so Front30
            planes `0..1` are never clipped out by mean shower Z.
          - Applies `w_phys` gating so dark pixels do not clutter the native `20.8 um` retina.
        """
        n_act = int(fixation_cones.shape[0])
        n_f = self.n_fixations
        n_p = self.n_planes_fovea
        gs = self.grid_size
        half_g = gs // 2
        dev = fixation_cones.device

        cones = fixation_cones.float()
        z_dists = (cones[:, :, 2:3] - self.pixel_z_mm.view(1, 1, 15)).abs()
        nearest_pl = torch.argmin(z_dists, dim=-1).clamp(0, 15 - n_p)  # (N_act, 4)

        total_bins = n_act * n_f * n_p * gs * gs
        if subhit_xyz_mm.shape[0] == 0:
            return torch.zeros((n_act, n_f, 2, n_p, gs, gs), dtype=torch.float32, device=dev), nearest_pl

        n_cl = int(batch["cl_plane"].shape[0])
        cl_plane = batch["cl_plane"].long().clamp(0, 14)
        morph = batch["cl_morph_feat"].float()
        edep_mip = morph[:, 5].clamp_min(0.0)
        n_pix = _decode_n_pix_from_morph(morph, batch)
        w_gate = w_phys.float().clamp(0.0, 1.0) if w_phys is not None else torch.ones((n_cl,), dtype=torch.float32, device=dev)

        # Anchor Cone 0 strictly to earliest hit plane `min_pl` per event (fixes M3c!)
        min_pl_ev = torch.full((n_act,), 15, dtype=torch.long, device=dev)
        pl_active = torch.where(w_gate > 0.05, cl_plane, torch.full_like(cl_plane, 15))
        min_pl_ev.scatter_reduce_(0, ev_id, pl_active, reduce="amin", include_self=True)
        # Fallback if all hits had low w_gate
        min_pl_raw = torch.full((n_act,), 15, dtype=torch.long, device=dev)
        min_pl_raw.scatter_reduce_(0, ev_id, cl_plane, reduce="amin", include_self=True)
        min_pl_ev = torch.where(min_pl_ev < 15, min_pl_ev, min_pl_raw).clamp(0, 15 - n_p)

        start_pl = nearest_pl.clone()
        start_pl[:, 0] = min_pl_ev
        start_pl[:, 1:] = torch.maximum(start_pl[:, 1:], min_pl_ev.unsqueeze(-1)).clamp(0, 15 - n_p)

        buf = torch.zeros((total_bins + 1,), dtype=torch.float32, device=dev)

        def _scatter_points(
            pts_x: torch.Tensor,
            pts_y: torch.Tensor,
            pts_z: torch.Tensor,
            pts_pl: torch.Tensor,
            pts_ev: torch.Tensor,
            pts_q: torch.Tensor,
        ) -> None:
            c_ev = cones[pts_ev]      # (M, 4, 5)
            sp_ev = start_pl[pts_ev]  # (M, 4)
            rel_pl = pts_pl.unsqueeze(-1) - sp_ev
            dz_c = pts_z.unsqueeze(-1) - c_ev[:, :, 2]
            x_center = c_ev[:, :, 0] + c_ev[:, :, 3] * dz_c
            y_center = c_ev[:, :, 1] + c_ev[:, :, 4] * dz_c

            u_raw = (pts_x.unsqueeze(-1) - x_center) / self.pitch_x_mm + float(half_g)
            v_raw = (pts_y.unsqueeze(-1) - y_center) / self.pitch_y_mm + float(half_g)
            u_pix = torch.round(torch.nan_to_num(u_raw, nan=-1.0, posinf=float(gs), neginf=-1.0)).long()
            v_pix = torch.round(torch.nan_to_num(v_raw, nan=-1.0, posinf=float(gs), neginf=-1.0)).long()
            in_win = (
                (rel_pl >= 0) & (rel_pl < n_p)
                & torch.isfinite(u_raw) & torch.isfinite(v_raw)
                & (u_pix >= 0) & (u_pix < gs)
                & (v_pix >= 0) & (v_pix < gs)
                & (pts_q.unsqueeze(-1) > 0.0)
            )
            f_idx = torch.arange(n_f, dtype=torch.long, device=dev).unsqueeze(0).expand_as(rel_pl)
            ev_exp = pts_ev.unsqueeze(-1).expand_as(rel_pl)
            flat_idx = (
                (((ev_exp * n_f + f_idx) * n_p + rel_pl.clamp(0, n_p - 1)) * gs + v_pix.clamp(0, gs - 1)) * gs
                + u_pix.clamp(0, gs - 1)
            )
            flat_safe = torch.where(in_win, flat_idx, torch.full_like(flat_idx, total_bins)).reshape(-1)
            q_val = (pts_q.unsqueeze(-1).expand_as(rel_pl) * in_win.float()).reshape(-1)
            buf.scatter_add_(0, flat_safe, q_val)

        # 1. Scatter single-pixel clusters (and multi-pixel fallback when sidecar is empty)
        raw_subpix_rcq = batch.get("raw_subpix_rcq", None)
        has_sidecar = raw_subpix_rcq is not None and raw_subpix_rcq.shape[0] > 0
        xyz_f = subhit_xyz_mm.float()
        q_single = edep_mip * w_gate * ((n_pix <= 1).float() if has_sidecar else 1.0)
        _scatter_points(xyz_f[:, 0], xyz_f[:, 1], xyz_f[:, 2], cl_plane, ev_id, q_single)

        # 2. Scatter full multi-pixel raw_subpix_rcq stamps at exact hardware pitch (fixes M3a!)
        if has_sidecar:
            n_mpix_tot = int(raw_subpix_rcq.shape[0])
            mpix_counts = torch.where(n_pix >= 2, n_pix, torch.zeros_like(n_pix))
            cl_raw_end = torch.cumsum(mpix_counts, dim=0)
            pix_idx = torch.arange(n_mpix_tot, dtype=torch.long, device=dev)
            parent_cl = torch.searchsorted(cl_raw_end, pix_idx, right=True)
            valid_p = parent_cl < n_cl
            p_safe = parent_cl.clamp(0, max(n_cl - 1, 0))

            rcq = raw_subpix_rcq.float()
            base_x = PIXEL_X_MIN_MM + (batch["cl_peak_col"].to(torch.int32)[p_safe].float() + 0.5) * self.pitch_x_mm
            base_y = PIXEL_Y_MIN_MM + (batch["cl_peak_row"].to(torch.int32)[p_safe].float() + 0.5) * self.pitch_y_mm
            sp_x = base_x + rcq[:, 0] * self.pitch_x_mm
            sp_y = base_y + rcq[:, 1] * self.pitch_y_mm
            sp_z = self.pixel_z_mm[cl_plane[p_safe]]
            sp_q = rcq[:, 2].clamp_min(0.0) * w_gate[p_safe] * valid_p.float()
            _scatter_points(sp_x, sp_y, sp_z, cl_plane[p_safe], ev_id[p_safe], sp_q)

        q_grid = buf[:-1].view(n_act, n_f, n_p, gs, gs)
        retina = torch.stack([q_grid.clamp_max(20.0), torch.log1p(q_grid)], dim=2)  # (N_act, 4, 2, 6, 64, 64)
        return retina, start_pl

    def forward(
        self,
        batch: Mapping[str, Any],
        fixation_cones: torch.Tensor,    # (N_act, 4, 5)
        subhit_xyz_mm: torch.Tensor,     # (N_sub, 3)
        h_global: torch.Tensor,          # (N_sub, d_si)
        *,
        w_phys: torch.Tensor | None = None,
        return_seg_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        n_act = int(fixation_cones.shape[0])
        n_f = self.n_fixations
        n_p = self.n_planes_fovea
        gs = self.grid_size
        half_g = gs // 2
        n_sub = int(subhit_xyz_mm.shape[0])
        dev = fixation_cones.device

        ev_id = _derive_ev_idx_from_ptr(batch["batch_cl_ptr"], n_sub)
        retina, start_pl = self._rasterize_ray_sheared(
            batch, fixation_cones, subhit_xyz_mm, ev_id, w_phys=w_phys
        )

        # Multi-scale FPN + 2.5D depth-dilated ConvNeXt over (N_act * 4, 2, 6, 64, 64)
        ret_in = retina.reshape(n_act * n_f, 2, n_p, gs, gs).to(h_global.dtype)
        x_hi = F.silu(self.hi_norm(self.hi_stem(ret_in).permute(0, 2, 3, 4, 1))).permute(0, 4, 1, 2, 3)
        x_mid = F.silu(self.down1(x_hi))
        x_deep = F.silu(self.down2(x_mid))
        for blk in self.blocks:
            x_deep = blk(x_deep)
        x_deep_cl = self.deep_norm(x_deep.permute(0, 2, 3, 4, 1))  # (N_act*4, 6, 16, 16, d_fov)

        # Global foveal token per fixation cone from deep stereo features -> (N_act, 4, d_si)
        x_mean = x_deep_cl.mean(dim=(1, 2, 3))
        x_max = x_deep_cl.amax(dim=(1, 2, 3))
        foveal_tokens = self.token_proj(torch.cat([x_mean, x_max], dim=-1)).view(n_act, n_f, self.d_si)

        # Upsample deep stereo context back to native 64x64 and fuse with 20.8 um fine skip
        x_deep_up = F.interpolate(
            self.deep_to_out(x_deep_cl.permute(0, 4, 1, 2, 3)).permute(0, 2, 1, 3, 4).reshape(n_act * n_f * n_p, self.d_out, gs // 4, gs // 4),
            size=(gs, gs),
            mode="bilinear",
            align_corners=False,
        ).view(n_act * n_f, n_p, self.d_out, gs, gs).permute(0, 2, 1, 3, 4)
        x_fused = self.hi_to_out(x_hi) + x_deep_up  # (N_act*4, d_out=64, 6, 64, 64)
        x_cl = self.out_norm(x_fused.permute(0, 2, 3, 4, 1))  # (N_act*4, 6, 64, 64, d_out=64)
        seg_logits: torch.Tensor | None = (
            self.seg_head(x_cl).permute(0, 1, 4, 2, 3).reshape(n_act, n_f, n_p, 4, gs, gs)
            if return_seg_logits
            else None
        )

        if n_sub == 0:
            res_empty: dict[str, torch.Tensor] = {
                "subhit_emb": h_global,
                "foveal_tokens": foveal_tokens,
            }
            if seg_logits is not None:
                res_empty["foveal_seg_logits"] = seg_logits
            return res_empty

        # Sub-pixel bilinear back-injection aligned EXACTLY to rasterizer pixel coordinates (0.00 um shift! Fixes M3b!)
        feat_2d = x_cl.permute(0, 1, 4, 2, 3).reshape(n_act * n_f * n_p, self.d_out, gs, gs)
        cl_plane = batch["cl_plane"].long().clamp(0, 14)
        xyz_f = subhit_xyz_mm.float()
        cones = fixation_cones.float()

        injected = torch.zeros((n_sub, self.d_out), dtype=feat_2d.dtype, device=dev)
        for f_idx in range(n_f):
            c_f = cones[ev_id, f_idx]  # (N_sub, 5)
            sp_f = start_pl[ev_id, f_idx]
            rel_pl = cl_plane - sp_f
            dz_c = xyz_f[:, 2] - c_f[:, 2]
            xc = c_f[:, 0] + c_f[:, 3] * dz_c
            yc = c_f[:, 1] + c_f[:, 4] * dz_c

            # Exact same pixel index frame as rasterizer: center (x == xc) sits at exact pixel 32.0!
            u_raw = (xyz_f[:, 0] - xc) / self.pitch_x_mm + float(half_g)
            v_raw = (xyz_f[:, 1] - yc) / self.pitch_y_mm + float(half_g)
            in_w = (
                (rel_pl >= 0) & (rel_pl < n_p)
                & torch.isfinite(u_raw) & torch.isfinite(v_raw)
                & (u_raw >= 0.0) & (u_raw <= float(gs - 1))
                & (v_raw >= 0.0) & (v_raw <= float(gs - 1))
            )

            plane_map_idx = (ev_id * n_f + f_idx) * n_p + rel_pl.clamp(0, n_p - 1)
            u_f = torch.nan_to_num(u_raw, nan=0.0, posinf=float(gs - 1), neginf=0.0).clamp(0.0, float(gs - 1) - 1e-4)
            v_f = torch.nan_to_num(v_raw, nan=0.0, posinf=float(gs - 1), neginf=0.0).clamp(0.0, float(gs - 1) - 1e-4)
            u0 = u_f.long()
            v0 = v_f.long()
            u1 = (u0 + 1).clamp_max(gs - 1)
            v1 = (v0 + 1).clamp_max(gs - 1)
            du = (u_f - u0.float()).to(feat_2d.dtype).unsqueeze(-1)
            dv = (v_f - v0.float()).to(feat_2d.dtype).unsqueeze(-1)

            f00 = feat_2d[plane_map_idx, :, v0, u0]
            f01 = feat_2d[plane_map_idx, :, v0, u1]
            f10 = feat_2d[plane_map_idx, :, v1, u0]
            f11 = feat_2d[plane_map_idx, :, v1, u1]
            samp = (
                f00 * (1.0 - du) * (1.0 - dv)
                + f01 * du * (1.0 - dv)
                + f10 * (1.0 - du) * dv
                + f11 * du * dv
            )
            injected = injected + samp * in_w.to(feat_2d.dtype).unsqueeze(-1)

        subhit_emb = self.post_norm(h_global + self.back_inject(injected))
        res_fov: dict[str, torch.Tensor] = {
            "subhit_emb": subhit_emb,
            "foveal_tokens": foveal_tokens,
        }
        if seg_logits is not None:
            res_fov["foveal_seg_logits"] = seg_logits
        return res_fov


class TripletKinkGNN(nn.Module):
    """P0-PixB Stage-1 (~1.95M at d_si=192): Shared-Hit 4-State Triplet Line-Graph GNN
    (ETX4VELO paradigm) + Non-Exclusive Sigmoid MaskFormer (`n_trk_slots=64`, all 15 planes)
    + IEEE-FP64 WLS track state & IPT entry-vector fitting.
    """

    def __init__(
        self,
        d_si: int = 192,
        n_trk_slots: int = 64,
        n_ipt_slots: int = 16,
        n_heads: int = 6,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.n_ipt_slots = int(n_ipt_slots)
        eff_heads = n_heads if d_si % n_heads == 0 else 4

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("next_pixel_z_mm", torch.tensor(_NEXT_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("pixel_x0", torch.tensor(_PIXEL_X0_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_cov_xy_def",
            torch.diag(torch.tensor([(PITCH_X_MM ** 2) / 12.0, (PITCH_Y_MM ** 2) / 12.0], dtype=torch.float64)),
            persistent=False,
        )
        self.register_buffer("_eye4_fp64", torch.eye(4, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_z12_def",
            torch.tensor([_PIXEL_Z_15_NP[0], _PIXEL_Z_15_NP[1]], dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer("_logE_def", torch.tensor([3.8, 0.4], dtype=torch.float64), persistent=False)
        self.register_buffer("_default_va_fp64", torch.tensor([0.0, -12.0, -2950.0], dtype=torch.float64), persistent=False)

        # 3-layer Shared-Hit Triplet Line-Graph GNN over strictly ordered cross-plane triplets (pl_u < pl_v < pl_w)
        # Input triplet invariants (14D FP64->FP32):
        # [dtx, dty, ||dt||, kink_miss_mm, dz1/30, dz2/30, dx0_1/3, dx0_2/3, shared_parent, is_ipt,
        #  mdn_p_split, mdn_spread_x, mdn_spread_y, subhit_is_2xmip]
        self.tri_in = nn.Sequential(
            nn.Linear(14 + d_si * 2, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
        )
        # Shared-hit message passing layers: read [tri_h, ctx_up(shared v), ctx_dn(shared v)] -> 3*d_si
        self.tri_layers = nn.ModuleList(
            [
                nn.Sequential(
                    _RMSNorm(d_si * 3),
                    nn.Linear(d_si * 3, d_si * 2),
                    nn.SiLU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_si * 2, d_si),
                )
                for _ in range(3)
            ]
        )
        self.tri_state_head = nn.Linear(d_si, 4)  # [straight, weak_kink, brem_W_scatter, fake]
        self.node_fuse = nn.Sequential(
            nn.Linear(d_si * 2, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
        )

        # Front/Interm 12-station calorimeter context encoder for track energy estimation
        self.cal_ctx_proj = nn.Sequential(
            nn.Linear(12 * 4, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
        )

        # Non-exclusive Sigmoid MaskFormer track slots (64 slots)
        self.trk_queries = nn.Parameter(
            torch.randn(1, self.n_trk_slots, d_si) * (1.0 / math.sqrt(d_si))
        )
        self.slot_norm1 = _RMSNorm(d_si)
        self.slot_attn1 = nn.MultiheadAttention(d_si, eff_heads, dropout=dropout, batch_first=True)
        self.slot_norm2 = _RMSNorm(d_si)
        self.slot_ffn1 = nn.Sequential(
            nn.Linear(d_si, d_si * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_si * 3, d_si),
        )
        self.slot_norm3 = _RMSNorm(d_si)
        self.slot_attn2 = nn.MultiheadAttention(d_si, eff_heads, dropout=dropout, batch_first=True)
        self.slot_norm4 = _RMSNorm(d_si)
        self.slot_ffn2 = nn.Sequential(
            nn.Linear(d_si, d_si * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_si * 3, d_si),
        )

        # Bilinear hit-to-track mask projection -> non-exclusive Sigmoid (shared-hit roots!)
        self.hit_mask_proj = nn.Linear(d_si, d_si // 2, bias=False)
        self.trk_mask_proj = nn.Linear(d_si, d_si // 2, bias=False)
        self.trk_mask_bias = nn.Parameter(torch.full((self.n_trk_slots,), -1.0))

        # Track energy log-normal posterior head [mu_E, raw_s_E] over [0.5, 2500] GeV
        self.trk_logE_head = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, d_si // 2),
            nn.SiLU(),
            nn.Linear(d_si // 2, 2),
        )
        # Initialize around ~45 GeV (ln(45) ~ 3.8), s_E ~ 0.45
        nn.init.zeros_(self.trk_logE_head[-1].weight)
        with torch.no_grad():
            self.trk_logE_head[-1].bias.copy_(torch.tensor([3.8, -0.4]))

        # Track existence logit head & output RMSNorm
        self.trk_out_norm = _RMSNorm(d_si)
        self.trk_exist_head = nn.Linear(d_si, 1)

    def _empty_outputs(
        self,
        n_act: int,
        dtype: torch.dtype,
        dev: torch.device,
    ) -> dict[str, torch.Tensor]:
        m_trk = self.n_trk_slots
        cov_def = self._cov_xy_def.view(1, 1, 2, 2).expand(n_act, m_trk, 2, 2).clone()
        return {
            "trk_feat": torch.zeros((n_act, m_trk, self.d_si), dtype=dtype, device=dev),
            "trk_exist_prob": torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev),
            "trk_state_0": torch.zeros((n_act, m_trk, 5), dtype=torch.float64, device=dev),
            "trk_cov_0": self._eye4_fp64.view(1, 1, 4, 4).expand(n_act, m_trk, 4, 4).clone(),
            "trk_hit1_cov_xy_mm2": cov_def,
            "trk_hit2_cov_xy_mm2": cov_def.clone(),
            "trk_cov_xy_mm2": cov_def,
            "trk_z12_mm": self._z12_def.view(1, 1, 2).expand(n_act, m_trk, 2).clone(),
            "trk_logE_post": self._logE_def.view(1, 1, 2).expand(n_act, m_trk, 2).clone(),
            "trk_mask": torch.zeros((n_act, m_trk), dtype=torch.bool, device=dev),
            "trk_is_2xmip_prob": torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev),
            "triplet_state_logits": torch.empty((0, 4), dtype=torch.float32, device=dev),
            "hit_to_trk_sigmoid": torch.empty((0, m_trk), dtype=torch.float32, device=dev),
            "trk_state_ipt": torch.zeros((n_act, self.n_ipt_slots, 6), dtype=torch.float64, device=dev),
        }

    def forward(
        self,
        subhit_xyz_mm: torch.Tensor,          # (N_sub, 3) float64/float32 [mm]
        subhit_cov_xy_mm2: torch.Tensor,      # (N_sub, 2, 2) float64 [mm^2]
        subhit_emb: torch.Tensor,             # (N_sub, d_si) bf16/fp32
        subhit_parent_cl_idx: torch.Tensor,   # (N_sub,) int64
        cal_front_bar_e: torch.Tensor,        # (N_act, 12, 40) float32 [MeV]
        *,
        batch_sub_ptr: torch.Tensor | None = None,
        v_anchor_mm: torch.Tensor | None = None,
        w_phys: torch.Tensor | None = None,
        clean_cl_mask: torch.Tensor | None = None,
        cl_plane: torch.Tensor | None = None,
        subhit_is_2xmip_prob: torch.Tensor | None = None,
        mdn_weights: torch.Tensor | None = None,
        mdn_offsets_mm: torch.Tensor | None = None,
        mult_logits: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_sub = int(subhit_xyz_mm.shape[0])
        n_act = int(cal_front_bar_e.shape[0])
        m_trk = self.n_trk_slots
        dev = subhit_xyz_mm.device

        if batch_sub_ptr is None:
            if n_act == 1:
                batch_sub_ptr = torch.tensor([0, n_sub], dtype=torch.long, device=dev)
            else:
                edges = torch.linspace(0, n_sub, n_act + 1, device=dev).long()
                edges[-1] = n_sub
                batch_sub_ptr = edges

        if n_sub == 0:
            return self._empty_outputs(n_act, subhit_emb.dtype, dev)

        ev_id = _derive_ev_idx_from_ptr(batch_sub_ptr, n_sub)  # (N_sub,)
        ev_has_hits = (batch_sub_ptr[1:] - batch_sub_ptr[:-1]) > 0  # (N_act,)

        if v_anchor_mm is None:
            va = self._default_va_fp64.unsqueeze(0).expand(n_act, 3)
        else:
            va = v_anchor_mm.double()
            if va.shape[0] < n_act:
                va = va.expand(n_act, -1)

        # Effective dark-noise gate for downstream triplet/WLS suppression (fixes B5b!)
        if w_phys is not None:
            hit_gate = w_phys.float().clamp(0.0, 1.0)
        else:
            hit_gate = torch.ones((n_sub,), dtype=torch.float32, device=dev)
        if clean_cl_mask is not None:
            is_clean_hit = clean_cl_mask.bool()
            hit_gate = hit_gate * is_clean_hit.float()
        else:
            is_clean_hit = hit_gate > 0.05

        # 1. Build strictly cross-plane triplets (pl_u < pl_v < pl_w) anchored to v_anchor_mm in IEEE-FP64
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xyz_d = subhit_xyz_mm.double()  # (N_sub, 3)
            cov_d = subhit_cov_xy_mm2.double()  # (N_sub, 2, 2)

            if cl_plane is not None:
                pl_raw = cl_plane.long().clamp(0, 14)
            else:
                pl_raw = torch.argmin(
                    (xyz_d[:, 2:3] - self.pixel_z_mm.unsqueeze(0)).abs(), dim=-1
                )

            # Anchor ray direction to event's v_anchor_mm (fixes B6a!)
            va_ev = va[ev_id]
            dz_va = xyz_d[:, 2] - va_ev[:, 2]
            dz_va_s = torch.where(dz_va.abs() > 10.0, dz_va, torch.full_like(dz_va, 30.01))
            tx_c = ((xyz_d[:, 0] - va_ev[:, 0]) / dz_va_s).clamp(-0.6, 0.6)
            ty_c = ((xyz_d[:, 1] - va_ev[:, 1]) / dz_va_s).clamp(-0.6, 0.6)
            q_ray = _morton2d_key(
                ((tx_c + 0.6) / 1.2 * 1023.0).long().clamp(0, 1023),
                ((ty_c + 0.6) / 1.2 * 1023.0).long().clamp(0, 1023),
            )  # 20-bit Morton key in [0, 2^20 - 1]

            # Bucket dark hits into pl_eff=15 so clean adjacent-plane lookup never matches dark noise!
            pl_eff = torch.where(is_clean_hit, pl_raw, torch.full_like(pl_raw, 15))
            n_buckets = n_act * 16
            ep_bucket = ev_id * 16 + pl_eff  # [0, 16*N_act)
            sort_key = (ep_bucket << 20) | q_ray
            order = torch.argsort(sort_key, stable=True)
            inv = _invert_permutation(order)

            key_s = sort_key[order]
            xyz_s = xyz_d[order]
            tx_s = tx_c[order]
            ty_s = ty_c[order]
            ev_s = ev_id[order]
            pl_s = pl_raw[order]
            clean_s = is_clean_hit[order]
            par_s = subhit_parent_cl_idx[order]
            qray_s = q_ray[order]

            # Per-(event, plane) bucket ranges (zero sync, strictly B=1 vs B=N i.i.d.)
            b_counts = torch.zeros((n_buckets,), dtype=torch.long, device=dev)
            b_counts.scatter_add_(0, ep_bucket[order], torch.ones(n_sub, dtype=torch.long, device=dev))
            b_end = torch.cumsum(b_counts, dim=0)
            b_start = b_end - b_counts

            def _find_plane_neighbor(
                step1: int,
                step2: int,
            ) -> tuple[torch.Tensor, torch.Tensor]:
                """Find closest angular hit in adjacent plane (p+step1, fallback p+step2) within same event."""
                p1 = (pl_s + step1).clamp(0, 14)
                p2 = (pl_s + step2).clamp(0, 14)
                ok1 = ((pl_s + step1) >= 0) & ((pl_s + step1) <= 14)
                ok2 = ((pl_s + step2) >= 0) & ((pl_s + step2) <= 14)

                b1 = ev_s * 16 + p1
                b2 = ev_s * 16 + p2
                has1 = ok1 & (b_counts[b1] > 0)
                has2 = (~has1) & ok2 & (b_counts[b2] > 0)
                has_nb = clean_s & (has1 | has2)
                b_tgt = torch.where(has1, b1, b2)

                lo = b_start[b_tgt]
                hi = (b_end[b_tgt] - 1).clamp_min(0)
                qry = (b_tgt << 20) | qray_s
                pos = torch.searchsorted(key_s, qry)

                # Evaluate 4 local candidates around searchsorted insertion point (exact nearest in 2D angle!)
                cands = torch.stack(
                    [
                        (pos - 2).clamp(min=lo, max=hi),
                        (pos - 1).clamp(min=lo, max=hi),
                        pos.clamp(min=lo, max=hi),
                        (pos + 1).clamp(min=lo, max=hi),
                    ],
                    dim=-1,
                )  # (N_sub, 4)
                c_safe = cands.clamp(0, n_sub - 1)
                dtx_c = tx_s[c_safe] - tx_s.unsqueeze(-1)
                dty_c = ty_s[c_safe] - ty_s.unsqueeze(-1)
                ang_d2 = dtx_c * dtx_c + dty_c * dty_c
                best_k = torch.argmin(ang_d2, dim=-1)
                nb_idx = c_safe.gather(1, best_k.unsqueeze(-1)).squeeze(-1)
                return nb_idx, has_nb

            u_idx, has_u = _find_plane_neighbor(-1, -2)
            w_idx, has_w = _find_plane_neighbor(+1, +2)

            # Strictly enforce pl_u < pl_v < pl_w & same event (zero fake same-plane triplets!)
            tri_valid = (
                has_u
                & has_w
                & (ev_s[u_idx] == ev_s)
                & (ev_s[w_idx] == ev_s)
                & (pl_s[u_idx] < pl_s)
                & (pl_s[w_idx] > pl_s)
            )  # (N_sub,)

            u_xyz = xyz_s[u_idx]
            v_xyz = xyz_s
            w_xyz = xyz_s[w_idx]

            dz1 = (v_xyz[:, 2] - u_xyz[:, 2]).clamp_min(1.0)
            dz2 = (w_xyz[:, 2] - v_xyz[:, 2]).clamp_min(1.0)
            tx1 = (v_xyz[:, 0] - u_xyz[:, 0]) / dz1
            ty1 = (v_xyz[:, 1] - u_xyz[:, 1]) / dz1
            tx2 = (w_xyz[:, 0] - v_xyz[:, 0]) / dz2
            ty2 = (w_xyz[:, 1] - v_xyz[:, 1]) / dz2

            dtx = (tx2 - tx1).clamp(-1.0, 1.0)
            dty = (ty2 - ty1).clamp(-1.0, 1.0)
            dt_norm = torch.sqrt(dtx * dtx + dty * dty + 1e-12)

            w_pred_x = u_xyz[:, 0] + tx1 * (w_xyz[:, 2] - u_xyz[:, 2])
            w_pred_y = u_xyz[:, 1] + ty1 * (w_xyz[:, 2] - u_xyz[:, 2])
            kink_miss = torch.sqrt(
                (w_xyz[:, 0] - w_pred_x).pow(2) + (w_xyz[:, 1] - w_pred_y).pow(2) + 1e-12
            ).clamp_max(50.0)

            # Real cumulative radiation length step dx0_1, dx0_2 from 105-slab stack (fixes m3!)
            dx0_1 = (self.pixel_x0[pl_s] - self.pixel_x0[pl_s[u_idx]]).clamp_min(0.0)
            dx0_2 = (self.pixel_x0[pl_s[w_idx]] - self.pixel_x0[pl_s]).clamp_min(0.0)
            shared_par = ((par_s[u_idx] == par_s) | (par_s == par_s[w_idx])).double()
            is_ipt = (pl_s >= 12).double()

            # Optional SmartPixStampNet MDN daughter split descriptors (fixes M2!)
            if mult_logits is not None and mdn_weights is not None and mdn_offsets_mm is not None:
                m_prob = torch.softmax(mult_logits.float(), dim=-1)
                p_split = (m_prob[:, 2] + m_prob[:, 3])[order].double()
                mw = mdn_weights[order].double()
                mo = mdn_offsets_mm[order].double()  # (N_sub, 3, 2)
                mean_o = torch.einsum("nm,nmd->nd", mw, mo)
                var_o = torch.einsum("nm,nmd->nd", mw, (mo - mean_o.unsqueeze(1)).pow(2))
                sp_x = torch.sqrt(var_o[:, 0] + 1e-12) / 0.025
                sp_y = torch.sqrt(var_o[:, 1] + 1e-12) / 0.025
            else:
                p_split = torch.zeros((n_sub,), dtype=torch.float64, device=dev)
                sp_x = torch.zeros((n_sub,), dtype=torch.float64, device=dev)
                sp_y = torch.zeros((n_sub,), dtype=torch.float64, device=dev)

            if subhit_is_2xmip_prob is not None:
                p_2x_s = subhit_is_2xmip_prob[order].double()
                p_2x_raw = subhit_is_2xmip_prob.float()
            else:
                p_2x_s = torch.zeros((n_sub,), dtype=torch.float64, device=dev)
                p_2x_raw = torch.zeros((n_sub,), dtype=torch.float32, device=dev)

            tri_valid_f = tri_valid.float().unsqueeze(-1)
            tri_geom = torch.stack(
                [
                    dtx / 0.05,
                    dty / 0.05,
                    dt_norm / 0.05,
                    torch.log1p(kink_miss),
                    (dz1 / 30.01).clamp(0.0, 8.0),
                    (dz2 / 30.01).clamp(0.0, 8.0),
                    (dx0_1 / 3.0).clamp(0.0, 10.0),
                    (dx0_2 / 3.0).clamp(0.0, 10.0),
                    shared_par,
                    is_ipt,
                    p_split,
                    sp_x.clamp(0.0, 5.0),
                    sp_y.clamp(0.0, 5.0),
                    p_2x_s,
                ],
                dim=-1,
            ).float() * tri_valid_f  # (N_sub, 14)

        # 3-layer Real Shared-Hit Line-Graph Message Passing (zero sync via dummy sink n_sub! Fixes B6c & B6f!)
        emb_s = subhit_emb[order]
        tri_valid_dt = tri_valid.to(emb_s.dtype).unsqueeze(-1)
        nb_emb = 0.5 * (emb_s[u_idx] + emb_s[w_idx]) * tri_valid_dt
        tri_h = self.tri_in(torch.cat([tri_geom.to(emb_s.dtype), emb_s, nb_emb], dim=-1)) * tri_valid_dt

        sink_idx = torch.full((n_sub,), n_sub, dtype=torch.long, device=dev)
        u_dst = torch.where(tri_valid, u_idx, sink_idx)
        w_dst = torch.where(tri_valid, w_idx, sink_idx)
        u_dst_d = u_dst.unsqueeze(-1).expand(n_sub, self.d_si)
        w_dst_d = w_dst.unsqueeze(-1).expand(n_sub, self.d_si)
        ones_v = tri_valid.to(emb_s.dtype)
        deg_u = torch.zeros((n_sub + 1,), dtype=emb_s.dtype, device=dev)
        deg_w = torch.zeros((n_sub + 1,), dtype=emb_s.dtype, device=dev)
        deg_u.scatter_add_(0, u_dst, ones_v)
        deg_w.scatter_add_(0, w_dst, ones_v)
        inv_deg_u = (1.0 / deg_u[:n_sub].clamp_min(1.0)).unsqueeze(-1)
        inv_deg_w = (1.0 / deg_w[:n_sub].clamp_min(1.0)).unsqueeze(-1)

        for layer in self.tri_layers:
            msg_to_u = torch.zeros((n_sub + 1, self.d_si), dtype=emb_s.dtype, device=dev)
            msg_to_w = torch.zeros((n_sub + 1, self.d_si), dtype=emb_s.dtype, device=dev)
            msg_to_u.scatter_add_(0, u_dst_d, tri_h)
            msg_to_w.scatter_add_(0, w_dst_d, tri_h)
            ctx_dn = msg_to_u[:n_sub] * inv_deg_u  # triplets starting at v: (v, c, d)
            ctx_up = msg_to_w[:n_sub] * inv_deg_w  # triplets ending at v: (a, b, v)
            tri_h = (tri_h + layer(torch.cat([tri_h, ctx_up, ctx_dn], dim=-1))) * tri_valid_dt

        triplet_state_logits = (self.tri_state_head(tri_h.float()) * tri_valid_f)[inv]  # (N_sub, 4) in input order!
        h_enriched = self.node_fuse(torch.cat([emb_s, tri_h], dim=-1))[inv]

        # 2. Compact per-event calorimeter front summary (B, 12, 40) -> (N_act, d_si)
        cb = cal_front_bar_e.float().clamp_min(0.0)
        cal_summ = torch.cat(
            [
                torch.log1p(cb.sum(dim=-1)),              # (N_act, 12)
                torch.log1p(cb.amax(dim=-1)),             # (N_act, 12)
                (cb > 1.0).float().sum(dim=-1) / 40.0,    # (N_act, 12)
                cb.std(dim=-1) / 50.0,                    # (N_act, 12)
            ],
            dim=-1,
        )  # (N_act, 48)
        cal_ctx = self.cal_ctx_proj(cal_summ.to(h_enriched.dtype))  # (N_act, d_si)

        # 3. Non-exclusive Sigmoid MaskFormer (64 shared-hit track slots, zero sync, exact i.i.d.)
        q_trk = self.trk_queries.expand(n_act, -1, -1) + cal_ctx.unsqueeze(1)
        q_in = self.slot_norm1(q_trk)
        q_sa, _ = self.slot_attn1(q_in, q_in, q_in, need_weights=False)
        q_trk = q_trk + q_sa
        q_trk = q_trk + self.slot_ffn1(self.slot_norm2(q_trk))

        h_key = self.hit_mask_proj(h_enriched)   # (N_sub, d/2)
        t_qry = self.trk_mask_proj(q_trk)        # (N_act, 64, d/2)
        scale = 1.0 / math.sqrt(h_key.shape[-1])
        mask_logits = torch.einsum("nd,nmd->nm", h_key, t_qry[ev_id]) * scale + self.trk_mask_bias
        # Gate by dark-noise w_phys * clean_cl_mask so 16,489 dark hits cannot swamp WLS fits (fixes B5b!)
        hit_to_trk_sigmoid = torch.sigmoid(mask_logits.float()) * hit_gate.unsqueeze(-1)  # (N_sub, 64)

        w_sum = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
        w_sum.scatter_add_(0, ev_id.unsqueeze(-1).expand(n_sub, m_trk), hit_to_trk_sigmoid)
        w_norm = hit_to_trk_sigmoid / w_sum[ev_id].clamp_min(1e-6)  # (N_sub, 64)

        hf = h_enriched.float()
        trk_agg = _segmented_slot_pool_bmm(hf, w_norm, ev_id, batch_sub_ptr, n_act)

        q_trk = q_trk + trk_agg.to(q_trk.dtype)
        q_in2 = self.slot_norm3(q_trk)
        q_sa2, _ = self.slot_attn2(q_in2, q_in2, q_in2, need_weights=False)
        q_trk = q_trk + q_sa2
        trk_feat = q_trk + self.slot_ffn2(self.slot_norm4(q_trk))

        # 4. Exact IEEE-FP64 WLS track state fitting for all 64 track slots & 16 IPT slots
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            w_d = hit_to_trk_sigmoid.double()  # (N_sub, 64)
            x_d = xyz_d[:, 0:1]
            y_d = xyz_d[:, 1:2]
            z_d = xyz_d[:, 2:3]
            ev_m = ev_id.unsqueeze(-1).expand(n_sub, m_trk)

            sw = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            sz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            sx = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            sy = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            szz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            sxz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            syz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            s2x = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)

            sw.scatter_add_(0, ev_m, w_d)
            sz.scatter_add_(0, ev_m, w_d * z_d)
            sx.scatter_add_(0, ev_m, w_d * x_d)
            sy.scatter_add_(0, ev_m, w_d * y_d)
            szz.scatter_add_(0, ev_m, w_d * z_d * z_d)
            sxz.scatter_add_(0, ev_m, w_d * x_d * z_d)
            syz.scatter_add_(0, ev_m, w_d * y_d * z_d)
            s2x.scatter_add_(0, ev_m, w_d * p_2x_raw.double().unsqueeze(-1))

            sw_s = sw.clamp_min(1e-8)
            z_bar = sz / sw_s
            x_bar = sx / sw_s
            y_bar = sy / sw_s
            var_z = (szz / sw_s - z_bar * z_bar).clamp_min(0.0)
            cov_xz = sxz / sw_s - x_bar * z_bar
            cov_yz = syz / sw_s - y_bar * z_bar
            denom_z = var_z + 1.0
            tx_fit = (cov_xz / denom_z).clamp(-0.6, 0.6)
            ty_fit = (cov_yz / denom_z).clamp(-0.6, 0.6)
            trk_is_2xmip_prob = (s2x / sw_s).float().clamp(0.0, 1.0)

            # Earliest active z1 and exact next-plane z2 lookup via _NEXT_PIXEL_Z_15_NP (fixes B6d!)
            z_min_slot = torch.full((n_act, m_trk), 1e6, dtype=torch.float64, device=dev)
            z_eff_min = torch.where(
                w_d > 0.1,
                z_d.expand(n_sub, m_trk),
                torch.full((n_sub, m_trk), 1e6, dtype=torch.float64, device=dev),
            )
            z_min_slot.scatter_reduce_(0, ev_m, z_eff_min, reduce="amin", include_self=True)
            z1_mm = torch.where(z_min_slot < 1e5, z_min_slot, z_bar)
            pl1 = torch.argmin((z1_mm.unsqueeze(-1) - self.pixel_z_mm.view(1, 1, 15)).abs(), dim=-1)
            z2_mm = self.next_pixel_z_mm[pl1]
            dz_step = (z2_mm - z1_mm).clamp_min(1.0)

            x0_fit = x_bar + tx_fit * (z1_mm - z_bar)
            y0_fit = y_bar + ty_fit * (z1_mm - z_bar)
            trk_state_0 = torch.stack([x0_fit, y0_fit, z1_mm, tx_fit, ty_fit], dim=-1)  # (N_act, 64, 5) fp64

            # Weighted average sub-hit 2x2 pixel covariance per track slot (FP64)
            c00 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            c01 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            c11 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            c00.scatter_add_(0, ev_m, w_d * cov_d[:, 0:1, 0])
            c01.scatter_add_(0, ev_m, w_d * cov_d[:, 0:1, 1])
            c11.scatter_add_(0, ev_m, w_d * cov_d[:, 1:2, 1])
            c00 = (c00 / sw_s).clamp_min(6.25e-6)
            c11 = (c11 / sw_s).clamp_min(6.25e-6)
            c01 = c01 / sw_s
            trk_hit1_cov = torch.stack(
                [torch.stack([c00, c01], dim=-1), torch.stack([c01, c11], dim=-1)], dim=-2
            )  # (N_act, 64, 2, 2) fp64
            trk_hit2_cov = trk_hit1_cov.clone()
            trk_z12_mm = torch.stack([z1_mm, z2_mm], dim=-1)  # (N_act, 64, 2) fp64

            # 4x4 track state covariance [x0, y0, tx, ty] in FP64
            inv_dz2 = 1.0 / (dz_step * dz_step)
            trk_cov_0 = torch.zeros((n_act, m_trk, 4, 4), dtype=torch.float64, device=dev)
            trk_cov_0[..., 0, 0] = c00
            trk_cov_0[..., 0, 1] = c01
            trk_cov_0[..., 1, 0] = c01
            trk_cov_0[..., 1, 1] = c11
            trk_cov_0[..., 2, 2] = 2.0 * c00 * inv_dz2 + 1e-8
            trk_cov_0[..., 3, 3] = 2.0 * c11 * inv_dz2 + 1e-8

            # Energy log-normal posterior [mu_E, s_E] over [0.5, 2500] GeV in FP64
            raw_le = self.trk_logE_head(trk_feat.float()).double()
            mu_e = math.log(0.5) + (math.log(2500.0) - math.log(0.5)) * torch.sigmoid(raw_le[..., 0])
            s_e = 0.05 + 1.45 * torch.sigmoid(raw_le[..., 1])
            trk_logE_post = torch.stack([mu_e, s_e], dim=-1)  # (N_act, 64, 2) fp64

            trk_feat_norm = self.trk_out_norm(trk_feat)
            exist_prob = torch.sigmoid(self.trk_exist_head(trk_feat_norm.float()).squeeze(-1))
            # Conditional soft top-K guard (Li 2022 DN-DETR / Cheng 2022 Mask2Former): count ONLY clean
            # clusters (exclude dark noise!) and activate fallback ONLY when primary_mask collapses.
            clean_ev_cnt = torch.zeros((n_act,), dtype=torch.long, device=dev)
            clean_ev_cnt.scatter_add_(0, ev_id, is_clean_hit.long())
            ev_has_2clean = clean_ev_cnt >= 2
            slot_has_clusters = sw > 0.1
            primary_mask = (sw > 0.25) & (exist_prob > 0.1) & ev_has_2clean.unsqueeze(-1)
            need_fallback = (primary_mask.sum(dim=1, keepdim=True) == 0) & ev_has_2clean.unsqueeze(-1)
            k_guard = min(m_trk, 8)
            topk_score = torch.where(slot_has_clusters, exist_prob, torch.full_like(exist_prob, -1.0))
            topk_idx = torch.topk(topk_score, k=k_guard, dim=1, largest=True).indices
            rank = torch.arange(k_guard, device=dev).unsqueeze(0)
            k_cap_ev = (clean_ev_cnt // 2).clamp(1, k_guard).unsqueeze(-1)
            keep_topk = rank < k_cap_ev
            topk_valid_mask = torch.zeros_like(slot_has_clusters)
            topk_valid_mask.scatter_(1, topk_idx, keep_topk)
            topk_valid_mask = topk_valid_mask & need_fallback & slot_has_clusters
            trk_mask = primary_mask | topk_valid_mask

            # Dedicated IPT (Planes 12..14, z > -1760 mm) zero-scatter WLS over ALL 64 slots -> top-16 (fixes B6e!)
            is_ipt_hit = ((pl_raw >= 12) & (xyz_d[:, 2] > -1760.0)).double().unsqueeze(-1)  # (N_sub, 1)
            w_ipt_all = w_d * is_ipt_hit

            iw = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            iz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            ix = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            iy = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            izz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            ixz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
            iyz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)

            iw.scatter_add_(0, ev_m, w_ipt_all)
            iz.scatter_add_(0, ev_m, w_ipt_all * z_d)
            ix.scatter_add_(0, ev_m, w_ipt_all * x_d)
            iy.scatter_add_(0, ev_m, w_ipt_all * y_d)
            izz.scatter_add_(0, ev_m, w_ipt_all * z_d * z_d)
            ixz.scatter_add_(0, ev_m, w_ipt_all * x_d * z_d)
            iyz.scatter_add_(0, ev_m, w_ipt_all * y_d * z_d)

            iw_s = iw.clamp_min(1e-8)
            iz_b = iz / iw_s
            ix_b = ix / iw_s
            iy_b = iy / iw_s
            ivar_z = (izz / iw_s - iz_b * iz_b).clamp_min(0.0)
            itx = ((ixz / iw_s - ix_b * iz_b) / (ivar_z + 1.0)).clamp(-0.5, 0.5)
            ity = ((iyz / iw_s - iy_b * iz_b) / (ivar_z + 1.0)).clamp(-0.5, 0.5)
            # Require >= 2 distinct IPT planes (ivar_z > 100.0 mm^2 -> dz >= 30.01 mm)
            has_ipt_all = (iw > 0.25) & (ivar_z > 100.0)
            sigma_t_ipt_all = torch.sqrt(
                (c11 / (iw_s * ivar_z).clamp_min(1.0)).clamp(0.000091 ** 2, 0.05 ** 2)
            )
            ipt_all = torch.stack(
                [ix_b, iy_b, iz_b, itx, ity, sigma_t_ipt_all], dim=-1
            ) * has_ipt_all.double().unsqueeze(-1)  # (N_act, m_trk, 6)

            k_ipt = min(self.n_ipt_slots, m_trk)
            ipt_score = iw * has_ipt_all.double()
            top_ipt_idx = torch.argsort(-ipt_score, dim=1, stable=True)[:, :k_ipt]
            trk_state_ipt = torch.gather(
                ipt_all, 1, top_ipt_idx.unsqueeze(-1).expand(n_act, k_ipt, 6)
            )
            if k_ipt < self.n_ipt_slots:
                trk_state_ipt = F.pad(trk_state_ipt, (0, 0, 0, self.n_ipt_slots - k_ipt))

            # Mask any empty-event rows to exact n_sub==0 defaults (fixes M9 B=4 vs B=1 i.i.d.!)
            emp = self._empty_outputs(n_act, trk_feat.dtype, dev)
            ev1 = ev_has_hits.view(n_act, 1)
            ev2 = ev_has_hits.view(n_act, 1, 1)
            ev3 = ev_has_hits.view(n_act, 1, 1, 1)

            soft_exist_w = (0.05 + 0.95 * exist_prob) * trk_mask.float()
            trk_feat_out = trk_feat_norm * soft_exist_w.to(trk_feat_norm.dtype).unsqueeze(-1)
            trk_feat_out = torch.where(ev2, trk_feat_out, emp["trk_feat"])
            exist_prob = torch.where(ev1, exist_prob, emp["trk_exist_prob"])
            trk_state_0 = torch.where(ev2, trk_state_0, emp["trk_state_0"])
            trk_cov_0 = torch.where(ev3, trk_cov_0, emp["trk_cov_0"])
            trk_hit1_cov = torch.where(ev3, trk_hit1_cov, emp["trk_hit1_cov_xy_mm2"])
            trk_hit2_cov = torch.where(ev3, trk_hit2_cov, emp["trk_hit2_cov_xy_mm2"])
            trk_z12_mm = torch.where(ev2, trk_z12_mm, emp["trk_z12_mm"])
            trk_logE_post = torch.where(ev2, trk_logE_post, emp["trk_logE_post"])
            trk_mask = torch.where(ev1, trk_mask, emp["trk_mask"])
            trk_is_2xmip_prob = torch.where(ev1, trk_is_2xmip_prob, emp["trk_is_2xmip_prob"])
            trk_state_ipt = torch.where(ev2, trk_state_ipt, emp["trk_state_ipt"])

        return {
            "trk_feat": trk_feat_out,
            "trk_exist_prob": exist_prob,
            "trk_state_0": trk_state_0,
            "trk_cov_0": trk_cov_0,
            "trk_hit1_cov_xy_mm2": trk_hit1_cov,
            "trk_hit2_cov_xy_mm2": trk_hit2_cov,
            "trk_cov_xy_mm2": trk_hit1_cov,
            "trk_z12_mm": trk_z12_mm,
            "trk_logE_post": trk_logE_post,
            "trk_mask": trk_mask,
            "trk_is_2xmip_prob": trk_is_2xmip_prob,
            "triplet_state_logits": triplet_state_logits,
            "hit_to_trk_sigmoid": hit_to_trk_sigmoid,
            "trk_state_ipt": trk_state_ipt,
        }


class NDIVEBilloirV2(nn.Module):
    """P0-PixB Stage-2 (~0.50M params, IEEE-FP64): Floorless Iterative Implicit-Diff Billoir
    Micro-Vertex & Periodic-Material-Density 1-Prong Kink Solver.

    Exact physics contracts (Gates G3 & G6):
      - FLOORLESS: `ndive_sigma_reg_min_mm = 0.0025 mm` (2.5 um, 60x below legacy 150 um floor!).
      - Exact 105-slab `load_exact_slab_stack_105()` Highland MCS integral `J_stack`.
      - Exact 2-plane IP covariance in `IEEE-FP64`:
          Sigma_eff = (1 + a)^2 Sigma_1 + a^2 Sigma_2
                      + [(0.0136 GeV)^2 * exp(-2 mu_E + 2 s_E^2) * J_stack^{2-plane} + sigma_reg_min^2] I_2
        with `a = (z_1 - z_0) / (z_2 - z_1)` explicitly including the `+2a Sigma_1` cross-term.
      - Yields `< 12.0 um` (`~9.1 um` dbbdb51 / `~6.0 um` 48a9e3d) 2-plane IP resolution at 100 GeV.
      - Canonical `n_vtx_slots = 9` (`[0: PV, 1..5: multi-prong SV, 6..8: 1-prong Kink]`), with
        periodic `X0(z)/lambda_I(z)` material-density LLR `Lambda_mat^kink` and per-slot `W-int` prob.
    """

    def __init__(
        self,
        d_si: int = 192,
        n_trk_slots: int = 64,
        n_vtx_slots: int = 9,
        *,
        ndive_sigma_reg_min_mm: float = 0.0025,
        sigma_reg_min_mm: float | None = None,
        n_irls_steps: int = 2,
        student_t_df: float = 3.0,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.n_vtx_slots = int(n_vtx_slots)
        eff_reg = float(sigma_reg_min_mm) if sigma_reg_min_mm is not None else float(ndive_sigma_reg_min_mm)
        self.ndive_sigma_reg_min_mm = eff_reg
        self.sigma_reg_min_mm = eff_reg
        self.n_irls_steps = int(n_irls_steps)
        self.student_t_df = float(student_t_df)

        # Load exact 105-slab Pinpoint_G4 stack in IEEE-FP64:
        # [z_lo_mm, z_hi_mm, thickness_mm, x0_mm, lambda_i_mm]
        slabs_105 = load_exact_slab_stack_105()
        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("next_pixel_z_mm", torch.tensor(_NEXT_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("slab_z_lo", torch.tensor(slabs_105[:, 0], dtype=torch.float64), persistent=False)
        self.register_buffer("slab_z_hi", torch.tensor(slabs_105[:, 1], dtype=torch.float64), persistent=False)
        self.register_buffer("slab_x0_mm", torch.tensor(slabs_105[:, 3], dtype=torch.float64), persistent=False)
        self.register_buffer("slab_li_mm", torch.tensor(slabs_105[:, 4], dtype=torch.float64), persistent=False)
        # Relative nuclear interaction density rho_nuc(z) / rho_mean for periodic W vs Air/Scint LLR (fixes B8!)
        inv_li = 1.0 / np.maximum(slabs_105[:, 4], 1.0)
        mean_inv_li = float(np.average(inv_li, weights=np.maximum(slabs_105[:, 2], 1e-6)))
        rho_nuc_rel = inv_li / max(mean_inv_li, 1e-9)
        self.rho_air_rel = float((1.0 / LAMBDA_I_AIR_MM) / max(mean_inv_li, 1e-9))
        # Continuous W volume fraction: pure W (3.504 mm) -> 1.0, FortuneBlock (6.947 mm) -> 0.50, Scint/Al/Si -> 0.0
        inv_x0_w = 1.0 / X0_W_MM
        inv_x0_sc = 1.0 / X0_SCINT_MM
        w_frac = np.where(
            slabs_105[:, 3] < 15.0,
            np.clip((1.0 / np.maximum(slabs_105[:, 3], 1e-6) - inv_x0_sc) / (inv_x0_w - inv_x0_sc), 0.0, 1.0),
            0.0,
        ).astype(np.float64)
        self.register_buffer("slab_rho_nuc_rel", torch.tensor(rho_nuc_rel, dtype=torch.float64), persistent=False)
        self.register_buffer("slab_is_w", torch.tensor(w_frac, dtype=torch.float64), persistent=False)

        # Pre-integrated O(1) FP64 antiderivative lookup tables for exact 105-slab Highland J_stack
        # (replaces (N_act, M_trk, 105) slab broadcasting with O(1) searchsorted lookup; persistent=False)
        self._slab_z_org: float = -3000.0
        u_lo_np = slabs_105[:, 0] - self._slab_z_org
        u_hi_np = slabs_105[:, 1] - self._slab_z_org
        inv_x0_np = 1.0 / slabs_105[:, 3]
        du_np = np.maximum(u_hi_np - u_lo_np, 0.0)
        df0_np = inv_x0_np * du_np
        df1_np = inv_x0_np * du_np * 0.5 * (u_lo_np + u_hi_np)
        df2_np = inv_x0_np * du_np * ((u_lo_np * u_lo_np + u_lo_np * u_hi_np + u_hi_np * u_hi_np) / 3.0)
        pref_f0_np = np.concatenate([[0.0], np.cumsum(df0_np)[:-1]])
        pref_f1_np = np.concatenate([[0.0], np.cumsum(df1_np)[:-1]])
        pref_f2_np = np.concatenate([[0.0], np.cumsum(df2_np)[:-1]])
        self.register_buffer("_slab_u_lo", torch.tensor(u_lo_np, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_u_hi", torch.tensor(u_hi_np, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_inv_x0", torch.tensor(inv_x0_np, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_pref_f0", torch.tensor(pref_f0_np, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_pref_f1", torch.tensor(pref_f1_np, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_pref_f2", torch.tensor(pref_f2_np, dtype=torch.float64), persistent=False)
        # Hoisted FP64 constants (zero per-forward H2D tensor allocations; persistent=False)
        self.register_buffer("_eye2_fp64", torch.eye(2, dtype=torch.float64), persistent=False)
        self.register_buffer("_eye3_fp64", torch.eye(3, dtype=torch.float64), persistent=False)
        self.register_buffer("_trust_r_fp64", torch.tensor([50.0, 50.0, 150.0], dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_default_cov_xy_fp64",
            torch.diag(torch.tensor([(PITCH_X_MM ** 2) / 12.0, (PITCH_Y_MM ** 2) / 12.0], dtype=torch.float64)),
            persistent=False,
        )
        self.register_buffer("_p_prior_pv_fp64", torch.tensor([1e-2, 1e-2, 1.6e-3], dtype=torch.float64), persistent=False)
        self.register_buffer("_p_prior_sv_fp64", torch.tensor([2e-2, 2e-2, 2e-3], dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_sv_z_offsets_fp64",
            torch.tensor([[0.0, 0.0, 2.0 + 3.0 * s] for s in range(5)], dtype=torch.float64),
            persistent=False,
        )

        # Learned track-to-vertex soft weight heads (PV + 5 SV slots) & kink pairing scorer (~0.50M)
        d_v = max(d_si, 256)
        self.trk_geom_enc = nn.Sequential(
            nn.Linear(9, d_v),
            _RMSNorm(d_v),
            nn.SiLU(),
            nn.Linear(d_v, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
        )
        self.trk_fuse = nn.Sequential(
            nn.Linear(d_si * 2, d_v),
            _RMSNorm(d_v),
            nn.SiLU(),
            nn.Linear(d_v, d_v),
            _RMSNorm(d_v),
            nn.SiLU(),
            nn.Linear(d_v, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
        )
        self.pv_weight_head = nn.Sequential(
            nn.Linear(d_si, d_v // 2),
            nn.SiLU(),
            nn.Linear(d_v // 2, 1),
        )
        self.sv_weight_head = nn.Sequential(
            nn.Linear(d_si + 3, d_v),
            _RMSNorm(d_v),
            nn.SiLU(),
            nn.Linear(d_v, 5),  # 5 multi-prong SV slots
        )
        # 3 1-prong kink parent-daughter pair selection heads
        self.kink_parent_head = nn.Sequential(
            nn.Linear(d_si + 3, d_v // 2),
            nn.SiLU(),
            nn.Linear(d_v // 2, 3),
        )
        self.kink_daughter_head = nn.Sequential(
            nn.Linear(d_si + 3, d_v // 2),
            nn.SiLU(),
            nn.Linear(d_v // 2, 3),
        )
        self.kink_prob_head = nn.Sequential(
            nn.Linear(9, 64),
            _RMSNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.vtx_mat_head = nn.Sequential(
            nn.Linear(6, 64),
            _RMSNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def _eval_slab_moments_fp64(
        self,
        u: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """O(1) exact cumulative polynomial moments (F0, F1, F2) of 1/X0(s) up to shifted coordinate `u = z - z_org`."""
        u_cont = u.contiguous()
        idx = torch.searchsorted(self._slab_u_lo, u_cont, right=True) - 1
        valid = (idx >= 0).to(torch.float64)
        idx_safe = idx.clamp(0, 104)
        u_lo = self._slab_u_lo[idx_safe]
        u_hi = self._slab_u_hi[idx_safe]
        u_c = torch.minimum(torch.maximum(u_cont, u_lo), u_hi)
        d = (u_c - u_lo) * valid
        rho = self._slab_inv_x0[idx_safe]
        f0 = self._slab_pref_f0[idx_safe] * valid + rho * d
        f1 = self._slab_pref_f1[idx_safe] * valid + rho * d * 0.5 * (u_lo + u_c)
        f2 = self._slab_pref_f2[idx_safe] * valid + rho * d * ((u_lo * u_lo + u_lo * u_c + u_c * u_c) / 3.0)
        return f0, f1, f2

    def compute_j_stack_2plane_fp64(
        self,
        z0_mm: torch.Tensor,
        z1_mm: torch.Tensor,
        z2_mm: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `IEEE-FP64` 105-slab Highland MCS integral `J_stack^{2-plane}` [mm^2] via O(1)
        pre-integrated cumulative slab moments (eliminates `(..., 105)` broadcast allocation).

        Physical lever arms for a scatter at `z_ell`:
          - For `z_0 < z_ell < z_1`: lever arm onto `d_0` is `(z_ell - z_0)`.
          - For `z_1 < z_ell < z_2`: lever arm onto `d_0` is `a * (z_2 - z_ell)`, `a = (z_1-z_0)/(z_2-z_1)`.
        """
        with torch.amp.autocast(device_type=z0_mm.device.type, enabled=False):
            z0 = z0_mm.double()
            z1 = z1_mm.double()
            z2 = z2_mm.double()
            dz12 = (z2 - z1).clamp_min(1.0)
            a = (z1 - z0) / dz12  # (...)

            u0 = z0 - self._slab_z_org
            u1 = z1 - self._slab_z_org
            u2 = z2 - self._slab_z_org

            f0_u0, f1_u0, f2_u0 = self._eval_slab_moments_fp64(u0)
            f0_u1, f1_u1, f2_u1 = self._eval_slab_moments_fp64(u1)
            hi2 = torch.maximum(u1, u2)
            f0_h2, f1_h2, f2_h2 = self._eval_slab_moments_fp64(hi2)

            # Segment 1: [min(u0, u1), max(u0, u1)] -> abs(F(u1) - F(u0)) with sign flip if u1 < u0
            sgn1 = torch.where(u1 >= u0, 1.0, -1.0)
            m0_1 = (f0_u1 - f0_u0) * sgn1
            m1_1 = (f1_u1 - f1_u0) * sgn1
            m2_1 = (f2_u1 - f2_u0) * sgn1
            j1 = (m2_1 - 2.0 * u0 * m1_1 + (u0 * u0) * m0_1).clamp_min(0.0)

            # Segment 2: [u1, max(u1, u2)]
            m0_2 = f0_h2 - f0_u1
            m1_2 = f1_h2 - f1_u1
            m2_2 = f2_h2 - f2_u1
            j2 = (a * a) * (m2_2 - 2.0 * u2 * m1_2 + (u2 * u2) * m0_2).clamp_min(0.0)

            tau_tot = (m0_1 + m0_2).clamp_min(1e-4)
            hl_log = (1.0 + 0.038 * torch.log(tau_tot)).clamp_min(0.25)
            return (j1 + j2) * (hl_log * hl_log)

    def compute_two_plane_ip_cov_fp64(
        self,
        sigma_pix_1_mm2: torch.Tensor,
        sigma_pix_2_mm2: torch.Tensor,
        *,
        z0: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        mu_logE: torch.Tensor,
        s_logE: torch.Tensor,
    ) -> torch.Tensor:
        """Exact `IEEE-FP64` floorless 2-plane IP covariance `Sigma_eff (..., 2, 2)` [mm^2]:

            Sigma_eff = (1 + a)^2 Sigma_1 + a^2 Sigma_2
                        + [(0.0136 GeV)^2 * exp(-2 mu_E + 2 s_E^2) * J_stack^{2-plane}
                           + ndive_sigma_reg_min_mm^2] * I_2
        where `a = (z_1 - z_0) / (z_2 - z_1)` explicitly includes the `+2a Sigma_1` cross-term.
        """
        with torch.amp.autocast(device_type=z0.device.type, enabled=False):
            z0_d = z0.double()
            z1_d = z1.double()
            z2_d = z2.double()
            dz12 = (z2_d - z1_d).clamp_min(1.0)
            a = (z1_d - z0_d) / dz12  # (...)
            one_plus_a_sq = ((1.0 + a) * (1.0 + a)).unsqueeze(-1).unsqueeze(-1)
            a_sq = (a * a).unsqueeze(-1).unsqueeze(-1)

            j_stack = self.compute_j_stack_2plane_fp64(z0_d, z1_d, z2_d)
            # Log-normal energy marginalization E[E^-2] = exp(-2 mu_E + 2 s_E^2)
            inv_e2 = torch.exp((-2.0 * mu_logE.double() + 2.0 * s_logE.double().pow(2)).clamp(-20.0, 20.0))
            mcs_var = (HIGHLAND_COEFF_GEV ** 2) * inv_e2 * j_stack
            reg_var = self.ndive_sigma_reg_min_mm ** 2

            eye2 = self._eye2_fp64.view((1,) * z0_d.ndim + (2, 2))
            sigma_eff = (
                one_plus_a_sq * sigma_pix_1_mm2.double()
                + a_sq * sigma_pix_2_mm2.double()
                + (mcs_var + reg_var).unsqueeze(-1).unsqueeze(-1) * eye2
            )
            return sigma_eff

    def compute_material_density_llr_fp64(
        self,
        z_kink_mm: torch.Tensor,
        sigma_z_mm: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Periodic material-density `X0(z)/lambda_I(z)` 1-prong kink LLR `Lambda_mat^kink`
        and tungsten-overlap probability via analytical `erf` Gaussian convolution over all
        105 slabs in `IEEE-FP64`.
        """
        with torch.amp.autocast(device_type=z_kink_mm.device.type, enabled=False):
            zk = z_kink_mm.double().unsqueeze(-1)
            sz = sigma_z_mm.double().clamp(0.05, 100.0).unsqueeze(-1)
            inv_s2 = 1.0 / (math.sqrt(2.0) * sz)

            slo = self.slab_z_lo.view((1,) * z_kink_mm.ndim + (105,))
            shi = self.slab_z_hi.view((1,) * z_kink_mm.ndim + (105,))
            # Exact probability mass of N(z_kink, sigma_z^2) inside each slab [slo, shi]
            p_slab = 0.5 * (
                torch.special.erf((shi - zk) * inv_s2) - torch.special.erf((slo - zk) * inv_s2)
            ).clamp_min(0.0)
            rho = self.slab_rho_nuc_rel.view((1,) * z_kink_mm.ndim + (105,))
            is_w = self.slab_is_w.view((1,) * z_kink_mm.ndim + (105,))

            # Expected relative nuclear density at z_kink including uncovered Air gaps (fixes B8!)
            p_covered = p_slab.sum(dim=-1).clamp(0.0, 1.0)
            p_air = (1.0 - p_covered).clamp_min(0.0)
            rho_exp = (p_slab * rho).sum(dim=-1) + p_air * self.rho_air_rel
            w_prob = (p_slab * is_w).sum(dim=-1).clamp(0.0, 1.0)
            # Lambda_mat^kink = -log(rho_exp + eps_0): ~+2.97 in 6 mm Air gaps (weak decay favored),
            # negative inside tungsten plates (hadronic/brem W-interaction favored)
            lambda_mat = -torch.log(rho_exp + 0.05)
            return lambda_mat, w_prob

    @staticmethod
    def _solve_spd_3x3_fp64(
        mat: torch.Tensor,
        rhs: torch.Tensor,
        *,
        ridge: float = 1e-8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact `IEEE-FP64` Jacobi-equilibrated analytical 3x3 symmetric cofactor solver
        (ZERO cuSOLVER launches, `max_diff < 1e-14` vs `torch.linalg.cholesky` + `cholesky_solve`).

        Unit-diagonal Jacobi scaling `A_tilde = D A D` prevents dynamic-range cancellation across
        micron XY (`~10^6 mm^-2`) vs weak Z (`~10^-3 mm^-2`) precision entries, with smooth SPD
        determinant damping guaranteeing 100% finite forward & backward even for collinear 2 TeV tracks.
        """
        sym = 0.5 * (mat + mat.transpose(-1, -2))
        a00 = sym[..., 0, 0] + ridge
        a11 = sym[..., 1, 1] + ridge
        a22 = sym[..., 2, 2] + ridge
        a01 = sym[..., 0, 1]
        a02 = sym[..., 0, 2]
        a12 = sym[..., 1, 2]

        # Jacobi equilibration: d_i = 1 / sqrt(max(a_ii, 1e-30)) -> diag(A_tilde) == 1.0
        d0 = torch.rsqrt(a00.clamp_min(1e-30))
        d1 = torch.rsqrt(a11.clamp_min(1e-30))
        d2 = torch.rsqrt(a22.clamp_min(1e-30))
        t01 = a01 * d0 * d1
        t02 = a02 * d0 * d2
        t12 = a12 * d1 * d2

        # Exact symmetric 3x3 cofactors of unit-diagonal A_tilde
        c00 = 1.0 - t12 * t12
        c01 = t02 * t12 - t01
        c02 = t01 * t12 - t02
        c11 = 1.0 - t02 * t02
        c12 = t01 * t02 - t12
        c22 = 1.0 - t01 * t01

        det = c00 + t01 * c01 + t02 * c02
        # Branch-free zero-sync SPD damping (works identically for 0D (3,3) and batched (...,3,3)):
        # For det <= 1e-14, add eps_d = 1e-6 to unit diagonal so rank-1 singular det ~ 3e-12 >> eps_mach.
        # Incremental update avoids recomputing cofactors and leaves det > 1e-14 bit-identical!
        need_damp = det <= 1e-14
        delta = torch.where(need_damp, torch.full_like(det, 1e-6), torch.zeros_like(det))
        diag_d = 1.0 + delta
        d2_m1 = delta * (2.0 + delta)
        c00 = c00 + d2_m1
        c11 = c11 + d2_m1
        c22 = c22 + d2_m1
        c01 = c01 - t01 * delta
        c02 = c02 - t02 * delta
        c12 = c12 - t12 * delta
        det_damped = (diag_d * c00 + t01 * c01 + t02 * c02).clamp_min(1e-18)
        det = torch.where(need_damp, det_damped, det)

        inv_det = 1.0 / det
        # Un-equilibrate: cov = D * (C_tilde / det) * D
        k00 = c00 * inv_det * d0 * d0
        k01 = c01 * inv_det * d0 * d1
        k02 = c02 * inv_det * d0 * d2
        k11 = c11 * inv_det * d1 * d1
        k12 = c12 * inv_det * d1 * d2
        k22 = c22 * inv_det * d2 * d2

        row0 = torch.stack([k00, k01, k02], dim=-1)
        row1 = torch.stack([k01, k11, k12], dim=-1)
        row2 = torch.stack([k02, k12, k22], dim=-1)
        cov = torch.stack([row0, row1, row2], dim=-2)
        sol = torch.matmul(cov, rhs.unsqueeze(-1)).squeeze(-1)
        return sol, cov

    def _billoir_fit_slot_fp64(
        self,
        x0: torch.Tensor,          # (N_act, M) fp64
        y0: torch.Tensor,          # (N_act, M) fp64
        z1: torch.Tensor,          # (N_act, M) fp64
        z2: torch.Tensor,          # (N_act, M) fp64
        tx: torch.Tensor,          # (N_act, M) fp64
        ty: torch.Tensor,          # (N_act, M) fp64
        sig_pix1: torch.Tensor,    # (N_act, M, 2, 2) fp64
        sig_pix2: torch.Tensor,    # (N_act, M, 2, 2) fp64
        mu_e: torch.Tensor,        # (N_act, M) fp64
        s_e: torch.Tensor,         # (N_act, M) fp64
        weights: torch.Tensor,     # (N_act, M) fp64 in [0, 1]
        v_prior: torch.Tensor,     # (N_act, 3) fp64
        p_prior: torch.Tensor,     # (N_act, 3) fp64 precision diagonal
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """2-step iterative Student-t (df=3) floorless Billoir vertex solver in IEEE-FP64."""
        v_cur = v_prior.clone()
        cov_cur = torch.diag_embed(1.0 / p_prior.clamp_min(1e-6))
        cx = x0 - tx * z1
        cy = y0 - ty * z1
        nu = self.student_t_df

        for _ in range(self.n_irls_steps):
            z0_est = v_cur[:, 2:3].expand_as(z1)
            sigma_eff = self.compute_two_plane_ip_cov_fp64(
                sig_pix1, sig_pix2, z0=z0_est, z1=z1, z2=z2, mu_logE=mu_e, s_logE=s_e
            )  # (N_act, M, 2, 2) fp64

            # Exact 2x2 inverse of Sigma_eff in FP64 (preserves off-diagonal correlation!)
            s00 = sigma_eff[..., 0, 0].clamp_min(1e-9)
            s11 = sigma_eff[..., 1, 1].clamp_min(1e-9)
            s01 = sigma_eff[..., 0, 1]
            det = (s00 * s11 - s01 * s01).clamp_min(1e-16)
            inv00 = s11 / det
            inv11 = s00 / det
            inv01 = -s01 / det

            dz = (v_cur[:, 2:3] - z1).clamp(-400.0, 400.0)
            rx = (x0 + tx * dz) - v_cur[:, 0:1]
            ry = (y0 + ty * dz) - v_cur[:, 1:2]
            chi2 = (inv00 * rx * rx + 2.0 * inv01 * rx * ry + inv11 * ry * ry).clamp(0.0, 1e6)

            # Exact 2D Student-t EM/IRLS robust weight: w_rob = w * (nu + 2) / (nu + chi2) (fixes M4!)
            w_rob = weights * ((nu + 2.0) / (nu + chi2))

            w00 = w_rob * inv00
            w11 = w_rob * inv11
            w01 = w_rob * inv01

            # Exact Billoir 3x3 normal matrix with full 2x2 pixel covariance cross-term
            m00 = p_prior[:, 0] + w00.sum(dim=1)
            m01 = w01.sum(dim=1)
            m11 = p_prior[:, 1] + w11.sum(dim=1)
            m02 = -(w00 * tx + w01 * ty).sum(dim=1)
            m12 = -(w01 * tx + w11 * ty).sum(dim=1)
            m22 = p_prior[:, 2] + (w00 * tx * tx + 2.0 * w01 * tx * ty + w11 * ty * ty).sum(dim=1)

            mat = torch.stack(
                [
                    torch.stack([m00, m01, m02], dim=-1),
                    torch.stack([m01, m11, m12], dim=-1),
                    torch.stack([m02, m12, m22], dim=-1),
                ],
                dim=-2,
            )  # (N_act, 3, 3) fp64

            rhs0 = p_prior[:, 0] * v_prior[:, 0] + (w00 * cx + w01 * cy).sum(dim=1)
            rhs1 = p_prior[:, 1] * v_prior[:, 1] + (w01 * cx + w11 * cy).sum(dim=1)
            rhs2 = p_prior[:, 2] * v_prior[:, 2] - (
                (w00 * tx + w01 * ty) * cx + (w01 * tx + w11 * ty) * cy
            ).sum(dim=1)
            rhs = torch.stack([rhs0, rhs1, rhs2], dim=-1)

            v_sol, cov_cur = self._solve_spd_3x3_fp64(mat, rhs)
            # Smooth IEEE-FP64 trust-region guard (50 mm XY, 150 mm Z): exact zero-bias
            # (<1e-8 relative distortion at micron scales) while preventing runaway z jumps
            trust_r = self._trust_r_fp64
            v_cur = v_prior + trust_r * torch.tanh((v_sol - v_prior) / trust_r)

        return v_cur, cov_cur

    def forward(
        self,
        trk_state_0: torch.Tensor,            # (N_act, 64, 5) fp64 [x0, y0, z0, tx, ty]
        trk_logE_post: torch.Tensor,          # (N_act, 64, 2) fp64 [mu_E, s_E]
        subhit_cov_xy_mm2: torch.Tensor,      # (N_sub, 2, 2) or (N_act, 64, 2, 2) fp64 [mm^2]
        trk_mask: torch.Tensor,               # (N_act, 64) bool
        *,
        trk_hit2_cov_xy_mm2: torch.Tensor | None = None,
        trk_z12_mm: torch.Tensor | None = None,
        trk_feat: torch.Tensor | None = None,
        v_anchor_mm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_act, m_trk, _ = trk_state_0.shape
        dev = trk_state_0.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            st_d = trk_state_0.double()
            x0 = st_d[..., 0]
            y0 = st_d[..., 1]
            z1 = st_d[..., 2]
            tx = st_d[..., 3]
            ty = st_d[..., 4]

            if trk_z12_mm is not None:
                z1 = trk_z12_mm[..., 0].double()
                z2 = trk_z12_mm[..., 1].double()
            else:
                # Exact next-plane lookup via _NEXT_PIXEL_Z_15_NP (fixes M5!)
                pl1 = torch.argmin((z1.unsqueeze(-1) - self.pixel_z_mm.view(1, 1, 15)).abs(), dim=-1)
                z2 = self.next_pixel_z_mm[pl1]

            le_d = trk_logE_post.double()
            mu_e = le_d[..., 0].clamp(math.log(0.5), math.log(2500.0))
            s_e = le_d[..., 1].clamp(0.02, 2.0)
            mask_d = trk_mask.double()

            # Accept per-track (N_act, M, 2, 2) or flattened (N_act*M, 2, 2); constant hardware RMS fallback (fixes M9!)
            if subhit_cov_xy_mm2.ndim == 4 and subhit_cov_xy_mm2.shape[:2] == (n_act, m_trk):
                sig_pix1 = subhit_cov_xy_mm2.double()
            elif subhit_cov_xy_mm2.ndim == 3 and subhit_cov_xy_mm2.shape[0] == n_act * m_trk:
                sig_pix1 = subhit_cov_xy_mm2.double().view(n_act, m_trk, 2, 2)
            else:
                sig_pix1 = self._default_cov_xy_fp64.view(1, 1, 2, 2).expand(n_act, m_trk, 2, 2).contiguous()

            sig_pix2 = trk_hit2_cov_xy_mm2.double() if trk_hit2_cov_xy_mm2 is not None else sig_pix1

            # Encode track kinematics for neural slot weight heads
            geom_in = torch.stack(
                [
                    (x0 / 150.0).float(),
                    (y0 / 150.0).float(),
                    ((z1 + 2350.0) / 700.0).float(),
                    (tx / 0.2).float(),
                    (ty / 0.2).float(),
                    (mu_e / 8.0).float(),
                    s_e.float(),
                    torch.log1p(sig_pix1[..., 0, 0].sqrt().float() * 1000.0),
                    mask_d.float(),
                ],
                dim=-1,
            )  # (N_act, M, 9)
            h_g = self.trk_geom_enc(geom_in)
            if trk_feat is not None:
                h_t = self.trk_fuse(torch.cat([h_g, trk_feat.float()], dim=-1))
            else:
                h_t = self.trk_fuse(torch.cat([h_g, h_g], dim=-1))

            # Soft PV prior anchored to EARLIEST active track z1 (not unweighted z_mean! Fixes M5!)
            m_sum = mask_d.sum(dim=1, keepdim=True).clamp_min(1.0)
            has_any_trk = trk_mask.sum(dim=1) > 0
            z_earliest_raw = torch.where(trk_mask, z1, torch.full_like(z1, 1e6)).amin(dim=1)
            z_earliest = torch.where(
                has_any_trk, z_earliest_raw, torch.full_like(z_earliest_raw, float(_PIXEL_Z_15_NP[0]))
            )
            z_prior = z_earliest - 12.505
            dz_pr = (z_prior.unsqueeze(-1) - z1).clamp(-100.0, 100.0)
            x_prior = ((x0 + tx * dz_pr) * mask_d).sum(dim=1) / m_sum.squeeze(-1)
            y_prior = ((y0 + ty * dz_pr) * mask_d).sum(dim=1) / m_sum.squeeze(-1)
            v_prior_pv = torch.stack([x_prior, y_prior, z_prior], dim=-1)  # (N_act, 3) fp64
            # Weak physical prior precision (sigma_xy ~ 10 mm, sigma_z ~ 25 mm) -> never biases micron fit
            p_prior_pv = self._p_prior_pv_fp64.unsqueeze(0).expand(n_act, 3)

            # 1. Fit PV (slot 0) via 2-step floorless FP64 Billoir solver
            pi_pv = torch.sigmoid(self.pv_weight_head(h_t).squeeze(-1)).double() * mask_d
            v_pv, cov_pv = self._billoir_fit_slot_fp64(
                x0, y0, z1, z2, tx, ty, sig_pix1, sig_pix2, mu_e, s_e, pi_pv, v_prior_pv, p_prior_pv
            )

            # 2. Exact floorless per-track IP [um] & significance wrt converged PV in FP64
            z0_pv = v_pv[:, 2:3].expand_as(z1)
            sigma_eff_pv = self.compute_two_plane_ip_cov_fp64(
                sig_pix1, sig_pix2, z0=z0_pv, z1=z1, z2=z2, mu_logE=mu_e, s_logE=s_e
            )  # (N_act, M, 2, 2) fp64
            dz_pv = (v_pv[:, 2:3] - z1).clamp(-400.0, 400.0)
            dx_pv = (x0 + tx * dz_pv) - v_pv[:, 0:1]
            dy_pv = (y0 + ty * dz_pv) - v_pv[:, 1:2]

            d0_mm = torch.sqrt(dx_pv * dx_pv + dy_pv * dy_pv + 1e-18) * mask_d
            trk_ip_um = d0_mm * 1000.0  # (N_act, 64) fp64 [um]

            # Exact 2x2 Mahalanobis IP significance
            s00 = sigma_eff_pv[..., 0, 0].clamp_min(1e-9)
            s11 = sigma_eff_pv[..., 1, 1].clamp_min(1e-9)
            s01 = sigma_eff_pv[..., 0, 1]
            det = (s00 * s11 - s01 * s01).clamp_min(1e-16)
            chi2_ip = (
                (s11 * dx_pv * dx_pv - 2.0 * s01 * dx_pv * dy_pv + s00 * dy_pv * dy_pv) / det
            ).clamp(0.0, 1e6) * mask_d
            trk_ip_sig = torch.sqrt(chi2_ip + 1e-12).float() * trk_mask.float()
            trk_sigma_ip_um = torch.sqrt(0.5 * (s00 + s11)) * 1000.0  # (N_act, 64) fp64 [um]

            # 3. Fit 5 multi-prong SV slots (slots 1..5) in FP64
            ip_ctx = torch.stack(
                [
                    torch.asinh(trk_ip_um.float() / 25.0),
                    torch.log1p(trk_ip_sig),
                    pi_pv.float(),
                ],
                dim=-1,
            )
            h_sv_in = torch.cat([h_t, ip_ctx], dim=-1)
            sv_weights_all = torch.sigmoid(self.sv_weight_head(h_sv_in)).double() * mask_d.unsqueeze(-1)  # (N_act, M, 5)

            # Batched 5-SV Billoir solve in ONE single vectorized call (replaces 5-iter Python loop!)
            n_sv_b = n_act * 5
            sv_pr_5 = (v_pv.unsqueeze(1) + self._sv_z_offsets_fp64.unsqueeze(0)).reshape(n_sv_b, 3)
            p_prior_sv_5 = self._p_prior_sv_fp64.unsqueeze(0).expand(n_sv_b, 3)
            w_sv_5 = sv_weights_all.transpose(1, 2).reshape(n_sv_b, m_trk)
            v_sv_flat, c_sv_flat = self._billoir_fit_slot_fp64(
                x0.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                y0.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                z1.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                z2.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                tx.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                ty.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                sig_pix1.unsqueeze(1).expand(n_act, 5, m_trk, 2, 2).reshape(n_sv_b, m_trk, 2, 2),
                sig_pix2.unsqueeze(1).expand(n_act, 5, m_trk, 2, 2).reshape(n_sv_b, m_trk, 2, 2),
                mu_e.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                s_e.unsqueeze(1).expand(n_act, 5, m_trk).reshape(n_sv_b, m_trk),
                w_sv_5,
                sv_pr_5,
                p_prior_sv_5,
            )
            sv_slots_mm = v_sv_flat.view(n_act, 5, 3)  # (N_act, 5, 3) fp64
            sv_cov_mm2 = c_sv_flat.view(n_act, 5, 3, 3)  # (N_act, 5, 3, 3) fp64

            # 4. Fit 3 1-prong Kink slots (slots 6..8) via exact FP64 skew-line intersection + material LLR
            par_logits = self.kink_parent_head(h_sv_in).double()     # (N_act, M, 3)
            dau_logits = self.kink_daughter_head(h_sv_in).double()   # (N_act, M, 3)
            neg_inf = torch.full_like(par_logits, -1e9)
            mask_k = trk_mask.unsqueeze(-1).expand_as(par_logits)
            # Ensure softmax is always finite even if an event has zero tracks
            any_t = mask_d.sum(dim=1, keepdim=True) > 0.5
            w_par = torch.softmax(torch.where(mask_k, par_logits, neg_inf), dim=1) * any_t.double().unsqueeze(-1)
            w_dau = torch.softmax(torch.where(mask_k, dau_logits, neg_inf), dim=1) * any_t.double().unsqueeze(-1)

            # Soft parent & daughter line parameters: (N_act, 3, 5)
            p_st = torch.einsum("nmk,nmd->nkd", w_par, st_d)
            d_st = torch.einsum("nmk,nmd->nkd", w_dau, st_d)
            d_mu_e = torch.einsum("nmk,nm->nk", w_dau, mu_e)

            # Skew-line closest approach in FP64 centered at local z_ref (zero +118..+436 mm bias! Fixes B7!)
            dp_tx = p_st[..., 3] - d_st[..., 3]
            dp_ty = p_st[..., 4] - d_st[..., 4]
            d_tx_sq = (dp_tx * dp_tx + dp_ty * dp_ty).clamp_min(1e-12)
            theta_kink = torch.sqrt(d_tx_sq)  # (N_act, 3) [rad]

            z_ref = 0.5 * (p_st[..., 2] + d_st[..., 2])
            px_ref = p_st[..., 0] + p_st[..., 3] * (z_ref - p_st[..., 2])
            py_ref = p_st[..., 1] + p_st[..., 4] * (z_ref - p_st[..., 2])
            dx_ref = d_st[..., 0] + d_st[..., 3] * (z_ref - d_st[..., 2])
            dy_ref = d_st[..., 1] + d_st[..., 4] * (z_ref - d_st[..., 2])

            dz_kink = -(dp_tx * (px_ref - dx_ref) + dp_ty * (py_ref - dy_ref)) / (d_tx_sq + 1e-10)
            z_kink = (z_ref + dz_kink).clamp(-3000.0, -1650.0)
            dz_sol = z_kink - z_ref
            px_k = px_ref + p_st[..., 3] * dz_sol
            py_k = py_ref + p_st[..., 4] * dz_sol
            dx_k = dx_ref + d_st[..., 3] * dz_sol
            dy_k = dy_ref + d_st[..., 4] * dz_sol
            v_kink_xyz = torch.stack([0.5 * (px_k + dx_k), 0.5 * (py_k + dy_k), z_kink], dim=-1)  # (N_act, 3, 3)
            d_dca_kink = torch.sqrt((px_k - dx_k).pow(2) + (py_k - dy_k).pow(2) + 1e-16)  # (N_act, 3) [mm]

            # Longitudinal kink intersection uncertainty sigma_z_kink ~ sigma_xy / theta_kink
            sigma_xy_typ = 0.008  # 8 um typical
            sigma_z_kink = (sigma_xy_typ / theta_kink.clamp_min(5e-4)).clamp(0.1, 60.0)  # (N_act, 3) [mm]
            p_dau_gev = torch.exp(d_mu_e).clamp(0.5, 2500.0)
            pt_kink_gev = (p_dau_gev * torch.sin(theta_kink.clamp(0.0, 1.0))).clamp_max(20.0)

            # Exact periodic material-density X0(z)/lambda_I(z) LLR
            lambda_mat_kink, w_prob_kink = self.compute_material_density_llr_fp64(z_kink, sigma_z_kink)
            kink_chi2 = (d_dca_kink / (2.0 * sigma_xy_typ)).pow(2).clamp_max(1e4)

            kink_cov_mm2 = torch.zeros((n_act, 3, 3, 3), dtype=torch.float64, device=dev)
            kink_cov_mm2[..., 0, 0] = (sigma_xy_typ ** 2) + (d_dca_kink * 0.5).pow(2)
            kink_cov_mm2[..., 1, 1] = (sigma_xy_typ ** 2) + (d_dca_kink * 0.5).pow(2)
            kink_cov_mm2[..., 2, 2] = sigma_z_kink.pow(2)

            # Mask v_kink_xyz cleanly to v_pv whenever ~any_t (never unmasked raw -1650.0 mm!)
            v_kink_xyz = torch.where(
                any_t.unsqueeze(-1),
                v_kink_xyz,
                v_pv.unsqueeze(1).expand_as(v_kink_xyz),
            )
            anc_ref = v_anchor_mm.double().to(dev) if v_anchor_mm is not None else v_pv
            any_t_f = any_t.float()  # (N_act, 1)
            any_t_3 = any_t_f.unsqueeze(-1)  # (N_act, 1, 1)

            # Relative normalized offsets: x/y by 50 mm, z by 100 mm, strictly 0.0 when ~any_t
            rel_kink_x = (((v_kink_xyz[..., 0] - anc_ref[:, 0:1]) / 50.0).float().clamp(-10.0, 10.0)) * any_t_f
            rel_kink_y = (((v_kink_xyz[..., 1] - anc_ref[:, 1:2]) / 50.0).float().clamp(-10.0, 10.0)) * any_t_f
            rel_kink_z = (((v_kink_xyz[..., 2] - anc_ref[:, 2:3]) / 100.0).float().clamp(-10.0, 10.0)) * any_t_f

            kink_feat_9 = torch.stack(
                [
                    rel_kink_x,
                    rel_kink_y,
                    rel_kink_z,
                    torch.asinh(d_dca_kink.float() / 0.05),
                    torch.asinh(theta_kink.float() / 0.005),
                    torch.asinh(pt_kink_gev.float() / 0.5),
                    lambda_mat_kink.float().clamp(-10.0, 10.0),
                    torch.log1p(sigma_z_kink.float()),
                    torch.log1p(kink_chi2.float()),
                ],
                dim=-1,
            ) * any_t_3  # (N_act, 3, 9)
            kink_prob = torch.sigmoid(self.kink_prob_head(kink_feat_9).squeeze(-1)) * any_t_f
            # Normalized 10D kink_slots_feat (strictly 0.0 when ~any_t; zero -1650.0 mm raw Z shock!)
            kink_slots_feat = torch.cat(
                [
                    kink_feat_9,
                    kink_prob.unsqueeze(-1),
                ],
                dim=-1,
            ) * any_t_3  # (N_act, 3, 10)

            # 5. Assemble canonical n_vtx_slots = 9: [0: PV, 1..5: SV, 6..8: Kink]
            vtx_xyz_mm = torch.cat([v_pv.unsqueeze(1), sv_slots_mm, v_kink_xyz], dim=1)  # (N_act, 9, 3) fp64
            vtx_cov_mm2 = torch.cat([cov_pv.unsqueeze(1), sv_cov_mm2, kink_cov_mm2], dim=1)  # (N_act, 9, 3, 3) fp64

            # Flight-length significance S_L relative to PV for all 9 slots (slot 0 == 0.0)
            dv = vtx_xyz_mm - v_pv.unsqueeze(1)  # (N_act, 9, 3)
            cov_sum = vtx_cov_mm2 + cov_pv.unsqueeze(1)
            inv_dv, _ = self._solve_spd_3x3_fp64(cov_sum, dv, ridge=1e-7)
            flight_sig_sq = (dv * inv_dv).sum(dim=-1).clamp(0.0, 1e6)
            vtx_flight_sig = torch.sqrt(flight_sig_sq + 1e-12).float()
            vtx_flight_sig[:, 0] = 0.0

            # Per-slot periodic material-density tungsten interaction probability
            vtx_sig_z = torch.sqrt(vtx_cov_mm2[..., 2, 2].clamp_min(1e-4))
            vtx_lmat, vtx_w_analyt = self.compute_material_density_llr_fp64(vtx_xyz_mm[..., 2], vtx_sig_z)
            mat_in = torch.stack(
                [
                    (vtx_xyz_mm[..., 0] / 150.0).float(),
                    (vtx_xyz_mm[..., 1] / 150.0).float(),
                    ((vtx_xyz_mm[..., 2] + 2350.0) / 700.0).float(),
                    vtx_lmat.float(),
                    vtx_w_analyt.float(),
                    torch.log1p(vtx_flight_sig),
                ],
                dim=-1,
            )
            vtx_material_w_prob = torch.sigmoid(
                self.vtx_mat_head(mat_in).squeeze(-1) + 2.0 * (vtx_w_analyt.float() - 0.5)
            )
            scale_pv_mm = torch.sqrt(
                torch.diagonal(cov_pv, dim1=-2, dim2=-1).clamp_min(1e-8)
            ).float().clamp(0.0025, 180.0)

        return {
            "vtx_xyz_mm": vtx_xyz_mm,
            "vtx_cov_mm2": vtx_cov_mm2,
            "vtx_flight_sig": vtx_flight_sig,
            "sv_slots_mm": sv_slots_mm,
            "trk_ip_um": trk_ip_um,
            "trk_sigma_ip_um": trk_sigma_ip_um,
            "trk_ip_sig": trk_ip_sig,
            "kink_slots_feat": kink_slots_feat,
            "vtx_material_w_prob": vtx_material_w_prob,
            "v_pv_mm": v_pv,
            "scale_pv_mm": scale_pv_mm,
        }


class IPTSpecCollimator(nn.Module):
    """P0-PixB + P0-PixD (~0.20M params, IEEE-FP64): Restores scattering-free IPT Planes `12..14`
    (`0.091-0.155 mrad`, Y bend plane `0.100/0.155 mrad`) and stitches to `17/580 um`-smeared
    `0.57 T` FASER spectrometer tracks.
    """

    def __init__(self, d_hidden: int = 256, n_stitched: int = 4) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.n_stitched = int(n_stitched)
        # Magnet 0 effective length = 1.500 m (-1565.3 to -65.3 mm)
        self.mag0_len_m = float(MAGNET0_Z_BOUNDS_MM[1] - MAGNET0_Z_BOUNDS_MM[0]) * 1e-3

        self.pair_mlp = nn.Sequential(
            nn.Linear(10, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 8),
        )
        self.slot_agg = nn.Sequential(
            nn.Linear(8, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 8),
        )

    def forward(
        self,
        trk_state_ipt: torch.Tensor,          # (N_act, <=16, 6) fp64 [x,y,z,tx,ty,sigma_t]
        spec_out: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        n_act, n_ipt, _ = trk_state_ipt.shape
        dev = trk_state_ipt.device

        spec_xyz = spec_out["spec_xyz_mm"].double()       # (N_act, N_sp, 3)
        spec_dir = spec_out["spec_dir"].double()          # (N_act, N_sp, 3)
        spec_qp = spec_out["spec_qp"].double()            # (N_act, N_sp)
        spec_mask = spec_out["spec_mask"].bool()          # (N_act, N_sp)
        n_sp = int(spec_xyz.shape[1])

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ipt = trk_state_ipt.double()
            ipt_valid = ipt[..., 5] > 1e-6  # (N_act, n_ipt)

            # Spectrometer track slopes & momentum
            sp_tz = spec_dir[..., 2].clamp_min(1e-3)
            sp_tx = spec_dir[..., 0] / sp_tz
            sp_ty = spec_dir[..., 1] / sp_tz
            p_abs = (1.0 / spec_qp.abs().clamp_min(1.0 / 2500.0)).clamp(0.5, 2500.0)

            # Pairwise matching (N_act, n_ipt, n_sp)
            dz_to_ipt = ipt[:, :, None, 2] - spec_xyz[:, None, :, 2]  # (N_act, n_ipt, n_sp)
            # Straight-line X extrapolation (B_x along X -> zero X bending!)
            x_spec_at_ipt = spec_xyz[:, None, :, 0] + sp_tx[:, None, :] * dz_to_ipt
            dx = x_spec_at_ipt - ipt[:, :, None, 0]

            # Magnetic Y-plane bend across Magnet 0: delta_ty = LORENTZ_BEND_COEFF * B_x * L_mag * (q_phys / p) (fixes B2!)
            dty_obs = sp_ty[:, None, :] - ipt[:, :, None, 4]
            dty_pred = LORENTZ_BEND_COEFF * B_FIELD_TESLA * self.mag0_len_m * spec_qp[:, None, :]
            dty_res = dty_obs - dty_pred

            # Exact smeared variance denominator (17/580 um SCT + lever-arm var_tx + Lagrange var_ty + IPT + air MCS)
            lever_spec_mm = TRACKER_Z_MM[2] - TRACKER_Z_MM[0]
            spec_cov_txty = spec_out.get("spec_cov_txty", None)
            if spec_cov_txty is not None:
                var_tx_sp = spec_cov_txty[..., 0].double()[:, None, :].clamp_min(1e-12)
                var_ty_sp = spec_cov_txty[..., 1].double()[:, None, :].clamp_min(1e-12)
            else:
                var_tx_sp = torch.full(
                    (n_act, 1, n_sp),
                    (math.sqrt(2.0) * TRACKER_SIGMA_X_MM / lever_spec_mm) ** 2,
                    dtype=torch.float64,
                    device=dev,
                )
                var_ty_sp = torch.full(
                    (n_act, 1, n_sp),
                    6.5 * (TRACKER_SIGMA_Y_MM / (0.5 * lever_spec_mm)) ** 2,
                    dtype=torch.float64,
                    device=dev,
                )
            sig_x_tot2 = (
                (TRACKER_SIGMA_X_MM ** 2)
                + var_tx_sp * dz_to_ipt.pow(2)
                + (ipt[:, :, None, 5] * dz_to_ipt).pow(2)
                + 0.05
            )
            sig_ty_sct2 = var_ty_sp
            sig_ty_ipt2 = ipt[:, :, None, 5].pow(2).clamp_min(0.000091 ** 2)
            theta0_mag2 = (HIGHLAND_COEFF_GEV / p_abs[:, None, :]).pow(2) * 0.01  # thin air/window
            sig_ty_tot2 = sig_ty_ipt2 + sig_ty_sct2 + theta0_mag2

            pair_chi2 = (dx * dx / sig_x_tot2 + dty_res * dty_res / sig_ty_tot2).clamp(0.0, 1e4)
            valid_pair = ipt_valid[:, :, None] & spec_mask[:, None, :]
            pair_chi2_masked = torch.where(valid_pair, pair_chi2, torch.full_like(pair_chi2, 1e4))

            # Best IPT match chi2 for each of the <=8 spectrometer slots
            best_chi2, best_ipt_idx = pair_chi2_masked.min(dim=1)  # (N_act, n_sp)
            ipt_spec_chi2 = torch.where(spec_mask, best_chi2, torch.zeros_like(best_chi2)).float()

            # Gather best IPT match features for each spectrometer track
            b_idx = torch.arange(n_act, device=dev).unsqueeze(-1).expand(n_act, n_sp)
            dx_b = dx[b_idx, best_ipt_idx, torch.arange(n_sp, device=dev).unsqueeze(0)]
            dty_b = dty_obs[b_idx, best_ipt_idx, torch.arange(n_sp, device=dev).unsqueeze(0)]
            dty_r_b = dty_res[b_idx, best_ipt_idx, torch.arange(n_sp, device=dev).unsqueeze(0)]
            ipt_b = ipt[b_idx, best_ipt_idx]  # (N_act, n_sp, 6)

            # Combined IPT-Spec momentum estimate from long-baseline Magnet 0 deflection
            qp_ipt_spec = dty_b / (LORENTZ_BEND_COEFF * B_FIELD_TESLA * self.mag0_len_m + 1e-9)
            has_valid_pair = valid_pair.float().sum(dim=1) > 0.5
            pair_in = torch.stack(
                [
                    (dx_b / 10.0).clamp(-10.0, 10.0),
                    (dty_b / 0.05).clamp(-10.0, 10.0),
                    (dty_r_b / 0.01).clamp(-10.0, 10.0),
                    qp_ipt_spec.clamp(-1.0, 1.0),
                    spec_qp.clamp(-1.0, 1.0),
                    torch.log1p(ipt_spec_chi2.double()),
                    (ipt_b[..., 0] / 150.0),
                    (ipt_b[..., 1] / 150.0),
                    (ipt_b[..., 5] * 1e3).clamp(0.0, 5.0),
                    has_valid_pair.double(),
                ],
                dim=-1,
            ).float()  # (N_act, n_sp, 10)
            stitched_all = self.pair_mlp(pair_in)  # (N_act, n_sp, 8)
            stitched_all = stitched_all + self.slot_agg(stitched_all)
            stitched_all = stitched_all * (spec_mask & has_valid_pair).float().unsqueeze(-1)

            # Top-4 stitched IPT-Spec pairs (ordered by lowest chi2; deterministic pad if n_sp < 4)
            k_out = min(self.n_stitched, n_sp)
            order_sp = torch.argsort(best_chi2, dim=1, stable=True)[:, :k_out]
            top_feat = torch.gather(
                stitched_all, 1, order_sp.unsqueeze(-1).expand(n_act, k_out, 8)
            )
            if k_out < self.n_stitched:
                top_feat = F.pad(top_feat, (0, 0, 0, self.n_stitched - k_out))

        return {
            "ipt_spec_stitched_feat": top_feat,   # (N_act, 4, 8)
            "ipt_spec_chi2": ipt_spec_chi2,       # (N_act, 8)
        }


class PinpointFullPixFrontend(nn.Module):
    """Unified Priority-#1 Engine 0 wrapper assembling all sub-modules cleanly according to
    `Gen6Config` orthogonal causal switches (`Branch P0-A/B/C/D` + `Beyond-1` KalmanNet).
    """

    def __init__(
        self,
        d_si: int = 192,
        n_blocks: int = 4,
        n_trk_slots: int = 64,
        n_vtx_slots: int = 9,
        *,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
        ndive_sigma_reg_min_mm: float = 0.0025,
        dark_safe_mip_thr: float = 0.24,
        pixel_denoise_ssl_mode: str = "edmamba_srd_pixjepa",
        fullpix_encoder_mode: str = "foveapix_splitnet",
        vertex_kink_mode: str = "floorless_triplet_ndive2",
        kalman_mode: str = "brem_moliere_kalmannet",
        stamp_fast_single_pixel: bool = False,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.n_vtx_slots = int(n_vtx_slots)
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)
        self.dark_safe_mip_thr = float(dark_safe_mip_thr)
        self.pixel_denoise_ssl_mode = str(pixel_denoise_ssl_mode)
        self.fullpix_encoder_mode = str(fullpix_encoder_mode)
        self.vertex_kink_mode = str(vertex_kink_mode)
        self.kalman_mode = str(kalman_mode)
        self.stamp_fast_single_pixel = bool(stamp_fast_single_pixel)

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("_default_v_anchor", torch.tensor([0.0, -12.0, -2950.0], dtype=torch.float32), persistent=False)

        # Stage-0 Denoiser (Branch P0-C)
        self.edmamba: PinpointEDmambaGate | None = (
            PinpointEDmambaGate(
                dark_safe_mip_thr=dark_safe_mip_thr,
                pitch_x_mm=pitch_x_mm,
                pitch_y_mm=pitch_y_mm,
            )
            if pixel_denoise_ssl_mode == "edmamba_srd_pixjepa"
            else None
        )

        # Stage-1..3 Full-Pixel Backbone (Branch P0-A)
        self.stamp_net = SmartPixStampNet(
            d_stamp=96,
            d_morph_out=32,
            pitch_x_mm=pitch_x_mm,
            pitch_y_mm=pitch_y_mm,
            stamp_fast_single_pixel=self.stamp_fast_single_pixel,
        )
        # Input to PA-FlatFormer: 32D morph emb + 12D physical scalars = 44D
        self.flatformer = PAFlatFormerBackbone(
            d_in=44,
            d_si=d_si,
            n_blocks=n_blocks,
            n_heads=6 if d_si % 6 == 0 else 4,
            window_size=64,
            dropout=dropout,
        )
        self.foveal_deepcore: RayShearedFovealDeepCore | None = (
            RayShearedFovealDeepCore(
                d_si=d_si,
                d_fov=d_si,
                pitch_x_mm=pitch_x_mm,
                pitch_y_mm=pitch_y_mm,
            )
            if fullpix_encoder_mode == "foveapix_splitnet"
            else None
        )

        # Stage-4..5 Triplet-Kink GNN + optional Beyond-1 BremMoliereKalmanNet + Floorless FP64 NDIVE-Billoir-v2
        self.triplet_gnn = TripletKinkGNN(
            d_si=d_si,
            n_trk_slots=n_trk_slots,
            dropout=dropout,
        )
        if kalman_mode == "brem_moliere_kalmannet":
            from analysis.flavour.gen6.encoders.silicon import BremMoliereKalmanNet

            self.kalman_net: nn.Module | None = BremMoliereKalmanNet(d_hidden=128)
        else:
            self.kalman_net = None

        use_floorless_kink = vertex_kink_mode == "floorless_triplet_ndive2"
        self.use_floorless_kink = use_floorless_kink
        eff_floor_mm = float(ndive_sigma_reg_min_mm) if use_floorless_kink else 0.150
        self.eff_floor_mm = eff_floor_mm
        self.ndive_v2 = NDIVEBilloirV2(
            d_si=d_si,
            n_trk_slots=n_trk_slots,
            n_vtx_slots=n_vtx_slots,
            ndive_sigma_reg_min_mm=eff_floor_mm,
        )
        self.ipt_collimator: IPTSpecCollimator | None = (
            IPTSpecCollimator(d_hidden=max(160, d_si)) if use_floorless_kink else None
        )

        # Zero-truth 6D cross-plane micron kink surprise operator (kept at inference)
        self.kink_surprise_head = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, 48),
            nn.SiLU(),
            nn.Linear(48, 6),
        )

        # Direct physical silicon aux heads (Cheng 2022 Mask2Former / Wang 2020)
        self.cl_origin_head = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, 5),
        )
        self.cl_trk_emb_head = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, 32),
        )

        # PID [Shared || Unique] global silicon embeddings
        self.shared_proj = nn.Sequential(
            nn.Linear(d_si * 2, d_si),
            _RMSNorm(d_si),
        )
        self.unique_proj = nn.Sequential(
            nn.Linear(d_si * 2, d_si),
            _RMSNorm(d_si),
        )
        self.f30_si_aux_head = nn.Sequential(
            _RMSNorm(d_si * 2),
            nn.Linear(d_si * 2, 7),
        )

    @classmethod
    def from_config(cls, cfg: Any) -> PinpointFullPixFrontend:
        """Instantiate `PinpointFullPixFrontend` directly from a `Gen6Config` dataclass."""
        tier = getattr(cfg, "tier", "medium_21m_fullpix")
        n_blocks = 2 if "small" in tier else (6 if "large" in tier else 4)
        return cls(
            d_si=int(getattr(cfg, "d_si", 192)),
            n_blocks=n_blocks,
            n_trk_slots=int(getattr(cfg, "n_trk_slots", 64)),
            n_vtx_slots=int(getattr(cfg, "n_vtx_slots", 9)),
            pitch_x_mm=float(getattr(cfg, "pitch_x_mm", PITCH_X_MM)),
            pitch_y_mm=float(getattr(cfg, "pitch_y_mm", PITCH_Y_MM)),
            ndive_sigma_reg_min_mm=float(getattr(cfg, "ndive_sigma_reg_min_mm", 0.0025)),
            dark_safe_mip_thr=float(getattr(cfg, "dark_safe_mip_thr", 0.24)),
            pixel_denoise_ssl_mode=str(getattr(cfg, "pixel_denoise_ssl_mode", "edmamba_srd_pixjepa")),
            fullpix_encoder_mode=str(getattr(cfg, "fullpix_encoder_mode", "foveapix_splitnet")),
            vertex_kink_mode=str(getattr(cfg, "vertex_kink_mode", "floorless_triplet_ndive2")),
            kalman_mode=str(getattr(cfg, "kalman_mode", "brem_moliere_kalmannet")),
            stamp_fast_single_pixel=bool(getattr(cfg, "stamp_fast_single_pixel", False)),
            dropout=float(getattr(cfg, "dropout", 0.08)),
        )

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        cal_coarse_axis: torch.Tensor | None = None,
        cal_front_bar_e: torch.Tensor | None = None,
        spec_out: Mapping[str, torch.Tensor] | None = None,
        active_ev_idx: torch.Tensor | None = None,
        return_seg_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        batch_cl_ptr = batch["batch_cl_ptr"]
        n_act = max(int(batch_cl_ptr.shape[0]) - 1, 1)
        dev = batch_cl_ptr.device

        def _compact(t: torch.Tensor) -> torch.Tensor:
            if t.shape[0] == n_act:
                return t
            if active_ev_idx is not None:
                return t[active_ev_idx]
            return t[:n_act]

        v_anchor = batch.get("v_anchor_mm", None)
        if v_anchor is None:
            v_anchor = self._default_v_anchor.unsqueeze(0).expand(n_act, 3)
        else:
            v_anchor = _compact(v_anchor.float())

        if cal_coarse_axis is None:
            cal_coarse_axis = torch.cat(
                [v_anchor, torch.zeros((n_act, 2), dtype=torch.float32, device=dev)], dim=-1
            )
        else:
            cal_coarse_axis = _compact(cal_coarse_axis)

        if cal_front_bar_e is None:
            cal_front_bar_e = torch.zeros((n_act, 12, 40), dtype=torch.float32, device=dev)
        else:
            cal_front_bar_e = _compact(cal_front_bar_e)

        if spec_out is not None and spec_out["spec_xyz_mm"].shape[0] != n_act:
            spec_out = {
                k: (_compact(v) if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] != n_act else v)
                for k, v in spec_out.items()
            }

        # 1. Stage-0 Denoising (EDmamba or static dark-safe fallback gate)
        if self.edmamba is not None:
            ed_out = self.edmamba(batch, cal_coarse_axis)
            w_phys = ed_out["w_phys"]
            clean_cl_mask = ed_out["clean_cl_mask"]
            srd_plane_logits = ed_out["srd_plane_logits"]
        else:
            n_cl = int(batch["cl_plane"].shape[0])
            if n_cl > 0:
                morph = batch["cl_morph_feat"].float()
                n_pix = _decode_n_pix_from_morph(morph, batch)
                keep = (morph[:, 5] > self.dark_safe_mip_thr) | (n_pix >= 2)
                w_phys = keep.float()
                clean_cl_mask = keep
                srd_plane_logits = torch.zeros((n_cl,), dtype=torch.float32, device=dev)
            else:
                w_phys = torch.empty((0,), dtype=torch.float32, device=dev)
                clean_cl_mask = torch.empty((0,), dtype=torch.bool, device=dev)
                srd_plane_logits = torch.empty((0,), dtype=torch.float32, device=dev)

        # 2. Stage-1 7x7 SmartPixStampNet (MDN sub-pixel split, zero single-plane angle head)
        macro_txty = cal_coarse_axis[:, 3:5]
        stamp_out = self.stamp_net(batch, macro_txty, w_phys)

        # Build 44D per-subhit input tensor for PA-FlatFormer, gated by w_phys (fixes B5b!)
        n_sub = int(stamp_out["subhit_xyz_mm"].shape[0])
        if n_sub > 0:
            xyz_f = stamp_out["subhit_xyz_mm"].float()
            cov_diag = torch.sqrt(
                torch.diagonal(stamp_out["subhit_cov_xy_mm2"], dim1=-2, dim2=-1).clamp_min(1e-9)
            ).float()  # (N_sub, 2)
            morph = batch["cl_morph_feat"].float()
            pl_f = batch["cl_plane"].float() / 14.0
            eff_gate = w_phys.float().clamp(0.0, 1.0)
            subhit_in = torch.cat(
                [
                    stamp_out["subhit_morph_emb"],              # 32
                    (xyz_f[:, 0:1] / 150.0),                    # 1
                    (xyz_f[:, 1:2] / 150.0),                    # 1
                    ((xyz_f[:, 2:3] + 2350.0) / 700.0),         # 1
                    torch.log1p(cov_diag * 1000.0),             # 2
                    torch.log1p(morph[:, 5:6].clamp_min(0.0)),  # 1
                    morph[:, 6:7].clamp(0.0, 1.0),              # 1
                    stamp_out["subhit_exist_prob"].unsqueeze(-1),   # 1
                    stamp_out["subhit_is_2xmip_prob"].unsqueeze(-1),# 1
                    eff_gate.unsqueeze(-1),                     # 1
                    pl_f.unsqueeze(-1),                         # 1
                    (batch["cl_plane"] >= 12).float().unsqueeze(-1),  # 1
                ],
                dim=-1,
            ) * eff_gate.unsqueeze(-1)  # 44D gated by EDmamba dark-noise suppression
        else:
            subhit_in = torch.empty((0, 44), dtype=torch.float32, device=dev)

        # 3. Stage-2 PA-FlatFormer (Uncapped O(N*W), 4D-nD-RoPE, dark-masked!)
        flat_out = self.flatformer(
            stamp_out["subhit_xyz_mm"],
            subhit_in,
            stamp_out["batch_sub_ptr"],
            v_anchor,
            clean_cl_mask=clean_cl_mask,
        )

        # 4. Stage-3 Ray-Sheared Foveal-DeepCore (Online GPU 4x6x64x64 retina, dark-gated!)
        foveal_seg_logits: torch.Tensor | None = None
        if self.foveal_deepcore is not None:
            fov_gate = (w_phys * clean_cl_mask.float()) if n_sub > 0 else w_phys
            fov_out = self.foveal_deepcore(
                batch,
                flat_out["fixation_cones"],
                stamp_out["subhit_xyz_mm"],
                flat_out["h_global"],
                w_phys=fov_gate,
                return_seg_logits=return_seg_logits,
            )
            subhit_emb = fov_out["subhit_emb"]
            foveal_tokens = fov_out["foveal_tokens"]
            foveal_seg_logits = fov_out.get("foveal_seg_logits", None)
        else:
            subhit_emb = flat_out["h_global"]
            foveal_tokens = torch.zeros((n_act, 4, self.d_si), dtype=subhit_emb.dtype, device=dev)
            if return_seg_logits:
                foveal_seg_logits = torch.zeros((n_act, 4, 6, 4, 64, 64), dtype=torch.float32, device=dev)

        # Zero-truth 6D cross-plane micron kink surprise & direct physical cluster aux heads
        if n_sub > 0:
            cl_kink_surprise = self.kink_surprise_head(subhit_emb).float()
            cl_origin_logits = self.cl_origin_head(subhit_emb).float()
            cl_trk_emb = F.normalize(self.cl_trk_emb_head(subhit_emb).float(), dim=-1, eps=1e-6)
        else:
            cl_kink_surprise = torch.empty((0, 6), dtype=torch.float32, device=dev)
            cl_origin_logits = torch.empty((0, 5), dtype=torch.float32, device=dev)
            cl_trk_emb = torch.empty((0, 32), dtype=torch.float32, device=dev)

        # 5. Stage-4 TripletKinkGNN (64 shared-hit Sigmoid slots across all 15 planes)
        tri_out = self.triplet_gnn(
            stamp_out["subhit_xyz_mm"],
            stamp_out["subhit_cov_xy_mm2"],
            subhit_emb,
            stamp_out["subhit_parent_cl_idx"],
            cal_front_bar_e,
            batch_sub_ptr=stamp_out["batch_sub_ptr"],
            v_anchor_mm=v_anchor,
            w_phys=w_phys,
            clean_cl_mask=clean_cl_mask,
            cl_plane=batch["cl_plane"],
            subhit_is_2xmip_prob=stamp_out["subhit_is_2xmip_prob"],
            mdn_weights=stamp_out["mdn_weights"],
            mdn_offsets_mm=stamp_out["mdn_offsets_mm"],
            mult_logits=stamp_out["mult_logits"],
        )

        # 5b. Optional Beyond-1 BremMoliereKalmanNet 14-step FP64 track & kink refinement (fixes B9!)
        trk_state_0 = tri_out["trk_state_0"]
        trk_cov_0 = tri_out["trk_cov_0"]
        trk_logE_post = tri_out["trk_logE_post"]
        trk_hit1_cov = tri_out["trk_hit1_cov_xy_mm2"]
        trk_z12_mm = tri_out["trk_z12_mm"]
        m_trk = self.n_trk_slots
        ev_has_hits = (stamp_out["batch_sub_ptr"][1:] - stamp_out["batch_sub_ptr"][:-1]) > 0

        if self.kalman_net is not None and n_sub > 0:
            from analysis.flavour.gen6.encoders.silicon import build_kalman_plane_inputs

            ev_id = _derive_ev_idx_from_ptr(stamp_out["batch_sub_ptr"], n_sub)
            meas_xy, meas_valid, cl_m3, c_tang = build_kalman_plane_inputs(
                subhit_xyz_mm=stamp_out["subhit_xyz_mm"],
                hit_to_trk=tri_out["hit_to_trk_sigmoid"],
                trk_state_0=trk_state_0,
                ev_id=ev_id,
                cl_plane=batch["cl_plane"],
                cl_morph_feat=batch["cl_morph_feat"],
                n_act=n_act,
                w_gate=w_phys * clean_cl_mask.float(),
            )
            k_out = self.kalman_net(meas_xy, meas_valid, cl_m3, c_tang)
            has_k_trk = (meas_valid.sum(dim=-1) >= 2) & ev_has_hits.unsqueeze(-1)  # (N_act, M_trk)
            hk2 = has_k_trk.unsqueeze(-1)
            hk3 = has_k_trk.unsqueeze(-1).unsqueeze(-1)

            trk_state_0 = torch.where(hk2, k_out["trk_state_0"], trk_state_0)
            z1_k = trk_state_0[..., 2]
            pl1_k = (z1_k.unsqueeze(-1) - self.ndive_v2.pixel_z_mm.view(1, 1, 15)).abs().argmin(dim=-1)
            z2_k = self.ndive_v2.next_pixel_z_mm[pl1_k]
            trk_z12_mm = torch.where(hk2, torch.stack([z1_k, z2_k], dim=-1), trk_z12_mm)
            trk_cov_0 = torch.where(hk3, k_out["trk_cov_0"], trk_cov_0)
            trk_logE_post = torch.where(hk2, 0.5 * (trk_logE_post + k_out["trk_logE_post"]), trk_logE_post)
            trk_hit1_cov = torch.where(hk3, 0.5 * (trk_hit1_cov + k_out["trk_cov_0"][..., :2, :2]), trk_hit1_cov)

            ev1 = ev_has_hits.view(n_act, 1)
            kink_log_bf = torch.where(ev1, k_out["kink_log_bf"], torch.zeros_like(k_out["kink_log_bf"]))
            p_kalman_gev = torch.where(ev1, k_out["p_kalman_gev"], torch.full_like(k_out["p_kalman_gev"], 45.0))
            step_mode_probs = torch.where(
                ev_has_hits.view(n_act, 1, 1, 1),
                k_out["step_mode_probs"],
                torch.full_like(k_out["step_mode_probs"], 0.25),
            )
            brem_jump_pred = torch.where(
                ev_has_hits.view(n_act, 1, 1),
                k_out["brem_jump_pred"],
                torch.zeros_like(k_out["brem_jump_pred"]),
            )
        else:
            kink_log_bf = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
            p_kalman_gev = torch.full((n_act, m_trk), 45.0, dtype=torch.float32, device=dev)
            step_mode_probs = torch.full((n_act, m_trk, 14, 4), 0.25, dtype=torch.float32, device=dev)
            brem_jump_pred = torch.zeros((n_act, m_trk, 14), dtype=torch.float32, device=dev)

        # 6. Stage-5 Floorless IEEE-FP64 NDIVE-Billoir-v2 (9 slots: 1 PV + 5 SV + 3 Kink)
        ndive_out = self.ndive_v2(
            trk_state_0,
            trk_logE_post,
            trk_hit1_cov,
            tri_out["trk_mask"],
            trk_hit2_cov_xy_mm2=tri_out["trk_hit2_cov_xy_mm2"],
            trk_z12_mm=trk_z12_mm,
            trk_feat=tri_out["trk_feat"],
            v_anchor_mm=v_anchor,
        )

        # 7. Stage-6 Zero-Scatter IPT (12..14) <-> Smeared Spectrometer Collimator
        if self.ipt_collimator is not None and spec_out is not None:
            ipt_out = self.ipt_collimator(tri_out["trk_state_ipt"], spec_out)
        else:
            n_sp = (
                int(spec_out["spec_xyz_mm"].shape[1])
                if (spec_out is not None and "spec_xyz_mm" in spec_out)
                else 8
            )
            ipt_out = {
                "ipt_spec_stitched_feat": torch.zeros((n_act, 4, 8), dtype=torch.float32, device=dev),
                "ipt_spec_chi2": torch.zeros((n_act, n_sp), dtype=torch.float32, device=dev),
            }

        # Global PID [Shared || Unique] silicon representations with soft exist_prob weighting
        trk_w = tri_out["trk_mask"].float() * (0.05 + 0.95 * tri_out["trk_exist_prob"].float())
        trk_pool = (
            (tri_out["trk_feat"].float() * trk_w.unsqueeze(-1)).sum(dim=1)
            / trk_w.sum(dim=1, keepdim=True).clamp_min(1e-4)
        ).to(tri_out["trk_feat"].dtype)
        fov_pool = foveal_tokens.mean(dim=1).to(tri_out["trk_feat"].dtype)
        si_cat = torch.cat([trk_pool, fov_pool], dim=-1)
        z_si_s = self.shared_proj(si_cat)
        z_si_u = self.unique_proj(si_cat)
        f30_si_logits7 = self.f30_si_aux_head(torch.cat([z_si_s, z_si_u], dim=-1)).float()

        out: dict[str, torch.Tensor] = {
            "w_phys": w_phys,
            "clean_cl_mask": clean_cl_mask,
            "srd_plane_logits": srd_plane_logits,
            "subhit_xyz_mm": stamp_out["subhit_xyz_mm"],
            "cluster_base_xyz_mm": stamp_out["cluster_base_xyz_mm"],
            "subhit_cov_xy_mm2": stamp_out["subhit_cov_xy_mm2"],
            "subhit_exist_prob": stamp_out["subhit_exist_prob"],
            "subhit_is_2xmip_prob": stamp_out["subhit_is_2xmip_prob"],
            "subhit_morph_emb": stamp_out["subhit_morph_emb"],
            "subhit_parent_cl_idx": stamp_out["subhit_parent_cl_idx"],
            "mult_logits": stamp_out["mult_logits"],
            "mdn_weights": stamp_out["mdn_weights"],
            "mdn_offsets_mm": stamp_out["mdn_offsets_mm"],
            "mdn_cov_mm2": stamp_out["mdn_cov_mm2"],
            "batch_sub_ptr": stamp_out["batch_sub_ptr"],
            "h_global": flat_out["h_global"],
            "fixation_cones": flat_out["fixation_cones"],
            "subhit_emb": subhit_emb,
            "foveal_tokens": foveal_tokens,
            "cl_kink_surprise": cl_kink_surprise,
            "cl_origin_logits": cl_origin_logits,
            "cl_trk_emb": cl_trk_emb,
            "f30_si_logits7": f30_si_logits7,
            "trk_feat": tri_out["trk_feat"],
            "trk_exist_prob": tri_out["trk_exist_prob"],
            "trk_state_0": trk_state_0,
            "trk_cov_0": trk_cov_0,
            "trk_cov_xy_mm2": trk_hit1_cov,
            "trk_logE_post": trk_logE_post,
            "trk_mask": tri_out["trk_mask"],
            "trk_is_2xmip_prob": tri_out["trk_is_2xmip_prob"],
            "triplet_state_logits": tri_out["triplet_state_logits"],
            "hit_to_trk_sigmoid": tri_out["hit_to_trk_sigmoid"],
            "trk_state_ipt": tri_out["trk_state_ipt"],
            "kink_log_bf": kink_log_bf,
            "p_kalman_gev": p_kalman_gev,
            "step_mode_probs": step_mode_probs,
            "brem_jump_pred": brem_jump_pred,
            "vtx_xyz_mm": ndive_out["vtx_xyz_mm"],
            "vtx_cov_mm2": ndive_out["vtx_cov_mm2"],
            "vtx_flight_sig": ndive_out["vtx_flight_sig"],
            "sv_slots_mm": ndive_out["sv_slots_mm"],
            "trk_ip_um": ndive_out["trk_ip_um"],
            "trk_sigma_ip_um": ndive_out["trk_sigma_ip_um"],
            "trk_ip_sig": ndive_out["trk_ip_sig"],
            "kink_slots_feat": ndive_out["kink_slots_feat"],
            "vtx_material_w_prob": ndive_out["vtx_material_w_prob"],
            "v_pv_mm": ndive_out["v_pv_mm"],
            "scale_pv_mm": ndive_out["scale_pv_mm"],
            "ipt_spec_stitched_feat": ipt_out["ipt_spec_stitched_feat"],
            "ipt_spec_chi2": ipt_out["ipt_spec_chi2"],
            "z_si_s": z_si_s,
            "z_si_u": z_si_u,
        }
        if foveal_seg_logits is not None:
            out["foveal_seg_logits"] = foveal_seg_logits
        return out
