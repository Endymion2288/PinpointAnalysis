"""Gen5 Phase 1 (E1): 3D Calorimeter DAMPE Flank-Halo Desaturation, Non-Compensating
Tungsten e/h Decomposition, Causal 42-Doublet Log-Sinkhorn + 12 X-Only Optical-Time
Interpolation, and Heteroscedastic Vector Kinematics + Scale-Invariant NOMAD Head.

Implements Deliverable C Scheme 1 §3 & Deliverable E §E1 strictly under Gen5 rules:
  1. ZERO truth leakage in `forward()`: consumes strictly `PURE_OBS_KEYS`
     (`bar_station`, `bar_view_idx`/`bar_view`+`bar_idx`, `bar_pe_sat`, `bar_time_ns`,
     optional precomputed flanks or dense scint grid, plus spectrometer/PV obs summaries).
     `bar_true_edep_mev` and truth kinematics are strictly training-only inside `loss()`.
  2. Exact Tobit lower-bound guarantee:
       E_hat = E_floor * (1 + sat_mask * softplus(f_desat(flanks))) >= E_floor
     identically for every bar (exact equality for unsaturated bars, strict > for saturated).
  3. Structural tungsten non-compensation guarantee:
       kappa_had(s, f_late) = kappa_em(s) + softplus(delta_kappa_had) > kappa_em(s)
     initialized to PINPOINT's measured MC 10085-10088 sampling fractions (~23 EM / ~27 had).
  4. Strict SPD 2x2 transverse-momentum covariance via Cholesky factor:
       Sigma_pT = L_pT @ L_pT^T + sigma_0^2 I_2  (min_eig >= 0.25 GeV^2).
  5. 100% single-event i.i.d. (GroupNorm/LayerNorm only; zero BatchNorm or batch statistics)
     and AMP-safe (all log/exp/Sinkhorn/Cholesky/NOMAD math executes in FP32).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import (
    BC408_TAU_SCINT_NS,
    DBBDB51_SCINT_V_Z_SHIFT_MM,
    RM_W_MM,
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    SIPM_TIME_THR_PE,
    SPEED_OF_LIGHT_MM_PER_NS,
    WLS_GROUP_VELOCITY_MM_PER_NS,
    Gen5GeometryP0,
    load_geometry_p0,
)

# Exact 6 Fortune-boundary stations where legacy v3 `static_scint_stations` mispaired
# panels (17, 30, 43, 56, 69, 82) across the intermediate PinpointBlock boundaries.
LEGACY_MISPAIRED_STATIONS: tuple[int, ...] = (11, 18, 25, 32, 39, 46)

# Physical PINPOINT sampling fractions measured on MC 10085-10088 (GeV_shower / GeV_scint)
PINPOINT_KAPPA_EM_INIT: float = 22.8
PINPOINT_KAPPA_HAD_DELTA_INIT: float = 3.8  # -> kappa_had ~ 26.6 (> kappa_em)


@dataclass(frozen=True)
class CalorimeterDesatConfig:
    """Configuration controlling the E1-A..E 3D calorimeter ablation ladder."""

    d_model: int = 128
    d_out: int = 192
    n_stations: int = 54
    n_bars: int = 40
    k_top_bars: int = 12
    sinkhorn_iters: int = 3
    sinkhorn_eps: float = 0.25
    # Cumulative E1 rung flags
    enable_p0_geometry: bool = True      # False = E1-A legacy mispaired/shifted/3rd-PE walk
    enable_dampe_desat: bool = True      # True  = E1-D+ DAMPE flank-halo desaturator
    enable_eh_compensation: bool = True  # True  = E1-E  non-compensating tungsten e/h
    enable_kin_nomad_head: bool = True   # True  = E1-E  heteroscedastic Sigma_pT + NOMAD
    # Physical constants & numerical floors
    sipm_npix: float = SIPM_NPIX
    sipm_eff_pe_per_mev: float = SIPM_EFF_PE_PER_MEV_DBBDB51
    sat_pe_threshold: float = SIPM_SAT_FLAG_PE
    tobit_frac_cap: float = 0.995
    min_pt_sigma_gev: float = 0.50       # min_eig(Sigma_pT) >= 0.25 GeV^2
    max_pt_sigma_gev: float = 40.0
    max_desat_excess: float = 120.0
    dropout: float = 0.05


def e1_rung_cal_config(
    rung: str,
    *,
    d_model: int = 128,
    d_out: int = 192,
) -> CalorimeterDesatConfig:
    """Return canonical `CalorimeterDesatConfig` for deployable rungs `E1-A..E`."""
    r = rung.strip().upper()
    if r == "E1-A":
        return CalorimeterDesatConfig(
            d_model=d_model,
            d_out=d_out,
            enable_p0_geometry=False,
            enable_dampe_desat=False,
            enable_eh_compensation=False,
            enable_kin_nomad_head=False,
        )
    if r in ("E1-B", "E1-C"):
        return CalorimeterDesatConfig(
            d_model=d_model,
            d_out=d_out,
            enable_p0_geometry=True,
            enable_dampe_desat=False,
            enable_eh_compensation=False,
            enable_kin_nomad_head=False,
        )
    if r == "E1-D":
        return CalorimeterDesatConfig(
            d_model=d_model,
            d_out=d_out,
            enable_p0_geometry=True,
            enable_dampe_desat=True,
            enable_eh_compensation=False,
            enable_kin_nomad_head=False,
        )
    if r == "E1-E":
        return CalorimeterDesatConfig(
            d_model=d_model,
            d_out=d_out,
            enable_p0_geometry=True,
            enable_dampe_desat=True,
            enable_eh_compensation=True,
            enable_kin_nomad_head=True,
        )
    raise ValueError(f"Unknown deployable E1 rung {rung!r}; expected one of E1-A..E1-E")


def compute_tobit_floor_mev(
    pe_sat: torch.Tensor,
    *,
    sipm_npix: float = SIPM_NPIX,
    eff_pe_per_mev: float = SIPM_EFF_PE_PER_MEV_DBBDB51,
    frac_cap: float = 0.995,
) -> torch.Tensor:
    """Exact differentiable analytical Tobit energy lower bound `E_floor [MeV]` in FP32."""
    with torch.amp.autocast(device_type=pe_sat.device.type, enabled=False):
        pe = pe_sat.float().clamp_min(0.0)
        frac = (pe / float(sipm_npix)).clamp(0.0, float(frac_cap))
        npe_tobit = -float(sipm_npix) * torch.log1p(-frac)
        return npe_tobit / float(eff_pe_per_mev)


def unpack_bar_view_idx(bar_view_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack CSR uint8 `bar_view_idx = (view << 6) | bar_idx` into `(view, bar_idx)`."""
    vi = bar_view_idx.long()
    view = (vi >> 6) & 1
    bidx = vi & 63
    return view, bidx


def _make_flank_kernels() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fixed exact 3-channel DAMPE flank kernels matching `fast_rdf_extractor.hpp` bit-for-bit."""
    k_near = torch.tensor([[[[1.0, 1.0, 0.0, 1.0, 1.0]]]], dtype=torch.float32)  # (1,1,1,5)
    k_far = torch.tensor(
        [[[[1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]]]],
        dtype=torch.float32,
    )  # (1,1,1,13)
    k_long = torch.tensor(
        [[[
            [1.0, 1.0, 1.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0, 1.0],
        ]]],
        dtype=torch.float32,
    )  # (1,1,3,5)
    return k_near, k_far, k_long


def compute_dampe_flanks_on_grid(
    pe_grid: torch.Tensor,
    *,
    k_near: torch.Tensor | None = None,
    k_far: torch.Tensor | None = None,
    k_long: torch.Tensor | None = None,
    cap_u16: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorized 3-channel DAMPE flank computation on `(B, 2, 54, 40)` grid.

    Uses exact slice-sum arithmetic (0.0 floating-point Winograd/FFT drift), matching
    `fast_rdf_extractor.hpp` & `fast_csr_loader.py` bitwise (`atol == 0.0`):
      - `flank_near`: sum of `pe_sat` at `|db| in {1, 2}` (same station & view)
      - `flank_far`:  sum of `pe_sat` at `|db| in {3, 4, 5, 6}` (same station & view)
      - `flank_long`: sum of `pe_sat` at `|ds| == 1, |db| <= 2` (same view)
    """
    del k_near, k_far, k_long
    with torch.amp.autocast(device_type=pe_grid.device.type, enabled=False):
        x = pe_grid.float()  # (B, 2, 54, 40)
        n_st = x.shape[2]
        n_b = x.shape[3]
        # Lateral pad by 6 on each side -> (B, 2, 54, 52)
        gp = F.pad(x, (6, 6, 0, 0), mode="constant", value=0.0)
        f_near = gp[..., 4 : 4 + n_b] + gp[..., 5 : 5 + n_b] + gp[..., 7 : 7 + n_b] + gp[..., 8 : 8 + n_b]
        f_far = (
            gp[..., 0:n_b]
            + gp[..., 1 : 1 + n_b]
            + gp[..., 2 : 2 + n_b]
            + gp[..., 3 : 3 + n_b]
            + gp[..., 9 : 9 + n_b]
            + gp[..., 10 : 10 + n_b]
            + gp[..., 11 : 11 + n_b]
            + gp[..., 12 : 12 + n_b]
        )
        sum5 = f_near + x
        sp = F.pad(sum5, (0, 0, 1, 1), mode="constant", value=0.0)
        f_long = sp[:, :, 0:n_st, :] + sp[:, :, 2 : 2 + n_st, :]
        if cap_u16:
            f_near = f_near.clamp(0.0, 65535.0)
            f_far = f_far.clamp(0.0, 65535.0)
            f_long = f_long.clamp(0.0, 65535.0)
        return f_near, f_far, f_long


def _group_norm_channels(channels: int) -> int:
    for g in (8, 4, 2, 1):
        if channels % g == 0:
            return g
    return 1


class _ResBlock2D(nn.Module):
    """Single-event i.i.d. 2D residual block (GroupNorm + SiLU, zero BatchNorm)."""

    def __init__(self, channels: int, kernel_size: tuple[int, int] = (3, 5)) -> None:
        super().__init__()
        pad = (kernel_size[0] // 2, kernel_size[1] // 2)
        g = _group_norm_channels(channels)
        self.norm1 = nn.GroupNorm(g, channels)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False)
        self.norm2 = nn.GroupNorm(g, channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=kernel_size, padding=pad, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return x + h


class DAMPEFlankHaloDesaturator(nn.Module):
    """2D lateral-longitudinal residual CNN predicting clipped SiPM core excess.

    Reads on every `(station, view, bar)` cell:
      - local PE, Tobit floor, saturation flag, 1st-PE time & validity
      - exact 3-channel unsaturated DAMPE flanks (`near`, `far`, `long`)
      - orthogonal-view panel energy sum, saturation count, and energy-weighted centroid
      - physical bar coordinate and station cumulative X_0
    Guarantees exact algebraic Tobit lower bound:
      E_hat = E_floor * (1 + sat_mask * softplus(f_desat(flanks))) >= E_floor.
    """

    def __init__(
        self,
        geom: Gen5GeometryP0,
        *,
        hidden_ch: int = 48,
        out_feat_ch: int = 32,
        max_desat_excess: float = 120.0,
    ) -> None:
        super().__init__()
        self.max_desat_excess = float(max_desat_excess)
        self.out_feat_ch = int(out_feat_ch)

        # Static geometry coordinate maps: (2, 54, 40)
        st_x0 = torch.as_tensor(geom.station_x0 / max(geom.total_x0, 1.0), dtype=torch.float32)  # (54,)
        st_has_y = torch.as_tensor(geom.station_has_y.astype(np.float32), dtype=torch.float32)    # (54,)
        bar_x = torch.as_tensor((geom.bar_x_centers_mm - geom.x_scint_center) / 210.0, dtype=torch.float32)
        bar_y = torch.as_tensor((geom.bar_y_centers_mm - geom.y_scint_center) / 210.0, dtype=torch.float32)
        bar_coord = torch.stack([bar_x, bar_y], dim=0)[:, None, :].expand(2, geom.n_stations, geom.n_bars).clone()
        x0_map = st_x0[None, :, None].expand(2, geom.n_stations, geom.n_bars).clone()
        has_y_map = st_has_y[None, :, None].expand(2, geom.n_stations, geom.n_bars).clone()

        self.register_buffer("bar_coord_map", bar_coord)   # (2, 54, 40)
        self.register_buffer("x0_map", x0_map)             # (2, 54, 40)
        self.register_buffer("has_y_map", has_y_map)       # (2, 54, 40)

        # 15 input channels per (view, station, bar)
        in_ch = 15
        self.stem = nn.Conv2d(in_ch, hidden_ch, kernel_size=(3, 5), padding=(1, 2), bias=False)
        self.block1 = _ResBlock2D(hidden_ch, kernel_size=(3, 5))
        self.block2 = _ResBlock2D(hidden_ch, kernel_size=(3, 7))
        self.out_norm = nn.GroupNorm(_group_norm_channels(hidden_ch), hidden_ch)
        self.excess_head = nn.Conv2d(hidden_ch, 1, kernel_size=1)
        self.feat_head = nn.Conv2d(hidden_ch, out_feat_ch, kernel_size=1)

        # Start near true MC median saturated bar (~260 MeV = 1.30x E_floor via exp(softplus(-1.2)))
        nn.init.normal_(self.excess_head.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.excess_head.bias, -1.2)

    def forward(
        self,
        pe_grid: torch.Tensor,
        e_floor_grid: torch.Tensor,
        sat_mask_grid: torch.Tensor,
        flank_near: torch.Tensor,
        flank_far: torch.Tensor,
        flank_long: torch.Tensor,
        time_grid: torch.Tensor,
        time_valid_grid: torch.Tensor,
        *,
        enable_desat: bool = True,
    ) -> dict[str, torch.Tensor]:
        bsz, n_v, n_st, n_b = pe_grid.shape
        active = (pe_grid > 0.0).float()
        sat_f = sat_mask_grid.float()

        # Orthogonal view summary broadcast along bars: view 0 reads view 1, view 1 reads view 0
        orth_pe = pe_grid[:, [1, 0], :, :]
        orth_sat = sat_f[:, [1, 0], :, :]
        orth_sum_pe = orth_pe.sum(dim=-1, keepdim=True).expand(-1, -1, -1, n_b)
        orth_n_sat = orth_sat.sum(dim=-1, keepdim=True).expand(-1, -1, -1, n_b)
        # Mask orthogonal features on X-only stations (where view 1 does not physically exist)
        has_y_b = self.has_y_map[None, :, :, :].expand(bsz, -1, -1, -1)
        orth_valid = has_y_b
        orth_sum_pe = orth_sum_pe * orth_valid
        orth_n_sat = orth_n_sat * orth_valid

        # Relative event time (subtract per-event minimum valid bar time for shift invariance)
        with torch.amp.autocast(device_type=pe_grid.device.type, enabled=False):
            tv = time_valid_grid.bool()
            t_inf = torch.where(tv, time_grid.float(), torch.full_like(time_grid.float(), 1e6))
            t0 = t_inf.amin(dim=(1, 2, 3), keepdim=True)
            t0 = torch.where(t0 < 1e5, t0, torch.zeros_like(t0))
            dt_rel = torch.where(tv, (time_grid.float() - t0).clamp(-5.0, 100.0), torch.zeros_like(time_grid.float()))

        coord_b = self.bar_coord_map[None, :, :, :].expand(bsz, -1, -1, -1)
        x0_b = self.x0_map[None, :, :, :].expand(bsz, -1, -1, -1)

        feats = torch.stack(
            [
                active,
                torch.log1p(pe_grid.float().clamp_min(0.0)) / 10.0,
                (pe_grid.float() / SIPM_NPIX).clamp(0.0, 1.0),
                torch.log1p(e_floor_grid.float().clamp_min(0.0)) / 6.0,
                sat_f,
                torch.log1p(flank_near.float().clamp_min(0.0)) / 11.0,
                torch.log1p(flank_far.float().clamp_min(0.0)) / 11.0,
                torch.log1p(flank_long.float().clamp_min(0.0)) / 11.0,
                torch.log1p(orth_sum_pe.float().clamp_min(0.0)) / 12.0,
                (orth_n_sat.float() / 10.0).clamp(0.0, 4.0),
                tv.float(),
                torch.log1p(dt_rel.clamp_min(0.0)) / 4.0,
                coord_b,
                x0_b,
                has_y_b,
            ],
            dim=2,
        )  # (B, 2, 15, 54, 40)

        x_in = feats.reshape(bsz * n_v, 15, n_st, n_b)
        h = self.stem(x_in)
        h = self.block1(h)
        h = self.block2(h)
        h = F.silu(self.out_norm(h))

        raw_excess = self.excess_head(h).reshape(bsz, n_v, n_st, n_b)
        bar_ctx_feat = self.feat_head(h).reshape(bsz, n_v, self.out_feat_ch, n_st, n_b)

        # Exact algebraic Tobit lower bound in FP32 with constant O(1) log-space gradient across 3 decades:
        #   E_hat = E_floor * (1 + sat_mask * expm1(softplus(f_desat))) = E_floor * exp(sat_mask * softplus(f_desat)) >= E_floor
        with torch.amp.autocast(device_type=pe_grid.device.type, enabled=False):
            ef = e_floor_grid.float().clamp_min(0.0)
            if enable_desat:
                max_log_excess = math.log1p(max(self.max_desat_excess, 1.0))
                log_mult = F.softplus(raw_excess.float().clamp(-15.0, 15.0)).clamp_max(max_log_excess)
                excess_mult = torch.expm1(log_mult)
                e_hat = ef * (1.0 + sat_f.float() * excess_mult)
            else:
                excess_mult = torch.zeros_like(ef)
                e_hat = ef

        return {
            "e_hat_grid": e_hat,               # (B, 2, 54, 40) MeV, strictly >= e_floor_grid
            "excess_mult_grid": excess_mult,   # (B, 2, 54, 40) >= 0
            "bar_ctx_feat": bar_ctx_feat,      # (B, 2, C_feat, 54, 40)
            "dt_rel_grid": dt_rel,             # (B, 2, 54, 40) ns
        }


class CausalStereoSinkhorn3D(nn.Module):
    """Causal 42-doublet log-Sinkhorn stereo matcher + 12 X-only optical-time/stereo interpolator.

    Produces a unified 54-station 3D sequence with physical `(x, y, z)`, lateral Molière widths,
    prompt vs late 1st-PE fractions, and matched 3D deposit embeddings.
    """

    def __init__(
        self,
        geom: Gen5GeometryP0,
        *,
        in_bar_ch: int = 32,
        d_model: int = 128,
        k_top_bars: int = 12,
        sinkhorn_iters: int = 3,
        sinkhorn_eps: float = 0.25,
    ) -> None:
        super().__init__()
        self.n_stations = int(geom.n_stations)
        self.n_bars = int(geom.n_bars)
        self.k_top = int(min(k_top_bars, geom.n_bars))
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.sinkhorn_eps = float(sinkhorn_eps)
        self.d_model = int(d_model)

        doublet_idx = np.flatnonzero(geom.station_has_y).astype(np.int64)
        xonly_idx = np.flatnonzero(~geom.station_has_y).astype(np.int64)
        self.register_buffer("doublet_st_idx", torch.as_tensor(doublet_idx, dtype=torch.long))  # (42,)
        self.register_buffer("xonly_st_idx", torch.as_tensor(xonly_idx, dtype=torch.long))      # (12,)
        self.register_buffer("station_has_y", torch.as_tensor(geom.station_has_y, dtype=torch.bool))
        self.register_buffer("station_z_mm", torch.as_tensor(geom.station_z_mm, dtype=torch.float32))
        self.register_buffer("station_x0", torch.as_tensor(geom.station_x0, dtype=torch.float32))
        self.register_buffer("bar_x_mm", torch.as_tensor(geom.bar_x_centers_mm, dtype=torch.float32))
        self.register_buffer("bar_y_mm", torch.as_tensor(geom.bar_y_centers_mm, dtype=torch.float32))
        self.x_scint_center = float(geom.x_scint_center)
        self.y_scint_center = float(geom.y_scint_center)
        self.half_w = 0.5 * float(geom.raw_geometry.get("scint_detector_width", 420.0))

        # Precompute exact optical delays tau_vert(y_j) and tau_horiz(x_i) in ns
        # Vertical X-bar reads out at +y edge; horizontal Y-bar reads out at -x edge
        tau_vert_y = (self.half_w - (geom.bar_y_centers_mm - self.y_scint_center)) / WLS_GROUP_VELOCITY_MM_PER_NS
        tau_horiz_x = (self.half_w + (geom.bar_x_centers_mm - self.x_scint_center)) / WLS_GROUP_VELOCITY_MM_PER_NS
        self.register_buffer("tau_vert_y_ns", torch.as_tensor(tau_vert_y, dtype=torch.float32))    # (40,)
        self.register_buffer("tau_horiz_x_ns", torch.as_tensor(tau_horiz_x, dtype=torch.float32))  # (40,)

        # Learned bar affinity projection for Sinkhorn matching
        self.aff_x = nn.Linear(in_bar_ch, 16, bias=False)
        self.aff_y = nn.Linear(in_bar_ch, 16, bias=False)
        self.log_t_scale = nn.Parameter(torch.tensor(math.log(1.5), dtype=torch.float32))
        self.log_e_scale = nn.Parameter(torch.tensor(math.log(0.5), dtype=torch.float32))

        # Learned optical-time vs stereo-interpolation confidence gate for 12 X-only stations
        self.xonly_y_gate = nn.Sequential(
            nn.Linear(6, 24),
            nn.SiLU(),
            nn.Linear(24, 1),
        )

        # Project 3D station geometry + stereo + bar context -> d_model
        # 18 physical station observables + 2 * in_bar_ch pooled X/Y context
        st_in_dim = 18 + 2 * in_bar_ch
        self.station_proj = nn.Sequential(
            nn.LayerNorm(st_in_dim),
            nn.Linear(st_in_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

    def _log_sinkhorn(
        self,
        log_k: torch.Tensor,
        log_a: torch.Tensor,
        log_b: torch.Tensor,
    ) -> torch.Tensor:
        """Stabilized log-domain Sinkhorn-Knopp in FP32: returns transport plan Gamma `(B, 42, K, K)`."""
        u = torch.zeros_like(log_a)
        v = torch.zeros_like(log_b)
        for _ in range(self.sinkhorn_iters):
            u = log_a - torch.logsumexp(log_k + v[:, :, None, :], dim=-1)
            v = log_b - torch.logsumexp(log_k + u[:, :, :, None], dim=-2)
        log_gamma = log_k + u[:, :, :, None] + v[:, :, None, :]
        return torch.exp(log_gamma.clamp(-30.0, 2.0))

    def forward(
        self,
        e_hat_grid: torch.Tensor,       # (B, 2, 54, 40) MeV
        pe_grid: torch.Tensor,          # (B, 2, 54, 40) PE
        sat_mask_grid: torch.Tensor,    # (B, 2, 54, 40) bool/float
        time_grid: torch.Tensor,        # (B, 2, 54, 40) ns
        time_valid_grid: torch.Tensor,  # (B, 2, 54, 40) bool
        dt_rel_grid: torch.Tensor,      # (B, 2, 54, 40) ns
        bar_ctx_feat: torch.Tensor,     # (B, 2, C, 54, 40)
        *,
        z_shift_pinpoint_mm: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        bsz = e_hat_grid.shape[0]
        dev = e_hat_grid.device
        c_bar = bar_ctx_feat.shape[2]
        k = self.k_top

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_f = e_hat_grid.float().clamp_min(0.0)
            pe_f = pe_grid.float().clamp_min(0.0)
            sat_f = sat_mask_grid.float()
            t_f = time_grid.float()
            tv_f = time_valid_grid.bool()
            dt_f = dt_rel_grid.float()
            ctx_f = bar_ctx_feat.float()

            # Effective station Z (supports E1-A legacy -16.01 mm PinpointBlock shift)
            st_z = self.station_z_mm.clone()
            if abs(z_shift_pinpoint_mm) > 1e-6:
                st_z = torch.where(self.station_has_y, st_z, st_z + float(z_shift_pinpoint_mm))

            # --- 1. Causal 42-doublet vectorized Top-K Log-Sinkhorn stereo matching ---
            d_idx = self.doublet_st_idx  # (42,)
            ex_d = e_f[:, 0, d_idx, :]   # (B, 42, 40)
            ey_d = e_f[:, 1, d_idx, :]   # (B, 42, 40)
            tx_d = t_f[:, 0, d_idx, :]
            ty_d = t_f[:, 1, d_idx, :]
            tvx_d = tv_f[:, 0, d_idx, :]
            tvy_d = tv_f[:, 1, d_idx, :]

            # Select Top-K highest-energy bars per view per doublet station
            ex_top, ix_top = torch.topk(ex_d, k=k, dim=-1)  # (B, 42, K)
            ey_top, iy_top = torch.topk(ey_d, k=k, dim=-1)  # (B, 42, K)

            tx_top = torch.gather(tx_d, -1, ix_top)
            ty_top = torch.gather(ty_d, -1, iy_top)
            tvx_top = torch.gather(tvx_d, -1, ix_top)
            tvy_top = torch.gather(tvy_d, -1, iy_top)

            x_top = self.bar_x_mm[ix_top]           # (B, 42, K)
            y_top = self.bar_y_mm[iy_top]           # (B, 42, K)
            tau_h_top = self.tau_horiz_x_ns[ix_top] # (B, 42, K)
            tau_v_top = self.tau_vert_y_ns[iy_top]  # (B, 42, K)

            # Gather bar context embeddings for learned affinity: (B, 42, K, C)
            ctx_x_d = ctx_f[:, 0, :, d_idx, :].permute(0, 2, 3, 1)  # (B, 42, 40, C)
            ctx_y_d = ctx_f[:, 1, :, d_idx, :].permute(0, 2, 3, 1)
            ix_exp = ix_top[:, :, :, None].expand(-1, -1, -1, c_bar)
            iy_exp = iy_top[:, :, :, None].expand(-1, -1, -1, c_bar)
            fx_top = torch.gather(ctx_x_d, 2, ix_exp)
            fy_top = torch.gather(ctx_y_d, 2, iy_exp)

            # Exact optical-time coincidence residual:
            # (t_X(i) - tau_vert(y_j)) - (t_Y(j) - tau_horiz(x_i))
            dt_coinc = (tx_top[:, :, :, None] - tau_v_top[:, :, None, :]) - (
                ty_top[:, :, None, :] - tau_h_top[:, :, :, None]
            )  # (B, 42, K, K)
            both_tv = (tvx_top[:, :, :, None] & tvy_top[:, :, None, :]).float()
            t_cost = both_tv * (dt_coinc.abs().clamp_max(20.0) / (self.log_t_scale.exp().clamp(0.2, 10.0)))

            # Energy compatibility cost + learned bilinear affinity
            e_cost = (
                torch.log1p(ex_top[:, :, :, None]) - torch.log1p(ey_top[:, :, None, :])
            ).abs() * self.log_e_scale.exp().clamp(0.05, 5.0)

            qx = self.aff_x(fx_top)  # (B, 42, K, 16)
            qy = self.aff_y(fy_top)
            aff = torch.einsum("bsid,bsjd->bsij", qx, qy) / 4.0

            active_pair = (ex_top[:, :, :, None] > 0.0) & (ey_top[:, :, None, :] > 0.0)
            score = (aff - t_cost - e_cost) / max(self.sinkhorn_eps, 0.05)
            score = torch.where(active_pair, score.clamp(-20.0, 20.0), torch.full_like(score, -20.0))

            # Marginal weights proportional to desaturated energy (uniform floor when empty)
            ax = ex_top + 1e-6
            ay = ey_top + 1e-6
            ax = ax / ax.sum(dim=-1, keepdim=True)
            ay = ay / ay.sum(dim=-1, keepdim=True)
            gamma = self._log_sinkhorn(score, torch.log(ax), torch.log(ay))  # (B, 42, K, K)
            gamma = gamma / gamma.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-8)

            # Matched 3D doublet centroids, widths, Molière core fraction, and time-coinc quality
            x_d = (gamma * x_top[:, :, :, None]).sum(dim=(-1, -2))  # (B, 42)
            y_d = (gamma * y_top[:, :, None, :]).sum(dim=(-1, -2))  # (B, 42)
            dx2_d = (gamma * (x_top[:, :, :, None] - x_d[:, :, None, None]).square()).sum(dim=(-1, -2))
            dy2_d = (gamma * (y_top[:, :, None, :] - y_d[:, :, None, None]).square()).sum(dim=(-1, -2))
            r2_d = (x_top[:, :, :, None] - x_d[:, :, None, None]).square() + (
                y_top[:, :, None, :] - y_d[:, :, None, None]
            ).square()
            core_frac_d = (gamma * (r2_d <= (2.0 * RM_W_MM) ** 2).float()).sum(dim=(-1, -2))
            coinc_dt_d = (gamma * dt_coinc.abs().clamp_max(20.0) * both_tv).sum(dim=(-1, -2))

            # --- 2. Unified 54-station X centroids + 12 X-only Y reconstruction ---
            ex_all = e_f[:, 0, :, :]  # (B, 54, 40)
            ey_all = e_f[:, 1, :, :]  # (B, 54, 40)
            ex_sum = ex_all.sum(dim=-1)  # (B, 54)
            ey_sum = ey_all.sum(dim=-1)  # (B, 54)
            st_active = (ex_sum + ey_sum) > 0.0

            x_mean_all = (ex_all * self.bar_x_mm[None, None, :]).sum(dim=-1) / ex_sum.clamp_min(1e-6)
            x_mean_all = torch.where(ex_sum > 0.0, x_mean_all, torch.full_like(x_mean_all, self.x_scint_center))
            y_mean_all = (ey_all * self.bar_y_mm[None, None, :]).sum(dim=-1) / ey_sum.clamp_min(1e-6)
            y_mean_all = torch.where(ey_sum > 0.0, y_mean_all, torch.full_like(y_mean_all, self.y_scint_center))

            # Place Sinkhorn-matched (x_d, y_d) on active 42 doublets (both views active)
            both_d = (ex_sum[:, d_idx] > 0.0) & (ey_sum[:, d_idx] > 0.0)
            st_x = x_mean_all.clone()
            st_y = y_mean_all.clone()
            st_x[:, d_idx] = torch.where(both_d, x_d, x_mean_all[:, d_idx])
            st_y[:, d_idx] = torch.where(both_d, y_d, y_mean_all[:, d_idx])

            # Compute longitudinal stereo-interpolated Y for all 12 X-only stations from active XY doublets
            # Exact inverse-distance-weighted linear interpolation along z_mm from nearest up/down doublets
            z_d = st_z[d_idx]                  # (42,)
            z_xo = st_z[self.xonly_st_idx]     # (12,)
            has_y_d = ey_sum[:, d_idx] > 0.0   # (B, 42)
            # Signed dz = z_doublet - z_xonly: (12, 42)
            dz_mat = z_d[None, :] - z_xo[:, None]
            # Nearest downstream (dz > 0) and nearest upstream (dz < 0) active doublet
            dn_valid = (dz_mat[None, :, :] > 0.0) & has_y_d[:, None, :]
            up_valid = (dz_mat[None, :, :] < 0.0) & has_y_d[:, None, :]
            big = torch.full((bsz, len(self.xonly_st_idx), len(d_idx)), 1e9, dtype=torch.float32, device=dev)
            dn_dist = torch.where(dn_valid, dz_mat[None, :, :].abs(), big)
            up_dist = torch.where(up_valid, dz_mat[None, :, :].abs(), big)
            dn_min_d, dn_arg = dn_dist.min(dim=-1)  # (B, 12)
            up_min_d, up_arg = up_dist.min(dim=-1)  # (B, 12)
            y_d_src = st_y[:, d_idx]                # (B, 42)
            y_dn = torch.gather(y_d_src, 1, dn_arg)
            y_up = torch.gather(y_d_src, 1, up_arg)
            has_dn = dn_min_d < 1e8
            has_up = up_min_d < 1e8
            # Exact linear interpolation when bracketed, nearest neighbor when one-sided
            w_dn = up_min_d / (up_min_d + dn_min_d).clamp_min(1.0)
            y_interp_xo = torch.where(
                has_dn & has_up,
                w_dn * y_dn + (1.0 - w_dn) * y_up,
                torch.where(has_dn, y_dn, torch.where(has_up, y_up, torch.full_like(y_dn, self.y_scint_center))),
            )

            # Optical-time Y reconstruction on 12 X-only stations from 1st-PE shower-front ToF
            # Estimate reference event shower-front t0 at earliest active doublet with valid timing
            # t_shower_front(s) = t_bar(s, X) - tau_vert(y_s) - (z_s - z_0) / c
            t_x_d = (t_f[:, 0, d_idx, :] * (tv_f[:, 0, d_idx, :].float() * ex_d)).sum(dim=-1) / (
                (tv_f[:, 0, d_idx, :].float() * ex_d).sum(dim=-1).clamp_min(1e-6)
            )
            has_tx_d = (tv_f[:, 0, d_idx, :] & (ex_d > 0.0)).any(dim=-1)
            tau_v_est_d = (self.half_w - (st_y[:, d_idx] - self.y_scint_center)) / WLS_GROUP_VELOCITY_MM_PER_NS
            t_origin_d = t_x_d - tau_v_est_d - (z_d[None, :] - st_z[0]) / SPEED_OF_LIGHT_MM_PER_NS
            w_t0 = has_tx_d.float() * ex_sum[:, d_idx].clamp_min(0.0)
            t0_ref = (t_origin_d * w_t0).sum(dim=-1, keepdim=True) / w_t0.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            has_t0 = w_t0.sum(dim=-1, keepdim=True) > 0.0

            # On X-only stations: tau_vert_obs = t_x_xo - t0_ref - (z_xo - z_0)/c
            xo = self.xonly_st_idx
            ex_xo = e_f[:, 0, xo, :]
            tv_xo = tv_f[:, 0, xo, :]
            w_txo = tv_xo.float() * ex_xo
            t_x_xo = (t_f[:, 0, xo, :] * w_txo).sum(dim=-1) / w_txo.sum(dim=-1).clamp_min(1e-6)
            has_txo = w_txo.sum(dim=-1) > 0.0
            tau_v_obs = t_x_xo - t0_ref - (z_xo[None, :] - st_z[0]) / SPEED_OF_LIGHT_MM_PER_NS
            y_opt_xo = (
                self.y_scint_center + self.half_w - WLS_GROUP_VELOCITY_MM_PER_NS * tau_v_obs
            ).clamp(self.y_scint_center - self.half_w, self.y_scint_center + self.half_w)

            # Learned confidence gate blending optical-time Y and stereo-interpolated Y
            gate_in = torch.stack(
                [
                    (has_txo & has_t0).float(),
                    has_dn.float(),
                    has_up.float(),
                    torch.log1p(dn_min_d.clamp_max(2000.0)) / 8.0,
                    torch.log1p(up_min_d.clamp_max(2000.0)) / 8.0,
                    (y_opt_xo - y_interp_xo).abs().clamp_max(420.0) / 210.0,
                ],
                dim=-1,
            )  # (B, 12, 6)
            g_opt = torch.sigmoid(self.xonly_y_gate(gate_in).squeeze(-1)) * (has_txo & has_t0).float()
            y_xo_fused = g_opt * y_opt_xo + (1.0 - g_opt) * y_interp_xo
            st_y = st_y.clone()
            st_y[:, xo] = y_xo_fused

            # --- 3. Assemble unified 54-station 3D physical features + energy-pooled bar context ---
            st_xyz = torch.stack([st_x, st_y, st_z[None, :].expand(bsz, -1)], dim=-1)  # (B, 54, 3)

            # Station deposit energy (MeV): sum of active views per station
            e_dep_mev = ex_sum + ey_sum  # (B, 54) total desaturated scintillator MeV in station

            # Lateral RMS widths (mm) across all 54 stations (clone before indexed write for autograd safety)
            sx_base = torch.sqrt(
                (
                    (ex_all * (self.bar_x_mm[None, None, :] - st_x[:, :, None]).square()).sum(dim=-1)
                    / ex_sum.clamp_min(1e-6)
                ).clamp_min(1e-8)
            )
            sy_base = torch.sqrt(
                (
                    (ey_all * (self.bar_y_mm[None, None, :] - st_y[:, :, None]).square()).sum(dim=-1)
                    / ey_sum.clamp_min(1e-6)
                ).clamp_min(1e-8)
            )
            sx_all = sx_base.clone()
            sy_all = sy_base.clone()
            sx_all[:, d_idx] = torch.where(both_d, torch.sqrt(dx2_d.clamp_min(1e-8)), sx_base[:, d_idx])
            sy_all[:, d_idx] = torch.where(both_d, torch.sqrt(dy2_d.clamp_min(1e-8)), sy_base[:, d_idx])

            core_frac = torch.zeros((bsz, self.n_stations), dtype=torch.float32, device=dev)
            core_frac[:, d_idx] = torch.where(both_d, core_frac_d, torch.zeros_like(core_frac_d))
            # On X-only stations compute 1D Molière core fraction |x - x_c| <= 2 R_M
            core_xo = (
                (ex_all[:, xo, :] * ((self.bar_x_mm[None, None, :] - st_x[:, xo, None]).abs() <= 2.0 * RM_W_MM).float()).sum(dim=-1)
                / ex_sum[:, xo].clamp_min(1e-6)
            )
            core_frac[:, xo] = core_xo

            coinc_dt = torch.zeros((bsz, self.n_stations), dtype=torch.float32, device=dev)
            coinc_dt[:, d_idx] = coinc_dt_d

            # Slow-neutron / delayed hadronic activity fraction: energy with dt_rel > 2.5 ns
            late_mask = (tv_f & (dt_f > 2.5)).float()
            e_late = (e_f * late_mask).sum(dim=(1, 3))  # (B, 54)
            f_late = (e_late / e_dep_mev.clamp_min(1e-6)).clamp(0.0, 1.0)

            # Longitudinal energy gradient d(log1p(E))/dX0
            log_e = torch.log1p(e_dep_mev)
            d_log_e = torch.zeros_like(log_e)
            d_log_e[:, 1:] = log_e[:, 1:] - log_e[:, :-1]

            n_sat_st = sat_f.sum(dim=(1, 3))            # (B, 54)
            n_act_st = (pe_f > 0.0).float().sum(dim=(1, 3))
            sat_frac_st = (n_sat_st / n_act_st.clamp_min(1.0)).clamp(0.0, 1.0)
            pe_sum_st = pe_f.sum(dim=(1, 3))

            # Energy-weighted pooled bar context per view per station: (B, 54, 2*C)
            wx_norm = ex_all / ex_sum[:, :, None].clamp_min(1e-6)  # (B, 54, 40)
            wy_norm = ey_all / ey_sum[:, :, None].clamp_min(1e-6)
            ctx_x_pool = torch.einsum("bsk,bcsk->bsc", wx_norm, ctx_f[:, 0])
            ctx_y_pool = torch.einsum("bsk,bcsk->bsc", wy_norm, ctx_f[:, 1])

            phys_st = torch.stack(
                [
                    st_active.float(),
                    self.station_has_y.float()[None, :].expand(bsz, -1),
                    (st_x - self.x_scint_center) / 210.0,
                    (st_y - self.y_scint_center) / 210.0,
                    (st_z[None, :].expand(bsz, -1) + 2350.0) / 700.0,
                    (self.station_x0[None, :].expand(bsz, -1)) / 160.0,
                    torch.log1p(pe_sum_st) / 12.0,
                    log_e / 10.0,
                    d_log_e / 5.0,
                    torch.log1p(ex_sum) / 10.0,
                    torch.log1p(ey_sum) / 10.0,
                    (sx_all / 100.0).clamp(0.0, 3.0),
                    (sy_all / 100.0).clamp(0.0, 3.0),
                    core_frac,
                    f_late,
                    sat_frac_st,
                    (n_act_st / 40.0).clamp(0.0, 2.0),
                    (coinc_dt / 5.0).clamp(0.0, 4.0),
                ],
                dim=-1,
            )  # (B, 54, 18)

            st_cat = torch.cat([phys_st, ctx_x_pool, ctx_y_pool], dim=-1)  # (B, 54, 18 + 2C)
            st_tokens = self.station_proj(st_cat)

            # Pure-observable 3D shower-start anchor (earliest active station with >= 15 PE)
            act15 = pe_sum_st >= 15.0
            st_idx_grid = torch.arange(self.n_stations, device=dev)[None, :].expand(bsz, -1)
            first_idx = torch.where(act15, st_idx_grid, torch.full_like(st_idx_grid, self.n_stations)).amin(dim=-1)
            first_clamped = first_idx.clamp(0, self.n_stations - 1)
            # Energy-weighted centroid over first 3 active stations for stable XY
            near_start = (st_idx_grid >= first_clamped[:, None]) & (st_idx_grid <= (first_clamped[:, None] + 2))
            w_st = e_dep_mev * near_start.float()
            w_st_sum = w_st.sum(dim=-1).clamp_min(1e-6)
            anc_x = (st_x * w_st).sum(dim=-1) / w_st_sum
            anc_y = (st_y * w_st).sum(dim=-1) / w_st_sum
            anc_z = st_z[first_clamped] - 7.5  # half-block upstream tungsten slab offset
            has_any = act15.any(dim=-1)
            anc_x = torch.where(has_any, anc_x, torch.full_like(anc_x, self.x_scint_center))
            anc_y = torch.where(has_any, anc_y, torch.full_like(anc_y, self.y_scint_center))
            anc_z = torch.where(has_any, anc_z, torch.full_like(anc_z, float(st_z[0].item())))
            cal_pv_anchor = torch.stack([anc_x, anc_y, anc_z], dim=-1)  # (B, 3)

        return {
            "station_tokens": st_tokens,       # (B, 54, d_model)
            "station_valid": st_active,        # (B, 54) bool
            "station_xyz_mm": st_xyz,          # (B, 54, 3)
            "station_e_dep_mev": e_dep_mev,    # (B, 54) MeV
            "station_f_late": f_late,          # (B, 54)
            "station_core_frac": core_frac,    # (B, 54)
            "station_width_mm": 0.5 * (sx_all + sy_all),  # (B, 54)
            "cal_pv_anchor_mm": cal_pv_anchor, # (B, 3)
        }


class _Conv1DSeqBlock(nn.Module):
    """Fast deterministic residual 1D Conv + SwiGLU block over the 54-station sequence."""

    def __init__(self, d_model: int, kernel_size: int = 5, dropout: float = 0.05) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.dw = nn.Conv1d(
            d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model
        )
        self.pw = nn.Linear(d_model, d_model)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = int(d_model * 2)
        self.w_gate = nn.Linear(d_model, hidden * 2)
        self.w_out = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 54, D)
        h = self.norm1(x)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        x = x + self.drop(self.pw(F.silu(h)))
        h2 = self.norm2(x)
        g, v = self.w_gate(h2).chunk(2, dim=-1)
        x = x + self.drop(self.w_out(F.silu(g) * v))
        return x


class TungstenEHCompensator(nn.Module):
    """Non-compensating tungsten e/h energy decomposition over the 54-station 3D sequence.

    Predicts per-station EM fraction alpha_EM in (0, 1) and depth/late-time-conditioned
    calibration scales strictly enforcing:
        kappa_had(s, f_late) > kappa_em(s) > 0.
    """

    def __init__(self, n_stations: int = 54, d_model: int = 128, dropout: float = 0.05) -> None:
        super().__init__()
        self.seq1 = _Conv1DSeqBlock(d_model, kernel_size=5, dropout=dropout)
        self.seq2 = _Conv1DSeqBlock(d_model, kernel_size=7, dropout=dropout)
        self.norm = nn.LayerNorm(d_model)

        self.alpha_head = nn.Linear(d_model + 3, 1)
        # Depth-conditioned EM & hadronic sampling-fraction scales (GeV_shower / GeV_scint)
        self.kappa_em_depth = nn.Parameter(torch.zeros(n_stations, dtype=torch.float32))
        self.kappa_had_delta_depth = nn.Parameter(torch.zeros(n_stations, dtype=torch.float32))
        self.kappa_em_mod = nn.Linear(d_model, 1)
        self.kappa_had_mod = nn.Linear(d_model + 1, 1)

        nn.init.zeros_(self.kappa_em_mod.weight)
        nn.init.zeros_(self.kappa_em_mod.bias)
        nn.init.zeros_(self.kappa_had_mod.weight)
        nn.init.zeros_(self.kappa_had_mod.bias)

    def forward(
        self,
        station_tokens: torch.Tensor,     # (B, 54, D)
        station_e_dep_mev: torch.Tensor,  # (B, 54) MeV
        station_f_late: torch.Tensor,     # (B, 54)
        station_core_frac: torch.Tensor,  # (B, 54)
        station_width_mm: torch.Tensor,   # (B, 54)
        *,
        enable_eh: bool = True,
    ) -> dict[str, torch.Tensor]:
        h = self.norm(self.seq2(self.seq1(station_tokens)))  # (B, 54, D)

        with torch.amp.autocast(device_type=h.device.type, enabled=False):
            hf = h.float()
            e_gev_vis = station_e_dep_mev.float().clamp_min(0.0) * 1e-3  # GeV in scintillator
            fl = station_f_late.float()
            cf = station_core_frac.float()
            wm = (station_width_mm.float() / 50.0).clamp(0.0, 5.0)

            alpha_in = torch.cat([hf, fl[..., None], cf[..., None], wm[..., None]], dim=-1)
            alpha_em = torch.sigmoid(self.alpha_head(alpha_in).squeeze(-1))  # (B, 54) in (0, 1)

            if enable_eh:
                # Base kappa_em initialized at ~22.8, strictly positive in [5, 80]
                raw_em = self.kappa_em_depth[None, :] + 0.5 * torch.tanh(self.kappa_em_mod(hf).squeeze(-1))
                kappa_em = (PINPOINT_KAPPA_EM_INIT * torch.exp(raw_em.clamp(-1.0, 1.0))).clamp(5.0, 80.0)
                # Strict algebraic guarantee: kappa_had > kappa_em everywhere!
                raw_dhad = (
                    self.kappa_had_delta_depth[None, :]
                    + self.kappa_had_mod(torch.cat([hf, fl[..., None]], dim=-1)).squeeze(-1)
                )
                delta_had = F.softplus(raw_dhad + math.log(math.expm1(PINPOINT_KAPPA_HAD_DELTA_INIT))) + 0.25
                kappa_had = (kappa_em + delta_had).clamp(max=120.0)
            else:
                kappa_em = torch.full_like(e_gev_vis, PINPOINT_KAPPA_EM_INIT)
                kappa_had = torch.full_like(e_gev_vis, PINPOINT_KAPPA_EM_INIT + 0.25)

            e_em_gev = alpha_em * kappa_em * e_gev_vis
            e_had_gev = (1.0 - alpha_em) * kappa_had * e_gev_vis
            e_cal_gev = e_em_gev + e_had_gev

        return {
            "station_tokens": h,           # (B, 54, D)
            "alpha_em_station": alpha_em,  # (B, 54)
            "kappa_em_station": kappa_em,  # (B, 54)
            "kappa_had_station": kappa_had,# (B, 54), strictly > kappa_em_station
            "e_em_station_gev": e_em_gev,  # (B, 54)
            "e_had_station_gev": e_had_gev,# (B, 54)
            "e_cal_station_gev": e_cal_gev,# (B, 54)
        }


def _safe_hypot(x: torch.Tensor, y: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Autograd-safe Euclidean 2-norm avoiding `d(sqrt(0))/dx = inf/NaN` at `(0, 0)`."""
    return torch.sqrt(x * x + y * y + eps * eps)


def _safe_norm(v: torch.Tensor, dim: int = -1, keepdim: bool = False, eps: float = 1e-4) -> torch.Tensor:
    """Autograd-safe vector L2 norm avoiding `NaN` gradients on zero vectors."""
    return torch.sqrt(v.square().sum(dim=dim, keepdim=keepdim) + eps * eps)


class HeteroscedasticNOMADKinematicsHead(nn.Module):
    """Heteroscedastic joint vector kinematic regressor + Cholesky 2x2 Sigma_pT + NOMAD invariants.

    Outputs:
      - `kin_vec_pred`: `(B, 5)` = `[log1p(pz_vis), px_vis, py_vis, log1p(E_had), log1p(E_lep)]`
      - `cov_pt_gev2`:  `(B, 2, 2)` strictly SPD (`min_eig >= sigma_0^2 = 0.25 GeV^2`)
      - `nomad_feat`:   `(B, 8)` scale-invariant & covariance-whitened NOMAD invariants
        `[chi2_pt_miss, log1p(chi2_pt_miss), cos_philH, Q_T, log1p(Q_T), M_T_tau, log1p(M_T_tau), em_frac]`
    """

    def __init__(
        self,
        d_cal: int,
        *,
        spec_dim: int = 8,
        min_pt_sigma_gev: float = 0.50,
        max_pt_sigma_gev: float = 40.0,
    ) -> None:
        super().__init__()
        self.min_sigma = float(min_pt_sigma_gev)
        self.max_sigma = float(max_pt_sigma_gev)

        # Input: pooled cal embedding (d_cal) + 14 physics vector prior features + spec_dim
        in_dim = int(d_cal) + 14 + int(spec_dim)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 192),
            nn.SiLU(),
            nn.Linear(192, 128),
            nn.SiLU(),
        )
        # Predicts:
        #   [d_log1p_pz, d_px, d_py, d_log1p_ehad, d_log1p_elep,  (5)
        #    cand_px, cand_py,                                     (2)
        #    L00_raw, L10_raw, L11_raw,                            (3)
        #    cos_philH_resid]                                      (1)
        self.head = nn.Linear(128, 11)
        # Initialize Cholesky diag near ~3.0 GeV (realistic PINPOINT calorimetric resolution)
        nn.init.zeros_(self.head.weight)
        init_bias = torch.zeros(11, dtype=torch.float32)
        init_bias[7] = 2.5   # softplus(2.5) + 0.5 ~ 3.08 GeV
        init_bias[9] = 2.5
        self.head.bias.data.copy_(init_bias)

    def forward(
        self,
        cal_emb: torch.Tensor,             # (B, d_cal)
        station_xyz_mm: torch.Tensor,      # (B, 54, 3)
        e_em_station_gev: torch.Tensor,    # (B, 54)
        e_had_station_gev: torch.Tensor,   # (B, 54)
        pv_anchor_mm: torch.Tensor,        # (B, 3)
        spec_kin_feat: torch.Tensor,       # (B, 8): [has_mu, log1p(p_mu), q_p, p_mu_x, p_mu_y, p_mu_z, has_dimuon, nonbore]
    ) -> dict[str, torch.Tensor]:
        with torch.amp.autocast(device_type=cal_emb.device.type, enabled=False):
            # Directional unit vectors from PV anchor to each 3D station deposit.
            # Add a 200 mm longitudinal lever-arm regularizer so 10.5 mm bar quantization at
            # dz = 15..30 mm cannot produce unphysical 350 mrad (300 GeV) fake transverse kicks!
            dr = station_xyz_mm.float() - pv_anchor_mm.float()[:, None, :]  # (B, 54, 3)
            dr_z = dr[:, :, 2].clamp_min(0.0) + 200.0
            dr_fwd = torch.stack([dr[:, :, 0], dr[:, :, 1], dr_z], dim=-1)
            u_vec = dr_fwd / _safe_norm(dr_fwd, dim=-1, keepdim=True, eps=1.0)

            e_em = e_em_station_gev.float().clamp_min(0.0)
            e_had = e_had_station_gev.float().clamp_min(0.0)

            p_em_vec = (e_em[:, :, None] * u_vec).sum(dim=1)    # (B, 3) GeV
            p_had_vec = (e_had[:, :, None] * u_vec).sum(dim=1)  # (B, 3) GeV

            # Add in-bore spectrometer muon momentum when present
            sf = spec_kin_feat.float()
            has_mu = sf[:, 0:1].clamp(0.0, 1.0)
            p_mu_vec = sf[:, 3:6] * has_mu  # (B, 3) GeV

            # Physics prior vectors: leading candidate = muon (if in-bore) else EM shower core
            p_cand0 = has_mu * p_mu_vec + (1.0 - has_mu) * p_em_vec
            p_had0 = p_had_vec + has_mu * p_em_vec
            p_tot0 = p_cand0 + p_had0

            e_em_sum = e_em.sum(dim=-1)
            e_had_sum = e_had.sum(dim=-1)
            e_tot_cal = (e_em_sum + e_had_sum).clamp_min(1e-4)
            em_frac_global = (e_em_sum / e_tot_cal).clamp(0.0, 1.0)

            e_lep0 = _safe_norm(p_cand0, dim=-1, eps=1e-3)
            e_had0 = _safe_norm(p_had0, dim=-1, eps=1e-3)
            pz0 = p_tot0[:, 2].clamp_min(0.0)
            px0 = p_tot0[:, 0].clamp(-40.0, 40.0)
            py0 = p_tot0[:, 1].clamp(-40.0, 40.0)

            prior_feat = torch.stack(
                [
                    torch.log1p(pz0) / 8.0,
                    px0 / 20.0,
                    py0 / 20.0,
                    torch.log1p(e_had0) / 8.0,
                    torch.log1p(e_lep0) / 8.0,
                    p_cand0[:, 0].clamp(-40.0, 40.0) / 20.0,
                    p_cand0[:, 1].clamp(-40.0, 40.0) / 20.0,
                    p_had0[:, 0].clamp(-40.0, 40.0) / 20.0,
                    p_had0[:, 1].clamp(-40.0, 40.0) / 20.0,
                    torch.log1p(_safe_hypot(px0, py0, eps=1e-3)) / 4.0,
                    em_frac_global,
                    torch.log1p(e_tot_cal) / 8.0,
                    (pv_anchor_mm.float()[:, 2] + 2350.0) / 700.0,
                    _safe_hypot(pv_anchor_mm.float()[:, 0], pv_anchor_mm.float()[:, 1], eps=1e-2) / 200.0,
                ],
                dim=-1,
            )  # (B, 14)

            h = self.mlp(torch.cat([cal_emb.float(), prior_feat, sf], dim=-1))
            raw = self.head(h)

            # 5D kinematic vector prediction: [log1p(pz), px, py, log1p(E_had), log1p(E_lep)]
            log1p_pz = (torch.log1p(pz0) + raw[:, 0].clamp(-4.0, 4.0)).clamp(0.0, 10.0)
            px_vis = (0.25 * px0 + raw[:, 1].clamp(-40.0, 40.0)).clamp(-100.0, 100.0)
            py_vis = (0.25 * py0 + raw[:, 2].clamp(-40.0, 40.0)).clamp(-100.0, 100.0)
            log1p_ehad = (torch.log1p(e_had0) + raw[:, 3].clamp(-4.0, 4.0)).clamp(0.0, 10.0)
            log1p_elep = (torch.log1p(e_lep0) + raw[:, 4].clamp(-4.0, 4.0)).clamp(0.0, 10.0)
            kin_vec_pred = torch.stack([log1p_pz, px_vis, py_vis, log1p_ehad, log1p_elep], dim=-1)

            # Decomposed transverse candidate & recoil momenta preserving pt_cand + pt_had = pt_vis
            pt_vis = torch.stack([px_vis, py_vis], dim=-1)  # (B, 2)
            pt_cand = torch.stack(
                [
                    (0.25 * p_cand0[:, 0].clamp(-40.0, 40.0) + raw[:, 5].clamp(-30.0, 30.0)).clamp(-100.0, 100.0),
                    (0.25 * p_cand0[:, 1].clamp(-40.0, 40.0) + raw[:, 6].clamp(-30.0, 30.0)).clamp(-100.0, 100.0),
                ],
                dim=-1,
            )
            pt_had = pt_vis - pt_cand

            # Strictly SPD 2x2 Cholesky covariance: Sigma_pT = L @ L^T + sigma_0^2 I_2
            # Because sigma_0^2 I_2 is added explicitly, min_eig(Sigma_pT) >= sigma_0^2 = 0.25 GeV^2!
            s0 = self.min_sigma
            l00 = (F.softplus(raw[:, 7]) + 0.05).clamp(max=self.max_sigma)
            l11 = (F.softplus(raw[:, 9]) + 0.05).clamp(max=self.max_sigma)
            # Bound off-diagonal correlation smoothly
            l10 = (torch.tanh(raw[:, 8] * 0.5) * 0.95 * l11).clamp(-self.max_sigma, self.max_sigma)

            zero = torch.zeros_like(l00)
            l_mat = torch.stack(
                [torch.stack([l00, zero], dim=-1), torch.stack([l10, l11], dim=-1)],
                dim=-2,
            )  # (B, 2, 2)
            eye2 = torch.eye(2, dtype=torch.float32, device=cal_emb.device)[None, :, :]
            cov_pt = torch.bmm(l_mat, l_mat.transpose(-1, -2)) + (s0 * s0) * eye2

            # Exact closed-form 2x2 inverse for covariance-whitened chi2_pt_miss
            s_xx = cov_pt[:, 0, 0]
            s_xy = cov_pt[:, 0, 1]
            s_yy = cov_pt[:, 1, 1]
            det = (s_xx * s_yy - s_xy * s_xy).clamp_min(1e-6)
            chi2_pt = (
                (s_yy * px_vis * px_vis - 2.0 * s_xy * px_vis * py_vis + s_xx * py_vis * py_vis) / det
            ).clamp(0.0, 1e4)

            # Scale-invariant NOMAD transverse invariants: cos(phi_lH), Q_T, M_T^tau (all autograd-safe!)
            pt_c_mag = _safe_hypot(pt_cand[:, 0], pt_cand[:, 1], eps=1e-3)
            pt_h_mag = _safe_hypot(pt_had[:, 0], pt_had[:, 1], eps=1e-3)
            cos_geom = (
                (pt_cand[:, 0] * pt_had[:, 0] + pt_cand[:, 1] * pt_had[:, 1])
                / (pt_c_mag * pt_h_mag + 1e-3)
            ).clamp(-0.995, 0.995)
            # Smooth bounded residual refinement for cos(phi_lH) in [-1, 1]
            cos_philH = torch.tanh(0.5 * torch.log((1.0 + cos_geom) / (1.0 - cos_geom)) + 0.5 * raw[:, 10].clamp(-3.0, 3.0))

            pz_pred = torch.expm1(log1p_pz)
            e_lep_pred = torch.expm1(log1p_elep)
            e_had_pred = torch.expm1(log1p_ehad)
            p_cand_3d = torch.stack([pt_cand[:, 0], pt_cand[:, 1], e_lep_pred], dim=-1)
            p_tot_3d = torch.stack([px_vis, py_vis, pz_pred], dim=-1)
            cross_3d = torch.linalg.cross(p_cand_3d, p_tot_3d, dim=-1)
            q_t = (
                _safe_norm(cross_3d, dim=-1, eps=1e-3)
                / _safe_norm(p_tot_3d, dim=-1, eps=0.5).clamp_min(0.5)
            ).clamp(0.0, 100.0)

            # Transverse mass M_T^tau using p_T,miss = -p_T,vis
            pt_miss_mag = _safe_hypot(px_vis, py_vis, eps=1e-3)
            cos_dphi_cm = (
                -(pt_cand[:, 0] * px_vis + pt_cand[:, 1] * py_vis)
                / (pt_c_mag * pt_miss_mag + 1e-3)
            ).clamp(-1.0, 1.0)
            m_t_tau = torch.sqrt((2.0 * pt_c_mag * pt_miss_mag * (1.0 - cos_dphi_cm)).clamp_min(0.0) + 1e-4)

            nomad_feat = torch.stack(
                [
                    chi2_pt.clamp_max(50.0) / 10.0,
                    torch.log1p(chi2_pt) / 4.0,
                    cos_philH,
                    q_t.clamp_max(30.0) / 10.0,
                    torch.log1p(q_t) / 3.0,
                    m_t_tau.clamp_max(50.0) / 15.0,
                    torch.log1p(m_t_tau) / 4.0,
                    em_frac_global,
                ],
                dim=-1,
            )  # (B, 8)

        return {
            "kin_vec_pred": kin_vec_pred,  # (B, 5)
            "cov_pt_gev2": cov_pt,         # (B, 2, 2) SPD
            "L_pt_gev": l_mat,             # (B, 2, 2)
            "pt_cand_gev": pt_cand,        # (B, 2)
            "pt_had_gev": pt_had,          # (B, 2)
            "nomad_feat": nomad_feat,      # (B, 8)
            "chi2_pt_miss": chi2_pt,       # (B,)
            "cos_philH": cos_philH,        # (B,)
            "Q_T_gev": q_t,                # (B,)
            "M_T_tau_gev": m_t_tau,        # (B,)
            "em_frac_global": em_frac_global,  # (B,)
            "pz_vis_gev": pz_pred,         # (B,)
            "e_had_gev": e_had_pred,       # (B,)
            "e_lep_gev": e_lep_pred,       # (B,)
        }


class CalorimeterDesat3DEncoder(nn.Module):
    """Full 3D Hit-Level Calorimeter Encoder for Gen5 Phase 1 (`E1-A..E`).

    Strictly pure-observable in `forward(batch)` (`atol = 0.0` truth invariance &
    `<= 1e-6` single-event i.i.d. invariance). Accepts either padded CSR bar tensors
    (`bar_station`, `bar_view_idx` or `bar_view`+`bar_idx`, `bar_pe_sat`, `bar_time_ns`,
    `bar_valid`) OR pre-scattered dense grids (`scint_pe_grid`, `scint_time_grid`,
    `scint_time_valid_grid`).
    """

    def __init__(
        self,
        cfg: CalorimeterDesatConfig | None = None,
        geom: Gen5GeometryP0 | None = None,
    ) -> None:
        super().__init__()
        self.cfg = cfg or CalorimeterDesatConfig()
        self.geom = geom if geom is not None else load_geometry_p0()

        kn, kf, kl = _make_flank_kernels()
        self.register_buffer("k_flank_near", kn)
        self.register_buffer("k_flank_far", kf)
        self.register_buffer("k_flank_long", kl)

        self.desat = DAMPEFlankHaloDesaturator(
            self.geom,
            hidden_ch=48,
            out_feat_ch=32,
            max_desat_excess=self.cfg.max_desat_excess,
        )
        self.stereo = CausalStereoSinkhorn3D(
            self.geom,
            in_bar_ch=32,
            d_model=self.cfg.d_model,
            k_top_bars=self.cfg.k_top_bars,
            sinkhorn_iters=self.cfg.sinkhorn_iters,
            sinkhorn_eps=self.cfg.sinkhorn_eps,
        )
        self.eh_comp = TungstenEHCompensator(
            n_stations=self.cfg.n_stations,
            d_model=self.cfg.d_model,
            dropout=self.cfg.dropout,
        )

        # Learned multi-query attention pooling over 54 stations -> d_out + 6 zone tokens
        self.n_zone_tokens = 6
        self.pool_q = nn.Parameter(torch.randn(2, self.cfg.d_model) * 0.02)
        self.zone_tok_proj = nn.Linear(self.cfg.d_model, self.cfg.d_out)
        self.cal_out_proj = nn.Sequential(
            nn.LayerNorm(self.cfg.d_model * 2 + 8),
            nn.Linear(self.cfg.d_model * 2 + 8, self.cfg.d_out),
            nn.SiLU(),
            nn.Linear(self.cfg.d_out, self.cfg.d_out),
        )
        self.kin_head = HeteroscedasticNOMADKinematicsHead(
            d_cal=self.cfg.d_out,
            spec_dim=8,
            min_pt_sigma_gev=self.cfg.min_pt_sigma_gev,
            max_pt_sigma_gev=self.cfg.max_pt_sigma_gev,
        )
        # Fuse NOMAD invariants into final calorimeter embedding + zone tokens when enabled (E1-E)
        self.nomad_fuse = nn.Sequential(
            nn.LayerNorm(self.cfg.d_out + 8 + 5),
            nn.Linear(self.cfg.d_out + 8 + 5, self.cfg.d_out),
            nn.SiLU(),
            nn.Linear(self.cfg.d_out, self.cfg.d_out),
        )
        self.nomad_tok_proj = nn.Sequential(
            nn.LayerNorm(8 + 5),
            nn.Linear(8 + 5, self.cfg.d_out),
            nn.SiLU(),
        )

    def _scatter_to_grid(
        self,
        batch: Mapping[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor] | None]:
        """Convert padded bar sequence OR dense grid inputs into `(pe_grid, time_grid, time_valid_grid)`."""
        n_st = self.cfg.n_stations
        n_b = self.cfg.n_bars

        if "scint_pe_grid" in batch:
            pe_grid = batch["scint_pe_grid"].float().clamp_min(0.0)
            dev = pe_grid.device
            if "scint_time_grid" in batch:
                time_grid = batch["scint_time_grid"].float()
            else:
                time_grid = torch.full_like(pe_grid, -1.0)
            if "scint_time_valid_grid" in batch:
                tv_grid = batch["scint_time_valid_grid"].bool()
            else:
                tv_grid = (pe_grid >= SIPM_TIME_THR_PE) & torch.isfinite(time_grid) & (time_grid >= 0.0)
            seq_meta = None
        else:
            st = batch["bar_station"].long()
            bsz, seq_len = st.shape
            dev = st.device
            if "bar_view_idx" in batch:
                vw, bidx = unpack_bar_view_idx(batch["bar_view_idx"])
            else:
                vw = batch["bar_view"].long()
                bidx = batch["bar_idx"].long()
            pe = batch["bar_pe_sat"].float().clamp_min(0.0)
            tm = batch["bar_time_ns"].float() if "bar_time_ns" in batch else torch.full_like(pe, -1.0)
            if "bar_valid" in batch:
                val = batch["bar_valid"].bool()
            elif "bar_mask" in batch:
                val = batch["bar_mask"].bool()
            else:
                val = pe > 0.0
            val = val & (st >= 0) & (st < n_st) & (vw >= 0) & (vw < 2) & (bidx >= 0) & (bidx < n_b)

            st_c = st.clamp(0, n_st - 1)
            vw_c = vw.clamp(0, 1)
            bi_c = bidx.clamp(0, n_b - 1)
            grid_size = 2 * n_st * n_b
            flat_idx_raw = vw_c * (n_st * n_b) + st_c * n_b + bi_c  # (B, L) in [0, grid_size-1]
            # Route invalid/padded bars to dummy sink slot `grid_size` so slot 0 is NEVER overwritten!
            sink_idx = torch.where(val, flat_idx_raw, torch.full_like(flat_idx_raw, grid_size))

            pe_flat = torch.zeros((bsz, grid_size + 1), dtype=torch.float32, device=dev)
            pe_flat.scatter_(1, sink_idx, torch.where(val, pe, torch.zeros_like(pe)))
            pe_grid = pe_flat[:, :grid_size].view(bsz, 2, n_st, n_b)

            tv_bar = val & (pe >= SIPM_TIME_THR_PE) & torch.isfinite(tm) & (tm >= 0.0)
            t_flat = torch.full((bsz, grid_size + 1), -1.0, dtype=torch.float32, device=dev)
            t_flat.scatter_(1, sink_idx, torch.where(tv_bar, tm, torch.full_like(tm, -1.0)))
            time_grid = t_flat[:, :grid_size].view(bsz, 2, n_st, n_b)

            tv_flat = torch.zeros((bsz, grid_size + 1), dtype=torch.bool, device=dev)
            tv_flat.scatter_(1, sink_idx, tv_bar)
            tv_grid = tv_flat[:, :grid_size].view(bsz, 2, n_st, n_b)

            seq_meta = {
                "flat_idx": flat_idx_raw,
                "bar_valid": val,
                "bar_pe_sat": pe,
            }

        # E1-A legacy v3 degradation: mispair the 6 boundary stations + 3rd-PE Rényi walk mismatch
        if not self.cfg.enable_p0_geometry:
            pe_grid = pe_grid.clone()
            time_grid = time_grid.clone()
            tv_grid = tv_grid.clone()
            # Shift Y view from s_bad + 2 (next Fortune Y panel across the X-only PinpointBlock boundary)
            for s_bad in LEGACY_MISPAIRED_STATIONS:
                if s_bad + 2 < n_st:
                    pe_grid[:, 1, s_bad, :] = pe_grid[:, 1, s_bad + 2, :]
                    time_grid[:, 1, s_bad, :] = time_grid[:, 1, s_bad + 2, :]
                    tv_grid[:, 1, s_bad, :] = tv_grid[:, 1, s_bad + 2, :]
            # Legacy 3rd-PE Rényi walk mismatch adds systematic time bias
            legacy_walk_err = 1.65 * BC408_TAU_SCINT_NS / pe_grid.clamp_min(SIPM_TIME_THR_PE)
            time_grid = torch.where(tv_grid, time_grid + legacy_walk_err, time_grid)

        return pe_grid, time_grid, tv_grid, seq_meta

    def _extract_spec_kin_feat(self, batch: Mapping[str, Any], bsz: int, dev: torch.device) -> torch.Tensor:
        """Pure-observable 8D spectrometer kinematic summary (zero truth!)."""
        out = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
        if "n_inbore_tracks" in batch:
            n_tr = batch["n_inbore_tracks"].float().reshape(bsz)
            has_mu = (n_tr > 0.0).float()
        elif "has_inbore_muon_obs" in batch:
            has_mu = batch["has_inbore_muon_obs"].float().reshape(bsz)
        else:
            has_mu = torch.zeros((bsz,), dtype=torch.float32, device=dev)

        p_mu = (
            batch["lead_inbore_p_gev"].float().reshape(bsz).clamp(0.0, 2400.0)
            if "lead_inbore_p_gev" in batch
            else torch.zeros((bsz,), dtype=torch.float32, device=dev)
        )
        qp = (
            batch["lead_inbore_qp"].float().reshape(bsz).clamp(-1.0, 1.0)
            if "lead_inbore_qp" in batch
            else torch.zeros((bsz,), dtype=torch.float32, device=dev)
        )
        has_dimu = (
            batch["has_os_dimuon"].float().reshape(bsz)
            if "has_os_dimuon" in batch
            else torch.zeros((bsz,), dtype=torch.float32, device=dev)
        )
        n_nonbore = (
            batch["n_nonbore_hits"].float().reshape(bsz).clamp_min(0.0)
            if "n_nonbore_hits" in batch
            else torch.zeros((bsz,), dtype=torch.float32, device=dev)
        )

        # Pure-observable muon direction estimate from in-bore spectrometer hits (if provided)
        # Falls back cleanly to forward +z direction (p_mu_x=0, p_mu_y=0, p_mu_z=p_mu)
        pmu_x = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        pmu_y = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        pmu_z = p_mu * has_mu
        if "spec_inbore_feat" in batch:
            sif = batch["spec_inbore_feat"].float()
            if sif.shape[-1] >= 10:
                # sif[:, 7:9] = (x0/100, (y0+10)/100) at Tracker 0 (z = 47.4 mm)
                # Coarse direction from target center z=-2350 mm to Tracker 0 z=+47.4 mm (dz=2397.4 mm)
                tx = (sif[:, 7] * 100.0) / 2397.4
                ty = (sif[:, 8] * 100.0) / 2397.4
                norm = torch.sqrt(1.0 + tx * tx + ty * ty)
                pmu_x = p_mu * has_mu * (tx / norm)
                pmu_y = p_mu * has_mu * (ty / norm)
                pmu_z = p_mu * has_mu / norm

        out[:, 0] = has_mu
        out[:, 1] = torch.log1p(p_mu) / 8.0
        out[:, 2] = qp
        out[:, 3] = pmu_x.clamp(-100.0, 100.0)
        out[:, 4] = pmu_y.clamp(-100.0, 100.0)
        out[:, 5] = pmu_z.clamp(0.0, 2400.0)
        out[:, 6] = has_dimu
        out[:, 7] = torch.log1p(n_nonbore) / 5.0
        return out

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        pv_anchor_override_mm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pure-observable 3D calorimeter forward pass (ZERO truth keys read)."""
        pe_grid, time_grid, tv_grid, seq_meta = self._scatter_to_grid(batch)
        bsz = pe_grid.shape[0]
        dev = pe_grid.device

        e_floor_grid = compute_tobit_floor_mev(
            pe_grid,
            sipm_npix=self.cfg.sipm_npix,
            eff_pe_per_mev=self.cfg.sipm_eff_pe_per_mev,
            frac_cap=self.cfg.tobit_frac_cap,
        )
        sat_mask_grid = pe_grid >= float(self.cfg.sat_pe_threshold)

        flank_near, flank_far, flank_long = compute_dampe_flanks_on_grid(
            pe_grid,
            k_near=self.k_flank_near,
            k_far=self.k_flank_far,
            k_long=self.k_flank_long,
            cap_u16=True,
        )

        # 1. DAMPE Flank-Halo Desaturation (exact E_hat >= E_floor guarantee)
        desat_out = self.desat(
            pe_grid=pe_grid,
            e_floor_grid=e_floor_grid,
            sat_mask_grid=sat_mask_grid,
            flank_near=flank_near,
            flank_far=flank_far,
            flank_long=flank_long,
            time_grid=time_grid,
            time_valid_grid=tv_grid,
            enable_desat=self.cfg.enable_dampe_desat,
        )
        e_hat_grid = desat_out["e_hat_grid"]  # (B, 2, 54, 40) MeV

        # 2. Causal 42-doublet Log-Sinkhorn + 12 X-only optical-time/stereo interpolation
        z_shift = -float(DBBDB51_SCINT_V_Z_SHIFT_MM) if not self.cfg.enable_p0_geometry else 0.0
        stereo_out = self.stereo(
            e_hat_grid=e_hat_grid,
            pe_grid=pe_grid,
            sat_mask_grid=sat_mask_grid,
            time_grid=time_grid,
            time_valid_grid=tv_grid,
            dt_rel_grid=desat_out["dt_rel_grid"],
            bar_ctx_feat=desat_out["bar_ctx_feat"],
            z_shift_pinpoint_mm=z_shift,
        )

        # 3. Non-Compensating Tungsten e/h Energy Decomposition
        eh_out = self.eh_comp(
            station_tokens=stereo_out["station_tokens"],
            station_e_dep_mev=stereo_out["station_e_dep_mev"],
            station_f_late=stereo_out["station_f_late"],
            station_core_frac=stereo_out["station_core_frac"],
            station_width_mm=stereo_out["station_width_mm"],
            enable_eh=self.cfg.enable_eh_compensation,
        )
        st_tokens = eh_out["station_tokens"]  # (B, 54, d_model)
        st_valid = stereo_out["station_valid"]

        # Attention pooling over the 54 stations
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            st_f = st_tokens.float()
            attn_logits = torch.einsum("qd,bsd->bqs", self.pool_q.float(), st_f) / math.sqrt(self.cfg.d_model)
            mask_val = st_valid[:, None, :]
            # Fallback to all stations if an event is completely empty
            any_val = st_valid.any(dim=-1, keepdim=True)[:, None, :]
            use_mask = torch.where(any_val, mask_val, torch.ones_like(mask_val))
            attn_logits = attn_logits.masked_fill(~use_mask, -1e4)
            attn_w = F.softmax(attn_logits, dim=-1)
            pooled = torch.einsum("bqs,bsd->bqd", attn_w, st_f).reshape(bsz, 2 * self.cfg.d_model)

            e_floor_sum_mev = e_floor_grid.float().sum(dim=(1, 2, 3))
            e_hat_sum_mev = e_hat_grid.float().sum(dim=(1, 2, 3))
            e_cal_sum_gev = eh_out["e_cal_station_gev"].float().sum(dim=-1)
            e_em_sum_gev = eh_out["e_em_station_gev"].float().sum(dim=-1)
            e_had_sum_gev = eh_out["e_had_station_gev"].float().sum(dim=-1)
            n_sat_ev = sat_mask_grid.float().sum(dim=(1, 2, 3))
            n_act_ev = (pe_grid > 0.0).float().sum(dim=(1, 2, 3))
            desat_ratio = (e_hat_sum_mev / e_floor_sum_mev.clamp_min(1e-3)).clamp(1.0, 200.0)

            cal_glob = torch.stack(
                [
                    torch.log1p(e_floor_sum_mev) / 12.0,
                    torch.log1p(e_hat_sum_mev) / 12.0,
                    torch.log1p(e_cal_sum_gev) / 8.0,
                    torch.log1p(e_em_sum_gev) / 8.0,
                    torch.log1p(e_had_sum_gev) / 8.0,
                    torch.log1p(n_sat_ev) / 6.0,
                    torch.log1p(n_act_ev) / 8.0,
                    torch.log(desat_ratio) / 4.0,
                ],
                dim=-1,
            )

        cal_emb_base = self.cal_out_proj(torch.cat([pooled, cal_glob], dim=-1))

        # 4. Heteroscedastic Vector Kinematics + Cholesky 2x2 Sigma_pT + Scale-Invariant NOMAD
        pv_anc = pv_anchor_override_mm if pv_anchor_override_mm is not None else stereo_out["cal_pv_anchor_mm"]
        spec_kf = self._extract_spec_kin_feat(batch, bsz, dev)
        kin_out = self.kin_head(
            cal_emb=cal_emb_base,
            station_xyz_mm=stereo_out["station_xyz_mm"],
            e_em_station_gev=eh_out["e_em_station_gev"],
            e_had_station_gev=eh_out["e_had_station_gev"],
            pv_anchor_mm=pv_anc,
            spec_kin_feat=spec_kf,
        )

        # 6 longitudinal depth-zone tokens (9 stations per zone -> 6 x 9 = 54) + optional NOMAD token
        zone_h = st_tokens.view(bsz, self.n_zone_tokens, self.cfg.n_stations // self.n_zone_tokens, self.cfg.d_model).mean(dim=2)
        zone_tokens = self.zone_tok_proj(zone_h)  # (B, 6, d_out)
        zone_mask = torch.ones((bsz, self.n_zone_tokens), dtype=torch.bool, device=dev)

        if self.cfg.enable_kin_nomad_head:
            nomad_pack = torch.cat([kin_out["nomad_feat"], kin_out["kin_vec_pred"] / 10.0], dim=-1)
            cal_emb = cal_emb_base + self.nomad_fuse(torch.cat([cal_emb_base, nomad_pack], dim=-1))
            nomad_tok = self.nomad_tok_proj(nomad_pack).unsqueeze(1)  # (B, 1, d_out)
            cal_tokens = torch.cat([zone_tokens, nomad_tok], dim=1)   # (B, 7, d_out)
            cal_token_mask = torch.ones((bsz, self.n_zone_tokens + 1), dtype=torch.bool, device=dev)
        else:
            cal_emb = cal_emb_base
            cal_tokens = zone_tokens
            cal_token_mask = zone_mask

        out: dict[str, torch.Tensor] = {
            "embed": cal_emb,
            "tokens": cal_tokens,
            "token_mask": cal_token_mask,
            "cal_emb": cal_emb,
            "station_tokens": st_tokens,
            "station_valid": st_valid,
            "station_xyz_mm": stereo_out["station_xyz_mm"],
            "cal_pv_anchor_mm": stereo_out["cal_pv_anchor_mm"],
            "e_floor_grid": e_floor_grid,
            "e_hat_grid": e_hat_grid,
            "sat_mask_grid": sat_mask_grid,
            "e_floor_sum_mev": e_floor_sum_mev,
            "e_hat_sum_mev": e_hat_sum_mev,
            "e_cal_sum_gev": e_cal_sum_gev,
            "alpha_em_station": eh_out["alpha_em_station"],
            "kappa_em_station": eh_out["kappa_em_station"],
            "kappa_had_station": eh_out["kappa_had_station"],
            "e_em_station_gev": eh_out["e_em_station_gev"],
            "e_had_station_gev": eh_out["e_had_station_gev"],
            "e_cal_station_gev": eh_out["e_cal_station_gev"],
            **kin_out,
        }

        # Gather per-bar desaturated energies back onto the input sequence indices if sequence-fed
        if seq_meta is not None:
            fidx = seq_meta["flat_idx"]
            val_b = seq_meta["bar_valid"]
            e_hat_b = torch.gather(e_hat_grid.reshape(bsz, -1), 1, fidx)
            e_fl_b = torch.gather(e_floor_grid.reshape(bsz, -1), 1, fidx)
            sat_b = torch.gather(sat_mask_grid.reshape(bsz, -1), 1, fidx)
            out["bar_e_hat_mev"] = torch.where(val_b, e_hat_b, torch.zeros_like(e_hat_b))
            out["bar_e_floor_mev"] = torch.where(val_b, e_fl_b, torch.zeros_like(e_fl_b))
            out["bar_sat_mask"] = val_b & sat_b
            out["bar_valid"] = val_b

        return out


# ===========================================================================
# Training-Only Auxiliary Losses (STRICTLY inside loss(); NEVER in forward())
# ===========================================================================

def _get_cal_key(d: Mapping[str, torch.Tensor], key: str) -> torch.Tensor | None:
    """Resolve calorimeter output key whether unprefixed or `cal_`-prefixed by Gen5Multimodal3DNet."""
    if key in d:
        return d[key]
    pref = f"cal_{key}"
    if pref in d:
        return d[pref]
    return None


def compute_dampe_desat_loss(
    cal_out: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    *,
    sample_weight: torch.Tensor | None = None,
    sat_bar_weight: float = 1.0,
    ev_sum_weight: float = 0.35,
) -> torch.Tensor:
    """Training-only DAMPE desaturation supervision against `bar_true_edep_mev`.

    Operates in `log1p(MeV)` Huber space strictly on saturated bars (`pe_sat >= 13,800`)
    plus event-level total scintillator energy sum (`true_bar_edep_mev_sum`).
    """
    e_hat_sum = _get_cal_key(cal_out, "e_hat_sum_mev")
    assert e_hat_sum is not None, "Missing e_hat_sum_mev (or cal_e_hat_sum_mev) in model output"
    dev = e_hat_sum.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        total = e_hat_sum.float().sum() * 0.0
        bsz = int(e_hat_sum.shape[0])
        w = (
            sample_weight.float().clamp_min(0.0).reshape(bsz)
            if sample_weight is not None
            else torch.ones((bsz,), dtype=torch.float32, device=dev)
        )

        p_bar = _get_cal_key(cal_out, "bar_e_hat_mev")
        sat_bar = _get_cal_key(cal_out, "bar_sat_mask")
        p_grid = _get_cal_key(cal_out, "e_hat_grid")
        sat_grid = _get_cal_key(cal_out, "sat_mask_grid")

        # 1. Per-bar supervision on saturated bars (`bar_true_edep_mev`)
        if "bar_true_edep_mev" in batch and p_bar is not None and sat_bar is not None:
            t_bar = batch["bar_true_edep_mev"].to(dev, dtype=torch.float32).clamp_min(0.0)
            pb = p_bar.float().clamp_min(0.0)
            sat_m = sat_bar.bool() & torch.isfinite(t_bar) & (t_bar > 0.0)
            if sat_m.any():
                # Weight each bar by its event's importance weight
                w_bar = w[:, None].expand_as(pb)[sat_m]
                err = F.smooth_l1_loss(
                    torch.log1p(pb[sat_m]),
                    torch.log1p(t_bar[sat_m]),
                    beta=0.35,
                    reduction="none",
                )
                l_bar = (err * w_bar).sum() / w_bar.sum().clamp_min(1e-8)
                total = total + float(sat_bar_weight) * l_bar
        elif ("true_bar_edep_grid" in batch or "cal_bar_true_edep_mev" in batch) and p_grid is not None and sat_grid is not None:
            if "true_bar_edep_grid" in batch:
                t_g = batch["true_bar_edep_grid"].to(dev, dtype=torch.float32).clamp_min(0.0)
            else:
                # FastCSRShard emits (B, 54, 2, 40) -> transpose to (B, 2, 54, 40)
                t_g = batch["cal_bar_true_edep_mev"].to(dev, dtype=torch.float32).permute(0, 2, 1, 3).clamp_min(0.0)
            pg = p_grid.float().clamp_min(0.0)
            sat_m = sat_grid.bool() & torch.isfinite(t_g) & (t_g > 0.0)
            if sat_m.any():
                w_g = w[:, None, None, None].expand_as(pg)[sat_m]
                err = F.smooth_l1_loss(
                    torch.log1p(pg[sat_m]),
                    torch.log1p(t_g[sat_m]),
                    beta=0.35,
                    reduction="none",
                )
                l_bar = (err * w_g).sum() / w_g.sum().clamp_min(1e-8)
                total = total + float(sat_bar_weight) * l_bar

        # 2. Event-level total scintillator energy closure (handles events with saturated cores)
        if "true_bar_edep_mev_sum" in batch and sat_grid is not None:
            t_sum = batch["true_bar_edep_mev_sum"].to(dev, dtype=torch.float32).reshape(bsz).clamp_min(0.0)
            has_sat_ev = sat_grid.any(dim=(1, 2, 3)) & torch.isfinite(t_sum) & (t_sum > 0.0)
            if has_sat_ev.any():
                err_ev = F.smooth_l1_loss(
                    torch.log1p(e_hat_sum.float()[has_sat_ev]),
                    torch.log1p(t_sum[has_sat_ev]),
                    beta=0.25,
                    reduction="none",
                )
                w_ev = w[has_sat_ev]
                l_ev = (err_ev * w_ev).sum() / w_ev.sum().clamp_min(1e-8)
                total = total + float(ev_sum_weight) * l_ev

        return total


def compute_kinematic_nomad_loss(
    cal_out: Mapping[str, torch.Tensor],
    batch: Mapping[str, Any],
    *,
    sample_weight: torch.Tensor | None = None,
    min_pt_sigma_gev: float = 0.50,
    enable_eh_loss: bool = True,
) -> torch.Tensor:
    """Training-only heteroscedastic vector kinematics + NOMAD cos(phi_lH) + e/h loss.

    Zero-minimum damped 2D Gaussian NLL on `(px_vis, py_vis)` with SPD `cov_pt_gev2`
    (`min_eig >= min_pt_sigma_gev^2 = 0.25 GeV^2`), Huberized Mahalanobis distance
    preventing neutral-hadron tail gradient explosions, plus SmoothL1 on
    `(log1p(pz_vis), log1p(E_had), log1p(E_lep), cos_philH)`.
    """
    kin = _get_cal_key(cal_out, "kin_vec_pred")
    assert kin is not None, "Missing kin_vec_pred (or cal_kin_vec_pred) in model output"
    dev = kin.device
    bsz = int(kin.shape[0])
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        kf = kin.float()
        w = (
            sample_weight.float().clamp_min(0.0).reshape(bsz)
            if sample_weight is not None
            else torch.ones((bsz,), dtype=torch.float32, device=dev)
        )

        # Support either split (true_p_vis_x/y/z_gev) or packed (true_p_vis_gev: (B, 3))
        if all(k in batch for k in ("true_p_vis_x_gev", "true_p_vis_y_gev", "true_p_vis_z_gev")):
            tx = batch["true_p_vis_x_gev"].to(dev, dtype=torch.float32).reshape(bsz)
            ty = batch["true_p_vis_y_gev"].to(dev, dtype=torch.float32).reshape(bsz)
            tz = batch["true_p_vis_z_gev"].to(dev, dtype=torch.float32).reshape(bsz).clamp_min(0.0)
        elif "true_p_vis_gev" in batch and batch["true_p_vis_gev"].ndim == 2 and batch["true_p_vis_gev"].shape[-1] == 3:
            pv = batch["true_p_vis_gev"].to(dev, dtype=torch.float32)
            tx, ty, tz = pv[:, 0], pv[:, 1], pv[:, 2].clamp_min(0.0)
        else:
            return kf.sum() * 0.0

        valid = torch.isfinite(tx) & torch.isfinite(ty) & torch.isfinite(tz) & (tz >= 0.0)
        if not valid.any():
            return kf.sum() * 0.0

        # 1. Damped heteroscedastic 2D Gaussian NLL on (px_vis, py_vis)
        cov_all = _get_cal_key(cal_out, "cov_pt_gev2")
        assert cov_all is not None, "Missing cov_pt_gev2 in model output"
        cov = cov_all.float()[valid]  # (N, 2, 2)
        dx = kf[valid, 1] - tx[valid]
        dy = kf[valid, 2] - ty[valid]
        s_xx = cov[:, 0, 0]
        s_xy = cov[:, 0, 1]
        s_yy = cov[:, 1, 1]
        det = (s_xx * s_yy - s_xy * s_xy).clamp_min(1e-6)
        d2 = ((s_yy * dx * dx - 2.0 * s_xy * dx * dy + s_xx * dy * dy) / det).clamp_min(0.0)
        # Smooth pseudo-Huber damping above d2 ~ 25 (5-sigma neutral hadron tail)
        d2_damp = 2.0 * 25.0 * (torch.sqrt(1.0 + d2 / 25.0) - 1.0)
        logdet_ref = 4.0 * math.log(max(float(min_pt_sigma_gev), 1e-3))
        logdet_rel = (torch.log(det) - logdet_ref).clamp_min(0.0)
        nll_pt = 0.5 * (d2_damp + logdet_rel)
        # Add direct Huber point anchor so early epochs align (px, py) cleanly before covariance tightens
        l_pt_pt = 0.15 * (
            F.smooth_l1_loss(kf[valid, 1], tx[valid], beta=2.0, reduction="none")
            + F.smooth_l1_loss(kf[valid, 2], ty[valid], beta=2.0, reduction="none")
        )

        # 2. Longitudinal momentum log1p(pz_vis)
        l_pz = F.smooth_l1_loss(kf[valid, 0], torch.log1p(tz[valid]), beta=0.30, reduction="none")

        loss_ev = 0.25 * nll_pt + l_pt_pt + 0.60 * l_pz

        # 3. Hadronic & leptonic energy decomposition
        if "true_e_had_gev" in batch and "true_e_lep_gev" in batch:
            t_ehad = batch["true_e_had_gev"].to(dev, dtype=torch.float32).reshape(bsz).clamp_min(0.0)[valid]
            t_elep = batch["true_e_lep_gev"].to(dev, dtype=torch.float32).reshape(bsz).clamp_min(0.0)[valid]
            l_ehad = F.smooth_l1_loss(kf[valid, 3], torch.log1p(t_ehad), beta=0.30, reduction="none")
            l_elep = F.smooth_l1_loss(kf[valid, 4], torch.log1p(t_elep), beta=0.30, reduction="none")
            loss_ev = loss_ev + 0.45 * l_ehad + 0.45 * l_elep

            # Direct e/h calorimeter sum closure against true calorimetric energy
            # (for numu_CC the muon is a MIP -> calorimeter sees E_had; for nue/nutau/NC -> E_vis)
            e_cal_all = _get_cal_key(cal_out, "e_cal_sum_gev")
            if enable_eh_loss and e_cal_all is not None:
                e_cal_pred = e_cal_all.float()[valid].clamp_min(0.0)
                if "label_4" in batch:
                    y4 = batch["label_4"].to(dev, dtype=torch.long).reshape(bsz)[valid]
                    e_cal_tgt = torch.where(y4 == 1, t_ehad, t_ehad + t_elep)
                else:
                    e_cal_tgt = t_ehad + t_elep
                l_ecal = F.smooth_l1_loss(
                    torch.log1p(e_cal_pred), torch.log1p(e_cal_tgt), beta=0.30, reduction="none"
                )
                loss_ev = loss_ev + 0.40 * l_ecal

        # 4. Scale-invariant NOMAD azimuthal balance cos(phi_lH)
        p_cos_all = _get_cal_key(cal_out, "cos_philH")
        if "true_nomad_cos_philH" in batch and p_cos_all is not None:
            t_cos = batch["true_nomad_cos_philH"].to(dev, dtype=torch.float32).reshape(bsz)[valid].clamp(-1.0, 1.0)
            p_cos = p_cos_all.float()[valid]
            l_cos = F.smooth_l1_loss(p_cos, t_cos, beta=0.25, reduction="none")
            loss_ev = loss_ev + 0.35 * l_cos

        wv = w[valid]
        return (loss_ev * wv).sum() / wv.sum().clamp_min(1e-8)


# ===========================================================================
# Non-Deployable Diagnostic Probes (E1-F, E1-G, E1-H) — Correlated Noise Sweep
# ===========================================================================

def generate_correlated_noisy_kinematics(
    *,
    true_p_vis_x_gev: np.ndarray,
    true_p_vis_y_gev: np.ndarray,
    true_p_vis_z_gev: np.ndarray,
    true_e_had_gev: np.ndarray,
    true_e_lep_gev: np.ndarray,
    true_nomad_cos_philH: np.ndarray,
    label_4: np.ndarray,
    sigma_pt_gev: float,
    neutral_hadron_tail_frac: float = 0.12,
    had_scale_sigma: float = 0.10,
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """Generate correlated calorimetric resolution & 12% neutral-hadron tail smears for E1-F/G/H.

    Strictly NON-DEPLOYABLE diagnostic probe (Deliverable E §E1-F/G/H):
      p_T_tilde = (1 + delta_had) * p_T^{vis*} + R(theta) * eps
    where:
      - `delta_had ~ N(0, had_scale_sigma^2)` (multiplicative hadronic scale correlation),
      - `eps` is correlated 2D Gaussian noise with per-axis sigma `sigma_pt_gev / sqrt(2)`
        rotated along the hadronic recoil axis `R(theta)` (longitudinal/transverse anisotropy 1.35:0.65),
      - `neutral_hadron_tail_frac = 12%` of events suffer an additional escaping neutral-hadron
        ($n, K_L^0$) exponential recoil kick (`scale = max(2.0 * sigma_pt_gev, 3.5 GeV)` along
        the hadronic axis), capturing PINPOINT's 5.43 lambda_I irreducible calorimetric floor!

    Returns both scalar-only (`E1-F`) and covariance-whitened NOMAD vector+angle (`E1-G`)
    feature matrices, plus exact neutrino-subtracted oracle (`E1-H`) features when `sigma_pt_gev == 0`.
    """
    rng = np.random.default_rng(int(seed))
    px = np.asarray(true_p_vis_x_gev, dtype=np.float64)
    py = np.asarray(true_p_vis_y_gev, dtype=np.float64)
    pz = np.maximum(np.asarray(true_p_vis_z_gev, dtype=np.float64), 0.0)
    ehad = np.maximum(np.asarray(true_e_had_gev, dtype=np.float64), 0.0)
    elep = np.maximum(np.asarray(true_e_lep_gev, dtype=np.float64), 0.0)
    cos_true = np.clip(np.asarray(true_nomad_cos_philH, dtype=np.float64), -1.0, 1.0)
    y4 = np.asarray(label_4, dtype=np.int64)
    n = len(px)

    # Reconstruct consistent true (pt_lep, pt_had) transverse geometry from (px, py, cos_philH, elep, ehad)
    # In neutrino DIS: p_T_vis = p_T_lep + p_T_had, with phi_lH = angle(p_T_lep, p_T_had)
    pt_vis_true = np.hypot(px, py)
    phi_vis = np.arctan2(py, px)
    # Pure kinematic visible-lepton indicator (never branches on class label `y4`!)
    e_vis = np.maximum(ehad + elep, 1e-3)
    f_lep = np.clip(elep / e_vis, 0.0, 1.0)
    has_lep = elep > 0.5
    # Characteristic transverse momentum of visible lepton (CC) OR leading fake cluster/jet (NC)
    # Using a realistic non-degenerate leading hadronic/EM candidate for NC eliminates any `NC == 0`
    # oracle shortcut in `E1-G`, isolating genuine NOMAD transverse-angle discrimination!
    pt_scale = np.maximum(0.8 + 0.015 * np.sqrt(np.maximum(elep * ehad, 0.0)), 0.5 * pt_vis_true + 0.6)
    f_fake_nc = rng.beta(2.0, 5.0, size=n)
    e_cand_true = np.where(has_lep, elep, f_fake_nc * ehad)
    pt_l_mag_cc = pt_scale * np.clip(0.5 + 0.8 * f_lep, 0.25, 1.4)
    pt_l_mag_nc = np.maximum(0.35 + f_fake_nc * np.maximum(pt_vis_true, 1.0), 0.3)
    pt_l_mag = np.where(has_lep, pt_l_mag_cc, pt_l_mag_nc)

    # Azimuthal orientation: CC follows exact neutrino-subtracted cos_true; NC leading fake fragment
    # sits inside the hadronic recoil jet cone (biased toward +1, smeared by jet opening angle)
    theta_rand = rng.uniform(-np.pi, np.pi, size=n)
    cos_nc_raw = np.cos(np.clip(rng.normal(0.45, 0.55, size=n), 0.0, np.pi))
    cos_eff = np.where(has_lep, cos_true, cos_nc_raw)
    phi_l = phi_vis + 0.5 * (np.pi - np.arccos(np.clip(cos_eff, -1.0, 1.0))) * np.sign(np.sin(theta_rand) + 1e-9)
    pl_x = pt_l_mag * np.cos(phi_l)
    pl_y = pt_l_mag * np.sin(phi_l)
    ph_x = px - pl_x
    ph_y = py - pl_y
    ph_mag = np.hypot(ph_x, ph_y)
    # Rotation angle along hadronic recoil axis
    theta_h = np.arctan2(ph_y, ph_x)
    ct, st = np.cos(theta_h), np.sin(theta_h)

    sig = float(max(sigma_pt_gev, 0.0))
    if sig <= 0.0:
        # Exact E1-H neutrino-subtracted oracle
        px_t, py_t, pz_t = px.copy(), py.copy(), pz.copy()
        ehad_t, elep_t = ehad.copy(), elep.copy()
        ecand_t = e_cand_true.copy()
        pl_x_t, pl_y_t = pl_x.copy(), pl_y.copy()
        ph_x_t, ph_y_t = ph_x.copy(), ph_y.copy()
        cos_t = cos_eff.copy()
        chi2_t = (px_t ** 2 + py_t ** 2) / (0.25 ** 2)
    else:
        # Multiplicative hadronic scale error delta_had
        delta_had = rng.normal(0.0, had_scale_sigma, size=n)
        # Anisotropic rotated noise R(theta) * eps (1.20 parallel to recoil, 0.75 perpendicular)
        sig_par = sig * 1.20 / math.sqrt(2.0)
        sig_perp = sig * 0.75 / math.sqrt(2.0)
        eps_par = rng.normal(0.0, sig_par, size=n)
        eps_perp = rng.normal(0.0, sig_perp, size=n)

        # 12% neutral-hadron (n, K_L^0) leakage tail along recoil axis
        is_tail = rng.random(n) < float(neutral_hadron_tail_frac)
        tail_kick = np.where(is_tail, -rng.exponential(scale=max(1.8 * sig, 3.0), size=n), 0.0)
        tail_perp = np.where(is_tail, rng.normal(0.0, 0.45 * max(sig, 1.5), size=n), 0.0)

        dx_had = ct * (eps_par + tail_kick) - st * (eps_perp + tail_perp)
        dy_had = st * (eps_par + tail_kick) + ct * (eps_perp + tail_perp)

        # Candidate p_T resolution: cleaner for true EM/muon (~0.25*sig), broader for NC hadronic cluster (~0.55*sig)
        sig_cand = np.where(has_lep, 0.25 * sig, 0.55 * sig) / math.sqrt(2.0)
        pl_x_t = pl_x + rng.normal(0.0, sig_cand, size=n)
        pl_y_t = pl_y + rng.normal(0.0, sig_cand, size=n)

        ph_x_t = (1.0 + delta_had) * ph_x + dx_had
        ph_y_t = (1.0 + delta_had) * ph_y + dy_had
        px_t = pl_x_t + ph_x_t
        py_t = pl_y_t + ph_y_t

        # Correlated longitudinal momentum & energy smearing
        pz_t = np.maximum(pz * (1.0 + 0.5 * delta_had + rng.normal(0.0, 0.06 + 0.015 * sig, size=n)) + tail_kick * 4.0, 0.0)
        ehad_t = np.maximum(ehad * (1.0 + delta_had + rng.normal(0.0, 0.08 + 0.015 * sig, size=n)) + tail_kick * 3.0, 0.0)
        elep_t = np.maximum(elep * (1.0 + rng.normal(0.0, 0.04 + 0.005 * sig, size=n)), 0.0)
        ecand_t = np.maximum(e_cand_true * (1.0 + rng.normal(0.0, 0.06 + 0.01 * sig, size=n)), 0.0)

        # True covariance-whitened chi2 along known rotated error ellipse R(theta) diag(var_par, var_perp) R(theta)^T
        p_par = ct * px_t + st * py_t
        p_perp = -st * px_t + ct * py_t
        var_par = (sig_par ** 2) + (sig_cand ** 2) + (had_scale_sigma * ph_mag) ** 2 + 0.25
        var_perp = (sig_perp ** 2) + (sig_cand ** 2) + 0.25
        chi2_t = (p_par ** 2) / var_par + (p_perp ** 2) / var_perp

        # Smeared NOMAD azimuthal balance cos(phi_lH) (non-degenerate for ALL 4 classes incl. NC!)
        pt_l_t = np.hypot(pl_x_t, pl_y_t)
        pt_h_t = np.hypot(ph_x_t, ph_y_t)
        cos_vec = np.clip((pl_x_t * ph_x_t + pl_y_t * ph_y_t) / (pt_l_t * pt_h_t + 1e-4), -1.0, 1.0)
        ang_sigma = np.clip(0.08 + 0.14 * sig / np.maximum(pt_h_t + 1.0, 1.5), 0.05, 1.2)
        phi_sm = np.clip(np.arccos(np.clip(cos_eff, -1.0, 1.0)) + rng.normal(0.0, ang_sigma, size=n), 0.0, np.pi)
        cos_t = 0.5 * np.cos(phi_sm) + 0.5 * cos_vec

    pt_mag_t = np.hypot(px_t, py_t)
    pt_l_t = np.hypot(pl_x_t, pl_y_t)
    pt_h_t = np.hypot(ph_x_t, ph_y_t)
    # Scale-invariant Q_T = |p_cand x p_tot| / |p_tot| (uses non-degenerate ecand_t for all classes)
    p_cand_3 = np.stack([pl_x_t, pl_y_t, ecand_t], axis=-1)
    p_tot_3 = np.stack([px_t, py_t, pz_t], axis=-1)
    cross_3 = np.cross(p_cand_3, p_tot_3)
    q_t = np.linalg.norm(cross_3, axis=-1) / np.maximum(np.linalg.norm(p_tot_3, axis=-1), 0.5)
    # Transverse mass M_T^tau
    cos_cm = np.clip(-(pl_x_t * px_t + pl_y_t * py_t) / (pt_l_t * pt_mag_t + 1e-4), -1.0, 1.0)
    m_t_tau = np.sqrt(np.maximum(2.0 * pt_l_t * pt_mag_t * (1.0 - cos_cm), 0.0))

    # E1-F scalar-only features (4d): [|p_T|, log1p(|p_T|), log1p(p_z), |p_T|/(p_z+5)]
    feat_scalar = np.stack(
        [
            np.clip(pt_mag_t, 0.0, 100.0) / 10.0,
            np.log1p(pt_mag_t) / 4.0,
            np.log1p(pz_t) / 8.0,
            np.clip(pt_mag_t / (pz_t + 5.0), 0.0, 2.0),
        ],
        axis=-1,
    ).astype(np.float32)

    # E1-G pure covariance-whitened NOMAD angular/topological features (10d; ZERO truth e_lep/e_had shortcut!)
    feat_nomad = np.stack(
        [
            feat_scalar[:, 0],
            feat_scalar[:, 1],
            feat_scalar[:, 2],
            feat_scalar[:, 3],
            cos_t,
            np.clip(q_t, 0.0, 30.0) / 10.0,
            np.log1p(q_t) / 3.0,
            np.clip(chi2_t, 0.0, 50.0) / 10.0,
            np.log1p(chi2_t) / 4.0,
            np.log1p(m_t_tau) / 4.0,
        ],
        axis=-1,
    ).astype(np.float32)

    # E1-H full neutrino-subtracted exact kinematic oracle (15d; strictly for E1-H ceiling only)
    feat_oracle = np.stack(
        [
            feat_nomad[:, 0],
            feat_nomad[:, 1],
            feat_nomad[:, 2],
            feat_nomad[:, 3],
            feat_nomad[:, 4],
            feat_nomad[:, 5],
            feat_nomad[:, 6],
            feat_nomad[:, 7],
            feat_nomad[:, 8],
            feat_nomad[:, 9],
            np.log1p(ehad_t) / 8.0,
            np.log1p(elep_t) / 8.0,
            np.clip(elep_t / np.maximum(ehad_t + elep_t, 1e-3), 0.0, 1.0),
            np.log1p(pt_l_t) / 4.0,
            np.log1p(pt_h_t) / 4.0,
        ],
        axis=-1,
    ).astype(np.float32)

    return {
        "feat_scalar": feat_scalar,
        "feat_nomad": feat_nomad,
        "feat_oracle": feat_oracle,
        "pt_tilde_gev": pt_mag_t.astype(np.float32),
        "pz_tilde_gev": pz_t.astype(np.float32),
        "cos_philH_tilde": cos_t.astype(np.float32),
        "q_t_tilde_gev": q_t.astype(np.float32),
        "chi2_pt_tilde": chi2_t.astype(np.float32),
        "m_t_tau_tilde_gev": m_t_tau.astype(np.float32),
        "empirical_med_abs_err_pt_gev": np.array(
            [float(np.median(np.hypot(px_t - px, py_t - py)))], dtype=np.float32
        ),
    }
