"""All-54-station calorimeter encoders for Pinpoint-Gen6.

Implements:
  - `MaskedRMSNorm2D`: Masked 2D RMSNorm guaranteeing empty voxels stay strictly `0.0`
    (eliminating Gen5 empty-voxel GroupNorm bias leakage) with zero BatchNorm.
  - `CleanDAMPEDesat`: Tobit-floored flank-halo desaturator with non-compensating tungsten
    `e/h`, ZERO `dbbdb51` `f_late > 2.5 ns` timing shortcut, and FIXED real 3D
    `(pmu_x, pmu_y, pmu_z)` from `spec_feat_clean` into NOMAD.
  - `MaskedRMSNormStereoNexus`: All-54-station (6 Front + 6 Interm PinpointBlocks + 42
    Fortune XY doublets, fixing `e2_interm [:18]` blindness) 3D encoder outputting
    `st_h (B, 54, d_cal)` and `<= 64` 3D sub-shower tokens.
  - `TransportHydraCalEncoder` (Branch Beyond-3): Material-budget
    `(delta_X/X0, delta_L/lambda_I)`-modulated bidirectional quasiseparable SSM over all
    72 longitudinal detector planes using exact parallel associative scan.
  - `CalMicroTopologyPredictor`: `~24K`-parameter LUPI student head predicting 5D fine
    silicon micro-topology strictly from calorimeter-only tensors (zero silicon leakage).
  - `MaskedStereoCalEncoder`: Top-level calorimeter encoder matching `07` §2 verbatim.

Strict contracts:
  - Pure PyTorch (NO `spconv`, NO `einops`, NO `BatchNorm`).
  - Single-event i.i.d. (`B=1` vs `B=N` invariance).
  - ZERO `.item()`/`.any()`/`.nonzero()` CPU-GPU syncs inside `forward()`.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import (
    LAMBDA_I_AL_MM,
    LAMBDA_I_SCINT_MM,
    LAMBDA_I_SI_MM,
    LAMBDA_I_W_MM,
    S_FRONT,
    S_INTER,
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    X0_AL_MM,
    X0_SCINT_MM,
    X0_SI_MM,
    X0_W_MM,
)
from analysis.flavour.gen6.encoders.spectrometer import (
    CleanSmearedSpectrometerEncoder,
    _RMSNorm,
)

# Physical PINPOINT tungsten sampling fractions (GeV_shower / GeV_scint)
PINPOINT_KAPPA_EM_INIT: float = 22.8
PINPOINT_KAPPA_HAD_DELTA_INIT: float = 3.8  # -> kappa_had ~ 26.6 (> kappa_em)

# Exact Pinpoint_G4 calorimeter geometry constants (420 mm width, 40 bars @ 10.5 mm pitch)
SCINT_X_CENTER_MM: float = 77.0
SCINT_Y_CENTER_MM: float = -12.0
SCINT_WIDTH_MM: float = 420.0
SCINT_N_BARS: int = 40
SCINT_BAR_PITCH_MM: float = 10.5
PINPOINT_STATIONS_12: tuple[int, ...] = S_FRONT + S_INTER  # (0..5, 12,19,26,33,40,47)


def scatter_bar_csr_to_cal_grid(
    bar_pe_sat: torch.Tensor,
    bar_station: torch.Tensor,
    bar_view_idx: torch.Tensor,
    bar_cu_seqlens: torch.Tensor,
    *,
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Delegate GPU-native CSR -> dense `(B, 2, 54, 40)` scatter to `data_pipeline.scatter_bar_csr_to_pe_valid_3d`."""
    from analysis.flavour.gen6.data_pipeline import scatter_bar_csr_to_pe_valid_3d

    return scatter_bar_csr_to_pe_valid_3d(
        bar_pe_sat,
        bar_station,
        bar_view_idx,
        bar_cu_seqlens,
        view_idx_encoding=view_idx_encoding,
    )


def _default_station_geometry_54() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 54-station Z, cumulative X0, cumulative lambda_I, and `has_y` flag from Pinpoint_G4.

    Structure matching `DetectorConstruction.cc:463-478`:
      - 6 Front PinpointBlocks (`30.010 mm` each, `X`-only stations `0..5`)
      - 7 FortuneBlocks (`120.0 mm` each: 6 XY doublets) interleaved with 6 Intermediate
        PinpointBlocks (`30.010 mm` each, `X`-only stations `12, 19, 26, 33, 40, 47`).
    """
    z_list: list[float] = []
    x0_list: list[float] = []
    lam_list: list[float] = []
    has_y_list: list[bool] = []

    z_cursor = -3000.0
    x0_cum = 0.0
    lam_cum = 0.0

    # Helper to advance through one PinpointBlock (30.010 mm)
    # Order: 2mm Al + 6mm Air + 0.01mm Si + 5mm Al + 5mm W + 5mm Scint_V + 5mm W + 2mm Al
    def _add_pinpoint_block() -> None:
        nonlocal z_cursor, x0_cum, lam_cum
        # Up to center of Scint_V (2 + 6 + 0.01 + 5 + 5 + 2.5 = 20.51 mm)
        x0_pre = (7.0 / X0_AL_MM) + (0.01 / X0_SI_MM) + (5.0 / X0_W_MM) + (2.5 / X0_SCINT_MM)
        lam_pre = (7.0 / LAMBDA_I_AL_MM) + (0.01 / LAMBDA_I_SI_MM) + (5.0 / LAMBDA_I_W_MM) + (2.5 / LAMBDA_I_SCINT_MM)
        z_list.append(z_cursor + 20.51)
        x0_list.append(x0_cum + x0_pre)
        lam_list.append(lam_cum + lam_pre)
        has_y_list.append(False)

        x0_post = (2.5 / X0_SCINT_MM) + (5.0 / X0_W_MM) + (2.0 / X0_AL_MM)
        lam_post = (2.5 / LAMBDA_I_SCINT_MM) + (5.0 / LAMBDA_I_W_MM) + (2.0 / LAMBDA_I_AL_MM)
        x0_cum += x0_pre + x0_post
        lam_cum += lam_pre + lam_post
        z_cursor += 30.010

    # Helper to advance through one FortuneBlock (6 x [5mm W + 5mm V + 5mm W + 5mm H] = 120.0 mm)
    def _add_fortune_block() -> None:
        nonlocal z_cursor, x0_cum, lam_cum
        for _ in range(6):
            # Center between V (z+7.5) and H (z+17.5) is z+12.5
            x0_mid = (10.0 / X0_W_MM) + (5.0 / X0_SCINT_MM)
            lam_mid = (10.0 / LAMBDA_I_W_MM) + (5.0 / LAMBDA_I_SCINT_MM)
            z_list.append(z_cursor + 12.5)
            x0_list.append(x0_cum + x0_mid)
            lam_list.append(lam_cum + lam_mid)
            has_y_list.append(True)

            x0_cum += (10.0 / X0_W_MM) + (10.0 / X0_SCINT_MM)
            lam_cum += (10.0 / LAMBDA_I_W_MM) + (10.0 / LAMBDA_I_SCINT_MM)
            z_cursor += 20.0

    for _ in range(6):
        _add_pinpoint_block()
    for fb in range(7):
        _add_fortune_block()
        if fb < 6:
            _add_pinpoint_block()

    return (
        np.asarray(z_list, dtype=np.float64),
        np.asarray(x0_list, dtype=np.float64),
        np.asarray(lam_list, dtype=np.float64),
        np.asarray(has_y_list, dtype=bool),
    )


def _get_material_budget_table_72() -> tuple[np.ndarray, np.ndarray]:
    """Load exact `(72, 3)` `[dz_mm, delta_x0, delta_lambda_i]` longitudinal plane table
    and the `(54,)` integer indices locating the 54 scintillator stations inside the 72 planes.

    Uses `analysis.flavour.gen5.geometry_p0.load_material_budget_table_72()` when available,
    with an identical exact `Pinpoint_G4` fallback.
    """
    st_z, st_x0, st_lam, _ = _default_station_geometry_54()
    # 15 Silicon planes Z positions from Pinpoint_G4
    si_z = np.array(
        [-2991.995 + 30.010 * i for i in range(6)]
        + [-2691.935 + 150.010 * i for i in range(6)]
        + [-1734.875 + 30.010 * i for i in range(3)],
        dtype=np.float64,
    )
    spec_z = np.array([47.4, 1237.4, 2427.4], dtype=np.float64)

    # Sort all 72 planes by physical Z to obtain the exact scintillator indices in [0..71]
    all_entries: list[tuple[float, str, int, float, float]] = []
    for i in range(54):
        all_entries.append((float(st_z[i]), "scint", i, float(st_x0[i]), float(st_lam[i])))
    for i in range(15):
        x0_i = float(np.interp(si_z[i], st_z, st_x0, left=0.02, right=float(st_x0[-1])))
        lam_i = float(np.interp(si_z[i], st_z, st_lam, left=0.005, right=float(st_lam[-1])))
        all_entries.append((float(si_z[i]), "si", i, x0_i, lam_i))
    for i in range(3):
        all_entries.append((float(spec_z[i]), "spec", i, float(st_x0[-1]), float(st_lam[-1])))
    all_entries.sort(key=lambda t: t[0])

    scint_indices = np.zeros(54, dtype=np.int64)
    for idx, (_, kind, local_i, _, _) in enumerate(all_entries):
        if kind == "scint":
            scint_indices[local_i] = idx

    try:
        from analysis.flavour.gen5.geometry_p0 import load_material_budget_table_72

        table = np.asarray(load_material_budget_table_72(), dtype=np.float32)
        if table.shape == (72, 3):
            return table, scint_indices
    except Exception:
        pass

    table = np.zeros((72, 3), dtype=np.float32)
    for idx in range(1, 72):
        table[idx, 0] = max(0.0, all_entries[idx][0] - all_entries[idx - 1][0])
        table[idx, 1] = max(0.0, all_entries[idx][3] - all_entries[idx - 1][3])
        table[idx, 2] = max(0.0, all_entries[idx][4] - all_entries[idx - 1][4])
    return table, scint_indices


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


def compute_dampe_flanks_on_grid(pe_grid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact vectorized 3-channel DAMPE flank sums on `(B, 2, 54, 40)` in FP32."""
    with torch.amp.autocast(device_type=pe_grid.device.type, enabled=False):
        x = pe_grid.float()
        n_st = x.shape[2]
        n_b = x.shape[3]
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
        return f_near.clamp(0.0, 65535.0), f_far.clamp(0.0, 65535.0), f_long.clamp(0.0, 65535.0)


def _parallel_linear_scan_1d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Exact parallel Hillis-Steele associative scan for `h_t = a_t * h_{t-1} + b_t`.

    Args:
        a: `(B, S, D)` decay multipliers in `[0, 1]`
        b: `(B, S, D)` input injections
    Returns:
        h: `(B, S, D)` exact linear recurrence output in `O(log S)` GPU kernel steps.
    """
    seq_len = a.shape[1]
    a_cur = a
    b_cur = b
    step = 1
    while step < seq_len:
        a_prev = a_cur[:, :-step, :]
        b_prev = b_cur[:, :-step, :]
        a_next = a_cur[:, step:, :]
        b_next = b_cur[:, step:, :]
        b_upd = b_next + a_next * b_prev
        a_upd = a_next * a_prev
        a_cur = torch.cat([a_cur[:, :step, :], a_upd], dim=1)
        b_cur = torch.cat([b_cur[:, :step, :], b_upd], dim=1)
        step <<= 1
    return b_cur


class MaskedRMSNorm2D(nn.Module):
    """Masked 2D RMSNorm preventing empty-voxel GroupNorm bias leakage.

    Computes per-cell channel RMS strictly on valid cells and forces masked/empty cells to
    exact `0.0`. Strictly single-event i.i.d. and zero-leakage under station masking.
    """

    def __init__(self, channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.channels = int(channels)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(1, self.channels, 1, 1))

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        m = valid_mask.to(dtype=torch.float32)
        if m.ndim == 3:
            m = m.unsqueeze(1)
        xf = x.float() * m
        rms = torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        out = (xf * rms).to(orig_dtype) * self.weight
        return out * m.to(orig_dtype)


class _MaskedResBlock2D(nn.Module):
    """Masked 2D residual block with MaskedRMSNorm2D (zero empty-voxel leakage, zero BatchNorm)."""

    def __init__(
        self,
        channels: int,
        kernel_size: tuple[int, int] = (3, 5),
        dilation: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        pad_h = (kernel_size[0] // 2) * dilation[0]
        pad_w = (kernel_size[1] // 2) * dilation[1]
        self.norm1 = MaskedRMSNorm2D(channels)
        self.conv1 = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=(pad_h, pad_w),
            dilation=dilation,
            bias=False,
        )
        self.norm2 = MaskedRMSNorm2D(channels)
        self.conv2 = nn.Conv2d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=(pad_h, pad_w),
            dilation=dilation,
            bias=False,
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        mf = mask.to(x.dtype)
        h = self.conv1(F.silu(self.norm1(x, mask))) * mf
        h = self.conv2(F.silu(self.norm2(h, mask))) * mf
        return (x + h) * mf


class CleanDAMPEDesat(nn.Module):
    """Gen6 Clean DAMPE Flank-Halo Desaturator + Non-Compensating e/h + Fixed 3D NOMAD.

    Fixes two audited Gen5 bugs:
      1. Completely removes the `dbbdb51` `f_late > 2.5 ns` timing multiplicity shortcut.
      2. Reads real smeared 3D `(pmu_x, pmu_y, pmu_z)` from `spec_feat_clean` (fixing
         `calorimeter_desat.py:1293`'s dead `"spec_inbore_feat"` key bug).
    """

    def __init__(
        self,
        d_hidden: int = 48,
        *,
        sipm_npix: float = SIPM_NPIX,
        sipm_eff_pe_per_mev: float = SIPM_EFF_PE_PER_MEV_DBBDB51,
        sat_pe_threshold: float = SIPM_SAT_FLAG_PE,
        tobit_frac_cap: float = 0.995,
        min_pt_sigma_gev: float = 0.50,
        max_desat_excess: float = 120.0,
    ) -> None:
        super().__init__()
        self.sipm_npix = float(sipm_npix)
        self.sipm_eff_pe_per_mev = float(sipm_eff_pe_per_mev)
        self.sat_pe_threshold = float(sat_pe_threshold)
        self.tobit_frac_cap = float(tobit_frac_cap)
        self.min_pt_sigma_gev = float(min_pt_sigma_gev)
        self.max_desat_excess = float(max_desat_excess)

        st_z, st_x0, st_lam, st_has_y = _default_station_geometry_54()
        bar_x = (SCINT_X_CENTER_MM - 0.5 * SCINT_WIDTH_MM) + (
            np.arange(SCINT_N_BARS, dtype=np.float64) + 0.5
        ) * SCINT_BAR_PITCH_MM
        bar_y = (SCINT_Y_CENTER_MM - 0.5 * SCINT_WIDTH_MM) + (
            np.arange(SCINT_N_BARS, dtype=np.float64) + 0.5
        ) * SCINT_BAR_PITCH_MM

        self.register_buffer("station_z_mm", torch.tensor(st_z, dtype=torch.float32), persistent=False)
        self.register_buffer("station_x0", torch.tensor(st_x0, dtype=torch.float32), persistent=False)
        self.register_buffer("station_lam", torch.tensor(st_lam, dtype=torch.float32), persistent=False)
        self.register_buffer("station_has_y", torch.tensor(st_has_y, dtype=torch.bool), persistent=False)
        self.register_buffer("bar_x_mm", torch.tensor(bar_x, dtype=torch.float32), persistent=False)
        self.register_buffer("bar_y_mm", torch.tensor(bar_y, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "pinpoint_stations",
            torch.tensor(PINPOINT_STATIONS_12, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_view_id_2",
            torch.tensor([0.0, 1.0], dtype=torch.float32).view(1, 2, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "_eye2",
            torch.eye(2, dtype=torch.float32).unsqueeze(0),
            persistent=False,
        )

        # Input channels per (view, station, bar):
        # [log1p(pe), log1p(e_floor), sat_flag, log1p(f_near), log1p(f_far), log1p(f_long),
        #  log1p(orth_sum), orth_sat_frac, bar_coord_norm, st_x0_norm, view_id] -> 11 channels
        # NOTE: ZERO `f_late` timing shortcut channel!
        self.in_conv = nn.Conv2d(11, d_hidden, kernel_size=1, bias=False)
        self.block1 = _MaskedResBlock2D(d_hidden, kernel_size=(3, 5))
        self.block2 = _MaskedResBlock2D(d_hidden, kernel_size=(3, 5))
        self.out_norm = MaskedRMSNorm2D(d_hidden)
        self.out_head = nn.Conv2d(d_hidden, 1, kernel_size=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.constant_(self.out_head.bias, -1.5)

        # Structural tungsten non-compensation parameters (kappa_had > kappa_em)
        self.kappa_em = nn.Parameter(torch.full((54,), PINPOINT_KAPPA_EM_INIT, dtype=torch.float32))
        self.delta_kappa_had_raw = nn.Parameter(
            torch.full((54,), math.log(math.expm1(PINPOINT_KAPPA_HAD_DELTA_INIT)), dtype=torch.float32)
        )
        # Per-station EM/Had fraction predictor from pure energy-profile features (NO f_late!)
        self.eh_frac_net = nn.Sequential(
            nn.Linear(6, 32),
            _RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )

        # Heteroscedastic 2x2 Cholesky covariance + transverse momentum residual calibration
        self.pt_cov_head = nn.Sequential(
            nn.Linear(14, 64),
            _RMSNorm(64),
            nn.SiLU(),
            nn.Linear(64, 5),  # [d_ptx, d_pty, log_L00, L10, log_L11]
        )
        nn.init.zeros_(self.pt_cov_head[-1].weight)
        nn.init.zeros_(self.pt_cov_head[-1].bias)

        # Direct physical visible kinematics head:
        # [log1p(E_vis_gev), log1p(E_had_gev), log1p(E_lep_gev), pt_vis_x_gev/10, pt_vis_y_gev/10]
        self.kin_vec_head = nn.Sequential(
            nn.Linear(14, 64),
            _RMSNorm(64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )
        nn.init.zeros_(self.kin_vec_head[-1].weight)
        nn.init.zeros_(self.kin_vec_head[-1].bias)

    def forward(
        self,
        scint_pe_grid: torch.Tensor | None,       # (B, 2, 54, 40) float32 [PE], or None when using CSR
        scint_time_grid: torch.Tensor | None,     # (B, 2, 54, 40) float32 [ns] (not used for f_late!)
        scint_valid_grid: torch.Tensor | None,    # (B, 2, 54, 40) bool
        spec_feat_clean: torch.Tensor,            # (B, 10) float32
        v_anchor_mm: torch.Tensor,                # (B, 3) float32 [mm]
        *,
        bar_pe_sat: torch.Tensor | None = None,
        bar_station: torch.Tensor | None = None,
        bar_view_idx: torch.Tensor | None = None,
        bar_cu_seqlens: torch.Tensor | None = None,
        view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
    ) -> dict[str, torch.Tensor]:
        del scint_time_grid  # Explicitly unused to guarantee zero dbbdb51 f_late timing shortcut!
        if scint_pe_grid is None:
            if (
                bar_pe_sat is not None
                and bar_station is not None
                and bar_view_idx is not None
                and bar_cu_seqlens is not None
            ):
                scint_pe_grid, scint_valid_grid = scatter_bar_csr_to_cal_grid(
                    bar_pe_sat,
                    bar_station,
                    bar_view_idx,
                    bar_cu_seqlens,
                    view_idx_encoding=view_idx_encoding,
                )
            else:
                bsz_f = int(v_anchor_mm.shape[0])
                dev_f = v_anchor_mm.device
                scint_pe_grid = torch.zeros((bsz_f, 2, 54, SCINT_N_BARS), dtype=torch.float32, device=dev_f)
                scint_valid_grid = torch.zeros((bsz_f, 2, 54, SCINT_N_BARS), dtype=torch.bool, device=dev_f)
        if scint_valid_grid is None:
            scint_valid_grid = scint_pe_grid > 0.0

        bsz, _, n_st, n_b = scint_pe_grid.shape
        dev = scint_pe_grid.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            valid = scint_valid_grid.bool()
            # Zero out non-existent Y panels on the 12 X-only PinpointBlock stations
            y_valid_mask = self.station_has_y.view(1, 1, n_st, 1)
            valid_x = valid[:, 0:1]
            valid_y = valid[:, 1:2] & y_valid_mask
            valid_clean = torch.cat([valid_x, valid_y], dim=1)
            valid_f = valid_clean.float()

            pe = scint_pe_grid.float().clamp_min(0.0) * valid_f
            e_floor = compute_tobit_floor_mev(
                pe,
                sipm_npix=self.sipm_npix,
                eff_pe_per_mev=self.sipm_eff_pe_per_mev,
                frac_cap=self.tobit_frac_cap,
            ) * valid_f
            sat_mask = (pe >= self.sat_pe_threshold).float() * valid_f

            f_near, f_far, f_long = compute_dampe_flanks_on_grid(pe)

            # Orthogonal-view summary per station
            orth_pe = torch.stack([pe[:, 1], pe[:, 0]], dim=1)  # (B, 2, 54, 40)
            orth_sat = torch.stack([sat_mask[:, 1], sat_mask[:, 0]], dim=1)
            orth_sum = orth_pe.sum(dim=-1, keepdim=True).expand(-1, -1, -1, n_b)
            orth_sat_frac = (orth_sat.sum(dim=-1, keepdim=True) / float(n_b)).expand(-1, -1, -1, n_b)

            bar_coord_x = ((self.bar_x_mm - SCINT_X_CENTER_MM) / 210.0).view(1, 1, 1, n_b).expand(bsz, 1, n_st, n_b)
            bar_coord_y = ((self.bar_y_mm - SCINT_Y_CENTER_MM) / 210.0).view(1, 1, 1, n_b).expand(bsz, 1, n_st, n_b)
            bar_coord = torch.cat([bar_coord_x, bar_coord_y], dim=1)
            st_x0_norm = (self.station_x0 / 160.0).view(1, 1, n_st, 1).expand(bsz, 2, n_st, n_b)
            view_id = self._view_id_2.expand(bsz, 2, n_st, n_b)

            # Fold view into batch dim -> (B*2, 11, 54, 40)
            feats = torch.stack(
                [
                    torch.log1p(pe),
                    torch.log1p(e_floor),
                    sat_mask,
                    torch.log1p(f_near),
                    torch.log1p(f_far),
                    torch.log1p(f_long),
                    torch.log1p(orth_sum),
                    orth_sat_frac,
                    bar_coord,
                    st_x0_norm,
                    view_id,
                ],
                dim=2,
            ).reshape(bsz * 2, 11, n_st, n_b)
            m_2d = valid_f.reshape(bsz * 2, 1, n_st, n_b)

        # Evaluate Conv2d & MLP heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 guard).
        h = self.in_conv(feats)
        h = h * m_2d.to(h.dtype)
        h = self.block1(h, m_2d)
        h = self.block2(h, m_2d)
        raw_excess = self.out_head(F.silu(self.out_norm(h, m_2d))).reshape(bsz, 2, n_st, n_b)
        amp_dtype = raw_excess.dtype

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Exact Tobit lower bound: E_hat >= E_floor identically
            excess = F.softplus(raw_excess.float()).clamp_max(self.max_desat_excess)
            e_hat_grid = e_floor * (1.0 + sat_mask * excess) * valid_f  # (B, 2, 54, 40) [MeV]

            # Non-compensating tungsten e/h energy reconstruction per station (NO f_late!)
            st_e_x = e_hat_grid[:, 0].sum(dim=-1)  # (B, 54) [MeV]
            st_e_y = e_hat_grid[:, 1].sum(dim=-1)  # (B, 54) [MeV]
            has_y_f = self.station_has_y.float().unsqueeze(0)  # (1, 54)
            st_e_mev = torch.where(
                self.station_has_y.unsqueeze(0),
                0.5 * (st_e_x + st_e_y),
                st_e_x,
            )  # (B, 54)

            # Lateral shower width per station (EM showers are compact ~9.3 mm RM; hadronic are broad)
            wx_sum = st_e_x.clamp_min(1e-6)
            mean_x = (e_hat_grid[:, 0] * self.bar_x_mm.view(1, 1, n_b)).sum(dim=-1) / wx_sum
            var_x = (
                e_hat_grid[:, 0] * (self.bar_x_mm.view(1, 1, n_b) - mean_x.unsqueeze(-1)).pow(2)
            ).sum(dim=-1) / wx_sum
            rms_x = torch.sqrt(var_x.clamp_min(0.0) + 1e-4)

            wy_sum = st_e_y.clamp_min(1e-6)
            mean_y = (e_hat_grid[:, 1] * self.bar_y_mm.view(1, 1, n_b)).sum(dim=-1) / wy_sum
            var_y = (
                e_hat_grid[:, 1] * (self.bar_y_mm.view(1, 1, n_b) - mean_y.unsqueeze(-1)).pow(2)
            ).sum(dim=-1) / wy_sum
            rms_y = torch.sqrt(var_y.clamp_min(0.0) + 1e-4)

            st_sat_cnt = sat_mask.sum(dim=(1, 3))  # (B, 54)
            eh_in = torch.stack(
                [
                    torch.log1p(st_e_mev),
                    rms_x / 50.0,
                    (rms_y / 50.0) * has_y_f,
                    self.station_x0.unsqueeze(0).expand(bsz, -1) / 160.0,
                    self.station_lam.unsqueeze(0).expand(bsz, -1) / 6.0,
                    torch.log1p(st_sat_cnt),
                ],
                dim=-1,
            )  # (B, 54, 6)

        eh_raw = self.eh_frac_net(eh_in.to(amp_dtype)).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            had_frac = torch.sigmoid(eh_raw.float())  # (B, 54)
            kappa_em = self.kappa_em.clamp(5.0, 60.0).unsqueeze(0)
            kappa_had = kappa_em + F.softplus(self.delta_kappa_had_raw).unsqueeze(0)
            kappa_eff = (1.0 - had_frac) * kappa_em + had_frac * kappa_had
            st_e_shower_gev = (st_e_mev * 1e-3) * kappa_eff  # (B, 54) [GeV]

            # Vector transverse momentum relative to v_anchor_mm
            va = v_anchor_mm.float()
            dz_st = (self.station_z_mm.unsqueeze(0) - va[:, 2:3]).clamp_min(10.0)  # (B, 54)
            tx_st = ((mean_x - va[:, 0:1]) / dz_st).clamp(-0.6, 0.6)
            ty_st = ((mean_y - va[:, 1:2]) / dz_st).clamp(-0.6, 0.6) * has_y_f

            # Coarse calorimeter shower axis [v0_x, v0_y, v0_z, tx, ty] immune to Si dark hits
            w_st = st_e_mev.clamp_min(0.0)
            w_st_sum = w_st.sum(dim=-1).clamp_min(1e-6)
            w_st_y = w_st * has_y_f
            w_st_y_sum = w_st_y.sum(dim=-1).clamp_min(1e-6)
            tx_coarse = (w_st * tx_st).sum(dim=-1) / w_st_sum
            ty_coarse = (w_st_y * ty_st).sum(dim=-1) / w_st_y_sum
            cal_coarse_axis = torch.stack(
                [va[:, 0], va[:, 1], va[:, 2], tx_coarse, ty_coarse], dim=-1
            )  # (B, 5)

            # Interpolate ty_coarse across the 12 X-only PinpointBlock stations so Front30/Interm
            # shower energy is NOT dropped from pty_raw (fixes M7 up-to-5x Front30 pT_y bias!)
            ty_st_eff = torch.where(
                self.station_has_y.unsqueeze(0),
                ty_st,
                ty_coarse.unsqueeze(-1).expand_as(ty_st),
            )
            inv_r = torch.rsqrt(1.0 + tx_st * tx_st + ty_st_eff * ty_st_eff)
            ptx_raw = (st_e_shower_gev * tx_st * inv_r).sum(dim=-1)
            pty_raw = (st_e_shower_gev * ty_st_eff * inv_r).sum(dim=-1)
            e_tot_gev = st_e_shower_gev.sum(dim=-1).clamp_min(1e-4)

            # Real 3D muon momentum from canonical 10D spec_feat_clean (fixes B1!)
            pmu_xyz_gev, has_mu, pmu_mag = CleanSmearedSpectrometerEncoder.extract_3d_muon_momentum_gev(
                spec_feat_clean, v_anchor_mm=v_anchor_mm
            )

            # Calibrated calorimeter transverse momentum & SPD 2x2 covariance via Cholesky
            pt_ctx = torch.stack(
                [
                    torch.log1p(e_tot_gev),
                    torch.asinh(ptx_raw / 5.0),
                    torch.asinh(pty_raw / 5.0),
                    torch.log1p(sat_mask.sum(dim=(1, 2, 3))),
                    (w_st * self.station_x0.unsqueeze(0)).sum(dim=-1) / (w_st_sum * 160.0),
                    had_frac.mean(dim=-1),
                    has_mu,
                    torch.asinh(pmu_xyz_gev[:, 0] / 5.0),
                    torch.asinh(pmu_xyz_gev[:, 1] / 5.0),
                    torch.log1p(pmu_xyz_gev[:, 2].clamp_min(0.0)),
                    tx_coarse,
                    ty_coarse,
                    va[:, 0] / 150.0,
                    (va[:, 2] + 2350.0) / 700.0,
                ],
                dim=-1,
            )  # (B, 14)

        pt_ctx_amp = pt_ctx.to(amp_dtype)
        pt_delta_raw = self.pt_cov_head(pt_ctx_amp)
        kin_delta_raw = self.kin_vec_head(pt_ctx_amp)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pt_delta = pt_delta_raw.float()
            ptx_cal = ptx_raw + 5.0 * torch.tanh(pt_delta[:, 0])
            pty_cal = pty_raw + 5.0 * torch.tanh(pt_delta[:, 1])

            l00 = self.min_pt_sigma_gev + F.softplus(pt_delta[:, 2]).clamp_max(35.0)
            l10 = 10.0 * torch.tanh(pt_delta[:, 3] / 3.0)
            l11 = self.min_pt_sigma_gev + F.softplus(pt_delta[:, 4]).clamp_max(35.0)
            zeros = torch.zeros_like(l00)
            chol = torch.stack(
                [torch.stack([l00, zeros], dim=-1), torch.stack([l10, l11], dim=-1)],
                dim=-2,
            )  # (B, 2, 2)
            cal_cov_pt_gev2 = torch.matmul(chol, chol.transpose(-1, -2)) + (self.min_pt_sigma_gev ** 2) * self._eye2

            # Scale-invariant 3D NOMAD muon-hadron acoplanarity cos(phi_lH) (fixes B3!):
            # A traversing muon is a MIP depositing only ~2.0 GeV in the tungsten calorimeter,
            # NEVER full p_mu! Subtract at most the ~2.0 GeV MIP deposit along dir_mu_xy.
            pmu_norm = pmu_mag.clamp_min(1.0)
            e_mip_mu = torch.minimum(torch.full_like(pmu_mag, 2.0), 0.25 * e_tot_gev) * has_mu
            pt_had_x = ptx_cal - e_mip_mu * (pmu_xyz_gev[:, 0] / pmu_norm)
            pt_had_y = pty_cal - e_mip_mu * (pmu_xyz_gev[:, 1] / pmu_norm)
            cal_pt_had_gev = torch.stack([pt_had_x, pt_had_y], dim=-1)
            # Total visible pT_vis = pT_had + pT_mu (for downstream kinematics)
            cal_pt_tot_gev = torch.stack(
                [pt_had_x + pmu_xyz_gev[:, 0], pt_had_y + pmu_xyz_gev[:, 1]], dim=-1
            )

            pmu_pt = torch.sqrt(pmu_xyz_gev[:, 0].pow(2) + pmu_xyz_gev[:, 1].pow(2) + 1e-8)
            phad_pt = torch.sqrt(pt_had_x.pow(2) + pt_had_y.pow(2) + 1e-8)
            cos_philH = (
                (pmu_xyz_gev[:, 0] * pt_had_x + pmu_xyz_gev[:, 1] * pt_had_y)
                / (pmu_pt * phad_pt)
            ).clamp(-1.0, 1.0) * has_mu

            # Front + Interm 12 PinpointBlock X-bar energies for TripletKinkGNN (B, 12, 40)
            cal_front_bar_e = e_hat_grid[:, 0, self.pinpoint_stations, :]  # (B, 12, 40) [MeV]

            # Total desaturated visible energy [MeV] & 5D physical kinematics prediction
            # [log1p(E_vis_gev), log1p(E_had_gev), log1p(E_lep_gev), pt_vis_x_gev/10, pt_vis_y_gev/10]
            e_vis_base_gev = (e_tot_gev - e_mip_mu + pmu_mag * has_mu).clamp_min(0.0)
            e_had_base_gev = torch.where(
                has_mu > 0.5,
                (e_tot_gev - e_mip_mu).clamp_min(0.0),
                (had_frac * st_e_shower_gev).sum(dim=-1).clamp_min(0.0),
            )
            e_lep_base_gev = (
                pmu_mag * has_mu + ((1.0 - had_frac) * st_e_shower_gev).sum(dim=-1) * (1.0 - has_mu)
            ).clamp_min(0.0)
            e_hat_sum_mev = e_vis_base_gev * 1000.0  # (B,) float32 [MeV]

            kin_delta = kin_delta_raw.float()
            cal_kin_vec_pred = torch.stack(
                [
                    (torch.log1p(e_vis_base_gev) + 2.0 * torch.tanh(kin_delta[:, 0])).clamp_min(0.0),
                    (torch.log1p(e_had_base_gev) + 2.0 * torch.tanh(kin_delta[:, 1])).clamp_min(0.0),
                    (torch.log1p(e_lep_base_gev) + 2.0 * torch.tanh(kin_delta[:, 2])).clamp_min(0.0),
                    cal_pt_tot_gev[:, 0] / 10.0 + 2.0 * torch.tanh(kin_delta[:, 3]),
                    cal_pt_tot_gev[:, 1] / 10.0 + 2.0 * torch.tanh(kin_delta[:, 4]),
                ],
                dim=-1,
            )  # (B, 5) float32

        return {
            "e_hat_grid": e_hat_grid,
            "e_floor_grid": e_floor,
            "e_hat_sum_mev": e_hat_sum_mev,
            "cal_kin_vec_pred": cal_kin_vec_pred,
            "sat_mask_grid": sat_mask,
            "valid_clean_grid": valid_clean,
            "st_e_mev": st_e_mev,
            "st_e_shower_gev": st_e_shower_gev,
            "st_had_frac": had_frac,
            "cal_pt_tot_gev": cal_pt_tot_gev,
            "cal_pt_had_gev": cal_pt_had_gev,
            "cal_cov_pt_gev2": cal_cov_pt_gev2,
            "cal_e_tot_gev": e_tot_gev,
            "nomad_cos_philH": cos_philH,
            "cal_coarse_axis": cal_coarse_axis,
            "cal_front_bar_e": cal_front_bar_e,
            "pmu_xyz_gev": pmu_xyz_gev,
        }


class _SubShowerSlotExtractor(nn.Module):
    """Shared energy-conserving 3D sub-shower slot extractor (`<= 64` sub-showers across all 54 stations)."""

    def __init__(
        self,
        d_cal: int,
        n_subclusters: int = 64,
        n_heads: int = 4,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.n_subclusters = int(n_subclusters)

        self.sub_queries = nn.Parameter(
            torch.randn(1, self.n_subclusters, d_cal) * (1.0 / math.sqrt(d_cal))
        )
        self.q_norm = _RMSNorm(d_cal)
        self.k_norm = _RMSNorm(d_cal)
        self.xattn = nn.MultiheadAttention(
            embed_dim=d_cal,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn_norm = _RMSNorm(d_cal)
        self.ffn = nn.Sequential(
            nn.Linear(d_cal, d_cal * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_cal * 2, d_cal),
        )
        self.out_norm = _RMSNorm(d_cal)

        # Predicts soft assignment over the 54 stations for energy-conserving 3D coordinates
        self.st_assign_q = nn.Linear(d_cal, d_cal // 2, bias=False)
        self.st_assign_k = nn.Linear(d_cal, d_cal // 2, bias=False)
        # Residual [dx_mm, dy_mm, dz_mm, log_wx_mm, log_wy_mm, exist_logit]
        self.geom_head = nn.Linear(d_cal, 6)
        nn.init.zeros_(self.geom_head.bias)

    def forward(
        self,
        st_h: torch.Tensor,          # (B, 54, d_cal)
        st_xyz_mm: torch.Tensor,     # (B, 54, 3) float32
        st_e_mev: torch.Tensor,      # (B, 54) float32
        st_valid: torch.Tensor,      # (B, 54) bool
    ) -> dict[str, torch.Tensor]:
        bsz, n_st, _ = st_h.shape
        dev = st_h.device

        # Ensure at least one station key is unmasked in attention (zero sync, out-of-place -> 0 select_scatter!)
        any_valid = st_valid.float().sum(dim=1, keepdim=True) > 0.5
        st_valid_safe = torch.cat([st_valid[:, :1] | (~any_valid), st_valid[:, 1:]], dim=1)

        q = self.q_norm(self.sub_queries.expand(bsz, -1, -1))
        kv = self.k_norm(st_h)
        h_sub, _ = self.xattn(
            q, kv, kv, key_padding_mask=~st_valid_safe, need_weights=False
        )
        h_sub = h_sub + q
        h_sub = self.out_norm(h_sub + self.ffn(self.ffn_norm(h_sub)))  # (B, 64, d_cal)

        # Energy-conserving station -> sub-shower allocation in FP32
        # Evaluate linear heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        aq_raw = self.st_assign_q(h_sub)  # (B, 64, d/2)
        ak_raw = self.st_assign_k(st_h)   # (B, 54, d/2)
        g_raw_amp = self.geom_head(h_sub)  # (B, 64, 6)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            aq = aq_raw.float()
            ak = ak_raw.float()
            scale = 1.0 / math.sqrt(aq.shape[-1])
            logits = torch.einsum("bkd,bsd->bks", aq, ak) * scale  # (B, 64, 54)
            # Softmax over subclusters k for each station s -> exact energy conservation sum_k E_k = sum_s E_s!
            assign_ks = torch.softmax(logits, dim=1)  # (B, 64, 54)
            e_s = st_e_mev.float() * st_valid.float()  # (B, 54)
            cal_sub_e_mev = torch.einsum("bks,bs->bk", assign_ks, e_s)  # (B, 64)

            # Energy-weighted 3D centroid per sub-shower + bounded residual refinement
            w_ks = assign_ks * e_s.unsqueeze(1)  # (B, 64, 54)
            w_denom = w_ks.sum(dim=-1, keepdim=True).clamp_min(1e-6)
            base_xyz = torch.einsum("bks,bsd->bkd", w_ks, st_xyz_mm.float()) / w_denom  # (B, 64, 3)

            g_raw = g_raw_amp.float()
            d_xyz = torch.stack(
                [
                    35.0 * torch.tanh(g_raw[..., 0]),
                    35.0 * torch.tanh(g_raw[..., 1]),
                    25.0 * torch.tanh(g_raw[..., 2]),
                ],
                dim=-1,
            )
            cal_sub_xyz_mm = base_xyz + d_xyz
            cal_sub_w_mm = torch.stack(
                [
                    3.0 + F.softplus(g_raw[..., 3]).clamp_max(80.0),
                    3.0 + F.softplus(g_raw[..., 4]).clamp_max(80.0),
                ],
                dim=-1,
            )  # (B, 64, 2)
            exist_prob = torch.sigmoid(g_raw[..., 5])
            cal_sub_mask = (cal_sub_e_mev > 0.05) | (
                any_valid & (cal_sub_e_mev > 1e-4) & (exist_prob > 0.5)
            )
            cal_sub_e_mev = cal_sub_e_mev * cal_sub_mask.float()

        cal_sub_feat = h_sub * (cal_sub_mask.float() * exist_prob).to(h_sub.dtype).unsqueeze(-1)
        return {
            "cal_sub_feat": cal_sub_feat,
            "cal_sub_xyz_mm": cal_sub_xyz_mm,
            "cal_sub_e_mev": cal_sub_e_mev,
            "cal_sub_w_mm": cal_sub_w_mm,
            "cal_sub_mask": cal_sub_mask,
        }


class _StereoStationNexusBridge(nn.Module):
    """Strictly-masked 2D<->1D cross-view stereo station nexus bridge.

    Pools valid XZ and YZ feature maps per station `0..53`, fuses both views via a cross-view
    station MLP + 1D longitudinal residual conv, and broadcasts station context back into XZ
    and YZ 2D convs while keeping empty/masked air bars strictly `0.0`.
    """

    def __init__(self, d_2d: int) -> None:
        super().__init__()
        self.d_2d = int(d_2d)
        self.fuse_mlp = nn.Sequential(
            _RMSNorm(d_2d * 2),
            nn.Linear(d_2d * 2, d_2d),
            _RMSNorm(d_2d),
            nn.SiLU(),
            nn.Linear(d_2d, d_2d),
        )
        self.st_conv = nn.Conv1d(d_2d, d_2d, kernel_size=3, padding=1, bias=False)
        self.st_norm = _RMSNorm(d_2d)
        self.to_x = nn.Sequential(nn.Linear(d_2d, d_2d, bias=False), _RMSNorm(d_2d))
        self.to_y = nn.Sequential(nn.Linear(d_2d, d_2d, bias=False), _RMSNorm(d_2d))
        self.res_scale_x = nn.Parameter(torch.full((1, d_2d, 1, 1), 0.1))
        self.res_scale_y = nn.Parameter(torch.full((1, d_2d, 1, 1), 0.1))

    def forward(
        self,
        hx: torch.Tensor,  # (B, d_2d, 54, 40)
        hy: torch.Tensor,  # (B, d_2d, 54, 40)
        mx: torch.Tensor,  # (B, 1, 54, 40) float
        my: torch.Tensor,  # (B, 1, 54, 40) float
        ex: torch.Tensor,  # (B, 1, 54, 40) float
        ey: torch.Tensor,  # (B, 1, 54, 40) float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = hx.dtype
        mxf = mx.to(dtype)
        myf = my.to(dtype)

        wx = (ex + 1e-4 * mx).to(torch.float32)
        hx_st = ((hx.float() * wx).sum(dim=-1) / wx.sum(dim=-1).clamp_min(1e-6)).to(dtype)  # (B, d_2d, 54)
        wy = (ey + 1e-4 * my).to(torch.float32)
        hy_st = ((hy.float() * wy).sum(dim=-1) / wy.sum(dim=-1).clamp_min(1e-6)).to(dtype)  # (B, d_2d, 54)

        st_valid = ((mx.sum(dim=-1).squeeze(1) > 0.5) | (my.sum(dim=-1).squeeze(1) > 0.5)).to(dtype)  # (B, 54)
        st_m = st_valid.unsqueeze(-1)  # (B, 54, 1)

        st_in = torch.cat([hx_st.transpose(1, 2), hy_st.transpose(1, 2)], dim=-1) * st_m  # (B, 54, 2*d_2d)
        st_f = self.fuse_mlp(st_in) * st_m  # (B, 54, d_2d)
        st_c = F.silu(self.st_norm(self.st_conv(st_f.transpose(1, 2)).transpose(1, 2))) * st_m
        st_ctx = (st_f + 0.5 * st_c) * st_m  # (B, 54, d_2d)

        ctx_x = self.to_x(st_ctx).transpose(1, 2).unsqueeze(-1)  # (B, d_2d, 54, 1)
        ctx_y = self.to_y(st_ctx).transpose(1, 2).unsqueeze(-1)  # (B, d_2d, 54, 1)

        hx_out = (hx + self.res_scale_x.to(dtype) * ctx_x) * mxf
        hy_out = (hy + self.res_scale_y.to(dtype) * ctx_y) * myf
        return hx_out, hy_out


class MaskedRMSNormStereoNexus(nn.Module):
    """All-54-station stereo calorimeter backbone using MaskedRMSNorm2D (zero empty-voxel bias).

    Covers ALL 54 stations (`0..53`, including all 6 Front + 6 Intermediate PinpointBlocks and
    all 42 Fortune XY doublets — completely eliminating Gen5 `e2_interm [:18]` blindness) with
    2-round strictly-masked 2D<->1D cross-view stereo station nexus and Sandwich-RMSNorm.
    """

    def __init__(
        self,
        d_cal: int = 192,
        n_layers: int = 4,
        n_subclusters: int = 64,
        n_heads: int = 6,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.n_layers = int(n_layers)
        d_2d = max(48, d_cal // 2)

        # 2D stereo residual trunk over (B, C, 54, 40) with MaskedRMSNorm2D
        self.x_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        self.y_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        n_2d = max(2, n_layers)
        self.x_blocks = nn.ModuleList(
            [
                _MaskedResBlock2D(d_2d, kernel_size=(3, 5), dilation=(1, 1 if i < 2 else 2))
                for i in range(n_2d)
            ]
        )
        self.y_blocks = nn.ModuleList(
            [
                _MaskedResBlock2D(d_2d, kernel_size=(3, 5), dilation=(1, 1 if i < 2 else 2))
                for i in range(n_2d)
            ]
        )
        # 2-round 2D<->1D Cross-View Stereo Station Nexus
        # For n_2d >= 3, x_blocks[2:]/y_blocks[2:] already process round-2 station context;
        # for n_2d == 2, add a compact masked 3x3 post-nexus residual conv in both views.
        self.nexus_bridges = nn.ModuleList([_StereoStationNexusBridge(d_2d), _StereoStationNexusBridge(d_2d)])
        self.x_post_block: nn.Module | None = (
            _MaskedResBlock2D(d_2d, kernel_size=(3, 3), dilation=(1, 1)) if n_2d <= 2 else None
        )
        self.y_post_block: nn.Module | None = (
            _MaskedResBlock2D(d_2d, kernel_size=(3, 3), dilation=(1, 1)) if n_2d <= 2 else None
        )
        self.x_out_norm = MaskedRMSNorm2D(d_2d)
        self.y_out_norm = MaskedRMSNorm2D(d_2d)

        # Station-level stereo nexus projection -> (B, 54, d_cal)
        self.st_proj = nn.Sequential(
            nn.Linear(d_2d * 4 + 8, d_cal),
            _RMSNorm(d_cal),
            nn.SiLU(),
            nn.Linear(d_cal, d_cal),
            _RMSNorm(d_cal),
        )

        # All-54-station longitudinal transformer encoder (Sandwich-RMSNorm + small-init res_scale)
        self.st_layers = nn.ModuleList()
        eff_heads = n_heads if d_cal % n_heads == 0 else 4
        for _ in range(max(2, n_layers)):
            self.st_layers.append(
                nn.ModuleDict(
                    {
                        "norm1": _RMSNorm(d_cal),
                        "attn": nn.MultiheadAttention(
                            d_cal, eff_heads, dropout=dropout, batch_first=True
                        ),
                        "attn_post_norm": _RMSNorm(d_cal),
                        "norm2": _RMSNorm(d_cal),
                        "ffn": nn.Sequential(
                            nn.Linear(d_cal, d_cal * 3),
                            nn.SiLU(),
                            nn.Dropout(dropout),
                            nn.Linear(d_cal * 3, d_cal),
                        ),
                        "ffn_post_norm": _RMSNorm(d_cal),
                    }
                )
            )
        self.st_res_attn = nn.ParameterList(
            [nn.Parameter(torch.full((d_cal,), 0.2)) for _ in range(max(2, n_layers))]
        )
        self.st_res_ffn = nn.ParameterList(
            [nn.Parameter(torch.full((d_cal,), 0.2)) for _ in range(max(2, n_layers))]
        )
        self.st_final_norm = _RMSNorm(d_cal)

        self.sub_extractor = _SubShowerSlotExtractor(
            d_cal=d_cal,
            n_subclusters=n_subclusters,
            n_heads=eff_heads,
            dropout=dropout,
        )

    def forward(
        self,
        e_hat_grid: torch.Tensor,      # (B, 2, 54, 40) float32 [MeV]
        sat_mask_grid: torch.Tensor,   # (B, 2, 54, 40) float32
        valid_grid: torch.Tensor,      # (B, 2, 54, 40) bool
        st_e_mev: torch.Tensor,        # (B, 54) float32
        st_had_frac: torch.Tensor,     # (B, 54) float32
        station_z_mm: torch.Tensor,    # (54,) float32
        station_x0: torch.Tensor,      # (54,) float32
        station_lam: torch.Tensor,     # (54,) float32
        station_has_y: torch.Tensor,   # (54,) bool
        bar_x_mm: torch.Tensor,        # (40,) float32
        bar_y_mm: torch.Tensor,        # (40,) float32
        v_anchor_mm: torch.Tensor,     # (B, 3) float32
    ) -> dict[str, torch.Tensor]:
        bsz, _, n_st, n_b = e_hat_grid.shape
        va = v_anchor_mm.float()

        mx = valid_grid[:, 0:1].float()  # (B, 1, 54, 40)
        my = valid_grid[:, 1:2].float()  # (B, 1, 54, 40)

        ex = e_hat_grid[:, 0:1].float() * mx
        ey = e_hat_grid[:, 1:2].float() * my
        sx = sat_mask_grid[:, 0:1].float() * mx
        sy = sat_mask_grid[:, 1:2].float() * my

        bx_rel = ((bar_x_mm.view(1, 1, 1, n_b) - va[:, 0:1, None, None]) / 200.0) * mx
        by_rel = ((bar_y_mm.view(1, 1, 1, n_b) - va[:, 1:2, None, None]) / 200.0) * my
        z_rel = ((station_z_mm.view(1, 1, n_st, 1) - va[:, 2:3, None, None]) / 1000.0)
        x0_norm = (station_x0.view(1, 1, n_st, 1) / 160.0)

        x_in = torch.cat([torch.log1p(ex), sx, bx_rel, z_rel * mx, x0_norm * mx], dim=1)
        y_in = torch.cat([torch.log1p(ey), sy, by_rel, z_rel * my, x0_norm * my], dim=1)

        hx = self.x_in(x_in) * mx
        hy = self.y_in(y_in) * my
        for b_idx, (blk_x, blk_y) in enumerate(zip(self.x_blocks, self.y_blocks)):
            hx = blk_x(hx, mx)
            hy = blk_y(hy, my)
            if b_idx < len(self.nexus_bridges):
                hx, hy = self.nexus_bridges[b_idx](hx, hy, mx, my, ex, ey)
        if self.x_post_block is not None and self.y_post_block is not None:
            hx = self.x_post_block(hx, mx)
            hy = self.y_post_block(hy, my)
        hx = self.x_out_norm(hx, mx)  # (B, d_2d, 54, 40)
        hy = self.y_out_norm(hy, my)

        # Energy-weighted + max bar pooling per station (strictly masked!)
        wx = (ex + 1e-4 * mx)
        wx_sum = wx.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        hx_mean = (hx * wx).sum(dim=-1) / wx_sum.squeeze(-1)  # (B, d_2d, 54)
        hx_max = torch.where(mx > 0.5, hx, torch.full_like(hx, -1e4)).amax(dim=-1)
        st_has_x = mx.sum(dim=-1).squeeze(1) > 0.5  # (B, 54)
        hx_max = hx_max * st_has_x.to(hx.dtype).unsqueeze(1)

        wy = (ey + 1e-4 * my)
        wy_sum = wy.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        hy_mean = (hy * wy).sum(dim=-1) / wy_sum.squeeze(-1)
        hy_max = torch.where(my > 0.5, hy, torch.full_like(hy, -1e4)).amax(dim=-1)
        st_has_y_obs = my.sum(dim=-1).squeeze(1) > 0.5
        hy_max = hy_max * st_has_y_obs.to(hy.dtype).unsqueeze(1)

        # Station 3D coordinates (energy-weighted centroid; X-only stations use anchor Y)
        cx = (ex.squeeze(1) * bar_x_mm.view(1, 1, n_b)).sum(dim=-1) / ex.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cx = torch.where(st_has_x, cx, va[:, 0:1].expand(bsz, n_st))
        cy = (ey.squeeze(1) * bar_y_mm.view(1, 1, n_b)).sum(dim=-1) / ey.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cy = torch.where(st_has_y_obs, cy, va[:, 1:2].expand(bsz, n_st))
        cz = station_z_mm.unsqueeze(0).expand(bsz, n_st)
        st_xyz_mm = torch.stack([cx, cy, cz], dim=-1)  # (B, 54, 3)

        st_valid = st_has_x | st_has_y_obs  # (B, 54)
        st_geom_feat = torch.stack(
            [
                torch.log1p(st_e_mev.float()),
                st_had_frac.float(),
                (cx - va[:, 0:1]) / 200.0,
                (cy - va[:, 1:2]) / 200.0,
                (cz - va[:, 2:3]) / 1000.0,
                station_x0.unsqueeze(0).expand(bsz, n_st) / 160.0,
                station_lam.unsqueeze(0).expand(bsz, n_st) / 6.0,
                station_has_y.float().unsqueeze(0).expand(bsz, n_st),
            ],
            dim=-1,
        )  # (B, 54, 8)

        st_cat = torch.cat(
            [
                hx_mean.transpose(1, 2),
                hx_max.transpose(1, 2),
                hy_mean.transpose(1, 2),
                hy_max.transpose(1, 2),
                st_geom_feat.to(hx.dtype),
            ],
            dim=-1,
        )
        st_h = self.st_proj(st_cat) * st_valid.to(hx.dtype).unsqueeze(-1)  # (B, 54, d_cal)

        # Safe key mask for all-54-station longitudinal attention (out-of-place -> 0 select_scatter!)
        any_valid = st_valid.float().sum(dim=1, keepdim=True) > 0.5
        st_valid_safe = torch.cat([st_valid[:, :1] | (~any_valid), st_valid[:, 1:]], dim=1)
        kpm = ~st_valid_safe

        for l_idx, layer in enumerate(self.st_layers):
            q_in = layer["norm1"](st_h)
            attn_out, _ = layer["attn"](q_in, q_in, q_in, key_padding_mask=kpm, need_weights=False)
            st_h = st_h + self.st_res_attn[l_idx].to(st_h.dtype) * layer["attn_post_norm"](attn_out)
            st_h = st_h + self.st_res_ffn[l_idx].to(st_h.dtype) * layer["ffn_post_norm"](
                layer["ffn"](layer["norm2"](st_h))
            )
            st_h = st_h * st_valid.to(st_h.dtype).unsqueeze(-1)
        st_h = self.st_final_norm(st_h) * st_valid.to(st_h.dtype).unsqueeze(-1)

        sub_out = self.sub_extractor(st_h, st_xyz_mm, st_e_mev, st_valid)
        sub_out["st_h"] = st_h
        sub_out["st_xyz_mm"] = st_xyz_mm
        sub_out["st_valid"] = st_valid
        return sub_out


class _TransportHydraBlock(nn.Module):
    """Material-budget `(dX/X0, dL/lambda_I)`-modulated bidirectional quasiseparable SSM block."""

    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)

        self.norm1 = _RMSNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_model * 2)  # [u, gate]
        self.b_fwd = nn.Linear(d_model, d_state, bias=False)
        self.c_fwd = nn.Linear(d_state, d_model, bias=False)
        self.b_bwd = nn.Linear(d_model, d_state, bias=False)
        self.c_bwd = nn.Linear(d_state, d_model, bias=False)
        self.dt_fwd = nn.Linear(d_model, d_state)
        self.dt_bwd = nn.Linear(d_model, d_state)
        self.d_skip = nn.Parameter(torch.ones(d_model))

        # Log-uniformly initialized positive EM & Hadronic decay eigenvalues spanning [0.05, 5.0]
        lam_init = torch.exp(torch.linspace(math.log(0.05), math.log(5.0), d_state))
        self.log_lam_em_fwd = nn.Parameter(torch.log(lam_init))
        self.log_lam_had_fwd = nn.Parameter(torch.log(lam_init * 0.4))
        self.log_lam_sel_fwd = nn.Parameter(torch.full((d_state,), math.log(0.25)))

        self.log_lam_em_bwd = nn.Parameter(torch.log(lam_init))
        self.log_lam_had_bwd = nn.Parameter(torch.log(lam_init * 0.4))
        self.log_lam_sel_bwd = nn.Parameter(torch.full((d_state,), math.log(0.25)))

        self.out_proj = nn.Linear(d_model, d_model)
        self.norm2 = _RMSNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 3),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 3, d_model),
        )

    def forward(
        self,
        x: torch.Tensor,          # (B, 72, d_model)
        delta_x0: torch.Tensor,   # (72,) float32 [Delta X / X0]
        delta_lam: torch.Tensor,  # (72,) float32 [Delta L / lambda_I]
    ) -> torch.Tensor:
        orig_dtype = x.dtype
        h = self.norm1(x)
        u, gate = self.in_proj(h).chunk(2, dim=-1)
        u_f = u.float()

        dx0 = delta_x0.view(1, -1, 1).float()
        dlam = delta_lam.view(1, -1, 1).float()

        u_rev_amp = torch.flip(u, dims=[1])
        dt_f_raw = self.dt_fwd(u)
        b_f_raw = self.b_fwd(u)
        dt_b_raw = self.dt_bwd(u_rev_amp)
        b_b_raw = self.b_bwd(u_rev_amp)

        # Forward causal & backward anti-causal quasiseparable scan in FP32 (linears kept outside autocast(False))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            dt_f = F.softplus(dt_f_raw.float())
            decay_f = (
                torch.exp(self.log_lam_em_fwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dx0
                + torch.exp(self.log_lam_had_fwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dlam
                + torch.exp(self.log_lam_sel_fwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dt_f
            ).clamp(0.0, 80.0)
            a_fwd = torch.exp(-decay_f)  # (B, 72, d_state) in (0, 1]
            inp_fwd = b_f_raw.float() * (1.0 - a_fwd + 1e-3)
            s_fwd = _parallel_linear_scan_1d(a_fwd, inp_fwd)
            # Strictly exclude self-step s AND attenuate state arriving from s-1 by a_fwd[s]
            # (so an opaque 100 X0 barrier at row s transmits exp(-lam*100) ~ 0.0!)
            s_fwd_strict = a_fwd * F.pad(s_fwd[:, :-1, :], (0, 0, 1, 0))

            # Backward anti-causal quasiseparable propagation across exact downstream slab (s -> s+1)
            # Material between plane s and s+1 lives in dx0[s+1], dlam[s+1]!
            dx0_down = F.pad(dx0[:, 1:, :], (0, 0, 0, 1))
            dlam_down = F.pad(dlam[:, 1:, :], (0, 0, 0, 1))
            dx0_rev = torch.flip(dx0_down, dims=[1])
            dlam_rev = torch.flip(dlam_down, dims=[1])
            dt_b = F.softplus(dt_b_raw.float())
            decay_b = (
                torch.exp(self.log_lam_em_bwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dx0_rev
                + torch.exp(self.log_lam_had_bwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dlam_rev
                + torch.exp(self.log_lam_sel_bwd.clamp(-6.0, 3.0)).view(1, 1, -1) * dt_b
            ).clamp(0.0, 80.0)
            a_bwd = torch.exp(-decay_b)
            inp_bwd = b_b_raw.float() * (1.0 - a_bwd + 1e-3)
            s_bwd = _parallel_linear_scan_1d(a_bwd, inp_bwd)
            s_bwd_strict = a_bwd * F.pad(s_bwd[:, :-1, :], (0, 0, 1, 0))

        y_fwd_raw = self.c_fwd(s_fwd_strict.to(orig_dtype))
        y_bwd_raw = self.c_bwd(s_bwd_strict.to(orig_dtype))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            y_bwd = torch.flip(y_bwd_raw.float(), dims=[1])
            y = (self.d_skip * u_f + y_fwd_raw.float() + y_bwd) * F.silu(gate.float())

        x = x + self.out_proj(y.to(orig_dtype))
        x = x + self.ffn(self.norm2(x))
        return x


class TransportHydraCalEncoder(nn.Module):
    """Branch Beyond-3: Material-budget `(dX/X0, dL/lambda_I)`-modulated bidirectional
    quasiseparable SSM (`Transport-Hydra`) over all 72 longitudinal detector planes.
    """

    def __init__(
        self,
        d_cal: int = 192,
        n_layers: int = 4,
        n_subclusters: int = 64,
        d_state: int = 64,
        n_heads: int = 6,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        d_2d = max(48, d_cal // 2)

        mat_table_72, scint_idx_54 = _get_material_budget_table_72()
        self.register_buffer("mat_table_72", torch.tensor(mat_table_72, dtype=torch.float32), persistent=False)
        self.register_buffer("scint_idx_54", torch.tensor(scint_idx_54, dtype=torch.long), persistent=False)

        # Local per-station masked 2D bar feature extractor
        self.x_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        self.y_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        self.x_block = _MaskedResBlock2D(d_2d, kernel_size=(1, 5))
        self.y_block = _MaskedResBlock2D(d_2d, kernel_size=(1, 5))
        self.x_norm = MaskedRMSNorm2D(d_2d)
        self.y_norm = MaskedRMSNorm2D(d_2d)

        self.st_proj = nn.Sequential(
            nn.Linear(d_2d * 2 + 8, d_cal),
            _RMSNorm(d_cal),
            nn.SiLU(),
            nn.Linear(d_cal, d_cal),
        )
        # Plane-type embedding for all 72 planes (scint vs silicon vs spectrometer drift planes)
        self.plane_emb_72 = nn.Parameter(torch.randn(1, 72, d_cal) * 0.02)

        self.hydra_blocks = nn.ModuleList(
            [_TransportHydraBlock(d_cal, d_state=d_state, dropout=dropout) for _ in range(max(2, n_layers))]
        )
        self.final_norm = _RMSNorm(d_cal)

        eff_heads = n_heads if d_cal % n_heads == 0 else 4
        self.sub_extractor = _SubShowerSlotExtractor(
            d_cal=d_cal,
            n_subclusters=n_subclusters,
            n_heads=eff_heads,
            dropout=dropout,
        )

    def forward(
        self,
        e_hat_grid: torch.Tensor,
        sat_mask_grid: torch.Tensor,
        valid_grid: torch.Tensor,
        st_e_mev: torch.Tensor,
        st_had_frac: torch.Tensor,
        station_z_mm: torch.Tensor,
        station_x0: torch.Tensor,
        station_lam: torch.Tensor,
        station_has_y: torch.Tensor,
        bar_x_mm: torch.Tensor,
        bar_y_mm: torch.Tensor,
        v_anchor_mm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, _, n_st, n_b = e_hat_grid.shape
        va = v_anchor_mm.float()

        mx = valid_grid[:, 0:1].float()
        my = valid_grid[:, 1:2].float()
        ex = e_hat_grid[:, 0:1].float() * mx
        ey = e_hat_grid[:, 1:2].float() * my
        sx = sat_mask_grid[:, 0:1].float() * mx
        sy = sat_mask_grid[:, 1:2].float() * my

        bx_rel = ((bar_x_mm.view(1, 1, 1, n_b) - va[:, 0:1, None, None]) / 200.0) * mx
        by_rel = ((bar_y_mm.view(1, 1, 1, n_b) - va[:, 1:2, None, None]) / 200.0) * my
        z_rel = (station_z_mm.view(1, 1, n_st, 1) - va[:, 2:3, None, None]) / 1000.0
        x0_norm = station_x0.view(1, 1, n_st, 1) / 160.0

        hx = self.x_norm(self.x_block(self.x_in(torch.cat([torch.log1p(ex), sx, bx_rel, z_rel * mx, x0_norm * mx], dim=1)) * mx, mx), mx)
        hy = self.y_norm(self.y_block(self.y_in(torch.cat([torch.log1p(ey), sy, by_rel, z_rel * my, x0_norm * my], dim=1)) * my, my), my)

        wx = ex + 1e-4 * mx
        hx_pool = (hx * wx).sum(dim=-1) / wx.sum(dim=-1).clamp_min(1e-6)
        wy = ey + 1e-4 * my
        hy_pool = (hy * wy).sum(dim=-1) / wy.sum(dim=-1).clamp_min(1e-6)

        st_has_x = mx.sum(dim=-1).squeeze(1) > 0.5
        st_has_y_obs = my.sum(dim=-1).squeeze(1) > 0.5
        st_valid = st_has_x | st_has_y_obs

        cx = (ex.squeeze(1) * bar_x_mm.view(1, 1, n_b)).sum(dim=-1) / ex.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cx = torch.where(st_has_x, cx, va[:, 0:1].expand(bsz, n_st))
        cy = (ey.squeeze(1) * bar_y_mm.view(1, 1, n_b)).sum(dim=-1) / ey.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cy = torch.where(st_has_y_obs, cy, va[:, 1:2].expand(bsz, n_st))
        cz = station_z_mm.unsqueeze(0).expand(bsz, n_st)
        st_xyz_mm = torch.stack([cx, cy, cz], dim=-1)

        st_geom_feat = torch.stack(
            [
                torch.log1p(st_e_mev.float()),
                st_had_frac.float(),
                (cx - va[:, 0:1]) / 200.0,
                (cy - va[:, 1:2]) / 200.0,
                (cz - va[:, 2:3]) / 1000.0,
                station_x0.unsqueeze(0).expand(bsz, n_st) / 160.0,
                station_lam.unsqueeze(0).expand(bsz, n_st) / 6.0,
                station_has_y.float().unsqueeze(0).expand(bsz, n_st),
            ],
            dim=-1,
        )
        st_in = self.st_proj(
            torch.cat([hx_pool.transpose(1, 2), hy_pool.transpose(1, 2), st_geom_feat.to(hx.dtype)], dim=-1)
        ) * st_valid.to(hx.dtype).unsqueeze(-1)

        # Scatter 54 scintillator station tokens into the full 72-plane longitudinal grid (zero sync)
        seq_72 = self.plane_emb_72.to(st_in.dtype).expand(bsz, -1, -1).clone()
        idx_exp = self.scint_idx_54.view(1, 54, 1).expand(bsz, 54, self.d_cal)
        seq_72 = seq_72.scatter_add(1, idx_exp, st_in)

        delta_x0 = self.mat_table_72[:, 1]
        delta_lam = self.mat_table_72[:, 2]
        for blk in self.hydra_blocks:
            seq_72 = blk(seq_72, delta_x0, delta_lam)
        seq_72 = self.final_norm(seq_72)

        # Gather back the 54 scintillator stations & mask empty events on planes_72_h (fixes m4!)
        has_any_cal = (st_valid.float().sum(dim=1, keepdim=True) > 0.5).to(seq_72.dtype).unsqueeze(-1)
        seq_72 = seq_72 * has_any_cal
        st_h = torch.gather(seq_72, 1, idx_exp) * st_valid.to(seq_72.dtype).unsqueeze(-1)
        sub_out = self.sub_extractor(st_h, st_xyz_mm, st_e_mev, st_valid)
        sub_out["st_h"] = st_h
        sub_out["st_xyz_mm"] = st_xyz_mm
        sub_out["st_valid"] = st_valid
        sub_out["planes_72_h"] = seq_72
        return sub_out


class CalMicroTopologyPredictor(nn.Module):
    """~24K-param LUPI student head predicting 5D fine silicon micro-topology strictly from
    calorimeter-only embeddings (physically ZERO silicon inputs -> Gate-G4 LUPI diff == 0.0).

    5D predicted micro-topology targets for `ScintOnly_obs` (75.7% of events):
      [0] prong_multiplicity_proxy
      [1] early_pi0_conversion_proxy
      [2] lateral_microvertex_eccentricity
      [3] sv_displacement_proxy
      [4] high_ip_track_fraction
    """

    def __init__(self, d_cal: int = 192, d_hidden: int = 96, out_dim: int = 5) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.net = nn.Sequential(
            _RMSNorm(d_cal),
            nn.Linear(d_cal, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden // 2),
            _RMSNorm(d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, out_dim),
        )

    def forward(
        self,
        st_h: torch.Tensor,        # (B, 54, d_cal)
        st_valid: torch.Tensor,    # (B, 54) bool
    ) -> torch.Tensor:
        denom = st_valid.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        pooled = (st_h.float() * st_valid.float().unsqueeze(-1)).sum(dim=1) / denom
        return self.net(pooled.to(st_h.dtype)).float()  # (B, 5)


class MaskedStereoCalEncoder(nn.Module):
    """All-54-station calorimeter encoder matching `07` §2 contract verbatim.

    Combines `CleanDAMPEDesat` + (`MaskedRMSNormStereoNexus` or `TransportHydraCalEncoder`)
    + `CalMicroTopologyPredictor` (24K LUPI student) + PID `[Shared || Unique]` projections.
    """

    def __init__(
        self,
        d_cal: int = 192,
        n_layers: int = 4,
        n_cal_subclusters: int = 64,
        cal_backbone: Literal["masked_stereo_nexus", "transport_hydra"] = "masked_stereo_nexus",
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.n_cal_subclusters = int(n_cal_subclusters)
        self.cal_backbone_type = str(cal_backbone)

        self.desat = CleanDAMPEDesat(d_hidden=48)
        if cal_backbone == "transport_hydra":
            self.backbone: nn.Module = TransportHydraCalEncoder(
                d_cal=d_cal,
                n_layers=n_layers,
                n_subclusters=n_cal_subclusters,
                dropout=dropout,
            )
        elif cal_backbone == "masked_stereo_nexus":
            self.backbone = MaskedRMSNormStereoNexus(
                d_cal=d_cal,
                n_layers=n_layers,
                n_subclusters=n_cal_subclusters,
                dropout=dropout,
            )
        else:
            raise ValueError(f"Unknown cal_backbone={cal_backbone!r}")

        self.micro_topo_predictor = CalMicroTopologyPredictor(d_cal=d_cal, d_hidden=96, out_dim=5)
        # 5-vector Multi-Zone Calorimeter Readout:
        # 2 independent learned attention-gated station pools + Front30 (0..5) + Interm (6..47) + Rear (48..53)
        self.st_gate_attn = nn.Sequential(
            _RMSNorm(d_cal),
            nn.Linear(d_cal, 2),
        )
        self.zone_readout = nn.Sequential(
            _RMSNorm(d_cal * 5),
            nn.Linear(d_cal * 5, d_cal),
            nn.SiLU(),
            _RMSNorm(d_cal),
        )
        self.shared_proj = nn.Sequential(
            nn.Linear(d_cal * 2, d_cal),
            _RMSNorm(d_cal),
        )
        self.unique_proj = nn.Sequential(
            nn.Linear(d_cal * 2, d_cal),
            _RMSNorm(d_cal),
        )
        # Direct unimodal calorimeter 7-class flavour aux head (Wang 2020)
        self.cal_aux_head = nn.Sequential(
            _RMSNorm(d_cal * 2),
            nn.Linear(d_cal * 2, 7),
        )

    def forward(
        self,
        scint_pe_grid: torch.Tensor | None,       # (B, 2, 54, 40) float32 [PE], or None when using CSR
        scint_time_grid: torch.Tensor | None,     # (B, 2, 54, 40) float32 [ns] (unused; optional)
        scint_valid_grid: torch.Tensor | None,    # (B, 2, 54, 40) bool
        spec_feat_clean: torch.Tensor,            # (B, 10) float32
        v_anchor_mm: torch.Tensor,                # (B, 3) float32 [mm]
        *,
        bar_pe_sat: torch.Tensor | None = None,
        bar_station: torch.Tensor | None = None,
        bar_view_idx: torch.Tensor | None = None,
        bar_cu_seqlens: torch.Tensor | None = None,
        view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
    ) -> dict[str, torch.Tensor]:
        desat_out = self.desat(
            scint_pe_grid=scint_pe_grid,
            scint_time_grid=scint_time_grid,
            scint_valid_grid=scint_valid_grid,
            spec_feat_clean=spec_feat_clean,
            v_anchor_mm=v_anchor_mm,
            bar_pe_sat=bar_pe_sat,
            bar_station=bar_station,
            bar_view_idx=bar_view_idx,
            bar_cu_seqlens=bar_cu_seqlens,
            view_idx_encoding=view_idx_encoding,
        )

        bb_out = self.backbone(
            e_hat_grid=desat_out["e_hat_grid"],
            sat_mask_grid=desat_out["sat_mask_grid"],
            valid_grid=desat_out["valid_clean_grid"],
            st_e_mev=desat_out["st_e_mev"],
            st_had_frac=desat_out["st_had_frac"],
            station_z_mm=self.desat.station_z_mm,
            station_x0=self.desat.station_x0,
            station_lam=self.desat.station_lam,
            station_has_y=self.desat.station_has_y,
            bar_x_mm=self.desat.bar_x_mm,
            bar_y_mm=self.desat.bar_y_mm,
            v_anchor_mm=v_anchor_mm,
        )

        st_h = bb_out["st_h"]
        st_valid = bb_out["st_valid"]
        cal_sub_feat = bb_out["cal_sub_feat"]
        cal_sub_mask = bb_out["cal_sub_mask"]

        # Pure-calorimeter LUPI micro-topology prediction (ZERO silicon input)
        cal_distilled_micro_feat = self.micro_topo_predictor(st_h, st_valid)

        # 5-vector Multi-Zone Calorimeter Readout -> Global PID [Shared || Unique]
        st_f = st_h.float()
        st_vf = st_valid.float()
        has_any_st = (st_vf.sum(dim=1, keepdim=True) > 0.5).float()  # (B, 1)

        # 2 independent learned attention-gated station pools
        gate_logits = self.st_gate_attn(st_h).float()  # (B, 54, 2)
        gate_logits = gate_logits.masked_fill(~st_valid.unsqueeze(-1), -1e4)
        gate_w = F.softmax(gate_logits, dim=1) * has_any_st.unsqueeze(-1)  # (B, 54, 2)
        pool_g0 = torch.einsum("bs,bsd->bd", gate_w[:, :, 0], st_f)
        pool_g1 = torch.einsum("bs,bsd->bd", gate_w[:, :, 1], st_f)

        # Longitudinal zone masked means: Front30 (0..5), Interm (6..47), Rear (48..53)
        m_front = st_vf[:, 0:6]
        pool_front = (st_f[:, 0:6, :] * m_front.unsqueeze(-1)).sum(dim=1) / m_front.sum(dim=1, keepdim=True).clamp_min(1.0)
        m_interm = st_vf[:, 6:48]
        pool_interm = (st_f[:, 6:48, :] * m_interm.unsqueeze(-1)).sum(dim=1) / m_interm.sum(dim=1, keepdim=True).clamp_min(1.0)
        m_rear = st_vf[:, 48:54]
        pool_rear = (st_f[:, 48:54, :] * m_rear.unsqueeze(-1)).sum(dim=1) / m_rear.sum(dim=1, keepdim=True).clamp_min(1.0)

        zone_cat = torch.cat([pool_g0, pool_g1, pool_front, pool_interm, pool_rear], dim=-1).to(st_h.dtype)
        st_pool = self.zone_readout(zone_cat)

        sub_denom = cal_sub_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sub_pool = ((cal_sub_feat.float() * cal_sub_mask.float().unsqueeze(-1)).sum(dim=1) / sub_denom).to(st_h.dtype)
        g_cat = torch.cat([st_pool, sub_pool], dim=-1)
        z_cal_s = self.shared_proj(g_cat)
        z_cal_u = self.unique_proj(g_cat)
        cal_logits7 = self.cal_aux_head(torch.cat([z_cal_s, z_cal_u], dim=-1)).float()

        out: dict[str, torch.Tensor] = {
            "e_hat_grid": desat_out["e_hat_grid"],
            "e_floor_grid": desat_out["e_floor_grid"],
            "e_hat_sum_mev": desat_out["e_hat_sum_mev"],
            "cal_kin_vec_pred": desat_out["cal_kin_vec_pred"],
            "cal_logits7": cal_logits7,
            "st_h": st_h,
            "st_valid": st_valid,
            "st_xyz_mm": bb_out["st_xyz_mm"],
            "cal_sub_feat": cal_sub_feat,
            "cal_sub_xyz_mm": bb_out["cal_sub_xyz_mm"],
            "cal_sub_e_mev": bb_out["cal_sub_e_mev"],
            "cal_sub_w_mm": bb_out["cal_sub_w_mm"],
            "cal_sub_mask": cal_sub_mask,
            "cal_pt_tot_gev": desat_out["cal_pt_tot_gev"],
            "cal_pt_had_gev": desat_out["cal_pt_had_gev"],
            "cal_cov_pt_gev2": desat_out["cal_cov_pt_gev2"],
            "cal_e_tot_gev": desat_out["cal_e_tot_gev"],
            "nomad_cos_philH": desat_out["nomad_cos_philH"],
            "cal_coarse_axis": desat_out["cal_coarse_axis"],
            "cal_front_bar_e": desat_out["cal_front_bar_e"],
            "cal_distilled_micro_feat": cal_distilled_micro_feat,
            "z_cal_s": z_cal_s,
            "z_cal_u": z_cal_u,
        }
        if "planes_72_h" in bb_out:
            out["planes_72_h"] = bb_out["planes_72_h"]
        return out
