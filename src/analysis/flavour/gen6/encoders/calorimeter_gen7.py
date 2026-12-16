"""Gen7.2 Module D: Depth/Rear-Leakage-Aware CleanDAMPEDesat + Restored Full-Bar Stereo Nexus
(`64` post-station subclusters + additive parallel `256`-bar high-E core/rear-MIP branch) +
Physics-Anchored `cos(phi_eH)` / `cos(phi_mipH)`.

Key physics & systems upgrades over legacy `MaskedStereoCalEncoder`:
1. `Gen7DAMPEDesat`:
   - Native AMP (`BF16`/`FP16`) Tensor-Core 2D convolutions with strict FP32 physics (`log1p` Tobit
     inversion, `kappa_eff`, `pt_cov`, `cos_philH`).
   - Expands `in_conv` with backsplash-free `z_rel_start`, `rem_depth`, `rear_exit_frac`,
     `mc_provenance_id`, and provenance-gated relative bar time `(t_bar - t_prompt_st) * (prov >= 1)`
     (identically `0.0` on `dbbdb51` so ZERO timing-walk shortcut; ready for `157c7ac` `TTS=0.15 ns`).
   - Dynamic rear-leakage-aware `kappa_eff(b, s) = ((1-f_had)*kappa_em[s] + f_had*kappa_had[s]) * (1 + Delta_leak(b))`.
2. `Gen7Sparse2DBarSubShowerBackbone`:
   - Restored full `MaskedRMSNormStereoNexus` core: 3 masked 2D residual blocks + 2 stereo nexus
     bridges -> Sandwich/QK-RMSNorm 54-station BF16 SDPA (`res_scale=0.2`) -> `K_sub = 64`
     energy-conserving post-station subclusters seeing 100% of bars.
   - Additive parallel `N_bar_cap = 256` (`224` top-E + `32` rear `st >= 42`) high-E bar-core
     branch (`z_bar_core` fused via LayerScale `0.25`).
3. Physics-anchored `cos(phi_lH)` (NEVER zeroed on `eCC` / `tau->e` / non-bore `muCC`!):
   - Direct compact `±1`-bar EM core vs outer hadronic halo + rear MIP trail vs upstream shower
     using start-anchored `[frs, frs+2]` centroid on `~has_vtx_si` (no center-of-mass sign flip!).
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen5.geometry_p0 import (
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
)
from analysis.flavour.gen6.encoders.calorimeter import (
    PINPOINT_KAPPA_EM_INIT,
    PINPOINT_KAPPA_HAD_DELTA_INIT,
    PINPOINT_STATIONS_12,
    SCINT_BAR_PITCH_MM,
    SCINT_N_BARS,
    SCINT_WIDTH_MM,
    SCINT_X_CENTER_MM,
    SCINT_Y_CENTER_MM,
    CalMicroTopologyPredictor,
    MaskedRMSNorm2D,
    _default_station_geometry_54,
    _MaskedResBlock2D,
    _StereoStationNexusBridge,
    _SubShowerSlotExtractor,
    compute_dampe_flanks_on_grid,
    compute_tobit_floor_mev,
    scatter_bar_csr_to_cal_grid,
)
from analysis.flavour.gen6.encoders.spectrometer import (
    CleanSmearedSpectrometerEncoder,
    _RMSNorm,
)
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import _is_fp16_active


def _use_nhwc_channels_last(device: torch.device | None = None) -> bool:
    """Enable NHWC `channels_last` strictly on non-ROCm CUDA (avoids ROCm 2.3.1 MIOpen solver crashes)."""
    if getattr(torch.version, "hip", None) is not None:
        return False
    if device is not None:
        return device.type == "cuda"
    return bool(torch.cuda.is_available())


class _Gen7CalSwiGLU(nn.Module):
    def __init__(self, dim: int, mult: int = 3, dropout: float = 0.08) -> None:
        super().__init__()
        hid = int(dim * mult)
        self.w_gu = nn.Linear(dim, hid * 2, bias=False)
        self.w_down = nn.Linear(hid, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_fp16_active(x) and self.w_gu.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                g, u = self.w_gu(x.float()).chunk(2, dim=-1)
                out = self.w_down(self.drop(F.silu(g) * u))
                return out.to(torch.float16) if x.dtype == torch.float16 else out
        g, u = self.w_gu(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(g) * u))


class Gen7DAMPEDesat(nn.Module):
    """Depth- & Rear-Leakage-Aware CleanDAMPEDesat (BF16/FP16 Conv2d + FP32 Physics)."""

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
        gen741_scint3d: bool = False,
    ) -> None:
        super().__init__()
        self.sipm_npix = float(sipm_npix)
        self.sipm_eff_pe_per_mev = float(sipm_eff_pe_per_mev)
        self.sat_pe_threshold = float(sat_pe_threshold)
        self.tobit_frac_cap = float(tobit_frac_cap)
        self.min_pt_sigma_gev = float(min_pt_sigma_gev)
        self.max_desat_excess = float(max_desat_excess)
        self.gen741_scint3d = bool(gen741_scint3d)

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
        self.register_buffer("pinpoint_stations", torch.tensor(PINPOINT_STATIONS_12, dtype=torch.long), persistent=False)
        self.register_buffer("_view_id_2", torch.tensor([0.0, 1.0], dtype=torch.float32).view(1, 2, 1, 1), persistent=False)
        self.register_buffer("_eye2", torch.eye(2, dtype=torch.float32).unsqueeze(0), persistent=False)
        self.register_buffer("_st_idx_54", torch.arange(54, dtype=torch.float32), persistent=False)
        if self.gen741_scint3d:
            # Static 360-ray (40 intercepts x 9 slopes) Hough/Radon gather tables over 54 stations
            # Outer-3 bar side-wall cut (ch <= 2 | ch >= 37) matches |x - 77| > 180 mm & |y + 12| > 180 mm!
            b0_arr = np.arange(SCINT_N_BARS, dtype=np.float64)
            slopes_arr = np.array([-0.50, -0.35, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35, 0.50], dtype=np.float64)
            st_arr = np.arange(54, dtype=np.float64) - 27.0
            ch_grid = np.rint(
                b0_arr[:, None, None] + slopes_arr[None, :, None] * st_arr[None, None, :]
            ).reshape(360, 54).astype(np.int64)
            in_bounds = (ch_grid >= 0) & (ch_grid < SCINT_N_BARS)
            ch_clamped = np.clip(ch_grid, 0, SCINT_N_BARS - 1)
            is_edge = in_bounds & ((ch_clamped <= 2) | (ch_clamped >= SCINT_N_BARS - 3))
            flat_idx = (np.arange(54, dtype=np.int64)[None, :] * SCINT_N_BARS + ch_clamped).reshape(-1)
            self.register_buffer("_hough_ch_idx", torch.tensor(ch_clamped, dtype=torch.long), persistent=False)
            self.register_buffer("_hough_in_bounds", torch.tensor(in_bounds, dtype=torch.bool), persistent=False)
            self.register_buffer("_hough_is_edge", torch.tensor(is_edge, dtype=torch.bool), persistent=False)
            self.register_buffer("_hough_flat_idx", torch.tensor(flat_idx, dtype=torch.long), persistent=False)

        # 16 tensor-core-aligned channels:
        # 11 base + [z_rel_start, rem_depth, rear_exit_frac, mc_provenance_id, prov_gated_rel_time]
        self.in_conv = nn.Conv2d(16, d_hidden, kernel_size=1, bias=False)
        self.block1 = _MaskedResBlock2D(d_hidden, kernel_size=(3, 5))
        self.block2 = _MaskedResBlock2D(d_hidden, kernel_size=(3, 5))
        self.out_norm = MaskedRMSNorm2D(d_hidden)
        self.out_head = nn.Conv2d(d_hidden, 1, kernel_size=1)
        nn.init.zeros_(self.out_head.weight)
        nn.init.constant_(self.out_head.bias, -1.5)

        # Dynamic rear-leakage-aware tungsten non-compensation parameters
        self.kappa_em = nn.Parameter(torch.full((54,), PINPOINT_KAPPA_EM_INIT, dtype=torch.float32))
        self.delta_kappa_had_raw = nn.Parameter(
            torch.full((54,), math.log(math.expm1(PINPOINT_KAPPA_HAD_DELTA_INIT)), dtype=torch.float32)
        )
        # 10D station e/h fraction net (6 base + z_rel_start, rem_depth, rear_exit_frac, mc_provenance_id)
        self.eh_frac_net = nn.Sequential(
            nn.Linear(10, 32),
            _RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        # Rear-leakage correction Delta_leak(b) in [0, 3.0]
        self.leak_mlp = nn.Sequential(
            nn.Linear(5, 32),
            _RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.leak_mlp[-1].weight)
        nn.init.constant_(self.leak_mlp[-1].bias, -3.5)

        # Heteroscedastic 2x2 Cholesky covariance + transverse momentum calibration
        self.pt_cov_head = nn.Sequential(
            nn.Linear(14, 64),
            _RMSNorm(64),
            nn.SiLU(),
            nn.Linear(64, 5),
        )
        nn.init.zeros_(self.pt_cov_head[-1].weight)
        nn.init.zeros_(self.pt_cov_head[-1].bias)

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
        scint_pe_grid: torch.Tensor | None,
        scint_time_grid: torch.Tensor | None,
        scint_valid_grid: torch.Tensor | None,
        spec_feat_clean: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        *,
        first_real_st: torch.Tensor | None = None,
        mc_provenance_id: torch.Tensor | None = None,
        bar_pe_sat: torch.Tensor | None = None,
        bar_station: torch.Tensor | None = None,
        bar_view_idx: torch.Tensor | None = None,
        bar_cu_seqlens: torch.Tensor | None = None,
        view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
    ) -> dict[str, torch.Tensor]:
        if scint_pe_grid is None:
            if (
                bar_pe_sat is not None
                and bar_station is not None
                and bar_view_idx is not None
                and bar_cu_seqlens is not None
            ):
                scint_pe_grid, scint_valid_grid = scatter_bar_csr_to_cal_grid(
                    bar_pe_sat, bar_station, bar_view_idx, bar_cu_seqlens, view_idx_encoding=view_idx_encoding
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

        # 1. FP32 Tobit floor, flanks, backsplash-free start & provenance-gated time prep
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            valid = scint_valid_grid.bool()
            y_valid_mask = self.station_has_y.view(1, 1, n_st, 1)
            valid_clean = torch.cat([valid[:, 0:1], valid[:, 1:2] & y_valid_mask], dim=1)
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

            st_pe = pe.sum(dim=(1, 3))  # (B, 54)
            pe_tot = st_pe.sum(dim=1).clamp_min(1.0)
            rear_exit_frac = (st_pe[:, 48:54].sum(dim=1) / pe_tot).clamp(0.0, 1.0)

            if first_real_st is not None:
                frs = first_real_st.to(device=dev, dtype=torch.float32).clamp(0.0, 53.0)
            else:
                st_pe_max = st_pe.amax(dim=1)
                pe_thr = (0.10 * st_pe_max).clamp(min=500.0, max=5000.0)
                st_real = torch.where(
                    (st_pe_max >= 500.0).unsqueeze(1), st_pe >= pe_thr.unsqueeze(1), st_pe >= 15.0
                )
                st_i64 = torch.arange(n_st, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
                frs = torch.where(st_real, st_i64, torch.full_like(st_i64, n_st)).amin(dim=1).float().clamp(0.0, 53.0)

            rem_depth = ((53.0 - frs) / 54.0).clamp(0.0, 1.0)  # (B,)
            z_rel_start_st = ((self._st_idx_54.unsqueeze(0) - frs.unsqueeze(1)) / 54.0).clamp(-1.0, 1.0)  # (B, 54)
            prov_f = (
                mc_provenance_id.to(device=dev, dtype=torch.float32).clamp(0.0, 2.0)
                if mc_provenance_id is not None
                else torch.zeros((bsz,), dtype=torch.float32, device=dev)
            )
            prov_ge1 = (prov_f >= 0.5).float()

            # Provenance-gated relative bar time: IDENTICALLY 0.0 on dbbdb51 (prov == 0), NaN-safe before arithmetic!
            if scint_time_grid is not None:
                tm_raw = scint_time_grid.float()
                t_valid = valid_clean & torch.isfinite(tm_raw) & (tm_raw > -0.95)
                tm_clean = torch.where(
                    t_valid,
                    torch.nan_to_num(tm_raw, nan=0.0, posinf=0.0, neginf=0.0),
                    torch.zeros_like(tm_raw),
                )
                t_masked = torch.where(t_valid, tm_clean, torch.full_like(tm_clean, 1e6))
                t_prompt_st = t_masked.amin(dim=(1, 3), keepdim=True)  # (B, 1, 54, 1)
                t_prompt_st = torch.where(t_prompt_st < 1e5, t_prompt_st, torch.zeros_like(t_prompt_st))
                rel_t = torch.where(
                    t_valid & (prov_ge1.view(bsz, 1, 1, 1) > 0.5),
                    (tm_clean - t_prompt_st).clamp(-5.0, 25.0) / 5.0,
                    torch.zeros_like(tm_clean),
                )
            else:
                rel_t = torch.zeros_like(pe)

            orth_pe = torch.stack([pe[:, 1], pe[:, 0]], dim=1)
            orth_sat = torch.stack([sat_mask[:, 1], sat_mask[:, 0]], dim=1)
            orth_sum = orth_pe.sum(dim=-1, keepdim=True).expand(-1, -1, -1, n_b)
            orth_sat_frac = (orth_sat.sum(dim=-1, keepdim=True) / float(n_b)).expand(-1, -1, -1, n_b)

            bar_coord_x = ((self.bar_x_mm - SCINT_X_CENTER_MM) / 210.0).view(1, 1, 1, n_b).expand(bsz, 1, n_st, n_b)
            bar_coord_y = ((self.bar_y_mm - SCINT_Y_CENTER_MM) / 210.0).view(1, 1, 1, n_b).expand(bsz, 1, n_st, n_b)
            bar_coord = torch.cat([bar_coord_x, bar_coord_y], dim=1)
            st_x0_norm = (self.station_x0 / 160.0).view(1, 1, n_st, 1).expand(bsz, 2, n_st, n_b)
            view_id = self._view_id_2.expand(bsz, 2, n_st, n_b)

            z_rel_g = z_rel_start_st.view(bsz, 1, n_st, 1).expand(bsz, 2, n_st, n_b)
            rem_d_g = rem_depth.view(bsz, 1, 1, 1).expand(bsz, 2, n_st, n_b)
            rear_f_g = rear_exit_frac.view(bsz, 1, 1, 1).expand(bsz, 2, n_st, n_b)
            prov_g = prov_f.view(bsz, 1, 1, 1).expand(bsz, 2, n_st, n_b)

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
                    z_rel_g,
                    rem_d_g,
                    rear_f_g,
                    prov_g,
                    rel_t,
                ],
                dim=2,
            ).reshape(bsz * 2, 16, n_st, n_b)
            m_2d = valid_f.reshape(bsz * 2, 1, n_st, n_b)

        # 2. Native AMP (BF16/FP16) Tensor-Core 2D Desaturator Conv2d (NHWC channels_last on non-ROCm CUDA only!)
        if _use_nhwc_channels_last(dev):
            feats_in = feats.contiguous(memory_format=torch.channels_last)
            m_2d_in = m_2d.contiguous(memory_format=torch.channels_last)
        else:
            feats_in = feats
            m_2d_in = m_2d
        h = self.in_conv(feats_in)
        h = h * m_2d_in.to(h.dtype)
        h = self.block1(h, m_2d_in)
        h = self.block2(h, m_2d_in)
        raw_excess = self.out_head(F.silu(self.out_norm(h, m_2d_in))).contiguous().reshape(bsz, 2, n_st, n_b)
        amp_dtype = raw_excess.dtype

        # 3. Strict FP32 Physics: Tobit bound, rear-leakage kappa_eff, pT cov & rear MIP trail fraction
        # Evaluate MLP heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            excess = F.softplus(raw_excess.float()).clamp_max(self.max_desat_excess)
            e_hat_grid = e_floor * (1.0 + sat_mask * excess) * valid_f  # (B, 2, 54, 40) [MeV]

            st_e_x = e_hat_grid[:, 0].sum(dim=-1)
            st_e_y = e_hat_grid[:, 1].sum(dim=-1)
            has_y_f = self.station_has_y.float().unsqueeze(0)
            st_e_mev = torch.where(self.station_has_y.unsqueeze(0), 0.5 * (st_e_x + st_e_y), st_e_x)

            wx_sum = st_e_x.clamp_min(1e-6)
            mean_x = (e_hat_grid[:, 0] * self.bar_x_mm.view(1, 1, n_b)).sum(dim=-1) / wx_sum
            var_x = (e_hat_grid[:, 0] * (self.bar_x_mm.view(1, 1, n_b) - mean_x.unsqueeze(-1)).pow(2)).sum(dim=-1) / wx_sum
            rms_x = torch.sqrt(var_x.clamp_min(0.0) + 1e-4)

            wy_sum = st_e_y.clamp_min(1e-6)
            mean_y = (e_hat_grid[:, 1] * self.bar_y_mm.view(1, 1, n_b)).sum(dim=-1) / wy_sum
            var_y = (e_hat_grid[:, 1] * (self.bar_y_mm.view(1, 1, n_b) - mean_y.unsqueeze(-1)).pow(2)).sum(dim=-1) / wy_sum
            rms_y = torch.sqrt(var_y.clamp_min(0.0) + 1e-4)

            st_sat_cnt = sat_mask.sum(dim=(1, 3))
            eh_in = torch.stack(
                [
                    torch.log1p(st_e_mev),
                    rms_x / 50.0,
                    (rms_y / 50.0) * has_y_f,
                    self.station_x0.unsqueeze(0).expand(bsz, -1) / 160.0,
                    self.station_lam.unsqueeze(0).expand(bsz, -1) / 6.0,
                    torch.log1p(st_sat_cnt),
                    z_rel_start_st,
                    rem_depth.unsqueeze(1).expand(bsz, n_st),
                    rear_exit_frac.unsqueeze(1).expand(bsz, n_st),
                    prov_f.unsqueeze(1).expand(bsz, n_st),
                ],
                dim=-1,
            )  # (B, 54, 10)
            n_val_b = valid_f.sum(dim=(1, 2, 3)).clamp_min(1.0)
            sat_frac_ev = (sat_mask.sum(dim=(1, 2, 3)) / n_val_b).clamp(0.0, 1.0)
            e_raw_sum = st_e_mev.sum(dim=-1).clamp_min(0.0)
            leak_in = torch.stack(
                [rem_depth, rear_exit_frac, frs / 54.0, sat_frac_ev, torch.log1p(e_raw_sum)], dim=-1
            )  # (B, 5)

        eh_raw = self.eh_frac_net(eh_in.to(amp_dtype)).squeeze(-1)
        leak_raw = self.leak_mlp(leak_in.to(amp_dtype)).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            had_frac = torch.sigmoid(eh_raw.float())
            # Rear-leakage correction Delta_leak(b) in [0, 3.0]
            delta_leak = F.softplus(leak_raw.float()).clamp(0.0, 3.0)  # (B,)

            kappa_em = self.kappa_em.clamp(5.0, 60.0).unsqueeze(0)
            kappa_had = kappa_em + F.softplus(self.delta_kappa_had_raw).unsqueeze(0)
            kappa_eff = ((1.0 - had_frac) * kappa_em + had_frac * kappa_had) * (1.0 + delta_leak.unsqueeze(1))
            st_e_shower_gev = (st_e_mev * 1e-3) * kappa_eff

            va = v_anchor_mm.float()
            dz_st = (self.station_z_mm.unsqueeze(0) - va[:, 2:3]).clamp_min(10.0)
            tx_st = ((mean_x - va[:, 0:1]) / dz_st).clamp(-0.6, 0.6)
            ty_st = ((mean_y - va[:, 1:2]) / dz_st).clamp(-0.6, 0.6) * has_y_f

            w_st = st_e_mev.clamp_min(0.0)
            w_st_sum = w_st.sum(dim=-1).clamp_min(1e-6)
            w_st_y = w_st * has_y_f
            w_st_y_sum = w_st_y.sum(dim=-1).clamp_min(1e-6)
            tx_coarse = (w_st * tx_st).sum(dim=-1) / w_st_sum
            ty_coarse = (w_st_y * ty_st).sum(dim=-1) / w_st_y_sum
            cal_coarse_axis = torch.stack([va[:, 0], va[:, 1], va[:, 2], tx_coarse, ty_coarse], dim=-1)

            ty_st_eff = torch.where(self.station_has_y.unsqueeze(0), ty_st, ty_coarse.unsqueeze(-1).expand_as(ty_st))
            inv_r = torch.rsqrt(1.0 + tx_st * tx_st + ty_st_eff * ty_st_eff)
            ptx_raw = (st_e_shower_gev * tx_st * inv_r).sum(dim=-1)
            pty_raw = (st_e_shower_gev * ty_st_eff * inv_r).sum(dim=-1)
            e_tot_gev = st_e_shower_gev.sum(dim=-1).clamp_min(1e-4)

            pmu_xyz_gev, has_mu, pmu_mag = CleanSmearedSpectrometerEncoder.extract_3d_muon_momentum_gev(
                spec_feat_clean, v_anchor_mm=v_anchor_mm
            )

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
        cal_kin_vec_raw = self.kin_vec_head(pt_ctx_amp)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            pt_delta = pt_delta_raw.float()
            ptx_cal = ptx_raw + 5.0 * torch.tanh(pt_delta[:, 0])
            pty_cal = pty_raw + 5.0 * torch.tanh(pt_delta[:, 1])

            l00 = self.min_pt_sigma_gev + F.softplus(pt_delta[:, 2]).clamp_max(35.0)
            l10 = 10.0 * torch.tanh(pt_delta[:, 3] / 3.0)
            l11 = self.min_pt_sigma_gev + F.softplus(pt_delta[:, 4]).clamp_max(35.0)
            zeros = torch.zeros_like(l00)
            chol = torch.stack(
                [torch.stack([l00, zeros], dim=-1), torch.stack([l10, l11], dim=-1)], dim=-2
            )
            cal_cov_pt_gev2 = torch.matmul(chol, chol.transpose(-1, -2)) + (self.min_pt_sigma_gev ** 2) * self._eye2

            # In-bore muon-hadron acoplanarity cos(phi_muH) (MIP deposit <= min(2.0, 0.25*E_cal) subtracted)
            pmu_norm = pmu_mag.clamp_min(1.0)
            mu_mip_e = torch.minimum(torch.full_like(pmu_mag, 2.0), 0.25 * e_tot_gev) * has_mu
            pt_mu_mip_x = mu_mip_e * (pmu_xyz_gev[:, 0] / pmu_norm)
            pt_mu_mip_y = mu_mip_e * (pmu_xyz_gev[:, 1] / pmu_norm)
            pt_had_x = ptx_cal - pt_mu_mip_x
            pt_had_y = pty_cal - pt_mu_mip_y
            dot_lh = pmu_xyz_gev[:, 0] * pt_had_x + pmu_xyz_gev[:, 1] * pt_had_y
            pt_mu_mag = torch.sqrt(pmu_xyz_gev[:, 0].pow(2) + pmu_xyz_gev[:, 1].pow(2) + 1e-8)
            pt_had_mag = torch.sqrt(pt_had_x.pow(2) + pt_had_y.pow(2) + 1e-8)
            cos_phi_muH = (dot_lh / (pt_mu_mag * pt_had_mag)).clamp(-1.0, 1.0) * has_mu

            # Rear MIP trail station fraction (st >= max(first_real_st + 6, 30), isolated 1..2-bar 20..1200 PE)
            n_act_vs = (pe > 15.0).float().sum(dim=-1)  # (B, 2, 54)
            pe_vs = pe.sum(dim=-1)                      # (B, 2, 54)
            is_mip_vs = (n_act_vs >= 1.0) & (n_act_vs <= 2.0) & (pe_vs >= 20.0) & (pe_vs <= 1200.0)
            is_mip_st = is_mip_vs[:, 0] | is_mip_vs[:, 1]
            tail_start = torch.maximum(frs + 6.0, torch.full_like(frs, 30.0)).unsqueeze(1)
            in_tail = self._st_idx_54.unsqueeze(0) >= tail_start
            rear_mip_trail_st_frac = (is_mip_st & in_tail).float().sum(dim=1) / in_tail.float().sum(dim=1).clamp_min(1.0)

            cal_front_bar_e = e_hat_grid[:, 0, self.pinpoint_stations, :].clamp_min(0.0)  # (B, 12, 40)
            e_hat_sum_mev = (st_e_shower_gev.sum(dim=-1) * 1000.0).clamp_min(0.0)
            cal_kin_vec_pred = cal_kin_vec_raw.float()

            cal_hough_mip_feat: torch.Tensor | None = None
            if self.gen741_scint3d:
                pe_flat_v = pe.reshape(bsz * 2 * n_st, 1, n_b)
                core_pe = (F.avg_pool1d(pe_flat_v, kernel_size=3, stride=1, padding=1) * 3.0).reshape(bsz, 2, n_st, n_b)
                wide_pe = (F.avg_pool1d(pe_flat_v, kernel_size=7, stride=1, padding=3) * 7.0).reshape(bsz, 2, n_st, n_b)
                ring_pe = (wide_pe - core_pe).clamp_min(0.0)
                iso_mip = (
                    (pe >= 120.0)
                    & (pe <= 1200.0)
                    & (core_pe >= 150.0)
                    & (core_pe <= 1600.0)
                    & (ring_pe < 0.25 * core_pe)
                    & valid_clean
                ).float()
                iso_dil = F.max_pool1d(
                    iso_mip.reshape(bsz * 2 * n_st, 1, n_b), kernel_size=3, stride=1, padding=1
                ).reshape(bsz, 2, n_st, n_b)
                after_frs = (self._st_idx_54.view(1, 1, n_st) >= (frs.view(bsz, 1, 1) + 4.0)).float()
                in_b_f = self._hough_in_bounds.unsqueeze(0).float()
                edge_b = self._hough_is_edge.unsqueeze(0)
                rear_m = (self._st_idx_54 >= 40.0).view(1, 1, n_st).float()
                st_idx_row = self._st_idx_54.view(1, 1, n_st)

                hit_x = (
                    iso_dil[:, 0].reshape(bsz, n_st * n_b).index_select(1, self._hough_flat_idx).view(bsz, 360, n_st)
                    * in_b_f
                    * after_frs
                )
                hit_y = (
                    iso_dil[:, 1].reshape(bsz, n_st * n_b).index_select(1, self._hough_flat_idx).view(bsz, 360, n_st)
                    * in_b_f
                    * after_frs
                    * self.station_has_y.view(1, 1, n_st).float()
                )
                len_x = hit_x.sum(dim=-1)   # (B, 360)
                len_y = hit_y.sum(dim=-1)   # (B, 360)
                best_len_x = len_x.amax(dim=1)
                best_len_y = len_y.amax(dim=1)
                rear_len_x = (hit_x * rear_m).sum(dim=-1).amax(dim=1)
                rear_len_y = (hit_y * rear_m).sum(dim=-1).amax(dim=1)

                last_st_x = (hit_x * st_idx_row).amax(dim=-1)
                last_st_y = (hit_y * st_idx_row).amax(dim=-1)
                edge_last_x = (
                    ((hit_x > 0.5) & edge_b & (st_idx_row >= (last_st_x.unsqueeze(-1) - 1.5))).float().sum(dim=-1) > 0.5
                )
                edge_last_y = (
                    ((hit_y > 0.5) & edge_b & (st_idx_row >= (last_st_y.unsqueeze(-1) - 1.5))).float().sum(dim=-1) > 0.5
                )
                side_x = (((len_x >= 4.0) & (last_st_x < 49.0) & edge_last_x).float() * (len_x / 12.0).clamp(0.0, 1.0)).amax(dim=1)
                side_y = (((len_y >= 4.0) & (last_st_y < 49.0) & edge_last_y).float() * (len_y / 12.0).clamp(0.0, 1.0)).amax(dim=1)
                side_exit_score = torch.maximum(side_x, side_y)
                rear_pen_52 = (st_pe[:, 52:].sum(dim=1) > 120.0).float()

                cal_hough_mip_feat = torch.stack(
                    [
                        best_len_x / 54.0,
                        best_len_y / 42.0,
                        rear_len_x / 14.0,
                        rear_len_y / 12.0,
                        side_exit_score,
                        rear_pen_52,
                    ],
                    dim=-1,
                )

        desat_ret: dict[str, torch.Tensor] = {
            "e_hat_grid": e_hat_grid,
            "e_floor_grid": e_floor,
            "e_hat_sum_mev": e_hat_sum_mev,
            "cal_kin_vec_pred": cal_kin_vec_pred,
            "sat_mask_grid": sat_mask,
            "valid_clean_grid": valid_clean,
            "pe_clean_grid": pe,
            "st_e_mev": st_e_mev,
            "st_had_frac": had_frac,
            "kappa_eff": kappa_eff,
            "delta_leak": delta_leak,
            "first_real_st": frs,
            "cal_pt_tot_gev": torch.stack(
                [pt_had_x + pmu_xyz_gev[:, 0], pt_had_y + pmu_xyz_gev[:, 1]], dim=-1
            ),
            "cal_pt_had_gev": torch.stack([pt_had_x, pt_had_y], dim=-1),
            "cal_cov_pt_gev2": cal_cov_pt_gev2,
            "cal_e_tot_gev": e_tot_gev,
            "has_inbore_muon": has_mu,
            "cos_phi_muH": cos_phi_muH,
            "rear_mip_trail_st_frac": rear_mip_trail_st_frac,
            "cal_coarse_axis": cal_coarse_axis,
            "cal_front_bar_e": cal_front_bar_e,
        }
        if cal_hough_mip_feat is not None:
            desat_ret["cal_hough_mip_feat"] = cal_hough_mip_feat
        return desat_ret


class _Sparse2DBarSubShowerExtractor(nn.Module):
    """Parallel Sparse 2D Bar-Level High-E Core & Rear-MIP Auxiliary Branch (`N_bar_cap = 256`).

    Selects `224` top-`e_hat` bars + `32` rear (`st >= 42`) active bars (zero duplicates, zero sync),
    runs 2 layers of BF16 `F.scaled_dot_product_attention`, and produces energy-conserving bar-to-slot
    softmax `assign_kb (B, K_sub, 256)` (`K_sub = 8` in Gen7.2 additive parallel mode), 3D sub-shower
    `(cx, cy, cz)`, and 4-class sub-shower type probabilities `[EM_core, Had_jet, MIP_trail, Pi0_subcore]`.
    """

    def __init__(
        self,
        d_2d: int,
        d_cal: int,
        n_subclusters: int = 24,
        n_bar_top: int = 224,
        n_bar_rear: int = 32,
        n_bar_mip: int = 0,
        n_heads: int = 4,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_2d = int(d_2d)
        self.d_cal = int(d_cal)
        self.n_sub = int(n_subclusters)
        self.n_bar_top = int(n_bar_top)
        self.n_bar_rear = int(n_bar_rear)
        self.n_bar_mip = int(n_bar_mip)
        self.n_bar_cap = self.n_bar_top + self.n_bar_rear + self.n_bar_mip
        self.n_heads = n_heads if d_cal % n_heads == 0 else 4
        self.head_dim = d_cal // self.n_heads

        # Bar token projection: [h_2d(d_2d), log1p(e_hat), sat_flag, view_id, bar_coord_rel/200,
        #                        z_rel_start/1000, st_x0/160, bar_local_iso, bar_is_mip_like] -> d_cal
        self.bar_proj = nn.Sequential(
            nn.Linear(d_2d + 8, d_cal),
            _RMSNorm(d_cal),
            nn.SiLU(),
            nn.Linear(d_cal, d_cal),
            _RMSNorm(d_cal),
        )
        self.sub_queries = nn.Parameter(torch.randn(1, self.n_sub, d_cal) * (1.0 / math.sqrt(d_cal)))

        self.xattn_layers = nn.ModuleList()
        for _ in range(2):
            self.xattn_layers.append(
                nn.ModuleDict(
                    {
                        "q_norm": _RMSNorm(d_cal),
                        "kv_norm": _RMSNorm(d_cal),
                        "q_proj": nn.Linear(d_cal, d_cal, bias=False),
                        "k_proj": nn.Linear(d_cal, d_cal, bias=False),
                        "v_proj": nn.Linear(d_cal, d_cal, bias=False),
                        "o_proj": nn.Linear(d_cal, d_cal, bias=False),
                        "ffn_norm": _RMSNorm(d_cal),
                        "ffn": _Gen7CalSwiGLU(d_cal, mult=3, dropout=dropout),
                    }
                )
            )
        self.out_norm = _RMSNorm(d_cal)
        self.assign_q = nn.Linear(d_cal, d_cal // 2, bias=False)
        self.assign_k = nn.Linear(d_cal, d_cal // 2, bias=False)
        self.geom_head = nn.Linear(d_cal, 3)  # [w_x_raw, w_y_raw, exist_logit]
        self.type_head = nn.Linear(d_cal, 4)  # [EM_core, Had_jet, MIP_trail, Pi0_subcore]

    def forward(
        self,
        hx: torch.Tensor,            # (B, d_2d, 54, 40)
        hy: torch.Tensor,            # (B, d_2d, 54, 40)
        e_hat_grid: torch.Tensor,    # (B, 2, 54, 40) float32 [MeV]
        pe_grid: torch.Tensor,       # (B, 2, 54, 40) float32 [PE]
        sat_grid: torch.Tensor,      # (B, 2, 54, 40) float32
        valid_grid: torch.Tensor,    # (B, 2, 54, 40) bool
        kappa_eff: torch.Tensor,     # (B, 54) float32
        station_z_mm: torch.Tensor,  # (54,) float32
        station_x0: torch.Tensor,    # (54,) float32
        station_has_y: torch.Tensor, # (54,) bool
        bar_x_mm: torch.Tensor,      # (40,) float32
        bar_y_mm: torch.Tensor,      # (40,) float32
        v_anchor_mm: torch.Tensor,   # (B, 3) float32
        first_real_st: torch.Tensor, # (B,) float32
    ) -> dict[str, torch.Tensor]:
        bsz, _, n_st, n_b = e_hat_grid.shape
        dev = e_hat_grid.device
        dtype = hx.dtype
        va = v_anchor_mm.float()

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Local bar isolation: e_hat[b] / (e_hat[b] + e_hat[b-1] + e_hat[b+1] + 1e-3)
            e_f = e_hat_grid.float()
            e_left = F.pad(e_f[..., :-1], (1, 0))
            e_right = F.pad(e_f[..., 1:], (0, 1))
            bar_iso = (e_f / (e_f + e_left + e_right + 1e-3)).clamp(0.0, 1.0)
            pe_f = pe_grid.float()
            bar_is_mip = ((pe_f >= 20.0) & (pe_f <= 1200.0) & (bar_iso > 0.65) & valid_grid).float()

            # Flatten (2, 54, 40) -> L = 4320 candidate bars/event
            n_tot_bar = 2 * n_st * n_b
            e_flat = e_f.reshape(bsz, n_tot_bar)
            val_flat = valid_grid.bool().reshape(bsz, n_tot_bar)

            # Stratified zero-sync top-K: 224 top-e_hat + 32 rear (st >= 42) excluding top-224
            neg_inf = torch.full_like(e_flat, -1e9)
            score_top = torch.where(val_flat, e_flat, neg_inf)
            _, idx_top = torch.topk(score_top, k=self.n_bar_top, dim=1, largest=True)

            taken = torch.zeros_like(val_flat).scatter(1, idx_top, True)
            st_flat = torch.arange(n_st, device=dev, dtype=torch.long).view(1, 1, n_st, 1).expand(bsz, 2, n_st, n_b).reshape(bsz, n_tot_bar)
            is_rear = (st_flat >= 42) & val_flat & (~taken)
            score_rear = torch.where(is_rear, e_flat + 1e-3, neg_inf)
            _, idx_rear = torch.topk(score_rear, k=self.n_bar_rear, dim=1, largest=True)
            val_rear = torch.gather(is_rear, 1, idx_rear)

            if self.n_bar_mip > 0:
                # Bucket-3 (Gen7.4.1 G741-C): stratified 32 all-depth isolated MIP bars (st >= frs + 3, excl. top+rear)
                pe_v = pe_f.reshape(bsz * 2 * n_st, 1, n_b)
                core_p = (F.avg_pool1d(pe_v, kernel_size=3, stride=1, padding=1) * 3.0).reshape(bsz, 2, n_st, n_b)
                wide_p = (F.avg_pool1d(pe_v, kernel_size=7, stride=1, padding=3) * 7.0).reshape(bsz, 2, n_st, n_b)
                ring_p = (wide_p - core_p).clamp_min(0.0)
                mip_iso_b = (
                    (pe_f >= 120.0)
                    & (pe_f <= 1200.0)
                    & (core_p >= 150.0)
                    & (core_p <= 1600.0)
                    & (ring_p < 0.25 * core_p)
                    & valid_grid
                ).float().reshape(bsz, n_tot_bar)
                taken2 = taken | torch.zeros_like(val_flat).scatter(1, idx_rear, val_rear)
                bi_flat = (
                    torch.arange(n_b, device=dev, dtype=torch.long)
                    .view(1, 1, 1, n_b)
                    .expand(bsz, 2, n_st, n_b)
                    .reshape(bsz, n_tot_bar)
                )
                is_edge_b = ((bi_flat <= 2) | (bi_flat >= (n_b - 3))).float()
                is_mip_cand = (
                    (st_flat >= (first_real_st.long().unsqueeze(1) + 3))
                    & val_flat
                    & (~taken2)
                    & (mip_iso_b > 0.5)
                )
                score_mip = torch.where(
                    is_mip_cand,
                    mip_iso_b * (1.0 + 0.02 * st_flat.float() + 0.4 * is_edge_b),
                    neg_inf,
                )
                _, idx_mip = torch.topk(score_mip, k=self.n_bar_mip, dim=1, largest=True)
                sel_idx = torch.cat([idx_top, idx_rear, idx_mip], dim=1)  # (B, 256)
                sel_val = torch.cat(
                    [torch.gather(val_flat, 1, idx_top), val_rear, torch.gather(is_mip_cand, 1, idx_mip)],
                    dim=1,
                )  # (B, 256) bool
            else:
                sel_idx = torch.cat([idx_top, idx_rear], dim=1)  # (B, 256)
                # Rear 32 slots MUST use `is_rear` validity so <32 rear-bar events never duplicate Station 0!
                sel_val = torch.cat([torch.gather(val_flat, 1, idx_top), val_rear], dim=1)  # (B, 256) bool
            sel_e = torch.gather(e_flat, 1, sel_idx) * sel_val.float()
            sel_sat = torch.gather(sat_grid.float().reshape(bsz, n_tot_bar), 1, sel_idx) * sel_val.float()
            sel_iso = torch.gather(bar_iso.reshape(bsz, n_tot_bar), 1, sel_idx) * sel_val.float()
            sel_mip = torch.gather(bar_is_mip.reshape(bsz, n_tot_bar), 1, sel_idx) * sel_val.float()

            sel_vw = torch.div(sel_idx, n_st * n_b, rounding_mode="floor")  # 0 (X) or 1 (Y)
            rem_s = sel_idx % (n_st * n_b)
            sel_st = torch.div(rem_s, n_b, rounding_mode="floor")
            sel_bi = rem_s % n_b

            sel_x = bar_x_mm[sel_bi]
            sel_y = bar_y_mm[sel_bi]
            sel_z = station_z_mm[sel_st]
            sel_x0 = station_x0[sel_st]
            sel_kappa = torch.gather(kappa_eff, 1, sel_st)
            z_start_ev = station_z_mm[first_real_st.long().clamp(0, n_st - 1)].unsqueeze(1)

            coord_rel = torch.where(
                sel_vw == 0,
                (sel_x - va[:, 0:1]) / 200.0,
                (sel_y - va[:, 1:2]) / 200.0,
            )
            z_rel_start = (sel_z - z_start_ev) / 1000.0

            bar_phys8 = torch.stack(
                [
                    torch.log1p(sel_e),
                    sel_sat,
                    sel_vw.float(),
                    coord_rel,
                    z_rel_start,
                    sel_x0 / 160.0,
                    sel_iso,
                    sel_mip,
                ],
                dim=-1,
            ) * sel_val.float().unsqueeze(-1)  # (B, 256, 8)

        # Direct 256-bar gather from NHWC hx/hy (ZERO 4,320-bar stack/copy!)
        n_bar = int(self.n_bar_cap)
        d_2d = int(self.d_2d)
        idx_sb = rem_s.unsqueeze(-1).expand(bsz, n_bar, d_2d)
        hx_seq = hx.permute(0, 2, 3, 1).reshape(bsz, n_st * n_b, d_2d)
        hy_seq = hy.permute(0, 2, 3, 1).reshape(bsz, n_st * n_b, d_2d)
        hx_sel = torch.gather(hx_seq, 1, idx_sb)
        hy_sel = torch.gather(hy_seq, 1, idx_sb)
        sel_h2d = torch.where((sel_vw == 0).unsqueeze(-1), hx_sel, hy_sel)  # (B, 256, d_2d)
        bar_tok = self.bar_proj(torch.cat([sel_h2d, bar_phys8.to(dtype)], dim=-1)) * sel_val.to(dtype).unsqueeze(-1)

        # 2-layer BF16 SDPA cross-attention from K_sub queries to 256 active 2D bars
        # Use out-of-place torch.cat (ZERO in-place select_scatter_default under torch.compile(dynamic=True)!)
        any_v = sel_val.float().sum(dim=1, keepdim=True) > 0.5
        val_safe = torch.cat([sel_val[:, :1] | (~any_v), sel_val[:, 1:]], dim=1)
        n_sub = int(self.n_sub)
        n_h = int(self.n_heads)
        d_cal = int(self.d_cal)
        k_bias = torch.where(
            val_safe,
            torch.zeros((), dtype=dtype, device=dev),
            torch.full((), -1e4, dtype=dtype, device=dev),
        ).reshape(bsz, 1, 1, n_bar)

        q_h = self.sub_queries.to(dtype).expand(bsz, -1, -1)
        for layer in self.xattn_layers:
            qn = layer["q_norm"](q_h)
            kvn = layer["kv_norm"](bar_tok)
            q = layer["q_proj"](qn).reshape(bsz, n_sub, n_h, -1).transpose(1, 2)
            k = layer["k_proj"](kvn).reshape(bsz, n_bar, n_h, -1).transpose(1, 2)
            v = layer["v_proj"](kvn).reshape(bsz, n_bar, n_h, -1).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=k_bias.to(q.dtype))
            q_h = q_h + layer["o_proj"](ao.transpose(1, 2).reshape(bsz, n_sub, d_cal))
            q_h = q_h + layer["ffn"](layer["ffn_norm"](q_h))
        h_sub = self.out_norm(q_h)

        # Energy-conserving bar-to-slot softmax in FP32 (sum_k assign_kb == 1 per valid bar!)
        # Evaluate linear heads outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        aq_raw = self.assign_q(h_sub)        # (B, K_sub, D/2)
        ak_raw = self.assign_k(bar_tok)      # (B, 256, D/2)
        g_raw_amp = self.geom_head(h_sub)
        type_logits_raw = self.type_head(h_sub)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            aq = aq_raw.float()
            ak = ak_raw.float()
            logits_kb = torch.matmul(aq, ak.transpose(1, 2)) / math.sqrt(float(max(1, aq.shape[-1])))
            assign_kb = F.softmax(logits_kb, dim=1) * sel_val.float().unsqueeze(1)  # (B, K_sub, 256)

            # Exact view-aware energy conservation: 0.5 per bar on XY doublets, 1.0 on X-only PinpointBlock stations!
            w_view = torch.where(
                station_has_y[sel_st],
                torch.full_like(sel_e, 0.5),
                torch.ones_like(sel_e),
            )
            w_be = assign_kb * (sel_e * w_view).unsqueeze(1)  # (B, K_sub, 256)
            cal_sub_e_mev = w_be.sum(dim=-1)  # (B, K_sub) [MeV]
            # Per-slot shower-calibrated kappa
            w_be_sum = w_be.sum(dim=-1).clamp_min(1e-6)
            cal_sub_kappa = (w_be * sel_kappa.unsqueeze(1)).sum(dim=-1) / w_be_sum

            # 3D coordinates: cx from X-view bars, cy from Y-view bars, cz from all bars!
            wx_kb = w_be * (sel_vw == 0).float().unsqueeze(1)
            wy_kb = w_be * (sel_vw == 1).float().unsqueeze(1)
            wx_s = wx_kb.sum(dim=-1)
            wy_s = wy_kb.sum(dim=-1)
            has_y_slot = (wy_s > 1e-4).float()
            cx = torch.where(
                wx_s > 1e-4,
                (wx_kb * sel_x.unsqueeze(1)).sum(dim=-1) / wx_s.clamp_min(1e-4),
                va[:, 0:1].expand(bsz, self.n_sub),
            )
            cy = torch.where(
                wy_s > 1e-4,
                (wy_kb * sel_y.unsqueeze(1)).sum(dim=-1) / wy_s.clamp_min(1e-4),
                va[:, 1:2].expand(bsz, self.n_sub),
            )
            cz = torch.where(
                w_be_sum > 1e-4,
                (w_be * sel_z.unsqueeze(1)).sum(dim=-1) / w_be_sum,
                va[:, 2:3].expand(bsz, self.n_sub),
            )
            cal_sub_xyz_mm = torch.stack([cx, cy, cz], dim=-1)  # (B, K_sub, 3)

            g_raw = g_raw_amp.float()
            cal_sub_w_mm = torch.stack(
                [3.0 + F.softplus(g_raw[..., 0]).clamp_max(80.0), 3.0 + F.softplus(g_raw[..., 1]).clamp_max(80.0)],
                dim=-1,
            )
            exist_prob = torch.sigmoid(g_raw[..., 2])
            cal_sub_mask = (cal_sub_e_mev > 0.05) | (any_v & (cal_sub_e_mev > 1e-4) & (exist_prob > 0.5))
            cal_sub_e_mev = cal_sub_e_mev * cal_sub_mask.float()
            cal_sub_type_probs = F.softmax(type_logits_raw.float(), dim=-1)  # (B, K_sub, 4)

        cal_sub_feat = h_sub * (cal_sub_mask.float() * exist_prob).to(dtype).unsqueeze(-1)
        return {
            "cal_sub_feat": cal_sub_feat,
            "cal_sub_xyz_mm": cal_sub_xyz_mm,
            "cal_sub_e_mev": cal_sub_e_mev,
            "cal_sub_kappa": cal_sub_kappa,
            "cal_sub_w_mm": cal_sub_w_mm,
            "cal_sub_mask": cal_sub_mask,
            "cal_sub_type_probs": cal_sub_type_probs,
            "cal_sub_has_y": has_y_slot,
        }


class Gen7Sparse2DBarSubShowerBackbone(nn.Module):
    """Gen7.2 Full-Bar `MaskedRMSNormStereoNexus` core (3 2D ResBlocks + 2 Stereo Nexus bridges +
    Sandwich/QK-Norm 54-station BF16 SDPA w/ `res_scale=0.2` + `64` full-bar post-station
    subclusters) paired with an additive parallel 256-bar high-E core/rear-MIP branch!
    """

    def __init__(
        self,
        d_cal: int = 128,
        n_layers: int = 2,
        n_subclusters: int = 64,
        n_heads: int = 4,
        dropout: float = 0.08,
        gen74_elliptical_anchor: bool = False,
        gen741_scint3d: bool = False,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.gen74_elliptical_anchor = bool(gen74_elliptical_anchor)
        self.gen741_scint3d = bool(gen741_scint3d)
        self._use_bar_has_y = bool(self.gen74_elliptical_anchor or self.gen741_scint3d)
        d_2d = max(48, d_cal // 2)
        self.d_2d = d_2d
        self.n_heads = n_heads if d_cal % n_heads == 0 else 4
        self.head_dim = d_cal // self.n_heads

        # Restored full MaskedRMSNormStereoNexus 2D core: 3 ResBlocks + 2 Stereo Nexus bridges!
        self.x_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        self.y_in = nn.Conv2d(5, d_2d, kernel_size=1, bias=False)
        self.x_block1 = _MaskedResBlock2D(d_2d, kernel_size=(3, 5))
        self.y_block1 = _MaskedResBlock2D(d_2d, kernel_size=(3, 5))
        self.nexus_bridge = _StereoStationNexusBridge(d_2d)
        self.x_block2 = _MaskedResBlock2D(d_2d, kernel_size=(3, 5))
        self.y_block2 = _MaskedResBlock2D(d_2d, kernel_size=(3, 5))
        self.nexus_bridge2 = _StereoStationNexusBridge(d_2d)
        self.x_post_block = _MaskedResBlock2D(d_2d, kernel_size=(3, 3))
        self.y_post_block = _MaskedResBlock2D(d_2d, kernel_size=(3, 3))
        self.x_out_norm = MaskedRMSNorm2D(d_2d)
        self.y_out_norm = MaskedRMSNorm2D(d_2d)

        # Additive parallel 256-bar high-E core + rear-MIP (+ 32 all-depth iso-MIP under G741-C) branch
        if self.gen741_scint3d:
            k_bar = 16
            k_st = max(1, int(n_subclusters) - k_bar)
            self.bar_sub_extractor = _Sparse2DBarSubShowerExtractor(
                d_2d=d_2d,
                d_cal=d_cal,
                n_subclusters=k_bar,
                n_bar_top=192,
                n_bar_rear=32,
                n_bar_mip=32,
                n_heads=self.n_heads,
                dropout=dropout,
            )
        else:
            k_st = int(n_subclusters)
            self.bar_sub_extractor = _Sparse2DBarSubShowerExtractor(
                d_2d=d_2d,
                d_cal=d_cal,
                n_subclusters=8,
                n_bar_top=224,
                n_bar_rear=32,
                n_bar_mip=0,
                n_heads=self.n_heads,
                dropout=dropout,
            )
        self.bar_core_proj = nn.Linear(
            d_cal + (7 if self._use_bar_has_y else 6), d_cal, bias=False
        )

        # All-54-station longitudinal BF16 SDPA encoder w/ QK-RMSNorm + Sandwich-RMSNorm + res_scale=0.2!
        self.st_proj = nn.Sequential(
            nn.Linear(d_2d * 4 + 8, d_cal),
            _RMSNorm(d_cal),
            nn.SiLU(),
            nn.Linear(d_cal, d_cal),
            _RMSNorm(d_cal),
        )
        n_st_l = max(2, int(n_layers))
        self.st_layers = nn.ModuleList()
        for _ in range(n_st_l):
            self.st_layers.append(
                nn.ModuleDict(
                    {
                        "norm1": _RMSNorm(d_cal),
                        "qkv": nn.Linear(d_cal, 3 * d_cal, bias=False),
                        "q_head_norm": _RMSNorm(self.head_dim),
                        "k_head_norm": _RMSNorm(self.head_dim),
                        "proj": nn.Linear(d_cal, d_cal, bias=False),
                        "attn_post_norm": _RMSNorm(d_cal),
                        "norm2": _RMSNorm(d_cal),
                        "ffn": _Gen7CalSwiGLU(d_cal, mult=3, dropout=dropout),
                        "ffn_post_norm": _RMSNorm(d_cal),
                    }
                )
            )
        self.st_res_attn = nn.ParameterList(
            [nn.Parameter(torch.full((d_cal,), 0.2)) for _ in range(n_st_l)]
        )
        self.st_res_ffn = nn.ParameterList(
            [nn.Parameter(torch.full((d_cal,), 0.2)) for _ in range(n_st_l)]
        )
        self.st_final_norm = _RMSNorm(d_cal)

        # Full-bar post-station sub-shower extractor (64 slots legacy; 48 slots + 16 2D-bar = 64 under G741-C!)
        self.sub_extractor = _SubShowerSlotExtractor(
            d_cal=d_cal,
            n_subclusters=k_st,
            n_heads=self.n_heads,
            dropout=dropout,
        )
        self.sub_type_head = nn.Linear(d_cal, 4)

    def forward(
        self,
        e_hat_grid: torch.Tensor,
        pe_grid: torch.Tensor,
        sat_mask_grid: torch.Tensor,
        valid_grid: torch.Tensor,
        st_e_mev: torch.Tensor,
        st_had_frac: torch.Tensor,
        kappa_eff: torch.Tensor,
        station_z_mm: torch.Tensor,
        station_x0: torch.Tensor,
        station_lam: torch.Tensor,
        station_has_y: torch.Tensor,
        bar_x_mm: torch.Tensor,
        bar_y_mm: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        first_real_st: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz, _, n_st, n_b = e_hat_grid.shape
        dev = e_hat_grid.device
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

        x_in = torch.cat([torch.log1p(ex), sx, bx_rel, z_rel * mx, x0_norm * mx], dim=1)
        y_in = torch.cat([torch.log1p(ey), sy, by_rel, z_rel * my, x0_norm * my], dim=1)
        if _use_nhwc_channels_last(dev):
            x_in = x_in.contiguous(memory_format=torch.channels_last)
            y_in = y_in.contiguous(memory_format=torch.channels_last)
            mx_in = mx.contiguous(memory_format=torch.channels_last)
            my_in = my.contiguous(memory_format=torch.channels_last)
        else:
            mx_in = mx
            my_in = my

        hx0 = self.x_in(x_in)
        hy0 = self.y_in(y_in)
        hx = self.x_block1(hx0 * mx_in.to(hx0.dtype), mx_in)
        hy = self.y_block1(hy0 * my_in.to(hy0.dtype), my_in)
        hx, hy = self.nexus_bridge(hx, hy, mx_in, my_in, ex, ey)
        hx = self.x_block2(hx, mx_in)
        hy = self.y_block2(hy, my_in)
        hx, hy = self.nexus_bridge2(hx, hy, mx_in, my_in, ex, ey)
        hx = self.x_out_norm(self.x_post_block(hx, mx_in), mx_in)
        hy = self.y_out_norm(self.y_post_block(hy, my_in), my_in)

        # 1. Parallel additive 256-bar high-E core + rear-MIP auxiliary readout (energy-weighted, 100% DDP-live!)
        bar_aux = self.bar_sub_extractor(
            hx, hy, e_hat_grid, pe_grid, sat_mask_grid, valid_grid, kappa_eff,
            station_z_mm, station_x0, station_has_y, bar_x_mm, bar_y_mm, v_anchor_mm, first_real_st,
        )
        bar_m_f = bar_aux["cal_sub_mask"].float()
        bar_w = bar_aux["cal_sub_e_mev"].float() * bar_m_f + 1e-4 * bar_m_f
        bar_w_norm = bar_w / bar_w.sum(dim=1, keepdim=True).clamp_min(1e-6)
        bar_tok_parts = [
            bar_aux["cal_sub_feat"].float(),
            bar_aux["cal_sub_w_mm"].float() / 80.0,
            bar_aux["cal_sub_type_probs"].float(),
        ]
        if self._use_bar_has_y:
            bar_tok_parts.append(bar_aux["cal_sub_has_y"].float().unsqueeze(-1))
        bar_tok = torch.cat(bar_tok_parts, dim=-1)
        z_bar_core = self.bar_core_proj((bar_tok * bar_w_norm.unsqueeze(-1)).sum(dim=1).to(hx.dtype))

        # 2. Full-bar 54-station readout -> Sandwich/QK-Norm BF16 SDPA
        dtype = hx.dtype
        wx = ex + 1e-4 * mx
        hx_mean = ((hx.float() * wx).sum(dim=-1) / wx.sum(dim=-1).clamp_min(1e-6)).to(dtype)
        st_has_x = mx.sum(dim=-1).squeeze(1) > 0.5
        hx_max = torch.where(mx > 0.5, hx, torch.full_like(hx, -1e4)).amax(dim=-1) * st_has_x.to(dtype).unsqueeze(1)

        wy = ey + 1e-4 * my
        hy_mean = ((hy.float() * wy).sum(dim=-1) / wy.sum(dim=-1).clamp_min(1e-6)).to(dtype)
        st_has_y_obs = my.sum(dim=-1).squeeze(1) > 0.5
        hy_max = torch.where(my > 0.5, hy, torch.full_like(hy, -1e4)).amax(dim=-1) * st_has_y_obs.to(dtype).unsqueeze(1)

        cx = (ex.squeeze(1) * bar_x_mm.view(1, 1, n_b)).sum(dim=-1) / ex.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cx = torch.where(st_has_x, cx, va[:, 0:1].expand(bsz, n_st))
        cy = (ey.squeeze(1) * bar_y_mm.view(1, 1, n_b)).sum(dim=-1) / ey.squeeze(1).sum(dim=-1).clamp_min(1e-6)
        cy = torch.where(st_has_y_obs, cy, va[:, 1:2].expand(bsz, n_st))
        cz = station_z_mm.unsqueeze(0).expand(bsz, n_st)
        st_xyz_mm = torch.stack([cx, cy, cz], dim=-1)

        st_valid = st_has_x | st_has_y_obs
        st_geom = torch.stack(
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
        st_cat = torch.cat(
            [hx_mean.transpose(1, 2), hx_max.transpose(1, 2), hy_mean.transpose(1, 2), hy_max.transpose(1, 2), st_geom.to(dtype)],
            dim=-1,
        )
        st_h = self.st_proj(st_cat) * st_valid.to(dtype).unsqueeze(-1)

        any_v = st_valid.float().sum(dim=1, keepdim=True) > 0.5
        st_v_safe = torch.cat([st_valid[:, :1] | (~any_v), st_valid[:, 1:]], dim=1)
        n_h_st = int(self.n_heads)
        d_cal_st = int(self.d_cal)
        st_bias = torch.where(
            st_v_safe,
            torch.zeros((), dtype=dtype, device=dev),
            torch.full((), -1e4, dtype=dtype, device=dev),
        ).reshape(bsz, 1, 1, n_st)

        for l_idx, layer in enumerate(self.st_layers):
            qkv = layer["qkv"](layer["norm1"](st_h)).reshape(bsz, n_st, 3, n_h_st, -1)
            v = qkv[:, :, 2].transpose(1, 2)
            q = layer["q_head_norm"](qkv[:, :, 0]).to(v.dtype).transpose(1, 2)
            k = layer["k_head_norm"](qkv[:, :, 1]).to(v.dtype).transpose(1, 2)
            ao = F.scaled_dot_product_attention(q, k, v, attn_mask=st_bias.to(v.dtype))
            attn_delta = layer["attn_post_norm"](layer["proj"](ao.transpose(1, 2).reshape(bsz, n_st, d_cal_st)))
            st_h = st_h + self.st_res_attn[l_idx].to(st_h.dtype) * attn_delta
            ffn_delta = layer["ffn_post_norm"](layer["ffn"](layer["norm2"](st_h)))
            st_h = st_h + self.st_res_ffn[l_idx].to(st_h.dtype) * ffn_delta
            st_h = st_h * st_valid.to(dtype).unsqueeze(-1)
        st_h = self.st_final_norm(st_h) * st_valid.to(dtype).unsqueeze(-1)

        # 3. Post-station full-bar sub-shower extraction (100% of bars & global 54-st RF!)
        sub_out = self.sub_extractor(st_h, st_xyz_mm, st_e_mev, st_valid)
        sub_type_logits = self.sub_type_head(sub_out["cal_sub_feat"])
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            sub_out["cal_sub_type_probs"] = F.softmax(sub_type_logits.float(), dim=-1)
        # Keep sub_type_head DDP-live even on partial ablations where legacy fusion omits cal_sub_type_probs
        sub_out["cal_sub_feat"] = sub_out["cal_sub_feat"] + 0.0 * sub_out["cal_sub_type_probs"].sum().to(sub_out["cal_sub_feat"].dtype)
        if self.gen741_scint3d:
            # Promote 16 2D-bar sub-shower slots directly into cal_sub_* (16 + 48 = 64 exact tokens -> 0% fusion overhead!)
            sub_dt = sub_out["cal_sub_feat"].dtype
            sub_out["cal_sub_feat"] = torch.cat([bar_aux["cal_sub_feat"].to(sub_dt), sub_out["cal_sub_feat"]], dim=1)
            sub_out["cal_sub_xyz_mm"] = torch.cat([bar_aux["cal_sub_xyz_mm"], sub_out["cal_sub_xyz_mm"]], dim=1)
            sub_out["cal_sub_e_mev"] = torch.cat([bar_aux["cal_sub_e_mev"], sub_out["cal_sub_e_mev"]], dim=1)
            sub_out["cal_sub_w_mm"] = torch.cat([bar_aux["cal_sub_w_mm"], sub_out["cal_sub_w_mm"]], dim=1)
            sub_out["cal_sub_mask"] = torch.cat([bar_aux["cal_sub_mask"], sub_out["cal_sub_mask"]], dim=1)
            sub_out["cal_sub_type_probs"] = torch.cat([bar_aux["cal_sub_type_probs"], sub_out["cal_sub_type_probs"]], dim=1)
        sub_out["st_h"] = st_h
        sub_out["st_xyz_mm"] = st_xyz_mm
        sub_out["st_valid"] = st_valid
        sub_out["z_bar_core"] = z_bar_core
        return sub_out


class Gen7CalorimeterEncoder(nn.Module):
    """Top-level Gen7 Module D Calorimeter Encoder (drop-in replacement for `MaskedStereoCalEncoder`)."""

    def __init__(
        self,
        d_cal: int = 128,
        n_layers: int = 2,
        n_cal_subclusters: int = 64,
        dropout: float = 0.08,
        gen74_elliptical_anchor: bool = False,
        gen74_hgpflow_mu_iso: bool = False,
        gen741_scint3d: bool = False,
    ) -> None:
        super().__init__()
        self.d_cal = int(d_cal)
        self.n_cal_subclusters = int(n_cal_subclusters)
        self.gen74_elliptical_anchor = bool(gen74_elliptical_anchor)
        self.gen74_hgpflow_mu_iso = bool(gen74_hgpflow_mu_iso)
        self.gen741_scint3d = bool(gen741_scint3d)

        self.desat = Gen7DAMPEDesat(d_hidden=48, gen741_scint3d=self.gen741_scint3d)
        self.backbone = Gen7Sparse2DBarSubShowerBackbone(
            d_cal=d_cal,
            n_layers=n_layers,
            n_subclusters=n_cal_subclusters,
            dropout=dropout,
            gen74_elliptical_anchor=self.gen74_elliptical_anchor,
            gen741_scint3d=self.gen741_scint3d,
        )
        self.micro_topo_predictor = CalMicroTopologyPredictor(d_cal=d_cal, d_hidden=96, out_dim=5)
        self.st_gate_attn = nn.Sequential(_RMSNorm(d_cal), nn.Linear(d_cal, 2))
        self.zone_readout = nn.Sequential(
            _RMSNorm(d_cal * 5),
            nn.Linear(d_cal * 5, d_cal),
            nn.SiLU(),
            _RMSNorm(d_cal),
        )
        # Residual LayerScale fusion for parallel 256-bar high-E core branch
        self.bar_core_norm = _RMSNorm(d_cal)
        self.bar_core_res_scale = nn.Parameter(torch.full((d_cal,), 0.25))
        self.shared_proj = nn.Sequential(nn.Linear(d_cal * 2, d_cal), _RMSNorm(d_cal))
        self.unique_proj = nn.Sequential(nn.Linear(d_cal * 2, d_cal), _RMSNorm(d_cal))
        self.cal_aux_head = nn.Sequential(_RMSNorm(d_cal * 2), nn.Linear(d_cal * 2, 7))
        if self.gen741_scint3d:
            # Output-only 4D calorimeter physics aux head (NEVER fed into global_ctx_proj!)
            self.cal_phys_aux_head = nn.Sequential(
                _RMSNorm(d_cal * 2),
                nn.Linear(d_cal * 2, 64),
                nn.SiLU(),
                nn.Linear(64, 4),
            )
        # Physics-anchored residual refinement logit blending cos_phi_eH and cos_phi_mipH when has_inbore_muon == 0
        self.cos_lH_gate = nn.Linear(3, 1)
        nn.init.zeros_(self.cos_lH_gate.weight)
        nn.init.zeros_(self.cos_lH_gate.bias)

        # Store spatial (non-1x1) 4D Conv2d weights in NHWC channels_last on non-ROCm builds
        # (preserves state_dict keys/shapes, avoids ROCm 2.3.1 MIOpen & 1x1 conv grad stride mismatches!)
        if _use_nhwc_channels_last():
            for mod in self.modules():
                if isinstance(mod, nn.Conv2d) and tuple(mod.kernel_size) != (1, 1):
                    mod.to(memory_format=torch.channels_last)

    def forward(
        self,
        scint_pe_grid: torch.Tensor | None,
        scint_time_grid: torch.Tensor | None,
        scint_valid_grid: torch.Tensor | None,
        spec_feat_clean: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        *,
        first_real_st: torch.Tensor | None = None,
        mc_provenance_id: torch.Tensor | None = None,
        has_vtx_si: torch.Tensor | None = None,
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
            first_real_st=first_real_st,
            mc_provenance_id=mc_provenance_id,
            bar_pe_sat=bar_pe_sat,
            bar_station=bar_station,
            bar_view_idx=bar_view_idx,
            bar_cu_seqlens=bar_cu_seqlens,
            view_idx_encoding=view_idx_encoding,
        )
        bb_out = self.backbone(
            e_hat_grid=desat_out["e_hat_grid"],
            pe_grid=desat_out["pe_clean_grid"],
            sat_mask_grid=desat_out["sat_mask_grid"],
            valid_grid=desat_out["valid_clean_grid"],
            st_e_mev=desat_out["st_e_mev"],
            st_had_frac=desat_out["st_had_frac"],
            kappa_eff=desat_out["kappa_eff"],
            station_z_mm=self.desat.station_z_mm,
            station_x0=self.desat.station_x0,
            station_lam=self.desat.station_lam,
            station_has_y=self.desat.station_has_y,
            bar_x_mm=self.desat.bar_x_mm,
            bar_y_mm=self.desat.bar_y_mm,
            v_anchor_mm=v_anchor_mm,
            first_real_st=desat_out["first_real_st"],
        )

        # Gen7.2: Direct physics-anchored 2D bar decomposition for cos(phi_eH) & cos(phi_mipH).
        # On ScintOnly/InBore without vertex Si (`~has_vtx_si`), `v_anchor_mm[:2]` is the all-station
        # centroid (optimal for PV XY), which would force complementary core/halo sums to oppose each
        # other (`sum(E*(x-cal_x)) == 0`). Anchor directional slopes to leading `[frs, frs+2]` start
        # centroid when `~has_vtx_si`, and drop `w_view` from directional `pt_em`/`pt_had` components!
        dev = v_anchor_mm.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            va = v_anchor_mm.float()
            e_g = desat_out["e_hat_grid"].float()                    # (B, 2, 54, 40) [MeV]
            pe_g = desat_out["pe_clean_grid"].float()                # (B, 2, 54, 40)
            val_g = desat_out["valid_clean_grid"].bool()             # (B, 2, 54, 40)
            kap_s = desat_out["kappa_eff"].float()                   # (B, 54)
            frs = desat_out["first_real_st"].float()                 # (B,)
            bsz_c, _, n_st, n_b = e_g.shape

            # Raw per-view calibrated energy (no 0.5/1.0 w_view asymmetry on X-only Front30 stations!)
            e_gev_dir = (e_g * 1e-3) * kap_s.view(bsz_c, 1, n_st, 1)

            st_idx = self.desat._st_idx_54.view(1, n_st, 1)          # (1, 54, 1)
            bar_idx = torch.arange(n_b, dtype=torch.float32, device=dev).view(1, 1, n_b)
            in_lead12 = (st_idx >= frs.view(bsz_c, 1, 1)) & (st_idx <= (frs + 12.0).view(bsz_c, 1, 1))
            in_lead14 = (st_idx >= frs.view(bsz_c, 1, 1)) & (st_idx <= (frs + 14.0).view(bsz_c, 1, 1))

            # Leading [frs, frs+2] shower-start centroid (Y extends to frs+6 if X-only front stations)
            in_start3 = (st_idx >= frs.view(bsz_c, 1, 1)) & (st_idx <= (frs + 2.0).view(bsz_c, 1, 1))
            in_start7 = (st_idx >= frs.view(bsz_c, 1, 1)) & (st_idx <= (frs + 6.0).view(bsz_c, 1, 1))
            ex_s3 = (e_g[:, 0] * val_g[:, 0].float() * in_start3.float()).sum(dim=1)  # (B, 40)
            ey_s3 = (e_g[:, 1] * val_g[:, 1].float() * in_start3.float()).sum(dim=1)  # (B, 40)
            ey_s7 = (e_g[:, 1] * val_g[:, 1].float() * in_start7.float()).sum(dim=1)  # (B, 40)
            sum_ex3 = ex_s3.sum(dim=1)
            sum_ey3 = ey_s3.sum(dim=1)
            sum_ey7 = ey_s7.sum(dim=1)
            bx_1d = self.desat.bar_x_mm.view(1, n_b)
            by_1d = self.desat.bar_y_mm.view(1, n_b)
            vx_start = torch.where(
                sum_ex3 > 1e-4,
                (ex_s3 * bx_1d).sum(dim=1) / sum_ex3.clamp_min(1e-4),
                va[:, 0],
            )
            vy_start_3 = (ey_s3 * by_1d).sum(dim=1) / sum_ey3.clamp_min(1e-4)
            vy_start_7 = (ey_s7 * by_1d).sum(dim=1) / sum_ey7.clamp_min(1e-4)
            vy_start = torch.where(
                sum_ey3 > 1e-4,
                vy_start_3,
                torch.where(sum_ey7 > 1e-4, vy_start_7, va[:, 1]),
            )

            if has_vtx_si is not None:
                use_si_ref = has_vtx_si.to(device=dev, dtype=torch.bool)
            else:
                # Fallback: every Pinpoint_G4 pixel plane Z differs from every scint station Z by >= 1.5 mm
                frs_i = frs.long().clamp(0, n_st - 1)
                st_z_frs = self.desat.station_z_mm[frs_i]
                use_si_ref = (st_z_frs - va[:, 2]).abs() >= 1.0

            vx_ref = torch.where(use_si_ref, va[:, 0], vx_start)
            vy_ref = torch.where(use_si_ref, va[:, 1], vy_start)

            # Locate peak X-bar & Y-bar in leading EM zone
            lead_ex_b = (e_g[:, 0] * in_lead12.float()).sum(dim=1)   # (B, 40)
            lead_ey_b = (e_g[:, 1] * in_lead12.float()).sum(dim=1)   # (B, 40)
            pk_bx = lead_ex_b.argmax(dim=1).float().view(bsz_c, 1, 1)
            pk_by = lead_ey_b.argmax(dim=1).float().view(bsz_c, 1, 1)

            core_x = val_g[:, 0] & in_lead14 & ((bar_idx - pk_bx).abs() <= 1.5)
            core_y = val_g[:, 1] & in_lead14 & ((bar_idx - pk_by).abs() <= 1.5)
            halo_x = val_g[:, 0] & (~core_x)
            halo_y = val_g[:, 1] & (~core_y)

            dz_st = (self.desat.station_z_mm.view(1, n_st, 1) - va[:, 2:3, None]).clamp_min(15.0)
            tx_bar = ((self.desat.bar_x_mm.view(1, 1, n_b) - vx_ref.view(bsz_c, 1, 1)) / dz_st).clamp(-0.6, 0.6)
            ty_bar = ((self.desat.bar_y_mm.view(1, 1, n_b) - vy_ref.view(bsz_c, 1, 1)) / dz_st).clamp(-0.6, 0.6)
            ex_gev = e_gev_dir[:, 0]
            ey_gev = e_gev_dir[:, 1]

            pt_em = torch.stack(
                [(ex_gev * core_x.float() * tx_bar).sum(dim=(1, 2)), (ey_gev * core_y.float() * ty_bar).sum(dim=(1, 2))],
                dim=-1,
            )
            pt_had = torch.stack(
                [(ex_gev * halo_x.float() * tx_bar).sum(dim=(1, 2)), (ey_gev * halo_y.float() * ty_bar).sum(dim=(1, 2))],
                dim=-1,
            )

            # Rear isolated MIP trail vs upstream shower
            is_rear_mip = (st_idx >= (frs + 15.0).clamp_max(48.0).view(bsz_c, 1, 1)) & (st_idx >= 32.0)
            mip_x = val_g[:, 0] & is_rear_mip & (pe_g[:, 0] >= 15.0) & (pe_g[:, 0] <= 2500.0)
            mip_y = val_g[:, 1] & is_rear_mip & (pe_g[:, 1] >= 15.0) & (pe_g[:, 1] <= 2500.0)
            up_x = val_g[:, 0] & (~mip_x)
            up_y = val_g[:, 1] & (~mip_y)
            pt_mip = torch.stack(
                [(ex_gev * mip_x.float() * tx_bar).sum(dim=(1, 2)), (ey_gev * mip_y.float() * ty_bar).sum(dim=(1, 2))],
                dim=-1,
            )
            pt_up = torch.stack(
                [(ex_gev * up_x.float() * tx_bar).sum(dim=(1, 2)), (ey_gev * up_y.float() * ty_bar).sum(dim=(1, 2))],
                dim=-1,
            )

            norm_em = torch.sqrt(pt_em[:, 0].pow(2) + pt_em[:, 1].pow(2) + 1e-8)
            norm_had = torch.sqrt(pt_had[:, 0].pow(2) + pt_had[:, 1].pow(2) + 1e-8)
            norm_mip = torch.sqrt(pt_mip[:, 0].pow(2) + pt_mip[:, 1].pow(2) + 1e-8)
            norm_up = torch.sqrt(pt_up[:, 0].pow(2) + pt_up[:, 1].pow(2) + 1e-8)

            cos_phi_eH = ((pt_em * pt_had).sum(dim=-1) / (norm_em * norm_had + 1e-4)).clamp(-1.0, 1.0)
            cos_phi_mipH = ((pt_mip * pt_up).sum(dim=-1) / (norm_mip * norm_up + 1e-4)).clamp(-1.0, 1.0)
            cos_phi_muH = desat_out["cos_phi_muH"].float()
            rear_mip_frac = desat_out["rear_mip_trail_st_frac"].float()
            has_mu = desat_out["has_inbore_muon"].float()

            # Physics-anchored MIP-trail prior + learned residual refinement (never stuck at 0.0!)
            cos_gate_in = torch.stack([torch.log1p(norm_em), torch.log1p(norm_mip), rear_mip_frac], dim=-1)

        cos_gate_delta = self.cos_lH_gate(cos_gate_in.to(bb_out["st_h"].dtype)).squeeze(-1)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            w_mip = torch.sigmoid(4.0 * (rear_mip_frac - 0.15) + cos_gate_delta.float())
            cos_non_inbore = (1.0 - w_mip) * cos_phi_eH + w_mip * cos_phi_mipH
            cos_phi_lH_unified = torch.where(has_mu > 0.5, cos_phi_muH, cos_non_inbore)

        st_h = bb_out["st_h"]
        st_valid = bb_out["st_valid"]
        cal_sub_feat = bb_out["cal_sub_feat"]
        cal_sub_mask = bb_out["cal_sub_mask"]

        cal_distilled_micro_feat = self.micro_topo_predictor(st_h, st_valid)

        st_f = st_h.float()
        st_vf = st_valid.float()
        has_any_st = (st_vf.sum(dim=1, keepdim=True) > 0.5).float()
        gate_logits = self.st_gate_attn(st_h).float().masked_fill(~st_valid.unsqueeze(-1), -1e4)
        gate_w = F.softmax(gate_logits, dim=1) * has_any_st.unsqueeze(-1)
        pool_g0 = torch.einsum("bs,bsd->bd", gate_w[:, :, 0], st_f)
        pool_g1 = torch.einsum("bs,bsd->bd", gate_w[:, :, 1], st_f)
        pool_front = (st_f[:, 0:6] * st_vf[:, 0:6].unsqueeze(-1)).sum(dim=1) / st_vf[:, 0:6].sum(dim=1, keepdim=True).clamp_min(1.0)
        pool_interm = (st_f[:, 6:48] * st_vf[:, 6:48].unsqueeze(-1)).sum(dim=1) / st_vf[:, 6:48].sum(dim=1, keepdim=True).clamp_min(1.0)
        pool_rear = (st_f[:, 48:54] * st_vf[:, 48:54].unsqueeze(-1)).sum(dim=1) / st_vf[:, 48:54].sum(dim=1, keepdim=True).clamp_min(1.0)
        st_pool = self.zone_readout(torch.cat([pool_g0, pool_g1, pool_front, pool_interm, pool_rear], dim=-1).to(st_h.dtype))
        # Additive parallel 256-bar high-E core branch fused cleanly via LayerScale=0.25
        st_pool = st_pool + self.bar_core_res_scale.to(st_pool.dtype) * self.bar_core_norm(bb_out["z_bar_core"].to(st_pool.dtype))

        sub_denom = cal_sub_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        sub_pool = ((cal_sub_feat.float() * cal_sub_mask.float().unsqueeze(-1)).sum(dim=1) / sub_denom).to(st_h.dtype)
        g_cat = torch.cat([st_pool, sub_pool], dim=-1)
        z_cal_s = self.shared_proj(g_cat)
        z_cal_u = self.unique_proj(g_cat)
        z_cal_cat = torch.cat([z_cal_s, z_cal_u], dim=-1)
        cal_logits7 = self.cal_aux_head(z_cal_cat).float()
        cal_phys_aux_4 = self.cal_phys_aux_head(z_cal_cat).float() if self.gen741_scint3d else None

        cal_ret: dict[str, torch.Tensor] = {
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
            "cal_sub_type_probs": bb_out["cal_sub_type_probs"],
            "cal_pt_tot_gev": desat_out["cal_pt_tot_gev"],
            "cal_pt_had_gev": desat_out["cal_pt_had_gev"],
            "cal_cov_pt_gev2": desat_out["cal_cov_pt_gev2"],
            "cal_e_tot_gev": desat_out["cal_e_tot_gev"],
            "nomad_cos_philH": cos_phi_lH_unified,
            "cos_phi_muH": cos_phi_muH,
            "cos_phi_eH": cos_phi_eH,
            "cos_phi_mipH": cos_phi_mipH,
            "rear_mip_trail_st_frac": rear_mip_frac,
            "cal_coarse_axis": desat_out["cal_coarse_axis"],
            "cal_front_bar_e": desat_out["cal_front_bar_e"],
            "cal_distilled_micro_feat": cal_distilled_micro_feat,
            "z_cal_s": z_cal_s,
            "z_cal_u": z_cal_u,
        }
        if self.gen741_scint3d:
            assert cal_phys_aux_4 is not None
            cal_ret["cal_phys_aux_4"] = cal_phys_aux_4
            cal_ret["cal_hough_mip_feat"] = desat_out["cal_hough_mip_feat"]
        if self.gen74_hgpflow_mu_iso:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                pe_cln = desat_out["pe_clean_grid"].float().clamp_min(0.0) * desat_out["valid_clean_grid"].bool().float()
                rear_pe = pe_cln[:, :, 42:, :]
                rear_bar_cnt = (rear_pe > 15.0).float().sum(dim=(1, 2, 3))
                rear_tot_pe = rear_pe.sum(dim=(1, 2, 3))
                tot_pe_all = pe_cln.sum(dim=(1, 2, 3))
                rear_e_frac = rear_tot_pe / tot_pe_all.clamp_min(1.0)
                rear_pe_iso = rear_pe.amax(dim=-1).sum(dim=(1, 2)) / rear_tot_pe.clamp_min(1.0)
                cal_ret["cos_non_inbore"] = cos_non_inbore
                cal_ret["rear_mu_iso_feat4"] = torch.stack(
                    [
                        rear_bar_cnt / 300.0,
                        rear_pe_iso,
                        rear_e_frac,
                        torch.log1p(rear_tot_pe) / 14.0,
                    ],
                    dim=-1,
                )
        return cal_ret
