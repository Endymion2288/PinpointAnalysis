"""High-throughput zero-truncation Gen6 R3 mmap data pipeline, GPU CSR scatter, Pure-SSL
mixed-batch collation, K=5 chunk-modulo OOF split generator, and zero-leakage online masking.

Implements `roadmap/gen6/07_implementation_ready_technical_design.md` §4 & `08` §5:
  - `Gen6MmapR3Dataset`: zero-copy `numpy.memmap` reader for R3 dual-table shard directories
    with **0.00% truncation** up to `35,000+` clusters across all `15` planes (`Plane 0..14`),
    NO `cl_raw_ptr` on disk (derived per-batch via `cumsum(where(n_pix>=2, n_pix, 0))`),
    and strict `Gen6SealAuditGuard` enforcement (`r>=16`, `r==15`, `r==12\\Tune2k`,
    `r==13\\Tune6k` blocked; `r==14` verified 0 truth columns).
  - `scatter_bar_csr_to_dense_3d`: GPU-native vectorized `scatter_` unpacking compact 1D
    calorimeter CSR into `(B, 2, 54, 40)` grids with zero host syncs.
  - `PureSSLMixedBatchSampler` & `collate_pure_ssl_mixed_batch`: mixes labeled `r in 0..9`
    events with zero-truth `r == 14` events cleanly (`is_labeled_mc` kept in `train_meta` only).
  - `generate_k5_chunk_modulo_oof_splits`: exact 5-fold chunk-modulo `{0,1}..{8,9}` OOF
    split generator with hard `oof_overlap == 0` assertion.
  - `apply_zero_leakage_online_mask`: physically removes masked silicon planes & masked
    calorimeter stations and recomputes `v_anchor_mm`, `o_route`, `global_feat_clean`,
    `batch_cl_ptr`, `ev_raw_ptr`, and `bar_cu_seqlens` strictly from the visible subset
    so mutating masked hits yields exact `0.0` change (`Gate-G4` masking invariance).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from analysis.flavour.gen5.build_csr_cache_rdf import (
    FORBIDDEN_ON_DISK_R3_KEYS,
    R3_CLUSTER_DTYPE,
    R3_SUBPIX_DTYPE,
    unpack_r3_clusters_14b,
)
from analysis.flavour.gen5.geometry_p0 import (
    PITCH_X_MM,
    PITCH_Y_MM,
    PIXEL_DET_HEIGHT_MM,
    PIXEL_DET_WIDTH_MM,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    _analytic_pinpoint_g4_z_arrays,
)
from analysis.flavour.gen6.config import (
    Gen6ObservableBatch,
    assert_pure_observable_batch,
    is_forbidden_truth_key,
)
from analysis.flavour.gen6.digitizer_and_stress import (
    recompute_spec_feat_clean_3d,
    recompute_spec_feat_clean_3d_g7,
)
from analysis.flavour.gen6.seal_and_governance import (
    Gen6SealAuditGuard,
    SealViolationError,
    assert_gen6_unsealed_path,
    assert_holdout_legacy_tune_excluded,
    assert_pure_ssl_zero_truth,
)

N_PLANES_GEN6 = 15
N_STATIONS_GEN6 = 54
N_VIEWS_GEN6 = 2
N_BARS_GEN6 = 40
N_SPEC_SLOTS_MAX = 32
N_SPEC_SLOTS_G7 = 96
N_SPEC_PER_STATION_G7 = 32

# Exact K=5 chunk-modulo OOF folds over Gen6-Train (r_mod20 in 0..9)
K5_OOF_VAL_MODULI: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
)

_PIXEL_Z_MM_NP, _STATION_Z_MM_NP = _analytic_pinpoint_g4_z_arrays()
_BAR_X_CENTERS_MM_NP = (77.0 - 210.0) + (np.arange(N_BARS_GEN6, dtype=np.float32) + 0.5) * 10.5
_BAR_Y_CENTERS_MM_NP = (-12.0 - 210.0) + (np.arange(N_BARS_GEN6, dtype=np.float32) + 0.5) * 10.5
_S_INTER_NP = np.array([12, 19, 26, 33, 40, 47], dtype=np.int64)
_GEOM_TENSOR_CACHE: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_geom_tensors(
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached read-only normal (non-inference) geometry tensors on `device`."""
    dev = torch.device(device)
    cached = _GEOM_TENSOR_CACHE.get(dev)
    if cached is None:
        with torch.inference_mode(False), torch.no_grad():
            cached = (
                torch.tensor(_PIXEL_Z_MM_NP, device=dev, dtype=torch.float32),
                torch.tensor(_STATION_Z_MM_NP, device=dev, dtype=torch.float32),
                torch.tensor(_BAR_X_CENTERS_MM_NP, device=dev, dtype=torch.float32),
                torch.tensor(_BAR_Y_CENTERS_MM_NP, device=dev, dtype=torch.float32),
                torch.tensor(_S_INTER_NP, device=dev, dtype=torch.int64),
            )
        _GEOM_TENSOR_CACHE[dev] = cached
    return cached


def _pack_spec_hits_stratified_96_np(
    st_raw: np.ndarray,
    x_raw: np.ndarray,
    y_raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack raw spectrometer hits into per-station stratified `96 = 3 x 32` slots sorted by `r_bore` ascending."""
    spec_xy = np.zeros((N_SPEC_SLOTS_G7, 2), dtype=np.float32)
    spec_st = np.repeat(np.arange(3, dtype=np.uint8), N_SPEC_PER_STATION_G7)
    spec_val = np.zeros((N_SPEC_SLOTS_G7,), dtype=np.bool_)
    if len(st_raw) == 0:
        return spec_xy, spec_st, spec_val
    st_i = np.asarray(st_raw, dtype=np.int64)
    xf = np.asarray(x_raw, dtype=np.float32)
    yf = np.asarray(y_raw, dtype=np.float32)
    r_bore = np.hypot(xf, yf + 10.0)
    for s_id in (0, 1, 2):
        idx = np.nonzero(st_i == s_id)[0]
        if len(idx) == 0:
            continue
        if len(idx) > N_SPEC_PER_STATION_G7:
            order = np.argsort(r_bore[idx], kind="mergesort")[:N_SPEC_PER_STATION_G7]
            idx = idx[order]
        elif len(idx) > 1:
            order = np.argsort(r_bore[idx], kind="mergesort")
            idx = idx[order]
        off = s_id * N_SPEC_PER_STATION_G7
        n_k = len(idx)
        spec_xy[off : off + n_k, 0] = xf[idx]
        spec_xy[off : off + n_k, 1] = yf[idx]
        spec_val[off : off + n_k] = True
    return spec_xy, spec_st, spec_val


def compute_gen7_anchor_and_routing(
    pe_grid: torch.Tensor,          # (B, 2, 54, 40) float32 [PE]
    val_grid: torch.Tensor,         # (B, 2, 54, 40) bool
    cl_plane: torch.Tensor,         # (N_cl,) uint8/int64
    cl_peak_col: torch.Tensor,      # (N_cl,) uint16/int64
    cl_peak_row: torch.Tensor,      # (N_cl,) uint16/int64
    cl_morph_feat: torch.Tensor,    # (N_cl, 8) float32
    cl_ev: torch.Tensor,            # (N_cl,) int64 in [0, B)
    spec_feat_clean: torch.Tensor,  # (B, 10) float32
    *,
    sim_diffusion_um: torch.Tensor | None = None,
    mc_provenance_id: torch.Tensor | None = None,
    gen74_elliptical_anchor: bool = False,
) -> dict[str, torch.Tensor]:
    """Gen7.2 Module A: Backsplash-free shower-start `first_real_st`, single-plane `edep_mip^2` Si
    / full-shower calorimeter `v_anchor_mm`, pure `Front30`/`Interm150` regimes, exclusive
    `o_route (B, 8)`, and decoupled `has_vtx_si_obs` & `has_downstream_si_obs` gates.

    100% pure-observable (ZERO truth keys), single-event i.i.d., ZERO `.item()`/`.any()` syncs.
    Shared verbatim between dataset loading and `apply_zero_leakage_online_mask` (`Gate-G4 == 0.0`).
    """
    bsz = int(pe_grid.shape[0])
    device = pe_grid.device
    px_min = -0.5 * PIXEL_DET_WIDTH_MM
    py_min = -12.0 - 0.5 * PIXEL_DET_HEIGHT_MM
    pix_z_t, st_z_t, bar_x_t, bar_y_t, s_inter_t = _get_geom_tensors(device)

    with torch.amp.autocast(device_type=device.type, enabled=False):
        val_f = val_grid.bool().float()
        pe_f = pe_grid.float().clamp_min(0.0) * val_f
        st_pe = pe_f.sum(dim=(1, 3))  # (B, 54) [PE]
        pe_sum = st_pe.sum(dim=1)
        front_pe = st_pe[:, :6].sum(dim=1)
        n_sat = (pe_f >= float(SIPM_SAT_FLAG_PE)).float().sum(dim=(1, 2, 3))
        n_bars = val_f.sum(dim=(1, 2, 3))

        # 1. Backsplash-free shower-start station `first_real_st (B,) int64` (Gen7.2: tight 0.10*max >= 500 PE floor!)
        st_pe_max = st_pe.amax(dim=1)  # (B,)
        pe_thr = (0.10 * st_pe_max).clamp(min=500.0, max=5000.0)
        st_real = torch.where(
            (st_pe_max >= 500.0).unsqueeze(1),
            st_pe >= pe_thr.unsqueeze(1),
            st_pe >= 15.0,
        )
        st_idx_grid = torch.arange(N_STATIONS_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
        first_real_st = torch.where(
            st_real, st_idx_grid, torch.full_like(st_idx_grid, N_STATIONS_GEN6)
        ).amin(dim=1)

        # 2. Gen7.3 pure-observable shower-core calorimeter XY anchor (`cal_lead8_g15_pk2_siR10_ge2`):
        #    Full-shower argmax+-2 centroid `(cx_a, cy_a)` refined by leading [frs, frs+8](X) / +12(Y)
        #    argmax+-2 centroid gated on (>=15% view PE & >=50 PE) -> 5x cleaner global XY (3.35 mm med)!
        wx_all = pe_f[:, 0].sum(dim=1)  # (B, 40)
        wy_all = pe_f[:, 1].sum(dim=1)  # (B, 40)
        sum_wx_a = wx_all.sum(dim=1)
        sum_wy_a = wy_all.sum(dim=1)
        n_bars_v = int(wx_all.shape[1])
        bar_idx = torch.arange(n_bars_v, device=device, dtype=torch.int64).unsqueeze(0)  # (1, 40)

        pk_xa = wx_all.argmax(dim=1, keepdim=True)
        pk_ya = wy_all.argmax(dim=1, keepdim=True)
        wx_a_pk = wx_all * ((bar_idx - pk_xa).abs() <= 2).float()
        wy_a_pk = wy_all * ((bar_idx - pk_ya).abs() <= 2).float()
        sum_wx_a_pk = wx_a_pk.sum(dim=1)
        sum_wy_a_pk = wy_a_pk.sum(dim=1)
        cx_a = torch.where(
            sum_wx_a_pk > 10.0,
            (wx_a_pk * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx_a_pk.clamp_min(1.0),
            torch.full((bsz,), 77.0, device=device),
        )
        cy_a = torch.where(
            sum_wy_a_pk > 10.0,
            (wy_a_pk * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy_a_pk.clamp_min(1.0),
            torch.full((bsz,), -12.0, device=device),
        )

        frs_col = first_real_st.unsqueeze(1)  # (B, 1)
        in_lead_x = ((st_idx_grid >= frs_col) & (st_idx_grid <= frs_col + 8)).float().unsqueeze(-1)   # (B, 54, 1)
        in_lead_y = ((st_idx_grid >= frs_col) & (st_idx_grid <= frs_col + 12)).float().unsqueeze(-1)  # (B, 54, 1)
        wx_lead = (pe_f[:, 0] * in_lead_x).sum(dim=1)  # (B, 40)
        wy_lead = (pe_f[:, 1] * in_lead_y).sum(dim=1)  # (B, 40)
        sum_wx_l = wx_lead.sum(dim=1)
        sum_wy_l = wy_lead.sum(dim=1)
        pk_xl = wx_lead.argmax(dim=1, keepdim=True)
        pk_yl = wy_lead.argmax(dim=1, keepdim=True)
        wx_l_pk = wx_lead * ((bar_idx - pk_xl).abs() <= 2).float()
        wy_l_pk = wy_lead * ((bar_idx - pk_yl).abs() <= 2).float()
        sum_wx_l_pk = wx_l_pk.sum(dim=1)
        sum_wy_l_pk = wy_l_pk.sum(dim=1)
        cx_l = (wx_l_pk * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx_l_pk.clamp_min(1.0)
        cy_l = (wy_l_pk * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy_l_pk.clamp_min(1.0)
        use_lead_x = (sum_wx_l >= 0.15 * sum_wx_a) & (sum_wx_l >= 50.0) & (sum_wx_l_pk > 10.0)
        use_lead_y = (sum_wy_l >= 0.15 * sum_wy_a) & (sum_wy_l >= 50.0) & (sum_wy_l_pk > 10.0)
        cal_x = torch.where(use_lead_x, cx_l, cx_a)
        cal_y = torch.where(use_lead_y, cy_l, cy_a)
        cal_z = st_z_t[first_real_st.clamp(0, N_STATIONS_GEN6 - 1)]

        # 3. Per-plane silicon counts (`edep_mip >= 0.45` for routing/anchor, `>= 0.24` for downstream exit gate)
        si_plane_counts = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
        si_sig_cnt = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
        si_ds_cnt = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
        si_dmip_sum = torch.zeros((bsz,), device=device, dtype=torch.float32)

        n_cl_tot = int(cl_plane.shape[0])
        if n_cl_tot > 0:
            pl_i64 = cl_plane.to(device=device, dtype=torch.int64).clamp(0, N_PLANES_GEN6 - 1)
            ev_i64 = cl_ev.to(device=device, dtype=torch.int64).clamp(0, max(bsz - 1, 0))
            flat_ep = ev_i64 * N_PLANES_GEN6 + pl_i64
            si_plane_counts.view(-1).scatter_add_(0, flat_ep, torch.ones_like(pl_i64, dtype=torch.float32))
            e_mip_c = cl_morph_feat[:, 5].float().to(device).clamp_min(0.0)
            sig_mask_c = e_mip_c >= 0.45
            ds_mask_c = e_mip_c >= 0.24
            si_sig_cnt.view(-1).scatter_add_(0, flat_ep, sig_mask_c.float())
            si_ds_cnt.view(-1).scatter_add_(0, flat_ep, ds_mask_c.float())
            si_dmip_sum.scatter_add_(0, ev_i64, (e_mip_c >= 1.65).float())

        n_cl_ev = si_plane_counts.sum(dim=1)
        n_f30_pl = (si_sig_cnt[:, :6] > 0).float().sum(dim=1)
        pl_grid = torch.arange(N_PLANES_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
        first_si_vis = torch.where(
            si_sig_cnt > 0, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)
        ).amin(dim=1)

        # 4. Recovered Front30 / Pure Interm150 / InBore / Exclusive ScintOnly & Decoupled Si Gates
        has_f30_g7 = (
            (first_real_st <= 6)
            & (front_pe >= 100.0)
            & ((n_f30_pl >= 2.0) | ((si_sig_cnt[:, 5] >= 3.0) & (si_sig_cnt[:, 6] >= 2.0)))
        )
        # Gen7.2: tighten Interm150 window to [s_inter-1, s_inter+1] AND require upstream silence
        # (<=2 Front30 hits for k=0; 0 hits on preceding Interm plane 5+k for k=1..5) to eliminate Fortune FP!
        in_inter_win = (first_real_st.unsqueeze(1) >= (s_inter_t.unsqueeze(0) - 1)) & (
            first_real_st.unsqueeze(1) <= (s_inter_t.unsqueeze(0) + 1)
        )
        inter_loc = si_sig_cnt[:, 6:12]
        inter_nxt = si_sig_cnt[:, 7:13]  # planes 7..12 for k=0..5
        inter_hit = (inter_loc >= 2.0) | ((inter_loc >= 1.0) & (inter_nxt >= 2.0))
        up_quiet_k0 = (si_sig_cnt[:, :6].sum(dim=1) <= 2.0).unsqueeze(1)   # (B, 1)
        up_quiet_k15 = si_sig_cnt[:, 6:11] < 0.5                            # (B, 5) planes 6..10 precede 7..11
        up_quiet = torch.cat([up_quiet_k0, up_quiet_k15], dim=1)            # (B, 6)
        matched_inter = in_inter_win & inter_hit & up_quiet                 # (B, 6) planes 6..11
        has_interm_g7 = (
            (~has_f30_g7)
            & (first_real_st >= 10)
            & (first_real_st <= 49)
            & (matched_inter.float().sum(dim=1) > 0.5)
        )
        spec_f = spec_feat_clean.float().to(device)
        has_inbore_g7 = spec_f[:, 0] > 0.5
        has_scintonly_only = (~has_f30_g7) & (~has_interm_g7) & (~has_inbore_g7)

        has_vtx_si_obs = has_f30_g7 | has_interm_g7
        # Gate downstream exit Si on edep_mip >= 0.24 (matches Path 1 threshold; dark-hit resilient)
        has_downstream_si_obs = si_ds_cnt[:, 6:15].sum(dim=1) > 0.5

        # Gen7.3: Shower-core-gated silicon anchor (`dXY(cl, cal_core_xy) <= 10.0 mm`, `>= 2` core clusters
        # on earliest eligible Front30 [0..5] or matched Interm150 [6..11] plane, `edep_mip^2`-weighted),
        # falling back cleanly to `(cal_x, cal_y, cal_z)` to eliminate 59-114 mm upstream dark-hit jumps!
        matched_inter_15 = torch.cat(
            [
                torch.zeros((bsz, 6), dtype=torch.bool, device=device),
                matched_inter,
                torch.zeros((bsz, 3), dtype=torch.bool, device=device),
            ],
            dim=1,
        )  # (B, 15)
        si_core_cnt = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
        if n_cl_tot > 0:
            x_c = px_min + (cl_peak_col.to(device=device, dtype=torch.float32) + 0.5) * float(PITCH_X_MM)
            y_c = py_min + (cl_peak_row.to(device=device, dtype=torch.float32) + 0.5) * float(PITCH_Y_MM)
            dxy_sq_c = (x_c - cal_x[ev_i64]).pow(2) + (y_c - cal_y[ev_i64]).pow(2)
            core_mask_c = sig_mask_c & (dxy_sq_c <= 100.0)  # dXY <= 10.0 mm
            si_core_cnt.view(-1).scatter_add_(0, flat_ep, core_mask_c.float())

        f30_planes_15 = pl_grid < 6
        anch_elig = torch.where(has_interm_g7.unsqueeze(1), matched_inter_15, f30_planes_15) & (si_core_cnt >= 2.0)
        first_si_anch = torch.where(
            anch_elig, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)
        ).amin(dim=1)

        si_w_e1 = torch.zeros((bsz,), device=device, dtype=torch.float32)
        si_wx_e1 = torch.zeros((bsz,), device=device, dtype=torch.float32)
        si_wy_e1 = torch.zeros((bsz,), device=device, dtype=torch.float32)
        if n_cl_tot > 0:
            in_e1 = core_mask_c & (pl_i64 == first_si_anch[ev_i64])
            e_core = e_mip_c.clamp(0.0, 20.0)
            w_e1 = (e_core * e_core + 1e-4) * in_e1.float()
            si_w_e1.scatter_add_(0, ev_i64, w_e1)
            si_wx_e1.scatter_add_(0, ev_i64, w_e1 * x_c)
            si_wy_e1.scatter_add_(0, ev_i64, w_e1 * y_c)

        use_si_anch = has_vtx_si_obs & (si_w_e1 > 1e-3) & (first_si_anch < N_PLANES_GEN6)
        vx = torch.where(use_si_anch, si_wx_e1 / si_w_e1.clamp_min(1e-3), cal_x)
        vy = torch.where(use_si_anch, si_wy_e1 / si_w_e1.clamp_min(1e-3), cal_y)
        vz = torch.where(use_si_anch, pix_z_t[first_si_anch.clamp(0, N_PLANES_GEN6 - 1)], cal_z)

        anchor_aniso_feat: torch.Tensor | None = None
        if gen74_elliptical_anchor:
            # Gen7.4: Strictly fallback-only anisotropic elliptical rescue on Front30 events where primary R=10 mm failed!
            # ((x - cal_x)/10)^2 + ((y - cal_y)/40)^2 <= 1, peak-density +-6 mm Y-band via 32-bin 8mm histogram (ZERO sync!)
            need_rescue = has_f30_g7 & (~use_si_anch)
            use_rescue = torch.zeros((bsz,), dtype=torch.bool, device=device)
            rx = cal_x
            ry = cal_y
            rz = cal_z
            if n_cl_tot > 0:
                ellip_c = (
                    sig_mask_c
                    & (pl_i64 < 6)
                    & (((x_c - cal_x[ev_i64]) / 10.0).pow(2) + ((y_c - cal_y[ev_i64]) / 40.0).pow(2) <= 1.0)
                )
                # 32 bins of 8 mm covering [-140, +116] mm (> full 196 mm pixel sensor Y span)
                y_bin = torch.floor((y_c + 140.0) / 8.0).to(torch.int64).clamp(0, 31)
                flat_eb = ev_i64 * 32 + y_bin
                hist_y = torch.zeros((bsz, 32), device=device, dtype=torch.float32)
                hist_y.view(-1).scatter_add_(0, flat_eb, ellip_c.float())
                win3_y = torch.nn.functional.avg_pool1d(hist_y.unsqueeze(1), kernel_size=3, stride=1, padding=1).squeeze(1) * 3.0
                pk_bin = win3_y.argmax(dim=1)  # (B,)
                y_pk_bin_c = -136.0 + 8.0 * pk_bin.float()
                in_3bin = ellip_c & ((y_bin - pk_bin[ev_i64]).abs() <= 1)
                w3b = in_3bin.float()
                sum_w3b = torch.zeros((bsz,), device=device, dtype=torch.float32)
                sum_wy3b = torch.zeros((bsz,), device=device, dtype=torch.float32)
                sum_w3b.scatter_add_(0, ev_i64, w3b)
                sum_wy3b.scatter_add_(0, ev_i64, w3b * y_c)
                y_pk = torch.where(sum_w3b > 0.5, sum_wy3b / sum_w3b.clamp_min(1.0), y_pk_bin_c)

                band_c = ellip_c & ((y_c - y_pk[ev_i64]).abs() <= 6.0)
                band_pl_cnt = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
                band_pl_cnt.view(-1).scatter_add_(0, flat_ep, band_c.float())
                band_tot_cnt = band_pl_cnt[:, :6].sum(dim=1)
                band_elig_2 = f30_planes_15 & (band_pl_cnt >= 2.0)
                first_band_2 = torch.where(
                    band_elig_2, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)
                ).amin(dim=1)
                band_elig_1 = f30_planes_15 & (band_pl_cnt >= 1.0)
                first_band_1 = torch.where(
                    band_elig_1, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)
                ).amin(dim=1)
                has_same_pl2 = first_band_2 < 6
                res_pl = torch.where(has_same_pl2, first_band_2, first_band_1)
                in_res = torch.where(has_same_pl2[ev_i64], band_c & (pl_i64 == first_band_2[ev_i64]), band_c)
                e_res = e_mip_c.clamp(0.0, 20.0)
                w_res_c = (e_res * e_res + 1e-4) * in_res.float()
                res_w = torch.zeros((bsz,), device=device, dtype=torch.float32)
                res_wx = torch.zeros((bsz,), device=device, dtype=torch.float32)
                res_wy = torch.zeros((bsz,), device=device, dtype=torch.float32)
                res_w.scatter_add_(0, ev_i64, w_res_c)
                res_wx.scatter_add_(0, ev_i64, w_res_c * x_c)
                res_wy.scatter_add_(0, ev_i64, w_res_c * y_c)
                use_rescue = need_rescue & (band_tot_cnt >= 2.0) & (res_w > 1e-3) & (res_pl < 6)
                rx = res_wx / res_w.clamp_min(1e-3)
                ry = res_wy / res_w.clamp_min(1e-3)
                rz = pix_z_t[res_pl.clamp(0, N_PLANES_GEN6 - 1)]

            vx = torch.where(use_rescue, rx, vx)
            vy = torch.where(use_rescue, ry, vy)
            vz = torch.where(use_rescue, rz, vz)
            use_si_final = use_si_anch | use_rescue
            # Pinpoint_G4 geometry (DetectorConstruction.cc:328,396-409): all 12 PinpointBlocks (0..5 and
            # intermediate 12,19,26,33,40,47) are X-only (zero Y-bars), station 54 is empty; only FortuneBlocks have Y.
            has_y_at_frs = (
                (first_real_st >= 6)
                & (first_real_st < N_STATIONS_GEN6)
                & ((first_real_st.unsqueeze(1) == s_inter_t.unsqueeze(0)).sum(dim=1) == 0)
            )
            cal_has_y_at_frs = has_y_at_frs.float()
            sigma_x_est = torch.where(use_si_final, torch.full_like(vx, 2.0), torch.full_like(vx, 5.0))
            sigma_y_est = torch.where(
                use_si_final,
                torch.full_like(vy, 2.5),
                torch.where(has_y_at_frs, torch.full_like(vy, 5.0), torch.full_like(vy, 26.0)),
            )
            anchor_aniso_feat = torch.stack(
                [cal_has_y_at_frs, torch.log1p(sigma_x_est / 10.0), torch.log1p(sigma_y_est / 10.0)],
                dim=-1,
            )

        v_anchor_mm = torch.stack([vx, vy, vz], dim=-1)

        o_route = torch.stack(
            [
                has_f30_g7.float(),
                has_interm_g7.float(),
                has_scintonly_only.float(),
                has_inbore_g7.float(),
                first_real_st.float() / 54.0,
                first_si_vis.float() / 15.0,
                n_f30_pl / 6.0,
                torch.log1p(front_pe) / 12.0,
            ],
            dim=-1,
        )
        regime_obs_id = torch.where(
            has_f30_g7,
            torch.zeros(bsz, device=device, dtype=torch.int64),
            torch.where(
                has_inbore_g7,
                torch.full((bsz,), 3, device=device, dtype=torch.int64),
                torch.where(
                    has_interm_g7,
                    torch.ones(bsz, device=device, dtype=torch.int64),
                    torch.full((bsz,), 2, device=device, dtype=torch.int64),
                ),
            ),
        )

        dmip_frac = si_dmip_sum / n_cl_ev.clamp_min(1.0)
        sim_d = (
            sim_diffusion_um.float().to(device)
            if sim_diffusion_um is not None
            else torch.zeros(bsz, device=device, dtype=torch.float32)
        )
        prov = (
            mc_provenance_id.float().to(device)
            if mc_provenance_id is not None
            else torch.zeros(bsz, device=device, dtype=torch.float32)
        )
        global_feat_clean = torch.stack(
            [
                torch.log1p(n_cl_ev) / 10.0,
                torch.log1p(n_bars) / 8.0,
                torch.log1p(n_sat) / 5.0,
                torch.log1p(pe_sum) / 14.0,
                torch.log1p(front_pe) / 12.0,
                first_real_st.float() / 54.0,
                first_si_vis.float() / 15.0,
                n_f30_pl / 6.0,
                dmip_frac,
                vx / 200.0,
                vy / 200.0,
                (vz + 2350.0) / 700.0,
                (si_plane_counts[:, :6] > 0).float().sum(dim=1) / 6.0,
                (si_plane_counts[:, 6:12] > 0).float().sum(dim=1) / 6.0,
                (si_plane_counts[:, 12:15] > 0).float().sum(dim=1) / 3.0,
                torch.log1p(si_plane_counts[:, :6].sum(dim=1)) / 10.0,
                torch.log1p(si_plane_counts[:, 6:12].sum(dim=1)) / 10.0,
                torch.log1p(si_plane_counts[:, 12:15].sum(dim=1)) / 8.0,
                spec_f[:, 0],
                spec_f[:, 3],
                spec_f[:, 4],
                sim_d / 5.0,
                prov,
            ],
            dim=-1,
        )

    ret_ar: dict[str, torch.Tensor] = {
        "first_real_st": first_real_st,
        "v_anchor_mm": v_anchor_mm,
        "o_route": o_route,
        "regime_obs_id": regime_obs_id,
        "has_si_obs": has_vtx_si_obs,
        "has_vtx_si_obs": has_vtx_si_obs,
        "has_downstream_si_obs": has_downstream_si_obs,
        "global_feat_clean": global_feat_clean,
    }
    if anchor_aniso_feat is not None:
        ret_ar["anchor_aniso_feat"] = anchor_aniso_feat
    return ret_ar


def derive_cl_raw_ptr(n_pix_peaks_or_morph: torch.Tensor) -> torch.Tensor:
    """Derive batch-local `cl_raw_ptr (N_tot_cl + 1,) int64` on the fly via
    `cumsum(where(n_pix >= 2, n_pix, 0))` — ZERO `cl_raw_ptr` stored on disk!

    Accepts either:
      - `cl_n_pix_peaks (N_tot_cl,)` uint8/int/float packed `[5b n_pix | 3b n_peaks]`, OR
      - `cl_morph_feat (N_tot_cl, 8)` where column `7` stores `n_pix_peaks`.
    """
    if n_pix_peaks_or_morph.ndim == 2:
        packed = torch.round(n_pix_peaks_or_morph[:, 7]).to(torch.int64)
    else:
        packed = n_pix_peaks_or_morph.to(torch.int64)
    n_pix = packed & 0x1F
    counts = torch.where(n_pix >= 2, n_pix, torch.zeros_like(n_pix))
    ptr = torch.zeros(counts.shape[0] + 1, device=counts.device, dtype=torch.int64)
    if counts.numel() > 0:
        torch.cumsum(counts, dim=0, out=ptr[1:])
    return ptr


def decode_bar_view_idx(
    bar_view_idx: torch.Tensor,
    *,
    encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode `bar_view_idx` into `(view [0..1], bar_idx [0..39])` int64 tensors."""
    vi = bar_view_idx.to(torch.int64)
    if encoding == "linear40":
        view = torch.div(vi, N_BARS_GEN6, rounding_mode="floor").clamp(0, 1)
        b_idx = (vi % N_BARS_GEN6).clamp(0, N_BARS_GEN6 - 1)
    elif encoding == "bit6":
        view = ((vi >> 6) & 1).clamp(0, 1)
        b_idx = (vi & 0x3F).clamp(0, N_BARS_GEN6 - 1)
    else:
        raise ValueError(f"Unknown bar_view_idx encoding {encoding!r}")
    return view, b_idx


def scatter_bar_csr_to_pe_valid_3d(
    bar_pe_sat: torch.Tensor,
    bar_station: torch.Tensor,
    bar_view_idx: torch.Tensor,
    bar_cu_seqlens: torch.Tensor,
    *,
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor]:
    """GPU-native vectorized CSR-to-dense scatter unpacking compact 1D calorimeter bars
    into `(scint_pe_grid, scint_valid_grid)` of shape `(B, 2, 54, 40)` without allocating
    or scattering the unused `scint_time_grid` (`17.3 KB/evt` savings).

    Uses `scatter_add_` on zero-initialized `pe_grid` (bit-exact with `scatter_` for unique
    bar indices per event) and explicit `output_size=n_bars` (zero host syncs).
    """
    device = bar_pe_sat.device
    bsz = int(bar_cu_seqlens.shape[0]) - 1
    pe_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.float32)
    val_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.bool)

    n_bars = int(bar_pe_sat.shape[0])
    if n_bars == 0 or bsz == 0:
        return pe_grid, val_grid

    cu = bar_cu_seqlens.to(device=device, dtype=torch.int64)
    counts = (cu[1:] - cu[:-1]).clamp_min(0)
    ev_idx = torch.repeat_interleave(
        torch.arange(bsz, device=device, dtype=torch.int64), counts, output_size=n_bars
    )
    st_idx = bar_station.to(device=device, dtype=torch.int64).clamp(0, N_STATIONS_GEN6 - 1)
    vw_idx, bi_idx = decode_bar_view_idx(bar_view_idx.to(device=device), encoding=view_idx_encoding)

    flat_idx = ((ev_idx * N_VIEWS_GEN6 + vw_idx) * N_STATIONS_GEN6 + st_idx) * N_BARS_GEN6 + bi_idx
    pe_grid.view(-1).scatter_add_(0, flat_idx, bar_pe_sat.to(torch.float32))
    val_grid.view(-1).index_fill_(0, flat_idx, True)
    return pe_grid, val_grid


def scatter_bar_csr_to_dense_3d(
    bar_pe_sat: torch.Tensor,
    bar_time_ns: torch.Tensor,
    bar_station: torch.Tensor,
    bar_view_idx: torch.Tensor,
    bar_cu_seqlens: torch.Tensor,
    *,
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-native vectorized CSR-to-dense scatter unpacking compact 1D calorimeter bars
    into `(scint_pe_grid, scint_time_grid, scint_valid_grid)` of shape `(B, 2, 54, 40)`.

    Zero Python loops, zero `.item()` / `.any()` host syncs!
    """
    device = bar_pe_sat.device
    bsz = int(bar_cu_seqlens.shape[0]) - 1
    pe_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.float32)
    tm_grid = torch.full((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), -1.0, device=device, dtype=torch.float32)
    val_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.bool)

    n_bars = int(bar_pe_sat.shape[0])
    if n_bars == 0 or bsz == 0:
        return pe_grid, tm_grid, val_grid

    cu = bar_cu_seqlens.to(device=device, dtype=torch.int64)
    counts = (cu[1:] - cu[:-1]).clamp_min(0)
    ev_idx = torch.repeat_interleave(
        torch.arange(bsz, device=device, dtype=torch.int64), counts, output_size=n_bars
    )
    st_idx = bar_station.to(device=device, dtype=torch.int64).clamp(0, N_STATIONS_GEN6 - 1)
    vw_idx, bi_idx = decode_bar_view_idx(bar_view_idx.to(device=device), encoding=view_idx_encoding)

    flat_idx = ((ev_idx * N_VIEWS_GEN6 + vw_idx) * N_STATIONS_GEN6 + st_idx) * N_BARS_GEN6 + bi_idx
    pe_grid.view(-1).scatter_add_(0, flat_idx, bar_pe_sat.to(torch.float32))
    tm_grid.view(-1).scatter_(0, flat_idx, bar_time_ns.to(torch.float32))
    val_grid.view(-1).index_fill_(0, flat_idx, True)
    return pe_grid, tm_grid, val_grid


def _build_global_feat_clean_np(
    n_cl: int,
    n_bars: int,
    n_sat: int,
    pe_sum: float,
    front_pe_sum: float,
    first_scint_st: int,
    first_si_pl: int,
    n_coinc_pl: int,
    pix_double_mip_frac: float,
    v_anchor_mm: np.ndarray,
    spec_feat_10: np.ndarray,
    plane_counts: np.ndarray,
    sim_diff_um: float,
    prov_id: int,
) -> np.ndarray:
    """Build clean 23-dim global pure-observable summary (ZERO dead-zero columns)."""
    feat = np.zeros(23, dtype=np.float32)
    feat[0] = np.log1p(max(0.0, float(n_cl))) / 10.0
    feat[1] = np.log1p(max(0.0, float(n_bars))) / 8.0
    feat[2] = np.log1p(max(0.0, float(n_sat))) / 5.0
    feat[3] = np.log1p(max(0.0, float(pe_sum))) / 14.0
    feat[4] = np.log1p(max(0.0, float(front_pe_sum))) / 12.0
    feat[5] = float(first_scint_st) / 54.0
    feat[6] = float(first_si_pl) / 15.0
    feat[7] = float(n_coinc_pl) / 6.0
    feat[8] = float(pix_double_mip_frac)
    feat[9] = float(v_anchor_mm[0]) / 200.0
    feat[10] = float(v_anchor_mm[1]) / 200.0
    feat[11] = (float(v_anchor_mm[2]) + 2350.0) / 700.0
    feat[12] = float(np.sum(plane_counts[:6] > 0)) / 6.0
    feat[13] = float(np.sum(plane_counts[6:12] > 0)) / 6.0
    feat[14] = float(np.sum(plane_counts[12:15] > 0)) / 3.0
    feat[15] = np.log1p(float(np.sum(plane_counts[:6]))) / 10.0
    feat[16] = np.log1p(float(np.sum(plane_counts[6:12]))) / 10.0
    feat[17] = np.log1p(float(np.sum(plane_counts[12:15]))) / 8.0
    feat[18] = float(spec_feat_10[0])  # has_inbore_track
    feat[19] = float(spec_feat_10[3])  # log1p(p_mu) / 8
    feat[20] = float(spec_feat_10[4])  # q_over_p
    feat[21] = float(sim_diff_um) / 5.0
    feat[22] = float(prov_id)
    return feat


class _MmapShardHandle:
    """Zero-copy `numpy.memmap` handle for a single Gen6 R3 `mmap_dir` shard."""

    def __init__(
        self,
        shard_dir: Path | None,
        *,
        in_memory_dict: Mapping[str, np.ndarray] | None = None,
        is_pure_ssl: bool = False,
        include_truth: bool = False,
        authorize_gen6_holdout_r12: bool = False,
        freeze_manifest_path: Path | None = None,
    ) -> None:
        self.is_pure_ssl = bool(is_pure_ssl)
        self.include_truth = bool(include_truth) and (not self.is_pure_ssl)
        self.arrays: dict[str, np.ndarray] = {}
        self.shard_dir = shard_dir
        self.bar_view_idx_encoding: Literal["linear40", "bit6"] = "linear40"
        self.bar_pe_is_saturated: bool = True
        self.pix_enc_applied_e: float = 10.0

        if in_memory_dict is not None:
            raw_keys = set(in_memory_dict.keys())
            for bad in FORBIDDEN_ON_DISK_R3_KEYS:
                if bad in raw_keys:
                    raise ValueError(f"Forbidden on-disk R3 key present: {bad}")
            if "r_mod20" in in_memory_dict:
                r_vals = np.asarray(in_memory_dict["r_mod20"], dtype=np.int64)
                if np.any(r_vals == 14):
                    self.is_pure_ssl = True
                    self.include_truth = False
                if np.any(r_vals == 12):
                    assert_holdout_legacy_tune_excluded(
                        12,
                        is_legacy_tune_screen=in_memory_dict.get("is_legacy_tune_screen"),
                    )
                if np.any(r_vals == 13):
                    assert_holdout_legacy_tune_excluded(
                        13,
                        is_legacy_tune6k=in_memory_dict.get("is_legacy_tune6k"),
                    )
            if self.is_pure_ssl:
                assert_pure_ssl_zero_truth(raw_keys)
            for k, v in in_memory_dict.items():
                if (not self.include_truth) and is_forbidden_truth_key(k):
                    continue
                self.arrays[k] = np.asarray(v)
        else:
            assert shard_dir is not None
            checked_dir = assert_gen6_unsealed_path(
                shard_dir,
                authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                freeze_manifest_path=freeze_manifest_path,
            )
            dir_low = checked_dir.name.lower()
            if dir_low in ("r14", "r014", "pure_ssl") or "pure_ssl" in dir_low:
                self.is_pure_ssl = True
                self.include_truth = False
            manifest_r_mod: int | None = None
            manifest_path = checked_dir / "manifest.json"
            if manifest_path.is_file():
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                if meta.get("is_pure_ssl", False) or meta.get("r_mod20") == 14:
                    self.is_pure_ssl = True
                    self.include_truth = False
                if meta.get("r_mod20") is not None:
                    manifest_r_mod = int(meta["r_mod20"])
                enc_meta = str(meta.get("bar_view_idx_encoding", "linear40"))
                self.bar_view_idx_encoding = "bit6" if enc_meta == "bit6" else "linear40"
                self.bar_pe_is_saturated = bool(meta.get("bar_pe_is_saturated", True))
                self.pix_enc_applied_e = float(meta.get("pix_enc_applied_e", 10.0))

            npy_files = sorted(checked_dir.glob("*.npy"))
            key_names = [p.stem for p in npy_files]
            for bad in FORBIDDEN_ON_DISK_R3_KEYS:
                if bad in key_names:
                    raise ValueError(f"Forbidden on-disk R3 file '{bad}.npy' found in {checked_dir}")

            # Infer r_mod20 directly from r_mod20.npy even if manifest.json is missing!
            rmod_p = checked_dir / "r_mod20.npy"
            detected_moduli: set[int] = set()
            if manifest_r_mod is not None:
                detected_moduli.add(manifest_r_mod)
            if rmod_p.is_file():
                rmod_arr = np.load(rmod_p, mmap_mode="r", allow_pickle=False)
                if rmod_arr.size > 0:
                    detected_moduli.update(int(x) for x in np.unique(rmod_arr).tolist())
            if 14 in detected_moduli:
                self.is_pure_ssl = True
                self.include_truth = False
            if 12 in detected_moduli or dir_low in ("r12", "r012"):
                t2k_p = checked_dir / "is_legacy_tune_screen.npy"
                t2k_arr = np.load(t2k_p, mmap_mode="r", allow_pickle=False) if t2k_p.is_file() else None
                assert_holdout_legacy_tune_excluded(12, is_legacy_tune_screen=t2k_arr)
            if 13 in detected_moduli or dir_low in ("r13", "r013"):
                t6k_p = checked_dir / "is_legacy_tune6k.npy"
                t6k_arr = np.load(t6k_p, mmap_mode="r", allow_pickle=False) if t6k_p.is_file() else None
                assert_holdout_legacy_tune_excluded(13, is_legacy_tune6k=t6k_arr)

            if self.is_pure_ssl:
                assert_pure_ssl_zero_truth(key_names)
            for p in npy_files:
                k = p.stem
                if (not self.include_truth) and is_forbidden_truth_key(k):
                    continue
                self.arrays[k] = np.load(p, mmap_mode="r", allow_pickle=False)

        if "batch_cl_ptr" in self.arrays:
            self.n_events = int(len(self.arrays["batch_cl_ptr"]) - 1)
        elif "bar_indptr" in self.arrays:
            self.n_events = int(len(self.arrays["bar_indptr"]) - 1)
        elif "o_route" in self.arrays:
            self.n_events = int(len(self.arrays["o_route"]))
        else:
            raise ValueError("R3 shard missing event-count anchor array (`batch_cl_ptr` / `bar_indptr` / `o_route`).")

        # Validate optional precomputed `spec_feat_clean.npy` & `global_feat_clean.npy` (read-only; NEVER mutates disk)
        _sf = self.arrays.get("spec_feat_clean")
        self.has_precomputed_spec_feat: bool = (
            _sf is not None and _sf.ndim == 2 and tuple(_sf.shape) == (self.n_events, 10)
        )
        _gf = self.arrays.get("global_feat_clean")
        self.has_precomputed_global_feat: bool = (
            _gf is not None and _gf.ndim == 2 and tuple(_gf.shape) == (self.n_events, 23)
        )


class Gen6MmapR3Dataset(Dataset):
    """Zero-truncation, zero-copy `numpy.memmap` R3 Dual-Table Dataset for Pinpoint-Gen6.

    Hard guarantees:
      - **0.00% cluster truncation** across all 15 silicon planes (`0..14`) up to `35,000+` clusters/event.
      - Never expects or reads `cl_raw_ptr` on disk; derives it per batch via `derive_cl_raw_ptr`.
      - Enforces `Gen6SealAuditGuard` on all shard paths and `truth_columns_count == 0` on `r == 14`.
      - Separates `obs_item` (strictly pure-observable `Gen6ObservableBatch` keys) from `train_meta`.
    """

    def __init__(
        self,
        shard_dirs: str | Path | Sequence[str | Path] | None = None,
        *,
        in_memory_shards: Sequence[Mapping[str, np.ndarray]] | None = None,
        include_truth: bool = False,
        is_pure_ssl: bool = False,
        view_idx_encoding: Literal["linear40", "bit6"] | None = None,
        authorize_gen6_holdout_r12: bool = False,
        freeze_manifest_path: str | Path | None = None,
        gen7_anchor_routing: bool = False,
        gen7_spec_mode: Literal["legacy_32", "stratified_96_multitrk"] = "legacy_32",
        gen74_elliptical_anchor: bool = False,
    ) -> None:
        self.include_truth = bool(include_truth) and (not is_pure_ssl)
        self.is_pure_ssl = bool(is_pure_ssl)
        self.view_idx_encoding = view_idx_encoding
        self.gen7_anchor_routing = bool(gen7_anchor_routing)
        self.gen7_spec_mode = str(gen7_spec_mode)
        self.gen74_elliptical_anchor = bool(gen74_elliptical_anchor)
        self._shards: list[_MmapShardHandle] = []
        self._cum_offsets: list[int] = [0]
        self.truncation_count: int = 0

        if in_memory_shards is not None:
            for d in in_memory_shards:
                h = _MmapShardHandle(
                    None,
                    in_memory_dict=d,
                    is_pure_ssl=self.is_pure_ssl,
                    include_truth=self.include_truth,
                )
                self._shards.append(h)
                self._cum_offsets.append(self._cum_offsets[-1] + h.n_events)
        elif shard_dirs is not None:
            if isinstance(shard_dirs, (str, Path)):
                shard_list: list[str | Path] = [shard_dirs]
            else:
                shard_list = list(shard_dirs)
            fm_path = Path(freeze_manifest_path) if freeze_manifest_path is not None else None
            with Gen6SealAuditGuard(
                authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                freeze_manifest_path=fm_path,
            ):
                for sd in shard_list:
                    h = _MmapShardHandle(
                        Path(sd),
                        is_pure_ssl=self.is_pure_ssl,
                        include_truth=self.include_truth,
                        authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                        freeze_manifest_path=fm_path,
                    )
                    self._shards.append(h)
                    self._cum_offsets.append(self._cum_offsets[-1] + h.n_events)
        else:
            raise ValueError("Either `shard_dirs` or `in_memory_shards` must be provided.")

        self._cum_arr = np.asarray(self._cum_offsets, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._cum_offsets[-1])

    def _locate(self, index: int) -> tuple[_MmapShardHandle, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Event index {index} out of range [0, {len(self)})")
        shard_i = int(np.searchsorted(self._cum_arr, index, side="right")) - 1
        local_i = int(index - self._cum_offsets[shard_i])
        return self._shards[shard_i], local_i

    def __getitem__(self, index: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        shard, i = self._locate(index)
        arrs = shard.arrays

        # 1. Lossless R3 silicon clusters (UNCAPPED: 0.00% truncation up to 35,000+ clusters!)
        if "batch_cl_ptr" in arrs:
            c0 = int(arrs["batch_cl_ptr"][i])
            c1 = int(arrs["batch_cl_ptr"][i + 1])
            if "r3_clusters_14b" in arrs:
                cl_plane, cl_peak_col, cl_peak_row, cl_morph = unpack_r3_clusters_14b(
                    arrs["r3_clusters_14b"][c0:c1]
                )
            else:
                cl_plane = np.asarray(arrs["cl_plane"][c0:c1], dtype=np.uint8)
                cl_peak_col = np.asarray(arrs["cl_peak_col"][c0:c1], dtype=np.uint16)
                cl_peak_row = np.asarray(arrs["cl_peak_row"][c0:c1], dtype=np.uint16)
                cl_morph = np.asarray(arrs["cl_morph_feat"][c0:c1], dtype=np.float32)
        else:
            cl_plane = np.empty(0, dtype=np.uint8)
            cl_peak_col = np.empty(0, dtype=np.uint16)
            cl_peak_row = np.empty(0, dtype=np.uint16)
            cl_morph = np.empty((0, 8), dtype=np.float32)

        # Raw subpixels for n_pix >= 2 clusters via event-level ev_raw_ptr
        if "ev_raw_ptr" in arrs and "raw_subpix_rcq" in arrs:
            r0 = int(arrs["ev_raw_ptr"][i])
            r1 = int(arrs["ev_raw_ptr"][i + 1])
            sp_slice = arrs["raw_subpix_rcq"][r0:r1]
            if sp_slice.dtype == R3_SUBPIX_DTYPE:
                raw_subpix = np.stack(
                    [
                        sp_slice["dcol"].astype(np.float32),
                        sp_slice["drow"].astype(np.float32),
                        sp_slice["q_mip"].astype(np.float32),
                    ],
                    axis=1,
                ) if len(sp_slice) > 0 else np.empty((0, 3), dtype=np.float32)
            else:
                raw_subpix = np.asarray(sp_slice, dtype=np.float32).reshape(-1, 3)
        else:
            raw_subpix = np.empty((0, 3), dtype=np.float32)

        # 2. Compact 1D calorimeter CSR bars (always normalize to canonical linear40 on read!)
        eff_enc = self.view_idx_encoding if self.view_idx_encoding is not None else shard.bar_view_idx_encoding
        if "bar_indptr" in arrs:
            b0 = int(arrs["bar_indptr"][i])
            b1 = int(arrs["bar_indptr"][i + 1])
            bar_st = np.asarray(arrs["bar_station"][b0:b1], dtype=np.uint8)
            raw_vi = np.asarray(arrs["bar_view_idx"][b0:b1], dtype=np.uint8)
            if eff_enc == "bit6":
                vw = (raw_vi >> 6) & 1
                bi = raw_vi & 0x3F
                bar_vi = (vw * N_BARS_GEN6 + bi).astype(np.uint8)
            else:
                bar_vi = raw_vi
            bar_pe = np.asarray(arrs["bar_pe_sat"][b0:b1], dtype=np.float32)
            bar_tm = np.asarray(arrs["bar_time_ns"][b0:b1], dtype=np.float32)
        else:
            b0, b1 = 0, 0
            bar_st = np.empty(0, dtype=np.uint8)
            bar_vi = np.empty(0, dtype=np.uint8)
            bar_pe = np.empty(0, dtype=np.float32)
            bar_tm = np.empty(0, dtype=np.float32)

        # 3. Spectrometer hits padded cleanly to 32 slots (legacy) or 96 = 3x32 per-station stratified (Gen7)
        use_g7_spec = self.gen7_spec_mode == "stratified_96_multitrk"
        if use_g7_spec:
            if "spec_indptr" in arrs:
                s0 = int(arrs["spec_indptr"][i])
                s1 = int(arrs["spec_indptr"][i + 1])
                spec_xy, spec_st, spec_val = _pack_spec_hits_stratified_96_np(
                    arrs["spec_station"][s0:s1],
                    arrs["spec_x_mm"][s0:s1],
                    arrs["spec_y_mm"][s0:s1],
                )
            elif "spec_xy_mm" in arrs:
                raw_xy = np.asarray(arrs["spec_xy_mm"][i], dtype=np.float32)
                raw_st = np.asarray(arrs["spec_station"][i], dtype=np.uint8)
                raw_val = np.asarray(arrs["spec_valid"][i], dtype=np.bool_)
                spec_xy, spec_st, spec_val = _pack_spec_hits_stratified_96_np(
                    raw_st[raw_val], raw_xy[raw_val, 0], raw_xy[raw_val, 1]
                )
            else:
                spec_xy = np.zeros((N_SPEC_SLOTS_G7, 2), dtype=np.float32)
                spec_st = np.repeat(np.arange(3, dtype=np.uint8), N_SPEC_PER_STATION_G7)
                spec_val = np.zeros((N_SPEC_SLOTS_G7,), dtype=np.bool_)
            spec_feat = recompute_spec_feat_clean_3d_g7(
                torch.from_numpy(spec_xy).unsqueeze(0),
                torch.from_numpy(spec_st).unsqueeze(0),
                torch.from_numpy(spec_val).unsqueeze(0),
            )[0].numpy()
        else:
            spec_xy = np.zeros((N_SPEC_SLOTS_MAX, 2), dtype=np.float32)
            spec_st = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.uint8)
            spec_val = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.bool_)
            if "spec_indptr" in arrs:
                s0 = int(arrs["spec_indptr"][i])
                s1 = int(arrs["spec_indptr"][i + 1])
                n_s = min(s1 - s0, N_SPEC_SLOTS_MAX)
                if n_s > 0:
                    spec_st[:n_s] = np.asarray(arrs["spec_station"][s0 : s0 + n_s], dtype=np.uint8)
                    spec_xy[:n_s, 0] = np.asarray(arrs["spec_x_mm"][s0 : s0 + n_s], dtype=np.float32)
                    spec_xy[:n_s, 1] = np.asarray(arrs["spec_y_mm"][s0 : s0 + n_s], dtype=np.float32)
                    spec_val[:n_s] = True
            elif "spec_xy_mm" in arrs:
                spec_xy = np.asarray(arrs["spec_xy_mm"][i], dtype=np.float32)
                spec_st = np.asarray(arrs["spec_station"][i], dtype=np.uint8)
                spec_val = np.asarray(arrs["spec_valid"][i], dtype=np.bool_)

            if shard.has_precomputed_spec_feat:
                spec_feat = np.asarray(arrs["spec_feat_clean"][i], dtype=np.float32)
            else:
                spec_feat = recompute_spec_feat_clean_3d(
                    torch.from_numpy(spec_xy).unsqueeze(0),
                    torch.from_numpy(spec_st).unsqueeze(0),
                    torch.from_numpy(spec_val).unsqueeze(0),
                )[0].numpy()

        # 4. Event-level pure observables
        if "o_route" in arrs:
            o_route = np.asarray(arrs["o_route"][i], dtype=np.float32)
        else:
            o_route = np.zeros(8, dtype=np.float32)
        regime_obs_id = int(arrs["regime_obs_id"][i]) if "regime_obs_id" in arrs else 2
        has_si_obs = bool(len(cl_plane) > 0 and (regime_obs_id in (0, 1) or bool(o_route[0] > 0.5 or o_route[1] > 0.5)))
        if "has_si_obs" in arrs:
            has_si_obs = bool(arrs["has_si_obs"][i])

        if "v_anchor_mm" in arrs:
            v_anchor = np.asarray(arrs["v_anchor_mm"][i], dtype=np.float32)
        else:
            ax = float(arrs["cal_start_x_mm"][i]) if "cal_start_x_mm" in arrs else 77.0
            ay = float(arrs["cal_start_y_mm"][i]) if "cal_start_y_mm" in arrs else -12.0
            az = float(arrs["cal_start_z_mm"][i]) if "cal_start_z_mm" in arrs else float(_STATION_Z_MM_NP[0])
            v_anchor = np.array([ax, ay, az], dtype=np.float32)

        sim_diff = float(arrs["sim_diffusion_um"][i]) if "sim_diffusion_um" in arrs else 0.0
        prov_id = int(arrs["mc_provenance_id"][i]) if "mc_provenance_id" in arrs else (1 if sim_diff > 0.0 else 0)

        if shard.has_precomputed_global_feat:
            global_feat = np.asarray(arrs["global_feat_clean"][i], dtype=np.float32)
            if self.gen7_spec_mode == "stratified_96_multitrk":
                global_feat = global_feat.copy()
                global_feat[18] = spec_feat[0]
                global_feat[19] = spec_feat[3]
                global_feat[20] = spec_feat[4]
        else:
            plane_counts = np.bincount(cl_plane.astype(np.int64), minlength=N_PLANES_GEN6) if len(cl_plane) > 0 else np.zeros(N_PLANES_GEN6, dtype=np.int64)
            n_sat = int(np.sum(bar_pe >= SIPM_SAT_FLAG_PE)) if len(bar_pe) > 0 else 0
            pe_sum = float(np.sum(bar_pe)) if len(bar_pe) > 0 else 0.0
            f_pe = float(np.sum(bar_pe[bar_st <= 5])) if len(bar_pe) > 0 else 0.0
            first_st = int(arrs["first_scint_station"][i]) if "first_scint_station" in arrs else (int(bar_st.min()) if len(bar_st) > 0 else 54)
            first_pl = int(arrs["first_si_plane"][i]) if "first_si_plane" in arrs else (int(cl_plane.min()) if len(cl_plane) > 0 else 15)
            n_coinc = int(arrs["n_coinc_front_si_planes"][i]) if "n_coinc_front_si_planes" in arrs else int(np.sum(plane_counts[:6] > 0))
            dmip_frac = float(np.mean(cl_morph[:, 5] >= 1.65)) if len(cl_morph) > 0 else 0.0
            global_feat = _build_global_feat_clean_np(
                len(cl_plane), len(bar_pe), n_sat, pe_sum, f_pe,
                first_st, first_pl, n_coinc, dmip_frac, v_anchor,
                spec_feat, plane_counts, sim_diff, prov_id,
            )

        if self.gen7_anchor_routing:
            pe_g1, val_g1 = scatter_bar_csr_to_pe_valid_3d(
                _np_to_tensor(bar_pe, torch.float32),
                _np_to_tensor(bar_st, torch.uint8),
                _np_to_tensor(bar_vi, torch.uint8),
                torch.tensor([0, len(bar_pe)], dtype=torch.int32),
                view_idx_encoding="linear40",
            )
            g7_ar = compute_gen7_anchor_and_routing(
                pe_g1,
                val_g1,
                _np_to_tensor(cl_plane, torch.uint8),
                _np_to_tensor(cl_peak_col, torch.uint16),
                _np_to_tensor(cl_peak_row, torch.uint16),
                _np_to_tensor(cl_morph, torch.float32),
                torch.zeros((len(cl_plane),), dtype=torch.int64),
                _np_to_tensor(spec_feat, torch.float32).unsqueeze(0),
                sim_diffusion_um=torch.tensor([sim_diff], dtype=torch.float32),
                mc_provenance_id=torch.tensor([prov_id], dtype=torch.uint8),
                gen74_elliptical_anchor=self.gen74_elliptical_anchor,
            )
            o_route = g7_ar["o_route"][0].numpy()
            v_anchor = g7_ar["v_anchor_mm"][0].numpy()
            regime_obs_id = int(g7_ar["regime_obs_id"][0].item())
            has_si_obs = bool(g7_ar["has_vtx_si_obs"][0].item())
            has_vtx_si_obs_1 = has_si_obs
            has_downstream_si_obs_1 = bool(g7_ar["has_downstream_si_obs"][0].item())
            first_real_st_1 = int(g7_ar["first_real_st"][0].item())
            anchor_aniso_1 = g7_ar["anchor_aniso_feat"][0].numpy() if "anchor_aniso_feat" in g7_ar else None
            global_feat = g7_ar["global_feat_clean"][0].numpy()
        else:
            has_vtx_si_obs_1 = None
            has_downstream_si_obs_1 = None
            first_real_st_1 = None
            anchor_aniso_1 = None

        obs_item: dict[str, np.ndarray] = {
            "bar_pe_sat": bar_pe,
            "bar_time_ns": bar_tm,
            "bar_station": bar_st,
            "bar_view_idx": bar_vi,
            "cl_plane": cl_plane,
            "cl_peak_col": cl_peak_col,
            "cl_peak_row": cl_peak_row,
            "cl_morph_feat": cl_morph,
            "raw_subpix_rcq": raw_subpix,
            "sim_diffusion_um": np.float32(sim_diff),
            "spec_xy_mm": spec_xy,
            "spec_station": spec_st,
            "spec_valid": spec_val,
            "spec_feat_clean": spec_feat,
            "global_feat_clean": global_feat,
            "o_route": o_route,
            "v_anchor_mm": v_anchor,
            "regime_obs_id": np.int64(regime_obs_id),
            "has_si_obs": np.bool_(has_si_obs),
            "mc_provenance_id": np.uint8(prov_id),
            "bar_pe_is_saturated": np.bool_(shard.bar_pe_is_saturated),
            "pix_enc_applied_e": np.float32(shard.pix_enc_applied_e),
        }
        if self.gen7_anchor_routing:
            obs_item["has_vtx_si_obs"] = np.bool_(has_vtx_si_obs_1)
            obs_item["has_downstream_si_obs"] = np.bool_(has_downstream_si_obs_1)
            obs_item["first_real_st"] = np.int64(first_real_st_1)
            if anchor_aniso_1 is not None:
                obs_item["anchor_aniso_feat"] = anchor_aniso_1

        train_meta: dict[str, Any] = {"is_labeled_mc": not shard.is_pure_ssl}
        if shard.include_truth:
            train_meta["regime_obs_id"] = np.int64(regime_obs_id)
            train_meta["has_front30_obs"] = np.bool_(
                bool(arrs["has_front30_obs"][i])
                if ((not self.gen7_anchor_routing) and ("has_front30_obs" in arrs))
                else (regime_obs_id == 0)
            )
            train_meta["mc_provenance_id"] = np.uint8(prov_id)
            for tk in (
                "label_4", "label_7", "bg_proc_id", "tau_branch", "tau_branch_valid",
                "charm_flag", "is_w184", "region_true_id", "has_true_sv", "true_sv_valid",
                "has_semilep_charm_nu", "true_n_pi0", "true_pt_miss_gev",
                "sig44_label", "vertex_xyz_mm", "true_pv_xyz_mm", "true_sv_xyz_mm",
                "true_e_vis_gev", "true_e_had_gev", "true_e_lep_gev", "true_p_vis_gev",
                "true_nomad_cos_philH", "init_e_gev", "tau_decay_L3d_mm",
                "ht_weight", "rn_log_u7", "pos_idx",
            ):
                if tk in arrs:
                    train_meta[tk] = np.asarray(arrs[tk][i])
            if "sig44_label" in train_meta:
                s44 = int(np.asarray(train_meta["sig44_label"]).item())
                train_meta["sig44_label"] = np.int64(-1 if (s44 == 255 or s44 < 0 or s44 >= 44) else s44)
            if "label_4" in train_meta and "y4" not in train_meta:
                train_meta["y4"] = train_meta["label_4"]
            if "true_pv_xyz_mm" not in train_meta and "vertex_xyz_mm" in train_meta:
                train_meta["true_pv_xyz_mm"] = train_meta["vertex_xyz_mm"]
            elif "vertex_xyz_mm" not in train_meta and "true_pv_xyz_mm" in train_meta:
                train_meta["vertex_xyz_mm"] = train_meta["true_pv_xyz_mm"]
            if "true_sv_valid" not in train_meta and "has_true_sv" in train_meta:
                train_meta["true_sv_valid"] = np.bool_(bool(train_meta["has_true_sv"]))
            if "bar_indptr" in arrs and "bar_true_edep_mev" in arrs:
                train_meta["bar_true_edep_mev"] = np.asarray(arrs["bar_true_edep_mev"][b0:b1], dtype=np.float32)
            if "batch_cl_ptr" in arrs:
                c0 = int(arrs["batch_cl_ptr"][i])
                c1 = int(arrs["batch_cl_ptr"][i + 1])
                for ck in ("pix_origin", "pix_dom_tid", "pix_parent_tid", "pix_dom_pdg"):
                    if ck in arrs:
                        train_meta[ck] = np.asarray(arrs[ck][c0:c1])
                if "pix_dom_pdg" not in train_meta and "pix_parent_pdg" in arrs:
                    train_meta["pix_dom_pdg"] = np.asarray(arrs["pix_parent_pdg"][c0:c1], dtype=np.int32)
        return obs_item, train_meta

    def __getitems__(self, indices: Sequence[int]) -> _PrecollatedGen6Batch:
        """Vectorized batch gatherer bypassing per-event 56-key dict construction, per-event
        `r3_clusters_14b` unpacking, per-event `recompute_spec_feat_clean_3d`, and per-event
        `_to_writable_tensor` copies. Mathematically identical to `[self[i] for i in indices]`
        followed by `collate_gen6_r3_varlen(..., scatter_cal_grid=False)`.
        """
        n_tot = len(self)
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.shape[0])
        if bsz == 0:
            raise ValueError("Cannot gather empty index batch.")
        idx_arr = np.where(idx_arr < 0, idx_arr + n_tot, idx_arr)
        if bool(np.any((idx_arr < 0) | (idx_arr >= n_tot))):
            raise IndexError(f"Batch index out of range [0, {n_tot})")

        shard_ids = np.searchsorted(self._cum_arr, idx_arr, side="right") - 1
        local_ids = idx_arr - self._cum_arr[shard_ids]
        uniq_shards = np.unique(shard_ids)
        single_shard = int(uniq_shards.shape[0]) == 1

        shards = self._shards
        # Per-shard (pos_idx, loc_idx) index groups for O(n_shards) vectorized event gathers
        shard_groups: list[tuple[int, np.ndarray | None, np.ndarray]] = []
        if single_shard:
            s0_id = int(uniq_shards[0])
            shard_groups.append((s0_id, None, local_ids))
        else:
            for s_id_np in uniq_shards:
                s_id = int(s_id_np)
                pos = np.nonzero(shard_ids == s_id)[0]
                shard_groups.append((s_id, pos, local_ids[pos]))

        # ------------------------------------------------------------------
        # 1. Lossless R3 Silicon Clusters (ONE vectorized unpack per batch!)
        # ------------------------------------------------------------------
        cl_ptr_np = np.zeros(bsz + 1, dtype=np.int64)
        ev_raw_ptr_np = np.zeros(bsz + 1, dtype=np.int64)
        all_have_cl_ptr = all("batch_cl_ptr" in shards[s].arrays for s, _, _ in shard_groups)
        all_r3_14b = all_have_cl_ptr and all("r3_clusters_14b" in shards[s].arrays for s, _, _ in shard_groups)

        # Pre-fetch cluster start/end bounds vectorized per shard
        c0_all = np.zeros(bsz, dtype=np.int64)
        c1_all = np.zeros(bsz, dtype=np.int64)
        for s_id, pos, loc in shard_groups:
            arrs = shards[s_id].arrays
            if "batch_cl_ptr" in arrs:
                ptr_s = arrs["batch_cl_ptr"]
                if pos is None:
                    c0_all = np.asarray(ptr_s[loc], dtype=np.int64)
                    c1_all = np.asarray(ptr_s[loc + 1], dtype=np.int64)
                else:
                    c0_all[pos] = ptr_s[loc]
                    c1_all[pos] = ptr_s[loc + 1]
        n_cl_ev = np.maximum(c1_all - c0_all, 0)
        np.cumsum(n_cl_ev, out=cl_ptr_np[1:])
        n_cl_tot = int(cl_ptr_np[-1])

        if n_cl_tot == 0:
            cl_plane_np = np.empty(0, dtype=np.uint8)
            cl_col_np = np.empty(0, dtype=np.uint16)
            cl_row_np = np.empty(0, dtype=np.uint16)
            cl_morph_np = np.empty((0, 8), dtype=np.float32)
        elif all_r3_14b:
            if single_shard:
                r3_arr = shards[int(uniq_shards[0])].arrays["r3_clusters_14b"]
                r3_parts = [r3_arr[int(c0_all[b]) : int(c1_all[b])] for b in range(bsz) if n_cl_ev[b] > 0]
            else:
                r3_parts = [
                    shards[int(shard_ids[b])].arrays["r3_clusters_14b"][int(c0_all[b]) : int(c1_all[b])]
                    for b in range(bsz)
                    if n_cl_ev[b] > 0
                ]
            r3_cat = r3_parts[0] if len(r3_parts) == 1 else np.concatenate(r3_parts, axis=0)
            cl_plane_np, cl_col_np, cl_row_np, cl_morph_np = unpack_r3_clusters_14b(r3_cat)
        else:
            pl_parts: list[np.ndarray] = []
            col_parts: list[np.ndarray] = []
            row_parts: list[np.ndarray] = []
            morph_parts: list[np.ndarray] = []
            for b in range(bsz):
                if n_cl_ev[b] <= 0:
                    continue
                arrs = shards[int(shard_ids[b])].arrays
                c0, c1 = int(c0_all[b]), int(c1_all[b])
                if "r3_clusters_14b" in arrs:
                    pl_b, col_b, row_b, m_b = unpack_r3_clusters_14b(arrs["r3_clusters_14b"][c0:c1])
                else:
                    pl_b = np.asarray(arrs["cl_plane"][c0:c1], dtype=np.uint8)
                    col_b = np.asarray(arrs["cl_peak_col"][c0:c1], dtype=np.uint16)
                    row_b = np.asarray(arrs["cl_peak_row"][c0:c1], dtype=np.uint16)
                    m_b = np.asarray(arrs["cl_morph_feat"][c0:c1], dtype=np.float32)
                pl_parts.append(pl_b)
                col_parts.append(col_b)
                row_parts.append(row_b)
                morph_parts.append(m_b)
            cl_plane_np = np.concatenate(pl_parts, axis=0)
            cl_col_np = np.concatenate(col_parts, axis=0)
            cl_row_np = np.concatenate(row_parts, axis=0)
            cl_morph_np = np.concatenate(morph_parts, axis=0)

        # Raw subpixels (ONE vectorized struct -> float32 conversion per batch!)
        r0_all = np.zeros(bsz, dtype=np.int64)
        r1_all = np.zeros(bsz, dtype=np.int64)
        for s_id, pos, loc in shard_groups:
            arrs = shards[s_id].arrays
            if "ev_raw_ptr" in arrs and "raw_subpix_rcq" in arrs:
                ptr_s = arrs["ev_raw_ptr"]
                if pos is None:
                    r0_all = np.asarray(ptr_s[loc], dtype=np.int64)
                    r1_all = np.asarray(ptr_s[loc + 1], dtype=np.int64)
                else:
                    r0_all[pos] = ptr_s[loc]
                    r1_all[pos] = ptr_s[loc + 1]
        n_sp_ev = np.maximum(r1_all - r0_all, 0)
        np.cumsum(n_sp_ev, out=ev_raw_ptr_np[1:])
        n_sp_tot = int(ev_raw_ptr_np[-1])

        if n_sp_tot == 0:
            raw_subpix_np = np.empty((0, 3), dtype=np.float32)
        else:
            all_struct_sp = all(
                "raw_subpix_rcq" in shards[s].arrays
                and shards[s].arrays["raw_subpix_rcq"].dtype == R3_SUBPIX_DTYPE
                for s, _, _ in shard_groups
            )
            if all_struct_sp:
                if single_shard:
                    sp_arr = shards[int(uniq_shards[0])].arrays["raw_subpix_rcq"]
                    sp_parts = [sp_arr[int(r0_all[b]) : int(r1_all[b])] for b in range(bsz) if n_sp_ev[b] > 0]
                else:
                    sp_parts = [
                        shards[int(shard_ids[b])].arrays["raw_subpix_rcq"][int(r0_all[b]) : int(r1_all[b])]
                        for b in range(bsz)
                        if n_sp_ev[b] > 0
                    ]
                sp_cat = sp_parts[0] if len(sp_parts) == 1 else np.concatenate(sp_parts, axis=0)
                raw_subpix_np = np.empty((n_sp_tot, 3), dtype=np.float32)
                raw_subpix_np[:, 0] = sp_cat["dcol"]
                raw_subpix_np[:, 1] = sp_cat["drow"]
                raw_subpix_np[:, 2] = sp_cat["q_mip"]
            else:
                sp_f_parts: list[np.ndarray] = []
                for b in range(bsz):
                    if n_sp_ev[b] <= 0:
                        continue
                    sp_sl = shards[int(shard_ids[b])].arrays["raw_subpix_rcq"][int(r0_all[b]) : int(r1_all[b])]
                    if sp_sl.dtype == R3_SUBPIX_DTYPE:
                        tmp = np.empty((len(sp_sl), 3), dtype=np.float32)
                        tmp[:, 0] = sp_sl["dcol"]
                        tmp[:, 1] = sp_sl["drow"]
                        tmp[:, 2] = sp_sl["q_mip"]
                        sp_f_parts.append(tmp)
                    else:
                        sp_f_parts.append(np.asarray(sp_sl, dtype=np.float32).reshape(-1, 3))
                raw_subpix_np = np.concatenate(sp_f_parts, axis=0)

        # ------------------------------------------------------------------
        # 2. Compact 1D Calorimeter CSR Bars (canonical linear40!)
        # ------------------------------------------------------------------
        bar_cu_np = np.zeros(bsz + 1, dtype=np.int32)
        b0_all = np.zeros(bsz, dtype=np.int64)
        b1_all = np.zeros(bsz, dtype=np.int64)
        for s_id, pos, loc in shard_groups:
            arrs = shards[s_id].arrays
            if "bar_indptr" in arrs:
                ptr_s = arrs["bar_indptr"]
                if pos is None:
                    b0_all = np.asarray(ptr_s[loc], dtype=np.int64)
                    b1_all = np.asarray(ptr_s[loc + 1], dtype=np.int64)
                else:
                    b0_all[pos] = ptr_s[loc]
                    b1_all[pos] = ptr_s[loc + 1]
        n_bars_ev = np.maximum(b1_all - b0_all, 0)
        np.cumsum(n_bars_ev, out=bar_cu_np[1:])
        n_bars_tot = int(bar_cu_np[-1])

        if n_bars_tot == 0:
            bar_pe_np = np.empty(0, dtype=np.float32)
            bar_tm_np = np.empty(0, dtype=np.float32)
            bar_st_np = np.empty(0, dtype=np.uint8)
            bar_vi_np = np.empty(0, dtype=np.uint8)
        else:
            shard_encs = {
                s_id: (self.view_idx_encoding if self.view_idx_encoding is not None else shards[s_id].bar_view_idx_encoding)
                for s_id, _, _ in shard_groups
            }
            all_same_enc = len(set(shard_encs.values())) == 1
            if single_shard:
                arrs0 = shards[int(uniq_shards[0])].arrays
                a_pe, a_tm, a_st, a_vi = (
                    arrs0["bar_pe_sat"],
                    arrs0["bar_time_ns"],
                    arrs0["bar_station"],
                    arrs0["bar_view_idx"],
                )
                pe_parts = [a_pe[int(b0_all[b]) : int(b1_all[b])] for b in range(bsz) if n_bars_ev[b] > 0]
                tm_parts = [a_tm[int(b0_all[b]) : int(b1_all[b])] for b in range(bsz) if n_bars_ev[b] > 0]
                st_parts = [a_st[int(b0_all[b]) : int(b1_all[b])] for b in range(bsz) if n_bars_ev[b] > 0]
                vi_parts = [a_vi[int(b0_all[b]) : int(b1_all[b])] for b in range(bsz) if n_bars_ev[b] > 0]
            else:
                pe_parts, tm_parts, st_parts, vi_parts = [], [], [], []
                for b in range(bsz):
                    if n_bars_ev[b] <= 0:
                        continue
                    s_b = int(shard_ids[b])
                    arrs = shards[s_b].arrays
                    b0, b1 = int(b0_all[b]), int(b1_all[b])
                    pe_parts.append(arrs["bar_pe_sat"][b0:b1])
                    tm_parts.append(arrs["bar_time_ns"][b0:b1])
                    st_parts.append(arrs["bar_station"][b0:b1])
                    raw_vi = np.asarray(arrs["bar_view_idx"][b0:b1], dtype=np.uint8)
                    if (not all_same_enc) and shard_encs[s_b] == "bit6":
                        raw_vi = (((raw_vi >> 6) & 1) * N_BARS_GEN6 + (raw_vi & 0x3F)).astype(np.uint8)
                    vi_parts.append(raw_vi)
            bar_pe_np = np.concatenate(pe_parts, axis=0).astype(np.float32, copy=False)
            bar_tm_np = np.concatenate(tm_parts, axis=0).astype(np.float32, copy=False)
            bar_st_np = np.concatenate(st_parts, axis=0).astype(np.uint8, copy=False)
            bar_vi_np = np.concatenate(vi_parts, axis=0).astype(np.uint8, copy=False)
            if all_same_enc and next(iter(shard_encs.values())) == "bit6":
                bar_vi_np = (((bar_vi_np >> 6) & 1) * N_BARS_GEN6 + (bar_vi_np & 0x3F)).astype(np.uint8)

        # ------------------------------------------------------------------
        # 3. Spectrometer Hits + ONE Batched `recompute_spec_feat_clean_3d`!
        # ------------------------------------------------------------------
        use_g7_spec = self.gen7_spec_mode == "stratified_96_multitrk"
        if use_g7_spec:
            spec_xy_np = np.zeros((bsz, N_SPEC_SLOTS_G7, 2), dtype=np.float32)
            spec_st_np = np.broadcast_to(
                np.repeat(np.arange(3, dtype=np.uint8), N_SPEC_PER_STATION_G7)[None, :],
                (bsz, N_SPEC_SLOTS_G7),
            ).copy()
            spec_val_np = np.zeros((bsz, N_SPEC_SLOTS_G7), dtype=np.bool_)
            for s_id, pos, loc in shard_groups:
                arrs = shards[s_id].arrays
                if "spec_indptr" in arrs:
                    s_ptr = arrs["spec_indptr"]
                    s0_v = np.asarray(s_ptr[loc], dtype=np.int64)
                    s1_v = np.asarray(s_ptr[loc + 1], dtype=np.int64)
                    a_sst = arrs["spec_station"]
                    a_sx = arrs["spec_x_mm"]
                    a_sy = arrs["spec_y_mm"]
                    nz = np.nonzero((s1_v - s0_v) > 0)[0]
                    for idx_k in nz:
                        b_i = int(idx_k) if pos is None else int(pos[idx_k])
                        s0 = int(s0_v[idx_k])
                        s1 = int(s1_v[idx_k])
                        xy_k, st_k, val_k = _pack_spec_hits_stratified_96_np(
                            a_sst[s0:s1], a_sx[s0:s1], a_sy[s0:s1]
                        )
                        spec_xy_np[b_i] = xy_k
                        spec_st_np[b_i] = st_k
                        spec_val_np[b_i] = val_k
                elif "spec_xy_mm" in arrs:
                    raw_xy_b = np.asarray(arrs["spec_xy_mm"][loc], dtype=np.float32)
                    raw_st_b = np.asarray(arrs["spec_station"][loc], dtype=np.uint8)
                    raw_val_b = np.asarray(arrs["spec_valid"][loc], dtype=np.bool_)
                    for idx_k in range(len(loc)):
                        b_i = int(idx_k) if pos is None else int(pos[idx_k])
                        m_k = raw_val_b[idx_k]
                        xy_k, st_k, val_k = _pack_spec_hits_stratified_96_np(
                            raw_st_b[idx_k][m_k], raw_xy_b[idx_k][m_k, 0], raw_xy_b[idx_k][m_k, 1]
                        )
                        spec_xy_np[b_i] = xy_k
                        spec_st_np[b_i] = st_k
                        spec_val_np[b_i] = val_k

            spec_xy_t = _np_to_tensor(spec_xy_np, torch.float32)
            spec_st_t = _np_to_tensor(spec_st_np, torch.uint8)
            spec_val_t = _np_to_tensor(spec_val_np, torch.bool)
            spec_feat_t = recompute_spec_feat_clean_3d_g7(spec_xy_t, spec_st_t, spec_val_t)
            spec_feat_np = spec_feat_t.numpy()
        else:
            spec_xy_np = np.zeros((bsz, N_SPEC_SLOTS_MAX, 2), dtype=np.float32)
            spec_st_np = np.zeros((bsz, N_SPEC_SLOTS_MAX), dtype=np.uint8)
            spec_val_np = np.zeros((bsz, N_SPEC_SLOTS_MAX), dtype=np.bool_)
            for s_id, pos, loc in shard_groups:
                arrs = shards[s_id].arrays
                if "spec_indptr" in arrs:
                    s_ptr = arrs["spec_indptr"]
                    s0_v = np.asarray(s_ptr[loc], dtype=np.int64)
                    s1_v = np.asarray(s_ptr[loc + 1], dtype=np.int64)
                    n_s_v = np.minimum(np.maximum(s1_v - s0_v, 0), N_SPEC_SLOTS_MAX)
                    a_sst = arrs["spec_station"]
                    a_sx = arrs["spec_x_mm"]
                    a_sy = arrs["spec_y_mm"]
                    nz = np.nonzero(n_s_v > 0)[0]
                    for idx_k in nz:
                        b_i = int(idx_k) if pos is None else int(pos[idx_k])
                        s0 = int(s0_v[idx_k])
                        ns = int(n_s_v[idx_k])
                        spec_st_np[b_i, :ns] = a_sst[s0 : s0 + ns]
                        spec_xy_np[b_i, :ns, 0] = a_sx[s0 : s0 + ns]
                        spec_xy_np[b_i, :ns, 1] = a_sy[s0 : s0 + ns]
                        spec_val_np[b_i, :ns] = True
                elif "spec_xy_mm" in arrs:
                    if pos is None:
                        spec_xy_np = np.asarray(arrs["spec_xy_mm"][loc], dtype=np.float32)
                        spec_st_np = np.asarray(arrs["spec_station"][loc], dtype=np.uint8)
                        spec_val_np = np.asarray(arrs["spec_valid"][loc], dtype=np.bool_)
                    else:
                        spec_xy_np[pos] = arrs["spec_xy_mm"][loc]
                        spec_st_np[pos] = arrs["spec_station"][loc]
                        spec_val_np[pos] = arrs["spec_valid"][loc]

            spec_xy_t = _np_to_tensor(spec_xy_np, torch.float32)
            spec_st_t = _np_to_tensor(spec_st_np, torch.uint8)
            spec_val_t = _np_to_tensor(spec_val_np, torch.bool)

            all_precomp_spec = all(shards[s].has_precomputed_spec_feat for s, _, _ in shard_groups)
            none_precomp_spec = all(not shards[s].has_precomputed_spec_feat for s, _, _ in shard_groups)
            if all_precomp_spec:
                spec_feat_np = np.empty((bsz, 10), dtype=np.float32)
                for s_id, pos, loc in shard_groups:
                    vals = np.asarray(shards[s_id].arrays["spec_feat_clean"][loc], dtype=np.float32)
                    if pos is None:
                        spec_feat_np = vals
                    else:
                        spec_feat_np[pos] = vals
                spec_feat_t = _np_to_tensor(spec_feat_np, torch.float32)
            elif none_precomp_spec:
                spec_feat_t = recompute_spec_feat_clean_3d(spec_xy_t, spec_st_t, spec_val_t)
                spec_feat_np = spec_feat_t.numpy()
            else:
                spec_feat_np = np.empty((bsz, 10), dtype=np.float32)
                missing_pos_list: list[np.ndarray] = []
                for s_id, pos, loc in shard_groups:
                    if shards[s_id].has_precomputed_spec_feat:
                        vals = np.asarray(shards[s_id].arrays["spec_feat_clean"][loc], dtype=np.float32)
                        if pos is None:
                            spec_feat_np = vals
                        else:
                            spec_feat_np[pos] = vals
                    else:
                        missing_pos_list.append(np.arange(bsz, dtype=np.int64) if pos is None else pos)
                if missing_pos_list:
                    mp = np.concatenate(missing_pos_list, axis=0)
                    mp_t = torch.from_numpy(mp)
                    spec_feat_np[mp] = recompute_spec_feat_clean_3d(
                        spec_xy_t[mp_t], spec_st_t[mp_t], spec_val_t[mp_t]
                    ).numpy()
                spec_feat_t = _np_to_tensor(spec_feat_np, torch.float32)

        # ------------------------------------------------------------------
        # 4. Event-Level Pure Observables (O(n_shards) vectorized fancy index)
        # ------------------------------------------------------------------
        o_route_np = np.zeros((bsz, 8), dtype=np.float32)
        regime_np = np.full(bsz, 2, dtype=np.int64)
        has_si_np = np.zeros(bsz, dtype=np.bool_)
        v_anchor_np = np.empty((bsz, 3), dtype=np.float32)
        sim_diff_np = np.zeros(bsz, dtype=np.float32)
        prov_np = np.zeros(bsz, dtype=np.uint8)
        bar_sat_flag_np = np.ones(bsz, dtype=np.bool_)
        pix_enc_np = np.full(bsz, 10.0, dtype=np.float32)

        for s_id, pos, loc in shard_groups:
            sh = shards[s_id]
            arrs = sh.arrays
            n_loc = int(loc.shape[0])
            or_s = np.asarray(arrs["o_route"][loc], dtype=np.float32) if "o_route" in arrs else np.zeros((n_loc, 8), dtype=np.float32)
            rg_s = np.asarray(arrs["regime_obs_id"][loc], dtype=np.int64) if "regime_obs_id" in arrs else np.full(n_loc, 2, dtype=np.int64)
            if "has_si_obs" in arrs:
                hsi_s = np.asarray(arrs["has_si_obs"][loc], dtype=np.bool_)
            else:
                n_cl_s = n_cl_ev if pos is None else n_cl_ev[pos]
                hsi_s = (n_cl_s > 0) & ((rg_s == 0) | (rg_s == 1) | (or_s[:, 0] > 0.5) | (or_s[:, 1] > 0.5))
            if "v_anchor_mm" in arrs:
                va_s = np.asarray(arrs["v_anchor_mm"][loc], dtype=np.float32)
            else:
                va_s = np.empty((n_loc, 3), dtype=np.float32)
                va_s[:, 0] = np.asarray(arrs["cal_start_x_mm"][loc], dtype=np.float32) if "cal_start_x_mm" in arrs else 77.0
                va_s[:, 1] = np.asarray(arrs["cal_start_y_mm"][loc], dtype=np.float32) if "cal_start_y_mm" in arrs else -12.0
                va_s[:, 2] = np.asarray(arrs["cal_start_z_mm"][loc], dtype=np.float32) if "cal_start_z_mm" in arrs else float(_STATION_Z_MM_NP[0])
            sd_s = np.asarray(arrs["sim_diffusion_um"][loc], dtype=np.float32) if "sim_diffusion_um" in arrs else np.zeros(n_loc, dtype=np.float32)
            pr_s = (
                np.asarray(arrs["mc_provenance_id"][loc], dtype=np.uint8)
                if "mc_provenance_id" in arrs
                else np.where(sd_s > 0.0, 1, 0).astype(np.uint8)
            )
            if pos is None:
                o_route_np = or_s
                regime_np = rg_s
                has_si_np = hsi_s
                v_anchor_np = va_s
                sim_diff_np = sd_s
                prov_np = pr_s
                bar_sat_flag_np.fill(sh.bar_pe_is_saturated)
                pix_enc_np.fill(sh.pix_enc_applied_e)
            else:
                o_route_np[pos] = or_s
                regime_np[pos] = rg_s
                has_si_np[pos] = hsi_s
                v_anchor_np[pos] = va_s
                sim_diff_np[pos] = sd_s
                prov_np[pos] = pr_s
                bar_sat_flag_np[pos] = sh.bar_pe_is_saturated
                pix_enc_np[pos] = sh.pix_enc_applied_e

        # Global 23-dim observable summary (precomputed fast-path or vectorized C bincount fallback)
        all_precomp_global = all(shards[s].has_precomputed_global_feat for s, _, _ in shard_groups)
        if all_precomp_global:
            global_feat_np = np.empty((bsz, 23), dtype=np.float32)
            for s_id, pos, loc in shard_groups:
                vals = np.asarray(shards[s_id].arrays["global_feat_clean"][loc], dtype=np.float32)
                if pos is None:
                    global_feat_np = vals.copy() if self.gen7_spec_mode == "stratified_96_multitrk" else vals
                else:
                    global_feat_np[pos] = vals
            if self.gen7_spec_mode == "stratified_96_multitrk":
                global_feat_np[:, 18] = spec_feat_np[:, 0]
                global_feat_np[:, 19] = spec_feat_np[:, 3]
                global_feat_np[:, 20] = spec_feat_np[:, 4]
        else:
            if n_cl_tot > 0:
                cl_ev_np = np.repeat(np.arange(bsz, dtype=np.int64), n_cl_ev)
                pl_clamped = np.minimum(cl_plane_np.astype(np.int64), N_PLANES_GEN6 - 1)
                plane_counts_np = np.bincount(
                    cl_ev_np * N_PLANES_GEN6 + pl_clamped, minlength=bsz * N_PLANES_GEN6
                ).reshape(bsz, N_PLANES_GEN6)
                dmip_cnt = np.bincount(
                    cl_ev_np, weights=(cl_morph_np[:, 5] >= 1.65).astype(np.float64), minlength=bsz
                )
                dmip_frac_np = np.where(n_cl_ev > 0, dmip_cnt / np.maximum(n_cl_ev, 1), 0.0).astype(np.float32)
                first_pl_fallback = np.full(bsz, N_PLANES_GEN6, dtype=np.int64)
                np.minimum.at(first_pl_fallback, cl_ev_np, cl_plane_np.astype(np.int64))
            else:
                plane_counts_np = np.zeros((bsz, N_PLANES_GEN6), dtype=np.int64)
                dmip_frac_np = np.zeros(bsz, dtype=np.float32)
                first_pl_fallback = np.full(bsz, N_PLANES_GEN6, dtype=np.int64)

            if n_bars_tot > 0:
                bar_ev_np = np.repeat(np.arange(bsz, dtype=np.int64), n_bars_ev)
                n_sat_np = np.bincount(
                    bar_ev_np, weights=(bar_pe_np >= float(SIPM_SAT_FLAG_PE)).astype(np.float64), minlength=bsz
                )
                pe_sum_np = np.bincount(bar_ev_np, weights=bar_pe_np.astype(np.float64), minlength=bsz)
                f_pe_np = np.bincount(
                    bar_ev_np,
                    weights=np.where(bar_st_np <= 5, bar_pe_np.astype(np.float64), 0.0),
                    minlength=bsz,
                )
                first_st_fallback = np.full(bsz, N_STATIONS_GEN6, dtype=np.int64)
                np.minimum.at(first_st_fallback, bar_ev_np, bar_st_np.astype(np.int64))
            else:
                n_sat_np = np.zeros(bsz, dtype=np.float64)
                pe_sum_np = np.zeros(bsz, dtype=np.float64)
                f_pe_np = np.zeros(bsz, dtype=np.float64)
                first_st_fallback = np.full(bsz, N_STATIONS_GEN6, dtype=np.int64)

            first_st_np = first_st_fallback
            first_pl_np = first_pl_fallback
            n_coinc_np = np.sum(plane_counts_np[:, :6] > 0, axis=1).astype(np.int64)
            for s_id, pos, loc in shard_groups:
                arrs = shards[s_id].arrays
                if "first_scint_station" in arrs:
                    v = np.asarray(arrs["first_scint_station"][loc], dtype=np.int64)
                    if pos is None:
                        first_st_np = v
                    else:
                        first_st_np[pos] = v
                if "first_si_plane" in arrs:
                    v = np.asarray(arrs["first_si_plane"][loc], dtype=np.int64)
                    if pos is None:
                        first_pl_np = v
                    else:
                        first_pl_np[pos] = v
                if "n_coinc_front_si_planes" in arrs:
                    v = np.asarray(arrs["n_coinc_front_si_planes"][loc], dtype=np.int64)
                    if pos is None:
                        n_coinc_np = v
                    else:
                        n_coinc_np[pos] = v

            global_feat_np = _build_global_feat_clean_batch_np(
                n_cl_ev, n_bars_ev, n_sat_np, pe_sum_np, f_pe_np,
                first_st_np, first_pl_np, n_coinc_np, dmip_frac_np,
                v_anchor_np, spec_feat_np, plane_counts_np, sim_diff_np, prov_np,
            )
            # Overwrite any shard that DID have precomputed global_feat_clean
            for s_id, pos, loc in shard_groups:
                if shards[s_id].has_precomputed_global_feat:
                    vals = np.asarray(shards[s_id].arrays["global_feat_clean"][loc], dtype=np.float32)
                    if pos is None:
                        global_feat_np = vals.copy() if self.gen7_spec_mode == "stratified_96_multitrk" else vals
                    else:
                        global_feat_np[pos] = vals
            if self.gen7_spec_mode == "stratified_96_multitrk":
                global_feat_np[:, 18] = spec_feat_np[:, 0]
                global_feat_np[:, 19] = spec_feat_np[:, 3]
                global_feat_np[:, 20] = spec_feat_np[:, 4]

        cl_morph_t = _np_to_tensor(cl_morph_np, torch.float32)
        bar_pe_t = _np_to_tensor(bar_pe_np, torch.float32)
        bar_st_t = _np_to_tensor(bar_st_np, torch.uint8)
        bar_vi_t = _np_to_tensor(bar_vi_np, torch.uint8)
        bar_cu_t = _np_to_tensor(bar_cu_np, torch.int32)
        cl_plane_t = _np_to_tensor(cl_plane_np, torch.uint8)
        cl_col_t = _np_to_tensor(cl_col_np, torch.uint16)
        cl_row_t = _np_to_tensor(cl_row_np, torch.uint16)
        cl_ptr_t = _np_to_tensor(cl_ptr_np, torch.int64)
        sim_diff_t = _np_to_tensor(sim_diff_np, torch.float32)
        prov_t = _np_to_tensor(prov_np, torch.uint8)

        obs_batch: dict[str, torch.Tensor] = {
            "bar_pe_sat": bar_pe_t,
            "bar_time_ns": _np_to_tensor(bar_tm_np, torch.float32),
            "bar_station": bar_st_t,
            "bar_view_idx": bar_vi_t,
            "bar_cu_seqlens": bar_cu_t,
            "cl_plane": cl_plane_t,
            "cl_peak_col": cl_col_t,
            "cl_peak_row": cl_row_t,
            "cl_morph_feat": cl_morph_t,
            "batch_cl_ptr": cl_ptr_t,
            "raw_subpix_rcq": _np_to_tensor(raw_subpix_np, torch.float32),
            "ev_raw_ptr": _np_to_tensor(ev_raw_ptr_np, torch.int64),
            "cl_raw_ptr": derive_cl_raw_ptr(cl_morph_t),
            "sim_diffusion_um": sim_diff_t,
            "spec_xy_mm": spec_xy_t,
            "spec_station": spec_st_t,
            "spec_valid": spec_val_t,
            "spec_feat_clean": spec_feat_t,
            "global_feat_clean": _np_to_tensor(global_feat_np, torch.float32),
            "o_route": _np_to_tensor(o_route_np, torch.float32),
            "v_anchor_mm": _np_to_tensor(v_anchor_np, torch.float32),
            "regime_obs_id": _np_to_tensor(regime_np, torch.int64),
            "has_si_obs": _np_to_tensor(has_si_np, torch.bool),
            "mc_provenance_id": prov_t,
            "bar_pe_is_saturated": _np_to_tensor(bar_sat_flag_np, torch.bool),
            "pix_enc_applied_e": _np_to_tensor(pix_enc_np, torch.float32),
        }
        if self.gen7_anchor_routing:
            pe_g_b, val_g_b = scatter_bar_csr_to_pe_valid_3d(
                bar_pe_t, bar_st_t, bar_vi_t, bar_cu_t, view_idx_encoding="linear40"
            )
            cl_ev_t = (
                torch.repeat_interleave(
                    torch.arange(bsz, dtype=torch.int64),
                    (cl_ptr_t[1:] - cl_ptr_t[:-1]).clamp_min(0),
                    output_size=n_cl_tot,
                )
                if n_cl_tot > 0
                else torch.empty(0, dtype=torch.int64)
            )
            g7_ar = compute_gen7_anchor_and_routing(
                pe_g_b,
                val_g_b,
                cl_plane_t,
                cl_col_t,
                cl_row_t,
                cl_morph_t,
                cl_ev_t,
                spec_feat_t,
                sim_diffusion_um=sim_diff_t,
                mc_provenance_id=prov_t,
                gen74_elliptical_anchor=self.gen74_elliptical_anchor,
            )
            obs_batch["v_anchor_mm"] = g7_ar["v_anchor_mm"]
            obs_batch["o_route"] = g7_ar["o_route"]
            obs_batch["regime_obs_id"] = g7_ar["regime_obs_id"]
            obs_batch["has_si_obs"] = g7_ar["has_vtx_si_obs"]
            obs_batch["has_vtx_si_obs"] = g7_ar["has_vtx_si_obs"]
            obs_batch["has_downstream_si_obs"] = g7_ar["has_downstream_si_obs"]
            obs_batch["first_real_st"] = g7_ar["first_real_st"]
            obs_batch["global_feat_clean"] = g7_ar["global_feat_clean"]
            if "anchor_aniso_feat" in g7_ar:
                obs_batch["anchor_aniso_feat"] = g7_ar["anchor_aniso_feat"]
            regime_np = g7_ar["regime_obs_id"].numpy()
            _attach_vtx_si_precompact_cpu(obs_batch)

        # ------------------------------------------------------------------
        # 5. Training Metadata (strictly OUTSIDE `obs_batch`; ZERO truth for Pure-SSL!)
        # ------------------------------------------------------------------
        is_lab_np = np.zeros(bsz, dtype=np.bool_)
        any_truth_shard = False
        for s_id, pos, _ in shard_groups:
            sh = shards[s_id]
            if not sh.is_pure_ssl:
                if pos is None:
                    is_lab_np.fill(True)
                else:
                    is_lab_np[pos] = True
            if sh.include_truth:
                any_truth_shard = True

        meta_out: dict[str, torch.Tensor] = {"is_labeled_mc": _np_to_tensor(is_lab_np, torch.bool)}
        if not any_truth_shard:
            return _PrecollatedGen6Batch(obs_batch, meta_out)

        # Common meta keys populated whenever shard.include_truth is True
        m_reg_np = np.full(bsz, 2, dtype=np.int64)
        m_f30_np = np.zeros(bsz, dtype=np.bool_)
        m_prov_np = np.zeros(bsz, dtype=np.uint8)
        for s_id, pos, loc in shard_groups:
            sh = shards[s_id]
            if not sh.include_truth:
                continue
            arrs = sh.arrays
            rg_s = regime_np if pos is None else regime_np[pos]
            f30_s = (
                np.asarray(arrs["has_front30_obs"][loc], dtype=np.bool_)
                if ((not self.gen7_anchor_routing) and ("has_front30_obs" in arrs))
                else (rg_s == 0)
            )
            pr_s = prov_np if pos is None else prov_np[pos]
            if pos is None:
                m_reg_np = rg_s.copy()
                m_f30_np = f30_s
                m_prov_np = pr_s.copy()
            else:
                m_reg_np[pos] = rg_s
                m_f30_np[pos] = f30_s
                m_prov_np[pos] = pr_s
        meta_out["regime_obs_id"] = _np_to_tensor(m_reg_np, torch.int64)
        meta_out["has_front30_obs"] = _np_to_tensor(m_f30_np, torch.bool)
        meta_out["mc_provenance_id"] = _np_to_tensor(m_prov_np, torch.uint8)

        truth_shards = [(s_id, pos, loc) for s_id, pos, loc in shard_groups if shards[s_id].include_truth]
        present_truth_keys: set[str] = set().union(*(shards[s].arrays.keys() for s, _, _ in truth_shards))

        scalar_truth_specs: tuple[tuple[str, np.dtype, torch.dtype, Any], ...] = (
            ("label_4", np.int64, torch.int64, -1),
            ("label_7", np.int64, torch.int64, -1),
            ("bg_proc_id", np.int64, torch.int64, -1),
            ("tau_branch", np.int64, torch.int64, -1),
            ("tau_branch_valid", np.bool_, torch.bool, False),
            ("charm_flag", np.int64, torch.int64, 0),
            ("is_w184", np.bool_, torch.bool, False),
            ("region_true_id", np.int64, torch.int64, -1),
            ("has_true_sv", np.bool_, torch.bool, False),
            ("true_sv_valid", np.bool_, torch.bool, False),
            ("has_semilep_charm_nu", np.bool_, torch.bool, False),
            ("true_n_pi0", np.int64, torch.int64, -1),
            ("sig44_label", np.int64, torch.int64, -1),
            ("true_e_vis_gev", np.float32, torch.float32, 0.0),
            ("true_e_had_gev", np.float32, torch.float32, 0.0),
            ("true_e_lep_gev", np.float32, torch.float32, 0.0),
            ("true_pt_miss_gev", np.float32, torch.float32, 0.0),
            ("true_nomad_cos_philH", np.float32, torch.float32, 0.0),
            ("init_e_gev", np.float32, torch.float32, 0.0),
            ("tau_decay_L3d_mm", np.float32, torch.float32, -1.0),
            ("ht_weight", np.float32, torch.float32, 1.0),
            ("pos_idx", np.int64, torch.int64, -1),
        )
        for tk, np_dt, t_dt, fill in scalar_truth_specs:
            if tk == "true_sv_valid" and tk not in present_truth_keys and "has_true_sv" in present_truth_keys:
                continue
            if tk not in present_truth_keys:
                continue
            out_arr = np.full(bsz, fill, dtype=np_dt)
            for s_id, pos, loc in truth_shards:
                arrs = shards[s_id].arrays
                if tk in arrs:
                    vals = np.asarray(arrs[tk][loc], dtype=np_dt)
                    if pos is None:
                        out_arr = vals
                    else:
                        out_arr[pos] = vals
                elif tk == "true_sv_valid" and "has_true_sv" in arrs:
                    vals = np.asarray(arrs["has_true_sv"][loc], dtype=np.bool_)
                    if pos is None:
                        out_arr = vals
                    else:
                        out_arr[pos] = vals
            if tk == "sig44_label":
                out_arr = np.where((out_arr == 255) | (out_arr < 0) | (out_arr >= 44), -1, out_arr).astype(np.int64)
            meta_out[tk] = _np_to_tensor(out_arr, t_dt)

        if "label_4" in meta_out and "y4" not in meta_out:
            meta_out["y4"] = meta_out["label_4"]
        if "true_sv_valid" not in meta_out and "has_true_sv" in meta_out:
            meta_out["true_sv_valid"] = meta_out["has_true_sv"]

        # Vector truth keys (with vertex_xyz_mm <-> true_pv_xyz_mm cross-aliasing)
        has_pv_any = ("vertex_xyz_mm" in present_truth_keys) or ("true_pv_xyz_mm" in present_truth_keys)
        for vk, dim in (
            ("vertex_xyz_mm", 3),
            ("true_pv_xyz_mm", 3),
            ("true_sv_xyz_mm", 3),
            ("true_p_vis_gev", 3),
            ("rn_log_u7", 7),
        ):
            if vk in ("vertex_xyz_mm", "true_pv_xyz_mm"):
                if not has_pv_any:
                    continue
                alt = "true_pv_xyz_mm" if vk == "vertex_xyz_mm" else "vertex_xyz_mm"
                if vk not in present_truth_keys and alt in meta_out:
                    meta_out[vk] = meta_out[alt]
                    continue
            elif vk not in present_truth_keys:
                continue
            out_v = np.zeros((bsz, dim), dtype=np.float32)
            for s_id, pos, loc in truth_shards:
                arrs = shards[s_id].arrays
                src_k = vk if vk in arrs else (
                    ("true_pv_xyz_mm" if vk == "vertex_xyz_mm" else "vertex_xyz_mm")
                    if vk in ("vertex_xyz_mm", "true_pv_xyz_mm")
                    else None
                )
                if src_k is not None and src_k in arrs:
                    vals = np.asarray(arrs[src_k][loc], dtype=np.float32)
                    if pos is None:
                        out_v = vals
                    else:
                        out_v[pos] = vals
            meta_out[vk] = _np_to_tensor(out_v, torch.float32)
        if "true_pv_xyz_mm" not in meta_out and "vertex_xyz_mm" in meta_out:
            meta_out["true_pv_xyz_mm"] = meta_out["vertex_xyz_mm"]
        elif "vertex_xyz_mm" not in meta_out and "true_pv_xyz_mm" in meta_out:
            meta_out["vertex_xyz_mm"] = meta_out["true_pv_xyz_mm"]

        # Varlen bar_true_edep_mev
        if "bar_true_edep_mev" in present_truth_keys and any(
            "bar_indptr" in shards[s].arrays and "bar_true_edep_mev" in shards[s].arrays for s, _, _ in truth_shards
        ):
            if n_bars_tot == 0:
                meta_out["bar_true_edep_mev"] = torch.empty(0, dtype=torch.float32)
            else:
                bt_parts: list[np.ndarray] = []
                for b in range(bsz):
                    nb = int(n_bars_ev[b])
                    if nb <= 0:
                        continue
                    sh_b = shards[int(shard_ids[b])]
                    if sh_b.include_truth and "bar_true_edep_mev" in sh_b.arrays:
                        bt_parts.append(
                            np.asarray(sh_b.arrays["bar_true_edep_mev"][int(b0_all[b]) : int(b1_all[b])], dtype=np.float32)
                        )
                    else:
                        bt_parts.append(np.full(nb, -1.0, dtype=np.float32))
                meta_out["bar_true_edep_mev"] = _np_to_tensor(
                    bt_parts[0] if len(bt_parts) == 1 else np.concatenate(bt_parts, axis=0),
                    torch.float32,
                )

        # Varlen cluster truth arrays (matching `__getitem__` schema guard on `batch_cl_ptr`)
        has_cl_ptr_in_truth = any("batch_cl_ptr" in shards[s].arrays for s, _, _ in truth_shards)
        has_dom_pdg = ("pix_dom_pdg" in present_truth_keys) or ("pix_parent_pdg" in present_truth_keys)
        for ck, np_dt, t_dt, fill in (
            ("pix_origin", np.uint8, torch.uint8, 255),
            ("pix_dom_tid", np.int32, torch.int32, 0),
            ("pix_parent_tid", np.int32, torch.int32, -1),
            ("pix_dom_pdg", np.int32, torch.int32, 0),
        ):
            if not has_cl_ptr_in_truth:
                continue
            if ck == "pix_dom_pdg":
                if not has_dom_pdg:
                    continue
            elif ck not in present_truth_keys:
                continue
            if n_cl_tot == 0:
                meta_out[ck] = torch.empty(0, dtype=t_dt)
            else:
                c_parts: list[np.ndarray] = []
                for b in range(bsz):
                    nc = int(n_cl_ev[b])
                    if nc <= 0:
                        continue
                    sh_b = shards[int(shard_ids[b])]
                    c0, c1 = int(c0_all[b]), int(c1_all[b])
                    if sh_b.include_truth and "batch_cl_ptr" in sh_b.arrays and ck in sh_b.arrays:
                        c_parts.append(np.asarray(sh_b.arrays[ck][c0:c1], dtype=np_dt))
                    elif (
                        sh_b.include_truth
                        and "batch_cl_ptr" in sh_b.arrays
                        and ck == "pix_dom_pdg"
                        and "pix_parent_pdg" in sh_b.arrays
                    ):
                        c_parts.append(np.asarray(sh_b.arrays["pix_parent_pdg"][c0:c1], dtype=np.int32))
                    else:
                        c_parts.append(np.full(nc, fill, dtype=np_dt))
                meta_out[ck] = _np_to_tensor(
                    c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0),
                    t_dt,
                )

        return _PrecollatedGen6Batch(obs_batch, meta_out)


class Gen6ShardConcatDataset(Dataset):
    """Concatenated multi-dataset wrapper preserving vectorized `__getitems__` batch gathering
    across multiple `Gen6MmapR3Dataset` instances in exact requested index order.
    """

    def __init__(self, datasets: Sequence[Gen6MmapR3Dataset]) -> None:
        if len(datasets) == 0:
            raise ValueError("Gen6ShardConcatDataset requires at least one Gen6MmapR3Dataset.")
        self.datasets: list[Gen6MmapR3Dataset] = list(datasets)
        self._shards: list[_MmapShardHandle] = []
        self._cum_offsets: list[int] = [0]
        for ds in self.datasets:
            self._shards.extend(ds._shards)
            self._cum_offsets.append(self._cum_offsets[-1] + len(ds))
        self._cum_arr = np.asarray(self._cum_offsets, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._cum_offsets[-1])

    def _locate_ds(self, index: int) -> tuple[Gen6MmapR3Dataset, int]:
        n_tot = len(self)
        if index < 0:
            index += n_tot
        if index < 0 or index >= n_tot:
            raise IndexError(f"Event index {index} out of range [0, {n_tot})")
        ds_i = int(np.searchsorted(self._cum_arr, index, side="right")) - 1
        return self.datasets[ds_i], int(index - self._cum_offsets[ds_i])

    def __getitem__(self, index: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        ds, local_i = self._locate_ds(index)
        return ds[local_i]

    def __getitems__(self, indices: Sequence[int]) -> _PrecollatedGen6Batch:
        n_tot = len(self)
        idx_arr = np.asarray(indices, dtype=np.int64)
        bsz = int(idx_arr.shape[0])
        if bsz == 0:
            raise ValueError("Cannot gather empty index batch.")
        idx_arr = np.where(idx_arr < 0, idx_arr + n_tot, idx_arr)
        if bool(np.any((idx_arr < 0) | (idx_arr >= n_tot))):
            raise IndexError(f"Batch index out of range [0, {n_tot})")
        ds_ids = np.searchsorted(self._cum_arr, idx_arr, side="right") - 1
        local_ids = idx_arr - self._cum_arr[ds_ids]
        uniq_ds = np.unique(ds_ids)
        if int(uniq_ds.shape[0]) == 1:
            return self.datasets[int(uniq_ds[0])].__getitems__(local_ids.tolist())
        # Preserve exact requested batch order across contiguous runs of dataset IDs
        runs: list[_PrecollatedGen6Batch] = []
        run_start = 0
        for k in range(1, bsz + 1):
            if k == bsz or int(ds_ids[k]) != int(ds_ids[run_start]):
                d_id = int(ds_ids[run_start])
                runs.append(self.datasets[d_id].__getitems__(local_ids[run_start:k].tolist()))
                run_start = k
        return _merge_precollated_gen6_batches(runs)


def _np_to_tensor(arr: np.ndarray, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Zero-copy numpy -> torch conversion when contiguous & writable; copies only if read-only/strided."""
    if (not arr.flags.c_contiguous) or (not arr.flags.writeable):
        arr = np.array(arr, copy=True, order="C")
    t = torch.from_numpy(arr)
    if dtype is not None and t.dtype != dtype:
        t = t.to(dtype=dtype)
    return t


_VTX_SI_PRECOMPACT_KEYS: tuple[str, ...] = (
    "vtx_si_act_idx",
    "vtx_si_cl_idx",
    "vtx_si_cl_mask",
    "vtx_si_cl_ptr",
    "vtx_si_sp_idx",
    "vtx_si_ev_raw_ptr",
)


def _attach_vtx_si_precompact_cpu(obs_batch: dict[str, torch.Tensor]) -> None:
    """Precompute pure-observable active-vertex-Si gather indices on CPU (Gen7 ONLY).

    Eliminates ALL `torch.nonzero` / boolean-mask / `.item()` `cudaStreamSynchronize` stalls inside
    `PinpointGen6UnifiedNet._compact_active_si_subbatch` while preserving full `cl_*` tensors for
    Path 1 (`FastExitIPTIntermEncoder`). Strictly skipped unless `has_vtx_si_obs` is present.
    """
    if "has_vtx_si_obs" not in obs_batch or "batch_cl_ptr" not in obs_batch or "cl_plane" not in obs_batch:
        return
    has_vtx = obs_batch["has_vtx_si_obs"].to(dtype=torch.bool).cpu().numpy()
    cl_ptr = obs_batch["batch_cl_ptr"].to(dtype=torch.int64).cpu().numpy()
    bsz = int(has_vtx.shape[0])
    n_cl_tot = int(obs_batch["cl_plane"].shape[0])
    if int(cl_ptr.shape[0]) != bsz + 1:
        return

    counts_cl = np.maximum(cl_ptr[1:] - cl_ptr[:-1], 0)
    if int(counts_cl.sum()) != n_cl_tot:
        return

    # Verify ev_raw_ptr consistency before attaching pre-compacted subpixel indices
    raw_sp = obs_batch.get("raw_subpix_rcq")
    n_sp_tot = int(raw_sp.shape[0]) if isinstance(raw_sp, torch.Tensor) else 0
    ev_raw_t = obs_batch.get("ev_raw_ptr")
    if n_sp_tot > 0:
        if not isinstance(ev_raw_t, torch.Tensor) or int(ev_raw_t.shape[0]) != bsz + 1:
            return
        ev_sp_ptr = ev_raw_t.to(dtype=torch.int64).cpu().numpy()
        sp_diffs = ev_sp_ptr[1:] - ev_sp_ptr[:-1]
        if int(ev_sp_ptr[0]) != 0 or int(ev_sp_ptr[-1]) != n_sp_tot or bool(np.any(sp_diffs < 0)):
            return
    else:
        sp_diffs = np.zeros((bsz,), dtype=np.int64)

    act_idx = np.flatnonzero(has_vtx).astype(np.int64)
    n_act = int(act_idx.shape[0])
    if n_cl_tot > 0:
        cl_ev = np.repeat(np.arange(bsz, dtype=np.int64), counts_cl)
        cl_mask = has_vtx[cl_ev]
        cl_idx = np.flatnonzero(cl_mask).astype(np.int64)
    else:
        cl_mask = np.zeros((0,), dtype=np.bool_)
        cl_idx = np.zeros((0,), dtype=np.int64)

    act_cl_ptr = np.zeros((n_act + 1,), dtype=np.int64)
    if n_act > 0:
        np.cumsum(counts_cl[act_idx], out=act_cl_ptr[1:])

    if n_sp_tot > 0:
        sp_ev = np.repeat(np.arange(bsz, dtype=np.int64), sp_diffs)
        sp_idx = np.flatnonzero(has_vtx[sp_ev]).astype(np.int64)
    else:
        sp_idx = np.zeros((0,), dtype=np.int64)

    act_sp_ptr = np.zeros((n_act + 1,), dtype=np.int64)
    if n_act > 0:
        np.cumsum(sp_diffs[act_idx], out=act_sp_ptr[1:])

    obs_batch["vtx_si_act_idx"] = _np_to_tensor(act_idx, torch.int64)
    obs_batch["vtx_si_cl_idx"] = _np_to_tensor(cl_idx, torch.int64)
    obs_batch["vtx_si_cl_mask"] = _np_to_tensor(cl_mask, torch.bool)
    obs_batch["vtx_si_cl_ptr"] = _np_to_tensor(act_cl_ptr, torch.int64)
    obs_batch["vtx_si_sp_idx"] = _np_to_tensor(sp_idx, torch.int64)
    obs_batch["vtx_si_ev_raw_ptr"] = _np_to_tensor(act_sp_ptr, torch.int64)


class _PrecollatedGen6Batch:
    """Internal zero-overhead container returned by vectorized `Gen6MmapR3Dataset.__getitems__`
    and consumed directly by `collate_gen6_r3_varlen` / `collate_pure_ssl_mixed_batch`.
    """

    __slots__ = ("obs_batch", "meta_batch")

    def __init__(
        self,
        obs_batch: dict[str, torch.Tensor],
        meta_batch: dict[str, torch.Tensor],
    ) -> None:
        self.obs_batch = obs_batch
        self.meta_batch = meta_batch


def _merge_precollated_gen6_batches(
    batches: Sequence[_PrecollatedGen6Batch],
) -> _PrecollatedGen6Batch:
    """Merge multiple `_PrecollatedGen6Batch` instances in exact order (preserves CSR pointers & Gate-A)."""
    if len(batches) == 1:
        return batches[0]
    if len(batches) == 0:
        raise ValueError("Cannot merge empty sequence of precollated batches.")

    # Concatenate CSR pointers with exact cumulative offsets
    def _cat_ptr(ptrs: list[torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        out_parts = [ptrs[0].to(dtype=dtype)]
        offset = int(ptrs[0][-1].item())
        for p in ptrs[1:]:
            p_c = p.to(dtype=dtype)
            out_parts.append(p_c[1:] + offset)
            offset += int(p_c[-1].item())
        return torch.cat(out_parts, dim=0)

    obs0 = batches[0].obs_batch
    obs_merged: dict[str, torch.Tensor] = {}
    ptr_keys = {"bar_cu_seqlens": torch.int32, "batch_cl_ptr": torch.int64, "ev_raw_ptr": torch.int64}
    for k in obs0.keys():
        if k == "cl_raw_ptr" or k in _VTX_SI_PRECOMPACT_KEYS:
            continue
        if k in ptr_keys:
            obs_merged[k] = _cat_ptr([b.obs_batch[k] for b in batches], ptr_keys[k])
        else:
            obs_merged[k] = torch.cat([b.obs_batch[k] for b in batches], dim=0)
    obs_merged["cl_raw_ptr"] = derive_cl_raw_ptr(obs_merged["cl_morph_feat"])
    if "has_vtx_si_obs" in obs_merged:
        _attach_vtx_si_precompact_cpu(obs_merged)

    # Merge training metadata (strictly preserving fill defaults when mixing labeled + Pure-SSL batches!)
    scalar_defaults: dict[str, tuple[torch.dtype, Any]] = {
        "is_labeled_mc": (torch.bool, False),
        "label_4": (torch.int64, -1),
        "y4": (torch.int64, -1),
        "label_7": (torch.int64, -1),
        "bg_proc_id": (torch.int64, -1),
        "tau_branch": (torch.int64, -1),
        "tau_branch_valid": (torch.bool, False),
        "charm_flag": (torch.int64, 0),
        "is_w184": (torch.bool, False),
        "region_true_id": (torch.int64, -1),
        "has_true_sv": (torch.bool, False),
        "true_sv_valid": (torch.bool, False),
        "has_semilep_charm_nu": (torch.bool, False),
        "true_n_pi0": (torch.int64, -1),
        "sig44_label": (torch.int64, -1),
        "true_e_vis_gev": (torch.float32, 0.0),
        "true_e_had_gev": (torch.float32, 0.0),
        "true_e_lep_gev": (torch.float32, 0.0),
        "true_pt_miss_gev": (torch.float32, 0.0),
        "true_nomad_cos_philH": (torch.float32, 0.0),
        "init_e_gev": (torch.float32, 0.0),
        "tau_decay_L3d_mm": (torch.float32, -1.0),
        "ht_weight": (torch.float32, 1.0),
        "pos_idx": (torch.int64, -1),
        "regime_obs_id": (torch.int64, 2),
        "has_front30_obs": (torch.bool, False),
        "mc_provenance_id": (torch.uint8, 0),
    }
    vec_dims: dict[str, int] = {
        "vertex_xyz_mm": 3,
        "true_pv_xyz_mm": 3,
        "true_sv_xyz_mm": 3,
        "true_p_vis_gev": 3,
        "rn_log_u7": 7,
    }
    varlen_bar_defaults: dict[str, tuple[torch.dtype, Any]] = {
        "bar_true_edep_mev": (torch.float32, -1.0),
    }
    varlen_cl_defaults: dict[str, tuple[torch.dtype, Any]] = {
        "pix_origin": (torch.uint8, 255),
        "pix_dom_tid": (torch.int32, 0),
        "pix_parent_tid": (torch.int32, -1),
        "pix_dom_pdg": (torch.int32, 0),
    }

    all_meta_keys: set[str] = set().union(*(b.meta_batch.keys() for b in batches))
    meta_merged: dict[str, torch.Tensor] = {}
    for k in sorted(all_meta_keys):
        if k in scalar_defaults:
            dt, fill = scalar_defaults[k]
            parts = [
                b.meta_batch[k].to(dtype=dt)
                if k in b.meta_batch
                else torch.full((int(b.obs_batch["o_route"].shape[0]),), fill, dtype=dt)
                for b in batches
            ]
            meta_merged[k] = torch.cat(parts, dim=0)
        elif k in vec_dims:
            dim = vec_dims[k]
            parts = [
                b.meta_batch[k].to(dtype=torch.float32)
                if k in b.meta_batch
                else torch.zeros((int(b.obs_batch["o_route"].shape[0]), dim), dtype=torch.float32)
                for b in batches
            ]
            meta_merged[k] = torch.cat(parts, dim=0)
        elif k in varlen_bar_defaults:
            dt, fill = varlen_bar_defaults[k]
            parts = [
                b.meta_batch[k].to(dtype=dt)
                if k in b.meta_batch
                else torch.full((int(b.obs_batch["bar_pe_sat"].shape[0]),), fill, dtype=dt)
                for b in batches
            ]
            meta_merged[k] = torch.cat(parts, dim=0)
        elif k in varlen_cl_defaults:
            dt, fill = varlen_cl_defaults[k]
            parts = [
                b.meta_batch[k].to(dtype=dt)
                if k in b.meta_batch
                else torch.full((int(b.obs_batch["cl_plane"].shape[0]),), fill, dtype=dt)
                for b in batches
            ]
            meta_merged[k] = torch.cat(parts, dim=0)
        else:
            if all(k in b.meta_batch for b in batches):
                meta_merged[k] = torch.cat([b.meta_batch[k] for b in batches], dim=0)
    return _PrecollatedGen6Batch(obs_merged, meta_merged)


def _build_global_feat_clean_batch_np(
    n_cl_ev: np.ndarray,
    n_bars_ev: np.ndarray,
    n_sat_ev: np.ndarray,
    pe_sum_ev: np.ndarray,
    front_pe_ev: np.ndarray,
    first_st_ev: np.ndarray,
    first_pl_ev: np.ndarray,
    n_coinc_ev: np.ndarray,
    dmip_frac_ev: np.ndarray,
    v_anchor_mm: np.ndarray,
    spec_feat_10: np.ndarray,
    plane_counts: np.ndarray,
    sim_diff_um: np.ndarray,
    prov_id: np.ndarray,
) -> np.ndarray:
    """Vectorized batch construction of 23-dim `global_feat_clean (B, 23) float32`
    matching `_build_global_feat_clean_np` identically.
    """
    bsz = int(n_cl_ev.shape[0])
    feat = np.zeros((bsz, 23), dtype=np.float32)
    feat[:, 0] = np.log1p(np.maximum(0.0, n_cl_ev.astype(np.float64))) / 10.0
    feat[:, 1] = np.log1p(np.maximum(0.0, n_bars_ev.astype(np.float64))) / 8.0
    feat[:, 2] = np.log1p(np.maximum(0.0, n_sat_ev.astype(np.float64))) / 5.0
    feat[:, 3] = np.log1p(np.maximum(0.0, pe_sum_ev.astype(np.float64))) / 14.0
    feat[:, 4] = np.log1p(np.maximum(0.0, front_pe_ev.astype(np.float64))) / 12.0
    feat[:, 5] = (first_st_ev.astype(np.float64) / 54.0).astype(np.float32)
    feat[:, 6] = (first_pl_ev.astype(np.float64) / 15.0).astype(np.float32)
    feat[:, 7] = (n_coinc_ev.astype(np.float64) / 6.0).astype(np.float32)
    feat[:, 8] = dmip_frac_ev.astype(np.float32)
    feat[:, 9] = (v_anchor_mm[:, 0].astype(np.float64) / 200.0).astype(np.float32)
    feat[:, 10] = (v_anchor_mm[:, 1].astype(np.float64) / 200.0).astype(np.float32)
    feat[:, 11] = ((v_anchor_mm[:, 2].astype(np.float64) + 2350.0) / 700.0).astype(np.float32)
    feat[:, 12] = (np.sum(plane_counts[:, :6] > 0, axis=1).astype(np.float64) / 6.0).astype(np.float32)
    feat[:, 13] = (np.sum(plane_counts[:, 6:12] > 0, axis=1).astype(np.float64) / 6.0).astype(np.float32)
    feat[:, 14] = (np.sum(plane_counts[:, 12:15] > 0, axis=1).astype(np.float64) / 3.0).astype(np.float32)
    feat[:, 15] = np.log1p(np.sum(plane_counts[:, :6], axis=1).astype(np.float64)) / 10.0
    feat[:, 16] = np.log1p(np.sum(plane_counts[:, 6:12], axis=1).astype(np.float64)) / 10.0
    feat[:, 17] = np.log1p(np.sum(plane_counts[:, 12:15], axis=1).astype(np.float64)) / 8.0
    feat[:, 18] = spec_feat_10[:, 0].astype(np.float32)
    feat[:, 19] = spec_feat_10[:, 3].astype(np.float32)
    feat[:, 20] = spec_feat_10[:, 4].astype(np.float32)
    feat[:, 21] = (sim_diff_um.astype(np.float64) / 5.0).astype(np.float32)
    feat[:, 22] = prov_id.astype(np.float32)
    return feat


def _to_writable_tensor(arr: Any, dtype: torch.dtype) -> torch.Tensor:
    """Convert numpy array (including read-only memmap slices) into a writable torch tensor cleanly."""
    if isinstance(arr, torch.Tensor):
        return arr.to(dtype=dtype)
    np_arr = np.asarray(arr)
    if not np_arr.flags.writeable:
        np_arr = np_arr.copy()
    return torch.as_tensor(np_arr, dtype=dtype)


def collate_gen6_r3_varlen(
    samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
    *,
    return_meta: bool = True,
    scatter_cal_grid: bool = False,
) -> tuple[Gen6ObservableBatch, dict[str, torch.Tensor]] | Gen6ObservableBatch:
    """Zero-truncation varlen collation for `Gen6MmapR3Dataset` (supports `35,000+` clusters/event!).

    Fast-path: when `samples` is a `_PrecollatedGen6Batch` produced by vectorized
    `Gen6MmapR3Dataset.__getitems__`, skips per-event dict unpacking & copies completely.
    Derives batch-local `cl_raw_ptr` on the fly via `derive_cl_raw_ptr(cl_morph_feat)`
    and enforces Gate-A purity on `obs_batch` (ZERO truth keys, `rn_log_u7`, or `pos_idx`).
    """
    if isinstance(samples, _PrecollatedGen6Batch):
        obs_batch = samples.obs_batch
        meta_out = samples.meta_batch
        if scatter_cal_grid and "scint_pe_grid" not in obs_batch:
            pe_g, tm_g, val_g = scatter_bar_csr_to_dense_3d(
                obs_batch["bar_pe_sat"],
                obs_batch["bar_time_ns"],
                obs_batch["bar_station"],
                obs_batch["bar_view_idx"],
                obs_batch["bar_cu_seqlens"],
                view_idx_encoding="linear40",
            )
            obs_batch = dict(obs_batch)
            obs_batch["scint_pe_grid"] = pe_g
            obs_batch["scint_time_grid"] = tm_g
            obs_batch["scint_valid_grid"] = val_g
        assert_pure_observable_batch(obs_batch)
        if not return_meta:
            return obs_batch  # type: ignore[return-value]
        return obs_batch, meta_out  # type: ignore[return-value]

    bsz = len(samples)
    if bsz == 0:
        raise ValueError("Cannot collate empty batch.")

    bar_pe_l, bar_tm_l, bar_st_l, bar_vi_l = [], [], [], []
    bar_cu = [0]
    cl_pl_l, cl_col_l, cl_row_l, cl_morph_l, subpix_l = [], [], [], [], []
    cl_ptr = [0]
    ev_raw_ptr = [0]

    for obs, _ in samples:
        b_pe = _to_writable_tensor(obs["bar_pe_sat"], dtype=torch.float32)
        bar_pe_l.append(b_pe)
        bar_tm_l.append(_to_writable_tensor(obs["bar_time_ns"], dtype=torch.float32))
        bar_st_l.append(_to_writable_tensor(obs["bar_station"], dtype=torch.uint8))
        bar_vi_l.append(_to_writable_tensor(obs["bar_view_idx"], dtype=torch.uint8))
        bar_cu.append(bar_cu[-1] + int(b_pe.shape[0]))

        c_pl = _to_writable_tensor(obs["cl_plane"], dtype=torch.uint8)
        cl_pl_l.append(c_pl)
        cl_col_l.append(_to_writable_tensor(obs["cl_peak_col"], dtype=torch.uint16))
        cl_row_l.append(_to_writable_tensor(obs["cl_peak_row"], dtype=torch.uint16))
        cl_morph_l.append(_to_writable_tensor(obs["cl_morph_feat"], dtype=torch.float32).reshape(-1, 8))
        cl_ptr.append(cl_ptr[-1] + int(c_pl.shape[0]))

        sp = _to_writable_tensor(obs["raw_subpix_rcq"], dtype=torch.float32).reshape(-1, 3)
        subpix_l.append(sp)
        ev_raw_ptr.append(ev_raw_ptr[-1] + int(sp.shape[0]))

    cl_morph_cat = torch.cat(cl_morph_l, dim=0) if cl_morph_l else torch.empty((0, 8), dtype=torch.float32)
    bar_pe_cat = torch.cat(bar_pe_l, dim=0) if bar_pe_l else torch.empty(0, dtype=torch.float32)
    bar_tm_cat = torch.cat(bar_tm_l, dim=0) if bar_tm_l else torch.empty(0, dtype=torch.float32)
    bar_st_cat = torch.cat(bar_st_l, dim=0) if bar_st_l else torch.empty(0, dtype=torch.uint8)
    bar_vi_cat = torch.cat(bar_vi_l, dim=0) if bar_vi_l else torch.empty(0, dtype=torch.uint8)
    bar_cu_t = torch.tensor(bar_cu, dtype=torch.int32)

    obs_batch: dict[str, torch.Tensor] = {
        "bar_pe_sat": bar_pe_cat,
        "bar_time_ns": bar_tm_cat,
        "bar_station": bar_st_cat,
        "bar_view_idx": bar_vi_cat,
        "bar_cu_seqlens": bar_cu_t,
        "cl_plane": torch.cat(cl_pl_l, dim=0) if cl_pl_l else torch.empty(0, dtype=torch.uint8),
        "cl_peak_col": torch.cat(cl_col_l, dim=0) if cl_col_l else torch.empty(0, dtype=torch.uint16),
        "cl_peak_row": torch.cat(cl_row_l, dim=0) if cl_row_l else torch.empty(0, dtype=torch.uint16),
        "cl_morph_feat": cl_morph_cat,
        "batch_cl_ptr": torch.tensor(cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": torch.cat(subpix_l, dim=0) if subpix_l else torch.empty((0, 3), dtype=torch.float32),
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "cl_raw_ptr": derive_cl_raw_ptr(cl_morph_cat),
        "sim_diffusion_um": torch.tensor([float(o["sim_diffusion_um"]) for o, _ in samples], dtype=torch.float32),
        "spec_xy_mm": torch.stack([_to_writable_tensor(o["spec_xy_mm"], dtype=torch.float32) for o, _ in samples], dim=0),
        "spec_station": torch.stack([_to_writable_tensor(o["spec_station"], dtype=torch.uint8) for o, _ in samples], dim=0),
        "spec_valid": torch.stack([_to_writable_tensor(o["spec_valid"], dtype=torch.bool) for o, _ in samples], dim=0),
        "spec_feat_clean": torch.stack([_to_writable_tensor(o["spec_feat_clean"], dtype=torch.float32) for o, _ in samples], dim=0),
        "global_feat_clean": torch.stack([_to_writable_tensor(o["global_feat_clean"], dtype=torch.float32) for o, _ in samples], dim=0),
        "o_route": torch.stack([_to_writable_tensor(o["o_route"], dtype=torch.float32) for o, _ in samples], dim=0),
        "v_anchor_mm": torch.stack([_to_writable_tensor(o["v_anchor_mm"], dtype=torch.float32) for o, _ in samples], dim=0),
        "regime_obs_id": torch.tensor([int(o["regime_obs_id"]) for o, _ in samples], dtype=torch.int64),
        "has_si_obs": torch.tensor([bool(o["has_si_obs"]) for o, _ in samples], dtype=torch.bool),
        "mc_provenance_id": torch.tensor([int(o["mc_provenance_id"]) for o, _ in samples], dtype=torch.uint8),
        "bar_pe_is_saturated": torch.tensor([bool(o.get("bar_pe_is_saturated", True)) for o, _ in samples], dtype=torch.bool),
        "pix_enc_applied_e": torch.tensor([float(o.get("pix_enc_applied_e", 10.0)) for o, _ in samples], dtype=torch.float32),
    }
    if all("has_vtx_si_obs" in o for o, _ in samples):
        obs_batch["has_vtx_si_obs"] = torch.tensor([bool(o["has_vtx_si_obs"]) for o, _ in samples], dtype=torch.bool)
    if all("has_downstream_si_obs" in o for o, _ in samples):
        obs_batch["has_downstream_si_obs"] = torch.tensor([bool(o["has_downstream_si_obs"]) for o, _ in samples], dtype=torch.bool)
    if all("first_real_st" in o for o, _ in samples):
        obs_batch["first_real_st"] = torch.tensor([int(o["first_real_st"]) for o, _ in samples], dtype=torch.int64)
    if all("anchor_aniso_feat" in o for o, _ in samples):
        obs_batch["anchor_aniso_feat"] = torch.stack(
            [_to_writable_tensor(o["anchor_aniso_feat"], dtype=torch.float32) for o, _ in samples], dim=0
        )
    if "has_vtx_si_obs" in obs_batch:
        _attach_vtx_si_precompact_cpu(obs_batch)

    if scatter_cal_grid:
        pe_g, tm_g, val_g = scatter_bar_csr_to_dense_3d(
            bar_pe_cat, bar_tm_cat, bar_st_cat, bar_vi_cat, bar_cu_t, view_idx_encoding="linear40"
        )
        obs_batch["scint_pe_grid"] = pe_g
        obs_batch["scint_time_grid"] = tm_g
        obs_batch["scint_valid_grid"] = val_g

    assert_pure_observable_batch(obs_batch)
    if not return_meta:
        return obs_batch  # type: ignore[return-value]

    # Assemble training-only metadata strictly OUTSIDE `obs_batch`
    is_lab = torch.tensor([bool(m.get("is_labeled_mc", False)) for _, m in samples], dtype=torch.bool)
    meta_out: dict[str, torch.Tensor] = {"is_labeled_mc": is_lab}

    # Verify unlabeled Pure-SSL (r==14) items carried ZERO truth entries
    for idx_s, (_, m) in enumerate(samples):
        if not bool(m.get("is_labeled_mc", False)):
            bad_ssl = [k for k in m.keys() if is_forbidden_truth_key(k)]
            if bad_ssl:
                raise SealViolationError(
                    f"Pure-SSL sample {idx_s} in mixed batch contains forbidden truth keys: {bad_ssl}"
                )

    scalar_truth_specs: tuple[tuple[str, torch.dtype, Any], ...] = (
        ("label_4", torch.int64, -1),
        ("y4", torch.int64, -1),
        ("label_7", torch.int64, -1),
        ("bg_proc_id", torch.int64, -1),
        ("tau_branch", torch.int64, -1),
        ("tau_branch_valid", torch.bool, False),
        ("charm_flag", torch.int64, 0),
        ("is_w184", torch.bool, False),
        ("region_true_id", torch.int64, -1),
        ("has_true_sv", torch.bool, False),
        ("true_sv_valid", torch.bool, False),
        ("has_semilep_charm_nu", torch.bool, False),
        ("true_n_pi0", torch.int64, -1),
        ("sig44_label", torch.int64, -1),
        ("true_e_vis_gev", torch.float32, 0.0),
        ("true_e_had_gev", torch.float32, 0.0),
        ("true_e_lep_gev", torch.float32, 0.0),
        ("true_pt_miss_gev", torch.float32, 0.0),
        ("true_nomad_cos_philH", torch.float32, 0.0),
        ("init_e_gev", torch.float32, 0.0),
        ("tau_decay_L3d_mm", torch.float32, -1.0),
        ("ht_weight", torch.float32, 1.0),
        ("pos_idx", torch.int64, -1),
        ("regime_obs_id", torch.int64, 2),
        ("has_front30_obs", torch.bool, False),
        ("mc_provenance_id", torch.uint8, 0),
    )
    present_keys = set().union(*(m.keys() for _, m in samples))
    for k, dt, fill in scalar_truth_specs:
        if k in present_keys:
            vals = [
                (
                    bool(m[k])
                    if isinstance(m.get(k), np.bool_)
                    else (m[k].item() if isinstance(m.get(k), np.ndarray) and m[k].ndim == 0 else m.get(k, fill))
                )
                for _, m in samples
            ]
            meta_out[k] = torch.tensor(vals, dtype=dt)
    if "sig44_label" in meta_out:
        s44_t = meta_out["sig44_label"]
        meta_out["sig44_label"] = torch.where((s44_t == 255) | (s44_t < 0) | (s44_t >= 44), torch.full_like(s44_t, -1), s44_t)
    if "label_4" in meta_out and "y4" not in meta_out:
        meta_out["y4"] = meta_out["label_4"]

    for vk, dim in (
        ("vertex_xyz_mm", 3),
        ("true_pv_xyz_mm", 3),
        ("true_sv_xyz_mm", 3),
        ("true_p_vis_gev", 3),
        ("rn_log_u7", 7),
    ):
        if vk in present_keys:
            rows = [
                _to_writable_tensor(m[vk], dtype=torch.float32)
                if vk in m
                else torch.zeros(dim, dtype=torch.float32)
                for _, m in samples
            ]
            meta_out[vk] = torch.stack(rows, dim=0)

    if "bar_true_edep_mev" in present_keys:
        bar_parts = []
        for (o, m) in samples:
            n_b = int(len(o["bar_pe_sat"]))
            if "bar_true_edep_mev" in m:
                bt = _to_writable_tensor(m["bar_true_edep_mev"], dtype=torch.float32).reshape(-1)
                if int(bt.shape[0]) != n_b:
                    raise ValueError(
                        f"bar_true_edep_mev length {int(bt.shape[0])} != bar_pe_sat length {n_b}"
                    )
                bar_parts.append(bt)
            else:
                bar_parts.append(torch.full((n_b,), -1.0, dtype=torch.float32))
        meta_out["bar_true_edep_mev"] = torch.cat(bar_parts, dim=0) if bar_parts else torch.empty(0, dtype=torch.float32)

    for ck, dt, fill in (
        ("pix_origin", torch.uint8, 255),
        ("pix_dom_tid", torch.int32, 0),
        ("pix_parent_tid", torch.int32, -1),
        ("pix_dom_pdg", torch.int32, 0),
    ):
        if ck in present_keys:
            parts = []
            for (o, m) in samples:
                n_c = int(len(o["cl_plane"]))
                if ck in m:
                    ct = _to_writable_tensor(m[ck], dtype=dt).reshape(-1)
                    if int(ct.shape[0]) != n_c:
                        raise ValueError(
                            f"{ck} length {int(ct.shape[0])} != cl_plane length {n_c}"
                        )
                    parts.append(ct)
                else:
                    parts.append(torch.full((n_c,), fill, dtype=dt))
            meta_out[ck] = torch.cat(parts, dim=0) if parts else torch.empty(0, dtype=dt)

    return obs_batch, meta_out  # type: ignore[return-value]


class PureSSLMixedBatchSampler(Sampler[list[tuple[int, int]]]):
    """Mixed-batch sampler yielding `(source_id, index)` pairs: `n_labeled` from `Gen6-Train (r=0..9)`
    (`source_id=0`) + `n_ssl` from `Gen6-Pure-SSL (r=14)` (`source_id=1`), default `192 + 64 = 256`.
    """

    def __init__(
        self,
        n_labeled_total: int,
        n_ssl_total: int,
        *,
        n_labeled_per_batch: int = 192,
        n_ssl_per_batch: int = 64,
        seed: int = 20260601,
    ) -> None:
        if n_labeled_total <= 0 or n_ssl_total <= 0:
            raise ValueError("Both labeled and Pure-SSL pools must be non-empty.")
        self.n_labeled_total = int(n_labeled_total)
        self.n_ssl_total = int(n_ssl_total)
        self.n_labeled_per_batch = int(n_labeled_per_batch)
        self.n_ssl_per_batch = int(n_ssl_per_batch)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return max(1, self.n_labeled_total // self.n_labeled_per_batch)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        lab_perm = rng.permutation(self.n_labeled_total)
        ssl_perm = rng.permutation(self.n_ssl_total)
        n_batches = len(self)
        ssl_pos = 0
        for b in range(n_batches):
            l0 = b * self.n_labeled_per_batch
            l_idx = lab_perm[l0 : l0 + self.n_labeled_per_batch]
            if len(l_idx) < self.n_labeled_per_batch:
                extra = rng.integers(0, self.n_labeled_total, size=self.n_labeled_per_batch - len(l_idx))
                l_idx = np.concatenate([l_idx, extra])
            s_idx = []
            for _ in range(self.n_ssl_per_batch):
                if ssl_pos >= self.n_ssl_total:
                    ssl_perm = rng.permutation(self.n_ssl_total)
                    ssl_pos = 0
                s_idx.append(int(ssl_perm[ssl_pos]))
                ssl_pos += 1
            yield [(0, int(i)) for i in l_idx.tolist()] + [(1, j) for j in s_idx]


class RegimeObservableOversampler(Sampler[int]):
    """Picklable pure-observable regime oversampler preserving exact Bayes posterior P(y|x).

    Reads ONLY pure-observable `regime_obs_id` (NEVER truth labels!) from `Gen6MmapR3Dataset`
    shards (or an explicit 1D `regime_obs_id` array). Because sampling weight depends strictly
    on observable `x` (`regime_obs_id`), the conditional class posterior `P(y|x)` is invariant
    with `rn_log_u7 == 0`!

    Default replication per epoch:
      - `Front30_obs (reg == 0)`: `3.0x`
      - `Interm150_obs (reg == 1)`: `1.0x`
      - `ScintOnly_obs (reg == 2)`: `1.0x`
      - `InBore_obs (reg == 3)`: `1.5x` (1 full pass + 0.5 epoch-seeded random draw without replacement)
    """

    def __init__(
        self,
        dataset_or_regime_ids: Gen6MmapR3Dataset | np.ndarray | Sequence[int],
        *,
        front30_mult: float = 3.0,
        interm_mult: float = 1.0,
        scintonly_mult: float = 1.0,
        inbore_mult: float = 1.5,
        seed: int = 20260601,
    ) -> None:
        self.front30_mult = float(front30_mult)
        self.interm_mult = float(interm_mult)
        self.scintonly_mult = float(scintonly_mult)
        self.inbore_mult = float(inbore_mult)
        self.seed = int(seed)
        self._epoch = 0

        if isinstance(dataset_or_regime_ids, (Gen6MmapR3Dataset, Gen6ShardConcatDataset)):
            reg_parts: list[np.ndarray] = []
            for shard in dataset_or_regime_ids._shards:
                arrs = shard.arrays
                if "regime_obs_id" in arrs:
                    reg_parts.append(np.asarray(arrs["regime_obs_id"], dtype=np.int8))
                elif "o_route" in arrs:
                    o_r = np.asarray(arrs["o_route"], dtype=np.float32)
                    reg_s = np.where(
                        o_r[:, 0] > 0.5,
                        0,
                        np.where(o_r[:, 3] > 0.5, 3, np.where(o_r[:, 1] > 0.5, 1, 2)),
                    ).astype(np.int8)
                    reg_parts.append(reg_s)
                else:
                    reg_parts.append(np.full(shard.n_events, 2, dtype=np.int8))
            reg_all = np.concatenate(reg_parts, axis=0) if reg_parts else np.empty(0, dtype=np.int8)
        else:
            reg_all = np.asarray(dataset_or_regime_ids, dtype=np.int8).reshape(-1)

        reg_clamped = np.clip(reg_all, 0, 3)
        self._idx_by_reg: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            np.nonzero(reg_clamped == 0)[0].astype(np.int64),
            np.nonzero(reg_clamped == 1)[0].astype(np.int64),
            np.nonzero(reg_clamped == 2)[0].astype(np.int64),
            np.nonzero(reg_clamped == 3)[0].astype(np.int64),
        )
        self._mults: tuple[float, float, float, float] = (
            self.front30_mult,
            self.interm_mult,
            self.scintonly_mult,
            self.inbore_mult,
        )
        total = 0
        for idx_r, m_r in zip(self._idx_by_reg, self._mults):
            n_r = int(len(idx_r))
            if n_r == 0 or m_r <= 0.0:
                continue
            k_full = int(math.floor(m_r))
            n_frac = min(n_r, max(0, int(round((m_r - k_full) * n_r))))
            total += k_full * n_r + n_frac
        self._length = int(total)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        if self._length == 0:
            return iter(())
        rng = np.random.default_rng(self.seed + self._epoch)
        parts: list[np.ndarray] = []
        for idx_r, m_r in zip(self._idx_by_reg, self._mults):
            n_r = int(len(idx_r))
            if n_r == 0 or m_r <= 0.0:
                continue
            k_full = int(math.floor(m_r))
            if k_full > 0:
                parts.append(np.tile(idx_r, k_full))
            n_frac = min(n_r, max(0, int(round((m_r - k_full) * n_r))))
            if n_frac > 0:
                parts.append(rng.choice(idx_r, size=n_frac, replace=False))
        all_idx = np.concatenate(parts, axis=0)
        rng.shuffle(all_idx)
        return iter(all_idx.tolist())


def collate_pure_ssl_mixed_batch(
    labeled_samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
    ssl_samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
    *,
    scatter_cal_grid: bool = False,
) -> tuple[Gen6ObservableBatch, dict[str, torch.Tensor]]:
    """Collate labeled MC (`r in 0..9`) and unlabeled Pure-SSL (`r == 14`) into one mixed batch."""
    if isinstance(labeled_samples, _PrecollatedGen6Batch) or isinstance(ssl_samples, _PrecollatedGen6Batch):
        if isinstance(labeled_samples, _PrecollatedGen6Batch):
            lab_obs = labeled_samples.obs_batch
            lab_meta = dict(labeled_samples.meta_batch)
        else:
            lab_obs, lab_meta = collate_gen6_r3_varlen(
                labeled_samples, return_meta=True, scatter_cal_grid=False
            )  # type: ignore[misc]
            lab_meta = dict(lab_meta)
        lab_meta["is_labeled_mc"] = torch.ones((int(lab_obs["o_route"].shape[0]),), dtype=torch.bool)

        if isinstance(ssl_samples, _PrecollatedGen6Batch):
            assert_pure_ssl_zero_truth(ssl_samples.obs_batch.keys())
            assert_pure_ssl_zero_truth(k for k in ssl_samples.meta_batch.keys() if k != "is_labeled_mc")
            ssl_obs = ssl_samples.obs_batch
        else:
            cleaned_ssl_seq: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
            for obs, meta in ssl_samples:
                assert_pure_ssl_zero_truth(obs.keys())
                assert_pure_ssl_zero_truth(k for k in meta.keys() if k != "is_labeled_mc")
                cleaned_ssl_seq.append((obs, {"is_labeled_mc": False}))
            ssl_obs, _ = collate_gen6_r3_varlen(
                cleaned_ssl_seq, return_meta=True, scatter_cal_grid=False
            )  # type: ignore[misc]
        ssl_meta = {"is_labeled_mc": torch.zeros((int(ssl_obs["o_route"].shape[0]),), dtype=torch.bool)}

        merged = _merge_precollated_gen6_batches(
            [
                _PrecollatedGen6Batch(lab_obs, lab_meta),
                _PrecollatedGen6Batch(ssl_obs, ssl_meta),
            ]
        )
        return collate_gen6_r3_varlen(
            merged,
            return_meta=True,
            scatter_cal_grid=scatter_cal_grid,
        )  # type: ignore[return-value]

    cleaned_ssl: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for obs, meta in ssl_samples:
        assert_pure_ssl_zero_truth(obs.keys())
        assert_pure_ssl_zero_truth(k for k in meta.keys() if k != "is_labeled_mc")
        cleaned_ssl.append((obs, {"is_labeled_mc": False}))
    labeled_tagged = [(obs, {**dict(meta), "is_labeled_mc": True}) for obs, meta in labeled_samples]
    return collate_gen6_r3_varlen(
        labeled_tagged + cleaned_ssl,
        return_meta=True,
        scatter_cal_grid=scatter_cal_grid,
    )  # type: ignore[return-value]


def generate_k5_chunk_modulo_oof_splits(
    chunk_ids: np.ndarray | Sequence[int],
) -> list[dict[str, Any]]:
    """Generate exact $K=5$ chunk-modulo (`r_mod20`) Out-of-Fold splits over `Gen6-Train (r in 0..9)`.

    Folds partition `r in 0..9` into `{0,1}, {2,3}, {4,5}, {6,7}, {8,9}` and strictly assert:
      - No chunk has `r >= 10` (blocks `Screen`, `Val`, `Holdout`, `SSL`, and sealed `r>=16`).
      - Zero chunk overlap between train and validation sets in every fold (`oof_overlap == 0`).
      - Exact disjoint union of all 5 validation folds covers 100% of input events.
    """
    cids = np.asarray(chunk_ids, dtype=np.int64)
    if cids.ndim != 1:
        raise ValueError(f"chunk_ids must be 1D, got shape {cids.shape}")
    r_mod = cids % 20
    if np.any((cids < 0) | (r_mod >= 10)):
        bad_r = sorted(set(r_mod[(cids < 0) | (r_mod >= 10)].tolist()))
        raise SealViolationError(
            f"K=5 OOF splitter strictly permits Gen6-Train r_mod20 in 0..9; found forbidden r={bad_r}."
        )

    folds: list[dict[str, Any]] = []
    seen_val_indices: list[np.ndarray] = []
    for k, val_moduli in enumerate(K5_OOF_VAL_MODULI):
        is_val = np.isin(r_mod, val_moduli)
        val_idx = np.nonzero(is_val)[0]
        train_idx = np.nonzero(~is_val)[0]
        train_chunks = set(cids[train_idx].tolist())
        val_chunks = set(cids[val_idx].tolist())
        overlap = train_chunks & val_chunks
        assert len(overlap) == 0, f"K=5 OOF fold {k} chunk overlap detected: {sorted(overlap)}"
        seen_val_indices.append(val_idx)
        folds.append({
            "fold": k,
            "val_moduli": val_moduli,
            "train_moduli": tuple(r for r in range(10) if r not in val_moduli),
            "train_indices": train_idx,
            "val_indices": val_idx,
            "train_chunks": sorted(train_chunks),
            "val_chunks": sorted(val_chunks),
            "oof_overlap": 0,
        })

    all_val = np.sort(np.concatenate(seen_val_indices)) if seen_val_indices else np.empty(0, dtype=np.int64)
    assert len(all_val) == len(cids) and np.array_equal(all_val, np.arange(len(cids))), (
        "K=5 OOF validation folds must form an exact disjoint partition of all events."
    )
    return folds


def apply_zero_leakage_online_mask(
    batch: Gen6ObservableBatch,
    *,
    masked_si_planes: torch.Tensor | None = None,     # (B, 15) bool: True = MASKED (hidden!)
    masked_cal_stations: torch.Tensor | None = None,  # (B, 54) bool: True = MASKED (hidden!)
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
    gen7_anchor_routing: bool | None = None,
    gen74_elliptical_anchor: bool | None = None,
) -> Gen6ObservableBatch:
    """Strict anti-masking-leakage operator $\\Pi_M(X)$ for Phase-0C `SRD-PixelJEPA` & `SuperJEPA`.

    Physically deletes all masked silicon plane clusters (and their `raw_subpix_rcq` entries)
    and all masked calorimeter bars, then **online-recomputes** `v_anchor_mm`, `o_route`,
    `global_feat_clean`, `has_si_obs`, `regime_obs_id`, `batch_cl_ptr`, `ev_raw_ptr`,
    `cl_raw_ptr`, `bar_cu_seqlens`, and dense `scint_*_grid` (if present) strictly from the
    visible subset. Mutating any masked silicon plane or masked calorimeter station leaves
    every returned tensor bit-for-bit identical (`max_abs_diff == 0.0`).
    """
    assert_pure_observable_batch(batch)
    out: dict[str, Any] = dict(batch)
    for _pk in _VTX_SI_PRECOMPACT_KEYS:
        out.pop(_pk, None)

    bsz = int(batch["o_route"].shape[0])
    device = batch["o_route"].device

    px_min = -0.5 * PIXEL_DET_WIDTH_MM
    py_min = -12.0 - 0.5 * PIXEL_DET_HEIGHT_MM
    pix_z_t, st_z_t, bar_x_t, bar_y_t, s_inter_t = _get_geom_tensors(device)

    # 1. Physically filter masked silicon clusters & their raw_subpix_rcq slices
    cl_plane = batch["cl_plane"]
    cl_col = batch["cl_peak_col"]
    cl_row = batch["cl_peak_row"]
    cl_morph = batch["cl_morph_feat"]
    cl_ptr = batch["batch_cl_ptr"].to(torch.int64)
    raw_sp = batch["raw_subpix_rcq"]
    cl_raw_ptr = derive_cl_raw_ptr(cl_morph)

    n_cl_tot = int(cl_plane.shape[0])
    n_ptr_slots = int(cl_ptr.shape[0]) - 1
    if n_cl_tot > 0:
        counts_cl = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
        if "active_si_idx" in batch and n_ptr_slots != bsz:
            act_ev_map = batch["active_si_idx"].to(device=device, dtype=torch.int64)[:n_ptr_slots]
        elif n_ptr_slots == bsz:
            act_ev_map = torch.arange(bsz, device=device, dtype=torch.int64)
        else:
            # Compacted pointer without explicit active_si_idx: derive from has_si_obs when available
            if "has_si_obs" in batch:
                act_ev_map = torch.nonzero(batch["has_si_obs"].to(device=device, dtype=torch.bool), as_tuple=False).squeeze(-1)[:n_ptr_slots]
            else:
                act_ev_map = torch.arange(n_ptr_slots, device=device, dtype=torch.int64).clamp_max(max(bsz - 1, 0))
        cl_ev = torch.repeat_interleave(act_ev_map, counts_cl, output_size=n_cl_tot)
        if masked_si_planes is not None:
            m_si = masked_si_planes.to(device=device, dtype=torch.bool)
            keep_cl = ~m_si[cl_ev, cl_plane.to(torch.int64).clamp(0, N_PLANES_GEN6 - 1)]
        else:
            keep_cl = torch.ones(n_cl_tot, device=device, dtype=torch.bool)

        new_cl_plane = cl_plane[keep_cl]
        # PyTorch 2.7 lacks boolean index_cpu for uint16; zero-copy int16 view preserves exact bits!
        new_cl_col = cl_col.view(torch.int16)[keep_cl].view(torch.uint16) if cl_col.dtype == torch.uint16 else cl_col[keep_cl]
        new_cl_row = cl_row.view(torch.int16)[keep_cl].view(torch.uint16) if cl_row.dtype == torch.uint16 else cl_row[keep_cl]
        new_cl_morph = cl_morph[keep_cl]
        new_cl_ev = cl_ev[keep_cl]

        # Recompute full (B+1,) batch_cl_ptr from kept clusters (unifies compacted & full-batch inputs)
        new_counts_cl = torch.bincount(new_cl_ev, minlength=bsz)
        new_cl_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
        torch.cumsum(new_counts_cl, dim=0, out=new_cl_ptr[1:])

        # Physically filter raw_subpix_rcq corresponding to kept n_pix>=2 clusters (zero host sync!)
        sp_counts_per_cl = cl_raw_ptr[1:] - cl_raw_ptr[:-1]
        if int(raw_sp.shape[0]) > 0:
            sp_cl_owner = torch.repeat_interleave(
                torch.arange(n_cl_tot, device=device, dtype=torch.int64), sp_counts_per_cl
            )
            n_sp = min(int(sp_cl_owner.shape[0]), int(raw_sp.shape[0]))
            sp_cl_owner = sp_cl_owner[:n_sp]
            keep_sp = keep_cl[sp_cl_owner]
            new_raw_sp = raw_sp[:n_sp][keep_sp]
            new_sp_ev = cl_ev[sp_cl_owner[keep_sp]]
            new_sp_counts = torch.bincount(new_sp_ev, minlength=bsz)
            new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
            torch.cumsum(new_sp_counts, dim=0, out=new_ev_raw_ptr[1:])
        else:
            new_raw_sp = torch.empty((0, 3), device=device, dtype=raw_sp.dtype)
            new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
    else:
        new_cl_plane = cl_plane
        new_cl_col = cl_col
        new_cl_row = cl_row
        new_cl_morph = cl_morph
        new_cl_ev = torch.empty(0, device=device, dtype=torch.int64)
        new_cl_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
        new_raw_sp = torch.empty((0, 3), device=device, dtype=raw_sp.dtype)
        new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)

    out["cl_plane"] = new_cl_plane
    out["cl_peak_col"] = new_cl_col
    out["cl_peak_row"] = new_cl_row
    out["cl_morph_feat"] = new_cl_morph
    out["batch_cl_ptr"] = new_cl_ptr
    out["raw_subpix_rcq"] = new_raw_sp
    out["ev_raw_ptr"] = new_ev_raw_ptr
    out["cl_raw_ptr"] = derive_cl_raw_ptr(new_cl_morph)
    out.pop("active_si_idx", None)

    # 2. Physically filter masked calorimeter CSR bars (and flank sidecars if present)
    bar_pe = batch["bar_pe_sat"]
    bar_tm = batch["bar_time_ns"]
    bar_st = batch["bar_station"]
    bar_vi = batch["bar_view_idx"]
    bar_cu = batch["bar_cu_seqlens"].to(torch.int64)
    n_bar_tot = int(bar_pe.shape[0])

    if n_bar_tot > 0:
        counts_b = (bar_cu[1:] - bar_cu[:-1]).clamp_min(0)
        bar_ev = torch.repeat_interleave(
            torch.arange(bsz, device=device, dtype=torch.int64), counts_b, output_size=n_bar_tot
        )
        if masked_cal_stations is not None:
            m_cal = masked_cal_stations.to(device=device, dtype=torch.bool)
            keep_b = ~m_cal[bar_ev, bar_st.to(torch.int64).clamp(0, N_STATIONS_GEN6 - 1)]
        else:
            keep_b = torch.ones(n_bar_tot, device=device, dtype=torch.bool)
        new_bar_pe = bar_pe[keep_b]
        new_bar_tm = bar_tm[keep_b]
        new_bar_st = bar_st[keep_b]
        new_bar_vi = bar_vi[keep_b]
        new_bar_ev = bar_ev[keep_b]
        new_counts_b = torch.bincount(new_bar_ev, minlength=bsz)
        new_bar_cu = torch.zeros(bsz + 1, device=device, dtype=torch.int32)
        torch.cumsum(new_counts_b.to(torch.int32), dim=0, out=new_bar_cu[1:])
        # Physically filter optional DAMPE flank CSR arrays so zero masked-station leakage occurs!
        for fk in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            if fk in batch:
                out[fk] = batch[fk][keep_b]
    else:
        new_bar_pe = bar_pe
        new_bar_tm = bar_tm
        new_bar_st = bar_st
        new_bar_vi = bar_vi
        new_bar_ev = torch.empty(0, device=device, dtype=torch.int64)
        new_bar_cu = torch.zeros(bsz + 1, device=device, dtype=torch.int32)
        for fk in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            if fk in batch:
                out[fk] = batch[fk]

    out["bar_pe_sat"] = new_bar_pe
    out["bar_time_ns"] = new_bar_tm
    out["bar_station"] = new_bar_st
    out["bar_view_idx"] = new_bar_vi
    out["bar_cu_seqlens"] = new_bar_cu

    # 3. Single GPU CSR scatter reused for online recompute (and dense grid update if present).
    # Skip dead `scint_time_grid` allocation/scatter when input batch uses compact CSR (`scint_pe_grid` absent).
    if "scint_pe_grid" in batch:
        if "scint_time_grid" in batch:
            pe_grid_vis, tm_grid_vis, val_grid_vis = scatter_bar_csr_to_dense_3d(
                new_bar_pe, new_bar_tm, new_bar_st, new_bar_vi, new_bar_cu, view_idx_encoding=view_idx_encoding
            )
            out["scint_pe_grid"] = pe_grid_vis
            out["scint_time_grid"] = tm_grid_vis
            out["scint_valid_grid"] = val_grid_vis
        else:
            pe_grid_vis, val_grid_vis = scatter_bar_csr_to_pe_valid_3d(
                new_bar_pe, new_bar_st, new_bar_vi, new_bar_cu, view_idx_encoding=view_idx_encoding
            )
            out["scint_pe_grid"] = pe_grid_vis
            out["scint_valid_grid"] = val_grid_vis
    else:
        pe_grid_vis, val_grid_vis = scatter_bar_csr_to_pe_valid_3d(
            new_bar_pe, new_bar_st, new_bar_vi, new_bar_cu, view_idx_encoding=view_idx_encoding
        )

    use_g7_ar = (
        bool(gen7_anchor_routing)
        if gen7_anchor_routing is not None
        else (("first_real_st" in batch) or ("has_vtx_si_obs" in batch))
    )
    use_g74_ell = (
        bool(gen74_elliptical_anchor)
        if gen74_elliptical_anchor is not None
        else ("anchor_aniso_feat" in batch)
    )
    if use_g7_ar:
        g7_ar = compute_gen7_anchor_and_routing(
            pe_grid_vis,
            val_grid_vis,
            new_cl_plane,
            new_cl_col,
            new_cl_row,
            new_cl_morph,
            new_cl_ev,
            batch["spec_feat_clean"],
            sim_diffusion_um=batch.get("sim_diffusion_um"),
            mc_provenance_id=batch.get("mc_provenance_id"),
            gen74_elliptical_anchor=use_g74_ell,
        )
        out["v_anchor_mm"] = g7_ar["v_anchor_mm"]
        out["o_route"] = g7_ar["o_route"]
        out["has_si_obs"] = g7_ar["has_vtx_si_obs"]
        out["has_vtx_si_obs"] = g7_ar["has_vtx_si_obs"]
        out["has_downstream_si_obs"] = g7_ar["has_downstream_si_obs"]
        out["first_real_st"] = g7_ar["first_real_st"]
        out["regime_obs_id"] = g7_ar["regime_obs_id"]
        out["global_feat_clean"] = g7_ar["global_feat_clean"]
        if "anchor_aniso_feat" in g7_ar:
            out["anchor_aniso_feat"] = g7_ar["anchor_aniso_feat"]
        else:
            out.pop("anchor_aniso_feat", None)
        return out  # type: ignore[return-value]

    # When Gen7 anchor routing is explicitly disabled, ensure stale Gen7 routing keys are removed
    for _stale_g7_k in ("first_real_st", "has_vtx_si_obs", "has_downstream_si_obs", "anchor_aniso_feat"):
        out.pop(_stale_g7_k, None)

    st_pe_vis = pe_grid_vis.sum(dim=(1, 3))  # (B, 54)
    pe_sum_vis = st_pe_vis.sum(dim=1)        # (B,)
    front_pe_vis = st_pe_vis[:, :6].sum(dim=1)
    n_sat_vis = (pe_grid_vis >= float(SIPM_SAT_FLAG_PE)).to(torch.float32).sum(dim=(1, 2, 3))
    n_bars_vis = val_grid_vis.to(torch.float32).sum(dim=(1, 2, 3))

    # Aligned with canonical observable_router.py (SCINT_STATION_ACTIVE_PE = 15.0)
    st_active = st_pe_vis >= 15.0
    st_idx_grid = torch.arange(N_STATIONS_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_st_vis = torch.where(st_active, st_idx_grid, torch.full_like(st_idx_grid, N_STATIONS_GEN6)).amin(dim=1)

    # Visible calorimeter energy-weighted anchor (x, y, z)
    wx_bar = pe_grid_vis[:, 0].sum(dim=1)  # (B, 40)
    wy_bar = pe_grid_vis[:, 1].sum(dim=1)  # (B, 40)
    sum_wx = wx_bar.sum(dim=1)
    sum_wy = wy_bar.sum(dim=1)
    cal_x = torch.where(sum_wx > 10.0, (wx_bar * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx.clamp_min(1.0), torch.full((bsz,), 77.0, device=device))
    cal_y = torch.where(sum_wy > 10.0, (wy_bar * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy.clamp_min(1.0), torch.full((bsz,), -12.0, device=device))
    cal_z = st_z_t[first_st_vis.clamp(0, N_STATIONS_GEN6 - 1)]

    # Visible silicon per-plane counts & energy-weighted centroid
    si_plane_counts = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
    si_sig_counts = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
    si_w_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wx = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wy = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wz = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_dmip_sum = torch.zeros(bsz, device=device, dtype=torch.float32)

    if int(new_cl_plane.shape[0]) > 0:
        pl_i64 = new_cl_plane.to(torch.int64).clamp(0, N_PLANES_GEN6 - 1)
        flat_ep = new_cl_ev * N_PLANES_GEN6 + pl_i64
        ones_c = torch.ones_like(pl_i64, dtype=torch.float32)
        si_plane_counts.view(-1).scatter_add_(0, flat_ep, ones_c)
        e_mip_c = new_cl_morph[:, 5].clamp_min(0.0)
        sig_c = (e_mip_c >= 0.45).to(torch.float32)
        si_sig_counts.view(-1).scatter_add_(0, flat_ep, sig_c)

        x_c = px_min + (new_cl_col.to(torch.float32) + 0.5) * float(PITCH_X_MM)
        y_c = py_min + (new_cl_row.to(torch.float32) + 0.5) * float(PITCH_Y_MM)
        z_c = pix_z_t[pl_i64]
        w_c = e_mip_c.clamp_min(1e-4)
        si_w_sum.scatter_add_(0, new_cl_ev, w_c)
        si_wx.scatter_add_(0, new_cl_ev, w_c * x_c)
        si_wy.scatter_add_(0, new_cl_ev, w_c * y_c)
        si_wz.scatter_add_(0, new_cl_ev, w_c * z_c)
        si_dmip_sum.scatter_add_(0, new_cl_ev, (e_mip_c >= 1.65).to(torch.float32))

    n_cl_vis = si_plane_counts.sum(dim=1)
    n_front_si_pl = (si_sig_counts[:, :6] > 0).to(torch.float32).sum(dim=1)
    pl_grid = torch.arange(N_PLANES_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_si_vis = torch.where(si_sig_counts > 0, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)).amin(dim=1)

    # Canonical observable_router.py alignment: Front30 (first_st<=5, front_pe>=50, >=2 front Si planes)
    # and Interm150 (first_st in [s_inter-2, s_inter+2] for k=0..5 with matching Interm Si plane)
    has_f30_vis = (first_st_vis <= 5) & (front_pe_vis >= 50.0) & (n_front_si_pl >= 2.0)
    in_inter_win = (first_st_vis.unsqueeze(1) >= (s_inter_t.unsqueeze(0) - 2)) & (
        first_st_vis.unsqueeze(1) <= (s_inter_t.unsqueeze(0) + 2)
    )
    inter_loc = si_sig_counts[:, 6:12]
    inter_nxt = torch.cat([si_sig_counts[:, 7:12], si_sig_counts[:, 11:12]], dim=1)
    inter_hit = (inter_loc >= 2.0) | ((inter_loc >= 1.0) & (inter_nxt >= 3.0))
    has_interm_vis = (~has_f30_vis) & (first_st_vis >= 6) & (first_st_vis <= 51) & (in_inter_win & inter_hit).any(dim=1)
    has_inbore_vis = batch["spec_feat_clean"][:, 0] > 0.5
    has_scintonly_vis = (~has_f30_vis) & (~has_interm_vis)
    has_si_vis = has_f30_vis | has_interm_vis

    # Visible vertex anchor: silicon centroid when visible active silicon exists, else visible cal anchor
    use_si_anch = has_si_vis & (si_w_sum > 1e-3)
    vx = torch.where(use_si_anch, si_wx / si_w_sum.clamp_min(1e-3), cal_x)
    vy = torch.where(use_si_anch, si_wy / si_w_sum.clamp_min(1e-3), cal_y)
    vz = torch.where(use_si_anch, si_wz / si_w_sum.clamp_min(1e-3), cal_z)
    new_v_anchor = torch.stack([vx, vy, vz], dim=-1)

    new_o_route = torch.stack(
        [
            has_f30_vis.to(torch.float32),
            has_interm_vis.to(torch.float32),
            has_scintonly_vis.to(torch.float32),
            has_inbore_vis.to(torch.float32),
            first_st_vis.to(torch.float32) / 54.0,
            first_si_vis.to(torch.float32) / 15.0,
            n_front_si_pl / 6.0,
            torch.log1p(front_pe_vis) / 12.0,
        ],
        dim=-1,
    )
    new_regime = torch.where(
        has_f30_vis,
        torch.zeros(bsz, device=device, dtype=torch.int64),
        torch.where(
            has_inbore_vis,
            torch.full((bsz,), 3, device=device, dtype=torch.int64),
            torch.where(
                has_interm_vis,
                torch.ones(bsz, device=device, dtype=torch.int64),
                torch.full((bsz,), 2, device=device, dtype=torch.int64),
            ),
        ),
    )

    dmip_frac_vis = si_dmip_sum / n_cl_vis.clamp_min(1.0)
    spec_f = batch["spec_feat_clean"]
    sim_d = batch["sim_diffusion_um"] if "sim_diffusion_um" in batch else torch.zeros(bsz, device=device)
    prov = batch["mc_provenance_id"].to(torch.float32) if "mc_provenance_id" in batch else torch.zeros(bsz, device=device)
    new_global = torch.stack(
        [
            torch.log1p(n_cl_vis) / 10.0,
            torch.log1p(n_bars_vis) / 8.0,
            torch.log1p(n_sat_vis) / 5.0,
            torch.log1p(pe_sum_vis) / 14.0,
            torch.log1p(front_pe_vis) / 12.0,
            first_st_vis.to(torch.float32) / 54.0,
            first_si_vis.to(torch.float32) / 15.0,
            n_front_si_pl / 6.0,
            dmip_frac_vis,
            vx / 200.0,
            vy / 200.0,
            (vz + 2350.0) / 700.0,
            (si_plane_counts[:, :6] > 0).to(torch.float32).sum(dim=1) / 6.0,
            (si_plane_counts[:, 6:12] > 0).to(torch.float32).sum(dim=1) / 6.0,
            (si_plane_counts[:, 12:15] > 0).to(torch.float32).sum(dim=1) / 3.0,
            torch.log1p(si_plane_counts[:, :6].sum(dim=1)) / 10.0,
            torch.log1p(si_plane_counts[:, 6:12].sum(dim=1)) / 10.0,
            torch.log1p(si_plane_counts[:, 12:15].sum(dim=1)) / 8.0,
            spec_f[:, 0],
            spec_f[:, 3],
            spec_f[:, 4],
            sim_d / 5.0,
            prov,
        ],
        dim=-1,
    )

    out["v_anchor_mm"] = new_v_anchor
    out["o_route"] = new_o_route
    out["has_si_obs"] = has_si_vis
    out["regime_obs_id"] = new_regime
    out["global_feat_clean"] = new_global
    return out  # type: ignore[return-value]


def make_synthetic_gen6_batch(
    batch_size: int = 4,
    *,
    clusters_per_event: int = 32,
    bars_per_event: int = 40,
    n_spec_slots: int = N_SPEC_SLOTS_MAX,
    device: torch.device | str = "cpu",
    seed: int = 42,
    sim_diffusion_um: float = 0.0,
    mc_provenance_id: int = 0,
    scatter_cal_grid: bool = True,
) -> Gen6ObservableBatch:
    """Build a deterministic, Gate-A pure-observable synthetic `Gen6ObservableBatch` for tests & profiling."""
    rng = np.random.default_rng(seed)
    samples: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
    for b in range(batch_size):
        n_cl = int(clusters_per_event)
        cl_plane = (np.arange(n_cl) % N_PLANES_GEN6).astype(np.uint8)
        cl_col = rng.integers(100, 12600, size=n_cl, dtype=np.uint16)
        cl_row = rng.integers(100, 8400, size=n_cl, dtype=np.uint16)
        cl_morph = np.zeros((n_cl, 8), dtype=np.float32)
        n_pix = np.where((np.arange(n_cl) % 4) == 0, 2, 1).astype(np.uint8)
        n_peaks = np.ones(n_cl, dtype=np.uint8)
        cl_morph[:, 0] = n_pix.astype(np.float32)
        cl_morph[:, 1] = 1.0
        cl_morph[:, 2] = np.where(n_pix >= 2, 0.5, 0.0)
        cl_morph[:, 3] = 0.0
        cl_morph[:, 4] = 0.0
        cl_morph[:, 5] = rng.uniform(0.8, 2.2, size=n_cl).astype(np.float32)
        cl_morph[:, 6] = np.where(n_pix >= 2, 0.65, 1.0)
        cl_morph[:, 7] = ((n_pix & 0x1F) | ((n_peaks & 0x07) << 5)).astype(np.float32)

        subpix_rows = []
        for idx_c in range(n_cl):
            if n_pix[idx_c] >= 2:
                q_tot = float(cl_morph[idx_c, 5])
                subpix_rows.append([0.0, 0.0, 0.65 * q_tot])
                subpix_rows.append([1.0, 0.0, 0.35 * q_tot])
        raw_subpix = np.asarray(subpix_rows, dtype=np.float32) if subpix_rows else np.empty((0, 3), dtype=np.float32)

        n_b = int(bars_per_event)
        b_st = (np.arange(n_b) % N_STATIONS_GEN6).astype(np.uint8)
        b_vw = (np.arange(n_b) % 2).astype(np.uint8)
        b_bi = rng.integers(5, 35, size=n_b, dtype=np.uint8)
        b_vi = (b_vw * N_BARS_GEN6 + b_bi).astype(np.uint8)
        b_pe = rng.uniform(50.0, 4000.0, size=n_b).astype(np.float32)
        b_tm = rng.uniform(5.0, 15.0, size=n_b).astype(np.float32)

        n_sp_sl = max(3, int(n_spec_slots))
        spec_xy = np.zeros((n_sp_sl, 2), dtype=np.float32)
        spec_st = np.zeros((n_sp_sl,), dtype=np.uint8)
        spec_val = np.zeros((n_sp_sl,), dtype=np.bool_)
        # Put a clean 3-station in-bore track for even events
        if b % 2 == 0:
            if n_sp_sl == N_SPEC_SLOTS_G7:
                spec_st = np.repeat(np.arange(3, dtype=np.uint8), N_SPEC_PER_STATION_G7)
                spec_xy[0] = np.array([10.0, -5.0], dtype=np.float32)
                spec_xy[N_SPEC_PER_STATION_G7] = np.array([15.0, -3.5], dtype=np.float32)
                spec_xy[2 * N_SPEC_PER_STATION_G7] = np.array([20.0, -4.0], dtype=np.float32)
                spec_val[[0, N_SPEC_PER_STATION_G7, 2 * N_SPEC_PER_STATION_G7]] = True
            else:
                spec_st[:3] = np.array([0, 1, 2], dtype=np.uint8)
                spec_xy[0] = np.array([10.0, -5.0], dtype=np.float32)
                spec_xy[1] = np.array([15.0, -3.5], dtype=np.float32)
                spec_xy[2] = np.array([20.0, -4.0], dtype=np.float32)
                spec_val[:3] = True

        spec_feat = recompute_spec_feat_clean_3d(
            torch.from_numpy(spec_xy).unsqueeze(0),
            torch.from_numpy(spec_st).unsqueeze(0),
            torch.from_numpy(spec_val).unsqueeze(0),
        )[0].numpy()

        o_route = np.array([1.0, 0.0, 0.0, float(b % 2 == 0), 0.0, 0.0, 1.0, 0.5], dtype=np.float32)
        v_anch = np.array([0.0, -12.0, float(_PIXEL_Z_MM_NP[0])], dtype=np.float32)
        plane_counts = np.bincount(cl_plane.astype(np.int64), minlength=N_PLANES_GEN6)
        g_feat = _build_global_feat_clean_np(
            n_cl, n_b, 0, float(b_pe.sum()), float(b_pe[b_st <= 5].sum()),
            0, 0, 6, float(np.mean(cl_morph[:, 5] >= 1.65)), v_anch,
            spec_feat, plane_counts, sim_diffusion_um, mc_provenance_id,
        )
        obs = {
            "bar_pe_sat": b_pe,
            "bar_time_ns": b_tm,
            "bar_station": b_st,
            "bar_view_idx": b_vi,
            "cl_plane": cl_plane,
            "cl_peak_col": cl_col,
            "cl_peak_row": cl_row,
            "cl_morph_feat": cl_morph,
            "raw_subpix_rcq": raw_subpix,
            "sim_diffusion_um": np.float32(sim_diffusion_um),
            "spec_xy_mm": spec_xy,
            "spec_station": spec_st,
            "spec_valid": spec_val,
            "spec_feat_clean": spec_feat,
            "global_feat_clean": g_feat,
            "o_route": o_route,
            "v_anchor_mm": v_anch,
            "regime_obs_id": np.int64(0),
            "has_si_obs": np.bool_(True),
            "mc_provenance_id": np.uint8(mc_provenance_id),
            "bar_pe_is_saturated": np.bool_(True),
            "pix_enc_applied_e": np.float32(10.0),
        }
        samples.append((obs, {}))

    batch = collate_gen6_r3_varlen(samples, return_meta=False, scatter_cal_grid=scatter_cal_grid)
    dev = torch.device(device)
    return {k: v.to(dev) for k, v in batch.items()}  # type: ignore[return-value]
