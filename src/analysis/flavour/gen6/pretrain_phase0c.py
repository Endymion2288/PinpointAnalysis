"""Phase-0C CLI: Teacher-Free Hybrid Full-Pixel SRD-PixelJEPA + Pinpoint-SuperJEPA Pretraining.

Features:
- Mandatory startup enforcement of `Gen6SealAuditGuard` AND `Gate0SignoffVerifier`
  (refuses real training unless a valid `pre_train_audit_signoff.json` exists, or explicit
  `--smoke-test-only` flag is passed for local unit tests).
- Strict zero-leakage online masking (`apply_zero_leak_masking`): delegates directly to
  `data_pipeline.apply_zero_leakage_online_mask` (exact Pinpoint_G4 geometry, zero host sync,
  `uint16`-safe) with a geometry-matched dense-only fallback.
- Native mixed batching of labeled MC (`r in 0..9`) + zero-truth `Pure-SSL (r == 14)` with
  Regime-SIGReg, Tobit right-censored PE infilling, non-circular Cross-Plane SRD, PermInvariant MDN,
  Sophon-44, and FullPix -> ScintOnly LUPI distillation.
- Strictly zero `.item()`/`.any()` host syncs inside training steps.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from analysis.flavour.gen6.config import (
    Gen6Config,
    assert_pure_observable_batch,
    load_gen6_yaml_bundle,
    maybe_compile_gen6_submodules,
    select_gen6_amp_dtype,
)
from analysis.flavour.gen6.data_pipeline import (
    N_PLANES_GEN6,
    N_STATIONS_GEN6,
    PITCH_X_MM,
    PITCH_Y_MM,
    PIXEL_DET_HEIGHT_MM,
    PIXEL_DET_WIDTH_MM,
    SIPM_SAT_FLAG_PE,
    Gen6MmapR3Dataset,
    PureSSLMixedBatchSampler,
    _BAR_X_CENTERS_MM_NP,
    _BAR_Y_CENTERS_MM_NP,
    _PIXEL_Z_MM_NP,
    _STATION_Z_MM_NP,
    _PrecollatedGen6Batch,
    _get_geom_tensors,
    apply_zero_leakage_online_mask,
    collate_gen6_r3_varlen,
    collate_pure_ssl_mixed_batch,
    compute_gen7_anchor_and_routing,
    derive_cl_raw_ptr,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DiffCMOSSensorAugmentor
from analysis.flavour.gen6.encoders.silicon_fullpix import _invert_permutation
from analysis.flavour.gen6.fusion.varsurprise_lupi import slice_obs_batch_for_lupi, strip_silicon_observables
from analysis.flavour.gen6.losses_and_opt import (
    CrossPlaneSRDLoss,
    HybridMuonAdamW,
    KoLeoLoss,
    PermInvariantMDNLoss,
    RegimeSIGRegLoss,
    TobitCensoredLoss,
    VICRegStdCovLoss,
    WSDScheduler,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet, scatter_bar_csr_to_grid
from analysis.flavour.gen6.seal_and_governance import (
    Gate0SignoffVerifier,
    Gen6SealAuditGuard,
)


def enforce_startup_governance(
    *,
    signoff_path: str | Path | None,
    smoke_test_only: bool = False,
    required_files: Sequence[str | Path] | None = None,
) -> tuple[Gen6SealAuditGuard, dict[str, Any]]:
    """Mandatory startup check for every Gen6 training CLI: SealGuard + Gate-0 Signoff."""
    guard = Gen6SealAuditGuard(authorize_gen6_holdout_r12=False)
    verifier = Gate0SignoffVerifier()
    signoff_info = verifier.require_or_smoke(
        signoff_path,
        smoke_test_only=smoke_test_only,
        required_files=required_files,
    )
    return guard, signoff_info


def recompute_observables_from_visible(
    pe_grid: torch.Tensor,
    cl_plane: torch.Tensor,
    cl_peak_col: torch.Tensor,
    cl_peak_row: torch.Tensor,
    cl_morph_feat: torch.Tensor,
    batch_cl_ptr: torch.Tensor,
    spec_feat_clean: torch.Tensor,
    regime_obs_id: torch.Tensor,
    *,
    active_si_idx: torch.Tensor | None = None,
    pitch_x_mm: float = PITCH_X_MM,
    pitch_y_mm: float = PITCH_Y_MM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministically recompute `(v_anchor_mm, o_route, has_si_obs)` strictly from visible hits.

    Uses exact Pinpoint_G4 geometry tables (`_PIXEL_Z_MM_NP`, `_STATION_Z_MM_NP`, `_BAR_X/Y_CENTERS_MM_NP`,
    silicon Y center at `-12.0 mm`) with zero host synchronizations.
    """
    del regime_obs_id  # Re-derived strictly from visible hits + spec_feat_clean (no pre-mask leak!)
    bsz = int(pe_grid.shape[0])
    dev = pe_grid.device

    pix_z_t, st_z_t, bar_x_t, bar_y_t, _ = _get_geom_tensors(dev)

    pe = pe_grid.float().clamp_min(0.0)  # (B, 2, 54, 40)
    pe_st = pe.sum(dim=(1, 3))  # (B, 54)
    front_pe = pe_st[:, :6].sum(dim=1)
    st_active = pe_st >= 50.0
    st_idx_grid = torch.arange(N_STATIONS_GEN6, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_st = torch.where(st_active, st_idx_grid, torch.full_like(st_idx_grid, N_STATIONS_GEN6)).amin(dim=1)

    wx = pe[:, 0].sum(dim=1)
    wy = pe[:, 1].sum(dim=1)
    sum_wx = wx.sum(dim=1)
    sum_wy = wy.sum(dim=1)
    cal_x = torch.where(sum_wx > 1.0, (wx * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx.clamp_min(1.0), torch.full((bsz,), 77.0, device=dev))
    cal_y = torch.where(sum_wy > 1.0, (wy * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy.clamp_min(1.0), torch.full((bsz,), -12.0, device=dev))
    cal_z = st_z_t[first_st.clamp(0, N_STATIONS_GEN6 - 1)]

    si_sig_counts = torch.zeros((bsz, N_PLANES_GEN6), device=dev, dtype=torch.float32)
    si_w_sum = torch.zeros(bsz, device=dev, dtype=torch.float32)
    si_wx = torch.zeros(bsz, device=dev, dtype=torch.float32)
    si_wy = torch.zeros(bsz, device=dev, dtype=torch.float32)
    si_wz = torch.zeros(bsz, device=dev, dtype=torch.float32)

    n_cl = int(cl_plane.shape[0])
    n_ptr_ev = max(0, int(batch_cl_ptr.shape[0]) - 1)
    if n_cl > 0 and n_ptr_ev > 0:
        lengths = (batch_cl_ptr[1:] - batch_cl_ptr[:-1]).clamp_min(0).long()
        cl_ev_local = torch.repeat_interleave(
            torch.arange(n_ptr_ev, dtype=torch.long, device=dev), lengths, output_size=n_cl
        )
        if active_si_idx is not None and int(active_si_idx.shape[0]) == n_ptr_ev:
            cl_ev = active_si_idx.long().to(dev)[cl_ev_local].clamp(0, bsz - 1)
        elif n_ptr_ev == bsz:
            cl_ev = cl_ev_local
        else:
            cl_ev = cl_ev_local.clamp(0, bsz - 1)
        pl = cl_plane.long().clamp(0, N_PLANES_GEN6 - 1)
        e_mip = cl_morph_feat[:, 5].float().clamp_min(0.0)
        flat_ep = cl_ev * N_PLANES_GEN6 + pl
        si_sig_counts.view(-1).scatter_add_(0, flat_ep, (e_mip >= 0.45).float())

        px_min = -0.5 * PIXEL_DET_WIDTH_MM
        py_min = -12.0 - 0.5 * PIXEL_DET_HEIGHT_MM
        x_c = px_min + (cl_peak_col.to(torch.float32) + 0.5) * float(pitch_x_mm)
        y_c = py_min + (cl_peak_row.to(torch.float32) + 0.5) * float(pitch_y_mm)
        z_c = pix_z_t[pl]
        w_c = e_mip.clamp_min(1e-4)
        si_w_sum.scatter_add_(0, cl_ev, w_c)
        si_wx.scatter_add_(0, cl_ev, w_c * x_c)
        si_wy.scatter_add_(0, cl_ev, w_c * y_c)
        si_wz.scatter_add_(0, cl_ev, w_c * z_c)

    n_front_si_pl = (si_sig_counts[:, :6] > 0).float().sum(dim=1)
    n_interm_si_pl = (si_sig_counts[:, 6:12] > 0).float().sum(dim=1)
    pl_grid = torch.arange(N_PLANES_GEN6, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_si = torch.where(si_sig_counts > 0, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)).amin(dim=1)

    has_f30 = (first_st <= 5) & (front_pe >= 100.0) & (n_front_si_pl >= 2.0)
    has_interm = (~has_f30) & (first_st >= 6) & (first_st <= 51) & (n_interm_si_pl >= 1.0)
    has_inbore = spec_feat_clean.float()[:, 0] > 0.5
    has_scintonly = (~has_f30) & (~has_interm)
    has_si_vis = has_f30 | has_interm

    use_si_anch = has_si_vis & (si_w_sum > 1e-3)
    vx = torch.where(use_si_anch, si_wx / si_w_sum.clamp_min(1e-3), cal_x)
    vy = torch.where(use_si_anch, si_wy / si_w_sum.clamp_min(1e-3), cal_y)
    vz = torch.where(use_si_anch, si_wz / si_w_sum.clamp_min(1e-3), cal_z)
    v_anc = torch.stack([vx, vy, vz], dim=-1)

    o_route = torch.stack(
        [
            has_f30.float(),
            has_interm.float(),
            has_scintonly.float(),
            has_inbore.float(),
            first_st.float() / 54.0,
            first_si.float() / 15.0,
            n_front_si_pl / 6.0,
            torch.log1p(front_pe) / 12.0,
        ],
        dim=-1,
    )
    return v_anc, o_route, has_si_vis


def apply_zero_leak_masking(
    batch: Mapping[str, torch.Tensor],
    *,
    masked_si_planes: torch.Tensor | None = None,
    masked_cal_stations: torch.Tensor | None = None,
    pitch_x_mm: float = PITCH_X_MM,
    pitch_y_mm: float = PITCH_Y_MM,
    gen7_anchor_routing: bool | None = None,
    gen74_elliptical_anchor: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Construct zero-leakage visible context batch Pi_M(X) for Phase-0C SRD-PixelJEPA / SuperJEPA.

    Delegates directly to `data_pipeline.apply_zero_leakage_online_mask` whenever CSR bar tensors
    are present (guaranteeing exact Pinpoint_G4 geometry, `uint16` CPU/GPU safety, zero host sync,
    and bit-exact `max_abs_diff == 0.0` under arbitrary corruption of masked regions).
    """
    assert_pure_observable_batch(batch)
    bsz = int(batch["o_route"].shape[0])
    dev = batch["o_route"].device

    m_si: torch.Tensor | None = None
    if masked_si_planes is not None:
        m_si = masked_si_planes.to(device=dev, dtype=torch.bool)
        if m_si.ndim == 1:
            m_si = m_si.unsqueeze(0).expand(bsz, -1)

    m_cal: torch.Tensor | None = None
    if masked_cal_stations is not None:
        m_cal = masked_cal_stations.to(device=dev, dtype=torch.bool)
        if m_cal.ndim == 1:
            m_cal = m_cal.unsqueeze(0).expand(bsz, -1)

    # Canonical path: delegate to data_pipeline.apply_zero_leakage_online_mask (zero host sync!)
    if "bar_pe_sat" in batch and "bar_cu_seqlens" in batch:
        work: dict[str, Any] = dict(batch)
        if "cl_plane" not in work:
            work["cl_plane"] = torch.zeros((0,), dtype=torch.uint8, device=dev)
            work["cl_peak_col"] = torch.zeros((0,), dtype=torch.uint16, device=dev)
            work["cl_peak_row"] = torch.zeros((0,), dtype=torch.uint16, device=dev)
            work["cl_morph_feat"] = torch.zeros((0, 8), dtype=torch.float32, device=dev)
            work["batch_cl_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
            work["raw_subpix_rcq"] = torch.zeros((0, 3), dtype=torch.float32, device=dev)
            work["ev_raw_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
        if "spec_feat_clean" not in work:
            work["spec_feat_clean"] = torch.zeros((bsz, 10), dtype=torch.float32, device=dev)
        enc = work.get("bar_view_idx_encoding", "linear40")
        if not isinstance(enc, str):
            enc = "linear40"
        return dict(
            apply_zero_leakage_online_mask(
                work,  # type: ignore[arg-type]
                masked_si_planes=m_si,
                masked_cal_stations=m_cal,
                view_idx_encoding=enc,  # type: ignore[arg-type]
                gen7_anchor_routing=gen7_anchor_routing,
                gen74_elliptical_anchor=gen74_elliptical_anchor,
            )
        )

    # Dense-grid-only fallback (synthetic unit tests without CSR bars; zero host sync, uint16-safe)
    vis: dict[str, Any] = {
        k: (v.clone() if isinstance(v, torch.Tensor) else v)
        for k, v in batch.items()
        if not k.startswith("vtx_si_")
    }
    pe_grid = vis["scint_pe_grid"].float() if "scint_pe_grid" in vis else torch.zeros((bsz, 2, N_STATIONS_GEN6, 40), dtype=torch.float32, device=dev)
    time_grid = vis["scint_time_grid"].float() if "scint_time_grid" in vis else torch.full_like(pe_grid, -1.0)
    valid_grid = vis["scint_valid_grid"].bool() if "scint_valid_grid" in vis else (pe_grid > 0.0)

    if m_cal is not None:
        keep_cal = (~m_cal)[:, None, :, None]
        pe_grid = pe_grid * keep_cal.float()
        time_grid = torch.where(keep_cal, time_grid, torch.full_like(time_grid, -1.0))
        valid_grid = valid_grid & keep_cal

    vis["scint_pe_grid"] = pe_grid
    vis["scint_time_grid"] = time_grid
    vis["scint_valid_grid"] = valid_grid

    if m_si is not None and "cl_plane" in vis and int(vis["cl_plane"].shape[0]) > 0:
        ptr = vis["batch_cl_ptr"].long()
        n_ptr_ev = int(ptr.shape[0]) - 1
        n_cl = int(vis["cl_plane"].shape[0])
        cl_lens = (ptr[1:] - ptr[:-1]).clamp_min(0)
        cl_ev_local = torch.repeat_interleave(
            torch.arange(n_ptr_ev, dtype=torch.long, device=dev), cl_lens, output_size=n_cl
        )
        cl_ev_global = (
            vis["active_si_idx"].long().to(dev)[cl_ev_local]
            if "active_si_idx" in vis and int(vis["active_si_idx"].shape[0]) == n_ptr_ev
            else cl_ev_local.clamp(0, bsz - 1)
        )
        keep_cl = ~m_si[cl_ev_global, vis["cl_plane"].long().clamp(0, N_PLANES_GEN6 - 1)]

        morph = vis["cl_morph_feat"]
        cl_raw_ptr = derive_cl_raw_ptr(morph)
        sp_counts_per_cl = cl_raw_ptr[1:] - cl_raw_ptr[:-1]
        raw_rcq = vis.get("raw_subpix_rcq", torch.zeros((0, 3), dtype=torch.float32, device=dev))
        if int(raw_rcq.shape[0]) > 0:
            sp_owner = torch.repeat_interleave(
                torch.arange(n_cl, dtype=torch.long, device=dev), sp_counts_per_cl
            )
            n_sp = min(int(sp_owner.shape[0]), int(raw_rcq.shape[0]))
            keep_sp = keep_cl[sp_owner[:n_sp]]
            vis["raw_subpix_rcq"] = raw_rcq[:n_sp][keep_sp]
            sp_ev_kept = cl_ev_local[sp_owner[:n_sp][keep_sp]]
            new_sp_cnt = torch.bincount(sp_ev_kept, minlength=n_ptr_ev)
            new_ev_raw_ptr = torch.zeros(n_ptr_ev + 1, dtype=torch.int64, device=dev)
            torch.cumsum(new_sp_cnt, dim=0, out=new_ev_raw_ptr[1:])
            vis["ev_raw_ptr"] = new_ev_raw_ptr

        col = vis["cl_peak_col"]
        row = vis["cl_peak_row"]
        vis["cl_plane"] = vis["cl_plane"][keep_cl]
        vis["cl_peak_col"] = col.view(torch.int16)[keep_cl].view(torch.uint16) if col.dtype == torch.uint16 else col[keep_cl]
        vis["cl_peak_row"] = row.view(torch.int16)[keep_cl].view(torch.uint16) if row.dtype == torch.uint16 else row[keep_cl]
        vis["cl_morph_feat"] = morph[keep_cl]
        vis["cl_raw_ptr"] = derive_cl_raw_ptr(vis["cl_morph_feat"])

        new_cl_cnt = torch.bincount(cl_ev_local[keep_cl], minlength=n_ptr_ev)
        new_cl_ptr = torch.zeros(n_ptr_ev + 1, dtype=torch.int64, device=dev)
        torch.cumsum(new_cl_cnt, dim=0, out=new_cl_ptr[1:])
        vis["batch_cl_ptr"] = new_cl_ptr

    sp_clean = vis.get("spec_feat_clean", torch.zeros((bsz, 10), dtype=torch.float32, device=dev))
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
        cl_p_v = vis.get("cl_plane", torch.zeros((0,), dtype=torch.uint8, device=dev))
        cl_ptr_v = vis.get("batch_cl_ptr", torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)).long()
        n_cl_v = int(cl_p_v.shape[0])
        if n_cl_v > 0:
            n_pe_v = int(cl_ptr_v.shape[0]) - 1
            lens_v = (cl_ptr_v[1:] - cl_ptr_v[:-1]).clamp_min(0)
            ev_loc_v = torch.repeat_interleave(
                torch.arange(n_pe_v, dtype=torch.int64, device=dev), lens_v, output_size=n_cl_v
            )
            cl_ev_v = (
                vis["active_si_idx"].long().to(dev)[ev_loc_v]
                if "active_si_idx" in vis and int(vis["active_si_idx"].shape[0]) == n_pe_v
                else ev_loc_v.clamp(0, max(bsz - 1, 0))
            )
        else:
            cl_ev_v = torch.empty((0,), dtype=torch.int64, device=dev)
        g7_ar = compute_gen7_anchor_and_routing(
            pe_grid,
            valid_grid,
            cl_p_v,
            vis.get("cl_peak_col", torch.zeros((0,), dtype=torch.uint16, device=dev)),
            vis.get("cl_peak_row", torch.zeros((0,), dtype=torch.uint16, device=dev)),
            vis.get("cl_morph_feat", torch.zeros((0, 8), dtype=torch.float32, device=dev)),
            cl_ev_v,
            sp_clean,
            sim_diffusion_um=vis.get("sim_diffusion_um"),
            mc_provenance_id=vis.get("mc_provenance_id"),
            gen74_elliptical_anchor=use_g74_ell,
        )
        vis["v_anchor_mm"] = g7_ar["v_anchor_mm"]
        vis["o_route"] = g7_ar["o_route"]
        vis["has_si_obs"] = g7_ar["has_vtx_si_obs"]
        vis["has_vtx_si_obs"] = g7_ar["has_vtx_si_obs"]
        vis["has_downstream_si_obs"] = g7_ar["has_downstream_si_obs"]
        vis["first_real_st"] = g7_ar["first_real_st"]
        vis["regime_obs_id"] = g7_ar["regime_obs_id"]
        vis["global_feat_clean"] = g7_ar["global_feat_clean"]
        if "anchor_aniso_feat" in g7_ar:
            vis["anchor_aniso_feat"] = g7_ar["anchor_aniso_feat"]
        else:
            vis.pop("anchor_aniso_feat", None)
        return vis

    for _stale_k in ("first_real_st", "has_vtx_si_obs", "has_downstream_si_obs", "anchor_aniso_feat"):
        vis.pop(_stale_k, None)
    reg_id = vis.get("regime_obs_id", torch.full((bsz,), 2, dtype=torch.long, device=dev))
    v_anc_new, o_route_new, has_si_new = recompute_observables_from_visible(
        pe_grid,
        vis.get("cl_plane", torch.zeros((0,), dtype=torch.uint8, device=dev)),
        vis.get("cl_peak_col", torch.zeros((0,), dtype=torch.uint16, device=dev)),
        vis.get("cl_peak_row", torch.zeros((0,), dtype=torch.uint16, device=dev)),
        vis.get("cl_morph_feat", torch.zeros((0, 8), dtype=torch.float32, device=dev)),
        vis.get("batch_cl_ptr", torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)),
        sp_clean,
        reg_id,
        active_si_idx=vis.get("active_si_idx"),
        pitch_x_mm=pitch_x_mm,
        pitch_y_mm=pitch_y_mm,
    )
    vis["v_anchor_mm"] = v_anc_new
    vis["o_route"] = o_route_new
    vis["has_si_obs"] = has_si_new
    has_inbore = sp_clean.float()[:, 0] > 0.5
    vis["regime_obs_id"] = torch.where(
        o_route_new[:, 0] > 0.5,
        torch.zeros(bsz, device=dev, dtype=torch.int64),
        torch.where(
            has_inbore,
            torch.full((bsz,), 3, device=dev, dtype=torch.int64),
            torch.where(
                o_route_new[:, 1] > 0.5,
                torch.ones(bsz, device=dev, dtype=torch.int64),
                torch.full((bsz,), 2, device=dev, dtype=torch.int64),
            ),
        ),
    )
    if "global_feat_clean" in vis:
        n_bars_v = valid_grid.float().sum(dim=(1, 2, 3))
        n_sat_v = (pe_grid >= float(SIPM_SAT_FLAG_PE)).float().sum(dim=(1, 2, 3))
        pe_sum_v = pe_grid.sum(dim=(1, 2, 3))
        front_pe_v = pe_grid[:, :, :6, :].sum(dim=(1, 2, 3))
        g_vis = torch.zeros((bsz, 23), dtype=torch.float32, device=dev)
        g_vis[:, 1] = torch.log1p(n_bars_v) / 8.0
        g_vis[:, 2] = torch.log1p(n_sat_v) / 5.0
        g_vis[:, 3] = torch.log1p(pe_sum_v) / 14.0
        g_vis[:, 4] = torch.log1p(front_pe_v) / 12.0
        g_vis[:, 5:8] = o_route_new[:, 4:7]
        g_vis[:, 9:11] = v_anc_new[:, :2] / 200.0
        g_vis[:, 11] = (v_anc_new[:, 2] + 2350.0) / 700.0
        g_vis[:, 18] = sp_clean[:, 0]
        g_vis[:, 19] = sp_clean[:, 3]
        g_vis[:, 20] = sp_clean[:, 4]
        vis["global_feat_clean"] = g_vis
    return vis


def _compute_adjacent_plane_srd_consensus(
    subhit_xyz_mm: torch.Tensor,
    cl_plane: torch.Tensor,
    batch_cl_ptr: torch.Tensor,
    *,
    radius_mm: float = 2.5,
    max_window: int = 32,
) -> torch.Tensor:
    """Zero-truth adjacent-plane (`|p_i - p_j| == 1`) geometric proximity consensus target for SRD.

    Strictly non-circular (derived ONLY from observed cluster coordinates on adjacent silicon planes,
    never from `w_phys`!). Uses O(N * W) local neighborhood after sorting by `(event, x)` so it
    scales to 35,000+ clusters with zero host syncs.
    """
    n_cl = int(subhit_xyz_mm.shape[0])
    dev = subhit_xyz_mm.device
    if n_cl == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    n_ptr_ev = int(batch_cl_ptr.shape[0]) - 1
    if n_ptr_ev <= 0:
        return torch.zeros((n_cl,), dtype=torch.float32, device=dev)

    with torch.no_grad():
        ptr = batch_cl_ptr.long().to(dev)
        counts = (ptr[1:] - ptr[:-1]).clamp_min(0)
        ev = torch.repeat_interleave(
            torch.arange(n_ptr_ev, dtype=torch.long, device=dev), counts, output_size=n_cl
        )
        pl = cl_plane.long().to(dev)[:n_cl]
        xy = subhit_xyz_mm.float()[:n_cl, :2]

        # Sort by (ev, quantized_x) so spatial neighbors on adjacent planes sit within +-max_window
        qx = ((xy[:, 0] + 200.0) * 100.0).long().clamp(0, 65535)
        key = (ev << 16) | qx
        order = torch.argsort(key)
        inv_order = _invert_permutation(order)

        ev_s = ev[order]
        pl_s = pl[order]
        xy_s = xy[order]

        # Single vectorized sliding-window op via zero-copy `unfold` (replaces 65-iter Python loop;
        # chunked at 16384 clusters to cap peak scratch memory < 16 MB; bit-exact to loop!)
        w = min(int(max_window), max(1, n_cl - 1))
        win_len = 2 * w + 1
        ev_pad = F.pad(ev_s, (w, w), value=-1)
        pl_pad = F.pad(pl_s, (w, w), value=-10)
        x_pad = F.pad(xy_s[:, 0], (w, w), value=0.0)
        y_pad = F.pad(xy_s[:, 1], (w, w), value=0.0)

        chunk_sz = 16384
        if n_cl <= chunk_sz:
            ev_win = ev_pad.unfold(0, win_len, 1)
            pl_win = pl_pad.unfold(0, win_len, 1)
            x_win = x_pad.unfold(0, win_len, 1)
            y_win = y_pad.unfold(0, win_len, 1)
            valid_nb = (ev_win == ev_s.unsqueeze(1)) & ((pl_win - pl_s.unsqueeze(1)).abs() == 1)
            dx = x_win - xy_s[:, 0:1]
            dy = y_win - xy_s[:, 1:2]
            d2 = torch.where(valid_nb, dx * dx + dy * dy, torch.full_like(dx, 1e6))
            best_d2 = d2.amin(dim=1)
        else:
            best_d2 = torch.empty((n_cl,), dtype=torch.float32, device=dev)
            for s0 in range(0, n_cl, chunk_sz):
                s1 = min(n_cl, s0 + chunk_sz)
                ev_c = ev_s[s0:s1]
                pl_c = pl_s[s0:s1]
                xy_c = xy_s[s0:s1]
                ev_win = ev_pad[s0 : s1 + 2 * w].unfold(0, win_len, 1)
                pl_win = pl_pad[s0 : s1 + 2 * w].unfold(0, win_len, 1)
                x_win = x_pad[s0 : s1 + 2 * w].unfold(0, win_len, 1)
                y_win = y_pad[s0 : s1 + 2 * w].unfold(0, win_len, 1)
                valid_nb = (ev_win == ev_c.unsqueeze(1)) & ((pl_win - pl_c.unsqueeze(1)).abs() == 1)
                dx = x_win - xy_c[:, 0:1]
                dy = y_win - xy_c[:, 1:2]
                d2 = torch.where(valid_nb, dx * dx + dy * dy, torch.full_like(dx, 1e6))
                best_d2[s0:s1] = d2.amin(dim=1)

        consensus_s = torch.exp(-best_d2 / (2.0 * float(radius_mm) ** 2)).clamp(0.0, 1.0)
        return consensus_s[inv_order]


FP16_MAX_GRAD_SCALE: float = 8192.0
EMA_TAU_BASE: float = 0.996
EMA_TAU_END: float = 0.9995


def _ema_tau(
    step_idx: int,
    total_steps: int,
    tau_base: float = EMA_TAU_BASE,
    tau_end: float = EMA_TAU_END,
) -> float:
    """Cosine EMA momentum schedule from `tau_base` (0.996) to `tau_end` (0.9995)."""
    prog = min(1.0, max(0.0, float(step_idx) / float(max(1, total_steps))))
    return float(tau_end - (tau_end - tau_base) * 0.5 * (1.0 + math.cos(math.pi * prog)))


@torch.no_grad()
def _update_ema_model(ema_model: nn.Module, model: nn.Module, tau: float) -> None:
    """Vectorized in-place EMA target encoder update via `torch._foreach_lerp_`
    (`ema = tau * ema + (1 - tau) * online`, safe across PyTorch 2.3.1 ROCm & 2.7.1 CUDA, zero sync).
    """
    t = float(tau)
    one_m_t = 1.0 - t
    fp_groups: dict[tuple[torch.device, torch.dtype], tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
    for p_ema, p_src in zip(ema_model.parameters(), model.parameters()):
        src_d = p_src.detach()
        if p_ema.is_floating_point() and src_d.dtype == p_ema.dtype and src_d.device == p_ema.device:
            key = (p_ema.device, p_ema.dtype)
            grp = fp_groups.get(key)
            if grp is None:
                grp = ([], [])
                fp_groups[key] = grp
            grp[0].append(p_ema)
            grp[1].append(src_d)
        elif p_ema.is_floating_point():
            p_ema.mul_(t).add_(src_d.to(device=p_ema.device, dtype=p_ema.dtype), alpha=one_m_t)
        else:
            p_ema.copy_(src_d)
    for ema_list, src_list in fp_groups.values():
        if ema_list:
            torch._foreach_lerp_(ema_list, src_list, one_m_t)

    # Copy buffers individually (matches torch.optim.swa_utils.AveragedModel; safe for bool/int64 on ROCm 2.3.1)
    for b_ema, b_src in zip(ema_model.buffers(), model.buffers()):
        b_ema.copy_(b_src.detach())


def _all_model_params_finite(model: nn.Module) -> bool:
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point() and not bool(torch.isfinite(p).all().item()):
                return False
    return True


class Phase0CHealthTelemetry:
    """Detached FP32 GPU ring buffer (`capacity x d_fuse`) for zero-overhead live collapse telemetry."""

    def __init__(self, d_fuse: int, device: torch.device, capacity: int = 256) -> None:
        self.d_fuse = int(d_fuse)
        self.capacity = int(capacity)
        self.ring = torch.zeros((self.capacity, self.d_fuse), dtype=torch.float32, device=device)
        self.last_moe = torch.full((4,), 0.25, dtype=torch.float32, device=device)
        self.count = 0
        self.cursor = 0

    @torch.no_grad()
    def update(self, z_event_trunk: torch.Tensor, moe_gate_mean: torch.Tensor | None = None) -> None:
        zf = z_event_trunk.detach().float()
        bsz = int(zf.shape[0])
        if bsz > 0:
            if bsz >= self.capacity:
                self.ring.copy_(zf[-self.capacity :])
                self.cursor = 0
                self.count = self.capacity
            else:
                end = self.cursor + bsz
                if end <= self.capacity:
                    self.ring[self.cursor : end].copy_(zf)
                else:
                    first = self.capacity - self.cursor
                    self.ring[self.cursor :].copy_(zf[:first])
                    self.ring[: bsz - first].copy_(zf[first:])
                self.cursor = end % self.capacity
                self.count = min(self.capacity, self.count + bsz)
        if moe_gate_mean is not None and int(moe_gate_mean.numel()) == 4:
            self.last_moe.copy_(moe_gate_mean.detach().float().reshape(4))

    @torch.no_grad()
    def compute_metrics(self) -> dict[str, Any]:
        n = min(self.count, self.capacity)
        moe_list = [float(x) for x in self.last_moe.detach().cpu().tolist()]
        moe_max = max(moe_list) if moe_list else 0.0
        if n < 2:
            max_act = float(self.ring[:n].abs().max().item()) if n > 0 else 0.0
            return {
                "erank": 0.0,
                "pr": 0.0,
                "dead_dims": self.d_fuse,
                "cos_sim": 0.0,
                "moe_max": moe_max,
                "moe": moe_list,
                "max_act": max_act,
            }
        z = self.ring[:n]
        finite_rows = torch.isfinite(z).all(dim=-1)
        z = z[finite_rows]
        n_fin = int(z.shape[0])
        if n_fin < 2:
            max_act = float(z.abs().max().item()) if n_fin > 0 else 0.0
            return {
                "erank": 0.0,
                "pr": 0.0,
                "dead_dims": self.d_fuse,
                "cos_sim": 0.0,
                "moe_max": moe_max,
                "moe": moe_list,
                "max_act": max_act,
            }
        max_act = float(z.abs().max().item())
        std_d = z.std(dim=0, unbiased=True)
        dead_dims = int((std_d < 1e-2).sum().item())
        zc = z - z.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zc)
        eig = s.pow(2)
        eig_sum = eig.sum().clamp_min(1e-12)
        p = (eig / eig_sum).clamp_min(1e-12)
        erank = float(torch.exp(-(p * p.log()).sum()).item())
        pr = float((eig_sum.pow(2) / eig.pow(2).sum().clamp_min(1e-12)).item())
        zn = F.normalize(z, dim=-1, eps=1e-6)
        cmat = (zn @ zn.transpose(0, 1)).abs()
        cos_sim = float(((cmat.sum() - cmat.diagonal().sum()) / float(n_fin * (n_fin - 1))).item())
        return {
            "erank": erank,
            "pr": pr,
            "dead_dims": dead_dims,
            "cos_sim": cos_sim,
            "moe_max": moe_max,
            "moe": moe_list,
            "max_act": max_act,
        }


class Phase0CPretrainWrapper(nn.Module):
    """Detachable Phase-0C v3 pretraining heads (discarded after pretraining; 0 trunk params)."""

    def __init__(self, cfg: Gen6Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_fuse = int(cfg.d_fuse)
        d_cal = int(cfg.d_cal)
        d_si = int(cfg.d_si)
        self.jepa_predictor = nn.Sequential(
            nn.LayerNorm(d_fuse),
            nn.Linear(d_fuse, d_fuse),
            nn.SiLU(),
            nn.Linear(d_fuse, d_fuse),
        )
        self.cal_jepa_predictor = nn.Sequential(
            nn.LayerNorm(d_cal),
            nn.Linear(d_cal, d_cal),
            nn.SiLU(),
            nn.Linear(d_cal, d_cal),
        )
        self.si_jepa_predictor = nn.Sequential(
            nn.LayerNorm(d_si),
            nn.Linear(d_si, d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
        )
        self.tobit_head = nn.Sequential(
            nn.Linear(d_cal, 80),
            nn.SiLU(),
            nn.Linear(80, 2 * 2 * 40),  # (2 views, 40 bars, [mu, log_sigma] in log1p(PE))
        )
        self.sigreg_loss = RegimeSIGRegLoss(n_directions=64, min_regime_batch=8, scale_by_n=True)
        self.vicreg_loss = VICRegStdCovLoss(gamma=1.0, eps=1e-4)
        self.koleo_loss = KoLeoLoss(eps=1e-4)
        self.tobit_loss = TobitCensoredLoss(pe_sat_threshold=13800.0)
        self.srd_loss = CrossPlaneSRDLoss()
        self.mdn_loss = PermInvariantMDNLoss()
        # Non-persistent detached queue (32 x d_fuse, 0 trunk params) eliminating small-batch B-1 rank cap
        self._queue_cap = 32
        self.register_buffer("_z_queue", torch.zeros((self._queue_cap, d_fuse), dtype=torch.float32), persistent=False)
        self.register_buffer("_q_ple", torch.tensor([0.2, 0.2, 0.2, 0.4], dtype=torch.float32), persistent=False)
        self._queue_count = 0
        self._queue_cursor = 0

    @torch.no_grad()
    def _enqueue_trunk(self, z_full: torch.Tensor) -> None:
        zf = z_full.detach().float()
        zf = torch.where(torch.isfinite(zf), zf, torch.zeros_like(zf))
        bsz = int(zf.shape[0])
        if bsz <= 0:
            return
        cap = self._queue_cap
        if bsz >= cap:
            self._z_queue.copy_(zf[-cap:])
            self._queue_cursor = 0
            self._queue_count = cap
            return
        end = self._queue_cursor + bsz
        if end <= cap:
            self._z_queue[self._queue_cursor : end].copy_(zf)
        else:
            first = cap - self._queue_cursor
            self._z_queue[self._queue_cursor :].copy_(zf[:first])
            self._z_queue[: bsz - first].copy_(zf[first:])
        self._queue_cursor = end % cap
        self._queue_count = min(cap, self._queue_count + bsz)

    @staticmethod
    def _sample_random_masks(
        bsz: int,
        dev: torch.device,
        *,
        jepa_2pass_asymmetric: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample randomized per-event silicon interior plane masks & contiguous cal block masks (zero sync!)."""
        # Mask 2 distinct interior silicon planes in [1..13] per event (keeping plane 0 visible)
        p_scores = torch.rand((bsz, 13), device=dev)
        top2 = torch.topk(p_scores, k=2, dim=-1).indices + 1  # (B, 2) in [1..13]
        masked_si = torch.zeros((bsz, N_PLANES_GEN6), dtype=torch.bool, device=dev)
        masked_si.scatter_(1, top2, True)

        if jepa_2pass_asymmetric:
            # Gen7 asymmetric JEPA: mask a contiguous ~30-40% block of 16..22 stations starting in [2..32]
            start_st = torch.randint(2, 33, (bsz, 1), device=dev)
            block_len = torch.randint(16, 23, (bsz, 1), device=dev)
        else:
            # Legacy: mask a random contiguous block of 4..8 calorimeter stations starting in [2..44]
            start_st = torch.randint(2, 45, (bsz, 1), device=dev)
            block_len = torch.randint(4, 9, (bsz, 1), device=dev)
        st_idx = torch.arange(N_STATIONS_GEN6, device=dev).unsqueeze(0)
        masked_cal = (st_idx >= start_st) & (st_idx < (start_st + block_len))
        return masked_si, masked_cal

    @staticmethod
    def _moe_load_balance_loss(
        moe_weights: torch.Tensor,
        o_route: torch.Tensor,
        *,
        mtl_head_mode: str = "clean_moe_54st",
        q_ple: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Load-balance loss on differentiable `(B, 4)` MoE/PLE weights.

        - `clean_moe_54st`: regime-anchored KL to `normalize(0.75 * mean(o_route[:, :4]) + 0.25 * 0.25)` + Switch aux.
        - `observable_film_ple`: KL to natural uniform-over-5-experts simplex `[0.2, 0.2, 0.2, 0.4]`
          for `w4 = [w_s0, w_s1, w_cls, w_vtx + w_kin]` (zero regime distortion on PLE shared experts).
        """
        with torch.amp.autocast(device_type=moe_weights.device.type, enabled=False):
            w = moe_weights.float()
            p = w.mean(dim=0).clamp_min(1e-6)
            p = p / p.sum().clamp_min(1e-6)
            if mtl_head_mode == "observable_film_ple":
                q_t = (
                    q_ple.to(device=w.device, dtype=torch.float32)
                    if q_ple is not None
                    else torch.tensor([0.2, 0.2, 0.2, 0.4], dtype=torch.float32, device=w.device)
                )
                return (q_t * (q_t.log() - p.clamp_min(1e-6).log())).sum()
            top_idx = w.detach().argmax(dim=-1)
            f = F.one_hot(top_idx, num_classes=4).float().mean(dim=0).detach()
            reg_raw = 0.75 * o_route[:, :4].detach().float().clamp_min(0.0).mean(dim=0) + 0.25 * 0.25
            q_reg = reg_raw / reg_raw.sum().clamp_min(1e-6)
            kl = (q_reg * (q_reg.clamp_min(1e-6).log() - p.clamp_min(1e-6).log())).sum()
            switch_aux = (4.0 * (f * p).sum() - 1.0).clamp_min(0.0)
            return kl + 0.25 * switch_aux

    def compute_loss(
        self,
        model: PinpointGen6UnifiedNet,
        obs_batch: Mapping[str, torch.Tensor],
        train_meta: Mapping[str, torch.Tensor] | None = None,
        *,
        ema_model: PinpointGen6UnifiedNet | None = None,
        masked_si_planes: torch.Tensor | None = None,
        masked_cal_stations: torch.Tensor | None = None,
        telemetry: Phase0CHealthTelemetry | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Single-backward anti-collapse EMA-JEPA + SIGReg/VICReg/KoLeo + MoE LB + SRD + LUPI loss."""
        bsz = int(obs_batch["o_route"].shape[0])
        dev = obs_batch["o_route"].device
        d_fuse = int(self.cfg.d_fuse)
        d_cal = int(self.cfg.d_cal)
        d_si = int(self.cfg.d_si)

        use_2pass = bool(getattr(self.cfg, "jepa_2pass_asymmetric", False))

        # 1. Stop-grad EMA target encoder pass first (free full dict before building online graphs!)
        if use_2pass:
            tgt_model = ema_model if ema_model is not None else model
            with torch.no_grad():
                _out_tgt = tgt_model(obs_batch, compute_lcag_logits=False)
                tgt_z_trunk = _out_tgt["z_event_trunk"].detach().float()
                tgt_st_h = _out_tgt["st_h"].detach().float()
                tgt_trk_mask = _out_tgt["trk_mask"].detach()
                tgt_trk_feat = _out_tgt["trk_feat"].detach().float()
                tgt_foveal = _out_tgt["foveal_tokens"].detach().float()
                tgt_z_si_s = _out_tgt["z_si_s"].detach().float()
                del _out_tgt
            out_full: dict[str, torch.Tensor] | None = None
        else:
            if ema_model is not None:
                with torch.no_grad():
                    _out_tgt = ema_model(obs_batch, compute_lcag_logits=False)
                    tgt_z_trunk = _out_tgt["z_event_trunk"].detach().float()
                    tgt_st_h = _out_tgt["st_h"].detach().float()
                    tgt_trk_mask = _out_tgt["trk_mask"].detach()
                    tgt_trk_feat = _out_tgt["trk_feat"].detach().float()
                    tgt_foveal = _out_tgt["foveal_tokens"].detach().float()
                    tgt_z_si_s = _out_tgt["z_si_s"].detach().float()
                    del _out_tgt

            # Full unmasked online pass (cache spec encoder output for exact LUPI reuse; skip unused LCAG logits)
            need_lupi_cache = model.varsurprise is not None
            out_full = model(obs_batch, compute_lcag_logits=False, _return_encoder_cache=need_lupi_cache)
            if ema_model is None:
                tgt_z_trunk = out_full["z_event_trunk"].detach().float()
                tgt_st_h = out_full["st_h"].detach().float()
                tgt_trk_mask = out_full["trk_mask"].detach()
                tgt_trk_feat = out_full["trk_feat"].detach().float()
                tgt_foveal = out_full["foveal_tokens"].detach().float()
                tgt_z_si_s = out_full["z_si_s"].detach().float()

            if telemetry is not None:
                telemetry.update(out_full["z_event_trunk"], out_full.get("moe_gate_mean"))

        # 2. Zero-leak randomized masked context pass Pi_M(X)
        rand_si, rand_cal = self._sample_random_masks(bsz, dev, jepa_2pass_asymmetric=use_2pass)
        if masked_si_planes is None:
            masked_si_planes = rand_si
        if masked_cal_stations is None:
            masked_cal_stations = rand_cal

        vis_batch = apply_zero_leak_masking(
            obs_batch,
            masked_si_planes=masked_si_planes,
            masked_cal_stations=masked_cal_stations,
            pitch_x_mm=self.cfg.pitch_x_mm,
            pitch_y_mm=self.cfg.pitch_y_mm,
            gen7_anchor_routing=bool(getattr(self.cfg, "gen7_anchor_routing", False)),
            gen74_elliptical_anchor=bool(getattr(self.cfg, "gen74_elliptical_anchor", False)),
        )
        need_lupi_ctx_cache = use_2pass and (model.varsurprise is not None)
        out_ctx = model(vis_batch, compute_lcag_logits=False, _return_encoder_cache=need_lupi_ctx_cache)
        if use_2pass and telemetry is not None:
            telemetry.update(out_ctx["z_event_trunk"], out_ctx.get("moe_gate_mean"))
        # In 2-pass asymmetric JEPA, all online regularizers/SRD/MDN/LUPI/Sophon-44 operate directly on out_ctx!
        out_online = out_ctx if use_2pass else out_full
        assert out_online is not None
        online_batch = vis_batch if use_2pass else obs_batch

        # 3. Anti-collapse Global JEPA (EMA LayerNorm target + unnormalized Smooth-L1 predictor)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z_tgt = F.layer_norm(tgt_z_trunk, (d_fuse,), eps=1e-6)
            z_pred = self.jepa_predictor(out_ctx["z_event_trunk"].float())
            l_jepa = F.smooth_l1_loss(z_pred, z_tgt, beta=1.0)

            # 4. Local Calorimeter Token JEPA (masked stations st_h)
            st_tgt = F.layer_norm(tgt_st_h, (d_cal,), eps=1e-6)
            st_pred = self.cal_jepa_predictor(out_ctx["st_h"].float())
            cal_per = F.smooth_l1_loss(st_pred, st_tgt, beta=1.0, reduction="none").mean(dim=-1)
            cal_m_f = masked_cal_stations.to(device=dev, dtype=torch.float32).reshape(bsz, -1)
            l_cal_jepa = (cal_per * cal_m_f).sum() / cal_m_f.sum().clamp_min(1.0)

            # 5. Local Silicon Token JEPA (FullPix foveal_tokens + active trk_feat; Centroid trk_feat + z_si_s)
            # Gate strictly on events with visible silicon in BOTH target and masked context (avoids predicting from zero input)
            has_si_tgt = obs_batch.get("has_si_obs", torch.zeros((bsz,), dtype=torch.bool, device=dev)).to(dev).bool()
            has_si_ctx = vis_batch.get("has_si_obs", has_si_tgt).to(dev).bool()
            has_si_both = has_si_tgt & has_si_ctx
            has_si_f = has_si_both.float()
            has_si_gate = (has_si_f.sum() > 0.5).float()

            trk_m_tgt = tgt_trk_mask.to(dev).bool() & has_si_both.unsqueeze(1)
            trk_w_tgt = trk_m_tgt.float()
            trk_w_ctx = (out_ctx["trk_mask"].to(dev).bool() & has_si_both.unsqueeze(1)).float()
            trk_ev_f = ((trk_w_tgt.sum(dim=1) > 0.5) & (trk_w_ctx.sum(dim=1) > 0.5)).float()
            trk_mean_tgt = (tgt_trk_feat * trk_w_tgt.unsqueeze(-1)).sum(dim=1) / trk_w_tgt.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            trk_mean_ctx = (out_ctx["trk_feat"].float() * trk_w_ctx.unsqueeze(-1)).sum(dim=1) / trk_w_ctx.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)
            trk_tgt_ln = F.layer_norm(trk_mean_tgt, (d_si,), eps=1e-6)
            trk_pred = self.si_jepa_predictor(trk_mean_ctx)
            trk_per = F.smooth_l1_loss(trk_pred, trk_tgt_ln, beta=1.0, reduction="none").mean(dim=-1)
            l_trk_jepa = ((trk_per * trk_ev_f).sum() / trk_ev_f.sum().clamp_min(1.0)) * (trk_ev_f.sum() > 0.5).float()

            if getattr(model, "use_fullpix_si", False):
                fov_tgt_ln = F.layer_norm(tgt_foveal, (d_si,), eps=1e-6)
                fov_pred = self.si_jepa_predictor(out_ctx["foveal_tokens"].float())
                fov_per = F.smooth_l1_loss(fov_pred, fov_tgt_ln, beta=1.0, reduction="none").mean(dim=(1, 2))
                l_fov_jepa = ((fov_per * has_si_f).sum() / has_si_f.sum().clamp_min(1.0)) * has_si_gate
                l_si_jepa = 0.5 * (l_fov_jepa + l_trk_jepa)
            else:
                zsi_tgt_ln = F.layer_norm(tgt_z_si_s, (d_si,), eps=1e-6)
                zsi_pred = self.si_jepa_predictor(out_ctx["z_si_s"].float())
                zsi_per = F.smooth_l1_loss(zsi_pred, zsi_tgt_ln, beta=1.0, reduction="none").mean(dim=-1)
                l_zsi_jepa = ((zsi_per * has_si_f).sum() / has_si_f.sum().clamp_min(1.0)) * has_si_gate
                l_si_jepa = 0.5 * (l_trk_jepa + l_zsi_jepa)

            # 6. Symmetric N-scaled SIGReg (live batch) + Queue-Augmented VICReg & KoLeo (eliminates B-1 rank cap!)
            reg_id = obs_batch.get("regime_obs_id", torch.full((bsz,), 2, dtype=torch.long, device=dev)).long().to(dev)
            reg_id_ctx = vis_batch.get("regime_obs_id", reg_id).long().to(dev)
            z_ctx_f = out_ctx["z_event_trunk"].float()
            n_q = min(self._queue_count, self._queue_cap)
            if n_q >= 2:
                q_z = self._z_queue[:n_q].detach()
                g_mult = min(4.0, float(bsz + n_q) / float(max(1, bsz)))
            else:
                q_z = None
                g_mult = 1.0

            if use_2pass:
                l_sigreg = self.sigreg_loss(z_ctx_f, reg_id_ctx)
                z_ctx_aug = torch.cat([z_ctx_f, q_z], dim=0) if q_z is not None else z_ctx_f
                lv_c, lc_c, lm_c = self.vicreg_loss(z_ctx_aug)
                l_vicreg_trunk_raw = 1.0 * lv_c + 0.04 * lc_c + 0.05 * lm_c
                l_vicreg_trunk = l_vicreg_trunk_raw * g_mult + l_vicreg_trunk_raw.detach() * (1.0 - g_mult)
                l_koleo = self.koleo_loss(z_ctx_f, keys=q_z)
                self._enqueue_trunk(z_ctx_f)
            else:
                assert out_full is not None
                z_full_f = out_full["z_event_trunk"].float()
                l_sigreg = 0.5 * (
                    self.sigreg_loss(z_full_f, reg_id)
                    + self.sigreg_loss(z_ctx_f, reg_id_ctx)
                )
                z_full_aug = torch.cat([z_full_f, q_z], dim=0) if q_z is not None else z_full_f
                z_ctx_aug = torch.cat([z_ctx_f, q_z], dim=0) if q_z is not None else z_ctx_f
                lv_f, lc_f, lm_f = self.vicreg_loss(z_full_aug)
                lv_c, lc_c, lm_c = self.vicreg_loss(z_ctx_aug)
                l_vicreg_trunk_raw = 0.5 * (
                    (1.0 * lv_f + 0.04 * lc_f + 0.05 * lm_f)
                    + (1.0 * lv_c + 0.04 * lc_c + 0.05 * lm_c)
                )
                l_vicreg_trunk = l_vicreg_trunk_raw * g_mult + l_vicreg_trunk_raw.detach() * (1.0 - g_mult)
                l_koleo = self.koleo_loss(z_full_f, keys=q_z)
                self._enqueue_trunk(z_full_f)

            lv_st, lc_st, _ = self.vicreg_loss(out_online["st_h"].reshape(-1, d_cal))
            l_vicreg_cal = 1.0 * lv_st + 0.04 * lc_st

            has_si_onl = has_si_ctx if use_2pass else has_si_tgt
            trk_act_mask = out_online["trk_mask"].to(dev).bool() & has_si_onl.unsqueeze(1)
            lv_trk, lc_trk, _ = self.vicreg_loss(
                out_online["trk_feat"].reshape(-1, d_si),
                mask=trk_act_mask.reshape(-1),
            )
            if getattr(model, "use_fullpix_si", False):
                n_fov = int(out_online["foveal_tokens"].shape[1])
                fov_act_mask = has_si_onl.unsqueeze(1).expand(bsz, n_fov)
                lv_fov, lc_fov, _ = self.vicreg_loss(
                    out_online["foveal_tokens"].reshape(-1, d_si),
                    mask=fov_act_mask.reshape(-1),
                )
                l_vicreg_si = 0.5 * ((1.0 * lv_fov + 0.04 * lc_fov) + (1.0 * lv_trk + 0.04 * lc_trk))
            else:
                lv_zsi, lc_zsi, _ = self.vicreg_loss(out_online["z_si_s"], mask=has_si_onl)
                l_vicreg_si = 0.5 * ((1.0 * lv_trk + 0.04 * lc_trk) + (1.0 * lv_zsi + 0.04 * lc_zsi))
            l_vicreg_tokens = 0.5 * (l_vicreg_cal + l_vicreg_si)

            # 7. MoE Router Z-Loss + Load Balance (on ctx view in 2-pass; both full & ctx in legacy 3-pass)
            head_mode = str(getattr(model.cfg, "mtl_head_mode", self.cfg.mtl_head_mode))
            if use_2pass:
                l_router_z = out_ctx.get("router_z_loss", torch.zeros((), dtype=torch.float32, device=dev)).float()
                if "moe_weights" in out_ctx:
                    l_moe_lb = self._moe_load_balance_loss(
                        out_ctx["moe_weights"], vis_batch["o_route"], mtl_head_mode=head_mode, q_ple=self._q_ple
                    )
                else:
                    l_moe_lb = torch.zeros((), dtype=torch.float32, device=dev)
            else:
                assert out_full is not None
                l_router_z = 0.5 * (
                    out_full.get("router_z_loss", torch.zeros((), dtype=torch.float32, device=dev)).float()
                    + out_ctx.get("router_z_loss", torch.zeros((), dtype=torch.float32, device=dev)).float()
                )
                if "moe_weights" in out_full and "moe_weights" in out_ctx:
                    l_moe_lb = 0.5 * (
                        self._moe_load_balance_loss(
                            out_full["moe_weights"], obs_batch["o_route"], mtl_head_mode=head_mode, q_ple=self._q_ple
                        )
                        + self._moe_load_balance_loss(
                            out_ctx["moe_weights"], vis_batch["o_route"], mtl_head_mode=head_mode, q_ple=self._q_ple
                        )
                    )
                else:
                    l_moe_lb = torch.zeros((), dtype=torch.float32, device=dev)

        # Tobit right-censored calorimeter bar energy infilling strictly in observed [PE] units!
        st_ctx = out_ctx["st_h"].float()  # (B, 54, d_cal)
        tobit_raw = self.tobit_head(st_ctx).view(bsz, 54, 2, 40, 2).permute(0, 2, 1, 3, 4)  # (B, 2, 54, 40, 2)
        if "scint_pe_grid" in obs_batch:
            pe_tgt = obs_batch["scint_pe_grid"].float()
        elif "bar_pe_sat" in obs_batch and "bar_cu_seqlens" in obs_batch:
            enc = obs_batch.get("bar_view_idx_encoding", "linear40")
            if not isinstance(enc, str):
                enc = "linear40"
            pe_tgt, _, _ = scatter_bar_csr_to_grid(
                obs_batch["bar_pe_sat"],
                obs_batch.get("bar_time_ns", torch.full_like(obs_batch["bar_pe_sat"], -1.0)),
                obs_batch["bar_station"],
                obs_batch["bar_view_idx"],
                obs_batch["bar_cu_seqlens"],
                view_idx_encoding=enc,
            )
        else:
            pe_tgt = torch.zeros((bsz, 2, N_STATIONS_GEN6, 40), dtype=torch.float32, device=dev)
        cal_mask_grid = masked_cal_stations[:, None, :, None].expand(bsz, 2, 54, 40)
        l_tobit = self.tobit_loss(tobit_raw[..., 0], tobit_raw[..., 1], pe_tgt, mask=cal_mask_grid)

        # Non-circular Cross-Plane SRD zero-truth self-supervision (adjacent-plane geometric consensus!)
        if (
            out_online["srd_plane_logits"].numel() > 0
            and out_online["subhit_xyz_mm"].shape[0] == out_online["srd_plane_logits"].shape[0]
            and "cl_plane" in online_batch
            and "batch_cl_ptr" in online_batch
        ):
            if "active_si_cl_idx" in out_online and "active_si_cl_ptr" in out_online:
                srd_pl = online_batch["cl_plane"].index_select(
                    0, out_online["active_si_cl_idx"].to(device=dev, dtype=torch.int64)
                )
                srd_ptr = out_online["active_si_cl_ptr"]
            elif "active_si_cl_mask" in out_online and "active_si_cl_ptr" in out_online:
                srd_pl = online_batch["cl_plane"][out_online["active_si_cl_mask"]]
                srd_ptr = out_online["active_si_cl_ptr"]
            else:
                srd_pl = online_batch["cl_plane"]
                srd_ptr = online_batch["batch_cl_ptr"]
            srd_tgt = _compute_adjacent_plane_srd_consensus(
                out_online["subhit_xyz_mm"],
                srd_pl,
                srd_ptr,
            )
            l_srd = self.srd_loss(out_online["srd_plane_logits"], srd_tgt)
        else:
            l_srd = torch.zeros((), dtype=torch.float32, device=dev)

        # Permutation-Invariant MDN loss when multi-hit targets are provided in train_meta
        l_mdn = torch.zeros((), dtype=torch.float32, device=dev)
        if (
            not use_2pass
            and train_meta is not None
            and "mdn_tgt_offsets_mm" in train_meta
            and "mdn_tgt_valid_mask" in train_meta
            and "mdn_offsets_mm" in out_online
            and out_online["mdn_offsets_mm"].shape[0] > 0
        ):
            tgt_off = train_meta["mdn_tgt_offsets_mm"].to(dev)
            tgt_val = train_meta["mdn_tgt_valid_mask"].to(dev)
            tgt_mult = train_meta["mdn_tgt_mult_label"].to(dev) if "mdn_tgt_mult_label" in train_meta else None
            act_cl_mask = out_online.get("active_si_cl_mask")
            act_cl_idx = out_online.get("active_si_cl_idx")
            if act_cl_mask is not None and int(act_cl_mask.shape[0]) == int(tgt_off.shape[0]):
                if act_cl_idx is not None:
                    i_act = act_cl_idx.to(device=dev, dtype=torch.int64)
                    tgt_off = tgt_off.index_select(0, i_act)
                    tgt_val = tgt_val.index_select(0, i_act)
                    if tgt_mult is not None and int(tgt_mult.shape[0]) == int(act_cl_mask.shape[0]):
                        tgt_mult = tgt_mult.index_select(0, i_act)
                else:
                    m_act = act_cl_mask.to(device=dev, dtype=torch.bool)
                    tgt_off = tgt_off[m_act]
                    tgt_val = tgt_val[m_act]
                    if tgt_mult is not None and int(tgt_mult.shape[0]) == int(m_act.shape[0]):
                        tgt_mult = tgt_mult[m_act]
            n_m = min(int(out_online["mdn_offsets_mm"].shape[0]), int(tgt_off.shape[0]))
            if n_m > 0:
                l_mdn = self.mdn_loss(
                    out_online["mdn_offsets_mm"][:n_m],
                    out_online["mdn_cov_mm2"][:n_m],
                    out_online["mult_logits"][:n_m],
                    tgt_off[:n_m],
                    tgt_val[:n_m],
                    tgt_mult[:n_m] if tgt_mult is not None else None,
                )

        # PID-CoMM orthogonality + M3-VarJEPA unsupervised world model
        l_comm = out_online.get("pid_orth_loss", torch.zeros((), dtype=torch.float32, device=dev))
        if "varpred_all_per_evt" in out_online:
            l_comm = l_comm + 0.1 * out_online["varpred_all_per_evt"].mean()

        # FullPix -> ScintOnly LUPI distillation (exact active-Si slicing + zero-leak spec_encoder reuse!)
        l_lupi = torch.zeros((), dtype=torch.float32, device=dev)
        if model.varsurprise is not None:
            has_si = online_batch.get("has_si_obs", torch.zeros((bsz,), dtype=torch.bool, device=dev)).to(dev).bool()
            act_lupi_idx = torch.nonzero(has_si, as_tuple=False).squeeze(-1)
            if int(act_lupi_idx.shape[0]) > 0:
                act_obs = slice_obs_batch_for_lupi(online_batch, act_lupi_idx)
                stripped_act = strip_silicon_observables(
                    act_obs,
                    gen7_anchor_routing=bool(getattr(self.cfg, "gen7_anchor_routing", False)),
                    gen74_elliptical_anchor=bool(getattr(self.cfg, "gen74_elliptical_anchor", False)),
                )
                spec_c = out_online.get("_cache_spec_out")
                pre_spec = (
                    {
                        k: (v.index_select(0, act_lupi_idx) if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz else v)
                        for k, v in spec_c.items()
                    }
                    if isinstance(spec_c, Mapping)
                    else None
                )
                out_stu = model(
                    stripped_act,
                    compute_lcag_logits=False,
                    _precomputed_spec_out=pre_spec,
                )
                teacher_act = {
                    k: out_online[k].index_select(0, act_lupi_idx)
                    for k in ("st_h", "logits7", "v_pv_mm", "si_micro_target_5d")
                    if k in out_online
                }
                st_e_act = out_online["e_hat_grid"].detach().index_select(0, act_lupi_idx).float().sum(dim=(1, 3))
                l_lupi = model.varsurprise.compute_lupi_distillation_loss(
                    teacher_act,
                    out_stu,
                    st_e_act,
                    torch.ones((int(act_lupi_idx.shape[0]),), dtype=torch.bool, device=dev),
                )

        # Optional labeled MC Sophon-44 supervision (strictly masked to is_labeled_mc & valid [0..43]!)
        l_sig44 = torch.zeros((), dtype=torch.float32, device=dev)
        if train_meta is not None and "sig44_label" in train_meta:
            is_lab = train_meta.get("is_labeled_mc", torch.ones((bsz,), dtype=torch.bool, device=dev)).float().to(dev)
            raw_y44 = train_meta["sig44_label"].long().to(dev)
            is_lab = is_lab * ((raw_y44 >= 0) & (raw_y44 < 44)).float()
            y44 = raw_y44.clamp(0, 43)
            ce44 = F.cross_entropy(out_online["sig44_logits"].float(), y44, reduction="none")
            l_sig44 = (ce44 * is_lab).sum() / is_lab.sum().clamp_min(1.0)

        total = (
            0.50 * l_jepa
            + 0.25 * l_cal_jepa
            + 0.25 * l_si_jepa
            + 0.25 * l_tobit
            + 0.20 * l_srd
            + 0.25 * l_mdn
            + 0.50 * l_comm
            + 0.20 * l_lupi
            + 0.40 * l_sig44
            + 0.15 * l_sigreg
            + 0.50 * l_vicreg_trunk
            + 0.15 * l_vicreg_tokens
            + 0.05 * l_koleo
            + 0.01 * l_router_z
            + 0.05 * l_moe_lb
        )
        return total, {
            "loss_total": total.detach(),
            "loss_jepa": l_jepa.detach(),
            "loss_cal_jepa": l_cal_jepa.detach(),
            "loss_si_jepa": l_si_jepa.detach(),
            "loss_sigreg": l_sigreg.detach(),
            "loss_vicreg_trunk": l_vicreg_trunk.detach(),
            "loss_vicreg_tokens": l_vicreg_tokens.detach(),
            "loss_koleo": l_koleo.detach(),
            "loss_router_z": l_router_z.detach(),
            "loss_moe_lb": l_moe_lb.detach(),
            "loss_tobit": l_tobit.detach(),
            "loss_srd": l_srd.detach(),
            "loss_mdn": l_mdn.detach(),
            "loss_lupi": l_lupi.detach(),
            "loss_sig44": l_sig44.detach(),
        }


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _capture_rng_state(dev: torch.device) -> dict[str, Any]:
    cuda_state = None
    if dev.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state(dev).cpu()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
        "cuda": cuda_state,
    }


def _restore_rng_state(
    rng_state: Mapping[str, Any] | None,
    *,
    dev: torch.device,
    fallback_seed: int,
    start_epoch: int,
) -> None:
    if isinstance(rng_state, Mapping):
        py_s = rng_state.get("python")
        if py_s is not None:
            random.setstate(py_s)
        np_s = rng_state.get("numpy")
        if np_s is not None:
            np.random.set_state(np_s)
        th_s = rng_state.get("torch")
        if isinstance(th_s, torch.Tensor):
            torch.set_rng_state(th_s.to(device="cpu", dtype=torch.uint8))
        cu_s = rng_state.get("cuda")
        if dev.type == "cuda" and torch.cuda.is_available() and isinstance(cu_s, torch.Tensor):
            torch.cuda.set_rng_state(cu_s.to(device="cpu", dtype=torch.uint8), dev)
    elif start_epoch > 0:
        _seed_everything(int(fallback_seed) + 10007 * int(start_epoch))


class _MixedLabelSSLDataset(Dataset):
    """Picklable tagged wrapper multiplexing labeled MC (`src=0`) and Pure-SSL (`src=1`) datasets."""

    def __init__(self, lab_ds: Dataset, ssl_ds: Dataset) -> None:
        self.lab_ds = lab_ds
        self.ssl_ds = ssl_ds

    def __len__(self) -> int:
        return len(self.lab_ds) + len(self.ssl_ds)

    def __getitem__(self, tag_idx: tuple[int, int]) -> tuple[int, Any]:
        src, idx = tag_idx
        if int(src) == 0:
            return 0, self.lab_ds[int(idx)]
        return 1, self.ssl_ds[int(idx)]

    def __getitems__(self, tag_indices: Sequence[tuple[int, int]]) -> tuple[_PrecollatedGen6Batch, _PrecollatedGen6Batch] | list[tuple[int, Any]]:
        if hasattr(self.lab_ds, "__getitems__") and hasattr(self.ssl_ds, "__getitems__"):
            lab_idx = [int(i) for src, i in tag_indices if int(src) == 0]
            ssl_idx = [int(i) for src, i in tag_indices if int(src) == 1]
            if lab_idx and ssl_idx:
                return (
                    self.lab_ds.__getitems__(lab_idx),  # type: ignore[operator]
                    self.ssl_ds.__getitems__(ssl_idx),  # type: ignore[operator]
                )
        return [self[ti] for ti in tag_indices]


def _collate_mixed_ssl_tagged(
    tagged_batch: Sequence[tuple[int, tuple[Mapping[str, Any], Mapping[str, Any]]]]
    | tuple[_PrecollatedGen6Batch, _PrecollatedGen6Batch],
) -> tuple[Any, dict[str, torch.Tensor]]:
    if (
        isinstance(tagged_batch, tuple)
        and len(tagged_batch) == 2
        and isinstance(tagged_batch[0], _PrecollatedGen6Batch)
        and isinstance(tagged_batch[1], _PrecollatedGen6Batch)
    ):
        return collate_pure_ssl_mixed_batch(tagged_batch[0], tagged_batch[1], scatter_cal_grid=False)
    lab_items = [item for src, item in tagged_batch if int(src) == 0]
    ssl_items = [item for src, item in tagged_batch if int(src) == 1]
    return collate_pure_ssl_mixed_batch(lab_items, ssl_items, scatter_cal_grid=False)


def _collate_phase0c_varlen(
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=False)


def _to_device_dict(d: Mapping[str, Any], dev: torch.device) -> dict[str, Any]:
    # Synchronous H2D (non_blocking=False) matches train_phase1_wsd.py v2 (H100 NVL cu125 + triton 3.3.1 race guard).
    return {k: (v.to(dev, non_blocking=False) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def _materialize_phase0c_losses(diag: Mapping[str, torch.Tensor]) -> dict[str, float]:
    return {k: float(v.detach().cpu()) for k, v in diag.items()}


def _gpu_peak_mb(dev: torch.device) -> float:
    if dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    return 0.0


def _log_phase0c_progress(
    *,
    tag: str,
    epoch: int,
    n_epochs: int,
    step: int,
    total_steps: int,
    lr: float,
    evt_per_s: float,
    losses: Mapping[str, float],
    dev: torch.device,
    health: Mapping[str, Any] | None = None,
    grad_scale: float = 1.0,
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    health_part = ""
    if health:
        moe_vals = health.get("moe", [])
        moe_s = ",".join(f"{float(x):.3f}" for x in moe_vals)
        health_part = (
            f" erank={float(health.get('erank', 0.0)):.2f}"
            f" PR={float(health.get('pr', 0.0)):.2f}"
            f" dead_dims={int(health.get('dead_dims', 0))}"
            f" cos_sim={float(health.get('cos_sim', 0.0)):.3f}"
            f" moe_max={float(health.get('moe_max', 0.0)):.3f}"
            f" moe=[{moe_s}]"
            f" scale={float(grad_scale):.1f}"
            f" max_act={float(health.get('max_act', 0.0)):.2f}"
        )
    print(
        f"[{ts}] [Phase0C/{tag}] ep={epoch + 1}/{max(1, n_epochs)} "
        f"step={step}/{total_steps} lr={lr:.3e} evt/s={evt_per_s:.1f} "
        f"total={float(losses.get('loss_total', 0.0)):.4f} "
        f"jepa={float(losses.get('loss_jepa', 0.0)):.4f} "
        f"cal_j={float(losses.get('loss_cal_jepa', 0.0)):.4f} "
        f"si_j={float(losses.get('loss_si_jepa', 0.0)):.4f} "
        f"tobit={float(losses.get('loss_tobit', 0.0)):.4f} "
        f"srd={float(losses.get('loss_srd', 0.0)):.4f} "
        f"sigreg={float(losses.get('loss_sigreg', 0.0)):.4f} "
        f"vic_t={float(losses.get('loss_vicreg_trunk', 0.0)):.4f}"
        f"{health_part} "
        f"gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
        flush=True,
    )


def _save_phase0c_checkpoint(
    path: Path,
    *,
    epoch: int,
    step: int,
    cfg: Gen6Config,
    model: PinpointGen6UnifiedNet,
    wrapper: Phase0CPretrainWrapper,
    opt: HybridMuonAdamW,
    sched: WSDScheduler,
    scaler: torch.amp.GradScaler,
    last_losses: Mapping[str, float],
    ema_model: PinpointGen6UnifiedNet | None = None,
) -> str:
    loss_total = float(last_losses.get("loss_total", 0.0)) if last_losses else 0.0
    if not math.isfinite(loss_total) or not _all_model_params_finite(model):
        print(
            f"[WARN][Phase0C] Refusing to overwrite {path}: non-finite model weights or loss_total={loss_total}!",
            flush=True,
        )
        return str(path)
    if ema_model is not None and not _all_model_params_finite(ema_model):
        print(
            f"[WARN][Phase0C] Refusing to overwrite {path}: non-finite ema_model weights!",
            flush=True,
        )
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    dev = next(model.parameters()).device
    payload: dict[str, Any] = {
        "epoch": int(epoch),
        "step": int(step),
        "config_sha256": cfg.config_sha256(),
        "model_state_dict": model.state_dict(),
        "wrapper_state_dict": wrapper.state_dict(),
        "optimizer_state_dict": opt.state_dict(),
        "scheduler_state_dict": sched.state_dict(),
        "rng_state": _capture_rng_state(dev),
        "last_losses": dict(last_losses),
    }
    if ema_model is not None:
        payload["ema_model_state_dict"] = ema_model.state_dict()
    if scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)
    return str(path)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pinpoint-Gen6 Phase-0C SRD-PixelJEPA + SuperJEPA Pretraining CLI")
    p.add_argument("--config", type=str, required=True, help="Path to Gen6 YAML config.")
    p.add_argument("--signoff", "--signoff-json", dest="signoff", type=str, default=None, help="Path to pre_train_audit_signoff.json (MANDATORY unless --smoke-test-only).")
    p.add_argument("--smoke-test-only", action="store_true", help="Local unit-test smoke mode (bypasses Gate-0 signoff only for synthetic micro-tests).")
    p.add_argument("--train-shards", type=str, nargs="*", default=None, help="Labeled Gen6-Train (r in 0..9) mmap shard directories.")
    p.add_argument("--ssl-shards", type=str, nargs="*", default=None, help="Unlabeled Pure-SSL (r == 14) mmap shard directories.")
    p.add_argument("--out-dir", "--output-dir", dest="output_dir", type=str, default="/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/phase0c")
    p.add_argument("--resume", type=str, default=None, help="Optional checkpoint to resume Phase-0C pretraining.")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-batches per optimizer step (>= 1).")
    p.add_argument("--ssl-per-batch", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200, help="Sync & print progress every N steps (and at epoch end).")
    p.add_argument("--max-steps", type=int, default=None, help="Optional hard step cap (useful for smoke tests).")
    p.add_argument("--grad-clip", type=float, default=None, help="Override optimizer.grad_clip_norm from YAML (default: YAML or 2.0).")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    guard, signoff_info = enforce_startup_governance(
        signoff_path=args.signoff,
        smoke_test_only=args.smoke_test_only,
    )
    with guard:
        cfg, raw_yaml = load_gen6_yaml_bundle(args.config)
        _seed_everything(int(args.seed))
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        amp_dtype = select_gen6_amp_dtype(dev)
        use_amp = (amp_dtype in (torch.float16, torch.bfloat16)) and (dev.type == "cuda")
        use_scaler = use_amp and (amp_dtype == torch.float16)
        log_every = max(0, int(args.log_every))
        grad_accum = int(args.grad_accum)
        if grad_accum < 1:
            raise ValueError(f"--grad-accum must be >= 1, got {grad_accum}")

        # Parse YAML optimizer & WSD schedule sections (mirroring train_phase1_wsd.py)
        opt_cfg = raw_yaml.get("optimizer", {}) if isinstance(raw_yaml.get("optimizer"), Mapping) else {}
        muon_c = opt_cfg.get("muon_group", {}) if isinstance(opt_cfg.get("muon_group"), Mapping) else {}
        adamw_c = opt_cfg.get("adamw_group", {}) if isinstance(opt_cfg.get("adamw_group"), Mapping) else {}
        opt_type = str(opt_cfg.get("type", cfg.optimizer))
        betas_raw = adamw_c.get("betas", (0.9, 0.98))
        adamw_betas = (float(betas_raw[0]), float(betas_raw[1]))
        adamw_lr = float(adamw_c.get("lr", 1.0e-3))
        adamw_wd = float(adamw_c.get("weight_decay", 1.0e-2))
        llrd_decay = float(adamw_c.get("llrd_decay", 0.85))
        cal_desat_lr_mult = float(adamw_c.get("cal_desat_lr_mult", 0.50))
        grad_clip_norm = float(args.grad_clip) if args.grad_clip is not None else float(opt_cfg.get("grad_clip_norm", 2.0))

        sched_cfg = raw_yaml.get("schedule_wsd", {}) if isinstance(raw_yaml.get("schedule_wsd"), Mapping) else {}
        p1a_cfg = sched_cfg.get("phase1a_stable", {}) if isinstance(sched_cfg.get("phase1a_stable"), Mapping) else {}
        p1b_cfg = sched_cfg.get("phase1b_cooldown", {}) if isinstance(sched_cfg.get("phase1b_cooldown"), Mapping) else {}
        warmup_frac = float(sched_cfg.get("warmup_frac", p1a_cfg.get("warmup_frac", 0.08)))
        stable_frac = float(sched_cfg.get("stable_frac", 0.72))
        decay_shape = str(sched_cfg.get("decay_shape", p1b_cfg.get("decay_shape", "cosine_to_0p02")))

        model = PinpointGen6UnifiedNet(cfg).to(dev)
        ema_model = copy.deepcopy(model).eval()
        for p in ema_model.parameters():
            p.requires_grad_(False)
        wrapper = Phase0CPretrainWrapper(cfg).to(dev)
        augmentor = DiffCMOSSensorAugmentor().to(dev) if cfg.enable_diffsensor_fullpix_bridge else None
        telemetry = Phase0CHealthTelemetry(int(cfg.d_fuse), dev, capacity=256)

        all_params = list(model.named_parameters()) + list(wrapper.named_parameters())
        param_list = [p for _, p in all_params]
        opt = HybridMuonAdamW(
            all_params,
            muon_lr=float(muon_c.get("lr", 2.0e-3)),
            muon_momentum=float(muon_c.get("momentum", 0.95)),
            muon_ns_steps=int(muon_c.get("ns_steps", 5)),
            muon_weight_decay=float(muon_c.get("weight_decay", 3.0e-4)),
            adamw_lr=adamw_lr,
            adamw_betas=adamw_betas,
            adamw_weight_decay=adamw_wd,
            llrd_decay=llrd_decay,
            cal_desat_lr_mult=cal_desat_lr_mult,
            use_muon=(opt_type == "hybrid_muon_adamw"),
            enable_cautious_muon=bool(getattr(cfg, "enable_cautious_muon", False)),
            enable_torch_compile=bool(getattr(cfg, "enable_torch_compile", False)),
        )
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

        # Build data iterator: real R3 shards when provided, or active synthetic batches in smoke mode
        drop_last_lab = False
        if args.train_shards:
            lab_ds = Gen6MmapR3Dataset(
                args.train_shards,
                include_truth=True,
                gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
            )
            ssl_ds = (
                Gen6MmapR3Dataset(
                    args.ssl_shards,
                    is_pure_ssl=True,
                    gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                    gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                    gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
                )
                if args.ssl_shards
                else None
            )
            if ssl_ds is not None:
                n_lab_b = max(1, int(args.batch_size) - int(args.ssl_per_batch))
                n_ssl_b = max(1, int(args.ssl_per_batch))
                sampler = PureSSLMixedBatchSampler(
                    len(lab_ds),
                    len(ssl_ds),
                    n_labeled_per_batch=n_lab_b,
                    n_ssl_per_batch=n_ssl_b,
                    seed=int(args.seed),
                )
                n_micro_per_epoch = len(sampler)
            else:
                sampler = None
                bsz_p0c = int(args.batch_size)
                drop_last_lab = len(lab_ds) >= bsz_p0c
                n_micro_per_epoch = (
                    max(1, len(lab_ds) // bsz_p0c)
                    if drop_last_lab
                    else max(1, (len(lab_ds) + bsz_p0c - 1) // bsz_p0c)
                )
            steps_per_epoch = max(1, (n_micro_per_epoch + grad_accum - 1) // grad_accum)
        else:
            lab_ds = None
            ssl_ds = None
            sampler = None
            drop_last_lab = False
            steps_per_epoch = int(args.max_steps) if args.max_steps is not None else (2 if args.smoke_test_only else 0)

        n_epochs = int(args.epochs)
        total_steps = max(1, n_epochs * max(1, steps_per_epoch))
        if args.max_steps is not None:
            total_steps = min(total_steps, int(args.max_steps))
        sched = WSDScheduler(
            opt,
            total_steps=total_steps,
            warmup_frac=warmup_frac,
            stable_frac=stable_frac,
            decay_shape=decay_shape,
        )

        start_step = 0
        start_epoch = 0
        last_completed_epoch = -1
        last_losses: dict[str, float] = {}
        if args.resume is not None and Path(args.resume).is_file():
            ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
            ckpt_sha = ckpt.get("config_sha256")
            cur_sha = cfg.config_sha256()
            if ckpt_sha is not None and str(ckpt_sha) != cur_sha:
                raise ValueError(
                    f"Phase-0C --resume config_sha256 mismatch: checkpoint={ckpt_sha} vs current={cur_sha}."
                )
            model.load_state_dict(ckpt["model_state_dict"])
            if "ema_model_state_dict" in ckpt:
                ema_model.load_state_dict(ckpt["ema_model_state_dict"])
            else:
                ema_model.load_state_dict(model.state_dict())
            ema_model.eval()
            for p in ema_model.parameters():
                p.requires_grad_(False)
            if "wrapper_state_dict" in ckpt:
                wrapper.load_state_dict(ckpt["wrapper_state_dict"], strict=False)
            if "optimizer_state_dict" in ckpt:
                try:
                    opt.load_state_dict(ckpt["optimizer_state_dict"])
                except ValueError as exc:
                    print(
                        f"[WARN][Phase0C] Skipping incompatible legacy optimizer_state_dict on --resume ({exc}); "
                        "reinitializing optimizer moments cleanly.",
                        flush=True,
                    )
            start_step = int(ckpt.get("step", 0))
            last_completed_epoch = int(ckpt.get("epoch", -1))
            start_epoch = max(0, last_completed_epoch + 1)
            if "scheduler_state_dict" in ckpt:
                sd_sched = ckpt["scheduler_state_dict"]
                if int(sd_sched.get("total_steps", -1)) == total_steps:
                    sched.load_state_dict(sd_sched)
                else:
                    saved_base = sd_sched.get("base_lrs")
                    if isinstance(saved_base, (list, tuple)) and len(saved_base) == len(opt.param_groups):
                        sched.base_lrs = [float(x) for x in saved_base]
                    if start_step > 0:
                        sched.step(max(0, start_step - 1))
                    sched.last_step = start_step
            if "scaler_state_dict" in ckpt and scaler.is_enabled():
                scaler.load_state_dict(ckpt["scaler_state_dict"])
                if scaler.get_scale() > FP16_MAX_GRAD_SCALE:
                    if getattr(scaler, "_scale", None) is not None:
                        scaler.update(FP16_MAX_GRAD_SCALE)
                    else:
                        scaler._init_scale = FP16_MAX_GRAD_SCALE
            if isinstance(ckpt.get("last_losses"), Mapping):
                last_losses = {k: float(v) for k, v in ckpt["last_losses"].items()}
            _restore_rng_state(
                ckpt.get("rng_state"),
                dev=dev,
                fallback_seed=int(args.seed),
                start_epoch=start_epoch,
            )

        # Selective torch.compile on static-shape hot sub-modules (after deepcopy & --resume load_state_dict!)
        compiled_submods = maybe_compile_gen6_submodules(model, cfg, dev)
        if compiled_submods:
            print(f"[Phase0C] Selectively compiled sub-modules: {compiled_submods}", flush=True)

        model.train()
        ema_model.eval()
        wrapper.train()
        step = start_step
        ema_updates = 0
        skipped_steps = 0
        last_diag: dict[str, torch.Tensor] | None = None
        last_health: dict[str, Any] = {}
        logged_step = -1
        latest_ckpt_path: str | None = None

        def _run_one_step(
            obs_b: Mapping[str, Any],
            meta_b: Mapping[str, Any] | None,
            *,
            accum_steps: int = 1,
            is_accum_start: bool = True,
            is_accum_end: bool = True,
        ) -> dict[str, torch.Tensor]:
            nonlocal step, ema_updates, skipped_steps
            obs_dev = _to_device_dict(obs_b, dev)
            if augmentor is not None:
                obs_dev = augmentor(obs_dev, sigma_target_um=getattr(cfg, "diffsensor_sigma_um", None))
            meta_dev = _to_device_dict(meta_b, dev) if meta_b is not None else None

            if is_accum_start:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                loss, diag = wrapper.compute_loss(
                    model,
                    obs_dev,
                    meta_dev,
                    ema_model=ema_model,
                    telemetry=telemetry,
                )
            scaled_loss = loss / float(accum_steps) if accum_steps > 1 else loss
            did_step = False
            if use_scaler:
                scaler.scale(scaled_loss).backward()
                if is_accum_end:
                    scaler.unscale_(opt)
                    total_norm = torch.nn.utils.clip_grad_norm_(param_list, grad_clip_norm)
                    if torch.isfinite(total_norm):
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() > FP16_MAX_GRAD_SCALE:
                            scaler.update(FP16_MAX_GRAD_SCALE)
                        did_step = True
                    else:
                        opt.zero_grad(set_to_none=True)
                        scaler.update(max(1.0, float(scaler.get_scale()) * 0.5))
                        skipped_steps += 1
            else:
                scaled_loss.backward()
                if is_accum_end:
                    total_norm = torch.nn.utils.clip_grad_norm_(param_list, grad_clip_norm)
                    if torch.isfinite(total_norm):
                        opt.step()
                        did_step = True
                    else:
                        opt.zero_grad(set_to_none=True)
                        skipped_steps += 1
                        if skipped_steps <= 5 or (skipped_steps % 50 == 0):
                            print(
                                f"[WARN][Phase0C] Skipping optimizer step at step={step}: "
                                f"non-finite grad norm (skipped_steps={skipped_steps}).",
                                flush=True,
                            )
            if is_accum_end:
                if did_step:
                    tau = _ema_tau(step, total_steps)
                    _update_ema_model(ema_model, model, tau)
                    ema_updates += 1
                sched.step(step)
                step += 1
            return diag

        if lab_ds is not None:
            out_dir = Path(args.output_dir)
            n_workers = int(args.num_workers)
            if sampler is not None and ssl_ds is not None:
                mixed_ds = _MixedLabelSSLDataset(lab_ds, ssl_ds)
                loader: DataLoader = DataLoader(
                    mixed_ds,
                    batch_sampler=sampler,
                    num_workers=n_workers,
                    # Disable pinned-memory async staging to match train_phase1_wsd.py v2 alongside torch.compile.
                    pin_memory=False,
                    persistent_workers=(n_workers > 0),
                    prefetch_factor=(2 if n_workers > 0 else None),
                    collate_fn=_collate_mixed_ssl_tagged,
                )
            else:
                loader = DataLoader(
                    lab_ds,
                    batch_size=int(args.batch_size),
                    shuffle=True,
                    drop_last=drop_last_lab,
                    num_workers=n_workers,
                    # Disable pinned-memory async staging to match train_phase1_wsd.py v2 alongside torch.compile.
                    pin_memory=False,
                    persistent_workers=(n_workers > 0),
                    prefetch_factor=(2 if n_workers > 0 else None),
                    collate_fn=_collate_phase0c_varlen,
                )

            win_t0 = time.perf_counter()
            win_events = 0
            for ep in range(start_epoch, n_epochs):
                if args.max_steps is not None and step >= int(args.max_steps):
                    break
                if sampler is not None:
                    sampler.set_epoch(ep)
                ep_hit_max_steps = False
                ep_last_diag: dict[str, torch.Tensor] | None = None
                n_micro_ep = len(loader)
                cur_accum_window = grad_accum
                for mb_idx, (obs_b, meta_b) in enumerate(loader):
                    if args.max_steps is not None and step >= int(args.max_steps):
                        ep_hit_max_steps = True
                        break
                    is_accum_start = (mb_idx % grad_accum) == 0
                    is_last_mb = (mb_idx + 1) == n_micro_ep
                    is_accum_end = ((mb_idx + 1) % grad_accum == 0) or is_last_mb
                    if is_accum_start:
                        cur_accum_window = min(grad_accum, n_micro_ep - mb_idx)

                    bsz_cur = int(obs_b["o_route"].shape[0])
                    diag = _run_one_step(
                        obs_b,
                        meta_b,
                        accum_steps=cur_accum_window,
                        is_accum_start=is_accum_start,
                        is_accum_end=is_accum_end,
                    )
                    last_diag = diag
                    ep_last_diag = diag
                    win_events += bsz_cur
                    if is_accum_end and log_every > 0 and (step % log_every == 0):
                        last_losses = _materialize_phase0c_losses(diag)
                        last_health = telemetry.compute_metrics()
                        dt = max(time.perf_counter() - win_t0, 1e-6)
                        _log_phase0c_progress(
                            tag="step",
                            epoch=ep,
                            n_epochs=n_epochs,
                            step=step,
                            total_steps=total_steps,
                            lr=float(opt.param_groups[0]["lr"]),
                            evt_per_s=float(win_events) / dt,
                            losses=last_losses,
                            dev=dev,
                            health=last_health,
                            grad_scale=float(scaler.get_scale()) if use_scaler else 1.0,
                        )
                        logged_step = step
                        win_t0 = time.perf_counter()
                        win_events = 0

                if ep_last_diag is not None and step != logged_step:
                    last_losses = _materialize_phase0c_losses(ep_last_diag)
                    last_health = telemetry.compute_metrics()
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    _log_phase0c_progress(
                        tag="epoch_end" if not ep_hit_max_steps else "max_steps",
                        epoch=ep,
                        n_epochs=n_epochs,
                        step=step,
                        total_steps=total_steps,
                        lr=float(opt.param_groups[0]["lr"]),
                        evt_per_s=float(win_events) / dt,
                        losses=last_losses,
                        dev=dev,
                        health=last_health,
                        grad_scale=float(scaler.get_scale()) if use_scaler else 1.0,
                    )
                    logged_step = step
                    win_t0 = time.perf_counter()
                    win_events = 0

                if not ep_hit_max_steps:
                    last_completed_epoch = ep
                    latest_ckpt_path = _save_phase0c_checkpoint(
                        out_dir / "latest.pt",
                        epoch=ep,
                        step=step,
                        cfg=cfg,
                        model=model,
                        wrapper=wrapper,
                        opt=opt,
                        sched=sched,
                        scaler=scaler,
                        last_losses=last_losses,
                        ema_model=ema_model,
                    )
            del loader
        elif args.smoke_test_only:
            n_smoke = int(args.max_steps) if args.max_steps is not None else 2
            bsz_s = min(int(args.batch_size), 4)
            win_t0 = time.perf_counter()
            win_events = 0
            n_micro_smoke = n_smoke * grad_accum
            for s_i in range(n_micro_smoke):
                is_accum_start = (s_i % grad_accum) == 0
                is_accum_end = ((s_i + 1) % grad_accum) == 0
                obs_b = make_synthetic_gen6_batch(
                    batch_size=bsz_s,
                    clusters_per_event=24,
                    bars_per_event=32,
                    device=dev,
                    seed=int(args.seed) + s_i,
                    scatter_cal_grid=True,
                )
                meta_b = {
                    "is_labeled_mc": torch.ones((bsz_s,), dtype=torch.bool, device=dev),
                    "sig44_label": torch.arange(bsz_s, dtype=torch.int64, device=dev) % 44,
                }
                diag = _run_one_step(
                    obs_b,
                    meta_b,
                    accum_steps=grad_accum,
                    is_accum_start=is_accum_start,
                    is_accum_end=is_accum_end,
                )
                last_diag = diag
                win_events += bsz_s
                if is_accum_end and log_every > 0 and (step % log_every == 0):
                    last_losses = _materialize_phase0c_losses(diag)
                    last_health = telemetry.compute_metrics()
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    _log_phase0c_progress(
                        tag="smoke",
                        epoch=0,
                        n_epochs=1,
                        step=step,
                        total_steps=total_steps,
                        lr=float(opt.param_groups[0]["lr"]),
                        evt_per_s=float(win_events) / dt,
                        losses=last_losses,
                        dev=dev,
                        health=last_health,
                        grad_scale=float(scaler.get_scale()) if use_scaler else 1.0,
                    )
                    logged_step = step
                    win_t0 = time.perf_counter()
                    win_events = 0
            if last_diag is not None and step != logged_step:
                last_losses = _materialize_phase0c_losses(last_diag)
                last_health = telemetry.compute_metrics()
                dt = max(time.perf_counter() - win_t0, 1e-6)
                _log_phase0c_progress(
                    tag="smoke_final",
                    epoch=0,
                    n_epochs=1,
                    step=step,
                    total_steps=total_steps,
                    lr=float(opt.param_groups[0]["lr"]),
                    evt_per_s=float(win_events) / dt,
                    losses=last_losses,
                    dev=dev,
                    health=last_health,
                    grad_scale=float(scaler.get_scale()) if use_scaler else 1.0,
                )

        ckpt_path: str | None = None
        if args.train_shards:
            out_dir = Path(args.output_dir)
            ckpt_path = _save_phase0c_checkpoint(
                out_dir / "phase0c_final.pt",
                epoch=last_completed_epoch,
                step=step,
                cfg=cfg,
                model=model,
                wrapper=wrapper,
                opt=opt,
                sched=sched,
                scaler=scaler,
                last_losses=last_losses,
                ema_model=ema_model,
            )
            (out_dir / "phase0c_summary.json").write_text(
                json.dumps(
                    {
                        "epoch": last_completed_epoch,
                        "step": step,
                        "grad_accum": grad_accum,
                        "ema_updates": ema_updates,
                        "skipped_steps": skipped_steps,
                        "grad_clip_norm": grad_clip_norm,
                        "adamw_lr": adamw_lr,
                        "adamw_weight_decay": adamw_wd,
                        "last_losses": last_losses,
                        "last_health": last_health,
                        "config_sha256": cfg.config_sha256(),
                        "latest_checkpoint": latest_ckpt_path,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return {
            "status": "completed_smoke" if args.smoke_test_only else "completed",
            "start_epoch": start_epoch,
            "last_completed_epoch": last_completed_epoch,
            "steps_executed": step,
            "ema_updates": ema_updates,
            "skipped_steps": skipped_steps,
            "grad_accum": grad_accum,
            "grad_clip_norm": grad_clip_norm,
            "adamw_lr": adamw_lr,
            "adamw_weight_decay": adamw_wd,
            "config_sha256": cfg.config_sha256(),
            "signoff": signoff_info,
            "amp_dtype": str(amp_dtype),
            "n_params": sum(p.numel() for p in model.parameters()),
            "lr_last": sched.lr_multiplier(max(0, step - 1)),
            "last_losses": last_losses,
            "last_health": last_health,
            "latest_checkpoint": latest_ckpt_path,
            "checkpoint": ckpt_path,
            "yaml_keys": sorted(raw_yaml.keys()),
        }


if __name__ == "__main__":
    main()
