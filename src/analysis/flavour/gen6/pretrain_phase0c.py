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
import json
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
    apply_zero_leakage_online_mask,
    collate_gen6_r3_varlen,
    collate_pure_ssl_mixed_batch,
    derive_cl_raw_ptr,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DiffCMOSSensorAugmentor
from analysis.flavour.gen6.losses_and_opt import (
    CrossPlaneSRDLoss,
    HybridMuonAdamW,
    PermInvariantMDNLoss,
    RegimeSIGRegLoss,
    TobitCensoredLoss,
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

    pix_z_t = torch.tensor(_PIXEL_Z_MM_NP, device=dev, dtype=torch.float32)
    st_z_t = torch.tensor(_STATION_Z_MM_NP, device=dev, dtype=torch.float32)
    bar_x_t = torch.tensor(_BAR_X_CENTERS_MM_NP, device=dev, dtype=torch.float32)
    bar_y_t = torch.tensor(_BAR_Y_CENTERS_MM_NP, device=dev, dtype=torch.float32)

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
            )
        )

    # Dense-grid-only fallback (synthetic unit tests without CSR bars; zero host sync, uint16-safe)
    vis: dict[str, Any] = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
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
        inv_order = torch.argsort(order)

        ev_s = ev[order]
        pl_s = pl[order]
        xy_s = xy[order]

        w = min(int(max_window), max(1, n_cl - 1))
        ar = torch.arange(n_cl, device=dev, dtype=torch.long)
        best_d2 = torch.full((n_cl,), 1e6, dtype=torch.float32, device=dev)
        for off in range(-w, w + 1):
            if off == 0:
                continue
            nb = (ar + off).clamp(0, n_cl - 1)
            same_ev = ev_s[nb] == ev_s
            adj_pl = (pl_s[nb] - pl_s).abs() == 1
            valid_nb = same_ev & adj_pl & (nb != ar)
            d2 = (xy_s[nb] - xy_s).pow(2).sum(dim=-1)
            d2 = torch.where(valid_nb, d2, torch.full_like(d2, 1e6))
            best_d2 = torch.minimum(best_d2, d2)

        consensus_s = torch.exp(-best_d2 / (2.0 * float(radius_mm) ** 2)).clamp(0.0, 1.0)
        return consensus_s[inv_order]


class Phase0CPretrainWrapper(nn.Module):
    """Detachable Phase-0C pretraining heads (discarded after pretraining)."""

    def __init__(self, cfg: Gen6Config) -> None:
        super().__init__()
        self.cfg = cfg
        d_fuse = int(cfg.d_fuse)
        d_cal = int(cfg.d_cal)
        self.jepa_predictor = nn.Sequential(
            nn.LayerNorm(d_fuse),
            nn.Linear(d_fuse, d_fuse),
            nn.SiLU(),
            nn.Linear(d_fuse, d_fuse),
        )
        self.tobit_head = nn.Sequential(
            nn.Linear(d_cal, 80),
            nn.SiLU(),
            nn.Linear(80, 2 * 2 * 40),  # (2 views, 40 bars, [mu, log_sigma] in log1p(PE))
        )
        self.sigreg_loss = RegimeSIGRegLoss(n_directions=64, min_regime_batch=8)
        self.tobit_loss = TobitCensoredLoss(pe_sat_threshold=13800.0)
        self.srd_loss = CrossPlaneSRDLoss()
        self.mdn_loss = PermInvariantMDNLoss()

    @staticmethod
    def _sample_random_masks(
        bsz: int,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample randomized per-event silicon interior plane masks & contiguous cal block masks (zero sync!)."""
        # Mask 2 distinct interior silicon planes in [1..13] per event (keeping plane 0 visible)
        p_scores = torch.rand((bsz, 13), device=dev)
        top2 = torch.topk(p_scores, k=2, dim=-1).indices + 1  # (B, 2) in [1..13]
        masked_si = torch.zeros((bsz, N_PLANES_GEN6), dtype=torch.bool, device=dev)
        masked_si.scatter_(1, top2, True)

        # Mask a random contiguous block of 4..8 calorimeter stations starting in [2..44]
        start_st = torch.randint(2, 45, (bsz, 1), device=dev)
        block_len = torch.randint(4, 9, (bsz, 1), device=dev)
        st_idx = torch.arange(N_STATIONS_GEN6, device=dev).unsqueeze(0)
        masked_cal = (st_idx >= start_st) & (st_idx < (start_st + block_len))
        return masked_si, masked_cal

    def compute_loss(
        self,
        model: PinpointGen6UnifiedNet,
        obs_batch: Mapping[str, torch.Tensor],
        train_meta: Mapping[str, torch.Tensor] | None = None,
        *,
        masked_si_planes: torch.Tensor | None = None,
        masked_cal_stations: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Single-backward teacher-free Phase-0C SRD-PixelJEPA + SuperJEPA + LUPI loss."""
        bsz = int(obs_batch["o_route"].shape[0])
        dev = obs_batch["o_route"].device

        # 1. Full unmasked pass (target latents, NO EMA teacher!)
        out_full = model(obs_batch)

        # 2. Zero-leak randomized masked context pass Pi_M(X)
        rand_si, rand_cal = self._sample_random_masks(bsz, dev)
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
        )
        out_ctx = model(vis_batch)

        # Teacher-free JEPA normalized latent prediction loss
        z_pred = F.normalize(self.jepa_predictor(out_ctx["z_event_trunk"].float()), dim=-1, eps=1e-6)
        z_tgt = F.normalize(out_full["z_event_trunk"].float(), dim=-1, eps=1e-6)
        l_jepa = (z_pred - z_tgt).pow(2).sum(dim=-1).mean()

        # Regime-conditional Epps-Pulley SIGReg
        reg_id = obs_batch.get("regime_obs_id", torch.full((bsz,), 2, dtype=torch.long, device=dev))
        l_sigreg = self.sigreg_loss(out_full["z_event_trunk"], reg_id)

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
            out_full["srd_plane_logits"].numel() > 0
            and out_full["subhit_xyz_mm"].shape[0] == out_full["srd_plane_logits"].shape[0]
            and "cl_plane" in obs_batch
            and "batch_cl_ptr" in obs_batch
        ):
            srd_tgt = _compute_adjacent_plane_srd_consensus(
                out_full["subhit_xyz_mm"],
                obs_batch["cl_plane"],
                obs_batch["batch_cl_ptr"],
            )
            l_srd = self.srd_loss(out_full["srd_plane_logits"], srd_tgt)
        else:
            l_srd = torch.zeros((), dtype=torch.float32, device=dev)

        # Permutation-Invariant MDN loss when multi-hit targets are provided in train_meta
        l_mdn = torch.zeros((), dtype=torch.float32, device=dev)
        if (
            train_meta is not None
            and "mdn_tgt_offsets_mm" in train_meta
            and "mdn_tgt_valid_mask" in train_meta
            and "mdn_offsets_mm" in out_full
            and out_full["mdn_offsets_mm"].shape[0] > 0
        ):
            n_m = min(int(out_full["mdn_offsets_mm"].shape[0]), int(train_meta["mdn_tgt_offsets_mm"].shape[0]))
            l_mdn = self.mdn_loss(
                out_full["mdn_offsets_mm"][:n_m],
                out_full["mdn_cov_mm2"][:n_m],
                out_full["mult_logits"][:n_m],
                train_meta["mdn_tgt_offsets_mm"][:n_m].to(dev),
                train_meta["mdn_tgt_valid_mask"][:n_m].to(dev),
                train_meta.get("mdn_tgt_mult_label")[:n_m].to(dev) if "mdn_tgt_mult_label" in train_meta else None,
            )

        # PID-CoMM orthogonality + M3-VarJEPA unsupervised world model
        l_comm = out_full.get("pid_orth_loss", torch.zeros((), dtype=torch.float32, device=dev))
        if "varpred_all_per_evt" in out_full:
            l_comm = l_comm + 0.1 * out_full["varpred_all_per_evt"].mean()

        # FullPix -> ScintOnly LUPI distillation (zero-truth teacher -> stripped student)
        l_lupi = torch.zeros((), dtype=torch.float32, device=dev)
        if model.varsurprise is not None:
            out_stu = model.forward_lupi_student(obs_batch)
            st_e = out_full["e_hat_grid"].detach().float().sum(dim=(1, 3))
            has_si = obs_batch.get("has_si_obs", torch.zeros((bsz,), dtype=torch.bool, device=dev))
            l_lupi = model.varsurprise.compute_lupi_distillation_loss(out_full, out_stu, st_e, has_si)

        # Optional labeled MC Sophon-44 supervision (strictly masked to is_labeled_mc & valid [0..43]!)
        l_sig44 = torch.zeros((), dtype=torch.float32, device=dev)
        if train_meta is not None and "sig44_label" in train_meta:
            is_lab = train_meta.get("is_labeled_mc", torch.ones((bsz,), dtype=torch.bool, device=dev)).float().to(dev)
            raw_y44 = train_meta["sig44_label"].long().to(dev)
            is_lab = is_lab * ((raw_y44 >= 0) & (raw_y44 < 44)).float()
            y44 = raw_y44.clamp(0, 43)
            ce44 = F.cross_entropy(out_full["sig44_logits"].float(), y44, reduction="none")
            l_sig44 = (ce44 * is_lab).sum() / is_lab.sum().clamp_min(1.0)

        total = (
            l_jepa
            + 0.25 * l_tobit
            + 0.20 * l_srd
            + 0.25 * l_mdn
            + 0.50 * l_comm
            + 0.20 * l_lupi
            + 0.40 * l_sig44
            + 0.08 * l_sigreg
        )
        return total, {
            "loss_total": total.detach(),
            "loss_jepa": l_jepa.detach(),
            "loss_sigreg": l_sigreg.detach(),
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


def _collate_mixed_ssl_tagged(
    tagged_batch: Sequence[tuple[int, tuple[Mapping[str, Any], Mapping[str, Any]]]],
) -> tuple[Any, dict[str, torch.Tensor]]:
    lab_items = [item for src, item in tagged_batch if int(src) == 0]
    ssl_items = [item for src, item in tagged_batch if int(src) == 1]
    return collate_pure_ssl_mixed_batch(lab_items, ssl_items, scatter_cal_grid=True)


def _collate_phase0c_varlen(
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=True)


def _to_device_dict(d: Mapping[str, Any], dev: torch.device) -> dict[str, Any]:
    return {k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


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
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"[{ts}] [Phase0C/{tag}] ep={epoch + 1}/{max(1, n_epochs)} "
        f"step={step}/{total_steps} lr={lr:.3e} evt/s={evt_per_s:.1f} "
        f"total={float(losses.get('loss_total', 0.0)):.4f} "
        f"jepa={float(losses.get('loss_jepa', 0.0)):.4f} "
        f"tobit={float(losses.get('loss_tobit', 0.0)):.4f} "
        f"srd={float(losses.get('loss_srd', 0.0)):.4f} "
        f"sigreg={float(losses.get('loss_sigreg', 0.0)):.4f} "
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
) -> str:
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
    p.add_argument("--grad-clip", type=float, default=5.0)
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

        model = PinpointGen6UnifiedNet(cfg).to(dev)
        wrapper = Phase0CPretrainWrapper(cfg).to(dev)
        augmentor = DiffCMOSSensorAugmentor().to(dev) if cfg.enable_diffsensor_fullpix_bridge else None

        all_params = list(model.named_parameters()) + list(wrapper.named_parameters())
        opt = HybridMuonAdamW(all_params, use_muon=(cfg.optimizer == "hybrid_muon_adamw"))
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

        # Build data iterator: real R3 shards when provided, or active synthetic batches in smoke mode
        if args.train_shards:
            lab_ds = Gen6MmapR3Dataset(args.train_shards, include_truth=True)
            ssl_ds = Gen6MmapR3Dataset(args.ssl_shards, is_pure_ssl=True) if args.ssl_shards else None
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
                n_micro_per_epoch = max(1, (len(lab_ds) + int(args.batch_size) - 1) // int(args.batch_size))
            steps_per_epoch = max(1, (n_micro_per_epoch + grad_accum - 1) // grad_accum)
        else:
            lab_ds = None
            ssl_ds = None
            sampler = None
            steps_per_epoch = int(args.max_steps) if args.max_steps is not None else (2 if args.smoke_test_only else 0)

        n_epochs = int(args.epochs)
        total_steps = max(1, n_epochs * max(1, steps_per_epoch))
        if args.max_steps is not None:
            total_steps = min(total_steps, int(args.max_steps))
        sched = WSDScheduler(opt, total_steps=total_steps)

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
            if "wrapper_state_dict" in ckpt:
                wrapper.load_state_dict(ckpt["wrapper_state_dict"])
            if "optimizer_state_dict" in ckpt:
                opt.load_state_dict(ckpt["optimizer_state_dict"])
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
            if isinstance(ckpt.get("last_losses"), Mapping):
                last_losses = {k: float(v) for k, v in ckpt["last_losses"].items()}
            _restore_rng_state(
                ckpt.get("rng_state"),
                dev=dev,
                fallback_seed=int(args.seed),
                start_epoch=start_epoch,
            )

        model.train()
        wrapper.train()
        step = start_step
        last_diag: dict[str, torch.Tensor] | None = None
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
            nonlocal step
            obs_dev = _to_device_dict(obs_b, dev)
            if augmentor is not None:
                obs_dev = augmentor(obs_dev, sigma_target_um=getattr(cfg, "diffsensor_sigma_um", None))
            meta_dev = _to_device_dict(meta_b, dev) if meta_b is not None else None

            if is_accum_start:
                opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                loss, diag = wrapper.compute_loss(model, obs_dev, meta_dev)
            scaled_loss = loss / float(accum_steps) if accum_steps > 1 else loss
            if use_scaler:
                scaler.scale(scaled_loss).backward()
                if is_accum_end:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_([p for _, p in all_params], float(args.grad_clip))
                    scaler.step(opt)
                    scaler.update()
            else:
                scaled_loss.backward()
                if is_accum_end:
                    torch.nn.utils.clip_grad_norm_([p for _, p in all_params], float(args.grad_clip))
                    opt.step()
            if is_accum_end:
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
                    pin_memory=(dev.type == "cuda"),
                    persistent_workers=(n_workers > 0),
                    prefetch_factor=(2 if n_workers > 0 else None),
                    collate_fn=_collate_mixed_ssl_tagged,
                )
            else:
                loader = DataLoader(
                    lab_ds,
                    batch_size=int(args.batch_size),
                    shuffle=True,
                    num_workers=n_workers,
                    pin_memory=(dev.type == "cuda"),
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
                        )
                        logged_step = step
                        win_t0 = time.perf_counter()
                        win_events = 0

                if ep_last_diag is not None and step != logged_step:
                    last_losses = _materialize_phase0c_losses(ep_last_diag)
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
                    )
                    logged_step = step
                    win_t0 = time.perf_counter()
                    win_events = 0
            if last_diag is not None and step != logged_step:
                last_losses = _materialize_phase0c_losses(last_diag)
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
            )
            (out_dir / "phase0c_summary.json").write_text(
                json.dumps(
                    {
                        "epoch": last_completed_epoch,
                        "step": step,
                        "grad_accum": grad_accum,
                        "last_losses": last_losses,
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
            "grad_accum": grad_accum,
            "config_sha256": cfg.config_sha256(),
            "signoff": signoff_info,
            "amp_dtype": str(amp_dtype),
            "n_params": sum(p.numel() for p in model.parameters()),
            "lr_last": sched.lr_multiplier(max(0, step - 1)),
            "last_losses": last_losses,
            "latest_checkpoint": latest_ckpt_path,
            "checkpoint": ckpt_path,
            "yaml_keys": sorted(raw_yaml.keys()),
        }


if __name__ == "__main__":
    main()
