"""Gen7 Module B: Split-Path Silicon Encoders + Supervised Highland-MCS 2-Plane Billoir NDIVE.

Implements two cleanly decoupled pure-observable silicon paths (zero truth leakage, zero
BatchNorm, zero `.item()`/`.any()`/`.tolist()` host syncs inside `forward()`):

1. `FastExitIPTIntermEncoder` (Path 1 — runs on ALL `has_downstream_si_obs` events, ~40K params):
   - Vectorized IPT `12..14` 3-plane straight-tracklet finder (`32x32` outer pairs, `M_ipt = 16`
     disjoint tracklets, zero-sync stratified `16` closest-to-bore + `16` highest-isolation).
   - Un-zeroed centered-FP32 `IPTSpecCollimator` (`B_x = +0.57 T`, `dy_M0 = 221.1295 GeV*mm`,
     `dty_M0 = 0.256323 GeV*rad`) + `ipt_nonbore_mu_feat (B, 8)` tagging isolated exiting muons.
   - Interm `6..11` shower multiplicity/width summary (`24D` -> `z_exit_si (B, d_si)`).
   - Strictly masked by `has_downstream_si_obs` (un-zeroing 99.88% of InBore & 34% of ScintOnly muCC!).

2. `Gen7VertexSiFrontend` (Path 2 — runs ONLY on compacted `N_act` `has_vtx_si_obs` events):
   - NO `RayShearedFovealDeepCore` (-57.8% FLOPs!).
   - Multi-pixel-compacted `Gen7SmartPixStampNet`: 4-layer `7x7` Conv2d strictly on `n_pix >= 2`,
     2-layer `1x1` MLP on `n_pix == 1`.
   - Serialized Z-order `Gen7PTv3Backbone` (`W = 64`, `head_dim = 64`, 0 KV dup, per-event aligned
     windows for exact single-event i.i.d. invariance, BF16 SDPA + 4x SwiGLU).
   - Vectorized `Gen7TripletKinkGNN` (`M_trk = 48`) with `trk_mask_logits` / `trk_exist_logits`
     for direct Hungarian track-slot truth supervision (`compute_gen7_hungarian_track_slot_loss`).
   - Highland-MCS earliest-2-plane-weighted centered-FP32 analytical Billoir/NDIVE (`2.5 um` floor,
     `O(1)` 105-slab cumulative antiderivative tables, batched `3x3` SPD cofactor solve).
   - 9-query repulsive native-subhit cross-attention (`[1 PV, 5 SV, 3 Kink]`) with analytical 2D IP
     log-likelihood bias and query repulsion regularizer.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from scipy.optimize import linear_sum_assignment as _scipy_lsa
except Exception:  # pragma: no cover
    _scipy_lsa = None

from analysis.flavour.gen5.geometry_p0 import (
    B_FIELD_TESLA,
    LAMBDA_I_W_MM,
    MAGNET_BORE_X_MM,
    MAGNET_BORE_Y_MM,
    PITCH_X_MM,
    PITCH_Y_MM,
    PIXEL_DET_HEIGHT_MM,
    PIXEL_DET_WIDTH_MM,
    PIXEL_NX,
    PIXEL_NY,
    TRACKER_SIGMA_X_MM,
    TRACKER_SIGMA_Y_MM,
    TRACKER_Z_MM,
    X0_AIR_MM,
    X0_SCINT_MM,
    X0_W_MM,
    load_exact_slab_stack_105,
)
from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.data_pipeline import derive_cl_raw_ptr
from analysis.flavour.gen6.digitizer_and_stress import (
    MAGNET0_DTY_G7_GEV_RAD,
    MAGNET0_DY_G7_GEV_MM,
)
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import _is_fp16_active
from analysis.flavour.gen6.encoders.silicon_fullpix import (
    HIGHLAND_COEFF_GEV,
    _PIXEL_X0_15_NP,
    _PIXEL_Z_15_NP,
    _decode_n_pix_from_morph,
    _derive_ev_idx_from_ptr,
    _invert_permutation,
    _segmented_slot_pool_bmm,
)
from analysis.flavour.gen6.encoders.spectrometer import _RMSNorm

_PX_MIN_MM = -0.5 * PIXEL_DET_WIDTH_MM         # -133.0 mm
_PY_MIN_MM = -12.0 - 0.5 * PIXEL_DET_HEIGHT_MM # -110.0 mm
_IPT_Z_MID_MM = float(_PIXEL_Z_15_NP[13])      # -1704.865 mm
_IPT_DZ_12_14_MM = float(_PIXEL_Z_15_NP[14] - _PIXEL_Z_15_NP[12])  # 60.020 mm
_IPT_SIGMA_T_RAD = 0.000155                    # 0.155 mrad 3-plane IPT angular resolution
_SLAB_Z_ORG_MM = -2400.0                       # Centered reference Z for FP32 antiderivatives


def compute_cmos_physics_keep_mask(
    cl_peak_col: torch.Tensor,
    cl_peak_row: torch.Tensor,
    cl_morph_feat: torch.Tensor,
    cl_ev: torch.Tensor,
    n_ev: int,
    *,
    dark_mip_floor: float = 0.20,
) -> torch.Tensor:
    """Gen7.5 Rung 2 pure-observable, zero-sync O(N) CMOS dark-floor + hot-column veto mask.

    1. Dark floor (`< 0.20 MIP` = 171 e-, +7.1 sigma above 100 e- dark floor) runs BEFORE hot-column
       counting so 3x dark hits cannot pollute adjacent columns `col +/- 1`.
    2. Hot-column coincidence veto on passing hits uses `(n_ev, PIXEL_NX)` (`~3.2 MB` @ N_act=64)
       counters: `cnt_1pix >= 5` AND `row_span_px > 50` (>1.14 mm, sparing straight beam muons) AND
       `cnt_1pix >= 3 * max(cnt_all[col-1], cnt_all[col+1]) + 2`.
    3. Strictly NEVER drops multi-pixel clusters (`n_pix >= 2`), keeping `raw_subpix_rcq` invariant!
    """
    dev = cl_morph_feat.device
    n_cl = int(cl_morph_feat.shape[0])
    if n_cl == 0 or n_ev <= 0:
        return torch.zeros((n_cl,), dtype=torch.bool, device=dev)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        m7_f = torch.nan_to_num(cl_morph_feat[:, 7].float(), nan=0.0, posinf=31.0, neginf=0.0)
        n_pix = torch.round(m7_f).to(torch.int64) & 0x1F
        is_1pix = n_pix == 1
        edep_mip = cl_morph_feat[:, 5].float()
        pass_dark = (~is_1pix) | (edep_mip >= float(dark_mip_floor))

        col_raw = (
            torch.nan_to_num(cl_peak_col.to(device=dev, dtype=torch.float32), nan=0.0, posinf=float(PIXEL_NX - 1), neginf=0.0)
            if cl_peak_col.is_floating_point()
            else cl_peak_col.to(device=dev)
        )
        row_raw = (
            torch.nan_to_num(cl_peak_row.to(device=dev, dtype=torch.float32), nan=0.0, posinf=float(PIXEL_NY - 1), neginf=0.0)
            if cl_peak_row.is_floating_point()
            else cl_peak_row.to(device=dev)
        )
        col_i = col_raw.to(dtype=torch.int64).clamp(0, PIXEL_NX - 1)
        row_i = row_raw.to(dtype=torch.int64).clamp(0, PIXEL_NY - 1)
        ev_i = cl_ev.to(device=dev, dtype=torch.int64).clamp(0, int(n_ev) - 1)
        ec = ev_i * PIXEL_NX + col_i
        n_ec = int(n_ev) * PIXEL_NX

        pass_1pix = pass_dark & is_1pix
        cnt_1pix = torch.zeros((n_ec,), dtype=torch.int32, device=dev)
        cnt_all = torch.zeros((n_ec,), dtype=torch.int32, device=dev)
        cnt_1pix.scatter_add_(0, ec, pass_1pix.to(torch.int32))
        cnt_all.scatter_add_(0, ec, pass_dark.to(torch.int32))

        row_min = torch.full((n_ec,), PIXEL_NY, dtype=torch.int64, device=dev)
        row_max = torch.full((n_ec,), -1, dtype=torch.int64, device=dev)
        row_min.scatter_reduce_(
            0, ec, torch.where(pass_1pix, row_i, torch.full_like(row_i, PIXEL_NY)), reduce="amin", include_self=True
        )
        row_max.scatter_reduce_(
            0, ec, torch.where(pass_1pix, row_i, torch.full_like(row_i, -1)), reduce="amax", include_self=True
        )

        cnt_2d = cnt_all.view(int(n_ev), PIXEL_NX)
        adj_l = F.pad(cnt_2d[:, :-1], (1, 0), value=0)
        adj_r = F.pad(cnt_2d[:, 1:], (0, 1), value=0)
        adj_max = torch.maximum(adj_l, adj_r).reshape(-1)
        is_hot_ec = (cnt_1pix >= 5) & ((row_max - row_min) > 50) & (cnt_1pix >= 3 * adj_max + 2)
        return pass_dark & (~(is_1pix & is_hot_ec[ec]))


def cmos_physics_pregate_active_si(
    si_batch: Mapping[str, Any],
    n_act: int,
    dev: torch.device,
    *,
    dark_mip_floor: float = 0.20,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor]:
    """Apply `compute_cmos_physics_keep_mask` and compact an active-Si sub-batch eagerly BEFORE
    `Gen7VertexSiFrontend` (`raw_subpix_rcq` & `ev_raw_ptr` stay 100% untouched since only `n_pix==1`
    clusters are ever dropped!). Returns `(compacted_si_batch, kept_local_idx, new_cl_ptr)`.
    """
    cl_plane = si_batch["cl_plane"]
    n_cl = int(cl_plane.shape[0])
    if n_act <= 0 or n_cl == 0:
        empty_idx = torch.empty((0,), dtype=torch.int64, device=dev)
        zero_ptr = torch.zeros((max(0, int(n_act)) + 1,), dtype=torch.int64, device=dev)
        out_empty = dict(si_batch)
        out_empty["batch_cl_ptr"] = zero_ptr
        out_empty.pop("cl_raw_ptr", None)
        return out_empty, empty_idx, zero_ptr

    cl_ptr = si_batch["batch_cl_ptr"].to(device=dev, dtype=torch.int64)
    cl_ev = _derive_ev_idx_from_ptr(cl_ptr, n_cl).clamp(0, int(n_act) - 1)
    keep_mask = compute_cmos_physics_keep_mask(
        si_batch["cl_peak_col"],
        si_batch["cl_peak_row"],
        si_batch["cl_morph_feat"],
        cl_ev,
        int(n_act),
        dark_mip_floor=dark_mip_floor,
    )
    kept_local_idx = torch.nonzero(keep_mask, as_tuple=False).squeeze(-1)

    new_counts = torch.zeros((int(n_act),), dtype=torch.int64, device=dev)
    new_counts.scatter_add_(0, cl_ev, keep_mask.to(torch.int64))
    new_cl_ptr = torch.zeros((int(n_act) + 1,), dtype=torch.int64, device=dev)
    torch.cumsum(new_counts, dim=0, out=new_cl_ptr[1:])

    cl_col_raw = si_batch["cl_peak_col"]
    cl_row_raw = si_batch["cl_peak_row"]
    new_col = (
        cl_col_raw.contiguous().view(torch.int16).index_select(0, kept_local_idx).view(torch.uint16)
        if cl_col_raw.dtype == torch.uint16
        else cl_col_raw.index_select(0, kept_local_idx)
    )
    new_row = (
        cl_row_raw.contiguous().view(torch.int16).index_select(0, kept_local_idx).view(torch.uint16)
        if cl_row_raw.dtype == torch.uint16
        else cl_row_raw.index_select(0, kept_local_idx)
    )

    out_batch: dict[str, Any] = dict(si_batch)
    out_batch["cl_plane"] = cl_plane.index_select(0, kept_local_idx)
    out_batch["cl_peak_col"] = new_col
    out_batch["cl_peak_row"] = new_row
    out_batch["cl_morph_feat"] = si_batch["cl_morph_feat"].index_select(0, kept_local_idx)
    out_batch["batch_cl_ptr"] = new_cl_ptr
    out_batch.pop("cl_raw_ptr", None)
    return out_batch, kept_local_idx, new_cl_ptr


def _build_slab_antiderivative_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute exact `O(1)` cumulative `(I0, I1, I2)` antiderivative tables across sorted
    non-overlapping slab knots of `load_exact_slab_stack_105()` in centered coordinate `u = z - z_org`.
    """
    slabs = load_exact_slab_stack_105()  # (105, 5): [z_lo, z_hi, thick, x0_mm, lam_i_mm]
    u_lo = slabs[:, 0] - _SLAB_Z_ORG_MM
    u_hi = slabs[:, 1] - _SLAB_Z_ORG_MM
    inv_x0 = 1.0 / np.maximum(slabs[:, 3], 1e-6)

    knots = np.unique(np.concatenate([u_lo, u_hi]))
    n_int = len(knots) - 1
    mids = 0.5 * (knots[:-1] + knots[1:])
    rho = np.full(n_int, 1.0 / X0_AIR_MM, dtype=np.float64)
    # Assign exact slab 1/X0 to each elementary interval [knots[j], knots[j+1]]
    for s_idx in range(slabs.shape[0]):
        hit = (mids >= u_lo[s_idx]) & (mids <= u_hi[s_idx])
        rho[hit] = inv_x0[s_idx]

    t0 = knots[:-1]
    t1 = knots[1:]
    du = t1 - t0
    d0 = rho * du
    d1 = rho * 0.5 * du * (t1 + t0)
    d2 = rho * (1.0 / 3.0) * du * (t0 * t0 + t0 * t1 + t1 * t1)

    i0 = np.concatenate([[0.0], np.cumsum(d0)])
    i1 = np.concatenate([[0.0], np.cumsum(d1)])
    i2 = np.concatenate([[0.0], np.cumsum(d2)])
    return (
        knots.astype(np.float64),
        rho.astype(np.float64),
        i0[:-1].astype(np.float64),
        i1[:-1].astype(np.float64),
        i2[:-1].astype(np.float64),
        slabs.astype(np.float64),
    )


def _swiglu_mlp(dim: int, mult: int = 4, dropout: float = 0.08) -> nn.Module:
    return _Gen7SwiGLU(dim, hidden_dim=int(dim * mult), dropout=dropout)


class _Gen7SwiGLU(nn.Module):
    """Hardware-native 4x SwiGLU FFN with RMSNorm."""

    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.08) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _is_fp16_active(x) and self.w_gate_up.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=x.device.type, enabled=False):
                g, u = self.w_gate_up(x.float()).chunk(2, dim=-1)
                out = self.w_down(self.drop(F.silu(g) * u))
                return out.to(torch.float16) if x.dtype == torch.float16 else out
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.drop(F.silu(g) * u))


# ---------------------------------------------------------------------------
# Path 1: FastExitIPTIntermEncoder (ALL has_downstream_si_obs events, ~40K params)
# ---------------------------------------------------------------------------


class _FastExitIPTCore(nn.Module):
    """Parameter-free pure-tensor core for `FastExitIPTIntermEncoder` (safe for `torch.compile`:
    ZERO raw 30-key `batch` dicts, ZERO `uint16` inputs, ZERO `n_cl_tot > k_sh` branches,
    and exact lexicographical 3-plane disjoint IPT NMS).
    """

    def __init__(self, n_ipt_out: int = 4) -> None:
        super().__init__()
        self.n_ipt_out = int(n_ipt_out)

    def forward(
        self,
        pl: torch.Tensor,          # (N_cl,) int64 in [0..14]
        edep: torch.Tensor,        # (N_cl,) float32 >= 0
        x_mm: torch.Tensor,        # (N_cl,) float32
        y_mm: torch.Tensor,        # (N_cl,) float32
        cl_ev: torch.Tensor,       # (N_cl,) int64 in [0..B)
        down_b: torch.Tensor,      # (B,) bool
        s_xyz: torch.Tensor,       # (B, n_spec, 3) float32
        s_dir: torch.Tensor,       # (B, n_spec, 3) float32
        s_qp: torch.Tensor,        # (B, n_spec) float32
        s_mask: torch.Tensor,      # (B, n_spec) bool
        s_cov_xy: torch.Tensor,    # (B, n_spec, 2) float32
        s_cov_txty: torch.Tensor,  # (B, n_spec, 2) float32
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        bsz = down_b.shape[0]
        n_cl_tot = pl.shape[0]
        n_spec = s_xyz.shape[1]
        dev = pl.device
        down_f = down_b.float()

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # ------------------------------------------------------------------
            # 3. Interm 6..11 Shower Multiplicity & Width Summary (B, 24) — ZERO host sync!
            # ------------------------------------------------------------------
            is_interm = (pl >= 6) & (pl <= 11) & (edep >= 0.24)
            m_i = is_interm.float()
            ep6 = cl_ev * 6 + (pl - 6).clamp(0, 5)
            cnt6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            d2_6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            sx_6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            sy_6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            sxx_6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            syy_6 = torch.zeros((bsz * 6,), dtype=torch.float32, device=dev)
            cnt6.scatter_add_(0, ep6, m_i)
            d2_6.scatter_add_(0, ep6, (edep >= 1.65).float() * m_i)
            sx_6.scatter_add_(0, ep6, x_mm * m_i)
            sy_6.scatter_add_(0, ep6, y_mm * m_i)
            sxx_6.scatter_add_(0, ep6, x_mm * x_mm * m_i)
            syy_6.scatter_add_(0, ep6, y_mm * y_mm * m_i)

            c_safe = cnt6.clamp_min(1.0)
            mx = sx_6 / c_safe
            my = sy_6 / c_safe
            rx = torch.sqrt((sxx_6 / c_safe - mx * mx).clamp_min(0.0) + 1e-4) * (cnt6 > 1.5).float()
            ry = torch.sqrt((syy_6 / c_safe - my * my).clamp_min(0.0) + 1e-4) * (cnt6 > 1.5).float()
            interm_6x4 = torch.stack(
                [
                    torch.log1p(cnt6) / 8.0,
                    d2_6 / c_safe,
                    torch.log1p(rx) / 4.0,
                    torch.log1p(ry) / 4.0,
                ],
                dim=-1,
            ).view(bsz, 24)
            interm_summary = interm_6x4 * down_f.unsqueeze(-1)

            # ------------------------------------------------------------------
            # 1. Vectorized IPT 12..14 3-Plane Straight-Tracklet Finder — ZERO host sync!
            # ------------------------------------------------------------------
            is_ipt = (pl >= 12) & (pl <= 14) & (edep >= 0.24)
            k_h = 32
            n_ep = bsz * 3
            # Sink bin `n_ep` collects all non-IPT clusters; sink slot `k_h` collects non-taken clusters
            qep_all = torch.where(is_ipt, cl_ev * 3 + (pl - 12).clamp(0, 2), torch.full_like(cl_ev, n_ep))
            qr_bore = torch.hypot(x_mm - float(MAGNET_BORE_X_MM), y_mm - float(MAGNET_BORE_Y_MM))

            # Branchless O(N log N) local isolation proxy via padded +/-4 neighbor window per (event, plane)
            x_key = qep_all.to(torch.float64) * 1000.0 + (x_mm.to(torch.float64) + 300.0)
            ord_x = torch.argsort(x_key, stable=True)
            ep_s = qep_all[ord_x]
            x_s = x_mm[ord_x]
            y_s = y_mm[ord_x]
            ep_p = F.pad(ep_s, (4, 4), value=-1)
            x_p = F.pad(x_s, (4, 4), value=0.0)
            y_p = F.pad(y_s, (4, 4), value=0.0)
            r_iso_s = torch.full((n_cl_tot,), 250.0, dtype=torch.float32, device=dev)
            for shift in (-4, -3, -2, -1, 1, 2, 3, 4):
                lo = 4 + shift
                hi = lo + n_cl_tot
                same = (ep_s == ep_p[lo:hi]) & (ep_s < n_ep)
                d_sh = torch.hypot(x_s - x_p[lo:hi], y_s - y_p[lo:hi])
                r_iso_s = torch.where(same, torch.minimum(r_iso_s, d_sh), r_iso_s)
            r_iso_approx = torch.empty_like(r_iso_s)
            r_iso_approx.scatter_(0, ord_x, r_iso_s)

            # Stratified top-32/plane via sink-padded (n_ep + 1, k_h + 1) buffers (ZERO nonzero, ZERO sync!)
            buf_len = (n_ep + 1) * (k_h + 1)
            ipt_x_buf = torch.zeros((buf_len,), dtype=torch.float32, device=dev)
            ipt_y_buf = torch.zeros((buf_len,), dtype=torch.float32, device=dev)
            ipt_ed_buf = torch.zeros((buf_len,), dtype=torch.float32, device=dev)
            ipt_iso_buf = torch.zeros((buf_len,), dtype=torch.float32, device=dev)
            ipt_val_buf = torch.zeros((buf_len,), dtype=torch.bool, device=dev)

            ep_cnt = torch.zeros((n_ep + 1,), dtype=torch.int64, device=dev)
            ep_cnt.scatter_add_(0, qep_all, torch.ones_like(qep_all))
            ep_start = torch.cumsum(ep_cnt, dim=0) - ep_cnt

            # Half 1: 16 closest to bore
            qr_bore_safe = torch.nan_to_num(qr_bore.to(torch.float64), nan=9e4, posinf=9e4, neginf=0.0).clamp(0.0, 9e4)
            key1 = qep_all.to(torch.float64) * 1e5 + qr_bore_safe
            ord1 = torch.argsort(key1, stable=True)
            ep1 = qep_all[ord1]
            rank1 = torch.arange(n_cl_tot, device=dev, dtype=torch.int64) - ep_start[ep1]
            take1 = (ep1 < n_ep) & (rank1 >= 0) & (rank1 < 16)
            in_half1 = torch.zeros((n_cl_tot,), dtype=torch.bool, device=dev)
            in_half1.scatter_(0, ord1, take1)

            dst_ep1 = torch.where(take1, ep1, torch.full_like(ep1, n_ep))
            dst_sl1 = torch.where(take1, rank1, torch.full_like(rank1, k_h))
            flat1 = (dst_ep1 * (k_h + 1) + dst_sl1).clamp(0, buf_len - 1)
            ipt_x_buf.scatter_(0, flat1, x_mm[ord1])
            ipt_y_buf.scatter_(0, flat1, y_mm[ord1])
            ipt_ed_buf.scatter_(0, flat1, edep[ord1])
            ipt_iso_buf.scatter_(0, flat1, r_iso_approx[ord1])
            ipt_val_buf.scatter_(0, flat1, take1)

            # Half 2: 16 highest isolation among remaining (is_ipt & ~in_half1) hits
            is_rem = is_ipt & (~in_half1)
            qep2_all = torch.where(is_rem, qep_all, torch.full_like(qep_all, n_ep))
            ep_cnt2 = torch.zeros((n_ep + 1,), dtype=torch.int64, device=dev)
            ep_cnt2.scatter_add_(0, qep2_all, torch.ones_like(qep2_all))
            ep_start2 = torch.cumsum(ep_cnt2, dim=0) - ep_cnt2

            r_iso_safe = torch.nan_to_num(r_iso_approx.to(torch.float64), nan=0.0, posinf=4e4, neginf=0.0).clamp(0.0, 4e4)
            key2 = qep2_all.to(torch.float64) * 1e5 + (5e4 - r_iso_safe)
            ord2 = torch.argsort(key2, stable=True)
            ep2 = qep2_all[ord2]
            rank2 = torch.arange(n_cl_tot, device=dev, dtype=torch.int64) - ep_start2[ep2]
            take2 = (ep2 < n_ep) & (rank2 >= 0) & (rank2 < 16)

            dst_ep2 = torch.where(take2, ep2, torch.full_like(ep2, n_ep))
            dst_sl2 = torch.where(take2, 16 + rank2, torch.full_like(rank2, k_h))
            flat2 = (dst_ep2 * (k_h + 1) + dst_sl2).clamp(0, buf_len - 1)
            ipt_x_buf.scatter_(0, flat2, x_mm[ord2])
            ipt_y_buf.scatter_(0, flat2, y_mm[ord2])
            ipt_ed_buf.scatter_(0, flat2, edep[ord2])
            ipt_iso_buf.scatter_(0, flat2, r_iso_approx[ord2])
            ipt_val_buf.scatter_(0, flat2, take2)

            ipt_x = ipt_x_buf.view(n_ep + 1, k_h + 1)[:n_ep, :k_h].view(bsz, 3, k_h)
            ipt_y = ipt_y_buf.view(n_ep + 1, k_h + 1)[:n_ep, :k_h].view(bsz, 3, k_h)
            ipt_xy = torch.stack([ipt_x, ipt_y], dim=-1)
            ipt_edep = ipt_ed_buf.view(n_ep + 1, k_h + 1)[:n_ep, :k_h].view(bsz, 3, k_h)
            ipt_iso = ipt_iso_buf.view(n_ep + 1, k_h + 1)[:n_ep, :k_h].view(bsz, 3, k_h)
            ipt_val = ipt_val_buf.view(n_ep + 1, k_h + 1)[:n_ep, :k_h].view(bsz, 3, k_h)

            # Refine exact pairwise isolation among the 32 kept hits per plane
            d_pair = torch.hypot(
                ipt_xy[:, :, :, None, 0] - ipt_xy[:, :, None, :, 0],
                ipt_xy[:, :, :, None, 1] - ipt_xy[:, :, None, :, 1],
            )  # (B, 3, 32, 32)
            eye32 = torch.eye(k_h, dtype=torch.bool, device=dev).view(1, 1, k_h, k_h)
            pair_ok = ipt_val[:, :, :, None] & ipt_val[:, :, None, :] & (~eye32)
            d_min_32 = torch.where(pair_ok, d_pair, torch.full_like(d_pair, 250.0)).amin(dim=-1)
            ipt_iso = torch.minimum(ipt_iso, d_min_32)

            # Evaluate all 32 x 32 = 1,024 outer-plane pairs (i12, i14) and match nearest i13 in 0..31
            xy12, xy13, xy14 = ipt_xy[:, 0], ipt_xy[:, 1], ipt_xy[:, 2]         # (B, 32, 2)
            ed12, ed13, ed14 = ipt_edep[:, 0], ipt_edep[:, 1], ipt_edep[:, 2]   # (B, 32)
            iso12, iso13, iso14 = ipt_iso[:, 0], ipt_iso[:, 1], ipt_iso[:, 2]
            v12, v13, v14 = ipt_val[:, 0], ipt_val[:, 1], ipt_val[:, 2]

            tx_p = (xy14[:, None, :, 0] - xy12[:, :, None, 0]) / _IPT_DZ_12_14_MM  # (B, 32, 32)
            ty_p = (xy14[:, None, :, 1] - xy12[:, :, None, 1]) / _IPT_DZ_12_14_MM
            x13_pred = 0.5 * (xy12[:, :, None, 0] + xy14[:, None, :, 0])          # (B, 32, 32)
            y13_pred = 0.5 * (xy12[:, :, None, 1] + xy14[:, None, :, 1])

            # Match each (i12, i14) pair to nearest valid i13 in 0..31
            r13_all = torch.hypot(
                xy13[:, None, None, :, 0] - x13_pred.unsqueeze(-1),
                xy13[:, None, None, :, 1] - y13_pred.unsqueeze(-1),
            )  # (B, 32, 32, 32)
            r13_masked = torch.where(v13[:, None, None, :], r13_all, torch.full_like(r13_all, 1e4))
            r13_best, best_i13 = r13_masked.min(dim=-1)  # (B, 32, 32)

            b_idx = torch.arange(bsz, device=dev, dtype=torch.long)
            ed13_b = torch.gather(ed13, 1, best_i13.reshape(bsz, -1)).view(bsz, k_h, k_h)
            iso13_b = torch.gather(iso13, 1, best_i13.reshape(bsz, -1)).view(bsz, k_h, k_h)
            v13_b = torch.gather(v13, 1, best_i13.reshape(bsz, -1)).view(bsz, k_h, k_h)

            ed_mean = (ed12[:, :, None] + ed13_b + ed14[:, None, :]) / 3.0
            iso_mean = (iso12[:, :, None] + iso13_b + iso14[:, None, :]) / 3.0
            trip_ok = (
                v12[:, :, None]
                & v14[:, None, :]
                & v13_b
                & (tx_p.abs() < 0.45)
                & (ty_p.abs() < 0.45)
                & (r13_best < 0.12)
                & down_b[:, None, None]
            )
            # Bound ed_mean <= 20 MIPs so heavy nuclear fragments never distort score_base
            score_base = r13_best + 0.005 * (ed_mean.clamp_max(20.0) - 1.0).abs()
            inf_sc = torch.full_like(score_base, 1e6)

            # Extract top M_ipt = 16 strictly disjoint tracklets via 2-pass parallel NMS (ZERO 16-iter loop!)
            m_ipt = 16
            ar32 = torch.arange(k_h, device=dev, dtype=torch.long).view(1, k_h)

            # Pass 1: mutually-best (i12, i14) pairs + exact lexicographical unique i13 winner
            sc1 = torch.where(trip_ok, score_base, inf_sc)
            sc12_1, b14_1 = sc1.min(dim=2)                                       # (B, 32)
            b12_of_14_1 = sc1.argmin(dim=1)                                      # (B, 32)
            is_mut1 = (torch.gather(b12_of_14_1, 1, b14_1) == ar32) & (sc12_1 < 1e5)
            mid1 = torch.gather(best_i13, 2, b14_1.unsqueeze(-1)).squeeze(-1)    # (B, 32)
            same_m1 = (mid1[:, :, None] == mid1[:, None, :]) & is_mut1[:, :, None] & is_mut1[:, None, :]
            better1 = (sc12_1[:, None, :] < sc12_1[:, :, None]) | (
                (sc12_1[:, None, :] == sc12_1[:, :, None]) & (ar32[:, None, :] < ar32[:, :, None])
            )
            win1 = is_mut1 & ((same_m1 & better1).sum(dim=2) == 0)

            used12 = win1
            used14 = torch.zeros((bsz, k_h), dtype=torch.int64, device=dev).scatter_add(1, b14_1, win1.to(torch.int64)) > 0
            used13 = torch.zeros((bsz, k_h), dtype=torch.int64, device=dev).scatter_add(1, mid1, win1.to(torch.int64)) > 0

            # Pass 2: mask Pass-1 hits across all 3 planes and recover secondary mutually-best tracks
            u13_p2 = torch.gather(used13, 1, best_i13.reshape(bsz, -1)).view(bsz, k_h, k_h)
            avail2 = trip_ok & (~used12[:, :, None]) & (~used14[:, None, :]) & (~u13_p2)
            sc2 = torch.where(avail2, score_base, inf_sc)
            sc12_2, b14_2 = sc2.min(dim=2)
            b12_of_14_2 = sc2.argmin(dim=1)
            is_mut2 = (torch.gather(b12_of_14_2, 1, b14_2) == ar32) & (sc12_2 < 1e5)
            mid2 = torch.gather(best_i13, 2, b14_2.unsqueeze(-1)).squeeze(-1)
            same_m2 = (mid2[:, :, None] == mid2[:, None, :]) & is_mut2[:, :, None] & is_mut2[:, None, :]
            better2 = (sc12_2[:, None, :] < sc12_2[:, :, None]) | (
                (sc12_2[:, None, :] == sc12_2[:, :, None]) & (ar32[:, None, :] < ar32[:, :, None])
            )
            win2 = is_mut2 & ((same_m2 & better2).sum(dim=2) == 0)

            # Merge 64 strictly disjoint candidates -> top-16 via single parallel topk + gather
            ar32_b = ar32.expand(bsz, k_h)
            cand_i12 = torch.cat([ar32_b, ar32_b], dim=1)                        # (B, 64)
            cand_i14 = torch.cat([b14_1, b14_2], dim=1)                          # (B, 64)
            cand_val = torch.cat([win1, win2], dim=1)                            # (B, 64)
            cand_sc = torch.where(
                cand_val,
                torch.cat([sc12_1, sc12_2], dim=1),
                torch.full((bsz, 2 * k_h), 1e6, dtype=torch.float32, device=dev),
            )
            _, top16 = torch.topk(cand_sc, k=m_ipt, dim=1, largest=False)        # (B, 16)
            i12 = torch.gather(cand_i12, 1, top16)
            i14 = torch.gather(cand_i14, 1, top16)
            has_t = torch.gather(cand_val, 1, top16)
            has_tf = has_t.float()
            flat_1214 = i12 * k_h + i14

            xm = torch.gather(x13_pred.reshape(bsz, -1), 1, flat_1214) * has_tf
            ym = torch.gather(y13_pred.reshape(bsz, -1), 1, flat_1214) * has_tf
            zm = torch.full_like(xm, _IPT_Z_MID_MM) * has_tf
            txm = torch.gather(tx_p.reshape(bsz, -1), 1, flat_1214) * has_tf
            tym = torch.gather(ty_p.reshape(bsz, -1), 1, flat_1214) * has_tf
            sigt = torch.full_like(xm, _IPT_SIGMA_T_RAD) * has_tf
            trk_state_ipt = torch.stack([xm, ym, zm, txm, tym, sigt], dim=-1)    # (B, 16, 6)

            r_iso_t = torch.gather(iso_mean.reshape(bsz, -1), 1, flat_1214).clamp_min(0.0) * has_tf
            ed_t = torch.gather(ed_mean.reshape(bsz, -1), 1, flat_1214).clamp(0.0, 20.0) * has_tf
            r_b_t = torch.hypot(xm - float(MAGNET_BORE_X_MM), ym - float(MAGNET_BORE_Y_MM)) * has_tf
            ipt_trk_meta = torch.stack([torch.log1p(r_iso_t), ed_t, r_b_t / 100.0, has_tf], dim=-1)  # (B, 16, 4)
            ipt_r13_mm = torch.where(
                has_t,
                torch.gather(r13_best.reshape(bsz, -1), 1, flat_1214),
                torch.full_like(xm, 1.0),
            )  # (B, 16)
            ipt_valid_m = has_t                                                  # (B, 16)

            # ------------------------------------------------------------------
            # 2. Un-Zeroed Centered-FP32 IPTSpecCollimator (B_x = +0.57 T) + Non-Bore Muon Tag
            # ------------------------------------------------------------------
            dz_ipt_t0 = float(TRACKER_Z_MM[0] - _IPT_Z_MID_MM)  # 1752.265 mm
            s_uz = s_dir[..., 2].clamp_min(1e-3)
            s_tx = (s_dir[..., 0] / s_uz).clamp(-0.5, 0.5)
            s_ty = (s_dir[..., 1] / s_uz).clamp(-0.5, 0.5)

            # Propagate IPT tracklets across Magnet 0 (B_x = +0.57 T):
            # dy_M0 = +221.1295 * q/p [mm], dty_M0 = +0.256323 * q/p [rad]
            ix_t0 = trk_state_ipt[:, :, None, 0] + trk_state_ipt[:, :, None, 3] * dz_ipt_t0  # (B, 16, 1)
            iy_t0_0 = trk_state_ipt[:, :, None, 1] + trk_state_ipt[:, :, None, 4] * dz_ipt_t0
            iy_t0 = iy_t0_0 + float(MAGNET0_DY_G7_GEV_MM) * s_qp[:, None, :]
            ity_t0 = trk_state_ipt[:, :, None, 4] + float(MAGNET0_DTY_G7_GEV_RAD) * s_qp[:, None, :]

            dx_m = ix_t0 - s_xyz[:, None, :, 0]
            dy_m = iy_t0 - s_xyz[:, None, :, 1]
            dtx_m = trk_state_ipt[:, :, None, 3] - s_tx[:, None, :]
            dty_m = ity_t0 - s_ty[:, None, :]

            sig_x2 = s_cov_xy[:, None, :, 0] + (_IPT_SIGMA_T_RAD * dz_ipt_t0) ** 2 + 1.0
            sig_y2 = s_cov_xy[:, None, :, 1] + (_IPT_SIGMA_T_RAD * dz_ipt_t0) ** 2 + 0.25
            sig_tx2 = s_cov_txty[:, None, :, 0] + _IPT_SIGMA_T_RAD ** 2 + 1e-6
            sig_ty2 = s_cov_txty[:, None, :, 1] + _IPT_SIGMA_T_RAD ** 2 + 1e-6

            chi2_pair = (
                dx_m.pow(2) / sig_x2
                + dy_m.pow(2) / sig_y2
                + dtx_m.pow(2) / sig_tx2
                + dty_m.pow(2) / sig_ty2
            ).clamp(0.0, 1e4)
            valid_pair = ipt_valid_m[:, :, None] & s_mask[:, None, :]
            chi2_masked = torch.where(valid_pair, chi2_pair, torch.full_like(chi2_pair, 1e4))
            ipt_spec_chi2, best_ipt_for_spec = chi2_masked.min(dim=1)  # (B, n_spec)
            ipt_spec_chi2 = torch.where(
                s_mask & down_b.unsqueeze(-1),
                ipt_spec_chi2.clamp_max(100.0),
                torch.full_like(ipt_spec_chi2, 100.0),
            )

            # Build stitched (B, 4, 8) feature tensor for top-4 spectrometer slots
            k_st = min(4, int(n_spec))
            stitch_rows: list[torch.Tensor] = []
            for j in range(k_st):
                bi = best_ipt_for_spec[:, j]
                ok_j = (s_mask[:, j] & ipt_valid_m[b_idx, bi] & down_b).float()
                row_j = torch.stack(
                    [
                        torch.log1p(ipt_spec_chi2[:, j]) * ok_j,
                        (dx_m[b_idx, bi, j] / 10.0).clamp(-10.0, 10.0) * ok_j,
                        (dy_m[b_idx, bi, j] / 10.0).clamp(-10.0, 10.0) * ok_j,
                        (dtx_m[b_idx, bi, j] * 100.0).clamp(-10.0, 10.0) * ok_j,
                        (dty_m[b_idx, bi, j] * 100.0).clamp(-10.0, 10.0) * ok_j,
                        s_qp[:, j].clamp(-0.5, 0.5) * ok_j,
                        ipt_trk_meta[b_idx, bi, 1] * ok_j,  # edep_mean_mip
                        ok_j,
                    ],
                    dim=-1,
                )
                stitch_rows.append(row_j)
            while len(stitch_rows) < 4:
                stitch_rows.append(torch.zeros((bsz, 8), dtype=torch.float32, device=dev))
            ipt_spec_stitched_feat = torch.stack(stitch_rows, dim=1)  # (B, 4, 8)

            # Non-bore exiting muon tag `ipt_nonbore_mu_feat (B, 8)`
            n_ipt_trk = ipt_valid_m.float().sum(dim=1)
            r_iso_mm = torch.expm1(ipt_trk_meta[..., 0]).clamp_min(0.0)
            ed_ipt = ipt_trk_meta[..., 1]
            r_bore_ipt = ipt_trk_meta[..., 2] * 100.0
            is_iso_mip = ipt_valid_m & (r_iso_mm > 5.0) & (ed_ipt >= 0.45) & (ed_ipt <= 2.5)
            n_iso_mip = is_iso_mip.float().sum(dim=1)
            best_spec_chi2_per_ipt = chi2_masked.min(dim=2).values  # (B, 16)
            unmatched_ipt = ipt_valid_m & (best_spec_chi2_per_ipt > 25.0)
            frac_unmatched = unmatched_ipt.float().sum(dim=1) / n_ipt_trk.clamp_min(1.0)
            min_r13_um = torch.where(
                ipt_valid_m, ipt_r13_mm * 1000.0, torch.full_like(ipt_r13_mm, 120.0)
            ).amin(dim=1) * (n_ipt_trk > 0.5).float()

            # Leading isolated MIP tracklet (or highest-isolation valid tracklet)
            iso_score = torch.where(is_iso_mip, r_iso_mm + 100.0, torch.where(ipt_valid_m, r_iso_mm, torch.full_like(r_iso_mm, -1.0)))
            lead_iso_idx = iso_score.argmax(dim=1)
            lead_has = ipt_valid_m[b_idx, lead_iso_idx].float()
            lead_iso_r = r_iso_mm[b_idx, lead_iso_idx] * lead_has
            lead_iso_rbore = r_bore_ipt[b_idx, lead_iso_idx] * lead_has
            lead_theta = torch.hypot(
                trk_state_ipt[b_idx, lead_iso_idx, 3], trk_state_ipt[b_idx, lead_iso_idx, 4]
            ) * 1000.0 * lead_has  # [mrad]
            lead_edep = ed_ipt[b_idx, lead_iso_idx] * lead_has

            ipt_nonbore_mu_feat = torch.stack(
                [
                    torch.log1p(n_ipt_trk),
                    torch.log1p(n_iso_mip),
                    frac_unmatched,
                    (min_r13_um / 100.0).clamp(0.0, 2.0),
                    (lead_iso_r / 50.0).clamp(0.0, 5.0),
                    (lead_iso_rbore / 100.0).clamp(0.0, 3.0),
                    (lead_theta / 100.0).clamp(0.0, 5.0),
                    (lead_edep).clamp(0.0, 5.0),
                ],
                dim=-1,
            ) * down_f.unsqueeze(-1)  # (B, 8)

            # Top-4 IPT tracklet tokens for Stage III fusion
            k_out = self.n_ipt_out
            ipt_top4_state = trk_state_ipt[:, :k_out, :]
            ipt_top4_meta = ipt_trk_meta[:, :k_out, :]
            ipt_trk_mask = (ipt_top4_meta[..., 3] > 0.5) & down_b.unsqueeze(-1)
            ipt_trk_xyz_mm = ipt_top4_state[..., :3]
            tx4 = ipt_top4_state[..., 3]
            ty4 = ipt_top4_state[..., 4]
            inv_n4 = torch.rsqrt(1.0 + tx4 * tx4 + ty4 * ty4)
            ipt_trk_dir = torch.stack([tx4 * inv_n4, ty4 * inv_n4, inv_n4], dim=-1)
            ipt_tok_raw = torch.cat(
                [
                    ipt_top4_state[..., 0:1] / 150.0,
                    ipt_top4_state[..., 1:2] / 150.0,
                    (ipt_top4_state[..., 2:3] + 1705.0) / 100.0,
                    tx4.unsqueeze(-1) / 0.2,
                    ty4.unsqueeze(-1) / 0.2,
                    ipt_top4_state[..., 5:6] * 1000.0,
                    ipt_top4_meta,
                ],
                dim=-1,
            )  # (B, 4, 10)

        return (
            trk_state_ipt,
            ipt_trk_meta,
            ipt_spec_stitched_feat,
            ipt_spec_chi2,
            ipt_nonbore_mu_feat,
            interm_summary,
            ipt_tok_raw,
            ipt_trk_xyz_mm,
            ipt_trk_dir,
            ipt_trk_mask,
        )


class FastExitIPTIntermEncoder(nn.Module):
    """Gen7 Module B Path 1: Fast vectorized IPT `12..14` straight-tracklet finder + un-zeroed
    `IPTSpecCollimator` (`B_x = +0.57 T`) + `ipt_nonbore_mu_feat (B, 8)` + Interm `6..11`
    shower multiplicity/width summary (`24D` -> `z_exit_si`).

    Masked strictly by `has_downstream_si_obs` (NEVER `has_vtx_si_obs`!). Zero `.item()` syncs.
    """

    def __init__(self, d_si: int = 128, n_ipt_out: int = 4, *, cmos_pregate: bool = False) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_ipt_out = int(n_ipt_out)
        self.cmos_pregate = bool(cmos_pregate)
        self.register_buffer("_pix_z_15", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float32), persistent=False)
        # Parameter-free pure-tensor core (safe for torch.compile, preserves 100% exact state_dict!)
        self._ipt_core = _FastExitIPTCore(n_ipt_out=n_ipt_out)

        # Interm 6..11 (24D) + IPT non-bore muon tag (8D) -> z_exit_si (d_si)
        self.exit_mlp = nn.Sequential(
            _RMSNorm(32),
            nn.Linear(32, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
            _RMSNorm(d_si),
        )
        # Compact IPT tracklet feature projector (4 top IPT tracklets -> d_si tokens for Stage III fusion)
        self.ipt_tok_proj = nn.Sequential(
            _RMSNorm(10),
            nn.Linear(10, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
            _RMSNorm(d_si),
        )

    def _empty_out(self, bsz: int, dev: torch.device, dtype: torch.dtype, n_spec: int = 8) -> dict[str, torch.Tensor]:
        return {
            "trk_state_ipt": torch.zeros((bsz, 16, 6), dtype=torch.float32, device=dev),
            "ipt_trk_meta": torch.zeros((bsz, 16, 4), dtype=torch.float32, device=dev),
            "ipt_spec_stitched_feat": torch.zeros((bsz, 4, 8), dtype=torch.float32, device=dev),
            "ipt_spec_chi2": torch.full((bsz, n_spec), 100.0, dtype=torch.float32, device=dev),
            "ipt_nonbore_mu_feat": torch.zeros((bsz, 8), dtype=torch.float32, device=dev),
            "interm_si_summary": torch.zeros((bsz, 24), dtype=torch.float32, device=dev),
            "z_exit_si": torch.zeros((bsz, self.d_si), dtype=dtype, device=dev),
            "ipt_trk_feat": torch.zeros((bsz, self.n_ipt_out, self.d_si), dtype=dtype, device=dev),
            "ipt_trk_xyz_mm": torch.zeros((bsz, self.n_ipt_out, 3), dtype=torch.float32, device=dev),
            "ipt_trk_dir": torch.tensor([0.0, 0.0, 1.0], dtype=torch.float32, device=dev).view(1, 1, 3).expand(bsz, self.n_ipt_out, 3).clone(),
            "ipt_trk_mask": torch.zeros((bsz, self.n_ipt_out), dtype=torch.bool, device=dev),
            "n_ipt_cl": torch.zeros((bsz,), dtype=torch.float32, device=dev),
        }

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_downstream_si_obs: torch.Tensor,
        *,
        out_dtype: torch.dtype = torch.float32,
        skip_cmos_pregate: bool = False,
    ) -> dict[str, torch.Tensor]:
        bsz = int(has_downstream_si_obs.shape[0])
        dev = has_downstream_si_obs.device
        n_spec = int(spec_out["spec_xyz_mm"].shape[1]) if "spec_xyz_mm" in spec_out else 8
        down_b = has_downstream_si_obs.to(device=dev, dtype=torch.bool)
        down_f = down_b.float()

        if "cl_plane" not in batch or int(batch["cl_plane"].shape[0]) == 0 or "batch_cl_ptr" not in batch:
            return self._empty_out(bsz, dev, out_dtype, n_spec=n_spec)

        cl_ptr = batch["batch_cl_ptr"].to(device=dev, dtype=torch.int64)
        n_ptr_ev = int(cl_ptr.shape[0]) - 1
        n_cl_tot = int(batch["cl_plane"].shape[0])
        if n_ptr_ev <= 0 or n_cl_tot == 0:
            return self._empty_out(bsz, dev, out_dtype, n_spec=n_spec)

        # Eager pre-cast of uint16 col/row & batch dict unpack BEFORE compiled `_ipt_core`
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            counts_cl = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
            if n_ptr_ev == bsz:
                ev_map = torch.arange(bsz, device=dev, dtype=torch.int64)
            elif "active_si_idx" in batch and int(batch["active_si_idx"].shape[0]) == n_ptr_ev:
                ev_map = batch["active_si_idx"].to(device=dev, dtype=torch.int64)
            else:
                ev_map = torch.arange(n_ptr_ev, device=dev, dtype=torch.int64).clamp_max(max(bsz - 1, 0))
            cl_ev = torch.repeat_interleave(ev_map, counts_cl, output_size=n_cl_tot)

            pl = batch["cl_plane"].to(device=dev, dtype=torch.int64).clamp(0, 14)
            morph = batch["cl_morph_feat"].to(device=dev, dtype=torch.float32)
            edep = morph[:, 5].clamp_min(0.0)
            x_mm = _PX_MIN_MM + (batch["cl_peak_col"].to(device=dev, dtype=torch.float32) + 0.5) * float(PITCH_X_MM)
            y_mm = _PY_MIN_MM + (batch["cl_peak_row"].to(device=dev, dtype=torch.float32) + 0.5) * float(PITCH_Y_MM)
            if self.cmos_pregate and (not skip_cmos_pregate):
                keep_cmos = compute_cmos_physics_keep_mask(
                    batch["cl_peak_col"], batch["cl_peak_row"], morph, cl_ev, bsz
                )
                keep_idx = torch.nonzero(keep_cmos, as_tuple=False).squeeze(-1)
                if int(keep_idx.shape[0]) == 0:
                    return self._empty_out(bsz, dev, out_dtype, n_spec=n_spec)
                pl = pl.index_select(0, keep_idx)
                edep = edep.index_select(0, keep_idx)
                x_mm = x_mm.index_select(0, keep_idx)
                y_mm = y_mm.index_select(0, keep_idx)
                cl_ev = cl_ev.index_select(0, keep_idx)
            s_xyz = spec_out["spec_xyz_mm"].float()
            s_dir = spec_out["spec_dir"].float()
            s_qp = spec_out["spec_qp"].float()
            s_mask = spec_out["spec_mask"].bool()
            s_cov_xy = spec_out["spec_cov_xy"].float()
            s_cov_txty = spec_out["spec_cov_txty"].float()
            n_ipt_cl = torch.zeros((bsz,), dtype=torch.float32, device=dev)
            n_ipt_cl.scatter_add_(0, cl_ev, ((pl >= 12) & (edep >= 0.24)).float())
            n_ipt_cl = n_ipt_cl * down_f

        (
            trk_state_ipt,
            ipt_trk_meta,
            ipt_spec_stitched_feat,
            ipt_spec_chi2,
            ipt_nonbore_mu_feat,
            interm_summary,
            ipt_tok_raw,
            ipt_trk_xyz_mm,
            ipt_trk_dir,
            ipt_trk_mask,
        ) = self._ipt_core(
            pl, edep, x_mm, y_mm, cl_ev, down_b, s_xyz, s_dir, s_qp, s_mask, s_cov_xy, s_cov_txty
        )

        z_exit_si = self.exit_mlp(torch.cat([interm_summary, ipt_nonbore_mu_feat], dim=-1).to(out_dtype)) * down_f.to(out_dtype).unsqueeze(-1)
        ipt_trk_feat = self.ipt_tok_proj(ipt_tok_raw.to(out_dtype)) * ipt_trk_mask.to(out_dtype).unsqueeze(-1)

        return {
            "trk_state_ipt": trk_state_ipt,
            "ipt_trk_meta": ipt_trk_meta,
            "ipt_spec_stitched_feat": ipt_spec_stitched_feat,
            "ipt_spec_chi2": ipt_spec_chi2,
            "ipt_nonbore_mu_feat": ipt_nonbore_mu_feat,
            "interm_si_summary": interm_summary,
            "z_exit_si": z_exit_si,
            "ipt_trk_feat": ipt_trk_feat,
            "ipt_trk_xyz_mm": ipt_trk_xyz_mm,
            "ipt_trk_dir": ipt_trk_dir,
            "ipt_trk_mask": ipt_trk_mask,
            "n_ipt_cl": n_ipt_cl,
        }


# ---------------------------------------------------------------------------
# Path 2 Building Blocks: Compacted StampNet, Serialized PTv3, Triplet GNN,
# Centered-FP32 O(1) Billoir NDIVE, and 9-Query Repulsive Subhit Cross-Attention
# ---------------------------------------------------------------------------


class Gen7SmartPixStampNet(nn.Module):
    """Multi-pixel-compacted StampNet: 4-layer 7x7 Conv2d STRICTLY on `n_pix >= 2` clusters;
    2-layer 1x1 MLP on `n_pix == 1` clusters (`96.73%` of dbbdb51 clusters -> 40x faster!).
    """

    def __init__(self, morph_dim: int = 32) -> None:
        super().__init__()
        self.morph_dim = int(morph_dim)
        self.register_buffer("_pix_z_15", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float32), persistent=False)

        # 2-layer 1x1 MLP for single-pixel clusters: [edep_mip, log1p(edep_mip), emax_frac, macro_tx, macro_ty]
        self.single_pix_mlp = nn.Sequential(
            nn.Linear(5, 32),
            _RMSNorm(32),
            nn.SiLU(),
            nn.Linear(32, morph_dim + 5),  # [morph_emb(32), dx_frac, dy_frac, log_sx, log_sy, logit_2x]
        )

        # Compact 4-layer 7x7 Conv2d strictly for n_pix >= 2 clusters
        self.mp_conv = nn.Sequential(
            nn.Conv2d(2, 16, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(16, 24, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(24, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.mp_head = nn.Sequential(
            _RMSNorm(32 + 5),
            nn.Linear(32 + 5, 48),
            nn.SiLU(),
            nn.Linear(48, morph_dim + 5),
        )

    def forward(
        self,
        cl_plane: torch.Tensor,
        cl_peak_col: torch.Tensor,
        cl_peak_row: torch.Tensor,
        cl_morph_feat: torch.Tensor,
        raw_subpix_rcq: torch.Tensor,
        cl_raw_ptr: torch.Tensor,
        cl_ev: torch.Tensor,
        cal_coarse_axis: torch.Tensor,  # (N_act, 5) [v0_x, v0_y, v0_z, tx, ty]
    ) -> dict[str, torch.Tensor]:
        n_cl = int(cl_plane.shape[0])
        dev = cl_plane.device
        if n_cl == 0:
            return {
                "subhit_xyz_mm": torch.empty((0, 3), dtype=torch.float32, device=dev),
                "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=torch.float32, device=dev),
                "subhit_morph_emb": torch.empty((0, self.morph_dim), dtype=torch.float32, device=dev),
                "subhit_is_2xmip_prob": torch.empty((0,), dtype=torch.float32, device=dev),
            }

        pl_i = cl_plane.to(device=dev, dtype=torch.long).clamp(0, 14)
        morph = cl_morph_feat.to(device=dev, dtype=torch.float32)
        edep = morph[:, 5].clamp_min(0.0)
        emax_frac = morph[:, 6].clamp(0.0, 1.0)
        n_pix = _decode_n_pix_from_morph(morph)

        base_x = _PX_MIN_MM + (cl_peak_col.to(device=dev, dtype=torch.float32) + 0.5) * float(PITCH_X_MM)
        base_y = _PY_MIN_MM + (cl_peak_row.to(device=dev, dtype=torch.float32) + 0.5) * float(PITCH_Y_MM)
        base_z = self._pix_z_15[pl_i]

        macro_tx = cal_coarse_axis[cl_ev, 3].float().clamp(-0.5, 0.5)
        macro_ty = cal_coarse_axis[cl_ev, 4].float().clamp(-0.5, 0.5)
        feat5 = torch.stack([edep.clamp_max(20.0), torch.log1p(edep), emax_frac, macro_tx, macro_ty], dim=-1)

        # Evaluate 1x1 MLP on ALL clusters first (tiny, fused GEMM), then override strictly on n_pix >= 2!
        sp_out = self.single_pix_mlp(feat5).float()  # (N_cl, morph_dim + 5)

        # Zero-sync multi-pixel-compacted 7x7 stamp reconstruction (ZERO nonzero, ZERO repeat_interleave,
        # ZERO OOB clamp, ZERO 7x7 border folding, exact log1p(sum(q)), and zero DDP grad=None hazard!)
        is_mp = n_pix >= 2
        n_sp_tot = int(raw_subpix_rcq.shape[0])
        k_mp_cap = min(n_cl, max(1, (n_sp_tot // 2) + 64))

        ord_mp = torch.argsort((~is_mp).to(torch.int8), stable=True)
        mp_slots = ord_mp[:k_mp_cap]                         # (k_mp_cap,)
        slot_valid = is_mp[mp_slots]                         # (k_mp_cap,) bool

        q_grid = torch.zeros((k_mp_cap, 7, 7), dtype=torch.float32, device=dev)
        c_grid = torch.zeros((k_mp_cap, 7, 7), dtype=torch.float32, device=dev)
        if n_sp_tot > 0 and int(cl_raw_ptr.shape[0]) >= n_cl + 1:
            cl_to_slot = torch.full((n_cl + 1,), k_mp_cap, dtype=torch.int64, device=dev)
            slot_ids = torch.where(
                slot_valid,
                torch.arange(k_mp_cap, device=dev, dtype=torch.int64),
                torch.full((k_mp_cap,), k_mp_cap, device=dev, dtype=torch.int64),
            )
            cl_to_slot[mp_slots] = slot_ids

            rp = cl_raw_ptr.to(device=dev, dtype=torch.int64)
            rp_end = rp[1 : n_cl + 1] - rp[0]
            pix_idx = torch.arange(n_sp_tot, device=dev, dtype=torch.int64)
            parent_cl = torch.searchsorted(rp_end, pix_idx, right=True).clamp(0, n_cl)
            owner_slot = cl_to_slot[parent_cl]               # [0..k_mp_cap], k_mp_cap == sink

            rcq = raw_subpix_rcq.to(device=dev, dtype=torch.float32)
            raw_dc = torch.round(rcq[:, 0]).long()
            raw_dr = torch.round(rcq[:, 1]).long()
            # Strictly reject OOB clusters and |dcol|>3 / |drow|>3 subpixels (ZERO border folding!)
            in_b = (owner_slot < k_mp_cap) & (raw_dc.abs() <= 3) & (raw_dr.abs() <= 3)
            dc = raw_dc.clamp(-3, 3) + 3
            dr = raw_dr.clamp(-3, 3) + 3
            q_sub = rcq[:, 2].clamp_min(0.0) * in_b.float()
            flat_bin = torch.where(
                in_b,
                owner_slot * 49 + dr * 7 + dc,
                torch.full_like(owner_slot, k_mp_cap * 49),
            )
            q_buf = torch.zeros((k_mp_cap * 49 + 1,), dtype=torch.float32, device=dev)
            c_buf = torch.zeros((k_mp_cap * 49 + 1,), dtype=torch.float32, device=dev)
            q_buf.scatter_add_(0, flat_bin, q_sub)
            c_buf.scatter_add_(0, flat_bin, in_b.float())
            q_grid = q_buf[:-1].view(k_mp_cap, 7, 7)
            c_grid = c_buf[:-1].view(k_mp_cap, 7, 7)

        # Fallback center deposit for multi-pixel clusters with no raw subpixel rows (e.g. minimal tests)
        need_fb = slot_valid & (q_grid.sum(dim=(1, 2)) < 1e-6) & (edep[mp_slots] > 0.0)
        q_grid[:, 3, 3] = torch.where(need_fb, edep[mp_slots], q_grid[:, 3, 3])
        c_grid[:, 3, 3] = torch.where(need_fb, torch.ones_like(q_grid[:, 3, 3]), c_grid[:, 3, 3])

        # Exact log1p(sum(q)) and binary occupancy
        stamps = torch.stack([torch.log1p(q_grid), (c_grid > 0.5).float()], dim=1)  # (k_mp_cap, 2, 7, 7)
        h_mp = self.mp_conv(stamps).mean(dim=(2, 3))  # (k_mp_cap, 32)
        mp_out = self.mp_head(torch.cat([h_mp, feat5[mp_slots]], dim=-1)).float()
        out_all = sp_out.clone()
        # Live zero-weight touch on invalid slots keeps mp_conv/mp_head grad != None for DDP!
        mp_upd = torch.where(slot_valid.unsqueeze(-1), mp_out, sp_out[mp_slots] + 0.0 * mp_out)
        out_all.index_copy_(0, mp_slots, mp_upd)

        morph_emb = out_all[:, : self.morph_dim]
        dx_mm = 0.5 * float(PITCH_X_MM) * torch.tanh(out_all[:, self.morph_dim])
        dy_mm = 0.5 * float(PITCH_Y_MM) * torch.tanh(out_all[:, self.morph_dim + 1])
        sx_mm = (float(PITCH_X_MM) / math.sqrt(12.0)) * torch.exp(out_all[:, self.morph_dim + 2].clamp(-1.0, 1.5))
        sy_mm = (float(PITCH_Y_MM) / math.sqrt(12.0)) * torch.exp(out_all[:, self.morph_dim + 3].clamp(-1.0, 1.5))
        p_2x = torch.sigmoid(out_all[:, self.morph_dim + 4] + (edep - 1.65) * 2.0)

        subhit_xyz_mm = torch.stack([base_x + dx_mm, base_y + dy_mm, base_z], dim=-1)
        zeros = torch.zeros_like(sx_mm)
        subhit_cov_xy_mm2 = torch.stack(
            [
                torch.stack([sx_mm * sx_mm, zeros], dim=-1),
                torch.stack([zeros, sy_mm * sy_mm], dim=-1),
            ],
            dim=-2,
        )
        return {
            "subhit_xyz_mm": subhit_xyz_mm,
            "subhit_cov_xy_mm2": subhit_cov_xy_mm2,
            "subhit_morph_emb": morph_emb,
            "subhit_is_2xmip_prob": p_2x,
        }


class _Gen7PTv3WindowBlock(nn.Module):
    """Single serialized non-overlapping `W=64` PTv3 block with 4D-nD-RoPE, 0 KV dup,
    pure BF16 `F.scaled_dot_product_attention`, and 4x SwiGLU FFN.
    """

    def __init__(self, d_si: int, head_dim: int = 64, window_size: int = 64, shift: int = 0, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.window_size = int(window_size)
        self.shift = int(shift)
        self.n_heads = max(1, d_si // head_dim)
        self.head_dim = d_si // self.n_heads
        assert self.n_heads * self.head_dim == d_si

        self.norm1 = _RMSNorm(d_si)
        self.qkv = nn.Linear(d_si, 3 * d_si, bias=False)
        self.q_head_norm = _RMSNorm(self.head_dim)
        self.k_head_norm = _RMSNorm(self.head_dim)
        self.proj = nn.Linear(d_si, d_si, bias=False)
        self.attn_post_norm = _RMSNorm(d_si)
        self.res_attn = nn.Parameter(torch.full((d_si,), 0.2))
        self.rope_proj = nn.Linear(4, (self.head_dim // 2) * self.n_heads, bias=False)
        nn.init.normal_(self.rope_proj.weight, mean=0.0, std=0.2)

        self.norm2 = _RMSNorm(d_si)
        self.ffn = _swiglu_mlp(d_si, mult=4, dropout=dropout)
        self.ffn_post_norm = _RMSNorm(d_si)
        self.res_ffn = nn.Parameter(torch.full((d_si,), 0.2))

    def _apply_4d_rope(self, x: torch.Tensor, coords4: torch.Tensor) -> torch.Tensor:
        # x: (N_win, H, W, D_h), coords4: (N_win, W, 4); compute trig in FP32 to avoid BF16 phase quantization!
        # Keep `rope_proj` outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        n_win, w_len, _ = coords4.shape
        orig_dtype = x.dtype
        angles_raw = self.rope_proj(coords4.to(orig_dtype))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            angles = angles_raw.float().view(n_win, w_len, self.n_heads, self.head_dim // 2)
            angles = angles.transpose(1, 2)  # (N_win, H, W, D_h//2)
            cos_a = torch.cos(angles)
            sin_a = torch.sin(angles)
            xf = x.float()
            x0 = xf[..., 0::2]
            x1 = xf[..., 1::2]
            out0 = x0 * cos_a - x1 * sin_a
            out1 = x0 * sin_a + x1 * cos_a
            return torch.stack([out0, out1], dim=-1).flatten(-2).to(orig_dtype)

    def forward(
        self,
        h_pad: torch.Tensor,       # (N_pad, d_si)
        coords_pad: torch.Tensor,  # (N_pad, 4)
        ev_pad: torch.Tensor,      # (N_pad,) int64 (-1 for pad)
        val_pad: torch.Tensor,     # (N_pad,) bool
    ) -> torch.Tensor:
        w = self.window_size
        n_pad = int(h_pad.shape[0])
        if n_pad == 0:
            return h_pad

        sh = self.shift
        if sh > 0:
            # Pad front by sh and back by (w - sh) so every event's shifted windows stay 100% i.i.d.!
            pad_b = w - sh
            h_in = F.pad(h_pad, (0, 0, sh, pad_b))
            c_in = F.pad(coords_pad, (0, 0, sh, pad_b))
            e_in = F.pad(ev_pad, (sh, pad_b), value=-1)
            v_in = F.pad(val_pad, (sh, pad_b), value=False)
        else:
            h_in, c_in, e_in, v_in = h_pad, coords_pad, ev_pad, val_pad

        n_tot = int(h_in.shape[0])
        n_win = n_tot // w
        hw = self.norm1(h_in).view(n_win, w, self.d_si)
        cw = c_in.view(n_win, w, 4)
        ew = e_in.view(n_win, w)
        vw = v_in.view(n_win, w)

        qkv = self.qkv(hw).view(n_win, w, 3, self.n_heads, self.head_dim)
        v = qkv[:, :, 2].transpose(1, 2)  # (N_win, H, W, D_h)
        q = self.q_head_norm(qkv[:, :, 0]).to(v.dtype).transpose(1, 2)
        k = self.k_head_norm(qkv[:, :, 1]).to(v.dtype).transpose(1, 2)
        q = self._apply_4d_rope(q, cw)
        k = self._apply_4d_rope(k, cw)

        # Exact single-event i.i.d. window attention mask (float additive bias -> fused BF16 SDPA)
        if sh > 0:
            allow = (ew[:, :, None] == ew[:, None, :]) & vw[:, None, :]  # (N_win, W, W)
            # Ensure diagonal is allowed for padded rows so softmax never yields NaN
            eye_w = torch.eye(w, dtype=torch.bool, device=h_pad.device).unsqueeze(0)
            allow = allow | eye_w
            attn_bias = torch.where(allow, torch.zeros((), dtype=v.dtype, device=v.device), torch.full((), -1e4, dtype=v.dtype, device=v.device)).unsqueeze(1)
        else:
            # Unshifted windows belong strictly to ONE event: key-only validity mask (N_win, 1, 1, W)
            has_any_v = vw.float().sum(dim=1, keepdim=True) > 0.5
            vw_safe = torch.cat([vw[:, :1] | (~has_any_v), vw[:, 1:]], dim=1)
            attn_bias = torch.where(
                vw_safe,
                torch.zeros((), dtype=v.dtype, device=v.device),
                torch.full((), -1e4, dtype=v.dtype, device=v.device),
            ).view(n_win, 1, 1, w)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias)
        attn_out = self.attn_post_norm(self.proj(attn_out.transpose(1, 2).reshape(n_tot, self.d_si)))

        if sh > 0:
            attn_out = attn_out[sh : sh + n_pad]
        h_out = (h_pad + self.res_attn.to(h_pad.dtype) * attn_out) * val_pad.to(h_pad.dtype).unsqueeze(-1)
        ffn_out = self.ffn_post_norm(self.ffn(self.norm2(h_out)))
        h_out = (h_out + self.res_ffn.to(h_pad.dtype) * ffn_out) * val_pad.to(h_pad.dtype).unsqueeze(-1)
        return h_out


class Gen7PTv3Backbone(nn.Module):
    """Serialized ray-Morton Z-order varlen PTv3 backbone (`W=64`, `head_dim=64`, 0 KV dup)."""

    def __init__(self, in_dim: int, d_si: int = 128, n_blocks: int = 3, window_size: int = 64, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.window_size = int(window_size)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
            _RMSNorm(d_si),
        )
        self.blocks = nn.ModuleList(
            [
                _Gen7PTv3WindowBlock(
                    d_si=d_si,
                    head_dim=64,
                    window_size=window_size,
                    shift=(window_size // 2) if (i % 2 == 1) else 0,
                    dropout=dropout,
                )
                for i in range(int(n_blocks))
            ]
        )
        self.out_norm = _RMSNorm(d_si)

    @staticmethod
    def _interleave_3d_morton_10b(q: torch.Tensor) -> torch.Tensor:
        """Spread 10-bit integer coordinates into 30-bit Morton Z-order bits (int64, zero host sync)."""
        x = q.to(torch.int64).clamp(0, 1023)
        x = (x | (x << 16)) & 0x030000FF
        x = (x | (x << 8)) & 0x0300F00F
        x = (x | (x << 4)) & 0x030C30C3
        x = (x | (x << 2)) & 0x09249249
        return x

    def forward(
        self,
        cl_feat: torch.Tensor,     # (N_cl, in_dim)
        xyz_mm: torch.Tensor,      # (N_cl, 3) float32
        edep_mip: torch.Tensor,    # (N_cl,) float32
        cl_ev: torch.Tensor,       # (N_cl,) int64 in [0, N_act)
        v_anchor_mm: torch.Tensor, # (N_act, 3) float32
        n_act: int | None = None,
    ) -> torch.Tensor:
        del n_act
        n_cl = cl_feat.shape[0]
        n_act_s = v_anchor_mm.shape[0]
        dev = cl_feat.device
        if n_cl == 0:
            return torch.empty((0, self.d_si), dtype=cl_feat.dtype, device=dev)

        h0 = self.in_proj(cl_feat)
        va_cl = v_anchor_mm[cl_ev].float()
        rel = xyz_mm.float() - va_cl
        # Preserve signed upstream dz on earliest vertex plane `first_si_vis` (matches silicon_fullpix.py:1290!)
        dz = torch.where(rel[:, 2].abs() > 10.0, rel[:, 2], torch.full_like(rel[:, 2], 30.01))
        rx = torch.nan_to_num(rel[:, 0] / dz, nan=0.0, posinf=0.5, neginf=-0.5).clamp(-0.5, 0.5)
        ry = torch.nan_to_num(rel[:, 1] / dz, nan=0.0, posinf=0.5, neginf=-0.5).clamp(-0.5, 0.5)
        rz = torch.nan_to_num((xyz_mm[:, 2].float() + 3000.0) / 1400.0, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)

        # 3D ray-Morton Z-order key strictly partitioned by event id
        qx = ((rx + 0.5) * 1023.0).to(torch.int64)
        qy = ((ry + 0.5) * 1023.0).to(torch.int64)
        qz = (rz * 1023.0).to(torch.int64)
        morton = self._interleave_3d_morton_10b(qx) | (self._interleave_3d_morton_10b(qy) << 1) | (self._interleave_3d_morton_10b(qz) << 2)
        sort_key = (cl_ev << 31) | morton
        order = torch.argsort(sort_key, stable=True)
        inv_order = _invert_permutation(order)

        h_s = h0[order]
        ev_s = cl_ev[order]
        coords_s = torch.stack([rx, ry, rz, torch.log1p(edep_mip.float().clamp_min(0.0))], dim=-1)[order]

        # Pad each event's sorted clusters to an exact multiple of W=64 inside a static-size buffer
        # `n_pad_cap = ceil((n_cl + n_act*(W-1))/W)*W` -> ZERO host sync, ZERO repeat_interleave,
        # SymInt-clean `n_act_s` (no per-`n_act` Dynamo specialization!), and exact B=1 == B=16 i.i.d.!
        w = self.window_size
        counts = torch.zeros((n_act_s,), dtype=torch.int64, device=dev)
        counts.scatter_add_(0, ev_s, torch.ones_like(ev_s))
        pad_counts = ((counts + (w - 1)) // w) * w
        src_starts = torch.cumsum(counts, dim=0) - counts
        dst_starts = torch.cumsum(pad_counts, dim=0) - pad_counts
        local_idx = torch.arange(n_cl, device=dev, dtype=torch.int64) - src_starts[ev_s]
        dst_pos = dst_starts[ev_s] + local_idx

        n_pad_cap = ((n_cl + n_act_s * (w - 1) + (w - 1)) // w) * w
        h_pad = torch.zeros((n_pad_cap, self.d_si), dtype=h_s.dtype, device=dev)
        c_pad = torch.zeros((n_pad_cap, 4), dtype=coords_s.dtype, device=dev)
        v_pad = torch.zeros((n_pad_cap,), dtype=torch.bool, device=dev)
        ev_pad = torch.full((n_pad_cap,), -1, dtype=torch.int64, device=dev)
        h_pad.index_copy_(0, dst_pos, h_s)
        c_pad.index_copy_(0, dst_pos, coords_s)
        v_pad[dst_pos] = True
        ev_pad.index_copy_(0, dst_pos, ev_s)

        for blk in self.blocks:
            h_pad = blk(h_pad, c_pad, ev_pad, v_pad)

        h_unpad = self.out_norm(h_pad[dst_pos])
        return h_unpad[inv_order]


class Gen7BilloirNDIVE(nn.Module):
    """Centered-FP32 Highland-MCS Analytical Billoir/NDIVE (`2.5 um` floor, `O(1)` 105-slab
    antiderivative tables, ONE stacked `(N_act, 6, 3, 3)` closed-form SPD cofactor solve).
    """

    def __init__(self, d_si: int = 128, min_scale_mm: float = 0.0025, *, irls_axis_sv: bool = False) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.min_scale_mm = float(min_scale_mm)
        self.irls_axis_sv = bool(irls_axis_sv)

        knots, rho, i0, i1, i2, slabs = _build_slab_antiderivative_tables()
        # Store O(1) 105-slab antiderivative tables in FP64 (ZERO cubic cancellation!)
        self.register_buffer("_knots", torch.tensor(knots, dtype=torch.float64), persistent=False)
        self.register_buffer("_rho", torch.tensor(rho, dtype=torch.float64), persistent=False)
        self.register_buffer("_i0", torch.tensor(i0, dtype=torch.float64), persistent=False)
        self.register_buffer("_i1", torch.tensor(i1, dtype=torch.float64), persistent=False)
        self.register_buffer("_i2", torch.tensor(i2, dtype=torch.float64), persistent=False)
        self.register_buffer("_slab_z_lo", torch.tensor(slabs[:, 0], dtype=torch.float32), persistent=False)
        self.register_buffer("_slab_z_hi", torch.tensor(slabs[:, 1], dtype=torch.float32), persistent=False)
        rho_nuc = float(LAMBDA_I_W_MM) / np.maximum(slabs[:, 4], 1e-3)
        # Continuous W volume fraction: pure W (3.504 mm) -> 1.0, FortuneBlock (6.951 mm) -> 0.50, Scint/Al/Si -> 0.0
        inv_x0_w = 1.0 / float(X0_W_MM)
        inv_x0_sc = 1.0 / float(X0_SCINT_MM)
        is_w = np.where(
            slabs[:, 3] < 15.0,
            np.clip((1.0 / np.maximum(slabs[:, 3], 1e-6) - inv_x0_sc) / (inv_x0_w - inv_x0_sc), 0.0, 1.0),
            0.0,
        ).astype(np.float32)
        self.register_buffer("_slab_rho_nuc", torch.tensor(rho_nuc, dtype=torch.float32), persistent=False)
        self.register_buffer("_slab_is_w", torch.tensor(is_w, dtype=torch.float32), persistent=False)
        self.register_buffer("_eye2", torch.eye(2, dtype=torch.float32), persistent=False)
        self.register_buffer("_p_prior_pv", torch.tensor([1e-2, 1e-2, 1.6e-3], dtype=torch.float32), persistent=False)
        self.register_buffer("_p_prior_sv", torch.tensor([4e-2, 4e-2, 4e-3], dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_sv_z_offsets",
            torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 4.0], [0.0, 0.0, 8.0], [0.0, 0.0, 15.0], [0.0, 0.0, 30.0]], dtype=torch.float32),
            persistent=False,
        )

        self.pv_weight_head = nn.Sequential(_RMSNorm(d_si + 8), nn.Linear(d_si + 8, 64), nn.SiLU(), nn.Linear(64, 1))
        self.sv_weight_head = nn.Sequential(_RMSNorm(d_si + 11), nn.Linear(d_si + 11, 64), nn.SiLU(), nn.Linear(64, 5))
        self.kink_parent_head = nn.Sequential(_RMSNorm(d_si + 11), nn.Linear(d_si + 11, 3))
        self.kink_daughter_head = nn.Sequential(_RMSNorm(d_si + 11), nn.Linear(d_si + 11, 3))
        self.logE_head = nn.Sequential(_RMSNorm(d_si + 8), nn.Linear(d_si + 8, 2))
        if self.irls_axis_sv:
            # Gen7.5 Rung 2 (NDIVE-v3): learnable lateral SV prior scale init 0.80 mm (clamped [0.25, 5.0] mm)
            self.sv_log_sigma_perp = nn.Parameter(torch.tensor(math.log(0.80), dtype=torch.float32))
            self.register_buffer(
                "_sv_l_slots",
                torch.tensor([1.5, 4.0, 8.0, 15.0, 30.0], dtype=torch.float32),
                persistent=False,
            )
            self.register_buffer("_eye3", torch.eye(3, dtype=torch.float32), persistent=False)

    def _eval_antiderivatives(self, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n_int = int(self._rho.shape[0])
        u_c = u.to(torch.float64).clamp(self._knots[0], self._knots[-1])
        idx = (torch.searchsorted(self._knots, u_c, right=True) - 1).clamp(0, n_int - 1)
        t0 = self._knots[idx]
        t1 = self._knots[idx + 1]
        uc = u_c.clamp(t0, t1)
        r = self._rho[idx]
        du = uc - t0
        f0 = self._i0[idx] + r * du
        f1 = self._i1[idx] + 0.5 * r * du * (uc + t0)
        f2 = self._i2[idx] + (1.0 / 3.0) * r * du * (t0 * t0 + t0 * uc + uc * uc)
        return f0, f1, f2

    def compute_j_stack_o1_fp32(self, z0: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        """Exact FP64 `O(1)` 2-plane Highland-MCS scattering integral via precomputed 105-slab antiderivatives
        (single batched `searchsorted` over `[u0, u1, hi2]`!).
        """
        z0_d = z0.to(torch.float64)
        z1_d = z1.to(torch.float64)
        z2_d = z2.to(torch.float64)
        dz12 = (z2_d - z1_d).clamp_min(1.0)
        a = (z1_d - z0_d) / dz12
        u0 = z0_d - float(_SLAB_Z_ORG_MM)
        u1 = z1_d - float(_SLAB_Z_ORG_MM)
        u2 = z2_d - float(_SLAB_Z_ORG_MM)
        hi2 = torch.maximum(u1, u2)
        f0_all, f1_all, f2_all = self._eval_antiderivatives(torch.stack([u0, u1, hi2], dim=0))
        f0_0, f0_1, f0_2 = f0_all[0], f0_all[1], f0_all[2]
        f1_0, f1_1, f1_2 = f1_all[0], f1_all[1], f1_all[2]
        f2_0, f2_1, f2_2 = f2_all[0], f2_all[1], f2_all[2]

        sgn1 = torch.where(u1 >= u0, 1.0, -1.0)
        m0_1 = (f0_1 - f0_0) * sgn1
        m1_1 = (f1_1 - f1_0) * sgn1
        m2_1 = (f2_1 - f2_0) * sgn1
        j1 = (m2_1 - 2.0 * u0 * m1_1 + (u0 * u0) * m0_1).clamp_min(0.0)

        m0_2 = f0_2 - f0_1
        m1_2 = f1_2 - f1_1
        m2_2 = f2_2 - f2_1
        j2 = (a * a) * (m2_2 - 2.0 * u2 * m1_2 + (u2 * u2) * m0_2).clamp_min(0.0)

        tau_tot = (m0_1 + m0_2).clamp_min(1e-4)
        hl_log = (1.0 + 0.038 * torch.log(tau_tot)).clamp_min(0.25)
        return ((j1 + j2) * (hl_log * hl_log)).to(torch.float32)

    def _compute_j_stack_cached_z12_fp32(
        self,
        z0_scalar: torch.Tensor,  # (..., 1) vertex Z (48x smaller searchsorted!)
        z12_cache: tuple[torch.Tensor, ...],
        *,
        has_slot_dim: bool,
    ) -> torch.Tensor:
        """Exact FP64 `O(1)` Highland-MCS integral reusing precomputed `(z1, z2)` antiderivatives
        and evaluating `searchsorted` ONLY on the scalar vertex `z0` (`48x` smaller, 0-ULP exact!).
        """
        z1_d, z2_d, u1_d, f0_1, f1_1, f2_1, m0_2, j2_base = z12_cache
        if has_slot_dim:
            z1_d = z1_d.unsqueeze(1)
            z2_d = z2_d.unsqueeze(1)
            u1_d = u1_d.unsqueeze(1)
            f0_1 = f0_1.unsqueeze(1)
            f1_1 = f1_1.unsqueeze(1)
            f2_1 = f2_1.unsqueeze(1)
            m0_2 = m0_2.unsqueeze(1)
            j2_base = j2_base.unsqueeze(1)

        z0_d = z0_scalar.to(torch.float64)
        u0_d = z0_d - float(_SLAB_Z_ORG_MM)
        f0_0, f1_0, f2_0 = self._eval_antiderivatives(u0_d)
        dz12 = (z2_d - z1_d).clamp_min(1.0)
        a = (z1_d - z0_d) / dz12

        sgn1 = torch.where(u1_d >= u0_d, 1.0, -1.0)
        m0_1 = (f0_1 - f0_0) * sgn1
        m1_1 = (f1_1 - f1_0) * sgn1
        m2_1 = (f2_1 - f2_0) * sgn1
        j1 = (m2_1 - 2.0 * u0_d * m1_1 + (u0_d * u0_d) * m0_1).clamp_min(0.0)
        j2 = (a * a) * j2_base

        tau_tot = (m0_1 + m0_2).clamp_min(1e-4)
        hl_log = (1.0 + 0.038 * torch.log(tau_tot)).clamp_min(0.25)
        return ((j1 + j2) * (hl_log * hl_log)).to(torch.float32)

    def _compute_sigma_eff(
        self,
        sig_pix1: torch.Tensor,
        sig_pix2: torch.Tensor,
        z0: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        mu_e: torch.Tensor,
        s_e: torch.Tensor,
        *,
        z12_cache: tuple[torch.Tensor, ...] | None = None,
        inv_e2_cached: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dz12 = (z2 - z1).clamp_min(1.0)
        a = (z1 - z0) / dz12
        if z12_cache is not None:
            j_stack = self._compute_j_stack_cached_z12_fp32(
                z0, z12_cache, has_slot_dim=(z1.ndim == 3)
            )
        else:
            j_stack = self.compute_j_stack_o1_fp32(z0, z1, z2)
        inv_e2 = (
            inv_e2_cached
            if inv_e2_cached is not None
            else torch.exp((-2.0 * mu_e + 2.0 * s_e * s_e).clamp(-16.0, 16.0))
        )
        mcs_var = (HIGHLAND_COEFF_GEV ** 2) * inv_e2 * j_stack
        reg_var = self.min_scale_mm ** 2
        eye2 = self._eye2.view((1,) * z1.ndim + (2, 2))
        return (
            ((1.0 + a).pow(2)).unsqueeze(-1).unsqueeze(-1) * sig_pix1
            + (a.pow(2)).unsqueeze(-1).unsqueeze(-1) * sig_pix2
            + (mcs_var + reg_var).unsqueeze(-1).unsqueeze(-1) * eye2
        )

    @staticmethod
    def _solve_spd_3x3_cofactor_fp32(mat: torch.Tensor, rhs: torch.Tensor, ridge: float = 1e-7) -> tuple[torch.Tensor, torch.Tensor]:
        """Batched Jacobi-equilibrated closed-form `3x3` SPD cofactor solve (zero cuSOLVER calls!)."""
        sym = 0.5 * (mat + mat.transpose(-1, -2))
        a00 = sym[..., 0, 0] + ridge
        a11 = sym[..., 1, 1] + ridge
        a22 = sym[..., 2, 2] + ridge
        a01 = sym[..., 0, 1]
        a02 = sym[..., 0, 2]
        a12 = sym[..., 1, 2]

        d0 = torch.rsqrt(a00.clamp_min(1e-20))
        d1 = torch.rsqrt(a11.clamp_min(1e-20))
        d2 = torch.rsqrt(a22.clamp_min(1e-20))
        t01 = a01 * d0 * d1
        t02 = a02 * d0 * d2
        t12 = a12 * d1 * d2

        c00 = 1.0 - t12 * t12
        c01 = t02 * t12 - t01
        c02 = t01 * t12 - t02
        c11 = 1.0 - t02 * t02
        c12 = t01 * t02 - t12
        c22 = 1.0 - t01 * t01

        det = c00 + t01 * c01 + t02 * c02
        # Smooth C1 damping ramp: exact 0.0 for det >= 1e-5, quadratic ramp to 1e-4 as det -> 0 (ZERO discontinuity!)
        det_deficit = (1e-5 - det).clamp(0.0, 1e-5) / 1e-5
        delta = 1e-4 * (det_deficit * det_deficit)
        diag_d = 1.0 + delta
        d2_m1 = delta * (2.0 + delta)
        c00 = c00 + d2_m1
        c11 = c11 + d2_m1
        c22 = c22 + d2_m1
        c01 = c01 - t01 * delta
        c02 = c02 - t02 * delta
        c12 = c12 - t12 * delta
        det = (diag_d * c00 + t01 * c01 + t02 * c02).clamp_min(1e-12)

        inv_det = 1.0 / det
        k00 = c00 * inv_det * d0 * d0
        k01 = c01 * inv_det * d0 * d1
        k02 = c02 * inv_det * d0 * d2
        k11 = c11 * inv_det * d1 * d1
        k12 = c12 * inv_det * d1 * d2
        k22 = c22 * inv_det * d2 * d2

        cov = torch.stack(
            [
                torch.stack([k00, k01, k02], dim=-1),
                torch.stack([k01, k11, k12], dim=-1),
                torch.stack([k02, k12, k22], dim=-1),
            ],
            dim=-2,
        )
        sol = torch.matmul(cov, rhs.unsqueeze(-1)).squeeze(-1)
        return sol, cov

    def _billoir_batched_step(
        self,
        dx1: torch.Tensor,    # (N, S, M) local x1 - v_ref_x
        dy1: torch.Tensor,    # (N, S, M) local y1 - v_ref_y
        dz1: torch.Tensor,    # (N, S, M) local z1 - v_ref_z
        z1_abs: torch.Tensor, # (N, S, M)
        z2_abs: torch.Tensor, # (N, S, M)
        tx: torch.Tensor,     # (N, S, M)
        ty: torch.Tensor,     # (N, S, M)
        sig1: torch.Tensor,   # (N, S, M, 2, 2)
        sig2: torch.Tensor,   # (N, S, M, 2, 2)
        mu_e: torch.Tensor,   # (N, S, M)
        s_e: torch.Tensor,    # (N, S, M)
        w_slot: torch.Tensor, # (N, S, M)
        dv_cur: torch.Tensor, # (N, S, 3) current centered vertex
        v_ref_z: torch.Tensor,# (N, 1, 1)
        dv_prior: torch.Tensor, # (N, S, 3)
        p_prior: torch.Tensor,  # (N, S, 3)
        *,
        p_prior_mat: torch.Tensor | None = None,  # (N, S, 3, 3) optional full rank-1/anisotropic precision
        z12_cache: tuple[torch.Tensor, ...] | None = None,
        inv_e2_cached: torch.Tensor | None = None,
        sig_eff_cached: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if sig_eff_cached is not None:
            sig_eff = sig_eff_cached
        else:
            z0_scalar = v_ref_z + dv_cur[..., 2:3]  # (N, S, 1) — evaluate searchsorted on 1 scalar/slot, not M!
            sig_eff = self._compute_sigma_eff(
                sig1,
                sig2,
                z0_scalar if z12_cache is not None else z0_scalar.expand_as(z1_abs),
                z1_abs,
                z2_abs,
                mu_e,
                s_e,
                z12_cache=z12_cache,
                inv_e2_cached=inv_e2_cached,
            )  # (N, S, M, 2, 2)
        s00 = sig_eff[..., 0, 0].clamp_min(1e-8)
        s11 = sig_eff[..., 1, 1].clamp_min(1e-8)
        s01 = sig_eff[..., 0, 1]
        det2 = (s00 * s11 - s01 * s01).clamp_min(1e-14)
        w00 = w_slot * (s11 / det2)
        w11 = w_slot * (s00 / det2)
        w01 = w_slot * (-s01 / det2)

        # Measurement equation in local centered frame:
        # r_x = dx1 - tx * dz1 = dv_x - tx * dv_z
        # r_y = dy1 - ty * dz1 = dv_y - ty * dv_z
        rx = dx1 - tx * dz1
        ry = dy1 - ty * dz1

        if p_prior_mat is not None:
            h00 = w00.sum(dim=-1)
            h01 = w01.sum(dim=-1)
            h11 = w11.sum(dim=-1)
            h02 = -(w00 * tx + w01 * ty).sum(dim=-1)
            h12 = -(w01 * tx + w11 * ty).sum(dim=-1)
            h22 = (w00 * tx * tx + 2.0 * w01 * tx * ty + w11 * ty * ty).sum(dim=-1)

            b0 = (w00 * rx + w01 * ry).sum(dim=-1)
            b1 = (w01 * rx + w11 * ry).sum(dim=-1)
            b2 = -((w00 * tx + w01 * ty) * rx + (w01 * tx + w11 * ty) * ry).sum(dim=-1)

            mat_tracks = torch.stack(
                [
                    torch.stack([h00, h01, h02], dim=-1),
                    torch.stack([h01, h11, h12], dim=-1),
                    torch.stack([h02, h12, h22], dim=-1),
                ],
                dim=-2,
            )
            rhs_tracks = torch.stack([b0, b1, b2], dim=-1)
            mat = mat_tracks + p_prior_mat
            rhs = rhs_tracks + torch.matmul(p_prior_mat, dv_prior.unsqueeze(-1)).squeeze(-1)
        else:
            h00 = w00.sum(dim=-1) + p_prior[..., 0]
            h01 = w01.sum(dim=-1)
            h11 = w11.sum(dim=-1) + p_prior[..., 1]
            h02 = -(w00 * tx + w01 * ty).sum(dim=-1)
            h12 = -(w01 * tx + w11 * ty).sum(dim=-1)
            h22 = (w00 * tx * tx + 2.0 * w01 * tx * ty + w11 * ty * ty).sum(dim=-1) + p_prior[..., 2]

            b0 = (w00 * rx + w01 * ry).sum(dim=-1) + p_prior[..., 0] * dv_prior[..., 0]
            b1 = (w01 * rx + w11 * ry).sum(dim=-1) + p_prior[..., 1] * dv_prior[..., 1]
            b2 = -((w00 * tx + w01 * ty) * rx + (w01 * tx + w11 * ty) * ry).sum(dim=-1) + p_prior[..., 2] * dv_prior[..., 2]

            mat = torch.stack(
                [
                    torch.stack([h00, h01, h02], dim=-1),
                    torch.stack([h01, h11, h12], dim=-1),
                    torch.stack([h02, h12, h22], dim=-1),
                ],
                dim=-2,
            )
            rhs = torch.stack([b0, b1, b2], dim=-1)
        dv_new, cov = self._solve_spd_3x3_cofactor_fp32(mat, rhs)
        return dv_new.clamp(-250.0, 250.0), cov

    def compute_muon_mcs_var_fp32(
        self,
        z_pv: torch.Tensor,
        p_mu_gev: torch.Tensor,
        z_exit_mm: float = -1675.0,
    ) -> torch.Tensor:
        """Exact 105-slab FP64 Highland-MCS transverse variance [mm^2] for a muon from `z_pv` to `z_exit_mm`."""
        z0_d = z_pv.to(torch.float64)
        z1_d = torch.maximum(z0_d, torch.full_like(z0_d, float(z_exit_mm)))
        u0 = z0_d - float(_SLAB_Z_ORG_MM)
        u1 = z1_d - float(_SLAB_Z_ORG_MM)
        f0_all, f1_all, f2_all = self._eval_antiderivatives(torch.stack([u0, u1], dim=0))
        m0 = (f0_all[1] - f0_all[0]).clamp_min(0.0)
        m1 = f1_all[1] - f1_all[0]
        m2 = f2_all[1] - f2_all[0]
        j_mu = (m2 - 2.0 * u0 * m1 + (u0 * u0) * m0).clamp_min(0.0)
        tau = m0.clamp_min(1e-4)
        hl_log = (1.0 + 0.038 * torch.log(tau)).clamp_min(0.25)
        p_safe = p_mu_gev.to(torch.float64).clamp_min(1.0)
        sig2 = ((float(HIGHLAND_COEFF_GEV) / p_safe) ** 2) * j_mu * (hl_log * hl_log)
        return sig2.to(torch.float32)

    def forward(
        self,
        trk_feat: torch.Tensor,          # (N_act, M, d_si)
        trk_state_0: torch.Tensor,       # (N_act, M, 5) [x1, y1, z1, tx, ty] float32
        trk_z2: torch.Tensor,            # (N_act, M) float32
        trk_cov1: torch.Tensor,          # (N_act, M, 2, 2) float32
        trk_cov2: torch.Tensor,          # (N_act, M, 2, 2) float32
        trk_mask: torch.Tensor,          # (N_act, M) bool
        v_anchor_mm: torch.Tensor,       # (N_act, 3) float32
        *,
        cal_coarse_axis: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Strictly FP32 from top to bottom; caller (`Gen7VertexSiFrontend.forward`) wraps the call site
        # in outer `torch.amp.autocast(enabled=False)` so compiled `billoir_ndive` never toggles nested
        # autocast around `nn.Linear` (eliminates PyTorch 2.7.1 TorchInductor sm_90 addmm dtype bug).
        n_act, m_trk, _ = trk_feat.shape
        dev = trk_feat.device

        v_ref = v_anchor_mm.float()
        st = trk_state_0.float()
        x1, y1, z1, tx, ty = st[..., 0], st[..., 1], st[..., 2], st[..., 3], st[..., 4]
        z2 = trk_z2.float()
        mask_f = trk_mask.float()

        dx1_loc = x1 - v_ref[:, 0:1]
        dy1_loc = y1 - v_ref[:, 1:2]
        dz1_loc = z1 - v_ref[:, 2:3]

        g_in = torch.stack(
            [
                dx1_loc / 50.0,
                dy1_loc / 50.0,
                dz1_loc / 150.0,
                tx / 0.2,
                ty / 0.2,
                torch.log1p(trk_cov1[..., 0, 0].clamp_min(1e-8).sqrt() * 1000.0),
                torch.log1p((z2 - z1).clamp_min(1.0) / 30.0),
                mask_f,
            ],
            dim=-1,
        )  # (N_act, M, 8)
        h_in = torch.cat([trk_feat.float(), g_in], dim=-1)
        le_raw = self.logE_head(h_in).float()
        mu_e = (2.5 + 3.5 * torch.tanh(le_raw[..., 0] / 2.0)).clamp(-0.5, 7.5)
        s_e = (0.3 + F.softplus(le_raw[..., 1])).clamp(0.1, 2.0)
        inv_e2_ev = torch.exp((-2.0 * mu_e + 2.0 * s_e * s_e).clamp(-16.0, 16.0))

        # Precompute FP64 (z1, z2) 105-slab antiderivatives ONCE for all 4 sigma_eff evaluations (0-ULP exact!)
        z1_d = z1.to(torch.float64)
        z2_d = z2.to(torch.float64)
        u1_d = z1_d - float(_SLAB_Z_ORG_MM)
        u2_d = z2_d - float(_SLAB_Z_ORG_MM)
        hi2_d = torch.maximum(u1_d, u2_d)
        f0_12, f1_12, f2_12 = self._eval_antiderivatives(torch.stack([u1_d, hi2_d], dim=0))
        f0_1, f1_1, f2_1 = f0_12[0], f1_12[0], f2_12[0]
        m0_2 = f0_12[1] - f0_1
        m1_2 = f1_12[1] - f1_1
        m2_2 = f2_12[1] - f2_1
        j2_base = (m2_2 - 2.0 * u2_d * m1_2 + (u2_d * u2_d) * m0_2).clamp_min(0.0)
        z12_cache = (z1_d, z2_d, u1_d, f0_1, f1_1, f2_1, m0_2, j2_base)

        # 1. Fast initial centered-FP32 PV fit to compute IP features for SV & Kink heads
        pi_pv = torch.sigmoid(self.pv_weight_head(h_in).float().squeeze(-1)) * mask_f
        dv_prior_pv = torch.zeros((n_act, 1, 3), dtype=torch.float32, device=dev)
        p_pr_pv = self._p_prior_pv.view(1, 1, 3).expand(n_act, 1, 3)

        with torch.set_grad_enabled(torch.is_grad_enabled() and (not self.irls_axis_sv)):
            dv_pv_0, _ = self._billoir_batched_step(
                dx1_loc.unsqueeze(1),
                dy1_loc.unsqueeze(1),
                dz1_loc.unsqueeze(1),
                z1.unsqueeze(1),
                z2.unsqueeze(1),
                tx.unsqueeze(1),
                ty.unsqueeze(1),
                trk_cov1.unsqueeze(1),
                trk_cov2.unsqueeze(1),
                mu_e.unsqueeze(1),
                s_e.unsqueeze(1),
                pi_pv.unsqueeze(1),
                dv_prior_pv,
                v_ref[:, 2:3].unsqueeze(-1),
                dv_prior_pv,
                p_pr_pv,
                z12_cache=z12_cache,
                inv_e2_cached=inv_e2_ev.unsqueeze(1),
            )

        # Pure-observable 2D shower/jet slope (used for axis-constrained SV prior & signed IP!)
        tr_den = mask_f.sum(dim=1).clamp_min(1.0)
        tr_dir_xy = torch.stack([(tx * mask_f).sum(dim=1) / tr_den, (ty * mask_f).sum(dim=1) / tr_den], dim=-1)
        if cal_coarse_axis is not None:
            ax_xy = cal_coarse_axis[:, 3:5].float()
            ax_fin = torch.isfinite(ax_xy).all(dim=-1, keepdim=True)
            raw_jet_xy = torch.where(ax_fin, torch.nan_to_num(ax_xy, nan=0.0, posinf=0.0, neginf=0.0), tr_dir_xy)
        else:
            raw_jet_xy = tr_dir_xy

        if self.irls_axis_sv:
            # Gen7.5 Rung 2: 3-step deterministic-annealing smooth Cauchy-IRLS PV (c_t in (9, 4, 2)).
            # Warm-up steps (c2=81, 16) run detached (1-step implicit fixed-point differentiation -> exact
            # forward convergence with 5x smaller TorchInductor backward graph & zero chained-inverse blowup),
            # while final c2=4.0 Cauchy weighting & stacked 6-slot solve stay 100% differentiable!
            with torch.no_grad():
                dv_warm = dv_pv_0.detach()
                for c2 in (81.0, 16.0):
                    v_cur = v_ref + dv_warm[:, 0, :]
                    sig_eff_ir = self._compute_sigma_eff(
                        trk_cov1,
                        trk_cov2,
                        v_cur[:, 2:3],
                        z1,
                        z2,
                        mu_e,
                        s_e,
                        z12_cache=z12_cache,
                        inv_e2_cached=inv_e2_ev,
                    )
                    dz_ir = (v_cur[:, 2:3] - z1).clamp(-300.0, 300.0)
                    ex_ir = (x1 + tx * dz_ir) - v_cur[:, 0:1]
                    ey_ir = (y1 + ty * dz_ir) - v_cur[:, 1:2]
                    s00_ir = sig_eff_ir[..., 0, 0].clamp_min(1e-8)
                    s11_ir = sig_eff_ir[..., 1, 1].clamp_min(1e-8)
                    s01_ir = sig_eff_ir[..., 0, 1]
                    det_ir = (s00_ir * s11_ir - s01_ir * s01_ir).clamp_min(1e-14)
                    chi2_ir = (
                        (s11_ir * ex_ir * ex_ir - 2.0 * s01_ir * ex_ir * ey_ir + s00_ir * ey_ir * ey_ir) / det_ir
                    ).clamp(0.0, 1e4) * mask_f
                    w_warm = pi_pv * (1.0 / (1.0 + chi2_ir / c2)).clamp_min(0.02)
                    dv_warm, _ = self._billoir_batched_step(
                        dx1_loc.unsqueeze(1),
                        dy1_loc.unsqueeze(1),
                        dz1_loc.unsqueeze(1),
                        z1.unsqueeze(1),
                        z2.unsqueeze(1),
                        tx.unsqueeze(1),
                        ty.unsqueeze(1),
                        trk_cov1.unsqueeze(1),
                        trk_cov2.unsqueeze(1),
                        mu_e.unsqueeze(1),
                        s_e.unsqueeze(1),
                        w_warm.unsqueeze(1),
                        dv_warm,
                        v_ref[:, 2:3].unsqueeze(-1),
                        dv_prior_pv,
                        p_pr_pv,
                        sig_eff_cached=sig_eff_ir.unsqueeze(1),
                    )
            # Final differentiable Cauchy IRLS step at c2 = 4.0 (c = 2 sigma)
            v_cur = v_ref + dv_warm[:, 0, :]
            sig_eff_f3 = self._compute_sigma_eff(
                trk_cov1,
                trk_cov2,
                v_cur[:, 2:3].detach(),
                z1,
                z2,
                mu_e,
                s_e,
                z12_cache=z12_cache,
                inv_e2_cached=inv_e2_ev,
            )
            dz_f3 = (v_cur[:, 2:3] - z1).clamp(-300.0, 300.0)
            ex_f3 = (x1 + tx * dz_f3) - v_cur[:, 0:1]
            ey_f3 = (y1 + ty * dz_f3) - v_cur[:, 1:2]
            s00_f3 = sig_eff_f3[..., 0, 0].clamp_min(1e-8)
            s11_f3 = sig_eff_f3[..., 1, 1].clamp_min(1e-8)
            s01_f3 = sig_eff_f3[..., 0, 1]
            det_f3 = (s00_f3 * s11_f3 - s01_f3 * s01_f3).clamp_min(1e-14)
            chi2_f3 = (
                (s11_f3 * ex_f3 * ex_f3 - 2.0 * s01_f3 * ex_f3 * ey_f3 + s00_f3 * ey_f3 * ey_f3) / det_f3
            ).clamp(0.0, 1e4) * mask_f
            w_pv_final = pi_pv * (1.0 / (1.0 + chi2_f3 / 4.0)).clamp_min(0.02)
            dv_pv_conv, _ = self._billoir_batched_step(
                dx1_loc.unsqueeze(1),
                dy1_loc.unsqueeze(1),
                dz1_loc.unsqueeze(1),
                z1.unsqueeze(1),
                z2.unsqueeze(1),
                tx.unsqueeze(1),
                ty.unsqueeze(1),
                trk_cov1.unsqueeze(1),
                trk_cov2.unsqueeze(1),
                mu_e.unsqueeze(1),
                s_e.unsqueeze(1),
                w_pv_final.unsqueeze(1),
                dv_warm,
                v_ref[:, 2:3].unsqueeze(-1),
                dv_prior_pv,
                p_pr_pv,
                sig_eff_cached=sig_eff_f3.unsqueeze(1),
            )
        else:
            dv_pv_conv = dv_pv_0
            w_pv_final = pi_pv

        # Compute per-track IP wrt initial (or IRLS-converged) PV
        v_pv_0 = v_ref + dv_pv_conv[:, 0, :]
        sig_eff_0 = self._compute_sigma_eff(
            trk_cov1,
            trk_cov2,
            v_pv_0[:, 2:3],
            z1,
            z2,
            mu_e,
            s_e,
            z12_cache=z12_cache,
            inv_e2_cached=inv_e2_ev,
        )
        dz_p0 = (v_pv_0[:, 2:3] - z1).clamp(-300.0, 300.0)
        ex_0 = (x1 + tx * dz_p0) - v_pv_0[:, 0:1]
        ey_0 = (y1 + ty * dz_p0) - v_pv_0[:, 1:2]
        d0_0 = torch.sqrt(ex_0 * ex_0 + ey_0 * ey_0 + 1e-12) * mask_f
        s00 = sig_eff_0[..., 0, 0].clamp_min(1e-8)
        s11 = sig_eff_0[..., 1, 1].clamp_min(1e-8)
        s01 = sig_eff_0[..., 0, 1]
        det_0 = (s00 * s11 - s01 * s01).clamp_min(1e-14)
        chi2_0 = ((s11 * ex_0 * ex_0 - 2.0 * s01 * ex_0 * ey_0 + s00 * ey_0 * ey_0) / det_0).clamp(0.0, 1e5) * mask_f
        ip_sig_0 = torch.sqrt(chi2_0 + 1e-8)

        h_sv = torch.cat(
            [h_in, torch.stack([torch.asinh(d0_0 * 1000.0 / 25.0), torch.log1p(ip_sig_0), w_pv_final], dim=-1)],
            dim=-1,
        )  # (N_act, M, d_si + 11)
        w_sv = torch.sigmoid(self.sv_weight_head(h_sv).float()) * mask_f.unsqueeze(-1)  # (N_act, M, 5)

        # 2. ONE stacked (N_act, 6, 3, 3) batched closed-form 3x3 cofactor solve for [PV, SV_0..4]!
        w_all6 = torch.cat([w_pv_final.unsqueeze(1), w_sv.transpose(1, 2)], dim=1)  # (N_act, 6, M)
        p_pr6 = torch.cat([p_pr_pv, self._p_prior_sv.view(1, 1, 3).expand(n_act, 5, 3)], dim=1)
        p_prior_mat6: torch.Tensor | None = None
        if self.irls_axis_sv:
            # NDIVE-v3: Axis-constrained rank-1 3x3 SV precision P_sv = sigma_perp^-2 (I - u u^T) + sigma_par^-2 u u^T
            tx_j = raw_jet_xy[:, 0].clamp(-1.0, 1.0)
            ty_j = raw_jet_xy[:, 1].clamp(-1.0, 1.0)
            inv_nj = torch.rsqrt(1.0 + tx_j * tx_j + ty_j * ty_j)
            u_jet = torch.stack([tx_j * inv_nj, ty_j * inv_nj, inv_nj], dim=-1)  # (N_act, 3)
            sig_perp = torch.exp(self.sv_log_sigma_perp.float().clamp(math.log(0.25), math.log(5.0)))
            inv_sperp2 = 1.0 / (sig_perp * sig_perp)
            inv_spar2 = 1.0 / (25.0 * 25.0)
            uuT = u_jet[:, None, :, None] * u_jet[:, None, None, :]  # (N_act, 1, 3, 3)
            eye3 = self._eye3.view(1, 1, 3, 3)
            p_sv_mat = inv_sperp2 * (eye3 - uuT) + inv_spar2 * uuT  # (N_act, 1, 3, 3)
            p_pv_mat = torch.diag_embed(p_pr_pv)                    # (N_act, 1, 3, 3)
            p_prior_mat6 = torch.cat([p_pv_mat, p_sv_mat.expand(n_act, 5, 3, 3)], dim=1)  # (N_act, 6, 3, 3)
            sv_offsets_3d = self._sv_l_slots.view(1, 5, 1) * u_jet.unsqueeze(1)  # (N_act, 5, 3)
            dv_cur6 = torch.cat([dv_pv_conv, dv_pv_conv + sv_offsets_3d], dim=1)
            dv_pr6 = torch.cat([dv_prior_pv, dv_pv_conv + sv_offsets_3d], dim=1)
        else:
            dv_cur6 = torch.cat([dv_pv_0, dv_pv_0 + self._sv_z_offsets.unsqueeze(0)], dim=1)  # (N_act, 6, 3)
            dv_pr6 = torch.cat([dv_prior_pv, dv_pv_0 + self._sv_z_offsets.unsqueeze(0)], dim=1)

        dv_sol6, cov_sol6 = self._billoir_batched_step(
            dx1_loc.unsqueeze(1).expand(n_act, 6, m_trk),
            dy1_loc.unsqueeze(1).expand(n_act, 6, m_trk),
            dz1_loc.unsqueeze(1).expand(n_act, 6, m_trk),
            z1.unsqueeze(1).expand(n_act, 6, m_trk),
            z2.unsqueeze(1).expand(n_act, 6, m_trk),
            tx.unsqueeze(1).expand(n_act, 6, m_trk),
            ty.unsqueeze(1).expand(n_act, 6, m_trk),
            trk_cov1.unsqueeze(1).expand(n_act, 6, m_trk, 2, 2),
            trk_cov2.unsqueeze(1).expand(n_act, 6, m_trk, 2, 2),
            mu_e.unsqueeze(1).expand(n_act, 6, m_trk),
            s_e.unsqueeze(1).expand(n_act, 6, m_trk),
            w_all6,
            dv_cur6,
            v_ref[:, 2:3].unsqueeze(-1),
            dv_pr6,
            p_pr6,
            p_prior_mat=p_prior_mat6,
            z12_cache=z12_cache,
            inv_e2_cached=inv_e2_ev.unsqueeze(1),
        )

        v_pv = v_ref + dv_sol6[:, 0, :]            # (N_act, 3)
        cov_pv = cov_sol6[:, 0, :, :]              # (N_act, 3, 3)
        sv_slots_mm = v_ref.unsqueeze(1) + dv_sol6[:, 1:6, :]  # (N_act, 5, 3)
        sv_cov_mm2 = cov_sol6[:, 1:6, :, :]        # (N_act, 5, 3, 3)

        # Final per-track IP & significance wrt converged PV
        dz_pv = (v_pv[:, 2:3] - z1).clamp(-300.0, 300.0)
        ex_f = (x1 + tx * dz_pv) - v_pv[:, 0:1]
        ey_f = (y1 + ty * dz_pv) - v_pv[:, 1:2]
        trk_ip_um = torch.sqrt(ex_f * ex_f + ey_f * ey_f + 1e-12) * 1000.0 * mask_f
        sig_eff_f = self._compute_sigma_eff(
            trk_cov1,
            trk_cov2,
            v_pv[:, 2:3],
            z1,
            z2,
            mu_e,
            s_e,
            z12_cache=z12_cache,
            inv_e2_cached=inv_e2_ev,
        )
        sf00 = sig_eff_f[..., 0, 0].clamp_min(1e-8)
        sf11 = sig_eff_f[..., 1, 1].clamp_min(1e-8)
        sf01 = sig_eff_f[..., 0, 1]
        det_f = (sf00 * sf11 - sf01 * sf01).clamp_min(1e-14)
        chi2_f = ((sf11 * ex_f * ex_f - 2.0 * sf01 * ex_f * ey_f + sf00 * ey_f * ey_f) / det_f).clamp(0.0, 1e5) * mask_f
        trk_ip_sig = torch.sqrt(chi2_f + 1e-8) * mask_f

        # Gen7.4: Exact fixed-target 3D PCA lifetime-signed IP significance using pure-observable shower slope:
        proj_jet = ex_f * (raw_jet_xy[:, 0:1] - tx) + ey_f * (raw_jet_xy[:, 1:2] - ty)
        sign_d0 = torch.where(proj_jet >= 0.0, torch.ones_like(proj_jet), -torch.ones_like(proj_jet))
        trk_signed_ip_sig = sign_d0 * trk_ip_sig

        # 3. 3 Kink slots (6..8) via centered skew-line intersection + 105-slab material LLR
        par_lg = self.kink_parent_head(h_sv).float()
        dau_lg = self.kink_daughter_head(h_sv).float()
        any_t = (mask_f.sum(dim=1, keepdim=True) > 0.5).float()
        neg_inf = torch.full_like(par_lg, -1e4)
        mk3 = trk_mask.unsqueeze(-1).expand_as(par_lg)
        w_par = F.softmax(torch.where(mk3, par_lg, neg_inf), dim=1) * any_t.unsqueeze(-1)
        w_dau = F.softmax(torch.where(mk3, dau_lg, neg_inf), dim=1) * any_t.unsqueeze(-1)

        st_loc = torch.stack([dx1_loc, dy1_loc, dz1_loc, tx, ty], dim=-1)
        p_st = torch.einsum("nmk,nmd->nkd", w_par, st_loc)
        d_st = torch.einsum("nmk,nmd->nkd", w_dau, st_loc)
        d_mu_e = torch.einsum("nmk,nm->nk", w_dau, mu_e)

        dp_tx = p_st[..., 3] - d_st[..., 3]
        dp_ty = p_st[..., 4] - d_st[..., 4]
        d_tx_sq = (dp_tx * dp_tx + dp_ty * dp_ty).clamp_min(1e-10)
        theta_kink = torch.sqrt(d_tx_sq)
        z_mid = 0.5 * (p_st[..., 2] + d_st[..., 2])
        px_m = p_st[..., 0] + p_st[..., 3] * (z_mid - p_st[..., 2])
        py_m = p_st[..., 1] + p_st[..., 4] * (z_mid - p_st[..., 2])
        dx_m = d_st[..., 0] + d_st[..., 3] * (z_mid - d_st[..., 2])
        dy_m = d_st[..., 1] + d_st[..., 4] * (z_mid - d_st[..., 2])
        r_m_sq = (px_m - dx_m).pow(2) + (py_m - dy_m).pow(2)
        denom_k = d_tx_sq + r_m_sq / (300.0 ** 2) + 2.5e-7
        dz_k = (-(dp_tx * (px_m - dx_m) + dp_ty * (py_m - dy_m)) / denom_k).clamp(-150.0, 150.0)
        zk_loc = z_mid + dz_k
        px_k = px_m + p_st[..., 3] * dz_k
        py_k = py_m + p_st[..., 4] * dz_k
        dx_k = dx_m + d_st[..., 3] * dz_k
        dy_k = dy_m + d_st[..., 4] * dz_k

        v_kink_xyz = v_ref.unsqueeze(1) + torch.stack([0.5 * (px_k + dx_k), 0.5 * (py_k + dy_k), zk_loc], dim=-1)
        v_kink_xyz = torch.where(any_t.unsqueeze(-1) > 0.5, v_kink_xyz, v_pv.unsqueeze(1).expand_as(v_kink_xyz))
        d_dca = torch.sqrt((px_k - dx_k).pow(2) + (py_k - dy_k).pow(2) + 1e-12) * any_t
        sig_xy_typ = 0.008
        sig_z_k = (sig_xy_typ / theta_kink.clamp_min(5e-4)).clamp(0.1, 60.0)
        p_dau = torch.exp(d_mu_e).clamp(0.5, 2500.0)
        pt_kink = (p_dau * torch.sin(theta_kink.clamp(0.0, 1.0))).clamp_max(20.0)

        # 105-slab Gaussian material density LLR
        inv_s2 = 1.0 / (math.sqrt(2.0) * sig_z_k.unsqueeze(-1))
        p_slab = 0.5 * (
            torch.special.erf((self._slab_z_hi.view(1, 1, 105) - v_kink_xyz[..., 2:3]) * inv_s2)
            - torch.special.erf((self._slab_z_lo.view(1, 1, 105) - v_kink_xyz[..., 2:3]) * inv_s2)
        ).clamp_min(0.0)
        p_cov = p_slab.sum(dim=-1).clamp(0.0, 1.0)
        rho_exp = (p_slab * self._slab_rho_nuc.view(1, 1, 105)).sum(dim=-1) + (1.0 - p_cov) * (LAMBDA_I_W_MM / 747700.0)
        w_prob = (p_slab * self._slab_is_w.view(1, 1, 105)).sum(dim=-1).clamp(0.0, 1.0)
        lam_mat = -torch.log(rho_exp + 0.05)

        k_xy2 = sig_xy_typ ** 2 + (0.5 * d_dca).pow(2)
        k_z2 = sig_z_k.pow(2)
        z0 = torch.zeros_like(k_xy2)
        kink_cov = torch.stack(
            [
                torch.stack([k_xy2, z0, z0], dim=-1),
                torch.stack([z0, k_xy2, z0], dim=-1),
                torch.stack([z0, z0, k_z2], dim=-1),
            ],
            dim=-2,
        )

        kink_slots_feat = torch.stack(
            [
                (v_kink_xyz[..., 0] - v_pv[:, 0:1]) / 50.0,
                (v_kink_xyz[..., 1] - v_pv[:, 1:2]) / 50.0,
                (v_kink_xyz[..., 2] - v_pv[:, 2:3]) / 100.0,
                torch.log1p(d_dca * 1000.0),
                torch.log1p(theta_kink * 1000.0),
                torch.log1p(pt_kink),
                lam_mat,
                w_prob,
                torch.log1p((d_dca / (2.0 * sig_xy_typ)).pow(2).clamp_max(1e4)),
                any_t.expand(n_act, 3),
            ],
            dim=-1,
        )  # (N_act, 3, 10)

        vtx_xyz_mm = torch.cat([v_pv.unsqueeze(1), sv_slots_mm, v_kink_xyz], dim=1)     # (N_act, 9, 3)
        vtx_cov_mm2 = torch.cat([cov_pv.unsqueeze(1), sv_cov_mm2, kink_cov], dim=1)    # (N_act, 9, 3, 3)
        dv_all = vtx_xyz_mm - v_pv.unsqueeze(1)
        diag_c = torch.diagonal(vtx_cov_mm2 + cov_pv.unsqueeze(1), dim1=-2, dim2=-1).clamp_min(self.min_scale_mm ** 2)
        vtx_flight_sig = torch.sqrt((dv_all.pow(2) / diag_c).sum(dim=-1).clamp_min(0.0) + 1e-8).clamp_max(50.0)
        vtx_flight_sig = torch.cat([torch.zeros_like(vtx_flight_sig[:, :1]), vtx_flight_sig[:, 1:]], dim=1)

        ndive_scale_pv = torch.sqrt(
            torch.diagonal(cov_pv, dim1=-2, dim2=-1).clamp(self.min_scale_mm ** 2, 2500.0)
        )
        trk_logE_post = torch.stack([mu_e, s_e], dim=-1)

        return {
            "vtx_xyz_mm": vtx_xyz_mm,
            "vtx_cov_mm2": vtx_cov_mm2,
            "vtx_flight_sig": vtx_flight_sig,
            "sv_slots_mm": sv_slots_mm,
            "kink_slots_feat": kink_slots_feat,
            "trk_ip_um": trk_ip_um,
            "trk_ip_sig": trk_ip_sig,
            "trk_signed_ip_sig": trk_signed_ip_sig,
            "trk_logE_post": trk_logE_post,
            "ndive_pv_mm": v_pv,
            "ndive_scale_pv_mm": ndive_scale_pv,
        }


class _Gen7RepulsiveVertexSubhitCrossAttn(nn.Module):
    """9-query (`[1 PV, 5 SV, 3 Kink]`) repulsive native-subhit BF16 SDPA cross-attention
    with analytical 2D IP log-likelihood bias `-0.5 * log1p(d0_ij^2 / sigma_eff_ij^2)`.
    Replaces `RayShearedFovealDeepCore` (-8.74 GF/ev!).
    """

    def __init__(self, d_si: int = 128, n_heads: int = 4, subhit_cap: int = 256, dropout: float = 0.08) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_heads = int(n_heads)
        self.head_dim = d_si // n_heads
        self.subhit_cap = int(subhit_cap)

        self.slot_emb = nn.Parameter(torch.randn(1, 9, d_si) * 0.02)
        self.vtx_geom_proj = nn.Sequential(_RMSNorm(7), nn.Linear(7, d_si))
        self.q_norm = _RMSNorm(d_si)
        self.kv_norm = _RMSNorm(d_si)
        self.q_proj = nn.Linear(d_si, d_si, bias=False)
        self.k_proj = nn.Linear(d_si, d_si, bias=False)
        self.v_proj = nn.Linear(d_si, d_si, bias=False)
        self.q_head_norm = _RMSNorm(self.head_dim)
        self.k_head_norm = _RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_si, d_si, bias=False)
        self.attn_post_norm = _RMSNorm(d_si)
        self.res_attn = nn.Parameter(torch.full((d_si,), 0.2))
        self.ffn_norm = _RMSNorm(d_si)
        self.ffn = _swiglu_mlp(d_si, mult=4, dropout=dropout)
        self.ffn_post_norm = _RMSNorm(d_si)
        self.res_ffn = nn.Parameter(torch.full((d_si,), 0.2))
        self.out_norm = _RMSNorm(d_si)
        self.ip_bias_scale = nn.Parameter(torch.ones(1, n_heads, 1, 1))
        self.to_fov4 = nn.Linear(9, 4, bias=False)
        self.register_buffer(
            "_tri_9_float",
            torch.triu(torch.ones((9, 9), dtype=torch.float32), diagonal=1),
            persistent=False,
        )

    def forward(
        self,
        vtx_xyz_mm: torch.Tensor,     # (N_act, 9, 3) float32
        vtx_cov_mm2: torch.Tensor,    # (N_act, 9, 3, 3) float32
        vtx_flight_sig: torch.Tensor, # (N_act, 9) float32
        v_anchor_mm: torch.Tensor,    # (N_act, 3) float32
        subhit_emb: torch.Tensor,     # (N_cl, d_si)
        subhit_xyz_mm: torch.Tensor,  # (N_cl, 3) float32
        w_phys: torch.Tensor,         # (N_cl,) float32
        cl_ev: torch.Tensor,          # (N_cl,) int64
        n_act: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del n_act
        dev = vtx_xyz_mm.device
        dtype = subhit_emb.dtype
        n_act_s = v_anchor_mm.shape[0]

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            rel_v = vtx_xyz_mm.float() - v_anchor_mm.float().unsqueeze(1)
            sig_v = torch.sqrt(torch.diagonal(vtx_cov_mm2.float(), dim1=-2, dim2=-1).clamp_min(1e-6))
            g7 = torch.cat(
                [
                    rel_v / 50.0,
                    torch.log1p(sig_v * 100.0),
                    torch.log1p(vtx_flight_sig.float().clamp_min(0.0)).unsqueeze(-1),
                ],
                dim=-1,
            )  # (N_act, 9, 7)

        q0 = self.slot_emb.to(dtype).expand(n_act_s, -1, -1) + self.vtx_geom_proj(g7.to(dtype))
        n_cl = subhit_emb.shape[0]
        if n_cl == 0:
            vtx_tok = self.out_norm(q0)
            fov4 = self.to_fov4(vtx_tok.transpose(1, 2)).transpose(1, 2)
            return vtx_tok, fov4, torch.zeros((), dtype=torch.float32, device=dev)

        # Pack up to K_cap=256 highest-w_phys subhits per active event via sink column (ZERO nonzero, ZERO sync!)
        k_cap = self.subhit_cap
        counts = torch.zeros((n_act_s,), dtype=torch.int64, device=dev)
        counts.scatter_add_(0, cl_ev, torch.ones_like(cl_ev))
        starts = torch.cumsum(counts, dim=0) - counts
        w_phys_safe = torch.nan_to_num(w_phys.float(), nan=0.0, posinf=1.0, neginf=0.0).to(torch.float64).clamp(0.0, 1.0)
        key = cl_ev.to(torch.float64) * 1e4 + (1.0 - w_phys_safe) * 1e3
        order = torch.argsort(key, stable=True)
        ev_s = cl_ev[order]
        rank = torch.arange(n_cl, device=dev, dtype=torch.int64) - starts[ev_s]
        keep = (rank >= 0) & (rank < k_cap)
        dr_safe = torch.where(keep, rank, torch.full_like(rank, k_cap))
        flat_dst = (ev_s * (k_cap + 1) + dr_safe).clamp(0, n_act_s * (k_cap + 1) - 1)

        kv_emb_buf = torch.zeros((n_act_s * (k_cap + 1), self.d_si), dtype=dtype, device=dev)
        kv_xyz_buf = torch.zeros((n_act_s * (k_cap + 1), 3), dtype=torch.float32, device=dev)
        kv_val_buf = torch.zeros((n_act_s * (k_cap + 1),), dtype=torch.bool, device=dev)
        kv_emb_buf.index_copy_(0, flat_dst, subhit_emb[order])
        kv_xyz_buf.index_copy_(0, flat_dst, subhit_xyz_mm.float()[order])
        kv_val_buf.index_copy_(0, flat_dst, keep)

        kv_emb = kv_emb_buf.view(n_act_s, k_cap + 1, self.d_si)[:, :k_cap, :]
        kv_xyz = kv_xyz_buf.view(n_act_s, k_cap + 1, 3)[:, :k_cap, :]
        kv_val = kv_val_buf.view(n_act_s, k_cap + 1)[:, :k_cap]

        # Analytical 2D IP log-likelihood bias: -0.5 * log1p(d0_ij^2 / sigma_eff_ij^2)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            dxy = kv_xyz[:, None, :, :2] - vtx_xyz_mm.float()[:, :, None, :2]  # (N_act, 9, K, 2)
            dz = (kv_xyz[:, None, :, 2] - vtx_xyz_mm.float()[:, :, None, 2]).abs().clamp_min(1.0)
            d0_sq = (dxy * dxy).sum(dim=-1)
            sig_v_xy2 = (vtx_cov_mm2.float()[:, :, 0, 0] + vtx_cov_mm2.float()[:, :, 1, 1]).clamp_min(1e-5).unsqueeze(-1)
            sig_eff_sq = sig_v_xy2 + (0.015 * dz).pow(2) + 1e-4
            ip_ll = -0.5 * torch.log1p((d0_sq / sig_eff_sq).clamp(0.0, 1e4))  # (N_act, 9, K)

            any_v = kv_val.float().sum(dim=1, keepdim=True) > 0.5
            kv_safe = torch.cat([kv_val[:, :1] | (~any_v), kv_val[:, 1:]], dim=1)
            bias = ip_ll.unsqueeze(1) * self.ip_bias_scale.float()
            bias = torch.where(kv_safe[:, None, None, :], bias, torch.full_like(bias, -1e4))

        kvn = self.kv_norm(kv_emb)
        v = self.v_proj(kvn).view(n_act_s, k_cap, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_head_norm(self.q_proj(self.q_norm(q0)).view(n_act_s, 9, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
        k = self.k_head_norm(self.k_proj(kvn).view(n_act_s, k_cap, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
        a_out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(v.dtype))
        a_out = self.attn_post_norm(self.o_proj(a_out.transpose(1, 2).reshape(n_act_s, 9, self.d_si)))

        vtx_tok = q0 + self.res_attn.to(dtype) * a_out
        vtx_tok = vtx_tok + self.res_ffn.to(dtype) * self.ffn_post_norm(self.ffn(self.ffn_norm(vtx_tok)))
        vtx_tok = self.out_norm(vtx_tok)

        # Repulsive query regularizer: 0.02 * mean_{a < b} exp(-||q_a - q_b||^2 / 2)
        # Mask strictly via float multiply / 36.0 (ZERO aten.nonzero graph break or GPU->CPU sync!)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            qn = F.normalize(vtx_tok.float(), dim=-1, eps=1e-6)
            diff_sq = (qn[:, :, None, :] - qn[:, None, :, :]).pow(2).sum(dim=-1)
            rep_loss = 0.02 * (torch.exp(-0.5 * diff_sq) * self._tri_9_float).sum(dim=(-2, -1)).mean() / 36.0

        fov4 = self.to_fov4(vtx_tok.transpose(1, 2)).transpose(1, 2)  # (N_act, 4, d_si)
        return vtx_tok, fov4, rep_loss


# ---------------------------------------------------------------------------
# Path 2 Top-Level: Gen7VertexSiFrontend (Active has_vtx_si_obs events ONLY)
# ---------------------------------------------------------------------------


class _Gen7MaskFormerTrackHead(nn.Module):
    """Gen7.2 RC-2: Per-event seeded MaskFormer query cross-attention + `cl_trk_emb` prototype
    dot-product track-slot head (replaces collapsed static `Linear(128, 48)`!).

    Seeds `M_trk = 48` per-event queries from top-priority (earliest vertex plane + high `edep_mip`
    + high `w_phys`) PTv3 clusters strictly within each event, refines via 1 BF16 SDPA layer
    with QK-RMSNorm + Sandwich-RMSNorm + `res_scale=0.2`, and computes cosine-scaled prototype
    dot-product logits against `cl_trk_emb`. Zero host syncs, SymInt `n_act_s` clean!
    """

    def __init__(
        self,
        d_si: int = 128,
        n_trk_slots: int = 48,
        emb_dim: int = 32,
        n_heads: int = 4,
        kv_cap: int = 256,
        dropout: float = 0.08,
        clamp_logit_bias_floor: float | None = None,
        anchor_relative_seed_prio: bool = False,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.emb_dim = int(emb_dim)
        self.n_heads = n_heads if d_si % n_heads == 0 else 4
        self.head_dim = d_si // self.n_heads
        self.kv_cap = max(int(kv_cap), self.n_trk_slots)
        self._logit_bias_floor = float(clamp_logit_bias_floor) if clamp_logit_bias_floor is not None else None
        self.anchor_relative_seed_prio = bool(anchor_relative_seed_prio)
        self.register_buffer("_pix_z_15", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float32), persistent=False)

        self.seed_proj = nn.Sequential(_RMSNorm(d_si), nn.Linear(d_si, d_si), _RMSNorm(d_si))
        self.slot_pos_emb = nn.Parameter(torch.randn(1, self.n_trk_slots, d_si) * 0.02)
        self.q_norm = _RMSNorm(d_si)
        self.kv_norm = _RMSNorm(d_si)
        self.q_proj = nn.Linear(d_si, d_si, bias=False)
        self.k_proj = nn.Linear(d_si, d_si, bias=False)
        self.v_proj = nn.Linear(d_si, d_si, bias=False)
        self.q_head_norm = _RMSNorm(self.head_dim)
        self.k_head_norm = _RMSNorm(self.head_dim)
        self.o_proj = nn.Linear(d_si, d_si, bias=False)
        self.attn_post_norm = _RMSNorm(d_si)
        self.res_attn = nn.Parameter(torch.full((d_si,), 0.2))
        self.ffn_norm = _RMSNorm(d_si)
        self.ffn = _swiglu_mlp(d_si, mult=2, dropout=dropout)
        self.ffn_post_norm = _RMSNorm(d_si)
        self.res_ffn = nn.Parameter(torch.full((d_si,), 0.2))
        self.out_norm = _RMSNorm(d_si)

        self.q_to_emb = nn.Linear(d_si, self.emb_dim, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0), dtype=torch.float32))
        self.logit_bias = nn.Parameter(torch.tensor(-1.2, dtype=torch.float32))

    def forward(
        self,
        sub_emb: torch.Tensor,      # (N_cl, d_si)
        cl_trk_emb: torch.Tensor,   # (N_cl, 32) float32
        cl_pl: torch.Tensor,        # (N_cl,) int64
        edep_mip: torch.Tensor,     # (N_cl,) float32
        w_phys: torch.Tensor,       # (N_cl,) float32
        cl_ev: torch.Tensor,        # (N_cl,) int64 in [0, N_act)
        v_anchor_mm: torch.Tensor,  # (N_act, 3) float32
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n_act_s = v_anchor_mm.shape[0]
        n_cl = sub_emb.shape[0]
        dev = sub_emb.device
        dtype = sub_emb.dtype
        m_trk = self.n_trk_slots
        k_cap = self.kv_cap

        if n_cl == 0:
            q_zero = self.slot_pos_emb.to(dtype).expand(n_act_s, m_trk, self.d_si)
            return torch.empty((0, m_trk), dtype=torch.float32, device=dev), q_zero

        # Single sink-padded argsort packs BOTH top-K_kv (256) KV clusters AND top-M_trk (48) per-event seeds!
        counts = torch.zeros((n_act_s,), dtype=torch.int64, device=dev)
        counts.scatter_add_(0, cl_ev, torch.ones_like(cl_ev))
        starts = torch.cumsum(counts, dim=0) - counts

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            in_vtx = (cl_pl <= 11).float()
            pl_f = cl_pl.float().clamp(0.0, 14.0)
            if self.anchor_relative_seed_prio:
                # Gen7.5 Rung 2: Anchor-relative seed priority so Interm150 planes 6..11 outrank stray upstream hits
                anch_pl = (self._pix_z_15.view(1, 15) - v_anchor_mm[:, 2:3].float()).abs().argmin(dim=1)
                anch_pl_cl = anch_pl[cl_ev].float()
                dpl_anch = (pl_f - anch_pl_cl).abs()
                up_pen = F.relu(anch_pl_cl - pl_f) * 1.5
                pl_term = (28.0 - 2.0 * dpl_anch - up_pen).clamp_min(0.0)
            else:
                pl_term = (14.0 - pl_f) * 2.0
            seed_prio = torch.nan_to_num(
                in_vtx * 100.0
                + pl_term
                + torch.log1p(edep_mip.float().clamp_min(0.0))
                + w_phys.detach().float().clamp(0.0, 1.0) * 2.0,
                nan=0.0,
                posinf=499.0,
                neginf=0.0,
            ).clamp(0.0, 499.0)
            sort_key = cl_ev.to(torch.float64) * 1e4 + (500.0 - seed_prio.to(torch.float64))

        order = torch.argsort(sort_key, stable=True)
        ev_s = cl_ev[order]
        rank = torch.arange(n_cl, device=dev, dtype=torch.int64) - starts[ev_s]
        keep = (rank >= 0) & (rank < k_cap)
        dr_safe = torch.where(keep, rank, torch.full_like(rank, k_cap))
        flat_dst = (ev_s * (k_cap + 1) + dr_safe).clamp(0, n_act_s * (k_cap + 1) - 1)

        kv_emb_buf = torch.zeros((n_act_s * (k_cap + 1), self.d_si), dtype=dtype, device=dev)
        kv_val_buf = torch.zeros((n_act_s * (k_cap + 1),), dtype=torch.bool, device=dev)
        kv_emb_buf.index_copy_(0, flat_dst, sub_emb[order])
        kv_val_buf.index_copy_(0, flat_dst, keep)

        kv_emb = kv_emb_buf.view(n_act_s, k_cap + 1, self.d_si)[:, :k_cap, :]
        kv_val = kv_val_buf.view(n_act_s, k_cap + 1)[:, :k_cap]
        seed_emb = kv_emb[:, :m_trk, :]

        # Per-event cluster-seeded queries + small learned slot offset
        q_h = self.seed_proj(seed_emb) + self.slot_pos_emb.to(dtype)

        any_v = kv_val.float().sum(dim=1, keepdim=True) > 0.5
        kv_safe = torch.cat([kv_val[:, :1] | (~any_v), kv_val[:, 1:]], dim=1)
        attn_bias = torch.where(
            kv_safe,
            torch.zeros((), dtype=dtype, device=dev),
            torch.full((), -1e4, dtype=dtype, device=dev),
        ).view(n_act_s, 1, 1, k_cap)

        v = self.v_proj(self.kv_norm(kv_emb)).view(n_act_s, k_cap, self.n_heads, self.head_dim).transpose(1, 2)
        q = self.q_head_norm(self.q_proj(self.q_norm(q_h)).view(n_act_s, m_trk, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
        k = self.k_head_norm(self.k_proj(self.kv_norm(kv_emb)).view(n_act_s, k_cap, self.n_heads, self.head_dim)).to(v.dtype).transpose(1, 2)
        ao = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_bias.to(v.dtype))
        ao_d = self.attn_post_norm(self.o_proj(ao.transpose(1, 2).reshape(n_act_s, m_trk, self.d_si)))
        q_h = q_h + self.res_attn.to(dtype) * ao_d
        q_h = q_h + self.res_ffn.to(dtype) * self.ffn_post_norm(self.ffn(self.ffn_norm(q_h)))
        q_trk = self.out_norm(q_h)

        # Normalized cosine prototype dot-product against PTv3 cl_trk_emb in FP32
        # Evaluate `q_to_emb` outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        q_emb = self.q_to_emb(q_trk)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q_proto = F.normalize(q_emb.float(), dim=-1, eps=1e-6)                      # (N_act, M_trk, 32)
            c_proto = F.normalize(cl_trk_emb.float(), dim=-1, eps=1e-6)                 # (N_cl, 32)
            cos_sim = torch.einsum("nd,nmd->nm", c_proto, q_proto[cl_ev])               # (N_cl, M_trk)
            scale = torch.exp(self.logit_scale.float().clamp(0.0, math.log(25.0)))
            bias_eff = (
                self.logit_bias.float().clamp_min(self._logit_bias_floor)
                if self._logit_bias_floor is not None
                else self.logit_bias.float()
            )
            trk_mask_logits = cos_sim * scale + bias_eff

        return trk_mask_logits, q_trk


class Gen7VertexSiFrontend(nn.Module):
    """Gen7 Module B Path 2: Lean, high-precision native-pixel vertex silicon frontend
    running STRICTLY on compacted `has_vtx_si_obs` events (NO `RayShearedFovealDeepCore`!).
    """

    def __init__(
        self,
        d_si: int = 128,
        n_trk_slots: int = 48,
        n_ptv3_blocks: int = 3,
        min_scale_mm: float = 0.0025,
        dropout: float = 0.08,
        gen74_uncollapse_si_slots: bool = False,
        gen74_si_muon_d0_preshower: bool = False,
        gen741_siclean: bool = False,
        gen75_cmos_gate_irls_ndive: bool = False,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.min_scale_mm = float(min_scale_mm)
        self.gen74_uncollapse_si_slots = bool(gen74_uncollapse_si_slots)
        self.gen74_si_muon_d0_preshower = bool(gen74_si_muon_d0_preshower)
        self.gen741_siclean = bool(gen741_siclean)
        self.gen75_cmos_gate_irls_ndive = bool(gen75_cmos_gate_irls_ndive)
        self._use_gn2_aux = bool(self.gen74_uncollapse_si_slots or self.gen741_siclean)
        self._use_si_muon_d0_preshower = bool(self.gen74_si_muon_d0_preshower or self.gen741_siclean)

        self.register_buffer("_pix_z_15", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float32), persistent=False)
        self.register_buffer("_pix_x0_15", torch.tensor(_PIXEL_X0_15_NP, dtype=torch.float32), persistent=False)

        self.stamp_net = Gen7SmartPixStampNet(morph_dim=32)
        # Cluster input: 32 (morph_emb) + 12 (geom + raw morph) [+ 8 plane-density context if gen741_siclean]
        _ptv3_in_dim = 52 if self.gen741_siclean else 44
        self.ptv3 = Gen7PTv3Backbone(in_dim=_ptv3_in_dim, d_si=d_si, n_blocks=n_ptv3_blocks, window_size=64, dropout=dropout)

        # Cluster auxiliary heads (denoiser, SRD, origin, track embedding, kink surprise)
        self.w_phys_head = nn.Linear(d_si, 1)
        if self.gen741_siclean:
            # Gen7.4.1 G741-A: Exact step-0 non-collapse bias=+ln(12) plus dedicated plane-density residual MLP
            # (zero-init final layer preserves exact step-0 +ln(12) while avoiding 16:1 RMSNorm dilution by sub_emb!)
            nn.init.constant_(self.w_phys_head.bias, math.log(12.0))
            self.w_phys_dens_head = nn.Sequential(
                nn.Linear(8, 32),
                nn.SiLU(),
                nn.Linear(32, 1),
            )
            nn.init.zeros_(self.w_phys_dens_head[-1].weight)
            nn.init.zeros_(self.w_phys_dens_head[-1].bias)
        elif self.gen74_uncollapse_si_slots:
            nn.init.constant_(self.w_phys_head.bias, 1.0)
        self.srd_head = nn.Linear(d_si, 1)
        self.cl_origin_head = nn.Linear(d_si, 5)
        self.cl_trk_emb_head = nn.Linear(d_si, 32, bias=False)
        self.cl_kink_surprise_head = nn.Linear(d_si, 6)

        # Gen7.2 MaskFormer per-event seeded query cross-attention + prototype dot-product (M_trk = 48)
        self.trk_mask_head = _Gen7MaskFormerTrackHead(
            d_si=d_si,
            n_trk_slots=n_trk_slots,
            emb_dim=32,
            n_heads=4,
            kv_cap=256,
            dropout=dropout,
            clamp_logit_bias_floor=(-6.0 if self._use_gn2_aux else None),
            anchor_relative_seed_prio=self.gen75_cmos_gate_irls_ndive,
        )
        self.trk_slot_pre_norm = _RMSNorm(d_si)
        self.trk_slot_ffn = _swiglu_mlp(d_si, mult=2, dropout=dropout)
        self.trk_slot_res = nn.Parameter(torch.full((d_si,), 0.25))
        self.trk_slot_norm = _RMSNorm(d_si)
        self.trk_exist_head = nn.Linear(d_si, 1)
        if self.gen74_uncollapse_si_slots:
            # Legacy Gen7.4 GN2 5-way track-origin + prompt-muon auxiliary heads & residual fusion
            self.trk_origin_head = nn.Linear(d_si, 5)
            self.trk_is_mu_head = nn.Linear(d_si, 1)
            self.trk_gn2_res_proj = nn.Linear(6, d_si)
            nn.init.normal_(self.trk_gn2_res_proj.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.trk_gn2_res_proj.bias)
        elif self.gen741_siclean:
            # Gen7.4.1 G741-A: Strictly output-only ATLAS-GN2 auxiliary heads (NO trk_gn2_res_proj re-injection!)
            self.trk_origin_head = nn.Linear(d_si, 5)
            self.trk_is_mu_head = nn.Linear(d_si, 1)

        # Highland-MCS earliest-2-plane centered-FP32 analytical Billoir/NDIVE
        self.billoir_ndive = Gen7BilloirNDIVE(
            d_si=d_si,
            min_scale_mm=min_scale_mm,
            irls_axis_sv=self.gen75_cmos_gate_irls_ndive,
        )

        # 9-query repulsive native-subhit cross-attention (replaces FovealDeepCore)
        self.vtx_xattn = _Gen7RepulsiveVertexSubhitCrossAttn(
            d_si=d_si, n_heads=4, subhit_cap=256, dropout=dropout
        )

        # Global silicon PID [Shared || Unique] & Front30 unimodal aux classifier
        self.shared_proj = nn.Sequential(_RMSNorm(d_si * 2), nn.Linear(d_si * 2, d_si), _RMSNorm(d_si))
        self.unique_proj = nn.Sequential(_RMSNorm(d_si * 2), nn.Linear(d_si * 2, d_si), _RMSNorm(d_si))
        self.f30_aux_head = nn.Sequential(_RMSNorm(d_si * 2), nn.Linear(d_si * 2, 7))
        if self._use_si_muon_d0_preshower:
            self.muon_preshower_proj = nn.Sequential(
                _RMSNorm(18),
                nn.Linear(18, d_si),
                nn.SiLU(),
                nn.Linear(d_si, d_si),
                _RMSNorm(d_si),
            )
            self.muon_preshower_scale = nn.Parameter(torch.full((d_si,), 0.25))

    @classmethod
    def from_config(cls, cfg: Gen6Config) -> "Gen7VertexSiFrontend":
        n_blocks = 3 if int(cfg.d_si) <= 128 else 4
        return cls(
            d_si=int(cfg.d_si),
            n_trk_slots=int(cfg.n_trk_slots),
            n_ptv3_blocks=n_blocks,
            min_scale_mm=float(cfg.ndive_sigma_reg_min_mm),
            dropout=float(cfg.dropout),
            gen74_uncollapse_si_slots=bool(getattr(cfg, "gen74_uncollapse_si_slots", False)),
            gen74_si_muon_d0_preshower=bool(getattr(cfg, "gen74_si_muon_d0_preshower", False)),
            gen741_siclean=bool(getattr(cfg, "gen741_siclean", False)),
            gen75_cmos_gate_irls_ndive=bool(getattr(cfg, "gen75_cmos_gate_irls_ndive", False)),
        )

    def _fit_earliest_2plane_tracks_fp32(
        self,
        subhit_xyz: torch.Tensor,    # (N_cl, 3) float32
        subhit_cov: torch.Tensor,    # (N_cl, 2, 2) float32
        hit_to_trk: torch.Tensor,    # (N_cl, M_trk) float32 in [0, 1]
        cl_plane: torch.Tensor,      # (N_cl,) int64 in [0..14]
        cl_ev: torch.Tensor,         # (N_cl,) int64 in [0..N_act)
        v_anchor_mm: torch.Tensor,   # (N_act, 3) float32
        n_act: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Highland-MCS earliest-2-plane-weighted track state fit in centered FP32:
        `w_mcs(i, m) = hit_to_trk[i, m] * exp(-relu(p_i - p2) / 0.25)`!
        Rejects downstream 2.97 X0 tungsten shower scatter while retaining exact unit weight on (p1, p2).
        """
        m_trk = self.n_trk_slots
        dev = subhit_xyz.device
        n_cl = int(subhit_xyz.shape[0])

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ep_idx = cl_ev * 15 + cl_plane  # [0, N_act * 15)
            ep_exp = ep_idx.unsqueeze(-1).expand(n_cl, m_trk)
            w_h = hit_to_trk.float()

            pw = torch.zeros((n_act * 15, m_trk), dtype=torch.float32, device=dev)
            pw.scatter_add_(0, ep_exp, w_h)
            pw = pw.view(n_act, 15, m_trk)
            pw_max = torch.zeros((n_act * 15, m_trk), dtype=torch.float32, device=dev)
            pw_max.scatter_reduce_(0, ep_exp, w_h, reduce="amax", include_self=True)
            pw_max = pw_max.view(n_act, 15, m_trk)

            pl_ar = torch.arange(15, device=dev, dtype=torch.int64).view(1, 15, 1).expand(n_act, 15, m_trk)
            # Gen7.2b RC3: Softened peak/sum gate (>0.08 / >0.12) breaks Step-0 cold-start deadlock in BilloirNDIVE!
            pl_act = (pw_max > 0.08) & (pw > 0.12)
            p1 = torch.where(pl_act, pl_ar, torch.full_like(pl_ar, 15)).amin(dim=1)  # (N_act, M_trk)
            p2_raw = torch.where(
                pl_act & (pl_ar > p1.unsqueeze(1)),
                pl_ar,
                torch.full_like(pl_ar, 15),
            ).amin(dim=1)
            has_2pl = (p1 < 15) & (p2_raw < 15)
            p1_c = p1.clamp(0, 14)
            p2_c = torch.where(p2_raw < 15, p2_raw, (p1_c + 1).clamp_max(14))

            p1_cl = p1_c[cl_ev]     # (N_cl, M_trk)
            p2_cl = p2_c[cl_ev]     # (N_cl, M_trk)
            pl_cl = cl_plane.unsqueeze(-1)
            if self.gen75_cmos_gate_irls_ndive:
                # Gen7.5 Rung 2: Strict exact-(p1, p2) hits (0 p2+1 shower bleed!) + T=0.25 sharpened log-w_h softmax
                is_p1_b = pl_cl == p1_cl
                is_p2_b = pl_cl == p2_cl
                log_wh = 4.0 * torch.log(w_h.clamp_min(1e-4))
                s1 = torch.where(is_p1_b, log_wh, torch.full_like(log_wh, -1e4))
                s2 = torch.where(is_p2_b, log_wh, torch.full_like(log_wh, -1e4))
                with torch.no_grad():
                    ev_exp = cl_ev.unsqueeze(-1).expand_as(s1)
                    m1 = torch.full((n_act, m_trk), -1e4, dtype=torch.float32, device=dev)
                    m2 = torch.full((n_act, m_trk), -1e4, dtype=torch.float32, device=dev)
                    m1.scatter_reduce_(0, ev_exp, s1.detach(), reduce="amax", include_self=True)
                    m2.scatter_reduce_(0, ev_exp, s2.detach(), reduce="amax", include_self=True)
                w1 = torch.exp((s1 - m1[cl_ev]).clamp(-30.0, 0.0)) * is_p1_b.float()
                w2 = torch.exp((s2 - m2[cl_ev]).clamp(-30.0, 0.0)) * is_p2_b.float()
            else:
                # Highland-MCS weight decay strictly past p2: unit weight on p1, p2; <=0.018 on p2+1!
                w_mcs = w_h * torch.exp(-F.relu((pl_cl - p2_cl).float()) / 0.25)

                is_p1 = (pl_cl == p1_cl).float()
                is_p2_plus = (pl_cl > p1_cl).float()
                w1 = w_mcs * is_p1
                w2 = w_mcs * is_p2_plus

            # Centered coordinates relative to v_anchor_mm (incl. z!) for high-precision FP32 accumulation
            va_cl = v_anchor_mm.float()[cl_ev]
            dx_cl = (subhit_xyz.float()[:, 0] - va_cl[:, 0]).unsqueeze(-1)
            dy_cl = (subhit_xyz.float()[:, 1] - va_cl[:, 1]).unsqueeze(-1)
            dz_cl = (subhit_xyz.float()[:, 2] - va_cl[:, 2]).unsqueeze(-1)
            c00_cl = subhit_cov.float()[:, 0, 0].unsqueeze(-1)
            c11_cl = subhit_cov.float()[:, 1, 1].unsqueeze(-1)

            def _ev_sum(val: torch.Tensor) -> torch.Tensor:
                out = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
                out.index_add_(0, cl_ev, val)
                return out

            sw1 = _ev_sum(w1).clamp_min(1e-6)
            sw2 = _ev_sum(w2).clamp_min(1e-6)
            va_z = v_anchor_mm.float()[:, 2:3]
            x1_loc = _ev_sum(w1 * dx_cl) / sw1
            y1_loc = _ev_sum(w1 * dy_cl) / sw1
            z1_val = va_z + _ev_sum(w1 * dz_cl) / sw1
            x2_loc = _ev_sum(w2 * dx_cl) / sw2
            y2_loc = _ev_sum(w2 * dy_cl) / sw2
            z2_val = va_z + _ev_sum(w2 * dz_cl) / sw2

            # Fallback z1/z2 when plane is empty
            z1_def = self._pix_z_15[p1_c]
            z2_def = self._pix_z_15[p2_c]
            z1_eff = torch.where(has_2pl, z1_val, z1_def)
            z2_eff = torch.where(has_2pl, z2_val, z2_def)
            dz12 = (z2_eff - z1_eff).clamp_min(1.0)
            tx = ((x2_loc - x1_loc) / dz12).clamp(-0.6, 0.6) * has_2pl.float()
            ty = ((y2_loc - y1_loc) / dz12).clamp(-0.6, 0.6) * has_2pl.float()

            x1_abs = v_anchor_mm.float()[:, 0:1] + x1_loc
            y1_abs = v_anchor_mm.float()[:, 1:2] + y1_loc
            trk_state_0 = torch.stack([x1_abs, y1_abs, z1_eff, tx, ty], dim=-1)  # (N_act, M_trk, 5)

            # Per-track pixel covariance on plane 1 & plane 2
            sig1_x = (_ev_sum(w1 * c00_cl) / sw1).clamp(1e-6, 1.0)
            sig1_y = (_ev_sum(w1 * c11_cl) / sw1).clamp(1e-6, 1.0)
            sig2_x = (_ev_sum(w2 * c00_cl) / sw2).clamp(1e-6, 1.0)
            sig2_y = (_ev_sum(w2 * c11_cl) / sw2).clamp(1e-6, 1.0)
            z0_cov = torch.zeros_like(sig1_x)
            cov1 = torch.stack(
                [torch.stack([sig1_x, z0_cov], dim=-1), torch.stack([z0_cov, sig1_y], dim=-1)], dim=-2
            )
            cov2 = torch.stack(
                [torch.stack([sig2_x, z0_cov], dim=-1), torch.stack([z0_cov, sig2_y], dim=-1)], dim=-2
            )
            return trk_state_0, z2_eff, cov1, cov2, has_2pl

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        cal_coarse_axis: torch.Tensor,
        cal_front_bar_e: torch.Tensor | None = None,
        spec_out: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        if not self._use_si_muon_d0_preshower:
            del cal_front_bar_e, spec_out
            cal_front_bar_e = None
            spec_out = None
        cl_ptr = batch["batch_cl_ptr"]
        n_act = int(cl_ptr.shape[0]) - 1
        dev = cl_ptr.device
        dtype = cal_coarse_axis.dtype
        n_cl = int(batch["cl_plane"].shape[0])
        m_trk = self.n_trk_slots

        v_anchor_mm = batch["v_anchor_mm"].float() if "v_anchor_mm" in batch else cal_coarse_axis[:, :3].float()

        if n_act <= 0 or n_cl == 0:
            n_out = max(n_act, 0)
            empty_ret: dict[str, torch.Tensor] = {
                "w_phys": torch.empty((0,), dtype=torch.float32, device=dev),
                "clean_cl_mask": torch.empty((0,), dtype=torch.bool, device=dev),
                "srd_plane_logits": torch.empty((0,), dtype=torch.float32, device=dev),
                "subhit_xyz_mm": torch.empty((0, 3), dtype=torch.float32, device=dev),
                "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=torch.float32, device=dev),
                "subhit_is_2xmip_prob": torch.empty((0,), dtype=torch.float32, device=dev),
                "foveal_tokens": torch.zeros((n_out, 4, self.d_si), dtype=dtype, device=dev),
                "vtx_tokens": torch.zeros((n_out, 9, self.d_si), dtype=dtype, device=dev),
                "vtx_repulsion_loss": torch.zeros((), dtype=torch.float32, device=dev),
                "cl_kink_surprise": torch.empty((0, 6), dtype=torch.float32, device=dev),
                "cl_origin_logits": torch.empty((0, 5), dtype=torch.float32, device=dev),
                "cl_trk_emb": torch.empty((0, 32), dtype=torch.float32, device=dev),
                "trk_mask_logits": torch.empty((0, m_trk), dtype=torch.float32, device=dev),
                "hit_to_trk_sigmoid": torch.empty((0, m_trk), dtype=torch.float32, device=dev),
                "batch_sub_ptr": cl_ptr.to(dtype=torch.int64),
                "trk_exist_logits": torch.full((n_out, m_trk), -5.0, dtype=torch.float32, device=dev),
                "trk_feat": torch.zeros((n_out, m_trk, self.d_si), dtype=dtype, device=dev),
                "trk_state_0": torch.zeros((n_out, m_trk, 5), dtype=torch.float32, device=dev),
                "trk_logE_post": torch.zeros((n_out, m_trk, 2), dtype=torch.float32, device=dev),
                "trk_mask": torch.zeros((n_out, m_trk), dtype=torch.bool, device=dev),
                "trk_cov_xy_mm2": torch.full((n_out, m_trk, 2), 1e-4, dtype=torch.float32, device=dev),
                "trk_is_2xmip_prob": torch.zeros((n_out, m_trk), dtype=torch.float32, device=dev),
                "vtx_xyz_mm": torch.zeros((n_out, 9, 3), dtype=torch.float32, device=dev),
                "vtx_cov_mm2": torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3).expand(n_out, 9, 3, 3).clone(),
                "vtx_flight_sig": torch.zeros((n_out, 9), dtype=torch.float32, device=dev),
                "sv_slots_mm": torch.zeros((n_out, 5, 3), dtype=torch.float32, device=dev),
                "kink_slots_feat": torch.zeros((n_out, 3, 10), dtype=torch.float32, device=dev),
                "trk_ip_um": torch.zeros((n_out, m_trk), dtype=torch.float32, device=dev),
                "trk_ip_sig": torch.zeros((n_out, m_trk), dtype=torch.float32, device=dev),
                "ndive_pv_mm": v_anchor_mm[:n_out],
                "ndive_scale_pv_mm": torch.full((n_out, 3), 10.0, dtype=torch.float32, device=dev),
                "f30_si_logits7": torch.zeros((n_out, 7), dtype=torch.float32, device=dev),
                "z_si_s": torch.zeros((n_out, self.d_si), dtype=dtype, device=dev),
                "z_si_u": torch.zeros((n_out, self.d_si), dtype=dtype, device=dev),
            }
            if self._use_gn2_aux:
                empty_ret["w_phys_logits"] = torch.empty((0,), dtype=torch.float32, device=dev)
                empty_ret["trk_origin_logits"] = torch.zeros((n_out, m_trk, 5), dtype=torch.float32, device=dev)
                empty_ret["trk_is_mu_logit"] = torch.zeros((n_out, m_trk), dtype=torch.float32, device=dev)
                empty_ret["trk_signed_ip_sig"] = torch.zeros((n_out, m_trk), dtype=torch.float32, device=dev)
                if self.gen74_uncollapse_si_slots:
                    empty_ret["trk_gn2_probs"] = torch.zeros((n_out, m_trk, 6), dtype=torch.float32, device=dev)
            if self._use_si_muon_d0_preshower:
                empty_ret["si_muon_d0_feat"] = torch.zeros((n_out, 8), dtype=torch.float32, device=dev)
                empty_ret["si_preshower_feat"] = torch.zeros((n_out, 10), dtype=torch.float32, device=dev)
            return empty_ret

        cl_ev = _derive_ev_idx_from_ptr(cl_ptr.long(), n_cl)
        cl_pl = batch["cl_plane"].to(device=dev, dtype=torch.long).clamp(0, 14)
        morph = batch["cl_morph_feat"].to(device=dev, dtype=torch.float32)
        cl_raw_ptr = batch["cl_raw_ptr"] if "cl_raw_ptr" in batch else derive_cl_raw_ptr(morph)
        raw_sp = batch.get("raw_subpix_rcq", torch.empty((0, 3), dtype=torch.float32, device=dev))

        # 1. Multi-pixel-compacted StampNet (pre-cast uint16 col/row to float32 before StampNet!)
        stamp_out = self.stamp_net(
            cl_pl,
            batch["cl_peak_col"].to(device=dev, dtype=torch.float32),
            batch["cl_peak_row"].to(device=dev, dtype=torch.float32),
            morph,
            raw_sp,
            cl_raw_ptr,
            cl_ev,
            cal_coarse_axis,
        )
        sub_xyz = stamp_out["subhit_xyz_mm"]
        sub_cov = stamp_out["subhit_cov_xy_mm2"]
        sub_morph = stamp_out["subhit_morph_emb"]
        sub_p2x = stamp_out["subhit_is_2xmip_prob"]

        # 2. Serialized Z-order PTv3 backbone (W=64, head_dim=64, 0 KV dup, BF16 SDPA + 4x SwiGLU)
        va_cl = v_anchor_mm[cl_ev]
        rel = sub_xyz - va_cl
        geom12 = torch.stack(
            [
                rel[:, 0] / 100.0,
                rel[:, 1] / 100.0,
                rel[:, 2] / 500.0,
                self._pix_x0_15[cl_pl] / 160.0,
                morph[:, 0].clamp_max(16.0) / 8.0,
                morph[:, 1].clamp_max(16.0) / 8.0,
                morph[:, 2].clamp_max(5.0),
                morph[:, 3].clamp_max(5.0),
                morph[:, 5].clamp_max(20.0),
                torch.log1p(morph[:, 5].clamp_min(0.0)),
                morph[:, 6].clamp(0.0, 1.0),
                sub_p2x,
            ],
            dim=-1,
        )  # (N_cl, 12)
        density8: torch.Tensor | None = None
        if self.gen741_siclean:
            # Pure-observable per-event plane-density & shower-growth context (O(N) scatter_add_, zero sync!):
            # breaks PTv3 W=64 local horizon on 3200-cluster tungsten showers (single log1p(pl_cnt) alone=0.83 AUROC!)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                ep_idx = cl_ev * 15 + cl_pl                                      # (N_cl,) in [0, n_act*15)
                pl_cnt_grid = torch.zeros((n_act * 15,), dtype=torch.float32, device=dev)
                pl_cnt_grid.scatter_add_(0, ep_idx, torch.ones((n_cl,), dtype=torch.float32, device=dev))
                pl_cnt_2d = pl_cnt_grid.view(n_act, 15)                          # (n_act, 15)
                ev_cnt_1d = pl_cnt_2d.sum(dim=1).clamp_min(1.0)                  # (n_act,)
                pl_ids_15 = torch.arange(15, dtype=torch.float32, device=dev).view(1, 15)
                first_pl_ev = torch.where(
                    pl_cnt_2d > 0.5, pl_ids_15, torch.full_like(pl_cnt_2d, 14.0)
                ).amin(dim=1)                                                    # (n_act,)
                xyz_d = sub_xyz.detach().float()
                sx_grid = torch.zeros((n_act * 15,), dtype=torch.float32, device=dev)
                sy_grid = torch.zeros((n_act * 15,), dtype=torch.float32, device=dev)
                sx_grid.scatter_add_(0, ep_idx, xyz_d[:, 0])
                sy_grid.scatter_add_(0, ep_idx, xyz_d[:, 1])
                pl_cnt_safe = pl_cnt_grid.clamp_min(1.0)
                cx_ep = sx_grid / pl_cnt_safe
                cy_ep = sy_grid / pl_cnt_safe
                dx_pl = xyz_d[:, 0] - cx_ep[ep_idx]
                dy_pl = xyz_d[:, 1] - cy_ep[ep_idx]
                r_pl = torch.sqrt((dx_pl * dx_pl + dy_pl * dy_pl).clamp_min(0.0) + 1e-4)
                pl_prev_2d = F.pad(pl_cnt_2d[:, :-1], (1, 0), value=0.0)
                pl_next_2d = F.pad(pl_cnt_2d[:, 1:], (0, 1), value=0.0)
                pl_cnt_cl = pl_cnt_grid[ep_idx]
                ev_cnt_cl = ev_cnt_1d[cl_ev]
                dpl_cl = (cl_pl.float() - first_pl_ev[cl_ev]).clamp_min(0.0)
                density8 = torch.stack(
                    [
                        cl_pl.float() / 14.0,
                        dpl_cl / 14.0,
                        torch.log1p(pl_cnt_cl) / 8.0,
                        torch.log1p(ev_cnt_cl) / 9.0,
                        pl_cnt_cl / ev_cnt_cl,
                        torch.log1p(r_pl) / 4.0,
                        torch.log1p(pl_prev_2d.reshape(-1)[ep_idx]) / 8.0,
                        torch.log1p(pl_next_2d.reshape(-1)[ep_idx]) / 8.0,
                    ],
                    dim=-1,
                )  # (N_cl, 8) float32
            cl_in = torch.cat([sub_morph, geom12, density8], dim=-1).to(dtype)
        else:
            cl_in = torch.cat([sub_morph, geom12], dim=-1).to(dtype)
        sub_emb = self.ptv3(cl_in, sub_xyz, morph[:, 5], cl_ev, v_anchor_mm)

        w_phys_logits_out: torch.Tensor | None = None
        if self.gen741_siclean:
            # Gen7.4.1 G741-A: Bayes-calibrated w_phys (pos_weight=12.0 prior offset ln(12)):
            #   w_phys     = sigmoid(ell - ln(12)) -> calibrated p(x) (0.50 at step 0, 0.004 clutter, 0.80 vtx trk)
            #   w_phys_trk = sigmoid(ell).detach() -> 12x odds-boosted track weight (0.92 at step 0, 0.21>>0.08 at
            #                                         unseparated prior p=0.022 preventing step-50 collapse,
            #                                         0.046<0.08 on converged clutter p=0.004, 0.68..0.98 on vtx trk;
            #                                         detached so main l0_rnla/l1_vtx cannot hijack denoiser supervision!)
            assert density8 is not None
            _ln12 = math.log(12.0)
            w_phys_logits_out = (
                self.w_phys_head(sub_emb).squeeze(-1).float()
                + self.w_phys_dens_head(density8.to(dtype)).squeeze(-1).float()
            )
            w_phys = torch.sigmoid(w_phys_logits_out - _ln12)
            w_phys_trk_in = torch.sigmoid(w_phys_logits_out).detach()
            clean_cl_mask = w_phys > 0.10
        elif self.gen74_uncollapse_si_slots:
            w_phys_logits_out = self.w_phys_head(sub_emb).squeeze(-1).float() + 6.0 * (morph[:, 5].float() - 0.35)
            w_phys = torch.sigmoid(w_phys_logits_out)
            w_phys_trk_in = w_phys
            clean_cl_mask = w_phys > 0.25
        else:
            w_phys = torch.sigmoid(self.w_phys_head(sub_emb).squeeze(-1).float())
            w_phys_trk_in = w_phys
            clean_cl_mask = w_phys > 0.25
        srd_plane_logits = self.srd_head(sub_emb).squeeze(-1).float()
        cl_origin_logits = self.cl_origin_head(sub_emb).float()
        cl_trk_emb = self.cl_trk_emb_head(sub_emb).float()
        cl_kink_surprise = self.cl_kink_surprise_head(sub_emb).float()

        # 3. Gen7.2 MaskFormer per-event seeded track slots (M_trk = 48) + direct Hungarian supervision logits
        trk_mask_logits, q_trk = self.trk_mask_head(
            sub_emb, cl_trk_emb, cl_pl, morph[:, 5], w_phys_trk_in, cl_ev, v_anchor_mm
        )
        if self.gen741_siclean:
            hit_to_trk = torch.sigmoid(trk_mask_logits) * w_phys_trk_in.unsqueeze(-1)
        elif self.gen74_uncollapse_si_slots:
            w_phys_trk = torch.where(morph[:, 5].float() >= 0.45, w_phys.clamp_min(0.50), w_phys)
            hit_to_trk = torch.sigmoid(trk_mask_logits) * w_phys_trk.unsqueeze(-1)
        else:
            hit_to_trk = torch.sigmoid(trk_mask_logits) * w_phys.unsqueeze(-1)
        w_sum_ev = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
        w_sum_ev.index_add_(0, cl_ev, hit_to_trk)
        w_norm = hit_to_trk / w_sum_ev[cl_ev].clamp_min(1e-4)

        trk_pool_f = _segmented_slot_pool_bmm(sub_emb.float(), w_norm, cl_ev, cl_ptr.long(), n_act)
        trk_base = trk_pool_f.to(dtype) + 0.2 * q_trk.to(dtype)
        trk_feat = self.trk_slot_norm(
            trk_base + self.trk_slot_res.to(dtype) * self.trk_slot_ffn(self.trk_slot_pre_norm(trk_base))
        )
        trk_exist_logits = self.trk_exist_head(trk_feat).squeeze(-1).float()  # (N_act, M_trk)
        trk_origin_logits: torch.Tensor | None = None
        trk_is_mu_logit: torch.Tensor | None = None
        trk_gn2_probs: torch.Tensor | None = None
        if self.gen74_uncollapse_si_slots:
            trk_origin_logits = self.trk_origin_head(trk_feat).float()             # (N_act, M_trk, 5)
            trk_is_mu_logit = self.trk_is_mu_head(trk_feat).squeeze(-1).float()    # (N_act, M_trk)
            trk_gn2_probs = torch.cat(
                [F.softmax(trk_origin_logits, dim=-1), torch.sigmoid(trk_is_mu_logit).unsqueeze(-1)],
                dim=-1,
            )
            trk_feat = trk_feat + self.trk_gn2_res_proj(trk_gn2_probs.to(dtype))
        elif self.gen741_siclean:
            # Output-only ATLAS-GN2 auxiliary heads (ZERO re-injection into trk_feat!)
            trk_origin_logits = self.trk_origin_head(trk_feat).float()             # (N_act, M_trk, 5)
            trk_is_mu_logit = self.trk_is_mu_head(trk_feat).squeeze(-1).float()    # (N_act, M_trk)

        # 4. Highland-MCS earliest-2-plane-weighted track state fit + centered-FP32 Billoir/NDIVE
        trk_state_0, trk_z2, trk_cov1, trk_cov2, has_2pl = self._fit_earliest_2plane_tracks_fp32(
            sub_xyz, sub_cov, hit_to_trk, cl_pl, cl_ev, v_anchor_mm, n_act
        )
        trk_primary = has_2pl & (torch.sigmoid(trk_exist_logits) > 0.35) & (w_sum_ev > 0.25)
        has_any_primary = trk_primary.sum(dim=1, keepdim=True) > 0
        # Top-2 fallback ONLY when an active event has 0 primary tracks (honors Hungarian L_exist strictly!)
        fb_score = torch.where(has_2pl, trk_exist_logits, torch.full_like(trk_exist_logits, -1e4))
        _, top2_idx = torch.topk(fb_score, k=min(2, m_trk), dim=1, largest=True)
        fb_mask = torch.zeros_like(trk_primary)
        fb_mask.scatter_(1, top2_idx, True)
        fb_mask = fb_mask & has_2pl
        trk_mask = torch.where(has_any_primary, trk_primary, fb_mask)
        trk_feat = trk_feat * trk_mask.to(dtype).unsqueeze(-1)
        if trk_gn2_probs is not None:
            trk_gn2_probs = trk_gn2_probs * trk_mask.float().unsqueeze(-1)
        trk_cov_xy_mm2 = torch.stack([trk_cov1[..., 0, 0], trk_cov1[..., 1, 1]], dim=-1).clamp(1e-6, 1e4)

        # Disable autocast OUTSIDE compiled `billoir_ndive` so TorchInductor traces pure IEEE-FP32
        # with ZERO nested autocast context toggle (fixes PyTorch 2.7.1 sm_90 addmm dtype mismatch).
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if self._use_gn2_aux or self.gen75_cmos_gate_irls_ndive:
                ndive_out = self.billoir_ndive(
                    trk_feat.float(),
                    trk_state_0.float(),
                    trk_z2.float(),
                    trk_cov1.float(),
                    trk_cov2.float(),
                    trk_mask,
                    v_anchor_mm.float(),
                    cal_coarse_axis=cal_coarse_axis.float(),
                )
            else:
                ndive_out = self.billoir_ndive(
                    trk_feat.float(),
                    trk_state_0.float(),
                    trk_z2.float(),
                    trk_cov1.float(),
                    trk_cov2.float(),
                    trk_mask,
                    v_anchor_mm.float(),
                )

        # 5. 9-Query Repulsive Native-Subhit Cross-Attention (replaces FovealDeepCore)
        vtx_tokens, foveal_tokens, vtx_rep_loss = self.vtx_xattn(
            ndive_out["vtx_xyz_mm"],
            ndive_out["vtx_cov_mm2"],
            ndive_out["vtx_flight_sig"],
            v_anchor_mm,
            sub_emb,
            sub_xyz,
            w_phys,
            cl_ev,
        )

        # 6. Global PID [Shared || Unique] & Front30 unimodal aux classifier
        t_den = trk_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        trk_pool_g = ((trk_feat.float() * trk_mask.float().unsqueeze(-1)).sum(dim=1) / t_den).to(dtype)
        vtx_pool_g = vtx_tokens.mean(dim=1).to(dtype)
        g_cat = torch.cat([trk_pool_g, vtx_pool_g], dim=-1)
        z_si_s = self.shared_proj(g_cat)
        z_si_u = self.unique_proj(g_cat)

        si_muon_d0_feat: torch.Tensor | None = None
        si_preshower_feat: torch.Tensor | None = None
        if self._use_si_muon_d0_preshower:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                # (a) Anisotropic Magnet-0 Back-Projected d0_mu_PV (8D pure-observable feature)
                v_pv = torch.nan_to_num(ndive_out["vtx_xyz_mm"][:, 0, :].float(), nan=0.0, posinf=0.0, neginf=0.0)
                cov_pv = torch.nan_to_num(ndive_out["vtx_cov_mm2"][:, 0, :, :].float(), nan=1.0, posinf=2500.0, neginf=1.0)
                if spec_out is not None and "spec_xyz_mm" in spec_out and "spec_dir" in spec_out and "spec_qp" in spec_out:
                    s_xyz0 = spec_out["spec_xyz_mm"][:, 0, :].float()
                    s_dir0 = spec_out["spec_dir"][:, 0, :].float()
                    s_qp0 = spec_out["spec_qp"][:, 0].float().clamp(-0.5, 0.5)
                    s_m0 = spec_out["spec_mask"][:, 0].bool()
                    if "has_inbore_muon" in spec_out:
                        s_m0 = s_m0 & (spec_out["has_inbore_muon"].float() > 0.5)
                    has_mu_f = s_m0.float()
                    p_mu = (
                        spec_out["spec_p4_gev"][:, 0, 0].float().clamp(0.5, 2500.0)
                        if "spec_p4_gev" in spec_out
                        else (1.0 / s_qp0.abs().clamp_min(4e-4)).clamp(0.5, 2500.0)
                    ) * has_mu_f
                    uz0 = s_dir0[:, 2].clamp_min(1e-3)
                    tx0 = (s_dir0[:, 0] / uz0).clamp(-0.5, 0.5)
                    ty0 = (s_dir0[:, 1] / uz0).clamp(-0.5, 0.5)
                    dz_mu = v_pv[:, 2] - s_xyz0[:, 2]
                    dx_mu = (s_xyz0[:, 0] + tx0 * dz_mu) - v_pv[:, 0]
                    # Exact Magnet-0 (B_x = +0.57 T, z_M0 = -815.3 mm) bending in Y
                    dy_mu = (
                        s_xyz0[:, 1]
                        + ty0 * dz_mu
                        - float(MAGNET0_DTY_G7_GEV_RAD) * s_qp0 * (v_pv[:, 2] - (-815.3))
                    ) - v_pv[:, 1]
                    sig_mcs_sq = self.billoir_ndive.compute_muon_mcs_var_fp32(
                        v_pv[:, 2], p_mu.clamp_min(1.0), z_exit_mm=-1675.0
                    )
                    cov_xx = cov_pv[:, 0, 0].clamp(self.min_scale_mm ** 2, 2500.0)
                    cov_yy = cov_pv[:, 1, 1].clamp(self.min_scale_mm ** 2, 2500.0)
                    sig_x = torch.sqrt(
                        (0.58 ** 2) * (1.0 + 2.0 * (dz_mu / 2380.0).pow(2)) + sig_mcs_sq + cov_xx
                    ).clamp_min(1e-2)
                    sig_y = torch.sqrt(
                        (0.017 ** 2) * (1.0 + 6.5 * (dz_mu / 1190.0).pow(2)) + sig_mcs_sq + cov_yy
                    ).clamp_min(1e-2)
                    pull_x = (dx_mu / sig_x).clamp(-20.0, 20.0)
                    pull_y = (dy_mu / sig_y).clamp(-20.0, 20.0)
                    chi2_mu_pv = (pull_x.pow(2) + pull_y.pow(2)).clamp(0.0, 1e4)
                    si_muon_d0_feat = torch.stack(
                        [
                            has_mu_f,
                            torch.asinh(dx_mu / 1.0) * has_mu_f,
                            torch.asinh(dy_mu / 0.5) * has_mu_f,
                            pull_x * has_mu_f,
                            pull_y * has_mu_f,
                            torch.log1p(p_mu) * has_mu_f,
                            torch.sign(s_qp0) * has_mu_f,
                            torch.log1p(chi2_mu_pv) * has_mu_f,
                        ],
                        dim=-1,
                    )
                else:
                    si_muon_d0_feat = torch.zeros((n_act, 8), dtype=torch.float32, device=dev)

                # (b) 2.85 X0 Preshower Growth Ratios (10D pure-observable feature)
                r_anc = torch.hypot(sub_xyz[:, 0] - va_cl[:, 0], sub_xyz[:, 1] - va_cl[:, 1])
                in_ps_cl = (r_anc <= 15.0) & (morph[:, 5] >= 0.45) & (cl_pl < 6)
                flat_ep6 = cl_ev * 6 + cl_pl.clamp(0, 5)
                ps_n = torch.zeros((n_act * 6,), dtype=torch.float32, device=dev)
                ps_q = torch.zeros((n_act * 6,), dtype=torch.float32, device=dev)
                ps_n.scatter_add_(0, flat_ep6, in_ps_cl.float())
                ps_q.scatter_add_(0, flat_ep6, morph[:, 5].clamp(0.0, 50.0) * in_ps_cl.float())
                ps_n = ps_n.view(n_act, 6)
                ps_q = ps_q.view(n_act, 6)
                pl6 = torch.arange(6, device=dev, dtype=torch.long).unsqueeze(0).expand(n_act, 6)
                p1_raw = torch.where(ps_n > 0.5, pl6, torch.full_like(pl6, 6)).amin(dim=1)
                has_ps = (p1_raw < 6).float()
                p1 = p1_raw.clamp(0, 5)
                offs4 = torch.arange(4, device=dev, dtype=torch.long).unsqueeze(0)
                raw_idx4 = p1.unsqueeze(1) + offs4  # (N_act, 4)
                in_rng4 = (raw_idx4 <= 5).float()
                idx4 = raw_idx4.clamp_max(5)
                n4 = torch.gather(ps_n, 1, idx4)
                q4 = torch.gather(ps_q, 1, idx4)
                if cal_front_bar_e is not None and cal_front_bar_e.ndim >= 2:
                    st_e_f = cal_front_bar_e.float().clamp_min(0.0).sum(dim=-1) if cal_front_bar_e.ndim == 3 else cal_front_bar_e.float().clamp_min(0.0)
                    # Strictly slice Front30 stations 0..5 ONLY (NEVER index Station 12 at index 6!)
                    if int(st_e_f.shape[1]) >= 6:
                        st_e_f6 = st_e_f[:, :6]
                    else:
                        st_e_f6 = F.pad(st_e_f, (0, 6 - int(st_e_f.shape[1])))
                    e_p1 = torch.gather(st_e_f6, 1, p1.unsqueeze(1)).squeeze(1)
                    e_p2 = torch.gather(st_e_f6, 1, (p1 + 1).clamp_max(5).unsqueeze(1)).squeeze(1)
                else:
                    e_p1 = torch.zeros((n_act,), dtype=torch.float32, device=dev)
                    e_p2 = torch.zeros((n_act,), dtype=torch.float32, device=dev)
                ln_n0 = torch.log1p(n4[:, 0])
                ln_q0 = torch.log1p(q4[:, 0])
                has_p2 = (p1 < 5).float()
                si_preshower_feat = torch.stack(
                    [
                        ln_n0,
                        (torch.log1p(n4[:, 1]) - ln_n0) * in_rng4[:, 1],
                        (torch.log1p(n4[:, 2]) - ln_n0) * in_rng4[:, 2],
                        (torch.log1p(n4[:, 3]) - ln_n0) * in_rng4[:, 3],
                        ln_q0,
                        (torch.log1p(q4[:, 1]) - ln_q0) * in_rng4[:, 1],
                        (torch.log1p(q4[:, 2]) - ln_q0) * in_rng4[:, 2],
                        (torch.log1p(q4[:, 3]) - ln_q0) * in_rng4[:, 3],
                        torch.log1p(e_p1),
                        has_p2 * torch.log1p(e_p2 / (e_p1 + 1.0)),
                    ],
                    dim=-1,
                ) * has_ps.unsqueeze(-1)
                mp18 = torch.cat([si_muon_d0_feat, si_preshower_feat], dim=-1)
            z_si_u = z_si_u + self.muon_preshower_scale.to(dtype) * self.muon_preshower_proj(mp18.to(dtype))

        f30_si_logits7 = self.f30_aux_head(torch.cat([z_si_s, z_si_u], dim=-1)).float()

        si_ret: dict[str, torch.Tensor] = {
            "w_phys": w_phys,
            "clean_cl_mask": clean_cl_mask,
            "srd_plane_logits": srd_plane_logits,
            "subhit_xyz_mm": sub_xyz,
            "subhit_cov_xy_mm2": sub_cov,
            "subhit_is_2xmip_prob": sub_p2x,
            "foveal_tokens": foveal_tokens,
            "vtx_tokens": vtx_tokens,
            "vtx_repulsion_loss": vtx_rep_loss,
            "cl_kink_surprise": cl_kink_surprise,
            "cl_origin_logits": cl_origin_logits,
            "cl_trk_emb": cl_trk_emb,
            "trk_mask_logits": trk_mask_logits,
            "hit_to_trk_sigmoid": hit_to_trk,
            "batch_sub_ptr": cl_ptr.to(dtype=torch.int64),
            "trk_exist_logits": trk_exist_logits,
            "trk_feat": trk_feat,
            "trk_state_0": trk_state_0,
            "trk_logE_post": ndive_out["trk_logE_post"],
            "trk_mask": trk_mask,
            "trk_cov_xy_mm2": trk_cov_xy_mm2,
            "vtx_xyz_mm": ndive_out["vtx_xyz_mm"],
            "vtx_cov_mm2": ndive_out["vtx_cov_mm2"],
            "vtx_flight_sig": ndive_out["vtx_flight_sig"],
            "sv_slots_mm": ndive_out["sv_slots_mm"],
            "kink_slots_feat": ndive_out["kink_slots_feat"],
            "trk_ip_um": ndive_out["trk_ip_um"],
            "trk_ip_sig": ndive_out["trk_ip_sig"],
            "ndive_pv_mm": ndive_out["ndive_pv_mm"],
            "ndive_scale_pv_mm": ndive_out["ndive_scale_pv_mm"],
            "f30_si_logits7": f30_si_logits7,
            "z_si_s": z_si_s,
            "z_si_u": z_si_u,
        }
        if self._use_gn2_aux:
            assert w_phys_logits_out is not None
            assert trk_origin_logits is not None and trk_is_mu_logit is not None
            si_ret["w_phys_logits"] = w_phys_logits_out
            si_ret["trk_origin_logits"] = trk_origin_logits
            si_ret["trk_is_mu_logit"] = trk_is_mu_logit
            si_ret["trk_signed_ip_sig"] = ndive_out["trk_signed_ip_sig"]
            if self.gen74_uncollapse_si_slots:
                assert trk_gn2_probs is not None
                si_ret["trk_gn2_probs"] = trk_gn2_probs
        if self._use_si_muon_d0_preshower:
            assert si_muon_d0_feat is not None and si_preshower_feat is not None
            si_ret["si_muon_d0_feat"] = si_muon_d0_feat
            si_ret["si_preshower_feat"] = si_preshower_feat
        return si_ret


def compute_is_vtx_trk_mask(
    pix_dom_tid: torch.Tensor,
    pix_parent_tid: torch.Tensor,
    pix_origin: torch.Tensor,
    pix_dom_pdg: torch.Tensor,
) -> torch.Tensor:
    """Exact Gen7.4.1 `is_vtx_trk` genealogy mask (`~2.23%` prevalence on `r10`, strictly `train_meta` ONLY!):
    identifies prompt/primary/heavy-decay vertex tracks while rejecting tungsten shower & delta-ray clutter.
    """
    tid = pix_dom_tid.long()
    ptid = pix_parent_tid.long()
    ori = pix_origin.long()
    pdg_abs = pix_dom_pdg.long().abs()
    return (tid > 0) & (
        (ptid == 0)
        | (ori == 0)
        | (((ori == 1) | (ori == 2)) & ((pdg_abs != 11) | ((ptid >= 0) & (ptid <= 40))))
    )


# ---------------------------------------------------------------------------
# Training-Only Direct Hungarian Track-Slot Truth Supervision (strictly outside forward()!)
# ---------------------------------------------------------------------------


def compute_gen7_hungarian_track_slot_loss(
    trk_mask_logits: torch.Tensor,   # (N_cl_act, M_trk) float32
    trk_exist_logits: torch.Tensor,  # (B, M_trk) float32
    cl_plane_act: torch.Tensor,      # (N_cl_act,) uint8/int64
    cl_ptr_act: torch.Tensor,        # (N_act + 1,) int64
    pix_dom_tid_act: torch.Tensor,   # (N_cl_act,) int32/int64 (strictly from train_meta!)
    active_ev_idx: torch.Tensor,     # (N_act,) int64 mapping compacted events -> [0..B)
    *,
    max_true_tracks: int = 16,
    exist_pos_weight: float = 1.0,
    trk_origin_logits: torch.Tensor | None = None,  # (B, M_trk, 5) optional Gen7.4/7.4.1 GN2 5-way track-origin
    trk_is_mu_logit: torch.Tensor | None = None,    # (B, M_trk) optional Gen7.4/7.4.1 GN2 prompt-muon track logit
    pix_origin_act: torch.Tensor | None = None,     # (N_cl_act,) int64 in 0..4 (strictly from train_meta!)
    pix_dom_pdg_act: torch.Tensor | None = None,    # (N_cl_act,) int32/int64 PDG code (strictly from train_meta!)
    pix_parent_tid_act: torch.Tensor | None = None, # (N_cl_act,) int32/int64 parent trackID (strictly from train_meta!)
    filter_vtx_trk: bool = False,
) -> torch.Tensor:
    """Strictly `O(1)`-GPU-kernel vectorized Hungarian track-slot truth supervision (`L_mask` BCE+Dice
    + `L_exist` BCE + optional Gen7.4 GN2 track-origin/prompt-muon aux) masked strictly to active
    `has_vtx_si_obs` events (`train_meta` ONLY!).

    Computes all `N_act` detached `(M_trk, K_max)` BCE+Dice cost matrices in ONE batched GPU
    `index_add_` pass -> ONE D2H sync -> CPU `scipy.optimize.linear_sum_assignment` (w/ deterministic
    greedy fallback) -> ONE H2D transfer -> ONE vectorized BCE + Dice + existence (+ GN2) pass.
    Never called inside `forward()`.
    """
    dev = trk_exist_logits.device
    n_act = int(cl_ptr_act.shape[0]) - 1
    n_cl = int(trk_mask_logits.shape[0])
    m_trk = int(trk_exist_logits.shape[1])
    bsz = int(trk_exist_logits.shape[0])
    use_gn2_ori = (
        trk_origin_logits is not None
        and pix_origin_act is not None
        and int(pix_origin_act.shape[0]) == n_cl
        and int(trk_origin_logits.shape[0]) == bsz
        and int(trk_origin_logits.shape[1]) == m_trk
    )
    use_gn2_mu = (
        use_gn2_ori
        and trk_is_mu_logit is not None
        and pix_dom_pdg_act is not None
        and int(pix_dom_pdg_act.shape[0]) == n_cl
        and int(trk_is_mu_logit.shape[0]) == bsz
        and int(trk_is_mu_logit.shape[1]) == m_trk
    )
    def _zero_loss() -> torch.Tensor:
        z_acc = 0.0 * (trk_mask_logits.float().sum() + trk_exist_logits.float().sum())
        if trk_origin_logits is not None:
            z_acc = z_acc + 0.0 * trk_origin_logits.float().sum()
        if trk_is_mu_logit is not None:
            z_acc = z_acc + 0.0 * trk_is_mu_logit.float().sum()
        return z_acc

    if (
        n_act <= 0
        or n_cl == 0
        or m_trk <= 0
        or int(pix_dom_tid_act.shape[0]) != n_cl
        or int(cl_plane_act.shape[0]) != n_cl
        or int(active_ev_idx.shape[0]) != n_act
    ):
        return _zero_loss()

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        # Gen7.5 v4 S1: Keep truth filtering on source device (0 H2D-then-D2H when CPU!)
        src_dev = pix_dom_tid_act.device
        tid_eff_t = pix_dom_tid_act
        if (
            filter_vtx_trk
            and pix_parent_tid_act is not None
            and pix_origin_act is not None
            and pix_dom_pdg_act is not None
            and int(pix_parent_tid_act.shape[0]) == n_cl
            and int(pix_origin_act.shape[0]) == n_cl
            and int(pix_dom_pdg_act.shape[0]) == n_cl
        ):
            is_vtx_cl = compute_is_vtx_trk_mask(
                pix_dom_tid_act,
                pix_parent_tid_act if pix_parent_tid_act.device == src_dev else pix_parent_tid_act.to(src_dev),
                pix_origin_act if pix_origin_act.device == src_dev else pix_origin_act.to(src_dev),
                pix_dom_pdg_act if pix_dom_pdg_act.device == src_dev else pix_dom_pdg_act.to(src_dev),
            )
            tid_eff_t = torch.where(is_vtx_cl, pix_dom_tid_act, torch.zeros_like(pix_dom_tid_act))

        # Collapse 6 full-length int64 D2H transfers to 1 tiny packed D2H of tid_eff > 0 clusters ONLY
        ori_pos_cpu: np.ndarray | None = None
        pdg_pos_cpu: np.ndarray | None = None
        if src_dev.type == "cuda":
            pos_t = torch.nonzero(tid_eff_t > 0, as_tuple=False).squeeze(-1)
            n_pos = int(pos_t.shape[0])
            if n_pos == 0:
                return _zero_loss()
            ptr_src = cl_ptr_act.detach().to(device=src_dev, dtype=torch.int64)
            act_ev_src = active_ev_idx.detach().to(device=src_dev, dtype=torch.int64)
            pl_src = cl_plane_act.detach() if cl_plane_act.device == src_dev else cl_plane_act.detach().to(src_dev)
            pack_parts: list[torch.Tensor] = [
                ptr_src,
                act_ev_src,
                pos_t,
                tid_eff_t.detach().index_select(0, pos_t).to(torch.int64),
                pl_src.index_select(0, pos_t).to(torch.int64),
            ]
            if use_gn2_ori and pix_origin_act is not None:
                ori_src = (
                    pix_origin_act.detach() if pix_origin_act.device == src_dev else pix_origin_act.detach().to(src_dev)
                )
                pack_parts.append(ori_src.index_select(0, pos_t).to(torch.int64))
            if use_gn2_mu and pix_dom_pdg_act is not None:
                pdg_src = (
                    pix_dom_pdg_act.detach()
                    if pix_dom_pdg_act.device == src_dev
                    else pix_dom_pdg_act.detach().to(src_dev)
                )
                pack_parts.append(pdg_src.index_select(0, pos_t).to(torch.int64))
            packed_cpu = torch.cat(pack_parts, dim=0).cpu().numpy()
            ptr_len = int(ptr_src.shape[0])
            off = 0
            ptr_cpu = packed_cpu[off : off + ptr_len]
            off += ptr_len
            act_ev_cpu = packed_cpu[off : off + n_act]
            off += n_act
            pos_cpu = packed_cpu[off : off + n_pos]
            off += n_pos
            tid_pos_cpu = packed_cpu[off : off + n_pos]
            off += n_pos
            pl_pos_cpu = packed_cpu[off : off + n_pos]
            off += n_pos
            if use_gn2_ori and pix_origin_act is not None:
                ori_pos_cpu = packed_cpu[off : off + n_pos]
                off += n_pos
            if use_gn2_mu and pix_dom_pdg_act is not None:
                pdg_pos_cpu = packed_cpu[off : off + n_pos]
        else:
            tid_full_cpu = tid_eff_t.detach().to(torch.int64).numpy()
            pos_cpu = np.flatnonzero(tid_full_cpu > 0).astype(np.int64, copy=False)
            n_pos = int(pos_cpu.shape[0])
            if n_pos == 0:
                return _zero_loss()
            tid_pos_cpu = tid_full_cpu[pos_cpu]
            if cl_plane_act.device.type == "cpu":
                pl_pos_cpu = cl_plane_act.detach().to(torch.int64).numpy()[pos_cpu]
            else:
                pl_pos_cpu = (
                    cl_plane_act.detach()
                    .index_select(0, torch.from_numpy(pos_cpu).to(cl_plane_act.device))
                    .to(torch.int64)
                    .cpu()
                    .numpy()
                )
            if use_gn2_ori and pix_origin_act is not None:
                if pix_origin_act.device.type == "cpu":
                    ori_pos_cpu = pix_origin_act.detach().to(torch.int64).numpy()[pos_cpu]
                else:
                    ori_pos_cpu = (
                        pix_origin_act.detach()
                        .index_select(0, torch.from_numpy(pos_cpu).to(pix_origin_act.device))
                        .to(torch.int64)
                        .cpu()
                        .numpy()
                    )
            if use_gn2_mu and pix_dom_pdg_act is not None:
                if pix_dom_pdg_act.device.type == "cpu":
                    pdg_pos_cpu = pix_dom_pdg_act.detach().to(torch.int64).numpy()[pos_cpu]
                else:
                    pdg_pos_cpu = (
                        pix_dom_pdg_act.detach()
                        .index_select(0, torch.from_numpy(pos_cpu).to(pix_dom_pdg_act.device))
                        .to(torch.int64)
                        .cpu()
                        .numpy()
                    )
            if (
                cl_ptr_act.device.type == "cuda"
                and active_ev_idx.device.type == "cuda"
                and cl_ptr_act.device == active_ev_idx.device
            ):
                ptr_len = int(cl_ptr_act.shape[0])
                pa_cpu = torch.cat(
                    [cl_ptr_act.detach().to(torch.int64), active_ev_idx.detach().to(torch.int64)], dim=0
                ).cpu().numpy()
                ptr_cpu = pa_cpu[:ptr_len]
                act_ev_cpu = pa_cpu[ptr_len : ptr_len + n_act]
            else:
                ptr_cpu = cl_ptr_act.detach().to(torch.int64).cpu().numpy()
                act_ev_cpu = active_ev_idx.detach().to(torch.int64).cpu().numpy()

        is_std_ptr = (
            int(ptr_cpu[0]) == 0
            and int(ptr_cpu[-1]) == n_cl
            and bool(np.all(ptr_cpu[1:] >= ptr_cpu[:-1]))
        )

        # Assign each selected positive-tid cluster its local true-track column k in [0, k_max) on CPU
        ev_valid_flags = np.zeros(n_act, dtype=bool)
        ev_k_true = np.zeros(n_act, dtype=np.int64)
        ev_n_cl = np.ones(n_act, dtype=np.float32) if not is_std_ptr else None
        cl_ev_np = np.zeros(n_cl, dtype=np.int64) if not is_std_ptr else None
        cl_k_col_fb = np.full(n_cl, -1, dtype=np.int64) if not is_std_ptr else None
        sel_pos_parts: list[np.ndarray] = []
        sel_k_parts: list[np.ndarray] = []

        k_cap = max(1, int(max_true_tracks))
        trk_ori_by_ek: list[list[int]] = [[] for _ in range(n_act)] if use_gn2_ori else []
        trk_mu_by_ek: list[list[float]] = [[] for _ in range(n_act)] if use_gn2_mu else []
        k_max = 0
        for e in range(n_act):
            c0 = max(0, min(int(ptr_cpu[e]), n_cl))
            c1 = max(c0, min(int(ptr_cpu[e + 1]), n_cl))
            if cl_ev_np is not None and c1 > c0:
                cl_ev_np[c0:c1] = e
            if c1 - c0 < 2:
                continue
            p0 = int(np.searchsorted(pos_cpu, c0, side="left"))
            p1 = int(np.searchsorted(pos_cpu, c1, side="left"))
            if p1 - p0 < 2:
                continue
            t_e = tid_pos_cpu[p0:p1]
            pl_e = pl_pos_cpu[p0:p1]
            # Keep physical vertex-region tracks (tid > 0, >=2 clusters across >=2 distinct planes in 0..11)
            in_vtx = (pl_e >= 0) & (pl_e <= 11)
            if not np.any(in_vtx):
                continue
            t_v = t_e[in_vtx]
            p_v = pl_e[in_vtx]
            uniq_t, inv_t, cnt_t = np.unique(t_v, return_inverse=True, return_counts=True)
            pl_mask = np.zeros(uniq_t.shape[0], dtype=np.uint16)
            np.bitwise_or.at(pl_mask, inv_t, np.uint16(1) << p_v.astype(np.uint16))
            ok_u = np.flatnonzero((cnt_t >= 2) & ((pl_mask & (pl_mask - np.uint16(1))) != 0))
            if ok_u.size == 0:
                continue
            cand_tids = sorted(((int(cnt_t[u]), int(uniq_t[u])) for u in ok_u), reverse=True)[:k_cap]
            sel_arr = np.fromiter((ut for _, ut in cand_tids), dtype=np.int64, count=len(cand_tids))
            ke = int(sel_arr.shape[0])
            ev_valid_flags[e] = True
            ev_k_true[e] = ke
            if ev_n_cl is not None:
                ev_n_cl[e] = float(c1 - c0)
            if ke > k_max:
                k_max = ke

            # Vectorized mapping over ALL planes 0..14 of t_e -> k_i in [0, ke)
            ord_sel = np.argsort(sel_arr)
            sel_sorted = sel_arr[ord_sel]
            idx_s = np.searchsorted(sel_sorted, t_e)
            in_sel = (idx_s < ke) & (sel_sorted[np.minimum(idx_s, ke - 1)] == t_e)
            hit_loc = np.flatnonzero(in_sel)
            k_loc = ord_sel[idx_s[hit_loc]]
            hit_pos = pos_cpu[p0 + hit_loc]
            if cl_k_col_fb is not None:
                cl_k_col_fb[hit_pos] = k_loc
            else:
                sel_pos_parts.append(hit_pos)
                sel_k_parts.append(k_loc)

            if ori_pos_cpu is not None:
                o_sel = ori_pos_cpu[p0 + hit_loc]
                o_ok_m = (o_sel >= 0) & (o_sel < 5)
                ori_hist = np.zeros((ke, 5), dtype=np.int64)
                if np.any(o_ok_m):
                    np.add.at(ori_hist, (k_loc[o_ok_m], o_sel[o_ok_m]), 1)
                ori_tot = ori_hist.sum(axis=1)
                maj_arr = np.where(ori_tot > 0, ori_hist.argmax(axis=1), -1)
                trk_ori_by_ek[e] = maj_arr.tolist()
                if pdg_pos_cpu is not None:
                    p_raw = pdg_pos_cpu[p0 + hit_loc]
                    is_mu_hit = (p_raw == 13) | (p_raw == -13)
                    tot_cnt = np.bincount(k_loc, minlength=ke)
                    mu_cnt = (
                        np.bincount(k_loc[is_mu_hit], minlength=ke)
                        if np.any(is_mu_hit)
                        else np.zeros(ke, dtype=np.int64)
                    )
                    is_pmu_arr = np.where((maj_arr == 0) & (tot_cnt > 0) & (2 * mu_cnt >= tot_cnt), 1.0, 0.0)
                    trk_mu_by_ek[e] = is_pmu_arr.tolist()

        if k_max == 0:
            return _zero_loss()

        # Build cl_ev_t / ev_ncl_t on GPU when ptr is canonical CSR; single sparse H2D for (sel_pos, sel_k)
        if is_std_ptr:
            ptr_c_dev = cl_ptr_act.detach().to(device=dev, dtype=torch.int64)
            counts_dev = ptr_c_dev[1:] - ptr_c_dev[:-1]
            cl_ev_t = torch.repeat_interleave(
                torch.arange(n_act, device=dev, dtype=torch.int64), counts_dev, output_size=n_cl
            )
            ev_ncl_t = counts_dev.clamp_min(1).float()
            sel_pos_np = np.concatenate(sel_pos_parts) if sel_pos_parts else np.empty((0,), dtype=np.int64)
            sel_k_np = np.concatenate(sel_k_parts) if sel_k_parts else np.empty((0,), dtype=np.int64)
        else:
            assert cl_ev_np is not None and ev_n_cl is not None and cl_k_col_fb is not None
            cl_ev_t = torch.from_numpy(cl_ev_np).to(device=dev, dtype=torch.int64)
            ev_ncl_t = torch.from_numpy(ev_n_cl).to(device=dev, dtype=torch.float32).clamp_min(1.0)
            sel_pos_np = np.flatnonzero(cl_k_col_fb >= 0).astype(np.int64, copy=False)
            sel_k_np = cl_k_col_fb[sel_pos_np]

        n_sel = int(sel_pos_np.shape[0])
        sel_pk_t = torch.from_numpy(np.concatenate([sel_pos_np, sel_k_np])).to(device=dev, dtype=torch.int64)
        sel_pos_t = sel_pk_t[:n_sel]
        sel_k_t = sel_pk_t[n_sel:]
        cl_k_t = torch.full((n_cl,), -1, dtype=torch.int64, device=dev)
        if n_sel > 0:
            cl_k_t[sel_pos_t] = sel_k_t
        has_k = cl_k_t >= 0

        logits_f = trk_mask_logits.float()  # (N_cl, M_trk)
        probs_f = torch.sigmoid(logits_f)

        # Batched GPU cost matrix (N_act, M_trk, k_max) via sparse n_sel scatter (0 ek_sink contention!) -> ONE D2H sync!
        with torch.no_grad():
            p_det = probs_f.clamp(1e-5, 1.0 - 1e-5)
            log_1mp = torch.log(1.0 - p_det)

            sum_log1mp = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
            sum_p = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
            sum_log1mp.index_add_(0, cl_ev_t, log_1mp)
            sum_p.index_add_(0, cl_ev_t, p_det)

            n_ek = n_act * k_max
            sum_diff_ek = torch.zeros((n_ek, m_trk), dtype=torch.float32, device=dev)
            inter_ek = torch.zeros((n_ek, m_trk), dtype=torch.float32, device=dev)
            cnt_ek = torch.zeros((n_ek,), dtype=torch.float32, device=dev)
            if n_sel > 0:
                p_sel = p_det.index_select(0, sel_pos_t)
                diff_sel = torch.log(p_sel) - torch.log(1.0 - p_sel)
                ek_bin_sel = cl_ev_t.index_select(0, sel_pos_t) * k_max + sel_k_t
                sum_diff_ek.index_add_(0, ek_bin_sel, diff_sel)
                inter_ek.index_add_(0, ek_bin_sel, p_sel)
                cnt_ek.index_add_(0, ek_bin_sel, torch.ones((n_sel,), dtype=torch.float32, device=dev))

            sum_diff = sum_diff_ek.view(n_act, k_max, m_trk).transpose(1, 2)  # (N_act, M_trk, k_max)
            inter = inter_ek.view(n_act, k_max, m_trk).transpose(1, 2)
            m_sum = cnt_ek.view(n_act, 1, k_max)

            bce_cost = -(sum_log1mp.unsqueeze(-1) + sum_diff) / ev_ncl_t.view(n_act, 1, 1)
            denom = sum_p.unsqueeze(-1) + m_sum + 1.0
            dice_cost = 1.0 - (2.0 * inter + 1.0) / denom
            cost_all_cpu = (bce_cost + dice_cost).cpu().numpy()  # Single D2H sync for entire batch!

        # Tiny CPU Hungarian matching loop over (M_trk, k_e) matrices (zero GPU syncs)
        row_mat = np.zeros((n_act, k_max), dtype=np.int64)
        col_mat = np.zeros((n_act, k_max), dtype=np.int64)
        pair_valid = np.zeros((n_act, k_max), dtype=np.float32)
        y_exist_np = np.zeros((n_act, m_trk), dtype=np.float32)
        exist_ev_valid = np.zeros(n_act, dtype=np.float32)
        y_trk_ori_np = np.full((n_act, k_max), -1, dtype=np.int64) if use_gn2_ori else None
        y_trk_mu_np = np.zeros((n_act, k_max), dtype=np.float32) if use_gn2_mu else None
        trk_mu_val_np = np.zeros((n_act, k_max), dtype=np.float32) if use_gn2_mu else None

        for e in range(n_act):
            if not ev_valid_flags[e]:
                continue
            ke = int(ev_k_true[e])
            cost_e = cost_all_cpu[e, :, :ke]
            if not np.all(np.isfinite(cost_e)):
                ev_valid_flags[e] = False
                continue
            if _scipy_lsa is not None:
                r_ind, c_ind = _scipy_lsa(cost_e)
            else:
                row_list, col_list = [], []
                used_r: set[int] = set()
                for k_i in range(ke):
                    order_r = np.argsort(cost_e[:, k_i])
                    for r_i in order_r.tolist():
                        if r_i not in used_r:
                            used_r.add(r_i)
                            row_list.append(r_i)
                            col_list.append(k_i)
                            break
                r_ind = np.asarray(row_list, dtype=np.int64)
                c_ind = np.asarray(col_list, dtype=np.int64)
            km = int(len(r_ind))
            if km <= 0:
                ev_valid_flags[e] = False
                continue
            row_mat[e, :km] = r_ind
            col_mat[e, :km] = c_ind
            pair_valid[e, :km] = 1.0
            ev_b = int(act_ev_cpu[e])
            if 0 <= ev_b < bsz:
                y_exist_np[e, r_ind] = 1.0
                exist_ev_valid[e] = 1.0
                if y_trk_ori_np is not None:
                    ori_list_e = trk_ori_by_ek[e]
                    for m_i in range(km):
                        ci = int(c_ind[m_i])
                        if ci < len(ori_list_e):
                            y_trk_ori_np[e, m_i] = ori_list_e[ci]
                            if y_trk_mu_np is not None and trk_mu_val_np is not None and ori_list_e[ci] >= 0:
                                y_trk_mu_np[e, m_i] = trk_mu_by_ek[e][ci]
                                trk_mu_val_np[e, m_i] = 1.0

        if not np.any(ev_valid_flags):
            z_acc = 0.0 * (
                torch.nan_to_num(trk_mask_logits.float(), nan=0.0, posinf=0.0, neginf=0.0).sum()
                + torch.nan_to_num(trk_exist_logits.float(), nan=0.0, posinf=0.0, neginf=0.0).sum()
            )
            if trk_origin_logits is not None:
                z_acc = z_acc + 0.0 * torch.nan_to_num(trk_origin_logits.float(), nan=0.0, posinf=0.0, neginf=0.0).sum()
            if trk_is_mu_logit is not None:
                z_acc = z_acc + 0.0 * torch.nan_to_num(trk_is_mu_logit.float(), nan=0.0, posinf=0.0, neginf=0.0).sum()
            return z_acc

        # Packed post-LSA H2D transfers (1 int64 + 1 float32 instead of 6-9) -> ONE vectorized GPU loss pass!
        int_mats = [row_mat, col_mat]
        if use_gn2_ori and y_trk_ori_np is not None:
            int_mats.append(y_trk_ori_np)
        int_packed_t = torch.from_numpy(np.stack(int_mats, axis=0)).to(device=dev, dtype=torch.int64)
        row_t = int_packed_t[0]
        col_t = int_packed_t[1]
        y_ori_t = int_packed_t[2] if (use_gn2_ori and y_trk_ori_np is not None) else None

        f32_parts: list[np.ndarray] = [
            pair_valid.ravel(),
            y_exist_np.ravel(),
            ev_valid_flags.astype(np.float32, copy=False),
            exist_ev_valid.ravel(),
        ]
        f32_sizes = [n_act * k_max, n_act * m_trk, n_act, n_act]
        if use_gn2_mu and y_trk_mu_np is not None and trk_mu_val_np is not None:
            f32_parts.append(y_trk_mu_np.ravel())
            f32_parts.append(trk_mu_val_np.ravel())
            f32_sizes.extend([n_act * k_max, n_act * k_max])
        f32_packed_t = torch.from_numpy(np.concatenate(f32_parts)).to(device=dev, dtype=torch.float32)
        f32_splits = torch.split(f32_packed_t, f32_sizes)
        pv_t = f32_splits[0].view(n_act, k_max)
        y_exist_t = f32_splits[1].view(n_act, m_trk)
        ev_valid_t = f32_splits[2]
        ex_valid_t = f32_splits[3]
        y_mu_t = (
            f32_splits[4].view(n_act, k_max)
            if (use_gn2_mu and y_trk_mu_np is not None and trk_mu_val_np is not None)
            else None
        )
        mu_val_t = (
            f32_splits[5].view(n_act, k_max)
            if (use_gn2_mu and y_trk_mu_np is not None and trk_mu_val_np is not None)
            else None
        )

        r_cl = row_t[cl_ev_t]  # (N_cl, k_max)
        c_cl = col_t[cl_ev_t]  # (N_cl, k_max)
        pred_lg = torch.gather(logits_f, 1, r_cl)
        pred_pr = torch.gather(probs_f, 1, r_cl)
        # Exact target without extra (N_cl, k_max) scatter/gather: 1.0 iff cluster belongs to matched true track
        tgt_m = (has_k.unsqueeze(1) & (cl_k_t.unsqueeze(1) == c_cl)).float()

        bce_cl = F.binary_cross_entropy_with_logits(
            pred_lg,
            tgt_m,
            pos_weight=torch.tensor(8.0, device=dev, dtype=torch.float32),
            reduction="none",
        )  # (N_cl, k_max)
        bce_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
        bce_ev.index_add_(0, cl_ev_t, bce_cl)
        bce_ev = bce_ev / ev_ncl_t.unsqueeze(-1)

        inter_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
        p_sum_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
        t_sum_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
        inter_ev.index_add_(0, cl_ev_t, pred_pr * tgt_m)
        p_sum_ev.index_add_(0, cl_ev_t, pred_pr)
        t_sum_ev.index_add_(0, cl_ev_t, tgt_m)
        dice_ev = 1.0 - (2.0 * inter_ev + 1.0) / (p_sum_ev + t_sum_ev + 1.0)

        k_cnt = pv_t.sum(dim=1).clamp_min(1.0)
        l_bce_per_ev = (bce_ev * pv_t).sum(dim=1) / k_cnt
        l_dice_per_ev = (dice_ev * pv_t).sum(dim=1) / k_cnt
        l_mask = ((0.25 * l_bce_per_ev + 0.75 * l_dice_per_ev) * ev_valid_t).sum() / ev_valid_t.sum().clamp_min(1.0)

        l_gn2_aux = torch.zeros((), dtype=torch.float32, device=dev)
        if bsz > 0:
            act_ev_clamped = active_ev_idx.detach().to(device=dev, dtype=torch.int64).clamp(0, bsz - 1)
            ex_lg = trk_exist_logits[act_ev_clamped].float()  # (N_act, M_trk)
            if abs(float(exist_pos_weight) - 1.0) > 1e-6:
                ex_pw = torch.tensor(float(exist_pos_weight), device=dev, dtype=torch.float32)
                ex_bce_ev = F.binary_cross_entropy_with_logits(
                    ex_lg, y_exist_t, pos_weight=ex_pw, reduction="none"
                ).mean(dim=1)
            else:
                ex_bce_ev = F.binary_cross_entropy_with_logits(ex_lg, y_exist_t, reduction="none").mean(dim=1)
            has_ex = ex_valid_t.sum()
            l_exist = torch.where(
                has_ex > 0.5,
                (ex_bce_ev * ex_valid_t).sum() / has_ex.clamp_min(1.0),
                torch.zeros((), dtype=torch.float32, device=dev),
            )
            if use_gn2_ori and trk_origin_logits is not None and y_ori_t is not None:
                ori_act = trk_origin_logits[act_ev_clamped].float()  # (N_act, M_trk, 5)
                ori_matched = torch.gather(ori_act, 1, row_t.unsqueeze(-1).expand(-1, -1, 5))  # (N_act, k_max, 5)
                ori_m = ((pv_t > 0.5) & (y_ori_t >= 0) & (y_ori_t < 5) & (ex_valid_t.unsqueeze(-1) > 0.5)).float()
                ori_cnt = ori_m.sum()
                ce_ori = F.cross_entropy(
                    ori_matched.reshape(-1, 5), y_ori_t.clamp(0, 4).reshape(-1), reduction="none"
                ).view(n_act, k_max)
                l_trk_ori = torch.where(
                    ori_cnt > 0.5,
                    (ce_ori * ori_m).sum() / ori_cnt.clamp_min(1.0),
                    0.0 * ori_matched.sum(),
                )
                l_gn2_aux = l_gn2_aux + 0.30 * l_trk_ori
            if use_gn2_mu and trk_is_mu_logit is not None and y_mu_t is not None and mu_val_t is not None:
                mu_act = trk_is_mu_logit[act_ev_clamped].float()  # (N_act, M_trk)
                mu_matched = torch.gather(mu_act, 1, row_t)       # (N_act, k_max)
                mu_m = ((pv_t > 0.5) & (mu_val_t > 0.5) & (ex_valid_t.unsqueeze(-1) > 0.5)).float()
                mu_cnt = mu_m.sum()
                bce_mu = F.binary_cross_entropy_with_logits(mu_matched, y_mu_t, reduction="none")
                l_trk_mu = torch.where(
                    mu_cnt > 0.5,
                    (bce_mu * mu_m).sum() / mu_cnt.clamp_min(1.0),
                    0.0 * mu_matched.sum(),
                )
                l_gn2_aux = l_gn2_aux + 0.15 * l_trk_mu
        else:
            l_exist = torch.zeros((), dtype=torch.float32, device=dev)
        return l_mask + 0.5 * l_exist + l_gn2_aux
