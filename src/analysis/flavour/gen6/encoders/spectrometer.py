"""Clean smeared spectrometer encoder for Pinpoint-Gen6.

Implements `CleanSmearedSpectrometerEncoder`:
  - Consumes the canonical 10-feature `spec_feat_clean` layout (ZERO dead-zero columns,
    locked verbatim across `digitizer_and_stress.py`, `data_pipeline.py`, `calorimeter.py`,
    and `mcs_hgpf_uot.py`):
      `[0: has_trk, 1: n_inbore/16, 2: n_nonbore/16, 3: log1p(p)/8, 4: q_phys/p,
        5: ux_T0, 6: uy_T0, 7: uz_T0, 8: pmu_x/100, 9: pmu_y/100]`
    where `q_phys = -sign(s_y)` satisfies `Delta t_y = +0.299792458 * B_x * L * (q_phys/p)`
    for `B_x = +0.57 T`, and `(ux_T0, uy_T0, uz_T0)` is the exact Tracker-0 tangent
    `ty_T0 = (-3*y0 + 4*y1 - y2) / (2 * (z1 - z0))`.
  - Consumes up to 32 SCT-smeared (`sigma_x = 0.58 mm`, `sigma_y = 0.017 mm`),
    `0.1 mm`-deduplicated spectrometer hits (`spec_xy_mm`, `spec_station`, `spec_valid`).
  - Separates In-Bore (`r < 95.0 mm`, `B_x = +0.57 T`) from Non-Bore (`r > 100.0 mm`)
    relative to bore center `(0.0, -10.0) mm`.
  - Pure PyTorch, single-event i.i.d. (`RMSNorm`/`LayerNorm` only, ZERO `BatchNorm`),
    ZERO CPU-GPU `.item()`/`.any()`/`.nonzero()` syncs inside `forward()`.
"""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import (
    B_FIELD_TESLA,
    IN_BORE_R_MAX_MM,
    MAGNET_BORE_X_MM,
    MAGNET_BORE_Y_MM,
    NON_BORE_R_MIN_MM,
    SAGITTA_CONST_GEV_MM,
    TRACKER_SIGMA_X_MM,
    TRACKER_SIGMA_Y_MM,
    TRACKER_Z_MM,
    _analytic_pinpoint_g4_z_arrays,
)
from analysis.flavour.gen6.digitizer_and_stress import (
    MAGNET0_DTY_G7_GEV_RAD,
    SAGITTA_CONST_G7_GEV_MM,
    extract_top4_inbore_tracks_g7,
)


class _RMSNorm(nn.Module):
    """Single-event i.i.d. RMSNorm (no cross-sample statistics, zero BatchNorm)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * rms).to(orig_dtype) * self.weight


class CleanSmearedSpectrometerEncoder(nn.Module):
    """Clean 10-feature + 32-hit smeared FASER spectrometer encoder (`<= 8` tokens).

    Input tensors (all pure-observable, zero truth):
      - `spec_xy_mm`:      `(B, 32, 2)` float32 [mm] (`sigma_x=0.58`, `sigma_y=0.017 mm`, `0.1 mm` dedup)
      - `spec_station`:    `(B, 32)`    uint8/int64 `[0..2]`
      - `spec_valid`:      `(B, 32)`    bool
      - `spec_feat_clean`: `(B, 10)`    float32 canonical layout:
        `[has_trk, n_in/16, n_non/16, log1p(p)/8, q_phys/p, ux_T0, uy_T0, uz_T0, pmu_x/100, pmu_y/100]`

    Returns dict:
      - `spec_feat`:     `(B, n_spec_slots, d_out)` encoder track slot embeddings
      - `spec_xyz_mm`:   `(B, n_spec_slots, 3)` float32 [mm] at Tracker 0 (`z = 47.4 mm`)
      - `spec_dir`:      `(B, n_spec_slots, 3)` float32 unit Tracker-0 tangent direction
      - `spec_p4_gev`:   `(B, n_spec_slots, 4)` float32 `[E, px, py, pz]` [GeV]
      - `spec_qp`:       `(B, n_spec_slots)`    float32 physical signed `q_phys / p` [GeV^-1]
      - `spec_cov_xy`:   `(B, n_spec_slots, 2)` float32 `[sigma_x^2, sigma_y^2]` [mm^2]
      - `spec_cov_txty`: `(B, n_spec_slots, 2)` float32 `[sigma_tx^2, sigma_ty^2]` [rad^2]
      - `spec_mask`:     `(B, n_spec_slots)`    bool
      - `pmu_xyz_gev`:   `(B, 3)`               float32 leading 3D muon momentum [GeV]
      - `z_spec_s`:      `(B, d_out)`           shared PID subspace embedding
      - `z_spec_u`:      `(B, d_out)`           unique PID subspace embedding
    """

    def __init__(
        self,
        d_out: int = 192,
        n_spec_slots: int = 8,
        d_hidden: int = 128,
        n_heads: int = 4,
        dropout: float = 0.08,
        gen7_spec_mode: Literal["legacy_32", "stratified_96_multitrk"] = "legacy_32",
        gen741_calib_inbore: bool = False,
        gen741_scint3d: bool = False,
    ) -> None:
        super().__init__()
        self.d_out = int(d_out)
        self.n_spec_slots = int(n_spec_slots)
        self.d_hidden = int(d_hidden)
        self.gen7_spec_mode = str(gen7_spec_mode)
        self._is_g7 = self.gen7_spec_mode == "stratified_96_multitrk"
        self.gen741_calib_inbore = bool(gen741_calib_inbore)
        self.gen741_scint3d = bool(gen741_scint3d)

        self.register_buffer(
            "station_z_mm",
            torch.tensor(TRACKER_Z_MM, dtype=torch.float32),
            persistent=False,
        )
        if self._is_g7:
            # Scintillator bar centers (40 bars @ 10.5 mm pitch centered at (77.0, -12.0) mm)
            idx40 = torch.arange(40, dtype=torch.float32) + 0.5
            self.register_buffer("_bar_x_mm", (77.0 - 210.0) + idx40 * 10.5, persistent=False)
            self.register_buffer("_bar_y_mm", (-12.0 - 210.0) + idx40 * 10.5, persistent=False)
            _, st_z_54 = _analytic_pinpoint_g4_z_arrays()
            self.register_buffer(
                "_rear_st_z_mm",
                torch.tensor(st_z_54[48:54], dtype=torch.float32),
                persistent=False,
            )

        # Per-hit physical encoding (13 dims):
        # [x/100, (y+10)/100, r/100, cos_phi, sin_phi, z_norm, is_inbore, is_nonbore,
        #  st0, st1, st2, sigma_x_mm, sigma_y_mm]
        self.hit_proj = nn.Sequential(
            nn.Linear(13, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            _RMSNorm(d_hidden),
        )

        # Clean 10D summary + (4D legacy OR 14D Gen7 multi-track) + 4D 3D pmu summary
        feat_in_dim = 28 if self._is_g7 else 18
        self.feat_proj = nn.Sequential(
            nn.Linear(feat_in_dim, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            _RMSNorm(d_hidden),
        )

        # Self-attention over [summary_token, 32 spectrometer hits] (single-event i.i.d.)
        self.hit_norm1 = _RMSNorm(d_hidden)
        self.hit_attn = nn.MultiheadAttention(
            embed_dim=d_hidden,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.hit_norm2 = _RMSNorm(d_hidden)
        self.hit_ffn = nn.Sequential(
            nn.Linear(d_hidden, d_hidden * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden * 2, d_hidden),
        )

        # Cross-attention slot extractor -> <= 8 spectrometer track tokens
        self.slot_queries = nn.Parameter(
            torch.randn(1, self.n_spec_slots, d_hidden) * (1.0 / math.sqrt(d_hidden))
        )
        self.slot_q_norm = _RMSNorm(d_hidden)
        self.slot_k_norm = _RMSNorm(d_hidden)
        self.slot_xattn = nn.MultiheadAttention(
            embed_dim=d_hidden,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.slot_norm_out = _RMSNorm(d_hidden)
        self.slot_out_proj = nn.Sequential(
            nn.Linear(d_hidden, d_out),
            _RMSNorm(d_out),
            nn.SiLU(),
            nn.Linear(d_out, d_out),
            _RMSNorm(d_out),
        )

        # Slot physics parameter heads:
        # [dx_mm, dy_mm, tx, ty, log_p_gev, q_logit, exist_logit]
        self.slot_phys_head = nn.Linear(d_out, 7)
        nn.init.zeros_(self.slot_phys_head.bias)

        # PID [Shared || Unique] global spectrometer embeddings (Pre- and Post-RMSNorm)
        self.shared_proj = nn.Sequential(
            _RMSNorm(d_out + d_hidden),
            nn.Linear(d_out + d_hidden, d_out),
            _RMSNorm(d_out),
        )
        self.unique_proj = nn.Sequential(
            _RMSNorm(d_out + d_hidden),
            nn.Linear(d_out + d_hidden, d_out),
            _RMSNorm(d_out),
        )

    @staticmethod
    def extract_3d_muon_momentum_gev(
        spec_feat_clean: torch.Tensor,
        v_anchor_mm: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parse canonical 10D `spec_feat_clean` into 3D `(pmu_x, pmu_y, pmu_z)` [GeV],
        `has_mu`, and scalar `p_mu` [GeV] strictly in FP32.

        Canonical `spec_feat_clean` layout (from `digitizer_and_stress.recompute_spec_feat_clean_3d`):
          `[0: has_trk, 1: n_inbore/16, 2: n_nonbore/16, 3: log1p(p)/8, 4: q_phys/p,
            5: ux_T0, 6: uy_T0, 7: uz_T0, 8: pmu_x/100, 9: pmu_y/100]`.
        """
        del v_anchor_mm  # True 3D momentum is already reconstructed at Tracker 0 in spec_feat_clean
        with torch.amp.autocast(device_type=spec_feat_clean.device.type, enabled=False):
            sf = spec_feat_clean.float()
            has_trk = sf[:, 0] > 0.5
            p_mu = torch.expm1((sf[:, 3] * 8.0).clamp(0.0, 8.0)).clamp(0.0, 2400.0)
            has_mu = (has_trk & (p_mu > 0.5)).float()

            pmu_x = (sf[:, 8] * 100.0).clamp(-400.0, 400.0) * has_mu
            pmu_y = (sf[:, 9] * 100.0).clamp(-400.0, 400.0) * has_mu
            # Use uz_T0 if valid; otherwise recover pz from sqrt(max(p^2 - pT^2, 0))
            uz_raw = sf[:, 7]
            pz_from_uz = p_mu * uz_raw.clamp(0.0, 1.0)
            pz_fallback = torch.sqrt((p_mu * p_mu - pmu_x * pmu_x - pmu_y * pmu_y).clamp_min(0.0))
            pmu_z = torch.where(uz_raw > 0.1, pz_from_uz, pz_fallback) * has_mu

            pmu_xyz = torch.stack([pmu_x, pmu_y, pmu_z], dim=-1)
            return pmu_xyz, has_mu, p_mu * has_mu

    @staticmethod
    def _search_inbore_triplets_fp32(
        xy: torch.Tensor,         # (B, 32, 2) float32 [mm]
        st: torch.Tensor,         # (B, 32) int64 [0..2]
        valid: torch.Tensor,      # (B, 32) bool
    ) -> dict[str, torch.Tensor]:
        """Single shared vectorized 3-station in-bore triplet search (`dx < 5 mm`, `|sy| < 35 mm`,
        `K <= 16`) reused by BOTH `extract_multitrack_features_fp32` and `_extract_lead_track_from_hits`
        (eliminates duplicate `(B, 16, 16, 16)` search in `forward()` with bit-exact parity).
        """
        bsz, n_slots, _ = xy.shape
        dev = xy.device
        xy_f = xy.float()
        st_l = st.long().clamp(0, 2)
        val_b = valid.bool()
        r_bore = torch.sqrt(
            (xy_f[..., 0] - MAGNET_BORE_X_MM).pow(2)
            + (xy_f[..., 1] - MAGNET_BORE_Y_MM).pow(2)
            + 1e-8
        )
        in_bore = val_b & (r_bore < float(IN_BORE_R_MAX_MM))
        k_cap = min(n_slots, 16)
        big = torch.full_like(r_bore, 1e6)
        b_ar = torch.arange(bsz, device=dev).unsqueeze(1)

        st_xy: list[torch.Tensor] = []
        st_val: list[torch.Tensor] = []
        for s_id in (0, 1, 2):
            m_s = in_bore & (st_l == s_id)
            r_s = torch.where(m_s, r_bore, big)
            _, top_idx = torch.topk(r_s, k=k_cap, dim=1, largest=False)
            st_xy.append(xy_f[b_ar, top_idx])   # (B, K, 2)
            st_val.append(m_s[b_ar, top_idx])   # (B, K)

        xy0_k, xy1_k, xy2_k = st_xy[0], st_xy[1], st_xy[2]
        v0_k, v1_k, v2_k = st_val[0], st_val[1], st_val[2]

        z0, z1, z2 = TRACKER_Z_MM
        alpha = float((z1 - z0) / (z2 - z0))

        x0_g = xy0_k[:, :, None, None, 0]
        y0_g = xy0_k[:, :, None, None, 1]
        x1_g = xy1_k[:, None, :, None, 0]
        y1_g = xy1_k[:, None, :, None, 1]
        x2_g = xy2_k[:, None, None, :, 0]
        y2_g = xy2_k[:, None, None, :, 1]

        x1_pred = x0_g + alpha * (x2_g - x0_g)
        y1_pred = y0_g + alpha * (y2_g - y0_g)
        dx_mat = (x1_g - x1_pred).abs()
        sy_mat = y1_g - y1_pred

        trip_ok = (
            v0_k[:, :, None, None]
            & v1_k[:, None, :, None]
            & v2_k[:, None, None, :]
            & (dx_mat < 5.0)
            & (sy_mat.abs() < 35.0)
        )
        return {
            "in_bore": in_bore,
            "val_b": val_b,
            "xy0_k": xy0_k,
            "xy1_k": xy1_k,
            "xy2_k": xy2_k,
            "v0_k": v0_k,
            "dx_mat": dx_mat,
            "sy_mat": sy_mat,
            "trip_ok": trip_ok,
        }

    @staticmethod
    def _extract_lead_track_from_hits(
        xy: torch.Tensor,         # (B, 32, 2) float32 [mm]
        st: torch.Tensor,         # (B, 32) int64 [0..2]
        valid: torch.Tensor,      # (B, 32) bool
        *,
        _trip_cache: dict[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract leading in-bore station-0 `(x0, y0)` and exact 3-station Tracker-0 tangent
        `(tx_T0, ty_T0)` via collinear `(st0, st1, st2)` triplet search (`dx < 5 mm`, `|sy| < 35 mm`,
        `K <= 16`) matching `recompute_spec_feat_clean_3d` (zero host sync).
        """
        bsz, n_slots, _ = xy.shape
        dev = xy.device
        tc = _trip_cache if _trip_cache is not None else CleanSmearedSpectrometerEncoder._search_inbore_triplets_fp32(xy, st, valid)
        xy0_k, xy1_k, xy2_k = tc["xy0_k"], tc["xy1_k"], tc["xy2_k"]
        v0_k = tc["v0_k"]
        dx_mat = tc["dx_mat"]
        trip_ok = tc["trip_ok"]
        k_cap = int(xy0_k.shape[1])
        z0, z1, z2 = TRACKER_Z_MM

        score = torch.where(trip_ok, dx_mat, torch.full_like(dx_mat, 1e6))
        best_flat = score.reshape(bsz, -1).argmin(dim=1)
        has_3st = trip_ok.reshape(bsz, -1).sum(dim=1) > 0

        i0 = torch.div(best_flat, k_cap * k_cap, rounding_mode="floor")
        rem = best_flat % (k_cap * k_cap)
        i1 = torch.div(rem, k_cap, rounding_mode="floor")
        i2 = rem % k_cap

        b_idx = torch.arange(bsz, device=dev)
        xy0_trip = xy0_k[b_idx, i0]
        xy1_trip = xy1_k[b_idx, i1]
        xy2_trip = xy2_k[b_idx, i2]

        xy0 = torch.where(has_3st.unsqueeze(-1), xy0_trip, xy0_k[:, 0])
        has_st0 = has_3st | v0_k[:, 0]

        tx_t0 = ((xy2_trip[:, 0] - xy0_trip[:, 0]) / float(z2 - z0)).clamp(-0.5, 0.5)
        # Exact 2nd-order Lagrange derivative at Tracker 0 (removes Magnet-1 chord-slope bias!)
        ty_t0 = ((-3.0 * xy0_trip[:, 1] + 4.0 * xy1_trip[:, 1] - xy2_trip[:, 1]) / (2.0 * float(z1 - z0))).clamp(-0.5, 0.5)
        return xy0[:, 0], xy0[:, 1], tx_t0, ty_t0, has_st0, has_3st

    @staticmethod
    def extract_multitrack_features_fp32(
        xy: torch.Tensor,         # (B, 32, 2) float32 [mm]
        st: torch.Tensor,         # (B, 32) int64 [0..2]
        valid: torch.Tensor,      # (B, 32) bool
        *,
        _trip_cache: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Restore the 4 pure-observable SCT-smeared multi-track spectrometer features in FP32:
          [0] log1p(n_inbore_tracks): collinear (st0, st1, st2) tracks inside bore (r < 98 mm)
          [1] has_os_dimuon: 1.0 if >= 2 collinear tracks with opposite sagitta signs (s_y_i * s_y_j < 0)
          [2] log1p(dimuon_p_sum_gev): sum of |p| of top-2 collinear tracks (clamped [0.5, 2400] GeV)
          [3] inbore_hit_frac: fraction of valid spectrometer hits inside bore (r < 95 mm)

        Exact Lorentz B_x = +0.57 T sign `q_phys = -sign(s_y)`. Zero host sync, single-event i.i.d.
        """
        dev = xy.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            tc = _trip_cache if _trip_cache is not None else CleanSmearedSpectrometerEncoder._search_inbore_triplets_fp32(xy, st, valid)
            in_bore = tc["in_bore"]
            val_b = tc["val_b"]
            dx_mat = tc["dx_mat"]
            sy_mat = tc["sy_mat"]
            trip_ok = tc["trip_ok"]
            bsz = int(xy.shape[0])
            k_cap = int(tc["xy0_k"].shape[1])

            n_valid_tot = val_b.float().sum(dim=1)
            inbore_hit_frac = torch.where(
                n_valid_tot > 0.5,
                in_bore.float().sum(dim=1) / n_valid_tot.clamp_min(1.0),
                torch.zeros_like(n_valid_tot),
            )
            # Exact Pinpoint_G4 piecewise two-magnet sagitta constant (100.8202 GeV*mm,
            # matching Magnet 1 [137.4, 1137.4] + Magnet 2 [1337.4, 2337.4] & digitizer_and_stress.py:243)
            p_const_gev_mm = float(SAGITTA_CONST_GEV_MM)

            score_i0 = torch.where(trip_ok, dx_mat, torch.full_like(dx_mat, 1e6)).reshape(bsz, k_cap, k_cap * k_cap)
            best_dx, best_12 = score_i0.min(dim=-1)  # (B, K)
            has_trk_i0 = trip_ok.reshape(bsz, k_cap, k_cap * k_cap).sum(dim=-1) > 0  # (B, K)
            best_i1 = torch.div(best_12, k_cap, rounding_mode="floor")
            best_i2 = best_12 % k_cap
            sy_best = torch.gather(
                sy_mat.reshape(bsz, k_cap, k_cap * k_cap), 2, best_12.unsqueeze(-1)
            ).squeeze(-1)  # (B, K)

            # Deduplicate shared st1/st2 hits in ascending dx_best quality order (vectorized, zero sync)
            sort_key = torch.where(has_trk_i0, best_dx, torch.full_like(best_dx, 1e6))
            ord_idx = torch.argsort(sort_key, dim=1, stable=True)  # (B, K)
            i1_s = torch.gather(best_i1, 1, ord_idx)
            i2_s = torch.gather(best_i2, 1, ord_idx)
            sy_s = torch.gather(sy_best, 1, ord_idx)
            ok_s = torch.gather(has_trk_i0, 1, ord_idx)

            # Greedy dedup in ascending dx_best quality order tracking ONLY accepted st1/st2 hits
            # via 1D int32 bitmasks (eliminates 2D fancy indexing; exact bit-for-bit greedy tie-breaking!)
            if k_cap > 0:
                bit1 = torch.ones_like(i1_s, dtype=torch.int32) << i1_s.to(torch.int32)
                bit2 = torch.ones_like(i2_s, dtype=torch.int32) << i2_s.to(torch.int32)
                used1 = torch.zeros((bsz,), dtype=torch.int32, device=dev)
                used2 = torch.zeros((bsz,), dtype=torch.int32, device=dev)
                acc_list: list[torch.Tensor] = []
                for t in range(k_cap):
                    b1_t = bit1[:, t]
                    b2_t = bit2[:, t]
                    can_acc = ok_s[:, t] & ((used1 & b1_t) == 0) & ((used2 & b2_t) == 0)
                    acc_list.append(can_acc)
                    used1 = torch.where(can_acc, used1 | b1_t, used1)
                    used2 = torch.where(can_acc, used2 | b2_t, used2)
                unique_trk = torch.stack(acc_list, dim=1)  # (B, K)
            else:
                unique_trk = ok_s

            n_inbore_tracks = unique_trk.float().sum(dim=1)
            os_pair = (
                (sy_s[:, :, None] * sy_s[:, None, :] < 0.0)
                & unique_trk[:, :, None]
                & unique_trk[:, None, :]
            )
            has_os_dimuon = (os_pair.float().sum(dim=(1, 2)) > 0.5).float()

            p_trk_gev = (p_const_gev_mm / sy_s.abs().clamp_min(0.042)).clamp(0.5, 2400.0) * unique_trk.float()
            top2_p_sum = torch.topk(p_trk_gev, k=min(2, k_cap), dim=1, largest=True).values.sum(dim=1)

            return torch.stack(
                [
                    torch.log1p(n_inbore_tracks),
                    has_os_dimuon,
                    torch.log1p(top2_p_sum),
                    inbore_hit_frac,
                ],
                dim=-1,
            )  # (B, 4) float32

    def _compute_g7_multitrk_feat_14(
        self,
        tr: dict[str, torch.Tensor],
        scint_pe_grid: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Compute Gen7 Module C explicit 14D multi-track + muCC_charm + punch-through veto vector:
        `[log1p(p1)/8, q1/p1, ux1, uy1, has_trk2, log1p(p2)/8, q2/p2, is_OS_dimuon, is_SS_dimuon,
          log1p(m_mumu_proxy), p2/max(p1,1), log1p(n_inbore_trks), rear_st48_53_bar_cnt/300,
          rear_st48_53_pe_iso_ratio]`.
        When `gen741_calib_inbore=True`, also returns `spec_rear_corridor_feat (B, 4)` using exact
        Magnet-0 back-projection with tight `|bar - extrap| < 30 mm` corridor at stations `48..53`.
        """
        dev = tr["trk_p_gev"].device
        bsz = int(tr["trk_p_gev"].shape[0])
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            v1 = tr["trk_valid"][:, 0]
            v2 = tr["trk_valid"][:, 1]
            p1 = tr["trk_p_gev"][:, 0]
            p2 = tr["trk_p_gev"][:, 1]
            qp1 = tr["trk_qp"][:, 0]
            qp2 = tr["trk_qp"][:, 1]
            u1 = tr["trk_dir"][:, 0]
            u2 = tr["trk_dir"][:, 1]
            q1 = tr["trk_q"][:, 0]
            q2 = tr["trk_q"][:, 1]
            n_trks = tr["n_inbore_trks"]

            both12 = v1 & v2
            is_os = (both12 & ((q1 * q2) < 0.0)).float()
            is_ss = (both12 & ((q1 * q2) > 0.0)).float()
            du_sq = (u1 - u2).pow(2).sum(dim=-1)
            m_mu = 0.1056583755
            m_mumu = torch.sqrt((p1 * p2 * du_sq + 4.0 * m_mu * m_mu).clamp_min(0.0)) * both12.float()
            p_ratio = (p2 / p1.clamp_min(1.0)).clamp(0.0, 2.0) * both12.float()

            rear_corr_4: torch.Tensor | None = None
            if scint_pe_grid is not None:
                rear_pe = scint_pe_grid[:, :, 48:54, :].float().clamp_min(0.0)  # (B, 2, 6, 40)
                rear_bar_cnt = (rear_pe > 15.0).float().sum(dim=(1, 2, 3))
                # Exact Lorentz M0 back-projection from Tracker 0 (z=+47.4 mm) to each rear station z_s in st 48..53:
                # F = q(v x B) = +q v_z B_x y_hat (B_x = +0.57 T, z_M0 = -815.3 mm, L_0 = 1500 mm)
                # => y(z_s) = y_T0 + ty_T0 * (z_s - z_T0) + MAGNET0_DTY_G7_GEV_RAD * (-815.3 - z_s) * (q/p)
                xy0_1 = tr["trk_xy0"][:, 0]       # (B, 2)
                txty_1 = tr["trk_txty"][:, 0]     # (B, 2)
                z_s = self._rear_st_z_mm.to(device=dev, dtype=torch.float32).view(1, 6)
                dz_s = z_s - float(TRACKER_Z_MM[0])
                x_extrap = xy0_1[:, 0:1] + txty_1[:, 0:1] * dz_s                                       # (B, 6)
                y_extrap = (
                    xy0_1[:, 1:2]
                    + txty_1[:, 1:2] * dz_s
                    + float(MAGNET0_DTY_G7_GEV_RAD) * (-815.3 - z_s) * qp1.unsqueeze(1)
                )  # (B, 6)

                dx_bar = (self._bar_x_mm.view(1, 1, 40) - x_extrap.unsqueeze(-1)).abs()
                dy_bar = (self._bar_y_mm.view(1, 1, 40) - y_extrap.unsqueeze(-1)).abs()
                near_x = dx_bar < 50.0
                near_y = dy_bar < 50.0
                pe_iso_x = (rear_pe[:, 0] * near_x.float()).sum(dim=(1, 2))
                pe_iso_y = (rear_pe[:, 1] * near_y.float()).sum(dim=(1, 2))
                pe_tot = rear_pe.sum(dim=(1, 2, 3))
                pe_iso_ratio = torch.where(
                    v1 & (pe_tot > 1.0),
                    ((pe_iso_x + pe_iso_y) / pe_tot.clamp_min(1.0)).clamp(0.0, 1.0),
                    torch.zeros_like(pe_tot),
                )
                if self.gen741_calib_inbore:
                    tight_x = dx_bar < 30.0
                    tight_y = dy_bar < 30.0
                    pe_tight_st = (rear_pe[:, 0] * tight_x.float()).sum(dim=-1) + (
                        rear_pe[:, 1] * tight_y.float()
                    ).sum(dim=-1)  # (B, 6)
                    pe_tight_tot = pe_tight_st.sum(dim=1)
                    pe_out_tot = (pe_tot - pe_tight_tot).clamp_min(0.0)
                    n_rear_mip_st = ((pe_tight_st >= 120.0) & (pe_tight_st <= 2400.0)).float().sum(dim=1)
                    mean_pe_tight = pe_tight_st.mean(dim=1)
                    iso_30 = torch.where(
                        pe_tot > 1.0,
                        (pe_tight_tot / pe_tot.clamp_min(1.0)).clamp(0.0, 1.0),
                        torch.zeros_like(pe_tot),
                    )
                    rear_corr_4 = torch.stack(
                        [
                            n_rear_mip_st / 6.0,
                            torch.log1p(mean_pe_tight) / 10.0,
                            torch.log1p(pe_out_tot) / 12.0,
                            iso_30,
                        ],
                        dim=-1,
                    ) * v1.float().unsqueeze(-1)
            else:
                rear_bar_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                pe_iso_ratio = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                if self.gen741_calib_inbore:
                    rear_corr_4 = torch.zeros((bsz, 4), dtype=torch.float32, device=dev)

            feat14 = torch.stack(
                [
                    torch.log1p(p1) / 8.0,
                    qp1.clamp(-0.5, 0.5),
                    u1[:, 0],
                    u1[:, 1],
                    v2.float(),
                    torch.log1p(p2) / 8.0,
                    qp2.clamp(-0.5, 0.5),
                    is_os,
                    is_ss,
                    torch.log1p(m_mumu),
                    p_ratio,
                    torch.log1p(n_trks),
                    (rear_bar_cnt / 300.0).clamp(0.0, 2.0),
                    pe_iso_ratio,
                ],
                dim=-1,
            )  # (B, 14) float32
            return feat14, rear_corr_4

    @staticmethod
    def _compute_g741_nonbore_feat_6(
        xy: torch.Tensor,      # (B, S, 2) float32
        st: torch.Tensor,      # (B, S) int64 [0..2]
        valid: torch.Tensor,   # (B, S) bool
        r_bore: torch.Tensor,  # (B, S) float32 [mm]
    ) -> torch.Tensor:
        """Zero-sync Gen7.4.1 G741-C non-bore (`r_bore >= 95.0 mm`) straight-line track finder (6D):
        `[log1p(n_nb)/4, has_2st_tight(<5mm), has_2st_wide(<20mm), has_3st_tight(<5mm),
          has_3st_wide(d_col<15mm & |d02|<40mm), log1p(min_pair_disp_mm.clamp(0,200))/5.5]`.
        """
        bsz, n_slots, _ = xy.shape
        dev = xy.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            is_nb = valid & (r_bore >= float(IN_BORE_R_MAX_MM))
            n_nb = is_nb.float().sum(dim=1)
            k_nb = min(n_slots, 16)
            if k_nb <= 0:
                return torch.stack(
                    [
                        torch.log1p(n_nb) / 4.0,
                        torch.zeros_like(n_nb),
                        torch.zeros_like(n_nb),
                        torch.zeros_like(n_nb),
                        torch.zeros_like(n_nb),
                        torch.full_like(n_nb, math.log1p(200.0) / 5.5),
                    ],
                    dim=-1,
                )
            b_ar = torch.arange(bsz, device=dev).unsqueeze(1)
            neg_big = torch.full_like(r_bore, -1e6)
            st_xy: list[torch.Tensor] = []
            st_v: list[torch.Tensor] = []
            for s_id in (0, 1, 2):
                m_s = is_nb & (st == s_id)
                sc_s = torch.where(m_s, 1000.0 - r_bore, neg_big)
                _, top_idx = torch.topk(sc_s, k=k_nb, dim=1, largest=True)
                st_xy.append(xy[b_ar, top_idx])   # (B, K_nb, 2)
                st_v.append(m_s[b_ar, top_idx])   # (B, K_nb)

            xy0, xy1, xy2 = st_xy[0], st_xy[1], st_xy[2]
            v0, v1, v2 = st_v[0], st_v[1], st_v[2]

            # 2-station pairs: (0,1), (1,2), (0,2)
            has_2t = torch.zeros((bsz,), dtype=torch.bool, device=dev)
            has_2w = torch.zeros((bsz,), dtype=torch.bool, device=dev)
            min_disp = torch.full((bsz,), 200.0, dtype=torch.float32, device=dev)
            for (xya, va), (xyb, vb) in (((xy0, v0), (xy1, v1)), ((xy1, v1), (xy2, v2)), ((xy0, v0), (xy2, v2))):
                vab = va[:, :, None] & vb[:, None, :]
                dx_ab = (xya[:, :, None, 0] - xyb[:, None, :, 0]).abs()
                dy_ab = (xya[:, :, None, 1] - xyb[:, None, :, 1]).abs()
                d_ab = torch.sqrt(dx_ab * dx_ab + dy_ab * dy_ab + 1e-8)
                has_2t = has_2t | ((vab & (dx_ab < 5.0) & (dy_ab < 5.0)).reshape(bsz, -1).sum(dim=1) > 0)
                has_2w = has_2w | ((vab & (dx_ab < 20.0) & (dy_ab < 20.0)).reshape(bsz, -1).sum(dim=1) > 0)
                d_masked = torch.where(vab, d_ab, torch.full_like(d_ab, 200.0))
                min_disp = torch.minimum(min_disp, d_masked.reshape(bsz, -1).amin(dim=1))

            # 3-station collinear non-bore triplets (exact straight-line interpolation alpha = (z1-z0)/(z2-z0))
            z0, z1, z2 = TRACKER_Z_MM
            alpha = float((z1 - z0) / (z2 - z0))
            v012 = v0[:, :, None, None] & v1[:, None, :, None] & v2[:, None, None, :]
            x0_g, y0_g = xy0[:, :, None, None, 0], xy0[:, :, None, None, 1]
            x1_g, y1_g = xy1[:, None, :, None, 0], xy1[:, None, :, None, 1]
            x2_g, y2_g = xy2[:, None, None, :, 0], xy2[:, None, None, :, 1]
            dx_col = (x1_g - (x0_g + alpha * (x2_g - x0_g))).abs()
            dy_col = (y1_g - (y0_g + alpha * (y2_g - y0_g))).abs()
            d_col = torch.sqrt(dx_col * dx_col + dy_col * dy_col + 1e-8)
            d02_x = (x2_g - x0_g).abs()
            d02_y = (y2_g - y0_g).abs()
            d02 = torch.sqrt(d02_x * d02_x + d02_y * d02_y + 1e-8)
            has_3t = (v012 & (dx_col < 5.0) & (dy_col < 5.0) & (d02 < 20.0)).reshape(bsz, -1).sum(dim=1) > 0
            has_3w = (v012 & (d_col < 15.0) & (d02 < 40.0)).reshape(bsz, -1).sum(dim=1) > 0

            return torch.stack(
                [
                    torch.log1p(n_nb) / 4.0,
                    has_2t.float(),
                    has_2w.float(),
                    has_3t.float(),
                    has_3w.float(),
                    torch.log1p(min_disp.clamp(0.0, 200.0)) / 5.5,
                ],
                dim=-1,
            )

    def forward(
        self,
        spec_xy_mm: torch.Tensor,
        spec_station: torch.Tensor,
        spec_valid: torch.Tensor,
        spec_feat_clean: torch.Tensor,
        *,
        v_anchor_mm: torch.Tensor | None = None,
        scint_pe_grid: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forward pass strictly on pure-observable spectrometer tensors."""
        bsz, _, _ = spec_xy_mm.shape
        dev = spec_xy_mm.device

        xy = spec_xy_mm.float()
        st = spec_station.long().clamp(0, 2)
        valid = spec_valid.bool()
        valid_f = valid.float()
        sf = spec_feat_clean.float()

        # 1. Exact 3D muon momentum from canonical 10D spec_feat_clean
        pmu_xyz_gev, has_mu, p_lead_gev = self.extract_3d_muon_momentum_gev(
            sf, v_anchor_mm=v_anchor_mm
        )

        # 2. Per-hit geometric & SCT resolution features
        dx_bore = xy[..., 0] - MAGNET_BORE_X_MM
        dy_bore = xy[..., 1] - MAGNET_BORE_Y_MM
        r_bore = torch.sqrt(dx_bore * dx_bore + dy_bore * dy_bore + 1e-8)
        cos_phi = dx_bore / r_bore
        sin_phi = dy_bore / r_bore
        z_mm = self.station_z_mm[st]
        z_norm = (z_mm - 1237.4) / 1200.0
        is_inbore = (r_bore < IN_BORE_R_MAX_MM).float()
        is_nonbore = (r_bore > NON_BORE_R_MIN_MM).float()
        st_oh = F.one_hot(st, num_classes=3).float()
        sig_x = torch.full_like(r_bore, TRACKER_SIGMA_X_MM)
        sig_y = torch.full_like(r_bore, TRACKER_SIGMA_Y_MM)

        hit_raw = torch.cat(
            [
                (xy[..., 0] / 100.0).unsqueeze(-1),
                (dy_bore / 100.0).unsqueeze(-1),
                (r_bore / 100.0).unsqueeze(-1),
                cos_phi.unsqueeze(-1),
                sin_phi.unsqueeze(-1),
                z_norm.unsqueeze(-1),
                is_inbore.unsqueeze(-1),
                is_nonbore.unsqueeze(-1),
                st_oh,
                sig_x.unsqueeze(-1),
                sig_y.unsqueeze(-1),
            ],
            dim=-1,
        ) * valid_f.unsqueeze(-1)  # (B, S, 13)

        h_hits = self.hit_proj(hit_raw) * valid_f.unsqueeze(-1)

        # 1b. Pure-observable SCT-smeared multi-track features directly from hits
        g7_tr: dict[str, torch.Tensor] | None = None
        spec_multitrk_feat_g7: torch.Tensor | None = None
        spec_rear_corridor_feat: torch.Tensor | None = None
        spec_nonbore_feat: torch.Tensor | None = None
        if self._is_g7:
            g7_tr = extract_top4_inbore_tracks_g7(xy, st, valid, max_tracks=4)
            spec_multitrk_feat_g7, spec_rear_corridor_feat = self._compute_g7_multitrk_feat_14(g7_tr, scint_pe_grid)
            n_val_tot = valid_f.sum(dim=1)
            inbore_frac = torch.where(
                n_val_tot > 0.5,
                g7_tr["in_bore"].float().sum(dim=1) / n_val_tot.clamp_min(1.0),
                torch.zeros_like(n_val_tot),
            )
            spec_multitrk_feat = torch.stack(
                [
                    torch.log1p(g7_tr["n_inbore_trks"]),
                    spec_multitrk_feat_g7[:, 7],
                    torch.log1p(g7_tr["trk_p_gev"][:, :2].sum(dim=1)),
                    inbore_frac,
                ],
                dim=-1,
            )
            sf_aug = torch.cat(
                [
                    sf,
                    spec_multitrk_feat_g7,
                    (pmu_xyz_gev[:, 0:1] / 100.0).clamp(-5.0, 5.0),
                    (pmu_xyz_gev[:, 1:2] / 100.0).clamp(-5.0, 5.0),
                    (pmu_xyz_gev[:, 2:3] / 500.0).clamp(0.0, 5.0),
                    has_mu.unsqueeze(-1),
                ],
                dim=-1,
            )  # (B, 28)
            trip_cache = None
        else:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                trip_cache = self._search_inbore_triplets_fp32(xy, st, valid)
            spec_multitrk_feat = self.extract_multitrack_features_fp32(xy, st, valid, _trip_cache=trip_cache)  # (B, 4)
            sf_aug = torch.cat(
                [
                    sf,
                    spec_multitrk_feat,
                    (pmu_xyz_gev[:, 0:1] / 100.0).clamp(-5.0, 5.0),
                    (pmu_xyz_gev[:, 1:2] / 100.0).clamp(-5.0, 5.0),
                    (pmu_xyz_gev[:, 2:3] / 500.0).clamp(0.0, 5.0),
                    has_mu.unsqueeze(-1),
                ],
                dim=-1,
            )  # (B, 18)
        if self.gen741_scint3d:
            spec_nonbore_feat = self._compute_g741_nonbore_feat_6(xy, st, valid, r_bore)
        if self.gen741_calib_inbore and spec_rear_corridor_feat is None:
            spec_rear_corridor_feat = torch.zeros((bsz, 4), dtype=torch.float32, device=dev)
        h_summary = self.feat_proj(sf_aug)  # (B, d_hidden)

        # Concat [summary_token, S hit tokens] -> token 0 always valid
        tokens = torch.cat([h_summary.unsqueeze(1), h_hits], dim=1)
        tok_valid = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=dev), valid], dim=1
        )
        key_pad_mask = ~tok_valid

        q_in = self.hit_norm1(tokens)
        attn_out, _ = self.hit_attn(
            q_in, q_in, q_in, key_padding_mask=key_pad_mask, need_weights=False
        )
        tokens = tokens + attn_out
        tokens = tokens + self.hit_ffn(self.hit_norm2(tokens))
        tokens = tokens * tok_valid.float().unsqueeze(-1)

        # Cross-attention to n_spec_slots = 8 track tokens
        q_slots = self.slot_q_norm(self.slot_queries.expand(bsz, -1, -1))
        kv_toks = self.slot_k_norm(tokens)
        slot_h, _ = self.slot_xattn(
            q_slots, kv_toks, kv_toks, key_padding_mask=key_pad_mask, need_weights=False
        )
        slot_h = self.slot_norm_out(slot_h + q_slots)
        spec_feat = self.slot_out_proj(slot_h)  # (B, 8, d_out)

        # Decode physical track state at Tracker 0 (z = 47.4 mm) in FP32
        # Evaluate `slot_phys_head` outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        phys_raw_amp = self.slot_phys_head(spec_feat)  # (B, 8, 7)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            phys_raw = phys_raw_amp.float()

            if self._is_g7 and g7_tr is not None:
                # Deterministically anchor slots 0..3 to top-4 analytical max(p) tracks; slots 4..7 = learned residuals
                k_anc = min(4, self.n_spec_slots)
                x_free = 150.0 * torch.tanh(phys_raw[..., 0] / 3.0)
                y_free = 150.0 * torch.tanh(phys_raw[..., 1] / 3.0) + MAGNET_BORE_Y_MM
                tx_free = 0.4 * torch.tanh(phys_raw[..., 2])
                ty_free = 0.4 * torch.tanh(phys_raw[..., 3])
                log_p_free = math.log(20.0) + 4.5 * torch.tanh(phys_raw[..., 4] / 2.0)
                p_free = torch.exp(log_p_free).clamp(0.5, 2500.0)
                qp_free = torch.tanh(phys_raw[..., 5]) / p_free

                anc_val_full = torch.zeros((bsz, self.n_spec_slots), dtype=torch.bool, device=dev)
                anc_x_full = torch.zeros((bsz, self.n_spec_slots), dtype=torch.float32, device=dev)
                anc_y_full = torch.full((bsz, self.n_spec_slots), MAGNET_BORE_Y_MM, dtype=torch.float32, device=dev)
                anc_tx_full = torch.zeros((bsz, self.n_spec_slots), dtype=torch.float32, device=dev)
                anc_ty_full = torch.zeros((bsz, self.n_spec_slots), dtype=torch.float32, device=dev)
                anc_p_full = torch.full((bsz, self.n_spec_slots), 20.0, dtype=torch.float32, device=dev)
                anc_qp_full = torch.zeros((bsz, self.n_spec_slots), dtype=torch.float32, device=dev)

                anc_val_full[:, :k_anc] = g7_tr["trk_valid"][:, :k_anc]
                anc_x_full[:, :k_anc] = g7_tr["trk_xy0"][:, :k_anc, 0]
                anc_y_full[:, :k_anc] = g7_tr["trk_xy0"][:, :k_anc, 1]
                anc_tx_full[:, :k_anc] = g7_tr["trk_txty"][:, :k_anc, 0]
                anc_ty_full[:, :k_anc] = g7_tr["trk_txty"][:, :k_anc, 1]
                anc_p_full[:, :k_anc] = g7_tr["trk_p_gev"][:, :k_anc].clamp(0.5, 2500.0)
                anc_qp_full[:, :k_anc] = g7_tr["trk_qp"][:, :k_anc].clamp(-0.5, 0.5)

                x_slot = torch.where(anc_val_full, anc_x_full, x_free)
                y_slot = torch.where(anc_val_full, anc_y_full, y_free)
                z_slot = torch.full_like(x_slot, TRACKER_Z_MM[0])
                spec_xyz_mm = torch.stack([x_slot, y_slot, z_slot], dim=-1)

                tx_slot = torch.where(anc_val_full, anc_tx_full, tx_free)
                ty_slot = torch.where(anc_val_full, anc_ty_full, ty_free)
                inv_n = torch.rsqrt(1.0 + tx_slot * tx_slot + ty_slot * ty_slot)
                spec_dir = torch.stack([tx_slot * inv_n, ty_slot * inv_n, inv_n], dim=-1)

                p_slot = torch.where(anc_val_full, anc_p_full, p_free)
                qp_slot = torch.where(anc_val_full, anc_qp_full, qp_free)
                lead_active = anc_val_full.float()
            else:
                # Legacy slot-0 anchor (bit-exact to HEAD)
                x0_hit, y0_hit, tx_3st, ty_3st, has_st0, has_3st = self._extract_lead_track_from_hits(
                    xy, st, valid, _trip_cache=trip_cache
                )
                uz_sf = sf[:, 7].clamp_min(1e-3)
                tx_sf = (sf[:, 5] / uz_sf).clamp(-0.5, 0.5)
                ty_sf = (sf[:, 6] / uz_sf).clamp(-0.5, 0.5)

                x0_lead = torch.where(has_st0, x0_hit, torch.zeros_like(x0_hit))
                y0_lead = torch.where(has_st0, y0_hit, torch.full_like(y0_hit, MAGNET_BORE_Y_MM))
                use_sf_dir = (has_mu > 0.5) & (sf[:, 7] > 0.1)
                tx_lead = torch.where(use_sf_dir, tx_sf, torch.where(has_3st, tx_3st, tx_sf))
                ty_lead = torch.where(use_sf_dir, ty_sf, torch.where(has_3st, ty_3st, ty_sf))
                qp_lead = sf[:, 4].clamp(-0.5, 0.5) * has_mu
                log_p_lead = torch.log(p_lead_gev.clamp(1.0, 2400.0))

                slot0_mask = F.one_hot(
                    torch.zeros(bsz, dtype=torch.long, device=dev), num_classes=self.n_spec_slots
                ).float()
                lead_active = slot0_mask * has_mu.unsqueeze(-1)

                x_slot = (
                    150.0 * torch.tanh(phys_raw[..., 0] / 3.0) * (1.0 - lead_active)
                    + x0_lead.unsqueeze(-1) * lead_active
                )
                y_slot = (
                    (150.0 * torch.tanh(phys_raw[..., 1] / 3.0) + MAGNET_BORE_Y_MM) * (1.0 - lead_active)
                    + y0_lead.unsqueeze(-1) * lead_active
                )
                z_slot = torch.full_like(x_slot, TRACKER_Z_MM[0])
                spec_xyz_mm = torch.stack([x_slot, y_slot, z_slot], dim=-1)

                tx_slot = (
                    0.4 * torch.tanh(phys_raw[..., 2]) * (1.0 - lead_active)
                    + tx_lead.unsqueeze(-1) * lead_active
                )
                ty_slot = (
                    0.4 * torch.tanh(phys_raw[..., 3]) * (1.0 - lead_active)
                    + ty_lead.unsqueeze(-1) * lead_active
                )
                inv_n = torch.rsqrt(1.0 + tx_slot * tx_slot + ty_slot * ty_slot)
                spec_dir = torch.stack([tx_slot * inv_n, ty_slot * inv_n, inv_n], dim=-1)

                log_p = (
                    (math.log(20.0) + 4.5 * torch.tanh(phys_raw[..., 4] / 2.0)) * (1.0 - lead_active)
                    + log_p_lead.unsqueeze(-1) * lead_active
                )
                p_slot = torch.exp(log_p).clamp(0.5, 2500.0)
                q_soft = torch.tanh(phys_raw[..., 5])
                qp_slot = (q_soft / p_slot) * (1.0 - lead_active) + qp_lead.unsqueeze(-1) * lead_active

            # Relativistic muon 4-momentum [E, px, py, pz] in GeV (m_mu = 0.10566 GeV)
            m_mu = 0.1056583755
            e_slot = torch.sqrt(p_slot * p_slot + m_mu * m_mu)
            p_vec = p_slot.unsqueeze(-1) * spec_dir
            spec_p4_gev = torch.cat([e_slot.unsqueeze(-1), p_vec], dim=-1)

            lever_x_mm = TRACKER_Z_MM[2] - TRACKER_Z_MM[0]   # 2380.0 mm
            dz_y_mm = TRACKER_Z_MM[1] - TRACKER_Z_MM[0]      # 1190.0 mm
            var_x = torch.full_like(p_slot, TRACKER_SIGMA_X_MM ** 2)
            var_y = torch.full_like(p_slot, TRACKER_SIGMA_Y_MM ** 2)
            var_tx = torch.full_like(p_slot, (math.sqrt(2.0) * TRACKER_SIGMA_X_MM / lever_x_mm) ** 2)
            var_ty = torch.full_like(p_slot, 6.5 * (TRACKER_SIGMA_Y_MM / dz_y_mm) ** 2)
            spec_cov_xy = torch.stack([var_x, var_y], dim=-1)
            spec_cov_txty = torch.stack([var_tx, var_ty], dim=-1)

            n_valid_hits = valid_f.sum(dim=1)
            n_inbore_sf = (sf[:, 1] * 16.0).clamp_min(0.0)
            has_any_spec = (n_valid_hits > 0.5) | (has_mu > 0.5) | (n_inbore_sf > 0.5)
            slot_idx = torch.arange(self.n_spec_slots, device=dev).unsqueeze(0)
            n_est_tracks = torch.clamp(
                torch.maximum(has_mu, torch.ceil(torch.maximum(n_valid_hits, n_inbore_sf) / 3.0)),
                min=0.0,
                max=float(self.n_spec_slots),
            )
            exist_prob = torch.sigmoid(phys_raw[..., 6])
            spec_mask = has_any_spec.unsqueeze(-1) & (
                (slot_idx.float() < n_est_tracks.unsqueeze(-1)) | (exist_prob > 0.5)
            )
            spec_mask = spec_mask | (lead_active > 0.5)

            spec_mask_f = spec_mask.float().unsqueeze(-1)
            spec_p4_gev = spec_p4_gev * spec_mask_f
            spec_qp = qp_slot * spec_mask.float()

        spec_feat = spec_feat * (spec_mask.float() * exist_prob).to(spec_feat.dtype).unsqueeze(-1)

        # Global PID [Shared || Unique] pooled spectrometer representations
        denom = spec_mask.float().sum(dim=1, keepdim=True).clamp_min(1.0)
        slot_pool = (spec_feat.float().sum(dim=1) / denom).to(spec_feat.dtype)
        global_cat = torch.cat([slot_pool, h_summary.to(spec_feat.dtype)], dim=-1)
        z_spec_s = self.shared_proj(global_cat)
        z_spec_u = self.unique_proj(global_cat)

        out_dict: dict[str, torch.Tensor] = {
            "spec_feat": spec_feat,
            "spec_xyz_mm": spec_xyz_mm,
            "spec_dir": spec_dir,
            "spec_p4_gev": spec_p4_gev,
            "spec_qp": spec_qp,
            "spec_cov_xy": spec_cov_xy,
            "spec_cov_txty": spec_cov_txty,
            "spec_mask": spec_mask,
            "pmu_xyz_gev": pmu_xyz_gev,
            "has_inbore_muon": has_mu,
            "spec_multitrk_feat": spec_multitrk_feat,
            "z_spec_s": z_spec_s,
            "z_spec_u": z_spec_u,
            "b_field_tesla": torch.full((bsz,), B_FIELD_TESLA, dtype=torch.float32, device=dev),
            "sagitta_const_gev_mm": torch.full(
                (bsz,),
                SAGITTA_CONST_G7_GEV_MM if self._is_g7 else SAGITTA_CONST_GEV_MM,
                dtype=torch.float32,
                device=dev,
            ),
        }
        if spec_multitrk_feat_g7 is not None:
            out_dict["spec_multitrk_feat_g7"] = spec_multitrk_feat_g7
        if spec_rear_corridor_feat is not None:
            out_dict["spec_rear_corridor_feat"] = spec_rear_corridor_feat
        if spec_nonbore_feat is not None:
            out_dict["spec_nonbore_feat"] = spec_nonbore_feat
        return out_dict


# Alias for backward/brief naming consistency
CleanSpectrometerEncoder = CleanSmearedSpectrometerEncoder
