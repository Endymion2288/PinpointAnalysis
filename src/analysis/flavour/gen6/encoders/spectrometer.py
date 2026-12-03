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
    ) -> None:
        super().__init__()
        self.d_out = int(d_out)
        self.n_spec_slots = int(n_spec_slots)
        self.d_hidden = int(d_hidden)

        self.register_buffer(
            "station_z_mm",
            torch.tensor(TRACKER_Z_MM, dtype=torch.float32),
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

        # Clean 10D summary + 4D SCT-smeared multi-track observables + 4D 3D pmu summary (18 dims, zero dead-zero columns!)
        self.feat_proj = nn.Sequential(
            nn.Linear(18, d_hidden),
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
    def _extract_lead_track_from_hits(
        xy: torch.Tensor,         # (B, 32, 2) float32 [mm]
        st: torch.Tensor,         # (B, 32) int64 [0..2]
        valid: torch.Tensor,      # (B, 32) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Extract leading in-bore station-0 `(x0, y0)` and exact 3-station Tracker-0 tangent
        `(tx_T0, ty_T0)` via collinear `(st0, st1, st2)` triplet search (`dx < 5 mm`, `|sy| < 35 mm`,
        `K <= 16`) matching `recompute_spec_feat_clean_3d` (zero host sync).
        """
        bsz, n_slots, _ = xy.shape
        dev = xy.device
        r_bore = torch.sqrt(
            (xy[..., 0] - MAGNET_BORE_X_MM).pow(2)
            + (xy[..., 1] - MAGNET_BORE_Y_MM).pow(2)
            + 1e-8
        )
        in_bore = valid & (r_bore < IN_BORE_R_MAX_MM)
        k_cap = min(n_slots, 16)
        big = torch.full_like(r_bore, 1e6)
        b_ar = torch.arange(bsz, device=dev).unsqueeze(1)

        st_xy: list[torch.Tensor] = []
        st_val: list[torch.Tensor] = []
        for s_id in (0, 1, 2):
            m_s = in_bore & (st == s_id)
            r_s = torch.where(m_s, r_bore, big)
            _, top_idx = torch.topk(r_s, k=k_cap, dim=1, largest=False)
            st_xy.append(xy[b_ar, top_idx])   # (B, K, 2)
            st_val.append(m_s[b_ar, top_idx]) # (B, K)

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
            xy_f = xy.float()
            st_l = st.long().clamp(0, 2)
            val_b = valid.bool()
            bsz, n_slots, _ = xy_f.shape

            r_bore = torch.sqrt(
                (xy_f[..., 0] - MAGNET_BORE_X_MM).pow(2)
                + (xy_f[..., 1] - MAGNET_BORE_Y_MM).pow(2)
                + 1e-8
            )
            in_bore = val_b & (r_bore < float(IN_BORE_R_MAX_MM))
            n_valid_tot = val_b.float().sum(dim=1)
            inbore_hit_frac = torch.where(
                n_valid_tot > 0.5,
                in_bore.float().sum(dim=1) / n_valid_tot.clamp_min(1.0),
                torch.zeros_like(n_valid_tot),
            )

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
            # Exact Pinpoint_G4 piecewise two-magnet sagitta constant (100.8202 GeV*mm,
            # matching Magnet 1 [137.4, 1137.4] + Magnet 2 [1337.4, 2337.4] & digitizer_and_stress.py:243)
            p_const_gev_mm = float(SAGITTA_CONST_GEV_MM)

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
            # (static loop k_cap <= 16, zero host sync: rejected ghost cannot block a disjoint valid track!)
            used_i1 = torch.zeros((bsz, k_cap), dtype=torch.bool, device=dev)
            used_i2 = torch.zeros((bsz, k_cap), dtype=torch.bool, device=dev)
            b_idx_1d = torch.arange(bsz, device=dev)
            if k_cap > 0:
                acc_list: list[torch.Tensor] = []
                for t in range(k_cap):
                    i1_t = i1_s[:, t]
                    i2_t = i2_s[:, t]
                    can_acc = ok_s[:, t] & (~used_i1[b_idx_1d, i1_t]) & (~used_i2[b_idx_1d, i2_t])
                    acc_list.append(can_acc)
                    used_i1[b_idx_1d, i1_t] = used_i1[b_idx_1d, i1_t] | can_acc
                    used_i2[b_idx_1d, i2_t] = used_i2[b_idx_1d, i2_t] | can_acc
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

    def forward(
        self,
        spec_xy_mm: torch.Tensor,
        spec_station: torch.Tensor,
        spec_valid: torch.Tensor,
        spec_feat_clean: torch.Tensor,
        *,
        v_anchor_mm: torch.Tensor | None = None,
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
        ) * valid_f.unsqueeze(-1)  # (B, 32, 13)

        h_hits = self.hit_proj(hit_raw) * valid_f.unsqueeze(-1)

        # 1b. Pure-observable SCT-smeared 4D multi-track features directly from hits (zero cache rebuild!)
        spec_multitrk_feat = self.extract_multitrack_features_fp32(xy, st, valid)  # (B, 4)

        # Clean summary token concatenated as an always-valid anchor token (zero sync!)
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
        h_summary = self.feat_proj(sf_aug)  # (B, d_hidden)

        # Concat [summary_token, 32 hit tokens] -> length 33, token 0 always valid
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
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            phys_raw = self.slot_phys_head(spec_feat.float())  # (B, 8, 7)

            # Anchor slot 0 directly to reconstructed station-0 hit + exact Tracker-0 tangent + q_phys/p
            x0_hit, y0_hit, tx_3st, ty_3st, has_st0, has_3st = self._extract_lead_track_from_hits(
                xy, st, valid
            )
            uz_sf = sf[:, 7].clamp_min(1e-3)
            tx_sf = (sf[:, 5] / uz_sf).clamp(-0.5, 0.5)
            ty_sf = (sf[:, 6] / uz_sf).clamp(-0.5, 0.5)

            x0_lead = torch.where(has_st0, x0_hit, torch.zeros_like(x0_hit))
            y0_lead = torch.where(has_st0, y0_hit, torch.full_like(y0_hit, MAGNET_BORE_Y_MM))
            use_sf_dir = (has_mu > 0.5) & (sf[:, 7] > 0.1)
            tx_lead = torch.where(use_sf_dir, tx_sf, torch.where(has_3st, tx_3st, tx_sf))
            ty_lead = torch.where(use_sf_dir, ty_sf, torch.where(has_3st, ty_3st, ty_sf))
            # Locked canonical contract: sf[:, 4] == +q_phys / p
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

            # Smeared SCT spatial & Tracker-0 tangent angular variance across 3 stations:
            # Straight-line X OLS over 3 stations (L = 2380 mm): sigma_tx = sqrt(2)*sigma_x / L
            # 2nd-order Lagrange Y tangent at T0 (dz = 1190 mm): (-3 y0 + 4 y1 - y2)/(2 dz)
            # -> var(ty_T0) = (9 + 16 + 1) / (4 * dz^2) * sigma_y^2 = 6.5 * (sigma_y / dz)^2
            lever_x_mm = TRACKER_Z_MM[2] - TRACKER_Z_MM[0]   # 2380.0 mm
            dz_y_mm = TRACKER_Z_MM[1] - TRACKER_Z_MM[0]      # 1190.0 mm
            var_x = torch.full_like(p_slot, TRACKER_SIGMA_X_MM ** 2)
            var_y = torch.full_like(p_slot, TRACKER_SIGMA_Y_MM ** 2)
            var_tx = torch.full_like(p_slot, (math.sqrt(2.0) * TRACKER_SIGMA_X_MM / lever_x_mm) ** 2)
            var_ty = torch.full_like(p_slot, 6.5 * (TRACKER_SIGMA_Y_MM / dz_y_mm) ** 2)
            spec_cov_xy = torch.stack([var_x, var_y], dim=-1)
            spec_cov_txty = torch.stack([var_tx, var_ty], dim=-1)

            # Active slot mask using canonical sf[:, 0] (has_trk) and sf[:, 1]*16 (n_inbore_hits)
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

        return {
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
                (bsz,), SAGITTA_CONST_GEV_MM, dtype=torch.float32, device=dev
            ),
        }


# Alias for backward/brief naming consistency
CleanSpectrometerEncoder = CleanSmearedSpectrometerEncoder
