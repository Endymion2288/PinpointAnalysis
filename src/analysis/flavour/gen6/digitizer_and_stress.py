"""Layer-0 differentiable physics digitizer, provenance-guarded CMOS sensor augmentor, and StressGen6-Realistic.

Matches `Pinpoint_G4` verbatim:
  - `PixelSD.cc:116-170`: normalized 3x3 Gaussian `erf` lateral charge diffusion (`sigma_diff = 3.0 um`
    in `48a9e3d`), same-`PixelUID` linear charge superposition (`~2x MIP`), `10 e-` ENC, `100 e-`
    (`0.000360 MeV = 0.116883 MIP`) threshold, and `PixDark = 1e-5` (`16,489` raw noiseless dark
    pixels per event across 15 planes).
  - `ScintSD.cc:255-382`: single 14,400-microcell SiPM saturation, asymmetric `e/h` Birks quenching,
    and Renyi order-statistics 3rd-PE timing re-synthesis (`tau = 2.1 ns`, `TTS = 0.15 ns`).
  - FASER SCT spectrometer: `sigma_x = 0.58 mm`, `sigma_y = 0.017 mm`, `0.1 mm` same-station dedup,
    and true 3D `(pmu_x, pmu_y, pmu_z)` summary update.

Hard Gen6 G1/G6 contracts:
  - Zero double SiPM saturation when `input_already_saturated=True` or `mc_provenance_id == 1`.
  - Zero double ENC when `input_already_has_enc=True` or `mc_provenance_id == 1`.
  - Zero double diffusion when `sigma_target_um <= sim_diffusion_um` (exact quadrature excess only).
  - Zero `.item()` / `.any()` CPU-GPU host synchronizations inside `forward()`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn

from analysis.flavour.gen5.geometry_p0 import (
    BC408_TAU_SCINT_NS,
    IN_BORE_R_MAX_MM,
    MAGNET_BORE_X_MM,
    MAGNET_BORE_Y_MM,
    PITCH_X_MM,
    PITCH_Y_MM,
    PIXEL_DARK_MEAN_ALL_15,
    PIXEL_MIP_MEDIAN_KEV,
    PIXEL_NX,
    PIXEL_NY,
    PIXEL_THR_KEV,
    PIXEL_TOTAL_PER_LAYER,
    SAGITTA_CONST_GEV_MM,
    SIPM_NPIX,
    SIPM_TTS_NS,
    TRACKER_SIGMA_X_MM,
    TRACKER_SIGMA_Y_MM,
    TRACKER_Z_MM,
)
from analysis.flavour.gen6.config import Gen6ObservableBatch, assert_pure_observable_batch

PIXEL_THR_MIP = PIXEL_THR_KEV / PIXEL_MIP_MEDIAN_KEV  # 0.360 / 3.08 = 0.11688311688...
PIXEL_ELECTRONS_PER_MIP = PIXEL_MIP_MEDIAN_KEV / 0.0036  # ~855.5556 e-/MIP
PIXEL_BASE_ENC_E_48A9E3D = 10.0

# Exact Pinpoint_G4 two-magnet & Magnet-0 constants verified against MagneticField.hh (+0.57 T)
SAGITTA_CONST_G7_GEV_MM = 100.8202
MAGNET0_DY_G7_GEV_MM = 221.1295
MAGNET0_DTY_G7_GEV_RAD = 0.256323


def _make_torch_generator(device: torch.device, rng_seed: int | None) -> torch.Generator | None:
    if rng_seed is None:
        return None
    gen = torch.Generator(device=device)
    gen.manual_seed(int(rng_seed) & 0x7FFFFFFFFFFFFFFF)
    return gen


def _randn_like_seeded(x: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    if gen is None:
        return torch.randn_like(x)
    return torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)


def _rand_like_seeded(x: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    if gen is None:
        return torch.rand_like(x)
    return torch.rand(x.shape, dtype=x.dtype, device=x.device, generator=gen)


def _derive_cl_raw_ptr_local(cl_morph_feat: torch.Tensor) -> torch.Tensor:
    packed = torch.round(cl_morph_feat[:, 7]).to(torch.int64)
    n_pix = packed & 0x1F
    counts = torch.where(n_pix >= 2, n_pix, torch.zeros_like(n_pix))
    ptr = torch.zeros(counts.shape[0] + 1, device=counts.device, dtype=torch.int64)
    if counts.numel() > 0:
        torch.cumsum(counts, dim=0, out=ptr[1:])
    return ptr


def _deterministic_iid_randn_from_tensor(x: torch.Tensor, salt: int = 20260601) -> torch.Tensor:
    """Stateless per-element Box-Muller N(0, 1) derived purely from tensor values (single-event i.i.d.)."""
    if x.numel() == 0:
        return torch.empty_like(x, dtype=torch.float32)
    bits = x.detach().to(torch.float32).contiguous().view(torch.int32).to(torch.int64)
    idx = torch.arange(bits.numel(), device=x.device, dtype=torch.int64).view_as(bits)
    # Mix per-element value bits with local slot index (independent of batch position!)
    slot_idx = idx % max(int(bits[0].numel()) if bits.ndim >= 2 else bits.numel(), 1)
    h1 = ((bits ^ (slot_idx * 0x9E3779B9) ^ int(salt)) * 0x27D4EB2D) & 0x7FFFFFFF
    h1 = ((h1 ^ (h1 >> 15)) * 0x165667B1) & 0x7FFFFFFF
    h2 = ((h1 ^ 0x5BD1E995) * 0x27D4EB2D) & 0x7FFFFFFF
    h2 = ((h2 ^ (h2 >> 15)) * 0x165667B1) & 0x7FFFFFFF
    u1 = (h1.to(torch.float32) / float(0x7FFFFFFF)).clamp(1e-6, 1.0 - 1e-6)
    u2 = (h2.to(torch.float32) / float(0x7FFFFFFF)).clamp(1e-6, 1.0 - 1e-6)
    return torch.sqrt(-2.0 * torch.log(u1)) * torch.cos((2.0 * math.pi) * u2)


def dedup_spectrometer_hits_0p1mm(
    spec_xy_mm: torch.Tensor,
    spec_station: torch.Tensor,
    spec_valid: torch.Tensor,
    *,
    radius_mm: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized pure-PyTorch same-station spectrometer deduplication within `radius_mm = 0.1 mm`.

    Operates on `(B, S, 2)`, `(B, S)`, `(B, S)` with ZERO host syncs (no `.item()`/`.any()`).
    Computes exact connected components (transitive closure) within each event and station so
    multi-hit chains (e.g. 3 hits spaced by 0.08 mm) merge cleanly into their earliest member
    via unweighted mean without dropping chain members.
    """
    bsz, n_slots, _ = spec_xy_mm.shape
    if n_slots <= 1:
        return spec_xy_mm, spec_station, spec_valid

    xy = spec_xy_mm.to(torch.float32)
    st = spec_station.to(torch.long)
    valid = spec_valid.to(torch.bool)

    diff = xy.unsqueeze(2) - xy.unsqueeze(1)  # (B, S, S, 2)
    dist2 = (diff * diff).sum(dim=-1)          # (B, S, S)
    same_st = st.unsqueeze(2) == st.unsqueeze(1)
    both_valid = valid.unsqueeze(2) & valid.unsqueeze(1)
    adj = both_valid & same_st & (dist2 < (float(radius_mm) ** 2))

    # Exact transitive closure via repeated boolean squaring (log2(32) = 5 steps covers all S <= 32)
    with torch.amp.autocast(device_type=xy.device.type, enabled=False):
        n_steps = max(1, int(math.ceil(math.log2(max(n_slots, 2)))))
        for _ in range(n_steps):
            adj_f = adj.to(torch.float32)
            adj = adj | (torch.bmm(adj_f, adj_f) > 0.5)

        # Canonical component representative = minimum slot index in each connected component
        idx = torch.arange(n_slots, device=xy.device, dtype=torch.long)
        comp_ids = torch.where(
            adj,
            idx.view(1, 1, n_slots).expand(bsz, n_slots, n_slots),
            torch.full((bsz, n_slots, n_slots), n_slots + 1, device=xy.device, dtype=torch.long),
        )
        min_rep = comp_ids.amin(dim=-1)  # (B, S): canonical representative index for each hit
        new_valid = valid & (min_rep == idx.view(1, n_slots))

        assign_mask = (min_rep.unsqueeze(1) == idx.view(1, n_slots, 1)) & valid.unsqueeze(1)  # (B, S_rep, S_mem)
        assign_w = assign_mask.to(xy.dtype)
        denom = assign_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        merged_xy = torch.bmm(assign_w, xy) / denom
        out_xy = torch.where(new_valid.unsqueeze(-1), merged_xy, torch.zeros_like(xy))
    return out_xy.to(spec_xy_mm.dtype), spec_station, new_valid


def dedup_spectrometer_hits_0p1mm_stratified(
    spec_xy_mm: torch.Tensor,
    spec_station: torch.Tensor,
    spec_valid: torch.Tensor,
    *,
    radius_mm: float = 0.1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-station `(B*3, 32, 32)` vectorized `0.1 mm` spectrometer deduplication for `S=96` slots.

    Partitions hits into `3` per-station blocks of `32` (`5` boolean squaring steps, `9x` smaller
    than `96x96`) with ZERO host syncs. Falls back to `dedup_spectrometer_hits_0p1mm` when `S <= 32`.
    """
    bsz, n_slots, _ = spec_xy_mm.shape
    if n_slots <= 32:
        return dedup_spectrometer_hits_0p1mm(spec_xy_mm, spec_station, spec_valid, radius_mm=radius_mm)

    dev = spec_xy_mm.device
    xy = spec_xy_mm.to(torch.float32)
    st = spec_station.to(torch.long).clamp(0, 2)
    valid = spec_valid.to(torch.bool)
    k_per_st = 32
    r_bore = torch.hypot(xy[..., 0] - float(MAGNET_BORE_X_MM), xy[..., 1] - float(MAGNET_BORE_Y_MM))
    big = torch.full_like(r_bore, 1e6)
    b_ar = torch.arange(bsz, device=dev).unsqueeze(1)

    xy_blocks: list[torch.Tensor] = []
    st_blocks: list[torch.Tensor] = []
    val_blocks: list[torch.Tensor] = []
    k_eff = min(n_slots, k_per_st)
    for s_id in (0, 1, 2):
        m_s = valid & (st == s_id)
        key_s = torch.where(m_s, r_bore, big)
        _, top_idx = torch.topk(key_s, k=k_eff, dim=1, largest=False)
        xy_s = xy[b_ar, top_idx]
        val_s = m_s[b_ar, top_idx]
        st_s = torch.full((bsz, k_eff), s_id, dtype=spec_station.dtype, device=dev)
        if k_eff < k_per_st:
            pad_n = k_per_st - k_eff
            xy_s = torch.cat([xy_s, torch.zeros((bsz, pad_n, 2), dtype=xy_s.dtype, device=dev)], dim=1)
            val_s = torch.cat([val_s, torch.zeros((bsz, pad_n), dtype=torch.bool, device=dev)], dim=1)
            st_s = torch.cat([st_s, torch.full((bsz, pad_n), s_id, dtype=spec_station.dtype, device=dev)], dim=1)
        xy_blocks.append(xy_s)
        st_blocks.append(st_s)
        val_blocks.append(val_s)

    xy_3 = torch.stack(xy_blocks, dim=1).reshape(bsz * 3, k_per_st, 2)
    st_3 = torch.stack(st_blocks, dim=1).reshape(bsz * 3, k_per_st)
    val_3 = torch.stack(val_blocks, dim=1).reshape(bsz * 3, k_per_st)
    d_xy, d_st, d_val = dedup_spectrometer_hits_0p1mm(xy_3, st_3, val_3, radius_mm=radius_mm)
    return (
        d_xy.view(bsz, 3 * k_per_st, 2).to(spec_xy_mm.dtype),
        d_st.view(bsz, 3 * k_per_st),
        d_val.view(bsz, 3 * k_per_st),
    )


def extract_top4_inbore_tracks_g7(
    spec_xy_mm: torch.Tensor,
    spec_station: torch.Tensor,
    spec_valid: torch.Tensor,
    *,
    max_tracks: int = 4,
) -> dict[str, torch.Tensor]:
    """Gen7 Module C single-pass `max(p)` top-`K=4` disjoint in-bore spectrometer track finder.

    Physics (verified verbatim against `Pinpoint_G4` `B_x = +0.57 T`):
      - Per-station closest-to-bore (`r < 95.0 mm`) `K_s = 16` hits -> `16^3 = 4,096` triplets.
      - Tight collinearity cut `dx < 3.0 mm` (`4.2 sigma` of `sigma_x = 0.58 mm`) with automatic
        per-event `dx < 5.0 mm` fallback ONLY when zero triplets pass `< 3.0 mm`, and `|sy| < 35.0 mm`.
      - Score `|sy| + 0.02 * dx` (`argmin` == `max(p)`!), fixing legacy `argmin(|dx|)` corruption.
      - Exact 4-step greedy disjoint mask over `(i0, i1, i2)` (zero `.item()`/`.any()` syncs).
      - `q_phys = -sign(sy)`, `p = clamp(100.8202 / max(|sy|, 0.042), 0.5, 2400.0)`.
    """
    bsz, n_slots, _ = spec_xy_mm.shape
    dev = spec_xy_mm.device
    k_trk = int(max_tracks)
    if n_slots == 0:
        z_f = torch.zeros((bsz,), dtype=torch.float32, device=dev)
        return {
            "trk_xy0": torch.zeros((bsz, k_trk, 2), dtype=torch.float32, device=dev),
            "trk_dir": torch.zeros((bsz, k_trk, 3), dtype=torch.float32, device=dev),
            "trk_txty": torch.zeros((bsz, k_trk, 2), dtype=torch.float32, device=dev),
            "trk_p_gev": torch.zeros((bsz, k_trk), dtype=torch.float32, device=dev),
            "trk_qp": torch.zeros((bsz, k_trk), dtype=torch.float32, device=dev),
            "trk_q": torch.zeros((bsz, k_trk), dtype=torch.float32, device=dev),
            "trk_sy_mm": torch.zeros((bsz, k_trk), dtype=torch.float32, device=dev),
            "trk_valid": torch.zeros((bsz, k_trk), dtype=torch.bool, device=dev),
            "n_inbore_trks": z_f,
            "in_bore": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
            "non_bore": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
            "xy0_k": torch.zeros((bsz, 0, 2), dtype=torch.float32, device=dev),
            "v0_k": torch.zeros((bsz, 0), dtype=torch.bool, device=dev),
        }

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        xy = spec_xy_mm.to(torch.float32)
        st = spec_station.to(torch.long).clamp(0, 2)
        valid = spec_valid.to(torch.bool)

        r_bore = torch.hypot(xy[..., 0] - float(MAGNET_BORE_X_MM), xy[..., 1] - float(MAGNET_BORE_Y_MM))
        in_bore = valid & (r_bore < float(IN_BORE_R_MAX_MM))
        non_bore = valid & (r_bore > 100.0)

        k_cap = min(n_slots, 16)
        big = torch.full_like(r_bore, 1e6)
        b_ar = torch.arange(bsz, device=dev).unsqueeze(1)
        st_xy: list[torch.Tensor] = []
        st_val: list[torch.Tensor] = []
        for s_id in (0, 1, 2):
            m_s = in_bore & (st == s_id)
            r_s = torch.where(m_s, r_bore, big)
            _, top_idx = torch.topk(r_s, k=k_cap, dim=1, largest=False)
            st_xy.append(xy[b_ar, top_idx])   # (B, K_s, 2)
            st_val.append(m_s[b_ar, top_idx]) # (B, K_s)

        xy0_k, xy1_k, xy2_k = st_xy[0], st_xy[1], st_xy[2]
        v0_k, v1_k, v2_k = st_val[0], st_val[1], st_val[2]

        z0, z1, z2 = TRACKER_Z_MM
        alpha = float((z1 - z0) / (z2 - z0))  # 0.5
        dz02 = float(z2 - z0)                 # 2380.0 mm
        dz01 = float(z1 - z0)                 # 1190.0 mm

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

        base_ok = v0_k[:, :, None, None] & v1_k[:, None, :, None] & v2_k[:, None, None, :] & (sy_mat.abs() < 35.0)
        trip_tight = base_ok & (dx_mat < 3.0)
        trip_loose = base_ok & (dx_mat < 5.0)
        has_tight = trip_tight.reshape(bsz, -1).sum(dim=1) > 0
        trip_ok = torch.where(has_tight.view(bsz, 1, 1, 1), trip_tight, trip_loose)

        # Gen7 max(p) leading-track score: |sy| + 0.02 * dx
        score_base = sy_mat.abs() + 0.02 * dx_mat
        inf_score = torch.full_like(score_base, 1e6)

        used0 = torch.zeros((bsz, k_cap), dtype=torch.bool, device=dev)
        used1 = torch.zeros((bsz, k_cap), dtype=torch.bool, device=dev)
        used2 = torch.zeros((bsz, k_cap), dtype=torch.bool, device=dev)
        k_ar = torch.arange(k_cap, device=dev, dtype=torch.long).unsqueeze(0)
        b_idx = torch.arange(bsz, device=dev, dtype=torch.long)

        t_xy0: list[torch.Tensor] = []
        t_dir: list[torch.Tensor] = []
        t_txty: list[torch.Tensor] = []
        t_p: list[torch.Tensor] = []
        t_qp: list[torch.Tensor] = []
        t_q: list[torch.Tensor] = []
        t_sy: list[torch.Tensor] = []
        t_val: list[torch.Tensor] = []

        for _ in range(k_trk):
            avail = (
                trip_ok
                & (~used0[:, :, None, None])
                & (~used1[:, None, :, None])
                & (~used2[:, None, None, :])
            )
            has_k = avail.reshape(bsz, -1).sum(dim=1) > 0
            sc_k = torch.where(avail, score_base, inf_score).reshape(bsz, -1)
            best_flat = sc_k.argmin(dim=1)

            i0 = torch.div(best_flat, k_cap * k_cap, rounding_mode="floor")
            rem = best_flat % (k_cap * k_cap)
            i1 = torch.div(rem, k_cap, rounding_mode="floor")
            i2 = rem % k_cap

            used0 = used0 | ((k_ar == i0.unsqueeze(1)) & has_k.unsqueeze(1))
            used1 = used1 | ((k_ar == i1.unsqueeze(1)) & has_k.unsqueeze(1))
            used2 = used2 | ((k_ar == i2.unsqueeze(1)) & has_k.unsqueeze(1))

            p0 = xy0_k[b_idx, i0]
            p1 = xy1_k[b_idx, i1]
            p2 = xy2_k[b_idx, i2]

            sy_k = p1[:, 1] - (p0[:, 1] + alpha * (p2[:, 1] - p0[:, 1]))
            q_k = torch.where(sy_k >= 0.0, -1.0, 1.0)
            p_k = torch.clamp(float(SAGITTA_CONST_G7_GEV_MM) / sy_k.abs().clamp_min(0.042), 0.5, 2400.0)
            has_kf = has_k.float()
            p_k = p_k * has_kf
            qp_k = (q_k / p_k.clamp_min(4.0)) * has_kf

            tx_k = ((p2[:, 0] - p0[:, 0]) / dz02).clamp(-0.5, 0.5) * has_kf
            ty_k = ((-3.0 * p0[:, 1] + 4.0 * p1[:, 1] - p2[:, 1]) / (2.0 * dz01)).clamp(-0.5, 0.5) * has_kf
            inv_n = torch.rsqrt(1.0 + tx_k * tx_k + ty_k * ty_k)
            dir_k = torch.stack([tx_k * inv_n, ty_k * inv_n, inv_n], dim=-1) * has_kf.unsqueeze(-1)

            t_xy0.append(torch.where(has_k.unsqueeze(-1), p0, torch.zeros_like(p0)))
            t_dir.append(dir_k)
            t_txty.append(torch.stack([tx_k, ty_k], dim=-1))
            t_p.append(p_k)
            t_qp.append(qp_k)
            t_q.append(q_k * has_kf)
            t_sy.append(sy_k * has_kf)
            t_val.append(has_k)

        trk_xy0 = torch.stack(t_xy0, dim=1)      # (B, K, 2)
        trk_dir = torch.stack(t_dir, dim=1)      # (B, K, 3)
        trk_txty = torch.stack(t_txty, dim=1)    # (B, K, 2)
        trk_p = torch.stack(t_p, dim=1)          # (B, K)
        trk_qp = torch.stack(t_qp, dim=1)        # (B, K)
        trk_q = torch.stack(t_q, dim=1)          # (B, K)
        trk_sy = torch.stack(t_sy, dim=1)        # (B, K)
        trk_valid = torch.stack(t_val, dim=1)    # (B, K) bool
        n_inbore_trks = trk_valid.float().sum(dim=1)

        return {
            "trk_xy0": trk_xy0,
            "trk_dir": trk_dir,
            "trk_txty": trk_txty,
            "trk_p_gev": trk_p,
            "trk_qp": trk_qp,
            "trk_q": trk_q,
            "trk_sy_mm": trk_sy,
            "trk_valid": trk_valid,
            "n_inbore_trks": n_inbore_trks,
            "in_bore": in_bore,
            "non_bore": non_bore,
            "xy0_k": xy0_k,
            "v0_k": v0_k,
        }


def recompute_spec_feat_clean_3d_g7(
    spec_xy_mm: torch.Tensor,
    spec_station: torch.Tensor,
    spec_valid: torch.Tensor,
) -> torch.Tensor:
    """Gen7 Module C canonical 10D `spec_feat_clean` using exact `max(p)` leading-track selection."""
    tr = extract_top4_inbore_tracks_g7(spec_xy_mm, spec_station, spec_valid, max_tracks=4)
    has_trk = tr["trk_valid"][:, 0]
    p_gev = tr["trk_p_gev"][:, 0]
    q_over_p = tr["trk_qp"][:, 0]
    u0 = tr["trk_dir"][:, 0]
    pmu_x = p_gev * u0[:, 0]
    pmu_y = p_gev * u0[:, 1]
    n_in = tr["in_bore"].to(torch.float32).sum(dim=1) / 16.0
    n_non = tr["non_bore"].to(torch.float32).sum(dim=1) / 16.0
    return torch.stack(
        [
            has_trk.to(torch.float32),
            n_in,
            n_non,
            torch.log1p(p_gev) / 8.0,
            q_over_p,
            u0[:, 0],
            u0[:, 1],
            u0[:, 2],
            pmu_x / 100.0,
            pmu_y / 100.0,
        ],
        dim=-1,
    )


def recompute_spec_feat_clean_3d(
    spec_xy_mm: torch.Tensor,
    spec_station: torch.Tensor,
    spec_valid: torch.Tensor,
) -> torch.Tensor:
    """Compute canonical 10-dim spectrometer summary `(B, 10)` with exact Lorentz charge sign
    and Tracker-0 tangent 3D `(pmu_x, pmu_y, pmu_z)` vectorized over ALL in-bore `(st0, st1, st2)` triplets.

    Canonical layout `(B, 10)` (locked verbatim with `CleanSmearedSpectrometerEncoder` & `config.py`):
      0: `has_inbore_track` (0/1)
      1: `n_inbore_hits / 16.0`
      2: `n_nonbore_hits / 16.0`
      3: `log1p(p_mu_gev) / 8.0`
      4: `q_phys / p` [GeV^-1], where `q_phys = -sign(sagitta_y)` for `B_x = +0.57 T`
      5: `ux_T0` (Tracker-0 tangent unit vector x)
      6: `uy_T0` (Tracker-0 tangent unit vector y from `(-3*y0 + 4*y1 - y2)/(2*(z1-z0))`)
      7: `uz_T0` (Tracker-0 tangent unit vector z)
      8: `pmu_x_gev / 100.0` (3D transverse x momentum)
      9: `pmu_y_gev / 100.0` (3D transverse y momentum)
    """
    bsz, n_slots, _ = spec_xy_mm.shape
    dev = spec_xy_mm.device
    xy = spec_xy_mm.to(torch.float32)
    st = spec_station.to(torch.long)
    valid = spec_valid.to(torch.bool)

    r_bore = torch.hypot(xy[..., 0] - float(MAGNET_BORE_X_MM), xy[..., 1] - float(MAGNET_BORE_Y_MM))
    in_bore = valid & (r_bore < float(IN_BORE_R_MAX_MM))
    non_bore = valid & (r_bore > 100.0)

    # Gather up to K=min(n_slots, 16) closest-to-bore in-bore hits per station and search ALL triplets
    k_cap = min(n_slots, 16)
    big = torch.full_like(r_bore, 1e6)
    b_arange = torch.arange(bsz, device=dev).unsqueeze(1)
    st_xy: list[torch.Tensor] = []
    st_val: list[torch.Tensor] = []
    for s_id in (0, 1, 2):
        m_s = in_bore & (st == s_id)
        r_s = torch.where(m_s, r_bore, big)
        _, top_idx = torch.topk(r_s, k=k_cap, dim=1, largest=False)  # (B, K)
        st_xy.append(xy[b_arange, top_idx])   # (B, K, 2)
        st_val.append(m_s[b_arange, top_idx]) # (B, K)

    xy0_k, xy1_k, xy2_k = st_xy[0], st_xy[1], st_xy[2]
    v0_k, v1_k, v2_k = st_val[0], st_val[1], st_val[2]

    z0, z1, z2 = TRACKER_Z_MM
    alpha = float((z1 - z0) / (z2 - z0))  # 0.5

    # Vectorized search over all (i0, i1, i2) in K x K x K (<= 4096 triplets, zero host syncs!)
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
    flat_score = score.reshape(bsz, -1)
    best_flat = flat_score.argmin(dim=1)  # (B,)
    has_trk = trip_ok.reshape(bsz, -1).any(dim=1)

    i0 = torch.div(best_flat, k_cap * k_cap, rounding_mode="floor")
    rem = best_flat % (k_cap * k_cap)
    i1 = torch.div(rem, k_cap, rounding_mode="floor")
    i2 = rem % k_cap

    b_idx = torch.arange(bsz, device=dev)
    xy0 = xy0_k[b_idx, i0]
    xy1 = xy1_k[b_idx, i1]
    xy2 = xy2_k[b_idx, i2]

    y1_pred_b = xy0[:, 1] + alpha * (xy2[:, 1] - xy0[:, 1])
    sagitta_y = xy1[:, 1] - y1_pred_b

    sy_safe = torch.where(sagitta_y.abs() < 0.042, torch.where(sagitta_y >= 0, 0.042, -0.042), sagitta_y)
    p_gev = torch.clamp(float(SAGITTA_CONST_GEV_MM) / sy_safe.abs(), max=2400.0)
    # Exact Lorentz sign for B_x = +0.57 T: F = q (v x B) = +q v_z B_x y_hat => s_y = -C * q_phys / p => q_phys = -sign(s_y)!
    q_phys = torch.where(sagitta_y >= 0.0, -1.0, 1.0)
    p_gev = torch.where(has_trk, p_gev, torch.zeros_like(p_gev))
    q_over_p = torch.where(has_trk, q_phys / p_gev.clamp_min(4.0), torch.zeros_like(p_gev))

    # Exact Tracker-0 tangent direction: straight-line X & exact parabolic entry tangent ty_T0
    dz02 = float(z2 - z0)
    dz01 = float(z1 - z0)
    tx_t0 = (xy2[:, 0] - xy0[:, 0]) / dz02
    ty_t0 = (-3.0 * xy0[:, 1] + 4.0 * xy1[:, 1] - xy2[:, 1]) / (2.0 * dz01)
    norm_dir = torch.sqrt(1.0 + tx_t0 * tx_t0 + ty_t0 * ty_t0).clamp_min(1.0)
    ux = torch.where(has_trk, tx_t0 / norm_dir, torch.zeros_like(tx_t0))
    uy = torch.where(has_trk, ty_t0 / norm_dir, torch.zeros_like(ty_t0))
    uz = torch.where(has_trk, 1.0 / norm_dir, torch.zeros_like(tx_t0))

    pmu_x = p_gev * ux
    pmu_y = p_gev * uy

    n_in = in_bore.to(torch.float32).sum(dim=1) / 16.0
    n_non = non_bore.to(torch.float32).sum(dim=1) / 16.0
    feat = torch.stack(
        [
            has_trk.to(torch.float32),
            n_in,
            n_non,
            torch.log1p(p_gev) / 8.0,
            q_over_p,
            ux,
            uy,
            uz,
            pmu_x / 100.0,
            pmu_y / 100.0,
        ],
        dim=-1,
    )
    return feat


class DifferentiablePinpointDigitizer(nn.Module):
    """Layer 0: Provenance single-sat guard, 17/580um SCT smear + 0.1mm dedup, Renyi 3rd-PE time,
    full 16,489-hit Poisson PixDark + asymmetric e/h Birks.
    """

    def __init__(
        self,
        *,
        sipm_npix: float = SIPM_NPIX,
        tau_scint_ns: float = BC408_TAU_SCINT_NS,
        time_thr_pe: int = 3,
        tts_ns: float = SIPM_TTS_NS,
        sct_sigma_x_mm: float = TRACKER_SIGMA_X_MM,
        sct_sigma_y_mm: float = TRACKER_SIGMA_Y_MM,
        sct_dedup_radius_mm: float = 0.1,
        enforce_sct_smearing: bool = True,
        enable_renyi_time_cleanse: bool = True,
        input_already_saturated: bool = False,
        input_already_has_enc: bool = False,
        gen7_spec_mode: str = "legacy_32",
    ) -> None:
        super().__init__()
        self.sipm_npix = float(sipm_npix)
        self.tau_scint_ns = float(tau_scint_ns)
        self.time_thr_pe = int(time_thr_pe)
        self.tts_ns = float(tts_ns)
        self.sct_sigma_x_mm = float(sct_sigma_x_mm)
        self.sct_sigma_y_mm = float(sct_sigma_y_mm)
        self.sct_dedup_radius_mm = float(sct_dedup_radius_mm)
        self.enforce_sct_smearing = bool(enforce_sct_smearing)
        self.enable_renyi_time_cleanse = bool(enable_renyi_time_cleanse)
        self.input_already_saturated = bool(input_already_saturated)
        self.input_already_has_enc = bool(input_already_has_enc)
        self.gen7_spec_mode = str(gen7_spec_mode)

    def _renyi_3rd_pe_time(
        self,
        time_ns: torch.Tensor,
        pe_sat: torch.Tensor,
        prov_48a: torch.Tensor,
        already_walk_stripped: torch.Tensor,
        tts_scale: torch.Tensor | float,
        *,
        eval_canonical: bool,
        gen: torch.Generator | None,
    ) -> torch.Tensor:
        """Apply Renyi 3rd-PE order-statistics timing (ScintSD.cc:353-382) ONLY on `dbbdb51`
        (`mc_provenance_id == 0`), preserving `48a9e3d` (`prov == 1`) 3rd-PE timing untouched!
        Uses `-0.95 ns` threshold to preserve valid tiny negative jitter while rejecting `-1.0/-10.0` sentinels.
        """
        n_eff = pe_sat.clamp_min(float(self.time_thr_pe))
        valid_t = (pe_sat >= float(self.time_thr_pe)) & torch.isfinite(time_ns) & (time_ns > -0.95)
        if eval_canonical:
            # If C++ already subtracted 1st-PE walk tau/N (R3 cache on dbbdb51), add full 3-PE walk;
            # otherwise add excess (2nd + 3rd PE) walk above raw 1st-PE hitTime.
            w_first = torch.where(already_walk_stripped, self.tau_scint_ns / n_eff, torch.zeros_like(n_eff))
            delta_walk = w_first + self.tau_scint_ns * (
                1.0 / (n_eff - 1.0).clamp_min(1.0) + 1.0 / (n_eff - 2.0).clamp_min(1.0)
            )
            t_dbb = time_ns + delta_walk
            t_48a = time_ns
        else:
            # Differentiable reparameterized Renyi exponential spacings + Gaussian TTS jitter
            u0 = _rand_like_seeded(n_eff, gen).clamp(1e-6, 1.0 - 1e-6)
            u1 = _rand_like_seeded(n_eff, gen).clamp(1e-6, 1.0 - 1e-6)
            u2 = _rand_like_seeded(n_eff, gen).clamp(1e-6, 1.0 - 1e-6)
            e0 = -torch.log(u0) * (self.tau_scint_ns / n_eff)
            e1 = -torch.log(u1) * (self.tau_scint_ns / (n_eff - 1.0).clamp_min(1.0))
            e2 = -torch.log(u2) * (self.tau_scint_ns / (n_eff - 2.0).clamp_min(1.0))
            jitter = _randn_like_seeded(n_eff, gen) * (self.tts_ns * tts_scale)
            # Do NOT double-subtract tau/N when R3 C++ extractor already stripped 1st-PE walk!
            t0_est = torch.where(already_walk_stripped, time_ns, time_ns - self.tau_scint_ns / n_eff)
            t_dbb = t0_est + e0 + e1 + e2 + jitter
            # On 48a9e3d (already has 3rd-PE Renyi + 0.15 ns TTS), apply ONLY excess nuisance TTS if > 1.0
            tts_t = torch.as_tensor(tts_scale, device=n_eff.device, dtype=n_eff.dtype)
            excess_tts = self.tts_ns * torch.sqrt((tts_t * tts_t - 1.0).clamp_min(0.0))
            t_48a = time_ns + _randn_like_seeded(n_eff, gen) * excess_tts

        t_new = torch.where(prov_48a, t_48a, t_dbb)
        return torch.where(valid_t, t_new, torch.full_like(time_ns, -10.0))

    def _apply_calorimeter_response(
        self,
        pe_in: torch.Tensor,
        time_in: torch.Tensor,
        prov_48a: torch.Tensor,
        already_sat: torch.Tensor,
        nu_birks: torch.Tensor | None,
        nu_eh: torch.Tensor | None,
        nu_escale: torch.Tensor | None,
        nu_tts: torch.Tensor | None,
        nu_dark: torch.Tensor | None,
        *,
        eval_canonical: bool,
        gen: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Provenance-guarded single SiPM saturation + asymmetric e/h Birks + Renyi 3rd-PE timing."""
        pe = pe_in.to(torch.float32)
        tm = time_in.to(torch.float32)

        if nu_birks is not None and nu_eh is not None and nu_escale is not None:
            # Invert single saturation smoothly so nuisance scale acts in physical linear PE space
            frac = (pe / self.sipm_npix).clamp(0.0, 0.998)
            pe_lin = torch.where(already_sat, -self.sipm_npix * torch.log1p(-frac), pe)
            # Asymmetric e/h Birks quenching: higher-dE/dx hadronic/low-PE tails suffer stronger quenching
            had_proxy = torch.sigmoid((200.0 - pe_lin) / 100.0)
            log_gain = 0.05 * nu_escale - 0.08 * nu_birks - 0.06 * nu_eh * had_proxy
            pe_lin_pert = (pe_lin * torch.exp(log_gain)).clamp_min(0.0)
            if nu_dark is not None:
                # Differentiable low-PE SiPM dark-count baseline shift for INFERNO-v2 nu_det[:, 4]
                pe_lin_pert = (pe_lin_pert + 0.5 * nu_dark * torch.sigmoid((15.0 - pe_lin) / 5.0)).clamp_min(0.0)
            pe_sat = self.sipm_npix * (1.0 - torch.exp(-pe_lin_pert / self.sipm_npix))
            # If already_sat and all PE nuisances == 0, keep exact input to avoid rounding drift near 14,400 PE
            nu_mag = nu_birks.abs() + nu_eh.abs() + nu_escale.abs() + (nu_dark.abs() if nu_dark is not None else 0.0)
            nu_zero = nu_mag < 1e-12
            pe_out = torch.where(already_sat & nu_zero, pe, pe_sat)
        else:
            # Canonical path: apply single SiPM saturation ONLY to unsaturated inputs!
            pe_sat_once = self.sipm_npix * (1.0 - torch.exp(-pe.clamp_min(0.0) / self.sipm_npix))
            pe_out = torch.where(already_sat, pe, pe_sat_once)

        if self.enable_renyi_time_cleanse:
            tts_scale = torch.exp(0.25 * nu_tts) if nu_tts is not None else 1.0
            tm_out = self._renyi_3rd_pe_time(
                tm,
                pe_out,
                prov_48a,
                already_sat & (~prov_48a),
                tts_scale,
                eval_canonical=eval_canonical,
                gen=gen,
            )
        else:
            tm_out = tm
        return pe_out, tm_out

    def forward(
        self,
        batch: Gen6ObservableBatch,
        nu_det: torch.Tensor | None = None,   # (B, 6) [birks, eh, escale, tts, dark, sct]
        *,
        eval_canonical: bool = True,
        rng_seed: int | None = None,
    ) -> Gen6ObservableBatch:
        assert_pure_observable_batch(batch)
        out: dict[str, Any] = dict(batch)

        # Infer batch size & device from any present batch tensor
        ref_t: torch.Tensor | None = None
        for k in ("o_route", "spec_xy_mm", "scint_pe_grid", "regime_obs_id", "mc_provenance_id", "bar_cu_seqlens"):
            if k in batch and isinstance(batch[k], torch.Tensor):
                ref_t = batch[k]
                break
        if ref_t is None:
            return out  # type: ignore[return-value]

        device = ref_t.device
        if "o_route" in batch:
            bsz = int(batch["o_route"].shape[0])
        elif "spec_xy_mm" in batch:
            bsz = int(batch["spec_xy_mm"].shape[0])
        elif "scint_pe_grid" in batch:
            bsz = int(batch["scint_pe_grid"].shape[0])
        elif "bar_cu_seqlens" in batch:
            bsz = int(batch["bar_cu_seqlens"].shape[0]) - 1
        else:
            bsz = int(ref_t.shape[0])

        gen = _make_torch_generator(device, rng_seed)

        if "mc_provenance_id" in batch:
            prov_ev = batch["mc_provenance_id"].to(device=device, dtype=torch.long) >= 1
        else:
            prov_ev = torch.full((bsz,), self.input_already_saturated, device=device, dtype=torch.bool)

        # Separate single-sat & single-ENC guards from mc_provenance_id so cached dbbdb51 R3 shards
        # (bar_pe_is_saturated=True, pix_enc_applied_e=10.0) NEVER double-saturate or double-ENC!
        if "bar_pe_is_saturated" in batch:
            sat_ev = batch["bar_pe_is_saturated"].to(device=device, dtype=torch.bool) | prov_ev
            if self.input_already_saturated:
                sat_ev = torch.ones_like(sat_ev)
        else:
            sat_ev = prov_ev | torch.full((bsz,), self.input_already_saturated, device=device, dtype=torch.bool)

        if "pix_enc_applied_e" in batch:
            enc_ev = (batch["pix_enc_applied_e"].to(device=device, dtype=torch.float32) >= PIXEL_BASE_ENC_E_48A9E3D - 1e-3) | prov_ev
            if self.input_already_has_enc:
                enc_ev = torch.ones_like(enc_ev)
        else:
            enc_ev = prov_ev | torch.full((bsz,), self.input_already_has_enc, device=device, dtype=torch.bool)

        if nu_det is not None:
            nu = nu_det.to(device=device, dtype=torch.float32)
            if nu.ndim == 1:
                nu = nu.unsqueeze(0).expand(bsz, -1)
        else:
            nu = None

        # 1. Calorimeter CSR path (`bar_pe_sat`, `bar_time_ns`, `bar_cu_seqlens`)
        digitized_csr = False
        if "bar_pe_sat" in batch and "bar_time_ns" in batch:
            bar_pe = batch["bar_pe_sat"]
            bar_tm = batch["bar_time_ns"]
            n_bars = int(bar_pe.shape[0])
            if n_bars > 0:
                if "bar_cu_seqlens" in batch:
                    cu = batch["bar_cu_seqlens"].to(device=device, dtype=torch.long)
                    counts = (cu[1:] - cu[:-1]).clamp_min(0)
                    ev_id = torch.repeat_interleave(
                        torch.arange(bsz, device=device), counts, output_size=n_bars
                    )
                else:
                    ev_id = torch.zeros(n_bars, device=device, dtype=torch.long)
                prov_b = prov_ev[ev_id]
                sat_b = sat_ev[ev_id]
                nb = nu[ev_id, 0] if nu is not None else None
                ne = nu[ev_id, 1] if nu is not None else None
                ns = nu[ev_id, 2] if nu is not None else None
                nt = nu[ev_id, 3] if nu is not None else None
                nd = nu[ev_id, 4] if nu is not None else None
                pe_new, tm_new = self._apply_calorimeter_response(
                    bar_pe, bar_tm, prov_b, sat_b, nb, ne, ns, nt, nd, eval_canonical=eval_canonical, gen=gen
                )
                out["bar_pe_sat"] = pe_new
                out["bar_time_ns"] = tm_new
                out["bar_pe_is_saturated"] = torch.ones((bsz,), device=device, dtype=torch.bool)
                digitized_csr = True

        # 2. Calorimeter dense grid path: derive directly from digitized CSR if both present (zero RNG desync!)
        if "scint_pe_grid" in batch:
            has_tm_grid = "scint_time_grid" in batch
            if digitized_csr and "bar_station" in batch and "bar_view_idx" in batch and "bar_cu_seqlens" in batch:
                enc_mode = str(batch.get("bar_view_idx_encoding", "linear40"))
                enc_lit = "bit6" if enc_mode == "bit6" else "linear40"
                if has_tm_grid:
                    from analysis.flavour.gen6.data_pipeline import scatter_bar_csr_to_dense_3d

                    pe_g_new, tm_g_new, val_g_new = scatter_bar_csr_to_dense_3d(
                        out["bar_pe_sat"],
                        out["bar_time_ns"],
                        batch["bar_station"],
                        batch["bar_view_idx"],
                        batch["bar_cu_seqlens"],
                        view_idx_encoding=enc_lit,
                    )
                    out["scint_pe_grid"] = pe_g_new
                    out["scint_time_grid"] = tm_g_new
                    out["scint_valid_grid"] = val_g_new
                else:
                    from analysis.flavour.gen6.data_pipeline import scatter_bar_csr_to_pe_valid_3d

                    pe_g_new, val_g_new = scatter_bar_csr_to_pe_valid_3d(
                        out["bar_pe_sat"],
                        batch["bar_station"],
                        batch["bar_view_idx"],
                        batch["bar_cu_seqlens"],
                        view_idx_encoding=enc_lit,
                    )
                    out["scint_pe_grid"] = pe_g_new
                    out["scint_valid_grid"] = val_g_new
            else:
                g_pe = batch["scint_pe_grid"]
                g_tm = batch["scint_time_grid"] if has_tm_grid else torch.zeros_like(g_pe)
                prov_g = prov_ev.view(bsz, 1, 1, 1).expand_as(g_pe)
                sat_g = sat_ev.view(bsz, 1, 1, 1).expand_as(g_pe)
                nb = nu[:, 0].view(bsz, 1, 1, 1).expand_as(g_pe) if nu is not None else None
                ne = nu[:, 1].view(bsz, 1, 1, 1).expand_as(g_pe) if nu is not None else None
                ns = nu[:, 2].view(bsz, 1, 1, 1).expand_as(g_pe) if nu is not None else None
                nt = nu[:, 3].view(bsz, 1, 1, 1).expand_as(g_pe) if nu is not None else None
                nd = nu[:, 4].view(bsz, 1, 1, 1).expand_as(g_pe) if nu is not None else None
                pe_g_new, tm_g_new = self._apply_calorimeter_response(
                    g_pe, g_tm, prov_g, sat_g, nb, ne, ns, nt, nd, eval_canonical=eval_canonical, gen=gen
                )
                if "scint_valid_grid" in batch:
                    v_g = batch["scint_valid_grid"].to(torch.bool)
                    pe_g_new = torch.where(v_g, pe_g_new, torch.zeros_like(pe_g_new))
                    tm_g_new = torch.where(v_g, tm_g_new, torch.full_like(tm_g_new, -10.0))
                out["scint_pe_grid"] = pe_g_new
                if has_tm_grid:
                    out["scint_time_grid"] = tm_g_new

        # 3. Silicon single-ENC guard + differentiable nu_det[:, 4] dark baseline modulation
        if "cl_morph_feat" in batch:
            morph = batch["cl_morph_feat"]
            n_cl = int(morph.shape[0])
            need_enc = (not self.input_already_has_enc) and (not eval_canonical)
            need_dark_nu = nu is not None
            if n_cl > 0 and (need_enc or need_dark_nu) and "batch_cl_ptr" in batch:
                morph_new = morph.clone()
                cl_ptr = batch["batch_cl_ptr"].to(device=device, dtype=torch.long)
                n_act = int(cl_ptr.shape[0]) - 1
                counts = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
                if "active_si_idx" in batch:
                    ev_ids_act = batch["active_si_idx"].to(device=device, dtype=torch.long)
                else:
                    ev_ids_act = torch.arange(min(n_act, bsz), device=device, dtype=torch.long)
                cl_ev = torch.repeat_interleave(
                    ev_ids_act[:n_act], counts, output_size=n_cl
                ).clamp(0, max(bsz - 1, 0))
                if need_enc:
                    already_enc = enc_ev[cl_ev]
                    enc_mip = PIXEL_BASE_ENC_E_48A9E3D / PIXEL_ELECTRONS_PER_MIP
                    noise = _randn_like_seeded(morph_new[:, 5], gen) * enc_mip
                    morph_new[:, 5] = torch.where(already_enc, morph_new[:, 5], (morph_new[:, 5] + noise).clamp_min(0.0))
                if nu is not None:
                    nu_d_cl = nu[cl_ev, 4]
                    low_e_gate = torch.sigmoid((0.35 - morph_new[:, 5]) / 0.08)
                    morph_new[:, 5] = (morph_new[:, 5] + 0.015 * nu_d_cl * low_e_gate).clamp_min(0.0)
                out["cl_morph_feat"] = morph_new
                if need_enc:
                    out["pix_enc_applied_e"] = torch.full((bsz,), PIXEL_BASE_ENC_E_48A9E3D, device=device, dtype=torch.float32)

        # 4. Spectrometer 0.1 mm same-station dedup + 17/580 um SCT smearing + canonical 3D pmu_xyz update
        if "spec_xy_mm" in batch and "spec_station" in batch and "spec_valid" in batch:
            use_g7_spec = (self.gen7_spec_mode == "stratified_96_multitrk") or (
                int(batch["spec_xy_mm"].shape[1]) > 32
            )
            if use_g7_spec:
                s_xy, s_st, s_val = dedup_spectrometer_hits_0p1mm_stratified(
                    batch["spec_xy_mm"],
                    batch["spec_station"],
                    batch["spec_valid"],
                    radius_mm=self.sct_dedup_radius_mm,
                )
            else:
                s_xy, s_st, s_val = dedup_spectrometer_hits_0p1mm(
                    batch["spec_xy_mm"],
                    batch["spec_station"],
                    batch["spec_valid"],
                    radius_mm=self.sct_dedup_radius_mm,
                )
            if self.enforce_sct_smearing:
                sct_mult = torch.exp(0.15 * nu[:, 5]).view(bsz, 1, 1) if nu is not None else 1.0
                if eval_canonical and gen is None:
                    # Bit-identical, single-event i.i.d. canonical SCT smearing (no cross-batch RNG coupling!)
                    eps_xy = _deterministic_iid_randn_from_tensor(s_xy, salt=20260601)
                else:
                    eps_xy = _randn_like_seeded(s_xy.to(torch.float32), gen)
                sig_xy = torch.tensor(
                    [self.sct_sigma_x_mm, self.sct_sigma_y_mm],
                    device=device,
                    dtype=torch.float32,
                ).view(1, 1, 2)
                s_xy_smeared = s_xy.to(torch.float32) + eps_xy * sig_xy * sct_mult
                s_xy = torch.where(s_val.unsqueeze(-1), s_xy_smeared, torch.zeros_like(s_xy_smeared))
            out["spec_xy_mm"] = s_xy
            out["spec_station"] = s_st
            out["spec_valid"] = s_val
            if use_g7_spec:
                out["spec_feat_clean"] = recompute_spec_feat_clean_3d_g7(s_xy, s_st, s_val)
            else:
                out["spec_feat_clean"] = recompute_spec_feat_clean_3d(s_xy, s_st, s_val)

            # Sync post-smearing spectrometer columns in global_feat_clean & Gen7 o_route/regime_obs_id
            is_g7_routed = ("first_real_st" in out) or ("has_vtx_si_obs" in out)
            if use_g7_spec or is_g7_routed:
                sf_new = out["spec_feat_clean"].to(torch.float32)
                if "global_feat_clean" in out:
                    gf = out["global_feat_clean"].clone()
                    gf[:, 18] = sf_new[:, 0]
                    gf[:, 19] = sf_new[:, 3]
                    gf[:, 20] = sf_new[:, 4]
                    out["global_feat_clean"] = gf
                if is_g7_routed and "o_route" in out:
                    o_r = out["o_route"].clone()
                    has_f30 = o_r[:, 0] > 0.5
                    has_interm = o_r[:, 1] > 0.5
                    has_inb = sf_new[:, 0] > 0.5
                    has_scint_only = (~has_f30) & (~has_interm) & (~has_inb)
                    o_r[:, 2] = has_scint_only.to(o_r.dtype)
                    o_r[:, 3] = has_inb.to(o_r.dtype)
                    out["o_route"] = o_r
                    out["regime_obs_id"] = torch.where(
                        has_f30,
                        torch.zeros((bsz,), device=device, dtype=torch.int64),
                        torch.where(
                            has_inb,
                            torch.full((bsz,), 3, device=device, dtype=torch.int64),
                            torch.where(
                                has_interm,
                                torch.ones((bsz,), device=device, dtype=torch.int64),
                                torch.full((bsz,), 2, device=device, dtype=torch.int64),
                            ),
                        ),
                    )

        return out  # type: ignore[return-value]


class DiffCMOSSensorAugmentor(nn.Module):
    """P0-PixD (0 deploy params, ~1.1 ms/step): Exact PixelSD.cc 3x3 erf diffusion + same-PixelUID
    linear 2x-MIP superposition + ENC + straight-through threshold + Poisson PixDark.

    PROVENANCE GUARD: reads `batch['sim_diffusion_um']` and injects ONLY quadrature excess
    `delta_sigma = sqrt(max(0, sigma_target^2 - sim_diffusion_um^2))`; strictly no-op when
    `sigma_target <= sim_diffusion_um` (prevents double-diffusion inflation to 4.24 um on 48a9e3d).
    """

    def __init__(
        self,
        *,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
        thr_mip: float = PIXEL_THR_MIP,
        ste_temp_mip: float = 0.02,
    ) -> None:
        super().__init__()
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)
        self.thr_mip = float(thr_mip)
        self.ste_temp_mip = float(ste_temp_mip)

    def compute_erf_3x3_kernel(
        self,
        u_x_mm: torch.Tensor,
        u_y_mm: torch.Tensor,
        sigma_um: torch.Tensor | float,
    ) -> torch.Tensor:
        """Exact `48a9e3d:PixelSD.cc:142-167` normalized 3x3 Gaussian `erf` charge-sharing kernel.

        Args:
            u_x_mm: `(...,)` hit X position within host pixel `[0, pitch_x_mm]`, center `0.5 * pitch_x_mm`.
            u_y_mm: `(...,)` hit Y position within host pixel `[0, pitch_y_mm]`, center `0.5 * pitch_y_mm`.
            sigma_um: scalar or broadcastable tensor of lateral diffusion sigma in micrometers.

        Returns:
            `(..., 3, 3)` normalized charge fractions `[dr+1, dc+1]` summing strictly to `1.0`
            (with `dr, dc in {-1, 0, +1}`).
        """
        ux = u_x_mm.to(torch.float64)
        uy = u_y_mm.to(torch.float64)
        sig_mm = torch.as_tensor(sigma_um, device=ux.device, dtype=torch.float64) * 1e-3
        # Broadcast to match ux
        while sig_mm.ndim < ux.ndim:
            sig_mm = sig_mm.unsqueeze(-1)
        is_zero = sig_mm <= 1e-12
        inv_sqrt2_sig = 1.0 / (math.sqrt(2.0) * sig_mm.clamp_min(1e-9))

        d_vals = torch.tensor([-1.0, 0.0, 1.0], device=ux.device, dtype=torch.float64)
        x0 = d_vals * self.pitch_x_mm - ux.unsqueeze(-1)
        x1 = x0 + self.pitch_x_mm
        wx = 0.5 * (
            torch.special.erf(x1 * inv_sqrt2_sig.unsqueeze(-1))
            - torch.special.erf(x0 * inv_sqrt2_sig.unsqueeze(-1))
        )
        y0 = d_vals * self.pitch_y_mm - uy.unsqueeze(-1)
        y1 = y0 + self.pitch_y_mm
        wy = 0.5 * (
            torch.special.erf(y1 * inv_sqrt2_sig.unsqueeze(-1))
            - torch.special.erf(y0 * inv_sqrt2_sig.unsqueeze(-1))
        )
        # PixelSD.cc:157-161 exact outer product normalized by (sumWx * sumWy)
        kernel = wy.unsqueeze(-1) * wx.unsqueeze(-2)  # (..., 3 [dr], 3 [dc])
        norm = (wx.sum(dim=-1) * wy.sum(dim=-1)).unsqueeze(-1).unsqueeze(-1)
        kernel = kernel / norm.clamp_min(1e-12)

        # Zero-sigma limit: exact Kronecker delta at center pixel (dr=0, dc=0)
        delta = torch.zeros((3, 3), device=ux.device, dtype=torch.float64)
        delta[1, 1] = 1.0
        kernel = torch.where(is_zero.unsqueeze(-1).unsqueeze(-1), delta, kernel)
        return kernel.to(u_x_mm.dtype)

    @staticmethod
    def superpose_same_pixel_uid(
        plane: torch.Tensor,
        row: torch.Tensor,
        col: torch.Tensor,
        q_mip: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `PixelSD.cc:124-136` same-`PixelUID` linear charge superposition (`~2x MIP`)."""
        if plane.numel() == 0:
            return plane, row, col, q_mip
        p64 = plane.to(torch.int64)
        r64 = row.to(torch.int64)
        c64 = col.to(torch.int64)
        uid = p64 * int(PIXEL_TOTAL_PER_LAYER) + r64 * int(PIXEL_NX) + c64
        uniq_uid, inv = torch.unique(uid, sorted=True, return_inverse=True)
        q_sum = torch.zeros(uniq_uid.shape[0], device=q_mip.device, dtype=q_mip.dtype)
        q_sum.scatter_add_(0, inv, q_mip)
        u_plane = (uniq_uid // int(PIXEL_TOTAL_PER_LAYER)).to(plane.dtype)
        rem = uniq_uid % int(PIXEL_TOTAL_PER_LAYER)
        u_row = (rem // int(PIXEL_NX)).to(row.dtype)
        u_col = (rem % int(PIXEL_NX)).to(col.dtype)
        return u_plane, u_row, u_col, q_sum

    def forward(
        self,
        batch: Gen6ObservableBatch,
        *,
        sigma_target_um: torch.Tensor | float | None = None,
        enc_electrons: torch.Tensor | float | None = None,
        dark_rate: torch.Tensor | float | None = None,
        rng_seed: int | None = None,
    ) -> Gen6ObservableBatch:
        assert_pure_observable_batch(batch)
        out: dict[str, Any] = dict(batch)

        if "cl_morph_feat" not in batch or "cl_plane" not in batch:
            return out  # type: ignore[return-value]

        morph = batch["cl_morph_feat"]
        n_cl = int(morph.shape[0])
        device = morph.device
        gen = _make_torch_generator(device, rng_seed)

        # Determine per-event `sim_diffusion_um` and provenance guard
        if "sim_diffusion_um" in batch:
            sim_diff_ev = batch["sim_diffusion_um"].to(device=device, dtype=torch.float32)
            bsz = int(sim_diff_ev.shape[0])
        elif "o_route" in batch:
            bsz = int(batch["o_route"].shape[0])
            sim_diff_ev = torch.zeros(bsz, device=device, dtype=torch.float32)
        else:
            bsz = int(batch["batch_cl_ptr"].shape[0]) - 1 if "batch_cl_ptr" in batch else 1
            sim_diff_ev = torch.zeros(bsz, device=device, dtype=torch.float32)

        if sigma_target_um is None:
            if self.training:
                sig_tgt_ev = _rand_like_seeded(sim_diff_ev, gen) * 5.0
            else:
                sig_tgt_ev = sim_diff_ev
        else:
            sig_tgt_ev = torch.as_tensor(sigma_target_um, device=device, dtype=torch.float32)
            if sig_tgt_ev.ndim == 0:
                sig_tgt_ev = sig_tgt_ev.expand(bsz)

        # PROVENANCE GUARD: quadrature excess ONLY; strictly 0 when sigma_target <= sim_diffusion_um!
        excess_var_ev = (sig_tgt_ev * sig_tgt_ev - sim_diff_ev * sim_diff_ev).clamp_min(0.0)
        delta_sig_ev = torch.sqrt(excess_var_ev)

        if "pix_enc_applied_e" in batch:
            base_enc_ev = batch["pix_enc_applied_e"].to(device=device, dtype=torch.float32)
        elif "mc_provenance_id" in batch:
            base_enc_ev = torch.where(
                batch["mc_provenance_id"].to(device=device, dtype=torch.long) >= 1,
                torch.full((bsz,), PIXEL_BASE_ENC_E_48A9E3D, device=device, dtype=torch.float32),
                torch.zeros(bsz, device=device, dtype=torch.float32),
            )
        else:
            base_enc_ev = torch.zeros(bsz, device=device, dtype=torch.float32)

        if enc_electrons is None:
            delta_enc_ev = torch.zeros(bsz, device=device, dtype=torch.float32)
        else:
            enc_tgt = torch.as_tensor(enc_electrons, device=device, dtype=torch.float32)
            if enc_tgt.ndim == 0:
                enc_tgt = enc_tgt.expand(bsz)
            delta_enc_ev = torch.sqrt((enc_tgt * enc_tgt - base_enc_ev * base_enc_ev).clamp_min(0.0))

        # Map event-level guards to cluster level
        if n_cl > 0:
            if "batch_cl_ptr" in batch:
                cl_ptr = batch["batch_cl_ptr"].to(device=device, dtype=torch.long)
                n_act = int(cl_ptr.shape[0]) - 1
                counts = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
                if "active_si_idx" in batch:
                    act_ev = batch["active_si_idx"].to(device=device, dtype=torch.long)[:n_act]
                else:
                    act_ev = torch.arange(n_act, device=device, dtype=torch.long).clamp_max(max(bsz - 1, 0))
                cl_ev = torch.repeat_interleave(act_ev, counts, output_size=n_cl)
                cl_slot_ev = torch.repeat_interleave(
                    torch.arange(n_act, device=device, dtype=torch.long), counts, output_size=n_cl
                )
            else:
                n_act = bsz
                cl_ev = torch.zeros(n_cl, device=device, dtype=torch.long)
                cl_slot_ev = torch.zeros(n_cl, device=device, dtype=torch.long)

            d_sig_cl = delta_sig_ev[cl_ev]   # (N_cl,)
            d_enc_cl = delta_enc_ev[cl_ev]   # (N_cl,)
            orig_packed = torch.round(morph[:, 7]).to(torch.int64)
            n_pix_orig = torch.where(orig_packed >= 32, orig_packed & 0x1F, orig_packed).clamp_min(1)
            is_1pix = n_pix_orig <= 1
            active_diff = (d_sig_cl > 1e-6) & is_1pix
            active_enc = (d_enc_cl > 1e-6) & is_1pix
            active_any = active_diff | active_enc

            # Evaluate exact 3x3 erf kernel for each cluster (exact Kronecker delta where d_sig_cl == 0!)
            u_x = _rand_like_seeded(d_sig_cl, gen) * self.pitch_x_mm
            u_y = _rand_like_seeded(d_sig_cl, gen) * self.pitch_y_mm
            kern = self.compute_erf_3x3_kernel(u_x, u_y, d_sig_cl)  # (N_cl, 3, 3)

            # Spread charge into 3x3 neighborhood + excess ENC + straight-through 100 e- threshold
            edep_orig = morph[:, 5]
            q_3x3 = edep_orig.view(n_cl, 1, 1) * kern  # (N_cl, 3, 3)
            enc_mip_cl = d_enc_cl / PIXEL_ELECTRONS_PER_MIP
            q_3x3_noisy = q_3x3 + _randn_like_seeded(q_3x3, gen) * enc_mip_cl.view(n_cl, 1, 1)
            hard_keep = (q_3x3_noisy >= self.thr_mip).to(q_3x3.dtype)
            soft_keep = torch.sigmoid((q_3x3_noisy - self.thr_mip) / self.ste_temp_mip)
            ste_keep = hard_keep + (soft_keep - soft_keep.detach())
            q_3x3_kept = q_3x3_noisy.clamp_min(0.0) * ste_keep

            # Same-PixelUID linear superposition across overlapping active 3x3 stamps (PixelSD.cc:124-136)
            # Assign combined pixel charge to highest-charge owner (strictly conserves total charge!).
            d_vals = torch.tensor([-1, 0, 1], device=device, dtype=torch.int64)
            dr_off = d_vals.view(1, 3, 1).expand(n_cl, 3, 3)
            dc_off = d_vals.view(1, 1, 3).expand(n_cl, 3, 3)
            if "cl_peak_row" in batch and "cl_peak_col" in batch:
                abs_row = (batch["cl_peak_row"].to(torch.int64).view(n_cl, 1, 1) + dr_off).clamp(0, PIXEL_NY - 1)
                abs_col = (batch["cl_peak_col"].to(torch.int64).view(n_cl, 1, 1) + dc_off).clamp(0, PIXEL_NX - 1)
                abs_pl = batch["cl_plane"].to(torch.int64).view(n_cl, 1, 1).expand(n_cl, 3, 3)
                ev_exp = cl_slot_ev.view(n_cl, 1, 1).expand(n_cl, 3, 3)
                flat_uid = (
                    ((ev_exp * 15 + abs_pl) * int(PIXEL_NY) + abs_row) * int(PIXEL_NX) + abs_col
                ).reshape(-1)
                flat_q = torch.where(active_any.view(n_cl, 1, 1).expand(n_cl, 3, 3), q_3x3_kept, torch.zeros_like(q_3x3_kept)).reshape(-1)
                pos_idx_f = torch.nonzero(flat_q > 0.0, as_tuple=False).squeeze(-1)
                if pos_idx_f.numel() > 0:
                    pos_uid = flat_uid[pos_idx_f]
                    pos_q = flat_q[pos_idx_f]
                    # Sort by (uid asc, q desc) so first occurrence of each uid is the strongest owner
                    order_q = torch.argsort(pos_q, descending=True, stable=True)
                    pos_idx_s = pos_idx_f[order_q]
                    pos_uid_s = pos_uid[order_q]
                    pos_q_s = pos_q[order_q]
                    order_u = torch.argsort(pos_uid_s, stable=True)
                    pos_idx_u = pos_idx_s[order_u]
                    pos_uid_u = pos_uid_s[order_u]
                    pos_q_u = pos_q_s[order_u]
                    uniq_u, inv_u = torch.unique_consecutive(pos_uid_u, return_inverse=True)
                    if int(uniq_u.shape[0]) < int(pos_uid_u.shape[0]):
                        q_super = torch.zeros(uniq_u.shape[0], device=device, dtype=pos_q.dtype)
                        q_super.scatter_add_(0, inv_u, pos_q_u)
                        is_first = torch.ones_like(pos_uid_u, dtype=torch.bool)
                        is_first[1:] = pos_uid_u[1:] != pos_uid_u[:-1]
                        q_flat_out = flat_q.clone()
                        q_flat_out[pos_idx_u] = torch.where(is_first, q_super[inv_u], torch.zeros_like(pos_q_u))
                        q_3x3_kept = torch.where(
                            active_any.view(n_cl, 1, 1),
                            q_flat_out.view(n_cl, 3, 3),
                            q_3x3_kept,
                        )

            # Recompute ALL 8 R3 morphology features from surviving 3x3 stamp
            q_flat9 = q_3x3_kept.reshape(n_cl, 9)
            keep9 = q_flat9 > 0.0
            n_pix_new = keep9.to(torch.int64).sum(dim=1).clamp(1, 31)
            q_sum_new = q_flat9.sum(dim=1)
            q_max_new, pk9_idx = q_flat9.max(dim=1)
            emax_frac_new = q_max_new / q_sum_new.clamp_min(1e-6)

            dr9 = dr_off.reshape(n_cl, 9).to(morph.dtype)
            dc9 = dc_off.reshape(n_cl, 9).to(morph.dtype)
            w9 = q_flat9 / q_sum_new.clamp_min(1e-6).unsqueeze(-1)
            mean_c = (w9 * dc9).sum(dim=1)
            mean_r = (w9 * dr9).sum(dim=1)
            d_c = dc9 - mean_c.unsqueeze(-1)
            d_r = dr9 - mean_r.unsqueeze(-1)
            var_c = (w9 * d_c * d_c).sum(dim=1)
            var_r = (w9 * d_r * d_r).sum(dim=1)
            cov_cr = (w9 * d_c * d_r).sum(dim=1)
            sig_c_new = torch.sqrt(var_c.clamp_min(0.0))
            sig_r_new = torch.sqrt(var_r.clamp_min(0.0))
            denom_cr = sig_c_new * sig_r_new
            sig_cr_new = torch.where(
                denom_cr > 1e-6,
                (cov_cr / denom_cr.clamp_min(1e-6)).clamp(-1.0, 1.0),
                torch.zeros_like(cov_cr),
            )

            dc_min = torch.where(keep9, dc9, torch.full_like(dc9, 2.0)).amin(dim=1)
            dc_max = torch.where(keep9, dc9, torch.full_like(dc9, -2.0)).amax(dim=1)
            dr_min = torch.where(keep9, dr9, torch.full_like(dr9, 2.0)).amin(dim=1)
            dr_max = torch.where(keep9, dr9, torch.full_like(dr9, -2.0)).amax(dim=1)
            dc_box_new = (dc_max - dc_min + 1.0).clamp(1.0, 3.0)
            dr_box_new = (dr_max - dr_min + 1.0).clamp(1.0, 3.0)

            orig_packed = torch.round(morph[:, 7]).to(torch.int64)
            orig_npeaks = ((orig_packed >> 5) & 0x07).clamp(1, 7)
            new_packed = ((orig_npeaks << 5) | (n_pix_new & 0x1F)).to(morph.dtype)

            # Strictly bit-identical passthrough where neither excess diffusion nor excess ENC applies!
            new_morph = morph.clone()
            new_morph[:, 0] = torch.where(active_any, torch.maximum(morph[:, 0], dc_box_new), morph[:, 0])
            new_morph[:, 1] = torch.where(active_any, torch.maximum(morph[:, 1], dr_box_new), morph[:, 1])
            new_morph[:, 2] = torch.where(active_diff, torch.hypot(morph[:, 2], sig_c_new), morph[:, 2])
            new_morph[:, 3] = torch.where(active_diff, torch.hypot(morph[:, 3], sig_r_new), morph[:, 3])
            new_morph[:, 4] = torch.where(active_diff, sig_cr_new, morph[:, 4])
            new_morph[:, 5] = torch.where(active_any, q_sum_new, morph[:, 5])
            new_morph[:, 6] = torch.where(active_diff, emax_frac_new, morph[:, 6])
            new_morph[:, 7] = torch.where(active_any, new_packed, morph[:, 7])
            out["cl_morph_feat"] = new_morph
            out["sim_diffusion_um"] = torch.maximum(sim_diff_ev, sig_tgt_ev)

            # Shift cl_peak_col/row by (+pk_dc, +pk_dr) on active 1-pix diffused clusters so stamps stay aligned
            pk_dr = dr9[torch.arange(n_cl, device=device), pk9_idx]
            pk_dc = dc9[torch.arange(n_cl, device=device), pk9_idx]
            pk_dr_i = torch.where(active_any, torch.round(pk_dr).to(torch.int64), torch.zeros(n_cl, device=device, dtype=torch.int64))
            pk_dc_i = torch.where(active_any, torch.round(pk_dc).to(torch.int64), torch.zeros(n_cl, device=device, dtype=torch.int64))
            act_dc = pk_dc_i.to(morph.dtype)
            act_dr = pk_dr_i.to(morph.dtype)
            if "cl_peak_col" in batch and "cl_peak_row" in batch:
                col_in = batch["cl_peak_col"]
                row_in = batch["cl_peak_row"]
                col_i64 = col_in.to(torch.int64)
                row_i64 = row_in.to(torch.int64)
                new_col_i = (col_i64 + pk_dc_i).clamp(0, PIXEL_NX - 1)
                new_row_i = (row_i64 + pk_dr_i).clamp(0, PIXEL_NY - 1)
                act_dc = (new_col_i - col_i64).to(morph.dtype)
                act_dr = (new_row_i - row_i64).to(morph.dtype)
                out["cl_peak_col"] = new_col_i.to(col_in.dtype)
                out["cl_peak_row"] = new_row_i.to(row_in.dtype)

            # Update raw_subpix_rcq, ev_raw_ptr, cl_raw_ptr vectorized (ZERO .item() calls!)
            if "raw_subpix_rcq" in batch:
                old_sp = batch["raw_subpix_rcq"]
                old_cl_ptr = _derive_cl_raw_ptr_local(morph)
                new_cl_ptr = _derive_cl_raw_ptr_local(new_morph)
                rel_dc = dc9 - act_dc.unsqueeze(-1)  # (N_cl, 9)
                rel_dr = dr9 - act_dr.unsqueeze(-1)  # (N_cl, 9)

                # Active multi-pix subpixels from 3x3 stamps
                act_mask9 = (active_any & (n_pix_new >= 2)).unsqueeze(-1) & keep9  # (N_cl, 9)
                act_sp_vals = torch.stack([rel_dc[act_mask9], rel_dr[act_mask9], q_flat9[act_mask9]], dim=-1).to(old_sp.dtype)
                cl_idx9 = torch.arange(n_cl, device=device, dtype=torch.int64).unsqueeze(-1).expand(n_cl, 9)
                act_sp_owner = cl_idx9[act_mask9]

                if int(act_sp_vals.shape[0]) == 0:
                    # Strictly zero new multi-pixel subpixels created (active_any is a subset of 1-pix clusters):
                    # raw_subpix_rcq, ev_raw_ptr, and CPU-precomputed vtx_si_* remain 100% bit-identical!
                    out["raw_subpix_rcq"] = old_sp
                    out["cl_raw_ptr"] = old_cl_ptr
                    if "ev_raw_ptr" not in batch:
                        if "batch_cl_ptr" in batch:
                            out["ev_raw_ptr"] = old_cl_ptr[batch["batch_cl_ptr"].to(device=device, dtype=torch.long)]
                        else:
                            out["ev_raw_ptr"] = torch.stack(
                                [torch.zeros((), device=device, dtype=torch.int64), old_cl_ptr[-1]]
                            )
                else:
                    # Inactive clusters keep their exact original raw_subpix_rcq slices verbatim
                    old_counts = (old_cl_ptr[1:] - old_cl_ptr[:-1]).clamp_min(0)
                    if int(old_sp.shape[0]) > 0:
                        old_owner = torch.repeat_interleave(
                            torch.arange(n_cl, device=device, dtype=torch.int64), old_counts
                        )
                        n_sp_old = min(int(old_owner.shape[0]), int(old_sp.shape[0]))
                        old_owner = old_owner[:n_sp_old]
                        keep_old = ~active_any[old_owner]
                        inact_sp_vals = old_sp[:n_sp_old][keep_old]
                        inact_sp_owner = old_owner[keep_old]
                    else:
                        inact_sp_vals = torch.empty((0, 3), device=device, dtype=old_sp.dtype)
                        inact_sp_owner = torch.empty((0,), device=device, dtype=torch.int64)

                    all_vals = torch.cat([inact_sp_vals, act_sp_vals], dim=0)
                    all_owner = torch.cat([inact_sp_owner, act_sp_owner], dim=0)
                    if int(all_vals.shape[0]) > 0:
                        perm_sp = torch.argsort(all_owner, stable=True)
                        out["raw_subpix_rcq"] = all_vals[perm_sp]
                    else:
                        out["raw_subpix_rcq"] = torch.empty((0, 3), device=device, dtype=old_sp.dtype)
                    out["cl_raw_ptr"] = new_cl_ptr
                    if "batch_cl_ptr" in batch:
                        out["ev_raw_ptr"] = new_cl_ptr[batch["batch_cl_ptr"].to(device=device, dtype=torch.long)]
                    else:
                        out["ev_raw_ptr"] = torch.stack(
                            [torch.zeros((), device=device, dtype=torch.int64), new_cl_ptr[-1]]
                        )
                    # Subpixel table grew -> invalidate CPU-precomputed vtx_si_sp_idx/vtx_si_ev_raw_ptr
                    for _pk in (
                        "vtx_si_act_idx",
                        "vtx_si_cl_idx",
                        "vtx_si_cl_mask",
                        "vtx_si_cl_ptr",
                        "vtx_si_sp_idx",
                        "vtx_si_ev_raw_ptr",
                    ):
                        out.pop(_pk, None)
            elif "cl_raw_ptr" in batch:
                out["cl_raw_ptr"] = _derive_cl_raw_ptr_local(new_morph)

        # Optional Poisson PixDark noise injection (48a9e3d:PixelSD.cc:205-224 exact 0.000360 MeV)
        if dark_rate is not None:
            if isinstance(dark_rate, (int, float)):
                if float(dark_rate) > 0.0:
                    out = inject_pixdark_and_hot_columns(
                        out,  # type: ignore[arg-type]
                        dark_rate=float(dark_rate),
                        n_hot_columns=0,
                        rng_seed=rng_seed,
                    )
            else:
                out = inject_pixdark_and_hot_columns(
                    out,  # type: ignore[arg-type]
                    dark_rate=dark_rate,
                    n_hot_columns=0,
                    rng_seed=rng_seed,
                )

        return out  # type: ignore[return-value]


def inject_pixdark_and_hot_columns(
    batch: Gen6ObservableBatch,
    *,
    dark_rate: float | torch.Tensor = 1e-5,
    n_dark_per_event: int | None = None,
    n_hot_columns: int = 0,
    hot_col_edep_mip: float = 0.85,
    rng_seed: int | None = None,
) -> Gen6ObservableBatch:
    """Inject realistic `48a9e3d` noiseless `0.000360 MeV (0.1169 MIP)` dark pixels and optional hot columns.

    ZERO truncation: appends all injected single-pixel clusters across all 15 planes (`0..14`)
    into the uncapped R3 varlen tensors (`cl_plane`, `cl_peak_col`, `cl_peak_row`, `cl_morph_feat`,
    `batch_cl_ptr`) and recomputes `cl_raw_ptr`. Because dark hits are 1-pix clusters,
    `raw_subpix_rcq` & `ev_raw_ptr` are unchanged!
    Default `dark_rate = 1e-5` injects Poisson(`16,488.85`) dark hits/event (`49,467` at `3e-5`).
    """
    assert_pure_observable_batch(batch)
    out: dict[str, Any] = dict(batch)
    if "cl_plane" not in batch or "batch_cl_ptr" not in batch:
        return out  # type: ignore[return-value]

    cl_plane = batch["cl_plane"]
    cl_col = batch["cl_peak_col"]
    cl_row = batch["cl_peak_row"]
    cl_morph = batch["cl_morph_feat"]
    cl_ptr = batch["batch_cl_ptr"]
    device = cl_plane.device
    n_act = int(cl_ptr.shape[0]) - 1
    if n_act <= 0:
        return out  # type: ignore[return-value]

    gen = _make_torch_generator(device, rng_seed)
    if n_dark_per_event is not None:
        k_dark_ev = torch.full((n_act,), int(n_dark_per_event), device=device, dtype=torch.int64)
    else:
        dr_t = torch.as_tensor(dark_rate, device=device, dtype=torch.float32).clamp_min(0.0)
        if dr_t.ndim == 0:
            lam_ev = dr_t.expand(n_act) * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        elif dr_t.shape[0] == n_act:
            lam_ev = dr_t * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        else:
            lam_ev = dr_t.max().expand(n_act) * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        k_dark_ev = torch.poisson(lam_ev, generator=gen).to(torch.int64)

    hits_per_col = 12
    k_hot_per_ev = int(n_hot_columns) * hits_per_col if n_hot_columns > 0 else 0
    k_extra_ev = k_dark_ev + k_hot_per_ev
    ev_dark = torch.repeat_interleave(torch.arange(n_act, device=device, dtype=torch.int64), k_dark_ev)
    tot_dark = int(ev_dark.shape[0])
    tot_hot = k_hot_per_ev * n_act
    if tot_dark == 0 and tot_hot == 0:
        if "cl_raw_ptr" in batch:
            out["cl_raw_ptr"] = _derive_cl_raw_ptr_local(cl_morph)
        return out  # type: ignore[return-value]

    # Single vectorized allocation across the entire batch (ZERO .item() calls!)
    orig_counts = (cl_ptr[1:] - cl_ptr[:-1]).to(device=device, dtype=torch.int64).clamp_min(0)
    new_counts = orig_counts + k_extra_ev
    new_ptr = torch.zeros(n_act + 1, device=device, dtype=torch.int64)
    torch.cumsum(new_counts, dim=0, out=new_ptr[1:])
    n_orig = int(cl_plane.shape[0])
    total_cl = n_orig + tot_dark + tot_hot

    out_pl = torch.empty((total_cl,), device=device, dtype=cl_plane.dtype)
    out_col = torch.empty((total_cl,), device=device, dtype=cl_col.dtype)
    out_row = torch.empty((total_cl,), device=device, dtype=cl_row.dtype)
    out_morph = torch.zeros((total_cl, 8), device=device, dtype=cl_morph.dtype)

    if n_orig > 0:
        ev_orig = torch.repeat_interleave(
            torch.arange(n_act, device=device, dtype=torch.int64), orig_counts, output_size=n_orig
        )
        loc_orig = torch.arange(n_orig, device=device, dtype=torch.int64) - cl_ptr.to(device=device, dtype=torch.int64)[ev_orig]
        dst_orig = new_ptr[ev_orig] + loc_orig
        out_pl[dst_orig] = cl_plane
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_orig] = cl_col.contiguous().view(torch.int16)
        else:
            out_col[dst_orig] = cl_col
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_orig] = cl_row.contiguous().view(torch.int16)
        else:
            out_row[dst_orig] = cl_row
        out_morph[dst_orig] = cl_morph

    if tot_dark > 0:
        dark_cum = torch.zeros(n_act + 1, device=device, dtype=torch.int64)
        torch.cumsum(k_dark_ev, dim=0, out=dark_cum[1:])
        loc_dark = torch.arange(tot_dark, device=device, dtype=torch.int64) - dark_cum[ev_dark]
        dst_dark = new_ptr[ev_dark] + orig_counts[ev_dark] + loc_dark

        d_pl = torch.randint(0, 15, (tot_dark,), device=device, dtype=torch.uint8, generator=gen)
        d_c = torch.randint(0, PIXEL_NX, (tot_dark,), device=device, dtype=torch.int32, generator=gen)
        d_r = torch.randint(0, PIXEL_NY, (tot_dark,), device=device, dtype=torch.int32, generator=gen)
        out_pl[dst_dark] = d_pl.to(cl_plane.dtype)
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_dark] = d_c.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_col[dst_dark] = d_c.to(cl_col.dtype)
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_dark] = d_r.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_row[dst_dark] = d_r.to(cl_row.dtype)
        out_morph[dst_dark, 0] = 1.0
        out_morph[dst_dark, 1] = 1.0
        out_morph[dst_dark, 5] = float(PIXEL_THR_MIP)
        out_morph[dst_dark, 6] = 1.0
        out_morph[dst_dark, 7] = float((1 & 0x1F) | (1 << 5))

    if tot_hot > 0:
        ev_hot = torch.arange(n_act, device=device, dtype=torch.int64).repeat_interleave(k_hot_per_ev)
        loc_hot = torch.arange(k_hot_per_ev, device=device, dtype=torch.int64).repeat(n_act)
        dst_hot = new_ptr[ev_hot] + orig_counts[ev_hot] + k_dark_ev[ev_hot] + loc_hot

        hot_col_ids = torch.linspace(500, PIXEL_NX - 500, int(n_hot_columns), device=device).to(torch.int32)
        h_c = hot_col_ids.repeat_interleave(hits_per_col).repeat(n_act)
        h_r = torch.randint(0, PIXEL_NY, (tot_hot,), device=device, dtype=torch.int32, generator=gen)
        h_pl = torch.randint(0, 15, (tot_hot,), device=device, dtype=torch.uint8, generator=gen)
        out_pl[dst_hot] = h_pl.to(cl_plane.dtype)
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_hot] = h_c.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_col[dst_hot] = h_c.to(cl_col.dtype)
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_hot] = h_r.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_row[dst_hot] = h_r.to(cl_row.dtype)
        out_morph[dst_hot, 0] = 1.0
        out_morph[dst_hot, 1] = 1.0
        out_morph[dst_hot, 5] = float(hot_col_edep_mip)
        out_morph[dst_hot, 6] = 1.0
        out_morph[dst_hot, 7] = float((1 & 0x1F) | (1 << 5))

    out["cl_plane"] = out_pl
    out["cl_peak_col"] = out_col
    out["cl_peak_row"] = out_row
    out["cl_morph_feat"] = out_morph
    out["batch_cl_ptr"] = new_ptr
    out["cl_raw_ptr"] = _derive_cl_raw_ptr_local(out_morph)
    for _pk in ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr"):
        out.pop(_pk, None)
    return out  # type: ignore[return-value]


def inject_pixdark_and_hot_columns_with_meta(
    batch: Gen6ObservableBatch,
    train_meta: Mapping[str, Any],
    *,
    dark_rate: float | torch.Tensor = 1e-5,
    n_dark_per_event: int | None = None,
    n_hot_columns: int = 0,
    hot_col_edep_mip: float = 0.85,
    random_hot_cols: bool = True,
    rng_seed: int | None = None,
) -> tuple[Gen6ObservableBatch, dict[str, Any]]:
    """Inject realistic dark pixels & hot columns into `batch` AND expand per-cluster `train_meta`
    tensors (`pix_dom_tid=0`, `pix_parent_tid=-1`, `pix_origin=-1`, `pix_dom_pdg=0`, `pix_parent_pdg=0`)
    in exact lockstep so all per-cluster losses remain 100% aligned!

    When `random_hot_cols=True` (default for Gen7.5 online training curriculum), hot column IDs are
    sampled uniformly and independently per event across `[0, PIXEL_NX)` (zero StressGen6 column overfitting).
    """
    assert_pure_observable_batch(batch)
    out: dict[str, Any] = dict(batch)
    meta_out: dict[str, Any] = dict(train_meta)
    if "cl_plane" not in batch or "batch_cl_ptr" not in batch:
        return out, meta_out  # type: ignore[return-value]

    cl_plane = batch["cl_plane"]
    cl_col = batch["cl_peak_col"]
    cl_row = batch["cl_peak_row"]
    cl_morph = batch["cl_morph_feat"]
    cl_ptr = batch["batch_cl_ptr"]
    device = cl_plane.device
    n_act = int(cl_ptr.shape[0]) - 1
    if n_act <= 0:
        return out, meta_out  # type: ignore[return-value]

    gen = _make_torch_generator(device, rng_seed)
    if n_dark_per_event is not None:
        k_dark_ev = torch.full((n_act,), int(n_dark_per_event), device=device, dtype=torch.int64)
    else:
        dr_t = torch.as_tensor(dark_rate, device=device, dtype=torch.float32).clamp_min(0.0)
        if dr_t.ndim == 0:
            lam_ev = dr_t.expand(n_act) * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        elif dr_t.shape[0] == n_act:
            lam_ev = dr_t * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        else:
            lam_ev = dr_t.max().expand(n_act) * (15.0 * float(PIXEL_TOTAL_PER_LAYER))
        k_dark_ev = torch.poisson(lam_ev, generator=gen).to(torch.int64)

    hits_per_col = 12
    k_hot_per_ev = int(n_hot_columns) * hits_per_col if n_hot_columns > 0 else 0
    k_extra_ev = k_dark_ev + k_hot_per_ev
    ev_dark = torch.repeat_interleave(torch.arange(n_act, device=device, dtype=torch.int64), k_dark_ev)
    tot_dark = int(ev_dark.shape[0])
    tot_hot = k_hot_per_ev * n_act
    if tot_dark == 0 and tot_hot == 0:
        if "cl_raw_ptr" in batch:
            out["cl_raw_ptr"] = _derive_cl_raw_ptr_local(cl_morph)
        return out, meta_out  # type: ignore[return-value]

    orig_counts = (cl_ptr[1:] - cl_ptr[:-1]).to(device=device, dtype=torch.int64).clamp_min(0)
    new_counts = orig_counts + k_extra_ev
    new_ptr = torch.zeros(n_act + 1, device=device, dtype=torch.int64)
    torch.cumsum(new_counts, dim=0, out=new_ptr[1:])
    n_orig = int(cl_plane.shape[0])
    total_cl = n_orig + tot_dark + tot_hot

    out_pl = torch.empty((total_cl,), device=device, dtype=cl_plane.dtype)
    out_col = torch.empty((total_cl,), device=device, dtype=cl_col.dtype)
    out_row = torch.empty((total_cl,), device=device, dtype=cl_row.dtype)
    out_morph = torch.zeros((total_cl, 8), device=device, dtype=cl_morph.dtype)

    dst_orig: torch.Tensor | None = None
    if n_orig > 0:
        ev_orig = torch.repeat_interleave(
            torch.arange(n_act, device=device, dtype=torch.int64), orig_counts, output_size=n_orig
        )
        loc_orig = torch.arange(n_orig, device=device, dtype=torch.int64) - cl_ptr.to(device=device, dtype=torch.int64)[ev_orig]
        dst_orig = new_ptr[ev_orig] + loc_orig
        out_pl[dst_orig] = cl_plane
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_orig] = cl_col.contiguous().view(torch.int16)
        else:
            out_col[dst_orig] = cl_col
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_orig] = cl_row.contiguous().view(torch.int16)
        else:
            out_row[dst_orig] = cl_row
        out_morph[dst_orig] = cl_morph

    if tot_dark > 0:
        dark_cum = torch.zeros(n_act + 1, device=device, dtype=torch.int64)
        torch.cumsum(k_dark_ev, dim=0, out=dark_cum[1:])
        loc_dark = torch.arange(tot_dark, device=device, dtype=torch.int64) - dark_cum[ev_dark]
        dst_dark = new_ptr[ev_dark] + orig_counts[ev_dark] + loc_dark

        d_pl = torch.randint(0, 15, (tot_dark,), device=device, dtype=torch.uint8, generator=gen)
        d_c = torch.randint(0, PIXEL_NX, (tot_dark,), device=device, dtype=torch.int32, generator=gen)
        d_r = torch.randint(0, PIXEL_NY, (tot_dark,), device=device, dtype=torch.int32, generator=gen)
        out_pl[dst_dark] = d_pl.to(cl_plane.dtype)
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_dark] = d_c.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_col[dst_dark] = d_c.to(cl_col.dtype)
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_dark] = d_r.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_row[dst_dark] = d_r.to(cl_row.dtype)
        out_morph[dst_dark, 0] = 1.0
        out_morph[dst_dark, 1] = 1.0
        out_morph[dst_dark, 5] = float(PIXEL_THR_MIP)
        out_morph[dst_dark, 6] = 1.0
        out_morph[dst_dark, 7] = float((1 & 0x1F) | (1 << 5))

    if tot_hot > 0:
        ev_hot = torch.arange(n_act, device=device, dtype=torch.int64).repeat_interleave(k_hot_per_ev)
        loc_hot = torch.arange(k_hot_per_ev, device=device, dtype=torch.int64).repeat(n_act)
        dst_hot = new_ptr[ev_hot] + orig_counts[ev_hot] + k_dark_ev[ev_hot] + loc_hot

        if random_hot_cols:
            hot_col_ev = torch.randint(
                0, PIXEL_NX, (n_act, int(n_hot_columns)), device=device, dtype=torch.int32, generator=gen
            )
            h_c = hot_col_ev.repeat_interleave(hits_per_col, dim=1).reshape(-1)
        else:
            hot_col_ids = torch.linspace(500, PIXEL_NX - 500, int(n_hot_columns), device=device).to(torch.int32)
            h_c = hot_col_ids.repeat_interleave(hits_per_col).repeat(n_act)
        h_r = torch.randint(0, PIXEL_NY, (tot_hot,), device=device, dtype=torch.int32, generator=gen)
        h_pl = torch.randint(0, 15, (tot_hot,), device=device, dtype=torch.uint8, generator=gen)
        out_pl[dst_hot] = h_pl.to(cl_plane.dtype)
        if cl_col.dtype == torch.uint16:
            out_col.view(torch.int16)[dst_hot] = h_c.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_col[dst_hot] = h_c.to(cl_col.dtype)
        if cl_row.dtype == torch.uint16:
            out_row.view(torch.int16)[dst_hot] = h_r.to(torch.uint16).contiguous().view(torch.int16)
        else:
            out_row[dst_hot] = h_r.to(cl_row.dtype)
        out_morph[dst_hot, 0] = 1.0
        out_morph[dst_hot, 1] = 1.0
        out_morph[dst_hot, 5] = float(hot_col_edep_mip)
        out_morph[dst_hot, 6] = 1.0
        out_morph[dst_hot, 7] = float((1 & 0x1F) | (1 << 5))

    # Expand per-cluster train_meta tensors in exact lockstep with dst_orig
    _meta_defaults = (
        ("pix_dom_tid", 0),
        ("pix_parent_tid", -1),
        ("pix_origin", -1),
        ("pix_dom_pdg", 0),
        ("pix_parent_pdg", 0),
    )
    for k_meta, def_val in _meta_defaults:
        t_m = train_meta.get(k_meta)
        if isinstance(t_m, torch.Tensor) and t_m.ndim == 1 and int(t_m.shape[0]) == n_orig:
            eff_val = 255 if (def_val < 0 and t_m.dtype == torch.uint8) else def_val
            new_m = torch.full((total_cl,), eff_val, device=t_m.device, dtype=t_m.dtype)
            if dst_orig is not None:
                new_m[dst_orig.to(t_m.device)] = t_m
            meta_out[k_meta] = new_m

    out["cl_plane"] = out_pl
    out["cl_peak_col"] = out_col
    out["cl_peak_row"] = out_row
    out["cl_morph_feat"] = out_morph
    out["batch_cl_ptr"] = new_ptr
    out["cl_raw_ptr"] = _derive_cl_raw_ptr_local(out_morph)
    for _pk in ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr"):
        out.pop(_pk, None)
    return out, meta_out  # type: ignore[return-value]


class StressGen6Realistic(nn.Module):
    """Canonical `StressGen6-Realistic` evaluation harness (`07` §5-6 & `08` §6):
      - `16,489` (`1e-5`) or `49,467` (`3e-5`) raw noiseless `0.000360 MeV` dark pixels + `10` hot columns
      - `3.0 um` `DiffCMOSSensorAugmentor` charge diffusion (guarded by `sim_diffusion_um`)
      - `17/580 um` SCT smearing + `0.1 mm` dedup + asymmetric `e/h` Birks + Renyi 3rd-PE timing
    """

    def __init__(
        self,
        *,
        mode: str = "realistic_1x",
        n_hot_columns: int = 10,
        sigma_diff_um: float = 3.0,
        enc_electrons: float = 10.0,
        gen7_spec_mode: str = "legacy_32",
    ) -> None:
        super().__init__()
        if mode == "realistic_1x":
            self.n_dark_mean = round(PIXEL_DARK_MEAN_ALL_15)  # 16,489
            self.dark_rate = 1e-5
        elif mode == "extreme_3x":
            self.n_dark_mean = round(3.0 * PIXEL_DARK_MEAN_ALL_15)  # 49,467
            self.dark_rate = 3e-5
        else:
            raise ValueError(f"Unknown StressGen6Realistic mode {mode!r}; use 'realistic_1x' or 'extreme_3x'.")
        self.mode = mode
        self.n_hot_columns = int(n_hot_columns)
        self.sigma_diff_um = float(sigma_diff_um)
        self.enc_electrons = float(enc_electrons)
        self.gen7_spec_mode = str(gen7_spec_mode)
        self.digitizer = DifferentiablePinpointDigitizer(
            enforce_sct_smearing=True,
            enable_renyi_time_cleanse=True,
            gen7_spec_mode=self.gen7_spec_mode,
        )
        self.cmos_aug = DiffCMOSSensorAugmentor()

    def forward(
        self,
        batch: Gen6ObservableBatch,
        *,
        nu_det: torch.Tensor | None = None,
        rng_seed: int | None = 20260601,
        exact_dark_count: bool = False,
    ) -> Gen6ObservableBatch:
        if nu_det is None and "o_route" in batch:
            bsz = int(batch["o_route"].shape[0])
            # Realistic +1 sigma asymmetric Birks/e-h/TTS/SCT shift
            nu_det = torch.tensor(
                [[1.0, 1.0, 0.0, 1.0, 1.0, 1.0]],
                device=batch["o_route"].device,
                dtype=torch.float32,
            ).expand(bsz, 6)
        b1 = self.digitizer(batch, nu_det=nu_det, eval_canonical=False, rng_seed=rng_seed)
        b2 = self.cmos_aug(
            b1,
            sigma_target_um=self.sigma_diff_um,
            enc_electrons=self.enc_electrons,
            dark_rate=None,
            rng_seed=None if rng_seed is None else rng_seed + 17,
        )
        b3 = inject_pixdark_and_hot_columns(
            b2,
            dark_rate=self.dark_rate,
            n_dark_per_event=self.n_dark_mean if exact_dark_count else None,
            n_hot_columns=self.n_hot_columns,
            rng_seed=None if rng_seed is None else rng_seed + 31,
        )
        return b3
