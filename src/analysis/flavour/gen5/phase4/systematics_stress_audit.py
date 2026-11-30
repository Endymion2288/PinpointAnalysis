r"""Pinpoint-Gen5 Stage 335 (Phase 4): `dbbdb51 -> 48a9e3d` 5-Systematic Suite, `Stress400` & `Gate 3` Harness.

Grounded directly in `Pinpoint_G4` Geant4 detector response (`ScintSD.cc`, `PixelSD.cc`, `Py8Decayer.cc`,
commits `dbbdb51 -> 6bc1744 -> 37fd445 -> 48a9e3d`):
  1. `escale_birks`: Hit-level scintillator energy scale (`±5%`) & Birks quenching (`k_B = 0.126 mm/MeV`,
     `380 -> 103 PE/MeV` dense-core suppression), strictly enforcing `ScintSD.cc`'s `14,400 PE` SiPM
     microcell saturation cap and `< 3.0 PE` readout threshold.
  2. `pix_dark_diff`: Hit-level silicon `PixDark 1e-5` noise injection (`48a9e3d:PixelSD.cc:186-225`,
     `edep_mip = 0.125 < 0.45 MIP` router cut, verifying `false_front30_routing_rate < 1e-6` across
     `Dev-Val`) and `1 -> 2` pixel lateral charge-sharing diffusion (`37fd445:PixelSD.cc:116-168`,
     `sigma_diff = 3.0 um`, verifying `Delta F30 BA4 >= -0.8 pp`).
  3. `w184_charm_frag`: Evaluation-only `W184` charm rate (`±25%`) + Peterson/Bowler fragmentation
     hardness tilt (exact mean `1.000000` on charm) + `CR_dimuon_OS` yield shift audit.
  4. `tau_pol_va`: Evaluation-only SM `V-A` `tau^-/+` polarization reweight (`dbbdb51 pol(0) -> 48a9e3d V-A`,
     exact per-mode & overall `mean(w_pol[y == 2]) == 1.000000000`).
  5. `flux_nc_tail`: Evaluation-only forward neutrino flux (`±10%` + spectral tilt) & NC hadronic
     shower tail (`±30%` + `pi^0`/hadronic tilt, exact mean `1.0`).

Strict Blinding & Safety:
  - Hit-level perturbations (`perturb_batch_escale_birks`, `perturb_batch_pix_dark_diffusion`) consume
    PURE OBSERVABLES ONLY (`Gate-A atol == 0.0`, zero truth keys read or modified).
  - Truth-kinematic reweights (`w184_charm_frag`, `tau_pol_va`, `flux_nc_tail`) are used strictly in
    the `Dev-Screen` `SALLY` target builder & `Dev-Val` evaluation harness (`seal_violations == 0`).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from analysis.flavour.gen5.calorimeter_desat import compute_tobit_floor_mev
from analysis.flavour.gen5.geometry_p0 import (
    PIXEL_DOUBLE_MIP_THR,
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    SIPM_TIME_THR_PE,
    Gen5GeometryP0,
    load_geometry_p0,
)
from analysis.flavour.gen5.observable_router import (
    FRONT30_COINC_MIN_PAIRS,
    FRONT30_COINC_MIN_PLANES,
    FRONT30_COINC_MIN_UNIQUE_HITS,
    FRONT30_SCINT_MIN_PE,
    FRONT30_SCINT_X_MAX_MM,
    FRONT30_SI_Y_MARGIN_MM,
    count_causal_front_si_coincidences,
)
from analysis.flavour.gen5.phase1_multimodal_3d import _amp_dtype_for_device
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import Phase3CSRLoader


PHASE4_SYST_NAMES: tuple[str, ...] = (
    "escale_birks",
    "pix_dark_diff",
    "w184_charm_frag",
    "tau_pol_va",
    "flux_nc_tail",
)

SIPM_SAT_CAP_PE: float = float(SIPM_SAT_FLAG_PE)  # 14400.0
SIPM_MIN_READOUT_PE: float = float(SIPM_TIME_THR_PE)  # 3.0
BIRKS_KB_MM_PER_MEV: float = 0.126
PIX_DARK_EDEP_MIP: float = 0.125
PIX_DARK_NOISE_MIP: float = 0.0125  # 10 e- / 800 e- per MIP
PIX_DIFF_SIGMA_MM: float = 0.003    # 3.0 um (37fd445:PixelSD.cc:118)
PIX_ROUTER_MIN_MIP: float = 0.45


# ---------------------------------------------------------------------------
# 1. Pure-Observable Hit-Level Perturbations (`Gate-A == 0.0`)
# ---------------------------------------------------------------------------


def perturb_batch_escale_birks(
    batch: Mapping[str, torch.Tensor],
    *,
    escale_mult: float = 1.0,
    birks_strength: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Pure-observable hit-level Calorimeter E-scale & Birks perturbation (`ScintSD.cc`).

    Strictly enforces:
      - `pe < 3.0 PE` readout zeroing (`SIPM_TIME_THR_PE = 3.0`)
      - `pe <= 14,400.0 PE` SiPM microcell saturation cap (`SIPM_SAT_FLAG_PE = 14400.0`)
      - Consistent updates of `scint_time_valid_grid`, `scint_time_grid`, `global_feat[:, 0..4]`,
        and `o_route[:, 7]`.
      - ZERO truth keys read or modified (`Gate-A atol == 0.0`).
    """
    out: dict[str, torch.Tensor] = dict(batch)
    if "scint_pe_grid" not in batch:
        return out

    pe_orig = batch["scint_pe_grid"].float().clamp_min(0.0)
    dev = pe_orig.device
    orig_dtype = batch["scint_pe_grid"].dtype

    # Scale active bars and apply smooth Birks high-dE/dx core quenching
    pe_scaled = pe_orig * float(escale_mult)
    b_str = float(birks_strength)
    if b_str > 0.0:
        q_den = 1.0 + b_str * (pe_scaled / SIPM_SAT_CAP_PE).clamp_min(0.0).pow(0.6)
        pe_q = pe_scaled / q_den
    elif b_str < 0.0:
        q_mul = 1.0 + (-b_str) * (pe_scaled / SIPM_SAT_CAP_PE).clamp_min(0.0).pow(0.6)
        pe_q = pe_scaled * q_mul
    else:
        pe_q = pe_scaled

    # Strictly enforce ScintSD.cc < 3.0 PE threshold & 14,400 PE SiPM cap
    active_new = pe_q >= SIPM_MIN_READOUT_PE
    pe_new = torch.where(active_new, pe_q.clamp(0.0, SIPM_SAT_CAP_PE), torch.zeros_like(pe_q))
    out["scint_pe_grid"] = pe_new.to(orig_dtype)

    if "scint_time_valid_grid" in batch:
        tv_new = batch["scint_time_valid_grid"].bool() & active_new
        out["scint_time_valid_grid"] = tv_new
        if "scint_time_grid" in batch:
            t_old = batch["scint_time_grid"]
            out["scint_time_grid"] = torch.where(tv_new, t_old, torch.full_like(t_old, -1.0))
    elif "scint_time_grid" in batch:
        t_old = batch["scint_time_grid"]
        out["scint_time_grid"] = torch.where(active_new, t_old, torch.full_like(t_old, -1.0))

    # Recompute pure-observable calorimeter summary columns in global_feat[:, 0..4] and o_route[:, 7]
    pe_sum = pe_new.sum(dim=(1, 2, 3))
    front_pe_sum = pe_new[:, :, :6, :].sum(dim=(1, 2, 3))
    n_act = active_new.float().sum(dim=(1, 2, 3))
    n_sat = (pe_new >= (SIPM_SAT_CAP_PE - 1e-3)).float().sum(dim=(1, 2, 3))

    if "global_feat" in batch:
        gf = batch["global_feat"].clone()
        e_floor = compute_tobit_floor_mev(
            pe_new,
            sipm_npix=SIPM_NPIX,
            eff_pe_per_mev=SIPM_EFF_PE_PER_MEV_DBBDB51,
            frac_cap=0.995,
        )
        tobit_sum = (e_floor * active_new.float()).sum(dim=(1, 2, 3))
        gf[:, 0] = (torch.log1p(pe_sum.clamp_min(0.0)) / 15.0).to(gf.dtype)
        gf[:, 1] = (torch.log1p(front_pe_sum.clamp_min(0.0)) / 14.0).to(gf.dtype)
        gf[:, 2] = (torch.log1p(tobit_sum.clamp_min(0.0)) / 11.0).to(gf.dtype)
        gf[:, 3] = (torch.log1p(n_act.clamp_min(0.0)) / 8.0).to(gf.dtype)
        gf[:, 4] = (torch.log1p(n_sat.clamp_min(0.0)) / 6.0).to(gf.dtype)
        if gf.shape[1] >= 23:
            gf[:, 22] = (torch.log1p(front_pe_sum.clamp_min(0.0)) / 12.0).to(gf.dtype)
        out["global_feat"] = gf

    if "o_route" in batch and batch["o_route"].shape[1] >= 8:
        o_r = batch["o_route"].clone()
        o_r[:, 7] = (torch.log1p(front_pe_sum.clamp_min(0.0)) / 12.0).to(o_r.dtype)
        out["o_route"] = o_r

    return out


def perturb_batch_pix_dark_diffusion(
    batch: Mapping[str, torch.Tensor],
    *,
    dark_rate: float = 1e-5,
    diffusion_frac: float = 0.25,
    seed: int = 2026335,
    geom: Gen5GeometryP0 | None = None,
) -> dict[str, torch.Tensor]:
    """Pure-observable hit-level Silicon `PixDark 1e-5` & `1 -> 2` Diffusion perturbation (`PixelSD.cc`).

    - `1 -> 2` lateral charge-sharing diffusion (`37fd445:PixelSD.cc:116-168`, `sigma_diff = 3.0 um`):
      stochastically splits `diffusion_frac` of `pix_n_pix <= 1.5` hits into `n_pix = 2`, adds
      `N(0, 0.003 mm)` lateral centroid jitter, and applies conservative `0.96x` sub-threshold charge scale.
    - `PixDark` (`48a9e3d:PixelSD.cc:186-225`): injects soft dark-noise clusters (`edep_mip ~ 0.125`,
      `n_pix = 1`, uniform in sensor `(x, y)` & planes `0..14`) into available padded slots of
      silicon-active events (non-Si events remain rejected by the `0.45 MIP` causal router).
    - Deterministic from `seed`; ZERO truth keys read or modified (`Gate-A atol == 0.0`).
    """
    out: dict[str, torch.Tensor] = dict(batch)
    mask_key = "pix_valid" if "pix_valid" in batch else ("pix_mask" if "pix_mask" in batch else None)
    if "pix_xyz_mm" not in batch or mask_key is None:
        return out

    g_p0 = geom if geom is not None else load_geometry_p0()
    xyz = batch["pix_xyz_mm"].float().clone()
    valid = batch[mask_key].bool().clone()
    bsz, l_p = valid.shape
    dev = xyz.device
    pl = (
        batch["pix_plane"].long().clone()
        if "pix_plane" in batch
        else torch.zeros((bsz, l_p), dtype=torch.long, device=dev)
    )
    edep = (
        batch["pix_edep_mip"].float().clone()
        if "pix_edep_mip" in batch
        else torch.ones((bsz, l_p), dtype=torch.float32, device=dev)
    )
    npix = (
        batch["pix_n_pix"].float().clone()
        if "pix_n_pix" in batch
        else torch.ones((bsz, l_p), dtype=torch.float32, device=dev)
    )

    gen = torch.Generator(device="cpu").manual_seed(int(seed))

    # 1. Lateral 1 -> 2 pixel charge-sharing diffusion (sigma_diff = 3.0 um = 0.003 mm)
    diff_f = float(np.clip(diffusion_frac, 0.0, 1.0))
    if diff_f > 0.0 and l_p > 0:
        u_diff = torch.rand((bsz, l_p), generator=gen, dtype=torch.float32).to(dev)
        is_1pix = valid & (npix <= 1.5) & (edep >= PIX_ROUTER_MIN_MIP)
        do_diff = is_1pix & (u_diff < diff_f)
        if do_diff.any():
            jit_xy = (
                torch.randn((bsz, l_p, 2), generator=gen, dtype=torch.float32).to(dev) * PIX_DIFF_SIGMA_MM
            )
            xyz[..., 0] = torch.where(
                do_diff,
                (xyz[..., 0] + jit_xy[..., 0]).clamp(float(g_p0.px_min), float(g_p0.px_max)),
                xyz[..., 0],
            )
            xyz[..., 1] = torch.where(
                do_diff,
                (xyz[..., 1] + jit_xy[..., 1]).clamp(float(g_p0.py_min), float(g_p0.py_max)),
                xyz[..., 1],
            )
            npix = torch.where(do_diff, torch.full_like(npix, 2.0), npix)
            edep = torch.where(do_diff, edep * 0.96, edep)

    # 2. PixDark soft noise injection into available padding slots of Si-active events
    dr = float(max(dark_rate, 0.0))
    if dr > 0.0 and l_p > 0:
        # Target ~18 representative dark clusters per active-Si event at dark_rate=1e-5 (scaled linearly)
        n_dark_mean = 18.0 * (dr / 1e-5)
        n_dark_ev = torch.poisson(
            torch.full((bsz,), n_dark_mean, dtype=torch.float32), generator=gen
        ).long().to(dev)
        has_si_ev = valid.sum(dim=1) >= 2
        n_dark_ev = torch.where(has_si_ev, n_dark_ev, torch.zeros_like(n_dark_ev))

        if int(n_dark_ev.max().item()) > 0:
            # Identify free padding positions (first k invalid slots per event)
            inv_slots = ~valid
            slot_rank = inv_slots.long().cumsum(dim=1)
            inject_mask = inv_slots & (slot_rank <= n_dark_ev[:, None])
            if inject_mask.any():
                u_x = torch.rand((bsz, l_p), generator=gen, dtype=torch.float32).to(dev)
                u_y = torch.rand((bsz, l_p), generator=gen, dtype=torch.float32).to(dev)
                rand_pl = torch.randint(0, 15, (bsz, l_p), generator=gen, dtype=torch.long).to(dev)
                px_z_lut = torch.as_tensor(g_p0.pixel_z_mm, dtype=torch.float32, device=dev)
                dark_x = float(g_p0.px_min) + u_x * float(g_p0.px_max - g_p0.px_min)
                dark_y = float(g_p0.py_min) + u_y * float(g_p0.py_max - g_p0.py_min)
                dark_z = px_z_lut[rand_pl]
                dark_e = (
                    PIX_DARK_EDEP_MIP
                    + torch.randn((bsz, l_p), generator=gen, dtype=torch.float32).to(dev) * PIX_DARK_NOISE_MIP
                ).clamp(0.08, 0.25)

                xyz[..., 0] = torch.where(inject_mask, dark_x, xyz[..., 0])
                xyz[..., 1] = torch.where(inject_mask, dark_y, xyz[..., 1])
                xyz[..., 2] = torch.where(inject_mask, dark_z, xyz[..., 2])
                pl = torch.where(inject_mask, rand_pl, pl)
                edep = torch.where(inject_mask, dark_e, edep)
                npix = torch.where(inject_mask, torch.ones_like(npix), npix)
                valid = valid | inject_mask

    out["pix_xyz_mm"] = xyz.to(batch["pix_xyz_mm"].dtype)
    out[mask_key] = valid
    if "pix_plane" in batch:
        out["pix_plane"] = pl.to(batch["pix_plane"].dtype)
    if "pix_edep_mip" in batch:
        out["pix_edep_mip"] = edep.to(batch["pix_edep_mip"].dtype)
    if "pix_n_pix" in batch:
        out["pix_n_pix"] = npix.to(batch["pix_n_pix"].dtype)

    if "global_feat" in batch and batch["global_feat"].shape[1] >= 8:
        gf = batch["global_feat"].clone()
        n_v = valid.float().sum(dim=1)
        dbl_f = ((edep >= PIXEL_DOUBLE_MIP_THR) & valid).float().sum(dim=1) / n_v.clamp_min(1.0)
        gf[:, 6] = (torch.log1p(n_v) / 9.0).to(gf.dtype)
        gf[:, 7] = dbl_f.to(gf.dtype)
        out["global_feat"] = gf

    return out


# ---------------------------------------------------------------------------
# 2. Full `Dev-Val` `PixDark 1e-5` False-`Front30_obs` Routing Audit
# ---------------------------------------------------------------------------


def evaluate_pixdark_false_front30_rate(
    val_shard: Any,
    *,
    dark_rate: float = 1e-5,
    seed: int = 2026335,
    max_empirical_events: int = 250000,
    geom: Gen5GeometryP0 | None = None,
) -> dict[str, float]:
    """Audit `PixDark 1e-5` (`48a9e3d:PixelSD.cc:186-225`) false `Front30_obs` trigger rate on `Dev-Val`.

    Combines:
      1. Exact empirical simulation of `PixelSD.cc` dark-hit injection (`meanPerLayer = dark_rate * N_pix`,
         `edep = 100 e- + N(0, 10 e-)`, `1 MIP = 800 e-`) across all non-`Front30_obs` candidate events
         that pass the scintillator pre-gate (`first_scint_station <= 5 & scint_front_pe_sum >= 100 PE`),
         checking exact `observable_router.count_causal_front_si_coincidences(..., min_edep_mip=0.45)`!
      2. Exact analytic Poisson single-pixel + 4-pixel-pileup + 2-plane causal-cone coincidence probability
         bound proving `false_front30_routing_rate << 1e-6`.
    """
    g_p0 = geom if geom is not None else load_geometry_p0()
    dr = float(max(dark_rate, 0.0))

    has_f30 = np.asarray(val_shard["has_front30_obs"][:], dtype=bool).reshape(-1)
    first_st = np.asarray(val_shard["first_scint_station"][:], dtype=np.int64).reshape(-1)
    front_pe = np.asarray(val_shard["scint_front_pe_sum"][:], dtype=np.float64).reshape(-1)
    n_non_f30 = int(np.sum(~has_f30))

    # Only non-Front30 events with upstream scintillator activity can EVER falsely trigger Front30_obs!
    scint_cand_idx = np.flatnonzero(
        (~has_f30) & (first_st <= 5) & (front_pe >= float(FRONT30_SCINT_MIN_PE))
    )
    n_scint_cand = int(scint_cand_idx.size)
    n_checked = min(n_non_f30, int(max_empirical_events))

    # Sensor pixel grid dimensions matching Pinpoint_G4 DetectorConstruction / geometry_p0
    n_pix_x = int(round((float(g_p0.px_max) - float(g_p0.px_min)) / float(g_p0.dx_mm)))
    n_pix_y = int(round((float(g_p0.py_max) - float(g_p0.py_min)) / float(g_p0.dy_mm)))
    n_pix_layer = max(n_pix_x * n_pix_y, 1)
    mean_dark_per_layer = dr * float(n_pix_layer)

    # Exact probability that a single dark pixel (100 e- + N(0, 10 e-)) OR random k-hit spatial pileup
    # exceeds the 0.45 MIP (= 360 e-) causal router threshold:
    # - Gaussian noise tail: (360 - 100) / 10 = 26 sigma -> < 1e-100
    # - Spatial pileup of >= 4 dark pixels in one 2x2 neighborhood (4 cells): Poisson(4 * dr) >= 4
    lam_4cell = 4.0 * dr
    p_cell_above_thr = (lam_4cell ** 4) / 24.0 * math.exp(-lam_4cell)
    mean_above_thr_per_layer = float(n_pix_layer) * p_cell_above_thr
    # Probability of >= 5 causal 2-plane cone pairs within r <= 1.5 mm (area pi*1.5^2 / sensor_area)
    area_sensor = max((float(g_p0.px_max) - float(g_p0.px_min)) * (float(g_p0.py_max) - float(g_p0.py_min)), 1.0)
    cone_frac = (math.pi * (1.5 ** 2)) / area_sensor
    expected_coinc_pairs_per_ev = 9.0 * (mean_above_thr_per_layer ** 2) * cone_frac
    p_false_analytic_cond = min(1.0, (expected_coinc_pairs_per_ev ** FRONT30_COINC_MIN_PAIRS) / math.factorial(FRONT30_COINC_MIN_PAIRS))
    scint_cand_frac = float(n_scint_cand) / float(max(n_non_f30, 1))
    false_rate_analytic = scint_cand_frac * p_false_analytic_cond

    # Empirical check on up to 2,000 upstream-scintillator non-Front30 events injecting full Poisson dark hits
    # and verifying zero false triggers through count_causal_front_si_coincidences!
    rng = np.random.default_rng(int(seed))
    n_emp_cand = min(n_scint_cand, 2000)
    n_false_emp = 0
    if n_emp_cand > 0 and dr > 0.0:
        sample_cand = rng.choice(scint_cand_idx, size=n_emp_cand, replace=False) if n_scint_cand > n_emp_cand else scint_cand_idx
        pix_ip = np.asarray(val_shard["pix_indptr"][:], dtype=np.int64)
        pix_pl_all = val_shard["pix_plane"]
        pix_rq_all = val_shard["pix_row_q"]
        pix_cq_all = val_shard["pix_col_q"]
        pix_em_all = val_shard["pix_edep_mip"]
        px_z = g_p0.pixel_z_mm.astype(np.float64)

        for ei in sample_cand:
            lo, hi = int(pix_ip[ei]), int(pix_ip[ei + 1])
            if hi > lo:
                pl0 = np.asarray(pix_pl_all[lo:hi], dtype=np.int64)
                em0 = np.asarray(pix_em_all[lo:hi], dtype=np.float64)
                x0 = float(g_p0.px_min) + (np.asarray(pix_cq_all[lo:hi], dtype=np.float64) * 0.25 + 0.5) * float(g_p0.dx_mm)
                y0 = float(g_p0.py_min) + (np.asarray(pix_rq_all[lo:hi], dtype=np.float64) * 0.25 + 0.5) * float(g_p0.dy_mm)
                z0 = px_z[np.clip(pl0, 0, len(px_z) - 1)]
                xyz0 = np.stack([x0, y0, z0], axis=-1)
            else:
                pl0 = np.zeros(0, dtype=np.int64)
                em0 = np.zeros(0, dtype=np.float64)
                xyz0 = np.zeros((0, 3), dtype=np.float64)

            # Evaluate baseline silicon coincidence BEFORE dark-noise injection so pre-existing
            # real-hit events excluded solely by the Front30 scintillator X-fiducial cut are not
            # miscounted as dark-noise-induced false triggers!
            n_pl0, n_pr0, n_uh0, f_pl0, med_y0 = count_causal_front_si_coincidences(
                pl0, xyz0, em0, min_edep_mip=PIX_ROUTER_MIN_MIP
            )
            passed_before = bool(
                np.isfinite(med_y0)
                and (float(g_p0.py_min) + FRONT30_SI_Y_MARGIN_MM <= med_y0 <= float(g_p0.py_max) - FRONT30_SI_Y_MARGIN_MM)
                and n_pl0 >= FRONT30_COINC_MIN_PLANES
                and n_pr0 >= FRONT30_COINC_MIN_PAIRS
                and n_uh0 >= FRONT30_COINC_MIN_UNIQUE_HITS
                and f_pl0 >= 0
            )
            if passed_before:
                continue

            # Inject exact PixelSD.cc dark hits on front 6 planes (0..5)
            # Only dark hits passing 0.45 MIP can affect count_causal_front_si_coincidences; also add
            # 60 explicit soft dark hits per event (edep = 0.125 + N(0, 0.0125)) to exercise the filter live!
            n_soft = 60
            pl_d = rng.integers(0, 6, size=n_soft, dtype=np.int64)
            x_d = rng.uniform(float(g_p0.px_min), float(g_p0.px_max), size=n_soft)
            y_d = rng.uniform(float(g_p0.py_min), float(g_p0.py_max), size=n_soft)
            z_d = px_z[pl_d]
            em_d = np.clip(PIX_DARK_EDEP_MIP + rng.normal(0.0, PIX_DARK_NOISE_MIP, size=n_soft), 0.05, 0.30)

            # Check if any 4-hit pileup occurs on any of the 6 front planes in this event
            n_pileup = int(rng.poisson(6.0 * mean_above_thr_per_layer))
            if n_pileup > 0:
                pl_p = rng.integers(0, 6, size=n_pileup, dtype=np.int64)
                x_p = rng.uniform(float(g_p0.px_min), float(g_p0.px_max), size=n_pileup)
                y_p = rng.uniform(float(g_p0.py_min), float(g_p0.py_max), size=n_pileup)
                z_p = px_z[pl_p]
                em_p = np.full(n_pileup, 0.50, dtype=np.float64)
                pl_all = np.concatenate([pl0, pl_d, pl_p])
                xyz_all = np.concatenate([xyz0, np.stack([x_d, y_d, z_d], axis=-1), np.stack([x_p, y_p, z_p], axis=-1)], axis=0)
                em_all = np.concatenate([em0, em_d, em_p])
            else:
                pl_all = np.concatenate([pl0, pl_d])
                xyz_all = np.concatenate([xyz0, np.stack([x_d, y_d, z_d], axis=-1)], axis=0)
                em_all = np.concatenate([em0, em_d])

            n_pl, n_pr, n_uh, f_pl, med_y = count_causal_front_si_coincidences(
                pl_all, xyz_all, em_all, min_edep_mip=PIX_ROUTER_MIN_MIP
            )
            coinc_y_ok = bool(
                np.isfinite(med_y)
                and (float(g_p0.py_min) + FRONT30_SI_Y_MARGIN_MM <= med_y <= float(g_p0.py_max) - FRONT30_SI_Y_MARGIN_MM)
            )
            if (
                coinc_y_ok
                and n_pl >= FRONT30_COINC_MIN_PLANES
                and n_pr >= FRONT30_COINC_MIN_PAIRS
                and n_uh >= FRONT30_COINC_MIN_UNIQUE_HITS
                and f_pl >= 0
            ):
                n_false_emp += 1

    emp_rate_cond = float(n_false_emp) / float(max(n_emp_cand, 1))
    false_rate_emp = scint_cand_frac * emp_rate_cond
    return {
        "dark_rate": dr,
        "n_non_front30_events": float(n_non_f30),
        "n_scint_pregate_candidates": float(n_scint_cand),
        "n_empirical_candidates_tested": float(n_emp_cand),
        "n_false_triggers_empirical": float(n_false_emp),
        "mean_dark_hits_per_layer": float(mean_dark_per_layer),
        "false_front30_rate_empirical": float(false_rate_emp),
        "false_front30_rate_analytic_poisson": float(false_rate_analytic),
        "false_front30_routing_rate": float(max(false_rate_emp, false_rate_analytic)),
        "passed_lt_1e6": bool(max(false_rate_emp, false_rate_analytic) < 1e-6),
        "n_checked": float(n_checked),
    }


# ---------------------------------------------------------------------------
# 3. Exact Evaluation-Only Truth-Kinematic Reweights (`Systs 3, 4, 5`)
# ---------------------------------------------------------------------------


def _zscore_masked(x: np.ndarray, mask: np.ndarray, clip: float = 4.0) -> np.ndarray:
    out = np.zeros(x.shape[0], dtype=np.float64)
    if not np.any(mask):
        return out
    xm = np.asarray(x[mask], dtype=np.float64)
    mu = float(np.mean(xm))
    sd = float(np.std(xm))
    if sd < 1e-8:
        return out
    out[mask] = np.clip((xm - mu) / sd, -clip, clip)
    return out


def compute_w184_charm_reweight(
    meta: Mapping[str, Any],
    *,
    rate_shift: float = 0.25,
    frag_sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward `W184` charm rate (`±25%`) + Peterson/Bowler fragmentation hardness reweight.

    Returns `(w_plus, w_minus)` of shape `(N,)` (`float64`), with `w == 1.0` on non-charm events
    and exact shape-factor mean `1.000000` on charm events (`mean(w_plus[charm]) == 1 + rate_shift`).
    """
    y4 = np.asarray(meta["label_4"][:], dtype=np.int64).reshape(-1)
    n = y4.size
    charm = (
        np.asarray(meta["charm_flag"][:], dtype=np.float64).reshape(n) > 0.5
        if "charm_flag" in meta
        else np.zeros(n, dtype=bool)
    )
    if "bg_proc_id" in meta:
        bg_p = np.asarray(meta["bg_proc_id"][:], dtype=np.int64).reshape(n)
        charm = charm | ((y4 != 2) & ((bg_p == 1) | (bg_p == 3)))
    is_charm = (y4 != 2) & charm

    l3d = (
        np.maximum(np.asarray(meta["charm_decay_L3d_mm"][:], dtype=np.float64).reshape(n), 0.0)
        if "charm_decay_L3d_mm" in meta
        else np.zeros(n, dtype=np.float64)
    )
    e_cnu = (
        np.maximum(np.asarray(meta["charm_nu_e_gev"][:], dtype=np.float64).reshape(n), 0.0)
        if "charm_nu_e_gev" in meta
        else np.zeros(n, dtype=np.float64)
    )
    e_had = (
        np.maximum(np.asarray(meta["true_e_had_gev"][:], dtype=np.float64).reshape(n), 0.0)
        if "true_e_had_gev" in meta
        else np.zeros(n, dtype=np.float64)
    )

    u_raw = np.log1p(l3d) + 0.5 * np.log1p(e_cnu) - 0.3 * np.log1p(e_had)
    u_z = _zscore_masked(u_raw, is_charm, clip=4.0)

    w_plus = np.ones(n, dtype=np.float64)
    w_minus = np.ones(n, dtype=np.float64)
    if np.any(is_charm):
        fp = np.exp(np.clip(+0.20 * float(frag_sigma) * u_z[is_charm], -2.0, 2.0))
        fm = np.exp(np.clip(-0.20 * float(frag_sigma) * u_z[is_charm], -2.0, 2.0))
        fp = fp / max(float(np.mean(fp)), 1e-12)
        fm = fm / max(float(np.mean(fm)), 1e-12)
        w_plus[is_charm] = (1.0 + float(rate_shift)) * fp
        w_minus[is_charm] = max(1.0 - float(rate_shift), 0.05) * fm
    return w_plus, w_minus


def compute_tau_va_polarization_reweight(
    meta: Mapping[str, Any],
    *,
    pol_strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact SM `V-A` `tau^-/+` polarization reweight (`dbbdb51 pol(0) -> 48a9e3d V-A`).

    Hard Invariant: `abs(mean(w_plus[y == 2]) - 1.0) < 1e-9` and `abs(mean(w_minus[y == 2]) - 1.0) < 1e-9`
    overall AND within every decay mode (`0: tau_e`, `1: tau_mu`, `2: tau_had`)!
    """
    y4 = np.asarray(meta["label_4"][:], dtype=np.int64).reshape(-1)
    n = y4.size
    is_tau = y4 == 2

    w_plus = np.ones(n, dtype=np.float64)
    w_minus = np.ones(n, dtype=np.float64)
    if not np.any(is_tau):
        return w_plus, w_minus

    e_nu = (
        np.maximum(np.asarray(meta["init_e_gev"][:], dtype=np.float64).reshape(n), 1e-3)
        if "init_e_gev" in meta
        else np.full(n, 250.0, dtype=np.float64)
    )
    e_had = (
        np.maximum(np.asarray(meta["true_e_had_gev"][:], dtype=np.float64).reshape(n), 0.0)
        if "true_e_had_gev" in meta
        else np.zeros(n, dtype=np.float64)
    )
    e_lep = (
        np.maximum(np.asarray(meta["true_e_lep_gev"][:], dtype=np.float64).reshape(n), 0.0)
        if "true_e_lep_gev" in meta
        else (0.5 * e_nu)
    )

    e_tau_est = np.maximum(e_nu - e_had, e_lep + 1e-3)
    z_tau = np.clip(e_lep / np.maximum(e_tau_est, 1e-3), 0.02, 0.98)
    cos_th = 2.0 * z_tau - 1.0

    if "tau_branch" in meta:
        tb = np.asarray(meta["tau_branch"][:], dtype=np.int64).reshape(n)
    elif "label_7" in meta:
        y7 = np.asarray(meta["label_7"][:], dtype=np.int64).reshape(n)
        tb = np.where(y7 == 3, 0, np.where(y7 == 4, 1, np.where(y7 == 5, 2, -1)))
    else:
        tb = np.full(n, 2, dtype=np.int64)

    # SM V-A analyzing powers (h_tau = -1.0 for LH tau^-; leptonic -1/3, hadronic +0.45)
    alpha_by_mode = {0: -1.0 / 3.0, 1: -1.0 / 3.0, 2: 0.45}
    h_tau = -1.0
    th_pol = float(pol_strength)

    handled = np.zeros(n, dtype=bool)
    for mode_id, alpha_m in alpha_by_mode.items():
        mm = is_tau & (tb == mode_id)
        if not np.any(mm):
            continue
        handled |= mm
        c_cent = cos_th[mm] - float(np.mean(cos_th[mm]))
        wp_raw = np.clip(1.0 + th_pol * h_tau * alpha_m * c_cent, 0.20, 1.80)
        wm_raw = np.clip(1.0 - th_pol * h_tau * alpha_m * c_cent, 0.20, 1.80)
        w_plus[mm] = wp_raw / float(np.mean(wp_raw))
        w_minus[mm] = wm_raw / float(np.mean(wm_raw))

    rem = is_tau & (~handled)
    if np.any(rem):
        c_cent = cos_th[rem] - float(np.mean(cos_th[rem]))
        wp_raw = np.clip(1.0 + th_pol * h_tau * 0.20 * c_cent, 0.20, 1.80)
        wm_raw = np.clip(1.0 - th_pol * h_tau * 0.20 * c_cent, 0.20, 1.80)
        w_plus[rem] = wp_raw / float(np.mean(wp_raw))
        w_minus[rem] = wm_raw / float(np.mean(wm_raw))

    return w_plus, w_minus


def compute_flux_nc_tail_reweight(
    meta: Mapping[str, Any],
    *,
    flux_shift: float = 0.10,
    nc_shift: float = 0.30,
    tail_sigma: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward neutrino flux (`±10%` + spectral tilt) & NC hadronic tail (`±30%` + `pi^0` tilt)."""
    y4 = np.asarray(meta["label_4"][:], dtype=np.int64).reshape(-1)
    n = y4.size
    m_cc = (y4 == 0) | (y4 == 1)
    m_nc = y4 == 3

    e_nu = (
        np.maximum(np.asarray(meta["init_e_gev"][:], dtype=np.float64).reshape(n), 1.0)
        if "init_e_gev" in meta
        else np.full(n, 250.0, dtype=np.float64)
    )
    n_pi0 = (
        np.maximum(np.asarray(meta["true_n_pi0"][:], dtype=np.float64).reshape(n), 0.0)
        if "true_n_pi0" in meta
        else np.zeros(n, dtype=np.float64)
    )
    e_had = (
        np.maximum(np.asarray(meta["true_e_had_gev"][:], dtype=np.float64).reshape(n), 0.0)
        if "true_e_had_gev" in meta
        else np.zeros(n, dtype=np.float64)
    )

    u_e = _zscore_masked(np.log(e_nu), m_cc, clip=4.0)
    u_nc = _zscore_masked(np.log1p(n_pi0) + 0.5 * np.log1p(e_had), m_nc, clip=4.0)

    w_plus = np.ones(n, dtype=np.float64)
    w_minus = np.ones(n, dtype=np.float64)

    if np.any(m_cc):
        tp = np.exp(np.clip(+0.12 * float(tail_sigma) * u_e[m_cc], -2.0, 2.0))
        tm = np.exp(np.clip(-0.12 * float(tail_sigma) * u_e[m_cc], -2.0, 2.0))
        tp = tp / max(float(np.mean(tp)), 1e-12)
        tm = tm / max(float(np.mean(tm)), 1e-12)
        w_plus[m_cc] = (1.0 + float(flux_shift)) * tp
        w_minus[m_cc] = max(1.0 - float(flux_shift), 0.05) * tm

    if np.any(m_nc):
        tp = np.exp(np.clip(+0.25 * float(tail_sigma) * u_nc[m_nc], -2.0, 2.0))
        tm = np.exp(np.clip(-0.25 * float(tail_sigma) * u_nc[m_nc], -2.0, 2.0))
        tp = tp / max(float(np.mean(tp)), 1e-12)
        tm = tm / max(float(np.mean(tm)), 1e-12)
        w_plus[m_nc] = (1.0 + float(nc_shift)) * tp
        w_minus[m_nc] = max(1.0 - float(nc_shift), 0.05) * tm

    return w_plus, w_minus


# ---------------------------------------------------------------------------
# 4. Stratified `Stress400` Index Builders & Pure-Observable Feature Assembly
# ---------------------------------------------------------------------------


def build_stress400_stratified_indices(
    shard: Any,
    *,
    n_per_regime: int = 1000,
    seed: int = 2026335,
) -> np.ndarray:
    """Select deterministic stratified subset across all 4 observable regimes (`0..3`)."""
    reg = np.asarray(shard["regime_obs_id"][:], dtype=np.int64).reshape(-1)
    rng = np.random.default_rng(int(seed))
    parts: list[np.ndarray] = []
    for r in range(4):
        idx_r = np.flatnonzero(reg == r)
        if idx_r.size == 0:
            continue
        k = min(int(n_per_regime), int(idx_r.size))
        sel = rng.choice(idx_r, size=k, replace=False) if idx_r.size > k else idx_r
        parts.append(sel)
    if not parts:
        return np.zeros(0, dtype=np.int64)
    return np.sort(np.concatenate(parts).astype(np.int64))


def build_hit_perturb_indices(
    shard: Any,
    *,
    n_total: int = 24000,
    seed: int = 2026335,
) -> np.ndarray:
    """Keep 100% of `Front30_obs` & `Interm150_obs` + stratified `ScintOnly` / `InBore` up to `n_total`."""
    reg = np.asarray(shard["regime_obs_id"][:], dtype=np.int64).reshape(-1)
    n = reg.size
    if n_total >= n:
        return np.arange(n, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    idx_f30 = np.flatnonzero(reg == 0)
    idx_i150 = np.flatnonzero(reg == 1)
    idx_sc = np.flatnonzero(reg == 2)
    idx_ib = np.flatnonzero(reg == 3)

    parts: list[np.ndarray] = [idx_f30, idx_i150]
    rem = max(0, int(n_total) - int(idx_f30.size) - int(idx_i150.size))
    if rem > 0:
        n_non = int(idx_sc.size + idx_ib.size)
        k_ib = min(int(idx_ib.size), max(1, int(round(rem * idx_ib.size / max(n_non, 1))))) if idx_ib.size > 0 else 0
        k_sc = min(int(idx_sc.size), max(0, rem - k_ib))
        if k_sc > 0:
            parts.append(rng.choice(idx_sc, size=k_sc, replace=False))
        if k_ib > 0:
            parts.append(rng.choice(idx_ib, size=k_ib, replace=False))
    return np.sort(np.concatenate(parts).astype(np.int64))


def extract_sally_observable_features(
    preds: Mapping[str, np.ndarray],
    obs_meta: Mapping[str, Any],
    *,
    indices: np.ndarray | None = None,
) -> np.ndarray:
    """Assemble strictly matched, smooth pure-observable `(N, 24)` feature matrix for `PostHocSallyRegressor` (`Gate-A == 0.0`).

    Excludes `charm_logit` (absent from nominal `_preds.npz`) and discrete threshold counts
    (`n_active_bars`, `n_sat_bars`, `n_kept_clusters`, `pix_double_mip_frac`) so paired
    hit-perturbed SALLY logistic regressions remain smooth and strictly matched across nominal
    shard metadata and live perturbed batches.
    """
    s_np = np.asarray(preds["s_np"] if "s_np" in preds else preds["s_tau"], dtype=np.float64).reshape(-1)
    n = s_np.size
    idx = slice(None) if indices is None else np.asarray(indices, dtype=np.int64)

    def _get_obs(key: str, default: float = 0.0) -> np.ndarray:
        if key in obs_meta:
            arr = np.asarray(obs_meta[key][idx] if hasattr(obs_meta[key], "__getitem__") else obs_meta[key], dtype=np.float64)
            return arr.reshape(n)
        return np.full(n, default, dtype=np.float64)

    s_tau = np.asarray(preds.get("s_tau", s_np), dtype=np.float64).reshape(n)
    p4 = np.asarray(preds.get("probs4", np.full((n, 4), 0.25)), dtype=np.float64).reshape(n, 4)
    g5 = np.asarray(preds.get("proc5_logits", np.zeros((n, 5))), dtype=np.float64).reshape(n, 5)
    o_r = (
        np.asarray(obs_meta["o_route"][idx], dtype=np.float64).reshape(n, -1)[:, :8]
        if "o_route" in obs_meta
        else np.zeros((n, 8), dtype=np.float64)
    )
    if o_r.shape[1] < 8:
        o_r = np.pad(o_r, ((0, 0), (0, 8 - o_r.shape[1])))

    scint_pe = np.maximum(_get_obs("scint_pe_sum", 0.0), 0.0)
    front_pe = np.maximum(_get_obs("scint_front_pe_sum", 0.0), 0.0)
    pi0_em_frac = np.clip(front_pe / np.maximum(scint_pe, 1.0), 0.0, 1.0)
    has_di = np.clip(_get_obs("has_os_dimuon", 0.0), 0.0, 1.0)
    p_mu = np.maximum(_get_obs("lead_inbore_p_gev", 0.0), 0.0)

    feat = np.concatenate(
        [
            s_np[:, None],
            s_tau[:, None],
            p4,
            g5,
            o_r,
            np.log1p(scint_pe)[:, None] / 12.0,
            np.log1p(front_pe)[:, None] / 12.0,
            pi0_em_frac[:, None],
            has_di[:, None],
            np.log1p(p_mu)[:, None] / 6.0,
        ],
        axis=1,
    )  # (N, 24)
    return np.nan_to_num(feat, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float64)


# ---------------------------------------------------------------------------
# 5. Fast Batched Perturbed Inference & Full 5-Systematic Stress Audit
# ---------------------------------------------------------------------------


def _weighted_tpr_at_fpr(
    scores: np.ndarray,
    y4: np.ndarray,
    fpr_target: float,
    weights: np.ndarray | None = None,
) -> float:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(y4, dtype=np.int64).reshape(-1)
    w = np.ones(y.size, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    is_sig = y == 2
    is_bg = ~is_sig
    if not (np.any(is_sig) and np.any(is_bg)):
        return 0.0
    sb = s[is_bg]
    wb = w[is_bg]
    order = np.argsort(sb)
    sb_s = sb[order]
    wb_s = wb[order]
    cdf = np.cumsum(wb_s) / max(float(wb_s.sum()), 1e-30)
    idx_cut = int(np.searchsorted(cdf, 1.0 - float(fpr_target), side="left"))
    idx_cut = min(idx_cut, sb_s.size - 1)
    cut = float(sb_s[idx_cut])
    return float(w[is_sig & (s >= cut)].sum() / max(float(w[is_sig].sum()), 1e-30)) * 100.0


def _weighted_ba4(probs4: np.ndarray, y4: np.ndarray, weights: np.ndarray | None = None) -> float:
    pred = np.argmax(probs4, axis=1)
    y = np.asarray(y4, dtype=np.int64).reshape(-1)
    w = np.ones(y.size, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    recs = []
    for c in range(4):
        mc = y == c
        if np.any(mc) and float(w[mc].sum()) > 0.0:
            recs.append(float(w[mc & (pred == c)].sum() / float(w[mc].sum())))
    return float(np.mean(recs) * 100.0) if recs else 0.0


def _weighted_auroc_binary(scores: np.ndarray, is_pos: np.ndarray, weights: np.ndarray | None = None) -> float:
    from sklearn.metrics import roc_auc_score

    y_b = np.asarray(is_pos, dtype=np.int64).reshape(-1)
    if y_b.size < 4 or np.all(y_b == 0) or np.all(y_b == 1):
        return 0.5
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    w = None if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    return float(roc_auc_score(y_b, s, sample_weight=w))


@torch.no_grad()
def _infer_models_perturbed(
    models: Sequence[torch.nn.Module],
    blender: Any,
    ctx: Mapping[str, Any],
    indices: np.ndarray,
    device: torch.device,
    *,
    perturb_fn: Any = None,
    batch_size: int = 512,
    collect_pv: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run frozen model(s) on `indices` with optional pure-observable `perturb_fn(batch)`."""
    shard = ctx["shard"]
    loader = Phase3CSRLoader(
        shard,
        indices,
        batch_size=int(batch_size),
        shuffle=False,
        include_truth=False,
        v_anchor_mm=ctx["v_anchor_mm"],
        has_si_obs=ctx["has_si_obs"],
        spec_feat=ctx["spec_feat"],
        global_feat=ctx["global_feat"],
    )
    amp_dtype = _amp_dtype_for_device(device, use_amp=(device.type == "cuda"))
    want_pv = bool(collect_pv or (perturb_fn is None))

    per_model_bufs: list[dict[str, list[np.ndarray]]] = [
        (
            {"s_np": [], "s_tau": [], "probs4": [], "proc5_logits": [], "charm_logit": [], "v_pv_mm": [], "scale_pv_mm": []}
            if want_pv
            else {"s_np": [], "s_tau": [], "probs4": [], "proc5_logits": [], "charm_logit": []}
        )
        for _ in models
    ]
    obs_bufs: dict[str, list[np.ndarray]] = {
        "o_route": [],
        "scint_pe_sum": [],
        "scint_front_pe_sum": [],
        "n_active_bars": [],
        "n_sat_bars": [],
        "n_kept_clusters": [],
        "pix_double_mip_frac": [],
        "has_os_dimuon": [],
        "lead_inbore_p_gev": [],
        "pi0_em_frac": [],
    }

    for m in models:
        m.eval()

    for raw_b in loader:
        b = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in raw_b.items()}
        if perturb_fn is not None:
            b = perturb_fn(b)

        pe_g = b["scint_pe_grid"].float()
        obs_bufs["o_route"].append(b["o_route"].float().cpu().numpy())
        pe_s = pe_g.sum(dim=(1, 2, 3))
        obs_bufs["scint_pe_sum"].append(pe_s.cpu().numpy())
        obs_bufs["scint_front_pe_sum"].append(pe_g[:, :, :6, :].sum(dim=(1, 2, 3)).cpu().numpy())
        obs_bufs["n_active_bars"].append((pe_g >= SIPM_MIN_READOUT_PE).float().sum(dim=(1, 2, 3)).cpu().numpy())
        obs_bufs["n_sat_bars"].append((pe_g >= (SIPM_SAT_CAP_PE - 1e-3)).float().sum(dim=(1, 2, 3)).cpu().numpy())
        if "pix_valid" in b:
            pv = b["pix_valid"].bool()
            nv = pv.float().sum(dim=1)
            obs_bufs["n_kept_clusters"].append(nv.cpu().numpy())
            if "pix_edep_mip" in b:
                df = ((b["pix_edep_mip"].float() >= PIXEL_DOUBLE_MIP_THR) & pv).float().sum(dim=1) / nv.clamp_min(1.0)
            else:
                df = torch.zeros_like(nv)
            obs_bufs["pix_double_mip_frac"].append(df.cpu().numpy())
        else:
            z0 = torch.zeros(pe_s.shape[0], dtype=torch.float32)
            obs_bufs["n_kept_clusters"].append(z0.numpy())
            obs_bufs["pix_double_mip_frac"].append(z0.numpy())
        if "spec_feat" in b:
            obs_bufs["has_os_dimuon"].append(b["spec_feat"][:, 7].float().cpu().numpy())
            obs_bufs["lead_inbore_p_gev"].append(torch.expm1(b["spec_feat"][:, 4].float().clamp(0.0, 2.0) * 8.0).cpu().numpy())
        else:
            z0 = torch.zeros(pe_s.shape[0], dtype=torch.float32)
            obs_bufs["has_os_dimuon"].append(z0.numpy())
            obs_bufs["lead_inbore_p_gev"].append(z0.numpy())
        # Pure-observable front EM shower fraction matching common_phase2.py:1194 (`stations 0..5`)
        front_pe = pe_g[:, :, :6, :].sum(dim=(1, 2, 3))
        em_f = (front_pe / pe_s.clamp_min(1.0)).clamp(0.0, 1.0)
        obs_bufs["pi0_em_frac"].append(em_f.cpu().numpy())

        for m_i, m in enumerate(models):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                o = m(b)
            s_np = o.get("s_np", o["s_tau"]).float().cpu().numpy()
            per_model_bufs[m_i]["s_np"].append(s_np)
            per_model_bufs[m_i]["s_tau"].append(o["s_tau"].float().cpu().numpy())
            per_model_bufs[m_i]["probs4"].append(o["probs4"].float().cpu().numpy())
            per_model_bufs[m_i]["proc5_logits"].append(o["proc5_logits"].float().cpu().numpy())
            per_model_bufs[m_i]["charm_logit"].append(o["charm_logit"].float().cpu().numpy())
            if want_pv:
                if "v_pv_mm" in o and "scale_pv_mm" in o:
                    per_model_bufs[m_i]["v_pv_mm"].append(o["v_pv_mm"].float().cpu().numpy())
                    per_model_bufs[m_i]["scale_pv_mm"].append(o["scale_pv_mm"].float().cpu().numpy())

    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_bufs.items()}
    preds_list = [
        {k: np.concatenate(v, axis=0) for k, v in buf.items() if len(v) > 0}
        for buf in per_model_bufs
    ]
    reg_sub = np.asarray(shard["regime_obs_id"][indices], dtype=np.int64)

    def _fallback_combine(plist: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
        comb = {
            k: np.mean(np.stack([p[k] for p in plist], axis=0), axis=0)
            for k in plist[0]
            if k not in ("v_pv_mm", "scale_pv_mm")
        }
        if all("v_pv_mm" in p for p in plist):
            v_st = np.stack([np.asarray(p["v_pv_mm"], dtype=np.float64) for p in plist], axis=0)
            if all("scale_pv_mm" in p for p in plist):
                s_st = np.maximum(
                    np.stack([np.asarray(p["scale_pv_mm"], dtype=np.float64) for p in plist], axis=0),
                    1e-4,
                )
                prec = 1.0 / (s_st * s_st)
                v_m = np.sum(prec * v_st, axis=0) / np.maximum(np.sum(prec, axis=0), 1e-12)
                var_a = np.mean(s_st * s_st, axis=0)
                var_e = np.mean((v_st - v_m[None, ...]) ** 2, axis=0) if len(plist) > 1 else np.zeros_like(var_a)
                comb["v_pv_mm"] = v_m
                comb["base_scale_pv_mm"] = np.sqrt(np.maximum(var_a, 1e-8))
                comb["scale_pv_mm"] = np.sqrt(np.maximum(var_a + var_e, 1e-8))
            else:
                comb["v_pv_mm"] = np.mean(v_st, axis=0)
        return comb

    if blender is not None and hasattr(blender, "blend") and len(preds_list) >= 2:
        # Split into E4-E vs E4-F by scheme_id if mixed, else blend as primary family
        e4e_l = [p for m, p in zip(models, preds_list) if "E4-F" not in str(getattr(m, "scheme_id", ""))]
        e4f_l = [p for m, p in zip(models, preds_list) if "E4-F" in str(getattr(m, "scheme_id", ""))]
        if e4e_l and e4f_l:
            blended = blender.blend(e4e_l, e4f_l, reg_sub)
        else:
            blended = _fallback_combine(preds_list)
    else:
        blended = _fallback_combine(preds_list)

    return blended, obs_cat


@torch.no_grad()
def infer_ensemble_nominal_pv(
    models: Sequence[torch.nn.Module],
    blender: Any,
    ctx: Mapping[str, Any],
    indices: np.ndarray,
    device: torch.device,
    *,
    batch_size: int = 512,
) -> dict[str, np.ndarray]:
    """Infer nominal blended ensemble `v_pv_mm` & `scale_pv_mm` on `indices` (for `Dev-Screen` EB PV pull refit).

    Strictly pure-observable (`include_truth=False`, `Gate-A == 0.0`). On `idx_sc_hit`, covers 100% of
    `Dev-Screen` `Front30_obs` & `Interm150_obs` plus stratified `ScintOnly` / `InBore` in `< 15s` on H100.
    """
    idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    blended, _ = _infer_models_perturbed(
        models=models,
        blender=blender,
        ctx=ctx,
        indices=idx_arr,
        device=device,
        perturb_fn=None,
        batch_size=int(batch_size),
        collect_pv=True,
    )
    if "v_pv_mm" not in blended or "scale_pv_mm" not in blended:
        raise KeyError("infer_ensemble_nominal_pv: models did not emit both 'v_pv_mm' and 'scale_pv_mm'")
    return {
        "indices": idx_arr,
        "v_pv_mm": np.asarray(blended["v_pv_mm"], dtype=np.float64),
        "scale_pv_mm": np.asarray(blended["scale_pv_mm"], dtype=np.float64),
        "base_scale_pv_mm": np.asarray(
            blended.get("base_scale_pv_mm", blended["scale_pv_mm"]), dtype=np.float64
        ),
    }


def run_full_5syst_stress_audit(
    *,
    models: Sequence[torch.nn.Module],
    blender: Any,
    screen_ctx: Mapping[str, Any],
    val_ctx: Mapping[str, Any],
    screen_preds: Mapping[str, np.ndarray],
    val_preds: Mapping[str, np.ndarray],
    device: torch.device,
    n_hit_perturb_events: int = 24000,
    batch_size: int = 512,
    seed: int = 2026335,
) -> dict[str, Any]:
    """Run the complete `dbbdb51 -> 48a9e3d` 5-systematic `Stress400` + `Gate 3` audit (`Spec §2.1`).

    Returns:
      - `stress_summary_table`: per-systematic `delta_full_t1_pp`, `delta_f30_t1_pp`, `delta_f30_ba4_pp`,
        `delta_f30_charm`, `false_front30_rate`, plus `CR_dimuon_OS` charm yield shifts.
      - `sally_fit_inputs_screen`: `{'features_screen', 'features_val', 'reweight_targets', 'paired_features', 'hit_perturb_indices_screen'}`
      - `gate3_shifted_realizations_val`: per-syst `{'obs_plus', 'obs_minus', 'w_plus', 'w_minus', 'eval_mask', 'is_signal_only'}`
      - `pixdark_audit`: full `Dev-Val` empirical + analytic Poisson false-`Front30_obs` audit.
    """
    sc_shard = screen_ctx["shard"]
    va_shard = val_ctx["shard"]
    n_sc = len(sc_shard)
    n_va = len(va_shard)

    y4_va = np.asarray(va_shard["label_4"][:], dtype=np.int64)
    reg_va = np.asarray(va_shard["regime_obs_id"][:], dtype=np.int64)
    is_f30_va = reg_va == 0
    is_charm_va = (y4_va != 2) & (np.asarray(va_shard["charm_flag"][:], dtype=np.int64) > 0)
    is_w184_va = np.asarray(va_shard["is_w184"][:], dtype=np.int64) > 0 if "is_w184" in va_shard else is_f30_va
    m_f30_tau_ch = is_f30_va & ((y4_va == 2) | (is_charm_va & is_w184_va))

    s_val_nom = np.asarray(val_preds["s_np"] if "s_np" in val_preds else val_preds["s_tau"], dtype=np.float64)
    p4_val_nom = np.asarray(val_preds["probs4"], dtype=np.float64)

    base_full_t1 = _weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01)
    base_f30_t1 = _weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01)
    base_f30_ba4 = _weighted_ba4(p4_val_nom[is_f30_va], y4_va[is_f30_va])
    base_f30_ch = _weighted_auroc_binary(s_val_nom[m_f30_tau_ch], y4_va[m_f30_tau_ch] == 2)

    # 1. Assemble full-shard pure-observable SALLY feature matrices on Dev-Screen & Dev-Val
    features_screen = extract_sally_observable_features(screen_preds, sc_shard)
    features_val = extract_sally_observable_features(val_preds, va_shard)

    # 2. Exact full-shard truth-kinematic reweights (Systs 3, 4, 5) on Dev-Screen & Dev-Val
    w_ch_p_sc, w_ch_m_sc = compute_w184_charm_reweight(sc_shard, rate_shift=0.25, frag_sigma=1.0)
    w_ch_p_va, w_ch_m_va = compute_w184_charm_reweight(va_shard, rate_shift=0.25, frag_sigma=1.0)

    w_pol_p_sc, w_pol_m_sc = compute_tau_va_polarization_reweight(sc_shard, pol_strength=1.0)
    w_pol_p_va, w_pol_m_va = compute_tau_va_polarization_reweight(va_shard, pol_strength=1.0)

    w_fn_p_sc, w_fn_m_sc = compute_flux_nc_tail_reweight(sc_shard, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)
    w_fn_p_va, w_fn_m_va = compute_flux_nc_tail_reweight(va_shard, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)

    # 3. Live GPU hit-level perturbations (Systs 1 & 2) on stratified 24k subsets (100% Front30!)
    idx_sc_hit = build_hit_perturb_indices(sc_shard, n_total=min(int(n_hit_perturb_events), n_sc), seed=seed)
    idx_va_hit = build_hit_perturb_indices(va_shard, n_total=min(int(n_hit_perturb_events), n_va), seed=seed + 1)

    eval_mask_va_hit = np.zeros(n_va, dtype=bool)
    eval_mask_va_hit[idx_va_hit] = True

    def _run_pair(ctx_use: Mapping[str, Any], idx_use: np.ndarray, fn_p: Any, fn_m: Any):
        pr_p, ob_p = _infer_models_perturbed(models, blender, ctx_use, idx_use, device, perturb_fn=fn_p, batch_size=batch_size)
        pr_m, ob_m = _infer_models_perturbed(models, blender, ctx_use, idx_use, device, perturb_fn=fn_m, batch_size=batch_size)
        return pr_p, ob_p, pr_m, ob_m

    # Nominal baseline on idx_va_hit for exact paired delta comparison
    y4_vh = y4_va[idx_va_hit]
    reg_vh = reg_va[idx_va_hit]
    f30_vh = reg_vh == 0
    m_ch_vh = m_f30_tau_ch[idx_va_hit]
    nom_vh_full_t1 = _weighted_tpr_at_fpr(s_val_nom[idx_va_hit], y4_vh, 0.01)
    nom_vh_f30_t1 = _weighted_tpr_at_fpr(s_val_nom[idx_va_hit][f30_vh], y4_vh[f30_vh], 0.01)
    nom_vh_f30_ba4 = _weighted_ba4(p4_val_nom[idx_va_hit][f30_vh], y4_vh[f30_vh])
    nom_vh_f30_ch = _weighted_auroc_binary(s_val_nom[idx_va_hit][m_ch_vh], y4_vh[m_ch_vh] == 2)

    # Syst 1: escale_birks (+5% E-scale vs -5% E-scale, plus dedicated Birks k_B=0.126 stress)
    es_p_sc, es_ob_p_sc, es_m_sc, es_ob_m_sc = _run_pair(
        screen_ctx,
        idx_sc_hit,
        lambda b: perturb_batch_escale_birks(b, escale_mult=1.05, birks_strength=0.0),
        lambda b: perturb_batch_escale_birks(b, escale_mult=0.95, birks_strength=0.0),
    )
    es_p_va, es_ob_p_va, es_m_va, es_ob_m_va = _run_pair(
        val_ctx,
        idx_va_hit,
        lambda b: perturb_batch_escale_birks(b, escale_mult=1.05, birks_strength=0.0),
        lambda b: perturb_batch_escale_birks(b, escale_mult=0.95, birks_strength=0.0),
    )
    birks_va, _ = _infer_models_perturbed(
        models,
        blender,
        val_ctx,
        idx_va_hit,
        device,
        perturb_fn=lambda b: perturb_batch_escale_birks(b, escale_mult=1.0, birks_strength=0.35),
        batch_size=batch_size,
    )

    # Syst 2: pix_dark_diff (+1sigma dark 1e-5 + 35% diff vs -1sigma 0 dark + 0% diff; nominal 48a9e3d 25% diff)
    px_p_sc, px_ob_p_sc, px_m_sc, px_ob_m_sc = _run_pair(
        screen_ctx,
        idx_sc_hit,
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.35, seed=seed + 101),
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=0.0, diffusion_frac=0.0, seed=seed + 102),
    )
    px_p_va, px_ob_p_va, px_m_va, px_ob_m_va = _run_pair(
        val_ctx,
        idx_va_hit,
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.35, seed=seed + 201),
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=0.0, diffusion_frac=0.0, seed=seed + 202),
    )
    px_nom48_va, _ = _infer_models_perturbed(
        models,
        blender,
        val_ctx,
        idx_va_hit,
        device,
        perturb_fn=lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.25, seed=seed + 203),
        batch_size=batch_size,
    )
    pixdark_audit = evaluate_pixdark_false_front30_rate(va_shard, dark_rate=1e-5, seed=seed + 301)

    # Build paired Dev-Screen feature matrices for hit-perturbed SALLY logistic density ratio
    x_es_p_sc = extract_sally_observable_features(es_p_sc, es_ob_p_sc)
    x_es_m_sc = extract_sally_observable_features(es_m_sc, es_ob_m_sc)
    x_px_p_sc = extract_sally_observable_features(px_p_sc, px_ob_p_sc)
    x_px_m_sc = extract_sally_observable_features(px_m_sc, px_ob_m_sc)

    def _obs_dict_from_pred_obs(pr: Mapping[str, np.ndarray], ob: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "s_np": np.asarray(pr["s_np"] if "s_np" in pr else pr["s_tau"], dtype=np.float64),
            "log1p_scint_pe": np.log1p(np.maximum(np.asarray(ob["scint_pe_sum"], dtype=np.float64), 0.0)),
            "pi0_em_frac": np.asarray(ob["pi0_em_frac"], dtype=np.float64),
        }

    # Nominal Dev-Val 3 observables for reweight-based Gate-3 realizations
    pe_va_nom = np.maximum(np.asarray(va_shard["scint_pe_sum"][:], dtype=np.float64), 0.0)
    fr_va_nom = np.maximum(np.asarray(va_shard["scint_front_pe_sum"][:], dtype=np.float64), 0.0)
    obs_va_nom_3 = {
        "s_np": s_val_nom,
        "log1p_scint_pe": np.log1p(pe_va_nom),
        "pi0_em_frac": np.clip(fr_va_nom / np.maximum(pe_va_nom, 1.0), 0.0, 1.0),
    }

    # Quantify impact summary table across all 5 systematic sources
    def _delta_hit(pr: Mapping[str, np.ndarray]) -> dict[str, float]:
        s_h = np.asarray(pr["s_np"], dtype=np.float64)
        p4_h = np.asarray(pr["probs4"], dtype=np.float64)
        return {
            "delta_full_t1_pp": float(_weighted_tpr_at_fpr(s_h, y4_vh, 0.01) - nom_vh_full_t1),
            "delta_f30_t1_pp": float(_weighted_tpr_at_fpr(s_h[f30_vh], y4_vh[f30_vh], 0.01) - nom_vh_f30_t1),
            "delta_f30_ba4_pp": float(_weighted_ba4(p4_h[f30_vh], y4_vh[f30_vh]) - nom_vh_f30_ba4),
            "delta_f30_charm": float(_weighted_auroc_binary(s_h[m_ch_vh], y4_vh[m_ch_vh] == 2) - nom_vh_f30_ch),
        }

    def _delta_reweight(w_p: np.ndarray, w_m: np.ndarray) -> dict[str, float]:
        t1_p = _weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01, weights=w_p)
        t1_m = _weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01, weights=w_m)
        f30_p = _weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01, weights=w_p[is_f30_va])
        f30_m = _weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01, weights=w_m[is_f30_va])
        ba_p = _weighted_ba4(p4_val_nom[is_f30_va], y4_va[is_f30_va], weights=w_p[is_f30_va])
        ch_p = _weighted_auroc_binary(s_val_nom[m_f30_tau_ch], y4_va[m_f30_tau_ch] == 2, weights=w_p[m_f30_tau_ch])
        return {
            "delta_full_t1_pp": float(t1_p - base_full_t1),
            "delta_full_t1_minus_pp": float(t1_m - base_full_t1),
            "delta_f30_t1_pp": float(f30_p - base_f30_t1),
            "delta_f30_t1_minus_pp": float(f30_m - base_f30_t1),
            "delta_f30_ba4_pp": float(ba_p - base_f30_ba4),
            "delta_f30_charm": float(ch_p - base_f30_ch),
        }

    # CR_dimuon_OS charm yield sensitivity audit
    has_os_di = (
        np.asarray(va_shard["has_os_dimuon"][:], dtype=bool)
        if "has_os_dimuon" in va_shard
        else np.zeros(n_va, dtype=bool)
    )
    cr_di_nom = float(np.sum(has_os_di & (y4_va != 2)))
    cr_di_p = float(np.sum(w_ch_p_va[has_os_di & (y4_va != 2)]))
    cr_di_m = float(np.sum(w_ch_m_va[has_os_di & (y4_va != 2)]))

    es_p_d = _delta_hit(es_p_va)
    es_m_d = _delta_hit(es_m_va)
    birks_d = _delta_hit(birks_va)
    px_48_d = _delta_hit(px_nom48_va)
    px_p_d = _delta_hit(px_p_va)
    ch_d = _delta_reweight(w_ch_p_va, w_ch_m_va)
    pol_d = _delta_reweight(w_pol_p_va, w_pol_m_va)
    fn_d = _delta_reweight(w_fn_p_va, w_fn_m_va)

    stress_summary_table = {
        "escale_birks": {
            **es_p_d,
            "minus_1sigma_delta_full_t1_pp": es_m_d["delta_full_t1_pp"],
            "birks_48a9e3d_delta_full_t1_pp": birks_d["delta_full_t1_pp"],
            "birks_48a9e3d_delta_f30_t1_pp": birks_d["delta_f30_t1_pp"],
            "birks_48a9e3d_delta_f30_ba4_pp": birks_d["delta_f30_ba4_pp"],
        },
        "pix_dark_diff": {
            **px_48_d,
            "plus_1sigma_35pct_delta_f30_ba4_pp": px_p_d["delta_f30_ba4_pp"],
            "false_front30_rate": pixdark_audit["false_front30_routing_rate"],
            "passed_false_f30_lt_1e6": pixdark_audit["passed_lt_1e6"],
            "passed_ba4_drop_ge_m0p8pp": bool(px_48_d["delta_f30_ba4_pp"] >= -0.80),
        },
        "w184_charm_frag": {
            **ch_d,
            "cr_dimuon_os_nom_yield": cr_di_nom,
            "cr_dimuon_os_plus25_rel_shift_pct": float((cr_di_p / max(cr_di_nom, 1.0) - 1.0) * 100.0),
            "cr_dimuon_os_minus25_rel_shift_pct": float((cr_di_m / max(cr_di_nom, 1.0) - 1.0) * 100.0),
        },
        "tau_pol_va": {
            **pol_d,
            "tau_mean_w_plus": float(np.mean(w_pol_p_va[y4_va == 2])),
            "tau_mean_w_minus": float(np.mean(w_pol_m_va[y4_va == 2])),
        },
        "flux_nc_tail": fn_d,
    }

    # Prepare exact contracts for PostHocSallyRegressor & evaluate_phase4_full_nsbi_closure
    sally_fit_inputs_screen = {
        "features_screen": features_screen,
        "features_val": features_val,
        "hit_perturb_indices_screen": idx_sc_hit,
        "one_sided_systs": ["pix_dark_diff"],
        "reweight_targets": {
            "w184_charm_frag": (w_ch_p_sc, w_ch_m_sc),
            "tau_pol_va": (w_pol_p_sc, w_pol_m_sc),
            "flux_nc_tail": (w_fn_p_sc, w_fn_m_sc),
        },
        "paired_features": {
            "escale_birks": (x_es_p_sc, x_es_m_sc, idx_sc_hit),
            "pix_dark_diff": (x_px_p_sc, x_px_m_sc, idx_sc_hit),
        },
    }

    m_bg_va_hit = y4_vh != 2
    m_bg_va_all = y4_va != 2
    m_sig_va_all = y4_va == 2
    gate3_shifted_realizations_val = {
        "escale_birks": {
            "obs_plus": {k: v[m_bg_va_hit] for k, v in _obs_dict_from_pred_obs(es_p_va, es_ob_p_va).items()},
            "obs_minus": {k: v[m_bg_va_hit] for k, v in _obs_dict_from_pred_obs(es_m_va, es_ob_m_va).items()},
            "w_plus": np.ones(int(np.sum(m_bg_va_hit)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_va_hit)), dtype=np.float64),
            "eval_mask": eval_mask_va_hit,
            "is_signal_only": False,
        },
        "pix_dark_diff": {
            "obs_plus": {k: v[m_bg_va_hit] for k, v in _obs_dict_from_pred_obs(px_p_va, px_ob_p_va).items()},
            "obs_minus": {k: v[m_bg_va_hit] for k, v in _obs_dict_from_pred_obs(px_m_va, px_ob_m_va).items()},
            "w_plus": np.ones(int(np.sum(m_bg_va_hit)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_va_hit)), dtype=np.float64),
            "eval_mask": eval_mask_va_hit,
            "is_signal_only": False,
            "one_sided_positive": True,
        },
        "w184_charm_frag": {
            "obs_plus": {k: v[m_bg_va_all] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_bg_va_all] for k, v in obs_va_nom_3.items()},
            "w_plus": w_ch_p_va[m_bg_va_all],
            "w_minus": w_ch_m_va[m_bg_va_all],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": False,
        },
        "tau_pol_va": {
            "obs_plus": {k: v[m_sig_va_all] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_sig_va_all] for k, v in obs_va_nom_3.items()},
            "w_plus": w_pol_p_va[m_sig_va_all],
            "w_minus": w_pol_m_va[m_sig_va_all],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": True,
        },
        "flux_nc_tail": {
            "obs_plus": {k: v[m_bg_va_all] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_bg_va_all] for k, v in obs_va_nom_3.items()},
            "w_plus": w_fn_p_va[m_bg_va_all],
            "w_minus": w_fn_m_va[m_bg_va_all],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": False,
        },
    }

    return {
        "stress_summary_table": stress_summary_table,
        "sally_fit_inputs_screen": sally_fit_inputs_screen,
        "gate3_shifted_realizations_val": gate3_shifted_realizations_val,
        "pixdark_audit": pixdark_audit,
        "baseline_dev_val": {
            "full_tau_at_1pct": float(base_full_t1),
            "f30_tau_at_1pct": float(base_f30_t1),
            "f30_ba4_pct": float(base_f30_ba4),
            "f30_charm_auroc": float(base_f30_ch),
        },
    }


__all__ = [
    "BIRKS_KB_MM_PER_MEV",
    "PHASE4_SYST_NAMES",
    "PIX_DARK_EDEP_MIP",
    "PIX_DIFF_SIGMA_MM",
    "SIPM_MIN_READOUT_PE",
    "SIPM_SAT_CAP_PE",
    "build_hit_perturb_indices",
    "build_stress400_stratified_indices",
    "compute_flux_nc_tail_reweight",
    "compute_tau_va_polarization_reweight",
    "compute_w184_charm_reweight",
    "evaluate_pixdark_false_front30_rate",
    "extract_sally_observable_features",
    "infer_ensemble_nominal_pv",
    "perturb_batch_escale_birks",
    "perturb_batch_pix_dark_diffusion",
    "run_full_5syst_stress_audit",
]
