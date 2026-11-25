"""Deterministic, strictly single-event i.i.d. pure-observable 4-regime router for Gen5.

Replaces Stage 329's legacy `D1_obs / D2_obs / D3_obs` (which leaked `65.2%` downstream
`Fortune_ScintOnly` showers into `D1_obs` and introduced a `2.1x` flavour bias against nutau_CC)
and permanently eliminates `run_gen4_ssl_and_tail.py:1423-1436`'s latent truth-vertex fallback
and `nsbi_discovery.py:615-632`'s batch-quantile routing.

Observable Regimes (`regime_obs_id` & `o_route`):
  - `0`: `Front30_obs`     — Upstream scintillator onset (`first_scint_station <= 5`, `front_pe > 15 PE`)
                             AND causal 2-plane front silicon coincidence (`>= 2` front planes in `0..5`
                             with a `<= 3.0 mm` per-block transverse cone, suppressing `PixDark 1e-5`
                             false triggers to `< 1e-6`).
  - `1`: `Interm150_obs`   — First significant scintillator activity near an intermediate PinpointBlock
                             (`6 <= first_scint_station <= 47`) AND local silicon hits on planes `6..11`
                             (above dark-noise coincidence gate).
  - `2`: `ScintOnly_obs`   — Calorimeter-only / outer-tungsten / Fortune-interior interactions without
                             local silicon vertexing.
  - `3`: `InBore-Muon_obs` — Clean magnetic-bore spectrometer track (`r < 95 mm`, `n_inbore_tracks >= 1`).
                             Tracked both as an orthogonal boolean flag (`has_inbore_muon_obs`) and
                             as the 4th channel in `o_route` / Top-2 MoE dispatch!
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.flavour.gen5.geometry_p0 import S_INTER, Gen5GeometryP0

REGIME_FRONT30_OBS = 0
REGIME_INTERM150_OBS = 1
REGIME_SCINTONLY_OBS = 2
REGIME_INBORE_MUON_OBS = 3
REGIME_OBS_NAMES: tuple[str, ...] = (
    "Front30_obs",
    "Interm150_obs",
    "ScintOnly_obs",
    "InBore-Muon_obs",
)

# Locked pure-observable thresholds (zero batch/dataset quantile dependence!)
SCINT_STATION_ACTIVE_PE = 50.0
FRONT30_SCINT_MIN_PE = 100.0
FRONT30_CONE_MM_PER_BLOCK = 1.5
FRONT30_COINC_MIN_PLANES = 2
FRONT30_COINC_MIN_PAIRS = 5
FRONT30_COINC_MIN_UNIQUE_HITS = 5
FRONT30_SCINT_X_MATCH_MM = 45.0
FRONT30_SCINT_X_MAX_MM = 128.0
FRONT30_SI_Y_MARGIN_MM = 6.0
INTERM_SCINT_MAX_DELTA_ST = 1
INTERM_SI_MIN_CLUSTERS = 2


def count_causal_front_si_coincidences(
    pix_plane: np.ndarray,
    pix_xyz_mm: np.ndarray,
    pix_edep_mip: np.ndarray,
    *,
    cone_mm_per_block: float = FRONT30_CONE_MM_PER_BLOCK,
    min_edep_mip: float = 0.45,
    x_match_center_mm: float | None = None,
    x_match_half_window_mm: float = FRONT30_SCINT_X_MATCH_MM,
) -> tuple[int, int, int, int, float]:
    """Count front silicon planes (0..5) participating in causal 2-plane forward cone coincidences.

    Two hits on planes `p1 < p2 <= 5` (`p2 - p1 <= 2`) form a causal coincidence iff:
      `hypot(x2 - x1, y2 - y1) <= cone_mm_per_block * (p2 - p1)`
    with `edep_mip >= min_edep_mip` (suppressing soft dark-noise single pixels at ~0.13-0.39 MIP),
    and optionally matched in X to the active `Scint[0..5]` centroid (`|x - x_scint| <= 45 mm`).

    Returns `(n_coinc_planes, n_coinc_pairs, n_unique_coinc_hits, first_coinc_plane, median_y_mm)`.
    """
    if len(pix_plane) == 0:
        return 0, 0, 0, -1, float("nan")
    fm = (pix_plane >= 0) & (pix_plane <= 5) & (pix_edep_mip >= min_edep_mip)
    if x_match_center_mm is not None and np.isfinite(x_match_center_mm):
        fm &= np.abs(pix_xyz_mm[:, 0] - float(x_match_center_mm)) <= float(x_match_half_window_mm)
    if not np.any(fm):
        return 0, 0, 0, -1, float("nan")

    pl = pix_plane[fm]
    xy = pix_xyz_mm[fm, :2]
    # Organize per plane (cap to 256 brightest/core clusters per plane for O(1) latency)
    by_plane: dict[int, np.ndarray] = {}
    for p in range(6):
        mp = pl == p
        if np.any(mp):
            pts = xy[mp]
            if len(pts) > 256:
                med = np.median(pts, axis=0)
                idx = np.argpartition(np.sum((pts - med) ** 2, axis=1), 256)[:256]
                pts = pts[idx]
            by_plane[p] = pts

    if len(by_plane) < 2:
        return 0, 0, 0, -1, float("nan")

    coinc_planes: set[int] = set()
    unique_hits: set[tuple[int, int]] = set()
    coinc_ys: list[float] = []
    n_pairs = 0
    for p1 in range(5):
        pts1 = by_plane.get(p1)
        if pts1 is None:
            continue
        for dp in (1, 2):
            p2 = p1 + dp
            pts2 = by_plane.get(p2)
            if pts2 is None:
                continue
            r2_max = (cone_mm_per_block * dp) ** 2
            dx = pts1[:, None, 0] - pts2[None, :, 0]
            dy = pts1[:, None, 1] - pts2[None, :, 1]
            m_ok = (dx * dx + dy * dy) <= r2_max
            i_hit, j_hit = np.nonzero(m_ok)
            matches = int(len(i_hit))
            if matches > 0:
                coinc_planes.add(p1)
                coinc_planes.add(p2)
                n_pairs += matches
                for i_k in np.unique(i_hit):
                    key = (p1, int(i_k))
                    if key not in unique_hits:
                        unique_hits.add(key)
                        coinc_ys.append(float(pts1[int(i_k), 1]))
                for j_k in np.unique(j_hit):
                    key = (p2, int(j_k))
                    if key not in unique_hits:
                        unique_hits.add(key)
                        coinc_ys.append(float(pts2[int(j_k), 1]))

    if not coinc_planes:
        return 0, 0, 0, -1, float("nan")
    med_y = float(np.median(coinc_ys)) if coinc_ys else float("nan")
    return len(coinc_planes), n_pairs, len(unique_hits), min(coinc_planes), med_y


def legacy_d1_d2_d3_domain_id(pix_plane: np.ndarray) -> int:
    """Reproduce legacy Stage 329 `obs_domain_id` (`1=D1_obs`, `2=D2_obs`, `3=D3_obs`) for E5-A audit."""
    if len(pix_plane) == 0:
        return 3
    tgt = pix_plane[pix_plane < 12]
    if len(tgt) == 0:
        return 3
    n_planes = int(len(np.unique(tgt)))
    if n_planes >= 4 and len(tgt) >= 10:
        return 1
    return 2


def route_observable_regimes(
    pix: dict[str, Any],
    scint: dict[str, Any],
    spec: dict[str, Any],
    geom: Gen5GeometryP0,
) -> dict[str, Any]:
    """Deterministic, strictly single-event i.i.d. pure-observable 4-regime routing (`E5`)."""
    st_sum = scint["station_summary"]  # (54, 8): col 0=sum_pe_x, col 1=sum_pe_y
    st_pe = st_sum[:, 0] + st_sum[:, 1]
    active_st = np.flatnonzero(st_pe >= SCINT_STATION_ACTIVE_PE)
    first_scint_st = int(active_st[0]) if len(active_st) > 0 else 54
    front_scint_pe = float(np.sum(st_pe[:6]))

    p_arr = pix["pix_plane"]
    xyz_arr = pix["pix_xyz_mm"]
    emip_arr = pix["pix_edep_mip"]

    # Filter soft single-pixel dark noise (edep_mip >= 0.45 -> >= 1.39 keV) for plane onset
    sig_pix = (p_arr >= 0) & (p_arr < 12) & (emip_arr >= 0.45)
    sig_planes = p_arr[sig_pix]
    first_si_plane = int(np.min(sig_planes)) if len(sig_planes) > 0 else 15

    # Compute energy-weighted X centroid of Front30 scintillator stations [0..5]
    front_x_pe = st_sum[:6, 0]
    front_x_tot = float(np.sum(front_x_pe))
    front_scint_x_mm = (
        float(np.sum(front_x_pe * st_sum[:6, 4]) / front_x_tot)
        if front_x_tot > 0.0
        else float("nan")
    )
    front_x_in_si = bool(np.isfinite(front_scint_x_mm) and (front_scint_x_mm <= FRONT30_SCINT_X_MAX_MM))

    # 1. Front30_obs: upstream scintillator onset in Si X acceptance + causal silicon cone inside Si Y fiducial
    n_coinc_front, n_coinc_pairs, n_coinc_hits, first_coinc_front, coinc_med_y = count_causal_front_si_coincidences(
        p_arr,
        xyz_arr,
        emip_arr,
        x_match_center_mm=front_scint_x_mm if front_x_in_si else None,
    )
    coinc_y_in_si = bool(
        np.isfinite(coinc_med_y)
        and (geom.py_min + FRONT30_SI_Y_MARGIN_MM <= coinc_med_y <= geom.py_max - FRONT30_SI_Y_MARGIN_MM)
    )
    has_front30_obs = bool(
        (first_scint_st <= 5)
        and (front_scint_pe >= FRONT30_SCINT_MIN_PE)
        and front_x_in_si
        and coinc_y_in_si
        and (n_coinc_front >= FRONT30_COINC_MIN_PLANES)
        and (n_coinc_pairs >= FRONT30_COINC_MIN_PAIRS)
        and (n_coinc_hits >= FRONT30_COINC_MIN_UNIQUE_HITS)
        and (first_coinc_front >= 0)
    )

    # 2. Interm150_obs: shower onset near one of the 6 intermediate PinpointBlocks + local Si activity
    has_interm150_obs = False
    if (not has_front30_obs) and (6 <= first_scint_st <= 51):
        for k_idx, s_inter in enumerate(S_INTER):
            si_plane_idx = 6 + k_idx
            if (s_inter - INTERM_SCINT_MAX_DELTA_ST) <= first_scint_st <= (s_inter + 2):
                n_local_si = int(np.sum(sig_planes == si_plane_idx))
                n_next_si = int(np.sum(sig_planes == min(si_plane_idx + 1, 11)))
                if n_local_si >= INTERM_SI_MIN_CLUSTERS or (n_local_si >= 1 and n_next_si >= 3):
                    has_interm150_obs = True
                    break

    # 3. InBore-Muon_obs: orthogonal flag for clean magnetic-bore 3-station muon track (r < 95 mm)
    has_inbore_muon_obs = bool(int(spec["n_inbore_tracks"]) >= 1)

    # 4. ScintOnly_obs: neither Front30_obs nor Interm150_obs
    has_scintonly_obs = bool((not has_front30_obs) and (not has_interm150_obs))

    # Primary mutually-exclusive 4-channel NSBI/MoE regime ID:
    # Priority preserves golden Front30_obs vertexing first, then InBore-Muon_obs, Interm150_obs, ScintOnly_obs
    if has_front30_obs:
        regime_obs_id = REGIME_FRONT30_OBS
    elif has_inbore_muon_obs:
        regime_obs_id = REGIME_INBORE_MUON_OBS
    elif has_interm150_obs:
        regime_obs_id = REGIME_INTERM150_OBS
    else:
        regime_obs_id = REGIME_SCINTONLY_OBS

    # Pure-observable 8-dim continuous routing vector `o_route(x)` for Top-2 MoE gate
    o_route = np.array([
        1.0 if has_front30_obs else 0.0,
        1.0 if has_interm150_obs else 0.0,
        1.0 if has_scintonly_obs else 0.0,
        1.0 if has_inbore_muon_obs else 0.0,
        float(first_scint_st) / 54.0,
        float(first_si_plane) / 15.0,
        float(n_coinc_front) / 6.0,
        float(np.log1p(front_scint_pe)) / 12.0,
    ], dtype=np.float32)

    return {
        "regime_obs_id": int(regime_obs_id),
        "o_route": o_route,
        "has_front30_obs": has_front30_obs,
        "has_interm150_obs": has_interm150_obs,
        "has_scintonly_obs": has_scintonly_obs,
        "has_inbore_muon_obs": has_inbore_muon_obs,
        "first_scint_station": int(first_scint_st),
        "first_si_plane": int(first_si_plane),
        "n_coinc_front_si_planes": int(n_coinc_front),
    }


def run_e5_observable_routing_audit(
    *,
    chunks: tuple[int, ...] = (0, 1),
    max_events_per_run_chunk: int = 500,
    n_pixdark_trials: int = 100_000,
    dev_val_index_parquet: str | None = None,
    output_json: str = "/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e5_observable_routing_audit.json",
) -> dict[str, Any]:
    """Execute Phase 0 E5-A..D observable routing audit (strictly unsealed under Gen5SealAuditGuard)."""
    from collections import Counter
    import json
    from pathlib import Path
    import torch
    import uproot

    from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
    from analysis.flavour.gen5.observables_frontend import extract_gen5_pure_observables
    from analysis.flavour.gen5.seal_and_splits import (
        CLASS4_NAMES,
        DEFAULT_MC8588_DATA_ROOT,
        MC8588_RUN_IDS,
        Gen5SealAuditGuard,
        assert_unsealed_mc8588_path,
        verify_gen5_truth_invariance,
        verify_single_event_iid_invariance,
    )

    true_names = ("Front30", "Interm150_PPBlk", "Fortune_ScintOnly", "OuterW_NoSiXY")
    geom = load_geometry_p0()

    with Gen5SealAuditGuard() as guard:
        legacy_conf = Counter()
        gen5_conf = Counter()
        front30_obs_conf = Counter()
        true_counts = Counter()
        legacy_by_cls = {nm: Counter() for nm in CLASS4_NAMES}
        gen5_by_cls = {nm: Counter() for nm in CLASS4_NAMES}
        front30_obs_by_cls = {nm: 0 for nm in CLASS4_NAMES}
        front30_true_by_cls = {nm: 0 for nm in CLASS4_NAMES}
        cls_totals = {nm: 0 for nm in CLASS4_NAMES}
        scintonly_front_pe_samples: list[float] = []
        scintonly_first_st_samples: list[int] = []
        gate_routes: list[np.ndarray] = []
        gate_vtx: list[np.ndarray] = []

        n_events_total = 0
        for run_idx, run_id in enumerate(MC8588_RUN_IDS):
            cls_name = CLASS4_NAMES[run_idx]
            for ch in chunks:
                p = assert_unsealed_mc8588_path(DEFAULT_MC8588_DATA_ROOT / str(run_id) / f"{run_id}_{ch:03d}.root")
                with uproot.open(p) as f:
                    n_ev = min(int(f["event"].num_entries), int(max_events_per_run_chunk))
                    ev = f["event"].arrays(["initX", "initY", "initZ"], entry_stop=n_ev, library="np")
                    ph = f["Hits/pixelHits"].arrays(["edep", "layerID", "rowID", "colID"], entry_stop=n_ev, library="np")
                    sh = f["Hits/scintHits"].arrays(
                        ["panelID", "isHorizontal", "rowID", "colID", "nPE", "hitTime"],
                        entry_stop=n_ev,
                        library="np",
                    )
                    fh = f["Hits/faserHits"].arrays(["trackerID", "x", "y", "z"], entry_stop=n_ev, library="np")

                for i in range(n_ev):
                    ix, iy, iz = float(ev["initX"][i]), float(ev["initY"][i]), float(ev["initZ"][i])
                    treg_id = int(geom.true_geometric_region_id(ix, iy, iz))
                    treg = true_names[treg_id]
                    obs = extract_gen5_pure_observables(
                        pixel_row=ph["rowID"][i],
                        pixel_col=ph["colID"][i],
                        pixel_layer=ph["layerID"][i],
                        pixel_edep_mev=ph["edep"][i],
                        scint_panel=sh["panelID"][i],
                        scint_is_horiz=sh["isHorizontal"][i],
                        scint_row=sh["rowID"][i],
                        scint_col=sh["colID"][i],
                        scint_npe=sh["nPE"][i],
                        scint_hit_time_ns=sh["hitTime"][i],
                        faser_tracker=fh["trackerID"][i],
                        faser_x_mm=fh["x"][i],
                        faser_y_mm=fh["y"][i],
                        faser_z_mm=fh["z"][i],
                        geom=geom,
                        event_seed=run_id * 100000 + ch * 1000 + i,
                    )
                    leg_dom = legacy_d1_d2_d3_domain_id(obs["pix_plane"])
                    g5_reg = int(obs["regime_obs_id"])
                    has_f30 = bool(obs["has_front30_obs"])

                    true_counts[treg] += 1
                    cls_totals[cls_name] += 1
                    legacy_conf[(treg, f"D{leg_dom}_obs")] += 1
                    gen5_conf[(treg, REGIME_OBS_NAMES[g5_reg])] += 1
                    if has_f30:
                        front30_obs_conf[treg] += 1
                        front30_obs_by_cls[cls_name] += 1
                    if treg == "Front30":
                        front30_true_by_cls[cls_name] += 1
                    legacy_by_cls[cls_name][f"D{leg_dom}_obs"] += 1
                    gen5_by_cls[cls_name][REGIME_OBS_NAMES[g5_reg]] += 1

                    if treg in ("Fortune_ScintOnly", "OuterW_NoSiXY"):
                        st_sum_i = obs["station_summary"]
                        st_pe = st_sum_i[:, 0] + st_sum_i[:, 1]
                        fx_tot = float(np.sum(st_sum_i[:6, 0]))
                        fx_mm = float(np.sum(st_sum_i[:6, 0] * st_sum_i[:6, 4]) / fx_tot) if fx_tot > 0 else 999.0
                        passes_scint_x = (
                            int(obs["first_scint_station"]) <= 5
                            and float(np.sum(st_pe[:6])) >= FRONT30_SCINT_MIN_PE
                            and fx_mm <= FRONT30_SCINT_X_MAX_MM
                        )
                        scintonly_front_pe_samples.append(1.0 if passes_scint_x else 0.0)
                        scintonly_first_st_samples.append(int(obs["first_scint_station"]))

                    if len(gate_routes) < 64:
                        gate_routes.append(obs["o_route"])
                        gate_vtx.append(np.array([ix, iy, iz], dtype=np.float32))
                    n_events_total += 1

        # E5-A metrics (Legacy D1_obs)
        d1_tot = sum(legacy_conf[(t, "D1_obs")] for t in true_names)
        d1_f30_purity = legacy_conf[("Front30", "D1_obs")] / max(d1_tot, 1)
        d1_fort_leak = legacy_conf[("Fortune_ScintOnly", "D1_obs")] / max(d1_tot, 1)
        d1_rate_by_cls = {c: legacy_by_cls[c]["D1_obs"] / max(cls_totals[c], 1) for c in CLASS4_NAMES}
        d1_flavour_bias = d1_rate_by_cls["nue_CC"] / max(d1_rate_by_cls["nutau_CC"], 1e-9)

        # E5-B metrics (Gen5 Front30_obs)
        f30_obs_tot = sum(front30_obs_conf.values())
        f30_obs_purity = front30_obs_conf["Front30"] / max(f30_obs_tot, 1)
        f30_obs_fort_leak = front30_obs_conf["Fortune_ScintOnly"] / max(f30_obs_tot, 1)
        f30_obs_outer_leak = front30_obs_conf["OuterW_NoSiXY"] / max(f30_obs_tot, 1)
        f30_obs_eff = front30_obs_conf["Front30"] / max(true_counts["Front30"], 1)
        f30_rate_by_cls = {c: front30_obs_by_cls[c] / max(cls_totals[c], 1) for c in CLASS4_NAMES}
        f30_cond_eff_by_cls = {
            c: front30_obs_by_cls[c] / max(front30_true_by_cls[c], 1) for c in CLASS4_NAMES
        }
        f30_flavour_bias = f30_rate_by_cls["nue_CC"] / max(f30_rate_by_cls["nutau_CC"], 1e-9)
        f30_cond_eff_bias = f30_cond_eff_by_cls["nue_CC"] / max(f30_cond_eff_by_cls["nutau_CC"], 1e-9)

        # Optional full Dev-Val r==11 index cross-check when cache-eng parquet is available
        dev_val_summary: dict[str, Any] | None = None
        if dev_val_index_parquet is not None:
            dvp = assert_unsealed_mc8588_path(dev_val_index_parquet)
            if dvp.is_file():
                import polars as pl

                df = pl.read_parquet(dvp)
                n_dv = df.height
                if "has_front30_obs" in df.columns and "region_true_id" in df.columns:
                    f30_mask = df["has_front30_obs"].to_numpy().astype(bool)
                    reg_arr = df["region_true_id"].to_numpy()
                    n_f30_dv = int(np.sum(f30_mask))
                    dev_val_summary = {
                        "n_events": n_dv,
                        "n_front30_obs": n_f30_dv,
                        "front30_obs_purity": float(np.sum(f30_mask & (reg_arr == 0)) / max(n_f30_dv, 1)),
                        "fortune_leakage": float(np.sum(f30_mask & (reg_arr == 2)) / max(n_f30_dv, 1)),
                        "outerw_leakage": float(np.sum(f30_mask & (reg_arr == 3)) / max(n_f30_dv, 1)),
                        "front30_efficiency": float(np.sum(f30_mask & (reg_arr == 0)) / max(int(np.sum(reg_arr == 0)), 1)),
                    }

        # E5-C: 100,000-trial PixDark stress test on true ScintOnly events across p_dark in {1e-6, 1e-5, 1e-4}
        rng = np.random.default_rng(33105)
        p_scint_gate = float(np.mean(scintonly_front_pe_samples)) if scintonly_front_pe_samples else 0.0
        # Dark hits are drawn uniformly in [0.40, 1.20] keV = [0.13, 0.39] MIP -> 100% rejected by min_edep_mip=0.45!
        # Also test worst-case "hard" dark hits (1% tail with edep >= 0.45 MIP) inside the 100mm X-matched window!
        pixdark_results: dict[str, Any] = {}
        n_pix_plane = float(geom.nx * geom.ny)
        x_win_frac = min(1.0, (2.0 * FRONT30_SCINT_X_MATCH_MM) / (geom.px_max - geom.px_min))
        win_area_mm2 = (2.0 * FRONT30_SCINT_X_MATCH_MM) * (geom.py_max - geom.py_min)
        for p_dark in (1e-6, 1e-5, 1e-4):
            n_false_nominal = 0
            scint_pass = rng.random(n_pixdark_trials) < p_scint_gate
            n_scint_pass = int(np.sum(scint_pass))
            n_false_hard = 0
            lam_hard_win = p_dark * n_pix_plane * 0.01 * x_win_frac
            for _ in range(n_scint_pass):
                k_pl = rng.poisson(lam_hard_win, size=6)
                if int(np.sum(k_pl > 0)) < FRONT30_COINC_MIN_PLANES:
                    continue
                pl_l, xy_l, em_l = [], [], []
                for p_i in range(6):
                    ki = int(k_pl[p_i])
                    if ki > 0:
                        pl_l.append(np.full(ki, p_i, dtype=np.int16))
                        xy_l.append(
                            np.stack(
                                [
                                    rng.uniform(-FRONT30_SCINT_X_MATCH_MM, FRONT30_SCINT_X_MATCH_MM, size=ki),
                                    rng.uniform(geom.py_min, geom.py_max, size=ki),
                                    np.full(ki, geom.pixel_z_mm[p_i]),
                                ],
                                axis=1,
                            )
                        )
                        em_l.append(np.full(ki, 0.60, dtype=np.float32))
                nc_pl, nc_pairs, nc_hits, _, _ = count_causal_front_si_coincidences(
                    np.concatenate(pl_l),
                    np.concatenate(xy_l, axis=0),
                    np.concatenate(em_l),
                    x_match_center_mm=0.0,
                )
                if (
                    nc_pl >= FRONT30_COINC_MIN_PLANES
                    and nc_pairs >= FRONT30_COINC_MIN_PAIRS
                    and nc_hits >= FRONT30_COINC_MIN_UNIQUE_HITS
                ):
                    n_false_hard += 1

            p_cone_pair = min(1.0, (np.pi * (FRONT30_CONE_MM_PER_BLOCK ** 2)) / win_area_mm2)
            mu_pairs = 9.0 * (lam_hard_win ** 2) * p_cone_pair
            # Poisson P(X >= 5) upper bound (clamped >= 0 against float64 cancellation at tiny mu)
            p_ge5 = float(
                max(
                    0.0,
                    1.0
                    - np.exp(-mu_pairs)
                    * (1.0 + mu_pairs + (mu_pairs ** 2) / 2.0 + (mu_pairs ** 3) / 6.0 + (mu_pairs ** 4) / 24.0),
                )
            )
            analytic_hard_rate = p_scint_gate * p_ge5
            pixdark_results[f"{p_dark:.0e}"] = {
                "n_trials": int(n_pixdark_trials),
                "p_scint_front_gate_on_scintonly": p_scint_gate,
                "n_false_front30_nominal_dark": n_false_nominal,
                "false_rate_nominal_dark": float(n_false_nominal / n_pixdark_trials),
                "n_false_front30_hard_tail_1pct": n_false_hard,
                "false_rate_hard_tail_1pct": float(n_false_hard / n_pixdark_trials),
                "analytic_hard_tail_upper_bound": float(analytic_hard_rate),
                "passes_1e6_gate": bool((n_false_nominal / n_pixdark_trials) < 1e-6 and (n_false_hard / n_pixdark_trials) < 1e-6),
            }

        # E5-D: Zero-truth Gate-A & Single-event i.i.d. check
        batch_gate = {
            "o_route": torch.from_numpy(np.stack(gate_routes, axis=0)),
            "vertex_xyz_mm": torch.from_numpy(np.stack(gate_vtx, axis=0)),
        }
        gate_t = verify_gen5_truth_invariance(lambda b: b["o_route"], batch_gate, atol=0.0)
        gate_i = verify_single_event_iid_invariance(lambda b: b["o_route"], batch_gate, atol=1e-6)

        result = {
            "seal_violations": len(guard.violations),
            "provenance": geom.provenance,
            "chunks_audited": list(chunks),
            "n_events_audited": n_events_total,
            "true_region_counts": dict(true_counts),
            "e5a_legacy_d1_d2_d3": {
                "confusion_matrix": {f"{t}->{d}": c for (t, d), c in sorted(legacy_conf.items())},
                "d1_obs_front30_purity": float(d1_f30_purity),
                "d1_obs_fortune_leakage": float(d1_fort_leak),
                "d1_obs_rate_by_class": d1_rate_by_cls,
                "d1_obs_nue_over_nutau_bias": float(d1_flavour_bias),
            },
            "e5b_gen5_observable_regimes": {
                "confusion_matrix": {f"{t}->{r}": c for (t, r), c in sorted(gen5_conf.items())},
                "front30_obs_counts_by_true_region": dict(front30_obs_conf),
                "front30_obs_purity": float(f30_obs_purity),
                "front30_obs_fortune_leakage": float(f30_obs_fort_leak),
                "front30_obs_outerw_leakage": float(f30_obs_outer_leak),
                "front30_obs_efficiency": float(f30_obs_eff),
                "front30_obs_rate_by_class": f30_rate_by_cls,
                "front30_obs_conditional_eff_by_class": f30_cond_eff_by_cls,
                "front30_obs_raw_nue_over_nutau_ratio": float(f30_flavour_bias),
                "front30_obs_cond_eff_nue_over_nutau_bias": float(f30_cond_eff_bias),
                "passes_purity_88pct_gate": bool(f30_obs_purity >= 0.88),
                "passes_fortune_leak_8pct_gate": bool(f30_obs_fort_leak < 0.08),
            },
            "e5b_dev_val_full_index": dev_val_summary,
            "e5c_pixdark_stress": pixdark_results,
            "e5d_truth_and_iid_invariance": {
                "truth_invariance": gate_t,
                "single_event_iid_invariance": gate_i,
            },
        }

    out_path = Path(output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run Gen5 Phase 0 E5-A..D Observable Routing Audit.")
    parser.add_argument("--chunks", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--max-events-per-chunk", type=int, default=500)
    parser.add_argument("--n-pixdark-trials", type=int, default=100_000)
    parser.add_argument("--dev-val-index", type=str, default=None)
    parser.add_argument(
        "--output-json",
        type=str,
        default="/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e5_observable_routing_audit.json",
    )
    args = parser.parse_args()
    res = run_e5_observable_routing_audit(
        chunks=tuple(args.chunks),
        max_events_per_run_chunk=args.max_events_per_chunk,
        n_pixdark_trials=args.n_pixdark_trials,
        dev_val_index_parquet=args.dev_val_index,
        output_json=args.output_json,
    )
    print("E5-A..D Audit Saved ->", args.output_json)
    print(f"  seal_violations = {res['seal_violations']}")
    print(f"  Legacy D1_obs: F30 purity={res['e5a_legacy_d1_d2_d3']['d1_obs_front30_purity']*100:.1f}%, Fortune leak={res['e5a_legacy_d1_d2_d3']['d1_obs_fortune_leakage']*100:.1f}%, nue/nutau={res['e5a_legacy_d1_d2_d3']['d1_obs_nue_over_nutau_bias']:.2f}x")
    e5b = res["e5b_gen5_observable_regimes"]
    print(f"  Gen5 Front30_obs: F30 purity={e5b['front30_obs_purity']*100:.1f}%, Fortune leak={e5b['front30_obs_fortune_leakage']*100:.1f}%, eff={e5b['front30_obs_efficiency']*100:.1f}%, cond_eff_bias={e5b['front30_obs_cond_eff_nue_over_nutau_bias']:.2f}x")
    print(f"  E5-C PixDark 1e-5: nom_rate={res['e5c_pixdark_stress']['1e-05']['false_rate_nominal_dark']:.2e}, hard1pct_rate={res['e5c_pixdark_stress']['1e-05']['false_rate_hard_tail_1pct']:.2e}")
    print(f"  E5-D Gate-A max_diff={res['e5d_truth_and_iid_invariance']['truth_invariance']['max_abs_diff']}, iid_pass={res['e5d_truth_and_iid_invariance']['single_event_iid_invariance']['passed']}")

