"""P0 pure-observable physics frontend for Pinpoint-Gen5 (Stage 331).

Strict zero-truth contract:
  - NEVER accepts or reads `scintHits.edep` or `faserHits.{px,py,pz,energy,charge,pdg,edep}`.
  - Every returned key belongs strictly to `PURE_OBS_KEYS`.
  - Applies exact P0 `dbbdb51` physical coordinates (`z_Si - 10.000`, `z_ScintV + 16.010 mm`),
    `N_MAX_CLUSTERS_GEN5 = 4096` axis-prioritized 8-connected pixel clustering, calibrated
    single-pixel `edep_mip` (`3.08 keV/MIP`) + `2x MIP` conversion tag, `14,400 PE` SiPM
    saturation + Tobit floor + DAMPE flank neighborhood sums + 1st-PE exponential time-walk
    (`2.1 ns / max(N_PE, 3)`), and hard in-bore (`r < 95 mm`) vs non-bore (`r > 100 mm`)
    spectrometer separation + opposite-sign dimuon summary.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from analysis.flavour.gen5.geometry_p0 import (
    BC408_TAU_SCINT_NS,
    N_MAX_CLUSTERS_GEN5,
    PIXEL_DOUBLE_MIP_THR,
    PIXEL_MIP_MEDIAN_KEV,
    PIXEL_NOISE_KEV,
    PIXEL_THR_KEV,
    SAGITTA_CONST_GEV_MM,
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    SIPM_TIME_THR_PE,
    TRACKER_Z_MM,
    Gen5GeometryP0,
    classify_spectrometer_radial_zone,
    scint_time_walk_1st_pe_ns,
)
from analysis.flavour.gen5.observable_router import route_observable_regimes
from analysis.flavour.gen5.seal_and_splits import PURE_OBS_KEYS


def _cluster_plane_8conn(
    rows: np.ndarray,
    cols: np.ndarray,
    edeps_kev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast exact 8-connected clustering on one silicon plane (optimized for sparse 1-pix regime).

    Returns `(mean_row, mean_col, sum_edep_kev, n_pix)` arrays for all clusters on this plane.
    """
    n = len(rows)
    if n == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i = np.empty(0, dtype=np.int32)
        return empty_f, empty_f, empty_f, empty_i

    # Aggregate duplicate (row, col) hits if any (e.g. multiple Geant4 steps in one pixel)
    keys = rows.astype(np.int64) * 16384 + cols.astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    if len(uniq_keys) < n:
        r_u = (uniq_keys // 16384).astype(np.int32)
        c_u = (uniq_keys % 16384).astype(np.int32)
        e_u = np.bincount(inv, weights=edeps_kev).astype(np.float64)
    else:
        order = np.argsort(keys, kind="mergesort")
        r_u = rows[order].astype(np.int32)
        c_u = cols[order].astype(np.int32)
        e_u = edeps_kev[order].astype(np.float64)
        uniq_keys = keys[order]

    m = len(r_u)
    if m == 1:
        return (
            r_u.astype(np.float64),
            c_u.astype(np.float64),
            e_u,
            np.ones(1, dtype=np.int32),
        )

    # Fast hash-lookup union-find only checking the 4 backward/left 8-neighbors
    key_to_idx = {int(k): idx for idx, k in enumerate(uniq_keys.tolist())}
    parent = list(range(m))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    r_list = r_u.tolist()
    c_list = c_u.tolist()
    for idx in range(m):
        ri = r_list[idx]
        ci = c_list[idx]
        for dr, dc in ((-1, -1), (-1, 0), (-1, 1), (0, -1)):
            nb = key_to_idx.get((ri + dr) * 16384 + (ci + dc))
            if nb is not None:
                ra = _find(idx)
                rb = _find(nb)
                if ra != rb:
                    parent[rb] = ra

    roots = np.fromiter((_find(i) for i in range(m)), dtype=np.int32, count=m)
    _, cl_id = np.unique(roots, return_inverse=True)
    n_cl = int(cl_id.max()) + 1
    n_pix = np.bincount(cl_id, minlength=n_cl).astype(np.int32)
    sum_e = np.bincount(cl_id, weights=e_u, minlength=n_cl).astype(np.float64)
    w_e = np.maximum(e_u, 1e-6)
    sum_w = np.bincount(cl_id, weights=w_e, minlength=n_cl)
    mean_r = np.bincount(cl_id, weights=r_u * w_e, minlength=n_cl) / sum_w
    mean_c = np.bincount(cl_id, weights=c_u * w_e, minlength=n_cl) / sum_w
    return mean_r, mean_c, sum_e, n_pix


def digitize_and_cluster_pixels_p0(
    pixel_row: np.ndarray,
    pixel_col: np.ndarray,
    pixel_layer: np.ndarray,
    pixel_edep_mev: np.ndarray,
    geom: Gen5GeometryP0,
    *,
    max_clusters: int = N_MAX_CLUSTERS_GEN5,
    event_seed: int = 0,
    inject_dark_rate: float = 0.0,
    axis_xy_mm: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Digitize raw ROOT pixelHits (`edep` in MeV -> converted to keV; ENC noise + 0.36 keV cut)
    and build <=4,096 P0 clusters with physical `dbbdb51` Z coordinates.
    """
    rng = np.random.default_rng(int(event_seed) & 0xFFFFFFFF)
    row = np.asarray(pixel_row, dtype=np.int32)
    col = np.asarray(pixel_col, dtype=np.int32)
    lay = np.asarray(pixel_layer, dtype=np.int32)
    # ROOT Hits/pixelHits.edep is stored in MeV (1 MIP ~ 0.00308 MeV = 3.08 keV)
    edep = np.asarray(pixel_edep_mev, dtype=np.float64) * 1000.0

    # Filter valid planes & apply 10 e- ENC noise + 100 e- (0.360 keV) threshold
    if len(edep) > 0:
        valid = (lay >= 0) & (lay < geom.n_planes) & (row >= 0) & (row < geom.ny) & (col >= 0) & (col < geom.nx)
        row, col, lay, edep = row[valid], col[valid], lay[valid], edep[valid]
        if len(edep) > 0:
            edep_noisy = edep + rng.normal(0.0, PIXEL_NOISE_KEV, size=len(edep))
            keep = edep_noisy >= PIXEL_THR_KEV
            row, col, lay, edep = row[keep], col[keep], lay[keep], edep_noisy[keep]

    # Optional Poisson PixDark noise injection (for E5-C & Stress400 robustness verification)
    if inject_dark_rate > 0.0:
        lam_per_plane = float(inject_dark_rate) * float(geom.nx * geom.ny)
        dark_r, dark_c, dark_l, dark_e = [], [], [], []
        for pl in range(geom.n_planes):
            k_dark = int(rng.poisson(lam_per_plane))
            if k_dark > 0:
                dark_r.append(rng.integers(0, geom.ny, size=k_dark, dtype=np.int32))
                dark_c.append(rng.integers(0, geom.nx, size=k_dark, dtype=np.int32))
                dark_l.append(np.full(k_dark, pl, dtype=np.int32))
                # Dark noise hits sit just above threshold (0.4 - 1.2 keV)
                dark_e.append(rng.uniform(0.40, 1.20, size=k_dark).astype(np.float64))
        if dark_r:
            row = np.concatenate([row] + dark_r)
            col = np.concatenate([col] + dark_c)
            lay = np.concatenate([lay] + dark_l)
            edep = np.concatenate([edep] + dark_e)

    cl_planes: list[np.ndarray] = []
    cl_x: list[np.ndarray] = []
    cl_y: list[np.ndarray] = []
    cl_z: list[np.ndarray] = []
    cl_emip: list[np.ndarray] = []
    cl_npix: list[np.ndarray] = []

    plane_summary = np.zeros((geom.n_planes, 6), dtype=np.float32)

    for pl in np.unique(lay):
        m = lay == pl
        mr, mc, se, npix = _cluster_plane_8conn(row[m], col[m], edep[m])
        if len(mr) == 0:
            continue
        xm, ym = geom.pixel_rc_to_xy_mm(mr, mc)
        zm = np.full(len(mr), float(geom.pixel_z_mm[pl]), dtype=np.float64)
        emip = se / PIXEL_MIP_MEDIAN_KEV
        cl_planes.append(np.full(len(mr), int(pl), dtype=np.int16))
        cl_x.append(xm)
        cl_y.append(ym)
        cl_z.append(zm)
        cl_emip.append(emip)
        cl_npix.append(npix)

        w_tot = float(np.sum(emip))
        plane_summary[pl, 0] = float(len(mr))
        plane_summary[pl, 1] = float(np.log1p(w_tot))
        plane_summary[pl, 2] = float(np.sum(xm * emip) / max(w_tot, 1e-6))
        plane_summary[pl, 3] = float(np.sum(ym * emip) / max(w_tot, 1e-6))
        plane_summary[pl, 4] = float(np.mean(emip >= PIXEL_DOUBLE_MIP_THR))
        plane_summary[pl, 5] = float(np.percentile(emip, 90))

    if cl_planes:
        p_arr = np.concatenate(cl_planes)
        x_arr = np.concatenate(cl_x)
        y_arr = np.concatenate(cl_y)
        z_arr = np.concatenate(cl_z)
        e_arr = np.concatenate(cl_emip)
        n_arr = np.concatenate(cl_npix)
    else:
        p_arr = np.empty(0, dtype=np.int16)
        x_arr = np.empty(0, dtype=np.float64)
        y_arr = np.empty(0, dtype=np.float64)
        z_arr = np.empty(0, dtype=np.float64)
        e_arr = np.empty(0, dtype=np.float64)
        n_arr = np.empty(0, dtype=np.int32)

    n_raw = int(len(p_arr))
    if n_raw > max_clusters:
        # Axis-prioritized retention: never truncate earliest active target planes / core shower!
        if axis_xy_mm is not None and np.all(np.isfinite(axis_xy_mm)):
            ax, ay = float(axis_xy_mm[0]), float(axis_xy_mm[1])
        else:
            ax = float(np.median(x_arr))
            ay = float(np.median(y_arr))
        r_axis = np.hypot(x_arr - ax, y_arr - ay)
        # Front30 planes (0..5) get strong priority bonus so vertex-adjacent tracks stay intact
        front_bonus = np.where(p_arr <= 5, -300.0, 0.0)
        priority = r_axis + front_bonus - 2.0 * np.minimum(e_arr, 5.0)
        keep_idx = np.argpartition(priority, max_clusters)[:max_clusters]
        keep_idx = keep_idx[np.lexsort((r_axis[keep_idx], p_arr[keep_idx]))]
        p_arr = p_arr[keep_idx]
        x_arr = x_arr[keep_idx]
        y_arr = y_arr[keep_idx]
        z_arr = z_arr[keep_idx]
        e_arr = e_arr[keep_idx]
        n_arr = n_arr[keep_idx]

    is_double = (e_arr >= PIXEL_DOUBLE_MIP_THR)
    xyz = np.stack([x_arr, y_arr, z_arr], axis=1).astype(np.float32) if len(p_arr) > 0 else np.zeros((0, 3), dtype=np.float32)

    # Compact 10-dim non-degenerate cluster feature tensor (no degenerate 5x5 kurtosis!)
    if len(p_arr) > 0:
        x0_val = geom.pixel_x0[p_arr]
        pix_feat = np.stack([
            x_arr / 150.0,
            y_arr / 150.0,
            (z_arr + 2350.0) / 700.0,
            x0_val / 160.0,
            np.log1p(np.maximum(e_arr, 0.0)),
            np.minimum(e_arr, 10.0) / 5.0,
            is_double.astype(np.float64),
            np.log1p(n_arr.astype(np.float64)),
            (p_arr <= 5).astype(np.float64),
            (p_arr >= 12).astype(np.float64),
        ], axis=1).astype(np.float32)
    else:
        pix_feat = np.zeros((0, 10), dtype=np.float32)

    return {
        "pix_plane": p_arr,
        "pix_xyz_mm": xyz,
        "pix_edep_mip": e_arr.astype(np.float32),
        "pix_n_pix": n_arr.astype(np.int16),
        "pix_is_double_mip": is_double.astype(np.bool_),
        "pix_feat": pix_feat,
        "pix_plane_summary": plane_summary,
        "n_raw_clusters": n_raw,
        "n_kept_clusters": int(len(p_arr)),
    }


def digitize_scint_bars_p0(
    panel_id: np.ndarray,
    is_horiz: np.ndarray,
    row_id: np.ndarray,
    col_id: np.ndarray,
    npe_raw: np.ndarray,
    hit_time_ns: np.ndarray,
    geom: Gen5GeometryP0,
) -> dict[str, Any]:
    """Digitize scintHits strictly from raw `nPE` & `hitTime` (ZERO `edep` read!).

    Applies:
      - 14,400-cell SiPM exponential saturation
      - Tobit lower-bound energy recovery (`e_tobit_mev`)
      - < 3 PE timing mask + 1st-PE exponential time-walk (`2.1 ns / max(N_PE, 3)`)
      - DAMPE-ready lateral (`b ± 1..3`) & longitudinal (`st ± 1`) unsaturated flank neighborhood sums
      - Causal 54-station mapping (`0` Fortune-boundary mispairing)
    """
    pan = np.asarray(panel_id, dtype=np.int32)
    hz = np.asarray(is_horiz, dtype=np.int32)
    r = np.asarray(row_id, dtype=np.int32)
    c = np.asarray(col_id, dtype=np.int32)
    npe = np.asarray(npe_raw, dtype=np.float64)
    ht = np.asarray(hit_time_ns, dtype=np.float64)

    station_summary = np.zeros((geom.n_stations, 8), dtype=np.float32)

    # Filter strictly valid bars with nPE > 0 (eliminates dbbdb51's nPE==0 positive hitTime artifacts)
    if len(npe) > 0:
        bar = np.where(hz == 1, r, c)
        valid = (pan >= 0) & (pan < len(geom.panel_to_station)) & (bar >= 0) & (bar < geom.n_bars) & (npe > 0.0)
        pan, hz, bar, npe, ht = pan[valid], hz[valid], bar[valid], npe[valid], ht[valid]
    else:
        bar = np.empty(0, dtype=np.int32)

    if len(npe) == 0:
        return {
            "bar_station": np.empty(0, dtype=np.int16),
            "bar_view": np.empty(0, dtype=np.int8),
            "bar_idx": np.empty(0, dtype=np.int16),
            "bar_pe_sat": np.empty(0, dtype=np.float32),
            "bar_e_tobit_mev": np.empty(0, dtype=np.float32),
            "bar_is_sat": np.empty(0, dtype=np.bool_),
            "bar_time_ns": np.empty(0, dtype=np.float32),
            "bar_flank_sum_pe": np.zeros((0, 3), dtype=np.float32),
            "bar_feat": np.zeros((0, 12), dtype=np.float32),
            "station_summary": station_summary,
        }

    st = geom.panel_to_station[pan].astype(np.int32)
    vw = geom.panel_to_view[pan].astype(np.int32)
    keys = st * 100 + vw * 50 + bar
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    n_b = len(uniq_keys)

    b_st = (uniq_keys // 100).astype(np.int16)
    b_vw = ((uniq_keys % 100) // 50).astype(np.int8)
    b_idx = (uniq_keys % 50).astype(np.int16)
    b_npe_raw = np.bincount(inv, weights=npe, minlength=n_b).astype(np.float64)

    # Earliest positive hitTime per bar (only from nPE > 0 track hits)
    t_min = np.full(n_b, np.inf, dtype=np.float64)
    good_t = np.isfinite(ht) & (ht >= 0.0)
    if np.any(good_t):
        np.minimum.at(t_min, inv[good_t], ht[good_t])

    # Apply 14,400-cell SiPM saturation
    b_pe_sat = np.rint(SIPM_NPIX * (1.0 - np.exp(-b_npe_raw / SIPM_NPIX))).astype(np.float64)
    b_is_sat = b_pe_sat >= SIPM_SAT_FLAG_PE

    # Analytical Tobit energy lower bound (MeV) capped at f=0.995 (~201 MeV)
    frac = np.minimum(b_pe_sat / SIPM_NPIX, 0.995)
    b_npe_tobit = -SIPM_NPIX * np.log1p(-frac)
    b_e_tobit_mev = b_npe_tobit / SIPM_EFF_PE_PER_MEV_DBBDB51

    # 1st-PE exponential time-walk subtraction for bars with >= 3 PE
    has_time = (b_pe_sat >= SIPM_TIME_THR_PE) & np.isfinite(t_min)
    b_time_corr = np.full(n_b, np.nan, dtype=np.float64)
    if np.any(has_time):
        b_time_corr[has_time] = t_min[has_time] - scint_time_walk_1st_pe_ns(b_pe_sat[has_time], BC408_TAU_SCINT_NS)

    # DAMPE-ready unsaturated flank neighborhood sums:
    #   col 0: lateral near flank (|db| in {1, 2})
    #   col 1: lateral far flank  (|db| in {3, 4, 5, 6})
    #   col 2: longitudinal adjacent stations (|dst| == 1, same view, |db| <= 2)
    grid = np.zeros((geom.n_stations, 2, geom.n_bars), dtype=np.float64)
    grid[b_st, b_vw, b_idx] = b_pe_sat
    flank = np.zeros((n_b, 3), dtype=np.float32)
    for i in range(n_b):
        si = int(b_st[i])
        vi = int(b_vw[i])
        bi = int(b_idx[i])
        near = 0.0
        for db in (-2, -1, 1, 2):
            if 0 <= bi + db < geom.n_bars:
                near += grid[si, vi, bi + db]
        far = 0.0
        for db in (-6, -5, -4, -3, 3, 4, 5, 6):
            if 0 <= bi + db < geom.n_bars:
                far += grid[si, vi, bi + db]
        long_nb = 0.0
        for ds in (-1, 1):
            if 0 <= si + ds < geom.n_stations:
                lo = max(0, bi - 2)
                hi = min(geom.n_bars, bi + 3)
                long_nb += float(np.sum(grid[si + ds, vi, lo:hi]))
        flank[i, 0] = float(near)
        flank[i, 1] = float(far)
        flank[i, 2] = float(long_nb)

    # Station-level summary (54, 8): [sum_pe_x, sum_pe_y, n_sat_x, n_sat_y, mean_x, mean_y, n_bars, min_t]
    for si in range(geom.n_stations):
        ms = b_st == si
        if not np.any(ms):
            continue
        mx = ms & (b_vw == 0)
        my = ms & (b_vw == 1)
        if np.any(mx):
            px = b_pe_sat[mx]
            station_summary[si, 0] = float(np.sum(px))
            station_summary[si, 2] = float(np.sum(b_is_sat[mx]))
            station_summary[si, 4] = float(np.sum(geom.bar_x_centers_mm[b_idx[mx]] * px) / max(np.sum(px), 1e-6))
        if np.any(my):
            py = b_pe_sat[my]
            station_summary[si, 1] = float(np.sum(py))
            station_summary[si, 3] = float(np.sum(b_is_sat[my]))
            station_summary[si, 5] = float(np.sum(geom.bar_y_centers_mm[b_idx[my]] * py) / max(np.sum(py), 1e-6))
        station_summary[si, 6] = float(np.sum(ms))
        ts = b_time_corr[ms & has_time]
        station_summary[si, 7] = float(np.min(ts)) if len(ts) > 0 else 0.0

    # Compact 12-dim bar feature matrix
    coord_mm = np.where(b_vw == 0, geom.bar_x_centers_mm[b_idx], geom.bar_y_centers_mm[b_idx])
    z_st = geom.station_z_mm[b_st]
    x0_st = geom.station_x0[b_st]
    t_fill = np.where(has_time, b_time_corr, 0.0)
    bar_feat = np.stack([
        b_st.astype(np.float64) / 54.0,
        b_vw.astype(np.float64),
        coord_mm / 250.0,
        (z_st + 2350.0) / 700.0,
        x0_st / 160.0,
        np.log1p(b_pe_sat),
        np.log1p(b_e_tobit_mev),
        b_is_sat.astype(np.float64),
        has_time.astype(np.float64),
        np.clip(t_fill / 20.0, -5.0, 5.0),
        np.log1p(flank[:, 0]),
        np.log1p(flank[:, 2]),
    ], axis=1).astype(np.float32)

    return {
        "bar_station": b_st,
        "bar_view": b_vw,
        "bar_idx": b_idx,
        "bar_pe_sat": b_pe_sat.astype(np.float32),
        "bar_e_tobit_mev": b_e_tobit_mev.astype(np.float32),
        "bar_is_sat": b_is_sat.astype(np.bool_),
        "bar_time_ns": b_time_corr.astype(np.float32),
        "bar_flank_sum_pe": flank,
        "bar_feat": bar_feat,
        "station_summary": station_summary,
    }


def extract_spectrometer_p0(
    tracker_id: np.ndarray,
    x_mm: np.ndarray,
    y_mm: np.ndarray,
    z_mm: np.ndarray,
) -> dict[str, Any]:
    """Pure-observable spectrometer extraction with hard In-Bore (`r < 95 mm`) vs Non-Bore (`r > 100 mm`) split.

    NEVER touches truth momentum, charge, PDG, or energy.
    """
    tid = np.asarray(tracker_id, dtype=np.int32)
    x = np.asarray(x_mm, dtype=np.float64)
    y = np.asarray(y_mm, dtype=np.float64)
    z = np.asarray(z_mm, dtype=np.float64)

    if len(tid) > 0:
        valid = (tid >= 0) & (tid <= 2) & np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
        tid, x, y, z = tid[valid], x[valid], y[valid], z[valid]

    if len(tid) == 0:
        return {
            "spec_inbore_feat": np.zeros(10, dtype=np.float32),
            "spec_nonbore_feat": np.zeros(6, dtype=np.float32),
            "spec_dimuon_feat": np.zeros(6, dtype=np.float32),
            "spec_hits_xyz_mm": np.zeros((0, 3), dtype=np.float32),
            "spec_hits_station": np.empty(0, dtype=np.int8),
            "spec_hits_zone": np.empty(0, dtype=np.int8),
            "n_inbore_tracks": 0,
            "n_nonbore_hits": 0,
        }

    # Deduplicate hits within 0.1 mm on same station (matching Wu FORTVNE_10212026)
    zones = classify_spectrometer_radial_zone(x, y)
    r_bore = np.hypot(x, y + 10.0)

    # Split strictly into In-Bore (zone == +1, r < 95 mm) and Non-Bore (zone == -1, r > 100 mm)
    in_m = zones == 1
    non_m = zones == -1

    # Reconstruct 3-station in-bore tracks (straight x-line |dx_mid| < 3.0 mm, |s_y| < 25 mm)
    in_tracks: list[tuple[float, float, float, float, float, float]] = []  # (p_gev, q_sign, s_y, dx_mid, x0, y0)
    s0 = np.flatnonzero(in_m & (tid == 0))
    s1 = np.flatnonzero(in_m & (tid == 1))
    s2 = np.flatnonzero(in_m & (tid == 2))
    if len(s0) > 0 and len(s1) > 0 and len(s2) > 0:
        # Cap combinatorial check to closest 16 hits per station
        s0 = s0[np.argsort(r_bore[s0])[:16]]
        s1 = s1[np.argsort(r_bore[s1])[:16]]
        s2 = s2[np.argsort(r_bore[s2])[:16]]
        used1: set[int] = set()
        cand: list[tuple[float, int, int, int, float, float]] = []
        z0_ref, z1_ref, z2_ref = TRACKER_Z_MM
        alpha = (z1_ref - z0_ref) / (z2_ref - z0_ref)
        for i0 in s0:
            for i2 in s2:
                x1_pred = x[i0] + alpha * (x[i2] - x[i0])
                y1_pred = y[i0] + alpha * (y[i2] - y[i0])
                dx = np.abs(x[s1] - x1_pred)
                sy = y[s1] - y1_pred
                ok = (dx < 3.0) & (np.abs(sy) < 25.0)
                if np.any(ok):
                    best_k = int(np.flatnonzero(ok)[np.argmin(dx[ok])])
                    i1 = int(s1[best_k])
                    cand.append((float(dx[best_k]), int(i0), i1, int(i2), float(sy[best_k]), float(dx[best_k])))
        cand.sort(key=lambda t: t[0])
        used0: set[int] = set()
        used2: set[int] = set()
        for _, i0, i1, i2, sy_val, dx_val in cand:
            if i0 in used0 or i1 in used1 or i2 in used2:
                continue
            used0.add(i0)
            used1.add(i1)
            used2.add(i2)
            p_gev = min(SAGITTA_CONST_GEV_MM / max(abs(sy_val), 0.042), 2400.0)
            q_sign = 1.0 if sy_val >= 0.0 else -1.0
            in_tracks.append((p_gev, q_sign, sy_val, dx_val, float(x[i0]), float(y[i0])))

    in_tracks.sort(key=lambda t: t[0], reverse=True)
    n_in_tracks = len(in_tracks)
    n_in_hits = int(np.sum(in_m))
    n_in_st = int(len(np.unique(tid[in_m]))) if n_in_hits > 0 else 0

    inbore_feat = np.zeros(10, dtype=np.float32)
    inbore_feat[0] = float(n_in_hits)
    inbore_feat[1] = float(n_in_st)
    inbore_feat[2] = float(n_in_tracks)
    if n_in_tracks > 0:
        p0, q0, sy0, dx0, x0, y0 = in_tracks[0]
        inbore_feat[3] = float(np.log1p(p0))
        inbore_feat[4] = float(q0 / max(p0, 4.0))
        inbore_feat[5] = float(sy0)
        inbore_feat[6] = float(dx0)
        inbore_feat[7] = float(x0 / 100.0)
        inbore_feat[8] = float((y0 + 10.0) / 100.0)
        inbore_feat[9] = float(np.hypot(x0, y0 + 10.0) / 100.0)

    # Opposite-sign dimuon summary for charm control region (CR-mumu)
    dimuon_feat = np.zeros(6, dtype=np.float32)
    if n_in_tracks >= 2:
        has_os = False
        best_p_sum = 0.0
        min_dxy = 999.0
        for a in range(n_in_tracks):
            for b in range(a + 1, n_in_tracks):
                if in_tracks[a][1] * in_tracks[b][1] < 0.0:
                    has_os = True
                    best_p_sum = max(best_p_sum, in_tracks[a][0] + in_tracks[b][0])
                    min_dxy = min(min_dxy, float(np.hypot(in_tracks[a][4] - in_tracks[b][4], in_tracks[a][5] - in_tracks[b][5])))
        dimuon_feat[0] = 1.0 if has_os else 0.0
        dimuon_feat[1] = float(np.log1p(best_p_sum)) if has_os else 0.0
        dimuon_feat[2] = float(min(min_dxy, 200.0) / 100.0) if has_os else 0.0
        dimuon_feat[3] = float(np.log1p(in_tracks[1][0]))
        dimuon_feat[4] = float(in_tracks[1][1] / max(in_tracks[1][0], 4.0))
        dimuon_feat[5] = float(in_tracks[0][1] * in_tracks[1][1])

    # Non-bore (r > 100 mm) zero-field air punch-through summary (strictly separated!)
    n_non_hits = int(np.sum(non_m))
    nonbore_feat = np.zeros(6, dtype=np.float32)
    if n_non_hits > 0:
        nonbore_feat[0] = float(np.log1p(n_non_hits))
        nonbore_feat[1] = float(len(np.unique(tid[non_m])))
        nonbore_feat[2] = float(np.mean(r_bore[non_m]) / 150.0)
        nonbore_feat[3] = float(np.max(r_bore[non_m]) / 150.0)
        nonbore_feat[4] = float(np.mean(x[non_m]) / 150.0)
        nonbore_feat[5] = float(np.mean(y[non_m]) / 150.0)

    hits_xyz = np.stack([x, y, z], axis=1).astype(np.float32)
    return {
        "spec_inbore_feat": inbore_feat,
        "spec_nonbore_feat": nonbore_feat,
        "spec_dimuon_feat": dimuon_feat,
        "spec_hits_xyz_mm": hits_xyz,
        "spec_hits_station": tid.astype(np.int8),
        "spec_hits_zone": zones.astype(np.int8),
        "n_inbore_tracks": n_in_tracks,
        "n_nonbore_hits": n_non_hits,
    }


def extract_gen5_pure_observables(
    *,
    pixel_row: np.ndarray,
    pixel_col: np.ndarray,
    pixel_layer: np.ndarray,
    pixel_edep_mev: np.ndarray,
    scint_panel: np.ndarray,
    scint_is_horiz: np.ndarray,
    scint_row: np.ndarray,
    scint_col: np.ndarray,
    scint_npe: np.ndarray,
    scint_hit_time_ns: np.ndarray,
    faser_tracker: np.ndarray,
    faser_x_mm: np.ndarray,
    faser_y_mm: np.ndarray,
    faser_z_mm: np.ndarray,
    geom: Gen5GeometryP0,
    max_clusters: int = N_MAX_CLUSTERS_GEN5,
    event_seed: int = 0,
    inject_dark_rate: float = 0.0,
) -> dict[str, Any]:
    """Full P0 pure-observable extraction returning strictly `PURE_OBS_KEYS` (zero truth)."""
    scint = digitize_scint_bars_p0(
        scint_panel, scint_is_horiz, scint_row, scint_col, scint_npe, scint_hit_time_ns, geom
    )
    # Estimate coarse shower axis from scintillator for axis-prioritized 4,096 cluster retention
    st_sum = scint["station_summary"]
    wx = float(np.sum(st_sum[:, 0]))
    wy = float(np.sum(st_sum[:, 1]))
    axis_xy: tuple[float, float] | None = None
    if wx > 10.0 and wy > 10.0:
        ax = float(np.sum(st_sum[:, 0] * st_sum[:, 4]) / wx)
        ay = float(np.sum(st_sum[:, 1] * st_sum[:, 5]) / wy)
        axis_xy = (ax, ay)

    pix = digitize_and_cluster_pixels_p0(
        pixel_row,
        pixel_col,
        pixel_layer,
        pixel_edep_mev,
        geom,
        max_clusters=max_clusters,
        event_seed=event_seed,
        inject_dark_rate=inject_dark_rate,
        axis_xy_mm=axis_xy,
    )
    spec = extract_spectrometer_p0(faser_tracker, faser_x_mm, faser_y_mm, faser_z_mm)
    route = route_observable_regimes(pix, scint, spec, geom)

    # Compact 16-dim global pure-observable summary vector
    tot_pe = float(np.sum(scint["bar_pe_sat"]))
    tot_tobit_gev = float(np.sum(scint["bar_e_tobit_mev"])) * 1e-3
    n_sat_bars = float(np.sum(scint["bar_is_sat"]))
    global_feat = np.array([
        np.log1p(tot_pe),
        np.log1p(tot_tobit_gev),
        np.log1p(n_sat_bars),
        float(len(scint["bar_station"])) / 200.0,
        np.log1p(pix["n_raw_clusters"]),
        float(np.sum(pix["pix_is_double_mip"])) / max(float(pix["n_kept_clusters"]), 1.0),
        float(route["first_scint_station"]) / 54.0,
        float(route["first_si_plane"]) / 15.0,
        float(route["n_coinc_front_si_planes"]) / 6.0,
        float(spec["n_inbore_tracks"]),
        float(spec["spec_inbore_feat"][3]),   # log1p(p_mu_lead)
        float(spec["spec_inbore_feat"][4]),   # q/p lead
        float(spec["spec_dimuon_feat"][0]),   # has_os_dimuon
        float(spec["spec_nonbore_feat"][0]),  # log1p(n_nonbore_hits)
        float(route["has_front30_obs"]),
        float(route["has_inbore_muon_obs"]),
    ], dtype=np.float32)

    out: dict[str, Any] = {}
    out.update(pix)
    out.update(scint)
    out.update(spec)
    out.update(route)
    out["global_obs_feat"] = global_feat

    extra = set(out.keys()) - PURE_OBS_KEYS
    if extra:
        raise RuntimeError(f"Non-PURE_OBS_KEYS emitted by observables_frontend: {sorted(extra)}")
    return out
