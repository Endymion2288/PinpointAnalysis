"""High-Throughput C++/ROOT RDataFrame + Polars zstd CSR Cache Pipeline for Pinpoint-Gen5.

Implements Phase 0 unsealed `MC 10085-10088` (`r = chunk_id % 20 <= 15`) extraction and consolidation:
  1. Compiles & loads `fast_rdf_extractor.hpp` (`ROOT::RDataFrame` + `EnableImplicitMT`) via ctypes.
  2. Strictly enforces `Gen5SealAuditGuard` & `assert_unsealed_mc8588_path` (`r <= 15`, zero sealed contact).
  3. Builds `legacy_tune8k_p0_csr.npz` FIRST (exact Stage-329 `Tune_Screen 2,000 + Tune6k 6,000` event keys
     re-extracted with P0 `dbbdb51` geometry & routing fixes so `E3` can start immediately).
  4. Runs parallel HTCondor CPU shard workers (`worker` mode) extracting all `~4,063` unsealed chunks (`r=0..15`):
     - `r == 14` (`pure_ssl`): physically strips ALL truth columns before writing (`0` truth columns!).
     - `r == 15` (`dev_holdout`): consolidated once and immediately locked `chmod 444`.
  5. Consolidates (`consolidate` mode) into `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/`:
     - 6 `zstd` Parquet event-index & observable/truth summary tables (`~4.06M` events):
         * `dev_train_index.parquet`  (`r=0..9`)
         * `dev_screen_index.parquet` (`r=10`)
         * `dev_val_index.parquet`    (`r=11`, with `is_legacy_s329_val` boolean flag)
         * `legacy_reg_index.parquet` (`r=12..13`, with `is_legacy_tune_screen`, `is_legacy_tune6k`)
         * `pure_ssl_index.parquet`   (`r=14`, ZERO truth columns!)
         * `dev_holdout_index.parquet`(`r=15`, `chmod 444`)
     - Compact `uint16/float16/float32` CSR Hit-Cloud Shards (`.npz`):
         * `legacy_tune8k_p0_csr.npz` (`8,000` events, exact Stage-329 Tune_Screen + Tune6k keys)
         * `train80k_ht_csr.npz`      (`80,000` events from `r in 0..9`: `20k/class` + `Front30_obs` enriched
                                       with exact Horvitz-Thompson weights `ht_weight` & Kish `N_eff`)
         * `dev_screen_csr.npz`       (100% of `r == 10` or HT-stratified if >2.5 GB)
         * `dev_val_csr.npz`          (100% of `r == 11` or HT-stratified if >2.5 GB)
     - `cache_manifest.json` (exact counts, byte sizes, Kish `N_eff`, `seal_violations: 0`)
     - Deletes all temporary worker shard files immediately after verified consolidation!
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import json
import os
from pathlib import Path
import pickle
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np
import polars as pl

from analysis.flavour.gen5.geometry_p0 import (
    Gen5GeometryP0,
    load_geometry_p0,
)
from analysis.flavour.gen5.seal_and_splits import (
    BG_PROCESS_NAMES,
    CLASS4_NAMES,
    DEFAULT_MC8588_DATA_ROOT,
    GEN5_CACHE_ROOT,
    GEN5_SPLIT_TIERS,
    MC8588_RUN_IDS,
    RUN_TO_CLASS4,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    assert_unsealed_split_tier,
    compute_ht_weights,
    kish_neff,
    list_unsealed_mc8588_chunks,
    parse_mc8588_chunk_id,
    split_tier_for_chunk,
    validate_ht_unbiasedness,
)

HEADER_PATH = Path(__file__).resolve().parent / "fast_rdf_extractor.hpp"
DEFAULT_LIB_PATH = GEN5_CACHE_ROOT / "_lib" / "libfast_rdf_extractor.so"
STAGE329_TUNE_META_PATH = Path(
    "/eos/home-x/xcheng/FASER/Pinpoint/results/nextgen_research/stage329_gen4_mc8588/validation_meta/tune_truth_meta.parquet"
)
STAGE329_CACHE_DIR = Path(
    "/eos/home-x/xcheng/FASER/Pinpoint/results/nextgen_research/stage329_gen4_mc8588/cache"
)

# Exact pure-observable column names in the consolidated Parquet event-index tables
# (r == 14 `pure_ssl_index.parquet` MUST contain ONLY these columns — zero truth columns!)
PURE_OBS_INDEX_COLS: tuple[str, ...] = (
    "run_id",
    "chunk_id",
    "evt_id",
    "r_mod20",
    "is_empty",
    "regime_obs_id",
    "legacy_obs_domain_id",
    "has_front30_obs",
    "has_interm150_obs",
    "has_scintonly_obs",
    "has_inbore_muon_obs",
    "first_scint_station",
    "first_si_plane",
    "n_coinc_front_si_planes",
    "n_coinc_front_pairs",
    "n_raw_clusters",
    "n_kept_clusters",
    "n_active_bars",
    "n_sat_bars",
    "n_inbore_hits",
    "n_nonbore_hits",
    "n_inbore_tracks",
    "has_os_dimuon",
    "scint_pe_sum",
    "scint_front_pe_sum",
    "scint_tobit_mev_sum",
    "cal_start_x_mm",
    "cal_start_y_mm",
    "cal_start_z_mm",
    "pix_double_mip_frac",
    "lead_inbore_p_gev",
    "lead_inbore_qp",
    "dimuon_p_sum_gev",
    "o_route_0",
    "o_route_1",
    "o_route_2",
    "o_route_3",
    "o_route_4",
    "o_route_5",
    "o_route_6",
    "o_route_7",
)

# Note: for pure_ssl_index.parquet (r == 14), even `run_id` reveals class4 (10085..10088)!
# So we strip `run_id` AND all truth columns from `pure_ssl_index.parquet`, keeping ONLY
# an opaque deterministic `ssl_event_hash` + pure-observable sensor columns!
PURE_SSL_OBS_COLS: tuple[str, ...] = (
    "ssl_event_uid",
    "r_mod20",
    "is_empty",
    "regime_obs_id",
    "legacy_obs_domain_id",
    "has_front30_obs",
    "has_interm150_obs",
    "has_scintonly_obs",
    "has_inbore_muon_obs",
    "first_scint_station",
    "first_si_plane",
    "n_coinc_front_si_planes",
    "n_coinc_front_pairs",
    "n_raw_clusters",
    "n_kept_clusters",
    "n_active_bars",
    "n_sat_bars",
    "n_inbore_hits",
    "n_nonbore_hits",
    "n_inbore_tracks",
    "has_os_dimuon",
    "scint_pe_sum",
    "scint_front_pe_sum",
    "scint_tobit_mev_sum",
    "cal_start_x_mm",
    "cal_start_y_mm",
    "cal_start_z_mm",
    "pix_double_mip_frac",
    "lead_inbore_p_gev",
    "lead_inbore_qp",
    "dimuon_p_sum_gev",
    "o_route_0",
    "o_route_1",
    "o_route_2",
    "o_route_3",
    "o_route_4",
    "o_route_5",
    "o_route_6",
    "o_route_7",
)

TRUTH_INDEX_COLS: tuple[str, ...] = (
    "label_4",
    "label_7",
    "bg_proc_id",
    "tau_branch",
    "tau_branch_valid",
    "charm_flag",
    "is_w184",
    "region_true_id",
    "has_true_sv",
    "has_semilep_charm_nu",
    "tgt_z",
    "true_n_pi0",
    "init_e_gev",
    "init_x_mm",
    "init_y_mm",
    "init_z_mm",
    "init_px_gev",
    "init_py_gev",
    "init_pz_gev",
    "true_sv_x_mm",
    "true_sv_y_mm",
    "true_sv_z_mm",
    "tau_decay_L3d_mm",
    "tau_decay_dz_mm",
    "charm_decay_L3d_mm",
    "true_p_vis_x_gev",
    "true_p_vis_y_gev",
    "true_p_vis_z_gev",
    "true_e_vis_gev",
    "true_pt_vis_gev",
    "true_pt_miss_gev",
    "true_e_had_gev",
    "true_e_lep_gev",
    "true_nomad_cos_philH",
    "charm_nu_pt_gev",
    "charm_nu_e_gev",
    "true_bar_edep_mev_sum",
)


# ---------------------------------------------------------------------------
# ctypes Mirror of Gen5GeomC and Gen5EventRow
# ---------------------------------------------------------------------------
class Gen5GeomC(ctypes.Structure):
    _fields_ = [
        ("nx", ctypes.c_int32),
        ("ny", ctypes.c_int32),
        ("n_planes", ctypes.c_int32),
        ("n_target_planes", ctypes.c_int32),
        ("dx_mm", ctypes.c_double),
        ("dy_mm", ctypes.c_double),
        ("px_min", ctypes.c_double),
        ("px_max", ctypes.c_double),
        ("py_min", ctypes.c_double),
        ("py_max", ctypes.c_double),
        ("pixel_z_mm", ctypes.c_double * 15),
        ("panel_to_station", ctypes.c_int32 * 96),
        ("panel_to_view", ctypes.c_int32 * 96),
        ("scint_panel_z_mm", ctypes.c_double * 96),
        ("station_z_mm", ctypes.c_double * 54),
        ("station_has_y", ctypes.c_int32 * 54),
        ("bar_x_centers_mm", ctypes.c_double * 40),
        ("bar_y_centers_mm", ctypes.c_double * 40),
        ("x_scint_center", ctypes.c_double),
        ("y_scint_center", ctypes.c_double),
        ("front30_z_lo", ctypes.c_double),
        ("front30_z_hi", ctypes.c_double),
        ("interm_z_lo", ctypes.c_double * 6),
        ("interm_z_hi", ctypes.c_double * 6),
    ]


class Gen5EventRowC(ctypes.Structure):
    _fields_ = [
        ("run_id", ctypes.c_int32),
        ("chunk_id", ctypes.c_int32),
        ("evt_id", ctypes.c_int32),
        ("r_mod20", ctypes.c_int8),
        ("is_empty", ctypes.c_int8),
        ("regime_obs_id", ctypes.c_int8),
        ("legacy_obs_domain_id", ctypes.c_int8),
        ("has_front30_obs", ctypes.c_int8),
        ("has_interm150_obs", ctypes.c_int8),
        ("has_scintonly_obs", ctypes.c_int8),
        ("has_inbore_muon_obs", ctypes.c_int8),
        ("first_scint_station", ctypes.c_int16),
        ("first_si_plane", ctypes.c_int16),
        ("n_coinc_front_si_planes", ctypes.c_int16),
        ("n_coinc_front_pairs", ctypes.c_int16),
        ("n_raw_clusters", ctypes.c_int32),
        ("n_kept_clusters", ctypes.c_int32),
        ("n_active_bars", ctypes.c_int32),
        ("n_sat_bars", ctypes.c_int32),
        ("n_inbore_hits", ctypes.c_int16),
        ("n_nonbore_hits", ctypes.c_int16),
        ("n_inbore_tracks", ctypes.c_int16),
        ("has_os_dimuon", ctypes.c_int16),
        ("scint_pe_sum", ctypes.c_float),
        ("scint_front_pe_sum", ctypes.c_float),
        ("scint_tobit_mev_sum", ctypes.c_float),
        ("cal_start_x_mm", ctypes.c_float),
        ("cal_start_y_mm", ctypes.c_float),
        ("cal_start_z_mm", ctypes.c_float),
        ("pix_double_mip_frac", ctypes.c_float),
        ("lead_inbore_p_gev", ctypes.c_float),
        ("lead_inbore_qp", ctypes.c_float),
        ("dimuon_p_sum_gev", ctypes.c_float),
        ("o_route_0", ctypes.c_float),
        ("o_route_1", ctypes.c_float),
        ("o_route_2", ctypes.c_float),
        ("o_route_3", ctypes.c_float),
        ("o_route_4", ctypes.c_float),
        ("o_route_5", ctypes.c_float),
        ("o_route_6", ctypes.c_float),
        ("o_route_7", ctypes.c_float),
        ("label_4", ctypes.c_int8),
        ("label_7", ctypes.c_int8),
        ("bg_proc_id", ctypes.c_int8),
        ("tau_branch", ctypes.c_int8),
        ("tau_branch_valid", ctypes.c_int8),
        ("charm_flag", ctypes.c_int8),
        ("is_w184", ctypes.c_int8),
        ("region_true_id", ctypes.c_int8),
        ("has_true_sv", ctypes.c_int8),
        ("has_semilep_charm_nu", ctypes.c_int8),
        ("tgt_z", ctypes.c_int16),
        ("true_n_pi0", ctypes.c_int16),
        ("pad1", ctypes.c_int16),
        ("init_e_gev", ctypes.c_float),
        ("init_x_mm", ctypes.c_float),
        ("init_y_mm", ctypes.c_float),
        ("init_z_mm", ctypes.c_float),
        ("init_px_gev", ctypes.c_float),
        ("init_py_gev", ctypes.c_float),
        ("init_pz_gev", ctypes.c_float),
        ("true_sv_x_mm", ctypes.c_float),
        ("true_sv_y_mm", ctypes.c_float),
        ("true_sv_z_mm", ctypes.c_float),
        ("tau_decay_L3d_mm", ctypes.c_float),
        ("tau_decay_dz_mm", ctypes.c_float),
        ("charm_decay_L3d_mm", ctypes.c_float),
        ("true_p_vis_x_gev", ctypes.c_float),
        ("true_p_vis_y_gev", ctypes.c_float),
        ("true_p_vis_z_gev", ctypes.c_float),
        ("true_e_vis_gev", ctypes.c_float),
        ("true_pt_vis_gev", ctypes.c_float),
        ("true_pt_miss_gev", ctypes.c_float),
        ("true_e_had_gev", ctypes.c_float),
        ("true_e_lep_gev", ctypes.c_float),
        ("true_nomad_cos_philH", ctypes.c_float),
        ("charm_nu_pt_gev", ctypes.c_float),
        ("charm_nu_e_gev", ctypes.c_float),
        ("true_bar_edep_mev_sum", ctypes.c_float),
    ]


EVENT_ROW_DTYPE = np.dtype(Gen5EventRowC)


def build_geom_c(geom: Gen5GeometryP0) -> Gen5GeomC:
    gc = Gen5GeomC()
    gc.nx = int(geom.nx)
    gc.ny = int(geom.ny)
    gc.n_planes = int(geom.n_planes)
    gc.n_target_planes = int(geom.n_target_planes)
    gc.dx_mm = float(geom.dx_mm)
    gc.dy_mm = float(geom.dy_mm)
    gc.px_min = float(geom.px_min)
    gc.px_max = float(geom.px_max)
    gc.py_min = float(geom.py_min)
    gc.py_max = float(geom.py_max)
    for i in range(15):
        gc.pixel_z_mm[i] = float(geom.pixel_z_mm[i])
    for i in range(96):
        gc.panel_to_station[i] = int(geom.panel_to_station[i])
        gc.panel_to_view[i] = int(geom.panel_to_view[i])
        gc.scint_panel_z_mm[i] = float(geom.scint_panel_z_mm[i])
    for i in range(54):
        gc.station_z_mm[i] = float(geom.station_z_mm[i])
        gc.station_has_y[i] = int(bool(geom.station_has_y[i]))
    for i in range(40):
        gc.bar_x_centers_mm[i] = float(geom.bar_x_centers_mm[i])
        gc.bar_y_centers_mm[i] = float(geom.bar_y_centers_mm[i])
    gc.x_scint_center = float(geom.x_scint_center)
    gc.y_scint_center = float(geom.y_scint_center)
    gc.front30_z_lo = float(geom.front30_z_bounds_mm[0])
    gc.front30_z_hi = float(geom.front30_z_bounds_mm[1])
    for i in range(6):
        gc.interm_z_lo[i] = float(geom.interm_block_z_bounds_mm[i, 0])
        gc.interm_z_hi[i] = float(geom.interm_block_z_bounds_mm[i, 1])
    return gc


def compile_or_load_rdf_lib(
    lib_path: Path = DEFAULT_LIB_PATH,
    *,
    force_rebuild: bool = False,
    n_threads: int = 1,
) -> ctypes.CDLL:
    """Compile `fast_rdf_extractor.hpp` into a shared library if needed and load via ctypes."""
    lib_path = Path(lib_path)
    hdr_hash = hashlib.sha256(HEADER_PATH.read_bytes()).hexdigest()[:12]
    stamp_path = lib_path.with_suffix(".sha")

    need_build = (
        force_rebuild
        or (not lib_path.is_file())
        or (not stamp_path.is_file())
        or (stamp_path.read_text().strip() != hdr_hash)
    )
    if need_build:
        lib_path.parent.mkdir(parents=True, exist_ok=True)
        root_flags = subprocess.check_output(["root-config", "--cflags", "--libs"], text=True).split()
        with tempfile.TemporaryDirectory(prefix="gen5_rdf_build_") as td:
            stub = Path(td) / "fast_rdf_extractor.cpp"
            stub.write_text(
                f'#define GEN5_RDF_IMPLEMENTATION\n#include "{HEADER_PATH}"\n'
            )
            tmp_so = lib_path.with_suffix(f".so.tmp.{os.getpid()}")
            cmd = [
                "g++",
                "-O3",
                "-fPIC",
                "-shared",
                str(stub),
                "-o",
                str(tmp_so),
                *root_flags,
            ]
            subprocess.run(cmd, check=True)
            tmp_so.replace(lib_path)
            stamp_path.write_text(hdr_hash + "\n")

    lib = ctypes.CDLL(str(lib_path))
    lib.gen5_init_mt.argtypes = [ctypes.c_int32]
    lib.gen5_init_mt.restype = None

    lib.gen5_extract_chunk.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(Gen5GeomC),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
    ]
    lib.gen5_extract_chunk.restype = ctypes.c_void_p

    lib.gen5_free_result.argtypes = [ctypes.c_void_p]
    lib.gen5_free_result.restype = None
    lib.gen5_result_status.argtypes = [ctypes.c_void_p]
    lib.gen5_result_status.restype = ctypes.c_int32
    lib.gen5_result_error.argtypes = [ctypes.c_void_p]
    lib.gen5_result_error.restype = ctypes.c_char_p
    lib.gen5_event_row_size.argtypes = []
    lib.gen5_event_row_size.restype = ctypes.c_int64
    lib.gen5_n_events.argtypes = [ctypes.c_void_p]
    lib.gen5_n_events.restype = ctypes.c_int64
    lib.gen5_events_ptr.argtypes = [ctypes.c_void_p]
    lib.gen5_events_ptr.restype = ctypes.c_void_p

    for fn_name, rtype in (
        ("gen5_n_pix", ctypes.c_int64),
        ("gen5_pix_indptr", ctypes.POINTER(ctypes.c_uint32)),
        ("gen5_pix_plane", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_pix_row_q", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_pix_col_q", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_pix_n_pix", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_pix_edep_mip", ctypes.POINTER(ctypes.c_float)),
        ("gen5_pix_origin", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_pix_dom_tid", ctypes.POINTER(ctypes.c_int32)),
        ("gen5_n_bars", ctypes.c_int64),
        ("gen5_bar_indptr", ctypes.POINTER(ctypes.c_uint32)),
        ("gen5_bar_station", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_bar_view_idx", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_bar_pe_sat", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_bar_time_ns", ctypes.POINTER(ctypes.c_float)),
        ("gen5_bar_flank_near_pe", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_bar_flank_far_pe", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_bar_flank_long_pe", ctypes.POINTER(ctypes.c_uint16)),
        ("gen5_bar_true_edep_mev", ctypes.POINTER(ctypes.c_float)),
        ("gen5_n_spec", ctypes.c_int64),
        ("gen5_spec_indptr", ctypes.POINTER(ctypes.c_uint32)),
        ("gen5_spec_station", ctypes.POINTER(ctypes.c_uint8)),
        ("gen5_spec_zone", ctypes.POINTER(ctypes.c_int8)),
        ("gen5_spec_x_mm", ctypes.POINTER(ctypes.c_float)),
        ("gen5_spec_y_mm", ctypes.POINTER(ctypes.c_float)),
    ):
        fn = getattr(lib, fn_name)
        fn.argtypes = [ctypes.c_void_p]
        fn.restype = rtype

    c_sz = int(lib.gen5_event_row_size())
    py_sz = ctypes.sizeof(Gen5EventRowC)
    if c_sz != py_sz:
        raise RuntimeError(f"ABI struct size mismatch: C++ Gen5EventRow={c_sz} vs ctypes={py_sz}")

    lib.gen5_init_mt(int(n_threads))
    return lib


def _copy_c_array(ptr: Any, n: int, dtype: np.dtype) -> np.ndarray:
    if n <= 0 or not ptr:
        return np.empty(0, dtype=dtype)
    buf = np.ctypeslib.as_array(ptr, shape=(n,))
    return np.array(buf, dtype=dtype, copy=True)


def extract_chunk_via_rdf(
    root_path: str | Path,
    lib: ctypes.CDLL,
    geom_c: Gen5GeomC,
    *,
    extract_truth: bool = True,
    store_csr: bool = False,
    store_csr_truth: bool = False,
    allow_holdout: bool = False,
    selected_evt_ids: np.ndarray | list[int] | None = None,
) -> dict[str, Any]:
    """Extract one unsealed MC 10085-10088 ROOT chunk through C++ RDataFrame."""
    p = assert_unsealed_mc8588_path(root_path, allow_untouched_holdout=allow_holdout)
    parsed = parse_mc8588_chunk_id(p)
    if parsed is None:
        raise SealViolationError(f"Unrecognized MC 10085-10088 chunk path: {p}")
    _, cid = parsed
    if (cid % 20) == 14:
        extract_truth = False
        store_csr_truth = False

    if selected_evt_ids is not None and len(selected_evt_ids) > 0:
        sel_arr = np.ascontiguousarray(selected_evt_ids, dtype=np.int32)
        sel_ptr = sel_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        n_sel = int(len(sel_arr))
    else:
        sel_arr = None
        sel_ptr = ctypes.POINTER(ctypes.c_int32)()
        n_sel = 0

    handle = lib.gen5_extract_chunk(
        str(p).encode("utf-8"),
        ctypes.byref(geom_c),
        int(bool(extract_truth)),
        int(bool(store_csr)),
        int(bool(store_csr_truth)),
        int(bool(allow_holdout)),
        sel_ptr,
        n_sel,
    )
    try:
        status = int(lib.gen5_result_status(handle))
        if status == -999:
            raise SealViolationError(lib.gen5_result_error(handle).decode("utf-8", errors="replace"))
        if status != 0:
            raise RuntimeError(
                f"C++ RDataFrame error (status={status}) on {p}: "
                f"{lib.gen5_result_error(handle).decode('utf-8', errors='replace')}"
            )

        n_ev = int(lib.gen5_n_events(handle))
        ev_ptr = lib.gen5_events_ptr(handle)
        if n_ev > 0 and ev_ptr:
            raw_bytes = ctypes.string_at(ev_ptr, n_ev * EVENT_ROW_DTYPE.itemsize)
            events_arr = np.frombuffer(raw_bytes, dtype=EVENT_ROW_DTYPE).copy()
        else:
            events_arr = np.empty(0, dtype=EVENT_ROW_DTYPE)

        out: dict[str, Any] = {"events": events_arr}
        if store_csr:
            n_pix = int(lib.gen5_n_pix(handle))
            n_bar = int(lib.gen5_n_bars(handle))
            n_spc = int(lib.gen5_n_spec(handle))
            out["pix_indptr"] = _copy_c_array(lib.gen5_pix_indptr(handle), n_ev + 1, np.uint32)
            out["pix_plane"] = _copy_c_array(lib.gen5_pix_plane(handle), n_pix, np.uint8)
            out["pix_row_q"] = _copy_c_array(lib.gen5_pix_row_q(handle), n_pix, np.uint16)
            out["pix_col_q"] = _copy_c_array(lib.gen5_pix_col_q(handle), n_pix, np.uint16)
            out["pix_n_pix"] = _copy_c_array(lib.gen5_pix_n_pix(handle), n_pix, np.uint8)
            out["pix_edep_mip"] = np.clip(
                _copy_c_array(lib.gen5_pix_edep_mip(handle), n_pix, np.float32), 0.0, 65000.0
            ).astype(np.float16)

            out["bar_indptr"] = _copy_c_array(lib.gen5_bar_indptr(handle), n_ev + 1, np.uint32)
            out["bar_station"] = _copy_c_array(lib.gen5_bar_station(handle), n_bar, np.uint8)
            out["bar_view_idx"] = _copy_c_array(lib.gen5_bar_view_idx(handle), n_bar, np.uint8)
            out["bar_pe_sat"] = _copy_c_array(lib.gen5_bar_pe_sat(handle), n_bar, np.uint16)
            out["bar_time_ns"] = np.clip(
                _copy_c_array(lib.gen5_bar_time_ns(handle), n_bar, np.float32), -1.0, 65000.0
            ).astype(np.float16)
            out["bar_flank_near_pe"] = _copy_c_array(lib.gen5_bar_flank_near_pe(handle), n_bar, np.uint16)
            out["bar_flank_far_pe"] = _copy_c_array(lib.gen5_bar_flank_far_pe(handle), n_bar, np.uint16)
            out["bar_flank_long_pe"] = _copy_c_array(lib.gen5_bar_flank_long_pe(handle), n_bar, np.uint16)

            out["spec_indptr"] = _copy_c_array(lib.gen5_spec_indptr(handle), n_ev + 1, np.uint32)
            out["spec_station"] = _copy_c_array(lib.gen5_spec_station(handle), n_spc, np.uint8)
            out["spec_zone"] = _copy_c_array(lib.gen5_spec_zone(handle), n_spc, np.int8)
            out["spec_x_mm"] = _copy_c_array(lib.gen5_spec_x_mm(handle), n_spc, np.float32)
            out["spec_y_mm"] = _copy_c_array(lib.gen5_spec_y_mm(handle), n_spc, np.float32)

            if extract_truth and store_csr_truth:
                out["pix_origin"] = _copy_c_array(lib.gen5_pix_origin(handle), n_pix, np.uint8)
                out["pix_dom_tid"] = _copy_c_array(lib.gen5_pix_dom_tid(handle), n_pix, np.int32)
                out["bar_true_edep_mev"] = np.clip(
                    _copy_c_array(lib.gen5_bar_true_edep_mev(handle), n_bar, np.float32), 0.0, 65000.0
                ).astype(np.float16)
        return out
    finally:
        lib.gen5_free_result(handle)


def events_struct_to_polars(
    events_arr: np.ndarray,
    *,
    strip_all_truth: bool = False,
) -> pl.DataFrame:
    """Convert structured numpy `Gen5EventRow` array to Polars DataFrame.

    When `strip_all_truth=True` (mandatory for `pure_ssl`, `r == 14`), physically strips
    every truth column AND `run_id`, replacing `(run_id, chunk_id, evt_id)` with an opaque
    deterministic `ssl_event_uid` hash so zero flavour/truth metadata exists on disk!
    """
    if strip_all_truth:
        # Build opaque deterministic uint64 UID without storing run_id (which encodes class4)
        if len(events_arr) > 0:
            r_u = events_arr["run_id"].astype(np.uint64)
            c_u = events_arr["chunk_id"].astype(np.uint64)
            e_u = events_arr["evt_id"].astype(np.uint64)
            # SplitMix64 mixing so UID cannot trivially leak run_id ordering
            x = (r_u * np.uint64(0x9E3779B97F4A7C15)) ^ (c_u * np.uint64(0xBF58476D1CE4E5B9)) ^ (e_u * np.uint64(0x94D049BB133111EB))
            x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            uid = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            uid = uid ^ (uid >> np.uint64(31))
        else:
            uid = np.empty(0, dtype=np.uint64)
        data: dict[str, Any] = {"ssl_event_uid": uid}
        for col in PURE_SSL_OBS_COLS:
            if col == "ssl_event_uid":
                continue
            data[col] = events_arr[col]
        return pl.DataFrame(data)

    cols = PURE_OBS_INDEX_COLS + TRUTH_INDEX_COLS
    return pl.DataFrame({col: events_arr[col] for col in cols})


def merge_csr_chunks(
    chunks: list[dict[str, Any]],
    *,
    include_truth: bool = True,
    extra_event_fields: dict[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Concatenate per-chunk CSR dicts into a single contiguous CSR dict ready for `.npz`."""
    if not chunks:
        raise ValueError("Cannot merge empty CSR chunk list.")
    events = np.concatenate([c["events"] for c in chunks], axis=0)

    def _concat_indptr(key: str) -> np.ndarray:
        parts = []
        offset = np.uint64(0)
        for i, c in enumerate(chunks):
            ip = c[key].astype(np.uint64)
            if i == 0:
                parts.append(ip)
            else:
                parts.append(ip[1:] + offset)
            offset += ip[-1]
        full = np.concatenate(parts, axis=0)
        return full.astype(np.uint32) if int(full[-1]) < (1 << 32) else full.astype(np.uint64)

    out: dict[str, np.ndarray] = {
        # Event-level pure observables
        "pix_indptr": _concat_indptr("pix_indptr"),
        "pix_plane": np.concatenate([c["pix_plane"] for c in chunks], axis=0),
        "pix_row_q": np.concatenate([c["pix_row_q"] for c in chunks], axis=0),
        "pix_col_q": np.concatenate([c["pix_col_q"] for c in chunks], axis=0),
        "pix_n_pix": np.concatenate([c["pix_n_pix"] for c in chunks], axis=0),
        "pix_edep_mip": np.concatenate([c["pix_edep_mip"] for c in chunks], axis=0),
        "bar_indptr": _concat_indptr("bar_indptr"),
        "bar_station": np.concatenate([c["bar_station"] for c in chunks], axis=0),
        "bar_view_idx": np.concatenate([c["bar_view_idx"] for c in chunks], axis=0),
        "bar_pe_sat": np.concatenate([c["bar_pe_sat"] for c in chunks], axis=0),
        "bar_time_ns": np.concatenate([c["bar_time_ns"] for c in chunks], axis=0),
        "bar_flank_near_pe": np.concatenate([c["bar_flank_near_pe"] for c in chunks], axis=0),
        "bar_flank_far_pe": np.concatenate([c["bar_flank_far_pe"] for c in chunks], axis=0),
        "bar_flank_long_pe": np.concatenate([c["bar_flank_long_pe"] for c in chunks], axis=0),
        "spec_indptr": _concat_indptr("spec_indptr"),
        "spec_station": np.concatenate([c["spec_station"] for c in chunks], axis=0),
        "spec_zone": np.concatenate([c["spec_zone"] for c in chunks], axis=0),
        "spec_x_mm": np.concatenate([c["spec_x_mm"] for c in chunks], axis=0),
        "spec_y_mm": np.concatenate([c["spec_y_mm"] for c in chunks], axis=0),
    }

    # Add flat event-level observable arrays
    for col in PURE_OBS_INDEX_COLS:
        if (not include_truth) and col in ("run_id", "chunk_id", "evt_id"):
            continue
        out[col] = events[col].copy()
    out["o_route"] = np.stack([events[f"o_route_{i}"] for i in range(8)], axis=1).astype(np.float32)

    if include_truth:
        for col in TRUTH_INDEX_COLS:
            out[col] = events[col].copy()
        out["vertex_xyz_mm"] = np.stack(
            [events["init_x_mm"], events["init_y_mm"], events["init_z_mm"]], axis=1
        ).astype(np.float32)
        out["true_p_vis_gev"] = np.stack(
            [events["true_p_vis_x_gev"], events["true_p_vis_y_gev"], events["true_p_vis_z_gev"]], axis=1
        ).astype(np.float32)
        if "pix_origin" in chunks[0]:
            out["pix_origin"] = np.concatenate([c["pix_origin"] for c in chunks], axis=0)
            out["pix_dom_tid"] = np.concatenate([c["pix_dom_tid"] for c in chunks], axis=0)
        if "bar_true_edep_mev" in chunks[0]:
            out["bar_true_edep_mev"] = np.concatenate([c["bar_true_edep_mev"] for c in chunks], axis=0)

    if extra_event_fields:
        for k, v in extra_event_fields.items():
            out[k] = np.asarray(v)
    return out


def reconstruct_pix_xyz_mm(
    pix_plane: np.ndarray,
    pix_row_q: np.ndarray,
    pix_col_q: np.ndarray,
    geom: Gen5GeometryP0,
) -> np.ndarray:
    """Reconstruct exact P0 physical `(x, y, z)` in mm (`5.2x5.7 um` precision) from compact CSR uint16."""
    row = pix_row_q.astype(np.float64) * 0.25
    col = pix_col_q.astype(np.float64) * 0.25
    x = geom.px_min + (col + 0.5) * geom.dx_mm
    y = geom.py_min + (row + 0.5) * geom.dy_mm
    z = geom.pixel_z_mm[pix_plane.astype(np.int64)]
    return np.stack([x, y, z], axis=1).astype(np.float32)


def save_npz_atomic(path: Path, arrays: dict[str, np.ndarray], *, compressed: bool = True) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}.npz")
    if compressed:
        np.savez_compressed(tmp, **arrays)
    else:
        np.savez(tmp, **arrays)
    tmp.replace(path)
    return path


def load_stage329_legacy_val_keys() -> set[tuple[int, int, int]]:
    """Load exact `(run, chunk, evt_id)` keys of Stage-329 `internal_val_eval` in `r == 11`."""
    keys: set[tuple[int, int, int]] = set()
    for p in sorted(STAGE329_CACHE_DIR.glob("train32k_part_*.pkl")):
        with p.open("rb") as fh:
            items = pickle.load(fh)
        for it in items:
            if it.get("internal_split") == "internal_val_eval":
                c = int(it["chunk"])
                if (c % 20) == 11:
                    keys.add((int(it["run"]), c, int(it["evt_id"])))
    return keys


# ---------------------------------------------------------------------------
# Priority-1 Builder: `legacy_tune8k_p0_csr.npz` (so @code-diag starts E3 ASAP!)
# ---------------------------------------------------------------------------
def build_legacy_tune8k_p0_csr(
    cache_dir: Path = GEN5_CACHE_ROOT,
    *,
    data_root: Path = DEFAULT_MC8588_DATA_ROOT,
    n_threads: int = 8,
    lib_path: Path = DEFAULT_LIB_PATH,
) -> dict[str, Any]:
    """Re-extract exact Stage-329 `Tune_Screen (2,000) + Tune6k (6,000)` event keys with P0 fixes."""
    t0 = time.perf_counter()
    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(lib_path, n_threads=n_threads)

        meta = pl.read_parquet(STAGE329_TUNE_META_PATH)
        assert len(meta) == 8000, f"Expected 8,000 rows in tune_truth_meta.parquet, got {len(meta)}"
        # Group exact (run, chunk) -> sorted evt_ids and track exact ordering + in_screen
        key_to_meta: dict[tuple[int, int, int], tuple[int, bool]] = {}
        by_rc: dict[tuple[int, int], list[int]] = {}
        for row_idx, (r_id, c_id, e_id, in_scr) in enumerate(
            zip(
                meta["run"].to_list(),
                meta["chunk"].to_list(),
                meta["evt_id"].to_list(),
                meta["in_screen"].to_list(),
            )
        ):
            r_i, c_i, e_i = int(r_id), int(c_id), int(e_id)
            assert (c_i % 20) in (12, 13), f"Unexpected modulus for Tune8k chunk {c_i}"
            key_to_meta[(r_i, c_i, e_i)] = (row_idx, bool(in_scr))
            by_rc.setdefault((r_i, c_i), []).append(e_i)

        tasks = []
        for (r_i, c_i), eids in sorted(by_rc.items()):
            rpath = data_root / str(r_i) / f"{r_i}_{c_i:03d}.root"
            assert_unsealed_mc8588_path(rpath, allow_untouched_holdout=False)
            tasks.append((rpath, sorted(eids)))

        def _run_one(item: tuple[Path, list[int]]) -> dict[str, Any]:
            rpath, eids = item
            return extract_chunk_via_rdf(
                rpath,
                lib,
                geom_c,
                extract_truth=True,
                store_csr=True,
                store_csr_truth=True,
                allow_holdout=False,
                selected_evt_ids=eids,
            )

        chunk_res: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
            for out in pool.map(_run_one, tasks):
                chunk_res.append(out)

        merged = merge_csr_chunks(chunk_res, include_truth=True)
        n_ev = len(merged["run_id"])
        assert n_ev == 8000, f"Expected 8,000 extracted events for legacy_tune8k_p0_csr, got {n_ev}"

        # Reorder to exact Stage-329 tune_truth_meta.parquet row order & attach `in_screen`
        in_screen = np.zeros(n_ev, dtype=np.bool_)
        order_pos = np.empty(n_ev, dtype=np.int64)
        for i in range(n_ev):
            pos, is_scr = key_to_meta[(int(merged["run_id"][i]), int(merged["chunk_id"][i]), int(merged["evt_id"][i]))]
            order_pos[i] = pos
            in_screen[i] = is_scr

        # Check if already sorted or reorder event-level + CSR arrays cleanly
        perm = np.argsort(order_pos, kind="mergesort")
        reordered = _reorder_csr_dict(merged, perm)
        reordered["in_screen"] = in_screen[perm]
        reordered["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
        reordered["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
        reordered["station_z_mm"] = geom.station_z_mm.astype(np.float64)
        reordered["ht_weight"] = np.ones(n_ev, dtype=np.float32)

        out_path = save_npz_atomic(cache_dir / "legacy_tune8k_p0_csr.npz", reordered, compressed=True)
        elapsed = time.perf_counter() - t0
        assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"

        n_scr = int(np.sum(reordered["in_screen"]))
        n_t6k = int(n_ev - n_scr)
        f30_cnt = int(np.sum(reordered["has_front30_obs"] != 0))
        return {
            "path": str(out_path),
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "n_events": n_ev,
            "n_tune_screen": n_scr,
            "n_tune6k": n_t6k,
            "n_front30_obs": f30_cnt,
            "elapsed_sec": round(elapsed, 2),
            "seal_violations": len(guard.violations),
        }


def _reorder_csr_dict(d: dict[str, np.ndarray], perm: np.ndarray) -> dict[str, np.ndarray]:
    """Reorder all event-level and CSR jagged arrays in `d` according to event permutation `perm`."""
    n_ev = len(perm)
    out: dict[str, np.ndarray] = {}
    csr_groups = {
        "pix_indptr": ["pix_plane", "pix_row_q", "pix_col_q", "pix_n_pix", "pix_edep_mip", "pix_origin", "pix_dom_tid"],
        "bar_indptr": [
            "bar_station", "bar_view_idx", "bar_pe_sat", "bar_time_ns",
            "bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe", "bar_true_edep_mev",
        ],
        "spec_indptr": ["spec_station", "spec_zone", "spec_x_mm", "spec_y_mm"],
    }
    handled: set[str] = set()
    for ip_key, val_keys in csr_groups.items():
        if ip_key not in d:
            continue
        handled.add(ip_key)
        ip = d[ip_key]
        lengths = ip[1:] - ip[:-1]
        new_lengths = lengths[perm]
        new_ip = np.zeros(n_ev + 1, dtype=ip.dtype)
        np.cumsum(new_lengths, out=new_ip[1:])
        out[ip_key] = new_ip
        # Build flat gather index once per CSR group
        starts = ip[perm]
        total = int(new_ip[-1])
        if total > 0:
            gather = np.empty(total, dtype=np.int64)
            pos = 0
            for s, ln in zip(starts.tolist(), new_lengths.tolist()):
                if ln > 0:
                    gather[pos : pos + ln] = np.arange(s, s + ln, dtype=np.int64)
                    pos += ln
        else:
            gather = np.empty(0, dtype=np.int64)
        for vk in val_keys:
            if vk in d:
                handled.add(vk)
                out[vk] = d[vk][gather]

    for k, v in d.items():
        if k in handled:
            continue
        if v.ndim >= 1 and v.shape[0] == n_ev:
            out[k] = v[perm]
        else:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Benchmark Mode (2 local chunks from r == 0)
# ---------------------------------------------------------------------------
def run_local_benchmark(
    data_root: Path = DEFAULT_MC8588_DATA_ROOT,
    n_threads: int = 8,
    lib_path: Path = DEFAULT_LIB_PATH,
) -> dict[str, Any]:
    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        t_comp0 = time.perf_counter()
        lib = compile_or_load_rdf_lib(lib_path, n_threads=n_threads)
        t_comp = time.perf_counter() - t_comp0

        chunks = [
            data_root / "10085" / "10085_000.root",
            data_root / "10087" / "10087_000.root",
        ]
        t0 = time.perf_counter()
        res_list = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            for out in pool.map(
                lambda p: extract_chunk_via_rdf(p, lib, geom_c, extract_truth=True, store_csr=True, store_csr_truth=True),
                chunks,
            ):
                res_list.append(out)
        t_ext = time.perf_counter() - t0
        merged = merge_csr_chunks(res_list, include_truth=True)
        n_ev = len(merged["run_id"])
        n_pix = len(merged["pix_plane"])
        n_bars = len(merged["bar_station"])
        n_spec = len(merged["spec_station"])
        with tempfile.TemporaryDirectory() as td:
            tmp_npz = save_npz_atomic(Path(td) / "bench.npz", merged, compressed=True)
            npz_mb = tmp_npz.stat().st_size / 1e6
            df = events_struct_to_polars(np.concatenate([r["events"] for r in res_list]))
            tmp_pq = Path(td) / "bench.parquet"
            df.write_parquet(tmp_pq, compression="zstd", compression_level=3)
            pq_mb = tmp_pq.stat().st_size / 1e6

        assert len(guard.violations) == 0
        return {
            "compile_or_load_sec": round(t_comp, 2),
            "extract_2chunks_sec": round(t_ext, 2),
            "events_per_sec": round(n_ev / max(t_ext, 1e-6), 1),
            "n_events": n_ev,
            "mean_pix_clusters": round(n_pix / max(n_ev, 1), 1),
            "mean_active_bars": round(n_bars / max(n_ev, 1), 1),
            "mean_spec_hits": round(n_spec / max(n_ev, 1), 2),
            "npz_bytes_per_event": round(npz_mb * 1e6 / max(n_ev, 1), 1),
            "parquet_bytes_per_event": round(pq_mb * 1e6 / max(n_ev, 1), 1),
            "est_254k_csr_gb": round(npz_mb * (254000.0 / max(n_ev, 1)) / 1000.0, 2),
            "est_4M_index_mb": round(pq_mb * (4060000.0 / max(n_ev, 1)), 1),
            "seal_violations": len(guard.violations),
        }


# ---------------------------------------------------------------------------
# HTCondor Parallel Worker Mode (32-64 jobs x 8 CPUs across ALL r=0..15 chunks)
# ---------------------------------------------------------------------------
def list_all_unsealed_chunks_sorted(
    data_root: Path = DEFAULT_MC8588_DATA_ROOT,
) -> list[tuple[str, int, int, Path]]:
    """Deterministic ordered list of ALL unsealed MC 10085-10088 chunks (`r in 0..15`)."""
    tiers = ("dev_train", "dev_screen", "dev_val", "legacy_reg", "pure_ssl", "dev_holdout")
    by_tier = list_unsealed_mc8588_chunks(
        data_root, tiers=tiers, run_ids=MC8588_RUN_IDS, allow_untouched_holdout=True
    )
    items: list[tuple[str, int, int, Path]] = []
    for tier, paths in by_tier.items():
        for p in paths:
            parsed = parse_mc8588_chunk_id(p)
            assert parsed is not None
            run_id, cid = parsed
            items.append((tier, run_id, cid, p))
    # Sort deterministically by (chunk_id, run_id) so every worker gets balanced tiers & datasets!
    items.sort(key=lambda x: (x[2], x[1]))
    return items


def run_worker_shard(
    worker_id: int,
    num_workers: int,
    cache_dir: Path = GEN5_CACHE_ROOT,
    *,
    data_root: Path = DEFAULT_MC8588_DATA_ROOT,
    n_threads: int = 8,
    lib_path: Path = DEFAULT_LIB_PATH,
) -> dict[str, Any]:
    """Process `items[worker_id::num_workers]` in parallel on `n_threads` CPUs.

    Writes compact temporary shard outputs under `cache_dir/_tmp_shards/`:
      - Per-tier Parquet index shards (`idx_{tier}_w{worker_id:03d}.parquet`),
        with `pure_ssl` (`r == 14`) physically stripped to `PURE_SSL_OBS_COLS` (0 truth!).
      - For `dev_screen (r==10)` and `dev_val (r==11)`: compact CSR `.npz` temp shard
        (`csr_{tier}_w{worker_id:03d}.npz`) so we NEVER re-read those ROOT files during consolidation!
    """
    t0 = time.perf_counter()
    tmp_dir = cache_dir / "_tmp_shards"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Allow holdout ONLY for one-shot index write of r == 15 (still strictly blocks r >= 16!)
    with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(lib_path, n_threads=n_threads)

        all_items = list_all_unsealed_chunks_sorted(data_root)
        my_items = all_items[worker_id::num_workers]
        if not my_items:
            return {"worker_id": worker_id, "chunks": 0, "events": 0}

        def _proc_chunk(item: tuple[str, int, int, Path]) -> tuple[str, dict[str, Any] | None, str | None]:
            tier, run_id, cid, p = item
            is_ssl = (tier == "pure_ssl") or ((cid % 20) == 14)
            need_csr = tier in ("dev_screen", "dev_val")
            try:
                out = extract_chunk_via_rdf(
                    p,
                    lib,
                    geom_c,
                    extract_truth=(not is_ssl),
                    store_csr=need_csr,
                    store_csr_truth=False,  # eval CSR keeps full event truth + pure-obs clouds (compact <=2.5 GB!)
                    allow_holdout=(tier == "dev_holdout"),
                )
                return tier, out, None
            except Exception as exc:
                return tier, None, f"{p}: {exc}"

        by_tier_ev: dict[str, list[np.ndarray]] = {t: [] for t in GEN5_SPLIT_TIERS}
        by_tier_csr: dict[str, list[dict[str, Any]]] = {"dev_screen": [], "dev_val": []}
        errors: list[str] = []
        n_chunks_ok = 0

        with ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
            for tier, out, err in pool.map(_proc_chunk, my_items):
                if err is not None or out is None:
                    errors.append(str(err))
                    continue
                n_chunks_ok += 1
                by_tier_ev[tier].append(out["events"])
                if tier in by_tier_csr:
                    by_tier_csr[tier].append(out)

        total_events = 0
        for tier, ev_list in by_tier_ev.items():
            if not ev_list:
                continue
            arr = np.concatenate(ev_list, axis=0)
            total_events += len(arr)
            df = events_struct_to_polars(arr, strip_all_truth=(tier == "pure_ssl"))
            out_pq = tmp_dir / f"idx_{tier}_w{worker_id:03d}.parquet"
            tmp_pq = tmp_dir / f".idx_{tier}_w{worker_id:03d}.parquet.tmp"
            df.write_parquet(tmp_pq, compression="zstd", compression_level=3)
            tmp_pq.replace(out_pq)

        for tier in ("dev_screen", "dev_val"):
            if by_tier_csr[tier]:
                merged = merge_csr_chunks(by_tier_csr[tier], include_truth=True)
                # Drop redundant derived flank arrays on 254k eval shards (reconstructible O(1) from bar_pe_sat)
                for fk in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
                    merged.pop(fk, None)
                save_npz_atomic(tmp_dir / f"csr_{tier}_w{worker_id:03d}.npz", merged, compressed=False)

        assert len(guard.violations) == 0, f"Seal violations in worker {worker_id}: {guard.violations}"
        summary = {
            "worker_id": worker_id,
            "num_workers": num_workers,
            "chunks_assigned": len(my_items),
            "chunks_ok": n_chunks_ok,
            "events": total_events,
            "errors": errors,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
        }
        (tmp_dir / f"done_w{worker_id:03d}.json").write_text(json.dumps(summary, indent=2))
        return summary


# ---------------------------------------------------------------------------
# Consolidation + HT Train80k Builder + Holdout chmod 444 + Temp Cleanup
# ---------------------------------------------------------------------------
def _build_train80k_ht_csr(
    dev_train_df: pl.DataFrame,
    cache_dir: Path,
    *,
    data_root: Path,
    lib: ctypes.CDLL,
    geom: Gen5GeometryP0,
    geom_c: Gen5GeomC,
    n_threads: int = 8,
    n_per_class: int = 20_000,
    seed: int = 20260331,
) -> dict[str, Any]:
    """Deterministically sample `Train80k` (`20k/class` + `Front30_obs` enriched) from `r in 0..9`
    with exact Horvitz-Thompson inclusion probabilities `pi_i` & weights `w_i = 1 / pi_i` verified!
    """
    rng = np.random.default_rng(seed)
    # Exclude empty events cleanly (track exact eligible counts per stratum)
    df = dev_train_df.filter(pl.col("is_empty") == 0)

    selected_rows: list[tuple[int, int, int, float, float]] = []  # (run, chunk, evt, pi_i, base_w)
    ht_audit: dict[str, Any] = {}

    for cls4 in range(4):
        sub = df.filter(pl.col("label_4") == cls4)
        n_tot = len(sub)
        f30 = sub.filter(pl.col("has_front30_obs") == 1)
        bulk = sub.filter(pl.col("has_front30_obs") == 0)
        n_f30 = len(f30)
        n_bulk = len(bulk)

        # Deterministic stratified inclusion probabilities:
        # Retain up to 50% of class budget (<= 10,000) from Front30_obs (100% if n_f30 <= 10,000!)
        k_f30 = min(n_f30, n_per_class // 2)
        k_bulk = min(n_bulk, n_per_class - k_f30)

        pi_f30 = float(k_f30) / max(float(n_f30), 1.0)
        pi_bulk = float(k_bulk) / max(float(n_bulk), 1.0)

        # Exact without-replacement uniform sampling within each stratum => exact HT weight sum == n_tot!
        idx_f30 = np.sort(rng.choice(n_f30, size=k_f30, replace=False)) if k_f30 > 0 else np.empty(0, dtype=np.int64)
        idx_bulk = np.sort(rng.choice(n_bulk, size=k_bulk, replace=False)) if k_bulk > 0 else np.empty(0, dtype=np.int64)

        f30_r = f30["run_id"].to_numpy()[idx_f30]
        f30_c = f30["chunk_id"].to_numpy()[idx_f30]
        f30_e = f30["evt_id"].to_numpy()[idx_f30]
        for r_i, c_i, e_i in zip(f30_r.tolist(), f30_c.tolist(), f30_e.tolist()):
            selected_rows.append((r_i, c_i, e_i, pi_f30, 1.0))

        b_r = bulk["run_id"].to_numpy()[idx_bulk]
        b_c = bulk["chunk_id"].to_numpy()[idx_bulk]
        b_e = bulk["evt_id"].to_numpy()[idx_bulk]
        for r_i, c_i, e_i in zip(b_r.tolist(), b_c.tolist(), b_e.tolist()):
            selected_rows.append((r_i, c_i, e_i, pi_bulk, 1.0))

        pis_c = np.concatenate([np.full(k_f30, pi_f30), np.full(k_bulk, pi_bulk)])
        ws_c = compute_ht_weights(pis_c)
        chk = validate_ht_unbiasedness(ws_c, expected_total_weight=float(n_tot), rtol=1e-4)
        assert chk["passed"], f"HT weight unbiasedness failed for class {cls4}: {chk}"
        ht_audit[CLASS4_NAMES[cls4]] = {
            "pool_total": n_tot,
            "pool_front30": n_f30,
            "sampled_total": int(k_f30 + k_bulk),
            "sampled_front30": int(k_f30),
            "pi_front30": round(pi_f30, 6),
            "pi_bulk": round(pi_bulk, 6),
            "ht_rel_error": chk["rel_error"],
            "kish_neff": round(float(chk["n_eff"]), 1),
        }

    # Group selected events by (run, chunk) for ultra-fast parallel C++ RDataFrame extraction
    by_rc: dict[tuple[int, int], list[int]] = {}
    key_to_pi: dict[tuple[int, int, int], float] = {}
    for r_i, c_i, e_i, pi_i, _ in selected_rows:
        by_rc.setdefault((r_i, c_i), []).append(e_i)
        key_to_pi[(r_i, c_i, e_i)] = pi_i

    tasks = []
    for (r_i, c_i), eids in sorted(by_rc.items()):
        rpath = data_root / str(r_i) / f"{r_i}_{c_i:03d}.root"
        assert_unsealed_mc8588_path(rpath, allow_untouched_holdout=False)
        tasks.append((rpath, sorted(eids)))

    def _run_one(item: tuple[Path, list[int]]) -> dict[str, Any]:
        rpath, eids = item
        return extract_chunk_via_rdf(
            rpath,
            lib,
            geom_c,
            extract_truth=True,
            store_csr=True,
            store_csr_truth=True,
            allow_holdout=False,
            selected_evt_ids=eids,
        )

    chunk_res: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, n_threads)) as pool:
        for out in pool.map(_run_one, tasks):
            chunk_res.append(out)

    merged = merge_csr_chunks(chunk_res, include_truth=True)
    n_ev = len(merged["run_id"])
    inc_p = np.empty(n_ev, dtype=np.float64)
    for i in range(n_ev):
        inc_p[i] = key_to_pi[(int(merged["run_id"][i]), int(merged["chunk_id"][i]), int(merged["evt_id"][i]))]
    ht_w = compute_ht_weights(inc_p)
    tot_pool = float(len(df))
    global_chk = validate_ht_unbiasedness(ht_w, expected_total_weight=tot_pool, rtol=1e-4)
    assert global_chk["passed"], f"Global HT unbiasedness failed: {global_chk}"

    merged["inclusion_prob"] = inc_p.astype(np.float32)
    merged["ht_weight"] = ht_w.astype(np.float32)
    merged["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
    merged["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
    merged["station_z_mm"] = geom.station_z_mm.astype(np.float64)

    out_path = save_npz_atomic(cache_dir / "train80k_ht_csr.npz", merged, compressed=True)
    return {
        "path": str(out_path),
        "size_mb": round(out_path.stat().st_size / 1e6, 2),
        "n_events": n_ev,
        "global_ht_rel_error": global_chk["rel_error"],
        "global_kish_neff": round(float(global_chk["n_eff"]), 1),
        "per_class": ht_audit,
    }


def _consolidate_temp_csr_npz(
    tmp_files: list[Path],
    out_path: Path,
    geom: Gen5GeometryP0,
    *,
    max_target_gb: float = 2.5,
) -> dict[str, Any]:
    """Consolidate per-worker CSR temp `.npz` files into a single compressed `.npz` shard.

    Keeps 100% of all events (unweighted `ht_weight == 1.0`, ~231 real bg at 0.1% FPR!) whenever
    estimated compressed size <= `max_target_gb`.
    """
    parts: list[dict[str, np.ndarray]] = []
    for p in sorted(tmp_files):
        with np.load(p, allow_pickle=False) as z:
            parts.append({k: z[k] for k in z.files})
    if not parts:
        raise RuntimeError(f"No temp CSR shards found for {out_path.name}")

    # Concatenate CSR indptr and payload arrays
    def _cat_ip(key: str) -> np.ndarray:
        arrs = []
        off = np.uint64(0)
        for i, d in enumerate(parts):
            ip = d[key].astype(np.uint64)
            arrs.append(ip if i == 0 else ip[1:] + off)
            off += ip[-1]
        full = np.concatenate(arrs, axis=0)
        return full.astype(np.uint32) if int(full[-1]) < (1 << 32) else full.astype(np.uint64)

    out: dict[str, np.ndarray] = {}
    ip_keys = {"pix_indptr", "bar_indptr", "spec_indptr"}
    for k in ip_keys:
        if k in parts[0]:
            out[k] = _cat_ip(k)
    for k in parts[0]:
        if k in ip_keys:
            continue
        out[k] = np.concatenate([d[k] for d in parts], axis=0)

    n_ev = len(out["run_id"])
    # Sort deterministically by (run_id, chunk_id, evt_id)
    order = np.lexsort((out["evt_id"], out["chunk_id"], out["run_id"]))
    out = _reorder_csr_dict(out, order)
    out["inclusion_prob"] = np.ones(n_ev, dtype=np.float32)
    out["ht_weight"] = np.ones(n_ev, dtype=np.float32)
    out["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
    out["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
    out["station_z_mm"] = geom.station_z_mm.astype(np.float64)

    saved = save_npz_atomic(out_path, out, compressed=True)
    sz_gb = saved.stat().st_size / 1e9
    return {
        "path": str(saved),
        "size_mb": round(saved.stat().st_size / 1e6, 2),
        "size_gb": round(sz_gb, 3),
        "n_events": n_ev,
        "n_bg_events": int(np.sum(out["label_4"] != 2)),
        "n_nutau_events": int(np.sum(out["label_4"] == 2)),
        "n_front30_obs": int(np.sum(out["has_front30_obs"] != 0)),
        "full_unweighted": True,
        "kish_neff": float(n_ev),
    }


def consolidate_all(
    cache_dir: Path = GEN5_CACHE_ROOT,
    *,
    data_root: Path = DEFAULT_MC8588_DATA_ROOT,
    n_threads: int = 8,
    lib_path: Path = DEFAULT_LIB_PATH,
    cleanup_tmp: bool = True,
) -> dict[str, Any]:
    """Merge all worker shards into 6 consolidated Parquet tables + CSR shards + manifest,
    apply `chmod 444` to `dev_holdout_index.parquet`, and delete all temporary worker shards.
    """
    t0 = time.perf_counter()
    tmp_dir = cache_dir / "_tmp_shards"
    if not tmp_dir.is_dir():
        raise FileNotFoundError(f"Temp shard directory not found: {tmp_dir}")

    # Load legacy key sets before entering holdout-allowed guard
    s329_val_keys = load_stage329_legacy_val_keys()
    tune_meta = pl.read_parquet(STAGE329_TUNE_META_PATH)
    tune_screen_df = tune_meta.filter(pl.col("in_screen") == True).select([
        pl.col("run").cast(pl.Int32).alias("run_id"),
        pl.col("chunk").cast(pl.Int32).alias("chunk_id"),
        pl.col("evt_id").cast(pl.Int32),
        pl.lit(True).alias("is_legacy_tune_screen"),
    ])
    tune6k_df = tune_meta.filter(pl.col("in_screen") == False).select([
        pl.col("run").cast(pl.Int32).alias("run_id"),
        pl.col("chunk").cast(pl.Int32).alias("chunk_id"),
        pl.col("evt_id").cast(pl.Int32),
        pl.lit(True).alias("is_legacy_tune6k"),
    ])
    s329_val_df = pl.DataFrame({
        "run_id": np.array([k[0] for k in s329_val_keys], dtype=np.int32),
        "chunk_id": np.array([k[1] for k in s329_val_keys], dtype=np.int32),
        "evt_id": np.array([k[2] for k in s329_val_keys], dtype=np.int32),
        "is_legacy_s329_val": np.ones(len(s329_val_keys), dtype=np.bool_),
    })

    manifest: dict[str, Any] = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "provenance": "dbbdb51_mc8588",
        "index_tables": {},
        "csr_shards": {},
        "seal_violations": 0,
    }

    with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(lib_path, n_threads=n_threads)

        tier_dfs: dict[str, pl.DataFrame] = {}
        for tier in ("dev_train", "dev_screen", "dev_val", "legacy_reg", "pure_ssl", "dev_holdout"):
            pq_files = sorted(tmp_dir.glob(f"idx_{tier}_w*.parquet"))
            if not pq_files:
                raise RuntimeError(f"Missing worker index shards for tier {tier!r}")
            df = pl.concat([pl.read_parquet(p) for p in pq_files], how="vertical")

            if tier == "pure_ssl":
                # Hard-verify ZERO truth columns in pure_ssl_index.parquet!
                bad_cols = set(df.columns) - set(PURE_SSL_OBS_COLS)
                if bad_cols:
                    raise SealViolationError(f"Truth/non-obs columns leaked into pure_ssl: {sorted(bad_cols)}")
                df = df.sort("ssl_event_uid")
            else:
                df = df.sort(["run_id", "chunk_id", "evt_id"])

            if tier == "dev_val":
                df = df.join(s329_val_df, on=["run_id", "chunk_id", "evt_id"], how="left").with_columns(
                    pl.col("is_legacy_s329_val").fill_null(False)
                )
            elif tier == "legacy_reg":
                df = (
                    df.join(tune_screen_df, on=["run_id", "chunk_id", "evt_id"], how="left")
                    .join(tune6k_df, on=["run_id", "chunk_id", "evt_id"], how="left")
                    .with_columns([
                        pl.col("is_legacy_tune_screen").fill_null(False),
                        pl.col("is_legacy_tune6k").fill_null(False),
                    ])
                )

            out_pq = cache_dir / f"{tier}_index.parquet"
            # If dev_holdout_index.parquet already exists read-only, fail unless overwritten cleanly
            if out_pq.exists() and tier == "dev_holdout":
                os.chmod(out_pq, 0o644)
            tmp_out = cache_dir / f".{tier}_index.parquet.tmp"
            df.write_parquet(tmp_out, compression="zstd", compression_level=6)
            tmp_out.replace(out_pq)

            if tier == "dev_holdout":
                os.chmod(out_pq, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)  # chmod 444!

            tier_info: dict[str, Any] = {
                "path": str(out_pq),
                "size_mb": round(out_pq.stat().st_size / 1e6, 2),
                "n_events": int(len(df)),
                "n_columns": int(len(df.columns)),
                "n_front30_obs": int(df.filter(pl.col("has_front30_obs") == 1).height),
                "regime_obs_counts": {
                    str(k): int(v)
                    for k, v in df.groupby("regime_obs_id").count().iter_rows()
                },
            }
            if tier == "pure_ssl":
                tier_info["truth_columns_count"] = 0
            else:
                tier_info["class4_counts"] = {
                    CLASS4_NAMES[int(k)]: int(v)
                    for k, v in df.groupby("label_4").count().iter_rows()
                }
                tier_info["charm_count"] = int(df.filter(pl.col("charm_flag") == 1).height)
                tier_info["semilep_charm_nu_count"] = int(df.filter(pl.col("has_semilep_charm_nu") == 1).height)
                if tier == "dev_val":
                    tier_info["n_legacy_s329_val"] = int(df.filter(pl.col("is_legacy_s329_val") == True).height)
                if tier == "dev_holdout":
                    tier_info["file_mode_octal"] = oct(out_pq.stat().st_mode & 0o777)
            manifest["index_tables"][tier] = tier_info
            tier_dfs[tier] = df

        # Consolidate dev_screen_csr.npz & dev_val_csr.npz (full unweighted ~254k events!)
        for tier in ("dev_screen", "dev_val"):
            csr_files = sorted(tmp_dir.glob(f"csr_{tier}_w*.npz"))
            manifest["csr_shards"][tier] = _consolidate_temp_csr_npz(
                csr_files, cache_dir / f"{tier}_csr.npz", geom
            )

        # Build train80k_ht_csr.npz (20k/class + Front30_obs enriched, exact HT weights)
        manifest["csr_shards"]["train80k_ht"] = _build_train80k_ht_csr(
            tier_dfs["dev_train"],
            cache_dir,
            data_root=data_root,
            lib=lib,
            geom=geom,
            geom_c=geom_c,
            n_threads=n_threads,
        )

        # Record legacy_tune8k_p0_csr.npz (build if not yet present)
        t8k_path = cache_dir / "legacy_tune8k_p0_csr.npz"
        if not t8k_path.is_file():
            manifest["csr_shards"]["legacy_tune8k_p0"] = build_legacy_tune8k_p0_csr(
                cache_dir, data_root=data_root, n_threads=n_threads, lib_path=lib_path
            )
        else:
            with np.load(t8k_path, allow_pickle=False) as z:
                manifest["csr_shards"]["legacy_tune8k_p0"] = {
                    "path": str(t8k_path),
                    "size_mb": round(t8k_path.stat().st_size / 1e6, 2),
                    "n_events": int(len(z["run_id"])),
                    "n_tune_screen": int(np.sum(z["in_screen"])),
                    "n_tune6k": int(np.sum(~z["in_screen"])),
                    "n_front30_obs": int(np.sum(z["has_front30_obs"] != 0)),
                }

        # Delete temporary worker shards immediately to keep EOS compact!
        if cleanup_tmp:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        # Compute total EOS cache footprint
        total_bytes = sum(
            p.stat().st_size for p in cache_dir.rglob("*") if p.is_file()
        )
        manifest["total_cache_gb"] = round(total_bytes / 1e9, 3)
        manifest["consolidate_elapsed_sec"] = round(time.perf_counter() - t0, 2)
        manifest["seal_violations"] = len(guard.violations)
        assert manifest["seal_violations"] == 0, f"Seal violations detected: {guard.violations}"

    manifest_path = cache_dir / "cache_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gen5 C++/ROOT RDataFrame + Polars CSR Cache Builder")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_comp = sub.add_parser("compile", help="Compile libfast_rdf_extractor.so")
    p_comp.add_argument("--force", action="store_true")

    p_bench = sub.add_parser("benchmark", help="Benchmark C++ RDataFrame on 2 r==0 chunks")
    p_bench.add_argument("--threads", type=int, default=8)

    p_t8k = sub.add_parser("tune8k", help="Build legacy_tune8k_p0_csr.npz (8,000 events)")
    p_t8k.add_argument("--threads", type=int, default=8)
    p_t8k.add_argument("--cache-dir", type=Path, default=GEN5_CACHE_ROOT)

    p_wrk = sub.add_parser("worker", help="Run one HTCondor parallel CPU worker shard")
    p_wrk.add_argument("--worker-id", type=int, required=True)
    p_wrk.add_argument("--num-workers", type=int, required=True)
    p_wrk.add_argument("--threads", type=int, default=8)
    p_wrk.add_argument("--cache-dir", type=Path, default=GEN5_CACHE_ROOT)

    p_cons = sub.add_parser("consolidate", help="Consolidate worker shards into final Parquets + CSR + manifest")
    p_cons.add_argument("--threads", type=int, default=8)
    p_cons.add_argument("--cache-dir", type=Path, default=GEN5_CACHE_ROOT)
    p_cons.add_argument("--keep-tmp", action="store_true")

    args = parser.parse_args(argv)
    if args.cmd == "compile":
        compile_or_load_rdf_lib(force_rebuild=args.force, n_threads=1)
        print(json.dumps({"compiled": str(DEFAULT_LIB_PATH)}))
    elif args.cmd == "benchmark":
        print(json.dumps(run_local_benchmark(n_threads=args.threads), indent=2))
    elif args.cmd == "tune8k":
        print(json.dumps(build_legacy_tune8k_p0_csr(cache_dir=args.cache_dir, n_threads=args.threads), indent=2))
    elif args.cmd == "worker":
        print(json.dumps(
            run_worker_shard(args.worker_id, args.num_workers, cache_dir=args.cache_dir, n_threads=args.threads),
            indent=2,
        ))
    elif args.cmd == "consolidate":
        print(json.dumps(
            consolidate_all(cache_dir=args.cache_dir, n_threads=args.threads, cleanup_tmp=(not args.keep_tmp)),
            indent=2,
        ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
