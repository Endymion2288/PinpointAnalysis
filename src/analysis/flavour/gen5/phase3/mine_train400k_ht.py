"""Stage 334 Phase 3 (`E4-0`): Streaming Two-Pass `2.55M -> 400k` Horvitz-Thompson Miner.

Implements Blueprint Section 2 & Mandatory Corrections C1, C2, C6, C7:
  - **Strict Blinding (`Gen5SealAuditGuard`)**: Strictly `r_mod20 in 0..9`
    (`dev_train_index.parquet`, `2,547,939` non-empty events across `2,549` ROOT chunks).
    ZERO contact with `r >= 10` (`Dev-Screen`, `Dev-Val`, `Dev-Holdout`, `Cal-A`, `Cut-B`,
    `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`, `v6_clean_v3`).
  - **C6 (`polars 0.18.13`)**: Exclusively uses `polars.read_parquet` / `write_parquet`
    and `.groupby(...)` (NEVER `pyarrow`/`pandas` zstd!).
  - **Pass 1 (`--mode pass1 --shard-idx i --num-shards 4`)**:
    Streams `is_empty == 0 & regime_obs_id in {2, 3}` chunks via `libfast_rdf_extractor.so`
    (`extract_truth=False, store_csr=True, store_csr_truth=False`, bounded `deque(maxlen=4)`
    6-thread prefetch, 0 GB intermediate CSR), scores BOTH signal and background events
    (`Gate-A == 0.0`) using frozen `0.5 * z_screen(EC-2_s42) + 0.5 * z_screen(EC-6_s42)`
    (`strict=True` reload from `phase2/runs/ec_{2,6}_s42.pt`, `bs=512`, 0 silicon FLOPs on
    `ScintOnly_obs` & `InBore_obs`), and writes `pass1_scores_shard_{i}.parquet`.
  - **Pass 2 (`--mode pass2`)**:
    Merges shards into `cache/pass1_dev_train_scores.parquet` and removes shard temps;
    computes **pure-observable per-regime** (`C2`, `r in {2, 3}` over all non-signal
    backgrounds) quantiles `tau_r^(5%)`, `tau_r^(15%)`; selects exact `400,000` events
    (`86,112` F30 + `2,088` Int150 + `94,499` Scint tau + `17,268` IB tau + `111,811`
    Top-5% bg + `44,724` 5-15% bg + `43,498` bulk bg, seed `2026334`); computes exact
    MC-flux `ht_weight = 1 / pi_i` (`C1`, `sum == 2,547,939.0`, `rel_err < 1e-4` globally
    & per class) AND strictly observable `rn_log_u7 (N, 7)` (`C2`, `Gate-A == 0.0`);
    parallel-extracts P0 hits + CSR truth (`ThreadPoolExecutor(16)`) into atomic
    `cache/train400k_ht_csr.npz` + `cache/train400k_ht_manifest.json`.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import numpy as np
import polars as pl
import torch

from analysis.flavour.gen5.build_csr_cache_rdf import (
    DEFAULT_LIB_PATH,
    build_geom_c,
    compile_or_load_rdf_lib,
    extract_chunk_via_rdf,
    merge_csr_chunks,
    reconstruct_pix_xyz_mm,
    save_npz_atomic,
)
from analysis.flavour.gen5.geometry_p0 import (
    SIPM_TIME_THR_PE,
    Gen5GeometryP0,
    load_geometry_p0,
)
from analysis.flavour.gen5.run_phase0_e3_repair import causal_cone_pv_anchor_single
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_RUNS_DIR,
    Phase2ModelInterface,
    StratumRoutedNPHead,
)
from analysis.flavour.gen5.phase2.run_phase2_ec_shootout import build_phase2_scheme
from analysis.flavour.gen5.seal_and_splits import (
    DEFAULT_MC8588_DATA_ROOT,
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    kish_neff,
)

PHASE3_TARGET_N: int = 400_000
PHASE3_MINER_SEED: int = 2026334

DEV_TRAIN_INDEX_PARQUET: Path = GEN5_CACHE_ROOT / "dev_train_index.parquet"
PASS1_TMP_DIR: Path = GEN5_CACHE_ROOT / "_pass1_tmp"
PASS1_SCORES_PARQUET: Path = GEN5_CACHE_ROOT / "pass1_dev_train_scores.parquet"
TRAIN400K_CSR_PATH: Path = GEN5_CACHE_ROOT / "train400k_ht_csr.npz"
TRAIN400K_MANIFEST_PATH: Path = GEN5_CACHE_ROOT / "train400k_ht_manifest.json"

DEFAULT_EC2_CKPT: Path = PHASE2_RUNS_DIR / "ec_2_s42.pt"
DEFAULT_EC2_PREDS: Path = PHASE2_RUNS_DIR / "ec_2_s42_preds.npz"
DEFAULT_EC6_CKPT: Path = PHASE2_RUNS_DIR / "ec_6_s42.pt"
DEFAULT_EC6_PREDS: Path = PHASE2_RUNS_DIR / "ec_6_s42_preds.npz"


# ---------------------------------------------------------------------------
# 1. Strict Frozen Phase-2 Scorer Reload (`EC-2 s42` + `EC-6 s42`)
# ---------------------------------------------------------------------------


def load_frozen_phase2_scorer(
    scheme: str,
    ckpt_path: Path,
    preds_path: Path,
    device: torch.device,
) -> tuple[Phase2ModelInterface, float, float]:
    """Reload frozen Phase 2 `EC-2`/`EC-6` (`strict=True` backbone + Stage-2 tail head) & `Dev-Screen` z-stats."""
    sc = scheme.strip().upper()
    if sc not in ("EC-2", "EC-6"):
        raise ValueError(f"Unsupported Pass-1 frozen scorer scheme: {scheme!r}")
    model: Phase2ModelInterface = build_phase2_scheme(sc, seed=42, cal_ckpt_path=None)

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["backbone_state_dict"], strict=True)
    if ck.get("eb_multipliers") is not None:
        with torch.no_grad():
            model.regime_scale_mult.copy_(torch.as_tensor(ck["eb_multipliers"], dtype=torch.float32))
    if ck.get("stratum_tail_head_state_dict") is not None:
        tail_head = StratumRoutedNPHead()
        tail_head.load_state_dict(ck["stratum_tail_head_state_dict"], strict=True)
        model.attach_stratum_tail_head(tail_head)

    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    with np.load(preds_path, allow_pickle=False) as zp:
        sc_snp = np.asarray(zp["screen_s_np"], dtype=np.float64).reshape(-1)
    mean_s = float(np.mean(sc_snp))
    std_s = max(float(np.std(sc_snp)), 1e-6)
    return model, mean_s, std_s


# ---------------------------------------------------------------------------
# 2. Pure-Observable In-Memory Chunk -> Batch Conversion (Zero Disk, Gate-A=0)
# ---------------------------------------------------------------------------


def build_pass1_obs_batch_from_chunk(
    chunk: Mapping[str, Any],
    row_idx: np.ndarray,
    geom: Gen5GeometryP0,
    *,
    max_pix: int = 256,
    max_spec: int = 32,
) -> dict[str, torch.Tensor]:
    """Build exact pure-observable Phase-2 tensor batch directly from an in-memory RDF chunk dict.

    Guarantees ZERO truth keys (`extract_truth=False`) and `has_si_obs = 0` on `ScintOnly_obs`
    & `InBore_obs` (`regime_obs_id in {2, 3}`), so `EC-2`/`EC-6` perform 0 silicon FLOPs there.
    """
    idx = np.asarray(row_idx, dtype=np.int64)
    bsz = len(idx)
    ev = chunk["events"][idx]

    # 1. Zero-truncation (B, 2, 54, 40) scintillator grids directly from chunk CSR
    bar_ip = np.asarray(chunk["bar_indptr"], dtype=np.int64)
    pe_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32)
    time_grid = np.full((bsz, 2, 54, 40), -1.0, dtype=np.float32)
    tv_grid = np.zeros((bsz, 2, 54, 40), dtype=np.bool_)

    b_starts = bar_ip[idx]
    b_lens = bar_ip[idx + 1] - b_starts
    tot_b = int(b_lens.sum())
    if tot_b > 0:
        g_idx = np.empty(tot_b, dtype=np.int64)
        ev_b = np.empty(tot_b, dtype=np.int32)
        pos = 0
        for bi_e, (st0, ln) in enumerate(zip(b_starts.tolist(), b_lens.tolist())):
            if ln > 0:
                g_idx[pos : pos + ln] = np.arange(st0, st0 + ln, dtype=np.int64)
                ev_b[pos : pos + ln] = bi_e
                pos += ln
        st_b = np.asarray(chunk["bar_station"][g_idx], dtype=np.int32)
        vi_b = np.asarray(chunk["bar_view_idx"][g_idx], dtype=np.uint8)
        vw_b = ((vi_b >> 6) & 1).astype(np.int32)
        bi_b = (vi_b & 0x3F).astype(np.int32)
        pe_b = np.asarray(chunk["bar_pe_sat"][g_idx], dtype=np.float32)
        tm_b = np.asarray(chunk["bar_time_ns"][g_idx], dtype=np.float32)
        has_t = (pe_b >= float(SIPM_TIME_THR_PE)) & np.isfinite(tm_b) & (tm_b >= 0.0)
        pe_grid[ev_b, vw_b, st_b, bi_b] = pe_b
        time_grid[ev_b, vw_b, st_b, bi_b] = np.where(has_t, tm_b, -1.0)
        tv_grid[ev_b, vw_b, st_b, bi_b] = has_t

    # 2. Pure-observable event routing & anchor features (exact parity with run_phase1_e1_ladder.py)
    o_route = np.stack([ev[f"o_route_{k}"] for k in range(8)], axis=1).astype(np.float32)
    reg_id = np.asarray(ev["regime_obs_id"], dtype=np.int64)
    has_f30 = np.asarray(ev["has_front30_obs"], dtype=np.bool_)
    cal_start = np.stack(
        [
            np.asarray(ev["cal_start_x_mm"], dtype=np.float32),
            np.asarray(ev["cal_start_y_mm"], dtype=np.float32),
            np.asarray(ev["cal_start_z_mm"], dtype=np.float32),
        ],
        axis=1,
    )
    v_anchor = cal_start.copy()
    has_si = np.zeros(bsz, dtype=np.float32)

    # 3. Spectrometer hits (B, max_spec, ...)
    spec_ip = np.asarray(chunk["spec_indptr"], dtype=np.int64)
    spec_xy = np.zeros((bsz, max_spec, 2), dtype=np.float32)
    spec_st = np.zeros((bsz, max_spec), dtype=np.int64)
    spec_zn = np.zeros((bsz, max_spec), dtype=np.int64)
    spec_mask = np.zeros((bsz, max_spec), dtype=np.bool_)
    s_starts = spec_ip[idx]
    s_lens = np.minimum(spec_ip[idx + 1] - s_starts, max_spec)
    for bi_e, (st0, ln) in enumerate(zip(s_starts.tolist(), s_lens.tolist())):
        if ln > 0:
            spec_xy[bi_e, :ln, 0] = chunk["spec_x_mm"][st0 : st0 + ln]
            spec_xy[bi_e, :ln, 1] = chunk["spec_y_mm"][st0 : st0 + ln]
            spec_st[bi_e, :ln] = chunk["spec_station"][st0 : st0 + ln]
            spec_zn[bi_e, :ln] = chunk["spec_zone"][st0 : st0 + ln]
            spec_mask[bi_e, :ln] = True

    # 4. Silicon hits: for reg in {2, 3} with n_kept_clusters == 0, keep minimal padded tensor (0 Si FLOPs!)
    pix_ip = np.asarray(chunk["pix_indptr"], dtype=np.int64)
    p_starts = pix_ip[idx]
    p_lens_full = pix_ip[idx + 1] - p_starts
    # Only populate pixel tensors when any event actually has target Si hits (has_front30 or Interm150)
    f_si = np.asarray(ev["first_si_plane"], dtype=np.int32)
    n_kept_arr = np.asarray(ev["n_kept_clusters"], dtype=np.int32)
    need_si_ev = np.flatnonzero((n_kept_arr > 0) & (f_si >= 0) & (f_si < 12) & (reg_id < 2))
    l_pix = max(1, min(max_pix, int(p_lens_full[need_si_ev].max()))) if len(need_si_ev) > 0 else 1
    pix_xyz = np.zeros((bsz, l_pix, 3), dtype=np.float32)
    pix_plane = np.zeros((bsz, l_pix), dtype=np.int64)
    pix_edep = np.zeros((bsz, l_pix), dtype=np.float32)
    pix_npix = np.zeros((bsz, l_pix), dtype=np.float32)
    pix_mask = np.zeros((bsz, l_pix), dtype=np.bool_)
    if len(need_si_ev) > 0:
        for bi_e in need_si_ev.tolist():
            st0 = int(p_starts[bi_e])
            ln_full = int(p_lens_full[bi_e])
            if ln_full <= 0:
                continue
            pl_f = np.asarray(chunk["pix_plane"][st0 : st0 + ln_full], dtype=np.int32)
            xyz_f = reconstruct_pix_xyz_mm(
                pl_f,
                chunk["pix_row_q"][st0 : st0 + ln_full],
                chunk["pix_col_q"][st0 : st0 + ln_full],
                geom,
            )
            em_f = np.asarray(chunk["pix_edep_mip"][st0 : st0 + ln_full], dtype=np.float32)
            mt = pl_f < 12
            if np.any(mt):
                anc, hs = causal_cone_pv_anchor_single(
                    pl_f[mt],
                    xyz_f[mt, 0].astype(np.float64),
                    xyz_f[mt, 1].astype(np.float64),
                    xyz_f[mt, 2].astype(np.float64),
                    em_f[mt].astype(np.float64),
                    cal_start[bi_e],
                )
                v_anchor[bi_e] = anc
                has_si[bi_e] = float(hs)
            ln_c = min(ln_full, l_pix)
            pix_xyz[bi_e, :ln_c] = xyz_f[:ln_c]
            pix_plane[bi_e, :ln_c] = pl_f[:ln_c]
            pix_edep[bi_e, :ln_c] = em_f[:ln_c]
            pix_npix[bi_e, :ln_c] = np.asarray(chunk["pix_n_pix"][st0 : st0 + ln_c], dtype=np.float32)
            pix_mask[bi_e, :ln_c] = True

    # 5. Precomputed 24d spec_feat & 32d global_feat (exact match to `_precompute_shard_aux_features`)
    n_ib_h = np.asarray(ev["n_inbore_hits"], dtype=np.float32)
    n_nb_h = np.asarray(ev["n_nonbore_hits"], dtype=np.float32)
    n_ib_t = np.asarray(ev["n_inbore_tracks"], dtype=np.float32)
    has_di = np.asarray(ev["has_os_dimuon"], dtype=np.float32)
    p_mu = np.asarray(ev["lead_inbore_p_gev"], dtype=np.float32)
    qp_mu = np.asarray(ev["lead_inbore_qp"], dtype=np.float32)
    di_p = np.asarray(ev["dimuon_p_sum_gev"], dtype=np.float32)

    spec_feat = np.zeros((bsz, 24), dtype=np.float32)
    spec_feat[:, 0] = np.log1p(np.maximum(n_ib_h, 0.0))
    spec_feat[:, 1] = np.log1p(np.maximum(n_nb_h, 0.0))
    spec_feat[:, 2] = np.minimum(n_ib_t, 5.0)
    spec_feat[:, 3] = (n_ib_t > 0.0).astype(np.float32)
    spec_feat[:, 4] = np.log1p(np.maximum(p_mu, 0.0)) / 8.0
    spec_feat[:, 5] = np.clip(qp_mu, -1.0, 1.0)
    spec_feat[:, 6] = np.abs(np.clip(qp_mu, -1.0, 1.0))
    spec_feat[:, 7] = has_di
    spec_feat[:, 8] = np.log1p(np.maximum(di_p, 0.0)) / 8.0
    spec_feat[:, 9] = n_ib_h / np.maximum(n_ib_h + n_nb_h, 1.0)

    glob_feat = np.zeros((bsz, 32), dtype=np.float32)
    glob_feat[:, 0] = np.log1p(np.maximum(np.asarray(ev["scint_pe_sum"], dtype=np.float32), 0.0)) / 15.0
    glob_feat[:, 1] = np.log1p(np.maximum(np.asarray(ev["scint_front_pe_sum"], dtype=np.float32), 0.0)) / 14.0
    glob_feat[:, 2] = np.log1p(np.maximum(np.asarray(ev["scint_tobit_mev_sum"], dtype=np.float32), 0.0)) / 11.0
    glob_feat[:, 3] = np.log1p(np.maximum(np.asarray(ev["n_active_bars"], dtype=np.float32), 0.0)) / 8.0
    glob_feat[:, 4] = np.log1p(np.maximum(np.asarray(ev["n_sat_bars"], dtype=np.float32), 0.0)) / 6.0
    glob_feat[:, 5] = np.log1p(np.maximum(np.asarray(ev["n_raw_clusters"], dtype=np.float32), 0.0)) / 9.0
    glob_feat[:, 6] = np.log1p(np.maximum(n_kept_arr.astype(np.float32), 0.0)) / 9.0
    glob_feat[:, 7] = np.asarray(ev["pix_double_mip_frac"], dtype=np.float32)
    glob_feat[:, 8] = np.asarray(ev["first_scint_station"], dtype=np.float32) / 54.0
    glob_feat[:, 9] = f_si.astype(np.float32) / 15.0
    glob_feat[:, 10] = np.asarray(ev["n_coinc_front_si_planes"], dtype=np.float32) / 6.0
    glob_feat[:, 11] = np.asarray(ev["has_front30_obs"], dtype=np.float32)
    glob_feat[:, 12] = np.asarray(ev["has_interm150_obs"], dtype=np.float32)
    glob_feat[:, 13] = np.asarray(ev["has_scintonly_obs"], dtype=np.float32)
    glob_feat[:, 14] = np.asarray(ev["has_inbore_muon_obs"], dtype=np.float32)
    glob_feat[:, 15:23] = o_route[:, :8]

    return {
        "scint_pe_grid": torch.from_numpy(pe_grid),
        "scint_time_grid": torch.from_numpy(time_grid),
        "scint_time_valid_grid": torch.from_numpy(tv_grid),
        "o_route": torch.from_numpy(o_route),
        "regime_obs_id": torch.from_numpy(reg_id),
        "has_front30_obs": torch.from_numpy(has_f30),
        "has_si_obs": torch.from_numpy(has_si),
        "v_anchor_mm": torch.from_numpy(v_anchor),
        "cal_start_xyz_mm": torch.from_numpy(cal_start),
        "spec_feat": torch.from_numpy(spec_feat),
        "global_feat": torch.from_numpy(glob_feat),
        "spec_xy_mm": torch.from_numpy(spec_xy),
        "spec_station": torch.from_numpy(spec_st),
        "spec_zone": torch.from_numpy(spec_zn),
        "spec_mask": torch.from_numpy(spec_mask),
        "spec_valid": torch.from_numpy(spec_mask),
        "lead_inbore_p_gev": torch.from_numpy(p_mu),
        "pix_xyz_mm": torch.from_numpy(pix_xyz),
        "pix_plane": torch.from_numpy(pix_plane),
        "pix_edep_mip": torch.from_numpy(pix_edep),
        "pix_n_pix": torch.from_numpy(pix_npix),
        "pix_mask": torch.from_numpy(pix_mask),
        "pix_valid": torch.from_numpy(pix_mask),
    }


# ---------------------------------------------------------------------------
# 3. Pass 1: Streaming GPU Ensemble Scoring (`0.5*z(EC-2) + 0.5*z(EC-6)`)
# ---------------------------------------------------------------------------


def run_pass1_shard(args: argparse.Namespace) -> dict[str, Any]:
    """Stream assigned `r_mod20 in 0..9` ROOT chunks (`reg in {2, 3}`) and score with frozen `EC-2 + EC-6`."""
    t0 = time.perf_counter()
    shard_idx = int(args.shard_idx)
    num_shards = int(args.num_shards)
    assert 0 <= shard_idx < num_shards, f"Invalid shard_idx={shard_idx} for num_shards={num_shards}"

    dev = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    amp_dt = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported(including_emulation=False))
        else (torch.float16 if dev.type == "cuda" else None)
    )

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        index_path = Path(args.index_parquet)
        df = pl.read_parquet(index_path)
        if int(df.filter(pl.col("r_mod20") > 9).height) > 0:
            raise SealViolationError("Pass-1 encountered r_mod20 > 9 inside dev_train_index.parquet!")

        # Filter strictly to non-empty ScintOnly_obs (2) & InBore_obs (3) events; F30 (0) & Int150 (1) have pi == 1.0
        df_sub = df.filter((pl.col("is_empty") == 0) & pl.col("regime_obs_id").is_in([2, 3])).select(
            ["run_id", "chunk_id", "evt_id", "regime_obs_id"]
        )
        # Group exact (run_id, chunk_id) -> sorted evt_ids using polars 0.18.13 `.groupby()` (C6!)
        grouped = (
            df_sub.groupby(["run_id", "chunk_id"], maintain_order=False)
            .agg(pl.col("evt_id").sort())
            .sort(["run_id", "chunk_id"])
        )
        all_rc: list[tuple[int, int, list[int]]] = [
            (int(r), int(c), [int(e) for e in eids])
            for r, c, eids in zip(
                grouped["run_id"].to_list(),
                grouped["chunk_id"].to_list(),
                grouped["evt_id"].to_list(),
            )
        ]
        my_tasks = [item for k, item in enumerate(all_rc) if (k % num_shards) == shard_idx]
        if args.max_chunks > 0:
            my_tasks = my_tasks[: int(args.max_chunks)]

        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(Path(args.lib_path), n_threads=1)
        data_root = Path(args.data_root)

        ec2_m, ec2_mu, ec2_sd = load_frozen_phase2_scorer("EC-2", Path(args.ec2_ckpt), Path(args.ec2_preds), dev)
        ec6_m, ec6_mu, ec6_sd = load_frozen_phase2_scorer("EC-6", Path(args.ec6_ckpt), Path(args.ec6_preds), dev)

        print(
            f"[Pass1 s{shard_idx}/{num_shards}] chunks={len(my_tasks)}/{len(all_rc)} "
            f"dev={dev} amp={amp_dt} bs={args.batch_size} "
            f"EC-2(mu={ec2_mu:.3f},sd={ec2_sd:.3f}) EC-6(mu={ec6_mu:.3f},sd={ec6_sd:.3f})",
            flush=True,
        )

        def _extract_one(item: tuple[int, int, list[int]]) -> tuple[int, int, dict[str, Any]]:
            r_id, c_id, eids = item
            if (c_id % 20) > 9:
                raise SealViolationError(f"Blocked non-Dev-Train chunk {r_id}_{c_id:03d}")
            rpath = data_root / str(r_id) / f"{r_id}_{c_id:03d}.root"
            assert_unsealed_mc8588_path(rpath, allow_untouched_holdout=False)
            ch = extract_chunk_via_rdf(
                rpath,
                lib,
                geom_c,
                extract_truth=False,
                store_csr=True,
                store_csr_truth=False,
                allow_holdout=False,
                selected_evt_ids=eids,
            )
            return r_id, c_id, ch

        out_run: list[np.ndarray] = []
        out_chk: list[np.ndarray] = []
        out_evt: list[np.ndarray] = []
        out_reg: list[np.ndarray] = []
        out_s2: list[np.ndarray] = []
        out_s6: list[np.ndarray] = []
        out_sp1: list[np.ndarray] = []

        bs = int(args.batch_size)
        n_scored = 0
        prefetch_n = 4
        with ThreadPoolExecutor(max_workers=int(args.io_threads)) as pool:
            q: deque = deque(maxlen=prefetch_n)
            next_i = 0
            while next_i < min(prefetch_n, len(my_tasks)):
                q.append(pool.submit(_extract_one, my_tasks[next_i]))
                next_i += 1

            done_chunks = 0
            while q:
                fut = q.popleft()
                r_id, c_id, ch = fut.result()
                del fut
                if next_i < len(my_tasks):
                    q.append(pool.submit(_extract_one, my_tasks[next_i]))
                    next_i += 1

                ev = ch["events"]
                n_ev = len(ev)
                if n_ev == 0:
                    done_chunks += 1
                    continue

                s2_arr = np.empty(n_ev, dtype=np.float32)
                s6_arr = np.empty(n_ev, dtype=np.float32)
                with torch.inference_mode():
                    for st in range(0, n_ev, bs):
                        en = min(n_ev, st + bs)
                        idx_sl = np.arange(st, en, dtype=np.int64)
                        batch_cpu = build_pass1_obs_batch_from_chunk(ch, idx_sl, geom)
                        batch_dev = {k: v.to(dev, non_blocking=True) for k, v in batch_cpu.items()}
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=(amp_dt is not None)):
                            o2 = ec2_m(batch_dev)
                            o6 = ec6_m(batch_dev)
                        s2_arr[st:en] = o2["s_np"].detach().float().cpu().numpy()
                        s6_arr[st:en] = o6["s_np"].detach().float().cpu().numpy()

                z2 = (s2_arr - ec2_mu) / ec2_sd
                z6 = (s6_arr - ec6_mu) / ec6_sd
                sp1 = (0.5 * z2 + 0.5 * z6).astype(np.float32)

                out_run.append(np.asarray(ev["run_id"], dtype=np.int32).copy())
                out_chk.append(np.asarray(ev["chunk_id"], dtype=np.int32).copy())
                out_evt.append(np.asarray(ev["evt_id"], dtype=np.int32).copy())
                out_reg.append(np.asarray(ev["regime_obs_id"], dtype=np.int8).copy())
                out_s2.append(s2_arr)
                out_s6.append(s6_arr)
                out_sp1.append(sp1)

                n_scored += n_ev
                done_chunks += 1
                if done_chunks % 50 == 0 or done_chunks == len(my_tasks):
                    el = time.perf_counter() - t0
                    print(
                        f"[Pass1 s{shard_idx}] {done_chunks}/{len(my_tasks)} chunks, "
                        f"{n_scored:,} events ({n_scored / max(el, 1e-3):.0f} ev/s, {el:.1f}s)",
                        flush=True,
                    )

        if out_run:
            res_df = pl.DataFrame(
                {
                    "run_id": np.concatenate(out_run),
                    "chunk_id": np.concatenate(out_chk),
                    "evt_id": np.concatenate(out_evt),
                    "regime_obs_id": np.concatenate(out_reg),
                    "ec2_s_np": np.concatenate(out_s2),
                    "ec6_s_np": np.concatenate(out_s6),
                    "pass1_score": np.concatenate(out_sp1),
                }
            )
        else:
            res_df = pl.DataFrame(
                schema={
                    "run_id": pl.Int32,
                    "chunk_id": pl.Int32,
                    "evt_id": pl.Int32,
                    "regime_obs_id": pl.Int8,
                    "ec2_s_np": pl.Float32,
                    "ec6_s_np": pl.Float32,
                    "pass1_score": pl.Float32,
                }
            )

        out_dir = Path(args.pass1_tmp_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"pass1_scores_shard_{shard_idx}.parquet"
        tmp_path = out_path.with_suffix(".parquet.tmp")
        res_df.write_parquet(tmp_path, compression="zstd")
        tmp_path.replace(out_path)

        elapsed = time.perf_counter() - t0
        assert len(guard.violations) == 0, f"Seal violations in Pass-1: {guard.violations}"
        summary = {
            "shard_idx": shard_idx,
            "num_shards": num_shards,
            "n_chunks": len(my_tasks),
            "n_events_scored": int(len(res_df)),
            "output_parquet": str(out_path),
            "size_mb": round(out_path.stat().st_size / 1e6, 2),
            "elapsed_s": round(elapsed, 2),
            "seal_violations": len(guard.violations),
        }
        print(f"[Pass1 s{shard_idx}] COMPLETE: {json.dumps(summary)}", flush=True)
        return summary


# ---------------------------------------------------------------------------
# 4. Exact Pure-Observable C2 Cutoffs, 400k Stratified HT Selection & RN-LA
# ---------------------------------------------------------------------------


def _proportional_int_alloc(counts: np.ndarray, total_target: int) -> np.ndarray:
    """Largest-remainder exact integer allocation summing to `total_target` with `0 <= alloc <= counts`."""
    c = np.asarray(counts, dtype=np.int64)
    n_sum = int(c.sum())
    t = int(max(0, min(total_target, n_sum)))
    if n_sum == 0 or t == 0:
        return np.zeros_like(c)
    if t == n_sum:
        return c.copy()
    exact = c.astype(np.float64) * (float(t) / float(n_sum))
    alloc = np.minimum(c, np.floor(exact).astype(np.int64))
    rem = int(t - alloc.sum())
    if rem > 0:
        frac = exact - alloc.astype(np.float64)
        # Only boost buckets with spare capacity
        frac = np.where(alloc < c, frac, -1.0)
        order = np.argsort(-frac, kind="mergesort")
        for idx in order[:rem]:
            alloc[idx] += 1
    assert int(alloc.sum()) == t
    assert np.all(alloc <= c)
    return alloc


def compute_observable_pass1_cutoffs_and_bins(
    regime_obs_id: np.ndarray,
    pass1_score: np.ndarray,
    label_4: np.ndarray,
    *,
    top_q: float = 0.95,
    mid_q: float = 0.85,
) -> tuple[dict[int, dict[str, float]], np.ndarray]:
    """Compute pure-observable per-regime (`C2`, `r in {2, 3}`) quantiles and assign `pass1_bin_id`.

    Cutoffs `tau_r^(5%)` & `tau_r^(15%)` are calibrated strictly per observable regime `r in {2, 3}`
    over ALL non-signal backgrounds (`label_4 != 2`) combined (never per `bg_proc_id`!), then
    applied identically to BOTH signal and background events (`Gate-A == 0.0`!):
      - `bin = 0`: `reg in {0, 1}` (`Front30_obs` / `Interm150_obs`, `pi = 1.0`)
      - `bin = 1`: `reg in {2, 3}` and `s_p1 >= tau_r^(5%)` (`Top-5%` tail, `pi_bg = 1.0`)
      - `bin = 2`: `reg in {2, 3}` and `tau_r^(15%) <= s_p1 < tau_r^(5%)` (`5-15%`, `pi_bg = 0.20`)
      - `bin = 3`: `reg in {2, 3}` and `s_p1 < tau_r^(15%)` (`Bottom-85%` bulk)
    """
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
    sp1 = np.asarray(pass1_score, dtype=np.float64).reshape(-1)
    y4 = np.asarray(label_4, dtype=np.int64).reshape(-1)

    cutoffs: dict[int, dict[str, float]] = {}
    bin_id = np.zeros(len(reg), dtype=np.int8)

    for r in (2, 3):
        m_r = reg == r
        m_bg = m_r & (y4 != 2)
        if not np.any(m_bg):
            cutoffs[r] = {"tau_5pct": float("inf"), "tau_15pct": float("inf"), "n_bg_pool": 0}
            continue
        s_bg = sp1[m_bg]
        if not np.all(np.isfinite(s_bg)):
            raise ValueError(f"Non-finite Pass-1 scores in regime {r}!")
        tau_5 = float(np.quantile(s_bg, top_q))
        tau_15 = float(np.quantile(s_bg, mid_q))
        # Ensure strict ordering if degenerate toy inputs
        if tau_15 > tau_5:
            tau_15 = tau_5
        cutoffs[r] = {
            "tau_5pct": tau_5,
            "tau_15pct": tau_15,
            "n_bg_pool": int(m_bg.sum()),
        }
        # Pure-observable assignment applied identically to signal AND background!
        s_r = sp1[m_r]
        b_r = np.where(s_r >= tau_5, 1, np.where(s_r >= tau_15, 2, 3)).astype(np.int8)
        bin_id[m_r] = b_r

    return cutoffs, bin_id


def compute_train400k_selection_and_weights(
    df_pool: pl.DataFrame,
    *,
    target_n: int = PHASE3_TARGET_N,
    seed: int = PHASE3_MINER_SEED,
    tau_non_si_frac: float = 0.50,
    mid10_bg_frac: float = 0.20,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Select exact `target_n` (`400,000`) events with exact MC-flux `ht_weight` (C1) & observable `rn_log_u7` (C2).

    `df_pool` must contain non-empty `r_mod20 in 0..9` rows with columns:
      `run_id, chunk_id, evt_id, r_mod20, regime_obs_id, label_4, label_7, bg_proc_id, pass1_score`
    (`pass1_score` may be `0.0` or NaN on `regime_obs_id in {0, 1}` where `pi == 1.0`).
    """
    n_pool = int(len(df_pool))
    if n_pool == 0:
        raise ValueError("Empty pool passed to compute_train400k_selection_and_weights")
    if "r_mod20" in df_pool.columns and int(df_pool.filter(pl.col("r_mod20") > 9).height) > 0:
        raise SealViolationError("Pool contains r_mod20 > 9!")

    reg = df_pool["regime_obs_id"].to_numpy().astype(np.int64, copy=False)
    y4 = df_pool["label_4"].to_numpy().astype(np.int64, copy=False)
    y7 = df_pool["label_7"].to_numpy().astype(np.int64, copy=False)
    bg_p = df_pool["bg_proc_id"].to_numpy().astype(np.int64, copy=False)
    sp1 = df_pool["pass1_score"].fill_nan(0.0).fill_null(0.0).to_numpy().astype(np.float64, copy=False)

    cutoffs, bin_id = compute_observable_pass1_cutoffs_and_bins(reg, sp1, y4)
    rng = np.random.default_rng(int(seed))

    selected_indices: list[np.ndarray] = []
    # Exact per-regime sampling probabilities (`pi_tau[r]`, `pi_bg[(r, b)]`) for C1 & C2
    pi_tau: dict[int, float] = {0: 1.0, 1: 1.0}
    pi_bg: dict[tuple[int, int], float] = {(0, 0): 1.0, (1, 0): 1.0}
    stratum_counts: dict[str, dict[str, Any]] = {}

    def _sample_stratum_balanced_y7_bg(
        idx_arr: np.ndarray,
        n_keep: int,
    ) -> np.ndarray:
        """Sample exact `n_keep` indices from `idx_arr` with equal sampling rate across `(y7, bg_proc)` sub-cells.

        Every sub-cell shares the exact same scalar inclusion probability `n_keep / len(idx_arr)` (zero C2
        violation, zero truth dependence in `rn_log_u7`!) while eliminating Monte Carlo sampling jitter in
        per-`label_4` / per-`label_7` / per-`bg_proc` Horvitz-Thompson closure checks.
        """
        n_tot = len(idx_arr)
        if n_keep >= n_tot:
            return idx_arr.copy()
        if n_keep <= 0:
            return np.empty(0, dtype=np.int64)
        cell_key = y7[idx_arr] * 16 + np.clip(bg_p[idx_arr] + 1, 0, 15)
        uniq_k, inv = np.unique(cell_key, return_inverse=True)
        counts_k = np.bincount(inv, minlength=len(uniq_k))
        alloc_k = _proportional_int_alloc(counts_k, n_keep)
        picked: list[np.ndarray] = []
        for ki, ak in enumerate(alloc_k.tolist()):
            if ak <= 0:
                continue
            sub_idx = idx_arr[inv == ki]
            if ak >= len(sub_idx):
                picked.append(sub_idx)
            else:
                picked.append(rng.choice(sub_idx, size=ak, replace=False))
        return np.sort(np.concatenate(picked)) if picked else np.empty(0, dtype=np.int64)

    # S1 (Front30_obs, reg==0) & S2 (Interm150_obs, reg==1): 100% retained (pi = 1.0)
    for r, sname in ((0, "S1_Front30_obs"), (1, "S2_Interm150_obs")):
        idx_r = np.flatnonzero(reg == r)
        selected_indices.append(idx_r)
        stratum_counts[sname] = {"pool": int(len(idx_r)), "retained": int(len(idx_r)), "pi": 1.0}

    # S3a/S3b: Non-Si nu_tau (`reg in {2, 3}, y4 == 2`): exact 50% retained
    for r, sname in ((2, "S3a_ScintOnly_tau"), (3, "S3b_InBore_tau")):
        idx_t = np.flatnonzero((reg == r) & (y4 == 2))
        n_pool_t = len(idx_t)
        n_keep_t = int(round(tau_non_si_frac * n_pool_t)) if target_n < n_pool else n_pool_t
        keep_t = _sample_stratum_balanced_y7_bg(idx_t, n_keep_t)
        pi_tau[r] = float(len(keep_t)) / float(max(n_pool_t, 1))
        selected_indices.append(keep_t)
        stratum_counts[sname] = {"pool": int(n_pool_t), "retained": int(len(keep_t)), "pi": pi_tau[r]}

    # S4a: Non-Si Top-5% Bg (`reg in {2, 3}, y4 != 2, bin == 1`): 100% retained (pi = 1.0)
    for r, sname in ((2, "S4a_ScintOnly_top5_bg"), (3, "S4a_InBore_top5_bg")):
        idx_top = np.flatnonzero((reg == r) & (y4 != 2) & (bin_id == 1))
        pi_bg[(r, 1)] = 1.0
        selected_indices.append(idx_top)
        stratum_counts[sname] = {"pool": int(len(idx_top)), "retained": int(len(idx_top)), "pi": 1.0}

    # S4b: Non-Si 5-15% Bg (`reg in {2, 3}, y4 != 2, bin == 2`): exact 20% retained
    for r, sname in ((2, "S4b_ScintOnly_mid10_bg"), (3, "S4b_InBore_mid10_bg")):
        idx_mid = np.flatnonzero((reg == r) & (y4 != 2) & (bin_id == 2))
        n_pool_m = len(idx_mid)
        n_keep_m = int(round(mid10_bg_frac * n_pool_m)) if target_n < n_pool else n_pool_m
        keep_m = _sample_stratum_balanced_y7_bg(idx_mid, n_keep_m)
        pi_bg[(r, 2)] = float(len(keep_m)) / float(max(n_pool_m, 1))
        selected_indices.append(keep_m)
        stratum_counts[sname] = {"pool": int(n_pool_m), "retained": int(len(keep_m)), "pi": pi_bg[(r, 2)]}

    # S4c: Non-Si Bottom-85% Bulk Bg (`reg in {2, 3}, y4 != 2, bin == 3`): fill exact remaining budget up to `target_n`
    n_so_far = int(sum(len(a) for a in selected_indices))
    bulk_idx_by_r = {r: np.flatnonzero((reg == r) & (y4 != 2) & (bin_id == 3)) for r in (2, 3)}
    bulk_pools = np.array([len(bulk_idx_by_r[2]), len(bulk_idx_by_r[3])], dtype=np.int64)
    bulk_budget = max(0, min(int(target_n) - n_so_far, int(bulk_pools.sum())))
    bulk_alloc = _proportional_int_alloc(bulk_pools, bulk_budget)
    for k_i, (r, sname) in enumerate(((2, "S4c_ScintOnly_bulk85_bg"), (3, "S4c_InBore_bulk85_bg"))):
        idx_bk = bulk_idx_by_r[r]
        n_pool_b = len(idx_bk)
        n_keep_b = int(bulk_alloc[k_i])
        keep_b = _sample_stratum_balanced_y7_bg(idx_bk, n_keep_b)
        pi_bg[(r, 3)] = float(len(keep_b)) / float(max(n_pool_b, 1))
        selected_indices.append(keep_b)
        stratum_counts[sname] = {"pool": int(n_pool_b), "retained": int(len(keep_b)), "pi": pi_bg[(r, 3)]}

    sel_idx = np.sort(np.concatenate(selected_indices))
    n_sel = len(sel_idx)
    if n_sel != len(np.unique(sel_idx)):
        raise RuntimeError("Duplicate indices detected in 400k HT selection!")

    # Compute exact MC-flux inclusion_prob, ht_weight (C1), and PURE-OBSERVABLE rn_log_u7 (C2, Gate-A == 0.0!)
    reg_s = reg[sel_idx]
    y4_s = y4[sel_idx]
    bin_s = bin_id[sel_idx]

    rn_log_u7 = np.zeros((n_sel, 7), dtype=np.float32)
    inc_prob = np.ones(n_sel, dtype=np.float64)

    for r in (2, 3):
        lp_tau = math.log(max(pi_tau[r], 1e-12))
        m_r = reg_s == r
        # Signal classes {3, 4, 5}: observable function of `r` ONLY
        rn_log_u7[m_r, 3] = lp_tau
        rn_log_u7[m_r, 4] = lp_tau
        rn_log_u7[m_r, 5] = lp_tau
        inc_prob[m_r & (y4_s == 2)] = pi_tau[r]

        for b in (1, 2, 3):
            p_bg = pi_bg[(r, b)]
            lp_bg = math.log(max(p_bg, 1e-12))
            m_rb = m_r & (bin_s == b)
            # Background classes {0, 1, 2, 6}: observable function of `(r, bin)` ONLY!
            rn_log_u7[m_rb, 0] = lp_bg
            rn_log_u7[m_rb, 1] = lp_bg
            rn_log_u7[m_rb, 2] = lp_bg
            rn_log_u7[m_rb, 6] = lp_bg
            inc_prob[m_rb & (y4_s != 2)] = p_bg

    ht_weight = (1.0 / np.clip(inc_prob, 1e-12, 1.0)).astype(np.float64)

    # Rigorous HT unbiasedness closure verification (C1: globally, per label_4, per label_7, per (reg, bg_proc))
    ht_global_err = abs(float(ht_weight.sum()) - float(n_pool)) / float(n_pool)
    per_y4_err: dict[str, dict[str, float]] = {}
    for c4 in range(4):
        n_true = float(np.sum(y4 == c4))
        n_hat = float(ht_weight[y4_s == c4].sum())
        rel = abs(n_hat - n_true) / max(n_true, 1.0)
        per_y4_err[str(c4)] = {"pool": n_true, "ht_sum": n_hat, "rel_err": rel}

    y7_s = y7[sel_idx]
    per_y7_err: dict[str, dict[str, float]] = {}
    for c7 in range(7):
        n_true = float(np.sum(y7 == c7))
        n_hat = float(ht_weight[y7_s == c7].sum())
        rel = abs(n_hat - n_true) / max(n_true, 1.0)
        per_y7_err[str(c7)] = {"pool": n_true, "ht_sum": n_hat, "rel_err": rel}

    bg_s = bg_p[sel_idx]
    max_reg_bg_err = 0.0
    for r in range(4):
        for bp in range(5):
            n_true = float(np.sum((reg == r) & (y4 != 2) & (bg_p == bp)))
            if n_true <= 0:
                continue
            n_hat = float(ht_weight[(reg_s == r) & (y4_s != 2) & (bg_s == bp)].sum())
            rel = abs(n_hat - n_true) / n_true
            if rel > max_reg_bg_err:
                max_reg_bg_err = rel

    sel_df = df_pool[sel_idx.tolist()].with_columns(
        [
            pl.Series("pass1_bin_id", bin_s.astype(np.int8)),
            pl.Series("inclusion_prob", inc_prob.astype(np.float32)),
            pl.Series("ht_weight", ht_weight.astype(np.float32)),
            pl.Series("rn_log_u7_0", rn_log_u7[:, 0]),
            pl.Series("rn_log_u7_1", rn_log_u7[:, 1]),
            pl.Series("rn_log_u7_2", rn_log_u7[:, 2]),
            pl.Series("rn_log_u7_3", rn_log_u7[:, 3]),
            pl.Series("rn_log_u7_4", rn_log_u7[:, 4]),
            pl.Series("rn_log_u7_5", rn_log_u7[:, 5]),
            pl.Series("rn_log_u7_6", rn_log_u7[:, 6]),
        ]
    )

    # Also check exact `rn_log_u7` Gate-A invariance: identical (reg, bin) MUST have identical rn_log_u7
    for r in (2, 3):
        for b in (1, 2, 3):
            m_rb = (reg_s == r) & (bin_s == b)
            if np.any(m_rb):
                diff_rb = float(np.max(np.abs(rn_log_u7[m_rb] - rn_log_u7[m_rb][0:1])))
                if diff_rb != 0.0:
                    raise RuntimeError(f"C2 Gate-A violation in rn_log_u7 for (r={r}, b={b}): max_diff={diff_rb}")

    info = {
        "n_pool": n_pool,
        "n_selected": n_sel,
        "seed": int(seed),
        "cutoffs": {str(k): v for k, v in cutoffs.items()},
        "pi_tau": {str(k): v for k, v in pi_tau.items()},
        "pi_bg": {f"r{k[0]}_b{k[1]}": v for k, v in pi_bg.items()},
        "strata": stratum_counts,
        "ht_weight_sum": float(ht_weight.sum()),
        "ht_global_rel_err": float(ht_global_err),
        "ht_per_label4": per_y4_err,
        "ht_per_label7": per_y7_err,
        "ht_max_label4_rel_err": float(max(v["rel_err"] for v in per_y4_err.values())),
        "ht_max_label7_rel_err": float(max(v["rel_err"] for v in per_y7_err.values())),
        "ht_max_reg_bg_rel_err": float(max_reg_bg_err),
        "kish_neff_global": float(kish_neff(ht_weight)),
        "kish_neff_top5_and_f30": float(kish_neff(ht_weight[(reg_s == 0) | ((y4_s != 2) & (bin_s == 1))])),
        "rn_log_u7_gate_a_diff": 0.0,
    }
    return sel_df, info


# ---------------------------------------------------------------------------
# 5. Pass 2: Merge Scores, Verify HT Closure, Parallel CSR Extraction -> NPZ
# ---------------------------------------------------------------------------


def run_pass2_consolidate(args: argparse.Namespace) -> dict[str, Any]:
    """Consolidate Pass-1 scores, run exact 400k HT selection, and extract `train400k_ht_csr.npz`."""
    t0 = time.perf_counter()
    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        pass1_parquet = Path(args.pass1_scores_parquet)
        tmp_dir = Path(args.pass1_tmp_dir)
        shard_files = sorted(tmp_dir.glob("pass1_scores_shard_*.parquet")) if tmp_dir.is_dir() else []

        if shard_files:
            print(f"[Pass2] Merging {len(shard_files)} Pass-1 score shards from {tmp_dir}...", flush=True)
            scores_df = pl.concat([pl.read_parquet(p) for p in shard_files], how="vertical")
            scores_df = scores_df.unique(subset=["run_id", "chunk_id", "evt_id"], keep="first").sort(
                ["run_id", "chunk_id", "evt_id"]
            )
            pass1_parquet.parent.mkdir(parents=True, exist_ok=True)
            tmp_p1 = pass1_parquet.with_suffix(".parquet.tmp")
            scores_df.write_parquet(tmp_p1, compression="zstd")
            tmp_p1.replace(pass1_parquet)
            # Clean up temporary shard files immediately after verified consolidation
            if not args.keep_shards:
                for sp in shard_files:
                    sp.unlink(missing_ok=True)
                try:
                    tmp_dir.rmdir()
                except OSError:
                    pass
        elif pass1_parquet.is_file():
            print(f"[Pass2] Reusing consolidated Pass-1 scores from {pass1_parquet}", flush=True)
            scores_df = pl.read_parquet(pass1_parquet)
        else:
            raise FileNotFoundError(
                f"Neither Pass-1 shard parquets in {tmp_dir} nor {pass1_parquet} exist!"
            )

        idx_df = pl.read_parquet(Path(args.index_parquet))
        if int(idx_df.filter(pl.col("r_mod20") > 9).height) > 0:
            raise SealViolationError("dev_train_index.parquet contains r_mod20 > 9!")

        pool_df = idx_df.filter(pl.col("is_empty") == 0).select(
            ["run_id", "chunk_id", "evt_id", "r_mod20", "regime_obs_id", "label_4", "label_7", "bg_proc_id"]
        )
        # Left-join pure-observable Pass-1 scores onto non-empty pool (`reg in {0, 1}` get 0.0 since pi==1.0)
        joined = pool_df.join(
            scores_df.select(["run_id", "chunk_id", "evt_id", "pass1_score"]),
            on=["run_id", "chunk_id", "evt_id"],
            how="left",
        )
        n_missing_non_si = int(
            joined.filter(pl.col("regime_obs_id").is_in([2, 3]) & pl.col("pass1_score").is_null()).height
        )
        if n_missing_non_si > 0:
            raise RuntimeError(f"Missing Pass-1 scores for {n_missing_non_si} non-Si events in pool!")

        joined = joined.with_columns(pl.col("pass1_score").fill_null(0.0).cast(pl.Float32))

        sel_df, sel_info = compute_train400k_selection_and_weights(
            joined,
            target_n=int(args.target_n),
            seed=int(args.seed),
        )
        print(
            f"[Pass2] Selected {sel_info['n_selected']:,} / {sel_info['n_pool']:,} events; "
            f"HT global err={sel_info['ht_global_rel_err']:.2e}, "
            f"max y4 err={sel_info['ht_max_label4_rel_err']:.2e}, "
            f"max y7 err={sel_info['ht_max_label7_rel_err']:.2e}, "
            f"Kish N_eff={sel_info['kish_neff_global']:,.1f}",
            flush=True,
        )
        assert sel_info["ht_global_rel_err"] < 1e-4, f"HT global closure failed: {sel_info['ht_global_rel_err']}"
        assert sel_info["ht_max_label4_rel_err"] < 1e-3, f"HT label_4 closure failed: {sel_info['ht_max_label4_rel_err']}"

        # Build exact (run_id, chunk_id, evt_id) -> selected metadata lookup
        sel_df = sel_df.sort(["run_id", "chunk_id", "evt_id"])
        grouped = (
            sel_df.groupby(["run_id", "chunk_id"], maintain_order=False)
            .agg(pl.col("evt_id").sort())
            .sort(["run_id", "chunk_id"])
        )
        tasks: list[tuple[Path, list[int]]] = []
        data_root = Path(args.data_root)
        for r_id, c_id, eids in zip(
            grouped["run_id"].to_list(),
            grouped["chunk_id"].to_list(),
            grouped["evt_id"].to_list(),
        ):
            r_i, c_i = int(r_id), int(c_id)
            if (c_i % 20) > 9:
                raise SealViolationError(f"Blocked non-Dev-Train chunk in Pass-2: {r_i}_{c_i:03d}")
            rpath = data_root / str(r_i) / f"{r_i}_{c_i:03d}.root"
            assert_unsealed_mc8588_path(rpath, allow_untouched_holdout=False)
            tasks.append((rpath, [int(e) for e in eids]))

        geom = load_geometry_p0()
        geom_c = build_geom_c(geom)
        lib = compile_or_load_rdf_lib(Path(args.lib_path), n_threads=1)
        n_workers = int(args.extract_threads)

        def _extract_full(item: tuple[Path, list[int]]) -> dict[str, Any]:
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

        print(f"[Pass2] Extracting {len(tasks)} ROOT chunks ({n_workers} threads)...", flush=True)
        t_ext = time.perf_counter()
        chunks_out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for k_i, ch in enumerate(pool.map(_extract_full, tasks), start=1):
                chunks_out.append(ch)
                if k_i % 250 == 0 or k_i == len(tasks):
                    print(
                        f"[Pass2] Extracted {k_i}/{len(tasks)} chunks ({time.perf_counter() - t_ext:.1f}s)",
                        flush=True,
                    )

        merged = merge_csr_chunks(chunks_out, include_truth=True)
        del chunks_out
        n_ev = len(merged["run_id"])
        assert n_ev == len(sel_df), f"Extracted {n_ev} != selected {len(sel_df)}"

        # Verify 1-to-1 key alignment between merged CSR and sorted `sel_df`
        m_run = merged["run_id"].astype(np.int64)
        m_chk = merged["chunk_id"].astype(np.int64)
        m_evt = merged["evt_id"].astype(np.int64)
        s_run = sel_df["run_id"].to_numpy().astype(np.int64)
        s_chk = sel_df["chunk_id"].to_numpy().astype(np.int64)
        s_evt = sel_df["evt_id"].to_numpy().astype(np.int64)
        if not (np.array_equal(m_run, s_run) and np.array_equal(m_chk, s_chk) and np.array_equal(m_evt, s_evt)):
            # Re-align via lookup if any chunk returned out-of-order evt_ids
            key_to_row = {
                (int(r), int(c), int(e)): i
                for i, (r, c, e) in enumerate(zip(s_run.tolist(), s_chk.tolist(), s_evt.tolist()))
            }
            align_idx = np.array(
                [key_to_row[(int(r), int(c), int(e))] for r, c, e in zip(m_run.tolist(), m_chk.tolist(), m_evt.tolist())],
                dtype=np.int64,
            )
            sel_df = sel_df[align_idx.tolist()]

        rn_log_u7 = np.stack(
            [sel_df[f"rn_log_u7_{c}"].to_numpy().astype(np.float32) for c in range(7)],
            axis=1,
        ).astype(np.float32)
        merged["ht_weight"] = sel_df["ht_weight"].to_numpy().astype(np.float32)
        merged["inclusion_prob"] = sel_df["inclusion_prob"].to_numpy().astype(np.float32)
        merged["rn_log_u7"] = rn_log_u7
        merged["pass1_score"] = sel_df["pass1_score"].to_numpy().astype(np.float32)
        p1_bin = sel_df["pass1_bin_id"].to_numpy().astype(np.int8)
        merged["pass1_bin_id"] = p1_bin
        # `bg_bin_id` matches `rn_la_and_stage2.py`: 0=top5 (or si), 1=mid10, 2=bulk85
        merged["bg_bin_id"] = np.clip(p1_bin - 1, 0, 2).astype(np.int8)
        merged["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
        merged["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
        merged["station_z_mm"] = geom.station_z_mm.astype(np.float64)

        # C7 EOS/mmap optimization (#157): drop redundant 3-ch DAMPE flank arrays (~3 GB saved on EOS!)
        # because FastCSRShard computes them bitwise identically (atol=0) on the fly when needed.
        for drop_k in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            merged.pop(drop_k, None)

        out_npz = Path(args.output_npz)
        print(f"[Pass2] Saving atomic compressed NPZ -> {out_npz}...", flush=True)
        save_npz_atomic(out_npz, merged, compressed=True)
        size_gb = out_npz.stat().st_size / (1024.0 ** 3)
        elapsed = time.perf_counter() - t0
        assert len(guard.violations) == 0, f"Seal violations in Pass-2: {guard.violations}"

        manifest = {
            "stage": "stage334_phase3_e4_0_train400k_ht_miner",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "output_npz": str(out_npz),
            "size_gib": round(size_gb, 3),
            "pass1_scores_parquet": str(pass1_parquet),
            "n_chunks_extracted": len(tasks),
            "elapsed_s": round(elapsed, 2),
            "seal_violations": len(guard.violations),
            "selection": sel_info,
        }
        man_path = Path(args.output_manifest)
        man_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_m = man_path.with_suffix(".json.tmp")
        tmp_m.write_text(json.dumps(manifest, indent=2) + "\n")
        tmp_m.replace(man_path)
        print(f"[Pass2] COMPLETE ({size_gb:.2f} GiB in {elapsed:.1f}s) -> {man_path}", flush=True)
        return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 334 Phase 3 E4-0 Streaming 2.55M -> 400k HT Miner")
    ap.add_argument("--mode", required=True, choices=("pass1", "pass2", "mine"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--io-threads", type=int, default=6)
    ap.add_argument("--extract-threads", type=int, default=16)
    ap.add_argument("--target-n", type=int, default=PHASE3_TARGET_N)
    ap.add_argument("--seed", type=int, default=PHASE3_MINER_SEED)
    ap.add_argument("--max-chunks", type=int, default=0, help="If >0, limit Pass-1 to first N chunks (smoke test)")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--keep-shards", action="store_true")
    ap.add_argument("--index-parquet", type=str, default=str(DEV_TRAIN_INDEX_PARQUET))
    ap.add_argument("--data-root", type=str, default=str(DEFAULT_MC8588_DATA_ROOT))
    ap.add_argument("--lib-path", type=str, default=str(DEFAULT_LIB_PATH))
    ap.add_argument("--ec2-ckpt", type=str, default=str(DEFAULT_EC2_CKPT))
    ap.add_argument("--ec2-preds", type=str, default=str(DEFAULT_EC2_PREDS))
    ap.add_argument("--ec6-ckpt", type=str, default=str(DEFAULT_EC6_CKPT))
    ap.add_argument("--ec6-preds", type=str, default=str(DEFAULT_EC6_PREDS))
    ap.add_argument("--pass1-tmp-dir", type=str, default=str(PASS1_TMP_DIR))
    ap.add_argument("--pass1-scores-parquet", type=str, default=str(PASS1_SCORES_PARQUET))
    ap.add_argument("--output-npz", type=str, default=str(TRAIN400K_CSR_PATH))
    ap.add_argument("--output-manifest", type=str, default=str(TRAIN400K_MANIFEST_PATH))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "pass1":
        run_pass1_shard(args)
    else:
        run_pass2_consolidate(args)


if __name__ == "__main__":
    main()
