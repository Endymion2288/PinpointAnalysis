"""High-throughput zero-truncation Gen6 R3 mmap data pipeline, GPU CSR scatter, Pure-SSL
mixed-batch collation, K=5 chunk-modulo OOF split generator, and zero-leakage online masking.

Implements `roadmap/gen6/07_implementation_ready_technical_design.md` §4 & `08` §5:
  - `Gen6MmapR3Dataset`: zero-copy `numpy.memmap` reader for R3 dual-table shard directories
    with **0.00% truncation** up to `35,000+` clusters across all `15` planes (`Plane 0..14`),
    NO `cl_raw_ptr` on disk (derived per-batch via `cumsum(where(n_pix>=2, n_pix, 0))`),
    and strict `Gen6SealAuditGuard` enforcement (`r>=16`, `r==15`, `r==12\\Tune2k`,
    `r==13\\Tune6k` blocked; `r==14` verified 0 truth columns).
  - `scatter_bar_csr_to_dense_3d`: GPU-native vectorized `scatter_` unpacking compact 1D
    calorimeter CSR into `(B, 2, 54, 40)` grids with zero host syncs.
  - `PureSSLMixedBatchSampler` & `collate_pure_ssl_mixed_batch`: mixes labeled `r in 0..9`
    events with zero-truth `r == 14` events cleanly (`is_labeled_mc` kept in `train_meta` only).
  - `generate_k5_chunk_modulo_oof_splits`: exact 5-fold chunk-modulo `{0,1}..{8,9}` OOF
    split generator with hard `oof_overlap == 0` assertion.
  - `apply_zero_leakage_online_mask`: physically removes masked silicon planes & masked
    calorimeter stations and recomputes `v_anchor_mm`, `o_route`, `global_feat_clean`,
    `batch_cl_ptr`, `ev_raw_ptr`, and `bar_cu_seqlens` strictly from the visible subset
    so mutating masked hits yields exact `0.0` change (`Gate-G4` masking invariance).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from analysis.flavour.gen5.build_csr_cache_rdf import (
    FORBIDDEN_ON_DISK_R3_KEYS,
    R3_CLUSTER_DTYPE,
    R3_SUBPIX_DTYPE,
    unpack_r3_clusters_14b,
)
from analysis.flavour.gen5.geometry_p0 import (
    PITCH_X_MM,
    PITCH_Y_MM,
    PIXEL_DET_HEIGHT_MM,
    PIXEL_DET_WIDTH_MM,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    _analytic_pinpoint_g4_z_arrays,
)
from analysis.flavour.gen6.config import (
    Gen6ObservableBatch,
    assert_pure_observable_batch,
    is_forbidden_truth_key,
)
from analysis.flavour.gen6.digitizer_and_stress import recompute_spec_feat_clean_3d
from analysis.flavour.gen6.seal_and_governance import (
    Gen6SealAuditGuard,
    SealViolationError,
    assert_gen6_unsealed_path,
    assert_holdout_legacy_tune_excluded,
    assert_pure_ssl_zero_truth,
)

N_PLANES_GEN6 = 15
N_STATIONS_GEN6 = 54
N_VIEWS_GEN6 = 2
N_BARS_GEN6 = 40
N_SPEC_SLOTS_MAX = 32

# Exact K=5 chunk-modulo OOF folds over Gen6-Train (r_mod20 in 0..9)
K5_OOF_VAL_MODULI: tuple[tuple[int, int], ...] = (
    (0, 1),
    (2, 3),
    (4, 5),
    (6, 7),
    (8, 9),
)

_PIXEL_Z_MM_NP, _STATION_Z_MM_NP = _analytic_pinpoint_g4_z_arrays()
_BAR_X_CENTERS_MM_NP = (77.0 - 210.0) + (np.arange(N_BARS_GEN6, dtype=np.float32) + 0.5) * 10.5
_BAR_Y_CENTERS_MM_NP = (-12.0 - 210.0) + (np.arange(N_BARS_GEN6, dtype=np.float32) + 0.5) * 10.5


def derive_cl_raw_ptr(n_pix_peaks_or_morph: torch.Tensor) -> torch.Tensor:
    """Derive batch-local `cl_raw_ptr (N_tot_cl + 1,) int64` on the fly via
    `cumsum(where(n_pix >= 2, n_pix, 0))` — ZERO `cl_raw_ptr` stored on disk!

    Accepts either:
      - `cl_n_pix_peaks (N_tot_cl,)` uint8/int/float packed `[5b n_pix | 3b n_peaks]`, OR
      - `cl_morph_feat (N_tot_cl, 8)` where column `7` stores `n_pix_peaks`.
    """
    if n_pix_peaks_or_morph.ndim == 2:
        packed = torch.round(n_pix_peaks_or_morph[:, 7]).to(torch.int64)
    else:
        packed = n_pix_peaks_or_morph.to(torch.int64)
    n_pix = packed & 0x1F
    counts = torch.where(n_pix >= 2, n_pix, torch.zeros_like(n_pix))
    ptr = torch.zeros(counts.shape[0] + 1, device=counts.device, dtype=torch.int64)
    if counts.numel() > 0:
        torch.cumsum(counts, dim=0, out=ptr[1:])
    return ptr


def decode_bar_view_idx(
    bar_view_idx: torch.Tensor,
    *,
    encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode `bar_view_idx` into `(view [0..1], bar_idx [0..39])` int64 tensors."""
    vi = bar_view_idx.to(torch.int64)
    if encoding == "linear40":
        view = torch.div(vi, N_BARS_GEN6, rounding_mode="floor").clamp(0, 1)
        b_idx = (vi % N_BARS_GEN6).clamp(0, N_BARS_GEN6 - 1)
    elif encoding == "bit6":
        view = ((vi >> 6) & 1).clamp(0, 1)
        b_idx = (vi & 0x3F).clamp(0, N_BARS_GEN6 - 1)
    else:
        raise ValueError(f"Unknown bar_view_idx encoding {encoding!r}")
    return view, b_idx


def scatter_bar_csr_to_dense_3d(
    bar_pe_sat: torch.Tensor,
    bar_time_ns: torch.Tensor,
    bar_station: torch.Tensor,
    bar_view_idx: torch.Tensor,
    bar_cu_seqlens: torch.Tensor,
    *,
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-native vectorized CSR-to-dense scatter unpacking compact 1D calorimeter bars
    into `(scint_pe_grid, scint_time_grid, scint_valid_grid)` of shape `(B, 2, 54, 40)`.

    Zero Python loops, zero `.item()` / `.any()` host syncs!
    """
    device = bar_pe_sat.device
    bsz = int(bar_cu_seqlens.shape[0]) - 1
    pe_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.float32)
    tm_grid = torch.full((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), -1.0, device=device, dtype=torch.float32)
    val_grid = torch.zeros((bsz, N_VIEWS_GEN6, N_STATIONS_GEN6, N_BARS_GEN6), device=device, dtype=torch.bool)

    n_bars = int(bar_pe_sat.shape[0])
    if n_bars == 0 or bsz == 0:
        return pe_grid, tm_grid, val_grid

    cu = bar_cu_seqlens.to(device=device, dtype=torch.int64)
    counts = (cu[1:] - cu[:-1]).clamp_min(0)
    ev_idx = torch.repeat_interleave(torch.arange(bsz, device=device, dtype=torch.int64), counts)
    st_idx = bar_station.to(device=device, dtype=torch.int64).clamp(0, N_STATIONS_GEN6 - 1)
    vw_idx, bi_idx = decode_bar_view_idx(bar_view_idx.to(device=device), encoding=view_idx_encoding)

    flat_idx = ((ev_idx * N_VIEWS_GEN6 + vw_idx) * N_STATIONS_GEN6 + st_idx) * N_BARS_GEN6 + bi_idx
    pe_grid.view(-1).scatter_(0, flat_idx, bar_pe_sat.to(torch.float32))
    tm_grid.view(-1).scatter_(0, flat_idx, bar_time_ns.to(torch.float32))
    val_grid.view(-1).scatter_(0, flat_idx, torch.ones(n_bars, device=device, dtype=torch.bool))
    return pe_grid, tm_grid, val_grid


def _build_global_feat_clean_np(
    n_cl: int,
    n_bars: int,
    n_sat: int,
    pe_sum: float,
    front_pe_sum: float,
    first_scint_st: int,
    first_si_pl: int,
    n_coinc_pl: int,
    pix_double_mip_frac: float,
    v_anchor_mm: np.ndarray,
    spec_feat_10: np.ndarray,
    plane_counts: np.ndarray,
    sim_diff_um: float,
    prov_id: int,
) -> np.ndarray:
    """Build clean 23-dim global pure-observable summary (ZERO dead-zero columns)."""
    feat = np.zeros(23, dtype=np.float32)
    feat[0] = np.log1p(max(0.0, float(n_cl))) / 10.0
    feat[1] = np.log1p(max(0.0, float(n_bars))) / 8.0
    feat[2] = np.log1p(max(0.0, float(n_sat))) / 5.0
    feat[3] = np.log1p(max(0.0, float(pe_sum))) / 14.0
    feat[4] = np.log1p(max(0.0, float(front_pe_sum))) / 12.0
    feat[5] = float(first_scint_st) / 54.0
    feat[6] = float(first_si_pl) / 15.0
    feat[7] = float(n_coinc_pl) / 6.0
    feat[8] = float(pix_double_mip_frac)
    feat[9] = float(v_anchor_mm[0]) / 200.0
    feat[10] = float(v_anchor_mm[1]) / 200.0
    feat[11] = (float(v_anchor_mm[2]) + 2350.0) / 700.0
    feat[12] = float(np.sum(plane_counts[:6] > 0)) / 6.0
    feat[13] = float(np.sum(plane_counts[6:12] > 0)) / 6.0
    feat[14] = float(np.sum(plane_counts[12:15] > 0)) / 3.0
    feat[15] = np.log1p(float(np.sum(plane_counts[:6]))) / 10.0
    feat[16] = np.log1p(float(np.sum(plane_counts[6:12]))) / 10.0
    feat[17] = np.log1p(float(np.sum(plane_counts[12:15]))) / 8.0
    feat[18] = float(spec_feat_10[0])  # has_inbore_track
    feat[19] = float(spec_feat_10[3])  # log1p(p_mu) / 8
    feat[20] = float(spec_feat_10[4])  # q_over_p
    feat[21] = float(sim_diff_um) / 5.0
    feat[22] = float(prov_id)
    return feat


class _MmapShardHandle:
    """Zero-copy `numpy.memmap` handle for a single Gen6 R3 `mmap_dir` shard."""

    def __init__(
        self,
        shard_dir: Path | None,
        *,
        in_memory_dict: Mapping[str, np.ndarray] | None = None,
        is_pure_ssl: bool = False,
        include_truth: bool = False,
        authorize_gen6_holdout_r12: bool = False,
        freeze_manifest_path: Path | None = None,
    ) -> None:
        self.is_pure_ssl = bool(is_pure_ssl)
        self.include_truth = bool(include_truth) and (not self.is_pure_ssl)
        self.arrays: dict[str, np.ndarray] = {}
        self.shard_dir = shard_dir
        self.bar_view_idx_encoding: Literal["linear40", "bit6"] = "linear40"
        self.bar_pe_is_saturated: bool = True
        self.pix_enc_applied_e: float = 10.0

        if in_memory_dict is not None:
            raw_keys = set(in_memory_dict.keys())
            for bad in FORBIDDEN_ON_DISK_R3_KEYS:
                if bad in raw_keys:
                    raise ValueError(f"Forbidden on-disk R3 key present: {bad}")
            if "r_mod20" in in_memory_dict:
                r_vals = np.asarray(in_memory_dict["r_mod20"], dtype=np.int64)
                if np.any(r_vals == 14):
                    self.is_pure_ssl = True
                    self.include_truth = False
                if np.any(r_vals == 12):
                    assert_holdout_legacy_tune_excluded(
                        12,
                        is_legacy_tune_screen=in_memory_dict.get("is_legacy_tune_screen"),
                    )
                if np.any(r_vals == 13):
                    assert_holdout_legacy_tune_excluded(
                        13,
                        is_legacy_tune6k=in_memory_dict.get("is_legacy_tune6k"),
                    )
            if self.is_pure_ssl:
                assert_pure_ssl_zero_truth(raw_keys)
            for k, v in in_memory_dict.items():
                if (not self.include_truth) and is_forbidden_truth_key(k):
                    continue
                self.arrays[k] = np.asarray(v)
        else:
            assert shard_dir is not None
            checked_dir = assert_gen6_unsealed_path(
                shard_dir,
                authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                freeze_manifest_path=freeze_manifest_path,
            )
            dir_low = checked_dir.name.lower()
            if dir_low in ("r14", "r014", "pure_ssl") or "pure_ssl" in dir_low:
                self.is_pure_ssl = True
                self.include_truth = False
            manifest_r_mod: int | None = None
            manifest_path = checked_dir / "manifest.json"
            if manifest_path.is_file():
                meta = json.loads(manifest_path.read_text(encoding="utf-8"))
                if meta.get("is_pure_ssl", False) or meta.get("r_mod20") == 14:
                    self.is_pure_ssl = True
                    self.include_truth = False
                if meta.get("r_mod20") is not None:
                    manifest_r_mod = int(meta["r_mod20"])
                enc_meta = str(meta.get("bar_view_idx_encoding", "linear40"))
                self.bar_view_idx_encoding = "bit6" if enc_meta == "bit6" else "linear40"
                self.bar_pe_is_saturated = bool(meta.get("bar_pe_is_saturated", True))
                self.pix_enc_applied_e = float(meta.get("pix_enc_applied_e", 10.0))

            npy_files = sorted(checked_dir.glob("*.npy"))
            key_names = [p.stem for p in npy_files]
            for bad in FORBIDDEN_ON_DISK_R3_KEYS:
                if bad in key_names:
                    raise ValueError(f"Forbidden on-disk R3 file '{bad}.npy' found in {checked_dir}")

            # Infer r_mod20 directly from r_mod20.npy even if manifest.json is missing!
            rmod_p = checked_dir / "r_mod20.npy"
            detected_moduli: set[int] = set()
            if manifest_r_mod is not None:
                detected_moduli.add(manifest_r_mod)
            if rmod_p.is_file():
                rmod_arr = np.load(rmod_p, mmap_mode="r", allow_pickle=False)
                if rmod_arr.size > 0:
                    detected_moduli.update(int(x) for x in np.unique(rmod_arr).tolist())
            if 14 in detected_moduli:
                self.is_pure_ssl = True
                self.include_truth = False
            if 12 in detected_moduli or dir_low in ("r12", "r012"):
                t2k_p = checked_dir / "is_legacy_tune_screen.npy"
                t2k_arr = np.load(t2k_p, mmap_mode="r", allow_pickle=False) if t2k_p.is_file() else None
                assert_holdout_legacy_tune_excluded(12, is_legacy_tune_screen=t2k_arr)
            if 13 in detected_moduli or dir_low in ("r13", "r013"):
                t6k_p = checked_dir / "is_legacy_tune6k.npy"
                t6k_arr = np.load(t6k_p, mmap_mode="r", allow_pickle=False) if t6k_p.is_file() else None
                assert_holdout_legacy_tune_excluded(13, is_legacy_tune6k=t6k_arr)

            if self.is_pure_ssl:
                assert_pure_ssl_zero_truth(key_names)
            for p in npy_files:
                k = p.stem
                if (not self.include_truth) and is_forbidden_truth_key(k):
                    continue
                self.arrays[k] = np.load(p, mmap_mode="r", allow_pickle=False)

        if "batch_cl_ptr" in self.arrays:
            self.n_events = int(len(self.arrays["batch_cl_ptr"]) - 1)
        elif "bar_indptr" in self.arrays:
            self.n_events = int(len(self.arrays["bar_indptr"]) - 1)
        elif "o_route" in self.arrays:
            self.n_events = int(len(self.arrays["o_route"]))
        else:
            raise ValueError("R3 shard missing event-count anchor array (`batch_cl_ptr` / `bar_indptr` / `o_route`).")


class Gen6MmapR3Dataset(Dataset):
    """Zero-truncation, zero-copy `numpy.memmap` R3 Dual-Table Dataset for Pinpoint-Gen6.

    Hard guarantees:
      - **0.00% cluster truncation** across all 15 silicon planes (`0..14`) up to `35,000+` clusters/event.
      - Never expects or reads `cl_raw_ptr` on disk; derives it per batch via `derive_cl_raw_ptr`.
      - Enforces `Gen6SealAuditGuard` on all shard paths and `truth_columns_count == 0` on `r == 14`.
      - Separates `obs_item` (strictly pure-observable `Gen6ObservableBatch` keys) from `train_meta`.
    """

    def __init__(
        self,
        shard_dirs: str | Path | Sequence[str | Path] | None = None,
        *,
        in_memory_shards: Sequence[Mapping[str, np.ndarray]] | None = None,
        include_truth: bool = False,
        is_pure_ssl: bool = False,
        view_idx_encoding: Literal["linear40", "bit6"] | None = None,
        authorize_gen6_holdout_r12: bool = False,
        freeze_manifest_path: str | Path | None = None,
    ) -> None:
        self.include_truth = bool(include_truth) and (not is_pure_ssl)
        self.is_pure_ssl = bool(is_pure_ssl)
        self.view_idx_encoding = view_idx_encoding
        self._shards: list[_MmapShardHandle] = []
        self._cum_offsets: list[int] = [0]
        self.truncation_count: int = 0

        if in_memory_shards is not None:
            for d in in_memory_shards:
                h = _MmapShardHandle(
                    None,
                    in_memory_dict=d,
                    is_pure_ssl=self.is_pure_ssl,
                    include_truth=self.include_truth,
                )
                self._shards.append(h)
                self._cum_offsets.append(self._cum_offsets[-1] + h.n_events)
        elif shard_dirs is not None:
            if isinstance(shard_dirs, (str, Path)):
                shard_list: list[str | Path] = [shard_dirs]
            else:
                shard_list = list(shard_dirs)
            fm_path = Path(freeze_manifest_path) if freeze_manifest_path is not None else None
            with Gen6SealAuditGuard(
                authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                freeze_manifest_path=fm_path,
            ):
                for sd in shard_list:
                    h = _MmapShardHandle(
                        Path(sd),
                        is_pure_ssl=self.is_pure_ssl,
                        include_truth=self.include_truth,
                        authorize_gen6_holdout_r12=authorize_gen6_holdout_r12,
                        freeze_manifest_path=fm_path,
                    )
                    self._shards.append(h)
                    self._cum_offsets.append(self._cum_offsets[-1] + h.n_events)
        else:
            raise ValueError("Either `shard_dirs` or `in_memory_shards` must be provided.")

        self._cum_arr = np.asarray(self._cum_offsets, dtype=np.int64)

    def __len__(self) -> int:
        return int(self._cum_offsets[-1])

    def _locate(self, index: int) -> tuple[_MmapShardHandle, int]:
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(f"Event index {index} out of range [0, {len(self)})")
        shard_i = int(np.searchsorted(self._cum_arr, index, side="right")) - 1
        local_i = int(index - self._cum_offsets[shard_i])
        return self._shards[shard_i], local_i

    def __getitem__(self, index: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        shard, i = self._locate(index)
        arrs = shard.arrays

        # 1. Lossless R3 silicon clusters (UNCAPPED: 0.00% truncation up to 35,000+ clusters!)
        if "batch_cl_ptr" in arrs:
            c0 = int(arrs["batch_cl_ptr"][i])
            c1 = int(arrs["batch_cl_ptr"][i + 1])
            if "r3_clusters_14b" in arrs:
                cl_plane, cl_peak_col, cl_peak_row, cl_morph = unpack_r3_clusters_14b(
                    arrs["r3_clusters_14b"][c0:c1]
                )
            else:
                cl_plane = np.asarray(arrs["cl_plane"][c0:c1], dtype=np.uint8)
                cl_peak_col = np.asarray(arrs["cl_peak_col"][c0:c1], dtype=np.uint16)
                cl_peak_row = np.asarray(arrs["cl_peak_row"][c0:c1], dtype=np.uint16)
                cl_morph = np.asarray(arrs["cl_morph_feat"][c0:c1], dtype=np.float32)
        else:
            cl_plane = np.empty(0, dtype=np.uint8)
            cl_peak_col = np.empty(0, dtype=np.uint16)
            cl_peak_row = np.empty(0, dtype=np.uint16)
            cl_morph = np.empty((0, 8), dtype=np.float32)

        # Raw subpixels for n_pix >= 2 clusters via event-level ev_raw_ptr
        if "ev_raw_ptr" in arrs and "raw_subpix_rcq" in arrs:
            r0 = int(arrs["ev_raw_ptr"][i])
            r1 = int(arrs["ev_raw_ptr"][i + 1])
            sp_slice = arrs["raw_subpix_rcq"][r0:r1]
            if sp_slice.dtype == R3_SUBPIX_DTYPE:
                raw_subpix = np.stack(
                    [
                        sp_slice["dcol"].astype(np.float32),
                        sp_slice["drow"].astype(np.float32),
                        sp_slice["q_mip"].astype(np.float32),
                    ],
                    axis=1,
                ) if len(sp_slice) > 0 else np.empty((0, 3), dtype=np.float32)
            else:
                raw_subpix = np.asarray(sp_slice, dtype=np.float32).reshape(-1, 3)
        else:
            raw_subpix = np.empty((0, 3), dtype=np.float32)

        # 2. Compact 1D calorimeter CSR bars (always normalize to canonical linear40 on read!)
        eff_enc = self.view_idx_encoding if self.view_idx_encoding is not None else shard.bar_view_idx_encoding
        if "bar_indptr" in arrs:
            b0 = int(arrs["bar_indptr"][i])
            b1 = int(arrs["bar_indptr"][i + 1])
            bar_st = np.asarray(arrs["bar_station"][b0:b1], dtype=np.uint8)
            raw_vi = np.asarray(arrs["bar_view_idx"][b0:b1], dtype=np.uint8)
            if eff_enc == "bit6":
                vw = (raw_vi >> 6) & 1
                bi = raw_vi & 0x3F
                bar_vi = (vw * N_BARS_GEN6 + bi).astype(np.uint8)
            else:
                bar_vi = raw_vi
            bar_pe = np.asarray(arrs["bar_pe_sat"][b0:b1], dtype=np.float32)
            bar_tm = np.asarray(arrs["bar_time_ns"][b0:b1], dtype=np.float32)
        else:
            b0, b1 = 0, 0
            bar_st = np.empty(0, dtype=np.uint8)
            bar_vi = np.empty(0, dtype=np.uint8)
            bar_pe = np.empty(0, dtype=np.float32)
            bar_tm = np.empty(0, dtype=np.float32)

        # 3. Spectrometer hits padded cleanly to 32 slots
        spec_xy = np.zeros((N_SPEC_SLOTS_MAX, 2), dtype=np.float32)
        spec_st = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.uint8)
        spec_val = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.bool_)
        if "spec_indptr" in arrs:
            s0 = int(arrs["spec_indptr"][i])
            s1 = int(arrs["spec_indptr"][i + 1])
            n_s = min(s1 - s0, N_SPEC_SLOTS_MAX)
            if n_s > 0:
                spec_st[:n_s] = np.asarray(arrs["spec_station"][s0 : s0 + n_s], dtype=np.uint8)
                spec_xy[:n_s, 0] = np.asarray(arrs["spec_x_mm"][s0 : s0 + n_s], dtype=np.float32)
                spec_xy[:n_s, 1] = np.asarray(arrs["spec_y_mm"][s0 : s0 + n_s], dtype=np.float32)
                spec_val[:n_s] = True
        elif "spec_xy_mm" in arrs:
            spec_xy = np.asarray(arrs["spec_xy_mm"][i], dtype=np.float32)
            spec_st = np.asarray(arrs["spec_station"][i], dtype=np.uint8)
            spec_val = np.asarray(arrs["spec_valid"][i], dtype=np.bool_)

        if "spec_feat_clean" in arrs:
            spec_feat = np.asarray(arrs["spec_feat_clean"][i], dtype=np.float32)
        else:
            spec_feat = recompute_spec_feat_clean_3d(
                torch.from_numpy(spec_xy).unsqueeze(0),
                torch.from_numpy(spec_st).unsqueeze(0),
                torch.from_numpy(spec_val).unsqueeze(0),
            )[0].numpy()

        # 4. Event-level pure observables
        if "o_route" in arrs:
            o_route = np.asarray(arrs["o_route"][i], dtype=np.float32)
        else:
            o_route = np.zeros(8, dtype=np.float32)
        regime_obs_id = int(arrs["regime_obs_id"][i]) if "regime_obs_id" in arrs else 2
        has_si_obs = bool(len(cl_plane) > 0 and (regime_obs_id in (0, 1) or bool(o_route[0] > 0.5 or o_route[1] > 0.5)))
        if "has_si_obs" in arrs:
            has_si_obs = bool(arrs["has_si_obs"][i])

        if "v_anchor_mm" in arrs:
            v_anchor = np.asarray(arrs["v_anchor_mm"][i], dtype=np.float32)
        else:
            ax = float(arrs["cal_start_x_mm"][i]) if "cal_start_x_mm" in arrs else 77.0
            ay = float(arrs["cal_start_y_mm"][i]) if "cal_start_y_mm" in arrs else -12.0
            az = float(arrs["cal_start_z_mm"][i]) if "cal_start_z_mm" in arrs else float(_STATION_Z_MM_NP[0])
            v_anchor = np.array([ax, ay, az], dtype=np.float32)

        sim_diff = float(arrs["sim_diffusion_um"][i]) if "sim_diffusion_um" in arrs else 0.0
        prov_id = int(arrs["mc_provenance_id"][i]) if "mc_provenance_id" in arrs else (1 if sim_diff > 0.0 else 0)

        if "global_feat_clean" in arrs:
            global_feat = np.asarray(arrs["global_feat_clean"][i], dtype=np.float32)
        else:
            plane_counts = np.bincount(cl_plane.astype(np.int64), minlength=N_PLANES_GEN6) if len(cl_plane) > 0 else np.zeros(N_PLANES_GEN6, dtype=np.int64)
            n_sat = int(np.sum(bar_pe >= SIPM_SAT_FLAG_PE)) if len(bar_pe) > 0 else 0
            pe_sum = float(np.sum(bar_pe)) if len(bar_pe) > 0 else 0.0
            f_pe = float(np.sum(bar_pe[bar_st <= 5])) if len(bar_pe) > 0 else 0.0
            first_st = int(arrs["first_scint_station"][i]) if "first_scint_station" in arrs else (int(bar_st.min()) if len(bar_st) > 0 else 54)
            first_pl = int(arrs["first_si_plane"][i]) if "first_si_plane" in arrs else (int(cl_plane.min()) if len(cl_plane) > 0 else 15)
            n_coinc = int(arrs["n_coinc_front_si_planes"][i]) if "n_coinc_front_si_planes" in arrs else int(np.sum(plane_counts[:6] > 0))
            dmip_frac = float(np.mean(cl_morph[:, 5] >= 1.65)) if len(cl_morph) > 0 else 0.0
            global_feat = _build_global_feat_clean_np(
                len(cl_plane), len(bar_pe), n_sat, pe_sum, f_pe,
                first_st, first_pl, n_coinc, dmip_frac, v_anchor,
                spec_feat, plane_counts, sim_diff, prov_id,
            )

        obs_item: dict[str, np.ndarray] = {
            "bar_pe_sat": bar_pe,
            "bar_time_ns": bar_tm,
            "bar_station": bar_st,
            "bar_view_idx": bar_vi,
            "cl_plane": cl_plane,
            "cl_peak_col": cl_peak_col,
            "cl_peak_row": cl_peak_row,
            "cl_morph_feat": cl_morph,
            "raw_subpix_rcq": raw_subpix,
            "sim_diffusion_um": np.float32(sim_diff),
            "spec_xy_mm": spec_xy,
            "spec_station": spec_st,
            "spec_valid": spec_val,
            "spec_feat_clean": spec_feat,
            "global_feat_clean": global_feat,
            "o_route": o_route,
            "v_anchor_mm": v_anchor,
            "regime_obs_id": np.int64(regime_obs_id),
            "has_si_obs": np.bool_(has_si_obs),
            "mc_provenance_id": np.uint8(prov_id),
            "bar_pe_is_saturated": np.bool_(shard.bar_pe_is_saturated),
            "pix_enc_applied_e": np.float32(shard.pix_enc_applied_e),
        }

        train_meta: dict[str, Any] = {"is_labeled_mc": not shard.is_pure_ssl}
        if shard.include_truth:
            train_meta["regime_obs_id"] = np.int64(regime_obs_id)
            train_meta["has_front30_obs"] = np.bool_(
                bool(arrs["has_front30_obs"][i]) if "has_front30_obs" in arrs else (regime_obs_id == 0)
            )
            train_meta["mc_provenance_id"] = np.uint8(prov_id)
            for tk in (
                "label_4", "label_7", "bg_proc_id", "tau_branch", "tau_branch_valid",
                "charm_flag", "is_w184", "region_true_id", "has_true_sv", "true_sv_valid",
                "sig44_label", "vertex_xyz_mm", "true_pv_xyz_mm", "true_sv_xyz_mm",
                "true_e_vis_gev", "true_e_had_gev", "true_e_lep_gev", "true_p_vis_gev",
                "true_nomad_cos_philH", "init_e_gev", "tau_decay_L3d_mm",
                "ht_weight", "rn_log_u7", "pos_idx",
            ):
                if tk in arrs:
                    train_meta[tk] = np.asarray(arrs[tk][i])
            if "sig44_label" in train_meta:
                s44 = int(np.asarray(train_meta["sig44_label"]).item())
                train_meta["sig44_label"] = np.int64(-1 if (s44 == 255 or s44 < 0 or s44 >= 44) else s44)
            if "label_4" in train_meta and "y4" not in train_meta:
                train_meta["y4"] = train_meta["label_4"]
            if "true_pv_xyz_mm" not in train_meta and "vertex_xyz_mm" in train_meta:
                train_meta["true_pv_xyz_mm"] = train_meta["vertex_xyz_mm"]
            elif "vertex_xyz_mm" not in train_meta and "true_pv_xyz_mm" in train_meta:
                train_meta["vertex_xyz_mm"] = train_meta["true_pv_xyz_mm"]
            if "true_sv_valid" not in train_meta and "has_true_sv" in train_meta:
                train_meta["true_sv_valid"] = np.bool_(bool(train_meta["has_true_sv"]))
            if "bar_indptr" in arrs and "bar_true_edep_mev" in arrs:
                train_meta["bar_true_edep_mev"] = np.asarray(arrs["bar_true_edep_mev"][b0:b1], dtype=np.float32)
            if "batch_cl_ptr" in arrs:
                c0 = int(arrs["batch_cl_ptr"][i])
                c1 = int(arrs["batch_cl_ptr"][i + 1])
                for ck in ("pix_origin", "pix_dom_tid", "pix_parent_tid", "pix_dom_pdg"):
                    if ck in arrs:
                        train_meta[ck] = np.asarray(arrs[ck][c0:c1])
                if "pix_dom_pdg" not in train_meta and "pix_parent_pdg" in arrs:
                    train_meta["pix_dom_pdg"] = np.asarray(arrs["pix_parent_pdg"][c0:c1], dtype=np.int32)
        return obs_item, train_meta


def _to_writable_tensor(arr: Any, dtype: torch.dtype) -> torch.Tensor:
    """Convert numpy array (including read-only memmap slices) into a writable torch tensor cleanly."""
    if isinstance(arr, torch.Tensor):
        return arr.to(dtype=dtype)
    np_arr = np.asarray(arr)
    if not np_arr.flags.writeable:
        np_arr = np_arr.copy()
    return torch.as_tensor(np_arr, dtype=dtype)


def collate_gen6_r3_varlen(
    samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    return_meta: bool = True,
    scatter_cal_grid: bool = False,
) -> tuple[Gen6ObservableBatch, dict[str, torch.Tensor]] | Gen6ObservableBatch:
    """Zero-truncation varlen collation for `Gen6MmapR3Dataset` (supports `35,000+` clusters/event!).

    Derives batch-local `cl_raw_ptr` on the fly via `derive_cl_raw_ptr(cl_morph_feat)`
    and enforces Gate-A purity on `obs_batch` (ZERO truth keys, `rn_log_u7`, or `pos_idx`).
    """
    bsz = len(samples)
    if bsz == 0:
        raise ValueError("Cannot collate empty batch.")

    bar_pe_l, bar_tm_l, bar_st_l, bar_vi_l = [], [], [], []
    bar_cu = [0]
    cl_pl_l, cl_col_l, cl_row_l, cl_morph_l, subpix_l = [], [], [], [], []
    cl_ptr = [0]
    ev_raw_ptr = [0]

    for obs, _ in samples:
        b_pe = _to_writable_tensor(obs["bar_pe_sat"], dtype=torch.float32)
        bar_pe_l.append(b_pe)
        bar_tm_l.append(_to_writable_tensor(obs["bar_time_ns"], dtype=torch.float32))
        bar_st_l.append(_to_writable_tensor(obs["bar_station"], dtype=torch.uint8))
        bar_vi_l.append(_to_writable_tensor(obs["bar_view_idx"], dtype=torch.uint8))
        bar_cu.append(bar_cu[-1] + int(b_pe.shape[0]))

        c_pl = _to_writable_tensor(obs["cl_plane"], dtype=torch.uint8)
        cl_pl_l.append(c_pl)
        cl_col_l.append(_to_writable_tensor(obs["cl_peak_col"], dtype=torch.uint16))
        cl_row_l.append(_to_writable_tensor(obs["cl_peak_row"], dtype=torch.uint16))
        cl_morph_l.append(_to_writable_tensor(obs["cl_morph_feat"], dtype=torch.float32).reshape(-1, 8))
        cl_ptr.append(cl_ptr[-1] + int(c_pl.shape[0]))

        sp = _to_writable_tensor(obs["raw_subpix_rcq"], dtype=torch.float32).reshape(-1, 3)
        subpix_l.append(sp)
        ev_raw_ptr.append(ev_raw_ptr[-1] + int(sp.shape[0]))

    cl_morph_cat = torch.cat(cl_morph_l, dim=0) if cl_morph_l else torch.empty((0, 8), dtype=torch.float32)
    bar_pe_cat = torch.cat(bar_pe_l, dim=0) if bar_pe_l else torch.empty(0, dtype=torch.float32)
    bar_tm_cat = torch.cat(bar_tm_l, dim=0) if bar_tm_l else torch.empty(0, dtype=torch.float32)
    bar_st_cat = torch.cat(bar_st_l, dim=0) if bar_st_l else torch.empty(0, dtype=torch.uint8)
    bar_vi_cat = torch.cat(bar_vi_l, dim=0) if bar_vi_l else torch.empty(0, dtype=torch.uint8)
    bar_cu_t = torch.tensor(bar_cu, dtype=torch.int32)

    obs_batch: dict[str, torch.Tensor] = {
        "bar_pe_sat": bar_pe_cat,
        "bar_time_ns": bar_tm_cat,
        "bar_station": bar_st_cat,
        "bar_view_idx": bar_vi_cat,
        "bar_cu_seqlens": bar_cu_t,
        "cl_plane": torch.cat(cl_pl_l, dim=0) if cl_pl_l else torch.empty(0, dtype=torch.uint8),
        "cl_peak_col": torch.cat(cl_col_l, dim=0) if cl_col_l else torch.empty(0, dtype=torch.uint16),
        "cl_peak_row": torch.cat(cl_row_l, dim=0) if cl_row_l else torch.empty(0, dtype=torch.uint16),
        "cl_morph_feat": cl_morph_cat,
        "batch_cl_ptr": torch.tensor(cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": torch.cat(subpix_l, dim=0) if subpix_l else torch.empty((0, 3), dtype=torch.float32),
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "cl_raw_ptr": derive_cl_raw_ptr(cl_morph_cat),
        "sim_diffusion_um": torch.tensor([float(o["sim_diffusion_um"]) for o, _ in samples], dtype=torch.float32),
        "spec_xy_mm": torch.stack([_to_writable_tensor(o["spec_xy_mm"], dtype=torch.float32) for o, _ in samples], dim=0),
        "spec_station": torch.stack([_to_writable_tensor(o["spec_station"], dtype=torch.uint8) for o, _ in samples], dim=0),
        "spec_valid": torch.stack([_to_writable_tensor(o["spec_valid"], dtype=torch.bool) for o, _ in samples], dim=0),
        "spec_feat_clean": torch.stack([_to_writable_tensor(o["spec_feat_clean"], dtype=torch.float32) for o, _ in samples], dim=0),
        "global_feat_clean": torch.stack([_to_writable_tensor(o["global_feat_clean"], dtype=torch.float32) for o, _ in samples], dim=0),
        "o_route": torch.stack([_to_writable_tensor(o["o_route"], dtype=torch.float32) for o, _ in samples], dim=0),
        "v_anchor_mm": torch.stack([_to_writable_tensor(o["v_anchor_mm"], dtype=torch.float32) for o, _ in samples], dim=0),
        "regime_obs_id": torch.tensor([int(o["regime_obs_id"]) for o, _ in samples], dtype=torch.int64),
        "has_si_obs": torch.tensor([bool(o["has_si_obs"]) for o, _ in samples], dtype=torch.bool),
        "mc_provenance_id": torch.tensor([int(o["mc_provenance_id"]) for o, _ in samples], dtype=torch.uint8),
        "bar_pe_is_saturated": torch.tensor([bool(o.get("bar_pe_is_saturated", True)) for o, _ in samples], dtype=torch.bool),
        "pix_enc_applied_e": torch.tensor([float(o.get("pix_enc_applied_e", 10.0)) for o, _ in samples], dtype=torch.float32),
    }

    if scatter_cal_grid:
        pe_g, tm_g, val_g = scatter_bar_csr_to_dense_3d(
            bar_pe_cat, bar_tm_cat, bar_st_cat, bar_vi_cat, bar_cu_t, view_idx_encoding="linear40"
        )
        obs_batch["scint_pe_grid"] = pe_g
        obs_batch["scint_time_grid"] = tm_g
        obs_batch["scint_valid_grid"] = val_g

    assert_pure_observable_batch(obs_batch)
    if not return_meta:
        return obs_batch  # type: ignore[return-value]

    # Assemble training-only metadata strictly OUTSIDE `obs_batch`
    is_lab = torch.tensor([bool(m.get("is_labeled_mc", False)) for _, m in samples], dtype=torch.bool)
    meta_out: dict[str, torch.Tensor] = {"is_labeled_mc": is_lab}

    # Verify unlabeled Pure-SSL (r==14) items carried ZERO truth entries
    for idx_s, (_, m) in enumerate(samples):
        if not bool(m.get("is_labeled_mc", False)):
            bad_ssl = [k for k in m.keys() if is_forbidden_truth_key(k)]
            if bad_ssl:
                raise SealViolationError(
                    f"Pure-SSL sample {idx_s} in mixed batch contains forbidden truth keys: {bad_ssl}"
                )

    scalar_truth_specs: tuple[tuple[str, torch.dtype, Any], ...] = (
        ("label_4", torch.int64, -1),
        ("y4", torch.int64, -1),
        ("label_7", torch.int64, -1),
        ("bg_proc_id", torch.int64, -1),
        ("tau_branch", torch.int64, -1),
        ("tau_branch_valid", torch.bool, False),
        ("charm_flag", torch.int64, 0),
        ("is_w184", torch.bool, False),
        ("region_true_id", torch.int64, -1),
        ("has_true_sv", torch.bool, False),
        ("true_sv_valid", torch.bool, False),
        ("sig44_label", torch.int64, -1),
        ("true_e_vis_gev", torch.float32, 0.0),
        ("true_e_had_gev", torch.float32, 0.0),
        ("true_e_lep_gev", torch.float32, 0.0),
        ("true_nomad_cos_philH", torch.float32, 0.0),
        ("init_e_gev", torch.float32, 0.0),
        ("tau_decay_L3d_mm", torch.float32, -1.0),
        ("ht_weight", torch.float32, 1.0),
        ("pos_idx", torch.int64, -1),
        ("regime_obs_id", torch.int64, 2),
        ("has_front30_obs", torch.bool, False),
        ("mc_provenance_id", torch.uint8, 0),
    )
    present_keys = set().union(*(m.keys() for _, m in samples))
    for k, dt, fill in scalar_truth_specs:
        if k in present_keys:
            vals = [m[k].item() if isinstance(m.get(k), np.ndarray) and m[k].ndim == 0 else m.get(k, fill) for _, m in samples]
            meta_out[k] = torch.tensor(vals, dtype=dt)
    if "sig44_label" in meta_out:
        s44_t = meta_out["sig44_label"]
        meta_out["sig44_label"] = torch.where((s44_t == 255) | (s44_t < 0) | (s44_t >= 44), torch.full_like(s44_t, -1), s44_t)
    if "label_4" in meta_out and "y4" not in meta_out:
        meta_out["y4"] = meta_out["label_4"]

    for vk, dim in (
        ("vertex_xyz_mm", 3),
        ("true_pv_xyz_mm", 3),
        ("true_sv_xyz_mm", 3),
        ("true_p_vis_gev", 3),
        ("rn_log_u7", 7),
    ):
        if vk in present_keys:
            rows = [
                _to_writable_tensor(m[vk], dtype=torch.float32)
                if vk in m
                else torch.zeros(dim, dtype=torch.float32)
                for _, m in samples
            ]
            meta_out[vk] = torch.stack(rows, dim=0)

    if "bar_true_edep_mev" in present_keys:
        bar_parts = []
        for (o, m) in samples:
            n_b = int(len(o["bar_pe_sat"]))
            if "bar_true_edep_mev" in m:
                bt = _to_writable_tensor(m["bar_true_edep_mev"], dtype=torch.float32).reshape(-1)
                if int(bt.shape[0]) != n_b:
                    raise ValueError(
                        f"bar_true_edep_mev length {int(bt.shape[0])} != bar_pe_sat length {n_b}"
                    )
                bar_parts.append(bt)
            else:
                bar_parts.append(torch.full((n_b,), -1.0, dtype=torch.float32))
        meta_out["bar_true_edep_mev"] = torch.cat(bar_parts, dim=0) if bar_parts else torch.empty(0, dtype=torch.float32)

    for ck, dt, fill in (
        ("pix_origin", torch.uint8, 255),
        ("pix_dom_tid", torch.int32, 0),
        ("pix_parent_tid", torch.int32, -1),
        ("pix_dom_pdg", torch.int32, 0),
    ):
        if ck in present_keys:
            parts = []
            for (o, m) in samples:
                n_c = int(len(o["cl_plane"]))
                if ck in m:
                    ct = _to_writable_tensor(m[ck], dtype=dt).reshape(-1)
                    if int(ct.shape[0]) != n_c:
                        raise ValueError(
                            f"{ck} length {int(ct.shape[0])} != cl_plane length {n_c}"
                        )
                    parts.append(ct)
                else:
                    parts.append(torch.full((n_c,), fill, dtype=dt))
            meta_out[ck] = torch.cat(parts, dim=0) if parts else torch.empty(0, dtype=dt)

    return obs_batch, meta_out  # type: ignore[return-value]


class PureSSLMixedBatchSampler(Sampler[list[tuple[int, int]]]):
    """Mixed-batch sampler yielding `(source_id, index)` pairs: `n_labeled` from `Gen6-Train (r=0..9)`
    (`source_id=0`) + `n_ssl` from `Gen6-Pure-SSL (r=14)` (`source_id=1`), default `192 + 64 = 256`.
    """

    def __init__(
        self,
        n_labeled_total: int,
        n_ssl_total: int,
        *,
        n_labeled_per_batch: int = 192,
        n_ssl_per_batch: int = 64,
        seed: int = 20260601,
    ) -> None:
        if n_labeled_total <= 0 or n_ssl_total <= 0:
            raise ValueError("Both labeled and Pure-SSL pools must be non-empty.")
        self.n_labeled_total = int(n_labeled_total)
        self.n_ssl_total = int(n_ssl_total)
        self.n_labeled_per_batch = int(n_labeled_per_batch)
        self.n_ssl_per_batch = int(n_ssl_per_batch)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return max(1, self.n_labeled_total // self.n_labeled_per_batch)

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        rng = np.random.default_rng(self.seed + self._epoch)
        lab_perm = rng.permutation(self.n_labeled_total)
        ssl_perm = rng.permutation(self.n_ssl_total)
        n_batches = len(self)
        ssl_pos = 0
        for b in range(n_batches):
            l0 = b * self.n_labeled_per_batch
            l_idx = lab_perm[l0 : l0 + self.n_labeled_per_batch]
            if len(l_idx) < self.n_labeled_per_batch:
                extra = rng.integers(0, self.n_labeled_total, size=self.n_labeled_per_batch - len(l_idx))
                l_idx = np.concatenate([l_idx, extra])
            s_idx = []
            for _ in range(self.n_ssl_per_batch):
                if ssl_pos >= self.n_ssl_total:
                    ssl_perm = rng.permutation(self.n_ssl_total)
                    ssl_pos = 0
                s_idx.append(int(ssl_perm[ssl_pos]))
                ssl_pos += 1
            yield [(0, int(i)) for i in l_idx.tolist()] + [(1, j) for j in s_idx]


class RegimeObservableOversampler(Sampler[int]):
    """Picklable pure-observable regime oversampler preserving exact Bayes posterior P(y|x).

    Reads ONLY pure-observable `regime_obs_id` (NEVER truth labels!) from `Gen6MmapR3Dataset`
    shards (or an explicit 1D `regime_obs_id` array). Because sampling weight depends strictly
    on observable `x` (`regime_obs_id`), the conditional class posterior `P(y|x)` is invariant
    with `rn_log_u7 == 0`!

    Default replication per epoch:
      - `Front30_obs (reg == 0)`: `3.0x`
      - `Interm150_obs (reg == 1)`: `1.0x`
      - `ScintOnly_obs (reg == 2)`: `1.0x`
      - `InBore_obs (reg == 3)`: `1.5x` (1 full pass + 0.5 epoch-seeded random draw without replacement)
    """

    def __init__(
        self,
        dataset_or_regime_ids: Gen6MmapR3Dataset | np.ndarray | Sequence[int],
        *,
        front30_mult: float = 3.0,
        interm_mult: float = 1.0,
        scintonly_mult: float = 1.0,
        inbore_mult: float = 1.5,
        seed: int = 20260601,
    ) -> None:
        self.front30_mult = float(front30_mult)
        self.interm_mult = float(interm_mult)
        self.scintonly_mult = float(scintonly_mult)
        self.inbore_mult = float(inbore_mult)
        self.seed = int(seed)
        self._epoch = 0

        if isinstance(dataset_or_regime_ids, Gen6MmapR3Dataset):
            reg_parts: list[np.ndarray] = []
            for shard in dataset_or_regime_ids._shards:
                arrs = shard.arrays
                if "regime_obs_id" in arrs:
                    reg_parts.append(np.asarray(arrs["regime_obs_id"], dtype=np.int8))
                elif "o_route" in arrs:
                    o_r = np.asarray(arrs["o_route"], dtype=np.float32)
                    reg_s = np.where(
                        o_r[:, 0] > 0.5,
                        0,
                        np.where(o_r[:, 3] > 0.5, 3, np.where(o_r[:, 1] > 0.5, 1, 2)),
                    ).astype(np.int8)
                    reg_parts.append(reg_s)
                else:
                    reg_parts.append(np.full(shard.n_events, 2, dtype=np.int8))
            reg_all = np.concatenate(reg_parts, axis=0) if reg_parts else np.empty(0, dtype=np.int8)
        else:
            reg_all = np.asarray(dataset_or_regime_ids, dtype=np.int8).reshape(-1)

        reg_clamped = np.clip(reg_all, 0, 3)
        self._idx_by_reg: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] = (
            np.nonzero(reg_clamped == 0)[0].astype(np.int64),
            np.nonzero(reg_clamped == 1)[0].astype(np.int64),
            np.nonzero(reg_clamped == 2)[0].astype(np.int64),
            np.nonzero(reg_clamped == 3)[0].astype(np.int64),
        )
        self._mults: tuple[float, float, float, float] = (
            self.front30_mult,
            self.interm_mult,
            self.scintonly_mult,
            self.inbore_mult,
        )
        total = 0
        for idx_r, m_r in zip(self._idx_by_reg, self._mults):
            n_r = int(len(idx_r))
            if n_r == 0 or m_r <= 0.0:
                continue
            k_full = int(math.floor(m_r))
            n_frac = min(n_r, max(0, int(round((m_r - k_full) * n_r))))
            total += k_full * n_r + n_frac
        self._length = int(total)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return self._length

    def __iter__(self) -> Iterator[int]:
        if self._length == 0:
            return iter(())
        rng = np.random.default_rng(self.seed + self._epoch)
        parts: list[np.ndarray] = []
        for idx_r, m_r in zip(self._idx_by_reg, self._mults):
            n_r = int(len(idx_r))
            if n_r == 0 or m_r <= 0.0:
                continue
            k_full = int(math.floor(m_r))
            if k_full > 0:
                parts.append(np.tile(idx_r, k_full))
            n_frac = min(n_r, max(0, int(round((m_r - k_full) * n_r))))
            if n_frac > 0:
                parts.append(rng.choice(idx_r, size=n_frac, replace=False))
        all_idx = np.concatenate(parts, axis=0)
        rng.shuffle(all_idx)
        return iter(all_idx.tolist())


def collate_pure_ssl_mixed_batch(
    labeled_samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    ssl_samples: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
    *,
    scatter_cal_grid: bool = False,
) -> tuple[Gen6ObservableBatch, dict[str, torch.Tensor]]:
    """Collate labeled MC (`r in 0..9`) and unlabeled Pure-SSL (`r == 14`) into one mixed batch."""
    cleaned_ssl: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
    for obs, meta in ssl_samples:
        assert_pure_ssl_zero_truth(obs.keys())
        assert_pure_ssl_zero_truth(k for k in meta.keys() if k != "is_labeled_mc")
        cleaned_ssl.append((obs, {"is_labeled_mc": False}))
    labeled_tagged = [(obs, {**dict(meta), "is_labeled_mc": True}) for obs, meta in labeled_samples]
    return collate_gen6_r3_varlen(
        labeled_tagged + cleaned_ssl,
        return_meta=True,
        scatter_cal_grid=scatter_cal_grid,
    )  # type: ignore[return-value]


def generate_k5_chunk_modulo_oof_splits(
    chunk_ids: np.ndarray | Sequence[int],
) -> list[dict[str, Any]]:
    """Generate exact $K=5$ chunk-modulo (`r_mod20`) Out-of-Fold splits over `Gen6-Train (r in 0..9)`.

    Folds partition `r in 0..9` into `{0,1}, {2,3}, {4,5}, {6,7}, {8,9}` and strictly assert:
      - No chunk has `r >= 10` (blocks `Screen`, `Val`, `Holdout`, `SSL`, and sealed `r>=16`).
      - Zero chunk overlap between train and validation sets in every fold (`oof_overlap == 0`).
      - Exact disjoint union of all 5 validation folds covers 100% of input events.
    """
    cids = np.asarray(chunk_ids, dtype=np.int64)
    if cids.ndim != 1:
        raise ValueError(f"chunk_ids must be 1D, got shape {cids.shape}")
    r_mod = cids % 20
    if np.any((cids < 0) | (r_mod >= 10)):
        bad_r = sorted(set(r_mod[(cids < 0) | (r_mod >= 10)].tolist()))
        raise SealViolationError(
            f"K=5 OOF splitter strictly permits Gen6-Train r_mod20 in 0..9; found forbidden r={bad_r}."
        )

    folds: list[dict[str, Any]] = []
    seen_val_indices: list[np.ndarray] = []
    for k, val_moduli in enumerate(K5_OOF_VAL_MODULI):
        is_val = np.isin(r_mod, val_moduli)
        val_idx = np.nonzero(is_val)[0]
        train_idx = np.nonzero(~is_val)[0]
        train_chunks = set(cids[train_idx].tolist())
        val_chunks = set(cids[val_idx].tolist())
        overlap = train_chunks & val_chunks
        assert len(overlap) == 0, f"K=5 OOF fold {k} chunk overlap detected: {sorted(overlap)}"
        seen_val_indices.append(val_idx)
        folds.append({
            "fold": k,
            "val_moduli": val_moduli,
            "train_moduli": tuple(r for r in range(10) if r not in val_moduli),
            "train_indices": train_idx,
            "val_indices": val_idx,
            "train_chunks": sorted(train_chunks),
            "val_chunks": sorted(val_chunks),
            "oof_overlap": 0,
        })

    all_val = np.sort(np.concatenate(seen_val_indices)) if seen_val_indices else np.empty(0, dtype=np.int64)
    assert len(all_val) == len(cids) and np.array_equal(all_val, np.arange(len(cids))), (
        "K=5 OOF validation folds must form an exact disjoint partition of all events."
    )
    return folds


def apply_zero_leakage_online_mask(
    batch: Gen6ObservableBatch,
    *,
    masked_si_planes: torch.Tensor | None = None,     # (B, 15) bool: True = MASKED (hidden!)
    masked_cal_stations: torch.Tensor | None = None,  # (B, 54) bool: True = MASKED (hidden!)
    view_idx_encoding: Literal["linear40", "bit6"] = "linear40",
) -> Gen6ObservableBatch:
    """Strict anti-masking-leakage operator $\\Pi_M(X)$ for Phase-0C `SRD-PixelJEPA` & `SuperJEPA`.

    Physically deletes all masked silicon plane clusters (and their `raw_subpix_rcq` entries)
    and all masked calorimeter bars, then **online-recomputes** `v_anchor_mm`, `o_route`,
    `global_feat_clean`, `has_si_obs`, `regime_obs_id`, `batch_cl_ptr`, `ev_raw_ptr`,
    `cl_raw_ptr`, `bar_cu_seqlens`, and dense `scint_*_grid` (if present) strictly from the
    visible subset. Mutating any masked silicon plane or masked calorimeter station leaves
    every returned tensor bit-for-bit identical (`max_abs_diff == 0.0`).
    """
    assert_pure_observable_batch(batch)
    out: dict[str, Any] = dict(batch)

    bsz = int(batch["o_route"].shape[0])
    device = batch["o_route"].device

    px_min = -0.5 * PIXEL_DET_WIDTH_MM
    py_min = -12.0 - 0.5 * PIXEL_DET_HEIGHT_MM
    pix_z_t = torch.tensor(_PIXEL_Z_MM_NP, device=device, dtype=torch.float32)
    st_z_t = torch.tensor(_STATION_Z_MM_NP, device=device, dtype=torch.float32)
    bar_x_t = torch.tensor(_BAR_X_CENTERS_MM_NP, device=device, dtype=torch.float32)
    bar_y_t = torch.tensor(_BAR_Y_CENTERS_MM_NP, device=device, dtype=torch.float32)

    # 1. Physically filter masked silicon clusters & their raw_subpix_rcq slices
    cl_plane = batch["cl_plane"]
    cl_col = batch["cl_peak_col"]
    cl_row = batch["cl_peak_row"]
    cl_morph = batch["cl_morph_feat"]
    cl_ptr = batch["batch_cl_ptr"].to(torch.int64)
    raw_sp = batch["raw_subpix_rcq"]
    cl_raw_ptr = derive_cl_raw_ptr(cl_morph)

    n_cl_tot = int(cl_plane.shape[0])
    n_ptr_slots = int(cl_ptr.shape[0]) - 1
    if n_cl_tot > 0:
        counts_cl = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
        if "active_si_idx" in batch and n_ptr_slots != bsz:
            act_ev_map = batch["active_si_idx"].to(device=device, dtype=torch.int64)[:n_ptr_slots]
        elif n_ptr_slots == bsz:
            act_ev_map = torch.arange(bsz, device=device, dtype=torch.int64)
        else:
            # Compacted pointer without explicit active_si_idx: derive from has_si_obs when available
            if "has_si_obs" in batch:
                act_ev_map = torch.nonzero(batch["has_si_obs"].to(device=device, dtype=torch.bool), as_tuple=False).squeeze(-1)[:n_ptr_slots]
            else:
                act_ev_map = torch.arange(n_ptr_slots, device=device, dtype=torch.int64).clamp_max(max(bsz - 1, 0))
        cl_ev = torch.repeat_interleave(act_ev_map, counts_cl)
        if masked_si_planes is not None:
            m_si = masked_si_planes.to(device=device, dtype=torch.bool)
            keep_cl = ~m_si[cl_ev, cl_plane.to(torch.int64).clamp(0, N_PLANES_GEN6 - 1)]
        else:
            keep_cl = torch.ones(n_cl_tot, device=device, dtype=torch.bool)

        new_cl_plane = cl_plane[keep_cl]
        # PyTorch 2.7 lacks boolean index_cpu for uint16; zero-copy int16 view preserves exact bits!
        new_cl_col = cl_col.view(torch.int16)[keep_cl].view(torch.uint16) if cl_col.dtype == torch.uint16 else cl_col[keep_cl]
        new_cl_row = cl_row.view(torch.int16)[keep_cl].view(torch.uint16) if cl_row.dtype == torch.uint16 else cl_row[keep_cl]
        new_cl_morph = cl_morph[keep_cl]
        new_cl_ev = cl_ev[keep_cl]

        # Recompute full (B+1,) batch_cl_ptr from kept clusters (unifies compacted & full-batch inputs)
        new_counts_cl = torch.bincount(new_cl_ev, minlength=bsz)
        new_cl_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
        torch.cumsum(new_counts_cl, dim=0, out=new_cl_ptr[1:])

        # Physically filter raw_subpix_rcq corresponding to kept n_pix>=2 clusters (zero host sync!)
        sp_counts_per_cl = cl_raw_ptr[1:] - cl_raw_ptr[:-1]
        if int(raw_sp.shape[0]) > 0:
            sp_cl_owner = torch.repeat_interleave(
                torch.arange(n_cl_tot, device=device, dtype=torch.int64), sp_counts_per_cl
            )
            n_sp = min(int(sp_cl_owner.shape[0]), int(raw_sp.shape[0]))
            sp_cl_owner = sp_cl_owner[:n_sp]
            keep_sp = keep_cl[sp_cl_owner]
            new_raw_sp = raw_sp[:n_sp][keep_sp]
            new_sp_ev = cl_ev[sp_cl_owner[keep_sp]]
            new_sp_counts = torch.bincount(new_sp_ev, minlength=bsz)
            new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
            torch.cumsum(new_sp_counts, dim=0, out=new_ev_raw_ptr[1:])
        else:
            new_raw_sp = torch.empty((0, 3), device=device, dtype=raw_sp.dtype)
            new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
    else:
        new_cl_plane = cl_plane
        new_cl_col = cl_col
        new_cl_row = cl_row
        new_cl_morph = cl_morph
        new_cl_ev = torch.empty(0, device=device, dtype=torch.int64)
        new_cl_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)
        new_raw_sp = torch.empty((0, 3), device=device, dtype=raw_sp.dtype)
        new_ev_raw_ptr = torch.zeros(bsz + 1, device=device, dtype=torch.int64)

    out["cl_plane"] = new_cl_plane
    out["cl_peak_col"] = new_cl_col
    out["cl_peak_row"] = new_cl_row
    out["cl_morph_feat"] = new_cl_morph
    out["batch_cl_ptr"] = new_cl_ptr
    out["raw_subpix_rcq"] = new_raw_sp
    out["ev_raw_ptr"] = new_ev_raw_ptr
    out["cl_raw_ptr"] = derive_cl_raw_ptr(new_cl_morph)
    out.pop("active_si_idx", None)

    # 2. Physically filter masked calorimeter CSR bars (and flank sidecars if present)
    bar_pe = batch["bar_pe_sat"]
    bar_tm = batch["bar_time_ns"]
    bar_st = batch["bar_station"]
    bar_vi = batch["bar_view_idx"]
    bar_cu = batch["bar_cu_seqlens"].to(torch.int64)
    n_bar_tot = int(bar_pe.shape[0])

    if n_bar_tot > 0:
        counts_b = (bar_cu[1:] - bar_cu[:-1]).clamp_min(0)
        bar_ev = torch.repeat_interleave(torch.arange(bsz, device=device, dtype=torch.int64), counts_b)
        if masked_cal_stations is not None:
            m_cal = masked_cal_stations.to(device=device, dtype=torch.bool)
            keep_b = ~m_cal[bar_ev, bar_st.to(torch.int64).clamp(0, N_STATIONS_GEN6 - 1)]
        else:
            keep_b = torch.ones(n_bar_tot, device=device, dtype=torch.bool)
        new_bar_pe = bar_pe[keep_b]
        new_bar_tm = bar_tm[keep_b]
        new_bar_st = bar_st[keep_b]
        new_bar_vi = bar_vi[keep_b]
        new_bar_ev = bar_ev[keep_b]
        new_counts_b = torch.bincount(new_bar_ev, minlength=bsz)
        new_bar_cu = torch.zeros(bsz + 1, device=device, dtype=torch.int32)
        torch.cumsum(new_counts_b.to(torch.int32), dim=0, out=new_bar_cu[1:])
        # Physically filter optional DAMPE flank CSR arrays so zero masked-station leakage occurs!
        for fk in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            if fk in batch:
                out[fk] = batch[fk][keep_b]
    else:
        new_bar_pe = bar_pe
        new_bar_tm = bar_tm
        new_bar_st = bar_st
        new_bar_vi = bar_vi
        new_bar_ev = torch.empty(0, device=device, dtype=torch.int64)
        new_bar_cu = torch.zeros(bsz + 1, device=device, dtype=torch.int32)
        for fk in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            if fk in batch:
                out[fk] = batch[fk]

    out["bar_pe_sat"] = new_bar_pe
    out["bar_time_ns"] = new_bar_tm
    out["bar_station"] = new_bar_st
    out["bar_view_idx"] = new_bar_vi
    out["bar_cu_seqlens"] = new_bar_cu

    # 3. Single scatter_bar_csr_to_dense_3d call reused for BOTH dense grid update & online recompute!
    pe_grid_vis, tm_grid_vis, val_grid_vis = scatter_bar_csr_to_dense_3d(
        new_bar_pe, new_bar_tm, new_bar_st, new_bar_vi, new_bar_cu, view_idx_encoding=view_idx_encoding
    )
    if "scint_pe_grid" in batch:
        out["scint_pe_grid"] = pe_grid_vis
        out["scint_time_grid"] = tm_grid_vis
        out["scint_valid_grid"] = val_grid_vis

    st_pe_vis = pe_grid_vis.sum(dim=(1, 3))  # (B, 54)
    pe_sum_vis = st_pe_vis.sum(dim=1)        # (B,)
    front_pe_vis = st_pe_vis[:, :6].sum(dim=1)
    n_sat_vis = (pe_grid_vis >= float(SIPM_SAT_FLAG_PE)).to(torch.float32).sum(dim=(1, 2, 3))
    n_bars_vis = val_grid_vis.to(torch.float32).sum(dim=(1, 2, 3))

    # Aligned with canonical observable_router.py (SCINT_STATION_ACTIVE_PE = 15.0)
    st_active = st_pe_vis >= 15.0
    st_idx_grid = torch.arange(N_STATIONS_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_st_vis = torch.where(st_active, st_idx_grid, torch.full_like(st_idx_grid, N_STATIONS_GEN6)).amin(dim=1)

    # Visible calorimeter energy-weighted anchor (x, y, z)
    wx_bar = pe_grid_vis[:, 0].sum(dim=1)  # (B, 40)
    wy_bar = pe_grid_vis[:, 1].sum(dim=1)  # (B, 40)
    sum_wx = wx_bar.sum(dim=1)
    sum_wy = wy_bar.sum(dim=1)
    cal_x = torch.where(sum_wx > 10.0, (wx_bar * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx.clamp_min(1.0), torch.full((bsz,), 77.0, device=device))
    cal_y = torch.where(sum_wy > 10.0, (wy_bar * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy.clamp_min(1.0), torch.full((bsz,), -12.0, device=device))
    cal_z = st_z_t[first_st_vis.clamp(0, N_STATIONS_GEN6 - 1)]

    # Visible silicon per-plane counts & energy-weighted centroid
    si_plane_counts = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
    si_sig_counts = torch.zeros((bsz, N_PLANES_GEN6), device=device, dtype=torch.float32)
    si_w_sum = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wx = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wy = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_wz = torch.zeros(bsz, device=device, dtype=torch.float32)
    si_dmip_sum = torch.zeros(bsz, device=device, dtype=torch.float32)

    if int(new_cl_plane.shape[0]) > 0:
        pl_i64 = new_cl_plane.to(torch.int64).clamp(0, N_PLANES_GEN6 - 1)
        flat_ep = new_cl_ev * N_PLANES_GEN6 + pl_i64
        ones_c = torch.ones_like(pl_i64, dtype=torch.float32)
        si_plane_counts.view(-1).scatter_add_(0, flat_ep, ones_c)
        e_mip_c = new_cl_morph[:, 5].clamp_min(0.0)
        sig_c = (e_mip_c >= 0.45).to(torch.float32)
        si_sig_counts.view(-1).scatter_add_(0, flat_ep, sig_c)

        x_c = px_min + (new_cl_col.to(torch.float32) + 0.5) * float(PITCH_X_MM)
        y_c = py_min + (new_cl_row.to(torch.float32) + 0.5) * float(PITCH_Y_MM)
        z_c = pix_z_t[pl_i64]
        w_c = e_mip_c.clamp_min(1e-4)
        si_w_sum.scatter_add_(0, new_cl_ev, w_c)
        si_wx.scatter_add_(0, new_cl_ev, w_c * x_c)
        si_wy.scatter_add_(0, new_cl_ev, w_c * y_c)
        si_wz.scatter_add_(0, new_cl_ev, w_c * z_c)
        si_dmip_sum.scatter_add_(0, new_cl_ev, (e_mip_c >= 1.65).to(torch.float32))

    n_cl_vis = si_plane_counts.sum(dim=1)
    n_front_si_pl = (si_sig_counts[:, :6] > 0).to(torch.float32).sum(dim=1)
    pl_grid = torch.arange(N_PLANES_GEN6, device=device, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_si_vis = torch.where(si_sig_counts > 0, pl_grid, torch.full_like(pl_grid, N_PLANES_GEN6)).amin(dim=1)

    # Canonical observable_router.py alignment: Front30 (first_st<=5, front_pe>=50, >=2 front Si planes)
    # and Interm150 (first_st in [s_inter-2, s_inter+2] for k=0..5 with matching Interm Si plane)
    has_f30_vis = (first_st_vis <= 5) & (front_pe_vis >= 50.0) & (n_front_si_pl >= 2.0)
    s_inter_t = torch.tensor([12, 19, 26, 33, 40, 47], device=device, dtype=torch.int64)
    in_inter_win = (first_st_vis.unsqueeze(1) >= (s_inter_t.unsqueeze(0) - 2)) & (
        first_st_vis.unsqueeze(1) <= (s_inter_t.unsqueeze(0) + 2)
    )
    inter_loc = si_sig_counts[:, 6:12]
    inter_nxt = torch.cat([si_sig_counts[:, 7:12], si_sig_counts[:, 11:12]], dim=1)
    inter_hit = (inter_loc >= 2.0) | ((inter_loc >= 1.0) & (inter_nxt >= 3.0))
    has_interm_vis = (~has_f30_vis) & (first_st_vis >= 6) & (first_st_vis <= 51) & (in_inter_win & inter_hit).any(dim=1)
    has_inbore_vis = batch["spec_feat_clean"][:, 0] > 0.5
    has_scintonly_vis = (~has_f30_vis) & (~has_interm_vis)
    has_si_vis = has_f30_vis | has_interm_vis

    # Visible vertex anchor: silicon centroid when visible active silicon exists, else visible cal anchor
    use_si_anch = has_si_vis & (si_w_sum > 1e-3)
    vx = torch.where(use_si_anch, si_wx / si_w_sum.clamp_min(1e-3), cal_x)
    vy = torch.where(use_si_anch, si_wy / si_w_sum.clamp_min(1e-3), cal_y)
    vz = torch.where(use_si_anch, si_wz / si_w_sum.clamp_min(1e-3), cal_z)
    new_v_anchor = torch.stack([vx, vy, vz], dim=-1)

    new_o_route = torch.stack(
        [
            has_f30_vis.to(torch.float32),
            has_interm_vis.to(torch.float32),
            has_scintonly_vis.to(torch.float32),
            has_inbore_vis.to(torch.float32),
            first_st_vis.to(torch.float32) / 54.0,
            first_si_vis.to(torch.float32) / 15.0,
            n_front_si_pl / 6.0,
            torch.log1p(front_pe_vis) / 12.0,
        ],
        dim=-1,
    )
    new_regime = torch.where(
        has_f30_vis,
        torch.zeros(bsz, device=device, dtype=torch.int64),
        torch.where(
            has_inbore_vis,
            torch.full((bsz,), 3, device=device, dtype=torch.int64),
            torch.where(
                has_interm_vis,
                torch.ones(bsz, device=device, dtype=torch.int64),
                torch.full((bsz,), 2, device=device, dtype=torch.int64),
            ),
        ),
    )

    dmip_frac_vis = si_dmip_sum / n_cl_vis.clamp_min(1.0)
    spec_f = batch["spec_feat_clean"]
    sim_d = batch["sim_diffusion_um"] if "sim_diffusion_um" in batch else torch.zeros(bsz, device=device)
    prov = batch["mc_provenance_id"].to(torch.float32) if "mc_provenance_id" in batch else torch.zeros(bsz, device=device)
    new_global = torch.stack(
        [
            torch.log1p(n_cl_vis) / 10.0,
            torch.log1p(n_bars_vis) / 8.0,
            torch.log1p(n_sat_vis) / 5.0,
            torch.log1p(pe_sum_vis) / 14.0,
            torch.log1p(front_pe_vis) / 12.0,
            first_st_vis.to(torch.float32) / 54.0,
            first_si_vis.to(torch.float32) / 15.0,
            n_front_si_pl / 6.0,
            dmip_frac_vis,
            vx / 200.0,
            vy / 200.0,
            (vz + 2350.0) / 700.0,
            (si_plane_counts[:, :6] > 0).to(torch.float32).sum(dim=1) / 6.0,
            (si_plane_counts[:, 6:12] > 0).to(torch.float32).sum(dim=1) / 6.0,
            (si_plane_counts[:, 12:15] > 0).to(torch.float32).sum(dim=1) / 3.0,
            torch.log1p(si_plane_counts[:, :6].sum(dim=1)) / 10.0,
            torch.log1p(si_plane_counts[:, 6:12].sum(dim=1)) / 10.0,
            torch.log1p(si_plane_counts[:, 12:15].sum(dim=1)) / 8.0,
            spec_f[:, 0],
            spec_f[:, 3],
            spec_f[:, 4],
            sim_d / 5.0,
            prov,
        ],
        dim=-1,
    )

    out["v_anchor_mm"] = new_v_anchor
    out["o_route"] = new_o_route
    out["has_si_obs"] = has_si_vis
    out["regime_obs_id"] = new_regime
    out["global_feat_clean"] = new_global
    return out  # type: ignore[return-value]


def make_synthetic_gen6_batch(
    batch_size: int = 4,
    *,
    clusters_per_event: int = 32,
    bars_per_event: int = 40,
    device: torch.device | str = "cpu",
    seed: int = 42,
    sim_diffusion_um: float = 0.0,
    mc_provenance_id: int = 0,
    scatter_cal_grid: bool = True,
) -> Gen6ObservableBatch:
    """Build a deterministic, Gate-A pure-observable synthetic `Gen6ObservableBatch` for tests & profiling."""
    rng = np.random.default_rng(seed)
    samples: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
    for b in range(batch_size):
        n_cl = int(clusters_per_event)
        cl_plane = (np.arange(n_cl) % N_PLANES_GEN6).astype(np.uint8)
        cl_col = rng.integers(100, 12600, size=n_cl, dtype=np.uint16)
        cl_row = rng.integers(100, 8400, size=n_cl, dtype=np.uint16)
        cl_morph = np.zeros((n_cl, 8), dtype=np.float32)
        n_pix = np.where((np.arange(n_cl) % 4) == 0, 2, 1).astype(np.uint8)
        n_peaks = np.ones(n_cl, dtype=np.uint8)
        cl_morph[:, 0] = n_pix.astype(np.float32)
        cl_morph[:, 1] = 1.0
        cl_morph[:, 2] = np.where(n_pix >= 2, 0.5, 0.0)
        cl_morph[:, 3] = 0.0
        cl_morph[:, 4] = 0.0
        cl_morph[:, 5] = rng.uniform(0.8, 2.2, size=n_cl).astype(np.float32)
        cl_morph[:, 6] = np.where(n_pix >= 2, 0.65, 1.0)
        cl_morph[:, 7] = ((n_pix & 0x1F) | ((n_peaks & 0x07) << 5)).astype(np.float32)

        subpix_rows = []
        for idx_c in range(n_cl):
            if n_pix[idx_c] >= 2:
                q_tot = float(cl_morph[idx_c, 5])
                subpix_rows.append([0.0, 0.0, 0.65 * q_tot])
                subpix_rows.append([1.0, 0.0, 0.35 * q_tot])
        raw_subpix = np.asarray(subpix_rows, dtype=np.float32) if subpix_rows else np.empty((0, 3), dtype=np.float32)

        n_b = int(bars_per_event)
        b_st = (np.arange(n_b) % N_STATIONS_GEN6).astype(np.uint8)
        b_vw = (np.arange(n_b) % 2).astype(np.uint8)
        b_bi = rng.integers(5, 35, size=n_b, dtype=np.uint8)
        b_vi = (b_vw * N_BARS_GEN6 + b_bi).astype(np.uint8)
        b_pe = rng.uniform(50.0, 4000.0, size=n_b).astype(np.float32)
        b_tm = rng.uniform(5.0, 15.0, size=n_b).astype(np.float32)

        spec_xy = np.zeros((N_SPEC_SLOTS_MAX, 2), dtype=np.float32)
        spec_st = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.uint8)
        spec_val = np.zeros((N_SPEC_SLOTS_MAX,), dtype=np.bool_)
        # Put a clean 3-station in-bore track for even events
        if b % 2 == 0:
            spec_st[:3] = np.array([0, 1, 2], dtype=np.uint8)
            spec_xy[0] = np.array([10.0, -5.0], dtype=np.float32)
            spec_xy[1] = np.array([15.0, -3.5], dtype=np.float32)
            spec_xy[2] = np.array([20.0, -4.0], dtype=np.float32)
            spec_val[:3] = True

        spec_feat = recompute_spec_feat_clean_3d(
            torch.from_numpy(spec_xy).unsqueeze(0),
            torch.from_numpy(spec_st).unsqueeze(0),
            torch.from_numpy(spec_val).unsqueeze(0),
        )[0].numpy()

        o_route = np.array([1.0, 0.0, 0.0, float(b % 2 == 0), 0.0, 0.0, 1.0, 0.5], dtype=np.float32)
        v_anch = np.array([0.0, -12.0, float(_PIXEL_Z_MM_NP[0])], dtype=np.float32)
        plane_counts = np.bincount(cl_plane.astype(np.int64), minlength=N_PLANES_GEN6)
        g_feat = _build_global_feat_clean_np(
            n_cl, n_b, 0, float(b_pe.sum()), float(b_pe[b_st <= 5].sum()),
            0, 0, 6, float(np.mean(cl_morph[:, 5] >= 1.65)), v_anch,
            spec_feat, plane_counts, sim_diffusion_um, mc_provenance_id,
        )
        obs = {
            "bar_pe_sat": b_pe,
            "bar_time_ns": b_tm,
            "bar_station": b_st,
            "bar_view_idx": b_vi,
            "cl_plane": cl_plane,
            "cl_peak_col": cl_col,
            "cl_peak_row": cl_row,
            "cl_morph_feat": cl_morph,
            "raw_subpix_rcq": raw_subpix,
            "sim_diffusion_um": np.float32(sim_diffusion_um),
            "spec_xy_mm": spec_xy,
            "spec_station": spec_st,
            "spec_valid": spec_val,
            "spec_feat_clean": spec_feat,
            "global_feat_clean": g_feat,
            "o_route": o_route,
            "v_anchor_mm": v_anch,
            "regime_obs_id": np.int64(0),
            "has_si_obs": np.bool_(True),
            "mc_provenance_id": np.uint8(mc_provenance_id),
            "bar_pe_is_saturated": np.bool_(True),
            "pix_enc_applied_e": np.float32(10.0),
        }
        samples.append((obs, {}))

    batch = collate_gen6_r3_varlen(samples, return_meta=False, scatter_cal_grid=scatter_cal_grid)
    dev = torch.device(device)
    return {k: v.to(dev) for k, v in batch.items()}  # type: ignore[return-value]
