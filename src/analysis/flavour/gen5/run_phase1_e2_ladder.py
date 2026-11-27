"""Gen5 Phase 1 (Stage 332): Full `E2-A .. E2-I` Silicon Micro-Vertex Tracking,
Highland-MCS Kalman, MaskFormer Kill Gate & Weak-Decay `LCAG`/`Topographs` Ladder Runner.

Strict Blinding & Anti-Leakage Compliance (`Gen5SealAuditGuard`):
  - Uses ONLY unsealed `MC 10085-10088` Phase-0 caches (`r <= 14`):
      `train80k_ht_csr.npz` (`r in 0..9`), `dev_screen_csr.npz` (`r == 10`),
      `dev_val_csr.npz` (`r == 11`), plus `dev_val_front30_truth_tracks.npz` (`r == 11`).
  - ZERO contact with `r == 15` (`dev_holdout`), `r >= 16` (`Cal-A`/`Cut-B`), `Confirm`,
    `sealed_truth_meta/`, or deprecated `MC 10081-10084` / `v6_clean_v3`.
  - ZERO truth leakage at inference: `E2-A..H` run strictly with `include_truth=False`
    and pass `verify_gen5_truth_invariance(atol=0.0)` before evaluation.
  - `E2-I` is explicitly tagged `non_deployable_oracle=True` and quantifies the exact silicon
    physical ceiling on `Dev-Val Front30_obs` (`8,540` events, `639` tau vs `581` W184 charm).

CLI Modes:
  - `--mode run_one --rung E2-A..H --seed 42|43 ...`
  - `--mode run_oracle --seed 42 ...` (`E2-I` non-deployable diagnostic)
  - `--mode aggregate ...` (merges all rungs, runs paired McNemar/DeLong tests, renders
    MaskFormer Go/Kill verdict, copies winning checkpoint, writes `e2_ladder_results.json`)
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import deque
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import shutil
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.nn import functional as F

from analysis.flavour.gen5.eval_scorecard import (
    apply_temperature_scaling,
    canonical_tau_score,
    compare_models_paired,
    evaluate_universal_scorecard,
    fit_temperature_scaling,
)
from analysis.flavour.gen5.fast_csr_loader import (
    DEV_VAL_FRONT30_TRUTH_PATH,
    FastCSRShard,
    open_fast_csr_shard,
)
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.losses_and_health import menon_logit_adjusted_ce
from analysis.flavour.gen5.nsbi_atlas import NSBISystematicsConfig
from analysis.flavour.gen5.phase1_multimodal_3d import (
    EmpiricalBayesPVPullCalibrator,
    Phase1TrainConfig,
    compute_within_class_bal_ht_weights,
    evaluate_rung_full_scorecard,
    fit_frozen_head_b_on_train,
    infer_phase1_model,
    train_phase1_rung,
)
from analysis.flavour.gen5.run_phase1_e1_ladder import (
    _precompute_shard_aux_features,
    _precompute_shard_pv_anchors,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    Gen5SealAuditGuard,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
)
from analysis.flavour.gen5.silicon_tracker import (
    compute_silicon_tracker_loss,
    compute_tracking_purity_metrics,
)
from analysis.flavour.gen5.tail_conformal_np import (
    paired_delong_test,
    paired_mcnemar_exact,
    weighted_upper_tail_threshold,
)
from analysis.flavour.gen5.weak_decay_lcag import (
    E2_RUNG_SPECS,
    Gen5E2MultimodalNet,
    compute_lcag_and_topograph_loss,
    compute_lcag_metrics,
)


PHASE1_DIR = GEN5_RESULTS_ROOT / "phase1"
E2_RUNS_DIR = PHASE1_DIR / "e2_runs"
E2_CKPT_DIR = PHASE1_DIR / "checkpoints"
E2_RESULTS_JSON = PHASE1_DIR / "e2_ladder_results.json"

DEPLOYABLE_RUNGS: tuple[str, ...] = (
    "E2-A", "E2-B", "E2-C", "E2-D", "E2-E", "E2-F", "E2-G", "E2-H"
)
ALL_E2_RUNGS: tuple[str, ...] = DEPLOYABLE_RUNGS + ("E2-I",)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True


def _np_batch_to_torch_cpu(
    np_batch: dict[str, np.ndarray],
    *,
    bal_ht_weights: np.ndarray | None = None,
    idx_slice: np.ndarray | None = None,
    include_truth: bool = False,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in np_batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
    if "pix_mask" in out and "pix_valid" not in out:
        out["pix_valid"] = out["pix_mask"]
    if "bar_mask" in out and "bar_valid" not in out:
        out["bar_valid"] = out["bar_mask"]
    if "spec_mask" in out and "spec_valid" not in out:
        out["spec_valid"] = out["spec_mask"]
    if include_truth:
        if "vertex_xyz_mm" in out and "vertex_valid" not in out:
            out["vertex_valid"] = torch.isfinite(out["vertex_xyz_mm"]).all(dim=-1)
        if bal_ht_weights is not None and idx_slice is not None:
            out["bal_ht_weight"] = torch.from_numpy(bal_ht_weights[idx_slice].astype(np.float32, copy=False))
    return out


class FastPrefetchCSRLoader:
    """Thread-prefetched vectorized batch loader over `FastCSRShard` (zero fork() overhead!)."""

    def __init__(
        self,
        shard: FastCSRShard,
        indices: np.ndarray,
        *,
        batch_size: int = 128,
        shuffle: bool = False,
        seed: int = 42,
        max_pix: int = 2048,
        max_bars: int = 768,
        max_spec: int = 32,
        include_truth: bool = False,
        bal_ht_weights: np.ndarray | None = None,
        extra_sv_xyz: np.ndarray | None = None,
        f30_truth_sidecar: Mapping[str, np.ndarray] | None = None,
        oracle_cache: Mapping[str, np.ndarray] | None = None,
        use_scint_grid: bool = False,
        v_anchor_mm: np.ndarray | None = None,
        has_si_obs: np.ndarray | None = None,
        spec_feat: np.ndarray | None = None,
        global_feat: np.ndarray | None = None,
    ) -> None:
        self.shard = shard
        self.indices = np.asarray(indices, dtype=np.int64)
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.epoch_counter = 0
        self.max_pix = int(max_pix)
        self.max_bars = int(max_bars)
        self.max_spec = int(max_spec)
        self.include_truth = bool(include_truth)
        self.bal_ht_weights = bal_ht_weights
        self.extra_sv_xyz = extra_sv_xyz
        self.f30_truth_sidecar = f30_truth_sidecar
        self.oracle_cache = oracle_cache
        self.use_scint_grid = bool(use_scint_grid)
        self.v_anchor_mm = v_anchor_mm
        self.has_si_obs = has_si_obs
        self.spec_feat = spec_feat
        self.global_feat = global_feat
        self._oracle_idx_map: dict[int, int] | None = None
        if oracle_cache is not None and "event_idx" in oracle_cache:
            o_ids = np.asarray(oracle_cache["event_idx"], dtype=np.int64)
            self._oracle_idx_map = {int(e): pos for pos, e in enumerate(o_ids.tolist())}
        self._sidecar_map: dict[int, int] | None = None
        if f30_truth_sidecar is not None and "dev_val_event_idx" in f30_truth_sidecar:
            ev_ids = np.asarray(f30_truth_sidecar["dev_val_event_idx"], dtype=np.int64)
            self._sidecar_map = {int(e): pos for pos, e in enumerate(ev_ids.tolist())}

    def __len__(self) -> int:
        return max(1, math.ceil(len(self.indices) / self.batch_size))

    def _build_one_batch(self, idx_chunk: np.ndarray) -> dict[str, torch.Tensor]:
        raw = self.shard.get_batch(
            idx_chunk,
            max_pix=self.max_pix,
            max_bars=1 if self.use_scint_grid else self.max_bars,
            max_spec=self.max_spec,
            include_cal_grid=False,
            include_flanks=(not self.use_scint_grid),
            include_truth=self.include_truth,
        )
        if self.use_scint_grid:
            for drop_k in (
                "bar_station", "bar_view", "bar_idx", "bar_pe_sat", "bar_e_tobit_mev",
                "bar_is_sat", "bar_time_ns", "bar_flanks_pe", "bar_mask", "bar_true_edep_mev",
            ):
                raw.pop(drop_k, None)
            bsz = len(idx_chunk)
            _, full_g, full_lens = self.shard._gather_csr(self.shard["bar_indptr"], idx_chunk, max_len=None)
            pe_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32)
            time_grid = np.full((bsz, 2, 54, 40), -1.0, dtype=np.float32)
            tv_grid = np.zeros((bsz, 2, 54, 40), dtype=np.bool_)
            if len(full_g) > 0:
                ev_b = np.repeat(np.arange(bsz, dtype=np.int32), full_lens)
                st_b = np.asarray(self.shard["bar_station"][full_g], dtype=np.int32)
                vi_b = np.asarray(self.shard["bar_view_idx"][full_g], dtype=np.uint8)
                vw_b = ((vi_b >> 6) & 1).astype(np.int32)
                bi_b = (vi_b & 0x3F).astype(np.int32)
                pe_b = np.asarray(self.shard["bar_pe_sat"][full_g], dtype=np.float32)
                tm_b = np.asarray(self.shard["bar_time_ns"][full_g], dtype=np.float32)
                has_t = (pe_b >= 3.0) & np.isfinite(tm_b) & (tm_b >= 0.0)
                pe_grid[ev_b, vw_b, st_b, bi_b] = pe_b
                time_grid[ev_b, vw_b, st_b, bi_b] = np.where(has_t, tm_b, -1.0)
                tv_grid[ev_b, vw_b, st_b, bi_b] = has_t
            raw["scint_pe_grid"] = pe_grid
            raw["scint_time_grid"] = time_grid
            raw["scint_time_valid_grid"] = tv_grid

        if self.v_anchor_mm is not None:
            raw["v_anchor_mm"] = self.v_anchor_mm[idx_chunk]
        if self.has_si_obs is not None:
            raw["has_si_obs"] = self.has_si_obs[idx_chunk]
        if self.spec_feat is not None:
            raw["spec_feat"] = self.spec_feat[idx_chunk]
        if self.global_feat is not None:
            raw["global_feat"] = self.global_feat[idx_chunk]

        if self.include_truth and self.extra_sv_xyz is not None and "true_sv_xyz_mm" not in raw:
            raw["true_sv_xyz_mm"] = self.extra_sv_xyz[idx_chunk]

        # Optional r==11 Front30 truth sidecar attachment (STRICTLY for E2-I oracle or offline purity!)
        if self.include_truth and self.f30_truth_sidecar is not None and self._sidecar_map is not None:
            sc = self.f30_truth_sidecar
            bsz, l_p = raw["pix_plane"].shape
            p_orig = np.full((bsz, l_p), 4, dtype=np.int64)
            p_tid = np.zeros((bsz, l_p), dtype=np.int64)
            p_par = np.zeros((bsz, l_p), dtype=np.int64)
            sc_ip = sc["pix_indptr"]
            sc_o = sc["pix_origin"]
            sc_t = sc["pix_dom_tid"]
            sc_p = sc["pix_parent_tid"]
            for b_i, ev_i in enumerate(idx_chunk.tolist()):
                pos = self._sidecar_map.get(int(ev_i))
                if pos is None:
                    continue
                s0, s1 = int(sc_ip[pos]), int(sc_ip[pos + 1])
                cnt = min(l_p, s1 - s0)
                if cnt > 0:
                    p_orig[b_i, :cnt] = sc_o[s0 : s0 + cnt]
                    p_tid[b_i, :cnt] = sc_t[s0 : s0 + cnt]
                    p_par[b_i, :cnt] = sc_p[s0 : s0 + cnt]
            raw["pix_origin"] = p_orig
            raw["pix_dom_tid"] = p_tid
            raw["pix_parent_tid"] = p_par

        batch_t = _np_batch_to_torch_cpu(
            raw,
            bal_ht_weights=self.bal_ht_weights,
            idx_slice=idx_chunk,
            include_truth=self.include_truth,
        )
        if self.oracle_cache is not None and self._oracle_idx_map is not None:
            pos_arr = np.array([self._oracle_idx_map[int(e)] for e in idx_chunk.tolist()], dtype=np.int64)
            for k_c in ("trk_kin", "trk_ori", "trk_mask", "v_pv_mm", "v_sv_mm", "lcag_true", "pair_valid"):
                batch_t[f"oracle_{k_c}"] = torch.from_numpy(np.ascontiguousarray(self.oracle_cache[k_c][pos_arr]))
        return batch_t

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        order = self.indices.copy()
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch_counter * 1009)
            rng.shuffle(order)
            self.epoch_counter += 1

        chunks = [order[st : st + self.batch_size] for st in range(0, len(order), self.batch_size)]
        prefetch = 2
        with ThreadPoolExecutor(max_workers=2) as pool:
            q: deque = deque()
            next_sub = 0
            while next_sub < min(prefetch, len(chunks)):
                q.append(pool.submit(self._build_one_batch, chunks[next_sub]))
                next_sub += 1
            while q:
                fut = q.popleft()
                batch_out = fut.result()
                del fut
                if next_sub < len(chunks):
                    q.append(pool.submit(self._build_one_batch, chunks[next_sub]))
                    next_sub += 1
                yield batch_out


def _extract_meta_from_shard(shard: FastCSRShard, indices: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Load compact event-level metadata & NSBI routing observables for scorecard evaluation."""
    idx = np.arange(len(shard), dtype=np.int64) if indices is None else np.asarray(indices, dtype=np.int64)
    v_xyz = np.asarray(shard["vertex_xyz_mm"][idx], dtype=np.float32)
    scint_pe = np.asarray(shard["scint_pe_sum"][idx], dtype=np.float64)
    scint_front_pe = np.asarray(shard["scint_front_pe_sum"][idx], dtype=np.float64)
    pi0_em_frac = np.clip(scint_front_pe / np.maximum(scint_pe, 1.0), 0.0, 1.0).astype(np.float32)
    n_inbore = np.asarray(shard["n_inbore_tracks"][idx], dtype=np.int64)
    meta: dict[str, Any] = {
        "label_4": np.asarray(shard["label_4"][idx], dtype=np.int64),
        "label_7": np.asarray(shard["label_7"][idx], dtype=np.int64),
        "bg_proc_id": np.asarray(shard["bg_proc_id"][idx], dtype=np.int64),
        "charm_flag": np.asarray(shard["charm_flag"][idx], dtype=np.bool_),
        "is_w184": np.asarray(shard["is_w184"][idx], dtype=np.bool_),
        "regime_obs_id": np.asarray(shard["regime_obs_id"][idx], dtype=np.int64),
        "has_front30_obs": np.asarray(shard["has_front30_obs"][idx], dtype=np.bool_),
        "ht_weight": np.asarray(shard["ht_weight"][idx], dtype=np.float64) if "ht_weight" in shard else np.ones(len(idx), dtype=np.float64),
        "chunk_id": np.asarray(shard["chunk_id"][idx], dtype=np.int64),
        "init_e_gev": np.asarray(shard["init_e_gev"][idx], dtype=np.float32),
        "vertex_xyz_mm": v_xyz,
        "vertex_valid": np.all(np.isfinite(v_xyz), axis=1),
        "nsbi_obs": {
            "regime_obs_id": np.asarray(shard["regime_obs_id"][idx], dtype=np.int64),
            "n_inbore_muons": n_inbore,
            "n_inbore_tracks": n_inbore,
            "has_os_dimuon": np.asarray(shard["has_os_dimuon"][idx], dtype=np.bool_),
            "pi0_em_frac": pi0_em_frac,
            "lead_inbore_p_gev": np.asarray(shard["lead_inbore_p_gev"][idx], dtype=np.float32),
            "scint_pe_sum": scint_pe.astype(np.float32),
            "scint_front_pe_sum": scint_front_pe.astype(np.float32),
            "n_sat_bars": np.asarray(shard["n_sat_bars"][idx], dtype=np.int64),
        },
    }
    return meta


def _with_nsbi_pred_obs(
    meta: Mapping[str, Any],
    preds: Mapping[str, np.ndarray],
    *,
    use_tail_score: bool = True,
) -> dict[str, Any]:
    """Attach pure model-predicted routing observables (`tau_llr`, `charm_prob`, `has_prompt_e`)
    to a shallow copy of `meta["nsbi_obs"]` so `nsbi_atlas.fit_locked_router_config` &
    `assign_nsbi_channels_locked` receive all required keys with zero truth leakage.
    """
    out_meta = dict(meta)
    obs = dict(meta.get("nsbi_obs", {}))
    score_key = "s_np" if (use_tail_score and "s_np" in preds) else "s_tau"
    obs["tau_llr"] = np.asarray(preds[score_key], dtype=np.float64).reshape(-1)
    if "charm_logit" in preds:
        ch_l = np.clip(np.asarray(preds["charm_logit"], dtype=np.float64).reshape(-1), -30.0, 30.0)
        obs["charm_prob"] = 1.0 / (1.0 + np.exp(-ch_l))
    if "probs4" in preds:
        p4 = np.asarray(preds["probs4"], dtype=np.float64)
        obs["has_prompt_e"] = (p4[:, 0] >= 0.50)
    out_meta["nsbi_obs"] = obs
    return out_meta


def _build_e2_aux_loss_fn(rung_id: str, tracker_mode: str):
    """Return `extra_aux_loss_fn(out, batch)` wiring silicon tracking + LCAG + Topographs losses."""
    spec = E2_RUNG_SPECS[rung_id]
    use_lcag = bool(spec["use_lcag"])
    use_topo = bool(spec["use_topographs"])

    def _aux_fn(out: dict[str, torch.Tensor], batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        aux: dict[str, torch.Tensor] = {}
        si_sub = {k[3:]: v for k, v in out.items() if k.startswith("si_")}
        if "v_pv_mm" in si_sub and "trk_cl_idx" in si_sub:
            l_si, _ = compute_silicon_tracker_loss(
                si_sub, batch, mode=tracker_mode, include_pv_loss=False
            )
            aux["e2_track"] = l_si

        if use_lcag and "si_lcag_logits" in out:
            lcag_sub = {k[3:]: v for k, v in out.items() if k.startswith("si_lcag_")}
            topo_sub = (
                {k[3:]: v for k, v in out.items() if (k.startswith("si_parent_") or k == "si_topograph_event_emb")}
                if use_topo
                else None
            )
            l_lt, _ = compute_lcag_and_topograph_loss(
                lcag_sub,
                topo_sub,
                out["si_top_trk_cl_idx"],
                out["si_si_token_mask"],
                batch,
            )
            aux["e2_lcag_topo"] = l_lt
        return aux

    return _aux_fn


@torch.no_grad()
def evaluate_dev_val_front30_tracking_purity(
    model: Gen5E2MultimodalNet,
    val_shard: FastCSRShard,
    f30_sidecar: Mapping[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 128,
    max_pix: int = 2048,
    max_bars: int = 768,
    use_scint_grid: bool = False,
    v_anchor_mm: np.ndarray | None = None,
    has_si_obs: np.ndarray | None = None,
    spec_feat: np.ndarray | None = None,
    global_feat: np.ndarray | None = None,
) -> dict[str, float]:
    """Offline pure-inference audit of track purity, conversion rejection, IP pull & LCAG F1
    on all `8,540` `Dev-Val Front30_obs` events (`r == 11`). Truth sidecar NEVER enters `forward()`!
    """
    model.eval()
    f30_idx = np.asarray(f30_sidecar["dev_val_event_idx"], dtype=np.int64)
    sc_ip = f30_sidecar["pix_indptr"]
    sc_o = f30_sidecar["pix_origin"]
    sc_t = f30_sidecar["pix_dom_tid"]
    sc_p = f30_sidecar["pix_parent_tid"]

    # Pure-obs loader (ZERO truth in batch passed to model!)
    loader = FastPrefetchCSRLoader(
        val_shard,
        f30_idx,
        batch_size=batch_size,
        shuffle=False,
        max_pix=max_pix,
        max_bars=max_bars,
        max_spec=32,
        include_truth=False,
        use_scint_grid=use_scint_grid,
        v_anchor_mm=v_anchor_mm,
        has_si_obs=has_si_obs,
        spec_feat=spec_feat,
        global_feat=global_feat,
    )

    n_trk_tot = 0.0
    n_gated_tot = 0.0
    raw_strict_sum = 0.0
    raw_seg_sum = 0.0
    gated_strict_sum = 0.0
    gated_seg_sum = 0.0
    hf_tp = 0.0
    hf_pos = 0.0
    conv_tp = 0.0
    conv_pos = 0.0
    conv_pred_tot = 0.0
    ip_pulls_list: list[np.ndarray] = []

    lcag_tp = np.zeros(5, dtype=np.int64)
    lcag_fp = np.zeros(5, dtype=np.int64)
    lcag_fn = np.zeros(5, dtype=np.int64)
    has_lcag = False

    offset = 0
    for raw_b in loader:
        bsz = int(raw_b["pix_plane"].shape[0])
        l_p = int(raw_b["pix_plane"].shape[1])
        batch = {k: v.to(device, non_blocking=True) for k, v in raw_b.items()}

        # Strictly pure-observable forward!
        out = model(batch)
        si_sub = {k[3:]: v for k, v in out.items() if k.startswith("si_")}

        # Assemble post-inference truth tensors ONLY for offline metric evaluation
        p_orig = np.full((bsz, l_p), 4, dtype=np.int64)
        p_tid = np.zeros((bsz, l_p), dtype=np.int64)
        p_par = np.zeros((bsz, l_p), dtype=np.int64)
        for bi in range(bsz):
            pos = offset + bi
            s0, s1 = int(sc_ip[pos]), int(sc_ip[pos + 1])
            cnt = min(l_p, s1 - s0)
            if cnt > 0:
                p_orig[bi, :cnt] = sc_o[s0 : s0 + cnt]
                p_tid[bi, :cnt] = sc_t[s0 : s0 + cnt]
                p_par[bi, :cnt] = sc_p[s0 : s0 + cnt]
        offset += bsz

        t_orig = torch.from_numpy(p_orig).to(device)
        t_tid = torch.from_numpy(p_tid).to(device)
        t_par = torch.from_numpy(p_par).to(device)

        if "trk_cl_idx" in si_sub:
            from analysis.flavour.gen5.silicon_tracker import derive_tracklet_truth_targets

            tgt = derive_tracklet_truth_targets(
                si_sub["trk_cl_idx"],
                si_sub["trk_mask"],
                t_tid,
                t_orig,
                batch["pix_edep_mip"],
                batch["pix_valid"],
                pix_parent_tid=t_par,
            )
            vm = tgt["y_valid"]
            if vm.any():
                n_v = float(vm.sum().item())
                n_trk_tot += n_v
                raw_strict_sum += float(tgt["y_real_strict"][vm].sum().item())
                raw_seg_sum += float(tgt["y_real_seg"][vm].sum().item())

                w_r = si_sub["w_real"][vm]
                w_hf = si_sub["w_hf"][vm]
                p_c = si_sub["p_conv"][vm]
                keep = (w_r >= 0.50) & (p_c < 0.50)
                if keep.any():
                    n_gated_tot += float(keep.sum().item())
                    gated_strict_sum += float(tgt["y_real_strict"][vm][keep].sum().item())
                    gated_seg_sum += float(tgt["y_real_seg"][vm][keep].sum().item())

                y_hf = tgt["y_hf"][vm] > 0.5
                if y_hf.any():
                    hf_pos += float(y_hf.sum().item())
                    hf_tp += float((w_hf[y_hf] >= 0.40).sum().item())

                y_cv = tgt["y_conv"][vm] > 0.5
                c_pr = p_c >= 0.50
                conv_pos += float(y_cv.sum().item())
                conv_pred_tot += float(c_pr.sum().item())
                conv_tp += float((y_cv & c_pr).sum().item())

                pv_m = vm & (tgt["y_origin"] == 0)
                if pv_m.any():
                    pull = (si_sub["trk_d0_mm"][pv_m] / si_sub["trk_sigma_ip_mm"][pv_m].clamp_min(1e-3)).detach().cpu().numpy()
                    ip_pulls_list.append(pull)

        if "si_lcag_logits" in out and "si_top_trk_cl_idx" in out:
            has_lcag = True
            from analysis.flavour.gen5.weak_decay_lcag import derive_lcag_and_topograph_targets

            lt = derive_lcag_and_topograph_targets(
                out["si_top_trk_cl_idx"],
                out["si_si_token_mask"],
                t_tid,
                t_orig,
                batch["pix_edep_mip"],
                batch["pix_valid"],
                pix_parent_tid=t_par,
            )
            vmp = lt["y_lcag_valid"]
            if vmp.any():
                yt = lt["y_lcag"][vmp].detach().cpu().numpy()
                yp = out["si_lcag_logits"][vmp].argmax(dim=-1).detach().cpu().numpy()
                for c_id in range(5):
                    lcag_tp[c_id] += int(np.sum((yt == c_id) & (yp == c_id)))
                    lcag_fp[c_id] += int(np.sum((yt != c_id) & (yp == c_id)))
                    lcag_fn[c_id] += int(np.sum((yt == c_id) & (yp != c_id)))

    res: dict[str, float] = {
        "n_front30_events": float(len(f30_idx)),
        "n_tracks_eval": n_trk_tot,
        "n_tracks_gated": n_gated_tot,
        "raw_purity_strict_pct": 100.0 * raw_strict_sum / max(n_trk_tot, 1.0),
        "raw_purity_seg_pct": 100.0 * raw_seg_sum / max(n_trk_tot, 1.0),
        "gated_purity_strict_pct": 100.0 * gated_strict_sum / max(n_gated_tot, 1.0) if n_gated_tot > 0 else (100.0 * raw_strict_sum / max(n_trk_tot, 1.0)),
        "gated_purity_seg_pct": 100.0 * gated_seg_sum / max(n_gated_tot, 1.0) if n_gated_tot > 0 else (100.0 * raw_seg_sum / max(n_trk_tot, 1.0)),
        "hf_recall_pct": 100.0 * hf_tp / max(hf_pos, 1.0),
        "conv_rejection_pct": 100.0 * conv_tp / max(conv_pos, 1.0),
        "conv_precision_pct": 100.0 * conv_tp / max(conv_pred_tot, 1.0),
        "pv_ip_pull_p68": (
            float(np.quantile(np.concatenate(ip_pulls_list), 0.6827) / 1.5152)
            if ip_pulls_list
            else float("nan")
        ),
    }

    if has_lcag:
        f1_vals = []
        for c_id in range(1, 5):
            denom = 2 * int(lcag_tp[c_id]) + int(lcag_fp[c_id]) + int(lcag_fn[c_id])
            f1 = (2.0 * int(lcag_tp[c_id]) / denom) if denom > 0 else float("nan")
            res[f"lcag_f1_cls{c_id}"] = float(f1)
            if np.isfinite(f1) and (int(lcag_tp[c_id]) + int(lcag_fn[c_id])) > 0:
                f1_vals.append(float(f1))
        res["lcag_macro_f1"] = float(np.mean(f1_vals)) if f1_vals else 0.0
        res["lcag_weak_f1"] = res.get("lcag_f1_cls2", float("nan"))
        res["lcag_pv_f1"] = res.get("lcag_f1_cls1", float("nan"))

    return res


def run_single_deployable_rung(args: argparse.Namespace) -> dict[str, Any]:
    """Train, calibrate, verify Gate-A, and evaluate one deployable `(rung, seed)` on Dev-Val."""
    rung_id = str(args.rung)
    seed = int(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        _set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        print(f"[E2] Starting {rung_id} seed={seed} on {device} ({gpu_name}), epochs={args.epochs}, bs={args.batch_size}")

        geom = load_geometry_p0()
        sh_tr = open_fast_csr_shard("train80k", geom=geom)
        sh_sc = open_fast_csr_shard("dev_screen", geom=geom)
        sh_va = open_fast_csr_shard("dev_val", geom=geom)

        # Resolve audited E1-E calorimeter checkpoint (`auto` -> checkpoints/e1_e_s{seed}.pt)
        cal_ckpt_path: Path | None = None
        cal_ckpt_arg = str(getattr(args, "cal_ckpt", "auto")).strip()
        if cal_ckpt_arg.lower() not in ("", "none", "null"):
            if cal_ckpt_arg.lower() == "auto":
                cand = E2_CKPT_DIR / f"e1_e_s{seed}.pt"
                if not cand.is_file():
                    cand = E2_CKPT_DIR / "e1_e_s42.pt"
                if cand.is_file():
                    cal_ckpt_path = cand
            else:
                cal_ckpt_path = Path(cal_ckpt_arg)
        freeze_cal = not bool(getattr(args, "no_freeze_cal", False))
        use_scint_grid = cal_ckpt_path is not None

        # Precompute exact pure-observable PV anchors & normalized spec/global features (matching E1-E!)
        t_pre0 = time.time()
        tr_anc, tr_hsi = _precompute_shard_pv_anchors(sh_tr, geom)
        tr_sf, tr_gf = _precompute_shard_aux_features(sh_tr)
        sc_anc, sc_hsi = _precompute_shard_pv_anchors(sh_sc, geom)
        sc_sf, sc_gf = _precompute_shard_aux_features(sh_sc)
        va_anc, va_hsi = _precompute_shard_pv_anchors(sh_va, geom)
        va_sf, va_gf = _precompute_shard_aux_features(sh_va)
        print(
            f"[E2] Precomputed pure-obs anchors & aux features in {time.time() - t_pre0:.1f}s "
            f"(cal_ckpt={cal_ckpt_path}, freeze_cal={freeze_cal}, scint_grid={use_scint_grid})"
        )

        # Prepare training indices & within-class balanced HT weights
        n_tr = len(sh_tr)
        tr_idx = np.arange(n_tr, dtype=np.int64)
        if args.max_train_events > 0 and args.max_train_events < n_tr:
            rng = np.random.default_rng(seed)
            tr_idx = np.sort(rng.choice(n_tr, size=args.max_train_events, replace=False))
        bal_ht = compute_within_class_bal_ht_weights(
            np.asarray(sh_tr["ht_weight"], dtype=np.float64),
            np.asarray(sh_tr["label_4"], dtype=np.int64),
        )
        tr_sv_xyz = np.stack([
            np.asarray(sh_tr["true_sv_x_mm"], dtype=np.float32),
            np.asarray(sh_tr["true_sv_y_mm"], dtype=np.float32),
            np.asarray(sh_tr["true_sv_z_mm"], dtype=np.float32),
        ], axis=1)

        train_loader = FastPrefetchCSRLoader(
            sh_tr,
            tr_idx,
            batch_size=args.batch_size,
            shuffle=True,
            seed=seed,
            max_pix=args.max_pix,
            max_bars=args.max_bars,
            max_spec=32,
            include_truth=True,
            bal_ht_weights=bal_ht,
            extra_sv_xyz=tr_sv_xyz,
            use_scint_grid=use_scint_grid,
            v_anchor_mm=tr_anc,
            has_si_obs=tr_hsi,
            spec_feat=tr_sf,
            global_feat=tr_gf,
        )

        # Build Gen5E2MultimodalNet (with frozen audited E1-E CalorimeterDesat3DEncoder!)
        model = Gen5E2MultimodalNet(
            rung_id=rung_id,
            d_model=args.d_model,
            z_dim=args.z_dim,
            dropout=args.dropout,
            max_tracklets=args.max_tracklets,
            top_k_tokens=args.top_k_tokens,
            cal_ckpt_path=cal_ckpt_path,
            freeze_cal_encoder=freeze_cal,
        ).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[E2] Built {rung_id} model: {n_params/1e6:.2f}M total params ({n_train_params/1e6:.2f}M trainable)")

        # 1. Pre-train Gate-A truth invariance check: exact atol=0.0 on FULL Gen5E2MultimodalNet (CPU) + si_encoder (GPU)
        gate_loader = FastPrefetchCSRLoader(
            sh_tr,
            tr_idx[:8],
            batch_size=8,
            shuffle=False,
            max_pix=args.max_pix,
            max_bars=args.max_bars,
            max_spec=32,
            include_truth=False,
            use_scint_grid=use_scint_grid,
            v_anchor_mm=tr_anc,
            has_si_obs=tr_hsi,
            spec_feat=tr_sf,
            global_feat=tr_gf,
        )
        gate_batch_cpu = gate_loader._build_one_batch(tr_idx[:8])
        gate_batch = {k: v.to(device) for k, v in gate_batch_cpu.items()}
        model.to("cpu")
        gate_res_full = verify_gen5_truth_invariance(model, gate_batch_cpu, atol=0.0)
        model.to(device)
        gate_res_si = verify_gen5_truth_invariance(model.si_adapter_mod, gate_batch, atol=0.0)
        print(
            f"[E2] Pre-flight Gate-A truth invariance: full_model(CPU)={gate_res_full['max_abs_diff']} "
            f"si_encoder(GPU)={gate_res_si['max_abs_diff']}"
        )

        # 2. Train Stage-1 backbone + Head A via shared Phase-1 AMP + GradCapper harness
        train_cfg = Phase1TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=2e-4,
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=True,
            seed=seed,
            ratio_loss_weight=0.15,
            charm_loss_weight=0.18,
            pv_loss_weight=0.30,
            sv_loss_weight=0.12,
            aux_custom_weight=0.28,
            enable_default_sv_reg=False,
        )
        aux_fn = _build_e2_aux_loss_fn(rung_id, model.si_adapter_mod.tracker_mode)

        def _f30_primary_loss_fn(
            out_d: dict[str, torch.Tensor],
            b_d: Mapping[str, torch.Tensor],
        ) -> torch.Tensor | None:
            if "f30_logits7" not in out_d or "has_front30_obs" not in b_d:
                return None
            f30_w = b_d["has_front30_obs"].float()
            if not (f30_w > 0.5).any():
                return None
            y4_b = b_d["label_4"].long()
            y7_b = b_d["label_7"].long() if "label_7" in b_d else y4_b
            return 0.40 * menon_logit_adjusted_ce(
                out_d["f30_logits7"].float(),
                y7_b,
                marginal_7_to_4=True,
                label_4=y4_b,
                tau_adjust=0.0,
                sample_weight=f30_w,
            )

        tr_hist = train_phase1_rung(
            model,
            train_loader,
            device,
            cfg=train_cfg,
            extra_aux_loss_fn=aux_fn,
            extra_primary_loss_fn=_f30_primary_loss_fn,
            rung_name=f"{rung_id}_s{seed}",
        )
        print(f"[E2] Stage-1 finished in {tr_hist['elapsed_s']:.1f}s (amp={tr_hist['amp_dtype']})")

        # 3. Stage-2 Frozen-Backbone Head B (`SpectralNormNPHead L <= 2.0`, RU-KL-DRO + INFERNO)
        tr_eval_loader = FastPrefetchCSRLoader(
            sh_tr, tr_idx, batch_size=args.eval_batch_size, shuffle=False,
            max_pix=args.max_pix, max_bars=args.max_bars, max_spec=32, include_truth=False,
            use_scint_grid=use_scint_grid,
            v_anchor_mm=tr_anc, has_si_obs=tr_hsi, spec_feat=tr_sf, global_feat=tr_gf,
        )
        tr_preds = infer_phase1_model(model, tr_eval_loader, device, use_amp=True)
        _, head_b_hist = fit_frozen_head_b_on_train(
            model,
            tr_preds,
            label_4_train=np.asarray(sh_tr["label_4"][tr_idx], dtype=np.int64),
            ht_weight_train=np.asarray(sh_tr["ht_weight"][tr_idx], dtype=np.float32),
            bg_proc_id_train=np.asarray(sh_tr["bg_proc_id"][tr_idx], dtype=np.int64),
            device=device,
            enable_inferno=True,
            lambda_inferno=0.08,
        )
        del tr_preds
        gc.collect()

        # Post-training Gate-A truth invariance verification (atol == 0.0 on FULL model CPU + si_encoder GPU!)
        model.to("cpu")
        gate_post = verify_gen5_truth_invariance(model, gate_batch_cpu, atol=0.0)
        model.to(device)
        gate_post_si = verify_gen5_truth_invariance(model.si_adapter_mod, gate_batch, atol=0.0)
        print(
            f"[E2] Post-train Gate-A truth invariance: full_model(CPU)={gate_post['max_abs_diff']} "
            f"si_encoder(GPU)={gate_post_si['max_abs_diff']}"
        )

        # 4. Pure-Observable Inference on Full Dev-Screen (r==10) & Dev-Val (r==11)
        sc_idx = np.arange(len(sh_sc), dtype=np.int64)
        va_idx = np.arange(len(sh_va), dtype=np.int64)
        if args.max_eval_events > 0:
            sc_idx = sc_idx[: args.max_eval_events]
            va_idx = va_idx[: args.max_eval_events]

        sc_loader = FastPrefetchCSRLoader(
            sh_sc, sc_idx, batch_size=args.eval_batch_size, shuffle=False,
            max_pix=args.max_pix, max_bars=args.max_bars, max_spec=32, include_truth=False,
            use_scint_grid=use_scint_grid,
            v_anchor_mm=sc_anc, has_si_obs=sc_hsi, spec_feat=sc_sf, global_feat=sc_gf,
        )
        va_loader = FastPrefetchCSRLoader(
            sh_va, va_idx, batch_size=args.eval_batch_size, shuffle=False,
            max_pix=args.max_pix, max_bars=args.max_bars, max_spec=32, include_truth=False,
            use_scint_grid=use_scint_grid,
            v_anchor_mm=va_anc, has_si_obs=va_hsi, spec_feat=va_sf, global_feat=va_gf,
        )
        t_inf0 = time.time()
        sc_preds = infer_phase1_model(model, sc_loader, device, use_amp=True)
        va_preds = infer_phase1_model(model, va_loader, device, use_amp=True)
        print(f"[E2] Dev-Screen ({len(sc_idx)}) + Dev-Val ({len(va_idx)}) inference done in {time.time() - t_inf0:.1f}s")

        sc_meta = _extract_meta_from_shard(sh_sc, sc_idx)
        va_meta = _extract_meta_from_shard(sh_va, va_idx)

        # 5. Evaluate BOTH Head-A canonical s_tau and Head-B s_np via Universal 7-Group Scorecard
        eb_cal = EmpiricalBayesPVPullCalibrator()
        card = evaluate_rung_full_scorecard(
            screen_preds=sc_preds,
            screen_meta=_with_nsbi_pred_obs(sc_meta, sc_preds, use_tail_score=True),
            val_preds=va_preds,
            val_meta=_with_nsbi_pred_obs(va_meta, va_preds, use_tail_score=True),
            use_tail_score=True,
            eb_calibrator=eb_cal,
            n_boot=args.n_boot,
            seed=2026332 + seed,
        )
        eb_cal.apply_to_model(model.net)

        # Also check Head-A canonical s_tau score for clean comparison
        card_head_a = evaluate_rung_full_scorecard(
            screen_preds=sc_preds,
            screen_meta=_with_nsbi_pred_obs(sc_meta, sc_preds, use_tail_score=False),
            val_preds=va_preds,
            val_meta=_with_nsbi_pred_obs(va_meta, va_preds, use_tail_score=False),
            use_tail_score=False,
            eb_calibrator=eb_cal,
            n_boot=500,
            seed=2026332 + seed,
        )

        # 6. Offline Tracking Purity, Conversion Rejection, IP Pull & LCAG F1 on Dev-Val Front30_obs (8,540 ev)
        tracking_metrics: dict[str, float] = {}
        if DEV_VAL_FRONT30_TRUTH_PATH.is_file():
            with np.load(assert_unsealed_mc8588_path(DEV_VAL_FRONT30_TRUTH_PATH), allow_pickle=False) as zf:
                f30_sc = {k: zf[k] for k in zf.files}
            tracking_metrics = evaluate_dev_val_front30_tracking_purity(
                model, sh_va, f30_sc, device,
                batch_size=args.eval_batch_size, max_pix=args.max_pix, max_bars=args.max_bars,
                use_scint_grid=use_scint_grid,
                v_anchor_mm=va_anc, has_si_obs=va_hsi, spec_feat=va_sf, global_feat=va_gf,
            )
            print(
                f"[E2] Front30 tracking audit ({rung_id} s{seed}): "
                f"raw_pur={tracking_metrics.get('raw_purity_seg_pct', 0):.1f}% "
                f"gated_pur={tracking_metrics.get('gated_purity_seg_pct', 0):.1f}% "
                f"conv_rej={tracking_metrics.get('conv_rejection_pct', 0):.1f}% "
                f"ip_pull={tracking_metrics.get('pv_ip_pull_p68', float('nan')):.3f}"
            )

        # 7. Save compact prediction arrays (for exact paired McNemar / DeLong tests in aggregator)
        tag = f"{rung_id.lower().replace('-', '_')}_s{seed}"
        preds_path = out_dir / f"{tag}_preds.npz"
        np.savez_compressed(
            preds_path,
            screen_probs4=sc_preds["probs4"].astype(np.float32),
            screen_s_np=sc_preds["s_np"].astype(np.float32),
            screen_s_tau=sc_preds["s_tau"].astype(np.float32),
            val_probs4=va_preds["probs4"].astype(np.float32),
            val_s_np=va_preds["s_np"].astype(np.float32),
            val_s_tau=va_preds["s_tau"].astype(np.float32),
            val_charm_logit=va_preds["charm_logit"].astype(np.float32),
            val_v_pv_mm=va_preds["v_pv_mm"].astype(np.float32),
            val_scale_pv_mm=eb_cal.apply(va_preds["base_scale_pv_mm"], va_meta["regime_obs_id"]).astype(np.float32),
        )

        # Save model checkpoint
        ckpt_path = out_dir / f"{tag}.pt"
        torch.save(
            {
                "rung_id": rung_id,
                "seed": seed,
                "tracker_mode": model.si_adapter_mod.tracker_mode,
                "d_model": args.d_model,
                "z_dim": args.z_dim,
                "max_tracklets": args.max_tracklets,
                "top_k_tokens": args.top_k_tokens,
                "cal_ckpt_path": str(cal_ckpt_path) if cal_ckpt_path is not None else None,
                "freeze_cal_encoder": freeze_cal,
                "model_state_dict": model.state_dict(),
                "eb_multipliers": eb_cal.multipliers_.tolist(),
            },
            ckpt_path,
        )

        f30_g6 = card["group6_dual_track_regions"].get("Front30_obs", {})
        full_g6 = card["group6_dual_track_regions"].get("Full-Target", {})
        pv_f30 = card["group5_physics_reconstruction"].get("pv_9x9", {}).get("regions", {}).get("Front30_obs", {})
        pv_9x9 = card["group5_physics_reconstruction"].get("pv_9x9", {})

        summary = {
            "rung_id": rung_id,
            "seed": seed,
            "deployable": True,
            "non_deployable_oracle": False,
            "tracker_mode": model.si_adapter_mod.tracker_mode,
            "cal_ckpt_path": str(cal_ckpt_path) if cal_ckpt_path is not None else None,
            "freeze_cal_encoder": freeze_cal,
            "n_params": int(n_params),
            "gpu_name": gpu_name,
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "gate_a_truth_invariance_max_diff": float(gate_post["max_abs_diff"]),
            "train_history": tr_hist,
            "head_b_last_epoch": head_b_hist[-1] if head_b_hist else {},
            "tracking_purity_front30": tracking_metrics,
            "headline": {
                "Front30_obs_BA4_pct": f30_g6.get("ba4_pct"),
                "Front30_obs_NLL": f30_g6.get("nll"),
                "Front30_obs_Tau_at_1pct_FPR_pct": f30_g6.get("tau_at_1pct_fpr_pct"),
                "Front30_obs_Tau_at_0p1pct_FPR_pct": f30_g6.get("tau_at_0p1pct_fpr_pct"),
                "Front30_obs_Tau_vs_W184_Charm_AUROC": f30_g6.get("Tau_vs_W184_Charm_AUROC"),
                "Front30_obs_Charm_Head_AUROC": f30_g6.get("Charm_Head_AUROC"),
                "Front30_obs_PV_XY_median_mm": pv_f30.get("median_d_xy_mm"),
                "Front30_obs_PV_abs_dZ_median_mm": pv_f30.get("median_abs_dz_mm"),
                "Full_Target_BA4_pct": full_g6.get("ba4_pct"),
                "Full_Target_NLL": full_g6.get("nll"),
                "Full_Target_Tau_at_1pct_FPR_pct": full_g6.get("tau_at_1pct_fpr_pct"),
                "Full_Target_Tau_at_0p1pct_FPR_pct": full_g6.get("tau_at_0p1pct_fpr_pct"),
                "Full_Target_Tau_vs_W184_Charm_AUROC": full_g6.get("Tau_vs_W184_Charm_AUROC"),
                "HeadA_Full_Tau_at_1pct_FPR_pct": card_head_a["group6_dual_track_regions"].get("Full-Target", {}).get("tau_at_1pct_fpr_pct"),
                "HeadA_F30_Tau_at_1pct_FPR_pct": card_head_a["group6_dual_track_regions"].get("Front30_obs", {}).get("tau_at_1pct_fpr_pct"),
                "pv_pulls_in_band": f"{pv_9x9.get('n_pulls_in_band', 0)}/{pv_9x9.get('n_pulls_evaluated', 0)}",
                "pv_pulls_passed_9_of_9": bool(pv_9x9.get("passed_9_of_9", False)),
                "z0_sys_4regime_plus_cr": card["group7_matched_sys_nsbi"].get("z0_sys_4regime_plus_cr"),
            },
            "scorecard": card,
            "scorecard_head_a": card_head_a,
            "preds_path": str(preds_path),
            "ckpt_path": str(ckpt_path),
        }
        res_path = out_dir / f"{tag}.json"
        _write_json(res_path, summary)
        print(f"[E2] DONE {rung_id} s{seed} in {summary['wall_time_s']:.1f}s -> {res_path}")
        print(f"[E2] Headline: {json.dumps(summary['headline'], indent=2)}")
        return summary


def run_e2i_oracle(args: argparse.Namespace) -> dict[str, Any]:
    """`E2-I` NON-DEPLOYABLE DIAGNOSTIC ORACLE on `Dev-Val Front30_obs` (`8,540` events)."""
    seed = int(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        _set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[E2-I ORACLE] Starting NON-DEPLOYABLE silicon ceiling diagnostic (seed={seed}) on {device}")

        sh_tr = open_fast_csr_shard("train80k")
        sh_va = open_fast_csr_shard("dev_val")
        with np.load(assert_unsealed_mc8588_path(DEV_VAL_FRONT30_TRUTH_PATH), allow_pickle=False) as zf:
            f30_sc = {k: zf[k] for k in zf.files}

        # Train E2-I oracle specifically on all 36,312 Front30_obs events in train80k!
        f30_tr_idx = np.flatnonzero(np.asarray(sh_tr["has_front30_obs"], dtype=bool))
        bal_ht = compute_within_class_bal_ht_weights(
            np.asarray(sh_tr["ht_weight"], dtype=np.float64),
            np.asarray(sh_tr["label_4"], dtype=np.int64),
        )
        tr_sv_xyz = np.stack([
            np.asarray(sh_tr["true_sv_x_mm"], dtype=np.float32),
            np.asarray(sh_tr["true_sv_y_mm"], dtype=np.float32),
            np.asarray(sh_tr["true_sv_z_mm"], dtype=np.float32),
        ], axis=1)

        # Split train80k Front30 into 90% oracle train + 10% oracle screen (for symmetric temp cal)
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(f30_tr_idx))
        n_sc_or = max(2000, int(0.10 * len(f30_tr_idx)))
        or_sc_idx = np.sort(f30_tr_idx[perm[:n_sc_or]])
        or_tr_idx = np.sort(f30_tr_idx[perm[n_sc_or:]])

        model = Gen5E2MultimodalNet(
            rung_id="E2-I",
            d_model=args.d_model,
            z_dim=args.z_dim,
            dropout=args.dropout,
            top_k_tokens=args.top_k_tokens,
            acknowledge_non_deployable_oracle=True,
        ).to(device)

        # Precompute exact truth-grouped tracks & flavour-blind LCAG ONCE on CPU so 15 epochs run 100% on GPU!
        def _precompute_oracle_cache(
            shard_obj: FastCSRShard,
            ev_indices: np.ndarray,
            sidecar: Mapping[str, np.ndarray] | None = None,
            label_tag: str = "split",
        ) -> dict[str, np.ndarray]:
            t_p0 = time.time()
            ev_indices = np.asarray(ev_indices, dtype=np.int64)
            n_tot = len(ev_indices)
            k_m = int(args.top_k_tokens)
            out_c = {
                "event_idx": ev_indices,
                "trk_kin": np.zeros((n_tot, k_m, 14), dtype=np.float32),
                "trk_ori": np.full((n_tot, k_m), 4, dtype=np.int64),
                "trk_mask": np.zeros((n_tot, k_m), dtype=np.bool_),
                "v_pv_mm": np.zeros((n_tot, 3), dtype=np.float32),
                "v_sv_mm": np.zeros((n_tot, 3), dtype=np.float32),
                "lcag_true": np.zeros((n_tot, k_m, k_m), dtype=np.int64),
                "pair_valid": np.zeros((n_tot, k_m, k_m), dtype=np.bool_),
            }
            tmp_loader = FastPrefetchCSRLoader(
                shard_obj, ev_indices, batch_size=256, shuffle=False,
                max_pix=args.max_pix, max_bars=64, max_spec=4,
                include_truth=True, f30_truth_sidecar=sidecar,
            )
            orc_enc = model.si_adapter_mod.oracle_enc
            assert orc_enc is not None
            pos_cur = 0
            for bt in tmp_loader:
                bsz_c = int(bt["pix_plane"].shape[0])
                tr_c = orc_enc._extract_truth_tracks_batch(
                    bt["pix_xyz_mm"], bt["pix_plane"], bt["pix_edep_mip"], bt["pix_valid"],
                    bt["pix_dom_tid"], bt["pix_origin"], bt["cal_start_xyz_mm"],
                    pix_parent_tid=bt.get("pix_parent_tid"),
                )
                for k_c in ("trk_kin", "trk_ori", "trk_mask", "v_pv_mm", "v_sv_mm", "lcag_true", "pair_valid"):
                    out_c[k_c][pos_cur : pos_cur + bsz_c] = tr_c[k_c].cpu().numpy()
                pos_cur += bsz_c
            print(f"[E2-I ORACLE] Precomputed {n_tot} {label_tag} truth tracks in {time.time() - t_p0:.1f}s")
            return out_c

        f30_va_idx = np.asarray(f30_sc["dev_val_event_idx"], dtype=np.int64)
        tr_oracle_cache = _precompute_oracle_cache(sh_tr, f30_tr_idx, sidecar=None, label_tag="train80k_Front30")
        va_oracle_cache = _precompute_oracle_cache(sh_va, f30_va_idx, sidecar=f30_sc, label_tag="DevVal_Front30")

        tr_loader = FastPrefetchCSRLoader(
            sh_tr, or_tr_idx, batch_size=args.batch_size, shuffle=True, seed=seed,
            max_pix=64, max_bars=args.max_bars, max_spec=32,
            include_truth=True, bal_ht_weights=bal_ht, extra_sv_xyz=tr_sv_xyz,
            oracle_cache=tr_oracle_cache,
        )

        cfg = Phase1TrainConfig(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=2e-4,
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=True,
            seed=seed,
            pv_loss_weight=0.25,
        )
        tr_hist = train_phase1_rung(model, tr_loader, device, cfg=cfg, rung_name=f"E2-I_oracle_s{seed}")
        print(f"[E2-I ORACLE] Stage-1 finished in {tr_hist['elapsed_s']:.1f}s (amp={tr_hist['amp_dtype']})")

        # Inference on oracle-screen (train80k held-out 10% Front30) & Dev-Val Front30_obs (8,540 events)
        sc_loader = FastPrefetchCSRLoader(
            sh_tr, or_sc_idx, batch_size=args.eval_batch_size, shuffle=False,
            max_pix=64, max_bars=args.max_bars, max_spec=32,
            include_truth=True, bal_ht_weights=bal_ht,
            oracle_cache=tr_oracle_cache,
        )
        va_loader = FastPrefetchCSRLoader(
            sh_va, f30_va_idx, batch_size=args.eval_batch_size, shuffle=False,
            max_pix=64, max_bars=args.max_bars, max_spec=32,
            include_truth=True, f30_truth_sidecar=f30_sc,
            oracle_cache=va_oracle_cache,
        )

        sc_preds = infer_phase1_model(model, sc_loader, device, use_amp=True)
        va_preds = infer_phase1_model(model, va_loader, device, use_amp=True)

        sc_meta = _extract_meta_from_shard(sh_tr, or_sc_idx)
        va_meta = _extract_meta_from_shard(sh_va, f30_va_idx)

        card = evaluate_rung_full_scorecard(
            screen_preds=sc_preds,
            screen_meta=_with_nsbi_pred_obs(sc_meta, sc_preds, use_tail_score=False),
            val_preds=va_preds,
            val_meta=_with_nsbi_pred_obs(va_meta, va_preds, use_tail_score=False),
            use_tail_score=False,
            n_boot=args.n_boot,
            seed=2026332 + seed,
        )

        f30_g6 = card["group6_dual_track_regions"].get("Front30_obs", {})
        pv_f30 = card["group5_physics_reconstruction"].get("pv_9x9", {}).get("regions", {}).get("Front30_obs", {})
        preds_path = out_dir / f"e2_i_oracle_s{seed}_preds.npz"
        np.savez_compressed(
            preds_path,
            screen_probs4=sc_preds["probs4"].astype(np.float32),
            screen_s_tau=sc_preds["s_tau"].astype(np.float32),
            val_probs4=va_preds["probs4"].astype(np.float32),
            val_s_tau=va_preds["s_tau"].astype(np.float32),
            val_charm_logit=va_preds["charm_logit"].astype(np.float32),
            val_v_pv_mm=va_preds["v_pv_mm"].astype(np.float32),
            f30_dev_val_event_idx=f30_va_idx,
        )

        summary = {
            "rung_id": "E2-I",
            "seed": seed,
            "deployable": False,
            "non_deployable_oracle": True,
            "tracker_mode": "mc_truth_dom_tid_and_lcag_oracle",
            "n_front30_val_events": int(len(f30_va_idx)),
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "tracking_purity_front30": {"gated_purity_strict_pct": 100.0, "gated_purity_seg_pct": 100.0, "lcag_macro_f1": 1.0},
            "headline": {
                "Front30_obs_BA4_pct": f30_g6.get("ba4_pct"),
                "Front30_obs_NLL": f30_g6.get("nll"),
                "Front30_obs_Tau_at_1pct_FPR_pct": f30_g6.get("tau_at_1pct_fpr_pct"),
                "Front30_obs_Tau_at_0p1pct_FPR_pct": f30_g6.get("tau_at_0p1pct_fpr_pct"),
                "Front30_obs_Tau_vs_W184_Charm_AUROC": f30_g6.get("Tau_vs_W184_Charm_AUROC"),
                "Front30_obs_Charm_Head_AUROC": f30_g6.get("Charm_Head_AUROC"),
                "Front30_obs_PV_XY_median_mm": pv_f30.get("median_d_xy_mm"),
                "Front30_obs_PV_abs_dZ_median_mm": pv_f30.get("median_abs_dz_mm"),
            },
            "scorecard": card,
            "train_history": tr_hist,
            "preds_path": str(preds_path),
        }
        res_path = out_dir / f"e2_i_oracle_s{seed}.json"
        _write_json(res_path, summary)
        print(f"[E2-I ORACLE] DONE in {summary['wall_time_s']:.1f}s -> {res_path}")
        print(f"[E2-I ORACLE] Headline: {json.dumps(summary['headline'], indent=2)}")
        return summary


def _paired_front30_and_full_comparison(
    preds_a_path: Path,
    preds_b_path: Path,
    sc_meta: Mapping[str, np.ndarray],
    va_meta: Mapping[str, np.ndarray],
    *,
    n_boot: int = 1000,
) -> dict[str, Any]:
    """Compute exact paired McNemar, paired DeLong (`Tau_vs_W184_Charm` on 639 tau vs 581 W184 charm!),
    and chunk-cluster bootstrap comparisons on BOTH `Full-Target` and `Front30_obs`.
    """
    with np.load(preds_a_path) as za, np.load(preds_b_path) as zb:
        pa_sc, pa_va = za["screen_probs4"], za["val_probs4"]
        pb_sc, pb_va = zb["screen_probs4"], zb["val_probs4"]
        sa_sc, sa_va = za["screen_s_np"], za["val_s_np"]
        sb_sc, sb_va = zb["screen_s_np"], zb["val_s_np"]

    full_cmp = compare_models_paired(
        probs4_screen_a=pa_sc, probs4_val_a=pa_va,
        probs4_screen_b=pb_sc, probs4_val_b=pb_va,
        labels_screen=sc_meta["label_4"], labels_val=va_meta["label_4"],
        has_charm_val=va_meta["charm_flag"], is_w184_val=va_meta["is_w184"],
        chunk_ids_val=va_meta["chunk_id"],
        weights_screen=sc_meta["ht_weight"], weights_val=va_meta["ht_weight"],
        n_boot=n_boot,
    )

    # Also run paired McNemar & DeLong directly on Head B `s_np` on Full-Target (matching scorecard headline!)
    y_sc_all = sc_meta["label_4"]
    y_va_all = va_meta["label_4"]
    bg_sc_all = y_sc_all != 2
    sig_va_all = y_va_all == 2
    w_sc_all = sc_meta["ht_weight"]
    mcnemar_full_snp: dict[str, Any] = {}
    for af in (0.01, 0.001):
        ta = weighted_upper_tail_threshold(sa_sc[bg_sc_all], af, weights_bg=w_sc_all[bg_sc_all])
        tb = weighted_upper_tail_threshold(sb_sc[bg_sc_all], af, weights_bg=w_sc_all[bg_sc_all])
        pa_h = sa_va[sig_va_all] > ta
        pb_h = sb_va[sig_va_all] > tb
        mc = paired_mcnemar_exact(pa_h, pb_h)
        mc["tpr_a_pct"] = float(100.0 * np.mean(pa_h))
        mc["tpr_b_pct"] = float(100.0 * np.mean(pb_h))
        mc["delta_tpr_pp"] = float(mc["tpr_b_pct"] - mc["tpr_a_pct"])
        mcnemar_full_snp[f"fpr_{af:g}"] = mc
    m_ch_all = sig_va_all | ((~sig_va_all) & va_meta["charm_flag"] & va_meta["is_w184"])
    full_cmp["paired_mcnemar_s_np"] = mcnemar_full_snp
    full_cmp["paired_delong_s_np_tau_vs_w184_charm"] = paired_delong_test(
        sa_va[m_ch_all], sb_va[m_ch_all], sig_va_all[m_ch_all].astype(np.int64)
    )
    full_cmp["paired_delong_s_np_global_auroc"] = paired_delong_test(
        sa_va, sb_va, sig_va_all.astype(np.int64)
    )

    # Front30_obs paired comparison using Head B `s_np` (exact 639 tau vs 581 W184 charm!)
    f30_sc = sc_meta["regime_obs_id"] == 0
    f30_va = va_meta["regime_obs_id"] == 0
    y_sc_f = sc_meta["label_4"][f30_sc]
    y_va_f = va_meta["label_4"][f30_va]
    hc_va_f = va_meta["charm_flag"][f30_va]
    w74_va_f = va_meta["is_w184"][f30_va]
    w_sc_f = sc_meta["ht_weight"][f30_sc]

    sa_scf, sa_vaf = sa_sc[f30_sc], sa_va[f30_va]
    sb_scf, sb_vaf = sb_sc[f30_sc], sb_va[f30_va]
    bg_scf = y_sc_f != 2
    sig_vaf = y_va_f == 2

    mcnemar_f30: dict[str, Any] = {}
    for af in (0.01, 0.001):
        thr_a = weighted_upper_tail_threshold(sa_scf[bg_scf], af, weights_bg=w_sc_f[bg_scf])
        thr_b = weighted_upper_tail_threshold(sb_scf[bg_scf], af, weights_bg=w_sc_f[bg_scf])
        pa_hit = sa_vaf[sig_vaf] > thr_a
        pb_hit = sb_vaf[sig_vaf] > thr_b
        mc = paired_mcnemar_exact(pa_hit, pb_hit)
        mc["tpr_a_pct"] = float(100.0 * np.mean(pa_hit))
        mc["tpr_b_pct"] = float(100.0 * np.mean(pb_hit))
        mc["delta_tpr_pp"] = float(mc["tpr_b_pct"] - mc["tpr_a_pct"])
        mcnemar_f30[f"fpr_{af:g}"] = mc

    m_ch_f = sig_vaf | ((~sig_vaf) & hc_va_f & w74_va_f)
    delong_f30_charm = paired_delong_test(
        sa_vaf[m_ch_f], sb_vaf[m_ch_f], sig_vaf[m_ch_f].astype(np.int64)
    )
    delong_f30_global = paired_delong_test(
        sa_vaf, sb_vaf, sig_vaf.astype(np.int64)
    )

    return {
        "full_target_paired": full_cmp,
        "front30_obs_paired": {
            "n_front30_val": int(np.sum(f30_va)),
            "n_front30_tau": int(np.sum(sig_vaf)),
            "n_front30_w184_bg_charm": int(np.sum((~sig_vaf) & hc_va_f & w74_va_f)),
            "paired_mcnemar_s_np": mcnemar_f30,
            "paired_delong_tau_vs_w184_charm": delong_f30_charm,
            "paired_delong_global_auroc": delong_f30_global,
        },
    }


def aggregate_e2_ladder(args: argparse.Namespace) -> dict[str, Any]:
    """Merge all `E2-A..I` runs, compute paired tests, render MaskFormer Go/Kill verdict,
    copy winning deployable checkpoint, and write `e2_ladder_results.json`.
    """
    runs_dir = Path(args.runs_dir)
    out_json = Path(args.output_json)
    E2_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        sh_sc = open_fast_csr_shard("dev_screen")
        sh_va = open_fast_csr_shard("dev_val")
        sc_meta = _extract_meta_from_shard(sh_sc)
        va_meta = _extract_meta_from_shard(sh_va)

        per_rung_seeds: dict[str, list[dict[str, Any]]] = {}
        for rung in DEPLOYABLE_RUNGS:
            tag_pref = rung.lower().replace("-", "_")
            for p in sorted(runs_dir.glob(f"{tag_pref}_s*.json")):
                per_rung_seeds.setdefault(rung, []).append(json.loads(p.read_text()))

        oracle_runs = [json.loads(p.read_text()) for p in sorted(runs_dir.glob("e2_i_oracle_s*.json"))]
        if oracle_runs:
            per_rung_seeds["E2-I"] = oracle_runs

        rung_summaries: dict[str, Any] = {}
        best_rung: str | None = None
        best_score = -1e9
        best_ckpt_src: Path | None = None

        for rung in ALL_E2_RUNGS:
            runs = per_rung_seeds.get(rung, [])
            if not runs:
                continue
            hl_keys = sorted(runs[0].get("headline", {}).keys())
            mean_hl: dict[str, Any] = {}
            std_hl: dict[str, Any] = {}
            for k in hl_keys:
                vals = [r["headline"].get(k) for r in runs]
                if all(isinstance(v, (int, float)) and not isinstance(v, bool) and v is not None and math.isfinite(float(v)) for v in vals):
                    arr = np.asarray(vals, dtype=np.float64)
                    mean_hl[k] = float(np.mean(arr))
                    std_hl[k] = float(np.std(arr, ddof=0))
                else:
                    mean_hl[k] = vals[0]

            # Aggregate tracking purity metrics across seeds
            tp_keys = sorted(runs[0].get("tracking_purity_front30", {}).keys())
            mean_tp: dict[str, float] = {}
            for k in tp_keys:
                vals = [r.get("tracking_purity_front30", {}).get(k) for r in runs]
                finite_v = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
                if finite_v:
                    mean_tp[k] = float(np.mean(finite_v))

            rung_summaries[rung] = {
                "rung_id": rung,
                "deployable": bool(runs[0].get("deployable", True)),
                "non_deployable_oracle": bool(runs[0].get("non_deployable_oracle", False)),
                "n_seeds": len(runs),
                "seeds": [int(r["seed"]) for r in runs],
                "headline_mean": mean_hl,
                "headline_std": std_hl,
                "tracking_purity_front30_mean": mean_tp,
                "per_seed": runs,
            }

            if rung in DEPLOYABLE_RUNGS:
                # Composite deployable selection score prioritizing Front30 Tau@1% + Tau_vs_Charm + Full Tau@1%
                f30_t1 = float(mean_hl.get("Front30_obs_Tau_at_1pct_FPR_pct") or 0.0)
                f30_ch = float(mean_hl.get("Front30_obs_Tau_vs_W184_Charm_AUROC") or 0.0)
                full_t1 = float(mean_hl.get("Full_Target_Tau_at_1pct_FPR_pct") or 0.0)
                comp = f30_t1 + 40.0 * f30_ch + 0.5 * full_t1
                if comp > best_score:
                    best_score = comp
                    best_rung = rung
                    # Pick seed with highest Front30 Tau@1%
                    best_seed_run = max(
                        runs,
                        key=lambda r: float(r["headline"].get("Front30_obs_Tau_at_1pct_FPR_pct") or -1.0),
                    )
                    if "ckpt_path" in best_seed_run and Path(best_seed_run["ckpt_path"]).is_file():
                        best_ckpt_src = Path(best_seed_run["ckpt_path"])

        # Key paired comparisons on seed 42 (canonical matched seed across all rungs)
        def _pred_path(r_id: str, seed_pref: int = 42) -> Path | None:
            runs = per_rung_seeds.get(r_id, [])
            for r in runs:
                if int(r["seed"]) == seed_pref and Path(r["preds_path"]).is_file():
                    return Path(r["preds_path"])
            if runs and Path(runs[0]["preds_path"]).is_file():
                return Path(runs[0]["preds_path"])
            return None

        paired_tests: dict[str, Any] = {}
        pairs_to_test = [
            ("E2-A", "E2-B"),
            ("E2-B", "E2-C"),
            ("E2-C", "E2-D"),
            ("E2-D", "E2-E"),
            ("E2-E", "E2-F"),  # Hard MaskFormer Kill Gate!
            ("E2-E", "E2-G"),
            ("E2-G", "E2-H"),
            ("E2-A", "E2-E"),
            ("E2-A", "E2-H"),
        ]
        for ra, rb in pairs_to_test:
            pa, pb = _pred_path(ra), _pred_path(rb)
            if pa is not None and pb is not None:
                paired_tests[f"{rb}_vs_{ra}"] = _paired_front30_and_full_comparison(
                    pa, pb, sc_meta, va_meta, n_boot=1000
                )

        # Explicit Hard Kill Gate Verdict on MaskFormer (`E2-F` vs `E2-E`)
        mf_verdict: dict[str, Any] = {"evaluated": False}
        if "E2-E" in rung_summaries and "E2-F" in rung_summaries:
            e_t1 = float(rung_summaries["E2-E"]["headline_mean"].get("Front30_obs_Tau_at_1pct_FPR_pct") or 0.0)
            f_t1 = float(rung_summaries["E2-F"]["headline_mean"].get("Front30_obs_Tau_at_1pct_FPR_pct") or 0.0)
            delta_pp = f_t1 - e_t1
            e_ch = float(rung_summaries["E2-E"]["headline_mean"].get("Front30_obs_Tau_vs_W184_Charm_AUROC") or 0.0)
            f_ch = float(rung_summaries["E2-F"]["headline_mean"].get("Front30_obs_Tau_vs_W184_Charm_AUROC") or 0.0)
            e_pv = float(rung_summaries["E2-E"]["headline_mean"].get("Front30_obs_PV_XY_median_mm") or 99.0)
            f_pv = float(rung_summaries["E2-F"]["headline_mean"].get("Front30_obs_PV_XY_median_mm") or 99.0)
            p_mc = (
                paired_tests.get("E2-F_vs_E2-E", {})
                .get("front30_obs_paired", {})
                .get("paired_mcnemar_s_np", {})
                .get("fpr_0.01", {})
                .get("p_value_exact")
            )
            passed_gate = bool(delta_pp >= 2.0)
            mf_verdict = {
                "evaluated": True,
                "gate_rule": "KEEP MaskFormer (E2-F) iff Front30_obs Tau@1% FPR beats E2-E by >= +2.0 pp; else KILL.",
                "E2_E_Front30_Tau_at_1pct_pct": e_t1,
                "E2_F_Front30_Tau_at_1pct_pct": f_t1,
                "delta_Front30_Tau_at_1pct_pp": delta_pp,
                "paired_mcnemar_p_value_s42": p_mc,
                "E2_E_Front30_Charm_AUROC": e_ch,
                "E2_F_Front30_Charm_AUROC": f_ch,
                "E2_E_Front30_PV_XY_mm": e_pv,
                "E2_F_Front30_PV_XY_mm": f_pv,
                "verdict": "KEEP_MASKFORMER" if passed_gate else "KILL_MASKFORMER",
            }

        # Copy winning deployable checkpoint into phase1/checkpoints/
        winning_ckpt_dst: str | None = None
        if best_ckpt_src is not None and best_ckpt_src.is_file():
            dst = E2_CKPT_DIR / f"best_e2_{best_rung.lower().replace('-', '_')}.pt"
            shutil.copy2(best_ckpt_src, dst)
            winning_ckpt_dst = str(dst)

        payload = {
            "stage": 332,
            "ladder": "E2_particle_identity_tracking_and_weak_decay_lcag",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "dev_val_front30_counts": {
                "n_front30_obs": int(np.sum(va_meta["regime_obs_id"] == 0)),
                "n_front30_tau": int(np.sum((va_meta["regime_obs_id"] == 0) & (va_meta["label_4"] == 2))),
                "n_front30_w184_bg_charm": int(np.sum((va_meta["regime_obs_id"] == 0) & (va_meta["label_4"] != 2) & va_meta["charm_flag"] & va_meta["is_w184"])),
            },
            "rungs": rung_summaries,
            "paired_tests": paired_tests,
            "maskformer_hard_kill_gate": mf_verdict,
            "winning_deployable_rung": best_rung,
            "winning_checkpoint_path": winning_ckpt_dst,
        }
        _write_json(out_json, payload)
        print(f"[E2 AGG] Wrote {out_json} (rungs={sorted(rung_summaries.keys())}, winner={best_rung}, MaskFormer={mf_verdict.get('verdict')})")
        return payload


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gen5 Phase 1 E2-A..I Silicon Tracking & LCAG Ladder Runner")
    p.add_argument("--mode", choices=("run_one", "run_oracle", "aggregate"), required=True)
    p.add_argument("--rung", choices=DEPLOYABLE_RUNGS, default="E2-E")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--z-dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--max-pix", type=int, default=2048)
    p.add_argument("--max-bars", type=int, default=768)
    p.add_argument("--max-tracklets", type=int, default=96)
    p.add_argument("--top-k-tokens", type=int, default=20)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--max-train-events", type=int, default=0)
    p.add_argument("--max-eval-events", type=int, default=0)
    p.add_argument("--cal-ckpt", type=str, default="auto")
    p.add_argument("--no-freeze-cal", action="store_true")
    p.add_argument("--out-dir", type=str, default=str(E2_RUNS_DIR))
    p.add_argument("--runs-dir", type=str, default=str(E2_RUNS_DIR))
    p.add_argument("--output-json", type=str, default=str(E2_RESULTS_JSON))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "run_one":
        run_single_deployable_rung(args)
    elif args.mode == "run_oracle":
        run_e2i_oracle(args)
    elif args.mode == "aggregate":
        aggregate_e2_ladder(args)


if __name__ == "__main__":
    main()
