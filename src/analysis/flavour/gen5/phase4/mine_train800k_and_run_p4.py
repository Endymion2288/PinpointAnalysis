"""Stage 335 Phase 4 (`Steps 4A + 4B + 4C`): 800k HT Miner, Step 4B Probes & Pre-Holdout Freeze CLI.

Implements `stage335_phase4_engineering_spec.md` §3 strictly under `Gen5SealAuditGuard`:
  - **Strict Blinding (`allow_untouched_holdout=False`)**: Official Bonn `Pinpoint_G4` `MC 10085-10088`
    `r_mod20 <= 14` ONLY (`train400k`/`train800k` strictly `r in 0..9`, `dev_screen r == 10`,
    `dev_val r == 11`). STRICT STOP AT STEP 4C: ZERO reads/touches of `Dev-Holdout (r == 15)`,
    `Cal-A (16..17)`, `Cut-B (18..19)`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`, or `v6_clean_v3`.
  - **5 Unified CLI Modes (`--mode`)**:
      1. `mine_800k`: Reuses `cache/pass1_dev_train_scores.parquet` (ZERO Pass-1 GPU rerun!) via
         `polars 0.18.13` to extract exact `800,000` `r in 0..9` events (`100%` of `229,986` tau +
         `100%` of `86,112` F30 + `100%` of `2,088` Int150 + `100%` of `335,431` Top-15% bg + bulk bg,
         dropping `bar_flank_*`, `<= 9.5 GiB` EOS, exact HT closure `< 1e-4` & `rn_log_u7 Gate-A == 0.0`).
      2. `step4a_closure`: Runs `RegimeSimplexBlender` + `MonotoneISplineCARLCalibrator` + `5x5`
         `PostHocSallyRegressor` + `dbbdb51->48a9e3d` 5-syst `Stress400` + `5/5` ATLAS NSBI Gates +
         `2,000` Wilks toys + `500` Hermans SBC + dual `Dev-Val MC-yield` & `Physical 2t HL-LHC Z0_sys,2t`
         on existing `E4-E(s42,s43,s44) + E4-F(s42,s43)` runs -> `phase4/phase4_step4a_closure.json`.
      3. `run_e4g`: Trains 1-seed `800k` `RN-LA` saturation probe (`E4-G s42`, `epochs=8, cal_warmup=1`,
         `bs=128, lr=1.5e-3`) -> `phase4/runs/e4_g_s42.{json,pt,_preds.npz}`.
      4. `run_e5_0b`: Runs `6`-ep simulation-relational trunk pretraining on `train400k` -> strict
         reload (`Gate-A == 0.0`) -> `10`-ep `RN-LA` fine-tuning (`E5-0B s42`, `lr=1.0e-3`) ->
         `phase4/runs/e5_0b_s42.{json,pt,_preds.npz}`.
      5. `finalize_step4c_freeze`: Evaluates Saturation Gate (`E4-G`/`E5-0B` vs `E4-E s42`, trigger
         `>= +0.60 pp Full T@1%` & `p < 0.005`), executes final `5/5` ATLAS + `2t` HL-LHC + 5-syst audit
         on the locked `5+2` Regime-Simplex Ensemble (`E4-E[s42..s46] + E4-F[s42,s43]`), and writes
         cryptographic `phase4/phase4_pre_holdout_freeze_manifest.json` (`SHA256`, `seal_violations == 0`,
         `dev_holdout_r15_untouched == True`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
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
    save_npz_atomic,
)
from analysis.flavour.gen5.eval_scorecard import (
    fit_temperature_scaling,
)
from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    fit_locked_router_config,
)
from analysis.flavour.gen5.phase1_multimodal_3d import (
    compute_within_class_bal_ht_weights,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    Phase2ModelInterface,
    attach_nsbi_pred_obs,
    compare_phase2_models_paired,
    extract_phase2_headline,
    extract_phase2_meta,
    infer_phase2_model,
)
from analysis.flavour.gen5.tail_conformal_np import (
    conformal_risk_control_threshold,
    tong_np_threshold,
)
from analysis.flavour.gen5.phase3.mine_train400k_ht import (
    DEV_TRAIN_INDEX_PARQUET,
    PASS1_SCORES_PARQUET,
    compute_train400k_selection_and_weights,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    PHASE3_RUNS_DIR,
    Phase3CSRLoader,
    Phase3TrainConfig,
    StratumRoutedNPHeadV3,
    SymmetricSparseSafeEBPVPullCalibrator,
    evaluate_phase3_scorecard,
    fit_stratum_routed_head_b_v3_on_train,
    load_phase3_shard_context,
    train_phase3_model,
)
from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import (
    _compute_atlas_5gate_summary,
    _load_preds_dict_from_npz,
    _split_state_dicts,
    build_phase3_model,
)
from analysis.flavour.gen5.run_phase1_e1_ladder import (
    _precompute_shard_aux_features,
    _precompute_shard_pv_anchors,
)
from analysis.flavour.gen5.seal_and_splits import (
    DEFAULT_MC8588_DATA_ROOT,
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)


# ---------------------------------------------------------------------------
# Canonical Phase 4 Constants & Output Paths
# ---------------------------------------------------------------------------

PHASE4_RESULTS_ROOT: Path = GEN5_RESULTS_ROOT / "phase4"
PHASE4_RUNS_DIR: Path = PHASE4_RESULTS_ROOT / "runs"
PHASE4_CKPT_DIR: Path = PHASE4_RESULTS_ROOT / "checkpoints"
PHASE4_FIGURES_DIR: Path = PHASE4_RESULTS_ROOT / "figures"
PHASE4_STEP4A_JSON: Path = PHASE4_RESULTS_ROOT / "phase4_step4a_closure.json"
PHASE4_FREEZE_MANIFEST_JSON: Path = PHASE4_RESULTS_ROOT / "phase4_pre_holdout_freeze_manifest.json"

TRAIN800K_CSR_PATH: Path = GEN5_CACHE_ROOT / "train800k_ht_csr.npz"
TRAIN800K_MANIFEST_PATH: Path = GEN5_CACHE_ROOT / "train800k_ht_manifest.json"
PHASE4_TARGET_N: int = 800_000
PHASE4_MINER_SEED: int = 2026335

SATURATION_DELTA_T1_PP_MIN: float = 0.60
SATURATION_MCNEMAR_P_MAX: float = 0.005


# ---------------------------------------------------------------------------
# 1. Cryptographic SHA256, Git Provenance & Blinding Utilities
# ---------------------------------------------------------------------------


def compute_file_sha256(path: Path, *, chunk_bytes: int = 4 * 1024 * 1024) -> str:
    """Stream exact SHA256 hex digest of a file without loading large checkpoints into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            buf = fh.read(chunk_bytes)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def compute_json_sha256(obj: Any) -> str:
    """Canonical sorted-keys JSON SHA256 digest for serialized calibrators/cuts/configs."""
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=_json_default).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, default=_json_default) + "\n")
    tmp.replace(path)


def _git_provenance() -> tuple[str, str]:
    repo_root = Path(__file__).resolve().parents[5]
    try:
        branch = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        commit = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return branch, commit
    except Exception:
        return "unknown", "unknown"


# ---------------------------------------------------------------------------
# 2. Unsealed Phase 4 Shard Context & Model Reload Helpers
# ---------------------------------------------------------------------------


def load_phase4_shard_context(
    split_name: str,
    *,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Load an unsealed Phase 3/4 shard (`train80k`, `train400k`, `train800k`, `dev_screen`, `dev_val`).

    Strictly forbids `dev_holdout` / `r >= 15` via `assert_unsealed_mc8588_path(..., allow_untouched_holdout=False)`.
    """
    sp = str(split_name).strip().lower()
    if sp in ("dev_holdout", "holdout", "cal_a", "cut_b", "confirm"):
        raise SealViolationError(f"Blocked forbidden sealed/holdout split in Stage 335: {split_name!r}")
    if sp != "train800k":
        return load_phase3_shard_context(sp, cache_root=cache_root)

    root = Path(cache_root) if cache_root is not None else GEN5_CACHE_ROOT
    path = root / "train800k_ht_csr.npz"
    assert_unsealed_mc8588_path(path, allow_untouched_holdout=False)
    shard = open_fast_csr_shard(path)
    geom = load_geometry_p0()
    v_anchor_mm, has_si_obs = _precompute_shard_pv_anchors(shard, geom)
    spec_feat, global_feat = _precompute_shard_aux_features(shard)
    ht_w = np.asarray(shard["ht_weight"][:], dtype=np.float32) if "ht_weight" in shard else np.ones(len(shard), dtype=np.float32)
    y4 = np.asarray(shard["label_4"][:], dtype=np.int64)
    return {
        "path": path,
        "shard": shard,
        "v_anchor_mm": v_anchor_mm,
        "has_si_obs": has_si_obs,
        "spec_feat": spec_feat,
        "global_feat": global_feat,
        "bal_ht_weights": compute_within_class_bal_ht_weights(ht_w, y4),
    }


def reload_phase3_checkpoint_model(
    ckpt_path: Path,
    device: torch.device,
) -> tuple[Phase2ModelInterface, dict[str, Any]]:
    """Reload a frozen Phase 3/4 checkpoint (`strict=True` backbone + `StratumRoutedNPHeadV3` + EB scales)."""
    p = Path(ckpt_path)
    assert_unsealed_mc8588_path(p, allow_untouched_holdout=False)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model_kind = str(ck.get("model_kind", "unified"))
    seed = int(ck.get("seed", 42))
    enable_stream_b = bool(ck.get("enable_stream_b", True))
    model = build_phase3_model(
        model_kind,
        seed=seed,
        e1_ckpt_path=None,
        enable_stream_b=enable_stream_b,
    )
    model.load_state_dict(ck["backbone_state_dict"], strict=True)
    if ck.get("eb_multipliers") is not None:
        with torch.no_grad():
            model.regime_scale_mult.copy_(torch.as_tensor(ck["eb_multipliers"], dtype=torch.float32))
    if ck.get("stratum_tail_head_state_dict") is not None:
        tail_head = StratumRoutedNPHeadV3()
        tail_head.load_state_dict(ck["stratum_tail_head_state_dict"], strict=True)
        model.attach_stratum_tail_head(tail_head)

    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    meta_info = {
        "rung": str(ck.get("rung", "")),
        "seed": seed,
        "model_kind": model_kind,
        "model_class": str(ck.get("model_class", type(model).__name__)),
        "enable_stream_b": enable_stream_b,
        "n_params": int(ck.get("n_params", sum(pp.numel() for pp in model.parameters()))),
        "path": str(p),
    }
    return model, meta_info


def _resolve_ensemble_run_paths(
    e4e_seeds: Sequence[int],
    e4f_seeds: Sequence[int],
    *,
    phase3_runs_dir: Path = PHASE3_RUNS_DIR,
    phase4_runs_dir: Path = PHASE4_RUNS_DIR,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Locate `(json, pt, _preds.npz)` for `E4-E` and `E4-F` seeds across `phase4/runs` & `phase3/runs`."""

    def _find_one(rung: str, seed: int) -> dict[str, Any]:
        slug = rung.lower().replace("-", "_")
        tag = f"{slug}_s{int(seed)}"
        for base in (phase4_runs_dir, phase3_runs_dir):
            jp = base / f"{tag}.json"
            cp = base / f"{tag}.pt"
            pp = base / f"{tag}_preds.npz"
            if jp.is_file() and cp.is_file() and pp.is_file():
                return {
                    "rung": rung,
                    "seed": int(seed),
                    "tag": tag,
                    "json_path": jp,
                    "ckpt_path": cp,
                    "preds_path": pp,
                }
        raise FileNotFoundError(
            f"Missing complete artifacts ({tag}.{{json,pt,_preds.npz}}) in {phase4_runs_dir} or {phase3_runs_dir}"
        )

    e4e_entries = [_find_one("E4-E", int(s)) for s in e4e_seeds]
    e4f_entries = [_find_one("E4-F", int(s)) for s in e4f_seeds]
    return e4e_entries, e4f_entries


def build_sally_observable_features(
    preds: Mapping[str, np.ndarray],
    meta: Mapping[str, Any],
    *,
    global_feat: np.ndarray | None = None,
) -> np.ndarray:
    """Build canonical strictly pure-observable `(N, D)` feature matrix for `PostHocSallyRegressor` (`Gate-A == 0.0`)."""
    n = int(len(preds["s_np"]))
    nsbi_obs = meta.get("nsbi_obs", {})
    s_np = np.asarray(preds["s_np"], dtype=np.float64).reshape(n, 1)
    p4 = np.asarray(preds["probs4"], dtype=np.float64).reshape(n, 4)
    p5 = np.asarray(preds["proc5_logits"], dtype=np.float64).reshape(n, 5)
    ch_l = np.asarray(preds.get("charm_logit", np.zeros(n, dtype=np.float32)), dtype=np.float64).reshape(n, 1)
    log_pe = np.log1p(
        np.maximum(np.asarray(nsbi_obs.get("scint_pe_sum", np.zeros(n)), dtype=np.float64).reshape(n, 1), 0.0)
    )
    pi0_f = np.asarray(nsbi_obs.get("pi0_em_frac", np.zeros(n)), dtype=np.float64).reshape(n, 1)
    reg = np.clip(np.asarray(meta["regime_obs_id"], dtype=np.int64).reshape(n), 0, 3)
    reg_oh = np.eye(4, dtype=np.float64)[reg]
    cols = [s_np, p4, p5, ch_l, log_pe, pi0_f, reg_oh]
    if global_feat is not None:
        gf = np.asarray(global_feat, dtype=np.float64)
        if gf.ndim == 2 and gf.shape[0] == n:
            cols.append(np.clip(gf[:, :8], -20.0, 20.0))
    X = np.concatenate(cols, axis=1)
    return np.nan_to_num(X, nan=0.0, posinf=20.0, neginf=-20.0).astype(np.float64)


# ---------------------------------------------------------------------------
# 3. Mode 1: `mine_800k` (Zero Pass-1 GPU Rerun — Exact 800k HT & RN-LA)
# ---------------------------------------------------------------------------


def select_train800k_from_pool(
    df_pool: pl.DataFrame,
    *,
    target_n: int = PHASE4_TARGET_N,
    seed: int = PHASE4_MINER_SEED,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Select exact `800,000` `r in 0..9` events (`100%` tau, `100%` F30/Int150, `100%` Top-15% bg) with exact HT/RN-LA."""
    if "r_mod20" in df_pool.columns and int(df_pool.filter(pl.col("r_mod20") > 9).height) > 0:
        raise SealViolationError("select_train800k_from_pool received r_mod20 > 9!")
    sel_df, sel_info = compute_train400k_selection_and_weights(
        df_pool,
        target_n=int(target_n),
        seed=int(seed),
        tau_non_si_frac=1.0,
        mid10_bg_frac=1.0,
    )
    if float(sel_info["ht_global_rel_err"]) >= 1e-4:
        raise RuntimeError(f"800k HT global closure failed: {sel_info['ht_global_rel_err']}")
    if float(sel_info["rn_log_u7_gate_a_diff"]) != 0.0:
        raise RuntimeError(f"800k rn_log_u7 Gate-A violation: {sel_info['rn_log_u7_gate_a_diff']}")
    return sel_df, sel_info


def run_mine_800k(args: argparse.Namespace) -> dict[str, Any]:
    """Reuse `pass1_dev_train_scores.parquet` to mine exact `800k` CSR cache (`<= 9.5 GiB` EOS, `seal=0`)."""
    t0 = time.perf_counter()
    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        pass1_parquet = Path(args.pass1_scores_parquet)
        idx_parquet = Path(args.index_parquet)
        assert_unsealed_mc8588_path(pass1_parquet, allow_untouched_holdout=False)
        assert_unsealed_mc8588_path(idx_parquet, allow_untouched_holdout=False)
        if not pass1_parquet.is_file():
            raise FileNotFoundError(f"Missing consolidated Pass-1 scores parquet: {pass1_parquet}")

        print(f"[Mine800k] Loading Pass-1 scores from {pass1_parquet} (polars {pl.__version__})...", flush=True)
        scores_df = pl.read_parquet(pass1_parquet)
        idx_df = pl.read_parquet(idx_parquet)
        if int(idx_df.filter(pl.col("r_mod20") > 9).height) > 0:
            raise SealViolationError("dev_train_index.parquet contains r_mod20 > 9!")

        pool_df = idx_df.filter(pl.col("is_empty") == 0).select(
            ["run_id", "chunk_id", "evt_id", "r_mod20", "regime_obs_id", "label_4", "label_7", "bg_proc_id"]
        )
        joined = pool_df.join(
            scores_df.select(["run_id", "chunk_id", "evt_id", "pass1_score"]),
            on=["run_id", "chunk_id", "evt_id"],
            how="left",
        )
        n_missing = int(
            joined.filter(pl.col("regime_obs_id").is_in([2, 3]) & pl.col("pass1_score").is_null()).height
        )
        if n_missing > 0:
            raise RuntimeError(f"Missing Pass-1 scores for {n_missing} non-Si events in pool!")
        joined = joined.with_columns(pl.col("pass1_score").fill_null(0.0).cast(pl.Float32))

        sel_df, sel_info = select_train800k_from_pool(
            joined,
            target_n=int(args.target_n),
            seed=int(args.seed),
        )
        print(
            f"[Mine800k] Selected {sel_info['n_selected']:,} / {sel_info['n_pool']:,} events; "
            f"HT global err={sel_info['ht_global_rel_err']:.2e}, "
            f"max y4 err={sel_info['ht_max_label4_rel_err']:.2e}, "
            f"max y7 err={sel_info['ht_max_label7_rel_err']:.2e}, "
            f"Kish N_eff={sel_info['kish_neff_global']:,.1f}",
            flush=True,
        )
        assert sel_info["ht_max_label4_rel_err"] < 1e-3, f"HT label_4 closure failed: {sel_info['ht_max_label4_rel_err']}"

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
                raise SealViolationError(f"Blocked non-Dev-Train chunk in Mine800k: {r_i}_{c_i:03d}")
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

        print(f"[Mine800k] Extracting {len(tasks)} ROOT chunks ({n_workers} threads)...", flush=True)
        t_ext = time.perf_counter()
        chunks_out: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for k_i, ch in enumerate(pool.map(_extract_full, tasks), start=1):
                chunks_out.append(ch)
                if k_i % 250 == 0 or k_i == len(tasks):
                    print(
                        f"[Mine800k] Extracted {k_i}/{len(tasks)} chunks ({time.perf_counter() - t_ext:.1f}s)",
                        flush=True,
                    )

        merged = merge_csr_chunks(chunks_out, include_truth=True)
        del chunks_out
        gc.collect()

        n_ev = len(merged["run_id"])
        assert n_ev == len(sel_df), f"Extracted {n_ev} != selected {len(sel_df)}"

        m_run = merged["run_id"].astype(np.int64)
        m_chk = merged["chunk_id"].astype(np.int64)
        m_evt = merged["evt_id"].astype(np.int64)
        s_run = sel_df["run_id"].to_numpy().astype(np.int64)
        s_chk = sel_df["chunk_id"].to_numpy().astype(np.int64)
        s_evt = sel_df["evt_id"].to_numpy().astype(np.int64)
        if not (np.array_equal(m_run, s_run) and np.array_equal(m_chk, s_chk) and np.array_equal(m_evt, s_evt)):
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
        merged["bg_bin_id"] = np.clip(p1_bin - 1, 0, 2).astype(np.int8)
        merged["pixel_z_mm"] = geom.pixel_z_mm.astype(np.float64)
        merged["scint_panel_z_mm"] = geom.scint_panel_z_mm.astype(np.float64)
        merged["station_z_mm"] = geom.station_z_mm.astype(np.float64)

        # Mandatory EOS optimization (Spec §3.1): drop redundant 3-ch DAMPE flank arrays (<= 9.5 GiB EOS!)
        for drop_k in ("bar_flank_near_pe", "bar_flank_far_pe", "bar_flank_long_pe"):
            merged.pop(drop_k, None)

        out_npz = Path(args.output_npz)
        print(f"[Mine800k] Saving atomic compressed NPZ -> {out_npz}...", flush=True)
        save_npz_atomic(out_npz, merged, compressed=True)
        size_gb = out_npz.stat().st_size / (1024.0 ** 3)
        elapsed = time.perf_counter() - t0
        assert len(guard.violations) == 0, f"Seal violations in Mine800k: {guard.violations}"

        manifest = {
            "stage": "stage335_phase4_mine_train800k_ht",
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
        _atomic_write_json(man_path, manifest)
        print(f"[Mine800k] COMPLETE ({size_gb:.3f} GiB in {elapsed:.1f}s) -> {man_path}", flush=True)
        return manifest


# ---------------------------------------------------------------------------
# 4. Modes 2 & 3: `run_e4g` (`800k RN-LA`) & `run_e5_0b` (`Relational Pretrain`)
# ---------------------------------------------------------------------------


def _run_phase4_training_probe(
    args: argparse.Namespace,
    *,
    rung: str,
    split_name: str,
    do_relational_pretrain: bool,
) -> dict[str, Any]:
    """Train & evaluate a Step 4B saturation probe (`E4-G` on `train800k` or `E5-0B` relational pretrain)."""
    t_start = time.time()
    seed = int(args.seed)
    tag = f"{rung.lower().replace('-', '_')}_s{seed}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    torch.manual_seed(seed)
    np.random.seed(seed)

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        cache_root = Path(args.cache_root) if args.cache_root else None
        ctx_tr = load_phase4_shard_context(split_name, cache_root=cache_root)
        tr_shard = ctx_tr["shard"]
        tr_indices = np.arange(len(tr_shard), dtype=np.int64)
        if args.max_train_events > 0 and int(args.max_train_events) < len(tr_indices):
            tr_indices = np.linspace(0, len(tr_indices) - 1, int(args.max_train_events), dtype=np.int64)

        tr_y4 = np.asarray(tr_shard["label_4"][tr_indices], dtype=np.int64)
        tr_bgp = np.asarray(tr_shard["bg_proc_id"][tr_indices], dtype=np.int64)
        tr_reg = np.asarray(tr_shard["regime_obs_id"][tr_indices], dtype=np.int64)
        tr_htw = np.asarray(tr_shard["ht_weight"][tr_indices], dtype=np.float32)

        cal_ckpt = None if str(args.cal_ckpt_path).lower() in ("none", "null", "") else args.cal_ckpt_path
        model = build_phase3_model(
            "unified",
            seed=seed,
            e1_ckpt_path=cal_ckpt,
            enable_stream_b=True,
        ).to(dev)
        n_params = int(sum(p.numel() for p in model.parameters()))
        print(
            f"[Phase4 {rung} s{seed}] model={type(model).__name__} ({n_params/1e6:.2f}M) "
            f"split={split_name} n_tr={len(tr_indices):,} pretrain={do_relational_pretrain} dev={gpu_name}",
            flush=True,
        )

        # Pre-training Gate-A & i.i.d. probe batch on Front30_obs
        f30_pos = np.flatnonzero(tr_reg == 0)[:8]
        probe_idx = tr_indices[f30_pos] if len(f30_pos) >= 4 else tr_indices[:8]
        probe_loader = Phase3CSRLoader(
            tr_shard,
            probe_idx,
            batch_size=len(probe_idx),
            shuffle=False,
            include_truth=True,
            bal_ht_weights=ctx_tr.get("bal_ht_weights"),
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
        )
        probe_b = {
            k: (v.to(dev) if isinstance(v, torch.Tensor) else v)
            for k, v in next(iter(probe_loader)).items()
        }
        del probe_loader

        model.eval()
        gate_pre = verify_gen5_truth_invariance(model, probe_b, atol=0.0)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-train Gate-A FAILED for {rung}: {gate_pre}")
        iid_pre = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_pre["passed"]:
            raise RuntimeError(f"Pre-train i.i.d. FAILED for {rung}: {iid_pre}")

        # Optional Phase 0B Simulation-Relational Trunk Pretraining (`E5-0B`)
        pretrain_hist: dict[str, Any] | None = None
        trunk_ckpt_path: Path | None = None
        if do_relational_pretrain:
            from analysis.flavour.gen5.phase4.phase0b_relational_pretrain import (
                RelationalPretrainConfig,
                load_relational_pretrained_trunk,
                pretrain_unified_relational_trunk,
            )

            pre_loader = Phase3CSRLoader(
                tr_shard,
                tr_indices,
                batch_size=int(args.batch_size),
                shuffle=True,
                seed=seed + 1000,
                include_truth=True,
                bal_ht_weights=ctx_tr.get("bal_ht_weights"),
                v_anchor_mm=ctx_tr["v_anchor_mm"],
                has_si_obs=ctx_tr["has_si_obs"],
                spec_feat=ctx_tr["spec_feat"],
                global_feat=ctx_tr["global_feat"],
            )
            trunk_ckpt_path = ckpt_dir / f"{tag}_relational_trunk.pt"
            pre_cfg = RelationalPretrainConfig(
                epochs=int(args.pretrain_epochs),
                batch_size=int(args.batch_size),
                lr=float(args.pretrain_lr),
                weight_decay=float(args.weight_decay),
                cal_warmup_epochs=1,
                cal_lr_mult=float(args.cal_lr_mult),
                use_amp=(not args.no_amp),
                seed=seed,
            )
            pretrain_hist = pretrain_unified_relational_trunk(
                model,
                pre_loader,
                dev,
                cfg=pre_cfg,
                save_trunk_path=trunk_ckpt_path,
            )
            del pre_loader
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

            # Rebuild clean model and strictly reload ONLY pretrained backbone trunk weights (discard pretrain heads!)
            model = build_phase3_model(
                "unified",
                seed=seed,
                e1_ckpt_path=None,
                enable_stream_b=True,
            ).to(dev)
            load_info = load_relational_pretrained_trunk(model, trunk_ckpt_path)
            pretrain_hist["reload_info"] = load_info
            model.eval()
            gate_mid = verify_gen5_truth_invariance(model, probe_b, atol=0.0)
            if not gate_mid["passed"]:
                raise RuntimeError(f"Post-pretrain Gate-A FAILED for {rung}: {gate_mid}")
            iid_mid = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
            if not iid_mid["passed"]:
                raise RuntimeError(f"Post-pretrain i.i.d. FAILED for {rung}: {iid_mid}")

        # Stage-1 RN-LA Training
        tr_loader = Phase3CSRLoader(
            tr_shard,
            tr_indices,
            batch_size=int(args.batch_size),
            shuffle=True,
            seed=seed,
            include_truth=True,
            bal_ht_weights=ctx_tr.get("bal_ht_weights"),
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
        )
        cfg = Phase3TrainConfig(
            epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            weight_decay=float(args.weight_decay),
            cal_warmup_epochs=int(args.cal_warmup_epochs),
            cal_lr_mult=float(args.cal_lr_mult),
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=(not args.no_amp),
            seed=seed,
            weight_mode="rn_la",
        )
        tr_hist = train_phase3_model(model, tr_loader, dev, cfg=cfg, rung_name=tag)
        del tr_loader
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Stage-2 3-Stratum StratumRoutedNPHeadV3 (on frozen train embeddings)
        tr_eval_loader = Phase3CSRLoader(
            tr_shard,
            tr_indices,
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            include_truth=False,
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
        )
        tr_preds = infer_phase2_model(model, tr_eval_loader, dev, use_amp=(not args.no_amp))
        del tr_eval_loader

        _, head_b_hist = fit_stratum_routed_head_b_v3_on_train(
            model,
            tr_preds,
            label_4_train=tr_y4,
            ht_weight_train=tr_htw,
            bg_proc_id_train=tr_bgp,
            regime_obs_id_train=tr_reg,
            device=dev,
            use_ht_weights=True,
            enable_inferno=True,
            lambda_inferno=0.08,
        )

        model.eval()
        gate_post = verify_gen5_truth_invariance(model, probe_b, atol=0.0)
        if not gate_post["passed"]:
            raise RuntimeError(f"Post-Stage2 Gate-A FAILED for {rung}: {gate_post}")
        iid_post = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_post["passed"]:
            raise RuntimeError(f"Post-Stage2 i.i.d. FAILED for {rung}: {iid_post}")

        # Release ALL training shard buffers BEFORE opening Dev-Screen & Dev-Val (keeps RSS well within RAM budget!)
        del tr_preds, probe_b, ctx_tr, tr_shard, tr_y4, tr_bgp, tr_reg, tr_htw
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Pure-observable inference on Dev-Screen (r==10) & Dev-Val (r==11)
        ctx_sc = load_phase3_shard_context("dev_screen", cache_root=cache_root)
        sc_idx = np.arange(len(ctx_sc["shard"]), dtype=np.int64)
        if args.max_eval_events > 0 and int(args.max_eval_events) < len(sc_idx):
            sc_idx = np.linspace(0, len(sc_idx) - 1, int(args.max_eval_events), dtype=np.int64)
        sc_meta = extract_phase2_meta(ctx_sc["shard"], sc_idx)
        sc_loader = Phase3CSRLoader(
            ctx_sc["shard"],
            sc_idx,
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            include_truth=False,
            v_anchor_mm=ctx_sc["v_anchor_mm"],
            has_si_obs=ctx_sc["has_si_obs"],
            spec_feat=ctx_sc["spec_feat"],
            global_feat=ctx_sc["global_feat"],
        )
        sc_preds = infer_phase2_model(model, sc_loader, dev, use_amp=(not args.no_amp))
        del sc_loader, ctx_sc
        gc.collect()

        ctx_va = load_phase3_shard_context("dev_val", cache_root=cache_root)
        va_idx = np.arange(len(ctx_va["shard"]), dtype=np.int64)
        if args.max_eval_events > 0 and int(args.max_eval_events) < len(va_idx):
            va_idx = np.linspace(0, len(va_idx) - 1, int(args.max_eval_events), dtype=np.int64)
        va_meta = extract_phase2_meta(ctx_va["shard"], va_idx)
        va_loader = Phase3CSRLoader(
            ctx_va["shard"],
            va_idx,
            batch_size=int(args.eval_batch_size),
            shuffle=False,
            include_truth=False,
            v_anchor_mm=ctx_va["v_anchor_mm"],
            has_si_obs=ctx_va["has_si_obs"],
            spec_feat=ctx_va["spec_feat"],
            global_feat=ctx_va["global_feat"],
        )
        va_preds = infer_phase2_model(model, va_loader, dev, use_amp=(not args.no_amp))
        del va_loader, ctx_va
        gc.collect()

        eb_cal = SymmetricSparseSafeEBPVPullCalibrator()
        card, eb_cal = evaluate_phase3_scorecard(
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
            use_tail_score=True,
            eb_calibrator=eb_cal,
            syst_cfg=NSBISystematicsConfig(),
            n_boot=int(args.n_boot),
            seed=2026335 + seed,
        )
        eb_cal.apply_to_model(model)

        # Save compact `_preds.npz` + split checkpoint `.pt` BEFORE optional ATLAS diagnostics!
        preds_path = out_dir / f"{tag}_preds.npz"
        np.savez_compressed(
            preds_path,
            screen_probs4=sc_preds["probs4"].astype(np.float32),
            screen_s_np=sc_preds["s_np"].astype(np.float32),
            screen_s_tau=sc_preds["s_tau"].astype(np.float32),
            screen_proc5_logits=sc_preds["proc5_logits"].astype(np.float32),
            val_probs4=va_preds["probs4"].astype(np.float32),
            val_s_np=va_preds["s_np"].astype(np.float32),
            val_s_tau=va_preds["s_tau"].astype(np.float32),
            val_charm_logit=va_preds["charm_logit"].astype(np.float32),
            val_proc5_logits=va_preds["proc5_logits"].astype(np.float32),
            val_v_pv_mm=va_preds["v_pv_mm"].astype(np.float32),
            val_scale_pv_mm=eb_cal.apply(va_preds["base_scale_pv_mm"], va_meta["regime_obs_id"]).astype(np.float32),
            val_sally_tangents=va_preds.get("sally_tangents", np.zeros((len(va_idx), 3), dtype=np.float32)).astype(np.float32),
        )

        backbone_sd, tail_sd = _split_state_dicts(model)
        ckpt_path = out_dir / f"{tag}.pt"
        torch.save(
            {
                "rung": rung,
                "seed": seed,
                "model_kind": "unified",
                "model_class": type(model).__name__,
                "enable_stream_b": True,
                "weight_mode": "rn_la",
                "n_params": n_params,
                "backbone_state_dict": backbone_sd,
                "stratum_tail_head_state_dict": tail_sd,
                "eb_multipliers": eb_cal.multipliers_.tolist(),
            },
            ckpt_path,
        )

        atlas_5g = _compute_atlas_5gate_summary(sc_preds, sc_meta, va_preds, va_meta)
        headline = extract_phase2_headline(
            card,
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
        )
        headline["atlas_5gate_passed"] = bool(atlas_5g.get("all_available_gates_passed", False))
        headline["atlas_n_gates_passed"] = int(atlas_5g.get("n_available_gates_passed", 0))

        assert len(guard.violations) == 0, f"SealAuditGuard violations: {guard.violations}"
        summary: dict[str, Any] = {
            "stage": "stage335_phase4_step4b_probe",
            "rung": rung,
            "seed": seed,
            "split": split_name,
            "model_kind": "unified",
            "model_class": type(model).__name__,
            "enable_stream_b": True,
            "weight_mode": "rn_la",
            "n_params": n_params,
            "peak_vram_mb": float(tr_hist.get("peak_vram_mb", 0.0)),
            "gpu_name": gpu_name,
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "gate_a_pre_diff": float(gate_pre["max_abs_diff"]),
            "gate_a_post_diff": float(gate_post["max_abs_diff"]),
            "iid_pre_diff": float(iid_pre["max_abs_diff"]),
            "iid_post_diff": float(iid_post["max_abs_diff"]),
            "pretrain_history": pretrain_hist,
            "trunk_ckpt_path": str(trunk_ckpt_path) if trunk_ckpt_path is not None else None,
            "train_history": tr_hist,
            "head_b_v3_summary": head_b_hist,
            "eb_pull_diagnostics": eb_cal.fit_diagnostics_,
            "atlas_five_gate_diagnostics": atlas_5g,
            "headline": headline,
            "scorecard": card,
            "preds_path": str(preds_path),
            "ckpt_path": str(ckpt_path),
        }
        out_json = out_dir / f"{tag}.json"
        _atomic_write_json(out_json, summary)
        print(f"[Phase4 {rung} s{seed}] DONE in {summary['wall_time_s']:.1f}s -> {out_json}", flush=True)
        print(f"[Phase4 {rung} s{seed}] Headline: {json.dumps(headline, indent=2)}", flush=True)
        return summary


# ---------------------------------------------------------------------------
# 5. Core Ensemble Closure Pipeline (`Step 4A` & `Step 4C`)
# ---------------------------------------------------------------------------


def _run_ensemble_nsbi_closure_core(
    *,
    e4e_seeds: Sequence[int],
    e4f_seeds: Sequence[int],
    device: torch.device,
    cache_root: Path | None,
    phase3_runs_dir: Path,
    phase4_runs_dir: Path,
    n_hit_perturb_events: int,
    n_wilks_toys: int,
    n_hermans_draws: int,
    workers: int,
    batch_size: int,
    seed: int,
    max_eval_events: int = 0,
) -> dict[str, Any]:
    """Execute full `RegimeSimplexBlender` + `5-syst Stress400` + `PostHocSally` + `5/5 ATLAS` + `2t Z0` closure."""
    from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
        evaluate_phase4_full_nsbi_closure,
        fit_monotone_ispline_carl,
        fit_posthoc_sally_5x5,
        fit_regime_simplex_blender,
    )
    from analysis.flavour.gen5.phase4.systematics_stress_audit import (
        run_full_5syst_stress_audit,
    )

    e4e_entries, e4f_entries = _resolve_ensemble_run_paths(
        e4e_seeds,
        e4f_seeds,
        phase3_runs_dir=phase3_runs_dir,
        phase4_runs_dir=phase4_runs_dir,
    )

    ctx_sc = load_phase3_shard_context("dev_screen", cache_root=cache_root)
    ctx_va = load_phase3_shard_context("dev_val", cache_root=cache_root)
    n_sc_full = len(ctx_sc["shard"])
    n_va_full = len(ctx_va["shard"])
    sc_idx = np.arange(n_sc_full, dtype=np.int64)
    va_idx = np.arange(n_va_full, dtype=np.int64)
    if max_eval_events > 0 and max_eval_events < n_sc_full:
        sc_idx = np.linspace(0, n_sc_full - 1, int(max_eval_events), dtype=np.int64)
    if max_eval_events > 0 and max_eval_events < n_va_full:
        va_idx = np.linspace(0, n_va_full - 1, int(max_eval_events), dtype=np.int64)
    sc_meta = extract_phase2_meta(ctx_sc["shard"], sc_idx)
    va_meta = extract_phase2_meta(ctx_va["shard"], va_idx)

    # Load saved `_preds.npz` (exact Dev-Screen & Dev-Val predictions for all M_e + M_f seeds)
    def _slice_preds(d: dict[str, np.ndarray], idx: np.ndarray, n_full: int) -> dict[str, np.ndarray]:
        if len(idx) == n_full:
            return d
        return {k: v[idx] for k, v in d.items()}

    e4e_sc_list: list[dict[str, np.ndarray]] = []
    e4e_va_list: list[dict[str, np.ndarray]] = []
    for ent in e4e_entries:
        sc_p, va_p = _load_preds_dict_from_npz(ent["preds_path"])
        e4e_sc_list.append(_slice_preds(sc_p, sc_idx, n_sc_full))
        e4e_va_list.append(_slice_preds(va_p, va_idx, n_va_full))

    e4f_sc_list: list[dict[str, np.ndarray]] = []
    e4f_va_list: list[dict[str, np.ndarray]] = []
    for ent in e4f_entries:
        sc_p, va_p = _load_preds_dict_from_npz(ent["preds_path"])
        e4f_sc_list.append(_slice_preds(sc_p, sc_idx, n_sc_full))
        e4f_va_list.append(_slice_preds(va_p, va_idx, n_va_full))

    # 1. Fit Observable-Regime Simplex Blender strictly on Dev-Screen (r==10)
    blender = fit_regime_simplex_blender(e4e_sc_list, e4f_sc_list, sc_meta)
    sc_blend = blender.blend(e4e_sc_list, e4f_sc_list, sc_meta["regime_obs_id"])
    va_blend = blender.blend(e4e_va_list, e4f_va_list, va_meta["regime_obs_id"])

    # 2. Reload frozen PyTorch checkpoints (`strict=True`) for live hit-perturbed Stress400 + Gate-A verification
    all_entries = e4e_entries + e4f_entries
    models: list[Phase2ModelInterface] = []
    ckpt_records: list[dict[str, Any]] = []
    for ent in all_entries:
        m_obj, m_info = reload_phase3_checkpoint_model(ent["ckpt_path"], device)
        models.append(m_obj)
        ckpt_records.append(
            {
                "tag": ent["tag"],
                "rung": ent["rung"],
                "seed": ent["seed"],
                "path": str(ent["ckpt_path"]),
                "sha256": compute_file_sha256(ent["ckpt_path"]),
                "size_bytes": int(ent["ckpt_path"].stat().st_size),
                "model_class": m_info["model_class"],
                "n_params": m_info["n_params"],
            }
        )

    # Verify live Gate-A == 0.0 on first model with real Front30_obs Dev-Val batch
    f30_va = np.flatnonzero(va_meta["regime_obs_id"] == 0)[:8]
    probe_va_idx = va_idx[f30_va] if len(f30_va) >= 4 else va_idx[:8]
    probe_loader = Phase3CSRLoader(
        ctx_va["shard"],
        probe_va_idx,
        batch_size=len(probe_va_idx),
        shuffle=False,
        include_truth=True,
        v_anchor_mm=ctx_va["v_anchor_mm"],
        has_si_obs=ctx_va["has_si_obs"],
        spec_feat=ctx_va["spec_feat"],
        global_feat=ctx_va["global_feat"],
    )
    probe_b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in next(iter(probe_loader)).items()}
    del probe_loader
    gate_a_live = verify_gen5_truth_invariance(models[0], probe_b, atol=0.0)
    if not gate_a_live["passed"]:
        raise RuntimeError(f"Live ensemble Gate-A FAILED: {gate_a_live}")
    del probe_b

    # 3. Run full 5-systematic `dbbdb51 -> 48a9e3d` Stress400 + Dev-Screen SALLY inputs + Dev-Val Gate-3 realizations
    stress_out = run_full_5syst_stress_audit(
        models=models,
        blender=blender,
        screen_ctx=ctx_sc,
        val_ctx=ctx_va,
        screen_preds=sc_blend,
        val_preds=va_blend,
        device=device,
        n_hit_perturb_events=int(n_hit_perturb_events),
        batch_size=int(batch_size),
        seed=int(seed),
    )

    # 3b. Fit ensemble-level SymmetricSparseSafeEBPVPullCalibrator strictly on Dev-Screen (`idx_sc_hit`
    #     contains 100% of Dev-Screen Front30_obs & Interm150_obs + stratified ScintOnly) BEFORE freeing GPU models!
    sally_in = stress_out.get("sally_fit_inputs_screen", {})
    eb_ens_cal: SymmetricSparseSafeEBPVPullCalibrator | None = None
    idx_sc_hit = sally_in.get("hit_perturb_indices_screen")
    if idx_sc_hit is not None and len(idx_sc_hit) > 0:
        from analysis.flavour.gen5.phase4 import systematics_stress_audit as _ssa_mod

        infer_pv_fn = getattr(_ssa_mod, "infer_ensemble_nominal_pv", None)
        if infer_pv_fn is not None:
            idx_sc_hit_arr = np.asarray(idx_sc_hit, dtype=np.int64)
            pv_sc = infer_pv_fn(
                models,
                blender,
                ctx_sc,
                idx_sc_hit_arr,
                device,
                batch_size=int(batch_size),
            )
            sc_hit_meta = extract_phase2_meta(ctx_sc["shard"], idx_sc_hit_arr)
            eb_ens_cal = SymmetricSparseSafeEBPVPullCalibrator()
            eb_ens_cal.fit(
                np.asarray(pv_sc["v_pv_mm"], dtype=np.float32),
                np.asarray(pv_sc["scale_pv_mm"], dtype=np.float32),
                np.asarray(sc_hit_meta["vertex_xyz_mm"], dtype=np.float32),
                np.asarray(sc_hit_meta["regime_obs_id"], dtype=np.int64),
                np.asarray(sc_hit_meta["vertex_valid"], dtype=np.bool_),
            )

    # Free GPU models immediately before CPU multiprocessing Wilks/Hermans toys
    del models
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Fit Centered Cumulant-Normalized 5x5 PostHocSallyRegressor strictly on Dev-Screen
    if "features_screen" in sally_in and "features_val" in sally_in:
        feat_sc = np.asarray(sally_in["features_screen"], dtype=np.float64)
        feat_va = np.asarray(sally_in["features_val"], dtype=np.float64)
    elif "features_screen" in stress_out and "features_val" in stress_out:
        feat_sc = np.asarray(stress_out["features_screen"], dtype=np.float64)
        feat_va = np.asarray(stress_out["features_val"], dtype=np.float64)
    else:
        feat_sc = build_sally_observable_features(sc_blend, sc_meta, global_feat=ctx_sc["global_feat"][sc_idx])
        feat_va = build_sally_observable_features(va_blend, va_meta, global_feat=ctx_va["global_feat"][va_idx])

    sally_reg = fit_posthoc_sally_5x5(
        feat_sc,
        sc_meta["label_4"],
        has_charm_screen=sc_meta.get("charm_flag"),
        weights_screen=sc_meta.get("ht_weight"),
        reweight_targets=sally_in.get("reweight_targets"),
        paired_features=sally_in.get("paired_features"),
        one_sided_systs=tuple(sally_in.get("one_sided_systs", ())),
    )

    # 5. Full 5/5 ATLAS NSBI Closure + Dual `Dev-Val MC-yield` & `Physical 2t HL-LHC` Z0 + Wilks + Hermans
    seed_sc_p5 = [np.asarray(p["proc5_logits"], dtype=np.float64) for p in e4e_sc_list]
    seed_va_p5 = [np.asarray(p["proc5_logits"], dtype=np.float64) for p in e4e_va_list]
    nsbi_closure = evaluate_phase4_full_nsbi_closure(
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend,
        val_meta=va_meta,
        seed_screen_proc5_list=seed_sc_p5,
        seed_val_proc5_list=seed_va_p5,
        sally_reg=sally_reg,
        features_val_sally=feat_va,
        gate3_shifted_realizations=stress_out.get("gate3_shifted_realizations_val", {}),
        syst_cfg=NSBISystematicsConfig(),
        n_wilks_toys=int(n_wilks_toys),
        n_hermans_draws=int(n_hermans_draws),
        workers=int(workers),
        seed=int(seed),
    )

    # 6. Serialize locked Dev-Screen artifacts (preferring Obs-Tilt calibrated CARL dict from `nsbi_closure`)
    cal_dict = nsbi_closure.get("calibrator")
    if not isinstance(cal_dict, Mapping):
        cal_dict = fit_monotone_ispline_carl(
            np.asarray(sc_blend["proc5_logits"], dtype=np.float64),
            sc_meta["label_4"],
            has_charm_screen=sc_meta.get("charm_flag"),
            weights_screen=sc_meta.get("ht_weight"),
        ).to_dict()
    # Apply frozen Dev-Screen ensemble EB pull calibration (`eb_ens_cal`) to blended `val_scale_pv_mm`
    # so ensemble PV pulls close exact `9/9 PASS` (compensating for ensemble variance shrinkage)!
    va_blend_eval = dict(va_blend)
    if eb_ens_cal is not None and "scale_pv_mm" in va_blend_eval:
        cal_scale_va = eb_ens_cal.apply(
            np.asarray(va_blend_eval["scale_pv_mm"], dtype=np.float32),
            np.asarray(va_meta["regime_obs_id"], dtype=np.int64),
        ).astype(np.float32)
        va_blend_eval["scale_pv_mm"] = cal_scale_va
        va_blend_eval["base_scale_pv_mm"] = cal_scale_va
    elif "base_scale_pv_mm" not in va_blend_eval and "scale_pv_mm" in va_blend_eval:
        va_blend_eval["base_scale_pv_mm"] = va_blend_eval["scale_pv_mm"]

    # Locked Dev-Screen cuts (Tong NP delta=0.05 & Conformal CRC), Temperature T, and NSBI Router
    sc_snp = np.asarray(sc_blend["s_np"], dtype=np.float64)
    sc_y4 = np.asarray(sc_meta["label_4"], dtype=np.int64)
    sc_bg_mask = sc_y4 != 2
    sc_bg_scores = sc_snp[sc_bg_mask]
    sc_bg_w = (
        np.asarray(sc_meta["ht_weight"], dtype=np.float64)[sc_bg_mask]
        if sc_meta.get("ht_weight") is not None
        else None
    )
    tong_cuts = {
        f"alpha_{a:g}": tong_np_threshold(sc_bg_scores, alpha=a, delta=0.05, weights=sc_bg_w).to_dict()
        for a in (0.10, 0.05, 0.01, 0.001)
    }
    crc_cuts = {
        f"alpha_{a:g}": conformal_risk_control_threshold(sc_bg_scores, alpha=a).to_dict()
        for a in (0.10, 0.05, 0.01, 0.001)
    }
    temp_t = float(
        fit_temperature_scaling(
            np.asarray(sc_blend["probs4"], dtype=np.float64),
            sc_y4,
            weights_screen=sc_meta.get("ht_weight"),
        )
    )
    router_dict = nsbi_closure.get("router_cfg")
    if not isinstance(router_dict, Mapping):
        router_cfg = fit_locked_router_config(
            attach_nsbi_pred_obs(sc_meta, sc_blend)["nsbi_obs"],
            split_name="dev_screen",
        )
        router_dict = router_cfg.to_dict() if hasattr(router_cfg, "to_dict") else vars(router_cfg)

    # Record exact Dev-Screen ensemble EB multipliers (or fallback to mean per-seed EB multipliers)
    if eb_ens_cal is not None:
        eb_mult_mean = eb_ens_cal.multipliers_.tolist()
    else:
        eb_mults_list = []
        for ent in e4e_entries:
            ck_tmp = torch.load(ent["ckpt_path"], map_location="cpu", weights_only=False)
            if ck_tmp.get("eb_multipliers") is not None:
                eb_mults_list.append(np.asarray(ck_tmp["eb_multipliers"], dtype=np.float64))
        eb_mult_mean = (
            np.mean(np.stack(eb_mults_list, axis=0), axis=0).tolist()
            if eb_mults_list
            else np.ones((4, 3), dtype=np.float64).tolist()
        )

    # Compute blended Dev-Val headline metrics + exact 9/9 PV pull check on blended `val_v_pv_mm` / `val_scale_pv_mm`
    p3_card, _ = evaluate_phase3_scorecard(
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend_eval,
        val_meta=va_meta,
        use_tail_score=True,
        eb_calibrator=None,
        syst_cfg=NSBISystematicsConfig(),
        n_boot=200,
        seed=int(seed),
    )
    ensemble_headline = extract_phase2_headline(
        p3_card,
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend,
        val_meta=va_meta,
    )

    locked_artifacts = {
        "regime_simplex_blender": blender.to_dict(),
        "monotone_ispline_carl_calibrator": cal_dict,
        "posthoc_sally_5x5_regressor": sally_reg.to_dict(),
        "locked_nsbi_router_config": router_dict,
        "tong_np_delta0p05_cuts": tong_cuts,
        "conformal_crc_cuts": crc_cuts,
        "eb_pv_pull_multipliers_4x3": eb_mult_mean,
        "probs4_temperature_T": temp_t,
    }
    locked_digests = {k: compute_json_sha256(v) for k, v in locked_artifacts.items()}

    return {
        "e4e_seeds": [int(s) for s in e4e_seeds],
        "e4f_seeds": [int(s) for s in e4f_seeds],
        "checkpoints": ckpt_records,
        "live_gate_a_diff": float(gate_a_live["max_abs_diff"]),
        "ensemble_headline": ensemble_headline,
        "pv_9x9": p3_card.get("group5_physics_reconstruction", {}).get("pv_9x9", {}),
        "stress_summary_table": stress_out.get("stress_summary_table", {}),
        "nsbi_closure": nsbi_closure,
        "locked_screen_artifacts": locked_artifacts,
        "locked_screen_artifact_sha256": locked_digests,
        "dev_screen_meta": sc_meta,
        "dev_val_meta": va_meta,
        "e4e_s42_preds_path": str(e4e_entries[0]["preds_path"]),
    }


def run_step4a_closure(args: argparse.Namespace) -> dict[str, Any]:
    """Mode `step4a_closure`: Prove 5/5 ATLAS Gates + 5-Syst Stress400 + 2t Z0 on existing `E4-E(3)+E4-F(2)`."""
    t0 = time.perf_counter()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    e4e_seeds = [int(x) for x in str(args.e4e_seeds).split(",") if x.strip()]
    e4f_seeds = [int(x) for x in str(args.e4f_seeds).split(",") if x.strip()]

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        res = _run_ensemble_nsbi_closure_core(
            e4e_seeds=e4e_seeds,
            e4f_seeds=e4f_seeds,
            device=dev,
            cache_root=Path(args.cache_root) if args.cache_root else None,
            phase3_runs_dir=Path(args.phase3_runs_dir),
            phase4_runs_dir=Path(args.phase4_runs_dir),
            n_hit_perturb_events=int(args.n_hit_perturb_events),
            n_wilks_toys=int(args.n_wilks_toys),
            n_hermans_draws=int(args.n_hermans_draws),
            workers=int(args.workers),
            batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
            max_eval_events=int(args.max_eval_events),
        )
        assert len(guard.violations) == 0, f"Seal violations in step4a_closure: {guard.violations}"
        branch, commit = _git_provenance()
        out_payload = {
            "stage": "stage335_phase4_step4a_closure",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_branch": branch,
            "git_commit": commit,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
            "max_r_mod20_accessed": 11,
            "dev_holdout_r15_untouched": True,
            "e4e_seeds": res["e4e_seeds"],
            "e4f_seeds": res["e4f_seeds"],
            "live_gate_a_diff": res["live_gate_a_diff"],
            "checkpoints": res["checkpoints"],
            "ensemble_headline": res["ensemble_headline"],
            "pv_9x9": res["pv_9x9"],
            "stress_summary_table": res["stress_summary_table"],
            "nsbi_closure": res["nsbi_closure"],
            "locked_screen_artifact_sha256": res["locked_screen_artifact_sha256"],
        }
        out_path = Path(args.output_json)
        _atomic_write_json(out_path, out_payload)
        print(f"[Step4A] COMPLETE in {out_payload['elapsed_s']:.1f}s -> {out_path} (seal=0)", flush=True)
        return out_payload


# ---------------------------------------------------------------------------
# 6. Saturation Gate & Step 4C Cryptographic Pre-Holdout Freeze Manifest
# ---------------------------------------------------------------------------


def evaluate_saturation_gate(
    *,
    e4e_s42_preds_path: Path,
    probe_name: str,
    probe_json_path: Path,
    probe_preds_path: Path,
    sc_meta: Mapping[str, Any],
    va_meta: Mapping[str, Any],
    n_boot: int = 2000,
    seed: int = PHASE4_MINER_SEED,
) -> dict[str, Any]:
    """Compare Step 4B probe (`E4-G` 800k or `E5-0B`) vs `E4-E s42` against the pre-registered Saturation Gate."""
    if not probe_json_path.is_file() or not probe_preds_path.is_file():
        return {
            "probe_name": probe_name,
            "available": False,
            "upgrade_triggered": False,
            "reason": f"Missing probe outputs at {probe_json_path}",
        }
    e4e_sc, e4e_va = _load_preds_dict_from_npz(e4e_s42_preds_path)
    pr_sc, pr_va = _load_preds_dict_from_npz(probe_preds_path)
    pr_json = json.loads(probe_json_path.read_text())

    paired = compare_phase2_models_paired(
        preds_a_screen=e4e_sc,
        preds_a_val=e4e_va,
        preds_b_screen=pr_sc,
        preds_b_val=pr_va,
        screen_meta=sc_meta,
        val_meta=va_meta,
        n_boot=int(n_boot),
        seed=int(seed),
    )
    ft = paired["full_target_paired"]
    f30 = paired["front30_obs_paired"]
    m1 = ft["paired_mcnemar_s_np"]["fpr_0.01"]
    m01 = ft["paired_mcnemar_s_np"]["fpr_0.001"]
    f30_m1 = f30["paired_mcnemar_s_np"]["fpr_0.01"]
    f30_ch = f30["paired_delong_tau_vs_w184_charm"]

    delta_t1 = float(m1["delta_tpr_pp"])
    p_t1 = float(m1["p_value_exact"])
    pulls_ok = bool(pr_json.get("headline", {}).get("pv_pulls_passed_9_of_9", False))
    gate_a_ok = float(pr_json.get("gate_a_post_diff", 1.0)) == 0.0
    upgrade = bool(
        (delta_t1 >= SATURATION_DELTA_T1_PP_MIN)
        and (p_t1 < SATURATION_MCNEMAR_P_MAX)
        and pulls_ok
        and gate_a_ok
    )
    return {
        "probe_name": probe_name,
        "available": True,
        "probe_json_path": str(probe_json_path),
        "probe_headline": pr_json.get("headline", {}),
        "delta_full_t1_pp": delta_t1,
        "mcnemar_full_t1_p": p_t1,
        "delta_full_t0p1_pp": float(m01["delta_tpr_pp"]),
        "mcnemar_full_t0p1_p": float(m01["p_value_exact"]),
        "delta_f30_t1_pp": float(f30_m1["delta_tpr_pp"]),
        "mcnemar_f30_t1_p": float(f30_m1["p_value_exact"]),
        "delta_f30_charm_auroc": float(f30_ch["delta_b_minus_a"]),
        "delong_f30_charm_p": float(f30_ch["p_value"]),
        "pulls_9_of_9": pulls_ok,
        "gate_a_zero": gate_a_ok,
        "upgrade_triggered": upgrade,
        "paired_full_details": paired,
    }


def verify_freeze_manifest_integrity(
    manifest_path: Path,
    *,
    check_checkpoint_files: bool = True,
) -> dict[str, Any]:
    """Cryptographically verify a Stage 335 Pre-Holdout Freeze Manifest & enforce strict `r <= 14` blinding."""
    p = Path(manifest_path)
    assert_unsealed_mc8588_path(p, allow_untouched_holdout=False)
    data = json.loads(p.read_text())

    if int(data.get("seal_violations", -1)) != 0:
        raise SealViolationError(f"Freeze manifest reports seal_violations={data.get('seal_violations')}")
    max_r = int(data.get("max_r_mod20_accessed", 99))
    if max_r >= 15:
        raise SealViolationError(f"Freeze manifest accessed forbidden r_mod20={max_r} >= 15!")
    if not bool(data.get("dev_holdout_r15_untouched", False)):
        raise SealViolationError("Freeze manifest does not certify dev_holdout_r15_untouched=True!")

    # Verify all referenced checkpoint paths obey strict unsealed guard AND match recorded SHA256
    n_ckpts_verified = 0
    for ck in data.get("checkpoints", []):
        cp = Path(ck["path"])
        assert_unsealed_mc8588_path(cp, allow_untouched_holdout=False)
        if check_checkpoint_files:
            if not cp.is_file():
                raise FileNotFoundError(f"Missing frozen checkpoint: {cp}")
            actual = compute_file_sha256(cp)
            if actual != ck["sha256"]:
                raise ValueError(f"SHA256 mismatch on {cp}: expected {ck['sha256']}, got {actual}")
        n_ckpts_verified += 1

    # Verify every serialized locked Dev-Screen artifact digest matches verbatim
    artifacts = data.get("locked_screen_artifacts", {})
    digests = data.get("locked_screen_artifact_sha256", {})
    n_artifacts_verified = 0
    for k, expected_sha in digests.items():
        if k not in artifacts:
            raise KeyError(f"Missing locked_screen_artifacts[{k!r}]")
        actual_sha = compute_json_sha256(artifacts[k])
        if actual_sha != expected_sha:
            raise ValueError(f"Artifact SHA256 mismatch for {k!r}: expected {expected_sha}, got {actual_sha}")
        n_artifacts_verified += 1

    # Verify manifest-level master digest if recorded
    if "manifest_content_sha256" in data:
        body = {k: v for k, v in data.items() if k != "manifest_content_sha256"}
        actual_master = compute_json_sha256(body)
        if actual_master != data["manifest_content_sha256"]:
            raise ValueError(
                f"Master manifest_content_sha256 mismatch: expected {data['manifest_content_sha256']}, got {actual_master}"
            )

    return {
        "passed": True,
        "manifest_path": str(p),
        "n_checkpoints_verified": n_ckpts_verified,
        "n_artifacts_verified": n_artifacts_verified,
        "max_r_mod20_accessed": max_r,
        "seal_violations": 0,
    }


def run_finalize_step4c_freeze(args: argparse.Namespace) -> dict[str, Any]:
    """Mode `finalize_step4c_freeze`: Saturation Gate + Final `5+2` Closure + Cryptographic Pre-Holdout Freeze."""
    t0 = time.perf_counter()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    e4e_seeds = [int(x) for x in str(args.e4e_seeds).split(",") if x.strip()]
    e4f_seeds = [int(x) for x in str(args.e4f_seeds).split(",") if x.strip()]
    p3_dir = Path(args.phase3_runs_dir)
    p4_dir = Path(args.phase4_runs_dir)

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        res = _run_ensemble_nsbi_closure_core(
            e4e_seeds=e4e_seeds,
            e4f_seeds=e4f_seeds,
            device=dev,
            cache_root=Path(args.cache_root) if args.cache_root else None,
            phase3_runs_dir=p3_dir,
            phase4_runs_dir=p4_dir,
            n_hit_perturb_events=int(args.n_hit_perturb_events),
            n_wilks_toys=int(args.n_wilks_toys),
            n_hermans_draws=int(args.n_hermans_draws),
            workers=int(args.workers),
            batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
            max_eval_events=int(args.max_eval_events),
        )

        # Evaluate Saturation Gate for `E4-G s42` (800k) and `E5-0B s42` (Relational Pretrain) vs `E4-E s42`
        e4e_s42_preds = Path(res["e4e_s42_preds_path"])
        gate_e4g = evaluate_saturation_gate(
            e4e_s42_preds_path=e4e_s42_preds,
            probe_name="E4-G_800k_s42",
            probe_json_path=p4_dir / "e4_g_s42.json",
            probe_preds_path=p4_dir / "e4_g_s42_preds.npz",
            sc_meta=res["dev_screen_meta"],
            va_meta=res["dev_val_meta"],
            n_boot=int(args.n_boot),
            seed=int(args.seed),
        )
        gate_e50b = evaluate_saturation_gate(
            e4e_s42_preds_path=e4e_s42_preds,
            probe_name="E5-0B_relpretrain_s42",
            probe_json_path=p4_dir / "e5_0b_s42.json",
            probe_preds_path=p4_dir / "e5_0b_s42_preds.npz",
            sc_meta=res["dev_screen_meta"],
            va_meta=res["dev_val_meta"],
            n_boot=int(args.n_boot),
            seed=int(args.seed) + 1,
        )
        if gate_e4g.get("upgrade_triggered"):
            sat_verdict = "UPGRADE_TO_800K_ENSEMBLE_RECOMMENDED"
        elif gate_e50b.get("upgrade_triggered"):
            sat_verdict = "UPGRADE_TO_E5_0B_PRETRAIN_RECOMMENDED"
        else:
            sat_verdict = "LOCK_400K_5PLUS2_ENSEMBLE"

        assert len(guard.violations) == 0, f"Seal violations in finalize_step4c_freeze: {guard.violations}"
        branch, commit = _git_provenance()
        manifest: dict[str, Any] = {
            "stage": "stage335_phase4_pre_holdout_freeze",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_branch": branch,
            "git_commit": commit,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
            "max_r_mod20_accessed": 11,
            "dev_holdout_r15_untouched": True,
            "ready_for_human_holdout_authorization": True,
            "locked_ensemble_spec": {
                "e4e_seeds": res["e4e_seeds"],
                "e4f_seeds": res["e4f_seeds"],
                "n_models": len(res["checkpoints"]),
            },
            "live_gate_a_diff": res["live_gate_a_diff"],
            "checkpoints": res["checkpoints"],
            "locked_screen_artifacts": res["locked_screen_artifacts"],
            "locked_screen_artifact_sha256": res["locked_screen_artifact_sha256"],
            "saturation_gate": {
                "verdict": sat_verdict,
                "thresholds": {
                    "min_delta_full_t1_pp": SATURATION_DELTA_T1_PP_MIN,
                    "max_mcnemar_p": SATURATION_MCNEMAR_P_MAX,
                },
                "E4-G_vs_E4-E_s42": gate_e4g,
                "E5-0B_vs_E4-E_s42": gate_e50b,
            },
            "dev_val_final_audit": {
                "ensemble_headline": res["ensemble_headline"],
                "pv_9x9": res["pv_9x9"],
                "stress_summary_table": res["stress_summary_table"],
                "nsbi_closure": res["nsbi_closure"],
            },
        }
        manifest["manifest_content_sha256"] = compute_json_sha256(manifest)

        out_path = Path(args.freeze_manifest)
        _atomic_write_json(out_path, manifest)
        verify_info = verify_freeze_manifest_integrity(out_path, check_checkpoint_files=True)
        print(
            f"[Step4C] PRE-HOLDOUT FREEZE COMPLETE in {manifest['elapsed_s']:.1f}s -> {out_path} "
            f"(verdict={sat_verdict}, ckpts={verify_info['n_checkpoints_verified']}, "
            f"artifacts={verify_info['n_artifacts_verified']}, seal=0)",
            flush=True,
        )
        return manifest


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 335 Phase 4 (Steps 4A+4B+4C): 800k Miner, Probes & Pre-Holdout Freeze CLI"
    )
    ap.add_argument(
        "--mode",
        required=True,
        choices=("step4a_closure", "mine_800k", "run_e4g", "run_e5_0b", "finalize_step4c_freeze"),
    )
    # Miner options
    ap.add_argument("--extract-threads", type=int, default=16)
    ap.add_argument("--target-n", type=int, default=PHASE4_TARGET_N)
    ap.add_argument("--seed", type=int, default=PHASE4_MINER_SEED)
    ap.add_argument("--index-parquet", type=str, default=str(DEV_TRAIN_INDEX_PARQUET))
    ap.add_argument("--pass1-scores-parquet", type=str, default=str(PASS1_SCORES_PARQUET))
    ap.add_argument("--data-root", type=str, default=str(DEFAULT_MC8588_DATA_ROOT))
    ap.add_argument("--lib-path", type=str, default=str(DEFAULT_LIB_PATH))
    ap.add_argument("--output-npz", type=str, default=str(TRAIN800K_CSR_PATH))
    ap.add_argument("--output-manifest", type=str, default=str(TRAIN800K_MANIFEST_PATH))
    # Training options (`run_e4g`, `run_e5_0b`)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--pretrain-epochs", type=int, default=6)
    ap.add_argument("--cal-warmup-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--pretrain-lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--cal-lr-mult", type=float, default=0.15)
    ap.add_argument("--cal-ckpt-path", type=str, default="auto")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-train-events", type=int, default=0)
    ap.add_argument("--max-eval-events", type=int, default=0)
    # Closure / Freeze options
    ap.add_argument("--e4e-seeds", type=str, default="42,43,44", help="Comma-separated E4-E seeds")
    ap.add_argument("--e4f-seeds", type=str, default="42,43", help="Comma-separated E4-F seeds")
    ap.add_argument("--n-hit-perturb-events", type=int, default=24000)
    ap.add_argument("--n-wilks-toys", type=int, default=2000)
    ap.add_argument("--n-hermans-draws", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--cache-root", type=str, default="")
    ap.add_argument("--phase3-runs-dir", type=str, default=str(PHASE3_RUNS_DIR))
    ap.add_argument("--phase4-runs-dir", type=str, default=str(PHASE4_RUNS_DIR))
    ap.add_argument("--out-dir", type=str, default=str(PHASE4_RUNS_DIR))
    ap.add_argument("--ckpt-dir", type=str, default=str(PHASE4_CKPT_DIR))
    ap.add_argument("--output-json", type=str, default=str(PHASE4_STEP4A_JSON))
    ap.add_argument("--freeze-manifest", type=str, default=str(PHASE4_FREEZE_MANIFEST_JSON))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "mine_800k":
        run_mine_800k(args)
    elif args.mode == "step4a_closure":
        run_step4a_closure(args)
    elif args.mode == "run_e4g":
        _run_phase4_training_probe(args, rung="E4-G", split_name="train800k", do_relational_pretrain=False)
    elif args.mode == "run_e5_0b":
        _run_phase4_training_probe(args, rung="E5-0B", split_name="train400k", do_relational_pretrain=True)
    elif args.mode == "finalize_step4c_freeze":
        run_finalize_step4c_freeze(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    main()
