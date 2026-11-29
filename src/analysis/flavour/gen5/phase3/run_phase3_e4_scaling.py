"""Unified Stage 334 Phase 3 (`E4-A .. E4-F`) 400k Hard-Negative Scaling Runner & Aggregator.

CLI Modes:
  1. `--mode run_one --rung E4-A|E4-B|E4-C|E4-D|E4-E|E4-F --seed 42|43|44`:
     - `E4-A`: `Pinpoint-Gen5-Unified` on `Train80k` (`phase2_bal_ht` S1 + `HT` S2) — Pure Architecture Gate.
     - `E4-B`: `Pinpoint-Gen5-Unified` on `200k` in-memory subset of `Train400k` (`0 GB` extra EOS, `C7`, `rn_la` S1 + `HT` S2).
     - `E4-C`: `Pinpoint-Gen5-Unified` on `400k` (`scalar_ht` S1 + `HT` S2) — paired `RN-LA` control.
     - `E4-D`: `Pinpoint-Gen5-Unified` on `400k` (`naive_unweighted` S1 + unweighted S2) — negative control.
     - `E4-E`: `Pinpoint-Gen5-Unified` on `400k` (`rn_la` S1 + `HT` S2) — Flagship scaling rung (`s42, s43, s44`).
     - `E4-F`: `SpConvLCARawPETNet` (`0`-MHA) on `400k` (`rn_la` S1 + `HT` S2) — Zero-Transformer backup (`s42, s43`).
     Enforces `Gen5SealAuditGuard` (`r <= 14` ONLY), `Gate-A atol=0.0`, single-event i.i.d. (`<= 1e-5`),
     `StratumRoutedNPHeadV3` (`C3`), `SymmetricSparseSafeEBPVPullCalibrator` (`C3`), ATLAS 5-gate
     diagnostics, and split-checkpoint saving (`backbone_state_dict` + `stratum_tail_head_state_dict`),
     writing `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/runs/<slug>_s<seed>.{json,pt,_preds.npz}`.
     Strictly drops `train_ctx` & `train_preds` before loading `dev_screen`+`dev_val` so peak host RSS
     stays `<= 8 GB` (fits `H100 MIG 1g.12gb` `14.5 GB` RAM budget per `#157`).

  2. `--mode aggregate`:
     Merges all completed `E4-A..F` runs, computes paired McNemar (`s_np`), paired DeLong (`Global` &
     `Front30_obs` `Tau_vs_W184_Charm`), and chunk-cluster bootstrap (`B=2000`) across ALL key pairs
     (`E4-A vs EC-2/EC-6`, `E4-B vs E4-A`, `E4-E vs E4-A/B/C/D`, `E4-F vs E4-E`), evaluates ALL Wave 0
     & Wave 1 Go/Kill verdicts, copies the flagship winning checkpoint, and writes
     `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase3/phase3_e4_scaling_scorecard.json`.

Strict Blinding (`Gen5SealAuditGuard`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY (`train80k`, `train400k`, `dev_screen`,
  `dev_val`). ZERO reads/touches of `Dev-Holdout (r == 15)`, `Cal-A`, `Cut-B`, `Confirm`,
  `sealed_truth_meta/`, `MC 10081-10084`, or `v6_clean_v3`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import importlib
import inspect
import json
import math
from pathlib import Path
import shutil
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn

from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    apply_carl_logit_calibrator,
    atlas_five_gate_diagnostics,
    fit_carl_logit_calibrator,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_RUNS_DIR,
    Phase2ModelInterface,
    compare_phase2_models_paired,
    extract_phase2_headline,
    extract_phase2_meta,
    infer_phase2_model,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    PHASE3_CKPT_DIR,
    PHASE3_RUNS_DIR,
    PHASE3_SCORECARD_JSON,
    Phase3CSRLoader,
    Phase3TrainConfig,
    StratumRoutedNPHeadV3,
    SymmetricSparseSafeEBPVPullCalibrator,
    build_200k_inmemory_subset_indices_and_weights,
    evaluate_phase3_go_kill_gates,
    evaluate_phase3_scorecard,
    fit_stratum_routed_head_b_v3_on_train,
    load_phase3_shard_context,
    train_phase3_model,
)
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)

TRAINABLE_RUNGS: tuple[str, ...] = ("E4-A", "E4-B", "E4-C", "E4-D", "E4-E", "E4-F")

RUNG_SPECS: dict[str, dict[str, Any]] = {
    "E4-A": {
        "split": "train80k",
        "model_kind": "unified",
        "weight_mode": "phase2_bal_ht",
        "stage2_use_ht": True,
        "subset_n": 0,
        "description": "Pinpoint-Gen5-Unified on Train80k (Pure Architecture Gate, zero data confound)",
    },
    "E4-B": {
        "split": "train400k",
        "model_kind": "unified",
        "weight_mode": "rn_la",
        "stage2_use_ht": True,
        "subset_n": 200_000,
        "description": "Pinpoint-Gen5-Unified on 200k in-memory subset (RN-LA S1 + HT S2, 0 GB extra EOS)",
    },
    "E4-C": {
        "split": "train400k",
        "model_kind": "unified",
        "weight_mode": "scalar_ht",
        "stage2_use_ht": True,
        "subset_n": 0,
        "description": "Pinpoint-Gen5-Unified on 400k (Scalar w_HT S1 + HT S2, paired RN-LA control)",
    },
    "E4-D": {
        "split": "train400k",
        "model_kind": "unified",
        "weight_mode": "naive_unweighted",
        "stage2_use_ht": False,
        "subset_n": 0,
        "description": "Pinpoint-Gen5-Unified on 400k (Naive Unweighted S1 + S2, mandatory negative control)",
    },
    "E4-E": {
        "split": "train400k",
        "model_kind": "unified",
        "weight_mode": "rn_la",
        "stage2_use_ht": True,
        "subset_n": 0,
        "description": "Pinpoint-Gen5-Unified on 400k (Theorem 3.1 RN-LA S1 + HT S2, Phase 3 Flagship)",
    },
    "E4-F": {
        "split": "train400k",
        "model_kind": "zero_mha",
        "weight_mode": "rn_la",
        "stage2_use_ht": True,
        "subset_n": 0,
        "description": "SpConvLCARawPETNet (100% Zero-MHA) on 400k (RN-LA S1 + HT S2, Zero-Transformer backup)",
    },
}


def rung_slug(rung: str) -> str:
    return rung.strip().lower().replace("-", "_")


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True


def _split_state_dicts(model: Phase2ModelInterface) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Save backbone and Stage-2 `stratum_tail_head` separately so strict reload never fails."""
    full_sd = model.state_dict()
    backbone_sd = {k: v for k, v in full_sd.items() if not k.startswith("stratum_tail_head.")}
    tail_sd = (
        model.stratum_tail_head.state_dict()
        if getattr(model, "stratum_tail_head", None) is not None
        else None
    )
    return backbone_sd, tail_sd


def build_phase3_model(
    model_kind: str,
    *,
    seed: int = 42,
    e1_ckpt_path: str | Path | None = "auto",
    enable_stream_b: bool = True,
) -> Phase2ModelInterface:
    """Dynamically resolve & instantiate `PinpointGen5UnifiedNet` (`unified`) or `SpConvLCARawPETNet` (`zero_mha`)."""
    mod = importlib.import_module("analysis.flavour.gen5.phase3.unified_spconv_moe_pvsi")
    kind = model_kind.strip().lower()
    if kind == "unified":
        fn_names = ("build_unified_model", "create_unified_model", "build_pinpoint_gen5_unified")
        cls_names = ("PinpointGen5UnifiedNet", "PinpointGen5Unified")
    elif kind == "zero_mha":
        fn_names = ("build_e4f_zero_mha_model", "build_zero_mha_model", "create_zero_mha_model", "build_spconv_lca_rawpet")
        cls_names = ("SpConvLCARawPETNet", "SpConvLCARawPET")
    else:
        raise ValueError(f"Unknown model_kind {model_kind!r}; expected 'unified' or 'zero_mha'")

    target: Any = None
    for fn in fn_names:
        if hasattr(mod, fn):
            target = getattr(mod, fn)
            break
    if target is None:
        for cn in cls_names:
            if hasattr(mod, cn):
                target = getattr(mod, cn)
                break
    if target is None:
        raise ImportError(
            f"Could not find Phase 3 builder/class for kind={kind!r} in unified_spconv_moe_pvsi.py"
        )

    sig = inspect.signature(target)
    kwargs: dict[str, Any] = {}
    if "seed" in sig.parameters:
        kwargs["seed"] = int(seed)
    if "e1_ckpt_path" in sig.parameters:
        kwargs["e1_ckpt_path"] = e1_ckpt_path
    elif "cal_ckpt_path" in sig.parameters:
        kwargs["cal_ckpt_path"] = e1_ckpt_path
    if "enable_stream_b" in sig.parameters:
        kwargs["enable_stream_b"] = bool(enable_stream_b)
    elif "use_stream_b" in sig.parameters:
        kwargs["use_stream_b"] = bool(enable_stream_b)

    model = target(**kwargs)
    if not isinstance(model, Phase2ModelInterface):
        raise TypeError(f"Model {type(model).__name__} must subclass Phase2ModelInterface")

    if kind == "zero_mha":
        bad_mha = [
            f"{n}:{type(m).__name__}"
            for n, m in model.named_modules()
            if isinstance(m, (nn.MultiheadAttention, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer))
            or "MultiheadAttention" in type(m).__name__
        ]
        if bad_mha:
            raise AssertionError(f"E4-F zero_mha violated zero-Transformer rule: {bad_mha}")
    return model


def _compute_atlas_5gate_summary(
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Run CARL-calibrated ATLAS 5-gate NSBI closure diagnostics on Dev-Val (matching Phase 2 contract)."""
    cal = fit_carl_logit_calibrator(
        np.asarray(screen_preds["proc5_logits"], dtype=np.float64),
        screen_meta["label_4"],
        has_charm_dev=screen_meta.get("charm_flag"),
        weights_dev=screen_meta.get("ht_weight"),
    )
    g_va = apply_carl_logit_calibrator(np.asarray(val_preds["proc5_logits"], dtype=np.float64), cal)
    nsbi_obs = val_meta.get("nsbi_obs", {})
    n_va = len(val_meta["label_4"])
    obs = {
        "s_np": np.asarray(val_preds.get("s_np", val_preds["s_tau"]), dtype=np.float64),
        "log1p_scint_pe": np.log1p(
            np.maximum(np.asarray(nsbi_obs.get("scint_pe_sum", np.zeros(n_va)), dtype=np.float64), 0.0)
        ),
        "pi0_em_frac": np.asarray(nsbi_obs.get("pi0_em_frac", np.zeros(n_va)), dtype=np.float64),
    }
    ch = np.clip(np.asarray(val_meta["regime_obs_id"], dtype=np.int64), 0, 3)
    diag = atlas_five_gate_diagnostics(
        g_va,
        val_meta["label_4"],
        obs,
        has_charm=val_meta.get("charm_flag"),
        event_weights=val_meta.get("ht_weight"),
        channel_id=ch,
        syst_cfg=NSBISystematicsConfig(),
    )
    g1 = bool(diag.get("gate1_carl_calibration", {}).get("passed", False))
    g2 = bool(diag.get("gate2_reweighting_closure", {}).get("passed", False))
    g3 = bool(diag.get("gate3_morphing_closure", {}).get("passed", False))
    g5 = bool(diag.get("gate5_unbinned_vs_binned", {}).get("passed_unbinned_ge_binned", False))
    diag["all_available_gates_passed"] = bool(g1 and g2 and g3 and g5)
    diag["n_available_gates_passed"] = int(g1) + int(g2) + int(g3) + int(g5)
    return diag


def _load_preds_dict_from_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Reload compact `(screen_preds, val_preds)` dicts from a saved `*_preds.npz` file."""
    with np.load(path, allow_pickle=False) as zp:
        sc = {
            "probs4": np.asarray(zp["screen_probs4"], dtype=np.float32),
            "s_np": np.asarray(zp["screen_s_np"], dtype=np.float32),
            "s_tau": np.asarray(zp["screen_s_tau"], dtype=np.float32),
            "proc5_logits": np.asarray(zp["screen_proc5_logits"], dtype=np.float32),
        }
        va = {
            "probs4": np.asarray(zp["val_probs4"], dtype=np.float32),
            "s_np": np.asarray(zp["val_s_np"], dtype=np.float32),
            "s_tau": np.asarray(zp["val_s_tau"], dtype=np.float32),
            "charm_logit": np.asarray(zp["val_charm_logit"], dtype=np.float32),
            "proc5_logits": np.asarray(zp["val_proc5_logits"], dtype=np.float32),
            "v_pv_mm": np.asarray(zp["val_v_pv_mm"], dtype=np.float32),
            "scale_pv_mm": np.asarray(zp["val_scale_pv_mm"], dtype=np.float32),
        }
    return sc, va


# ---------------------------------------------------------------------------
# 1. Single-Rung Full Training, Stage-2 Calibration & Evaluation (`run_one`)
# ---------------------------------------------------------------------------


def run_one_rung(args: argparse.Namespace) -> dict[str, Any]:
    """Train, Stage-2 calibrate, audit, and save one Phase 3 rung (`E4-A .. E4-F`)."""
    t_start = time.time()
    rung = args.rung.strip().upper()
    if rung not in RUNG_SPECS:
        raise ValueError(f"Unknown rung {rung!r}; expected one of {tuple(RUNG_SPECS)}")
    spec = RUNG_SPECS[rung]
    seed = int(args.seed)
    _set_seed(seed)

    dev = torch.device("cuda:0" if torch.cuda.is_available() and not args.cpu else "cpu")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "CPU"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{rung_slug(rung)}_s{seed}"

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        # 1. Load training shard (`train80k` or `train400k` via mmap) + optional 200k in-memory subset (`C7`)
        ctx_tr = load_phase3_shard_context(spec["split"], cache_root=Path(args.cache_root) if args.cache_root else None)
        tr_shard = ctx_tr["shard"]
        n_shard = len(tr_shard)

        subset_manifest: dict[str, Any] | None = None
        override_ht: np.ndarray | None = None
        override_rn: np.ndarray | None = None
        if int(spec["subset_n"]) > 0:
            sub = build_200k_inmemory_subset_indices_and_weights(
                tr_shard,
                target_total=int(spec["subset_n"]),
                seed=2026334,
            )
            tr_indices = sub["indices"]
            override_ht = sub["ht_weight"]
            override_rn = sub["rn_log_u7"]
            subset_manifest = sub["manifest"]
            print(
                f"[Phase3 {rung} s{seed}] In-memory 200k subset: {len(tr_indices):,}/{n_shard:,} "
                f"(HT sum={subset_manifest['ht_sum_out']:,.1f}, rel_err={subset_manifest['ht_rel_err']:.2e})",
                flush=True,
            )
        else:
            tr_indices = np.arange(n_shard, dtype=np.int64)

        if args.max_train_events > 0 and len(tr_indices) > args.max_train_events:
            tr_indices = tr_indices[: int(args.max_train_events)]
            if override_ht is not None:
                override_ht = override_ht[: len(tr_indices)]
            if override_rn is not None:
                override_rn = override_rn[: len(tr_indices)]

        # Pre-extract compact training metadata needed for Stage-2 BEFORE freeing `ctx_tr`!
        tr_y4 = np.asarray(tr_shard["label_4"][tr_indices], dtype=np.int64)
        tr_bgp = np.asarray(tr_shard["bg_proc_id"][tr_indices], dtype=np.int64)
        tr_reg = np.asarray(tr_shard["regime_obs_id"][tr_indices], dtype=np.int64)
        tr_htw = (
            override_ht.astype(np.float32, copy=False)
            if override_ht is not None
            else np.asarray(tr_shard["ht_weight"][tr_indices], dtype=np.float32)
        )

        # Build model
        cal_ckpt = None if str(args.cal_ckpt_path).lower() in ("none", "null", "") else args.cal_ckpt_path
        model = build_phase3_model(
            spec["model_kind"],
            seed=seed,
            e1_ckpt_path=cal_ckpt,
            enable_stream_b=(not args.prune_stream_b),
        ).to(dev)
        n_params = int(sum(p.numel() for p in model.parameters()))
        print(
            f"[Phase3 {rung} s{seed}] model={type(model).__name__} ({n_params/1e6:.2f}M params) "
            f"split={spec['split']} n_tr={len(tr_indices):,} weight_mode={spec['weight_mode']} "
            f"stream_b={not args.prune_stream_b} dev={gpu_name}",
            flush=True,
        )

        # 2. Pre-training Gate-A (atol=0.0) & single-event i.i.d. (<= 1e-5) on real Front30_obs probe batch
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
        model.eval()
        gate_pre = verify_gen5_truth_invariance(model, probe_b, atol=0.0)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-train Gate-A FAILED for {rung}: {gate_pre}")
        iid_pre = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_pre["passed"]:
            raise RuntimeError(f"Pre-train i.i.d. FAILED for {rung}: {iid_pre}")
        del probe_loader

        # 3. Stage-1 Training
        tr_loader = Phase3CSRLoader(
            tr_shard,
            tr_indices,
            batch_size=int(args.batch_size),
            shuffle=True,
            seed=seed,
            include_truth=True,
            bal_ht_weights=ctx_tr.get("bal_ht_weights"),
            override_ht_weights=override_ht,
            override_rn_log_u7=override_rn,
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
            weight_mode=str(spec["weight_mode"]),
        )
        tr_hist = train_phase3_model(model, tr_loader, dev, cfg=cfg, rung_name=tag)
        del tr_loader
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 4. Frozen Train Inference -> Stage-2 3-Stratum `StratumRoutedNPHeadV3` (`C3`)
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
            use_ht_weights=bool(spec["stage2_use_ht"]),
            enable_inferno=True,
            lambda_inferno=0.08,
        )

        # Post-Stage-2 Gate-A & i.i.d. audit with attached `StratumRoutedNPHeadV3`
        model.eval()
        gate_post = verify_gen5_truth_invariance(model, probe_b, atol=0.0)
        if not gate_post["passed"]:
            raise RuntimeError(f"Post-Stage2 Gate-A FAILED for {rung}: {gate_post}")
        iid_post = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_post["passed"]:
            raise RuntimeError(f"Post-Stage2 i.i.d. FAILED for {rung}: {iid_post}")

        # Release ALL training shard buffers BEFORE opening dev_screen + dev_val (keeps RSS <= 8 GB!)
        del tr_preds, probe_b, ctx_tr, tr_shard, tr_y4, tr_bgp, tr_reg, tr_htw, override_ht, override_rn
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # 5. Pure-Observable Inference on `Dev-Screen (r==10)` & `Dev-Val (r==11)`
        cache_root = Path(args.cache_root) if args.cache_root else None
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

        # 6. Symmetric Sparse-Safe EB Pull Calibration (`C3`) + Universal 7-Group Scorecard + ATLAS 5-Gate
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
            seed=2026334 + seed,
        )
        eb_cal.apply_to_model(model)

        # 7. Save compact `_preds.npz` + split checkpoint `.pt` BEFORE optional ATLAS diagnostics
        #    so any post-eval diagnostic issue can NEVER lose a trained GPU checkpoint!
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
                "model_kind": spec["model_kind"],
                "model_class": type(model).__name__,
                "enable_stream_b": (not args.prune_stream_b),
                "weight_mode": spec["weight_mode"],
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
            "stage": "stage334_phase3_e4_scaling",
            "rung": rung,
            "seed": seed,
            "description": spec["description"],
            "split": spec["split"],
            "model_kind": spec["model_kind"],
            "model_class": type(model).__name__,
            "enable_stream_b": (not args.prune_stream_b),
            "weight_mode": spec["weight_mode"],
            "stage2_use_ht": bool(spec["stage2_use_ht"]),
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
            "subset_200k_manifest": subset_manifest,
            "train_history": tr_hist,
            "head_b_v3_summary": head_b_hist,
            "eb_pull_diagnostics": eb_cal.fit_diagnostics_,
            "atlas_five_gate_diagnostics": atlas_5g,
            "headline": headline,
            "scorecard": card,
            "preds_path": str(preds_path),
            "ckpt_path": str(ckpt_path),
        }
        res_path = out_dir / f"{tag}.json"
        _write_json(res_path, summary)
        print(f"[Phase3 {rung} s{seed}] DONE in {summary['wall_time_s']:.1f}s -> {res_path}", flush=True)
        print(f"[Phase3 {rung} s{seed}] Headline: {json.dumps(headline, indent=2)}", flush=True)
        return summary


# ---------------------------------------------------------------------------
# 2. Multi-Rung Scorecard Aggregation, Paired Tests & Go/Kill Verdicts
# ---------------------------------------------------------------------------


def aggregate_phase3_scaling(args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate all completed `E4-A..F` runs into `phase3_e4_scaling_scorecard.json`."""
    runs_dir = Path(args.runs_dir)
    out_json = Path(args.output_json)
    PHASE3_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    cache_root = Path(args.cache_root) if args.cache_root else None

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        ctx_sc = load_phase3_shard_context("dev_screen", cache_root=cache_root)
        ctx_va = load_phase3_shard_context("dev_val", cache_root=cache_root)
        sc_meta = extract_phase2_meta(ctx_sc["shard"])
        va_meta = extract_phase2_meta(ctx_va["shard"])
        del ctx_sc, ctx_va
        gc.collect()

        per_rung_runs: dict[str, list[dict[str, Any]]] = {}
        for rg in TRAINABLE_RUNGS:
            pref = rung_slug(rg)
            for p in sorted(runs_dir.glob(f"{pref}_s*.json")):
                per_rung_runs.setdefault(rg, []).append(json.loads(p.read_text()))

        rung_summaries: dict[str, Any] = {}
        rungs_mean: dict[str, dict[str, Any]] = {}
        preds_s42_paths: dict[str, Path] = {}

        best_rung: str | None = None
        best_comp = -1e9
        best_ckpt_src: Path | None = None

        for rg in TRAINABLE_RUNGS:
            runs = per_rung_runs.get(rg, [])
            if not runs:
                continue
            seeds = [int(r["seed"]) for r in runs]
            h_keys = sorted({k for r in runs for k in r.get("headline", {}).keys()})
            h_mean: dict[str, Any] = {}
            h_std: dict[str, Any] = {}
            for hk in h_keys:
                vals = [r["headline"][hk] for r in runs if hk in r.get("headline", {})]
                if all(isinstance(v, bool) for v in vals):
                    h_mean[hk] = bool(all(vals))
                    h_std[hk] = 0.0
                else:
                    fvals = [float(v) for v in vals if isinstance(v, (int, float)) and math.isfinite(float(v))]
                    h_mean[hk] = float(np.mean(fvals)) if fvals else float("nan")
                    h_std[hk] = float(np.std(fvals)) if len(fvals) > 1 else 0.0

            rungs_mean[rg] = h_mean
            for r in runs:
                if int(r["seed"]) == 42 and r.get("preds_path") and Path(r["preds_path"]).is_file():
                    preds_s42_paths[rg] = Path(r["preds_path"])

            # Composite selection score (excluding negative control E4-D)
            comp = (
                float(h_mean.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
                + 2.0 * float(h_mean.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0))
                + 0.4 * float(h_mean.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0))
                + 0.15 * float(h_mean.get("z0_sys_4regime_plus_cr", 0.0))
            )
            if rg != "E4-D" and comp > best_comp:
                best_comp = comp
                best_rung = rg
                # Pick highest composite-score seed checkpoint of winning rung (immune to isotonic Z0 tail spikes)
                def _seed_composite(rr: Mapping[str, Any]) -> float:
                    hh = rr.get("headline", {})
                    return (
                        float(hh.get("Full_Target_Tau_at_1pct_FPR_pct", -1.0))
                        + 2.0 * float(hh.get("Full_Target_Tau_at_0p1pct_FPR_pct", -1.0))
                        + 0.4 * float(hh.get("Front30_obs_Tau_at_1pct_FPR_pct", -1.0))
                    )

                best_run = max(runs, key=_seed_composite)
                if best_run.get("ckpt_path") and Path(best_run["ckpt_path"]).is_file():
                    best_ckpt_src = Path(best_run["ckpt_path"])

            rung_summaries[rg] = {
                "n_seeds": len(runs),
                "seeds": seeds,
                "split": runs[0].get("split"),
                "weight_mode": runs[0].get("weight_mode"),
                "model_class": runs[0].get("model_class"),
                "n_params": int(runs[0].get("n_params", 0)),
                "peak_vram_mb_mean": float(np.mean([float(r.get("peak_vram_mb", 0.0)) for r in runs])),
                "wall_time_s_mean": float(np.mean([float(r.get("wall_time_s", 0.0)) for r in runs])),
                "seal_violations_total": int(sum(int(r.get("seal_violations", 0)) for r in runs)),
                "max_gate_a_diff": float(max(float(r.get("gate_a_post_diff", 0.0)) for r in runs)),
                "max_iid_diff": float(max(float(r.get("iid_post_diff", 0.0)) for r in runs)),
                "pulls_9of9_by_seed": {
                    str(r["seed"]): bool(r.get("headline", {}).get("pv_pulls_passed_9_of_9", False)) for r in runs
                },
                "atlas_5gate_by_seed": {
                    str(r["seed"]): bool(r.get("headline", {}).get("atlas_5gate_passed", False)) for r in runs
                },
                "headline_mean": h_mean,
                "headline_std": h_std,
                "per_seed_headlines": {str(r["seed"]): r.get("headline", {}) for r in runs},
            }

        # Include Phase 2 anchor predictions (`EC-2 s42`, `EC-6 s42`) for exact paired Pure Architecture Gate tests
        for p2_name, p2_fn in (("EC-2", "ec_2_s42_preds.npz"), ("EC-6", "ec_6_s42_preds.npz")):
            p2_p = PHASE2_RUNS_DIR / p2_fn
            if p2_p.is_file():
                preds_s42_paths[p2_name] = p2_p

        # Paired statistical tests (`s42`, exact McNemar + DeLong + B=2000 chunk-cluster bootstrap)
        pair_specs: list[tuple[str, str, str]] = [
            ("E4-A_vs_EC-2", "EC-2", "E4-A"),
            ("E4-A_vs_EC-6", "EC-6", "E4-A"),
            ("E4-B_vs_E4-A", "E4-A", "E4-B"),
            ("E4-E_vs_E4-A", "E4-A", "E4-E"),
            ("E4-E_vs_E4-B", "E4-B", "E4-E"),
            ("E4-E_vs_E4-C", "E4-C", "E4-E"),
            ("E4-E_vs_E4-D", "E4-D", "E4-E"),
            ("E4-F_vs_E4-E", "E4-E", "E4-F"),
        ]
        preds_cache: dict[str, tuple[dict[str, np.ndarray], dict[str, np.ndarray]]] = {}
        paired_tests: dict[str, Any] = {}
        for pname, key_a, key_b in pair_specs:
            if key_a not in preds_s42_paths or key_b not in preds_s42_paths:
                continue
            if key_a not in preds_cache:
                preds_cache[key_a] = _load_preds_dict_from_npz(preds_s42_paths[key_a])
            if key_b not in preds_cache:
                preds_cache[key_b] = _load_preds_dict_from_npz(preds_s42_paths[key_b])
            sc_a, va_a = preds_cache[key_a]
            sc_b, va_b = preds_cache[key_b]
            paired_tests[pname] = compare_phase2_models_paired(
                preds_a_screen=sc_a,
                preds_a_val=va_a,
                preds_b_screen=sc_b,
                preds_b_val=va_b,
                screen_meta=sc_meta,
                val_meta=va_meta,
                n_boot=int(args.n_boot),
                seed=2026334,
            )

        verdicts = evaluate_phase3_go_kill_gates(rungs_mean)
        # Augment E4-E exit verdict with ATLAS 5-gate status if E4-E is present
        if "E4-E" in verdicts and "E4-E" in rung_summaries:
            a5_ok = bool(rung_summaries["E4-E"]["headline_mean"].get("atlas_5gate_passed", False))
            verdicts["E4-E"]["atlas_5gate_passed_all_seeds"] = a5_ok
            if not a5_ok and verdicts["E4-E"]["verdict"] == "PASS_PHASE3_FLAGSHIP_EXIT":
                verdicts["E4-E"]["verdict"] = "PARTIAL_SCALING_REVIEW"

        best_ckpt_dst: str | None = None
        if best_rung is not None and best_ckpt_src is not None and best_ckpt_src.is_file():
            dst = PHASE3_CKPT_DIR / f"best_phase3_{rung_slug(best_rung)}.pt"
            shutil.copy2(best_ckpt_src, dst)
            best_ckpt_dst = str(dst)

        assert len(guard.violations) == 0, f"SealAuditGuard violations during aggregation: {guard.violations}"
        payload = {
            "stage": "stage334_phase3_e4_scaling",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "n_boot": int(args.n_boot),
            "n_rungs_completed": len(rung_summaries),
            "rungs_completed": list(rung_summaries.keys()),
            "best_rung": best_rung,
            "best_checkpoint": best_ckpt_dst,
            "go_kill_verdicts": verdicts,
            "paired_tests_s42": paired_tests,
            "rungs": rung_summaries,
        }
        _write_json(out_json, payload)
        print(
            f"[Phase3 Aggregate] Wrote {out_json} "
            f"(completed={list(rung_summaries.keys())}, best={best_rung}, seal=0)",
            flush=True,
        )
        print(f"[Phase3 Aggregate] Verdicts: {json.dumps(verdicts, indent=2)}", flush=True)
        return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 334 Phase 3 (E4-A..F) Unified Scaling Runner & Aggregator")
    ap.add_argument("--mode", required=True, choices=("run_one", "aggregate"))
    ap.add_argument("--rung", type=str, default="E4-A", choices=TRAINABLE_RUNGS)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=2e-4)
    ap.add_argument("--cal-warmup-epochs", type=int, default=2)
    ap.add_argument("--cal-lr-mult", type=float, default=0.15)
    ap.add_argument("--cal-ckpt-path", type=str, default="auto")
    ap.add_argument("--prune-stream-b", action="store_true", help="Disable Stream B RawPix-PET if E4-A triggers prune")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--max-train-events", type=int, default=0)
    ap.add_argument("--max-eval-events", type=int, default=0)
    ap.add_argument("--cache-root", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(PHASE3_RUNS_DIR))
    ap.add_argument("--runs-dir", type=str, default=str(PHASE3_RUNS_DIR))
    ap.add_argument("--output-json", type=str, default=str(PHASE3_SCORECARD_JSON))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "run_one":
        run_one_rung(args)
    else:
        aggregate_phase3_scaling(args)


if __name__ == "__main__":
    main()
