"""Unified Stage 333 Phase 2 (`EC-1 .. EC-6`) Six-Paradigm Falsification Runner & Aggregator.

CLI Modes:
  1. `--mode run_one --scheme EC-1|EC-2|EC-3|EC-5|EC-6 --seed 42|43`:
     Trains one full Phase 2 scheme with Stage-1 (`2`-ep `E1-E` warmup freeze -> `0.15x` LR
     co-adaptation, `0.40 * Front30_obs` representation CE, `gamma_head == 1.0` grad capping),
     Stage-2 observable-stratum-routed `StratumRoutedNPHead` (`Delta D3`), `Gate-A atol=0.0`
     & single-event i.i.d. (`<= 1e-5`) audits, `SparseSafeEmpiricalBayesPVPullCalibrator`
     (`Delta D5`), universal 7-group scorecard + ATLAS NSBI, and saves:
       - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs/<slug>_s<seed>.json`
       - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs/<slug>_s<seed>.pt`
       - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/runs/<slug>_s<seed>_preds.npz`
     When `--scheme EC-1 --seed 42` finishes, also persists frozen embeddings to
     `checkpoints/ec1_s42_frozen_emb.npz` for identical-backbone `EC-4` probing.
  2. `--mode run_ec4 --seed 42 --ec1-emb-path auto|<path>`:
     Runs `EC-4: Pinpoint-HypothesisSBI` strictly on frozen `EC-1 s42` embeddings (`bs=512`,
     zero encoder retraining, `< 0.4 GPU-h`), reporting exact `median_iwae_ess` (`K=32` Sobol-QMC)
     and Hermans SBC expected coverage (`< 5%` gate).
  3. `--mode aggregate`:
     Merges all `EC-1..EC-6` runs, computes paired McNemar (`s_np`), paired DeLong (`Global` &
     `Front30_obs` `Tau_vs_W184_Charm`), and chunk-cluster bootstrap (`B=2000`), renders ALL 6
     formal Go/Kill verdicts, copies the winning checkpoint, and writes
     `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/phase2_6scheme_scorecard.json`.

Strict Blinding (`Gen5SealAuditGuard`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY (`train80k`, `dev_screen`, `dev_val`).
  ZERO reads/touches of `Dev-Holdout (r==15)`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`,
  `MC 10081-10084`, or `v6_clean_v3`.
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
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch

from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    apply_carl_logit_calibrator,
    atlas_five_gate_diagnostics,
    fit_carl_logit_calibrator,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_CKPT_DIR,
    PHASE2_RUNS_DIR,
    PHASE2_SCHEMES,
    PHASE2_SCORECARD_JSON,
    Phase2CSRLoader,
    Phase2ModelInterface,
    Phase2TrainConfig,
    compare_phase2_models_paired,
    evaluate_phase2_go_kill_gates,
    evaluate_phase2_scorecard,
    extract_phase2_headline,
    extract_phase2_meta,
    fit_stratum_routed_head_b_on_train,
    infer_phase2_model,
    load_frozen_ec1_embeddings,
    load_phase2_shard_context,
    save_frozen_ec1_embeddings,
    train_phase2_scheme,
)
from analysis.flavour.gen5.phase2.ec4_hypothesis_sbi import (
    PinpointHypothesisSBI,
    evaluate_ec4_hermans_coverage,
)
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)

SCHEME_TO_MODULE: dict[str, str] = {
    "EC-1": "analysis.flavour.gen5.phase2.ec1_gn2_kin_np",
    "EC-2": "analysis.flavour.gen5.phase2.ec2_spconv_lca",
    "EC-3": "analysis.flavour.gen5.phase2.ec3_condense_hgp",
    "EC-4": "analysis.flavour.gen5.phase2.ec4_hypothesis_sbi",
    "EC-5": "analysis.flavour.gen5.phase2.ec5_direct_np_nsbi",
    "EC-6": "analysis.flavour.gen5.phase2.ec6_regime_moe",
}


def scheme_slug(scheme: str) -> str:
    return scheme.strip().lower().replace("-", "_")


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


def build_phase2_scheme(
    scheme: str,
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
) -> Phase2ModelInterface:
    """Dynamically resolve and instantiate any `EC-1 .. EC-6` `Phase2ModelInterface` subclass."""
    key = scheme.strip().upper()
    if key not in SCHEME_TO_MODULE:
        raise ValueError(f"Unknown Phase 2 scheme {scheme!r}; expected one of {tuple(SCHEME_TO_MODULE)}")
    mod = importlib.import_module(SCHEME_TO_MODULE[key])

    candidates: list[type[Phase2ModelInterface]] = []
    for _, obj in inspect.getmembers(mod, inspect.isclass):
        if (
            issubclass(obj, Phase2ModelInterface)
            and obj is not Phase2ModelInterface
            and obj.__module__ == mod.__name__
        ):
            candidates.append(obj)
    if not candidates:
        raise RuntimeError(f"No Phase2ModelInterface subclass found in {mod.__name__}")
    cls = candidates[0]

    sig = inspect.signature(cls.__init__)
    kwargs: dict[str, Any] = {}
    if "seed" in sig.parameters:
        kwargs["seed"] = int(seed)
    if cal_ckpt_path is not None:
        if "cal_ckpt_path" in sig.parameters:
            kwargs["cal_ckpt_path"] = cal_ckpt_path
        elif "e1_ckpt_path" in sig.parameters:
            kwargs["e1_ckpt_path"] = cal_ckpt_path
    return cls(**kwargs)


def _default_batch_sizes(scheme: str) -> tuple[int, int]:
    s = scheme.strip().upper()
    if s == "EC-5":
        return 64, 128
    if s == "EC-3":
        return 96, 192
    if s == "EC-4":
        return 512, 1024
    return 128, 256


class _FrozenEmbeddingBatchLoader:
    """Fast in-memory mini-batch loader over frozen `EC-1` embeddings for `EC-4` (`bs=512`)."""

    def __init__(
        self,
        emb_dict: Mapping[str, np.ndarray],
        *,
        meta: Mapping[str, Any] | None = None,
        bal_ht_weights: np.ndarray | None = None,
        extra_obs: Mapping[str, np.ndarray] | None = None,
        batch_size: int = 512,
        shuffle: bool = False,
        seed: int = 42,
        include_truth: bool = False,
    ) -> None:
        self.emb_dict = emb_dict
        self.meta = meta
        self.bal_ht_weights = bal_ht_weights
        self.extra_obs = extra_obs or {}
        self.n_events = int(len(emb_dict["z_fuse"]))
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)
        self.include_truth = bool(include_truth)
        self.epoch_counter = 0

    def __len__(self) -> int:
        return max(1, math.ceil(self.n_events / self.batch_size))

    def build_slice(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        batch: dict[str, torch.Tensor] = {}
        for k, arr in self.emb_dict.items():
            batch[k] = torch.from_numpy(np.ascontiguousarray(arr[idx]))
        for k, arr in self.extra_obs.items():
            batch[k] = torch.from_numpy(np.ascontiguousarray(arr[idx]))
        if self.include_truth and self.meta is not None:
            for tk in (
                "label_4",
                "label_7",
                "bg_proc_id",
                "charm_flag",
                "ht_weight",
                "vertex_xyz_mm",
                "vertex_valid",
                "true_pt_miss_gev",
            ):
                if tk in self.meta:
                    batch[tk] = torch.from_numpy(np.ascontiguousarray(self.meta[tk][idx]))
            if self.bal_ht_weights is not None:
                batch["bal_ht_weight"] = torch.from_numpy(
                    np.ascontiguousarray(self.bal_ht_weights[idx].astype(np.float32, copy=False))
                )
        return batch

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        order = np.arange(self.n_events, dtype=np.int64)
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self.epoch_counter * 1009)
            rng.shuffle(order)
            self.epoch_counter += 1
        for st in range(0, self.n_events, self.batch_size):
            yield self.build_slice(order[st : st + self.batch_size])


def _extract_true_sv_xyz(shard: Any) -> np.ndarray | None:
    if all(k in shard for k in ("true_sv_x_mm", "true_sv_y_mm", "true_sv_z_mm")):
        return np.stack(
            [
                np.asarray(shard["true_sv_x_mm"], dtype=np.float32),
                np.asarray(shard["true_sv_y_mm"], dtype=np.float32),
                np.asarray(shard["true_sv_z_mm"], dtype=np.float32),
            ],
            axis=1,
        )
    return None


def _run_ec5_atlas_5gate_audit(
    sc_preds: Mapping[str, np.ndarray],
    sc_meta: Mapping[str, Any],
    va_preds: Mapping[str, np.ndarray],
    va_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Run ATLAS 5-gate NSBI closure diagnostics on `EC-5`'s 5-process CARL log-ratios."""
    raw_sc = np.asarray(sc_preds["proc5_logits"], dtype=np.float64)
    raw_va = np.asarray(va_preds["proc5_logits"], dtype=np.float64)
    cal = fit_carl_logit_calibrator(
        raw_sc,
        sc_meta["label_4"],
        has_charm_dev=sc_meta.get("charm_flag"),
        weights_dev=sc_meta.get("ht_weight"),
    )
    g_va = apply_carl_logit_calibrator(raw_va, cal)
    obs = {
        "s_np": np.asarray(va_preds.get("s_np", va_preds["s_tau"]), dtype=np.float64),
        "log1p_scint_pe": np.log1p(np.maximum(np.asarray(va_meta["nsbi_obs"]["scint_pe_sum"], dtype=np.float64), 0.0)),
        "pi0_em_frac": np.asarray(va_meta["nsbi_obs"]["pi0_em_frac"], dtype=np.float64),
    }
    ch = np.clip(np.asarray(va_meta["regime_obs_id"], dtype=np.int64), 0, 3)
    diag = atlas_five_gate_diagnostics(
        g_va,
        va_meta["label_4"],
        obs,
        has_charm=va_meta.get("charm_flag"),
        event_weights=va_meta.get("ht_weight"),
        channel_id=ch,
        syst_cfg=NSBISystematicsConfig(),
    )
    diag["all_available_gates_passed"] = bool(
        diag["gate1_carl_calibration"]["passed"]
        and diag["gate2_reweighting_closure"]["passed"]
        and diag["gate3_morphing_closure"]["passed"]
        and diag["gate5_unbinned_vs_binned"]["passed_unbinned_ge_binned"]
    )
    return diag


def run_single_scheme(args: argparse.Namespace) -> dict[str, Any]:
    """Train, calibrate, verify Gate-A & i.i.d., and evaluate one Phase 2 scheme (`EC-1/2/3/5/6`)."""
    scheme = str(args.scheme).strip().upper()
    if scheme == "EC-4":
        return run_ec4_probe(args)
    seed = int(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    PHASE2_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    bs_def, ebs_def = _default_batch_sizes(scheme)
    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else bs_def
    eval_batch_size = int(args.eval_batch_size) if int(args.eval_batch_size) > 0 else ebs_def

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        _set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        print(
            f"[Phase2] Starting {scheme} s{seed} on {device} ({gpu_name}), "
            f"epochs={args.epochs}, bs={batch_size}, eval_bs={eval_batch_size}"
        )

        ctx_tr = load_phase2_shard_context("train80k")
        ctx_sc = load_phase2_shard_context("dev_screen")
        ctx_va = load_phase2_shard_context("dev_val")
        sh_tr, sh_sc, sh_va = ctx_tr["shard"], ctx_sc["shard"], ctx_va["shard"]

        tr_idx = np.arange(len(sh_tr), dtype=np.int64)
        if args.max_train_events > 0 and args.max_train_events < len(sh_tr):
            rng = np.random.default_rng(seed)
            tr_idx = np.sort(rng.choice(len(sh_tr), size=int(args.max_train_events), replace=False))
        sc_idx = np.arange(len(sh_sc), dtype=np.int64)
        va_idx = np.arange(len(sh_va), dtype=np.int64)
        if args.max_eval_events > 0:
            sc_idx = sc_idx[: int(args.max_eval_events)]
            va_idx = va_idx[: int(args.max_eval_events)]

        tr_sv_xyz = _extract_true_sv_xyz(sh_tr)
        include_bar_csr = False  # All schemes (incl. EC-5) consume 0%-truncation (B, 2, 54, 40) grids!

        train_loader = Phase2CSRLoader(
            sh_tr,
            tr_idx,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            max_pix=int(args.max_pix),
            max_bars=4320,
            max_spec=32,
            include_truth=True,
            include_bar_csr=include_bar_csr,
            bal_ht_weights=ctx_tr["bal_ht_weights"],
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
            extra_sv_xyz=tr_sv_xyz,
        )

        model = build_phase2_scheme(scheme, seed=seed, cal_ckpt_path=args.cal_ckpt).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"[Phase2] Built {scheme}: {n_params/1e6:.2f}M total ({n_train_params/1e6:.2f}M trainable)")

        # 1. Pre-train Gate-A bitwise truth invariance (atol=0.0) & single-event i.i.d. (<= 1e-5)
        gate_loader = Phase2CSRLoader(
            sh_tr,
            tr_idx[:8],
            batch_size=8,
            shuffle=False,
            max_pix=int(args.max_pix),
            max_bars=4320,
            max_spec=32,
            include_truth=False,
            include_bar_csr=include_bar_csr,
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
        )
        gate_batch_cpu = gate_loader._build_one_batch(tr_idx[:8])
        gate_batch_dev = {k: v.to(device) for k, v in gate_batch_cpu.items()}
        model.eval()
        gate_pre = verify_gen5_truth_invariance(model, gate_batch_dev, atol=0.0)
        iid_pre = verify_single_event_iid_invariance(model, gate_batch_dev, atol=1e-5)
        print(
            f"[Phase2] Pre-train Gate-A={gate_pre['max_abs_diff']} "
            f"i.i.d.={iid_pre['max_abs_diff']:.2e}"
        )

        # 2. Stage-1 Training (with 2-ep E1-E warmup freeze -> 0.15x LR co-adaptation + Front30 CE)
        train_cfg = Phase2TrainConfig(
            epochs=int(args.epochs),
            batch_size=batch_size,
            lr=float(args.lr),
            weight_decay=2e-4,
            cal_warmup_epochs=int(args.cal_warmup_epochs),
            cal_lr_mult=0.15,
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=True,
            seed=seed,
        )
        tr_hist = train_phase2_scheme(model, train_loader, device, cfg=train_cfg, scheme_name=f"{scheme}_s{seed}")
        print(
            f"[Phase2] Stage-1 finished in {tr_hist['elapsed_s']:.1f}s "
            f"(peak_vram={tr_hist['peak_vram_mb']:.0f} MiB, amp={tr_hist['amp_dtype']})"
        )

        # 3. Stage-2 Observable-Stratum-Routed Head B (`StratumRoutedNPHead`, Delta D3)
        tr_eval_loader = Phase2CSRLoader(
            sh_tr,
            tr_idx,
            batch_size=eval_batch_size,
            shuffle=False,
            max_pix=int(args.max_pix),
            max_bars=4320,
            max_spec=32,
            include_truth=False,
            include_bar_csr=include_bar_csr,
            v_anchor_mm=ctx_tr["v_anchor_mm"],
            has_si_obs=ctx_tr["has_si_obs"],
            spec_feat=ctx_tr["spec_feat"],
            global_feat=ctx_tr["global_feat"],
        )
        tr_preds = infer_phase2_model(model, tr_eval_loader, device, use_amp=True)
        _, head_b_hist = fit_stratum_routed_head_b_on_train(
            model,
            tr_preds,
            label_4_train=np.asarray(sh_tr["label_4"][tr_idx], dtype=np.int64),
            ht_weight_train=np.asarray(sh_tr["ht_weight"][tr_idx], dtype=np.float32),
            bg_proc_id_train=np.asarray(sh_tr["bg_proc_id"][tr_idx], dtype=np.int64),
            has_front30_obs_train=np.asarray(sh_tr["has_front30_obs"][tr_idx], dtype=np.bool_),
            device=device,
            enable_inferno=True,
            lambda_inferno=0.08,
        )

        # Post-training Gate-A (atol=0.0) & single-event i.i.d. (<= 1e-5) check
        model.eval()
        gate_post = verify_gen5_truth_invariance(model, gate_batch_dev, atol=0.0)
        iid_post = verify_single_event_iid_invariance(model, gate_batch_dev, atol=1e-5)
        print(
            f"[Phase2] Post-train Gate-A={gate_post['max_abs_diff']} "
            f"i.i.d.={iid_post['max_abs_diff']:.2e}"
        )

        # 4. Pure-Observable Inference on Full Dev-Screen (r==10) & Dev-Val (r==11)
        sc_loader = Phase2CSRLoader(
            sh_sc, sc_idx, batch_size=eval_batch_size, shuffle=False,
            max_pix=int(args.max_pix), max_bars=4320, max_spec=32, include_truth=False,
            include_bar_csr=include_bar_csr,
            v_anchor_mm=ctx_sc["v_anchor_mm"], has_si_obs=ctx_sc["has_si_obs"],
            spec_feat=ctx_sc["spec_feat"], global_feat=ctx_sc["global_feat"],
        )
        va_loader = Phase2CSRLoader(
            sh_va, va_idx, batch_size=eval_batch_size, shuffle=False,
            max_pix=int(args.max_pix), max_bars=4320, max_spec=32, include_truth=False,
            include_bar_csr=include_bar_csr,
            v_anchor_mm=ctx_va["v_anchor_mm"], has_si_obs=ctx_va["has_si_obs"],
            spec_feat=ctx_va["spec_feat"], global_feat=ctx_va["global_feat"],
        )
        t_inf0 = time.time()
        sc_preds = infer_phase2_model(model, sc_loader, device, use_amp=True)
        va_preds = infer_phase2_model(model, va_loader, device, use_amp=True)
        print(f"[Phase2] Inference done in {time.time() - t_inf0:.1f}s (screen={len(sc_idx)}, val={len(va_idx)})")

        # Save frozen EC-1 s42 embeddings immediately for EC-4 identical-backbone probe!
        frozen_emb_path: Path | None = None
        if scheme == "EC-1" and seed == 42 and args.max_train_events <= 0 and args.max_eval_events <= 0:
            frozen_emb_path = PHASE2_CKPT_DIR / "ec1_s42_frozen_emb.npz"
            save_frozen_ec1_embeddings(
                frozen_emb_path,
                train_preds=tr_preds,
                screen_preds=sc_preds,
                val_preds=va_preds,
            )
            print(f"[Phase2] Saved frozen EC-1 s42 embeddings -> {frozen_emb_path}")
        del tr_preds
        gc.collect()

        # 5. Universal 7-Group Scorecard + Delta D5 Sparse-Safe EB PV Calibrator
        sc_meta = extract_phase2_meta(sh_sc, sc_idx)
        va_meta = extract_phase2_meta(sh_va, va_idx)
        card, eb_cal = evaluate_phase2_scorecard(
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
            use_tail_score=True,
            n_boot=int(args.n_boot),
            seed=2026333 + seed,
        )
        eb_cal.apply_to_model(model)
        headline = extract_phase2_headline(
            card,
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
        )

        # Optional EC-5 ATLAS 5-Gate NSBI Diagnostics
        atlas_5gate: dict[str, Any] | None = None
        if scheme == "EC-5":
            atlas_5gate = _run_ec5_atlas_5gate_audit(sc_preds, sc_meta, va_preds, va_meta)
            headline["atlas_5gate_passed"] = bool(atlas_5gate["all_available_gates_passed"])

        # 6. Persist compact predictions, split checkpoint, and run JSON
        tag = f"{scheme_slug(scheme)}_s{seed}"
        preds_path = out_dir / f"{tag}_preds.npz"
        save_npz: dict[str, np.ndarray] = {
            "screen_probs4": sc_preds["probs4"].astype(np.float32),
            "screen_s_np": sc_preds["s_np"].astype(np.float32),
            "screen_s_tau": sc_preds["s_tau"].astype(np.float32),
            "screen_proc5_logits": sc_preds["proc5_logits"].astype(np.float32),
            "val_probs4": va_preds["probs4"].astype(np.float32),
            "val_s_np": va_preds["s_np"].astype(np.float32),
            "val_s_tau": va_preds["s_tau"].astype(np.float32),
            "val_charm_logit": va_preds["charm_logit"].astype(np.float32),
            "val_proc5_logits": va_preds["proc5_logits"].astype(np.float32),
            "val_v_pv_mm": va_preds["v_pv_mm"].astype(np.float32),
            "val_scale_pv_mm": eb_cal.apply(va_preds["base_scale_pv_mm"], va_meta["regime_obs_id"]).astype(np.float32),
        }
        if "sally_tangents" in va_preds:
            save_npz["val_sally_tangents"] = va_preds["sally_tangents"].astype(np.float32)
        np.savez_compressed(preds_path, **save_npz)

        backbone_sd, tail_sd = _split_state_dicts(model)
        ckpt_path = out_dir / f"{tag}.pt"
        torch.save(
            {
                "scheme": scheme,
                "seed": seed,
                "n_params": int(n_params),
                "backbone_state_dict": backbone_sd,
                "stratum_tail_head_state_dict": tail_sd,
                "eb_multipliers": eb_cal.multipliers_.tolist(),
            },
            ckpt_path,
        )

        summary: dict[str, Any] = {
            "scheme": scheme,
            "seed": seed,
            "n_params": int(n_params),
            "n_train_params": int(n_train_params),
            "peak_vram_mb": float(tr_hist.get("peak_vram_mb", 0.0)),
            "gpu_name": gpu_name,
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "gate_a_max_abs_diff": float(gate_post["max_abs_diff"]),
            "iid_max_abs_diff": float(iid_post["max_abs_diff"]),
            "train_history": tr_hist,
            "head_b_summary": {
                k: (v[-1] if isinstance(v, list) and v else v) for k, v in head_b_hist.items()
            },
            "headline": headline,
            "scorecard": card,
            "preds_path": str(preds_path),
            "ckpt_path": str(ckpt_path),
        }
        if frozen_emb_path is not None:
            summary["frozen_ec1_embeddings_path"] = str(frozen_emb_path)
        if atlas_5gate is not None:
            summary["atlas_5gate_nsbi"] = atlas_5gate

        res_path = out_dir / f"{tag}.json"
        _write_json(res_path, summary)
        print(f"[Phase2] DONE {scheme} s{seed} in {summary['wall_time_s']:.1f}s -> {res_path}")
        print(f"[Phase2] Headline: {json.dumps(headline, indent=2)}")
        return summary


def run_ec4_probe(args: argparse.Namespace) -> dict[str, Any]:
    """Run `EC-4: Pinpoint-HypothesisSBI` strictly on frozen `EC-1 s42` embeddings (`< 0.4 GPU-h`)."""
    seed = int(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    emb_arg = str(getattr(args, "ec1_emb_path", "auto")).strip()
    emb_path = (
        PHASE2_CKPT_DIR / f"ec1_s{seed}_frozen_emb.npz"
        if emb_arg.lower() in ("", "auto")
        else Path(emb_arg)
    )
    if not emb_path.is_file():
        fallback = PHASE2_CKPT_DIR / "ec1_s42_frozen_emb.npz"
        if fallback.is_file():
            emb_path = fallback
        else:
            raise FileNotFoundError(
                f"Frozen EC-1 embeddings not found at {emb_path} or {fallback}. "
                "Run `--mode run_one --scheme EC-1 --seed 42` first!"
            )

    batch_size = int(args.batch_size) if int(args.batch_size) > 0 else 512
    eval_batch_size = int(args.eval_batch_size) if int(args.eval_batch_size) > 0 else 1024

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        _set_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        gpu_name = torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"
        print(f"[Phase2 EC-4] Loading frozen EC-1 embeddings from {emb_path} on {device} ({gpu_name})")

        emb = load_frozen_ec1_embeddings(emb_path)
        ctx_tr = load_phase2_shard_context("train80k")
        ctx_sc = load_phase2_shard_context("dev_screen")
        ctx_va = load_phase2_shard_context("dev_val")
        sh_tr, sh_sc, sh_va = ctx_tr["shard"], ctx_sc["shard"], ctx_va["shard"]

        tr_meta = extract_phase2_meta(sh_tr)
        if "true_pt_miss_gev" in sh_tr:
            tr_meta["true_pt_miss_gev"] = np.asarray(sh_tr["true_pt_miss_gev"], dtype=np.float32)
        tr_extra_obs = {
            "pix_double_mip_frac": np.asarray(sh_tr["pix_double_mip_frac"], dtype=np.float32),
            "regime_obs_id": np.asarray(sh_tr["regime_obs_id"], dtype=np.int64),
        }
        sc_extra_obs = {"regime_obs_id": np.asarray(sh_sc["regime_obs_id"], dtype=np.int64)}
        va_extra_obs = {"regime_obs_id": np.asarray(sh_va["regime_obs_id"], dtype=np.int64)}

        train_loader = _FrozenEmbeddingBatchLoader(
            emb["train"],
            meta=tr_meta,
            bal_ht_weights=ctx_tr["bal_ht_weights"],
            extra_obs=tr_extra_obs,
            batch_size=batch_size,
            shuffle=True,
            seed=seed,
            include_truth=True,
        )
        tr_eval_loader = _FrozenEmbeddingBatchLoader(
            emb["train"], extra_obs={"regime_obs_id": tr_extra_obs["regime_obs_id"]},
            batch_size=eval_batch_size, shuffle=False, include_truth=False,
        )
        sc_loader = _FrozenEmbeddingBatchLoader(
            emb["screen"], extra_obs=sc_extra_obs,
            batch_size=eval_batch_size, shuffle=False, include_truth=False,
        )
        va_loader = _FrozenEmbeddingBatchLoader(
            emb["val"], extra_obs=va_extra_obs,
            batch_size=eval_batch_size, shuffle=False, include_truth=False,
        )

        model = PinpointHypothesisSBI(seed=seed).to(device)
        n_params = sum(p.numel() for p in model.parameters())
        n_train_params = model.trainable_parameter_count()
        print(f"[Phase2 EC-4] Built PinpointHypothesisSBI: {n_train_params/1e6:.2f}M trainable params (zero encoder retraining)")

        # Gate-A & single-event i.i.d. check on frozen-embedding batch
        gate_b = {k: v.to(device) for k, v in tr_eval_loader.build_slice(np.arange(16, dtype=np.int64)).items()}
        model.eval()
        gate_pre = verify_gen5_truth_invariance(model, gate_b, atol=0.0)
        iid_pre = verify_single_event_iid_invariance(model, gate_b, atol=1e-5)
        print(f"[Phase2 EC-4] Pre-train Gate-A={gate_pre['max_abs_diff']} i.i.d.={iid_pre['max_abs_diff']:.2e}")

        # Train EC-4 head (20 epochs at bs=512 takes ~3-5 min on GPU!)
        epochs_ec4 = int(args.epochs) if int(args.epochs) > 0 else 20
        train_cfg = Phase2TrainConfig(
            epochs=epochs_ec4,
            batch_size=batch_size,
            lr=float(args.lr),
            weight_decay=2e-4,
            cal_warmup_epochs=0,
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=True,
            seed=seed,
            pv_loss_weight=0.0,         # PV stays frozen from EC-1!
            enable_default_sv_reg=False,
        )
        tr_hist = train_phase2_scheme(model, train_loader, device, cfg=train_cfg, scheme_name=f"EC-4_s{seed}")

        # Stage-2 StratumRoutedNPHead on EC-4 outputs
        tr_preds = infer_phase2_model(model, tr_eval_loader, device, use_amp=True)
        _, head_b_hist = fit_stratum_routed_head_b_on_train(
            model,
            tr_preds,
            label_4_train=tr_meta["label_4"],
            ht_weight_train=tr_meta["ht_weight"].astype(np.float32),
            bg_proc_id_train=tr_meta["bg_proc_id"],
            has_front30_obs_train=tr_meta["has_front30_obs"],
            device=device,
            enable_inferno=True,
            lambda_inferno=0.08,
        )
        del tr_preds
        gc.collect()

        model.eval()
        gate_post = verify_gen5_truth_invariance(model, gate_b, atol=0.0)
        iid_post = verify_single_event_iid_invariance(model, gate_b, atol=1e-5)

        sc_preds = infer_phase2_model(model, sc_loader, device, use_amp=True)
        va_preds = infer_phase2_model(model, va_loader, device, use_amp=True)
        sc_meta = extract_phase2_meta(sh_sc)
        va_meta = extract_phase2_meta(sh_va)

        card, eb_cal = evaluate_phase2_scorecard(
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
            use_tail_score=True,
            n_boot=int(args.n_boot),
            seed=2026333 + seed,
        )
        eb_cal.apply_to_model(model)
        headline = extract_phase2_headline(
            card,
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
        )

        # Exact IWAE ESS & Hermans SBC expected coverage check (< 5% gate)
        sbi_diag = evaluate_ec4_hermans_coverage(
            screen_preds=sc_preds,
            screen_meta=sc_meta,
            val_preds=va_preds,
            val_meta=va_meta,
            n_draws=int(getattr(args, "hermans_draws", 200)),
            workers=1,
            seed=2026333 + seed,
        )
        headline["median_iwae_ess"] = float(sbi_diag["iwae_ess"]["median_iwae_ess"])
        headline["p10_iwae_ess"] = float(sbi_diag["iwae_ess"]["p10_iwae_ess"])
        headline["hermans_max_abs_coverage_error"] = float(sbi_diag["hermans_coverage"]["max_abs_coverage_error"])
        headline["hermans_passed_5pct"] = bool(sbi_diag["hermans_coverage"]["passed_5pct"])

        tag = f"ec4_s{seed}"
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
            val_iwae_ess=va_preds["iwae_ess"].astype(np.float32),
        )

        backbone_sd, tail_sd = _split_state_dicts(model)
        ckpt_path = out_dir / f"{tag}.pt"
        torch.save(
            {
                "scheme": "EC-4",
                "seed": seed,
                "ec1_emb_path": str(emb_path),
                "n_params": int(n_params),
                "backbone_state_dict": backbone_sd,
                "stratum_tail_head_state_dict": tail_sd,
                "eb_multipliers": eb_cal.multipliers_.tolist(),
            },
            ckpt_path,
        )

        summary: dict[str, Any] = {
            "scheme": "EC-4",
            "seed": seed,
            "ec1_emb_path": str(emb_path),
            "n_params": int(n_params),
            "n_train_params": int(n_train_params),
            "peak_vram_mb": float(tr_hist.get("peak_vram_mb", 0.0)),
            "gpu_name": gpu_name,
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "gate_a_max_abs_diff": float(gate_post["max_abs_diff"]),
            "iid_max_abs_diff": float(iid_post["max_abs_diff"]),
            "train_history": tr_hist,
            "head_b_summary": {
                k: (v[-1] if isinstance(v, list) and v else v) for k, v in head_b_hist.items()
            },
            "sbi_diagnostics": sbi_diag,
            "headline": headline,
            "scorecard": card,
            "preds_path": str(preds_path),
            "ckpt_path": str(ckpt_path),
        }
        res_path = out_dir / f"{tag}.json"
        _write_json(res_path, summary)
        print(f"[Phase2 EC-4] DONE s{seed} in {summary['wall_time_s']:.1f}s -> {res_path}")
        print(f"[Phase2 EC-4] Headline: {json.dumps(headline, indent=2)}")
        return summary


def aggregate_phase2_shootout(args: argparse.Namespace) -> dict[str, Any]:
    """Aggregate all completed `EC-1..EC-6` runs into `phase2_6scheme_scorecard.json`."""
    runs_dir = Path(args.runs_dir)
    out_json = Path(args.output_json)
    PHASE2_CKPT_DIR.mkdir(parents=True, exist_ok=True)

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        ctx_sc = load_phase2_shard_context("dev_screen")
        ctx_va = load_phase2_shard_context("dev_val")
        sc_meta = extract_phase2_meta(ctx_sc["shard"])
        va_meta = extract_phase2_meta(ctx_va["shard"])

        per_scheme_runs: dict[str, list[dict[str, Any]]] = {}
        for sc in PHASE2_SCHEMES:
            pref = scheme_slug(sc)
            alt_pref = pref.replace("_", "")
            seen_paths: set[Path] = set()
            for pat in (f"{pref}_s*.json", f"{alt_pref}_s*.json"):
                for p in sorted(runs_dir.glob(pat)):
                    if p in seen_paths:
                        continue
                    seen_paths.add(p)
                    per_scheme_runs.setdefault(sc, []).append(json.loads(p.read_text()))

        scheme_summaries: dict[str, Any] = {}
        rungs_mean: dict[str, dict[str, Any]] = {}
        best_scheme: str | None = None
        best_comp_score = -1e9
        best_ckpt_src: Path | None = None

        for sc in PHASE2_SCHEMES:
            runs = per_scheme_runs.get(sc, [])
            if not runs:
                continue
            hl_keys = sorted({k for r in runs for k in r.get("headline", {}).keys()})
            mean_hl: dict[str, Any] = {}
            std_hl: dict[str, Any] = {}
            for k in hl_keys:
                vals = [r.get("headline", {}).get(k) for r in runs]
                if all(
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and v is not None
                    and math.isfinite(float(v))
                    for v in vals
                ):
                    arr = np.asarray(vals, dtype=np.float64)
                    mean_hl[k] = float(np.mean(arr))
                    std_hl[k] = float(np.std(arr, ddof=0))
                elif all(isinstance(v, bool) for v in vals):
                    mean_hl[k] = bool(all(vals))
                else:
                    mean_hl[k] = vals[0]

            rungs_mean[sc] = mean_hl
            scheme_summaries[sc] = {
                "scheme": sc,
                "n_seeds": len(runs),
                "seeds": [int(r["seed"]) for r in runs],
                "n_params": int(runs[0].get("n_params", 0)),
                "peak_vram_mb_mean": float(np.mean([float(r.get("peak_vram_mb", 0.0)) for r in runs])),
                "wall_time_s_mean": float(np.mean([float(r.get("wall_time_s", 0.0)) for r in runs])),
                "max_seal_violations": int(max(int(r.get("seal_violations", 0)) for r in runs)),
                "max_gate_a_diff": float(max(float(r.get("gate_a_max_abs_diff", 0.0)) for r in runs)),
                "headline_mean": mean_hl,
                "headline_std": std_hl,
                "per_seed": runs,
            }

            # Winner ranking score combining Full Tau@1%, Front30 Tau@1%, Front30 Charm AUROC, and Z0_sys
            f30_t1 = float(mean_hl.get("Front30_obs_Tau_at_1pct_FPR_pct") or 0.0)
            full_t1 = float(mean_hl.get("Full_Target_Tau_at_1pct_FPR_pct") or 0.0)
            f30_ch = float(mean_hl.get("Front30_obs_Tau_vs_W184_Charm_AUROC") or 0.0)
            z0 = float(mean_hl.get("z0_sys_4regime_plus_cr") or 0.0)
            comp = full_t1 + 0.6 * f30_t1 + 25.0 * f30_ch + 0.15 * z0
            if comp > best_comp_score:
                best_comp_score = comp
                best_scheme = sc
                best_run = max(
                    runs,
                    key=lambda r: float(r.get("headline", {}).get("Full_Target_Tau_at_1pct_FPR_pct") or -1.0),
                )
                ck_p = Path(best_run.get("ckpt_path", ""))
                if ck_p.is_file():
                    best_ckpt_src = ck_p

        # Paired statistical tests (McNemar on stratum-routed s_np, DeLong, chunk-cluster bootstrap B=2000)
        def _load_preds_for(sc_name: str, seed_pref: int = 42) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None:
            runs = per_scheme_runs.get(sc_name, [])
            chosen = None
            for r in runs:
                if int(r["seed"]) == seed_pref and Path(r.get("preds_path", "")).is_file():
                    chosen = Path(r["preds_path"])
                    break
            if chosen is None and runs and Path(runs[0].get("preds_path", "")).is_file():
                chosen = Path(runs[0]["preds_path"])
            if chosen is None:
                return None
            with np.load(chosen, allow_pickle=False) as zf:
                sc_p = {
                    "probs4": zf["screen_probs4"],
                    "s_np": zf["screen_s_np"],
                    "s_tau": zf["screen_s_tau"],
                }
                va_p = {
                    "probs4": zf["val_probs4"],
                    "s_np": zf["val_s_np"],
                    "s_tau": zf["val_s_tau"],
                }
            return sc_p, va_p

        paired_tests: dict[str, Any] = {}
        pairs: Sequence[tuple[str, str]] = (
            ("EC-1", "EC-2"),
            ("EC-1", "EC-3"),
            ("EC-2", "EC-3"),
            ("EC-1", "EC-4"),
            ("EC-1", "EC-5"),
            ("EC-1", "EC-6"),
            ("EC-2", "EC-6"),
            ("EC-5", "EC-6"),
        )
        for sa, sb in pairs:
            pa = _load_preds_for(sa, seed_pref=42)
            pb = _load_preds_for(sb, seed_pref=42)
            if pa is not None and pb is not None:
                paired_tests[f"{sb}_vs_{sa}"] = compare_phase2_models_paired(
                    preds_a_screen=pa[0],
                    preds_a_val=pa[1],
                    preds_b_screen=pb[0],
                    preds_b_val=pb[1],
                    screen_meta=sc_meta,
                    val_meta=va_meta,
                    n_boot=int(args.n_boot),
                    seed=2026333,
                )

        # Formal 6-Scheme Go/Kill Verdicts (Blueprint Section 3.1)
        verdicts = evaluate_phase2_go_kill_gates(rungs_mean)
        # Enrich EC-4 & EC-5 verdicts with Hermans coverage & ATLAS 5-gate status
        if "EC-4" in verdicts and "EC-4" in rungs_mean:
            herm_ok = bool(rungs_mean["EC-4"].get("hermans_passed_5pct", False))
            verdicts["EC-4"]["hermans_passed_5pct"] = herm_ok
            verdicts["EC-4"]["hermans_max_abs_coverage_error"] = rungs_mean["EC-4"].get("hermans_max_abs_coverage_error")
            if not herm_ok:
                verdicts["EC-4"]["verdict"] = "KILL_LATENT_MARGINALIZATION"
        if "EC-5" in verdicts and "EC-5" in rungs_mean:
            a5_ok = bool(rungs_mean["EC-5"].get("atlas_5gate_passed", False))
            verdicts["EC-5"]["atlas_5gate_passed"] = a5_ok
            if verdicts["EC-5"]["verdict"] == "KEEP_DIRECT_NP_NSBI" and not a5_ok:
                verdicts["EC-5"]["verdict"] = "SALVAGE_SALLY_CARL_ONLY"

        # Copy winning checkpoint
        winning_ckpt_dst: str | None = None
        if best_scheme is not None and best_ckpt_src is not None and best_ckpt_src.is_file():
            dst = PHASE2_CKPT_DIR / f"best_phase2_{scheme_slug(best_scheme)}.pt"
            shutil.copy2(best_ckpt_src, dst)
            winning_ckpt_dst = str(dst)

        payload: dict[str, Any] = {
            "stage": "stage333_gen5_phase2_ec1_ec6",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "n_schemes_completed": len(scheme_summaries),
            "schemes_completed": sorted(scheme_summaries.keys()),
            "best_scheme": best_scheme,
            "best_checkpoint": winning_ckpt_dst,
            "go_kill_verdicts": verdicts,
            "paired_tests_s42": paired_tests,
            "schemes": scheme_summaries,
        }
        _write_json(out_json, payload)
        print(f"[Phase2 Aggregate] Wrote {out_json} (completed={sorted(scheme_summaries.keys())}, best={best_scheme})")
        print(f"[Phase2 Aggregate] Verdicts: {json.dumps(verdicts, indent=2)}")
        return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pinpoint-Gen5 Stage 333 Phase 2 (EC-1..EC-6) Shootout Runner")
    p.add_argument("--mode", choices=("run_one", "run_ec4", "aggregate"), required=True)
    p.add_argument("--scheme", type=str, default="EC-1", choices=PHASE2_SCHEMES)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=0, help="0 = scheme default (EC-1/2/6:128, EC-3:96, EC-5:64, EC-4:512)")
    p.add_argument("--eval-batch-size", type=int, default=0)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--cal-warmup-epochs", type=int, default=2)
    p.add_argument("--cal-ckpt", type=str, default="auto")
    p.add_argument("--max-pix", type=int, default=2048)
    p.add_argument("--max-train-events", type=int, default=0)
    p.add_argument("--max-eval-events", type=int, default=0)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--ec1-emb-path", type=str, default="auto")
    p.add_argument("--hermans-draws", type=int, default=200)
    p.add_argument("--out-dir", type=str, default=str(PHASE2_RUNS_DIR))
    p.add_argument("--runs-dir", type=str, default=str(PHASE2_RUNS_DIR))
    p.add_argument("--output-json", type=str, default=str(PHASE2_SCORECARD_JSON))
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "run_one":
        run_single_scheme(args)
    elif args.mode == "run_ec4":
        run_ec4_probe(args)
    elif args.mode == "aggregate":
        aggregate_phase2_shootout(args)


if __name__ == "__main__":
    main()
