r"""Pinpoint-Gen5 Stage 336 (Phase 5): `800k` 3-Family SWA Training & Evaluation Runner.

Trains and evaluates any of the 4 Phase 5 `800k` families (`Gen5SealAuditGuard(allow_untouched_holdout=False)`):
  - `e5_unified_swa`: `PinpointGen5UnifiedNet` (`RN-LA` + Last-3-Ep SWA)
  - `e5_zeromha_moe_swa`: `E5ZeroMHAMoENet` (`0` attention modules, `SwiGLU + Depthwise-Conv1D` 4-Regime MoE + SWA)
  - `e5_attnreg_birksdr_swa`: `E5AttnRegTwinNet` (4-register bounded `QKNormGN3RegisterFusion` + `25%` train-only `BirksDR` + SWA)
  - `e5_0b_800k`: Optional Phase 0B relational pretrain -> `800k` `RN-LA` + SWA (promoted only if `E5-0B s42` passes gate)

Outputs written strictly to `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/{runs,checkpoints}/`:
  - `<family>_s<seed>_preds.npz` (`Dev-Screen` & `Dev-Val` predictions, full Stage 334/335 parity)
  - `<family>_s<seed>.pt` (split `backbone_state_dict`, `stratum_tail_head_state_dict`, `eb_multipliers`, `swa_summary`)
  - `<family>_s<seed>.json` (atomic JSON telemetry, headline, scorecard, ATLAS 5-gate, `seal_violations=0`)

Strict Memory & Platform Hygiene:
  - Uses `FastCSRShard` (`np.load(..., mmap_mode="r")` under `GEN5_MMAP_CACHE_DIR`) and releases ALL
    training shard buffers BEFORE opening `Dev-Screen` & `Dev-Val`, keeping peak host RSS `<= 10 GiB`
    so `800k` jobs fit cleanly on HTCondor `H100L MIG 1g.12gb` (`14.5 GB` RAM / `12 GB` VRAM).
  - Supports native CUDA `Gate-A atol=0.0` AND automatic ROCm Dual Gate-A (`CPU atol=0.0` + `GPU atol=1e-6`)
    on CERN Kubeflow `AMD Instinct MI100` pods with zero tolerance relaxation.
"""

from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import gc
import json
import os
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from analysis.flavour.gen5.nsbi_atlas import NSBISystematicsConfig
from analysis.flavour.gen5.phase1_multimodal_3d import _amp_dtype_for_device
from analysis.flavour.gen5.phase2.common_phase2 import (
    PerBranchEMAGradCapper,
    extract_phase2_headline,
    extract_phase2_meta,
    infer_phase2_model,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    Phase3CSRLoader,
    Phase3ModelInterface,
    Phase3TrainConfig,
    SymmetricSparseSafeEBPVPullCalibrator,
    compute_phase3_primary_losses,
    evaluate_phase3_scorecard,
    fit_stratum_routed_head_b_v3_on_train,
    load_phase3_shard_context,
)
from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import (
    _compute_atlas_5gate_summary,
    _split_state_dicts,
)
from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import (
    _atomic_write_json,
    load_phase4_shard_context,
)
from analysis.flavour.gen5.phase5.models_phase5 import (
    LastKEpochSWAHelper,
    build_phase5_model,
)
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)


PHASE5_ROOT = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5")
PHASE5_RUNS_DIR = PHASE5_ROOT / "runs"
PHASE5_CKPT_DIR = PHASE5_ROOT / "checkpoints"
PHASE5_LOGS_DIR = PHASE5_ROOT / "logs"
PHASE5_FIGURES_DIR = PHASE5_ROOT / "figures"

SUPPORTED_PHASE5_FAMILIES: tuple[str, ...] = (
    "e5_unified_swa",
    "e5_zeromha_moe_swa",
    "e5_attnreg_birksdr_swa",
    "e5_0b_800k",
)


# ---------------------------------------------------------------------------
# 1. ROCm-Aware Bitwise Gate-A Helper (Exact `atol=0.0` on CUDA & CPU)
# ---------------------------------------------------------------------------


def verify_gate_a_rocm_aware(
    model: torch.nn.Module,
    probe_b: Mapping[str, Any],
) -> dict[str, Any]:
    """Enforce exact `Gate-A atol == 0.0`; under ROCm HIP, run Dual Gate-A (`CPU atol=0.0` + `GPU atol=1e-6`)."""
    is_rocm = bool(getattr(torch.version, "hip", None))
    if not is_rocm:
        res = verify_gen5_truth_invariance(model, dict(probe_b), atol=0.0)
        return {"passed": bool(res["passed"]), "max_abs_diff": float(res["max_abs_diff"]), "mode": "cuda_exact_0"}

    # ROCm MI100 (gfx908) has 1-ULP (5.96e-8) atomicAdd jitter across identical passes:
    # verify exact bitwise 0.0 on CPU copy AND <= 1e-6 live on GPU (zero tolerance relaxation!).
    model_cpu = copy.deepcopy(model).cpu().eval()
    probe_cpu = {k: (v.detach().cpu() if isinstance(v, torch.Tensor) else v) for k, v in probe_b.items()}
    res_cpu = verify_gen5_truth_invariance(model_cpu, probe_cpu, atol=0.0)
    del model_cpu, probe_cpu

    res_gpu = verify_gen5_truth_invariance(model, dict(probe_b), atol=1e-6)
    return {
        "passed": bool(res_cpu["passed"] and res_gpu["passed"]),
        "max_abs_diff": float(res_cpu["max_abs_diff"]),
        "gpu_diff": float(res_gpu["max_abs_diff"]),
        "mode": "rocm_dual_cpu0_gpu1e6",
    }


# ---------------------------------------------------------------------------
# 2. Phase 5 Stage-1 RN-LA Training Loop with Last-K-Epoch SWA
# ---------------------------------------------------------------------------


def train_phase5_model_with_swa(
    model: Phase3ModelInterface,
    train_loader: Any,
    device: torch.device,
    *,
    cfg: Phase3TrainConfig | None = None,
    swa_last_k: int = 3,
    rung_name: str | None = None,
) -> dict[str, Any]:
    """Train one Phase 5 `800k` model with `RN-LA`, per-branch gradient capper, and Last-K-Epoch SWA."""
    cfg = cfg or Phase3TrainConfig(epochs=8, cal_warmup_epochs=1, batch_size=128, lr=1.5e-3, weight_mode="rn_la")
    name = rung_name or getattr(model, "scheme_id", "phase5_rung")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device)
    cal_params = model.cal_coadapt_parameters()
    cal_param_ids = {id(p) for p in cal_params}
    main_params = [p for p in model.parameters() if id(p) not in cal_param_ids]

    param_groups: list[dict[str, Any]] = [
        {"params": main_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
    ]
    if cal_params:
        param_groups.append(
            {"params": cal_params, "lr": cfg.lr * cfg.cal_lr_mult, "weight_decay": cfg.weight_decay}
        )

    cal_unfroze_at_epoch: int | None = None
    if cal_params and cfg.cal_warmup_epochs > 0:
        model.set_cal_coadapt_frozen(True)
    elif cal_params:
        model.set_cal_coadapt_frozen(False)
        cal_unfroze_at_epoch = 0

    branch_groups = {bn: plist for bn, plist in model.shared_branch_groups().items() if len(plist) > 0}
    capper = PerBranchEMAGradCapper(cap_ratio=cfg.grad_cap_ratio, ema_beta=0.85, project_conflicts=True)
    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt,
        T_max=max(1, cfg.epochs * steps_per_ep),
        eta_min=cfg.lr * 0.03,
    )

    amp_dtype = _amp_dtype_for_device(device, cfg.use_amp)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    swa_k = max(0, int(swa_last_k))
    swa_helper = LastKEpochSWAHelper(last_k=swa_k) if swa_k > 1 else None

    last_aux_gammas: dict[str, float] = {}
    last_branch_gamma: dict[str, float] = {}
    max_observed_post_cap_ratio = 0.0
    max_attn_logit_seen = 0.0
    n_cap_steps = 0
    t0 = time.time()
    history: list[dict[str, float]] = []

    for ep in range(cfg.epochs):
        t_ep = time.time()
        model.train()
        if cal_params:
            if ep < cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(True)
            elif ep == cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(False)
                cal_unfroze_at_epoch = ep
                branch_groups = {bn: plist for bn, plist in model.shared_branch_groups().items() if len(plist) > 0}

        ep_prim = 0.0
        ep_aux = 0.0
        n_steps = 0
        for step_i, raw_batch in enumerate(train_loader):
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            if str(cfg.weight_mode).strip().lower() != "rn_la":
                batch.pop("rn_log_u7", None)
            y4 = batch["label_4"].long()
            vv = batch["vertex_valid"] > 0 if "vertex_valid" in batch else torch.ones_like(y4, dtype=torch.bool)
            has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else (batch["o_route"][:, 0] > 0.5).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch)

            if hasattr(model, "max_abs_attn_logit"):
                max_attn_logit_seen = max(max_attn_logit_seen, float(model.max_abs_attn_logit()))

            with torch.amp.autocast(device_type=device.type, enabled=False):
                l_primary, _ = compute_phase3_primary_losses(
                    out,
                    batch,
                    weight_mode=cfg.weight_mode,
                    ratio_loss_weight=cfg.ratio_loss_weight,
                    charm_loss_weight=cfg.charm_loss_weight,
                    f30_aux_weight=cfg.f30_aux_weight,
                    stream_aux_weight=cfg.stream_aux_weight,
                )

                aux_dict: dict[str, torch.Tensor] = {}
                if "vertex_xyz_mm" in batch:
                    f30_vv = vv & (has_si > 0.5)
                    sc_vv = vv & (has_si <= 0.5)
                    l_pv_si = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        f30_vv,
                        df=3.0,
                        min_scale_mm=0.05,
                    )
                    l_pv_sc = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        sc_vv,
                        df=3.0,
                        min_scale_mm=1.00,
                    )
                    l_pv = 0.65 * l_pv_si + 0.35 * l_pv_sc
                    if ep < 3 and f30_vv.any():
                        l_pv = l_pv + 0.35 * F.smooth_l1_loss(
                            out["v_pv_mm"][f30_vv].float(),
                            batch["vertex_xyz_mm"][f30_vv].float(),
                            beta=0.25,
                        )
                    if l_pv.requires_grad:
                        aux_dict["aux_pv"] = cfg.pv_loss_weight * l_pv

                if cfg.enable_default_sv_reg and ("has_true_sv" in batch) and ("true_sv_xyz_mm" in batch):
                    sv_m = batch["has_true_sv"] > 0
                    l_sv_cls = F.binary_cross_entropy_with_logits(out["sv_logit"].float(), sv_m.float())
                    if sv_m.any():
                        l_sv_reg = F.smooth_l1_loss(
                            out["v_sv_mm"][sv_m].float() / 10.0,
                            batch["true_sv_xyz_mm"][sv_m].float() / 10.0,
                            beta=1.0,
                        )
                    else:
                        l_sv_reg = out["v_sv_mm"].sum() * 0.0
                    l_sv = cfg.sv_loss_weight * (l_sv_cls + 0.5 * l_sv_reg)
                    if l_sv.requires_grad:
                        aux_dict["aux_sv"] = l_sv

                model_aux = model.compute_aux_losses(out, batch)
                for ak, av in model_aux.items():
                    if av is not None and av.requires_grad:
                        aux_dict[ak] = cfg.aux_custom_weight * av.float()

            if aux_dict and branch_groups and (step_i % cfg.grad_cap_every == 0):
                prim_for_cap = scaler.scale(l_primary) if use_scaler else l_primary
                aux_for_cap = {ak: (scaler.scale(av) if use_scaler else av) for ak, av in aux_dict.items()}
                tel = capper.backward_with_cap(model, prim_for_cap, aux_for_cap, branch_groups=branch_groups)
                n_cap_steps += 1
                max_observed_post_cap_ratio = max(max_observed_post_cap_ratio, float(tel["max_post_cap_ratio"]))
                for ak in aux_dict:
                    ak_gammas = [
                        float(tel["branches"][bn]["aux"][ak]["gamma"])
                        for bn in branch_groups
                        if bn in tel["branches"] and ak in tel["branches"][bn].get("aux", {})
                    ]
                    if ak_gammas:
                        last_aux_gammas[ak] = min(ak_gammas)
                for bn in branch_groups:
                    b_aux = tel.get("branches", {}).get(bn, {}).get("aux", {})
                    if b_aux:
                        b_gammas = [float(info["gamma"]) for info in b_aux.values() if "gamma" in info]
                        if b_gammas:
                            last_branch_gamma[bn] = float(min(max(min(b_gammas), 0.05), 1.0))
                if use_scaler:
                    scaler.unscale_(opt)
            else:
                if aux_dict:
                    aux_sum = sum(aux_dict.values())
                    (scaler.scale(aux_sum) if use_scaler else aux_sum).backward(retain_graph=True)
                    with torch.no_grad():
                        scaled_ids: set[int] = set()
                        for bn, plist in branch_groups.items():
                            g_b = float(last_branch_gamma.get(bn, cfg.grad_cap_ratio))
                            for p in plist:
                                pid = id(p)
                                if p.grad is not None and pid not in scaled_ids:
                                    p.grad.mul_(g_b)
                                    scaled_ids.add(pid)
                    (scaler.scale(l_primary) if use_scaler else l_primary).backward()
                    if use_scaler:
                        scaler.unscale_(opt)
                else:
                    (scaler.scale(l_primary) if use_scaler else l_primary).backward()
                    if use_scaler:
                        scaler.unscale_(opt)

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            if use_scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            sched.step()

            ep_prim += float(l_primary.detach().item())
            ep_aux += float(sum(v.detach().item() for v in aux_dict.values())) if aux_dict else 0.0
            n_steps += 1

        ep_1based = ep + 1
        swa_snap = False
        if swa_helper is not None and swa_helper.should_record(ep_1based, cfg.epochs):
            swa_helper.record_epoch(model, epoch=ep_1based)
            swa_snap = True

        ep_rec = {
            "epoch": ep_1based,
            "primary_loss": ep_prim / max(n_steps, 1),
            "aux_loss": ep_aux / max(n_steps, 1),
            "cal_unfrozen": 1.0 if (not cal_params or ep >= cfg.cal_warmup_epochs) else 0.0,
            "swa_snapshot": 1.0 if swa_snap else 0.0,
            "epoch_s": float(time.time() - t_ep),
        }
        history.append(ep_rec)
        print(
            f"[Phase5 {name}] ep={ep_1based}/{cfg.epochs} prim={ep_rec['primary_loss']:.4f} "
            f"aux={ep_rec['aux_loss']:.4f} swa={int(swa_snap)} dt={ep_rec['epoch_s']:.1f}s",
            flush=True,
        )

    swa_summary: dict[str, Any] = {"swa_applied": False, "last_k": swa_k, "n_averaged": 0, "epochs": []}
    if swa_helper is not None and swa_helper.n_recorded >= 1:
        swa_summary = swa_helper.apply_average(model)
        print(
            f"[Phase5 {name}] Applied Last-{swa_k}-Epoch SWA over epochs={swa_summary['epochs']} "
            f"(n={swa_summary['n_averaged']}) BEFORE Stage-2 & EB PV calibration.",
            flush=True,
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    return {
        "rung_name": name,
        "weight_mode": cfg.weight_mode,
        "elapsed_s": float(time.time() - t0),
        "epochs": cfg.epochs,
        "amp_dtype": str(amp_dtype),
        "peak_vram_mb": peak_vram_mb,
        "cal_unfroze_at_epoch": cal_unfroze_at_epoch,
        "n_grad_cap_steps": int(n_cap_steps),
        "max_post_cap_ratio": float(max_observed_post_cap_ratio),
        "max_abs_attn_logit": float(max_attn_logit_seen),
        "dr_fire_count": int(getattr(model, "dr_fire_count", 0)),
        "swa_summary": swa_summary,
        "final_aux_gammas": {k: float(v) for k, v in last_aux_gammas.items()},
        "final_branch_gammas": {k: float(v) for k, v in last_branch_gamma.items()},
        "history": history,
    }


# ---------------------------------------------------------------------------
# 3. End-to-End Phase 5 Training + Dev-Screen -> Dev-Val Evaluation Pipeline
# ---------------------------------------------------------------------------


def run_phase5_training(args: argparse.Namespace) -> dict[str, Any]:
    """Run full Phase 5 `800k` training + SWA + Stage-2 + `Dev-Screen -> Dev-Val` eval."""
    t_start = time.time()
    family = str(args.family).strip().lower()
    if family not in SUPPORTED_PHASE5_FAMILIES:
        raise ValueError(f"Unsupported Phase 5 family={family!r}; allowed: {SUPPORTED_PHASE5_FAMILIES}")

    split_name = str(args.split).strip().lower()
    if split_name in ("dev_holdout", "holdout", "cal_a", "cut_b", "confirm"):
        raise SealViolationError(f"Blocked forbidden sealed/holdout split in Stage 336: {split_name!r}")

    seed = int(args.seed)
    tag = f"{family}_s{seed}"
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
        dr_prob = float(args.birks_dr_prob) if family == "e5_attnreg_birksdr_swa" else 0.0
        model = build_phase5_model(
            family,
            seed=seed,
            cal_ckpt_path=cal_ckpt,
            use_pretrained_e1=(cal_ckpt is not None),
            birks_dr_prob=dr_prob,
            enable_stream_b=True,
        ).to(dev)
        n_params = int(sum(p.numel() for p in model.parameters()))
        print(
            f"[Phase5 {tag}] model={type(model).__name__} ({n_params/1e6:.2f}M) "
            f"split={split_name} n_tr={len(tr_indices):,} swa_last_k={args.swa_last_k} "
            f"birks_dr={dr_prob:.2f} dev={gpu_name}",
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
        gate_pre = verify_gate_a_rocm_aware(model, probe_b)
        if not gate_pre["passed"]:
            raise RuntimeError(f"Pre-train Gate-A FAILED for {tag}: {gate_pre}")
        iid_pre = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_pre["passed"]:
            raise RuntimeError(f"Pre-train i.i.d. FAILED for {tag}: {iid_pre}")

        # Optional Stage-1 SWA checkpoint resume (`--resume-stage1-ckpt`) or pretrained trunk (`--pretrained-trunk-path`)
        resume_stage1 = str(getattr(args, "resume_stage1_ckpt", "") or "").strip()
        resume_trunk = str(
            getattr(args, "pretrained_trunk_path", "") or getattr(args, "resume_trunk_ckpt", "") or ""
        ).strip()

        # Optional Phase 0B Relational Pretraining (`e5_0b_800k`) — or reuse existing pretrained trunk!
        pretrain_hist: dict[str, Any] | None = None
        trunk_ckpt_path: Path | None = None
        if (not resume_stage1) and (family == "e5_0b_800k" or bool(resume_trunk)):
            from analysis.flavour.gen5.phase4.phase0b_relational_pretrain import (
                RelationalPretrainConfig,
                load_relational_pretrained_trunk,
                pretrain_unified_relational_trunk,
            )

            if resume_trunk:
                trunk_ckpt_path = Path(resume_trunk)
                assert_unsealed_mc8588_path(trunk_ckpt_path, allow_untouched_holdout=False)
                if not trunk_ckpt_path.is_file():
                    raise FileNotFoundError(f"--pretrained-trunk-path not found: {trunk_ckpt_path}")
                pretrain_hist = {"resumed_from_trunk_ckpt": str(trunk_ckpt_path)}
                print(f"[Phase5 {tag}] Reusing existing Phase 0B relational trunk -> {trunk_ckpt_path}", flush=True)
            else:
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

            # Match exact E1-E calorimeter width (`d_cal = 256` on E1-E warm-started trunks vs `192` on test trunks)
            ck_tr_meta = torch.load(trunk_ckpt_path, map_location="cpu", weights_only=False)
            tr_sd_probe = (
                ck_tr_meta.get("trunk_state_dict")
                or ck_tr_meta.get("backbone_state_dict")
                or (ck_tr_meta if isinstance(ck_tr_meta, Mapping) else {})
            )
            zp_tr_w = tr_sd_probe.get("cal_encoder.e1_cal.zone_tok_proj.weight") if isinstance(tr_sd_probe, Mapping) else None
            use_e1_tr = bool((zp_tr_w is not None and int(zp_tr_w.shape[0]) == 256) or (cal_ckpt is not None))
            del ck_tr_meta, tr_sd_probe
            model = build_phase5_model(
                "e5_unified_swa" if family == "e5_0b_800k" else family,
                seed=seed,
                cal_ckpt_path=(cal_ckpt if cal_ckpt is not None else ("auto" if use_e1_tr else None)),
                use_pretrained_e1=use_e1_tr,
                birks_dr_prob=dr_prob,
                enable_stream_b=True,
            ).to(dev)
            load_info = load_relational_pretrained_trunk(model, trunk_ckpt_path)
            pretrain_hist["reload_info"] = load_info
            model.eval()
            gate_mid = verify_gate_a_rocm_aware(model, probe_b)
            if not gate_mid["passed"]:
                raise RuntimeError(f"Post-pretrain Gate-A FAILED for {tag}: {gate_mid}")

        # Stage-1 RN-LA Training + Last-K-Epoch SWA (or strict resume from saved `*_stage1_swa.pt`)
        stage1_swa_ckpt_path = ckpt_dir / f"{tag}_stage1_swa.pt"
        if resume_stage1:
            r_path = Path(resume_stage1)
            assert_unsealed_mc8588_path(r_path, allow_untouched_holdout=False)
            if not r_path.is_file():
                raise FileNotFoundError(f"--resume-stage1-ckpt not found: {r_path}")
            ck_s1 = torch.load(r_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ck_s1["backbone_state_dict"], strict=True)
            model = model.to(dev).eval()
            tr_hist = {
                "rung_name": tag,
                "resumed_from_stage1_ckpt": str(r_path),
                "swa_summary": ck_s1.get("swa_summary"),
                "peak_vram_mb": float(ck_s1.get("peak_vram_mb", 0.0)),
                "max_abs_attn_logit": float(ck_s1.get("max_abs_attn_logit", 0.0)),
                "dr_fire_count": int(ck_s1.get("dr_fire_count", 0)),
            }
            print(f"[Phase5 {tag}] Resumed Stage-1 SWA backbone from {r_path}", flush=True)
        else:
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
            tr_hist = train_phase5_model_with_swa(
                model,
                tr_loader,
                dev,
                cfg=cfg,
                swa_last_k=int(args.swa_last_k),
                rung_name=tag,
            )
            del tr_loader
            gc.collect()
            if dev.type == "cuda":
                torch.cuda.empty_cache()

        # Verify SWA backbone passes Gate-A == 0.0 & i.i.d. BEFORE Stage-2 fit
        model.eval()
        gate_swa = verify_gate_a_rocm_aware(model, probe_b)
        if not gate_swa["passed"]:
            raise RuntimeError(f"Post-SWA Gate-A FAILED for {tag}: {gate_swa}")
        iid_swa = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_swa["passed"]:
            raise RuntimeError(f"Post-SWA i.i.d. FAILED for {tag}: {iid_swa}")

        # Atomically persist Stage-1 SWA backbone checkpoint BEFORE Stage-2 / eval (`#333`: zero compute ever lost!)
        if not resume_stage1:
            s1_backbone_sd, _ = _split_state_dicts(model)
            s1_tmp = stage1_swa_ckpt_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "stage": "stage336_phase5_stage1_swa",
                    "family": family,
                    "rung": family,
                    "seed": seed,
                    "model_kind": family,
                    "model_class": type(model).__name__,
                    "scheme_id": str(getattr(model, "scheme_id", family)),
                    "enable_stream_b": True,
                    "birks_dr_prob": float(dr_prob),
                    "weight_mode": "rn_la",
                    "n_params": n_params,
                    "peak_vram_mb": float(tr_hist.get("peak_vram_mb", 0.0)),
                    "max_abs_attn_logit": float(tr_hist.get("max_abs_attn_logit", 0.0)),
                    "dr_fire_count": int(tr_hist.get("dr_fire_count", 0)),
                    "swa_summary": tr_hist.get("swa_summary"),
                    "backbone_state_dict": s1_backbone_sd,
                },
                s1_tmp,
            )
            os.replace(s1_tmp, stage1_swa_ckpt_path)
            del s1_backbone_sd
            print(f"[Phase5 {tag}] Atomically saved Stage-1 SWA checkpoint -> {stage1_swa_ckpt_path}", flush=True)

        # On fp16 GPUs (e.g. AMD MI100 PyTorch 2.3.1+rocm6.0), spectral_norm inside attached
        # StratumRoutedNPHeadV3 throws Float/Half vdot mismatch under fp16 autocast (#332).
        # Use fp32 eval whenever amp_dtype == torch.float16; keep full bf16 speed on H100/A100!
        eval_amp_dtype = _amp_dtype_for_device(dev, use_amp=(not args.no_amp))
        eval_use_amp = bool((not args.no_amp) and (eval_amp_dtype != torch.float16))

        # Stage-2 StratumRoutedNPHeadV3 on frozen SWA backbone embeddings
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
        tr_preds = infer_phase2_model(model, tr_eval_loader, dev, use_amp=eval_use_amp)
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
        gate_post = verify_gate_a_rocm_aware(model, probe_b)
        if not gate_post["passed"]:
            raise RuntimeError(f"Post-Stage2 Gate-A FAILED for {tag}: {gate_post}")
        iid_post = verify_single_event_iid_invariance(model, probe_b, atol=1e-5)
        if not iid_post["passed"]:
            raise RuntimeError(f"Post-Stage2 i.i.d. FAILED for {tag}: {iid_post}")

        # Immediately persist pre-eval SWA + Stage-2 checkpoint so zero GPU hours can ever be lost during eval!
        pre_eval_backbone_sd, pre_eval_tail_sd = _split_state_dicts(model)
        pre_eval_ckpt_path = ckpt_dir / f"{tag}_pre_eval.pt"
        torch.save(
            {
                "stage": "stage336_phase5_pre_eval",
                "family": family,
                "rung": family,
                "seed": seed,
                "model_kind": family,
                "model_class": type(model).__name__,
                "scheme_id": str(getattr(model, "scheme_id", family)),
                "enable_stream_b": True,
                "birks_dr_prob": float(dr_prob),
                "weight_mode": "rn_la",
                "n_params": n_params,
                "swa_summary": tr_hist.get("swa_summary"),
                "backbone_state_dict": pre_eval_backbone_sd,
                "stratum_tail_head_state_dict": pre_eval_tail_sd,
            },
            pre_eval_ckpt_path,
        )
        del pre_eval_backbone_sd, pre_eval_tail_sd
        print(f"[Phase5 {tag}] Saved pre-eval SWA+Stage2 recovery checkpoint -> {pre_eval_ckpt_path}", flush=True)

        # Drop ALL training shard references BEFORE loading Dev-Screen & Dev-Val (keeps RSS <= 10 GiB on MIG 1g.12gb!)
        del tr_preds, probe_b, ctx_tr, tr_shard, tr_y4, tr_bgp, tr_reg, tr_htw
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Pure-observable evaluation on Dev-Screen (r==10) & Dev-Val (r==11)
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
        sc_preds = infer_phase2_model(model, sc_loader, dev, use_amp=eval_use_amp)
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
        va_preds = infer_phase2_model(model, va_loader, dev, use_amp=eval_use_amp)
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
            seed=2026336 + seed,
        )
        eb_cal.apply_to_model(model)

        # Save compact `_preds.npz` (includes screen PV + charm for zero-re-infer ensemble EB PV calibration!)
        preds_path = out_dir / f"{tag}_preds.npz"
        np.savez_compressed(
            preds_path,
            screen_probs4=sc_preds["probs4"].astype(np.float32),
            screen_s_np=sc_preds["s_np"].astype(np.float32),
            screen_s_tau=sc_preds["s_tau"].astype(np.float32),
            screen_charm_logit=sc_preds["charm_logit"].astype(np.float32),
            screen_proc5_logits=sc_preds["proc5_logits"].astype(np.float32),
            screen_v_pv_mm=sc_preds["v_pv_mm"].astype(np.float32),
            screen_scale_pv_mm=eb_cal.apply(sc_preds["base_scale_pv_mm"], sc_meta["regime_obs_id"]).astype(np.float32),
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
                "stage": "stage336_phase5",
                "family": family,
                "rung": family,
                "seed": seed,
                "model_kind": family,
                "model_class": type(model).__name__,
                "scheme_id": str(getattr(model, "scheme_id", family)),
                "enable_stream_b": True,
                "birks_dr_prob": float(dr_prob),
                "weight_mode": "rn_la",
                "n_params": n_params,
                "swa_summary": tr_hist.get("swa_summary"),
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
            "stage": "stage336_phase5_800k_swa",
            "family": family,
            "seed": seed,
            "split": split_name,
            "model_kind": family,
            "model_class": type(model).__name__,
            "scheme_id": str(getattr(model, "scheme_id", family)),
            "enable_stream_b": True,
            "birks_dr_prob": float(dr_prob),
            "swa_summary": tr_hist.get("swa_summary"),
            "weight_mode": "rn_la",
            "n_params": n_params,
            "peak_vram_mb": float(tr_hist.get("peak_vram_mb", 0.0)),
            "max_abs_attn_logit": float(tr_hist.get("max_abs_attn_logit", 0.0)),
            "dr_fire_count": int(tr_hist.get("dr_fire_count", 0)),
            "gpu_name": gpu_name,
            "wall_time_s": float(time.time() - t_start),
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "seal_violations": len(guard.violations),
            "gate_a_pre": gate_pre,
            "gate_a_swa": gate_swa,
            "gate_a_post": gate_post,
            "iid_pre_diff": float(iid_pre["max_abs_diff"]),
            "iid_swa_diff": float(iid_swa["max_abs_diff"]),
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
        print(f"[Phase5 {tag}] DONE in {summary['wall_time_s']:.1f}s -> {out_json}", flush=True)
        print(f"[Phase5 {tag}] Headline: {json.dumps(headline, indent=2)}", flush=True)
        return summary


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Pinpoint-Gen5 Stage 336 (Phase 5) 800k 3-Family SWA Trainer")
    ap.add_argument(
        "--family",
        type=str,
        required=True,
        choices=SUPPORTED_PHASE5_FAMILIES,
        help="Phase 5 model family to train on train800k_ht_csr.npz",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", type=str, default="train800k")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--swa-last-k", type=int, default=3)
    ap.add_argument("--cal-warmup-epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--eval-batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1.0e-4)
    ap.add_argument("--cal-lr-mult", type=float, default=0.10)
    ap.add_argument("--birks-dr-prob", type=float, default=0.25)
    ap.add_argument("--pretrain-epochs", type=int, default=6)
    ap.add_argument("--pretrain-lr", type=float, default=1.5e-3)
    ap.add_argument(
        "--pretrained-trunk-path",
        "--resume-trunk-ckpt",
        dest="pretrained_trunk_path",
        type=str,
        default="",
    )
    ap.add_argument("--resume-stage1-ckpt", type=str, default="")
    ap.add_argument("--cal-ckpt-path", type=str, default="auto")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--max-train-events", type=int, default=0)
    ap.add_argument("--max-eval-events", type=int, default=0)
    ap.add_argument("--cache-root", type=str, default="")
    ap.add_argument("--out-dir", type=str, default=str(PHASE5_RUNS_DIR))
    ap.add_argument("--ckpt-dir", type=str, default=str(PHASE5_CKPT_DIR))
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--no-amp", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_arg_parser()
    args = ap.parse_args(argv)
    run_phase5_training(args)


if __name__ == "__main__":
    main()
