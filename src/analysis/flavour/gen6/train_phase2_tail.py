"""Phase-2 CLI: Zero-Drift Spectral-Tail-HydraLoRA + HT SOPA-pAUC + Martingale Guard + Unbinned INFERNO-v2.

Features:
- Mandatory startup enforcement of `Gen6SealAuditGuard` AND `Gate0SignoffVerifier`
  (blocks real training unless valid `pre_train_audit_signoff.json` exists or `--smoke-test-only`).
- Wraps a frozen Stage-1 `PinpointGen6UnifiedNet` in `SpectralTailHydraLoRAWrapper`
  (mathematically guarantees `0.0000` drift on Stage-1 main head `logits7/probs4/v_pv_mm/scale_pv_mm/v_sv_mm`).
- One-time pre-Phase-2 frozen trunk caching (`precompute_frozen_trunk_cache`, caching BOTH `h_l0_nuis_pm`
  AND `s_tau_nuis_pm` from `+-1sigma` `DifferentiablePinpointDigitizer` shifts!) followed by fast
  top-4 HydraLoRA steps (`forward_from_cached_trunk`) driving `UnbinnedProfileINFERNOv2Loss` (IEEE-FP64,
  with explicit 3-column physical rate nuisances `charm_norm`, `nc_norm`, `flux_ratio` kept separate from
  6 detector shape nuisances!), `HTSOPAPAUCLoss`, `MartingaleTailGuard`, and exact zero-minimum Bernoulli KL.
- Zero `.item()`/`.any()` host syncs inside training steps.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import time
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from analysis.flavour.gen6.config import (
    Gen6Config,
    load_gen6_yaml_bundle,
    select_gen6_amp_dtype,
)
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    collate_gen6_r3_varlen,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.losses_and_opt import (
    HTSOPAPAUCLoss,
    MartingaleTailGuard,
    UnbinnedProfileINFERNOv2Loss,
    WSDScheduler,
    build_pinpoint_rate_nuisance_matrix,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.pretrain_phase0c import enforce_startup_governance


class Phase2TailTrainer:
    """Zero-drift Phase-2 trainer operating strictly on SpectralTailHydraLoRA parameters."""

    def __init__(
        self,
        stage1_model: PinpointGen6UnifiedNet,
        *,
        rank: int = 16,
        max_spectral_norm: float = 0.25,
        n_top_blocks: int = 4,
        n_nuis: int = 6,
        n_pos_max: int = 262144,
        lr: float = 8.0e-4,
        betas: tuple[float, float] = (0.9, 0.98),
        weight_decay: float = 1.0e-4,
        total_steps: int = 500,
        lambda_inferno: float = 0.20,
        lambda_mart: float = 0.30,
        lambda_kl: float = 0.05,
        grad_clip_norm: float = 3.0,
        include_rate_nuisances: bool = True,
        sopa_betas: tuple[float, float] = (0.001, 0.01),
        sopa_band_weights: tuple[float, float] = (0.55, 0.45),
        martingale_g_cap: float = 4.8,
        inferno_ema_beta: float = 0.05,
        inferno_bandwidth_scale: float = 0.65,
    ) -> None:
        dev = next(stage1_model.parameters()).device
        self.wrapper = SpectralTailHydraLoRAWrapper(
            stage1_model,
            rank=rank,
            max_spectral_norm=max_spectral_norm,
            n_top_blocks=n_top_blocks,
        ).to(dev)
        self.sopa_loss = HTSOPAPAUCLoss(
            n_pos_max=n_pos_max,
            betas=sopa_betas,
            band_weights=sopa_band_weights,
        ).to(dev)
        self.mart_loss = MartingaleTailGuard(g_cap=martingale_g_cap).to(dev)
        self.include_rate_nuisances = bool(include_rate_nuisances)
        total_nuis = int(n_nuis) + (3 if self.include_rate_nuisances else 0)
        self.inferno_loss = UnbinnedProfileINFERNOv2Loss(
            n_nuis=total_nuis,
            ema_beta=inferno_ema_beta,
            bandwidth_scale=inferno_bandwidth_scale,
        ).to(dev)
        self.n_shape_nuis = int(n_nuis)

        self.lambda_inferno = float(lambda_inferno)
        self.lambda_mart = float(lambda_mart)
        self.lambda_kl = float(lambda_kl)
        self.grad_clip_norm = float(grad_clip_norm)
        self.step_count = 0

        # Train ONLY the unfrozen HydraLoRA + tail head parameters (Stage-1 W0 has requires_grad=False!)
        trainable = [p for p in self.wrapper.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable, lr=float(lr), betas=(float(betas[0]), float(betas[1])), weight_decay=float(weight_decay)
        )
        self.scheduler = WSDScheduler(self.optimizer, total_steps=max(1, int(total_steps)))

    def train_step_from_cache(
        self,
        h_l0_nominal: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        regime_obs_id: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
        *,
        h_l0_nuis_pm: torch.Tensor | None = None,
        s_tau_nuis_pm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single fast Phase-2 training step on pre-cached frozen trunk representations (zero sync)."""
        dev = h_l0_nominal.device
        self.wrapper.train()
        self.optimizer.zero_grad(set_to_none=True)

        out = self.wrapper.forward_from_cached_trunk(
            h_l0_nominal,
            s_tau_frozen,
            regime_obs_id,
            h_l0_nuis_pm=h_l0_nuis_pm,
            s_tau_nuis_pm=s_tau_nuis_pm,
        )
        s_np = out["s_np"]

        meta_with_reg = dict(train_meta)
        meta_with_reg["regime_obs_id"] = regime_obs_id

        l_sopa = self.sopa_loss(s_np, meta_with_reg)
        l_mart = self.mart_loss(s_np, meta_with_reg)

        # Exact zero-minimum Bernoulli KL(p_base || p_np) anchor to detached Stage-1 Head-A s_tau
        p_base = torch.sigmoid(s_tau_frozen.detach().float()).clamp(1e-5, 1.0 - 1e-5)
        log_p_np = F.logsigmoid(s_np.float())
        log_q_np = F.logsigmoid(-s_np.float())
        l_kl = (
            p_base * (torch.log(p_base) - log_p_np)
            + (1.0 - p_base) * (torch.log(1.0 - p_base) - log_q_np)
        ).mean().clamp_min(0.0)

        if "delta_g_nuis" in out:
            delta_g = out["delta_g_nuis"]
        else:
            delta_g = torch.zeros((s_np.shape[0], self.n_shape_nuis), dtype=torch.float32, device=dev)

        # Attach explicit 3-column physical rate nuisances (charm_norm, nc_norm, flux_ratio) as separate columns
        if self.include_rate_nuisances and "rate_nuis_d_log_w" not in meta_with_reg:
            y4_src = meta_with_reg["label_4"] if "label_4" in meta_with_reg else meta_with_reg.get("y4")
            if "is_tau" in meta_with_reg:
                is_sig = meta_with_reg["is_tau"].bool().to(dev)
            elif y4_src is not None:
                is_sig = y4_src.long().to(dev) == 2
            else:
                is_sig = torch.zeros((s_np.shape[0],), dtype=torch.bool, device=dev)
            if "bg_proc_id" in meta_with_reg:
                bg_pid = meta_with_reg["bg_proc_id"].long().to(dev)
            elif y4_src is not None:
                y4_t = y4_src.long().to(dev)
                bg_pid = torch.where(y4_t == 3, torch.full_like(y4_t, 4), y4_t.clamp(0, 3))
            else:
                bg_pid = torch.zeros((s_np.shape[0],), dtype=torch.long, device=dev)
            meta_with_reg["rate_nuis_d_log_w"] = build_pinpoint_rate_nuisance_matrix(is_sig, bg_pid)

        l_inf, inf_diag = self.inferno_loss(s_np, delta_g, meta_with_reg, update_ema=True)

        total = l_sopa + self.lambda_inferno * l_inf + self.lambda_mart * l_mart + self.lambda_kl * l_kl
        total.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in self.wrapper.parameters() if p.requires_grad],
            self.grad_clip_norm,
        )
        self.optimizer.step()
        self.scheduler.step(self.step_count)
        self.step_count += 1

        return {
            "total_loss": total.detach(),
            "loss_sopa": l_sopa.detach(),
            "loss_inferno": l_inf.detach(),
            "loss_mart": l_mart.detach(),
            "loss_kl": l_kl.detach(),
            "z0_prof": inf_diag["z0_prof"],
            "z0_stat": inf_diag["z0_stat"],
        }


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _collate_phase2_varlen(
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]],
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=True)


def _materialize_phase2_metrics(step_out: Mapping[str, torch.Tensor]) -> dict[str, float]:
    return {k: float(v.detach().cpu()) for k, v in step_out.items()}


def _gpu_peak_mb(dev: torch.device) -> float:
    if dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    return 0.0


def _log_phase2_progress(
    *,
    tag: str,
    epoch: int,
    n_epochs: int,
    step: int,
    total_steps: int,
    lr: float,
    evt_per_s: float,
    metrics: Mapping[str, float],
    dev: torch.device,
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    print(
        f"[{ts}] [Phase2/{tag}] ep={epoch + 1}/{max(1, n_epochs)} "
        f"step={step}/{total_steps} lr={lr:.3e} evt/s={evt_per_s:.1f} "
        f"total={float(metrics.get('total_loss', 0.0)):.4f} "
        f"sopa={float(metrics.get('loss_sopa', 0.0)):.4f} "
        f"inf={float(metrics.get('loss_inferno', 0.0)):.4f} "
        f"mart={float(metrics.get('loss_mart', 0.0)):.4f} "
        f"kl={float(metrics.get('loss_kl', 0.0)):.4f} "
        f"z0_prof={float(metrics.get('z0_prof', 0.0)):.3f} "
        f"gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pinpoint-Gen6 Phase-2 Zero-Drift Tail-HydraLoRA + INFERNO-v2 CLI")
    p.add_argument("--config", type=str, required=True, help="Path to Gen6 YAML config.")
    p.add_argument("--signoff", "--signoff-json", dest="signoff", type=str, default=None, help="Path to pre_train_audit_signoff.json (MANDATORY unless --smoke-test-only).")
    p.add_argument("--smoke-test-only", action="store_true", help="Local unit-test smoke mode only.")
    p.add_argument("--train-shards", type=str, nargs="*", default=None, help="Gen6-Train (r in 0..9) mmap shard directories.")
    p.add_argument("--stage1-ckpt", "--ckpt", dest="stage1_ckpt", type=str, default=None, help="Frozen Stage-1 checkpoint path.")
    p.add_argument("--out-dir", "--output-dir", dest="output_dir", type=str, default="/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/phase2")
    p.add_argument("--rank", type=int, default=None, help="Override stage2_tail.rank.")
    p.add_argument("--max-spectral-norm", type=float, default=None, help="Override stage2_tail.max_spectral_norm.")
    p.add_argument("--n-top-blocks", type=int, default=None, help="Override stage2_tail.n_top_blocks.")
    p.add_argument("--lr", type=float, default=None, help="Override optimizer.adamw_group.lr.")
    p.add_argument("--weight-decay", type=float, default=None, help="Override optimizer.adamw_group.weight_decay.")
    p.add_argument("--grad-clip", type=float, default=None, help="Override optimizer.grad_clip_norm.")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200, help="Sync & print progress every N steps (and at epoch end).")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--max-steps", type=int, default=None)
    return p


def _stream_obs_and_collect_meta(
    pair_iter: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
    meta_out: list[dict[str, torch.Tensor]],
) -> Iterator[Mapping[str, Any]]:
    """Stream raw observable batches straight into trunk caching without holding raw batches in RAM."""
    for obs_b, meta_b in pair_iter:
        bsz_b = int(obs_b["o_route"].shape[0])
        meta_out.append(
            {
                k: v.detach().cpu()
                for k, v in meta_b.items()
                if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz_b
            }
        )
        yield obs_b


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    guard, signoff_info = enforce_startup_governance(
        signoff_path=args.signoff,
        smoke_test_only=args.smoke_test_only,
    )
    with guard:
        cfg, raw_yaml = load_gen6_yaml_bundle(args.config)
        _seed_everything(int(args.seed))
        dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
        amp_dtype = select_gen6_amp_dtype(dev)
        log_every = max(0, int(args.log_every))

        # Wire YAML stage2_tail & optimizer sections (CLI overrides ONLY when explicitly supplied!)
        opt_cfg = raw_yaml.get("optimizer", {}) if isinstance(raw_yaml.get("optimizer"), Mapping) else {}
        adamw_cfg = opt_cfg.get("adamw_group", {}) if isinstance(opt_cfg.get("adamw_group"), Mapping) else {}
        s2_cfg = raw_yaml.get("stage2_tail", {}) if isinstance(raw_yaml.get("stage2_tail"), Mapping) else {}

        rank = int(args.rank) if args.rank is not None else int(s2_cfg.get("rank", 16))
        max_sn = float(args.max_spectral_norm) if args.max_spectral_norm is not None else float(s2_cfg.get("max_spectral_norm", 0.25))
        n_top_blocks = int(args.n_top_blocks) if args.n_top_blocks is not None else int(s2_cfg.get("n_top_blocks", 4))
        lr = float(args.lr) if args.lr is not None else float(adamw_cfg.get("lr", 8.0e-4))
        betas_raw = adamw_cfg.get("betas", (0.9, 0.98))
        betas = (float(betas_raw[0]), float(betas_raw[1]))
        weight_decay = float(args.weight_decay) if args.weight_decay is not None else float(adamw_cfg.get("weight_decay", 1.0e-4))
        grad_clip_norm = float(args.grad_clip) if args.grad_clip is not None else float(opt_cfg.get("grad_clip_norm", 3.0))

        sopa_betas_raw = s2_cfg.get("sopa_betas", (0.001, 0.01))
        sopa_betas = (float(sopa_betas_raw[0]), float(sopa_betas_raw[1]))
        sopa_w_raw = s2_cfg.get("sopa_band_weights", (0.55, 0.45))
        sopa_band_weights = (float(sopa_w_raw[0]), float(sopa_w_raw[1]))
        martingale_g_cap = float(s2_cfg.get("martingale_g_cap", 4.8))
        inferno_ema_beta = float(s2_cfg.get("inferno_ema_beta", 0.05))
        inferno_bandwidth_scale = float(s2_cfg.get("inferno_bandwidth_scale", 0.65))
        lambda_inferno = float(s2_cfg.get("lambda_inferno", 0.20))
        lambda_mart = float(s2_cfg.get("lambda_mart", 0.30))
        lambda_kl = float(s2_cfg.get("lambda_kl", 0.05))

        stage1 = PinpointGen6UnifiedNet(cfg).to(dev)
        if args.stage1_ckpt is not None and Path(args.stage1_ckpt).is_file():
            raw_ckpt = torch.load(args.stage1_ckpt, map_location=dev, weights_only=False)
            sd = raw_ckpt["model_state_dict"] if isinstance(raw_ckpt, dict) and "model_state_dict" in raw_ckpt else raw_ckpt
            stage1.load_state_dict(sd, strict=False)

        trainer = Phase2TailTrainer(
            stage1,
            rank=rank,
            max_spectral_norm=max_sn,
            n_top_blocks=n_top_blocks,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            total_steps=max(1, int(args.epochs) * 10),
            lambda_inferno=lambda_inferno,
            lambda_mart=lambda_mart,
            lambda_kl=lambda_kl,
            sopa_betas=sopa_betas,
            sopa_band_weights=sopa_band_weights,
            martingale_g_cap=martingale_g_cap,
            inferno_ema_beta=inferno_ema_beta,
            inferno_bandwidth_scale=inferno_bandwidth_scale,
        )
        digitizer = DifferentiablePinpointDigitizer().to(dev)
        nu_det_shifts = torch.eye(6, dtype=torch.float32)

        ds: Gen6MmapR3Dataset | None = None
        pair_stream: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]] | None = None
        if args.train_shards:
            ds = Gen6MmapR3Dataset(args.train_shards, include_truth=True)
            if len(ds) > 0:
                n_workers = int(args.num_workers)
                pair_stream = DataLoader(
                    ds,
                    batch_size=int(args.batch_size),
                    shuffle=False,
                    num_workers=n_workers,
                    pin_memory=(dev.type == "cuda"),
                    persistent_workers=False,
                    prefetch_factor=(2 if n_workers > 0 else None),
                    collate_fn=_collate_phase2_varlen,
                )
        elif args.smoke_test_only:
            bsz_s = min(int(args.batch_size), 8)
            obs_b = make_synthetic_gen6_batch(
                batch_size=bsz_s,
                clusters_per_event=16,
                bars_per_event=24,
                device="cpu",
                seed=int(args.seed),
                scatter_cal_grid=True,
            )
            y4_s = torch.arange(bsz_s, dtype=torch.int64) % 4
            meta_b = {
                "label_4": y4_s,
                "bg_proc_id": torch.where(y4_s == 3, torch.full_like(y4_s, 4), y4_s.clamp(0, 3)),
                "ht_weight": torch.ones((bsz_s,), dtype=torch.float32),
            }
            pair_stream = [(obs_b, meta_b)]

        last_metrics: dict[str, float] = {}
        ckpt_path: str | None = None
        edges_refreshed_epochs = 0
        if pair_stream is not None:
            # 1. Single streaming pass into frozen trunk caching (ZERO raw obs_batches buffered in RAM!)
            t_cache0 = time.perf_counter()
            meta_list: list[dict[str, torch.Tensor]] = []
            cache = trainer.wrapper.precompute_frozen_trunk_cache(
                _stream_obs_and_collect_meta(pair_stream, meta_list),
                digitizer=digitizer,
                nu_det_shifts=nu_det_shifts,
                device=dev,
                amp_dtype=amp_dtype,
                cache_dtype=torch.float16,
                n_total_hint=(len(ds) if ds is not None else None),
                log_every=log_every,
            )
            del pair_stream
            cat_meta: dict[str, torch.Tensor] = {}
            if meta_list:
                for k in meta_list[0].keys():
                    if all(k in m for m in meta_list):
                        cat_meta[k] = torch.cat([m[k] for m in meta_list], dim=0)
            del meta_list

            n_tot = int(cache["h_l0_nominal"].shape[0])
            dt_cache = max(time.perf_counter() - t_cache0, 1e-6)
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/cache] "
                f"cached_events={n_tot} elapsed_s={dt_cache:.2f} evt/s={float(n_tot) / dt_cache:.1f} "
                f"gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
                flush=True,
            )
            # Assign persistent dataset-level positive IDs when pos_idx is absent or negative (-1)
            n_pos_max = int(trainer.sopa_loss.n_pos_max)
            y4_cat = cat_meta.get("label_4", cat_meta.get("y4"))
            if "is_tau" in cat_meta:
                is_tau_cat = cat_meta["is_tau"].bool()
            elif y4_cat is not None:
                is_tau_cat = y4_cat.long() == 2
            else:
                is_tau_cat = torch.ones((n_tot,), dtype=torch.bool)
            cum_pos = (torch.cumsum(is_tau_cat.long(), dim=0) - 1).clamp_min(0) % n_pos_max
            if "pos_idx" in cat_meta:
                raw_pos_idx = cat_meta["pos_idx"].long()
                cat_meta["pos_idx"] = torch.where(
                    raw_pos_idx >= 0,
                    raw_pos_idx.clamp_min(0) % n_pos_max,
                    cum_pos,
                )
            else:
                cat_meta["pos_idx"] = cum_pos

            trainer.inferno_loss.update_edges_from_scores(
                cache["s_tau_frozen"].to(dev),
                cache["regime_obs_id"].to(dev),
            )
            bsz_c = min(int(args.batch_size), max(1, n_tot))
            n_steps_ep = max(1, (n_tot + bsz_c - 1) // bsz_c)
            n_epochs = int(args.epochs)
            total_steps = max(1, n_epochs * n_steps_ep)
            if args.max_steps is not None:
                total_steps = min(total_steps, int(args.max_steps))
            trainer.scheduler = WSDScheduler(trainer.optimizer, total_steps=total_steps)

            # 2. Fast top-4 HydraLoRA cached training loop (frozen Stage-1 W0 never re-executed!)
            logged_step = -1
            win_t0 = time.perf_counter()
            win_events = 0
            for ep in range(n_epochs):
                if args.max_steps is not None and trainer.step_count >= int(args.max_steps):
                    break
                perm = torch.randperm(n_tot)
                ep_hit_max_steps = False
                ep_last_step_out: dict[str, torch.Tensor] | None = None
                for start in range(0, n_tot, bsz_c):
                    if args.max_steps is not None and trainer.step_count >= int(args.max_steps):
                        ep_hit_max_steps = True
                        break
                    idx = perm[start : start + bsz_c]
                    mb_meta = {k: v[idx].to(dev, non_blocking=True) for k, v in cat_meta.items()}
                    step_out = trainer.train_step_from_cache(
                        cache["h_l0_nominal"][idx].to(dev, non_blocking=True),
                        cache["s_tau_frozen"][idx].to(dev, non_blocking=True),
                        cache["regime_obs_id"][idx].to(dev, non_blocking=True),
                        mb_meta,
                        h_l0_nuis_pm=cache["h_l0_nuis_pm"][idx].to(dev, non_blocking=True) if "h_l0_nuis_pm" in cache else None,
                        s_tau_nuis_pm=cache["s_tau_nuis_pm"][idx].to(dev, non_blocking=True) if "s_tau_nuis_pm" in cache else None,
                    )
                    ep_last_step_out = step_out
                    win_events += int(idx.shape[0])
                    if log_every > 0 and (trainer.step_count % log_every == 0):
                        last_metrics = _materialize_phase2_metrics(step_out)
                        dt = max(time.perf_counter() - win_t0, 1e-6)
                        _log_phase2_progress(
                            tag="step",
                            epoch=ep,
                            n_epochs=n_epochs,
                            step=trainer.step_count,
                            total_steps=total_steps,
                            lr=float(trainer.optimizer.param_groups[0]["lr"]),
                            evt_per_s=float(win_events) / dt,
                            metrics=last_metrics,
                            dev=dev,
                        )
                        logged_step = trainer.step_count
                        win_t0 = time.perf_counter()
                        win_events = 0

                if ep_last_step_out is not None and trainer.step_count != logged_step:
                    last_metrics = _materialize_phase2_metrics(ep_last_step_out)
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    _log_phase2_progress(
                        tag="epoch_end" if not ep_hit_max_steps else "max_steps",
                        epoch=ep,
                        n_epochs=n_epochs,
                        step=trainer.step_count,
                        total_steps=total_steps,
                        lr=float(trainer.optimizer.param_groups[0]["lr"]),
                        evt_per_s=float(win_events) / dt,
                        metrics=last_metrics,
                        dev=dev,
                    )
                    logged_step = trainer.step_count
                    win_t0 = time.perf_counter()
                    win_events = 0

                # Refresh INFERNO soft-quantile bin edges once per epoch on current s_np to track score drift
                if not ep_hit_max_steps:
                    with torch.no_grad():
                        trainer.wrapper.eval()
                        s_cur_chunks: list[torch.Tensor] = []
                        for st_e in range(0, n_tot, bsz_c):
                            sl = slice(st_e, min(n_tot, st_e + bsz_c))
                            out_e = trainer.wrapper.forward_from_cached_trunk(
                                cache["h_l0_nominal"][sl].to(dev),
                                cache["s_tau_frozen"][sl].to(dev),
                                cache["regime_obs_id"][sl].to(dev),
                            )
                            s_cur_chunks.append(out_e["s_np"].detach())
                        trainer.inferno_loss.update_edges_from_scores(
                            torch.cat(s_cur_chunks, dim=0),
                            cache["regime_obs_id"].to(dev),
                        )
                        edges_refreshed_epochs += 1

            if args.train_shards:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                ckpt_file = out_dir / "phase2_hydralora_final.pt"
                tmp_ckpt = ckpt_file.with_suffix(ckpt_file.suffix + ".tmp")
                # Save only trainable HydraLoRA + tail head weights (Stage-1 W0 is immutable!)
                lora_sd = {
                    k: v for k, v in trainer.wrapper.state_dict().items()
                    if not k.startswith("frozen_stage1_model.")
                }
                torch.save(
                    {
                        "step": trainer.step_count,
                        "config_sha256": cfg.config_sha256(),
                        "lora_state_dict": lora_sd,
                        "optimizer_state_dict": trainer.optimizer.state_dict(),
                        "scheduler_state_dict": trainer.scheduler.state_dict(),
                        "last_metrics": last_metrics,
                    },
                    tmp_ckpt,
                )
                os.replace(tmp_ckpt, ckpt_file)
                ckpt_path = str(ckpt_file)
                (out_dir / "phase2_summary.json").write_text(
                    json.dumps({"step": trainer.step_count, "last_metrics": last_metrics, "config_sha256": cfg.config_sha256()}, indent=2),
                    encoding="utf-8",
                )

        n_trainable = sum(p.numel() for p in trainer.wrapper.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in trainer.wrapper.parameters() if not p.requires_grad)
        return {
            "status": "completed_smoke" if args.smoke_test_only else "completed",
            "steps_executed": trainer.step_count,
            "config_sha256": cfg.config_sha256(),
            "signoff": signoff_info,
            "amp_dtype": str(amp_dtype),
            "n_trainable_lora_params": n_trainable,
            "n_frozen_stage1_params": n_frozen,
            "edges_refreshed_epochs": edges_refreshed_epochs,
            "rank": rank,
            "max_spectral_norm": max_sn,
            "n_top_blocks": n_top_blocks,
            "lr": lr,
            "grad_clip_norm": grad_clip_norm,
            "last_metrics": last_metrics,
            "checkpoint": ckpt_path,
            "yaml_keys": sorted(raw_yaml.keys()),
        }


if __name__ == "__main__":
    main()
