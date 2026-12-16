"""Phase-2 CLI: Zero-Drift Spectral-Tail-HydraLoRA + Bounded SOPA-S + Total-BG Martingale + Scale-Invariant INFERNO-v2.

Features (Stage 345 Phase-2 v3):
- Mandatory startup enforcement of `Gen6SealAuditGuard` AND `Gate0SignoffVerifier`
  (blocks real training unless valid `pre_train_audit_signoff.json` exists or `--smoke-test-only`),
  plus strict non-smoke `--val-shards` `r_mod20 == 10` (`r10`-only) enforcement.
- Wraps a frozen Stage-1 `PinpointGen6UnifiedNet` in `SpectralTailHydraLoRAWrapper`
  (mathematically guarantees `0.0000` drift on Stage-1 main head `logits7/probs4/v_pv_mm/scale_pv_mm/v_sv_mm`).
- Supports `"rich_pre_moe"` pre-bottleneck tail features (`D_rich = 672` with zero `s_tau` shortcut,
  spectral-normed aux projection + tail head, `delta_clip=3.0`) and active-5 differential tangent caching
  (`nuis_storage="delta"`, raw nominal pass with 0.0000 digitizer mismatch vs Stage-1 & eval, 7 passes vs 13).
- Bounded-probability SOPA-S (`arXiv:2203.00176`, `bounded_score_mode=True`, `gamma_s=1.0`),
  logit-space residual anchor (`anchor_mode="logit_l2"` with uniform bulk + 1.5x tail curvature),
  total-background mixture `MartingaleTailGuard` with dynamic HT-weighted MC training prior per regime,
  and scale-invariant tail-refined `UnbinnedProfileINFERNOv2Loss` with 1-pass FP64 `I_bar` warm-start.
- Optional `--val-shards` (`r10`) nominal caching with mid-epoch `--eval-every-steps` AND epoch-end
  validation, clean physical `best_r10` selection gate (`dT1% + 2*dT01% + 0.10*dZ0_prof`), fast
  saturation abort guard (`sat_frac > 0.05` after ep 1), and `phase2_hydralora_best_r10.pt` checkpointing.
- Zero `.item()`/`.any()` host syncs inside training steps.
"""

from __future__ import annotations

import argparse
import json
import math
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
    _PrecollatedGen6Batch,
    collate_gen6_r3_varlen,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
from analysis.flavour.gen6.eval_and_profile import efficiency_at_fpr, paired_delong_auroc_test
from analysis.flavour.gen6.heads.tail_hydralora import (
    SpectralTailHydraLoRAWrapper,
    build_active_det_nuis_shifts,
)
from analysis.flavour.gen6.losses_and_opt import (
    HTSOPAPAUCLoss,
    MartingaleTailGuard,
    UnbinnedProfileINFERNOv2Loss,
    WSDScheduler,
    build_pinpoint_rate_nuisance_matrix,
    compute_mc_log_prior_by_regime,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.pretrain_phase0c import enforce_startup_governance

# Compact set of per-event metadata keys kept during Phase-2 caching (~0.02 GB for 765k events)
_PHASE2_META_KEYS: frozenset[str] = frozenset(
    {
        "label_4",
        "y4",
        "is_tau",
        "bg_proc_id",
        "ht_weight",
        "charm_flag",
        "is_w184",
        "regime_obs_id",
    }
)


def _masked_std_zerosync(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Zero-sync masked population std in FP32."""
    mf = mask.float()
    denom = mf.sum().clamp_min(1.0)
    mu = (x * mf).sum() / denom
    var = ((x - mu).pow(2) * mf).sum() / denom
    return torch.sqrt(var.clamp_min(1e-12))


def compute_delta_phi_stats_np(
    s_np: np.ndarray,
    s_tau: np.ndarray,
    *,
    delta_clip: float = 3.0,
) -> dict[str, float]:
    """Compute canonical Phase-2 health stats (saturation, quantiles, bulk/overall std ratio)."""
    sn = np.asarray(s_np, dtype=np.float64).reshape(-1)
    st = np.asarray(s_tau, dtype=np.float64).reshape(-1)
    dp = sn - st
    if dp.size == 0:
        return {
            "delta_clip": float(delta_clip),
            "std": float("nan"),
            "mean": float("nan"),
            "abs_max": float("nan"),
            "q05": float("nan"),
            "q50": float("nan"),
            "q95": float("nan"),
            "sat_frac": float("nan"),
            "tail_sat_frac": float("nan"),
            "std_ratio_all": float("nan"),
            "std_ratio_bulk": float("nan"),
        }
    sat_thr = 0.9 * float(delta_clip)
    is_sat = np.abs(dp) > sat_thr
    tail_m = st >= -0.30
    bulk_m = st < -0.96
    std_st_all = float(np.std(st))
    std_sn_all = float(np.std(sn))
    std_ratio_all = std_sn_all / max(std_st_all, 1e-8)
    if np.sum(bulk_m) >= 2:
        std_ratio_bulk = float(np.std(sn[bulk_m])) / max(float(np.std(st[bulk_m])), 1e-8)
    else:
        std_ratio_bulk = std_ratio_all
    tail_sat_frac = float(np.mean(is_sat[tail_m])) if np.any(tail_m) else 0.0
    q05, q50, q95 = np.quantile(dp, [0.05, 0.50, 0.95])
    return {
        "delta_clip": float(delta_clip),
        "std": float(np.std(dp)),
        "mean": float(np.mean(dp)),
        "abs_max": float(np.max(np.abs(dp))),
        "q05": float(q05),
        "q50": float(q50),
        "q95": float(q95),
        "sat_frac": float(np.mean(is_sat)),
        "tail_sat_frac": tail_sat_frac,
        "std_ratio_all": float(std_ratio_all),
        "std_ratio_bulk": float(std_ratio_bulk),
    }


def _extract_rate_nuis_matrix(meta: Mapping[str, torch.Tensor], n_ev: int, dev: torch.device) -> torch.Tensor:
    y4_src = meta["label_4"] if "label_4" in meta else meta.get("y4")
    if "is_tau" in meta:
        is_sig = meta["is_tau"].bool().to(dev)
    elif y4_src is not None:
        is_sig = y4_src.long().to(dev) == 2
    else:
        is_sig = torch.zeros((n_ev,), dtype=torch.bool, device=dev)
    if "bg_proc_id" in meta:
        bg_pid = meta["bg_proc_id"].long().to(dev)
    elif y4_src is not None:
        y4_t = y4_src.long().to(dev)
        bg_pid = torch.where(y4_t == 3, torch.full_like(y4_t, 4), y4_t.clamp(0, 3))
    else:
        bg_pid = torch.zeros((n_ev,), dtype=torch.long, device=dev)
    return build_pinpoint_rate_nuisance_matrix(is_sig, bg_pid)


class Phase2TailTrainer:
    """Zero-drift Phase-2 trainer operating strictly on SpectralTailHydraLoRA parameters."""

    def __init__(
        self,
        stage1_model: PinpointGen6UnifiedNet,
        *,
        rank: int = 16,
        max_spectral_norm: float = 0.25,
        n_top_blocks: int = 4,
        delta_clip: float = 3.0,
        feature_mode: str = "rich_pre_moe",
        use_s_base: bool | None = None,
        spectral_cap_head: bool | None = None,
        n_nuis: int = 5,
        n_pos_max: int = 262144,
        lr: float = 8.0e-4,
        betas: tuple[float, float] = (0.9, 0.98),
        weight_decay: float = 1.0e-2,
        total_steps: int = 500,
        lambda_sopa: float = 1.0,
        lambda_inferno: float = 0.20,
        lambda_mart: float = 0.30,
        lambda_kl: float = 0.02,
        lambda_anchor: float | None = None,
        anchor_mode: str = "bernoulli_kl",
        grad_clip_norm: float = 2.0,
        include_rate_nuisances: bool = True,
        sopa_betas: tuple[float, float] = (0.001, 0.01),
        sopa_band_weights: tuple[float, float] = (0.55, 0.45),
        sopa_band_lambdas: tuple[float, float] | None = None,
        sopa_huber_delta: float = 2.0,
        sopa_gamma_s: float = 0.20,
        sopa_bounded_score_mode: bool = False,
        sopa_score_center: float = -0.3,
        sopa_score_temp: float = 1.5,
        sopa_margin: float | None = None,
        martingale_g_cap: float = 5.5,
        martingale_eta_tail: float = 0.25,
        martingale_total_bg_mixture: bool = True,
        martingale_min_regime_bg: int = 50,
        log_prior_mc_by_regime: Sequence[float] | torch.Tensor | None = None,
        inferno_ema_beta: float = 0.05,
        inferno_bandwidth_scale: float = 0.65,
        inferno_scale_invariant: bool = True,
        inferno_tail_refined: bool = True,
    ) -> None:
        if anchor_mode not in ("bernoulli_kl", "logit_l2"):
            raise ValueError(f"Unsupported anchor_mode={anchor_mode!r}; expected 'bernoulli_kl' or 'logit_l2'.")
        dev = next(stage1_model.parameters()).device
        self.wrapper = SpectralTailHydraLoRAWrapper(
            stage1_model,
            rank=rank,
            max_spectral_norm=max_spectral_norm,
            n_top_blocks=n_top_blocks,
            delta_clip=delta_clip,
            feature_mode=feature_mode,
            use_s_base=use_s_base,
            spectral_cap_head=spectral_cap_head,
        ).to(dev)
        sopa_kwargs: dict[str, Any] = {
            "n_pos_max": n_pos_max,
            "betas": sopa_betas,
            "band_weights": sopa_band_weights,
            "gamma_s": sopa_gamma_s,
            "huber_delta": sopa_huber_delta,
            "bounded_score_mode": bool(sopa_bounded_score_mode),
            "score_center": float(sopa_score_center),
            "score_temp": float(sopa_score_temp),
        }
        if sopa_margin is not None:
            sopa_kwargs["margin"] = float(sopa_margin)
        if sopa_band_lambdas is not None:
            sopa_kwargs["band_lambdas"] = sopa_band_lambdas
        self.sopa_loss = HTSOPAPAUCLoss(**sopa_kwargs).to(dev)
        self.mart_loss = MartingaleTailGuard(
            g_cap=martingale_g_cap,
            eta_tail=martingale_eta_tail,
            total_bg_mixture=martingale_total_bg_mixture,
            min_regime_bg=martingale_min_regime_bg,
            log_prior_mc_by_regime=log_prior_mc_by_regime,
        ).to(dev)
        self.include_rate_nuisances = bool(include_rate_nuisances)
        total_nuis = int(n_nuis) + (3 if self.include_rate_nuisances else 0)
        self.inferno_loss = UnbinnedProfileINFERNOv2Loss(
            n_nuis=total_nuis,
            ema_beta=inferno_ema_beta,
            bandwidth_scale=inferno_bandwidth_scale,
            scale_invariant_log_var=inferno_scale_invariant,
            tail_refined_quantiles=inferno_tail_refined,
        ).to(dev)
        self.n_shape_nuis = int(n_nuis)

        self.lambda_sopa = float(lambda_sopa)
        self.lambda_inferno = float(lambda_inferno)
        self.lambda_mart = float(lambda_mart)
        eff_anchor = float(lambda_anchor) if lambda_anchor is not None else float(lambda_kl)
        self.lambda_kl = eff_anchor
        self.lambda_anchor = eff_anchor
        self.anchor_mode = str(anchor_mode)
        self.grad_clip_norm = float(grad_clip_norm)
        self.step_count = 0
        self.nonfinite_grad_skips = 0

        # Train ONLY the unfrozen HydraLoRA + aux_proj + tail head parameters (Stage-1 W0 has requires_grad=False!)
        trainable = [p for p in self.wrapper.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            trainable, lr=float(lr), betas=(float(betas[0]), float(betas[1])), weight_decay=float(weight_decay)
        )
        self.scheduler = WSDScheduler(self.optimizer, total_steps=max(1, int(total_steps)))

    def compute_anchor_loss(
        self,
        s_np: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        delta_phi: torch.Tensor,
    ) -> torch.Tensor:
        """Compute residual anchor loss (`logit_l2` uniform bulk+tail curvature or legacy `bernoulli_kl`)."""
        s_base_f = s_tau_frozen.detach().float()
        if self.anchor_mode == "logit_l2":
            tail_mask = (s_base_f >= -0.30).float()
            dp2 = delta_phi.float().pow(2)
            return dp2.mean() + 1.5 * (dp2 * tail_mask).sum() / tail_mask.sum().clamp_min(1.0)
        # Exact zero-minimum Bernoulli KL(p_base || p_np) anchor to detached Stage-1 Head-A s_tau
        p_base = torch.sigmoid(s_base_f).clamp(1e-5, 1.0 - 1e-5)
        log_p_np = F.logsigmoid(s_np.float())
        log_q_np = F.logsigmoid(-s_np.float())
        return (
            p_base * (torch.log(p_base) - log_p_np)
            + (1.0 - p_base) * (torch.log(1.0 - p_base) - log_q_np)
        ).mean().clamp_min(0.0)

    def train_step_from_cache(
        self,
        h_l0_nominal: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        regime_obs_id: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
        *,
        h_l0_nuis_pm: torch.Tensor | None = None,
        s_tau_nuis_pm: torch.Tensor | None = None,
        h_l0_nuis_delta: torch.Tensor | None = None,
        s_tau_nuis_delta: torch.Tensor | None = None,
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
            h_l0_nuis_delta=h_l0_nuis_delta,
            s_tau_nuis_delta=s_tau_nuis_delta,
        )
        s_np = out["s_np"]
        delta_phi = out["delta_phi"]

        meta_with_reg = dict(train_meta)
        meta_with_reg["regime_obs_id"] = regime_obs_id

        l_sopa = self.sopa_loss(s_np, meta_with_reg)
        l_mart = self.mart_loss(s_np, meta_with_reg)

        s_base_f = s_tau_frozen.detach().float()
        l_kl = self.compute_anchor_loss(s_np, s_base_f, delta_phi)

        if "delta_g_nuis" in out:
            delta_g = out["delta_g_nuis"]
        else:
            delta_g = torch.zeros((s_np.shape[0], self.n_shape_nuis), dtype=torch.float32, device=dev)

        # Attach explicit 3-column physical rate nuisances (charm_norm, nc_norm, flux_ratio) as separate columns
        if self.include_rate_nuisances and "rate_nuis_d_log_w" not in meta_with_reg:
            meta_with_reg["rate_nuis_d_log_w"] = _extract_rate_nuis_matrix(meta_with_reg, int(s_np.shape[0]), dev)

        l_inf, inf_diag = self.inferno_loss(s_np, delta_g, meta_with_reg, update_ema=True)

        total = (
            self.lambda_sopa * l_sopa
            + self.lambda_inferno * l_inf
            + self.lambda_mart * l_mart
            + self.lambda_anchor * l_kl
        )
        total.backward()
        trainable_params = [p for p in self.wrapper.parameters() if p.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, self.grad_clip_norm)
        gn_t = (
            grad_norm.detach().float()
            if isinstance(grad_norm, torch.Tensor)
            else torch.tensor(float(grad_norm), dtype=torch.float32, device=dev)
        )
        self.scheduler.step(self.step_count)
        if torch.isfinite(gn_t):
            self.optimizer.step()
        else:
            self.optimizer.zero_grad(set_to_none=True)
            self.nonfinite_grad_skips += 1
            if self.nonfinite_grad_skips <= 5 or (self.nonfinite_grad_skips % 50 == 0):
                print(
                    f"[WARN][Phase2] Skipping optimizer step at step={self.step_count}: "
                    f"non-finite grad norm (skips={self.nonfinite_grad_skips}).",
                    flush=True,
                )
        self.step_count += 1

        with torch.no_grad():
            dp_det = delta_phi.detach().float()
            sn_det = s_np.detach().float()
            sat_thr = 0.9 * float(self.wrapper.delta_clip)
            is_sat = (dp_det.abs() > sat_thr).float()
            tail_m = (s_base_f >= -0.30).float()
            bulk_m = s_base_f < -0.96
            sat_frac = is_sat.mean()
            tail_sat_frac = (is_sat * tail_m).sum() / tail_m.sum().clamp_min(1.0)
            std_s_base = s_base_f.std(unbiased=False).clamp_min(1e-6)
            std_ratio_all = sn_det.std(unbiased=False) / std_s_base
            has_bulk = (bulk_m.float().sum() >= 2.0)
            std_ratio_bulk = torch.where(
                has_bulk,
                _masked_std_zerosync(sn_det, bulk_m) / _masked_std_zerosync(s_base_f, bulk_m).clamp_min(1e-6),
                std_ratio_all,
            )

        return {
            "total_loss": total.detach(),
            "loss_sopa": l_sopa.detach(),
            "loss_inferno": l_inf.detach(),
            "loss_mart": l_mart.detach(),
            "loss_kl": l_kl.detach(),
            "loss_anchor": l_kl.detach(),
            "grad_norm": grad_norm.detach().float() if isinstance(grad_norm, torch.Tensor) else torch.tensor(float(grad_norm), device=dev),
            "delta_phi_std": dp_det.std(unbiased=False),
            "sat_frac": sat_frac,
            "tail_sat_frac": tail_sat_frac,
            "std_ratio_all": std_ratio_all,
            "std_ratio_bulk": std_ratio_bulk,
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
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=False)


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
        f"gnorm={float(metrics.get('grad_norm', 0.0)):.3f} "
        f"dp_std={float(metrics.get('delta_phi_std', 0.0)):.3f} "
        f"sat={100.0 * float(metrics.get('sat_frac', 0.0)):.2f}% "
        f"tsat={100.0 * float(metrics.get('tail_sat_frac', 0.0)):.2f}% "
        f"stdr={float(metrics.get('std_ratio_all', 1.0)):.3f}/{float(metrics.get('std_ratio_bulk', 1.0)):.3f} "
        f"z0_prof={float(metrics.get('z0_prof', 0.0)):.3f} "
        f"gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
        flush=True,
    )


@torch.no_grad()
def _score_cached_dataset(
    wrapper: SpectralTailHydraLoRAWrapper,
    cache: Mapping[str, torch.Tensor],
    *,
    device: torch.device,
    batch_size: int = 8192,
    include_delta_g: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run fast batched forward pass on cached nominal (and optional nuisance) features."""
    wrapper.eval()
    n_tot = int(cache["h_l0_nominal"].shape[0])
    s_chunks: list[torch.Tensor] = []
    dg_chunks: list[torch.Tensor] = []
    bsz = max(1, int(batch_size))
    has_delta = include_delta_g and ("h_l0_nuis_delta" in cache)
    has_pm = include_delta_g and (not has_delta) and ("h_l0_nuis_pm" in cache)
    for st in range(0, n_tot, bsz):
        sl = slice(st, min(n_tot, st + bsz))
        out_e = wrapper.forward_from_cached_trunk(
            cache["h_l0_nominal"][sl].to(device, non_blocking=True),
            cache["s_tau_frozen"][sl].to(device, non_blocking=True),
            cache["regime_obs_id"][sl].to(device, non_blocking=True),
            h_l0_nuis_pm=cache["h_l0_nuis_pm"][sl].to(device, non_blocking=True) if has_pm else None,
            s_tau_nuis_pm=cache["s_tau_nuis_pm"][sl].to(device, non_blocking=True) if (has_pm and "s_tau_nuis_pm" in cache) else None,
            h_l0_nuis_delta=cache["h_l0_nuis_delta"][sl].to(device, non_blocking=True) if has_delta else None,
            s_tau_nuis_delta=cache["s_tau_nuis_delta"][sl].to(device, non_blocking=True) if (has_delta and "s_tau_nuis_delta" in cache) else None,
        )
        s_chunks.append(out_e["s_np"].detach().float().cpu())
        if "delta_g_nuis" in out_e:
            dg_chunks.append(out_e["delta_g_nuis"].detach().float().cpu())
    s_all = torch.cat(s_chunks, dim=0)
    dg_all = torch.cat(dg_chunks, dim=0) if dg_chunks else None
    return s_all, dg_all


def _compute_val_scorecard_from_scores(
    s_np: np.ndarray,
    s_tau: np.ndarray,
    val_meta: Mapping[str, torch.Tensor],
    regime_obs_id: np.ndarray,
    *,
    delta_clip: float,
) -> dict[str, float]:
    """Fast numpy evaluation of Stage 344 validation scorecard on cached `r10` scores."""
    y4_t = val_meta["label_4"] if "label_4" in val_meta else val_meta["y4"]
    y4 = y4_t.long().cpu().numpy()
    is_tau = y4 == 2
    w_ht = val_meta["ht_weight"].float().cpu().numpy() if "ht_weight" in val_meta else None
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)

    t1, _ = efficiency_at_fpr(s_np, is_tau, 0.01, weights=w_ht)
    t01, _ = efficiency_at_fpr(s_np, is_tau, 0.001, weights=w_ht)
    res: dict[str, float] = {
        "t_at_1pct_fpr": float(t1),
        "t_at_0p1pct_fpr": float(t01),
    }

    f30 = reg == 0
    if np.any(f30 & is_tau) and np.any(f30 & (~is_tau)):
        w_f30 = w_ht[f30] if w_ht is not None else None
        ft1, _ = efficiency_at_fpr(s_np[f30], is_tau[f30], 0.01, weights=w_f30)
        ft01, _ = efficiency_at_fpr(s_np[f30], is_tau[f30], 0.001, weights=w_f30)
        res["front30_t_at_1pct_fpr"] = float(ft1)
        res["front30_t_at_0p1pct_fpr"] = float(ft01)
    else:
        res["front30_t_at_1pct_fpr"] = float("nan")
        res["front30_t_at_0p1pct_fpr"] = float("nan")

    if "charm_flag" in val_meta:
        hc_bg = (val_meta["charm_flag"].long().cpu().numpy() > 0) & (~is_tau)
        w74 = (
            val_meta["is_w184"].bool().cpu().numpy()
            if "is_w184" in val_meta
            else np.ones(y4.size, dtype=bool)
        )
        m1_pos = is_tau
        m1_neg = (~is_tau) & hc_bg & w74
        m1 = m1_pos | m1_neg
        if int(np.sum(m1_pos)) >= 2 and int(np.sum(m1_neg)) >= 2:
            res["Tau_vs_W184_Charm"] = float(paired_delong_auroc_test(m1_pos[m1], s_np[m1], s_np[m1])["auc_a"])
        else:
            res["Tau_vs_W184_Charm"] = float("nan")

        m_bg_w = (~is_tau) & w74
        y_ch_w = hc_bg[m_bg_w]
        if int(np.sum(y_ch_w)) >= 2 and int(np.sum(~y_ch_w)) >= 2:
            res["Charm_vs_Light_Contam_on_s_tau"] = float(
                paired_delong_auroc_test(y_ch_w, s_np[m_bg_w], s_np[m_bg_w])["auc_a"]
            )
        else:
            res["Charm_vs_Light_Contam_on_s_tau"] = float("nan")

    dp_stats = compute_delta_phi_stats_np(s_np, s_tau, delta_clip=delta_clip)
    for k, v in dp_stats.items():
        res[f"dp_{k}"] = float(v)
    return res


def _save_phase2_checkpoint(
    ckpt_file: Path,
    *,
    trainer: Phase2TailTrainer,
    cfg: Gen6Config,
    epoch: int,
    last_metrics: Mapping[str, float],
    val_metrics: Mapping[str, float] | None = None,
) -> str:
    loss_val = float(last_metrics.get("total_loss", 0.0)) if last_metrics else 0.0
    trainable_ok = all(
        bool(torch.isfinite(p).all().item())
        for p in trainer.wrapper.parameters()
        if p.requires_grad
    )
    if not math.isfinite(loss_val) or not trainable_ok:
        print(
            f"[WARN][Phase2] Refusing to overwrite {ckpt_file}: "
            f"non-finite trainable weights or total_loss={loss_val}!",
            flush=True,
        )
        return str(ckpt_file)
    ckpt_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_ckpt = ckpt_file.with_suffix(ckpt_file.suffix + ".tmp")
    lora_sd = {
        k: v for k, v in trainer.wrapper.state_dict().items()
        if not k.startswith("frozen_stage1_model.")
    }
    meta = trainer.wrapper.wrapper_metadata()
    torch.save(
        {
            "step": trainer.step_count,
            "epoch": int(epoch),
            "config_sha256": cfg.config_sha256(),
            "wrapper_metadata": meta,
            "feature_mode": meta["feature_mode"],
            "delta_clip": meta["delta_clip"],
            "use_s_base": meta["use_s_base"],
            "spectral_cap_head": meta["spectral_cap_head"],
            "log_prior_mc_by_regime": trainer.mart_loss.log_prior_by_regime.detach().cpu().tolist(),
            "lora_state_dict": lora_sd,
            "optimizer_state_dict": trainer.optimizer.state_dict(),
            "scheduler_state_dict": trainer.scheduler.state_dict(),
            "last_metrics": dict(last_metrics),
            "val_metrics": dict(val_metrics) if val_metrics is not None else None,
        },
        tmp_ckpt,
    )
    os.replace(tmp_ckpt, ckpt_file)
    return str(ckpt_file)


def _assert_val_shards_are_r10(val_shards: Sequence[str]) -> None:
    """Hard governance guard (Minor-1): in non-smoke mode, `--val-shards` MUST contain strictly `r10` (`r_mod20 == 10`)."""
    for raw_sp in val_shards:
        sp = Path(raw_sp)
        checked = False
        manifest_p = sp / "manifest.json"
        if manifest_p.is_file():
            manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
            if "r_mod20" in manifest:
                r_val = int(manifest["r_mod20"])
                if r_val != 10:
                    raise ValueError(
                        f"--val-shards MUST contain strictly r10 (r_mod20 == 10) shards in non-smoke mode; "
                        f"got r_mod20={r_val} in {sp}"
                    )
                checked = True
        rmod_p = sp / "r_mod20.npy"
        if rmod_p.is_file():
            arr = np.load(rmod_p, mmap_mode="r")
            uniq = np.unique(arr)
            if uniq.size == 0 or not np.all(uniq == 10):
                raise ValueError(
                    f"--val-shards MUST contain strictly r10 (r_mod20 == 10) events in non-smoke mode; "
                    f"got r_mod20={uniq.tolist()} in {sp}"
                )
            checked = True
        if not checked:
            raise ValueError(
                f"--val-shards governance check could not verify r_mod20 == 10 for {sp} "
                "(missing both manifest.json['r_mod20'] and r_mod20.npy)."
            )


def _evaluate_r10_selection(
    *,
    wrapper: SpectralTailHydraLoRAWrapper,
    val_cache: Mapping[str, torch.Tensor],
    val_meta: Mapping[str, torch.Tensor],
    base_r10_metrics: Mapping[str, float],
    cur_z0_prof: float,
    base_z0_prof: float,
    device: torch.device,
    batch_size: int,
    epoch: int,
    n_epochs: int,
    step: int,
    tag: str = "val_r10",
) -> tuple[dict[str, Any], bool, float]:
    """Evaluate cached `r10` scorecard, physical health gate, and composite selection score."""
    s_val_cpu, _ = _score_cached_dataset(
        wrapper,
        val_cache,
        device=device,
        batch_size=max(batch_size, 4096),
        include_delta_g=False,
    )
    val_m: dict[str, Any] = _compute_val_scorecard_from_scores(
        s_val_cpu.numpy(),
        val_cache["s_tau_frozen"].numpy(),
        val_meta,
        val_cache["regime_obs_id"].numpy(),
        delta_clip=wrapper.delta_clip,
    )
    d_t1 = float(val_m["t_at_1pct_fpr"]) - float(base_r10_metrics["t_at_1pct_fpr"])
    d_t01 = float(val_m["t_at_0p1pct_fpr"]) - float(base_r10_metrics["t_at_0p1pct_fpr"])
    d_f30 = float(val_m["front30_t_at_1pct_fpr"]) - float(base_r10_metrics["front30_t_at_1pct_fpr"])
    d_ch = float(val_m.get("Tau_vs_W184_Charm", float("nan"))) - float(base_r10_metrics.get("Tau_vs_W184_Charm", float("nan")))
    d_ct = float(val_m.get("Charm_vs_Light_Contam_on_s_tau", float("nan"))) - float(base_r10_metrics.get("Charm_vs_Light_Contam_on_s_tau", float("nan")))
    d_z0_prof = float(cur_z0_prof) - float(base_z0_prof)

    # Clean physical Stage 345 health gate (no backwards dContam penalty!)
    is_healthy = bool(
        float(val_m["dp_sat_frac"]) < 0.02
        and float(val_m["dp_tail_sat_frac"]) < 0.05
        and 0.75 <= float(val_m["dp_std_ratio_all"]) <= 1.30
        and 0.75 <= float(val_m["dp_std_ratio_bulk"]) <= 1.30
        and float(val_m["dp_std"]) >= 0.03
        and d_t1 >= -0.0015
        and d_t01 >= -0.0010
        and (np.isnan(d_ch) or d_ch >= -0.0020)
    )
    sel_score = float(
        d_t1
        + 2.0 * d_t01
        + (0.10 * d_z0_prof if np.isfinite(d_z0_prof) else 0.0)
    )
    val_m["epoch"] = int(epoch + 1)
    val_m["step"] = int(step)
    val_m["train_z0_prof"] = float(cur_z0_prof)
    val_m["d_z0_prof"] = float(d_z0_prof)
    val_m["d_t_at_1pct_fpr"] = float(d_t1)
    val_m["d_t_at_0p1pct_fpr"] = float(d_t01)
    val_m["d_Tau_vs_W184_Charm"] = float(d_ch)
    val_m["is_healthy"] = is_healthy
    val_m["sel_score"] = sel_score

    print(
        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/{tag}] ep={epoch + 1}/{n_epochs} step={step} "
        f"T@1%={val_m['t_at_1pct_fpr']:.4f}({d_t1:+.4f}) "
        f"T@0.1%={val_m['t_at_0p1pct_fpr']:.4f}({d_t01:+.4f}) "
        f"F30_T@1%={val_m['front30_t_at_1pct_fpr']:.4f}({d_f30:+.4f}) "
        f"Charm={val_m.get('Tau_vs_W184_Charm', float('nan')):.4f}({d_ch:+.4f}) "
        f"Contam={val_m.get('Charm_vs_Light_Contam_on_s_tau', float('nan')):.4f}({d_ct:+.4f}) "
        f"Z0_prof={cur_z0_prof:.4f}({d_z0_prof:+.4f}) "
        f"sat={100.0 * val_m['dp_sat_frac']:.2f}% tsat={100.0 * val_m['dp_tail_sat_frac']:.2f}% "
        f"stdr={val_m['dp_std_ratio_all']:.3f}/{val_m['dp_std_ratio_bulk']:.3f} "
        f"dp_std={val_m['dp_std']:.3f} sel={sel_score:+.4f} healthy={int(is_healthy)}",
        flush=True,
    )
    return val_m, is_healthy, sel_score


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pinpoint-Gen6 Phase-2 Zero-Drift Tail-HydraLoRA + INFERNO-v2 CLI")
    p.add_argument("--config", type=str, required=True, help="Path to Gen6 YAML config.")
    p.add_argument("--signoff", "--signoff-json", dest="signoff", type=str, default=None, help="Path to pre_train_audit_signoff.json (MANDATORY unless --smoke-test-only).")
    p.add_argument("--smoke-test-only", action="store_true", help="Local unit-test smoke mode only.")
    p.add_argument("--train-shards", type=str, nargs="*", default=None, help="Gen6-Train (r in 0..9) mmap shard directories.")
    p.add_argument("--val-shards", type=str, nargs="*", default=None, help="Optional Gen6-Val (r10 ONLY in non-smoke mode) mmap shard directories for fast mid-epoch & epoch-end best-r10 selection.")
    p.add_argument("--stage1-ckpt", "--ckpt", dest="stage1_ckpt", type=str, default=None, help="Frozen Stage-1 checkpoint path.")
    p.add_argument("--out-dir", "--output-dir", dest="output_dir", type=str, default="/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/phase2")
    p.add_argument("--rank", type=int, default=None, help="Override stage2_tail.rank.")
    p.add_argument("--max-spectral-norm", type=float, default=None, help="Override stage2_tail.max_spectral_norm.")
    p.add_argument("--n-top-blocks", type=int, default=None, help="Override stage2_tail.n_top_blocks.")
    p.add_argument("--delta-clip", type=float, default=None, help="Override stage2_tail.delta_clip.")
    p.add_argument("--feature-mode", type=str, choices=("rich_pre_moe", "trunk_only"), default=None, help="Override stage2_tail.feature_mode.")
    p.add_argument("--nuis-storage", type=str, choices=("delta", "pm"), default=None, help="Override stage2_tail.nuis_storage.")
    p.add_argument("--lr", type=float, default=None, help="Override optimizer.adamw_group.lr.")
    p.add_argument("--weight-decay", type=float, default=None, help="Override optimizer.adamw_group.weight_decay.")
    p.add_argument("--grad-clip", type=float, default=None, help="Override optimizer.grad_clip_norm.")
    p.add_argument("--lambda-sopa", type=float, default=None, help="Override stage2_tail.lambda_sopa.")
    p.add_argument("--lambda-inferno", type=float, default=None, help="Override stage2_tail.lambda_inferno.")
    p.add_argument("--lambda-mart", type=float, default=None, help="Override stage2_tail.lambda_mart.")
    p.add_argument("--lambda-kl", type=float, default=None, help="Override stage2_tail.lambda_kl (legacy alias for --lambda-anchor).")
    p.add_argument("--lambda-anchor", type=float, default=None, help="Override stage2_tail.lambda_anchor.")
    p.add_argument("--anchor-mode", type=str, choices=("bernoulli_kl", "logit_l2"), default=None, help="Override stage2_tail.anchor_mode.")
    p.add_argument("--eval-every-steps", type=int, default=None, help="Evaluate cached r10 every N steps mid-epoch (0 disables mid-epoch eval; default: YAML stage2_tail.eval_every_steps or 0).")
    p.add_argument("--batch-size", type=int, default=None, help="Cached Phase-2 training batch size (default: YAML stage2_tail.batch_size or 32).")
    p.add_argument("--cache-batch-size", type=int, default=256, help="DataLoader batch size for one-time frozen Stage-1 trunk caching.")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200, help="Sync & print progress every N steps (and at epoch end).")
    p.add_argument("--abort-sat-frac", type=float, default=0.05, help="Fast saturation abort threshold if sat_frac > threshold after epoch 1.")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--epochs", type=int, default=None, help="Phase-2 epochs (default: YAML stage2_tail.epochs or 8).")
    p.add_argument("--max-steps", type=int, default=None)
    return p


def _stream_obs_and_collect_meta(
    pair_iter: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]],
    meta_out: list[dict[str, torch.Tensor]],
) -> Iterator[Mapping[str, Any]]:
    """Stream raw observable batches straight into trunk caching while keeping only compact Phase-2 meta keys."""
    for obs_b, meta_b in pair_iter:
        bsz_b = int(obs_b["o_route"].shape[0])
        meta_out.append(
            {
                k: v.detach().cpu()
                for k, v in meta_b.items()
                if k in _PHASE2_META_KEYS and isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz_b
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
        if args.val_shards and not args.smoke_test_only:
            _assert_val_shards_are_r10(args.val_shards)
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
        feature_mode = str(args.feature_mode) if args.feature_mode is not None else str(s2_cfg.get("feature_mode", "rich_pre_moe"))
        nuis_storage = str(args.nuis_storage) if args.nuis_storage is not None else str(s2_cfg.get("nuis_storage", "delta"))
        default_dclip = 3.0 if feature_mode == "rich_pre_moe" else 5.0
        delta_clip = float(args.delta_clip) if args.delta_clip is not None else float(s2_cfg.get("delta_clip", default_dclip))
        use_s_base_cfg = s2_cfg.get("use_s_base", None)
        use_s_base = None if use_s_base_cfg is None else bool(use_s_base_cfg)
        spectral_cap_cfg = s2_cfg.get("spectral_cap_head", None)
        spectral_cap_head = None if spectral_cap_cfg is None else bool(spectral_cap_cfg)

        lr = float(args.lr) if args.lr is not None else float(adamw_cfg.get("lr", 8.0e-4))
        betas_raw = adamw_cfg.get("betas", (0.9, 0.98))
        betas = (float(betas_raw[0]), float(betas_raw[1]))
        weight_decay = float(args.weight_decay) if args.weight_decay is not None else float(adamw_cfg.get("weight_decay", 1.0e-2))
        grad_clip_norm = float(args.grad_clip) if args.grad_clip is not None else float(opt_cfg.get("grad_clip_norm", 2.0))

        sopa_bounded_score_mode = bool(s2_cfg.get("sopa_bounded_score_mode", s2_cfg.get("bounded_score_mode", False)))
        sopa_score_center = float(s2_cfg.get("sopa_score_center", -0.3))
        sopa_score_temp = float(s2_cfg.get("sopa_score_temp", 1.5))
        sopa_margin_cfg = s2_cfg.get("sopa_margin", None)
        sopa_margin = float(sopa_margin_cfg) if sopa_margin_cfg is not None else (0.25 if sopa_bounded_score_mode else 1.0)
        sopa_betas_raw = s2_cfg.get("sopa_betas", (0.001, 0.01))
        sopa_betas = (float(sopa_betas_raw[0]), float(sopa_betas_raw[1]))
        sopa_w_raw = s2_cfg.get("sopa_band_weights", (0.55, 0.45))
        sopa_band_weights = (float(sopa_w_raw[0]), float(sopa_w_raw[1]))
        default_blam = (0.04, 0.12) if sopa_bounded_score_mode else (0.35, 0.85)
        sopa_lam_raw = s2_cfg.get("sopa_band_lambdas", default_blam)
        sopa_band_lambdas = (float(sopa_lam_raw[0]), float(sopa_lam_raw[1])) if sopa_lam_raw is not None else None
        sopa_huber_delta = float(s2_cfg.get("sopa_huber_delta", 2.0))
        sopa_gamma_s = float(s2_cfg.get("sopa_gamma_s", s2_cfg.get("gamma_s", 0.20)))

        martingale_g_cap = float(s2_cfg.get("martingale_g_cap", 5.5))
        martingale_eta_tail = float(s2_cfg.get("martingale_eta_tail", 0.25))
        martingale_total_bg = bool(s2_cfg.get("martingale_total_bg_mixture", True))
        martingale_min_reg_bg = int(s2_cfg.get("martingale_min_regime_bg", 50))

        inferno_ema_beta = float(s2_cfg.get("inferno_ema_beta", 0.05))
        inferno_bandwidth_scale = float(s2_cfg.get("inferno_bandwidth_scale", 0.65))
        inferno_scale_inv = bool(s2_cfg.get("inferno_scale_invariant", True))
        inferno_tail_ref = bool(s2_cfg.get("inferno_tail_refined", True))

        anchor_mode = str(args.anchor_mode) if args.anchor_mode is not None else str(s2_cfg.get("anchor_mode", "bernoulli_kl"))
        lambda_sopa = float(args.lambda_sopa) if args.lambda_sopa is not None else float(s2_cfg.get("lambda_sopa", 1.0))
        lambda_inferno = float(args.lambda_inferno) if args.lambda_inferno is not None else float(s2_cfg.get("lambda_inferno", 0.20))
        lambda_mart = float(args.lambda_mart) if args.lambda_mart is not None else float(s2_cfg.get("lambda_mart", 0.30))
        if args.lambda_anchor is not None:
            lambda_anchor = float(args.lambda_anchor)
        elif args.lambda_kl is not None:
            lambda_anchor = float(args.lambda_kl)
        else:
            lambda_anchor = float(s2_cfg.get("lambda_anchor", s2_cfg.get("lambda_kl", 0.02)))

        eval_every_steps = (
            max(0, int(args.eval_every_steps))
            if args.eval_every_steps is not None
            else max(0, int(s2_cfg.get("eval_every_steps", 0)))
        )
        wsd_warmup_frac = float(s2_cfg.get("wsd_warmup_frac", 0.05))
        wsd_stable_frac = float(s2_cfg.get("wsd_stable_frac", 0.75))

        train_batch_size = int(args.batch_size) if args.batch_size is not None else int(s2_cfg.get("batch_size", 32))
        cache_batch_size = max(1, int(args.cache_batch_size))
        n_epochs = int(args.epochs) if args.epochs is not None else int(s2_cfg.get("epochs", 8))

        nu_det_shifts = build_active_det_nuis_shifts() if nuis_storage == "delta" else torch.eye(6, dtype=torch.float32)
        n_shape_nuis = int(nu_det_shifts.shape[0])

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
            delta_clip=delta_clip,
            feature_mode=feature_mode,
            use_s_base=use_s_base,
            spectral_cap_head=spectral_cap_head,
            n_nuis=n_shape_nuis,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            total_steps=max(1, n_epochs * 10),
            lambda_sopa=lambda_sopa,
            lambda_inferno=lambda_inferno,
            lambda_mart=lambda_mart,
            lambda_kl=lambda_anchor,
            lambda_anchor=lambda_anchor,
            anchor_mode=anchor_mode,
            sopa_betas=sopa_betas,
            sopa_band_weights=sopa_band_weights,
            sopa_band_lambdas=sopa_band_lambdas,
            sopa_huber_delta=sopa_huber_delta,
            sopa_gamma_s=sopa_gamma_s,
            sopa_bounded_score_mode=sopa_bounded_score_mode,
            sopa_score_center=sopa_score_center,
            sopa_score_temp=sopa_score_temp,
            sopa_margin=sopa_margin,
            martingale_g_cap=martingale_g_cap,
            martingale_eta_tail=martingale_eta_tail,
            martingale_total_bg_mixture=martingale_total_bg,
            martingale_min_regime_bg=martingale_min_reg_bg,
            inferno_ema_beta=inferno_ema_beta,
            inferno_bandwidth_scale=inferno_bandwidth_scale,
            inferno_scale_invariant=inferno_scale_inv,
            inferno_tail_refined=inferno_tail_ref,
        )
        digitizer = DifferentiablePinpointDigitizer(
            gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32"))
        ).to(dev)

        ds: Gen6MmapR3Dataset | None = None
        pair_stream: Iterable[tuple[Mapping[str, Any], Mapping[str, Any]]] | None = None
        if args.train_shards:
            ds = Gen6MmapR3Dataset(
                args.train_shards,
                include_truth=True,
                gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
            )
            if len(ds) > 0:
                n_workers = int(args.num_workers)
                pair_stream = DataLoader(
                    ds,
                    batch_size=cache_batch_size,
                    shuffle=False,
                    num_workers=n_workers,
                    pin_memory=(dev.type == "cuda"),
                    persistent_workers=False,
                    prefetch_factor=(2 if n_workers > 0 else None),
                    collate_fn=_collate_phase2_varlen,
                )
        elif args.smoke_test_only:
            bsz_s = min(train_batch_size, 8)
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
        best_r10_ckpt_path: str | None = None
        best_r10_epoch: int | None = None
        best_r10_step: int | None = None
        best_r10_metrics: dict[str, Any] | None = None
        base_r10_metrics: dict[str, float] | None = None
        epoch_history: list[dict[str, Any]] = []
        val_eval_history: list[dict[str, Any]] = []
        edges_refreshed_epochs = 0
        aborted_saturation = False
        step0_diagnostics: dict[str, Any] = {}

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
                nuis_storage=nuis_storage,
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
                f"cached_events={n_tot} feat_dim={int(cache['h_l0_nominal'].shape[-1])} "
                f"nuis_storage={nuis_storage} elapsed_s={dt_cache:.2f} "
                f"evt/s={float(n_tot) / dt_cache:.1f} gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
                flush=True,
            )

            # Optional fast nominal cache for validation shards (r10)
            val_cache: dict[str, torch.Tensor] | None = None
            val_meta: dict[str, torch.Tensor] = {}
            if args.val_shards:
                t_val0 = time.perf_counter()
                val_ds = Gen6MmapR3Dataset(
                    args.val_shards,
                    include_truth=True,
                    gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                    gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                    gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
                )
                if len(val_ds) > 0:
                    n_workers_v = int(args.num_workers)
                    val_loader = DataLoader(
                        val_ds,
                        batch_size=cache_batch_size,
                        shuffle=False,
                        num_workers=n_workers_v,
                        pin_memory=(dev.type == "cuda"),
                        persistent_workers=False,
                        prefetch_factor=(2 if n_workers_v > 0 else None),
                        collate_fn=_collate_phase2_varlen,
                    )
                    val_meta_list: list[dict[str, torch.Tensor]] = []
                    val_cache = trainer.wrapper.precompute_frozen_trunk_cache(
                        _stream_obs_and_collect_meta(val_loader, val_meta_list),
                        digitizer=None,
                        nu_det_shifts=None,
                        device=dev,
                        amp_dtype=amp_dtype,
                        cache_dtype=torch.float16,
                        n_total_hint=len(val_ds),
                        log_every=log_every,
                        nuis_storage=nuis_storage,
                        use_raw_nominal=True,
                    )
                    del val_loader
                    if val_meta_list:
                        for k in val_meta_list[0].keys():
                            if all(k in m for m in val_meta_list):
                                val_meta[k] = torch.cat([m[k] for m in val_meta_list], dim=0)
                    del val_meta_list
                    dt_val = max(time.perf_counter() - t_val0, 1e-6)
                    s_tau_val_np = val_cache["s_tau_frozen"].numpy()
                    base_r10_metrics = _compute_val_scorecard_from_scores(
                        s_tau_val_np,
                        s_tau_val_np,
                        val_meta,
                        val_cache["regime_obs_id"].numpy(),
                        delta_clip=trainer.wrapper.delta_clip,
                    )
                    print(
                        f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/val_cache] "
                        f"val_events={int(val_cache['h_l0_nominal'].shape[0])} elapsed_s={dt_val:.2f} "
                        f"base_T@1%={base_r10_metrics['t_at_1pct_fpr']:.4f} "
                        f"base_T@0.1%={base_r10_metrics['t_at_0p1pct_fpr']:.4f} "
                        f"base_F30_T@1%={base_r10_metrics['front30_t_at_1pct_fpr']:.4f} "
                        f"base_Charm={base_r10_metrics.get('Tau_vs_W184_Charm', float('nan')):.4f} "
                        f"base_Contam={base_r10_metrics.get('Charm_vs_Light_Contam_on_s_tau', float('nan')):.4f}",
                        flush=True,
                    )

            # 2. Strictly global unique pos_idx across concatenated shards (ZERO shard-local collisions!)
            y4_cat = cat_meta.get("label_4", cat_meta.get("y4"))
            if "is_tau" in cat_meta:
                is_tau_cat = cat_meta["is_tau"].bool()
            elif y4_cat is not None:
                is_tau_cat = y4_cat.long() == 2
            else:
                is_tau_cat = torch.ones((n_tot,), dtype=torch.bool)
            n_pos_tot = int(is_tau_cat.sum().item())
            if n_pos_tot > int(trainer.sopa_loss.n_pos_max):
                new_cap = n_pos_tot + 1024
                trainer.sopa_loss.n_pos_max = new_cap
                trainer.sopa_loss.log_v_pos_state = torch.zeros((new_cap, 2), dtype=torch.float32, device=dev)
                trainer.sopa_loss.pos_seen = torch.zeros((new_cap, 2), dtype=torch.bool, device=dev)
            n_pos_max = int(trainer.sopa_loss.n_pos_max)
            cat_meta["pos_idx"] = (torch.cumsum(is_tau_cat.long(), dim=0) - 1).clamp_min(0) % n_pos_max

            # 3. Dynamic exact HT-weighted MC training log-prior per regime (NEVER hardcoded MC8588!)
            log_prior_mc_reg, global_lp_mc = compute_mc_log_prior_by_regime(
                is_tau_cat,
                cache["regime_obs_id"],
                cat_meta.get("ht_weight"),
            )
            trainer.mart_loss.set_log_prior_by_regime(log_prior_mc_reg, global_lp_mc)

            # Step-0 calibration & identity diagnostics
            with torch.no_grad():
                meta_full_cpu = dict(cat_meta)
                meta_full_cpu["regime_obs_id"] = cache["regime_obs_id"]
                s_tau_cpu = cache["s_tau_frozen"]
                lp_ev = log_prior_mc_reg[cache["regime_obs_id"].long().clamp(0, 3)]
                g_llr0 = (s_tau_cpu - lp_ev).clamp(-12.0, 8.5)
                bg_m0 = ~is_tau_cat
                w_bg0 = (
                    cat_meta["ht_weight"].float().clamp_min(1e-4)[bg_m0]
                    if "ht_weight" in cat_meta
                    else torch.ones((int(bg_m0.sum().item()),), dtype=torch.float32)
                )
                e_bg_exp_g0 = (
                    float((torch.exp(g_llr0[bg_m0]) * w_bg0).sum().item() / max(float(w_bg0.sum().item()), 1e-6))
                    if bool(bg_m0.any().item())
                    else float("nan")
                )
                # Step-0 martingale loss on first min(n_tot, 16384) events (fast, exact)
                n_m0 = min(n_tot, 16384)
                m0_sub = {k: v[:n_m0].to(dev) for k, v in meta_full_cpu.items()}
                loss_mart_step0 = float(trainer.mart_loss(s_tau_cpu[:n_m0].to(dev), m0_sub).detach().cpu())

            # 4. Anchor tail-refined INFERNO edges on Stage-1 scores + 1-pass FP64 I_bar warm-start
            trainer.inferno_loss.update_edges_from_scores(
                cache["s_tau_frozen"].to(dev),
                cache["regime_obs_id"].to(dev),
                is_sig=is_tau_cat.to(dev),
            )
            if "s_tau_nuis_delta" in cache:
                dg_step0 = cache["s_tau_nuis_delta"]
            elif "s_tau_nuis_pm" in cache:
                dg_step0 = 0.5 * (cache["s_tau_nuis_pm"][:, :, 0] - cache["s_tau_nuis_pm"][:, :, 1])
            else:
                dg_step0 = torch.zeros((n_tot, n_shape_nuis), dtype=torch.float32)
            ws_meta = dict(cat_meta)
            ws_meta["regime_obs_id"] = cache["regime_obs_id"]
            if trainer.include_rate_nuisances:
                ws_meta["rate_nuis_d_log_w"] = _extract_rate_nuis_matrix(ws_meta, n_tot, torch.device("cpu"))
            ws0 = trainer.inferno_loss.warm_start_fisher(cache["s_tau_frozen"], dg_step0, ws_meta)
            base_z0_prof = float(ws0["z0_prof"].cpu())
            base_z0_stat = float(ws0["z0_stat"].cpu())

            step0_diagnostics = {
                "log_prior_mc_by_regime": [float(x) for x in log_prior_mc_reg.tolist()],
                "global_log_prior_mc": float(global_lp_mc),
                "e_bg_exp_g_step0": float(e_bg_exp_g0),
                "loss_mart_step0": float(loss_mart_step0),
                "z0_prof_step0": float(base_z0_prof),
                "z0_stat_step0": float(base_z0_stat),
            }
            print(
                f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/init] "
                f"n_pos={n_pos_tot} log_prior_mc={[round(x, 4) for x in log_prior_mc_reg.tolist()]} "
                f"E_bg[exp(g)]={e_bg_exp_g0:.4f} loss_mart0={loss_mart_step0:.4f} "
                f"Z0_prof0={base_z0_prof:.4f} Z0_stat0={base_z0_stat:.4f}",
                flush=True,
            )

            bsz_c = min(train_batch_size, max(1, n_tot))
            n_steps_ep = max(1, (n_tot + bsz_c - 1) // bsz_c)
            total_steps = max(1, n_epochs * n_steps_ep)
            if args.max_steps is not None:
                total_steps = min(total_steps, int(args.max_steps))
            trainer.scheduler = WSDScheduler(
                trainer.optimizer,
                total_steps=total_steps,
                warmup_frac=wsd_warmup_frac,
                stable_frac=wsd_stable_frac,
            )

            # 5. Fast top-4 HydraLoRA cached training loop (frozen Stage-1 W0 never re-executed!)
            logged_step = -1
            win_t0 = time.perf_counter()
            win_events = 0
            best_sel_score = -1e18
            last_ep_done = -1
            for ep in range(n_epochs):
                if args.max_steps is not None and trainer.step_count >= int(args.max_steps):
                    break
                last_ep_done = ep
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
                        h_l0_nuis_delta=cache["h_l0_nuis_delta"][idx].to(dev, non_blocking=True) if "h_l0_nuis_delta" in cache else None,
                        s_tau_nuis_delta=cache["s_tau_nuis_delta"][idx].to(dev, non_blocking=True) if "s_tau_nuis_delta" in cache else None,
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

                    # Fast mid-epoch r10 evaluation & best_r10 selection (exact full-cache Z0_prof, zero minibatch Jensen bias!)
                    if (
                        val_cache is not None
                        and base_r10_metrics is not None
                        and eval_every_steps > 0
                        and (trainer.step_count % eval_every_steps == 0)
                        and (start + bsz_c < n_tot)
                    ):
                        if trainer.step_count != logged_step:
                            last_metrics = _materialize_phase2_metrics(step_out)
                        s_mid_cpu, dg_mid_cpu = _score_cached_dataset(
                            trainer.wrapper,
                            cache,
                            device=dev,
                            batch_size=max(bsz_c, 4096),
                            include_delta_g=True,
                        )
                        if dg_mid_cpu is not None:
                            ws_mid = trainer.inferno_loss.warm_start_fisher(s_mid_cpu, dg_mid_cpu, ws_meta)
                            cur_z0_mid = float(ws_mid["z0_prof"].cpu())
                        else:
                            cur_z0_mid = float(last_metrics.get("z0_prof", float("nan")))
                        val_mid, is_healthy_mid, sel_mid = _evaluate_r10_selection(
                            wrapper=trainer.wrapper,
                            val_cache=val_cache,
                            val_meta=val_meta,
                            base_r10_metrics=base_r10_metrics,
                            cur_z0_prof=cur_z0_mid,
                            base_z0_prof=base_z0_prof,
                            device=dev,
                            batch_size=bsz_c,
                            epoch=ep,
                            n_epochs=n_epochs,
                            step=trainer.step_count,
                            tag="val_r10_mid",
                        )
                        val_eval_history.append(val_mid)
                        if is_healthy_mid and sel_mid > best_sel_score and args.train_shards:
                            best_sel_score = sel_mid
                            best_r10_epoch = ep + 1
                            best_r10_step = trainer.step_count
                            best_r10_metrics = dict(val_mid)
                            best_r10_ckpt_path = _save_phase2_checkpoint(
                                Path(args.output_dir) / "phase2_hydralora_best_r10.pt",
                                trainer=trainer,
                                cfg=cfg,
                                epoch=ep,
                                last_metrics=last_metrics,
                                val_metrics=best_r10_metrics,
                            )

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

                # Epoch-end INFERNO edge refresh, full-cache health & Z0_prof eval, and fast r10 validation
                if not ep_hit_max_steps:
                    s_cur_cpu, dg_cur_cpu = _score_cached_dataset(
                        trainer.wrapper,
                        cache,
                        device=dev,
                        batch_size=max(bsz_c, 4096),
                        include_delta_g=True,
                    )
                    trainer.inferno_loss.update_edges_from_scores(
                        s_cur_cpu.to(dev),
                        cache["regime_obs_id"].to(dev),
                        is_sig=is_tau_cat.to(dev),
                    )
                    edges_refreshed_epochs += 1

                    # Full-cache exact Z0_prof & delta_phi health telemetry
                    if dg_cur_cpu is not None:
                        ws_ep = trainer.inferno_loss.warm_start_fisher(s_cur_cpu, dg_cur_cpu, ws_meta)
                        ep_z0_prof = float(ws_ep["z0_prof"].cpu())
                        ep_z0_stat = float(ws_ep["z0_stat"].cpu())
                    else:
                        ep_z0_prof = float(last_metrics.get("z0_prof", float("nan")))
                        ep_z0_stat = float(last_metrics.get("z0_stat", float("nan")))

                    train_dp_stats = compute_delta_phi_stats_np(
                        s_cur_cpu.numpy(),
                        cache["s_tau_frozen"].numpy(),
                        delta_clip=trainer.wrapper.delta_clip,
                    )
                    ep_record: dict[str, Any] = {
                        "epoch": ep + 1,
                        "step": trainer.step_count,
                        "train_metrics": dict(last_metrics),
                        "train_delta_phi": train_dp_stats,
                        "train_z0_prof": ep_z0_prof,
                        "train_z0_stat": ep_z0_stat,
                    }

                    val_m: dict[str, Any] | None = None
                    if val_cache is not None and base_r10_metrics is not None:
                        val_m, is_healthy, sel_score = _evaluate_r10_selection(
                            wrapper=trainer.wrapper,
                            val_cache=val_cache,
                            val_meta=val_meta,
                            base_r10_metrics=base_r10_metrics,
                            cur_z0_prof=ep_z0_prof,
                            base_z0_prof=base_z0_prof,
                            device=dev,
                            batch_size=bsz_c,
                            epoch=ep,
                            n_epochs=n_epochs,
                            step=trainer.step_count,
                            tag="val_r10",
                        )
                        ep_record["val_metrics"] = val_m
                        val_eval_history.append(val_m)
                        if is_healthy and sel_score > best_sel_score and args.train_shards:
                            best_sel_score = sel_score
                            best_r10_epoch = ep + 1
                            best_r10_step = trainer.step_count
                            best_r10_metrics = dict(val_m)
                            best_r10_ckpt_path = _save_phase2_checkpoint(
                                Path(args.output_dir) / "phase2_hydralora_best_r10.pt",
                                trainer=trainer,
                                cfg=cfg,
                                epoch=ep,
                                last_metrics=last_metrics,
                                val_metrics=best_r10_metrics,
                            )

                    epoch_history.append(ep_record)

                    # Fast saturation abort guard after epoch 1 (ep >= 1)
                    check_sat = float(val_m["dp_sat_frac"]) if val_m is not None else train_dp_stats["sat_frac"]
                    if ep >= 1 and float(args.abort_sat_frac) > 0.0 and check_sat > float(args.abort_sat_frac):
                        aborted_saturation = True
                        print(
                            f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/ABORT] "
                            f"sat_frac={100.0 * check_sat:.2f}% exceeded abort_sat_frac={100.0 * float(args.abort_sat_frac):.2f}% "
                            f"at epoch {ep + 1}; stopping early!",
                            flush=True,
                        )
                        break

            if args.train_shards:
                out_dir = Path(args.output_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = _save_phase2_checkpoint(
                    out_dir / "phase2_hydralora_final.pt",
                    trainer=trainer,
                    cfg=cfg,
                    epoch=max(0, last_ep_done),
                    last_metrics=last_metrics,
                    val_metrics=epoch_history[-1].get("val_metrics") if epoch_history else None,
                )
                (out_dir / "phase2_summary.json").write_text(
                    json.dumps(
                        {
                            "step": trainer.step_count,
                            "nonfinite_grad_skips": trainer.nonfinite_grad_skips,
                            "config_sha256": cfg.config_sha256(),
                            "wrapper_metadata": trainer.wrapper.wrapper_metadata(),
                            "nuis_storage": nuis_storage,
                            "anchor_mode": anchor_mode,
                            "sopa_bounded_score_mode": sopa_bounded_score_mode,
                            "eval_every_steps": eval_every_steps,
                            "step0_diagnostics": step0_diagnostics,
                            "base_r10_metrics": base_r10_metrics,
                            "best_r10_epoch": best_r10_epoch,
                            "best_r10_step": best_r10_step,
                            "best_r10_metrics": best_r10_metrics,
                            "best_r10_checkpoint": best_r10_ckpt_path,
                            "final_checkpoint": ckpt_path,
                            "aborted_saturation": aborted_saturation,
                            "last_metrics": last_metrics,
                            "epoch_history": epoch_history,
                            "val_eval_history": val_eval_history,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

        n_trainable = sum(p.numel() for p in trainer.wrapper.parameters() if p.requires_grad)
        n_frozen = sum(p.numel() for p in trainer.wrapper.parameters() if not p.requires_grad)
        return {
            "status": "aborted_saturation" if aborted_saturation else ("completed_smoke" if args.smoke_test_only else "completed"),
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
            "delta_clip": delta_clip,
            "feature_mode": feature_mode,
            "nuis_storage": nuis_storage,
            "anchor_mode": anchor_mode,
            "sopa_bounded_score_mode": sopa_bounded_score_mode,
            "eval_every_steps": eval_every_steps,
            "lr": lr,
            "grad_clip_norm": grad_clip_norm,
            "aborted_saturation": aborted_saturation,
            "step0_diagnostics": step0_diagnostics,
            "base_r10_metrics": base_r10_metrics,
            "best_r10_epoch": best_r10_epoch,
            "best_r10_step": best_r10_step,
            "best_r10_metrics": best_r10_metrics,
            "best_r10_checkpoint": best_r10_ckpt_path,
            "val_eval_count": len(val_eval_history),
            "last_metrics": last_metrics,
            "checkpoint": ckpt_path,
            "yaml_keys": sorted(raw_yaml.keys()),
        }


if __name__ == "__main__":
    main()
