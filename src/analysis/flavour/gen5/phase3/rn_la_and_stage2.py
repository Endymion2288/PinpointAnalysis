r"""Pinpoint-Gen5 Stage 334 (Phase 3): Exact Theorem 3.1 Radon-Nikodym Logit Adjustment (`RN-LA`),
Bayes-Calibrated `LCAG` (`C4`), 3-Stratum Stage-2 `StratumRoutedNPHeadV3` (`C3`), Symmetric Sparse
Empirical-Bayes PV Pull Calibration (`C3`), and Zero-Disk `200k` In-Memory Subsetting (`C7`).

Strictly enforces ALL 7 audited Stage 334 Engineering Corrections (`C1–C7`):
  - **C1**: Target density for `ht_weight` & `RN-LA` is exact `Dev-Train` MC-flux (`u_c(x) = pi_c(x)`,
    `w_HT = 1 / pi_i`, `sum(ht_weight) == 2,547,939.0`, `rel_err < 1e-4`).
  - **C2**: Observable per-regime (`reg in {2, 3}`) background cutoffs make `rn_log_u7 (N, 7)` 100%
    pure-observable (`Gate-A == 0.0`): `[3,4,5]` share `ln(pi_tau_r)`, `[0,1,2,6]` share `ln(pi_bg_rb)`.
    `rn_log_u7` is NEVER passed at inference!
  - **C3**: `StratumRoutedNPHeadV3` uses 3 well-populated observable heads (`Front30`, `Scint+Interm`,
    `InBore`) to avoid `Interm150` (`N=2,088`) overfitting; `SymmetricSparseSafeEBPVPullCalibrator`
    clamps sparse-stratum (`n_screen < 500`) multipliers symmetrically inside `[0.94, 1.06] * raw_q68`.
  - **C4**: `extract_lcag_genealogy_stats_v3(...)` applies `lcag_logits + 0.35 * log_pi` BEFORE
    `F.softmax`, eliminating `33x` false `same_weak_parent` activations and returning compact `24d`
    pure-observable genealogy + 1-prong isolated high-IP weak-track stats.
  - **C7**: `build_200k_inmemory_subset_indices_and_weights(...)` deterministically subsamples
    `train400k_ht_csr.npz` in memory (`0.0 GB` extra EOS disk) with exact rescaled `ht_weight`
    (`sum == 2,547,939.0`, `rel_err < 1e-4`) and exact observable `rn_log_u7`.

Strict Blinding (`Gen5SealAuditGuard`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY (`train80k_ht_csr.npz`,
  `train400k_ht_csr.npz`, `dev_screen_csr.npz`, `dev_val_csr.npz`). ZERO reads/touches of
  `Dev-Holdout (r == 15)`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`,
  or `v6_clean_v3`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.fast_csr_loader import FastCSRShard, open_fast_csr_shard
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.losses_and_health import (
    PerBranchEMAGradCapper,
    canonical_tau_log_odds,
    marginal_four_from_seven_fp32,
    menon_logit_adjusted_ce,
    symmetric_focus_process_ratio_loss,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.nsbi_atlas import NSBISystematicsConfig
from analysis.flavour.gen5.phase1_multimodal_3d import (
    EmpiricalBayesPVPullCalibrator,
    _amp_dtype_for_device,
    compute_within_class_bal_ht_weights,
    evaluate_rung_full_scorecard,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    Phase2CSRLoader,
    Phase2ModelInterface,
    STANDARD_HEAD_SUBSTRINGS,
    attach_nsbi_pred_obs,
    compare_phase2_models_paired,
    extract_phase2_headline,
    extract_phase2_meta,
    infer_phase2_model,
)
from analysis.flavour.gen5.run_phase1_e1_ladder import (
    _precompute_shard_aux_features,
    _precompute_shard_pv_anchors,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    assert_unsealed_mc8588_path,
)
from analysis.flavour.gen5.tail_dro_inferno import (
    RUKLDROConfig,
    SpectralNormNPHead,
    finetune_frozen_tail_head,
)


# ---------------------------------------------------------------------------
# Canonical Phase 3 Constants & Paths
# ---------------------------------------------------------------------------

PHASE3_RESULTS_ROOT: Path = GEN5_RESULTS_ROOT / "phase3"
PHASE3_RUNS_DIR: Path = PHASE3_RESULTS_ROOT / "runs"
PHASE3_CKPT_DIR: Path = PHASE3_RESULTS_ROOT / "checkpoints"
PHASE3_FIGURES_DIR: Path = PHASE3_RESULTS_ROOT / "figures"
PHASE3_SCORECARD_JSON: Path = PHASE3_RESULTS_ROOT / "phase3_e4_scaling_scorecard.json"

TRAIN400K_CSR_PATH: Path = GEN5_CACHE_ROOT / "train400k_ht_csr.npz"
TRAIN400K_MANIFEST_PATH: Path = GEN5_CACHE_ROOT / "train400k_ht_manifest.json"
PASS1_SCORES_PATH: Path = GEN5_CACHE_ROOT / "pass1_dev_train_scores.parquet"

DEV_TRAIN_POPULATION_TOTAL: int = 2_547_939
PHASE3_RUNGS: tuple[str, ...] = ("E4-0", "E4-A", "E4-B", "E4-C", "E4-D", "E4-E", "E4-F")
PHASE3_WEIGHT_MODES: tuple[str, ...] = ("rn_la", "scalar_ht", "naive_unweighted", "phase2_bal_ht")

# Correction C4: Bayes-calibrated LCAG defaults & 24d genealogy summary vector
LCAG_BAYES_PRIOR_PROBS: tuple[float, ...] = (0.78, 0.14, 0.015, 0.015, 0.05)
LCAG_BAYES_TAU_MENON: float = 0.35
PHASE3_LCAG_STATS_DIM: int = 24
PHASE3_SALLY_DIM: int = 3

# Stage-2 StratumRoutedNPHeadV3 feature dimensions:
# Front30: [z_fuse(256), z_si(256), logits7(7), f30_logits7(7), charm_logit(1), lcag_stats(24), sally(3), o_route(8)] = 562
PHASE3_F30_TAIL_DIM: int = PHASE2_Z_DIM + PHASE2_Z_DIM + 7 + 7 + 1 + PHASE3_LCAG_STATS_DIM + PHASE3_SALLY_DIM + PHASE2_ROUTE_DIM
# ScintOnly+Interm150 & InBore: [z_fuse(256), logits7(7), charm_logit(1), sally(3), o_route(8)] = 275
PHASE3_SCINT_TAIL_DIM: int = PHASE2_Z_DIM + 7 + 1 + PHASE3_SALLY_DIM + PHASE2_ROUTE_DIM
PHASE3_INBORE_TAIL_DIM: int = PHASE2_Z_DIM + 7 + 1 + PHASE3_SALLY_DIM + PHASE2_ROUTE_DIM

# Class indices in `label_7`: [0:eCC, 1:mu-, 2:mu+, 3:tau_e, 4:tau_mu, 5:tau_had, 6:NC]
LABEL7_TAU_INDICES: tuple[int, ...] = (3, 4, 5)
LABEL7_BG_INDICES: tuple[int, ...] = (0, 1, 2, 6)

PHASE3_HEAD_SUBSTRINGS: tuple[str, ...] = STANDARD_HEAD_SUBSTRINGS + (
    "f30_trk_cls_head.",
    "f30_rawpet_cls_head.",
    "plane_z_refiner.",
    "stratum_tail_head_v3.",
)


# ---------------------------------------------------------------------------
# 1. Exact Theorem 3.1 Radon-Nikodym Logit Adjustment (`C1`, `C2`)
# ---------------------------------------------------------------------------


def compute_rn_log_u7_from_strata(
    regime_obs_id: np.ndarray,
    bg_bin_id: np.ndarray,
    *,
    pi_tau_by_reg: Mapping[int, float],
    pi_bg_by_reg_bin: Mapping[tuple[int, int], float],
) -> np.ndarray:
    """Compute exact pure-observable counterfactual `rn_log_u7 (N, 7)` (`C1`, `C2`).

    For every event `i`:
      - `regime_obs_id in {0, 1}` (`Front30_obs`, `Interm150_obs`): `rn_log_u7[i, :] = 0.0`
        since `pi_tau == pi_bg == 1.0`.
      - `regime_obs_id in {2, 3}` (`ScintOnly_obs`, `InBore-Muon_obs`):
          * `c in {3, 4, 5}` (`tau_e, tau_mu, tau_had`): `ln(pi_tau_by_reg[reg])`
          * `c in {0, 1, 2, 6}` (`eCC, mu-, mu+, NC`): `ln(pi_bg_by_reg_bin[(reg, bg_bin)])`

    Strictly a deterministic function of pure observables `(regime_obs_id, bg_bin_id)`
    computed identically on BOTH signal and background events (`Gate-A == 0.0`)!
    """
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
    bbin = np.asarray(bg_bin_id, dtype=np.int64).reshape(-1)
    if reg.shape != bbin.shape:
        raise ValueError(f"regime_obs_id shape {reg.shape} != bg_bin_id shape {bbin.shape}")
    out = np.zeros((reg.size, 7), dtype=np.float32)

    for r in (2, 3):
        mr = reg == r
        if not np.any(mr):
            continue
        pi_t = float(pi_tau_by_reg[r])
        if pi_t <= 0.0:
            raise ValueError(f"pi_tau_by_reg[{r}] must be > 0, got {pi_t}")
        log_pi_t = math.log(pi_t)
        for c_t in LABEL7_TAU_INDICES:
            out[mr, c_t] = log_pi_t
        for b_id in (0, 1, 2):
            mrb = mr & (bbin == b_id)
            if not np.any(mrb):
                continue
            key = (r, b_id)
            if key not in pi_bg_by_reg_bin:
                raise KeyError(f"Missing pi_bg_by_reg_bin entry for {key}")
            pi_b = float(pi_bg_by_reg_bin[key])
            if pi_b <= 0.0:
                raise ValueError(f"pi_bg_by_reg_bin[{key}] must be > 0, got {pi_b}")
            log_pi_b = math.log(pi_b)
            for c_b in LABEL7_BG_INDICES:
                out[mrb, c_b] = log_pi_b
    return out


def compute_phase3_primary_losses(
    out: Mapping[str, torch.Tensor],
    batch: Mapping[str, torch.Tensor],
    *,
    weight_mode: str = "rn_la",
    ratio_loss_weight: float = 0.15,
    charm_loss_weight: float = 0.18,
    f30_aux_weight: float = 0.40,
    stream_aux_weight: float = 0.15,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Stage-1 primary losses under one of the 4 audited Phase 3 weighting modes (`C1`, `C2`).

    Modes:
      - `"rn_la"` (Theorem 3.1): Unit sample weights `1.0`! Adds pure-observable `rn_log_u7` to
        `logits7` for 7-class CE + `0.5 * marginal_7_to_4_ce`, adds `delta_tau_bg = rn_log_u7[:, 3]
        - rn_log_u7[:, 0]` to `proc5_logits` for unweighted `symmetric_focus_process_ratio_loss`,
        and computes background-masked (`y4 != 2`) unit-weight `charm_logit` BCE (`pos_weight=3.0`).
      - `"scalar_ht"` (`E4-C` control): Batch-mean-normalized `ht_weight`, zero `rn_log_u7` shift.
      - `"naive_unweighted"` (`E4-D` negative control): Unit sample weights `1.0`, zero `rn_log_u7` shift.
      - `"phase2_bal_ht"` (`E4-A` on `Train80k`): Phase-2 within-class balanced HT weights, zero shift.
    """
    mode = str(weight_mode).strip().lower()
    if mode not in PHASE3_WEIGHT_MODES:
        raise ValueError(f"Unknown weight_mode {weight_mode!r}; expected one of {PHASE3_WEIGHT_MODES}")

    logits7 = out["logits7"].float()
    dev = logits7.device
    y4 = batch["label_4"].long().to(dev)
    y7 = batch["label_7"].long().to(dev) if "label_7" in batch else y4
    bg_pid = (
        batch["bg_proc_id"].long().to(dev)
        if "bg_proc_id" in batch
        else torch.where(y4 == 3, 4, y4.clamp(0, 3))
    )
    pid6 = torch.where(y4 == 2, 0, (bg_pid + 1).clamp(1, 5))
    ch = batch["charm_flag"].float().to(dev) if "charm_flag" in batch else torch.zeros_like(y4, dtype=torch.float32)
    has_f30 = (
        batch["has_front30_obs"].bool().to(dev)
        if "has_front30_obs" in batch
        else (batch["o_route"].to(dev)[:, 0] > 0.5)
    )

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if mode == "rn_la":
            if "rn_log_u7" in batch:
                rn_log_u7 = batch["rn_log_u7"].float().to(dev)
            else:
                rn_log_u7 = torch.zeros_like(logits7)
            logits7_train = logits7 + rn_log_u7
            l_ce = menon_logit_adjusted_ce(
                logits7_train,
                y7,
                marginal_7_to_4=(logits7_train.shape[-1] == 7),
                label_4=y4,
                tau_adjust=0.0,
                sample_weight=None,
            )
            delta_tau_bg = rn_log_u7[:, 3] - rn_log_u7[:, 0]  # ln(pi_tau(x) / pi_bg(x))
            proc5_train = out["proc5_logits"].float() + delta_tau_bg[:, None]
            focus_w = torch.sigmoid(out["s_tau"].detach().float()).unsqueeze(-1).expand(-1, 5) + 0.15
            l_ratio, _ = symmetric_focus_process_ratio_loss(
                proc5_train,
                pid6,
                sample_weight=None,
                focus_weights_5=focus_w,
            )
            # C1/C2: All backgrounds at x share identical pi_bg(x), AND Front30_obs has pi_tau == pi_bg == 1.0,
            # so masking to `has_f30 | (y4 != 2)` gives exact zero-bias supervision while sharpening Front30 tau vs charm!
            charm_m = has_f30 | (y4 != 2)
            if charm_m.any():
                l_charm = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float()[charm_m],
                    ch[charm_m],
                    pos_weight=torch.tensor(3.0, device=dev),
                )
            else:
                l_charm = out["charm_logit"].float().sum() * 0.0
        else:
            if mode == "scalar_ht":
                w = batch["ht_weight"].float().to(dev).clamp_min(1e-6) if "ht_weight" in batch else torch.ones_like(y4, dtype=torch.float32)
                w_norm: torch.Tensor | None = w / w.mean().clamp_min(1e-6)
            elif mode == "phase2_bal_ht":
                w_key = "bal_ht_weight" if "bal_ht_weight" in batch else "ht_weight"
                w = batch[w_key].float().to(dev).clamp_min(1e-6) if w_key in batch else torch.ones_like(y4, dtype=torch.float32)
                w_norm = w / w.mean().clamp_min(1e-6)
            else:  # naive_unweighted
                w_norm = None

            l_ce = menon_logit_adjusted_ce(
                logits7,
                y7,
                marginal_7_to_4=(logits7.shape[-1] == 7),
                label_4=y4,
                tau_adjust=0.0,
                sample_weight=w_norm,
            )
            focus_w = torch.sigmoid(out["s_tau"].detach().float()).unsqueeze(-1).expand(-1, 5) + 0.15
            l_ratio, _ = symmetric_focus_process_ratio_loss(
                out["proc5_logits"].float(),
                pid6,
                sample_weight=w_norm,
                focus_weights_5=focus_w,
            )
            if w_norm is not None:
                bce_ev = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float(),
                    ch,
                    pos_weight=torch.tensor(3.0, device=dev),
                    reduction="none",
                )
                l_charm = (bce_ev * w_norm).sum() / w_norm.sum().clamp_min(1e-6)
            else:
                l_charm = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float(),
                    ch,
                    pos_weight=torch.tensor(3.0, device=dev),
                )

        l_total = l_ce + float(ratio_loss_weight) * l_ratio + float(charm_loss_weight) * l_charm
        stats = {
            "l_ce": float(l_ce.detach().item()),
            "l_ratio": float(l_ratio.detach().item()),
            "l_charm": float(l_charm.detach().item()),
        }

        # Unweighted Front30_obs representation CE inside l_primary (pi_i == 1.0 identically on Front30_obs!)
        if f30_aux_weight > 0.0 and "f30_logits7" in out and has_f30.any():
            f30_lg = out["f30_logits7"].float()[has_f30]
            if f30_lg.requires_grad:
                l_f30 = menon_logit_adjusted_ce(
                    f30_lg,
                    y7[has_f30],
                    marginal_7_to_4=(f30_lg.shape[-1] == 7),
                    label_4=y4[has_f30],
                    tau_adjust=0.0,
                )
                l_total = l_total + float(f30_aux_weight) * l_f30
                stats["l_f30"] = float(l_f30.detach().item())

        # Optional dual-stream silicon auxiliary CE heads (`f30_trk_logits7`, `f30_rawpet_logits7`)
        if stream_aux_weight > 0.0 and has_f30.any():
            for skey in ("f30_trk_logits7", "f30_rawpet_logits7"):
                if skey in out:
                    slg = out[skey].float()[has_f30]
                    if slg.requires_grad:
                        l_s = menon_logit_adjusted_ce(
                            slg,
                            y7[has_f30],
                            marginal_7_to_4=(slg.shape[-1] == 7),
                            label_4=y4[has_f30],
                            tau_adjust=0.0,
                        )
                        l_total = l_total + float(stream_aux_weight) * l_s
                        stats[f"l_{skey}"] = float(l_s.detach().item())

        return l_total, stats


# ---------------------------------------------------------------------------
# 2. Correction C4: Bayes-Calibrated `LCAG` & `24d` Genealogy Summary
# ---------------------------------------------------------------------------


def extract_lcag_genealogy_stats_v3(
    *,
    trk_mask: torch.Tensor,
    w_real: torch.Tensor,
    w_hf: torch.Tensor,
    p_conv: torch.Tensor,
    ip_sig: torch.Tensor,
    p_eff_gev: torch.Tensor,
    trk_kin: torch.Tensor | None = None,
    lcag_logits: torch.Tensor | None = None,
    lcag_probs: torch.Tensor | None = None,
    recoil_pt_xy_gev: torch.Tensor | None = None,
    v_pv_mm: torch.Tensor | None = None,
    v_sv_mm: torch.Tensor | None = None,
    tau_menon: float = LCAG_BAYES_TAU_MENON,
    prior_probs: Sequence[float] = LCAG_BAYES_PRIOR_PROBS,
    return_calibrated_probs: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Compute Bayes-calibrated `24d` pure-observable LCAG + 1-prong isolated high-IP summary (`C4`).

    When `lcag_logits (B, K, K, 5)` is provided, applies exact `C4` Bayes prior calibration:
        `lcag_probs = F.softmax(lcag_logits.float() + tau_menon * log_pi, dim=-1)`
    with `tau_menon = 0.35`, eliminating `33x` false `same_weak_parent` activations before
    aggregating event-level genealogy invariants! Uses smooth `sqrt(x^2 + y^2 + eps)` norms
    everywhere (zero `torch.hypot` / `linalg.norm` backward NaN risk). Strictly `Gate-A == 0.0`
    and single-event i.i.d. (`<= 1e-6`).
    """
    dev = trk_mask.device
    bsz, k = trk_mask.shape
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        mf = trk_mask.float()
        wr = w_real.float().clamp(0.0, 1.0) * mf
        whf = w_hf.float().clamp(0.0, 1.0) * mf
        pcv = p_conv.float().clamp(0.0, 1.0) * mf
        ip = ip_sig.float().clamp(0.0, 40.0) * mf
        peff = p_eff_gev.float().clamp(0.0, 250.0) * mf
        non_conv = (1.0 - pcv).clamp(0.0, 1.0)

        ip_high = torch.sigmoid((ip - 2.5) * 1.2)
        weak_node_score = wr * non_conv * (0.5 * whf + 0.5 * ip_high)
        n_real = wr.sum(dim=1)
        n_conv = (wr * pcv).sum(dim=1)
        n_high_ip = (wr * non_conv * (ip >= 2.5).float()).sum(dim=1)
        n_pv_real = (wr * non_conv * (ip < 2.0).float()).sum(dim=1)
        sum_whf = (wr * non_conv * whf).sum(dim=1)
        max_whf = (wr * non_conv * whf).amax(dim=1)

        ip_real = ip * (wr >= 0.35).float() * non_conv
        if k >= 2:
            top2_ip, top2_idx = torch.topk(ip_real, k=2, dim=1)
            max_ip = top2_ip[:, 0]
            second_ip = top2_ip[:, 1]
            lead_idx = top2_idx[:, 0]
        else:
            max_ip = ip_real[:, 0]
            second_ip = torch.zeros_like(max_ip)
            lead_idx = torch.zeros(bsz, dtype=torch.long, device=dev)

        max_weak_node = weak_node_score.amax(dim=1)
        lead_weak_idx = weak_node_score.argmax(dim=1)
        lead_p = torch.gather(peff, 1, lead_weak_idx[:, None]).squeeze(1)

        if trk_kin is not None and recoil_pt_xy_gev is not None:
            tx = trk_kin[..., 3].float()
            ty = trk_kin[..., 4].float()
            t_mag = torch.sqrt(tx * tx + ty * ty + 1e-10)
            rx = recoil_pt_xy_gev[:, 0].float()
            ry = recoil_pt_xy_gev[:, 1].float()
            r_mag = torch.sqrt(rx * rx + ry * ry + 1e-8)
            has_r = (r_mag > 0.15).float()
            cos_trk_rec = ((tx * rx[:, None] + ty * ry[:, None]) / (t_mag * r_mag[:, None])).clamp(-1.0, 1.0)
            cos_trk_rec = cos_trk_rec * mf * has_r[:, None]
            sin_trk_rec = ((tx * ry[:, None] - ty * rx[:, None]).abs() / (t_mag * r_mag[:, None])).clamp(0.0, 1.0)
            sin_trk_rec = sin_trk_rec * mf * has_r[:, None]
            cos_lead_ip = torch.gather(cos_trk_rec, 1, lead_idx[:, None]).squeeze(1)
            cos_lead_weak = torch.gather(cos_trk_rec, 1, lead_weak_idx[:, None]).squeeze(1)
            sin_lead_weak = torch.gather(sin_trk_rec, 1, lead_weak_idx[:, None]).squeeze(1)
            w_rec = weak_node_score + 1e-6
            cos_mean_weak = (cos_trk_rec * weak_node_score).sum(dim=1) / w_rec.sum(dim=1)
            iso_1prong = (weak_node_score * (-cos_trk_rec).clamp_min(0.0)).amax(dim=1)
            lead_pt_rel_rec = torch.log1p((lead_p * sin_lead_weak).clamp(0.0, 100.0)) / 3.0
        else:
            cos_lead_ip = torch.zeros(bsz, dtype=torch.float32, device=dev)
            cos_lead_weak = torch.zeros(bsz, dtype=torch.float32, device=dev)
            cos_mean_weak = torch.zeros(bsz, dtype=torch.float32, device=dev)
            iso_1prong = max_weak_node * 0.5
            lead_pt_rel_rec = torch.zeros(bsz, dtype=torch.float32, device=dev)

        # C4: Bayes-calibrated softmax on raw Menon-trained lcag_logits
        cal_probs: torch.Tensor | None = None
        if lcag_logits is not None:
            pi = torch.as_tensor(prior_probs, dtype=torch.float32, device=dev).clamp_min(1e-4)
            pi = pi / pi.sum()
            log_pi = torch.log(pi)
            logits_cal = lcag_logits.float() + float(tau_menon) * log_pi[None, None, None, :]
            cal_probs = F.softmax(logits_cal, dim=-1)
        elif lcag_probs is not None:
            cal_probs = lcag_probs.float()

        if cal_probs is not None:
            pair_m = trk_mask[:, :, None] & trk_mask[:, None, :]
            eye = torch.eye(k, dtype=torch.bool, device=dev)[None, :, :]
            off_m = (pair_m & (~eye)).float()
            denom = off_m.sum(dim=(1, 2)).clamp_min(1.0)
            p_lp = cal_probs * off_m.unsqueeze(-1)
            cal_probs = p_lp

            p_pv = p_lp[..., 1]
            p_weak = p_lp[..., 2]
            p_pd = p_lp[..., 3]
            p_cv = p_lp[..., 4]

            sum_pv_pairs = p_pv.sum(dim=(1, 2)) / denom
            max_weak_pair = p_weak.amax(dim=(1, 2))
            sum_weak_pairs = torch.log1p(p_weak.sum(dim=(1, 2))) / 3.0
            max_pd_pair = p_pd.amax(dim=(1, 2))
            mean_conv_pair = p_cv.sum(dim=(1, 2)) / denom

            deg_pv = p_pv.sum(dim=-1)
            deg_weak = p_weak.sum(dim=-1)
            deg_pd = p_pd.sum(dim=-1)
            max_weak_deg = torch.log1p(deg_weak.amax(dim=1)) / 2.5
            weak_i = (deg_weak + 0.5 * deg_pd + weak_node_score) * mf
            iso_weak_sum = torch.log1p((weak_i / (1.0 + deg_pv)).sum(dim=1)) / 3.0
            n_weak_trks = (torch.sigmoid(3.0 * (weak_i - 0.5)) * mf).sum(dim=1)
        else:
            sum_pv_pairs = torch.zeros(bsz, dtype=torch.float32, device=dev)
            max_weak_pair = torch.zeros(bsz, dtype=torch.float32, device=dev)
            sum_weak_pairs = torch.zeros(bsz, dtype=torch.float32, device=dev)
            max_pd_pair = torch.zeros(bsz, dtype=torch.float32, device=dev)
            mean_conv_pair = torch.zeros(bsz, dtype=torch.float32, device=dev)
            max_weak_deg = torch.zeros(bsz, dtype=torch.float32, device=dev)
            iso_weak_sum = torch.log1p(weak_node_score.sum(dim=1)) / 3.0
            n_weak_trks = (torch.sigmoid(3.0 * (weak_node_score - 0.45)) * mf).sum(dim=1)

        is_1p = torch.exp(-0.5 * ((n_weak_trks - 1.0) / 0.6) ** 2)
        is_2p = torch.exp(-0.5 * ((n_weak_trks - 2.0) / 0.6) ** 2)
        is_3p = torch.exp(-0.5 * ((n_weak_trks - 3.0) / 0.8) ** 2)
        odd_prong_proxy = is_1p + is_3p
        even_prong_proxy = is_2p

        if v_pv_mm is not None and v_sv_mm is not None:
            dv = v_sv_mm.float() - v_pv_mm.float()
            dv_norm = torch.sqrt((dv * dv).sum(dim=-1) + 1e-6)
            flight_3d = torch.log1p(dv_norm.clamp(0.0, 200.0)) / 5.0
            signed_sv_dz = torch.tanh(dv[:, 2] / 15.0)
        else:
            flight_3d = torch.zeros(bsz, dtype=torch.float32, device=dev)
            signed_sv_dz = torch.zeros(bsz, dtype=torch.float32, device=dev)

        lead_p_norm = torch.log1p(lead_p) / 5.0

        stats = torch.stack(
            [
                # 16 canonical features (aligned with Phase 2 slots)
                torch.log1p(n_real) / 3.0,
                torch.log1p(n_conv) / 3.0,
                torch.log1p(n_high_ip) / 2.5,
                torch.log1p(sum_whf) / 2.5,
                max_whf,
                torch.log1p(max_ip) / 3.5,
                torch.log1p(second_ip) / 3.5,
                max_weak_node,
                iso_1prong,
                cos_lead_ip,
                cos_lead_weak,
                cos_mean_weak,
                sum_pv_pairs,
                max_weak_pair,
                sum_weak_pairs,
                0.5 * (max_pd_pair + flight_3d) + 0.1 * lead_p_norm,
                # 8 Phase-3 Bayes-LCAG & odd/even prong weak-decay features
                mean_conv_pair,
                max_weak_deg,
                iso_weak_sum,
                odd_prong_proxy,
                even_prong_proxy,
                lead_pt_rel_rec,
                signed_sv_dz,
                torch.log1p(n_pv_real) / 3.0,
            ],
            dim=-1,
        )  # (B, 24)
        stats = torch.nan_to_num(stats, nan=0.0, posinf=5.0, neginf=-5.0)
        if return_calibrated_probs:
            return stats, cal_probs
        return stats


# ---------------------------------------------------------------------------
# 3. Correction C3: Symmetric Sparse-Safe Empirical-Bayes PV Pull Calibrator
# ---------------------------------------------------------------------------


class SymmetricSparseSafeEBPVPullCalibrator(EmpiricalBayesPVPullCalibrator):
    """Symmetric sparse-stratum Empirical-Bayes Student-t(nu=3) PV scale calibrator (`C3`).

    Fixes the one-sided `EC-6 s43` `Interm150_obs` `z = 0.820` undershoot caused by an
    asymmetric `+5.63%` factor:
      - Keeps `min_mult = 0.05, max_mult = 5000.0` and anisotropic XY pooling guard.
      - For any sparse stratum (`0 < n_screen < sparse_n_threshold`, default `500`),
        clamps the EB multiplier symmetrically inside `[clamp_lo, clamp_hi] * raw_q68`
        (default `[0.94, 1.06] * raw_q68`), guaranteeing zero one-sided bias while keeping
        the variance reduction of Student-t(nu=3) IRLS-MLE + XY pooling!
    """

    def __init__(
        self,
        *,
        mle_prior_n: float = 300.0,
        xy_pool_prior_n: float = 400.0,
        min_mult: float = 0.05,
        max_mult: float = 5000.0,
        sparse_n_threshold: int = 500,
        clamp_lo: float = 0.94,
        clamp_hi: float = 1.06,
    ) -> None:
        super().__init__(
            mle_prior_n=mle_prior_n,
            xy_pool_prior_n=xy_pool_prior_n,
            min_mult=min_mult,
            max_mult=max_mult,
        )
        self.sparse_n_threshold = int(sparse_n_threshold)
        self.clamp_lo = float(clamp_lo)
        self.clamp_hi = float(clamp_hi)

    def fit(
        self,
        v_pred_mm: np.ndarray,
        base_scale_mm: np.ndarray,
        v_true_mm: np.ndarray,
        regime_obs_id: np.ndarray,
        vertex_valid: np.ndarray | None = None,
    ) -> np.ndarray:
        mult = super().fit(v_pred_mm, base_scale_mm, v_true_mm, regime_obs_id, vertex_valid=vertex_valid)
        for r in range(4):
            key = f"regime_{r}"
            info = self.fit_diagnostics_.get(key, {})
            n_r = int(info.get("n_screen", 0))
            if 0 < n_r < self.sparse_n_threshold and "raw_q68_mult_xyz" in info:
                raw_q = np.asarray(info["raw_q68_mult_xyz"], dtype=np.float64)
                lo = self.clamp_lo * raw_q
                hi = self.clamp_hi * raw_q
                clamped = np.clip(mult[r].astype(np.float64), lo, hi)
                mult[r] = np.clip(clamped, self.min_mult, self.max_mult)
                info["symmetric_sparse_clamp_applied"] = True
                info["symmetric_clamp_band"] = [self.clamp_lo, self.clamp_hi]
                info["eb_mult_xyz"] = [float(x) for x in mult[r]]
            else:
                info["symmetric_sparse_clamp_applied"] = False
        self.multipliers_ = mult.astype(np.float32)
        return self.multipliers_

    def apply_to_model(self, model: nn.Module) -> None:
        buf = getattr(model, "regime_scale_mult", None)
        if buf is None and hasattr(model, "net"):
            buf = getattr(model.net, "regime_scale_mult", None)
        if buf is None:
            raise AttributeError(f"Model {type(model).__name__} has no `regime_scale_mult` buffer")
        with torch.no_grad():
            buf.copy_(torch.as_tensor(self.multipliers_, dtype=torch.float32, device=buf.device))


# ---------------------------------------------------------------------------
# 4. Correction C3: 3-Stratum Stage-2 `StratumRoutedNPHeadV3`
# ---------------------------------------------------------------------------


def _pad_or_trim_2d(arr: np.ndarray, target_dim: int) -> np.ndarray:
    cur = arr.shape[1]
    if cur == target_dim:
        return arr
    if cur > target_dim:
        return arr[:, :target_dim]
    pad = np.zeros((arr.shape[0], target_dim - cur), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=-1)


def _pad_or_trim_torch(t: torch.Tensor, target_dim: int) -> torch.Tensor:
    cur = t.shape[-1]
    if cur == target_dim:
        return t
    if cur > target_dim:
        return t[..., :target_dim]
    return F.pad(t, (0, target_dim - cur))


class StratumRoutedNPHeadV3(nn.Module):
    """3-Stratum Stage-2 frozen-backbone `SpectralNormNPHead(L <= 2.0)` (`C3`).

    Routes strictly on deterministic pure-observable regime (`Gate-A == 0.0`, i.i.d. `<= 1e-6`):
      - `reg == 0` (`Front30_obs`): `head_front30` (`in_dim = 562` by default)
      - `reg in {1, 2}` (`Interm150_obs + ScintOnly_obs`): `head_scintonly` (`in_dim = 275`;
        avoids overfitting `Interm150` `N=2,088`, while `o_route` preserves `Interm150` identity!)
      - `reg == 3` (`InBore-Muon_obs`): `head_inbore` (`in_dim = 275`; preserves `tau_mu` & OS dimuon CR!)

    Drop-in compatible with BOTH `Phase2ModelInterface.finalize_phase2_outputs` (4-arg signature
    recovering `InBore` purely from `o_route = feat_non_f30[:, -8:]`) AND explicit 3-stratum
    `forward_v3(..., regime_obs_id=...)`. Safe for split-checkpoint save/load!
    """

    def __init__(
        self,
        *,
        f30_in_dim: int = PHASE3_F30_TAIL_DIM,
        scint_in_dim: int = PHASE3_SCINT_TAIL_DIM,
        inbore_in_dim: int = PHASE3_INBORE_TAIL_DIM,
        head_front30: SpectralNormNPHead | None = None,
        head_scintonly: SpectralNormNPHead | None = None,
        head_inbore: SpectralNormNPHead | None = None,
        use_f30_head: bool = True,
        use_scint_head: bool = True,
        use_inbore_head: bool = True,
    ) -> None:
        super().__init__()
        self.f30_in_dim = int(f30_in_dim)
        self.scint_in_dim = int(scint_in_dim)
        self.inbore_in_dim = int(inbore_in_dim)
        self.head_front30 = head_front30 or SpectralNormNPHead(self.f30_in_dim, hidden_dim=128, max_lipschitz=2.0)
        self.head_scintonly = head_scintonly or SpectralNormNPHead(self.scint_in_dim, hidden_dim=128, max_lipschitz=2.0)
        self.head_inbore = head_inbore or SpectralNormNPHead(self.inbore_in_dim, hidden_dim=128, max_lipschitz=2.0)
        self.register_buffer("use_f30_head", torch.tensor(bool(use_f30_head), dtype=torch.bool))
        self.register_buffer("use_scint_head", torch.tensor(bool(use_scint_head), dtype=torch.bool))
        self.register_buffer("use_inbore_head", torch.tensor(bool(use_inbore_head), dtype=torch.bool))

    def forward_v3(
        self,
        feat_f30: torch.Tensor,
        feat_non_f30: torch.Tensor,
        s_ref: torch.Tensor,
        regime_obs_id: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        s_ref_f = s_ref.detach().float()
        reg = regime_obs_id.long().clamp(0, 3)
        x_f30 = _pad_or_trim_torch(feat_f30.detach().float(), self.f30_in_dim)
        x_sc = _pad_or_trim_torch(feat_non_f30.detach().float(), self.scint_in_dim)
        x_ib = _pad_or_trim_torch(feat_non_f30.detach().float(), self.inbore_in_dim)

        s_f30 = self.head_front30(x_f30, s_ref=s_ref_f)["s_np"] if bool(self.use_f30_head.item()) else s_ref_f
        s_sc = self.head_scintonly(x_sc, s_ref=s_ref_f)["s_np"] if bool(self.use_scint_head.item()) else s_ref_f
        s_ib = self.head_inbore(x_ib, s_ref=s_ref_f)["s_np"] if bool(self.use_inbore_head.item()) else s_ref_f

        s_np = torch.where(reg == 0, s_f30, torch.where(reg == 3, s_ib, s_sc))
        return {
            "s_np": s_np,
            "s_np_f30": s_f30,
            "s_np_scintonly": s_sc,
            "s_np_inbore": s_ib,
        }

    def forward(
        self,
        feat_f30: torch.Tensor,
        feat_non_f30: torch.Tensor,
        s_ref: torch.Tensor,
        has_front30_obs: torch.Tensor,
        regime_obs_id: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if regime_obs_id is not None:
            return self.forward_v3(feat_f30, feat_non_f30, s_ref, regime_obs_id)
        # Drop-in compatibility with Phase2ModelInterface.finalize_phase2_outputs:
        # last 8 columns of feat_non_f30 are `o_route` where col 3 == has_inbore_muon_obs!
        is_f30 = has_front30_obs.bool()
        is_ib = (~is_f30) & (feat_non_f30.detach().float()[:, -PHASE2_ROUTE_DIM + 3] > 0.5)
        reg = torch.where(is_f30, 0, torch.where(is_ib, 3, 2)).long()
        return self.forward_v3(feat_f30, feat_non_f30, s_ref, reg)


class Phase3ModelInterface(Phase2ModelInterface):
    """Phase-3 extension of `Phase2ModelInterface` supporting `24d` `lcag_stats` + `3d` `sally_tangents`
    and explicit 3-stratum `StratumRoutedNPHeadV3` routing on `regime_obs_id`.
    """

    def __init__(self, *, scheme_id: str, z_dim: int = PHASE2_Z_DIM) -> None:
        super().__init__(scheme_id=scheme_id, z_dim=z_dim)

    def build_tail_features(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        o_route = batch["o_route"].float()
        z_fuse = out["z_fuse"].float()
        bsz = z_fuse.shape[0]
        dev = z_fuse.device
        z_si = out.get("z_si", torch.zeros_like(z_fuse)).float()
        logits7 = out["logits7"].float()
        f30_logits7 = out.get("f30_logits7", logits7).float()
        charm = out["charm_logit"].float().reshape(bsz, 1)
        raw_lcag = out.get(
            "lcag_stats",
            torch.zeros((bsz, PHASE3_LCAG_STATS_DIM), dtype=torch.float32, device=dev),
        ).float()
        lcag_24 = _pad_or_trim_torch(raw_lcag, PHASE3_LCAG_STATS_DIM)
        raw_sally = out.get(
            "sally_tangents",
            torch.zeros((bsz, PHASE3_SALLY_DIM), dtype=torch.float32, device=dev),
        ).float()
        sally_3 = _pad_or_trim_torch(raw_sally, PHASE3_SALLY_DIM)
        feat_f30 = torch.cat([z_fuse, z_si, logits7, f30_logits7, charm, lcag_24, sally_3, o_route], dim=-1)
        feat_non_f30 = torch.cat([z_fuse, logits7, charm, sally_3, o_route], dim=-1)
        return feat_f30, feat_non_f30

    def finalize_phase2_outputs(
        self,
        out: dict[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        # Ensure lcag_stats is 24d before base finalize_phase2_outputs runs
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device
        if "lcag_stats" not in out:
            out["lcag_stats"] = torch.zeros((bsz, PHASE3_LCAG_STATS_DIM), dtype=torch.float32, device=dev)
        else:
            out["lcag_stats"] = _pad_or_trim_torch(out["lcag_stats"].float(), PHASE3_LCAG_STATS_DIM)
        if "sally_tangents" not in out:
            out["sally_tangents"] = torch.zeros((bsz, PHASE3_SALLY_DIM), dtype=torch.float32, device=dev)
        else:
            out["sally_tangents"] = _pad_or_trim_torch(out["sally_tangents"].float(), PHASE3_SALLY_DIM)

        # Call base finalizer (which handles logits7/probs4/s_tau/scale_pv_mm/v_sv_mm/etc.)
        out = super().finalize_phase2_outputs(out, batch)
        # Re-apply explicit regime_obs_id routing when StratumRoutedNPHeadV3 is attached
        if isinstance(self.stratum_tail_head, StratumRoutedNPHeadV3):
            feat_f30, feat_non = self.build_tail_features(out, batch)
            has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5)
            reg_id = (
                batch["regime_obs_id"].long().clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(has_f30, 0, torch.where(o_route[:, 3] > 0.5, 3, 2)).long()
            )
            out["s_np"] = self.stratum_tail_head.forward_v3(feat_f30, feat_non, out["s_tau"], reg_id)["s_np"]
        return out


def build_stratum_tail_features_v3_np(
    preds: Mapping[str, np.ndarray],
    *,
    include_sally: bool = True,
    lcag_dim: int = PHASE3_LCAG_STATS_DIM,
) -> tuple[np.ndarray, np.ndarray]:
    """Assemble exact `(feat_f30 [N, 562], feat_non_f30 [N, 275])` arrays for `StratumRoutedNPHeadV3`."""
    z_fuse = np.asarray(preds["z_fuse"], dtype=np.float32)
    n = z_fuse.shape[0]
    z_si = (
        np.asarray(preds["z_si"], dtype=np.float32)
        if "z_si" in preds
        else np.zeros((n, z_fuse.shape[1]), dtype=np.float32)
    )
    logits7 = np.asarray(preds["logits7"], dtype=np.float32)
    f30_logits7 = np.asarray(preds["f30_logits7"], dtype=np.float32) if "f30_logits7" in preds else logits7
    charm = np.asarray(preds["charm_logit"], dtype=np.float32).reshape(n, 1)
    lcag_raw = (
        np.asarray(preds["lcag_stats"], dtype=np.float32)
        if "lcag_stats" in preds
        else np.zeros((n, lcag_dim), dtype=np.float32)
    )
    lcag_pad = _pad_or_trim_2d(lcag_raw, lcag_dim)
    o_route = np.asarray(preds["o_route"], dtype=np.float32)

    if include_sally:
        sally_raw = (
            np.asarray(preds["sally_tangents"], dtype=np.float32)
            if "sally_tangents" in preds
            else np.zeros((n, PHASE3_SALLY_DIM), dtype=np.float32)
        )
        sally_pad = _pad_or_trim_2d(sally_raw, PHASE3_SALLY_DIM)
        feat_f30 = np.concatenate([z_fuse, z_si, logits7, f30_logits7, charm, lcag_pad, sally_pad, o_route], axis=-1)
        feat_non = np.concatenate([z_fuse, logits7, charm, sally_pad, o_route], axis=-1)
    else:
        feat_f30 = np.concatenate([z_fuse, z_si, logits7, f30_logits7, charm, lcag_pad, o_route], axis=-1)
        feat_non = np.concatenate([z_fuse, logits7, charm, o_route], axis=-1)
    return feat_f30.astype(np.float32), feat_non.astype(np.float32)


def fit_stratum_routed_head_b_v3_on_train(
    model: Phase2ModelInterface,
    train_preds: Mapping[str, np.ndarray],
    *,
    label_4_train: np.ndarray,
    ht_weight_train: np.ndarray,
    bg_proc_id_train: np.ndarray,
    regime_obs_id_train: np.ndarray,
    device: torch.device,
    use_ht_weights: bool = True,
    dro_cfg: RUKLDROConfig | None = None,
    enable_inferno: bool = True,
    lambda_inferno: float = 0.08,
) -> tuple[StratumRoutedNPHeadV3, dict[str, Any]]:
    """Fit Stage-2 3-stratum `StratumRoutedNPHeadV3` (`C3`) on frozen embeddings and attach to `model`.

    Automatically matches `model`'s `build_tail_features` dimensionality (`562/275` for
    `Phase3ModelInterface` or `551/272` for plain `Phase2ModelInterface`) so checkpoints reload cleanly!
    """
    is_p3 = isinstance(model, Phase3ModelInterface)
    lcag_dim = PHASE3_LCAG_STATS_DIM if is_p3 else int(np.asarray(train_preds.get("lcag_stats", np.zeros((1, 16)))).shape[1])
    feat_f30, feat_non = build_stratum_tail_features_v3_np(
        train_preds,
        include_sally=is_p3,
        lcag_dim=lcag_dim,
    )
    s_tau = np.asarray(train_preds["s_tau"], dtype=np.float32).reshape(-1)
    y4 = np.asarray(label_4_train, dtype=np.int64).reshape(-1)
    w_ht = (
        np.asarray(ht_weight_train, dtype=np.float32).reshape(-1)
        if use_ht_weights
        else np.ones_like(s_tau, dtype=np.float32)
    )
    bg_p = np.asarray(bg_proc_id_train, dtype=np.int64).reshape(-1)
    pid6 = np.where(y4 == 2, 0, np.clip(bg_p + 1, 1, 5)).astype(np.int64)
    reg = np.asarray(regime_obs_id_train, dtype=np.int64).reshape(-1)

    base_cfg = dro_cfg or RUKLDROConfig(
        fpr_bands=(0.01, 0.001),
        band_alphas=(0.55, 0.45),
        band_lambdas=(1.50, 1.50),
        lambda_kl=1.50,
        lr=1.5e-3,
        epochs=12,
        batch_size=1024,
        seed=42,
    )

    def _fit_one(mask: np.ndarray, feats: np.ndarray, total_scale: float) -> tuple[SpectralNormNPHead | None, bool, dict[str, Any]]:
        n_ev = int(mask.sum())
        n_tau = int((y4[mask] == 2).sum())
        n_bg = int((y4[mask] != 2).sum())
        if n_ev < 32 or n_tau < 4 or n_bg < 16:
            return None, False, {"skipped": True, "n_events": n_ev, "n_tau": n_tau, "n_bg": n_bg}
        sub_pid = pid6[mask]
        sub_w = w_ht[mask].astype(np.float64)
        yw = np.zeros(n_ev, dtype=np.float32)
        target_y = (
            40.0 * total_scale,
            0.160 * 13300.0 * total_scale,
            0.010 * 13300.0 * total_scale,
            0.540 * 13300.0 * total_scale,
            0.040 * 13300.0 * total_scale,
            0.250 * 13300.0 * total_scale,
        )
        for c_id, ty in enumerate(target_y):
            mc = sub_pid == c_id
            if np.any(mc):
                wc = sub_w[mc]
                yw[mc] = (ty * wc / max(float(wc.sum()), 1e-12)).astype(np.float32)
        head, hist = finetune_frozen_tail_head(
            torch.as_tensor(feats[mask], dtype=torch.float32),
            torch.as_tensor(s_tau[mask], dtype=torch.float32),
            torch.as_tensor(y4[mask] == 2, dtype=torch.bool),
            weights_train=torch.as_tensor(w_ht[mask], dtype=torch.float32),
            proc_id_6_train=torch.as_tensor(sub_pid, dtype=torch.long),
            yield_weights_train=torch.as_tensor(yw, dtype=torch.float32),
            enable_inferno=enable_inferno,
            lambda_inferno=lambda_inferno,
            cfg=base_cfg,
            device=device,
        )
        return head, True, {"n_events": n_ev, "n_tau": n_tau, "n_bg": n_bg, "last_epoch": hist[-1] if hist else {}}

    h_f30, use_f30, info_f30 = _fit_one(reg == 0, feat_f30, total_scale=0.034)
    h_sc, use_sc, info_sc = _fit_one((reg == 1) | (reg == 2), feat_non, total_scale=0.758)
    h_ib, use_ib, info_ib = _fit_one(reg == 3, feat_non, total_scale=0.208)

    routed = StratumRoutedNPHeadV3(
        f30_in_dim=feat_f30.shape[1],
        scint_in_dim=feat_non.shape[1],
        inbore_in_dim=feat_non.shape[1],
        head_front30=h_f30,
        head_scintonly=h_sc,
        head_inbore=h_ib,
        use_f30_head=use_f30,
        use_scint_head=use_sc,
        use_inbore_head=use_ib,
    ).to(device)
    routed.eval()
    model.attach_stratum_tail_head(routed)
    return routed, {
        "front30": info_f30,
        "scintonly_plus_interm": info_sc,
        "inbore": info_ib,
        "use_ht_weights": bool(use_ht_weights),
    }


# ---------------------------------------------------------------------------
# 5. Correction C7: Deterministic Zero-Disk `200k` In-Memory Subsetter
# ---------------------------------------------------------------------------


def build_200k_inmemory_subset_indices_and_weights(
    meta: Mapping[str, Any],
    *,
    target_total: int = 200_000,
    seed: int = 2026334,
) -> dict[str, Any]:
    """Deterministically subsample `train400k_ht_csr.npz` -> `200k` in memory (`0.0 GB` EOS, `C7`).

    Retains `100%` of `Front30_obs` (`reg==0`) & `Interm150_obs` (`reg==1`), and subsamples
    non-silicon strata (`reg in {2, 3}`, split by `(reg, is_tau, bg_bin)`) by the exact common
    fraction `alpha_sub = (target_total - n_si) / n_nonsi` (`~0.358563` for `400k -> 200k`).

    Returns:
      - `indices`: sorted `int64` indices into the `400k` shard (`len == target_total`)
      - `ht_weight`: exact rescaled `float32` HT weights (`sum == sum(meta['ht_weight'])`, `rel_err < 1e-6`)
      - `rn_log_u7`: exact rescaled pure-observable `float32 (M, 7)` log-sampling-multiplier shift
      - `manifest`: exact per-stratum counts, `alpha_sub`, and HT closure diagnostics.
    """
    reg = np.asarray(meta["regime_obs_id"][:], dtype=np.int64).reshape(-1)
    y4 = np.asarray(meta["label_4"][:], dtype=np.int64).reshape(-1)
    w_in = np.asarray(meta["ht_weight"][:], dtype=np.float64).reshape(-1)
    n_in = reg.size
    if target_total >= n_in:
        rn_in = (
            np.asarray(meta["rn_log_u7"][:], dtype=np.float32)
            if "rn_log_u7" in meta
            else np.zeros((n_in, 7), dtype=np.float32)
        )
        return {
            "indices": np.arange(n_in, dtype=np.int64),
            "ht_weight": w_in.astype(np.float32),
            "rn_log_u7": rn_in.copy(),
            "manifest": {
                "n_in": int(n_in),
                "n_out": int(n_in),
                "alpha_sub": 1.0,
                "ht_sum_in": float(w_in.sum()),
                "ht_sum_out": float(w_in.sum()),
                "ht_rel_err": 0.0,
            },
        }

    # Recover pure-observable bg_bin_id in {0: top5, 1: mid10, 2: bulk85} for reg in {2, 3}
    if "rn_log_u7" in meta:
        rn_in = np.asarray(meta["rn_log_u7"][:], dtype=np.float64)
        log_pi_bg_in = rn_in[:, 0]
    else:
        rn_in = np.zeros((n_in, 7), dtype=np.float64)
        # Fallback: infer bg_bin from ht_weight on background events
        log_pi_bg_in = -np.log(np.maximum(w_in, 1.0))

    if "bg_bin_id" in meta:
        bg_bin = np.asarray(meta["bg_bin_id"][:], dtype=np.int64).reshape(-1)
    else:
        # Deterministic quantization from pure-observable log_pi_bg_in (~0.0, ~-1.609, ~-3.777)
        bg_bin = np.where(log_pi_bg_in > -0.8, 0, np.where(log_pi_bg_in > -2.7, 1, 2)).astype(np.int64)

    si_mask = (reg == 0) | (reg == 1)
    idx_si = np.flatnonzero(si_mask)
    n_si = int(idx_si.size)
    n_nonsi = n_in - n_si
    if target_total <= n_si:
        raise ValueError(f"target_total ({target_total}) must exceed silicon count ({n_si})")

    rem_budget = int(target_total - n_si)
    alpha_sub = float(rem_budget) / float(max(n_nonsi, 1))

    # Build exact disjoint non-Si strata: (reg in {2,3}, is_tau in {0,1}, bg_bin in {0,1,2})
    # Note: for tau events (is_tau==1), we subsample per (reg, is_tau=1) so pi_tau depends ONLY on reg!
    strata_keys: list[tuple[int, int, int]] = []
    strata_idx: list[np.ndarray] = []
    for r in (2, 3):
        m_tau = (reg == r) & (y4 == 2)
        if np.any(m_tau):
            strata_keys.append((r, 1, -1))
            strata_idx.append(np.flatnonzero(m_tau))
        for b_id in (0, 1, 2):
            m_bg = (reg == r) & (y4 != 2) & (bg_bin == b_id)
            if np.any(m_bg):
                strata_keys.append((r, 0, b_id))
                strata_idx.append(np.flatnonzero(m_bg))

    # Exact largest-remainder integer allocation summing to rem_budget!
    exact_counts = np.array([len(ix) * alpha_sub for ix in strata_idx], dtype=np.float64)
    alloc = np.floor(exact_counts).astype(np.int64)
    # Guarantee at least 1 retained event per non-empty stratum
    for j, ix in enumerate(strata_idx):
        if len(ix) > 0 and alloc[j] == 0:
            alloc[j] = 1
    diff = rem_budget - int(alloc.sum())
    if diff > 0:
        frac = exact_counts - np.floor(exact_counts)
        order_add = np.argsort(-frac)
        for j in order_add[:diff]:
            if alloc[j] < len(strata_idx[j]):
                alloc[j] += 1
    elif diff < 0:
        frac = exact_counts - np.floor(exact_counts)
        order_sub = np.argsort(frac)
        need = -diff
        for j in order_sub:
            if need <= 0:
                break
            if alloc[j] > 1:
                alloc[j] -= 1
                need -= 1

    rng = np.random.default_rng(int(seed))
    chosen_parts: list[np.ndarray] = [idx_si]
    w_parts: list[np.ndarray] = [w_in[idx_si].copy()]

    # Track exact per-stratum subsampling ratios so rn_log_u7 stays 100% pure-observable & exact!
    tau_ratio_by_reg: dict[int, float] = {2: alpha_sub, 3: alpha_sub}
    bg_ratio_by_reg_bin: dict[tuple[int, int], float] = {}
    stratum_diag: dict[str, dict[str, Any]] = {
        "S1_S2_silicon": {"n_in": n_si, "n_out": n_si, "ratio": 1.0, "ht_sum_out": float(w_in[idx_si].sum())},
    }

    for (r, is_tau, b_id), ix, k_take in zip(strata_keys, strata_idx, alloc.tolist()):
        k_take = int(min(max(k_take, 1), len(ix)))
        sel = np.sort(rng.choice(ix, size=k_take, replace=False))
        ratio = float(k_take) / float(len(ix))
        chosen_parts.append(sel)
        w_parts.append(w_in[sel] / ratio)
        if is_tau == 1:
            tau_ratio_by_reg[r] = ratio
            sname = f"reg{r}_tau"
        else:
            bg_ratio_by_reg_bin[(r, b_id)] = ratio
            sname = f"reg{r}_bg_bin{b_id}"
        stratum_diag[sname] = {
            "n_in": int(len(ix)),
            "n_out": k_take,
            "ratio": ratio,
            "ht_sum_in": float(w_in[ix].sum()),
            "ht_sum_out": float((w_in[sel] / ratio).sum()),
        }

    idx_cat = np.concatenate(chosen_parts)
    w_cat = np.concatenate(w_parts)
    order_sort = np.argsort(idx_cat)
    idx_out = idx_cat[order_sort].astype(np.int64)
    w_out = w_cat[order_sort].astype(np.float32)

    # Recompute pure-observable rn_log_u7_out (strictly depends ONLY on (reg_out, bg_bin_out)!)
    reg_out = reg[idx_out]
    bbin_out = bg_bin[idx_out]
    rn_out = rn_in[idx_out].copy()
    for r in (2, 3):
        mr = reg_out == r
        if not np.any(mr):
            continue
        log_r_tau = math.log(max(tau_ratio_by_reg.get(r, alpha_sub), 1e-12))
        for c_t in LABEL7_TAU_INDICES:
            rn_out[mr, c_t] += log_r_tau
        for b_id in (0, 1, 2):
            mrb = mr & (bbin_out == b_id)
            if not np.any(mrb):
                continue
            log_r_bg = math.log(max(bg_ratio_by_reg_bin.get((r, b_id), alpha_sub), 1e-12))
            for c_b in LABEL7_BG_INDICES:
                rn_out[mrb, c_b] += log_r_bg

    ht_in_tot = float(w_in.sum())
    ht_out_tot = float(w_out.astype(np.float64).sum())
    rel_err = abs(ht_out_tot - ht_in_tot) / max(ht_in_tot, 1e-12)

    return {
        "indices": idx_out,
        "ht_weight": w_out,
        "rn_log_u7": rn_out.astype(np.float32),
        "manifest": {
            "seed": int(seed),
            "n_in": int(n_in),
            "n_out": int(idx_out.size),
            "alpha_sub": float(alpha_sub),
            "ht_sum_in": ht_in_tot,
            "ht_sum_out": ht_out_tot,
            "ht_rel_err": float(rel_err),
            "strata": stratum_diag,
        },
    }


# ---------------------------------------------------------------------------
# 6. Phase 3 Bounded-Prefetch CSR Loader & Shard Context
# ---------------------------------------------------------------------------


class Phase3CSRLoader(Phase2CSRLoader):
    """Phase-3 zero-truncation `deque(maxlen=2)` loader supporting `train400k_ht_csr.npz` & `200k` subset.

    Extends `Phase2CSRLoader` by optionally overriding `ht_weight` & `rn_log_u7` on any
    in-memory subset (`E4-B` `200k`, `0 GB` extra EOS disk!) and emitting `rn_log_u7` ONLY
    when `include_truth=True` (NEVER at inference -> `Gate-A == 0.0`!).
    """

    def __init__(
        self,
        shard: FastCSRShard,
        indices: np.ndarray,
        *,
        batch_size: int = 128,
        shuffle: bool = False,
        seed: int = 42,
        max_pix: int = 2048,
        max_bars: int = 4320,
        max_spec: int = 32,
        include_truth: bool = False,
        include_bar_csr: bool = False,
        bal_ht_weights: np.ndarray | None = None,
        override_ht_weights: np.ndarray | None = None,
        override_rn_log_u7: np.ndarray | None = None,
        v_anchor_mm: np.ndarray | None = None,
        has_si_obs: np.ndarray | None = None,
        spec_feat: np.ndarray | None = None,
        global_feat: np.ndarray | None = None,
        extra_sv_xyz: np.ndarray | None = None,
    ) -> None:
        super().__init__(
            shard,
            indices,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            max_pix=max_pix,
            max_bars=max_bars,
            max_spec=max_spec,
            include_truth=include_truth,
            include_bar_csr=include_bar_csr,
            bal_ht_weights=bal_ht_weights,
            v_anchor_mm=v_anchor_mm,
            has_si_obs=has_si_obs,
            spec_feat=spec_feat,
            global_feat=global_feat,
            extra_sv_xyz=extra_sv_xyz,
        )
        # Map global shard index -> subset position when subset-aligned override arrays are provided
        self._pos_map: np.ndarray | None = None
        self.override_ht_weights = (
            np.asarray(override_ht_weights, dtype=np.float32) if override_ht_weights is not None else None
        )
        self.override_rn_log_u7 = (
            np.asarray(override_rn_log_u7, dtype=np.float32) if override_rn_log_u7 is not None else None
        )
        need_map = (
            (self.override_ht_weights is not None and len(self.override_ht_weights) == len(self.indices) and len(self.indices) != len(shard))
            or (self.override_rn_log_u7 is not None and len(self.override_rn_log_u7) == len(self.indices) and len(self.indices) != len(shard))
        )
        if need_map:
            pmap = np.full(len(shard), -1, dtype=np.int32)
            pmap[self.indices] = np.arange(len(self.indices), dtype=np.int32)
            self._pos_map = pmap

    def _build_one_batch(self, idx_chunk: np.ndarray) -> dict[str, torch.Tensor]:
        batch = super()._build_one_batch(idx_chunk)
        if self.include_truth:
            sel = self._pos_map[idx_chunk] if self._pos_map is not None else idx_chunk
            if self.override_ht_weights is not None:
                batch["ht_weight"] = torch.from_numpy(np.ascontiguousarray(self.override_ht_weights[sel]))
            if self.override_rn_log_u7 is not None:
                batch["rn_log_u7"] = torch.from_numpy(np.ascontiguousarray(self.override_rn_log_u7[sel]))
            elif "rn_log_u7" in self.shard:
                batch["rn_log_u7"] = torch.from_numpy(np.ascontiguousarray(self.shard["rn_log_u7"][idx_chunk], dtype=np.float32))
            else:
                batch["rn_log_u7"] = torch.zeros((len(idx_chunk), 7), dtype=torch.float32)
        else:
            # Strict Gate-A safety: rn_log_u7 NEVER appears in inference batches!
            batch.pop("rn_log_u7", None)
        return batch


def load_phase3_shard_context(
    split_name: str,
    *,
    cache_root: Path | None = None,
) -> dict[str, Any]:
    """Open an unsealed Phase-3 shard (`train80k`, `train400k`, `dev_screen`, `dev_val`) + aux tables."""
    root = Path(cache_root) if cache_root is not None else GEN5_CACHE_ROOT
    fname_map = {
        "train80k": "train80k_ht_csr.npz",
        "train400k": "train400k_ht_csr.npz",
        "dev_screen": "dev_screen_csr.npz",
        "dev_val": "dev_val_csr.npz",
    }
    if split_name not in fname_map:
        raise ValueError(f"Unknown unsealed split {split_name!r}; allowed: {tuple(fname_map)}")
    path = root / fname_map[split_name]
    assert_unsealed_mc8588_path(path)
    shard = open_fast_csr_shard(path)
    geom = load_geometry_p0()
    v_anchor_mm, has_si_obs = _precompute_shard_pv_anchors(shard, geom)
    spec_feat, global_feat = _precompute_shard_aux_features(shard)
    ctx: dict[str, Any] = {
        "path": path,
        "shard": shard,
        "v_anchor_mm": v_anchor_mm,
        "has_si_obs": has_si_obs,
        "spec_feat": spec_feat,
        "global_feat": global_feat,
    }
    if split_name in ("train80k", "train400k"):
        ht_w = np.asarray(shard["ht_weight"][:], dtype=np.float32) if "ht_weight" in shard else np.ones(len(shard), dtype=np.float32)
        y4 = np.asarray(shard["label_4"][:], dtype=np.int64)
        ctx["bal_ht_weights"] = compute_within_class_bal_ht_weights(ht_w, y4)
    return ctx


# ---------------------------------------------------------------------------
# 7. Unified Phase 3 Stage-1 Trainer & Scorecard Evaluator
# ---------------------------------------------------------------------------


@dataclass
class Phase3TrainConfig:
    epochs: int = 16
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 2e-4
    cal_warmup_epochs: int = 2
    cal_lr_mult: float = 0.15
    grad_cap_ratio: float = 0.50
    grad_cap_every: int = 8
    use_amp: bool = True
    seed: int = 42
    weight_mode: str = "rn_la"
    ratio_loss_weight: float = 0.15
    charm_loss_weight: float = 0.18
    f30_aux_weight: float = 0.40
    stream_aux_weight: float = 0.15
    pv_loss_weight: float = 0.25
    sv_loss_weight: float = 0.10
    aux_custom_weight: float = 0.25
    enable_default_sv_reg: bool = True


def train_phase3_model(
    model: Phase2ModelInterface,
    train_loader: Any,
    device: torch.device,
    *,
    cfg: Phase3TrainConfig | None = None,
    extra_aux_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], Mapping[str, torch.Tensor]] | None = None,
    extra_primary_loss_fn: Callable[[dict[str, torch.Tensor], Mapping[str, torch.Tensor]], torch.Tensor | None] | None = None,
    rung_name: str | None = None,
) -> dict[str, Any]:
    """Train one Phase 3 rung (`E4-A..F`) with `RN-LA` / `scalar_ht` / `naive` / `bal_ht` + anti-collapse."""
    cfg = cfg or Phase3TrainConfig()
    name = rung_name or getattr(model, "scheme_id", "phase3_rung")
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
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs * steps_per_ep), eta_min=cfg.lr * 0.03)

    amp_dtype = _amp_dtype_for_device(device, cfg.use_amp)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    last_aux_gammas: dict[str, float] = {}
    last_branch_gamma: dict[str, float] = {}
    max_observed_post_cap_ratio = 0.0
    n_cap_steps = 0
    t0 = time.time()
    history: list[dict[str, float]] = []

    for ep in range(cfg.epochs):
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
            # Strict control isolation (#165): strip rn_log_u7 whenever weight_mode != "rn_la"
            # so model.compute_aux_losses (e.g. e4_expert_spec) stays 100% unshifted on E4-C/E4-D!
            if str(cfg.weight_mode).strip().lower() != "rn_la":
                batch.pop("rn_log_u7", None)
            y4 = batch["label_4"].long()
            vv = batch["vertex_valid"] > 0 if "vertex_valid" in batch else torch.ones_like(y4, dtype=torch.bool)
            has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else (batch["o_route"][:, 0] > 0.5).float()

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch)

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
                if extra_primary_loss_fn is not None:
                    l_ext_p = extra_primary_loss_fn(out, batch)
                    if l_ext_p is not None and l_ext_p.requires_grad:
                        l_primary = l_primary + l_ext_p.float()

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

                if extra_aux_loss_fn is not None:
                    ext = extra_aux_loss_fn(out, batch)
                    for ek, ev in ext.items():
                        if ev is not None and ev.requires_grad:
                            aux_dict[ek] = cfg.aux_custom_weight * ev.float()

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

        history.append(
            {
                "epoch": ep + 1,
                "primary_loss": ep_prim / max(n_steps, 1),
                "aux_loss": ep_aux / max(n_steps, 1),
                "cal_unfrozen": 1.0 if (not cal_params or ep >= cfg.cal_warmup_epochs) else 0.0,
            }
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
        "final_aux_gammas": {k: float(v) for k, v in last_aux_gammas.items()},
        "final_branch_gammas": {k: float(v) for k, v in last_branch_gamma.items()},
        "history": history,
    }


def evaluate_phase3_scorecard(
    *,
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, Any],
    use_tail_score: bool = True,
    eb_calibrator: SymmetricSparseSafeEBPVPullCalibrator | None = None,
    syst_cfg: NSBISystematicsConfig | None = None,
    n_boot: int = 2000,
    seed: int = 2026334,
) -> tuple[dict[str, Any], SymmetricSparseSafeEBPVPullCalibrator]:
    """Evaluate one Phase 3 rung with `SymmetricSparseSafeEBPVPullCalibrator` (`C3`) + 7-group scorecard."""
    cal = eb_calibrator or SymmetricSparseSafeEBPVPullCalibrator()
    sc_meta = attach_nsbi_pred_obs(screen_meta, screen_preds, use_tail_score=use_tail_score)
    va_meta = attach_nsbi_pred_obs(val_meta, val_preds, use_tail_score=use_tail_score)
    card = evaluate_rung_full_scorecard(
        screen_preds=screen_preds,
        screen_meta=sc_meta,
        val_preds=val_preds,
        val_meta=va_meta,
        use_tail_score=use_tail_score,
        eb_calibrator=cal,
        syst_cfg=syst_cfg or NSBISystematicsConfig(),
        n_boot=n_boot,
        seed=seed,
    )
    return card, cal


def evaluate_phase3_go_kill_gates(
    rungs_mean: Mapping[str, Mapping[str, Any]],
    *,
    ec2_baseline_f30_tau1: float = 8.45,
) -> dict[str, dict[str, Any]]:
    """Evaluate all pre-registered Stage 334 Wave 0 (`E4-A`) & Wave 1 (`E4-E`, `E4-F`) Go/Kill gates."""
    verdicts: dict[str, dict[str, Any]] = {}
    e4a = rungs_mean.get("E4-A", {})
    e4b = rungs_mean.get("E4-B", {})
    e4e = rungs_mean.get("E4-E", {})
    e4f = rungs_mean.get("E4-F", {})

    if e4a:
        f30_t1 = float(e4a.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0))
        f30_ch = float(e4a.get("Front30_obs_Tau_vs_W184_Charm_AUROC", 0.0))
        full_t1 = float(e4a.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        z0 = float(e4a.get("z0_sys_4regime_plus_cr", 0.0))
        pulls = bool(e4a.get("pv_pulls_passed_9_of_9", False))
        gain_vs_ec2 = f30_t1 - float(ec2_baseline_f30_tau1)
        pass_arch = (f30_t1 >= 11.0) and (f30_ch >= 0.785) and (full_t1 >= 7.85) and (z0 >= 40.5) and pulls
        prune_stream_b = gain_vs_ec2 < 1.5
        verdicts["E4-A"] = {
            "verdict": "PASS_PURE_ARCH_GATE" if pass_arch else ("PRUNE_STREAM_B" if prune_stream_b else "REVIEW_ARCH_GATE"),
            "f30_tau1_pct": f30_t1,
            "f30_charm_auroc": f30_ch,
            "full_tau1_pct": full_t1,
            "z0_sys": z0,
            "pv_pulls_passed_9_of_9": pulls,
            "delta_f30_tau1_vs_ec2_pp": gain_vs_ec2,
            "prune_stream_b_triggered": prune_stream_b,
        }

    if e4e and e4a:
        d_full1 = float(e4e.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0) - e4a.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        d_full01 = float(e4e.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0) - e4a.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0))
        full1 = float(e4e.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0))
        full01 = float(e4e.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0))
        f30_t1 = float(e4e.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0))
        f30_ch = float(e4e.get("Front30_obs_Tau_vs_W184_Charm_AUROC", 0.0))
        pv_xy = float(e4e.get("Front30_obs_PV_XY_median_mm", 9.9))
        z0 = float(e4e.get("z0_sys_4regime_plus_cr", 0.0))
        pulls = bool(e4e.get("pv_pulls_passed_9_of_9", False))
        pass_exit = (
            (d_full1 >= 2.0) and (full1 >= 9.8)
            and (d_full01 >= 0.8) and (full01 >= 2.8)
            and (f30_t1 >= 15.0) and (f30_ch >= 0.805)
            and (pv_xy <= 0.21) and pulls and (z0 >= 45.0)
        )
        verdicts["E4-E"] = {
            "verdict": "PASS_PHASE3_FLAGSHIP_EXIT" if pass_exit else "PARTIAL_SCALING_REVIEW",
            "delta_full_tau1_vs_e4a_pp": d_full1,
            "delta_full_tau0p1_vs_e4a_pp": d_full01,
            "full_tau1_pct": full1,
            "full_tau0p1_pct": full01,
            "f30_tau1_pct": f30_t1,
            "f30_charm_auroc": f30_ch,
            "f30_pv_xy_mm": pv_xy,
            "z0_sys": z0,
            "pv_pulls_passed_9_of_9": pulls,
        }

    if e4e and e4b:
        d_400_200 = float(e4e.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0) - e4b.get("Full_Target_Tau_at_0p1pct_FPR_pct", 0.0))
        verdicts["scaling_400k_vs_200k_pivot"] = {
            "verdict": "KEEP_400K_POOL" if d_400_200 >= 0.30 else "PIVOT_LOCK_AT_200K",
            "delta_full_tau0p1_400k_minus_200k_pp": d_400_200,
        }

    if e4f:
        verdicts["E4-F"] = {
            "verdict": "ZERO_MHA_BACKUP_LOCKED",
            "full_tau1_pct": float(e4f.get("Full_Target_Tau_at_1pct_FPR_pct", 0.0)),
            "f30_tau1_pct": float(e4f.get("Front30_obs_Tau_at_1pct_FPR_pct", 0.0)),
            "f30_charm_auroc": float(e4f.get("Front30_obs_Tau_vs_W184_Charm_AUROC", 0.0)),
        }
    return verdicts


__all__ = [
    "DEV_TRAIN_POPULATION_TOTAL",
    "LABEL7_BG_INDICES",
    "LABEL7_TAU_INDICES",
    "LCAG_BAYES_PRIOR_PROBS",
    "LCAG_BAYES_TAU_MENON",
    "PASS1_SCORES_PATH",
    "PHASE3_CKPT_DIR",
    "PHASE3_F30_TAIL_DIM",
    "PHASE3_FIGURES_DIR",
    "PHASE3_HEAD_SUBSTRINGS",
    "PHASE3_INBORE_TAIL_DIM",
    "PHASE3_LCAG_STATS_DIM",
    "PHASE3_RESULTS_ROOT",
    "PHASE3_RUNGS",
    "PHASE3_RUNS_DIR",
    "PHASE3_SALLY_DIM",
    "PHASE3_SCINT_TAIL_DIM",
    "PHASE3_SCORECARD_JSON",
    "PHASE3_WEIGHT_MODES",
    "TRAIN400K_CSR_PATH",
    "TRAIN400K_MANIFEST_PATH",
    "Phase3CSRLoader",
    "Phase3ModelInterface",
    "Phase3TrainConfig",
    "StratumRoutedNPHeadV3",
    "SymmetricSparseSafeEBPVPullCalibrator",
    "build_200k_inmemory_subset_indices_and_weights",
    "build_stratum_tail_features_v3_np",
    "compare_phase2_models_paired",
    "compute_phase3_primary_losses",
    "compute_rn_log_u7_from_strata",
    "evaluate_phase3_go_kill_gates",
    "evaluate_phase3_scorecard",
    "extract_lcag_genealogy_stats_v3",
    "extract_phase2_headline",
    "extract_phase2_meta",
    "fit_stratum_routed_head_b_v3_on_train",
    "infer_phase2_model",
    "load_phase3_shard_context",
    "train_phase3_model",
]
