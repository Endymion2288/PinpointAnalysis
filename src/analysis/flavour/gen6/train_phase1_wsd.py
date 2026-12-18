"""Phase-1 CLI: Full-2.55M WSD Streaming + K=5 OOF Dynamic RN-LA Cooldown + Greedy Soup.

Features:
- Mandatory startup enforcement of `Gen6SealAuditGuard` AND `Gate0SignoffVerifier`
  (blocks real training unless valid `pre_train_audit_signoff.json` exists or `--smoke-test-only`).
- Single-backward O(1) `PrimaryFlooredEMAFAMO` (`w_0 >= 0.45`) over 4 clean physical losses:
  `[L0_rnla, L1_ndive_vtx, L2_cal_kin, L3_lcag_topo]` wired directly to canonical `data_pipeline.py`
  `train_meta` keys (`vertex_xyz_mm`, `true_p_vis_gev`, `init_e_gev`, `has_true_sv`, `tau_decay_L3d_mm`,
  `sig44_label`, `label_4`, `label_7`, `bg_proc_id`, `charm_flag`, `rn_log_u7`), plus `M3-VarJEPA`,
  `LUPI`, `TauShell-FMPE` CFM, and `DINOv3GramAnchorLoss`.
- `HybridMuonAdamW` (`Muon(2D)` + `AdamW(1D/heads, LLRD=0.85)`) + `WSDScheduler` +
  late-15% `PhysicsSAM` (freezing FAMO weights/scales across SAM's 2nd perturbed forward pass!).
- Zero `.item()`/`.any()` host synchronizations inside training steps.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from analysis.flavour.gen5.geometry_p0 import SIPM_SAT_FLAG_PE
from analysis.flavour.gen6.config import (
    Gen6Config,
    assert_pure_observable_batch,
    load_gen6_yaml_bundle,
    maybe_compile_gen6_submodules,
    select_gen6_amp_dtype,
)
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    RegimeObservableOversampler,
    _PrecollatedGen6Batch,
    collate_gen6_r3_varlen,
    decode_bar_view_idx,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import (
    DiffCMOSSensorAugmentor,
    inject_pixdark_and_hot_columns_with_meta,
)
from analysis.flavour.gen6.encoders.silicon_gen7 import (
    compute_gen7_hungarian_track_slot_loss,
    compute_is_vtx_trk_mask,
)
from analysis.flavour.gen6.fusion.varsurprise_lupi import slice_obs_batch_for_lupi, strip_silicon_observables
from analysis.flavour.gen6.losses_and_opt import (
    DINOv3GramAnchorLoss,
    DynamicRNLALoss,
    HybridMuonAdamW,
    PhysicsSAM,
    PrimaryFlooredEMAFAMO,
    WSDScheduler,
    student_t_vtx_nll_positive,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.pretrain_phase0c import enforce_startup_governance


class Phase1WSDTrainer:
    """Zero-sync single-backward Phase-1 WSD trainer with EMA-FAMO, DINOv3 Gram & late Physics-SAM."""

    def __init__(
        self,
        model: PinpointGen6UnifiedNet,
        cfg: Gen6Config,
        *,
        total_steps: int = 1000,
        gram_teacher: PinpointGen6UnifiedNet | None = None,
        lambda_gram: float = 0.15,
        enable_late_sam: bool = True,
        sam_start_frac: float = 0.85,
        sam_rho: float = 0.05,
        grad_clip_norm: float = 5.0,
        enable_lupi_step: bool = False,
        amp_dtype: torch.dtype | None = None,
        optimizer_cfg: Mapping[str, Any] | None = None,
        warmup_frac: float = 0.05,
        stable_frac: float = 0.75,
        min_lr_ratio: float = 0.02,
        decay_shape: str = "cosine_to_0p02",
        regime_oversample_mults: tuple[float, float, float, float] | None = None,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.total_steps = max(1, int(total_steps))
        self.lambda_gram = float(lambda_gram)
        self.enable_late_sam = bool(enable_late_sam)
        self.sam_start_step = int(round(self.total_steps * float(sam_start_frac)))
        self.grad_clip_norm = float(grad_clip_norm)
        self.enable_lupi_step = bool(enable_lupi_step)
        self.amp_dtype = amp_dtype
        self.step_count = 0
        self.nonfinite_grad_skips = 0
        self.last_step_skipped = False

        self.gram_teacher = gram_teacher
        if self.gram_teacher is not None:
            for p in self.gram_teacher.parameters():
                p.requires_grad_(False)
            self.gram_teacher.eval()

        dev = next(model.parameters()).device
        self._regime_inv_mult: torch.Tensor | None = (
            1.0 / torch.tensor(regime_oversample_mults, dtype=torch.float32, device=dev).clamp_min(1e-6)
            if regime_oversample_mults is not None
            else None
        )
        use_scaler = (dev.type == "cuda") and (amp_dtype == torch.float16)
        self.scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

        self.rnla_loss = DynamicRNLALoss(
            gen741_calib_inbore=bool(getattr(cfg, "gen741_calib_inbore", False)),
            gen75_clean_taumu_unbiased_proc5=bool(getattr(cfg, "gen75_clean_taumu_unbiased_proc5", False)),
        ).to(dev)
        self.famo = PrimaryFlooredEMAFAMO(
            n_tasks=4, primary_floor=float(getattr(cfg, "famo_primary_floor", 0.45))
        ).to(dev)
        self.famo_macro_step = bool(getattr(cfg, "famo_macro_step", False))
        self._famo_accum_num = torch.zeros(4, dtype=torch.float32, device=dev)
        self._famo_accum_den = torch.zeros(4, dtype=torch.float32, device=dev)
        self.gram_loss = DINOv3GramAnchorLoss().to(dev)

        opt_c = optimizer_cfg if isinstance(optimizer_cfg, Mapping) else {}
        muon_c = opt_c.get("muon_group", {}) if isinstance(opt_c.get("muon_group"), Mapping) else {}
        adamw_c = opt_c.get("adamw_group", {}) if isinstance(opt_c.get("adamw_group"), Mapping) else {}
        opt_type = str(opt_c.get("type", cfg.optimizer))
        betas_raw = adamw_c.get("betas", (0.9, 0.98))
        adamw_betas = (float(betas_raw[0]), float(betas_raw[1]))
        default_desat_mult = 0.75 if str(getattr(cfg, "gen7_cal_mode", "legacy_1d_sub")) == "sparse_2d_bar_desat_g7" else 0.25

        self.optimizer = HybridMuonAdamW(
            model.named_parameters(),
            muon_lr=float(muon_c.get("lr", 2.0e-3)),
            muon_momentum=float(muon_c.get("momentum", 0.95)),
            muon_ns_steps=int(muon_c.get("ns_steps", 5)),
            muon_weight_decay=float(muon_c.get("weight_decay", 3.0e-4)),
            adamw_lr=float(adamw_c.get("lr", 1.5e-3)),
            adamw_betas=adamw_betas,
            adamw_weight_decay=float(adamw_c.get("weight_decay", 2.0e-4)),
            llrd_decay=float(adamw_c.get("llrd_decay", 0.85)),
            cal_desat_lr_mult=float(adamw_c.get("cal_desat_lr_mult", default_desat_mult)),
            use_muon=(opt_type == "hybrid_muon_adamw"),
            enable_cautious_muon=bool(getattr(cfg, "enable_cautious_muon", False)),
            enable_torch_compile=bool(getattr(cfg, "enable_torch_compile", False)),
        )
        self.scheduler = WSDScheduler(
            self.optimizer,
            total_steps=self.total_steps,
            warmup_frac=float(warmup_frac),
            stable_frac=float(stable_frac),
            min_lr_ratio=float(min_lr_ratio),
            decay_shape=str(decay_shape),
        )
        self.scheduler.step(0)
        self.scheduler.last_step = 0
        self.sam = PhysicsSAM(self.optimizer, rho=sam_rho)

    def compute_four_losses(
        self,
        out: Mapping[str, torch.Tensor],
        obs_batch: Mapping[str, torch.Tensor],
        train_meta: Mapping[str, torch.Tensor],
        *,
        amp_dtype: torch.dtype | None = None,
        update_prior: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Compute the 4 non-negative physical loss groups `[L0, L1, L2, L3]` + `n_valid (4,)`."""
        dev = out["logits7"].device
        eff_amp_dtype = amp_dtype if amp_dtype is not None else self.amp_dtype
        use_amp = (eff_amp_dtype in (torch.float16, torch.bfloat16)) and (dev.type == "cuda")
        bsz = int(out["logits7"].shape[0])
        y4_src = train_meta["label_4"] if "label_4" in train_meta else train_meta["y4"]
        y4 = y4_src.long().to(dev)
        is_tau = y4 == 2
        charm_f = (
            train_meta["charm_flag"].float().to(dev)
            if "charm_flag" in train_meta
            else torch.zeros((bsz,), dtype=torch.float32, device=dev)
        )

        # L0: Exact Theorem 3.1 Dynamic RN-LA primary loss + Unimodal Aux Losses (Wang 2020)
        l0_rnla, rnla_diag = self.rnla_loss(out, train_meta, obs_batch=obs_batch)
        y7 = (
            train_meta["label_7"].long().to(dev)
            if "label_7" in train_meta
            else torch.where(
                y4 == 0,
                torch.zeros_like(y4),
                torch.where(
                    y4 == 1,
                    torch.ones_like(y4),
                    torch.where(y4 == 2, torch.full_like(y4, 3), torch.full_like(y4, 6)),
                ),
            )
        )
        valid7 = (y7 >= 0) & (y7 < 7)
        y7_safe = y7.clamp(0, 6)
        rn_log_u7 = (
            train_meta["rn_log_u7"].float().to(dev)
            if "rn_log_u7" in train_meta
            else torch.zeros((bsz, 7), dtype=torch.float32, device=dev)
        )
        if (
            update_prior
            and bool(getattr(self.cfg, "gen74_head10_rnla", False))
            and self.model.training
            and hasattr(self.model.heads, "update_log_prior_from_y10")
        ):
            y10_p, valid10_p = DynamicRNLALoss.build_y10_from_y7_charm(y7, charm_f)
            is_lab_p = (
                train_meta["is_labeled_mc"].bool().to(dev)
                if "is_labeled_mc" in train_meta
                else torch.ones((bsz,), dtype=torch.bool, device=dev)
            )
            idx10_p = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4, 5, 6], dtype=torch.long, device=dev)
            rn_log_u10_p = rn_log_u7.index_select(-1, idx10_p)
            rn_u_y10 = rn_log_u10_p.gather(1, y10_p.clamp(0, 9).unsqueeze(-1)).squeeze(-1)
            # Single inverse sampling weight 1/pi_y(x) = exp(-rn_log_u10[y10]) ONLY (never multiply by ht_weight!),
            # divided by RegimeObservableOversampler multiplicity when --regime-oversample is active.
            w_prior_p = torch.exp((-rn_u_y10).clamp(-10.0, 10.0))
            if self._regime_inv_mult is not None:
                if "regime_obs_id" in obs_batch:
                    reg_id_p = obs_batch["regime_obs_id"].long().to(dev).clamp(0, 3)
                elif "o_route" in obs_batch:
                    o_r = obs_batch["o_route"].float().to(dev)
                    reg_id_p = torch.where(
                        o_r[:, 0] > 0.5,
                        torch.zeros((bsz,), dtype=torch.long, device=dev),
                        torch.where(
                            o_r[:, 3] > 0.5,
                            torch.full((bsz,), 3, dtype=torch.long, device=dev),
                            torch.where(
                                o_r[:, 1] > 0.5,
                                torch.ones((bsz,), dtype=torch.long, device=dev),
                                torch.full((bsz,), 2, dtype=torch.long, device=dev),
                            ),
                        ),
                    )
                else:
                    reg_id_p = torch.full((bsz,), 2, dtype=torch.long, device=dev)
                w_prior_p = w_prior_p * self._regime_inv_mult.to(dev).index_select(0, reg_id_p)
            self.model.heads.update_log_prior_from_y10(
                y10_p, valid10_p & is_lab_p, weights=w_prior_p, momentum=0.01
            )
        if "has_front30_obs" in train_meta:
            has_f30 = train_meta["has_front30_obs"].bool().to(dev)
        elif "o_route" in obs_batch:
            has_f30 = obs_batch["o_route"][:, 0].to(dev) > 0.5
        elif "regime_obs_id" in obs_batch:
            has_f30 = obs_batch["regime_obs_id"].long().to(dev) == 0
        else:
            has_f30 = torch.zeros((bsz,), dtype=torch.bool, device=dev)

        is_g741_siclean = bool(getattr(self.cfg, "gen741_siclean", False))
        is_g741_calib = bool(getattr(self.cfg, "gen741_calib_inbore", False))
        is_g741_scint3d = bool(getattr(self.cfg, "gen741_scint3d", False))
        is_g75_taumu = bool(getattr(self.cfg, "gen75_clean_taumu_unbiased_proc5", False))
        is_lab_ev = (
            train_meta["is_labeled_mc"].bool().to(dev)
            if "is_labeled_mc" in train_meta
            else torch.ones((bsz,), dtype=torch.bool, device=dev)
        )
        rescued_tau_mu = (
            DynamicRNLALoss.compute_rescued_tau_mu(y4, train_meta, out, obs_batch)
            if (is_g741_calib or is_g741_scint3d or is_g75_taumu)
            else torch.zeros((bsz,), dtype=torch.bool, device=dev)
        )
        y7_aux_safe = (
            torch.where(rescued_tau_mu, torch.full_like(y7, 4), y7).clamp(0, 6)
            if is_g75_taumu
            else y7_safe
        )

        if "f30_si_logits7" in out and int(out["f30_si_logits7"].shape[0]) == bsz:
            if is_g741_calib:
                l_f30_cr = DynamicRNLALoss._chain_rule_7_to_4_ce_zerosync(
                    out["f30_si_logits7"].float(),
                    rn_log_u7,
                    y7,
                    y4,
                    sample_weight=(has_f30 & is_lab_ev).float(),
                    rescued_tau_mu=rescued_tau_mu,
                    w_macro4=1.50,
                    w_mu_sub=0.50,
                    w_tau_sub=0.15,
                )
                l0_rnla = l0_rnla + 0.30 * l_f30_cr
            else:
                f30_m = (has_f30 & valid7).float()
                f30_has = (f30_m.sum() > 0.5).float()
                ce_f30 = F.cross_entropy(out["f30_si_logits7"].float() + rn_log_u7, y7_aux_safe, reduction="none")
                l0_rnla = l0_rnla + 0.30 * f30_has * (ce_f30 * f30_m).sum() / f30_m.sum().clamp_min(1.0)
        if "cal_logits7" in out and int(out["cal_logits7"].shape[0]) == bsz:
            if is_g741_calib:
                l_cal_cr = DynamicRNLALoss._chain_rule_7_to_4_ce_zerosync(
                    out["cal_logits7"].float(),
                    rn_log_u7,
                    y7,
                    y4,
                    sample_weight=is_lab_ev.float(),
                    rescued_tau_mu=rescued_tau_mu,
                    w_macro4=1.50,
                    w_mu_sub=0.50,
                    w_tau_sub=0.15,
                )
                l0_rnla = l0_rnla + 0.15 * l_cal_cr
            else:
                v7_m = valid7.float()
                v7_has = (v7_m.sum() > 0.5).float()
                ce_cal = F.cross_entropy(out["cal_logits7"].float() + rn_log_u7, y7_aux_safe, reduction="none")
                l0_rnla = l0_rnla + 0.15 * v7_has * (ce_cal * v7_m).sum() / v7_m.sum().clamp_min(1.0)

        is_g7_si = str(getattr(self.cfg, "gen7_si_mode", "legacy")) == "split_path_g7"
        is_g7_cal = str(getattr(self.cfg, "gen7_cal_mode", "legacy_1d_sub")) == "sparse_2d_bar_desat_g7"
        has_vtx_si = (
            obs_batch["has_vtx_si_obs"].bool().to(dev)
            if "has_vtx_si_obs" in obs_batch
            else obs_batch.get("has_si_obs", torch.zeros((bsz,), dtype=torch.bool, device=dev)).bool().to(dev)
        )

        # L1: Floorless Student-t PV (regime-referenced scale) + SV presence/flight + Kink supervision
        pv_key = "vertex_xyz_mm" if "vertex_xyz_mm" in train_meta else ("true_pv_xyz_mm" if "true_pv_xyz_mm" in train_meta else None)
        pv_tgt: torch.Tensor | None = None
        if pv_key is not None:
            pv_tgt = train_meta[pv_key].float().to(dev)
            l_pv = student_t_vtx_nll_positive(
                out["v_pv_mm"],
                out["scale_pv_mm"],
                pv_tgt,
                min_scale_mm=float(self.cfg.ndive_sigma_reg_min_mm),
                regime_obs_id=obs_batch.get("regime_obs_id"),
            ).mean()
            n_v1 = float(bsz)
        else:
            l_pv = out["v_pv_mm"].float().pow(2).mean() * 0.0 + 1e-4
            n_v1 = 0.0

        l1_vtx = l_pv
        # Gen7.3 Module B: Compute direct NDIVE PV supervision (moved into `l3_topo` below so `L1_vtx`
        # FAMO EMA scale is NOT diluted by NDIVE loss, restoring 2x FAMO PV gradient to `pv_head_scint`!)
        l_nd_pv_aux: torch.Tensor | None = None
        if is_g7_si and pv_tgt is not None and "ndive_pv_mm" in out and "ndive_scale_pv_mm" in out:
            if is_g741_siclean:
                # Gen7.4.1 G741-A: Direct SmoothL1(ndive_pv_mm, true_pv_xyz_mm) on has_vtx_si_obs & labeled
                nd_m = (has_vtx_si & is_lab_ev).float()
                nd_has = (nd_m.sum() > 0.5).float()
                l_nd_sl1 = F.smooth_l1_loss(out["ndive_pv_mm"].float(), pv_tgt, reduction="none").mean(dim=-1)
                l_nd_pv_aux = 0.15 * nd_has * (l_nd_sl1 * nd_m).sum() / nd_m.sum().clamp_min(1.0)
            else:
                n_trk_v = out["trk_mask"].bool().sum(dim=1) if "trk_mask" in out else torch.zeros((bsz,), dtype=torch.long, device=dev)
                nd_m = (has_vtx_si & (n_trk_v >= 2)).float()
                nd_has = (nd_m.sum() > 0.5).float()
                l_nd_pv = student_t_vtx_nll_positive(
                    out["ndive_pv_mm"],
                    out["ndive_scale_pv_mm"],
                    pv_tgt,
                    min_scale_mm=float(self.cfg.ndive_sigma_reg_min_mm),
                    regime_obs_id=obs_batch.get("regime_obs_id"),
                )
                l_nd_pv_aux = 0.15 * nd_has * (l_nd_pv * nd_m).sum() / nd_m.sum().clamp_min(1.0)

        sv_flag_key = "has_true_sv" if "has_true_sv" in train_meta else ("true_sv_valid" if "true_sv_valid" in train_meta else None)
        if sv_flag_key is not None:
            has_sv = train_meta[sv_flag_key].float().to(dev).clamp(0.0, 1.0)
            l1_vtx = l1_vtx + 0.25 * F.binary_cross_entropy_with_logits(out["sv_logit"].float(), has_sv)
            l1_vtx = l1_vtx + 0.10 * F.binary_cross_entropy_with_logits(out["kink_pred"][:, 0].float(), has_sv)
            n_v1 = max(n_v1, float(bsz))
            if "true_sv_xyz_mm" in train_meta:
                sv_tgt = train_meta["true_sv_xyz_mm"].float().to(dev)
                if "scale_sv_mm" in out:
                    # Gen7.3: De-diluted Student-t SV NLL (0.12) + Smooth-L1 on ALL has_sv events (fixes long-flight
                    # L3d >= 40 mm SV gradient decay while preserving ZERO phantom PV grad via detached v_pv_mm!)
                    has_sv_any = (has_sv.sum() > 0.5).float()
                    l_sv_nll = student_t_vtx_nll_positive(
                        out["v_sv_mm"],
                        out["scale_sv_mm"],
                        sv_tgt,
                        min_scale_mm=float(self.cfg.ndive_sigma_reg_min_mm),
                        regime_obs_id=obs_batch.get("regime_obs_id"),
                    )
                    l1_vtx = l1_vtx + 0.12 * has_sv_any * (l_sv_nll * has_sv).sum() / has_sv.sum().clamp_min(1.0)
                    sv_err_all = F.smooth_l1_loss(out["v_sv_mm"].float(), sv_tgt, reduction="none").mean(dim=-1)
                    l1_vtx = l1_vtx + 0.15 * has_sv_any * (sv_err_all * has_sv).sum() / has_sv.sum().clamp_min(1.0)
                    if pv_tgt is not None:
                        # Use direct `dv_sv_mm` (never `v_sv_mm - v_pv_mm.detach()`) to guarantee ZERO phantom PV grad!
                        dv_pred = (
                            out["dv_sv_mm"].float()
                            if "dv_sv_mm" in out
                            else (out["v_sv_mm"].float() - out["v_pv_mm"].float())
                        )
                        dv_tgt = sv_tgt - pv_tgt
                        dv_err_all = F.smooth_l1_loss(dv_pred, dv_tgt, reduction="none").mean(dim=-1)
                        l1_vtx = l1_vtx + 0.20 * has_sv_any * (dv_err_all * has_sv).sum() / has_sv.sum().clamp_min(1.0)
                else:
                    sv_err = F.smooth_l1_loss(out["v_sv_mm"].float(), sv_tgt, reduction="none").mean(dim=-1)
                    l1_vtx = l1_vtx + 0.20 * (sv_err * has_sv).sum() / has_sv.sum().clamp_min(1.0)

                # Gen7.2b Module B: Best-of-5 NDIVE SV slots log1p-bounded Chamfer strictly on n_trk_v >= 2
                if is_g7_si and "sv_slots_mm" in out:
                    sv_slots = out["sv_slots_mm"].float()  # (B, 5, 3)
                    slot_err = F.smooth_l1_loss(
                        sv_slots, sv_tgt.unsqueeze(1).expand_as(sv_slots), reduction="none"
                    ).mean(dim=-1)  # (B, 5)
                    best5_err = slot_err.amin(dim=1)
                    n_trk_sv = (
                        out["trk_mask"].bool().sum(dim=1)
                        if "trk_mask" in out
                        else torch.zeros((bsz,), dtype=torch.long, device=dev)
                    )
                    si_sv_m = has_sv * (has_vtx_si & (n_trk_sv >= 2)).float()
                    si_sv_has = (si_sv_m.sum() > 0.5).float()
                    l1_vtx = l1_vtx + 0.05 * si_sv_has * (
                        torch.log1p(best5_err.clamp_min(0.0)) * si_sv_m
                    ).sum() / si_sv_m.sum().clamp_min(1.0)
            elif "tau_decay_L3d_mm" in train_meta:
                dv_l3d = (
                    out["dv_sv_mm"].float()
                    if "dv_sv_mm" in out
                    else (out["v_sv_mm"].float() - out["v_pv_mm"].float())
                )
                pred_l3d = torch.sqrt(dv_l3d.pow(2).sum(dim=-1) + 1e-6)
                tgt_l3d = train_meta["tau_decay_L3d_mm"].float().to(dev).clamp_min(0.0)
                l3d_err = F.smooth_l1_loss(torch.log1p(pred_l3d), torch.log1p(tgt_l3d), reduction="none")
                l1_vtx = l1_vtx + 0.20 * (l3d_err * has_sv).sum() / has_sv.sum().clamp_min(1.0)

        # L2: Calorimeter visible energy + primary E_nu kinematics + optional TauShell-FMPE CFM
        l2_kin = out["energy_pred"].float().pow(2).mean() * 0.0 + 1e-4
        n_v2 = 0.0
        e_vis_tgt: torch.Tensor | None = None
        if "true_e_vis_gev" in train_meta:
            e_vis_tgt = train_meta["true_e_vis_gev"].float().to(dev).clamp_min(0.0)
        elif "true_p_vis_gev" in train_meta:
            p_vis = train_meta["true_p_vis_gev"].float().to(dev)
            e_vis_tgt = torch.sqrt((p_vis * p_vis).sum(dim=-1) + 1e-6)

        # Gen7 Module D: non-bore escaping muon mask & calorimeter deposited energy target (strictly train_meta!)
        is_g74_mu_iso = bool(getattr(self.cfg, "gen74_hgpflow_mu_iso", False))
        is_g74_uncollapse = bool(getattr(self.cfg, "gen74_uncollapse_si_slots", False))
        is_nonbore_mu = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        is_true_mu = torch.zeros((bsz,), dtype=torch.bool, device=dev)
        tau_br_valid = torch.ones((bsz,), dtype=torch.bool, device=dev)
        has_mu_obs = (
            obs_batch["spec_feat_clean"][:, 0].to(dev) > 0.5
            if "spec_feat_clean" in obs_batch
            else torch.zeros((bsz,), dtype=torch.bool, device=dev)
        )
        if is_g7_cal or is_g74_mu_iso or is_g741_calib or is_g741_scint3d:
            tau_br = (
                train_meta["tau_branch"].long().to(dev)
                if "tau_branch" in train_meta
                else torch.full((bsz,), -1, dtype=torch.long, device=dev)
            )
            if "tau_branch_valid" in train_meta:
                tau_br_valid = train_meta["tau_branch_valid"].bool().to(dev)
            is_true_mu = (y4 == 1) | ((y4 == 2) & tau_br_valid & (tau_br == 1))
            is_nonbore_mu = is_true_mu & (~has_mu_obs)

        if e_vis_tgt is not None:
            if is_g7_cal:
                vis_m = (~is_nonbore_mu).float()
                vis_has = (vis_m.sum() > 0.5).float()
                per_ev = F.smooth_l1_loss(out["energy_pred"][:, 0].float(), torch.log1p(e_vis_tgt), reduction="none")
                l2_kin = l2_kin + vis_has * (per_ev * vis_m).sum() / vis_m.sum().clamp_min(1.0)
            else:
                l2_kin = l2_kin + F.smooth_l1_loss(out["energy_pred"][:, 0].float(), torch.log1p(e_vis_tgt))
            n_v2 = float(bsz)
        if "init_e_gev" in train_meta:
            e_init_tgt = train_meta["init_e_gev"].float().to(dev).clamp_min(0.0)
            l2_kin = l2_kin + 0.50 * F.smooth_l1_loss(out["energy_pred"][:, 1].float(), torch.log1p(e_init_tgt))
            n_v2 = float(bsz)

        # Direct Physical Calorimeter Desat (bar_true_edep_mev & e_hat_sum_mev) + NOMAD Kinematics
        if (
            "e_hat_grid" in out
            and "bar_true_edep_mev" in train_meta
            and "bar_cu_seqlens" in obs_batch
            and "bar_station" in obs_batch
            and "bar_view_idx" in obs_batch
        ):
            bar_true = train_meta["bar_true_edep_mev"].float().to(dev)
            n_bars = int(bar_true.shape[0])
            if n_bars > 0 and n_bars == int(obs_batch["bar_station"].shape[0]):
                cu_b = obs_batch["bar_cu_seqlens"].to(device=dev, dtype=torch.int64)
                counts_b = (cu_b[1:] - cu_b[:-1]).clamp_min(0)
                ev_b = torch.repeat_interleave(
                    torch.arange(bsz, device=dev, dtype=torch.int64), counts_b, output_size=n_bars
                )
                st_b = obs_batch["bar_station"].to(device=dev, dtype=torch.int64).clamp(0, 53)
                enc_b = obs_batch.get("bar_view_idx_encoding", "linear40")
                if not isinstance(enc_b, str):
                    enc_b = "linear40"
                vw_b, bi_b = decode_bar_view_idx(obs_batch["bar_view_idx"].to(dev), encoding=enc_b)  # type: ignore[arg-type]
                e_hat_gath = out["e_hat_grid"].float()[ev_b, vw_b, st_b, bi_b].clamp_min(0.0)
                bar_valid = (bar_true >= 0.0) & torch.isfinite(bar_true)
                bar_true_safe = torch.nan_to_num(bar_true, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
                l_bar_per = F.smooth_l1_loss(
                    torch.log1p(e_hat_gath),
                    torch.log1p(bar_true_safe),
                    reduction="none",
                )
                if "bar_pe_sat" in obs_batch and int(obs_batch["bar_pe_sat"].shape[0]) == n_bars:
                    bar_sat_b = obs_batch["bar_pe_sat"].float().to(dev) >= float(SIPM_SAT_FLAG_PE)
                    sat_m = (bar_valid & bar_sat_b).float()
                    unsat_m = (bar_valid & (~bar_sat_b)).float()
                    sat_cnt = sat_m.sum()
                    unsat_cnt = unsat_m.sum()
                    has_sat = (sat_cnt > 0.5).float()
                    has_unsat = (unsat_cnt > 0.5).float()
                    # 0.5*unsat + 0.5*sat when both exist; Gen7 adds per-event sat-fraction weighting
                    if is_g7_cal:
                        ev_sat_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                        ev_bar_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                        ev_sat_cnt.scatter_add_(0, ev_b, sat_m)
                        ev_bar_cnt.scatter_add_(0, ev_b, bar_valid.float())
                        ev_sat_w = 1.0 + 2.0 * (ev_sat_cnt / ev_bar_cnt.clamp_min(1.0))
                        bar_w = ev_sat_w[ev_b]
                        sat_mean = (l_bar_per * sat_m * bar_w).sum() / (sat_m * bar_w).sum().clamp_min(1.0)
                        unsat_mean = (l_bar_per * unsat_m * bar_w).sum() / (unsat_m * bar_w).sum().clamp_min(1.0)
                    else:
                        sat_mean = (l_bar_per * sat_m).sum() / sat_cnt.clamp_min(1.0)
                        unsat_mean = (l_bar_per * unsat_m).sum() / unsat_cnt.clamp_min(1.0)
                    l_bar = (has_unsat * unsat_mean + has_sat * sat_mean) / (has_unsat + has_sat).clamp_min(1.0)
                else:
                    bar_m = bar_valid.float()
                    bar_has = (bar_m.sum() > 0.5).float()
                    l_bar = bar_has * (l_bar_per * bar_m).sum() / bar_m.sum().clamp_min(1.0)
                l2_kin = l2_kin + 0.30 * l_bar
                n_v2 = max(n_v2, float(bsz))

        if "e_hat_sum_mev" in out and e_vis_tgt is not None:
            e_hat_gev = (out["e_hat_sum_mev"].float() / 1000.0).clamp_min(0.0)
            if is_g7_cal and "true_e_had_gev" in train_meta:
                # Non-bore-muon-clean calorimeter deposited energy target (stops escaping muons dragging kappa_em up!)
                e_had_t = train_meta["true_e_had_gev"].float().to(dev).clamp_min(0.0)
                if is_g741_calib:
                    # Gen7.4.1 G741-B: Exact truth-defined muon + delta-ray rescued tau->mu (Catch A)
                    e_cal_dep_tgt = torch.where(
                        is_true_mu | rescued_tau_mu,
                        (e_had_t + 2.0).clamp_min(0.0),
                        e_vis_tgt.clamp_min(0.0),
                    )
                elif is_g74_mu_iso:
                    # Gen7.4: Strictly truth-defined is_true_mu (never starves punch-through eCC/NC/tau_had!)
                    e_cal_dep_tgt = torch.where(is_true_mu, e_had_t + 2.0, e_vis_tgt)
                else:
                    e_cal_dep_tgt = torch.where(is_nonbore_mu | has_mu_obs, e_had_t + 2.0, e_vis_tgt)
                l2_kin = l2_kin + 0.25 * F.smooth_l1_loss(torch.log1p(e_hat_gev), torch.log1p(e_cal_dep_tgt))
            else:
                l2_kin = l2_kin + 0.25 * F.smooth_l1_loss(torch.log1p(e_hat_gev), torch.log1p(e_vis_tgt))
            n_v2 = max(n_v2, float(bsz))

        # Gen7.4 HGPflow InBore isolated-MIP punch-through gate supervision (0.30 * BCE on has_inbore_muon & labeled!)
        n_v2_iso_t: torch.Tensor | None = None
        if is_g74_mu_iso and "g_mu_iso_logit" in out:
            is_lab_iso = (
                train_meta["is_labeled_mc"].bool().to(dev)
                if "is_labeled_mc" in train_meta
                else torch.ones((bsz,), dtype=torch.bool, device=dev)
            )
            tau_resolved_iso = (y4 != 2) | tau_br_valid
            ib_m = (has_mu_obs & is_lab_iso & tau_resolved_iso).float()
            ib_cnt = ib_m.sum()
            ib_has = (ib_cnt > 0.5).float()
            bce_iso = F.binary_cross_entropy_with_logits(
                out["g_mu_iso_logit"].float(), is_true_mu.float(), reduction="none"
            )
            l2_kin = l2_kin + 0.30 * ib_has * (bce_iso * ib_m).sum() / ib_cnt.clamp_min(1.0)
            n_v2_iso_t = ib_cnt.detach()

        # Gen7 Module D: Generalized cos(phi_lH) supervision on ALL CC events (y4 in {0, 1, 2})
        if is_g7_cal and "nomad_cos_philH" in out and "true_nomad_cos_philH" in train_meta:
            cos_tgt = train_meta["true_nomad_cos_philH"].float().to(dev)
            cc_m = ((y4 >= 0) & (y4 <= 2) & torch.isfinite(cos_tgt)).float()
            cc_has = (cc_m.sum() > 0.5).float()
            cos_tgt_safe = torch.nan_to_num(cos_tgt, nan=0.0, posinf=0.0, neginf=0.0).clamp(-1.0, 1.0)
            cos_err = F.smooth_l1_loss(out["nomad_cos_philH"].float(), cos_tgt_safe, reduction="none")
            l2_kin = l2_kin + 0.20 * cc_has * (cos_err * cc_m).sum() / cc_m.sum().clamp_min(1.0)
            n_v2 = max(n_v2, float(bsz))

        if "cal_kin_vec_pred" in out and int(out["cal_kin_vec_pred"].shape[-1]) == 5:
            pred_k5 = out["cal_kin_vec_pred"].float()
            tgt_cols: list[torch.Tensor] = []
            col_valid: list[float] = []
            if e_vis_tgt is not None:
                tgt_cols.append(torch.log1p(e_vis_tgt))
                col_valid.append(1.0)
            else:
                tgt_cols.append(torch.zeros((bsz,), dtype=torch.float32, device=dev))
                col_valid.append(0.0)
            if "true_e_had_gev" in train_meta:
                tgt_cols.append(torch.log1p(train_meta["true_e_had_gev"].float().to(dev).clamp_min(0.0)))
                col_valid.append(1.0)
            else:
                tgt_cols.append(torch.zeros((bsz,), dtype=torch.float32, device=dev))
                col_valid.append(0.0)
            if "true_e_lep_gev" in train_meta:
                tgt_cols.append(torch.log1p(train_meta["true_e_lep_gev"].float().to(dev).clamp_min(0.0)))
                col_valid.append(1.0)
            else:
                tgt_cols.append(torch.zeros((bsz,), dtype=torch.float32, device=dev))
                col_valid.append(0.0)
            if "true_p_vis_gev" in train_meta:
                pv3 = train_meta["true_p_vis_gev"].float().to(dev)
                tgt_cols.append(pv3[:, 0] / 10.0)
                tgt_cols.append(pv3[:, 1] / 10.0)
                col_valid.extend([1.0, 1.0])
            else:
                tgt_cols.append(torch.zeros((bsz,), dtype=torch.float32, device=dev))
                tgt_cols.append(torch.zeros((bsz,), dtype=torch.float32, device=dev))
                col_valid.extend([0.0, 0.0])
            n_col_v = sum(col_valid)
            if n_col_v > 0.0:
                tgt_k5 = torch.stack(tgt_cols, dim=-1)
                cm = torch.tensor(col_valid, dtype=torch.float32, device=dev).unsqueeze(0)
                per_k5 = F.smooth_l1_loss(pred_k5, tgt_k5, reduction="none") * cm
                l2_kin = l2_kin + 0.25 * (per_k5.sum() / (float(bsz) * n_col_v))
                n_v2 = max(n_v2, float(bsz))

        # Beyond-2: TauShell-FMPE simulation-free OT-CFM supervision when enabled
        if (
            self.model.taushell_fmpe is not None
            and "fmpe_cond_in" in out
            and "true_p_vis_gev" in train_meta
            and "init_e_gev" in train_meta
        ):
            p_vis = train_meta["true_p_vis_gev"].float().to(dev)
            e_init = train_meta["init_e_gev"].float().to(dev).clamp_min(0.1)
            pz_vis = p_vis[:, 2].abs().clamp_min(0.1)
            pt_vis = torch.hypot(p_vis[:, 0], p_vis[:, 1])
            e_nu_miss = (e_init - torch.sqrt((p_vis * p_vis).sum(dim=-1) + 1e-6)).clamp_min(0.05)
            # Construct 5D relativistic phase-space target u1 = [ln(1+pT_nu), sin_dphi, cos_dphi-1, ln(pz_nu/(pz_vis+1)), cos_hel]
            u1_tgt = torch.stack(
                [
                    torch.log1p(pt_vis),
                    torch.zeros_like(pt_vis),
                    torch.full_like(pt_vis, -2.0),  # back-to-back recoil proxy cos_dphi = -1
                    torch.log((e_nu_miss / (pz_vis + 1.0)).clamp(1e-3, 1e2)),
                    ((pz_vis / e_init.clamp_min(1.0)) * 2.0 - 1.0).clamp(-1.0, 1.0),
                ],
                dim=-1,
            )
            hyp_id = torch.where(is_tau, torch.zeros_like(y4), torch.ones_like(y4))
            fmpe_valid = is_tau | (charm_f > 0.5)
            l_fmpe = self.model.taushell_fmpe.compute_cfm_loss(
                out["fmpe_cond_in"], u1_tgt, hyp_id, fmpe_valid
            )
            l2_kin = l2_kin + 0.15 * l_fmpe
            n_v2 = max(n_v2, float(bsz))

        # L3: True-LCAG + Ultrametric + Anti-Drowning orthogonality + M3-VarJEPA + LUPI + Sophon-44 + DINOv3 Gram
        #     + Direct Physical Silicon Supervision (Cheng 2022) + ST-MoE Router Z-Loss (Zoph 2022)
        l3_topo = (
            out.get("ultrametric_penalty", torch.zeros((), device=dev)).float()
            + 0.10 * out.get("orth_penalty", torch.zeros((), device=dev)).float()
            + 0.05 * out.get("pid_orth_loss", torch.zeros((), device=dev)).float()
            + 1e-4
        )
        if "router_z_loss" in out:
            l3_topo = l3_topo + 0.01 * out["router_z_loss"].float()
        if "vtx_repulsion_loss" in out:
            l3_topo = l3_topo + out["vtx_repulsion_loss"].float()

        # Gen7 Module B: Direct Hungarian Track-Slot Truth Supervision (strictly on has_vtx_si_obs & train_meta!)
        if (
            is_g7_si
            and "trk_mask_logits" in out
            and "trk_exist_logits" in out
            and "pix_dom_tid" in train_meta
            and "cl_plane" in obs_batch
        ):
            tid_h = train_meta["pix_dom_tid"].to(dev)
            pl_h = obs_batch["cl_plane"].to(dev)
            use_gn2_h = is_g74_uncollapse or is_g741_siclean
            ori_h = train_meta["pix_origin"].to(dev) if (use_gn2_h and "pix_origin" in train_meta) else None
            pdg_h = train_meta["pix_dom_pdg"].to(dev) if (use_gn2_h and "pix_dom_pdg" in train_meta) else None
            ptid_h = train_meta["pix_parent_tid"].to(dev) if (is_g741_siclean and "pix_parent_tid" in train_meta) else None
            if (
                "active_si_cl_idx" in out
                and "active_si_cl_mask" in out
                and int(out["active_si_cl_mask"].shape[0]) == int(tid_h.shape[0])
            ):
                idx_act_h = out["active_si_cl_idx"].long().to(dev)
                tid_h = tid_h.index_select(0, idx_act_h)
                pl_h = pl_h.index_select(0, idx_act_h)
                if ori_h is not None and int(ori_h.shape[0]) == int(out["active_si_cl_mask"].shape[0]):
                    ori_h = ori_h.index_select(0, idx_act_h)
                if pdg_h is not None and int(pdg_h.shape[0]) == int(out["active_si_cl_mask"].shape[0]):
                    pdg_h = pdg_h.index_select(0, idx_act_h)
                if ptid_h is not None and int(ptid_h.shape[0]) == int(out["active_si_cl_mask"].shape[0]):
                    ptid_h = ptid_h.index_select(0, idx_act_h)
            elif "active_si_cl_mask" in out and int(out["active_si_cl_mask"].shape[0]) == int(tid_h.shape[0]):
                m_act_h = out["active_si_cl_mask"].bool().to(dev)
                tid_h = tid_h[m_act_h]
                pl_h = pl_h[m_act_h]
                if ori_h is not None and int(ori_h.shape[0]) == int(m_act_h.shape[0]):
                    ori_h = ori_h[m_act_h]
                if pdg_h is not None and int(pdg_h.shape[0]) == int(m_act_h.shape[0]):
                    pdg_h = pdg_h[m_act_h]
                if ptid_h is not None and int(ptid_h.shape[0]) == int(m_act_h.shape[0]):
                    ptid_h = ptid_h[m_act_h]
            ptr_h = (
                out["active_si_cl_ptr"].long().to(dev)
                if "active_si_cl_ptr" in out
                else obs_batch["batch_cl_ptr"].long().to(dev)
            )
            act_ev_h = (
                out["active_si_ev_idx"].long().to(dev)
                if "active_si_ev_idx" in out
                else torch.arange(max(0, int(ptr_h.shape[0]) - 1), dtype=torch.long, device=dev)
            )
            if use_gn2_h:
                l_hung = compute_gen7_hungarian_track_slot_loss(
                    out["trk_mask_logits"],
                    out["trk_exist_logits"],
                    pl_h,
                    ptr_h,
                    tid_h,
                    act_ev_h,
                    max_true_tracks=32,
                    exist_pos_weight=2.0,
                    trk_origin_logits=out.get("trk_origin_logits"),
                    trk_is_mu_logit=out.get("trk_is_mu_logit"),
                    pix_origin_act=ori_h,
                    pix_dom_pdg_act=pdg_h,
                    pix_parent_tid_act=ptid_h,
                    filter_vtx_trk=is_g741_siclean,
                )
            else:
                l_hung = compute_gen7_hungarian_track_slot_loss(
                    out["trk_mask_logits"],
                    out["trk_exist_logits"],
                    pl_h,
                    ptr_h,
                    tid_h,
                    act_ev_h,
                )
            l3_topo = l3_topo + 0.80 * l_hung

        # Gen7.4 / Gen7.4.1: Direct supervision on w_phys_logits (masked by per-cluster is_labeled_mc!)
        if (is_g74_uncollapse or is_g741_siclean) and "w_phys_logits" in out and "pix_dom_tid" in train_meta:
            wp_lg = out["w_phys_logits"].float()
            wp_tid = train_meta["pix_dom_tid"].long().to(dev)
            wp_ptid = train_meta["pix_parent_tid"].long().to(dev) if (is_g741_siclean and "pix_parent_tid" in train_meta) else None
            wp_ori = train_meta["pix_origin"].long().to(dev) if (is_g741_siclean and "pix_origin" in train_meta) else None
            wp_pdg = train_meta["pix_dom_pdg"].long().to(dev) if (is_g741_siclean and "pix_dom_pdg" in train_meta) else None
            if (
                "active_si_cl_idx" in out
                and "active_si_cl_mask" in out
                and int(out["active_si_cl_mask"].shape[0]) == int(wp_tid.shape[0])
            ):
                idx_wp = out["active_si_cl_idx"].long().to(dev)
                n_raw_wp = int(out["active_si_cl_mask"].shape[0])
                wp_tid = wp_tid.index_select(0, idx_wp)
                if wp_ptid is not None and int(wp_ptid.shape[0]) == n_raw_wp:
                    wp_ptid = wp_ptid.index_select(0, idx_wp)
                if wp_ori is not None and int(wp_ori.shape[0]) == n_raw_wp:
                    wp_ori = wp_ori.index_select(0, idx_wp)
                if wp_pdg is not None and int(wp_pdg.shape[0]) == n_raw_wp:
                    wp_pdg = wp_pdg.index_select(0, idx_wp)
            elif "active_si_cl_mask" in out and int(out["active_si_cl_mask"].shape[0]) == int(wp_tid.shape[0]):
                m_wp = out["active_si_cl_mask"].bool().to(dev)
                n_raw_wp = int(m_wp.shape[0])
                wp_tid = wp_tid[m_wp]
                if wp_ptid is not None and int(wp_ptid.shape[0]) == n_raw_wp:
                    wp_ptid = wp_ptid[m_wp]
                if wp_ori is not None and int(wp_ori.shape[0]) == n_raw_wp:
                    wp_ori = wp_ori[m_wp]
                if wp_pdg is not None and int(wp_pdg.shape[0]) == n_raw_wp:
                    wp_pdg = wp_pdg[m_wp]
            n_cl_wp = int(wp_lg.shape[0])
            if n_cl_wp > 0 and n_cl_wp == int(wp_tid.shape[0]):
                if "is_labeled_mc" in train_meta:
                    is_lab_wp = train_meta["is_labeled_mc"].bool().to(dev)
                    if "active_si_cl_ptr" in out and "active_si_ev_idx" in out:
                        ptr_wp = out["active_si_cl_ptr"].long().to(dev)
                        ev_map_wp = out["active_si_ev_idx"].long().to(dev)
                        cnt_wp = (ptr_wp[1:] - ptr_wp[:-1]).clamp_min(0)
                        cl_ev_wp = torch.repeat_interleave(ev_map_wp, cnt_wp, output_size=n_cl_wp)
                        wp_lab_m = is_lab_wp.index_select(0, cl_ev_wp).float()
                    elif "batch_cl_ptr" in obs_batch:
                        ptr_wp = obs_batch["batch_cl_ptr"].long().to(dev)
                        cnt_wp = (ptr_wp[1:] - ptr_wp[:-1]).clamp_min(0)
                        cl_ev_wp = torch.repeat_interleave(
                            torch.arange(bsz, dtype=torch.long, device=dev), cnt_wp, output_size=n_cl_wp
                        )
                        wp_lab_m = is_lab_wp.index_select(0, cl_ev_wp).float()
                    else:
                        wp_lab_m = torch.ones((n_cl_wp,), dtype=torch.float32, device=dev)
                else:
                    wp_lab_m = torch.ones((n_cl_wp,), dtype=torch.float32, device=dev)
                wp_cnt = wp_lab_m.sum()
                wp_has = (wp_cnt > 0.5).float()
                if (
                    is_g741_siclean
                    and wp_ptid is not None
                    and wp_ori is not None
                    and wp_pdg is not None
                    and int(wp_ptid.shape[0]) == n_cl_wp
                    and int(wp_ori.shape[0]) == n_cl_wp
                    and int(wp_pdg.shape[0]) == n_cl_wp
                ):
                    wp_tgt = compute_is_vtx_trk_mask(wp_tid, wp_ptid, wp_ori, wp_pdg).float()
                    pos_w12 = torch.tensor(12.0, dtype=torch.float32, device=dev)
                    wp_bce = F.binary_cross_entropy_with_logits(wp_lg, wp_tgt, pos_weight=pos_w12, reduction="none")
                    l3_topo = l3_topo + 0.80 * wp_has * (wp_bce * wp_lab_m).sum() / wp_cnt.clamp_min(1.0)
                else:
                    wp_tgt = (wp_tid > 0).float()
                    wp_bce = F.binary_cross_entropy_with_logits(wp_lg, wp_tgt, reduction="none")
                    l3_topo = l3_topo + 0.20 * wp_has * (wp_bce * wp_lab_m).sum() / wp_cnt.clamp_min(1.0)
        if l_nd_pv_aux is not None:
            l3_topo = l3_topo + l_nd_pv_aux

        # Direct Silicon Origin Supervision (5-class CE on valid 0..4 clusters; supports active-Si compaction!)
        if "cl_origin_logits" in out and "pix_origin" in train_meta:
            ori_lg = out["cl_origin_logits"].float()
            ori_tgt = train_meta["pix_origin"].long().to(dev)
            if (
                "active_si_cl_idx" in out
                and "active_si_cl_mask" in out
                and int(out["active_si_cl_mask"].shape[0]) == int(ori_tgt.shape[0])
            ):
                ori_tgt = ori_tgt.index_select(0, out["active_si_cl_idx"].long().to(dev))
            elif "active_si_cl_mask" in out and int(out["active_si_cl_mask"].shape[0]) == int(ori_tgt.shape[0]):
                ori_tgt = ori_tgt[out["active_si_cl_mask"]]
            n_cl_ori = int(ori_lg.shape[0])
            if n_cl_ori > 0 and n_cl_ori == int(ori_tgt.shape[0]):
                ori_m = ((ori_tgt >= 0) & (ori_tgt < 5)).float()
                ori_has = (ori_m.sum() > 0.5).float()
                ce_ori = F.cross_entropy(ori_lg, ori_tgt.clamp(0, 4), reduction="none")
                l3_topo = l3_topo + 0.25 * ori_has * (ce_ori * ori_m).sum() / ori_m.sum().clamp_min(1.0)

        # Direct Silicon Track-Embedding Cosine Supervision (vectorized, <=256 contiguous slice, zero sync!)
        if "cl_trk_emb" in out and "pix_dom_tid" in train_meta and "batch_cl_ptr" in obs_batch:
            trk_emb = out["cl_trk_emb"].float()
            dom_tid = train_meta["pix_dom_tid"].long().to(dev)
            if (
                "active_si_cl_idx" in out
                and "active_si_cl_mask" in out
                and int(out["active_si_cl_mask"].shape[0]) == int(dom_tid.shape[0])
            ):
                dom_tid = dom_tid.index_select(0, out["active_si_cl_idx"].long().to(dev))
            elif "active_si_cl_mask" in out and int(out["active_si_cl_mask"].shape[0]) == int(dom_tid.shape[0]):
                dom_tid = dom_tid[out["active_si_cl_mask"]]
            n_cl_emb = int(trk_emb.shape[0])
            if n_cl_emb >= 2 and n_cl_emb == int(dom_tid.shape[0]):
                cl_ptr = (
                    out["active_si_cl_ptr"].long().to(dev)
                    if "active_si_cl_ptr" in out
                    else obs_batch["batch_cl_ptr"].long().to(dev)
                )
                n_ev_ptr = int(cl_ptr.shape[0]) - 1
                if n_ev_ptr > 0:
                    counts_cl = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
                    cl_ev = torch.repeat_interleave(
                        torch.arange(n_ev_ptr, dtype=torch.long, device=dev),
                        counts_cl,
                        output_size=n_cl_emb,
                    )
                    sel_valid_s: torch.Tensor | None = None
                    is_vtx_s: torch.Tensor | None = None
                    if is_g74_uncollapse or is_g741_siclean:
                        # Gen7.4 / Gen7.4.1: Zero-sync stratified per-event contrastive sampling (<=256/ev, cap 4096)
                        is_vtx_emb: torch.Tensor | None = None
                        if (
                            is_g741_siclean
                            and "pix_parent_tid" in train_meta
                            and "pix_origin" in train_meta
                            and "pix_dom_pdg" in train_meta
                        ):
                            ptid_e = train_meta["pix_parent_tid"].long().to(dev)
                            ori_e = train_meta["pix_origin"].long().to(dev)
                            pdg_e = train_meta["pix_dom_pdg"].long().to(dev)
                            if (
                                "active_si_cl_idx" in out
                                and "active_si_cl_mask" in out
                                and int(out["active_si_cl_mask"].shape[0]) == int(ptid_e.shape[0])
                            ):
                                idx_e = out["active_si_cl_idx"].long().to(dev)
                                ptid_e = ptid_e.index_select(0, idx_e)
                                ori_e = ori_e.index_select(0, idx_e)
                                pdg_e = pdg_e.index_select(0, idx_e)
                            elif "active_si_cl_mask" in out and int(out["active_si_cl_mask"].shape[0]) == int(ptid_e.shape[0]):
                                m_e = out["active_si_cl_mask"].bool().to(dev)
                                ptid_e = ptid_e[m_e]
                                ori_e = ori_e[m_e]
                                pdg_e = pdg_e[m_e]
                            if int(ptid_e.shape[0]) == n_cl_emb and int(ori_e.shape[0]) == n_cl_emb and int(pdg_e.shape[0]) == n_cl_emb:
                                is_vtx_emb = compute_is_vtx_trk_mask(dom_tid, ptid_e, ori_e, pdg_e)

                        cap_g74 = 4096
                        per_ev_cap = min(256, max(16, cap_g74 // max(1, n_ev_ptr)))
                        if n_cl_emb > per_ev_cap:
                            starts_ev = torch.cumsum(counts_cl, dim=0) - counts_cl
                            rand_p = torch.rand((n_cl_emb,), device=dev, dtype=torch.float64)
                            if is_vtx_emb is not None:
                                # Prioritize is_vtx_trk clusters strictly ahead of clutter within every event!
                                s_key = cl_ev.to(torch.float64) * 4.0 + (~is_vtx_emb).to(torch.float64) * 2.0 + rand_p
                            else:
                                s_key = cl_ev.to(torch.float64) * 2.0 + rand_p
                            ord_c = torch.argsort(s_key)
                            ev_ord = cl_ev.index_select(0, ord_c)
                            rank_in_ev = torch.arange(n_cl_emb, device=dev, dtype=torch.long) - starts_ev.index_select(0, ev_ord)
                            keep_m = rank_in_ev < per_ev_cap
                            k_take = min(cap_g74, n_cl_emb, n_ev_ptr * per_ev_cap)
                            prio = (~keep_m).float() * 2.0 + torch.rand((n_cl_emb,), device=dev, dtype=torch.float32)
                            _, top_pos = torch.topk(prio, k=k_take, largest=False, sorted=False)
                            sel_idx = ord_c.index_select(0, top_pos)
                            sel_valid_s = keep_m.index_select(0, top_pos)
                            emb_s = F.normalize(trk_emb.index_select(0, sel_idx), dim=-1, eps=1e-6)
                            tid_s = dom_tid.index_select(0, sel_idx)
                            ev_s = cl_ev.index_select(0, sel_idx)
                            if is_vtx_emb is not None:
                                is_vtx_s = is_vtx_emb.index_select(0, sel_idx)
                        else:
                            emb_s = F.normalize(trk_emb, dim=-1, eps=1e-6)
                            tid_s = dom_tid
                            ev_s = cl_ev
                            is_vtx_s = is_vtx_emb
                    else:
                        cap = 2048 if is_g7_si else 256
                        if n_cl_emb > cap:
                            start = random.randint(0, n_cl_emb - cap)
                            sl = slice(start, start + cap)
                        else:
                            sl = slice(0, n_cl_emb)
                        emb_s = F.normalize(trk_emb[sl], dim=-1, eps=1e-6)
                        tid_s = dom_tid[sl]
                        ev_s = cl_ev[sl]
                    m_len = int(emb_s.shape[0])
                    cos_mat = torch.matmul(emb_s, emb_s.transpose(0, 1))
                    not_diag = ~torch.eye(m_len, dtype=torch.bool, device=dev)
                    same_ev_valid = (
                        (ev_s[:, None] == ev_s[None, :])
                        & not_diag
                        & (tid_s[:, None] > 0)
                        & (tid_s[None, :] > 0)
                    )
                    if sel_valid_s is not None:
                        same_ev_valid = same_ev_valid & sel_valid_s[:, None] & sel_valid_s[None, :]
                    if is_vtx_s is not None:
                        pos_m = (same_ev_valid & (tid_s[:, None] == tid_s[None, :]) & is_vtx_s[:, None] & is_vtx_s[None, :]).float()
                        neg_m = (same_ev_valid & (tid_s[:, None] != tid_s[None, :]) & (is_vtx_s[:, None] | is_vtx_s[None, :])).float()
                    else:
                        pos_m = (same_ev_valid & (tid_s[:, None] == tid_s[None, :])).float()
                        neg_m = (same_ev_valid & (tid_s[:, None] != tid_s[None, :])).float()
                    pos_cnt = pos_m.sum()
                    neg_cnt = neg_m.sum()
                    pos_loss = ((1.0 - cos_mat) * pos_m).sum() / pos_cnt.clamp_min(1.0)
                    neg_loss = (F.relu(cos_mat - 0.05) * neg_m).sum() / neg_cnt.clamp_min(1.0)
                    has_pos = (pos_cnt > 0.5).float()
                    has_neg = (neg_cnt > 0.5).float()
                    l3_topo = l3_topo + 0.40 * has_pos * (pos_loss + has_neg * neg_loss)
        if "varpred_all_per_evt" in out:
            l3_topo = l3_topo + 0.05 * out["varpred_all_per_evt"].float().mean()
        if "varpred_null_per_evt" in out:
            # Train H_null baseline surprise ruler strictly on light non-charm background!
            is_light_bg = ((~is_tau) & (charm_f < 0.5)).float()
            v_null = out["varpred_null_per_evt"].float()
            l3_topo = l3_topo + 0.10 * (v_null * is_light_bg).sum() / is_light_bg.sum().clamp_min(1.0)
        if "true_lcag_target" in train_meta:
            lcag_tgt = train_meta["true_lcag_target"].long().to(dev)
            l3_topo = l3_topo + F.cross_entropy(
                out["true_lcag_logits"].float().reshape(-1, 7),
                lcag_tgt.reshape(-1),
                ignore_index=-1,
            )
        if "sig44_label" in train_meta:
            is_lab = train_meta.get("is_labeled_mc", torch.ones((bsz,), dtype=torch.bool, device=dev)).float().to(dev)
            raw_y44 = train_meta["sig44_label"].long().to(dev)
            is_lab = is_lab * ((raw_y44 >= 0) & (raw_y44 < 44)).float()
            y44 = raw_y44.clamp(0, 43)
            ce44 = F.cross_entropy(out["sig44_logits"].float(), y44, reduction="none")
            l3_topo = l3_topo + 0.15 * (ce44 * is_lab).sum() / is_lab.sum().clamp_min(1.0)

        # Gen7.4.1 G741-B: Output-only mu_iso_aux_logit supervision (0.50 * BCE on has_inbore_muon & labeled & resolved!)
        tau_resolved_g741 = (y4 != 2) | tau_br_valid
        if is_g741_calib and "mu_iso_aux_logit" in out:
            has_semi_ch = (
                train_meta["has_semilep_charm_nu"].bool().to(dev)
                if "has_semilep_charm_nu" in train_meta
                else torch.zeros((bsz,), dtype=torch.bool, device=dev)
            )
            is_real_bore_mu = is_true_mu | has_semi_ch | rescued_tau_mu
            ib_aux_m = (has_mu_obs & is_lab_ev & tau_resolved_g741).float()
            ib_aux_cnt = ib_aux_m.sum()
            ib_aux_has = (ib_aux_cnt > 0.5).float()
            bce_mu_aux = F.binary_cross_entropy_with_logits(
                out["mu_iso_aux_logit"].float(), is_real_bore_mu.float(), reduction="none"
            )
            l3_topo = l3_topo + 0.50 * ib_aux_has * (bce_mu_aux * ib_aux_m).sum() / ib_aux_cnt.clamp_min(1.0)

        # Gen7.4.1 G741-C: Output-only cal_phys_aux_4 supervision (weight 0.15, masked by is_labeled_mc!)
        if is_g741_scint3d and "cal_phys_aux_4" in out:
            cpa4 = out["cal_phys_aux_4"].float()  # (B, 4)
            l_cpa = torch.zeros((), dtype=torch.float32, device=dev)
            if "true_n_pi0" in train_meta:
                n_pi0 = train_meta["true_n_pi0"].long().to(dev)
                m_pi0 = ((y4 != 2) & (n_pi0 >= 0) & is_lab_ev).float()
                cnt_pi0 = m_pi0.sum()
                sl1_pi0 = F.smooth_l1_loss(cpa4[:, 0], torch.log1p(n_pi0.clamp_min(0).float()), reduction="none")
                l_cpa = l_cpa + (cnt_pi0 > 0.5).float() * (sl1_pi0 * m_pi0).sum() / cnt_pi0.clamp_min(1.0)
            if "true_e_had_gev" in train_meta and e_vis_tgt is not None:
                e_had_c = train_meta["true_e_had_gev"].float().to(dev).clamp_min(0.0)
                had_frac_t = (e_had_c / (e_vis_tgt.clamp_min(0.0) + 1.0)).clamp(0.0, 1.5)
                m_hf = is_lab_ev.float()
                cnt_hf = m_hf.sum()
                sl1_hf = F.smooth_l1_loss(cpa4[:, 1], had_frac_t, reduction="none")
                l_cpa = l_cpa + (cnt_hf > 0.5).float() * (sl1_hf * m_hf).sum() / cnt_hf.clamp_min(1.0)
            if "true_pt_miss_gev" in train_meta:
                ptm_t = train_meta["true_pt_miss_gev"].float().to(dev).clamp_min(0.0)
                m_ptm = is_lab_ev.float()
                cnt_ptm = m_ptm.sum()
                sl1_ptm = F.smooth_l1_loss(cpa4[:, 2], torch.log1p(ptm_t), reduction="none")
                l_cpa = l_cpa + (cnt_ptm > 0.5).float() * (sl1_ptm * m_ptm).sum() / cnt_ptm.clamp_min(1.0)
            # [3] BCE vs is_nonbore_mu_tgt = is_true_mu & (~has_mu_obs), masked by (~has_mu_obs) & is_labeled_mc & tau_resolved
            is_nonbore_mu_tgt = is_true_mu & (~has_mu_obs)
            m_nbm = ((~has_mu_obs) & is_lab_ev & tau_resolved_g741).float()
            cnt_nbm = m_nbm.sum()
            bce_nbm = F.binary_cross_entropy_with_logits(cpa4[:, 3], is_nonbore_mu_tgt.float(), reduction="none")
            l_cpa = l_cpa + (cnt_nbm > 0.5).float() * (bce_nbm * m_nbm).sum() / cnt_nbm.clamp_min(1.0)
            l3_topo = l3_topo + 0.15 * l_cpa
        if self.enable_lupi_step and self.model.varsurprise is not None:
            has_si = obs_batch.get("has_si_obs", torch.zeros((bsz,), dtype=torch.bool, device=dev)).to(dev).bool()
            act_lupi_idx = torch.nonzero(has_si, as_tuple=False).squeeze(-1)
            if int(act_lupi_idx.shape[0]) > 0:
                act_obs = slice_obs_batch_for_lupi(obs_batch, act_lupi_idx)
                stripped_act = strip_silicon_observables(
                    act_obs,
                    gen7_anchor_routing=bool(getattr(self.model.cfg, "gen7_anchor_routing", False)),
                    gen74_elliptical_anchor=bool(getattr(self.model.cfg, "gen74_elliptical_anchor", False)),
                )
                spec_c = out.get("_cache_spec_out")
                pre_spec = (
                    {
                        k: (v.index_select(0, act_lupi_idx) if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz else v)
                        for k, v in spec_c.items()
                    }
                    if isinstance(spec_c, Mapping)
                    else None
                )
                with torch.amp.autocast(device_type=dev.type, dtype=eff_amp_dtype, enabled=use_amp):
                    out_stu = self.model(
                        stripped_act,
                        compute_lcag_logits=False,
                        _precomputed_spec_out=pre_spec,
                    )
                teacher_act = {
                    k: out[k].index_select(0, act_lupi_idx)
                    for k in ("st_h", "logits7", "v_pv_mm", "si_micro_target_5d")
                    if k in out
                }
                st_e_act = out["e_hat_grid"].detach().index_select(0, act_lupi_idx).float().sum(dim=(1, 3))
                l3_topo = l3_topo + 0.15 * self.model.varsurprise.compute_lupi_distillation_loss(
                    teacher_act,
                    out_stu,
                    st_e_act,
                    torch.ones((int(act_lupi_idx.shape[0]),), dtype=torch.bool, device=dev),
                )

        # Optional DINOv3 Gram anchoring on pre-fusion local tokens (F_si, st_h)
        if self.gram_teacher is not None and self.lambda_gram > 0.0:
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=eff_amp_dtype, enabled=use_amp):
                t_out = self.gram_teacher(obs_batch, compute_lcag_logits=False)
            l_gram = self.gram_loss(out["st_h"], t_out["st_h"])
            if "trk_feat" in out and "trk_feat" in t_out:
                l_gram = l_gram + self.gram_loss(out["trk_feat"], t_out["trk_feat"], out.get("trk_mask"))
            l3_topo = l3_topo + self.lambda_gram * l_gram

        losses_4 = torch.stack(
            [l0_rnla.clamp_min(1e-4), l1_vtx.clamp_min(1e-4), l2_kin.clamp_min(1e-4), l3_topo.clamp_min(1e-4)]
        )
        n_v2_final = torch.tensor(n_v2, dtype=torch.float32, device=dev)
        if n_v2_iso_t is not None:
            n_v2_final = torch.maximum(n_v2_final, n_v2_iso_t.to(dtype=torch.float32, device=dev))
        n_valid = torch.stack(
            [
                torch.tensor(float(bsz), dtype=torch.float32, device=dev),
                torch.tensor(n_v1, dtype=torch.float32, device=dev),
                n_v2_final,
                torch.tensor(float(bsz), dtype=torch.float32, device=dev),
            ]
        )
        return losses_4, n_valid, rnla_diag

    def train_step(
        self,
        obs_batch: Mapping[str, torch.Tensor],
        train_meta: Mapping[str, torch.Tensor],
        *,
        amp_dtype: torch.dtype | None = None,
        accum_steps: int = 1,
        is_accum_start: bool = True,
        is_accum_end: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Execute ONE single-backward O(1) Phase-1 micro-step / optimizer step (ZERO `.item()`/`.any()` sync!)."""
        assert_pure_observable_batch(obs_batch)
        accum_n = int(accum_steps)
        if accum_n < 1:
            raise ValueError(f"accum_steps must be >= 1, got {accum_n}")
        if accum_n > 1 and self.enable_late_sam:
            raise ValueError(
                "Gradient accumulation (accum_steps > 1) is incompatible with enable_late_sam=True; "
                "disable late PhysicsSAM or set --grad-accum 1."
            )

        dev = next(self.model.parameters()).device
        eff_amp_dtype = amp_dtype if amp_dtype is not None else self.amp_dtype
        use_amp = (eff_amp_dtype in (torch.float16, torch.bfloat16)) and (dev.type == "cuda")
        use_scaler = use_amp and (eff_amp_dtype == torch.float16) and self.scaler.is_enabled()

        need_lupi_cache = self.enable_lupi_step and (self.model.varsurprise is not None)
        if is_accum_start:
            self.optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=dev.type, dtype=eff_amp_dtype, enabled=use_amp):
            out = self.model(
                obs_batch,
                _return_encoder_cache=need_lupi_cache,
            )
        losses_4, n_valid, _ = self.compute_four_losses(out, obs_batch, train_meta, amp_dtype=eff_amp_dtype)
        if self.famo_macro_step and accum_n > 1:
            if is_accum_start:
                self._famo_accum_num.zero_()
                self._famo_accum_den.zero_()
            total_loss, famo_diag = self.famo.compute_weighted_loss(losses_4, n_valid)
            with torch.no_grad():
                fin_m = torch.isfinite(losses_4.detach())
                nv_raw = n_valid.detach().float()
                nv_f = torch.where(fin_m, nv_raw, torch.zeros_like(nv_raw))
                l4_det = torch.where(fin_m, losses_4.detach().float(), torch.zeros_like(nv_raw))
                self._famo_accum_num.add_(l4_det * nv_f)
                self._famo_accum_den.add_(nv_f)
            if is_accum_end:
                famo_diag = self.famo.update_from_macro_stats(self._famo_accum_num, self._famo_accum_den)
        else:
            total_loss, famo_diag = self.famo(losses_4, n_valid)
        scaled_loss = total_loss / float(accum_n) if accum_n > 1 else total_loss

        step_skipped = False
        sam_active = self.enable_late_sam and (self.step_count >= self.sam_start_step)
        if sam_active:
            # Because e_w = rho * g / ||g|| is exact scale-invariant ((S*g)/||S*g|| == g/||g||),
            # do NOT call scaler.unscale_(opt) on SAM step 1! PhysicsSAM.first_step() guards
            # non-finite total_norm / grads with zeros (zero host sync, zero NaN corruption).
            if use_scaler:
                self.scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            # Freeze FAMO weights & EMA scales from step 1 so SAM's perturbed weights NEVER corrupt FAMO state!
            w_fixed = famo_diag["famo_weights"].detach()
            scale_fixed = famo_diag["famo_ema_loss"].detach().clamp_min(1e-4)
            self.sam.first_step()
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=eff_amp_dtype, enabled=use_amp):
                out2 = self.model(
                    obs_batch,
                    _return_encoder_cache=need_lupi_cache,
                )
            losses_4_2, n_valid_2, _ = self.compute_four_losses(
                out2, obs_batch, train_meta, amp_dtype=eff_amp_dtype, update_prior=False
            )
            active_2 = (n_valid_2 >= self.famo.min_valid_count).float()
            total_loss_2 = ((w_fixed / scale_fixed) * losses_4_2 * active_2).sum()
            if use_scaler:
                self.scaler.scale(total_loss_2).backward()
                self.scaler.unscale_(self.optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.sam.restore_weights()
                if torch.isfinite(total_norm):
                    prev_scale = float(self.scaler.get_scale())
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    cur_scale = float(self.scaler.get_scale())
                    step_skipped = cur_scale < prev_scale
                    if cur_scale > 8192.0:
                        self.scaler.update(8192.0)
                else:
                    step_skipped = True
                    self.optimizer.zero_grad(set_to_none=True)
                    self.nonfinite_grad_skips += 1
                    self.scaler.update(max(1.0, float(self.scaler.get_scale()) * 0.5))
            else:
                total_loss_2.backward()
                total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                self.sam.restore_weights()
                if torch.isfinite(total_norm):
                    self.optimizer.step()
                else:
                    step_skipped = True
                    self.optimizer.zero_grad(set_to_none=True)
                    self.nonfinite_grad_skips += 1
                    if self.nonfinite_grad_skips <= 20 or (self.nonfinite_grad_skips % 10 == 0):
                        print(
                            f"[WARN][Phase1] Skipping SAM optimizer step at step={self.step_count}: "
                            f"non-finite grad norm (skips={self.nonfinite_grad_skips}).",
                            flush=True,
                        )
        else:
            if use_scaler:
                self.scaler.scale(scaled_loss).backward()
                if is_accum_end:
                    self.scaler.unscale_(self.optimizer)
                    total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    if torch.isfinite(total_norm):
                        prev_scale = float(self.scaler.get_scale())
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        cur_scale = float(self.scaler.get_scale())
                        step_skipped = cur_scale < prev_scale
                        if cur_scale > 8192.0:
                            self.scaler.update(8192.0)
                    else:
                        step_skipped = True
                        self.optimizer.zero_grad(set_to_none=True)
                        self.nonfinite_grad_skips += 1
                        self.scaler.update(max(1.0, float(self.scaler.get_scale()) * 0.5))
            else:
                scaled_loss.backward()
                if is_accum_end:
                    total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    if torch.isfinite(total_norm):
                        self.optimizer.step()
                    else:
                        step_skipped = True
                        self.optimizer.zero_grad(set_to_none=True)
                        self.nonfinite_grad_skips += 1
                        if self.nonfinite_grad_skips <= 20 or (self.nonfinite_grad_skips % 10 == 0):
                            print(
                                f"[WARN][Phase1] Skipping optimizer step at step={self.step_count}: "
                                f"non-finite grad norm (skips={self.nonfinite_grad_skips}).",
                                flush=True,
                            )

        if is_accum_end:
            self.step_count += 1
            self.scheduler.step(self.step_count)
            self.scheduler.last_step = self.step_count
        self.last_step_skipped = bool(step_skipped)
        ret: dict[str, torch.Tensor] = {
            "total_loss": total_loss.detach(),
            "losses_4": losses_4.detach(),
            "famo_weights": famo_diag["famo_weights"],
        }
        if "moe_gate_mean" in out:
            ret["moe_gate_mean"] = out["moe_gate_mean"].detach()
        return ret


@torch.no_grad()
def greedy_model_soup(
    state_dicts: Sequence[Mapping[str, torch.Tensor]],
    eval_fn: Any,
) -> dict[str, torch.Tensor]:
    """Greedy Model Soup across independent cooldown checkpoints of the same family."""
    if not state_dicts:
        raise ValueError("greedy_model_soup requires at least one state_dict.")
    scores = [float(eval_fn(sd)) for sd in state_dicts]
    order = sorted(range(len(state_dicts)), key=lambda i: scores[i], reverse=True)
    soup = copy.deepcopy(dict(state_dicts[order[0]]))
    best_score = scores[order[0]]
    k = 1
    for idx in order[1:]:
        cand = {
            name: (soup[name].float() * k + state_dicts[idx][name].float()) / (k + 1)
            if soup[name].is_floating_point()
            else soup[name]
            for name in soup
        }
        cand = {name: cand[name].to(soup[name].dtype) for name in soup}
        sc = float(eval_fn(cand))
        if sc > best_score:
            soup = cand
            best_score = sc
            k += 1
    return soup


def _seed_everything(seed: int) -> None:
    s = int(seed)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _capture_rng_state(dev: torch.device) -> dict[str, Any]:
    cuda_state = None
    if dev.type == "cuda" and torch.cuda.is_available():
        cuda_state = torch.cuda.get_rng_state(dev).cpu()
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state().cpu(),
        "cuda": cuda_state,
    }


def _restore_rng_state(
    rng_state: Mapping[str, Any] | None,
    *,
    dev: torch.device,
    fallback_seed: int,
    start_epoch: int,
) -> None:
    if isinstance(rng_state, Mapping):
        py_s = rng_state.get("python")
        if py_s is not None:
            random.setstate(py_s)
        np_s = rng_state.get("numpy")
        if np_s is not None:
            np.random.set_state(np_s)
        th_s = rng_state.get("torch")
        if isinstance(th_s, torch.Tensor):
            torch.set_rng_state(th_s.to(device="cpu", dtype=torch.uint8))
        cu_s = rng_state.get("cuda")
        if dev.type == "cuda" and torch.cuda.is_available() and isinstance(cu_s, torch.Tensor):
            torch.cuda.set_rng_state(cu_s.to(device="cpu", dtype=torch.uint8), dev)
    elif start_epoch > 0:
        _seed_everything(int(fallback_seed) + 10007 * int(start_epoch))


def _collate_phase1_varlen(
    batch: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]] | _PrecollatedGen6Batch,
) -> tuple[Any, dict[str, torch.Tensor]]:
    return collate_gen6_r3_varlen(batch, return_meta=True, scatter_cal_grid=False)


def _to_device_dict(d: Mapping[str, Any], dev: torch.device) -> dict[str, Any]:
    # Synchronous H2D (non_blocking=False) avoids the H100 NVL torch=2.7.1+cu125 + triton=3.3.1
    # async H2D race with compiled si_encoder (6-arm bisect 1614069/1614081/1614085; <0.05% PCIe overhead).
    return {k: (v.to(dev, non_blocking=False) if isinstance(v, torch.Tensor) else v) for k, v in d.items()}


def _materialize_phase1_metrics(step_out: Mapping[str, torch.Tensor]) -> dict[str, Any]:
    out: dict[str, Any] = {
        "total_loss": float(step_out["total_loss"].detach().cpu()),
        "losses_4": [float(x) for x in step_out["losses_4"].detach().cpu().tolist()],
        "famo_weights": [float(x) for x in step_out["famo_weights"].detach().cpu().tolist()],
    }
    if "moe_gate_mean" in step_out:
        out["moe_gate_mean"] = [float(x) for x in step_out["moe_gate_mean"].detach().cpu().tolist()]
    return out


def _gpu_peak_mb(dev: torch.device) -> float:
    if dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(dev)) / (1024.0 ** 2)
    return 0.0


def _log_phase1_progress(
    *,
    tag: str,
    epoch: int,
    n_epochs: int,
    step: int,
    total_steps: int,
    lr: float,
    evt_per_s: float,
    metrics: Mapping[str, Any],
    dev: torch.device,
) -> None:
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    l4 = metrics.get("losses_4", [])
    fw = metrics.get("famo_weights", [])
    mg = metrics.get("moe_gate_mean", [])
    l4_s = ",".join(f"{float(x):.4f}" for x in l4)
    fw_s = ",".join(f"{float(x):.3f}" for x in fw)
    mg_part = f" moe=[{','.join(f'{float(x):.3f}' for x in mg)}]" if mg else ""
    print(
        f"[{ts}] [Phase1/{tag}] ep={epoch + 1}/{max(1, n_epochs)} "
        f"step={step}/{total_steps} lr={lr:.3e} evt/s={evt_per_s:.1f} "
        f"total={float(metrics.get('total_loss', 0.0)):.4f} "
        f"l4=[{l4_s}] famo=[{fw_s}]{mg_part} gpu_peak_mb={_gpu_peak_mb(dev):.1f}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pinpoint-Gen6 Phase-1 WSD Streaming + K=5 OOF Cooldown CLI")
    p.add_argument("--config", type=str, required=True, help="Path to Gen6 YAML config.")
    p.add_argument("--signoff", "--signoff-json", dest="signoff", type=str, default=None, help="Path to pre_train_audit_signoff.json (MANDATORY unless --smoke-test-only).")
    p.add_argument("--smoke-test-only", action="store_true", help="Local unit-test smoke mode only.")
    p.add_argument("--train-shards", type=str, nargs="*", default=None, help="Stage-1A Gen6-Train (r in 0..9) mmap shard directories.")
    p.add_argument("--cooldown-shards", type=str, nargs="*", default=None, help="Optional Stage-1B OOF cooldown mmap shard directories (defaults to --train-shards).")
    p.add_argument("--pretrain-ckpt", type=str, default=None, help="Optional Phase-0C checkpoint for warm-start & Gram teacher.")
    p.add_argument("--resume", type=str, default=None, help="Optional Phase-1 checkpoint to resume.")
    p.add_argument("--out-dir", "--output-dir", dest="output_dir", type=str, default="/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/phase1")
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--device", type=str, default="cuda:0")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation micro-batches per optimizer step (>= 1).")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--log-every", type=int, default=200, help="Sync & print progress every N steps (and at epoch end).")
    p.add_argument("--epochs-stable", type=int, default=None, help="Override schedule_wsd.phase1a_stable.epochs.")
    p.add_argument("--epochs-cooldown", type=int, default=None, help="Override schedule_wsd.phase1b_cooldown.epochs.")
    p.add_argument("--grad-clip", type=float, default=None, help="Override optimizer.grad_clip_norm.")
    sam_grp = p.add_mutually_exclusive_group()
    sam_grp.add_argument("--enable-late-sam", dest="enable_late_sam", action="store_true", default=None, help="Force-enable late PhysicsSAM (overrides YAML).")
    sam_grp.add_argument("--disable-late-sam", dest="enable_late_sam", action="store_false", help="Force-disable late PhysicsSAM (overrides YAML).")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--enable-lupi-step", action="store_true")
    p.add_argument(
        "--regime-oversample",
        action="store_true",
        help="Enable pure-observable RegimeObservableOversampler (Front30 3x, InBore 1.5x; preserves exact Bayes posterior).",
    )
    p.add_argument("--allow-config-mismatch", action="store_true", help="Allow --resume even if checkpoint config_sha256 differs.")
    return p


def _all_model_params_finite(model: nn.Module) -> bool:
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point() and not bool(torch.isfinite(p).all().item()):
                return False
    return True


def _save_phase1_checkpoint(
    path: Path,
    *,
    step: int,
    cfg: Gen6Config,
    model: PinpointGen6UnifiedNet,
    trainer: Phase1WSDTrainer,
    last_metrics: Mapping[str, Any],
    stage: str,
    epoch: int = -1,
    ema_state: Mapping[str, torch.Tensor] | None = None,
    ema_updates: int = 0,
) -> str:
    loss_val = float(last_metrics.get("total_loss", 0.0)) if last_metrics else 0.0
    if not math.isfinite(loss_val) or not _all_model_params_finite(model):
        print(
            f"[WARN][Phase1] Refusing to overwrite {path}: non-finite model weights or total_loss={loss_val}!",
            flush=True,
        )
        return str(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    dev = next(model.parameters()).device
    payload: dict[str, Any] = {
        "stage": stage,
        "epoch": int(epoch),
        "step": int(step),
        "config_sha256": cfg.config_sha256(),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": trainer.optimizer.state_dict(),
        "scheduler_state_dict": trainer.scheduler.state_dict(),
        "famo_state_dict": trainer.famo.state_dict(),
        "rng_state": _capture_rng_state(dev),
        "ema_state": (
            {k: v.detach().cpu() for k, v in ema_state.items()}
            if ema_state is not None
            else None
        ),
        "ema_updates": int(ema_updates),
        "last_metrics": dict(last_metrics),
    }
    if trainer.scaler.is_enabled():
        payload["scaler_state_dict"] = trainer.scaler.state_dict()
    stage_dir: str | None = None
    cand_tmp = os.environ.get("TMPDIR")
    if cand_tmp and os.path.isdir(cand_tmp) and os.access(cand_tmp, os.W_OK | os.X_OK):
        try:
            if os.stat(cand_tmp).st_dev != os.stat(path.parent).st_dev:
                stage_dir = cand_tmp
        except OSError:
            stage_dir = None
    local_tmp: Path | None = None
    try:
        if stage_dir is not None:
            fd, ltmp_str = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=stage_dir)
            os.close(fd)
            local_tmp = Path(ltmp_str)
            torch.save(payload, local_tmp)
            expected_bytes = local_tmp.stat().st_size
            last_exc: Exception | None = None
            for attempt in range(3):
                try:
                    tmp_path.unlink(missing_ok=True)
                    shutil.copyfile(local_tmp, tmp_path)
                    got_bytes = tmp_path.stat().st_size
                    if got_bytes != expected_bytes:
                        raise OSError(f"Short checkpoint copy to {tmp_path}: {got_bytes} != {expected_bytes} bytes")
                    os.replace(tmp_path, path)
                    last_exc = None
                    break
                except (OSError, RuntimeError) as exc:
                    last_exc = exc
                    tmp_path.unlink(missing_ok=True)
                    if attempt < 2:
                        time.sleep(1.0 * (attempt + 1))
                except BaseException:
                    tmp_path.unlink(missing_ok=True)
                    raise
            if last_exc is not None:
                raise last_exc
        else:
            try:
                torch.save(payload, tmp_path)
                os.replace(tmp_path, path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                raise
    finally:
        if local_tmp is not None:
            local_tmp.unlink(missing_ok=True)
    return str(path)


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

        # Parse YAML optimizer & WSD schedule sections (CLI flags override ONLY when explicitly supplied!)
        opt_cfg = raw_yaml.get("optimizer", {}) if isinstance(raw_yaml.get("optimizer"), Mapping) else {}
        sched_cfg = raw_yaml.get("schedule_wsd", {}) if isinstance(raw_yaml.get("schedule_wsd"), Mapping) else {}
        p1a_cfg = sched_cfg.get("phase1a_stable", {}) if isinstance(sched_cfg.get("phase1a_stable"), Mapping) else {}
        p1b_cfg = sched_cfg.get("phase1b_cooldown", {}) if isinstance(sched_cfg.get("phase1b_cooldown"), Mapping) else {}

        epochs_stable = int(args.epochs_stable) if args.epochs_stable is not None else int(p1a_cfg.get("epochs", 5))
        epochs_cooldown = int(args.epochs_cooldown) if args.epochs_cooldown is not None else int(p1b_cfg.get("epochs", 4))
        grad_clip_norm = float(args.grad_clip) if args.grad_clip is not None else float(opt_cfg.get("grad_clip_norm", 5.0))
        enable_late_sam = (
            bool(args.enable_late_sam)
            if args.enable_late_sam is not None
            else bool(p1b_cfg.get("enable_late_physics_sam", False))
        )
        sam_start_frac = float(p1b_cfg.get("sam_start_frac", 0.85))
        sam_rho = float(p1b_cfg.get("sam_rho", 0.05))
        warmup_frac = float(p1a_cfg.get("warmup_frac", 0.05))
        decay_shape = str(p1b_cfg.get("decay_shape", "cosine_to_0p02"))
        save_stable_ckpt = bool(p1a_cfg.get("save_stable_ckpt", False))
        ema_last_epochs = int(p1b_cfg.get("ema_weights_last_epochs", 0))
        log_every = max(0, int(args.log_every))
        grad_accum = int(args.grad_accum)
        if grad_accum < 1:
            raise ValueError(f"--grad-accum must be >= 1, got {grad_accum}")
        if grad_accum > 1 and enable_late_sam:
            raise ValueError(
                "--grad-accum > 1 is incompatible with enable_late_sam=True; "
                "pass --disable-late-sam or use --grad-accum 1."
            )

        model = PinpointGen6UnifiedNet(cfg).to(dev)
        gram_teacher: PinpointGen6UnifiedNet | None = None
        if args.pretrain_ckpt is not None and Path(args.pretrain_ckpt).is_file():
            p_ckpt = torch.load(args.pretrain_ckpt, map_location=dev, weights_only=False)
            sd = p_ckpt["model_state_dict"] if isinstance(p_ckpt, dict) and "model_state_dict" in p_ckpt else p_ckpt
            model_sd = model.state_dict()
            filtered_sd: dict[str, torch.Tensor] = {}
            shape_skipped: list[str] = []
            for k, v in sd.items():
                if k in model_sd:
                    if tuple(v.shape) == tuple(model_sd[k].shape):
                        filtered_sd[k] = v
                    else:
                        shape_skipped.append(
                            f"{k}: ckpt={tuple(v.shape)} vs model={tuple(model_sd[k].shape)}"
                        )
                else:
                    # Keep unexpected keys so load_state_dict(strict=False) preserves exact reporting
                    filtered_sd[k] = v
            incompat = model.load_state_dict(filtered_sd, strict=False)
            if shape_skipped or incompat.missing_keys or incompat.unexpected_keys:
                matched_n = len(filtered_sd) - len(incompat.unexpected_keys)
                print(
                    f"[Phase1] Loaded --pretrain-ckpt {args.pretrain_ckpt} "
                    f"(matched={matched_n}, shape_skipped={len(shape_skipped)}, "
                    f"missing={len(incompat.missing_keys)}, unexpected={len(incompat.unexpected_keys)})",
                    flush=True,
                )
                for desc in shape_skipped:
                    print(f"  [Phase1] Skipped shape-mismatched pretrain key: {desc}", flush=True)
            gram_teacher = copy.deepcopy(model).eval()

        cmos_diff_aug_prob = float(getattr(cfg, "gen75_cmos_diff_aug_prob", 0.0))
        augmentor = (
            DiffCMOSSensorAugmentor().to(dev)
            if (cfg.enable_diffsensor_fullpix_bridge or cmos_diff_aug_prob > 0.0)
            else None
        )

        n_epochs = max(0, epochs_stable) + max(0, epochs_cooldown)
        ds_stable: Gen6MmapR3Dataset | None = None
        ds_cooldown: Gen6MmapR3Dataset | None = None
        sampler_stable: RegimeObservableOversampler | None = None
        sampler_cooldown: RegimeObservableOversampler | None = None
        if args.train_shards:
            ds_stable = Gen6MmapR3Dataset(
                args.train_shards,
                include_truth=True,
                gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
            )
            ds_cooldown = (
                Gen6MmapR3Dataset(
                    args.cooldown_shards,
                    include_truth=True,
                    gen7_anchor_routing=bool(getattr(cfg, "gen7_anchor_routing", False)),
                    gen7_spec_mode=str(getattr(cfg, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
                    gen74_elliptical_anchor=bool(getattr(cfg, "gen74_elliptical_anchor", False)),
                )
                if args.cooldown_shards
                else ds_stable
            )
            if bool(args.regime_oversample):
                f30_mult = 2.0 if bool(getattr(cfg, "gen7_anchor_routing", False)) else 3.0
                sampler_stable = RegimeObservableOversampler(ds_stable, front30_mult=f30_mult, seed=int(args.seed))
                sampler_cooldown = (
                    RegimeObservableOversampler(ds_cooldown, front30_mult=f30_mult, seed=int(args.seed) + 17)
                    if ds_cooldown is not ds_stable
                    else sampler_stable
                )
                len_stable = len(sampler_stable)
                len_cool = len(sampler_cooldown)
            else:
                len_stable = len(ds_stable)
                len_cool = len(ds_cooldown)
            bsz_train = int(args.batch_size)
            drop_last_stable = len_stable >= bsz_train
            drop_last_cool = len_cool >= bsz_train
            n_micro_stable = (
                max(1, len_stable // bsz_train)
                if drop_last_stable
                else max(1, (len_stable + bsz_train - 1) // bsz_train)
            )
            n_micro_cool = (
                max(1, len_cool // bsz_train)
                if drop_last_cool
                else max(1, (len_cool + bsz_train - 1) // bsz_train)
            )
            steps_ep_stable = max(1, (n_micro_stable + grad_accum - 1) // grad_accum)
            steps_ep_cool = max(1, (n_micro_cool + grad_accum - 1) // grad_accum)
            stable_steps = max(0, epochs_stable) * steps_ep_stable
            cool_steps = max(0, epochs_cooldown) * steps_ep_cool
            total_steps = max(1, stable_steps + cool_steps)
        else:
            drop_last_stable = False
            drop_last_cool = False
            steps_per_ep = int(args.max_steps) if args.max_steps is not None else (2 if args.smoke_test_only else 1)
            stable_steps = max(0, epochs_stable) * steps_per_ep
            cool_steps = max(0, epochs_cooldown) * steps_per_ep
            total_steps = max(1, stable_steps + cool_steps)

        if args.max_steps is not None:
            total_steps = min(total_steps, int(args.max_steps))

        if epochs_cooldown > 0:
            stable_frac = max(0.0, min(1.0 - warmup_frac, float(stable_steps) / float(max(1, stable_steps + cool_steps)) - warmup_frac))
        else:
            stable_frac = max(0.0, 1.0 - warmup_frac)

        regime_oversample_mults: tuple[float, float, float, float] | None = None
        if args.train_shards and bool(args.regime_oversample) and sampler_stable is not None:
            regime_oversample_mults = (
                float(sampler_stable.front30_mult),
                float(sampler_stable.interm_mult),
                float(sampler_stable.scintonly_mult),
                float(sampler_stable.inbore_mult),
            )
        trainer = Phase1WSDTrainer(
            model,
            cfg,
            total_steps=total_steps,
            gram_teacher=gram_teacher,
            enable_late_sam=enable_late_sam,
            sam_start_frac=sam_start_frac,
            sam_rho=sam_rho,
            grad_clip_norm=grad_clip_norm,
            enable_lupi_step=bool(args.enable_lupi_step),
            amp_dtype=amp_dtype,
            optimizer_cfg=opt_cfg,
            warmup_frac=warmup_frac,
            stable_frac=stable_frac,
            decay_shape=decay_shape,
            regime_oversample_mults=regime_oversample_mults,
        )

        start_epoch = 0
        last_completed_epoch = -1
        last_metrics: dict[str, Any] = {}
        ema_state: dict[str, torch.Tensor] | None = None
        ema_updates = 0
        ema_decay = float(p1b_cfg.get("ema_decay", 0.995))
        if not (0.0 < ema_decay < 1.0):
            raise ValueError(f"ema_decay must be in (0, 1), got {ema_decay}")
        ema_start_epoch = max(0, n_epochs - ema_last_epochs) if ema_last_epochs > 0 else n_epochs
        if args.resume is not None and Path(args.resume).is_file():
            ckpt = torch.load(args.resume, map_location=dev, weights_only=False)
            ckpt_sha = ckpt.get("config_sha256")
            cur_sha = cfg.config_sha256()
            if ckpt_sha is not None and str(ckpt_sha) != cur_sha and not bool(args.allow_config_mismatch):
                raise ValueError(
                    f"Phase-1 --resume config_sha256 mismatch: checkpoint={ckpt_sha} vs current={cur_sha}. "
                    "Pass --allow-config-mismatch only if intentionally resuming across modified configs."
                )
            model.load_state_dict(ckpt["model_state_dict"])
            if "optimizer_state_dict" in ckpt:
                trainer.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
            resumed_step = int(ckpt.get("step", 0))
            trainer.step_count = resumed_step
            last_completed_epoch = int(ckpt.get("epoch", -1))
            start_epoch = max(0, last_completed_epoch + 1)
            if "scheduler_state_dict" in ckpt:
                sd_sched = ckpt["scheduler_state_dict"]
                if (
                    int(sd_sched.get("total_steps", -1)) == total_steps
                    and int(sd_sched.get("decay_start_step", -1)) == trainer.scheduler.decay_start_step
                ):
                    trainer.scheduler.load_state_dict(sd_sched)
                else:
                    saved_base = sd_sched.get("base_lrs")
                    if isinstance(saved_base, (list, tuple)) and len(saved_base) == len(trainer.optimizer.param_groups):
                        trainer.scheduler.base_lrs = [float(x) for x in saved_base]
                trainer.scheduler.step(resumed_step)
                trainer.scheduler.last_step = resumed_step
            if "famo_state_dict" in ckpt:
                trainer.famo.load_state_dict(ckpt["famo_state_dict"])
            if "scaler_state_dict" in ckpt and trainer.scaler.is_enabled():
                trainer.scaler.load_state_dict(ckpt["scaler_state_dict"])
                if trainer.scaler.get_scale() > 8192.0:
                    if getattr(trainer.scaler, "_scale", None) is not None:
                        trainer.scaler.update(8192.0)
                    else:
                        trainer.scaler._init_scale = 8192.0
            if start_epoch <= ema_start_epoch:
                ema_state = None
                ema_updates = 0
            elif ckpt.get("ema_state") is not None:
                ema_state = {k: v.to(dev) for k, v in ckpt["ema_state"].items()}
                ema_updates = int(ckpt.get("ema_updates", 0))
            else:
                ema_state = None
                ema_updates = 0
            if isinstance(ckpt.get("last_metrics"), Mapping):
                last_metrics = dict(ckpt["last_metrics"])
            _restore_rng_state(
                ckpt.get("rng_state"),
                dev=dev,
                fallback_seed=int(args.seed),
                start_epoch=start_epoch,
            )

        # Selective torch.compile on static-shape hot sub-modules (after deepcopy & --resume load_state_dict!)
        compiled_submods = maybe_compile_gen6_submodules(model, cfg, dev)
        if compiled_submods:
            print(f"[Phase1] Selectively compiled sub-modules: {compiled_submods}", flush=True)

        model.train()
        out_dir = Path(args.output_dir)
        existing_stable = out_dir / "stage1a_stable.pt"
        stable_ckpt_path: str | None = (
            str(existing_stable)
            if (args.train_shards and save_stable_ckpt and existing_stable.is_file())
            else None
        )
        latest_ckpt_path: str | None = None
        ema_f32_dst: list[torch.Tensor] = []
        ema_f32_src: list[torch.Tensor] = []
        ema_float_cast_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        ema_other_pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
        ema_pairs_ready = False
        cmos_noise_aug_prob = float(getattr(cfg, "gen75_cmos_noise_aug_prob", 0.0))
        last_step_out: dict[str, torch.Tensor] | None = None
        logged_step = -1

        if ds_stable is not None:
            n_workers = int(args.num_workers)
            loader_common: dict[str, Any] = {
                "batch_size": int(args.batch_size),
                "num_workers": n_workers,
                # Disable pinned-memory async staging to prevent H100 NVL cu125 + triton 3.3.1 H2D race (bisect 1614085).
                "pin_memory": False,
                "persistent_workers": (n_workers > 0),
                "collate_fn": _collate_phase1_varlen,
            }
            if n_workers > 0:
                loader_common["prefetch_factor"] = 2

            loader_stable: DataLoader | None = None
            loader_cooldown: DataLoader | None = None
            cur_loader: DataLoader | None = None
            win_t0 = time.perf_counter()
            win_events = 0

            for ep in range(start_epoch, n_epochs):
                if args.max_steps is not None and trainer.step_count >= int(args.max_steps):
                    break
                if ep < epochs_stable or ds_cooldown is None or ds_cooldown is ds_stable:
                    if sampler_stable is not None:
                        sampler_stable.set_epoch(ep)
                    if loader_stable is None:
                        if sampler_stable is not None:
                            loader_stable = DataLoader(
                                ds_stable,
                                sampler=sampler_stable,
                                shuffle=False,
                                drop_last=drop_last_stable,
                                **loader_common,
                            )
                        else:
                            loader_stable = DataLoader(
                                ds_stable,
                                shuffle=True,
                                drop_last=drop_last_stable,
                                **loader_common,
                            )
                    cur_loader = loader_stable
                else:
                    if loader_stable is not None:
                        loader_stable = None
                    if sampler_cooldown is not None:
                        sampler_cooldown.set_epoch(ep)
                    if loader_cooldown is None:
                        if sampler_cooldown is not None:
                            loader_cooldown = DataLoader(
                                ds_cooldown,
                                sampler=sampler_cooldown,
                                shuffle=False,
                                drop_last=drop_last_cool,
                                **loader_common,
                            )
                        else:
                            loader_cooldown = DataLoader(
                                ds_cooldown,
                                shuffle=True,
                                drop_last=drop_last_cool,
                                **loader_common,
                            )
                    cur_loader = loader_cooldown

                ep_hit_max_steps = False
                ep_last_step_out: dict[str, torch.Tensor] | None = None
                n_micro_ep = len(cur_loader)
                cur_accum_window = grad_accum
                for mb_idx, (obs_b, meta_b) in enumerate(cur_loader):
                    if args.max_steps is not None and trainer.step_count >= int(args.max_steps):
                        ep_hit_max_steps = True
                        break
                    is_accum_start = (mb_idx % grad_accum) == 0
                    is_last_mb = (mb_idx + 1) == n_micro_ep
                    is_accum_end = ((mb_idx + 1) % grad_accum == 0) or is_last_mb
                    if is_accum_start:
                        cur_accum_window = min(grad_accum, n_micro_ep - mb_idx)

                    bsz_cur = int(obs_b["o_route"].shape[0])
                    obs_dev = _to_device_dict(obs_b, dev)
                    if augmentor is not None and (
                        cfg.enable_diffsensor_fullpix_bridge
                        or cmos_diff_aug_prob >= 1.0
                        or random.random() < cmos_diff_aug_prob
                    ):
                        with torch.no_grad():
                            obs_dev = augmentor(obs_dev, sigma_target_um=getattr(cfg, "diffsensor_sigma_um", None))
                    meta_dev = _to_device_dict(meta_b, dev)
                    if cmos_noise_aug_prob > 0.0 and random.random() < cmos_noise_aug_prob:
                        dr_aug = random.uniform(0.0, 2e-5)
                        nhot_aug = random.randint(0, 12)
                        obs_dev, meta_dev = inject_pixdark_and_hot_columns_with_meta(
                            obs_dev,
                            meta_dev,
                            dark_rate=dr_aug,
                            n_hot_columns=nhot_aug,
                            random_hot_cols=True,
                        )
                    step_out = trainer.train_step(
                        obs_dev,
                        meta_dev,
                        amp_dtype=amp_dtype,
                        accum_steps=cur_accum_window,
                        is_accum_start=is_accum_start,
                        is_accum_end=is_accum_end,
                    )
                    last_step_out = step_out
                    ep_last_step_out = step_out
                    win_events += bsz_cur

                    if is_accum_end and (not trainer.last_step_skipped) and ema_last_epochs > 0 and ep >= ema_start_epoch:
                        with torch.no_grad():
                            if ema_state is None:
                                sd_now = model.state_dict()
                                ema_state = {
                                    k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone())
                                    for k, v in sd_now.items()
                                }
                                ema_pairs_ready = False
                            else:
                                if not ema_pairs_ready:
                                    sd_now = model.state_dict()
                                    ema_f32_dst.clear()
                                    ema_f32_src.clear()
                                    ema_float_cast_pairs.clear()
                                    ema_other_pairs.clear()
                                    for k, v in sd_now.items():
                                        dst_t = ema_state[k]
                                        if v.is_floating_point():
                                            if dst_t.dtype == v.dtype and dst_t.device == v.device:
                                                ema_f32_dst.append(dst_t)
                                                ema_f32_src.append(v.detach())
                                            else:
                                                ema_float_cast_pairs.append((dst_t, v.detach()))
                                        else:
                                            ema_other_pairs.append((dst_t, v.detach()))
                                    ema_pairs_ready = True
                                if ema_f32_dst:
                                    torch._foreach_lerp_(ema_f32_dst, ema_f32_src, 1.0 - ema_decay)
                                for dst_t, src_t in ema_float_cast_pairs:
                                    dst_t.mul_(ema_decay).add_(src_t.float(), alpha=1.0 - ema_decay)
                                for dst_t, src_t in ema_other_pairs:
                                    dst_t.copy_(src_t)
                            ema_updates += 1

                    if is_accum_end and log_every > 0 and (trainer.step_count % log_every == 0):
                        last_metrics = _materialize_phase1_metrics(step_out)
                        dt = max(time.perf_counter() - win_t0, 1e-6)
                        cur_lr = float(trainer.optimizer.param_groups[0]["lr"])
                        _log_phase1_progress(
                            tag="step",
                            epoch=ep,
                            n_epochs=n_epochs,
                            step=trainer.step_count,
                            total_steps=total_steps,
                            lr=cur_lr,
                            evt_per_s=float(win_events) / dt,
                            metrics=last_metrics,
                            dev=dev,
                        )
                        logged_step = trainer.step_count
                        win_t0 = time.perf_counter()
                        win_events = 0

                if ep_last_step_out is not None and trainer.step_count != logged_step:
                    last_metrics = _materialize_phase1_metrics(ep_last_step_out)
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    cur_lr = float(trainer.optimizer.param_groups[0]["lr"])
                    _log_phase1_progress(
                        tag="epoch_end" if not ep_hit_max_steps else "max_steps",
                        epoch=ep,
                        n_epochs=n_epochs,
                        step=trainer.step_count,
                        total_steps=total_steps,
                        lr=cur_lr,
                        evt_per_s=float(win_events) / dt,
                        metrics=last_metrics,
                        dev=dev,
                    )
                    logged_step = trainer.step_count
                    win_t0 = time.perf_counter()
                    win_events = 0

                if not ep_hit_max_steps:
                    last_completed_epoch = ep
                    latest_ckpt_path = _save_phase1_checkpoint(
                        out_dir / "latest.pt",
                        step=trainer.step_count,
                        cfg=cfg,
                        model=model,
                        trainer=trainer,
                        last_metrics=last_metrics,
                        stage="latest",
                        epoch=ep,
                        ema_state=ema_state,
                        ema_updates=ema_updates,
                    )
                    if save_stable_ckpt and epochs_stable > 0 and ep == (epochs_stable - 1):
                        stable_ckpt_path = _save_phase1_checkpoint(
                            out_dir / "stage1a_stable.pt",
                            step=trainer.step_count,
                            cfg=cfg,
                            model=model,
                            trainer=trainer,
                            last_metrics=last_metrics,
                            stage="stage1a_stable",
                            epoch=ep,
                            ema_state=ema_state,
                            ema_updates=ema_updates,
                        )

            cur_loader = None
            loader_stable = None
            loader_cooldown = None

            if ema_state is not None:
                cur_sd = model.state_dict()
                model.load_state_dict({k: ema_state[k].to(cur_sd[k].dtype) for k in cur_sd})
        elif args.smoke_test_only:
            n_smoke = int(args.max_steps) if args.max_steps is not None else 2
            bsz_s = min(int(args.batch_size), 4)
            win_t0 = time.perf_counter()
            win_events = 0
            n_micro_smoke = n_smoke * grad_accum
            for s_i in range(n_micro_smoke):
                is_accum_start = (s_i % grad_accum) == 0
                is_accum_end = ((s_i + 1) % grad_accum) == 0
                obs_b = make_synthetic_gen6_batch(
                    batch_size=bsz_s,
                    clusters_per_event=24,
                    bars_per_event=32,
                    device=dev,
                    seed=int(args.seed) + s_i,
                    scatter_cal_grid=True,
                )
                y4_s = torch.arange(bsz_s, dtype=torch.int64, device=dev) % 4
                meta_b = {
                    "is_labeled_mc": torch.ones((bsz_s,), dtype=torch.bool, device=dev),
                    "label_4": y4_s,
                    "label_7": torch.where(y4_s == 2, torch.full_like(y4_s, 3), torch.where(y4_s == 3, torch.full_like(y4_s, 6), y4_s)),
                    "bg_proc_id": torch.where(y4_s == 3, torch.full_like(y4_s, 4), y4_s.clamp(0, 3)),
                    "charm_flag": (y4_s == 1).long(),
                    "has_true_sv": (y4_s == 2).bool(),
                    "tau_decay_L3d_mm": torch.where(y4_s == 2, torch.full((bsz_s,), 4.5, device=dev), torch.zeros((bsz_s,), device=dev)),
                    "vertex_xyz_mm": obs_b["v_anchor_mm"].float() + 0.5,
                    "true_p_vis_gev": torch.tensor([[1.0, -0.5, 80.0]], device=dev).expand(bsz_s, 3),
                    "init_e_gev": torch.full((bsz_s,), 150.0, device=dev),
                    "sig44_label": torch.arange(bsz_s, dtype=torch.int64, device=dev) % 44,
                    "rn_log_u7": torch.zeros((bsz_s, 7), dtype=torch.float32, device=dev),
                }
                step_out = trainer.train_step(
                    obs_b,
                    meta_b,
                    amp_dtype=amp_dtype,
                    accum_steps=grad_accum,
                    is_accum_start=is_accum_start,
                    is_accum_end=is_accum_end,
                )
                last_step_out = step_out
                win_events += bsz_s
                if is_accum_end and log_every > 0 and (trainer.step_count % log_every == 0):
                    last_metrics = _materialize_phase1_metrics(step_out)
                    dt = max(time.perf_counter() - win_t0, 1e-6)
                    _log_phase1_progress(
                        tag="smoke",
                        epoch=0,
                        n_epochs=1,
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
            if last_step_out is not None and trainer.step_count != logged_step:
                last_metrics = _materialize_phase1_metrics(last_step_out)
                dt = max(time.perf_counter() - win_t0, 1e-6)
                _log_phase1_progress(
                    tag="smoke_final",
                    epoch=0,
                    n_epochs=1,
                    step=trainer.step_count,
                    total_steps=total_steps,
                    lr=float(trainer.optimizer.param_groups[0]["lr"]),
                    evt_per_s=float(win_events) / dt,
                    metrics=last_metrics,
                    dev=dev,
                )

        ckpt_path: str | None = None
        if args.train_shards:
            ckpt_path = _save_phase1_checkpoint(
                out_dir / "stage1_final.pt",
                step=trainer.step_count,
                cfg=cfg,
                model=model,
                trainer=trainer,
                last_metrics=last_metrics,
                stage="stage1_final",
                epoch=last_completed_epoch,
                ema_state=ema_state,
                ema_updates=ema_updates,
            )
            (out_dir / "stage1_summary.json").write_text(
                json.dumps(
                    {
                        "epoch": last_completed_epoch,
                        "step": trainer.step_count,
                        "last_metrics": last_metrics,
                        "config_sha256": cfg.config_sha256(),
                        "enable_late_sam": trainer.enable_late_sam,
                        "regime_oversample": bool(args.regime_oversample),
                        "grad_accum": grad_accum,
                        "epochs_stable": epochs_stable,
                        "epochs_cooldown": epochs_cooldown,
                        "ema_decay": ema_decay,
                        "ema_updates": ema_updates,
                        "stable_checkpoint": stable_ckpt_path,
                        "latest_checkpoint": latest_ckpt_path,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )

        return {
            "status": "completed_smoke" if args.smoke_test_only else "completed",
            "start_epoch": start_epoch,
            "last_completed_epoch": last_completed_epoch,
            "steps_executed": trainer.step_count,
            "config_sha256": cfg.config_sha256(),
            "signoff": signoff_info,
            "amp_dtype": str(amp_dtype),
            "n_params": sum(p.numel() for p in model.parameters()),
            "optimizer_groups": len(trainer.optimizer.param_groups),
            "enable_late_sam": trainer.enable_late_sam,
            "regime_oversample": bool(args.regime_oversample),
            "grad_clip_norm": trainer.grad_clip_norm,
            "grad_accum": grad_accum,
            "epochs_stable": epochs_stable,
            "epochs_cooldown": epochs_cooldown,
            "ema_applied": ema_state is not None,
            "ema_decay": ema_decay,
            "ema_updates": ema_updates,
            "stable_checkpoint": stable_ckpt_path,
            "latest_checkpoint": latest_ckpt_path,
            "last_metrics": last_metrics,
            "checkpoint": ckpt_path,
            "yaml_keys": sorted(raw_yaml.keys()),
        }


if __name__ == "__main__":
    main()
