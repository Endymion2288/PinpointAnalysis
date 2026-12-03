r"""Pinpoint-Gen5 Stage 335 (Phase 4): `E5-0B` Simulation-Relational Pretraining Probe.

Implements `FASERCal`-style simulation-relational trunk pretraining (`Spec §2.2`) strictly on
`train400k_ht_csr.npz` (`r_mod20 in 0..9`, `seal_violations == 0`):
  - Wraps `PinpointGen5UnifiedNet` with completely external, discardable `RelationalPretrainHeads`
    (NEVER attached to `PinpointGen5UnifiedNet` at inference -> `Gate-A == 0.0`, `i.i.d. <= 1e-5`!).
  - Supervises rich physical simulation-relational targets already present in `train400k_ht_csr.npz`:
      1. `e1_desat` (3D true bar `edep` recovery) + `e1_kin` (3D visible momentum & recoil balance);
      2. Global kinematic targets: `log(init_e_gev)`, `log1p(true_n_pi0)`, `log1p(true_e_had_gev)`,
         `log1p(true_e_lep_gev)`;
      3. Silicon relational physics: `e2_acorn_dml` + `e2_track` + `e2_lcag_focal` + Student-t(nu=3)
         PV + `/10.0` SV regression + weak-decay flight length `log1p(tau_or_charm_L3d_mm)`;
      4. Training-only cross-modal `InfoNCE` alignment (`tau = 0.15`) aligning `z_cal <-> z_si` on
         `Front30_obs` and `z_cal <-> z_spec` on `InBore-Muon_obs` strictly inside the loss!
  - Saves ONLY backbone trunk weights atomically (`save_trunk_path`) and cleanly loads them into a
    fresh `PinpointGen5UnifiedNet` for `400k RN-LA` fine-tuning (`E5-0B s42`), verifying zero
    pretrain-head leakage and `Gate-A == 0.0`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import os
from pathlib import Path
import time
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.losses_and_health import zero_offset_student_t_vertex_loss
from analysis.flavour.gen5.phase1_multimodal_3d import _amp_dtype_for_device
from analysis.flavour.gen5.phase2.common_phase2 import PHASE2_ROUTE_DIM, PHASE2_Z_DIM
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import PHASE3_LCAG_STATS_DIM
from analysis.flavour.gen5.phase3.unified_spconv_moe_pvsi import PinpointGen5UnifiedNet


# Trunk prefixes transferred from Phase 0B relational pretraining into Stage-1 RN-LA fine-tuning
# (explicitly excludes classification heads so RN-LA fine-tuning starts with fresh task heads!)
RELATIONAL_TRUNK_PREFIXES: tuple[str, ...] = (
    "cal_encoder.",
    "si_encoder.stream_a.",
    "si_encoder.stream_b.",
    "si_encoder.dual_in_proj.",
    "si_encoder.cross_mlp.",
    "si_encoder.cross_gate",
    "si_encoder.dual_out_norm.",
    "spec_encoder.",
    "base_fusion.",
    "expert_e1_front30.",
    "e2_early_conv.",
    "expert_e2_interm.",
    "e3_deep_1.",
    "e3_deep_2.",
    "e3_pool_q.",
    "expert_e3_scint.",
    "expert_e4_inbore.",
    "moe_res_gate",
    "top2_router.",
    "pv_head_si.",
    "pv_head_scint.",
    "sv_head.",
)


@dataclass
class RelationalPretrainConfig:
    """Hyperparameters for `E5-0B` simulation-relational trunk pretraining (`Spec §2.2`)."""

    epochs: int = 6
    batch_size: int = 128
    lr: float = 1.5e-3
    weight_decay: float = 2e-4
    cal_warmup_epochs: int = 1
    cal_lr_mult: float = 0.15
    infonce_temp: float = 0.15
    infonce_weight: float = 0.15
    grad_cap_ratio: float = 0.50
    use_amp: bool = True
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class RelationalPretrainHeads(nn.Module):
    """Discardable simulation-relational pretraining heads (NEVER loaded at inference!)."""

    def __init__(
        self,
        *,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        lcag_dim: int = PHASE3_LCAG_STATS_DIM,
        proj_dim: int = 128,
    ) -> None:
        super().__init__()
        # 1. Global kinematic energy-flow targets: [log(init_e), log1p(n_pi0), log1p(e_had), log1p(e_lep)]
        self.kin_flow_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + route_dim, 160),
            nn.SiLU(),
            nn.Linear(160, 4),
        )
        # 2. Weak-decay flight length head: log1p(L3d_mm) on Front30 / Si-active events
        self.flight_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + lcag_dim + 4),
            nn.Linear(z_dim * 2 + lcag_dim + 4, 128),
            nn.SiLU(),
            nn.Linear(128, 1),
        )
        # 3. Cross-modal InfoNCE projectors (strictly training-loss only!)
        self.proj_cal_for_si = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, proj_dim))
        self.proj_si_for_cal = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, proj_dim))
        self.proj_cal_for_spec = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, proj_dim))
        self.proj_spec_for_cal = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, proj_dim))

    @staticmethod
    def _symmetric_infonce(a: torch.Tensor, b: torch.Tensor, temp: float) -> torch.Tensor:
        if a.shape[0] < 4:
            return (a.sum() + b.sum()) * 0.0
        a_u = F.normalize(a.float(), p=2.0, dim=-1, eps=1e-6)
        b_u = F.normalize(b.float(), p=2.0, dim=-1, eps=1e-6)
        logits = (a_u @ b_u.transpose(0, 1)) / max(float(temp), 0.05)
        logits = 15.0 * torch.tanh(logits / 15.0)
        targets = torch.arange(a.shape[0], device=a.device, dtype=torch.long)
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.transpose(0, 1), targets))

    def compute_relational_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
        *,
        infonce_temp: float = 0.15,
    ) -> dict[str, torch.Tensor]:
        z_fuse = out["z_fuse"].float()
        z_cal = out["z_cal"].float()
        z_si = out["z_si"].float()
        z_spec = out["z_spec"].float()
        lcag = out["lcag_stats"].float()
        fmtt = out["fast_mtt_4d"].float()
        o_route = batch["o_route"].float().to(z_fuse.device)
        bsz = z_fuse.shape[0]
        dev = z_fuse.device

        losses: dict[str, torch.Tensor] = {}

        # 1. Global energy-flow regression [log(init_e), log1p(n_pi0), log1p(e_had), log1p(e_lep)]
        pred_kin = self.kin_flow_head(torch.cat([z_fuse, z_cal, o_route], dim=-1))
        kin_terms = []
        if "init_e_gev" in batch:
            t0 = torch.log(batch["init_e_gev"].float().to(dev).reshape(bsz).clamp(1.0, 20000.0))
            kin_terms.append(F.smooth_l1_loss(pred_kin[:, 0], t0, beta=0.5))
        if "true_n_pi0" in batch:
            t1 = torch.log1p(batch["true_n_pi0"].float().to(dev).reshape(bsz).clamp(0.0, 500.0))
            kin_terms.append(F.smooth_l1_loss(pred_kin[:, 1], t1, beta=0.5))
        if "true_e_had_gev" in batch:
            t2 = torch.log1p(batch["true_e_had_gev"].float().to(dev).reshape(bsz).clamp(0.0, 20000.0))
            kin_terms.append(F.smooth_l1_loss(pred_kin[:, 2], t2, beta=0.5))
        if "true_e_lep_gev" in batch:
            t3 = torch.log1p(batch["true_e_lep_gev"].float().to(dev).reshape(bsz).clamp(0.0, 20000.0))
            kin_terms.append(F.smooth_l1_loss(pred_kin[:, 3], t3, beta=0.5))
        if kin_terms:
            losses["rel_kin_flow"] = sum(kin_terms) / float(len(kin_terms))

        # 2. Weak-decay flight length regression log1p(L3d_mm) on Front30 / Si-active events
        has_f30 = (
            batch["has_front30_obs"].bool().to(dev)
            if "has_front30_obs" in batch
            else (o_route[:, 0] > 0.5)
        )
        if has_f30.any() and ("tau_decay_L3d_mm" in batch or "charm_decay_L3d_mm" in batch):
            y4 = batch["label_4"].long().to(dev).reshape(bsz) if "label_4" in batch else torch.zeros(bsz, dtype=torch.long, device=dev)
            ch = batch["charm_flag"].float().to(dev).reshape(bsz) > 0.5 if "charm_flag" in batch else torch.zeros(bsz, dtype=torch.bool, device=dev)
            tau_l = batch["tau_decay_L3d_mm"].float().to(dev).reshape(bsz).clamp(0.0, 200.0) if "tau_decay_L3d_mm" in batch else torch.zeros(bsz, device=dev)
            ch_l = batch["charm_decay_L3d_mm"].float().to(dev).reshape(bsz).clamp(0.0, 200.0) if "charm_decay_L3d_mm" in batch else torch.zeros(bsz, device=dev)
            l3d_true = torch.where(y4 == 2, tau_l, torch.where(ch, ch_l, torch.zeros_like(tau_l)))
            pred_fl = self.flight_head(torch.cat([z_fuse, z_si, lcag, fmtt], dim=-1)).squeeze(-1)
            losses["rel_flight_l3d"] = F.smooth_l1_loss(pred_fl[has_f30], torch.log1p(l3d_true[has_f30]), beta=0.35)

        # 3. Cross-modal InfoNCE (Cal <-> Si on Front30; Cal <-> Spec on InBore)
        nce_terms = []
        if int(has_f30.sum().item()) >= 4:
            nce_terms.append(
                self._symmetric_infonce(
                    self.proj_cal_for_si(z_cal[has_f30]),
                    self.proj_si_for_cal(z_si[has_f30]),
                    infonce_temp,
                )
            )
        has_inb = o_route[:, 3] > 0.5
        if int(has_inb.sum().item()) >= 4:
            nce_terms.append(
                self._symmetric_infonce(
                    self.proj_cal_for_spec(z_cal[has_inb]),
                    self.proj_spec_for_cal(z_spec[has_inb]),
                    infonce_temp,
                )
            )
        if nce_terms:
            losses["rel_infonce"] = sum(nce_terms) / float(len(nce_terms))

        return losses


def _extract_trunk_state_dict(model: PinpointGen5UnifiedNet) -> dict[str, torch.Tensor]:
    sd = model.state_dict()
    return {
        k: v.detach().cpu().clone()
        for k, v in sd.items()
        if any(k.startswith(pref) for pref in RELATIONAL_TRUNK_PREFIXES)
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pretrain_unified_relational_trunk(
    model: PinpointGen5UnifiedNet,
    train_loader: Any,
    device: torch.device,
    *,
    cfg: RelationalPretrainConfig | None = None,
    save_trunk_path: Path | None = None,
) -> dict[str, Any]:
    """Run `E5-0B` simulation-relational trunk pretraining strictly on `r in 0..9` (`train400k`)."""
    cfg = cfg or RelationalPretrainConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(cfg.seed)
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)

    model = model.to(device)
    rel_heads = RelationalPretrainHeads(
        z_dim=model.z_dim,
        route_dim=model.route_dim,
        lcag_dim=PHASE3_LCAG_STATS_DIM,
    ).to(device)

    cal_params = model.cal_coadapt_parameters()
    cal_ids = {id(p) for p in cal_params}
    main_params = [p for p in model.parameters() if id(p) not in cal_ids] + list(rel_heads.parameters())

    param_groups: list[dict[str, Any]] = [
        {"params": main_params, "lr": cfg.lr, "weight_decay": cfg.weight_decay},
    ]
    if cal_params:
        param_groups.append(
            {"params": cal_params, "lr": cfg.lr * cfg.cal_lr_mult, "weight_decay": cfg.weight_decay}
        )

    if cal_params and cfg.cal_warmup_epochs > 0:
        model.set_cal_coadapt_frozen(True)
    elif cal_params:
        model.set_cal_coadapt_frozen(False)

    opt = torch.optim.AdamW(param_groups)
    steps_per_ep = max(1, len(train_loader))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, cfg.epochs * steps_per_ep), eta_min=cfg.lr * 0.05
    )

    amp_dtype = _amp_dtype_for_device(device, cfg.use_amp)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_scaler)

    t0 = time.time()
    history: list[dict[str, float]] = []

    for ep in range(cfg.epochs):
        model.train()
        rel_heads.train()
        if cal_params:
            if ep < cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(True)
            elif ep == cfg.cal_warmup_epochs:
                model.set_cal_coadapt_frozen(False)

        ep_tot = 0.0
        ep_nce = 0.0
        ep_kin = 0.0
        n_steps = 0

        for raw_batch in train_loader:
            batch = {
                k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                out = model(batch)

            with torch.amp.autocast(device_type=device.type, enabled=False):
                loss_terms: dict[str, torch.Tensor] = {}

                # 1. Relational pretrain heads (kinematic flow + flight L3d + cross-modal InfoNCE)
                r_losses = rel_heads.compute_relational_losses(out, batch, infonce_temp=cfg.infonce_temp)
                if "rel_kin_flow" in r_losses:
                    loss_terms["rel_kin_flow"] = r_losses["rel_kin_flow"]
                if "rel_flight_l3d" in r_losses:
                    loss_terms["rel_flight_l3d"] = 0.50 * r_losses["rel_flight_l3d"]
                if "rel_infonce" in r_losses:
                    loss_terms["rel_infonce"] = float(cfg.infonce_weight) * r_losses["rel_infonce"]

                # 2. Student-t(nu=3) PV + /10.0 SV regression
                if "vertex_xyz_mm" in batch:
                    y_len = out["v_pv_mm"].shape[0]
                    vv = batch["vertex_valid"] > 0 if "vertex_valid" in batch else torch.ones(y_len, dtype=torch.bool, device=device)
                    has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else (batch["o_route"][:, 0] > 0.5).float()
                    l_pv_si = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        vv & (has_si > 0.5),
                        df=3.0,
                        min_scale_mm=0.05,
                    )
                    l_pv_sc = zero_offset_student_t_vertex_loss(
                        out["v_pv_mm"].float(),
                        out["scale_pv_mm"].float(),
                        batch["vertex_xyz_mm"].float(),
                        vv & (has_si <= 0.5),
                        df=3.0,
                        min_scale_mm=1.00,
                    )
                    l_pv = 0.65 * l_pv_si + 0.35 * l_pv_sc
                    if l_pv.requires_grad:
                        loss_terms["rel_pv"] = 0.35 * l_pv

                if ("has_true_sv" in batch) and ("true_sv_xyz_mm" in batch):
                    sv_m = batch["has_true_sv"] > 0
                    l_sv_c = F.binary_cross_entropy_with_logits(out["sv_logit"].float(), sv_m.float())
                    l_sv_r = (
                        F.smooth_l1_loss(out["v_sv_mm"][sv_m].float() / 10.0, batch["true_sv_xyz_mm"][sv_m].float() / 10.0, beta=1.0)
                        if sv_m.any()
                        else out["v_sv_mm"].sum() * 0.0
                    )
                    l_sv = 0.20 * (l_sv_c + 0.5 * l_sv_r)
                    if l_sv.requires_grad:
                        loss_terms["rel_sv"] = l_sv

                # 3. Physical simulation-relational sub-losses from model (e1_desat, e1_kin, acorn_dml, track, lcag)
                # Deliberately excludes flavour classification (`e4_expert_spec`)!
                base_aux = model._compute_base_aux_losses(out, batch)
                for ak in ("e1_desat", "e1_kin", "e2_acorn_dml", "e2_track", "e2_lcag_focal"):
                    if ak in base_aux and base_aux[ak].requires_grad:
                        loss_terms[ak] = 0.35 * base_aux[ak].float()

                if not loss_terms:
                    continue
                total_loss = sum(loss_terms.values())

            if use_scaler:
                scaler.scale(total_loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(rel_heads.parameters()), 5.0)
                scaler.step(opt)
                scaler.update()
            else:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(rel_heads.parameters()), 5.0)
                opt.step()
            sched.step()

            ep_tot += float(total_loss.detach().item())
            ep_nce += float(r_losses["rel_infonce"].detach().item()) if "rel_infonce" in r_losses else 0.0
            ep_kin += float(r_losses["rel_kin_flow"].detach().item()) if "rel_kin_flow" in r_losses else 0.0
            n_steps += 1

        history.append(
            {
                "epoch": ep + 1,
                "total_loss": ep_tot / max(n_steps, 1),
                "rel_kin_flow": ep_kin / max(n_steps, 1),
                "rel_infonce": ep_nce / max(n_steps, 1),
            }
        )

    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0))
        if device.type == "cuda"
        else 0.0
    )
    trunk_sd = _extract_trunk_state_dict(model)
    saved_path_str: str | None = None
    ckpt_sha256: str | None = None
    if save_trunk_path is not None:
        out_p = Path(save_trunk_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tmp_p = out_p.with_suffix(out_p.suffix + f".tmp.{os.getpid()}")
        torch.save(
            {
                "format": "pinpoint_gen5_phase0b_relational_trunk_v1",
                "scheme_id": getattr(model, "scheme_id", "E4-Unified"),
                "cfg": cfg.to_dict(),
                "trunk_state_dict": trunk_sd,
                "history": history,
            },
            tmp_p,
        )
        os.replace(tmp_p, out_p)
        saved_path_str = str(out_p)
        ckpt_sha256 = _sha256_file(out_p)

    # Discard external pretrain heads cleanly
    del rel_heads
    return {
        "elapsed_s": float(time.time() - t0),
        "epochs": int(cfg.epochs),
        "peak_vram_mb": peak_vram_mb,
        "n_trunk_keys": int(len(trunk_sd)),
        "trunk_ckpt_path": saved_path_str,
        "trunk_ckpt_sha256": ckpt_sha256,
        "history": history,
    }


def load_relational_pretrained_trunk(
    model: PinpointGen5UnifiedNet,
    trunk_ckpt_path: Path | str,
    *,
    verify_batch: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Load `E5-0B` relational pretrained trunk weights strictly into `PinpointGen5UnifiedNet`.

    Verifies:
      - Zero discardable pretrain-head keys exist in checkpoint;
      - 100% of saved trunk keys match model parameter shapes identically;
      - Optional `Gate-A == 0.0` check on `verify_batch` (if supplied).
    """
    p = Path(trunk_ckpt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Phase 0B relational trunk checkpoint not found: {p}")
    ck = torch.load(p, map_location="cpu", weights_only=False)
    trunk_sd = ck.get("trunk_state_dict", ck)
    if not isinstance(trunk_sd, Mapping) or len(trunk_sd) == 0:
        raise ValueError(f"Empty or malformed trunk_state_dict in {p}")

    model_sd = model.state_dict()
    unexpected: list[str] = []
    shape_mismatch: list[str] = []
    for k, v in trunk_sd.items():
        if not any(k.startswith(pref) for pref in RELATIONAL_TRUNK_PREFIXES):
            unexpected.append(k)
        elif k not in model_sd:
            unexpected.append(k)
        elif tuple(model_sd[k].shape) != tuple(v.shape):
            shape_mismatch.append(f"{k}: ckpt={tuple(v.shape)} vs model={tuple(model_sd[k].shape)}")
    if unexpected:
        raise RuntimeError(f"Unexpected non-trunk keys in Phase 0B checkpoint: {unexpected[:8]}")
    if shape_mismatch:
        raise RuntimeError(f"Shape mismatch loading Phase 0B trunk: {shape_mismatch[:8]}")

    inc = model.load_state_dict(trunk_sd, strict=False)
    if inc.unexpected_keys:
        raise RuntimeError(f"load_state_dict reported unexpected keys: {inc.unexpected_keys[:8]}")

    gate_a_diff: float | None = None
    if verify_batch is not None:
        model.eval()
        dev = next(model.parameters()).device
        b_dev = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in verify_batch.items()}
        b_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b_dev.items()}
        for tk in (
            "label_4", "label_7", "bg_proc_id", "charm_flag", "vertex_xyz_mm",
            "pix_dom_tid", "pix_origin", "init_e_gev", "true_n_pi0", "rn_log_u7",
        ):
            if tk in b_mut and isinstance(b_mut[tk], torch.Tensor):
                b_mut[tk] = (b_mut[tk] * -2.5 + 17.3) if b_mut[tk].is_floating_point() else ((b_mut[tk] + 1) % 3)
        with torch.no_grad():
            o1 = model(b_dev)
            o2 = model(b_mut)
            gate_a_diff = max(
                float((o1[k] - o2[k]).abs().max().item())
                for k in ("logits7", "s_tau", "sally_tangents", "v_pv_mm", "lcag_stats")
            )
        if gate_a_diff != 0.0:
            raise AssertionError(f"Gate-A violation after Phase 0B trunk load: max_abs_diff={gate_a_diff}")

    return {
        "trunk_ckpt_path": str(p),
        "trunk_ckpt_sha256": _sha256_file(p),
        "n_loaded_keys": int(len(trunk_sd)),
        "n_fresh_head_keys": int(len(inc.missing_keys)),
        "gate_a_max_abs_diff": gate_a_diff,
    }


__all__ = [
    "RELATIONAL_TRUNK_PREFIXES",
    "RelationalPretrainConfig",
    "RelationalPretrainHeads",
    "load_relational_pretrained_trunk",
    "pretrain_unified_relational_trunk",
]
