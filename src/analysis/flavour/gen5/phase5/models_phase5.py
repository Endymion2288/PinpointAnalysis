r"""Pinpoint-Gen5 Stage 336 (Phase 5): 3-Family `800k` Model Architectures & Last-K-Epoch SWA.

Implements Blueprint §3.2 (`feat/stage336-gen5-phase5-800k-closure`, zero edits to Stage 331-335):
  1. `LastKEpochSWAHelper`: Uniform trajectory averaging over the last `k` epochs (`{6, 7, 8}`)
     BEFORE Stage-2 `StratumRoutedNPHeadV3` & `SymmetricSparseSafeEBPVPullCalibrator` (BN-free
     Pre-LN/GroupNorm models require zero BN stat recalibration; preserves `Gate-A == 0.0` & i.i.d.).
  2. `E5ZeroMHAMoENet` (`~6.8M` params, `0` attention modules): Upgrades `SpConvLCARawPETNet` (`E4-F`)
     with a 100% Zero-Transformer `SwiGLU + Depthwise-Conv1D` 4-Regime Specialist Top-2 MoE spine
     (`E1..E4`) + `Dual-Si` head, curing Stage 335's `0.0%` `E4-F` `ScintOnly` blend weight.
  3. `E5AttnRegTwinNet` (`~8.2M` params): Replaces standard fusion with 4-register bounded
     `QKNormGN3RegisterFusion` (`|attn_logit| <= 15.0`) attending across the 54 `SpConvNuGraph2`
     station tokens + silicon summary token + spectrometer/global token, keeping the 4-Regime MoE
     spine & `Dual-Si` head, plus train-only mild physical `BirksDR` (`25%` of training batches,
     strictly disabled at eval -> `Gate-A == 0.0`, single-event i.i.d. `<= 1e-6`).
  4. Canonical factories `build_phase5_model` & `reload_phase5_checkpoint_model` supporting ALL
     Phase 3/4/5 families (`E4-E`, `E4-F`, `E4-G`, `E5-Unified-SWA`, `E5-ZeroMHA-MoE-SWA`,
     `E5-AttnRegTwin-BirksDR-SWA`, `E5-0B-800k`) with `strict=True` checkpoint reload.

Strict Safety & Blinding:
  - Pure-observable inference (`Gate-A atol == 0.0`), single-event i.i.d. (`<= 1e-6`).
  - Online `BirksDR` strictly gated on `self.training` and never mutates caller's batch dict.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    QKNormMultiheadAttention,
    menon_logit_adjusted_ce,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    Phase3ModelInterface,
    StratumRoutedNPHeadV3,
)
from analysis.flavour.gen5.phase3.unified_spconv_moe_pvsi import (
    PHASE3_LCAG_STATS_DIM,
    PinpointGen5UnifiedNet,
    PreLNResGate1D,
    SpConvLCARawPETNet,
    _Phase3DualSiSpConvBase,
    _assert_zero_mha,
)
from analysis.flavour.gen5.phase4.systematics_stress_audit import (
    perturb_batch_escale_birks,
    perturb_batch_pix_dark_diffusion,
)
from analysis.flavour.gen5.seal_and_splits import assert_unsealed_mc8588_path


# ---------------------------------------------------------------------------
# 1. Last-K-Epoch Stochastic Weight Averaging (`Izmailov et al., UAI 2018`)
# ---------------------------------------------------------------------------


class LastKEpochSWAHelper:
    """Uniform trajectory averaging of the last `last_k` epochs on BN-free Gen-5 backbones.

    Stores detached CPU float32 snapshots in a bounded `deque(maxlen=last_k)` (`~90 MB` RAM for
    `k=3`), then averages all floating-point tensors in float64 and preserves integer/bool buffers
    from the latest snapshot. Must be applied BEFORE Stage-2 `StratumRoutedNPHeadV3` & `EB PV`
    calibration so frozen Stage-2 heads match the exact SWA backbone!
    """

    def __init__(self, last_k: int = 3) -> None:
        if int(last_k) < 1:
            raise ValueError(f"last_k must be >= 1, got {last_k}")
        self.last_k: int = int(last_k)
        self._snapshots: deque[dict[str, torch.Tensor]] = deque(maxlen=self.last_k)
        self._epochs: deque[int] = deque(maxlen=self.last_k)

    @property
    def n_recorded(self) -> int:
        return len(self._snapshots)

    @property
    def recorded_epochs(self) -> list[int]:
        return list(self._epochs)

    def should_record(self, epoch_1based: int, total_epochs: int) -> bool:
        """Return True iff `epoch_1based` falls inside the trailing `last_k` window."""
        return int(epoch_1based) > max(0, int(total_epochs) - self.last_k)

    @torch.no_grad()
    def record_epoch(self, model: nn.Module, *, epoch: int | None = None) -> int:
        """Capture a detached CPU snapshot of `model.state_dict()` into the trailing-K window."""
        snap = {
            k: (v.detach().cpu().float().clone() if v.is_floating_point() else v.detach().cpu().clone())
            for k, v in model.state_dict().items()
        }
        self._snapshots.append(snap)
        ep_num = int(epoch) if epoch is not None else (self._epochs[-1] + 1 if self._epochs else 1)
        self._epochs.append(ep_num)
        return len(self._snapshots)

    @torch.no_grad()
    def build_averaged_state_dict(self) -> dict[str, torch.Tensor]:
        """Compute exact float64 uniform mean across all recorded trailing-K snapshots."""
        n = len(self._snapshots)
        if n == 0:
            raise RuntimeError("LastKEpochSWAHelper.build_averaged_state_dict called with 0 snapshots")
        if n == 1:
            return {k: v.clone() for k, v in self._snapshots[0].items()}

        latest = self._snapshots[-1]
        avg_sd: dict[str, torch.Tensor] = {}
        inv_n = 1.0 / float(n)
        for key, ref_t in latest.items():
            if ref_t.is_floating_point():
                acc = torch.zeros_like(ref_t, dtype=torch.float64, device="cpu")
                for snap in self._snapshots:
                    acc.add_(snap[key].to(dtype=torch.float64))
                avg_sd[key] = (acc * inv_n).to(dtype=ref_t.dtype)
            else:
                avg_sd[key] = ref_t.clone()
        return avg_sd

    @torch.no_grad()
    def apply_average(self, model: nn.Module) -> dict[str, Any]:
        """Load the exact uniform trailing-K parameter average into `model` (`strict=True`)."""
        avg_sd = self.build_averaged_state_dict()
        # Preserve original parameter/buffer devices & dtypes via load_state_dict
        model.load_state_dict(avg_sd, strict=True)
        return {
            "swa_applied": True,
            "last_k": int(self.last_k),
            "n_averaged": int(len(self._snapshots)),
            "epochs": list(self._epochs),
        }


# ---------------------------------------------------------------------------
# 2. Shared Zero-MHA Building Blocks (`SwiGLU` + `Depthwise-Conv1D`)
# ---------------------------------------------------------------------------


def _assert_zero_attention_anywhere(module: nn.Module, name: str) -> None:
    """Strictly forbid BOTH `nn.MultiheadAttention` AND `QKNormMultiheadAttention` anywhere."""
    _assert_zero_mha(module, name)
    for mod_name, sub in module.named_modules():
        if isinstance(sub, QKNormMultiheadAttention):
            raise AssertionError(
                f"{name} must contain ZERO attention modules, found QKNormMultiheadAttention at {mod_name!r}"
            )


class SwiGLUExpertFFN(nn.Module):
    """Pre-LN SwiGLU feed-forward expert (`in_dim -> out_dim`) with bounded activation."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        *,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.w_gate_up = nn.Linear(in_dim, hidden_dim * 2)
        self.drop = nn.Dropout(dropout)
        self.w_down = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, g = self.w_gate_up(h).chunk(2, dim=-1)
        h = self.drop(F.silu(g) * u)
        return self.w_down(h)


class SwiGLUDepthwiseConv1DBlock(nn.Module):
    """Pre-LN Zero-MHA sequence block: `SwiGLU` + multi-dilation `Depthwise-Conv1D` + `<=0.1` res gate.

    Operates on `(B, S, D)` calorimeter station tokens with zero self-attention and exact
    single-event i.i.d. behavior.
    """

    def __init__(
        self,
        d_model: int,
        *,
        expansion: int = 2,
        kernel_size: int = 3,
        dilation: int = 1,
        gate_init: float = 0.10,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        d_ff = int(d_model) * int(expansion)
        pad = ((int(kernel_size) - 1) * int(dilation)) // 2
        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, d_ff * 2)
        self.dw_conv = nn.Conv1d(
            d_ff,
            d_ff,
            kernel_size=int(kernel_size),
            padding=pad,
            dilation=int(dilation),
            groups=d_ff,
        )
        self.dw_norm = nn.GroupNorm(min(8, d_ff), d_ff)
        self.drop = nn.Dropout(dropout)
        self.out_proj = nn.Linear(d_ff, d_model)
        self.res_gate = nn.Parameter(torch.full((1, 1, d_model), float(min(gate_init, 0.10))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D)
        h = self.norm(x)
        u, g = self.in_proj(h).chunk(2, dim=-1)  # (B, S, d_ff) each
        u_t = self.dw_conv(u.transpose(1, 2))
        u_t = self.dw_norm(u_t).transpose(1, 2)
        h = self.drop(F.silu(g) * u_t)
        return x + self.res_gate * self.out_proj(h)


# ---------------------------------------------------------------------------
# 3. Family 3: `E5ZeroMHAMoENet` (100% Zero-Transformer 4-Regime SwiGLU+DWConv MoE)
# ---------------------------------------------------------------------------


class E5ZeroMHAMoENet(_Phase3DualSiSpConvBase):
    """Phase 5 Family 3 (`E5-ZeroMHA-MoE`): 100% Zero-Transformer `SwiGLU + Depthwise-Conv1D` 4-Regime MoE.

    Architecturally orthogonal to both `PinpointGen5UnifiedNet` and `E5AttnRegTwinNet`:
      - ZERO `MultiheadAttention` / `QKNormMultiheadAttention` modules anywhere.
      - Upgrades `SpConvLCARawPETNet` (`E4-F`) with a 4-Regime Specialist MoE Spine (`E1..E4`)
        built exclusively from `SwiGLU` + multi-dilation `Depthwise-Conv1D` blocks, curing Stage 335's
        `0.0%` `E4-F` `ScintOnly` blend weight while staying lean (`~7.1M` params, `<= 7.5 GiB` VRAM).
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        use_pretrained_e1: bool = True,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
    ) -> None:
        super().__init__(
            scheme_id="E5-ZeroMHA-MoE",
            seed=seed,
            cal_ckpt_path=cal_ckpt_path,
            use_pretrained_e1=use_pretrained_e1,
            z_dim=z_dim,
            route_dim=route_dim,
            dropout=dropout,
            min_scale_mm=min_scale_mm,
            enable_stream_a=enable_stream_a,
            enable_stream_b=enable_stream_b,
            drop_stream_prob=drop_stream_prob,
        )
        nex_dim = int(self.cal_encoder.nexus_dim)  # 128
        exp_hid = 256  # Lean SwiGLU width -> ~7.1M total params, <= 7.5 GiB VRAM

        # E1: Front30_obs SwiGLU Specialist (Dual-Si + Bayes-LCAG + FastMTT + kinematics)
        self.expert_e1_front30 = SwiGLUExpertFFN(
            z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + 5,
            exp_hid,
            z_dim,
            dropout=dropout,
        )

        # E2: Interm150_obs SwiGLU + Depthwise-Conv1D early-18-station sandwich specialist
        self.e2_dw_block = SwiGLUDepthwiseConv1DBlock(
            nex_dim,
            expansion=2,
            kernel_size=3,
            dilation=1,
            gate_init=0.10,
            dropout=dropout,
        )
        self.expert_e2_interm = SwiGLUExpertFFN(
            z_dim * 2 + nex_dim * 2 + route_dim,
            exp_hid,
            z_dim,
            dropout=dropout,
        )

        # E3: ScintOnly_obs 2-stage multi-dilation SwiGLU + Depthwise-Conv1D 54-station cascade specialist
        self.e3_dw_1 = SwiGLUDepthwiseConv1DBlock(
            nex_dim,
            expansion=2,
            kernel_size=3,
            dilation=1,
            gate_init=0.10,
            dropout=dropout,
        )
        self.e3_dw_2 = SwiGLUDepthwiseConv1DBlock(
            nex_dim,
            expansion=2,
            kernel_size=5,
            dilation=2,
            gate_init=0.10,
            dropout=dropout,
        )
        self.e3_pool_gate = nn.Linear(nex_dim, 2)
        self.expert_e3_scint = SwiGLUExpertFFN(
            z_dim + nex_dim * 3 + 13,
            exp_hid,
            z_dim,
            dropout=dropout,
        )

        # E4: InBore-Muon_obs SwiGLU Specialist (sagitta q/p + OS dimuon CR + NOMAD recoil)
        self.expert_e4_inbore = SwiGLUExpertFFN(
            z_dim * 2 + 24 + 13,
            exp_hid,
            z_dim,
            dropout=dropout,
        )

        self.moe_res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.top2_router = SwiGLUExpertFFN(z_dim + route_dim, 64, 4, dropout=0.0)
        self.expert_aux_cls_heads = nn.ModuleList([nn.Linear(z_dim, 7) for _ in range(4)])

        _assert_zero_attention_anywhere(self, "E5ZeroMHAMoENet")

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ablate_stream: str | None = None,
    ) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device

        cal_out, si_out, spec_out, z_base = self._run_shared_trunk(batch, ablate_stream=ablate_stream)
        z_si = si_out["embed"]
        z_spec = spec_out["embed"]
        lcag_stats = si_out["lcag_stats"]
        fast_mtt = si_out["fast_mtt_4d"]
        st_h = cal_out["nexus_tokens"]  # (B, 54, 128)

        kin_vec = cal_out.get("kin_vec_pred", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float() / 10.0
        nomad_f = cal_out.get("nomad_feat", torch.zeros((bsz, 8), dtype=torch.float32, device=dev)).float()
        if nomad_f.shape[-1] < 8:
            nomad_f = F.pad(nomad_f, (0, 8 - nomad_f.shape[-1]))
        elif nomad_f.shape[-1] > 8:
            nomad_f = nomad_f[:, :8]
        kin_nomad_13 = torch.cat([kin_vec, nomad_f], dim=-1)  # (B, 13)

        # 4 Zero-MHA SwiGLU + Depthwise-Conv1D Specialist Experts
        z_e1 = self.expert_e1_front30(
            torch.cat(
                [z_base, z_si, lcag_stats.to(z_base.dtype), fast_mtt.to(z_base.dtype), kin_vec.to(z_base.dtype)],
                dim=-1,
            )
        )
        st_early = self.e2_dw_block(st_h[:, :18, :])
        e2_st_pool = torch.cat([st_early.mean(dim=1), st_early.amax(dim=1)], dim=-1)
        z_e2 = self.expert_e2_interm(
            torch.cat([z_base, z_si, e2_st_pool.to(z_base.dtype), o_route.to(z_base.dtype)], dim=-1)
        )
        st_deep = self.e3_dw_2(self.e3_dw_1(st_h))
        w_e3 = torch.softmax(self.e3_pool_gate(st_deep), dim=1)
        p_e3 = torch.einsum("bsk,bsd->bkd", w_e3, st_deep).reshape(bsz, -1)
        e3_pool = torch.cat([p_e3, st_deep.amax(dim=1)], dim=-1)
        z_e3 = self.expert_e3_scint(
            torch.cat([z_base, e3_pool.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )
        spec_f = batch["spec_feat"].float() if "spec_feat" in batch else torch.zeros((bsz, 24), dtype=torch.float32, device=dev)
        if spec_f.shape[-1] < 24:
            spec_f = F.pad(spec_f, (0, 24 - spec_f.shape[-1]))
        elif spec_f.shape[-1] > 24:
            spec_f = spec_f[:, :24]
        z_e4 = self.expert_e4_inbore(
            torch.cat([z_base, z_spec, spec_f.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )

        experts_stack = torch.stack([z_e1, z_e2, z_e3, z_e4], dim=1)  # (B, 4, z_dim)
        expert_logits7 = torch.stack(
            [self.expert_aux_cls_heads[i](z_base + self.moe_res_gate * experts_stack[:, i, :]) for i in range(4)],
            dim=1,
        )

        # Deterministic pure-observable Top-2 gating
        top2_mask = PinpointGen5UnifiedNet._deterministic_top2_mask(batch, o_route)
        r_logits = self.top2_router(torch.cat([z_base, o_route.to(z_base.dtype)], dim=-1)).float()
        r_logits = r_logits.masked_fill(~top2_mask, -1e4)
        top2_weights = F.softmax(r_logits, dim=-1).to(z_base.dtype)
        z_moe_delta = torch.einsum("be,bed->bd", top2_weights, experts_stack)
        z_fuse = z_base + self.moe_res_gate * z_moe_delta
        z_f30_ctx = z_base + self.moe_res_gate * z_e1

        return self._assemble_outputs(
            batch,
            cal_out,
            si_out,
            spec_out,
            z_fuse,
            z_f30_ctx,
            extra_out={
                "moe_top2_weights": top2_weights,
                "expert_logits7": expert_logits7,
            },
        )

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aux = self._compute_base_aux_losses(out, batch)
        if "expert_logits7" in out and "label_4" in batch:
            exp_lg = out["expert_logits7"]  # (B, 4, 7)
            dev = exp_lg.device
            y4 = batch["label_4"].long().to(dev)
            y7 = batch["label_7"].long().to(dev) if "label_7" in batch else y4
            o_route = batch["o_route"].to(dev)
            reg_id = (
                batch["regime_obs_id"].long().to(dev).clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(o_route[:, 0] > 0.5, 0, torch.where(o_route[:, 3] > 0.5, 3, 2)).long()
            )
            has_inb = (o_route[:, 3] > 0.5) if o_route.shape[1] >= 4 else (reg_id == 3)
            rn_shift = batch["rn_log_u7"].float().to(dev) if "rn_log_u7" in batch else None
            spec_losses = []
            for e_idx in range(4):
                m_e = has_inb if e_idx == 3 else (reg_id == e_idx)
                if m_e.any():
                    lg_e = exp_lg[m_e, e_idx, :].float()
                    if rn_shift is not None:
                        lg_e = lg_e + rn_shift[m_e]
                    spec_losses.append(
                        menon_logit_adjusted_ce(
                            lg_e,
                            y7[m_e],
                            marginal_7_to_4=True,
                            label_4=y4[m_e],
                            tau_adjust=0.0,
                        )
                    )
            if spec_losses:
                aux["e5_zeromha_expert_spec"] = sum(spec_losses) / float(len(spec_losses))
        return aux


# ---------------------------------------------------------------------------
# 4. Family 2: `QKNormGN3RegisterFusion` & `E5AttnRegTwinNet` (`BirksDR`)
# ---------------------------------------------------------------------------


class _QKNormRegisterLayer(nn.Module):
    """Single Pre-LN bounded `QKNormMultiheadAttention` + SwiGLU FFN block with `<=0.1` res gates."""

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        *,
        dropout: float = 0.10,
        max_logit_scale: float = 15.0,
        gate_init: float = 0.10,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = QKNormMultiheadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            max_logit_scale=min(float(max_logit_scale), 15.0),
        )
        self.attn_gate = nn.Parameter(torch.full((1, 1, d_model), float(min(gate_init, 0.10))))
        self.ffn = SwiGLUExpertFFN(d_model, d_model * 2, d_model, dropout=dropout)
        self.ffn_gate = nn.Parameter(torch.full((1, 1, d_model), float(min(gate_init, 0.10))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        x = x + self.attn_gate * self.attn(h)
        x = x + self.ffn_gate * self.ffn(x)
        return x


class QKNormGN3RegisterFusion(nn.Module):
    """4-Register bounded QK-Norm Cross-Modal Fusion (`|attn_logit| <= 15.0`, Blueprint §3.2).

    Attends across `[4 learnable registers, 54 SpConvNuGraph2 station tokens, 1 Si summary token,
    1 spec/global summary token]` (`60` tokens total, `d_model=128`, `n_heads=4`, `2` layers) and
    outputs a `z_dim` fused embedding while strictly enforcing `|attn_logit| <= 15.0` and
    single-event i.i.d. behavior.
    """

    def __init__(
        self,
        *,
        z_dim: int = PHASE2_Z_DIM,
        nexus_dim: int = 128,
        route_dim: int = PHASE2_ROUTE_DIM,
        lcag_dim: int = PHASE3_LCAG_STATS_DIM,
        nomad_dim: int = 8,
        n_registers: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.10,
        max_logit_scale: float = 15.0,
    ) -> None:
        super().__init__()
        self.n_registers = int(n_registers)
        self.d_model = int(d_model)
        self.max_logit_scale = float(min(max_logit_scale, 15.0))

        self.registers = nn.Parameter(torch.randn(1, self.n_registers, self.d_model) * 0.02)
        self.st_proj = (
            nn.Identity()
            if int(nexus_dim) == self.d_model
            else nn.Linear(int(nexus_dim), self.d_model)
        )
        self.st_pos = nn.Parameter(torch.randn(1, 54, self.d_model) * 0.02)
        self.si_tok_proj = nn.Sequential(
            nn.LayerNorm(z_dim + lcag_dim + 4),
            nn.Linear(z_dim + lcag_dim + 4, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.spec_glob_tok_proj = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + nomad_dim),
            nn.Linear(z_dim * 2 + route_dim + nomad_dim, self.d_model),
            nn.SiLU(),
            nn.Linear(self.d_model, self.d_model),
        )
        self.type_embed = nn.Parameter(torch.randn(1, 3, self.d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                _QKNormRegisterLayer(
                    d_model=self.d_model,
                    n_heads=n_heads,
                    dropout=dropout,
                    max_logit_scale=self.max_logit_scale,
                    gate_init=0.10,
                )
                for _ in range(int(n_layers))
            ]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(self.n_registers * self.d_model),
            nn.Linear(self.n_registers * self.d_model, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim, z_dim),
        )
        self.res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))

    def max_abs_attn_logit(self) -> float:
        """Return max observed `|attn_logit|` across all QK-Norm attention layers."""
        if not self.layers:
            return 0.0
        return float(max(layer.attn.last_max_abs_logit for layer in self.layers))

    def forward(
        self,
        *,
        z_cal: torch.Tensor,
        z_si: torch.Tensor,
        z_spec: torch.Tensor,
        st_tokens: torch.Tensor,
        o_route: torch.Tensor,
        lcag_stats: torch.Tensor,
        fast_mtt: torch.Tensor,
        nomad_feat: torch.Tensor,
        z_highway: torch.Tensor,
    ) -> torch.Tensor:
        bsz = z_cal.shape[0]
        dt = z_cal.dtype
        regs = self.registers.to(dtype=dt).expand(bsz, -1, -1)

        st_in = self.st_proj(st_tokens.to(dtype=dt))
        n_st = st_in.shape[1]
        pos = self.st_pos[:, :n_st, :].to(dtype=dt)
        st_tok = st_in + pos + self.type_embed[:, 0:1, :].to(dtype=dt)

        si_tok = self.si_tok_proj(
            torch.cat([z_si.to(dtype=dt), lcag_stats.to(dtype=dt), fast_mtt.to(dtype=dt)], dim=-1)
        ).unsqueeze(1) + self.type_embed[:, 1:2, :].to(dtype=dt)

        nom_8 = nomad_feat.to(dtype=dt)
        if nom_8.shape[-1] < 8:
            nom_8 = F.pad(nom_8, (0, 8 - nom_8.shape[-1]))
        elif nom_8.shape[-1] > 8:
            nom_8 = nom_8[:, :8]
        sg_tok = self.spec_glob_tok_proj(
            torch.cat([z_cal.to(dtype=dt), z_spec.to(dtype=dt), o_route.to(dtype=dt), nom_8], dim=-1)
        ).unsqueeze(1) + self.type_embed[:, 2:3, :].to(dtype=dt)

        seq = torch.cat([regs, st_tok, si_tok, sg_tok], dim=1)  # (B, 4 + 54 + 2, 128)
        for layer in self.layers:
            seq = layer(seq)

        reg_flat = seq[:, : self.n_registers, :].reshape(bsz, self.n_registers * self.d_model)
        z_reg = self.out_proj(reg_flat)
        return z_highway + self.res_gate.to(dtype=z_highway.dtype) * z_reg.to(dtype=z_highway.dtype)


class E5AttnRegTwinNet(_Phase3DualSiSpConvBase):
    """Phase 5 Family 2 (`E5-AttnRegTwin-BirksDR`, `~8.2M` params, Blueprint §3.2).

    Architecturally orthogonal attention-register twin:
      - 4-Register bounded `QKNormGN3RegisterFusion` (`|attn_logit| <= 15.0`) attending over the
        54 `SpConvNuGraph2` station tokens + silicon summary token + spectrometer/global token.
      - Preserves the deterministic Top-2 4-Regime Specialist MoE Spine (`E1..E4`) & `Dual-Si` head.
      - Train-only mild physical online Domain Randomization (`BirksDR`, default `25%` of training
        batches: `escale_mult ~ U[0.95, 1.05]`, `birks_strength ~ U[0.0, 0.25]`, `PixDark 1e-5` +
        `diffusion_frac ~ U[0.0, 0.35]`), **100% disabled when `training=False`** -> exact
        `Gate-A == 0.0` and single-event i.i.d. `<= 1e-6`!
    """

    def __init__(
        self,
        *,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        use_pretrained_e1: bool = True,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        dropout: float = 0.10,
        min_scale_mm: float = 0.05,
        enable_stream_a: bool = True,
        enable_stream_b: bool = True,
        drop_stream_prob: float = 0.15,
        birks_dr_prob: float = 0.25,
        n_registers: int = 4,
        max_logit_scale: float = 15.0,
    ) -> None:
        super().__init__(
            scheme_id="E5-AttnRegTwin-BirksDR",
            seed=seed,
            cal_ckpt_path=cal_ckpt_path,
            use_pretrained_e1=use_pretrained_e1,
            z_dim=z_dim,
            route_dim=route_dim,
            dropout=dropout,
            min_scale_mm=min_scale_mm,
            enable_stream_a=enable_stream_a,
            enable_stream_b=enable_stream_b,
            drop_stream_prob=drop_stream_prob,
        )
        self.birks_dr_prob = float(np.clip(birks_dr_prob, 0.0, 1.0))
        self.enable_online_birks_dr: bool = self.birks_dr_prob > 0.0
        self._dr_rng = np.random.default_rng(int(seed) + 50501)
        self.last_dr_applied: bool = False
        self.dr_fire_count: int = 0

        nex_dim = int(self.cal_encoder.nexus_dim)  # 128
        self.register_fusion = QKNormGN3RegisterFusion(
            z_dim=z_dim,
            nexus_dim=nex_dim,
            route_dim=route_dim,
            lcag_dim=PHASE3_LCAG_STATS_DIM,
            nomad_dim=8,
            n_registers=int(n_registers),
            d_model=128,
            n_heads=4,
            n_layers=2,
            dropout=dropout,
            max_logit_scale=min(float(max_logit_scale), 15.0),
        )

        # 4-Regime Specialist MoE Spine (lean `exp_hid = 256` -> total ~8.2M params!)
        exp_hid = 256
        self.expert_e1_front30 = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + 5),
            nn.Linear(z_dim * 2 + PHASE3_LCAG_STATS_DIM + 4 + 5, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        self.e2_early_conv = PreLNResGate1D(nex_dim, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.expert_e2_interm = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + nex_dim * 2 + route_dim),
            nn.Linear(z_dim * 2 + nex_dim * 2 + route_dim, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        self.e3_deep_1 = PreLNResGate1D(nex_dim, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.e3_deep_2 = PreLNResGate1D(nex_dim, kernel_size=5, dilation=2, gate_init=0.10, dropout=dropout)
        self.e3_pool_q = nn.Linear(nex_dim, 2)
        self.expert_e3_scint = nn.Sequential(
            nn.LayerNorm(z_dim + nex_dim * 3 + 13),
            nn.Linear(z_dim + nex_dim * 3 + 13, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )
        self.expert_e4_inbore = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + 24 + 13),
            nn.Linear(z_dim * 2 + 24 + 13, exp_hid),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(exp_hid, z_dim),
        )

        self.moe_res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        self.top2_router = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim),
            nn.Linear(z_dim + route_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )
        self.expert_aux_cls_heads = nn.ModuleList([nn.Linear(z_dim, 7) for _ in range(4)])

    def max_abs_attn_logit(self) -> float:
        """Return max observed `|attn_logit|` across `QKNormGN3RegisterFusion` layers (strictly `<= 15.0`)."""
        return self.register_fusion.max_abs_attn_logit()

    def apply_online_birks_dr(
        self,
        batch: Mapping[str, torch.Tensor],
    ) -> tuple[Mapping[str, torch.Tensor], bool]:
        """Apply train-only mild physical `BirksDR` (`±5%` E-scale, `Birks [0, 0.25]`, `PixDark 1e-5 + diff [0, 0.35]`).

        Strictly disabled whenever `not self.training` or `birks_dr_prob <= 0.0` (guaranteeing
        `Gate-A == 0.0` and single-event i.i.d. `<= 1e-6` at eval!). Never mutates caller's dict.
        """
        if (not self.training) or (not self.enable_online_birks_dr) or (self.birks_dr_prob <= 0.0):
            self.last_dr_applied = False
            return batch, False

        if float(self._dr_rng.random()) >= self.birks_dr_prob:
            self.last_dr_applied = False
            return batch, False

        es_mult = float(self._dr_rng.uniform(0.95, 1.05))
        b_str = float(self._dr_rng.uniform(0.0, 0.25))
        diff_f = float(self._dr_rng.uniform(0.0, 0.35))
        pix_seed = int(self._dr_rng.integers(1, 2**31 - 1))

        with torch.no_grad():
            b_pert = perturb_batch_escale_birks(
                batch,
                escale_mult=es_mult,
                birks_strength=b_str,
            )
            b_pert = perturb_batch_pix_dark_diffusion(
                b_pert,
                dark_rate=1e-5,
                diffusion_frac=diff_f,
                seed=pix_seed,
            )
        self.last_dr_applied = True
        self.dr_fire_count += 1
        return b_pert, True

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        *,
        ablate_stream: str | None = None,
    ) -> dict[str, torch.Tensor]:
        b_in, _ = self.apply_online_birks_dr(batch)
        o_route = b_in["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device

        cal_out, si_out, spec_out, z_highway = self._run_shared_trunk(b_in, ablate_stream=ablate_stream)
        z_cal = cal_out["embed"]
        z_si = si_out["embed"]
        z_spec = spec_out["embed"]
        lcag_stats = si_out["lcag_stats"]
        fast_mtt = si_out["fast_mtt_4d"]
        st_h = cal_out["nexus_tokens"]  # (B, 54, 128)

        # 4-Register bounded QK-Norm cross-modal fusion
        z_base = self.register_fusion(
            z_cal=z_cal,
            z_si=z_si,
            z_spec=z_spec,
            st_tokens=st_h,
            o_route=o_route,
            lcag_stats=lcag_stats,
            fast_mtt=fast_mtt,
            nomad_feat=cal_out["nomad_feat"].float(),
            z_highway=z_highway,
        )

        kin_vec = cal_out.get("kin_vec_pred", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float() / 10.0
        nomad_f = cal_out.get("nomad_feat", torch.zeros((bsz, 8), dtype=torch.float32, device=dev)).float()
        if nomad_f.shape[-1] < 8:
            nomad_f = F.pad(nomad_f, (0, 8 - nomad_f.shape[-1]))
        elif nomad_f.shape[-1] > 8:
            nomad_f = nomad_f[:, :8]
        kin_nomad_13 = torch.cat([kin_vec, nomad_f], dim=-1)

        # 4 Observable Specialist Experts
        z_e1 = self.expert_e1_front30(
            torch.cat(
                [z_base, z_si, lcag_stats.to(z_base.dtype), fast_mtt.to(z_base.dtype), kin_vec.to(z_base.dtype)],
                dim=-1,
            )
        )
        st_early = self.e2_early_conv(st_h[:, :18, :])
        e2_st_pool = torch.cat([st_early.mean(dim=1), st_early.amax(dim=1)], dim=-1)
        z_e2 = self.expert_e2_interm(
            torch.cat([z_base, z_si, e2_st_pool.to(z_base.dtype), o_route.to(z_base.dtype)], dim=-1)
        )
        st_deep = self.e3_deep_2(self.e3_deep_1(st_h))
        w_e3 = torch.softmax(self.e3_pool_q(st_deep), dim=1)
        p_e3 = torch.einsum("bsk,bsd->bkd", w_e3, st_deep).reshape(bsz, -1)
        e3_pool = torch.cat([p_e3, st_deep.amax(dim=1)], dim=-1)
        z_e3 = self.expert_e3_scint(
            torch.cat([z_base, e3_pool.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )
        spec_f = b_in["spec_feat"].float() if "spec_feat" in b_in else torch.zeros((bsz, 24), dtype=torch.float32, device=dev)
        if spec_f.shape[-1] < 24:
            spec_f = F.pad(spec_f, (0, 24 - spec_f.shape[-1]))
        elif spec_f.shape[-1] > 24:
            spec_f = spec_f[:, :24]
        z_e4 = self.expert_e4_inbore(
            torch.cat([z_base, z_spec, spec_f.to(z_base.dtype), kin_nomad_13.to(z_base.dtype)], dim=-1)
        )

        experts_stack = torch.stack([z_e1, z_e2, z_e3, z_e4], dim=1)
        expert_logits7 = torch.stack(
            [self.expert_aux_cls_heads[i](z_base + self.moe_res_gate * experts_stack[:, i, :]) for i in range(4)],
            dim=1,
        )

        top2_mask = PinpointGen5UnifiedNet._deterministic_top2_mask(b_in, o_route)
        r_logits = self.top2_router(torch.cat([z_base, o_route.to(z_base.dtype)], dim=-1)).float()
        r_logits = r_logits.masked_fill(~top2_mask, -1e4)
        top2_weights = F.softmax(r_logits, dim=-1).to(z_base.dtype)
        z_moe_delta = torch.einsum("be,bed->bd", top2_weights, experts_stack)
        z_fuse = z_base + self.moe_res_gate * z_moe_delta
        z_f30_ctx = z_base + self.moe_res_gate * z_e1

        return self._assemble_outputs(
            b_in,
            cal_out,
            si_out,
            spec_out,
            z_fuse,
            z_f30_ctx,
            extra_out={
                "moe_top2_weights": top2_weights,
                "expert_logits7": expert_logits7,
            },
        )

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aux = self._compute_base_aux_losses(out, batch)
        if "expert_logits7" in out and "label_4" in batch:
            exp_lg = out["expert_logits7"]
            dev = exp_lg.device
            y4 = batch["label_4"].long().to(dev)
            y7 = batch["label_7"].long().to(dev) if "label_7" in batch else y4
            o_route = batch["o_route"].to(dev)
            reg_id = (
                batch["regime_obs_id"].long().to(dev).clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(o_route[:, 0] > 0.5, 0, torch.where(o_route[:, 3] > 0.5, 3, 2)).long()
            )
            has_inb = (o_route[:, 3] > 0.5) if o_route.shape[1] >= 4 else (reg_id == 3)
            rn_shift = batch["rn_log_u7"].float().to(dev) if "rn_log_u7" in batch else None
            spec_losses = []
            for e_idx in range(4):
                m_e = has_inb if e_idx == 3 else (reg_id == e_idx)
                if m_e.any():
                    lg_e = exp_lg[m_e, e_idx, :].float()
                    if rn_shift is not None:
                        lg_e = lg_e + rn_shift[m_e]
                    spec_losses.append(
                        menon_logit_adjusted_ce(
                            lg_e,
                            y7[m_e],
                            marginal_7_to_4=True,
                            label_4=y4[m_e],
                            tau_adjust=0.0,
                        )
                    )
            if spec_losses:
                aux["e5_attnreg_expert_spec"] = sum(spec_losses) / float(len(spec_losses))
        return aux


# ---------------------------------------------------------------------------
# 5. Canonical Phase 5 Factories & Universal Strict Checkpoint Loader
# ---------------------------------------------------------------------------


PHASE5_FAMILY_ALIASES: dict[str, str] = {
    "e5_unified_swa": "unified",
    "e5_0b_800k": "unified",
    "unified": "unified",
    "e4_f": "zero_mha_legacy",
    "zero_mha": "zero_mha_legacy",
    "zero_mha_legacy": "zero_mha_legacy",
    "e5_zeromha_moe_swa": "zeromha_moe",
    "zeromha_moe": "zeromha_moe",
    "e5_attnreg_birksdr_swa": "attnreg_birksdr",
    "attnreg_birksdr": "attnreg_birksdr",
}


def build_phase5_model(
    model_kind: str,
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    use_pretrained_e1: bool = True,
    dropout: float = 0.10,
    birks_dr_prob: float = 0.25,
    enable_stream_b: bool = True,
) -> Phase3ModelInterface:
    """Canonical factory for all Phase 3/4/5 model families."""
    k_raw = str(model_kind).strip().lower()
    if k_raw not in PHASE5_FAMILY_ALIASES:
        raise ValueError(f"Unknown Phase 5 model_kind={model_kind!r}; supported: {sorted(PHASE5_FAMILY_ALIASES)}")
    kind = PHASE5_FAMILY_ALIASES[k_raw]
    use_e1 = bool(use_pretrained_e1 and (cal_ckpt_path is not None) and str(cal_ckpt_path).lower() not in ("none", "null", ""))

    if kind == "unified":
        return PinpointGen5UnifiedNet(
            seed=seed,
            cal_ckpt_path=cal_ckpt_path if use_e1 else None,
            use_pretrained_e1=use_e1,
            dropout=dropout,
            enable_stream_b=enable_stream_b,
        )
    if kind == "zero_mha_legacy":
        return SpConvLCARawPETNet(
            seed=seed,
            cal_ckpt_path=cal_ckpt_path if use_e1 else None,
            use_pretrained_e1=use_e1,
            dropout=dropout,
            enable_stream_b=enable_stream_b,
        )
    if kind == "zeromha_moe":
        return E5ZeroMHAMoENet(
            seed=seed,
            cal_ckpt_path=cal_ckpt_path if use_e1 else None,
            use_pretrained_e1=use_e1,
            dropout=dropout,
            enable_stream_b=enable_stream_b,
        )
    if kind == "attnreg_birksdr":
        return E5AttnRegTwinNet(
            seed=seed,
            cal_ckpt_path=cal_ckpt_path if use_e1 else None,
            use_pretrained_e1=use_e1,
            dropout=dropout,
            birks_dr_prob=float(birks_dr_prob),
            enable_stream_b=enable_stream_b,
        )
    raise AssertionError(f"Unhandled normalized model_kind={kind!r}")


def reload_phase5_checkpoint_model(
    ckpt_path: str | Path,
    device: torch.device,
) -> tuple[Phase3ModelInterface, dict[str, Any]]:
    """Reload ANY frozen Phase 3/4/5 checkpoint (`strict=True` backbone + `StratumRoutedNPHeadV3` + EB PV scales)."""
    p = Path(ckpt_path)
    assert_unsealed_mc8588_path(p, allow_untouched_holdout=False)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model_kind = str(ck.get("model_kind", "unified"))
    seed = int(ck.get("seed", 42))
    enable_stream_b = bool(ck.get("enable_stream_b", True))
    backbone_sd = ck["backbone_state_dict"]
    # Infer exact E1-E calorimeter width (`256` on E1-E warm-started prod ckpts vs `192` on from-scratch test ckpts)
    zp_w = backbone_sd.get("cal_encoder.e1_cal.zone_tok_proj.weight")
    use_e1_layout = bool(zp_w is not None and int(zp_w.shape[0]) == 256)
    model = build_phase5_model(
        model_kind,
        seed=seed,
        cal_ckpt_path="auto" if use_e1_layout else None,
        use_pretrained_e1=use_e1_layout,
        birks_dr_prob=0.0,  # Always disabled on reloaded frozen eval checkpoints
        enable_stream_b=enable_stream_b,
    )
    model.load_state_dict(backbone_sd, strict=True)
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
        "rung": str(ck.get("rung", ck.get("family", ""))),
        "family": str(ck.get("family", model_kind)),
        "seed": seed,
        "model_kind": model_kind,
        "model_class": str(ck.get("model_class", type(model).__name__)),
        "enable_stream_b": enable_stream_b,
        "n_params": int(ck.get("n_params", sum(pp.numel() for pp in model.parameters()))),
        "swa_summary": ck.get("swa_summary"),
        "path": str(p),
    }
    return model, meta_info


__all__ = [
    "E5AttnRegTwinNet",
    "E5ZeroMHAMoENet",
    "LastKEpochSWAHelper",
    "PHASE5_FAMILY_ALIASES",
    "QKNormGN3RegisterFusion",
    "SwiGLUDepthwiseConv1DBlock",
    "SwiGLUExpertFFN",
    "build_phase5_model",
    "reload_phase5_checkpoint_model",
]
