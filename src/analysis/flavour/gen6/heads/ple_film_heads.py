"""Stage V Main Heads: Observable-FiLM x 2-Layer 3-Cluster TaskPLE & CleanMoE54St fallback.

Strictly follows Pinpoint-Gen6 architecture:
- ZERO `sally_head` (permanently removed!).
- ZERO `BatchNorm`, ZERO `.item()`/`.any()` host syncs, strictly single-event i.i.d.
- All-54-station visibility (fixes Gen5 `e2_interm [:18]` truncation).
- Outputs canonical FP32 main heads (`logits7`, `probs4`, `s_tau`, `proc5_logits`, `charm_logit`,
  `v_pv_mm`, `scale_pv_mm`, `v_sv_mm`, `sv_logit`) plus auxiliary kink/energy/Sophon-44 heads.
"""

from __future__ import annotations

from typing import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.fusion.mcs_hgpf_uot import RMSNorm, SwiGLUFFN, _is_fp16_active


def logits7_to_probs4_and_stau_fp32(logits7: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert 7-class logits [eCC, mu-, mu+, tau_e, tau_mu, tau_had, NC] to 4-class probs and s_tau.

    4-class order: [0: eCC, 1: muCC (1+2), 2: nutau (3+4+5), 3: NC (6)].
    s_tau = log(p_tau / (1 - p_tau)) = logsumexp(logits7[:, 3:6]) - logsumexp(logits7[:, [0,1,2,6]]).
    """
    dev = logits7.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        lg = logits7.float()
        p7 = F.softmax(lg, dim=-1)
        p_e = p7[:, 0]
        p_mu = p7[:, 1] + p7[:, 2]
        p_tau = p7[:, 3] + p7[:, 4] + p7[:, 5]
        p_nc = p7[:, 6]
        probs4 = torch.stack([p_e, p_mu, p_tau, p_nc], dim=-1)
        probs4 = probs4 / probs4.sum(dim=-1, keepdim=True).clamp_min(1e-12)

        lse_tau = torch.logsumexp(lg[:, 3:6], dim=-1)
        lse_bg = torch.logsumexp(torch.stack([lg[:, 0], lg[:, 1], lg[:, 2], lg[:, 6]], dim=-1), dim=-1)
        s_tau = lse_tau - lse_bg
        return probs4, s_tau


class ObservableFiLM(nn.Module):
    """Zero-initialized residual affine FiLM conditioned on pure-observable regime vector o_route."""

    def __init__(self, dim: int, o_dim: int = 8) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.proj = nn.Sequential(
            nn.Linear(o_dim, max(32, o_dim * 4)),
            nn.SiLU(),
            nn.Linear(max(32, o_dim * 4), 2 * dim),
        )
        # Zero-init final layer so initial modulation is exact identity: (1 + 0) * norm(h) + 0
        nn.init.zeros_(self.proj[-1].weight)
        nn.init.zeros_(self.proj[-1].bias)

    def forward(self, h: torch.Tensor, o_route: torch.Tensor) -> torch.Tensor:
        gb = self.proj(o_route.to(h.dtype))
        gamma, beta = gb.chunk(2, dim=-1)
        if h.ndim == 3:
            gamma = gamma.unsqueeze(1)
            beta = beta.unsqueeze(1)
        return (1.0 + gamma) * self.norm(h) + beta


class _PLEExpert(nn.Module):
    """Compact Sandwich-RMSNorm residual SwiGLU expert for Task-PLE & CleanMoE54St.

    Applies pre- and post-FFN RMSNorm (Gemma-2 2024) with small-init residual gate (nGPT 2025)
    to prevent unbounded activation/weight growth under constant-LR WSD training.
    """

    def __init__(
        self,
        dim: int,
        hidden_dim: int | None = None,
        dropout: float = 0.08,
        res_gate_init: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, hidden_dim=hidden_dim, dropout=dropout)
        self.out_norm = RMSNorm(dim)
        self.res_gate = nn.Parameter(torch.full((dim,), float(res_gate_init)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        delta = self.out_norm(self.ffn(self.norm(x)))
        return x + self.res_gate.to(x.dtype) * delta


class _TaskPLELayer(nn.Module):
    """Single Progressive Layered Extraction (PLE / CGC) layer with 2 shared + 3 task-cluster experts.

    Task cluster k in {cls, vtx, kin_topo} reads ONLY shared experts + its own cluster expert,
    structurally blocking negative transfer between conflicting classification and regression gradients.
    """

    def __init__(self, dim: int, o_dim: int = 8, dropout: float = 0.08) -> None:
        super().__init__()
        # Compact expert bottleneck matching Proposal D-1 (~1.35M PLE budget) across nested tiers
        h_dim = 160 if dim <= 256 else (192 if dim <= 384 else 96)
        self.shared_experts = nn.ModuleList(
            [_PLEExpert(dim, hidden_dim=h_dim, dropout=dropout) for _ in range(2)]
        )
        self.cls_expert = _PLEExpert(dim, hidden_dim=h_dim, dropout=dropout)
        self.vtx_expert = _PLEExpert(dim, hidden_dim=h_dim, dropout=dropout)
        self.kin_expert = _PLEExpert(dim, hidden_dim=h_dim, dropout=dropout)

        # Gates: 3 candidates per task cluster (2 shared + 1 task-specific) with small init (X-MoE / ST-MoE)
        self.gate_cls = nn.Linear(dim + o_dim, 3)
        self.gate_vtx = nn.Linear(dim + o_dim, 3)
        self.gate_kin = nn.Linear(dim + o_dim, 3)
        # Shared gate aggregates all 5 experts for next PLE layer's shared input
        self.gate_shared = nn.Linear(dim + o_dim, 5)
        for g_lin in (self.gate_cls, self.gate_vtx, self.gate_kin, self.gate_shared):
            nn.init.normal_(g_lin.weight, mean=0.0, std=0.02)
            nn.init.zeros_(g_lin.bias)

        self.film_cls = ObservableFiLM(dim, o_dim)
        self.film_vtx = ObservableFiLM(dim, o_dim)
        self.film_kin = ObservableFiLM(dim, o_dim)

    def forward(
        self,
        h_shared: torch.Tensor,
        h_cls: torch.Tensor,
        h_vtx: torch.Tensor,
        h_kin: torch.Tensor,
        o_route: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s0 = self.shared_experts[0](h_shared)
        s1 = self.shared_experts[1](h_shared)
        e_cls = self.cls_expert(h_cls)
        e_vtx = self.vtx_expert(h_vtx)
        e_kin = self.kin_expert(h_kin)

        o_f = o_route.float()
        o_t = o_route.to(h_shared.dtype)
        dev = h_shared.device

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            r_cls_in = torch.cat([F.normalize(h_cls.float(), dim=-1, eps=1e-6), o_f], dim=-1)
            r_vtx_in = torch.cat([F.normalize(h_vtx.float(), dim=-1, eps=1e-6), o_f], dim=-1)
            r_kin_in = torch.cat([F.normalize(h_kin.float(), dim=-1, eps=1e-6), o_f], dim=-1)
            r_sh_in = torch.cat([F.normalize(h_shared.float(), dim=-1, eps=1e-6), o_f], dim=-1)

            lg_cls = self.gate_cls(r_cls_in.to(self.gate_cls.weight.dtype)).float()
            lg_vtx = self.gate_vtx(r_vtx_in.to(self.gate_vtx.weight.dtype)).float()
            lg_kin = self.gate_kin(r_kin_in.to(self.gate_kin.weight.dtype)).float()
            lg_sh = self.gate_shared(r_sh_in.to(self.gate_shared.weight.dtype)).float()

            z_loss = 0.25 * (
                (torch.logsumexp(lg_cls, dim=-1) ** 2).mean()
                + (torch.logsumexp(lg_vtx, dim=-1) ** 2).mean()
                + (torch.logsumexp(lg_kin, dim=-1) ** 2).mean()
                + (torch.logsumexp(lg_sh, dim=-1) ** 2).mean()
            )
            w_cls_f = F.softmax(lg_cls, dim=-1)
            w_vtx_f = F.softmax(lg_vtx, dim=-1)
            w_kin_f = F.softmax(lg_kin, dim=-1)
            w_sh_f = F.softmax(lg_sh, dim=-1)

        if _is_fp16_active(h_shared) or _is_fp16_active(s0):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                s0_f = s0.float()
                s1_f = s1.float()
                e_cls_f = e_cls.float()
                e_vtx_f = e_vtx.float()
                e_kin_f = e_kin.float()
                out_cls = w_cls_f[:, 0:1] * s0_f + w_cls_f[:, 1:2] * s1_f + w_cls_f[:, 2:3] * e_cls_f
                out_vtx = w_vtx_f[:, 0:1] * s0_f + w_vtx_f[:, 1:2] * s1_f + w_vtx_f[:, 2:3] * e_vtx_f
                out_kin = w_kin_f[:, 0:1] * s0_f + w_kin_f[:, 1:2] * s1_f + w_kin_f[:, 2:3] * e_kin_f
                out_sh = (
                    w_sh_f[:, 0:1] * s0_f
                    + w_sh_f[:, 1:2] * s1_f
                    + w_sh_f[:, 2:3] * e_cls_f
                    + w_sh_f[:, 3:4] * e_vtx_f
                    + w_sh_f[:, 4:5] * e_kin_f
                )
                if h_shared.dtype == torch.float16:
                    out_cls = out_cls.to(torch.float16)
                    out_vtx = out_vtx.to(torch.float16)
                    out_kin = out_kin.to(torch.float16)
                    out_sh = out_sh.to(torch.float16)
            out_cls = self.film_cls(out_cls, o_t)
            out_vtx = self.film_vtx(out_vtx, o_t)
            out_kin = self.film_kin(out_kin, o_t)
        else:
            w_cls = w_cls_f.to(h_shared.dtype)
            out_cls = w_cls[:, 0:1] * s0 + w_cls[:, 1:2] * s1 + w_cls[:, 2:3] * e_cls
            out_cls = self.film_cls(out_cls, o_t)

            w_vtx = w_vtx_f.to(h_shared.dtype)
            out_vtx = w_vtx[:, 0:1] * s0 + w_vtx[:, 1:2] * s1 + w_vtx[:, 2:3] * e_vtx
            out_vtx = self.film_vtx(out_vtx, o_t)

            w_kin = w_kin_f.to(h_shared.dtype)
            out_kin = w_kin[:, 0:1] * s0 + w_kin[:, 1:2] * s1 + w_kin[:, 2:3] * e_kin
            out_kin = self.film_kin(out_kin, o_t)

            w_sh = w_sh_f.to(h_shared.dtype)
            out_sh = (
                w_sh[:, 0:1] * s0
                + w_sh[:, 1:2] * s1
                + w_sh[:, 2:3] * e_cls
                + w_sh[:, 3:4] * e_vtx
                + w_sh[:, 4:5] * e_kin
            )
        return out_sh, out_cls, out_vtx, out_kin, z_loss, w_sh_f


class _SharedOutputHeadsMixin(nn.Module):
    """Canonical Stage-1 immutable main & auxiliary output projections (ZERO sally_head!)."""

    def _init_output_heads(
        self,
        d_fuse: int,
        o_dim: int = 8,
        min_scale_mm: float = 0.0025,
    ) -> None:
        self.min_scale_mm = float(min_scale_mm)

        # Immutable Stage-1 main classification & heavy-flavour heads (FP32 output)
        self.cls_norm = RMSNorm(d_fuse)
        self.proj_logits7 = nn.Linear(d_fuse, 7)
        self.proj_proc5 = nn.Linear(d_fuse, 5)
        self.proj_charm = nn.Linear(d_fuse, 1)

        # Auxiliary PV / SV / Kink heads (anchored on observable v_anchor_mm or floorless NDIVE-v2)
        self.vtx_norm = RMSNorm(d_fuse)
        self.pv_head_si = nn.Sequential(
            nn.Linear(d_fuse + o_dim + 4, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 6),  # [dx, dy, dz, raw_sx, raw_sy, raw_sz]
        )
        self.pv_head_scint = nn.Sequential(
            nn.Linear(d_fuse + o_dim + 4, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 6),
        )
        self.sv_head = nn.Sequential(
            nn.Linear(d_fuse + o_dim + 8, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 4),  # [sv_dx, sv_dy, sv_dz, sv_logit]
        )
        # Learned confidence-gated blend logit for NDIVE PV/SV (sigmoid(-1.73) ~= 0.15 at init)
        self.ndive_blend_logit = nn.Parameter(torch.tensor(-1.73, dtype=torch.float32))
        self.kink_head = nn.Linear(d_fuse, 4)  # [kink_logit, d_dca, theta_kink, log_pT_kink]

        # Auxiliary kinematics & Phase-0C Sophon-44 head (NO sally_head!)
        self.kin_norm = RMSNorm(d_fuse)
        self.energy_head = nn.Linear(d_fuse, 2)  # [log_e_vis_gev, log_e_nu_gev]
        self.sophon44_head = nn.Linear(d_fuse, 44)

    def _compute_heads(
        self,
        h_cls: torch.Tensor,
        h_vtx: torch.Tensor,
        h_kin: torch.Tensor,
        o_route: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        has_si_obs: torch.Tensor,
        fastmtt_v2_feat: torch.Tensor,
        vtx_dict: Mapping[str, torch.Tensor] | None = None,
        fmpe_post_stats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = h_cls.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            hc = self.cls_norm(h_cls).float()
            hv = self.vtx_norm(h_vtx).float()
            hk = self.kin_norm(h_kin).float()
            o_f = o_route.float()
            anc = v_anchor_mm.float()
            has_si_f = has_si_obs.to(device=dev, dtype=torch.float32)

            if fmpe_post_stats is not None:
                # Residual modulation from TauShell-FMPE posterior stats when enabled
                hc = hc + F.pad(fmpe_post_stats.float(), (0, max(0, hc.shape[-1] - fmpe_post_stats.shape[-1])))[:, : hc.shape[-1]] * 0.05

            logits7 = self.proj_logits7(hc)
            probs4, s_tau = logits7_to_probs4_and_stau_fp32(logits7)
            proc5_logits = self.proj_proc5(hc)
            charm_logit = self.proj_charm(hc).squeeze(-1)

            anchor_norm = torch.stack(
                [
                    anc[:, 0] / 150.0,
                    anc[:, 1] / 150.0,
                    (anc[:, 2] + 2400.0) / 700.0,
                    has_si_f,
                ],
                dim=-1,
            )
            pv_in = torch.cat([hv, o_f, anchor_norm], dim=-1)
            pv_si_raw = self.pv_head_si(pv_in)
            pv_sc_raw = self.pv_head_scint(pv_in)
            si_m = (has_si_f > 0.5).unsqueeze(-1)

            # Wide smooth Front30/Interm PV offset (+/-120 mm, linear regime covers 45.1 mm W_Front anchor offset)
            v_pv_neural = anc + torch.where(
                si_m,
                120.0 * torch.tanh(pv_si_raw[:, :3] / 6.0),
                pv_sc_raw[:, :3] * 15.0,
            )
            scale_pv_neural = self.min_scale_mm + F.softplus(
                torch.where(si_m, pv_si_raw[:, 3:6], pv_sc_raw[:, 3:6])
            )

            # Learned confidence-gated blend with floorless FP64 NDIVE-Billoir-v2 vertex (alpha_init ~= 0.15)
            # ONLY when >=2 valid tracks exist & NDIVE vertex is finite (blocks early 0.90 hijack!).
            alpha_ndive = torch.sigmoid(self.ndive_blend_logit.float())
            if vtx_dict is not None and "vtx_xyz_mm" in vtx_dict and "vtx_cov_mm2" in vtx_dict:
                ndive_pv = vtx_dict["vtx_xyz_mm"][:, 0, :].float()
                ndive_cov = vtx_dict["vtx_cov_mm2"][:, 0, :, :].float()
                ndive_sc = torch.sqrt(
                    torch.diagonal(ndive_cov, dim1=-2, dim2=-1).clamp_min(self.min_scale_mm ** 2)
                )
                if "trk_mask" in vtx_dict:
                    has_2trk = vtx_dict["trk_mask"].bool().sum(dim=1, keepdim=True) >= 2
                else:
                    has_2trk = torch.ones_like(si_m, dtype=torch.bool)
                has_ndive = si_m & has_2trk & torch.isfinite(ndive_pv).all(dim=-1, keepdim=True)
                ndive_pv_safe = torch.where(has_ndive, ndive_pv, v_pv_neural.detach())
                v_pv_blend = alpha_ndive * ndive_pv_safe + (1.0 - alpha_ndive) * v_pv_neural
                v_pv_mm = torch.where(has_ndive, v_pv_blend, v_pv_neural)
                ndive_sc_ok = has_ndive & torch.isfinite(ndive_sc).all(dim=-1, keepdim=True)
                ndive_sc_safe = torch.where(ndive_sc_ok, ndive_sc, scale_pv_neural.detach())
                scale_pv_blend = torch.sqrt(
                    (alpha_ndive * ndive_sc_safe).pow(2) + ((1.0 - alpha_ndive) * scale_pv_neural).pow(2)
                ).clamp_min(self.min_scale_mm)
                scale_pv_mm = torch.where(ndive_sc_ok, scale_pv_blend, scale_pv_neural)
            else:
                v_pv_mm = v_pv_neural
                scale_pv_mm = scale_pv_neural

            sv_raw = self.sv_head(torch.cat([hv, o_f, fastmtt_v2_feat.float()], dim=-1))
            v_sv_neural = v_pv_mm + 20.0 * torch.tanh(sv_raw[:, :3] / 20.0)
            if vtx_dict is not None and "sv_slots_mm" in vtx_dict:
                ndive_sv = vtx_dict["sv_slots_mm"][:, 0, :].float()
                sv_finite = torch.isfinite(ndive_sv).all(dim=-1, keepdim=True)
                has_sv_ndive = (
                    (has_ndive & sv_finite)
                    if "vtx_xyz_mm" in vtx_dict and "vtx_cov_mm2" in vtx_dict
                    else (si_m & sv_finite)
                )
                ndive_sv_safe = torch.where(has_sv_ndive, ndive_sv, v_sv_neural.detach())
                v_sv_mm = torch.where(
                    has_sv_ndive,
                    alpha_ndive * ndive_sv_safe + (1.0 - alpha_ndive) * v_sv_neural,
                    v_sv_neural,
                )
            else:
                v_sv_mm = v_sv_neural
            sv_logit = sv_raw[:, 3]

            kink_pred = self.kink_head(hv)
            energy_pred = self.energy_head(hk)
            sophon44_logits = self.sophon44_head(hk)

        return {
            "logits7": logits7,
            "probs4": probs4,
            "s_tau": s_tau,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "v_pv_mm": v_pv_mm,
            "scale_pv_mm": scale_pv_mm,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "kink_pred": kink_pred,
            "energy_pred": energy_pred,
            "sophon44_logits": sophon44_logits,
            "h_cls": h_cls,
            "h_vtx": h_vtx,
            "h_kin": h_kin,
        }


class ObservableFiLMTaskPLEHeads(_SharedOutputHeadsMixin):
    """Stage V Engine II: Observable-FiLM x 2-Layer 3-Cluster TaskPLE Heads.

    Consumes anti-drowning readout `[z_iso || z_bulk || z_kin || z_joint || surprise || foveal || st_54]`,
    projects into `d_fuse`, applies Observable-FiLM + `n_ple_layers=2` 3-cluster Task-PLE,
    and produces all immutable Stage-1 predictions (NO `sally_head`).
    """

    def __init__(
        self,
        in_dim: int,
        d_fuse: int = 384,
        *,
        d_cal: int = 192,
        o_dim: int = 8,
        n_ple_layers: int = 2,
        dropout: float = 0.08,
        min_scale_mm: float = 0.0025,
    ) -> None:
        super().__init__()
        self.d_fuse = d_fuse
        # All-54-station calorimeter attention pooler (zero [:18] truncation!)
        self.st_gate = nn.Linear(d_cal, 1)
        self.st_proj = nn.Linear(d_cal, d_fuse // 2)

        self.in_proj = nn.Sequential(
            RMSNorm(in_dim + d_fuse // 2),
            nn.Linear(in_dim + d_fuse // 2, d_fuse),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fuse, d_fuse),
        )
        self.in_norm = RMSNorm(d_fuse)
        self.in_film = ObservableFiLM(d_fuse, o_dim)

        self.ple_layers = nn.ModuleList(
            [_TaskPLELayer(d_fuse, o_dim=o_dim, dropout=dropout) for _ in range(n_ple_layers)]
        )
        self._init_output_heads(d_fuse, o_dim=o_dim, min_scale_mm=min_scale_mm)

    def _pool_all_54_stations(self, st_h: torch.Tensor) -> torch.Tensor:
        w = F.softmax(self.st_gate(st_h).float(), dim=1).to(st_h.dtype)  # (B, 54, 1)
        pooled = (w * st_h).sum(dim=1)  # (B, d_cal)
        return self.st_proj(pooled)

    def forward(
        self,
        event_feat: torch.Tensor,
        st_h: torch.Tensor,
        o_route: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        has_si_obs: torch.Tensor,
        fastmtt_v2_feat: torch.Tensor,
        vtx_dict: Mapping[str, torch.Tensor] | None = None,
        fmpe_post_stats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        st_54 = self._pool_all_54_stations(st_h)  # All 54 stations!
        if _is_fp16_active(event_feat) and self.in_norm.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=event_feat.device.type, enabled=False):
                h0 = self.in_norm(self.in_proj(torch.cat([event_feat.float(), st_54.float()], dim=-1)))
                if event_feat.dtype == torch.float16:
                    h0 = h0.to(torch.float16)
        else:
            h0 = self.in_norm(self.in_proj(torch.cat([event_feat, st_54], dim=-1)))
        h0 = self.in_film(h0, o_route)

        h_sh = h0
        h_cls = h0
        h_vtx = h0
        h_kin = h0
        z_losses: list[torch.Tensor] = []
        last_w_sh: torch.Tensor | None = None
        for layer in self.ple_layers:
            h_sh, h_cls, h_vtx, h_kin, z_l, w_sh = layer(h_sh, h_cls, h_vtx, h_kin, o_route)
            z_losses.append(z_l)
            last_w_sh = w_sh

        router_z_loss = (
            torch.stack(z_losses).mean()
            if z_losses
            else torch.zeros((), dtype=torch.float32, device=h0.device)
        )
        if last_w_sh is not None:
            w4 = torch.stack(
                [last_w_sh[:, 0], last_w_sh[:, 1], last_w_sh[:, 2], last_w_sh[:, 3] + last_w_sh[:, 4]],
                dim=-1,
            )
            moe_gate_mean = w4.detach().float().mean(dim=0)
        else:
            w4 = torch.full((event_feat.shape[0], 4), 0.25, dtype=torch.float32, device=h0.device)
            moe_gate_mean = torch.full((4,), 0.25, dtype=torch.float32, device=h0.device)

        out = self._compute_heads(
            h_cls,
            h_vtx,
            h_kin,
            o_route,
            v_anchor_mm,
            has_si_obs,
            fastmtt_v2_feat,
            vtx_dict=vtx_dict,
            fmpe_post_stats=fmpe_post_stats,
        )
        out["z_event_trunk"] = h_sh
        out["router_z_loss"] = router_z_loss
        out["moe_gate_mean"] = moe_gate_mean
        out["moe_weights"] = w4
        return out


class CleanMoE54StHeads(_SharedOutputHeadsMixin):
    """Gen6-P0 clean 4-regime MoE control head (`mtl_head_mode="clean_moe_54st"`).

    Fixes Gen5 `e2_interm [:18]` truncation (all 4 experts see ALL 54 calorimeter stations),
    uses Sandwich-RMSNorm + small-init `res_gate` + X-MoE L2-normalized routing with direct
    physical `o_route[:, :4]` prior bias + ST-MoE `router_z_loss`, and removes `sally_head`.
    """

    def __init__(
        self,
        in_dim: int,
        d_fuse: int = 384,
        *,
        d_cal: int = 192,
        o_dim: int = 8,
        dropout: float = 0.08,
        min_scale_mm: float = 0.0025,
    ) -> None:
        super().__init__()
        self.d_fuse = d_fuse
        self.st_gate = nn.Linear(d_cal, 1)
        self.st_proj = nn.Linear(d_cal, d_fuse // 2)

        self.in_proj = nn.Sequential(
            RMSNorm(in_dim + d_fuse // 2),
            nn.Linear(in_dim + d_fuse // 2, d_fuse),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fuse, d_fuse),
        )
        self.in_norm = RMSNorm(d_fuse)
        self.router = nn.Linear(d_fuse + o_dim, 4)
        # Small-init router so physical o_route[:, :4] prior cleanly anchors Experts 0..3 from step 1
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router.bias)
        moe_h = 640 if d_fuse <= 256 else d_fuse * 2
        self.experts = nn.ModuleList(
            [_PLEExpert(d_fuse, hidden_dim=moe_h, dropout=dropout) for _ in range(4)]
        )
        self._init_output_heads(d_fuse, o_dim=o_dim, min_scale_mm=min_scale_mm)

    def forward(
        self,
        event_feat: torch.Tensor,
        st_h: torch.Tensor,
        o_route: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        has_si_obs: torch.Tensor,
        fastmtt_v2_feat: torch.Tensor,
        vtx_dict: Mapping[str, torch.Tensor] | None = None,
        fmpe_post_stats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        w_st = F.softmax(self.st_gate(st_h).float(), dim=1).to(st_h.dtype)
        st_54 = self.st_proj((w_st * st_h).sum(dim=1))
        if _is_fp16_active(event_feat) and self.in_norm.weight.dtype == torch.float32:
            with torch.amp.autocast(device_type=event_feat.device.type, enabled=False):
                h0 = self.in_norm(self.in_proj(torch.cat([event_feat.float(), st_54.float()], dim=-1)))
                if event_feat.dtype == torch.float16:
                    h0 = h0.to(torch.float16)
        else:
            h0 = self.in_norm(self.in_proj(torch.cat([event_feat, st_54], dim=-1)))

        dev = h0.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            router_in = torch.cat(
                [F.normalize(h0.float(), dim=-1, eps=1e-6), o_route.float()], dim=-1
            )
            router_logits = (
                self.router(router_in.to(self.router.weight.dtype)).float()
                + 2.0 * o_route[:, :4].float()
            )
            router_z_loss = (torch.logsumexp(router_logits, dim=-1) ** 2).mean()
            moe_weights = F.softmax(router_logits, dim=-1)  # (B, 4) float32
            moe_gate_mean = moe_weights.detach().mean(dim=0)  # (4,) float32

        exp_outs = torch.stack([exp(h0) for exp in self.experts], dim=1)  # (B, 4, D)
        if _is_fp16_active(h0) or _is_fp16_active(exp_outs):
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                h_out = torch.einsum("be,bed->bd", moe_weights, exp_outs.float())
                if h0.dtype == torch.float16:
                    h_out = h_out.to(torch.float16)
        else:
            g = moe_weights.to(h0.dtype)
            h_out = torch.einsum("be,bed->bd", g, exp_outs)

        out = self._compute_heads(
            h_out,
            h_out,
            h_out,
            o_route,
            v_anchor_mm,
            has_si_obs,
            fastmtt_v2_feat,
            vtx_dict=vtx_dict,
            fmpe_post_stats=fmpe_post_stats,
        )
        out["z_event_trunk"] = h_out
        out["router_z_loss"] = router_z_loss
        out["moe_gate_mean"] = moe_gate_mean
        out["moe_weights"] = moe_weights
        return out
