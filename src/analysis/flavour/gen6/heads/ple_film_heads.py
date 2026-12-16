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

    def __init__(
        self,
        dim: int,
        o_dim: int = 8,
        dropout: float = 0.08,
        *,
        vtx_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        # Compact expert bottleneck matching Proposal D-1 (~1.35M PLE budget) across nested tiers
        h_dim = 160 if dim <= 256 else (192 if dim <= 384 else 96)
        vtx_h_dim = int(vtx_hidden_dim) if vtx_hidden_dim is not None else h_dim
        self.shared_experts = nn.ModuleList(
            [_PLEExpert(dim, hidden_dim=h_dim, dropout=dropout) for _ in range(2)]
        )
        self.cls_expert = _PLEExpert(dim, hidden_dim=h_dim, dropout=dropout)
        self.vtx_expert = _PLEExpert(dim, hidden_dim=vtx_h_dim, dropout=dropout)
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

        # Evaluate gate linears outside nested `autocast(enabled=False)` (PyTorch 2.7.1 sm_90 addmm guard).
        gate_dt = h_shared.dtype
        lg_cls_raw = self.gate_cls(r_cls_in.to(gate_dt))
        lg_vtx_raw = self.gate_vtx(r_vtx_in.to(gate_dt))
        lg_kin_raw = self.gate_kin(r_kin_in.to(gate_dt))
        lg_sh_raw = self.gate_shared(r_sh_in.to(gate_dt))

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            lg_cls = lg_cls_raw.float()
            lg_vtx = lg_vtx_raw.float()
            lg_kin = lg_kin_raw.float()
            lg_sh = lg_sh_raw.float()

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
        gen7_head_invcov_sv_scale: bool = False,
        gen74_head10_rnla: bool = False,
        gen74_elliptical_anchor: bool = False,
        use_aniso_anchor: bool = False,
    ) -> None:
        self.min_scale_mm = float(min_scale_mm)
        self.gen7_head_invcov_sv_scale = bool(gen7_head_invcov_sv_scale)
        self.gen74_head10_rnla = bool(gen74_head10_rnla)
        self.gen74_elliptical_anchor = bool(gen74_elliptical_anchor)
        self._use_aniso_anchor = bool(gen74_elliptical_anchor or use_aniso_anchor)

        # Immutable Stage-1 main classification & heavy-flavour heads (FP32 output)
        self.cls_norm = RMSNorm(d_fuse)
        if self.gen74_head10_rnla:
            # Gen7.4: Exhaustive 10-class RN-LA head [eCC_l, eCC_c, mu-_l, mu-_c, mu+_l, mu+_c, tau_e, tau_mu, tau_had, NC]
            self.proj_logits10 = nn.Linear(d_fuse, 10)
            self.register_buffer("log_prior_tau_over_bg5", torch.zeros(5, dtype=torch.float32), persistent=True)
            self.register_buffer("ema_bg6_counts", torch.zeros(6, dtype=torch.float32), persistent=True)
        else:
            self.proj_logits7 = nn.Linear(d_fuse, 7)
            self.proj_proc5 = nn.Linear(d_fuse, 5)
            self.proj_charm = nn.Linear(d_fuse, 1)

        # Auxiliary PV / SV / Kink heads (anchored on observable v_anchor_mm or floorless NDIVE-v2)
        anchor_dim = 7 if self._use_aniso_anchor else 4
        self.vtx_norm = RMSNorm(d_fuse)
        self.pv_head_si = nn.Sequential(
            nn.Linear(d_fuse + o_dim + anchor_dim, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 6),  # [dx, dy, dz, raw_sx, raw_sy, raw_sz]
        )
        self.pv_head_scint = nn.Sequential(
            nn.Linear(d_fuse + o_dim + anchor_dim, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 6),
        )
        self.sv_head = nn.Sequential(
            nn.Linear(d_fuse + o_dim + 8, d_fuse // 2),
            nn.SiLU(),
            nn.Linear(d_fuse // 2, 4),  # [sv_dx, sv_dy, sv_dz, sv_logit]
        )
        if self.gen7_head_invcov_sv_scale:
            # Gen7.2: Dedicated Interm150 PV head (NEVER sharing a -120 mm tanh wall with Front30!)
            self.pv_head_interm = nn.Sequential(
                nn.Linear(d_fuse + o_dim + anchor_dim, d_fuse // 2),
                nn.SiLU(),
                nn.Linear(d_fuse // 2, 6),  # [dx, dy, dz, raw_sx, raw_sy, raw_sz]
            )
            # Conservative learnable NDIVE log-precision residual (Gen7.3 init -4.0 -> ~0.018 weight until NDIVE converges!)
            self.ndive_log_prec_bias = nn.Parameter(torch.full((3,), -4.0, dtype=torch.float32))
            # Expanded per-axis calibration delta_cal in [-1.5, +1.5] (zero-init)
            self.pv_delta_cal_head = nn.Linear(d_fuse + o_dim, 3)
            nn.init.zeros_(self.pv_delta_cal_head.weight)
            nn.init.zeros_(self.pv_delta_cal_head.bias)
            # Decoupled SV flight uncertainty head (used STRICTLY in scale_sv_mm, NEVER for NDIVE blend!)
            self.sv_scale_head = nn.Sequential(
                nn.Linear(d_fuse + o_dim + 8, d_fuse // 2),
                nn.SiLU(),
                nn.Linear(d_fuse // 2, 3),  # [raw_flight_sx, raw_flight_sy, raw_flight_sz]
            )
            nn.init.zeros_(self.sv_scale_head[-1].weight)
            nn.init.constant_(self.sv_scale_head[-1].bias, 0.5)
            # Separate conservative SV NDIVE blend precision (cannot crush sigma_flight_mm!)
            self.sv_ndive_log_prec_bias = nn.Parameter(torch.full((3,), -4.0, dtype=torch.float32))
            self.sv_blend_scale_head = nn.Linear(d_fuse + o_dim + 8, 3)
            nn.init.zeros_(self.sv_blend_scale_head.weight)
            nn.init.constant_(self.sv_blend_scale_head.bias, 2.0)
        else:
            # Learned confidence-gated blend logit for legacy NDIVE PV/SV (sigmoid(-1.73) ~= 0.15 at init)
            self.ndive_blend_logit = nn.Parameter(torch.tensor(-1.73, dtype=torch.float32))
        self.kink_head = nn.Linear(d_fuse, 4)  # [kink_logit, d_dca, theta_kink, log_pT_kink]

        # Auxiliary kinematics & Phase-0C Sophon-44 head (NO sally_head!)
        self.kin_norm = RMSNorm(d_fuse)
        self.energy_head = nn.Linear(d_fuse, 2)  # [log_e_vis_gev, log_e_nu_gev]
        self.sophon44_head = nn.Linear(d_fuse, 44)

    @torch.no_grad()
    def update_log_prior_from_y10(
        self,
        y10: torch.Tensor,
        valid_mask: torch.Tensor,
        *,
        weights: torch.Tensor | None = None,
        momentum: float = 0.01,
    ) -> None:
        """Zero-sync EMA update of `log_prior_tau_over_bg5 (5,)` strictly from labeled training y10 counts.

        Group order for `ema_bg6_counts`: `[0:tau(6,7,8), 1:eCC_l(0), 2:eCC_c(1), 3:muCC_l(2,4), 4:muCC_c(3,5), 5:NC(9)]`.
        Never called inside `forward()` or `eval()`, preserving Gate-A == 0.0 and frozen eval buffers.
        """
        if not self.gen74_head10_rnla:
            return
        dev = self.log_prior_tau_over_bg5.device
        y = y10.to(device=dev, dtype=torch.long)
        vm = valid_mask.to(device=dev, dtype=torch.bool) & (y >= 0) & (y < 10)
        w = (
            weights.to(device=dev, dtype=torch.float32).clamp_min(0.0)
            if weights is not None
            else torch.ones_like(y, dtype=torch.float32)
        ) * vm.float()
        has_any = (w.sum() > 1e-6).float()
        c_tau = (w * ((y >= 6) & (y <= 8)).float()).sum()
        c_el = (w * (y == 0).float()).sum()
        c_ec = (w * (y == 1).float()).sum()
        c_ml = (w * ((y == 2) | (y == 4)).float()).sum()
        c_mc = (w * ((y == 3) | (y == 5)).float()).sum()
        c_nc = (w * (y == 9).float()).sum()
        batch_c = torch.stack([c_tau, c_el, c_ec, c_ml, c_mc, c_nc], dim=0)
        # Track unbiased linear EMA of per-labeled-event physical weight (avoids ratio-of-expectations bias
        # when inverse sampling weights exp(-rn_log_u10) / regime_mult vary across events).
        batch_avg = batch_c / vm.float().sum().clamp_min(1.0)
        is_init = (self.ema_bg6_counts.sum() > 0.0).float()
        m_eff = torch.where(is_init > 0.5, torch.full_like(is_init, float(momentum)), torch.ones_like(is_init))
        new_ema = torch.where(
            has_any > 0.5,
            (1.0 - m_eff) * self.ema_bg6_counts + m_eff * batch_avg,
            self.ema_bg6_counts,
        )
        self.ema_bg6_counts.copy_(new_ema)
        ema_floor = (new_ema.sum() * 1e-6).clamp_min(1e-12)
        log_pr = torch.log(new_ema[0].clamp_min(ema_floor)) - torch.log(new_ema[1:6].clamp_min(ema_floor))
        self.log_prior_tau_over_bg5.copy_(torch.where(has_any > 0.5, log_pr, self.log_prior_tau_over_bg5))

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
        anchor_aniso_feat: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        dev = h_cls.device
        # Evaluate all RMSNorm & Linear head projections outside nested `autocast(enabled=False)`
        # (PyTorch 2.7.1 TorchInductor sm_90 addmm guard). Production `PinpointGen6UnifiedNet.forward`
        # wraps `self.heads(...)` in outer `autocast(enabled=False)` with FP32 inputs so these run
        # in exact IEEE-FP32 with zero micron quantization loss!
        hc = self.cls_norm(h_cls)
        hv = self.vtx_norm(h_vtx)
        hk = self.kin_norm(h_kin)
        head_dt = hc.dtype
        if fmpe_post_stats is not None:
            # Residual modulation from TauShell-FMPE posterior stats when enabled
            fmpe_pad = F.pad(
                fmpe_post_stats.to(head_dt),
                (0, max(0, hc.shape[-1] - fmpe_post_stats.shape[-1])),
            )[:, : hc.shape[-1]]
            hc = hc + fmpe_pad * 0.05

        is_g74_h10 = bool(getattr(self, "gen74_head10_rnla", False))
        if is_g74_h10:
            logits10_raw = self.proj_logits10(hc)
            logits7_raw = None
            proc5_raw = None
            charm_raw = None
        else:
            logits10_raw = None
            logits7_raw = self.proj_logits7(hc)
            proc5_raw = self.proj_proc5(hc)
            charm_raw = self.proj_charm(hc).squeeze(-1)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            o_f = o_route.float()
            anc = v_anchor_mm.float()
            has_si_f = has_si_obs.to(device=dev, dtype=torch.float32)
            anchor_norm = torch.stack(
                [
                    anc[:, 0] / 150.0,
                    anc[:, 1] / 150.0,
                    (anc[:, 2] + 2400.0) / 700.0,
                    has_si_f,
                ],
                dim=-1,
            )
            if bool(getattr(self, "_use_aniso_anchor", getattr(self, "gen74_elliptical_anchor", False))):
                if anchor_aniso_feat is not None:
                    aniso_f = anchor_aniso_feat.to(device=dev, dtype=torch.float32)
                else:
                    # Pinpoint_G4 geometry: stations 0..5 and intermediate PinpointBlocks (12,19,26,33,40,47) are X-only;
                    # station 54 is empty; only FortuneBlock stations have Y-bars.
                    frs_est = torch.round(o_f[:, 4] * 54.0).long()
                    has_y_fb = (
                        (frs_est >= 6)
                        & (frs_est < 54)
                        & (frs_est != 12)
                        & (frs_est != 19)
                        & (frs_est != 26)
                        & (frs_est != 33)
                        & (frs_est != 40)
                        & (frs_est != 47)
                    )
                    cal_has_y = has_y_fb.float()
                    sx_fb = torch.where(has_si_f > 0.5, torch.full_like(has_si_f, 0.1823), torch.full_like(has_si_f, 0.4055))
                    sy_fb = torch.where(
                        has_si_f > 0.5,
                        torch.full_like(has_si_f, 0.2231),
                        torch.where(has_y_fb, torch.full_like(has_si_f, 0.4055), torch.full_like(has_si_f, 1.2809)),
                    )
                    aniso_f = torch.stack([cal_has_y, sx_fb, sy_fb], dim=-1)
                anchor_norm = torch.cat([anchor_norm, aniso_f], dim=-1)

        o_dt = o_route.to(head_dt)
        pv_in = torch.cat([hv, o_dt, anchor_norm.to(head_dt)], dim=-1)
        pv_si_raw_amp = self.pv_head_si(pv_in)
        pv_sc_raw_amp = self.pv_head_scint(pv_in)
        sv_in = torch.cat([hv, o_dt, fastmtt_v2_feat.to(head_dt)], dim=-1)
        sv_raw_amp = self.sv_head(sv_in)

        is_g7_head = bool(getattr(self, "gen7_head_invcov_sv_scale", False))
        if is_g7_head:
            pv_interm_raw_amp = self.pv_head_interm(pv_in)
            pv_delta_cal_raw_amp = self.pv_delta_cal_head(torch.cat([hv, o_dt], dim=-1))
            sv_scale_raw_amp = self.sv_scale_head(sv_in)
            sv_blend_raw_amp = self.sv_blend_scale_head(sv_in)
        else:
            pv_interm_raw_amp = None
            pv_delta_cal_raw_amp = None
            sv_scale_raw_amp = None
            sv_blend_raw_amp = None

        kink_raw_amp = self.kink_head(hv)
        energy_raw_amp = self.energy_head(hk)
        sophon44_raw_amp = self.sophon44_head(hk)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            lg10_out: torch.Tensor | None = None
            charm_logit_e_out: torch.Tensor | None = None
            charm_logit_mu_out: torch.Tensor | None = None
            if is_g74_h10:
                assert logits10_raw is not None
                lg10 = logits10_raw.float()
                logits7 = torch.stack(
                    [
                        torch.logsumexp(lg10[:, 0:2], dim=-1),
                        torch.logsumexp(lg10[:, 2:4], dim=-1),
                        torch.logsumexp(lg10[:, 4:6], dim=-1),
                        lg10[:, 6],
                        lg10[:, 7],
                        lg10[:, 8],
                        lg10[:, 9],
                    ],
                    dim=-1,
                )
                probs4, s_tau = logits7_to_probs4_and_stau_fp32(logits7)
                lg_tau = torch.logsumexp(lg10[:, 6:9], dim=-1)
                lg_mu_l = torch.logsumexp(torch.stack([lg10[:, 2], lg10[:, 4]], dim=-1), dim=-1)
                lg_mu_c = torch.logsumexp(torch.stack([lg10[:, 3], lg10[:, 5]], dim=-1), dim=-1)
                lg_bg5 = torch.stack([lg10[:, 0], lg10[:, 1], lg_mu_l, lg_mu_c, lg10[:, 9]], dim=-1)
                proc5_logits = (lg_tau.unsqueeze(-1) - lg_bg5) - self.log_prior_tau_over_bg5.float().unsqueeze(0)
                lg_ch = torch.logsumexp(torch.stack([lg10[:, 1], lg10[:, 3], lg10[:, 5]], dim=-1), dim=-1)
                lg_noch = torch.logsumexp(
                    torch.stack([lg10[:, 0], lg10[:, 2], lg10[:, 4], lg10[:, 9]], dim=-1), dim=-1
                )
                charm_logit = lg_ch - lg_noch
                charm_logit_e_out = lg10[:, 1] - lg10[:, 0]
                charm_logit_mu_out = lg_mu_c - lg_mu_l
                lg10_out = lg10
            else:
                assert logits7_raw is not None and proc5_raw is not None and charm_raw is not None
                logits7 = logits7_raw.float()
                probs4, s_tau = logits7_to_probs4_and_stau_fp32(logits7)
                proc5_logits = proc5_raw.float()
                charm_logit = charm_raw.float()

            pv_si_raw = pv_si_raw_amp.float()
            pv_sc_raw = pv_sc_raw_amp.float()
            si_m = (has_si_f > 0.5).unsqueeze(-1)

            # Learned confidence-gated blend (legacy) OR Gen7.2b split PV heads + conservative inv-cov + decoupled SV scale
            scale_sv_mm: torch.Tensor | None = None
            dv_sv_mm_out: torch.Tensor | None = None
            if is_g7_head:
                # Gen7.2b RC1/RC2: Dedicated Front30 vs Interm150 vs ScintOnly PV heads with wide smooth tanh
                # safety bounds (linear through +-150/200 mm, impossible to blow up to meters!) and clean InBore routing!
                assert pv_interm_raw_amp is not None
                assert pv_delta_cal_raw_amp is not None
                assert sv_scale_raw_amp is not None
                assert sv_blend_raw_amp is not None
                pv_interm_raw = pv_interm_raw_amp.float()
                is_f30 = (o_f[:, 0:1] > 0.5) & si_m
                is_interm = (o_f[:, 1:2] > 0.5) & si_m
                # Gen7.3: Tightened PV scales for 3.35 mm shower-core anchor (fine micron resolution + safe wide reach!)
                pv_off_f30 = torch.cat(
                    [80.0 * torch.tanh(pv_si_raw[:, :2] / 8.0), 150.0 * torch.tanh(pv_si_raw[:, 2:3] / 12.0)],
                    dim=-1,
                )
                pv_off_interm = torch.cat(
                    [80.0 * torch.tanh(pv_interm_raw[:, :2] / 8.0), 200.0 * torch.tanh(pv_interm_raw[:, 2:3] / 12.0)],
                    dim=-1,
                )
                pv_off_sc = torch.cat([pv_sc_raw[:, :2] * 6.0, pv_sc_raw[:, 2:3] * 15.0], dim=-1)
                pv_off_nn = torch.where(
                    is_f30,
                    pv_off_f30,
                    torch.where(is_interm, pv_off_interm, pv_off_sc),
                )
                pv_raw_sc = torch.where(
                    is_f30,
                    pv_si_raw[:, 3:6],
                    torch.where(is_interm, pv_interm_raw[:, 3:6], pv_sc_raw[:, 3:6]),
                )
                v_pv_neural = anc + pv_off_nn
                scale_pv_neural = self.min_scale_mm + F.softplus(pv_raw_sc)

                has_ndive = torch.zeros_like(si_m, dtype=torch.bool)
                if vtx_dict is not None and "vtx_xyz_mm" in vtx_dict and "vtx_cov_mm2" in vtx_dict:
                    ndive_pv_raw = vtx_dict["vtx_xyz_mm"][:, 0, :].float()
                    ndive_cov_diag_raw = torch.diagonal(
                        vtx_dict["vtx_cov_mm2"][:, 0, :, :].float(), dim1=-2, dim2=-1
                    )
                    if "trk_mask" in vtx_dict:
                        has_2trk = vtx_dict["trk_mask"].bool().sum(dim=1, keepdim=True) >= 2
                    else:
                        has_2trk = torch.ones_like(si_m, dtype=torch.bool)
                    pv_fin = torch.isfinite(ndive_pv_raw).all(dim=-1, keepdim=True)
                    cov_fin = torch.isfinite(ndive_cov_diag_raw).all(dim=-1, keepdim=True)
                    # Sanitize BEFORE clamp/sqrt/sub so backward never multiplies 0.0 * (0.5 / NaN) = NaN!
                    ndive_pv_fin = torch.nan_to_num(ndive_pv_raw, nan=0.0, posinf=0.0, neginf=0.0)
                    ndive_var_fin = torch.nan_to_num(
                        ndive_cov_diag_raw, nan=1.0, posinf=2500.0, neginf=1.0
                    ).clamp(self.min_scale_mm ** 2, 2500.0)
                    ndive_sc_fin = torch.sqrt(ndive_var_fin).clamp(self.min_scale_mm, 50.0)
                    # Gen7.3 outlier gate: reject unconverged/outlier NDIVE fits (>25 mm sigma or >25 mm XY jump)
                    ndive_dxy = torch.sqrt(
                        (ndive_pv_fin[:, :2] - v_pv_neural[:, :2].detach()).pow(2).sum(dim=-1, keepdim=True) + 1e-6
                    )
                    ndive_inlier = (ndive_sc_fin.amax(dim=-1, keepdim=True) < 25.0) & (ndive_dxy < 25.0)
                    has_ndive = si_m & has_2trk & pv_fin & cov_fin & ndive_inlier
                    g = has_ndive.float()
                    ndive_pv_safe = torch.where(has_ndive, ndive_pv_fin, v_pv_neural.detach())
                    ndive_var_safe = torch.where(
                        has_ndive, ndive_var_fin, scale_pv_neural.detach().pow(2)
                    ).clamp(self.min_scale_mm ** 2, 2500.0)
                    ndive_sc_safe = torch.sqrt(ndive_var_safe).clamp(self.min_scale_mm, 50.0)
                    ndive_prec_mult = torch.exp(self.ndive_log_prec_bias.float().clamp(-10.0, 2.0)).unsqueeze(0)
                    p_nd = g * ndive_prec_mult / (ndive_sc_safe * ndive_sc_safe)
                    p_nn = 1.0 / (scale_pv_neural.clamp(self.min_scale_mm, 500.0).pow(2))
                    p_tot = (p_nd + p_nn).clamp_min(1e-10)
                    v_pv_mm = (p_nd * ndive_pv_safe + p_nn * v_pv_neural) / p_tot
                    # Expanded calibration range [-1.5, +1.5] so delta_cal never ceiling-locks!
                    delta_cal = 1.5 * torch.tanh(pv_delta_cal_raw_amp.float())
                    scale_pv_mm = (torch.rsqrt(p_tot) * torch.exp(delta_cal)).clamp(self.min_scale_mm, 500.0)
                else:
                    v_pv_mm = v_pv_neural
                    delta_cal_zero = 0.0 * pv_delta_cal_raw_amp.float() + 0.0 * self.ndive_log_prec_bias.sum()
                    scale_pv_mm = scale_pv_neural + delta_cal_zero

                sv_raw = sv_raw_amp.float()
                # Gen7.3 uncapped long-flight SV Z: +-12/12/120 mm in Si, +-15/15/[-6, +154] mm in Scint!
                dv_si = torch.stack(
                    [
                        12.0 * torch.tanh(sv_raw[:, 0]),
                        12.0 * torch.tanh(sv_raw[:, 1]),
                        120.0 * torch.tanh(sv_raw[:, 2] / 2.0),
                    ],
                    dim=-1,
                )
                dv_sc = torch.stack(
                    [
                        15.0 * torch.tanh(sv_raw[:, 0]),
                        15.0 * torch.tanh(sv_raw[:, 1]),
                        160.0 * torch.sigmoid(sv_raw[:, 2] - 1.5) - 6.0,
                    ],
                    dim=-1,
                )
                dv_sv_neural = torch.where(si_m, dv_si, dv_sc)
                # Gen7.2 RC-5: Completely decouple SV NDIVE blend precision from quadrature flight uncertainty!
                sigma_flight_mm = F.softplus(sv_scale_raw_amp.float()) + 0.5
                sigma_sv_blend = F.softplus(sv_blend_raw_amp.float()) + self.min_scale_mm

                if vtx_dict is not None and "sv_slots_mm" in vtx_dict and "vtx_cov_mm2" in vtx_dict:
                    sv_all = vtx_dict["sv_slots_mm"].float()  # (B, 5, 3)
                    if "vtx_flight_sig" in vtx_dict:
                        fs_sv = vtx_dict["vtx_flight_sig"][:, 1:6].float()
                        fs_sv_clean = torch.where(
                            torch.isfinite(fs_sv),
                            torch.nan_to_num(fs_sv, nan=-1e9, posinf=-1e9, neginf=-1e9),
                            torch.full_like(fs_sv, -1e9),
                        )
                        best_sv_i = fs_sv_clean.argmax(dim=1)
                    else:
                        best_sv_i = torch.zeros((sv_all.shape[0],), dtype=torch.long, device=dev)
                    b_ar = torch.arange(sv_all.shape[0], device=dev, dtype=torch.long)
                    ndive_sv_raw = sv_all[b_ar, best_sv_i]
                    ndive_sv_cov_diag_raw = torch.diagonal(
                        vtx_dict["vtx_cov_mm2"][b_ar, 1 + best_sv_i].float(), dim1=-2, dim2=-1
                    )
                    has_sv_nd = (
                        has_ndive
                        & torch.isfinite(ndive_sv_raw).all(dim=-1, keepdim=True)
                        & torch.isfinite(ndive_sv_cov_diag_raw).all(dim=-1, keepdim=True)
                    )
                    g_sv = has_sv_nd.float()
                    ndive_sv_clean = torch.where(
                        has_sv_nd,
                        torch.nan_to_num(ndive_sv_raw, nan=0.0, posinf=0.0, neginf=0.0),
                        v_pv_mm.detach() + dv_sv_neural.detach(),
                    )
                    dv_nd = torch.where(has_sv_nd, ndive_sv_clean - v_pv_mm.detach(), dv_sv_neural.detach())
                    ndive_sv_var_clean = torch.where(
                        has_sv_nd,
                        torch.nan_to_num(ndive_sv_cov_diag_raw, nan=1.0, posinf=2500.0, neginf=1.0),
                        sigma_sv_blend.detach().pow(2),
                    ).clamp(self.min_scale_mm ** 2, 2500.0)
                    sv_nd_sc = torch.sqrt(ndive_sv_var_clean).clamp(self.min_scale_mm, 50.0)
                    sv_prec_mult = torch.exp(self.sv_ndive_log_prec_bias.float().clamp(-6.0, 2.0)).unsqueeze(0)
                    p_sv_nd = g_sv * sv_prec_mult / (sv_nd_sc * sv_nd_sc)
                    p_sv_nn = 1.0 / (sigma_sv_blend.clamp(self.min_scale_mm, 500.0).pow(2))
                    dv_sv_mm = (p_sv_nd * dv_nd + p_sv_nn * dv_sv_neural) / (p_sv_nd + p_sv_nn).clamp_min(1e-10)
                else:
                    dv_sv_mm = dv_sv_neural + 0.0 * sigma_sv_blend + 0.0 * self.sv_ndive_log_prec_bias.sum()

                # Detach v_pv_mm in v_sv_mm so neither l_sv_nll nor dv_pred can leak phantom gradients into PV!
                v_sv_mm = v_pv_mm.detach() + dv_sv_mm
                dv_sv_mm_out = dv_sv_mm
                # Structural quadrature flight uncertainty: scale_sv_mm >= scale_pv_mm + 0.5 mm floor!
                scale_sv_mm = torch.sqrt(
                    scale_pv_mm.detach().pow(2) + sigma_flight_mm.pow(2)
                ).clamp(self.min_scale_mm, 500.0)
                sv_logit = sv_raw[:, 3]
            else:
                # Legacy path: 100% bit-identical to pre-Gen7!
                v_pv_neural = anc + torch.where(
                    si_m,
                    120.0 * torch.tanh(pv_si_raw[:, :3] / 6.0),
                    pv_sc_raw[:, :3] * 15.0,
                )
                scale_pv_neural = self.min_scale_mm + F.softplus(
                    torch.where(si_m, pv_si_raw[:, 3:6], pv_sc_raw[:, 3:6])
                )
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

                sv_raw = sv_raw_amp.float()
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

            kink_pred = kink_raw_amp.float()
            energy_pred = energy_raw_amp.float()
            sophon44_logits = sophon44_raw_amp.float()

        ret: dict[str, torch.Tensor] = {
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
        if scale_sv_mm is not None:
            ret["scale_sv_mm"] = scale_sv_mm
        if dv_sv_mm_out is not None:
            ret["dv_sv_mm"] = dv_sv_mm_out
        if lg10_out is not None:
            ret["logits10"] = lg10_out
            assert charm_logit_e_out is not None and charm_logit_mu_out is not None
            ret["charm_logit_e"] = charm_logit_e_out
            ret["charm_logit_mu"] = charm_logit_mu_out
        return ret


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
        gen7_head_invcov_sv_scale: bool = False,
        gen74_head10_rnla: bool = False,
        gen74_elliptical_anchor: bool = False,
        use_aniso_anchor: bool = False,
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

        vtx_h_dim = 256 if (bool(gen7_head_invcov_sv_scale) and d_fuse <= 256) else None
        self.ple_layers = nn.ModuleList(
            [
                _TaskPLELayer(d_fuse, o_dim=o_dim, dropout=dropout, vtx_hidden_dim=vtx_h_dim)
                for _ in range(n_ple_layers)
            ]
        )
        self._init_output_heads(
            d_fuse,
            o_dim=o_dim,
            min_scale_mm=min_scale_mm,
            gen7_head_invcov_sv_scale=gen7_head_invcov_sv_scale,
            gen74_head10_rnla=gen74_head10_rnla,
            gen74_elliptical_anchor=gen74_elliptical_anchor,
            use_aniso_anchor=use_aniso_anchor,
        )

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
        anchor_aniso_feat: torch.Tensor | None = None,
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
            anchor_aniso_feat=anchor_aniso_feat,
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
        gen7_head_invcov_sv_scale: bool = False,
        gen74_head10_rnla: bool = False,
        gen74_elliptical_anchor: bool = False,
        use_aniso_anchor: bool = False,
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
        self._init_output_heads(
            d_fuse,
            o_dim=o_dim,
            min_scale_mm=min_scale_mm,
            gen7_head_invcov_sv_scale=gen7_head_invcov_sv_scale,
            gen74_head10_rnla=gen74_head10_rnla,
            gen74_elliptical_anchor=gen74_elliptical_anchor,
            use_aniso_anchor=use_aniso_anchor,
        )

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
        anchor_aniso_feat: torch.Tensor | None = None,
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
        router_raw = self.router(router_in.to(h0.dtype))
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            router_logits = router_raw.float() + 2.0 * o_route[:, :4].float()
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
            anchor_aniso_feat=anchor_aniso_feat,
        )
        out["z_event_trunk"] = h_out
        out["router_z_loss"] = router_z_loss
        out["moe_gate_mean"] = moe_gate_mean
        out["moe_weights"] = moe_weights
        return out
