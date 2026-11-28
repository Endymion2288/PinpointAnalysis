"""Pinpoint-Gen5 Phase 2 (`EC-1`): `Pinpoint-GN2KinNP` Upgraded Monolithic Multimodal Anchor.

Implements Section 3.1 `EC-1` of the Stage 333 Engineering Blueprint:
  - Calorimeter: Audited Phase-1 `E1-E` `CalorimeterDesat3DEncoder` (54-st zero-truncation grid,
    DAMPE 3-ch flank-halo desaturation, non-compensating tungsten `e/h`, heteroscedastic Cholesky
    `Sigma_pT`, scale-invariant NOMAD invariants), warm-started from `e1_e_s{seed}.pt` with
    `2`-epoch freeze -> `0.15x`-LR co-adaptation (`Delta D5`).
  - Silicon: Upgraded Annular/Strict `SiliconTrackerEncoder(mode="e2e_kalman_gnc")` (`kp=64` core/annulus
    quota, PV-anchored 2-hit `<= 2.5 mm`, calibrated `w_real`/`w_hf` with `-ln(4)`/`-ln(6)`,
    Highland-MCS Kalman + GNC pruner, Student-t(nu=3) PV/SV fitter) with exact active-silicon
    compaction (zero wasted silicon compute on `ScintOnly_obs`, bitwise identical!).
  - Spectrometer: `SpectrometerInBoreEncoder` (`r < 95 mm` In-Bore vs `r > 100 mm` Non-Bore + OS dimuon).
  - Cross-Modal Fusion: `QKNormGN3RegisterFusion` (4 learnable register tokens + 2-layer Pre-LN
    `QKNormMultiheadAttention` [`max_logit_scale <= 15.0`] + SwiGLU -> `z_fuse (256d)`).
  - Heads: Decoupled Head A (`logits7`, `proc5_logits`, `charm_logit`), regime-routed PV (`Front30_obs`
    Billoir/GNC silicon PV vs `Interm150_obs` `pv_head_si` vs `ScintOnly_obs` `pv_head_scint`),
    unweighted `Front30_obs` auxiliary head `f30_logits7`, recoil-referenced 16d track/IP/SV summary
    `lcag_stats` (`Delta D3/D4`), and Stage-2 `StratumRoutedNPHead`.
  - Exposes `cal_kin_vec_pred`, `cal_cov_pt_gev2`, `cal_cos_philH` for `EC-4` (`Pinpoint-HypothesisSBI`)
    frozen-embedding evaluation.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    compute_dampe_desat_loss,
    compute_kinematic_nomad_loss,
    e1_rung_cal_config,
)
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.phase1_multimodal_3d import SpectrometerInBoreEncoder
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_LCAG_STATS_DIM,
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    STANDARD_HEAD_SUBSTRINGS,
    Phase2ModelInterface,
    QKNormMultiheadAttention,
    extract_lcag_genealogy_stats,
    load_pretrained_e1_cal_encoder,
)
from analysis.flavour.gen5.silicon_tracker import (
    SiliconTrackerEncoder,
    compute_silicon_tracker_loss,
)


def _swiglu(dim: int, hidden_mult: float = 2.0, dropout: float = 0.10) -> nn.Module:
    hidden = int(round(dim * hidden_mult))

    class _SwiGLU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w12 = nn.Linear(dim, hidden * 2)
            self.w3 = nn.Linear(hidden, dim)
            self.drop = nn.Dropout(dropout)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a, b = self.w12(x).chunk(2, dim=-1)
            return self.w3(self.drop(F.silu(a) * b))

    return _SwiGLU()


class _QKNormRegisterLayer(nn.Module):
    """Pre-LN QK-Normalized register attention layer with <=0.1-init residual gates."""

    def __init__(self, d_model: int, n_heads: int = 8, dropout: float = 0.10) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = QKNormMultiheadAttention(d_model, n_heads=n_heads, dropout=dropout, max_logit_scale=15.0)
        self.gate1 = nn.Parameter(torch.full((1, 1, d_model), 0.10))
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = _swiglu(d_model, hidden_mult=2.0, dropout=dropout)
        self.gate2 = nn.Parameter(torch.full((1, 1, d_model), 0.10))

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.gate1 * self.attn(self.norm1(x), key_padding_mask=key_padding_mask)
        x = x + self.gate2 * self.ffn(self.norm2(x))
        return x


class QKNormGN3RegisterFusion(nn.Module):
    """Anti-collapse GN3 register cross-modal fusion (4 registers + 2 Pre-LN QK-Norm layers -> 256d)."""

    def __init__(
        self,
        *,
        d_model: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        n_registers: int = 4,
        n_layers: int = 2,
        n_heads: int = 8,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_registers = int(n_registers)
        self.registers = nn.Parameter(torch.randn(1, n_registers, d_model) * 0.02)
        self.route_tok = nn.Sequential(
            nn.Linear(route_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.mod_embed = nn.Embedding(5, d_model)
        self.layers = nn.ModuleList(
            [_QKNormRegisterLayer(d_model, n_heads=n_heads, dropout=dropout) for _ in range(n_layers)]
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(d_model * n_registers + route_dim),
            nn.Linear(d_model * n_registers + route_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

    def max_abs_attn_logit(self) -> float:
        return max((layer.attn.last_max_abs_logit for layer in self.layers), default=0.0)

    def forward(
        self,
        *,
        cal_tokens: torch.Tensor,
        cal_mask: torch.Tensor,
        si_tokens: torch.Tensor,
        si_mask: torch.Tensor,
        spec_tokens: torch.Tensor,
        spec_mask: torch.Tensor,
        o_route: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        bsz = o_route.shape[0]
        dev = o_route.device
        regs = self.registers.expand(bsz, -1, -1) + self.mod_embed.weight[0]
        rtok = self.route_tok(o_route).unsqueeze(1) + self.mod_embed.weight[4]
        ct = cal_tokens + self.mod_embed.weight[1]
        st = si_tokens + self.mod_embed.weight[2]
        sp = spec_tokens + self.mod_embed.weight[3]

        seq = torch.cat([regs, rtok, ct, st, sp], dim=1)
        reg_m = torch.ones((bsz, self.n_registers + 1), dtype=torch.bool, device=dev)
        valid_m = torch.cat([reg_m, cal_mask.bool(), si_mask.bool(), spec_mask.bool()], dim=1)
        pad_mask = ~valid_m

        x = seq
        for layer in self.layers:
            x = layer(x, key_padding_mask=pad_mask)
        reg_out = x[:, : self.n_registers, :]
        z_fuse = self.out_proj(torch.cat([reg_out.reshape(bsz, -1), o_route], dim=-1))
        return {"z_fuse": z_fuse, "reg_tokens": reg_out}


class CompactSiliconKalmanAdapter(nn.Module):
    """Exact active-silicon compacted wrapper over `SiliconTrackerEncoder(mode='kalman_gnc')`."""

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        out_dim: int = PHASE2_Z_DIM,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        n_fuse_tokens: int = 5,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.out_dim = int(out_dim)
        self.n_fuse_tokens = int(n_fuse_tokens)
        self.tracker = SiliconTrackerEncoder(
            mode="e2e_kalman_gnc",
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            max_tracklets=max_tracklets,
            top_k_tokens=top_k_tokens,
        )
        self.embed_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
            nn.SiLU(),
            nn.Linear(out_dim, out_dim),
        )
        self.fuse_tok_q = nn.Linear(hidden_dim, self.n_fuse_tokens)
        self.tok_proj = nn.Linear(hidden_dim, out_dim)

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        pix_xyz = batch["pix_xyz_mm"]
        pix_plane = batch["pix_plane"]
        pix_edep = batch["pix_edep_mip"]
        pix_valid = batch["pix_valid"].bool() if "pix_valid" in batch else batch["pix_mask"].bool()
        bsz = pix_xyz.shape[0]
        dev = pix_xyz.device
        pix_npix = batch["pix_n_pix"] if "pix_n_pix" in batch else torch.ones_like(pix_edep)
        cal_start = (
            batch["cal_start_xyz_mm"].float()
            if "cal_start_xyz_mm" in batch
            else (
                batch["v_anchor_mm"].float()
                if "v_anchor_mm" in batch
                else torch.zeros((bsz, 3), dtype=torch.float32, device=dev)
            )
        )

        # Bitwise-identical active-silicon compaction (zero wasted compute on ScintOnly_obs)
        active_si = pix_valid.sum(dim=1) >= 2
        if active_si.any() and (not active_si.all()):
            idx_act = torch.nonzero(active_si, as_tuple=False).squeeze(-1)
            sub_b = {
                "pix_xyz_mm": pix_xyz.index_select(0, idx_act),
                "pix_plane": pix_plane.index_select(0, idx_act),
                "pix_edep_mip": pix_edep.index_select(0, idx_act),
                "pix_n_pix": pix_npix.index_select(0, idx_act),
                "pix_valid": pix_valid.index_select(0, idx_act),
                "cal_start_xyz_mm": cal_start.index_select(0, idx_act),
            }
            sub_out = self.forward(sub_b)
            full_out: dict[str, torch.Tensor] = {}
            for k_o, v_o in sub_out.items():
                if not isinstance(v_o, torch.Tensor):
                    continue
                shp = (bsz,) + tuple(v_o.shape[1:])
                if k_o in ("trk_cl_idx", "top_trk_cl_idx"):
                    buf = torch.full(shp, -1, dtype=v_o.dtype, device=dev)
                elif k_o in ("v_pv_mm", "v_sv_mm", "sv_pred_mm", "anchor_xyz_mm"):
                    buf = cal_start.to(v_o.dtype).clone()
                elif k_o == "scale_pv_mm":
                    buf = torch.full(shp, 25.0, dtype=v_o.dtype, device=dev)
                elif k_o == "token_mask":
                    buf = torch.zeros(shp, dtype=torch.bool, device=dev)
                    buf[:, 0] = True
                else:
                    buf = torch.zeros(shp, dtype=v_o.dtype, device=dev)
                buf.index_copy_(0, idx_act, v_o)
                full_out[k_o] = buf
            return full_out

        si = self.tracker(pix_xyz, pix_plane, pix_edep, pix_npix, pix_valid, cal_start)
        embed = self.embed_proj(si["si_event_emb"])
        tok_src = si["si_tokens"]
        tok_m = si["si_token_mask"]
        w_q = self.fuse_tok_q(tok_src).masked_fill(~tok_m.unsqueeze(-1), -1e4)
        w_a = torch.softmax(w_q, dim=1) * tok_m.unsqueeze(-1).float()
        pooled_toks = self.tok_proj(torch.einsum("bkt,bkd->btd", w_a, tok_src))
        tokens = torch.cat([embed.unsqueeze(1), pooled_toks], dim=1)
        any_t = tok_m.any(dim=1, keepdim=True)
        tmask = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=dev), any_t.expand(bsz, self.n_fuse_tokens)],
            dim=1,
        )
        out = {
            "embed": embed,
            "tokens": tokens,
            "token_mask": tmask,
            "sv_pred_mm": si["v_sv_mm"],
        }
        out.update(si)
        return out


class PinpointGN2KinNP(Phase2ModelInterface):
    """`EC-1: Pinpoint-GN2KinNP` Upgraded Monolithic Multimodal Anchor (~6.8M params)."""

    def __init__(
        self,
        *,
        seed: int = 42,
        cal_ckpt_path: str | Path | None = "auto",
        load_pretrained_e1: bool = True,
        d_model: int = 128,
        z_dim: int = PHASE2_Z_DIM,
        route_dim: int = PHASE2_ROUTE_DIM,
        dropout: float = 0.10,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
    ) -> None:
        super().__init__(scheme_id="EC-1", z_dim=z_dim)
        self.route_dim = int(route_dim)
        self.d_model = int(d_model)

        if load_pretrained_e1:
            cal_enc, cal_cfg, loaded_p = load_pretrained_e1_cal_encoder(seed=seed, ckpt_path=cal_ckpt_path)
            self.cal_ckpt_loaded: str | None = str(loaded_p)
        else:
            cal_cfg = e1_rung_cal_config("E1-E", d_model=d_model, d_out=192)
            cal_enc = CalorimeterDesat3DEncoder(cal_cfg, load_geometry_p0())
            self.cal_ckpt_loaded = None

        self.cal_cfg = cal_cfg
        self.cal_encoder = cal_enc
        self.cal_adapter = (
            nn.Linear(cal_cfg.d_out, z_dim) if cal_cfg.d_out != z_dim else nn.Identity()
        )
        self.si_encoder = CompactSiliconKalmanAdapter(
            hidden_dim=d_model,
            out_dim=z_dim,
            max_tracklets=max_tracklets,
            top_k_tokens=top_k_tokens,
        )
        self.spec_encoder = SpectrometerInBoreEncoder(d_model=d_model, out_dim=z_dim, dropout=dropout)
        self.fusion = QKNormGN3RegisterFusion(
            d_model=z_dim,
            route_dim=route_dim,
            n_registers=4,
            n_layers=2,
            n_heads=8,
            dropout=dropout,
        )
        # Direct Pre-LN multimodal residual highway so pretrained E1-E z_cal & silicon z_si
        # flow into z_fuse unimpeded by small-init register attention gates from Epoch 1
        self.modal_skip = nn.Sequential(
            nn.LayerNorm(z_dim * 3),
            nn.Linear(z_dim * 3, z_dim),
            nn.SiLU(),
        )

        # Decoupled Head A + PV/SV + Unweighted Front30_obs head
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim + PHASE2_LCAG_STATS_DIM),
            nn.Linear(z_dim + route_dim + PHASE2_LCAG_STATS_DIM, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.proj_logits7 = nn.Linear(z_dim, 7)
        self.proj_proc5 = nn.Linear(z_dim, 5)
        self.proj_charm = nn.Linear(z_dim, 1)

        self.f30_cls_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_LCAG_STATS_DIM),
            nn.Linear(z_dim * 2 + PHASE2_LCAG_STATS_DIM, z_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim, 7),
        )

        self.pv_head_si = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + 4),
            nn.Linear(z_dim * 2 + route_dim + 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.pv_head_scint = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + 4),
            nn.Linear(z_dim * 2 + route_dim + 4, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 6),
        )
        self.sv_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + route_dim + PHASE2_LCAG_STATS_DIM),
            nn.Linear(z_dim * 2 + route_dim + PHASE2_LCAG_STATS_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )
        for ph, init_b in ((self.pv_head_si, -3.0), (self.pv_head_scint, 2.0)):
            nn.init.normal_(ph[-1].weight, mean=0.0, std=0.005)
            nn.init.constant_(ph[-1].bias, 0.0)
            with torch.no_grad():
                ph[-1].bias[3:] = init_b
        nn.init.normal_(self.sv_head[-1].weight, mean=0.0, std=0.005)
        nn.init.constant_(self.sv_head[-1].bias, 0.0)

    def cal_coadapt_parameters(self) -> list[nn.Parameter]:
        return list(self.cal_encoder.parameters())

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        groups = {
            "cal_encoder": [
                p for n, p in self.cal_encoder.named_parameters()
                if p.requires_grad and not any(hs in n for hs in STANDARD_HEAD_SUBSTRINGS)
            ],
            "si_encoder": [
                p for n, p in self.si_encoder.named_parameters()
                if p.requires_grad and not any(hs in n for hs in STANDARD_HEAD_SUBSTRINGS)
            ],
            "spec_encoder": [p for p in self.spec_encoder.parameters() if p.requires_grad],
            "fusion": [
                p for p in list(self.cal_adapter.parameters()) + list(self.fusion.parameters()) + list(self.modal_skip.parameters())
                if p.requires_grad
            ],
        }
        return {k: v for k, v in groups.items() if len(v) > 0}

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aux: dict[str, torch.Tensor] = {}
        # Calorimeter E1-E desat + kinematics aux losses strictly when cal_encoder is active/unfrozen
        if any(p.requires_grad for p in self.cal_encoder.parameters()):
            l_desat = compute_dampe_desat_loss(out, batch)
            if l_desat.requires_grad:
                aux["e1_desat"] = l_desat
            l_kin = compute_kinematic_nomad_loss(out, batch)
            if l_kin.requires_grad:
                aux["e1_kin"] = l_kin

        si_sub = {k[3:]: v for k, v in out.items() if k.startswith("si_")}
        if "v_pv_mm" in si_sub and "trk_cl_idx" in si_sub:
            l_si, _ = compute_silicon_tracker_loss(si_sub, batch, mode="e2e_kalman_gnc", include_pv_loss=False)
            if l_si.requires_grad:
                aux["e2_track"] = l_si
        return aux

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device
        v_anchor = (
            batch["v_anchor_mm"].float()
            if "v_anchor_mm" in batch
            else (
                batch["cal_start_xyz_mm"].float()
                if "cal_start_xyz_mm" in batch
                else torch.zeros((bsz, 3), dtype=torch.float32, device=dev)
            )
        )
        has_si = (
            batch["has_si_obs"].float()
            if "has_si_obs" in batch
            else (o_route[:, 0] > 0.5).float()
        )
        has_f30 = (
            batch["has_front30_obs"].bool()
            if "has_front30_obs" in batch
            else (o_route[:, 0] > 0.5)
        )

        cal_out = self.cal_encoder(batch)
        si_out = self.si_encoder(batch)
        spec_out = self.spec_encoder(batch)

        z_cal = self.cal_adapter(cal_out["embed"])
        cal_toks = self.cal_adapter(cal_out["tokens"])
        cal_mask = cal_out["token_mask"].bool()
        z_si = si_out["embed"]
        si_toks = si_out["tokens"]
        si_mask = si_out["token_mask"].bool()
        z_spec = spec_out["embed"]
        spec_toks = spec_out["tokens"]
        spec_mask = spec_out["token_mask"].bool()

        # Recoil-referenced 16d track/IP/SV summary using E1-E hadronic recoil p_T_had (cos ~ -1 for tau vs +1 for charm!)
        recoil_xy = (
            cal_out["pt_had_gev"]
            if "pt_had_gev" in cal_out
            else (cal_out["kin_vec_pred"][:, 1:3] if "kin_vec_pred" in cal_out else None)
        )
        lcag_stats = extract_lcag_genealogy_stats(
            trk_mask=si_out["si_token_mask"],
            w_real=si_out["top_w_real"],
            w_hf=si_out["top_w_hf"],
            p_conv=si_out["top_p_conv"],
            ip_sig=si_out["top_ip_sig"],
            p_eff_gev=si_out["top_p_eff_gev"],
            trk_kin=si_out["top_trk_kin"],
            lcag_probs=None,
            recoil_pt_xy_gev=recoil_xy,
            v_pv_mm=si_out.get("v_pv_mm"),
            v_sv_mm=si_out.get("v_sv_mm"),
        )

        fuse_out = self.fusion(
            cal_tokens=cal_toks,
            cal_mask=cal_mask,
            si_tokens=si_toks,
            si_mask=si_mask,
            spec_tokens=spec_toks,
            spec_mask=spec_mask,
            o_route=o_route,
        )
        z_fuse = fuse_out["z_fuse"] + self.modal_skip(torch.cat([z_cal, z_si, z_spec], dim=-1))

        cls_h = self.cls_stem(torch.cat([z_fuse, o_route, lcag_stats], dim=-1))
        logits7 = self.proj_logits7(cls_h)
        proc5_logits = self.proj_proc5(cls_h)
        charm_logit = self.proj_charm(cls_h).squeeze(-1)
        f30_logits7 = self.f30_cls_head(torch.cat([z_si, z_fuse, lcag_stats], dim=-1))

        # Regime-aware PV head (Front30_obs -> silicon Billoir/GNC PV; Interm150 -> pv_head_si; ScintOnly -> pv_head_scint)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            anc_norm = torch.stack(
                [v_anchor[:, 0] / 133.0, v_anchor[:, 1] / 98.0, (v_anchor[:, 2] + 2400.0) / 700.0, has_si],
                dim=-1,
            )
            pv_in = torch.cat([z_fuse.float(), z_si.float(), o_route.float(), anc_norm], dim=-1)
            raw_si = self.pv_head_si(pv_in)
            raw_sc = self.pv_head_scint(pv_in)
            dv_si = torch.stack(
                [
                    12.0 * torch.tanh(raw_si[:, 0] / 12.0),
                    12.0 * torch.tanh(raw_si[:, 1] / 12.0),
                    60.0 * torch.tanh(raw_si[:, 2] / 60.0),
                ],
                dim=-1,
            )
            dv_sc = torch.stack(
                [
                    120.0 * torch.tanh(raw_sc[:, 0] / 120.0),
                    120.0 * torch.tanh(raw_sc[:, 1] / 120.0),
                    350.0 * torch.tanh(raw_sc[:, 2] / 350.0),
                ],
                dim=-1,
            )
            sc_si = (F.softplus(raw_si[:, 3:]) + 0.05).clamp(0.05, 50.0)
            sc_sc = (F.softplus(raw_sc[:, 3:]) + 1.00).clamp(1.00, 250.0)
            m_si = (has_si > 0.5)[:, None]
            v_pv_base = v_anchor + torch.where(m_si, dv_si, dv_sc)
            base_sc = torch.where(m_si, sc_si, sc_sc)

            # Route Billoir/GNC silicon PV strictly on Front30_obs with active silicon anchor
            has_si_trk = si_out.get("has_si_anchor", has_f30.float()) > 0.5
            use_trk_pv = (has_f30 & has_si_trk)[:, None]
            v_pv = torch.where(use_trk_pv, si_out["v_pv_mm"].float(), v_pv_base)
            base_sc = torch.where(use_trk_pv, si_out["scale_pv_mm"].float().clamp_min(0.05), base_sc)

            sv_raw = self.sv_head(torch.cat([z_fuse.float(), z_si.float(), o_route.float(), lcag_stats], dim=-1))
            dv_sv = 60.0 * torch.tanh(sv_raw[:, :3] / 60.0)
            v_sv = v_pv + dv_sv
            sv_logit = sv_raw[:, 3]

        out: dict[str, torch.Tensor] = {
            "logits7": logits7,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "f30_logits7": f30_logits7,
            "v_pv_mm": v_pv,
            "base_scale_pv_mm": base_sc,
            "v_sv_mm": v_sv,
            "sv_logit": sv_logit,
            "z_fuse": z_fuse,
            "z_cal": z_cal,
            "z_si": z_si,
            "z_spec": z_spec,
            "lcag_stats": lcag_stats,
        }
        # Prefix calorimeter & silicon aux dicts for E1-E losses, tracking purity eval, and EC-4 cache
        for k, v in cal_out.items():
            if k not in ("embed", "tokens", "token_mask"):
                out[f"cal_{k}"] = v
        for k, v in si_out.items():
            if k not in ("embed", "tokens", "token_mask"):
                out[f"si_{k}"] = v

        return self.finalize_phase2_outputs(out, batch)


def build_ec1_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    load_pretrained_e1: bool = True,
    **kwargs: Any,
) -> PinpointGN2KinNP:
    return PinpointGN2KinNP(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        load_pretrained_e1=load_pretrained_e1,
        **kwargs,
    )


__all__ = [
    "CompactSiliconKalmanAdapter",
    "PinpointGN2KinNP",
    "QKNormGN3RegisterFusion",
    "build_ec1_model",
]
