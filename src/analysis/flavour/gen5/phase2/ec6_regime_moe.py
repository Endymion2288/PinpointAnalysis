r"""Pinpoint-Gen5 Phase 2 (`EC-6`): `Pinpoint-Gen5-RegimeNP` Observable 4-Regime Specialist MoE.

Implements Section 3.1 `EC-6` + Deltas D2–D5 of the Stage 333 Engineering Blueprint:
  - **Shared Dual-Scale Trunk**:
      1. Warm-started audited `E1-E` `CalorimeterDesat3DEncoder` (`2`-ep freeze -> `0.15x`-LR
         co-adaptation, Delta D5) + `M1/M2` dual-scale Pre-LN gated station refinements.
      2. `SpectrometerInBoreEncoder` (`r < 95 mm` In-Bore vs `r > 100 mm` Non-Bore + OS dimuon).
      3. QK-Normalized cross-modal base fusion (`z_base (256d)`).
  - **4 Pure-Observable Specialist Experts (`Top-2` active via deterministic `o_route(x)`)**:
      - **Expert $E_1$ (`Front30_obs`)**: Upgraded `SiliconTrackerEncoder(mode="e2e_kalman_gnc")` +
        **Recoil-Referenced Zero-MHA $SO(2)_z \rtimes \mathbb{Z}_2$ `WeakDecayLCAGModule` (`E2-G`)**
        (`Topographs` DROPPED per Delta D2!) ingesting `E1-E` hadronic recoil $\hat{\mathbf{p}}_{T,\text{had}}$
        (`cos Delta_phi_iso`) + **Focal ($\gamma=2$) / Menon pair-prior logit-adjusted LCAG loss (`Delta D4`)**
        + **1-prong isolated high-IP weak-track node summary** + Billoir/GNC PV (`<= 0.30 mm`),
        strictly compacted to active-silicon events (`0` Si compute on `ScintOnly_obs`) and trained
        with dedicated `100%` `Front30_obs` specialist gradient budget!
      - **Expert $E_2$ (`Interm150_obs`)**: `20.2 X_0` tungsten sandwich shower-start & long-flight
        MIP specialist (`PreLNResGate1D` over early stations + silicon activity summaries).
      - **Expert $E_3$ (`ScintOnly_obs`)**: Zero silicon compute; deep 54-station EM/hadronic
        cascade, multi-dilation longitudinal profile, and lateral axis-asymmetry specialist.
      - **Expert $E_4$ (`InBore-Muon_obs`)**: Sagitta `q/p` + OS dimuon charm CR + NOMAD
        $(\phi_{\mu H}, Q_{T,\mu}, M_{T,\mu})$ specialist.
  - **Deterministic Pure-Observable `Top-2` Routing (`o_route`)**:
      Activates strictly 2 experts per event (`primary = regime_obs_id`, `secondary = deterministic
      observable complement`: `E4` if `has_inbore_muon_obs`, else `E1`/`E2`/`E3`), with `Gate-A atol=0.0`
      and single-event i.i.d. `<= 1e-5`.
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
from analysis.flavour.gen5.losses_and_health import menon_logit_adjusted_ce
from analysis.flavour.gen5.phase1_multimodal_3d import SpectrometerInBoreEncoder
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_LCAG_STATS_DIM,
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    STANDARD_HEAD_SUBSTRINGS,
    Phase2ModelInterface,
    PreLNResGate1D,
    compute_focal_menon_lcag_loss,
    extract_lcag_genealogy_stats,
    load_pretrained_e1_cal_encoder,
)
from analysis.flavour.gen5.phase2.ec1_gn2_kin_np import QKNormGN3RegisterFusion
from analysis.flavour.gen5.silicon_tracker import (
    SiliconTrackerEncoder,
    compute_silicon_tracker_loss,
)
from analysis.flavour.gen5.weak_decay_lcag import WeakDecayLCAGModule


class RecoilReferencedLCAGExpertE1(nn.Module):
    """Expert $E_1$ (`Front30_obs`): Compacted Kalman-GNC + Recoil-Referenced Zero-MHA `LCAG` (`E2-G`).

    Zero `MultiheadAttention` (`Topographs` DROPPED per Delta D2). Enriches top-20 track tokens
    with `E1-E` recoil azimuthal alignment `cos(Delta_phi(track, p_T_had))` & `|p_T_had|` BEFORE
    message passing, and appends explicit 1-prong isolated high-IP weak-track node readout (`Delta D4`).
    """

    def __init__(
        self,
        *,
        hidden_dim: int = 128,
        out_dim: int = PHASE2_Z_DIM,
        max_tracklets: int = 96,
        top_k_tokens: int = 20,
        n_fuse_tokens: int = 5,
        dropout: float = 0.10,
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
        # Recoil conditioning injection onto each track token (SO(2)-invariant cos_dphi, sin_abs, log_pT)
        self.recoil_tok_inject = nn.Sequential(
            nn.LayerNorm(hidden_dim + 4),
            nn.Linear(hidden_dim + 4, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.recoil_gate = nn.Parameter(torch.full((1, 1, hidden_dim), 0.10))

        # Pure zero-MHA SO(2)_z x Z_2 Weak-Decay LCAG module (E2-G winner)
        self.lcag = WeakDecayLCAGModule(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            n_layers=3,
        )
        # Dedicated 1-prong isolated high-IP weak-track node attention pool (Delta D4)
        self.one_prong_q = nn.Sequential(
            nn.LayerNorm(hidden_dim + 5),
            nn.Linear(hidden_dim + 5, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )
        self.embed_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 3 + PHASE2_LCAG_STATS_DIM),
            nn.Linear(hidden_dim * 3 + PHASE2_LCAG_STATS_DIM, out_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(out_dim, out_dim),
        )
        self.fuse_tok_q = nn.Linear(hidden_dim, self.n_fuse_tokens)
        self.tok_proj = nn.Linear(hidden_dim, out_dim)

    def forward(
        self,
        batch: Mapping[str, torch.Tensor],
        recoil_pt_xy_gev: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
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
        rec_xy = (
            recoil_pt_xy_gev.float()
            if recoil_pt_xy_gev is not None
            else torch.zeros((bsz, 2), dtype=torch.float32, device=dev)
        )

        # Bitwise-identical active-silicon compaction: ZERO silicon/LCAG compute on ScintOnly_obs!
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
            sub_out = self.forward(sub_b, recoil_pt_xy_gev=rec_xy.index_select(0, idx_act))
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
        tok_m = si["si_token_mask"]
        mf = tok_m.float()

        # Compute SO(2)-invariant recoil features per track: [cos_dphi, |sin_dphi|, log1p(|pT_rec|), has_rec]
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            tx = si["top_trk_kin"][..., 3].float()
            ty = si["top_trk_kin"][..., 4].float()
            t_mag = torch.sqrt(tx * tx + ty * ty + 1e-10)
            rx = rec_xy[:, 0:1]
            ry = rec_xy[:, 1:2]
            r_mag = torch.sqrt(rx * rx + ry * ry + 1e-8)
            has_r = (r_mag > 0.15).float()
            cos_dphi = ((tx * rx + ty * ry) / (t_mag * r_mag)).clamp(-1.0, 1.0) * mf * has_r
            sin_abs = ((tx * ry - ty * rx).abs() / (t_mag * r_mag)).clamp(0.0, 1.0) * mf * has_r
            log_rmag = (torch.log1p(r_mag) / 4.0).expand_as(cos_dphi) * mf
            rec_f = torch.stack([cos_dphi, sin_abs, log_rmag, has_r.expand_as(cos_dphi) * mf], dim=-1)

        si_toks_cond = si["si_tokens"] + self.recoil_gate * self.recoil_tok_inject(
            torch.cat([si["si_tokens"], rec_f.to(si["si_tokens"].dtype)], dim=-1)
        ) * mf.unsqueeze(-1)

        lcag_out = self.lcag(
            si_toks_cond,
            si["top_trk_kin"],
            tok_m,
            w_real=si["top_w_real"],
            w_hf=si["top_w_hf"],
            p_conv=si["top_p_conv"],
            ip_sig=si["top_ip_sig"],
            p_eff_gev=si["top_p_eff_gev"],
            orig_probs=si["top_orig_probs"],
        )
        lcag_probs = F.softmax(lcag_out["lcag_logits"].float(), dim=-1)
        lcag_stats = extract_lcag_genealogy_stats(
            trk_mask=tok_m,
            w_real=si["top_w_real"],
            w_hf=si["top_w_hf"],
            p_conv=si["top_p_conv"],
            ip_sig=si["top_ip_sig"],
            p_eff_gev=si["top_p_eff_gev"],
            trk_kin=si["top_trk_kin"],
            lcag_probs=lcag_probs,
            recoil_pt_xy_gev=rec_xy,
            v_pv_mm=si.get("v_pv_mm"),
            v_sv_mm=si.get("v_sv_mm"),
        )

        # 1-prong isolated high-IP weak-track node summary (Delta D4)
        node_weak_in = torch.cat(
            [
                lcag_out["lcag_trk_emb"],
                si["top_w_real"].unsqueeze(-1),
                si["top_w_hf"].unsqueeze(-1),
                (1.0 - si["top_p_conv"]).unsqueeze(-1),
                (torch.log1p(si["top_ip_sig"].clamp_min(0.0)) / 3.5).unsqueeze(-1),
                (-cos_dphi).clamp_min(0.0).to(lcag_out["lcag_trk_emb"].dtype).unsqueeze(-1),
            ],
            dim=-1,
        )
        w1p = self.one_prong_q(node_weak_in).squeeze(-1).masked_fill(~tok_m, -1e4)
        a1p = torch.softmax(w1p, dim=1) * mf
        emb_1p = torch.einsum("bk,bkd->bd", a1p, lcag_out["lcag_trk_emb"])

        embed = self.embed_proj(
            torch.cat([si["si_event_emb"], lcag_out["lcag_event_emb"], emb_1p, lcag_stats.to(si["si_event_emb"].dtype)], dim=-1)
        )

        tok_src = lcag_out["lcag_trk_emb"]
        w_q = self.fuse_tok_q(tok_src).masked_fill(~tok_m.unsqueeze(-1), -1e4)
        w_a = torch.softmax(w_q, dim=1) * mf.unsqueeze(-1)
        pooled_toks = self.tok_proj(torch.einsum("bkt,bkd->btd", w_a, tok_src))
        tokens = torch.cat([embed.unsqueeze(1), pooled_toks], dim=1)
        any_t = tok_m.any(dim=1, keepdim=True)
        tmask = torch.cat(
            [torch.ones((bsz, 1), dtype=torch.bool, device=dev), any_t.expand(bsz, self.n_fuse_tokens)],
            dim=1,
        )

        out: dict[str, torch.Tensor] = {
            "embed": embed,
            "tokens": tokens,
            "token_mask": tmask,
            "sv_pred_mm": si["v_sv_mm"],
            "lcag_stats": lcag_stats,
        }
        out.update(si)
        out.update(lcag_out)
        return out


class PinpointGen5RegimeMoE(Phase2ModelInterface):
    """`EC-6: Pinpoint-Gen5-RegimeNP` Step-1 Supervised Top-2 4-Regime Observable Specialist MoE."""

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
        super().__init__(scheme_id="EC-6", z_dim=z_dim)
        self.d_model = int(d_model)
        self.route_dim = int(route_dim)

        # 1. Shared Dual-Scale E1-E Calorimeter Trunk + Spectrometer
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
        # Dual-scale M1 (fine k=3) / M2 (broad k=5, d=2) Pre-LN gated station refinements
        self.m1_fine = PreLNResGate1D(cal_cfg.d_model, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.m2_broad = PreLNResGate1D(cal_cfg.d_model, kernel_size=5, dilation=2, gate_init=0.10, dropout=dropout)

        self.spec_encoder = SpectrometerInBoreEncoder(d_model=d_model, out_dim=z_dim, dropout=dropout)

        # 2. Expert E1 (Front30_obs): Compacted Kalman-GNC + Recoil-Referenced Zero-MHA LCAG
        self.si_encoder = RecoilReferencedLCAGExpertE1(
            hidden_dim=d_model,
            out_dim=z_dim,
            max_tracklets=max_tracklets,
            top_k_tokens=top_k_tokens,
            dropout=dropout,
        )

        # Shared QK-Norm register fusion + direct Pre-LN multimodal skip producing z_base
        self.fusion = QKNormGN3RegisterFusion(
            d_model=z_dim,
            route_dim=route_dim,
            n_registers=4,
            n_layers=2,
            n_heads=8,
            dropout=dropout,
        )
        self.modal_skip = nn.Sequential(
            nn.LayerNorm(z_dim * 3),
            nn.Linear(z_dim * 3, z_dim),
            nn.SiLU(),
        )

        # 3. Four Observable Specialist Experts (each maps specialist context -> delta z in R^z_dim)
        # E1: Front30_obs (silicon + LCAG + recoil + z_base)
        self.expert_e1_front30 = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_LCAG_STATS_DIM + 5),
            nn.Linear(z_dim * 2 + PHASE2_LCAG_STATS_DIM + 5, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
        )
        # E2: Interm150_obs (20.2 X0 sandwich shower-start & early-station MIP specialist)
        self.e2_early_conv = PreLNResGate1D(cal_cfg.d_model, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.expert_e2_interm = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + cal_cfg.d_model * 2 + route_dim),
            nn.Linear(z_dim * 2 + cal_cfg.d_model * 2 + route_dim, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
        )
        # E3: ScintOnly_obs (deep 54-st multi-dilation EM/hadronic cascade + axis asymmetry specialist)
        self.e3_deep_1 = PreLNResGate1D(cal_cfg.d_model, kernel_size=3, dilation=1, gate_init=0.10, dropout=dropout)
        self.e3_deep_2 = PreLNResGate1D(cal_cfg.d_model, kernel_size=5, dilation=2, gate_init=0.10, dropout=dropout)
        self.e3_pool_q = nn.Linear(cal_cfg.d_model, 2)
        self.expert_e3_scint = nn.Sequential(
            nn.LayerNorm(z_dim + cal_cfg.d_model * 3 + 15),
            nn.Linear(z_dim + cal_cfg.d_model * 3 + 15, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
        )
        # E4: InBore-Muon_obs (sagitta q/p + OS dimuon charm CR + NOMAD specialist)
        self.expert_e4_inbore = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + 24 + 15),
            nn.Linear(z_dim * 2 + 24 + 15, z_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(z_dim * 2, z_dim),
        )

        # Residual specialist gate (<= 0.1 init so base fusion never collapses early)
        self.moe_res_gate = nn.Parameter(torch.full((1, z_dim), 0.10))
        # Pure-observable Top-2 router over the 4 specialists (masked deterministically by o_route)
        self.top2_router = nn.Sequential(
            nn.LayerNorm(z_dim + route_dim),
            nn.Linear(z_dim + route_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 4),
        )

        # Dedicated per-expert auxiliary supervision heads (each receives 1.0x unthrottled gradients!)
        self.expert_aux_cls_heads = nn.ModuleList([nn.Linear(z_dim, 7) for _ in range(4)])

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
        extra_heads = STANDARD_HEAD_SUBSTRINGS + ("expert_aux_cls_heads.",)
        groups = {
            "cal_encoder": [
                p for n, p in self.cal_encoder.named_parameters()
                if p.requires_grad and not any(hs in n for hs in extra_heads)
            ],
            "si_encoder": [
                p for n, p in self.si_encoder.named_parameters()
                if p.requires_grad and not any(hs in n for hs in extra_heads)
            ],
            "spec_encoder": [p for p in self.spec_encoder.parameters() if p.requires_grad],
            "fusion": [
                p for n, p in self.named_parameters()
                if p.requires_grad
                and not n.startswith(("cal_encoder.", "si_encoder.", "spec_encoder."))
                and not any(hs in n for hs in extra_heads)
            ],
        }
        return {k: v for k, v in groups.items() if len(v) > 0}

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        aux: dict[str, torch.Tensor] = {}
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
                # 1.6x keeps origin/purity/hf dedicated heads crisp after aux_custom_weight=0.25
                # while shared si_encoder trunk stays strictly capped by PerBranchEMAGradCapper
                aux["e2_track"] = 1.6 * l_si

        # Delta D4: Focal (gamma=2) + Menon pair-prior logit-adjusted LCAG loss
        if "si_lcag_logits" in out and "si_top_trk_cl_idx" in out:
            l_lcag, _ = compute_focal_menon_lcag_loss(
                out["si_lcag_logits"],
                out["si_top_trk_cl_idx"],
                out["si_si_token_mask"],
                batch,
            )
            if l_lcag.requires_grad:
                aux["e2_lcag_focal"] = l_lcag

        # Dedicated per-regime specialist auxiliary CE losses (keeps all 4 experts sharp!)
        if "expert_logits7" in out and "label_4" in batch:
            exp_lg = out["expert_logits7"]  # (B, 4, 7)
            y4 = batch["label_4"].long()
            y7 = batch["label_7"].long() if "label_7" in batch else y4
            reg_id = (
                batch["regime_obs_id"].long().clamp(0, 3)
                if "regime_obs_id" in batch
                else torch.where(batch["o_route"][:, 0] > 0.5, 0, 2).long()
            )
            has_inb = (batch["o_route"][:, 3] > 0.5) if batch["o_route"].shape[1] >= 4 else (reg_id == 3)
            spec_losses = []
            for e_idx in range(4):
                m_e = (has_inb if e_idx == 3 else (reg_id == e_idx))
                if m_e.any():
                    spec_losses.append(
                        menon_logit_adjusted_ce(
                            exp_lg[m_e, e_idx, :].float(),
                            y7[m_e],
                            marginal_7_to_4=True,
                            label_4=y4[m_e],
                            tau_adjust=0.0,
                        )
                    )
            if spec_losses:
                aux["ec6_expert_spec"] = sum(spec_losses) / float(len(spec_losses))

        return aux

    def _deterministic_top2_mask(self, batch: Mapping[str, torch.Tensor], o_route: torch.Tensor) -> torch.Tensor:
        """Pure-observable deterministic Top-2 active specialist mask `(B, 4)` (exact 2 experts/event)."""
        bsz = o_route.shape[0]
        dev = o_route.device
        has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5)
        reg_id = (
            batch["regime_obs_id"].long().clamp(0, 3)
            if "regime_obs_id" in batch
            else torch.where(has_f30, 0, 2).long()
        )
        # Primary expert = exact observable regime_obs_id in {0,1,2,3}
        mask = F.one_hot(reg_id, num_classes=4).bool()
        # Deterministic pure-observable secondary complement:
        #   if has_inbore_muon_obs & primary != 3 -> add E4 (3)
        #   elif primary == 3 -> add E1 (0) if has_f30 else (E2 (1) if o_route[:,1]>0.5 else E3 (2))
        #   elif primary == 0 -> add E3 (2) (deep calorimetry complement)
        #   elif primary == 1 -> add E3 (2) (deep calorimetry complement)
        #   else (primary == 2) -> add E4 (3) (muon/spectrometer complement)
        has_inb = o_route[:, 3] > 0.5
        has_i150 = o_route[:, 1] > 0.5
        sec = torch.where(
            (reg_id != 3) & has_inb,
            torch.full_like(reg_id, 3),
            torch.where(
                reg_id == 3,
                torch.where(has_f30, torch.zeros_like(reg_id), torch.where(has_i150, torch.ones_like(reg_id), torch.full_like(reg_id, 2))),
                torch.where(reg_id == 2, torch.full_like(reg_id, 3), torch.full_like(reg_id, 2)),
            ),
        )
        mask = mask | F.one_hot(sec, num_classes=4).bool()
        return mask  # exactly 2 True entries per event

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
        has_si = batch["has_si_obs"].float() if "has_si_obs" in batch else (o_route[:, 0] > 0.5).float()
        has_f30 = batch["has_front30_obs"].bool() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5)

        # 1. Shared dual-scale calorimeter + spectrometer + compacted Expert E1 (Recoil-LCAG)
        cal_out = self.cal_encoder(batch)
        st_h = self.m2_broad(self.m1_fine(cal_out["station_tokens"]))  # (B, 54, d_cal)
        # Use E1-E hadronic recoil vector p_T_had (cos(Delta_phi) ~ -1 for isolated tau vs +1 for jet-embedded charm!)
        recoil_xy = (
            cal_out["pt_had_gev"]
            if "pt_had_gev" in cal_out
            else (cal_out["kin_vec_pred"][:, 1:3] if "kin_vec_pred" in cal_out else None)
        )

        si_out = self.si_encoder(batch, recoil_pt_xy_gev=recoil_xy)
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
        lcag_stats = si_out["lcag_stats"]

        fuse_out = self.fusion(
            cal_tokens=cal_toks,
            cal_mask=cal_mask,
            si_tokens=si_toks,
            si_mask=si_mask,
            spec_tokens=spec_toks,
            spec_mask=spec_mask,
            o_route=o_route,
        )
        z_base = fuse_out["z_fuse"] + self.modal_skip(torch.cat([z_cal, z_si, z_spec], dim=-1))

        # Kinematics + NOMAD 15d pack (always pure-observable)
        kin_vec = cal_out.get("kin_vec_pred", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float() / 10.0
        nomad_f = cal_out.get("nomad_feat", torch.zeros((bsz, 10), dtype=torch.float32, device=dev)).float()
        if nomad_f.shape[-1] < 10:
            nomad_f = F.pad(nomad_f, (0, 10 - nomad_f.shape[-1]))
        elif nomad_f.shape[-1] > 10:
            nomad_f = nomad_f[:, :10]
        kin_nomad_15 = torch.cat([kin_vec, nomad_f], dim=-1)  # (B, 15)

        # 2. Compute 4 Observable Specialist Experts (each produces delta_z in R^z_dim)
        # Expert E1: Front30_obs
        z_e1 = self.expert_e1_front30(
            torch.cat([z_base, z_si, lcag_stats.to(z_base.dtype), kin_vec.to(z_base.dtype)], dim=-1)
        )
        # Expert E2: Interm150_obs (early 18 stations sandwich shower-start + silicon activity)
        st_early = self.e2_early_conv(st_h[:, :18, :])
        e2_st_pool = torch.cat([st_early.mean(dim=1), st_early.amax(dim=1)], dim=-1)
        z_e2 = self.expert_e2_interm(
            torch.cat([z_base, z_si, e2_st_pool.to(z_base.dtype), o_route.to(z_base.dtype)], dim=-1)
        )
        # Expert E3: ScintOnly_obs (zero Si compute; deep 54-st multi-dilation cascade + NOMAD)
        st_deep = self.e3_deep_2(self.e3_deep_1(st_h))
        w_e3 = torch.softmax(self.e3_pool_q(st_deep), dim=1)  # (B, 54, 2)
        p_e3 = torch.einsum("bsk,bsd->bkd", w_e3, st_deep).reshape(bsz, -1)
        e3_pool = torch.cat([p_e3, st_deep.amax(dim=1)], dim=-1)
        z_e3 = self.expert_e3_scint(
            torch.cat([z_base, e3_pool.to(z_base.dtype), kin_nomad_15.to(z_base.dtype)], dim=-1)
        )
        # Expert E4: InBore-Muon_obs (spec_feat + z_spec + NOMAD recoil)
        spec_f = (
            batch["spec_feat"].float()
            if "spec_feat" in batch
            else torch.zeros((bsz, 24), dtype=torch.float32, device=dev)
        )
        if spec_f.shape[-1] < 24:
            spec_f = F.pad(spec_f, (0, 24 - spec_f.shape[-1]))
        elif spec_f.shape[-1] > 24:
            spec_f = spec_f[:, :24]
        z_e4 = self.expert_e4_inbore(
            torch.cat([z_base, z_spec, spec_f.to(z_base.dtype), kin_nomad_15.to(z_base.dtype)], dim=-1)
        )

        experts_stack = torch.stack([z_e1, z_e2, z_e3, z_e4], dim=1)  # (B, 4, z_dim)
        # Dedicated per-expert aux logits for Stage-1 specialist supervision
        expert_logits7 = torch.stack(
            [self.expert_aux_cls_heads[i](z_base + self.moe_res_gate * experts_stack[:, i, :]) for i in range(4)],
            dim=1,
        )  # (B, 4, 7)

        # Deterministic Pure-Observable Top-2 Gating
        top2_mask = self._deterministic_top2_mask(batch, o_route)  # (B, 4) bool
        r_logits = self.top2_router(torch.cat([z_base, o_route.to(z_base.dtype)], dim=-1)).float()
        r_logits = r_logits.masked_fill(~top2_mask, -1e4)
        top2_weights = F.softmax(r_logits, dim=-1).to(z_base.dtype)  # (B, 4), nonzero ONLY on Top-2 experts
        z_moe_delta = torch.einsum("be,bed->bd", top2_weights, experts_stack)
        z_fuse = z_base + self.moe_res_gate * z_moe_delta

        # 3. Decoupled Head A + PV/SV + Dedicated Front30_obs head
        cls_h = self.cls_stem(torch.cat([z_fuse, o_route.to(z_fuse.dtype), lcag_stats.to(z_fuse.dtype)], dim=-1))
        logits7 = self.proj_logits7(cls_h)
        proc5_logits = self.proj_proc5(cls_h)
        charm_logit = self.proj_charm(cls_h).squeeze(-1)
        # Dedicated Front30_obs head fuses Specialist E1 + z_si + lcag_stats directly!
        f30_logits7 = self.f30_cls_head(
            torch.cat([z_si, z_base + self.moe_res_gate * z_e1, lcag_stats.to(z_si.dtype)], dim=-1)
        )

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
            "moe_top2_weights": top2_weights,
            "expert_logits7": expert_logits7,
        }
        for k, v in cal_out.items():
            if k not in ("embed", "tokens", "token_mask"):
                out[f"cal_{k}"] = v
        for k, v in si_out.items():
            if k not in ("embed", "tokens", "token_mask", "lcag_stats"):
                out[f"si_{k}"] = v

        return self.finalize_phase2_outputs(out, batch)


def build_ec6_model(
    *,
    seed: int = 42,
    cal_ckpt_path: str | Path | None = "auto",
    load_pretrained_e1: bool = True,
    **kwargs: Any,
) -> PinpointGen5RegimeMoE:
    return PinpointGen5RegimeMoE(
        seed=seed,
        cal_ckpt_path=cal_ckpt_path,
        load_pretrained_e1=load_pretrained_e1,
        **kwargs,
    )


__all__ = [
    "PinpointGen5RegimeMoE",
    "RecoilReferencedLCAGExpertE1",
    "build_ec6_model",
]
