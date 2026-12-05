"""Top-level `PinpointGen6UnifiedNet` assembling Engine 0 + Engines I-III across all 14 branches & 4 tiers.

Enforces:
- Runtime Gate-A pure-observable contract (`assert_pure_observable_batch(batch)` on every `forward()`).
- Zero `BatchNorm`, zero `sally_head`, zero `.item()`/`.any()` CPU-GPU host synchronizations.
- Exact single-event `i.i.d.` invariance (`B=1` vs `B=N`, permutation invariance <= 1e-5).
- Active-Si compaction & zero-cluster ScintOnly fast path (0 silicon FLOPs on ScintOnly & exact 0.0
  silicon leakage in `forward_lupi_student()`).
- All 4 nested parameter tiers (`small_8m_centroid`, `small_11m_fullpix`, `medium_21m_fullpix`,
  `large_35m_fullpix`) and all 14 orthogonal causal branches (16 `Gen6Config` fields).
"""

from __future__ import annotations

from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.config import (
    Gen6Config,
    Gen6ObservableBatch,
    assert_pure_observable_batch,
)
from analysis.flavour.gen6.data_pipeline import scatter_bar_csr_to_dense_3d
from analysis.flavour.gen6.encoders.calorimeter import MaskedStereoCalEncoder
from analysis.flavour.gen6.encoders.silicon import CleanDualSiEncoder
from analysis.flavour.gen6.encoders.silicon_fullpix import PinpointFullPixFrontend
from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import (
    CleanGlobalGatedFusion,
    RMSNorm,
    SplitMCSHGPFUOT,
)
from analysis.flavour.gen6.fusion.topodecay import TopoDecayReasoner
from analysis.flavour.gen6.fusion.varsurprise_lupi import (
    M3VarJEPASurpriseLUPI,
    strip_silicon_observables,
)
from analysis.flavour.gen6.heads.ple_film_heads import (
    CleanMoE54StHeads,
    ObservableFiLMTaskPLEHeads,
)
from analysis.flavour.gen6.heads.taushell_fmpe import TauShellFMPEHead


def scatter_bar_csr_to_grid(
    bar_pe_sat: torch.Tensor,
    bar_time_ns: torch.Tensor,
    bar_station: torch.Tensor,
    bar_view_idx: torch.Tensor,
    bar_cu_seqlens: torch.Tensor,
    *,
    n_stations: int = 54,
    n_bars: int = 40,
    view_idx_encoding: str = "linear40",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU CSR -> dense `(B, 2, 54, 40)` calorimeter scatter (zero `.item()`/`.any()` sync!).

    Delegates directly to canonical `data_pipeline.scatter_bar_csr_to_dense_3d` with default
    `view_idx_encoding="linear40"` (`view * 40 + bar_idx`, 0..79) and `-1.0` fill on invalid times.
    """
    del n_stations, n_bars
    return scatter_bar_csr_to_dense_3d(
        bar_pe_sat,
        bar_time_ns,
        bar_station,
        bar_view_idx,
        bar_cu_seqlens,
        view_idx_encoding=view_idx_encoding,  # type: ignore[arg-type]
    )


class PinpointGen6UnifiedNet(nn.Module):
    """Unified Pinpoint-Gen6 Multi-Detector Physics Architecture (Engine 0 + Engines I-III).

    Supports all 14 orthogonal causal branches (16 `Gen6Config` fields) and all 4 nested
    IsoFLOP tiers (`small_8m_centroid`, `small_11m_fullpix`, `medium_21m_fullpix`, `large_35m_fullpix`).
    """

    def __init__(self, cfg: Gen6Config | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else Gen6Config()
        c = self.cfg

        eng0_depth, assoc_depth, topo_depth, ple_depth = c.tier_depths
        d_si = int(c.d_si)
        d_cal = int(c.d_cal)
        d_fuse = int(c.d_fuse)
        n_heads_fuse = 8 if d_fuse % 8 == 0 else 4

        # ------------------------------------------------------------------
        # Stage I-Cal: All-54-Station Calorimeter Encoder
        # ------------------------------------------------------------------
        self.cal_encoder = MaskedStereoCalEncoder(
            d_cal=d_cal,
            n_layers=eng0_depth,
            n_cal_subclusters=int(c.n_cal_subclusters),
            cal_backbone=c.cal_backbone,
            dropout=float(c.dropout),
        )

        # ------------------------------------------------------------------
        # Stage I-Spec: Clean 10-Feature Smeared Spectrometer Encoder
        # ------------------------------------------------------------------
        self.spec_encoder = CleanSmearedSpectrometerEncoder(
            d_out=d_cal,
            n_spec_slots=int(c.n_spec_slots),
            d_hidden=max(96, d_cal // 2),
            n_heads=4,
            dropout=float(c.dropout),
        )

        # ------------------------------------------------------------------
        # Stage I-Si & Stage II: Priority-#1 Engine 0 FullPix OR Centroid Control
        # ------------------------------------------------------------------
        self.use_fullpix_si = c.fullpix_encoder_mode == "foveapix_splitnet"
        if self.use_fullpix_si:
            self.si_encoder: nn.Module = PinpointFullPixFrontend.from_config(c)
        else:
            self.si_encoder = CleanDualSiEncoder.from_config(c)

        # ------------------------------------------------------------------
        # Stage III: Particle-Level Cross-Modal Association (Engine I)
        # ------------------------------------------------------------------
        if c.fusion_mode == "mcs_hgpf_uot":
            self.fusion: nn.Module = SplitMCSHGPFUOT(
                d_si=d_si,
                d_cal=d_cal,
                d_spec=d_cal,
                d_fuse=d_fuse,
                n_trk_slots=int(c.n_trk_slots),
                n_cal_subclusters=int(c.n_cal_subclusters),
                n_spec_slots=int(c.n_spec_slots),
                n_particle_slots=int(c.n_particle_slots),
                n_layers=assoc_depth,
                n_heads=n_heads_fuse,
                dropout=float(c.dropout),
                enable_split_2xmip=bool(c.enable_diffsensor_fullpix_bridge),
            )
        else:
            self.fusion = CleanGlobalGatedFusion(
                d_si=d_si,
                d_cal=d_cal,
                d_spec=d_cal,
                d_fuse=d_fuse,
                n_trk_slots=int(c.n_trk_slots),
                n_cal_subclusters=int(c.n_cal_subclusters),
                n_spec_slots=int(c.n_spec_slots),
                n_particle_slots=int(c.n_particle_slots),
                dropout=float(c.dropout),
            )

        # ------------------------------------------------------------------
        # Stage III-B: 3-Mode M3-VarJEPA Physical Surprise & LUPI
        # ------------------------------------------------------------------
        self.varsurprise: M3VarJEPASurpriseLUPI | None = (
            M3VarJEPASurpriseLUPI(
                d_si=d_si,
                d_cal=d_cal,
                d_spec=d_cal,
                d_latent=64,
                d_hidden=128,
            )
            if c.enable_varsurprise_lupi
            else None
        )

        # ------------------------------------------------------------------
        # Stage IV: TopoDecayReasoner (FP64 64x64 DCA + MIParT / Cl(1,3)-GATr)
        # ------------------------------------------------------------------
        self.topodecay = TopoDecayReasoner(
            d_fuse=d_fuse,
            edge_dim=64,
            n_layers=topo_depth,
            n_heads=n_heads_fuse,
            decay_equiv=c.decay_equiv,
            decay_mode=c.decay_mode,
            dropout=float(c.dropout),
        )

        # Compact global observable + foveal + IPT-Spec + kink context projector
        self.global_ctx_proj = nn.Sequential(
            RMSNorm(23 + 8 + 32 + 30 + 5),
            nn.Linear(23 + 8 + 32 + 30 + 5, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            RMSNorm(128),
        )
        self.foveal_pool_proj = nn.Sequential(
            RMSNorm(d_si),
            nn.Linear(d_si, 128),
            nn.SiLU(),
        )

        # Optional Beyond-2: 5D TauShell-FMPE inverse kinematics posterior head
        fmpe_cond_dim = 3 * d_fuse + 128 + 128 + 128 + 8 + 8
        self.taushell_fmpe: TauShellFMPEHead | None = (
            TauShellFMPEHead(
                cond_in_dim=fmpe_cond_dim,
                hidden_dim=192,
                n_layers=4,
                n_qmc_seeds=8,
                n_ode_steps=6,
            )
            if c.enable_taushell_fmpe
            else None
        )

        # ------------------------------------------------------------------
        # Stage V: Observable-FiLM x TaskPLE OR Clean All-54-Station MoE (NO sally_head!)
        # ------------------------------------------------------------------
        head_in_dim = fmpe_cond_dim + (6 if self.taushell_fmpe is not None else 0)
        if c.mtl_head_mode == "observable_film_ple":
            self.heads: nn.Module = ObservableFiLMTaskPLEHeads(
                in_dim=head_in_dim,
                d_fuse=d_fuse,
                d_cal=d_cal,
                o_dim=8,
                n_ple_layers=ple_depth,
                dropout=float(c.dropout),
                min_scale_mm=float(c.ndive_sigma_reg_min_mm),
            )
        else:
            self.heads = CleanMoE54StHeads(
                in_dim=head_in_dim,
                d_fuse=d_fuse,
                d_cal=d_cal,
                o_dim=8,
                dropout=float(c.dropout),
                min_scale_mm=float(c.ndive_sigma_reg_min_mm),
            )

    def _unpack_calorimeter_grids(
        self,
        batch: Mapping[str, torch.Tensor],
        bsz: int,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if "scint_pe_grid" in batch:
            pe = batch["scint_pe_grid"].float()
            tm = (
                batch["scint_time_grid"].float()
                if "scint_time_grid" in batch
                else torch.zeros_like(pe)
            )
            va = (
                batch["scint_valid_grid"].bool()
                if "scint_valid_grid" in batch
                else (pe > 0.0)
            )
            return pe, tm, va

        if "bar_pe_sat" in batch and "bar_cu_seqlens" in batch:
            enc = batch.get("bar_view_idx_encoding", "linear40")
            if not isinstance(enc, str):
                enc = "linear40"
            return scatter_bar_csr_to_grid(
                batch["bar_pe_sat"],
                batch.get("bar_time_ns", torch.full_like(batch["bar_pe_sat"], -1.0)),
                batch["bar_station"],
                batch["bar_view_idx"],
                batch["bar_cu_seqlens"],
                view_idx_encoding=enc,
            )

        pe = torch.zeros((bsz, 2, 54, 40), dtype=torch.float32, device=dev)
        return pe, torch.full_like(pe, -1.0), torch.zeros((bsz, 2, 54, 40), dtype=torch.bool, device=dev)

    def _empty_si_out(self, bsz: int, dev: torch.device, dtype: torch.dtype) -> dict[str, torch.Tensor]:
        """Deterministic zero silicon dictionary for 0-cluster ScintOnly / LUPI student batches."""
        n_t = int(self.cfg.n_trk_slots)
        n_v = int(self.cfg.n_vtx_slots)
        d_si = int(self.cfg.d_si)
        return {
            "w_phys": torch.empty((0,), dtype=torch.float32, device=dev),
            "clean_cl_mask": torch.empty((0,), dtype=torch.bool, device=dev),
            "srd_plane_logits": torch.empty((0,), dtype=torch.float32, device=dev),
            "subhit_xyz_mm": torch.empty((0, 3), dtype=torch.float64, device=dev),
            "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=torch.float64, device=dev),
            "foveal_tokens": torch.zeros((bsz, 4, d_si), dtype=dtype, device=dev),
            "cl_kink_surprise": torch.empty((0, 6), dtype=torch.float32, device=dev),
            "trk_feat": torch.zeros((bsz, n_t, d_si), dtype=dtype, device=dev),
            "trk_state_0": torch.zeros((bsz, n_t, 5), dtype=torch.float64, device=dev),
            "trk_logE_post": torch.zeros((bsz, n_t, 2), dtype=torch.float64, device=dev),
            "trk_mask": torch.zeros((bsz, n_t), dtype=torch.bool, device=dev),
            "vtx_xyz_mm": torch.zeros((bsz, n_v, 3), dtype=torch.float64, device=dev),
            "vtx_cov_mm2": torch.eye(3, dtype=torch.float64, device=dev).view(1, 1, 3, 3).expand(bsz, n_v, 3, 3).clone(),
            "vtx_flight_sig": torch.zeros((bsz, n_v), dtype=torch.float32, device=dev),
            "sv_slots_mm": torch.zeros((bsz, 5, 3), dtype=torch.float64, device=dev),
            "trk_ip_um": torch.zeros((bsz, n_t), dtype=torch.float32, device=dev),
            "trk_ip_sig": torch.zeros((bsz, n_t), dtype=torch.float32, device=dev),
            "trk_cov_xy_mm2": torch.full((bsz, n_t, 2), 1e-4, dtype=torch.float32, device=dev),
            "trk_is_2xmip_prob": torch.zeros((bsz, n_t), dtype=torch.float32, device=dev),
            "kink_slots_feat": torch.zeros((bsz, 3, 10), dtype=torch.float32, device=dev),
            "ipt_spec_stitched_feat": torch.zeros((bsz, 4, 8), dtype=torch.float32, device=dev),
            "cl_origin_logits": torch.empty((0, 5), dtype=torch.float32, device=dev),
            "cl_trk_emb": torch.empty((0, 32), dtype=torch.float32, device=dev),
            "f30_si_logits7": torch.zeros((bsz, 7), dtype=torch.float32, device=dev),
            "z_si_s": torch.zeros((bsz, d_si), dtype=dtype, device=dev),
            "z_si_u": torch.zeros((bsz, d_si), dtype=dtype, device=dev),
        }

    @staticmethod
    def _attach_derived_si_track_attrs(si_dict: dict[str, torch.Tensor], n_ev: int, dev: torch.device) -> dict[str, torch.Tensor]:
        """Attach per-track `trk_cov_xy_mm2` (from `trk_cov_0`) and `trk_is_2xmip_prob` (from subhits)."""
        out = dict(si_dict)
        if "trk_cov_xy_mm2" not in out and "trk_cov_0" in out:
            c0 = out["trk_cov_0"].float()
            out["trk_cov_xy_mm2"] = torch.stack([c0[..., 0, 0], c0[..., 1, 1]], dim=-1).clamp(1e-6, 1e4)
        if (
            "trk_is_2xmip_prob" not in out
            and "subhit_is_2xmip_prob" in out
            and "hit_to_trk_sigmoid" in out
            and "batch_sub_ptr" in out
            and int(out["subhit_is_2xmip_prob"].shape[0]) > 0
            and int(out["batch_sub_ptr"].shape[0]) - 1 == n_ev
        ):
            sub_p2x = out["subhit_is_2xmip_prob"].float()
            h2t = out["hit_to_trk_sigmoid"].float()
            n_sub = min(int(sub_p2x.shape[0]), int(h2t.shape[0]))
            ptr = out["batch_sub_ptr"].long().to(dev)
            counts = (ptr[1:] - ptr[:-1]).clamp_min(0)
            ev_sub = torch.repeat_interleave(
                torch.arange(n_ev, dtype=torch.long, device=dev), counts, output_size=n_sub
            )
            num = torch.zeros((n_ev, h2t.shape[1]), dtype=torch.float32, device=dev)
            den = torch.zeros((n_ev, h2t.shape[1]), dtype=torch.float32, device=dev)
            num.index_add_(0, ev_sub, h2t[:n_sub] * sub_p2x[:n_sub].unsqueeze(-1))
            den.index_add_(0, ev_sub, h2t[:n_sub])
            out["trk_is_2xmip_prob"] = (num / den.clamp_min(1e-4)).clamp(0.0, 1.0)
        return out

    def _scatter_active_si(
        self,
        si_act: dict[str, torch.Tensor],
        active_idx: torch.Tensor,
        bsz: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Scatter active-Si compacted outputs `(N_act, ...)` back to full batch `(B, ...)`."""
        base = self._empty_si_out(bsz, dev, dtype)
        n_act = int(active_idx.shape[0])
        out: dict[str, torch.Tensor] = dict(base)
        idx = active_idx.long().to(dev)
        for k, v in si_act.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == n_act and k not in (
                "w_phys",
                "clean_cl_mask",
                "srd_plane_logits",
                "subhit_xyz_mm",
                "cluster_base_xyz_mm",
                "subhit_cov_xy_mm2",
                "subhit_exist_prob",
                "subhit_is_2xmip_prob",
                "subhit_morph_emb",
                "subhit_parent_cl_idx",
                "mult_logits",
                "mdn_weights",
                "mdn_offsets_mm",
                "mdn_cov_mm2",
                "batch_sub_ptr",
                "h_global",
                "subhit_emb",
                "cl_kink_surprise",
                "cl_origin_logits",
                "cl_trk_emb",
                "triplet_state_logits",
                "hit_to_trk_sigmoid",
            ):
                full_t = torch.zeros((bsz,) + tuple(v.shape[1:]), dtype=v.dtype, device=dev)
                full_t.index_copy_(0, idx, v)
                out[k] = full_t
            else:
                out[k] = v
        return out

    def _mask_si_out_by_has_si(
        self,
        si_full: dict[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        bsz: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        """Reset all per-event `(B, ...)` silicon outputs to `_empty_si_out` where `~has_si_obs`."""
        base = self._empty_si_out(bsz, dev, dtype)
        keep_b = has_si_obs.to(device=dev, dtype=torch.bool)
        per_cluster_keys = {
            "w_phys",
            "clean_cl_mask",
            "srd_plane_logits",
            "subhit_xyz_mm",
            "cluster_base_xyz_mm",
            "subhit_cov_xy_mm2",
            "subhit_exist_prob",
            "subhit_is_2xmip_prob",
            "subhit_morph_emb",
            "subhit_parent_cl_idx",
            "mult_logits",
            "mdn_weights",
            "mdn_offsets_mm",
            "mdn_cov_mm2",
            "batch_sub_ptr",
            "h_global",
            "subhit_emb",
            "cl_kink_surprise",
            "cl_origin_logits",
            "cl_trk_emb",
            "triplet_state_logits",
            "hit_to_trk_sigmoid",
        }
        out: dict[str, torch.Tensor] = dict(base)
        for k, v in si_full.items():
            if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == bsz and k not in per_cluster_keys:
                m_view = keep_b.view((bsz,) + (1,) * (v.ndim - 1))
                b_val = base[k] if k in base and base[k].shape == v.shape else torch.zeros_like(v)
                out[k] = torch.where(m_view, v, b_val.to(dtype=v.dtype))
            else:
                out[k] = v
        return out

    def _run_silicon(
        self,
        batch: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        bsz: int,
        dev: torch.device,
        dtype: torch.dtype,
    ) -> dict[str, torch.Tensor]:
        if "cl_plane" not in batch or int(batch["cl_plane"].shape[0]) == 0 or "batch_cl_ptr" not in batch:
            return self._empty_si_out(bsz, dev, dtype)

        batch_cl_ptr = batch["batch_cl_ptr"]
        n_ptr_ev = int(batch_cl_ptr.shape[0]) - 1
        # Pure Python int shape check (zero GPU sync): empty pointer -> immediate empty Si out!
        if n_ptr_ev <= 0:
            return self._empty_si_out(bsz, dev, dtype)

        if n_ptr_ev == bsz:
            si_full = self.si_encoder(
                batch,
                cal_coarse_axis=cal_out["cal_coarse_axis"],
                cal_front_bar_e=cal_out["cal_front_bar_e"],
                spec_out=spec_out,
            )
            si_full = self._attach_derived_si_track_attrs(si_full, bsz, dev)
            return self._mask_si_out_by_has_si(si_full, has_si_obs, bsz, dev, dtype)

        # Compacted active-Si pointer (`0 < n_ptr_ev < bsz`):
        # Map compacted entries cleanly to exact active_si_idx or ascending `has_si_obs` positions
        # using pure-tensor zero-sync argsort (ZERO `.nonzero()` / `.item()` / `.any()` sync!).
        n_use = min(n_ptr_ev, bsz)
        if "active_si_idx" in batch and int(batch["active_si_idx"].shape[0]) == n_ptr_ev:
            act_idx = batch["active_si_idx"].long().to(dev)[:n_use]
        else:
            ar = torch.arange(bsz, dtype=torch.long, device=dev)
            sort_key = (~has_si_obs.to(device=dev, dtype=torch.bool)).long() * bsz + ar
            act_idx = torch.argsort(sort_key)[:n_use]

        # Build compacted silicon sub-batch so `v_anchor_mm` & `sim_diffusion_um` align with `act_idx`!
        si_batch: dict[str, Any] = dict(batch)
        si_batch["v_anchor_mm"] = v_anchor_mm.index_select(0, act_idx)
        if "sim_diffusion_um" in batch and isinstance(batch["sim_diffusion_um"], torch.Tensor) and batch["sim_diffusion_um"].shape[0] == bsz:
            si_batch["sim_diffusion_um"] = batch["sim_diffusion_um"].index_select(0, act_idx)

        spec_act = {
            k: (v.index_select(0, act_idx) if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == bsz else v)
            for k, v in spec_out.items()
        }
        si_act = self.si_encoder(
            si_batch,
            cal_coarse_axis=cal_out["cal_coarse_axis"].index_select(0, act_idx),
            cal_front_bar_e=cal_out["cal_front_bar_e"].index_select(0, act_idx),
            spec_out=spec_act,
        )
        si_act = self._attach_derived_si_track_attrs(si_act, n_use, dev)
        scattered = self._scatter_active_si(si_act, act_idx, bsz, dev, dtype)
        return self._mask_si_out_by_has_si(scattered, has_si_obs, bsz, dev, dtype)

    def forward(self, batch: Gen6ObservableBatch | Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Pure-observable end-to-end forward pass (Gate-A == 0.0, single-event i.i.d.)."""
        # Runtime Gate-A hard assertion: reject ANY truth key, rn_log_u7, or pos_idx!
        assert_pure_observable_batch(batch)

        o_route = batch["o_route"].float()
        bsz = int(o_route.shape[0])
        dev = o_route.device

        v_anchor_mm = (
            batch["v_anchor_mm"].float()
            if "v_anchor_mm" in batch
            else torch.tensor([[0.0, 0.0, -2400.0]], dtype=torch.float32, device=dev).expand(bsz, 3)
        )
        has_si_obs = (
            batch["has_si_obs"].bool()
            if "has_si_obs" in batch
            else torch.zeros((bsz,), dtype=torch.bool, device=dev)
        )
        spec_feat_clean = (
            batch["spec_feat_clean"].float()
            if "spec_feat_clean" in batch
            else torch.zeros((bsz, 10), dtype=torch.float32, device=dev)
        )
        global_feat_clean = (
            batch["global_feat_clean"].float()
            if "global_feat_clean" in batch
            else torch.zeros((bsz, 23), dtype=torch.float32, device=dev)
        )
        spec_xy_mm = (
            batch["spec_xy_mm"].float()
            if "spec_xy_mm" in batch
            else torch.zeros((bsz, 32, 2), dtype=torch.float32, device=dev)
        )
        spec_station = (
            batch["spec_station"]
            if "spec_station" in batch
            else torch.zeros((bsz, 32), dtype=torch.uint8, device=dev)
        )
        spec_valid = (
            batch["spec_valid"].bool()
            if "spec_valid" in batch
            else torch.zeros((bsz, 32), dtype=torch.bool, device=dev)
        )

        # 1. Stage I-Cal: Unpack CSR -> dense (B, 2, 54, 40) & encode all 54 stations
        pe_grid, time_grid, valid_grid = self._unpack_calorimeter_grids(batch, bsz, dev)
        cal_out = self.cal_encoder(
            scint_pe_grid=pe_grid,
            scint_time_grid=time_grid,
            scint_valid_grid=valid_grid,
            spec_feat_clean=spec_feat_clean,
            v_anchor_mm=v_anchor_mm,
        )
        trunk_dtype = cal_out["st_h"].dtype

        # 2. Stage I-Spec: Smeared spectrometer encoder (passing v_anchor_mm!)
        spec_out = self.spec_encoder(
            spec_xy_mm=spec_xy_mm,
            spec_station=spec_station,
            spec_valid=spec_valid,
            spec_feat_clean=spec_feat_clean,
            v_anchor_mm=v_anchor_mm,
        )

        # 3. Stage I-Si & Stage II: Engine 0 FullPix OR Centroid Control
        si_out = self._run_silicon(batch, cal_out, spec_out, has_si_obs, v_anchor_mm, bsz, dev, trunk_dtype)

        # 4. Stage III: Particle-level cross-modal association (Split-MCS-HGPF-UOT or Global Gated)
        part_out = self.fusion(si_out, cal_out, spec_out, has_si_obs, v_anchor_mm=v_anchor_mm)

        # 5. Stage III-B: 3-Mode M3-VarJEPA 8D Physical Surprise
        if self.varsurprise is not None:
            surp_out = self.varsurprise(si_out, cal_out, spec_out, v_anchor_mm, has_si_obs)
            surprise_vec = surp_out["surprise_vec"]
        else:
            surp_out = {}
            surprise_vec = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)

        # 6. Stage IV: TopoDecayReasoner (single-pass FP64 64x64 DCA + MIParT / Cl(1,3)-GATr)
        topo_out = self.topodecay(part_out, si_out, cal_out, spec_out)

        # 7. Assemble anti-drowning event vector [z_iso || z_bulk || z_joint || z_kin || foveal || ctx || surprise || fastmtt]
        fov_tok = si_out.get("foveal_tokens", torch.zeros((bsz, 4, self.cfg.d_si), dtype=trunk_dtype, device=dev))
        z_fov = self.foveal_pool_proj(fov_tok.mean(dim=1).to(trunk_dtype)) * has_si_obs.to(trunk_dtype).unsqueeze(-1)

        has_si_m = has_si_obs.float().unsqueeze(-1)
        ipt_raw = si_out.get("ipt_spec_stitched_feat", torch.zeros((bsz, 4, 8), dtype=torch.float32, device=dev)).float().reshape(bsz, 32)
        kink_raw = si_out.get("kink_slots_feat", torch.zeros((bsz, 3, 10), dtype=torch.float32, device=dev)).float().reshape(bsz, 30)
        # Mask by has_si_obs & clamp safely to [-20, 20] so NO outlier coordinate can ever shock RMSNorm(ctx_raw)
        ipt_flat = torch.where(torch.isfinite(ipt_raw), ipt_raw, torch.zeros_like(ipt_raw)).clamp(-20.0, 20.0) * has_si_m
        kink_flat = torch.where(torch.isfinite(kink_raw), kink_raw, torch.zeros_like(kink_raw)).clamp(-20.0, 20.0) * has_si_m
        cal_micro = cal_out.get("cal_distilled_micro_feat", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float()
        ctx_raw = torch.cat(
            [
                global_feat_clean[:, :23],
                o_route[:, :8],
                ipt_flat,
                kink_flat,
                cal_micro,
            ],
            dim=-1,
        ).to(trunk_dtype)
        z_ctx = self.global_ctx_proj(ctx_raw)

        event_feat = torch.cat(
            [
                topo_out["z_iso"].to(trunk_dtype),
                topo_out["z_bulk"].to(trunk_dtype),
                part_out["z_joint_shared"].to(trunk_dtype),
                topo_out["z_kin"].to(trunk_dtype),
                z_fov.to(trunk_dtype),
                z_ctx.to(trunk_dtype),
                surprise_vec.to(trunk_dtype),
                topo_out["fastmtt_v2_feat"].to(trunk_dtype),
            ],
            dim=-1,
        )

        # 8. Optional Beyond-2: 5D TauShell-FMPE inverse kinematics posterior head
        # (fast 1-step distilled shortcut during training; full 6-step midpoint Jacobian ODE in eval())
        fmpe_post_stats: torch.Tensor | None = None
        fmpe_out: dict[str, torch.Tensor] = {}
        if self.taushell_fmpe is not None:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                e_vis_gev = cal_out.get("cal_e_tot_gev", torch.full((bsz,), 50.0, dtype=torch.float32, device=dev))
                m_vis_gev = (torch.expm1(topo_out["fastmtt_v2_feat"][:, 0].float().clamp(-2.0, 6.0))).clamp_min(0.05)
                p_vis_p4_gev = torch.einsum(
                    "bm,bmd->bd",
                    topo_out["topograph_assign"][:, :, 2].float() * part_out["part_mask"].float(),
                    part_out["part_p4_gev"].float(),
                )
            fmpe_out = self.taushell_fmpe(event_feat, e_vis_gev, m_vis_gev, p_vis_p4_gev=p_vis_p4_gev)
            fmpe_post_stats = fmpe_out["fmpe_post_stats"]
            head_feat = torch.cat([event_feat, fmpe_post_stats.to(trunk_dtype)], dim=-1)
        else:
            head_feat = event_feat

        # 9. Stage V: Observable-FiLM x TaskPLE (or CleanMoE54St) Main Heads (NO sally_head!)
        head_out = self.heads(
            head_feat,
            cal_out["st_h"],
            o_route,
            v_anchor_mm,
            has_si_obs,
            topo_out["fastmtt_v2_feat"],
            vtx_dict=si_out,
            fmpe_post_stats=fmpe_post_stats,
        )

        # Derive 5D silicon micro-topology teacher target for FullPix -> ScintOnly LUPI distillation
        trk_m_f = si_out["trk_mask"].float()
        n_trk_valid = trk_m_f.sum(dim=1)
        ip_sig_f = si_out.get("trk_ip_sig", torch.zeros_like(trk_m_f)).float()
        p2x_f = si_out.get("trk_is_2xmip_prob", torch.zeros_like(trk_m_f)).float()
        vtx_fs_f = si_out["vtx_flight_sig"].float()
        has_si_f = has_si_obs.float()
        si_micro_target_5d = torch.stack(
            [
                torch.log1p(n_trk_valid) / 4.0,
                ((ip_sig_f * trk_m_f).sum(dim=1) / n_trk_valid.clamp_min(1.0)).clamp(0.0, 20.0) / 10.0,
                (ip_sig_f * trk_m_f).amax(dim=1).clamp(0.0, 30.0) / 15.0,
                vtx_fs_f.amax(dim=1).clamp(0.0, 30.0) / 15.0,
                ((p2x_f * trk_m_f).sum(dim=1) / n_trk_valid.clamp_min(1.0)).clamp(0.0, 1.0),
            ],
            dim=-1,
        ) * has_si_f.unsqueeze(-1)

        # Assemble canonical Gen6Output dictionary (preserving ALL auxiliary encoder/fusion tensors for losses!)
        out: dict[str, torch.Tensor] = {
            # Stage V immutable main heads
            "logits7": head_out["logits7"],
            "probs4": head_out["probs4"],
            "s_tau": head_out["s_tau"],
            "s_np": head_out["s_tau"],  # Stage-1 default; overridden by SpectralTailHydraLoRAWrapper in Phase-2
            "proc5_logits": head_out["proc5_logits"],
            "charm_logit": head_out["charm_logit"],
            "v_pv_mm": head_out["v_pv_mm"],
            "scale_pv_mm": head_out["scale_pv_mm"],
            "v_sv_mm": head_out["v_sv_mm"],
            "sv_logit": head_out["sv_logit"],
            "kink_pred": head_out["kink_pred"],
            "energy_pred": head_out["energy_pred"],
            "sig44_logits": head_out["sophon44_logits"],
            "z_event_trunk": head_out["z_event_trunk"],
            "h_cls": head_out["h_cls"],
            "fmpe_cond_in": event_feat,
            # Engine 0 silicon outputs (safe defaults for centroid_only control)
            "w_phys": si_out.get("w_phys", torch.empty((0,), dtype=torch.float32, device=dev)),
            "clean_cl_mask": si_out.get("clean_cl_mask", torch.empty((0,), dtype=torch.bool, device=dev)),
            "srd_plane_logits": si_out.get("srd_plane_logits", torch.empty((0,), dtype=torch.float32, device=dev)),
            "subhit_xyz_mm": si_out.get("subhit_xyz_mm", torch.empty((0, 3), dtype=torch.float64, device=dev)),
            "subhit_cov_xy_mm2": si_out.get("subhit_cov_xy_mm2", torch.empty((0, 2, 2), dtype=torch.float64, device=dev)),
            "foveal_tokens": fov_tok,
            "vtx_xyz_mm": si_out["vtx_xyz_mm"],
            "vtx_cov_mm2": si_out["vtx_cov_mm2"],
            "vtx_flight_sig": si_out["vtx_flight_sig"],
            "sv_slots_mm": si_out["sv_slots_mm"],
            "kink_slots_feat": si_out["kink_slots_feat"],
            "ipt_spec_stitched_feat": si_out["ipt_spec_stitched_feat"],
            "cl_kink_surprise": si_out.get("cl_kink_surprise", torch.empty((0, 6), dtype=torch.float32, device=dev)),
            "trk_feat": si_out["trk_feat"],
            "trk_mask": si_out["trk_mask"],
            "trk_ip_um": si_out.get("trk_ip_um", torch.zeros_like(trk_m_f)),
            "trk_ip_sig": ip_sig_f,
            "trk_cov_xy_mm2": si_out.get("trk_cov_xy_mm2", torch.full((bsz, trk_m_f.shape[1], 2), 1e-4, dtype=torch.float32, device=dev)),
            "trk_is_2xmip_prob": p2x_f,
            "si_micro_target_5d": si_micro_target_5d,
            # Calorimeter & cross-modal UOT/LUPI outputs
            "e_hat_grid": cal_out["e_hat_grid"],
            "st_h": cal_out["st_h"],
            "cal_pt_tot_gev": cal_out["cal_pt_tot_gev"],
            "cal_cov_pt_gev2": cal_out["cal_cov_pt_gev2"],
            "cal_distilled_micro_feat": cal_out["cal_distilled_micro_feat"],
            "part_feat": part_out["part_feat"],
            "part_p4_gev": part_out["part_p4_gev"],
            "part_xyz_mm": part_out["part_xyz_mm"],
            "part_dir": part_out["part_dir"],
            "part_charge": part_out["part_charge"],
            "part_mask": part_out["part_mask"],
            "part_pid_logits": part_out["part_pid_logits"],
            "uot_incidence": part_out["uot_incidence"],
            "cal_neutral_frac": part_out["cal_neutral_frac"],
            "conv_pi0_score": part_out["conv_pi0_score"],
            "trk_e_over_p": part_out["trk_e_over_p"],
            "z_joint_shared": part_out["z_joint_shared"],
            "pid_orth_loss": part_out["pid_orth_loss"],
            "surprise_vec": surprise_vec,
            # Stage IV decay graph & anti-drowning readout
            "true_lcag_logits": topo_out["true_lcag_logits"],
            "topograph_assign": topo_out["topograph_assign"],
            "fastmtt_v2_feat": topo_out["fastmtt_v2_feat"],
            "nomad_cos_philH": topo_out["nomad_cos_philH"],
            "z_iso": topo_out["z_iso"],
            "z_bulk": topo_out["z_bulk"],
            "z_kin": topo_out["z_kin"],
            "orth_penalty": topo_out["orth_penalty"],
            "ultrametric_penalty": topo_out["ultrametric_penalty"],
            "o_route": o_route,
        }
        # Forward optional auxiliary encoder & fusion PID subspace tensors needed by Phase-0C / Phase-1 losses
        for k_opt in (
            "mdn_weights",
            "mdn_offsets_mm",
            "mdn_cov_mm2",
            "mult_logits",
            "triplet_state_logits",
            "trk_cov_0",
            "subhit_is_2xmip_prob",
            "hit_to_trk_sigmoid",
            "batch_sub_ptr",
            "cl_origin_logits",
            "cl_trk_emb",
            "f30_si_logits7",
        ):
            if k_opt in si_out:
                out[k_opt] = si_out[k_opt]
        for k_opt in ("e_floor_grid", "st_valid", "cal_e_tot_gev", "cal_logits7", "e_hat_sum_mev", "cal_kin_vec_pred"):
            if k_opt in cal_out:
                out[k_opt] = cal_out[k_opt]
        for k_opt in ("router_z_loss", "moe_gate_mean", "moe_weights"):
            if k_opt in head_out:
                out[k_opt] = head_out[k_opt]
        for k_opt in ("z_si_s", "z_si_u", "z_cal_s", "z_cal_u", "z_spec_s", "z_spec_u"):
            if k_opt in part_out:
                out[k_opt] = part_out[k_opt]
            elif k_opt in si_out:
                out[k_opt] = si_out[k_opt]
            elif k_opt in cal_out:
                out[k_opt] = cal_out[k_opt]
            elif k_opt in spec_out:
                out[k_opt] = spec_out[k_opt]
        if surp_out:
            out["mode_gate_probs"] = surp_out["mode_gate_probs"]
            out["varpred_all_per_evt"] = surp_out["varpred_all_per_evt"]
            out["varpred_null_per_evt"] = surp_out["varpred_null_per_evt"]
        if fmpe_out:
            out["fmpe_post_stats"] = fmpe_out["fmpe_post_stats"]
            out["e_nu_posterior_q16_q50_q84_gev"] = fmpe_out["e_nu_posterior_q16_q50_q84_gev"]
        return out

    def forward_lupi_student(self, batch: Gen6ObservableBatch | Mapping[str, Any]) -> dict[str, torch.Tensor]:
        """Run LUPI ScintOnly student pass with ALL silicon tensors physically stripped (0.0 Si leak)."""
        assert_pure_observable_batch(batch)
        stripped = strip_silicon_observables(batch)
        return self.forward(stripped)
