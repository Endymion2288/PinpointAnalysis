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
from analysis.flavour.gen6.data_pipeline import (
    compute_gen7_anchor_and_routing,
    scatter_bar_csr_to_dense_3d,
)
from analysis.flavour.gen6.encoders.calorimeter import MaskedStereoCalEncoder
from analysis.flavour.gen6.encoders.calorimeter_gen7 import Gen7CalorimeterEncoder
from analysis.flavour.gen6.encoders.silicon import CleanDualSiEncoder
from analysis.flavour.gen6.encoders.silicon_fullpix import PinpointFullPixFrontend
from analysis.flavour.gen6.encoders.silicon_gen7 import (
    FastExitIPTIntermEncoder,
    Gen7VertexSiFrontend,
    cmos_physics_pregate_active_si,
    compute_cmos_physics_keep_mask,
)
from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder
from analysis.flavour.gen6.fusion.gen7_fusion import (
    Gen7CrossModalFlexFusion,
    Gen7TopoDecayReasoner,
)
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

        # Gen7 opt-in feature flags (all False/legacy by default -> 100% bit-exact legacy state_dict!)
        self._is_g7_cal = str(getattr(c, "gen7_cal_mode", "legacy_1d_sub")) == "sparse_2d_bar_desat_g7"
        self._is_g7_spec = str(getattr(c, "gen7_spec_mode", "legacy_32")) == "stratified_96_multitrk"
        self._is_g7_si = str(getattr(c, "gen7_si_mode", "legacy")) == "split_path_g7"
        self._is_g7_fusion = str(getattr(c, "gen7_fusion_mode", "legacy")) in (
            "static_mipart_32",
            "flash_lgatr_32",
        )
        self._has_g7_ctx = self._is_g7_si or self._is_g7_spec or self._is_g7_cal

        # Gen7.4 opt-in physics & architecture flags (all False by default -> bit-exact Gen7.3 parity!)
        self._g74_head10_rnla = bool(getattr(c, "gen74_head10_rnla", False))
        self._g74_elliptical_anchor = bool(getattr(c, "gen74_elliptical_anchor", False))
        self._g74_hgpflow_mu_iso = bool(getattr(c, "gen74_hgpflow_mu_iso", False))
        self._g74_uncollapse_si_slots = bool(getattr(c, "gen74_uncollapse_si_slots", False))
        self._g74_si_muon_d0_preshower = bool(getattr(c, "gen74_si_muon_d0_preshower", False))
        # Gen7.4.1 orthogonal clean physics & calibration flags
        self._g741_siclean = bool(getattr(c, "gen741_siclean", False))
        self._g741_calib_inbore = bool(getattr(c, "gen741_calib_inbore", False))
        self._g741_scint3d = bool(getattr(c, "gen741_scint3d", False))
        # Gen7.5 orthogonal physics & hardware-universal flags
        self._g75_lgatr_mv_rmsnorm = bool(getattr(c, "gen75_lgatr_mv_rmsnorm", False))
        self._g75_cmos_gate_irls_ndive = bool(getattr(c, "gen75_cmos_gate_irls_ndive", False))
        self._use_aniso_anchor = bool(self._g74_elliptical_anchor or self._g741_siclean or self._g741_scint3d)
        self._use_si_muon_d0_preshower = bool(self._g74_si_muon_d0_preshower or self._g741_siclean)
        self._use_signed_ip_asym = bool(self._g74_uncollapse_si_slots or self._g741_siclean)

        # ------------------------------------------------------------------
        # Stage I-Cal: All-54-Station Calorimeter Encoder (Legacy or Gen7 Module D)
        # ------------------------------------------------------------------
        if self._is_g7_cal:
            self.cal_encoder: nn.Module = Gen7CalorimeterEncoder(
                d_cal=d_cal,
                n_layers=eng0_depth,
                n_cal_subclusters=int(c.n_cal_subclusters),
                dropout=float(c.dropout),
                gen74_elliptical_anchor=self._g74_elliptical_anchor,
                gen74_hgpflow_mu_iso=self._g74_hgpflow_mu_iso,
                gen741_scint3d=self._g741_scint3d,
            )
        else:
            self.cal_encoder = MaskedStereoCalEncoder(
                d_cal=d_cal,
                n_layers=eng0_depth,
                n_cal_subclusters=int(c.n_cal_subclusters),
                cal_backbone=c.cal_backbone,
                dropout=float(c.dropout),
            )

        # ------------------------------------------------------------------
        # Stage I-Spec: Clean Smeared Spectrometer Encoder (Legacy 32 or Gen7 Module C 96-slot)
        # ------------------------------------------------------------------
        self.spec_encoder = CleanSmearedSpectrometerEncoder(
            d_out=d_cal,
            n_spec_slots=int(c.n_spec_slots),
            d_hidden=max(96, d_cal // 2),
            n_heads=4,
            dropout=float(c.dropout),
            gen7_spec_mode=str(getattr(c, "gen7_spec_mode", "legacy_32")),  # type: ignore[arg-type]
            gen741_calib_inbore=self._g741_calib_inbore,
            gen741_scint3d=self._g741_scint3d,
        )

        # ------------------------------------------------------------------
        # Stage I-Si & Stage II: Gen7 Split-Path OR Legacy FullPix / Centroid Control
        # ------------------------------------------------------------------
        if self._is_g7_si:
            self.use_fullpix_si = True
            self.si_exit_encoder: FastExitIPTIntermEncoder | None = FastExitIPTIntermEncoder(
                d_si=d_si,
                n_ipt_out=4,
                cmos_pregate=self._g75_cmos_gate_irls_ndive,
            )
            self.si_encoder: nn.Module = Gen7VertexSiFrontend.from_config(c)
        else:
            self.use_fullpix_si = c.fullpix_encoder_mode == "foveapix_splitnet"
            self.si_exit_encoder = None
            if self.use_fullpix_si:
                self.si_encoder = PinpointFullPixFrontend.from_config(c)
            else:
                self.si_encoder = CleanDualSiEncoder.from_config(c)

        # ------------------------------------------------------------------
        # Stage III: Particle-Level Cross-Modal Association (Gen7 FlexFusion or Legacy Engine I)
        # ------------------------------------------------------------------
        if self._is_g7_fusion:
            self.fusion: nn.Module = Gen7CrossModalFlexFusion(
                d_si=d_si,
                d_cal=d_cal,
                d_spec=d_cal,
                d_fuse=d_fuse,
                n_particle_slots=int(c.n_particle_slots),
                n_layers=assoc_depth,
                n_heads=n_heads_fuse,
                dropout=float(c.dropout),
                gen74_hgpflow_mu_iso=self._g74_hgpflow_mu_iso,
                gen74_uncollapse_si_slots=self._g74_uncollapse_si_slots,
                gen741_siclean=self._g741_siclean,
            )
        elif c.fusion_mode == "mcs_hgpf_uot":
            self.fusion = SplitMCSHGPFUOT(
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
        # Stage IV: Gen7 Static-Bias MIParT / Flash-L-GATr OR Legacy TopoDecayReasoner
        # ------------------------------------------------------------------
        if self._is_g7_fusion:
            self.topodecay: nn.Module = Gen7TopoDecayReasoner(
                d_fuse=d_fuse,
                n_layers=topo_depth,
                n_heads=n_heads_fuse,
                gen7_fusion_mode=str(c.gen7_fusion_mode),  # type: ignore[arg-type]
                compute_lcag_logits=bool(getattr(c, "compute_lcag_logits", False)),
                dropout=float(c.dropout),
                gen74_uncollapse_si_slots=self._g74_uncollapse_si_slots,
                gen741_siclean=self._g741_siclean,
                gen75_lgatr_mv_rmsnorm=self._g75_lgatr_mv_rmsnorm,
            )
        else:
            self.topodecay = TopoDecayReasoner(
                d_fuse=d_fuse,
                edge_dim=64,
                n_layers=topo_depth,
                n_heads=n_heads_fuse,
                decay_equiv=c.decay_equiv,
                decay_mode=c.decay_mode,
                compute_lcag_logits=bool(getattr(c, "compute_lcag_logits", True)),
                dropout=float(c.dropout),
            )
        # Hoisted constants (zero per-forward H2D alloc; persistent=False -> 100% identical state_dict)
        self.register_buffer("_eye3_fp64", torch.eye(3, dtype=torch.float64), persistent=False)
        self.register_buffer("_default_v_anchor", torch.tensor([[0.0, 0.0, -2400.0]], dtype=torch.float32), persistent=False)

        # Gen7.4 HGPflow InBore isolated-MIP punch-through gate (sits immediately after Step 3 si_exit_encoder)
        if self._g74_hgpflow_mu_iso:
            mu_iso_in_dim = 10 + d_cal + d_cal + d_si
            self.hgpflow_mu_iso_head: nn.Module | None = nn.Sequential(
                RMSNorm(mu_iso_in_dim),
                nn.Linear(mu_iso_in_dim, 128),
                nn.SiLU(),
                nn.Linear(128, 1),
            )
        else:
            self.hgpflow_mu_iso_head = None

        # Gen7.4.1 G741-B output-only InBore isolated-MIP auxiliary head (ZERO silicon input, NEVER re-injected!)
        if self._g741_calib_inbore:
            mu_iso_aux_in_dim = 10 + d_cal + d_cal
            self.mu_iso_aux_head: nn.Module | None = nn.Sequential(
                RMSNorm(mu_iso_aux_in_dim),
                nn.Linear(mu_iso_aux_in_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 1),
            )
        else:
            self.mu_iso_aux_head = None

        # Compact global observable + foveal + IPT-Spec + kink context projector
        ctx_in_dim = (23 + 8 + 32 + 30 + 5 + 8 + 14 + 3) if self._has_g7_ctx else (23 + 8 + 32 + 30 + 5)
        if self._g74_hgpflow_mu_iso:
            ctx_in_dim += 1
        if self._use_si_muon_d0_preshower:
            ctx_in_dim += 18
        if self._g741_calib_inbore:
            ctx_in_dim += 10
        if self._g741_scint3d:
            ctx_in_dim += 12
        self.global_ctx_proj = nn.Sequential(
            RMSNorm(ctx_in_dim),
            nn.Linear(ctx_in_dim, 128),
            nn.SiLU(),
            nn.Linear(128, 128),
            RMSNorm(128),
        )
        self.foveal_pool_proj = nn.Sequential(
            RMSNorm(d_si),
            nn.Linear(d_si, 128),
            nn.SiLU(),
        )
        if self._is_g7_si:
            self.exit_si_proj: nn.Module | None = nn.Sequential(
                RMSNorm(d_si),
                nn.Linear(d_si, 128),
                nn.SiLU(),
            )
        else:
            self.exit_si_proj = None

        # Gen7.3: Per-branch RMSNorm + learnable LayerScale (0.50) before heads.in_proj so no single
        # modality can drown z_fov / z_exit_ctx / z_ctx / z_iso while preserving strong vertex gradients!
        self._is_g7_any: bool = self._is_g7_fusion or self._is_g7_si or self._is_g7_cal or self._is_g7_spec
        if self._is_g7_any:
            _br_dims = [d_fuse, d_fuse, d_fuse, 128, 128, 128, 8, 8] + ([128] if self._is_g7_si else [])
            self.g7_ev_branch_norms: nn.ModuleList | None = nn.ModuleList([RMSNorm(bd) for bd in _br_dims])
            self.g7_ev_branch_scales: nn.ParameterList | None = nn.ParameterList(
                [nn.Parameter(torch.full((bd,), 0.50)) for bd in _br_dims]
            )
        else:
            self.g7_ev_branch_norms = None
            self.g7_ev_branch_scales = None

        # Optional Beyond-2: 5D TauShell-FMPE inverse kinematics posterior head
        fmpe_cond_dim = 3 * d_fuse + 128 + 128 + 128 + 8 + 8 + (128 if self._is_g7_si else 0)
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
                gen7_head_invcov_sv_scale=bool(getattr(c, "gen7_head_invcov_sv_scale", False)),
                gen74_head10_rnla=self._g74_head10_rnla,
                gen74_elliptical_anchor=self._g74_elliptical_anchor,
                use_aniso_anchor=self._use_aniso_anchor,
            )
        else:
            self.heads = CleanMoE54StHeads(
                in_dim=head_in_dim,
                d_fuse=d_fuse,
                d_cal=d_cal,
                o_dim=8,
                dropout=float(c.dropout),
                min_scale_mm=float(c.ndive_sigma_reg_min_mm),
                gen7_head_invcov_sv_scale=bool(getattr(c, "gen7_head_invcov_sv_scale", False)),
                gen74_head10_rnla=self._g74_head10_rnla,
                gen74_elliptical_anchor=self._g74_elliptical_anchor,
                use_aniso_anchor=self._use_aniso_anchor,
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
        # In Gen7 split-path Si mode, unify geometric tensor dtypes to float32 matching Gen7VertexSiFrontend
        # so N_act==0 never triggers float64<->float32 Dynamo recompilations in downstream compiled modules!
        geom_dt = torch.float32 if self._is_g7_si else torch.float64
        vtx_cov = (
            torch.eye(3, dtype=torch.float32, device=dev).view(1, 1, 3, 3).expand(bsz, n_v, 3, 3).clone()
            if self._is_g7_si
            else self._eye3_fp64.view(1, 1, 3, 3).expand(bsz, n_v, 3, 3).clone()
        )
        empty_si: dict[str, torch.Tensor] = {
            "w_phys": torch.empty((0,), dtype=torch.float32, device=dev),
            "clean_cl_mask": torch.empty((0,), dtype=torch.bool, device=dev),
            "srd_plane_logits": torch.empty((0,), dtype=torch.float32, device=dev),
            "subhit_xyz_mm": torch.empty((0, 3), dtype=geom_dt, device=dev),
            "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=geom_dt, device=dev),
            "foveal_tokens": torch.zeros((bsz, 4, d_si), dtype=dtype, device=dev),
            "cl_kink_surprise": torch.empty((0, 6), dtype=torch.float32, device=dev),
            "trk_feat": torch.zeros((bsz, n_t, d_si), dtype=(torch.float32 if self._is_g7_si else dtype), device=dev),
            "trk_state_0": torch.zeros((bsz, n_t, 5), dtype=geom_dt, device=dev),
            "trk_logE_post": torch.zeros((bsz, n_t, 2), dtype=geom_dt, device=dev),
            "trk_mask": torch.zeros((bsz, n_t), dtype=torch.bool, device=dev),
            "vtx_xyz_mm": torch.zeros((bsz, n_v, 3), dtype=geom_dt, device=dev),
            "vtx_cov_mm2": vtx_cov,
            "vtx_flight_sig": torch.zeros((bsz, n_v), dtype=torch.float32, device=dev),
            "sv_slots_mm": torch.zeros((bsz, 5, 3), dtype=geom_dt, device=dev),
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
        if self._use_signed_ip_asym:
            empty_si["w_phys_logits"] = torch.empty((0,), dtype=torch.float32, device=dev)
            empty_si["trk_origin_logits"] = torch.zeros((bsz, n_t, 5), dtype=torch.float32, device=dev)
            empty_si["trk_is_mu_logit"] = torch.zeros((bsz, n_t), dtype=torch.float32, device=dev)
            empty_si["trk_signed_ip_sig"] = torch.zeros((bsz, n_t), dtype=torch.float32, device=dev)
            if self._g74_uncollapse_si_slots:
                empty_si["trk_gn2_probs"] = torch.zeros((bsz, n_t, 6), dtype=torch.float32, device=dev)
        if self._use_si_muon_d0_preshower:
            empty_si["si_muon_d0_feat"] = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
            empty_si["si_preshower_feat"] = torch.zeros((bsz, 10), dtype=torch.float32, device=dev)
        return empty_si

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
                "w_phys_logits",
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
                "trk_mask_logits",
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
            "w_phys_logits",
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
            "trk_mask_logits",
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

    def _compact_active_si_subbatch(
        self,
        batch: Mapping[str, torch.Tensor],
        has_si_obs: torch.Tensor,
        v_anchor_mm: torch.Tensor,
        bsz: int,
        dev: torch.device,
        *,
        allow_precompact: bool = True,
    ) -> tuple[
        dict[str, Any] | None,
        torch.Tensor,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
    ]:
        """Compact an uncompacted (`len(batch_cl_ptr) == B + 1`) batch down to ONLY the `N_act`
        events where `has_si_obs == True` (exact 0.0 diff on every per-event silicon output!).

        Returns 5-tuple `(si_batch_or_None, act_idx, keep_cl_mask, new_cl_ptr, cl_keep_idx)`:
          - When `N_act == 0`: `si_batch` is `None` (caller skips `si_encoder` with 0 FLOPs!).
          - When `N_act == bsz`: returns `(dict(batch), act_idx, None, None, None)` with `len(act_idx) == bsz`.
          - When `0 < N_act < bsz`: slices CSR clusters & `raw_subpix_rcq` cleanly (uint16-safe!) and
            explicitly returns the exact `cl_keep_idx` used (NEVER leaking stale `vtx_si_cl_idx`!).
        """
        has_si_b = has_si_obs.to(device=dev, dtype=torch.bool)
        n_cl_tot = int(batch["cl_plane"].shape[0])

        # Zero-sync fast path: consume CPU-precomputed pure-observable gather indices (0 cudaStreamSynchronize!)
        _pre_keys = ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr")
        _pre_raw_ok = True
        if "raw_subpix_rcq" in batch and isinstance(batch["raw_subpix_rcq"], torch.Tensor):
            _n_sp_pre = int(batch["raw_subpix_rcq"].shape[0])
            if _n_sp_pre > 0:
                _pre_raw_ok = (
                    "vtx_si_sp_idx" in batch
                    and "vtx_si_ev_raw_ptr" in batch
                    and int(batch["vtx_si_sp_idx"].shape[0]) <= _n_sp_pre
                    and ("ev_raw_ptr" not in batch or int(batch["ev_raw_ptr"].shape[0]) == bsz + 1)
                )
        if (
            allow_precompact
            and self._is_g7_si
            and all(k in batch for k in _pre_keys)
            and int(batch["vtx_si_cl_mask"].shape[0]) == n_cl_tot
            and int(batch["vtx_si_cl_ptr"].shape[0]) == int(batch["vtx_si_act_idx"].shape[0]) + 1
            and int(batch["vtx_si_ev_raw_ptr"].shape[0]) == int(batch["vtx_si_act_idx"].shape[0]) + 1
            and _pre_raw_ok
        ):
            act_idx = batch["vtx_si_act_idx"].to(device=dev, dtype=torch.int64)
            n_act = int(act_idx.shape[0])
            keep_cl = batch["vtx_si_cl_mask"].to(device=dev, dtype=torch.bool)
            new_cl_ptr = batch["vtx_si_cl_ptr"].to(device=dev, dtype=torch.int64)
            cl_idx = batch["vtx_si_cl_idx"].to(device=dev, dtype=torch.int64)
            if n_act == 0:
                return None, act_idx, keep_cl, new_cl_ptr, cl_idx
            if n_act == bsz:
                return dict(batch), act_idx, None, None, None
            cl_plane = batch["cl_plane"].index_select(0, cl_idx)
            cl_col_raw = batch["cl_peak_col"]
            cl_row_raw = batch["cl_peak_row"]
            cl_col = (
                cl_col_raw.contiguous().view(torch.int16).index_select(0, cl_idx).view(torch.uint16)
                if cl_col_raw.dtype == torch.uint16
                else cl_col_raw.index_select(0, cl_idx)
            )
            cl_row = (
                cl_row_raw.contiguous().view(torch.int16).index_select(0, cl_idx).view(torch.uint16)
                if cl_row_raw.dtype == torch.uint16
                else cl_row_raw.index_select(0, cl_idx)
            )
            cl_morph = batch["cl_morph_feat"].index_select(0, cl_idx)
            si_batch: dict[str, Any] = dict(batch)
            si_batch["cl_plane"] = cl_plane
            si_batch["cl_peak_col"] = cl_col
            si_batch["cl_peak_row"] = cl_row
            si_batch["cl_morph_feat"] = cl_morph
            si_batch["batch_cl_ptr"] = new_cl_ptr
            si_batch["active_si_idx"] = act_idx
            si_batch["v_anchor_mm"] = v_anchor_mm.index_select(0, act_idx)
            if (
                "sim_diffusion_um" in batch
                and isinstance(batch["sim_diffusion_um"], torch.Tensor)
                and int(batch["sim_diffusion_um"].shape[0]) == bsz
            ):
                si_batch["sim_diffusion_um"] = batch["sim_diffusion_um"].index_select(0, act_idx)
            if "raw_subpix_rcq" in batch and isinstance(batch["raw_subpix_rcq"], torch.Tensor):
                raw_sp = batch["raw_subpix_rcq"]
                if int(raw_sp.shape[0]) > 0:
                    sp_idx = batch["vtx_si_sp_idx"].to(device=dev, dtype=torch.int64)
                    si_batch["raw_subpix_rcq"] = raw_sp.index_select(0, sp_idx)
                else:
                    si_batch["raw_subpix_rcq"] = raw_sp
                si_batch["ev_raw_ptr"] = batch["vtx_si_ev_raw_ptr"].to(device=dev, dtype=torch.int64)
            si_batch.pop("cl_raw_ptr", None)
            return si_batch, act_idx, keep_cl, new_cl_ptr, cl_idx

        act_idx = torch.nonzero(has_si_b, as_tuple=False).squeeze(-1)
        n_act = int(act_idx.shape[0])
        if n_act == 0:
            return (
                None,
                act_idx,
                torch.zeros((n_cl_tot,), dtype=torch.bool, device=dev),
                torch.zeros((1,), dtype=torch.int64, device=dev),
                torch.empty((0,), dtype=torch.int64, device=dev),
            )
        if n_act == bsz:
            si_full_fb: dict[str, Any] = dict(batch)
            for _pk in _pre_keys:
                si_full_fb.pop(_pk, None)
            return si_full_fb, act_idx, None, None, None

        cl_ptr = batch["batch_cl_ptr"].to(device=dev, dtype=torch.int64)
        counts_cl = (cl_ptr[1:] - cl_ptr[:-1]).clamp_min(0)
        cl_ev = torch.repeat_interleave(
            torch.arange(bsz, device=dev, dtype=torch.int64), counts_cl, output_size=n_cl_tot
        )
        keep_cl = has_si_b[cl_ev]
        # Collapse 4 separate boolean-mask syncs into ONE nonzero + 4 zero-sync index_select calls!
        cl_keep_idx = torch.nonzero(keep_cl, as_tuple=False).squeeze(-1)

        cl_plane = batch["cl_plane"].index_select(0, cl_keep_idx)
        cl_col_raw = batch["cl_peak_col"]
        cl_row_raw = batch["cl_peak_row"]
        # PyTorch 2.7 uint16 indexing guard via contiguous zero-copy int16 view
        cl_col = (
            cl_col_raw.contiguous().view(torch.int16).index_select(0, cl_keep_idx).view(torch.uint16)
            if cl_col_raw.dtype == torch.uint16
            else cl_col_raw.index_select(0, cl_keep_idx)
        )
        cl_row = (
            cl_row_raw.contiguous().view(torch.int16).index_select(0, cl_keep_idx).view(torch.uint16)
            if cl_row_raw.dtype == torch.uint16
            else cl_row_raw.index_select(0, cl_keep_idx)
        )
        cl_morph = batch["cl_morph_feat"].index_select(0, cl_keep_idx)

        act_counts_cl = counts_cl.index_select(0, act_idx)
        new_cl_ptr = torch.zeros((n_act + 1,), dtype=torch.int64, device=dev)
        torch.cumsum(act_counts_cl, dim=0, out=new_cl_ptr[1:])

        si_batch: dict[str, Any] = dict(batch)
        for _pk in _pre_keys:
            si_batch.pop(_pk, None)
        si_batch["cl_plane"] = cl_plane
        si_batch["cl_peak_col"] = cl_col
        si_batch["cl_peak_row"] = cl_row
        si_batch["cl_morph_feat"] = cl_morph
        si_batch["batch_cl_ptr"] = new_cl_ptr
        si_batch["active_si_idx"] = act_idx
        si_batch["v_anchor_mm"] = v_anchor_mm.index_select(0, act_idx)
        if (
            "sim_diffusion_um" in batch
            and isinstance(batch["sim_diffusion_um"], torch.Tensor)
            and int(batch["sim_diffusion_um"].shape[0]) == bsz
        ):
            si_batch["sim_diffusion_um"] = batch["sim_diffusion_um"].index_select(0, act_idx)

        # Compact raw_subpix_rcq & ev_raw_ptr in lockstep with kept clusters
        if "raw_subpix_rcq" in batch and isinstance(batch["raw_subpix_rcq"], torch.Tensor):
            raw_sp = batch["raw_subpix_rcq"]
            n_sp_tot = int(raw_sp.shape[0])
            used_ev_ptr = False
            ev_raw_in = batch.get("ev_raw_ptr")
            if (
                n_sp_tot > 0
                and isinstance(ev_raw_in, torch.Tensor)
                and ev_raw_in.ndim == 1
                and int(ev_raw_in.shape[0]) == bsz + 1
            ):
                ev_sp_ptr_src = ev_raw_in.to(dtype=torch.int64)
                # Guard against zero-filled placeholder, mismatched end, or non-monotone / int64-wraparound
                # ev_raw_ptr in a single boolean check (0 GPU syncs on CPU; 1 scalar sync instead of 3 on GPU).
                valid_ev_ptr = bool(
                    (
                        (ev_sp_ptr_src[0] == 0)
                        & (ev_sp_ptr_src[-1] == n_sp_tot)
                        & (ev_sp_ptr_src[1:] >= ev_sp_ptr_src[:-1]).all()
                    ).item()
                )
                if valid_ev_ptr:
                    sp_diffs = (ev_sp_ptr_src[1:] - ev_sp_ptr_src[:-1]).to(device=dev)
                    sp_ev = torch.repeat_interleave(
                        torch.arange(bsz, device=dev, dtype=torch.int64), sp_diffs, output_size=n_sp_tot
                    )
                    keep_sp = has_si_b[sp_ev]
                    si_batch["raw_subpix_rcq"] = raw_sp[keep_sp]
                    act_sp_counts = sp_diffs.index_select(0, act_idx)
                    new_ev_raw_ptr = torch.zeros((n_act + 1,), dtype=torch.int64, device=dev)
                    torch.cumsum(act_sp_counts, dim=0, out=new_ev_raw_ptr[1:])
                    si_batch["ev_raw_ptr"] = new_ev_raw_ptr
                    used_ev_ptr = True
            if n_sp_tot > 0 and not used_ev_ptr:
                from analysis.flavour.gen6.data_pipeline import derive_cl_raw_ptr

                cl_rp = derive_cl_raw_ptr(batch["cl_morph_feat"])
                sp_c = (cl_rp[1:] - cl_rp[:-1]).clamp_min(0)
                sp_cl = torch.repeat_interleave(
                    torch.arange(n_cl_tot, device=dev, dtype=torch.int64), sp_c
                )
                # Guard against >31-px clusters clamped in 5-bit cl_morph_feat[:, 7]
                n_sp_eff = min(int(sp_cl.shape[0]), n_sp_tot)
                keep_sp = keep_cl[sp_cl[:n_sp_eff]]
                si_batch["raw_subpix_rcq"] = raw_sp[:n_sp_eff][keep_sp]
                si_batch.pop("ev_raw_ptr", None)
            elif n_sp_tot == 0:
                si_batch["raw_subpix_rcq"] = raw_sp
                si_batch["ev_raw_ptr"] = torch.zeros((n_act + 1,), dtype=torch.int64, device=dev)
        si_batch.pop("cl_raw_ptr", None)
        return si_batch, act_idx, keep_cl, new_cl_ptr, cl_keep_idx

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
        *,
        allow_precompact: bool = True,
        skip_cmos_pregate: bool = False,
    ) -> dict[str, torch.Tensor]:
        if "cl_plane" not in batch or int(batch["cl_plane"].shape[0]) == 0 or "batch_cl_ptr" not in batch:
            return self._empty_si_out(bsz, dev, dtype)

        batch_cl_ptr = batch["batch_cl_ptr"]
        n_ptr_ev = int(batch_cl_ptr.shape[0]) - 1
        # Pure Python int shape check (zero GPU sync): empty pointer -> immediate empty Si out!
        if n_ptr_ev <= 0:
            return self._empty_si_out(bsz, dev, dtype)

        if n_ptr_ev == bsz:
            # True Active-Si Compaction: ALWAYS active in eval AND in Gen7 Path 2 (`split_path_g7`);
            # gated in legacy training by `compact_active_si_train` (default False for bit-exact legacy parity).
            should_compact = (
                self._is_g7_si
                or (not self.training)
                or bool(getattr(self.cfg, "compact_active_si_train", False))
            )
            if should_compact:
                si_batch, act_idx, keep_cl_mask, act_cl_ptr, cl_keep_idx = self._compact_active_si_subbatch(
                    batch, has_si_obs, v_anchor_mm, bsz, dev, allow_precompact=allow_precompact
                )
                n_act = int(act_idx.shape[0])
                if si_batch is None or n_act == 0:
                    empty_out = self._empty_si_out(bsz, dev, dtype)
                    if keep_cl_mask is not None:
                        empty_out["active_si_cl_mask"] = keep_cl_mask
                    if cl_keep_idx is not None:
                        empty_out["active_si_cl_idx"] = cl_keep_idx
                    if act_cl_ptr is not None:
                        empty_out["active_si_cl_ptr"] = act_cl_ptr
                    empty_out["active_si_ev_idx"] = act_idx
                    return empty_out
                if n_act < bsz:
                    if self._g75_cmos_gate_irls_ndive and (not skip_cmos_pregate):
                        si_batch, cmos_local_idx, cmos_cl_ptr = cmos_physics_pregate_active_si(si_batch, n_act, dev)
                        if cl_keep_idx is not None:
                            cl_keep_idx = cl_keep_idx.index_select(0, cmos_local_idx)
                        else:
                            cl_keep_idx = cmos_local_idx
                        if keep_cl_mask is not None:
                            keep_cl_mask = torch.zeros_like(keep_cl_mask)
                            if int(cl_keep_idx.shape[0]) > 0:
                                keep_cl_mask.scatter_(0, cl_keep_idx, True)
                        act_cl_ptr = cmos_cl_ptr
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
                    si_act = self._attach_derived_si_track_attrs(si_act, n_act, dev)
                    scattered = self._scatter_active_si(si_act, act_idx, bsz, dev, dtype)
                    masked = self._mask_si_out_by_has_si(scattered, has_si_obs, bsz, dev, dtype)
                    if keep_cl_mask is not None:
                        masked["active_si_cl_mask"] = keep_cl_mask
                    if cl_keep_idx is not None:
                        masked["active_si_cl_idx"] = cl_keep_idx
                    if act_cl_ptr is not None:
                        masked["active_si_cl_ptr"] = act_cl_ptr
                    masked["active_si_ev_idx"] = act_idx
                    return masked

            si_batch_full: dict[str, Any] = dict(batch)
            si_batch_full["v_anchor_mm"] = v_anchor_mm
            cmos_full_mask: torch.Tensor | None = None
            cmos_full_idx: torch.Tensor | None = None
            cmos_full_ptr: torch.Tensor | None = None
            if self._g75_cmos_gate_irls_ndive and (not skip_cmos_pregate):
                n_cl_orig_full = int(batch["cl_plane"].shape[0])
                si_batch_full, cmos_full_idx, cmos_full_ptr = cmos_physics_pregate_active_si(si_batch_full, bsz, dev)
                cmos_full_mask = torch.zeros((n_cl_orig_full,), dtype=torch.bool, device=dev)
                if int(cmos_full_idx.shape[0]) > 0:
                    cmos_full_mask.scatter_(0, cmos_full_idx, True)
            si_full = self.si_encoder(
                si_batch_full,
                cal_coarse_axis=cal_out["cal_coarse_axis"],
                cal_front_bar_e=cal_out["cal_front_bar_e"],
                spec_out=spec_out,
            )
            si_full = self._attach_derived_si_track_attrs(si_full, bsz, dev)
            masked_full = self._mask_si_out_by_has_si(si_full, has_si_obs, bsz, dev, dtype)
            if cmos_full_mask is not None and cmos_full_idx is not None and cmos_full_ptr is not None:
                masked_full["active_si_cl_mask"] = cmos_full_mask
                masked_full["active_si_cl_idx"] = cmos_full_idx
                masked_full["active_si_cl_ptr"] = cmos_full_ptr
            if self._is_g7_si:
                masked_full["active_si_ev_idx"] = torch.arange(bsz, device=dev, dtype=torch.int64)
            return masked_full

        # Compacted active-Si pointer (`0 < n_ptr_ev < bsz`):
        # Fail fast if `batch_cl_ptr` declares more events than `bsz`, otherwise map
        # compacted entries cleanly to exact `active_si_idx` or ascending `has_si_obs`
        # positions using pure-tensor zero-sync argsort (ZERO `.nonzero()` / `.item()` / `.any()` sync!).
        if n_ptr_ev > bsz:
            raise ValueError(f"Malformed batch_cl_ptr: n_ptr_ev={n_ptr_ev} > bsz={bsz}")
        n_use = n_ptr_ev
        if "active_si_idx" in batch and int(batch["active_si_idx"].shape[0]) == n_ptr_ev:
            act_idx = batch["active_si_idx"].long().to(dev)
        else:
            ar = torch.arange(bsz, dtype=torch.long, device=dev)
            sort_key = (~has_si_obs.to(device=dev, dtype=torch.bool)).long() * bsz + ar
            act_idx = torch.argsort(sort_key)[:n_use]

        # Build compacted silicon sub-batch so `v_anchor_mm` & `sim_diffusion_um` align with `act_idx`!
        si_batch: dict[str, Any] = dict(batch)
        si_batch["v_anchor_mm"] = v_anchor_mm.index_select(0, act_idx)
        if "sim_diffusion_um" in batch and isinstance(batch["sim_diffusion_um"], torch.Tensor) and batch["sim_diffusion_um"].shape[0] == bsz:
            si_batch["sim_diffusion_um"] = batch["sim_diffusion_um"].index_select(0, act_idx)
        cmos_pre_mask: torch.Tensor | None = None
        cmos_pre_idx: torch.Tensor | None = None
        cmos_pre_ptr: torch.Tensor | None = None
        if self._g75_cmos_gate_irls_ndive and (not skip_cmos_pregate):
            n_cl_orig_pre = int(batch["cl_plane"].shape[0])
            si_batch, cmos_pre_idx, cmos_pre_ptr = cmos_physics_pregate_active_si(si_batch, n_use, dev)
            cmos_pre_mask = torch.zeros((n_cl_orig_pre,), dtype=torch.bool, device=dev)
            if int(cmos_pre_idx.shape[0]) > 0:
                cmos_pre_mask.scatter_(0, cmos_pre_idx, True)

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
        masked_pre = self._mask_si_out_by_has_si(scattered, has_si_obs, bsz, dev, dtype)
        if cmos_pre_mask is not None and cmos_pre_idx is not None and cmos_pre_ptr is not None:
            masked_pre["active_si_cl_mask"] = cmos_pre_mask
            masked_pre["active_si_cl_idx"] = cmos_pre_idx
            masked_pre["active_si_cl_ptr"] = cmos_pre_ptr
        if self._is_g7_si:
            masked_pre["active_si_ev_idx"] = act_idx
        return masked_pre

    def forward(
        self,
        batch: Gen6ObservableBatch | Mapping[str, Any],
        *,
        compute_lcag_logits: bool | None = None,
        _precomputed_cal_out: Mapping[str, torch.Tensor] | None = None,
        _precomputed_spec_out: Mapping[str, torch.Tensor] | None = None,
        _precomputed_si_out: Mapping[str, torch.Tensor] | None = None,
        _return_encoder_cache: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Pure-observable end-to-end forward pass (Gate-A == 0.0, single-event i.i.d.)."""
        # Runtime Gate-A hard assertion: reject ANY truth key, rn_log_u7, or pos_idx!
        assert_pure_observable_batch(batch)

        o_route = batch["o_route"].float()
        bsz = int(o_route.shape[0])
        dev = o_route.device

        v_anchor_mm = (
            batch["v_anchor_mm"].float()
            if "v_anchor_mm" in batch
            else self._default_v_anchor.expand(bsz, 3)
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

        # 1. Unpack calorimeter grids & optional on-device Gen7 Module A anchor/routing fallback
        pe_grid_for_spec: torch.Tensor | None = None
        first_real_st_t: torch.Tensor | None = batch.get("first_real_st")
        anchor_aniso_feat: torch.Tensor | None = batch.get("anchor_aniso_feat")
        has_vtx_si_obs: torch.Tensor = (
            batch["has_vtx_si_obs"].bool() if "has_vtx_si_obs" in batch else has_si_obs
        )
        has_downstream_si_obs: torch.Tensor | None = (
            batch["has_downstream_si_obs"].bool() if "has_downstream_si_obs" in batch else None
        )

        # Unpack CSR/dense calorimeter grids when needed for Module A fallback, Gen7 cal, or Gen7 spec
        need_module_a_recompute = bool(getattr(self.cfg, "gen7_anchor_routing", False)) and (
            first_real_st_t is None
            or "has_vtx_si_obs" not in batch
            or has_downstream_si_obs is None
            or (self._g74_elliptical_anchor and anchor_aniso_feat is None)
        )
        need_eager_grid = (
            (_precomputed_cal_out is None)
            or (self._is_g7_spec and _precomputed_spec_out is None)
            or need_module_a_recompute
            or (self._g74_hgpflow_mu_iso and (not self._is_g7_cal))
        )
        pe_grid_u: torch.Tensor | None = None
        time_grid_u: torch.Tensor | None = None
        valid_grid_u: torch.Tensor | None = None
        if need_eager_grid:
            if "scint_pe_grid" in batch:
                pe_grid_u, time_grid_u, valid_grid_u = self._unpack_calorimeter_grids(batch, bsz, dev)
            elif "bar_pe_sat" in batch and "bar_cu_seqlens" in batch:
                enc = batch.get("bar_view_idx_encoding", "linear40")
                if not isinstance(enc, str):
                    enc = "linear40"
                if self._is_g7_cal and "bar_time_ns" in batch:
                    pe_grid_u, time_grid_u, valid_grid_u = scatter_bar_csr_to_grid(
                        batch["bar_pe_sat"],
                        batch["bar_time_ns"],
                        batch["bar_station"],
                        batch["bar_view_idx"],
                        batch["bar_cu_seqlens"],
                        view_idx_encoding=enc,
                    )
                else:
                    from analysis.flavour.gen6.data_pipeline import scatter_bar_csr_to_pe_valid_3d

                    pe_grid_u, valid_grid_u = scatter_bar_csr_to_pe_valid_3d(
                        batch["bar_pe_sat"],
                        batch["bar_station"],
                        batch["bar_view_idx"],
                        batch["bar_cu_seqlens"],
                        view_idx_encoding=enc,  # type: ignore[arg-type]
                    )
                    time_grid_u = None
            else:
                pe_grid_u, time_grid_u, valid_grid_u = self._unpack_calorimeter_grids(batch, bsz, dev)
            pe_grid_for_spec = pe_grid_u

        # Gen7.5 v4 S3: Single-pass CMOS dark/hot-col pre-gate for standard uncompacted batches
        # (n_ptr_fwd == bsz). Runs ONCE before Module A / downstream / Path-1 / Path-2 so ~3M
        # aug25 dark hits are stripped once and adjacent hot-column non-idempotence is avoided.
        need_si_work = (
            need_module_a_recompute
            or (has_downstream_si_obs is None and self._is_g7_si)
            or (_precomputed_si_out is None)
        )
        si_in_batch: Mapping[str, Any] = batch
        cmos_orig_idx: torch.Tensor | None = None
        cmos_full_ptr: torch.Tensor | None = None
        n_cl_orig_fwd = 0
        if (
            self._g75_cmos_gate_irls_ndive
            and need_si_work
            and "cl_plane" in batch
            and "batch_cl_ptr" in batch
            and int(batch["cl_plane"].shape[0]) > 0
            and (int(batch["batch_cl_ptr"].shape[0]) - 1) == bsz
        ):
            n_cl_orig_fwd = int(batch["cl_plane"].shape[0])
            si_clean_b, cmos_orig_idx, cmos_full_ptr = cmos_physics_pregate_active_si(batch, bsz, dev)
            if int(cmos_orig_idx.shape[0]) != n_cl_orig_fwd:
                for _pk in (
                    "vtx_si_act_idx",
                    "vtx_si_cl_idx",
                    "vtx_si_cl_mask",
                    "vtx_si_cl_ptr",
                    "vtx_si_sp_idx",
                    "vtx_si_ev_raw_ptr",
                ):
                    si_clean_b.pop(_pk, None)
            si_in_batch = si_clean_b

        # On-device Module A recompute if gen7_anchor_routing=True and batch did not precompute it
        routing_recomputed = False
        if need_module_a_recompute:
            routing_recomputed = True
            assert pe_grid_u is not None and valid_grid_u is not None
            n_cl_cur = int(si_in_batch["cl_plane"].shape[0]) if "cl_plane" in si_in_batch else 0
            if n_cl_cur > 0 and "batch_cl_ptr" in si_in_batch:
                c_ptr_m = si_in_batch["batch_cl_ptr"].to(device=dev, dtype=torch.int64)
                n_pm = int(c_ptr_m.shape[0]) - 1
                if n_pm == bsz:
                    ev_m = torch.arange(bsz, device=dev, dtype=torch.int64)
                elif "active_si_idx" in si_in_batch and int(si_in_batch["active_si_idx"].shape[0]) == n_pm:
                    ev_m = si_in_batch["active_si_idx"].to(device=dev, dtype=torch.int64)
                else:
                    ev_m = torch.arange(max(n_pm, 1), device=dev, dtype=torch.int64).clamp_max(max(bsz - 1, 0))[:n_pm]
                cl_ev_m = torch.repeat_interleave(ev_m, (c_ptr_m[1:] - c_ptr_m[:-1]).clamp_min(0), output_size=n_cl_cur)
                cl_pl_m = si_in_batch["cl_plane"]
                cl_col_m = si_in_batch["cl_peak_col"]
                cl_row_m = si_in_batch["cl_peak_row"]
                cl_mo_m = si_in_batch["cl_morph_feat"]
                if self._g75_cmos_gate_irls_ndive and cmos_orig_idx is None:
                    keep_m = compute_cmos_physics_keep_mask(cl_col_m, cl_row_m, cl_mo_m, cl_ev_m, bsz)
                    k_idx_m = torch.nonzero(keep_m, as_tuple=False).squeeze(-1)
                    cl_ev_m = cl_ev_m.index_select(0, k_idx_m)
                    cl_pl_m = cl_pl_m.index_select(0, k_idx_m)
                    cl_col_m = (
                        cl_col_m.contiguous().view(torch.int16).index_select(0, k_idx_m).view(torch.uint16)
                        if cl_col_m.dtype == torch.uint16
                        else cl_col_m.index_select(0, k_idx_m)
                    )
                    cl_row_m = (
                        cl_row_m.contiguous().view(torch.int16).index_select(0, k_idx_m).view(torch.uint16)
                        if cl_row_m.dtype == torch.uint16
                        else cl_row_m.index_select(0, k_idx_m)
                    )
                    cl_mo_m = cl_mo_m.index_select(0, k_idx_m)
            else:
                cl_ev_m = torch.empty((0,), dtype=torch.int64, device=dev)
                cl_pl_m = torch.empty((0,), dtype=torch.uint8, device=dev)
                cl_col_m = torch.empty((0,), dtype=torch.uint16, device=dev)
                cl_row_m = torch.empty((0,), dtype=torch.uint16, device=dev)
                cl_mo_m = torch.empty((0, 8), dtype=torch.float32, device=dev)
            g7_ar = compute_gen7_anchor_and_routing(
                pe_grid_u,
                valid_grid_u,
                cl_pl_m,
                cl_col_m,
                cl_row_m,
                cl_mo_m,
                cl_ev_m,
                spec_feat_clean,
                sim_diffusion_um=batch.get("sim_diffusion_um"),
                mc_provenance_id=batch.get("mc_provenance_id"),
                gen74_elliptical_anchor=self._g74_elliptical_anchor,
            )
            o_route = g7_ar["o_route"]
            v_anchor_mm = g7_ar["v_anchor_mm"]
            global_feat_clean = g7_ar["global_feat_clean"]
            has_si_obs = g7_ar["has_vtx_si_obs"]
            has_vtx_si_obs = g7_ar["has_vtx_si_obs"]
            has_downstream_si_obs = g7_ar["has_downstream_si_obs"]
            first_real_st_t = g7_ar["first_real_st"]
            if "anchor_aniso_feat" in g7_ar:
                anchor_aniso_feat = g7_ar["anchor_aniso_feat"]

        # Derive has_downstream_si_obs safely if Gen7 split-path Si is active without Module A
        if has_downstream_si_obs is None:
            if (
                self._is_g7_si
                and "cl_plane" in si_in_batch
                and int(si_in_batch["cl_plane"].shape[0]) > 0
                and "batch_cl_ptr" in si_in_batch
            ):
                c_ptr_d = si_in_batch["batch_cl_ptr"].to(device=dev, dtype=torch.int64)
                n_pd = int(c_ptr_d.shape[0]) - 1
                n_cld = int(si_in_batch["cl_plane"].shape[0])
                if n_pd == bsz:
                    ev_d = torch.arange(bsz, device=dev, dtype=torch.int64)
                elif "active_si_idx" in si_in_batch and int(si_in_batch["active_si_idx"].shape[0]) == n_pd:
                    ev_d = si_in_batch["active_si_idx"].to(device=dev, dtype=torch.int64)
                else:
                    ev_d = torch.arange(max(n_pd, 1), device=dev, dtype=torch.int64).clamp_max(max(bsz - 1, 0))[:n_pd]
                cl_ev_d = torch.repeat_interleave(ev_d, (c_ptr_d[1:] - c_ptr_d[:-1]).clamp_min(0), output_size=n_cld)
                down_cnt = torch.zeros((bsz,), dtype=torch.float32, device=dev)
                down_m = si_in_batch["cl_plane"].to(device=dev, dtype=torch.int64) >= 6
                if self._g75_cmos_gate_irls_ndive and cmos_orig_idx is None:
                    down_m = down_m & compute_cmos_physics_keep_mask(
                        si_in_batch["cl_peak_col"], si_in_batch["cl_peak_row"], si_in_batch["cl_morph_feat"], cl_ev_d, bsz
                    )
                down_cnt.scatter_add_(0, cl_ev_d, down_m.float())
                has_downstream_si_obs = down_cnt > 0.5
            else:
                has_downstream_si_obs = has_vtx_si_obs

        # 1b. Stage I-Cal
        if _precomputed_cal_out is not None:
            cal_out = dict(_precomputed_cal_out)
        elif self._is_g7_cal:
            cal_out = self.cal_encoder(
                scint_pe_grid=pe_grid_u,
                scint_time_grid=time_grid_u,
                scint_valid_grid=valid_grid_u,
                spec_feat_clean=spec_feat_clean,
                v_anchor_mm=v_anchor_mm,
                first_real_st=first_real_st_t,
                mc_provenance_id=batch.get("mc_provenance_id"),
                has_vtx_si=has_vtx_si_obs,
            )
        else:
            cal_out = self.cal_encoder(
                scint_pe_grid=pe_grid_u,
                scint_time_grid=time_grid_u,
                scint_valid_grid=valid_grid_u,
                spec_feat_clean=spec_feat_clean,
                v_anchor_mm=v_anchor_mm,
            )
        trunk_dtype = cal_out["st_h"].dtype

        # 2. Stage I-Spec: Smeared spectrometer encoder (invariant to calorimeter/silicon perturbations in legacy!)
        if _precomputed_spec_out is not None:
            spec_out = dict(_precomputed_spec_out)
        elif self._is_g7_spec:
            spec_out = self.spec_encoder(
                spec_xy_mm=spec_xy_mm,
                spec_station=spec_station,
                spec_valid=spec_valid,
                spec_feat_clean=spec_feat_clean,
                v_anchor_mm=v_anchor_mm,
                scint_pe_grid=pe_grid_for_spec,
            )
        else:
            spec_out = self.spec_encoder(
                spec_xy_mm=spec_xy_mm,
                spec_station=spec_station,
                spec_valid=spec_valid,
                spec_feat_clean=spec_feat_clean,
                v_anchor_mm=v_anchor_mm,
            )

        # 3. Stage I-Si & Stage II: Gen7 Split-Path (Path 1 downstream + Path 2 vertex) OR Legacy Engine 0
        if _precomputed_si_out is not None:
            si_out = dict(_precomputed_si_out)
        elif self._is_g7_si and self.si_exit_encoder is not None:
            # Path 1: runs on ALL has_downstream_si_obs events (un-zeroing 99.88% InBore & 34% ScintOnly muCC!)
            exit_out = self.si_exit_encoder(
                si_in_batch,
                spec_out,
                has_downstream_si_obs,
                out_dtype=trunk_dtype,
                skip_cmos_pregate=(cmos_orig_idx is not None),
            )
            # Path 2: compacted strictly to has_vtx_si_obs events
            si_out = self._run_silicon(
                si_in_batch,
                cal_out,
                spec_out,
                has_vtx_si_obs,
                v_anchor_mm,
                bsz,
                dev,
                trunk_dtype,
                allow_precompact=(not routing_recomputed),
                skip_cmos_pregate=(cmos_orig_idx is not None),
            )
            # Merge Path 1 outputs WITHOUT masking by has_vtx_si_obs (already strictly masked by has_downstream_si_obs!)
            for k_ex in (
                "ipt_spec_stitched_feat",
                "ipt_spec_chi2",
                "ipt_nonbore_mu_feat",
                "interm_si_summary",
                "z_exit_si",
                "ipt_trk_feat",
                "ipt_trk_xyz_mm",
                "ipt_trk_dir",
                "ipt_trk_mask",
                "n_ipt_cl",
            ):
                si_out[k_ex] = exit_out[k_ex]
        else:
            si_out = self._run_silicon(
                si_in_batch,
                cal_out,
                spec_out,
                has_vtx_si_obs,
                v_anchor_mm,
                bsz,
                dev,
                trunk_dtype,
                allow_precompact=(not routing_recomputed),
                skip_cmos_pregate=(cmos_orig_idx is not None),
            )

        if _precomputed_si_out is None and cmos_orig_idx is not None:
            if "active_si_cl_idx" in si_out:
                loc_i = si_out["active_si_cl_idx"]
                orig_i = cmos_orig_idx.index_select(0, loc_i) if int(loc_i.shape[0]) > 0 else loc_i
            else:
                orig_i = cmos_orig_idx
            orig_m = torch.zeros((n_cl_orig_fwd,), dtype=torch.bool, device=dev)
            if int(orig_i.shape[0]) > 0:
                orig_m.scatter_(0, orig_i, True)
            si_out["active_si_cl_idx"] = orig_i
            si_out["active_si_cl_mask"] = orig_m
            if "active_si_cl_ptr" not in si_out:
                if int(cmos_orig_idx.shape[0]) == 0:
                    if "active_si_ev_idx" not in si_out and self._is_g7_si:
                        si_out["active_si_ev_idx"] = torch.nonzero(
                            has_vtx_si_obs.to(dev, torch.bool), as_tuple=False
                        ).squeeze(-1)
                    n_ev_p = int(si_out["active_si_ev_idx"].shape[0]) if "active_si_ev_idx" in si_out else bsz
                    si_out["active_si_cl_ptr"] = torch.zeros((n_ev_p + 1,), dtype=torch.int64, device=dev)
                else:
                    assert cmos_full_ptr is not None
                    si_out["active_si_cl_ptr"] = cmos_full_ptr

        # 3b. Gen7.4 HGPflow InBore Isolated-MIP Gate (runs right after Step 3 where cal, spec & exit_si all exist!)
        g_mu_iso: torch.Tensor | None = None
        g_mu_iso_logit: torch.Tensor | None = None
        if self._g74_hgpflow_mu_iso and self.hgpflow_mu_iso_head is not None:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                if "rear_mu_iso_feat4" in cal_out:
                    rear4 = cal_out["rear_mu_iso_feat4"].float()
                elif pe_grid_u is not None and valid_grid_u is not None:
                    pe_cln = pe_grid_u.float().clamp_min(0.0) * valid_grid_u.bool().float()
                    r_pe = pe_cln[:, :, 42:, :]
                    r_cnt = (r_pe > 15.0).float().sum(dim=(1, 2, 3))
                    r_tot = r_pe.sum(dim=(1, 2, 3))
                    t_tot = pe_cln.sum(dim=(1, 2, 3))
                    r_ef = r_tot / t_tot.clamp_min(1.0)
                    r_iso = r_pe.amax(dim=-1).sum(dim=(1, 2)) / r_tot.clamp_min(1.0)
                    rear4 = torch.stack([r_cnt / 300.0, r_iso, r_ef, torch.log1p(r_tot) / 14.0], dim=-1)
                else:
                    rear4 = torch.zeros((bsz, 4), dtype=torch.float32, device=dev)
                n_sp_h = spec_valid.float().sum(dim=1) / 32.0
                sp_st_i = spec_station.to(device=dev, dtype=torch.int64)
                n_s0 = (spec_valid & (sp_st_i == 0)).float().sum(dim=1) / 16.0
                n_s2 = (spec_valid & (sp_st_i == 2)).float().sum(dim=1) / 16.0
                n_ipt_cl_f = si_out.get("n_ipt_cl", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float()
                ipt_chi2_t = si_out.get("ipt_spec_chi2")
                min_ipt_chi2 = (
                    ipt_chi2_t.float().amin(dim=1).clamp(0.0, 100.0)
                    if ipt_chi2_t is not None
                    else torch.full((bsz,), 100.0, dtype=torch.float32, device=dev)
                )
                cal_e_t = cal_out.get("cal_e_tot_gev", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float().clamp_min(0.0)
                p_sp_t = torch.linalg.vector_norm(spec_out["pmu_xyz_gev"].float(), dim=-1).clamp_min(0.0)
                e_cal_ratio = cal_e_t / (cal_e_t + p_sp_t + 1.0)
                z_ex_m = (
                    si_out.get("z_exit_si", torch.zeros((bsz, self.cfg.d_si), dtype=torch.float32, device=dev)).float()
                    * has_downstream_si_obs.float().unsqueeze(-1)
                )
                mu_iso_scal = torch.cat(
                    [
                        rear4,
                        torch.stack(
                            [
                                n_sp_h,
                                n_s0,
                                n_s2,
                                torch.log1p(n_ipt_cl_f.clamp_min(0.0)) / 6.0,
                                torch.log1p(min_ipt_chi2) / 8.0,
                                e_cal_ratio,
                            ],
                            dim=-1,
                        ),
                    ],
                    dim=-1,
                )  # (B, 10)
                mu_iso_in = torch.cat(
                    [mu_iso_scal, cal_out["z_cal_s"].float(), spec_out["z_spec_s"].float(), z_ex_m],
                    dim=-1,
                )
            # Evaluate linear head outside nested autocast(enabled=False) (PyTorch 2.7.1 sm_90 guard)
            g_mu_iso_raw = self.hgpflow_mu_iso_head(mu_iso_in.to(trunk_dtype)).squeeze(-1)
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                g_mu_iso_logit = g_mu_iso_raw.float()
                has_ib_mu = spec_out["has_inbore_muon"].float()
                g_mu_iso = torch.sigmoid(g_mu_iso_logit) * has_ib_mu
                if "cos_non_inbore" in cal_out and "cos_phi_muH" in cal_out:
                    cos_non_ib = cal_out["cos_non_inbore"].float()
                    cos_mu_ib = cal_out["cos_phi_muH"].float()
                    cal_out["nomad_cos_philH"] = g_mu_iso * cos_mu_ib + (1.0 - g_mu_iso) * cos_non_ib

        # 3c. Gen7.4.1 G741-B Pure-Observable InBore NOMAD Kinematics (6D) & Output-Only mu_iso_aux_head
        inbore_nomad_feat: torch.Tensor | None = None
        mu_iso_aux_logit: torch.Tensor | None = None
        if self._g741_calib_inbore:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                has_ib_b = spec_out["has_inbore_muon"].float()
                pmu_xyz_b = spec_out["pmu_xyz_gev"].float()
                p_mu_b = torch.linalg.vector_norm(pmu_xyz_b, dim=-1).clamp_min(0.0)
                e_cal_b = cal_out.get("cal_e_tot_gev", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float().clamp_min(0.0)
                z_mu_b = (p_mu_b / (p_mu_b + e_cal_b + 1.0)).clamp(0.0, 1.0)
                pt_mu_v = pmu_xyz_b[:, :2]
                pt_mu_b = torch.linalg.vector_norm(pt_mu_v, dim=-1).clamp_min(0.0)
                pt_had_v = cal_out.get("cal_pt_had_gev", torch.zeros((bsz, 2), dtype=torch.float32, device=dev)).float()
                pt_had_b = torch.linalg.vector_norm(pt_had_v, dim=-1).clamp_min(0.0)
                pt_tot_v = cal_out.get("cal_pt_tot_gev", pt_had_v + pt_mu_v).float()
                pt_tot_b = torch.linalg.vector_norm(pt_tot_v, dim=-1).clamp_min(0.0)
                qt_v = pt_mu_v - z_mu_b.unsqueeze(-1) * pt_tot_v
                q_t_b = torch.linalg.vector_norm(qt_v, dim=-1).clamp_min(0.0)
                cos_mu_b = cal_out.get("cos_phi_muH", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float().clamp(-1.0, 1.0)
                inbore_nomad_feat = torch.stack(
                    [
                        z_mu_b,
                        torch.log1p(q_t_b) / 4.0,
                        torch.log1p(pt_tot_b) / 4.0,
                        torch.log1p(pt_mu_b) / 4.0,
                        (pt_mu_b / (pt_had_b + 0.5)).clamp(0.0, 10.0) / 5.0,
                        cos_mu_b,
                    ],
                    dim=-1,
                ) * has_ib_b.unsqueeze(-1)
                rear_corr4 = spec_out.get(
                    "spec_rear_corridor_feat", torch.zeros((bsz, 4), dtype=torch.float32, device=dev)
                ).float()
                mu_scal10 = torch.cat([rear_corr4, inbore_nomad_feat], dim=-1)
                mu_scal_n = mu_scal10 * torch.rsqrt(mu_scal10.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * 2.5
                mu_aux_in = torch.cat(
                    [mu_scal_n, cal_out["z_cal_s"].float(), spec_out["z_spec_s"].float()],
                    dim=-1,
                )
            # Evaluate linear head OUTSIDE nested autocast(enabled=False) (PyTorch 2.7.1 sm_90 guard);
            # strictly output-only auxiliary prediction (NEVER re-injected into nomad_cos_philH, s_g, or ctx_parts!)
            if self.mu_iso_aux_head is not None:
                mu_iso_aux_logit = self.mu_iso_aux_head(mu_aux_in.to(trunk_dtype)).squeeze(-1).float()

        # 4. Stage III: Particle-level cross-modal association (Gen7 FlexFusion or Legacy)
        # Pass slim fixed-key (B, ...) dicts into compiled Gen7 submodules (ZERO unread varlen cluster tensors!)
        if self._is_g7_fusion:
            si_for_fusion: dict[str, torch.Tensor] = {
                "trk_feat": si_out["trk_feat"],
                "trk_state_0": si_out["trk_state_0"],
                "trk_mask": si_out["trk_mask"],
                "trk_ip_sig": si_out.get(
                    "trk_ip_sig", torch.zeros_like(si_out["trk_mask"], dtype=torch.float32)
                ),
                "trk_is_2xmip_prob": si_out.get(
                    "trk_is_2xmip_prob", torch.zeros_like(si_out["trk_mask"], dtype=torch.float32)
                ),
                "z_si_s": si_out["z_si_s"],
                "z_si_u": si_out["z_si_u"],
            }
            if self._g74_uncollapse_si_slots:
                si_for_fusion["trk_signed_ip_sig"] = si_out.get(
                    "trk_signed_ip_sig", torch.zeros_like(si_out["trk_mask"], dtype=torch.float32)
                )
                si_for_fusion["trk_gn2_probs"] = si_out.get(
                    "trk_gn2_probs",
                    torch.zeros((bsz, int(si_out["trk_mask"].shape[1]), 6), dtype=torch.float32, device=dev),
                )
            elif self._g741_siclean:
                si_for_fusion["trk_signed_ip_sig"] = si_out.get(
                    "trk_signed_ip_sig", torch.zeros_like(si_out["trk_mask"], dtype=torch.float32)
                )
            if self.si_exit_encoder is not None and "ipt_trk_feat" in si_out:
                si_for_fusion["ipt_trk_feat"] = si_out["ipt_trk_feat"]
                si_for_fusion["ipt_trk_xyz_mm"] = si_out["ipt_trk_xyz_mm"]
                si_for_fusion["ipt_trk_dir"] = si_out["ipt_trk_dir"]
                si_for_fusion["ipt_trk_mask"] = si_out["ipt_trk_mask"]
            cal_for_fusion: dict[str, torch.Tensor] = {
                "cal_sub_feat": cal_out["cal_sub_feat"],
                "cal_sub_xyz_mm": cal_out["cal_sub_xyz_mm"],
                "cal_sub_e_mev": cal_out["cal_sub_e_mev"],
                "cal_sub_mask": cal_out["cal_sub_mask"],
                "z_cal_s": cal_out["z_cal_s"],
                "z_cal_u": cal_out["z_cal_u"],
            }
            if self._is_g7_cal and "cal_sub_type_probs" in cal_out:
                cal_for_fusion["cal_sub_type_probs"] = cal_out["cal_sub_type_probs"]
            spec_for_fusion: dict[str, torch.Tensor] = {
                "spec_feat": spec_out["spec_feat"],
                "spec_xyz_mm": spec_out["spec_xyz_mm"],
                "spec_dir": spec_out["spec_dir"],
                "spec_p4_gev": spec_out["spec_p4_gev"],
                "spec_qp": spec_out["spec_qp"],
                "spec_mask": spec_out["spec_mask"],
                "z_spec_s": spec_out["z_spec_s"],
                "z_spec_u": spec_out["z_spec_u"],
            }
            if self._g74_hgpflow_mu_iso and g_mu_iso is not None:
                spec_for_fusion["g_mu_iso"] = g_mu_iso
            part_out = self.fusion(
                si_for_fusion,
                cal_for_fusion,
                spec_for_fusion,
                has_vtx_si_obs,
                v_anchor_mm=v_anchor_mm,
                has_downstream_si_obs=has_downstream_si_obs,
            )
        else:
            part_out = self.fusion(si_out, cal_out, spec_out, has_vtx_si_obs, v_anchor_mm=v_anchor_mm)

        # 5. Stage III-B: 3-Mode M3-VarJEPA 8D Physical Surprise
        if self.varsurprise is not None:
            surp_out = self.varsurprise(si_out, cal_out, spec_out, v_anchor_mm, has_vtx_si_obs)
            surprise_vec = surp_out["surprise_vec"]
        else:
            surp_out = {}
            surprise_vec = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)

        # 6. Stage IV: TopoDecayReasoner (Gen7 Static-Bias MIParT/Flash-L-GATr OR Legacy)
        _fp32_broken_cl13 = (not self._is_g7_fusion) and (self.cfg.decay_equiv == "broken_plucker_gatr")
        if self._is_g7_fusion or self._is_g7_si or self._is_g7_cal or self._is_g7_spec:
            part_for_topo: dict[str, torch.Tensor] = {
                "part_feat": (part_out["part_feat"].float() if _fp32_broken_cl13 else part_out["part_feat"]),
                "part_p4_gev": part_out["part_p4_gev"],
                "part_xyz_mm": part_out["part_xyz_mm"],
                "part_dir": part_out["part_dir"],
                "part_charge": part_out["part_charge"],
                "part_mask": part_out["part_mask"],
            }
            vtx_for_topo: dict[str, torch.Tensor] = {"vtx_xyz_mm": si_out["vtx_xyz_mm"]}
            if self._use_signed_ip_asym:
                vtx_for_topo["trk_signed_ip_sig"] = si_out.get(
                    "trk_signed_ip_sig", torch.zeros_like(si_out["trk_mask"], dtype=torch.float32)
                )
                vtx_for_topo["trk_mask"] = si_out["trk_mask"]
            cal_for_topo: dict[str, torch.Tensor] = {
                k: cal_out[k]
                for k in (
                    "cal_pt_tot_gev",
                    "cal_pt_had_gev",
                    "cos_phi_eH",
                    "cos_phi_mipH",
                    "rear_mip_trail_st_frac",
                    "nomad_cos_philH",
                )
                if k in cal_out
            }
            spec_for_topo: dict[str, torch.Tensor] = {
                k: spec_out[k]
                for k in ("pmu_xyz_gev", "spec_tok_p_gev", "spec_tok_mask", "spec_tok_dir")
                if k in spec_out
            }
            if _fp32_broken_cl13:
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    topo_out = self.topodecay(
                        part_for_topo, vtx_for_topo, cal_for_topo, spec_for_topo, compute_lcag_logits=compute_lcag_logits
                    )
            else:
                topo_out = self.topodecay(
                    part_for_topo, vtx_for_topo, cal_for_topo, spec_for_topo, compute_lcag_logits=compute_lcag_logits
                )
        else:
            if _fp32_broken_cl13:
                part_fp32 = dict(part_out)
                part_fp32["part_feat"] = part_out["part_feat"].float()
                with torch.amp.autocast(device_type=dev.type, enabled=False):
                    topo_out = self.topodecay(
                        part_fp32, si_out, cal_out, spec_out, compute_lcag_logits=compute_lcag_logits
                    )
            else:
                topo_out = self.topodecay(
                    part_out, si_out, cal_out, spec_out, compute_lcag_logits=compute_lcag_logits
                )

        # 7. Assemble anti-drowning event vector
        fov_tok = si_out.get("foveal_tokens", torch.zeros((bsz, 4, self.cfg.d_si), dtype=trunk_dtype, device=dev))
        z_fov = self.foveal_pool_proj(fov_tok.mean(dim=1).to(trunk_dtype)) * has_vtx_si_obs.to(trunk_dtype).unsqueeze(-1)

        has_vtx_m = has_vtx_si_obs.float().unsqueeze(-1)
        has_down_m = has_downstream_si_obs.float().unsqueeze(-1)
        ipt_raw = si_out.get("ipt_spec_stitched_feat", torch.zeros((bsz, 4, 8), dtype=torch.float32, device=dev)).float().reshape(bsz, 32)
        kink_raw = si_out.get("kink_slots_feat", torch.zeros((bsz, 3, 10), dtype=torch.float32, device=dev)).float().reshape(bsz, 30)
        # Un-zeroing rule: in Gen7 split-path, mask IPT strictly by has_downstream_si_obs (NEVER has_vtx_si_obs!)
        ipt_gate = has_down_m if self._is_g7_si else has_vtx_m
        ipt_flat = torch.where(torch.isfinite(ipt_raw), ipt_raw, torch.zeros_like(ipt_raw)).clamp(-20.0, 20.0) * ipt_gate
        kink_flat = torch.where(torch.isfinite(kink_raw), kink_raw, torch.zeros_like(kink_raw)).clamp(-20.0, 20.0) * has_vtx_m
        cal_micro = cal_out.get("cal_distilled_micro_feat", torch.zeros((bsz, 5), dtype=torch.float32, device=dev)).float()

        ctx_parts = [
            global_feat_clean[:, :23],
            o_route[:, :8],
            ipt_flat,
            kink_flat,
            cal_micro,
        ]
        if self._has_g7_ctx:
            ipt_nb = si_out.get("ipt_nonbore_mu_feat", torch.zeros((bsz, 8), dtype=torch.float32, device=dev)).float() * has_down_m
            spec_mt14 = spec_out.get("spec_multitrk_feat_g7", torch.zeros((bsz, 14), dtype=torch.float32, device=dev)).float()
            cal_cos3 = torch.stack(
                [
                    cal_out.get("cos_phi_eH", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float(),
                    cal_out.get("cos_phi_mipH", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float(),
                    cal_out.get("rear_mip_trail_st_frac", torch.zeros((bsz,), dtype=torch.float32, device=dev)).float(),
                ],
                dim=-1,
            )
            ctx_parts.extend([ipt_nb, spec_mt14, cal_cos3])
        if self._g74_hgpflow_mu_iso:
            g_iso_ctx = g_mu_iso if g_mu_iso is not None else torch.zeros((bsz,), dtype=torch.float32, device=dev)
            ctx_parts.append(g_iso_ctx.unsqueeze(-1))
        if self._use_si_muon_d0_preshower:
            mu_d0_f = si_out.get("si_muon_d0_feat", torch.zeros((bsz, 8), dtype=torch.float32, device=dev)).float()
            ps_f = si_out.get("si_preshower_feat", torch.zeros((bsz, 10), dtype=torch.float32, device=dev)).float()
            mu_d0_f = torch.where(torch.isfinite(mu_d0_f), mu_d0_f, torch.zeros_like(mu_d0_f)).clamp(-20.0, 20.0) * has_vtx_m
            ps_f = torch.where(torch.isfinite(ps_f), ps_f, torch.zeros_like(ps_f)).clamp(-20.0, 20.0) * has_vtx_m
            ctx_parts.extend([mu_d0_f, ps_f])
        if self._g741_calib_inbore:
            ib_nom6 = inbore_nomad_feat if inbore_nomad_feat is not None else torch.zeros((bsz, 6), dtype=torch.float32, device=dev)
            sp_rc4 = spec_out.get("spec_rear_corridor_feat", torch.zeros((bsz, 4), dtype=torch.float32, device=dev)).float()
            ib_nom6 = torch.where(torch.isfinite(ib_nom6), ib_nom6, torch.zeros_like(ib_nom6)).clamp(-20.0, 20.0)
            sp_rc4 = torch.where(torch.isfinite(sp_rc4), sp_rc4, torch.zeros_like(sp_rc4)).clamp(-20.0, 20.0)
            ctx_parts.extend([ib_nom6, sp_rc4])
        if self._g741_scint3d:
            cal_h6 = cal_out.get("cal_hough_mip_feat", torch.zeros((bsz, 6), dtype=torch.float32, device=dev)).float()
            sp_nb6 = spec_out.get("spec_nonbore_feat", torch.zeros((bsz, 6), dtype=torch.float32, device=dev)).float()
            cal_h6 = torch.where(torch.isfinite(cal_h6), cal_h6, torch.zeros_like(cal_h6)).clamp(-20.0, 20.0)
            sp_nb6 = torch.where(torch.isfinite(sp_nb6), sp_nb6, torch.zeros_like(sp_nb6)).clamp(-20.0, 20.0)
            ctx_parts.extend([cal_h6, sp_nb6])
        ctx_raw = torch.cat(ctx_parts, dim=-1).to(trunk_dtype)
        z_ctx = self.global_ctx_proj(ctx_raw)

        ev_parts = [
            topo_out["z_iso"].to(trunk_dtype),
            topo_out["z_bulk"].to(trunk_dtype),
            part_out["z_joint_shared"].to(trunk_dtype),
            topo_out["z_kin"].to(trunk_dtype),
            z_fov.to(trunk_dtype),
            z_ctx.to(trunk_dtype),
            surprise_vec.to(trunk_dtype),
            topo_out["fastmtt_v2_feat"].to(trunk_dtype),
        ]
        if self._is_g7_si and self.exit_si_proj is not None:
            z_exit_raw = si_out.get("z_exit_si", torch.zeros((bsz, self.cfg.d_si), dtype=trunk_dtype, device=dev)).to(trunk_dtype)
            z_exit_ctx = self.exit_si_proj(z_exit_raw) * has_downstream_si_obs.to(trunk_dtype).unsqueeze(-1)
            ev_parts.append(z_exit_ctx.to(trunk_dtype))
        if self._is_g7_any and self.g7_ev_branch_norms is not None and self.g7_ev_branch_scales is not None:
            norm_parts: list[torch.Tensor] = []
            for b_i, part_t in enumerate(ev_parts):
                p_in = torch.asinh(part_t.float().clamp(-1e3, 1e3)).to(trunk_dtype) if b_i in (6, 7) else part_t
                p_norm = self.g7_ev_branch_norms[b_i](p_in) * self.g7_ev_branch_scales[b_i].to(trunk_dtype)
                # Preserve strict zero masking on inactive Si branches (z_fov at idx 4, z_exit_ctx at idx 8)
                if b_i == 4:
                    p_norm = p_norm * has_vtx_si_obs.to(trunk_dtype).unsqueeze(-1)
                elif b_i == 8:
                    p_norm = p_norm * has_downstream_si_obs.to(trunk_dtype).unsqueeze(-1)
                norm_parts.append(p_norm)
            event_feat = torch.cat(norm_parts, dim=-1)
        else:
            event_feat = torch.cat(ev_parts, dim=-1)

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
        # Pass slim fixed-5-key (B, ...) vtx_dict so compiled `heads` never guards on 42-key varlen si_out!
        vtx_for_heads: dict[str, torch.Tensor] = {
            "vtx_xyz_mm": si_out["vtx_xyz_mm"],
            "vtx_cov_mm2": si_out["vtx_cov_mm2"],
            "trk_mask": si_out["trk_mask"],
            "sv_slots_mm": si_out["sv_slots_mm"],
            "vtx_flight_sig": si_out["vtx_flight_sig"],
        }
        # Under gen741_siclean / gen741_scint3d, construct exact 3D anchor_aniso_feat from o_route & has_vtx_si_obs
        # WITHOUT modifying v_anchor_mm (preserves Gate-A1 == 0.0 & Gate-A2 == 0.0!).
        if anchor_aniso_feat is None and self._use_aniso_anchor:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                frs_a = (
                    first_real_st_t.to(device=dev, dtype=torch.long)
                    if first_real_st_t is not None
                    else torch.round(o_route[:, 4].float() * 54.0).long()
                )
                has_y_a = (
                    (frs_a >= 6)
                    & (frs_a < 54)
                    & (frs_a != 12)
                    & (frs_a != 19)
                    & (frs_a != 26)
                    & (frs_a != 33)
                    & (frs_a != 40)
                    & (frs_a != 47)
                )
                use_si_a = has_vtx_si_obs.to(device=dev, dtype=torch.bool)
                sx_a = torch.where(use_si_a, torch.full((bsz,), 2.0, device=dev), torch.full((bsz,), 5.0, device=dev))
                sy_a = torch.where(
                    use_si_a,
                    torch.full((bsz,), 2.5, device=dev),
                    torch.where(has_y_a, torch.full((bsz,), 5.0, device=dev), torch.full((bsz,), 26.0, device=dev)),
                )
                anchor_aniso_feat = torch.stack(
                    [has_y_a.float(), torch.log1p(sx_a / 10.0), torch.log1p(sy_a / 10.0)],
                    dim=-1,
                )

        # Disable autocast OUTSIDE compiled `heads` so PV/SV/classification heads execute in exact
        # IEEE-FP32 (zero micron BF16 quantization, <20 us/batch, zero PyTorch 2.7.1 sm_90 addmm bug).
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            head_out = self.heads(
                head_feat.float(),
                cal_out["st_h"].float(),
                o_route.float(),
                v_anchor_mm.float(),
                has_vtx_si_obs,
                topo_out["fastmtt_v2_feat"].float(),
                vtx_dict=vtx_for_heads,
                fmpe_post_stats=(fmpe_post_stats.float() if fmpe_post_stats is not None else None),
                anchor_aniso_feat=(anchor_aniso_feat.float() if anchor_aniso_feat is not None else None),
            )

        # Derive 5D silicon micro-topology teacher target for FullPix -> ScintOnly LUPI distillation
        trk_m_f = si_out["trk_mask"].float()
        n_trk_valid = trk_m_f.sum(dim=1)
        ip_sig_f = si_out.get("trk_ip_sig", torch.zeros_like(trk_m_f)).float()
        p2x_f = si_out.get("trk_is_2xmip_prob", torch.zeros_like(trk_m_f)).float()
        vtx_fs_f = si_out["vtx_flight_sig"].float()
        has_si_f = has_vtx_si_obs.float()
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
            "active_si_cl_mask",
            "active_si_cl_idx",
            "active_si_cl_ptr",
            "active_si_ev_idx",
            "trk_mask_logits",
            "trk_exist_logits",
            "ndive_pv_mm",
            "ndive_scale_pv_mm",
            "vtx_repulsion_loss",
            "ipt_nonbore_mu_feat",
            "w_phys_logits",
            "trk_origin_logits",
            "trk_is_mu_logit",
            "trk_signed_ip_sig",
            "si_muon_d0_feat",
            "si_preshower_feat",
        ):
            if k_opt in si_out:
                out[k_opt] = si_out[k_opt]
        for k_opt in (
            "e_floor_grid",
            "st_valid",
            "cal_e_tot_gev",
            "cal_logits7",
            "e_hat_sum_mev",
            "cal_kin_vec_pred",
            "cos_phi_eH",
            "cos_phi_mipH",
            "rear_mip_trail_st_frac",
            "cal_phys_aux_4",
            "cal_hough_mip_feat",
        ):
            if k_opt in cal_out:
                out[k_opt] = cal_out[k_opt]
        if "spec_multitrk_feat_g7" in spec_out:
            out["spec_multitrk_feat_g7"] = spec_out["spec_multitrk_feat_g7"]
        if "spec_rear_corridor_feat" in spec_out:
            out["spec_rear_corridor_feat"] = spec_out["spec_rear_corridor_feat"]
        if "spec_nonbore_feat" in spec_out:
            out["spec_nonbore_feat"] = spec_out["spec_nonbore_feat"]
        if self._g741_calib_inbore or self._g741_scint3d:
            out["pmu_xyz_gev"] = spec_out["pmu_xyz_gev"]
            out["has_inbore_muon"] = spec_out["has_inbore_muon"]
        if mu_iso_aux_logit is not None:
            out["mu_iso_aux_logit"] = mu_iso_aux_logit
        for k_opt in (
            "router_z_loss",
            "moe_gate_mean",
            "moe_weights",
            "scale_sv_mm",
            "dv_sv_mm",
            "logits10",
            "charm_logit_e",
            "charm_logit_mu",
        ):
            if k_opt in head_out:
                out[k_opt] = head_out[k_opt]
        if g_mu_iso is not None:
            out["g_mu_iso"] = g_mu_iso
        if g_mu_iso_logit is not None:
            out["g_mu_iso_logit"] = g_mu_iso_logit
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
        if _return_encoder_cache:
            out["_cache_cal_out"] = cal_out  # type: ignore[assignment]
            out["_cache_spec_out"] = spec_out  # type: ignore[assignment]
            out["_cache_si_out"] = si_out  # type: ignore[assignment]
        return out

    def forward_lupi_student(
        self,
        batch: Gen6ObservableBatch | Mapping[str, Any],
        *,
        precomputed_spec_out: Mapping[str, torch.Tensor] | None = None,
        compute_lcag_logits: bool | None = False,
    ) -> dict[str, torch.Tensor]:
        """Run LUPI ScintOnly student pass with ALL silicon tensors physically stripped (0.0 Si leak).

        Supports optional exact reuse of `precomputed_spec_out` (strictly silicon-free &
        `v_anchor_mm`-independent). `cal_encoder` is always recomputed from `stripped` to
        guarantee Gate-G4 zero silicon anchor leakage without any host-sync checks.
        """
        assert_pure_observable_batch(batch)
        stripped = strip_silicon_observables(
            batch,
            gen7_anchor_routing=bool(getattr(self.cfg, "gen7_anchor_routing", False)),
            gen74_elliptical_anchor=self._g74_elliptical_anchor,
        )
        return self.forward(
            stripped,
            compute_lcag_logits=compute_lcag_logits,
            _precomputed_spec_out=precomputed_spec_out,
        )
