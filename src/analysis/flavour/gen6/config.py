"""Pinpoint-Gen6 single-source-of-truth configuration, tier presets, and typed tensor contracts.

Follows `roadmap/gen6/07_implementation_ready_technical_design.md` §2 and
`roadmap/gen6/04_proposed_gen6_architecture.md` §3 verbatim:
  - `Gen6Config`: frozen dataclass with all 14 orthogonal causal branches (16 config fields),
    mandatory Gen6-P0 clean physics guards (`0.020800 x 0.022800 mm` exact pitch, `2.5 um`
    floorless NDIVE, `17/580 um` SCT smearing, Renyi 3rd-PE timing cleanse), and 4 nested tiers.
  - `Gen6ObservableBatch`: strict Gate-A pure-observable input contract (ZERO truth keys,
    `rn_log_u7`, or `pos_idx` permitted inside `forward()`).
  - `Gen6Output`: structured model output contract across Stages I-V & Phase-0C/Phase-2.
  - `select_gen6_amp_dtype`: hardware-only BF16 check (`including_emulation=False`) preventing
    Turing Tesla T4 (`sm_75`) software BF16 emulation degradation.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
import hashlib
import json
from pathlib import Path
from typing import Any, Literal, Mapping, TypedDict

import torch
import yaml

TierName = Literal[
    "small_8m_centroid",
    "small_11m_fullpix",
    "medium_21m_fullpix",
    "large_35m_fullpix",
]

# Nested IsoFLOP tier presets matching roadmap/gen6/04 §3.2 & 07 §5
TIER_PRESETS: dict[str, dict[str, Any]] = {
    "small_8m_centroid": {
        "tier": "small_8m_centroid",
        "d_si": 128,
        "d_cal": 128,
        "d_fuse": 256,
        "n_trk_slots": 48,
        "fullpix_encoder_mode": "centroid_only",
        "vertex_kink_mode": "ptv3_maskndive",
        "pixel_denoise_ssl_mode": "static_mip_gate",
        "enable_diffsensor_fullpix_bridge": False,
        "silicon_mode": "clean_dual_si",
        "fusion_mode": "clean_global_gated",
        "enable_varsurprise_lupi": False,
        "decay_mode": "clean_lcag_fastmtt_v2",
        "mtl_head_mode": "clean_moe_54st",
    },
    "small_11m_fullpix": {
        "tier": "small_11m_fullpix",
        "d_si": 128,
        "d_cal": 128,
        "d_fuse": 256,
        "n_trk_slots": 64,
        "fullpix_encoder_mode": "foveapix_splitnet",
        "vertex_kink_mode": "floorless_triplet_ndive2",
        "pixel_denoise_ssl_mode": "edmamba_srd_pixjepa",
        "enable_diffsensor_fullpix_bridge": True,
    },
    "medium_21m_fullpix": {
        "tier": "medium_21m_fullpix",
        "d_si": 192,
        "d_cal": 192,
        "d_fuse": 384,
        "n_trk_slots": 64,
        "fullpix_encoder_mode": "foveapix_splitnet",
        "vertex_kink_mode": "floorless_triplet_ndive2",
        "pixel_denoise_ssl_mode": "edmamba_srd_pixjepa",
        "enable_diffsensor_fullpix_bridge": True,
    },
    "large_35m_fullpix": {
        "tier": "large_35m_fullpix",
        "d_si": 256,
        "d_cal": 256,
        "d_fuse": 512,
        "n_trk_slots": 64,
        "fullpix_encoder_mode": "foveapix_splitnet",
        "vertex_kink_mode": "floorless_triplet_ndive2",
        "pixel_denoise_ssl_mode": "edmamba_srd_pixjepa",
        "enable_diffsensor_fullpix_bridge": True,
    },
}

# Depth schedule (engine0_cal_depth, assoc_depth, topo_depth, ple_depth) per 04 §3.2
TIER_DEPTHS: dict[str, tuple[int, int, int, int]] = {
    "small_8m_centroid": (2, 2, 2, 2),
    "small_11m_fullpix": (2, 2, 2, 2),
    "medium_21m_fullpix": (4, 3, 3, 2),
    "large_35m_fullpix": (6, 4, 4, 2),
}


@dataclass(frozen=True)
class Gen6Config:
    """Single source of truth for PinpointGen6UnifiedNet architecture & 14 causal branches."""

    tier: TierName = "medium_21m_fullpix"
    d_si: int = 192
    d_cal: int = 192
    d_fuse: int = 384
    n_trk_slots: int = 64             # 64 shared-hit Sigmoid slots (48 in centroid fallback)
    n_vtx_slots: int = 9              # [0:PV, 1..5:multi-SV, 6..8:1p-Kink; W-int flagged per-slot via material head]
    n_cal_subclusters: int = 64       # <=64 3D sub-showers across ALL 54 stations
    n_spec_slots: int = 8
    n_particle_slots: int = 64        # +1 dustbin sink inside Split-MCS-HGPF-UOT

    # Mandatory Gen6-P0 clean physics guards (must stay True in all Gen6 experiments)
    enable_p0_clean_fixes: bool = True
    pitch_x_mm: float = 0.020800              # Exact Pinpoint_G4 geom.mac:15 (fixes +9.60 um drift)
    pitch_y_mm: float = 0.022800              # Exact Pinpoint_G4 geom.mac:14 (fixes +11.20 um drift)
    ndive_sigma_reg_min_mm: float = 0.0025    # 2.5 um floor (60x below legacy 150 um Billoir floor)
    enforce_sct_smearing: bool = True         # sigma_x=0.58 mm, sigma_y=0.017 mm + 0.1 mm dedup
    enable_renyi_time_cleanse: bool = True    # eliminates dbbdb51 track-multiplicity f_late artifact
    dark_safe_mip_thr: float = 0.24           # fallback gate when EDmamba is disabled

    # 14 orthogonal causal branches (16 config fields: Priority-#1 Engine 0 has 4 branches P0-A/B/C/D;
    # Beyond-3 has 2 sub-flags cal_backbone + decay_equiv; Branch D1 pairs mtl_head_mode + optimizer)
    fullpix_encoder_mode: Literal["centroid_only", "foveapix_splitnet"] = "foveapix_splitnet"
    vertex_kink_mode: Literal["legacy_billoir_150um", "ptv3_maskndive", "floorless_triplet_ndive2"] = (
        "floorless_triplet_ndive2"
    )
    pixel_denoise_ssl_mode: Literal["static_mip_gate", "edmamba_srd_pixjepa"] = "edmamba_srd_pixjepa"
    enable_diffsensor_fullpix_bridge: bool = True
    diffsensor_sigma_um: float | None = None
    pretrain_mode: Literal["none", "phase0b_clean", "superjepa_p0c"] = "superjepa_p0c"
    cal_backbone: Literal["masked_stereo_nexus", "transport_hydra"] = "masked_stereo_nexus"
    silicon_mode: Literal["clean_dual_si", "ptv3_maskndive"] = "ptv3_maskndive"
    kalman_mode: Literal["clean_highland_fg", "brem_moliere_kalmannet"] = "brem_moliere_kalmannet"
    fusion_mode: Literal["clean_global_gated", "mcs_hgpf_uot"] = "mcs_hgpf_uot"
    enable_varsurprise_lupi: bool = True
    decay_mode: Literal["clean_lcag_fastmtt_v2", "topodecay_mipart"] = "topodecay_mipart"
    decay_equiv: Literal["mipart", "broken_plucker_gatr"] = "mipart"
    enable_taushell_fmpe: bool = False
    mtl_head_mode: Literal["clean_moe_54st", "observable_film_ple"] = "observable_film_ple"
    optimizer: Literal["adamw_wsd_famo", "hybrid_muon_adamw"] = "hybrid_muon_adamw"
    stage2_mode: Literal["head_a_only", "spectral_hydralora_inferno2"] = "spectral_hydralora_inferno2"

    # Precision & torch.compile policy
    enable_torch_compile: bool = True
    compile_mode: str = "reduce-overhead"
    dropout: float = 0.08

    def __post_init__(self) -> None:
        if self.tier not in TIER_PRESETS:
            raise ValueError(f"Unknown tier {self.tier!r}; expected one of {tuple(TIER_PRESETS)}")
        if abs(self.pitch_x_mm - 0.020800) > 1e-9 or abs(self.pitch_y_mm - 0.022800) > 1e-9:
            raise ValueError(
                f"Gen6 G1 physics violation: pixel pitch must be locked to (0.020800, 0.022800) mm, "
                f"got ({self.pitch_x_mm}, {self.pitch_y_mm})."
            )
        if self.n_vtx_slots != 9:
            raise ValueError(f"Gen6 canonical vertex/kink slot count is 9 (1 PV + 5 SV + 3 Kink), got {self.n_vtx_slots}.")
        if self.n_cal_subclusters <= 0 or self.n_particle_slots <= 0:
            raise ValueError("n_cal_subclusters and n_particle_slots must be positive.")

    @property
    def tier_depths(self) -> tuple[int, int, int, int]:
        """Return `(engine0_cal_depth, assoc_depth, topo_depth, ple_depth)` for `self.tier`."""
        return TIER_DEPTHS[self.tier]

    @classmethod
    def from_tier(cls, tier: TierName, **overrides: Any) -> "Gen6Config":
        """Construct a `Gen6Config` initialized from one of the 4 nested tier presets."""
        if tier not in TIER_PRESETS:
            raise ValueError(f"Unknown tier {tier!r}; expected one of {tuple(TIER_PRESETS)}")
        merged = dict(TIER_PRESETS[tier])
        merged.update(overrides)
        return cls(**merged)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def config_sha256(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def with_overrides(self, **overrides: Any) -> "Gen6Config":
        return replace(self, **overrides)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Gen6Config":
        """Parse a `Gen6Config` from a flat or nested YAML/JSON dictionary."""
        valid_names = {f.name for f in fields(cls)}
        flat: dict[str, Any] = {}

        # Support nested sections (e.g. `model:` or `gen6:` plus `optimizer: {type: ...}`)
        for section_key in ("gen6", "model", "architecture", "config"):
            sec = raw.get(section_key)
            if isinstance(sec, Mapping):
                for k, v in sec.items():
                    if k in valid_names:
                        flat[k] = v

        for k, v in raw.items():
            if k == "optimizer" and isinstance(v, Mapping):
                if "type" in v:
                    flat["optimizer"] = v["type"]
            elif k in valid_names:
                flat[k] = v

        # If `tier` is provided, seed unset architectural defaults from TIER_PRESETS[tier]
        if "tier" in flat and flat["tier"] in TIER_PRESETS:
            base = dict(TIER_PRESETS[flat["tier"]])
            base.update(flat)
            flat = base

        return cls(**flat)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Gen6Config":
        """Load `Gen6Config` from a YAML file."""
        p = Path(path)
        data = yaml.safe_load(p.read_text(encoding="utf-8"))
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected YAML mapping in {p}, got {type(data).__name__}")
        return cls.from_dict(data)

    def to_yaml(self, path: str | Path) -> Path:
        """Persist `Gen6Config` to a YAML file."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(yaml.safe_dump(self.to_dict(), sort_keys=False), encoding="utf-8")
        return p


def load_gen6_yaml_bundle(path: str | Path) -> tuple[Gen6Config, dict[str, Any]]:
    """Load both `Gen6Config` and the full raw YAML dictionary (optimizer/schedule/train sections)."""
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected YAML mapping in {p}, got {type(raw).__name__}")
    return Gen6Config.from_dict(raw), dict(raw)


class Gen6ObservableBatch(TypedDict, total=False):
    """Strict pure-observable input contract (ZERO truth keys, rn_log_u7, or pos_idx allowed in forward())."""

    # Compact GPU CSR calorimeter inputs (unpacked on-device via vectorized scatter_)
    bar_pe_sat: torch.Tensor          # (N_bars_tot,) float32 [PE, single-sat <=14400]
    bar_time_ns: torch.Tensor         # (N_bars_tot,) float32 [ns]
    bar_station: torch.Tensor         # (N_bars_tot,) uint8   [0..53]
    bar_view_idx: torch.Tensor        # (N_bars_tot,) uint8   [canonical linear40: view*40 + bar_idx]
    bar_cu_seqlens: torch.Tensor      # (B+1,)        int32
    # Optional pre-scattered dense calorimeter grids (built on GPU from CSR above)
    scint_pe_grid: torch.Tensor       # (B, 2, 54, 40) float32 [PE]
    scint_time_grid: torch.Tensor     # (B, 2, 54, 40) float32 [ns]
    scint_valid_grid: torch.Tensor    # (B, 2, 54, 40) bool
    # Priority-#1 Lossless R3 Dual-Table Silicon Inputs (0.00% truncation up to 35,000+ clusters, ALL 15 planes)
    cl_plane: torch.Tensor            # (N_tot_cl,)   uint8   [0..14: 6 Front + 6 Interm + 3 IPT]
    cl_peak_col: torch.Tensor         # (N_tot_cl,)   uint16  [0..12787 @ exact 0.020800 mm]
    cl_peak_row: torch.Tensor         # (N_tot_cl,)   uint16  [0..8595  @ exact 0.022800 mm]
    cl_morph_feat: torch.Tensor       # (N_tot_cl, 8) float32 [dc_box,dr_box,sig_c,sig_r,sig_cr,edep_mip,emax_frac,n_pix_peaks]
    batch_cl_ptr: torch.Tensor        # (N_act+1,)    int64   [uncapped varlen CSR pointer]
    raw_subpix_rcq: torch.Tensor      # (N_mpix, 3)   float32 [(dcol, drow, q_mip) ONLY for n_pix>=2 clusters]
    ev_raw_ptr: torch.Tensor          # (N_act+1,)    int64   [on-disk event offset (0.02 GB); cl_raw_ptr derived per-batch via cumsum]
    sim_diffusion_um: torch.Tensor    # (B,)          float32 [0.0 for dbbdb51, 3.0 for 48a9e3d; guards DiffSensor]
    # Spectrometer hits & clean summaries (zero dead-zero padding columns)
    spec_xy_mm: torch.Tensor          # (B, 32, 2)    float32 [mm]
    spec_station: torch.Tensor        # (B, 32)       uint8   [0..2]
    spec_valid: torch.Tensor          # (B, 32)       bool
    spec_feat_clean: torch.Tensor     # (B, 10)       float32 [canonical SPEC_FEAT_CLEAN_NAMES]
    global_feat_clean: torch.Tensor   # (B, 23)       float32
    o_route: torch.Tensor             # (B, 8)        float32 [pure-obs regime + summaries]
    v_anchor_mm: torch.Tensor         # (B, 3)        float32 [mm; online-recomputed when masked]
    regime_obs_id: torch.Tensor       # (B,)          int64   [0:F30, 1:Interm, 2:Scint, 3:InBore]
    has_si_obs: torch.Tensor          # (B,)          bool
    mc_provenance_id: torch.Tensor    # (B,)          uint8   [0:dbbdb51, 1:48a9e3d]
    # Provenance & encoding guards (prevent double SiPM saturation / double ENC on cached R3 shards)
    bar_pe_is_saturated: torch.Tensor # (B,)          bool    [True for all R3 cache shards & 48a9e3d]
    pix_enc_applied_e: torch.Tensor   # (B,)          float32 [10.0 e- for R3 cache shards & 48a9e3d]


class Gen6Output(TypedDict, total=False):
    """Typed output contract for PinpointGen6UnifiedNet & SpectralTailHydraLoRAWrapper."""

    # Stage V immutable primary heads
    logits7: torch.Tensor                  # (B, 7)       float32
    probs4: torch.Tensor                   # (B, 4)       float32
    s_tau: torch.Tensor                    # (B,)         float32
    s_np: torch.Tensor                     # (B,)         float32
    proc5_logits: torch.Tensor             # (B, 5)       float32
    charm_logit: torch.Tensor              # (B,)         float32
    v_pv_mm: torch.Tensor                  # (B, 3)       float32 [mm]
    scale_pv_mm: torch.Tensor              # (B, 3)       float32 [mm]
    v_sv_mm: torch.Tensor                  # (B, 3)       float32 [mm]
    # Engine 0 full-pixel silicon, vertex & kink outputs
    w_phys: torch.Tensor                   # (N_tot_cl,)  float32
    clean_cl_mask: torch.Tensor            # (N_tot_cl,)  bool
    srd_plane_logits: torch.Tensor         # (N_tot_cl, 1) float32
    subhit_xyz_mm: torch.Tensor            # (N_sub, 3)   float64/float32 [mm]
    subhit_cov_xy_mm2: torch.Tensor        # (N_sub, 2, 2) float64 [mm^2]
    foveal_tokens: torch.Tensor            # (N_act, 4, d_si)
    vtx_xyz_mm: torch.Tensor               # (B, 9, 3)    float64 [mm]
    vtx_cov_mm2: torch.Tensor              # (B, 9, 3, 3) float64 [mm^2]
    vtx_flight_sig: torch.Tensor           # (B, 9)       float32
    sv_slots_mm: torch.Tensor              # (B, 5, 3)    float64 [mm]
    kink_slots_feat: torch.Tensor          # (B, 3, 10)   float32
    ipt_spec_stitched_feat: torch.Tensor   # (B, 4, 8)    float32
    cl_kink_surprise: torch.Tensor         # (N_tot_cl, 6) float32
    # Calorimeter & cross-modal UOT/LUPI outputs
    e_hat_grid: torch.Tensor               # (B, 2, 54, 40) float32 [MeV]
    st_h: torch.Tensor                     # (B, 54, d_cal)
    cal_pt_tot_gev: torch.Tensor           # (B, 2)       float32 [GeV]
    cal_cov_pt_gev2: torch.Tensor          # (B, 2, 2)    float32 [GeV^2]
    cal_distilled_micro_feat: torch.Tensor # (B, 5)       float32
    part_feat: torch.Tensor                # (B, 64, d_fuse)
    part_p4_gev: torch.Tensor              # (B, 64, 4)   float32 [GeV]
    part_pid_logits: torch.Tensor          # (B, 64, 6)   float32
    uot_incidence: torch.Tensor            # (B, <=136, 65) float32 (row-stochastic == 1.0)
    cal_neutral_frac: torch.Tensor         # (B, 64)      float32
    conv_pi0_score: torch.Tensor           # (B, 64)      float32
    surprise_vec: torch.Tensor             # (B, 8)       float32
    # Decay graph, kinematics & readout outputs
    true_lcag_logits: torch.Tensor         # (B, 64, 64, 7) float32
    topograph_assign: torch.Tensor         # (B, 64, 7)   float32
    fastmtt_v2_feat: torch.Tensor          # (B, 8)       float32
    nomad_cos_philH: torch.Tensor          # (B,)         float32
    z_iso: torch.Tensor                    # (B, d_fuse)
    z_bulk: torch.Tensor                   # (B, d_fuse)
    z_kin: torch.Tensor                    # (B, 128)
    orth_penalty: torch.Tensor             # ()           float32
    sig44_logits: torch.Tensor             # (B, 44)      float32
    taushell_samples: torch.Tensor         # (B, K, 5)    float32
    taushell_log_prob: torch.Tensor        # (B,)         float32
    o_route: torch.Tensor                  # (B, 8)       float32


# Canonical 10-feature `spec_feat_clean` layout locked across digitizer, data_pipeline,
# CleanSmearedSpectrometerEncoder, CleanDAMPEDesat, and SplitMCSHGPFUOT!
SPEC_FEAT_CLEAN_NAMES: tuple[str, ...] = (
    "has_inbore_track",
    "n_inbore_hits_div16",
    "n_nonbore_hits_div16",
    "log1p_p_gev_div8",
    "q_phys_over_p",       # q_phys = -sign(sagitta_y) for B_x = +0.57 T
    "ux_T0",               # Tracker-0 tangent unit vector x
    "uy_T0",               # Tracker-0 tangent unit vector y (from (-3*y0 + 4*y1 - y2)/(2*(z1-z0)))
    "uz_T0",               # Tracker-0 tangent unit vector z
    "pmu_x_gev_div100",
    "pmu_y_gev_div100",
)

# Canonical `train_meta` key contract shared across build_csr_cache_rdf, Gen6MmapR3Dataset,
# losses_and_opt, train_phase1_wsd, and train_phase2_tail (STRICTLY excluded from Pure-SSL r==14!)
CANONICAL_TRAIN_META_KEYS: tuple[str, ...] = (
    "label_4",
    "y4",
    "label_7",
    "bg_proc_id",
    "tau_branch",
    "tau_branch_valid",
    "charm_flag",
    "is_w184",
    "region_true_id",
    "sig44_label",
    "ht_weight",
    "rn_log_u7",
    "pos_idx",
    "regime_obs_id",
    "has_front30_obs",
    "true_pv_xyz_mm",
    "vertex_xyz_mm",
    "true_sv_xyz_mm",
    "true_sv_valid",
    "has_true_sv",
    "true_e_vis_gev",
    "true_e_had_gev",
    "true_e_lep_gev",
    "true_p_vis_gev",
    "true_nomad_cos_philH",
    "init_e_gev",
    "tau_decay_L3d_mm",
    "bar_true_edep_mev",
    "pix_origin",
    "pix_dom_tid",
    "pix_parent_tid",
    "pix_dom_pdg",
    "mc_provenance_id",
    "is_labeled_mc",
)

# Strict Gate-A key registries
GEN6_PURE_OBS_KEYS: frozenset[str] = frozenset(Gen6ObservableBatch.__annotations__.keys()) | frozenset({
    # Optional runtime-derived pure-observable buffers (never on disk, never truth)
    "cl_raw_ptr",
    "active_si_idx",
    "spec_zone",
    "bar_flank_near_pe",
    "bar_flank_far_pe",
    "bar_flank_long_pe",
    "bar_view_idx_encoding",
})

GEN6_FORBIDDEN_TRUTH_KEYS: frozenset[str] = frozenset({
    "y",
    "y4",
    "y7",
    "label",
    "label_4",
    "label_7",
    "bg_proc_id",
    "bg_process_id",
    "tau_branch",
    "tau_branch_valid",
    "charm_flag",
    "has_charm",
    "charm_valid",
    "is_w184",
    "tgt_z",
    "tgtZ",
    "region_true_id",
    "has_true_sv",
    "has_semilep_charm_nu",
    "true_n_pi0",
    "init_e_gev",
    "init_x_mm",
    "init_y_mm",
    "init_z_mm",
    "init_px_gev",
    "init_py_gev",
    "init_pz_gev",
    "initX",
    "initY",
    "initZ",
    "initE",
    "Ev_GeV",
    "energy_nu_GeV",
    "vertex_xyz_mm",
    "true_pv_xyz_mm",
    "vertex_x_mm",
    "vertex_y_mm",
    "vertex_z_mm",
    "vertex_valid",
    "true_sv_x_mm",
    "true_sv_y_mm",
    "true_sv_z_mm",
    "true_sv_xyz_mm",
    "true_sv_valid",
    "tau_decay_L3d_mm",
    "tau_decay_dz_mm",
    "charm_decay_L3d_mm",
    "true_p_vis_gev",
    "true_p_vis_x_gev",
    "true_p_vis_y_gev",
    "true_p_vis_z_gev",
    "true_pz_vis_gev",
    "true_e_vis_gev",
    "true_pt_vis_gev",
    "true_pt_miss_gev",
    "true_e_had_gev",
    "true_e_lep_gev",
    "true_nomad_cos_philH",
    "charm_nu_pt_gev",
    "charm_nu_e_gev",
    "true_bar_edep_mev_sum",
    "true_bar_edep_mev",
    "bar_true_edep_mev",
    "pix_origin",
    "pix_dom_tid",
    "pix_dom_pdg",
    "pix_parent_tid",
    "pix_parent_pdg",
    "pix_origin_target",
    "pix_ancestry_target",
    "pix_rel_target",
    "pix_rel_valid",
    "bar_rel_target",
    "trackID",
    "parentID",
    "sig44_label",
    "rn_log_u7",
    "rn_log_u7_cool",
    "pos_idx",
    "ht_weight",
    "bal_ht_weight",
    "sample_weight",
    "inclusion_prob",
    "geom_weight",
    "is_legacy_s329_val",
    "is_legacy_tune_screen",
    "is_legacy_tune6k",
    "run_id",
    "chunk_id",
    "evt_id",
})
FORBIDDEN_TRUTH_KEYS: frozenset[str] = GEN6_FORBIDDEN_TRUTH_KEYS

_TRUTH_KEY_PREFIXES: tuple[str, ...] = ("true_", "init_", "truth_", "target_")


def is_forbidden_truth_key(key: str) -> bool:
    """Return True if `key` is a truth, training-meta, or RN-LA offset key forbidden in `forward()`."""
    if key in GEN6_FORBIDDEN_TRUTH_KEYS:
        return True
    low = key.lower()
    return any(low.startswith(pref) for pref in _TRUTH_KEY_PREFIXES)


def assert_pure_observable_batch(batch: Mapping[str, Any]) -> None:
    """Gate-A hard assertion: raise `ValueError` if any truth, `rn_log_u7`, or `pos_idx` key is present."""
    bad = sorted(k for k in batch.keys() if is_forbidden_truth_key(k))
    if bad:
        raise ValueError(
            f"Gate-A truth-leakage violation: forbidden key(s) passed to pure-observable forward(): {bad}"
        )


def select_gen6_amp_dtype(device: torch.device) -> torch.dtype | None:
    """Select hardware-accelerated AMP dtype (forbids software-emulated BF16 on Tesla T4 sm_75!)."""
    if device.type != "cuda":
        return None
    if getattr(torch.version, "hip", None) is not None:
        return torch.float16
    try:
        bf16_ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        bf16_ok = torch.cuda.get_device_capability(device)[0] >= 8
    if bf16_ok:
        return torch.bfloat16
    return torch.float16
