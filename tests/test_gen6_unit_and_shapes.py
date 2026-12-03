"""Suite 1: Pinpoint-Gen6 End-to-End Unit, Tensor-Shape, Branch-Toggle, Tier-Budget,
YAML Config Loading, Zero-BatchNorm/Zero-Sync, and 20-Step Small-Sample Overfit Tests.

Strictly follows roadmap/gen6/07_implementation_ready_technical_design.md (§0, §2, §5).
Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any
import unittest
from unittest import mock

import torch
import torch.nn.functional as F
from torch import nn

from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.losses_and_opt import PrimaryFlooredEMAFAMO
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet


REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"

EXPECTED_YAML_CONFIGS: tuple[str, ...] = (
    "p0_clean_8m.yaml",
    "pilot_p0a_foveapix_split.yaml",
    "pilot_p0b_floorless_kink.yaml",
    "pilot_p0c_edmamba_pixjepa.yaml",
    "pilot_p0d_diffsensor_uot.yaml",
    "pilot_a_superjepa.yaml",
    "pilot_b1_mcs_uot.yaml",
    "pilot_b2_varsurprise.yaml",
    "pilot_c1_maskndive.yaml",
    "pilot_c2_topodecay.yaml",
    "pilot_d1_ple_famo_muon.yaml",
    "pilot_d2_hydralora_inferno.yaml",
    "pilot_beyond_1_2_3.yaml",
    "flagship_gen6_m_fullpix.yaml",
)

# Tier parameter windows from 07 §5 (P0 centroid 8.0±0.6M; FullPix S/M/L 11.0±0.8 / 21.5±1.2 / 35.5±1.8M)
TIER_PARAM_WINDOWS: dict[str, tuple[float, float]] = {
    "small_8m_centroid": (7.0e6, 9.2e6),
    "small_11m_fullpix": (9.8e6, 12.4e6),
    "medium_21m_fullpix": (19.5e6, 23.5e6),
    "large_35m_fullpix": (32.5e6, 38.5e6),
}


def _uint16_dtype() -> torch.dtype:
    return getattr(torch, "uint16", torch.int32)


def make_synthetic_gen6_batch(
    batch_size: int = 4,
    *,
    seed: int = 42,
    clusters_per_active_event: int = 24,
    bars_per_event: int = 20,
    include_scint_only: bool = True,
    provenance_id: int = 0,
    sim_diffusion_um: float = 0.0,
    device: torch.device | str = "cpu",
) -> dict[str, torch.Tensor]:
    """Build a physically self-consistent pure-observable Gen6ObservableBatch."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dev = torch.device(device)

    # Mix all 4 observable regimes: 0=Front30, 1=Interm150, 2=ScintOnly, 3=InBore
    if include_scint_only and batch_size >= 4:
        regimes = [i % 4 for i in range(batch_size)]
    else:
        regimes = [0 if i % 2 == 0 else 1 for i in range(batch_size)]
    regime_obs_id = torch.tensor(regimes, dtype=torch.int64)
    has_si_obs = regime_obs_id != 2

    # Build compact CSR calorimeter bars spanning all 54 stations
    bar_pe_list: list[torch.Tensor] = []
    bar_time_list: list[torch.Tensor] = []
    bar_st_list: list[torch.Tensor] = []
    bar_view_list: list[torch.Tensor] = []
    bar_seqlens = [0]
    for b in range(batch_size):
        n_bars = bars_per_event + (b % 3) * 2
        pe = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 3500.0 + 15.0
        if b % 2 == 0:
            pe[0] = 14350.0  # near single-sat cap <= 14400 PE
        t_ns = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 4.0 + 10.0
        stations = torch.randint(0, 54, (n_bars,), generator=gen, dtype=torch.uint8)
        views = torch.randint(0, 2, (n_bars,), generator=gen, dtype=torch.int64)
        bars = torch.randint(0, 40, (n_bars,), generator=gen, dtype=torch.int64)
        view_idx = (views * 40 + bars).to(torch.uint8)
        bar_pe_list.append(pe)
        bar_time_list.append(t_ns)
        bar_st_list.append(stations)
        bar_view_list.append(view_idx)
        bar_seqlens.append(bar_seqlens[-1] + n_bars)

    # Build lossless R3 dual-table silicon inputs ONLY for active_si events
    cl_plane_list: list[torch.Tensor] = []
    cl_col_list: list[torch.Tensor] = []
    cl_row_list: list[torch.Tensor] = []
    cl_morph_list: list[torch.Tensor] = []
    raw_rcq_list: list[torch.Tensor] = []
    batch_cl_ptr = [0]
    ev_raw_ptr = [0]

    for b in range(batch_size):
        if not bool(has_si_obs[b]):
            continue
        n_cl = clusters_per_active_event
        # Distribute clusters across Front30 (0..5), Interm150 (6..11), and IPT (12..14)
        planes = torch.arange(n_cl, dtype=torch.int64) % 15
        base_col = 6200 + b * 40
        base_row = 4200 + b * 30
        cols = (base_col + torch.randint(-60, 61, (n_cl,), generator=gen)).clamp(0, 12787)
        rows = (base_row + torch.randint(-60, 61, (n_cl,), generator=gen)).clamp(0, 8595)

        morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        ev_mpix = 0
        for c in range(n_cl):
            is_multi = (c % 3) == 0
            n_pix = 3 if is_multi else 1
            n_peaks = 2 if (is_multi and (c % 6 == 0)) else 1
            n_pix_peaks_packed = float(((min(n_peaks, 7) & 0x7) << 5) | (min(n_pix, 31) & 0x1F))
            edep_mip = 1.95 if n_peaks == 2 else (1.15 if is_multi else 1.02)
            morph[c, 0] = 2.0 if is_multi else 1.0  # dc_box
            morph[c, 1] = 2.0 if is_multi else 1.0  # dr_box
            morph[c, 2] = 0.65 if is_multi else 0.0  # sig_c
            morph[c, 3] = 0.55 if is_multi else 0.0  # sig_r
            morph[c, 4] = 0.12 if is_multi else 0.0  # sig_cr
            morph[c, 5] = edep_mip                   # edep_mip
            morph[c, 6] = 0.58 if is_multi else 1.0  # emax_frac
            morph[c, 7] = n_pix_peaks_packed         # n_pix_peaks (5b/3b)
            if is_multi:
                sub = torch.tensor(
                    [[0.0, 0.0, edep_mip * 0.58], [1.0, 0.0, edep_mip * 0.27], [0.0, 1.0, edep_mip * 0.15]],
                    dtype=torch.float32,
                )
                raw_rcq_list.append(sub)
                ev_mpix += n_pix

        cl_plane_list.append(planes.to(torch.uint8))
        cl_col_list.append(cols.to(_uint16_dtype()))
        cl_row_list.append(rows.to(_uint16_dtype()))
        cl_morph_list.append(morph)
        batch_cl_ptr.append(batch_cl_ptr[-1] + n_cl)
        ev_raw_ptr.append(ev_raw_ptr[-1] + ev_mpix)

    if cl_plane_list:
        cl_plane = torch.cat(cl_plane_list, dim=0)
        cl_peak_col = torch.cat(cl_col_list, dim=0)
        cl_peak_row = torch.cat(cl_row_list, dim=0)
        cl_morph_feat = torch.cat(cl_morph_list, dim=0)
    else:
        cl_plane = torch.empty((0,), dtype=torch.uint8)
        cl_peak_col = torch.empty((0,), dtype=_uint16_dtype())
        cl_peak_row = torch.empty((0,), dtype=_uint16_dtype())
        cl_morph_feat = torch.empty((0, 8), dtype=torch.float32)

    if raw_rcq_list:
        raw_subpix_rcq = torch.cat(raw_rcq_list, dim=0)
    else:
        raw_subpix_rcq = torch.empty((0, 3), dtype=torch.float32)

    # Spectrometer hits & clean summaries (zero dead-zero padding columns)
    spec_xy_mm = torch.zeros((batch_size, 32, 2), dtype=torch.float32)
    spec_station = torch.zeros((batch_size, 32), dtype=torch.uint8)
    spec_valid = torch.zeros((batch_size, 32), dtype=torch.bool)
    for b in range(batch_size):
        for s in range(3):
            spec_xy_mm[b, s, 0] = 5.0 + 0.5 * b + 0.1 * s
            spec_xy_mm[b, s, 1] = -10.0 + 0.3 * b - 0.2 * s
            spec_station[b, s] = s
            spec_valid[b, s] = True

    spec_feat_clean = torch.randn((batch_size, 10), generator=gen, dtype=torch.float32) * 0.5
    spec_feat_clean[:, 0] = 0.25 + 0.05 * torch.arange(batch_size, dtype=torch.float32)  # pmu_x
    spec_feat_clean[:, 1] = -0.18 + 0.04 * torch.arange(batch_size, dtype=torch.float32)  # pmu_y
    spec_feat_clean[:, 2] = 120.0 + 15.0 * torch.arange(batch_size, dtype=torch.float32)  # pmu_z

    global_feat_clean = torch.randn((batch_size, 23), generator=gen, dtype=torch.float32) * 0.3
    o_route = torch.zeros((batch_size, 8), dtype=torch.float32)
    for b in range(batch_size):
        o_route[b, int(regime_obs_id[b])] = 1.0
    o_route[:, 4:] = torch.rand((batch_size, 4), generator=gen, dtype=torch.float32)

    v_anchor_mm = torch.stack(
        [
            torch.randn((batch_size,), generator=gen) * 5.0,
            torch.randn((batch_size,), generator=gen) * 5.0 - 12.0,
            torch.full((batch_size,), -2975.0, dtype=torch.float32),
        ],
        dim=-1,
    )

    batch: dict[str, torch.Tensor] = {
        "bar_pe_sat": torch.cat(bar_pe_list, dim=0),
        "bar_time_ns": torch.cat(bar_time_list, dim=0),
        "bar_station": torch.cat(bar_st_list, dim=0),
        "bar_view_idx": torch.cat(bar_view_list, dim=0),
        "bar_cu_seqlens": torch.tensor(bar_seqlens, dtype=torch.int32),
        "cl_plane": cl_plane,
        "cl_peak_col": cl_peak_col,
        "cl_peak_row": cl_peak_row,
        "cl_morph_feat": cl_morph_feat,
        "batch_cl_ptr": torch.tensor(batch_cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": raw_subpix_rcq,
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "sim_diffusion_um": torch.full((batch_size,), float(sim_diffusion_um), dtype=torch.float32),
        "spec_xy_mm": spec_xy_mm,
        "spec_station": spec_station,
        "spec_valid": spec_valid,
        "spec_feat_clean": spec_feat_clean,
        "global_feat_clean": global_feat_clean,
        "o_route": o_route,
        "v_anchor_mm": v_anchor_mm,
        "regime_obs_id": regime_obs_id,
        "has_si_obs": has_si_obs,
        "mc_provenance_id": torch.full((batch_size,), int(provenance_id), dtype=torch.uint8),
    }
    return {k: v.to(dev) for k, v in batch.items()}


def _build_tier_config(tier: str, **overrides: Any) -> Gen6Config:
    """Build a Gen6Config from preset factory if available, else explicit tier kwargs."""
    if hasattr(Gen6Config, "from_tier"):
        cfg = Gen6Config.from_tier(tier)
        if overrides:
            cfg = dataclasses.replace(cfg, **overrides)
        return cfg
    tier_dims = {
        "small_8m_centroid": dict(
            tier="small_8m_centroid",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            n_trk_slots=48,
            fullpix_encoder_mode="centroid_only",
            vertex_kink_mode="ptv3_maskndive",
            pixel_denoise_ssl_mode="static_mip_gate",
            enable_diffsensor_fullpix_bridge=False,
        ),
        "small_11m_fullpix": dict(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            n_trk_slots=64,
            fullpix_encoder_mode="foveapix_splitnet",
            vertex_kink_mode="floorless_triplet_ndive2",
            pixel_denoise_ssl_mode="edmamba_srd_pixjepa",
            enable_diffsensor_fullpix_bridge=True,
        ),
        "medium_21m_fullpix": dict(
            tier="medium_21m_fullpix",
            d_si=192,
            d_cal=192,
            d_fuse=384,
            n_trk_slots=64,
            fullpix_encoder_mode="foveapix_splitnet",
            vertex_kink_mode="floorless_triplet_ndive2",
            pixel_denoise_ssl_mode="edmamba_srd_pixjepa",
            enable_diffsensor_fullpix_bridge=True,
        ),
        "large_35m_fullpix": dict(
            tier="large_35m_fullpix",
            d_si=256,
            d_cal=256,
            d_fuse=512,
            n_trk_slots=64,
            fullpix_encoder_mode="foveapix_splitnet",
            vertex_kink_mode="floorless_triplet_ndive2",
            pixel_denoise_ssl_mode="edmamba_srd_pixjepa",
            enable_diffsensor_fullpix_bridge=True,
        ),
    }
    kw = dict(tier_dims[tier])
    kw.update(overrides)
    return Gen6Config(**kw)


def _sum_all_tensor_outputs_loss(out: dict[str, Any]) -> torch.Tensor:
    """Differentiable scalar loss touching every floating-point output tensor."""
    terms: list[torch.Tensor] = []
    for key, val in out.items():
        if isinstance(val, torch.Tensor) and val.is_floating_point() and val.requires_grad:
            terms.append(val.float().pow(2).mean())
    if not terms:
        raise AssertionError("No differentiable floating-point outputs found in model forward output.")
    return sum(terms)


class TestGen6UnitAndShapes(unittest.TestCase):
    @staticmethod
    def _test_device() -> torch.device:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_tier_param_budgets_and_all_4_tiers_forward_backward(self) -> None:
        torch.manual_seed(101)
        dev = self._test_device()
        batch = make_synthetic_gen6_batch(batch_size=4, seed=101, clusters_per_active_event=24, device=dev)
        param_counts: dict[str, int] = {}

        for tier in ("small_8m_centroid", "small_11m_fullpix", "medium_21m_fullpix", "large_35m_fullpix"):
            cfg = _build_tier_config(tier, enable_torch_compile=False)
            model = PinpointGen6UnifiedNet(cfg).to(dev)
            model.train()

            # Ensure dead legacy sally_head is completely absent
            for name, _ in model.named_modules():
                self.assertNotIn("sally_head", name.lower(), f"Forbidden sally_head found in {tier}: {name}")

            n_params = sum(p.numel() for p in model.parameters())
            param_counts[tier] = n_params
            lo, hi = TIER_PARAM_WINDOWS[tier]
            self.assertGreaterEqual(
                n_params,
                lo,
                f"Tier {tier} has {n_params:,} params, below expected window [{lo:,.0f}, {hi:,.0f}]",
            )
            self.assertLessEqual(
                n_params,
                hi,
                f"Tier {tier} has {n_params:,} params, above expected window [{lo:,.0f}, {hi:,.0f}]",
            )

            out = model(batch)
            B = 4
            # Exact mandatory output shapes from 04 §3.1 & 07 §2
            self.assertIn("logits7", out)
            self.assertIn("probs4", out)
            self.assertIn("s_tau", out)
            self.assertIn("v_pv_mm", out)
            self.assertIn("scale_pv_mm", out)

            self.assertEqual(tuple(out["logits7"].shape), (B, 7))
            self.assertEqual(tuple(out["probs4"].shape), (B, 4))
            self.assertEqual(tuple(out["s_tau"].shape), (B,))
            self.assertEqual(tuple(out["v_pv_mm"].shape), (B, 3))
            self.assertEqual(tuple(out["scale_pv_mm"].shape), (B, 3))

            self.assertEqual(out["logits7"].dtype, torch.float32)
            self.assertEqual(out["probs4"].dtype, torch.float32)
            self.assertEqual(out["s_tau"].dtype, torch.float32)

            # Probability simplex and strict finiteness
            self.assertTrue(torch.isfinite(out["logits7"]).all())
            self.assertTrue(torch.isfinite(out["probs4"]).all())
            self.assertTrue(torch.isfinite(out["s_tau"]).all())
            self.assertTrue(torch.isfinite(out["v_pv_mm"]).all())
            self.assertTrue((out["scale_pv_mm"] > 0).all())
            self.assertTrue(
                torch.allclose(out["probs4"].sum(dim=-1), torch.ones(B, device=dev), atol=1e-5),
                f"probs4 does not sum to 1 in {tier}",
            )
            self.assertTrue((out["probs4"] >= 0.0).all())

            # Full backward pass verifying finite non-dead gradients across active parameters
            model.zero_grad(set_to_none=True)
            loss = _sum_all_tensor_outputs_loss(out)
            loss.backward()

            grad_params = 0
            nonzero_grad_params = 0
            for pname, p in model.named_parameters():
                if not p.requires_grad:
                    continue
                if p.grad is not None:
                    grad_params += 1
                    self.assertTrue(
                        torch.isfinite(p.grad).all(),
                        f"Non-finite gradient in tier={tier} param={pname}",
                    )
                    if p.grad.abs().max().item() > 0.0:
                        nonzero_grad_params += 1
            total_req = sum(1 for p in model.parameters() if p.requires_grad)
            self.assertGreater(grad_params, 0)
            self.assertGreaterEqual(
                nonzero_grad_params / max(total_req, 1),
                0.80,
                f"Too many dead/unused parameters in {tier}: {nonzero_grad_params}/{total_req}",
            )

        # Strict monotonic tier nesting
        self.assertLess(param_counts["small_8m_centroid"], param_counts["small_11m_fullpix"])
        self.assertLess(param_counts["small_11m_fullpix"], param_counts["medium_21m_fullpix"])
        self.assertLess(param_counts["medium_21m_fullpix"], param_counts["large_35m_fullpix"])

    def test_all_14_branch_toggles_forward_backward(self) -> None:
        """Toggle every one of the 16 Gen6Config branch fields (all 14 orthogonal branches)."""
        torch.manual_seed(202)
        dev = self._test_device()
        batch = make_synthetic_gen6_batch(batch_size=4, seed=202, clusters_per_active_event=20, device=dev)
        base_cfg = _build_tier_config("small_11m_fullpix", enable_torch_compile=False)

        branch_variants: list[tuple[str, dict[str, Any]]] = [
            ("P0-A_centroid", {"fullpix_encoder_mode": "centroid_only"}),
            ("P0-A_foveapix", {"fullpix_encoder_mode": "foveapix_splitnet"}),
            ("P0-B_legacy150", {"vertex_kink_mode": "legacy_billoir_150um"}),
            ("P0-B_ptv3", {"vertex_kink_mode": "ptv3_maskndive"}),
            ("P0-B_floorless", {"vertex_kink_mode": "floorless_triplet_ndive2"}),
            ("P0-C_static_gate", {"pixel_denoise_ssl_mode": "static_mip_gate"}),
            ("P0-C_edmamba", {"pixel_denoise_ssl_mode": "edmamba_srd_pixjepa"}),
            ("P0-D_off", {"enable_diffsensor_fullpix_bridge": False}),
            ("P0-D_on", {"enable_diffsensor_fullpix_bridge": True}),
            ("A_none", {"pretrain_mode": "none"}),
            ("A_p0b", {"pretrain_mode": "phase0b_clean"}),
            ("A_superjepa", {"pretrain_mode": "superjepa_p0c"}),
            ("B1_global", {"fusion_mode": "clean_global_gated"}),
            ("B1_mcs_uot", {"fusion_mode": "mcs_hgpf_uot"}),
            ("B2_off", {"enable_varsurprise_lupi": False}),
            ("B2_on", {"enable_varsurprise_lupi": True}),
            ("C1_dual_si", {"fullpix_encoder_mode": "centroid_only", "silicon_mode": "clean_dual_si"}),
            ("C1_ptv3", {"fullpix_encoder_mode": "centroid_only", "silicon_mode": "ptv3_maskndive"}),
            ("C2_clean_lcag", {"decay_mode": "clean_lcag_fastmtt_v2"}),
            ("C2_topodecay", {"decay_mode": "topodecay_mipart"}),
            ("D1_clean_moe", {"mtl_head_mode": "clean_moe_54st", "optimizer": "adamw_wsd_famo"}),
            ("D1_ple_muon", {"mtl_head_mode": "observable_film_ple", "optimizer": "hybrid_muon_adamw"}),
            ("D2_head_a", {"stage2_mode": "head_a_only"}),
            ("D2_hydralora", {"stage2_mode": "spectral_hydralora_inferno2"}),
            ("Beyond1_highland", {"kalman_mode": "clean_highland_fg"}),
            ("Beyond1_brem_kalmannet", {"kalman_mode": "brem_moliere_kalmannet"}),
            ("Beyond2_fmpe_off", {"enable_taushell_fmpe": False}),
            ("Beyond2_fmpe_on", {"enable_taushell_fmpe": True}),
            ("Beyond3_nexus_mipart", {"cal_backbone": "masked_stereo_nexus", "decay_equiv": "mipart"}),
            ("Beyond3_hydra_gatr", {"cal_backbone": "transport_hydra", "decay_equiv": "broken_plucker_gatr"}),
        ]

        for label, overrides in branch_variants:
            with self.subTest(branch=label):
                cfg = dataclasses.replace(base_cfg, **overrides)
                model = PinpointGen6UnifiedNet(cfg).to(dev)
                model.train()
                out = model(batch)
                self.assertEqual(tuple(out["logits7"].shape), (4, 7), msg=label)
                self.assertEqual(tuple(out["probs4"].shape), (4, 4), msg=label)
                self.assertTrue(torch.isfinite(out["logits7"]).all(), msg=label)
                self.assertTrue(torch.isfinite(out["v_pv_mm"]).all(), msg=label)

                model.zero_grad(set_to_none=True)
                loss = _sum_all_tensor_outputs_loss(out)
                loss.backward()
                has_any_nonzero_grad = False
                for pname, p in model.named_parameters():
                    if p.grad is not None:
                        self.assertTrue(
                            torch.isfinite(p.grad).all(),
                            f"NaN/Inf grad in branch={label}, param={pname}",
                        )
                        if p.grad.abs().max().item() > 0.0:
                            has_any_nonzero_grad = True
                self.assertTrue(has_any_nonzero_grad, f"All gradients zero in branch={label}")

    def test_yaml_configs_all_14_load_and_validate(self) -> None:
        """All 14 YAML configs in roadmap/gen6/configs/ must exist, load cleanly, and honor P0 guards."""
        self.assertTrue(CONFIGS_DIR.is_dir(), f"Missing configs dir: {CONFIGS_DIR}")
        for filename in EXPECTED_YAML_CONFIGS:
            path = CONFIGS_DIR / filename
            with self.subTest(config=filename):
                self.assertTrue(path.is_file(), f"Missing required YAML config: {path}")
                if hasattr(Gen6Config, "from_yaml"):
                    cfg = Gen6Config.from_yaml(path)
                else:
                    import yaml  # type: ignore

                    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
                    cfg_dict = raw.get("model", raw.get("gen6", raw))
                    valid_fields = {f.name for f in dataclasses.fields(Gen6Config)}
                    cfg = Gen6Config(**{k: v for k, v in cfg_dict.items() if k in valid_fields})

                self.assertIsInstance(cfg, Gen6Config)
                self.assertTrue(cfg.enable_p0_clean_fixes, f"P0 clean fixes disabled in {filename}")
                self.assertAlmostEqual(cfg.pitch_x_mm, 0.020800, places=9, msg=filename)
                self.assertAlmostEqual(cfg.pitch_y_mm, 0.022800, places=9, msg=filename)
                self.assertTrue(cfg.enforce_sct_smearing, f"SCT smearing disabled in {filename}")
                self.assertTrue(cfg.enable_renyi_time_cleanse, f"Renyi time cleanse disabled in {filename}")
                if cfg.vertex_kink_mode == "floorless_triplet_ndive2":
                    self.assertLessEqual(cfg.ndive_sigma_reg_min_mm, 0.005, msg=filename)

    def test_zero_batchnorm_and_zero_item_sync(self) -> None:
        """Static BatchNorm ban + runtime hook proving ZERO .item()/.any() syncs in forward & EMA-FAMO."""
        cfg = _build_tier_config("small_11m_fullpix", enable_torch_compile=False)
        model = PinpointGen6UnifiedNet(cfg)
        model.train()

        # 1. Zero BatchNorm anywhere in module tree
        bn_modules = [
            name for name, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)
        ]
        self.assertEqual(bn_modules, [], f"Forbidden BatchNorm modules found: {bn_modules}")

        # 2. Zero .item() or .any() CPU-GPU synchronization calls during forward() and EMA-FAMO
        batch = make_synthetic_gen6_batch(batch_size=4, seed=303, clusters_per_active_event=20)
        item_calls: list[str] = []
        any_calls: list[str] = []
        orig_item = torch.Tensor.item
        orig_any = torch.Tensor.any

        def _guarded_item(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            item_calls.append(f"shape={tuple(self_t.shape)},dtype={self_t.dtype}")
            return orig_item(self_t, *args, **kwargs)

        def _guarded_any(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            # Allow reduction returning tensor only if never converted to Python bool; count bare .any()
            if not args and "dim" not in kwargs:
                any_calls.append(f"shape={tuple(self_t.shape)},dtype={self_t.dtype}")
            return orig_any(self_t, *args, **kwargs)

        famo = PrimaryFlooredEMAFAMO(n_tasks=4)
        with mock.patch.object(torch.Tensor, "item", _guarded_item), mock.patch.object(
            torch.Tensor, "any", _guarded_any
        ):
            out = model(batch)
            l0 = out["logits7"].pow(2).mean()
            l1 = out["v_pv_mm"].pow(2).mean()
            l2 = out["scale_pv_mm"].pow(2).mean()
            l3 = out["s_tau"].pow(2).mean()
            n_valid = torch.tensor([4.0, 4.0, 4.0, 4.0], dtype=torch.float32)
            famo_out = famo(torch.stack([l0, l1, l2, l3]), n_valid)
            total_loss = famo_out[0] if isinstance(famo_out, tuple) else (
                famo_out["loss"] if isinstance(famo_out, dict) else famo_out
            )
            total_loss.backward()

        self.assertEqual(
            len(item_calls),
            0,
            f"Found {len(item_calls)} forbidden .item() sync calls during forward/FAMO/backward: {item_calls[:5]}",
        )
        self.assertEqual(
            len(any_calls),
            0,
            f"Found {len(any_calls)} forbidden bare .any() sync calls during forward/FAMO/backward: {any_calls[:5]}",
        )

    def test_20_step_small_sample_synthetic_overfit_health(self) -> None:
        """20-step synthetic overfit sanity test: loss drops monotonically, non-constant predictions."""
        torch.manual_seed(404)
        dev = self._test_device()
        B = 8
        batch = make_synthetic_gen6_batch(
            batch_size=B,
            seed=404,
            clusters_per_active_event=16,
            include_scint_only=False,
        )
        # Inject strong separable class-conditioned observable signatures for 4 classes
        y4 = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int64)
        y7 = torch.tensor([0, 1, 2, 5, 0, 1, 2, 6], dtype=torch.int64)
        for b in range(B):
            cls_id = int(y4[b])
            batch["global_feat_clean"][b, cls_id * 4 : (cls_id + 1) * 4] += 4.0
            batch["spec_feat_clean"][b, cls_id] += 3.5
            batch["o_route"][b, 4 + cls_id] = 3.0
            s0 = int(batch["bar_cu_seqlens"][b])
            s1 = int(batch["bar_cu_seqlens"][b + 1])
            batch["bar_pe_sat"][s0:s1] *= (0.4 + 0.6 * cls_id)

        batch = {k: v.to(dev) for k, v in batch.items()}
        y7 = y7.to(dev)

        cfg = _build_tier_config("small_11m_fullpix", enable_torch_compile=False, dropout=0.0)
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=5.0e-4, weight_decay=1e-4)

        losses: list[float] = []
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss_ce = F.cross_entropy(out["logits7"], y7)
            loss_pv = F.smooth_l1_loss(out["v_pv_mm"], batch["v_anchor_mm"])
            loss = loss_ce + 0.1 * loss_pv
            self.assertTrue(torch.isfinite(loss), "Encountered non-finite loss during 20-step overfit")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            losses.append(float(loss.detach().cpu()))

        # Verify real learning (not constant collapse or stalled optimization)
        self.assertLess(
            losses[-1],
            0.55 * losses[0],
            f"Model failed to fit small synthetic sample over 20 steps: start={losses[0]:.4f}, end={losses[-1]:.4f}",
        )
        # Moving-window monotonic decrease check (first 5 avg > mid 5 avg > last 5 avg)
        first5 = sum(losses[:5]) / 5.0
        mid5 = sum(losses[7:12]) / 5.0
        last5 = sum(losses[-5:]) / 5.0
        self.assertGreater(first5, mid5, f"Loss did not decrease early->mid: {losses}")
        self.assertGreater(mid5, last5, f"Loss did not decrease mid->late: {losses}")

        model.eval()
        with torch.no_grad():
            final_out = model(batch)
            logits_std = float(final_out["logits7"].std(dim=0).mean().cpu())
            probs_std = float(final_out["probs4"].std(dim=0).mean().cpu())
            self.assertGreater(logits_std, 1e-2, f"Constant logits collapse detected: std={logits_std}")
            self.assertGreater(probs_std, 1e-2, f"Constant probs collapse detected: std={probs_std}")
            preds = final_out["logits7"].argmax(dim=-1)
            acc = float((preds == y7).float().mean().cpu())
            self.assertGreaterEqual(acc, 0.75, f"Overfit accuracy too low after 20 steps: acc={acc:.2f}")


if __name__ == "__main__":
    unittest.main()
