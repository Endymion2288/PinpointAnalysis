"""Unit tests for Gen6 silicon full-pixel encoders & Pilot P0-A vs P0-B causal isolation."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch

from analysis.flavour.gen5.geometry_p0 import SAGITTA_CONST_GEV_MM
from analysis.flavour.gen6.config import load_gen6_yaml_bundle
from analysis.flavour.gen6.data_pipeline import make_synthetic_gen6_batch
from analysis.flavour.gen6.encoders.silicon import CleanDualSiEncoder
from analysis.flavour.gen6.encoders.silicon_fullpix import (
    IPTSpecCollimator,
    NDIVEBilloirV2,
    PinpointFullPixFrontend,
)
from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import CleanGlobalGatedFusion
from analysis.flavour.gen6.fusion.topodecay import TopoDecayReasoner
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"


class TestGen6Encoders(unittest.TestCase):
    @staticmethod
    def _test_device() -> torch.device:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    def test_pilot_p0a_vs_pilot_p0b_distinct_floor_ipt_and_outputs(self) -> None:
        """pilot_p0a_foveapix_split.yaml and pilot_p0b_floorless_kink.yaml MUST build distinct models."""
        cfg_p0a, _ = load_gen6_yaml_bundle(CONFIGS_DIR / "pilot_p0a_foveapix_split.yaml")
        cfg_p0b, _ = load_gen6_yaml_bundle(CONFIGS_DIR / "pilot_p0b_floorless_kink.yaml")

        self.assertEqual(cfg_p0a.vertex_kink_mode, "ptv3_maskndive")
        self.assertEqual(cfg_p0b.vertex_kink_mode, "floorless_triplet_ndive2")

        dev = self._test_device()
        torch.manual_seed(777)
        model_p0a = PinpointGen6UnifiedNet(cfg_p0a).to(dev)
        torch.manual_seed(777)
        model_p0b = PinpointGen6UnifiedNet(cfg_p0b).to(dev)

        si_a = model_p0a.si_encoder
        si_b = model_p0b.si_encoder
        self.assertIsInstance(si_a, PinpointFullPixFrontend)
        self.assertIsInstance(si_b, PinpointFullPixFrontend)

        # 1. Distinct Billoir regularization floors: 150 um (0.150 mm) vs floorless 2.5 um (0.0025 mm)
        self.assertAlmostEqual(si_a.eff_floor_mm, 0.150, places=6)
        self.assertAlmostEqual(si_a.ndive_v2.ndive_sigma_reg_min_mm, 0.150, places=6)
        self.assertAlmostEqual(si_b.eff_floor_mm, 0.0025, places=6)
        self.assertAlmostEqual(si_b.ndive_v2.ndive_sigma_reg_min_mm, 0.0025, places=6)

        # 2. Distinct IPT-Spec collimator: disabled (None) in P0-A, active IPTSpecCollimator in P0-B
        self.assertIsNone(si_a.ipt_collimator)
        self.assertIsInstance(si_b.ipt_collimator, IPTSpecCollimator)

        n_params_a = sum(p.numel() for p in model_p0a.parameters())
        n_params_b = sum(p.numel() for p in model_p0b.parameters())
        n_ipt_params = sum(p.numel() for p in si_b.ipt_collimator.parameters())
        self.assertEqual(n_params_b - n_params_a, n_ipt_params)
        self.assertGreater(n_ipt_params, 0)

        # 3. Copy all shared weights from P0-B into P0-A so only P0-B architectural delta remains
        shared_sd = {k: v for k, v in model_p0b.state_dict().items() if k in model_p0a.state_dict()}
        model_p0a.load_state_dict(shared_sd, strict=True)
        model_p0a.eval()
        model_p0b.eval()

        batch = make_synthetic_gen6_batch(
            batch_size=4,
            clusters_per_event=30,
            bars_per_event=24,
            device=dev,
            seed=123,
            scatter_cal_grid=True,
        )
        # Ensure active silicon and valid spectrometer hits across batch
        batch["has_si_obs"] = torch.ones((4,), dtype=torch.bool, device=dev)
        batch["spec_valid"][:, :3] = True

        with torch.no_grad():
            out_a = model_p0a(batch)
            out_b = model_p0b(batch)

        self.assertEqual(set(out_a.keys()), set(out_b.keys()))
        for k in ("logits7", "probs4", "v_pv_mm", "scale_pv_mm", "ipt_spec_stitched_feat"):
            self.assertEqual(tuple(out_a[k].shape), tuple(out_b[k].shape), msg=f"Shape mismatch on {k}")
            self.assertTrue(torch.isfinite(out_a[k]).all(), msg=f"Non-finite P0-A {k}")
            self.assertTrue(torch.isfinite(out_b[k]).all(), msg=f"Non-finite P0-B {k}")

        # P0-A outputs exact zeros for IPT collimator; P0-B produces non-zero fused IPT features
        self.assertEqual(float(out_a["ipt_spec_stitched_feat"].abs().max().cpu()), 0.0)
        self.assertGreater(float(out_b["ipt_spec_stitched_feat"].abs().max().cpu()), 0.0)

        # Forward outputs (vertex/scale & logits) MUST differ on identical inputs & shared weights
        vtx_diff = float((out_a["v_pv_mm"] - out_b["v_pv_mm"]).abs().max().cpu())
        scale_diff = float((out_a["scale_pv_mm"] - out_b["scale_pv_mm"]).abs().max().cpu())
        logits_diff = float((out_a["logits7"] - out_b["logits7"]).abs().max().cpu())
        self.assertGreater(vtx_diff + scale_diff, 1e-6)
        self.assertGreater(logits_diff, 1e-6)

    def test_legacy_billoir_150um_disables_ipt_and_outputs_zero_shapes(self) -> None:
        """Direct PinpointFullPixFrontend with legacy_billoir_150um disables ipt_collimator cleanly."""
        dev = self._test_device()
        fe = PinpointFullPixFrontend(
            d_si=64,
            n_blocks=2,
            n_trk_slots=16,
            n_vtx_slots=9,
            pixel_denoise_ssl_mode="static_mip_gate",
            vertex_kink_mode="legacy_billoir_150um",
        ).to(dev)
        self.assertAlmostEqual(fe.eff_floor_mm, 0.150, places=6)
        self.assertIsNone(fe.ipt_collimator)

        batch = make_synthetic_gen6_batch(
            batch_size=2,
            clusters_per_event=18,
            bars_per_event=16,
            device=dev,
            seed=99,
            scatter_cal_grid=True,
        )
        spec_out = {
            "spec_xyz_mm": torch.zeros((2, 8, 3), dtype=torch.float32, device=dev),
            "spec_dir": torch.tensor([[[0.0, 0.0, 1.0]]], dtype=torch.float32, device=dev).expand(2, 8, 3),
            "spec_qp": torch.full((2, 8), 0.01, dtype=torch.float32, device=dev),
            "spec_mask": torch.ones((2, 8), dtype=torch.bool, device=dev),
        }
        out = fe(batch, spec_out=spec_out)
        self.assertEqual(tuple(out["ipt_spec_stitched_feat"].shape), (2, 4, 8))
        self.assertEqual(tuple(out["ipt_spec_chi2"].shape), (2, 8))
        self.assertEqual(float(out["ipt_spec_stitched_feat"].abs().max().cpu()), 0.0)
        self.assertEqual(float(out["ipt_spec_chi2"].abs().max().cpu()), 0.0)

        loss = out["v_pv_mm"].pow(2).mean() + out["z_si_s"].pow(2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(loss))

    def test_silicon_death_cliff_guard_bias_neg10(self) -> None:
        """Stage 342(a): trk_exist_head.bias = -10.0 still yields trk_mask_sum > 0 on both Si encoders."""
        dev = self._test_device()
        batch = make_synthetic_gen6_batch(
            batch_size=2,
            clusters_per_event=24,
            bars_per_event=16,
            device=dev,
            seed=342,
            scatter_cal_grid=False,
        )
        batch["has_si_obs"] = torch.ones((2,), dtype=torch.bool, device=dev)

        si_clean = CleanDualSiEncoder(d_si=64, n_blocks=2, n_trk_slots=16, n_vtx_slots=9).to(dev)
        with torch.no_grad():
            si_clean.decoder.trk_exist_head.bias.fill_(-10.0)
        out_clean = si_clean(batch)
        clean_sum = out_clean["trk_mask"].sum(dim=1)
        self.assertTrue(bool((clean_sum > 0).all().cpu()), f"CleanDualSiEncoder collapsed: trk_mask_sum={clean_sum}")
        self.assertTrue(torch.isfinite(out_clean["z_si_s"]).all())
        self.assertTrue(torch.isfinite(out_clean["f30_si_logits7"]).all())

        si_full = PinpointFullPixFrontend(
            d_si=64,
            n_blocks=2,
            n_trk_slots=16,
            n_vtx_slots=9,
            pixel_denoise_ssl_mode="static_mip_gate",
            vertex_kink_mode="floorless_triplet_ndive2",
        ).to(dev)
        with torch.no_grad():
            si_full.triplet_gnn.trk_exist_head.bias.fill_(-10.0)
        out_full = si_full(batch)
        full_sum = out_full["trk_mask"].sum(dim=1)
        self.assertTrue(bool((full_sum > 0).all().cpu()), f"PinpointFullPixFrontend collapsed: trk_mask_sum={full_sum}")
        self.assertTrue(torch.isfinite(out_full["z_si_s"]).all())
        self.assertTrue(torch.isfinite(out_full["f30_si_logits7"]).all())

    def test_ndive_billoir_v2_any_t_false_zero_kink_shock(self) -> None:
        """Stage 342(b): NDIVEBilloirV2 with any_t=False emits exact max(|kink_slots_feat|) == 0.0."""
        dev = self._test_device()
        ndive = NDIVEBilloirV2(d_si=64, n_trk_slots=16, n_vtx_slots=9).to(dev)
        n_act, m_trk = 2, 16
        # Non-zero raw coordinates around z=-1650 mm that previously leaked into kink_slots_feat
        trk_state_0 = torch.zeros((n_act, m_trk, 5), dtype=torch.float64, device=dev)
        trk_state_0[..., 2] = -1650.0
        trk_logE = torch.zeros((n_act, m_trk, 2), dtype=torch.float64, device=dev)
        trk_logE[..., 0] = 3.5
        trk_logE[..., 1] = 0.3
        cov = torch.eye(2, dtype=torch.float64, device=dev).view(1, 1, 2, 2).expand(n_act, m_trk, 2, 2).clone() * 1e-4
        trk_mask_empty = torch.zeros((n_act, m_trk), dtype=torch.bool, device=dev)
        v_anchor = torch.tensor([[0.0, -12.0, -2950.0], [1.0, -10.0, -2800.0]], dtype=torch.float32, device=dev)

        out_empty = ndive(trk_state_0, trk_logE, cov, trk_mask_empty, v_anchor_mm=v_anchor)
        self.assertTrue(torch.isfinite(out_empty["kink_slots_feat"]).all())
        self.assertEqual(float(out_empty["kink_slots_feat"].abs().max().cpu()), 0.0)

        # Also check active tracks produce finite, bounded (no -1650 shock) kink features
        trk_mask_act = torch.zeros((n_act, m_trk), dtype=torch.bool, device=dev)
        trk_mask_act[:, :4] = True
        trk_state_0[:, :4, 0] = torch.linspace(-1.0, 1.0, 4, dtype=torch.float64, device=dev)
        trk_state_0[:, :4, 1] = -12.0
        trk_state_0[:, :4, 2] = -2900.0
        trk_state_0[:, :4, 3] = torch.linspace(-0.02, 0.02, 4, dtype=torch.float64, device=dev)
        out_act = ndive(trk_state_0, trk_logE, cov, trk_mask_act, v_anchor_mm=v_anchor)
        self.assertTrue(torch.isfinite(out_act["kink_slots_feat"]).all())
        self.assertLess(float(out_act["kink_slots_feat"].abs().max().cpu()), 50.0)

    def test_clean_global_gated_fusion_live_cal_grad_when_no_si(self) -> None:
        """Stage 342(c): CleanGlobalGatedFusion with has_si_obs=False (z_si=0) preserves live gradient into z_cal."""
        dev = self._test_device()
        torch.manual_seed(3421)
        bsz, n_p = 4, 16
        fusion = CleanGlobalGatedFusion(
            d_si=64,
            d_cal=64,
            d_spec=32,
            d_fuse=128,
            n_trk_slots=n_p,
            n_cal_subclusters=n_p,
            n_spec_slots=8,
            n_particle_slots=n_p,
            dropout=0.0,
        ).to(dev)

        si_out = {
            "trk_feat": torch.zeros((bsz, n_p, 64), dtype=torch.float32, device=dev),
            "trk_mask": torch.zeros((bsz, n_p), dtype=torch.bool, device=dev),
            "trk_state_0": torch.zeros((bsz, n_p, 5), dtype=torch.float32, device=dev),
            "trk_logE_post": torch.zeros((bsz, n_p, 2), dtype=torch.float32, device=dev),
            "trk_exist_prob": torch.zeros((bsz, n_p), dtype=torch.float32, device=dev),
        }
        cal_sub_feat = torch.randn((bsz, n_p, 64), dtype=torch.float32, device=dev, requires_grad=True)
        cal_out = {
            "cal_sub_feat": cal_sub_feat,
            "cal_sub_mask": torch.ones((bsz, n_p), dtype=torch.bool, device=dev),
            "cal_sub_xyz_mm": torch.randn((bsz, n_p, 3), dtype=torch.float32, device=dev) * 20.0,
            "cal_sub_e_mev": torch.full((bsz, n_p), 5000.0, dtype=torch.float32, device=dev),
        }
        spec_out = {
            "spec_feat": torch.zeros((bsz, 8, 32), dtype=torch.float32, device=dev),
            "spec_mask": torch.zeros((bsz, 8), dtype=torch.bool, device=dev),
        }
        has_si_obs = torch.zeros((bsz,), dtype=torch.bool, device=dev)

        out = fusion(si_out, cal_out, spec_out, has_si_obs)
        # Note: z_joint_shared and part_feat are RMSNorm-normalized (constant L2 norm), so test a directional objective!
        w_dir_z = torch.randn_like(out["z_joint_shared"])
        w_dir_p = torch.randn_like(out["part_feat"])
        loss = (out["z_joint_shared"] * w_dir_z).mean() + (out["part_feat"] * w_dir_p).mean()
        loss.backward()

        self.assertIsNotNone(cal_sub_feat.grad)
        assert cal_sub_feat.grad is not None
        self.assertTrue(torch.isfinite(cal_sub_feat.grad).all())
        self.assertGreater(float(cal_sub_feat.grad.abs().max().cpu()), 1e-4)

    def test_topodecay_reasoner_fp16_500x_stress_finite_and_nonconstant(self) -> None:
        """Stage 342(d): TopoDecayReasoner under CUDA fp16 500x input-norm stress is finite with non-constant z_iso/z_bulk."""
        dev = self._test_device()
        torch.manual_seed(3422)
        bsz, n_p, d_fuse = 8, 16, 128
        reasoner = TopoDecayReasoner(
            d_fuse=d_fuse,
            edge_dim=32,
            n_layers=2,
            n_heads=4,
            decay_equiv="mipart",
            decay_mode="topodecay_mipart",
            dropout=0.0,
        ).to(dev)

        part_feat = (torch.randn((bsz, n_p, d_fuse), dtype=torch.float32, device=dev) * 500.0).detach().requires_grad_(True)
        part_dir = torch.nn.functional.normalize(
            torch.cat(
                [
                    torch.randn((bsz, n_p, 2), dtype=torch.float32, device=dev) * 0.1,
                    torch.ones((bsz, n_p, 1), dtype=torch.float32, device=dev),
                ],
                dim=-1,
            ),
            dim=-1,
        )
        part_e = torch.rand((bsz, n_p), dtype=torch.float32, device=dev) * 80.0 + 5.0
        part_p4 = torch.cat([part_e.unsqueeze(-1), part_e.unsqueeze(-1) * part_dir], dim=-1)
        part_xyz = torch.randn((bsz, n_p, 3), dtype=torch.float32, device=dev) * 25.0
        part_xyz[..., 2] = -2500.0 + torch.linspace(0.0, 200.0, n_p, device=dev).view(1, n_p)
        part_dict = {
            "part_feat": part_feat,
            "part_p4_gev": part_p4,
            "part_xyz_mm": part_xyz,
            "part_dir": part_dir,
            "part_charge": torch.tanh(torch.randn((bsz, n_p), dtype=torch.float32, device=dev)),
            "part_mask": torch.ones((bsz, n_p), dtype=torch.bool, device=dev),
        }
        vtx_dict = {"v_pv_mm": torch.tensor([[0.0, -12.0, -2600.0]], dtype=torch.float32, device=dev).expand(bsz, 3)}
        cal_out = {"cal_sub_e_mev": torch.full((bsz, n_p), 5000.0, dtype=torch.float32, device=dev)}
        spec_out = {"spec_mask": torch.zeros((bsz, 8), dtype=torch.bool, device=dev)}

        use_fp16 = dev.type == "cuda"
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_fp16):
            out = reasoner(part_dict, vtx_dict, cal_out, spec_out)
            loss = out["z_iso"].float().pow(2).mean() + out["z_bulk"].float().pow(2).mean() + out["z_kin"].float().pow(2).mean()
        loss.backward()

        for key in ("z_iso", "z_bulk", "z_kin", "true_lcag_logits", "orth_penalty", "ultrametric_penalty"):
            self.assertTrue(torch.isfinite(out[key]).all(), f"Non-finite TopoDecayReasoner output {key}")
        self.assertIsNotNone(part_feat.grad)
        assert part_feat.grad is not None
        self.assertTrue(torch.isfinite(part_feat.grad).all(), "Non-finite TopoDecayReasoner grad under fp16 500x stress")

        z_iso_std = float(out["z_iso"].detach().float().std(dim=0).mean().cpu())
        z_bulk_std = float(out["z_bulk"].detach().float().std(dim=0).mean().cpu())
        self.assertGreater(z_iso_std, 0.1, f"z_iso collapsed to constant: std={z_iso_std}")
        self.assertGreater(z_bulk_std, 0.1, f"z_bulk collapsed to constant: std={z_bulk_std}")

    def test_spectrometer_multitrack_exact_100gev_and_ghost_os_dimuon(self) -> None:
        """Audit v2 (#300 B1/M2/m1): exact 100 GeV sagitta momentum, greedy ghost-resistant OS dimuon, 95mm bore & 2400 GeV clamp."""
        dev = self._test_device()
        # Batch of 4 events:
        #   0: single exact 100.0 GeV mu+ (sy = -SAGITTA_CONST_GEV_MM / 100.0)
        #   1: OS dimuon A (dx=0.0, mu+, 100 GeV) + C (dx=0.4, mu-, 100 GeV) + conflicting ghost B (dx=0.2 sharing st1_A & st2_C)
        #   2: zero-sagitta track (sy = 0.0 -> clamped to 2400.0 GeV, not 5000.0 GeV)
        #   3: out-of-bore hits at r = 96.5 mm (outside IN_BORE_R_MAX_MM = 95.0 mm)
        bsz, n_slots = 4, 32
        xy = torch.zeros((bsz, n_slots, 2), dtype=torch.float32, device=dev)
        st = torch.zeros((bsz, n_slots), dtype=torch.int64, device=dev)
        val = torch.zeros((bsz, n_slots), dtype=torch.bool, device=dev)

        sy_100 = float(SAGITTA_CONST_GEV_MM) / 100.0  # 1.008202 mm

        # Event 0: exact 100 GeV mu+ inside bore (bore center (0, -10))
        xy[0, 0] = torch.tensor([0.0, -10.0], device=dev)
        xy[0, 1] = torch.tensor([0.0, -10.0 - sy_100], device=dev)
        xy[0, 2] = torch.tensor([0.0, -10.0], device=dev)
        st[0, :3] = torch.tensor([0, 1, 2], device=dev)
        val[0, :3] = True

        # Event 1: disjoint OS dimuon A (mu+) & C (mu-) + rejected ghost B sharing st1_A & st2_C
        # A: st0=(0,-10), st1=(0,-10-sy_100), st2=(0,-10) -> dx=0.0, sy=-sy_100 (100 GeV)
        # B: st0=(-15.4,-10) pairs with st1_A & st2_C -> x1_pred=-0.2, dx=0.2, sy=-sy_100 (conflicts A on st1)
        # C: st0=(15.0,-10), st1=(15.4,-10+sy_100), st2=(15.0,-10) -> dx=0.4, sy=+sy_100 (100 GeV)
        ev1_hits = [
            (0, 0.0, -10.0),          # st0_A
            (1, 0.0, -10.0 - sy_100), # st1_A
            (2, 0.0, -10.0),          # st2_A
            (0, -15.4, -10.0),        # st0_B (ghost)
            (0, 15.0, -10.0),         # st0_C
            (1, 15.4, -10.0 + sy_100),# st1_C
            (2, 15.0, -10.0),         # st2_C
        ]
        for idx, (s_id, x_v, y_v) in enumerate(ev1_hits):
            xy[1, idx] = torch.tensor([x_v, y_v], device=dev)
            st[1, idx] = s_id
            val[1, idx] = True

        # Event 2: straight 0-sagitta track inside bore -> p clamped at 2400.0 GeV
        xy[2, 0] = torch.tensor([5.0, -10.0], device=dev)
        xy[2, 1] = torch.tensor([5.0, -10.0], device=dev)
        xy[2, 2] = torch.tensor([5.0, -10.0], device=dev)
        st[2, :3] = torch.tensor([0, 1, 2], device=dev)
        val[2, :3] = True

        # Event 3: hits at r = 96.5 mm (> 95.0 mm IN_BORE_R_MAX_MM)
        xy[3, 0] = torch.tensor([96.5, -10.0], device=dev)
        xy[3, 1] = torch.tensor([96.5, -10.0], device=dev)
        xy[3, 2] = torch.tensor([96.5, -10.0], device=dev)
        st[3, :3] = torch.tensor([0, 1, 2], device=dev)
        val[3, :3] = True

        feat = CleanSmearedSpectrometerEncoder.extract_multitrack_features_fp32(xy, st, val).cpu()
        self.assertEqual(tuple(feat.shape), (bsz, 4))
        self.assertTrue(torch.isfinite(feat).all())

        # Event 0: exact 100.0 GeV (+-0.5 GeV), 1 track, no OS dimuon
        n_trk_0 = float(torch.expm1(feat[0, 0]))
        p_sum_0 = float(torch.expm1(feat[0, 2]))
        self.assertAlmostEqual(n_trk_0, 1.0, places=4)
        self.assertEqual(float(feat[0, 1]), 0.0)
        self.assertAlmostEqual(p_sum_0, 100.0, delta=0.5)
        self.assertAlmostEqual(float(feat[0, 3]), 1.0, places=5)

        # Event 1: n_inbore_tracks == 2, has_os_dimuon == 1, p_sum == 200.0 GeV (+-1.0 GeV)
        n_trk_1 = float(torch.expm1(feat[1, 0]))
        p_sum_1 = float(torch.expm1(feat[1, 2]))
        self.assertAlmostEqual(n_trk_1, 2.0, places=4, msg=f"Ghost blocked valid OS track: n_trk={n_trk_1}")
        self.assertEqual(float(feat[1, 1]), 1.0, msg="OS dimuon flag lost due to ghost conflict!")
        self.assertAlmostEqual(p_sum_1, 200.0, delta=1.0)

        # Event 2: 0-sagitta clamped to 2400.0 GeV (matching digitizer_and_stress.py)
        p_sum_2 = float(torch.expm1(feat[2, 2]))
        self.assertAlmostEqual(p_sum_2, 2400.0, delta=1.0)

        # Event 3: r = 96.5 mm excluded by IN_BORE_R_MAX_MM = 95.0 mm
        self.assertAlmostEqual(float(torch.expm1(feat[3, 0])), 0.0, places=5)
        self.assertAlmostEqual(float(feat[3, 3]), 0.0, places=5)

    def test_silicon_clean_ev_cnt_dark_noise_and_healthy_one_track_guard(self) -> None:
        """Audit v2 (#300 M1): (1 clean + 5 dark) yields 0 tracks AND healthy 1-track event keeps 1 track (not 8)."""
        dev = self._test_device()
        torch.manual_seed(3430)

        # Build a 5-event batch with exact (clean, dark) cluster counts: [(0,0), (1,0), (0,5), (1,5), (6,2)]
        spec_counts = [(0, 0), (1, 0), (0, 5), (1, 5), (6, 2)]
        bsz = len(spec_counts)
        base = make_synthetic_gen6_batch(
            batch_size=bsz,
            clusters_per_event=2,
            bars_per_event=16,
            device=dev,
            seed=3430,
            scatter_cal_grid=False,
        )
        planes, cols, rows, morphs = [], [], [], []
        ptrs = [0]
        for ev_i, (n_clean, n_dark) in enumerate(spec_counts):
            for j in range(n_clean):
                planes.append(j % 6)
                cols.append(6000 + j * 10 + ev_i * 5)
                rows.append(4000 + j * 10)
                m = [1.0, 1.0, 0.0, 0.0, 0.0, 1.5, 1.0, float((1 & 0x1F) | ((1 & 0x07) << 5))]
                morphs.append(m)
            for j in range(n_dark):
                planes.append((j + 3) % 15)
                cols.append(1000 + j * 100)
                rows.append(1000 + j * 100)
                # Single-pixel dark noise: n_pix=1, edep_mip=0.05 < 0.24
                m = [1.0, 1.0, 0.0, 0.0, 0.0, 0.05, 1.0, float((1 & 0x1F) | ((1 & 0x07) << 5))]
                morphs.append(m)
            ptrs.append(len(planes))

        batch = dict(base)
        batch["batch_cl_ptr"] = torch.tensor(ptrs, dtype=torch.int64, device=dev)
        batch["cl_plane"] = torch.tensor(planes, dtype=torch.uint8, device=dev)
        batch["cl_peak_col"] = torch.tensor(cols, dtype=torch.uint16, device=dev)
        batch["cl_peak_row"] = torch.tensor(rows, dtype=torch.uint16, device=dev)
        batch["cl_morph_feat"] = torch.tensor(morphs, dtype=torch.float32, device=dev)
        batch["raw_subpix_rcq"] = torch.empty((0, 3), dtype=torch.float32, device=dev)
        batch["ev_raw_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
        batch["has_si_obs"] = torch.ones((bsz,), dtype=torch.bool, device=dev)

        si_clean = CleanDualSiEncoder(d_si=64, n_blocks=2, n_trk_slots=16, n_vtx_slots=9).to(dev)
        si_full = PinpointFullPixFrontend(
            d_si=64,
            n_blocks=2,
            n_trk_slots=16,
            n_vtx_slots=9,
            pixel_denoise_ssl_mode="static_mip_gate",
            vertex_kink_mode="floorless_triplet_ndive2",
        ).to(dev)

        for name, enc, exist_head in (
            ("CleanDualSiEncoder", si_clean, si_clean.decoder.trk_exist_head),
            ("PinpointFullPixFrontend", si_full, si_full.triplet_gnn.trk_exist_head),
        ):
            # 1. Death-cliff collapsed bias=-15: (0,0), (1,0), (0,5), (1,5) MUST yield 0 tracks;
            #    (6,2) yields 1..3 tracks (capped by clean_ev_cnt // 2 = 3, NOT 8!)
            with torch.no_grad():
                exist_head.bias.fill_(-15.0)
                out_col = enc(batch)
            sums = out_col["trk_mask"].sum(dim=1).cpu().tolist()
            self.assertEqual(sums[:4], [0, 0, 0, 0], f"{name}: dark noise fabricated tracks: {sums}")
            self.assertGreaterEqual(sums[4], 1, f"{name}: collapsed 6-clean event lost all tracks: {sums}")
            self.assertLessEqual(sums[4], 3, f"{name}: fallback exceeded clean_ev_cnt//2=3 cap: {sums}")

            # 2. Healthy converged 1-track event: slot 0 active (logit +10), slots 1..15 inactive (logit -10)
            #    MUST keep exactly 1 track (NOT inflated to 8!) while (1 clean + 5 dark) stays 0!
            def _one_track_hook(_mod: torch.nn.Module, _inp: tuple[torch.Tensor, ...], out_t: torch.Tensor) -> torch.Tensor:
                res = torch.full_like(out_t, -10.0)
                res[:, 0, ...] = 10.0
                return res

            h = exist_head.register_forward_hook(_one_track_hook)
            try:
                with torch.no_grad():
                    out_1t = enc(batch)
            finally:
                h.remove()
            sums_1t = out_1t["trk_mask"].sum(dim=1).cpu().tolist()
            self.assertEqual(sums_1t[:4], [0, 0, 0, 0], f"{name}: <=1 clean event yielded tracks: {sums_1t}")
            self.assertEqual(sums_1t[4], 1, f"{name}: healthy 1-track event inflated to {sums_1t[4]}!")

    def test_clean_global_gated_fusion_pads_short_cal_and_topodecay_masks_invalid_q(self) -> None:
        """Audit v2 (#300 m2/m3): CleanGlobalGatedFusion pads n_cal < n_particle_slots & TopoDecay masks invalid q_score."""
        dev = self._test_device()
        torch.manual_seed(3431)
        bsz, n_p, n_cal = 2, 16, 10
        fusion = CleanGlobalGatedFusion(
            d_si=64,
            d_cal=64,
            d_spec=32,
            d_fuse=128,
            n_trk_slots=n_p,
            n_cal_subclusters=n_p,
            n_spec_slots=8,
            n_particle_slots=n_p,
            dropout=0.0,
        ).to(dev)
        si_out = {
            "trk_feat": torch.randn((bsz, n_p, 64), device=dev),
            "trk_mask": torch.ones((bsz, n_p), dtype=torch.bool, device=dev),
            "trk_state_0": torch.zeros((bsz, n_p, 5), device=dev),
            "trk_logE_post": torch.zeros((bsz, n_p, 2), device=dev),
            "trk_exist_prob": torch.full((bsz, n_p), 0.8, device=dev),
        }
        cal_out = {
            "cal_sub_feat": torch.randn((bsz, n_cal, 64), device=dev),
            "cal_sub_mask": torch.ones((bsz, n_cal), dtype=torch.bool, device=dev),
            "cal_sub_xyz_mm": torch.randn((bsz, n_cal, 3), device=dev) * 20.0,
            "cal_sub_e_mev": torch.full((bsz, n_cal), 5000.0, device=dev),
        }
        spec_out = {
            "spec_feat": torch.zeros((bsz, 8, 32), device=dev),
            "spec_mask": torch.zeros((bsz, 8), dtype=torch.bool, device=dev),
        }
        f_out = fusion(si_out, cal_out, spec_out, torch.ones((bsz,), dtype=torch.bool, device=dev))
        self.assertEqual(tuple(f_out["part_feat"].shape), (bsz, n_p, 128))
        self.assertTrue(torch.isfinite(f_out["part_feat"]).all())

        # TopoDecay with negative iso_query scores & partially/fully masked slots
        reasoner = TopoDecayReasoner(
            d_fuse=128, edge_dim=32, n_layers=1, n_heads=4, dropout=0.0
        ).to(dev)
        part_mask = torch.zeros((bsz, n_p), dtype=torch.bool, device=dev)
        part_mask[0, :3] = True  # event 0: 3 valid slots with q_score=-12; event 1: 0 valid slots
        part_dict = {
            "part_feat": f_out["part_feat"].detach().requires_grad_(True),
            "part_p4_gev": f_out["part_p4_gev"].detach(),
            "part_xyz_mm": f_out["part_xyz_mm"].detach(),
            "part_dir": f_out["part_dir"].detach(),
            "part_charge": f_out["part_charge"].detach(),
            "part_mask": part_mask,
        }
        h_q = reasoner.iso_query.register_forward_hook(lambda _m, _i, o: o * 0.0 - 12.0)
        try:
            t_out = reasoner(
                part_dict,
                {"v_pv_mm": torch.tensor([[0.0, -12.0, -2600.0]], device=dev).expand(bsz, 3)},
                {"cal_sub_e_mev": torch.full((bsz, n_p), 5000.0, device=dev)},
                spec_out,
            )
        finally:
            h_q.remove()
        loss = t_out["z_iso"].pow(2).mean() + t_out["z_bulk"].pow(2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(t_out["z_iso"]).all())
        self.assertTrue(torch.isfinite(part_dict["part_feat"].grad).all())


if __name__ == "__main__":
    unittest.main()
