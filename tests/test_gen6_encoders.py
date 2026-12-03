"""Unit tests for Gen6 silicon full-pixel encoders & Pilot P0-A vs P0-B causal isolation."""

from __future__ import annotations

from pathlib import Path
import unittest

import torch

from analysis.flavour.gen6.config import load_gen6_yaml_bundle
from analysis.flavour.gen6.data_pipeline import make_synthetic_gen6_batch
from analysis.flavour.gen6.encoders.silicon_fullpix import IPTSpecCollimator, PinpointFullPixFrontend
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


if __name__ == "__main__":
    unittest.main()
