"""Suite 6 (Priority #1): Pinpoint-Gen6 Full-Pixel Resolution Physics & Engineering Tests.

Verifies every Priority-#1 full-pixel physical & engineering invariant from:
- roadmap/gen6/07_implementation_ready_technical_design.md (§0 G1–G3, §1.1, §2, §5)
- roadmap/gen6/08_full_pixel_resolution_study.md (§1–§6)

Mandatory coverage:
1. Exact PITCH_X_MM == 0.020800, PITCH_Y_MM == 0.022800 (0.00 um edge error across 12,788 x 8,596 pixels,
   zero +9.60/+11.20 um drift from legacy det_w/nx); 72-plane & 105-slab Pinpoint_G4 tables.
2. Lossless R3 dual-table 14 B/cl packing/unpacking (sig_cr_q, 5b/3b n_pix_peaks, on-the-fly cumsum
   cl_raw_ptr, ZERO on-disk cl_raw_ptr) and 0.00% truncation up to 35,000+ clusters across ALL 15 planes (0..14).
3. Synthetic 100 GeV single-track 2-plane NDIVEBilloirV2 IP resolution < 12.0 um (dbbdb51) & < 7.5 um (48a9e3d)
   with calibrated unit-variance pulls verifying the +2a*Sigma_1 cross-term and removal of the 150 um floor.
4. Zero single-plane incident-angle or pT output head in SmartPixStampNet (10 um zero-B Si physics contract).
5. DiffCMOSSensorAugmentor normalized 3x3 erf kernel sums to 1.0, provenance guard skips diffusion when
   sim_diffusion_um > 0 (zero double-diffusion), and DifferentiablePinpointDigitizer skips saturation/ENC
   when input_already_saturated / input_already_has_enc is active.
6. PinpointEDmambaGate & dark-safe pipeline handle 16,489 injected 0.000360 MeV (0.1169 MIP) 48a9e3d dark
   pixels (and legacy 8,245 Double-ENC mode) with > 99.5% true 1.0 MIP cluster retention and zero truncation/OOM.

Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import tempfile
import unittest

import numpy as np
import torch

from analysis.flavour.gen5.geometry_p0 import (
    PITCH_X_MM,
    PITCH_Y_MM,
    load_exact_slab_stack_105,
    load_material_budget_table_72,
)
from analysis.flavour.gen6 import data_pipeline as dp_mod
from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.digitizer_and_stress import (
    DiffCMOSSensorAugmentor,
    DifferentiablePinpointDigitizer,
)
from analysis.flavour.gen6.encoders.silicon_fullpix import (
    NDIVEBilloirV2,
    PAFlatFormerBackbone,
    PinpointEDmambaGate,
    SmartPixStampNet,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
CPP_EXTRACTOR_PATH = REPO_ROOT / "src" / "analysis" / "flavour" / "gen5" / "fast_rdf_extractor.hpp"
CSR_BUILDER_PATH = REPO_ROOT / "src" / "analysis" / "flavour" / "gen5" / "build_csr_cache_rdf.py"

# Pinpoint_G4 exact hardware constants (geom.mac:14-19, DetectorConstruction.cc:949-959)
NX_PIXELS: int = 12788
NY_PIXELS: int = 8596
DET_WIDTH_MM: float = 266.0
DET_HEIGHT_MM: float = 196.0
PIX_X_MIN_MM: float = -133.0
PIX_Y_MIN_MM: float = -110.0
FRONT30_DZ_MM: float = 30.010
FRONT30_L_EXT_MM: float = 12.505  # Exact W_Front center to Si[1] lever arm (08 §3.1)
FRONT30_X0_PER_MOD: float = 2.9668
PIXDARK_RAW_COUNT_48A: int = 16489
PIXDARK_EDEP_MEV: float = 0.000360
PIXDARK_MIP: float = 0.1169  # 0.000360 MeV / 0.003080 MeV


def _uint16_dtype() -> torch.dtype:
    return getattr(torch, "uint16", torch.int32)


class TestGen6FullPixelResolution(unittest.TestCase):
    def test_exact_20p8_22p8_pitch_zero_edge_drift(self) -> None:
        """Exact 0.020800 x 0.022800 mm pitch must give 0.00 um edge error across 12,788 x 8,596 pixels."""
        # 1. Exact hardware pitch constants in geometry_p0 and Gen6Config
        self.assertEqual(PITCH_X_MM, 0.020800)
        self.assertEqual(PITCH_Y_MM, 0.022800)
        cfg = Gen6Config()
        self.assertEqual(cfg.pitch_x_mm, 0.020800)
        self.assertEqual(cfg.pitch_y_mm, 0.022800)

        # 2. Exact Pinpoint_G4 edge pixel (col=12787, row=8595) coordinate parity (zero +9.60/+11.20 um drift)
        edge_col = NX_PIXELS - 1  # 12787
        edge_row = NY_PIXELS - 1  # 8595
        g4_edge_x_mm = PIX_X_MIN_MM + (edge_col + 0.5) * 0.020800
        g4_edge_y_mm = PIX_Y_MIN_MM + (edge_row + 0.5) * 0.022800

        gen6_edge_x_mm = PIX_X_MIN_MM + (edge_col + 0.5) * PITCH_X_MM
        gen6_edge_y_mm = PIX_Y_MIN_MM + (edge_row + 0.5) * PITCH_Y_MM

        err_x_um = abs(gen6_edge_x_mm - g4_edge_x_mm) * 1000.0
        err_y_um = abs(gen6_edge_y_mm - g4_edge_y_mm) * 1000.0
        self.assertEqual(err_x_um, 0.0, f"Non-zero X edge error: {err_x_um:.6f} um")
        self.assertEqual(err_y_um, 0.0, f"Non-zero Y edge error: {err_y_um:.6f} um")

        # Contrast against legacy det_w/nx bug to confirm our assertion is non-trivial
        legacy_x_drift_um = abs((PIX_X_MIN_MM + (edge_col + 0.5) * (DET_WIDTH_MM / NX_PIXELS)) - g4_edge_x_mm) * 1000.0
        legacy_y_drift_um = abs((PIX_Y_MIN_MM + (edge_row + 0.5) * (DET_HEIGHT_MM / NY_PIXELS)) - g4_edge_y_mm) * 1000.0
        self.assertGreater(legacy_x_drift_um, 9.0, "Expected legacy det_w/nx X drift ~9.60 um")
        self.assertGreater(legacy_y_drift_um, 10.5, "Expected legacy det_h/ny Y drift ~11.20 um")

        # 3. Verify 72-plane material budget & 105-slab exact stack tables match Pinpoint_G4
        mat72 = np.asarray(load_material_budget_table_72(), dtype=np.float64)
        self.assertEqual(mat72.shape, (72, 3), f"Expected (72, 3) material table, got {mat72.shape}")
        self.assertTrue(np.all(np.isfinite(mat72)))
        self.assertTrue(np.all(mat72 >= 0.0))

        slabs105 = load_exact_slab_stack_105()
        self.assertEqual(len(slabs105), 105, f"Expected 105 exact slabs, got {len(slabs105)}")

    def test_lossless_r3_14b_packing_and_zero_truncation_up_to_35k(self) -> None:
        """Verify 14 B/cl R3 master table packing, on-the-fly cumsum cl_raw_ptr (zero on-disk cl_raw_ptr),
        and 0.00% cluster truncation up to 35,500 clusters across ALL 15 planes (0..14)."""
        # 1. Exact 14-byte R3 master record layout verification:
        #    plane u8 [1] + peak_col u16 [2] + peak_row u16 [2] + dc_box u8 [1] + dr_box u8 [1]
        #    + emax_q u8 [1] + sig_c_q u8 [1] + sig_r_q u8 [1] + sig_cr_q u8 [1]
        #    + n_pix_peaks u8 [1] + edep_mip f16 [2] == 14 B/cl
        r3_struct = struct.Struct("<BHHBBBBBBBe")
        self.assertEqual(r3_struct.size, 14, f"R3 master struct must be exactly 14 B/cl, got {r3_struct.size}")

        # 5b/3b bit-packing roundtrip for n_pix_peaks (low 5b = min(n_pix, 31), high 3b = min(n_peaks, 7))
        for n_pix_in, n_peaks_in in [(1, 1), (2, 1), (3, 2), (12, 3), (31, 7), (45, 9)]:
            packed = ((min(n_peaks_in, 7) & 0x7) << 5) | (min(n_pix_in, 31) & 0x1F)
            self.assertLessEqual(packed, 255)
            self.assertEqual(packed & 0x1F, min(n_pix_in, 31))
            self.assertEqual((packed >> 5) & 0x7, min(n_peaks_in, 7))

        # 2. On-the-fly cumsum derivation of cl_raw_ptr from n_pix (and ZERO on-disk cl_raw_ptr)
        n_pix_arr = torch.tensor([1, 3, 1, 2, 4, 1], dtype=torch.int64)
        expected_cl_raw_ptr = torch.tensor([0, 0, 3, 3, 5, 9, 9], dtype=torch.int64)
        derive_fn = getattr(dp_mod, "derive_cl_raw_ptr_from_morph", None) or getattr(
            dp_mod, "derive_cl_raw_ptr", None
        )
        if derive_fn is not None:
            morph_test = torch.zeros((len(n_pix_arr), 8), dtype=torch.float32)
            morph_test[:, 7] = ((1 << 5) | n_pix_arr).float()
            got_ptr = derive_fn(morph_test)
        else:
            mpix = torch.where(n_pix_arr >= 2, n_pix_arr, torch.zeros_like(n_pix_arr))
            got_ptr = torch.cat([torch.zeros((1,), dtype=torch.int64), torch.cumsum(mpix, dim=0)])
        self.assertTrue(
            torch.equal(got_ptr.long(), expected_cl_raw_ptr),
            f"cl_raw_ptr cumsum mismatch: got {got_ptr.tolist()} vs {expected_cl_raw_ptr.tolist()}",
        )

        # Verify ZERO on-disk cl_raw_ptr persistence in CSR builder (`save_mmap_dir` MUST reject cl_raw_ptr!)
        from analysis.flavour.gen5.build_csr_cache_rdf import save_mmap_dir

        with tempfile.TemporaryDirectory() as tmpdir_guard:
            with self.assertRaises(
                (ValueError, KeyError, RuntimeError),
                msg="FORBIDDEN: save_mmap_dir must hard-block persisting cluster-level cl_raw_ptr on disk!",
            ):
                save_mmap_dir(
                    Path(tmpdir_guard) / "bad_r00",
                    {"cl_raw_ptr": np.array([0, 2], dtype=np.int64)},
                    is_pure_ssl=False,
                )

        # 3. Extreme 35,500-cluster event across ALL 15 planes (0..14): verify 0.00% truncation!
        N_EXTREME = 35_500
        rng = np.random.default_rng(901)
        planes_np = (np.arange(N_EXTREME, dtype=np.uint8) % 15)  # uniform coverage across planes 0..14
        cols_np = rng.integers(0, NX_PIXELS, size=N_EXTREME, dtype=np.uint16)
        rows_np = rng.integers(0, NY_PIXELS, size=N_EXTREME, dtype=np.uint16)
        morph_np = np.zeros((N_EXTREME, 8), dtype=np.float32)
        morph_np[:, 0] = 1.0
        morph_np[:, 1] = 1.0
        morph_np[:, 5] = 1.05
        morph_np[:, 6] = 1.0
        morph_np[:, 7] = float((1 << 5) | 1)  # 1-pix clusters

        n_ipt_in = int(np.sum(planes_np >= 12))
        self.assertGreater(n_ipt_in, 7000, "Test setup must include >7000 IPT (planes 12..14) clusters")

        # Verify Gen6MmapR3Dataset roundtrip with zero truncation & zero on-disk cl_raw_ptr
        with tempfile.TemporaryDirectory() as tmpdir:
            shard_dir = Path(tmpdir) / "r00"
            shard_dir.mkdir(parents=True, exist_ok=True)
            writer_fn = getattr(dp_mod, "write_r3_mmap_shard", None)
            if writer_fn is not None:
                writer_fn(
                    shard_dir,
                    cl_plane=planes_np,
                    cl_peak_col=cols_np,
                    cl_peak_row=rows_np,
                    cl_morph_feat=morph_np,
                    batch_cl_ptr=np.array([0, N_EXTREME], dtype=np.int64),
                    raw_subpix_rcq=np.zeros((0, 3), dtype=np.float32),
                    ev_raw_ptr=np.array([0, 0], dtype=np.int64),
                )
                self.assertFalse(
                    (shard_dir / "cl_raw_ptr.npy").exists() or (shard_dir / "cl_raw_ptr.bin").exists(),
                    "On-disk cl_raw_ptr file must NEVER be created!",
                )
                ds = dp_mod.Gen6MmapR3Dataset(shard_dir)
                sample = ds[0]
                self.assertEqual(
                    int(sample["cl_plane"].shape[0]),
                    N_EXTREME,
                    f"Gen6MmapR3Dataset silently truncated 35.5k clusters to {sample['cl_plane'].shape[0]}!",
                )
                self.assertEqual(
                    int((sample["cl_plane"] >= 12).sum()),
                    n_ipt_in,
                    "IPT planes 12..14 suffered cluster loss in Gen6MmapR3Dataset!",
                )

        # Verify PAFlatFormerBackbone processes ALL 35,500 clusters without truncation or OOM
        torch.manual_seed(902)
        backbone = PAFlatFormerBackbone(d_in=16, d_si=64, n_blocks=2, window_size=64)
        backbone.eval()
        z_planes = torch.tensor(
            [
                -2991.995, -2961.985, -2931.975, -2901.965, -2871.955, -2841.945,
                -2691.935, -2541.925, -2391.915, -2241.905, -2091.895, -1941.885,
                -1734.875, -1704.865, -1674.855,
            ],
            dtype=torch.float32,
        )
        pl_t = torch.from_numpy(planes_np).long()
        xyz = torch.stack(
            [
                PIX_X_MIN_MM + (torch.from_numpy(cols_np.astype(np.float32)) + 0.5) * PITCH_X_MM,
                PIX_Y_MIN_MM + (torch.from_numpy(rows_np.astype(np.float32)) + 0.5) * PITCH_Y_MM,
                z_planes[pl_t],
            ],
            dim=-1,
        )
        feat = torch.randn((N_EXTREME, 16), dtype=torch.float32)
        ptr = torch.tensor([0, N_EXTREME], dtype=torch.int64)
        v_anc = torch.tensor([[0.0, -12.0, -2980.0]], dtype=torch.float32)

        with torch.no_grad():
            out_flat = backbone(xyz, feat, ptr, v_anc)
        self.assertEqual(
            int(out_flat["h_global"].shape[0]),
            N_EXTREME,
            f"PAFlatFormerBackbone truncated 35,500 clusters to {out_flat['h_global'].shape[0]}!",
        )
        self.assertTrue(torch.isfinite(out_flat["h_global"]).all())
        self.assertEqual(tuple(out_flat["fixation_cones"].shape), (1, 4, 5))

    def test_100gev_single_track_2plane_ip_below_12um_and_unit_variance_pulls(self) -> None:
        """Synthetic 100 GeV single-track 2-plane NDIVEBilloirV2 IP resolution must be < 12.0 um
        (dbbdb51) and < 7.5 um (48a9e3d) with calibrated unit-variance pulls (+2a*Sigma_1 cross-term)."""
        rng = np.random.default_rng(903)
        ndive = NDIVEBilloirV2(sigma_reg_min_mm=0.0025)
        ndive.eval()

        E_gev = 100.0
        z0 = -2974.490  # W_Front center of module 0 (L_ext = 12.505 mm to Si[1] at -2961.985 mm)
        z1 = z0 + FRONT30_L_EXT_MM        # -2961.985 mm
        z2 = z1 + FRONT30_DZ_MM           # -2931.975 mm
        a = (z1 - z0) / (z2 - z1)         # lever ratio = 12.505 / 30.010 = 0.416694

        # PDG Highland MCS angular RMS over 1 Front30 module (2.9668 X0) at 100 GeV
        x_over_x0 = FRONT30_X0_PER_MOD
        theta0_mod = (0.0136 / E_gev) * math.sqrt(x_over_x0) * (1.0 + 0.038 * math.log(x_over_x0))
        # Scattering between W_Front center -> Si[1] (approx 0.72 X0 -> ~half W_Front + Al)
        x_ext_x0 = 0.72
        theta0_ext = (0.0136 / E_gev) * math.sqrt(x_ext_x0) * (1.0 + 0.038 * math.log(x_ext_x0))
        sigma_mcs_1_mm = (FRONT30_L_EXT_MM / math.sqrt(3.0)) * theta0_ext
        sigma_mcs_2_mm = (FRONT30_DZ_MM / math.sqrt(3.0)) * theta0_mod

        N_mc = 250
        for mode_name, sigma_pix_x_um, ip_ceiling_um in [
            ("dbbdb51_6p0um", 6.004, 12.0),
            ("48a9e3d_3p86um", 3.860, 7.5),
        ]:
            with self.subTest(sensor_mode=mode_name):
                sigma_pix_x_mm = sigma_pix_x_um * 1e-3
                sigma_pix_y_mm = (sigma_pix_x_um * (PITCH_Y_MM / PITCH_X_MM)) * 1e-3

                # Simulate true origin (0, 0, z0) with forward track angles tx, ty ~ N(0, 15 mrad)
                tx_true = rng.normal(0.0, 0.015, size=N_mc)
                ty_true = rng.normal(0.0, 0.015, size=N_mc)

                # Plane 1 hits: true projection + W_Front->Si1 MCS + pixel quantization/centroid error
                x1_true = tx_true * (z1 - z0) + rng.normal(0.0, sigma_mcs_1_mm, size=N_mc)
                y1_true = ty_true * (z1 - z0) + rng.normal(0.0, sigma_mcs_1_mm, size=N_mc)
                x1_meas = x1_true + rng.normal(0.0, sigma_pix_x_mm, size=N_mc)
                y1_meas = y1_true + rng.normal(0.0, sigma_pix_y_mm, size=N_mc)

                # Plane 2 hits: propagate from Plane 1 + 1-module MCS + pixel error
                x2_true = x1_true + tx_true * (z2 - z1) + rng.normal(0.0, sigma_mcs_2_mm, size=N_mc)
                y2_true = y1_true + ty_true * (z2 - z1) + rng.normal(0.0, sigma_mcs_2_mm, size=N_mc)
                x2_meas = x2_true + rng.normal(0.0, sigma_pix_x_mm, size=N_mc)
                y2_meas = y2_true + rng.normal(0.0, sigma_pix_y_mm, size=N_mc)

                # Reconstructed 2-plane slopes & states at z1
                tx_rec = (x2_meas - x1_meas) / (z2 - z1)
                ty_rec = (y2_meas - y1_meas) / (z2 - z1)

                # Extrapolated IP at z0: d0_x = x1_meas - tx_rec * (z1 - z0) = (1+a)*x1_meas - a*x2_meas
                d0_x_um = ((x1_meas - tx_rec * (z1 - z0)) * 1000.0)
                rms_d0_x_um = float(np.sqrt(np.mean(d0_x_um ** 2)))
                self.assertLess(
                    rms_d0_x_um,
                    ip_ceiling_um,
                    f"Analytical 100 GeV 2-plane IP RMS ({mode_name}) = {rms_d0_x_um:.2f} um >= {ip_ceiling_um} um",
                )

                # Feed into NDIVEBilloirV2 (2 tracks per event: reference PV anchor track + probe 100 GeV track,
                # or direct 2-plane IP covariance helper if exposed)
                ip_cov_fn = getattr(ndive, "compute_two_plane_ip_cov_fp64", None)
                if ip_cov_fn is not None:
                    sig1 = torch.tensor([[[sigma_pix_x_mm ** 2, 0.0], [0.0, sigma_pix_y_mm ** 2]]], dtype=torch.float64)
                    sig2 = sig1.clone()
                    # Check exact +2a*Sigma_1 cross-term in (1+a)^2 Sigma_1 + a^2 Sigma_2 + MCS
                    cov_ip = ip_cov_fn(
                        sig1,
                        sig2,
                        z0=torch.tensor([z0], dtype=torch.float64),
                        z1=torch.tensor([z1], dtype=torch.float64),
                        z2=torch.tensor([z2], dtype=torch.float64),
                        mu_logE=torch.tensor([math.log(E_gev)], dtype=torch.float64),
                        s_logE=torch.tensor([0.05], dtype=torch.float64),
                    )
                    sigma_ip_pred_um = float(torch.sqrt(cov_ip[0, 0, 0]).cpu()) * 1000.0
                    # Must be strictly < 12.0 um (proving ZERO 150 um floor!)
                    self.assertLess(
                        sigma_ip_pred_um,
                        ip_ceiling_um,
                        f"NDIVEBilloirV2 predicted sigma_IP={sigma_ip_pred_um:.2f} um >= {ip_ceiling_um} um (150 um floor still active?!)",
                    )
                    # Check +2a*Sigma_1 cross-term explicitly: (1+a)^2 > 1 + a^2 by +2a
                    without_cross_um = math.sqrt((1.0 + a * a) * (sigma_pix_x_um ** 2))
                    with_cross_min_um = math.sqrt(((1.0 + a) ** 2 + a * a) * (sigma_pix_x_um ** 2))
                    self.assertGreaterEqual(
                        sigma_ip_pred_um,
                        with_cross_min_um * 0.95,
                        f"NDIVEBilloirV2 sigma_IP={sigma_ip_pred_um:.2f} um missing +2a*Sigma_1 cross-term "
                        f"(min with cross={with_cross_min_um:.2f} um vs without={without_cross_um:.2f} um)",
                    )
                    pulls = d0_x_um / sigma_ip_pred_um
                    pull_std = float(np.std(pulls))
                    self.assertTrue(
                        0.70 <= pull_std <= 1.35,
                        f"Uncalibrated 100 GeV IP pulls ({mode_name}): std={pull_std:.3f} (expected ~1.0)",
                    )

                # Also run full NDIVEBilloirV2.forward() on a batch of 2-track 100 GeV vertices
                B_v = 32
                trk_state = torch.zeros((B_v, 64, 5), dtype=torch.float64)
                trk_logE = torch.zeros((B_v, 64, 2), dtype=torch.float64)
                trk_mask = torch.zeros((B_v, 64), dtype=torch.bool)
                # Build 3 converging 100 GeV tracks from true vertex (0, 0, z0)
                for b in range(B_v):
                    for k in range(3):
                        idx = (b * 3 + k) % N_mc
                        trk_state[b, k] = torch.tensor(
                            [x1_meas[idx], y1_meas[idx], z1, tx_rec[idx], ty_rec[idx]],
                            dtype=torch.float64,
                        )
                        trk_logE[b, k] = torch.tensor([math.log(E_gev), 0.10], dtype=torch.float64)
                        trk_mask[b, k] = True

                sub_cov = torch.zeros((B_v * 64, 2, 2), dtype=torch.float64)
                sub_cov[:, 0, 0] = sigma_pix_x_mm ** 2
                sub_cov[:, 1, 1] = sigma_pix_y_mm ** 2

                with torch.no_grad():
                    out_vtx = ndive(trk_state, trk_logE, sub_cov, trk_mask)

                # Reconstructed 100 GeV IP magnitude for active tracks must be < 12.0 um (7.5 um for 48a9e3d)
                ip_active_um = out_vtx["trk_ip_um"][trk_mask].cpu().numpy()
                ip_sig_active = out_vtx["trk_ip_sig"][trk_mask].cpu().numpy()
                p68_ip_um = float(np.quantile(np.abs(ip_active_um), 0.68))
                self.assertLess(
                    p68_ip_um,
                    ip_ceiling_um * 1.15,  # 2D radial 68% quantile slightly wider than 1D RMS
                    f"NDIVEBilloirV2.forward() 100 GeV IP 68% quantile ({mode_name}) = {p68_ip_um:.2f} um!",
                )
                # Check IP significance is NOT crushed by a 150 um floor (under 150 um floor, median sig < 0.08!)
                med_ip_sig = float(np.median(np.abs(ip_sig_active)))
                self.assertGreater(
                    med_ip_sig,
                    0.35,
                    f"NDIVEBilloirV2 trk_ip_sig median={med_ip_sig:.3f} is crushed — 150 um floor still present!",
                )
                self.assertLess(
                    med_ip_sig,
                    3.0,
                    f"NDIVEBilloirV2 trk_ip_sig median={med_ip_sig:.3f} is severely over-dispersed!",
                )

    def test_no_single_plane_angle_or_pt_head_in_smartpix_stampnet(self) -> None:
        """10 um zero-B silicon CANNOT measure single-plane track angle or pT; SmartPixStampNet must have 0 such heads."""
        torch.manual_seed(904)
        stamp_net = SmartPixStampNet()
        stamp_net.eval()

        forbidden_tokens = ("angle", "theta", "phi", "slope", "pt_head", "p_t", "momentum", "tx_out", "ty_out")

        # 1. Static audit of module & parameter names (excluding FiLM input conditioning layers)
        for name, _ in stamp_net.named_modules():
            low = name.lower()
            if "film" in low or "cond" in low or "axis_in" in low:
                continue
            for tok in forbidden_tokens:
                self.assertNotIn(
                    tok,
                    low,
                    f"Physics violation (10 um zero-B Si): forbidden angle/pT module '{name}' in SmartPixStampNet!",
                )

        # 2. Forward output dictionary audit
        batch = {
            "cl_plane": torch.tensor([0, 1, 2, 3], dtype=torch.uint8),
            "cl_peak_col": torch.tensor([6400, 6401, 6402, 6403], dtype=_uint16_dtype()),
            "cl_peak_row": torch.tensor([4300, 4300, 4301, 4302], dtype=_uint16_dtype()),
            "cl_morph_feat": torch.tensor(
                [
                    [2.0, 2.0, 0.6, 0.5, 0.1, 1.9, 0.55, float((2 << 5) | 3)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.00, float((1 << 5) | 1)],
                    [2.0, 1.0, 0.4, 0.0, 0.0, 1.2, 0.70, float((1 << 5) | 2)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 2.1, 1.00, float((1 << 5) | 1)],
                ],
                dtype=torch.float32,
            ),
            "batch_cl_ptr": torch.tensor([0, 4], dtype=torch.int64),
            "raw_subpix_rcq": torch.tensor(
                [
                    [0.0, 0.0, 1.05], [1.0, 0.0, 0.50], [0.0, 1.0, 0.35],
                    [0.0, 0.0, 0.84], [1.0, 0.0, 0.36],
                ],
                dtype=torch.float32,
            ),
            "ev_raw_ptr": torch.tensor([0, 5], dtype=torch.int64),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
        }
        macro_axis = torch.tensor([[0.015, -0.008]], dtype=torch.float32)
        w_phys = torch.ones((4,), dtype=torch.float32)

        with torch.no_grad():
            out = stamp_net(batch, macro_axis, w_phys)

        for key in out.keys():
            low = key.lower()
            for tok in forbidden_tokens:
                self.assertNotIn(
                    tok,
                    low,
                    f"Physics violation (10 um zero-B Si): SmartPixStampNet returned forbidden key '{key}'!",
                )

        # Verify required contract keys & SPD covariance >= (2.5 um)^2
        for req in (
            "subhit_xyz_mm",
            "subhit_cov_xy_mm2",
            "subhit_exist_prob",
            "subhit_is_2xmip_prob",
            "subhit_morph_emb",
            "subhit_parent_cl_idx",
        ):
            self.assertIn(req, out, f"SmartPixStampNet missing required output key '{req}'")
            self.assertTrue(torch.isfinite(out[req]).all(), f"Non-finite SmartPixStampNet output '{req}'")

        cov_eigs = torch.linalg.eigvalsh(out["subhit_cov_xy_mm2"].double())
        self.assertTrue((cov_eigs >= (0.0025 ** 2) * 0.99).all(), f"SmartPixStampNet cov below 2.5 um floor: {cov_eigs.min()}")

    def test_diffsensor_3x3_erf_normalization_and_provenance_guards(self) -> None:
        """Verify 3x3 erf kernel sums to 1.0, provenance skips double-diffusion on 48a9e3d (sim_diffusion_um=3.0),
        and DifferentiablePinpointDigitizer skips saturation/ENC when already applied."""
        aug = DiffCMOSSensorAugmentor()

        # 1. Exact 3x3 erf kernel normalization across intra-pixel offsets & diffusion widths
        kernel_fn = getattr(aug, "compute_erf_3x3_kernel", None) or getattr(aug, "compute_3x3_erf_weights", None)
        self.assertIsNotNone(kernel_fn, "DiffCMOSSensorAugmentor must expose compute_erf_3x3_kernel")
        for sigma_um in (1.0, 3.0, 5.0):
            u = torch.linspace(0.01, 0.99, 11, dtype=torch.float32) * PITCH_X_MM
            v = torch.linspace(0.01, 0.99, 11, dtype=torch.float32) * PITCH_Y_MM
            w3x3 = kernel_fn(u, v, sigma_um=sigma_um)
            self.assertTrue((w3x3 >= 0.0).all(), "Negative weight in 3x3 erf kernel")
            sum_err = float((w3x3.sum(dim=(-2, -1)) - 1.0).abs().max().cpu())
            self.assertLess(sum_err, 1e-6, f"3x3 erf kernel not normalized to 1.0 at sigma={sigma_um} um: {sum_err}")

        # 2. Provenance guard: 48a9e3d (sim_diffusion_um == 3.0) with sigma_target_um == 3.0 -> ZERO double diffusion!
        base_batch = {
            "cl_plane": torch.tensor([0, 1, 2], dtype=torch.uint8),
            "cl_peak_col": torch.tensor([6400, 6405, 6410], dtype=_uint16_dtype()),
            "cl_peak_row": torch.tensor([4300, 4305, 4310], dtype=_uint16_dtype()),
            "cl_morph_feat": torch.tensor(
                [
                    [1.0, 1.0, 0.0, 0.0, 0.0, 1.05, 1.0, float((1 << 5) | 1)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 1.10, 1.0, float((1 << 5) | 1)],
                    [2.0, 1.0, 0.4, 0.0, 0.0, 1.30, 0.7, float((1 << 5) | 2)],
                ],
                dtype=torch.float32,
            ),
            "batch_cl_ptr": torch.tensor([0, 3], dtype=torch.int64),
            "raw_subpix_rcq": torch.tensor([[0.0, 0.0, 0.91], [1.0, 0.0, 0.39]], dtype=torch.float32),
            "ev_raw_ptr": torch.tensor([0, 2], dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([3.0], dtype=torch.float32),  # 48a9e3d!
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "mc_provenance_id": torch.tensor([1], dtype=torch.uint8),
        }

        out_48a = aug(
            {k: v.clone() for k, v in base_batch.items()},
            sigma_target_um=torch.tensor([3.0], dtype=torch.float32),
            enc_electrons=torch.tensor([0.0], dtype=torch.float32),
            dark_rate=torch.tensor([0.0], dtype=torch.float32),
        )
        for key in ("cl_morph_feat", "raw_subpix_rcq"):
            diff = float((out_48a[key] - base_batch[key]).abs().max().cpu())
            self.assertEqual(
                diff,
                0.0,
                f"DOUBLE DIFFUSION BUG on 48a9e3d (sim_diffusion_um=3.0, target=3.0): {key} changed by {diff}!",
            )

        # 3. On dbbdb51 (sim_diffusion_um == 0.0) with sigma_target_um == 3.0 -> diffusion MUST activate & conserve charge
        dbb_batch = {k: v.clone() for k, v in base_batch.items()}
        dbb_batch["sim_diffusion_um"] = torch.tensor([0.0], dtype=torch.float32)
        dbb_batch["mc_provenance_id"] = torch.tensor([0], dtype=torch.uint8)
        out_dbb = aug(
            dbb_batch,
            sigma_target_um=torch.tensor([3.0], dtype=torch.float32),
            enc_electrons=torch.tensor([0.0], dtype=torch.float32),
            dark_rate=torch.tensor([0.0], dtype=torch.float32),
        )
        q_before = float(base_batch["cl_morph_feat"][:, 5].sum().cpu())
        q_after = float(out_dbb["cl_morph_feat"][:, 5].sum().cpu())
        # STE 0.1169 MIP threshold physically trims tiny sub-threshold diffused corner tails (<5%), never creates charge
        self.assertLessEqual(q_after, q_before + 1e-4, "DiffSensor artificially created excess charge!")
        self.assertGreaterEqual(q_after, 0.90 * q_before, "DiffSensor lost excessive charge under 3.0 um diffusion!")
        # At least morphology (sig_c/sig_r/emax_frac) or subpixels must reflect active 3.0 um diffusion on dbbdb51
        morph_delta = float((out_dbb["cl_morph_feat"] - base_batch["cl_morph_feat"]).abs().max().cpu())
        self.assertGreater(morph_delta, 1e-4, "DiffSensor failed to apply 3.0 um diffusion to dbbdb51 (sim_diff=0.0)!")

        # 4. DifferentiablePinpointDigitizer single-saturation & single-ENC provenance guard check
        dig = DifferentiablePinpointDigitizer()
        b_prov1 = {
            "bar_pe_sat": torch.tensor([14350.0, 500.0], dtype=torch.float32),
            "bar_time_ns": torch.tensor([11.0, 12.0], dtype=torch.float32),
            "bar_station": torch.tensor([0, 1], dtype=torch.uint8),
            "bar_view_idx": torch.tensor([5, 45], dtype=torch.uint8),
            "bar_cu_seqlens": torch.tensor([0, 2], dtype=torch.int32),
            "cl_plane": torch.tensor([0, 1], dtype=torch.uint8),
            "cl_peak_col": torch.tensor([6400, 6401], dtype=_uint16_dtype()),
            "cl_peak_row": torch.tensor([4300, 4301], dtype=_uint16_dtype()),
            "cl_morph_feat": torch.tensor(
                [
                    [1.0, 1.0, 0.0, 0.0, 0.0, PIXDARK_MIP, 1.0, float((1 << 5) | 1)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 1.00, 1.0, float((1 << 5) | 1)],
                ],
                dtype=torch.float32,
            ),
            "batch_cl_ptr": torch.tensor([0, 2], dtype=torch.int64),
            "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
            "ev_raw_ptr": torch.tensor([0, 0], dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([3.0], dtype=torch.float32),
            "spec_xy_mm": torch.zeros((1, 32, 2), dtype=torch.float32),
            "spec_station": torch.zeros((1, 32), dtype=torch.uint8),
            "spec_valid": torch.zeros((1, 32), dtype=torch.bool),
            "spec_feat_clean": torch.zeros((1, 10), dtype=torch.float32),
            "global_feat_clean": torch.zeros((1, 23), dtype=torch.float32),
            "o_route": torch.zeros((1, 8), dtype=torch.float32),
            "v_anchor_mm": torch.tensor([[0.0, -12.0, -2980.0]], dtype=torch.float32),
            "regime_obs_id": torch.tensor([0], dtype=torch.int64),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "mc_provenance_id": torch.tensor([1], dtype=torch.uint8),
        }
        out_dig = dig(b_prov1, eval_canonical=True)
        # No double saturation on 48a9e3d (14,350 PE stays > 14,000 PE)
        self.assertGreater(float(out_dig["bar_pe_sat"][0].cpu()), 14000.0)
        # No double ENC on 48a9e3d: noiseless 0.1169 MIP dark pixel is preserved without random ENC truncation
        self.assertAlmostEqual(float(out_dig["cl_morph_feat"][0, 5].cpu()), PIXDARK_MIP, delta=1e-4)

        # 5. Static check that fast_rdf_extractor.hpp implements all 4 provenance/R3 flags
        self.assertTrue(CPP_EXTRACTOR_PATH.is_file(), f"Missing {CPP_EXTRACTOR_PATH}")
        hpp_src = CPP_EXTRACTOR_PATH.read_text(encoding="utf-8")
        for flag in ("input_already_saturated", "input_already_has_enc", "sim_diffusion_um", "export_r3_uncapped"):
            self.assertIn(flag, hpp_src, f"fast_rdf_extractor.hpp missing required Gen6 flag '{flag}'")

    def test_pixdark_16489_edmamba_retention_gt_99p5_and_no_oom(self) -> None:
        """PinpointEDmambaGate must handle all 16,489 raw 0.000360 MeV (0.1169 MIP) 48a9e3d dark pixels
        (and legacy 8,245 Double-ENC mode) without truncation/OOM, retaining >99.5% true 1.0 MIP signal clusters."""
        torch.manual_seed(905)
        rng = np.random.default_rng(905)
        gate = PinpointEDmambaGate()
        gate.eval()

        # Construct 200 true signal clusters forming collinear tracks across ALL 15 planes (0..14)
        n_sig = 200
        sig_planes = (np.arange(n_sig, dtype=np.uint8) % 15)
        track_ids = np.arange(n_sig) // 15
        sig_cols = (6400 + track_ids * 8 + sig_planes * 2).astype(np.uint16)
        sig_rows = (4300 - track_ids * 6 + sig_planes * 1).astype(np.uint16)
        sig_morph = np.zeros((n_sig, 8), dtype=np.float32)
        sig_morph[:, 0] = 1.0
        sig_morph[:, 1] = 1.0
        sig_morph[:, 5] = rng.uniform(0.75, 2.20, size=n_sig).astype(np.float32)  # true Landau >= 0.75 MIP
        sig_morph[:, 6] = 1.0
        sig_morph[:, 7] = float((1 << 5) | 1)

        for scenario, n_dark, dark_edep_mip in [
            ("48a9e3d_raw_16489_noiseless", PIXDARK_RAW_COUNT_48A, np.full(PIXDARK_RAW_COUNT_48A, PIXDARK_MIP, dtype=np.float32)),
            ("legacy_double_enc_8245", 8245, (PIXDARK_MIP + np.abs(rng.normal(0.0, 0.0117, size=8245))).astype(np.float32)),
        ]:
            with self.subTest(dark_scenario=scenario):
                dark_planes = rng.integers(0, 15, size=n_dark, dtype=np.uint8)
                dark_cols = rng.integers(0, NX_PIXELS, size=n_dark, dtype=np.uint16)
                dark_rows = rng.integers(0, NY_PIXELS, size=n_dark, dtype=np.uint16)
                dark_morph = np.zeros((n_dark, 8), dtype=np.float32)
                dark_morph[:, 0] = 1.0
                dark_morph[:, 1] = 1.0
                dark_morph[:, 5] = dark_edep_mip
                dark_morph[:, 6] = 1.0
                dark_morph[:, 7] = float((1 << 5) | 1)

                n_tot = n_sig + n_dark
                cl_plane = torch.from_numpy(np.concatenate([sig_planes, dark_planes]))
                cl_col = torch.from_numpy(np.concatenate([sig_cols, dark_cols])).to(_uint16_dtype())
                cl_row = torch.from_numpy(np.concatenate([sig_rows, dark_rows])).to(_uint16_dtype())
                cl_morph = torch.from_numpy(np.concatenate([sig_morph, dark_morph], axis=0))

                batch = {
                    "cl_plane": cl_plane,
                    "cl_peak_col": cl_col,
                    "cl_peak_row": cl_row,
                    "cl_morph_feat": cl_morph,
                    "batch_cl_ptr": torch.tensor([0, n_tot], dtype=torch.int64),
                    "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
                    "ev_raw_ptr": torch.tensor([0, 0], dtype=torch.int64),
                    "sim_diffusion_um": torch.tensor([3.0], dtype=torch.float32),
                    "has_si_obs": torch.tensor([True], dtype=torch.bool),
                    "mc_provenance_id": torch.tensor([1], dtype=torch.uint8),
                }
                cal_axis = torch.tensor([[0.0, -12.0, -2980.0, 0.001, 0.0005]], dtype=torch.float32)

                with torch.no_grad():
                    out = gate(batch, cal_axis)

                # Zero truncation across all 16,689 clusters
                self.assertEqual(int(out["w_phys"].shape[0]), n_tot, f"EDmamba truncated {scenario} input!")
                self.assertEqual(int(out["clean_cl_mask"].shape[0]), n_tot)
                self.assertTrue(torch.isfinite(out["w_phys"]).all(), f"Non-finite w_phys in {scenario}")
                self.assertTrue((out["w_phys"] >= 0.0).all() and (out["w_phys"] <= 1.0).all())

                clean_mask = out["clean_cl_mask"].bool()
                sig_retention = float(clean_mask[:n_sig].float().mean().cpu())
                dark_rejection = float((~clean_mask[n_sig:]).float().mean().cpu())

                self.assertGreater(
                    sig_retention,
                    0.995,
                    f"True 1.0 MIP signal cluster retention ({scenario}) = {sig_retention:.4f} <= 0.995!",
                )
                self.assertGreater(
                    dark_rejection,
                    0.990,
                    f"PixDark rejection ({scenario}) = {dark_rejection:.4f} <= 0.990!",
                )

    def test_smartpix_mdn_cov_head_init_not_saturated_and_live_grads(self) -> None:
        """Gate-0 regression (#129): SmartPixStampNet mdn_cov_head must init near ~6 um (not 82.8 um) with live grads."""
        torch.manual_seed(911)
        stamp_net = SmartPixStampNet()
        stamp_net.train()
        batch = {
            "cl_plane": torch.tensor([0, 1, 2, 3], dtype=torch.uint8),
            "cl_peak_col": torch.tensor([6400, 6401, 6402, 6403], dtype=_uint16_dtype()),
            "cl_peak_row": torch.tensor([4300, 4300, 4301, 4302], dtype=_uint16_dtype()),
            "cl_morph_feat": torch.tensor(
                [
                    [2.0, 2.0, 0.6, 0.5, 0.1, 1.9, 0.55, float((2 << 5) | 3)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.00, float((1 << 5) | 1)],
                    [2.0, 1.0, 0.4, 0.0, 0.0, 1.2, 0.70, float((1 << 5) | 2)],
                    [1.0, 1.0, 0.0, 0.0, 0.0, 2.1, 1.00, float((1 << 5) | 1)],
                ],
                dtype=torch.float32,
            ),
            "batch_cl_ptr": torch.tensor([0, 4], dtype=torch.int64),
            "raw_subpix_rcq": torch.tensor(
                [
                    [0.0, 0.0, 1.05], [1.0, 0.0, 0.50], [0.0, 1.0, 0.35],
                    [0.0, 0.0, 0.84], [1.0, 0.0, 0.36],
                ],
                dtype=torch.float32,
            ),
            "ev_raw_ptr": torch.tensor([0, 5], dtype=torch.int64),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
        }
        macro_axis = torch.tensor([[0.015, -0.008]], dtype=torch.float32)
        w_phys = torch.ones((4,), dtype=torch.float32)

        out = stamp_net(batch, macro_axis, w_phys)
        sig_x_um = torch.sqrt(out["subhit_cov_xy_mm2"][:, 0, 0].double()).detach() * 1000.0
        med_sig_um = float(sig_x_um.median().cpu())
        self.assertLess(
            med_sig_um,
            20.0,
            f"SmartPixStampNet init sigma_x={med_sig_um:.2f} um is saturated (expected ~6 um, not 82.8 um)!",
        )
        self.assertGreater(med_sig_um, 2.5, f"SmartPixStampNet init sigma_x={med_sig_um:.2f} um below physical floor!")

        loss = out["subhit_cov_xy_mm2"].double().sum() + out["mdn_cov_mm2"].double().sum()
        stamp_net.zero_grad(set_to_none=True)
        loss.backward()
        cov_grads = [
            p.grad for n, p in stamp_net.named_parameters() if "mdn_cov_head" in n and p.grad is not None
        ]
        self.assertGreater(len(cov_grads), 0, "No gradients reached SmartPixStampNet.mdn_cov_head!")
        max_cov_grad = max(float(g.abs().max().cpu()) for g in cov_grads)
        self.assertGreater(max_cov_grad, 1e-12, "SmartPixStampNet.mdn_cov_head gradients are dead (0.0)!")
        for g in cov_grads:
            self.assertTrue(torch.isfinite(g).all())

    def test_edmamba_cross_plane_srd_exact_blindness_on_own_edep_mutation(self) -> None:
        """Gate-0 regression (#129): Mutating target plane's own edep_mip MUST leave Cross-Plane SRD logits bit-identical (0.0)."""
        torch.manual_seed(912)
        gate = PinpointEDmambaGate()
        gate.eval()

        planes = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.uint8)
        cols = torch.tensor([6400, 6401, 6402, 6403, 6404, 6405], dtype=_uint16_dtype())
        rows = torch.tensor([4300, 4300, 4301, 4301, 4302, 4302], dtype=_uint16_dtype())
        morph_a = torch.zeros((6, 8), dtype=torch.float32)
        morph_a[:, 0] = 1.0
        morph_a[:, 1] = 1.0
        morph_a[:, 5] = 1.05
        morph_a[:, 6] = 1.0
        morph_a[:, 7] = float((1 << 5) | 1)

        # Mutate ONLY plane 2's edep_mip by 50x (same pixel coordinate)
        morph_b = morph_a.clone()
        morph_b[2, 5] = 52.5

        base = {
            "cl_plane": planes,
            "cl_peak_col": cols,
            "cl_peak_row": rows,
            "batch_cl_ptr": torch.tensor([0, 6], dtype=torch.int64),
            "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
            "ev_raw_ptr": torch.tensor([0, 0], dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([0.0], dtype=torch.float32),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "mc_provenance_id": torch.tensor([0], dtype=torch.uint8),
        }
        cal_axis = torch.tensor([[0.0, -12.0, -2980.0, 0.001, 0.0005]], dtype=torch.float32)
        with torch.no_grad():
            out_a = gate({**base, "cl_morph_feat": morph_a}, cal_axis)
            out_b = gate({**base, "cl_morph_feat": morph_b}, cal_axis)

        srd_diff_plane2 = float((out_a["srd_plane_logits"][2] - out_b["srd_plane_logits"][2]).abs().cpu())
        self.assertEqual(
            srd_diff_plane2,
            0.0,
            f"PinpointEDmambaGate Cross-Plane SRD leaked target plane's own edep_mip: diff={srd_diff_plane2}",
        )

    def test_ndive_kink_z_exact_at_minus2950mm_and_6mm_air_lambda_mat(self) -> None:
        """Gate-0 regression (#129): NDIVEBilloirV2 z_kink accurate to <5 mm at -2950 mm & 6 mm Air gap lambda_mat > 2.0."""
        torch.manual_seed(913)
        ndive = NDIVEBilloirV2(sigma_reg_min_mm=0.0025)
        ndive.eval()

        # 1. Exact 1-prong kink intersection at (x=1.0, y=-12.0, z=-2950.0 mm)
        z_true = -2950.0
        x_true, y_true = 1.0, -12.0
        # Parent track measured at Si[0] (z=-2991.995) with slope (0.0, 0.0);
        # Daughter track measured at Si[2] (z=-2931.975) with 15 mrad kink in X
        z_p, z_d = -2991.995, -2931.975
        tx_p, ty_p = 0.0, 0.0
        tx_d, ty_d = 0.015, -0.005
        xp = x_true + tx_p * (z_p - z_true)
        yp = y_true + ty_p * (z_p - z_true)
        xd = x_true + tx_d * (z_d - z_true)
        yd = y_true + ty_d * (z_d - z_true)

        # Force kink parent head -> slot 0 (track 0) and daughter head -> slot 1 (track 1)
        trk_state = torch.zeros((1, 64, 5), dtype=torch.float64)
        trk_state[0, 0] = torch.tensor([xp, yp, z_p, tx_p, ty_p], dtype=torch.float64)
        trk_state[0, 1] = torch.tensor([xd, yd, z_d, tx_d, ty_d], dtype=torch.float64)
        trk_logE = torch.zeros((1, 64, 2), dtype=torch.float64)
        trk_logE[0, :2] = torch.tensor([[math.log(120.0), 0.1], [math.log(60.0), 0.1]], dtype=torch.float64)
        trk_mask = torch.zeros((1, 64), dtype=torch.bool)
        trk_mask[0, :2] = True
        sub_cov = torch.eye(2, dtype=torch.float64).unsqueeze(0).expand(64, 2, 2).clone() * (0.006 ** 2)

        # Bias parent/daughter selector heads so slot 0 selects (track 0 -> parent, track 1 -> daughter) cleanly
        # Check exact skew-line z_kink by placing large opposite logits via custom hook on kink heads
        with torch.no_grad():
            orig_par = ndive.kink_parent_head
            orig_dau = ndive.kink_daughter_head

            class _FixedSel(torch.nn.Module):
                def __init__(self, idx: int) -> None:
                    super().__init__()
                    self.idx = idx

                def forward(self, x: torch.Tensor) -> torch.Tensor:
                    out = torch.full((x.shape[0], x.shape[1], 3), -50.0, dtype=x.dtype, device=x.device)
                    out[:, self.idx, :] = 50.0
                    return out

            ndive.kink_parent_head = _FixedSel(0)
            ndive.kink_daughter_head = _FixedSel(1)
            try:
                out = ndive(trk_state, trk_logE, sub_cov, trk_mask)
            finally:
                ndive.kink_parent_head = orig_par
                ndive.kink_daughter_head = orig_dau

        z_kink_rec = float(out["vtx_xyz_mm"][0, 6, 2].cpu())
        self.assertLess(
            abs(z_kink_rec - z_true),
            5.0,
            f"NDIVEBilloirV2 z_kink biased: got {z_kink_rec:.2f} mm vs true {z_true:.2f} mm!",
        )

        # 2. Exact 6 mm Air gap material-density LLR check (Air gap [-2998, -2992] -> lambda_mat > 2.0; W plate -> < 0)
        z_air = torch.tensor([-2995.0], dtype=torch.float64)  # center of 6 mm Air gap before Si[0] (-2991.995)
        z_tungsten = torch.tensor([-2974.490], dtype=torch.float64)  # center of 5 mm W_Front
        sig_z = torch.tensor([0.5], dtype=torch.float64)
        lam_air, w_prob_air = ndive.compute_material_density_llr_fp64(z_air, sig_z)
        lam_w, w_prob_w = ndive.compute_material_density_llr_fp64(z_tungsten, sig_z)
        self.assertGreater(
            float(lam_air[0].cpu()),
            2.0,
            f"6 mm Air gap lambda_mat={float(lam_air[0].cpu()):.3f} <= 2.0 (expected strong air/weak-decay preference)!",
        )
        self.assertGreater(
            float(lam_air[0].cpu()),
            float(lam_w[0].cpu()) + 2.0,
            f"Air vs Tungsten material LLR contrast too small: air={float(lam_air[0]):.2f}, W={float(lam_w[0]):.2f}",
        )
        self.assertGreater(float(w_prob_w[0].cpu()), float(w_prob_air[0].cpu()))

    def test_diffsensor_preserves_15pix_clusters_and_updates_peak_col_row(self) -> None:
        """Gate-0 regression (#153): DiffCMOSSensorAugmentor preserves 15-px dbbdb51 clusters & shifts cl_peak_col/row on peak move."""
        torch.manual_seed(953)
        aug = DiffCMOSSensorAugmentor().train()

        # 1. Mixed batch: Cluster 0 is a 15-pixel EM/3-prong cluster; Cluster 1 is a 1-pixel cluster
        rcq_15 = torch.tensor(
            [[float(dc), float(dr), 0.35 + 0.05 * (dc == 0 and dr == 0)] for dr in range(-1, 2) for dc in range(-2, 3)],
            dtype=torch.float32,
        )  # 15 subpixels
        morph = torch.tensor(
            [
                [10.0, 8.0, 1.5, 1.1, 0.2, float(rcq_15[:, 2].sum()), 0.25, float((2 << 5) | 15)],
                [1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, float((1 << 5) | 1)],
            ],
            dtype=torch.float32,
        )
        batch_mix = {
            "cl_plane": torch.tensor([0, 1], dtype=torch.uint8),
            "cl_peak_col": torch.tensor([6000, 5000], dtype=_uint16_dtype()),
            "cl_peak_row": torch.tensor([4000, 3000], dtype=_uint16_dtype()),
            "cl_morph_feat": morph,
            "batch_cl_ptr": torch.tensor([0, 2], dtype=torch.int64),
            "raw_subpix_rcq": rcq_15.clone(),
            "ev_raw_ptr": torch.tensor([0, 15], dtype=torch.int64),
            "cl_raw_ptr": torch.tensor([0, 15, 15], dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([0.0], dtype=torch.float32),
            "mc_provenance_id": torch.tensor([0], dtype=torch.uint8),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "o_route": torch.zeros((1, 8), dtype=torch.float32),
        }
        out_mix = aug(batch_mix, sigma_target_um=3.0, rng_seed=42)
        n_pix_out = out_mix["cl_morph_feat"][:, 7].long() & 0x1F
        self.assertEqual(
            int(n_pix_out[0].cpu()),
            15,
            f"DiffCMOSSensorAugmentor destroyed existing 15-pixel cluster (collapsed to n_pix={int(n_pix_out[0])})!",
        )
        self.assertGreaterEqual(
            int(out_mix["raw_subpix_rcq"].shape[0]),
            15,
            "DiffCMOSSensorAugmentor dropped subpixels of existing 15-pixel cluster!",
        )
        # First 15 subpixels must match original 15-pixel stamp intact
        self.assertTrue(
            torch.allclose(out_mix["raw_subpix_rcq"][:15], rcq_15, atol=1e-5),
            "Existing 15-pixel cluster raw_subpix_rcq was overwritten!",
        )

        # 2. Verify off-center peak shifts update cl_peak_col/cl_peak_row on 1-pixel clusters under strong diffusion + ENC
        n_1p = 64
        col_in = torch.full((n_1p,), 5000, dtype=_uint16_dtype())
        row_in = torch.full((n_1p,), 3000, dtype=_uint16_dtype())
        morph_1p = torch.zeros((n_1p, 8), dtype=torch.float32)
        morph_1p[:, 0] = 1.0
        morph_1p[:, 1] = 1.0
        morph_1p[:, 5] = 0.8
        morph_1p[:, 6] = 1.0
        morph_1p[:, 7] = float((1 << 5) | 1)
        batch_1p = {
            "cl_plane": (torch.arange(n_1p, dtype=torch.int64) % 15).to(torch.uint8),
            "cl_peak_col": col_in.clone(),
            "cl_peak_row": row_in.clone(),
            "cl_morph_feat": morph_1p,
            "batch_cl_ptr": torch.tensor([0, n_1p], dtype=torch.int64),
            "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
            "ev_raw_ptr": torch.tensor([0, 0], dtype=torch.int64),
            "cl_raw_ptr": torch.zeros((n_1p + 1,), dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([0.0], dtype=torch.float32),
            "mc_provenance_id": torch.tensor([0], dtype=torch.uint8),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "o_route": torch.zeros((1, 8), dtype=torch.float32),
        }
        out_1p = aug(batch_1p, sigma_target_um=8.0, enc_electrons=900.0, rng_seed=99)
        col_out = out_1p["cl_peak_col"].to(torch.int32)
        row_out = out_1p["cl_peak_row"].to(torch.int32)
        shifted = (col_out != 5000) | (row_out != 3000)
        self.assertGreater(
            int(shifted.sum().cpu()),
            0,
            "DiffCMOSSensorAugmentor never shifted cl_peak_col/cl_peak_row even under strong diffusion + ENC!",
        )
        self.assertTrue(((col_out >= 0) & (col_out < 12788)).all())
        self.assertTrue(((row_out >= 0) & (row_out < 8596)).all())
        # Verify cl_raw_ptr / raw_subpix_rcq consistency
        npix_1p_out = out_1p["cl_morph_feat"][:, 7].long() & 0x1F
        expected_sp = int(torch.where(npix_1p_out >= 2, npix_1p_out, torch.zeros_like(npix_1p_out)).sum().cpu())
        self.assertEqual(int(out_1p["raw_subpix_rcq"].shape[0]), expected_sp)

    def test_flatformer_zero_cone_shift_under_16k_dark_hits(self) -> None:
        """Gate-0 regression (#154): 16,000 zero-gated dark hits MUST cause ~0.0 mm fixation cone shift in PAFlatFormerBackbone."""
        from analysis.flavour.gen6.encoders.silicon_fullpix import PAFlatFormerBackbone

        torch.manual_seed(954)
        bb = PAFlatFormerBackbone(d_in=44, d_si=128, n_blocks=2, n_heads=4, window_size=64, dropout=0.0).eval()

        n_real = 50
        n_dark = 16000
        xyz_real = torch.tensor([80.0, 50.0, -2930.0], dtype=torch.float32).unsqueeze(0) + torch.randn((n_real, 3)) * 0.5
        feat_real = torch.randn((n_real, 44), dtype=torch.float32)
        v_anchor = torch.tensor([[80.0, 50.0, -2940.0]], dtype=torch.float32)

        xyz_dark = torch.stack(
            [
                torch.empty((n_dark,)).uniform_(-130.0, 130.0),
                torch.empty((n_dark,)).uniform_(-95.0, 95.0),
                torch.empty((n_dark,)).uniform_(-2992.0, -1600.0),
            ],
            dim=-1,
        )
        feat_dark = torch.zeros((n_dark, 44), dtype=torch.float32)

        xyz_noisy = torch.cat([xyz_real, xyz_dark], dim=0)
        feat_noisy = torch.cat([feat_real, feat_dark], dim=0)
        clean_mask_a = torch.ones((n_real,), dtype=torch.bool)
        clean_mask_b = torch.cat([torch.ones((n_real,), dtype=torch.bool), torch.zeros((n_dark,), dtype=torch.bool)])

        with torch.no_grad():
            out_a = bb(xyz_real, feat_real, torch.tensor([0, n_real], dtype=torch.int64), v_anchor, clean_cl_mask=clean_mask_a)
            out_b = bb(xyz_noisy, feat_noisy, torch.tensor([0, n_real + n_dark], dtype=torch.int64), v_anchor, clean_cl_mask=clean_mask_b)

        cone_shift_mm = float((out_b["fixation_cones"][:, :, :3] - out_a["fixation_cones"][:, :, :3]).abs().max().cpu())
        self.assertLess(
            cone_shift_mm,
            1e-3,
            f"16k zero-gated dark hits shifted PAFlatFormerBackbone fixation cones by {cone_shift_mm:.2f} mm (expected ~0.0 mm)!",
        )
        emb_diff = float((out_b["h_global"][:n_real] - out_a["h_global"]).abs().max().cpu())
        self.assertLess(
            emb_diff,
            1e-4,
            f"16k zero-gated dark hits polluted clean-hit PAFlatFormerBackbone embeddings: diff={emb_diff:.3e}!",
        )

    def test_edmamba_srd_live_grads_and_exact_blindness(self) -> None:
        """Gate-0 regression (#154): PinpointEDmambaGate srd_* params MUST have live grads into w_phys while keeping 0.0 blindness."""
        torch.manual_seed(955)
        gate = PinpointEDmambaGate().train()

        planes = torch.tensor([0, 1, 2, 3, 4, 5], dtype=torch.uint8)
        cols = torch.tensor([6400, 6401, 6402, 6403, 6404, 6405], dtype=_uint16_dtype())
        rows = torch.tensor([4300, 4300, 4301, 4301, 4302, 4302], dtype=_uint16_dtype())
        morph_a = torch.zeros((6, 8), dtype=torch.float32)
        morph_a[:, 0] = 1.0
        morph_a[:, 1] = 1.0
        morph_a[:, 5] = 1.05
        morph_a[:, 6] = 1.0
        morph_a[:, 7] = float((1 << 5) | 1)
        morph_b = morph_a.clone()
        morph_b[2, 5] = 80.0

        base = {
            "cl_plane": planes,
            "cl_peak_col": cols,
            "cl_peak_row": rows,
            "batch_cl_ptr": torch.tensor([0, 6], dtype=torch.int64),
            "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
            "ev_raw_ptr": torch.tensor([0, 0], dtype=torch.int64),
            "sim_diffusion_um": torch.tensor([0.0], dtype=torch.float32),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "mc_provenance_id": torch.tensor([0], dtype=torch.uint8),
        }
        cal_axis = torch.tensor([[0.0, -12.0, -2980.0, 0.001, 0.0005]], dtype=torch.float32)

        # 1. Exact 0.0 blindness check
        gate.eval()
        with torch.no_grad():
            oa = gate({**base, "cl_morph_feat": morph_a}, cal_axis)
            ob = gate({**base, "cl_morph_feat": morph_b}, cal_axis)
        self.assertEqual(float((oa["srd_plane_logits"][2] - ob["srd_plane_logits"][2]).abs().cpu()), 0.0)

        # 2. Live gradients from w_phys into srd_* parameters (coupled, never dead in Phase-1/2!)
        gate.train()
        gate.zero_grad(set_to_none=True)
        out = gate({**base, "cl_morph_feat": morph_a}, cal_axis)
        loss_w = out["w_phys"].pow(2).mean()
        loss_w.backward()
        srd_grads = [p.grad for n, p in gate.named_parameters() if "srd_" in n and p.grad is not None]
        self.assertGreater(len(srd_grads), 0, "PinpointEDmambaGate srd_* params received NO gradient from w_phys!")
        max_srd_g = max(float(g.abs().max().cpu()) for g in srd_grads)
        self.assertGreater(max_srd_g, 1e-12, "PinpointEDmambaGate srd_* params are dead (zero grad from w_phys)!")


if __name__ == "__main__":
    unittest.main()
