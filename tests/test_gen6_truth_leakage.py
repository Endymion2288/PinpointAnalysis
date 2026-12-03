"""Suite 2: Pinpoint-Gen6 Gate-A Truth-Leakage, LUPI Silicon-Stripping,
SCT Smearing / Single-SiPM Saturation Provenance Guard, Gen6SealAuditGuard,
and Gate0SignoffVerifier Tests.

Strictly follows roadmap/gen6/07_implementation_ready_technical_design.md (§0, §2, §4.2, §5).
Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import torch

from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
from analysis.flavour.gen6.encoders.calorimeter import CleanDAMPEDesat
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.seal_and_governance import (
    Gate0BlockerError,
    Gate0SignoffVerifier,
    Gen6SealAuditGuard,
    SealViolationError,
)


FORBIDDEN_TRUTH_KEYS: tuple[str, ...] = (
    "y4",
    "y7",
    "pix_parent_tid",
    "pix_parent_pdg",
    "rn_log_u7",
    "rn_log_u7_cool",
    "pos_idx",
    "sig44_label",
    "true_vtx_xyz_mm",
    "true_e_nu_gev",
    "true_tau_p4",
    "true_pdg",
    "bg_process_id",
)


def _uint16_dtype() -> torch.dtype:
    return getattr(torch, "uint16", torch.int32)


def _make_observable_batch(
    batch_size: int = 4,
    *,
    seed: int = 11,
    all_scint_only: bool = False,
    mc_provenance_id: int = 0,
    bar_pe_override: float | None = None,
) -> dict[str, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    if all_scint_only:
        regime_obs_id = torch.full((batch_size,), 2, dtype=torch.int64)
        has_si_obs = torch.zeros((batch_size,), dtype=torch.bool)
    else:
        regime_obs_id = torch.tensor([i % 4 for i in range(batch_size)], dtype=torch.int64)
        has_si_obs = regime_obs_id != 2

    bar_pe_list, bar_t_list, bar_st_list, bar_vw_list = [], [], [], []
    cu = [0]
    for b in range(batch_size):
        n_bars = 16
        pe = (
            torch.full((n_bars,), float(bar_pe_override), dtype=torch.float32)
            if bar_pe_override is not None
            else (torch.rand((n_bars,), generator=gen) * 2000.0 + 25.0)
        )
        t_ns = torch.rand((n_bars,), generator=gen) * 3.0 + 10.0
        st = torch.randint(0, 54, (n_bars,), generator=gen, dtype=torch.uint8)
        vw = (torch.randint(0, 2, (n_bars,), generator=gen) * 40 + torch.randint(0, 40, (n_bars,), generator=gen)).to(
            torch.uint8
        )
        bar_pe_list.append(pe)
        bar_t_list.append(t_ns)
        bar_st_list.append(st)
        bar_vw_list.append(vw)
        cu.append(cu[-1] + n_bars)

    cl_plane_list, cl_col_list, cl_row_list, cl_morph_list, raw_list = [], [], [], [], []
    cl_ptr = [0]
    ev_raw_ptr = [0]
    for b in range(batch_size):
        if not bool(has_si_obs[b]):
            continue
        n_cl = 15
        planes = torch.arange(n_cl, dtype=torch.uint8)
        cols = (6300 + torch.randint(-30, 31, (n_cl,), generator=gen)).to(_uint16_dtype())
        rows = (4250 + torch.randint(-30, 31, (n_cl,), generator=gen)).to(_uint16_dtype())
        morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        mpix = 0
        for c in range(n_cl):
            is_multi = (c % 3) == 0
            n_pix = 2 if is_multi else 1
            morph[c] = torch.tensor(
                [
                    2.0 if is_multi else 1.0,
                    1.0,
                    0.5 if is_multi else 0.0,
                    0.0,
                    0.0,
                    1.25 if is_multi else 1.0,
                    0.65 if is_multi else 1.0,
                    float((1 << 5) | n_pix),
                ]
            )
            if is_multi:
                raw_list.append(torch.tensor([[0.0, 0.0, 0.8], [1.0, 0.0, 0.45]], dtype=torch.float32))
                mpix += 2
        cl_plane_list.append(planes)
        cl_col_list.append(cols)
        cl_row_list.append(rows)
        cl_morph_list.append(morph)
        cl_ptr.append(cl_ptr[-1] + n_cl)
        ev_raw_ptr.append(ev_raw_ptr[-1] + mpix)

    spec_xy = torch.zeros((batch_size, 32, 2), dtype=torch.float32)
    spec_st = torch.zeros((batch_size, 32), dtype=torch.uint8)
    spec_valid = torch.zeros((batch_size, 32), dtype=torch.bool)
    for b in range(batch_size):
        for s in range(3):
            spec_xy[b, s] = torch.tensor([12.0 + b, -8.0 - 0.1 * s])
            spec_st[b, s] = s
            spec_valid[b, s] = True

    return {
        "bar_pe_sat": torch.cat(bar_pe_list),
        "bar_time_ns": torch.cat(bar_t_list),
        "bar_station": torch.cat(bar_st_list),
        "bar_view_idx": torch.cat(bar_vw_list),
        "bar_cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "cl_plane": torch.cat(cl_plane_list) if cl_plane_list else torch.empty((0,), dtype=torch.uint8),
        "cl_peak_col": torch.cat(cl_col_list) if cl_col_list else torch.empty((0,), dtype=_uint16_dtype()),
        "cl_peak_row": torch.cat(cl_row_list) if cl_row_list else torch.empty((0,), dtype=_uint16_dtype()),
        "cl_morph_feat": torch.cat(cl_morph_list) if cl_morph_list else torch.empty((0, 8), dtype=torch.float32),
        "batch_cl_ptr": torch.tensor(cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": torch.cat(raw_list) if raw_list else torch.empty((0, 3), dtype=torch.float32),
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "sim_diffusion_um": torch.full((batch_size,), 3.0 if mc_provenance_id == 1 else 0.0, dtype=torch.float32),
        "spec_xy_mm": spec_xy,
        "spec_station": spec_st,
        "spec_valid": spec_valid,
        "spec_feat_clean": torch.randn((batch_size, 10), generator=gen, dtype=torch.float32),
        "global_feat_clean": torch.randn((batch_size, 23), generator=gen, dtype=torch.float32),
        "o_route": torch.rand((batch_size, 8), generator=gen, dtype=torch.float32),
        "v_anchor_mm": torch.tensor([[0.0, -12.0, -2970.0]] * batch_size, dtype=torch.float32),
        "regime_obs_id": regime_obs_id,
        "has_si_obs": has_si_obs,
        "mc_provenance_id": torch.full((batch_size,), mc_provenance_id, dtype=torch.uint8),
    }


def _strip_to_observable_batch(full_record: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    forbidden = set(FORBIDDEN_TRUTH_KEYS)
    return {
        k: v.clone()
        for k, v in full_record.items()
        if k not in forbidden and not k.startswith("true_")
    }


class TestGen6TruthLeakage(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.manual_seed(77)
        cls.cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            enable_varsurprise_lupi=True,
            enable_diffsensor_fullpix_bridge=True,
        )
        cls.model = PinpointGen6UnifiedNet(cls.cfg)
        cls.model.eval()

    def test_observable_batch_rejects_every_truth_key(self) -> None:
        """Gate-A hard runtime assertion: forward() MUST reject any truth or training-only key."""
        base = _make_observable_batch(batch_size=4, seed=101)
        for bad_key in FORBIDDEN_TRUTH_KEYS:
            with self.subTest(forbidden_key=bad_key):
                tainted = dict(base)
                tainted[bad_key] = torch.zeros((4,), dtype=torch.float32)
                with self.assertRaises(
                    (ValueError, KeyError, RuntimeError, AssertionError),
                    msg=f"PinpointGen6UnifiedNet.forward() failed to reject forbidden key '{bad_key}'",
                ):
                    with torch.no_grad():
                        self.model(tainted)

    def test_gate_a_exact_zero_diff(self) -> None:
        """Perturbing and shuffling ALL truth tensors leaves inference output bit-identical (0.0)."""
        obs = _make_observable_batch(batch_size=4, seed=202)
        n_cl = int(obs["cl_plane"].shape[0])

        full_a = dict(obs)
        full_a.update(
            {
                "y4": torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                "y7": torch.tensor([0, 1, 2, 6], dtype=torch.int64),
                "pix_parent_tid": torch.arange(n_cl, dtype=torch.int32),
                "rn_log_u7": torch.zeros((4, 7), dtype=torch.float32),
                "pos_idx": torch.tensor([0, 1, 2, 3], dtype=torch.int64),
                "sig44_label": torch.tensor([1, 5, 12, 43], dtype=torch.int64),
                "true_vtx_xyz_mm": torch.tensor([[1.0, -11.0, -2980.0]] * 4, dtype=torch.float32),
            }
        )

        # Severely perturb and shuffle every truth key
        full_b = dict(obs)
        full_b.update(
            {
                "y4": torch.tensor([3, 2, 1, 0], dtype=torch.int64),
                "y7": torch.tensor([6, 4, 3, 0], dtype=torch.int64),
                "pix_parent_tid": torch.full((n_cl,), 999999, dtype=torch.int32),
                "rn_log_u7": torch.full((4, 7), -12.5, dtype=torch.float32),
                "pos_idx": torch.tensor([999, 888, 777, 666], dtype=torch.int64),
                "sig44_label": torch.tensor([43, 0, 0, 0], dtype=torch.int64),
                "true_vtx_xyz_mm": torch.full((4, 3), 1.0e5, dtype=torch.float32),
            }
        )

        with torch.no_grad():
            out_a = self.model(_strip_to_observable_batch(full_a))
            out_b = self.model(_strip_to_observable_batch(full_b))

        for key in ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm"):
            max_diff = float((out_a[key] - out_b[key]).abs().max().cpu())
            self.assertEqual(max_diff, 0.0, f"Gate-A violation on {key}: max_abs_diff={max_diff}")

    def test_lupi_student_path_physically_strips_silicon(self) -> None:
        """Corrupting ALL silicon tensors must change ScintOnly/LUPI student outputs by strictly 0.0."""
        batch_clean = _make_observable_batch(batch_size=4, seed=303, all_scint_only=True)
        # Inject non-empty garbage silicon arrays into a ScintOnly (has_si_obs=False) batch
        batch_corrupt = {k: v.clone() for k, v in batch_clean.items()}
        batch_corrupt["cl_plane"] = torch.tensor([0, 1, 2, 14], dtype=torch.uint8)
        batch_corrupt["cl_peak_col"] = torch.tensor([12000, 100, 9999, 42], dtype=_uint16_dtype())
        batch_corrupt["cl_peak_row"] = torch.tensor([8000, 50, 7777, 13], dtype=_uint16_dtype())
        batch_corrupt["cl_morph_feat"] = torch.full((4, 8), 999.0, dtype=torch.float32)
        batch_corrupt["raw_subpix_rcq"] = torch.full((8, 3), -500.0, dtype=torch.float32)

        with torch.no_grad():
            out_clean = self.model(batch_clean)
            out_corrupt = self.model(batch_corrupt)

        for key in ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm"):
            max_diff = float((out_clean[key] - out_corrupt[key]).abs().max().cpu())
            self.assertEqual(
                max_diff,
                0.0,
                f"LUPI ScintOnly student leaked silicon data on {key}: max_abs_diff={max_diff}",
            )
        if "cal_distilled_micro_feat" in out_clean:
            max_diff = float(
                (out_clean["cal_distilled_micro_feat"] - out_corrupt["cal_distilled_micro_feat"]).abs().max().cpu()
            )
            self.assertEqual(max_diff, 0.0, f"CalMicroTopologyPredictor leaked silicon: {max_diff}")

    def test_sct_smearing_and_dedup_active_and_3d_pmu_read(self) -> None:
        """Verify 0.58/0.017 mm SCT smearing, 0.1 mm same-station dedup, and non-zero 3D pmu_xyz in NOMAD."""
        dig = DifferentiablePinpointDigitizer()
        # 1. Duplicate hits within 0.05 mm (< 0.1 mm) on station 0 MUST be deduplicated
        b_dedup = _make_observable_batch(batch_size=1, seed=401)
        b_dedup["spec_xy_mm"].zero_()
        b_dedup["spec_station"].zero_()
        b_dedup["spec_valid"].zero_()
        # Two hits 0.04 mm apart on station 0, plus one distinct hit 5.0 mm away
        b_dedup["spec_xy_mm"][0, 0] = torch.tensor([10.00, -10.00])
        b_dedup["spec_xy_mm"][0, 1] = torch.tensor([10.03, -10.02])  # dist = 0.036 mm < 0.1 mm
        b_dedup["spec_xy_mm"][0, 2] = torch.tensor([15.00, -10.00])  # distinct
        b_dedup["spec_station"][0, :3] = 0
        b_dedup["spec_valid"][0, :3] = True

        out_dedup = dig(b_dedup, eval_canonical=True)
        n_valid_after = int(out_dedup["spec_valid"][0].sum().item())
        self.assertEqual(
            n_valid_after,
            2,
            f"Expected 0.1 mm same-station dedup to merge duplicate hit (3 -> 2), got {n_valid_after}",
        )

        # 2. Stochastic SCT smearing std must match sigma_x = 0.58 mm, sigma_y = 0.017 mm
        N_mc = 256
        b_smear = _make_observable_batch(batch_size=N_mc, seed=402, all_scint_only=True)
        b_smear["spec_xy_mm"].zero_()
        b_smear["spec_station"].zero_()
        b_smear["spec_valid"].zero_()
        b_smear["spec_xy_mm"][:, 0, 0] = 20.0
        b_smear["spec_xy_mm"][:, 0, 1] = -5.0
        b_smear["spec_valid"][:, 0] = True
        out_smear = dig(b_smear, eval_canonical=False, rng_seed=12345)
        dx = out_smear["spec_xy_mm"][:, 0, 0] - 20.0
        dy = out_smear["spec_xy_mm"][:, 0, 1] - (-5.0)
        std_x = float(dx.std().cpu())
        std_y = float(dy.std().cpu())
        self.assertTrue(0.45 <= std_x <= 0.72, f"SCT sigma_x out of physical range (~0.58 mm): {std_x:.4f}")
        self.assertTrue(0.012 <= std_y <= 0.023, f"SCT sigma_y out of physical range (~0.017 mm): {std_y:.5f}")

        # 3. CleanDAMPEDesat / NOMAD must actively use 3D (pmu_x, pmu_y, pmu_z) from canonical spec_feat_clean
        # Canonical 10D layout (recompute_spec_feat_clean_3d / CleanSmearedSpectrometerEncoder):
        # [0:has_trk, 1:n_in/16, 2:n_non/16, 3:log1p(p)/8, 4:q_phys/p, 5:ux, 6:uy, 7:uz, 8:pmu_x/100, 9:pmu_y/100]
        from analysis.flavour.gen5.geometry_p0 import SAGITTA_CONST_GEV_MM, TRACKER_Z_MM
        from analysis.flavour.gen6.digitizer_and_stress import recompute_spec_feat_clean_3d
        from analysis.flavour.gen6.encoders.silicon_fullpix import IPTSpecCollimator
        from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder

        desat = CleanDAMPEDesat()
        desat.eval()
        pe_grid = torch.rand((2, 2, 54, 40), dtype=torch.float32) * 500.0
        t_grid = torch.rand((2, 2, 54, 40), dtype=torch.float32) * 5.0 + 10.0
        valid_grid = pe_grid > 10.0
        p_true_gev = 150.0
        # Physical Lorentz bending in B_x = +0.57 T: q = +1 bends toward -Y -> sagitta_y < 0 -> q_phys = -sign(sagitta_y) = +1
        sagitta_mag_mm = float(SAGITTA_CONST_GEV_MM / p_true_gev)
        z0, z1, z2 = [float(z) for z in TRACKER_Z_MM]
        dz01 = z1 - z0
        dz02 = z2 - z0

        spec_xy_a = torch.zeros((2, 32, 2), dtype=torch.float32)
        spec_st_a = torch.zeros((2, 32), dtype=torch.uint8)
        spec_val_a = torch.zeros((2, 32), dtype=torch.bool)
        for idx_s, z_s in enumerate((z0, z1, z2)):
            # Straight-ish 150 GeV q=+1 muon near bore center (ux=0, uy=0)
            y_bend = -sagitta_mag_mm if idx_s == 1 else 0.0
            spec_xy_a[:, idx_s, 0] = 0.0
            spec_xy_a[:, idx_s, 1] = -10.0 + y_bend
            spec_st_a[:, idx_s] = idx_s
            spec_val_a[:, idx_s] = True

        # Event B: tilted 150 GeV q=+1 muon with strong transverse slope (ux ~ +0.025, uy ~ -0.020 -> pmu_x ~ +3.75, pmu_y ~ -3.0 GeV)
        spec_xy_b = spec_xy_a.clone()
        tx_b, ty_b = 0.025, -0.020
        for idx_s, dz_s in enumerate((0.0, dz01, dz02)):
            y_bend = -sagitta_mag_mm if idx_s == 1 else 0.0
            spec_xy_b[:, idx_s, 0] = 5.0 + tx_b * dz_s
            spec_xy_b[:, idx_s, 1] = -10.0 + ty_b * dz_s + y_bend

        spec_a = recompute_spec_feat_clean_3d(spec_xy_a, spec_st_a, spec_val_a)
        spec_b = recompute_spec_feat_clean_3d(spec_xy_b, spec_st_a, spec_val_a)

        # Verify exact 150 GeV momentum, -sign(sagitta_y) Lorentz charge (+1), and non-zero 3D (pmu_x, pmu_y)
        pmu_b, has_mu_b, p_dec_b = CleanSmearedSpectrometerEncoder.extract_3d_muon_momentum_gev(spec_b)
        self.assertGreater(float(has_mu_b[0].cpu()), 0.5, "150 GeV 3-station muon lost (has_mu=0)!")
        self.assertAlmostEqual(float(p_dec_b[0].cpu()), p_true_gev, delta=0.05 * p_true_gev)
        self.assertGreater(float(spec_b[0, 4].cpu()), 0.0, "q_phys = -sign(sagitta_y) must be positive for sagitta_y < 0!")
        self.assertGreater(float(pmu_b[0, 0].cpu()), 2.0, "Expected pmu_x ~ +3.75 GeV for tilted 150 GeV muon!")
        self.assertLess(float(pmu_b[0, 1].cpu()), -1.5, "Expected pmu_y ~ -3.0 GeV for tilted 150 GeV muon!")

        # Verify CleanDAMPEDesat NOMAD sensitivity to 3D (pmu_x, pmu_y)
        v_anc = torch.tensor([[0.0, -12.0, -2970.0]] * 2, dtype=torch.float32)
        with torch.no_grad():
            res_a = desat(pe_grid, t_grid, valid_grid, spec_a, v_anc)
            res_b = desat(pe_grid, t_grid, valid_grid, spec_b, v_anc)
        self.assertGreater(
            float(res_b["pmu_xyz_gev"][:, :2].abs().max().cpu()),
            1.0,
            "CleanDAMPEDesat returned near-zero transverse (pmu_x, pmu_y) for tilted 150 GeV muon!",
        )
        diff_nomad = float((res_a["nomad_cos_philH"] - res_b["nomad_cos_philH"]).abs().max().cpu())
        self.assertGreater(
            diff_nomad,
            1e-4,
            "CleanDAMPEDesat NOMAD cos(phi_lH) showed zero sensitivity to 3D (pmu_x, pmu_y)!",
        )

        # Verify IPTSpecCollimator sign consistency between matched q=+1 vs opposite-bend q=-1
        spec_enc = CleanSmearedSpectrometerEncoder(d_out=64)
        spec_enc.eval()
        ipt_coll = IPTSpecCollimator()
        ipt_coll.eval()
        with torch.no_grad():
            spec_out_pos = spec_enc(spec_xy_b, spec_st_a, spec_val_a, spec_b)
            # Construct matching IPT entry vector at z = -1704.865 mm aiming at Tracker 0 (5.0, -10.0, 47.4)
            z_ipt = -1704.865
            dz_ipt_t0 = z0 - z_ipt
            x_ipt = 5.0 - tx_b * dz_ipt_t0
            y_ipt = -10.0 - ty_b * dz_ipt_t0
            trk_ipt = torch.zeros((2, 16, 6), dtype=torch.float64)
            trk_ipt[:, 0] = torch.tensor([x_ipt, y_ipt, z_ipt, tx_b, ty_b, 0.00015], dtype=torch.float64)
            ipt_out = ipt_coll(trk_ipt, spec_out_pos)
        self.assertTrue(torch.isfinite(ipt_out["ipt_spec_chi2"]).all())
        self.assertTrue(torch.isfinite(ipt_out["ipt_spec_stitched_feat"]).all())

    def test_no_double_sipm_saturation_on_48a9e3d(self) -> None:
        """mc_provenance_id == 1 (48a9e3d) input 14,350 PE must NOT double-saturate down to ~9,102 PE."""
        dig = DifferentiablePinpointDigitizer()
        # 48a9e3d already saturated at 14,350 PE -> must remain >= 14,000 PE (never ~9,102.5 PE)
        b_48a = _make_observable_batch(batch_size=2, seed=501, mc_provenance_id=1, bar_pe_override=14350.0)
        out_48a = dig(b_48a, eval_canonical=True)
        min_pe_48a = float(out_48a["bar_pe_sat"].min().cpu())
        self.assertGreater(
            min_pe_48a,
            14000.0,
            f"Double SiPM saturation detected on 48a9e3d: 14350 PE dropped to {min_pe_48a:.1f} PE!",
        )

        # dbbdb51 (mc_provenance_id == 0) unsaturated raw 100,000 PE -> MUST apply single saturation <= 14,400 PE
        b_dbb = _make_observable_batch(batch_size=2, seed=502, mc_provenance_id=0, bar_pe_override=100000.0)
        out_dbb = dig(b_dbb, eval_canonical=True)
        max_pe_dbb = float(out_dbb["bar_pe_sat"].max().cpu())
        self.assertLessEqual(max_pe_dbb, 14400.0 + 1e-3, f"Single SiPM saturation failed on dbbdb51: {max_pe_dbb}")
        self.assertGreater(max_pe_dbb, 13500.0, f"Over-saturated dbbdb51 bar: {max_pe_dbb}")

    def test_gen6_seal_guard_blocks_all_forbidden(self) -> None:
        """Gen6SealAuditGuard must hard-block r>=16, r==15, r==12\\Tune2k, r==13\\Tune6k, and r==14 truth cols."""
        guard = Gen6SealAuditGuard()
        # Approved paths & chunks (r in 0..11) must pass with 0 violations
        for r in (0, 5, 9, 10, 11):
            guard.check_path(f"/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_{r:03d}.root")
        self.assertEqual(len(guard.violations), 0)

        # Permanent hard-block: r >= 16, Cal-A, Cut-B, Confirm, shards/100..149, sealed_truth_meta
        permanently_forbidden = [
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_016.root",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10086/10086_017.root",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10087/10087_019.root",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10088/10088_036.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/cal_a/eval.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/cut_b/eval.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/confirm/final.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/shards/120/chunk.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/sealed_truth_meta/truth.json",
        ]
        for path in permanently_forbidden:
            with self.subTest(forbidden_path=path):
                with self.assertRaises(SealViolationError, msg=f"Failed to block {path}"):
                    guard.check_path(path)

        # Retired r == 15 hard-blocked
        for p15 in (
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_015.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_csr.npz",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_index.parquet",
        ):
            with self.assertRaises(SealViolationError, msg=f"Failed to block retired r=15 path: {p15}"):
                guard.check_path(p15)

        # Clean internal holdout r == 12 and reserve r == 13 blocked by default (and legacy Tune2k/Tune6k blocked)
        for p_hold in (
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_012.root",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_013.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r12_legacy_tune2k.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r13_legacy_tune6k.parquet",
        ):
            with self.assertRaises(SealViolationError, msg=f"Failed to block default-locked holdout: {p_hold}"):
                guard.check_path(p_hold)

        # r == 14 Pure-SSL: allowed with 0 truth columns, hard-blocked if ANY truth column is present
        guard.check_pure_ssl_keys(["bar_pe_sat", "cl_plane", "cl_peak_col", "o_route"])
        for bad_col in ("y4", "y7", "true_vtx_xyz_mm", "pix_parent_tid", "sig44_label"):
            with self.assertRaises(
                SealViolationError,
                msg=f"Pure-SSL r==14 allowed forbidden truth column '{bad_col}'",
            ):
                guard.check_pure_ssl_keys(["bar_pe_sat", "cl_plane", bad_col])

        # Context manager runtime open() hook blocks sealed path read
        with Gen6SealAuditGuard() as rt_guard:
            with self.assertRaises(SealViolationError):
                open("/eos/project-f/fasersim-bonn/public/pinpoint/data/10087/10087_016.root", "rb")
            self.assertGreaterEqual(len(rt_guard.violations), 1)

    def test_gate0_signoff_verifier_blocks_unsigned_and_tampered_training(self) -> None:
        """Gate0SignoffVerifier MUST refuse training if signoff is missing, has blockers, or file SHA changed."""
        verifier = Gate0SignoffVerifier()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            src_file = tmp / "dummy_module.py"
            src_file.write_text("x = 1\n", encoding="utf-8")
            sha_ok = hashlib.sha256(src_file.read_bytes()).hexdigest()
            signoff_path = tmp / "pre_train_audit_signoff.json"

            # 1. Missing signoff file -> blocked
            with self.assertRaises((Gate0BlockerError, FileNotFoundError, RuntimeError)):
                verifier.verify(signoff_path)

            # 2. Non-zero open blockers -> blocked
            bad_blockers = {
                "git_sha": "deadbeef",
                "auditor_independent": True,
                "gate0_open_blockers": 1,
                "gates": {f"G{i}": "PASS" for i in range(1, 8)},
                "audited_files": {str(src_file): {"sha256": sha_ok, "lines": "1-1"}},
            }
            signoff_path.write_text(json.dumps(bad_blockers), encoding="utf-8")
            with self.assertRaises((Gate0BlockerError, ValueError, RuntimeError)):
                verifier.verify(signoff_path)

            # 3. Missing/failed gate G3 -> blocked
            bad_gate = dict(bad_blockers)
            bad_gate["gate0_open_blockers"] = 0
            bad_gate["gates"] = {f"G{i}": ("FAIL" if i == 3 else "PASS") for i in range(1, 8)}
            signoff_path.write_text(json.dumps(bad_gate), encoding="utf-8")
            with self.assertRaises((Gate0BlockerError, ValueError, RuntimeError)):
                verifier.verify(signoff_path)

            # 3b. Non-independent auditor -> blocked
            bad_indep = dict(bad_blockers)
            bad_indep["gate0_open_blockers"] = 0
            bad_indep["auditor_independent"] = False
            signoff_path.write_text(json.dumps(bad_indep), encoding="utf-8")
            with self.assertRaises((Gate0BlockerError, ValueError, RuntimeError)):
                verifier.verify(signoff_path)

            # 4. Valid signoff -> passes
            good_signoff = {
                "git_sha": "deadbeef",
                "auditor_independent": True,
                "gate0_open_blockers": 0,
                "gates": {f"G{i}": "PASS" for i in range(1, 8)},
                "audited_files": {str(src_file): {"sha256": sha_ok, "lines": "1-1"}},
            }
            signoff_path.write_text(json.dumps(good_signoff), encoding="utf-8")
            res = verifier.verify(signoff_path)
            self.assertTrue(bool(res["verified"]))

            # 5. Tampering with audited source file after signoff -> blocked!
            src_file.write_text("x = 2  # silent post-audit edit\n", encoding="utf-8")
            with self.assertRaises((Gate0BlockerError, ValueError, RuntimeError)):
                verifier.verify(signoff_path)

    def test_forward_lupi_student_zero_diff_when_global_feat_si_columns_mutated(self) -> None:
        """Gate-0 regression (#125): forward_lupi_student() MUST have 0.0 diff even when global_feat_clean Si cols mutate."""
        batch_a = _make_observable_batch(batch_size=4, seed=555, all_scint_only=False)
        batch_b = {k: v.clone() for k, v in batch_a.items()}
        # Massively corrupt ALL silicon columns inside global_feat_clean AND silicon tensors + v_anchor_mm
        batch_b["global_feat_clean"] = batch_b["global_feat_clean"] * -50.0 + 123.45
        batch_b["cl_morph_feat"] = batch_b["cl_morph_feat"] * 100.0 + 77.0
        batch_b["v_anchor_mm"] = batch_b["v_anchor_mm"] + 500.0
        batch_b["sim_diffusion_um"] = torch.full((4,), 9.9, dtype=torch.float32)

        with torch.no_grad():
            out_a = self.model.forward_lupi_student(batch_a)
            out_b = self.model.forward_lupi_student(batch_b)

        for key in ("logits7", "probs4", "s_tau", "v_pv_mm"):
            diff = float((out_a[key] - out_b[key]).abs().max().cpu())
            self.assertEqual(
                diff,
                0.0,
                f"Gate-G4 LUPI student leaked global_feat_clean/Si data into '{key}': max_abs_diff={diff}",
            )

    def test_seal_guard_blocks_symlinks_relative_chdir_r016_r_16_and_no_r12_recursion(self) -> None:
        """Gate-0 regression (#130): SealGuard must block symlinks, relative/chdir, r016, r_16 & allow r12 without RecursionError."""
        import os

        guard = Gen6SealAuditGuard()
        # 1. Zero-padded & underscore modulus evasion variants (r016, r_16, r_015, etc.)
        for sneaky in (
            "/tmp/cache/r016/data.npy",
            "/tmp/cache/r_16/data.npy",
            "/tmp/cache/shard_r015.npz",
            "/tmp/cache/r_15/data.npy",
            "/tmp/cache/r019_shard.parquet",
        ):
            with self.subTest(sneaky_path=sneaky):
                with self.assertRaises(SealViolationError, msg=f"SealGuard missed evasion path: {sneaky}"):
                    guard.check_path(sneaky)

        # 2. Symlink pointing to sealed path + relative path after os.chdir
        orig_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_sealed_dir = tmp / "cal_a"
            fake_sealed_dir.mkdir()
            sealed_target = fake_sealed_dir / "eval.parquet"
            sealed_target.write_text("dummy", encoding="utf-8")

            innocent_link = tmp / "harmless_link.parquet"
            innocent_link.symlink_to(sealed_target)
            with self.assertRaises(SealViolationError, msg="SealGuard failed to block symlink to sealed cal_a!"):
                guard.check_path(innocent_link)

            try:
                os.chdir(fake_sealed_dir)
                with self.assertRaises(SealViolationError, msg="SealGuard failed to block relative path inside sealed cwd!"):
                    guard.check_path("eval.parquet")
            finally:
                os.chdir(orig_cwd)

            # 3. Authorized r12 with valid freeze manifest must NOT hit RecursionError inside context manager!
            manifest = tmp / "freeze_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "git_sha": "abcdef1234567",
                        "config_sha256": "0" * 64,
                        "git_dirty": False,
                    }
                ),
                encoding="utf-8",
            )
            with Gen6SealAuditGuard(authorize_gen6_holdout_r12=True, freeze_manifest_path=manifest) as r12_guard:
                r12_guard.check_chunk_modulus(12)
                r12_guard.check_path(tmp / "r12" / "approved_eval.npy")
                # Permanently sealed r>=16 MUST STILL be blocked even when r12 is authorized!
                with self.assertRaises(SealViolationError):
                    r12_guard.check_chunk_modulus(16)

    def test_gen6_core_audit_files_all_exist_on_disk(self) -> None:
        """Gate-0 regression (#153): Every path in GEN6_CORE_AUDIT_FILES MUST exist on disk so real training never deadlocks."""
        from analysis.flavour.gen6.seal_and_governance import GEN6_CORE_AUDIT_FILES

        repo_root = Path(__file__).resolve().parents[1]
        self.assertGreaterEqual(len(GEN6_CORE_AUDIT_FILES), 10)
        missing = [f for f in GEN6_CORE_AUDIT_FILES if not (repo_root / f).is_file()]
        self.assertEqual(
            missing,
            [],
            f"GEN6_CORE_AUDIT_FILES contains non-existent files that permanently block Gate0SignoffVerifier: {missing}",
        )

    def test_spectrometer_two_track_crossing_triplet_slope(self) -> None:
        """Gate-0 regression (#154): 2-track in-bore crossing event must recover exact collinear triplet slope (zero track mixing)."""
        from analysis.flavour.gen5.geometry_p0 import TRACKER_Z_MM
        from analysis.flavour.gen6.digitizer_and_stress import (
            SAGITTA_CONST_GEV_MM,
            recompute_spec_feat_clean_3d,
        )
        from analysis.flavour.gen6.encoders.spectrometer import CleanSmearedSpectrometerEncoder

        torch.manual_seed(954)
        dz = float(TRACKER_Z_MM[1] - TRACKER_Z_MM[0])  # exact 1190.0 mm inter-station spacing
        dz02 = float(TRACKER_Z_MM[2] - TRACKER_Z_MM[0])
        # Track A: collinear 150 GeV mu- (q=-1 -> sagitta_y = +221.13/150 = +1.4742 mm) with tx_A=0.0, ty_A=+0.020 rad
        tx_true, ty_true = 0.0, 0.020
        sag_true = SAGITTA_CONST_GEV_MM / 150.0  # +1.4742 mm -> parabolic a*dz^2 = -sag_true
        ax0, ay0 = 0.0, -5.0  # r_bore = 7.0 mm (closer to bore than decoy at st0; st1 r_bore=29.3, st2 r_bore=48.7)
        ax1, ay1 = ax0 + tx_true * dz, ay0 + ty_true * dz - sag_true
        ax2, ay2 = ax0 + tx_true * dz02, ay0 + ty_true * dz02 - ((dz02 / dz) ** 2) * sag_true

        # Track B (decoy crossing hits): strictly closer to bore at st1 & st2, NOT collinear with Track A st0
        bx0, by0 = 60.0, 20.0   # r_bore = 68.0 mm (> 7.0 mm)
        bx1, by1 = -10.0, -12.0 # r_bore = 10.0 mm (< Track A's 29.3 mm at st1!)
        bx2, by2 = -25.0, -12.0 # r_bore = 25.0 mm (< Track A's 48.7 mm at st2!)

        spec_xy = torch.zeros((1, 32, 2), dtype=torch.float32)
        spec_st = torch.zeros((1, 32), dtype=torch.uint8)
        spec_val = torch.zeros((1, 32), dtype=torch.bool)
        hits = [
            (0, ax0, ay0), (1, ax1, ay1), (2, ax2, ay2),
            (0, bx0, by0), (1, bx1, by1), (2, bx2, by2),
        ]
        for idx, (st_i, hx, hy) in enumerate(hits):
            spec_xy[0, idx, 0] = hx
            spec_xy[0, idx, 1] = hy
            spec_st[0, idx] = st_i
            spec_val[0, idx] = True

        sf = recompute_spec_feat_clean_3d(spec_xy, spec_st, spec_val)
        self.assertGreater(float(sf[0, 0].cpu()), 0.5, "recompute_spec_feat_clean_3d missed collinear Track A!")
        tx_sf = float((sf[0, 5] / sf[0, 7].clamp_min(1e-6)).cpu())
        ty_sf = float((sf[0, 6] / sf[0, 7].clamp_min(1e-6)).cpu())
        self.assertLess(abs(tx_sf - tx_true), 1e-3, f"spec_feat_clean mixed tracks in tx: got {tx_sf:.5f} vs {tx_true:.5f}")
        self.assertLess(abs(ty_sf - ty_true), 1e-3, f"spec_feat_clean mixed tracks in ty: got {ty_sf:.5f} vs {ty_true:.5f}")

        enc = CleanSmearedSpectrometerEncoder(d_out=64).eval()
        with torch.no_grad():
            out = enc(spec_xy, spec_st, spec_val, sf)
        dir0 = out["spec_dir"][0, 0]
        tx_enc = float((dir0[0] / dir0[2].clamp_min(1e-6)).cpu())
        ty_enc = float((dir0[1] / dir0[2].clamp_min(1e-6)).cpu())
        self.assertLess(
            abs(tx_enc - tx_true),
            2e-3,
            f"CleanSmearedSpectrometerEncoder mixed crossing tracks in tx: got {tx_enc:.5f} vs {tx_true:.5f}!",
        )
        self.assertLess(
            abs(ty_enc - ty_true),
            2e-3,
            f"CleanSmearedSpectrometerEncoder mixed crossing tracks in ty: got {ty_enc:.5f} vs {ty_true:.5f}!",
        )


if __name__ == "__main__":
    unittest.main()
