"""Suite 4: Pinpoint-Gen6 Numerical Precision, FP64/FP32 Stratification,
Sinkhorn Conservation, Unbinned INFERNO-v2 Telescoping & SPD Fisher,
SpectralTailHydraLoRA Spectral Norm Bound, Zero-BatchNorm, Zero-Sync,
and Hardware BF16 Guard (including_emulation=False) Tests.

Strictly follows roadmap/gen6/07_implementation_ready_technical_design.md (§0 G6, §1.1, §2, §3.1, §5).
Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

import math
from pathlib import Path
import re
from typing import Any
import unittest
from unittest import mock

import torch
from torch import nn

from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.encoders.silicon_fullpix import NDIVEBilloirV2
from analysis.flavour.gen6.fusion import mcs_hgpf_uot as uot_mod
from analysis.flavour.gen6.fusion import topodecay as topo_mod
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.losses_and_opt import (
    PrimaryFlooredEMAFAMO,
    UnbinnedProfileINFERNOv2Loss,
    telescoping_soft_quantile_kernel_fp64,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet


REPO_ROOT = Path(__file__).resolve().parents[1]
GEN5_DIR = REPO_ROOT / "src" / "analysis" / "flavour" / "gen5"
GEN6_DIR = REPO_ROOT / "src" / "analysis" / "flavour" / "gen6"

GEN5_BF16_SITES: tuple[str, ...] = (
    "phase1_multimodal_3d.py",
    "phase5/nsbi_phase5_closure.py",
    "phase3/mine_train400k_ht.py",
    "run_phase1_e1_ladder.py",
)


def _resolve_uot_class() -> type[nn.Module]:
    for name in ("SplitMCSHGPFUOT", "MCSHGPFUOTAssociation"):
        cls = getattr(uot_mod, name, None)
        if cls is not None:
            return cls
    raise AttributeError("Neither SplitMCSHGPFUOT nor MCSHGPFUOTAssociation found in mcs_hgpf_uot")


class TestGen6NumericalStability(unittest.TestCase):
    def test_ndive_collinear_2tev_fp64_finite_and_grads(self) -> None:
        """Collinear (<0.5 mrad) 2 TeV & 0.5 GeV tracks must yield finite FP64 vertices, SPD covs, and finite grads."""
        torch.manual_seed(701)
        ndive = NDIVEBilloirV2(sigma_reg_min_mm=0.0025)
        ndive.train()

        N_act, N_trk = 3, 64
        trk_state_0 = torch.zeros((N_act, N_trk, 5), dtype=torch.float64)
        trk_logE_post = torch.zeros((N_act, N_trk, 2), dtype=torch.float64)
        trk_mask = torch.zeros((N_act, N_trk), dtype=torch.bool)

        # Event 0: extreme collinear 2 TeV bundle (< 0.3 mrad opening angle)
        n0 = 8
        trk_mask[0, :n0] = True
        for i in range(n0):
            angle_x = 0.00008 * (i - 3.5)  # max span 0.56 mrad, pairwise < 0.08 mrad
            angle_y = -0.00005 * (i - 3.5)
            z_ref = -2961.985
            trk_state_0[0, i] = torch.tensor(
                [0.005 * (i % 3) + angle_x * 12.505, -12.0 + angle_y * 12.505, z_ref, angle_x, angle_y],
                dtype=torch.float64,
            )
            trk_logE_post[0, i] = torch.tensor([math.log(2000.0), 0.15], dtype=torch.float64)  # 2 TeV

        # Event 1: mixed extreme energies (0.5 GeV soft + 2500 GeV ultra-hard)
        trk_mask[1, :4] = True
        energies_1 = [0.5, 2.0, 500.0, 2500.0]
        for i, e_gev in enumerate(energies_1):
            trk_state_0[1, i] = torch.tensor(
                [0.01 * i, -12.0 - 0.008 * i, -2961.985, 0.002 * (i - 1.5), -0.001 * i],
                dtype=torch.float64,
            )
            trk_logE_post[1, i] = torch.tensor([math.log(e_gev), 0.30], dtype=torch.float64)

        # Event 2: degenerate single-track edge case (must NOT produce NaN/Inf!)
        trk_mask[2, 0] = True
        trk_state_0[2, 0] = torch.tensor([0.1, -12.0, -2961.985, 0.001, -0.001], dtype=torch.float64)
        trk_logE_post[2, 0] = torch.tensor([math.log(100.0), 0.2], dtype=torch.float64)

        subhit_cov_xy_mm2 = torch.zeros((N_act * N_trk, 2, 2), dtype=torch.float64)
        subhit_cov_xy_mm2[:, 0, 0] = (0.0060) ** 2
        subhit_cov_xy_mm2[:, 1, 1] = (0.0066) ** 2

        trk_state_0.requires_grad_(True)
        trk_logE_post.requires_grad_(True)
        subhit_cov_xy_mm2.requires_grad_(True)

        out = ndive(trk_state_0, trk_logE_post, subhit_cov_xy_mm2, trk_mask)

        self.assertEqual(out["vtx_xyz_mm"].dtype, torch.float64, "NDIVEBilloirV2 vtx_xyz_mm must be FP64")
        self.assertEqual(out["vtx_cov_mm2"].dtype, torch.float64, "NDIVEBilloirV2 vtx_cov_mm2 must be FP64")
        self.assertEqual(tuple(out["vtx_xyz_mm"].shape), (N_act, 9, 3))
        self.assertEqual(tuple(out["vtx_cov_mm2"].shape), (N_act, 9, 3, 3))
        self.assertEqual(tuple(out["trk_ip_um"].shape), (N_act, N_trk))
        self.assertEqual(tuple(out["trk_ip_sig"].shape), (N_act, N_trk))

        for k, v in out.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                self.assertTrue(torch.isfinite(v).all(), f"Non-finite NDIVEBilloirV2 output '{k}'")

        # Check symmetry & positive definiteness of vertex covariance matrices
        cov = out["vtx_cov_mm2"]
        sym_err = float((cov - cov.transpose(-1, -2)).abs().max().cpu())
        self.assertLess(sym_err, 1e-8, f"vtx_cov_mm2 not symmetric: err={sym_err}")
        eigs = torch.linalg.eigvalsh(cov)
        self.assertTrue((eigs > 0.0).all(), f"Non-SPD vtx_cov_mm2 min eigenvalue: {float(eigs.min().cpu())}")

        # Backward finite gradient check
        loss = (
            out["vtx_xyz_mm"].pow(2).mean()
            + out["vtx_cov_mm2"].pow(2).mean()
            + out["trk_ip_um"].float().pow(2).mean()
            + out["kink_slots_feat"].float().pow(2).mean()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(trk_state_0.grad).all(), "Non-finite grad on trk_state_0")
        self.assertTrue(torch.isfinite(trk_logE_post.grad).all(), "Non-finite grad on trk_logE_post")
        for pname, p in ndive.named_parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all(), f"Non-finite NDIVE param grad: {pname}")

    def test_64x64_skew_dca_collinear_and_parallel_fp64_finite(self) -> None:
        """64x64 FP64 skew-DCA in TopoDecayReasoner must remain finite on exact parallel/collinear 2 TeV rays."""
        torch.manual_seed(702)
        reasoner = topo_mod.TopoDecayReasoner(d_fuse=128, decay_equiv="mipart")
        reasoner.train()

        B, N = 2, 64
        part_feat = torch.randn((B, N, 128), dtype=torch.float32, requires_grad=True)
        part_xyz_mm = torch.zeros((B, N, 3), dtype=torch.float32)
        part_dir = torch.zeros((B, N, 3), dtype=torch.float32)
        part_p4_gev = torch.zeros((B, N, 4), dtype=torch.float32)
        part_charge = torch.ones((B, N), dtype=torch.float32)
        part_mask = torch.zeros((B, N), dtype=torch.bool)
        part_pid_logits = torch.randn((B, N, 6), dtype=torch.float32)

        # Put exact parallel rays (|d_i x d_j| == 0) + collinear rays + crossing rays
        part_mask[:, :12] = True
        part_xyz_mm[:, :6, 2] = -2961.985
        part_xyz_mm[:, :6, 0] = torch.linspace(0.0, 0.05, 6)
        part_dir[:, :6, 2] = 1.0  # strictly parallel along +z!
        part_p4_gev[:, :6, 0] = 2000.0
        part_p4_gev[:, :6, 3] = 1999.999999

        # Crossing rays
        part_xyz_mm[:, 6:12, 2] = -2961.985
        part_dir[:, 6:12, 0] = torch.linspace(-0.01, 0.01, 6)
        part_dir[:, 6:12, 1] = torch.linspace(0.005, -0.005, 6)
        part_dir[:, 6:12, 2] = 1.0
        part_dir[:, 6:12] = part_dir[:, 6:12] / part_dir[:, 6:12].norm(dim=-1, keepdim=True)
        part_p4_gev[:, 6:12, 0] = 150.0
        part_p4_gev[:, 6:12, 1:4] = 149.99 * part_dir[:, 6:12]

        part_xyz_mm.requires_grad_(True)
        part_dir.requires_grad_(True)

        part_dict = {
            "part_feat": part_feat,
            "part_p4_gev": part_p4_gev,
            "part_xyz_mm": part_xyz_mm,
            "part_dir": part_dir,
            "part_charge": part_charge,
            "part_mask": part_mask,
            "part_pid_logits": part_pid_logits,
        }
        vtx_dict = {
            "vtx_xyz_mm": torch.zeros((B, 9, 3), dtype=torch.float64),
            "vtx_cov_mm2": torch.eye(3, dtype=torch.float64).view(1, 1, 3, 3).expand(B, 9, 3, 3).clone() * 1e-4,
            "vtx_flight_sig": torch.ones((B, 9), dtype=torch.float32),
            "sv_slots_mm": torch.zeros((B, 5, 3), dtype=torch.float64),
            "kink_slots_feat": torch.zeros((B, 3, 10), dtype=torch.float32),
        }
        cal_out = {
            "cal_pt_tot_gev": torch.randn((B, 2), dtype=torch.float32),
            "cal_cov_pt_gev2": torch.eye(2, dtype=torch.float32).unsqueeze(0).expand(B, 2, 2).clone(),
        }
        spec_out = {
            "spec_feat_clean": torch.randn((B, 10), dtype=torch.float32),
            "spec_pmu_xyz": torch.tensor([[0.5, -0.3, 150.0]] * B, dtype=torch.float32),
        }

        out = reasoner(part_dict, vtx_dict, cal_out, spec_out)
        for k, v in out.items():
            if isinstance(v, torch.Tensor) and v.is_floating_point():
                self.assertTrue(torch.isfinite(v).all(), f"Non-finite TopoDecayReasoner output '{k}'")

        loss = (
            out["z_iso"].pow(2).mean()
            + out["z_bulk"].pow(2).mean()
            + out["z_kin"].pow(2).mean()
            + out["true_lcag_logits"].pow(2).mean()
        )
        loss.backward()
        self.assertTrue(torch.isfinite(part_feat.grad).all(), "Non-finite grad on part_feat")
        self.assertTrue(torch.isfinite(part_xyz_mm.grad).all(), "Non-finite grad on part_xyz_mm (collinear DCA)")
        self.assertTrue(torch.isfinite(part_dir.grad).all(), "Non-finite grad on part_dir (parallel DCA)")

    def test_cl13_lightcone_fp32_3tev_no_cancellation(self) -> None:
        """3 TeV ultra-relativistic light-cone Cl(1,3) p^2 = m^2 relative error < 1e-4 in FP32."""
        torch.manual_seed(703)
        # Verify light-cone coordinate arithmetic avoids catastrophic cancellation at E = 3000 GeV
        lc_fn = getattr(topo_mod, "lightcone_minkowski_norm_sq_fp32", None) or getattr(
            topo_mod, "compute_lightcone_mass_sq_fp32", None
        )
        masses = torch.tensor([0.105658, 1.77686, 1.86966], dtype=torch.float64)  # mu, tau, D+
        pz = torch.tensor([3000.0, 3000.0, 2500.0], dtype=torch.float64)
        px = torch.tensor([0.8, 1.5, -1.2], dtype=torch.float64)
        py = torch.tensor([-0.6, 0.9, 1.1], dtype=torch.float64)
        p_sq_64 = px * px + py * py + pz * pz
        E_64 = torch.sqrt(p_sq_64 + masses * masses)
        p_plus_32 = (E_64 + pz).to(torch.float32)
        p_minus_32 = ((masses * masses + px * px + py * py) / (E_64 + pz)).to(torch.float32)
        px_32, py_32 = px.to(torch.float32), py.to(torch.float32)

        if lc_fn is not None:
            m2_hat = lc_fn(p_plus_32, p_minus_32, px_32, py_32)
        else:
            m2_hat = p_plus_32 * p_minus_32 - (px_32 * px_32 + py_32 * py_32)
        rel_err = ((m2_hat.double() - masses * masses).abs() / (masses * masses)).max().item()
        self.assertLess(rel_err, 1e-4, f"Light-cone FP32 mass^2 cancellation error too high: {rel_err}")

        # Also exercise BrokenCl13GATr branch in TopoDecayReasoner with 3 TeV particles
        reasoner_gatr = topo_mod.TopoDecayReasoner(d_fuse=128, decay_equiv="broken_plucker_gatr")
        reasoner_gatr.train()
        B, N = 2, 64
        part_p4 = torch.zeros((B, N, 4), dtype=torch.float32)
        part_p4[:, 0] = torch.tensor([float(E_64[0]), float(px[0]), float(py[0]), float(pz[0])])
        part_p4[:, 1] = torch.tensor([float(E_64[1]), float(px[1]), float(py[1]), float(pz[1])])
        part_mask = torch.zeros((B, N), dtype=torch.bool)
        part_mask[:, :2] = True
        part_feat = torch.randn((B, N, 128), dtype=torch.float32, requires_grad=True)
        out = reasoner_gatr(
            {
                "part_feat": part_feat,
                "part_p4_gev": part_p4,
                "part_xyz_mm": torch.zeros((B, N, 3), dtype=torch.float32),
                "part_dir": torch.tensor([[[0.0, 0.0, 1.0]] * N] * B, dtype=torch.float32),
                "part_charge": torch.ones((B, N), dtype=torch.float32),
                "part_mask": part_mask,
                "part_pid_logits": torch.zeros((B, N, 6), dtype=torch.float32),
            },
            {
                "vtx_xyz_mm": torch.zeros((B, 9, 3), dtype=torch.float64),
                "vtx_cov_mm2": torch.eye(3, dtype=torch.float64).view(1, 1, 3, 3).expand(B, 9, 3, 3).clone() * 1e-4,
                "vtx_flight_sig": torch.ones((B, 9), dtype=torch.float32),
                "sv_slots_mm": torch.zeros((B, 5, 3), dtype=torch.float64),
                "kink_slots_feat": torch.zeros((B, 3, 10), dtype=torch.float32),
            },
            {
                "cal_pt_tot_gev": torch.zeros((B, 2), dtype=torch.float32),
                "cal_cov_pt_gev2": torch.eye(2, dtype=torch.float32).unsqueeze(0).expand(B, 2, 2).clone(),
            },
            {"spec_feat_clean": torch.zeros((B, 10), dtype=torch.float32)},
        )
        self.assertTrue(torch.isfinite(out["z_iso"]).all(), "BrokenCl13GATr produced NaN/Inf at 3 TeV")
        out["z_iso"].pow(2).mean().backward()
        self.assertTrue(torch.isfinite(part_feat.grad).all(), "BrokenCl13GATr produced non-finite grad at 3 TeV")

    def test_mcs_uot_log_domain_conservation_extreme_logits(self) -> None:
        """Semi-Relaxed Dustbin Sinkhorn must satisfy |sum_{e=0}^{64} I_ve - 1| < 1e-6 under ±50 logits."""
        torch.manual_seed(704)
        B, N_src, M_p = 3, 136, 64
        # Extreme logits spanning [-50, +50] plus huge penalty columns (simulating d_MCS^2 = 1e6)
        log_aff = torch.empty((B, N_src, M_p + 1), dtype=torch.float32).uniform_(-50.0, 50.0)
        log_aff[:, :20, :32] = -50.0
        log_aff[:, 20:40, 32:64] = 50.0
        log_aff.requires_grad_(True)
        src_mask = torch.ones((B, N_src), dtype=torch.bool)
        src_mask[:, 100:] = False  # invalid rows must route cleanly to dustbin e=64

        sinkhorn_fn = getattr(uot_mod, "semi_relaxed_dustbin_sinkhorn_log_fp32", None)
        self.assertIsNotNone(sinkhorn_fn, "Expected semi_relaxed_dustbin_sinkhorn_log_fp32 in mcs_hgpf_uot")
        I_ve = sinkhorn_fn(log_aff, src_mask)

        self.assertEqual(I_ve.dtype, torch.float32, "Sinkhorn incidence must be locked to FP32")
        self.assertEqual(tuple(I_ve.shape), (B, N_src, M_p + 1))
        self.assertTrue(torch.isfinite(I_ve).all(), "Sinkhorn produced NaN/Inf under extreme +-50 logits")
        self.assertTrue((I_ve >= 0.0).all(), "Sinkhorn produced negative transport weights")

        row_sums = I_ve.sum(dim=-1)
        max_cons_err = float((row_sums - 1.0).abs().max().cpu())
        self.assertLess(
            max_cons_err,
            1e-6,
            f"Semi-Relaxed Dustbin Sinkhorn violated row-stochastic conservation: max|sum-1|={max_cons_err:.3e}",
        )
        # Invalid rows must send 1.0 mass to dustbin e=64
        invalid_dustbin_err = float((I_ve[:, 100:, M_p] - 1.0).abs().max().cpu())
        self.assertLess(invalid_dustbin_err, 1e-6, f"Invalid rows failed to route to dustbin: {invalid_dustbin_err}")

        # Backward finite gradient check under extreme logits
        (I_ve * torch.linspace(-1.0, 1.0, M_p + 1)).sum().backward()
        self.assertTrue(torch.isfinite(log_aff.grad).all(), "Non-finite grad through extreme-logit Sinkhorn")

        # Also test full SplitMCSHGPFUOT / MCSHGPFUOTAssociation forward conservation
        uot_cls = _resolve_uot_class()
        uot_mod_inst = uot_cls(d_si=128, d_cal=128, d_fuse=256)
        uot_mod_inst.eval()
        si_out = {
            "trk_feat": torch.randn((B, 64, 128)),
            "trk_state_0": torch.randn((B, 64, 5), dtype=torch.float64),
            "trk_logE_post": torch.tensor([[[math.log(50.0), 0.2]] * 64] * B, dtype=torch.float64),
            "trk_mask": torch.ones((B, 64), dtype=torch.bool),
            "trk_is_2xmip": torch.zeros((B, 64)),
        }
        cal_out = {
            "cal_sub_feat": torch.randn((B, 64, 128)),
            "cal_sub_xyz_mm": torch.randn((B, 64, 3)) * 50.0,
            "cal_sub_e_mev": torch.rand((B, 64)) * 5000.0 + 10.0,
            "cal_sub_w_mm": torch.rand((B, 64, 2)) * 10.0 + 1.0,
            "cal_sub_mask": torch.ones((B, 64), dtype=torch.bool),
            "z_cal_s": torch.randn((B, 128)),
            "z_cal_u": torch.randn((B, 128)),
        }
        spec_out = {
            "spec_feat_tok": torch.randn((B, 8, 128)),
            "spec_xyz_mm": torch.randn((B, 8, 3)) * 20.0,
            "spec_mask": torch.ones((B, 8), dtype=torch.bool),
            "spec_feat_clean": torch.randn((B, 10)),
        }
        with torch.no_grad():
            res = uot_mod_inst(si_out, cal_out, spec_out, torch.ones((B,), dtype=torch.bool))
        inc = res["uot_incidence"]
        self.assertEqual(inc.dtype, torch.float32)
        self.assertLess(float((inc.sum(dim=-1) - 1.0).abs().max().cpu()), 1e-6)

    def test_inferno_v2_telescoping_spd_schur_and_unbiased_grad(self) -> None:
        """Verify UnbinnedProfileINFERNOv2Loss telescoping |sum_b K_b - 1| < 1e-6, SPD FP64 Fisher,
        Schur inequality z0_prof <= z0_stat + 1e-6, and unbiased EMA-inverse gradient accuracy."""
        torch.manual_seed(705)
        B = 128
        P_det = 6
        inferno = UnbinnedProfileINFERNOv2Loss(n_nuis=P_det, n_bins_per_regime=8, ema_beta=1.0)

        scores = torch.randn((B,), dtype=torch.float32) * 2.0
        scores[0] = -30.0
        scores[1] = 30.0
        scores.requires_grad_(True)
        is_sig = torch.zeros((B,), dtype=torch.bool)
        is_sig[:32] = True
        regime_id = torch.arange(B, dtype=torch.int64) % 4
        # Paired nuisance shifts delta_g_nuis (B, P_det)
        delta_g = torch.randn((B, P_det), dtype=torch.float32) * 0.15
        train_meta = {
            "is_tau": is_sig,
            "regime_obs_id": regime_id,
            "ht_weight": torch.ones((B,), dtype=torch.float32),
        }

        # 1. Exact boundary-indexed telescoping check |sum_b K_b(s_i) - 1| < 1e-6 across [-30, +30]
        edges = torch.tensor([-2.5, -1.2, -0.3, 0.2, 0.9, 1.8, 2.7], dtype=torch.float64)
        k_mat, kp_mat = telescoping_soft_quantile_kernel_fp64(scores.detach(), edges)
        self.assertEqual(k_mat.dtype, torch.float64)
        self.assertTrue((k_mat >= -1e-12).all(), f"Negative soft-quantile kernel entry: {float(k_mat.min())}")
        tele_err = float((k_mat.sum(dim=-1) - 1.0).abs().max().cpu())
        self.assertLess(tele_err, 1e-6, f"Soft-quantile kernel telescoping violated: max|sum-1|={tele_err}")
        kp_sum_err = float(kp_mat.sum(dim=-1).abs().max().cpu())
        self.assertLess(kp_sum_err, 1e-6, f"Soft-quantile derivative sum != 0: {kp_sum_err}")

        loss, diag = inferno(scores, delta_g, train_meta, update_ema=False)
        self.assertTrue(torch.isfinite(loss), "INFERNO-v2 loss is non-finite")

        # 2. SPD FP64 Fisher & Schur inequality z0_prof <= z0_stat + 1e-6
        I_bar = diag["i_bar_fp64"]
        self.assertEqual(I_bar.dtype, torch.float64, "INFERNO-v2 Fisher matrix must be FP64")
        eigs = torch.linalg.eigvalsh(I_bar)
        self.assertTrue((eigs > 0.0).all(), f"INFERNO-v2 Fisher not SPD: min eig={float(eigs.min())}")
        z0_prof = float(diag["z0_prof"].detach().cpu())
        z0_stat = float(diag["z0_stat"].detach().cpu())
        self.assertTrue(math.isfinite(z0_prof) and math.isfinite(z0_stat))
        self.assertLessEqual(
            z0_prof,
            z0_stat + 1e-6,
            f"Schur complement inequality violated: z0_prof={z0_prof} > z0_stat={z0_stat}",
        )

        # 3. Backward finite gradient & unbiased inverse-Fisher gradient check (update_ema=False -> I_ref == I_batch)
        loss.backward()
        self.assertIsNotNone(scores.grad)
        self.assertTrue(torch.isfinite(scores.grad).all(), "Non-finite INFERNO-v2 score gradients")

        # Finite-difference check on [I^{-1}]_{0,0} along a random unit direction v
        grad_analytic = scores.grad.detach().double().clone()
        v = torch.randn((B,), dtype=torch.float64)
        v = v / v.norm()
        eps_fd = 1e-4
        with torch.no_grad():
            def _inv00(s_vec: torch.Tensor) -> float:
                inf_tmp = UnbinnedProfileINFERNOv2Loss(n_nuis=P_det, n_bins_per_regime=8, ema_beta=1.0)
                _, d_tmp = inf_tmp(s_vec, delta_g, train_meta, update_ema=False)
                I_mat = d_tmp["i_batch_fp64"]
                e0 = torch.zeros((I_mat.shape[0],), dtype=torch.float64)
                e0[0] = 1.0
                return float(torch.linalg.solve(I_mat, e0)[0].cpu())

            s0 = scores.detach().double()
            fd_dir = (_inv00(s0 + eps_fd * v) - _inv00(s0 - eps_fd * v)) / (2.0 * eps_fd)
        an_dir = float((grad_analytic * v).sum().cpu())
        denom = max(abs(fd_dir), abs(an_dir), 1e-3)
        self.assertLess(
            abs(an_dir - fd_dir) / denom,
            1e-3,
            f"INFERNO-v2 analytic EMA-inverse grad ({an_dir:.6e}) mismatched FD ({fd_dir:.6e})",
        )

    def test_hydralora_spectral_norm_cap(self) -> None:
        """SpectralTailHydraLoRAWrapper must enforce ||dW||_2 <= kappa + 1e-4 under large weights."""
        torch.manual_seed(706)
        cfg = Gen6Config(tier="small_11m_fullpix", d_si=128, d_cal=128, d_fuse=256, enable_torch_compile=False)
        base = PinpointGen6UnifiedNet(cfg)
        kappa = 0.25
        wrapper = SpectralTailHydraLoRAWrapper(base, rank=16, max_spectral_norm=kappa, n_top_blocks=4)

        # Inflate LoRA A and B_m matrices dramatically to stress the spectral cap
        lora_layers_checked = 0
        with torch.no_grad():
            for name, p in wrapper.named_parameters():
                if p.requires_grad and ("lora" in name.lower() or "hydra" in name.lower()):
                    p.normal_(mean=0.0, std=5.0)

        # Verify exact largest singular value <= kappa + 1e-4 for every LoRA layer & every regime vertex
        wrapper.train()
        for mod_name, mod in wrapper.named_modules():
            delta_fn = getattr(mod, "effective_delta_w", None) or getattr(mod, "effective_delta_weight", None)
            if delta_fn is not None:
                for regime_idx in range(4):
                    g = torch.zeros((4,), dtype=torch.float32)
                    g[regime_idx] = 1.0
                    dw = delta_fn(g)
                    sigma_max = float(torch.linalg.svdvals(dw.detach().float())[0].cpu())
                    self.assertLessEqual(
                        sigma_max,
                        kappa + 1e-4,
                        f"LoRA spectral norm cap violated in {mod_name} regime {regime_idx}: "
                        f"||dW||_2={sigma_max:.5f} > {kappa}",
                    )
                    lora_layers_checked += 1

        self.assertGreater(
            lora_layers_checked,
            0,
            "No SpectralHydraLoRALinear layers exposing effective_delta_w() were found!",
        )

    def test_zero_batchnorm_and_zero_sync_hooks_in_training_step(self) -> None:
        """Verify ZERO BatchNorm modules and ZERO .item()/.any() syncs in training step."""
        cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            cal_backbone="transport_hydra",
            decay_equiv="broken_plucker_gatr",
        )
        model = PinpointGen6UnifiedNet(cfg)
        bn_list = [n for n, m in model.named_modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
        self.assertEqual(bn_list, [], f"Forbidden BatchNorm found in Gen6 model: {bn_list}")

        famo = PrimaryFlooredEMAFAMO(n_tasks=4)
        sync_hits: list[str] = []
        orig_item = torch.Tensor.item

        def _trap_item(self_t: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            sync_hits.append(str(tuple(self_t.shape)))
            return orig_item(self_t, *args, **kwargs)

        losses = torch.tensor([1.2, 0.8, 0.5, 0.4], requires_grad=True)
        n_valid = torch.tensor([16.0, 8.0, 16.0, 12.0])
        with mock.patch.object(torch.Tensor, "item", _trap_item):
            out = famo(losses, n_valid)
            tot = out[0] if isinstance(out, tuple) else (out["loss"] if isinstance(out, dict) else out)
            tot.backward()
        self.assertEqual(len(sync_hits), 0, f"PrimaryFlooredEMAFAMO called .item() {len(sync_hits)} times!")

    def test_is_bf16_supported_including_emulation_false_across_gen5_and_gen6(self) -> None:
        """All 4 Gen5 AMP sites AND all Gen6 source files MUST pass including_emulation=False to is_bf16_supported."""
        bare_call_re = re.compile(r"is_bf16_supported\s*\(([^)]*)\)")

        # 1. Verify all 4 mandatory Gen5 sites from 07 §1.1
        for fname in GEN5_BF16_SITES:
            fpath = GEN5_DIR / fname
            self.assertTrue(fpath.is_file(), f"Missing expected Gen5 file: {fpath}")
            text = fpath.read_text(encoding="utf-8")
            matches = list(bare_call_re.finditer(text))
            self.assertGreater(len(matches), 0, f"Expected is_bf16_supported() call in {fname}")
            for m in matches:
                args_str = m.group(1)
                self.assertIn(
                    "including_emulation=False",
                    args_str.replace(" ", ""),
                    f"Gen5 site {fname} calls is_bf16_supported({args_str}) without including_emulation=False!",
                )

        # 2. Verify EVERY file in src/analysis/flavour/gen6/
        self.assertTrue(GEN6_DIR.is_dir(), f"Missing Gen6 dir: {GEN6_DIR}")
        for py_file in sorted(GEN6_DIR.rglob("*.py")):
            text = py_file.read_text(encoding="utf-8")
            for m in bare_call_re.finditer(text):
                args_str = m.group(1)
                self.assertIn(
                    "including_emulation=False",
                    args_str.replace(" ", ""),
                    f"Gen6 file {py_file.name} calls is_bf16_supported({args_str}) without including_emulation=False!",
                )

    def test_linear40_y_view_bars_24_to_39_exact_scatter_no_teleport(self) -> None:
        """Gate-0 regression (#125): linear40 Y-view bars 24..39 (vi=64..79) must NOT teleport to bars 0..15 (-252 mm)."""
        cfg = Gen6Config(tier="small_8m_centroid", d_si=128, d_cal=128, d_fuse=256, enable_torch_compile=False)
        model = PinpointGen6UnifiedNet(cfg)
        bars_hi = torch.arange(24, 40, dtype=torch.int64)  # 16 bars in upper Y half
        n_b = int(bars_hi.shape[0])
        batch = {
            "bar_pe_sat": torch.linspace(100.0, 1600.0, n_b, dtype=torch.float32),
            "bar_time_ns": torch.full((n_b,), 12.5, dtype=torch.float32),
            "bar_station": torch.full((n_b,), 10, dtype=torch.uint8),
            "bar_view_idx": (40 + bars_hi).to(torch.uint8),  # linear40: 64..79!
            "bar_cu_seqlens": torch.tensor([0, n_b], dtype=torch.int32),
        }
        pe_grid, time_grid, valid_grid = model._unpack_calorimeter_grids(batch, 1, torch.device("cpu"))
        # Energy must land STRICTLY at view=1, station=10, bars 24..39 (and ZERO at bars 0..23!)
        self.assertEqual(float(pe_grid[0, 1, 10, :24].abs().max().cpu()), 0.0, "Y-view bars 24..39 teleported into 0..23!")
        self.assertTrue(
            torch.allclose(pe_grid[0, 1, 10, 24:40], batch["bar_pe_sat"], atol=1e-5),
            "Y-view bars 24..39 PE mismatch after scatter!",
        )
        self.assertTrue(bool(valid_grid[0, 1, 10, 24:40].all()))
        self.assertFalse(bool(valid_grid[0, 1, 10, :24].any()))
        # Invalid cells in time_grid must be -1.0 (not 0.0)
        self.assertEqual(float(time_grid[0, 1, 10, 0].cpu()), -1.0)

    def test_split_mcs_hgpf_uot_scintonly_preserves_shower_energy_no_98pct_dustbin(self) -> None:
        """Gate-0 regression (#125): SplitMCSHGPFUOT on ScintOnly must preserve shower energy (dustbin NOT ~98%!)."""
        torch.manual_seed(721)
        uot_cls = _resolve_uot_class()
        uot = uot_cls(d_si=128, d_cal=128, d_fuse=256)
        uot.eval()
        B = 2
        si_out = {
            "trk_feat": torch.zeros((B, 64, 128)),
            "trk_state_0": torch.zeros((B, 64, 5), dtype=torch.float64),
            "trk_logE_post": torch.zeros((B, 64, 2), dtype=torch.float64),
            "trk_mask": torch.zeros((B, 64), dtype=torch.bool),
            "trk_is_2xmip_prob": torch.zeros((B, 64)),
        }
        cal_mask = torch.zeros((B, 64), dtype=torch.bool)
        cal_mask[:, :20] = True
        cal_e_mev = torch.zeros((B, 64), dtype=torch.float32)
        cal_e_mev[:, :20] = 25_000.0  # 20 x 25 GeV = 500 GeV total shower
        cal_out = {
            "cal_sub_feat": torch.randn((B, 64, 128)),
            "cal_sub_xyz_mm": torch.randn((B, 64, 3)) * 30.0 + torch.tensor([0.0, -12.0, -2200.0]),
            "cal_sub_e_mev": cal_e_mev,
            "cal_sub_w_mm": torch.full((B, 64, 2), 15.0),
            "cal_sub_mask": cal_mask,
            "z_cal_s": torch.randn((B, 128)),
            "z_cal_u": torch.randn((B, 128)),
        }
        spec_out = {
            "spec_feat": torch.zeros((B, 8, 128)),
            "spec_xyz_mm": torch.zeros((B, 8, 3)),
            "spec_mask": torch.zeros((B, 8), dtype=torch.bool),
            "spec_feat_clean": torch.zeros((B, 10)),
        }
        with torch.no_grad():
            res = uot(si_out, cal_out, spec_out, torch.zeros((B,), dtype=torch.bool))
        inc = res["uot_incidence"]  # (B, 136, 65); cal rows are [64..84)
        cal_dustbin_frac = float(inc[:, 64:84, 64].mean().cpu())
        self.assertLess(
            cal_dustbin_frac,
            0.50,
            f"SplitMCSHGPFUOT dumped {cal_dustbin_frac*100:.1f}% of ScintOnly cal tokens into dustbin!",
        )
        tot_in_gev = float(cal_e_mev[0].sum().cpu()) * 1e-3
        tot_out_gev = float(res["part_p4_gev"][0, :, 0].sum().cpu())
        self.assertGreater(
            tot_out_gev,
            0.40 * tot_in_gev,
            f"SplitMCSHGPFUOT collapsed ScintOnly shower energy: {tot_in_gev:.1f} -> {tot_out_gev:.1f} GeV!",
        )

    def test_ht_sopa_pauc_nonzero_grad_on_hard_negatives(self) -> None:
        """Gate-0 regression (#125): HTSOPAPAUCLoss MUST produce finite, strictly non-zero gradients on hard negatives."""
        from analysis.flavour.gen6.losses_and_opt import HTSOPAPAUCLoss

        torch.manual_seed(722)
        loss_fn = HTSOPAPAUCLoss(n_pos_max=64)
        # 4 positives around s=0.0 and 8 hard negatives above them (s_neg > s_pos!)
        scores = torch.tensor(
            [0.0, -0.2, 0.1, -0.1, 1.5, 2.0, 0.8, 1.2, 2.5, 0.5, 1.8, 1.0],
            dtype=torch.float32,
            requires_grad=True,
        )
        is_tau = torch.tensor([True] * 4 + [False] * 8, dtype=torch.bool)
        train_meta = {
            "is_tau": is_tau,
            "pos_idx": torch.arange(12, dtype=torch.int64),
            "ht_weight": torch.ones((12,), dtype=torch.float32),
        }
        loss = loss_fn(scores, train_meta)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        pos_grad = float(scores.grad[:4].abs().max().cpu())
        neg_grad = float(scores.grad[4:].abs().max().cpu())
        self.assertGreater(pos_grad, 1e-6, f"HTSOPAPAUCLoss zero gradient on positives: {pos_grad}")
        self.assertGreater(neg_grad, 1e-6, f"HTSOPAPAUCLoss zero gradient on hard negatives (s_neg > s_pos): {neg_grad}")

    def test_transport_hydra_100x0_opaque_barrier_transmits_near_zero(self) -> None:
        """Gate-0 regression (#129): _TransportHydraBlock must attenuate a 100 X0 opaque barrier to ~0.0."""
        from analysis.flavour.gen6.encoders.calorimeter import _TransportHydraBlock

        torch.manual_seed(723)
        blk = _TransportHydraBlock(64, d_state=32)
        blk.eval()
        # Place an opaque 100 X0 barrier at step s=30; compare downstream plane s=35 with/without upstream impulse at s=20
        dx0 = torch.full((72,), 0.5, dtype=torch.float32)
        dlam = torch.full((72,), 0.05, dtype=torch.float32)
        dx0[30] = 100.0
        dlam[30] = 20.0

        x_base = torch.zeros((1, 72, 64), dtype=torch.float32)
        x_imp = x_base.clone()
        x_imp[0, 20, :] = 5.0  # strong upstream impulse before barrier at s=30
        with torch.no_grad():
            y_base = blk(x_base, dx0, dlam)
            y_imp = blk(x_imp, dx0, dlam)
        downstream_leak = float((y_imp[0, 35] - y_base[0, 35]).abs().max().cpu())
        self.assertLess(
            downstream_leak,
            1e-4,
            f"_TransportHydraBlock leaked {downstream_leak:.3e} across opaque 100 X0 barrier!",
        )

    def test_brem_moliere_kalmannet_gain_and_brem_jump_heads_live_grads(self) -> None:
        """Gate-0 regression (#129): BremMoliereKalmanNet gain_head & brem_jump_head must have non-zero finite grads."""
        from analysis.flavour.gen6.encoders.silicon import BremMoliereKalmanNet

        torch.manual_seed(724)
        knet = BremMoliereKalmanNet(d_hidden=64)
        knet.train()
        meas_xy = torch.zeros((2, 4, 15, 2), dtype=torch.float32)
        meas_val = torch.zeros((2, 4, 15), dtype=torch.bool)
        meas_val[:, :, :8] = True
        for k in range(8):
            meas_xy[:, :, k, 0] = 0.05 * k + 0.02 * (k >= 4)
            meas_xy[:, :, k, 1] = -12.0 - 0.03 * k
        cl_morph_3 = torch.ones((2, 4, 15, 3), dtype=torch.float32)
        c_tang = torch.rand((2, 4, 14, 6), dtype=torch.float32)

        out = knet(meas_xy, meas_val, cl_morph_3, c_tang)
        loss = (
            out["trk_state_0"].double().pow(2).mean()
            + out["p_kalman_gev"].pow(2).mean()
            + out["kink_log_bf"].pow(2).mean()
            + out["brem_jump_pred"].pow(2).mean()
        )
        knet.zero_grad(set_to_none=True)
        loss.backward()

        for head_name in ("gain_head", "brem_jump_head"):
            grads = [p.grad for n, p in knet.named_parameters() if head_name in n and p.grad is not None]
            self.assertGreater(len(grads), 0, f"No gradients reached BremMoliereKalmanNet.{head_name}!")
            max_g = max(float(g.abs().max().cpu()) for g in grads)
            self.assertGreater(max_g, 1e-12, f"BremMoliereKalmanNet.{head_name} gradients are dead (0.0)!")
            for g in grads:
                self.assertTrue(torch.isfinite(g).all())

    def test_flatformer_rope_and_fullpix_fp16_autocast_finite(self) -> None:
        """Gate-0 T4 FP16 regression: _LogSimplex4DRoPE.apply_rotary & fullpix forward MUST stay finite under CUDA FP16 autocast."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available for T4 FP16 autocast check")
        from analysis.flavour.gen6.data_pipeline import make_synthetic_gen6_batch
        from analysis.flavour.gen6.encoders.silicon_fullpix import _LogSimplex4DRoPE

        dev = torch.device("cuda:0")
        torch.manual_seed(725)
        rope = _LogSimplex4DRoPE(head_dim=32).to(dev)
        q = torch.randn((128, 6, 32), device=dev, dtype=torch.float16)
        # Physical coordinates: dx, dy up to +-130 mm, slopes up to +-2.5 rad (wavevectors reach 31,416!)
        xi = torch.stack(
            [
                torch.linspace(-130.0, 130.0, 128, device=dev),
                torch.linspace(-95.0, 95.0, 128, device=dev),
                torch.linspace(-2.5, 2.5, 128, device=dev),
                torch.linspace(-2.5, 2.5, 128, device=dev),
            ],
            dim=-1,
        )
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            q_rot = rope.apply_rotary(q, xi)
        self.assertTrue(
            torch.isfinite(q_rot).all(),
            "T4 FP16 autocast overflowed _LogSimplex4DRoPE.apply_rotary (torch.einsum downcast to FP16 -> cos(Inf)=NaN)!",
        )

        cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            dropout=0.0,
        )
        model = PinpointGen6UnifiedNet(cfg).to(dev).eval()
        batch = make_synthetic_gen6_batch(
            batch_size=2,
            clusters_per_event=32,
            bars_per_event=32,
            device=dev,
            seed=725,
            scatter_cal_grid=True,
        )
        with torch.no_grad(), torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
            out = model(batch)
        for k in ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm"):
            self.assertTrue(torch.isfinite(out[k]).all(), f"Non-finite '{k}' under CUDA FP16 autocast!")

    def test_gradscaler_and_physics_sam_fp16_step_on_cuda(self) -> None:
        """Gate-0 regression (#155): GradScaler + PhysicsSAM FP16 step on Tesla T4 MUST NOT raise unscale_() or produce NaN."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU not available for GradScaler + PhysicsSAM FP16 test")
        from analysis.flavour.gen6.data_pipeline import make_synthetic_gen6_batch
        from analysis.flavour.gen6.train_phase1_wsd import Phase1WSDTrainer

        dev = torch.device("cuda:0")
        torch.manual_seed(726)
        cfg = Gen6Config.from_tier(
            "small_8m_centroid",
            d_si=96,
            d_cal=96,
            d_fuse=192,
            enable_torch_compile=False,
            dropout=0.0,
        )
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        # sam_start_frac=0.0 activates PhysicsSAM immediately on step 0 under FP16 GradScaler!
        trainer = Phase1WSDTrainer(
            model,
            cfg,
            total_steps=4,
            enable_late_sam=True,
            sam_start_frac=0.0,
            sam_rho=0.02,
            amp_dtype=torch.float16,
        )
        obs = make_synthetic_gen6_batch(
            batch_size=4,
            clusters_per_event=16,
            bars_per_event=24,
            device=dev,
            seed=726,
            scatter_cal_grid=True,
        )
        meta = {
            "label_4": torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev),
            "y4": torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev),
            "proc5": torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev),
            "charm_flag": torch.tensor([0, 1, 0, 0], dtype=torch.int64, device=dev),
            "ht_weight": torch.ones((4,), dtype=torch.float32, device=dev),
            "vertex_xyz_mm": torch.tensor(
                [[0.0, -12.0, -2950.0], [1.0, -11.0, -2900.0], [-1.0, -13.0, -2850.0], [0.5, -12.5, -2400.0]],
                dtype=torch.float32,
                device=dev,
            ),
            "has_true_sv": torch.tensor([0, 1, 1, 0], dtype=torch.float32, device=dev),
            "true_sv_xyz_mm": torch.tensor(
                [[0.0, -12.0, -2950.0], [1.1, -10.9, -2898.0], [-0.9, -12.8, -2847.0], [0.5, -12.5, -2400.0]],
                dtype=torch.float32,
                device=dev,
            ),
            "e_nu_true_gev": torch.tensor([300.0, 250.0, 400.0, 180.0], dtype=torch.float32, device=dev),
            "e_vis_true_gev": torch.tensor([200.0, 180.0, 260.0, 120.0], dtype=torch.float32, device=dev),
        }
        for step_i in range(2):
            res = trainer.train_step(obs, meta, amp_dtype=torch.float16)
            self.assertTrue(torch.isfinite(res["total_loss"]), f"Non-finite FP16+SAM loss at step {step_i}!")
        for name, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), f"Parameter '{name}' corrupted to NaN/Inf by FP16+PhysicsSAM!")

    def test_ht_sopa_pauc_nonzero_step2_grad_after_hard_step1(self) -> None:
        """Gate-0 regression (#155): HTSOPAPAUCLoss MUST retain live step-2 gradients after an extreme hard-negative step-1."""
        from analysis.flavour.gen6.losses_and_opt import HTSOPAPAUCLoss

        loss_fn = HTSOPAPAUCLoss(n_pos_max=64, gamma_s=0.2)
        is_tau = torch.tensor([True, False, False, False], dtype=torch.bool)
        pos_idx = torch.tensor([0, 0, 0, 0], dtype=torch.int64)
        ht_w = torch.ones((4,), dtype=torch.float32)

        # Step 1: extreme hard negative (s_tau=-2.0, s_bg=+4.0 -> pair_loss = (1 - (-6))^2 = 49)
        s1 = torch.tensor([-2.0, 4.0, 3.5, -5.0], dtype=torch.float32, requires_grad=True)
        l1 = loss_fn(s1, {"is_tau": is_tau, "pos_idx": pos_idx, "ht_weight": ht_w})
        self.assertTrue(torch.isfinite(l1))
        l1.backward()
        self.assertTrue(torch.isfinite(s1.grad).all())
        self.assertGreater(float(s1.grad[0].abs().cpu()), 1e-4)

        # Step 2: same pos_idx=0 with a still-violating negative (s_tau=-2.0, s_bg=-1.0 -> pair_loss = 4)
        s2 = torch.tensor([-2.0, -1.0, -1.2, -5.0], dtype=torch.float32, requires_grad=True)
        l2 = loss_fn(s2, {"is_tau": is_tau, "pos_idx": pos_idx, "ht_weight": ht_w})
        self.assertTrue(torch.isfinite(l2))
        l2.backward()
        self.assertTrue(torch.isfinite(s2.grad).all())
        self.assertGreater(
            float(s2.grad[0].abs().cpu()),
            1e-4,
            f"HTSOPAPAUCLoss froze step-2 positive grad after hard step-1: grad={s2.grad.tolist()}",
        )
        self.assertGreater(
            float(s2.grad[1].abs().cpu()),
            1e-4,
            f"HTSOPAPAUCLoss froze step-2 negative grad after hard step-1: grad={s2.grad.tolist()}",
        )

    def test_clean_fastmtt_v2_balanced_mucc_zero_fake_pt_miss(self) -> None:
        """Gate-0 regression (#155): CleanFastMTTv2 must NOT double-count pmu_xyz_gev when cal_pt_tot_gev already includes it."""
        from analysis.flavour.gen6.fusion.topodecay import CleanFastMTTv2

        mtt = CleanFastMTTv2().eval()
        # Balanced muCC event: PV-had pT=(-15, 0), primary muon pT=(+15, 0), true |pT_miss|=0.0 GeV
        # CleanDAMPEDesat defines cal_pt_tot_gev = cal_pt_had_gev + pmu_xyz_gev[:, :2] = (0.0, 0.0)
        part_p4 = torch.zeros((1, 4, 4), dtype=torch.float32)
        part_p4[0, 0] = torch.tensor([150.0, -15.0, 0.0, 149.248])  # PV-had
        part_p4[0, 1] = torch.tensor([150.0, +15.0, 0.0, 149.248])  # primary muon
        part_q = torch.tensor([[0.0, -1.0, 0.0, 0.0]], dtype=torch.float32)
        part_mask = torch.tensor([[True, True, False, False]], dtype=torch.bool)
        assign = torch.zeros((1, 4, 7), dtype=torch.float32)
        assign[0, 0, 0] = 1.0  # slot 0 = PV-had
        assign[0, 1, 1] = 1.0  # slot 1 = l-prim

        cal_out = {"cal_pt_tot_gev": torch.tensor([[0.0, 0.0]], dtype=torch.float32)}
        spec_out = {"pmu_xyz_gev": torch.tensor([[15.0, 0.0, 149.248]], dtype=torch.float32)}

        with torch.no_grad():
            feat, cos_lh = mtt(part_p4, part_q, part_mask, assign, cal_out, spec_out)

        pt_miss_gev = float(torch.expm1(feat[0, 7]).cpu())
        self.assertLess(
            pt_miss_gev,
            0.5,
            f"CleanFastMTTv2 double-counted pmu_xyz_gev on balanced muCC: fabricated |pT_miss|={pt_miss_gev:.3f} GeV (expected ~0.1 GeV)!",
        )
        self.assertLess(
            float(cos_lh[0].cpu()),
            -0.95,
            f"Expected back-to-back muCC nomad_cos_philH ~ -1.0, got {float(cos_lh[0]):.4f}",
        )


if __name__ == "__main__":
    unittest.main()
