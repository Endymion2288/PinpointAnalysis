"""Unit & health tests for Pinpoint-Gen5 Phase 0 losses, per-branch EMA gradient capping,
frozen spectral-norm RU-KL-DRO + INFERNO head, and Gate-A / single-event i.i.d. invariance.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from torch import nn

from analysis.flavour.gen5.losses_and_health import (
    BACKGROUND_PROCESS_NAMES,
    PerBranchEMAGradCapper,
    apply_physical_prior_adjustment,
    canonical_tau_log_odds,
    check_logit_and_tail_health,
    compute_regional_student_t_pulls,
    marginal_four_from_seven_fp32,
    menon_logit_adjusted_ce,
    sally_tangent_mse_loss,
    symmetric_focus_process_ratio_loss,
    zero_offset_mv_student_t_vertex_loss,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.run_phase0_e3_repair import Gen5P0MultimodalNet
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.tail_dro_inferno import (
    HTScoreBank,
    RUKLDROConfig,
    SpectralNormNPHead,
    compute_full_dataset_inferno_loss,
    compute_ru_kl_dro_loss,
    finetune_frozen_tail_head,
    weighted_quantile_torch,
)


class TestGen5LossesAndHealth(unittest.TestCase):
    def test_zero_offset_student_t_exact_minimum_zero(self) -> None:
        v_true = torch.tensor([[10.0, -5.0, -2950.0], [-20.0, 12.0, -2900.0]])
        scale_min = torch.full_like(v_true, 0.05)
        valid = torch.ones((2,), dtype=torch.bool)
        loss_min = zero_offset_student_t_vertex_loss(v_true, scale_min, v_true, valid, df=3.0, min_scale_mm=0.05)
        self.assertAlmostEqual(float(loss_min.item()), 0.0, places=6)

        v_err = v_true + torch.tensor([[0.5, -0.3, 1.2], [-0.4, 0.2, -0.8]])
        loss_err = zero_offset_student_t_vertex_loss(v_err, torch.full_like(v_true, 0.5), v_true, valid, df=3.0, min_scale_mm=0.05)
        self.assertGreater(float(loss_err.item()), 0.0)

        # Multivariate 3x3 Student-t exact minimum 0.0 at cov == min_scale^2 * I
        cov_min = (0.05 ** 2) * torch.eye(3).unsqueeze(0).expand(2, 3, 3).clone()
        loss_mv_min = zero_offset_mv_student_t_vertex_loss(v_true, cov_min, v_true, valid, df=3.0, min_scale_mm=0.05)
        self.assertAlmostEqual(float(loss_mv_min.item()), 0.0, places=5)

    def test_regional_student_t_pulls_9_of_9_pass(self) -> None:
        rng = np.random.default_rng(331)
        n = 6000
        reg = np.repeat(np.array([0, 1, 2]), n // 3)
        sigma = rng.uniform(0.3, 2.0, size=(n, 3))
        z_t3 = rng.standard_t(df=3.0, size=(n, 3))
        v_true = np.zeros((n, 3), dtype=np.float64)
        v_pred = v_true + z_t3 * sigma
        region_masks = {
            "Front30": reg == 0,
            "Interm150": reg == 1,
            "ScintOnly": reg == 2,
        }
        res = compute_regional_student_t_pulls(v_pred, sigma, v_true, region_masks, df=3.0)
        self.assertEqual(res["n_cells_total"], 9)
        self.assertEqual(res["n_cells_in_band"], 9)
        self.assertTrue(res["all_closed"])

    def test_menon_logit_adjusted_ce_and_prior_adjustment(self) -> None:
        torch.manual_seed(42)
        logits7 = torch.randn(32, 7, requires_grad=True)
        y7 = torch.randint(0, 7, (32,))
        y4 = torch.where(y7 == 0, 0, torch.where(y7 <= 2, 1, torch.where(y7 <= 5, 2, 3)))
        w = torch.ones(32)
        loss = menon_logit_adjusted_ce(
            logits7, y7, marginal_7_to_4=True, label_4=y4, sample_weight=w
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(logits7.grad.norm().item()), 0.0)

        p4 = marginal_four_from_seven_fp32(logits7.detach())
        lg4 = torch.log(p4.clamp_min(1e-7))
        p4_phys = apply_physical_prior_adjustment(lg4)
        self.assertTrue(torch.allclose(p4_phys.sum(dim=-1), torch.ones(32), atol=1e-5))
        self.assertLess(float(p4_phys[:, 2].mean().item()), float(p4[:, 2].mean().item()))

    def test_symmetric_focus_5proc_ratio_properness_and_sally(self) -> None:
        self.assertEqual(len(BACKGROUND_PROCESS_NAMES), 5)
        torch.manual_seed(7)
        logits5 = torch.randn(64, 5, requires_grad=True)
        proc_id_6 = torch.zeros(64, dtype=torch.long)
        proc_id_6[16:] = torch.randint(1, 6, (48,))
        focus_w = torch.sigmoid(torch.randn(64, 5)) + 0.1
        loss, per_proc = symmetric_focus_process_ratio_loss(
            logits5, proc_id_6, focus_weights_5=focus_w
        )
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(float(loss.item()), 0.0)
        self.assertEqual(len(per_proc), 5)

        t_pred = torch.randn(16, 4, requires_grad=True)
        t_true = torch.randn(16, 4)
        ls = sally_tangent_mse_loss(t_pred, t_true)
        ls.backward()
        self.assertGreater(float(ls.item()), 0.0)

    def test_per_branch_ema_grad_capper_strict_0p50(self) -> None:
        torch.manual_seed(11)

        class _ToyNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.branch_1 = nn.Linear(16, 16)
                self.branch_2 = nn.Linear(16, 16)
                self.head_p = nn.Linear(16, 4)
                self.head_a = nn.Linear(16, 3)

            def forward(self, x: torch.Tensor):
                h = torch.relu(self.branch_2(torch.relu(self.branch_1(x))))
                return self.head_p(h), self.head_a(h)

        net = _ToyNet()
        groups = {
            "branch_1": list(net.branch_1.parameters()),
            "branch_2": list(net.branch_2.parameters()),
        }
        capper = PerBranchEMAGradCapper(cap_ratio=0.50, ema_beta=0.85, project_conflicts=True)

        x = torch.randn(32, 16)
        y = torch.randint(0, 4, (32,))
        v = torch.randn(32, 3) * 100.0  # Huge auxiliary gradient (like Stage 329 cal_pflow 23.5x!)
        p_out, a_out = net(x)
        lp = nn.functional.cross_entropy(p_out, y)
        la = 50.0 * nn.functional.mse_loss(a_out, v)

        tel = capper.backward_with_cap(net, lp, {"aux_vtx": la}, branch_groups=groups)
        self.assertLessEqual(tel["max_post_cap_ratio"], 0.50 + 1e-6)
        for bname, binfo in tel["branches"].items():
            st = binfo["aux"]["aux_vtx"]
            self.assertGreater(st["raw_ratio"], 1.0, f"{bname} should start with large aux ratio")
            self.assertLessEqual(st["post_ratio"], 0.50 + 1e-6, f"{bname} exceeded 0.50 cap!")


class TestGen5TailDROAndInferno(unittest.TestCase):
    def test_spectral_norm_head_lipschitz_and_hard_stop_grad(self) -> None:
        torch.manual_seed(42)
        head = SpectralNormNPHead(in_dim=64, hidden_dim=32, max_lipschitz=2.0, n_inferno_bins=12)
        z = torch.randn(32, 64, requires_grad=True)
        s_ref = torch.randn(32, requires_grad=True)
        out = head(z, s_ref)
        self.assertLessEqual(head.upper_lipschitz_bound(), 2.0 + 1e-4)

        # Hard architectural stop_grad on BOTH z_backbone AND s_ref -> backbone CANNOT receive tail grads!
        loss = out["s_np"].square().mean() + out["inferno_logits"].square().mean()
        loss.backward()
        self.assertIsNone(z.grad)
        self.assertIsNone(s_ref.grad)
        self.assertIsNotNone(head.fc1.raw_scale.grad)

    def test_ht_score_bank_and_ru_kl_dro_and_inferno(self) -> None:
        torch.manual_seed(123)
        head = SpectralNormNPHead(in_dim=32, hidden_dim=32, max_lipschitz=2.0, n_inferno_bins=12)
        bank = HTScoreBank(capacity=4096)

        n = 512
        z = torch.randn(n, 32)
        is_tau = torch.zeros(n, dtype=torch.bool)
        is_tau[:64] = True
        s_ref = torch.where(is_tau, torch.randn(n) + 1.8, torch.randn(n) - 0.5)
        proc_id_6 = torch.zeros(n, dtype=torch.long)
        proc_id_6[64:] = torch.randint(1, 6, (n - 64,))
        ht_w = torch.rand(n) + 0.5

        bank.enqueue(s_ref, is_tau, ht_w)
        self.assertGreater(bank.kish_n_eff(), 100.0)
        q99 = weighted_quantile_torch(s_ref[~is_tau], ht_w[~is_tau], 0.99)
        self.assertTrue(math.isfinite(q99))

        out = head(z, s_ref)
        eta = nn.Parameter(torch.tensor([0.5, 1.5]))
        l_dro, _ = compute_ru_kl_dro_loss(
            out["s_np"],
            s_ref,
            is_tau,
            eta,
            weights=ht_w,
            bank=bank,
            cfg=RUKLDROConfig(),
        )
        l_inf, inf_info = compute_full_dataset_inferno_loss(
            out["inferno_probs"],
            proc_id_6,
            ht_w,
        )
        total = l_dro + 0.1 * l_inf
        total.backward()
        self.assertTrue(torch.isfinite(total))
        self.assertGreater(inf_info["z0_fisher_prof"], 0.0)
        self.assertLessEqual(head.upper_lipschitz_bound(), 2.0 + 1e-4)

        head_ft, hist = finetune_frozen_tail_head(
            z,
            s_ref,
            is_tau,
            weights_train=ht_w,
            proc_id_6_train=proc_id_6,
            yield_weights_train=ht_w,
            enable_inferno=True,
            cfg=RUKLDROConfig(epochs=3, batch_size=256),
            device=torch.device("cpu"),
        )
        self.assertLessEqual(head_ft.upper_lipschitz_bound(), 2.0 + 1e-4)
        self.assertGreater(len(hist), 0)
        self.assertTrue(math.isfinite(hist[-1]["loss_total"]))

    def test_multimodal_gate_a_and_single_event_iid(self) -> None:
        torch.manual_seed(331)
        bsz = 8
        model = Gen5P0MultimodalNet()
        batch = {
            "si_plane_feat": torch.randn(bsz, 15, 12),
            "cal_station_feat": torch.randn(bsz, 54, 12),
            "spec_feat": torch.randn(bsz, 24),
            "global_feat": torch.randn(bsz, 32),
            "o_route": torch.rand(bsz, 8),
            "regime_obs_id": torch.randint(0, 4, (bsz,)),
            "v_anchor_mm": torch.randn(bsz, 3) * 20.0,
            "has_si_obs": torch.ones(bsz),
            "label_4": torch.randint(0, 4, (bsz,)),
            "vertex_xyz_mm": torch.randn(bsz, 3) * 100.0,
        }
        with Gen5SealAuditGuard() as guard:
            r_truth = verify_gen5_truth_invariance(model, batch, atol=0.0)
            r_iid = verify_single_event_iid_invariance(model, batch, atol=1e-6)
            self.assertTrue(r_truth["passed"])
            self.assertTrue(r_iid["passed"])
            self.assertEqual(len(guard.violations), 0)

    def test_logit_and_tail_health_checker(self) -> None:
        rng = np.random.default_rng(7)
        y4 = np.repeat(np.arange(4), 500)
        s = np.where(y4 == 2, rng.normal(2.2, 1.4, size=len(y4)), rng.normal(-1.0, 1.5, size=len(y4)))
        h = check_logit_and_tail_health(s, y4)
        self.assertTrue(h["passed_range_gate"])
        self.assertGreaterEqual(h["bg_std"], 1.1)
        self.assertTrue(h["no_numu_inversion"])


if __name__ == "__main__":
    unittest.main()
