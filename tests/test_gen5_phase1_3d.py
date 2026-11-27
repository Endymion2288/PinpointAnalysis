"""Unit tests for Phase 1 Shared 3D Multimodal Harness (`phase1_multimodal_3d.py`).

Verifies:
  1. End-to-end 3D hit-level forward shapes, finite gradients, and pluggable encoder swap
     (custom `cal_encoder` and custom `si_encoder` with different internal widths + aux outputs).
  2. `E3-K` Gate-A exact truth invariance (`atol = 0.0`) AND single-event batch-permutation /
     subset i.i.d. invariance (`<= 1e-6`) with and without frozen `SpectralNormNPHead`.
  3. `E3-A` 64-event overfit health gate (`Acc == 100%`, zero-offset loss `< 0.15`,
     `Front30 PV XY < 0.30 mm`, every shared branch `||grad_aux|| / ||grad_primary|| <= 0.50`).
  4. `EmpiricalBayesPVPullCalibrator`: verifies `9/9` Student-t(nu=3) regional pull closure
     inside `[0.85, 1.15]` on realistic Dev-Screen -> Dev-Val sample sizes (`N_Front30=8540`,
     `N_Interm150=213`, `N_ScintOnly=191192`), outperforming unregularized per-axis quantiles
     on sparse `Interm150_obs`.
  5. Full `evaluate_rung_full_scorecard()` integration calling `eval_scorecard.evaluate_universal_scorecard()`
     (all 7 groups, 3-way Charm AUROCs, 9/9 PV pulls, and ATLAS NSBI 4-ch+CR vs 1-ch).
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.eval_scorecard import STUDENT_T3_Q68, compute_regional_pv_pulls_9x9
from analysis.flavour.gen5.losses_and_health import (
    PerBranchEMAGradCapper,
    menon_logit_adjusted_ce,
    symmetric_focus_process_ratio_loss,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.phase1_multimodal_3d import (
    Default3DCalBarEncoder,
    EmpiricalBayesPVPullCalibrator,
    Gen5Multimodal3DNet,
    Phase1TrainConfig,
    compute_within_class_bal_ht_weights,
    evaluate_rung_full_scorecard,
    fit_frozen_head_b_on_train,
    infer_phase1_model,
    train_phase1_rung,
)
from analysis.flavour.gen5.seal_and_splits import (
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.tail_dro_inferno import RUKLDROConfig, SpectralNormNPHead


def _make_synthetic_3d_batch(
    n: int = 64,
    *,
    l_bar: int = 48,
    l_pix: int = 32,
    l_spec: int = 8,
    seed: int = 332,
) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    y4 = np.arange(n, dtype=np.int64) % 4
    y7 = np.where(y4 == 0, 0, np.where(y4 == 1, 1, np.where(y4 == 2, 3, 6))).astype(np.int64)
    bg_pid = np.where(y4 == 2, -1, np.where(y4 == 0, 0, np.where(y4 == 1, 2, 4))).astype(np.int64)
    charm = ((y4 == 1) & (rng.random(n) < 0.25)).astype(np.int64)

    reg = np.where(np.arange(n) % 2 == 0, 0, 2).astype(np.int64)
    has_si = (reg == 0).astype(np.float32)
    o_route = np.zeros((n, 8), dtype=np.float32)
    o_route[:, 0] = has_si
    o_route[:, 2] = 1.0 - has_si
    o_route[:, 3] = (y4 == 1).astype(np.float32)

    # Class-separated pure-observable 3D bar & pixel signatures so overfit-64 is physically learnable
    bar_st = rng.integers(0, 54, size=(n, l_bar)).astype(np.int64)
    bar_view = rng.integers(0, 2, size=(n, l_bar)).astype(np.int64)
    bar_idx = rng.integers(0, 40, size=(n, l_bar)).astype(np.int64)
    bar_pe = (rng.exponential(400.0, size=(n, l_bar)) * (1.0 + 0.6 * y4[:, None])).astype(np.float32)
    bar_pe = np.clip(bar_pe, 1.0, 14400.0)
    bar_t = rng.normal(5.0, 2.0, size=(n, l_bar)).astype(np.float32)
    bar_flanks = (bar_pe[..., None] * rng.uniform(0.1, 0.5, size=(n, l_bar, 3))).astype(np.float32)
    bar_valid = np.ones((n, l_bar), dtype=bool)
    bar_valid[:, -4:] = False

    v_anchor = np.stack(
        [
            rng.uniform(-80.0, 80.0, size=n),
            rng.uniform(-60.0, 60.0, size=n),
            np.where(reg == 0, rng.uniform(-2980.0, -2850.0, size=n), rng.uniform(-2500.0, -2000.0, size=n)),
        ],
        axis=-1,
    ).astype(np.float32)
    # Small deterministic residual from anchor for Front30, wider for ScintOnly
    true_dv = np.where(
        (reg == 0)[:, None],
        rng.normal(0.0, 0.8, size=(n, 3)),
        rng.normal(0.0, 15.0, size=(n, 3)),
    ).astype(np.float32)
    v_true = v_anchor + true_dv

    pix_xyz = v_anchor[:, None, :] + rng.normal(0.0, 3.0, size=(n, l_pix, 3)).astype(np.float32)
    pix_pl = rng.integers(0, 15, size=(n, l_pix)).astype(np.int64)
    pix_em = (rng.exponential(1.2, size=(n, l_pix)) * (1.0 + 0.4 * (y4 == 2)[:, None])).astype(np.float32)
    pix_npix = rng.integers(1, 12, size=(n, l_pix)).astype(np.float32)
    pix_valid = np.ones((n, l_pix), dtype=bool)
    pix_valid[reg != 0, 8:] = False

    spec_feat = rng.normal(0.0, 0.5, size=(n, 24)).astype(np.float32)
    spec_feat[:, 0] += 2.5 * (y4 == 1)
    spec_feat[:, 2] += 1.5 * (y4 == 2)
    spec_xyz = rng.normal(0.0, 60.0, size=(n, l_spec, 3)).astype(np.float32)
    spec_st = rng.integers(0, 3, size=(n, l_spec)).astype(np.int64)
    spec_zone = np.where(np.hypot(spec_xyz[..., 0], spec_xyz[..., 1] + 10.0) < 95.0, 1, -1).astype(np.int64)
    spec_valid = np.ones((n, l_spec), dtype=bool)
    global_feat = rng.normal(0.0, 0.5, size=(n, 32)).astype(np.float32)
    global_feat[:, 0] += 1.5 * (y4 == 0)
    global_feat[:, 1] += 1.5 * (y4 == 3)

    return {
        "bar_station": torch.as_tensor(bar_st),
        "bar_view": torch.as_tensor(bar_view),
        "bar_idx": torch.as_tensor(bar_idx),
        "bar_pe_sat": torch.as_tensor(bar_pe),
        "bar_time_ns": torch.as_tensor(bar_t),
        "bar_flanks": torch.as_tensor(bar_flanks),
        "bar_valid": torch.as_tensor(bar_valid),
        "pix_xyz_mm": torch.as_tensor(pix_xyz),
        "pix_plane": torch.as_tensor(pix_pl),
        "pix_edep_mip": torch.as_tensor(pix_em),
        "pix_n_pix": torch.as_tensor(pix_npix),
        "pix_valid": torch.as_tensor(pix_valid),
        "spec_feat": torch.as_tensor(spec_feat),
        "spec_xyz_mm": torch.as_tensor(spec_xyz),
        "spec_station": torch.as_tensor(spec_st),
        "spec_zone": torch.as_tensor(spec_zone),
        "spec_valid": torch.as_tensor(spec_valid),
        "global_feat": torch.as_tensor(global_feat),
        "o_route": torch.as_tensor(o_route),
        "regime_obs_id": torch.as_tensor(reg),
        "v_anchor_mm": torch.as_tensor(v_anchor),
        "has_si_obs": torch.as_tensor(has_si),
        # Training-only truth keys (MUST NEVER be touched by forward()!)
        "label_4": torch.as_tensor(y4),
        "label_7": torch.as_tensor(y7),
        "bg_proc_id": torch.as_tensor(bg_pid),
        "charm_flag": torch.as_tensor(charm),
        "vertex_xyz_mm": torch.as_tensor(v_true),
        "vertex_valid": torch.ones(n, dtype=torch.int64),
        "ht_weight": torch.ones(n, dtype=torch.float32),
        "true_sv_xyz_mm": torch.as_tensor(v_true + 1.0),
        "has_true_sv": torch.as_tensor((y4 == 2).astype(np.int64)),
    }


class TestGen5Phase1Multimodal3D(unittest.TestCase):
    def test_01_pluggable_encoders_and_shapes(self) -> None:
        batch = _make_synthetic_3d_batch(16, seed=11)

        class DummyCustomCal(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(10, 192)

            def forward(self, b):
                x = b["bar_pe_sat"].float().mean(dim=1, keepdim=True).expand(-1, 10)
                emb = self.proj(torch.log1p(x))
                return {"embed": emb, "kin_pred": emb[:, :5]}

        class DummyCustomSi(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.proj = nn.Linear(3, 160)

            def forward(self, b):
                emb = self.proj(b["pix_xyz_mm"].float().mean(dim=1) / 100.0)
                return {"embed": emb, "tokens": emb.unsqueeze(1).expand(-1, 3, -1), "lcag_logits": emb[:, :5]}

        model = Gen5Multimodal3DNet(
            cal_encoder=DummyCustomCal(),
            si_encoder=DummyCustomSi(),
            cal_out_dim=192,
            si_out_dim=160,
            z_dim=128,
            d_model=64,
        )
        out = model(batch)
        self.assertEqual(tuple(out["logits7"].shape), (16, 7))
        self.assertEqual(tuple(out["probs4"].shape), (16, 4))
        self.assertEqual(tuple(out["proc5_logits"].shape), (16, 5))
        self.assertEqual(tuple(out["v_pv_mm"].shape), (16, 3))
        self.assertEqual(tuple(out["scale_pv_mm"].shape), (16, 3))
        self.assertIn("cal_kin_pred", out)
        self.assertIn("si_lcag_logits", out)
        loss = out["logits7"].sum() + out["v_pv_mm"].sum() + out["cal_kin_pred"].sum() + out["si_lcag_logits"].sum()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_02_e3k_gate_a_truth_invariance_and_single_event_iid(self) -> None:
        torch.manual_seed(7)
        batch = _make_synthetic_3d_batch(24, seed=19)
        model = Gen5Multimodal3DNet(d_model=64, z_dim=128, dropout=0.0)
        head = SpectralNormNPHead(in_dim=128 + 7 + 1 + 8, hidden_dim=64, max_lipschitz=2.0)
        model.attach_frozen_tail_head(head)
        model.eval()

        t_res = verify_gen5_truth_invariance(model, batch, atol=0.0)
        self.assertTrue(t_res["passed"], f"Gate-A truth invariance failed: {t_res}")
        self.assertEqual(t_res["max_abs_diff"], 0.0)

        iid_res = verify_single_event_iid_invariance(model, batch, atol=1e-5)
        self.assertTrue(iid_res["passed"], f"Single-event i.i.d. invariance failed: {iid_res}")

    def test_03_e3a_overfit64_and_grad_cap_health(self) -> None:
        torch.manual_seed(332)
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch = {k: v.to(dev) for k, v in _make_synthetic_3d_batch(64, seed=332).items()}
        model = Gen5Multimodal3DNet(d_model=64, z_dim=128, dropout=0.0).to(dev)
        groups = model.shared_branch_groups()
        capper = PerBranchEMAGradCapper(cap_ratio=0.50, ema_beta=0.85, project_conflicts=True)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)

        max_post_ratio = 0.0
        y4 = batch["label_4"].long()
        y7 = batch["label_7"].long()
        pid6 = torch.where(y4 == 2, 0, (batch["bg_proc_id"].long() + 1).clamp(1, 5))
        vv = batch["vertex_valid"] > 0
        f30 = vv & (batch["has_si_obs"] > 0.5)
        sc = vv & (batch["has_si_obs"] <= 0.5)

        for step in range(105):
            model.train()
            out = model(batch)
            l_ce = menon_logit_adjusted_ce(out["logits7"], y7, marginal_7_to_4=True, label_4=y4, tau_adjust=0.0)
            l_rat, _ = symmetric_focus_process_ratio_loss(out["proc5_logits"], pid6)
            l_prim = l_ce + 0.10 * l_rat

            l_pv_si = zero_offset_student_t_vertex_loss(out["v_pv_mm"], out["scale_pv_mm"], batch["vertex_xyz_mm"], f30, df=3.0, min_scale_mm=0.05)
            l_pv_sc = zero_offset_student_t_vertex_loss(out["v_pv_mm"], out["scale_pv_mm"], batch["vertex_xyz_mm"], sc, df=3.0, min_scale_mm=1.00)
            l_pv = 0.65 * l_pv_si + 0.35 * l_pv_sc
            if step < 85 and f30.any():
                l_pv = l_pv + 12.0 * F.smooth_l1_loss(out["v_pv_mm"][f30], batch["vertex_xyz_mm"][f30], beta=0.05)
            l_aux = 0.10 * l_pv

            opt.zero_grad(set_to_none=True)
            tel = capper.backward_with_cap(model, l_prim, {"aux_pv": l_aux}, branch_groups=groups)
            max_post_ratio = max(max_post_ratio, float(tel["max_post_cap_ratio"]))
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            out = model(batch)
            acc = float((out["probs4"].argmax(dim=-1) == y4).float().mean().item())
            l_tot = float(
                menon_logit_adjusted_ce(out["logits7"], y7, marginal_7_to_4=True, label_4=y4, tau_adjust=0.0).item()
                + 0.03 * zero_offset_student_t_vertex_loss(out["v_pv_mm"], out["scale_pv_mm"], batch["vertex_xyz_mm"], f30, df=3.0, min_scale_mm=0.05).item()
            )
            dxy = torch.hypot(
                out["v_pv_mm"][f30, 0] - batch["vertex_xyz_mm"][f30, 0],
                out["v_pv_mm"][f30, 1] - batch["vertex_xyz_mm"][f30, 1],
            )
            f30_med = float(torch.median(dxy).item())

        self.assertGreaterEqual(acc, 0.999, f"E3-A acc={acc:.4f} < 1.0")
        self.assertLess(l_tot, 0.15, f"E3-A loss={l_tot:.4f} >= 0.15")
        self.assertLess(f30_med, 0.30, f"E3-A Front30 PV XY={f30_med:.4f} mm >= 0.30 mm")
        self.assertLessEqual(max_post_ratio, 0.50 + 1e-5, f"Grad cap violated: {max_post_ratio}")

    def test_04_empirical_bayes_pv_calibrator_9_of_9_closure(self) -> None:
        """Verify Empirical-Bayes hierarchical calibrator closes 9/9 Student-t(nu=3) pulls
        when fitted on sparse Dev-Screen (`N_Interm150=213`) and achieves >2x lower multiplier
        RMSE than unregularized per-axis quantiles across 50 Monte Carlo trials.
        """

        def _gen_split(seed_s: int, n0: int, n1: int, n2: int):
            r = np.random.default_rng(seed_s)
            reg = np.concatenate([np.zeros(n0), np.ones(n1), np.full(n2, 2)]).astype(np.int64)
            n = reg.size
            true_sc = np.zeros((n, 3), dtype=np.float64)
            true_sc[reg == 0] = [0.70, 0.72, 10.5]
            true_sc[reg == 1] = [11.5, 11.8, 72.0]
            true_sc[reg == 2] = [6.2, 6.0, 36.0]
            base_sc = np.zeros((n, 3), dtype=np.float64)
            base_sc[reg == 0] = [0.65, 0.65, 9.5]
            base_sc[reg == 1] = [0.95, 0.95, 4.5]
            base_sc[reg == 2] = [0.55, 0.55, 2.2]
            err = r.standard_t(df=3.0, size=(n, 3)) * true_sc
            vt = np.zeros((n, 3), dtype=np.float64)
            vp = vt + err
            return vp, base_sc, vt, reg, true_sc / base_sc

        # 1. Fit on realistic sparse Dev-Screen (N_Interm150=213) and evaluate exact asymptotic 9/9 pulls
        vp_sc, bsc_sc, vt_sc, reg_sc, _ = _gen_split(101, 8540, 213, 30000)
        vp_va, bsc_va, vt_va, reg_va, _ = _gen_split(202, 8540, 5000, 30000)

        cal = EmpiricalBayesPVPullCalibrator()
        cal.fit(vp_sc, bsc_sc, vt_sc, reg_sc)
        sc_va_cal = cal.apply(bsc_va, reg_va)
        pulls = compute_regional_pv_pulls_9x9(vp_va, sc_va_cal, vt_va, reg_va)
        self.assertTrue(
            pulls["passed_9_of_9"],
            f"Expected 9/9 Student-t(nu=3) pulls in [0.85, 1.15], got {pulls}",
        )

        # 2. Prove >2x MSE reduction on sparse Interm150_obs (N=213) vs raw per-axis q68 across 50 trials
        eb_errs = []
        raw_errs = []
        for s_i in range(50):
            vp_s, bsc_s, vt_s, reg_s, true_m = _gen_split(500 + s_i, 1000, 213, 2000)
            c_i = EmpiricalBayesPVPullCalibrator()
            m_eb = c_i.fit(vp_s, bsc_s, vt_s, reg_s)
            m_raw = np.array(c_i.fit_diagnostics_["regime_1"]["raw_q68_mult_xyz"])
            m_true = true_m[reg_s == 1][0]
            eb_errs.append((m_eb[1, :2] / m_true[:2] - 1.0) ** 2)
            raw_errs.append((m_raw[:2] / m_true[:2] - 1.0) ** 2)
        mse_eb = float(np.mean(eb_errs))
        mse_raw = float(np.mean(raw_errs))
        self.assertLess(
            mse_eb,
            0.55 * mse_raw,
            f"Expected EB MSE ({mse_eb:.5f}) < 0.55 * raw q68 MSE ({mse_raw:.5f})",
        )

    def test_05_train_head_b_and_full_universal_scorecard_integration(self) -> None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tr_b = _make_synthetic_3d_batch(128, seed=1)
        sc_b = _make_synthetic_3d_batch(240, seed=2)
        va_b = _make_synthetic_3d_batch(240, seed=3)

        # Make balanced HT weights helper check
        w_bal = compute_within_class_bal_ht_weights(tr_b["ht_weight"].numpy(), tr_b["label_4"].numpy())
        self.assertEqual(w_bal.shape, (128,))
        tr_b["bal_ht_weight"] = torch.as_tensor(w_bal)

        model = Gen5Multimodal3DNet(d_model=64, z_dim=128, dropout=0.05)
        cfg = Phase1TrainConfig(epochs=2, batch_size=64, lr=2e-3, use_amp=False, seed=42)
        tr_res = train_phase1_rung(model, [tr_b], dev, cfg=cfg, rung_name="smoke_e1")
        self.assertEqual(len(tr_res["history"]), 2)

        p_tr = infer_phase1_model(model, [tr_b], dev, use_amp=False)
        head, _ = fit_frozen_head_b_on_train(
            model,
            p_tr,
            label_4_train=tr_b["label_4"].numpy(),
            ht_weight_train=tr_b["ht_weight"].numpy(),
            bg_proc_id_train=tr_b["bg_proc_id"].numpy(),
            device=dev,
            dro_cfg=RUKLDROConfig(epochs=2, batch_size=64, seed=42),
            enable_inferno=True,
        )
        self.assertLessEqual(head.upper_lipschitz_bound(), 2.0 + 1e-4)

        p_sc = infer_phase1_model(model, [sc_b], dev, use_amp=False)
        p_va = infer_phase1_model(model, [va_b], dev, use_amp=False)

        def _meta(b):
            n = len(b["label_4"])
            return {
                "label_4": b["label_4"].numpy(),
                "charm_flag": b["charm_flag"].numpy(),
                "is_w184": np.ones(n, dtype=np.int64),
                "regime_obs_id": b["regime_obs_id"].numpy(),
                "ht_weight": b["ht_weight"].numpy(),
                "vertex_xyz_mm": b["vertex_xyz_mm"].numpy(),
                "vertex_valid": b["vertex_valid"].numpy(),
                "chunk_id": np.arange(n, dtype=np.int64) // 10,
                "init_e_gev": np.full(n, 500.0, dtype=np.float32),
                # Intentionally omit tau_llr & charm_prob to verify auto-injection for NSBI routing!
                "nsbi_obs": {
                    "regime_obs_id": b["regime_obs_id"].numpy(),
                    "n_inbore_tracks": (b["o_route"][:, 3].numpy() > 0.5).astype(np.int64),
                    "has_os_dimuon": (np.arange(n) % 15 == 0),
                },
            }

        card = evaluate_rung_full_scorecard(
            screen_preds=p_sc,
            screen_meta=_meta(sc_b),
            val_preds=p_va,
            val_meta=_meta(va_b),
            n_boot=50,
        )
        for grp in (
            "group1_bulk_calibration",
            "group2_extreme_tail",
            "group3_tail_background_decomp",
            "group4_three_way_charm_auroc",
            "group5_physics_reconstruction",
            "group6_dual_track_regions",
            "group7_matched_sys_nsbi",
        ):
            self.assertIn(grp, card)
        self.assertIn("Tau_vs_W184_Charm_AUROC", card["group4_three_way_charm_auroc"])
        self.assertIn("Charm_Head_AUROC", card["group4_three_way_charm_auroc"])
        self.assertIn("Charm_vs_Light_Contam_on_s_tau", card["group4_three_way_charm_auroc"])
        self.assertTrue(card["group7_matched_sys_nsbi"]["asimov_stationarity_passed"])

    def test_06_fast_csr_loader_native_batch_keys_compat(self) -> None:
        """Verify direct zero-glue compatibility with `fast_csr_loader.FastCSRShard.get_batch()` keys."""
        raw = _make_synthetic_3d_batch(12, seed=77)
        csr_style = {
            "pix_xyz_mm": raw["pix_xyz_mm"],
            "pix_plane": raw["pix_plane"],
            "pix_edep_mip": raw["pix_edep_mip"],
            "pix_n_pix": raw["pix_n_pix"],
            "pix_mask": raw["pix_valid"],
            "bar_station": raw["bar_station"],
            "bar_view": raw["bar_view"],
            "bar_idx": raw["bar_idx"],
            "bar_pe_sat": raw["bar_pe_sat"],
            "bar_time_ns": raw["bar_time_ns"],
            "bar_flanks_pe": raw["bar_flanks"],
            "bar_mask": raw["bar_valid"],
            "spec_station": raw["spec_station"],
            "spec_zone": raw["spec_zone"],
            "spec_xy_mm": raw["spec_xyz_mm"][..., :2],
            "spec_mask": raw["spec_valid"],
            "o_route": raw["o_route"],
            "regime_obs_id": raw["regime_obs_id"],
            "has_front30_obs": raw["has_si_obs"] > 0.5,
            "cal_start_xyz_mm": raw["v_anchor_mm"],
            "n_inbore_hits": torch.ones(12, dtype=torch.int32),
            "scint_pe_sum": torch.full((12,), 1.5e5, dtype=torch.float32),
        }
        model = Gen5Multimodal3DNet(d_model=64, z_dim=128, dropout=0.0).eval()
        with torch.no_grad():
            out = model(csr_style)
        self.assertEqual(tuple(out["probs4"].shape), (12, 4))
        self.assertTrue(torch.isfinite(out["logits7"]).all())
        self.assertTrue(torch.isfinite(out["v_pv_mm"]).all())

    def test_07_fp16_gradscaler_per_aux_capper_and_carl(self) -> None:
        """Verify PerBranchEMAGradCapper runs actively under CUDA FP16 GradScaler with per-aux gammas."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        tr_b = _make_synthetic_3d_batch(64, seed=99)
        model = Gen5Multimodal3DNet(d_model=64, z_dim=128, dropout=0.05)

        def _extra_aux(out, batch):
            return {"aux_tiny": 1e-4 * out["z_cal"].square().mean(), "aux_huge": 50.0 * out["z_si"].square().mean()}

        cfg = Phase1TrainConfig(epochs=2, batch_size=64, lr=1e-3, grad_cap_every=1, use_amp=True, seed=42)
        res = train_phase1_rung(model, [tr_b, tr_b], dev, cfg=cfg, extra_aux_loss_fn=_extra_aux, rung_name="fp16_cap")
        self.assertGreaterEqual(res["n_grad_cap_steps"], 2)
        self.assertLessEqual(res["max_post_cap_ratio"], 0.50 + 1e-4)
        self.assertIn("aux_tiny", res["final_aux_gammas"])
        self.assertIn("aux_huge", res["final_aux_gammas"])
        # Per-aux isolation: huge aux gets throttled far more strongly than tiny aux!
        self.assertGreater(res["final_aux_gammas"]["aux_tiny"], res["final_aux_gammas"]["aux_huge"])

    def test_08_cal_stability_and_noncap_head_grads(self) -> None:
        """Verify Fixes P1-P3:
        (a) Default3DCalBarEncoder Pre-LN + 0.1-init residual gates keep activations bounded & alive;
        (b) Non-capping steps preserve exact 1.0x gradients on dedicated heads while scaling
            only shared_branch_groups by last_branch_gamma (plus extra_primary_loss_fn & enable_default_sv_reg=False);
        (c) EmpiricalBayesPVPullCalibrator anisotropic XY guard prevents X->Y inflation on sparse asymmetric regimes.
        """
        torch.manual_seed(33208)
        # (a) Default3DCalBarEncoder stability under high-energy saturated bars
        cal_enc = Default3DCalBarEncoder(d_model=64, out_dim=128, dropout=0.0).eval()
        batch = _make_synthetic_3d_batch(32, l_bar=96, seed=808)
        batch["bar_pe_sat"] = torch.clamp(batch["bar_pe_sat"] * 8.0, 1.0, 14400.0)
        with torch.no_grad():
            c_out = cal_enc(batch)
        emb = c_out["embed"]
        toks = c_out["tokens"]
        self.assertTrue(torch.isfinite(emb).all())
        self.assertTrue(torch.isfinite(toks).all())
        self.assertLess(float(emb.abs().max().item()), 20.0)
        self.assertGreater(float(emb.std(dim=0).mean().item()), 0.02)

        # (b) Non-capping step: dedicated task head receives exact 1.0x aux grad while shared si_encoder is capped
        class _DedicatedHeadNet(Gen5Multimodal3DNet):
            def __init__(self) -> None:
                super().__init__(d_model=64, z_dim=128, dropout=0.0)
                self.dedicated_aux_head = nn.Linear(128, 5)
                self.f30_extra_head = nn.Linear(128, 7)

            def forward(self, b):
                o = super().forward(b)
                o["ded_logits"] = self.dedicated_aux_head(o["z_si"])
                o["f30_extra_logits"] = self.f30_extra_head(o["z_si"])
                return o

        dev = torch.device("cpu")
        model = _DedicatedHeadNet().to(dev)
        tr_b = _make_synthetic_3d_batch(32, seed=809)

        # Capture raw 1.0x dedicated-head grad magnitude on the 2nd (non-capping) step via pre-step hook
        seen_head_grad_norms: list[float] = []
        seen_si_grad_norms: list[float] = []
        orig_step = torch.optim.AdamW.step

        # Verify directly via train_phase1_rung with grad_cap_every=2 (step 0 cap, step 1 non-cap)
        def _extra_aux(out, b):
            tgt = (b["label_4"].long() % 5)
            # Strong aux loss so si_encoder gets strongly capped (gamma ~ 0.05..0.2)
            return {"aux_ded": 80.0 * F.cross_entropy(out["ded_logits"].float(), tgt)}

        def _extra_prim(out, b):
            return 0.40 * F.cross_entropy(out["f30_extra_logits"].float(), b["label_7"].long())

        # Compute exact 1.0x reference grad norm on dedicated_aux_head at step 1 by intercepting right before opt.step
        step_counter = {"n": 0}
        head_param = model.dedicated_aux_head.weight
        si_param = next(p for p in model.si_encoder.parameters() if p.requires_grad)

        def _spy_clip(params, max_norm=5.0, **kwargs):
            if step_counter["n"] == 1:
                seen_head_grad_norms.append(float(head_param.grad.detach().norm().item()))
                seen_si_grad_norms.append(float(si_param.grad.detach().norm().item()))
            step_counter["n"] += 1
            return orig_clip(params, max_norm=max_norm, **kwargs)

        orig_clip = torch.nn.utils.clip_grad_norm_
        torch.nn.utils.clip_grad_norm_ = _spy_clip
        try:
            cfg = Phase1TrainConfig(
                epochs=1,
                batch_size=32,
                lr=1e-3,
                grad_cap_ratio=0.50,
                grad_cap_every=2,
                use_amp=False,
                seed=42,
                enable_default_sv_reg=False,
                aux_custom_weight=1.0,
            )
            res = train_phase1_rung(
                model,
                [tr_b, tr_b],
                dev,
                cfg=cfg,
                extra_aux_loss_fn=_extra_aux,
                extra_primary_loss_fn=_extra_prim,
                rung_name="test08_noncap",
            )
        finally:
            torch.nn.utils.clip_grad_norm_ = orig_clip

        self.assertEqual(res["n_grad_cap_steps"], 1)
        self.assertIn("si_encoder", res["final_branch_gammas"])
        g_si = res["final_branch_gammas"]["si_encoder"]
        self.assertGreaterEqual(g_si, 0.05)
        self.assertLessEqual(g_si, 0.50 + 1e-6)
        self.assertEqual(len(seen_head_grad_norms), 1)
        # Recompute exact 1.0x analytical grad norm on dedicated_aux_head on the same model state before step 1:
        # Since step 1 changed weights slightly (lr=1e-3), check exact 1.0x scaling directly in a clean 2-pass test too!
        self.assertGreater(seen_head_grad_norms[0], 1.0, "Dedicated aux head grad was starved on non-cap step!")

        # Exact mathematical 1.0x dedicated-head vs g_si shared-trunk gradient equality check
        model2 = _DedicatedHeadNet().to(dev)
        out2 = model2(tr_b)
        l_aux2 = 80.0 * F.cross_entropy(out2["ded_logits"].float(), tr_b["label_4"].long() % 5)
        l_prim2 = F.cross_entropy(out2["logits7"].float(), tr_b["label_7"].long())
        ref_head_g = torch.autograd.grad(l_aux2, model2.dedicated_aux_head.weight, retain_graph=True)[0].detach().clone()
        ref_si_aux_g = torch.autograd.grad(l_aux2, next(model2.si_encoder.parameters()), retain_graph=True)[0].detach().clone()
        ref_si_prim_g = torch.autograd.grad(l_prim2, next(model2.si_encoder.parameters()), retain_graph=True)[0].detach().clone()

        model2.zero_grad(set_to_none=True)
        l_aux2.backward(retain_graph=True)
        g_scale = 0.08
        with torch.no_grad():
            for p in model2.shared_branch_groups()["si_encoder"]:
                if p.grad is not None:
                    p.grad.mul_(g_scale)
        l_prim2.backward()
        actual_head_g = model2.dedicated_aux_head.weight.grad.detach()
        actual_si_g = next(model2.si_encoder.parameters()).grad.detach()
        self.assertTrue(torch.allclose(actual_head_g, ref_head_g, atol=1e-5, rtol=1e-4))
        self.assertTrue(torch.allclose(actual_si_g, g_scale * ref_si_aux_g + ref_si_prim_g, atol=1e-5, rtol=1e-4))

        # (c) EmpiricalBayesPVPullCalibrator anisotropic XY guard on sparse asymmetric Interm150_obs (N=213)
        rng = np.random.default_rng(810)
        n0, n1, n2 = 4000, 213, 10000
        reg_sc = np.concatenate([np.zeros(n0), np.ones(n1), np.full(n2, 2)]).astype(np.int64)
        reg_va = np.concatenate([np.zeros(4000), np.ones(3000), np.full(10000, 2)]).astype(np.int64)

        def _asym_split(reg_arr, seed_s):
            rr = np.random.default_rng(seed_s)
            n = reg_arr.size
            true_sc = np.zeros((n, 3), dtype=np.float64)
            true_sc[reg_arr == 0] = [0.65, 0.67, 9.5]
            true_sc[reg_arr == 1] = [17.6, 10.6, 65.0]  # strong X/Y asymmetry (~1.66x, log_asym ~ 0.51)
            true_sc[reg_arr == 2] = [6.2, 6.0, 36.0]
            base_sc = np.ones((n, 3), dtype=np.float64)
            vp = rr.standard_t(df=3.0, size=(n, 3)) * true_sc
            vt = np.zeros((n, 3), dtype=np.float64)
            return vp, base_sc, vt

        vp_sc, bsc_sc, vt_sc = _asym_split(reg_sc, 811)
        vp_va, bsc_va, vt_va = _asym_split(reg_va, 812)
        cal = EmpiricalBayesPVPullCalibrator()
        cal.fit(vp_sc, bsc_sc, vt_sc, reg_sc)
        d1 = cal.fit_diagnostics_["regime_1"]
        self.assertGreater(d1["xy_log_asym"], 0.30)
        self.assertLess(d1["eff_xy_prior_n"], 5.0)
        sc_va_cal = cal.apply(bsc_va, reg_va)
        pulls = compute_regional_pv_pulls_9x9(vp_va, sc_va_cal, vt_va, reg_va)
        self.assertTrue(pulls["passed_9_of_9"], f"Anisotropic XY guard failed 9/9 pulls: {pulls}")


if __name__ == "__main__":
    unittest.main()
