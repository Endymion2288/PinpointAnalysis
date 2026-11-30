"""Mandatory Pre-Step-4B Test Gate for Pinpoint-Gen5 Stage 335 (Phase 4: NSBI Closure, Stress & Freeze).

Implements ALL 5 mandatory Spec §4 verification tests (`T1–T5`) strictly under
`Gen5SealAuditGuard(allow_untouched_holdout=False)` (`r <= 14` ONLY, zero reads/touches of
`Dev-Holdout r == 15`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`, `v6_clean_v3`):
  1. `test_01_monotone_ispline_carl_calibrator` (`T1`):
     Verifies cubic `I-spline` basis bounds `[0, 1]`, strict monotonicity, Kish-ESS smooth ceiling
     `G_max in [3.5, 4.8]`, exact `brentq` martingale closure `|E_bkg[exp(g)] - 1| < 1e-6`, elimination
     of PAVA right-boundary single-event spikes, and bitwise-exact JSON round-trip.
  2. `test_02_centered_sally_and_full_5gate_dual_z0` (`T2`):
     Verifies `PostHocSallyRegressor` exact centering (`|E[t_tilde]| < 1e-6`), cumulant normalization
     (`|E[exp(±t_tilde - kappa)] - 1| < 1e-6`), `Gate-A == 0.0`, `align_phase4_tangents_to_nsbi_base7`,
     `compute_pinpoint_2t_hllhc_weights` (`S_tau == 40.0`, `B_tot == 13300.0`), `RegimeSimplexBlender`,
     and `evaluate_phase4_full_nsbi_closure` with ALL `5/5` ATLAS gates `available == True` (incl. `Gate 3`
     & `Gate 4`), dual `Dev-Val MC-yield` + `Physical 2t HL-LHC Z0_sys,2t`, and fast Wilks/Hermans smoke.
  3. `test_03_systematics_stress_audit_and_pixdark` (`T3`):
     Verifies `escale_birks` (`14,400` SiPM cap & `< 3 PE` threshold), `pix_dark_diff` (`PixDark 1e-5`
     false `Front30_obs` rate `< 1e-6` on real `dev_val` shard + `1->2` diffusion), SM `V-A` `tau_pol_va`
     exact per-mode & total mean `== 1.0` (`< 1e-6`), `w184_charm_frag` & `flux_nc_tail` unbiasedness,
     and `Gate-A == 0.0` (zero truth leakage in perturbed batches).
  4. `test_04_relational_pretrain_and_800k_ht_selection` (`T4`):
     Verifies `E5-0B` `pretrain_unified_relational_trunk` + `load_relational_pretrained_trunk`
     (`Gate-A == 0.0`, `i.i.d. <= 1e-5`), AND `select_train800k_from_pool` on real `2.55M`
     `dev_train_index.parquet` + `pass1_dev_train_scores.parquet` via `polars 0.18.13` (`.read_parquet`/`.groupby`):
     exact `800,000` (`100%` tau, `100%` Top-15% bg, `r_mod20 <= 9`, `HT rel_err < 1e-4`, `Gate-A == 0.0`).
  5. `test_05_pre_holdout_freeze_manifest_seal_guard` (`T5`):
     Verifies cryptographic SHA256 reproducibility (`compute_file_sha256`, `compute_json_sha256`,
     `verify_freeze_manifest_integrity`, tamper detection) AND explicitly asserts `SealViolationError`
     on any `r >= 15` (`dev_holdout`, `Cal-A`, `Cut-B`, `Confirm`) path or manifest field!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
from typing import Any
import unittest

import numpy as np
import polars as pl
import torch

from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    fit_carl_logit_calibrator,
    apply_carl_logit_calibrator,
    labels_to_process_index,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    DEV_TRAIN_POPULATION_TOTAL,
    PASS1_SCORES_PATH,
)
from analysis.flavour.gen5.phase3.unified_spconv_moe_pvsi import build_unified_model
from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import (
    compute_file_sha256,
    compute_json_sha256,
    load_phase4_shard_context,
    select_train800k_from_pool,
    verify_freeze_manifest_integrity,
)
from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
    PHASE4_SYST_NAMES,
    MonotoneISplineCARLCalibrator,
    PostHocSallyRegressor,
    RegimeSimplexBlender,
    align_phase4_tangents_to_nsbi_base7,
    apply_monotone_ispline_carl,
    compute_pinpoint_2t_hllhc_weights,
    evaluate_cubic_ispline_basis,
    evaluate_phase4_full_nsbi_closure,
    fit_monotone_ispline_carl,
    fit_posthoc_sally_5x5,
    fit_regime_simplex_blender,
)
from analysis.flavour.gen5.phase4.phase0b_relational_pretrain import (
    RelationalPretrainConfig,
    load_relational_pretrained_trunk,
    pretrain_unified_relational_trunk,
)
from analysis.flavour.gen5.phase4.systematics_stress_audit import (
    compute_flux_nc_tail_reweight,
    compute_tau_va_polarization_reweight,
    compute_w184_charm_reweight,
    evaluate_pixdark_false_front30_rate,
    perturb_batch_escale_birks,
    perturb_batch_pix_dark_diffusion,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from tests.test_gen5_phase3_scaling import _get_real_64_front30_batch, _slice_batch, _to_device


class TestGen5Phase4NSBIAndStress(unittest.TestCase):
    """Mandatory 5-test Spec §4 pre-Step-4B gate for Stage 335 Phase 4 (`T1–T5`)."""

    # ------------------------------------------------------------------
    # T1: MonotoneISplineCARLCalibrator
    # ------------------------------------------------------------------

    def test_01_monotone_ispline_carl_calibrator(self) -> None:
        """Verify I-spline basis bounds, monotonicity, Kish-ESS ceiling, exact brentq martingale & PAVA spike fix."""
        # 1. Verify cubic I-spline basis mathematical invariants
        knots = np.linspace(-3.0, 3.0, 9)
        z_grid = np.linspace(-5.0, 5.0, 401)
        basis = evaluate_cubic_ispline_basis(z_grid, knots)
        self.assertEqual(basis.shape, (401, 8))
        self.assertTrue(np.all(np.isfinite(basis)))
        self.assertGreaterEqual(float(basis.min()), -1e-12)
        self.assertLessEqual(float(basis.max()), 1.0 + 1e-12)
        self.assertTrue(np.allclose(evaluate_cubic_ispline_basis(np.array([-4.0]), knots), 0.0, atol=1e-12))
        self.assertTrue(np.allclose(evaluate_cubic_ispline_basis(np.array([4.0]), knots), 1.0, atol=1e-12))
        self.assertGreaterEqual(float(np.min(np.diff(basis, axis=0))), -1e-12)

        # 2. Synthetic 5-process screen/val with a sharp eCC_charm right-tail outlier spike (+14.0)
        rng = np.random.default_rng(33501)
        n_sc = 12_000
        y_sc = rng.choice(4, size=n_sc, p=[0.14, 0.54, 0.10, 0.22]).astype(np.int64)
        hc_sc = ((y_sc < 2) & (rng.random(n_sc) < 0.14)).astype(bool)
        is_sig = y_sc == 2
        g_raw_sc = rng.normal(-0.8, 1.1, size=(n_sc, 5)) + 2.1 * is_sig[:, None]
        # Inject one extreme right-tail background event on eCC_charm (process 1) above all signal scores
        proc_sc = labels_to_process_index(y_sc, hc_sc)
        ecc_c_idx = np.flatnonzero(proc_sc == 1)
        self.assertGreater(ecc_c_idx.size, 50)
        g_raw_sc[ecc_c_idx[0], 1] = 14.0

        # Compare PAVA baseline vs MonotoneISplineCARLCalibrator on an unseen val spike
        pava_cal = fit_carl_logit_calibrator(g_raw_sc, y_sc, has_charm_dev=hc_sc)
        spline_cal = fit_monotone_ispline_carl(g_raw_sc, y_sc, has_charm_screen=hc_sc)

        g_sc_cal = apply_monotone_ispline_carl(g_raw_sc, spline_cal)
        self.assertEqual(g_sc_cal.shape, (n_sc, 5))
        self.assertTrue(np.all(np.isfinite(g_sc_cal)))

        # Check all 5 processes: monotonicity, ceiling G_max in [3.5, 4.8], exact brentq martingale < 1e-6
        z_test = np.linspace(-50.0, 50.0, 201)
        z_test_5 = np.repeat(z_test[:, None], 5, axis=1)
        g_test_5 = apply_monotone_ispline_carl(z_test_5, spline_cal)
        max_mart_err = 0.0
        for k in range(5):
            pp = spline_cal.params[k]
            self.assertIsNotNone(pp)
            self.assertGreater(pp.a, 0.25)
            self.assertTrue(all(c >= 0.0 for c in pp.c))
            self.assertGreaterEqual(pp.g_max, 3.5)
            self.assertLessEqual(pp.g_max, 4.8)
            # Unconditional smooth ceiling even at z = +/-50!
            self.assertLess(float(np.max(np.abs(g_test_5[:, k]))), pp.g_max + 1e-9)
            # Strict non-decreasing monotonicity
            self.assertGreaterEqual(float(np.min(np.diff(g_test_5[:, k]))), -1e-12)
            # Exact brentq martingale closure |E_bkg[exp(g)] - 1| < 1e-6
            mk = proc_sc == k
            e_exp = float(np.mean(np.exp(g_sc_cal[mk, k])))
            err_k = abs(e_exp - 1.0)
            max_mart_err = max(max_mart_err, err_k)
            self.assertLess(err_k, 1e-6, f"Process {k} martingale err {err_k:.2e} >= 1e-6")
            self.assertLess(abs(pp.screen_e_bkg_exp_g - 1.0), 1e-6)

        # Verify PAVA right-boundary saturation (+8.0 -> exp=2981) is eliminated by I-spline ceiling (<= 4.8)
        g_probe = np.full((1, 5), 25.0, dtype=np.float64)
        g_pava_hi = float(apply_carl_logit_calibrator(g_probe, pava_cal)[0, 1])
        g_spline_hi = float(apply_monotone_ispline_carl(g_probe, spline_cal)[0, 1])
        self.assertLessEqual(g_spline_hi, 4.8)
        self.assertLess(g_spline_hi, g_pava_hi, f"Expected I-spline {g_spline_hi:.2f} < PAVA {g_pava_hi:.2f}")

        # Bitwise-exact JSON serialization round-trip
        ser = json.dumps(spline_cal.to_dict())
        cal_rt = MonotoneISplineCARLCalibrator.from_dict(json.loads(ser))
        g_rt = apply_monotone_ispline_carl(g_raw_sc[:256], cal_rt)
        self.assertEqual(float(np.max(np.abs(g_rt - g_sc_cal[:256]))), 0.0)

        print(
            f"[T1] I-Spline CARL OK: max_martingale_err={max_mart_err:.2e} (<1e-6), "
            f"tail_probe PAVA={g_pava_hi:.2f} -> ISpline={g_spline_hi:.2f} (<=4.8), roundtrip_diff=0.0"
        )

    # ------------------------------------------------------------------
    # T2: Centered 5x5 SALLY, RegimeSimplexBlender, 5/5 ATLAS & Dual Z0
    # ------------------------------------------------------------------

    def test_02_centered_sally_and_full_5gate_dual_z0(self) -> None:
        """Verify centered cumulant SALLY, 2t HL-LHC weights, RegimeSimplexBlender, and 5/5 ATLAS + Dual Z0."""
        rng = np.random.default_rng(33502)
        n_sc = 6_000
        n_va = 6_000

        def _make_split(n: int) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, np.ndarray]], list[dict[str, np.ndarray]], np.ndarray]:
            y4 = rng.choice(4, size=n, p=[0.13, 0.56, 0.10, 0.21]).astype(np.int64)
            hc = ((y4 < 2) & (rng.random(n) < 0.14)).astype(bool)
            reg = rng.choice(4, size=n, p=[0.10, 0.02, 0.68, 0.20]).astype(np.int64)
            is_sig = (y4 == 2).astype(np.float64)
            x_lat = rng.normal(0.0, 1.0, size=(n, 6))
            x_lat[:, 0] += 1.45 * is_sig
            x_lat[:, 1] += 0.70 * is_sig - 0.55 * hc.astype(np.float64)
            o_route = np.zeros((n, 8), dtype=np.float32)
            for i in range(n):
                o_route[i, int(reg[i])] = 1.0
            o_route[:, 4] = np.clip(0.5 + 0.2 * x_lat[:, 2], 0.0, 1.0)
            scint_pe = np.exp(np.clip(4.5 + 0.6 * x_lat[:, 2] + 0.5 * is_sig, 1.0, 9.0)).astype(np.float32)
            pi0_em = np.clip(0.35 + 0.15 * x_lat[:, 3] + 0.15 * is_sig, 0.0, 1.0).astype(np.float32)
            os_dimu = ((y4 == 1) & hc & (reg == 3) & (rng.random(n) < 0.35)).astype(np.int64)

            def _make_seed_preds(noise_sd: float, shift: float = 0.0) -> dict[str, np.ndarray]:
                base_score = 1.15 * x_lat[:, 0] + 0.45 * x_lat[:, 1] + shift + rng.normal(0.0, noise_sd, size=n)
                p5 = np.stack(
                    [base_score + rng.normal(0.0, 0.20, size=n) - 0.15 * k for k in range(5)],
                    axis=1,
                ).astype(np.float32)
                lg4 = np.stack(
                    [
                        -0.3 * x_lat[:, 0] + rng.normal(0.0, 0.4, size=n),
                        0.4 - 0.4 * x_lat[:, 0] + rng.normal(0.0, 0.4, size=n),
                        base_score,
                        -0.2 * x_lat[:, 0] + rng.normal(0.0, 0.4, size=n),
                    ],
                    axis=1,
                )
                ex = np.exp(lg4 - lg4.max(axis=1, keepdims=True))
                p4 = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
                return {
                    "s_np": base_score.astype(np.float32),
                    "s_tau": base_score.astype(np.float32),
                    "proc5_logits": p5,
                    "probs4": p4,
                    "charm_logit": (1.2 * hc.astype(np.float32) - 0.5 * is_sig.astype(np.float32) + rng.normal(0.0, 0.3, size=n)).astype(np.float32),
                    "v_pv_mm": rng.normal(0.0, 1.0, size=(n, 3)).astype(np.float32),
                    "scale_pv_mm": np.ones((n, 3), dtype=np.float32),
                }

            e4e_list = [_make_seed_preds(0.18, 0.05) for _ in range(3)]
            e4f_list = [_make_seed_preds(0.22, -0.05) for _ in range(2)]
            meta = {
                "label_4": y4,
                "has_charm": hc,
                "charm_flag": hc.astype(np.int64),
                "regime_obs_id": reg,
                "ht_weight": np.ones(n, dtype=np.float32),
                "o_route": o_route,
                "scint_pe_sum": scint_pe,
                "pi0_em_frac": pi0_em,
                "has_os_dimuon": os_dimu,
                "lead_inbore_p_gev": np.where(reg == 3, 45.0, 0.0).astype(np.float32),
                "nsbi_obs": {
                    "scint_pe_sum": scint_pe,
                    "pi0_em_frac": pi0_em,
                    "has_os_dimuon": os_dimu,
                    "regime_obs_id": reg,
                },
            }
            feats = np.concatenate([x_lat[:, :4], o_route[:, :4]], axis=1).astype(np.float64)
            return meta, e4e_list[0], e4e_list, e4f_list, feats

        sc_meta, _, sc_e4e, sc_e4f, x_sc = _make_split(n_sc)
        va_meta, _, va_e4e, va_e4f, x_va = _make_split(n_va)

        # 1. Verify Physical 2-Tonne HL-LHC weight conservation (both share modes)
        for smode in ("mc8588_exact", "stage330_fiducial"):
            w2t = compute_pinpoint_2t_hllhc_weights(
                va_meta["label_4"], va_meta["has_charm"], s_tau_target=40.0, b_tot_target=13300.0, share_mode=smode
            )
            self.assertAlmostEqual(float(w2t[va_meta["label_4"] == 2].sum()), 40.0, places=6)
            self.assertAlmostEqual(float(w2t[va_meta["label_4"] != 2].sum()), 13300.0, places=5)

        # 2. Fit RegimeSimplexBlender strictly on Dev-Screen and blend Dev-Screen & Dev-Val
        blender = fit_regime_simplex_blender(sc_e4e, sc_e4f, sc_meta)
        bl_rt = RegimeSimplexBlender.from_dict(json.loads(json.dumps(blender.to_dict())))
        sc_blend = bl_rt.blend(sc_e4e, sc_e4f, sc_meta["regime_obs_id"])
        va_blend = bl_rt.blend(va_e4e, va_e4f, va_meta["regime_obs_id"])
        self.assertEqual(sc_blend["proc5_logits"].shape, (n_sc, 5))
        self.assertEqual(va_blend["proc5_logits"].shape, (n_va, 5))

        # 3. Fit centered cumulant-normalized 5x5 SALLY regressor
        def _reweight_pair(x_arr: np.ndarray, col: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
            wp = np.exp(np.clip(+scale * x_arr[:, col], -1.5, 1.5))
            wm = np.exp(np.clip(-scale * x_arr[:, col], -1.5, 1.5))
            return wp / wp.mean(), wm / wm.mean()

        rew_sc = {
            "w184_charm_frag": _reweight_pair(x_sc, 1, 0.20),
            "tau_pol_va": _reweight_pair(x_sc, 0, 0.25),
            "flux_nc_tail": _reweight_pair(x_sc, 2, 0.18),
        }
        # Hit-perturbed paired features (small smooth shift along observable axes)
        paired_sc = {
            "escale_birks": (x_sc + np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0]), x_sc - np.array([0.0, 0.0, 0.12, 0.0, 0.0, 0.0, 0.0, 0.0])),
            "pix_dark_diff": (x_sc + np.array([0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0]), x_sc - np.array([0.0, 0.0, 0.0, 0.10, 0.0, 0.0, 0.0, 0.0])),
        }
        sally = fit_posthoc_sally_5x5(
            x_sc,
            sc_meta["label_4"],
            has_charm_screen=sc_meta["has_charm"],
            reweight_targets=rew_sc,
            paired_features=paired_sc,
        )
        sally_rt = PostHocSallyRegressor.from_dict(json.loads(json.dumps(sally.to_dict())))
        tb5_sc, ts5_sc = sally_rt.predict_tangents(x_sc)
        self.assertEqual(tb5_sc.shape, (n_sc, 5, 5))
        self.assertEqual(ts5_sc.shape, (n_sc, 5))

        # Verify exact Dev-Screen centering (< 1e-6) AND exact cumulant normalization (< 1e-6)
        proc_sc = labels_to_process_index(sc_meta["label_4"], sc_meta["has_charm"])
        max_center_err = 0.0
        max_cum_err = 0.0
        for k in range(5):
            mk = proc_sc == k
            for s_i in range(5):
                mean_t = float(np.mean(tb5_sc[mk, k, s_i]))
                max_center_err = max(max_center_err, abs(mean_t))
                self.assertLess(abs(mean_t), 1e-6, f"Uncentered SALLY proc={k} syst={s_i}: {mean_t}")
                e_p = float(np.mean(np.exp(tb5_sc[mk, k, s_i] - sally_rt.bkg_cumulant_plus1[k, s_i])))
                e_m = float(np.mean(np.exp(-tb5_sc[mk, k, s_i] - sally_rt.bkg_cumulant_minus1[k, s_i])))
                max_cum_err = max(max_cum_err, abs(e_p - 1.0), abs(e_m - 1.0))
                self.assertLess(abs(e_p - 1.0), 1e-6)
                self.assertLess(abs(e_m - 1.0), 1e-6)

        tb7, ts7 = align_phase4_tangents_to_nsbi_base7(tb5_sc, ts5_sc)
        self.assertEqual(tb7.shape, (n_sc, 5, 7))
        self.assertEqual(ts7.shape, (n_sc, 7))
        self.assertTrue(np.allclose(tb7[:, :, 0], 0.0))

        # 4. Run full 5-gate + Dual Z0 + fast Wilks/Hermans smoke
        obs_va = {
            "s_np": va_blend["s_np"].astype(np.float64),
            "log1p_scint_pe": np.log1p(np.maximum(va_meta["scint_pe_sum"].astype(np.float64), 0.0)),
            "pi0_em_frac": va_meta["pi0_em_frac"].astype(np.float64),
        }
        wp_ch, wm_ch = _reweight_pair(x_va, 1, 0.20)
        wp_tp, wm_tp = _reweight_pair(x_va, 0, 0.25)
        wp_fn, wm_fn = _reweight_pair(x_va, 2, 0.18)
        gate3_reals = {
            "escale_birks": {
                "obs_plus": {**obs_va, "log1p_scint_pe": obs_va["log1p_scint_pe"] + 0.02},
                "obs_minus": {**obs_va, "log1p_scint_pe": obs_va["log1p_scint_pe"] - 0.02},
                "is_signal_only": False,
            },
            "pix_dark_diff": {
                "obs_plus": {**obs_va, "pi0_em_frac": np.clip(obs_va["pi0_em_frac"] + 0.01, 0.0, 1.0)},
                "obs_minus": {**obs_va, "pi0_em_frac": np.clip(obs_va["pi0_em_frac"] - 0.01, 0.0, 1.0)},
                "is_signal_only": False,
            },
            "w184_charm_frag": {"obs_plus": obs_va, "obs_minus": obs_va, "w_plus": wp_ch, "w_minus": wm_ch, "is_signal_only": False},
            "tau_pol_va": {"obs_plus": obs_va, "obs_minus": obs_va, "w_plus": wp_tp, "w_minus": wm_tp, "is_signal_only": True},
            "flux_nc_tail": {"obs_plus": obs_va, "obs_minus": obs_va, "w_plus": wp_fn, "w_minus": wm_fn, "is_signal_only": False},
        }
        res = evaluate_phase4_full_nsbi_closure(
            screen_preds=sc_blend,
            screen_meta=sc_meta,
            val_preds=va_blend,
            val_meta=va_meta,
            seed_screen_proc5_list=[p["proc5_logits"] for p in sc_e4e + sc_e4f],
            seed_val_proc5_list=[p["proc5_logits"] for p in va_e4e + va_e4f],
            sally_reg=sally_rt,
            features_val_sally=x_va,
            gate3_shifted_realizations=gate3_reals,
            syst_cfg=NSBISystematicsConfig(),
            n_wilks_toys=40,
            n_hermans_draws=30,
            workers=2,
            seed=33502,
        )
        self.assertEqual(int(res["n_gates_available"]), 5, f"Expected all 5/5 ATLAS gates available: {res['atlas_5_gates'].keys()}")
        self.assertTrue(bool(res["atlas_5_gates"]["gate3_morphing_closure"]["available"]))
        self.assertTrue(bool(res["atlas_5_gates"]["gate4_ensemble_stability"]["available"]))
        self.assertTrue(bool(res["atlas_5_gates"]["gate4_ensemble_stability"]["passed"]))
        z_mc = float(res["dual_z0"]["dev_val_mc_yield"]["z0_sys"])
        z_2t = float(res["dual_z0"]["physical_2t_hllhc_mc8588_exact"]["z0_sys_2t"])
        self.assertTrue(math.isfinite(z_mc) and z_mc > 0.0)
        self.assertTrue(math.isfinite(z_2t) and z_2t > 0.0)
        self.assertGreater(int(res["wilks_null_toys"].get("n_toys", 0)), 0)
        self.assertIn("max_abs_coverage_error", res["hermans_sbc"])

        print(
            f"[T2] SALLY+5Gate+DualZ0 OK: max_center_err={max_center_err:.2e}, max_cum_err={max_cum_err:.2e}, "
            f"gates_avail={res['n_gates_available']}/5, gates_pass={res['n_gates_passed']}/5, "
            f"Z0_MC={z_mc:.2f}, Z0_2t={z_2t:.2f}"
        )

    # ------------------------------------------------------------------
    # T3: 5-Systematic Stress Audit & PixDark < 1e-6
    # ------------------------------------------------------------------

    def test_03_systematics_stress_audit_and_pixdark(self) -> None:
        """Verify escale/Birks caps, PixDark false F30 < 1e-6, exact V-A tau pol mean==1.0 & Gate-A==0."""
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            # 1. Hit-level observable perturbations on real 16-ev Front30_obs batch
            b16 = _slice_batch(_get_real_64_front30_batch(), 16)
            b_es = perturb_batch_escale_birks(b16, escale_mult=1.05, birks_strength=0.35)
            pe_es = b_es["scint_pe_grid"].float()
            self.assertLessEqual(float(pe_es.max().item()), 14400.0 + 1e-4)
            # Check < 3.0 PE threshold enforcement
            nz_es = pe_es[pe_es > 0.0]
            if nz_es.numel() > 0:
                self.assertGreaterEqual(float(nz_es.min().item()), 3.0 - 1e-5)

            # Verify Gate-A == 0.0 on BOTH hit perturbation functions (mutating truth keys cannot alter perturbed observables!)
            b16_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b16.items()}
            b16_mut["label_4"] = torch.full_like(b16_mut["label_4"], 3)
            b16_mut["label_7"] = torch.full_like(b16_mut["label_7"], 6)
            b16_mut["charm_flag"] = torch.ones_like(b16_mut["charm_flag"])
            b_es_mut = perturb_batch_escale_birks(b16_mut, escale_mult=1.05, birks_strength=0.35)
            self.assertEqual(float((b_es["scint_pe_grid"] - b_es_mut["scint_pe_grid"]).abs().max().item()), 0.0)

            b_px = perturb_batch_pix_dark_diffusion(b16, dark_rate=1e-5, diffusion_frac=0.35, seed=33503)
            b_px_mut = perturb_batch_pix_dark_diffusion(b16_mut, dark_rate=1e-5, diffusion_frac=0.35, seed=33503)
            self.assertEqual(float((b_px["pix_xyz_mm"] - b_px_mut["pix_xyz_mm"]).abs().max().item()), 0.0)
            self.assertEqual(float((b_px["pix_edep_mip"] - b_px_mut["pix_edep_mip"]).abs().max().item()), 0.0)

            # 2. Real unsealed Dev-Val (r == 11) PixDark 1e-5 false Front30_obs routing rate < 1e-6!
            sh_va = open_fast_csr_shard("dev_val")
            pd_res = evaluate_pixdark_false_front30_rate(sh_va, dark_rate=1e-5, seed=33503, max_empirical_events=10_000)
            self.assertLess(float(pd_res["false_front30_routing_rate"]), 1e-6, f"PixDark false F30 >= 1e-6: {pd_res}")
            self.assertTrue(bool(pd_res["passed_lt_1e6"]))

            # 3. Exact truth-kinematic reweights on real unsealed Dev-Val metadata
            va_meta = {
                k: np.asarray(sh_va.get_event_array(k))
                for k in (
                    "label_4",
                    "bg_proc_id",
                    "charm_flag",
                    "is_w184",
                    "tau_branch",
                    "init_e_gev",
                    "true_e_had_gev",
                    "true_e_lep_gev",
                    "true_n_pi0",
                    "charm_decay_L3d_mm",
                    "charm_nu_e_gev",
                )
                if k in sh_va.keys
            }
            wp_pol, wm_pol = compute_tau_va_polarization_reweight(va_meta, pol_strength=1.0)
            y4_va = va_meta["label_4"]
            tb_va = va_meta["tau_branch"]
            sig_m = y4_va == 2
            self.assertTrue(np.all(np.isfinite(wp_pol)) and np.all(wp_pol > 0.0))
            self.assertTrue(np.allclose(wp_pol[~sig_m], 1.0))
            self.assertLess(abs(float(np.mean(wp_pol[sig_m])) - 1.0), 1e-6)
            self.assertLess(abs(float(np.mean(wm_pol[sig_m])) - 1.0), 1e-6)
            for m_id in (0, 1, 2):
                mm = sig_m & (tb_va == m_id)
                if np.any(mm):
                    self.assertLess(abs(float(np.mean(wp_pol[mm])) - 1.0), 1e-6, f"tau_pol mode {m_id} mean != 1")

            wp_ch, wm_ch = compute_w184_charm_reweight(va_meta, rate_shift=0.25, frag_sigma=1.0)
            is_ch = (y4_va != 2) & ((va_meta["charm_flag"] > 0) | np.isin(va_meta["bg_proc_id"], (1, 3)))
            self.assertTrue(np.all(np.isfinite(wp_ch)) and np.all(wp_ch > 0.0))
            self.assertAlmostEqual(float(np.mean(wp_ch[is_ch])), 1.25, places=5)
            self.assertAlmostEqual(float(np.mean(wm_ch[is_ch])), 0.75, places=5)

            wp_fn, wm_fn = compute_flux_nc_tail_reweight(va_meta, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)
            self.assertTrue(np.all(np.isfinite(wp_fn)) and np.all(wp_fn > 0.0))
            self.assertAlmostEqual(float(np.mean(wp_fn[y4_va == 3])), 1.30, places=4)
            self.assertAlmostEqual(float(np.mean(wm_fn[y4_va == 3])), 0.70, places=4)
            self.assertEqual(len(guard.violations), 0)

        print(
            f"[T3] 5-Syst Stress OK: pixdark_false_F30={pd_res['false_front30_routing_rate']:.2e} (<1e-6), "
            f"tau_pol_mean={float(np.mean(wp_pol[sig_m])):.9f}, charm_plus={float(np.mean(wp_ch[is_ch])):.4f}, "
            f"nc_plus={float(np.mean(wp_fn[y4_va == 3])):.4f}, Gate-A=0.0, seal=0"
        )

    # ------------------------------------------------------------------
    # T4: E5-0B Relational Pretrain & 800k HT Selection Closure
    # ------------------------------------------------------------------

    def test_04_relational_pretrain_and_800k_ht_selection(self) -> None:
        """Verify 800k HT selection (polars 0.18.13, r<=9, HT err<1e-4) & E5-0B pretrain+reload (Gate-A=0, i.i.d.<=1e-5)."""
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            # 1. Exact 800k HT selection on real 2.55M dev_train_index + pass1_dev_train_scores
            idx_path = GEN5_CACHE_ROOT / "dev_train_index.parquet"
            self.assertTrue(idx_path.is_file(), f"Missing {idx_path}")
            self.assertTrue(PASS1_SCORES_PATH.is_file(), f"Missing {PASS1_SCORES_PATH}")

            df_idx = pl.read_parquet(
                idx_path,
                columns=["run_id", "chunk_id", "evt_id", "r_mod20", "is_empty", "regime_obs_id", "label_4", "label_7", "bg_proc_id"],
            )
            self.assertLessEqual(int(df_idx["r_mod20"].max()), 9)
            df_ne = df_idx.filter(pl.col("is_empty") == 0)
            self.assertEqual(df_ne.height, DEV_TRAIN_POPULATION_TOTAL)
            # Explicit polars 0.18.13 .groupby() check
            _gb = df_ne.groupby("regime_obs_id").agg(pl.count().alias("n"))
            self.assertEqual(_gb.height, 4)

            df_p1 = pl.read_parquet(PASS1_SCORES_PATH, columns=["run_id", "chunk_id", "evt_id", "pass1_score"])
            df_pool = df_ne.join(df_p1, on=["run_id", "chunk_id", "evt_id"], how="left").with_columns(
                pl.col("pass1_score").fill_null(0.0).fill_nan(0.0)
            )
            sel800, info800 = select_train800k_from_pool(df_pool, target_n=800_000, seed=2026335)
            self.assertEqual(sel800.height, 800_000)
            self.assertLess(float(info800["ht_global_rel_err"]), 1e-4)
            self.assertLess(float(info800["ht_max_label4_rel_err"]), 1e-4)
            self.assertEqual(float(info800["rn_log_u7_gate_a_diff"]), 0.0)
            # Verify 100% of all 229,986 tau events retained!
            self.assertEqual(int(sel800.filter(pl.col("label_4") == 2).height), 229_986)

            # 2. Fast 2-step E5-0B relational trunk pretrain + reload + Gate-A==0 + i.i.d.<=1e-5
            dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            b16 = _slice_batch(_get_real_64_front30_batch(), 16)
            b8_dev = _to_device(_slice_batch(b16, 8), dev)
            model_pt = build_unified_model(seed=42, cal_ckpt_path="auto")
            cfg_pt = RelationalPretrainConfig(
                epochs=1,
                batch_size=16,
                lr=1.0e-3,
                cal_warmup_epochs=0,
                use_amp=(dev.type == "cuda"),
                seed=42,
            )
            with tempfile.TemporaryDirectory() as td:
                ckpt_p = Path(td) / "e5_0b_trunk_smoke.pt"
                hist_pt = pretrain_unified_relational_trunk(
                    model_pt,
                    [b16, b16],
                    dev,
                    cfg=cfg_pt,
                    save_trunk_path=ckpt_p,
                )
                self.assertTrue(ckpt_p.is_file())
                self.assertTrue(math.isfinite(float(hist_pt["history"][-1]["total_loss"])))

                # Reload strictly onto fresh PinpointGen5UnifiedNet & verify Gate-A == 0.0 and i.i.d. <= 1e-5
                model_fresh = build_unified_model(seed=43, cal_ckpt_path="auto").to(dev)
                load_info = load_relational_pretrained_trunk(model_fresh, ckpt_p, verify_batch=b8_dev)
                self.assertGreater(int(load_info.get("n_loaded_keys", 0)), 50)
                model_fresh.eval()
                ga = verify_gen5_truth_invariance(model_fresh, b8_dev)
                self.assertEqual(float(ga["max_abs_diff"]), 0.0)
                iid = verify_single_event_iid_invariance(model_fresh, b8_dev, atol=1e-5)
                self.assertLessEqual(float(iid["max_abs_diff"]), 1e-5)

            self.assertEqual(len(guard.violations), 0)

        print(
            f"[T4] 800k+E5-0B OK: 800k_ht_err={float(info800['ht_global_rel_err']):.2e}, "
            f"max_y4_err={float(info800['ht_max_label4_rel_err']):.2e}, Kish={float(info800['kish_neff_global']):.0f}, "
            f"E5-0B Gate-A=0.0, i.i.d.={float(iid['max_abs_diff']):.2e}, seal=0"
        )

    # ------------------------------------------------------------------
    # T5: Pre-Holdout Freeze Manifest SHA256 & SealAuditGuard Enforcement
    # ------------------------------------------------------------------

    def test_05_pre_holdout_freeze_manifest_seal_guard(self) -> None:
        """Verify freeze manifest SHA256 reproducibility, tamper rejection, and strict SealViolationError on r>=15."""
        # 1. load_phase4_shard_context MUST reject dev_holdout (r == 15) & any sealed split!
        for bad_split in ("dev_holdout", "cal_a", "cut_b", "confirm"):
            with self.assertRaises((SealViolationError, ValueError)):
                load_phase4_shard_context(bad_split)

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_ckpt = td_p / "best_phase3_e4_e.pt"
            fake_ckpt.write_bytes(b"pinpoint-gen5-stage335-frozen-weights-sha256-test")
            ck_sha = compute_file_sha256(fake_ckpt)
            self.assertEqual(len(ck_sha), 64)
            self.assertEqual(ck_sha, compute_file_sha256(fake_ckpt))

            art = {"blender": {"alpha": [0.85, 0.85, 0.85, 0.85]}, "temperature_T": 1.03}
            art_sha = {k: compute_json_sha256(v) for k, v in art.items()}
            manifest_body = {
                "stage": "stage335_phase4_pre_holdout_freeze",
                "seal_violations": 0,
                "max_r_mod20_accessed": 11,
                "dev_holdout_r15_untouched": True,
                "ready_for_human_holdout_authorization": True,
                "checkpoints": [{"tag": "e4_e_s42", "path": str(fake_ckpt), "sha256": ck_sha}],
                "locked_screen_artifacts": art,
                "locked_screen_artifact_sha256": art_sha,
            }
            manifest_body["manifest_content_sha256"] = compute_json_sha256(manifest_body)

            good_p = td_p / "phase4_pre_holdout_freeze_manifest.json"
            good_p.write_text(json.dumps(manifest_body, indent=2))
            ok = verify_freeze_manifest_integrity(good_p, check_checkpoint_files=True)
            self.assertTrue(bool(ok["passed"]))
            self.assertEqual(int(ok["n_checkpoints_verified"]), 1)
            self.assertEqual(int(ok["n_artifacts_verified"]), 2)

            # Tamper detection on artifact digest
            bad_sha = dict(manifest_body)
            bad_sha["locked_screen_artifacts"] = {**art, "temperature_T": 9.99}
            bad_sha_p = td_p / "tampered_manifest.json"
            bad_sha_p.write_text(json.dumps(bad_sha))
            with self.assertRaises(ValueError):
                verify_freeze_manifest_integrity(bad_sha_p, check_checkpoint_files=True)

            # Strict SealViolationError when max_r_mod20_accessed >= 15
            bad_r = dict(manifest_body)
            bad_r["max_r_mod20_accessed"] = 15
            bad_r_p = td_p / "bad_r15_manifest.json"
            bad_r_p.write_text(json.dumps(bad_r))
            with self.assertRaises(SealViolationError):
                verify_freeze_manifest_integrity(bad_r_p, check_checkpoint_files=False)

            # Strict SealViolationError when a forbidden sealed token appears in checkpoint path
            for bad_tok in ("dev_holdout", "Cal-A", "Cut-B", "Confirm"):
                bad_ck = dict(manifest_body)
                bad_ck["checkpoints"] = [{"tag": "bad", "path": f"/eos/fake/{bad_tok}/model.pt", "sha256": ck_sha}]
                bad_ck_p = td_p / f"bad_{bad_tok}.json"
                bad_ck_p.write_text(json.dumps(bad_ck))
                with self.assertRaises(SealViolationError):
                    verify_freeze_manifest_integrity(bad_ck_p, check_checkpoint_files=False)

        print("[T5] Freeze Manifest SHA256 & SealAuditGuard OK: roundtrip verified, tamper & r>=15/Cal-A/Cut-B/Confirm blocked")


if __name__ == "__main__":
    unittest.main(verbosity=2)
