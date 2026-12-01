"""Mandatory Pre-Launch Unit Test Gate for Pinpoint-Gen5 Stage 336 (Phase 5: 800k & 5/5 ATLAS Closure).

Implements ALL 8 mandatory Blueprint §4 tests (`T1–T8`) strictly under
`Gen5SealAuditGuard(allow_untouched_holdout=False)` (`r <= 14` ONLY; zero reads/touches of
`Dev-Holdout r == 15`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`, `v6_clean_v3`):
  1. `test_01_fused_ispline_carl_martingale_and_no_decoupling`
  2. `test_02_asymmetric_quadratic_morphing_gradient_and_closure`
  3. `test_03_whitened_discovery_convergence_and_asimov`
  4. `test_04_hermans_sbc_safe_boundary_and_wilks_smoke`
  5. `test_05_swa_trajectory_averaging_preserves_gate_a_and_iid`
  6. `test_06_e5_zeromha_moe_zero_attention_and_4regime_routing`
  7. `test_07_e5_attnreg_twin_birksdr_bounds_and_eval_clean`
  8. `test_08_phase5_seal_guard_and_zero_phase4_mutation`
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Any
import unittest

import numpy as np
import torch
from torch import nn
import yaml

from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    labels_to_process_index,
)
from analysis.flavour.gen5.phase2.common_phase2 import QKNormMultiheadAttention
from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import _split_state_dicts
from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import compute_json_sha256
from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
    compute_pinpoint_2t_hllhc_weights,
)
from analysis.flavour.gen5.phase5.models_phase5 import (
    E5AttnRegTwinNet,
    E5ZeroMHAMoENet,
    LastKEpochSWAHelper,
    build_phase5_model,
    reload_phase5_checkpoint_model,
)
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import (
    AsymmetricQuadraticMorphingRegressor,
    Bag5ResMLPCARLCalibrator,
    FusedRegimeISplineCARLCalibrator,
    WhitenedQuadraticNSBIEngine,
    _compute_dynamic_safe_mu_min,
    _evaluate_phase5_gate3_quadratic,
    _get_phys_precond_scale,
    _load_any_phase_checkpoint_model,
    _simplex_grid,
    _whitened_fit_fixed_mu,
    align_phase5_quadratic_tangents_to_nsbi_base7,
    apply_bagged_resmlp_carl,
    apply_fused_regime_ispline_carl,
    evaluate_phase5_full_nsbi_closure,
    fit_asymmetric_quadratic_morphing,
    fit_bagged_resmlp_carl,
    fit_fused_regime_ispline_carl,
    fit_regime_simplex_blender_phase5,
    run_phase5_hermans_sbc,
    run_phase5_wilks_null_toys,
    whitened_discovery_test,
)
from analysis.flavour.gen5.phase5.train_phase5_800k import run_phase5_training
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from tests.test_gen5_phase3_scaling import _get_real_64_front30_batch, _slice_batch, _to_device


REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_phase5_split(
    rng: np.random.Generator,
    n: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[dict[str, np.ndarray]], np.ndarray]:
    """Build clean synthetic pure-observable multi-regime data matching Phase 5 schemas."""
    y4 = rng.choice(4, size=n, p=[0.13, 0.56, 0.10, 0.21]).astype(np.int64)
    hc = ((y4 < 2) & (rng.random(n) < 0.14)).astype(bool)
    reg = rng.choice(4, size=n, p=[0.12, 0.04, 0.64, 0.20]).astype(np.int64)
    is_sig = (y4 == 2).astype(np.float64)
    is_si = (reg <= 1).astype(np.float64)

    x_lat = rng.normal(0.0, 1.0, size=(n, 6))
    x_lat[:, 0] += (1.35 + 0.40 * is_si) * is_sig
    x_lat[:, 1] += 0.75 * is_sig - 0.50 * hc.astype(np.float64)

    o_route = np.zeros((n, 8), dtype=np.float32)
    for i in range(n):
        o_route[i, int(reg[i])] = 1.0
    o_route[:, 4] = np.clip(0.5 + 0.2 * x_lat[:, 4], 0.0, 1.0)
    scint_pe = np.exp(np.clip(5.0 + 0.7 * x_lat[:, 2] + 0.45 * is_sig, 1.5, 9.5)).astype(np.float32)
    scint_front_pe = (scint_pe * np.clip(0.35 + 0.15 * x_lat[:, 3] + 0.15 * is_sig, 0.05, 0.95)).astype(np.float32)
    pi0_em = np.clip(scint_front_pe / np.maximum(scint_pe, 1.0), 0.0, 1.0).astype(np.float32)
    os_dimu = ((y4 == 1) & hc & (reg == 3) & (rng.random(n) < 0.35)).astype(np.int64)

    def _seed_preds(noise: float, bias: float = 0.0) -> dict[str, np.ndarray]:
        s_np = (1.25 * x_lat[:, 0] + 0.55 * x_lat[:, 1] + bias + rng.normal(0.0, noise, size=n)).astype(np.float32)
        p5 = np.stack(
            [1.05 * x_lat[:, 0] + 0.20 * x_lat[:, 1] - 0.12 * k + rng.normal(0.0, noise + 0.12, size=n) for k in range(5)],
            axis=1,
        ).astype(np.float32)
        lg4 = np.stack(
            [
                -0.3 * x_lat[:, 0] + rng.normal(0.0, 0.35, size=n),
                0.4 - 0.4 * x_lat[:, 0] + rng.normal(0.0, 0.35, size=n),
                s_np,
                -0.2 * x_lat[:, 0] + rng.normal(0.0, 0.35, size=n),
            ],
            axis=1,
        )
        ex = np.exp(lg4 - lg4.max(axis=1, keepdims=True))
        p4 = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
        s_tau = (s_np + rng.normal(0.0, 0.25, size=n)).astype(np.float32)
        return {
            "s_np": s_np,
            "s_tau": s_tau,
            "proc5_logits": p5,
            "probs4": p4,
            "v_pv_mm": rng.normal(0.0, 0.8, size=(n, 3)).astype(np.float32),
            "scale_pv_mm": np.ones((n, 3), dtype=np.float32),
        }

    seeds = [_seed_preds(0.16, 0.03 * i) for i in range(3)]
    meta = {
        "label_4": y4,
        "has_charm": hc,
        "charm_flag": hc.astype(np.int64),
        "regime_obs_id": reg,
        "ht_weight": np.ones(n, dtype=np.float32),
        "o_route": o_route,
        "scint_pe_sum": scint_pe,
        "scint_front_pe_sum": scint_front_pe,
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
    # Canonical 24d smooth observable feature layout matching systematics_stress_audit
    p0 = seeds[0]
    feats24 = np.concatenate(
        [
            p0["s_np"][:, None],
            p0["s_tau"][:, None],
            p0["probs4"],
            p0["proc5_logits"],
            o_route,
            (np.log1p(scint_pe) / 12.0)[:, None],
            (np.log1p(scint_front_pe) / 12.0)[:, None],
            pi0_em[:, None],
            os_dimu.astype(np.float32)[:, None],
            (np.log1p(meta["lead_inbore_p_gev"]) / 6.0)[:, None],
        ],
        axis=1,
    ).astype(np.float64)
    return meta, seeds[0], seeds, feats24


class TestGen5Phase5ClosureAndModels(unittest.TestCase):
    """All 8 mandatory Blueprint §4 Stage 336 (Phase 5) unit tests."""

    # ------------------------------------------------------------------
    # T1: FusedRegimeISplineCARLCalibrator martingale & zero decoupling
    # ------------------------------------------------------------------

    def test_01_fused_ispline_carl_martingale_and_no_decoupling(self) -> None:
        """Verify |E_bkg[exp(g_k)] - 1| < 1e-9 at g_max_cap=7.5, Gate-A==0/i.i.d.<=1e-6, and zero cap decoupling."""
        rng = np.random.default_rng(33601)
        sc_meta, sc_p, sc_seeds, x_sc = _make_synthetic_phase5_split(rng, 8_000)
        va_meta, va_p, va_seeds, x_va = _make_synthetic_phase5_split(rng, 6_000)

        obs_sc = {
            "s_np": sc_p["s_np"].astype(np.float64),
            "log1p_scint_pe": np.log1p(sc_meta["scint_pe_sum"].astype(np.float64)),
            "pi0_em_frac": sc_meta["pi0_em_frac"].astype(np.float64),
        }
        obs_va = {
            "s_np": va_p["s_np"].astype(np.float64),
            "log1p_scint_pe": np.log1p(va_meta["scint_pe_sum"].astype(np.float64)),
            "pi0_em_frac": va_meta["pi0_em_frac"].astype(np.float64),
        }

        cal = fit_fused_regime_ispline_carl(
            sc_p["proc5_logits"],
            sc_p["s_np"],
            sc_meta["regime_obs_id"],
            sc_meta["label_4"],
            has_charm_screen=sc_meta["has_charm"],
            weights_screen=sc_meta["ht_weight"],
            obs_screen=obs_sc,
            g_max_cap=7.5,
        )
        self.assertEqual(cal.g_max_cap, 7.5)

        g_sc = apply_fused_regime_ispline_carl(
            sc_p["proc5_logits"], sc_p["s_np"], sc_meta["regime_obs_id"], cal, obs=obs_sc
        )
        proc_sc = labels_to_process_index(sc_meta["label_4"], sc_meta["has_charm"])
        max_mart_err = 0.0
        for k in range(5):
            pk = cal.params[k]
            self.assertIsNotNone(pk)
            assert pk is not None
            self.assertGreaterEqual(pk.alpha_si, 0.05)
            self.assertGreaterEqual(pk.beta_si, 0.0)
            self.assertGreaterEqual(pk.alpha_nonsi, 0.05)
            self.assertGreaterEqual(pk.beta_nonsi, 0.0)
            self.assertLessEqual(pk.g_max, 7.5 + 1e-9)
            self.assertEqual(len(pk.obs_tilt_coef), 18, f"Expected 18-basis tail-dense Obs-Tilt, got {len(pk.obs_tilt_coef)}")
            mk = proc_sc == k
            e_exp = float(np.mean(np.exp(g_sc[mk, k])))
            err_k = abs(e_exp - 1.0)
            max_mart_err = max(max_mart_err, err_k)
            self.assertLess(err_k, 1e-9, f"Process {k} martingale err {err_k:.2e} >= 1e-9")

        # Pure-observable single-event i.i.d. invariance (<= 1e-6) & bitwise JSON roundtrip
        g_va_batch = apply_fused_regime_ispline_carl(
            va_p["proc5_logits"][:16],
            va_p["s_np"][:16],
            va_meta["regime_obs_id"][:16],
            cal,
            obs={k: v[:16] for k, v in obs_va.items()},
        )
        max_iid_err = 0.0
        for i in range(16):
            g_one = apply_fused_regime_ispline_carl(
                va_p["proc5_logits"][i : i + 1],
                va_p["s_np"][i : i + 1],
                va_meta["regime_obs_id"][i : i + 1],
                cal,
                obs={k: v[i : i + 1] for k, v in obs_va.items()},
            )
            max_iid_err = max(max_iid_err, float(np.max(np.abs(g_one[0] - g_va_batch[i]))))
        self.assertLessEqual(max_iid_err, 1e-6)

        cal_rt = FusedRegimeISplineCARLCalibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
        g_va_rt = apply_fused_regime_ispline_carl(
            va_p["proc5_logits"][:16],
            va_p["s_np"][:16],
            va_meta["regime_obs_id"][:16],
            cal_rt,
            obs={k: v[:16] for k, v in obs_va.items()},
        )
        self.assertEqual(float(np.max(np.abs(g_va_rt - g_va_batch))), 0.0)

        # Verify ZERO cap decoupling: identical `g_cal_va` enters Gate 1, Gate 2, and WhitenedQuadraticNSBIEngine
        morph_zero = fit_asymmetric_quadratic_morphing(
            x_sc, sc_meta["label_4"], has_charm_screen=sc_meta["has_charm"]
        )
        res = evaluate_phase5_full_nsbi_closure(
            screen_preds=sc_p,
            screen_meta=sc_meta,
            val_preds=va_p,
            val_meta=va_meta,
            seed_screen_preds_list=sc_seeds[:2],
            seed_val_preds_list=va_seeds[:2],
            morph_reg=morph_zero,
            features_val_morph=x_va,
            gate3_shifted_realizations={},
            syst_cfg=NSBISystematicsConfig(),
            n_wilks_toys=0,
            n_hermans_draws=0,
            workers=1,
            seed=33601,
            g_max_cap=7.5,
        )
        cal_used = FusedRegimeISplineCARLCalibrator.from_dict(res["calibrator"])
        g_va_expected = apply_fused_regime_ispline_carl(
            va_p["proc5_logits"], va_p["s_np"], va_meta["regime_obs_id"], cal_used, obs=obs_va
        )
        expected_hash = compute_json_sha256(
            {
                "shape": list(g_va_expected.shape),
                "mean": np.mean(g_va_expected, axis=0).tolist(),
                "std": np.std(g_va_expected, axis=0).tolist(),
            }
        )
        self.assertEqual(res["unified_g_cal_hash"], expected_hash)
        self.assertTrue(bool(res["dual_z0"]["dev_val_mc_yield"]["converged"]))
        self.assertTrue(bool(res["dual_z0"]["physical_2t_hllhc_mc8588_exact"]["converged"]))

        # Regression lock (#408 Bug 1): 4-family _simplex_grid(4) & RegimeSimplexBlenderPhase5
        g4 = _simplex_grid(4)
        self.assertEqual(len(g4), 286, f"Expected 286 vertices for K=4 (step=0.10), got {len(g4)}")
        g4_arr = np.stack(g4, axis=0)
        self.assertGreaterEqual(float(g4_arr.min()), -1e-12)
        self.assertTrue(np.allclose(g4_arr.sum(axis=1), 1.0, atol=1e-12))
        bl4 = fit_regime_simplex_blender_phase5(
            ("E4-G", "E5-ZeroMHA", "E5-AttnReg", "E5-0B"),
            ([sc_seeds[0]], [sc_seeds[1]], [sc_seeds[2]], [sc_p]),
            sc_meta,
        )
        out4 = bl4.blend_families(([va_seeds[0]], [va_seeds[1]], [va_seeds[2]], [va_p]), va_meta["regime_obs_id"])
        self.assertEqual(out4["proc5_logits"].shape, va_p["proc5_logits"].shape)

        print(
            f"[P5-T1] FusedRegimeISpline OK: max_mart_err={max_mart_err:.2e} (<1e-9), "
            f"iid={max_iid_err:.2e}, unified_hash_exact=True, g_max_cap=7.5, simplex4=286"
        )

    # ------------------------------------------------------------------
    # T2: AsymmetricQuadraticMorphing gradient check & Gate 3 closure
    # ------------------------------------------------------------------

    def test_02_asymmetric_quadratic_morphing_gradient_and_closure(self) -> None:
        """Verify exact FD gradient (<1e-6) on WhitenedQuadraticNSBIEngine, brentq (<1e-9), and Gate 3 < 1.30."""
        rng = np.random.default_rng(33602)
        n_sc, n_va = 10_000, 6_000
        sc_meta, sc_p, _, x_sc = _make_synthetic_phase5_split(rng, n_sc)
        va_meta, va_p, _, x_va = _make_synthetic_phase5_split(rng, n_va)

        # 1. Exact numerical finite-difference check on WhitenedQuadraticNSBIEngine with active t1 & t2
        n_eng = 600
        y_e = va_meta["label_4"][:n_eng]
        hc_e = va_meta["has_charm"][:n_eng]
        ch_e = np.where(va_meta["regime_obs_id"][:n_eng] == 0, 0, np.where(va_meta["regime_obs_id"][:n_eng] == 3, 2, 1))
        g_e = np.clip(va_p["proc5_logits"][:n_eng].astype(np.float64), -3.0, 3.0)
        tb1 = rng.normal(0.0, 0.15, size=(n_eng, 5, 7))
        tb2 = rng.normal(0.0, 0.12, size=(n_eng, 5, 7))
        ts1 = rng.normal(0.0, 0.15, size=(n_eng, 7))
        ts2 = rng.normal(0.0, 0.12, size=(n_eng, 7))
        eng = WhitenedQuadraticNSBIEngine(
            g_e,
            ch_e,
            y_e,
            has_charm=hc_e,
            event_weights=np.ones(n_eng, dtype=np.float64),
            tangents_bkg=tb1,
            tangents_sig=ts1,
            tangents_bkg_quad=tb2,
            tangents_sig_quad=ts2,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True),
        )
        mu_pt = 1.25
        nuis_pt = np.concatenate(
            [
                rng.normal(0.0, 0.25, size=eng.n_phys_nuis),
                np.ones(eng.n_bb_nuis, dtype=np.float64) + rng.normal(0.0, 0.03, size=eng.n_bb_nuis),
            ]
        )
        _, g_mu_an, g_nuis_an = eng.nll_and_grad(mu_pt, nuis_pt)
        eps = 1e-6
        f_p, _, _ = eng.nll_and_grad(mu_pt + eps, nuis_pt)
        f_m, _, _ = eng.nll_and_grad(mu_pt - eps, nuis_pt)
        fd_mu = (f_p - f_m) / (2.0 * eps)
        err_mu = abs(g_mu_an - fd_mu) / max(1.0, abs(fd_mu))
        self.assertLess(err_mu, 1e-6, f"g_mu FD mismatch: an={g_mu_an}, fd={fd_mu}")

        max_nuis_fd_err = 0.0
        for j in range(eng.n_total_nuis):
            np_j = nuis_pt.copy()
            nm_j = nuis_pt.copy()
            np_j[j] += eps
            nm_j[j] -= eps
            fp_j, _, _ = eng.nll_and_grad(mu_pt, np_j)
            fm_j, _, _ = eng.nll_and_grad(mu_pt, nm_j)
            fd_j = (fp_j - fm_j) / (2.0 * eps)
            rel_j = abs(g_nuis_an[j] - fd_j) / max(1.0, abs(fd_j))
            max_nuis_fd_err = max(max_nuis_fd_err, rel_j)
        self.assertLess(max_nuis_fd_err, 1e-6, f"Quadratic NSBI gradient FD err={max_nuis_fd_err:.2e} >= 1e-6")

        # 1b. Explicit ATLAS §4.2 C^1 Huber piecewise quadratic-linear FD gradient check at |theta| = 1.5 (+1.5 & -1.5, per #387)
        max_huber15_fd_err = 0.0
        for sign_h in (+1.0, -1.0):
            nuis_h = np.concatenate(
                [
                    np.full(eng.n_phys_nuis, sign_h * 1.5, dtype=np.float64),
                    np.ones(eng.n_bb_nuis, dtype=np.float64),
                ]
            )
            _, g_mu_h, g_nuis_h = eng.nll_and_grad(mu_pt, nuis_h)
            fp_m, _, _ = eng.nll_and_grad(mu_pt + eps, nuis_h)
            fm_m, _, _ = eng.nll_and_grad(mu_pt - eps, nuis_h)
            fd_mh = (fp_m - fm_m) / (2.0 * eps)
            max_huber15_fd_err = max(max_huber15_fd_err, abs(g_mu_h - fd_mh) / max(1.0, abs(fd_mh)))
            for j in range(eng.n_phys_nuis):
                np_j = nuis_h.copy()
                nm_j = nuis_h.copy()
                np_j[j] += eps
                nm_j[j] -= eps
                fp_j, _, _ = eng.nll_and_grad(mu_pt, np_j)
                fm_j, _, _ = eng.nll_and_grad(mu_pt, nm_j)
                fd_j = (fp_j - fm_j) / (2.0 * eps)
                rel_j = abs(g_nuis_h[j] - fd_j) / max(1.0, abs(fd_j))
                max_huber15_fd_err = max(max_huber15_fd_err, rel_j)
        self.assertLess(
            max_huber15_fd_err,
            1e-6,
            f"C^1 Huber |theta|=1.5 gradient FD err={max_huber15_fd_err:.2e} >= 1e-6",
        )

        # 2. Synthetic asymmetric non-linear escale_birks (+5% vs -6.5% + mild Birks, consistent across derived cols)
        def _asym_escale_shift(x_in: np.ndarray, sign: float) -> np.ndarray:
            xo = x_in.copy()
            pe_log = xo[:, 19] * 12.0
            fpe_log = xo[:, 20] * 12.0
            pe_c = (pe_log - np.mean(pe_log)) / max(np.std(pe_log), 1e-4)
            if sign > 0:
                dlog = 0.048 - 0.010 * np.tanh(pe_c)
                ds = 0.04 + 0.015 * np.tanh(xo[:, 0])
            else:
                dlog = -0.062 - 0.014 * np.tanh(pe_c)
                ds = -0.055 + 0.020 * np.tanh(xo[:, 0])
            xo[:, 19] = (pe_log + dlog) / 12.0
            xo[:, 20] = (fpe_log + dlog) / 12.0
            xo[:, 0] = xo[:, 0] + ds
            xo[:, 1] = xo[:, 1] + ds
            return xo

        def _pix_dark_shift(x_in: np.ndarray) -> np.ndarray:
            xo = x_in.copy()
            pi0_new = np.clip(xo[:, 21] + 0.022, 0.02, 0.98)
            pe_tot = np.expm1(xo[:, 19] * 12.0)
            xo[:, 21] = pi0_new
            xo[:, 20] = np.log1p(np.maximum(pe_tot * pi0_new, 0.0)) / 12.0
            return xo

        xp_es_sc = _asym_escale_shift(x_sc, +1.0)
        xm_es_sc = _asym_escale_shift(x_sc, -1.0)
        xp_px_sc = _pix_dark_shift(x_sc)

        # Quadratic inverted-U bow in log1p_scint_pe (flux_nc_tail) + charm + tau_pol
        def _quad_reweights(x_in: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
            pe_z = (x_in[:, 19] - np.mean(x_in[:, 19])) / max(np.std(x_in[:, 19]), 1e-4)
            s_z = (x_in[:, 0] - np.mean(x_in[:, 0])) / max(np.std(x_in[:, 0]), 1e-4)
            w_fn_p = np.exp(np.clip(0.18 * pe_z - 0.14 * (pe_z ** 2 - 1.0), -1.8, 1.8))
            w_fn_m = np.exp(np.clip(-0.18 * pe_z + 0.10 * (pe_z ** 2 - 1.0), -1.8, 1.8))
            w_ch_p = np.exp(np.clip(0.22 * s_z, -1.8, 1.8))
            w_ch_m = np.exp(np.clip(-0.22 * s_z, -1.8, 1.8))
            w_tp_p = np.exp(np.clip(0.25 * s_z - 0.08 * (s_z ** 2 - 1.0), -1.8, 1.8))
            w_tp_m = np.exp(np.clip(-0.25 * s_z - 0.05 * (s_z ** 2 - 1.0), -1.8, 1.8))
            return {
                "w184_charm_frag": (w_ch_p / w_ch_p.mean(), w_ch_m / w_ch_m.mean()),
                "tau_pol_va": (w_tp_p / w_tp_p.mean(), w_tp_m / w_tp_m.mean()),
                "flux_nc_tail": (w_fn_p / w_fn_p.mean(), w_fn_m / w_fn_m.mean()),
            }

        rw_sc = _quad_reweights(x_sc)
        morph = fit_asymmetric_quadratic_morphing(
            x_sc,
            sc_meta["label_4"],
            has_charm_screen=sc_meta["has_charm"],
            weights_screen=sc_meta["ht_weight"],
            reweight_targets=rw_sc,
            paired_features={
                "escale_birks": (xp_es_sc, xm_es_sc),
                "pix_dark_diff": (xp_px_sc, x_sc),
            },
            one_sided_systs=("pix_dark_diff",),
        )
        morph_rt = AsymmetricQuadraticMorphingRegressor.from_dict(json.loads(json.dumps(morph.to_dict())))

        # Verify exact brentq normalization |E_k[exp(r^\pm)] - 1| < 1e-9 on Dev-Screen
        rb_p, rb_m, rs_p, rs_m = morph_rt.predict_r_plus_minus(x_sc)
        proc_sc = labels_to_process_index(sc_meta["label_4"], sc_meta["has_charm"])
        max_norm_err = 0.0
        for s_i, sname in enumerate(morph_rt.syst_names):
            for k in range(5):
                mk = proc_sc == k
                ep = abs(float(np.mean(np.exp(rb_p[mk, k, s_i]))) - 1.0)
                max_norm_err = max(max_norm_err, ep)
                self.assertLess(ep, 1e-9, f"{sname} proc={k} r+ norm err {ep:.2e}")
                if sname not in morph_rt.one_sided_systs:
                    em = abs(float(np.mean(np.exp(rb_m[mk, k, s_i]))) - 1.0)
                    max_norm_err = max(max_norm_err, em)
                    self.assertLess(em, 1e-9, f"{sname} proc={k} r- norm err {em:.2e}")

        # Verify exact ATLAS Eq. 11 interpolation at theta = {+1, 0, -1} & one-sided d2 == 0
        d1_b, d2_b, d1_s, d2_s = morph_rt.predict_quadratic_fields(x_va[:64])
        rb_p_v, rb_m_v, _, _ = morph_rt.predict_r_plus_minus(x_va[:64])
        self.assertTrue(np.allclose(d1_b[:, :, 0] + 0.5 * d2_b[:, :, 0], rb_p_v[:, :, 0], atol=1e-12))
        self.assertTrue(np.allclose(-d1_b[:, :, 0] + 0.5 * d2_b[:, :, 0], rb_m_v[:, :, 0], atol=1e-12))
        self.assertTrue(np.allclose(d2_b[:, :, 1], 0.0, atol=1e-12))  # pix_dark_diff one-sided
        tb1_7, tb2_7, ts1_7, ts2_7 = align_phase5_quadratic_tangents_to_nsbi_base7(
            d1_b, d2_b, d1_s, d2_s, regime_obs_id=va_meta["regime_obs_id"][:64]
        )
        self.assertEqual(tb1_7.shape, (64, 5, 7))
        self.assertEqual(tb2_7.shape, (64, 5, 7))
        self.assertEqual(ts1_7.shape, (64, 7))
        self.assertEqual(ts2_7.shape, (64, 7))

        # Verify Gate 3 closure < 1.30 on asymmetric non-linear escale_birks & quadratic flux_nc_tail!
        xp_es_va = _asym_escale_shift(x_va, +1.0)
        xm_es_va = _asym_escale_shift(x_va, -1.0)
        xp_px_va = _pix_dark_shift(x_va)
        rw_va = _quad_reweights(x_va)
        obs_va = {"s_np": x_va[:, 0], "log1p_scint_pe": x_va[:, 19] * 12.0, "pi0_em_frac": x_va[:, 21]}
        bg_m = va_meta["label_4"] != 2
        sg_m = va_meta["label_4"] == 2
        w_bg = np.ones(int(np.sum(bg_m)), dtype=np.float64)
        w_sg = np.ones(int(np.sum(sg_m)), dtype=np.float64)

        reals = {
            "escale_birks": {
                "obs_plus": {"s_np": xp_es_va[bg_m, 0], "log1p_scint_pe": xp_es_va[bg_m, 19] * 12.0, "pi0_em_frac": xp_es_va[bg_m, 21]},
                "obs_minus": {"s_np": xm_es_va[bg_m, 0], "log1p_scint_pe": xm_es_va[bg_m, 19] * 12.0, "pi0_em_frac": xm_es_va[bg_m, 21]},
                "w_plus": w_bg,
                "w_minus": w_bg,
                "is_signal_only": False,
                "one_sided_positive": False,
            },
            "pix_dark_diff": {
                "obs_plus": {"s_np": xp_px_va[bg_m, 0], "log1p_scint_pe": xp_px_va[bg_m, 19] * 12.0, "pi0_em_frac": xp_px_va[bg_m, 21]},
                "obs_minus": {k: v[bg_m] for k, v in obs_va.items()},
                "w_plus": w_bg,
                "w_minus": w_bg,
                "is_signal_only": False,
                "one_sided_positive": True,
            },
            "w184_charm_frag": {
                "obs_plus": {k: v[bg_m] for k, v in obs_va.items()},
                "obs_minus": {k: v[bg_m] for k, v in obs_va.items()},
                "w_plus": rw_va["w184_charm_frag"][0][bg_m],
                "w_minus": rw_va["w184_charm_frag"][1][bg_m],
                "is_signal_only": False,
            },
            "tau_pol_va": {
                "obs_plus": {k: v[sg_m] for k, v in obs_va.items()},
                "obs_minus": {k: v[sg_m] for k, v in obs_va.items()},
                "w_plus": rw_va["tau_pol_va"][0][sg_m],
                "w_minus": rw_va["tau_pol_va"][1][sg_m],
                "is_signal_only": True,
            },
            "flux_nc_tail": {
                "obs_plus": {k: v[bg_m] for k, v in obs_va.items()},
                "obs_minus": {k: v[bg_m] for k, v in obs_va.items()},
                "w_plus": rw_va["flux_nc_tail"][0][bg_m],
                "w_minus": rw_va["flux_nc_tail"][1][bg_m],
                "is_signal_only": False,
            },
        }
        g3 = _evaluate_phase5_gate3_quadratic(morph_rt, x_va, va_meta, obs_va, reals)
        self.assertTrue(bool(g3["passed"]), f"Gate 3 failed on synthetic asymmetric/quadratic shifts: {g3['per_systematic']}")
        self.assertLess(float(g3["per_systematic"]["escale_birks"]["mean_chi2_ndof"]), 1.30)
        self.assertLess(float(g3["per_systematic"]["flux_nc_tail"]["mean_chi2_ndof"]), 1.30)
        print(
            f"[P5-T2] QuadraticMorphing OK: FD_grad_err={max(err_mu, max_nuis_fd_err):.2e}, "
            f"Huber_|th|=1.5_FD_err={max_huber15_fd_err:.2e} (<1e-6), "
            f"brentq_err={max_norm_err:.2e} (<1e-9), Gate3_mean={g3['mean_chi2_ndof']:.3f} (<1.30), "
            f"escale={g3['per_systematic']['escale_birks']['mean_chi2_ndof']:.3f}, "
            f"flux_nc={g3['per_systematic']['flux_nc_tail']['mean_chi2_ndof']:.3f}"
        )

    # ------------------------------------------------------------------
    # T3: Whitened discovery convergence & Asimov stationarity
    # ------------------------------------------------------------------

    def test_03_whitened_discovery_convergence_and_asimov(self) -> None:
        """Verify whitened_discovery_test (maxiter=400) converges, |mu_hat-1|<1e-4, grad<1e-9, matches 2t profile."""
        rng = np.random.default_rng(33603)
        va_meta, va_p, _, _ = _make_synthetic_phase5_split(rng, 4_000)
        y = va_meta["label_4"]
        hc = va_meta["has_charm"]
        ch = np.where(va_meta["regime_obs_id"] == 0, 0, np.where(va_meta["regime_obs_id"] == 3, 2, 1))
        g_cal = np.clip(va_p["proc5_logits"].astype(np.float64), -3.5, 4.5)
        w_2t = compute_pinpoint_2t_hllhc_weights(y, hc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact")
        tb1 = rng.normal(0.0, 0.08, size=(len(y), 5, 7))
        tb2 = rng.normal(0.0, 0.05, size=(len(y), 5, 7))

        eng = WhitenedQuadraticNSBIEngine(
            g_cal,
            ch,
            y,
            has_charm=hc,
            event_weights=w_2t,
            tangents_bkg=tb1,
            tangents_bkg_quad=tb2,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True),
        )
        stat = eng.asimov_stationarity_check()
        self.assertTrue(bool(stat["passed_1e9"]))
        self.assertLess(float(stat["grad_inf_norm"]), 1e-9)

        disc = whitened_discovery_test(eng, compute_mu_se=True, maxiter=400)
        self.assertTrue(bool(disc["converged"]))
        self.assertTrue(bool(disc["r0_converged"]))
        self.assertTrue(bool(disc["rf_converged"]))
        self.assertLess(abs(float(disc["mu_hat"]) - 1.0), 1e-4)
        self.assertGreater(float(disc["z0"]), 0.0)
        self.assertTrue(math.isfinite(float(disc["sigma_mu_profile"])) and float(disc["sigma_mu_profile"]) > 0.0)

        # Cross-check Asimov NLL(free) == 0.0 (exact saturated Asimov minimum at mu=1, theta=0, gamma=1)
        self.assertLess(abs(float(disc["nll_free"])), 1e-8)

        # Regression lock (#408 Bug 3): WhitenedQuadraticNSBIEngine preserves g_cal_va identically when
        # mean(ensemble_log_ratios, axis=0) != g_cal_va (zero silent multi-family overwrite!)
        ens_shifted = np.stack(
            [
                g_cal + 0.75 + rng.normal(0.0, 0.08, size=g_cal.shape),
                g_cal + 0.75 + rng.normal(0.0, 0.08, size=g_cal.shape),
                g_cal + 0.75 + rng.normal(0.0, 0.08, size=g_cal.shape),
            ],
            axis=0,
        )
        eng_ens = WhitenedQuadraticNSBIEngine(
            g_cal,
            ch,
            y,
            has_charm=hc,
            event_weights=w_2t,
            tangents_bkg=tb1,
            tangents_bkg_quad=tb2,
            ensemble_log_ratios=ens_shifted,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True),
        )
        self.assertTrue(bool(eng_ens.has_ens_nuis))
        max_rho_diff = max(
            float(np.max(np.abs(c1["rho_base"] - c2["rho_base"])))
            for c1, c2 in zip(eng.sr_channels, eng_ens.sr_channels)
        )
        self.assertLess(max_rho_diff, 1e-12, f"Bug 3 regression: rho_base overwritten by shifted ens ({max_rho_diff:.2e})")
        print(
            f"[P5-T3] WhitenedDiscovery OK: conv={disc['converged']}, mu_hat={disc['mu_hat']:.6f}, "
            f"grad={stat['grad_inf_norm']:.2e}, Z0_2t={disc['z0']:.3f}, sigma_mu={disc['sigma_mu_profile']:.3f}, "
            f"ens_rho_preserve_diff={max_rho_diff:.2e}"
        )

    # ------------------------------------------------------------------
    # T4: Hermans SBC safe boundary & Wilks smoke on 2t low-count engine
    # ------------------------------------------------------------------

    def test_04_hermans_sbc_safe_boundary_and_wilks_smoke(self) -> None:
        """Verify dynamic mu_min(d) prevents 1e-30 kink, 100% toy convergence & unbiased Hermans SBC smoke."""
        rng = np.random.default_rng(33604)
        va_meta, va_p, _, _ = _make_synthetic_phase5_split(rng, 3_000)
        y = va_meta["label_4"]
        hc = va_meta["has_charm"]
        ch = np.where(va_meta["regime_obs_id"] == 0, 0, np.where(va_meta["regime_obs_id"] == 3, 2, 1))
        cal = fit_fused_regime_ispline_carl(
            va_p["proc5_logits"], va_p["s_np"], va_meta["regime_obs_id"], y, has_charm_screen=hc, g_max_cap=6.0
        )
        g_cal = apply_fused_regime_ispline_carl(va_p["proc5_logits"], va_p["s_np"], va_meta["regime_obs_id"], cal)
        w_2t = compute_pinpoint_2t_hllhc_weights(y, hc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact")

        eng = WhitenedQuadraticNSBIEngine(
            g_cal,
            ch,
            y,
            has_charm=hc,
            event_weights=w_2t,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True),
        )

        # 1. Verify dynamic mu_min(d) keeps lam_tot strictly > 1e-30 on 20 random low-count 2t toys
        nuis_zero = np.concatenate([np.zeros(eng.n_phys_nuis), np.ones(eng.n_bb_nuis)])
        min_lam_seen = float("inf")
        for t_i in range(20):
            toy = eng.generate_toy_dataset(
                mu_true=1.0,
                theta_true=np.zeros(eng.n_phys_nuis),
                rng=np.random.default_rng(336040 + t_i),
                fluctuate_mc_templates=True,
            )
            mu_lo = _compute_dynamic_safe_mu_min(eng, toy, nuis_zero)
            self.assertLessEqual(mu_lo, 0.0)
            self.assertGreaterEqual(mu_lo, -5.0)
            for ch_spec, w_obs in zip(eng.sr_channels, toy["sr_w_obs"]):
                pos = np.flatnonzero(w_obs > 0.0)
                if pos.size == 0:
                    continue
                _, _, lam_sig, lam_bkg, _ = eng._eval_sr_channel_densities(
                    ch_spec, mu_lo, nuis_zero[: eng.n_phys_nuis], np.ones(ch_spec["n_strata"])
                )
                lam_pos = lam_sig[pos] + lam_bkg[pos]
                min_lam_seen = min(min_lam_seen, float(np.min(lam_pos)))
        self.assertGreater(min_lam_seen, 1e-25, f"Dynamic mu_min hit lam_tot kink: {min_lam_seen:.2e}")

        # 2. Regression lock (#489.3): diagonal Fisher preconditioning shrinks stiff theta_escale (col 5) & 11-pt basin scan converges
        tb1_stiff = np.zeros((len(y), 5, 7), dtype=np.float64)
        tb2_stiff = np.zeros((len(y), 5, 7), dtype=np.float64)
        tb1_stiff[:, :, 5] = rng.normal(0.0, 0.35, size=(len(y), 5))
        tb2_stiff[:, :, 5] = rng.normal(0.25, 0.25, size=(len(y), 5))
        eng_stiff = WhitenedQuadraticNSBIEngine(
            g_cal,
            ch,
            y,
            has_charm=hc,
            event_weights=w_2t,
            tangents_bkg=tb1_stiff,
            tangents_bkg_quad=tb2_stiff,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True),
        )
        pscale = _get_phys_precond_scale(eng_stiff)
        self.assertEqual(pscale.shape, (eng_stiff.n_phys_nuis,))
        self.assertTrue(np.all(np.isfinite(pscale)) and float(pscale.min()) >= 0.005 - 1e-12 and float(pscale.max()) <= 1.0 + 1e-12)
        self.assertLess(float(pscale[5]), 0.5, f"Expected stiff theta_escale precond scale < 0.5, got {pscale[5]:.4f}")
        th_true_stiff = np.zeros(eng_stiff.n_phys_nuis, dtype=np.float64)
        th_true_stiff[5] = 0.85
        toy_stiff = eng_stiff.generate_toy_dataset(
            mu_true=1.0,
            theta_true=th_true_stiff,
            rng=np.random.default_rng(336049),
            fluctuate_mc_templates=True,
        )
        # Deliberately flip theta_obs[5] to the opposite sign across theta_5 = 0 to test 11-pt global basin scan
        toy_stiff["theta_obs"] = np.asarray(toy_stiff["theta_obs"], dtype=np.float64).copy()
        toy_stiff["theta_obs"][5] = -0.80
        fit_stiff = _whitened_fit_fixed_mu(eng_stiff, 1.0, toy_stiff)
        self.assertTrue(bool(fit_stiff["converged"]), "Stiff theta_escale multi-basin fixed-mu fit failed")
        self.assertGreater(float(fit_stiff["nuis_hat"][5]), 0.0, f"Trapped in wrong theta_5<0 basin: {fit_stiff['nuis_hat'][5]:.3f}")

        # 3. Fast Wilks + Hermans SBC smoke (n=32) verifying 100% convergence & dual asymptotic/CCGV coverage
        wilks = run_phase5_wilks_null_toys(eng, n_toys=32, workers=2, seed=33604)
        self.assertEqual(int(wilks["n_toys"]), 32)
        self.assertEqual(float(wilks["converged_frac"]), 1.0, f"Wilks non-convergence: {wilks['converged_frac']}")
        self.assertTrue(0.0 <= float(wilks["q0_zero_frac"]) <= 1.0)

        herm = run_phase5_hermans_sbc(eng, n_draws=32, workers=2, seed=33604)
        self.assertEqual(int(herm["n_draws"]), 32)
        self.assertEqual(float(herm["converged_frac"]), 1.0, f"Hermans non-convergence: {herm['converged_frac']}")
        self.assertIn("ccgv_physical_boundary_coverage", herm)
        self.assertLess(float(herm["mean_abs_coverage_error"]), 0.15)
        print(
            f"[P5-T4] Wilks+Hermans OK: min_lam={min_lam_seen:.2e}, pscale5={pscale[5]:.4f}, "
            f"basin_th5={fit_stiff['nuis_hat'][5]:+.2f}, wilks_conv={wilks['converged_frac']:.3f}, "
            f"herm_conv={herm['converged_frac']:.3f}, herm_mean_err={herm['mean_abs_coverage_error']:.3f}"
        )

    # ------------------------------------------------------------------
    # T5: LastKEpochSWAHelper exact mean, Gate-A==0 & i.i.d.<=1e-6
    # ------------------------------------------------------------------

    def test_05_swa_trajectory_averaging_preserves_gate_a_and_iid(self) -> None:
        """Verify LastKEpochSWAHelper yields exact trailing-3 parameter mean, Gate-A==0, i.i.d.<=1e-6 & finite backward."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        b8 = _to_device(_slice_batch(_get_real_64_front30_batch(), 8), dev)
        model = build_phase5_model("e5_unified_swa", seed=42, cal_ckpt_path=None, use_pretrained_e1=False).to(dev)

        swa = LastKEpochSWAHelper(last_k=3)
        self.assertEqual([swa.should_record(ep, 5) for ep in range(1, 6)], [False, False, True, True, True])

        recorded_sds: list[dict[str, torch.Tensor]] = []
        g_step = torch.Generator(device=dev).manual_seed(33605)
        with torch.no_grad():
            for ep in range(1, 6):
                # Realistic zero-mean deterministic epoch weight steps (no artificial DC weight explosion)
                for p in model.parameters():
                    if p.is_floating_point():
                        p.add_(torch.randn(p.shape, generator=g_step, device=p.device, dtype=p.dtype) * 1.5e-3)
                if swa.should_record(ep, 5):
                    swa.record_epoch(model, epoch=ep)
                    recorded_sds.append({k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

        self.assertEqual(swa.recorded_epochs, [3, 4, 5])
        summary = swa.apply_average(model)
        self.assertTrue(bool(summary["swa_applied"]))
        self.assertEqual(int(summary["n_averaged"]), 3)

        # Verify exact float64 manual parameter mean match
        max_param_err = 0.0
        cur_sd = model.state_dict()
        for k, v in cur_sd.items():
            if v.is_floating_point():
                ref = (
                    recorded_sds[0][k].double() + recorded_sds[1][k].double() + recorded_sds[2][k].double()
                ) / 3.0
                err = float((v.detach().cpu().double() - ref).abs().max().item())
                max_param_err = max(max_param_err, err)
        self.assertLess(max_param_err, 1e-6)

        model.eval()
        ga = verify_gen5_truth_invariance(model, b8, atol=0.0)
        self.assertEqual(float(ga["max_abs_diff"]), 0.0)
        iid = verify_single_event_iid_invariance(model, b8, atol=1e-6)
        self.assertLessEqual(float(iid["max_abs_diff"]), 1e-6)

        model.train()
        out = model(b8)
        loss = out["logits7"].sum() + out["v_pv_mm"].sum()
        loss.backward()
        grad_norms = [float(p.grad.abs().max().item()) for p in model.parameters() if p.grad is not None]
        self.assertTrue(len(grad_norms) > 0 and all(math.isfinite(g) for g in grad_norms))
        print(
            f"[P5-T5] SWA OK: epochs={summary['epochs']}, max_param_err={max_param_err:.2e}, "
            f"Gate-A=0.0, i.i.d.={float(iid['max_abs_diff']):.2e}"
        )

    # ------------------------------------------------------------------
    # T6: E5ZeroMHAMoENet zero attention & 4-regime active routing
    # ------------------------------------------------------------------

    def test_06_e5_zeromha_moe_zero_attention_and_4regime_routing(self) -> None:
        """Verify E5ZeroMHAMoENet has 0 attention modules, active grads across all 4 regimes, Gate-A==0 & i.i.d.<=1e-6."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = build_phase5_model("e5_zeromha_moe_swa", seed=42, cal_ckpt_path=None, use_pretrained_e1=False).to(dev)
        self.assertIsInstance(model, E5ZeroMHAMoENet)

        # Strictly ZERO attention modules anywhere
        attn_mods = [
            nm
            for nm, sub in model.named_modules()
            if isinstance(sub, (nn.MultiheadAttention, QKNormMultiheadAttention))
        ]
        self.assertEqual(len(attn_mods), 0, f"Found forbidden attention modules: {attn_mods}")

        # Construct 8-event batch spanning ALL 4 regimes (reg 0,1,2,3 -> 2 events each)
        b8 = _to_device(_slice_batch(_get_real_64_front30_batch(), 8), dev)
        b8_4reg = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in b8.items()}
        reg_ids = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.long, device=dev)
        b8_4reg["regime_obs_id"] = reg_ids
        o_r = b8_4reg["o_route"].clone()
        o_r[:, :4] = 0.0
        for i in range(8):
            o_r[i, int(reg_ids[i].item())] = 1.0
        b8_4reg["o_route"] = o_r

        model.train()
        model.zero_grad(set_to_none=True)
        out = model(b8_4reg)
        aux = model.compute_aux_losses(out, b8_4reg)
        loss = out["logits7"].sum() + out["v_pv_mm"].sum() + sum(aux.values())
        loss.backward()

        for exp_name in ("expert_e1_front30", "expert_e2_interm", "expert_e3_scint", "expert_e4_inbore", "top2_router"):
            mod = getattr(model, exp_name)
            g_max = max(float(p.grad.abs().max().item()) for p in mod.parameters() if p.grad is not None)
            self.assertTrue(math.isfinite(g_max) and g_max > 0.0, f"Inactive/non-finite grad in {exp_name}: {g_max}")

        model.eval()
        ga = verify_gen5_truth_invariance(model, b8, atol=0.0)
        self.assertEqual(float(ga["max_abs_diff"]), 0.0)
        iid = verify_single_event_iid_invariance(model, b8, atol=1e-6)
        self.assertLessEqual(float(iid["max_abs_diff"]), 1e-6)
        print(
            f"[P5-T6] E5ZeroMHAMoENet OK: n_attn=0, 4/4 MoE experts active grads, "
            f"Gate-A=0.0, i.i.d.={float(iid['max_abs_diff']):.2e}"
        )

    # ------------------------------------------------------------------
    # T7: E5AttnRegTwinNet bounded QKNorm logits & train-only BirksDR
    # ------------------------------------------------------------------

    def test_07_e5_attnreg_twin_birksdr_bounds_and_eval_clean(self) -> None:
        """Verify |attn_logit| <= 15.0, online BirksDR fires ONLY in train(), Gate-A==0 & i.i.d.<=1e-6 at eval."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        b8 = _to_device(_slice_batch(_get_real_64_front30_batch(), 8), dev)
        scint_before = b8["scint_pe_grid"].clone()

        model = build_phase5_model(
            "e5_attnreg_birksdr_swa",
            seed=42,
            cal_ckpt_path=None,
            use_pretrained_e1=False,
            birks_dr_prob=1.0,
        ).to(dev)
        self.assertIsInstance(model, E5AttnRegTwinNet)

        # 1. Train mode: DR fires, caller batch NOT mutated, |attn_logit| <= 15.0, finite backward
        model.train()
        model.zero_grad(set_to_none=True)
        out_tr = model(b8)
        self.assertTrue(bool(model.last_dr_applied))
        self.assertEqual(int(model.dr_fire_count), 1)
        self.assertEqual(float((b8["scint_pe_grid"] - scint_before).abs().max().item()), 0.0)
        max_logit_tr = float(model.max_abs_attn_logit())
        self.assertGreater(max_logit_tr, 0.0)
        self.assertLessEqual(max_logit_tr, 15.0 + 1e-6)
        loss_tr = out_tr["logits7"].sum() + out_tr["v_pv_mm"].sum()
        loss_tr.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None))

        # 2. Eval mode: DR strictly disabled (0 fires!), |attn_logit| <= 15.0, Gate-A == 0.0, i.i.d. <= 1e-6
        model.eval()
        model.dr_fire_count = 0
        with torch.no_grad():
            out_ev = model(b8)
        self.assertFalse(bool(model.last_dr_applied))
        self.assertEqual(int(model.dr_fire_count), 0)
        max_logit_ev = float(model.max_abs_attn_logit())
        self.assertLessEqual(max_logit_ev, 15.0 + 1e-6)

        ga = verify_gen5_truth_invariance(model, b8, atol=0.0)
        self.assertEqual(float(ga["max_abs_diff"]), 0.0)
        iid = verify_single_event_iid_invariance(model, b8, atol=1e-6)
        self.assertLessEqual(float(iid["max_abs_diff"]), 1e-6)

        # 3. Verify reload_phase5_checkpoint_model & _load_any_phase_checkpoint_model strict=True roundtrip
        #    (Regression lock #408 Bug 2: explicitly test d_cal=256 cal_ckpt_path="auto" Phase 5 checkpoint!)
        model_256 = build_phase5_model(
            "e5_attnreg_birksdr_swa",
            seed=42,
            cal_ckpt_path="auto",
            use_pretrained_e1=True,
            birks_dr_prob=0.25,
        ).to(dev).eval()
        with torch.no_grad():
            out_256 = model_256(b8)
        with tempfile.TemporaryDirectory() as td:
            ck_p = Path(td) / "e5_attnreg_dcal256_smoke.pt"
            bb_sd, tail_sd = _split_state_dicts(model_256)
            torch.save(
                {
                    "model_kind": "e5_attnreg_birksdr_swa",
                    "seed": 42,
                    "enable_stream_b": True,
                    "backbone_state_dict": bb_sd,
                    "stratum_tail_head_state_dict": tail_sd,
                },
                ck_p,
            )
            reloaded, _ = _load_any_phase_checkpoint_model(ck_p, dev)
            self.assertEqual(float(getattr(reloaded, "birks_dr_prob", 0.0)), 0.0)
            sd_ref = model_256.state_dict()
            sd_rl = reloaded.state_dict()
            self.assertEqual(set(sd_ref.keys()), set(sd_rl.keys()))
            for k_sd in sd_ref:
                self.assertEqual(
                    float((sd_ref[k_sd].float() - sd_rl[k_sd].float()).abs().max().item()),
                    0.0,
                    f"State dict mismatch on {k_sd}",
                )
            with torch.no_grad():
                out_rl = reloaded(b8)
            self.assertLessEqual(float((out_rl["logits7"] - out_256["logits7"]).abs().max().item()), 1e-4)
            reloaded_direct, _ = reload_phase5_checkpoint_model(ck_p, dev)
            with torch.no_grad():
                out_rd = reloaded_direct(b8)
            self.assertLessEqual(float((out_rd["logits7"] - out_256["logits7"]).abs().max().item()), 1e-4)

        print(
            f"[P5-T7] E5AttnRegTwin OK: max_attn_logit={max(max_logit_tr, max_logit_ev):.2f} (<=15.0), "
            f"DR_train=1 / DR_eval=0, Gate-A=0.0, i.i.d.={float(iid['max_abs_diff']):.2e}, dcal256_reload=OK"
        )

    # ------------------------------------------------------------------
    # T8: Phase 5 SealAuditGuard & Zero Mutation of Frozen Phase 4 Files
    # ------------------------------------------------------------------

    def test_08_phase5_seal_guard_and_zero_phase4_mutation(self) -> None:
        """Verify r==15 dev_holdout & sealed splits raise SealViolationError and frozen Stage 331-335 files are untouched."""
        # 1. Forbidden sealed/holdout paths & splits strictly blocked
        for bad_path in (
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_csr.npz",
            "/eos/fake/Cal-A/model.pt",
            "/eos/fake/Cut-B/model.pt",
            "/eos/fake/Confirm/model.pt",
        ):
            with self.assertRaises(SealViolationError):
                assert_unsealed_mc8588_path(bad_path, allow_untouched_holdout=False)

        with tempfile.TemporaryDirectory() as td:
            for bad_split in ("dev_holdout", "cal_a", "cut_b", "confirm"):
                bad_args = argparse.Namespace(
                    family="e5_unified_swa",
                    split=bad_split,
                    seed=42,
                    out_dir=td,
                    ckpt_dir=td,
                    cpu=True,
                )
                with self.assertRaises(SealViolationError):
                    run_phase5_training(bad_args)

        # 2. Verify YAML contract enforces allow_untouched_holdout == False
        yaml_p = REPO_ROOT / "roadmap" / "gen5" / "phase5_800k_full_closure.yaml"
        self.assertTrue(yaml_p.is_file(), f"Missing {yaml_p}")
        cfg_y = yaml.safe_load(yaml_p.read_text())
        self.assertIsInstance(cfg_y, dict)
        # Recursively check no allow_untouched_holdout=True exists
        raw_txt = yaml_p.read_text()
        self.assertNotIn("allow_untouched_holdout: true", raw_txt.lower())

        # 3. Verify ZERO diff against Stage 335 commit 2d92722 on frozen Stage 331-335 modules!
        proc = subprocess.run(
            [
                "git",
                "diff",
                "--name-only",
                "2d92722",
                "--",
                "src/analysis/flavour/gen5/phase4",
                "src/analysis/flavour/gen5/phase3",
                "src/analysis/flavour/gen5/nsbi_atlas.py",
                "src/analysis/flavour/gen5/seal_and_splits.py",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        mutated = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
        self.assertEqual(mutated, [], f"Frozen Stage 331-335 files mutated: {mutated}")
        print("[P5-T8] SealAuditGuard & Zero Phase 4 Mutation OK: r==15/sealed blocked, git diff 2d92722 empty")

    # ------------------------------------------------------------------
    # T9: Bag5ResMLPCARLCalibrator exact martingale, i.i.d. & roundtrip
    # ------------------------------------------------------------------

    def test_09_bag5_resmlp_carl_martingale_iid_and_roundtrip(self) -> None:
        """Verify Bag5ResMLPCARLCalibrator exact brentq (<1e-10), i.i.d. (<1e-12), JSON roundtrip (0.0) & unified hash."""
        rng = np.random.default_rng(33609)
        sc_meta, sc_p, sc_seeds, x_sc = _make_synthetic_phase5_split(rng, 4_000)
        va_meta, va_p, va_seeds, x_va = _make_synthetic_phase5_split(rng, 3_000)

        obs_sc = {
            "s_np": sc_p["s_np"].astype(np.float64),
            "log1p_scint_pe": np.log1p(sc_meta["scint_pe_sum"].astype(np.float64)),
            "pi0_em_frac": sc_meta["pi0_em_frac"].astype(np.float64),
        }
        obs_va = {
            "s_np": va_p["s_np"].astype(np.float64),
            "log1p_scint_pe": np.log1p(va_meta["scint_pe_sum"].astype(np.float64)),
            "pi0_em_frac": va_meta["pi0_em_frac"].astype(np.float64),
        }

        cal = fit_bagged_resmlp_carl(
            sc_p,
            obs_sc,
            sc_meta["regime_obs_id"],
            sc_meta["label_4"],
            has_charm_screen=sc_meta["has_charm"],
            weights_screen=sc_meta["ht_weight"],
            n_folds=5,
            epochs=25,
            eval_every=5,
            g_max_cap=6.25,
            seed=336,
            device="cpu",
        )
        self.assertEqual(cal.g_max_cap, 6.25)
        self.assertEqual(len(cal.x_mean), 19)
        self.assertEqual(len(cal.x_std), 19)

        # 1. Exact brentq martingale closure < 1e-10 on calibration split & bounded OOF post_scale (#482.2)
        g_sc = apply_bagged_resmlp_carl(sc_p, obs_sc, sc_meta["regime_obs_id"], cal)
        proc_sc = labels_to_process_index(sc_meta["label_4"], sc_meta["has_charm"])
        max_mart_err = 0.0
        post_scales: list[float] = []
        for k in range(5):
            pk = cal.params[k]
            self.assertIsNotNone(pk)
            assert pk is not None
            self.assertEqual(len(pk.folds), 5)
            self.assertLessEqual(pk.g_max, 6.25 + 1e-9)
            self.assertTrue(0.85 <= float(pk.post_scale) <= 1.20, f"OOF post_scale out of [0.85, 1.20]: {pk.post_scale}")
            post_scales.append(float(pk.post_scale))
            mk = proc_sc == k
            err_k = abs(float(np.mean(np.exp(g_sc[mk, k]))) - 1.0)
            max_mart_err = max(max_mart_err, err_k)
            self.assertLess(err_k, 1e-10, f"Bag5ResMLP proc={k} martingale err {err_k:.2e} >= 1e-10")

        # 2. Pure-NumPy single-event i.i.d. row-invariance (< 1e-12)
        p_sub = {k: v[:16] for k, v in va_p.items()}
        o_sub = {k: v[:16] for k, v in obs_va.items()}
        r_sub = va_meta["regime_obs_id"][:16]
        g_batch = apply_bagged_resmlp_carl(p_sub, o_sub, r_sub, cal)
        max_iid_err = 0.0
        for i in range(16):
            g_one = apply_bagged_resmlp_carl(
                {k: v[i : i + 1] for k, v in p_sub.items()},
                {k: v[i : i + 1] for k, v in o_sub.items()},
                r_sub[i : i + 1],
                cal,
            )
            max_iid_err = max(max_iid_err, float(np.max(np.abs(g_one[0] - g_batch[i]))))
        self.assertLess(max_iid_err, 1e-12, f"Bag5ResMLP i.i.d. err {max_iid_err:.2e} >= 1e-12")

        # 3. Bitwise-exact JSON serialization roundtrip (0.0 diff, including OOF post_scale)
        cal_rt = Bag5ResMLPCARLCalibrator.from_dict(json.loads(json.dumps(cal.to_dict())))
        for k in range(5):
            assert cal.params[k] is not None and cal_rt.params[k] is not None
            self.assertEqual(float(cal_rt.params[k].post_scale), float(cal.params[k].post_scale))
        g_rt = apply_bagged_resmlp_carl(p_sub, o_sub, r_sub, cal_rt)
        self.assertEqual(float(np.max(np.abs(g_rt - g_batch))), 0.0)

        # 4. End-to-end unified g_cal_va hash & finite-N_cal adjusted Gate-2 fields via evaluate_phase5_full_nsbi_closure
        morph_zero = fit_asymmetric_quadratic_morphing(
            x_sc, sc_meta["label_4"], has_charm_screen=sc_meta["has_charm"]
        )
        res = evaluate_phase5_full_nsbi_closure(
            screen_preds=sc_p,
            screen_meta=sc_meta,
            val_preds=va_p,
            val_meta=va_meta,
            seed_screen_preds_list=sc_seeds[:2],
            seed_val_preds_list=va_seeds[:2],
            morph_reg=morph_zero,
            features_val_morph=x_va,
            gate3_shifted_realizations={},
            syst_cfg=NSBISystematicsConfig(),
            n_wilks_toys=0,
            n_hermans_draws=0,
            workers=1,
            seed=33609,
            g_max_cap=6.25,
            calibrator_kind="resmlp",
        )
        self.assertEqual(res["calibrator"]["calibrator_type"], "Bag5ResMLPCARLCalibrator")
        cal_used = Bag5ResMLPCARLCalibrator.from_dict(res["calibrator"])
        g_va_expected = apply_bagged_resmlp_carl(va_p, obs_va, va_meta["regime_obs_id"], cal_used)
        expected_hash = compute_json_sha256(
            {
                "shape": list(g_va_expected.shape),
                "mean": np.mean(g_va_expected, axis=0).tolist(),
                "std": np.std(g_va_expected, axis=0).tolist(),
            }
        )
        self.assertEqual(res["unified_g_cal_hash"], expected_hash)
        g2 = res["atlas_5_gates"]["gate2_reweighting_closure"]
        self.assertIn("gate2_raw_mean_chi2_ndof", g2)
        self.assertIn("gate2_finite_ncal_adjusted", g2)
        self.assertIn("n_gates_passed_finite_ncal_adjusted", res)
        self.assertIn("all_5_gates_passed_finite_ncal_adjusted", res)
        expected_adj = float(g2["gate2_raw_mean_chi2_ndof"]) / (1.0 + float(g2["n_val"]) / float(g2["n_cal"]))
        self.assertAlmostEqual(float(g2["gate2_finite_ncal_adjusted"]), expected_adj, places=9)
        self.assertTrue(bool(res["dual_z0"]["dev_val_mc_yield"]["converged"]))
        self.assertTrue(bool(res["dual_z0"]["physical_2t_hllhc_mc8588_exact"]["converged"]))
        print(
            f"[P5-T9] Bag5ResMLPCARL OK: max_mart_err={max_mart_err:.2e} (<1e-10), "
            f"iid={max_iid_err:.2e} (<1e-12), json_rt=0.0, unified_hash_exact=True, "
            f"G2_raw={g2['gate2_raw_mean_chi2_ndof']:.3f}, G2_adj={g2['gate2_finite_ncal_adjusted']:.3f}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
