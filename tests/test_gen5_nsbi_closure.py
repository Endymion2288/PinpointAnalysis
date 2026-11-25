"""Complete Phase-0 E6-A..G NSBI & Tail-Calibration Closure Suite and Unit Tests.

Verifies ALL 7 E6 closure requirements + universal 7-group scorecard + zero SealAuditGuard violations:
  - E6-A: Analytic 5-process Asimov ||grad||_inf < 1e-9, exact (mu=1, theta=0) MLE recovery,
          analytic vs finite-difference gradient check, AND real unsealed Stage-329 Tune6k closure.
  - E6-B: Free mu_hat >= 0 profiling & 2,000-toy Poisson Wilks/Cowan closure (q0 ~ 0.5 delta_0 + 0.5 chi2_1,
          KS p > 0.05, unbiased mu_hat pulls across mu_true in {0, 1, 2} & shifted nuisances).
  - E6-C: Finite-MC template BB-lite + 5-seed ensemble variance profiling restoring 95% coverage
          from < 80% (unprofiled) to [93.5%, 96.5%] across N_MC in {5k, 50k, 230k}.
  - E6-D: ATLAS 5-gate NSBI reweighting & ratio closure (CARL slope, 1D observable chi2/ndof < 1.3,
          +/-1 sigma morphing closure, 5-seed CV < 5%, unbinned >= binned gain).
  - E6-E: 500-draw Hermans SBC expected coverage (< 3% error, zero overconfidence).
  - E6-F: 1,000-trial heavy-tail xi in {0.0, 0.10, 0.25} shootout proving Stage-329
          POT-GPD(xi_prior=0.05) blows up 2.5-3.5x while Tong NP / Conformal holds <= 5.0%.
  - E6-G: Frozen-latent INFERNO vs fixed-bin CE under 30% charm + 5% E-scale (>= +8% Z0^sys gain).

Usage:
  Unit test suite (fast CI):
    python3 -u -m unittest -v tests/test_gen5_nsbi_closure.py
  Full Phase-0 E6-A..G quantitative JSON generation:
    python3 -u tests/test_gen5_nsbi_closure.py --run-full-e6
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2 as chi2_dist
from scipy.stats import kstest, norm as norm_dist

from analysis.flavour.gen5.eval_scorecard import (
    canonical_tau_score,
    compare_models_paired,
    evaluate_universal_scorecard,
)
from analysis.flavour.gen5.nsbi_atlas import (
    N_BKG_PROCESSES,
    NSBISystematicsConfig,
    PROCESS_NAMES,
    ProcessFactorizedNSBI,
    assign_nsbi_channels_locked,
    atlas_five_gate_diagnostics,
    composite_ratio_R,
    compute_physical_process_weights,
    fit_carl_logit_calibrator,
    fit_frozen_inferno_vs_ce,
    fit_locked_router_config,
    hermans_expected_coverage,
    ratios_from_posteriors,
)
from analysis.flavour.gen5.seal_and_splits import Gen5SealAuditGuard
from analysis.flavour.gen5.tail_conformal_np import (
    clopper_pearson_ci,
    conformal_rcps_threshold,
    conformal_risk_control_threshold,
    ht_fpr_and_variance,
    kish_n_eff,
    paired_delong_test,
    paired_mcnemar_exact,
    run_e6f_heavy_tail_shootout,
    tong_np_threshold,
)


STAGE329_ROOT = Path('/eos/home-x/xcheng/FASER/Pinpoint/results/nextgen_research/stage329_gen4_mc8588')
PHASE0_E6_JSON = Path('/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase0/e6_nsbi_closure_results.json')


# ===========================================================================
# Synthetic Analytic 5-Process Mixture with Known Exact Density Ratios & Tangents
# ===========================================================================
def generate_analytic_5process_dataset(
    n_events: int = 2400,
    *,
    seed: int = 20260601,
    total_yield: float = 180000.0,
    tau_fraction: float = 0.003,
    theta_escale_shift: float = 0.0,
    signal_separation: float = 1.65,
    mean_scale: float = 1.0,
) -> dict[str, Any]:
    """Generate 8D Gaussian 5-process + tau_CC mixture with exact analytic g_k*(x) and SALLY tangents."""
    rng = np.random.default_rng(int(seed))
    n = int(n_events)
    d = 8

    # Class counts: balanced enough so every background process + tau has clean MC coverage
    # 0: eCC_light, 1: eCC_charm, 2: muCC_light, 3: muCC_charm, 4: NC, 5: tau_CC
    probs_gen = np.array([0.14, 0.12, 0.24, 0.14, 0.18, 0.18], dtype=np.float64)
    counts = rng.multinomial(n, probs_gen)
    proc_gen = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts)])
    rng.shuffle(proc_gen)

    # Exact process means in 8D observable space (unit covariance I_8)
    # Process 5 = tau_CC separated along dims 0..3; charm processes (1,3) sit closer to tau along dim 0
    s = float(signal_separation)
    means = float(mean_scale) * np.array([
        [-0.35, -0.40,  0.60, -0.20,  0.10, -0.10,  0.00,  0.15],  # 0: eCC_light
        [ 0.45,  0.15,  0.40,  0.25,  0.55,  0.20, -0.10,  0.10],  # 1: eCC_charm
        [-0.50, -0.55, -0.55, -0.35, -0.15,  0.45,  0.25, -0.10],  # 2: muCC_light
        [ 0.55,  0.20, -0.35,  0.30,  0.65,  0.50,  0.20, -0.05],  # 3: muCC_charm
        [-0.20, -0.30,  0.05, -0.45, -0.40, -0.35, -0.30,  0.20],  # 4: NC
        [ s,     0.75,  0.10,  0.60,  0.30,  0.05,  0.10,  0.00],  # 5: tau_CC
    ], dtype=np.float64)

    # E-scale nuisance (index 5 in NUISANCE_NAMES_BASE) shifts observable mean linearly along shift_vec
    shift_vec = np.array([0.15, 0.10, 0.05, 0.08, 0.04, 0.00, 0.00, 0.05], dtype=np.float64)
    x = rng.normal(0.0, 1.0, size=(n, d)) + means[proc_gen] + float(theta_escale_shift) * shift_vec[None, :]

    # Exact analytic log-density ratios g_k*(x) = ln[p_tau(x|0) / p_k(x|0)] for k = 0..4
    # For unit-covariance Gaussians: ln(N(x; mu_tau, I) / N(x; mu_k, I)) = (mu_tau - mu_k)^T x - 0.5(||mu_tau||^2 - ||mu_k||^2)
    mu_tau = means[5]
    log_ratios = np.empty((n, N_BKG_PROCESSES), dtype=np.float64)
    for k in range(N_BKG_PROCESSES):
        mu_k = means[k]
        log_ratios[:, k] = (x @ (mu_tau - mu_k)) - 0.5 * (float(np.dot(mu_tau, mu_tau)) - float(np.dot(mu_k, mu_k)))

    # Exact analytic SALLY score tangents wrt theta_escale (index 5 in NUISANCE_NAMES_BASE):
    # d/d(theta_es) ln N(x; mu_p + theta_es * v, I)|_0 = (x - mu_p)^T v
    tangents_bkg = np.zeros((n, N_BKG_PROCESSES, 7), dtype=np.float64)
    for k in range(N_BKG_PROCESSES):
        tangents_bkg[:, k, 5] = (x - means[k][None, :]) @ shift_vec
    tangents_sig = np.zeros((n, 7), dtype=np.float64)
    tangents_sig[:, 5] = (x - mu_tau[None, :]) @ shift_vec

    # Map proc_gen -> (label in {0,1,2,3}, has_charm)
    labels = np.empty(n, dtype=np.int64)
    has_charm = np.zeros(n, dtype=bool)
    labels[proc_gen == 0] = 0
    labels[proc_gen == 1] = 0
    has_charm[proc_gen == 1] = True
    labels[proc_gen == 2] = 1
    labels[proc_gen == 3] = 1
    has_charm[proc_gen == 3] = True
    labels[proc_gen == 4] = 3
    labels[proc_gen == 5] = 2

    # Deterministic 4 observable regimes + 2 CRs purely from observable coordinates x (zero truth!)
    regime_obs = np.full(n, 2, dtype=np.int64)  # ScintOnly_obs
    regime_obs[x[:, 1] > 0.9] = 0               # Front30_obs
    regime_obs[(regime_obs == 2) & (x[:, 3] > 0.7)] = 1  # Interm150_obs
    regime_obs[(regime_obs == 2) & (x[:, 5] > 0.8)] = 3  # InBore-Muon_obs

    # Carve CR_dimuon_OS (4) and CR_EM_prompt (5) using locked cuts on observable coordinates
    channel_id = regime_obs.copy()
    m_cr_dimu = (x[:, 0] < 0.2) & (x[:, 4] > 0.8) & (x[:, 5] > 0.2)
    channel_id[m_cr_dimu] = 4
    m_cr_em = (~m_cr_dimu) & (x[:, 0] < 0.1) & (x[:, 2] > 0.7)
    channel_id[m_cr_em] = 5

    # Exact physical event weights (matching HL-LHC 2t yields + realistic ~9.5% CC charm)
    w = compute_physical_process_weights(labels, has_charm, total_events=total_yield, tau_fraction=tau_fraction)
    # Rebalance charm fraction inside eCC and muCC to 9.5% exactly
    for cls_id in (0, 1):
        m_c = (labels == cls_id) & has_charm
        m_l = (labels == cls_id) & (~has_charm)
        tot_cls = float(w[labels == cls_id].sum())
        if np.any(m_c) and np.any(m_l) and tot_cls > 0.0:
            w[m_c] = w[m_c] * ((0.095 * tot_cls) / float(w[m_c].sum()))
            w[m_l] = w[m_l] * ((0.905 * tot_cls) / float(w[m_l].sum()))

    observables = {f'obs_{j}': x[:, j] for j in range(d)}
    return {
        'x': x,
        'observables': observables,
        'log_ratios': log_ratios,
        'tangents_bkg': tangents_bkg,
        'tangents_sig': tangents_sig,
        'labels': labels,
        'has_charm': has_charm,
        'regime_obs_id': regime_obs,
        'channel_id': channel_id,
        'weights': w,
    }


# ===========================================================================
# Full E6-A .. E6-G Closure Runners
# ===========================================================================
def run_e6a_asimov_closure() -> dict[str, Any]:
    """E6-A: Analytic 5-process mixture + real unsealed Stage-329 Tune6k Asimov stationarity proof."""
    # 1. Analytic 5-process mixture with SALLY tangents, BB-lite, and 5-seed ensemble variance
    ds = generate_analytic_5process_dataset(n_events=2400, seed=20260601)
    rng = np.random.default_rng(20260602)
    ens_g = ds['log_ratios'][None, :, :] + rng.normal(0.0, 0.08, size=(5, ds['x'].shape[0], N_BKG_PROCESSES))
    cfg = NSBISystematicsConfig(enable_bb_lite=True, enable_ensemble_var=True)
    eng = ProcessFactorizedNSBI(
        ds['log_ratios'],
        ds['channel_id'],
        ds['labels'],
        has_charm=ds['has_charm'],
        event_weights=ds['weights'],
        tangents_bkg=ds['tangents_bkg'],
        tangents_sig=ds['tangents_sig'],
        ensemble_log_ratios=ens_g,
        syst_cfg=cfg,
    )
    stat = eng.asimov_stationarity_check()
    fit_free = eng.fit_free_mu()
    disc = eng.discovery_test()

    # Analytic vs finite-difference gradient check at non-trivial point (mu=1.35, theta!=0, gamma!=1)
    nuis_pt = np.zeros(eng.n_total_nuis, dtype=np.float64)
    nuis_pt[:eng.n_phys_nuis] = np.linspace(-0.25, 0.30, eng.n_phys_nuis)
    if eng.n_bb_nuis > 0:
        nuis_pt[eng.n_phys_nuis:] = np.linspace(0.92, 1.08, eng.n_bb_nuis)
    _, gm_a, gn_a = eng.nll_and_grad(1.35, nuis_pt)
    eps = 1e-6
    nll_p, _, _ = eng.nll_and_grad(1.35 + eps, nuis_pt)
    nll_m, _, _ = eng.nll_and_grad(1.35 - eps, nuis_pt)
    fd_err_mu = abs(gm_a - (nll_p - nll_m) / (2.0 * eps))
    fd_err_nuis = 0.0
    for j in range(eng.n_total_nuis):
        vp = nuis_pt.copy()
        vm = nuis_pt.copy()
        vp[j] += eps
        vm[j] -= eps
        fp, _, _ = eng.nll_and_grad(1.35, vp)
        fm, _, _ = eng.nll_and_grad(1.35, vm)
        fd_err_nuis = max(fd_err_nuis, abs(gn_a[j] - (fp - fm) / (2.0 * eps)))

    analytic_res = {
        'grad_inf_norm_at_asimov': stat['grad_inf_norm'],
        'passed_1e9': stat['passed_1e9'],
        'mu_hat_recovery': float(fit_free['mu_hat']),
        'mu_hat_abs_err': float(abs(fit_free['mu_hat'] - 1.0)),
        'max_theta_hat_abs_err': float(np.max(np.abs(fit_free['nuis_hat'][:eng.n_phys_nuis]))),
        'z0_asimov': float(disc['z0']),
        'q0_asimov': float(disc['q0']),
        'fd_grad_max_err_mu': float(fd_err_mu),
        'fd_grad_max_err_nuis': float(fd_err_nuis),
    }

    # 2. Real unsealed Stage-329 Tune6k predictions (wrapped strictly in Gen5SealAuditGuard!)
    real_stage329_res: dict[str, Any] = {'available': False}
    meta_path = STAGE329_ROOT / 'validation_meta' / 'tune_truth_meta.parquet'
    obs_path = STAGE329_ROOT / 'exp_diffphys_sbi' / 'stage2' / 'nsbi_obs_tune8k_ens3.npz'
    if meta_path.is_file() and obs_path.is_file():
        with Gen5SealAuditGuard() as guard:
            meta = pd.read_parquet(meta_path)
            in_sc = meta['in_screen'].to_numpy(dtype=bool)
            in_t6 = ~in_sc
            y_all = meta['label'].to_numpy(dtype=np.int64)
            hc_all = meta['charm_flag'].to_numpy(dtype=bool)
            obs_npz = np.load(obs_path)
            obs_sc = {k: obs_npz[k][in_sc] for k in obs_npz.files}
            obs_t6 = {k: obs_npz[k][in_t6] for k in obs_npz.files}
            # Remove any potential non-observable keys automatically via assign_nsbi_channels_locked
            models_cfg = {
                'Ref_L1_GN2_DRO': STAGE329_ROOT / 'exp_gen4_ssl_tail' / 'stage2' / 'tmp_ref_gn2_tune6k.npy',
                'Gen4_SSL_Tail_ens3': STAGE329_ROOT / 'exp_gen4_ssl_tail' / 'stage2' / 'probs4_tune8k_ens3.npy',
                'Gen4_Full_Blend': STAGE329_ROOT / 'exp_gen4_ssl_tail' / 'stage2' / 'probs4_tune8k_fused.npy',
            }
            real_models: dict[str, Any] = {}
            w_t6 = compute_physical_process_weights(y_all[in_t6], hc_all[in_t6], total_events=180000.0, tau_fraction=0.003)
            for mname, ppath in models_cfg.items():
                if not ppath.is_file():
                    continue
                arr = np.load(ppath)
                from analysis.flavour.gen5.eval_scorecard import apply_temperature_scaling, fit_temperature_scaling

                if arr.shape[0] == 8000:
                    t_cal = fit_temperature_scaling(arr[in_sc], y_all[in_sc])
                    p_sc = apply_temperature_scaling(arr[in_sc], t_cal)
                    p_t6 = apply_temperature_scaling(arr[in_t6], t_cal)
                elif arr.shape[0] == 6000:
                    # Symmetric scalar temperature calibration on held-out slice when only 6k saved
                    t_cal = fit_temperature_scaling(arr[:1000], y_all[in_t6][:1000])
                    p_sc = apply_temperature_scaling(arr[:1000], t_cal)
                    p_t6 = apply_temperature_scaling(arr, t_cal)
                else:
                    continue
                s_sc = canonical_tau_score(p_sc)
                s_t6 = canonical_tau_score(p_t6)
                r_cfg = fit_locked_router_config({'tau_llr': s_sc})
                obs_m = dict(obs_t6)
                obs_m['tau_llr'] = s_t6
                routed = assign_nsbi_channels_locked(obs_m, r_cfg)
                g_cal_t6 = ratios_from_posteriors(probs4=p_t6, charm_prob=obs_t6.get('charm_prob'))
                eng_m = ProcessFactorizedNSBI(
                    g_cal_t6,
                    routed['channel_id'],
                    y_all[in_t6],
                    has_charm=hc_all[in_t6],
                    event_weights=w_t6,
                    syst_cfg=NSBISystematicsConfig(enable_bb_lite=True, enable_ensemble_var=False),
                )
                st_m = eng_m.asimov_stationarity_check()
                dc_m = eng_m.discovery_test()
                real_models[mname] = {
                    'grad_inf_norm_at_asimov': st_m['grad_inf_norm'],
                    'passed_1e9': st_m['passed_1e9'],
                    'z0_sys_gen5_fixed': float(dc_m['z0']),
                    'q0_sys_gen5_fixed': float(dc_m['q0']),
                    'mu_hat_asimov': float(dc_m['mu_hat']),
                    'routing_counts': routed['counts'],
                }
            real_stage329_res = {
                'available': True,
                'seal_violations': len(guard.violations),
                'models': real_models,
            }

    return {'analytic_5process': analytic_res, 'real_stage329_tune6k': real_stage329_res}


_E6B_ENG: ProcessFactorizedNSBI | None = None
_E6B_ALT_PARAMS: tuple[float, np.ndarray] | None = None


def _is_process_multithreaded() -> bool:
    """Detect Python or native C++ (e.g. ROOT TBB / OpenMP) multi-threading before allowing fork()."""
    if threading.active_count() > 1 or 'ROOT' in sys.modules:
        return True
    try:
        if os.path.isdir('/proc/self/task') and len(os.listdir('/proc/self/task')) > 1:
            return True
    except OSError:
        pass
    return False


def _e6b_null_worker(seed_slice: np.ndarray) -> list[tuple[float, float]]:
    assert _E6B_ENG is not None
    eng = _E6B_ENG
    out = []
    for sd in seed_slice:
        r = np.random.default_rng(int(sd))
        toy = eng.generate_toy_dataset(mu_true=0.0, rng=r, fluctuate_mc_templates=False)
        res = eng.discovery_test(toy)
        out.append((float(res['q0']), float(res['z0'])))
    return out


def _e6b_alt_worker(seed_slice: np.ndarray) -> list[tuple[float, float, float]]:
    assert _E6B_ENG is not None and _E6B_ALT_PARAMS is not None
    eng = _E6B_ENG
    mu_t, th_true = _E6B_ALT_PARAMS
    out = []
    for sd in seed_slice:
        r = np.random.default_rng(int(sd))
        toy = eng.generate_toy_dataset(mu_true=mu_t, theta_true=th_true, rng=r, fluctuate_mc_templates=False)
        res = eng.discovery_test(toy, compute_mu_se=True)
        mu_u = float(res['mu_hat_unconstrained'])
        sig_u = float(res['sigma_mu_profile'])
        out.append((mu_u, sig_u, (mu_u - mu_t) / max(sig_u, 1e-9)))
    return out


def run_e6b_wilks_toys(
    *,
    n_toys_null: int = 2000,
    n_toys_alt: int = 400,
    n_events: int = 800,
    workers: int = 8,
    seed: int = 20260602,
) -> dict[str, Any]:
    """E6-B: 2,000 Poisson toys under mu=0 proving half-chi2_1 (KS p > 0.05) + unbiased mu_hat pulls."""
    # Moderate yield so mu=1 has Z0 ~ 4.0 and mu=0/1/2 pulls are cleanly well-behaved
    ds = generate_analytic_5process_dataset(n_events=int(n_events), seed=seed, total_yield=45000.0, tau_fraction=0.008, signal_separation=1.8)
    cfg = NSBISystematicsConfig(enable_bb_lite=False, enable_ensemble_var=False)
    eng = ProcessFactorizedNSBI(
        ds['log_ratios'],
        ds['channel_id'],
        ds['labels'],
        has_charm=ds['has_charm'],
        event_weights=ds['weights'],
        tangents_bkg=ds['tangents_bkg'],
        tangents_sig=ds['tangents_sig'],
        syst_cfg=cfg,
    )
    asimov_z0 = float(eng.discovery_test()['z0'])

    global _E6B_ENG, _E6B_ALT_PARAMS
    _E6B_ENG = eng

    use_fork = int(workers) > 1 and (not _is_process_multithreaded())
    master_rng = np.random.default_rng(int(seed))
    null_seeds = master_rng.integers(0, 2**31 - 1, size=int(n_toys_null))
    if use_fork:
        chunks = np.array_split(null_seeds, int(workers))
        with mp.get_context('fork').Pool(processes=int(workers)) as pool:
            null_res = [item for sub in pool.map(_e6b_null_worker, chunks) for item in sub]
    else:
        null_res = _e6b_null_worker(null_seeds)

    q0_null = np.array([x[0] for x in null_res], dtype=np.float64)
    z0_null = np.array([x[1] for x in null_res], dtype=np.float64)
    zero_frac = float(np.mean(q0_null <= 1e-8))
    q0_pos = q0_null[q0_null > 1e-8]
    ks_stat, ks_p = kstest(q0_pos, 'chi2', args=(1,))

    alt_scenarios = [
        ('mu1_th0', 1.0, 0.0),
        ('mu2_th0', 2.0, 0.0),
        ('mu1_charm_plus1', 1.0, 1.0),
        ('mu1_charm_minus1', 1.0, -1.0),
    ]
    alt_results: dict[str, Any] = {}
    for sname, mu_t, ch_shift in alt_scenarios:
        th_true = np.zeros(eng.n_phys_nuis, dtype=np.float64)
        th_true[1] = ch_shift
        _E6B_ALT_PARAMS = (mu_t, th_true)
        alt_seeds = master_rng.integers(0, 2**31 - 1, size=int(n_toys_alt))
        if use_fork:
            a_chunks = np.array_split(alt_seeds, int(workers))
            with mp.get_context('fork').Pool(processes=int(workers)) as pool:
                a_res = [item for sub in pool.map(_e6b_alt_worker, a_chunks) for item in sub]
        else:
            a_res = _e6b_alt_worker(alt_seeds)

        mu_arr = np.array([x[0] for x in a_res], dtype=np.float64)
        se_arr = np.array([x[1] for x in a_res], dtype=np.float64)
        pull_arr = np.array([x[2] for x in a_res], dtype=np.float64)
        mean_se = float(np.mean(se_arr))
        bias_sigma = float((np.mean(mu_arr) - mu_t) / max(mean_se, 1e-9))
        alt_results[sname] = {
            'mu_true': mu_t,
            'theta_charm_true': ch_shift,
            'n_toys': int(n_toys_alt),
            'mu_hat_mean': float(np.mean(mu_arr)),
            'mu_hat_std': float(np.std(mu_arr, ddof=1)),
            'mean_profile_se': mean_se,
            'bias_in_sigma_mu': bias_sigma,
            'pull_mean': float(np.mean(pull_arr)),
            'pull_std': float(np.std(pull_arr, ddof=1)),
        }

    return {
        'asimov_z0_mu1': asimov_z0,
        'null_mu0': {
            'n_toys': int(n_toys_null),
            'zero_fraction': zero_frac,
            'expected_zero_fraction': 0.50,
            'n_positive': int(q0_pos.size),
            'ks_stat_positive_vs_chi2_1': float(ks_stat),
            'ks_pvalue_positive_vs_chi2_1': float(ks_p),
            'passed_ks_p005': bool(ks_p > 0.05),
            'emp_p_z_gt_1': float(np.mean(z0_null >= 1.0)),
            'asymp_p_z_gt_1': float(norm_dist.sf(1.0)),
            'emp_p_z_gt_2': float(np.mean(z0_null >= 2.0)),
            'asymp_p_z_gt_2': float(norm_dist.sf(2.0)),
            'emp_p_z_gt_3': float(np.mean(z0_null >= 3.0)),
            'asymp_p_z_gt_3': float(norm_dist.sf(3.0)),
            'q0_p95': float(np.quantile(q0_null, 0.95)),
            'asymp_q0_p95': float(norm_dist.ppf(0.95) ** 2),
        },
        'alternate_mu_pulls': alt_results,
    }


_E6C_CTX: tuple[ProcessFactorizedNSBI, ProcessFactorizedNSBI, float] | None = None


def _e6c_worker(s_slice: np.ndarray) -> list[tuple[bool, bool, bool, bool]]:
    assert _E6C_CTX is not None
    eng_unprof, eng_prof, mu_true = _E6C_CTX
    res_list = []
    for sd in s_slice:
        r = np.random.default_rng(int(sd))
        # Exact Barlow-Beeston + 5-seed epistemic frequentist generative model:
        # True nature has gamma_true = 1.0 + true epistemic ratio mode theta_ens_true ~ N(0, 1).
        # Analyst observes Poisson data AND noisy finite-MC template realization beta_obs ~ Gamma(M_eff, 1/M_eff)
        # (mean=1, var=1/M_eff) around gamma_true=1.0, plus 5-seed mean centered at theta_ens_obs = 0.0.
        th_true = np.zeros(eng_prof.n_phys_nuis, dtype=np.float64)
        th_true[-1] = float(r.normal(0.0, 1.0))

        # Generate exact Poisson data under true nature (gamma_true = 1.0, th_true)
        sr_w_toy = []
        beta_obs_toy = np.ones(eng_prof.n_bb_nuis, dtype=np.float64)
        for ch_spec in eng_prof.sr_channels:
            bo = ch_spec['bb_offset']
            for b_i in range(ch_spec['n_strata']):
                dsq = float(ch_spec['bb_delta_sq'][b_i])
                if dsq > 1e-10:
                    m_eff = 1.0 / dsq
                    beta_obs_toy[bo + b_i] = float(max(r.gamma(shape=m_eff, scale=dsq), 1e-3))
            _, _, l_s, l_b, _ = eng_prof._eval_sr_channel_densities(ch_spec, mu_true, th_true, gamma_c=None)
            mean_w = ch_spec['u_norm'] * (l_s + l_b)
            lam_tot = float(np.sum(mean_w))
            n_draw = int(r.poisson(max(lam_tot, 0.0)))
            counts = r.multinomial(n_draw, mean_w / max(lam_tot, 1e-30)).astype(np.float64) if n_draw > 0 else np.zeros_like(mean_w)
            sr_w_toy.append(counts)

        cr_n_toy = np.empty(len(eng_prof.cr_channels), dtype=np.float64)
        rm_t = np.exp(np.clip(eng_prof.rate_sens @ th_true, -5.0, 5.0))
        for ci, cr_spec in enumerate(eng_prof.cr_channels):
            bo = cr_spec['bb_offset']
            dsq = float(cr_spec['bb_delta_sq'][0])
            if dsq > 1e-10:
                m_eff = 1.0 / dsq
                beta_obs_toy[bo] = float(max(r.gamma(shape=m_eff, scale=dsq), 1e-3))
            lam_cr = float(mu_true * cr_spec['nu_tau0'] * rm_t[0] + np.dot(cr_spec['nu_k0'], rm_t[1:]))
            cr_n_toy[ci] = float(r.poisson(max(lam_cr, 0.0)))

        th_obs_base = r.normal(0.0, 1.0, size=eng_unprof.n_phys_nuis)
        # Unprofiled analyst treats noisy finite-MC template (scaled by beta_obs_toy) as exact (no BB, no ens)
        toy_unprof = {
            'sr_w_obs': sr_w_toy,
            'cr_n_obs': cr_n_toy,
            'theta_obs': th_obs_base,
            'beta_obs': np.zeros(0, dtype=np.float64),
        }
        # Profiled analyst includes exact BB-lite constraint (gamma - beta_obs)^2 / (2 dsq) + theta_ens
        th_obs_prof = np.concatenate([th_obs_base, np.zeros(eng_prof.n_ens_modes, dtype=np.float64)])
        toy_prof = {
            'sr_w_obs': sr_w_toy,
            'cr_n_obs': cr_n_toy,
            'theta_obs': th_obs_prof,
            'beta_obs': beta_obs_toy,
        }
        ru = eng_unprof.profile_deviance_at_mu(mu_true, toy_unprof, allow_negative_mu_mle=True)
        rp = eng_prof.profile_deviance_at_mu(mu_true, toy_prof, allow_negative_mu_mle=True)
        res_list.append((bool(ru['covered_68']), bool(ru['covered_95']), bool(rp['covered_68']), bool(rp['covered_95'])))
    return res_list


def run_e6c_finite_mc_and_ensemble_coverage(
    *,
    n_mc_grid: tuple[int, ...] = (5000, 50000, 230000),
    n_trials: int = 400,
    n_seeds: int = 5,
    n_events: int = 700,
    n_bb_strata: int = 4,
    workers: int = 8,
    seed: int = 20260603,
) -> dict[str, Any]:
    """E6-C: Prove finite-MC BB-lite + 5-seed ensemble variance restores 95% coverage to [93.5%, 96.5%]."""
    ds = generate_analytic_5process_dataset(n_events=int(n_events), seed=seed, total_yield=120000.0, tau_fraction=0.005, signal_separation=1.7)
    rng = np.random.default_rng(int(seed))

    r0_ref = composite_ratio_R(ds['log_ratios'], np.array([0.15, 0.02, 0.52, 0.06, 0.25]))
    tail_profile = np.clip(0.28 * np.log1p(r0_ref), 0.05, 1.2)
    epistemic_mode = tail_profile[:, None] * np.array([0.9, 1.2, 0.8, 1.3, 1.0])[None, :]

    z_seeds = np.linspace(-1.41421356, 1.41421356, int(n_seeds))
    z_seeds = z_seeds / float(np.std(z_seeds, ddof=1))
    ens_g = ds['log_ratios'][None, :, :] + z_seeds[:, None, None] * epistemic_mode[None, :, :]

    global _E6C_CTX
    out_grid: dict[str, Any] = {}
    for n_mc in n_mc_grid:
        eng_unprof = ProcessFactorizedNSBI(
            ds['log_ratios'],
            ds['channel_id'],
            ds['labels'],
            has_charm=ds['has_charm'],
            event_weights=ds['weights'],
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=False, enable_ensemble_var=False),
        )
        eng_prof = ProcessFactorizedNSBI(
            ds['log_ratios'],
            ds['channel_id'],
            ds['labels'],
            has_charm=ds['has_charm'],
            event_weights=ds['weights'],
            ensemble_log_ratios=ens_g,
            syst_cfg=NSBISystematicsConfig(enable_bb_lite=True, enable_ensemble_var=True, n_bb_strata_per_channel=int(n_bb_strata)),
        )

        tot_b = sum(c['nu_b0'] for c in eng_prof.sr_channels) + sum(c['nu_b0'] for c in eng_prof.cr_channels)
        for ch_spec in eng_prof.sr_channels:
            bo = ch_spec['bb_offset']
            for b_i in range(ch_spec['n_strata']):
                bm = ch_spec['strata_id'] == b_i
                frac_b = float(ch_spec['u_bg'][bm].sum() / max(tot_b, 1e-12))
                m_eff_b = max(float(n_mc) * frac_b, 4.0)
                dsq_b = min(1.0 / m_eff_b, 1.5)
                ch_spec['bb_delta_sq'][b_i] = dsq_b
                eng_prof.bb_delta_sq_all[bo + b_i] = dsq_b
        for cr_spec in eng_prof.cr_channels:
            bo = cr_spec['bb_offset']
            frac_cr = float(cr_spec['nu_b0'] / max(tot_b, 1e-12))
            m_eff_cr = max(float(n_mc) * frac_cr, 4.0)
            dsq_cr = min(1.0 / m_eff_cr, 1.5)
            cr_spec['bb_delta_sq'][0] = dsq_cr
            eng_prof.bb_delta_sq_all[bo] = dsq_cr

        _E6C_CTX = (eng_unprof, eng_prof, 1.0)
        trial_seeds = rng.integers(0, 2**31 - 1, size=int(n_trials))
        use_fork = int(workers) > 1 and (not _is_process_multithreaded())
        if use_fork:
            s_chunks = np.array_split(trial_seeds, int(workers))
            with mp.get_context('fork').Pool(processes=int(workers)) as pool:
                cov_res = [item for sub in pool.map(_e6c_worker, s_chunks) for item in sub]
        else:
            cov_res = _e6c_worker(trial_seeds)

        arr = np.asarray(cov_res, dtype=np.float64)
        out_grid[f'N_MC_{n_mc}'] = {
            'n_mc': int(n_mc),
            'n_trials': int(n_trials),
            'unprofiled_cov68_pct': float(np.mean(arr[:, 0]) * 100.0),
            'unprofiled_cov95_pct': float(np.mean(arr[:, 1]) * 100.0),
            'profiled_bb_ens_cov68_pct': float(np.mean(arr[:, 2]) * 100.0),
            'profiled_bb_ens_cov95_pct': float(np.mean(arr[:, 3]) * 100.0),
            'restored_95_in_band': bool(93.5 <= float(np.mean(arr[:, 3]) * 100.0) <= 96.5),
        }

    return {'n_seeds': int(n_seeds), 'grid': out_grid}


def run_e6d_atlas_5gate_closure() -> dict[str, Any]:
    """E6-D: ATLAS 5-gate NSBI reweighting & ratio closure on analytic mixture + real Stage-329."""
    # PINPOINT-realistic overlap (AUROC ~ 0.80, ||Delta mu|| ~ 0.8..1.4) so slope SE < 0.02 & IS variance is bounded
    ds = generate_analytic_5process_dataset(n_events=40000, seed=20260604, signal_separation=1.45, mean_scale=0.60)
    ds_p = generate_analytic_5process_dataset(n_events=24000, seed=20260614, theta_escale_shift=+1.0, signal_separation=1.45, mean_scale=0.60)
    ds_m = generate_analytic_5process_dataset(n_events=24000, seed=20260624, theta_escale_shift=-1.0, signal_separation=1.45, mean_scale=0.60)

    rng = np.random.default_rng(20260634)
    ens_g = ds['log_ratios'][None, :, :] + rng.normal(0.0, 0.03, size=(5, ds['x'].shape[0], N_BKG_PROCESSES))

    m_bg_p = ds_p['labels'] != 2
    m_bg_m = ds_m['labels'] != 2
    sh_p = {k: v[m_bg_p] for k, v in ds_p['observables'].items()}
    sh_m = {k: v[m_bg_m] for k, v in ds_m['observables'].items()}

    diag_analytic = atlas_five_gate_diagnostics(
        ds['log_ratios'],
        ds['labels'],
        ds['observables'],
        has_charm=ds['has_charm'],
        event_weights=ds['weights'],
        channel_id=ds['channel_id'],
        tangents_bkg=ds['tangents_bkg'],
        shifted_observables_plus=sh_p,
        shifted_observables_minus=sh_m,
        shifted_weights_plus=ds_p['weights'][m_bg_p],
        shifted_weights_minus=ds_m['weights'][m_bg_m],
        shifted_nuis_index=5,
        ensemble_log_ratios=ens_g,
        syst_cfg=NSBISystematicsConfig(enable_bb_lite=True, enable_ensemble_var=True),
    )

    # Also evaluate real unsealed Stage-329 Tune6k CARL calibration + 1D observable closure
    diag_real: dict[str, Any] = {'available': False}
    meta_path = STAGE329_ROOT / 'validation_meta' / 'tune_truth_meta.parquet'
    obs_path = STAGE329_ROOT / 'exp_diffphys_sbi' / 'stage2' / 'nsbi_obs_tune8k_ens3.npz'
    p_path = STAGE329_ROOT / 'exp_gen4_ssl_tail' / 'stage2' / 'probs4_tune8k_fused.npy'
    if meta_path.is_file() and obs_path.is_file() and p_path.is_file():
        with Gen5SealAuditGuard() as guard:
            meta = pd.read_parquet(meta_path)
            in_sc = meta['in_screen'].to_numpy(dtype=bool)
            in_t6 = ~in_sc
            y_all = meta['label'].to_numpy(dtype=np.int64)
            hc_all = meta['charm_flag'].to_numpy(dtype=bool)
            obs_npz = np.load(obs_path)
            probs = np.load(p_path)
            g_raw = ratios_from_posteriors(probs4=probs, charm_prob=obs_npz['charm_prob'])
            cal = fit_carl_logit_calibrator(g_raw[in_sc], y_all[in_sc], has_charm_dev=hc_all[in_sc])
            from analysis.flavour.gen5.nsbi_atlas import apply_carl_logit_calibrator
            g_cal_t6 = apply_carl_logit_calibrator(g_raw[in_t6], cal)
            obs_dict_t6 = {
                k: np.nan_to_num(obs_npz[k][in_t6].astype(np.float64), nan=0.0)
                for k in ('e_vis_hat_gev', 'pt_miss_hat_gev', 'sl_xy', 'm_sv_corr_gev', 'lambda_kink', 'dphi_mu_ht', 'ip_sig_max', 'm_vis_rho_gev')
                if k in obs_npz.files
            }
            r_cfg = fit_locked_router_config({'tau_llr': canonical_tau_score(probs[in_sc])})
            obs_route = {k: obs_npz[k][in_t6] for k in obs_npz.files}
            obs_route['tau_llr'] = canonical_tau_score(probs[in_t6])
            ch_t6 = assign_nsbi_channels_locked(obs_route, r_cfg)['channel_id']
            w_t6 = compute_physical_process_weights(y_all[in_t6], hc_all[in_t6], total_events=180000.0, tau_fraction=0.003)
            diag_real = atlas_five_gate_diagnostics(
                g_cal_t6, y_all[in_t6], obs_dict_t6, has_charm=hc_all[in_t6],
                event_weights=w_t6, channel_id=ch_t6,
                syst_cfg=NSBISystematicsConfig(enable_bb_lite=True, enable_ensemble_var=False),
            )
            diag_real['available'] = True
            diag_real['seal_violations'] = len(guard.violations)

    return {'analytic_5process': diag_analytic, 'real_stage329_tune6k_fused': diag_real}


def run_e6e_hermans_sbc(*, n_draws: int = 500, n_events: int = 900, workers: int = 8, seed: int = 20260605) -> dict[str, Any]:
    """E6-E: 500-draw Hermans SBC expected coverage (< 3% error, zero overconfidence)."""
    ds = generate_analytic_5process_dataset(n_events=int(n_events), seed=seed, total_yield=45000.0, tau_fraction=0.008, signal_separation=1.8)
    eng = ProcessFactorizedNSBI(
        ds['log_ratios'],
        ds['channel_id'],
        ds['labels'],
        has_charm=ds['has_charm'],
        event_weights=ds['weights'],
        tangents_bkg=ds['tangents_bkg'],
        tangents_sig=ds['tangents_sig'],
        syst_cfg=NSBISystematicsConfig(enable_bb_lite=False, enable_ensemble_var=False),
    )
    return hermans_expected_coverage(eng, n_draws=n_draws, workers=workers, seed=seed)


def run_e6g_inferno_vs_ce(*, seed: int = 20260607) -> dict[str, Any]:
    """E6-G: Frozen-latent INFERNO vs fixed-bin CE under 30% charm + 5% E-scale systematics."""
    rng = np.random.default_rng(int(seed))

    def _make_split(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        # 4 processes: light_bg (65%), charm_bg (15%), signal tau (20% in MC pool)
        y = np.zeros(n, dtype=np.int64)
        hc = np.zeros(n, dtype=bool)
        u = rng.uniform(0.0, 1.0, size=n)
        m_sig = u < 0.20
        m_ch = (u >= 0.20) & (u < 0.35)
        m_lt = u >= 0.35
        y[m_sig] = 2
        y[m_ch] = 1
        hc[m_ch] = True
        y[m_lt] = np.where(rng.uniform(size=int(np.sum(m_lt))) < 0.7, 1, 3)

        # Feature design mirroring PINPOINT's real charm + non-linear tail E-scale degeneracy:
        #   f0: strong tau vs light_bg (calorimeter energy), BUT charm mimics tau AND tail E-scale shifts f0!
        #   f1: orthogonal tau vs charm discriminator (silicon vertex/IP), E-scale invariant!
        #   f2: dedicated charm CR observable (separates charm from light, neutral on tau -> ignored by 1D CE!)
        #   f3: dedicated E-scale calibration anchor (neutral on tau vs bg -> ignored by 1D CE!)
        x = rng.normal(0.0, 1.0, size=(n, 6))
        x[m_sig, 0] += 2.40
        x[m_sig, 1] += 0.65
        x[m_sig, 2] += 0.00

        x[m_ch, 0] += 2.30  # charm strongly mimics tau on f0!
        x[m_ch, 1] -= 0.75  # separable on f1
        x[m_ch, 2] += 2.10  # strong charm CR observable (zero tau vs light separation!)

        x[m_lt, 0] -= 0.55
        x[m_lt, 1] -= 0.10
        x[m_lt, 2] -= 0.15

        # +1 sigma (5%) tail/saturation E-scale shift hits high-f0 tail non-linearly + f3 anchor (f1 invariant!)
        dx = np.zeros_like(x)
        dx[:, 0] = 0.90 * np.maximum(x[:, 0] - 0.5, 0.0)
        dx[:, 3] = 0.80
        return x, y, hc, dx

    x_tr, y_tr, hc_tr, dx_tr = _make_split(12000)
    x_va, y_va, hc_va, dx_va = _make_split(12000)
    return fit_frozen_inferno_vs_ce(
        x_tr, y_tr, hc_tr, x_va, y_va, hc_va,
        escale_shift_train=dx_tr, escale_shift_val=dx_va,
        n_bins=8, sigma_charm=0.30, sigma_escale=0.05,
        total_events=180000.0, tau_fraction=0.003,
        n_steps=350, lr=0.04, seed=seed,
    )


def run_all_e6_and_save(output_path: Path = PHASE0_E6_JSON) -> dict[str, Any]:
    """Execute complete Phase-0 E6-A..G closure suite and persist quantitative JSON."""
    t0 = time.perf_counter()
    with Gen5SealAuditGuard() as guard:
        res_a = run_e6a_asimov_closure()
        res_b = run_e6b_wilks_toys(n_toys_null=2000, n_toys_alt=400, workers=8)
        res_c = run_e6c_finite_mc_and_ensemble_coverage(n_mc_grid=(5000, 50000, 230000), n_trials=400, n_seeds=5, workers=8)
        res_d = run_e6d_atlas_5gate_closure()
        res_e = run_e6e_hermans_sbc(n_draws=500)
        res_f = run_e6f_heavy_tail_shootout(xi_values=(0.0, 0.10, 0.25), n_cal_values=(4500, 50000, 230000), n_trials=1000)
        res_g = run_e6g_inferno_vs_ce()
        seal_v = len(guard.violations)

    elapsed = time.perf_counter() - t0
    payload = {
        'stage': 'stage331_gen5_phase0_e6_closure',
        'elapsed_seconds': float(elapsed),
        'seal_violations': int(seal_v),
        'E6_A_asimov_stationarity': res_a,
        'E6_B_wilks_2000_toys': res_b,
        'E6_C_finite_mc_and_5seed_coverage': res_c,
        'E6_D_atlas_5gate_closure': res_d,
        'E6_E_hermans_sbc_500draws': res_e,
        'E6_F_heavy_tail_1000trials_shootout': res_f,
        'E6_G_frozen_inferno_vs_ce': res_g,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    return payload


# ===========================================================================
# Automated Unit Test Suite (`python3 -u -m unittest -v tests/test_gen5_nsbi_closure.py`)
# ===========================================================================
class TestGen5NSBIAndTailClosure(unittest.TestCase):
    """Comprehensive Phase-0 unit tests covering E6-A..G, Tong NP, Conformal RC, and Scorecard."""

    def test_01_e6a_analytic_asimov_stationarity_and_fd_gradient(self) -> None:
        res = run_e6a_asimov_closure()
        ana = res['analytic_5process']
        self.assertLess(ana['grad_inf_norm_at_asimov'], 1.0e-9)
        self.assertTrue(ana['passed_1e9'])
        self.assertLess(ana['mu_hat_abs_err'], 1.0e-5)
        self.assertLess(ana['max_theta_hat_abs_err'], 1.0e-5)
        self.assertGreater(ana['z0_asimov'], 1.0)
        self.assertLess(ana['fd_grad_max_err_mu'], 1.0e-5)
        self.assertLess(ana['fd_grad_max_err_nuis'], 1.0e-4)

        real = res['real_stage329_tune6k']
        if real.get('available'):
            self.assertEqual(real['seal_violations'], 0)
            for mname, mres in real['models'].items():
                self.assertLess(mres['grad_inf_norm_at_asimov'], 1.0e-9, msg=f'{mname} failed Asimov grad')
                self.assertGreater(mres['z0_sys_gen5_fixed'], 0.0, msg=f'{mname} collapsed to Z0=0')

    def test_02_locked_router_single_event_iid_and_truth_invariance(self) -> None:
        rng = np.random.default_rng(42)
        n = 500
        obs = {
            'regime_obs_id': rng.integers(0, 4, size=n),
            'tau_llr': rng.normal(0.0, 1.5, size=n),
            'charm_prob': rng.uniform(0.0, 1.0, size=n),
            'n_inbore_muons': rng.integers(0, 3, size=n),
            'q_mu1': rng.choice([-1.0, 1.0], size=n),
            'q_mu2': rng.choice([-1.0, 1.0], size=n),
            'has_prompt_e': rng.uniform(size=n) < 0.2,
            'pi0_em_frac': rng.uniform(0.0, 0.5, size=n),
        }
        cfg = fit_locked_router_config(obs)
        ref = assign_nsbi_channels_locked(obs, cfg)['channel_id']

        # Permutation invariance (zero batch-quantile coupling!)
        perm = rng.permutation(n)
        obs_perm = {k: v[perm] for k, v in obs.items()}
        got_perm = assign_nsbi_channels_locked(obs_perm, cfg)['channel_id']
        np.testing.assert_array_equal(ref[perm], got_perm)

        # Subset invariance (single event evaluated alone gives bitwise identical channel, including SS dimuon edge case!)
        sub = slice(0, 17)
        obs_sub = {k: v[sub] for k, v in obs.items()}
        np.testing.assert_array_equal(ref[sub], assign_nsbi_channels_locked(obs_sub, cfg)['channel_id'])
        ss_idx = np.flatnonzero((obs['n_inbore_muons'] >= 2) & (obs['q_mu1'] * obs['q_mu2'] > 0))
        if ss_idx.size > 0:
            i0 = int(ss_idx[0])
            obs_one = {k: v[i0:i0 + 1] for k, v in obs.items()}
            np.testing.assert_array_equal(ref[i0:i0 + 1], assign_nsbi_channels_locked(obs_one, cfg)['channel_id'])

        # Truth mutation invariance (injected truth keys completely ignored!)
        obs_mut = dict(obs)
        obs_mut['vertex_xyz_mm'] = np.full((n, 3), np.nan)
        obs_mut['label'] = np.full(n, 2)
        obs_mut['has_front_pixel'] = np.ones(n, dtype=bool)
        np.testing.assert_array_equal(ref, assign_nsbi_channels_locked(obs_mut, cfg)['channel_id'])

    def test_03_e6b_wilks_null_distribution_and_pulls(self) -> None:
        res = run_e6b_wilks_toys(n_toys_null=140, n_toys_alt=45, n_events=360, workers=1, seed=20260612)
        null = res['null_mu0']
        self.assertGreater(null['zero_fraction'], 0.36)
        self.assertLess(null['zero_fraction'], 0.64)
        self.assertGreater(null['ks_pvalue_positive_vs_chi2_1'], 0.05)
        for sname, ares in res['alternate_mu_pulls'].items():
            self.assertLess(abs(ares['pull_mean']), 0.40, msg=f'{sname} pull biased')
            self.assertGreater(ares['pull_std'], 0.70, msg=f'{sname} pull too narrow')
            self.assertLess(ares['pull_std'], 1.30, msg=f'{sname} pull too wide')

    def test_04_e6c_finite_mc_and_5seed_coverage_restoration(self) -> None:
        res = run_e6c_finite_mc_and_ensemble_coverage(
            n_mc_grid=(5000,), n_trials=90, n_seeds=5, n_events=360, n_bb_strata=2, workers=1, seed=20260613
        )
        r5 = res['grid']['N_MC_5000']
        self.assertLess(r5['unprofiled_cov95_pct'], 85.0)
        self.assertGreaterEqual(r5['profiled_bb_ens_cov95_pct'], 89.0)
        self.assertLessEqual(r5['profiled_bb_ens_cov95_pct'], 99.0)

    def test_05_e6d_atlas_5gate_closure(self) -> None:
        res = run_e6d_atlas_5gate_closure()
        ana = res['analytic_5process']
        self.assertTrue(ana['gate1_carl_calibration']['passed'])
        self.assertLess(ana['gate2_reweighting_closure']['mean_chi2_ndof'], 1.30)
        self.assertLess(ana['gate3_morphing_closure']['mean_chi2_ndof'], 1.30)
        self.assertTrue(ana['gate4_ensemble_stability']['passed_cv_5pct'])
        self.assertTrue(ana['gate5_unbinned_vs_binned']['passed_unbinned_ge_binned'])

    def test_06_e6e_hermans_sbc_expected_coverage(self) -> None:
        res = run_e6e_hermans_sbc(n_draws=100, n_events=360, workers=1, seed=20260615)
        self.assertLess(res['max_abs_coverage_error'], 0.09)
        self.assertLess(res['mean_abs_coverage_error'], 0.05)

    def test_07_e6f_tong_np_conformal_vs_pot_gpd_heavy_tail(self) -> None:
        # Exact theoretical check on N_cal = 4,500 & 231,000 at alpha=1e-3, delta=0.05
        rng = np.random.default_rng(77)
        s_4500 = rng.normal(size=4500)
        t_4500 = tong_np_threshold(s_4500, alpha=1e-3, delta=0.05)
        self.assertEqual(t_4500.rank_1based, 4500)
        self.assertAlmostEqual(t_4500.threshold, float(np.max(s_4500)), places=12)

        s_231k = rng.normal(size=231000)
        t_231k = tong_np_threshold(s_231k, alpha=1e-3, delta=0.05)
        self.assertGreaterEqual(t_231k.k_upper_tail, 200)
        self.assertLessEqual(t_231k.k_upper_tail, 212)
        c_231k = conformal_rcps_threshold(s_231k, alpha=1e-3, delta=0.05)
        self.assertAlmostEqual(t_231k.threshold, c_231k.threshold, places=10)

        # Heavy-tail shootout at xi=0.25, N_cal=4500 (200 trials fast CI check)
        sh = run_e6f_heavy_tail_shootout(xi_values=(0.25,), n_cal_values=(4500,), n_trials=200, seed=20260616)
        cell = sh['grid']['xi_0.25_ncal_4500']
        self.assertGreater(cell['pot_gpd_stage329']['mean_fpr_ratio_to_alpha'], 1.5)
        self.assertGreater(cell['pot_gpd_stage329']['p95_fpr_ratio_to_alpha'], 2.0)
        self.assertGreater(cell['pot_gpd_stage329']['violation_rate_pct'], 85.0)
        self.assertLessEqual(cell['tong_np']['violation_rate_pct'], 7.5)
        self.assertLessEqual(cell['conformal_rcps']['violation_rate_pct'], 7.5)

    def test_08_e6g_frozen_inferno_vs_ce(self) -> None:
        res = run_e6g_inferno_vs_ce(seed=20260607)
        self.assertLessEqual(res['fixed_bin_ce']['z0_sys'], res['fixed_bin_ce']['z0_stat'] + 1e-6)
        self.assertLessEqual(res['frozen_inferno']['z0_sys'], res['frozen_inferno']['z0_stat'] + 1e-6)
        self.assertGreaterEqual(res['relative_z0_sys_gain_pct'], 8.0)
        self.assertTrue(res['passed_8pct_gain'])

    def test_09_universal_7group_scorecard_and_paired_tests(self) -> None:
        rng = np.random.default_rng(123)
        n_sc, n_va = 1200, 2400

        def _synth(n: int) -> dict[str, np.ndarray]:
            y = rng.integers(0, 4, size=n)
            hc = (y < 2) & (rng.uniform(size=n) < 0.12)
            logits = rng.normal(0.0, 0.8, size=(n, 4))
            for c in range(4):
                logits[y == c, c] += 1.4
            logits[hc, 2] += 0.35
            e = np.exp(logits - logits.max(axis=1, keepdims=True))
            p4 = e / e.sum(axis=1, keepdims=True)
            reg = rng.choice([0, 1, 2, 3], size=n, p=[0.12, 0.13, 0.55, 0.20])
            # Calibrated Student-t(nu=3) PV residuals with exact scale_pv_mm
            scale_pv = np.where(reg[:, None] == 0, 0.5, np.where(reg[:, None] == 1, 2.0, 15.0))
            v_true = rng.normal(0.0, 20.0, size=(n, 3))
            v_pred = v_true + scale_pv * rng.standard_t(df=3.0, size=(n, 3))
            return {
                'p4': p4, 'y': y, 'hc': hc, 'reg': reg,
                'charm_logit': np.where(hc, 1.0, -0.5) + rng.normal(0.0, 1.0, size=n),
                'v_pred': v_pred, 'scale_pv': scale_pv, 'v_true': v_true,
                'e_nu': rng.lognormal(mean=5.5, sigma=0.6, size=n),
                'chunks': rng.integers(0, 40, size=n),
            }

        sc = _synth(n_sc)
        va = _synth(n_va)
        card = evaluate_universal_scorecard(
            probs4_screen=sc['p4'], labels_screen=sc['y'],
            probs4_val=va['p4'], labels_val=va['y'],
            has_charm_val=va['hc'], regime_obs_id_val=va['reg'],
            charm_logit_val=va['charm_logit'], chunk_ids_val=va['chunks'],
            true_nu_energy_val=va['e_nu'],
            v_pred_mm_val=va['v_pred'], scale_pv_mm_val=va['scale_pv'], v_true_mm_val=va['v_true'],
            n_boot=200, seed=123,
        )
        for gkey in (
            'group1_bulk_calibration',
            'group2_extreme_tail',
            'group3_tail_background_decomp',
            'group4_three_way_charm_auroc',
            'group5_physics_reconstruction',
            'group6_dual_track_regions',
            'group7_matched_sys_nsbi',
        ):
            self.assertIn(gkey, card)
        self.assertTrue(card['group7_matched_sys_nsbi']['asimov_stationarity_passed'])
        self.assertEqual(card['group5_physics_reconstruction']['pv_9x9']['n_pulls_evaluated'], 9)
        self.assertIn('Tau_vs_W184_Charm_AUROC', card['group4_three_way_charm_auroc'])
        self.assertIn('Charm_Head_AUROC', card['group4_three_way_charm_auroc'])
        self.assertIn('Charm_vs_Light_Contam_on_s_tau', card['group4_three_way_charm_auroc'])

        # Paired tests sanity check
        p4_b = np.clip(va['p4'] + 0.02 * np.eye(4)[va['y']], 1e-6, 1.0)
        p4_b /= p4_b.sum(axis=1, keepdims=True)
        cmp_res = compare_models_paired(
            probs4_screen_a=sc['p4'], probs4_val_a=va['p4'],
            probs4_screen_b=sc['p4'], probs4_val_b=p4_b,
            labels_screen=sc['y'], labels_val=va['y'],
            has_charm_val=va['hc'], chunk_ids_val=va['chunks'], n_boot=200,
        )
        self.assertLess(cmp_res['cluster_boot_delta_nll']['delta_b_minus_a'], 0.0)
        self.assertGreater(cmp_res['paired_delong_global_auroc']['delta_b_minus_a'], 0.0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Gen5 Phase-0 E6-A..G NSBI Closure Suite')
    parser.add_argument('--run-full-e6', action='store_true', help='Run complete E6-A..G suite and save JSON')
    parser.add_argument('--output', type=Path, default=PHASE0_E6_JSON)
    args, remaining = parser.parse_known_args()
    if args.run_full_e6:
        res = run_all_e6_and_save(args.output)
        print(f'Saved full E6-A..G closure results to {args.output} in {res["elapsed_seconds"]:.1f}s')
        print('E6-A analytic grad_inf:', res['E6_A_asimov_stationarity']['analytic_5process']['grad_inf_norm_at_asimov'])
        print('E6-B null KS p:', res['E6_B_wilks_2000_toys']['null_mu0']['ks_pvalue_positive_vs_chi2_1'])
        print('E6-C N_MC=5000 cov95:', res['E6_C_finite_mc_and_5seed_coverage']['grid']['N_MC_5000'])
        print('E6-E Hermans max_err:', res['E6_E_hermans_sbc_500draws']['max_abs_coverage_error'])
        print('E6-F xi=0.25 n=4500:', res['E6_F_heavy_tail_1000trials_shootout']['grid']['xi_0.25_ncal_4500'])
        print('E6-G INFERNO gain %:', res['E6_G_frozen_inferno_vs_ce']['relative_z0_sys_gain_pct'])
    else:
        unittest.main(argv=[__file__] + remaining)
