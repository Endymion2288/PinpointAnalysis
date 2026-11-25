"""Universal 7-Group Gen5 Evaluation Scorecard.

Enforces ALL Phase-0 statistical integrity & anti-leakage rules (Deliverable E Section E.0.3):
  1. Symmetric Dev-Screen temperature calibration on EVERY compared model.
  2. Rare-tau extreme-tail ordering (10%, 5%, 1%, 0.1% FPR) with exact Clopper-Pearson 95%
     FPR CIs, chunk-cluster bootstrap 95% TPR CIs (B = 2,000), and Tong NP (delta=0.05) + Conformal RC.
  3. Exact 5-process tail background composition (eCC-light, eCC-charm, muCC-light, muCC-charm, NC)
     and median E_nu inside Top-1% and Top-0.1% FPs.
  4. Explicit 3-way disambiguated Charm AUROCs:
       (i)   Tau_vs_W184_Charm_AUROC    (y==2 vs y!=2 & charm & W184 on s_tau)
       (ii)  Charm_Head_AUROC           (charm_flag vs charm_logit on y!=2)
       (iii) Charm_vs_Light_Contam_on_s_tau (charm_flag vs s_tau on y!=2 & W184)
  5. Physics reconstruction: regional PV d_xy / |d_z| / signed d_z medians & 9/9 Student-t(nu=3)
     pull widths ([0.85, 1.15] gate), plus optional kinematic |err(p_T)| / |err(p_z)|/p_z / NOMAD.
  6. Dual-Track regional slices: Full-Target AND Front30_obs, Interm150_obs, ScintOnly_obs, InBore-Muon_obs.
  7. Matched-systematics 4-channel + CR profile-likelihood NSBI Z0^sys (vs 1-channel global NSBI)
     and standardized paired significance tests (McNemar exact, DeLong, chunk-cluster bootstrap).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax

from analysis.flavour.gen5.nsbi_atlas import (
    NSBISystematicsConfig,
    PROCESS_NAMES,
    ProcessFactorizedNSBI,
    REGIME_NAMES,
    assign_nsbi_channels_locked,
    compute_physical_process_weights,
    fit_locked_router_config,
    labels_to_process_index,
    ratios_from_posteriors,
)
from analysis.flavour.gen5.tail_conformal_np import (
    chunk_cluster_bootstrap_rate,
    chunk_cluster_paired_bootstrap_diff,
    conformal_risk_control_threshold,
    delong_auroc_variance,
    ht_fpr_and_variance,
    ht_weighted_roc_metrics,
    paired_delong_test,
    paired_mcnemar_exact,
    tong_np_threshold,
    weighted_upper_tail_threshold,
)


STUDENT_T3_Q68: float = 1.1969


# ===========================================================================
# 1. Symmetric Dev-Screen Temperature Calibration & Canonical Score
# ===========================================================================
def _probs_to_log_probs(probs4: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(probs4, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    return np.log(p)


def fit_temperature_scaling(
    probs4_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    weights_screen: np.ndarray | None = None,
    t_bounds: tuple[float, float] = (0.15, 10.0),
) -> float:
    """Fit single scalar temperature T > 0 minimizing weighted 4-class NLL strictly on Dev-Screen."""
    log_p = _probs_to_log_probs(probs4_screen)
    y = np.asarray(labels_screen, dtype=np.int64).reshape(-1)
    n = y.size
    if n == 0:
        return 1.0
    w = np.ones(n, dtype=np.float64) if weights_screen is None else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(-1), 0.0)
    w_sum = max(float(w.sum()), 1e-30)
    idx = np.arange(n)

    def _nll(temp: float) -> float:
        scaled = log_p / float(temp)
        p_cal = np.clip(softmax(scaled, axis=-1), 1e-15, 1.0)
        return float(-np.sum(w * np.log(p_cal[idx, y])) / w_sum)

    res = minimize_scalar(_nll, bounds=t_bounds, method='bounded', options={'xatol': 1e-5})
    return float(res.x) if res.success else 1.0


def apply_temperature_scaling(probs4: np.ndarray, temperature: float) -> np.ndarray:
    """Apply locked Dev-Screen scalar temperature T to 4-class probabilities."""
    log_p = _probs_to_log_probs(probs4)
    p_cal = softmax(log_p / max(float(temperature), 1e-6), axis=-1)
    return np.clip(p_cal, 1e-12, 1.0)


def canonical_tau_score(probs4: np.ndarray) -> np.ndarray:
    """Canonical Neyman-Pearson log-odds score S_tau = log(p_tau / (p_e + p_mu + p_nc))."""
    p = np.clip(np.asarray(probs4, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    p_tau = np.clip(p[:, 2], 1e-12, 1.0 - 1e-12)
    p_bg = np.clip(p[:, 0] + p[:, 1] + p[:, 3], 1e-12, 1.0)
    return np.log(p_tau) - np.log(p_bg)


# ===========================================================================
# 2. Group 1 (Bulk Calibration), Group 3 (Tail Comp), Group 4 (3-Way Charm), Group 5 (PV)
# ===========================================================================
def compute_bulk_calibration_metrics(
    probs4_cal: np.ndarray,
    labels: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_ece_bins: int = 15,
) -> dict[str, float]:
    """Compute BA4, weighted & unweighted NLL, 15-bin ECE, and multiclass Brier score."""
    p = np.clip(np.asarray(probs4_cal, dtype=np.float64), 1e-12, 1.0)
    p = p / np.sum(p, axis=-1, keepdims=True)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = y.size
    if n == 0:
        return {'ba4': 0.0, 'nll': float('nan'), 'nll_unweighted': float('nan'), 'ece_15bin': float('nan'), 'brier': float('nan')}

    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    w_sum = max(float(w.sum()), 1e-30)

    pred = np.argmax(p, axis=-1)
    recalls = []
    for c in range(4):
        mc = y == c
        if np.any(mc):
            recalls.append(float(np.mean(pred[mc] == c)))
    ba4 = float(np.mean(recalls)) if recalls else 0.0

    idx = np.arange(n)
    nll_ev = -np.log(p[idx, y])
    nll_w = float(np.sum(w * nll_ev) / w_sum)
    nll_u = float(np.mean(nll_ev))

    onehot = np.zeros_like(p)
    onehot[idx, y] = 1.0
    brier = float(np.sum(w * np.sum((p - onehot) ** 2, axis=-1)) / w_sum)

    conf = np.max(p, axis=-1)
    correct = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_ece_bins) + 1)
    ece = 0.0
    for b in range(int(n_ece_bins)):
        if b == int(n_ece_bins) - 1:
            bm = (conf >= edges[b]) & (conf <= edges[b + 1])
        else:
            bm = (conf >= edges[b]) & (conf < edges[b + 1])
        if np.any(bm):
            wb = float(np.sum(w[bm]))
            if wb > 0.0:
                acc_b = float(np.sum(w[bm] * correct[bm]) / wb)
                conf_b = float(np.sum(w[bm] * conf[bm]) / wb)
                ece += (wb / w_sum) * abs(acc_b - conf_b)

    return {
        'ba4': ba4,
        'ba4_pct': ba4 * 100.0,
        'nll': nll_w,
        'nll_unweighted': nll_u,
        'ece_15bin': float(ece),
        'brier': brier,
    }


def compute_tail_background_decomposition(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    has_charm: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    true_nu_energy_gev: np.ndarray | None = None,
    thresholds: Mapping[float, float] | None = None,
    fpr_targets: Sequence[float] = (0.01, 0.001),
) -> dict[str, Any]:
    """Decompose Top-1% and Top-0.1% background FPs into exact 5 physical processes + median E_nu."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    proc = labels_to_process_index(y, has_charm)
    n = y.size
    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    ev_e = None if true_nu_energy_gev is None else np.asarray(true_nu_energy_gev, dtype=np.float64).reshape(-1)

    m_bg = y != 2
    out: dict[str, Any] = {}
    for af in fpr_targets:
        af_f = float(af)
        key = f'top_{af_f * 100.0:g}pct'
        if thresholds is not None and af_f in thresholds:
            thr = float(thresholds[af_f])
        else:
            thr = weighted_upper_tail_threshold(s[m_bg], af_f, weights_bg=w[m_bg])
        fp = m_bg & (s > thr)
        w_fp_tot = float(w[fp].sum())
        shares: dict[str, float] = {}
        raw_counts: dict[str, int] = {}
        for k, pname in enumerate(PROCESS_NAMES):
            mk = fp & (proc == k)
            raw_counts[pname] = int(np.sum(mk))
            shares[pname] = float(w[mk].sum() / w_fp_tot) if w_fp_tot > 0.0 else 0.0
        med_e = float(np.median(ev_e[fp])) if (ev_e is not None and np.any(fp)) else None
        out[key] = {
            'target_fpr': af_f,
            'threshold': thr,
            'n_fp_raw': int(np.sum(fp)),
            'process_shares': shares,
            'process_raw_counts': raw_counts,
            'median_E_nu_GeV': med_e,
        }
    return out


def compute_three_way_charm_aurocs(
    tau_score: np.ndarray,
    labels: np.ndarray,
    has_charm: np.ndarray,
    *,
    is_w184: np.ndarray | None = None,
    charm_logit: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute all 3 explicitly disambiguated Charm AUROCs with DeLong standard errors."""
    s = np.asarray(tau_score, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    hc = np.asarray(has_charm, dtype=bool).reshape(-1)
    w74 = np.ones(y.size, dtype=bool) if is_w184 is None else np.asarray(is_w184, dtype=bool).reshape(-1)

    # 1. True Tau_vs_W184_Charm_AUROC: y==2 vs (y!=2 & hc & W184) on s_tau
    m1_pos = y == 2
    m1_neg = (y != 2) & hc & w74
    m1 = m1_pos | m1_neg
    res1 = delong_auroc_variance(s[m1], m1_pos[m1].astype(np.int64)) if (np.sum(m1_pos) >= 2 and np.sum(m1_neg) >= 2) else {'auroc': float('nan'), 'se': float('nan'), 'n_pos': int(np.sum(m1_pos)), 'n_neg': int(np.sum(m1_neg))}

    # 2. Charm_Head_AUROC: charm_flag vs charm_logit on y!=2 (and W184 subset)
    res2: dict[str, Any] | None = None
    if charm_logit is not None:
        cl = np.asarray(charm_logit, dtype=np.float64).reshape(-1)
        m2 = (y != 2) & w74
        y2 = hc[m2].astype(np.int64)
        res2 = delong_auroc_variance(cl[m2], y2) if (np.sum(y2 == 1) >= 2 and np.sum(y2 == 0) >= 2) else {'auroc': float('nan'), 'se': float('nan'), 'n_pos': int(np.sum(y2 == 1)), 'n_neg': int(np.sum(y2 == 0))}

    # 3. Charm_vs_Light_Contam_on_s_tau (Stage 329 legacy diagnostic — explicitly disambiguated!)
    m3 = (y != 2) & w74
    y3 = hc[m3].astype(np.int64)
    res3 = delong_auroc_variance(s[m3], y3) if (np.sum(y3 == 1) >= 2 and np.sum(y3 == 0) >= 2) else {'auroc': float('nan'), 'se': float('nan'), 'n_pos': int(np.sum(y3 == 1)), 'n_neg': int(np.sum(y3 == 0))}

    return {
        'Tau_vs_W184_Charm_AUROC': res1,
        'Charm_Head_AUROC': res2,
        'Charm_vs_Light_Contam_on_s_tau': res3,
    }


def compute_regional_pv_pulls_9x9(
    v_pred_mm: np.ndarray,
    scale_pv_mm: np.ndarray,
    v_true_mm: np.ndarray,
    regime_obs_id: np.ndarray,
    *,
    vertex_valid: np.ndarray | None = None,
    pull_band: tuple[float, float] = (0.85, 1.15),
) -> dict[str, Any]:
    """Compute PV median d_xy / |d_z| / signed d_z and 9/9 Student-t(nu=3) pull widths."""
    vp = np.asarray(v_pred_mm, dtype=np.float64)
    sp = np.maximum(np.asarray(scale_pv_mm, dtype=np.float64), 1e-4)
    vt = np.asarray(v_true_mm, dtype=np.float64)
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
    valid = np.ones(reg.size, dtype=bool) if vertex_valid is None else (np.asarray(vertex_valid).reshape(-1) > 0)

    out_regions: dict[str, Any] = {}
    n_in_band = 0
    n_cells_eval = 0

    # 3 primary vertexing spatial regimes x 3 axes = 9 cells
    for r_id in (0, 1, 2):
        rname = REGIME_NAMES[r_id]
        m = valid & (reg == r_id)
        if not np.any(m):
            out_regions[rname] = {'n_events': 0, 'evaluated': False}
            continue
        diff = vp[m] - vt[m]
        d_xy = np.hypot(diff[:, 0], diff[:, 1])
        norm_pull = np.abs(diff) / (sp[m] * STUDENT_T3_Q68)
        p68 = np.quantile(norm_pull, 0.6827, axis=0)
        in_b = [(pull_band[0] <= float(p68[ax]) <= pull_band[1]) for ax in range(3)]
        n_in_band += int(sum(in_b))
        n_cells_eval += 3
        out_regions[rname] = {
            'n_events': int(np.sum(m)),
            'evaluated': True,
            'median_d_xy_mm': float(np.median(d_xy)),
            'median_abs_dz_mm': float(np.median(np.abs(diff[:, 2]))),
            'median_signed_dz_mm': float(np.median(diff[:, 2])),
            'student_t3_p68_pull_xyz': [float(x) for x in p68],
            'in_band_xyz': in_b,
        }

    return {
        'regions': out_regions,
        'n_pulls_in_band': int(n_in_band),
        'n_pulls_evaluated': int(n_cells_eval),
        'pull_band': [float(pull_band[0]), float(pull_band[1])],
        'passed_9_of_9': bool(n_cells_eval == 9 and n_in_band == 9),
    }


# ===========================================================================
# 3. Universal 7-Group Scorecard Evaluator
# ===========================================================================
def evaluate_universal_scorecard(
    *,
    probs4_screen: np.ndarray,
    labels_screen: np.ndarray,
    probs4_val: np.ndarray,
    labels_val: np.ndarray,
    has_charm_val: np.ndarray,
    regime_obs_id_val: np.ndarray,
    tau_score_screen: np.ndarray | None = None,
    tau_score_val: np.ndarray | None = None,
    charm_logit_val: np.ndarray | None = None,
    is_w184_val: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    weights_val: np.ndarray | None = None,
    chunk_ids_val: np.ndarray | None = None,
    true_nu_energy_val: np.ndarray | None = None,
    v_pred_mm_val: np.ndarray | None = None,
    scale_pv_mm_val: np.ndarray | None = None,
    v_true_mm_val: np.ndarray | None = None,
    vertex_valid_val: np.ndarray | None = None,
    kin_err_pt_gev_val: np.ndarray | None = None,
    kin_rel_err_pz_val: np.ndarray | None = None,
    nomad_cos_phi_err_val: np.ndarray | None = None,
    log_ratios_val: np.ndarray | None = None,
    nsbi_obs_screen: Mapping[str, Any] | None = None,
    nsbi_obs_val: Mapping[str, Any] | None = None,
    syst_cfg: NSBISystematicsConfig | None = None,
    n_boot: int = 2000,
    seed: int = 2026331,
) -> dict[str, Any]:
    """Compute complete standardized 7-group Gen5 scorecard with symmetric Dev-Screen calibration."""
    y_sc = np.asarray(labels_screen, dtype=np.int64).reshape(-1)
    y_va = np.asarray(labels_val, dtype=np.int64).reshape(-1)
    hc_va = np.asarray(has_charm_val, dtype=bool).reshape(-1)
    reg_va = np.asarray(regime_obs_id_val, dtype=np.int64).reshape(-1)
    n_va = y_va.size

    # Symmetric Dev-Screen temperature calibration (never bypassed!)
    temp_T = fit_temperature_scaling(probs4_screen, y_sc, weights_screen=weights_screen)
    p4_sc_cal = apply_temperature_scaling(probs4_screen, temp_T)
    p4_va_cal = apply_temperature_scaling(probs4_val, temp_T)

    s_sc = canonical_tau_score(p4_sc_cal) if tau_score_screen is None else np.asarray(tau_score_screen, dtype=np.float64).reshape(-1)
    s_va = canonical_tau_score(p4_va_cal) if tau_score_val is None else np.asarray(tau_score_val, dtype=np.float64).reshape(-1)

    w_sc = compute_physical_process_weights(y_sc, total_events=180000.0, tau_fraction=0.003) if weights_screen is None else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(-1), 0.0)
    w_va = compute_physical_process_weights(y_va, hc_va, total_events=180000.0, tau_fraction=0.003) if weights_val is None else np.maximum(np.asarray(weights_val, dtype=np.float64).reshape(-1), 0.0)
    chunks = np.arange(n_va, dtype=np.int64) if chunk_ids_val is None else np.asarray(chunk_ids_val).reshape(-1)

    # Group 1: 4-Class Bulk Calibration
    g1 = compute_bulk_calibration_metrics(p4_va_cal, y_va, weights=w_va)
    g1['dev_screen_temperature_T'] = float(temp_T)

    # Group 2: Rare-tau Extreme-Tail Ordering (locked Dev-Screen thresholds + Tong NP + Conformal + Cluster Bootstrap)
    fpr_targets = (0.10, 0.05, 0.01, 0.001)
    bg_sc = y_sc != 2
    locked_emp_thrs: dict[float, float] = {}
    tong_certs: dict[str, Any] = {}
    conformal_certs: dict[str, Any] = {}
    m_sig_va = y_va == 2
    m_bg_va = ~m_sig_va

    for af in fpr_targets:
        locked_emp_thrs[af] = weighted_upper_tail_threshold(s_sc[bg_sc], af, weights_bg=w_sc[bg_sc])
        t_res = tong_np_threshold(s_sc[bg_sc], alpha=af, delta=0.05, weights=None if weights_screen is None else w_sc[bg_sc])
        c_res = conformal_risk_control_threshold(s_sc[bg_sc], alpha=af)

        t_tpr = ht_fpr_and_variance(s_va[m_sig_va], t_res.threshold, weights_bg=w_va[m_sig_va])
        t_fpr = ht_fpr_and_variance(s_va[m_bg_va], t_res.threshold, weights_bg=w_va[m_bg_va])
        c_tpr = ht_fpr_and_variance(s_va[m_sig_va], c_res.threshold, weights_bg=w_va[m_sig_va])
        c_fpr = ht_fpr_and_variance(s_va[m_bg_va], c_res.threshold, weights_bg=w_va[m_bg_va])

        tong_certs[f'{af:.4g}'] = {
            **t_res.to_dict(),
            'val_tpr': float(t_tpr['fpr']),
            'val_tpr_pct': float(t_tpr['fpr'] * 100.0),
            'val_fpr': float(t_fpr['fpr']),
            'val_fpr_ci95': [float(t_fpr['ci95_low']), float(t_fpr['ci95_high'])],
        }
        conformal_certs[f'{af:.4g}'] = {
            **c_res.to_dict(),
            'val_tpr': float(c_tpr['fpr']),
            'val_tpr_pct': float(c_tpr['fpr'] * 100.0),
            'val_fpr': float(c_fpr['fpr']),
        }

    g2 = ht_weighted_roc_metrics(s_va, y_va, fpr_targets=fpr_targets, weights=w_va, thresholds=locked_emp_thrs)
    # Attach chunk-cluster bootstrap 95% TPR CIs
    for af in fpr_targets:
        key = f'{af:.4g}'
        thr = locked_emp_thrs[af]
        boot = chunk_cluster_bootstrap_rate(
            (s_va[m_sig_va] > thr).astype(np.float64),
            chunks[m_sig_va],
            weights=w_va[m_sig_va],
            n_boot=n_boot,
            seed=seed,
        )
        g2['operating_points'][key]['tpr_cluster_boot_se'] = float(boot['se'])
        g2['operating_points'][key]['tpr_cluster_boot_ci95'] = [float(boot['ci95_low']), float(boot['ci95_high'])]
    g2['global_tau_auroc'] = delong_auroc_variance(s_va, m_sig_va.astype(np.int64))
    g2['tong_np_delta005'] = tong_certs
    g2['conformal_crc'] = conformal_certs

    # Group 3: Tail Background Decomposition
    g3 = compute_tail_background_decomposition(
        s_va, y_va, has_charm=hc_va, weights=w_va,
        true_nu_energy_gev=true_nu_energy_val, thresholds=locked_emp_thrs, fpr_targets=(0.01, 0.001),
    )

    # Group 4: 3-Way Disambiguated Charm AUROCs
    g4 = compute_three_way_charm_aurocs(s_va, y_va, hc_va, is_w184=is_w184_val, charm_logit=charm_logit_val)

    # Group 5: Physics Reconstruction (PV 9/9 Student-t pulls + optional kinematics)
    g5: dict[str, Any] = {}
    if v_pred_mm_val is not None and scale_pv_mm_val is not None and v_true_mm_val is not None:
        g5['pv_9x9'] = compute_regional_pv_pulls_9x9(
            v_pred_mm_val, scale_pv_mm_val, v_true_mm_val, reg_va, vertex_valid=vertex_valid_val
        )
    if kin_err_pt_gev_val is not None:
        g5['median_abs_err_pt_GeV'] = float(np.median(np.abs(np.asarray(kin_err_pt_gev_val, dtype=np.float64))))
    if kin_rel_err_pz_val is not None:
        g5['median_rel_err_pz'] = float(np.median(np.abs(np.asarray(kin_rel_err_pz_val, dtype=np.float64))))
    if nomad_cos_phi_err_val is not None:
        g5['median_abs_err_nomad_cos_phi'] = float(np.median(np.abs(np.asarray(nomad_cos_phi_err_val, dtype=np.float64))))

    # Group 6: Dual-Track Regional Slices (Full-Target + 4 Observable Regimes)
    g6: dict[str, Any] = {
        'Full-Target': {
            'n_events': int(n_va),
            'ba4_pct': g1['ba4_pct'],
            'nll': g1['nll'],
            'tau_at_1pct_fpr_pct': g2['operating_points']['0.01']['tpr_pct'],
            'tau_at_0p1pct_fpr_pct': g2['operating_points']['0.001']['tpr_pct'],
            'Tau_vs_W184_Charm_AUROC': g4['Tau_vs_W184_Charm_AUROC']['auroc'],
        }
    }
    for r_id, rname in enumerate(REGIME_NAMES):
        rm = reg_va == r_id
        if int(np.sum(rm & m_sig_va)) < 5 or int(np.sum(rm & m_bg_va)) < 20:
            g6[rname] = {'n_events': int(np.sum(rm)), 'evaluated': False}
            continue
        bulk_r = compute_bulk_calibration_metrics(p4_va_cal[rm], y_va[rm], weights=w_va[rm])
        roc_r = ht_weighted_roc_metrics(s_va[rm], y_va[rm], fpr_targets=(0.01, 0.001), weights=w_va[rm])
        ch_r = compute_three_way_charm_aurocs(
            s_va[rm], y_va[rm], hc_va[rm],
            is_w184=None if is_w184_val is None else np.asarray(is_w184_val, dtype=bool)[rm],
            charm_logit=None if charm_logit_val is None else np.asarray(charm_logit_val, dtype=np.float64)[rm],
        )
        g6[rname] = {
            'n_events': int(np.sum(rm)),
            'n_tau': int(np.sum(rm & m_sig_va)),
            'n_bg': int(np.sum(rm & m_bg_va)),
            'evaluated': True,
            'ba4_pct': bulk_r['ba4_pct'],
            'nll': bulk_r['nll'],
            'tau_at_1pct_fpr_pct': roc_r['operating_points']['0.01']['tpr_pct'],
            'tau_at_0p1pct_fpr_pct': roc_r['operating_points']['0.001']['tpr_pct'],
            'Tau_vs_W184_Charm_AUROC': ch_r['Tau_vs_W184_Charm_AUROC']['auroc'],
            'Charm_Head_AUROC': None if ch_r['Charm_Head_AUROC'] is None else ch_r['Charm_Head_AUROC']['auroc'],
            'Charm_vs_Light_Contam_on_s_tau': ch_r['Charm_vs_Light_Contam_on_s_tau']['auroc'],
        }

    # Group 7: Matched-Systematics Process-Factorized NSBI Z0^sys (4-Regime+CR vs 1-Channel Global)
    g_ratios = log_ratios_val if log_ratios_val is not None else ratios_from_posteriors(
        probs4=p4_va_cal,
        charm_prob=None if charm_logit_val is None else (1.0 / (1.0 + np.exp(-np.clip(charm_logit_val, -20.0, 20.0)))),
    )
    if nsbi_obs_val is not None and nsbi_obs_screen is not None:
        r_cfg = fit_locked_router_config(nsbi_obs_screen)
        routed = assign_nsbi_channels_locked(nsbi_obs_val, r_cfg)
        ch_4 = routed['channel_id']
        routing_counts = routed['counts']
    else:
        ch_4 = np.clip(reg_va, 0, 3)
        routing_counts = {REGIME_NAMES[i]: int(np.sum(ch_4 == i)) for i in range(4)}

    scfg = syst_cfg or NSBISystematicsConfig()
    eng_4ch = ProcessFactorizedNSBI(g_ratios, ch_4, y_va, has_charm=hc_va, event_weights=w_va, syst_cfg=scfg)
    res_4ch = eng_4ch.discovery_test()
    stat_4ch = eng_4ch.asimov_stationarity_check()

    ch_1 = np.zeros(n_va, dtype=np.int64)
    eng_1ch = ProcessFactorizedNSBI(g_ratios, ch_1, y_va, has_charm=hc_va, event_weights=w_va, syst_cfg=scfg)
    res_1ch = eng_1ch.discovery_test()

    g7 = {
        'routing_counts': routing_counts,
        'z0_sys_4regime_plus_cr': float(res_4ch['z0']),
        'z0_sys_1ch_global': float(res_1ch['z0']),
        'z0_4ch_over_1ch_gain_pct': float((res_4ch['z0'] - res_1ch['z0']) / max(res_1ch['z0'], 1e-9) * 100.0),
        'asimov_grad_inf_norm': float(stat_4ch['grad_inf_norm']),
        'asimov_stationarity_passed': bool(stat_4ch['passed_1e9']),
        'expected_sr_signal': float(res_4ch['expected_sr_signal']),
        'expected_sr_background': float(res_4ch['expected_sr_background']),
        'expected_cr_background': float(res_4ch['expected_cr_background']),
    }

    return {
        'group1_bulk_calibration': g1,
        'group2_extreme_tail': g2,
        'group3_tail_background_decomp': g3,
        'group4_three_way_charm_auroc': g4,
        'group5_physics_reconstruction': g5,
        'group6_dual_track_regions': g6,
        'group7_matched_sys_nsbi': g7,
    }


def compare_models_paired(
    *,
    probs4_screen_a: np.ndarray,
    probs4_val_a: np.ndarray,
    probs4_screen_b: np.ndarray,
    probs4_val_b: np.ndarray,
    labels_screen: np.ndarray,
    labels_val: np.ndarray,
    has_charm_val: np.ndarray,
    is_w184_val: np.ndarray | None = None,
    chunk_ids_val: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    weights_val: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 2026331,
) -> dict[str, Any]:
    """Standardized paired statistical comparison (McNemar exact, DeLong, chunk-cluster bootstrap)."""
    y_sc = np.asarray(labels_screen, dtype=np.int64).reshape(-1)
    y_va = np.asarray(labels_val, dtype=np.int64).reshape(-1)
    hc_va = np.asarray(has_charm_val, dtype=bool).reshape(-1)
    w74 = np.ones(y_va.size, dtype=bool) if is_w184_val is None else np.asarray(is_w184_val, dtype=bool).reshape(-1)
    chunks = np.arange(y_va.size, dtype=np.int64) if chunk_ids_val is None else np.asarray(chunk_ids_val).reshape(-1)

    t_a = fit_temperature_scaling(probs4_screen_a, y_sc, weights_screen=weights_screen)
    t_b = fit_temperature_scaling(probs4_screen_b, y_sc, weights_screen=weights_screen)
    pa_sc = apply_temperature_scaling(probs4_screen_a, t_a)
    pb_sc = apply_temperature_scaling(probs4_screen_b, t_b)
    pa_va = apply_temperature_scaling(probs4_val_a, t_a)
    pb_va = apply_temperature_scaling(probs4_val_b, t_b)

    sa_sc, sb_sc = canonical_tau_score(pa_sc), canonical_tau_score(pb_sc)
    sa_va, sb_va = canonical_tau_score(pa_va), canonical_tau_score(pb_va)

    bg_sc = y_sc != 2
    sig_va = y_va == 2
    idx = np.arange(y_va.size)
    nll_a = -np.log(np.clip(pa_va[idx, y_va], 1e-12, 1.0))
    nll_b = -np.log(np.clip(pb_va[idx, y_va], 1e-12, 1.0))

    mcnemar_out: dict[str, Any] = {}
    for af in (0.01, 0.001):
        w_sc_bg = None if weights_screen is None else np.asarray(weights_screen, dtype=np.float64)[bg_sc]
        thr_a = weighted_upper_tail_threshold(sa_sc[bg_sc], af, weights_bg=w_sc_bg)
        thr_b = weighted_upper_tail_threshold(sb_sc[bg_sc], af, weights_bg=w_sc_bg)
        mcnemar_out[f'fpr_{af:g}'] = paired_mcnemar_exact(sa_va[sig_va] > thr_a, sb_va[sig_va] > thr_b)

    m_ch = sig_va | ((~sig_va) & hc_va & w74)
    delong_charm = paired_delong_test(sa_va[m_ch], sb_va[m_ch], sig_va[m_ch].astype(np.int64))
    delong_global = paired_delong_test(sa_va, sb_va, sig_va.astype(np.int64))
    boot_nll = chunk_cluster_paired_bootstrap_diff(nll_a, nll_b, chunks, weights=weights_val, n_boot=n_boot, seed=seed)

    return {
        'temp_a': float(t_a),
        'temp_b': float(t_b),
        'paired_mcnemar_tpr': mcnemar_out,
        'paired_delong_global_auroc': delong_global,
        'paired_delong_tau_vs_w184_charm': delong_charm,
        'cluster_boot_delta_nll': boot_nll,
    }
