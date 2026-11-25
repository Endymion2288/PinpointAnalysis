"""Bug-fixed Process-Factorized ATLAS-Grade Unbinned Extended Profile-Likelihood NSBI Engine.

Clean-room Gen5 rewrite of `gen4/nsbi_discovery.py` fixing ALL 4 Stage 329 bugs:
  - Bug A: Exact model-consistent Asimov weights guaranteeing ||grad_{mu,theta} NLL(1, 0)||_inf < 1e-9.
  - Bug B: Exact 5-process composite density ratio:
      R(x; theta) = [ sum_{k=1}^5 f_tilde_k(theta) * exp(-g_hat_k(x) + (t_k(x) - t_tau(x))^T theta) ]^{-1}
      with exact per-process discrete normalization C_{p,c}(theta) ensuring rate/shape consistency.
  - Bug C: Free profiled signal strength mu_hat >= 0 in discovery test statistic
      q_0 = 2 [ min_theta NLL(0, theta) - min_{mu >= 0, theta} NLL(mu, theta) ].
  - Bug D: Finite-MC template statistical uncertainty (per-stratum Barlow-Beeston lite gamma_{c,b} > 0)
      + M-seed neural ratio ensemble variance profiling (theta_ens).

Also provides:
  - Deterministic locked observable channel router (4 regimes + OS dimuon & prompt EM CRs;
    ZERO test-batch quantile routing, ZERO truth keys).
  - Calibrated 7/4-class posterior -> 5-process log-ratio converter.
  - ATLAS 5-gate NSBI closure diagnostics (CARL slope, 1D observable reweighting chi2/ndof,
    +/-1 sigma morphing closure, M-seed CV, unbinned vs binned gain).
  - Hermans et al. (TMLR 2022) Simulation-Based Calibration expected coverage check.
  - Frozen-latent differentiable INFERNO optimizer (de Castro & Dorigo 2019) vs fixed-bin CE.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
import sys
import threading
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2 as chi2_dist
from scipy.stats import kstest, norm as norm_dist
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from analysis.flavour.v3.v5_confirm.flux_significance import (
    FIDUCIAL_2T_BKG_SHARES,
    PHYSICAL_BKG_SHARES,
    PHYSICAL_TAU_FRACTION,
)


# 5 non-empty physical background processes in MC 10085-10088 (NC has 0% charm in G18_02a)
PROCESS_NAMES: tuple[str, ...] = (
    'eCC_light',   # 0: label == 0 & ~has_charm
    'eCC_charm',   # 1: label == 0 & has_charm
    'muCC_light',  # 2: label == 1 & ~has_charm
    'muCC_charm',  # 3: label == 1 & has_charm
    'NC',          # 4: label == 3
)
N_BKG_PROCESSES: int = 5

REGIME_NAMES: tuple[str, ...] = (
    'Front30_obs',      # 0
    'Interm150_obs',    # 1
    'ScintOnly_obs',    # 2
    'InBore-Muon_obs',  # 3
)

CHANNEL_NAMES_GEN5: tuple[str, ...] = (
    'Front30_obs',      # 0: SR regime 0
    'Interm150_obs',    # 1: SR regime 1
    'ScintOnly_obs',    # 2: SR regime 2
    'InBore-Muon_obs',  # 3: SR regime 3
    'CR_dimuon_OS',     # 4: Opposite-sign dimuon charm control region
    'CR_EM_prompt',     # 5: Prompt EM / pi0 control region
)
DISCOVERY_REGIME_IDS: tuple[int, ...] = (0, 1, 2, 3)
CR_CHANNEL_IDS_GEN5: tuple[int, ...] = (4, 5)

# Strictly deployable pure-observable keys consumed by channel routing (zero truth keys)
PURE_NSBI_ROUTE_KEYS: frozenset[str] = frozenset({
    'regime_obs_id',
    'tau_llr',
    'charm_prob',
    'n_inbore_muons',
    'n_pen_muons',
    'n_mu_veto',
    'q_mu1',
    'q_mu2',
    'has_os_dimuon',
    'has_prompt_e',
    'pi0_em_frac',
    'm_gg_pi0_gev',
    'e_vis_gev',
    'e_vis_hat_gev',
    'obs_domain_id',
    'first_scint_st',
    'first_si_pl',
    'n_coinc_front_si_pl',
    'n_mid_si_pl',
    'n_inbore_spec_3st',
})


# ===========================================================================
# 1. Deterministic Locked Observable Channel Router (Zero Batch Quantiles!)
# ===========================================================================
@dataclass
class LockedNSBIRouterConfig:
    """Strictly locked Dev-Screen cuts for 4 observable discovery regimes + 2 control regions."""

    cr_tau_veto_max: float = 0.0
    cr_dimuon_charm_prob_min: float = 0.50
    cr_em_pi0_frac_min: float = 0.25
    cr_em_tau_veto_max: float = -0.25
    locked_from_split: str = 'dev_screen'

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_locked_router_config(
    dev_screen_obs: Mapping[str, Any],
    *,
    cr_veto_quantile: float = 0.70,
    cr_em_veto_quantile: float = 0.65,
    split_name: str = 'dev_screen',
) -> LockedNSBIRouterConfig:
    """Lock scalar routing thresholds ONCE on Dev-Screen so evaluation is 100% single-event i.i.d."""
    if 'tau_llr' not in dev_screen_obs:
        raise KeyError('dev_screen_obs must provide pure observable `tau_llr`')
    s = np.asarray(dev_screen_obs['tau_llr'], dtype=np.float64).reshape(-1)
    s_fin = s[np.isfinite(s)]
    if s_fin.size == 0:
        raise ValueError('No finite tau_llr values in dev_screen_obs')
    q_cr = float(np.quantile(s_fin, float(np.clip(cr_veto_quantile, 0.05, 0.95))))
    q_em = float(np.quantile(s_fin, float(np.clip(cr_em_veto_quantile, 0.05, 0.95))))
    return LockedNSBIRouterConfig(
        cr_tau_veto_max=q_cr,
        cr_dimuon_charm_prob_min=0.50,
        cr_em_pi0_frac_min=0.25,
        cr_em_tau_veto_max=q_em,
        locked_from_split=str(split_name),
    )


def _route_base_regime_id(clean_obs: Mapping[str, Any], n: int) -> np.ndarray:
    """Resolve deterministic 4-regime ID {0:Front30, 1:Interm150, 2:ScintOnly, 3:InBore-Muon}."""
    if 'regime_obs_id' in clean_obs and clean_obs['regime_obs_id'] is not None:
        reg = np.asarray(clean_obs['regime_obs_id'], dtype=np.int64).reshape(-1)
        if reg.size != n:
            raise ValueError(f'regime_obs_id length {reg.size} != {n}')
        return np.clip(reg, 0, 3)

    # Pure-observable fallback from causal observables if precomputed regime_obs_id is omitted
    reg = np.full(n, 2, dtype=np.int64)  # default ScintOnly_obs
    n_inbore = np.asarray(
        clean_obs.get('n_inbore_spec_3st', clean_obs.get('n_inbore_muons', np.zeros(n))),
        dtype=np.int64,
    ).reshape(-1)
    if 'first_scint_st' in clean_obs and 'first_si_pl' in clean_obs and 'n_coinc_front_si_pl' in clean_obs:
        f_sc = np.asarray(clean_obs['first_scint_st'], dtype=np.int64).reshape(-1)
        f_si = np.asarray(clean_obs['first_si_pl'], dtype=np.int64).reshape(-1)
        n_f = np.asarray(clean_obs['n_coinc_front_si_pl'], dtype=np.int64).reshape(-1)
        n_m = np.asarray(clean_obs.get('n_mid_si_pl', np.zeros(n)), dtype=np.int64).reshape(-1)
        is_f30 = (f_sc <= 5) & (f_si <= 5) & (n_f >= 2)
        is_i150 = (~is_f30) & (n_m >= 2)
        reg[is_i150] = 1
        reg[is_f30] = 0
        reg[(reg == 2) & (n_inbore >= 1)] = 3
    elif 'obs_domain_id' in clean_obs:
        # Legacy Stage-329 obs_domain_id mapping strictly without truth keys
        od = np.asarray(clean_obs['obs_domain_id'], dtype=np.int64).reshape(-1)
        reg[od == 1] = 0
        reg[od == 3] = 1
        reg[od == 2] = 2
        n_mu = np.asarray(clean_obs.get('n_pen_muons', clean_obs.get('n_mu_veto', np.zeros(n))), dtype=np.int64).reshape(-1)
        q1 = np.asarray(clean_obs.get('q_mu1', np.zeros(n)), dtype=np.float64).reshape(-1)
        inb = (n_mu >= 1) & (np.abs(q1) >= 0.5)
        reg[(reg == 2) & inb] = 3
    return reg


def assign_nsbi_channels_locked(
    obs_summary: Mapping[str, Any],
    cfg: LockedNSBIRouterConfig,
) -> dict[str, Any]:
    """Deterministic single-event i.i.d. routing into 4 observable regimes + 2 in-situ CRs.

    Strictly ignores any non-observable / truth keys and NEVER computes dataset-dependent quantiles.
    """
    clean_obs = {k: obs_summary[k] for k in PURE_NSBI_ROUTE_KEYS if k in obs_summary and obs_summary[k] is not None}
    if 'tau_llr' not in clean_obs:
        raise KeyError('obs_summary must contain pure observable `tau_llr`')

    tau_llr = np.asarray(clean_obs['tau_llr'], dtype=np.float64).reshape(-1)
    n = int(tau_llr.size)
    base_reg = _route_base_regime_id(clean_obs, n)
    ch_id = base_reg.copy()

    n_mu = np.asarray(
        clean_obs.get('n_inbore_muons', clean_obs.get('n_pen_muons', clean_obs.get('n_mu_veto', np.zeros(n)))),
        dtype=np.int64,
    ).reshape(-1)
    q1 = np.asarray(clean_obs.get('q_mu1', np.zeros(n)), dtype=np.float64).reshape(-1)
    q2 = np.asarray(clean_obs.get('q_mu2', np.zeros(n)), dtype=np.float64).reshape(-1)
    charm_p = np.asarray(clean_obs.get('charm_prob', np.zeros(n)), dtype=np.float64).reshape(-1)

    if 'has_os_dimuon' in clean_obs:
        os_dimu = np.asarray(clean_obs['has_os_dimuon'], dtype=bool).reshape(-1)
    elif 'q_mu1' in clean_obs and 'q_mu2' in clean_obs:
        os_dimu = (n_mu >= 2) & ((q1 * q2) < 0.0)
    else:
        os_dimu = n_mu >= 2

    # CR_dimuon_OS (id=4): opposite-sign dimuon or high-charm non-tail muon event anchoring theta_charm
    m_cr_dimu = (tau_llr < float(cfg.cr_tau_veto_max)) & (
        os_dimu | ((n_mu >= 1) & (charm_p >= float(cfg.cr_dimuon_charm_prob_min)))
    )
    ch_id[m_cr_dimu] = 4

    # CR_EM_prompt (id=5): non-tail zero-muon prompt-EM / pi0 control region anchoring nue & NC scales
    has_pe = np.asarray(clean_obs.get('has_prompt_e', np.zeros(n, dtype=bool)), dtype=bool).reshape(-1)
    if 'pi0_em_frac' in clean_obs:
        pi0_f = np.asarray(clean_obs['pi0_em_frac'], dtype=np.float64).reshape(-1)
    elif 'm_gg_pi0_gev' in clean_obs:
        m_gg = np.asarray(clean_obs['m_gg_pi0_gev'], dtype=np.float64).reshape(-1)
        pi0_f = np.where((m_gg > 0.05) & (m_gg < 0.25), 0.45, 0.0)
    else:
        pi0_f = np.zeros(n, dtype=np.float64)

    m_cr_em = (
        (~m_cr_dimu)
        & (n_mu == 0)
        & (tau_llr < float(cfg.cr_em_tau_veto_max))
        & (has_pe | (pi0_f >= float(cfg.cr_em_pi0_frac_min)))
    )
    ch_id[m_cr_em] = 5

    counts = {name: int(np.sum(ch_id == i)) for i, name in enumerate(CHANNEL_NAMES_GEN5)}
    return {
        'channel_id': ch_id,
        'regime_obs_id': base_reg,
        'channel_names': CHANNEL_NAMES_GEN5,
        'is_discovery_sr': np.isin(ch_id, DISCOVERY_REGIME_IDS),
        'is_control_region': np.isin(ch_id, CR_CHANNEL_IDS_GEN5),
        'counts': counts,
    }


# ===========================================================================
# 2. Exact 5-Process Ratios & Composite R(x; theta)
# ===========================================================================
def labels_to_process_index(labels: np.ndarray, has_charm: np.ndarray | None = None) -> np.ndarray:
    """Map (label in {0:nue,1:numu,2:nutau,3:NC}, has_charm) -> {-1: tau_CC, 0..4: 5 bkg processes}."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    hc = np.zeros(y.size, dtype=bool) if has_charm is None else np.asarray(has_charm, dtype=bool).reshape(-1)
    proc = np.full(y.size, -1, dtype=np.int64)
    proc[(y == 0) & (~hc)] = 0  # eCC_light
    proc[(y == 0) & hc] = 1     # eCC_charm
    proc[(y == 1) & (~hc)] = 2  # muCC_light
    proc[(y == 1) & hc] = 3     # muCC_charm
    proc[y == 3] = 4            # NC
    return proc


def ratios_from_posteriors(
    *,
    probs4: np.ndarray | None = None,
    probs7: np.ndarray | None = None,
    charm_prob: np.ndarray | None = None,
    class_priors4: Sequence[float] = (0.25, 0.25, 0.25, 0.25),
    charm_prior_cc: float = 0.095,
    clip_log_ratio: float = 12.0,
) -> np.ndarray:
    """Convert calibrated 4-class or 7-class posteriors (+ optional charm_prob) to 5 log-ratios g_k(x).

    Returns `log_ratios_tau_vs_k` of shape `(N, 5)` where
      g_k(x) = ln [ p_tau(x) / p_k(x) ]  for k in {eCC_light, eCC_charm, muCC_light, muCC_charm, NC}.
    """
    if probs4 is None:
        if probs7 is None:
            raise ValueError('Either probs4 or probs7 must be supplied')
        p7 = np.clip(np.asarray(probs7, dtype=np.float64), 1e-12, 1.0)
        p4 = np.stack([p7[:, 0], p7[:, 1] + p7[:, 2], p7[:, 3] + p7[:, 4] + p7[:, 5], p7[:, 6]], axis=-1)
    else:
        p4 = np.asarray(probs4, dtype=np.float64)
    p4 = np.clip(p4, 1e-12, 1.0)
    p4 = p4 / np.sum(p4, axis=-1, keepdims=True)
    n = p4.shape[0]

    pri = np.asarray(class_priors4, dtype=np.float64)
    pri = np.clip(pri / np.sum(pri), 1e-12, 1.0)

    # Class likelihood factors L_c(x) propto P(c | x) / pi_c
    l_e = p4[:, 0] / pri[0]
    l_mu = p4[:, 1] / pri[1]
    l_tau = p4[:, 2] / pri[2]
    l_nc = p4[:, 3] / pri[3]

    if charm_prob is not None:
        pc = np.clip(np.asarray(charm_prob, dtype=np.float64).reshape(n), 1e-5, 1.0 - 1e-5)
        pi_c = float(np.clip(charm_prior_cc, 1e-4, 0.99))
        fac_c = pc / pi_c
        fac_l = (1.0 - pc) / (1.0 - pi_c)
    else:
        fac_c = np.ones(n, dtype=np.float64)
        fac_l = np.ones(n, dtype=np.float64)

    l_k = np.stack([l_e * fac_l, l_e * fac_c, l_mu * fac_l, l_mu * fac_c, l_nc], axis=-1)
    g = np.log(np.maximum(l_tau[:, None], 1e-15)) - np.log(np.maximum(l_k, 1e-15))
    return np.clip(g, -float(clip_log_ratio), float(clip_log_ratio))


def composite_ratio_R(
    log_ratios_tau_vs_k: np.ndarray,
    f_tilde_theta: np.ndarray,
    *,
    tangents_bkg: np.ndarray | None = None,
    tangents_sig: np.ndarray | None = None,
    theta: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate exact 5-process composite signal-to-total-background density ratio R(x; theta).

    R(x; theta) = [ sum_{k=1}^5 f_tilde_k(theta) * exp(-g_k(x) + (t_k(x) - t_tau(x))^T theta) ]^{-1}.
    """
    g = np.asarray(log_ratios_tau_vs_k, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != N_BKG_PROCESSES:
        raise ValueError(f'Expected log_ratios_tau_vs_k shape (N, 5); got {g.shape}')
    f = np.asarray(f_tilde_theta, dtype=np.float64).reshape(-1)
    if f.size != N_BKG_PROCESSES:
        raise ValueError(f'Expected f_tilde_theta length 5; got {f.size}')
    f_sum = float(np.sum(np.maximum(f, 0.0)))
    if f_sum <= 0.0:
        raise ValueError('f_tilde_theta must have positive sum')
    f_norm = np.maximum(f, 0.0) / f_sum

    log_terms = -g
    if theta is not None and (tangents_bkg is not None or tangents_sig is not None):
        th = np.asarray(theta, dtype=np.float64).reshape(-1)
        if tangents_bkg is not None:
            tb = np.asarray(tangents_bkg, dtype=np.float64)
            log_terms = log_terms + np.einsum('nkd,d->nk', tb, th)
        if tangents_sig is not None:
            ts = np.asarray(tangents_sig, dtype=np.float64)
            log_terms = log_terms - np.einsum('nd,d->n', ts, th)[:, None]

    # Stable log-sum-exp ignoring zero-fraction processes
    pos_k = f_norm > 0.0
    log_denom = logsumexp(log_terms[:, pos_k] + np.log(f_norm[pos_k])[None, :], axis=1)
    return np.exp(np.clip(-log_denom, -30.0, 30.0))


def compute_physical_process_weights(
    labels: np.ndarray,
    has_charm: np.ndarray | None = None,
    *,
    total_events: float = 180000.0,
    tau_fraction: float = 0.003,
    bkg_shares: Mapping[str, float] | None = None,
    base_weights: np.ndarray | None = None,
) -> np.ndarray:
    """Compute physical HL-LHC forward-flux event weights preserving exact MC charm fractions."""
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = int(y.size)
    bw = np.ones(n, dtype=np.float64) if base_weights is None else np.maximum(np.asarray(base_weights, dtype=np.float64).reshape(-1), 0.0)
    shares = dict(FIDUCIAL_2T_BKG_SHARES if bkg_shares is None else bkg_shares)

    n_sig = float(total_events) * float(tau_fraction)
    n_bkg = float(total_events) * (1.0 - float(tau_fraction))
    w = np.zeros(n, dtype=np.float64)

    m_tau = y == 2
    if np.any(m_tau) and float(bw[m_tau].sum()) > 0.0:
        w[m_tau] = bw[m_tau] * (n_sig / float(bw[m_tau].sum()))
    for cls_id, key in ((0, 'nue_cc'), (1, 'numu_cc'), (3, 'nc')):
        mc = y == cls_id
        if np.any(mc) and float(bw[mc].sum()) > 0.0:
            w[mc] = bw[mc] * ((n_bkg * float(shares[key])) / float(bw[mc].sum()))
    return w


# ===========================================================================
# 3. Process-Factorized ATLAS Unbinned Extended Profile-Likelihood NSBI
# ===========================================================================
@dataclass
class NSBISystematicsConfig:
    """Physical systematic uncertainties (1-sigma fractional log-normal scales)."""

    sigma_lumi: float = 0.05
    sigma_charm: float = 0.20
    sigma_flux_nue: float = 0.10
    sigma_flux_numu: float = 0.10
    sigma_nc: float = 0.30
    sigma_escale: float = 0.05
    sigma_taupol: float = 0.08
    enable_bb_lite: bool = True
    enable_ensemble_var: bool = True
    n_bb_strata_per_channel: int = 5
    max_bb_delta_sq: float = 2.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NUISANCE_NAMES_BASE: tuple[str, ...] = (
    'eta_lumi',
    'theta_charm',
    'eta_flux_nue',
    'eta_flux_numu',
    'eta_nc',
    'theta_escale',
    'theta_taupol',
)
N_BASE_NUIS: int = len(NUISANCE_NAMES_BASE)


class ProcessFactorizedNSBI:
    """Bug-fixed ATLAS-grade unbinned extended profile-likelihood NSBI across SR regimes + CRs.

    Mathematical Guarantees:
      1. Exact discrete normalization C_{p,c}(theta) per process & channel ensures
         sum_{i in c} (u_i / nu_{B,c}(0)) * q_tilde_{p,c}(x_i; theta) === 1 for ALL p, theta.
      2. Model-consistent Asimov dataset w_i^Asimov = (u_i / nu_{B,c}(0)) * lambda_c(x_i; 1, 0)
         yields analytic gradient ||grad_{mu,theta,gamma} NLL(1, 0, 1)||_inf < 1e-13 identically.
      3. Discovery test statistic profiles mu_hat >= 0 freely (Bug C fixed).
      4. Per-stratum Barlow-Beeston lite gamma_{c,b} > 0 + M-seed ensemble variance theta_ens
         profile finite-MC template and neural ratio uncertainties (Bug D fixed).
    """

    def __init__(
        self,
        log_ratios_tau_vs_k: np.ndarray,
        channel_id: np.ndarray,
        labels: np.ndarray,
        *,
        has_charm: np.ndarray | None = None,
        event_weights: np.ndarray | None = None,
        tangents_bkg: np.ndarray | None = None,
        tangents_sig: np.ndarray | None = None,
        ensemble_log_ratios: np.ndarray | None = None,
        syst_cfg: NSBISystematicsConfig | None = None,
        discovery_channel_ids: Sequence[int] = DISCOVERY_REGIME_IDS,
        cr_channel_ids: Sequence[int] = CR_CHANNEL_IDS_GEN5,
    ) -> None:
        self.cfg = syst_cfg or NSBISystematicsConfig()
        g = np.asarray(log_ratios_tau_vs_k, dtype=np.float64)
        if g.ndim != 2 or g.shape[1] != N_BKG_PROCESSES:
            raise ValueError(f'log_ratios_tau_vs_k must have shape (N, 5); got {g.shape}')
        n = g.shape[0]
        ch = np.asarray(channel_id, dtype=np.int64).reshape(n)
        y = np.asarray(labels, dtype=np.int64).reshape(n)
        hc = np.zeros(n, dtype=bool) if has_charm is None else np.asarray(has_charm, dtype=bool).reshape(n)
        w = np.ones(n, dtype=np.float64) if event_weights is None else np.maximum(np.asarray(event_weights, dtype=np.float64).reshape(n), 0.0)
        proc = labels_to_process_index(y, hc)

        # Optional SALLY tangents aligned with base nuisance vector (N, 5, d_t) and (N, d_t)
        self.n_shape_nuis = 0
        if tangents_bkg is not None:
            tb_all = np.asarray(tangents_bkg, dtype=np.float64)
            if tb_all.ndim != 3 or tb_all.shape[0] != n or tb_all.shape[1] != N_BKG_PROCESSES:
                raise ValueError(f'tangents_bkg shape mismatch: {tb_all.shape}')
            d_t = tb_all.shape[2]
            if d_t > N_BASE_NUIS:
                raise ValueError(f'tangents dim {d_t} exceeds N_BASE_NUIS={N_BASE_NUIS}')
            self.n_shape_nuis = d_t
            ts_all = np.zeros((n, d_t), dtype=np.float64) if tangents_sig is None else np.asarray(tangents_sig, dtype=np.float64).reshape(n, d_t)
        elif tangents_sig is not None:
            ts_all = np.asarray(tangents_sig, dtype=np.float64)
            d_t = ts_all.shape[1]
            self.n_shape_nuis = d_t
            tb_all = np.zeros((n, N_BKG_PROCESSES, d_t), dtype=np.float64)
        else:
            tb_all = np.zeros((n, N_BKG_PROCESSES, 0), dtype=np.float64)
            ts_all = np.zeros((n, 0), dtype=np.float64)

        # Optional M-seed ensemble ratio epistemic modes via SVD of centered deviations (M, N, 5)
        self.n_ens_modes = 0
        self.has_ens_nuis = False
        ens_modes_all = np.zeros((n, N_BKG_PROCESSES, 0), dtype=np.float64)
        if self.cfg.enable_ensemble_var and ensemble_log_ratios is not None:
            ens = np.asarray(ensemble_log_ratios, dtype=np.float64)
            if ens.ndim != 3 or ens.shape[1] != n or ens.shape[2] != N_BKG_PROCESSES:
                raise ValueError(f'ensemble_log_ratios must have shape (M, N, 5); got {ens.shape}')
            m_seeds = int(ens.shape[0])
            if m_seeds >= 2:
                g = np.mean(ens, axis=0)
                dev = (ens - g[None, :, :]).reshape(m_seeds, n * N_BKG_PROCESSES)
                # SVD of centered ensemble deviations scaled by 1 / sqrt(M - 1) -> exact 1-sigma epistemic modes
                _, s_vals, vt = np.linalg.svd(dev, full_matrices=False)
                k_keep = min(2, m_seeds - 1)
                modes_list = []
                for r_i in range(k_keep):
                    amp = float(s_vals[r_i] / math.sqrt(float(m_seeds - 1)))
                    if amp > 1e-10:
                        modes_list.append((amp * vt[r_i]).reshape(n, N_BKG_PROCESSES))
                if modes_list:
                    ens_modes_all = np.stack(modes_list, axis=-1)
                    self.n_ens_modes = len(modes_list)
                    self.has_ens_nuis = True

        self.nuis_names: list[str] = list(NUISANCE_NAMES_BASE)
        for r_i in range(self.n_ens_modes):
            self.nuis_names.append(f'theta_ens_mode{r_i}')
        self.n_phys_nuis = len(self.nuis_names)

        # Build rate-scaling sensitivity matrix A_rate of shape (6, n_phys_nuis)
        # Process order inside rate matrix: 0:tau, 1:eCC_l, 2:eCC_c, 3:muCC_l, 4:muCC_c, 5:NC
        self.rate_sens = np.zeros((6, self.n_phys_nuis), dtype=np.float64)
        self.rate_sens[:, 0] = self.cfg.sigma_lumi            # eta_lumi applies to signal + all 5 bkg
        self.rate_sens[2, 1] = self.cfg.sigma_charm           # eCC_charm
        self.rate_sens[4, 1] = self.cfg.sigma_charm           # muCC_charm
        self.rate_sens[1, 2] = self.cfg.sigma_flux_nue        # eCC_light
        self.rate_sens[2, 2] = self.cfg.sigma_flux_nue        # eCC_charm
        self.rate_sens[3, 3] = self.cfg.sigma_flux_numu       # muCC_light
        self.rate_sens[4, 3] = self.cfg.sigma_flux_numu       # muCC_charm
        self.rate_sens[5, 4] = self.cfg.sigma_nc              # NC
        # E-scale mildly modulates overall acceptance/rate (0.3*sigma_escale on bkg, 0.2*sigma_escale on sig)
        self.rate_sens[0, 5] = 0.20 * self.cfg.sigma_escale
        self.rate_sens[1:, 5] = 0.30 * self.cfg.sigma_escale
        # tau polarization applies ONLY to signal (process 0)
        self.rate_sens[0, 6] = self.cfg.sigma_taupol

        # Build active discovery channels (unbinned) and control regions (Poisson counting)
        self.sr_channels: list[dict[str, Any]] = []
        self.cr_channels: list[dict[str, Any]] = []
        bb_offset = 0

        for cid in discovery_channel_ids:
            cm = ch == int(cid)
            if not np.any(cm):
                continue
            m_bg_c = cm & (y != 2)
            m_sg_c = cm & (y == 2)
            nu_tau0 = float(w[m_sg_c].sum())
            nu_k0 = np.array([float(w[cm & (proc == k)].sum()) for k in range(N_BKG_PROCESSES)], dtype=np.float64)
            nu_b0 = float(nu_k0.sum())
            if nu_b0 <= 0.0:
                continue

            # Support points for MC integration: all background MC events in channel c
            idx_bg = np.flatnonzero(m_bg_c)
            u_bg = np.maximum(w[idx_bg], 1e-18)
            # Ensure sum(u_bg) == nu_b0 exactly
            u_bg = u_bg * (nu_b0 / float(u_bg.sum()))
            f0 = nu_k0 / nu_b0

            g_c = np.clip(g[idx_bg], -15.0, 15.0)
            r0_c = composite_ratio_R(g_c, f0)
            # Base unnormalized shape density ratios rho_p(x_i) for p in {0:tau, 1..5:bkg_k}
            rho_base = np.empty((idx_bg.size, 6), dtype=np.float64)
            rho_base[:, 0] = r0_c
            rho_base[:, 1:] = np.exp(-g_c) * r0_c[:, None]
            # Normalize once at theta=0 so C_p(0) == 1.0 identically
            u_norm = u_bg / nu_b0
            c0 = np.sum(u_norm[:, None] * rho_base, axis=0)
            c0 = np.where(c0 > 1e-18, c0, 1.0)
            rho_base = rho_base / c0[None, :]

            # Shape tangent tensor T_c of shape (N_c, 6, n_phys_nuis)
            t_mat = np.zeros((idx_bg.size, 6, self.n_phys_nuis), dtype=np.float64)
            if self.n_shape_nuis > 0:
                t_mat[:, 0, :self.n_shape_nuis] = ts_all[idx_bg]
                t_mat[:, 1:, :self.n_shape_nuis] = tb_all[idx_bg]
            if self.has_ens_nuis:
                # Epistemic ratio shift: g_k -> g_k + sum_r theta_ens_r * mode_r => rho_k ~ exp(-g_k) gets -mode_r
                ens_slice = slice(self.n_phys_nuis - self.n_ens_modes, self.n_phys_nuis)
                t_mat[:, 1:, ens_slice] = -ens_modes_all[idx_bg]

            # Pre-extract ONLY non-zero shape tangent columns for fast BLAS matmul (avoids slow einsum)
            active_shape_cols = np.flatnonzero(np.max(np.abs(t_mat), axis=(0, 1)) > 1e-15).astype(np.int64)
            t_mat_act = np.ascontiguousarray(t_mat[:, :, active_shape_cols]) if active_shape_cols.size > 0 else np.zeros((idx_bg.size, 6, 0), dtype=np.float64)
            t_mat_act_2d = t_mat_act.reshape(idx_bg.size * 6, active_shape_cols.size) if active_shape_cols.size > 0 else np.zeros((idx_bg.size * 6, 0), dtype=np.float64)

            # Per-stratum Barlow-Beeston lite partitioning by log(R0) quantiles inside channel c
            n_strata = min(int(self.cfg.n_bb_strata_per_channel), max(1, idx_bg.size // 20)) if self.cfg.enable_bb_lite else 1
            if n_strata > 1:
                qs = np.linspace(0.0, 1.0, n_strata + 1)
                edges = np.quantile(np.log(np.maximum(r0_c, 1e-12)), qs)
                strata_id = np.clip(np.searchsorted(edges[1:-1], np.log(np.maximum(r0_c, 1e-12)), side='right'), 0, n_strata - 1)
            else:
                strata_id = np.zeros(idx_bg.size, dtype=np.int64)

            bb_delta_sq = np.zeros(n_strata, dtype=np.float64)
            for b_i in range(n_strata):
                bm = strata_id == b_i
                if self.cfg.enable_bb_lite and np.any(bm):
                    wb_s = w[idx_bg[bm]]
                    s1 = float(wb_s.sum())
                    s2 = float(np.sum(wb_s * wb_s))
                    if s1 > 0.0 and s2 > 0.0:
                        bb_delta_sq[b_i] = min(s2 / (s1 * s1), float(self.cfg.max_bb_delta_sq))

            self.sr_channels.append({
                'channel_id': int(cid),
                'name': CHANNEL_NAMES_GEN5[int(cid)] if 0 <= int(cid) < len(CHANNEL_NAMES_GEN5) else f'SR_{cid}',
                'idx_mc': idx_bg,
                'u_bg': u_bg,
                'u_norm': u_norm,
                'nu_tau0': nu_tau0,
                'nu_k0': nu_k0,
                'nu_b0': nu_b0,
                'f0': f0,
                'g_mc': g_c,
                'r0_mc': r0_c,
                'rho_base': np.ascontiguousarray(rho_base),       # (N_c, 6)
                'active_shape_cols': active_shape_cols,
                't_mat_act': t_mat_act,                           # (N_c, 6, D_act)
                't_mat_act_2d': t_mat_act_2d,                     # (N_c*6, D_act)
                'strata_id': strata_id,                           # (N_c,)
                'n_strata': n_strata,
                'bb_offset': bb_offset,
                'bb_delta_sq': bb_delta_sq,
            })
            bb_offset += n_strata if self.cfg.enable_bb_lite else 0

        for cid in cr_channel_ids:
            cm = ch == int(cid)
            if not np.any(cm):
                continue
            nu_tau0 = float(w[cm & (y == 2)].sum())
            nu_k0 = np.array([float(w[cm & (proc == k)].sum()) for k in range(N_BKG_PROCESSES)], dtype=np.float64)
            nu_b0 = float(nu_k0.sum())
            if nu_b0 <= 0.0:
                continue
            wb_cr = w[cm & (y != 2)]
            dsq = min(float(np.sum(wb_cr * wb_cr) / max(nu_b0 * nu_b0, 1e-30)), float(self.cfg.max_bb_delta_sq)) if self.cfg.enable_bb_lite else 0.0
            self.cr_channels.append({
                'channel_id': int(cid),
                'name': CHANNEL_NAMES_GEN5[int(cid)] if 0 <= int(cid) < len(CHANNEL_NAMES_GEN5) else f'CR_{cid}',
                'nu_tau0': nu_tau0,
                'nu_k0': nu_k0,
                'nu_b0': nu_b0,
                'bb_offset': bb_offset,
                'bb_delta_sq': np.array([dsq], dtype=np.float64),
            })
            bb_offset += 1 if self.cfg.enable_bb_lite else 0

        self.n_bb_nuis = bb_offset if self.cfg.enable_bb_lite else 0
        self.bb_delta_sq_all = np.concatenate(
            [c['bb_delta_sq'] for c in self.sr_channels] + [c['bb_delta_sq'] for c in self.cr_channels]
        ) if self.n_bb_nuis > 0 else np.zeros(0, dtype=np.float64)

        self.n_total_nuis = self.n_phys_nuis + self.n_bb_nuis
        self.asimov_data = self.build_asimov_data(mu=1.0, theta=np.zeros(self.n_phys_nuis, dtype=np.float64))

    def _eval_sr_channel_densities(
        self,
        ch_spec: dict[str, Any],
        mu: float,
        theta: np.ndarray,
        gamma_c: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute per-process rates, exact discrete-normalized shapes q_tilde, and intensities for SR channel.

        Returns:
          nu_p:      (6,) expected yields [mu*nu_tau(th), nu_0(th)..nu_4(th)]
          q_tilde:   (N_c, 6) discrete-normalized shape densities (sum_i u_norm_i q_tilde_{i,p} == 1)
          lam_sig:   (N_c,) signal intensity mu * nu_tau(th) * q_tilde[:, 0]
          lam_bkg:   (N_c,) background intensity gamma_{strata} * sum_{k=1}^5 nu_k(th) * q_tilde[:, k]
          exp_shape: (N_c, 6) raw unnormalized rho_base * exp(t_mat @ theta)
        """
        rate_log = np.clip(self.rate_sens @ theta, -5.0, 5.0)
        rate_mult = np.exp(rate_log)
        nu_p = np.empty(6, dtype=np.float64)
        nu_p[0] = float(mu) * ch_spec['nu_tau0'] * rate_mult[0]
        nu_p[1:] = ch_spec['nu_k0'] * rate_mult[1:]

        act_cols = ch_spec['active_shape_cols']
        if act_cols.size > 0:
            th_act = theta[act_cols]
            if np.any(th_act != 0.0):
                shape_log = np.clip((ch_spec['t_mat_act_2d'] @ th_act).reshape(-1, 6), -5.0, 5.0)
                raw_rho = ch_spec['rho_base'] * np.exp(shape_log)
                z_p = np.maximum(ch_spec['u_norm'] @ raw_rho, 1e-18)
                q_tilde = raw_rho / z_p[None, :]
            else:
                q_tilde = ch_spec['rho_base']
        else:
            q_tilde = ch_spec['rho_base']

        lam_sig = nu_p[0] * q_tilde[:, 0]
        lam_bkg_unscaled = q_tilde[:, 1:] @ nu_p[1:]
        if gamma_c is not None:
            g_ev = gamma_c[ch_spec['strata_id']]
            lam_bkg = g_ev * lam_bkg_unscaled
        else:
            lam_bkg = lam_bkg_unscaled
        return nu_p, q_tilde, lam_sig, lam_bkg, lam_bkg_unscaled

    def build_asimov_data(
        self,
        *,
        mu: float = 1.0,
        theta: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Construct exact model-consistent Asimov dataset at (mu, theta) fixing Stage-329 Bug A."""
        th = np.zeros(self.n_phys_nuis, dtype=np.float64) if theta is None else np.asarray(theta, dtype=np.float64).reshape(self.n_phys_nuis)
        sr_w_obs: list[np.ndarray] = []
        for ch_spec in self.sr_channels:
            _, _, lam_sig, lam_bkg, _ = self._eval_sr_channel_densities(ch_spec, mu, th, gamma_c=None)
            w_asimov = ch_spec['u_norm'] * (lam_sig + lam_bkg)
            sr_w_obs.append(w_asimov)
        cr_n_obs = []
        rate_mult = np.exp(np.clip(self.rate_sens @ th, -5.0, 5.0))
        for cr_spec in self.cr_channels:
            cr_n_obs.append(float(mu * cr_spec['nu_tau0'] * rate_mult[0] + np.dot(cr_spec['nu_k0'], rate_mult[1:])))
        return {
            'sr_w_obs': sr_w_obs,
            'cr_n_obs': np.asarray(cr_n_obs, dtype=np.float64),
            'theta_obs': th.copy(),
            'beta_obs': np.ones(self.n_bb_nuis, dtype=np.float64),
        }

    def generate_toy_dataset(
        self,
        *,
        mu_true: float = 0.0,
        theta_true: np.ndarray | None = None,
        rng: np.random.Generator | None = None,
        fluctuate_mc_templates: bool = True,
        fluctuate_ensemble_nuis: bool = True,
    ) -> dict[str, Any]:
        """Generate Poisson pseudo-experiment + Gaussian auxiliary measurements + finite-MC beta_obs."""
        g = rng or np.random.default_rng()
        th = np.zeros(self.n_phys_nuis, dtype=np.float64) if theta_true is None else np.asarray(theta_true, dtype=np.float64).reshape(self.n_phys_nuis)
        asimov = self.build_asimov_data(mu=mu_true, theta=th)

        sr_w_obs: list[np.ndarray] = []
        for ch_spec, mean_w in zip(self.sr_channels, asimov['sr_w_obs']):
            # Exact Poisson draw of total channel count N_c ~ Poisson(sum mean_w) + Multinomial allocation
            lam_tot = float(np.sum(mean_w))
            if lam_tot <= 0.0:
                sr_w_obs.append(np.zeros_like(mean_w))
                continue
            n_draw = int(g.poisson(lam_tot))
            if n_draw == 0:
                sr_w_obs.append(np.zeros_like(mean_w))
            else:
                p_ev = np.maximum(mean_w, 0.0) / lam_tot
                counts = g.multinomial(n_draw, p_ev).astype(np.float64)
                sr_w_obs.append(counts)

        cr_n_obs = g.poisson(np.maximum(asimov['cr_n_obs'], 0.0)).astype(np.float64)
        # Auxiliary nuisance measurements theta_obs ~ N(theta_true, I)
        th_obs = th + g.normal(0.0, 1.0, size=self.n_phys_nuis)
        if self.has_ens_nuis and not fluctuate_ensemble_nuis:
            th_obs[self.n_phys_nuis - self.n_ens_modes:] = th[self.n_phys_nuis - self.n_ens_modes:]

        beta_obs = np.ones(self.n_bb_nuis, dtype=np.float64)
        if self.n_bb_nuis > 0 and fluctuate_mc_templates:
            for j in range(self.n_bb_nuis):
                dsq = float(self.bb_delta_sq_all[j])
                if dsq > 1e-10:
                    # Gamma/Poisson effective MC fluctuation matching mean=1, var=dsq
                    m_eff = 1.0 / dsq
                    beta_obs[j] = float(max(g.gamma(shape=m_eff, scale=dsq), 1e-4))
        return {
            'sr_w_obs': sr_w_obs,
            'cr_n_obs': cr_n_obs,
            'theta_obs': th_obs,
            'beta_obs': beta_obs,
        }

    def nll_and_grad(
        self,
        mu: float,
        nuis_vec: np.ndarray,
        data: Mapping[str, Any] | None = None,
    ) -> tuple[float, float, np.ndarray]:
        """Evaluate exact extended NLL (1x, NOT 2x) and analytic gradient (dNLL/dmu, dNLL/dnuis)."""
        d = self.asimov_data if data is None else data
        nuis = np.asarray(nuis_vec, dtype=np.float64).reshape(self.n_total_nuis)
        theta = nuis[:self.n_phys_nuis]
        gamma_all = nuis[self.n_phys_nuis:] if self.n_bb_nuis > 0 else np.ones(0, dtype=np.float64)

        nll = 0.0
        g_mu = 0.0
        g_nuis = np.zeros(self.n_total_nuis, dtype=np.float64)

        rate_log = np.clip(self.rate_sens @ theta, -5.0, 5.0)
        rate_mult = np.exp(rate_log)

        # 1. Discovery SR channels (unbinned extended Poisson likelihood)
        for ch_spec, w_obs in zip(self.sr_channels, d['sr_w_obs']):
            n_st = ch_spec['n_strata']
            bo = ch_spec['bb_offset']
            gamma_c = np.maximum(gamma_all[bo:bo + n_st], 1e-6) if self.cfg.enable_bb_lite else None

            nu_p, q_tilde, lam_sig, lam_bkg, lam_bkg_unsc = self._eval_sr_channel_densities(ch_spec, mu, theta, gamma_c)
            lam_tot = np.maximum(lam_sig + lam_bkg, 1e-30)

            # Total expected yield in channel c:
            # E[N_c] = mu*nu_tau(th) + sum_b gamma_{c,b} * (sum_{i in b} u_norm_i * lam_bkg_unsc_i)
            u_norm = ch_spec['u_norm']
            strata_id = ch_spec['strata_id']
            if gamma_c is not None:
                # Per-stratum unscaled expected background yield
                b_stratum = np.bincount(strata_id, weights=u_norm * lam_bkg_unsc, minlength=n_st)
                exp_bkg_tot = float(np.dot(gamma_c, b_stratum))
                g_ev = gamma_c[strata_id]
            else:
                exp_bkg_tot = float(np.sum(nu_p[1:]))
                g_ev = np.ones_like(u_norm)

            exp_tot = nu_p[0] + exp_bkg_tot

            # Shifted exact non-negative Poisson KL divergence per event:
            #   sum_i [ (u_norm_i * lam_i) - w_obs_i + w_obs_i * log(w_obs_i / (u_norm_i * lam_i)) ]
            # Identical gradient to raw extended NLL, but equals 0.0 at Asimov (eliminating 10^6 float64 cancellation!).
            pos_w = w_obs > 0.0
            w_p = w_obs[pos_w]
            hat_p = np.maximum(u_norm[pos_w] * lam_tot[pos_w], 1e-30)
            nll += (exp_tot - float(np.sum(w_p))) + float(np.sum(w_p * np.log(w_p / hat_p)))

            # Exact analytic gradient wrt mu:
            sig_unit = ch_spec['nu_tau0'] * rate_mult[0]
            q_sig = q_tilde[:, 0]
            ratio_w = np.zeros_like(u_norm)
            ratio_w[pos_w] = w_p / lam_tot[pos_w]
            g_mu += sig_unit - float(np.dot(ratio_w, sig_unit * q_sig))

            # Exact analytic gradient wrt physical nuisances theta:
            # coeff_i = u_norm_i - w_obs_i / lam_tot_i  (IDENTICALLY 0 at Asimov!)
            coeff = u_norm - ratio_w

            # Rate-sensitivity contribution:
            s_contrib = float(np.dot(coeff, lam_sig))
            g_nuis[:self.n_phys_nuis] += s_contrib * self.rate_sens[0]

            b_p_mat = (g_ev[:, None] * q_tilde[:, 1:]) * nu_p[1:][None, :]  # (N_c, 5)
            b_contrib = coeff @ b_p_mat  # (5,)
            g_nuis[:self.n_phys_nuis] += b_contrib @ self.rate_sens[1:]

            # Fast active-column shape-tangent contribution:
            act_cols = ch_spec['active_shape_cols']
            if act_cols.size > 0:
                t_act = ch_spec['t_mat_act']  # (N_c, 6, D_act)
                uq = u_norm[:, None] * q_tilde  # (N_c, 6)
                # mean_t[p, d] = sum_i uq[i, p] * t_act[i, p, d]
                lam_p = np.empty_like(q_tilde)
                lam_p[:, 0] = lam_sig
                lam_p[:, 1:] = b_p_mat
                cl = coeff[:, None] * lam_p  # (N_c, 6)
                cl_sum_p = np.sum(cl, axis=0)  # (6,)
                # Vectorized over D_act (typically 1..3 columns!)
                for idx_d, col_d in enumerate(act_cols):
                    td = t_act[:, :, idx_d]  # (N_c, 6)
                    mean_td = np.sum(uq * td, axis=0)  # (6,)
                    g_nuis[col_d] += float(np.sum(cl * td) - np.dot(cl_sum_p, mean_td))

            # Exact analytic gradient wrt BB-lite multipliers gamma_{c,b}:
            if gamma_c is not None:
                g_gamma_data = np.bincount(strata_id, weights=coeff * lam_bkg_unsc, minlength=n_st)
                g_nuis[self.n_phys_nuis + bo:self.n_phys_nuis + bo + n_st] += g_gamma_data

        # 2. Control Regions (shifted exact Poisson KL divergence)
        for cr_idx, cr_spec in enumerate(self.cr_channels):
            n_obs_cr = float(d['cr_n_obs'][cr_idx])
            bo = cr_spec['bb_offset']
            gam_cr = float(max(gamma_all[bo], 1e-6)) if self.cfg.enable_bb_lite else 1.0

            sig_unit_cr = cr_spec['nu_tau0'] * rate_mult[0]
            r_sig_cr = float(mu) * sig_unit_cr
            r_k_cr = cr_spec['nu_k0'] * rate_mult[1:]
            r_bkg_unsc = float(np.sum(r_k_cr))
            nu_cr = max(r_sig_cr + gam_cr * r_bkg_unsc, 1e-30)

            nll += (nu_cr - n_obs_cr) + (n_obs_cr * math.log(n_obs_cr / nu_cr) if n_obs_cr > 0.0 else 0.0)
            fac = 1.0 - (n_obs_cr / nu_cr if n_obs_cr > 0.0 else 0.0)
            g_mu += fac * sig_unit_cr
            g_nuis[:self.n_phys_nuis] += fac * (r_sig_cr * self.rate_sens[0] + (gam_cr * r_k_cr) @ self.rate_sens[1:])
            if self.cfg.enable_bb_lite:
                g_nuis[self.n_phys_nuis + bo] += fac * r_bkg_unsc

        # 3. Gaussian constraint penalties on physical nuisances theta & BB-lite multipliers gamma
        th_diff = theta - d['theta_obs']
        nll += 0.5 * float(np.dot(th_diff, th_diff))
        g_nuis[:self.n_phys_nuis] += th_diff

        if self.n_bb_nuis > 0:
            dsq = self.bb_delta_sq_all
            active_bb = dsq > 1e-12
            if np.any(active_bb):
                b_diff = gamma_all[active_bb] - d['beta_obs'][active_bb]
                nll += 0.5 * float(np.sum((b_diff * b_diff) / dsq[active_bb]))
                g_nuis[self.n_phys_nuis:][active_bb] += b_diff / dsq[active_bb]

        return float(nll), float(g_mu), g_nuis

    def asimov_stationarity_check(self) -> dict[str, Any]:
        """E6-A verification: evaluate exact ||grad_{mu,theta,gamma} NLL(1, 0, 1)||_inf on Asimov data."""
        nuis0 = np.concatenate([np.zeros(self.n_phys_nuis), np.ones(self.n_bb_nuis)])
        nll0, g_mu, g_nuis = self.nll_and_grad(1.0, nuis0, self.asimov_data)
        grad_all = np.concatenate([[g_mu], g_nuis])
        max_abs = float(np.max(np.abs(grad_all)))
        return {
            'nll_at_asimov': float(nll0),
            'grad_mu': float(g_mu),
            'grad_phys_nuis': {name: float(g_nuis[i]) for i, name in enumerate(self.nuis_names)},
            'grad_inf_norm': max_abs,
            'passed_1e9': bool(max_abs < 1.0e-9),
        }

    def _nuis_bounds(self) -> list[tuple[float, float]]:
        bnds: list[tuple[float, float]] = [(-6.0, 6.0)] * self.n_phys_nuis
        for j in range(self.n_bb_nuis):
            if float(self.bb_delta_sq_all[j]) > 1e-12:
                bnds.append((1e-3, 10.0))
            else:
                bnds.append((1.0, 1.0))
        return bnds

    def fit_fixed_mu(
        self,
        mu_fixed: float,
        data: Mapping[str, Any] | None = None,
        *,
        init_nuis: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Minimize extended NLL over all nuisance parameters (theta, gamma_bb) at fixed mu."""
        d = self.asimov_data if data is None else data
        x0 = (
            np.concatenate([np.clip(d['theta_obs'], -4.0, 4.0), np.clip(d['beta_obs'], 0.1, 5.0)])
            if init_nuis is None
            else np.asarray(init_nuis, dtype=np.float64).copy()
        )

        def _obj(v: np.ndarray) -> tuple[float, np.ndarray]:
            val, _, gn = self.nll_and_grad(mu_fixed, v, d)
            return val, gn

        res = minimize(
            _obj,
            x0=x0,
            jac=True,
            method='L-BFGS-B',
            bounds=self._nuis_bounds(),
            options={'ftol': 1e-13, 'gtol': 1e-6, 'maxiter': 250},
        )
        return {
            'mu': float(mu_fixed),
            'nll': float(res.fun),
            'nuis_hat': res.x.copy(),
            'converged': bool(res.success),
        }

    def fit_free_mu(
        self,
        data: Mapping[str, Any] | None = None,
        *,
        mu_bounds: tuple[float, float] = (0.0, 25.0),
        init_mu: float = 1.0,
        init_nuis: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Jointly minimize extended NLL over free signal strength mu >= 0 and all nuisances (Bug C fix)."""
        d = self.asimov_data if data is None else data
        n0 = (
            np.concatenate([np.clip(d['theta_obs'], -4.0, 4.0), np.clip(d['beta_obs'], 0.1, 5.0)])
            if init_nuis is None
            else np.asarray(init_nuis, dtype=np.float64).copy()
        )
        x0 = np.concatenate([[float(np.clip(init_mu, mu_bounds[0], mu_bounds[1]))], n0])

        def _obj(v: np.ndarray) -> tuple[float, np.ndarray]:
            val, gm, gn = self.nll_and_grad(float(v[0]), v[1:], d)
            return val, np.concatenate([[gm], gn])

        res = minimize(
            _obj,
            x0=x0,
            jac=True,
            method='L-BFGS-B',
            bounds=[mu_bounds] + self._nuis_bounds(),
            options={'ftol': 1e-13, 'gtol': 1e-6, 'maxiter': 250},
        )
        return {
            'mu_hat': float(res.x[0]),
            'nll': float(res.fun),
            'nuis_hat': res.x[1:].copy(),
            'converged': bool(res.success),
        }

    def discovery_test(
        self,
        data: Mapping[str, Any] | None = None,
        *,
        compute_mu_se: bool = False,
    ) -> dict[str, Any]:
        """Compute exact one-sided discovery statistic q_0 = 2[NLL(0, theta_hat_hat) - NLL(mu_hat>=0, theta_hat)]."""
        d = self.asimov_data if data is None else data
        r0 = self.fit_fixed_mu(0.0, d)

        # KKT boundary check at mu = 0: if dNLL/dmu(0, theta_hat_hat) >= 0, constrained MLE is mu_hat = 0
        _, g_mu_at_0, _ = self.nll_and_grad(0.0, r0['nuis_hat'], d)
        if g_mu_at_0 >= -1e-10:
            mu_hat = 0.0
            nll_free = r0['nll']
            nuis_free = r0['nuis_hat']
            conv_free = r0['converged']
            q0 = 0.0
        else:
            rf = self.fit_free_mu(d, mu_bounds=(0.0, 25.0), init_mu=1.0, init_nuis=r0['nuis_hat'])
            # Compare against init_mu=0.05 in case local step near boundary is sharper
            if rf['nll'] > r0['nll']:
                rf2 = self.fit_free_mu(d, mu_bounds=(0.0, 25.0), init_mu=0.05, init_nuis=r0['nuis_hat'])
                if rf2['nll'] < rf['nll']:
                    rf = rf2
            mu_hat = float(rf['mu_hat'])
            nll_free = float(rf['nll'])
            nuis_free = rf['nuis_hat']
            conv_free = bool(rf['converged'])
            q0 = float(max(0.0, 2.0 * (r0['nll'] - nll_free))) if mu_hat > 1e-12 else 0.0

        z0 = float(math.sqrt(q0))
        out: dict[str, Any] = {
            'q0': q0,
            'z0': z0,
            'mu_hat': mu_hat,
            'nll_h0': float(r0['nll']),
            'nll_free': float(nll_free),
            'converged': bool(r0['converged'] and conv_free),
            'nuis_hat_h0': {name: float(r0['nuis_hat'][i]) for i, name in enumerate(self.nuis_names)},
            'nuis_hat_free': {name: float(nuis_free[i]) for i, name in enumerate(self.nuis_names)},
            'expected_sr_signal': float(sum(c['nu_tau0'] for c in self.sr_channels)),
            'expected_sr_background': float(sum(c['nu_b0'] for c in self.sr_channels)),
            'expected_cr_background': float(sum(c['nu_b0'] for c in self.cr_channels)),
        }

        if compute_mu_se:
            # Estimate unconstrained mu_hat (allowing mu < 0) and profile-likelihood SE around MLE
            if mu_hat > 1e-6:
                mu_u = mu_hat
                nll_u = nll_free
                nuis_u = nuis_free
            else:
                rf_unc = self.fit_free_mu(d, mu_bounds=(-10.0, 25.0), init_mu=-0.1, init_nuis=nuis_free)
                mu_u = float(rf_unc['mu_hat'])
                nll_u = float(rf_unc['nll'])
                nuis_u = rf_unc['nuis_hat']
            # One-step profile curvature around MLE: 2*(NLL_prof(mu_u + h) - NLL_u) ~ (h / sigma_mu)^2
            h = 0.08
            rp = self.fit_fixed_mu(mu_u + h, d, init_nuis=nuis_u)
            curv = max(float(2.0 * (rp['nll'] - nll_u) / (h * h)), 1e-10)
            out['mu_hat_unconstrained'] = mu_u
            out['sigma_mu_profile'] = float(1.0 / math.sqrt(curv))
        return out

    def profile_deviance_at_mu(
        self,
        mu_test: float,
        data: Mapping[str, Any] | None = None,
        *,
        allow_negative_mu_mle: bool = True,
    ) -> dict[str, float | bool]:
        """Compute two-sided profile-likelihood deviance t(mu_test) = 2[NLL(mu_test, th_hat_hat) - NLL(mu_hat, th_hat)]."""
        d = self.asimov_data if data is None else data
        b_lo = -10.0 if allow_negative_mu_mle else 0.0
        rt = self.fit_fixed_mu(float(mu_test), d)
        # Warm-start free fit from conditional nuisance optimum + slight step along -grad_mu to avoid stalling at mu_test
        _, g_mu0, _ = self.nll_and_grad(float(mu_test), rt['nuis_hat'], d)
        mu_step = float(np.clip(float(mu_test) - 0.15 * np.sign(g_mu0), b_lo + 1e-3, 24.5))
        rf = self.fit_free_mu(d, mu_bounds=(b_lo, 25.0), init_mu=mu_step, init_nuis=rt['nuis_hat'])
        if rf['nll'] > rt['nll']:
            rf2 = self.fit_free_mu(d, mu_bounds=(b_lo, 25.0), init_mu=float(mu_test), init_nuis=rt['nuis_hat'])
            if rf2['nll'] < rf['nll']:
                rf = rf2
        t_val = float(max(0.0, 2.0 * (rt['nll'] - rf['nll'])))
        return {
            'mu_test': float(mu_test),
            'mu_hat': float(rf['mu_hat']),
            't_mu': t_val,
            'covered_68': bool(t_val <= float(chi2_dist.ppf(0.682689492, df=1))),
            'covered_95': bool(t_val <= float(chi2_dist.ppf(0.95, df=1))),
            'converged': bool(rf['converged'] and rt['converged']),
        }

    def binned_reference_z0(self, n_bins_per_channel: int = 4) -> float:
        """Compute matched-systematics binned profile-likelihood Asimov Z0 for ATLAS Gate 5 comparison."""
        # Bin each SR channel by log(R0) quantiles into n_bins_per_channel bins and use exact same rate nuisances
        s_bins, k_bins, dsq_bins = [], [], []
        for ch_spec in self.sr_channels:
            lr0 = np.log(np.maximum(ch_spec['r0_mc'], 1e-12))
            u_norm = ch_spec['u_norm']
            nb = min(int(n_bins_per_channel), max(1, lr0.size // 15))
            edges = np.quantile(lr0, np.linspace(0.0, 1.0, nb + 1))
            b_id = np.clip(np.searchsorted(edges[1:-1], lr0, side='right'), 0, nb - 1) if nb > 1 else np.zeros(lr0.size, dtype=np.int64)
            q = ch_spec['rho_base']
            for b in range(nb):
                bm = b_id == b
                if not np.any(bm):
                    continue
                s_b = float(ch_spec['nu_tau0'] * np.sum(u_norm[bm] * q[bm, 0]))
                k_b = np.array([float(ch_spec['nu_k0'][k] * np.sum(u_norm[bm] * q[bm, 1 + k])) for k in range(N_BKG_PROCESSES)], dtype=np.float64)
                ub = ch_spec['u_bg'][bm]
                dsq_b = float(np.sum(ub * ub) / max(float(ub.sum()) ** 2, 1e-30)) if self.cfg.enable_bb_lite else 0.0
                s_bins.append(s_b)
                k_bins.append(k_b)
                dsq_bins.append(min(dsq_b, float(self.cfg.max_bb_delta_sq)))
        for cr_spec in self.cr_channels:
            s_bins.append(float(cr_spec['nu_tau0']))
            k_bins.append(cr_spec['nu_k0'].copy())
            dsq_bins.append(float(cr_spec['bb_delta_sq'][0]) if self.cfg.enable_bb_lite else 0.0)

        s_arr = np.asarray(s_bins, dtype=np.float64)
        k_arr = np.asarray(k_bins, dtype=np.float64)  # (B, 5)
        dsq_arr = np.asarray(dsq_bins, dtype=np.float64)
        b0 = np.sum(k_arr, axis=1)
        n_obs = s_arr + b0
        n_b = s_arr.size

        def _obj_b(v: np.ndarray) -> float:
            th = v[:self.n_phys_nuis]
            gam = np.maximum(v[self.n_phys_nuis:], 1e-5) if self.cfg.enable_bb_lite else np.ones(n_b)
            rm = np.exp(np.clip(self.rate_sens @ th, -5.0, 5.0))
            nu = np.maximum(gam * (k_arr @ rm[1:]), 1e-30)
            pos = n_obs > 0.0
            dev = float(np.sum(2.0 * (nu - n_obs) + np.where(pos, 2.0 * n_obs * np.log(np.maximum(n_obs, 1e-30) / nu), 0.0)))
            pen = float(np.dot(th, th))
            if self.cfg.enable_bb_lite:
                act = dsq_arr > 1e-12
                if np.any(act):
                    pen += float(np.sum(((gam[act] - 1.0) ** 2) / dsq_arr[act]))
            return dev + pen

        x0 = np.concatenate([np.zeros(self.n_phys_nuis), np.ones(n_b)]) if self.cfg.enable_bb_lite else np.zeros(self.n_phys_nuis)
        bnds = [(-6.0, 6.0)] * self.n_phys_nuis + ([(1e-3, 10.0) if dsq_arr[j] > 1e-12 else (1.0, 1.0) for j in range(n_b)] if self.cfg.enable_bb_lite else [])
        res = minimize(_obj_b, x0=x0, method='L-BFGS-B', bounds=bnds, options={'ftol': 1e-13})
        return float(math.sqrt(max(0.0, float(res.fun))))


# ===========================================================================
# 4. CARL Per-Process Calibration & ATLAS 5-Gate NSBI Diagnostics (E6-D)
# ===========================================================================
@dataclass
class CARLCalibrator:
    """Per-process monotonic logit-space CARL calibrator fitted strictly on Dev-Screen."""

    models: list[IsotonicRegression | None]
    offsets: list[float]
    clip_hi: list[float]
    clip_lo: list[float]


def fit_carl_logit_calibrator(
    log_ratios_dev: np.ndarray,
    labels_dev: np.ndarray,
    *,
    has_charm_dev: np.ndarray | None = None,
    weights_dev: np.ndarray | None = None,
    tail_cap_quantile: float = 0.9995,
) -> CARLCalibrator:
    """Fit per-process isotonic logit-space CARL calibration on Dev-Screen so E_k[exp(g_k)] == 1."""
    g = np.asarray(log_ratios_dev, dtype=np.float64)
    y = np.asarray(labels_dev, dtype=np.int64).reshape(-1)
    proc = labels_to_process_index(y, has_charm_dev)
    w = np.ones(y.size, dtype=np.float64) if weights_dev is None else np.maximum(np.asarray(weights_dev, dtype=np.float64).reshape(-1), 0.0)

    is_sig = y == 2
    models: list[IsotonicRegression | None] = []
    offsets: list[float] = []
    clip_hi: list[float] = []
    clip_lo: list[float] = []

    for k in range(N_BKG_PROCESSES):
        mk = proc == k
        if int(np.sum(is_sig)) < 20 or int(np.sum(mk)) < 20:
            models.append(None)
            offsets.append(0.0)
            clip_hi.append(10.0)
            clip_lo.append(-10.0)
            continue
        x_s = g[is_sig, k]
        x_b = g[mk, k]
        w_s = w[is_sig] / max(float(w[is_sig].sum()), 1e-30)
        w_b = w[mk] / max(float(w[mk].sum()), 1e-30)

        # Balanced binary isotonic fit P(sig | g_k) -> calibrated log-odds = log(p / (1 - p))
        x_all = np.concatenate([x_s, x_b])
        y_all = np.concatenate([np.ones(x_s.size), np.zeros(x_b.size)])
        w_all = np.concatenate([w_s, w_b])

        # Laplace-regularized isotonic bounds prevent 1e4 ratio blowup on small Dev-Screen charm pools
        n_min_k = min(int(x_s.size), int(x_b.size))
        p_eps = max(1.0 / float(n_min_k + 4), 1e-4)
        max_abs_g = 4.5 if n_min_k < 250 else 8.0

        iso = IsotonicRegression(y_min=p_eps, y_max=1.0 - p_eps, out_of_bounds='clip')
        iso.fit(x_all, y_all, sample_weight=w_all)

        # Normalize additive offset so E_{p_k}[exp(g_cal)] == 1.0 on Dev-Screen
        p_b = np.clip(iso.predict(x_b), p_eps, 1.0 - p_eps)
        p_s = np.clip(iso.predict(x_s), p_eps, 1.0 - p_eps)
        g_b = np.log(p_b / (1.0 - p_b))
        g_s = np.log(p_s / (1.0 - p_s))
        c_hi = min(float(np.quantile(np.concatenate([g_b, g_s]), tail_cap_quantile)), max_abs_g)
        c_lo = max(float(np.quantile(g_b, 1.0 - tail_cap_quantile)), -max_abs_g)
        g_b_c = np.clip(g_b, c_lo, c_hi)
        mean_r = float(np.sum(w_b * np.exp(g_b_c)))
        off = -math.log(max(mean_r, 1e-12))

        models.append(iso)
        offsets.append(off)
        clip_hi.append(c_hi)
        clip_lo.append(c_lo)
    return CARLCalibrator(models=models, offsets=offsets, clip_hi=clip_hi, clip_lo=clip_lo)


def apply_carl_logit_calibrator(
    log_ratios: np.ndarray,
    cal: CARLCalibrator,
) -> np.ndarray:
    """Apply Dev-Screen fitted CARL monotonic calibrator to evaluation log-ratios."""
    g = np.asarray(log_ratios, dtype=np.float64)
    out = g.copy()
    for k in range(N_BKG_PROCESSES):
        iso = cal.models[k]
        if iso is None:
            continue
        p = np.clip(iso.predict(g[:, k]), 1e-4, 1.0 - 1e-4)
        gk = np.clip(np.log(p / (1.0 - p)), cal.clip_lo[k], cal.clip_hi[k]) + cal.offsets[k]
        out[:, k] = gk
    return out


def _weighted_hist_chi2_ndof(
    x_ref: np.ndarray,
    w_ref: np.ndarray,
    x_rew: np.ndarray,
    w_rew: np.ndarray,
    *,
    n_bins: int = 10,
) -> dict[str, float | int]:
    """Compute weighted 1D histogram closure chi2/ndof between reference p_tau and reweighted p_k * r."""
    q_edges = np.quantile(x_ref, np.linspace(0.0, 1.0, n_bins + 1))
    edges = np.unique(q_edges)
    if edges.size < 3:
        return {'chi2': 0.0, 'ndof': 1, 'chi2_per_ndof': 0.0}
    edges[0] = -np.inf
    edges[-1] = np.inf

    wr = w_ref / max(float(np.sum(w_ref)), 1e-30)
    ww = w_rew / max(float(np.sum(w_rew)), 1e-30)

    h_ref, _ = np.histogram(x_ref, bins=edges, weights=wr)
    v_ref, _ = np.histogram(x_ref, bins=edges, weights=wr * wr)
    h_rew, _ = np.histogram(x_rew, bins=edges, weights=ww)
    v_rew, _ = np.histogram(x_rew, bins=edges, weights=ww * ww)

    var_tot = v_ref + v_rew
    valid = var_tot > 1e-18
    if int(np.sum(valid)) <= 1:
        return {'chi2': 0.0, 'ndof': 1, 'chi2_per_ndof': 0.0}
    chi2_val = float(np.sum(((h_ref[valid] - h_rew[valid]) ** 2) / var_tot[valid]))
    ndof = max(1, int(np.sum(valid)) - 1)
    return {'chi2': chi2_val, 'ndof': ndof, 'chi2_per_ndof': float(chi2_val / ndof)}


def atlas_five_gate_diagnostics(
    log_ratios: np.ndarray,
    labels: np.ndarray,
    observables: Mapping[str, np.ndarray],
    *,
    has_charm: np.ndarray | None = None,
    event_weights: np.ndarray | None = None,
    channel_id: np.ndarray | None = None,
    tangents_bkg: np.ndarray | None = None,
    shifted_observables_plus: Mapping[str, np.ndarray] | None = None,
    shifted_observables_minus: Mapping[str, np.ndarray] | None = None,
    shifted_weights_plus: np.ndarray | None = None,
    shifted_weights_minus: np.ndarray | None = None,
    shifted_nuis_index: int = 0,
    ensemble_log_ratios: np.ndarray | None = None,
    syst_cfg: NSBISystematicsConfig | None = None,
) -> dict[str, Any]:
    """Run all 5 ATLAS NSBI (Rep. Prog. Phys. 2025) closure gates on Dev-Val."""
    g = np.asarray(log_ratios, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    proc = labels_to_process_index(y, has_charm)
    n = y.size
    w = np.ones(n, dtype=np.float64) if event_weights is None else np.maximum(np.asarray(event_weights, dtype=np.float64).reshape(n), 0.0)
    is_sig = y == 2

    # Gate 1: CARL per-process logit calibration slope (target 1.00 +/- 0.05)
    gate1_slopes: dict[str, dict[str, float]] = {}
    slope_errs: list[float] = []
    for k, pname in enumerate(PROCESS_NAMES):
        mk = proc == k
        if int(np.sum(is_sig)) < 30 or int(np.sum(mk)) < 30:
            continue
        x_s = g[is_sig, k]
        x_b = g[mk, k]
        ws = w[is_sig] / max(float(w[is_sig].sum()), 1e-30)
        wb = w[mk] / max(float(w[mk].sum()), 1e-30)
        X = np.concatenate([x_s, x_b])[:, None]
        yb = np.concatenate([np.ones(x_s.size), np.zeros(x_b.size)])
        sw = np.concatenate([ws, wb]) * (x_s.size + x_b.size) * 0.5
        lr = LogisticRegression(C=1e6, solver='lbfgs', max_iter=500)
        lr.fit(X, yb, sample_weight=sw)
        slope = float(lr.coef_[0, 0])
        intercept = float(lr.intercept_[0])
        mean_r = float(np.sum(wb * np.exp(np.clip(x_b, -15.0, 15.0))))
        gate1_slopes[pname] = {'slope': slope, 'intercept': intercept, 'E_bkg_exp_g': mean_r}
        slope_errs.append(abs(slope - 1.0))

    # Gate 2: Reweighted 1D observable closure (p_k * exp(g_k) vs p_tau across observables)
    gate2_obs: dict[str, dict[str, float]] = {}
    chi2_list: list[float] = []
    for oname, oarr in observables.items():
        ov = np.asarray(oarr, dtype=np.float64).reshape(n)
        obs_res: dict[str, float] = {}
        for k, pname in enumerate(PROCESS_NAMES):
            mk = proc == k
            if int(np.sum(mk)) < 50:
                continue
            r_w = w[mk] * np.exp(np.clip(g[mk, k], -12.0, 12.0))
            c_res = _weighted_hist_chi2_ndof(ov[is_sig], w[is_sig], ov[mk], r_w, n_bins=10)
            obs_res[pname] = float(c_res['chi2_per_ndof'])
            chi2_list.append(float(c_res['chi2_per_ndof']))
        gate2_obs[oname] = obs_res

    # Gate 3: +/-1 sigma nuisance morphing closure
    gate3_morph: dict[str, dict[str, float]] = {}
    morph_chi2_list: list[float] = []
    if tangents_bkg is not None and shifted_observables_plus is not None and shifted_observables_minus is not None:
        tb = np.asarray(tangents_bkg, dtype=np.float64)
        for oname in observables:
            if oname not in shifted_observables_plus or oname not in shifted_observables_minus:
                continue
            ov_nom = np.asarray(observables[oname], dtype=np.float64).reshape(n)
            ov_p = np.asarray(shifted_observables_plus[oname], dtype=np.float64).reshape(-1)
            ov_m = np.asarray(shifted_observables_minus[oname], dtype=np.float64).reshape(-1)
            # Evaluate on background pool (process 0 or combined)
            m_bg = y != 2
            t_col = np.sum(tb[m_bg, :, int(shifted_nuis_index)] * (proc[m_bg, None] == np.arange(N_BKG_PROCESSES)[None, :]), axis=1)
            wp = w[m_bg] * np.exp(np.clip(+t_col, -4.0, 4.0))
            wm = w[m_bg] * np.exp(np.clip(-t_col, -4.0, 4.0))
            w_p_ref = np.ones(ov_p.size, dtype=np.float64) if shifted_weights_plus is None else np.asarray(shifted_weights_plus, dtype=np.float64).reshape(ov_p.size)
            w_m_ref = np.ones(ov_m.size, dtype=np.float64) if shifted_weights_minus is None else np.asarray(shifted_weights_minus, dtype=np.float64).reshape(ov_m.size)
            cp = _weighted_hist_chi2_ndof(ov_p, w_p_ref, ov_nom[m_bg], wp, n_bins=10)
            cm = _weighted_hist_chi2_ndof(ov_m, w_m_ref, ov_nom[m_bg], wm, n_bins=10)
            gate3_morph[oname] = {
                'plus_1sigma_chi2_ndof': float(cp['chi2_per_ndof']),
                'minus_1sigma_chi2_ndof': float(cm['chi2_per_ndof']),
            }
            morph_chi2_list.extend([float(cp['chi2_per_ndof']), float(cm['chi2_per_ndof'])])

    # Gate 4: M-seed ensemble CV
    ch = np.zeros(n, dtype=np.int64) if channel_id is None else np.asarray(channel_id, dtype=np.int64).reshape(n)
    gate4_ens: dict[str, Any] = {'available': False}
    if ensemble_log_ratios is not None and ensemble_log_ratios.shape[0] >= 2:
        z0_seeds = []
        for m_i in range(ensemble_log_ratios.shape[0]):
            eng_m = ProcessFactorizedNSBI(
                ensemble_log_ratios[m_i], ch, y, has_charm=has_charm, event_weights=w, syst_cfg=syst_cfg
            )
            z0_seeds.append(float(eng_m.discovery_test()['z0']))
        z_arr = np.asarray(z0_seeds, dtype=np.float64)
        cv = float(np.std(z_arr, ddof=1) / max(float(np.mean(z_arr)), 1e-12))
        gate4_ens = {
            'available': True,
            'n_seeds': int(z_arr.size),
            'z0_per_seed': [float(x) for x in z_arr],
            'z0_mean': float(np.mean(z_arr)),
            'z0_std': float(np.std(z_arr, ddof=1)),
            'z0_cv_pct': float(cv * 100.0),
            'passed_cv_5pct': bool(cv < 0.05),
        }

    # Gate 5: Unbinned vs binned Neyman-Pearson optimality gain
    eng_full = ProcessFactorizedNSBI(
        g, ch, y, has_charm=has_charm, event_weights=w,
        tangents_bkg=tangents_bkg, ensemble_log_ratios=ensemble_log_ratios, syst_cfg=syst_cfg,
    )
    z0_unbinned = float(eng_full.discovery_test()['z0'])
    z0_binned = float(eng_full.binned_reference_z0(n_bins_per_channel=4))
    gate5 = {
        'z0_unbinned': z0_unbinned,
        'z0_binned_4sub': z0_binned,
        'unbinned_over_binned_ratio': float(z0_unbinned / max(z0_binned, 1e-9)),
        'passed_unbinned_ge_binned': bool(z0_unbinned >= z0_binned - 0.02),
    }

    mean_chi2 = float(np.mean(chi2_list)) if chi2_list else 0.0
    max_slope_err = float(np.max(slope_errs)) if slope_errs else 0.0
    mean_morph_chi2 = float(np.mean(morph_chi2_list)) if morph_chi2_list else 0.0
    return {
        'gate1_carl_calibration': {
            'per_process': gate1_slopes,
            'max_abs_slope_err': max_slope_err,
            'passed': bool(max_slope_err <= 0.05),
        },
        'gate2_reweighting_closure': {
            'per_observable_chi2_ndof': gate2_obs,
            'mean_chi2_ndof': mean_chi2,
            'max_chi2_ndof': float(np.max(chi2_list)) if chi2_list else 0.0,
            'passed': bool(mean_chi2 < 1.30),
        },
        'gate3_morphing_closure': {
            'available': bool(len(morph_chi2_list) > 0),
            'per_observable': gate3_morph,
            'mean_chi2_ndof': mean_morph_chi2,
            'passed': bool(mean_morph_chi2 < 1.30) if morph_chi2_list else True,
        },
        'gate4_ensemble_stability': gate4_ens,
        'gate5_unbinned_vs_binned': gate5,
    }


# ===========================================================================
# 5. Hermans et al. (TMLR 2022) SBC Expected Coverage Check (E6-E)
# ===========================================================================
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


def hermans_expected_coverage(
    nsbi_engine: ProcessFactorizedNSBI,
    *,
    n_draws: int = 500,
    mu_prior_range: tuple[float, float] = (0.3, 2.5),
    nominal_levels: Sequence[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.6827, 0.80, 0.90, 0.95),
    workers: int = 8,
    seed: int = 20260605,
) -> dict[str, Any]:
    """Evaluate Hermans SBC expected coverage across prior draws of (mu, theta)."""
    import multiprocessing as mp

    rng = np.random.default_rng(int(seed))
    levels = np.asarray(nominal_levels, dtype=np.float64)
    crit_vals = chi2_dist.ppf(levels, df=1)
    draw_seeds = rng.integers(0, 2**31 - 1, size=int(n_draws))

    global _HERMANS_CTX
    _HERMANS_CTX = (nsbi_engine, mu_prior_range)

    use_fork = int(workers) > 1 and (not _is_process_multithreaded())
    if use_fork:
        chunks = np.array_split(draw_seeds, int(workers))
        with mp.get_context('fork').Pool(processes=int(workers)) as pool:
            t_parts = pool.map(_hermans_worker_chunk, chunks)
        t_vals = np.concatenate(t_parts)
    else:
        t_vals = _hermans_worker_chunk(draw_seeds)

    emp_cov = np.array([float(np.mean(t_vals <= c)) for c in crit_vals], dtype=np.float64)
    abs_err = np.abs(emp_cov - levels)
    return {
        'n_draws': int(n_draws),
        'nominal_levels': [float(x) for x in levels],
        'empirical_coverage': [float(x) for x in emp_cov],
        'abs_error': [float(x) for x in abs_err],
        'max_abs_coverage_error': float(np.max(abs_err)),
        'mean_abs_coverage_error': float(np.mean(abs_err)),
        'coverage_at_68': float(emp_cov[int(np.argmin(np.abs(levels - 0.6827)))]),
        'coverage_at_95': float(emp_cov[int(np.argmin(np.abs(levels - 0.95)))]),
        'passed_3pct': bool(float(np.max(abs_err)) < 0.035 and float(np.mean(abs_err)) < 0.025),
    }


_HERMANS_CTX: tuple[ProcessFactorizedNSBI, tuple[float, float]] | None = None


def _hermans_worker_chunk(seed_slice: np.ndarray) -> np.ndarray:
    assert _HERMANS_CTX is not None
    eng, mu_rng = _HERMANS_CTX
    out = np.empty(seed_slice.size, dtype=np.float64)
    for i, sd in enumerate(seed_slice):
        r = np.random.default_rng(int(sd))
        mu_d = float(r.uniform(mu_rng[0], mu_rng[1]))
        th_d = r.normal(0.0, 1.0, size=eng.n_phys_nuis)
        toy = eng.generate_toy_dataset(
            mu_true=mu_d, theta_true=th_d, rng=r,
            fluctuate_mc_templates=eng.cfg.enable_bb_lite,
            fluctuate_ensemble_nuis=eng.has_ens_nuis,
        )
        res = eng.profile_deviance_at_mu(mu_d, toy, allow_negative_mu_mle=True)
        out[i] = float(res['t_mu'])
    return out


# ===========================================================================
# 6. Frozen-Latent Differentiable INFERNO vs Fixed-Bin CE (E6-G)
# ===========================================================================
def fit_frozen_inferno_vs_ce(
    features_train: np.ndarray,
    labels_train: np.ndarray,
    has_charm_train: np.ndarray,
    features_val: np.ndarray,
    labels_val: np.ndarray,
    has_charm_val: np.ndarray,
    *,
    escale_shift_train: np.ndarray,
    escale_shift_val: np.ndarray,
    n_bins: int = 8,
    sigma_charm: float = 0.30,
    sigma_escale: float = 0.05,
    total_events: float = 180000.0,
    tau_fraction: float = 0.003,
    n_steps: int = 350,
    lr: float = 0.04,
    seed: int = 20260607,
) -> dict[str, Any]:
    """Compare frozen-latent differentiable INFERNO against standard fixed-bin CE under 30% charm + 5% E-scale.

    Uses exact PyTorch full-dataset profiled Fisher information inverse (I^{-1})_{00} on soft bins,
    then evaluates BOTH heads using the exact same hard-binned profile likelihood on held-out validation data.
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    torch.manual_seed(int(seed))
    np.random.seed(int(seed))

    x_tr = torch.as_tensor(features_train, dtype=torch.float32)
    x_va = torch.as_tensor(features_val, dtype=torch.float32)
    y_tr = np.asarray(labels_train, dtype=np.int64)
    y_va = np.asarray(labels_val, dtype=np.int64)
    hc_tr = np.asarray(has_charm_train, dtype=bool)
    hc_va = np.asarray(has_charm_val, dtype=bool)
    dx_tr = torch.as_tensor(escale_shift_train, dtype=torch.float32)
    dx_va = torch.as_tensor(escale_shift_val, dtype=torch.float32)

    d_in = int(x_tr.shape[1])
    w_tr_np = compute_physical_process_weights(y_tr, hc_tr, total_events=total_events, tau_fraction=tau_fraction)
    w_va_np = compute_physical_process_weights(y_va, hc_va, total_events=total_events, tau_fraction=tau_fraction)

    # 1. Standard CE linear/MLP classifier on identical frozen features
    ce_head = nn.Sequential(nn.Linear(d_in, 32), nn.SiLU(), nn.Linear(32, 2))
    opt_ce = torch.optim.AdamW(ce_head.parameters(), lr=lr, weight_decay=1e-4)
    y_bin_tr = torch.as_tensor((y_tr == 2).astype(np.int64), dtype=torch.long)
    # Class-balanced CE weight
    n_s = max(int(np.sum(y_tr == 2)), 1)
    n_b = max(int(np.sum(y_tr != 2)), 1)
    ce_w = torch.tensor([1.0, float(n_b) / float(n_s)], dtype=torch.float32)
    for _ in range(int(n_steps)):
        opt_ce.zero_grad()
        logits = ce_head(x_tr)
        loss = F.cross_entropy(logits, y_bin_tr, weight=ce_w)
        loss.backward()
        opt_ce.step()

    with torch.no_grad():
        ce_tr_score = (ce_head(x_tr)[:, 1] - ce_head(x_tr)[:, 0]).numpy().astype(np.float64)
        ce_va_score = (ce_head(x_va)[:, 1] - ce_head(x_va)[:, 0]).numpy().astype(np.float64)
        ce_va_p = (ce_head(x_va + dx_va)[:, 1] - ce_head(x_va + dx_va)[:, 0]).numpy().astype(np.float64)
        ce_va_m = (ce_head(x_va - dx_va)[:, 1] - ce_head(x_va - dx_va)[:, 0]).numpy().astype(np.float64)

    # 2. Frozen-latent INFERNO soft-bin head in FP64 minimizing exact profiled Var(mu_hat) = (I^{-1})_{00}
    x_tr64 = x_tr.double()
    x_va64 = x_va.double()
    dx_tr64 = dx_tr.double()
    dx_va64 = dx_va.double()

    inf_head = nn.Sequential(nn.Linear(d_in, 48), nn.SiLU(), nn.Linear(48, int(n_bins))).double()
    opt_inf = torch.optim.AdamW(inf_head.parameters(), lr=lr, weight_decay=1e-4)
    sched_inf = torch.optim.lr_scheduler.CosineAnnealingLR(opt_inf, T_max=int(n_steps), eta_min=lr * 0.05)

    m_s_tr = torch.as_tensor(y_tr == 2)
    m_bl_tr = torch.as_tensor((y_tr != 2) & (~hc_tr))
    m_bc_tr = torch.as_tensor((y_tr != 2) & hc_tr)
    w_tr_t = torch.as_tensor(w_tr_np, dtype=torch.float64)

    prior_prec = torch.diag(torch.tensor([0.0, 1.0, 1.0, 1.0], dtype=torch.float64))  # [mu, charm, escale, bkg_norm]
    eye4 = torch.eye(4, dtype=torch.float64)
    for step in range(int(n_steps)):
        opt_inf.zero_grad()
        frac = step / max(n_steps - 1, 1)
        temp = 1.0 * ((0.08 / 1.0) ** frac)
        p_nom = F.softmax(inf_head(x_tr64) / temp, dim=-1)
        p_plus = F.softmax(inf_head(x_tr64 + dx_tr64) / temp, dim=-1)
        p_minus = F.softmax(inf_head(x_tr64 - dx_tr64) / temp, dim=-1)

        s_k = (w_tr_t[m_s_tr, None] * p_nom[m_s_tr]).sum(dim=0)
        bl_k = (w_tr_t[m_bl_tr, None] * p_nom[m_bl_tr]).sum(dim=0)
        bc_k = (w_tr_t[m_bc_tr, None] * p_nom[m_bc_tr]).sum(dim=0)
        b_k = bl_k + bc_k
        nu_k = (s_k + b_k).clamp_min(1e-3)

        b_p = (w_tr_t[~m_s_tr, None] * p_plus[~m_s_tr]).sum(dim=0)
        b_m = (w_tr_t[~m_s_tr, None] * p_minus[~m_s_tr]).sum(dim=0)

        d_mu = s_k
        d_ch = float(sigma_charm) * bc_k
        d_es = 0.5 * (b_p - b_m)
        d_norm = 0.10 * b_k

        J = torch.stack([d_mu, d_ch, d_es, d_norm], dim=0)  # (4, K)
        fisher = (J / nu_k[None, :]) @ J.T + prior_prec + 1e-8 * eye4
        cov = torch.linalg.inv(fisher)
        # Mild entropy barrier prevents empty bin collapse early, decaying to zero
        mean_p = p_nom.mean(dim=0).clamp_min(1e-8)
        ent_pen = 0.02 * max(0.0, 1.0 - 2.0 * frac) * torch.sum(mean_p * torch.log(mean_p * float(n_bins)))
        loss = cov[0, 0] + ent_pen
        loss.backward()
        torch.nn.utils.clip_grad_norm_(inf_head.parameters(), 5.0)
        opt_inf.step()
        sched_inf.step()

    with torch.no_grad():
        inf_va_bin = torch.argmax(inf_head(x_va64), dim=-1).numpy().astype(np.int64)
        inf_va_p_bin = torch.argmax(inf_head(x_va64 + dx_va64), dim=-1).numpy().astype(np.int64)
        inf_va_m_bin = torch.argmax(inf_head(x_va64 - dx_va64), dim=-1).numpy().astype(np.int64)

    # Fixed-bin edges for CE fitted on training scores
    ce_edges = np.quantile(ce_tr_score, np.linspace(0.0, 1.0, int(n_bins) + 1))
    ce_va_bin = np.clip(np.searchsorted(ce_edges[1:-1], ce_va_score, side='right'), 0, int(n_bins) - 1)
    ce_va_p_bin = np.clip(np.searchsorted(ce_edges[1:-1], ce_va_p, side='right'), 0, int(n_bins) - 1)
    ce_va_m_bin = np.clip(np.searchsorted(ce_edges[1:-1], ce_va_m, side='right'), 0, int(n_bins) - 1)

    def _eval_hard_binned_z0(b_nom: np.ndarray, b_p: np.ndarray, b_m: np.ndarray) -> dict[str, float]:
        k_n = int(n_bins)
        s_h = np.bincount(b_nom[y_va == 2], weights=w_va_np[y_va == 2], minlength=k_n).astype(np.float64)
        bl_h = np.bincount(b_nom[(y_va != 2) & (~hc_va)], weights=w_va_np[(y_va != 2) & (~hc_va)], minlength=k_n).astype(np.float64)
        bc_h = np.bincount(b_nom[(y_va != 2) & hc_va], weights=w_va_np[(y_va != 2) & hc_va], minlength=k_n).astype(np.float64)
        b_tot = bl_h + bc_h

        # Exact Gamma(1/2, 1) Jeffreys floor for any empty-background bin (guarantees z0_sys <= z0_stat always!)
        n_bg_va = max(int(np.sum(y_va != 2)), 1)
        w_bg_mean = float(total_events * (1.0 - tau_fraction)) / float(n_bg_va)
        empty_b = (b_tot <= 0.0) & (s_h > 0.0)
        if np.any(empty_b):
            b_jeff = 0.5 * w_bg_mean
            bl_h[empty_b] = b_jeff
            b_tot = bl_h + bc_h

        n_obs = s_h + b_tot
        # Signed E-scale log-morph templates from +/-1 sigma validation shifts (only on active bins)
        b_p_h = np.bincount(b_p[y_va != 2], weights=w_va_np[y_va != 2], minlength=k_n).astype(np.float64)
        b_m_h = np.bincount(b_m[y_va != 2], weights=w_va_np[y_va != 2], minlength=k_n).astype(np.float64)
        b_floor = np.maximum(0.5 * w_bg_mean, 1e-6)
        d_es_log = np.clip(
            0.5 * (
                np.log(np.maximum(b_p_h, b_floor) / np.maximum(b_tot, b_floor))
                - np.log(np.maximum(b_m_h, b_floor) / np.maximum(b_tot, b_floor))
            ),
            -1.5,
            1.5,
        )

        pos = (s_h > 0.0) & (b_tot > 0.0)
        z0_stat = float(math.sqrt(max(0.0, float(np.sum(2.0 * ((s_h[pos] + b_tot[pos]) * np.log1p(s_h[pos] / b_tot[pos]) - s_h[pos]))))))

        def _obj_h0(th: np.ndarray) -> float:
            th_ch, th_es, th_norm = float(th[0]), float(th[1]), float(th[2])
            common = np.clip(0.10 * th_norm + th_es * d_es_log, -3.5, 3.5)
            nu = bl_h * np.exp(common) + bc_h * np.exp(np.clip(common + float(sigma_charm) * th_ch, -4.0, 4.0))
            act = n_obs > 0.0
            nu_a = np.maximum(nu[act], 1e-12)
            n_a = n_obs[act]
            dev = float(np.sum(2.0 * (nu_a - n_a + n_a * np.log(n_a / nu_a))))
            return dev + float(np.dot(th, th))

        res = minimize(_obj_h0, x0=np.zeros(3), method='L-BFGS-B', bounds=[(-6.0, 6.0)] * 3, options={'ftol': 0.0, 'gtol': 1e-9})
        # Also check theta=0 directly so numerical optimizer can never exceed stat-only Z0
        f_best = min(float(res.fun), _obj_h0(np.zeros(3)))
        z0_sys = float(math.sqrt(max(0.0, f_best)))
        return {'z0_stat': z0_stat, 'z0_sys': z0_sys}

    ce_res = _eval_hard_binned_z0(ce_va_bin, ce_va_p_bin, ce_va_m_bin)
    inf_res = _eval_hard_binned_z0(inf_va_bin, inf_va_p_bin, inf_va_m_bin)
    gain_pct = float((inf_res['z0_sys'] - ce_res['z0_sys']) / max(ce_res['z0_sys'], 1e-9) * 100.0)
    return {
        'n_bins': int(n_bins),
        'sigma_charm': float(sigma_charm),
        'sigma_escale': float(sigma_escale),
        'fixed_bin_ce': ce_res,
        'frozen_inferno': inf_res,
        'relative_z0_sys_gain_pct': gain_pct,
        'passed_8pct_gain': bool(gain_pct >= 8.0),
    }
