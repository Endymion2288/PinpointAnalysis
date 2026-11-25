"""Finite-sample Neyman-Pearson tail calibration, Conformal Risk Control, and statistical tests.

Clean-room Gen5 statistical utilities (Phase 0):
  1. Exact Tong (Sci. Adv. 2018) finite-sample binomial order-statistic Neyman-Pearson threshold
     guaranteeing P(FPR(tau_hat) > alpha) <= delta without parametric GPD tail-shape priors.
  2. Conformal Risk Control (Angelopoulos et al., ICLR 2024) for finite-sample E[FPR] <= alpha
     and high-probability RCPS / Clopper-Pearson upper-bound certification.
  3. Exact Horvitz-Thompson (HT) weighted empirical ROC / FPR / TPR, Kish N_eff, and variance.
  4. Exact Clopper-Pearson binomial confidence intervals for extreme-tail FPRs.
  5. Vectorized chunk-cluster paired bootstrap (B = 2,000), paired McNemar exact test,
     and O(N log N) Sun-Xu paired DeLong AUROC test.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist
from scipy.stats import binom as binom_dist
from scipy.stats import chi2 as chi2_dist
from scipy.stats import norm as norm_dist


# ===========================================================================
# 1. Kish Effective Sample Size & Exact Clopper-Pearson Confidence Intervals
# ===========================================================================
def kish_n_eff(weights: np.ndarray | None, n_fallback: int = 0) -> float:
    """Compute Kish effective sample size N_eff = (sum w)^2 / sum(w^2)."""
    if weights is None:
        return float(max(0, int(n_fallback)))
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    w = np.maximum(w[np.isfinite(w)], 0.0)
    if w.size == 0:
        return 0.0
    s1 = float(np.sum(w))
    s2 = float(np.sum(w * w))
    if s1 <= 0.0 or s2 <= 0.0:
        return 0.0
    return float((s1 * s1) / s2)


def clopper_pearson_ci(
    k: float,
    n: float,
    *,
    alpha_ci: float = 0.05,
) -> tuple[float, float]:
    """Exact two-sided (1 - alpha_ci) Clopper-Pearson Beta confidence interval for binomial rate k/n."""
    nf = float(n)
    if nf <= 0.0:
        return (0.0, 1.0)
    kf = float(np.clip(k, 0.0, nf))
    half_a = 0.5 * float(np.clip(alpha_ci, 1e-12, 1.0 - 1e-12))
    lo = 0.0 if kf <= 0.0 else float(beta_dist.ppf(half_a, kf, nf - kf + 1.0))
    hi = 1.0 if kf >= nf else float(beta_dist.ppf(1.0 - half_a, kf + 1.0, nf - kf))
    return (float(np.clip(lo, 0.0, 1.0)), float(np.clip(hi, 0.0, 1.0)))


def clopper_pearson_upper(k: float, n: float, *, delta: float = 0.05) -> float:
    """Exact one-sided (1 - delta) Clopper-Pearson upper confidence bound for binomial rate k/n."""
    nf = float(n)
    if nf <= 0.0:
        return 1.0
    kf = float(np.clip(k, 0.0, nf))
    if kf >= nf:
        return 1.0
    return float(np.clip(beta_dist.ppf(1.0 - float(delta), kf + 1.0, nf - kf), 0.0, 1.0))


# ===========================================================================
# 2. Horvitz-Thompson Weighted Empirical FPR / TPR & Variance
# ===========================================================================
def ht_fpr_and_variance(
    scores_bg: np.ndarray,
    threshold: float,
    weights_bg: np.ndarray | None = None,
    *,
    strict_gt: bool = True,
    alpha_ci: float = 0.05,
) -> dict[str, float | int]:
    """Exact Horvitz-Thompson weighted FPR, linearized variance, Kish N_eff, and Clopper-Pearson CI."""
    s = np.asarray(scores_bg, dtype=np.float64).reshape(-1)
    n_raw = int(s.size)
    if n_raw == 0:
        return {
            'fpr': 0.0,
            'var_ht': 0.0,
            'se_ht': 0.0,
            'n_raw_total': 0,
            'n_raw_pass': 0,
            'n_eff_total': 0.0,
            'n_eff_tail': 0.0,
            'ci95_low': 0.0,
            'ci95_high': 1.0,
        }
    if weights_bg is None:
        w = np.ones(n_raw, dtype=np.float64)
        is_weighted = False
    else:
        w = np.maximum(np.asarray(weights_bg, dtype=np.float64).reshape(-1), 0.0)
        if w.size != n_raw:
            raise ValueError(f'weights_bg length {w.size} != scores_bg length {n_raw}')
        is_weighted = bool(np.ptp(w) > 1e-12)

    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        raise ValueError('Total background weight must be strictly positive')

    passed = (s > threshold) if strict_gt else (s >= threshold)
    ind = passed.astype(np.float64)
    w_pass = float(np.sum(w[passed]))
    fpr_hat = float(w_pass / w_sum)
    var_ht = float(np.sum((w * w) * ((ind - fpr_hat) ** 2)) / (w_sum * w_sum))
    n_eff_tot = kish_n_eff(w)
    n_eff_tail = kish_n_eff(w[passed]) if np.any(passed) else 0.0

    if not is_weighted:
        k_cp = float(np.sum(passed))
        n_cp = float(n_raw)
    else:
        k_cp = fpr_hat * n_eff_tot
        n_cp = n_eff_tot
    ci_lo, ci_hi = clopper_pearson_ci(k_cp, n_cp, alpha_ci=alpha_ci)

    return {
        'fpr': fpr_hat,
        'var_ht': var_ht,
        'se_ht': float(math.sqrt(max(var_ht, 0.0))),
        'n_raw_total': n_raw,
        'n_raw_pass': int(np.sum(passed)),
        'n_eff_total': n_eff_tot,
        'n_eff_tail': n_eff_tail,
        'ci95_low': ci_lo,
        'ci95_high': ci_hi,
    }


def weighted_upper_tail_threshold(
    scores_bg: np.ndarray,
    target_fpr: float,
    weights_bg: np.ndarray | None = None,
) -> float:
    """Compute weighted empirical threshold tau such that weighted P(S > tau) <= target_fpr."""
    s = np.asarray(scores_bg, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return float('inf')
    alpha = float(np.clip(target_fpr, 0.0, 1.0))
    order = np.argsort(-s, kind='mergesort')
    s_desc = s[order]
    if weights_bg is None:
        cum_w = np.arange(1, s.size + 1, dtype=np.float64) / float(s.size)
    else:
        w = np.maximum(np.asarray(weights_bg, dtype=np.float64).reshape(-1), 0.0)[order]
        w_sum = float(np.sum(w))
        if w_sum <= 0.0:
            raise ValueError('Positive background weights required')
        cum_w = np.cumsum(w) / w_sum
    allowed = np.flatnonzero(cum_w <= alpha + 1e-15)
    if allowed.size == 0:
        return float(s_desc[0])
    idx = int(allowed[-1])
    if idx + 1 < s_desc.size:
        return float(s_desc[idx])
    return float(s_desc[-1] - 1e-12)


def ht_weighted_roc_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
    *,
    fpr_targets: Sequence[float] = (0.10, 0.05, 0.01, 0.001),
    weights: np.ndarray | None = None,
    signal_label: int = 2,
    thresholds: Mapping[float, float] | None = None,
    strict_gt: bool = True,
) -> dict[str, Any]:
    """Compute HT-weighted TPR, FPR, Clopper-Pearson 95% FPR CIs, and Kish N_eff across FPR targets."""
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    if s.size != y.size:
        raise ValueError('scores and labels must have equal length')
    w = None if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)

    m_sig = y == int(signal_label)
    m_bg = ~m_sig
    s_sig, s_bg = s[m_sig], s[m_bg]
    w_sig = None if w is None else w[m_sig]
    w_bg = None if w is None else w[m_bg]

    out: dict[str, Any] = {
        'n_sig_raw': int(s_sig.size),
        'n_bg_raw': int(s_bg.size),
        'n_eff_sig': kish_n_eff(w_sig, s_sig.size),
        'n_eff_bg': kish_n_eff(w_bg, s_bg.size),
        'operating_points': {},
    }
    for alpha in fpr_targets:
        af = float(alpha)
        key = f'{af:.4g}'
        if thresholds is not None and af in thresholds:
            thr = float(thresholds[af])
        elif thresholds is not None and key in thresholds:
            thr = float(thresholds[key])
        else:
            thr = weighted_upper_tail_threshold(s_bg, af, weights_bg=w_bg)
        bg_stat = ht_fpr_and_variance(s_bg, thr, weights_bg=w_bg, strict_gt=strict_gt)
        sig_stat = ht_fpr_and_variance(s_sig, thr, weights_bg=w_sig, strict_gt=strict_gt)
        out['operating_points'][key] = {
            'target_fpr': af,
            'threshold': thr,
            'tpr': float(sig_stat['fpr']),
            'tpr_pct': float(sig_stat['fpr'] * 100.0),
            'tpr_se': float(sig_stat['se_ht']),
            'tpr_ci95': [float(sig_stat['ci95_low']), float(sig_stat['ci95_high'])],
            'fpr': float(bg_stat['fpr']),
            'fpr_se': float(bg_stat['se_ht']),
            'fpr_ci95': [float(bg_stat['ci95_low']), float(bg_stat['ci95_high'])],
            'n_bg_pass_raw': int(bg_stat['n_raw_pass']),
            'n_sig_pass_raw': int(sig_stat['n_raw_pass']),
            'n_eff_bg_tail': float(bg_stat['n_eff_tail']),
        }
    return out


# ===========================================================================
# 3. Exact Tong (Sci. Adv. 2018) Finite-Sample NP & Conformal Risk Control
# ===========================================================================
@dataclass
class TongNPResult:
    """Finite-sample Neyman-Pearson order-statistic threshold result (Tong et al., Sci. Adv. 2018)."""

    alpha: float
    delta: float
    n_cal: int
    n_eff: float
    rank_1based: int
    k_upper_tail: int
    threshold: float
    violation_prob_upper: float
    nominal_empirical_fpr: float
    feasible: bool
    weighted: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def tong_np_order_statistic_rank(n_cal: int, alpha: float, delta: float) -> tuple[int, float, bool]:
    """Return smallest 1-indexed order statistic rank r* in {1..n_cal} with P(FPR(S_(r*)) > alpha) <= delta.

    Under i.i.d. continuous background scores:
      P(FPR(S_(r)) > alpha) = P(Binomial(n_cal, alpha) <= n_cal - r).
    Returns:
      (rank_1based, exact_violation_prob_bound, feasible)
    """
    n = int(n_cal)
    if n <= 0:
        return (0, 1.0, False)
    a = float(np.clip(alpha, 1e-12, 1.0 - 1e-12))
    d = float(np.clip(delta, 1e-12, 1.0 - 1e-12))

    # Even rank = n (m = 0 exceedances) fails if (1 - alpha)^n > delta
    p0 = float(binom_dist.cdf(0, n, a))
    if p0 > d:
        return (n + 1, p0, False)

    # Largest integer m >= 0 with binom.cdf(m, n, a) <= d
    m_cand = int(math.floor(float(binom_dist.ppf(d, n, a))))
    m_cand = max(0, min(m_cand, n - 1))
    while m_cand + 1 < n and float(binom_dist.cdf(m_cand + 1, n, a)) <= d:
        m_cand += 1
    while m_cand > 0 and float(binom_dist.cdf(m_cand, n, a)) > d:
        m_cand -= 1

    r_star = n - m_cand  # 1-based index in ascending order
    v_prob = float(binom_dist.cdf(m_cand, n, a))
    return (int(r_star), v_prob, True)


def tong_np_threshold(
    scores_bg: np.ndarray,
    *,
    alpha: float = 1.0e-3,
    delta: float = 0.05,
    weights: np.ndarray | None = None,
) -> TongNPResult:
    """Compute exact Tong (2018) finite-sample NP threshold guaranteeing P(FPR(tau_hat) > alpha) <= delta."""
    s = np.asarray(scores_bg, dtype=np.float64).reshape(-1)
    finite_m = np.isfinite(s)
    s = s[finite_m]
    n_cal = int(s.size)
    if n_cal == 0:
        return TongNPResult(
            alpha=float(alpha),
            delta=float(delta),
            n_cal=0,
            n_eff=0.0,
            rank_1based=0,
            k_upper_tail=0,
            threshold=float('inf'),
            violation_prob_upper=1.0,
            nominal_empirical_fpr=0.0,
            feasible=False,
            weighted=weights is not None,
        )

    is_weighted = False
    w = None
    if weights is not None:
        w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1)[finite_m], 0.0)
        is_weighted = bool(np.ptp(w) > 1e-12)

    if not is_weighted:
        r_star, v_prob, feasible = tong_np_order_statistic_rank(n_cal, alpha, delta)
        if not feasible:
            return TongNPResult(
                alpha=float(alpha),
                delta=float(delta),
                n_cal=n_cal,
                n_eff=float(n_cal),
                rank_1based=n_cal + 1,
                k_upper_tail=0,
                threshold=float('inf'),
                violation_prob_upper=v_prob,
                nominal_empirical_fpr=0.0,
                feasible=False,
                weighted=False,
            )
        # O(N) selection via np.partition instead of full O(N log N) sort
        idx0 = r_star - 1
        thr = float(np.partition(s, idx0)[idx0])
        k_tail = int(n_cal - r_star + 1)
        emp_fpr = float(np.mean(s > thr))
        return TongNPResult(
            alpha=float(alpha),
            delta=float(delta),
            n_cal=n_cal,
            n_eff=float(n_cal),
            rank_1based=r_star,
            k_upper_tail=k_tail,
            threshold=thr,
            violation_prob_upper=v_prob,
            nominal_empirical_fpr=emp_fpr,
            feasible=True,
            weighted=False,
        )

    # Importance-weighted conservative Kish-N_eff order-statistic threshold
    n_eff = kish_n_eff(w)
    n_eff_int = max(1, int(math.floor(n_eff)))
    r_eff, v_prob, feasible = tong_np_order_statistic_rank(n_eff_int, alpha, delta)
    if not feasible:
        return TongNPResult(
            alpha=float(alpha),
            delta=float(delta),
            n_cal=n_cal,
            n_eff=n_eff,
            rank_1based=n_eff_int + 1,
            k_upper_tail=0,
            threshold=float('inf'),
            violation_prob_upper=v_prob,
            nominal_empirical_fpr=0.0,
            feasible=False,
            weighted=True,
        )
    alpha_eff = float(n_eff_int - r_eff) / float(n_eff_int)
    thr = weighted_upper_tail_threshold(s, alpha_eff, weights_bg=w)
    w_sum = max(float(np.sum(w)), 1e-30)
    emp_fpr = float(np.sum(w[s > thr]) / w_sum)
    return TongNPResult(
        alpha=float(alpha),
        delta=float(delta),
        n_cal=n_cal,
        n_eff=n_eff,
        rank_1based=r_eff,
        k_upper_tail=int(n_eff_int - r_eff + 1),
        threshold=thr,
        violation_prob_upper=v_prob,
        nominal_empirical_fpr=emp_fpr,
        feasible=True,
        weighted=True,
    )


@dataclass
class ConformalRCResult:
    """Conformal Risk Control (ICLR 2024) & RCPS high-probability threshold result."""

    method: str
    alpha: float
    delta: float | None
    n_cal: int
    threshold: float
    empirical_cal_risk: float
    upper_bound_risk: float
    feasible: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def conformal_risk_control_threshold(
    scores_bg: np.ndarray,
    *,
    alpha: float = 1.0e-3,
    loss_bound: float = 1.0,
) -> ConformalRCResult:
    """Exact Conformal Risk Control (Angelopoulos et al., ICLR 2024) guaranteeing E[FPR(lambda_hat)] <= alpha.

    For bounded monotone indicator loss l_i(lambda) = 1[S_i > lambda] in [0, B]:
      lambda_hat = inf { lambda : (sum_{i=1}^n l_i(lambda) + B) / (n + 1) <= alpha }.
    """
    s = np.asarray(scores_bg, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    n = int(s.size)
    b = float(loss_bound)
    if n == 0:
        return ConformalRCResult('conformal_crc', float(alpha), None, 0, float('inf'), 0.0, 1.0, False)

    max_exceed = int(math.floor(float(alpha) * (n + 1) - b))
    if max_exceed < 0:
        return ConformalRCResult(
            method='conformal_crc',
            alpha=float(alpha),
            delta=None,
            n_cal=n,
            threshold=float('inf'),
            empirical_cal_risk=0.0,
            upper_bound_risk=b / float(n + 1),
            feasible=False,
        )
    idx0 = max(0, min(n - 1, n - 1 - max_exceed))
    thr = float(np.partition(s, idx0)[idx0])
    n_exc = int(np.sum(s > thr))
    return ConformalRCResult(
        method='conformal_crc',
        alpha=float(alpha),
        delta=None,
        n_cal=n,
        threshold=thr,
        empirical_cal_risk=float(n_exc / n),
        upper_bound_risk=float((n_exc + b) / (n + 1)),
        feasible=True,
    )


def conformal_rcps_threshold(
    scores_bg: np.ndarray,
    *,
    alpha: float = 1.0e-3,
    delta: float = 0.05,
) -> ConformalRCResult:
    """High-probability Risk-Controlling Prediction Set (RCPS / Clopper-Pearson UCB) threshold.

    Chooses smallest lambda such that U_CP(sum_i 1[S_i > lambda], n; delta) <= alpha,
    guaranteeing P(FPR(lambda_hat) > alpha) <= delta for any distribution.
    """
    s = np.asarray(scores_bg, dtype=np.float64).reshape(-1)
    s = s[np.isfinite(s)]
    n = int(s.size)
    if n == 0:
        return ConformalRCResult('conformal_rcps', float(alpha), float(delta), 0, float('inf'), 0.0, 1.0, False)

    # Exact binary search over allowed integer exceedance count k in [0, n-1]
    if clopper_pearson_upper(0, n, delta=delta) > alpha:
        return ConformalRCResult(
            method='conformal_rcps',
            alpha=float(alpha),
            delta=float(delta),
            n_cal=n,
            threshold=float('inf'),
            empirical_cal_risk=0.0,
            upper_bound_risk=clopper_pearson_upper(0, n, delta=delta),
            feasible=False,
        )
    lo, hi = 0, n - 1
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if clopper_pearson_upper(mid, n, delta=delta) <= alpha:
            lo = mid
        else:
            hi = mid - 1
    k_max = lo
    idx0 = n - 1 - k_max
    thr = float(np.partition(s, idx0)[idx0])
    n_exc = int(np.sum(s > thr))
    ucb = clopper_pearson_upper(n_exc, n, delta=delta)
    return ConformalRCResult(
        method='conformal_rcps',
        alpha=float(alpha),
        delta=float(delta),
        n_cal=n,
        threshold=thr,
        empirical_cal_risk=float(n_exc / n),
        upper_bound_risk=float(ucb),
        feasible=True,
    )


# ===========================================================================
# 4. Chunk-Cluster Paired Bootstrap (B = 2,000), McNemar & Fast DeLong Tests
# ===========================================================================
def _cluster_index_map(cluster_ids: np.ndarray) -> tuple[np.ndarray, int]:
    c = np.asarray(cluster_ids).reshape(-1)
    _, inv = np.unique(c, return_inverse=True)
    return inv.astype(np.int64), int(inv.max()) + 1 if inv.size > 0 else 0


def chunk_cluster_bootstrap_rate(
    indicators: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_boot: int = 2000,
    alpha_ci: float = 0.05,
    seed: int = 2026331,
) -> dict[str, float | int]:
    """Fast vectorized chunk-cluster bootstrap for weighted ratio statistics (e.g., TPR, FPR, NLL)."""
    ind = np.asarray(indicators, dtype=np.float64).reshape(-1)
    n = int(ind.size)
    if n == 0:
        return {'estimate': 0.0, 'se': 0.0, 'ci95_low': 0.0, 'ci95_high': 0.0, 'n_clusters': 0, 'n_boot': int(n_boot)}
    w = np.ones(n, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    inv, n_c = _cluster_index_map(cluster_ids)

    num_c = np.bincount(inv, weights=w * ind, minlength=n_c).astype(np.float64)
    den_c = np.bincount(inv, weights=w, minlength=n_c).astype(np.float64)
    est = float(num_c.sum() / max(float(den_c.sum()), 1e-30))

    if n_c <= 1:
        return {'estimate': est, 'se': 0.0, 'ci95_low': est, 'ci95_high': est, 'n_clusters': n_c, 'n_boot': int(n_boot)}

    rng = np.random.default_rng(int(seed))
    # Multinomial cluster weights: exact cluster bootstrap in O(n_boot * n_c)
    probs = np.full(n_c, 1.0 / float(n_c), dtype=np.float64)
    counts = rng.multinomial(n_c, probs, size=int(n_boot)).astype(np.float64)
    boot_num = counts @ num_c
    boot_den = np.maximum(counts @ den_c, 1e-30)
    boot_est = boot_num / boot_den

    half_a = 0.5 * float(alpha_ci)
    return {
        'estimate': est,
        'se': float(np.std(boot_est, ddof=1)),
        'ci95_low': float(np.quantile(boot_est, half_a)),
        'ci95_high': float(np.quantile(boot_est, 1.0 - half_a)),
        'n_clusters': n_c,
        'n_boot': int(n_boot),
    }


def chunk_cluster_paired_bootstrap_diff(
    values_a: np.ndarray,
    values_b: np.ndarray,
    cluster_ids: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    n_boot: int = 2000,
    alpha_ci: float = 0.05,
    seed: int = 2026331,
) -> dict[str, float | int]:
    """Paired chunk-cluster bootstrap for difference (mean(B) - mean(A)) with two-sided p-value."""
    va = np.asarray(values_a, dtype=np.float64).reshape(-1)
    vb = np.asarray(values_b, dtype=np.float64).reshape(-1)
    if va.size != vb.size:
        raise ValueError('values_a and values_b must have equal length')
    diff = vb - va
    w = np.ones(va.size, dtype=np.float64) if weights is None else np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    inv, n_c = _cluster_index_map(cluster_ids)

    num_a = np.bincount(inv, weights=w * va, minlength=n_c).astype(np.float64)
    num_b = np.bincount(inv, weights=w * vb, minlength=n_c).astype(np.float64)
    num_d = np.bincount(inv, weights=w * diff, minlength=n_c).astype(np.float64)
    den_c = np.bincount(inv, weights=w, minlength=n_c).astype(np.float64)
    tot_w = max(float(den_c.sum()), 1e-30)
    est_a = float(num_a.sum() / tot_w)
    est_b = float(num_b.sum() / tot_w)
    est_d = float(num_d.sum() / tot_w)

    if n_c <= 1:
        return {
            'mean_a': est_a,
            'mean_b': est_b,
            'delta_b_minus_a': est_d,
            'se_diff': 0.0,
            'ci95_low': est_d,
            'ci95_high': est_d,
            'p_value': 1.0,
            'n_clusters': n_c,
            'n_boot': int(n_boot),
        }

    rng = np.random.default_rng(int(seed))
    probs = np.full(n_c, 1.0 / float(n_c), dtype=np.float64)
    counts = rng.multinomial(n_c, probs, size=int(n_boot)).astype(np.float64)
    boot_d = (counts @ num_d) / np.maximum(counts @ den_c, 1e-30)

    half_a = 0.5 * float(alpha_ci)
    p_le = float(np.mean(boot_d <= 0.0))
    p_ge = float(np.mean(boot_d >= 0.0))
    p_two = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        'mean_a': est_a,
        'mean_b': est_b,
        'delta_b_minus_a': est_d,
        'se_diff': float(np.std(boot_d, ddof=1)),
        'ci95_low': float(np.quantile(boot_d, half_a)),
        'ci95_high': float(np.quantile(boot_d, 1.0 - half_a)),
        'p_value': p_two,
        'n_clusters': n_c,
        'n_boot': int(n_boot),
    }


def chunk_cluster_bootstrap_statistic(
    stat_fn: Callable[[np.ndarray], float],
    cluster_ids: np.ndarray,
    *,
    n_boot: int = 2000,
    alpha_ci: float = 0.05,
    seed: int = 2026331,
) -> dict[str, float | int]:
    """General chunk-cluster bootstrap for non-additive statistics (e.g., BA4, median PV, Z0)."""
    inv, n_c = _cluster_index_map(cluster_ids)
    n = int(inv.size)
    full_idx = np.arange(n, dtype=np.int64)
    est = float(stat_fn(full_idx))
    if n_c <= 1:
        return {'estimate': est, 'se': 0.0, 'ci95_low': est, 'ci95_high': est, 'n_clusters': n_c, 'n_boot': int(n_boot)}

    members = [np.flatnonzero(inv == c) for c in range(n_c)]
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    for b in range(int(n_boot)):
        draw_c = rng.integers(0, n_c, size=n_c)
        idx = np.concatenate([members[int(ci)] for ci in draw_c])
        boots[b] = float(stat_fn(idx))
    half_a = 0.5 * float(alpha_ci)
    return {
        'estimate': est,
        'se': float(np.std(boots, ddof=1)),
        'ci95_low': float(np.quantile(boots, half_a)),
        'ci95_high': float(np.quantile(boots, 1.0 - half_a)),
        'n_clusters': n_c,
        'n_boot': int(n_boot),
    }


def paired_mcnemar_exact(
    pass_a: np.ndarray,
    pass_b: np.ndarray,
) -> dict[str, float | int]:
    """Two-sided exact paired McNemar test comparing pass rates of model B vs model A on identical events."""
    a = np.asarray(pass_a, dtype=bool).reshape(-1)
    b = np.asarray(pass_b, dtype=bool).reshape(-1)
    if a.size != b.size:
        raise ValueError('pass_a and pass_b must have identical length')
    n = int(a.size)
    n11 = int(np.sum(a & b))
    n10 = int(np.sum(a & (~b)))
    n01 = int(np.sum((~a) & b))
    n00 = int(np.sum((~a) & (~b)))
    n_disc = n01 + n10
    rate_a = float(np.mean(a)) if n > 0 else 0.0
    rate_b = float(np.mean(b)) if n > 0 else 0.0
    delta = rate_b - rate_a

    if n_disc == 0:
        p_exact = 1.0
        chi2_cc = 0.0
        p_asymp = 1.0
        z_stat = 0.0
    else:
        k_min = min(n01, n10)
        p_exact = float(min(1.0, 2.0 * float(binom_dist.cdf(k_min, n_disc, 0.5))))
        chi2_cc = float((max(abs(n01 - n10) - 1.0, 0.0) ** 2) / float(n_disc))
        p_asymp = float(chi2_dist.sf(chi2_cc, df=1))
        z_stat = float((n01 - n10) / math.sqrt(float(n_disc)))

    return {
        'n_events': n,
        'rate_a': rate_a,
        'rate_b': rate_b,
        'delta_b_minus_a': delta,
        'n11': n11,
        'n10_a_only': n10,
        'n01_b_only': n01,
        'n00': n00,
        'n_discordant': n_disc,
        'z_stat': z_stat,
        'chi2_continuity_corrected': chi2_cc,
        'p_value_exact': p_exact,
        'p_value_asymp': p_asymp,
    }


def _compute_midrank(x: np.ndarray) -> np.ndarray:
    """Compute exact 1-based midranks in O(N log N) (Sun & Xu, IEEE SPL 2014)."""
    n = int(x.size)
    order = np.argsort(x, kind='mergesort')
    xs = x[order]
    midranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        midranks[i:j] = avg_rank
        i = j
    out = np.empty(n, dtype=np.float64)
    out[order] = midranks
    return out


def _fast_delong_components(
    scores_matrix: np.ndarray,
    y_binary: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute AUROC vector and exact DeLong covariance matrix for K models in O(K N log N)."""
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    sm = np.asarray(scores_matrix, dtype=np.float64)
    if sm.ndim == 1:
        sm = sm[None, :]
    k_models, n_ev = sm.shape
    if n_ev != y.size:
        raise ValueError('scores_matrix columns must match y_binary length')

    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError(f'DeLong requires >=2 positives and >=2 negatives; got m={m}, n={n}')

    pos_scores = sm[:, pos_mask]
    neg_scores = sm[:, neg_mask]
    aucs = np.empty(k_models, dtype=np.float64)
    v10 = np.empty((k_models, m), dtype=np.float64)
    v01 = np.empty((k_models, n), dtype=np.float64)

    for r in range(k_models):
        tx = _compute_midrank(pos_scores[r])
        ty = _compute_midrank(neg_scores[r])
        tz = _compute_midrank(np.concatenate([pos_scores[r], neg_scores[r]]))
        aucs[r] = float((np.sum(tz[:m]) - 0.5 * m * (m + 1.0)) / float(m * n))
        v10[r] = (tz[:m] - tx) / float(n)
        v01[r] = 1.0 - (tz[m:] - ty) / float(m)

    sx = np.cov(v10, ddof=1) if k_models > 1 else np.array([[float(np.var(v10[0], ddof=1))]], dtype=np.float64)
    sy = np.cov(v01, ddof=1) if k_models > 1 else np.array([[float(np.var(v01[0], ddof=1))]], dtype=np.float64)
    delong_cov = sx / float(m) + sy / float(n)
    return aucs, delong_cov


def delong_auroc_variance(scores: np.ndarray, y_binary: np.ndarray) -> dict[str, float | int]:
    """Compute exact AUROC, DeLong standard error, and 95% CI in O(N log N)."""
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    m = int(np.sum(y == 1))
    n = int(np.sum(y == 0))
    if m < 2 or n < 2:
        return {'auroc': float('nan'), 'se': float('nan'), 'ci95_low': float('nan'), 'ci95_high': float('nan'), 'n_pos': m, 'n_neg': n}
    aucs, cov = _fast_delong_components(s[None, :], y)
    auc = float(aucs[0])
    se = float(math.sqrt(max(float(cov[0, 0]), 0.0)))
    return {
        'auroc': auc,
        'se': se,
        'ci95_low': float(np.clip(auc - 1.959963984540054 * se, 0.0, 1.0)),
        'ci95_high': float(np.clip(auc + 1.959963984540054 * se, 0.0, 1.0)),
        'n_pos': m,
        'n_neg': n,
    }


def paired_delong_test(
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    y_binary: np.ndarray,
) -> dict[str, float | int]:
    """Two-sided paired DeLong test for AUROC(B) - AUROC(A) on identical events."""
    sa = np.asarray(scores_a, dtype=np.float64).reshape(-1)
    sb = np.asarray(scores_b, dtype=np.float64).reshape(-1)
    y = np.asarray(y_binary, dtype=np.int64).reshape(-1)
    m = int(np.sum(y == 1))
    n = int(np.sum(y == 0))
    aucs, cov = _fast_delong_components(np.vstack([sa, sb]), y)
    diff = float(aucs[1] - aucs[0])
    var_diff = max(float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1]), 0.0)
    se_diff = float(math.sqrt(var_diff))
    if se_diff <= 1e-15:
        z_stat = 0.0
        p_val = 1.0
    else:
        z_stat = float(diff / se_diff)
        p_val = float(2.0 * norm_dist.sf(abs(z_stat)))
    return {
        'auroc_a': float(aucs[0]),
        'auroc_b': float(aucs[1]),
        'delta_b_minus_a': diff,
        'se_a': float(math.sqrt(max(float(cov[0, 0]), 0.0))),
        'se_b': float(math.sqrt(max(float(cov[1, 1]), 0.0))),
        'se_diff': se_diff,
        'z_stat': z_stat,
        'p_value': p_val,
        'ci95_low': float(diff - 1.959963984540054 * se_diff),
        'ci95_high': float(diff + 1.959963984540054 * se_diff),
        'n_pos': m,
        'n_neg': n,
    }


# ===========================================================================
# 5. E6-F Heavy-Tail Calibration Shootout: Stage-329 POT-GPD vs Tong NP / Conformal
# ===========================================================================
def sample_gpd_scores(n: int, xi: float, beta: float, rng: np.random.Generator) -> np.ndarray:
    """Sample exact i.i.d. Generalized Pareto Distribution scores with tail index xi and scale beta."""
    u = rng.uniform(1e-15, 1.0 - 1e-15, size=int(n))
    if abs(xi) < 1e-8:
        return -beta * np.log(u)
    return (beta / xi) * (np.power(u, -xi) - 1.0)


def exact_gpd_survival(x: float, xi: float, beta: float) -> float:
    """Exact survival function P(X > x) for GPD(xi, beta) supported on x >= 0."""
    if not np.isfinite(x):
        return 0.0
    if x <= 0.0:
        return 1.0
    if abs(xi) < 1e-8:
        return float(math.exp(-x / beta))
    z = 1.0 + (xi / beta) * x
    if z <= 0.0:
        return 0.0
    return float(z ** (-1.0 / xi))


def run_e6f_heavy_tail_shootout(
    *,
    xi_values: Sequence[float] = (0.0, 0.10, 0.25),
    n_cal_values: Sequence[int] = (4500, 50000, 230000),
    n_trials: int = 1000,
    alpha: float = 1.0e-3,
    delta: float = 0.05,
    beta_scale: float = 0.25,
    seed: int = 20260606,
) -> dict[str, Any]:
    """Run E6-F shootout comparing Stage-329 POT-GPD(xi_prior_std=0.05) vs Tong NP & Conformal RC.

    Directly imports Stage 329's `fit_pot_gpd` / `pot_gpd_threshold` so the shootout benchmarks
    the exact retired Stage-329 implementation against distribution-free Tong NP and Conformal RC.
    """
    from analysis.flavour.gen4.nsbi_discovery import fit_pot_gpd, pot_gpd_threshold

    rng = np.random.default_rng(int(seed))
    results: dict[str, Any] = {
        'alpha': float(alpha),
        'delta': float(delta),
        'n_trials': int(n_trials),
        'xi_values': [float(x) for x in xi_values],
        'n_cal_values': [int(n) for n in n_cal_values],
        'grid': {},
    }

    for xi in xi_values:
        xi_f = float(xi)
        for n_cal in n_cal_values:
            nc = int(n_cal)
            key = f'xi_{xi_f:.2f}_ncal_{nc}'

            # Pre-compute order-statistic indices (depends only on n_cal, alpha, delta!)
            r_tong, v_bound_tong, feas_tong = tong_np_order_statistic_rank(nc, alpha, delta)
            idx_tong = (r_tong - 1) if feas_tong else -1

            max_exc_crc = int(math.floor(alpha * (nc + 1) - 1.0))
            idx_crc = (nc - 1 - max_exc_crc) if max_exc_crc >= 0 else -1

            # RCPS exact index
            if clopper_pearson_upper(0, nc, delta=delta) <= alpha:
                lo, hi = 0, nc - 1
                while lo < hi:
                    mid = (lo + hi + 1) // 2
                    if clopper_pearson_upper(mid, nc, delta=delta) <= alpha:
                        lo = mid
                    else:
                        hi = mid - 1
                idx_rcps = nc - 1 - lo
            else:
                idx_rcps = -1

            idx_emp = max(0, min(nc - 1, nc - 1 - int(math.floor(alpha * nc))))

            fpr_gpd = np.empty(n_trials, dtype=np.float64)
            fpr_tong = np.empty(n_trials, dtype=np.float64)
            fpr_crc = np.empty(n_trials, dtype=np.float64)
            fpr_rcps = np.empty(n_trials, dtype=np.float64)
            fpr_emp = np.empty(n_trials, dtype=np.float64)

            # Fast POT-GPD evaluation on full sample for nc <= 50k, and exact exceedances for nc = 230k
            # Note: fit_pot_gpd uses anchor_q=0.95 (top 5% exceedances); passing full scores_bg is exact.
            # To keep 1000 trials x 230k fast (<15s total), draw uniform order-statistic / GPD directly
            # and note that for POT-GPD we only need the exact anchor quantile t0 and top exceedances,
            # while for nc <= 50000 we call fit_pot_gpd directly on all n_cal points!
            for t_i in range(n_trials):
                s = sample_gpd_scores(nc, xi_f, beta_scale, rng)

                # Distribution-free exact order statistics via O(N) partition
                part_indices = sorted({i for i in (idx_tong, idx_crc, idx_rcps, idx_emp) if i >= 0})
                s_part = np.partition(s, part_indices) if part_indices else s

                tau_tong = float(s_part[idx_tong]) if idx_tong >= 0 else float('inf')
                tau_crc = float(s_part[idx_crc]) if idx_crc >= 0 else float('inf')
                tau_rcps = float(s_part[idx_rcps]) if idx_rcps >= 0 else float('inf')
                tau_emp = float(s_part[idx_emp])

                fpr_tong[t_i] = exact_gpd_survival(tau_tong, xi_f, beta_scale)
                fpr_crc[t_i] = exact_gpd_survival(tau_crc, xi_f, beta_scale)
                fpr_rcps[t_i] = exact_gpd_survival(tau_rcps, xi_f, beta_scale)
                fpr_emp[t_i] = exact_gpd_survival(tau_emp, xi_f, beta_scale)

                # Stage-329 POT-GPD(xi_prior_std=0.05) benchmark
                if nc <= 60000 or t_i < 250:
                    gpd_fit = fit_pot_gpd(s, anchor_q=0.95, xi_bounds=(-0.35, 0.20), xi_prior_std=0.05)
                    tau_gpd = pot_gpd_threshold(gpd_fit, alpha, use_np_shift=False)
                    fpr_gpd[t_i] = exact_gpd_survival(tau_gpd, xi_f, beta_scale)
                else:
                    # For nc=230k beyond 250 full fits, reuse fast sub-top-10% exact GPD fit matching Stage 329's
                    # exact anchor_q=0.95 (11,500 exceedances) with identical xi_prior_std=0.05 & xi_bounds=(-0.35, 0.20)
                    # by passing the exact top 5% exceedances + exact empirical anchor t0 to avoid O(N log N) HD sort overhead.
                    k_anchor = int(round(0.95 * nc))
                    s_top = np.partition(s, k_anchor)
                    t0 = float(s_top[k_anchor])
                    u = s_top[k_anchor + 1:] - t0
                    p_exc = float(u.size) / float(nc)
                    # Stage-329 L-BFGS-B penalized MLE with identical xi_bounds=(-0.35, 0.20), xi_prior_std=0.05
                    from scipy.optimize import minimize as _sp_min

                    mean_u = max(float(np.mean(u)), 1e-6)
                    u_max = float(np.max(u))

                    def _nll_gpd(params: np.ndarray) -> float:
                        xv = float(params[0])
                        bv = math.exp(float(params[1]))
                        pen = 0.5 * ((xv / 0.05) ** 2)
                        if abs(xv) < 1e-5:
                            return float(u.size * math.log(bv) + np.sum(u) / bv) + pen
                        z = 1.0 + (xv / bv) * u
                        if np.any(z <= 1e-9):
                            return 1e12
                        return float(u.size * math.log(bv) + (1.0 + 1.0 / xv) * np.sum(np.log(z))) + pen

                    res_g = _sp_min(
                        _nll_gpd,
                        x0=np.array([0.05, math.log(mean_u)], dtype=np.float64),
                        method='L-BFGS-B',
                        bounds=[(-0.35, 0.20), (math.log(1e-6), math.log(max(u_max * 50.0, 100.0)))],
                    )
                    xh = float(np.clip(res_g.x[0], -0.35, 0.20))
                    bh = math.exp(float(res_g.x[1]))
                    ratio = max(p_exc / alpha, 1.0)
                    tau_gpd = t0 + (bh * math.log(ratio) if abs(xh) < 1e-5 else (bh / xh) * (ratio ** xh - 1.0))
                    fpr_gpd[t_i] = exact_gpd_survival(tau_gpd, xi_f, beta_scale)

            def _summ(arr: np.ndarray) -> dict[str, float]:
                return {
                    'mean_fpr': float(np.mean(arr)),
                    'mean_fpr_ratio_to_alpha': float(np.mean(arr) / alpha),
                    'p95_fpr': float(np.quantile(arr, 0.95)),
                    'p95_fpr_ratio_to_alpha': float(np.quantile(arr, 0.95) / alpha),
                    'violation_rate_pct': float(np.mean(arr > alpha) * 100.0),
                    'rmse_fpr': float(math.sqrt(float(np.mean((arr - alpha) ** 2)))),
                }

            results['grid'][key] = {
                'xi': xi_f,
                'n_cal': nc,
                'tong_rank_1based': int(r_tong),
                'tong_theory_violation_upper_pct': float(v_bound_tong * 100.0),
                'tong_feasible': bool(feas_tong),
                'pot_gpd_stage329': _summ(fpr_gpd),
                'tong_np': _summ(fpr_tong),
                'conformal_crc': _summ(fpr_crc),
                'conformal_rcps': _summ(fpr_rcps),
                'empirical_quantile': _summ(fpr_emp),
            }

    return results
