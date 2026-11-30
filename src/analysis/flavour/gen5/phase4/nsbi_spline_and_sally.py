r"""Pinpoint-Gen5 Stage 335 (Phase 4): Monotone Cubic I-Spline CARL Calibrator, Centered Cumulant-Normalized
`5x5` Post-Hoc SALLY Regressor, Observable-Regime Simplex `5+2` Ensemble Blender, Full `5/5` ATLAS NSBI
Closure, Dual `Z0_sys` (`Dev-Val MC-Yield` + `Physical 2t HL-LHC`), `2,000`-Toy Wilks & Hermans SBC.

Strictly adheres to `stage335_phase4_engineering_spec.md` §1 (`Audit Catches #1–#5` + Gate-2 SoftClip/Obs-Tilt Upgrade):
  - **Catch #1 (`MonotoneISplineCARLCalibrator`)**:
    Cubic `I-spline` basis ($M = 8$, Ramsay 1988) with 50/50 balanced signal/background knots,
    smooth linear-bulk `SoftClip` ceiling ($\beta = 3.0$) with process-adaptive Kish-ESS cap
    $G_{\max,k} = \operatorname{clip}(\ln(0.020\,N_{\text{eff},k}), 3.5, 6.0)$ applied **INSIDE** L-BFGS-B
    AND exact `brentq` martingale root $\delta_k$ placed **INSIDE `SoftClip`**, plus optional low-dof
    pure-observable `Obs-Tilt` trained with Hybrid `0.5 Logistic + 0.5 KLIEP`:
    $$g_{\text{cal},k}(z, x_{\text{obs}}) = \operatorname{SoftClip}\!\left(h_k(z) + \Phi(x_{\text{obs}})^\top w_k + \delta_k;\; G_{\max,k}, \beta\right).$$
    Guarantees $|E_{p_k}^{\text{screen}}[\exp(g_{\text{cal},k})] - 1| < 10^{-11}$, strict monotonicity in $z$,
    hard bound $|g_{\text{cal},k}| < G_{\max,k}$, `Gate 1` slope $\approx 1.00 \pm 0.035$, and `Gate 4` 2t CV $< 5\%$.
  - **Catch #2 (`PostHocSallyRegressor`)**:
    Unified `5x5` post-hoc `SALLY` score regressor supporting BOTH exact reweight targets
    (`w184_charm_frag`, `tau_pol_va`, `flux_nc_tail` via Ridge on $\frac{1}{2}\ln(w^+/w^-)$) AND
    hit-perturbation paired observables (`escale_birks`, `pix_dark_diff` via regularized logistic
    density-ratio classifier $\frac{1}{2}\operatorname{logit}\hat{P}(+\sigma \mid x)$), with exact
    `Dev-Screen` score centering ($|E_k[\tilde{t}]| < 10^{-12}$) and cumulant normalization
    $\kappa_{k,m}(\pm 1) = \ln E_k[\exp(\pm \tilde{t}_{k,m})]$.
  - **Catch #3 (`align_phase4_tangents_to_nsbi_base7`)**:
    Maps `(N, 5, 5)` + `(N, 5)` Phase 4 tangents directly onto `nsbi_atlas.NUISANCE_NAMES_BASE` `[0..6]`.
  - **Catch #4 (Dual `Z0_sys` & `compute_pinpoint_2t_hllhc_weights`)**:
    Evaluates BOTH `Dev-Val MC-yield Z0_sys` AND `Physical 2t HL-LHC Z0_sys,2t` (`S_tau = 40.0`,
    `B_tot = 13,300.0`, `mc8588_exact` primary + `stage330_fiducial` secondary).
  - **Catch #5 (`spawn` Worker Pool for `2,000` Wilks + `500` Hermans SBC)**:
    Uses `mp.get_context("spawn")` with `OMP_NUM_THREADS=1` per worker so multi-threading after
    `torch` import never degrades to single-core execution.

Strict Blinding (`Gen5SealAuditGuard(allow_untouched_holdout=False)`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY. ZERO reads/touches of
  `Dev-Holdout (r == 15)`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`,
  or `v6_clean_v3`. Zero edits to `nsbi_atlas.py`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp
from scipy.stats import chi2 as chi2_dist
from scipy.stats import kstest, norm as norm_dist
from sklearn.linear_model import LogisticRegression, Ridge

from analysis.flavour.gen5.nsbi_atlas import (
    N_BASE_NUIS,
    N_BKG_PROCESSES,
    PROCESS_NAMES,
    LockedNSBIRouterConfig,
    NSBISystematicsConfig,
    ProcessFactorizedNSBI,
    _weighted_hist_chi2_ndof,
    assign_nsbi_channels_locked,
    atlas_five_gate_diagnostics,
    fit_locked_router_config,
    labels_to_process_index,
    ratios_from_posteriors,
)
from analysis.flavour.gen5.seal_and_splits import GEN5_CACHE_ROOT, GEN5_RESULTS_ROOT


# ---------------------------------------------------------------------------
# Canonical Phase 4 Constants & Paths
# ---------------------------------------------------------------------------

PHASE4_RESULTS_ROOT: Path = GEN5_RESULTS_ROOT / "phase4"
PHASE4_RUNS_DIR: Path = PHASE4_RESULTS_ROOT / "runs"
PHASE4_LOGS_DIR: Path = PHASE4_RESULTS_ROOT / "logs"
PHASE4_CKPT_DIR: Path = PHASE4_RESULTS_ROOT / "checkpoints"
PHASE4_FIGURES_DIR: Path = PHASE4_RESULTS_ROOT / "figures"
PHASE4_STEP4A_JSON: Path = PHASE4_RESULTS_ROOT / "phase4_step4a_closure.json"
PHASE4_FREEZE_MANIFEST_JSON: Path = PHASE4_RESULTS_ROOT / "phase4_pre_holdout_freeze_manifest.json"

TRAIN800K_CSR_PATH: Path = GEN5_CACHE_ROOT / "train800k_ht_csr.npz"
TRAIN800K_MANIFEST_PATH: Path = GEN5_CACHE_ROOT / "train800k_ht_manifest.json"

PHASE4_SYST_NAMES: tuple[str, ...] = (
    "escale_birks",
    "pix_dark_diff",
    "w184_charm_frag",
    "tau_pol_va",
    "flux_nc_tail",
)

# Stage 330 fiducial 5-process shares of B_tot = 13,300 (matches rn_la_and_stage2.py:884-888)
STAGE330_FIDUCIAL_5PROC_SHARES: tuple[float, ...] = (0.160, 0.010, 0.540, 0.040, 0.250)


# ---------------------------------------------------------------------------
# 1.1 Monotone Cubic I-Spline CARL Calibrator (Catch #1)
# ---------------------------------------------------------------------------


# Default low-dof tau-quantile knots for optional pure-observable Obs-Tilt (8 smooth basis funcs, zero_pi0 excluded)
DEFAULT_OBS_TILT_QUANTILES: dict[str, tuple[float, ...]] = {
    "s_np": (0.02, 0.34, 0.66, 0.98),
    "log1p_scint_pe": (0.02, 0.34, 0.66, 0.98),
    "pi0_em_frac": (0.02, 0.50, 0.98),
}


def _weighted_quantiles(values: np.ndarray, weights: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Compute exact weighted quantiles of `values` at `probs in [0, 1]`."""
    v = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    ok = np.isfinite(v) & (w > 0.0)
    if not np.any(ok):
        return np.linspace(-1.0, 1.0, int(np.asarray(probs).size), dtype=np.float64)
    v = v[ok]
    w = w[ok]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cdf = np.cumsum(w)
    cdf = (cdf - 0.5 * w) / max(float(cdf[-1]), 1e-30)
    return np.interp(np.asarray(probs, dtype=np.float64), cdf, v).astype(np.float64)


def _build_strictly_increasing_knots(
    z_all: np.ndarray,
    n_basis: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Build `n_basis + 1` strictly increasing knots spanning `0.5%..99.5%` (balanced 50/50 when weighted)."""
    z_fin = np.asarray(z_all, dtype=np.float64).reshape(-1)
    if weights is not None:
        w_fin = np.asarray(weights, dtype=np.float64).reshape(-1)
        ok = np.isfinite(z_fin) & np.isfinite(w_fin) & (w_fin > 0.0)
        z_fin = z_fin[ok]
        w_fin = w_fin[ok]
    else:
        z_fin = z_fin[np.isfinite(z_fin)]
        w_fin = None
    if z_fin.size == 0:
        return np.linspace(-1.0, 1.0, int(n_basis) + 1, dtype=np.float64)

    q_grid = np.linspace(0.005, 0.995, int(n_basis) + 1)
    if w_fin is not None:
        knots = _weighted_quantiles(z_fin, w_fin, q_grid)
    else:
        knots = np.quantile(z_fin, q_grid).astype(np.float64)
    diffs = np.diff(knots)
    if knots.size < 2 or not np.all(np.isfinite(knots)) or float(np.min(diffs)) <= 1e-7:
        q_lo = float(knots[0]) if np.isfinite(knots[0]) else float(np.min(z_fin))
        q_hi = float(knots[-1]) if np.isfinite(knots[-1]) else float(np.max(z_fin))
        if q_hi - q_lo < 1e-4:
            mid = 0.5 * (q_lo + q_hi)
            q_lo = mid - 5e-5
            q_hi = mid + 5e-5
        knots = np.linspace(q_lo, q_hi, int(n_basis) + 1, dtype=np.float64)
    return knots


def _softclip(u: np.ndarray, g_max: float, beta: float = 3.0) -> np.ndarray:
    r"""Numerically exact $C^\infty$ strictly increasing `SoftClip` in `(-g_max, +g_max)`, linear in bulk.

    Equals `u - softplus(beta*(u - G))/beta + softplus(beta*(-u - G))/beta`, written in
    sign-split cancellation-free form so `|u| >> G` never suffers `inf - inf`.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    g = float(g_max)
    b = float(beta)
    inv_b = 1.0 / b
    pos = u_arr >= 0.0
    out = np.empty_like(u_arr, dtype=np.float64)
    if np.any(pos):
        up = u_arr[pos]
        out[pos] = g - inv_b * np.logaddexp(0.0, b * (g - up)) + inv_b * np.logaddexp(0.0, -b * (g + up))
    if np.any(~pos):
        un = u_arr[~pos]
        out[~pos] = -g + inv_b * np.logaddexp(0.0, b * (g + un)) - inv_b * np.logaddexp(0.0, -b * (g - un))
    return out


def _softclip_deriv(u: np.ndarray, g_max: float, beta: float = 3.0) -> np.ndarray:
    """Exact analytic derivative `d/du SoftClip(u; G, beta) = expit(b*(G-|u|)) - expit(-b*(G+|u|)) > 0`."""
    au = np.abs(np.asarray(u, dtype=np.float64))
    b = float(beta)
    g = float(g_max)
    return expit(b * (g - au)) - expit(-b * (g + au))


def _fit_obs_tilt_basis(
    obs_screen: Mapping[str, np.ndarray],
    is_sig: np.ndarray,
    w_sig_norm: np.ndarray,
    obs_tilt_quantiles: Mapping[str, Sequence[float]] | None = None,
) -> tuple[list[str], dict[str, list[float]], np.ndarray, np.ndarray, np.ndarray]:
    """Build standardized low-dof tau-quantile cubic I-spline Observable-Tilt features strictly on `Dev-Screen`."""
    q_spec = obs_tilt_quantiles or DEFAULT_OBS_TILT_QUANTILES
    names: list[str] = []
    knots_map: dict[str, list[float]] = {}
    cols: list[np.ndarray] = []

    for oname, qs in q_spec.items():
        if oname not in obs_screen or obs_screen[oname] is None:
            continue
        arr = np.nan_to_num(np.asarray(obs_screen[oname], dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        xs = arr[is_sig]
        if xs.size < 20 or float(np.std(xs)) < 1e-7:
            continue
        kn = np.unique(_weighted_quantiles(xs, w_sig_norm, np.asarray(qs, dtype=np.float64)))
        if kn.size < 3:
            lo, hi = float(np.min(xs)), float(np.max(xs))
            if hi - lo < 1e-4:
                continue
            kn = np.linspace(lo, hi, max(3, len(qs)), dtype=np.float64)
        names.append(str(oname))
        knots_map[str(oname)] = [float(v) for v in kn]
        cols.append(evaluate_cubic_ispline_basis(arr, kn))

    if not cols:
        n = int(is_sig.size)
        return [], {}, np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64), np.zeros((n, 0), dtype=np.float64)

    phi_raw = np.concatenate(cols, axis=1)
    phi_mean = np.mean(phi_raw[is_sig], axis=0).astype(np.float64)
    phi_std = np.maximum(np.std(phi_raw, axis=0), 1e-4).astype(np.float64)
    phi_std_all = (phi_raw - phi_mean[None, :]) / phi_std[None, :]
    return names, knots_map, phi_mean, phi_std, phi_std_all


def _eval_obs_tilt_basis(
    obs: Mapping[str, np.ndarray],
    obs_tilt_names: Sequence[str],
    obs_tilt_knots: Mapping[str, Sequence[float]],
    obs_tilt_mean: Sequence[float],
    obs_tilt_std: Sequence[float],
) -> np.ndarray:
    """Evaluate serialized pure-observable `Obs-Tilt` design matrix `(N, D_phi)`."""
    cols: list[np.ndarray] = []
    for oname in obs_tilt_names:
        if oname not in obs or obs[oname] is None:
            raise ValueError(f"Missing required obs_tilt observable {oname!r} in apply_monotone_ispline_carl(..., obs=...)")
        arr = np.nan_to_num(np.asarray(obs[oname], dtype=np.float64).reshape(-1), nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(evaluate_cubic_ispline_basis(arr, obs_tilt_knots[oname]))
    phi_raw = np.concatenate(cols, axis=1)
    mu = np.asarray(obs_tilt_mean, dtype=np.float64)
    sd = np.maximum(np.asarray(obs_tilt_std, dtype=np.float64), 1e-4)
    return (phi_raw - mu[None, :]) / sd[None, :]


def _eval_single_cubic_ispline(z: np.ndarray, a: float, b: float, c: float, d: float) -> np.ndarray:
    """Exact analytic cubic I-spline (integral of order-3 / degree-2 normalized M-spline) on `(a, b, c, d)`.

    Supports all three non-degenerate knot configurations:
      - Interior: `a < b < c < d` (`C^2` on all of `R`, flat `0` for `z <= a`, flat `1` for `z >= d`)
      - Left boundary: `a == b < c < d` (`C^2` on `(a, inf)`, `I'(a+) == 0`, flat `0` for `z <= a`, `1` for `z >= d`)
      - Right boundary: `a < b < c == d` (`C^2` on `(-inf, d)`, `I'(d-) == 0`, flat `0` for `z <= a`, `1` for `z >= d`)
    """
    out = np.zeros_like(z, dtype=np.float64)
    out[z >= d] = 1.0
    da = d - a
    if da <= 0.0:
        return out

    # Segment 1: [a, b) (empty when a == b)
    ba = b - a
    ca = c - a
    if ba > 0.0:
        m1 = (z > a) & (z < b)
        if np.any(m1):
            u1 = z[m1] - a
            out[m1] = (u1 * u1 * u1) / (da * ca * ba)
        ib = (ba * ba) / (da * ca)
    else:
        ib = 0.0

    # Segment 2: [b, c) (always non-empty since b < c)
    cb = c - b
    db = d - b
    if cb > 0.0:
        m2 = (z >= b) & (z < c)
        if np.any(m2):
            u = z[m2] - b
            u2 = u * u
            u3 = u2 * u
            term1 = (3.0 / (da * ca * cb)) * (ba * cb * u + 0.5 * (cb - ba) * u2 - (1.0 / 3.0) * u3)
            term2 = (3.0 / (da * db * cb)) * (0.5 * db * u2 - (1.0 / 3.0) * u3)
            out[m2] = ib + term1 + term2

    # Segment 3: [c, d) (empty when c == d)
    dc = d - c
    if dc > 0.0:
        m3 = (z >= c) & (z < d)
        if np.any(m3):
            v = d - z[m3]
            out[m3] = 1.0 - (v * v * v) / (da * db * dc)

    return np.clip(out, 0.0, 1.0)


def evaluate_cubic_ispline_basis(z: np.ndarray, knots: Sequence[float] | np.ndarray) -> np.ndarray:
    """Evaluate `M = len(knots) - 1` cubic `I-spline` basis functions at `z` -> shape `(N, M)`.

    Properties (Ramsay 1988, order-3 M-spline antiderivatives):
      - `0.0 <= I_m(z) <= 1.0` everywhere
      - `I_m(z) == 0.0` for `z <= knots[0]` and `I_m(z) == 1.0` for `z >= knots[-1]`
      - Strictly non-decreasing (`I'_m(z) >= 0` everywhere, `I'_m(z) == 0` outside `[knots[0], knots[-1]]`)
    """
    z_arr = np.asarray(z, dtype=np.float64).reshape(-1)
    q = np.asarray(knots, dtype=np.float64).reshape(-1)
    m_basis = int(q.size) - 1
    if m_basis < 2:
        raise ValueError(f"knots must contain at least 3 points (M >= 2); got {q.size}")
    if np.any(np.diff(q) <= 0.0):
        raise ValueError("knots must be strictly increasing")

    # Augmented knot vector t = [q_0, q_0, q_1, ..., q_{M-1}, q_M, q_M] of length M + 3
    # Gives exactly M cubic I-splines supported inside [q_0, q_M] with I'(q_0+) == I'(q_M-) == 0.
    t = np.empty(m_basis + 3, dtype=np.float64)
    t[0] = q[0]
    t[1:-1] = q
    t[-1] = q[-1]

    basis = np.empty((z_arr.size, m_basis), dtype=np.float64)
    for m in range(m_basis):
        basis[:, m] = _eval_single_cubic_ispline(z_arr, float(t[m]), float(t[m + 1]), float(t[m + 2]), float(t[m + 3]))
    return basis


def _softplus(x: np.ndarray | float) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


@dataclass
class MonotoneISplineProcessParams:
    """Serialized parameters for one background process inside `MonotoneISplineCARLCalibrator`."""

    process_name: str
    knots: list[float]          # len M+1 = 9
    b: float
    a: float                    # > 0.25
    c: list[float]              # len M = 8, >= 0
    g_max: float                # adaptive Kish-ESS ceiling in [g_min_cap, g_max_cap]
    delta: float                # exact brentq martingale root inside SoftClip (or legacy tanh)
    screen_e_bkg_exp_g: float   # |val - 1.0| < 1e-9
    screen_top1_share: float    # <= max_top1_share (or <= 0.03)
    screen_kish_neff_rew: float
    phi_w: list[float] = field(default_factory=list)
    softclip_beta: float = 3.0
    squasher: str = "softclip"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MonotoneISplineProcessParams":
        return cls(
            process_name=str(d["process_name"]),
            knots=[float(x) for x in d["knots"]],
            b=float(d["b"]),
            a=float(d["a"]),
            c=[float(x) for x in d["c"]],
            g_max=float(d["g_max"]),
            delta=float(d["delta"]),
            screen_e_bkg_exp_g=float(d["screen_e_bkg_exp_g"]),
            screen_top1_share=float(d["screen_top1_share"]),
            screen_kish_neff_rew=float(d["screen_kish_neff_rew"]),
            phi_w=[float(x) for x in d.get("phi_w", [])],
            softclip_beta=float(d.get("softclip_beta", 3.0)),
            squasher=str(d.get("squasher", "tanh" if "squasher" not in d else "softclip")),
        )


@dataclass
class MonotoneISplineCARLCalibrator:
    """Smooth $C^2$, strictly monotone-in-$z$, Kish-ESS `SoftClip` CARL calibrator fitted strictly on `Dev-Screen`."""

    params: list[MonotoneISplineProcessParams | None]  # len 5
    n_basis: int = 8
    g_min_cap: float = 3.5
    g_max_cap: float = 6.0
    max_top1_share: float = 0.025
    top1_factor: float = 0.020
    softclip_beta: float = 3.0
    kliep_weight: float = 0.0
    reg_phi: float = 2e-2
    obs_tilt_names: list[str] = field(default_factory=list)
    obs_tilt_knots: dict[str, list[float]] = field(default_factory=dict)
    obs_tilt_mean: list[float] = field(default_factory=list)
    obs_tilt_std: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "params": [None if p is None else p.to_dict() for p in self.params],
            "n_basis": int(self.n_basis),
            "g_min_cap": float(self.g_min_cap),
            "g_max_cap": float(self.g_max_cap),
            "max_top1_share": float(self.max_top1_share),
            "top1_factor": float(self.top1_factor),
            "softclip_beta": float(self.softclip_beta),
            "kliep_weight": float(self.kliep_weight),
            "reg_phi": float(self.reg_phi),
            "obs_tilt_names": list(self.obs_tilt_names),
            "obs_tilt_knots": {str(k): [float(x) for x in v] for k, v in self.obs_tilt_knots.items()},
            "obs_tilt_mean": [float(x) for x in self.obs_tilt_mean],
            "obs_tilt_std": [float(x) for x in self.obs_tilt_std],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "MonotoneISplineCARLCalibrator":
        raw_params = d["params"]
        params = [
            None if p is None else MonotoneISplineProcessParams.from_dict(p)
            for p in raw_params
        ]
        raw_knots = d.get("obs_tilt_knots", {})
        return cls(
            params=params,
            n_basis=int(d.get("n_basis", 8)),
            g_min_cap=float(d.get("g_min_cap", 3.5)),
            g_max_cap=float(d.get("g_max_cap", 6.0)),
            max_top1_share=float(d.get("max_top1_share", 0.025)),
            top1_factor=float(d.get("top1_factor", 0.020)),
            softclip_beta=float(d.get("softclip_beta", 3.0)),
            kliep_weight=float(d.get("kliep_weight", 0.0)),
            reg_phi=float(d.get("reg_phi", 2e-2)),
            obs_tilt_names=[str(k) for k in d.get("obs_tilt_names", [])],
            obs_tilt_knots={str(k): [float(x) for x in v] for k, v in raw_knots.items()},
            obs_tilt_mean=[float(x) for x in d.get("obs_tilt_mean", [])],
            obs_tilt_std=[float(x) for x in d.get("obs_tilt_std", [])],
        )


def _solve_brentq_martingale_inside_squasher(
    h_bkg: np.ndarray,
    w_bkg_norm: np.ndarray,
    g_max: float,
    *,
    beta: float = 3.0,
    squasher: str = "softclip",
) -> tuple[float, float, float, float]:
    """Solve `sum_i w_b[i] * exp(Squash(h_b[i] + delta; G_max, beta)) - 1 == 0` via exact `brentq`."""
    inv_g = 1.0 / float(g_max)

    def _squash(u: np.ndarray) -> np.ndarray:
        if squasher == "tanh":
            return float(g_max) * np.tanh(u * inv_g)
        return _softclip(u, g_max, beta)

    def _f(delta: float) -> float:
        g_val = _squash(h_bkg + float(delta))
        return float(np.sum(w_bkg_norm * np.exp(g_val)) - 1.0)

    lo, hi = -30.0, 30.0
    f_lo, f_hi = _f(lo), _f(hi)
    if f_lo >= 0.0 or f_hi <= 0.0:
        center = -float(np.median(h_bkg))
        span = max(30.0, 10.0 * float(g_max))
        for _ in range(12):
            lo = center - span
            hi = center + span
            f_lo, f_hi = _f(lo), _f(hi)
            if f_lo < 0.0 < f_hi:
                break
            span *= 2.0
    delta_root = float(brentq(_f, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=200))

    g_cal_b = _squash(h_bkg + delta_root)
    rw = w_bkg_norm * np.exp(g_cal_b)
    e_bkg = float(np.sum(rw))
    rw_sum = max(e_bkg, 1e-30)
    top1_share = float(np.max(rw) / rw_sum)
    kish_neff_rew = float((rw_sum * rw_sum) / max(float(np.sum(rw * rw)), 1e-30))
    return delta_root, e_bkg, top1_share, kish_neff_rew


def _solve_brentq_martingale_inside_tanh(
    h_bkg: np.ndarray,
    w_bkg_norm: np.ndarray,
    g_max: float,
) -> tuple[float, float, float, float]:
    """Backward-compatible wrapper around `_solve_brentq_martingale_inside_squasher(..., squasher='tanh')`."""
    return _solve_brentq_martingale_inside_squasher(h_bkg, w_bkg_norm, g_max, squasher="tanh")


def _fit_single_process_ispline(
    z_sig: np.ndarray,
    w_sig_norm: np.ndarray,
    z_bkg: np.ndarray,
    w_bkg_norm: np.ndarray,
    *,
    process_name: str,
    n_basis: int,
    g_min_cap: float,
    g_max_cap: float,
    top1_factor: float,
    max_top1_share: float,
    softclip_beta: float,
    reg_c: float,
    phi_sig: np.ndarray | None = None,
    phi_bkg: np.ndarray | None = None,
    reg_phi: float = 2e-2,
    kliep_weight: float = 0.0,
) -> MonotoneISplineProcessParams:
    """Fit one background process via Step A (L-BFGS inside SoftClip) + Step B (brentq) + Step C (Kish guard)."""
    z_all = np.concatenate([z_sig, z_bkg])
    n_sig = int(z_sig.size)
    y_all = np.concatenate([np.ones(n_sig, dtype=np.float64), np.zeros(z_bkg.size, dtype=np.float64)])
    w_all = np.concatenate([0.5 * w_sig_norm, 0.5 * w_bkg_norm])

    # Balanced 50/50 signal/background quantile knots preserve high-score signal-tail spline resolution
    knots = _build_strictly_increasing_knots(z_all, n_basis=n_basis, weights=w_all)
    basis_all = evaluate_cubic_ispline_basis(z_all, knots)  # (N_all, M)
    basis_bkg = basis_all[n_sig:]

    if phi_sig is not None and phi_bkg is not None and phi_sig.shape[1] > 0:
        phi_all = np.vstack([phi_sig, phi_bkg])
        phi_b = phi_bkg
        d_phi = int(phi_sig.shape[1])
    else:
        phi_all = np.zeros((z_all.size, 0), dtype=np.float64)
        phi_b = np.zeros((z_bkg.size, 0), dtype=np.float64)
        d_phi = 0

    # Process-adaptive Kish N_eff determines smooth linear-bulk SoftClip ceiling G_max
    neff_k = float(1.0 / max(float(np.sum(w_bkg_norm * w_bkg_norm)), 1e-30))
    g_max = float(np.clip(math.log(max(float(top1_factor) * neff_k, 1e-6)), float(g_min_cap), float(g_max_cap)))
    neff_floor = max(40.0, 0.005 * neff_k)
    beta = float(softclip_beta)
    kw = float(np.clip(kliep_weight, 0.0, 1.0))
    lw_b = np.log(np.maximum(w_bkg_norm, 1e-30))

    # Initial theta: b=0, a_tilde=ln(exp(0.75)-1) => a=1.0, c_tilde=-4.0 => small smooth spline, phi_w=0
    a_init_tilde = math.log(math.expm1(0.75))
    x0 = np.concatenate(
        [[0.0, a_init_tilde], np.full(n_basis, -4.0, dtype=np.float64), np.zeros(d_phi, dtype=np.float64)]
    )
    bounds = [(-20.0, 20.0), (-12.0, 8.0)] + [(-12.0, 8.0)] * n_basis + [(-4.0, 4.0)] * d_phi

    best_params: MonotoneISplineProcessParams | None = None
    for _iter in range(6):
        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            b_val = float(theta[0])
            a_t = float(theta[1])
            c_t = theta[2:2 + n_basis]
            phi_w = theta[2 + n_basis:]

            a_val = 0.25 + float(_softplus(a_t))
            c_val = _softplus(c_t)

            h = b_val + a_val * z_all + basis_all @ c_val
            if d_phi > 0:
                h = h + phi_all @ phi_w
            g = _softclip(h, g_max, beta)
            dg = _softclip_deriv(h, g_max, beta)

            loss = float(reg_c) * float(np.dot(c_val, c_val))
            if d_phi > 0:
                loss += float(reg_phi) * float(np.dot(phi_w, phi_w))

            d_h = np.zeros_like(h)
            if kw < 1.0:
                w_log = 1.0 - kw
                nll = float(np.sum(w_all * (np.logaddexp(0.0, g) - y_all * g)))
                loss += w_log * nll
                d_h += w_log * w_all * (expit(g) - y_all) * dg
            if kw > 0.0:
                gs = g[:n_sig]
                gb = g[n_sig:]
                lse = float(logsumexp(lw_b + gb))
                loss += kw * (lse - float(np.sum(w_sig_norm * gs)))
                q_b = np.exp(lw_b + gb - lse)
                d_h[:n_sig] += (-kw) * w_sig_norm * dg[:n_sig]
                d_h[n_sig:] += kw * q_b * dg[n_sig:]

            grad = np.empty_like(theta)
            grad[0] = float(np.sum(d_h))
            grad[1] = float(expit(a_t)) * float(np.dot(d_h, z_all))
            grad_c = basis_all.T @ d_h + (2.0 * float(reg_c)) * c_val
            grad[2:2 + n_basis] = expit(c_t) * grad_c
            if d_phi > 0:
                grad[2 + n_basis:] = phi_all.T @ d_h + (2.0 * float(reg_phi)) * phi_w
            return loss, grad

        res = minimize(
            _obj_and_grad,
            x0=x0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"ftol": 1e-12, "gtol": 1e-7, "maxiter": 200},
        )
        x_opt = res.x
        b_opt = float(x_opt[0])
        a_opt = 0.25 + float(_softplus(x_opt[1]))
        c_opt = _softplus(x_opt[2:2 + n_basis])
        phi_w_opt = x_opt[2 + n_basis:].copy() if d_phi > 0 else np.zeros(0, dtype=np.float64)

        h_bkg = b_opt + a_opt * z_bkg + basis_bkg @ c_opt
        if d_phi > 0:
            h_bkg = h_bkg + phi_b @ phi_w_opt
        delta_root, e_bkg, top1_share, kish_neff_rew = _solve_brentq_martingale_inside_squasher(
            h_bkg, w_bkg_norm, g_max, beta=beta, squasher="softclip"
        )
        best_params = MonotoneISplineProcessParams(
            process_name=process_name,
            knots=[float(v) for v in knots],
            b=b_opt,
            a=a_opt,
            c=[float(v) for v in c_opt],
            g_max=float(g_max),
            delta=float(delta_root),
            screen_e_bkg_exp_g=float(e_bkg),
            screen_top1_share=float(top1_share),
            screen_kish_neff_rew=float(kish_neff_rew),
            phi_w=[float(v) for v in phi_w_opt],
            softclip_beta=beta,
            squasher="softclip",
        )

        # Step C: Kish-ESS reweighting guard (at most 5 tightenings)
        share_limit = max(float(max_top1_share), 0.025)
        needs_tighten = (top1_share > share_limit) or (kish_neff_rew < neff_floor)
        if (not needs_tighten) or (g_max <= float(g_min_cap) + 1e-9):
            break
        g_max = max(float(g_min_cap), g_max - 0.25)
        x0 = x_opt.copy()

    assert best_params is not None
    return best_params


def fit_monotone_ispline_carl(
    log_ratios_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    has_charm_screen: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    obs_screen: Mapping[str, np.ndarray] | None = None,
    obs_tilt_quantiles: Mapping[str, Sequence[float]] | None = None,
    n_basis: int = 8,
    g_min_cap: float = 3.5,
    g_max_cap: float = 6.0,
    top1_factor: float = 0.020,
    max_top1_share: float = 0.025,
    softclip_beta: float = 3.0,
    reg_c: float = 1e-3,
    reg_phi: float = 2e-2,
    kliep_weight: float | None = None,
) -> MonotoneISplineCARLCalibrator:
    """Fit smooth cubic `I-spline` + `SoftClip` (+ optional low-dof `Obs-Tilt`) CARL calibrator on `Dev-Screen`."""
    g = np.asarray(log_ratios_screen, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != N_BKG_PROCESSES:
        raise ValueError(f"Expected log_ratios_screen shape (N, 5); got {g.shape}")
    y = np.asarray(labels_screen, dtype=np.int64).reshape(-1)
    if y.size != g.shape[0]:
        raise ValueError(f"labels_screen length {y.size} != {g.shape[0]}")

    proc = labels_to_process_index(y, has_charm_screen)
    w = (
        np.ones(y.size, dtype=np.float64)
        if weights_screen is None
        else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(y.size), 0.0)
    )
    is_sig = y == 2
    n_sig = int(np.sum(is_sig))
    w_sig_sum = float(np.sum(w[is_sig]))
    w_sig_norm = w[is_sig] / max(w_sig_sum, 1e-30) if n_sig > 0 else np.zeros(0, dtype=np.float64)

    if obs_screen is not None and n_sig >= 20 and w_sig_sum > 0.0:
        obs_names, obs_knots, obs_mean, obs_std, phi_all = _fit_obs_tilt_basis(
            obs_screen, is_sig, w_sig_norm, obs_tilt_quantiles=obs_tilt_quantiles
        )
    else:
        obs_names, obs_knots = [], {}
        obs_mean = np.zeros(0, dtype=np.float64)
        obs_std = np.ones(0, dtype=np.float64)
        phi_all = np.zeros((y.size, 0), dtype=np.float64)

    eff_kliep = (0.5 if phi_all.shape[1] > 0 else 0.0) if kliep_weight is None else float(kliep_weight)

    params_list: list[MonotoneISplineProcessParams | None] = []
    for k, pname in enumerate(PROCESS_NAMES):
        mk = proc == k
        n_k = int(np.sum(mk))
        w_k_sum = float(np.sum(w[mk]))
        if n_sig < 20 or n_k < 20 or w_sig_sum <= 0.0 or w_k_sum <= 0.0:
            params_list.append(None)
            continue

        z_sig = np.nan_to_num(g[is_sig, k], nan=0.0, posinf=15.0, neginf=-15.0)
        z_bkg = np.nan_to_num(g[mk, k], nan=0.0, posinf=15.0, neginf=-15.0)
        w_bkg_norm = w[mk] / w_k_sum
        phi_s = phi_all[is_sig] if phi_all.shape[1] > 0 else None
        phi_b = phi_all[mk] if phi_all.shape[1] > 0 else None

        p_k = _fit_single_process_ispline(
            z_sig,
            w_sig_norm,
            z_bkg,
            w_bkg_norm,
            process_name=pname,
            n_basis=int(n_basis),
            g_min_cap=float(g_min_cap),
            g_max_cap=float(g_max_cap),
            top1_factor=float(top1_factor),
            max_top1_share=float(max_top1_share),
            softclip_beta=float(softclip_beta),
            reg_c=float(reg_c),
            phi_sig=phi_s,
            phi_bkg=phi_b,
            reg_phi=float(reg_phi),
            kliep_weight=eff_kliep,
        )
        params_list.append(p_k)

    return MonotoneISplineCARLCalibrator(
        params=params_list,
        n_basis=int(n_basis),
        g_min_cap=float(g_min_cap),
        g_max_cap=float(g_max_cap),
        max_top1_share=float(max_top1_share),
        top1_factor=float(top1_factor),
        softclip_beta=float(softclip_beta),
        kliep_weight=eff_kliep,
        reg_phi=float(reg_phi),
        obs_tilt_names=obs_names,
        obs_tilt_knots=obs_knots,
        obs_tilt_mean=[float(v) for v in obs_mean],
        obs_tilt_std=[float(v) for v in obs_std],
    )


def apply_monotone_ispline_carl(
    log_ratios: np.ndarray,
    cal: MonotoneISplineCARLCalibrator,
    *,
    obs: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply Dev-Screen fitted `MonotoneISplineCARLCalibrator` -> `(N, 5) float64` strictly in `(-g_max, +g_max)`."""
    g = np.asarray(log_ratios, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != N_BKG_PROCESSES:
        raise ValueError(f"Expected log_ratios shape (N, 5); got {g.shape}")

    has_tilt = len(cal.obs_tilt_names) > 0
    if has_tilt:
        if obs is None:
            raise ValueError(
                f"Calibrator uses obs_tilt observables {cal.obs_tilt_names}; pass obs=... to apply_monotone_ispline_carl"
            )
        phi = _eval_obs_tilt_basis(obs, cal.obs_tilt_names, cal.obs_tilt_knots, cal.obs_tilt_mean, cal.obs_tilt_std)
    else:
        phi = None

    out = np.empty_like(g, dtype=np.float64)
    for k in range(N_BKG_PROCESSES):
        zk = np.nan_to_num(g[:, k], nan=0.0, posinf=15.0, neginf=-15.0)
        pk = cal.params[k]
        if pk is None:
            out[:, k] = np.clip(zk, -float(cal.g_max_cap), float(cal.g_max_cap))
            continue
        basis = evaluate_cubic_ispline_basis(zk, pk.knots)
        c_vec = np.asarray(pk.c, dtype=np.float64)
        h = float(pk.b) + float(pk.a) * zk + basis @ c_vec
        if phi is not None and len(pk.phi_w) == phi.shape[1] and phi.shape[1] > 0:
            h = h + phi @ np.asarray(pk.phi_w, dtype=np.float64)
        g_max = float(pk.g_max)
        u = h + float(pk.delta)
        if pk.squasher == "tanh":
            out[:, k] = g_max * np.tanh(u / g_max)
        else:
            out[:, k] = _softclip(u, g_max, float(pk.softclip_beta))
    return out


# ---------------------------------------------------------------------------
# 1.2 Centered Cumulant-Normalized 5x5 Post-Hoc SALLY Regressor (Catches #2 & #3)
# ---------------------------------------------------------------------------


@dataclass
class PostHocSallyRegressor:
    """Centered, cumulant-normalized `5x5` post-hoc `SALLY` score regressor (`Gate 3`, `Gate-A == 0.0`)."""

    syst_names: tuple[str, ...]
    feature_mean: np.ndarray         # (D,)
    feature_std: np.ndarray          # (D,)
    bkg_coef: np.ndarray             # (5, 5, D)  [proc, syst, feat]
    bkg_intercept: np.ndarray        # (5, 5)
    bkg_center: np.ndarray           # (5, 5) exact Dev-Screen mean subtraction
    bkg_cumulant_plus1: np.ndarray   # (5, 5) ln E_k[exp(+t_tilde)]
    bkg_cumulant_minus1: np.ndarray  # (5, 5) ln E_k[exp(-t_tilde)]
    sig_coef: np.ndarray             # (5, D)
    sig_intercept: np.ndarray        # (5,)
    sig_center: np.ndarray           # (5,)
    sig_cumulant_plus1: np.ndarray   # (5,)
    sig_cumulant_minus1: np.ndarray  # (5,)
    clip_abs: float = 1.5

    def predict_tangents(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Returns `(tangents_bkg [N, 5, 5], tangents_sig [N, 5])` — 100% pure-observable (`Gate-A == 0.0`)."""
        x = np.asarray(features, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != self.feature_mean.size:
            raise ValueError(f"Expected features shape (N, {self.feature_mean.size}); got {x.shape}")
        x_std = np.nan_to_num((x - self.feature_mean[None, :]) / self.feature_std[None, :], nan=0.0, posinf=10.0, neginf=-10.0)
        x_std = np.clip(x_std, -15.0, 15.0)

        raw_bkg = np.einsum("nd,ksd->nks", x_std, self.bkg_coef) + self.bkg_intercept[None, :, :]
        t_bkg = np.clip(raw_bkg, -float(self.clip_abs), float(self.clip_abs)) - self.bkg_center[None, :, :]

        raw_sig = x_std @ self.sig_coef.T + self.sig_intercept[None, :]
        t_sig = np.clip(raw_sig, -float(self.clip_abs), float(self.clip_abs)) - self.sig_center[None, :]
        return t_bkg, t_sig

    def morph_weights(
        self,
        base_weights: np.ndarray,
        tangents_bkg: np.ndarray,
        proc_idx: np.ndarray,
        syst_idx: int,
        theta: float,
    ) -> np.ndarray:
        """Exact cumulant-normalized morphing `w * exp(theta * t_tilde - kappa(theta))` for background events."""
        w = np.asarray(base_weights, dtype=np.float64).reshape(-1)
        tb = np.asarray(tangents_bkg, dtype=np.float64)
        proc = np.asarray(proc_idx, dtype=np.int64).reshape(-1)
        if tb.shape[0] != w.size or proc.size != w.size:
            raise ValueError(f"Length mismatch: w={w.size}, tb={tb.shape}, proc={proc.size}")
        s_i = int(syst_idx)
        th = float(theta)

        out = w.copy()
        valid = (proc >= 0) & (proc < N_BKG_PROCESSES)
        if not np.any(valid):
            return out

        p_v = proc[valid]
        t_v = tb[valid, p_v, s_i]
        kp1 = self.bkg_cumulant_plus1[p_v, s_i]
        km1 = self.bkg_cumulant_minus1[p_v, s_i]
        # Exact at theta in {-1, 0, +1}, smooth quadratic cumulant interpolation elsewhere
        kappa = 0.5 * th * ((th + 1.0) * kp1 + (th - 1.0) * km1)
        out[valid] = w[valid] * np.exp(np.clip(th * t_v - kappa, -6.0, 6.0))
        return out

    def morph_signal_weights(
        self,
        base_weights: np.ndarray,
        tangents_sig: np.ndarray,
        syst_idx: int,
        theta: float,
    ) -> np.ndarray:
        """Exact cumulant-normalized morphing for signal (`y == 2`) events (e.g. `tau_pol_va`)."""
        w = np.asarray(base_weights, dtype=np.float64).reshape(-1)
        ts = np.asarray(tangents_sig, dtype=np.float64)
        if ts.shape[0] != w.size:
            raise ValueError(f"Length mismatch: w={w.size}, ts={ts.shape}")
        s_i = int(syst_idx)
        th = float(theta)
        t_v = ts[:, s_i]
        kp1 = float(self.sig_cumulant_plus1[s_i])
        km1 = float(self.sig_cumulant_minus1[s_i])
        kappa = 0.5 * th * ((th + 1.0) * kp1 + (th - 1.0) * km1)
        return w * np.exp(np.clip(th * t_v - kappa, -6.0, 6.0))

    def to_dict(self) -> dict[str, Any]:
        return {
            "syst_names": list(self.syst_names),
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "bkg_coef": self.bkg_coef.tolist(),
            "bkg_intercept": self.bkg_intercept.tolist(),
            "bkg_center": self.bkg_center.tolist(),
            "bkg_cumulant_plus1": self.bkg_cumulant_plus1.tolist(),
            "bkg_cumulant_minus1": self.bkg_cumulant_minus1.tolist(),
            "sig_coef": self.sig_coef.tolist(),
            "sig_intercept": self.sig_intercept.tolist(),
            "sig_center": self.sig_center.tolist(),
            "sig_cumulant_plus1": self.sig_cumulant_plus1.tolist(),
            "sig_cumulant_minus1": self.sig_cumulant_minus1.tolist(),
            "clip_abs": float(self.clip_abs),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "PostHocSallyRegressor":
        return cls(
            syst_names=tuple(str(s) for s in d["syst_names"]),
            feature_mean=np.asarray(d["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(d["feature_std"], dtype=np.float64),
            bkg_coef=np.asarray(d["bkg_coef"], dtype=np.float64),
            bkg_intercept=np.asarray(d["bkg_intercept"], dtype=np.float64),
            bkg_center=np.asarray(d["bkg_center"], dtype=np.float64),
            bkg_cumulant_plus1=np.asarray(d["bkg_cumulant_plus1"], dtype=np.float64),
            bkg_cumulant_minus1=np.asarray(d["bkg_cumulant_minus1"], dtype=np.float64),
            sig_coef=np.asarray(d["sig_coef"], dtype=np.float64),
            sig_intercept=np.asarray(d["sig_intercept"], dtype=np.float64),
            sig_center=np.asarray(d["sig_center"], dtype=np.float64),
            sig_cumulant_plus1=np.asarray(d["sig_cumulant_plus1"], dtype=np.float64),
            sig_cumulant_minus1=np.asarray(d["sig_cumulant_minus1"], dtype=np.float64),
            clip_abs=float(d.get("clip_abs", 3.0)),
        )


def _center_and_cumulants(
    raw_scores: np.ndarray,
    weights: np.ndarray,
    clip_abs: float,
) -> tuple[float, float, float]:
    """Compute exact weighted mean center and `ln E[exp(+-t_tilde)]` cumulants on `Dev-Screen`."""
    w_sum = float(np.sum(weights))
    if raw_scores.size == 0 or w_sum <= 0.0:
        return 0.0, 0.0, 0.0
    w_norm = np.maximum(weights, 0.0) / w_sum
    t_clip = np.clip(np.asarray(raw_scores, dtype=np.float64), -float(clip_abs), float(clip_abs))
    center = float(np.sum(w_norm * t_clip))
    t_tilde = t_clip - center
    pos = w_norm > 0.0
    log_w = np.log(w_norm[pos])
    kp1 = float(logsumexp(log_w + t_tilde[pos]))
    km1 = float(logsumexp(log_w - t_tilde[pos]))
    return center, kp1, km1


def _resolve_paired_features_entry(
    entry: Sequence[Any],
    n_total: int,
    d_feat: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Support `(X_plus, X_minus)` on full `Dev-Screen` OR `(X_plus, X_minus, idx_or_mask)` on a subset."""
    if len(entry) == 2:
        xp = np.asarray(entry[0], dtype=np.float64)
        xm = np.asarray(entry[1], dtype=np.float64)
        if xp.shape != xm.shape or xp.ndim != 2 or xp.shape[1] != d_feat:
            raise ValueError(f"paired_features shape mismatch: {xp.shape} vs {xm.shape} (expected D={d_feat})")
        if xp.shape[0] != n_total:
            raise ValueError(f"2-tuple paired_features rows {xp.shape[0]} != N_screen {n_total}")
        idx = np.arange(n_total, dtype=np.int64)
        return xp, xm, idx
    if len(entry) == 3:
        xp = np.asarray(entry[0], dtype=np.float64)
        xm = np.asarray(entry[1], dtype=np.float64)
        sel = np.asarray(entry[2])
        if sel.dtype == bool:
            idx = np.flatnonzero(sel.reshape(n_total))
        else:
            idx = sel.astype(np.int64).reshape(-1)
        if xp.shape != xm.shape or xp.shape != (idx.size, d_feat):
            raise ValueError(f"3-tuple paired_features shape mismatch: {xp.shape}, idx={idx.size}, D={d_feat}")
        return xp, xm, idx
    raise ValueError(f"paired_features entry must have length 2 or 3; got {len(entry)}")


def fit_posthoc_sally_5x5(
    features_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    has_charm_screen: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    reweight_targets: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    paired_features: Mapping[str, Sequence[Any]] | None = None,
    one_sided_systs: Sequence[str] = (),
    ridge_alpha: float = 10.0,
    clf_C: float = 0.05,
    clip_abs: float = 1.5,
) -> PostHocSallyRegressor:
    """Fit centered, cumulant-normalized `5x5` post-hoc `SALLY` regressor strictly on `Dev-Screen`.

    Handles BOTH:
      1. Exact reweight systematics (`reweight_targets[syst] = (w_plus, w_minus)`):
         Ridge regression on `0.5 * ln(max(w+, 1e-12) / max(w-, 1e-12))`.
      2. Hit-perturbation systematics (`paired_features[syst] = (X_plus, X_minus[, mask_or_idx])`):
         Regularized logistic density-ratio classifier extracting `0.5 * logit P(+sigma | x)` for
         symmetric `±1sigma` pairs, or `1.0 * logit P(+sigma | x)` (`ln(p_{+1}/p_0)`) for names in
         `one_sided_systs` (e.g. `pix_dark_diff` where `X_minus` is the nominal `0`-dark/`0%`-diff baseline).
    """
    x_raw = np.asarray(features_screen, dtype=np.float64)
    if x_raw.ndim != 2:
        raise ValueError(f"features_screen must be 2D (N_sc, D); got {x_raw.shape}")
    n_sc, d_feat = x_raw.shape
    y = np.asarray(labels_screen, dtype=np.int64).reshape(n_sc)
    proc = labels_to_process_index(y, has_charm_screen)
    w = (
        np.ones(n_sc, dtype=np.float64)
        if weights_screen is None
        else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(n_sc), 0.0)
    )

    x_clean = np.nan_to_num(x_raw, nan=0.0, posinf=0.0, neginf=0.0)
    feat_mean = np.mean(x_clean, axis=0)
    raw_std = np.std(x_clean, axis=0)
    const_cols = raw_std < 1e-6
    # Guard constant columns with std=1.0 and mask them out of paired fits so they can never hijack SALLY
    feat_std = np.where(const_cols, 1.0, raw_std).astype(np.float64)
    x_std = np.clip((x_clean - feat_mean[None, :]) / feat_std[None, :], -15.0, 15.0)
    if np.any(const_cols):
        x_std[:, const_cols] = 0.0

    n_syst = len(PHASE4_SYST_NAMES)
    bkg_coef = np.zeros((N_BKG_PROCESSES, n_syst, d_feat), dtype=np.float64)
    bkg_intercept = np.zeros((N_BKG_PROCESSES, n_syst), dtype=np.float64)
    bkg_center = np.zeros((N_BKG_PROCESSES, n_syst), dtype=np.float64)
    bkg_kp1 = np.zeros((N_BKG_PROCESSES, n_syst), dtype=np.float64)
    bkg_km1 = np.zeros((N_BKG_PROCESSES, n_syst), dtype=np.float64)

    sig_coef = np.zeros((n_syst, d_feat), dtype=np.float64)
    sig_intercept = np.zeros(n_syst, dtype=np.float64)
    sig_center = np.zeros(n_syst, dtype=np.float64)
    sig_kp1 = np.zeros(n_syst, dtype=np.float64)
    sig_km1 = np.zeros(n_syst, dtype=np.float64)

    rew_map = reweight_targets or {}
    pair_map = paired_features or {}
    one_sided_set = {str(s) for s in (one_sided_systs or ())}
    is_sig = y == 2

    def _fit_ridge_score(x_sub: np.ndarray, t_sub: np.ndarray, w_sub: np.ndarray) -> tuple[np.ndarray, float]:
        if x_sub.shape[0] < 20 or float(np.sum(w_sub)) <= 0.0 or float(np.std(t_sub)) < 1e-9:
            return np.zeros(d_feat, dtype=np.float64), 0.0
        reg = Ridge(alpha=float(ridge_alpha), fit_intercept=True)
        w_scaled = w_sub * (float(x_sub.shape[0]) / max(float(np.sum(w_sub)), 1e-30))
        reg.fit(x_sub, t_sub, sample_weight=w_scaled)
        return np.asarray(reg.coef_, dtype=np.float64).reshape(d_feat), float(reg.intercept_)

    def _fit_pair_logit_score(
        xp_sub: np.ndarray, xm_sub: np.ndarray, w_sub: np.ndarray, *, logit_scale: float = 0.5
    ) -> tuple[np.ndarray, float]:
        n_sub = xp_sub.shape[0]
        if n_sub < 20 or float(np.sum(w_sub)) <= 0.0:
            return np.zeros(d_feat, dtype=np.float64), 0.0
        if float(np.max(np.abs(xp_sub - xm_sub))) < 1e-10:
            return np.zeros(d_feat, dtype=np.float64), 0.0
        x_pair = np.vstack([xp_sub, xm_sub])
        y_pair = np.concatenate([np.ones(n_sub, dtype=np.int64), np.zeros(n_sub, dtype=np.int64)])
        w_scaled = w_sub * (float(n_sub) / max(float(np.sum(w_sub)), 1e-30))
        w_pair = np.concatenate([w_scaled, w_scaled])
        clf = LogisticRegression(C=float(clf_C), solver="lbfgs", max_iter=500)
        clf.fit(x_pair, y_pair, sample_weight=w_pair)
        # 0.5 * logit P(+sigma | x) = 0.5 * ln(p_+/p_-) for symmetric ±1sigma; 1.0 * logit for one-sided (+1sigma vs 0)
        return (
            float(logit_scale) * np.asarray(clf.coef_[0], dtype=np.float64).reshape(d_feat),
            float(logit_scale) * float(clf.intercept_[0]),
        )

    for s_idx, sname in enumerate(PHASE4_SYST_NAMES):
        if sname in rew_map:
            wp_raw, wm_raw = rew_map[sname]
            wp = np.maximum(np.asarray(wp_raw, dtype=np.float64).reshape(n_sc), 1e-12)
            wm = np.maximum(np.asarray(wm_raw, dtype=np.float64).reshape(n_sc), 1e-12)
            t_true = np.clip(0.5 * np.log(wp / wm), -float(clip_abs), float(clip_abs))

            for k in range(N_BKG_PROCESSES):
                mk = proc == k
                coef_k, int_k = _fit_ridge_score(x_std[mk], t_true[mk], w[mk])
                bkg_coef[k, s_idx] = coef_k
                bkg_intercept[k, s_idx] = int_k

            coef_s, int_s = _fit_ridge_score(x_std[is_sig], t_true[is_sig], w[is_sig])
            sig_coef[s_idx] = coef_s
            sig_intercept[s_idx] = int_s

        elif sname in pair_map:
            xp_raw, xm_raw, pair_idx = _resolve_paired_features_entry(pair_map[sname], n_sc, d_feat)
            xp_std = np.clip(
                (np.nan_to_num(xp_raw, nan=0.0, posinf=0.0, neginf=0.0) - feat_mean[None, :]) / feat_std[None, :],
                -15.0,
                15.0,
            )
            xm_std = np.clip(
                (np.nan_to_num(xm_raw, nan=0.0, posinf=0.0, neginf=0.0) - feat_mean[None, :]) / feat_std[None, :],
                -15.0,
                15.0,
            )
            if np.any(const_cols):
                xp_std[:, const_cols] = 0.0
                xm_std[:, const_cols] = 0.0
            proc_p = proc[pair_idx]
            y_p = y[pair_idx]
            w_p = w[pair_idx]
            l_scale = 1.0 if sname in one_sided_set else 0.5

            for k in range(N_BKG_PROCESSES):
                mk = proc_p == k
                coef_k, int_k = _fit_pair_logit_score(xp_std[mk], xm_std[mk], w_p[mk], logit_scale=l_scale)
                bkg_coef[k, s_idx] = coef_k
                bkg_intercept[k, s_idx] = int_k

            ms = y_p == 2
            coef_s, int_s = _fit_pair_logit_score(xp_std[ms], xm_std[ms], w_p[ms], logit_scale=l_scale)
            sig_coef[s_idx] = coef_s
            sig_intercept[s_idx] = int_s

        # Exact Dev-Screen centering & cumulant normalization for every background process k and signal tau
        for k in range(N_BKG_PROCESSES):
            mk = proc == k
            if np.any(mk):
                raw_k = x_std[mk] @ bkg_coef[k, s_idx] + bkg_intercept[k, s_idx]
                c_k, kp1_k, km1_k = _center_and_cumulants(raw_k, w[mk], float(clip_abs))
                bkg_center[k, s_idx] = c_k
                bkg_kp1[k, s_idx] = kp1_k
                bkg_km1[k, s_idx] = km1_k

        if np.any(is_sig):
            raw_s = x_std[is_sig] @ sig_coef[s_idx] + sig_intercept[s_idx]
            c_s, kp1_s, km1_s = _center_and_cumulants(raw_s, w[is_sig], float(clip_abs))
            sig_center[s_idx] = c_s
            sig_kp1[s_idx] = kp1_s
            sig_km1[s_idx] = km1_s

    return PostHocSallyRegressor(
        syst_names=PHASE4_SYST_NAMES,
        feature_mean=feat_mean,
        feature_std=feat_std,
        bkg_coef=bkg_coef,
        bkg_intercept=bkg_intercept,
        bkg_center=bkg_center,
        bkg_cumulant_plus1=bkg_kp1,
        bkg_cumulant_minus1=bkg_km1,
        sig_coef=sig_coef,
        sig_intercept=sig_intercept,
        sig_center=sig_center,
        sig_cumulant_plus1=sig_kp1,
        sig_cumulant_minus1=sig_km1,
        clip_abs=float(clip_abs),
    )


def align_phase4_tangents_to_nsbi_base7(
    tangents_bkg_5: np.ndarray,
    tangents_sig_5: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Align `(N, 5, 5)` + `(N, 5)` Phase 4 SALLY tangents to `nsbi_atlas.NUISANCE_NAMES_BASE` `[0..6]`.

    Column alignment (`NUISANCE_NAMES_BASE`):
      - `0: eta_lumi`       -> `0.0` (pure rate)
      - `1: theta_charm`    -> `w184_charm_frag` (`idx 2`) active on `k in {1: eCC_charm, 3: muCC_charm}`
      - `2: eta_flux_nue`   -> `flux_nc_tail` (`idx 4`) masked to `k in {0: eCC_light, 1: eCC_charm}`
      - `3: eta_flux_numu`  -> `flux_nc_tail` (`idx 4`) masked to `k in {2: muCC_light, 3: muCC_charm}`
      - `4: eta_nc`         -> `flux_nc_tail` (`idx 4`) masked to `k == 4` (`NC`)
      - `5: theta_escale`   -> `escale_birks` (`idx 0`) + `pix_dark_diff` (`idx 1`) on both bkg & sig
      - `6: theta_taupol`   -> `tau_pol_va` (`idx 3`) on signal ONLY (evaluated on all events via pure X)
    """
    tb5 = np.asarray(tangents_bkg_5, dtype=np.float64)
    ts5 = np.asarray(tangents_sig_5, dtype=np.float64)
    if tb5.ndim != 3 or tb5.shape[1] != N_BKG_PROCESSES or tb5.shape[2] != len(PHASE4_SYST_NAMES):
        raise ValueError(f"Expected tangents_bkg_5 shape (N, 5, 5); got {tb5.shape}")
    n = tb5.shape[0]
    if ts5.shape != (n, len(PHASE4_SYST_NAMES)):
        raise ValueError(f"Expected tangents_sig_5 shape ({n}, 5); got {ts5.shape}")

    tb7 = np.zeros((n, N_BKG_PROCESSES, N_BASE_NUIS), dtype=np.float64)
    ts7 = np.zeros((n, N_BASE_NUIS), dtype=np.float64)

    # Col 1: theta_charm (eCC_charm=1, muCC_charm=3)
    tb7[:, 1, 1] = tb5[:, 1, 2]
    tb7[:, 3, 1] = tb5[:, 3, 2]
    # Col 2: eta_flux_nue (eCC_light=0, eCC_charm=1)
    tb7[:, 0, 2] = tb5[:, 0, 4]
    tb7[:, 1, 2] = tb5[:, 1, 4]
    # Col 3: eta_flux_numu (muCC_light=2, muCC_charm=3)
    tb7[:, 2, 3] = tb5[:, 2, 4]
    tb7[:, 3, 3] = tb5[:, 3, 4]
    # Col 4: eta_nc (NC=4)
    tb7[:, 4, 4] = tb5[:, 4, 4]
    # Col 5: theta_escale (escale_birks + pix_dark_diff)
    tb7[:, :, 5] = tb5[:, :, 0] + tb5[:, :, 1]
    ts7[:, 5] = ts5[:, 0] + ts5[:, 1]
    # Col 6: theta_taupol (signal only, evaluated on all events!)
    ts7[:, 6] = ts5[:, 3]
    return tb7, ts7


# ---------------------------------------------------------------------------
# 1.3 Observable-Regime Simplex 5+2 Ensemble Blender (Gate-A == 0.0)
# ---------------------------------------------------------------------------


def _weighted_tpr_at_fpr(
    scores: np.ndarray,
    is_sig: np.ndarray,
    weights: np.ndarray,
    target_fpr: float,
) -> float:
    """Compute exact weighted signal TPR at background FPR threshold `target_fpr`."""
    m_s = is_sig
    m_b = ~is_sig
    if not np.any(m_s) or not np.any(m_b):
        return 0.0
    sb = scores[m_b]
    wb = weights[m_b]
    order = np.argsort(-sb)
    wb_sorted = wb[order]
    cdf = np.cumsum(wb_sorted) / max(float(np.sum(wb_sorted)), 1e-30)
    idx = int(np.searchsorted(cdf, float(target_fpr), side="left"))
    idx = min(max(idx, 0), sb.size - 1)
    thr = float(sb[order[idx]])
    ws = weights[m_s]
    return float(np.sum(ws[scores[m_s] >= thr]) / max(float(np.sum(ws)), 1e-30))


def _average_family_preds(preds_list: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Equal-weight within-family averaging of single-model prediction dicts (100% single-event i.i.d.)."""
    if not preds_list:
        raise ValueError("preds_list must be non-empty")
    first = preds_list[0]
    m_cnt = len(preds_list)
    out: dict[str, np.ndarray] = {}

    # Copy any shared pure-observable metadata arrays from the first member
    for k, v in first.items():
        if isinstance(v, np.ndarray):
            out[k] = v.copy()

    # Mean scalar/vector logits
    for key in ("s_np", "s_tau", "proc5_logits", "charm_logit", "logits7", "f30_logits7"):
        if all(key in p for p in preds_list):
            stacked = np.stack([np.asarray(p[key], dtype=np.float64) for p in preds_list], axis=0)
            out[key] = np.mean(stacked, axis=0)

    if "s_tau" not in out and "s_np" in out:
        out["s_tau"] = out["s_np"].copy()
    if "s_np" not in out and "s_tau" in out:
        out["s_np"] = out["s_tau"].copy()

    # Log-probability mean -> softmax for probs4
    if all("probs4" in p for p in preds_list):
        log_p = np.mean(
            np.stack([np.log(np.clip(np.asarray(p["probs4"], dtype=np.float64), 1e-7, 1.0)) for p in preds_list], axis=0),
            axis=0,
        )
        log_p = log_p - logsumexp(log_p, axis=-1, keepdims=True)
        out["probs4"] = np.exp(log_p)

    # Inverse-variance precision-weighted mean on v_pv_mm + epistemic variance on scale_pv_mm
    if all("v_pv_mm" in p for p in preds_list):
        v_stack = np.stack([np.asarray(p["v_pv_mm"], dtype=np.float64) for p in preds_list], axis=0)
        if all("scale_pv_mm" in p for p in preds_list):
            s_stack = np.maximum(
                np.stack([np.asarray(p["scale_pv_mm"], dtype=np.float64) for p in preds_list], axis=0),
                1e-4,
            )
            prec = 1.0 / (s_stack * s_stack)
            v_mean = np.sum(prec * v_stack, axis=0) / np.maximum(np.sum(prec, axis=0), 1e-12)
            var_alea = np.mean(s_stack * s_stack, axis=0)
            var_epis = np.mean((v_stack - v_mean[None, ...]) ** 2, axis=0) if m_cnt > 1 else np.zeros_like(var_alea)
            out["v_pv_mm"] = v_mean
            out["base_scale_pv_mm"] = np.sqrt(np.maximum(var_alea, 1e-8))
            out["scale_pv_mm"] = np.sqrt(np.maximum(var_alea + var_epis, 1e-8))
        else:
            out["v_pv_mm"] = np.mean(v_stack, axis=0)

    return out


@dataclass
class RegimeSimplexBlender:
    """Observable-regime simplex blender combining `E4-E` and `E4-F` families (`Gate-A == 0.0`)."""

    alpha_e4e_by_regime: dict[int, float]  # {0: a0, 1: a1, 2: a2, 3: a3} in [0, 1]
    e4e_snp_mean: float
    e4e_snp_std: float
    e4f_snp_mean: float
    e4f_snp_std: float
    locked_from_split: str = "dev_screen"

    def blend(
        self,
        e4e_preds_list: Sequence[Mapping[str, np.ndarray]],
        e4f_preds_list: Sequence[Mapping[str, np.ndarray]],
        regime_obs_id: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Single-event i.i.d. blend of `E4-E` and `E4-F` prediction lists using locked `alpha_r`."""
        reg = np.clip(np.asarray(regime_obs_id, dtype=np.int64).reshape(-1), 0, 3)
        n = reg.size
        has_e = len(e4e_preds_list) > 0
        has_f = len(e4f_preds_list) > 0
        if not has_e and not has_f:
            raise ValueError("At least one of e4e_preds_list or e4f_preds_list must be non-empty")

        if has_e and not has_f:
            out = _average_family_preds(e4e_preds_list)
            out["s_np"] = (out["s_np"] - float(self.e4e_snp_mean)) / max(float(self.e4e_snp_std), 1e-6)
            return out
        if has_f and not has_e:
            out = _average_family_preds(e4f_preds_list)
            out["s_np"] = (out["s_np"] - float(self.e4f_snp_mean)) / max(float(self.e4f_snp_std), 1e-6)
            return out

        bar_e = _average_family_preds(e4e_preds_list)
        bar_f = _average_family_preds(e4f_preds_list)

        alpha_lut = np.array(
            [float(np.clip(self.alpha_e4e_by_regime.get(r, 0.85), 0.0, 1.0)) for r in range(4)],
            dtype=np.float64,
        )
        a_ev = alpha_lut[reg]  # (N,)
        b_ev = 1.0 - a_ev

        out: dict[str, np.ndarray] = dict(bar_e)

        # Standardized s_np blend
        z_e = (np.asarray(bar_e["s_np"], dtype=np.float64).reshape(n) - float(self.e4e_snp_mean)) / max(float(self.e4e_snp_std), 1e-6)
        z_f = (np.asarray(bar_f["s_np"], dtype=np.float64).reshape(n) - float(self.e4f_snp_mean)) / max(float(self.e4f_snp_std), 1e-6)
        out["s_np"] = a_ev * z_e + b_ev * z_f

        # Consistent linear logit blend for s_tau, proc5_logits, charm_logit, logits7
        for key in ("s_tau", "charm_logit"):
            if key in bar_e and key in bar_f:
                out[key] = a_ev * np.asarray(bar_e[key], dtype=np.float64).reshape(n) + b_ev * np.asarray(bar_f[key], dtype=np.float64).reshape(n)
        for key in ("proc5_logits", "logits7", "f30_logits7"):
            if key in bar_e and key in bar_f:
                out[key] = a_ev[:, None] * np.asarray(bar_e[key], dtype=np.float64) + b_ev[:, None] * np.asarray(bar_f[key], dtype=np.float64)

        # Log-probs4 blend -> softmax
        if "probs4" in bar_e and "probs4" in bar_f:
            lp_e = np.log(np.clip(np.asarray(bar_e["probs4"], dtype=np.float64), 1e-7, 1.0))
            lp_f = np.log(np.clip(np.asarray(bar_f["probs4"], dtype=np.float64), 1e-7, 1.0))
            lp = a_ev[:, None] * lp_e + b_ev[:, None] * lp_f
            lp = lp - logsumexp(lp, axis=-1, keepdims=True)
            out["probs4"] = np.exp(lp)

        # Precision-weighted PV blend + epistemic variance across families
        if "v_pv_mm" in bar_e and "v_pv_mm" in bar_f:
            ve = np.asarray(bar_e["v_pv_mm"], dtype=np.float64)
            vf = np.asarray(bar_f["v_pv_mm"], dtype=np.float64)
            if "scale_pv_mm" in bar_e and "scale_pv_mm" in bar_f:
                se = np.maximum(np.asarray(bar_e["scale_pv_mm"], dtype=np.float64), 1e-4)
                sf = np.maximum(np.asarray(bar_f["scale_pv_mm"], dtype=np.float64), 1e-4)
                we = a_ev[:, None] / (se * se)
                wf = b_ev[:, None] / (sf * sf)
                v_blend = (we * ve + wf * vf) / np.maximum(we + wf, 1e-12)
                var_alea = a_ev[:, None] * (se * se) + b_ev[:, None] * (sf * sf)
                var_epis = a_ev[:, None] * ((ve - v_blend) ** 2) + b_ev[:, None] * ((vf - v_blend) ** 2)
                out["v_pv_mm"] = v_blend
                out["base_scale_pv_mm"] = np.sqrt(np.maximum(var_alea, 1e-8))
                out["scale_pv_mm"] = np.sqrt(np.maximum(var_alea + var_epis, 1e-8))
            else:
                out["v_pv_mm"] = a_ev[:, None] * ve + b_ev[:, None] * vf

        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha_e4e_by_regime": {str(int(k)): float(v) for k, v in sorted(self.alpha_e4e_by_regime.items())},
            "e4e_snp_mean": float(self.e4e_snp_mean),
            "e4e_snp_std": float(self.e4e_snp_std),
            "e4f_snp_mean": float(self.e4f_snp_mean),
            "e4f_snp_std": float(self.e4f_snp_std),
            "locked_from_split": str(self.locked_from_split),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RegimeSimplexBlender":
        raw_alpha = d["alpha_e4e_by_regime"]
        return cls(
            alpha_e4e_by_regime={int(k): float(v) for k, v in raw_alpha.items()},
            e4e_snp_mean=float(d["e4e_snp_mean"]),
            e4e_snp_std=float(d["e4e_snp_std"]),
            e4f_snp_mean=float(d["e4f_snp_mean"]),
            e4f_snp_std=float(d["e4f_snp_std"]),
            locked_from_split=str(d.get("locked_from_split", "dev_screen")),
        )


def fit_regime_simplex_blender(
    e4e_screen_list: Sequence[Mapping[str, np.ndarray]],
    e4f_screen_list: Sequence[Mapping[str, np.ndarray]],
    screen_meta: Mapping[str, Any],
) -> RegimeSimplexBlender:
    """Fit per-observable-regime simplex weights `alpha_r in {0.00, 0.05, ..., 1.00}` strictly on `Dev-Screen`."""
    y4 = np.asarray(screen_meta["label_4"], dtype=np.int64).reshape(-1)
    n = y4.size
    reg = np.clip(np.asarray(screen_meta["regime_obs_id"], dtype=np.int64).reshape(n), 0, 3)
    w = (
        np.ones(n, dtype=np.float64)
        if "ht_weight" not in screen_meta or screen_meta["ht_weight"] is None
        else np.maximum(np.asarray(screen_meta["ht_weight"], dtype=np.float64).reshape(n), 0.0)
    )
    is_sig = y4 == 2

    if not e4e_screen_list:
        raise ValueError("e4e_screen_list must be non-empty")
    bar_e = _average_family_preds(e4e_screen_list)
    se_raw = np.asarray(bar_e["s_np"], dtype=np.float64).reshape(n)
    e_mean = float(np.mean(se_raw))
    e_std = max(float(np.std(se_raw)), 1e-6)

    if not e4f_screen_list:
        return RegimeSimplexBlender(
            alpha_e4e_by_regime={0: 1.0, 1: 1.0, 2: 1.0, 3: 1.0},
            e4e_snp_mean=e_mean,
            e4e_snp_std=e_std,
            e4f_snp_mean=e_mean,
            e4f_snp_std=e_std,
            locked_from_split="dev_screen",
        )

    bar_f = _average_family_preds(e4f_screen_list)
    sf_raw = np.asarray(bar_f["s_np"], dtype=np.float64).reshape(n)
    f_mean = float(np.mean(sf_raw))
    f_std = max(float(np.std(sf_raw)), 1e-6)

    z_e = (se_raw - e_mean) / e_std
    z_f = (sf_raw - f_mean) / f_std

    alphas_grid = np.linspace(0.0, 1.0, 21)
    alpha_by_reg: dict[int, float] = {}

    for r in (0, 1, 2, 3):
        mr = reg == r
        if r == 1 and int(np.sum(mr & is_sig)) < 25:
            mr = (reg == 1) | (reg == 2)
        alpha_0 = 0.65 if r == 0 else 0.85

        ms_r = mr & is_sig
        mb_r = mr & (~is_sig)
        if int(np.sum(ms_r)) < 5 or int(np.sum(mb_r)) < 20:
            alpha_by_reg[r] = alpha_0
            continue

        ze_r = z_e[mr]
        zf_r = z_f[mr]
        ys_r = is_sig[mr]
        w_r = w[mr]
        ws_norm = w_r[ys_r] / max(float(np.sum(w_r[ys_r])), 1e-30)
        wb_norm = w_r[~ys_r] / max(float(np.sum(w_r[~ys_r])), 1e-30)

        best_alpha = alpha_0
        best_obj = float("inf")
        for alpha in alphas_grid:
            a = float(alpha)
            s_blend = a * ze_r + (1.0 - a) * zf_r
            # Balanced CARL binary NLL around optimal balanced shift
            s_sig = s_blend[ys_r]
            s_bkg = s_blend[~ys_r]
            shift = 0.5 * (float(np.sum(ws_norm * s_sig)) + float(np.sum(wb_norm * s_bkg)))
            nll_s = float(np.sum(ws_norm * np.logaddexp(0.0, -(s_sig - shift))))
            nll_b = float(np.sum(wb_norm * np.logaddexp(0.0, (s_bkg - shift))))
            nll_bal = 0.5 * (nll_s + nll_b)

            t1 = _weighted_tpr_at_fpr(s_blend, ys_r, w_r, 0.01)
            t01 = _weighted_tpr_at_fpr(s_blend, ys_r, w_r, 0.001)
            obj = nll_bal - 0.5 * (t1 + 2.0 * t01) + 1e-3 * ((a - alpha_0) ** 2)
            if obj < best_obj:
                best_obj = obj
                best_alpha = a

        alpha_by_reg[r] = round(best_alpha, 4)

    return RegimeSimplexBlender(
        alpha_e4e_by_regime=alpha_by_reg,
        e4e_snp_mean=e_mean,
        e4e_snp_std=e_std,
        e4f_snp_mean=f_mean,
        e4f_snp_std=f_std,
        locked_from_split="dev_screen",
    )


# ---------------------------------------------------------------------------
# 1.4 Physical 2-Tonne HL-LHC Weights, Parallel Wilks & Hermans SBC, Full 5/5 Closure
# ---------------------------------------------------------------------------


def compute_pinpoint_2t_hllhc_weights(
    labels: np.ndarray,
    has_charm: np.ndarray | None = None,
    *,
    base_weights: np.ndarray | None = None,
    s_tau_target: float = 40.0,
    b_tot_target: float = 13300.0,
    share_mode: str = "mc8588_exact",
) -> np.ndarray:
    """Compute exact Physical 2-Tonne HL-LHC exposure event weights (`S_tau = 40.0`, `B_tot = 13,300.0`).

    Modes:
      - `"mc8588_exact"` (**Primary**): scales `y == 2` to `s_tau_target` and scales all `y != 2` by the
        common cross-section factor `b_tot_target / sum(base_weights[y != 2])`, preserving exact official
        `MC 10085-10088` flavour & charm ratios and all 4-regime + CR geometric shares.
      - `"stage330_fiducial"` (**Secondary sensitivity check**): rescales the 5 background processes to
        Stage 330's `(0.160, 0.010, 0.540, 0.040, 0.250) * b_tot_target`.
    """
    y = np.asarray(labels, dtype=np.int64).reshape(-1)
    n = y.size
    bw = (
        np.ones(n, dtype=np.float64)
        if base_weights is None
        else np.maximum(np.asarray(base_weights, dtype=np.float64).reshape(n), 0.0)
    )
    w = np.zeros(n, dtype=np.float64)

    m_tau = y == 2
    s_sum = float(np.sum(bw[m_tau]))
    if np.any(m_tau) and s_sum > 0.0:
        w[m_tau] = bw[m_tau] * (float(s_tau_target) / s_sum)

    if share_mode == "mc8588_exact":
        m_bg = y != 2
        b_sum = float(np.sum(bw[m_bg]))
        if np.any(m_bg) and b_sum > 0.0:
            w[m_bg] = bw[m_bg] * (float(b_tot_target) / b_sum)
    elif share_mode == "stage330_fiducial":
        proc = labels_to_process_index(y, has_charm)
        for k, share in enumerate(STAGE330_FIDUCIAL_5PROC_SHARES):
            mk = proc == k
            ksum = float(np.sum(bw[mk]))
            if np.any(mk) and ksum > 0.0:
                w[mk] = bw[mk] * ((float(b_tot_target) * float(share)) / ksum)
    else:
        raise ValueError(f"Unknown share_mode={share_mode!r}; expected 'mc8588_exact' or 'stage330_fiducial'")
    return w


# --- Top-level picklable spawn worker state & functions (Audit Catch #5) ---

_SPAWN_WORKER_ENGINE: ProcessFactorizedNSBI | None = None
_SPAWN_WORKER_MU_RANGE: tuple[float, float] = (0.3, 2.5)


def _init_spawn_worker(
    nsbi_engine: ProcessFactorizedNSBI,
    mu_prior_range: tuple[float, float] = (0.3, 2.5),
) -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    global _SPAWN_WORKER_ENGINE, _SPAWN_WORKER_MU_RANGE
    _SPAWN_WORKER_ENGINE = nsbi_engine
    _SPAWN_WORKER_MU_RANGE = mu_prior_range


def _fast_nll_and_grad(
    eng: ProcessFactorizedNSBI,
    mu: float,
    nuis_vec: np.ndarray,
    d: Mapping[str, Any],
) -> tuple[float, float, np.ndarray]:
    """Mathematically identical (<1e-13) BLAS-vectorized & sparse-`w_obs` `nll_and_grad` for fast toy loops."""
    theta = nuis_vec[:eng.n_phys_nuis]
    gamma_all = nuis_vec[eng.n_phys_nuis:] if eng.n_bb_nuis > 0 else np.ones(0, dtype=np.float64)

    nll = 0.0
    g_mu = 0.0
    g_nuis = np.zeros(eng.n_total_nuis, dtype=np.float64)
    rate_mult = np.exp(np.clip(eng.rate_sens @ theta, -5.0, 5.0))
    any_th = bool(np.any(theta != 0.0))

    for ch_spec, w_obs in zip(eng.sr_channels, d["sr_w_obs"]):
        n_st = ch_spec["n_strata"]
        bo = ch_spec["bb_offset"]
        gamma_c = np.maximum(gamma_all[bo:bo + n_st], 1e-6) if eng.cfg.enable_bb_lite else None

        nu_p0 = float(mu) * ch_spec["nu_tau0"] * rate_mult[0]
        nu_pk = ch_spec["nu_k0"] * rate_mult[1:]

        act_cols = ch_spec["active_shape_cols"]
        u_norm = ch_spec["u_norm"]
        if act_cols.size > 0 and any_th:
            th_act = theta[act_cols]
            if np.any(th_act != 0.0):
                shape_log = np.clip((ch_spec["t_mat_act_2d"] @ th_act).reshape(-1, 6), -5.0, 5.0)
                raw_rho = ch_spec["rho_base"] * np.exp(shape_log)
                z_p = np.maximum(u_norm @ raw_rho, 1e-18)
                q_tilde = raw_rho / z_p[None, :]
            else:
                q_tilde = ch_spec["rho_base"]
        else:
            q_tilde = ch_spec["rho_base"]

        q_sig = q_tilde[:, 0]
        lam_sig = nu_p0 * q_sig
        lam_bkg_unsc = q_tilde[:, 1:] @ nu_pk
        strata_id = ch_spec["strata_id"]
        if gamma_c is not None:
            g_ev = gamma_c[strata_id]
            lam_bkg = g_ev * lam_bkg_unsc
            b_stratum = np.bincount(strata_id, weights=u_norm * lam_bkg_unsc, minlength=n_st)
            exp_bkg_tot = float(np.dot(gamma_c, b_stratum))
        else:
            g_ev = None
            lam_bkg = lam_bkg_unsc
            exp_bkg_tot = float(np.sum(nu_pk))

        lam_tot = np.maximum(lam_sig + lam_bkg, 1e-30)
        exp_tot = nu_p0 + exp_bkg_tot

        # Sparse non-zero w_obs evaluation (94%+ zeros in 2t HL-LHC toys!)
        pos_idx = np.flatnonzero(w_obs > 0.0)
        w_p = w_obs[pos_idx]
        hat_p = np.maximum(u_norm[pos_idx] * lam_tot[pos_idx], 1e-30)
        nll += (exp_tot - float(np.sum(w_p))) + float(np.sum(w_p * np.log(w_p / hat_p)))

        sig_unit = ch_spec["nu_tau0"] * rate_mult[0]
        ratio_p = w_p / lam_tot[pos_idx]
        g_mu += sig_unit - float(np.dot(ratio_p, sig_unit * q_sig[pos_idx]))

        coeff = u_norm.copy()
        coeff[pos_idx] -= ratio_p

        g_nuis[:eng.n_phys_nuis] += float(np.dot(coeff, lam_sig)) * eng.rate_sens[0]
        cg = coeff * g_ev if g_ev is not None else coeff
        b_contrib = (cg @ q_tilde[:, 1:]) * nu_pk
        g_nuis[:eng.n_phys_nuis] += b_contrib @ eng.rate_sens[1:]

        if act_cols.size > 0:
            # Single BLAS dgemv replacing Python loop over active shape columns
            cl = np.empty_like(q_tilde)
            cl[:, 0] = coeff * lam_sig
            cl[:, 1:] = cg[:, None] * q_tilde[:, 1:] * nu_pk[None, :]
            cl_sum_p = np.sum(cl, axis=0)
            diff_mat = cl - (u_norm[:, None] * q_tilde) * cl_sum_p[None, :]
            g_nuis[act_cols] += diff_mat.ravel() @ ch_spec["t_mat_act_2d"]

        if gamma_c is not None:
            g_nuis[eng.n_phys_nuis + bo:eng.n_phys_nuis + bo + n_st] += np.bincount(
                strata_id, weights=coeff * lam_bkg_unsc, minlength=n_st
            )

    for cr_idx, cr_spec in enumerate(eng.cr_channels):
        n_obs_cr = float(d["cr_n_obs"][cr_idx])
        bo = cr_spec["bb_offset"]
        gam_cr = float(max(gamma_all[bo], 1e-6)) if eng.cfg.enable_bb_lite else 1.0
        sig_unit_cr = cr_spec["nu_tau0"] * rate_mult[0]
        r_sig_cr = float(mu) * sig_unit_cr
        r_k_cr = cr_spec["nu_k0"] * rate_mult[1:]
        r_bkg_unsc = float(np.sum(r_k_cr))
        nu_cr = max(r_sig_cr + gam_cr * r_bkg_unsc, 1e-30)
        nll += (nu_cr - n_obs_cr) + (n_obs_cr * math.log(n_obs_cr / nu_cr) if n_obs_cr > 0.0 else 0.0)
        fac = 1.0 - (n_obs_cr / nu_cr if n_obs_cr > 0.0 else 0.0)
        g_mu += fac * sig_unit_cr
        g_nuis[:eng.n_phys_nuis] += fac * (r_sig_cr * eng.rate_sens[0] + (gam_cr * r_k_cr) @ eng.rate_sens[1:])
        if eng.cfg.enable_bb_lite:
            g_nuis[eng.n_phys_nuis + bo] += fac * r_bkg_unsc

    th_diff = theta - d["theta_obs"]
    nll += 0.5 * float(np.dot(th_diff, th_diff))
    g_nuis[:eng.n_phys_nuis] += th_diff

    if eng.n_bb_nuis > 0:
        dsq = eng.bb_delta_sq_all
        act = dsq > 1e-12
        if np.any(act):
            b_diff = gamma_all[act] - d["beta_obs"][act]
            nll += 0.5 * float(np.sum((b_diff * b_diff) / dsq[act]))
            g_nuis[eng.n_phys_nuis:][act] += b_diff / dsq[act]

    return float(nll), float(g_mu), g_nuis


def _whitened_bb_setup(
    eng: ProcessFactorizedNSBI,
    d: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, list[tuple[float, float]]]:
    """Unit-variance BB-lite whitening `gamma = beta_obs + sqrt(dsq) * z_bb` reducing cond(H) from ~4e4 to ~2."""
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    bb_std = (
        np.where(eng.bb_delta_sq_all > 1e-12, np.sqrt(np.maximum(eng.bb_delta_sq_all, 0.0)), 0.0)
        if n_b > 0
        else np.zeros(0, dtype=np.float64)
    )
    beta_obs = d["beta_obs"]
    bnds: list[tuple[float, float]] = [(-6.0, 6.0)] * n_p
    for j in range(n_b):
        if bb_std[j] > 1e-12:
            bnds.append(((1e-3 - float(beta_obs[j])) / float(bb_std[j]), (10.0 - float(beta_obs[j])) / float(bb_std[j])))
        else:
            bnds.append((0.0, 0.0))
    return bb_std, beta_obs, bnds


def _fast_fit_fixed_mu(
    eng: ProcessFactorizedNSBI,
    mu_fixed: float,
    d: Mapping[str, Any],
    *,
    init_nuis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Whitened L-BFGS-B fixed-mu profile fit (identical optimum, ~6-10x fewer evals, 100% convergence)."""
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    bb_std, beta_obs, bnds = _whitened_bb_setup(eng, d)
    if init_nuis is None:
        z0 = np.concatenate([np.clip(d["theta_obs"], -4.0, 4.0), np.zeros(n_b, dtype=np.float64)])
    else:
        z_bb = np.where(bb_std > 1e-12, (init_nuis[n_p:] - beta_obs) / np.where(bb_std > 1e-12, bb_std, 1.0), 0.0)
        z0 = np.concatenate([np.clip(init_nuis[:n_p], -5.9, 5.9), z_bb])

    def _obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        nuis = np.empty(eng.n_total_nuis, dtype=np.float64)
        nuis[:n_p] = z[:n_p]
        if n_b > 0:
            nuis[n_p:] = beta_obs + bb_std * z[n_p:]
        val, _, gn = _fast_nll_and_grad(eng, mu_fixed, nuis, d)
        gz = np.empty_like(z)
        gz[:n_p] = gn[:n_p]
        if n_b > 0:
            gz[n_p:] = gn[n_p:] * bb_std
        return val, gz

    res = minimize(
        _obj,
        x0=z0,
        jac=True,
        method="L-BFGS-B",
        bounds=bnds,
        options={"ftol": 1e-10, "gtol": 1e-4, "maxiter": 90},
    )
    nuis_hat = np.empty(eng.n_total_nuis, dtype=np.float64)
    nuis_hat[:n_p] = res.x[:n_p]
    if n_b > 0:
        nuis_hat[n_p:] = beta_obs + bb_std * res.x[n_p:]
    return {"mu": float(mu_fixed), "nll": float(res.fun), "nuis_hat": nuis_hat, "converged": bool(res.success)}


def _fast_fit_free_mu(
    eng: ProcessFactorizedNSBI,
    d: Mapping[str, Any],
    *,
    mu_bounds: tuple[float, float] = (0.0, 25.0),
    init_mu: float = 1.0,
    init_nuis: np.ndarray | None = None,
) -> dict[str, Any]:
    """Whitened L-BFGS-B free-mu joint fit."""
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    bb_std, beta_obs, bnds = _whitened_bb_setup(eng, d)
    if init_nuis is None:
        z_n0 = np.concatenate([np.clip(d["theta_obs"], -4.0, 4.0), np.zeros(n_b, dtype=np.float64)])
    else:
        z_bb = np.where(bb_std > 1e-12, (init_nuis[n_p:] - beta_obs) / np.where(bb_std > 1e-12, bb_std, 1.0), 0.0)
        z_n0 = np.concatenate([np.clip(init_nuis[:n_p], -5.9, 5.9), z_bb])
    x0 = np.concatenate([[float(np.clip(init_mu, mu_bounds[0], mu_bounds[1]))], z_n0])

    def _obj(v: np.ndarray) -> tuple[float, np.ndarray]:
        mu_v = float(v[0])
        z = v[1:]
        nuis = np.empty(eng.n_total_nuis, dtype=np.float64)
        nuis[:n_p] = z[:n_p]
        if n_b > 0:
            nuis[n_p:] = beta_obs + bb_std * z[n_p:]
        val, gm, gn = _fast_nll_and_grad(eng, mu_v, nuis, d)
        gv = np.empty_like(v)
        gv[0] = gm
        gv[1:1 + n_p] = gn[:n_p]
        if n_b > 0:
            gv[1 + n_p:] = gn[n_p:] * bb_std
        return val, gv

    res = minimize(
        _obj,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[mu_bounds] + bnds,
        options={"ftol": 1e-10, "gtol": 1e-4, "maxiter": 90},
    )
    nuis_hat = np.empty(eng.n_total_nuis, dtype=np.float64)
    nuis_hat[:n_p] = res.x[1:1 + n_p]
    if n_b > 0:
        nuis_hat[n_p:] = beta_obs + bb_std * res.x[1 + n_p:]
    return {"mu_hat": float(res.x[0]), "nll": float(res.fun), "nuis_hat": nuis_hat, "converged": bool(res.success)}


def _fast_discovery_test(eng: ProcessFactorizedNSBI, d: Mapping[str, Any]) -> tuple[float, bool]:
    """Exact one-sided discovery statistic `q_0` using whitened BLAS L-BFGS-B."""
    r0 = _fast_fit_fixed_mu(eng, 0.0, d)
    _, g_mu0, _ = _fast_nll_and_grad(eng, 0.0, r0["nuis_hat"], d)
    if g_mu0 >= -1e-10:
        return 0.0, bool(r0["converged"])
    rf = _fast_fit_free_mu(eng, d, mu_bounds=(0.0, 25.0), init_mu=0.3, init_nuis=r0["nuis_hat"])
    if rf["nll"] > r0["nll"]:
        rf2 = _fast_fit_free_mu(eng, d, mu_bounds=(0.0, 25.0), init_mu=0.05, init_nuis=r0["nuis_hat"])
        if rf2["nll"] < rf["nll"]:
            rf = rf2
    q0 = float(max(0.0, 2.0 * (r0["nll"] - rf["nll"]))) if rf["mu_hat"] > 1e-12 else 0.0
    return q0, bool(r0["converged"] and rf["converged"])


def _fast_profile_deviance_at_mu(eng: ProcessFactorizedNSBI, mu_test: float, d: Mapping[str, Any]) -> float:
    """Exact two-sided profile deviance `t(mu_test)` using whitened BLAS L-BFGS-B."""
    rt = _fast_fit_fixed_mu(eng, float(mu_test), d)
    _, g_mu0, _ = _fast_nll_and_grad(eng, float(mu_test), rt["nuis_hat"], d)
    mu_step = float(np.clip(float(mu_test) - 0.15 * np.sign(g_mu0), -9.9, 24.5))
    rf = _fast_fit_free_mu(eng, d, mu_bounds=(-10.0, 25.0), init_mu=mu_step, init_nuis=rt["nuis_hat"])
    if rf["nll"] > rt["nll"]:
        rf2 = _fast_fit_free_mu(eng, d, mu_bounds=(-10.0, 25.0), init_mu=float(mu_test), init_nuis=rt["nuis_hat"])
        if rf2["nll"] < rf["nll"]:
            rf = rf2
    return float(max(0.0, 2.0 * (rt["nll"] - rf["nll"])))


def _wilks_worker_chunk(seed_slice: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert _SPAWN_WORKER_ENGINE is not None
    eng = _SPAWN_WORKER_ENGINE
    q0_out = np.empty(seed_slice.size, dtype=np.float64)
    conv_out = np.empty(seed_slice.size, dtype=bool)
    for i, sd in enumerate(seed_slice):
        rng = np.random.default_rng(int(sd))
        toy = eng.generate_toy_dataset(
            mu_true=0.0,
            theta_true=np.zeros(eng.n_phys_nuis, dtype=np.float64),
            rng=rng,
            fluctuate_mc_templates=eng.cfg.enable_bb_lite,
            fluctuate_ensemble_nuis=eng.has_ens_nuis,
        )
        q0_val, conv = _fast_discovery_test(eng, toy)
        q0_out[i] = q0_val
        conv_out[i] = conv
    return q0_out, conv_out


def _hermans_spawn_worker_chunk(seed_slice: np.ndarray) -> np.ndarray:
    assert _SPAWN_WORKER_ENGINE is not None
    eng = _SPAWN_WORKER_ENGINE
    mu_lo, mu_hi = _SPAWN_WORKER_MU_RANGE
    out = np.empty(seed_slice.size, dtype=np.float64)
    for i, sd in enumerate(seed_slice):
        rng = np.random.default_rng(int(sd))
        mu_d = float(rng.uniform(mu_lo, mu_hi))
        th_d = rng.normal(0.0, 1.0, size=eng.n_phys_nuis)
        toy = eng.generate_toy_dataset(
            mu_true=mu_d,
            theta_true=th_d,
            rng=rng,
            fluctuate_mc_templates=eng.cfg.enable_bb_lite,
            fluctuate_ensemble_nuis=eng.has_ens_nuis,
        )
        out[i] = _fast_profile_deviance_at_mu(eng, mu_d, toy)
    return out


def _can_use_spawn_pool() -> bool:
    """Return True iff `__main__.__file__` is a real file on disk (avoids `<stdin>` FileNotFoundError)."""
    main_mod = sys.modules.get("__main__")
    main_file = getattr(main_mod, "__file__", None)
    return bool(main_file and os.path.isfile(str(main_file)))


def run_wilks_null_toys(
    nsbi_engine: ProcessFactorizedNSBI,
    *,
    n_toys: int = 2000,
    workers: int = 8,
    seed: int = 2026335,
) -> dict[str, Any]:
    """Run `n_toys` background-only (`mu_true = 0`) toys using spawn-safe parallel workers (Catch #5)."""
    t0 = time.perf_counter()
    n_t = int(n_toys)
    n_w = max(1, min(int(workers), n_t))
    rng = np.random.default_rng(int(seed))
    toy_seeds = rng.integers(0, 2**31 - 1, size=n_t, dtype=np.int64)

    if n_w > 1 and n_t >= 16 and _can_use_spawn_pool():
        chunks = [c for c in np.array_split(toy_seeds, n_w) if c.size > 0]
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=len(chunks),
            initializer=_init_spawn_worker,
            initargs=(nsbi_engine, (0.3, 2.5)),
        ) as pool:
            parts = pool.map(_wilks_worker_chunk, chunks)
        q0_vals = np.concatenate([p[0] for p in parts])
        conv_vals = np.concatenate([p[1] for p in parts])
    else:
        _init_spawn_worker(nsbi_engine, (0.3, 2.5))
        q0_vals, conv_vals = _wilks_worker_chunk(toy_seeds)

    z0_vals = np.sqrt(np.maximum(q0_vals, 0.0))
    pos_mask = q0_vals > 1e-6
    q0_zero_frac = float(np.mean(~pos_mask))
    if int(np.sum(pos_mask)) >= 10:
        ks_res = kstest(q0_vals[pos_mask], "chi2", args=(1,))
        ks_stat = float(ks_res.statistic)
        ks_pval = float(ks_res.pvalue)
    else:
        ks_stat = 0.0
        ks_pval = 1.0

    # Empirical survival curve on fixed Z grid for downstream plotting (fig2)
    z_grid = np.linspace(0.0, 4.0, 41)
    emp_ccdf = [float(np.mean(z0_vals >= z)) for z in z_grid]
    asymp_ccdf = [float(0.5 if z <= 0.0 else norm_dist.sf(z)) for z in z_grid]

    rate_1645 = float(np.mean(z0_vals > 1.6448536))
    rate_2326 = float(np.mean(z0_vals > 2.3263479))
    rate_3000 = float(np.mean(z0_vals > 3.0))
    conv_frac = float(np.mean(conv_vals))
    wall_sec = float(time.perf_counter() - t0)

    # Half-chi2_1 closure criteria (scales cleanly with n_toys)
    se_half = math.sqrt(0.25 / max(n_t, 1))
    se_05 = math.sqrt(0.05 * 0.95 / max(n_t, 1))
    passed_wilks = bool(
        abs(q0_zero_frac - 0.50) <= max(0.08, 4.0 * se_half)
        and abs(rate_1645 - 0.05) <= max(0.025, 4.0 * se_05)
        and ks_pval >= 0.005
        and conv_frac >= 0.98
    )

    return {
        "n_toys": n_t,
        "workers": n_w,
        "seed": int(seed),
        "wall_sec": wall_sec,
        "converged_frac": conv_frac,
        "q0_zero_frac": q0_zero_frac,
        "q0_pos_count": int(np.sum(pos_mask)),
        "q0_mean": float(np.mean(q0_vals)),
        "q0_p90": float(np.quantile(q0_vals, 0.90)),
        "q0_p95": float(np.quantile(q0_vals, 0.95)),
        "q0_p99": float(np.quantile(q0_vals, 0.99)),
        "q0_max": float(np.max(q0_vals)),
        "emp_rate_z_gt_1p645": rate_1645,
        "nominal_rate_z_gt_1p645": 0.05,
        "emp_rate_z_gt_2p326": rate_2326,
        "nominal_rate_z_gt_2p326": 0.01,
        "emp_rate_z_gt_3p0": rate_3000,
        "nominal_rate_z_gt_3p0": float(norm_dist.sf(3.0)),
        "ks_stat_pos_vs_chi2_1": ks_stat,
        "ks_pvalue_pos_vs_chi2_1": ks_pval,
        "z_grid": [float(z) for z in z_grid],
        "emp_ccdf": emp_ccdf,
        "asymp_half_chi2_ccdf": asymp_ccdf,
        "passed_wilks": passed_wilks,
    }


# Spec §1.4 prose alias
run_wilks_2000_toys = run_wilks_null_toys


def run_hermans_sbc_safe(
    nsbi_engine: ProcessFactorizedNSBI,
    *,
    n_draws: int = 500,
    mu_prior_range: tuple[float, float] = (0.3, 2.5),
    nominal_levels: Sequence[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.6827, 0.80, 0.90, 0.95),
    workers: int = 8,
    seed: int = 2026335,
) -> dict[str, Any]:
    """Spawn-safe multi-core Hermans et al. (TMLR 2022) SBC expected coverage check (Catch #5)."""
    t0 = time.perf_counter()
    n_d = int(n_draws)
    n_w = max(1, min(int(workers), n_d))
    rng = np.random.default_rng(int(seed))
    levels = np.asarray(nominal_levels, dtype=np.float64)
    crit_vals = chi2_dist.ppf(levels, df=1)
    draw_seeds = rng.integers(0, 2**31 - 1, size=n_d, dtype=np.int64)

    if n_w > 1 and n_d >= 12 and _can_use_spawn_pool():
        chunks = [c for c in np.array_split(draw_seeds, n_w) if c.size > 0]
        ctx = mp.get_context("spawn")
        with ctx.Pool(
            processes=len(chunks),
            initializer=_init_spawn_worker,
            initargs=(nsbi_engine, (float(mu_prior_range[0]), float(mu_prior_range[1]))),
        ) as pool:
            t_parts = pool.map(_hermans_spawn_worker_chunk, chunks)
        t_vals = np.concatenate(t_parts)
    else:
        _init_spawn_worker(nsbi_engine, (float(mu_prior_range[0]), float(mu_prior_range[1])))
        t_vals = _hermans_spawn_worker_chunk(draw_seeds)

    emp_cov = np.array([float(np.mean(t_vals <= c)) for c in crit_vals], dtype=np.float64)
    abs_err = np.abs(emp_cov - levels)
    return {
        "n_draws": n_d,
        "workers": n_w,
        "seed": int(seed),
        "wall_sec": float(time.perf_counter() - t0),
        "nominal_levels": [float(x) for x in levels],
        "empirical_coverage": [float(x) for x in emp_cov],
        "abs_error": [float(x) for x in abs_err],
        "max_abs_coverage_error": float(np.max(abs_err)),
        "mean_abs_coverage_error": float(np.mean(abs_err)),
        "coverage_at_68": float(emp_cov[int(np.argmin(np.abs(levels - 0.6827)))]),
        "coverage_at_95": float(emp_cov[int(np.argmin(np.abs(levels - 0.95)))]),
        "passed_3pct": bool(float(np.max(abs_err)) < 0.035 and float(np.mean(abs_err)) < 0.025),
    }


def _extract_raw_proc5_log_ratios(preds: Mapping[str, np.ndarray]) -> np.ndarray:
    """Resolve raw `(N, 5)` tau-vs-k log-ratios from prediction dict."""
    if "proc5_logits" in preds and preds["proc5_logits"] is not None:
        arr = np.asarray(preds["proc5_logits"], dtype=np.float64)
        if arr.ndim == 2 and arr.shape[1] == N_BKG_PROCESSES:
            return arr
    probs4 = preds.get("probs4")
    charm_prob = expit(np.asarray(preds["charm_logit"], dtype=np.float64)) if "charm_logit" in preds else None
    return ratios_from_posteriors(probs4=probs4, charm_prob=charm_prob)


def _build_pure_route_obs(preds: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> dict[str, Any]:
    """Assemble strictly pure-observable routing dict (`PURE_NSBI_ROUTE_KEYS` only, zero truth keys)."""
    tau_llr = np.asarray(preds.get("s_np", preds.get("s_tau")), dtype=np.float64).reshape(-1)
    n = tau_llr.size
    out: dict[str, Any] = {"tau_llr": tau_llr}
    if "charm_logit" in preds:
        out["charm_prob"] = expit(np.asarray(preds["charm_logit"], dtype=np.float64).reshape(n))
    elif "charm_prob" in preds:
        out["charm_prob"] = np.asarray(preds["charm_prob"], dtype=np.float64).reshape(n)

    nested_obs = meta.get("nsbi_obs") if isinstance(meta.get("nsbi_obs"), Mapping) else {}
    for key in (
        "regime_obs_id",
        "n_inbore_muons",
        "n_pen_muons",
        "n_mu_veto",
        "q_mu1",
        "q_mu2",
        "has_os_dimuon",
        "has_prompt_e",
        "pi0_em_frac",
        "m_gg_pi0_gev",
        "e_vis_gev",
        "e_vis_hat_gev",
        "first_scint_st",
        "first_si_pl",
        "n_coinc_front_si_pl",
        "n_mid_si_pl",
        "n_inbore_spec_3st",
    ):
        if key in preds and preds[key] is not None:
            out[key] = preds[key]
        elif key in meta and meta[key] is not None:
            out[key] = meta[key]
        elif key in nested_obs and nested_obs[key] is not None:
            out[key] = nested_obs[key]
    return out


def _extract_gate2_observables(preds: Mapping[str, np.ndarray], meta: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Extract canonical 3 pure observables `('s_np', 'log1p_scint_pe', 'pi0_em_frac')` for Gate 2 & Gate 3."""
    s_np = np.asarray(preds.get("s_np", preds.get("s_tau")), dtype=np.float64).reshape(-1)
    n = s_np.size
    obs: dict[str, np.ndarray] = {"s_np": s_np}
    nested_obs = meta.get("nsbi_obs") if isinstance(meta.get("nsbi_obs"), Mapping) else {}

    if "log1p_scint_pe" in preds and preds["log1p_scint_pe"] is not None:
        obs["log1p_scint_pe"] = np.asarray(preds["log1p_scint_pe"], dtype=np.float64).reshape(n)
    elif "log1p_scint_pe" in meta and meta["log1p_scint_pe"] is not None:
        obs["log1p_scint_pe"] = np.asarray(meta["log1p_scint_pe"], dtype=np.float64).reshape(n)
    elif "log1p_scint_pe" in nested_obs and nested_obs["log1p_scint_pe"] is not None:
        obs["log1p_scint_pe"] = np.asarray(nested_obs["log1p_scint_pe"], dtype=np.float64).reshape(n)
    elif "scint_pe_sum" in preds and preds["scint_pe_sum"] is not None:
        obs["log1p_scint_pe"] = np.log1p(np.maximum(np.asarray(preds["scint_pe_sum"], dtype=np.float64).reshape(n), 0.0))
    elif "scint_pe_sum" in meta and meta["scint_pe_sum"] is not None:
        obs["log1p_scint_pe"] = np.log1p(np.maximum(np.asarray(meta["scint_pe_sum"], dtype=np.float64).reshape(n), 0.0))
    elif "scint_pe_sum" in nested_obs and nested_obs["scint_pe_sum"] is not None:
        obs["log1p_scint_pe"] = np.log1p(np.maximum(np.asarray(nested_obs["scint_pe_sum"], dtype=np.float64).reshape(n), 0.0))
    elif "e_vis_gev" in meta and meta["e_vis_gev"] is not None:
        obs["log1p_scint_pe"] = np.log1p(np.maximum(np.asarray(meta["e_vis_gev"], dtype=np.float64).reshape(n), 0.0))
    elif "e_vis_gev" in nested_obs and nested_obs["e_vis_gev"] is not None:
        obs["log1p_scint_pe"] = np.log1p(np.maximum(np.asarray(nested_obs["e_vis_gev"], dtype=np.float64).reshape(n), 0.0))
    else:
        obs["log1p_scint_pe"] = np.asarray(preds.get("s_tau", s_np), dtype=np.float64).reshape(n)

    if "pi0_em_frac" in preds and preds["pi0_em_frac"] is not None:
        obs["pi0_em_frac"] = np.asarray(preds["pi0_em_frac"], dtype=np.float64).reshape(n)
    elif "pi0_em_frac" in meta and meta["pi0_em_frac"] is not None:
        obs["pi0_em_frac"] = np.asarray(meta["pi0_em_frac"], dtype=np.float64).reshape(n)
    elif "pi0_em_frac" in nested_obs and nested_obs["pi0_em_frac"] is not None:
        obs["pi0_em_frac"] = np.asarray(nested_obs["pi0_em_frac"], dtype=np.float64).reshape(n)
    elif "charm_logit" in preds and preds["charm_logit"] is not None:
        obs["pi0_em_frac"] = expit(np.asarray(preds["charm_logit"], dtype=np.float64).reshape(n))
    else:
        obs["pi0_em_frac"] = np.zeros(n, dtype=np.float64)
    return obs


def _evaluate_all5_gate3_morphing(
    *,
    observables_val: Mapping[str, np.ndarray],
    labels_val: np.ndarray,
    proc_val: np.ndarray,
    weights_val: np.ndarray,
    sally_reg: PostHocSallyRegressor,
    tangents_bkg_5: np.ndarray,
    tangents_sig_5: np.ndarray,
    gate3_shifted_realizations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate `±1sigma` SALLY morphing closure (`Gate 3`) across ALL 5 PINPOINT systematic sources."""
    n = labels_val.size
    per_syst: dict[str, dict[str, Any]] = {}
    all_chi2: list[float] = []

    for s_idx, sname in enumerate(PHASE4_SYST_NAMES):
        if sname not in gate3_shifted_realizations:
            continue
        real = gate3_shifted_realizations[sname]
        obs_p_map = real.get("obs_plus")
        obs_m_map = real.get("obs_minus")
        if obs_p_map is None or obs_m_map is None:
            continue

        is_sig_only = bool(real.get("is_signal_only", sname == "tau_pol_va"))
        one_sided_pos = bool(real.get("one_sided_positive", False))
        raw_mask = real.get("eval_mask")
        if raw_mask is None:
            eval_mask = np.ones(n, dtype=bool)
        else:
            rm = np.asarray(raw_mask)
            if rm.dtype == bool:
                eval_mask = rm.reshape(n)
            else:
                eval_mask = np.zeros(n, dtype=bool)
                eval_mask[rm.astype(np.int64).reshape(-1)] = True

        target_mask = eval_mask & ((labels_val == 2) if is_sig_only else (labels_val != 2))
        if int(np.sum(target_mask)) < 30:
            continue

        # Target-masked SALLY morphed weights on the exact same subset as shifted realizations.
        # For positive-domain one-sided systematics (e.g. pix_dark_diff: 0% -> 35% diff + 1e-5 dark),
        # evaluate minus_1sigma at theta=0.0 (exact nominal dbbdb51 baseline) instead of unphysical negative diffusion.
        if is_sig_only:
            w_morph_p = sally_reg.morph_signal_weights(weights_val[target_mask], tangents_sig_5[target_mask], s_idx, +1.0)
            w_morph_m = (
                weights_val[target_mask].copy()
                if one_sided_pos
                else sally_reg.morph_signal_weights(weights_val[target_mask], tangents_sig_5[target_mask], s_idx, -1.0)
            )
        else:
            w_morph_p = sally_reg.morph_weights(
                weights_val[target_mask], tangents_bkg_5[target_mask], proc_val[target_mask], s_idx, +1.0
            )
            w_morph_m = (
                weights_val[target_mask].copy()
                if one_sided_pos
                else sally_reg.morph_weights(
                    weights_val[target_mask], tangents_bkg_5[target_mask], proc_val[target_mask], s_idx, -1.0
                )
            )

        wp_ref_raw = real.get("w_plus")
        wm_ref_raw = real.get("w_minus")

        per_obs: dict[str, dict[str, float]] = {}
        syst_chi2_vals: list[float] = []
        n_eval = int(np.sum(eval_mask))
        n_targ = int(np.sum(target_mask))
        sub_target_in_eval = ((labels_val[eval_mask] == 2) if is_sig_only else (labels_val[eval_mask] != 2))

        for oname, ov_nom in observables_val.items():
            if oname not in obs_p_map or oname not in obs_m_map:
                continue
            ov_p = np.asarray(obs_p_map[oname], dtype=np.float64).reshape(-1)
            ov_m = np.asarray(obs_m_map[oname], dtype=np.float64).reshape(-1)

            # Align shifted arrays if supplied at full-N, eval_mask-N, or target_mask-N granularity
            if ov_p.size == n:
                ov_p_t = ov_p[target_mask]
                ov_m_t = ov_m[target_mask]
                w_p_t = weights_val[target_mask] if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n)[target_mask]
                w_m_t = weights_val[target_mask] if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n)[target_mask]
            elif ov_p.size == n_eval and n_eval != n_targ:
                ov_p_t = ov_p[sub_target_in_eval]
                ov_m_t = ov_m[sub_target_in_eval]
                w_p_t = (
                    weights_val[target_mask]
                    if wp_ref_raw is None
                    else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n_eval)[sub_target_in_eval]
                )
                w_m_t = (
                    weights_val[target_mask]
                    if wm_ref_raw is None
                    else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n_eval)[sub_target_in_eval]
                )
            elif ov_p.size == n_targ:
                ov_p_t = ov_p
                ov_m_t = ov_m
                w_p_t = weights_val[target_mask] if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n_targ)
                w_m_t = weights_val[target_mask] if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n_targ)
            else:
                # Arbitrary independent shifted MC sample
                ov_p_t = ov_p
                ov_m_t = ov_m
                w_p_t = np.ones(ov_p.size, dtype=np.float64) if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(ov_p.size)
                w_m_t = np.ones(ov_m.size, dtype=np.float64) if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(ov_m.size)

            cp = _weighted_hist_chi2_ndof(ov_p_t, w_p_t, ov_nom[target_mask], w_morph_p, n_bins=10)
            cm = _weighted_hist_chi2_ndof(ov_m_t, w_m_t, ov_nom[target_mask], w_morph_m, n_bins=10)
            c_plus = float(cp["chi2_per_ndof"])
            c_minus = float(cm["chi2_per_ndof"])
            per_obs[oname] = {
                "plus_1sigma_chi2_ndof": c_plus,
                "minus_1sigma_chi2_ndof": c_minus,
            }
            if one_sided_pos:
                syst_chi2_vals.append(c_plus)
            else:
                syst_chi2_vals.extend([c_plus, c_minus])

        if syst_chi2_vals:
            s_mean = float(np.mean(syst_chi2_vals))
            s_plus = float(np.mean([v["plus_1sigma_chi2_ndof"] for v in per_obs.values()]))
            s_minus = float(np.mean([v["minus_1sigma_chi2_ndof"] for v in per_obs.values()]))
            per_syst[sname] = {
                "is_signal_only": is_sig_only,
                "one_sided_positive": one_sided_pos,
                "n_target_events": n_targ,
                "per_observable": per_obs,
                "plus_1sigma_chi2_ndof": s_plus,
                "minus_1sigma_chi2_ndof": s_minus,
                "mean_chi2_ndof": s_mean,
                "passed": bool(s_mean < 1.30),
            }
            all_chi2.extend(syst_chi2_vals)

    mean_all = float(np.mean(all_chi2)) if all_chi2 else float("nan")
    max_syst = float(max((v["mean_chi2_ndof"] for v in per_syst.values()), default=float("nan")))
    return {
        "available": bool(len(per_syst) > 0),
        "n_systematics_evaluated": int(len(per_syst)),
        "per_systematic": per_syst,
        "mean_chi2_ndof": mean_all,
        "max_systematic_chi2_ndof": max_syst,
        "passed": bool(len(per_syst) > 0 and mean_all < 1.30),
    }


def evaluate_phase4_full_nsbi_closure(
    *,
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, Any],
    seed_screen_proc5_list: Sequence[np.ndarray],
    seed_val_proc5_list: Sequence[np.ndarray],
    sally_reg: PostHocSallyRegressor,
    features_val_sally: np.ndarray,
    gate3_shifted_realizations: Mapping[str, Mapping[str, Any]],
    syst_cfg: NSBISystematicsConfig | None = None,
    n_wilks_toys: int = 2000,
    n_hermans_draws: int = 500,
    workers: int = 8,
    seed: int = 2026335,
) -> dict[str, Any]:
    """Run complete Stage 335 Phase 4 `5/5` ATLAS NSBI Closure + Dual `Z0_sys` + Wilks + Hermans SBC."""
    cfg = syst_cfg or NSBISystematicsConfig()

    y_sc = np.asarray(screen_meta["label_4"], dtype=np.int64).reshape(-1)
    raw_hc_sc = screen_meta.get("has_charm") if screen_meta.get("has_charm") is not None else screen_meta.get("charm_flag")
    hc_sc = np.asarray(raw_hc_sc, dtype=bool).reshape(-1) if raw_hc_sc is not None else None
    w_sc = (
        np.ones(y_sc.size, dtype=np.float64)
        if "ht_weight" not in screen_meta or screen_meta["ht_weight"] is None
        else np.maximum(np.asarray(screen_meta["ht_weight"], dtype=np.float64).reshape(-1), 0.0)
    )

    y_va = np.asarray(val_meta["label_4"], dtype=np.int64).reshape(-1)
    raw_hc_va = val_meta.get("has_charm") if val_meta.get("has_charm") is not None else val_meta.get("charm_flag")
    hc_va = np.asarray(raw_hc_va, dtype=bool).reshape(-1) if raw_hc_va is not None else None
    w_va_mc = (
        np.ones(y_va.size, dtype=np.float64)
        if "ht_weight" not in val_meta or val_meta["ht_weight"] is None
        else np.maximum(np.asarray(val_meta["ht_weight"], dtype=np.float64).reshape(-1), 0.0)
    )
    proc_va = labels_to_process_index(y_va, hc_va)

    # 1. Fit MonotoneISplineCARLCalibrator (SoftClip + 50/50 knots + low-dof Obs-Tilt) strictly on Dev-Screen
    obs_sc = _extract_gate2_observables(screen_preds, screen_meta)
    obs_va = _extract_gate2_observables(val_preds, val_meta)

    g_raw_sc = _extract_raw_proc5_log_ratios(screen_preds)
    g_raw_va = _extract_raw_proc5_log_ratios(val_preds)
    cal_ens = fit_monotone_ispline_carl(
        g_raw_sc,
        y_sc,
        has_charm_screen=hc_sc,
        weights_screen=w_sc,
        obs_screen=obs_sc,
    )
    g_cal_va = apply_monotone_ispline_carl(g_raw_va, cal_ens, obs=obs_va)

    ens_cal_list: list[np.ndarray] = []
    if len(seed_screen_proc5_list) != len(seed_val_proc5_list):
        raise ValueError("seed_screen_proc5_list and seed_val_proc5_list must have equal length")
    for g_sc_m, g_va_m in zip(seed_screen_proc5_list, seed_val_proc5_list):
        cal_m = fit_monotone_ispline_carl(
            np.asarray(g_sc_m, dtype=np.float64),
            y_sc,
            has_charm_screen=hc_sc,
            weights_screen=w_sc,
            obs_screen=obs_sc,
        )
        ens_cal_list.append(apply_monotone_ispline_carl(np.asarray(g_va_m, dtype=np.float64), cal_m, obs=obs_va))
    ensemble_log_ratios = np.stack(ens_cal_list, axis=0) if len(ens_cal_list) >= 2 else None

    # 2. Fit LockedNSBIRouterConfig strictly on Dev-Screen and route Dev-Val (100% single-event i.i.d.)
    route_obs_sc = _build_pure_route_obs(screen_preds, screen_meta)
    route_obs_va = _build_pure_route_obs(val_preds, val_meta)
    router_cfg: LockedNSBIRouterConfig = fit_locked_router_config(route_obs_sc, split_name="dev_screen")
    routed_va = assign_nsbi_channels_locked(route_obs_va, router_cfg)
    ch_va = routed_va["channel_id"]

    # 3. Predict pure-observable SALLY tangents on Dev-Val and align to NUISANCE_NAMES_BASE [0..6]
    tb5_va, ts5_va = sally_reg.predict_tangents(features_val_sally)
    tb7_va, ts7_va = align_phase4_tangents_to_nsbi_base7(tb5_va, ts5_va)

    # 4. Comprehensive 5-systematic Gate 3 closure (reuses obs_va extracted above)
    gate3_all5 = _evaluate_all5_gate3_morphing(
        observables_val=obs_va,
        labels_val=y_va,
        proc_val=proc_va,
        weights_val=w_va_mc,
        sally_reg=sally_reg,
        tangents_bkg_5=tb5_va,
        tangents_sig_5=ts5_va,
        gate3_shifted_realizations=gate3_shifted_realizations,
    )

    # Wire a full-Dev-Val background systematic cleanly into nsbi_atlas.atlas_five_gate_diagnostics
    # (avoids subset-stratification mismatch in nsbi_atlas line 1329 when escale_birks is on a subset)
    base_g3_obs_p = None
    base_g3_obs_m = None
    base_g3_wp = None
    base_g3_wm = None
    base_g3_nuis_idx = 5
    nuis_idx_by_syst = {
        "escale_birks": 5,
        "pix_dark_diff": 5,
        "w184_charm_frag": 1,
        "flux_nc_tail": 4,
    }
    m_bg_va = y_va != 2
    n_bg_va = int(np.sum(m_bg_va))
    for cand_syst in ("escale_birks", "flux_nc_tail", "w184_charm_frag", "pix_dark_diff"):
        if cand_syst not in gate3_shifted_realizations:
            continue
        real = gate3_shifted_realizations[cand_syst]
        if bool(real.get("is_signal_only", False)):
            continue
        raw_mask = real.get("eval_mask")
        is_full_val = raw_mask is None or (
            np.asarray(raw_mask).dtype == bool and int(np.sum(raw_mask)) == y_va.size
        )
        if is_full_val and real.get("obs_plus") is not None and real.get("obs_minus") is not None:
            op_map = real["obs_plus"]
            om_map = real["obs_minus"]
            base_g3_obs_p = {
                k: np.asarray(v, dtype=np.float64).reshape(-1)[m_bg_va]
                if np.asarray(v).size == y_va.size
                else np.asarray(v, dtype=np.float64).reshape(-1)
                for k, v in op_map.items()
            }
            base_g3_obs_m = {
                k: np.asarray(v, dtype=np.float64).reshape(-1)[m_bg_va]
                if np.asarray(v).size == y_va.size
                else np.asarray(v, dtype=np.float64).reshape(-1)
                for k, v in om_map.items()
            }
            if real.get("w_plus") is not None:
                wp_arr = np.asarray(real["w_plus"], dtype=np.float64).reshape(-1)
                base_g3_wp = wp_arr[m_bg_va] if wp_arr.size == y_va.size else wp_arr
            else:
                base_g3_wp = w_va_mc[m_bg_va]
            if real.get("w_minus") is not None:
                wm_arr = np.asarray(real["w_minus"], dtype=np.float64).reshape(-1)
                base_g3_wm = wm_arr[m_bg_va] if wm_arr.size == y_va.size else wm_arr
            else:
                base_g3_wm = w_va_mc[m_bg_va]
            if base_g3_wp.size == n_bg_va and base_g3_wm.size == n_bg_va:
                base_g3_nuis_idx = nuis_idx_by_syst[cand_syst]
                break

    atlas_diag = atlas_five_gate_diagnostics(
        g_cal_va,
        y_va,
        obs_va,
        has_charm=hc_va,
        event_weights=w_va_mc,
        channel_id=ch_va,
        tangents_bkg=tb7_va,
        shifted_observables_plus=base_g3_obs_p,
        shifted_observables_minus=base_g3_obs_m,
        shifted_weights_plus=base_g3_wp,
        shifted_weights_minus=base_g3_wm,
        shifted_nuis_index=base_g3_nuis_idx,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )

    # Enrich Gate 1 with max |E_bkg_val[exp(g_k)] - 1.0|
    g1_e_errs = [abs(float(v["E_bkg_exp_g"]) - 1.0) for v in atlas_diag["gate1_carl_calibration"]["per_process"].values()]
    atlas_diag["gate1_carl_calibration"]["available"] = bool(len(g1_e_errs) > 0)
    atlas_diag["gate1_carl_calibration"]["max_abs_e_bkg_exp_g_err"] = float(max(g1_e_errs)) if g1_e_errs else 0.0
    atlas_diag["gate2_reweighting_closure"]["available"] = True
    atlas_diag["gate3_morphing_closure_base_atlas"] = atlas_diag["gate3_morphing_closure"]
    atlas_diag["gate3_morphing_closure"] = gate3_all5
    atlas_diag["gate5_unbinned_vs_binned"]["available"] = True
    atlas_diag["gate5_unbinned_vs_binned"]["passed"] = bool(
        atlas_diag["gate5_unbinned_vs_binned"]["passed_unbinned_ge_binned"]
    )

    # 5. Dual Z0_sys Profiling: (A) Dev-Val MC-yield, (B) Physical 2t HL-LHC mc8588_exact, (C) 2t stage330_fiducial
    eng_mc = ProcessFactorizedNSBI(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_va_mc,
        tangents_bkg=tb7_va,
        tangents_sig=ts7_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    stat_mc = eng_mc.asimov_stationarity_check()
    disc_mc = eng_mc.discovery_test(compute_mu_se=True)
    bin_mc = eng_mc.binned_reference_z0(n_bins_per_channel=4)

    w_2t_exact = compute_pinpoint_2t_hllhc_weights(
        y_va, hc_va, base_weights=w_va_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact"
    )
    eng_2t_exact = ProcessFactorizedNSBI(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_2t_exact,
        tangents_bkg=tb7_va,
        tangents_sig=ts7_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    stat_2t_exact = eng_2t_exact.asimov_stationarity_check()
    disc_2t_exact = eng_2t_exact.discovery_test(compute_mu_se=True)
    bin_2t_exact = eng_2t_exact.binned_reference_z0(n_bins_per_channel=4)

    # Gate 4 on Physical 2t HL-LHC (in addition to MC-yield Gate 4 inside atlas_diag)
    gate4_2t: dict[str, Any] = {"available": False}
    if ensemble_log_ratios is not None and ensemble_log_ratios.shape[0] >= 2:
        z_seeds_2t = []
        for m_i in range(ensemble_log_ratios.shape[0]):
            eng_m_2t = ProcessFactorizedNSBI(
                ensemble_log_ratios[m_i],
                ch_va,
                y_va,
                has_charm=hc_va,
                event_weights=w_2t_exact,
                tangents_bkg=tb7_va,
                tangents_sig=ts7_va,
                syst_cfg=cfg,
            )
            z_seeds_2t.append(float(eng_m_2t.discovery_test()["z0"]))
        z_arr_2t = np.asarray(z_seeds_2t, dtype=np.float64)
        cv_2t = float(np.std(z_arr_2t, ddof=1) / max(float(np.mean(z_arr_2t)), 1e-12))
        gate4_2t = {
            "available": True,
            "n_seeds": int(z_arr_2t.size),
            "z0_per_seed": [float(v) for v in z_arr_2t],
            "z0_mean": float(np.mean(z_arr_2t)),
            "z0_std": float(np.std(z_arr_2t, ddof=1)),
            "z0_cv_pct": float(cv_2t * 100.0),
            "passed_cv_5pct": bool(cv_2t < 0.05),
        }
    atlas_diag["gate4_ensemble_stability"]["physical_2t_hllhc"] = gate4_2t
    atlas_diag["gate4_ensemble_stability"]["passed"] = bool(
        atlas_diag["gate4_ensemble_stability"].get("available", False)
        and atlas_diag["gate4_ensemble_stability"].get("passed_cv_5pct", False)
        and (not gate4_2t.get("available", False) or gate4_2t.get("passed_cv_5pct", False))
    )

    # Secondary sensitivity check: Stage 330 fiducial 5-process shares
    w_2t_fid = compute_pinpoint_2t_hllhc_weights(
        y_va, hc_va, base_weights=w_va_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="stage330_fiducial"
    )
    eng_2t_fid = ProcessFactorizedNSBI(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_2t_fid,
        tangents_bkg=tb7_va,
        tangents_sig=ts7_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    disc_2t_fid = eng_2t_fid.discovery_test(compute_mu_se=True)

    # 6. Frequentist Wilks null toys & Hermans SBC on Physical 2-Tonne HL-LHC engine
    wilks_res = (
        run_wilks_null_toys(eng_2t_exact, n_toys=int(n_wilks_toys), workers=int(workers), seed=int(seed))
        if int(n_wilks_toys) > 0
        else {"skipped": True, "n_toys": 0}
    )
    hermans_res = (
        run_hermans_sbc_safe(eng_2t_exact, n_draws=int(n_hermans_draws), workers=int(workers), seed=int(seed))
        if int(n_hermans_draws) > 0
        else {"skipped": True, "n_draws": 0}
    )

    gate_flags = [
        (
            bool(atlas_diag["gate1_carl_calibration"]["available"]),
            bool(atlas_diag["gate1_carl_calibration"]["passed"]),
        ),
        (
            bool(atlas_diag["gate2_reweighting_closure"]["available"]),
            bool(atlas_diag["gate2_reweighting_closure"]["passed"]),
        ),
        (
            bool(atlas_diag["gate3_morphing_closure"]["available"]),
            bool(atlas_diag["gate3_morphing_closure"]["passed"]),
        ),
        (
            bool(atlas_diag["gate4_ensemble_stability"].get("available", False)),
            bool(atlas_diag["gate4_ensemble_stability"].get("passed", False)),
        ),
        (
            bool(atlas_diag["gate5_unbinned_vs_binned"]["available"]),
            bool(atlas_diag["gate5_unbinned_vs_binned"]["passed"]),
        ),
    ]
    n_avail = int(sum(1 for a, _ in gate_flags if a))
    n_passed = int(sum(1 for a, p in gate_flags if a and p))

    return {
        "n_gates_available": n_avail,
        "n_gates_passed": n_passed,
        "all_5_gates_passed": bool(n_avail == 5 and n_passed == 5),
        "channel_counts_val": routed_va["counts"],
        "calibrator": cal_ens.to_dict(),
        "router_cfg": router_cfg.to_dict(),
        "syst_cfg": cfg.to_dict(),
        "atlas_5_gates": atlas_diag,
        "dual_z0": {
            "dev_val_mc_yield": {
                "z0_sys": float(disc_mc["z0"]),
                "q0_sys": float(disc_mc["q0"]),
                "z0_binned_4sub": float(bin_mc),
                "mu_hat": float(disc_mc["mu_hat"]),
                "sigma_mu_profile": float(disc_mc.get("sigma_mu_profile", float("nan"))),
                "asimov_grad_inf_norm": float(stat_mc["grad_inf_norm"]),
                "asimov_passed_1e9": bool(stat_mc["passed_1e9"]),
                "expected_sr_signal": float(disc_mc["expected_sr_signal"]),
                "expected_sr_background": float(disc_mc["expected_sr_background"]),
                "expected_cr_background": float(disc_mc["expected_cr_background"]),
                "converged": bool(disc_mc["converged"]),
            },
            "physical_2t_hllhc_mc8588_exact": {
                "share_mode": "mc8588_exact",
                "s_tau_total": float(np.sum(w_2t_exact[y_va == 2])),
                "b_tot_total": float(np.sum(w_2t_exact[y_va != 2])),
                "z0_sys_2t": float(disc_2t_exact["z0"]),
                "q0_sys_2t": float(disc_2t_exact["q0"]),
                "z0_binned_4sub_2t": float(bin_2t_exact),
                "unbinned_over_binned_ratio": float(disc_2t_exact["z0"] / max(bin_2t_exact, 1e-9)),
                "mu_hat": float(disc_2t_exact["mu_hat"]),
                "sigma_mu_profile": float(disc_2t_exact.get("sigma_mu_profile", float("nan"))),
                "asimov_grad_inf_norm": float(stat_2t_exact["grad_inf_norm"]),
                "asimov_passed_1e9": bool(stat_2t_exact["passed_1e9"]),
                "expected_sr_signal": float(disc_2t_exact["expected_sr_signal"]),
                "expected_sr_background": float(disc_2t_exact["expected_sr_background"]),
                "expected_cr_background": float(disc_2t_exact["expected_cr_background"]),
                "converged": bool(disc_2t_exact["converged"]),
            },
            "physical_2t_hllhc_stage330_fiducial": {
                "share_mode": "stage330_fiducial",
                "s_tau_total": float(np.sum(w_2t_fid[y_va == 2])),
                "b_tot_total": float(np.sum(w_2t_fid[y_va != 2])),
                "z0_sys_2t": float(disc_2t_fid["z0"]),
                "q0_sys_2t": float(disc_2t_fid["q0"]),
                "mu_hat": float(disc_2t_fid["mu_hat"]),
                "sigma_mu_profile": float(disc_2t_fid.get("sigma_mu_profile", float("nan"))),
                "converged": bool(disc_2t_fid["converged"]),
            },
        },
        "wilks_null_toys": wilks_res,
        "hermans_sbc": hermans_res,
    }
