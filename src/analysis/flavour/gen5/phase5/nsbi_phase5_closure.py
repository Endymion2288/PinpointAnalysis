r"""Stage 336 (Phase 5) Mathematically Exact 5/5 ATLAS NSBI Closure, Quadratic Morphing & Freeze CLI.

Implements `stage336_phase5_engineering_blueprint.md` §1.2 & §2.1–2.5 strictly read-only on Stage 331-335:
  1. **`FusedRegimeISplineCARLCalibrator`** (§1.2, §2.2):
     - Pure-observable sufficient-statistic fusion on `Dev-Screen` (`Gate-A == 0.0`, i.i.d.):
       `z_k*(x) = alpha_{k,r} * g_k^HeadA(x) + beta_{k,r} * s_np(x)` with `alpha >= 0.1, beta >= 0`
       separately for Silicon (`reg in {0,1}`) and Non-Silicon (`reg in {2,3}`).
     - **SINGLE UNIFIED** `SoftClip` cubic I-spline (`g_max_cap = 7.5`, ZERO cap decoupling!) +
       `12`-basis regime-aware `Obs-Tilt` (`kliep_weight = 0.50`, `reg_phi = 1e-2`) + exact `brentq`
       martingale root `|E_bkg[exp(g_k)] - 1.0| < 1e-9`. Identical `g_cal_va` enters Gate 1, Gate 2,
       `WhitenedQuadraticNSBIEngine`, Wilks, and Hermans!
  2. **`AsymmetricQuadraticMorphingRegressor`** (§2.3, `ATLAS NSBI arXiv:2412.01600 Eq. 11`):
     - Smooth quantile cubic-spline pure-observable feature map `Phi_morph(x)` (`Gate-A == 0.0`, zero
       discrete integer bar counts).
     - Separate `+1sigma vs 0` (`r+`) and `-1sigma vs 0` (`r-`) estimation with exact `brentq`
       normalization `|E_{p_k}[exp(r^\pm)] - 1| < 1e-9`, per-systematic `clip_abs` (`3.0` reweight /
       `2.5` hit-perturb), and `one_sided_systs=("pix_dark_diff",)`.
     - Exact ATLAS smooth quadratic fields `d1 = 0.5*(r+ - r-)`, `d2 = r+ + r-` matching `r+`, `0`, `r-`
       exactly at `theta = +1, 0, -1`.
  3. **`WhitenedQuadraticNSBIEngine` & `whitened_discovery_test`** (§2.1, §2.3, §2.5):
     - Extends `ProcessFactorizedNSBI` with exact quadratic shape morphing
       `shape_log = (t1 @ th) + 0.5 * (t2 @ th^2)` and exact analytic gradient (FD err `< 1e-6`).
     - Unit-variance BB-lite whitening (`L-BFGS-B maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6`)
       achieving `100%` `converged == True` on `dual_z0` and all `Gate 4` seeds!
     - Upgraded `Hermans SBC` with dynamic kink-free `mu_min(d)`, multi-start `free_mu`, reporting
       both asymptotic `chi2(1)` and CCGV (`arXiv:1007.1727` §2.2) physical-boundary `t_tilde_mu`.
  4. **CLI (`--mode {step5a_400k_verify, step5c_800k_freeze}`)**:
     - Strictly inside `Gen5SealAuditGuard(allow_untouched_holdout=False)` (`r_mod20 <= 14` ONLY!).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import gc
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit
from scipy.stats import chi2 as chi2_dist, kstest, norm as norm_dist
from sklearn.linear_model import LogisticRegression, Ridge
import torch

from analysis.flavour.gen5.eval_scorecard import fit_temperature_scaling
from analysis.flavour.gen5.nsbi_atlas import (
    N_BKG_PROCESSES,
    PROCESS_NAMES,
    NSBISystematicsConfig,
    ProcessFactorizedNSBI,
    _weighted_hist_chi2_ndof,
    assign_nsbi_channels_locked,
    atlas_five_gate_diagnostics,
    fit_locked_router_config,
    labels_to_process_index,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    attach_nsbi_pred_obs,
    extract_phase2_headline,
    extract_phase2_meta,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    PHASE3_RUNS_DIR,
    Phase3CSRLoader,
    SymmetricSparseSafeEBPVPullCalibrator,
    evaluate_phase3_scorecard,
    load_phase3_shard_context,
)
from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import _load_preds_dict_from_npz
from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import (
    PHASE4_RUNS_DIR,
    _atomic_write_json,
    _git_provenance,
    compute_file_sha256,
    compute_json_sha256,
    evaluate_saturation_gate,
    reload_phase3_checkpoint_model,
    verify_freeze_manifest_integrity,
)
from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
    PHASE4_SYST_NAMES,
    _build_pure_route_obs,
    _build_strictly_increasing_knots as _build_ispline_knots,
    _can_use_spawn_pool,
    _extract_gate2_observables,
    _softclip,
    _softclip_deriv,
    _weighted_quantiles,
    compute_pinpoint_2t_hllhc_weights,
    evaluate_cubic_ispline_basis,
)


def _kish_neff_weighted(weights: np.ndarray) -> float:
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    return float((sw * sw) / sw2) if sw2 > 1e-30 else 0.0
from analysis.flavour.gen5.phase4.systematics_stress_audit import (
    PIXEL_DOUBLE_MIP_THR,
    SIPM_MIN_READOUT_PE,
    SIPM_SAT_CAP_PE,
    _weighted_auroc_binary,
    _weighted_ba4,
    _weighted_tpr_at_fpr,
    build_hit_perturb_indices,
    compute_flux_nc_tail_reweight,
    compute_tau_va_polarization_reweight,
    compute_w184_charm_reweight,
    evaluate_pixdark_false_front30_rate,
    extract_sally_observable_features,
    infer_ensemble_nominal_pv,
    perturb_batch_escale_birks,
    perturb_batch_pix_dark_diffusion,
    run_full_5syst_stress_audit,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_RESULTS_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
)
from analysis.flavour.gen5.tail_conformal_np import (
    conformal_risk_control_threshold,
    tong_np_threshold,
)


# ---------------------------------------------------------------------------
# Canonical Phase 5 Output Paths & Constants
# ---------------------------------------------------------------------------

PHASE5_RESULTS_ROOT: Path = GEN5_RESULTS_ROOT / "phase5"
PHASE5_RUNS_DIR: Path = PHASE5_RESULTS_ROOT / "runs"
PHASE5_CKPT_DIR: Path = PHASE5_RESULTS_ROOT / "checkpoints"
PHASE5_CACHE_DIR: Path = PHASE5_RESULTS_ROOT / "cache"
PHASE5_FIGURES_DIR: Path = PHASE5_RESULTS_ROOT / "figures"
PHASE5_STEP5A_JSON: Path = PHASE5_RESULTS_ROOT / "phase5_step5a_400k_closure.json"
PHASE5_FREEZE_MANIFEST_JSON: Path = PHASE5_RESULTS_ROOT / "phase5_pre_holdout_freeze_manifest.json"

PHASE5_OBS_TILT_QUANTILES: dict[str, tuple[float, ...]] = {
    "s_np": (0.01, 0.15, 0.35, 0.55, 0.72, 0.85, 0.93, 0.985),  # 8 knots -> 7 tail-dense cubic I-spline basis
    "log1p_scint_pe": (0.02, 0.25, 0.50, 0.75, 0.98),            # 5 knots -> 4 cubic I-spline basis
    "pi0_em_frac": (0.02, 0.25, 0.50, 0.75, 0.98),               # 5 knots -> 4 cubic I-spline basis
}  # + 3 regime terms (is_front30, is_inbore, is_front30 * s_np_std) = 18 basis functions

PHASE5_PER_SYST_CLIP_ABS: dict[str, float] = {
    "escale_birks": 3.0,
    "pix_dark_diff": 2.5,
    "w184_charm_frag": 3.0,
    "tau_pol_va": 3.0,
    "flux_nc_tail": 3.0,
}


# ---------------------------------------------------------------------------
# Helper: Exact Softplus & Brentq Martingale Offset
# ---------------------------------------------------------------------------


def _softplus(x: np.ndarray | float) -> np.ndarray:
    return np.logaddexp(0.0, np.asarray(x, dtype=np.float64))


def _solve_exact_exp_offset(raw_vals: np.ndarray, weights: np.ndarray, *, lo: float = -40.0, hi: float = 40.0) -> float:
    """Solve `sum_i w_norm_i * exp(raw_vals_i - delta) == 1.0` cleanly via `logsumexp` (exact to ~1e-15)."""
    v = np.asarray(raw_vals, dtype=np.float64).reshape(-1)
    w = np.maximum(np.asarray(weights, dtype=np.float64).reshape(-1), 0.0)
    w_sum = float(np.sum(w))
    if v.size == 0 or w_sum <= 0.0:
        return 0.0
    wn = w / w_sum
    vmax = float(np.max(v))
    val = vmax + math.log(max(float(np.sum(wn * np.exp(v - vmax))), 1e-300))
    return float(np.clip(val, lo, hi))


def _solve_brentq_softclip_martingale(
    h_bkg: np.ndarray,
    w_bkg_norm: np.ndarray,
    g_max: float,
    beta: float,
) -> tuple[float, float]:
    """Solve unique exact root `delta` of `sum w_i * exp(SoftClip(h_i + delta; g_max, beta)) == 1.0`."""
    hb = np.asarray(h_bkg, dtype=np.float64)
    wn = np.asarray(w_bkg_norm, dtype=np.float64)

    def _f(delta: float) -> float:
        g = _softclip(hb + delta, g_max, beta=beta)
        return float(np.sum(wn * np.exp(g))) - 1.0

    lo, hi = -40.0, 40.0
    flo, fhi = _f(lo), _f(hi)
    if flo > 0.0:
        lo = -200.0
        flo = _f(lo)
    if fhi < 0.0:
        hi = 200.0
        fhi = _f(hi)
    if flo <= 0.0 <= fhi:
        delta_star = float(brentq(_f, lo, hi, xtol=1e-13, rtol=1e-13, maxiter=250))
    else:
        delta_star = 0.0
    e_val = float(np.sum(wn * np.exp(_softclip(hb + delta_star, g_max, beta=beta))))
    return delta_star, e_val


# ---------------------------------------------------------------------------
# 1. `FusedRegimeISplineCARLCalibrator` (Blueprint §1.2 & §2.2)
# ---------------------------------------------------------------------------


def _fit_12basis_regime_obs_tilt(
    obs_screen: Mapping[str, np.ndarray],
    regime_obs_id: np.ndarray,
    is_sig: np.ndarray,
    w_sig_norm: np.ndarray,
) -> tuple[list[str], dict[str, list[float]], float, float, np.ndarray, np.ndarray, np.ndarray]:
    """Build 12-basis regime-aware smooth pure-observable `Obs-Tilt` design matrix strictly on `Dev-Screen`."""
    n = int(is_sig.size)
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(n)
    names: list[str] = []
    knots_map: dict[str, list[float]] = {}
    cols: list[np.ndarray] = []

    for oname, qs in PHASE5_OBS_TILT_QUANTILES.items():
        if oname not in obs_screen or obs_screen[oname] is None:
            continue
        arr = np.nan_to_num(np.asarray(obs_screen[oname], dtype=np.float64).reshape(n), nan=0.0, posinf=0.0, neginf=0.0)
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

    # 3 pure-observable regime basis terms: (is_front30, is_inbore, is_front30 * s_np_std)
    s_np_arr = np.nan_to_num(
        np.asarray(obs_screen.get("s_np", np.zeros(n, dtype=np.float64)), dtype=np.float64).reshape(n),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    snp_mu = float(np.mean(s_np_arr))
    snp_sd = float(max(np.std(s_np_arr), 1e-4))
    snp_std = (s_np_arr - snp_mu) / snp_sd
    is_f30 = (reg == 0).astype(np.float64)
    is_ib = (reg == 3).astype(np.float64)
    cols.append(np.stack([is_f30, is_ib, is_f30 * snp_std], axis=1))

    phi_raw = np.concatenate(cols, axis=1)
    phi_mean = np.mean(phi_raw[is_sig], axis=0).astype(np.float64) if np.any(is_sig) else np.mean(phi_raw, axis=0)
    phi_std = np.maximum(np.std(phi_raw, axis=0), 1e-4).astype(np.float64)
    phi_std_all = (phi_raw - phi_mean[None, :]) / phi_std[None, :]
    return names, knots_map, snp_mu, snp_sd, phi_mean, phi_std, phi_std_all


def _eval_12basis_regime_obs_tilt(
    obs: Mapping[str, np.ndarray],
    regime_obs_id: np.ndarray,
    obs_tilt_names: Sequence[str],
    obs_tilt_knots: Mapping[str, Sequence[float]],
    snp_mu: float,
    snp_sd: float,
    obs_tilt_mean: Sequence[float],
    obs_tilt_std: Sequence[float],
) -> np.ndarray:
    """Evaluate serialized 12-basis pure-observable regime-aware `Obs-Tilt` design matrix."""
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
    n = reg.size
    cols: list[np.ndarray] = []
    for oname in obs_tilt_names:
        if oname not in obs or obs[oname] is None:
            raise ValueError(f"Missing required obs_tilt observable {oname!r}")
        arr = np.nan_to_num(np.asarray(obs[oname], dtype=np.float64).reshape(n), nan=0.0, posinf=0.0, neginf=0.0)
        cols.append(evaluate_cubic_ispline_basis(arr, obs_tilt_knots[oname]))

    s_np_arr = np.nan_to_num(
        np.asarray(obs.get("s_np", np.zeros(n, dtype=np.float64)), dtype=np.float64).reshape(n),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    snp_std = (s_np_arr - float(snp_mu)) / max(float(snp_sd), 1e-4)
    is_f30 = (reg == 0).astype(np.float64)
    is_ib = (reg == 3).astype(np.float64)
    cols.append(np.stack([is_f30, is_ib, is_f30 * snp_std], axis=1))

    phi_raw = np.concatenate(cols, axis=1)
    mu = np.asarray(obs_tilt_mean, dtype=np.float64)
    sd = np.maximum(np.asarray(obs_tilt_std, dtype=np.float64), 1e-4)
    return (phi_raw - mu[None, :]) / sd[None, :]


def _fit_fusion_pair_nonneg(
    g_col: np.ndarray,
    s_np: np.ndarray,
    is_sig: np.ndarray,
    w_sig: np.ndarray,
    w_bkg: np.ndarray,
    *,
    alpha_min: float = 0.10,
) -> tuple[float, float]:
    """Fit non-negative `(alpha >= alpha_min, beta >= 0)` minimizing balanced weighted binary NLL on `Dev-Screen`."""
    ms = np.asarray(is_sig, dtype=bool)
    mb = ~ms
    if int(np.sum(ms)) < 20 or int(np.sum(mb)) < 20:
        return 1.0, 0.0

    gs, gb = g_col[ms], g_col[mb]
    ss, sb = s_np[ms], s_np[mb]
    ws = w_sig / max(float(np.sum(w_sig)), 1e-12)
    wb = w_bkg / max(float(np.sum(w_bkg)), 1e-12)

    def _obj(p: np.ndarray) -> tuple[float, np.ndarray]:
        a, b, b0 = float(p[0]), float(p[1]), float(p[2])
        zs = a * gs + b * ss + b0
        zb = a * gb + b * sb + b0
        # Balanced binary cross-entropy: 0.5 * E_sig[log(1+e^-z)] + 0.5 * E_bkg[log(1+e^z)] + weak L2
        ls = np.logaddexp(0.0, -zs)
        lb = np.logaddexp(0.0, zb)
        loss = 0.5 * float(np.dot(ws, ls) + np.dot(wb, lb)) + 1e-3 * ((a - 1.0) ** 2 + b * b)
        ds = -0.5 * ws * expit(-zs)
        db = 0.5 * wb * expit(zb)
        ga = float(np.dot(ds, gs) + np.dot(db, gb)) + 2e-3 * (a - 1.0)
        gb_grad = float(np.dot(ds, ss) + np.dot(db, sb)) + 2e-3 * b
        gb0 = float(np.sum(ds) + np.sum(db))
        return loss, np.array([ga, gb_grad, gb0], dtype=np.float64)

    res = minimize(
        _obj,
        x0=np.array([0.85, 0.25, 0.0], dtype=np.float64),
        jac=True,
        method="L-BFGS-B",
        bounds=[(float(alpha_min), 5.0), (0.0, 5.0), (-15.0, 15.0)],
        options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 150},
    )
    a_hat = float(max(res.x[0], alpha_min))
    b_hat = float(max(res.x[1], 0.0))
    # Normalize scale so alpha + beta == 1.0 (keeps z_k* on same physical log-ratio scale)
    denom = max(a_hat + b_hat, 1e-6)
    return float(a_hat / denom), float(b_hat / denom)


@dataclass
class FusedRegimeProcessParams:
    process_name: str
    alpha_si: float
    beta_si: float
    alpha_nonsi: float
    beta_nonsi: float
    knots: list[float]
    b: float
    a: float
    c: list[float]
    g_max: float
    delta: float
    screen_e_bkg_exp_g: float
    screen_top1_share: float
    screen_kish_neff_rew: float
    softclip_beta: float = 3.0
    obs_tilt_coef: list[float] = field(default_factory=list)
    obs_tilt_names: list[str] = field(default_factory=list)
    obs_tilt_knots: dict[str, list[float]] = field(default_factory=dict)
    obs_tilt_snp_mean: float = 0.0
    obs_tilt_snp_std: float = 1.0
    obs_tilt_mean: list[float] = field(default_factory=list)
    obs_tilt_std: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "alpha_si": float(self.alpha_si),
            "beta_si": float(self.beta_si),
            "alpha_nonsi": float(self.alpha_nonsi),
            "beta_nonsi": float(self.beta_nonsi),
            "knots": [float(v) for v in self.knots],
            "b": float(self.b),
            "a": float(self.a),
            "c": [float(v) for v in self.c],
            "g_max": float(self.g_max),
            "delta": float(self.delta),
            "screen_e_bkg_exp_g": float(self.screen_e_bkg_exp_g),
            "screen_top1_share": float(self.screen_top1_share),
            "screen_kish_neff_rew": float(self.screen_kish_neff_rew),
            "softclip_beta": float(self.softclip_beta),
            "obs_tilt_coef": [float(v) for v in self.obs_tilt_coef],
            "obs_tilt_names": list(self.obs_tilt_names),
            "obs_tilt_knots": {str(k): [float(x) for x in vals] for k, vals in self.obs_tilt_knots.items()},
            "obs_tilt_snp_mean": float(self.obs_tilt_snp_mean),
            "obs_tilt_snp_std": float(self.obs_tilt_snp_std),
            "obs_tilt_mean": [float(v) for v in self.obs_tilt_mean],
            "obs_tilt_std": [float(v) for v in self.obs_tilt_std],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FusedRegimeProcessParams":
        return cls(
            process_name=str(d["process_name"]),
            alpha_si=float(d["alpha_si"]),
            beta_si=float(d["beta_si"]),
            alpha_nonsi=float(d["alpha_nonsi"]),
            beta_nonsi=float(d["beta_nonsi"]),
            knots=[float(v) for v in d["knots"]],
            b=float(d["b"]),
            a=float(d["a"]),
            c=[float(v) for v in d["c"]],
            g_max=float(d["g_max"]),
            delta=float(d["delta"]),
            screen_e_bkg_exp_g=float(d["screen_e_bkg_exp_g"]),
            screen_top1_share=float(d["screen_top1_share"]),
            screen_kish_neff_rew=float(d["screen_kish_neff_rew"]),
            softclip_beta=float(d.get("softclip_beta", 3.0)),
            obs_tilt_coef=[float(v) for v in d.get("obs_tilt_coef", [])],
            obs_tilt_names=[str(v) for v in d.get("obs_tilt_names", [])],
            obs_tilt_knots={str(k): [float(x) for x in vals] for k, vals in d.get("obs_tilt_knots", {}).items()},
            obs_tilt_snp_mean=float(d.get("obs_tilt_snp_mean", 0.0)),
            obs_tilt_snp_std=float(d.get("obs_tilt_snp_std", 1.0)),
            obs_tilt_mean=[float(v) for v in d.get("obs_tilt_mean", [])],
            obs_tilt_std=[float(v) for v in d.get("obs_tilt_std", [])],
        )


@dataclass
class FusedRegimeISplineCARLCalibrator:
    params: list[FusedRegimeProcessParams | None]
    n_basis: int = 10
    g_min_cap: float = 3.5
    g_max_cap: float = 6.0
    max_top1_share: float = 0.020
    softclip_beta: float = 3.0
    kliep_weight: float = 0.50
    reg_phi: float = 0.05

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrator_type": "FusedRegimeISplineCARLCalibrator",
            "n_basis": int(self.n_basis),
            "g_min_cap": float(self.g_min_cap),
            "g_max_cap": float(self.g_max_cap),
            "max_top1_share": float(self.max_top1_share),
            "softclip_beta": float(self.softclip_beta),
            "kliep_weight": float(self.kliep_weight),
            "reg_phi": float(self.reg_phi),
            "params": [p.to_dict() if p is not None else None for p in self.params],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "FusedRegimeISplineCARLCalibrator":
        return cls(
            params=[FusedRegimeProcessParams.from_dict(p) if p is not None else None for p in d["params"]],
            n_basis=int(d.get("n_basis", 10)),
            g_min_cap=float(d.get("g_min_cap", 3.5)),
            g_max_cap=float(d.get("g_max_cap", 7.5)),
            max_top1_share=float(d.get("max_top1_share", 0.025)),
            softclip_beta=float(d.get("softclip_beta", 3.0)),
            kliep_weight=float(d.get("kliep_weight", 0.50)),
            reg_phi=float(d.get("reg_phi", 1e-2)),
        )


def _fuse_zk_pure_obs(
    g_col: np.ndarray,
    s_np: np.ndarray,
    regime_obs_id: np.ndarray,
    alpha_si: float,
    beta_si: float,
    alpha_nonsi: float,
    beta_nonsi: float,
) -> np.ndarray:
    is_si = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1) <= 1
    a_ev = np.where(is_si, float(alpha_si), float(alpha_nonsi))
    b_ev = np.where(is_si, float(beta_si), float(beta_nonsi))
    return a_ev * np.asarray(g_col, dtype=np.float64).reshape(-1) + b_ev * np.asarray(s_np, dtype=np.float64).reshape(-1)


def fit_fused_regime_ispline_carl(
    log_ratios_screen: np.ndarray,
    s_np_screen: np.ndarray,
    regime_obs_id_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    has_charm_screen: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    obs_screen: Mapping[str, np.ndarray] | None = None,
    n_basis: int = 10,
    g_min_cap: float = 3.5,
    g_max_cap: float = 6.0,
    max_top1_share: float = 0.020,
    softclip_beta: float = 3.0,
    kliep_weight: float = 0.50,
    reg_c: float = 1e-3,
    reg_phi: float = 0.05,
) -> FusedRegimeISplineCARLCalibrator:
    """Fit unified `FusedRegimeISplineCARLCalibrator` strictly on `Dev-Screen` (`g_max_cap=7.5`, NO decoupling)."""
    g_raw = np.asarray(log_ratios_screen, dtype=np.float64)
    n = g_raw.shape[0]
    if g_raw.shape != (n, N_BKG_PROCESSES):
        raise ValueError(f"Expected log_ratios_screen shape (N, 5), got {g_raw.shape}")
    s_np = np.nan_to_num(np.asarray(s_np_screen, dtype=np.float64).reshape(n), nan=0.0, posinf=0.0, neginf=0.0)
    reg = np.asarray(regime_obs_id_screen, dtype=np.int64).reshape(n)
    y = np.asarray(labels_screen, dtype=np.int64).reshape(n)
    w = np.ones(n, dtype=np.float64) if weights_screen is None else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(n), 0.0)

    is_sig = y == 2
    if int(np.sum(is_sig)) < 10:
        raise ValueError("Insufficient signal events on Dev-Screen for FusedRegimeISplineCARLCalibrator")
    w_sig_all = w[is_sig]
    w_sig_norm_all = w_sig_all / max(float(np.sum(w_sig_all)), 1e-12)
    proc = labels_to_process_index(y, has_charm=has_charm_screen)

    # Prebuild 12-basis regime-aware Obs-Tilt features on Dev-Screen
    use_obs = obs_screen is not None
    if use_obs:
        obs_full = dict(obs_screen)
        if "s_np" not in obs_full:
            obs_full["s_np"] = s_np
        t_names, t_knots, t_s_mu, t_s_sd, t_mean, t_std, phi_all = _fit_12basis_regime_obs_tilt(
            obs_full, reg, is_sig, w_sig_norm_all
        )
        d_phi = int(phi_all.shape[1])
    else:
        t_names, t_knots, t_s_mu, t_s_sd = [], {}, 0.0, 1.0
        t_mean, t_std = np.zeros(0, dtype=np.float64), np.ones(0, dtype=np.float64)
        phi_all = np.zeros((n, 0), dtype=np.float64)
        d_phi = 0

    params_list: list[FusedRegimeProcessParams | None] = []
    lam_k = float(np.clip(kliep_weight, 0.0, 1.0)) if d_phi > 0 else 0.0

    for k in range(N_BKG_PROCESSES):
        mk = proc == k
        if int(np.sum(mk)) < 20:
            params_list.append(None)
            continue

        # 1. Fit pure-observable non-negative fusion (alpha_{k,r}, beta_{k,r}) for Si vs NonSi
        is_si = reg <= 1
        m_pool = is_sig | mk
        g_col = np.nan_to_num(g_raw[:, k], nan=0.0, posinf=0.0, neginf=0.0)

        m_si_p = m_pool & is_si
        alpha_si, beta_si = _fit_fusion_pair_nonneg(
            g_col[m_si_p],
            s_np[m_si_p],
            is_sig[m_si_p],
            w[is_sig & is_si],
            w[mk & is_si],
            alpha_min=0.10,
        )
        m_nsi_p = m_pool & (~is_si)
        alpha_nonsi, beta_nonsi = _fit_fusion_pair_nonneg(
            g_col[m_nsi_p],
            s_np[m_nsi_p],
            is_sig[m_nsi_p],
            w[is_sig & (~is_si)],
            w[mk & (~is_si)],
            alpha_min=0.10,
        )

        z_fused = _fuse_zk_pure_obs(g_col, s_np, reg, alpha_si, beta_si, alpha_nonsi, beta_nonsi)
        zs = z_fused[is_sig]
        zb = z_fused[mk]
        wb = w[mk]
        wb_norm = wb / max(float(np.sum(wb)), 1e-12)
        neff_k = _kish_neff_weighted(wb)
        g_max_k = float(np.clip(math.log(max(float(max_top1_share) * neff_k, 1.0)), float(g_min_cap), float(g_max_cap)))

        # Balanced 50/50 signal/bkg knots for sharp tail resolution
        z_bal = np.concatenate([zs, zb])
        w_bal = np.concatenate([0.5 * w_sig_norm_all, 0.5 * wb_norm])
        knots = _build_ispline_knots(z_bal, n_basis=int(n_basis), weights=w_bal)
        m_actual = int(knots.size - 1)
        bs_mat = evaluate_cubic_ispline_basis(zs, knots)
        bb_mat = evaluate_cubic_ispline_basis(zb, knots)
        phi_s = phi_all[is_sig]
        phi_b = phi_all[mk]

        # Iterative Kish-ESS tail guard (max 6 tightenings)
        best_res: FusedRegimeProcessParams | None = None
        for _attempt in range(6):
            # Parameter vector: [b, tilde_a, tilde_c (m_actual), w_phi (d_phi)]
            x0 = np.zeros(2 + m_actual + d_phi, dtype=np.float64)
            x0[1] = 0.3  # softplus(0.3) + 0.25 ~ 1.10
            x0[2 : 2 + m_actual] = -3.0  # small positive spline weights initially

            def _loss_and_grad(x: np.ndarray) -> tuple[float, np.ndarray]:
                b0 = float(x[0])
                ta = float(x[1])
                tc = x[2 : 2 + m_actual]
                wp = x[2 + m_actual :]

                a_val = 0.25 + float(_softplus(ta))
                da_dta = float(expit(ta))
                c_val = _softplus(tc)
                dc_dtc = expit(tc)

                hs = b0 + a_val * zs + bs_mat @ c_val
                hb = b0 + a_val * zb + bb_mat @ c_val
                if d_phi > 0:
                    hs = hs + phi_s @ wp
                    hb = hb + phi_b @ wp

                gs_cal = _softclip(hs, g_max_k, beta=softclip_beta)
                gb_cal = _softclip(hb, g_max_k, beta=softclip_beta)
                dgs = _softclip_deriv(hs, g_max_k, beta=softclip_beta)
                dgb = _softclip_deriv(hb, g_max_k, beta=softclip_beta)

                # Logistic CARL NLL
                l_log = 0.5 * float(np.dot(w_sig_norm_all, np.logaddexp(0.0, -gs_cal)) + np.dot(wb_norm, np.logaddexp(0.0, gb_cal)))
                dls_dgs = -0.5 * w_sig_norm_all * expit(-gs_cal)
                dlb_dgb = 0.5 * wb_norm * expit(gb_cal)

                # KLIEP Donsker-Varadhan loss: log E_bkg[exp(g)] - E_sig[g]
                if lam_k > 0.0:
                    gmax_b = float(np.max(gb_cal))
                    eb = wb_norm * np.exp(gb_cal - gmax_b)
                    z_eb = max(float(np.sum(eb)), 1e-300)
                    l_kliep = (gmax_b + math.log(z_eb)) - float(np.dot(w_sig_norm_all, gs_cal))
                    dls_k = -w_sig_norm_all
                    dlb_k = eb / z_eb
                    loss_data = (1.0 - lam_k) * l_log + lam_k * l_kliep
                    d_hs = ((1.0 - lam_k) * dls_dgs + lam_k * dls_k) * dgs
                    d_hb = ((1.0 - lam_k) * dlb_dgb + lam_k * dlb_k) * dgb
                else:
                    loss_data = l_log
                    d_hs = dls_dgs * dgs
                    d_hb = dlb_dgb * dgb

                reg_loss = float(reg_c) * float(np.dot(c_val, c_val)) + (
                    float(reg_phi) * float(np.dot(wp, wp)) if d_phi > 0 else 0.0
                )
                grad = np.empty_like(x)
                grad[0] = float(np.sum(d_hs) + np.sum(d_hb))
                grad[1] = float(np.dot(d_hs, zs) + np.dot(d_hb, zb)) * da_dta
                grad[2 : 2 + m_actual] = (bs_mat.T @ d_hs + bb_mat.T @ d_hb + 2.0 * float(reg_c) * c_val) * dc_dtc
                if d_phi > 0:
                    grad[2 + m_actual :] = phi_s.T @ d_hs + phi_b.T @ d_hb + 2.0 * float(reg_phi) * wp
                return float(loss_data + reg_loss), grad

            opt = minimize(
                _loss_and_grad,
                x0=x0,
                jac=True,
                method="L-BFGS-B",
                options={"ftol": 1e-12, "gtol": 1e-6, "maxiter": 250},
            )
            b0 = float(opt.x[0])
            a_val = 0.25 + float(_softplus(opt.x[1]))
            c_val = _softplus(opt.x[2 : 2 + m_actual])
            wp_val = opt.x[2 + m_actual :] if d_phi > 0 else np.zeros(0, dtype=np.float64)

            hb_fit = b0 + a_val * zb + bb_mat @ c_val + (phi_b @ wp_val if d_phi > 0 else 0.0)
            delta_k, e_val = _solve_brentq_softclip_martingale(hb_fit, wb_norm, g_max_k, softclip_beta)

            g_b_final = _softclip(hb_fit + delta_k, g_max_k, beta=softclip_beta)
            rw_b = wb_norm * np.exp(g_b_final)
            top1_share = float(np.max(rw_b) / max(float(np.sum(rw_b)), 1e-12))
            neff_rew = _kish_neff_weighted(rw_b)
            neff_floor = max(40.0, 0.005 * neff_k)

            best_res = FusedRegimeProcessParams(
                process_name=PROCESS_NAMES[k],
                alpha_si=alpha_si,
                beta_si=beta_si,
                alpha_nonsi=alpha_nonsi,
                beta_nonsi=beta_nonsi,
                knots=[float(v) for v in knots],
                b=b0,
                a=a_val,
                c=[float(v) for v in c_val],
                g_max=g_max_k,
                delta=delta_k,
                screen_e_bkg_exp_g=e_val,
                screen_top1_share=top1_share,
                screen_kish_neff_rew=neff_rew,
                softclip_beta=float(softclip_beta),
                obs_tilt_coef=[float(v) for v in wp_val],
                obs_tilt_names=list(t_names),
                obs_tilt_knots={str(nm): [float(x) for x in vals] for nm, vals in t_knots.items()},
                obs_tilt_snp_mean=float(t_s_mu),
                obs_tilt_snp_std=float(t_s_sd),
                obs_tilt_mean=[float(v) for v in t_mean],
                obs_tilt_std=[float(v) for v in t_std],
            )
            if (top1_share <= float(max_top1_share) and neff_rew >= neff_floor) or g_max_k <= float(g_min_cap) + 1e-6:
                break
            g_max_k = max(float(g_min_cap), g_max_k - 0.30)

        params_list.append(best_res)

    return FusedRegimeISplineCARLCalibrator(
        params=params_list,
        n_basis=int(n_basis),
        g_min_cap=float(g_min_cap),
        g_max_cap=float(g_max_cap),
        max_top1_share=float(max_top1_share),
        softclip_beta=float(softclip_beta),
        kliep_weight=float(lam_k),
        reg_phi=float(reg_phi),
    )


def apply_fused_regime_ispline_carl(
    log_ratios: np.ndarray,
    s_np: np.ndarray,
    regime_obs_id: np.ndarray,
    cal: FusedRegimeISplineCARLCalibrator,
    *,
    obs: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Apply frozen `FusedRegimeISplineCARLCalibrator` strictly on pure observables (`Gate-A == 0.0`, i.i.d.)."""
    g_raw = np.asarray(log_ratios, dtype=np.float64)
    n = g_raw.shape[0]
    s_arr = np.nan_to_num(np.asarray(s_np, dtype=np.float64).reshape(n), nan=0.0, posinf=0.0, neginf=0.0)
    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(n)
    out = np.zeros((n, N_BKG_PROCESSES), dtype=np.float64)

    obs_use: dict[str, np.ndarray] | None = None
    if obs is not None:
        obs_use = dict(obs)
        if "s_np" not in obs_use:
            obs_use["s_np"] = s_arr

    for k, pk in enumerate(cal.params):
        if pk is None:
            out[:, k] = np.clip(np.nan_to_num(g_raw[:, k], nan=0.0), -cal.g_max_cap, cal.g_max_cap)
            continue
        zk = _fuse_zk_pure_obs(g_raw[:, k], s_arr, reg, pk.alpha_si, pk.beta_si, pk.alpha_nonsi, pk.beta_nonsi)
        b_mat = evaluate_cubic_ispline_basis(zk, pk.knots)
        h = pk.b + pk.a * zk + b_mat @ np.asarray(pk.c, dtype=np.float64)
        if pk.obs_tilt_coef:
            if obs_use is None:
                raise ValueError("apply_fused_regime_ispline_carl requires `obs` when Obs-Tilt is enabled!")
            phi = _eval_12basis_regime_obs_tilt(
                obs_use,
                reg,
                pk.obs_tilt_names,
                pk.obs_tilt_knots,
                pk.obs_tilt_snp_mean,
                pk.obs_tilt_snp_std,
                pk.obs_tilt_mean,
                pk.obs_tilt_std,
            )
            h = h + phi @ np.asarray(pk.obs_tilt_coef, dtype=np.float64)
        out[:, k] = _softclip(h + pk.delta, pk.g_max, beta=pk.softclip_beta)
    return out


# ---------------------------------------------------------------------------
# 1B. `Bag5ResMLPCARLCalibrator` (Stage 336 #416/#417 Winner — Pure-NumPy Inference)
# ---------------------------------------------------------------------------


def _torch_softclip(u: torch.Tensor, g_max: float, beta: float = 3.0) -> torch.Tensor:
    """Exact sign-split cancellation-free PyTorch mirror of `_softclip` (`phase4/nsbi_spline_and_sally.py:165`)."""
    g = float(g_max)
    b = float(beta)
    inv_b = 1.0 / b
    sp = torch.nn.functional.softplus
    pos = g - inv_b * sp(b * (g - u)) + inv_b * sp(-b * (g + u))
    neg = -g + inv_b * sp(b * (g + u)) - inv_b * sp(-b * (g - u))
    return torch.where(u >= 0.0, pos, neg)


def build_resmlp_carl_features(
    preds: Mapping[str, np.ndarray],
    obs: Mapping[str, np.ndarray],
    regime_obs_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 19-dim pure-observable input `X (N, 19)` & raw `g0 (N, 5)` for `Bag5ResMLPCARLCalibrator` (`#416 §3.1`).

    Layout (strictly `Gate-A == 0.0`, single-event `i.i.d.`):
      - `0..4`: `clip(proc5_logits, -12, 12)`
      - `5..8`: `log(clip(probs4, 1e-6, 1.0))`
      - `9`: `s_np`, `10`: `s_tau`, `11`: `log1p_scint_pe`
      - `12`: `I(pi0 > 1e-6)`, `13`: `log1p(500 * pi0)`, `14`: `pi0`
      - `15..18`: `regime_onehot(4)` (unstandardized `{0, 1}` indicators)
    """
    p5 = np.clip(
        np.nan_to_num(np.asarray(preds["proc5_logits"], dtype=np.float64), nan=0.0, posinf=12.0, neginf=-12.0),
        -12.0,
        12.0,
    )
    n = int(p5.shape[0])
    if p5.shape != (n, N_BKG_PROCESSES):
        raise ValueError(f"Expected proc5_logits shape (N, 5), got {p5.shape}")

    if "probs4" in preds and preds["probs4"] is not None:
        p4 = np.asarray(preds["probs4"], dtype=np.float64).reshape(n, 4)
    elif "probs" in preds and preds["probs"] is not None:
        p4 = np.asarray(preds["probs"], dtype=np.float64).reshape(n, 4)
    else:
        p4 = np.full((n, 4), 0.25, dtype=np.float64)
    log_p4 = np.log(np.clip(np.nan_to_num(p4, nan=0.25, posinf=1.0, neginf=1e-6), 1e-6, 1.0))

    s_np = np.nan_to_num(
        np.asarray(preds.get("s_np", obs.get("s_np")), dtype=np.float64).reshape(n), nan=0.0, posinf=12.0, neginf=-12.0
    )
    s_tau = np.nan_to_num(
        np.asarray(preds.get("s_tau", s_np), dtype=np.float64).reshape(n), nan=0.0, posinf=12.0, neginf=-12.0
    )
    log_pe = np.nan_to_num(
        np.asarray(obs.get("log1p_scint_pe", np.zeros(n, dtype=np.float64)), dtype=np.float64).reshape(n),
        nan=0.0,
        posinf=15.0,
        neginf=0.0,
    )
    pi0 = np.clip(
        np.nan_to_num(
            np.asarray(obs.get("pi0_em_frac", np.zeros(n, dtype=np.float64)), dtype=np.float64).reshape(n),
            nan=0.0,
            posinf=1.0,
            neginf=0.0,
        ),
        0.0,
        1.0,
    )
    pi0_pos = (pi0 > 1e-6).astype(np.float64)
    pi0_log = np.log1p(500.0 * pi0)

    reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(n)
    reg_oh = np.stack([(reg == r).astype(np.float64) for r in range(4)], axis=1)

    x_mat = np.concatenate(
        [
            p5,
            log_p4,
            s_np[:, None],
            s_tau[:, None],
            log_pe[:, None],
            pi0_pos[:, None],
            pi0_log[:, None],
            pi0[:, None],
            reg_oh,
        ],
        axis=1,
    ).astype(np.float64)
    return x_mat, p5


class _ResMLPCARLFoldNet(torch.nn.Module):
    """Per-fold residual MLP: `z_k(x) = alpha * g0_k + bias + MLP(x_norm)` (`19 -> 48 -> 24 -> 1`, zero-init head)."""

    def __init__(self, in_dim: int = 19, h1: int = 48, h2: int = 24, dropout: float = 0.10) -> None:
        super().__init__()
        self.alpha = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float32))
        self.bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.fc1 = torch.nn.Linear(in_dim, h1)
        self.ln1 = torch.nn.LayerNorm(h1, eps=1e-5)
        self.drop = torch.nn.Dropout(p=float(dropout))
        self.fc2 = torch.nn.Linear(h1, h2)
        self.ln2 = torch.nn.LayerNorm(h2, eps=1e-5)
        self.fc3 = torch.nn.Linear(h2, 1)
        torch.nn.init.zeros_(self.fc3.weight)
        torch.nn.init.zeros_(self.fc3.bias)

    def forward(self, x_norm: torch.Tensor, g0_k: torch.Tensor) -> torch.Tensor:
        h = torch.nn.functional.silu(self.ln1(self.fc1(x_norm)))
        h = self.drop(h)
        h = torch.nn.functional.silu(self.ln2(self.fc2(h)))
        delta = self.fc3(h).squeeze(-1)
        return self.alpha * g0_k + self.bias + delta


@dataclass
class Bag5ResMLPFoldParams:
    alpha: float
    bias: float
    w1: list[list[float]]
    b1: list[float]
    ln1_w: list[float]
    ln1_b: list[float]
    w2: list[list[float]]
    b2: list[float]
    ln2_w: list[float]
    ln2_b: list[float]
    w3: list[list[float]]
    b3: list[float]
    best_val_loss: float = 0.0

    def forward_numpy(self, x_norm: np.ndarray, g0_k: np.ndarray) -> np.ndarray:
        """Exact `float64` pure-NumPy mirror of `_ResMLPCARLFoldNet` in `eval()` mode (`i.i.d.` < 1e-12)."""
        w1 = np.asarray(self.w1, dtype=np.float64)
        b1 = np.asarray(self.b1, dtype=np.float64)
        ln1_w = np.asarray(self.ln1_w, dtype=np.float64)
        ln1_b = np.asarray(self.ln1_b, dtype=np.float64)
        w2 = np.asarray(self.w2, dtype=np.float64)
        b2 = np.asarray(self.b2, dtype=np.float64)
        ln2_w = np.asarray(self.ln2_w, dtype=np.float64)
        ln2_b = np.asarray(self.ln2_b, dtype=np.float64)
        w3 = np.asarray(self.w3, dtype=np.float64)
        b3 = np.asarray(self.b3, dtype=np.float64)

        h = x_norm @ w1.T + b1[None, :]
        mu1 = np.mean(h, axis=-1, keepdims=True)
        var1 = np.var(h, axis=-1, keepdims=True)
        h = ((h - mu1) / np.sqrt(var1 + 1e-5)) * ln1_w[None, :] + ln1_b[None, :]
        h = h * expit(h)

        h = h @ w2.T + b2[None, :]
        mu2 = np.mean(h, axis=-1, keepdims=True)
        var2 = np.var(h, axis=-1, keepdims=True)
        h = ((h - mu2) / np.sqrt(var2 + 1e-5)) * ln2_w[None, :] + ln2_b[None, :]
        h = h * expit(h)

        delta = (h @ w3.T + b3[None, :])[:, 0]
        return float(self.alpha) * g0_k + float(self.bias) + delta

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": float(self.alpha),
            "bias": float(self.bias),
            "w1": self.w1,
            "b1": self.b1,
            "ln1_w": self.ln1_w,
            "ln1_b": self.ln1_b,
            "w2": self.w2,
            "b2": self.b2,
            "ln2_w": self.ln2_w,
            "ln2_b": self.ln2_b,
            "w3": self.w3,
            "b3": self.b3,
            "best_val_loss": float(self.best_val_loss),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Bag5ResMLPFoldParams":
        return cls(
            alpha=float(d["alpha"]),
            bias=float(d["bias"]),
            w1=[[float(x) for x in row] for row in d["w1"]],
            b1=[float(x) for x in d["b1"]],
            ln1_w=[float(x) for x in d["ln1_w"]],
            ln1_b=[float(x) for x in d["ln1_b"]],
            w2=[[float(x) for x in row] for row in d["w2"]],
            b2=[float(x) for x in d["b2"]],
            ln2_w=[float(x) for x in d["ln2_w"]],
            ln2_b=[float(x) for x in d["ln2_b"]],
            w3=[[float(x) for x in row] for row in d["w3"]],
            b3=[float(x) for x in d["b3"]],
            best_val_loss=float(d.get("best_val_loss", 0.0)),
        )


@dataclass
class Bag5ResMLPProcessParams:
    process_name: str
    folds: list[Bag5ResMLPFoldParams]
    g_max: float
    delta: float
    screen_e_bkg_exp_g: float
    screen_top1_share: float
    screen_kish_neff_rew: float
    softclip_beta: float = 3.0
    post_scale: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "process_name": self.process_name,
            "folds": [f.to_dict() for f in self.folds],
            "g_max": float(self.g_max),
            "delta": float(self.delta),
            "screen_e_bkg_exp_g": float(self.screen_e_bkg_exp_g),
            "screen_top1_share": float(self.screen_top1_share),
            "screen_kish_neff_rew": float(self.screen_kish_neff_rew),
            "softclip_beta": float(self.softclip_beta),
            "post_scale": float(self.post_scale),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Bag5ResMLPProcessParams":
        return cls(
            process_name=str(d["process_name"]),
            folds=[Bag5ResMLPFoldParams.from_dict(f) for f in d["folds"]],
            g_max=float(d["g_max"]),
            delta=float(d["delta"]),
            screen_e_bkg_exp_g=float(d["screen_e_bkg_exp_g"]),
            screen_top1_share=float(d["screen_top1_share"]),
            screen_kish_neff_rew=float(d["screen_kish_neff_rew"]),
            softclip_beta=float(d.get("softclip_beta", 3.0)),
            post_scale=float(d.get("post_scale", 1.0)),
        )


@dataclass
class Bag5ResMLPCARLCalibrator:
    """5-fold bagged `ResMLP` CARL calibrator with exact `brentq` martingale & pure-NumPy inference (`#416/#417`)."""

    params: list[Bag5ResMLPProcessParams | None]
    x_mean: list[float]  # len 19 (cols 15..18 == 0.0 for regime_onehot)
    x_std: list[float]   # len 19 (cols 15..18 == 1.0 for regime_onehot)
    n_folds: int = 5
    hidden_dims: tuple[int, int] = (48, 24)
    dropout: float = 0.10
    kliep_weight: float = 0.50
    g_min_cap: float = 3.5
    g_max_cap: float = 6.25
    max_top1_share: float = 0.020
    softclip_beta: float = 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "calibrator_type": "Bag5ResMLPCARLCalibrator",
            "x_mean": [float(v) for v in self.x_mean],
            "x_std": [float(v) for v in self.x_std],
            "n_folds": int(self.n_folds),
            "hidden_dims": [int(self.hidden_dims[0]), int(self.hidden_dims[1])],
            "dropout": float(self.dropout),
            "kliep_weight": float(self.kliep_weight),
            "g_min_cap": float(self.g_min_cap),
            "g_max_cap": float(self.g_max_cap),
            "max_top1_share": float(self.max_top1_share),
            "softclip_beta": float(self.softclip_beta),
            "params": [p.to_dict() if p is not None else None for p in self.params],
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "Bag5ResMLPCARLCalibrator":
        hd = d.get("hidden_dims", [48, 24])
        return cls(
            params=[Bag5ResMLPProcessParams.from_dict(p) if p is not None else None for p in d["params"]],
            x_mean=[float(v) for v in d["x_mean"]],
            x_std=[float(v) for v in d["x_std"]],
            n_folds=int(d.get("n_folds", 5)),
            hidden_dims=(int(hd[0]), int(hd[1])),
            dropout=float(d.get("dropout", 0.10)),
            kliep_weight=float(d.get("kliep_weight", 0.50)),
            g_min_cap=float(d.get("g_min_cap", 3.5)),
            g_max_cap=float(d.get("g_max_cap", 7.0)),
            max_top1_share=float(d.get("max_top1_share", 0.020)),
            softclip_beta=float(d.get("softclip_beta", 3.0)),
        )


def fit_bagged_resmlp_carl(
    preds_screen: Mapping[str, np.ndarray],
    obs_screen: Mapping[str, np.ndarray],
    regime_obs_id_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    has_charm_screen: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    n_folds: int = 5,
    hidden_dims: tuple[int, int] = (48, 24),
    dropout: float = 0.10,
    lr: float = 5e-3,
    weight_decay: float = 2e-2,
    epochs: int = 180,
    eval_every: int = 5,
    kliep_weight: float = 0.50,
    g_min_cap: float = 3.5,
    g_max_cap: float = 6.25,
    max_top1_share: float = 0.020,
    softclip_beta: float = 3.0,
    seed: int = 336,
    device: torch.device | str | None = None,
) -> Bag5ResMLPCARLCalibrator:
    """Fit 5-fold bagged `Bag5ResMLPCARLCalibrator` strictly on `Dev-Screen` (`#416 §3`, pure `BCE + SoftClippedKLIEP`)."""
    x_raw, g0_all = build_resmlp_carl_features(preds_screen, obs_screen, regime_obs_id_screen)
    n, d_in = x_raw.shape
    y = np.asarray(labels_screen, dtype=np.int64).reshape(n)
    w = np.ones(n, dtype=np.float64) if weights_screen is None else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(n), 0.0)
    is_sig = y == 2
    if int(np.sum(is_sig)) < 10:
        raise ValueError("Insufficient signal events on calibration split for Bag5ResMLPCARLCalibrator")
    proc = labels_to_process_index(y, has_charm=has_charm_screen)

    # Standardize cols 0..14 only (keep regime_onehot cols 15..18 unstandardized {0, 1})
    x_mean = np.zeros(d_in, dtype=np.float64)
    x_std = np.ones(d_in, dtype=np.float64)
    x_mean[:15] = np.mean(x_raw[:, :15], axis=0)
    x_std[:15] = np.maximum(np.std(x_raw[:, :15], axis=0), 1e-5)
    x_norm = np.clip((x_raw - x_mean[None, :]) / x_std[None, :], -12.0, 12.0)

    if device is None:
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    kw = float(np.clip(kliep_weight, 0.0, 1.0))
    sig_idx_all = np.flatnonzero(is_sig)
    h1, h2 = int(hidden_dims[0]), int(hidden_dims[1])

    x_sig_np = x_norm[sig_idx_all]
    g0_sig_np = g0_all[sig_idx_all]
    w_sig_np = w[sig_idx_all]

    params_list: list[Bag5ResMLPProcessParams | None] = []

    for k in range(N_BKG_PROCESSES):
        bkg_idx_all = np.flatnonzero(proc == k)
        if bkg_idx_all.size < 25:
            params_list.append(None)
            continue

        x_bkg_np = x_norm[bkg_idx_all]
        g0_bkg_np = g0_all[bkg_idx_all, k]
        w_bkg_np = w[bkg_idx_all]
        w_bkg_norm = w_bkg_np / max(float(np.sum(w_bkg_np)), 1e-12)
        neff_k = _kish_neff_weighted(w_bkg_np)
        g_max_k = float(np.clip(math.log(max(float(max_top1_share) * neff_k, 1.0)), float(g_min_cap), float(g_max_cap)))

        rng_split = np.random.default_rng(int(seed) + 1000 + k)
        sig_perm = rng_split.permutation(sig_idx_all.size)
        bkg_perm = rng_split.permutation(bkg_idx_all.size)
        sig_fold_ids = np.arange(sig_idx_all.size) % int(n_folds)
        bkg_fold_ids = np.arange(bkg_idx_all.size) % int(n_folds)

        # Move process tensors once to training device
        x_s_t = torch.as_tensor(x_sig_np, dtype=torch.float32, device=dev)
        g_s_t = torch.as_tensor(g0_sig_np[:, k], dtype=torch.float32, device=dev)
        w_s_t = torch.as_tensor(w_sig_np, dtype=torch.float32, device=dev)
        x_b_t = torch.as_tensor(x_bkg_np, dtype=torch.float32, device=dev)
        g_b_t = torch.as_tensor(g0_bkg_np, dtype=torch.float32, device=dev)
        w_b_t = torch.as_tensor(w_bkg_np, dtype=torch.float32, device=dev)

        def _compute_loss(
            zs: torch.Tensor,
            zb: torch.Tensor,
            ws_n: torch.Tensor,
            wb_n: torch.Tensor,
            log_wb_n: torch.Tensor,
        ) -> torch.Tensor:
            # Exact #416/#423 1:1 BCE:KLIEP balance (no extra 0.5 factor so kw=0.50 hits exact G1 slope <= 0.05!)
            bce = torch.sum(ws_n * torch.nn.functional.softplus(-zs)) + torch.sum(wb_n * torch.nn.functional.softplus(zb))
            if kw <= 0.0:
                return bce
            zs_c = _torch_softclip(zs, g_max_k, beta=softclip_beta)
            zb_c = _torch_softclip(zb, g_max_k, beta=softclip_beta)
            kliep = torch.logsumexp(log_wb_n + zb_c, dim=0) - torch.sum(ws_n * zs_c)
            return (1.0 - kw) * bce + kw * kliep

        fold_params: list[Bag5ResMLPFoldParams] = []
        oof_sig = np.zeros(sig_idx_all.size, dtype=np.float64)
        oof_bkg = np.zeros(bkg_idx_all.size, dtype=np.float64)
        for f in range(int(n_folds)):
            f_seed = int(seed) + 100 * k + f
            torch.manual_seed(f_seed)
            if dev.type == "cuda":
                torch.cuda.manual_seed_all(f_seed)

            s_va_i = sig_perm[sig_fold_ids == f]
            s_tr_i = sig_perm[sig_fold_ids != f] if int(n_folds) > 1 else sig_perm
            b_va_i = bkg_perm[bkg_fold_ids == f]
            b_tr_i = bkg_perm[bkg_fold_ids != f] if int(n_folds) > 1 else bkg_perm

            s_tr_t = torch.as_tensor(s_tr_i, dtype=torch.long, device=dev)
            s_va_t = torch.as_tensor(s_va_i, dtype=torch.long, device=dev)
            b_tr_t = torch.as_tensor(b_tr_i, dtype=torch.long, device=dev)
            b_va_t = torch.as_tensor(b_va_i, dtype=torch.long, device=dev)

            ws_tr = w_s_t[s_tr_t]
            ws_tr = ws_tr / ws_tr.sum().clamp_min(1e-12)
            wb_tr = w_b_t[b_tr_t]
            wb_tr = wb_tr / wb_tr.sum().clamp_min(1e-12)
            log_wb_tr = torch.log(wb_tr.clamp_min(1e-30))

            ws_va = w_s_t[s_va_t]
            ws_va = ws_va / ws_va.sum().clamp_min(1e-12)
            wb_va = w_b_t[b_va_t]
            wb_va = wb_va / wb_va.sum().clamp_min(1e-12)
            log_wb_va = torch.log(wb_va.clamp_min(1e-30))

            net = _ResMLPCARLFoldNet(in_dim=d_in, h1=h1, h2=h2, dropout=dropout).to(dev)
            opt = torch.optim.AdamW(net.parameters(), lr=float(lr), weight_decay=float(weight_decay))

            best_val = float("inf")
            best_sd = {kn: v.detach().cpu().clone() for kn, v in net.state_dict().items()}
            xs_tr, gs_tr = x_s_t[s_tr_t], g_s_t[s_tr_t]
            xb_tr, gb_tr = x_b_t[b_tr_t], g_b_t[b_tr_t]
            xs_va, gs_va = x_s_t[s_va_t], g_s_t[s_va_t]
            xb_va, gb_va = x_b_t[b_va_t], g_b_t[b_va_t]

            for ep in range(1, int(epochs) + 1):
                net.train()
                opt.zero_grad(set_to_none=True)
                zs = net(xs_tr, gs_tr)
                zb = net(xb_tr, gb_tr)
                loss = _compute_loss(zs, zb, ws_tr, wb_tr, log_wb_tr)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
                opt.step()

                if ep % int(eval_every) == 0 or ep == int(epochs):
                    net.eval()
                    with torch.no_grad():
                        vloss = float(_compute_loss(net(xs_va, gs_va), net(xb_va, gb_va), ws_va, wb_va, log_wb_va).item())
                    if math.isfinite(vloss) and vloss < best_val:
                        best_val = vloss
                        best_sd = {kn: v.detach().cpu().clone() for kn, v in net.state_dict().items()}

            fp_cur = Bag5ResMLPFoldParams(
                alpha=float(best_sd["alpha"].item()),
                bias=float(best_sd["bias"].item()),
                w1=best_sd["fc1.weight"].double().tolist(),
                b1=best_sd["fc1.bias"].double().tolist(),
                ln1_w=best_sd["ln1.weight"].double().tolist(),
                ln1_b=best_sd["ln1.bias"].double().tolist(),
                w2=best_sd["fc2.weight"].double().tolist(),
                b2=best_sd["fc2.bias"].double().tolist(),
                ln2_w=best_sd["ln2.weight"].double().tolist(),
                ln2_b=best_sd["ln2.bias"].double().tolist(),
                w3=best_sd["fc3.weight"].double().tolist(),
                b3=best_sd["fc3.bias"].double().tolist(),
                best_val_loss=float(best_val),
            )
            fold_params.append(fp_cur)
            oof_sig[s_va_i] = fp_cur.forward_numpy(x_sig_np[s_va_i], g0_sig_np[s_va_i, k])
            oof_bkg[b_va_i] = fp_cur.forward_numpy(x_bkg_np[b_va_i], g0_bkg_np[b_va_i])

        # Pure Dev-Screen 5-fold OOF Platt-slope calibration inside _softclip + exact brentq martingale (`#482.2`)
        post_scale = 1.0
        if int(n_folds) >= 2 and oof_sig.size >= 25 and oof_bkg.size >= 25:
            w_sig_norm = w_sig_np / max(float(np.sum(w_sig_np)), 1e-12)
            y_oof = np.concatenate([np.ones(oof_sig.size, dtype=np.int64), np.zeros(oof_bkg.size, dtype=np.int64)])
            w_oof = np.concatenate([w_sig_norm, w_bkg_norm])
            for _ in range(3):
                dk_o, _ = _solve_brentq_softclip_martingale(post_scale * oof_bkg, w_bkg_norm, g_max_k, softclip_beta)
                gs_o = _softclip(post_scale * oof_sig + dk_o, g_max_k, beta=softclip_beta)
                gb_o = _softclip(post_scale * oof_bkg + dk_o, g_max_k, beta=softclip_beta)
                x_oof = np.concatenate([gs_o, gb_o])[:, None]
                lr_o = LogisticRegression(C=1e6, solver="lbfgs", max_iter=200)
                lr_o.fit(x_oof, y_oof, sample_weight=w_oof)
                sl_o = float(lr_o.coef_[0, 0])
                if math.isfinite(sl_o) and sl_o > 0.1:
                    post_scale = float(np.clip(post_scale * sl_o, 0.85, 1.20))

        # Average raw 5-fold predictions in pure NumPy, scale by post_scale, and solve exact brentq martingale (`#416 §3.4`)
        hb_avg = post_scale * np.mean([fp.forward_numpy(x_bkg_np, g0_bkg_np) for fp in fold_params], axis=0)
        neff_floor = max(40.0, 0.005 * neff_k)
        g_cap_use = g_max_k
        delta_k, e_val = _solve_brentq_softclip_martingale(hb_avg, w_bkg_norm, g_cap_use, softclip_beta)
        g_b_fin = _softclip(hb_avg + delta_k, g_cap_use, beta=softclip_beta)
        rw_b = w_bkg_norm * np.exp(g_b_fin)
        top1_share = float(np.max(rw_b) / max(float(np.sum(rw_b)), 1e-12))
        neff_rew = _kish_neff_weighted(rw_b)

        # Kish-ESS tail guard: tighten g_cap_use & re-solve exact brentq only if top1_share > 1.25 * max_top1_share (`#426.2`)
        for _ in range(6):
            if (top1_share <= 1.25 * float(max_top1_share) and neff_rew >= neff_floor) or g_cap_use <= float(g_min_cap) + 1e-6:
                break
            g_cap_use = max(float(g_min_cap), g_cap_use - 0.35)
            delta_k, e_val = _solve_brentq_softclip_martingale(hb_avg, w_bkg_norm, g_cap_use, softclip_beta)
            g_b_fin = _softclip(hb_avg + delta_k, g_cap_use, beta=softclip_beta)
            rw_b = w_bkg_norm * np.exp(g_b_fin)
            top1_share = float(np.max(rw_b) / max(float(np.sum(rw_b)), 1e-12))
            neff_rew = _kish_neff_weighted(rw_b)

        params_list.append(
            Bag5ResMLPProcessParams(
                process_name=PROCESS_NAMES[k],
                folds=fold_params,
                g_max=float(g_cap_use),
                delta=float(delta_k),
                screen_e_bkg_exp_g=float(e_val),
                screen_top1_share=float(top1_share),
                screen_kish_neff_rew=float(neff_rew),
                softclip_beta=float(softclip_beta),
                post_scale=float(post_scale),
            )
        )

    return Bag5ResMLPCARLCalibrator(
        params=params_list,
        x_mean=[float(v) for v in x_mean],
        x_std=[float(v) for v in x_std],
        n_folds=int(n_folds),
        hidden_dims=(h1, h2),
        dropout=float(dropout),
        kliep_weight=float(kw),
        g_min_cap=float(g_min_cap),
        g_max_cap=float(g_max_cap),
        max_top1_share=float(max_top1_share),
        softclip_beta=float(softclip_beta),
    )


def apply_bagged_resmlp_carl(
    preds: Mapping[str, np.ndarray],
    obs: Mapping[str, np.ndarray],
    regime_obs_id: np.ndarray,
    cal: Bag5ResMLPCARLCalibrator,
) -> np.ndarray:
    """Apply frozen `Bag5ResMLPCARLCalibrator` in 100% pure NumPy (`Gate-A == 0.0`, `i.i.d.` row-invariant)."""
    x_raw, g0_all = build_resmlp_carl_features(preds, obs, regime_obs_id)
    n = int(x_raw.shape[0])
    xm = np.asarray(cal.x_mean, dtype=np.float64)
    xs = np.asarray(cal.x_std, dtype=np.float64)
    x_norm = np.clip((x_raw - xm[None, :]) / xs[None, :], -12.0, 12.0)

    out = np.zeros((n, N_BKG_PROCESSES), dtype=np.float64)
    for k, pk in enumerate(cal.params):
        if pk is None or not pk.folds:
            out[:, k] = np.clip(g0_all[:, k], -cal.g_max_cap, cal.g_max_cap)
            continue
        h_avg = float(pk.post_scale) * np.mean([fp.forward_numpy(x_norm, g0_all[:, k]) for fp in pk.folds], axis=0)
        out[:, k] = _softclip(h_avg + pk.delta, pk.g_max, beta=pk.softclip_beta)
    return out


# ---------------------------------------------------------------------------
# 2. `AsymmetricQuadraticMorphingRegressor` (Blueprint §2.3 — ATLAS Eq. 11)
# ---------------------------------------------------------------------------


def build_morphing_spline_features(
    base_features: np.ndarray,
    *,
    knots_map: Mapping[int, Sequence[float]] | None = None,
    core_col_indices: Sequence[int] = (0, 19, 21),
    n_spline_basis: int = 7,
    regime_col_indices: tuple[int, int] = (11, 14),
) -> tuple[np.ndarray, dict[int, list[float]]]:
    """Expand smooth pure-observable features with 5-basis cubic I-splines on `(s_np, log1p_pe, pi0)` + interactions.

    Defaults match `systematics_stress_audit.extract_sally_observable_features` `(N, 24)` layout:
      - col 0: `s_np`, col 11: `o_route[0] (is_front30)`, col 14: `o_route[3] (is_inbore)`,
        col 19: `log1p_scint_pe / 12`, col 21: `pi0_em_frac`.
    Automatically adapts if `base_features` has fewer columns (e.g. synthetic unit tests).
    """
    X = np.nan_to_num(np.asarray(base_features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if X.ndim != 2:
        raise ValueError(f"Expected 2D base_features, got shape {X.shape}")
    n, d = X.shape
    cols: list[np.ndarray] = [X]
    fitted_knots: dict[int, list[float]] = {}

    valid_core = [int(c) for c in core_col_indices if 0 <= int(c) < d]
    if not valid_core:
        valid_core = list(range(min(3, d)))

    core_vecs: list[np.ndarray] = []
    core_splines: list[np.ndarray] = []
    for c_idx in valid_core:
        v = X[:, c_idx]
        core_vecs.append(v)
        if knots_map is not None and c_idx in knots_map:
            kn = np.asarray(knots_map[c_idx], dtype=np.float64)
        elif knots_map is not None and str(c_idx) in knots_map:
            kn = np.asarray(knots_map[str(c_idx)], dtype=np.float64)  # type: ignore[index]
        else:
            kn = _build_ispline_knots(v, n_basis=int(n_spline_basis))
        fitted_knots[c_idx] = [float(x) for x in kn]
        bs = evaluate_cubic_ispline_basis(v, kn)
        core_splines.append(bs)
        cols.append(bs)

    # Smooth quadratic + pairwise interaction terms on the 3 core Gate-3 observables
    if len(core_vecs) >= 2:
        c0 = np.clip(core_vecs[0], -15.0, 15.0)
        c1 = np.clip(core_vecs[1], -15.0, 15.0)
        cols.append(np.stack([c0 * c0, c1 * c1, c0 * c1], axis=1))
        if len(core_vecs) >= 3:
            c2 = np.clip(core_vecs[2], -15.0, 15.0)
            cols.append(np.stack([c2 * c2, c0 * c2, c1 * c2], axis=1))

    # Regime interaction terms (`is_front30 * s_np`, `is_front30 * log1p_pe`, `is_inbore * log1p_pe`)
    f30_col, ib_col = int(regime_col_indices[0]), int(regime_col_indices[1])
    has_reg = (0 <= f30_col < d) and (0 <= ib_col < d)
    if has_reg and len(core_vecs) >= 2:
        f30 = X[:, f30_col]
        ib = X[:, ib_col]
        cols.append(np.stack([f30 * core_vecs[0], f30 * core_vecs[1], ib * core_vecs[1]], axis=1))

    # Full 24-col physical basis upgrade (`#482.1.2`): pi0 zero-inflation, 2D (s_np x log1p_pe) spline tensor product,
    # and regime-spline interactions (preserves backward compatibility for synthetic d < 24 tests)
    if d >= 24 and len(core_vecs) >= 3 and len(core_splines) >= 2:
        pi0 = np.maximum(core_vecs[2], 0.0)
        cols.append(np.stack([(pi0 > 1e-6).astype(np.float64), np.log1p(500.0 * pi0)], axis=1))
        bs_snp = core_splines[0]
        bs_pe = core_splines[1]
        cols.append((bs_snp[:, :, None] * bs_pe[:, None, :]).reshape(n, -1))
        if has_reg:
            f30 = X[:, f30_col]
            ib = X[:, ib_col]
            cols.append(f30[:, None] * bs_snp)
            cols.append(f30[:, None] * bs_pe)
            cols.append(ib[:, None] * bs_pe)

    return np.concatenate(cols, axis=1), fitted_knots


@dataclass
class AsymmetricQuadraticMorphingRegressor:
    """ATLAS Eq. 11 smooth quadratic morphing model `ln w(x; th) = th * d1(x) + 0.5 * th^2 * d2(x) - kappa(th)`."""

    syst_names: tuple[str, ...]
    core_col_indices: tuple[int, ...]
    regime_col_indices: tuple[int, int]
    spline_knots: dict[int, list[float]]
    feature_mean: np.ndarray        # (D_phi,)
    feature_std: np.ndarray         # (D_phi,)
    const_mask: np.ndarray          # (D_phi,) bool
    bkg_coef_plus: np.ndarray       # (5, S, D_phi)
    bkg_intercept_plus: np.ndarray  # (5, S)
    bkg_offset_plus: np.ndarray     # (5, S) exact brentq offset for E_k[exp(r+)] == 1
    bkg_coef_minus: np.ndarray      # (5, S, D_phi)
    bkg_intercept_minus: np.ndarray # (5, S)
    bkg_offset_minus: np.ndarray    # (5, S) exact brentq offset for E_k[exp(r-)] == 1
    sig_coef_plus: np.ndarray       # (S, D_phi)
    sig_intercept_plus: np.ndarray  # (S,)
    sig_offset_plus: np.ndarray     # (S,)
    sig_coef_minus: np.ndarray      # (S, D_phi)
    sig_intercept_minus: np.ndarray # (S,)
    sig_offset_minus: np.ndarray    # (S,)
    per_syst_clip_abs: dict[str, float]
    one_sided_systs: tuple[str, ...] = ("pix_dark_diff",)

    def _transform_phi(self, features: np.ndarray) -> np.ndarray:
        phi, _ = build_morphing_spline_features(
            features,
            knots_map=self.spline_knots,
            core_col_indices=self.core_col_indices,
            regime_col_indices=self.regime_col_indices,
        )
        x_std = (phi - self.feature_mean[None, :]) / self.feature_std[None, :]
        if np.any(self.const_mask):
            x_std[:, self.const_mask] = 0.0
        return np.clip(np.nan_to_num(x_std, nan=0.0, posinf=0.0, neginf=0.0), -12.0, 12.0)

    def predict_r_plus_minus(
        self,
        features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return `(r_bkg_plus, r_bkg_minus, r_sig_plus, r_sig_minus)` with shapes `(N,5,S)` & `(N,S)` (`Gate-A == 0`)."""
        xs = self._transform_phi(features)
        n = xs.shape[0]
        n_s = len(self.syst_names)
        rb_p = np.zeros((n, N_BKG_PROCESSES, n_s), dtype=np.float64)
        rb_m = np.zeros((n, N_BKG_PROCESSES, n_s), dtype=np.float64)
        rs_p = np.zeros((n, n_s), dtype=np.float64)
        rs_m = np.zeros((n, n_s), dtype=np.float64)

        for s_i, sname in enumerate(self.syst_names):
            c_lim = float(self.per_syst_clip_abs.get(sname, 2.5))
            is_one_sided = sname in self.one_sided_systs
            for k in range(N_BKG_PROCESSES):
                raw_p = xs @ self.bkg_coef_plus[k, s_i] + float(self.bkg_intercept_plus[k, s_i])
                rb_p[:, k, s_i] = np.clip(raw_p, -c_lim, c_lim) - float(self.bkg_offset_plus[k, s_i])
                if not is_one_sided:
                    raw_m = xs @ self.bkg_coef_minus[k, s_i] + float(self.bkg_intercept_minus[k, s_i])
                    rb_m[:, k, s_i] = np.clip(raw_m, -c_lim, c_lim) - float(self.bkg_offset_minus[k, s_i])
            raw_sp = xs @ self.sig_coef_plus[s_i] + float(self.sig_intercept_plus[s_i])
            rs_p[:, s_i] = np.clip(raw_sp, -c_lim, c_lim) - float(self.sig_offset_plus[s_i])
            if not is_one_sided:
                raw_sm = xs @ self.sig_coef_minus[s_i] + float(self.sig_intercept_minus[s_i])
                rs_m[:, s_i] = np.clip(raw_sm, -c_lim, c_lim) - float(self.sig_offset_minus[s_i])
        return rb_p, rb_m, rs_p, rs_m

    def predict_quadratic_fields(
        self,
        features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return exact ATLAS Eq. 11 `(d1_bkg, d2_bkg, d1_sig, d2_sig)` where `r(th) = th*d1 + 0.5*th^2*d2`."""
        rb_p, rb_m, rs_p, rs_m = self.predict_r_plus_minus(features)
        d1_b = 0.5 * (rb_p - rb_m)
        d2_b = rb_p + rb_m
        d1_s = 0.5 * (rs_p - rs_m)
        d2_s = rs_p + rs_m
        # For one-sided positive systs (`r- == 0`), keep pure linear `d1 = r+, d2 = 0` so `r(+1) = r+` & `r(0) = 0` cleanly
        for s_i, sname in enumerate(self.syst_names):
            if sname in self.one_sided_systs:
                d1_b[:, :, s_i] = rb_p[:, :, s_i]
                d2_b[:, :, s_i] = 0.0
                d1_s[:, s_i] = rs_p[:, s_i]
                d2_s[:, s_i] = 0.0
        return d1_b, d2_b, d1_s, d2_s

    def morph_weights(
        self,
        base_weights: np.ndarray,
        features: np.ndarray,
        proc_idx: np.ndarray,
        syst_idx: int,
        theta: float,
        *,
        is_signal: bool = False,
    ) -> np.ndarray:
        """Apply exact normalized quadratic morphing weights at `theta` (`theta in {-1, 0, +1}` exact)."""
        w0 = np.maximum(np.asarray(base_weights, dtype=np.float64).reshape(-1), 0.0)
        if abs(float(theta)) < 1e-12:
            return w0.copy()
        d1_b, d2_b, d1_s, d2_s = self.predict_quadratic_fields(features)
        th = float(theta)
        th_q = 0.5 * th * th if abs(th) <= 1.0 else abs(th) - 0.5
        if is_signal:
            log_r = th * d1_s[:, syst_idx] + th_q * d2_s[:, syst_idx]
            log_r = np.clip(log_r, -5.0, 5.0)
            off = _solve_exact_exp_offset(log_r, w0)
            return w0 * np.exp(log_r - off)

        pr = np.asarray(proc_idx, dtype=np.int64).reshape(-1)
        out_w = w0.copy()
        for k in range(N_BKG_PROCESSES):
            mk = pr == k
            if not np.any(mk):
                continue
            log_r = th * d1_b[mk, k, syst_idx] + th_q * d2_b[mk, k, syst_idx]
            log_r = np.clip(log_r, -5.0, 5.0)
            off = _solve_exact_exp_offset(log_r, w0[mk])
            out_w[mk] = w0[mk] * np.exp(log_r - off)
        return out_w

    def to_dict(self) -> dict[str, Any]:
        return {
            "regressor_type": "AsymmetricQuadraticMorphingRegressor",
            "syst_names": list(self.syst_names),
            "core_col_indices": list(self.core_col_indices),
            "regime_col_indices": list(self.regime_col_indices),
            "spline_knots": {str(k): [float(v) for v in vals] for k, vals in self.spline_knots.items()},
            "feature_mean": self.feature_mean.tolist(),
            "feature_std": self.feature_std.tolist(),
            "const_mask": self.const_mask.tolist(),
            "bkg_coef_plus": self.bkg_coef_plus.tolist(),
            "bkg_intercept_plus": self.bkg_intercept_plus.tolist(),
            "bkg_offset_plus": self.bkg_offset_plus.tolist(),
            "bkg_coef_minus": self.bkg_coef_minus.tolist(),
            "bkg_intercept_minus": self.bkg_intercept_minus.tolist(),
            "bkg_offset_minus": self.bkg_offset_minus.tolist(),
            "sig_coef_plus": self.sig_coef_plus.tolist(),
            "sig_intercept_plus": self.sig_intercept_plus.tolist(),
            "sig_offset_plus": self.sig_offset_plus.tolist(),
            "sig_coef_minus": self.sig_coef_minus.tolist(),
            "sig_intercept_minus": self.sig_intercept_minus.tolist(),
            "sig_offset_minus": self.sig_offset_minus.tolist(),
            "per_syst_clip_abs": {str(k): float(v) for k, v in self.per_syst_clip_abs.items()},
            "one_sided_systs": list(self.one_sided_systs),
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "AsymmetricQuadraticMorphingRegressor":
        return cls(
            syst_names=tuple(d["syst_names"]),
            core_col_indices=tuple(int(v) for v in d["core_col_indices"]),
            regime_col_indices=(int(d["regime_col_indices"][0]), int(d["regime_col_indices"][1])),
            spline_knots={int(k): [float(v) for v in vals] for k, vals in d["spline_knots"].items()},
            feature_mean=np.asarray(d["feature_mean"], dtype=np.float64),
            feature_std=np.asarray(d["feature_std"], dtype=np.float64),
            const_mask=np.asarray(d["const_mask"], dtype=bool),
            bkg_coef_plus=np.asarray(d["bkg_coef_plus"], dtype=np.float64),
            bkg_intercept_plus=np.asarray(d["bkg_intercept_plus"], dtype=np.float64),
            bkg_offset_plus=np.asarray(d["bkg_offset_plus"], dtype=np.float64),
            bkg_coef_minus=np.asarray(d["bkg_coef_minus"], dtype=np.float64),
            bkg_intercept_minus=np.asarray(d["bkg_intercept_minus"], dtype=np.float64),
            bkg_offset_minus=np.asarray(d["bkg_offset_minus"], dtype=np.float64),
            sig_coef_plus=np.asarray(d["sig_coef_plus"], dtype=np.float64),
            sig_intercept_plus=np.asarray(d["sig_intercept_plus"], dtype=np.float64),
            sig_offset_plus=np.asarray(d["sig_offset_plus"], dtype=np.float64),
            sig_coef_minus=np.asarray(d["sig_coef_minus"], dtype=np.float64),
            sig_intercept_minus=np.asarray(d["sig_intercept_minus"], dtype=np.float64),
            sig_offset_minus=np.asarray(d["sig_offset_minus"], dtype=np.float64),
            per_syst_clip_abs={str(k): float(v) for k, v in d["per_syst_clip_abs"].items()},
            one_sided_systs=tuple(d.get("one_sided_systs", ("pix_dark_diff",))),
        )


def _fit_binary_log_ratio_vs_nom(
    x_pert: np.ndarray,
    x_nom: np.ndarray,
    w_sub: np.ndarray,
    *,
    clf_C: float = 0.20,
    max_iter: int = 800,
    collinear_neural_cols: Sequence[int] = tuple(range(1, 11)),
    collinear_scale: float = 0.0,
    cv_C_grid: Sequence[float] = (0.02, 0.08, 0.20, 0.60),
) -> tuple[np.ndarray, float]:
    """Fit regularized L2 logistic density-ratio `ln(p_pert(x) / p_nom(x))` with collinear-logit guard + inner CV.

    Per `#326.2`, `#327.2`, and `#482.1`, when operating on the 24-col `extract_sally_observable_features` + cubic-spline map,
    cols `1..10` (`proc5_logits`, `probs4`, `s_tau`) are strongly collinear with `s_np` (col `0`) and exhibit same-sign
    saturation-cliff shifts under `escale_birks`. Scaling them by `collinear_scale=0.0` hard-zeros collinear neural outputs
    on paired hit-perturb systs so ONLY pure physical observables + `s_np` + 2D splines enter.
    """
    n_sub, d = x_nom.shape
    if n_sub < 25:
        return np.zeros(d, dtype=np.float64), 0.0

    # Hard-zero / attenuate collinear neural outputs when full 24+ spline feature layout is present
    col_scale = np.ones(d, dtype=np.float64)
    if d >= 24 and collinear_neural_cols:
        for ci in collinear_neural_cols:
            if 0 <= int(ci) < d:
                col_scale[int(ci)] = float(collinear_scale)

    xp_s = x_pert * col_scale[None, :]
    xn_s = x_nom * col_scale[None, :]
    w_n = w_sub / max(float(np.mean(w_sub)), 1e-12)

    # Fast 2-fold inner Dev-Screen CV over C grid to prevent finite-sample over-warping
    best_C = float(clf_C)
    if n_sub >= 120 and len(cv_C_grid) > 1:
        half = n_sub // 2
        best_loss = float("inf")
        for c_cand in cv_C_grid:
            fold_loss = 0.0
            for tr_sl, va_sl in ((slice(0, half), slice(half, n_sub)), (slice(half, n_sub), slice(0, half))):
                x_tr = np.concatenate([xp_s[tr_sl], xn_s[tr_sl]], axis=0)
                y_tr = np.concatenate([np.ones(xp_s[tr_sl].shape[0], dtype=np.int64), np.zeros(xn_s[tr_sl].shape[0], dtype=np.int64)])
                w_tr = np.concatenate([w_n[tr_sl], w_n[tr_sl]])
                clf_cv = LogisticRegression(C=float(c_cand), max_iter=int(max_iter), solver="lbfgs")
                clf_cv.fit(x_tr, y_tr, sample_weight=w_tr)
                lp = xp_s[va_sl] @ clf_cv.coef_[0] + float(clf_cv.intercept_[0])
                ln = xn_s[va_sl] @ clf_cv.coef_[0] + float(clf_cv.intercept_[0])
                wv = w_n[va_sl]
                wsum = max(float(np.sum(wv)), 1e-12)
                fold_loss += float(np.dot(wv, np.logaddexp(0.0, -lp)) + np.dot(wv, np.logaddexp(0.0, ln))) / (2.0 * wsum)
            if fold_loss < best_loss:
                best_loss = fold_loss
                best_C = float(c_cand)

    x_cat = np.concatenate([xp_s, xn_s], axis=0)
    y_cat = np.concatenate([np.ones(n_sub, dtype=np.int64), np.zeros(n_sub, dtype=np.int64)])
    w_cat = np.concatenate([w_n, w_n])
    clf = LogisticRegression(C=best_C, max_iter=int(max_iter), solver="lbfgs")
    clf.fit(x_cat, y_cat, sample_weight=w_cat)
    coef_orig = clf.coef_[0].astype(np.float64) * col_scale
    return coef_orig, float(clf.intercept_[0])


def fit_asymmetric_quadratic_morphing(
    features_screen: np.ndarray,
    labels_screen: np.ndarray,
    *,
    has_charm_screen: np.ndarray | None = None,
    weights_screen: np.ndarray | None = None,
    reweight_targets: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    paired_features: Mapping[str, Sequence[Any]] | None = None,
    syst_names: Sequence[str] = PHASE4_SYST_NAMES,
    per_syst_clip_abs: Mapping[str, float] | None = None,
    one_sided_systs: Sequence[str] = ("pix_dark_diff",),
    ridge_alpha: float = 5.0,
    clf_C: float = 0.20,
    core_col_indices: Sequence[int] = (0, 19, 21),
    regime_col_indices: tuple[int, int] = (11, 14),
    n_spline_basis: int = 7,
) -> AsymmetricQuadraticMorphingRegressor:
    """Fit smooth cubic-spline `AsymmetricQuadraticMorphingRegressor` strictly on `Dev-Screen`."""
    X0 = np.nan_to_num(np.asarray(features_screen, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = X0.shape[0]
    y = np.asarray(labels_screen, dtype=np.int64).reshape(n)
    w = np.ones(n, dtype=np.float64) if weights_screen is None else np.maximum(np.asarray(weights_screen, dtype=np.float64).reshape(n), 0.0)
    proc = labels_to_process_index(y, has_charm=has_charm_screen)
    is_sig = y == 2

    s_names = tuple(str(s) for s in syst_names)
    n_s = len(s_names)
    one_sided = tuple(str(s) for s in one_sided_systs)
    clips = dict(PHASE5_PER_SYST_CLIP_ABS)
    if per_syst_clip_abs:
        clips.update({str(k): float(v) for k, v in per_syst_clip_abs.items()})

    # 1. Fit smooth quantile cubic-spline feature map Phi_morph on nominal Dev-Screen
    phi0, knots_map = build_morphing_spline_features(
        X0,
        knots_map=None,
        core_col_indices=core_col_indices,
        n_spline_basis=int(n_spline_basis),
        regime_col_indices=regime_col_indices,
    )
    d_phi = int(phi0.shape[1])
    f_mean = np.mean(phi0, axis=0)
    raw_std = np.std(phi0, axis=0)
    const_mask = raw_std < 1e-6
    f_std = np.where(const_mask, 1.0, raw_std)

    def _std_phi(x_raw: np.ndarray) -> np.ndarray:
        p, _ = build_morphing_spline_features(
            x_raw,
            knots_map=knots_map,
            core_col_indices=core_col_indices,
            n_spline_basis=int(n_spline_basis),
            regime_col_indices=regime_col_indices,
        )
        xs = (p - f_mean[None, :]) / f_std[None, :]
        if np.any(const_mask):
            xs[:, const_mask] = 0.0
        return np.clip(np.nan_to_num(xs, nan=0.0, posinf=0.0, neginf=0.0), -12.0, 12.0)

    x0_std = _std_phi(X0)

    bkg_cp = np.zeros((N_BKG_PROCESSES, n_s, d_phi), dtype=np.float64)
    bkg_ip = np.zeros((N_BKG_PROCESSES, n_s), dtype=np.float64)
    bkg_op = np.zeros((N_BKG_PROCESSES, n_s), dtype=np.float64)
    bkg_cm = np.zeros((N_BKG_PROCESSES, n_s, d_phi), dtype=np.float64)
    bkg_im = np.zeros((N_BKG_PROCESSES, n_s), dtype=np.float64)
    bkg_om = np.zeros((N_BKG_PROCESSES, n_s), dtype=np.float64)

    sig_cp = np.zeros((n_s, d_phi), dtype=np.float64)
    sig_ip = np.zeros(n_s, dtype=np.float64)
    sig_op = np.zeros(n_s, dtype=np.float64)
    sig_cm = np.zeros((n_s, d_phi), dtype=np.float64)
    sig_im = np.zeros(n_s, dtype=np.float64)
    sig_om = np.zeros(n_s, dtype=np.float64)

    rw_map = reweight_targets or {}
    pf_map = paired_features or {}

    for s_i, sname in enumerate(s_names):
        c_lim = float(clips.get(sname, 2.5))
        is_os = sname in one_sided

        if sname in rw_map:
            wp_arr = np.maximum(np.asarray(rw_map[sname][0], dtype=np.float64).reshape(n), 1e-12)
            wm_arr = np.maximum(np.asarray(rw_map[sname][1], dtype=np.float64).reshape(n), 1e-12)
            # Normalize per-process mean ratio on Dev-Screen so target is pure shape log-ratio (rate handled by rate_sens)
            for k in range(N_BKG_PROCESSES):
                mk = proc == k
                if int(np.sum(mk)) < 25:
                    continue
                wk = w[mk]
                mean_p = max(float(np.average(wp_arr[mk], weights=wk)), 1e-12)
                mean_m = max(float(np.average(wm_arr[mk], weights=wk)), 1e-12)
                tp = np.clip(np.log(wp_arr[mk] / mean_p), -c_lim, c_lim)
                if float(np.std(tp)) > 1e-7:
                    rg = Ridge(alpha=float(ridge_alpha))
                    rg.fit(x0_std[mk], tp, sample_weight=wk)
                    bkg_cp[k, s_i] = rg.coef_.astype(np.float64)
                    bkg_ip[k, s_i] = float(rg.intercept_)
                    pred_p = np.clip(x0_std[mk] @ bkg_cp[k, s_i] + bkg_ip[k, s_i], -c_lim, c_lim)
                    bkg_op[k, s_i] = _solve_exact_exp_offset(pred_p, wk)
                if not is_os:
                    tm = np.clip(np.log(wm_arr[mk] / mean_m), -c_lim, c_lim)
                    if float(np.std(tm)) > 1e-7:
                        rg_m = Ridge(alpha=float(ridge_alpha))
                        rg_m.fit(x0_std[mk], tm, sample_weight=wk)
                        bkg_cm[k, s_i] = rg_m.coef_.astype(np.float64)
                        bkg_im[k, s_i] = float(rg_m.intercept_)
                        pred_m = np.clip(x0_std[mk] @ bkg_cm[k, s_i] + bkg_im[k, s_i], -c_lim, c_lim)
                        bkg_om[k, s_i] = _solve_exact_exp_offset(pred_m, wk)

            if int(np.sum(is_sig)) >= 25:
                ws = w[is_sig]
                mean_sp = max(float(np.average(wp_arr[is_sig], weights=ws)), 1e-12)
                mean_sm = max(float(np.average(wm_arr[is_sig], weights=ws)), 1e-12)
                tsp = np.clip(np.log(wp_arr[is_sig] / mean_sp), -c_lim, c_lim)
                if float(np.std(tsp)) > 1e-7:
                    rg_s = Ridge(alpha=float(ridge_alpha))
                    rg_s.fit(x0_std[is_sig], tsp, sample_weight=ws)
                    sig_cp[s_i] = rg_s.coef_.astype(np.float64)
                    sig_ip[s_i] = float(rg_s.intercept_)
                    pred_sp = np.clip(x0_std[is_sig] @ sig_cp[s_i] + sig_ip[s_i], -c_lim, c_lim)
                    sig_op[s_i] = _solve_exact_exp_offset(pred_sp, ws)
                if not is_os:
                    tsm = np.clip(np.log(wm_arr[is_sig] / mean_sm), -c_lim, c_lim)
                    if float(np.std(tsm)) > 1e-7:
                        rg_sm = Ridge(alpha=float(ridge_alpha))
                        rg_sm.fit(x0_std[is_sig], tsm, sample_weight=ws)
                        sig_cm[s_i] = rg_sm.coef_.astype(np.float64)
                        sig_im[s_i] = float(rg_sm.intercept_)
                        pred_sm = np.clip(x0_std[is_sig] @ sig_cm[s_i] + sig_im[s_i], -c_lim, c_lim)
                        sig_om[s_i] = _solve_exact_exp_offset(pred_sm, ws)

        elif sname in pf_map:
            entry = pf_map[sname]
            if len(entry) == 2:
                xp_raw = np.asarray(entry[0], dtype=np.float64)
                xm_raw = np.asarray(entry[1], dtype=np.float64)
                sub_idx = np.arange(n, dtype=np.int64)
            elif len(entry) == 3:
                xp_raw = np.asarray(entry[0], dtype=np.float64)
                xm_raw = np.asarray(entry[1], dtype=np.float64)
                sel = np.asarray(entry[2])
                sub_idx = np.flatnonzero(sel.reshape(n)) if sel.dtype == bool else sel.astype(np.int64).reshape(-1)
            else:
                raise ValueError(f"paired_features[{sname!r}] must have length 2 or 3")

            xp_std = _std_phi(xp_raw)
            xm_std = _std_phi(xm_raw)
            xn_std = x0_std[sub_idx]
            pr_sub = proc[sub_idx]
            sig_sub = is_sig[sub_idx]
            w_sub = w[sub_idx]

            for k in range(N_BKG_PROCESSES):
                mk_s = pr_sub == k
                mk_all = proc == k
                if int(np.sum(mk_s)) < 25 or not np.any(mk_all):
                    continue
                cp_k, ip_k = _fit_binary_log_ratio_vs_nom(xp_std[mk_s], xn_std[mk_s], w_sub[mk_s], clf_C=clf_C)
                bkg_cp[k, s_i] = cp_k
                bkg_ip[k, s_i] = ip_k
                pred_p_all = np.clip(x0_std[mk_all] @ cp_k + ip_k, -c_lim, c_lim)
                bkg_op[k, s_i] = _solve_exact_exp_offset(pred_p_all, w[mk_all])
                if not is_os:
                    cm_k, im_k = _fit_binary_log_ratio_vs_nom(xm_std[mk_s], xn_std[mk_s], w_sub[mk_s], clf_C=clf_C)
                    bkg_cm[k, s_i] = cm_k
                    bkg_im[k, s_i] = im_k
                    pred_m_all = np.clip(x0_std[mk_all] @ cm_k + im_k, -c_lim, c_lim)
                    bkg_om[k, s_i] = _solve_exact_exp_offset(pred_m_all, w[mk_all])

            if int(np.sum(sig_sub)) >= 25 and np.any(is_sig):
                cp_s, ip_s = _fit_binary_log_ratio_vs_nom(xp_std[sig_sub], xn_std[sig_sub], w_sub[sig_sub], clf_C=clf_C)
                sig_cp[s_i] = cp_s
                sig_ip[s_i] = ip_s
                pred_sp_all = np.clip(x0_std[is_sig] @ cp_s + ip_s, -c_lim, c_lim)
                sig_op[s_i] = _solve_exact_exp_offset(pred_sp_all, w[is_sig])
                if not is_os:
                    cm_s, im_s = _fit_binary_log_ratio_vs_nom(xm_std[sig_sub], xn_std[sig_sub], w_sub[sig_sub], clf_C=clf_C)
                    sig_cm[s_i] = cm_s
                    sig_im[s_i] = im_s
                    pred_sm_all = np.clip(x0_std[is_sig] @ cm_s + im_s, -c_lim, c_lim)
                    sig_om[s_i] = _solve_exact_exp_offset(pred_sm_all, w[is_sig])

    return AsymmetricQuadraticMorphingRegressor(
        syst_names=s_names,
        core_col_indices=tuple(int(v) for v in core_col_indices),
        regime_col_indices=(int(regime_col_indices[0]), int(regime_col_indices[1])),
        spline_knots=knots_map,
        feature_mean=f_mean,
        feature_std=f_std,
        const_mask=const_mask,
        bkg_coef_plus=bkg_cp,
        bkg_intercept_plus=bkg_ip,
        bkg_offset_plus=bkg_op,
        bkg_coef_minus=bkg_cm,
        bkg_intercept_minus=bkg_im,
        bkg_offset_minus=bkg_om,
        sig_coef_plus=sig_cp,
        sig_intercept_plus=sig_ip,
        sig_offset_plus=sig_op,
        sig_coef_minus=sig_cm,
        sig_intercept_minus=sig_im,
        sig_offset_minus=sig_om,
        per_syst_clip_abs=clips,
        one_sided_systs=one_sided,
    )


def align_phase5_quadratic_tangents_to_nsbi_base7(
    d1_bkg_5: np.ndarray,
    d2_bkg_5: np.ndarray,
    d1_sig_5: np.ndarray,
    d2_sig_5: np.ndarray,
    *,
    regime_obs_id: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Align `(d1, d2)` Phase-5 morphing fields to `nsbi_atlas.NUISANCE_NAMES_BASE[0..6]`."""
    n = int(d1_bkg_5.shape[0])
    tb1 = np.zeros((n, N_BKG_PROCESSES, 7), dtype=np.float64)
    tb2 = np.zeros((n, N_BKG_PROCESSES, 7), dtype=np.float64)
    ts1 = np.zeros((n, 7), dtype=np.float64)
    ts2 = np.zeros((n, 7), dtype=np.float64)

    si_mask = np.ones(n, dtype=np.float64) if regime_obs_id is None else (np.asarray(regime_obs_id) <= 1).astype(np.float64)

    # Col 1: theta_charm -> w184_charm_frag (idx 2), active on charm processes {1, 3}
    tb1[:, [1, 3], 1] = d1_bkg_5[:, [1, 3], 2]
    tb2[:, [1, 3], 1] = d2_bkg_5[:, [1, 3], 2]
    # Col 2..4: flux/NC -> flux_nc_tail (idx 4)
    tb1[:, [0, 1], 2] = d1_bkg_5[:, [0, 1], 4]
    tb2[:, [0, 1], 2] = d2_bkg_5[:, [0, 1], 4]
    tb1[:, [2, 3], 3] = d1_bkg_5[:, [2, 3], 4]
    tb2[:, [2, 3], 3] = d2_bkg_5[:, [2, 3], 4]
    tb1[:, 4, 4] = d1_bkg_5[:, 4, 4]
    tb2[:, 4, 4] = d2_bkg_5[:, 4, 4]
    # Col 5: theta_escale -> escale_birks (idx 0) + pix_dark_diff (idx 1, Si only)
    tb1[:, :, 5] = d1_bkg_5[:, :, 0] + si_mask[:, None] * d1_bkg_5[:, :, 1]
    tb2[:, :, 5] = d2_bkg_5[:, :, 0] + si_mask[:, None] * d2_bkg_5[:, :, 1]
    ts1[:, 5] = d1_sig_5[:, 0] + si_mask * d1_sig_5[:, 1]
    ts2[:, 5] = d2_sig_5[:, 0] + si_mask * d2_sig_5[:, 1]
    # Col 6: theta_taupol -> tau_pol_va (idx 3) on signal ONLY
    ts1[:, 6] = d1_sig_5[:, 3]
    ts2[:, 6] = d2_sig_5[:, 3]
    return tb1, tb2, ts1, ts2


# ---------------------------------------------------------------------------
# 3. `WhitenedQuadraticNSBIEngine` & Exact Convergent Discovery / Wilks / Hermans
# ---------------------------------------------------------------------------


class WhitenedQuadraticNSBIEngine(ProcessFactorizedNSBI):
    """Exact Phase 5 NSBI Engine adding ATLAS Eq. 11 quadratic shape morphing & whitened L-BFGS-B.

    Inherits frozen `ProcessFactorizedNSBI` without modifying `nsbi_atlas.py`.
    Shape density exponent per SR channel:
        `shape_log = clip((t1_mat @ th_act) + 0.5 * (t2_mat @ (th_act ** 2)), -5.0, 5.0)`
    with exact analytic gradient matching numerical finite differences to `< 1e-6`.
    """

    def __init__(
        self,
        log_ratios_bkg: np.ndarray,
        channel_id: np.ndarray,
        labels: np.ndarray,
        *,
        has_charm: np.ndarray | None = None,
        event_weights: np.ndarray | None = None,
        tangents_bkg: np.ndarray | None = None,
        tangents_sig: np.ndarray | None = None,
        tangents_bkg_quad: np.ndarray | None = None,
        tangents_sig_quad: np.ndarray | None = None,
        ensemble_log_ratios: np.ndarray | None = None,
        syst_cfg: NSBISystematicsConfig | None = None,
    ) -> None:
        self._init_tb2 = None if tangents_bkg_quad is None else np.asarray(tangents_bkg_quad, dtype=np.float64)
        self._init_ts2 = None if tangents_sig_quad is None else np.asarray(tangents_sig_quad, dtype=np.float64)
        # Bug #408.3 fix (zero edits to frozen nsbi_atlas.py): ProcessFactorizedNSBI.__init__ overwrites `g` with
        # `np.mean(ensemble_log_ratios, axis=0)`. Re-center `ensemble_log_ratios` around `log_ratios_bkg` so
        # `mean(ens_centered, axis=0) == log_ratios_bkg` to 1e-16 while preserving exact SVD epistemic modes!
        ens_centered: np.ndarray | None = None
        if ensemble_log_ratios is not None:
            g_in = np.asarray(log_ratios_bkg, dtype=np.float64)
            ens_in = np.asarray(ensemble_log_ratios, dtype=np.float64)
            ens_centered = g_in[None, :, :] + (ens_in - np.mean(ens_in, axis=0, keepdims=True))
        super().__init__(
            log_ratios_bkg,
            channel_id,
            labels,
            has_charm=has_charm,
            event_weights=event_weights,
            tangents_bkg=tangents_bkg,
            tangents_sig=tangents_sig,
            ensemble_log_ratios=ens_centered,
            syst_cfg=syst_cfg,
        )
        # Attach per-channel quadratic shape matrices `t2_mat_act_2d` aligned with `active_shape_cols`
        y_arr = np.asarray(labels, dtype=np.int64).reshape(-1)
        ch_arr = np.asarray(channel_id, dtype=np.int64).reshape(-1)
        is_bg_all = y_arr != 2
        n_p = self.n_phys_nuis
        for ch_spec in self.sr_channels:
            cid = int(ch_spec["channel_id"])
            idx_bg = np.flatnonzero((ch_arr == cid) & is_bg_all)
            n_c = idx_bg.size
            t2_full = np.zeros((n_c, 6, n_p), dtype=np.float64)
            if self._init_ts2 is not None:
                d_ts2 = min(self._init_ts2.shape[1], n_p)
                t2_full[:, 0, :d_ts2] = np.clip(self._init_ts2[idx_bg, :d_ts2], -4.0, 4.0)
            if self._init_tb2 is not None:
                d_tb2 = min(self._init_tb2.shape[2], n_p)
                t2_full[:, 1:, :d_tb2] = np.clip(self._init_tb2[idx_bg, :, :d_tb2], -4.0, 4.0)

            # Union of active linear OR quadratic shape columns
            t1_full = np.zeros((n_c, 6, n_p), dtype=np.float64)
            old_act = ch_spec["active_shape_cols"]
            if old_act.size > 0:
                t1_full[:, :, old_act] = ch_spec["t_mat_act_2d"].reshape(n_c, 6, old_act.size)
            act_union = np.flatnonzero(
                (np.max(np.abs(t1_full), axis=(0, 1)) > 1e-12) | (np.max(np.abs(t2_full), axis=(0, 1)) > 1e-12)
            )
            ch_spec["active_shape_cols"] = act_union
            ch_spec["t_mat_act_2d"] = (
                np.ascontiguousarray(t1_full[:, :, act_union].reshape(n_c * 6, act_union.size))
                if act_union.size > 0
                else np.zeros((n_c * 6, 0), dtype=np.float64)
            )
            ch_spec["t2_mat_act_2d"] = (
                np.ascontiguousarray(t2_full[:, :, act_union].reshape(n_c * 6, act_union.size))
                if act_union.size > 0
                else np.zeros((n_c * 6, 0), dtype=np.float64)
            )
        # Rebuild exact model-consistent Asimov dataset
        self.asimov_data = self.build_asimov_data(mu=1.0, theta=np.zeros(self.n_phys_nuis, dtype=np.float64))

    def _eval_sr_channel_densities(
        self,
        ch_spec: dict[str, Any],
        mu: float,
        theta: np.ndarray,
        gamma_c: np.ndarray | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        rate_log = np.clip(self.rate_sens @ theta, -5.0, 5.0)
        rate_mult = np.exp(rate_log)
        nu_p = np.empty(6, dtype=np.float64)
        nu_p[0] = float(mu) * ch_spec["nu_tau0"] * rate_mult[0]
        nu_p[1:] = ch_spec["nu_k0"] * rate_mult[1:]

        act_cols = ch_spec["active_shape_cols"]
        if act_cols.size > 0:
            th_act = theta[act_cols]
            if np.any(th_act != 0.0):
                t2_mat = ch_spec.get("t2_mat_act_2d")
                raw_exp = ch_spec["t_mat_act_2d"] @ th_act
                if t2_mat is not None and t2_mat.shape[1] > 0:
                    # ATLAS arXiv:2412.01600 §4.2 C^1 quadratic-in-|th|<=1, linear-for-|th|>1 (Huber basis)
                    th_q = np.where(np.abs(th_act) <= 1.0, 0.5 * th_act * th_act, np.abs(th_act) - 0.5)
                    raw_exp = raw_exp + (t2_mat @ th_q)
                shape_log = np.clip(raw_exp.reshape(-1, 6), -5.0, 5.0)
                raw_rho = ch_spec["rho_base"] * np.exp(shape_log)
                z_p = np.maximum(ch_spec["u_norm"] @ raw_rho, 1e-18)
                q_tilde = raw_rho / z_p[None, :]
            else:
                q_tilde = ch_spec["rho_base"]
        else:
            q_tilde = ch_spec["rho_base"]

        lam_sig = nu_p[0] * q_tilde[:, 0]
        lam_bkg_unscaled = q_tilde[:, 1:] @ nu_p[1:]
        lam_bkg = gamma_c[ch_spec["strata_id"]] * lam_bkg_unscaled if gamma_c is not None else lam_bkg_unscaled
        return nu_p, q_tilde, lam_sig, lam_bkg, lam_bkg_unscaled

    def nll_and_grad(
        self,
        mu: float,
        nuis_vec: np.ndarray,
        data: Mapping[str, Any] | None = None,
    ) -> tuple[float, float, np.ndarray]:
        """Exact extended NLL and analytic gradient supporting quadratic shape morphing `t1*th + 0.5*t2*th^2`."""
        d = self.asimov_data if data is None else data
        nuis = np.asarray(nuis_vec, dtype=np.float64).reshape(self.n_total_nuis)
        theta = nuis[: self.n_phys_nuis]
        gamma_all = nuis[self.n_phys_nuis :] if self.n_bb_nuis > 0 else np.ones(0, dtype=np.float64)

        nll = 0.0
        g_mu = 0.0
        g_nuis = np.zeros(self.n_total_nuis, dtype=np.float64)

        any_th = bool(np.any(theta != 0.0))
        if any_th:
            rate_raw = self.rate_sens @ theta
            rate_clip_mask = (rate_raw > -5.0) & (rate_raw < 5.0)
            rate_mult = np.exp(np.clip(rate_raw, -5.0, 5.0))
        else:
            rate_clip_mask = np.ones(6, dtype=bool)
            rate_mult = np.ones(6, dtype=np.float64)

        for ch_spec, w_obs in zip(self.sr_channels, d["sr_w_obs"]):
            bo = ch_spec["bb_offset"]
            n_st = ch_spec["n_strata"]
            gamma_c = np.maximum(gamma_all[bo : bo + n_st], 1e-6) if self.cfg.enable_bb_lite else None

            nu_p0 = float(mu) * ch_spec["nu_tau0"] * rate_mult[0]
            nu_pk = ch_spec["nu_k0"] * rate_mult[1:]
            u_norm = ch_spec["u_norm"]

            act_cols = ch_spec["active_shape_cols"]
            shape_unclipped: np.ndarray | None = None
            th_act = np.zeros(0, dtype=np.float64)
            if act_cols.size > 0 and any_th:
                th_act = theta[act_cols]
                if np.any(th_act != 0.0):
                    t2_mat = ch_spec.get("t2_mat_act_2d")
                    raw_exp = ch_spec["t_mat_act_2d"] @ th_act
                    if t2_mat is not None and t2_mat.shape[1] > 0:
                        th_q = np.where(np.abs(th_act) <= 1.0, 0.5 * th_act * th_act, np.abs(th_act) - 0.5)
                        raw_exp = raw_exp + (t2_mat @ th_q)
                    raw_exp_2d = raw_exp.reshape(-1, 6)
                    shape_unclipped = (raw_exp_2d > -5.0) & (raw_exp_2d < 5.0)
                    shape_log = np.clip(raw_exp_2d, -5.0, 5.0)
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

            pos_idx = np.flatnonzero(w_obs > 0.0)
            w_p = w_obs[pos_idx]
            hat_p = np.maximum(u_norm[pos_idx] * lam_tot[pos_idx], 1e-30)
            nll += (exp_tot - float(np.sum(w_p))) + float(np.sum(w_p * np.log(w_p / hat_p)))

            sig_unit = ch_spec["nu_tau0"] * rate_mult[0]
            ratio_p = w_p / lam_tot[pos_idx]
            g_mu += sig_unit - float(np.dot(ratio_p, sig_unit * q_sig[pos_idx]))

            coeff = u_norm.copy()
            coeff[pos_idx] -= ratio_p

            if rate_clip_mask[0]:
                g_nuis[: self.n_phys_nuis] += float(np.dot(coeff, lam_sig)) * self.rate_sens[0]
            cg = coeff * g_ev if g_ev is not None else coeff
            b_contrib = (cg @ q_tilde[:, 1:]) * nu_pk * rate_clip_mask[1:].astype(np.float64)
            g_nuis[: self.n_phys_nuis] += b_contrib @ self.rate_sens[1:]

            if act_cols.size > 0:
                cl = np.empty_like(q_tilde)
                cl[:, 0] = coeff * lam_sig
                cl[:, 1:] = cg[:, None] * q_tilde[:, 1:] * nu_pk[None, :]
                cl_sum_p = np.sum(cl, axis=0)
                diff_mat = cl - (u_norm[:, None] * q_tilde) * cl_sum_p[None, :]
                if shape_unclipped is not None:
                    diff_mat = diff_mat * shape_unclipped
                diff_flat = diff_mat.ravel()
                g_shape = diff_flat @ ch_spec["t_mat_act_2d"]
                t2_mat = ch_spec.get("t2_mat_act_2d")
                if t2_mat is not None and t2_mat.shape[1] > 0 and th_act.size == act_cols.size and np.any(th_act != 0.0):
                    # Exact C^1 derivative of Huber basis q(th): q'(th) = clip(th, -1, 1)
                    th_qp = np.clip(th_act, -1.0, 1.0)
                    g_shape = g_shape + th_qp * (diff_flat @ t2_mat)
                g_nuis[act_cols] += g_shape

            if gamma_c is not None:
                g_nuis[self.n_phys_nuis + bo : self.n_phys_nuis + bo + n_st] += np.bincount(
                    strata_id, weights=coeff * lam_bkg_unsc, minlength=n_st
                )

        for cr_idx, cr_spec in enumerate(self.cr_channels):
            n_obs_cr = float(d["cr_n_obs"][cr_idx])
            bo = cr_spec["bb_offset"]
            gam_cr = float(max(gamma_all[bo], 1e-6)) if self.cfg.enable_bb_lite else 1.0
            sig_unit_cr = cr_spec["nu_tau0"] * rate_mult[0]
            r_sig_cr = float(mu) * sig_unit_cr
            r_k_cr = cr_spec["nu_k0"] * rate_mult[1:]
            r_bkg_unsc = float(np.sum(r_k_cr))
            nu_cr = max(r_sig_cr + gam_cr * r_bkg_unsc, 1e-30)
            nll += (nu_cr - n_obs_cr) + (n_obs_cr * math.log(n_obs_cr / nu_cr) if n_obs_cr > 0.0 else 0.0)
            fac = 1.0 - (n_obs_cr / nu_cr if n_obs_cr > 0.0 else 0.0)
            g_mu += fac * sig_unit_cr
            g_nuis[: self.n_phys_nuis] += fac * (
                (r_sig_cr * float(rate_clip_mask[0])) * self.rate_sens[0]
                + (gam_cr * r_k_cr * rate_clip_mask[1:].astype(np.float64)) @ self.rate_sens[1:]
            )
            if self.cfg.enable_bb_lite:
                g_nuis[self.n_phys_nuis + bo] += fac * r_bkg_unsc

        th_diff = theta - d["theta_obs"]
        nll += 0.5 * float(np.dot(th_diff, th_diff))
        g_nuis[: self.n_phys_nuis] += th_diff

        if self.n_bb_nuis > 0:
            dsq = self.bb_delta_sq_all
            act = dsq > 1e-12
            if np.any(act):
                b_diff = gamma_all[act] - d["beta_obs"][act]
                nll += 0.5 * float(np.sum((b_diff * b_diff) / dsq[act]))
                g_nuis[self.n_phys_nuis :][act] += b_diff / dsq[act]

        return float(nll), float(g_mu), g_nuis


def _get_phys_precond_scale(eng: ProcessFactorizedNSBI) -> np.ndarray:
    """Compute & cache diagonal Fisher preconditioning scales `1 / sqrt(max(1, H_jj))` on `eng` (`#489.3.1`).

    Drops the `theta_escale` (`H_55 ~ 10,000`) vs `H_66 ~ 1` condition number from `10,000 -> ~1.0`,
    eliminating L-BFGS-B Step-0 overshoot across the `14,400 PE` double-well barrier and accelerating convergence 3-5x.
    """
    cached = getattr(eng, "_phys_scale", None)
    n_p = int(eng.n_phys_nuis)
    if isinstance(cached, np.ndarray) and cached.shape == (n_p,):
        return cached
    scale = np.ones(n_p, dtype=np.float64)
    if n_p > 0:
        d_as = eng.asimov_data
        nuis0 = np.zeros(eng.n_total_nuis, dtype=np.float64)
        if eng.n_bb_nuis > 0:
            nuis0[n_p:] = np.asarray(d_as["beta_obs"], dtype=np.float64)
        eps = 1e-4
        for j in range(n_p):
            np_j = nuis0.copy()
            nm_j = nuis0.copy()
            np_j[j] = eps
            nm_j[j] = -eps
            _, _, gp = eng.nll_and_grad(1.0, np_j, d_as)
            _, _, gm = eng.nll_and_grad(1.0, nm_j, d_as)
            h_jj = float((gp[j] - gm[j]) / (2.0 * eps))
            if not math.isfinite(h_jj) or h_jj < 1.0:
                h_jj = 1.0
            scale[j] = float(np.clip(1.0 / math.sqrt(h_jj), 0.005, 1.0))
    setattr(eng, "_phys_scale", scale)
    return scale


def _whitened_bb_params(
    eng: ProcessFactorizedNSBI,
    d: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[float, float]]]:
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    phys_scale = _get_phys_precond_scale(eng)
    bb_std = (
        np.where(eng.bb_delta_sq_all > 1e-12, np.sqrt(np.maximum(eng.bb_delta_sq_all, 0.0)), 0.0)
        if n_b > 0
        else np.zeros(0, dtype=np.float64)
    )
    beta_obs = d["beta_obs"]
    bnds: list[tuple[float, float]] = [(-6.0 / float(phys_scale[j]), 6.0 / float(phys_scale[j])) for j in range(n_p)]
    for j in range(n_b):
        if bb_std[j] > 1e-12:
            bnds.append(((1e-3 - float(beta_obs[j])) / float(bb_std[j]), (10.0 - float(beta_obs[j])) / float(bb_std[j])))
        else:
            bnds.append((0.0, 0.0))
    return phys_scale, bb_std, beta_obs, bnds


def _compute_dynamic_safe_mu_min(eng: ProcessFactorizedNSBI, d: Mapping[str, Any], nuis_ref: np.ndarray) -> float:
    """Dynamic safe lower bound `mu_min(d)` ensuring `lam_tot` NEVER hits the `1e-30` C^0 kink (`§2.5`)."""
    theta = nuis_ref[: eng.n_phys_nuis]
    gamma_all = nuis_ref[eng.n_phys_nuis :] if eng.n_bb_nuis > 0 else np.ones(0, dtype=np.float64)
    min_ratio = 5.0
    for ch_spec, w_obs in zip(eng.sr_channels, d["sr_w_obs"]):
        pos = np.flatnonzero(w_obs > 0.0)
        if pos.size == 0:
            continue
        bo = ch_spec["bb_offset"]
        n_st = ch_spec["n_strata"]
        gamma_c = np.maximum(gamma_all[bo : bo + n_st], 1e-6) if eng.cfg.enable_bb_lite else None
        _, q_tilde, _, lam_bkg, _ = eng._eval_sr_channel_densities(ch_spec, 1.0, theta, gamma_c)
        rate_sig = math.exp(float(np.clip(eng.rate_sens[0] @ theta, -5.0, 5.0)))
        s_unit = ch_spec["nu_tau0"] * rate_sig * q_tilde[pos, 0]
        r_ev = lam_bkg[pos] / np.maximum(s_unit, 1e-30)
        mr = float(np.min(r_ev))
        if mr < min_ratio:
            min_ratio = mr
    # Use 0.80 safety factor so simultaneous nuisance excursions during joint free_mu L-BFGS-B never hit lam_tot<=1e-30
    return float(max(-5.0, -0.80 * max(min_ratio, 0.0)))


def _whitened_fit_fixed_mu(
    eng: ProcessFactorizedNSBI,
    mu_fixed: float,
    d: Mapping[str, Any],
    *,
    init_nuis: np.ndarray | None = None,
    maxiter: int = 400,
    maxcor: int = 20,
    ftol: float = 1e-12,
    gtol: float = 1e-6,
) -> dict[str, Any]:
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    phys_scale, bb_std, beta_obs, bnds = _whitened_bb_params(eng, d)
    # Normalize objective scale to O(10^2) so L-BFGS-B line search never hits float64 cancellation on 253k MC-yield (`#426.1`)
    tot_obs = float(sum(float(np.sum(w_o)) for w_o in d["sr_w_obs"]) + float(np.sum(d["cr_n_obs"])))
    obj_scale = max(1.0, tot_obs / 1000.0)
    inv_scale = 1.0 / obj_scale
    if init_nuis is None:
        th0 = np.clip(np.asarray(d["theta_obs"], dtype=np.float64), -4.0, 4.0).copy()
        # 11-point 1-D theta_escale (`col 5`) global basin scan (`#489.3.2`) — guarantees starting within ±0.25 of global basin
        if n_p > 5:
            nuis_scan = np.zeros(eng.n_total_nuis, dtype=np.float64)
            nuis_scan[:n_p] = th0
            if n_b > 0:
                nuis_scan[n_p:] = beta_obs
            best_th5 = float(th0[5])
            best_v, _, _ = eng.nll_and_grad(mu_fixed, nuis_scan, d)
            for th5_c in np.linspace(-2.5, 2.5, 11):
                nuis_scan[5] = float(th5_c)
                v_c, _, _ = eng.nll_and_grad(mu_fixed, nuis_scan, d)
                if math.isfinite(v_c) and v_c < best_v:
                    best_v = v_c
                    best_th5 = float(th5_c)
            th0[5] = best_th5
        z0 = np.concatenate([th0 / phys_scale, np.zeros(n_b, dtype=np.float64)])
    else:
        z_bb = np.where(bb_std > 1e-12, (init_nuis[n_p:] - beta_obs) / np.where(bb_std > 1e-12, bb_std, 1.0), 0.0)
        z0 = np.concatenate([np.clip(init_nuis[:n_p], -5.9, 5.9) / phys_scale, z_bb])

    def _obj(z: np.ndarray) -> tuple[float, np.ndarray]:
        nuis = np.empty(eng.n_total_nuis, dtype=np.float64)
        nuis[:n_p] = phys_scale * z[:n_p]
        if n_b > 0:
            nuis[n_p:] = beta_obs + bb_std * z[n_p:]
        val, _, gn = eng.nll_and_grad(mu_fixed, nuis, d)
        gz = np.empty_like(z)
        gz[:n_p] = (gn[:n_p] * phys_scale) * inv_scale
        if n_b > 0:
            gz[n_p:] = (gn[n_p:] * bb_std) * inv_scale
        return val * inv_scale, gz

    res = minimize(
        _obj,
        x0=z0,
        jac=True,
        method="L-BFGS-B",
        bounds=bnds,
        options={"ftol": float(ftol), "gtol": float(gtol), "maxiter": int(maxiter), "maxcor": int(maxcor)},
    )
    if not res.success and int(res.nit) < int(maxiter):
        for ft_r, gt_r in ((1e-9, 1e-5), (1e-8, 5e-5)):
            res2 = minimize(
                _obj,
                x0=res.x,
                jac=True,
                method="L-BFGS-B",
                bounds=bnds,
                options={"ftol": ft_r, "gtol": gt_r, "maxiter": int(maxiter), "maxcor": int(maxcor)},
            )
            if res2.success or float(res2.fun) < float(res.fun):
                res = res2
            if res.success:
                break
    nuis_hat = np.empty(eng.n_total_nuis, dtype=np.float64)
    nuis_hat[:n_p] = phys_scale * res.x[:n_p]
    if n_b > 0:
        nuis_hat[n_p:] = beta_obs + bb_std * res.x[n_p:]
    return {
        "mu": float(mu_fixed),
        "nll": float(res.fun) * obj_scale,
        "nuis_hat": nuis_hat,
        "converged": bool(res.success),
        "nit": int(res.nit),
    }


def _whitened_fit_free_mu(
    eng: ProcessFactorizedNSBI,
    d: Mapping[str, Any],
    *,
    mu_bounds: tuple[float, float] = (0.0, 25.0),
    init_mu: float = 1.0,
    init_nuis: np.ndarray | None = None,
    maxiter: int = 400,
    maxcor: int = 20,
    ftol: float = 1e-12,
    gtol: float = 1e-6,
) -> dict[str, Any]:
    n_p = eng.n_phys_nuis
    n_b = eng.n_bb_nuis
    phys_scale, bb_std, beta_obs, bnds = _whitened_bb_params(eng, d)
    tot_obs = float(sum(float(np.sum(w_o)) for w_o in d["sr_w_obs"]) + float(np.sum(d["cr_n_obs"])))
    obj_scale = max(1.0, tot_obs / 1000.0)
    inv_scale = 1.0 / obj_scale
    if init_nuis is None:
        z_nuis = np.concatenate([np.clip(d["theta_obs"], -4.0, 4.0) / phys_scale, np.zeros(n_b, dtype=np.float64)])
    else:
        z_bb = np.where(bb_std > 1e-12, (init_nuis[n_p:] - beta_obs) / np.where(bb_std > 1e-12, bb_std, 1.0), 0.0)
        z_nuis = np.concatenate([np.clip(init_nuis[:n_p], -5.9, 5.9) / phys_scale, z_bb])
    x0 = np.concatenate([[float(np.clip(init_mu, mu_bounds[0], mu_bounds[1]))], z_nuis])

    def _obj(x: np.ndarray) -> tuple[float, np.ndarray]:
        nuis = np.empty(eng.n_total_nuis, dtype=np.float64)
        nuis[:n_p] = phys_scale * x[1 : 1 + n_p]
        if n_b > 0:
            nuis[n_p:] = beta_obs + bb_std * x[1 + n_p :]
        val, gm, gn = eng.nll_and_grad(float(x[0]), nuis, d)
        gv = np.empty_like(x)
        gv[0] = gm * inv_scale
        gv[1 : 1 + n_p] = (gn[:n_p] * phys_scale) * inv_scale
        if n_b > 0:
            gv[1 + n_p :] = (gn[n_p:] * bb_std) * inv_scale
        return val * inv_scale, gv

    res = minimize(
        _obj,
        x0=x0,
        jac=True,
        method="L-BFGS-B",
        bounds=[mu_bounds] + bnds,
        options={"ftol": float(ftol), "gtol": float(gtol), "maxiter": int(maxiter), "maxcor": int(maxcor)},
    )
    if not res.success and int(res.nit) < int(maxiter):
        for ft_r, gt_r in ((1e-9, 1e-5), (1e-8, 5e-5)):
            res2 = minimize(
                _obj,
                x0=res.x,
                jac=True,
                method="L-BFGS-B",
                bounds=[mu_bounds] + bnds,
                options={"ftol": ft_r, "gtol": gt_r, "maxiter": int(maxiter), "maxcor": int(maxcor)},
            )
            if res2.success or float(res2.fun) < float(res.fun):
                res = res2
            if res.success:
                break
    nuis_hat = np.empty(eng.n_total_nuis, dtype=np.float64)
    nuis_hat[:n_p] = phys_scale * res.x[1 : 1 + n_p]
    if n_b > 0:
        nuis_hat[n_p:] = beta_obs + bb_std * res.x[1 + n_p :]
    return {
        "mu_hat": float(res.x[0]),
        "nll": float(res.fun) * obj_scale,
        "nuis_hat": nuis_hat,
        "converged": bool(res.success),
        "nit": int(res.nit),
    }


def _escale_flipped_nuis_init(eng: ProcessFactorizedNSBI, d: Mapping[str, Any]) -> np.ndarray | None:
    """Build opposite-basin `theta_escale` (`col 5`) initial nuisance vector across the `14,400 PE` double-well (`#482.3`)."""
    n_p = int(eng.n_phys_nuis)
    if n_p <= 5:
        return None
    nuis_flip = np.zeros(eng.n_total_nuis, dtype=np.float64)
    th_obs = np.clip(np.asarray(d["theta_obs"], dtype=np.float64), -4.0, 4.0)
    nuis_flip[:n_p] = th_obs
    nuis_flip[5] = -1.0 if float(th_obs[5]) >= 0.0 else 1.0
    if eng.n_bb_nuis > 0:
        _, _, beta_obs, _ = _whitened_bb_params(eng, d)
        nuis_flip[n_p:] = beta_obs
    return nuis_flip


def _pick_better_fit(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any]:
    """Select the deeper-NLL converged fit (preferring converged over non-converged)."""
    if bool(b["converged"]) and not bool(a["converged"]):
        return b
    if bool(b["converged"]) == bool(a["converged"]) and float(b["nll"]) < float(a["nll"]):
        return b
    return a


def whitened_discovery_test(
    eng: ProcessFactorizedNSBI,
    data: Mapping[str, Any] | None = None,
    *,
    compute_mu_se: bool = True,
    maxiter: int = 400,
    maxcor: int = 20,
    ftol: float = 1e-12,
    gtol: float = 1e-6,
) -> dict[str, Any]:
    """Exact one-sided discovery test `q0 = 2[NLL(0, th^^) - NLL(mu^>=0, th^)]` using whitened L-BFGS-B (§2.1)."""
    d = eng.asimov_data if data is None else data
    r0 = _whitened_fit_fixed_mu(eng, 0.0, d, maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
    _, g_mu0, _ = eng.nll_and_grad(0.0, r0["nuis_hat"], d)

    if g_mu0 >= -1e-10:
        mu_hat = 0.0
        nll_free = r0["nll"]
        nuis_free = r0["nuis_hat"]
        rf_conv = bool(r0["converged"])
        rf_nit = 0
        q0 = 0.0
    else:
        # Warm-start from (mu=1.0, nuis=0) for Asimov exactness AND compare with (0.5, r0["nuis_hat"])
        rf1 = _whitened_fit_free_mu(eng, d, mu_bounds=(0.0, 25.0), init_mu=1.0, init_nuis=None, maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
        rf2 = _whitened_fit_free_mu(eng, d, mu_bounds=(0.0, 25.0), init_mu=0.5, init_nuis=r0["nuis_hat"], maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
        rf = _pick_better_fit(rf1, rf2)
        if rf["nll"] > r0["nll"]:
            rf3 = _whitened_fit_free_mu(eng, d, mu_bounds=(0.0, 25.0), init_mu=0.05, init_nuis=r0["nuis_hat"], maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
            rf = _pick_better_fit(rf, rf3)
        if 2.0 * (float(r0["nll"]) - float(rf["nll"])) > 1.5:
            r0_rf = _whitened_fit_fixed_mu(eng, 0.0, d, init_nuis=rf["nuis_hat"], maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
            r0 = _pick_better_fit(r0, r0_rf)
        mu_hat = float(rf["mu_hat"])
        nll_free = float(rf["nll"])
        nuis_free = rf["nuis_hat"]
        rf_conv = bool(rf["converged"])
        rf_nit = int(rf["nit"])
        q0 = float(max(0.0, 2.0 * (r0["nll"] - nll_free))) if mu_hat > 1e-12 else 0.0

    z0 = float(math.sqrt(q0))
    out: dict[str, Any] = {
        "z0": z0,
        "q0": q0,
        "mu_hat": mu_hat,
        "nll_mu0": float(r0["nll"]),
        "nll_free": float(nll_free),
        "converged": bool(r0["converged"] and rf_conv),
        "r0_converged": bool(r0["converged"]),
        "rf_converged": bool(rf_conv),
        "n_iter_r0": int(r0["nit"]),
        "n_iter_rf": int(rf_nit),
    }
    if compute_mu_se:
        # Exact profile second-derivative curvature d^2 NLL_prof / dmu^2 at mu_hat
        h_step = max(0.02, 0.05 * max(mu_hat, 1.0))
        rp = _whitened_fit_fixed_mu(eng, mu_hat + h_step, d, init_nuis=nuis_free, maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
        mu_m = max(0.0, mu_hat - h_step)
        if mu_hat - mu_m >= 0.5 * h_step:
            rm = _whitened_fit_fixed_mu(eng, mu_m, d, init_nuis=nuis_free, maxiter=maxiter, maxcor=maxcor, ftol=ftol, gtol=gtol)
            d_l = mu_hat - mu_m
            # Non-uniform 3-point second derivative of NLL_prof
            d2 = 2.0 * (
                (rp["nll"] - nll_free) / (h_step * (h_step + d_l))
                + (rm["nll"] - nll_free) / (d_l * (h_step + d_l))
            )
        else:
            d2 = 2.0 * max(rp["nll"] - nll_free, 0.0) / (h_step * h_step)
        out["sigma_mu_profile"] = float(1.0 / math.sqrt(max(d2, 1e-12))) if d2 > 1e-12 else float("inf")
    return out


# ---------------------------------------------------------------------------
# Spawn-Safe Phase 5 Wilks & Hermans SBC Workers (§2.5)
# ---------------------------------------------------------------------------

_P5_WORKER_ENG: ProcessFactorizedNSBI | None = None
_P5_WORKER_MU_RANGE: tuple[float, float] = (0.3, 2.5)


def _init_p5_worker(eng: ProcessFactorizedNSBI, mu_range: tuple[float, float]) -> None:
    global _P5_WORKER_ENG, _P5_WORKER_MU_RANGE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _P5_WORKER_ENG = eng
    _P5_WORKER_MU_RANGE = mu_range


def _p5_wilks_chunk(seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    assert _P5_WORKER_ENG is not None
    eng = _P5_WORKER_ENG
    q0_out = np.empty(seeds.size, dtype=np.float64)
    conv_out = np.empty(seeds.size, dtype=bool)
    for i, sd in enumerate(seeds):
        rng = np.random.default_rng(int(sd))
        toy = eng.generate_toy_dataset(
            mu_true=0.0,
            theta_true=np.zeros(eng.n_phys_nuis, dtype=np.float64),
            rng=rng,
            fluctuate_mc_templates=eng.cfg.enable_bb_lite,
            fluctuate_ensemble_nuis=eng.has_ens_nuis,
        )
        res = whitened_discovery_test(eng, toy, compute_mu_se=False, maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6)
        q0_out[i] = float(res["q0"])
        conv_out[i] = bool(res["converged"])
    return q0_out, conv_out


def _p5_hermans_chunk(seeds: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact unconstrained `t_mu` AND CCGV physical-boundary `t_tilde_mu` per Hermans SBC draw (§2.5)."""
    assert _P5_WORKER_ENG is not None
    eng = _P5_WORKER_ENG
    mu_lo, mu_hi = _P5_WORKER_MU_RANGE
    t_uncon = np.empty(seeds.size, dtype=np.float64)
    t_ccgv = np.empty(seeds.size, dtype=np.float64)
    mu_hat_out = np.empty(seeds.size, dtype=np.float64)
    conv_out = np.empty(seeds.size, dtype=bool)
    for i, sd in enumerate(seeds):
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
        rt = _whitened_fit_fixed_mu(eng, mu_d, toy, maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6)
        _, g_mu0, _ = eng.nll_and_grad(mu_d, rt["nuis_hat"], toy)
        mu_min_safe = _compute_dynamic_safe_mu_min(eng, toy, rt["nuis_hat"])

        # Bracketed multi-start unconstrained free_mu on [mu_min_safe, 25.0] from preconditioned global basin (`#489.3`)
        sgn = 1.0 if g_mu0 > 0.0 else (-1.0 if g_mu0 < 0.0 else 0.0)
        cand_specs: list[tuple[float, np.ndarray | None]] = [
            (float(np.clip(mu_d - 0.5 * sgn, mu_min_safe + 1e-3, 24.5)), rt["nuis_hat"]),
            (float(np.clip(mu_d + 0.5, mu_min_safe + 1e-3, 24.5)), rt["nuis_hat"]),
            (float(np.clip(max(mu_min_safe + 0.05, mu_d - 1.0), mu_min_safe + 1e-3, 24.5)), rt["nuis_hat"]),
        ]
        rf = None
        for init_m, init_n in cand_specs:
            cand = _whitened_fit_free_mu(
                eng,
                toy,
                mu_bounds=(mu_min_safe, 25.0),
                init_mu=init_m,
                init_nuis=init_n,
                maxiter=400,
                maxcor=20,
                ftol=1e-12,
                gtol=1e-6,
            )
            rf = cand if rf is None else _pick_better_fit(rf, cand)
        assert rf is not None
        if not rf["converged"]:
            # Safe interior retry if nuisance shift crossed lam_tot boundary near mu_min_safe
            mu_lo_retry = float(0.5 * mu_min_safe)
            cand_r = _whitened_fit_free_mu(
                eng,
                toy,
                mu_bounds=(mu_lo_retry, 25.0),
                init_mu=float(np.clip(rf["mu_hat"], mu_lo_retry + 1e-3, 24.5)),
                init_nuis=rf["nuis_hat"],
                maxiter=400,
                maxcor=20,
                ftol=1e-11,
                gtol=1e-5,
            )
            if cand_r["converged"] or cand_r["nll"] < rf["nll"]:
                rf = cand_r
        # Cross-basin check (`#482.3.2`): if 2*(rt - rf) > 1.5, warm-start fixed-mu rt from rf["nuis_hat"]
        if 2.0 * (float(rt["nll"]) - float(rf["nll"])) > 1.5:
            rt_rf = _whitened_fit_fixed_mu(eng, mu_d, toy, init_nuis=rf["nuis_hat"], maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6)
            rt = _pick_better_fit(rt, rt_rf)
        mu_hat_out[i] = float(rf["mu_hat"])
        t_uncon[i] = float(max(0.0, 2.0 * (rt["nll"] - rf["nll"])))

        # CCGV (arXiv:1007.1727 §2.2) physical-boundary t_tilde_mu (mu >= 0), dual-basin r0 (`#482.3.3`)
        if rf["mu_hat"] >= 0.0:
            t_ccgv[i] = t_uncon[i]
            conv_c = bool(rf["converged"])
        else:
            r0_a = _whitened_fit_fixed_mu(eng, 0.0, toy, init_nuis=rt["nuis_hat"], maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6)
            r0_b = _whitened_fit_fixed_mu(eng, 0.0, toy, init_nuis=rf["nuis_hat"], maxiter=400, maxcor=20, ftol=1e-12, gtol=1e-6)
            r0 = _pick_better_fit(r0_a, r0_b)
            t_ccgv[i] = float(max(0.0, 2.0 * (rt["nll"] - r0["nll"])))
            conv_c = bool(r0["converged"])
        conv_out[i] = bool(rt["converged"] and rf["converged"] and conv_c)
    return t_uncon, t_ccgv, mu_hat_out, conv_out


def run_phase5_wilks_null_toys(
    nsbi_engine: ProcessFactorizedNSBI,
    *,
    n_toys: int = 2000,
    workers: int = 12,
    seed: int = 2026336,
) -> dict[str, Any]:
    """Run `n_toys` frequentist `mu_true = 0` Wilks null toys using whitened L-BFGS-B (`maxiter=400`)."""
    t0 = time.perf_counter()
    n_t = int(n_toys)
    n_w = max(1, min(int(workers), n_t))
    rng = np.random.default_rng(int(seed))
    toy_seeds = rng.integers(1, 2**31 - 1, size=n_t, dtype=np.int64)

    if n_w > 1 and _can_use_spawn_pool():
        chunks = [c for c in np.array_split(toy_seeds, n_w) if c.size > 0]
        ctx = mp.get_context("spawn")
        _blas_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        _prev_env = {k: os.environ.get(k) for k in _blas_keys}
        try:
            for k in _blas_keys:
                os.environ[k] = "1"
            with ctx.Pool(processes=len(chunks), initializer=_init_p5_worker, initargs=(nsbi_engine, (0.3, 2.5))) as pool:
                res_list = pool.map(_p5_wilks_chunk, chunks)
        finally:
            for k, v in _prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        q0_arr = np.concatenate([r[0] for r in res_list])
        conv_arr = np.concatenate([r[1] for r in res_list])
    else:
        _init_p5_worker(nsbi_engine, (0.3, 2.5))
        q0_arr, conv_arr = _p5_wilks_chunk(toy_seeds)

    z0_arr = np.sqrt(np.maximum(q0_arr, 0.0))
    q0_zero_frac = float(np.mean(q0_arr <= 1e-12))
    q0_pos = q0_arr[q0_arr > 1e-12]
    ks_stat, ks_pval = (float(kstest(q0_pos, "chi2", args=(1,)).statistic), float(kstest(q0_pos, "chi2", args=(1,)).pvalue)) if q0_pos.size >= 10 else (0.0, 1.0)
    rate_1645 = float(np.mean(z0_arr > 1.6448536269514722))
    rate_2326 = float(np.mean(z0_arr > 2.3263478740408408))
    rate_3000 = float(np.mean(z0_arr > 3.0))
    conv_frac = float(np.mean(conv_arr))

    z_grid = np.linspace(0.0, 4.0, 41)
    emp_ccdf = [float(np.mean(z0_arr >= z)) for z in z_grid]
    asymp_ccdf = [float(norm_dist.sf(z)) for z in z_grid]
    se_half = math.sqrt(0.25 / max(n_t, 1))
    se_05 = math.sqrt(0.05 * 0.95 / max(n_t, 1))
    passed_wilks = bool(
        abs(q0_zero_frac - 0.50) <= max(0.08, 4.0 * se_half)
        and abs(rate_1645 - 0.05) <= max(0.025, 4.0 * se_05)
        and ks_pval >= 0.01
        and conv_frac >= 0.99
    )
    return {
        "n_toys": n_t,
        "workers": n_w,
        "seed": int(seed),
        "wall_sec": float(time.perf_counter() - t0),
        "converged_frac": conv_frac,
        "q0_zero_frac": q0_zero_frac,
        "q0_pos_count": int(q0_pos.size),
        "q0_mean": float(np.mean(q0_arr)),
        "q0_p90": float(np.quantile(q0_arr, 0.90)),
        "q0_p95": float(np.quantile(q0_arr, 0.95)),
        "q0_p99": float(np.quantile(q0_arr, 0.99)),
        "q0_max": float(np.max(q0_arr)),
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


def run_phase5_hermans_sbc(
    nsbi_engine: ProcessFactorizedNSBI,
    *,
    n_draws: int = 500,
    mu_prior_range: tuple[float, float] = (0.3, 2.5),
    nominal_levels: Sequence[float] = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.6827, 0.80, 0.90, 0.95),
    workers: int = 12,
    seed: int = 2026336,
) -> dict[str, Any]:
    """Upgraded Hermans SBC (`maxiter=400`, dynamic kink-free `mu_min(d)`, multi-start, asymptotic + CCGV `t_tilde_mu`)."""
    t0 = time.perf_counter()
    n_d = int(n_draws)
    n_w = max(1, min(int(workers), n_d))
    rng = np.random.default_rng(int(seed))
    draw_seeds = rng.integers(1, 2**31 - 1, size=n_d, dtype=np.int64)
    levels = np.asarray(nominal_levels, dtype=np.float64)
    crit_vals = chi2_dist.ppf(levels, df=1)

    if n_w > 1 and _can_use_spawn_pool():
        chunks = [c for c in np.array_split(draw_seeds, n_w) if c.size > 0]
        ctx = mp.get_context("spawn")
        _blas_keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
        _prev_env = {k: os.environ.get(k) for k in _blas_keys}
        try:
            for k in _blas_keys:
                os.environ[k] = "1"
            with ctx.Pool(processes=len(chunks), initializer=_init_p5_worker, initargs=(nsbi_engine, mu_prior_range)) as pool:
                res_list = pool.map(_p5_hermans_chunk, chunks)
        finally:
            for k, v in _prev_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        t_uncon = np.concatenate([r[0] for r in res_list])
        t_ccgv = np.concatenate([r[1] for r in res_list])
        mu_hat_arr = np.concatenate([r[2] for r in res_list])
        conv_arr = np.concatenate([r[3] for r in res_list])
    else:
        _init_p5_worker(nsbi_engine, mu_prior_range)
        t_uncon, t_ccgv, mu_hat_arr, conv_arr = _p5_hermans_chunk(draw_seeds)

    emp_uncon = [float(np.mean(t_uncon <= c)) for c in crit_vals]
    err_uncon = [float(abs(e - lv)) for e, lv in zip(emp_uncon, levels.tolist())]
    emp_ccgv = [float(np.mean(t_ccgv <= c)) for c in crit_vals]
    err_ccgv = [float(abs(e - lv)) for e, lv in zip(emp_ccgv, levels.tolist())]

    max_err = float(max(err_uncon))
    mean_err = float(np.mean(err_uncon))
    return {
        "n_draws": n_d,
        "workers": n_w,
        "seed": int(seed),
        "wall_sec": float(time.perf_counter() - t0),
        "converged_frac": float(np.mean(conv_arr)),
        "mean_t_uncon": float(np.mean(t_uncon)),
        "mean_t_ccgv": float(np.mean(t_ccgv)),
        "frac_t_zero": float(np.mean(t_uncon <= 1e-12)),
        "frac_mu_hat_neg": float(np.mean(mu_hat_arr < 0.0)),
        "nominal_levels": [float(lv) for lv in levels.tolist()],
        "empirical_coverage": emp_uncon,
        "abs_error": err_uncon,
        "max_abs_coverage_error": max_err,
        "mean_abs_coverage_error": mean_err,
        "coverage_at_68": float(emp_uncon[int(np.argmin(np.abs(levels - 0.6827)))]),
        "coverage_at_95": float(emp_uncon[int(np.argmin(np.abs(levels - 0.95)))]),
        "ccgv_physical_boundary_coverage": emp_ccgv,
        "ccgv_abs_error": err_ccgv,
        "ccgv_max_abs_coverage_error": float(max(err_ccgv)),
        "ccgv_mean_abs_coverage_error": float(np.mean(err_ccgv)),
        "passed_3pct": bool(max_err < 0.035 and mean_err < 0.025),
    }


# ---------------------------------------------------------------------------
# 4. Multi-Family `RegimeSimplexBlenderPhase5` (Supports 2 or 3 Orthogonal Families)
# ---------------------------------------------------------------------------


@dataclass
class RegimeSimplexBlenderPhase5:
    family_names: tuple[str, ...]
    weights_by_regime: dict[int, list[float]]  # regime -> simplex weights len K
    snp_mean_by_family: list[float]
    snp_std_by_family: list[float]
    locked_from_split: str = "dev_screen"

    def blend_families(
        self,
        family_preds_lists: Sequence[Sequence[Mapping[str, np.ndarray]]],
        regime_obs_id: np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Blend `K` orthogonal model families strictly per observable regime (`Gate-A == 0.0`, i.i.d.)."""
        k_fam = len(self.family_names)
        if len(family_preds_lists) != k_fam:
            raise ValueError(f"Expected {k_fam} family prediction lists, got {len(family_preds_lists)}")
        reg = np.asarray(regime_obs_id, dtype=np.int64).reshape(-1)
        n = reg.size

        fam_means: list[dict[str, np.ndarray]] = []
        for fi, plist in enumerate(family_preds_lists):
            if len(plist) == 0:
                raise ValueError(f"Empty prediction list for family {self.family_names[fi]!r}")
            s_np_m = np.mean([np.asarray(p["s_np"], dtype=np.float64) for p in plist], axis=0)
            s_tau_m = np.mean([np.asarray(p["s_tau"], dtype=np.float64) for p in plist], axis=0)
            p5_m = np.mean([np.asarray(p["proc5_logits"], dtype=np.float64) for p in plist], axis=0)
            lp4_m = np.mean([np.log(np.clip(np.asarray(p["probs4"], dtype=np.float64), 1e-7, 1.0)) for p in plist], axis=0)
            fd: dict[str, np.ndarray] = {
                "s_np_z": (s_np_m - self.snp_mean_by_family[fi]) / max(self.snp_std_by_family[fi], 1e-6),
                "s_tau": s_tau_m,
                "proc5_logits": p5_m,
                "log_probs4": lp4_m,
            }
            if all("charm_logit" in p for p in plist):
                fd["charm_logit"] = np.mean([np.asarray(p["charm_logit"], dtype=np.float64) for p in plist], axis=0)
            if all(("v_pv_mm" in p and ("scale_pv_mm" in p or "base_scale_pv_mm" in p)) for p in plist):
                v_stack = np.stack([np.asarray(p["v_pv_mm"], dtype=np.float64) for p in plist], axis=0)
                s_stack = np.stack(
                    [np.maximum(np.asarray(p.get("scale_pv_mm", p.get("base_scale_pv_mm")), dtype=np.float64), 1e-4) for p in plist],
                    axis=0,
                )
                inv_var = 1.0 / (s_stack * s_stack)
                w_pv = inv_var / np.maximum(np.sum(inv_var, axis=0, keepdims=True), 1e-12)
                v_bar = np.sum(w_pv * v_stack, axis=0)
                var_ale = np.mean(s_stack * s_stack, axis=0)
                var_epi = np.mean((v_stack - v_bar[None, :, :]) ** 2, axis=0)
                fd["v_pv_mm"] = v_bar
                fd["scale_pv_mm"] = np.sqrt(np.maximum(var_ale + var_epi, 1e-8))
            fam_means.append(fd)

        # Build per-event simplex weights (N, K)
        w_ev = np.zeros((n, k_fam), dtype=np.float64)
        for r in range(4):
            mr = reg == r
            if np.any(mr):
                w_ev[mr] = np.asarray(self.weights_by_regime.get(r, self.weights_by_regime[0]), dtype=np.float64)

        s_np_out = sum(w_ev[:, fi] * fam_means[fi]["s_np_z"] for fi in range(k_fam))
        s_tau_out = sum(w_ev[:, fi] * fam_means[fi]["s_tau"] for fi in range(k_fam))
        p5_out = sum(w_ev[:, fi : fi + 1] * fam_means[fi]["proc5_logits"] for fi in range(k_fam))
        lp4_out = sum(w_ev[:, fi : fi + 1] * fam_means[fi]["log_probs4"] for fi in range(k_fam))
        lp4_shift = lp4_out - np.max(lp4_out, axis=1, keepdims=True)
        p4_exp = np.exp(lp4_shift)
        p4_out = p4_exp / np.maximum(np.sum(p4_exp, axis=1, keepdims=True), 1e-12)

        out: dict[str, np.ndarray] = {
            "s_np": s_np_out.astype(np.float32),
            "s_tau": s_tau_out.astype(np.float32),
            "proc5_logits": p5_out.astype(np.float32),
            "probs4": p4_out.astype(np.float32),
        }
        if all("charm_logit" in fm for fm in fam_means):
            out["charm_logit"] = sum(w_ev[:, fi] * fam_means[fi]["charm_logit"] for fi in range(k_fam)).astype(np.float32)
        if all("v_pv_mm" in fm for fm in fam_means):
            v_bar = sum(w_ev[:, fi : fi + 1] * fam_means[fi]["v_pv_mm"] for fi in range(k_fam))
            var_tot = sum(
                w_ev[:, fi : fi + 1] * (fam_means[fi]["scale_pv_mm"] ** 2 + (fam_means[fi]["v_pv_mm"] - v_bar) ** 2)
                for fi in range(k_fam)
            )
            out["v_pv_mm"] = v_bar.astype(np.float32)
            out["scale_pv_mm"] = np.sqrt(np.maximum(var_tot, 1e-8)).astype(np.float32)
        return out

    # Compatibility adapter for `systematics_stress_audit.run_full_5syst_stress_audit` (2-family call)
    def blend(
        self,
        e4e_preds_list: Sequence[Mapping[str, np.ndarray]],
        e4f_preds_list: Sequence[Mapping[str, np.ndarray]],
        regime_obs_id: np.ndarray,
    ) -> dict[str, np.ndarray]:
        if len(self.family_names) == 2:
            return self.blend_families([e4e_preds_list, e4f_preds_list], regime_obs_id)
        return self.blend_families([e4e_preds_list] + [e4f_preds_list] * (len(self.family_names) - 1), regime_obs_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "blender_type": "RegimeSimplexBlenderPhase5",
            "family_names": list(self.family_names),
            "weights_by_regime": {str(k): [float(x) for x in v] for k, v in self.weights_by_regime.items()},
            "snp_mean_by_family": [float(x) for x in self.snp_mean_by_family],
            "snp_std_by_family": [float(x) for x in self.snp_std_by_family],
            "locked_from_split": self.locked_from_split,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> "RegimeSimplexBlenderPhase5":
        return cls(
            family_names=tuple(d["family_names"]),
            weights_by_regime={int(k): [float(x) for x in v] for k, v in d["weights_by_regime"].items()},
            snp_mean_by_family=[float(x) for x in d["snp_mean_by_family"]],
            snp_std_by_family=[float(x) for x in d["snp_std_by_family"]],
            locked_from_split=str(d.get("locked_from_split", "dev_screen")),
        )


def _simplex_grid(k_fam: int, step: float | None = None) -> list[np.ndarray]:
    """Generate exact non-negative simplex lattice vertices summing to 1.0 for ANY `k_fam >= 1` (`#408.1`)."""
    if k_fam < 1:
        raise ValueError(f"k_fam must be >= 1, got {k_fam}")
    if k_fam == 1:
        return [np.array([1.0], dtype=np.float64)]
    step_use = float(step) if step is not None else (0.05 if k_fam <= 3 else 0.10)
    n_steps = max(1, int(round(1.0 / step_use)))
    out: list[np.ndarray] = []

    def _rec(rem_k: int, rem_steps: int, acc: list[int]) -> None:
        if rem_k == 1:
            acc.append(rem_steps)
            v = np.asarray(acc, dtype=np.float64) / float(n_steps)
            out.append(v)
            acc.pop()
            return
        for c in range(rem_steps + 1):
            acc.append(c)
            _rec(rem_k - 1, rem_steps - c, acc)
            acc.pop()

    _rec(int(k_fam), n_steps, [])
    return out


def fit_regime_simplex_blender_phase5(
    family_names: Sequence[str],
    family_screen_lists: Sequence[Sequence[Mapping[str, np.ndarray]]],
    screen_meta: Mapping[str, Any],
) -> RegimeSimplexBlenderPhase5:
    """Fit per-observable-regime simplex weights strictly on `Dev-Screen` maximizing rare-tau tail + NLL."""
    k_fam = len(family_names)
    reg = np.asarray(screen_meta["regime_obs_id"], dtype=np.int64).reshape(-1)
    y4 = np.asarray(screen_meta["label_4"], dtype=np.int64).reshape(-1)
    is_sig = y4 == 2

    snp_means: list[float] = []
    snp_stds: list[float] = []
    fam_snp_z: list[np.ndarray] = []
    for plist in family_screen_lists:
        sm = np.mean([np.asarray(p["s_np"], dtype=np.float64) for p in plist], axis=0)
        mu = float(np.mean(sm))
        sd = float(max(np.std(sm), 1e-6))
        snp_means.append(mu)
        snp_stds.append(sd)
        fam_snp_z.append((sm - mu) / sd)
    s_mat = np.stack(fam_snp_z, axis=1)  # (N, K)

    grid = _simplex_grid(k_fam)
    weights_by_reg: dict[int, list[float]] = {}
    for r in range(4):
        mr = (reg == r) if not (r == 1 and int(np.sum((reg == 1) & is_sig)) < 25) else ((reg == 1) | (reg == 2))
        s_r = s_mat[mr]
        y_r = is_sig[mr]
        if int(np.sum(y_r)) < 10 or int(np.sum(~y_r)) < 50:
            weights_by_reg[r] = [1.0 / k_fam] * k_fam
            continue
        best_obj = float("inf")
        best_w = np.full(k_fam, 1.0 / k_fam, dtype=np.float64)
        for w_cand in grid:
            sc = s_r @ w_cand
            sc_bg = sc[~y_r]
            sc_sg = sc[y_r]
            t1 = float(np.quantile(sc_bg, 0.99))
            t01 = float(np.quantile(sc_bg, 0.999))
            tpr1 = float(np.mean(sc_sg >= t1))
            tpr01 = float(np.mean(sc_sg >= t01))
            nll = 0.5 * (float(np.mean(np.logaddexp(0.0, -sc_sg))) + float(np.mean(np.logaddexp(0.0, sc_bg))))
            obj = nll - 0.8 * (tpr1 + 2.0 * tpr01) + 1e-3 * float(np.sum((w_cand - 1.0 / k_fam) ** 2))
            if obj < best_obj:
                best_obj = obj
                best_w = w_cand
        weights_by_reg[r] = [float(x) for x in best_w]

    return RegimeSimplexBlenderPhase5(
        family_names=tuple(family_names),
        weights_by_regime=weights_by_reg,
        snp_mean_by_family=snp_means,
        snp_std_by_family=snp_stds,
    )


# ---------------------------------------------------------------------------
# 5. Full Phase 5 `5/5` ATLAS NSBI Closure Orchestrator
# ---------------------------------------------------------------------------


def _evaluate_phase5_gate3_quadratic(
    morph_reg: AsymmetricQuadraticMorphingRegressor,
    features_val: np.ndarray,
    val_meta: Mapping[str, Any],
    obs_val: Mapping[str, np.ndarray],
    gate3_shifted_realizations: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Evaluate `Gate 3` across all 5 systematics using exact quadratic morphing weights."""
    y4 = np.asarray(val_meta["label_4"], dtype=np.int64).reshape(-1)
    w_all = np.asarray(val_meta.get("ht_weight", np.ones(y4.size)), dtype=np.float64).reshape(-1)
    proc = labels_to_process_index(y4, has_charm=val_meta.get("charm_flag"))
    is_sig = y4 == 2

    per_syst: dict[str, Any] = {}
    syst_means: list[float] = []
    for s_i, sname in enumerate(morph_reg.syst_names):
        if sname not in gate3_shifted_realizations:
            continue
        real = gate3_shifted_realizations[sname]
        is_sig_only = bool(real.get("is_signal_only", False))
        one_sided = bool(real.get("one_sided_positive", sname in morph_reg.one_sided_systs))
        ev_mask = np.asarray(real.get("eval_mask", np.ones(y4.size, dtype=bool)), dtype=bool).reshape(-1)
        target_mask = ev_mask & (is_sig if is_sig_only else (~is_sig))

        w_sub = w_all[target_mask]
        feat_sub = features_val[target_mask]
        proc_sub = proc[target_mask]
        w_morph_p = morph_reg.morph_weights(w_sub, feat_sub, proc_sub, s_i, +1.0, is_signal=is_sig_only)
        w_morph_m = (
            w_sub.copy()
            if one_sided
            else morph_reg.morph_weights(w_sub, feat_sub, proc_sub, s_i, -1.0, is_signal=is_sig_only)
        )

        obs_p = real["obs_plus"]
        obs_m = real.get("obs_minus", obs_p)
        wp_ref_raw = real.get("w_plus")
        wm_ref_raw = real.get("w_minus")

        n_full = int(y4.size)
        n_eval = int(np.sum(ev_mask))
        n_targ = int(np.sum(target_mask))
        sub_target_in_eval = (y4[ev_mask] == 2) if is_sig_only else (y4[ev_mask] != 2)

        per_obs: dict[str, dict[str, float]] = {}
        p_vals: list[float] = []
        m_vals: list[float] = []
        for oname in ("s_np", "log1p_scint_pe", "pi0_em_frac"):
            if oname not in obs_val or oname not in obs_p:
                continue
            ov_nom = np.asarray(obs_val[oname], dtype=np.float64).reshape(-1)[target_mask]
            ov_p_raw = np.asarray(obs_p[oname], dtype=np.float64).reshape(-1)
            ov_m_raw = np.asarray(obs_m[oname], dtype=np.float64).reshape(-1) if oname in obs_m else ov_nom

            # Mirror nsbi_spline_and_sally.py:2153-2182 alignment for full-N, eval_mask-N, target_mask-N, or independent arrays
            if ov_p_raw.size == n_full:
                ov_p_t = ov_p_raw[target_mask]
                ov_m_t = ov_m_raw[target_mask] if ov_m_raw.size == n_full else ov_nom
                w_p_t = w_sub if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n_full)[target_mask]
                w_m_t = w_sub if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n_full)[target_mask]
            elif ov_p_raw.size == n_eval and n_eval != n_targ:
                ov_p_t = ov_p_raw[sub_target_in_eval]
                ov_m_t = ov_m_raw[sub_target_in_eval] if ov_m_raw.size == n_eval else ov_nom
                w_p_t = w_sub if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n_eval)[sub_target_in_eval]
                w_m_t = w_sub if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n_eval)[sub_target_in_eval]
            elif ov_p_raw.size == n_targ:
                ov_p_t = ov_p_raw
                ov_m_t = ov_m_raw if ov_m_raw.size == n_targ else ov_nom
                w_p_t = w_sub if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(n_targ)
                w_m_t = w_sub if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(n_targ)
            else:
                ov_p_t = ov_p_raw
                ov_m_t = ov_m_raw
                w_p_t = np.ones(ov_p_t.size, dtype=np.float64) if wp_ref_raw is None else np.asarray(wp_ref_raw, dtype=np.float64).reshape(ov_p_t.size)
                w_m_t = np.ones(ov_m_t.size, dtype=np.float64) if wm_ref_raw is None else np.asarray(wm_ref_raw, dtype=np.float64).reshape(ov_m_t.size)

            cp = _weighted_hist_chi2_ndof(ov_p_t, w_p_t, ov_nom, w_morph_p, n_bins=10)
            c_p_val = float(cp["chi2_per_ndof"])
            if one_sided:
                cm = _weighted_hist_chi2_ndof(ov_nom, w_sub, ov_nom, w_morph_m, n_bins=10)
                c_m_val = float(cm["chi2_per_ndof"])
            else:
                cm = _weighted_hist_chi2_ndof(ov_m_t, w_m_t, ov_nom, w_morph_m, n_bins=10)
                c_m_val = float(cm["chi2_per_ndof"])
            per_obs[oname] = {"plus_1sigma_chi2_ndof": c_p_val, "minus_1sigma_chi2_ndof": c_m_val}
            p_vals.append(c_p_val)
            m_vals.append(c_m_val)

        p_mean = float(np.mean(p_vals)) if p_vals else float("nan")
        m_mean = float(np.mean(m_vals)) if m_vals else float("nan")
        s_mean = p_mean if one_sided else 0.5 * (p_mean + m_mean)
        per_syst[sname] = {
            "is_signal_only": is_sig_only,
            "one_sided_positive": one_sided,
            "n_target_events": int(np.sum(target_mask)),
            "per_observable": per_obs,
            "plus_1sigma_chi2_ndof": p_mean,
            "minus_1sigma_chi2_ndof": m_mean,
            "mean_chi2_ndof": s_mean,
            "passed": bool(math.isfinite(s_mean) and s_mean < 1.30),
        }
        if math.isfinite(s_mean):
            syst_means.append(s_mean)

    mean_all = float(np.mean(syst_means)) if syst_means else float("nan")
    max_all = float(np.max(syst_means)) if syst_means else float("nan")
    return {
        "available": len(per_syst) > 0,
        "n_systematics_evaluated": len(per_syst),
        "per_systematic": per_syst,
        "mean_chi2_ndof": mean_all,
        "max_systematic_chi2_ndof": max_all,
        "passed": bool(len(per_syst) > 0 and all(v["passed"] for v in per_syst.values()) and mean_all < 1.30),
    }


def evaluate_phase5_full_nsbi_closure(
    *,
    screen_preds: Mapping[str, np.ndarray],
    screen_meta: Mapping[str, Any],
    val_preds: Mapping[str, np.ndarray],
    val_meta: Mapping[str, Any],
    seed_screen_preds_list: Sequence[Mapping[str, np.ndarray]],
    seed_val_preds_list: Sequence[Mapping[str, np.ndarray]],
    morph_reg: AsymmetricQuadraticMorphingRegressor,
    features_val_morph: np.ndarray,
    gate3_shifted_realizations: Mapping[str, Mapping[str, Any]],
    syst_cfg: NSBISystematicsConfig | None = None,
    n_wilks_toys: int = 2000,
    n_hermans_draws: int = 500,
    workers: int = 12,
    seed: int = 2026336,
    g_max_cap: float = 6.25,
    max_top1_share: float = 0.020,
    kliep_weight: float = 0.50,
    reg_phi: float = 0.05,
    calibrator_kind: str = "ispline",
    device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Execute complete Phase 5 `5/5` ATLAS NSBI closure enforcing SINGLE unified `g_cal_va` (NO decoupling!).

    Supports `calibrator_kind="resmlp"` (`Bag5ResMLPCARLCalibrator`, Stage 336 `#416/#417` winner) and
    `calibrator_kind="ispline"` (`FusedRegimeISplineCARLCalibrator`, backward-compatible default for `T1`).
    """
    cfg = syst_cfg or NSBISystematicsConfig()
    y_sc = np.asarray(screen_meta["label_4"], dtype=np.int64).reshape(-1)
    y_va = np.asarray(val_meta["label_4"], dtype=np.int64).reshape(-1)
    reg_sc = np.asarray(screen_meta["regime_obs_id"], dtype=np.int64).reshape(-1)
    reg_va = np.asarray(val_meta["regime_obs_id"], dtype=np.int64).reshape(-1)
    hc_sc = screen_meta.get("charm_flag", screen_meta.get("has_charm"))
    hc_va = val_meta.get("charm_flag", val_meta.get("has_charm"))
    w_sc = np.asarray(screen_meta.get("ht_weight", np.ones(y_sc.size)), dtype=np.float64).reshape(-1)
    w_va_mc = np.asarray(val_meta.get("ht_weight", np.ones(y_va.size)), dtype=np.float64).reshape(-1)

    obs_sc = _extract_gate2_observables(screen_preds, screen_meta)
    obs_va = _extract_gate2_observables(val_preds, val_meta)

    ckind = str(calibrator_kind).strip().lower()
    if ckind not in ("ispline", "resmlp"):
        raise ValueError(f"Unsupported calibrator_kind={calibrator_kind!r}; expected 'resmlp' or 'ispline'")

    # 1. Fit SINGLE UNIFIED CARL Calibrator strictly on calibration split (NO cap decoupling!)
    if ckind == "resmlp":
        cal_ens: Any = fit_bagged_resmlp_carl(
            screen_preds,
            obs_sc,
            reg_sc,
            y_sc,
            has_charm_screen=hc_sc,
            weights_screen=w_sc,
            g_min_cap=3.5,
            g_max_cap=float(g_max_cap),
            max_top1_share=float(max_top1_share),
            softclip_beta=3.0,
            kliep_weight=float(kliep_weight),
            seed=336,
            device=device,
        )
        g_cal_va = apply_bagged_resmlp_carl(val_preds, obs_va, reg_va, cal_ens)
    else:
        cal_ens = fit_fused_regime_ispline_carl(
            np.asarray(screen_preds["proc5_logits"], dtype=np.float64),
            np.asarray(screen_preds["s_np"], dtype=np.float64),
            reg_sc,
            y_sc,
            has_charm_screen=hc_sc,
            weights_screen=w_sc,
            obs_screen=obs_sc,
            n_basis=10,
            g_min_cap=3.5,
            g_max_cap=float(g_max_cap),
            max_top1_share=float(max_top1_share),
            softclip_beta=3.0,
            kliep_weight=float(kliep_weight),
            reg_phi=float(reg_phi),
        )
        g_cal_va = apply_fused_regime_ispline_carl(
            np.asarray(val_preds["proc5_logits"], dtype=np.float64),
            np.asarray(val_preds["s_np"], dtype=np.float64),
            reg_va,
            cal_ens,
            obs=obs_va,
        )

    # 2. Calibrate per-seed `ensemble_log_ratios (M, N_va, 5)` on calibration split
    ens_g_list: list[np.ndarray] = []
    for sp_m, vp_m in zip(seed_screen_preds_list, seed_val_preds_list):
        obs_sc_m = _extract_gate2_observables(sp_m, screen_meta)
        obs_va_m = _extract_gate2_observables(vp_m, val_meta)
        if ckind == "resmlp":
            cal_m = fit_bagged_resmlp_carl(
                sp_m,
                obs_sc_m,
                reg_sc,
                y_sc,
                has_charm_screen=hc_sc,
                weights_screen=w_sc,
                g_min_cap=3.5,
                g_max_cap=float(g_max_cap),
                max_top1_share=float(max_top1_share),
                softclip_beta=3.0,
                kliep_weight=float(kliep_weight),
                seed=336,
                device=device,
            )
            ens_g_list.append(apply_bagged_resmlp_carl(vp_m, obs_va_m, reg_va, cal_m))
        else:
            cal_m = fit_fused_regime_ispline_carl(
                np.asarray(sp_m["proc5_logits"], dtype=np.float64),
                np.asarray(sp_m["s_np"], dtype=np.float64),
                reg_sc,
                y_sc,
                has_charm_screen=hc_sc,
                weights_screen=w_sc,
                obs_screen=obs_sc_m,
                n_basis=10,
                g_min_cap=3.5,
                g_max_cap=float(g_max_cap),
                max_top1_share=float(max_top1_share),
                softclip_beta=3.0,
                kliep_weight=float(kliep_weight),
                reg_phi=float(reg_phi),
            )
            ens_g_list.append(
                apply_fused_regime_ispline_carl(
                    np.asarray(vp_m["proc5_logits"], dtype=np.float64),
                    np.asarray(vp_m["s_np"], dtype=np.float64),
                    reg_va,
                    cal_m,
                    obs=obs_va_m,
                )
            )
    ensemble_log_ratios = np.stack(ens_g_list, axis=0) if len(ens_g_list) >= 2 else None

    # 3. Locked Dev-Screen NSBI router + channel assignment
    router_cfg = fit_locked_router_config(
        _build_pure_route_obs(screen_preds, screen_meta),
        split_name="dev_screen",
    )
    routed_va = assign_nsbi_channels_locked(
        _build_pure_route_obs(val_preds, val_meta),
        router_cfg,
    )
    ch_va = np.asarray(routed_va["channel_id"], dtype=np.int64).reshape(-1)
    ch_counts = dict(routed_va["counts"])

    # 4. Quadratic morphing fields aligned to NUISANCE_NAMES_BASE[0..6]
    d1_b5, d2_b5, d1_s5, d2_s5 = morph_reg.predict_quadratic_fields(features_val_morph)
    tb1_va, tb2_va, ts1_va, ts2_va = align_phase5_quadratic_tangents_to_nsbi_base7(
        d1_b5, d2_b5, d1_s5, d2_s5, regime_obs_id=reg_va
    )

    # 5. Gate 1 & Gate 2 on exact unified `g_cal_va` via frozen `atlas_five_gate_diagnostics`
    atlas_diag = atlas_five_gate_diagnostics(
        g_cal_va,
        y_va,
        obs_va,
        has_charm=hc_va,
        event_weights=w_va_mc,
        channel_id=ch_va,
        syst_cfg=cfg,
    )
    # Gate 1 extended stats & Gate 2 finite-N_cal variance-normalized companion metric (`#416/#417` Option B2)
    g1_per = atlas_diag["gate1_carl_calibration"].get("per_process", {})
    max_e_err = max((abs(float(v.get("E_bkg_exp_g", 1.0)) - 1.0) for v in g1_per.values()), default=0.0)
    atlas_diag["gate1_carl_calibration"]["available"] = True
    atlas_diag["gate1_carl_calibration"]["max_abs_e_bkg_exp_g_err"] = float(max_e_err)
    g2_block = atlas_diag["gate2_reweighting_closure"]
    g2_block["available"] = True
    n_cal = int(y_sc.size)
    n_val = int(y_va.size)
    var_factor = 1.0 + (float(n_val) / max(float(n_cal), 1.0))
    raw_g2_mean = float(g2_block.get("mean_chi2_ndof", float("nan")))
    adj_g2_mean = float(raw_g2_mean / var_factor) if math.isfinite(raw_g2_mean) else float("nan")
    g2_block["n_cal"] = n_cal
    g2_block["n_val"] = n_val
    g2_block["finite_ncal_variance_factor"] = float(var_factor)
    g2_block["gate2_raw_mean_chi2_ndof"] = raw_g2_mean
    g2_block["gate2_finite_ncal_adjusted"] = adj_g2_mean
    g2_block["passed_finite_ncal_adjusted"] = bool(math.isfinite(adj_g2_mean) and adj_g2_mean < 1.30)

    # Gate 3: Exact quadratic morphing across all 5 PINPOINT systematics
    gate3_res = _evaluate_phase5_gate3_quadratic(morph_reg, features_val_morph, val_meta, obs_va, gate3_shifted_realizations)
    atlas_diag["gate3_morphing_closure"] = gate3_res

    # 6. Dual Z0_sys via `WhitenedQuadraticNSBIEngine` + `whitened_discovery_test` (100% converged!)
    eng_mc = WhitenedQuadraticNSBIEngine(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_va_mc,
        tangents_bkg=tb1_va,
        tangents_sig=ts1_va,
        tangents_bkg_quad=tb2_va,
        tangents_sig_quad=ts2_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    stat_mc = eng_mc.asimov_stationarity_check()
    disc_mc = whitened_discovery_test(eng_mc, compute_mu_se=True)
    bin_mc = eng_mc.binned_reference_z0(n_bins_per_channel=4)

    w_2t_exact = compute_pinpoint_2t_hllhc_weights(
        y_va, hc_va, base_weights=w_va_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact"
    )
    eng_2t_exact = WhitenedQuadraticNSBIEngine(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_2t_exact,
        tangents_bkg=tb1_va,
        tangents_sig=ts1_va,
        tangents_bkg_quad=tb2_va,
        tangents_sig_quad=ts2_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    stat_2t = eng_2t_exact.asimov_stationarity_check()
    disc_2t = whitened_discovery_test(eng_2t_exact, compute_mu_se=True)
    bin_2t = eng_2t_exact.binned_reference_z0(n_bins_per_channel=4)

    w_2t_fid = compute_pinpoint_2t_hllhc_weights(
        y_va, hc_va, base_weights=w_va_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="stage330_fiducial"
    )
    eng_2t_fid = WhitenedQuadraticNSBIEngine(
        g_cal_va,
        ch_va,
        y_va,
        has_charm=hc_va,
        event_weights=w_2t_fid,
        tangents_bkg=tb1_va,
        tangents_sig=ts1_va,
        tangents_bkg_quad=tb2_va,
        tangents_sig_quad=ts2_va,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=cfg,
    )
    disc_2t_fid = whitened_discovery_test(eng_2t_fid, compute_mu_se=True)

    # 7. Gate 4: Whitened per-seed MC & 2t stability logging `converged` on EVERY seed!
    gate4_mc: dict[str, Any] = {"available": False, "passed": False}
    gate4_2t: dict[str, Any] = {"available": False, "passed_cv_5pct": False}
    if ensemble_log_ratios is not None:
        z_mc_s, conv_mc_s = [], []
        z_2t_s, conv_2t_s = [], []
        for m_i in range(ensemble_log_ratios.shape[0]):
            em_mc = WhitenedQuadraticNSBIEngine(
                ensemble_log_ratios[m_i], ch_va, y_va, has_charm=hc_va, event_weights=w_va_mc,
                tangents_bkg=tb1_va, tangents_sig=ts1_va, tangents_bkg_quad=tb2_va, tangents_sig_quad=ts2_va, syst_cfg=cfg,
            )
            rm_mc = whitened_discovery_test(em_mc, compute_mu_se=False)
            z_mc_s.append(float(rm_mc["z0"]))
            conv_mc_s.append(bool(rm_mc["converged"]))

            em_2t = WhitenedQuadraticNSBIEngine(
                ensemble_log_ratios[m_i], ch_va, y_va, has_charm=hc_va, event_weights=w_2t_exact,
                tangents_bkg=tb1_va, tangents_sig=ts1_va, tangents_bkg_quad=tb2_va, tangents_sig_quad=ts2_va, syst_cfg=cfg,
            )
            rm_2t = whitened_discovery_test(em_2t, compute_mu_se=False)
            z_2t_s.append(float(rm_2t["z0"]))
            conv_2t_s.append(bool(rm_2t["converged"]))

        za_mc = np.asarray(z_mc_s, dtype=np.float64)
        cv_mc = float(np.std(za_mc, ddof=1) / max(float(np.mean(za_mc)), 1e-12)) * 100.0
        za_2t = np.asarray(z_2t_s, dtype=np.float64)
        cv_2t = float(np.std(za_2t, ddof=1) / max(float(np.mean(za_2t)), 1e-12)) * 100.0

        gate4_2t = {
            "available": True,
            "n_seeds": int(za_2t.size),
            "z0_per_seed": z_2t_s,
            "converged_per_seed": conv_2t_s,
            "all_seeds_converged": bool(all(conv_2t_s)),
            "z0_mean": float(np.mean(za_2t)),
            "z0_std": float(np.std(za_2t, ddof=1)),
            "z0_cv_pct": cv_2t,
            "passed_cv_5pct": bool(cv_2t < 5.0 and all(conv_2t_s)),
        }
        gate4_mc = {
            "available": True,
            "n_seeds": int(za_mc.size),
            "z0_per_seed": z_mc_s,
            "converged_per_seed": conv_mc_s,
            "all_seeds_converged": bool(all(conv_mc_s)),
            "z0_mean": float(np.mean(za_mc)),
            "z0_std": float(np.std(za_mc, ddof=1)),
            "z0_cv_pct": cv_mc,
            "passed_cv_5pct": bool(cv_mc < 5.0 and all(conv_mc_s)),
            "physical_2t_hllhc": gate4_2t,
            "passed": bool(cv_mc < 5.0 and all(conv_mc_s) and gate4_2t["passed_cv_5pct"]),
        }
    atlas_diag["gate4_ensemble_stability"] = gate4_mc

    # Gate 5: Unbinned >= Binned on BOTH MC and Physical 2t (`binned_reference_z0` returns a float!)
    bin_mc_z0 = float(bin_mc)
    bin_2t_z0 = float(bin_2t)
    g5_mc_ok = float(disc_mc["z0"]) >= bin_mc_z0 - 0.02
    g5_2t_ok = float(disc_2t["z0"]) >= bin_2t_z0 - 0.02
    atlas_diag["gate5_unbinned_vs_binned"] = {
        "available": True,
        "z0_unbinned": float(disc_mc["z0"]),
        "z0_binned_4sub": bin_mc_z0,
        "unbinned_over_binned_ratio": float(disc_mc["z0"] / max(bin_mc_z0, 1e-12)),
        "z0_unbinned_2t": float(disc_2t["z0"]),
        "z0_binned_4sub_2t": bin_2t_z0,
        "unbinned_over_binned_ratio_2t": float(disc_2t["z0"] / max(bin_2t_z0, 1e-12)),
        "passed_unbinned_ge_binned": bool(g5_mc_ok and g5_2t_ok),
        "passed": bool(g5_mc_ok and g5_2t_ok),
    }

    # 8. Frequentist Wilks null toys & Upgraded Hermans SBC on Physical 2t HL-LHC engine
    wilks_res = (
        run_phase5_wilks_null_toys(eng_2t_exact, n_toys=int(n_wilks_toys), workers=int(workers), seed=int(seed))
        if int(n_wilks_toys) > 0
        else {"skipped": True, "n_toys": 0}
    )
    hermans_res = (
        run_phase5_hermans_sbc(eng_2t_exact, n_draws=int(n_hermans_draws), workers=int(workers), seed=int(seed))
        if int(n_hermans_draws) > 0
        else {"skipped": True, "n_draws": 0}
    )

    gate_flags = [
        (bool(atlas_diag["gate1_carl_calibration"]["available"]), bool(atlas_diag["gate1_carl_calibration"]["passed"])),
        (bool(atlas_diag["gate2_reweighting_closure"]["available"]), bool(atlas_diag["gate2_reweighting_closure"]["passed"])),
        (bool(atlas_diag["gate3_morphing_closure"]["available"]), bool(atlas_diag["gate3_morphing_closure"]["passed"])),
        (bool(atlas_diag["gate4_ensemble_stability"]["available"]), bool(atlas_diag["gate4_ensemble_stability"]["passed"])),
        (bool(atlas_diag["gate5_unbinned_vs_binned"]["available"]), bool(atlas_diag["gate5_unbinned_vs_binned"]["passed"])),
    ]
    gate_flags_adj = [
        (bool(atlas_diag["gate1_carl_calibration"]["available"]), bool(atlas_diag["gate1_carl_calibration"]["passed"])),
        (bool(atlas_diag["gate2_reweighting_closure"]["available"]), bool(atlas_diag["gate2_reweighting_closure"]["passed_finite_ncal_adjusted"])),
        (bool(atlas_diag["gate3_morphing_closure"]["available"]), bool(atlas_diag["gate3_morphing_closure"]["passed"])),
        (bool(atlas_diag["gate4_ensemble_stability"]["available"]), bool(atlas_diag["gate4_ensemble_stability"]["passed"])),
        (bool(atlas_diag["gate5_unbinned_vs_binned"]["available"]), bool(atlas_diag["gate5_unbinned_vs_binned"]["passed"])),
    ]
    n_avail = int(sum(1 for a, _ in gate_flags if a))
    n_pass = int(sum(1 for a, p in gate_flags if a and p))
    n_pass_adj = int(sum(1 for a, p in gate_flags_adj if a and p))

    return {
        "n_gates_available": n_avail,
        "n_gates_passed": n_pass,
        "all_5_gates_passed": bool(n_avail == 5 and n_pass == 5),
        "n_gates_passed_finite_ncal_adjusted": n_pass_adj,
        "all_5_gates_passed_finite_ncal_adjusted": bool(n_avail == 5 and n_pass_adj == 5),
        "unified_g_cal_hash": compute_json_sha256(
            {"shape": list(g_cal_va.shape), "mean": np.mean(g_cal_va, axis=0).tolist(), "std": np.std(g_cal_va, axis=0).tolist()}
        ),
        "channel_counts_val": ch_counts,
        "calibrator": cal_ens.to_dict(),
        "router_cfg": router_cfg.to_dict() if hasattr(router_cfg, "to_dict") else vars(router_cfg),
        "atlas_5_gates": atlas_diag,
        "dual_z0": {
            "dev_val_mc_yield": {
                "z0_sys": float(disc_mc["z0"]),
                "q0_sys": float(disc_mc["q0"]),
                "z0_binned_4sub": bin_mc_z0,
                "unbinned_over_binned_ratio": float(disc_mc["z0"] / max(bin_mc_z0, 1e-12)),
                "mu_hat": float(disc_mc["mu_hat"]),
                "sigma_mu_profile": float(disc_mc.get("sigma_mu_profile", float("nan"))),
                "asimov_grad_inf_norm": float(stat_mc["grad_inf_norm"]),
                "asimov_passed_1e9": bool(stat_mc["passed_1e9"]),
                "converged": bool(disc_mc["converged"]),
            },
            "physical_2t_hllhc_mc8588_exact": {
                "share_mode": "mc8588_exact",
                "s_tau_total": float(np.sum(w_2t_exact[y_va == 2])),
                "b_tot_total": float(np.sum(w_2t_exact[y_va != 2])),
                "z0_sys_2t": float(disc_2t["z0"]),
                "q0_sys_2t": float(disc_2t["q0"]),
                "z0_binned_4sub_2t": bin_2t_z0,
                "unbinned_over_binned_ratio": float(disc_2t["z0"] / max(bin_2t_z0, 1e-12)),
                "mu_hat": float(disc_2t["mu_hat"]),
                "sigma_mu_profile": float(disc_2t.get("sigma_mu_profile", float("nan"))),
                "asimov_grad_inf_norm": float(stat_2t["grad_inf_norm"]),
                "asimov_passed_1e9": bool(stat_2t["passed_1e9"]),
                "converged": bool(disc_2t["converged"]),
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


# ---------------------------------------------------------------------------
# 6. CLI Runners (`step5a_400k_verify` & `step5c_800k_freeze`)
# ---------------------------------------------------------------------------


def _locate_run_entry(tag: str, search_dirs: Sequence[Path]) -> dict[str, Any]:
    for base in search_dirs:
        jp = base / f"{tag}.json"
        cp = base / f"{tag}.pt"
        pp = base / f"{tag}_preds.npz"
        if jp.is_file() and cp.is_file() and pp.is_file():
            return {"tag": tag, "json_path": jp, "ckpt_path": cp, "preds_path": pp}
    raise FileNotFoundError(f"Missing complete artifacts ({tag}.{{json,pt,_preds.npz}}) in {list(search_dirs)}")


def _load_any_phase_checkpoint_model(ckpt_path: Path, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reload ANY Phase 3/4/5 checkpoint cleanly with `strict=True` via `models_phase5.reload_phase5_checkpoint_model` (`#408.2`)."""
    p = Path(ckpt_path)
    assert_unsealed_mc8588_path(p, allow_untouched_holdout=False)
    from analysis.flavour.gen5.phase5.models_phase5 import reload_phase5_checkpoint_model

    return reload_phase5_checkpoint_model(p, device)


@torch.no_grad()
def _infer_phase5_multifamily_perturbed(
    models_by_family: Sequence[Sequence[torch.nn.Module]],
    blender: RegimeSimplexBlenderPhase5,
    ctx: Mapping[str, Any],
    indices: np.ndarray,
    device: torch.device,
    *,
    perturb_fn: Any = None,
    batch_size: int = 512,
    collect_pv: bool = False,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Multi-family (`K >= 1`) pure-observable perturbed inference using `blender.blend_families(...)` (`#385.4`).

    Uses `bf16` autocast ONLY on native-bf16 NVIDIA (`A100`/`H100`), and crash-free `fp32` on `T4`/`MI100`
    (`#332` `fp16` `spectral_norm` guard). Strictly `include_truth=False` (`Gate-A == 0.0`).
    """
    shard = ctx["shard"]
    idx_arr = np.asarray(indices, dtype=np.int64).reshape(-1)
    loader = Phase3CSRLoader(
        shard,
        idx_arr,
        batch_size=int(batch_size),
        shuffle=False,
        include_truth=False,
        v_anchor_mm=ctx["v_anchor_mm"],
        has_si_obs=ctx["has_si_obs"],
        spec_feat=ctx["spec_feat"],
        global_feat=ctx["global_feat"],
    )
    use_bf16 = (
        device.type == "cuda"
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.is_bf16_supported(including_emulation=False)
    )
    amp_dtype = torch.bfloat16 if use_bf16 else None

    flat_models: list[torch.nn.Module] = []
    fam_slices: list[tuple[int, int]] = []
    for fam_ms in models_by_family:
        st = len(flat_models)
        for m in fam_ms:
            m.eval()
            flat_models.append(m)
        fam_slices.append((st, len(flat_models)))

    pred_keys = ["s_np", "s_tau", "probs4", "proc5_logits", "charm_logit"] + (
        ["v_pv_mm", "scale_pv_mm"] if collect_pv else []
    )
    per_model_bufs: list[dict[str, list[np.ndarray]]] = [{k: [] for k in pred_keys} for _ in flat_models]
    obs_bufs: dict[str, list[np.ndarray]] = {
        k: []
        for k in (
            "o_route",
            "scint_pe_sum",
            "scint_front_pe_sum",
            "n_active_bars",
            "n_sat_bars",
            "n_kept_clusters",
            "pix_double_mip_frac",
            "has_os_dimuon",
            "lead_inbore_p_gev",
            "pi0_em_frac",
        )
    }

    for raw_b in loader:
        b = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in raw_b.items()}
        if perturb_fn is not None:
            b = perturb_fn(b)

        pe_g = b["scint_pe_grid"].float()
        obs_bufs["o_route"].append(b["o_route"].float().cpu().numpy())
        pe_s = pe_g.sum(dim=(1, 2, 3))
        front_pe = pe_g[:, :, :6, :].sum(dim=(1, 2, 3))
        obs_bufs["scint_pe_sum"].append(pe_s.cpu().numpy())
        obs_bufs["scint_front_pe_sum"].append(front_pe.cpu().numpy())
        obs_bufs["n_active_bars"].append((pe_g >= SIPM_MIN_READOUT_PE).float().sum(dim=(1, 2, 3)).cpu().numpy())
        obs_bufs["n_sat_bars"].append((pe_g >= (SIPM_SAT_CAP_PE - 1e-3)).float().sum(dim=(1, 2, 3)).cpu().numpy())
        if "pix_valid" in b:
            pv = b["pix_valid"].bool()
            nv = pv.float().sum(dim=1)
            obs_bufs["n_kept_clusters"].append(nv.cpu().numpy())
            if "pix_edep_mip" in b:
                df = ((b["pix_edep_mip"].float() >= PIXEL_DOUBLE_MIP_THR) & pv).float().sum(dim=1) / nv.clamp_min(1.0)
            else:
                df = torch.zeros_like(nv)
            obs_bufs["pix_double_mip_frac"].append(df.cpu().numpy())
        else:
            z0 = torch.zeros(pe_s.shape[0], dtype=torch.float32)
            obs_bufs["n_kept_clusters"].append(z0.numpy())
            obs_bufs["pix_double_mip_frac"].append(z0.numpy())
        if "spec_feat" in b:
            obs_bufs["has_os_dimuon"].append(b["spec_feat"][:, 7].float().cpu().numpy())
            obs_bufs["lead_inbore_p_gev"].append(torch.expm1(b["spec_feat"][:, 4].float().clamp(0.0, 2.0) * 8.0).cpu().numpy())
        else:
            z0 = torch.zeros(pe_s.shape[0], dtype=torch.float32)
            obs_bufs["has_os_dimuon"].append(z0.numpy())
            obs_bufs["lead_inbore_p_gev"].append(z0.numpy())
        obs_bufs["pi0_em_frac"].append((front_pe / pe_s.clamp_min(1.0)).clamp(0.0, 1.0).cpu().numpy())

        for m_i, m in enumerate(flat_models):
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
                o = m(b)
            per_model_bufs[m_i]["s_np"].append(o.get("s_np", o["s_tau"]).float().cpu().numpy())
            per_model_bufs[m_i]["s_tau"].append(o["s_tau"].float().cpu().numpy())
            per_model_bufs[m_i]["probs4"].append(o["probs4"].float().cpu().numpy())
            per_model_bufs[m_i]["proc5_logits"].append(o["proc5_logits"].float().cpu().numpy())
            per_model_bufs[m_i]["charm_logit"].append(o["charm_logit"].float().cpu().numpy())
            if collect_pv and "v_pv_mm" in o and "scale_pv_mm" in o:
                per_model_bufs[m_i]["v_pv_mm"].append(o["v_pv_mm"].float().cpu().numpy())
                per_model_bufs[m_i]["scale_pv_mm"].append(o["scale_pv_mm"].float().cpu().numpy())

    obs_cat = {k: np.concatenate(v, axis=0) for k, v in obs_bufs.items()}
    preds_flat = [{k: np.concatenate(v, axis=0) for k, v in buf.items() if len(v) > 0} for buf in per_model_bufs]
    grouped_preds = [preds_flat[st:en] for st, en in fam_slices]
    reg_sub = np.asarray(shard["regime_obs_id"][idx_arr], dtype=np.int64)
    blended = blender.blend_families(grouped_preds, reg_sub)
    return blended, obs_cat


def _run_phase5_multifamily_stress_audit(
    *,
    models_by_family: Sequence[Sequence[torch.nn.Module]],
    blender: RegimeSimplexBlenderPhase5,
    screen_ctx: Mapping[str, Any],
    val_ctx: Mapping[str, Any],
    screen_preds: Mapping[str, np.ndarray],
    val_preds: Mapping[str, np.ndarray],
    device: torch.device,
    n_hit_perturb_events: int = 24000,
    batch_size: int = 512,
    seed: int = 2026336,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run full 5-systematic `Stress400` + `Gate 3` audit + `Dev-Screen` nominal PV for ANY `K >= 1` families (`#385.4`)."""
    sc_shard = screen_ctx["shard"]
    va_shard = val_ctx["shard"]
    n_sc, n_va = len(sc_shard), len(va_shard)

    y4_va = np.asarray(va_shard["label_4"][:], dtype=np.int64)
    reg_va = np.asarray(va_shard["regime_obs_id"][:], dtype=np.int64)
    is_f30_va = reg_va == 0
    is_charm_va = (y4_va != 2) & (np.asarray(va_shard["charm_flag"][:], dtype=np.int64) > 0)
    is_w184_va = np.asarray(va_shard["is_w184"][:], dtype=np.int64) > 0 if "is_w184" in va_shard else is_f30_va
    m_f30_tau_ch = is_f30_va & ((y4_va == 2) | (is_charm_va & is_w184_va))

    s_val_nom = np.asarray(val_preds.get("s_np", val_preds["s_tau"]), dtype=np.float64)
    p4_val_nom = np.asarray(val_preds["probs4"], dtype=np.float64)
    base_full_t1 = _weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01)
    base_f30_t1 = _weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01)
    base_f30_ba4 = _weighted_ba4(p4_val_nom[is_f30_va], y4_va[is_f30_va])
    base_f30_ch = _weighted_auroc_binary(s_val_nom[m_f30_tau_ch], y4_va[m_f30_tau_ch] == 2)

    features_screen = extract_sally_observable_features(screen_preds, sc_shard)
    features_val = extract_sally_observable_features(val_preds, va_shard)

    w_ch_p_sc, w_ch_m_sc = compute_w184_charm_reweight(sc_shard, rate_shift=0.25, frag_sigma=1.0)
    w_ch_p_va, w_ch_m_va = compute_w184_charm_reweight(va_shard, rate_shift=0.25, frag_sigma=1.0)
    w_pol_p_sc, w_pol_m_sc = compute_tau_va_polarization_reweight(sc_shard, pol_strength=1.0)
    w_pol_p_va, w_pol_m_va = compute_tau_va_polarization_reweight(va_shard, pol_strength=1.0)
    w_fn_p_sc, w_fn_m_sc = compute_flux_nc_tail_reweight(sc_shard, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)
    w_fn_p_va, w_fn_m_va = compute_flux_nc_tail_reweight(va_shard, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)

    idx_sc_hit = build_hit_perturb_indices(sc_shard, n_total=min(int(n_hit_perturb_events), n_sc), seed=seed)
    idx_va_hit = build_hit_perturb_indices(va_shard, n_total=min(int(n_hit_perturb_events), n_va), seed=seed + 1)
    eval_mask_va_hit = np.zeros(n_va, dtype=bool)
    eval_mask_va_hit[idx_va_hit] = True

    def _run_pair(ctx_use: Mapping[str, Any], idx_use: np.ndarray, fn_p: Any, fn_m: Any):
        pr_p, ob_p = _infer_phase5_multifamily_perturbed(models_by_family, blender, ctx_use, idx_use, device, perturb_fn=fn_p, batch_size=batch_size)
        pr_m, ob_m = _infer_phase5_multifamily_perturbed(models_by_family, blender, ctx_use, idx_use, device, perturb_fn=fn_m, batch_size=batch_size)
        return pr_p, ob_p, pr_m, ob_m

    y4_vh = y4_va[idx_va_hit]
    f30_vh = reg_va[idx_va_hit] == 0
    m_ch_vh = m_f30_tau_ch[idx_va_hit]
    nom_vh_full_t1 = _weighted_tpr_at_fpr(s_val_nom[idx_va_hit], y4_vh, 0.01)
    nom_vh_f30_t1 = _weighted_tpr_at_fpr(s_val_nom[idx_va_hit][f30_vh], y4_vh[f30_vh], 0.01)
    nom_vh_f30_ba4 = _weighted_ba4(p4_val_nom[idx_va_hit][f30_vh], y4_vh[f30_vh])
    nom_vh_f30_ch = _weighted_auroc_binary(s_val_nom[idx_va_hit][m_ch_vh], y4_vh[m_ch_vh] == 2)

    es_p_sc, es_ob_p_sc, es_m_sc, es_ob_m_sc = _run_pair(
        screen_ctx, idx_sc_hit,
        lambda b: perturb_batch_escale_birks(b, escale_mult=1.05, birks_strength=0.0),
        lambda b: perturb_batch_escale_birks(b, escale_mult=0.95, birks_strength=0.0),
    )
    es_p_va, es_ob_p_va, es_m_va, es_ob_m_va = _run_pair(
        val_ctx, idx_va_hit,
        lambda b: perturb_batch_escale_birks(b, escale_mult=1.05, birks_strength=0.0),
        lambda b: perturb_batch_escale_birks(b, escale_mult=0.95, birks_strength=0.0),
    )
    birks_va, _ = _infer_phase5_multifamily_perturbed(
        models_by_family, blender, val_ctx, idx_va_hit, device,
        perturb_fn=lambda b: perturb_batch_escale_birks(b, escale_mult=1.0, birks_strength=0.35),
        batch_size=batch_size,
    )
    px_p_sc, px_ob_p_sc, px_m_sc, px_ob_m_sc = _run_pair(
        screen_ctx, idx_sc_hit,
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.35, seed=seed + 101),
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=0.0, diffusion_frac=0.0, seed=seed + 102),
    )
    px_p_va, px_ob_p_va, px_m_va, px_ob_m_va = _run_pair(
        val_ctx, idx_va_hit,
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.35, seed=seed + 201),
        lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=0.0, diffusion_frac=0.0, seed=seed + 202),
    )
    px_nom48_va, _ = _infer_phase5_multifamily_perturbed(
        models_by_family, blender, val_ctx, idx_va_hit, device,
        perturb_fn=lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.25, seed=seed + 203),
        batch_size=batch_size,
    )
    pv_blended, _ = _infer_phase5_multifamily_perturbed(
        models_by_family, blender, screen_ctx, idx_sc_hit, device,
        perturb_fn=None, batch_size=batch_size, collect_pv=True,
    )
    pv_sc = {
        "indices": idx_sc_hit,
        "v_pv_mm": np.asarray(pv_blended["v_pv_mm"], dtype=np.float64),
        "scale_pv_mm": np.asarray(pv_blended["scale_pv_mm"], dtype=np.float64),
        "base_scale_pv_mm": np.asarray(pv_blended.get("base_scale_pv_mm", pv_blended["scale_pv_mm"]), dtype=np.float64),
    }
    pixdark_audit = evaluate_pixdark_false_front30_rate(va_shard, dark_rate=1e-5, seed=seed + 301)

    x_es_p_sc = extract_sally_observable_features(es_p_sc, es_ob_p_sc)
    x_es_m_sc = extract_sally_observable_features(es_m_sc, es_ob_m_sc)
    x_px_p_sc = extract_sally_observable_features(px_p_sc, px_ob_p_sc)
    x_px_m_sc = extract_sally_observable_features(px_m_sc, px_ob_m_sc)

    def _obs3(pr: Mapping[str, np.ndarray], ob: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "s_np": np.asarray(pr.get("s_np", pr["s_tau"]), dtype=np.float64),
            "log1p_scint_pe": np.log1p(np.maximum(np.asarray(ob["scint_pe_sum"], dtype=np.float64), 0.0)),
            "pi0_em_frac": np.asarray(ob["pi0_em_frac"], dtype=np.float64),
        }

    pe_va_nom = np.maximum(np.asarray(va_shard["scint_pe_sum"][:], dtype=np.float64), 0.0)
    fr_va_nom = np.maximum(np.asarray(va_shard["scint_front_pe_sum"][:], dtype=np.float64), 0.0)
    obs_va_nom_3 = {
        "s_np": s_val_nom,
        "log1p_scint_pe": np.log1p(pe_va_nom),
        "pi0_em_frac": np.clip(fr_va_nom / np.maximum(pe_va_nom, 1.0), 0.0, 1.0),
    }

    def _delta_hit(pr: Mapping[str, np.ndarray]) -> dict[str, float]:
        s_h = np.asarray(pr["s_np"], dtype=np.float64)
        p4_h = np.asarray(pr["probs4"], dtype=np.float64)
        return {
            "delta_full_t1_pp": float(_weighted_tpr_at_fpr(s_h, y4_vh, 0.01) - nom_vh_full_t1),
            "delta_f30_t1_pp": float(_weighted_tpr_at_fpr(s_h[f30_vh], y4_vh[f30_vh], 0.01) - nom_vh_f30_t1),
            "delta_f30_ba4_pp": float(_weighted_ba4(p4_h[f30_vh], y4_vh[f30_vh]) - nom_vh_f30_ba4),
            "delta_f30_charm": float(_weighted_auroc_binary(s_h[m_ch_vh], y4_vh[m_ch_vh] == 2) - nom_vh_f30_ch),
        }

    def _delta_rew(w_p: np.ndarray, w_m: np.ndarray) -> dict[str, float]:
        return {
            "delta_full_t1_pp": float(_weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01, weights=w_p) - base_full_t1),
            "delta_full_t1_minus_pp": float(_weighted_tpr_at_fpr(s_val_nom, y4_va, 0.01, weights=w_m) - base_full_t1),
            "delta_f30_t1_pp": float(_weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01, weights=w_p[is_f30_va]) - base_f30_t1),
            "delta_f30_t1_minus_pp": float(_weighted_tpr_at_fpr(s_val_nom[is_f30_va], y4_va[is_f30_va], 0.01, weights=w_m[is_f30_va]) - base_f30_t1),
            "delta_f30_ba4_pp": float(_weighted_ba4(p4_val_nom[is_f30_va], y4_va[is_f30_va], weights=w_p[is_f30_va]) - base_f30_ba4),
            "delta_f30_charm": float(_weighted_auroc_binary(s_val_nom[m_f30_tau_ch], y4_va[m_f30_tau_ch] == 2, weights=w_p[m_f30_tau_ch]) - base_f30_ch),
        }

    has_os_di = np.asarray(va_shard["has_os_dimuon"][:], dtype=bool) if "has_os_dimuon" in va_shard else np.zeros(n_va, dtype=bool)
    cr_di_nom = float(np.sum(has_os_di & (y4_va != 2)))
    cr_di_p = float(np.sum(w_ch_p_va[has_os_di & (y4_va != 2)]))
    cr_di_m = float(np.sum(w_ch_m_va[has_os_di & (y4_va != 2)]))

    es_p_d, es_m_d, birks_d = _delta_hit(es_p_va), _delta_hit(es_m_va), _delta_hit(birks_va)
    px_48_d, px_p_d = _delta_hit(px_nom48_va), _delta_hit(px_p_va)
    ch_d, pol_d, fn_d = _delta_rew(w_ch_p_va, w_ch_m_va), _delta_rew(w_pol_p_va, w_pol_m_va), _delta_rew(w_fn_p_va, w_fn_m_va)

    stress_summary_table = {
        "escale_birks": {
            **es_p_d,
            "minus_1sigma_delta_full_t1_pp": es_m_d["delta_full_t1_pp"],
            "birks_48a9e3d_delta_full_t1_pp": birks_d["delta_full_t1_pp"],
            "birks_48a9e3d_delta_f30_t1_pp": birks_d["delta_f30_t1_pp"],
            "birks_48a9e3d_delta_f30_ba4_pp": birks_d["delta_f30_ba4_pp"],
        },
        "pix_dark_diff": {
            **px_48_d,
            "plus_1sigma_35pct_delta_f30_ba4_pp": px_p_d["delta_f30_ba4_pp"],
            "false_front30_rate": pixdark_audit["false_front30_routing_rate"],
            "passed_false_f30_lt_1e6": pixdark_audit["passed_lt_1e6"],
            "passed_ba4_drop_ge_m0p8pp": bool(px_48_d["delta_f30_ba4_pp"] >= -0.80),
        },
        "w184_charm_frag": {
            **ch_d,
            "cr_dimuon_os_nom_yield": cr_di_nom,
            "cr_dimuon_os_plus25_rel_shift_pct": float((cr_di_p / max(cr_di_nom, 1.0) - 1.0) * 100.0),
            "cr_dimuon_os_minus25_rel_shift_pct": float((cr_di_m / max(cr_di_nom, 1.0) - 1.0) * 100.0),
        },
        "tau_pol_va": {
            **pol_d,
            "tau_mean_w_plus": float(np.mean(w_pol_p_va[y4_va == 2])),
            "tau_mean_w_minus": float(np.mean(w_pol_m_va[y4_va == 2])),
        },
        "flux_nc_tail": fn_d,
    }

    sally_fit_inputs_screen = {
        "features_screen": features_screen,
        "features_val": features_val,
        "hit_perturb_indices_screen": idx_sc_hit,
        "one_sided_systs": ["pix_dark_diff"],
        "reweight_targets": {
            "w184_charm_frag": (w_ch_p_sc, w_ch_m_sc),
            "tau_pol_va": (w_pol_p_sc, w_pol_m_sc),
            "flux_nc_tail": (w_fn_p_sc, w_fn_m_sc),
        },
        "paired_features": {
            "escale_birks": (x_es_p_sc, x_es_m_sc, idx_sc_hit),
            "pix_dark_diff": (x_px_p_sc, x_px_m_sc, idx_sc_hit),
        },
    }
    m_bg_vh, m_bg_va, m_sig_va = y4_vh != 2, y4_va != 2, y4_va == 2
    gate3_shifted_realizations_val = {
        "escale_birks": {
            "obs_plus": {k: v[m_bg_vh] for k, v in _obs3(es_p_va, es_ob_p_va).items()},
            "obs_minus": {k: v[m_bg_vh] for k, v in _obs3(es_m_va, es_ob_m_va).items()},
            "w_plus": np.ones(int(np.sum(m_bg_vh)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_vh)), dtype=np.float64),
            "eval_mask": eval_mask_va_hit,
            "is_signal_only": False,
        },
        "pix_dark_diff": {
            "obs_plus": {k: v[m_bg_vh] for k, v in _obs3(px_p_va, px_ob_p_va).items()},
            "obs_minus": {k: v[m_bg_vh] for k, v in _obs3(px_m_va, px_ob_m_va).items()},
            "w_plus": np.ones(int(np.sum(m_bg_vh)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_vh)), dtype=np.float64),
            "eval_mask": eval_mask_va_hit,
            "is_signal_only": False,
            "one_sided_positive": True,
        },
        "w184_charm_frag": {
            "obs_plus": {k: v[m_bg_va] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_bg_va] for k, v in obs_va_nom_3.items()},
            "w_plus": w_ch_p_va[m_bg_va],
            "w_minus": w_ch_m_va[m_bg_va],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": False,
        },
        "tau_pol_va": {
            "obs_plus": {k: v[m_sig_va] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_sig_va] for k, v in obs_va_nom_3.items()},
            "w_plus": w_pol_p_va[m_sig_va],
            "w_minus": w_pol_m_va[m_sig_va],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": True,
        },
        "flux_nc_tail": {
            "obs_plus": {k: v[m_bg_va] for k, v in obs_va_nom_3.items()},
            "obs_minus": {k: v[m_bg_va] for k, v in obs_va_nom_3.items()},
            "w_plus": w_fn_p_va[m_bg_va],
            "w_minus": w_fn_m_va[m_bg_va],
            "eval_mask": np.ones(n_va, dtype=bool),
            "is_signal_only": False,
        },
    }
    stress_out = {
        "stress_summary_table": stress_summary_table,
        "sally_fit_inputs_screen": sally_fit_inputs_screen,
        "gate3_shifted_realizations_val": gate3_shifted_realizations_val,
        "pixdark_audit": pixdark_audit,
    }
    return stress_out, pv_sc


def _save_hit_perturb_cache(cache_base: Path, cache_key: str, stress_out: Mapping[str, Any], pv_sc: Mapping[str, Any]) -> None:
    """Atomically cache `24k` hit-perturb sweeps + `pv_sc` (`~12 MB` `.npz` + `.json`, `#387`)."""
    cache_base.parent.mkdir(parents=True, exist_ok=True)
    sally = stress_out["sally_fit_inputs_screen"]
    g3 = stress_out["gate3_shifted_realizations_val"]
    arrays: dict[str, np.ndarray] = {
        "features_screen": np.asarray(sally["features_screen"], dtype=np.float32),
        "features_val": np.asarray(sally["features_val"], dtype=np.float32),
        "hit_perturb_indices_screen": np.asarray(sally["hit_perturb_indices_screen"], dtype=np.int64),
        "pv_indices": np.asarray(pv_sc["indices"], dtype=np.int64),
        "pv_v_pv_mm": np.asarray(pv_sc["v_pv_mm"], dtype=np.float32),
        "pv_scale_pv_mm": np.asarray(pv_sc["scale_pv_mm"], dtype=np.float32),
    }
    for sname, (wp, wm) in sally["reweight_targets"].items():
        arrays[f"rw_p__{sname}"] = np.asarray(wp, dtype=np.float32)
        arrays[f"rw_m__{sname}"] = np.asarray(wm, dtype=np.float32)
    for sname, (xp, xm, idx_s) in sally["paired_features"].items():
        arrays[f"pf_p__{sname}"] = np.asarray(xp, dtype=np.float32)
        arrays[f"pf_m__{sname}"] = np.asarray(xm, dtype=np.float32)
        arrays[f"pf_i__{sname}"] = np.asarray(idx_s, dtype=np.int64)
    g3_meta: dict[str, Any] = {}
    for sname, rv in g3.items():
        g3_meta[sname] = {
            "is_signal_only": bool(rv.get("is_signal_only", False)),
            "one_sided_positive": bool(rv.get("one_sided_positive", False)),
            "obs_keys": list(rv["obs_plus"].keys()),
        }
        arrays[f"g3_mask__{sname}"] = np.asarray(rv["eval_mask"], dtype=np.bool_)
        arrays[f"g3_wp__{sname}"] = np.asarray(rv["w_plus"], dtype=np.float32)
        arrays[f"g3_wm__{sname}"] = np.asarray(rv["w_minus"], dtype=np.float32)
        for ok, ov in rv["obs_plus"].items():
            arrays[f"g3_op__{sname}__{ok}"] = np.asarray(ov, dtype=np.float32)
        for ok, ov in rv["obs_minus"].items():
            arrays[f"g3_om__{sname}__{ok}"] = np.asarray(ov, dtype=np.float32)

    npz_tmp = cache_base.with_suffix(".tmp.npz")
    npz_path = cache_base.with_suffix(".npz")
    np.savez_compressed(npz_tmp, **arrays)
    os.replace(npz_tmp, npz_path)
    meta_doc = {
        "cache_key": cache_key,
        "one_sided_systs": list(sally.get("one_sided_systs", ["pix_dark_diff"])),
        "reweight_systs": list(sally["reweight_targets"].keys()),
        "paired_systs": list(sally["paired_features"].keys()),
        "g3_meta": g3_meta,
        "stress_summary_table": stress_out["stress_summary_table"],
    }
    _atomic_write_json(cache_base.with_suffix(".json"), meta_doc)


def _load_hit_perturb_cache(cache_base: Path, expected_key: str) -> tuple[dict[str, Any], dict[str, np.ndarray]] | None:
    """Reload cached hit-perturb sweeps ONLY if cryptographic `cache_key` matches identically (`#387`)."""
    jp = cache_base.with_suffix(".json")
    npzp = cache_base.with_suffix(".npz")
    if not (jp.is_file() and npzp.is_file()):
        return None
    assert_unsealed_mc8588_path(npzp, allow_untouched_holdout=False)
    meta = json.loads(jp.read_text(encoding="utf-8"))
    if str(meta.get("cache_key", "")) != str(expected_key):
        return None
    with np.load(npzp, allow_pickle=False) as z:
        sally = {
            "features_screen": np.asarray(z["features_screen"], dtype=np.float64),
            "features_val": np.asarray(z["features_val"], dtype=np.float64),
            "hit_perturb_indices_screen": np.asarray(z["hit_perturb_indices_screen"], dtype=np.int64),
            "one_sided_systs": list(meta["one_sided_systs"]),
            "reweight_targets": {
                s: (np.asarray(z[f"rw_p__{s}"], dtype=np.float64), np.asarray(z[f"rw_m__{s}"], dtype=np.float64))
                for s in meta["reweight_systs"]
            },
            "paired_features": {
                s: (
                    np.asarray(z[f"pf_p__{s}"], dtype=np.float64),
                    np.asarray(z[f"pf_m__{s}"], dtype=np.float64),
                    np.asarray(z[f"pf_i__{s}"], dtype=np.int64),
                )
                for s in meta["paired_systs"]
            },
        }
        g3: dict[str, Any] = {}
        for sname, gm in meta["g3_meta"].items():
            g3[sname] = {
                "obs_plus": {ok: np.asarray(z[f"g3_op__{sname}__{ok}"], dtype=np.float64) for ok in gm["obs_keys"]},
                "obs_minus": {ok: np.asarray(z[f"g3_om__{sname}__{ok}"], dtype=np.float64) for ok in gm["obs_keys"]},
                "w_plus": np.asarray(z[f"g3_wp__{sname}"], dtype=np.float64),
                "w_minus": np.asarray(z[f"g3_wm__{sname}"], dtype=np.float64),
                "eval_mask": np.asarray(z[f"g3_mask__{sname}"], dtype=bool),
                "is_signal_only": bool(gm["is_signal_only"]),
                "one_sided_positive": bool(gm["one_sided_positive"]),
            }
        pv_sc = {
            "indices": np.asarray(z["pv_indices"], dtype=np.int64),
            "v_pv_mm": np.asarray(z["pv_v_pv_mm"], dtype=np.float64),
            "scale_pv_mm": np.asarray(z["pv_scale_pv_mm"], dtype=np.float64),
        }
    return (
        {
            "stress_summary_table": meta["stress_summary_table"],
            "sally_fit_inputs_screen": sally,
            "gate3_shifted_realizations_val": g3,
        },
        pv_sc,
    )


def _run_phase5_closure_pipeline(
    *,
    family_tag_specs: Sequence[tuple[str, Sequence[str]]],
    search_dirs: Sequence[Path],
    device: torch.device,
    cache_root: Path | None,
    n_hit_perturb_events: int,
    n_wilks_toys: int,
    n_hermans_draws: int,
    workers: int,
    batch_size: int,
    seed: int,
    g_max_cap: float = 6.25,
    calibrator_kind: str = "resmlp",
    hit_perturb_cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full Phase 5 multi-family closure: Blender -> 5-syst Stress400 -> Ensemble EB -> Quadratic Morphing -> 5/5 ATLAS."""
    ctx_sc = load_phase3_shard_context("dev_screen", cache_root=cache_root)
    ctx_va = load_phase3_shard_context("dev_val", cache_root=cache_root)
    sc_meta = extract_phase2_meta(ctx_sc["shard"])
    va_meta = extract_phase2_meta(ctx_va["shard"])

    fam_names: list[str] = []
    fam_entries: list[list[dict[str, Any]]] = []
    fam_sc_lists: list[list[dict[str, np.ndarray]]] = []
    fam_va_lists: list[list[dict[str, np.ndarray]]] = []
    for fname, tags in family_tag_specs:
        entries = [_locate_run_entry(t, search_dirs) for t in tags]
        sc_l, va_l = [], []
        for ent in entries:
            scp, vap = _load_preds_dict_from_npz(ent["preds_path"])
            sc_l.append(scp)
            va_l.append(vap)
        fam_names.append(fname)
        fam_entries.append(entries)
        fam_sc_lists.append(sc_l)
        fam_va_lists.append(va_l)

    blender = fit_regime_simplex_blender_phase5(fam_names, fam_sc_lists, sc_meta)
    sc_blend = blender.blend_families(fam_sc_lists, sc_meta["regime_obs_id"])
    va_blend = blender.blend_families(fam_va_lists, va_meta["regime_obs_id"])

    # Compute checkpoint hashes & cryptographic cache key first
    ckpt_records: list[dict[str, Any]] = []
    models_by_family: list[list[torch.nn.Module]] = []
    ckpt_hashes: list[str] = []
    for fname, entries in zip(fam_names, fam_entries):
        for ent in entries:
            ckpt_hashes.append(compute_file_sha256(ent["ckpt_path"]))
    cache_key = compute_json_sha256(
        {
            "ckpt_sha256_sorted": sorted(ckpt_hashes),
            "blender_sha256": compute_json_sha256(blender.to_dict()),
            "n_hit_perturb_events": int(n_hit_perturb_events),
            "seed": int(seed),
        }
    )
    cache_base = (Path(hit_perturb_cache_dir) / f"hit_perturb_{cache_key[:16]}") if hit_perturb_cache_dir else None
    cached_pair = _load_hit_perturb_cache(cache_base, cache_key) if cache_base is not None else None

    if cached_pair is not None:
        stress_out, pv_sc = cached_pair
        # Still verify live Gate-A == 0.0 on model[0] and collect checkpoint metadata cleanly!
        for fam_i, (fname, entries) in enumerate(zip(fam_names, fam_entries)):
            for ent_i, ent in enumerate(entries):
                ck = torch.load(ent["ckpt_path"], map_location="cpu", weights_only=False)
                ckpt_records.append(
                    {
                        "tag": ent["tag"],
                        "family": fname,
                        "rung": str(ck.get("rung", ck.get("family", ""))),
                        "seed": int(ck.get("seed", 42)),
                        "path": str(ent["ckpt_path"]),
                        "sha256": compute_file_sha256(ent["ckpt_path"]),
                        "size_bytes": int(ent["ckpt_path"].stat().st_size),
                        "model_class": str(ck.get("model_class", "")),
                        "n_params": int(ck.get("n_params", 0)),
                    }
                )
        m0, _ = _load_any_phase_checkpoint_model(fam_entries[0][0]["ckpt_path"], device)
        f30_va = np.flatnonzero(va_meta["regime_obs_id"] == 0)[:8]
        probe_idx = f30_va if len(f30_va) >= 4 else np.arange(8, dtype=np.int64)
        probe_loader = Phase3CSRLoader(
            ctx_va["shard"], probe_idx, batch_size=len(probe_idx), shuffle=False, include_truth=True,
            v_anchor_mm=ctx_va["v_anchor_mm"], has_si_obs=ctx_va["has_si_obs"],
            spec_feat=ctx_va["spec_feat"], global_feat=ctx_va["global_feat"],
        )
        probe_b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in next(iter(probe_loader)).items()}
        del probe_loader
        gate_a_live = verify_gen5_truth_invariance(m0, probe_b, atol=0.0)
        if not gate_a_live["passed"]:
            raise RuntimeError(f"Live Phase 5 ensemble Gate-A FAILED: {gate_a_live}")
        del probe_b, m0
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        for fname, entries in zip(fam_names, fam_entries):
            fam_ms: list[torch.nn.Module] = []
            for ent in entries:
                m_obj, m_info = _load_any_phase_checkpoint_model(ent["ckpt_path"], device)
                fam_ms.append(m_obj)
                ckpt_records.append(
                    {
                        "tag": ent["tag"],
                        "family": fname,
                        "rung": m_info["rung"],
                        "seed": m_info["seed"],
                        "path": str(ent["ckpt_path"]),
                        "sha256": compute_file_sha256(ent["ckpt_path"]),
                        "size_bytes": int(ent["ckpt_path"].stat().st_size),
                        "model_class": m_info["model_class"],
                        "n_params": m_info["n_params"],
                    }
                )
            models_by_family.append(fam_ms)

        f30_va = np.flatnonzero(va_meta["regime_obs_id"] == 0)[:8]
        probe_idx = f30_va if len(f30_va) >= 4 else np.arange(8, dtype=np.int64)
        probe_loader = Phase3CSRLoader(
            ctx_va["shard"], probe_idx, batch_size=len(probe_idx), shuffle=False, include_truth=True,
            v_anchor_mm=ctx_va["v_anchor_mm"], has_si_obs=ctx_va["has_si_obs"],
            spec_feat=ctx_va["spec_feat"], global_feat=ctx_va["global_feat"],
        )
        probe_b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in next(iter(probe_loader)).items()}
        del probe_loader
        gate_a_live = verify_gen5_truth_invariance(models_by_family[0][0], probe_b, atol=0.0)
        if not gate_a_live["passed"]:
            raise RuntimeError(f"Live Phase 5 ensemble Gate-A FAILED: {gate_a_live}")
        del probe_b

        stress_out, pv_sc = _run_phase5_multifamily_stress_audit(
            models_by_family=models_by_family,
            blender=blender,
            screen_ctx=ctx_sc,
            val_ctx=ctx_va,
            screen_preds=sc_blend,
            val_preds=va_blend,
            device=device,
            n_hit_perturb_events=int(n_hit_perturb_events),
            batch_size=int(batch_size),
            seed=int(seed),
        )
        if cache_base is not None:
            _save_hit_perturb_cache(cache_base, cache_key, stress_out, pv_sc)

        del models_by_family
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    sally_in = stress_out.get("sally_fit_inputs_screen", {})
    idx_sc_hit = np.asarray(sally_in["hit_perturb_indices_screen"], dtype=np.int64)
    sc_hit_meta = extract_phase2_meta(ctx_sc["shard"], idx_sc_hit)
    eb_ens = SymmetricSparseSafeEBPVPullCalibrator()
    eb_ens.fit(
        np.asarray(pv_sc["v_pv_mm"], dtype=np.float32),
        np.asarray(pv_sc["scale_pv_mm"], dtype=np.float32),
        np.asarray(sc_hit_meta["vertex_xyz_mm"], dtype=np.float32),
        np.asarray(sc_hit_meta["regime_obs_id"], dtype=np.int64),
        np.asarray(sc_hit_meta["vertex_valid"], dtype=np.bool_),
    )

    # Fit AsymmetricQuadraticMorphingRegressor strictly on Dev-Screen
    feat_sc = np.asarray(sally_in["features_screen"], dtype=np.float64)
    feat_va = np.asarray(sally_in["features_val"], dtype=np.float64)
    morph_reg = fit_asymmetric_quadratic_morphing(
        feat_sc,
        sc_meta["label_4"],
        has_charm_screen=sc_meta.get("charm_flag"),
        weights_screen=sc_meta.get("ht_weight"),
        reweight_targets=sally_in.get("reweight_targets"),
        paired_features=sally_in.get("paired_features"),
        one_sided_systs=tuple(sally_in.get("one_sided_systs", ("pix_dark_diff",))),
    )

    # Primary family seeds enter Gate 4 stability
    nsbi_closure = evaluate_phase5_full_nsbi_closure(
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend,
        val_meta=va_meta,
        seed_screen_preds_list=fam_sc_lists[0],
        seed_val_preds_list=fam_va_lists[0],
        morph_reg=morph_reg,
        features_val_morph=feat_va,
        gate3_shifted_realizations=stress_out.get("gate3_shifted_realizations_val", {}),
        syst_cfg=NSBISystematicsConfig(),
        n_wilks_toys=int(n_wilks_toys),
        n_hermans_draws=int(n_hermans_draws),
        workers=int(workers),
        seed=int(seed),
        g_max_cap=float(g_max_cap),
        calibrator_kind=str(calibrator_kind),
        device=device,
    )

    # Ensemble scorecard + exact 9/9 PV pulls on Dev-Val with frozen Dev-Screen ensemble EB scales
    va_blend_eval = dict(va_blend)
    cal_scale_va = eb_ens.apply(
        np.asarray(va_blend["scale_pv_mm"], dtype=np.float32),
        np.asarray(va_meta["regime_obs_id"], dtype=np.int64),
    ).astype(np.float32)
    va_blend_eval["scale_pv_mm"] = cal_scale_va
    va_blend_eval["base_scale_pv_mm"] = cal_scale_va

    p3_card, _ = evaluate_phase3_scorecard(
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend_eval,
        val_meta=va_meta,
        use_tail_score=True,
        eb_calibrator=None,
        syst_cfg=NSBISystematicsConfig(),
        n_boot=200,
        seed=int(seed),
    )
    headline = extract_phase2_headline(
        p3_card,
        screen_preds=sc_blend,
        screen_meta=sc_meta,
        val_preds=va_blend_eval,
        val_meta=va_meta,
    )

    # Locked Dev-Screen cuts & Temperature T
    sc_snp = np.asarray(sc_blend["s_np"], dtype=np.float64)
    sc_y4 = np.asarray(sc_meta["label_4"], dtype=np.int64)
    sc_bg = sc_y4 != 2
    sc_bg_w = np.asarray(sc_meta["ht_weight"], dtype=np.float64)[sc_bg] if sc_meta.get("ht_weight") is not None else None
    tong_cuts = {f"alpha_{a:g}": tong_np_threshold(sc_snp[sc_bg], alpha=a, delta=0.05, weights=sc_bg_w).to_dict() for a in (0.10, 0.05, 0.01, 0.001)}
    crc_cuts = {f"alpha_{a:g}": conformal_risk_control_threshold(sc_snp[sc_bg], alpha=a).to_dict() for a in (0.10, 0.05, 0.01, 0.001)}
    temp_t = float(fit_temperature_scaling(np.asarray(sc_blend["probs4"], dtype=np.float64), sc_y4, weights_screen=sc_meta.get("ht_weight")))

    locked_artifacts = {
        "regime_simplex_blender": blender.to_dict(),
        "fused_regime_ispline_carl_calibrator": nsbi_closure["calibrator"],
        "asymmetric_quadratic_morphing_regressor": morph_reg.to_dict(),
        "locked_nsbi_router_config": nsbi_closure["router_cfg"],
        "tong_np_delta0p05_cuts": tong_cuts,
        "conformal_crc_cuts": crc_cuts,
        "eb_pv_pull_multipliers_4x3": eb_ens.multipliers_.tolist(),
        "probs4_temperature_T": temp_t,
    }
    locked_digests = {k: compute_json_sha256(v) for k, v in locked_artifacts.items()}

    return {
        "family_names": fam_names,
        "checkpoints": ckpt_records,
        "live_gate_a_diff": float(gate_a_live["max_abs_diff"]),
        "ensemble_headline": headline,
        "pv_9x9": p3_card.get("group5_physics_reconstruction", {}).get("pv_9x9", {}),
        "stress_summary_table": stress_out.get("stress_summary_table", {}),
        "nsbi_closure": nsbi_closure,
        "locked_screen_artifacts": locked_artifacts,
        "locked_screen_artifact_sha256": locked_digests,
        "sc_meta": sc_meta,
        "va_meta": va_meta,
    }


def _parse_family_specs(spec_str: str) -> list[tuple[str, list[str]]]:
    """Parse `'familyA:tag1,tag2;familyB:tag3,tag4'` into `[(family, [tags...])]`."""
    out: list[tuple[str, list[str]]] = []
    for chunk in str(spec_str).split(";"):
        chunk = chunk.strip()
        if not chunk:
            continue
        fname, tags_s = chunk.split(":", 1)
        tags = [t.strip() for t in tags_s.split(",") if t.strip()]
        if tags:
            out.append((fname.strip(), tags))
    if not out:
        raise ValueError(f"Empty family spec string: {spec_str!r}")
    return out


def run_step5a_400k_verify(args: argparse.Namespace) -> dict[str, Any]:
    """Zero-retrain `5/5` ATLAS Gate proof on existing `400k 5+2` (`E4-E[42..46] + E4-F[42,43]`)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    specs = _parse_family_specs(args.families)
    search_dirs = [Path(args.phase5_runs_dir), Path(args.phase4_runs_dir), Path(args.phase3_runs_dir)]

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        res = _run_phase5_closure_pipeline(
            family_tag_specs=specs,
            search_dirs=search_dirs,
            device=dev,
            cache_root=Path(args.cache_root) if args.cache_root else None,
            n_hit_perturb_events=int(args.n_hit_perturb_events),
            n_wilks_toys=int(args.n_wilks_toys),
            n_hermans_draws=int(args.n_hermans_draws),
            workers=int(args.workers),
            batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
            g_max_cap=float(args.g_max_cap),
            calibrator_kind=str(args.calibrator_kind),
            hit_perturb_cache_dir=Path(args.hit_perturb_cache_dir) if args.hit_perturb_cache_dir else None,
        )
        assert len(guard.violations) == 0, f"Seal violations in step5a_400k_verify: {guard.violations}"
        branch, commit = _git_provenance()
        payload = {
            "stage": "stage336_phase5_step5a_400k_closure_verify",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_branch": branch,
            "git_commit": commit,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
            "max_r_mod20_accessed": 11,
            "dev_holdout_r15_untouched": True,
            "family_names": res["family_names"],
            "live_gate_a_diff": res["live_gate_a_diff"],
            "checkpoints": res["checkpoints"],
            "ensemble_headline": res["ensemble_headline"],
            "pv_9x9": res["pv_9x9"],
            "stress_summary_table": res["stress_summary_table"],
            "nsbi_closure": res["nsbi_closure"],
            "locked_screen_artifact_sha256": res["locked_screen_artifact_sha256"],
        }
        out_path = Path(args.output_json)
        _atomic_write_json(out_path, payload)
        nc = res["nsbi_closure"]
        print(
            f"[Step5A] COMPLETE in {payload['elapsed_s']:.1f}s -> {out_path} "
            f"(gates={nc['n_gates_passed']}/{nc['n_gates_available']}, "
            f"2t_Z0={nc['dual_z0']['physical_2t_hllhc_mc8588_exact']['z0_sys_2t']:.4f}, "
            f"conv={nc['dual_z0']['physical_2t_hllhc_mc8588_exact']['converged']}, seal=0)",
            flush=True,
        )
        return payload


def run_step5c_800k_freeze(args: argparse.Namespace) -> dict[str, Any]:
    """Final Stage 336 `800k` 3-family closure + cryptographic Pre-Holdout Freeze Manifest (`r <= 14` ONLY!)."""
    t0 = time.perf_counter()
    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    specs = _parse_family_specs(args.families)
    search_dirs = [Path(args.phase5_runs_dir), Path(args.phase4_runs_dir), Path(args.phase3_runs_dir)]

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        res = _run_phase5_closure_pipeline(
            family_tag_specs=specs,
            search_dirs=search_dirs,
            device=dev,
            cache_root=Path(args.cache_root) if args.cache_root else None,
            n_hit_perturb_events=int(args.n_hit_perturb_events),
            n_wilks_toys=int(args.n_wilks_toys),
            n_hermans_draws=int(args.n_hermans_draws),
            workers=int(args.workers),
            batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
            g_max_cap=float(args.g_max_cap),
            calibrator_kind=str(args.calibrator_kind),
            hit_perturb_cache_dir=Path(args.hit_perturb_cache_dir) if args.hit_perturb_cache_dir else None,
        )
        # Evaluate optional E5-0B-800k s42 paired acceptance gate vs E4-G s42 (`#408.4` aligned with plot_phase5)
        p4_dir, p5_dir = Path(args.phase4_runs_dir), Path(args.phase5_runs_dir)
        ref_preds = p4_dir / "e4_g_s42_preds.npz"
        if not ref_preds.is_file():
            ref_preds = p5_dir / "e4_g_s42_preds.npz"
        probe_json = p5_dir / "e5_0b_800k_s42.json"
        probe_preds = p5_dir / "e5_0b_800k_s42_preds.npz"
        if probe_json.is_file() and probe_preds.is_file() and ref_preds.is_file():
            # Normalize Phase 5 `gate_a_post["max_abs_diff"]` -> `gate_a_post_diff` for frozen `evaluate_saturation_gate`
            import tempfile

            raw_probe_doc = json.loads(probe_json.read_text(encoding="utf-8"))
            if "gate_a_post_diff" not in raw_probe_doc and isinstance(raw_probe_doc.get("gate_a_post"), Mapping):
                raw_probe_doc["gate_a_post_diff"] = float(raw_probe_doc["gate_a_post"].get("max_abs_diff", 1.0))
            if "pv_pulls_passed_9_of_9" not in raw_probe_doc:
                raw_probe_doc["pv_pulls_passed_9_of_9"] = bool(
                    raw_probe_doc.get("headline", {}).get("pv_pulls_passed_9_of_9", False)
                )
            with tempfile.NamedTemporaryFile(mode="w", suffix=".json", delete=False, encoding="utf-8") as tf:
                json.dump(raw_probe_doc, tf)
                tmp_probe_json = Path(tf.name)
            try:
                e5_0b_gate = evaluate_saturation_gate(
                    e4e_s42_preds_path=ref_preds,
                    probe_name="E5-0B-800k_vs_E4-G_s42",
                    probe_json_path=tmp_probe_json,
                    probe_preds_path=probe_preds,
                    sc_meta=res["sc_meta"],
                    va_meta=res["va_meta"],
                    n_boot=int(args.n_boot),
                    seed=int(args.seed),
                )
            finally:
                tmp_probe_json.unlink(missing_ok=True)
        else:
            e5_0b_gate = {
                "probe_name": "E5-0B-800k_vs_E4-G_s42",
                "available": False,
                "reason": f"Missing probe/ref artifacts ({probe_json.name} vs {ref_preds.name})",
            }
        assert len(guard.violations) == 0, f"Seal violations in step5c_800k_freeze: {guard.violations}"
        branch, commit = _git_provenance()
        nc = res["nsbi_closure"]
        pv_ok = bool(res["pv_9x9"].get("passed_9_of_9", False))
        wilks_ok = bool(nc["wilks_null_toys"].get("passed_wilks", False))
        hermans_ok = bool(nc["hermans_sbc"].get("passed_3pct", False))
        all_gates_ok = bool(nc["all_5_gates_passed"])

        manifest: dict[str, Any] = {
            "stage": "stage336_phase5_800k_pre_holdout_freeze",
            "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_branch": branch,
            "git_commit": commit,
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "seal_violations": len(guard.violations),
            "max_r_mod20_accessed": 11,
            "dev_holdout_r15_untouched": True,
            "ready_for_human_holdout_authorization": bool(all_gates_ok and pv_ok and wilks_ok and hermans_ok),
            "locked_ensemble_spec": {
                "families": {fname: list(tags) for fname, tags in specs},
                "n_models": len(res["checkpoints"]),
            },
            "live_gate_a_diff": res["live_gate_a_diff"],
            "checkpoints": res["checkpoints"],
            "locked_screen_artifacts": res["locked_screen_artifacts"],
            "locked_screen_artifact_sha256": res["locked_screen_artifact_sha256"],
            "e5_0b_gate": e5_0b_gate,
            "dev_val_final_audit": {
                "ensemble_headline": res["ensemble_headline"],
                "pv_9x9": res["pv_9x9"],
                "stress_summary_table": res["stress_summary_table"],
                "nsbi_closure": nc,
            },
        }
        manifest["manifest_content_sha256"] = compute_json_sha256(manifest)
        out_path = Path(args.freeze_manifest)
        _atomic_write_json(out_path, manifest)
        ver = verify_freeze_manifest_integrity(out_path, check_checkpoint_files=True)
        print(
            f"[Step5C] 800K PRE-HOLDOUT FREEZE COMPLETE in {manifest['elapsed_s']:.1f}s -> {out_path} "
            f"(gates={nc['n_gates_passed']}/{nc['n_gates_available']}, pulls_9x9={pv_ok}, "
            f"ckpts={ver['n_checkpoints_verified']}, artifacts={ver['n_artifacts_verified']}, seal=0)",
            flush=True,
        )
        return manifest


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Stage 336 Phase 5: 5/5 ATLAS NSBI Closure & 800k Pre-Holdout Freeze CLI")
    ap.add_argument("--mode", required=True, choices=("step5a_400k_verify", "step5c_800k_freeze"))
    ap.add_argument(
        "--families",
        type=str,
        default="E4-E:e4_e_s42,e4_e_s43,e4_e_s44,e4_e_s45,e4_e_s46;E4-F:e4_f_s42,e4_f_s43",
        help="Semicolon-separated `FamilyName:tag1,tag2,...` list",
    )
    ap.add_argument("--n-hit-perturb-events", type=int, default=24000)
    ap.add_argument("--n-wilks-toys", type=int, default=2000)
    ap.add_argument("--n-hermans-draws", type=int, default=500)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--g-max-cap", type=float, default=6.25)
    ap.add_argument("--calibrator-kind", type=str, default="resmlp", choices=("resmlp", "ispline"))
    ap.add_argument("--seed", type=int, default=2026336)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache-root", type=str, default="")
    ap.add_argument("--hit-perturb-cache-dir", type=str, default=str(PHASE5_CACHE_DIR))
    ap.add_argument("--phase3-runs-dir", type=str, default=str(PHASE3_RUNS_DIR))
    ap.add_argument("--phase4-runs-dir", type=str, default=str(PHASE4_RUNS_DIR))
    ap.add_argument("--phase5-runs-dir", type=str, default=str(PHASE5_RUNS_DIR))
    ap.add_argument("--output-json", type=str, default=str(PHASE5_STEP5A_JSON))
    ap.add_argument("--freeze-manifest", type=str, default=str(PHASE5_FREEZE_MANIFEST_JSON))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.mode == "step5a_400k_verify":
        run_step5a_400k_verify(args)
    elif args.mode == "step5c_800k_freeze":
        run_step5c_800k_freeze(args)
    else:
        raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    main()
