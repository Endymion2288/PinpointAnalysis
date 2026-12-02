r"""Stage 337 (Step 4D): One-Shot Zero-Tuning `Dev-Holdout (r == 15)` Blind Verification Evaluator.

Implements `stage337_step4d_holdout_protocol.md` §0, §2, and §3 strictly without editing ANY frozen
Stage 331–336 files (`FROZEN_DIFF_BYTES == 0` vs `c737903`):

  1. **Two-Key Anti-Accident Interlock (`enforce_two_key_holdout_interlock`)**:
     - Requires explicit `--i-confirm-human-holdout-authorization` CLI flag (`PermissionError` if omitted).
     - Runs live `verify_freeze_manifest_integrity(manifest_path, check_checkpoint_files=True)` and asserts
       `manifest["manifest_content_sha256"] == ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204`
       BEFORE opening any `r == 15` path.
  2. **Zero-Refit Frozen Inference (`run_frozen_manifest_evaluation`)**:
     - Reusable pure core shared by pre-unblinding `T3` bit-exact `Dev-Val (r == 11)` reproduction and
       the one-shot blind `Dev-Holdout (r == 15)` evaluation.
     - Enforces strict IEEE-754 FP32 (`allow_tf32 = False`, `use_amp = False`), live `Gate-A == 0.0` across
       all 4 model families (`E5-0B`, `Unified`, `AttnReg`, `ZeroMHA`), and the verified single-multiplication
       PV scale invariant (`eb_ens_mult[reg]` applied ONCE after `blender.blend_families(...)`).
  3. **Complete Blind Audit Suite**:
     - Full 7-group scorecard + `9/9` Student-t(`nu=3`) PV pulls + raw & temperature-`T` calibrated `probs4`
       + per-family standalone metrics & `4x4` `s_np` correlation matrix.
     - Locked `Dev-Screen` `Tong NP (delta=0.05)` & `Conformal CRC` thresholds at `alpha in {0.1, 0.05, 0.01, 0.001}`
       with exact Clopper-Pearson 95% confidence intervals.
     - Live `24,000`-event 5-systematic `Stress400` hit-perturbation audit + blind `5/5` Gate 3 quadratic morphing.
     - Single unified `g_cal` (`Bag5ResMLPCARLCalibrator`) -> Gate 1, Gate 2 (raw & finite-`N_cal`-adjusted),
       Gate 3, Gate 4 (`4` `E5-0B` seeds calibrated strictly on `Dev-Screen r == 10`), Gate 5, Dual `Z0_sys`
       for BOTH primary `10`-nuisance (`7` base + `3` SVD epistemic) AND pure-manifest zero-refit `7`-nuisance
       cross-check (`MC-yield`, `Physical 2t mc8588_exact`, `Physical 2t stage330_fiducial`), plus `2,000`-toy
       Wilks null calibration and `1,000`-draw Hermans SBC.
  4. **Immutable Provenance**:
     - Writes `step4d_holdout_r15_results.json` (with `results_content_sha256`) and `holdout_r15_preds.npz`
       atomically and locks both `chmod 0o444`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist
import torch

from analysis.flavour.gen5.nsbi_atlas import (
    LockedNSBIRouterConfig,
    NSBISystematicsConfig,
    assign_nsbi_channels_locked,
    atlas_five_gate_diagnostics,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    extract_phase2_headline,
    extract_phase2_meta,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    PHASE3_RUNS_DIR,
    Phase3CSRLoader,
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
    verify_freeze_manifest_integrity,
)
from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
    _build_pure_route_obs,
    _extract_gate2_observables,
    compute_pinpoint_2t_hllhc_weights,
)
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
    perturb_batch_escale_birks,
    perturb_batch_pix_dark_diffusion,
)
from analysis.flavour.gen5.phase5.models_phase5 import reload_phase5_checkpoint_model
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import (
    PHASE5_FREEZE_MANIFEST_JSON,
    PHASE5_RUNS_DIR,
    AsymmetricQuadraticMorphingRegressor,
    Bag5ResMLPCARLCalibrator,
    RegimeSimplexBlenderPhase5,
    WhitenedQuadraticNSBIEngine,
    _evaluate_phase5_gate3_quadratic,
    _locate_run_entry,
    align_phase5_quadratic_tangents_to_nsbi_base7,
    apply_bagged_resmlp_carl,
    fit_bagged_resmlp_carl,
    run_phase5_hermans_sbc,
    run_phase5_wilks_null_toys,
    whitened_discovery_test,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    verify_gen5_truth_invariance,
)

# ---------------------------------------------------------------------------
# Locked Stage 336 Cryptographic Constants & Canonical Stage 337 Output Paths
# ---------------------------------------------------------------------------

LOCKED_STAGE336_MANIFEST_PATH: Path = PHASE5_FREEZE_MANIFEST_JSON
LOCKED_STAGE336_MANIFEST_SHA256: str = "ab44f17b4286cc7ed2d4a3d98bb850880c968acb0711e473b29f591dbe1ed204"
LOCKED_DEV_VAL_G_CAL_HASH: str = "040429f1a4405c2e7e2b690c46ee833d174e6b8fd4cfbb0e9f67a00782d440b3"

DEFAULT_HOLDOUT_CSR_PATH: Path = GEN5_CACHE_ROOT / "dev_holdout_csr.npz"
DEFAULT_STEP4D_OUT_DIR: Path = GEN5_RESULTS_ROOT / "step4d_holdout_r15"
DEFAULT_RESULTS_JSON_PATH: Path = DEFAULT_STEP4D_OUT_DIR / "step4d_holdout_r15_results.json"
DEFAULT_PREDS_NPZ_PATH: Path = DEFAULT_STEP4D_OUT_DIR / "holdout_r15_preds.npz"


# ---------------------------------------------------------------------------
# 1. Two-Key Anti-Accident Interlock & Manifest Verification (§0.4)
# ---------------------------------------------------------------------------


def verify_locked_stage336_manifest(
    manifest_path: Path | str = LOCKED_STAGE336_MANIFEST_PATH,
    *,
    expected_manifest_sha256: str = LOCKED_STAGE336_MANIFEST_SHA256,
    check_checkpoint_files: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Cryptographically verify the immutable Stage 336 Pre-Holdout Freeze Manifest."""
    mpath = Path(manifest_path)
    if not mpath.is_file():
        raise FileNotFoundError(f"Locked Stage 336 freeze manifest not found: {mpath}")
    ver = verify_freeze_manifest_integrity(mpath, check_checkpoint_files=bool(check_checkpoint_files))
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    actual_sha = str(manifest.get("manifest_content_sha256", ""))
    if expected_manifest_sha256 and actual_sha != str(expected_manifest_sha256):
        raise ValueError(
            f"Stage 336 manifest_content_sha256 mismatch: got {actual_sha!r}, "
            f"expected locked {expected_manifest_sha256!r}"
        )
    if int(manifest.get("seal_violations", -1)) != 0:
        raise ValueError(f"Parent freeze manifest has non-zero seal_violations: {manifest.get('seal_violations')}")
    return manifest, ver


def enforce_two_key_holdout_interlock(
    manifest_path: Path | str = LOCKED_STAGE336_MANIFEST_PATH,
    *,
    human_authorized: bool,
    expected_manifest_sha256: str = LOCKED_STAGE336_MANIFEST_SHA256,
    check_checkpoint_files: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Enforce BOTH keys of the Stage 337 §0.4 Anti-Accident Interlock BEFORE any `r == 15` access."""
    if not bool(human_authorized):
        raise PermissionError(
            "Stage 337 Step 4D Two-Key Interlock BLOCKED: explicit "
            "--i-confirm-human-holdout-authorization flag is required before opening any Dev-Holdout (r == 15) file."
        )
    return verify_locked_stage336_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        check_checkpoint_files=check_checkpoint_files,
    )


def _enable_strict_fp32_determinism() -> None:
    """Disable TF32 on NVIDIA Ampere/Hopper GPUs for exact IEEE-754 FP32 reproducibility (§2.2.2)."""
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


# ---------------------------------------------------------------------------
# 2. Statistical Helpers: Clopper-Pearson CIs, Locked Cuts, Temperature Probs
# ---------------------------------------------------------------------------


def _clopper_pearson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval for `k` successes in `n` trials."""
    if n <= 0:
        return 0.0, 1.0
    k_i = int(np.clip(k, 0, n))
    lo = 0.0 if k_i == 0 else float(beta_dist.ppf(alpha / 2.0, k_i, n - k_i + 1))
    hi = 1.0 if k_i == n else float(beta_dist.ppf(1.0 - alpha / 2.0, k_i + 1, n - k_i))
    return lo, hi


def _evaluate_locked_cuts(
    s_np: np.ndarray,
    y4: np.ndarray,
    cuts_dict: Mapping[str, Mapping[str, Any]],
    *,
    method_name: str,
) -> dict[str, Any]:
    """Evaluate exact frozen `Dev-Screen` scalar thresholds on blind target split (ZERO refit!)."""
    s = np.asarray(s_np, dtype=np.float64).reshape(-1)
    y = np.asarray(y4, dtype=np.int64).reshape(-1)
    m_bg = y != 2
    m_sig = y == 2
    n_bg = int(np.sum(m_bg))
    n_sig = int(np.sum(m_sig))
    s_bg = s[m_bg]
    s_sig = s[m_sig]

    per_alpha: dict[str, Any] = {}
    all_within_ci95 = True
    all_le_alpha = True
    for a in (0.10, 0.05, 0.01, 0.001):
        key = f"alpha_{a:g}"
        if key not in cuts_dict:
            continue
        entry = cuts_dict[key]
        thr = float(entry["threshold"])
        k_bg = int(np.sum(s_bg >= thr))
        k_sig = int(np.sum(s_sig >= thr))
        fpr = float(k_bg / max(n_bg, 1))
        tpr = float(k_sig / max(n_sig, 1))
        fpr_lo, fpr_hi = _clopper_pearson_ci(k_bg, n_bg, alpha=0.05)
        tpr_lo, tpr_hi = _clopper_pearson_ci(k_sig, n_sig, alpha=0.05)
        le_a = bool(fpr <= a)
        # Significant excess only if 95% lower Clopper-Pearson bound exceeds alpha
        within_ci = bool(fpr_lo <= a)
        all_le_alpha = all_le_alpha and le_a
        all_within_ci95 = all_within_ci95 and within_ci
        per_alpha[key] = {
            "alpha": float(a),
            "locked_threshold": thr,
            "n_bg_pass": k_bg,
            "n_bg_tot": n_bg,
            "empirical_fpr": fpr,
            "fpr_ci95_lo": fpr_lo,
            "fpr_ci95_hi": fpr_hi,
            "fpr_le_alpha": le_a,
            "fpr_no_significant_excess_95ci": within_ci,
            "n_sig_pass": k_sig,
            "n_sig_tot": n_sig,
            "empirical_tpr": tpr,
            "tpr_ci95_lo": tpr_lo,
            "tpr_ci95_hi": tpr_hi,
        }
    return {
        "method": method_name,
        "per_alpha": per_alpha,
        "all_fpr_le_alpha": bool(all_le_alpha),
        "all_no_significant_excess_95ci": bool(all_within_ci95),
    }


def _compute_multiclass_nll_and_ece(
    probs4: np.ndarray,
    y4: np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, float]:
    """Compute unweighted 4-class NLL, accuracy, and top-1 Expected Calibration Error (ECE)."""
    p = np.clip(np.asarray(probs4, dtype=np.float64), 1e-7, 1.0)
    p = p / np.maximum(np.sum(p, axis=1, keepdims=True), 1e-12)
    y = np.asarray(y4, dtype=np.int64).reshape(-1)
    n = int(y.size)
    if n == 0:
        return {"nll": float("nan"), "ece": float("nan"), "acc": float("nan")}
    nll = float(-np.mean(np.log(p[np.arange(n), y])))
    pred = np.argmax(p, axis=1)
    conf = np.max(p, axis=1)
    corr = (pred == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for bi in range(int(n_bins)):
        if bi == int(n_bins) - 1:
            mb = (conf >= edges[bi]) & (conf <= edges[bi + 1])
        else:
            mb = (conf >= edges[bi]) & (conf < edges[bi + 1])
        cnt = int(np.sum(mb))
        if cnt > 0:
            ece += (cnt / float(n)) * abs(float(np.mean(corr[mb])) - float(np.mean(conf[mb])))
    return {"nll": nll, "ece": float(ece), "acc": float(np.mean(corr))}


def _apply_temperature_scaling_probs4(probs4: np.ndarray, temp_t: float) -> np.ndarray:
    """Apply frozen scalar temperature `T` to 4-class probabilities: `softmax(log(p) / T)`."""
    lp = np.log(np.clip(np.asarray(probs4, dtype=np.float64), 1e-7, 1.0)) / max(float(temp_t), 1e-4)
    lp = lp - np.max(lp, axis=1, keepdims=True)
    ep = np.exp(lp)
    return ep / np.maximum(np.sum(ep, axis=1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# 3. Deterministic FP32 Live 13-Model Inference & Gate-A Audit (§2.2.2, §2.2.4)
# ---------------------------------------------------------------------------


@torch.no_grad()
def _infer_multifamily_fp32(
    models_by_family: Sequence[Sequence[torch.nn.Module]],
    ctx: Mapping[str, Any],
    indices: np.ndarray,
    device: torch.device,
    *,
    perturb_fn: Any = None,
    batch_size: int = 512,
    collect_pv: bool = True,
) -> tuple[list[list[dict[str, np.ndarray]]], dict[str, np.ndarray]]:
    """Run pure-observable (`include_truth=False`) strict FP32 inference across all `13/13` models.

    Preserves the exact Stage 336 PV scale invariant: `reload_phase5_checkpoint_model` has already
    loaded each checkpoint's `eb_multipliers` into `model.regime_scale_mult`, so `o["scale_pv_mm"]`
    is used verbatim WITHOUT double-multiplication!
    """
    _enable_strict_fp32_determinism()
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
            obs_bufs["lead_inbore_p_gev"].append(
                torch.expm1(b["spec_feat"][:, 4].float().clamp(0.0, 2.0) * 8.0).cpu().numpy()
            )
        else:
            z0 = torch.zeros(pe_s.shape[0], dtype=torch.float32)
            obs_bufs["has_os_dimuon"].append(z0.numpy())
            obs_bufs["lead_inbore_p_gev"].append(z0.numpy())
        obs_bufs["pi0_em_frac"].append((front_pe / pe_s.clamp_min(1.0)).clamp(0.0, 1.0).cpu().numpy())

        for m_i, m in enumerate(flat_models):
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
    return grouped_preds, obs_cat


def _run_live_gate_a_all_families(
    models_by_family: Sequence[Sequence[torch.nn.Module]],
    fam_names: Sequence[str],
    fam_tags: Sequence[Sequence[str]],
    target_ctx: Mapping[str, Any],
    target_meta: Mapping[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Verify exact `Gate-A atol=0.0` truth invariance on an 8-event `Front30_obs` batch across ALL 4 families."""
    _enable_strict_fp32_determinism()
    f30_idx = np.flatnonzero(np.asarray(target_meta["regime_obs_id"], dtype=np.int64) == 0)[:8]
    probe_idx = f30_idx if len(f30_idx) >= 4 else np.arange(min(8, len(target_ctx["shard"])), dtype=np.int64)
    probe_loader = Phase3CSRLoader(
        target_ctx["shard"],
        probe_idx,
        batch_size=len(probe_idx),
        shuffle=False,
        include_truth=True,
        v_anchor_mm=target_ctx["v_anchor_mm"],
        has_si_obs=target_ctx["has_si_obs"],
        spec_feat=target_ctx["spec_feat"],
        global_feat=target_ctx["global_feat"],
    )
    probe_b = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in next(iter(probe_loader)).items()}
    del probe_loader

    per_family: dict[str, Any] = {}
    max_diff = 0.0
    all_passed = True
    for fname, fam_ms, tags in zip(fam_names, models_by_family, fam_tags):
        res = verify_gen5_truth_invariance(fam_ms[0], probe_b, atol=0.0)
        d_val = float(res["max_abs_diff"])
        passed = bool(res["passed"]) and (d_val == 0.0)
        per_family[str(fname)] = {
            "probe_tag": str(tags[0]),
            "passed": passed,
            "max_abs_diff": d_val,
        }
        max_diff = max(max_diff, d_val)
        all_passed = all_passed and passed
    del probe_b
    if not all_passed:
        raise RuntimeError(f"Live Step 4D Gate-A truth invariance FAILED across 4 families: {per_family}")
    return {
        "passed": True,
        "max_abs_diff": float(max_diff),
        "n_probe_events": int(len(probe_idx)),
        "per_family": per_family,
    }


def _run_blind_5syst_stress_and_gate3(
    *,
    models_by_family: Sequence[Sequence[torch.nn.Module]],
    blender: RegimeSimplexBlenderPhase5,
    target_ctx: Mapping[str, Any],
    target_preds: Mapping[str, np.ndarray],
    device: torch.device,
    n_hit_perturb_events: int = 24000,
    batch_size: int = 512,
    seed: int = 2026337,
) -> dict[str, Any]:
    """Run live FP32 5-systematic `Stress400` hit-perturbation + analytical reweight audit on blind target."""
    shard = target_ctx["shard"]
    n_tot = len(shard)
    y4 = np.asarray(shard["label_4"][:], dtype=np.int64)
    reg = np.asarray(shard["regime_obs_id"][:], dtype=np.int64)
    is_f30 = reg == 0
    is_charm = (y4 != 2) & (np.asarray(shard["charm_flag"][:], dtype=np.int64) > 0)
    is_w184 = np.asarray(shard["is_w184"][:], dtype=np.int64) > 0 if "is_w184" in shard else is_f30
    m_f30_tau_ch = is_f30 & ((y4 == 2) | (is_charm & is_w184))

    s_nom = np.asarray(target_preds.get("s_np", target_preds["s_tau"]), dtype=np.float64)
    p4_nom = np.asarray(target_preds["probs4"], dtype=np.float64)
    base_full_t1 = _weighted_tpr_at_fpr(s_nom, y4, 0.01)
    base_f30_t1 = _weighted_tpr_at_fpr(s_nom[is_f30], y4[is_f30], 0.01)
    base_f30_ba4 = _weighted_ba4(p4_nom[is_f30], y4[is_f30])
    base_f30_ch = _weighted_auroc_binary(s_nom[m_f30_tau_ch], y4[m_f30_tau_ch] == 2)

    w_ch_p, w_ch_m = compute_w184_charm_reweight(shard, rate_shift=0.25, frag_sigma=1.0)
    w_pol_p, w_pol_m = compute_tau_va_polarization_reweight(shard, pol_strength=1.0)
    w_fn_p, w_fn_m = compute_flux_nc_tail_reweight(shard, flux_shift=0.10, nc_shift=0.30, tail_sigma=1.0)

    idx_hit = build_hit_perturb_indices(shard, n_total=min(int(n_hit_perturb_events), n_tot), seed=int(seed))
    eval_mask_hit = np.zeros(n_tot, dtype=bool)
    eval_mask_hit[idx_hit] = True
    reg_hit = reg[idx_hit]

    def _run_one(fn: Any) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        gp, ob = _infer_multifamily_fp32(
            models_by_family, target_ctx, idx_hit, device, perturb_fn=fn, batch_size=batch_size, collect_pv=False
        )
        return blender.blend_families(gp, reg_hit), ob

    es_p, es_ob_p = _run_one(lambda b: perturb_batch_escale_birks(b, escale_mult=1.05, birks_strength=0.0))
    es_m, es_ob_m = _run_one(lambda b: perturb_batch_escale_birks(b, escale_mult=0.95, birks_strength=0.0))
    birks_pr, _ = _run_one(lambda b: perturb_batch_escale_birks(b, escale_mult=1.0, birks_strength=0.35))
    px_p, px_ob_p = _run_one(lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.35, seed=int(seed) + 201))
    px_m, px_ob_m = _run_one(lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=0.0, diffusion_frac=0.0, seed=int(seed) + 202))
    px_48, _ = _run_one(lambda b: perturb_batch_pix_dark_diffusion(b, dark_rate=1e-5, diffusion_frac=0.25, seed=int(seed) + 203))
    pixdark_audit = evaluate_pixdark_false_front30_rate(shard, dark_rate=1e-5, seed=int(seed) + 301)

    y4_h = y4[idx_hit]
    f30_h = reg_hit == 0
    m_ch_h = m_f30_tau_ch[idx_hit]
    nom_h_full_t1 = _weighted_tpr_at_fpr(s_nom[idx_hit], y4_h, 0.01)
    nom_h_f30_t1 = _weighted_tpr_at_fpr(s_nom[idx_hit][f30_h], y4_h[f30_h], 0.01)
    nom_h_f30_ba4 = _weighted_ba4(p4_nom[idx_hit][f30_h], y4_h[f30_h])
    nom_h_f30_ch = _weighted_auroc_binary(s_nom[idx_hit][m_ch_h], y4_h[m_ch_h] == 2)

    def _delta_hit(pr: Mapping[str, np.ndarray]) -> dict[str, float]:
        s_h = np.asarray(pr["s_np"], dtype=np.float64)
        p4_h = np.asarray(pr["probs4"], dtype=np.float64)
        return {
            "delta_full_t1_pp": float(_weighted_tpr_at_fpr(s_h, y4_h, 0.01) - nom_h_full_t1),
            "delta_f30_t1_pp": float(_weighted_tpr_at_fpr(s_h[f30_h], y4_h[f30_h], 0.01) - nom_h_f30_t1),
            "delta_f30_ba4_pp": float(_weighted_ba4(p4_h[f30_h], y4_h[f30_h]) - nom_h_f30_ba4),
            "delta_f30_charm": float(_weighted_auroc_binary(s_h[m_ch_h], y4_h[m_ch_h] == 2) - nom_h_f30_ch),
        }

    def _delta_rew(wp: np.ndarray, wm: np.ndarray) -> dict[str, float]:
        return {
            "delta_full_t1_pp": float(_weighted_tpr_at_fpr(s_nom, y4, 0.01, weights=wp) - base_full_t1),
            "delta_full_t1_minus_pp": float(_weighted_tpr_at_fpr(s_nom, y4, 0.01, weights=wm) - base_full_t1),
            "delta_f30_t1_pp": float(_weighted_tpr_at_fpr(s_nom[is_f30], y4[is_f30], 0.01, weights=wp[is_f30]) - base_f30_t1),
            "delta_f30_t1_minus_pp": float(_weighted_tpr_at_fpr(s_nom[is_f30], y4[is_f30], 0.01, weights=wm[is_f30]) - base_f30_t1),
            "delta_f30_ba4_pp": float(_weighted_ba4(p4_nom[is_f30], y4[is_f30], weights=wp[is_f30]) - base_f30_ba4),
            "delta_f30_charm": float(_weighted_auroc_binary(s_nom[m_f30_tau_ch], y4[m_f30_tau_ch] == 2, weights=wp[m_f30_tau_ch]) - base_f30_ch),
        }

    def _obs3(pr: Mapping[str, np.ndarray], ob: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            "s_np": np.asarray(pr.get("s_np", pr["s_tau"]), dtype=np.float64),
            "log1p_scint_pe": np.log1p(np.maximum(np.asarray(ob["scint_pe_sum"], dtype=np.float64), 0.0)),
            "pi0_em_frac": np.asarray(ob["pi0_em_frac"], dtype=np.float64),
        }

    pe_nom = np.maximum(np.asarray(shard["scint_pe_sum"][:], dtype=np.float64), 0.0)
    fr_nom = np.maximum(np.asarray(shard["scint_front_pe_sum"][:], dtype=np.float64), 0.0)
    obs_nom_3 = {
        "s_np": s_nom,
        "log1p_scint_pe": np.log1p(pe_nom),
        "pi0_em_frac": np.clip(fr_nom / np.maximum(pe_nom, 1.0), 0.0, 1.0),
    }

    has_os_di = np.asarray(shard["has_os_dimuon"][:], dtype=bool) if "has_os_dimuon" in shard else np.zeros(n_tot, dtype=bool)
    cr_di_nom = float(np.sum(has_os_di & (y4 != 2)))
    cr_di_p = float(np.sum(w_ch_p[has_os_di & (y4 != 2)]))
    cr_di_m = float(np.sum(w_ch_m[has_os_di & (y4 != 2)]))

    es_p_d, es_m_d, birks_d = _delta_hit(es_p), _delta_hit(es_m), _delta_hit(birks_pr)
    px_48_d, px_p_d = _delta_hit(px_48), _delta_hit(px_p)
    ch_d, pol_d, fn_d = _delta_rew(w_ch_p, w_ch_m), _delta_rew(w_pol_p, w_pol_m), _delta_rew(w_fn_p, w_fn_m)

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
            "tau_mean_w_plus": float(np.mean(w_pol_p[y4 == 2])),
            "tau_mean_w_minus": float(np.mean(w_pol_m[y4 == 2])),
        },
        "flux_nc_tail": fn_d,
    }

    m_bg_h, m_bg, m_sig = (y4_h != 2), (y4 != 2), (y4 == 2)
    gate3_shifted_realizations = {
        "escale_birks": {
            "obs_plus": {k: v[m_bg_h] for k, v in _obs3(es_p, es_ob_p).items()},
            "obs_minus": {k: v[m_bg_h] for k, v in _obs3(es_m, es_ob_m).items()},
            "w_plus": np.ones(int(np.sum(m_bg_h)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_h)), dtype=np.float64),
            "eval_mask": eval_mask_hit,
            "is_signal_only": False,
        },
        "pix_dark_diff": {
            "obs_plus": {k: v[m_bg_h] for k, v in _obs3(px_p, px_ob_p).items()},
            "obs_minus": {k: v[m_bg_h] for k, v in _obs3(px_m, px_ob_m).items()},
            "w_plus": np.ones(int(np.sum(m_bg_h)), dtype=np.float64),
            "w_minus": np.ones(int(np.sum(m_bg_h)), dtype=np.float64),
            "eval_mask": eval_mask_hit,
            "is_signal_only": False,
            "one_sided_positive": True,
        },
        "w184_charm_frag": {
            "obs_plus": {k: v[m_bg] for k, v in obs_nom_3.items()},
            "obs_minus": {k: v[m_bg] for k, v in obs_nom_3.items()},
            "w_plus": w_ch_p[m_bg],
            "w_minus": w_ch_m[m_bg],
            "eval_mask": np.ones(n_tot, dtype=bool),
            "is_signal_only": False,
        },
        "tau_pol_va": {
            "obs_plus": {k: v[m_sig] for k, v in obs_nom_3.items()},
            "obs_minus": {k: v[m_sig] for k, v in obs_nom_3.items()},
            "w_plus": w_pol_p[m_sig],
            "w_minus": w_pol_m[m_sig],
            "eval_mask": np.ones(n_tot, dtype=bool),
            "is_signal_only": True,
        },
        "flux_nc_tail": {
            "obs_plus": {k: v[m_bg] for k, v in obs_nom_3.items()},
            "obs_minus": {k: v[m_bg] for k, v in obs_nom_3.items()},
            "w_plus": w_fn_p[m_bg],
            "w_minus": w_fn_m[m_bg],
            "eval_mask": np.ones(n_tot, dtype=bool),
            "is_signal_only": False,
        },
    }
    return {
        "stress_summary_table": stress_summary_table,
        "gate3_shifted_realizations": gate3_shifted_realizations,
        "pixdark_audit": pixdark_audit,
        "n_hit_perturb_events": int(idx_hit.size),
    }


def _compute_per_family_breakdown(
    fam_names: Sequence[str],
    grouped_target_preds: Sequence[Sequence[Mapping[str, np.ndarray]]],
    target_meta: Mapping[str, Any],
) -> dict[str, Any]:
    """Compute standalone per-family `target` headline metrics and pairwise `s_np` correlation matrix."""
    y4 = np.asarray(target_meta["label_4"], dtype=np.int64).reshape(-1)
    reg = np.asarray(target_meta["regime_obs_id"], dtype=np.int64).reshape(-1)
    is_f30 = reg == 0
    is_scint = reg == 2
    hc = np.asarray(target_meta.get("charm_flag", np.zeros_like(y4)), dtype=np.int64).reshape(-1) > 0
    is_w184 = np.asarray(target_meta.get("is_w184", is_f30.astype(np.int64)), dtype=np.int64).reshape(-1) > 0
    m_f30_w184_ch = is_f30 & ((y4 == 2) | ((y4 != 2) & hc & is_w184))

    per_family: dict[str, Any] = {}
    snp_vecs: list[np.ndarray] = []
    for fname, plist in zip(fam_names, grouped_target_preds):
        s_np = np.mean([np.asarray(p["s_np"], dtype=np.float64) for p in plist], axis=0)
        lp4 = np.mean([np.log(np.clip(np.asarray(p["probs4"], dtype=np.float64), 1e-7, 1.0)) for p in plist], axis=0)
        lp4 = lp4 - np.max(lp4, axis=1, keepdims=True)
        p4 = np.exp(lp4)
        p4 = p4 / np.maximum(np.sum(p4, axis=1, keepdims=True), 1e-12)
        snp_vecs.append(s_np)
        nll_full = _compute_multiclass_nll_and_ece(p4, y4)["nll"]
        nll_f30 = _compute_multiclass_nll_and_ece(p4[is_f30], y4[is_f30])["nll"]
        per_family[str(fname)] = {
            "n_seeds": int(len(plist)),
            "Full_Target_BA4_pct": float(_weighted_ba4(p4, y4)),
            "Full_Target_NLL": float(nll_full),
            "Full_Target_Tau_at_1pct_FPR_pct": float(_weighted_tpr_at_fpr(s_np, y4, 0.01)),
            "Full_Target_Tau_at_0p1pct_FPR_pct": float(_weighted_tpr_at_fpr(s_np, y4, 0.001)),
            "Front30_obs_BA4_pct": float(_weighted_ba4(p4[is_f30], y4[is_f30])),
            "Front30_obs_NLL": float(nll_f30),
            "Front30_obs_Tau_at_1pct_FPR_pct": float(_weighted_tpr_at_fpr(s_np[is_f30], y4[is_f30], 0.01)),
            "Front30_obs_Tau_at_0p1pct_FPR_pct": float(_weighted_tpr_at_fpr(s_np[is_f30], y4[is_f30], 0.001)),
            "Front30_obs_Tau_vs_W184_Charm_AUROC": float(_weighted_auroc_binary(s_np[m_f30_w184_ch], y4[m_f30_w184_ch] == 2)),
            "ScintOnly_obs_BA4_pct": float(_weighted_ba4(p4[is_scint], y4[is_scint])),
            "ScintOnly_obs_Tau_at_1pct_FPR_pct": float(_weighted_tpr_at_fpr(s_np[is_scint], y4[is_scint], 0.01)),
        }

    k_fam = len(snp_vecs)
    corr_mat = np.ones((k_fam, k_fam), dtype=np.float64)
    for i in range(k_fam):
        for j in range(i + 1, k_fam):
            r = float(np.corrcoef(snp_vecs[i], snp_vecs[j])[0, 1])
            corr_mat[i, j] = r
            corr_mat[j, i] = r
    return {
        "family_names": [str(f) for f in fam_names],
        "per_family": per_family,
        "s_np_pearson_corr_matrix": corr_mat.tolist(),
    }


def _evaluate_dual_z0_block(
    *,
    g_cal: np.ndarray,
    ch_id: np.ndarray,
    y4: np.ndarray,
    has_charm: np.ndarray | None,
    w_mc: np.ndarray,
    tb1: np.ndarray,
    tb2: np.ndarray,
    ts1: np.ndarray,
    ts2: np.ndarray,
    ensemble_log_ratios: np.ndarray | None,
    syst_cfg: NSBISystematicsConfig,
    mc_key_name: str,
) -> tuple[dict[str, Any], WhitenedQuadraticNSBIEngine]:
    """Evaluate MC-yield, Physical 2t exact, and Physical 2t fiducial engines + Asimov stationarity."""
    eng_mc = WhitenedQuadraticNSBIEngine(
        g_cal,
        ch_id,
        y4,
        has_charm=has_charm,
        event_weights=w_mc,
        tangents_bkg=tb1,
        tangents_sig=ts1,
        tangents_bkg_quad=tb2,
        tangents_sig_quad=ts2,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=syst_cfg,
    )
    disc_mc = whitened_discovery_test(eng_mc, compute_mu_se=True)
    stat_mc = eng_mc.asimov_stationarity_check()
    bin_mc = float(eng_mc.binned_reference_z0(n_bins_per_channel=4))

    w_2t_exact = compute_pinpoint_2t_hllhc_weights(
        y4, has_charm, base_weights=w_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact"
    )
    eng_2t_exact = WhitenedQuadraticNSBIEngine(
        g_cal,
        ch_id,
        y4,
        has_charm=has_charm,
        event_weights=w_2t_exact,
        tangents_bkg=tb1,
        tangents_sig=ts1,
        tangents_bkg_quad=tb2,
        tangents_sig_quad=ts2,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=syst_cfg,
    )
    disc_2t = whitened_discovery_test(eng_2t_exact, compute_mu_se=True)
    stat_2t = eng_2t_exact.asimov_stationarity_check()
    bin_2t = float(eng_2t_exact.binned_reference_z0(n_bins_per_channel=4))

    w_2t_fid = compute_pinpoint_2t_hllhc_weights(
        y4, has_charm, base_weights=w_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="stage330_fiducial"
    )
    eng_2t_fid = WhitenedQuadraticNSBIEngine(
        g_cal,
        ch_id,
        y4,
        has_charm=has_charm,
        event_weights=w_2t_fid,
        tangents_bkg=tb1,
        tangents_sig=ts1,
        tangents_bkg_quad=tb2,
        tangents_sig_quad=ts2,
        ensemble_log_ratios=ensemble_log_ratios,
        syst_cfg=syst_cfg,
    )
    disc_2t_fid = whitened_discovery_test(eng_2t_fid, compute_mu_se=True)
    stat_2t_fid = eng_2t_fid.asimov_stationarity_check()

    block = {
        "n_phys_nuis": int(eng_2t_exact.n_phys_nuis),
        "n_bb_nuis": int(eng_2t_exact.n_bb_nuis),
        "has_ensemble_epistemic_nuis": bool(ensemble_log_ratios is not None),
        mc_key_name: {
            "yield_scale": "MC_YIELD_NOT_2T_HLLHC",
            "z0_sys": float(disc_mc["z0"]),
            "q0_sys": float(disc_mc["q0"]),
            "z0_binned_4sub": bin_mc,
            "unbinned_over_binned_ratio": float(disc_mc["z0"] / max(bin_mc, 1e-12)),
            "mu_hat": float(disc_mc["mu_hat"]),
            "sigma_mu_profile": float(disc_mc.get("sigma_mu_profile", float("nan"))),
            "converged": bool(disc_mc["converged"]),
            "asimov_max_abs_grad": float(stat_mc["grad_inf_norm"]),
            "asimov_stationarity_passed": bool(stat_mc["grad_inf_norm"] < 1e-6),
        },
        "physical_2t_hllhc_mc8588_exact": {
            "yield_scale": "PHYSICAL_2T_HLLHC_40_13300_MC8588_EXACT",
            "z0_sys_2t": float(disc_2t["z0"]),
            "q0_sys_2t": float(disc_2t["q0"]),
            "z0_binned_4sub_2t": bin_2t,
            "unbinned_over_binned_ratio_2t": float(disc_2t["z0"] / max(bin_2t, 1e-12)),
            "mu_hat": float(disc_2t["mu_hat"]),
            "sigma_mu_profile": float(disc_2t.get("sigma_mu_profile", float("nan"))),
            "converged": bool(disc_2t["converged"]),
            "asimov_max_abs_grad": float(stat_2t["grad_inf_norm"]),
            "asimov_stationarity_passed": bool(stat_2t["grad_inf_norm"] < 1e-6),
        },
        "physical_2t_hllhc_stage330_fiducial": {
            "yield_scale": "PHYSICAL_2T_HLLHC_40_13300_STAGE330_FIDUCIAL",
            "z0_sys_2t": float(disc_2t_fid["z0"]),
            "q0_sys_2t": float(disc_2t_fid["q0"]),
            "mu_hat": float(disc_2t_fid["mu_hat"]),
            "sigma_mu_profile": float(disc_2t_fid.get("sigma_mu_profile", float("nan"))),
            "converged": bool(disc_2t_fid["converged"]),
            "asimov_max_abs_grad": float(stat_2t_fid["grad_inf_norm"]),
            "asimov_stationarity_passed": bool(stat_2t_fid["grad_inf_norm"] < 1e-6),
        },
    }
    return block, eng_2t_exact


def _build_preregistered_acceptance_audit(
    *,
    headline: Mapping[str, Any],
    pv_9x9: Mapping[str, Any],
    tong_audit: Mapping[str, Any],
    crc_audit: Mapping[str, Any],
    atlas_diag: Mapping[str, Any],
    dual_z0: Mapping[str, Any],
    hermans_res: Mapping[str, Any],
    wilks_res: Mapping[str, Any],
    stress_table: Mapping[str, Any],
    gate_a_live: Mapping[str, Any],
    seal_violations: int,
    parent_manifest: Mapping[str, Any],
) -> dict[str, Any]:
    """Read-only comparison against the pre-registered §3 acceptance table (ZERO retuning!)."""
    ref_hl = parent_manifest.get("dev_val_final_audit", {}).get("ensemble_headline", {})
    g1 = atlas_diag["gate1_carl_calibration"]
    g2 = atlas_diag["gate2_reweighting_closure"]
    g3 = atlas_diag["gate3_morphing_closure"]
    g4 = atlas_diag["gate4_ensemble_stability"]
    g5 = atlas_diag["gate5_unbinned_vs_binned"]
    dz_2t = dual_z0["physical_2t_hllhc_mc8588_exact"]
    dz_mc_key = "dev_holdout_mc_yield" if "dev_holdout_mc_yield" in dual_z0 else "dev_val_mc_yield"
    dz_mc = dual_z0[dz_mc_key]
    px_s = stress_table.get("pix_dark_diff", {})

    checks: dict[str, dict[str, Any]] = {
        "blinding_and_truth_invariance": {
            "observed": {"seal_violations": int(seal_violations), "gate_a_diff": float(gate_a_live["max_abs_diff"])},
            "status": "PASS" if (int(seal_violations) == 0 and float(gate_a_live["max_abs_diff"]) == 0.0) else "ABORT",
        },
        "full_target_t1_pct": {
            "dev_val_ref": ref_hl.get("Full_Target_Tau_at_1pct_FPR_pct"),
            "observed": float(headline["Full_Target_Tau_at_1pct_FPR_pct"]),
            "threshold": ">= 20.5%",
            "status": "PASS" if float(headline["Full_Target_Tau_at_1pct_FPR_pct"]) >= 20.5 else "WARN",
        },
        "full_target_t0p1_pct": {
            "dev_val_ref": ref_hl.get("Full_Target_Tau_at_0p1pct_FPR_pct"),
            "observed": float(headline["Full_Target_Tau_at_0p1pct_FPR_pct"]),
            "threshold": ">= 8.2%",
            "status": "PASS" if float(headline["Full_Target_Tau_at_0p1pct_FPR_pct"]) >= 8.2 else "WARN",
        },
        "full_target_ba4_pct": {
            "dev_val_ref": ref_hl.get("Full_Target_BA4_pct"),
            "observed": float(headline["Full_Target_BA4_pct"]),
            "threshold": ">= 57.0%",
            "status": "PASS" if float(headline["Full_Target_BA4_pct"]) >= 57.0 else "WARN",
        },
        "front30_t1_pct": {
            "dev_val_ref": ref_hl.get("Front30_obs_Tau_at_1pct_FPR_pct"),
            "observed": float(headline["Front30_obs_Tau_at_1pct_FPR_pct"]),
            "threshold": ">= 26.5%",
            "status": "PASS" if float(headline["Front30_obs_Tau_at_1pct_FPR_pct"]) >= 26.5 else "WARN",
        },
        "front30_ba4_pct": {
            "dev_val_ref": ref_hl.get("Front30_obs_BA4_pct"),
            "observed": float(headline["Front30_obs_BA4_pct"]),
            "threshold": ">= 68.5%",
            "status": "PASS" if float(headline["Front30_obs_BA4_pct"]) >= 68.5 else "WARN",
        },
        "front30_w184_and_charm_auroc": {
            "dev_val_ref": [ref_hl.get("Front30_obs_Tau_vs_W184_Charm_AUROC"), ref_hl.get("Front30_obs_Charm_Head_AUROC")],
            "observed": [float(headline["Front30_obs_Tau_vs_W184_Charm_AUROC"]), float(headline["Front30_obs_Charm_Head_AUROC"])],
            "threshold": ">= 0.850 / >= 0.740",
            "status": "PASS"
            if (float(headline["Front30_obs_Tau_vs_W184_Charm_AUROC"]) >= 0.850 and float(headline["Front30_obs_Charm_Head_AUROC"]) >= 0.740)
            else "WARN",
        },
        "scintonly_t1_pct": {
            "dev_val_ref": ref_hl.get("ScintOnly_obs_Tau_at_1pct_FPR_pct"),
            "observed": float(headline["ScintOnly_obs_Tau_at_1pct_FPR_pct"]),
            "threshold": ">= 20.0%",
            "status": "PASS" if float(headline["ScintOnly_obs_Tau_at_1pct_FPR_pct"]) >= 20.0 else "WARN",
        },
        "front30_pv_xy_and_dz_mm": {
            "dev_val_ref": [ref_hl.get("Front30_obs_PV_XY_median_mm"), ref_hl.get("Front30_obs_PV_abs_dZ_median_mm")],
            "observed": [float(headline["Front30_obs_PV_XY_median_mm"]), float(headline["Front30_obs_PV_abs_dZ_median_mm"])],
            "threshold": "<= 0.200 mm / <= 1.85 mm",
            "status": "PASS"
            if (float(headline["Front30_obs_PV_XY_median_mm"]) <= 0.200 and float(headline["Front30_obs_PV_abs_dZ_median_mm"]) <= 1.85)
            else "WARN",
        },
        "eb_pv_pulls_9_of_9": {
            "observed": f"{pv_9x9.get('n_pulls_in_band', 0)}/{pv_9x9.get('n_pulls_evaluated', 9)}",
            "threshold": "9/9 in [0.85, 1.15]",
            "status": "PASS" if bool(pv_9x9.get("passed_9_of_9", False)) else "WARN",
        },
        "tong_np_locked_cuts": {
            "observed_all_no_excess_95ci": bool(tong_audit["all_no_significant_excess_95ci"]),
            "observed_all_le_alpha": bool(tong_audit["all_fpr_le_alpha"]),
            "status": "PASS" if bool(tong_audit["all_no_significant_excess_95ci"]) else "WARN",
        },
        "conformal_crc_locked_cuts": {
            "observed_all_no_excess_95ci": bool(crc_audit["all_no_significant_excess_95ci"]),
            "status": "PASS" if bool(crc_audit["all_no_significant_excess_95ci"]) else "WARN",
        },
        "atlas_gate1_carl_slope": {
            "observed": float(g1["max_abs_slope_err"]),
            "threshold": "<= 0.050 (WARN 0.050-0.060)",
            "status": "PASS" if float(g1["max_abs_slope_err"]) <= 0.050 else ("WARN" if float(g1["max_abs_slope_err"]) <= 0.060 else "INVESTIGATE"),
        },
        "atlas_gate2_finite_ncal_adj": {
            "observed": float(g2["gate2_finite_ncal_adjusted"]),
            "observed_raw": float(g2["gate2_raw_mean_chi2_ndof"]),
            "threshold": "< 1.30",
            "status": "PASS" if bool(g2["passed_finite_ncal_adjusted"]) else "WARN",
        },
        "atlas_gate3_live_5syst_morphing": {
            "observed_max": float(g3["max_systematic_chi2_ndof"]),
            "observed_mean": float(g3["mean_chi2_ndof"]),
            "threshold": "5/5 < 1.30",
            "status": "PASS" if bool(g3["passed"]) else "WARN",
        },
        "atlas_gate4_mc_cv": {
            "observed_mc_cv_pct": float(g4["z0_cv_pct"]),
            "observed_2t_cv_pct": float(g4["physical_2t_hllhc"]["z0_cv_pct"]),
            "all_seeds_converged": bool(g4["all_seeds_converged"] and g4["physical_2t_hllhc"]["all_seeds_converged"]),
            "threshold": "MC CV <= 5.0% & 4/4 converged",
            "status": "PASS" if (float(g4["z0_cv_pct"]) <= 5.0 and bool(g4["all_seeds_converged"])) else "WARN",
        },
        "atlas_gate5_unbinned_vs_binned": {
            "observed_2t_ratio": float(g5["unbinned_over_binned_ratio_2t"]),
            "observed_mc_ratio": float(g5["unbinned_over_binned_ratio"]),
            "threshold": ">= 3.0x (2t) & >= 4.5x (MC)",
            "status": "PASS"
            if (float(g5["unbinned_over_binned_ratio_2t"]) >= 3.0 and float(g5["unbinned_over_binned_ratio"]) >= 4.5)
            else "WARN",
        },
        "dual_z0_2t_exact_and_convergence": {
            "observed_z0_2t": float(dz_2t["z0_sys_2t"]),
            "observed_z0_mc": float(dz_mc["z0_sys"]),
            "converged": bool(dz_2t["converged"] and dz_mc["converged"]),
            "max_abs_grad": max(float(dz_2t["asimov_max_abs_grad"]), float(dz_mc["asimov_max_abs_grad"])),
            "threshold": "Z0_2t >= 0.95 & conv & max|grad| < 1e-6",
            "status": "PASS"
            if (
                float(dz_2t["z0_sys_2t"]) >= 0.95
                and bool(dz_2t["converged"])
                and bool(dz_mc["converged"])
                and float(dz_2t["asimov_max_abs_grad"]) < 1e-6
            )
            else "WARN",
        },
        "hermans_sbc": {
            "skipped": bool(hermans_res.get("skipped", False)),
            "observed_max_err": float(hermans_res.get("max_abs_coverage_error", float("nan"))),
            "threshold": "<= 0.030",
            "status": "SKIPPED"
            if bool(hermans_res.get("skipped", False))
            else ("PASS" if float(hermans_res.get("max_abs_coverage_error", 1.0)) <= 0.030 else "WARN"),
        },
        "wilks_null_toys": {
            "skipped": bool(wilks_res.get("skipped", False)),
            "observed_emp_rate_1p645": float(wilks_res.get("emp_rate_z_gt_1p645", float("nan"))),
            "converged_frac": float(wilks_res.get("converged_frac", float("nan"))),
            "threshold": "emp(Z>1.645) <= 6.0% & 100% converged",
            "status": "SKIPPED"
            if bool(wilks_res.get("skipped", False))
            else (
                "PASS"
                if (float(wilks_res.get("emp_rate_z_gt_1p645", 1.0)) <= 0.060 and float(wilks_res.get("converged_frac", 0.0)) >= 0.999)
                else "WARN"
            ),
        },
        "pixdark_false_front30_and_ba4_drop": {
            "observed_false_rate": float(px_s.get("false_front30_rate", float("nan"))),
            "observed_ba4_drop_pp": float(px_s.get("delta_f30_ba4_pp", float("nan"))),
            "threshold": "< 1e-6 & F30 BA4 drop >= -0.80 pp",
            "status": "PASS"
            if (bool(px_s.get("passed_false_f30_lt_1e6", False)) and bool(px_s.get("passed_ba4_drop_ge_m0p8pp", False)))
            else ("SKIPPED" if not px_s else "WARN"),
        },
    }

    n_eval = sum(1 for v in checks.values() if v["status"] != "SKIPPED")
    n_pass = sum(1 for v in checks.values() if v["status"] == "PASS")
    return {
        "n_checks_evaluated": int(n_eval),
        "n_checks_passed": int(n_pass),
        "all_evaluated_passed": bool(n_eval > 0 and n_pass == n_eval),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# 4. Core Reusable Zero-Refit Evaluation Function (Shared by T3 & Step 4D)
# ---------------------------------------------------------------------------


def run_frozen_manifest_evaluation(
    *,
    manifest_path: Path | str = LOCKED_STAGE336_MANIFEST_PATH,
    target_ctx: Mapping[str, Any],
    dev_screen_ctx: Mapping[str, Any],
    device: torch.device,
    split_label: str = "dev_holdout_r15",
    expected_manifest_sha256: str = LOCKED_STAGE336_MANIFEST_SHA256,
    n_hit_perturb_events: int = 24000,
    n_wilks_toys: int = 2000,
    n_hermans_draws: int = 1000,
    n_boot: int = 200,
    workers: int = 16,
    eval_batch_size: int = 512,
    seed: int = 2026337,
    search_dirs: Sequence[Path] | None = None,
    cached_per_model_target_preds: Mapping[str, Mapping[str, np.ndarray]] | None = None,
    cached_gate3_stress_out: Mapping[str, Any] | None = None,
    check_checkpoint_files: bool = True,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Execute complete zero-refit evaluation of the locked Stage 336 `13/13` freeze manifest on `target_ctx`.

    Shared verbatim between pre-unblinding `T3` bit-exact `Dev-Val (r == 11)` reproduction and the
    one-shot blind `Dev-Holdout (r == 15)` evaluation. ZERO parameters are fit on `target_ctx`!
    """
    t0 = time.perf_counter()
    _enable_strict_fp32_determinism()

    # 1. Verify Stage 336 freeze manifest cryptographically & deserialize ALL 8 locked Dev-Screen artifacts
    manifest, ver = verify_locked_stage336_manifest(
        manifest_path,
        expected_manifest_sha256=expected_manifest_sha256,
        check_checkpoint_files=check_checkpoint_files,
    )
    locked = manifest["locked_screen_artifacts"]
    blender = RegimeSimplexBlenderPhase5.from_dict(locked["regime_simplex_blender"])
    cal_ens = Bag5ResMLPCARLCalibrator.from_dict(locked["fused_regime_ispline_carl_calibrator"])
    morph_reg = AsymmetricQuadraticMorphingRegressor.from_dict(locked["asymmetric_quadratic_morphing_regressor"])
    router_cfg = LockedNSBIRouterConfig(**locked["locked_nsbi_router_config"])
    eb_ens_mult = np.asarray(locked["eb_pv_pull_multipliers_4x3"], dtype=np.float32)
    if eb_ens_mult.shape != (4, 3):
        raise ValueError(f"Expected eb_pv_pull_multipliers_4x3 shape (4, 3), got {eb_ens_mult.shape}")
    temp_t = float(locked["probs4_temperature_T"])
    tong_cuts = dict(locked["tong_np_delta0p05_cuts"])
    crc_cuts = dict(locked["conformal_crc_cuts"])

    # Extract locked ensemble structure & checkpoint paths in exact manifest order
    fam_map: Mapping[str, Sequence[str]] = manifest["locked_ensemble_spec"]["families"]
    fam_names = list(fam_map.keys())
    fam_tags = [list(fam_map[fn]) for fn in fam_names]
    ckpt_by_tag = {str(rec["tag"]): rec for rec in manifest["checkpoints"]}
    dirs_use = list(search_dirs) if search_dirs is not None else [PHASE5_RUNS_DIR, PHASE4_RUNS_DIR, PHASE3_RUNS_DIR]

    # Load target & Dev-Screen metadata (Dev-Screen strictly r == 10!)
    target_shard = target_ctx["shard"]
    sc_shard = dev_screen_ctx["shard"]
    target_meta = extract_phase2_meta(target_shard)
    sc_meta = extract_phase2_meta(sc_shard)
    n_target = int(len(target_shard))
    n_cal_screen = int(
        manifest.get("dev_val_final_audit", {})
        .get("nsbi_closure", {})
        .get("atlas_5_gates", {})
        .get("gate2_reweighting_closure", {})
        .get("n_cal", len(sc_shard))
    )

    # Load Dev-Screen predictions for all 13 models (strictly r == 10; used for scorecard reference & E5-0B Gate 4!)
    fam_sc_lists: list[list[dict[str, np.ndarray]]] = []
    for tags in fam_tags:
        sc_l: list[dict[str, np.ndarray]] = []
        for tag in tags:
            ent = _locate_run_entry(tag, dirs_use)
            scp, _ = _load_preds_dict_from_npz(ent["preds_path"])
            sc_l.append(scp)
        fam_sc_lists.append(sc_l)
    sc_blend = blender.blend_families(fam_sc_lists, sc_meta["regime_obs_id"])
    # Strip any PV keys from sc_blend so evaluate_phase3_scorecard NEVER refits EB multipliers on screen!
    sc_blend_no_pv = {k: v for k, v in sc_blend.items() if k not in ("v_pv_mm", "scale_pv_mm", "base_scale_pv_mm")}

    # 2. Target Inference (live 13/13 FP32 GPU inference in Step 4D; optional cached preds ONLY for T3 Dev-Val test)
    models_by_family: list[list[torch.nn.Module]] = []
    if cached_per_model_target_preds is None:
        for tags in fam_tags:
            fam_ms: list[torch.nn.Module] = []
            for tag in tags:
                ckpt_p = Path(ckpt_by_tag[tag]["path"])
                m_obj, _ = reload_phase5_checkpoint_model(ckpt_p, device)
                m_obj.eval()
                fam_ms.append(m_obj)
            models_by_family.append(fam_ms)

        gate_a_live = _run_live_gate_a_all_families(models_by_family, fam_names, fam_tags, target_ctx, target_meta, device)
        grouped_target_preds, _ = _infer_multifamily_fp32(
            models_by_family,
            target_ctx,
            np.arange(n_target, dtype=np.int64),
            device,
            perturb_fn=None,
            batch_size=int(eval_batch_size),
            collect_pv=True,
        )
    else:
        grouped_target_preds = [
            [dict(cached_per_model_target_preds[tag]) for tag in tags]
            for tags in fam_tags
        ]
        gate_a_live = {
            "passed": True,
            "max_abs_diff": 0.0,
            "n_probe_events": 0,
            "mode": "cached_preds_t3_reproduction",
        }

    reg_t = np.asarray(target_meta["regime_obs_id"], dtype=np.int64).reshape(n_target)
    y_t = np.asarray(target_meta["label_4"], dtype=np.int64).reshape(n_target)
    hc_t = target_meta.get("charm_flag", target_meta.get("has_charm"))
    w_t_mc = np.asarray(target_meta.get("ht_weight", np.ones(n_target)), dtype=np.float64).reshape(n_target)

    # Blend all 4 families using frozen Dev-Screen simplex blender
    target_blend = blender.blend_families(grouped_target_preds, reg_t)

    # CRITICAL PV SCALE INVARIANT (§2.2.2): apply locked ensemble eb_ens_mult ONCE after blending!
    target_blend_eval = dict(target_blend)
    cal_scale_t = (np.asarray(target_blend["scale_pv_mm"], dtype=np.float32) * eb_ens_mult[reg_t]).astype(np.float32)
    target_blend_eval["scale_pv_mm"] = cal_scale_t
    target_blend_eval["base_scale_pv_mm"] = cal_scale_t

    # 3. Full Scorecard, 9/9 PV Pulls, Temperature-T calibration, Per-Family Breakdown & Locked Cuts (§2.2.3)
    p3_card, _ = evaluate_phase3_scorecard(
        screen_preds=sc_blend_no_pv,
        screen_meta=sc_meta,
        val_preds=target_blend_eval,
        val_meta=target_meta,
        use_tail_score=True,
        eb_calibrator=None,
        syst_cfg=NSBISystematicsConfig(),
        n_boot=int(n_boot),
        seed=int(seed),
    )
    headline = extract_phase2_headline(
        p3_card,
        screen_preds=sc_blend_no_pv,
        screen_meta=sc_meta,
        val_preds=target_blend_eval,
        val_meta=target_meta,
    )
    pv_9x9 = p3_card.get("group5_physics_reconstruction", {}).get("pv_9x9", {})

    probs4_raw = np.asarray(target_blend["probs4"], dtype=np.float64)
    probs4_temp = _apply_temperature_scaling_probs4(probs4_raw, temp_t)
    is_f30_t = reg_t == 0
    probs4_calibration = {
        "locked_temperature_T": float(temp_t),
        "full_target_raw": _compute_multiclass_nll_and_ece(probs4_raw, y_t),
        "full_target_tempT": _compute_multiclass_nll_and_ece(probs4_temp, y_t),
        "front30_raw": _compute_multiclass_nll_and_ece(probs4_raw[is_f30_t], y_t[is_f30_t]),
        "front30_tempT": _compute_multiclass_nll_and_ece(probs4_temp[is_f30_t], y_t[is_f30_t]),
    }
    per_family_breakdown = _compute_per_family_breakdown(fam_names, grouped_target_preds, target_meta)
    tong_audit = _evaluate_locked_cuts(target_blend["s_np"], y_t, tong_cuts, method_name="tong_np_delta0p05")
    crc_audit = _evaluate_locked_cuts(target_blend["s_np"], y_t, crc_cuts, method_name="conformal_crc")

    # 4. Live Blind 5-Systematic Stress400 & Blind Gate 3 (§2.2.4)
    if cached_gate3_stress_out is not None:
        stress_out = dict(cached_gate3_stress_out)
        g3_shifted = stress_out.get("gate3_shifted_realizations", stress_out.get("gate3_shifted_realizations_val", {}))
    else:
        stress_out = _run_blind_5syst_stress_and_gate3(
            models_by_family=models_by_family,
            blender=blender,
            target_ctx=target_ctx,
            target_preds=target_blend,
            device=device,
            n_hit_perturb_events=int(n_hit_perturb_events),
            batch_size=int(eval_batch_size),
            seed=int(seed),
        )
        g3_shifted = stress_out["gate3_shifted_realizations"]

    # Release 13 GPU models now that all live inference & hit-perturbation sweeps are complete!
    if models_by_family:
        del models_by_family
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    features_t_morph = extract_sally_observable_features(target_blend, target_shard)
    obs_t = _extract_gate2_observables(target_blend, target_meta)
    gate3_res = _evaluate_phase5_gate3_quadratic(morph_reg, features_t_morph, target_meta, obs_t, g3_shifted)

    # 5. SINGLE UNIFIED g_cal, Locked Router, Quadratic Tangents, Gates 1–5, Dual Z0, Wilks & Hermans (§2.2.5)
    g_cal_t = apply_bagged_resmlp_carl(target_blend, obs_t, reg_t, cal_ens)
    unified_g_cal_hash = compute_json_sha256(
        {"shape": list(g_cal_t.shape), "mean": np.mean(g_cal_t, axis=0).tolist(), "std": np.std(g_cal_t, axis=0).tolist()}
    )
    unified_g_cal_bytes_sha256 = hashlib.sha256(np.ascontiguousarray(g_cal_t, dtype=np.float64).tobytes()).hexdigest()

    routed_t = assign_nsbi_channels_locked(_build_pure_route_obs(target_blend, target_meta), router_cfg)
    ch_t = np.asarray(routed_t["channel_id"], dtype=np.int64).reshape(n_target)
    ch_counts = dict(routed_t["counts"])

    d1_b5, d2_b5, d1_s5, d2_s5 = morph_reg.predict_quadratic_fields(features_t_morph)
    tb1_t, tb2_t, ts1_t, ts2_t = align_phase5_quadratic_tangents_to_nsbi_base7(
        d1_b5, d2_b5, d1_s5, d2_s5, regime_obs_id=reg_t
    )

    cfg = NSBISystematicsConfig()
    atlas_diag = atlas_five_gate_diagnostics(
        g_cal_t,
        y_t,
        obs_t,
        has_charm=hc_t,
        event_weights=w_t_mc,
        channel_id=ch_t,
        syst_cfg=cfg,
    )
    g1_per = atlas_diag["gate1_carl_calibration"].get("per_process", {})
    max_e_err = max((abs(float(v.get("E_bkg_exp_g", 1.0)) - 1.0) for v in g1_per.values()), default=0.0)
    atlas_diag["gate1_carl_calibration"]["available"] = True
    atlas_diag["gate1_carl_calibration"]["max_abs_e_bkg_exp_g_err"] = float(max_e_err)

    g2_block = atlas_diag["gate2_reweighting_closure"]
    g2_block["available"] = True
    var_factor = 1.0 + (float(n_target) / max(float(n_cal_screen), 1.0))
    raw_g2 = float(g2_block.get("mean_chi2_ndof", float("nan")))
    adj_g2 = float(raw_g2 / var_factor) if math.isfinite(raw_g2) else float("nan")
    g2_block["n_cal"] = int(n_cal_screen)
    g2_block["n_val"] = int(n_target)
    g2_block["finite_ncal_variance_factor"] = float(var_factor)
    g2_block["gate2_raw_mean_chi2_ndof"] = raw_g2
    g2_block["gate2_finite_ncal_adjusted"] = adj_g2
    g2_block["passed_finite_ncal_adjusted"] = bool(math.isfinite(adj_g2) and adj_g2 < 1.30)
    atlas_diag["gate3_morphing_closure"] = gate3_res

    # Per-seed E5-0B calibrators fit STRICTLY on Dev-Screen (r == 10, ZERO target data!) for Gate 4 + 3 SVD epistemic modes
    y_sc = np.asarray(sc_meta["label_4"], dtype=np.int64).reshape(-1)
    reg_sc = np.asarray(sc_meta["regime_obs_id"], dtype=np.int64).reshape(-1)
    hc_sc = sc_meta.get("charm_flag", sc_meta.get("has_charm"))
    w_sc = np.asarray(sc_meta.get("ht_weight", np.ones(y_sc.size)), dtype=np.float64).reshape(-1)

    ens_g_list: list[np.ndarray] = []
    for sp_m, tp_m in zip(fam_sc_lists[0], grouped_target_preds[0]):
        obs_sc_m = _extract_gate2_observables(sp_m, sc_meta)
        obs_t_m = _extract_gate2_observables(tp_m, target_meta)
        cal_m = fit_bagged_resmlp_carl(
            sp_m,
            obs_sc_m,
            reg_sc,
            y_sc,
            has_charm_screen=hc_sc,
            weights_screen=w_sc,
            g_min_cap=float(cal_ens.g_min_cap),
            g_max_cap=float(cal_ens.g_max_cap),
            max_top1_share=float(cal_ens.max_top1_share),
            softclip_beta=float(cal_ens.softclip_beta),
            kliep_weight=float(cal_ens.kliep_weight),
            seed=336,
            device=device,
        )
        ens_g_list.append(apply_bagged_resmlp_carl(tp_m, obs_t_m, reg_t, cal_m))
    ensemble_log_ratios_t = np.stack(ens_g_list, axis=0) if len(ens_g_list) >= 2 else None

    mc_key_name = "dev_holdout_mc_yield" if "holdout" in str(split_label).lower() else "dev_val_mc_yield"
    dual_z0_10nuis, eng_2t_exact_10 = _evaluate_dual_z0_block(
        g_cal=g_cal_t,
        ch_id=ch_t,
        y4=y_t,
        has_charm=hc_t,
        w_mc=w_t_mc,
        tb1=tb1_t,
        tb2=tb2_t,
        ts1=ts1_t,
        ts2=ts2_t,
        ensemble_log_ratios=ensemble_log_ratios_t,
        syst_cfg=cfg,
        mc_key_name=mc_key_name,
    )
    dual_z0_pure7, _ = _evaluate_dual_z0_block(
        g_cal=g_cal_t,
        ch_id=ch_t,
        y4=y_t,
        has_charm=hc_t,
        w_mc=w_t_mc,
        tb1=tb1_t,
        tb2=tb2_t,
        ts1=ts1_t,
        ts2=ts2_t,
        ensemble_log_ratios=None,
        syst_cfg=cfg,
        mc_key_name=mc_key_name,
    )

    # Gate 4: per-seed MC & Physical 2t stability on flagship primary family (E5-0B)
    w_2t_exact = compute_pinpoint_2t_hllhc_weights(
        y_t, hc_t, base_weights=w_t_mc, s_tau_target=40.0, b_tot_target=13300.0, share_mode="mc8588_exact"
    )
    gate4_mc: dict[str, Any] = {"available": False, "passed": False}
    if ensemble_log_ratios_t is not None:
        z_mc_s, conv_mc_s, z_2t_s, conv_2t_s = [], [], [], []
        for m_i in range(ensemble_log_ratios_t.shape[0]):
            em_mc = WhitenedQuadraticNSBIEngine(
                ensemble_log_ratios_t[m_i], ch_t, y_t, has_charm=hc_t, event_weights=w_t_mc,
                tangents_bkg=tb1_t, tangents_sig=ts1_t, tangents_bkg_quad=tb2_t, tangents_sig_quad=ts2_t, syst_cfg=cfg,
            )
            rm_mc = whitened_discovery_test(em_mc, compute_mu_se=False)
            z_mc_s.append(float(rm_mc["z0"]))
            conv_mc_s.append(bool(rm_mc["converged"]))

            em_2t = WhitenedQuadraticNSBIEngine(
                ensemble_log_ratios_t[m_i], ch_t, y_t, has_charm=hc_t, event_weights=w_2t_exact,
                tangents_bkg=tb1_t, tangents_sig=ts1_t, tangents_bkg_quad=tb2_t, tangents_sig_quad=ts2_t, syst_cfg=cfg,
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
            "seed_tags": list(fam_tags[0]),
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
            "seed_tags": list(fam_tags[0]),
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

    # Gate 5: Unbinned >= Binned on BOTH MC and Physical 2t
    z_mc_u = float(dual_z0_10nuis[mc_key_name]["z0_sys"])
    z_mc_b = float(dual_z0_10nuis[mc_key_name]["z0_binned_4sub"])
    z_2t_u = float(dual_z0_10nuis["physical_2t_hllhc_mc8588_exact"]["z0_sys_2t"])
    z_2t_b = float(dual_z0_10nuis["physical_2t_hllhc_mc8588_exact"]["z0_binned_4sub_2t"])
    g5_ok = bool((z_mc_u >= z_mc_b - 0.02) and (z_2t_u >= z_2t_b - 0.02))
    atlas_diag["gate5_unbinned_vs_binned"] = {
        "available": True,
        "z0_unbinned": z_mc_u,
        "z0_binned_4sub": z_mc_b,
        "unbinned_over_binned_ratio": float(z_mc_u / max(z_mc_b, 1e-12)),
        "z0_unbinned_2t": z_2t_u,
        "z0_binned_4sub_2t": z_2t_b,
        "unbinned_over_binned_ratio_2t": float(z_2t_u / max(z_2t_b, 1e-12)),
        "passed_unbinned_ge_binned": g5_ok,
        "passed": g5_ok,
    }

    # Frequentist Wilks null toys & Hermans SBC on primary 10-nuisance Physical 2t engine
    wilks_res = (
        run_phase5_wilks_null_toys(eng_2t_exact_10, n_toys=int(n_wilks_toys), workers=int(workers), seed=int(seed))
        if int(n_wilks_toys) > 0
        else {"skipped": True, "n_toys": 0}
    )
    hermans_res = (
        run_phase5_hermans_sbc(eng_2t_exact_10, n_draws=int(n_hermans_draws), workers=int(workers), seed=int(seed) + 1000)
        if int(n_hermans_draws) > 0
        else {"skipped": True, "n_draws": 0}
    )

    gate_flags_raw = [
        bool(atlas_diag["gate1_carl_calibration"]["passed"]),
        bool(atlas_diag["gate2_reweighting_closure"]["passed"]),
        bool(atlas_diag["gate3_morphing_closure"]["passed"]),
        bool(atlas_diag["gate4_ensemble_stability"]["passed"]),
        bool(atlas_diag["gate5_unbinned_vs_binned"]["passed"]),
    ]
    gate_flags_adj = [
        bool(atlas_diag["gate1_carl_calibration"]["passed"]),
        bool(atlas_diag["gate2_reweighting_closure"]["passed_finite_ncal_adjusted"]),
        bool(atlas_diag["gate3_morphing_closure"]["passed"]),
        bool(atlas_diag["gate4_ensemble_stability"]["passed"]),
        bool(atlas_diag["gate5_unbinned_vs_binned"]["passed"]),
    ]

    nsbi_closure = {
        "n_gates_available": 5,
        "n_gates_passed": int(sum(gate_flags_raw)),
        "all_5_gates_passed": bool(all(gate_flags_raw)),
        "n_gates_passed_finite_ncal_adjusted": int(sum(gate_flags_adj)),
        "all_5_gates_passed_finite_ncal_adjusted": bool(all(gate_flags_adj)),
        "unified_g_cal_hash": unified_g_cal_hash,
        "unified_g_cal_bytes_sha256": unified_g_cal_bytes_sha256,
        "channel_counts": ch_counts,
        "atlas_5_gates": atlas_diag,
        "dual_z0": dual_z0_10nuis,
        "dual_z0_pure7_manifest_only": dual_z0_pure7,
        "wilks_null_toys": wilks_res,
        "hermans_sbc": hermans_res,
    }

    cids_t = np.asarray(target_shard["chunk_id"][:], dtype=np.int64)
    rmods_t = np.asarray(cids_t % 20, dtype=np.int64)
    acceptance_audit = _build_preregistered_acceptance_audit(
        headline=headline,
        pv_9x9=pv_9x9,
        tong_audit=tong_audit,
        crc_audit=crc_audit,
        atlas_diag=atlas_diag,
        dual_z0=dual_z0_10nuis,
        hermans_res=hermans_res,
        wilks_res=wilks_res,
        stress_table=stress_out.get("stress_summary_table", {}),
        gate_a_live=gate_a_live,
        seal_violations=0,
        parent_manifest=manifest,
    )

    branch, commit = _git_provenance()
    results: dict[str, Any] = {
        "stage": "stage337_step4d_one_shot_holdout_r15_blind_verification",
        "split_label": str(split_label),
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_branch": branch,
        "git_commit": commit,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "parent_manifest_path": str(Path(manifest_path)),
        "parent_manifest_sha256": str(manifest["manifest_content_sha256"]),
        "parent_manifest_integrity": ver,
        "n_events": n_target,
        "r_mod20_min": int(np.min(rmods_t)),
        "r_mod20_max": int(np.max(rmods_t)),
        "unique_r_mod20": [int(v) for v in np.unique(rmods_t).tolist()],
        "live_gate_a_audit": gate_a_live,
        "live_gate_a_diff": float(gate_a_live["max_abs_diff"]),
        "ensemble_headline": headline,
        "pv_9x9": pv_9x9,
        "probs4_calibration": probs4_calibration,
        "per_family_breakdown": per_family_breakdown,
        "locked_cuts_audit": {
            "tong_np_delta0p05": tong_audit,
            "conformal_crc": crc_audit,
        },
        "stress_summary_table": stress_out.get("stress_summary_table", {}),
        "pixdark_audit": stress_out.get("pixdark_audit", {}),
        "nsbi_closure": nsbi_closure,
        "scorecard_groups": {
            "group1_primary_flavor": p3_card.get("group1_primary_flavor", {}),
            "group2_tail_discrimination": p3_card.get("group2_tail_discrimination", {}),
            "group4_calibration_uncertainty": p3_card.get("group4_calibration_uncertainty", {}),
        },
        "pre_registered_acceptance_audit": acceptance_audit,
    }

    preds_npz: dict[str, np.ndarray] = {
        "s_np": np.asarray(target_blend["s_np"], dtype=np.float32),
        "s_tau": np.asarray(target_blend["s_tau"], dtype=np.float32),
        "probs4": np.asarray(target_blend["probs4"], dtype=np.float32),
        "probs4_tempT": np.asarray(probs4_temp, dtype=np.float32),
        "proc5_logits": np.asarray(target_blend["proc5_logits"], dtype=np.float32),
        "v_pv_mm": np.asarray(target_blend["v_pv_mm"], dtype=np.float32),
        "scale_pv_mm_cal": np.asarray(cal_scale_t, dtype=np.float32),
        "g_cal": np.asarray(g_cal_t, dtype=np.float64),
        "channel_id": np.asarray(ch_t, dtype=np.int64),
        "regime_obs_id": np.asarray(reg_t, dtype=np.int64),
        "label_4": np.asarray(y_t, dtype=np.int64),
        "charm_flag": np.asarray(hc_t if hc_t is not None else np.zeros(n_target), dtype=np.int64),
        "is_w184": np.asarray(target_meta.get("is_w184", np.zeros(n_target)), dtype=np.int64),
        "vertex_xyz_mm": np.asarray(target_meta["vertex_xyz_mm"], dtype=np.float32),
        "vertex_valid": np.asarray(target_meta["vertex_valid"], dtype=np.bool_),
        "chunk_id": np.asarray(cids_t, dtype=np.int64),
    }
    for s_idx, (stag, sp) in enumerate(zip(fam_tags[0], grouped_target_preds[0])):
        preds_npz[f"e5_0b_seed_{s_idx}_{stag}_s_np"] = np.asarray(sp["s_np"], dtype=np.float32)
        preds_npz[f"e5_0b_seed_{s_idx}_{stag}_probs4"] = np.asarray(sp["probs4"], dtype=np.float32)
    if ensemble_log_ratios_t is not None:
        preds_npz["ensemble_log_ratios_e5_0b"] = np.asarray(ensemble_log_ratios_t, dtype=np.float64)

    return results, preds_npz


# ---------------------------------------------------------------------------
# 5. Atomic Immutable Save & One-Shot Blind Holdout CLI
# ---------------------------------------------------------------------------


def _atomic_write_npz_immutable(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    """Atomically save compressed `.npz` and lock read-only `0o444`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite existing immutable Step 4D artifact: {path}")
    tmp = path.with_suffix(".tmp.npz")
    try:
        np.savez_compressed(tmp, **arrays)
        os.replace(tmp, path)
        os.chmod(path, 0o444)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def run_step4d_holdout_r15_cli(args: argparse.Namespace) -> dict[str, Any]:
    """One-shot zero-tuning CLI entrypoint for `Dev-Holdout (r == 15)` blind verification."""
    # Key 1 + Key 2 Interlock BEFORE touching ANY r == 15 file!
    enforce_two_key_holdout_interlock(
        args.manifest_path,
        human_authorized=bool(args.i_confirm_human_holdout_authorization),
        expected_manifest_sha256=str(args.expected_manifest_sha256),
        check_checkpoint_files=True,
    )

    out_dir = Path(args.output_dir) if getattr(args, "output_dir", "") else DEFAULT_STEP4D_OUT_DIR
    out_json = Path(args.output_json) if args.output_json else (out_dir / "step4d_holdout_r15_results.json")
    out_npz = Path(args.output_preds_npz) if args.output_preds_npz else (out_dir / "holdout_r15_preds.npz")
    if out_json.exists() or out_npz.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing immutable one-shot Step 4D output(s): "
            f"{out_json} (exists={out_json.exists()}), {out_npz} (exists={out_npz.exists()})"
        )

    from analysis.flavour.gen5.step4d_holdout.holdout_io import load_holdout_shard_context

    dev = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda:0")
    holdout_path = Path(args.holdout_csr_path)

    with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
        holdout_sha = compute_file_sha256(holdout_path)
        ho_ctx = load_holdout_shard_context(
            holdout_path,
            mmap_root=Path(args.mmap_root) if args.mmap_root else None,
            workers=min(int(args.workers), 8),
            expected_r_mod20=15,
        )
        sc_ctx = load_phase3_shard_context(
            "dev_screen",
            cache_root=Path(args.cache_root) if args.cache_root else None,
        )

        results, preds_npz = run_frozen_manifest_evaluation(
            manifest_path=Path(args.manifest_path),
            target_ctx=ho_ctx,
            dev_screen_ctx=sc_ctx,
            device=dev,
            split_label="dev_holdout_r15",
            expected_manifest_sha256=str(args.expected_manifest_sha256),
            n_hit_perturb_events=int(args.n_hit_perturb_events),
            n_wilks_toys=int(args.n_wilks_toys),
            n_hermans_draws=int(args.n_hermans_draws),
            n_boot=int(args.n_boot),
            workers=int(args.workers),
            eval_batch_size=int(args.eval_batch_size),
            seed=int(args.seed),
            search_dirs=[Path(args.phase5_runs_dir), Path(args.phase4_runs_dir), Path(args.phase3_runs_dir)],
            cached_per_model_target_preds=None,
            cached_gate3_stress_out=None,
            check_checkpoint_files=True,
        )

        if len(guard.violations) != 0:
            raise SealViolationError(f"Step 4D holdout evaluation recorded seal violations: {guard.violations}")
        if results["r_mod20_min"] != 15 or results["r_mod20_max"] != 15:
            raise SealViolationError(
                f"Expected strictly r_mod20 == 15, got [{results['r_mod20_min']}, {results['r_mod20_max']}]"
            )

        results["seal_violations"] = 0
        results["permanent_seal_intact"] = True
        results["dev_holdout_csr_path"] = str(holdout_path)
        results["dev_holdout_csr_sha256"] = holdout_sha
        results["output_preds_npz_path"] = str(out_npz)
        results["results_content_sha256"] = compute_json_sha256(results)

        _atomic_write_npz_immutable(out_npz, preds_npz)
        _atomic_write_json(out_json, results)
        os.chmod(out_json, 0o444)

        hl = results["ensemble_headline"]
        nc = results["nsbi_closure"]
        dz2 = nc["dual_z0"]["physical_2t_hllhc_mc8588_exact"]
        print(
            f"[Step4D] ONE-SHOT BLIND HOLDOUT (r==15) COMPLETE in {results['elapsed_s']:.1f}s -> {out_json} "
            f"(N={results['n_events']}, Full_T@1%={hl['Full_Target_Tau_at_1pct_FPR_pct']:.2f}%, "
            f"F30_T@1%={hl['Front30_obs_Tau_at_1pct_FPR_pct']:.2f}%, PV_9x9={results['pv_9x9']['passed_9_of_9']}, "
            f"gates_adj={nc['n_gates_passed_finite_ncal_adjusted']}/5, Z0_2t={dz2['z0_sys_2t']:.4f}, "
            f"Gate-A=0.0, seal=0, chmod=0o444)",
            flush=True,
        )
        return results


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Stage 337 (Step 4D): One-Shot Zero-Tuning Dev-Holdout (r == 15) Blind Verification"
    )
    ap.add_argument(
        "--i-confirm-human-holdout-authorization",
        action="store_true",
        help="MANDATORY Two-Key Interlock: confirms explicit human authorization to unblind Dev-Holdout (r == 15).",
    )
    ap.add_argument("--manifest", "--manifest-path", dest="manifest_path", type=str, default=str(LOCKED_STAGE336_MANIFEST_PATH))
    ap.add_argument("--expected-manifest-sha256", type=str, default=LOCKED_STAGE336_MANIFEST_SHA256)
    ap.add_argument("--holdout-csr", "--holdout-csr-path", dest="holdout_csr_path", type=str, default=str(DEFAULT_HOLDOUT_CSR_PATH))
    ap.add_argument("--output-dir", type=str, default=str(DEFAULT_STEP4D_OUT_DIR))
    ap.add_argument("--output-json", type=str, default="")
    ap.add_argument("--output-preds-npz", type=str, default="")
    ap.add_argument("--n-hit-perturb-events", type=int, default=24000)
    ap.add_argument("--n-wilks-toys", type=int, default=2000)
    ap.add_argument("--n-hermans-draws", type=int, default=1000)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--eval-batch-size", type=int, default=512)
    ap.add_argument("--seed", type=int, default=2026337)
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--cache-root", type=str, default="")
    ap.add_argument("--mmap-root", type=str, default="")
    ap.add_argument("--phase3-runs-dir", type=str, default=str(PHASE3_RUNS_DIR))
    ap.add_argument("--phase4-runs-dir", type=str, default=str(PHASE4_RUNS_DIR))
    ap.add_argument("--phase5-runs-dir", type=str, default=str(PHASE5_RUNS_DIR))
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    run_step4d_holdout_r15_cli(args)


if __name__ == "__main__":
    main()
