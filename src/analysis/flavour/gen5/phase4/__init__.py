r"""Pinpoint-Gen5 Stage 335 (Phase 4: Steps 4A + 4B + 4C) NSBI Closure, 5-Systematic Stress Audit & Pre-Holdout Freeze.

Strict Blinding (`Gen5SealAuditGuard(allow_untouched_holdout=False)`):
  Official Bonn `Pinpoint_G4` `MC 10085-10088` (`r <= 14`) ONLY.
  ZERO access to `Dev-Holdout (r == 15)`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`,
  `MC 10081-10084`, or `v6_clean_v3`. STOP AT STEP 4C Pre-Holdout SHA256 Freeze!
"""

from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import (
    PHASE4_CKPT_DIR,
    PHASE4_FIGURES_DIR,
    PHASE4_FREEZE_MANIFEST_JSON,
    PHASE4_LOGS_DIR,
    PHASE4_RESULTS_ROOT,
    PHASE4_RUNS_DIR,
    PHASE4_STEP4A_JSON,
    PHASE4_SYST_NAMES,
    TRAIN800K_CSR_PATH,
    TRAIN800K_MANIFEST_PATH,
    MonotoneISplineCARLCalibrator,
    MonotoneISplineProcessParams,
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
    run_hermans_sbc_safe,
    run_wilks_2000_toys,
    run_wilks_null_toys,
)

__all__ = [
    "PHASE4_RESULTS_ROOT",
    "PHASE4_RUNS_DIR",
    "PHASE4_LOGS_DIR",
    "PHASE4_CKPT_DIR",
    "PHASE4_FIGURES_DIR",
    "PHASE4_STEP4A_JSON",
    "PHASE4_FREEZE_MANIFEST_JSON",
    "TRAIN800K_CSR_PATH",
    "TRAIN800K_MANIFEST_PATH",
    "PHASE4_SYST_NAMES",
    "MonotoneISplineProcessParams",
    "MonotoneISplineCARLCalibrator",
    "evaluate_cubic_ispline_basis",
    "fit_monotone_ispline_carl",
    "apply_monotone_ispline_carl",
    "PostHocSallyRegressor",
    "fit_posthoc_sally_5x5",
    "align_phase4_tangents_to_nsbi_base7",
    "RegimeSimplexBlender",
    "fit_regime_simplex_blender",
    "compute_pinpoint_2t_hllhc_weights",
    "run_wilks_null_toys",
    "run_wilks_2000_toys",
    "run_hermans_sbc_safe",
    "evaluate_phase4_full_nsbi_closure",
]
