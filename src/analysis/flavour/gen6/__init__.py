"""Pinpoint-Gen6 core package exports.

Provides the single-source-of-truth configuration & tensor contracts (`Gen6Config`,
`Gen6ObservableBatch`, `Gen6Output`), zero-exception blinding & Gate-0 governance
(`Gen6SealAuditGuard`, `Gate0SignoffVerifier`), differentiable physics digitizer &
sensor augmentor (`DifferentiablePinpointDigitizer`, `DiffCMOSSensorAugmentor`,
`StressGen6Realistic`), and lossless uncapped R3 mmap data pipeline (`Gen6MmapR3Dataset`).
"""

from __future__ import annotations

from analysis.flavour.gen6.config import (
    CANONICAL_TRAIN_META_KEYS,
    GEN6_FORBIDDEN_TRUTH_KEYS,
    GEN6_PURE_OBS_KEYS,
    SPEC_FEAT_CLEAN_NAMES,
    TIER_PRESETS,
    Gen6Config,
    Gen6ObservableBatch,
    Gen6Output,
    assert_pure_observable_batch,
    select_gen6_amp_dtype,
)
from analysis.flavour.gen6.seal_and_governance import (
    GEN6_CACHE_ROOT,
    GEN6_CORE_AUDIT_FILES,
    GEN6_RESULTS_ROOT,
    GEN6_SPLIT_TIERS,
    Gate0BlockerError,
    Gate0SignoffVerifier,
    Gen6SealAuditGuard,
    SealViolationError,
    assert_gen6_unsealed_path,
    assert_pure_ssl_zero_truth,
    compute_file_sha256,
)

__all__ = [
    "CANONICAL_TRAIN_META_KEYS",
    "GEN6_CACHE_ROOT",
    "GEN6_CORE_AUDIT_FILES",
    "GEN6_FORBIDDEN_TRUTH_KEYS",
    "GEN6_PURE_OBS_KEYS",
    "GEN6_RESULTS_ROOT",
    "GEN6_SPLIT_TIERS",
    "SPEC_FEAT_CLEAN_NAMES",
    "TIER_PRESETS",
    "Gate0BlockerError",
    "Gate0SignoffVerifier",
    "Gen6Config",
    "Gen6ObservableBatch",
    "Gen6Output",
    "Gen6SealAuditGuard",
    "SealViolationError",
    "assert_gen6_unsealed_path",
    "assert_pure_observable_batch",
    "assert_pure_ssl_zero_truth",
    "compute_file_sha256",
    "select_gen6_amp_dtype",
]
