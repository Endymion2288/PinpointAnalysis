"""Stage 337 (Step 4D): Pre-Registered One-Shot Zero-Tuning `Dev-Holdout (r == 15)` Package."""

from analysis.flavour.gen5.step4d_holdout.holdout_io import (
    DEV_HOLDOUT_CSR_PATH,
    DEV_HOLDOUT_INDEX_PATH,
    DEV_VAL_EXPECTED_UNIFIED_G_CAL_HASH,
    EXPECTED_STAGE336_MANIFEST_SHA256,
    STAGE336_FREEZE_MANIFEST_PATH,
    STEP4D_RESULTS_ROOT,
    HoldoutFastCSRShard,
    enforce_step4d_two_key_interlock,
    load_holdout_shard_context,
    unpack_holdout_npz_to_mmap_dir,
)
from analysis.flavour.gen5.step4d_holdout.pack_holdout_r15_csr import (
    pack_dev_holdout_r15_csr,
)

__all__ = [
    "STAGE336_FREEZE_MANIFEST_PATH",
    "EXPECTED_STAGE336_MANIFEST_SHA256",
    "DEV_VAL_EXPECTED_UNIFIED_G_CAL_HASH",
    "STEP4D_RESULTS_ROOT",
    "DEV_HOLDOUT_INDEX_PATH",
    "DEV_HOLDOUT_CSR_PATH",
    "enforce_step4d_two_key_interlock",
    "unpack_holdout_npz_to_mmap_dir",
    "HoldoutFastCSRShard",
    "load_holdout_shard_context",
    "pack_dev_holdout_r15_csr",
]
