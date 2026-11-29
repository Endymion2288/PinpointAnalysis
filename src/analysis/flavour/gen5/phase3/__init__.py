"""Pinpoint-Gen5 Phase 3 (`E4` `400k` Hard-Negative Scaling & Unified Architecture, Stage 334).

Modules:
  - `rn_la_and_stage2.py`: Exact Theorem 3.1 `RN-LA` (`C1`, `C2`), Bayes-calibrated `24d`
    `extract_lcag_genealogy_stats_v3` (`C4`), 3-stratum Stage-2 `StratumRoutedNPHeadV3` (`C3`),
    `SymmetricSparseSafeEBPVPullCalibrator` (`C3`), deterministic zero-disk `200k` in-memory
    subsetter (`C7`), `Phase3CSRLoader`, unified `train_phase3_model`, and `evaluate_phase3_scorecard`.
  - `unified_spconv_moe_pvsi.py`: `PinpointGen5UnifiedNet` (`E4-A..E`) & `0`-MHA `SpConvLCARawPETNet` (`E4-F`).
  - `mine_train400k_ht.py`: Two-pass streaming `2.55M -> 400k` HT miner (`E4-0`, `polars 0.18.13`).
  - `run_phase3_e4_scaling.py`: Unified `E4-A..F` CLI runner & paired scorecard aggregator.
  - `plot_phase3_e4_scaling.py`: Stage 334 300-DPI English publication figures.
"""

from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    DEV_TRAIN_POPULATION_TOTAL,
    LCAG_BAYES_PRIOR_PROBS,
    LCAG_BAYES_TAU_MENON,
    PASS1_SCORES_PATH,
    PHASE3_CKPT_DIR,
    PHASE3_F30_TAIL_DIM,
    PHASE3_FIGURES_DIR,
    PHASE3_INBORE_TAIL_DIM,
    PHASE3_LCAG_STATS_DIM,
    PHASE3_RESULTS_ROOT,
    PHASE3_RUNGS,
    PHASE3_RUNS_DIR,
    PHASE3_SCINT_TAIL_DIM,
    PHASE3_SCORECARD_JSON,
    PHASE3_WEIGHT_MODES,
    TRAIN400K_CSR_PATH,
    TRAIN400K_MANIFEST_PATH,
    Phase3CSRLoader,
    Phase3ModelInterface,
    Phase3TrainConfig,
    StratumRoutedNPHeadV3,
    SymmetricSparseSafeEBPVPullCalibrator,
    build_200k_inmemory_subset_indices_and_weights,
    build_stratum_tail_features_v3_np,
    compute_phase3_primary_losses,
    compute_rn_log_u7_from_strata,
    evaluate_phase3_go_kill_gates,
    evaluate_phase3_scorecard,
    extract_lcag_genealogy_stats_v3,
    fit_stratum_routed_head_b_v3_on_train,
    load_phase3_shard_context,
    train_phase3_model,
)

__all__ = [
    "DEV_TRAIN_POPULATION_TOTAL",
    "LCAG_BAYES_PRIOR_PROBS",
    "LCAG_BAYES_TAU_MENON",
    "PASS1_SCORES_PATH",
    "PHASE3_CKPT_DIR",
    "PHASE3_F30_TAIL_DIM",
    "PHASE3_FIGURES_DIR",
    "PHASE3_INBORE_TAIL_DIM",
    "PHASE3_LCAG_STATS_DIM",
    "PHASE3_RESULTS_ROOT",
    "PHASE3_RUNGS",
    "PHASE3_RUNS_DIR",
    "PHASE3_SCINT_TAIL_DIM",
    "PHASE3_SCORECARD_JSON",
    "PHASE3_WEIGHT_MODES",
    "TRAIN400K_CSR_PATH",
    "TRAIN400K_MANIFEST_PATH",
    "Phase3CSRLoader",
    "Phase3ModelInterface",
    "Phase3TrainConfig",
    "StratumRoutedNPHeadV3",
    "SymmetricSparseSafeEBPVPullCalibrator",
    "build_200k_inmemory_subset_indices_and_weights",
    "build_stratum_tail_features_v3_np",
    "compute_phase3_primary_losses",
    "compute_rn_log_u7_from_strata",
    "evaluate_phase3_go_kill_gates",
    "evaluate_phase3_scorecard",
    "extract_lcag_genealogy_stats_v3",
    "fit_stratum_routed_head_b_v3_on_train",
    "load_phase3_shard_context",
    "train_phase3_model",
]
