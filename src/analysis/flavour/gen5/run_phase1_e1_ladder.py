"""Stage 332 Phase 1 Runner: E1-A..H 3D Calorimeter Desaturation, e/h Compensation,
and Noisy/Correlated Neutrino Kinematics Resolution Ladder (`MC 10085-10088`, `r <= 13`).

Strictly obeys `Gen5SealAuditGuard` (`seal_violations == 0`; zero access to `r == 15`
`dev_holdout`, `r >= 16` `Cal-A/Cut-B/Confirm`, `sealed_truth_meta`, or `MC 10081-10084`):

  Deployable 3D Multimodal Rungs (2 seeds `{42, 43}` via parallel HTCondor GPU jobs):
    - `E1-A`: Legacy unfixed-Z (`+10/-16.01 mm`) / `static_scint_stations` mispaired /
              `2048`-cap / binary-pixel / non-bore-mixed 3D baseline.
    - `E1-B`: `+` P0 `dbbdb51` geometry (`-10/+16.01 mm` Z, causal 54-st, 1st-PE walk,
              hard in-bore/non-bore split); still `2048`-cap & binary pixels.
    - `E1-C`: `+` `4,096`-cl cap + calibrated single-pixel `edep_mip` (`2x MIP` tag).
    - `E1-D`: `+` DAMPE 3-ch flank-halo desaturator (`E_hat = E_floor * (1 + sat * softplus(f_desat))`,
              supervised strictly against `bar_true_edep_mev` inside `loss()`).
    - `E1-E`: `+` Non-compensating tungsten `e/h` compensation + heteroscedastic Cholesky `Sigma_pT`
              + scale-invariant NOMAD invariants (`chi2_pT`, `cos phi_lH`, `Q_T`, `M_T^tau`),
              evaluated with frozen `SpectralNormNPHead` + dual-band RU-KL-DRO + ATLAS NSBI.

  Non-Deployable Diagnostic Probes (`--mode probes`, local GPU `< 3 min`):
    - `E1-F`: Correlated noise sweep `sigma_pT in {0.5, 1.5, 3.0, 3.5, 5.0, 10.0} GeV` +
              `12%` neutral-hadron tail feeding **scalar `|p_T| + p_z` ONLY**.
    - `E1-G`: Exact same noise sweep adding **covariance-whitened NOMAD angles**
              (`cos phi_lH`, `Q_T`, `chi2_pT`, `M_T^tau`) — quantifying `E1-G - E1-F` at `3.5 GeV`.
    - `E1-H`: Exact semileptonic-charm-neutrino-subtracted kinematic oracle ceiling on
              `Full-Target` & `Front30_obs`.

  Consolidation (`--mode merge`):
    - Aggregates all 2-seed deployable rungs + diagnostic probes, runs paired McNemar/DeLong/
      cluster-bootstrap tests, evaluates `dev_val_bar_truth_edep.npz` per-bar desaturation RMSE,
      renders explicit `E1-D` `f_desat` Go/Kill verdict, and writes
      `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/e1_ladder_results.json`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import time
from typing import Any, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    CalorimeterDesatConfig,
    PINPOINT_KAPPA_EM_INIT,
    compute_dampe_desat_loss,
    compute_kinematic_nomad_loss,
    e1_rung_cal_config,
    generate_correlated_noisy_kinematics,
)
from analysis.flavour.gen5.eval_scorecard import (
    compare_models_paired,
    evaluate_universal_scorecard,
)
from analysis.flavour.gen5.nsbi_atlas import (
    apply_carl_logit_calibrator,
    fit_carl_logit_calibrator,
)
from analysis.flavour.gen5.tail_conformal_np import (
    paired_delong_test,
    paired_mcnemar_exact,
    weighted_upper_tail_threshold,
)
from analysis.flavour.gen5.fast_csr_loader import (
    DEV_VAL_BAR_TRUTH_PATH,
    FastCSRShard,
    open_fast_csr_shard,
)
from analysis.flavour.gen5.geometry_p0 import (
    DBBDB51_SI_Z_SHIFT_MM,
    SIPM_SAT_FLAG_PE,
    Gen5GeometryP0,
    load_geometry_p0,
)
from analysis.flavour.gen5.losses_and_health import (
    canonical_tau_log_odds,
    marginal_four_from_seven_fp32,
    menon_logit_adjusted_ce,
    symmetric_focus_process_ratio_loss,
)
from analysis.flavour.gen5.phase1_multimodal_3d import (
    EmpiricalBayesPVPullCalibrator,
    Gen5Multimodal3DNet,
    Phase1TrainConfig,
    compute_within_class_bal_ht_weights,
    evaluate_rung_full_scorecard,
    fit_frozen_head_b_on_train,
    train_phase1_rung,
)
from analysis.flavour.gen5.run_phase0_e3_repair import causal_cone_pv_anchor_single
from analysis.flavour.gen5.seal_and_splits import (
    CLASS4_NAMES,
    GEN5_CACHE_ROOT,
    GEN5_RESULTS_ROOT,
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.tail_dro_inferno import RUKLDROConfig

DEFAULT_OUT_DIR = GEN5_RESULTS_ROOT / "phase1"
DEPLOYABLE_RUNGS: tuple[str, ...] = ("E1-A", "E1-B", "E1-C", "E1-D", "E1-E")
NOISE_SIGMA_GRID_GEV: tuple[float, ...] = (0.5, 1.5, 3.0, 3.5, 5.0, 10.0)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n")
    tmp.replace(path)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True


def _rung_slug(rung: str) -> str:
    return rung.strip().lower().replace("-", "_")


# ---------------------------------------------------------------------------
# Fast Pure-Observable Per-Shard Feature Precomputation (100% i.i.d.)
# ---------------------------------------------------------------------------

def _precompute_shard_pv_anchors(
    shard: FastCSRShard,
    geom: Gen5GeometryP0,
    *,
    legacy_si_z_bug: bool = False,
    binary_pixels: bool = False,
    cap_2048: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute strictly single-event i.i.d. pure-observable PV anchor `(N, 3)` and `has_si_obs (N,)`.

    Uses `causal_cone_pv_anchor_single` on silicon-active events (`n_kept_clusters > 0` on target
    planes `0..11`) and `cal_start_xyz_mm` elsewhere. For `E1-A` (`legacy_si_z_bug=True`), shifts
    target Si planes `0..11` by `+10.000 mm` to faithfully reproduce `dbbdb51`'s exported TTree bug.
    """
    n_ev = len(shard)
    cal_start = np.stack(
        [
            np.asarray(shard["cal_start_x_mm"], dtype=np.float32),
            np.asarray(shard["cal_start_y_mm"], dtype=np.float32),
            np.asarray(shard["cal_start_z_mm"], dtype=np.float32),
        ],
        axis=1,
    )
    if legacy_si_z_bug:
        # Legacy PinpointBlock Scint_V Z was exported -16.010 mm upstream
        f_st = np.asarray(shard["first_scint_station"], dtype=np.int32)
        in_pp = np.isin(f_st, geom.pinpoint_scint_stations)
        cal_start[in_pp, 2] -= 16.010

    anchors = cal_start.copy()
    has_si = np.zeros(n_ev, dtype=np.float32)

    pix_ip = np.asarray(shard["pix_indptr"], dtype=np.int64)
    n_kept = np.asarray(shard["n_kept_clusters"], dtype=np.int32)
    f_si = np.asarray(shard["first_si_plane"], dtype=np.int32)
    active_ev = np.flatnonzero((n_kept > 0) & (f_si >= 0) & (f_si < 12))
    if len(active_ev) == 0:
        return anchors, has_si

    pix_pl = shard["pix_plane"]
    pix_rq = shard["pix_row_q"]
    pix_cq = shard["pix_col_q"]
    pix_em = shard["pix_edep_mip"]

    px_z = geom.pixel_z_mm.astype(np.float64).copy()
    if legacy_si_z_bug:
        px_z[:12] -= float(DBBDB51_SI_Z_SHIFT_MM)  # +10.000 mm legacy exported offset

    px_min, py_min = float(geom.px_min), float(geom.py_min)
    dx_mm, dy_mm = float(geom.dx_mm), float(geom.dy_mm)

    for ei in active_ev:
        lo, hi = int(pix_ip[ei]), int(pix_ip[ei + 1])
        if cap_2048 and (hi - lo) > 2048:
            hi = lo + 2048
        if hi <= lo:
            continue
        pl = np.asarray(pix_pl[lo:hi], dtype=np.int32)
        # Quick filter to target planes 0..11
        mt = pl < 12
        if not np.any(mt):
            continue
        pl_t = pl[mt]
        xm = px_min + (np.asarray(pix_cq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dx_mm
        ym = py_min + (np.asarray(pix_rq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dy_mm
        zm = px_z[pl_t]
        em = np.ones_like(xm) if binary_pixels else np.asarray(pix_em[lo:hi], dtype=np.float64)[mt]
        anc, hs = causal_cone_pv_anchor_single(pl_t, xm, ym, zm, em, cal_start[ei])
        anchors[ei] = anc
        has_si[ei] = float(hs)

    return anchors, has_si


def _precompute_shard_aux_features(
    shard: FastCSRShard,
    *,
    cap_2048: bool = False,
    binary_pixels: bool = False,
    legacy_spec_mix: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build deterministic pure-observable `(spec_feat [N, 24], global_feat [N, 32])` tables."""
    n_ev = len(shard)
    n_ib_h = np.asarray(shard["n_inbore_hits"], dtype=np.float32)
    n_nb_h = np.asarray(shard["n_nonbore_hits"], dtype=np.float32)
    n_ib_t = np.asarray(shard["n_inbore_tracks"], dtype=np.float32)
    has_di = np.asarray(shard["has_os_dimuon"], dtype=np.float32)
    p_mu = np.asarray(shard["lead_inbore_p_gev"], dtype=np.float32)
    qp_mu = np.asarray(shard["lead_inbore_qp"], dtype=np.float32)
    di_p = np.asarray(shard["dimuon_p_sum_gev"], dtype=np.float32)

    if legacy_spec_mix:
        # E1-A legacy bug: mixes non-bore air hits with in-bore hits (zero radial bore split)
        n_ib_h = n_ib_h + n_nb_h
        n_nb_h = np.zeros_like(n_nb_h)

    spec_feat = np.zeros((n_ev, 24), dtype=np.float32)
    spec_feat[:, 0] = np.log1p(np.maximum(n_ib_h, 0.0))
    spec_feat[:, 1] = np.log1p(np.maximum(n_nb_h, 0.0))
    spec_feat[:, 2] = np.minimum(n_ib_t, 5.0)
    spec_feat[:, 3] = (n_ib_t > 0.0).astype(np.float32)
    spec_feat[:, 4] = np.log1p(np.maximum(p_mu, 0.0)) / 8.0
    spec_feat[:, 5] = np.clip(qp_mu, -1.0, 1.0)
    spec_feat[:, 6] = np.abs(np.clip(qp_mu, -1.0, 1.0))
    spec_feat[:, 7] = has_di
    spec_feat[:, 8] = np.log1p(np.maximum(di_p, 0.0)) / 8.0
    spec_feat[:, 9] = n_ib_h / np.maximum(n_ib_h + n_nb_h, 1.0)

    n_raw = np.asarray(shard["n_raw_clusters"], dtype=np.float32)
    n_kept = np.asarray(shard["n_kept_clusters"], dtype=np.float32)
    if cap_2048:
        n_kept = np.minimum(n_kept, 2048.0)
        n_raw = np.minimum(n_raw, 2048.0)
    dbl_frac = np.zeros(n_ev, dtype=np.float32) if binary_pixels else np.asarray(shard["pix_double_mip_frac"], dtype=np.float32)

    o_route = np.asarray(shard["o_route"], dtype=np.float32)
    glob_feat = np.zeros((n_ev, 32), dtype=np.float32)
    glob_feat[:, 0] = np.log1p(np.maximum(np.asarray(shard["scint_pe_sum"], dtype=np.float32), 0.0)) / 15.0
    glob_feat[:, 1] = np.log1p(np.maximum(np.asarray(shard["scint_front_pe_sum"], dtype=np.float32), 0.0)) / 14.0
    glob_feat[:, 2] = np.log1p(np.maximum(np.asarray(shard["scint_tobit_mev_sum"], dtype=np.float32), 0.0)) / 11.0
    glob_feat[:, 3] = np.log1p(np.maximum(np.asarray(shard["n_active_bars"], dtype=np.float32), 0.0)) / 8.0
    glob_feat[:, 4] = np.log1p(np.maximum(np.asarray(shard["n_sat_bars"], dtype=np.float32), 0.0)) / 6.0
    glob_feat[:, 5] = np.log1p(np.maximum(n_raw, 0.0)) / 9.0
    glob_feat[:, 6] = np.log1p(np.maximum(n_kept, 0.0)) / 9.0
    glob_feat[:, 7] = dbl_frac
    glob_feat[:, 8] = np.asarray(shard["first_scint_station"], dtype=np.float32) / 54.0
    glob_feat[:, 9] = np.asarray(shard["first_si_plane"], dtype=np.float32) / 15.0
    glob_feat[:, 10] = np.asarray(shard["n_coinc_front_si_planes"], dtype=np.float32) / 6.0
    glob_feat[:, 11] = np.asarray(shard["has_front30_obs"], dtype=np.float32)
    glob_feat[:, 12] = np.asarray(shard["has_interm150_obs"], dtype=np.float32)
    glob_feat[:, 13] = np.asarray(shard["has_scintonly_obs"], dtype=np.float32)
    glob_feat[:, 14] = np.asarray(shard["has_inbore_muon_obs"], dtype=np.float32)
    glob_feat[:, 15:23] = o_route[:, :8]
    return spec_feat, glob_feat


class E1FastCSRDataLoader:
    """High-throughput double-buffered GPU batch iterator over `FastCSRShard` for E1 rungs.

    Applies exact per-rung input ablations (`E1-A..E`) deterministically and strictly
    separates pure-observable inputs (`include_truth=False`) from training supervision.
    """

    def __init__(
        self,
        shard: FastCSRShard,
        geom: Gen5GeometryP0,
        *,
        rung: str,
        batch_size: int = 256,
        shuffle: bool = False,
        include_truth: bool = False,
        max_pix: int = 512,
        max_bars: int = 1024,
        max_spec: int = 32,
        seed: int = 42,
        bal_ht_weight: np.ndarray | None = None,
        v_anchor_mm: np.ndarray | None = None,
        has_si_obs: np.ndarray | None = None,
        spec_feat: np.ndarray | None = None,
        global_feat: np.ndarray | None = None,
    ) -> None:
        self.shard = shard
        self.geom = geom
        self.rung = rung.strip().upper()
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.include_truth = bool(include_truth)
        self.max_pix = int(max_pix)
        self.max_bars = int(max_bars)
        self.max_spec = int(max_spec)
        self.seed = int(seed)
        self._epoch = 0

        # Exact rung-level frontend ablation flags
        self.legacy_si_z_bug = self.rung == "E1-A"
        self.legacy_spec_mix = self.rung == "E1-A"
        self.cap_2048 = self.rung in ("E1-A", "E1-B")
        self.binary_pixels = self.rung in ("E1-A", "E1-B")

        if v_anchor_mm is None or has_si_obs is None:
            self.v_anchor_mm, self.has_si_obs = _precompute_shard_pv_anchors(
                shard,
                geom,
                legacy_si_z_bug=self.legacy_si_z_bug,
                binary_pixels=self.binary_pixels,
                cap_2048=self.cap_2048,
            )
        else:
            self.v_anchor_mm = v_anchor_mm
            self.has_si_obs = has_si_obs

        if spec_feat is None or global_feat is None:
            self.spec_feat, self.global_feat = _precompute_shard_aux_features(
                shard,
                cap_2048=self.cap_2048,
                binary_pixels=self.binary_pixels,
                legacy_spec_mix=self.legacy_spec_mix,
            )
        else:
            self.spec_feat = spec_feat
            self.global_feat = global_feat

        self.bal_ht_weight = bal_ht_weight
        self.n_events = len(shard)

    def __len__(self) -> int:
        return math.ceil(self.n_events / self.batch_size)

    def build_batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        # Load silicon clusters (exact 2048 cap on E1-A/B vs full 4096 on E1-C..E!) & spectrometer hits
        # Pass max_bars=1 to FastCSRShard.get_batch and build the ZERO-TRUNCATION (100% of all <=4320
        # active bars across all 54 stations!) dense `(B, 2, 54, 40)` scintillator grid directly below!
        eff_max_pix = min(self.max_pix, 2048) if self.cap_2048 else self.max_pix
        raw = self.shard.get_batch(
            idx,
            max_pix=eff_max_pix,
            max_bars=1,
            max_spec=self.max_spec,
            include_cal_grid=False,
            include_flanks=False,
            include_truth=self.include_truth,
        )
        # Drop 1-bar dummy arrays; replace with 100%-complete zero-truncation `(B, 2, 54, 40)` grid
        for drop_k in (
            "bar_station", "bar_view", "bar_idx", "bar_pe_sat", "bar_e_tobit_mev",
            "bar_is_sat", "bar_time_ns", "bar_flanks_pe", "bar_mask", "bar_true_edep_mev",
        ):
            raw.pop(drop_k, None)

        bsz = len(idx)
        full_ip, full_g, full_lens = self.shard._gather_csr(self.shard["bar_indptr"], idx, max_len=None)
        pe_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32)
        time_grid = np.full((bsz, 2, 54, 40), -1.0, dtype=np.float32)
        tv_grid = np.zeros((bsz, 2, 54, 40), dtype=np.bool_)
        true_edep_grid = np.zeros((bsz, 2, 54, 40), dtype=np.float32) if (self.include_truth and "bar_true_edep_mev" in self.shard) else None

        if len(full_g) > 0:
            ev_b = np.repeat(np.arange(bsz, dtype=np.int32), full_lens)
            st_b = np.asarray(self.shard["bar_station"][full_g], dtype=np.int32)
            vi_b = np.asarray(self.shard["bar_view_idx"][full_g], dtype=np.uint8)
            vw_b = ((vi_b >> 6) & 1).astype(np.int32)
            bi_b = (vi_b & 0x3F).astype(np.int32)
            pe_b = np.asarray(self.shard["bar_pe_sat"][full_g], dtype=np.float32)
            tm_b = np.asarray(self.shard["bar_time_ns"][full_g], dtype=np.float32)
            has_t = (pe_b >= 3.0) & np.isfinite(tm_b) & (tm_b >= 0.0)
            pe_grid[ev_b, vw_b, st_b, bi_b] = pe_b
            time_grid[ev_b, vw_b, st_b, bi_b] = np.where(has_t, tm_b, -1.0)
            tv_grid[ev_b, vw_b, st_b, bi_b] = has_t
            if true_edep_grid is not None:
                true_edep_grid[ev_b, vw_b, st_b, bi_b] = np.asarray(
                    self.shard["bar_true_edep_mev"][full_g], dtype=np.float32
                )

        raw["scint_pe_grid"] = pe_grid
        raw["scint_time_grid"] = time_grid
        raw["scint_time_valid_grid"] = tv_grid
        if true_edep_grid is not None:
            raw["true_bar_edep_grid"] = true_edep_grid

        # Apply exact rung-level pixel/spectrometer input ablations (strictly pure-observable!)
        if self.legacy_si_z_bug:
            xyz = raw["pix_xyz_mm"].copy()
            pl = raw["pix_plane"]
            m_tgt = raw["pix_mask"] & (pl >= 0) & (pl < 12)
            xyz[:, :, 2] = np.where(m_tgt, xyz[:, :, 2] - float(DBBDB51_SI_Z_SHIFT_MM), xyz[:, :, 2])
            raw["pix_xyz_mm"] = xyz

        if self.binary_pixels:
            raw["pix_edep_mip"] = np.where(raw["pix_mask"], 1.0, 0.0).astype(np.float32)
            raw["pix_is_double_mip"] = np.zeros_like(raw["pix_is_double_mip"])
            raw["pix_double_mip_frac"] = np.zeros_like(raw["pix_double_mip_frac"])

        if self.legacy_spec_mix:
            raw["spec_zone"] = np.where(raw["spec_mask"], 1, 0).astype(np.int8)

        # Attach precomputed pure-observable anchors & summary features
        raw["v_anchor_mm"] = self.v_anchor_mm[idx]
        raw["has_si_obs"] = self.has_si_obs[idx]
        raw["spec_feat"] = self.spec_feat[idx]
        raw["global_feat"] = self.global_feat[idx]
        raw["pix_valid"] = raw["pix_mask"]
        raw["spec_valid"] = raw["spec_mask"]

        if self.include_truth:
            # Attach exact split neutrino-subtracted visible 3-momentum & SV targets for training loss()
            for tk in ("true_p_vis_x_gev", "true_p_vis_y_gev", "true_p_vis_z_gev", "true_e_vis_gev"):
                if tk in self.shard:
                    raw[tk] = np.asarray(self.shard[tk][idx], dtype=np.float32)
            if "true_sv_x_mm" in self.shard:
                raw["true_sv_xyz_mm"] = np.stack(
                    [
                        np.asarray(self.shard["true_sv_x_mm"][idx], dtype=np.float32),
                        np.asarray(self.shard["true_sv_y_mm"][idx], dtype=np.float32),
                        np.asarray(self.shard["true_sv_z_mm"][idx], dtype=np.float32),
                    ],
                    axis=1,
                )
            raw["vertex_valid"] = (np.asarray(self.shard["is_empty"][idx], dtype=np.int8) == 0).astype(np.int8)
            if self.bal_ht_weight is not None:
                raw["bal_ht_weight"] = self.bal_ht_weight[idx]

        return {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in raw.items()}

    def __iter__(self) -> Iterator[dict[str, torch.Tensor]]:
        self._epoch += 1
        if self.shuffle:
            rng = np.random.default_rng(self.seed + self._epoch * 1009)
            order = rng.permutation(self.n_events)
        else:
            order = np.arange(self.n_events, dtype=np.int64)

        slices = [order[i : i + self.batch_size] for i in range(0, self.n_events, self.batch_size)]
        # 2-worker CPU prefetch overlaps CSR gather with GPU forward/backward
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(self.build_batch, sl) for sl in slices[:2]]
            next_i = 2
            while futs:
                batch = futs.pop(0).result()
                if next_i < len(slices):
                    futs.append(pool.submit(self.build_batch, slices[next_i]))
                    next_i += 1
                yield batch


def _extract_shard_eval_meta(shard: FastCSRShard) -> dict[str, np.ndarray]:
    """Extract evaluation metadata dict for `evaluate_rung_full_scorecard()` (never fed to model)."""
    n_ev = len(shard)
    n_ib_t = np.asarray(shard["n_inbore_tracks"], dtype=np.int64)
    has_di = np.asarray(shard["has_os_dimuon"], dtype=bool)
    reg = np.asarray(shard["regime_obs_id"], dtype=np.int64)
    e_scint = np.asarray(shard["scint_tobit_mev_sum"], dtype=np.float64) * 1e-3
    nsbi_obs = {
        "regime_obs_id": reg,
        "has_os_dimuon": has_di,
        "n_inbore_muons": n_ib_t,
        "e_vis_gev": e_scint,
    }
    return {
        "label_4": np.asarray(shard["label_4"], dtype=np.int64),
        "label_7": np.asarray(shard["label_7"], dtype=np.int64),
        "bg_proc_id": np.asarray(shard["bg_proc_id"], dtype=np.int64),
        "charm_flag": np.asarray(shard["charm_flag"], dtype=np.int64),
        "is_w184": np.asarray(shard["is_w184"], dtype=bool),
        "regime_obs_id": reg,
        "ht_weight": np.asarray(shard["ht_weight"], dtype=np.float64),
        "chunk_id": np.asarray(shard["chunk_id"], dtype=np.int64),
        "init_e_gev": np.asarray(shard["init_e_gev"], dtype=np.float64),
        "vertex_xyz_mm": np.asarray(shard["vertex_xyz_mm"], dtype=np.float32),
        "vertex_valid": (np.asarray(shard["is_empty"], dtype=np.int8) == 0).astype(np.int8),
        "true_p_vis_x_gev": np.asarray(shard["true_p_vis_x_gev"], dtype=np.float32),
        "true_p_vis_y_gev": np.asarray(shard["true_p_vis_y_gev"], dtype=np.float32),
        "true_p_vis_z_gev": np.asarray(shard["true_p_vis_z_gev"], dtype=np.float32),
        "true_e_vis_gev": np.asarray(shard["true_e_vis_gev"], dtype=np.float32),
        "true_e_had_gev": np.asarray(shard["true_e_had_gev"], dtype=np.float32),
        "true_e_lep_gev": np.asarray(shard["true_e_lep_gev"], dtype=np.float32),
        "true_bar_edep_mev_sum": np.asarray(shard["true_bar_edep_mev_sum"], dtype=np.float32),
        "true_nomad_cos_philH": np.asarray(shard["true_nomad_cos_philH"], dtype=np.float32),
        "n_sat_bars": np.asarray(shard["n_sat_bars"], dtype=np.int32),
        "nsbi_obs": nsbi_obs,
        "n_events": n_ev,
    }


def _with_model_nsbi_obs(
    base_obs: Mapping[str, Any],
    preds: Mapping[str, np.ndarray],
    *,
    use_tail_score: bool = True,
) -> dict[str, Any]:
    """Attach strictly pure-observable model outputs required by `fit_locked_router_config` & `assign_nsbi_channels_locked`."""
    obs = dict(base_obs)
    tau_s = preds["s_np"] if (use_tail_score and "s_np" in preds) else preds["s_tau"]
    obs["tau_llr"] = np.asarray(tau_s, dtype=np.float64)
    if "charm_logit" in preds and preds["charm_logit"] is not None:
        cl = np.clip(np.asarray(preds["charm_logit"], dtype=np.float64), -20.0, 20.0)
        obs["charm_prob"] = 1.0 / (1.0 + np.exp(-cl))
    if "probs4" in preds and preds["probs4"] is not None:
        p4 = np.asarray(preds["probs4"], dtype=np.float64)
        obs["has_prompt_e"] = (p4[:, 0] >= 0.45)
        obs["pi0_em_frac"] = np.clip(0.50 * p4[:, 0] + 0.35 * p4[:, 3], 0.0, 1.0)
    return obs


# ---------------------------------------------------------------------------
# Full Inference with Physical Calorimeter + Kinematic + Bar Desat Outputs
# ---------------------------------------------------------------------------

@torch.no_grad()
def infer_e1_model(
    model: Gen5Multimodal3DNet,
    loader: E1FastCSRDataLoader,
    device: torch.device,
    *,
    use_amp: bool = True,
) -> dict[str, np.ndarray]:
    """Strictly pure-observable inference collecting classification, PV, physical cal E/pT, and kin head."""
    model.eval()
    amp_dtype = (
        (torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16)
        if (use_amp and device.type == "cuda")
        else None
    )
    keys = (
        "logits7",
        "probs4",
        "s_tau",
        "s_np",
        "proc5_logits",
        "charm_logit",
        "v_pv_mm",
        "scale_pv_mm",
        "base_scale_pv_mm",
        "z_fuse",
        "o_route",
        "e_floor_sum_mev",
        "e_hat_sum_mev",
        "e_cal_sum_gev",
        "phys_p_cal_xyz_gev",
        "kin_vec_pred",
        "cov_pt_gev2",
        "cos_philH",
        "chi2_pt_miss",
    )
    buf: dict[str, list[np.ndarray]] = {k: [] for k in keys}

    for raw_batch in loader:
        batch = {
            k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v)
            for k, v in raw_batch.items()
        }
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype is not None)):
            out = model(batch)

        # Apples-to-apples physical calorimeter vector momentum from e_hat_grid + station_xyz_mm
        # Identical formula across E1-A..E (uses fixed nominal sampling factor on E1-A..D, e/h on E1-E)
        st_xyz = out["cal_station_xyz_mm"].float()        # (B, 54, 3)
        pv_anc = out["cal_cal_pv_anchor_mm"].float()      # (B, 3)
        e_cal_st = out["cal_e_cal_station_gev"].float()   # (B, 54)
        dr = st_xyz - pv_anc[:, None, :]
        dr_fwd = torch.stack([dr[:, :, 0], dr[:, :, 1], dr[:, :, 2].clamp_min(0.0) + 200.0], dim=-1)
        u_vec = dr_fwd / torch.sqrt(dr_fwd.square().sum(dim=-1, keepdim=True) + 1.0)
        p_cal = (e_cal_st[:, :, None] * u_vec).sum(dim=1)  # (B, 3) GeV
        # Add pure-observable in-bore muon pz if present
        has_mu = (batch["n_inbore_tracks"].float() > 0.0)
        p_mu = batch["lead_inbore_p_gev"].float().clamp(0.0, 2400.0) * has_mu.float()
        p_cal = p_cal.clone()
        p_cal[:, 2] = p_cal[:, 2] + p_mu

        buf["logits7"].append(out["logits7"].float().cpu().numpy())
        buf["probs4"].append(out["probs4"].float().cpu().numpy())
        buf["s_tau"].append(out["s_tau"].float().cpu().numpy())
        buf["s_np"].append(out["s_np"].float().cpu().numpy())
        buf["proc5_logits"].append(out["proc5_logits"].float().cpu().numpy())
        buf["charm_logit"].append(out["charm_logit"].float().cpu().numpy())
        buf["v_pv_mm"].append(out["v_pv_mm"].float().cpu().numpy())
        buf["scale_pv_mm"].append(out["scale_pv_mm"].float().cpu().numpy())
        buf["base_scale_pv_mm"].append(out["base_scale_pv_mm"].float().cpu().numpy())
        buf["z_fuse"].append(out["z_fuse"].float().cpu().numpy())
        buf["o_route"].append(batch["o_route"].float().cpu().numpy())
        buf["e_floor_sum_mev"].append(out["cal_e_floor_sum_mev"].float().cpu().numpy())
        buf["e_hat_sum_mev"].append(out["cal_e_hat_sum_mev"].float().cpu().numpy())
        buf["e_cal_sum_gev"].append(out["cal_e_cal_sum_gev"].float().cpu().numpy())
        buf["phys_p_cal_xyz_gev"].append(p_cal.cpu().numpy())
        buf["kin_vec_pred"].append(out["cal_kin_vec_pred"].float().cpu().numpy())
        buf["cov_pt_gev2"].append(out["cal_cov_pt_gev2"].float().cpu().numpy())
        buf["cos_philH"].append(out["cal_cos_philH"].float().cpu().numpy())
        buf["chi2_pt_miss"].append(out["cal_chi2_pt_miss"].float().cpu().numpy())

    return {k: np.concatenate(v, axis=0) for k, v in buf.items()}


@torch.no_grad()
def evaluate_per_bar_desat_on_r11_sidecar(
    model: Gen5Multimodal3DNet,
    dev_val_shard: FastCSRShard,
    geom: Gen5GeometryP0,
    rung: str,
    device: torch.device,
    *,
    sidecar_path: Path = DEV_VAL_BAR_TRUTH_PATH,
    batch_size: int = 256,
    precomputed_loader: E1FastCSRDataLoader | None = None,
) -> dict[str, Any]:
    """Evaluate exact per-bar saturated-bar RMSE/MAE on `@cache-eng`'s `dev_val_bar_truth_edep.npz`."""
    if not sidecar_path.is_file():
        return {"evaluated": False, "reason": f"Sidecar not yet present at {sidecar_path}"}

    with np.load(sidecar_path, allow_pickle=False) as sc:
        ev_idx = np.asarray(sc["dev_val_event_idx"], dtype=np.int64)
        bar_ip_sc = np.asarray(sc["bar_indptr"], dtype=np.int64)
        bar_te_sc = np.asarray(sc["bar_true_edep_mev"], dtype=np.float32)
        y4_sc = np.asarray(sc["label_4"], dtype=np.int64)

    cal_enc = model.cal_encoder
    cal_enc.eval()
    loader = E1FastCSRDataLoader(
        dev_val_shard,
        geom,
        rung=rung,
        batch_size=batch_size,
        shuffle=False,
        include_truth=False,
        max_pix=16,
        max_bars=4096,
        v_anchor_mm=None if precomputed_loader is None else precomputed_loader.v_anchor_mm,
        has_si_obs=None if precomputed_loader is None else precomputed_loader.has_si_obs,
        spec_feat=None if precomputed_loader is None else precomputed_loader.spec_feat,
        global_feat=None if precomputed_loader is None else precomputed_loader.global_feat,
    )

    err_tobit_mev: list[np.ndarray] = []
    err_desat_mev: list[np.ndarray] = []
    err_tobit_log: list[np.ndarray] = []
    err_desat_log: list[np.ndarray] = []
    sat_cls_list: list[np.ndarray] = []

    for st_i in range(0, len(ev_idx), batch_size):
        sub_pos = np.arange(st_i, min(len(ev_idx), st_i + batch_size), dtype=np.int64)
        sub_ev = ev_idx[sub_pos]
        batch = loader.build_batch(sub_ev)
        batch_dev = {k: (v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
        out = cal_enc(batch_dev)
        e_fl_g = out["e_floor_grid"].float().cpu().numpy()   # (B, 2, 54, 40)
        e_ht_g = out["e_hat_grid"].float().cpu().numpy()     # (B, 2, 54, 40)
        sat_g = out["sat_mask_grid"].bool().cpu().numpy()    # (B, 2, 54, 40)
        bar_ip_va = dev_val_shard["bar_indptr"]
        bar_st_va = dev_val_shard["bar_station"]
        bar_vi_va = dev_val_shard["bar_view_idx"]

        for loc_b, pos_k in enumerate(sub_pos):
            ev_i = int(sub_ev[loc_b])
            lo_s, hi_s = int(bar_ip_sc[pos_k]), int(bar_ip_sc[pos_k + 1])
            lo_v, hi_v = int(bar_ip_va[ev_i]), int(bar_ip_va[ev_i + 1])
            ln = min(hi_s - lo_s, hi_v - lo_v)
            if ln <= 0:
                continue
            st_k = np.asarray(bar_st_va[lo_v : lo_v + ln], dtype=np.int32)
            vi_k = np.asarray(bar_vi_va[lo_v : lo_v + ln], dtype=np.uint8)
            vw_k = ((vi_k >> 6) & 1).astype(np.int32)
            bi_k = (vi_k & 0x3F).astype(np.int32)
            sm = sat_g[loc_b, vw_k, st_k, bi_k]
            if not np.any(sm):
                continue
            t_v = bar_te_sc[lo_s : lo_s + ln][sm].astype(np.float64)
            f_v = e_fl_g[loc_b, vw_k[sm], st_k[sm], bi_k[sm]].astype(np.float64)
            h_v = e_ht_g[loc_b, vw_k[sm], st_k[sm], bi_k[sm]].astype(np.float64)
            ok = np.isfinite(t_v) & (t_v > 0.0)
            if not np.any(ok):
                continue
            t_v, f_v, h_v = t_v[ok], f_v[ok], h_v[ok]
            err_tobit_mev.append(f_v - t_v)
            err_desat_mev.append(h_v - t_v)
            err_tobit_log.append(np.log1p(f_v) - np.log1p(t_v))
            err_desat_log.append(np.log1p(h_v) - np.log1p(t_v))
            sat_cls_list.append(np.full(len(t_v), int(y4_sc[pos_k]), dtype=np.int64))

    if not err_tobit_mev:
        return {"evaluated": False, "reason": "No saturated bars matched"}

    et = np.concatenate(err_tobit_mev)
    ed = np.concatenate(err_desat_mev)
    etl = np.concatenate(err_tobit_log)
    edl = np.concatenate(err_desat_log)
    cls = np.concatenate(sat_cls_list)

    def _stats(a: np.ndarray, al: np.ndarray) -> dict[str, float]:
        return {
            "rmse_mev": float(np.sqrt(np.mean(a * a))),
            "mae_mev": float(np.mean(np.abs(a))),
            "med_abs_err_mev": float(np.median(np.abs(a))),
            "log1p_rmse": float(np.sqrt(np.mean(al * al))),
            "log1p_mae": float(np.mean(np.abs(al))),
        }

    per_class: dict[str, Any] = {}
    for c, cname in enumerate(CLASS4_NAMES):
        mc = cls == c
        if np.any(mc):
            st_t = _stats(et[mc], etl[mc])
            st_d = _stats(ed[mc], edl[mc])
            per_class[cname] = {
                "n_sat_bars": int(np.sum(mc)),
                "tobit_floor": st_t,
                "dampe_desat": st_d,
                "rmse_drop_pct": float((st_t["rmse_mev"] - st_d["rmse_mev"]) / max(st_t["rmse_mev"], 1e-6) * 100.0),
                "log1p_rmse_drop_pct": float((st_t["log1p_rmse"] - st_d["log1p_rmse"]) / max(st_t["log1p_rmse"], 1e-6) * 100.0),
            }

    g_t = _stats(et, etl)
    g_d = _stats(ed, edl)
    return {
        "evaluated": True,
        "n_events": int(len(ev_idx)),
        "n_sat_bars": int(len(et)),
        "tobit_floor": g_t,
        "dampe_desat": g_d,
        "rmse_drop_pct": float((g_t["rmse_mev"] - g_d["rmse_mev"]) / max(g_t["rmse_mev"], 1e-6) * 100.0),
        "log1p_rmse_drop_pct": float((g_t["log1p_rmse"] - g_d["log1p_rmse"]) / max(g_t["log1p_rmse"], 1e-6) * 100.0),
        "per_class": per_class,
    }


def _compute_kinematic_resolution_summary(
    preds: Mapping[str, np.ndarray],
    meta: Mapping[str, np.ndarray],
    *,
    use_learned_head: bool,
) -> dict[str, Any]:
    """Compute exact `|err(E_vis)|`, `|err(p_T)|`, `|err(p_z)|/p_z`, and NOMAD resolution on `Dev-Val`."""
    tx = meta["true_p_vis_x_gev"].astype(np.float64)
    ty = meta["true_p_vis_y_gev"].astype(np.float64)
    tz = np.maximum(meta["true_p_vis_z_gev"].astype(np.float64), 0.0)
    te = np.maximum(meta["true_e_vis_gev"].astype(np.float64), 0.0)
    te_scint = np.maximum(meta["true_bar_edep_mev_sum"].astype(np.float64), 0.0)
    t_cos = meta["true_nomad_cos_philH"].astype(np.float64)
    y4 = meta["label_4"].astype(np.int64)
    n_sat = meta["n_sat_bars"].astype(np.int32)
    valid = np.isfinite(tx) & np.isfinite(ty) & np.isfinite(tz) & (te > 1.0)

    # 1. Scintillator energy sum recovery (E_floor vs E_hat against true_bar_edep_mev_sum)
    e_fl_sum = preds["e_floor_sum_mev"].astype(np.float64)
    e_ht_sum = preds["e_hat_sum_mev"].astype(np.float64)
    sat_ev = valid & (n_sat > 0) & (te_scint > 10.0)
    scint_rel_err_tobit = np.abs(e_fl_sum - te_scint) / np.maximum(te_scint, 1.0)
    scint_rel_err_desat = np.abs(e_ht_sum - te_scint) / np.maximum(te_scint, 1.0)

    # 2. Apples-to-apples physical calorimeter vector momentum (from e_hat_grid + 3D stereo + in-bore mu)
    p_phys = preds["phys_p_cal_xyz_gev"].astype(np.float64)
    e_phys = np.linalg.norm(p_phys, axis=-1)
    pt_err_phys = np.hypot(p_phys[:, 0] - tx, p_phys[:, 1] - ty)
    evis_err_phys = np.abs(e_phys - te)
    evis_rel_phys = evis_err_phys / np.maximum(te, 1.0)
    pz_rel_phys = np.abs(p_phys[:, 2] - tz) / np.maximum(tz, 1.0)

    # 3. Learned heteroscedastic kinematic head (active on E1-E)
    kv = preds["kin_vec_pred"].astype(np.float64)
    pz_hd = np.expm1(np.clip(kv[:, 0], 0.0, 10.0))
    px_hd, py_hd = kv[:, 1], kv[:, 2]
    ehad_hd = np.expm1(np.clip(kv[:, 3], 0.0, 10.0))
    elep_hd = np.expm1(np.clip(kv[:, 4], 0.0, 10.0))
    evis_hd = ehad_hd + elep_hd
    pt_err_hd = np.hypot(px_hd - tx, py_hd - ty)
    evis_err_hd = np.abs(evis_hd - te)
    evis_rel_hd = evis_err_hd / np.maximum(te, 1.0)
    pz_rel_hd = np.abs(pz_hd - tz) / np.maximum(tz, 1.0)
    cos_err_hd = np.abs(preds["cos_philH"].astype(np.float64) - t_cos)

    # Primary reported arrays: learned head on E1-E, physical calorimeter on E1-A..D
    pt_err_use = pt_err_hd if use_learned_head else pt_err_phys
    evis_err_use = evis_err_hd if use_learned_head else evis_err_phys
    evis_rel_use = evis_rel_hd if use_learned_head else evis_rel_phys
    pz_rel_use = pz_rel_hd if use_learned_head else pz_rel_phys

    # Heteroscedastic Sigma_pT Mahalanobis calibration check (2D Gaussian median chi2 = 2*ln(2) = 1.3863)
    cov = preds["cov_pt_gev2"].astype(np.float64)
    dx_h, dy_h = px_hd - tx, py_hd - ty
    det = np.maximum(cov[:, 0, 0] * cov[:, 1, 1] - cov[:, 0, 1] ** 2, 1e-6)
    mahal2 = (cov[:, 1, 1] * dx_h ** 2 - 2.0 * cov[:, 0, 1] * dx_h * dy_h + cov[:, 0, 0] * dy_h ** 2) / det

    per_class: dict[str, Any] = {}
    for c, cname in enumerate(CLASS4_NAMES):
        mc = valid & (y4 == c)
        if np.any(mc):
            per_class[cname] = {
                "n": int(np.sum(mc)),
                "med_abs_err_pt_gev": float(np.median(pt_err_use[mc])),
                "p68_abs_err_pt_gev": float(np.quantile(pt_err_use[mc], 0.6827)),
                "med_abs_err_pt_phys_gev": float(np.median(pt_err_phys[mc])),
                "med_abs_err_evis_gev": float(np.median(evis_err_use[mc])),
                "med_rel_err_evis": float(np.median(evis_rel_use[mc])),
                "med_rel_err_pz": float(np.median(pz_rel_use[mc])),
                "med_scint_rel_err_tobit": float(np.median(scint_rel_err_tobit[mc])),
                "med_scint_rel_err_desat": float(np.median(scint_rel_err_desat[mc])),
                "med_abs_err_cos_philH": float(np.median(cos_err_hd[mc])),
            }

    return {
        "med_abs_err_pt_gev": float(np.median(pt_err_use[valid])),
        "p68_abs_err_pt_gev": float(np.quantile(pt_err_use[valid], 0.6827)),
        "med_abs_err_pt_phys_gev": float(np.median(pt_err_phys[valid])),
        "med_abs_err_evis_gev": float(np.median(evis_err_use[valid])),
        "med_abs_err_evis_phys_gev": float(np.median(evis_err_phys[valid])),
        "med_rel_err_evis": float(np.median(evis_rel_use[valid])),
        "med_rel_err_evis_phys": float(np.median(evis_rel_phys[valid])),
        "med_rel_err_pz": float(np.median(pz_rel_use[valid])),
        "med_abs_err_cos_philH": float(np.median(cos_err_hd[valid])),
        "sat_events_med_scint_rel_err_tobit": float(np.median(scint_rel_err_tobit[sat_ev])) if np.any(sat_ev) else float("nan"),
        "sat_events_med_scint_rel_err_desat": float(np.median(scint_rel_err_desat[sat_ev])) if np.any(sat_ev) else float("nan"),
        "cov_pt_mahal2_median": float(np.median(mahal2[valid])),
        "cov_pt_68pct_coverage": float(np.mean(mahal2[valid] <= 2.2789)),  # chi2_2(0.6827) = 2.2789
        "per_class": per_class,
        "_arrays": {
            "pt_err": pt_err_use,
            "pz_rel": pz_rel_use,
            "cos_err": cos_err_hd,
        },
    }


# ---------------------------------------------------------------------------
# Single Deployable Rung Training + Evaluation (`E1-A..E`)
# ---------------------------------------------------------------------------

def run_single_deployable_rung(
    rung: str,
    seed: int,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    epochs: int = 16,
    batch_size: int = 256,
    eval_batch_size: int = 512,
    lr: float = 1.4e-3,
    n_boot: int = 2000,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Train & evaluate one deployable E1 rung (`E1-A..E`) with one seed strictly under SealAuditGuard."""
    rung = rung.strip().upper()
    if rung not in DEPLOYABLE_RUNGS:
        raise ValueError(f"Unsupported deployable rung {rung!r}; expected {DEPLOYABLE_RUNGS}")

    t_start = time.time()
    _set_seed(seed)
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    with Gen5SealAuditGuard() as guard:
        geom = load_geometry_p0()
        sh_tr = open_fast_csr_shard("train80k", geom=geom)
        sh_sc = open_fast_csr_shard("dev_screen", geom=geom)
        sh_va = open_fast_csr_shard("dev_val", geom=geom)

        y4_tr = np.asarray(sh_tr["label_4"], dtype=np.int64)
        ht_tr = np.asarray(sh_tr["ht_weight"], dtype=np.float32)
        bg_tr = np.asarray(sh_tr["bg_proc_id"], dtype=np.int64)
        bal_ht_tr = compute_within_class_bal_ht_weights(ht_tr, y4_tr)

        tr_loader = E1FastCSRDataLoader(
            sh_tr,
            geom,
            rung=rung,
            batch_size=batch_size,
            shuffle=True,
            include_truth=True,
            max_pix=4096,
            max_bars=4320,
            seed=seed,
            bal_ht_weight=bal_ht_tr,
        )
        tr_eval_loader = E1FastCSRDataLoader(
            sh_tr,
            geom,
            rung=rung,
            batch_size=eval_batch_size,
            shuffle=False,
            include_truth=False,
            max_pix=4096,
            max_bars=4320,
            v_anchor_mm=tr_loader.v_anchor_mm,
            has_si_obs=tr_loader.has_si_obs,
            spec_feat=tr_loader.spec_feat,
            global_feat=tr_loader.global_feat,
        )
        sc_loader = E1FastCSRDataLoader(
            sh_sc,
            geom,
            rung=rung,
            batch_size=eval_batch_size,
            shuffle=False,
            include_truth=False,
            max_pix=4096,
            max_bars=4320,
        )
        va_loader = E1FastCSRDataLoader(
            sh_va,
            geom,
            rung=rung,
            batch_size=eval_batch_size,
            shuffle=False,
            include_truth=False,
            max_pix=4096,
            max_bars=4320,
        )

        # Build pluggable 3D multimodal network with exact E1 rung calorimeter encoder
        cal_cfg = e1_rung_cal_config(rung, d_model=128, d_out=256)
        cal_enc = CalorimeterDesat3DEncoder(cal_cfg, geom)
        model = Gen5Multimodal3DNet(
            cal_encoder=cal_enc,
            d_model=128,
            z_dim=256,
            dropout=0.10,
            min_scale_mm=0.05,
        ).to(device)
        n_params = int(sum(p.numel() for p in model.parameters()))

        # Extra auxiliary training losses strictly inside loss() (zero truth in forward!)
        def _e1_extra_aux(out: dict[str, torch.Tensor], batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
            aux: dict[str, torch.Tensor] = {}
            w_b = batch.get("bal_ht_weight", batch.get("ht_weight"))
            if cal_cfg.enable_dampe_desat:
                aux["aux_e1_desat"] = compute_dampe_desat_loss(out, batch, sample_weight=w_b)
            if cal_cfg.enable_kin_nomad_head:
                aux["aux_e1_kin"] = compute_kinematic_nomad_loss(
                    out,
                    batch,
                    sample_weight=w_b,
                    min_pt_sigma_gev=cal_cfg.min_pt_sigma_gev,
                    enable_eh_loss=cal_cfg.enable_eh_compensation,
                )
            return aux

        train_cfg = Phase1TrainConfig(
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            weight_decay=2e-4,
            grad_cap_ratio=0.50,
            grad_cap_every=8,
            use_amp=(device.type == "cuda"),
            seed=seed,
            aux_custom_weight=0.30,
        )
        print(
            f"[E1] Starting {rung} seed={seed} on {device} | params={n_params:,} | "
            f"epochs={epochs} bs={batch_size} | desat={cal_cfg.enable_dampe_desat} "
            f"eh={cal_cfg.enable_eh_compensation} nom={cal_cfg.enable_kin_nomad_head}",
            flush=True,
        )
        train_info = train_phase1_rung(
            model,
            tr_loader,
            device,
            cfg=train_cfg,
            extra_aux_loss_fn=_e1_extra_aux if (cal_cfg.enable_dampe_desat or cal_cfg.enable_kin_nomad_head) else None,
            rung_name=f"{rung}_s{seed}",
        )
        print(
            f"[E1] Finished Stage-1 {rung} seed={seed} in {train_info['elapsed_s']:.1f}s "
            f"(final prim={train_info['history'][-1]['primary_loss']:.4f})",
            flush=True,
        )

        # Stage 2: Extract frozen train latents & fit 100%-frozen Head B (SpectralNormNPHead + RU-KL-DRO + INFERNO)
        tr_preds = infer_e1_model(model, tr_eval_loader, device, use_amp=(device.type == "cuda"))
        dro_cfg = RUKLDROConfig(
            fpr_bands=(0.01, 0.001),
            band_alphas=(0.55, 0.45),
            band_lambdas=(1.50, 1.50),
            lambda_kl=1.50,
            lr=1.5e-3,
            epochs=12,
            batch_size=1024,
            seed=seed,
        )
        head_b, head_b_hist = fit_frozen_head_b_on_train(
            model,
            tr_preds,
            label_4_train=y4_tr,
            ht_weight_train=ht_tr,
            bg_proc_id_train=bg_tr,
            device=device,
            dro_cfg=dro_cfg,
            enable_inferno=True,
            lambda_inferno=0.08,
        )
        del tr_preds
        gc.collect()

        # Gate-A truth invariance (atol=0.0) & single-event i.i.d. (<= 1e-6) on real Dev-Val batch
        gate_batch = va_loader.build_batch(np.arange(8, dtype=np.int64))
        model_cpu = model.to("cpu")
        model_cpu.eval()
        gate_truth = verify_gen5_truth_invariance(model_cpu, gate_batch, atol=0.0)
        gate_iid = verify_single_event_iid_invariance(model_cpu, gate_batch, atol=1e-6)
        model = model_cpu.to(device)
        print(
            f"[E1] Gate-A {rung} s{seed}: truth_diff={gate_truth['max_abs_diff']:.1e} "
            f"iid_diff={gate_iid['max_abs_diff']:.1e}",
            flush=True,
        )

        # Full inference on Dev-Screen (253k) & Dev-Val (252.7k)
        sc_meta = _extract_shard_eval_meta(sh_sc)
        va_meta = _extract_shard_eval_meta(sh_va)
        sc_preds = infer_e1_model(model, sc_loader, device, use_amp=(device.type == "cuda"))
        va_preds = infer_e1_model(model, va_loader, device, use_amp=(device.type == "cuda"))

        # Kinematic & desaturation resolution tables on Dev-Val
        kin_res = _compute_kinematic_resolution_summary(
            va_preds, va_meta, use_learned_head=cal_cfg.enable_kin_nomad_head
        )
        kin_arrays = kin_res.pop("_arrays")

        # Per-bar saturated-bar RMSE/MAE on @cache-eng's r==11 sidecar (reusing va_loader precomputes!)
        bar_desat_r11 = evaluate_per_bar_desat_on_r11_sidecar(
            model,
            sh_va,
            geom,
            rung,
            device,
            sidecar_path=DEV_VAL_BAR_TRUTH_PATH,
            precomputed_loader=va_loader,
        )

        # Universal 7-group scorecard (Empirical-Bayes 9/9 PV pulls + Dev-Screen T scaling + ATLAS NSBI)
        sc_meta_eval = dict(sc_meta)
        va_meta_eval = dict(va_meta)
        sc_meta_eval["nsbi_obs"] = _with_model_nsbi_obs(sc_meta["nsbi_obs"], sc_preds, use_tail_score=True)
        va_meta_eval["nsbi_obs"] = _with_model_nsbi_obs(va_meta["nsbi_obs"], va_preds, use_tail_score=True)

        eb_cal = EmpiricalBayesPVPullCalibrator()
        scorecard = evaluate_rung_full_scorecard(
            screen_preds=sc_preds,
            screen_meta=sc_meta_eval,
            val_preds=va_preds,
            val_meta=va_meta_eval,
            use_tail_score=True,
            eb_calibrator=eb_cal,
            kin_err_pt_gev_val=kin_arrays["pt_err"],
            kin_rel_err_pz_val=kin_arrays["pz_rel"],
            nomad_cos_phi_err_val=kin_arrays["cos_err"],
            n_boot=n_boot,
            seed=2026332 + seed,
        )
        eb_cal.apply_to_model(model)

        # Save compact predictions for paired McNemar/DeLong tests (and frozen z_fuse on E1-C s42 for E1-F/G/H!)
        slug = _rung_slug(rung)
        pred_path = out_dir / f"e1_preds_{slug}_s{seed}.npz"
        pred_save: dict[str, np.ndarray] = {
            "probs4_screen": sc_preds["probs4"].astype(np.float32),
            "s_np_screen": sc_preds["s_np"].astype(np.float32),
            "s_tau_screen": sc_preds["s_tau"].astype(np.float32),
            "probs4_val": va_preds["probs4"].astype(np.float32),
            "s_np_val": va_preds["s_np"].astype(np.float32),
            "s_tau_val": va_preds["s_tau"].astype(np.float32),
            "charm_logit_val": va_preds["charm_logit"].astype(np.float32),
        }
        np.savez_compressed(pred_path, **pred_save)

        # Save checkpoints for E1-C (seed 42, clean detector backbone for E1-F/G/H probes) and all E1-E seeds
        ckpt_path_str: str | None = None
        if rung == "E1-E" or (rung == "E1-C" and seed == 42):
            ckpt_path = ckpt_dir / f"{slug}_s{seed}.pt"
            torch.save(
                {
                    "rung": rung,
                    "seed": seed,
                    "cal_cfg": cal_cfg.__dict__,
                    "model_state_dict": model.state_dict(),
                    "head_b_state_dict": head_b.state_dict(),
                    "eb_multipliers": eb_cal.multipliers_,
                    "dev_val_tau_1pct": scorecard["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"],
                },
                ckpt_path,
            )
            ckpt_path_str = str(ckpt_path)

        payload: dict[str, Any] = {
            "rung": rung,
            "seed": int(seed),
            "deployable": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_total_s": float(time.time() - t_start),
            "device": str(device),
            "n_params": n_params,
            "cal_cfg": dict(cal_cfg.__dict__),
            "train_info": train_info,
            "head_b_final": head_b_hist[-1] if head_b_hist else {},
            "gate_a_truth_invariance": gate_truth,
            "gate_a_iid_invariance": gate_iid,
            "seal_violations": len(guard.violations),
            "kinematic_resolution_dev_val": kin_res,
            "per_bar_desat_r11_sidecar": bar_desat_r11,
            "scorecard_dev_val": scorecard,
            "pred_path": str(pred_path),
            "checkpoint_path": ckpt_path_str,
        }
        out_json = out_dir / f"e1_rung_{slug}_s{seed}.json"
        _write_json(out_json, payload)

        g1 = scorecard["group1_bulk_calibration"]
        g2 = scorecard["group2_extreme_tail"]["operating_points"]
        g4 = scorecard["group4_three_way_charm_auroc"]
        g5 = scorecard["group5_physics_reconstruction"]["pv_9x9"]
        g6_f30 = scorecard["group6_dual_track_regions"].get("Front30_obs", {})
        g7 = scorecard["group7_matched_sys_nsbi"]
        print(
            f"[E1 DONE] {rung} s{seed} ({payload['elapsed_total_s']:.1f}s) | "
            f"BA4={g1['ba4_pct']:.2f}% NLL={g1['nll']:.4f} | "
            f"T@1%={g2['0.01']['tpr_pct']:.2f}% T@0.1%={g2['0.001']['tpr_pct']:.2f}% | "
            f"F30 T@1%={g6_f30.get('tau_at_1pct_fpr_pct', float('nan')):.2f}% | "
            f"Charm={g4['Tau_vs_W184_Charm_AUROC']['auroc']:.4f} | "
            f"F30 PV XY={g5['regions']['Front30_obs']['median_d_xy_mm']:.3f}mm "
            f"dZ={g5['regions']['Front30_obs']['median_signed_dz_mm']:+.2f}mm "
            f"Pulls={g5['n_pulls_in_band']}/{g5['n_pulls_evaluated']} | "
            f"|err(pT)|={kin_res['med_abs_err_pt_gev']:.2f}GeV | "
            f"Z0_4ch={g7['z0_sys_4regime_plus_cr']:.3f}",
            flush=True,
        )
        return payload


# ---------------------------------------------------------------------------
# Non-Deployable Diagnostic Probes: E1-F (Scalar), E1-G (NOMAD), E1-H (Oracle)
# ---------------------------------------------------------------------------

class _ProbeMLP(nn.Module):
    """Matched-capacity diagnostic probe head fusing frozen 3D detector latents + kinematic probe."""

    def __init__(self, det_dim: int, kin_dim: int, hidden: int = 256) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(det_dim + kin_dim),
            nn.Linear(det_dim + kin_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.10),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
        )
        self.proj_logits7 = nn.Linear(hidden, 7)
        self.proj_proc5 = nn.Linear(hidden, 5)
        self.proj_charm = nn.Linear(hidden, 1)

    def forward(self, z_det: torch.Tensor, x_kin: torch.Tensor) -> dict[str, torch.Tensor]:
        h = self.net(torch.cat([z_det, x_kin], dim=-1))
        lg7 = self.proj_logits7(h).float()
        p4 = marginal_four_from_seven_fp32(lg7)
        return {
            "logits7": lg7,
            "probs4": p4,
            "s_tau": canonical_tau_log_odds(p4),
            "proc5_logits": self.proj_proc5(h).float(),
            "charm_logit": self.proj_charm(h).float().squeeze(-1),
            "h": h,
        }


def _train_and_eval_probe(
    *,
    probe_name: str,
    z_tr: np.ndarray,
    z_sc: np.ndarray,
    z_va: np.ndarray,
    x_tr: np.ndarray,
    x_sc: np.ndarray,
    x_va: np.ndarray,
    tr_meta: Mapping[str, np.ndarray],
    sc_meta: Mapping[str, np.ndarray],
    va_meta: Mapping[str, np.ndarray],
    device: torch.device,
    seed: int = 42,
    epochs: int = 18,
    batch_size: int = 1024,
    n_boot: int = 1000,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Train one matched-capacity diagnostic probe (E1-F/G/H) and compute full 7-group scorecard."""
    _set_seed(seed)
    det_dim = int(z_tr.shape[1])
    kin_dim = int(x_tr.shape[1])
    model = _ProbeMLP(det_dim, kin_dim, hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=2e-4)

    zt = torch.as_tensor(z_tr, dtype=torch.float32, device=device)
    xt = torch.as_tensor(x_tr, dtype=torch.float32, device=device)
    y4_t = torch.as_tensor(tr_meta["label_4"], dtype=torch.long, device=device)
    y7_t = torch.as_tensor(tr_meta["label_7"], dtype=torch.long, device=device)
    bg_t = torch.as_tensor(tr_meta["bg_proc_id"], dtype=torch.long, device=device)
    pid6_t = torch.where(y4_t == 2, 0, (bg_t + 1).clamp(1, 5))
    ch_t = torch.as_tensor(tr_meta["charm_flag"], dtype=torch.float32, device=device)
    w_t = torch.as_tensor(
        compute_within_class_bal_ht_weights(tr_meta["ht_weight"], tr_meta["label_4"]),
        dtype=torch.float32,
        device=device,
    )

    n_tr = len(z_tr)
    steps_per_ep = max(1, math.ceil(n_tr / batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_ep, eta_min=1e-4)

    model.train()
    for ep in range(epochs):
        g = torch.Generator(device="cpu").manual_seed(seed + ep * 131)
        perm = torch.randperm(n_tr, generator=g).to(device)
        for st in range(0, n_tr, batch_size):
            idx = perm[st : st + batch_size]
            opt.zero_grad(set_to_none=True)
            out = model(zt[idx], xt[idx])
            wn = w_t[idx] / w_t[idx].mean().clamp_min(1e-6)
            l_ce = menon_logit_adjusted_ce(
                out["logits7"], y7_t[idx], marginal_7_to_4=True, label_4=y4_t[idx], tau_adjust=0.0, sample_weight=wn
            )
            fw = torch.sigmoid(out["s_tau"].detach()).unsqueeze(-1).expand(-1, 5) + 0.15
            l_rat, _ = symmetric_focus_process_ratio_loss(out["proc5_logits"], pid6_t[idx], sample_weight=wn, focus_weights_5=fw)
            l_ch = F.binary_cross_entropy_with_logits(out["charm_logit"], ch_t[idx], pos_weight=torch.tensor(3.0, device=device))
            loss = l_ce + 0.15 * l_rat + 0.15 * l_ch
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()

    @torch.no_grad()
    def _pred_all(z_arr: np.ndarray, x_arr: np.ndarray) -> dict[str, np.ndarray]:
        model.eval()
        p4_l, st_l, pr_l, ch_l = [], [], [], []
        for s0 in range(0, len(z_arr), 4096):
            zb = torch.as_tensor(z_arr[s0 : s0 + 4096], dtype=torch.float32, device=device)
            xb = torch.as_tensor(x_arr[s0 : s0 + 4096], dtype=torch.float32, device=device)
            o = model(zb, xb)
            p4_l.append(o["probs4"].cpu().numpy())
            st_l.append(o["s_tau"].cpu().numpy())
            pr_l.append(o["proc5_logits"].cpu().numpy())
            ch_l.append(o["charm_logit"].cpu().numpy())
        return {
            "probs4": np.concatenate(p4_l, axis=0),
            "s_tau": np.concatenate(st_l, axis=0),
            "proc5_logits": np.concatenate(pr_l, axis=0),
            "charm_logit": np.concatenate(ch_l, axis=0),
        }

    sc_p = _pred_all(z_sc, x_sc)
    va_p = _pred_all(z_va, x_va)

    # Mandatory Dev-Screen isotonic CARL calibration on 5-process log-ratios (matching E1-A..E!)
    carl_cal = fit_carl_logit_calibrator(
        sc_p["proc5_logits"].astype(np.float64),
        sc_meta["label_4"],
        has_charm_dev=sc_meta.get("charm_flag"),
        weights_dev=sc_meta.get("ht_weight"),
    )
    lr_va_cal = apply_carl_logit_calibrator(va_p["proc5_logits"].astype(np.float64), carl_cal)

    nsbi_sc = _with_model_nsbi_obs(sc_meta["nsbi_obs"], sc_p, use_tail_score=False)
    nsbi_va = _with_model_nsbi_obs(va_meta["nsbi_obs"], va_p, use_tail_score=False)

    card = evaluate_universal_scorecard(
        probs4_screen=sc_p["probs4"],
        labels_screen=sc_meta["label_4"],
        probs4_val=va_p["probs4"],
        labels_val=va_meta["label_4"],
        has_charm_val=va_meta["charm_flag"],
        regime_obs_id_val=va_meta["regime_obs_id"],
        tau_score_screen=sc_p["s_tau"],
        tau_score_val=va_p["s_tau"],
        charm_logit_val=va_p["charm_logit"],
        is_w184_val=va_meta["is_w184"],
        weights_screen=sc_meta["ht_weight"],
        weights_val=va_meta["ht_weight"],
        chunk_ids_val=va_meta["chunk_id"],
        true_nu_energy_val=va_meta["init_e_gev"],
        log_ratios_val=lr_va_cal,
        nsbi_obs_screen=nsbi_sc,
        nsbi_obs_val=nsbi_va,
        n_boot=n_boot,
        seed=2026332 + seed,
    )
    g1 = card["group1_bulk_calibration"]
    g2 = card["group2_extreme_tail"]["operating_points"]
    g4 = card["group4_three_way_charm_auroc"]
    g6_f30 = card["group6_dual_track_regions"].get("Front30_obs", {})
    g7 = card["group7_matched_sys_nsbi"]
    print(
        f"[PROBE {probe_name}] BA4={g1['ba4_pct']:.2f}% NLL={g1['nll']:.4f} | "
        f"Full T@1%={g2['0.01']['tpr_pct']:.2f}% T@0.1%={g2['0.001']['tpr_pct']:.2f}% | "
        f"F30 T@1%={g6_f30.get('tau_at_1pct_fpr_pct', float('nan')):.2f}% | "
        f"Charm={g4['Tau_vs_W184_Charm_AUROC']['auroc']:.4f} | "
        f"Z0_4ch={g7['z0_sys_4regime_plus_cr']:.3f}",
        flush=True,
    )
    return card, {"probs4_screen": sc_p["probs4"], "probs4_val": va_p["probs4"]}


def _build_detector_feature_matrix(
    shard: FastCSRShard,
    geom: Gen5GeometryP0,
    ckpt_path: Path | None,
    device: torch.device,
) -> np.ndarray:
    """Extract frozen 3D detector latents from `E1-C` checkpoint (or pure-observable fallback)."""
    if ckpt_path is not None and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cal_cfg = CalorimeterDesatConfig(**ck["cal_cfg"])
        model = Gen5Multimodal3DNet(
            cal_encoder=CalorimeterDesat3DEncoder(cal_cfg, geom),
            d_model=128,
            z_dim=256,
            dropout=0.0,
        )
        sd = {k: v for k, v in ck["model_state_dict"].items() if not k.startswith("tail_head.")}
        model.load_state_dict(sd, strict=True)
        model.to(device)
        loader = E1FastCSRDataLoader(
            shard,
            geom,
            rung=str(ck.get("rung", "E1-C")),
            batch_size=512,
            shuffle=False,
            include_truth=False,
            max_pix=4096,
            max_bars=4320,
        )
        preds = infer_e1_model(model, loader, device, use_amp=(device.type == "cuda"))
        return np.concatenate(
            [preds["z_fuse"], preds["logits7"], preds["charm_logit"][:, None], preds["o_route"]],
            axis=-1,
        ).astype(np.float32)

    # Pure-observable fallback if E1-C checkpoint not yet produced
    sf, gf = _precompute_shard_aux_features(shard, cap_2048=False, binary_pixels=False, legacy_spec_mix=False)
    return np.concatenate([sf, gf], axis=-1).astype(np.float32)


def run_diagnostic_probes_fgh(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    base_ckpt: Path | None = None,
    seed: int = 42,
    device_str: str = "cuda",
) -> dict[str, Any]:
    """Run non-deployable diagnostic probes `E1-F`, `E1-G`, `E1-H` across the noise sweep."""
    t0 = time.time()
    device = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    out_dir.mkdir(parents=True, exist_ok=True)
    if base_ckpt is None:
        cand = out_dir / "checkpoints" / "e1_c_s42.pt"
        base_ckpt = cand if cand.is_file() else None

    with Gen5SealAuditGuard() as guard:
        geom = load_geometry_p0()
        sh_tr = open_fast_csr_shard("train80k", geom=geom)
        sh_sc = open_fast_csr_shard("dev_screen", geom=geom)
        sh_va = open_fast_csr_shard("dev_val", geom=geom)

        tr_meta = _extract_shard_eval_meta(sh_tr)
        sc_meta = _extract_shard_eval_meta(sh_sc)
        va_meta = _extract_shard_eval_meta(sh_va)

        print(f"[E1-F/G/H] Extracting frozen detector features (ckpt={base_ckpt}) on {device}...", flush=True)
        z_tr = _build_detector_feature_matrix(sh_tr, geom, base_ckpt, device)
        z_sc = _build_detector_feature_matrix(sh_sc, geom, base_ckpt, device)
        z_va = _build_detector_feature_matrix(sh_va, geom, base_ckpt, device)

        # Baseline detector-only probe (zero kinematics) for exact kinematic gain denominator
        zeros_tr = np.zeros((len(z_tr), 1), dtype=np.float32)
        zeros_sc = np.zeros((len(z_sc), 1), dtype=np.float32)
        zeros_va = np.zeros((len(z_va), 1), dtype=np.float32)
        det_only_card, det_only_p = _train_and_eval_probe(
            probe_name="DetOnly_Anchor",
            z_tr=z_tr, z_sc=z_sc, z_va=z_va,
            x_tr=zeros_tr, x_sc=zeros_sc, x_va=zeros_va,
            tr_meta=tr_meta, sc_meta=sc_meta, va_meta=va_meta,
            device=device, seed=seed,
        )

        # E1-H: Exact neutrino-subtracted kinematic oracle (sigma_pt = 0.0)
        kin_tr_0 = generate_correlated_noisy_kinematics(
            true_p_vis_x_gev=tr_meta["true_p_vis_x_gev"],
            true_p_vis_y_gev=tr_meta["true_p_vis_y_gev"],
            true_p_vis_z_gev=tr_meta["true_p_vis_z_gev"],
            true_e_had_gev=tr_meta["true_e_had_gev"],
            true_e_lep_gev=tr_meta["true_e_lep_gev"],
            true_nomad_cos_philH=tr_meta["true_nomad_cos_philH"],
            label_4=tr_meta["label_4"],
            sigma_pt_gev=0.0,
            seed=seed,
        )
        kin_sc_0 = generate_correlated_noisy_kinematics(
            true_p_vis_x_gev=sc_meta["true_p_vis_x_gev"],
            true_p_vis_y_gev=sc_meta["true_p_vis_y_gev"],
            true_p_vis_z_gev=sc_meta["true_p_vis_z_gev"],
            true_e_had_gev=sc_meta["true_e_had_gev"],
            true_e_lep_gev=sc_meta["true_e_lep_gev"],
            true_nomad_cos_philH=sc_meta["true_nomad_cos_philH"],
            label_4=sc_meta["label_4"],
            sigma_pt_gev=0.0,
            seed=seed + 10,
        )
        kin_va_0 = generate_correlated_noisy_kinematics(
            true_p_vis_x_gev=va_meta["true_p_vis_x_gev"],
            true_p_vis_y_gev=va_meta["true_p_vis_y_gev"],
            true_p_vis_z_gev=va_meta["true_p_vis_z_gev"],
            true_e_had_gev=va_meta["true_e_had_gev"],
            true_e_lep_gev=va_meta["true_e_lep_gev"],
            true_nomad_cos_philH=va_meta["true_nomad_cos_philH"],
            label_4=va_meta["label_4"],
            sigma_pt_gev=0.0,
            seed=seed + 20,
        )
        e1h_card, e1h_p = _train_and_eval_probe(
            probe_name="E1-H_Oracle",
            z_tr=z_tr, z_sc=z_sc, z_va=z_va,
            x_tr=kin_tr_0["feat_oracle"], x_sc=kin_sc_0["feat_oracle"], x_va=kin_va_0["feat_oracle"],
            tr_meta=tr_meta, sc_meta=sc_meta, va_meta=va_meta,
            device=device, seed=seed,
        )

        # E1-F (scalar only) & E1-G (covariance-whitened NOMAD angles) sweep
        e1f_sweep: dict[str, Any] = {}
        e1g_sweep: dict[str, Any] = {}
        paired_3p5: dict[str, Any] = {}

        for sig in NOISE_SIGMA_GRID_GEV:
            skey = f"sigma_{sig:g}_GeV"
            ktr = generate_correlated_noisy_kinematics(
                true_p_vis_x_gev=tr_meta["true_p_vis_x_gev"],
                true_p_vis_y_gev=tr_meta["true_p_vis_y_gev"],
                true_p_vis_z_gev=tr_meta["true_p_vis_z_gev"],
                true_e_had_gev=tr_meta["true_e_had_gev"],
                true_e_lep_gev=tr_meta["true_e_lep_gev"],
                true_nomad_cos_philH=tr_meta["true_nomad_cos_philH"],
                label_4=tr_meta["label_4"],
                sigma_pt_gev=sig,
                seed=seed + int(sig * 100),
            )
            ksc = generate_correlated_noisy_kinematics(
                true_p_vis_x_gev=sc_meta["true_p_vis_x_gev"],
                true_p_vis_y_gev=sc_meta["true_p_vis_y_gev"],
                true_p_vis_z_gev=sc_meta["true_p_vis_z_gev"],
                true_e_had_gev=sc_meta["true_e_had_gev"],
                true_e_lep_gev=sc_meta["true_e_lep_gev"],
                true_nomad_cos_philH=sc_meta["true_nomad_cos_philH"],
                label_4=sc_meta["label_4"],
                sigma_pt_gev=sig,
                seed=seed + int(sig * 100) + 10,
            )
            kva = generate_correlated_noisy_kinematics(
                true_p_vis_x_gev=va_meta["true_p_vis_x_gev"],
                true_p_vis_y_gev=va_meta["true_p_vis_y_gev"],
                true_p_vis_z_gev=va_meta["true_p_vis_z_gev"],
                true_e_had_gev=va_meta["true_e_had_gev"],
                true_e_lep_gev=va_meta["true_e_lep_gev"],
                true_nomad_cos_philH=va_meta["true_nomad_cos_philH"],
                label_4=va_meta["label_4"],
                sigma_pt_gev=sig,
                seed=seed + int(sig * 100) + 20,
            )
            emp_err = float(kva["empirical_med_abs_err_pt_gev"][0])

            cf, pf = _train_and_eval_probe(
                probe_name=f"E1-F_{skey}",
                z_tr=z_tr, z_sc=z_sc, z_va=z_va,
                x_tr=ktr["feat_scalar"], x_sc=ksc["feat_scalar"], x_va=kva["feat_scalar"],
                tr_meta=tr_meta, sc_meta=sc_meta, va_meta=va_meta,
                device=device, seed=seed,
            )
            cg, pg = _train_and_eval_probe(
                probe_name=f"E1-G_{skey}",
                z_tr=z_tr, z_sc=z_sc, z_va=z_va,
                x_tr=ktr["feat_nomad"], x_sc=ksc["feat_nomad"], x_va=kva["feat_nomad"],
                tr_meta=tr_meta, sc_meta=sc_meta, va_meta=va_meta,
                device=device, seed=seed,
            )
            e1f_sweep[skey] = {
                "sigma_pt_gev": float(sig),
                "empirical_med_abs_err_pt_gev": emp_err,
                "scorecard_dev_val": cf,
            }
            e1g_sweep[skey] = {
                "sigma_pt_gev": float(sig),
                "empirical_med_abs_err_pt_gev": emp_err,
                "scorecard_dev_val": cg,
            }

            if abs(sig - 3.5) < 1e-6:
                paired_3p5 = compare_models_paired(
                    probs4_screen_a=pf["probs4_screen"],
                    probs4_val_a=pf["probs4_val"],
                    probs4_screen_b=pg["probs4_screen"],
                    probs4_val_b=pg["probs4_val"],
                    labels_screen=sc_meta["label_4"],
                    labels_val=va_meta["label_4"],
                    has_charm_val=va_meta["charm_flag"],
                    is_w184_val=va_meta["is_w184"],
                    chunk_ids_val=va_meta["chunk_id"],
                    weights_screen=sc_meta["ht_weight"],
                    weights_val=va_meta["ht_weight"],
                    n_boot=1000,
                    seed=2026332,
                )

        # Quantify exact E1-G - E1-F at sigma_pT = 3.5 GeV + fraction of achievable oracle gain
        t1_det = det_only_card["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]
        t1_f35 = e1f_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]
        t1_g35 = e1g_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]
        t1_ora = e1h_card["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]
        delta_g_minus_f_3p5 = float(t1_g35 - t1_f35)
        headroom_total = max(float(t1_ora - t1_det), 1e-6)
        nomad_gain_over_det_3p5 = float(t1_g35 - t1_det)
        scalar_gain_over_det_3p5 = float(t1_f35 - t1_det)
        nomad_frac_of_oracle = float(nomad_gain_over_det_3p5 / headroom_total)

        ba4_f35 = e1f_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group1_bulk_calibration"]["ba4_pct"]
        ba4_g35 = e1g_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group1_bulk_calibration"]["ba4_pct"]
        z0_f35 = e1f_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"]
        z0_g35 = e1g_sweep["sigma_3.5_GeV"]["scorecard_dev_val"]["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"]

        probes_out = {
            "non_deployable_diagnostic": True,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_s": float(time.time() - t0),
            "base_detector_ckpt": str(base_ckpt) if base_ckpt is not None else None,
            "detector_dim": int(z_tr.shape[1]),
            "noise_model": {
                "sigma_pt_grid_gev": list(NOISE_SIGMA_GRID_GEV),
                "neutral_hadron_tail_frac": 0.12,
                "had_scale_sigma": 0.10,
                "charm_neutrino_subtracted": True,
            },
            "seal_violations": len(guard.violations),
            "detector_only_anchor": det_only_card,
            "E1-F": e1f_sweep,
            "E1-G": e1g_sweep,
            "E1-H": {
                "deployable": False,
                "description": "Exact semileptonic-charm-neutrino-subtracted kinematic oracle ceiling",
                "scorecard_dev_val": e1h_card,
            },
            "summary_at_sigma_3p5_GeV": {
                "det_only_tau_1pct_pct": float(t1_det),
                "E1-F_scalar_tau_1pct_pct": float(t1_f35),
                "E1-G_nomad_tau_1pct_pct": float(t1_g35),
                "E1-H_oracle_tau_1pct_pct": float(t1_ora),
                "E1-G_minus_E1-F_tau_1pct_pp": delta_g_minus_f_3p5,
                "E1-G_minus_E1-F_ba4_pp": float(ba4_g35 - ba4_f35),
                "E1-G_minus_E1-F_z0_sys": float(z0_g35 - z0_f35),
                "E1-G_minus_det_tau_1pct_pp": nomad_gain_over_det_3p5,
                "E1-F_minus_det_tau_1pct_pp": scalar_gain_over_det_3p5,
                "nomad_fraction_of_oracle_gain": nomad_frac_of_oracle,
                "paired_test_E1-G_vs_E1-F_3p5GeV": paired_3p5,
            },
        }
        _write_json(out_dir / "e1_probes_fgh.json", probes_out)
        print(
            f"[E1-F/G/H DONE] at sigma_pT=3.5 GeV: E1-F={t1_f35:.2f}% -> E1-G={t1_g35:.2f}% "
            f"(delta={delta_g_minus_f_3p5:+.2f} pp, oracle={t1_ora:.2f}%)",
            flush=True,
        )
        return probes_out


# ---------------------------------------------------------------------------
# Consolidation & Go/Kill Verdicts (`--mode merge`)
# ---------------------------------------------------------------------------

def merge_e1_ladder_results(
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    seeds: Sequence[int] = (42, 43),
) -> dict[str, Any]:
    """Consolidate all E1-A..E (2-seed) runs + E1-F/G/H probes + paired tests into `e1_ladder_results.json`."""
    with Gen5SealAuditGuard() as guard:
        sh_sc = open_fast_csr_shard("dev_screen")
        sh_va = open_fast_csr_shard("dev_val")
        sc_meta = _extract_shard_eval_meta(sh_sc)
        va_meta = _extract_shard_eval_meta(sh_va)

        rungs_summary: dict[str, Any] = {}
        per_seed_records: dict[str, dict[str, Any]] = {}

        for rung in DEPLOYABLE_RUNGS:
            slug = _rung_slug(rung)
            seed_recs: list[dict[str, Any]] = []
            for sd in seeds:
                p = out_dir / f"e1_rung_{slug}_s{sd}.json"
                if p.is_file():
                    rec = json.loads(p.read_text())
                    seed_recs.append(rec)
                    per_seed_records[f"{rung}_s{sd}"] = rec
            if not seed_recs:
                continue

            def _agg(getter) -> dict[str, float]:
                vals = [float(getter(r)) for r in seed_recs if np.isfinite(getter(r))]
                if not vals:
                    return {"mean": float("nan"), "std": float("nan"), "min": float("nan"), "max": float("nan")}
                return {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                }

            rungs_summary[rung] = {
                "n_seeds": len(seed_recs),
                "seeds": [int(r["seed"]) for r in seed_recs],
                "ba4_pct": _agg(lambda r: r["scorecard_dev_val"]["group1_bulk_calibration"]["ba4_pct"]),
                "nll": _agg(lambda r: r["scorecard_dev_val"]["group1_bulk_calibration"]["nll"]),
                "tau_at_1pct_fpr_pct": _agg(lambda r: r["scorecard_dev_val"]["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]),
                "tau_at_0p1pct_fpr_pct": _agg(lambda r: r["scorecard_dev_val"]["group2_extreme_tail"]["operating_points"]["0.001"]["tpr_pct"]),
                "tong_np_1pct_tpr_pct": _agg(lambda r: r["scorecard_dev_val"]["group2_extreme_tail"]["tong_np_delta005"]["0.01"]["val_tpr_pct"]),
                "tong_np_0p1pct_tpr_pct": _agg(lambda r: r["scorecard_dev_val"]["group2_extreme_tail"]["tong_np_delta005"]["0.001"]["val_tpr_pct"]),
                "front30_tau_at_1pct_pct": _agg(lambda r: r["scorecard_dev_val"]["group6_dual_track_regions"]["Front30_obs"]["tau_at_1pct_fpr_pct"]),
                "front30_tau_vs_w184_charm_auroc": _agg(lambda r: r["scorecard_dev_val"]["group6_dual_track_regions"]["Front30_obs"]["Tau_vs_W184_Charm_AUROC"]),
                "global_tau_vs_w184_charm_auroc": _agg(lambda r: r["scorecard_dev_val"]["group4_three_way_charm_auroc"]["Tau_vs_W184_Charm_AUROC"]["auroc"]),
                "charm_head_auroc": _agg(lambda r: r["scorecard_dev_val"]["group4_three_way_charm_auroc"]["Charm_Head_AUROC"]["auroc"]),
                "front30_pv_dxy_mm": _agg(lambda r: r["scorecard_dev_val"]["group5_physics_reconstruction"]["pv_9x9"]["regions"]["Front30_obs"]["median_d_xy_mm"]),
                "front30_pv_signed_dz_mm": _agg(lambda r: r["scorecard_dev_val"]["group5_physics_reconstruction"]["pv_9x9"]["regions"]["Front30_obs"]["median_signed_dz_mm"]),
                "pv_pulls_in_band": [
                    int(r["scorecard_dev_val"]["group5_physics_reconstruction"]["pv_9x9"]["n_pulls_in_band"])
                    for r in seed_recs
                ],
                "med_abs_err_pt_gev": _agg(lambda r: r["kinematic_resolution_dev_val"]["med_abs_err_pt_gev"]),
                "med_abs_err_pt_phys_gev": _agg(lambda r: r["kinematic_resolution_dev_val"]["med_abs_err_pt_phys_gev"]),
                "med_abs_err_evis_gev": _agg(lambda r: r["kinematic_resolution_dev_val"]["med_abs_err_evis_gev"]),
                "med_rel_err_evis": _agg(lambda r: r["kinematic_resolution_dev_val"]["med_rel_err_evis"]),
                "med_rel_err_pz": _agg(lambda r: r["kinematic_resolution_dev_val"]["med_rel_err_pz"]),
                "z0_sys_4regime_plus_cr": _agg(lambda r: r["scorecard_dev_val"]["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"]),
                "z0_sys_1ch_global": _agg(lambda r: r["scorecard_dev_val"]["group7_matched_sys_nsbi"]["z0_sys_1ch_global"]),
                "per_bar_desat_r11": seed_recs[0].get("per_bar_desat_r11_sidecar", {}),
                "kinematic_resolution_s42": seed_recs[0].get("kinematic_resolution_dev_val", {}),
                "scorecard_s42": seed_recs[0].get("scorecard_dev_val", {}),
            }

        # Paired statistical tests across adjacent transitions + E1-C -> E1-E (BOTH Head A s_tau & Head B s_np!)
        paired_comparisons: dict[str, Any] = {}
        pairs = [("E1-A", "E1-B"), ("E1-B", "E1-C"), ("E1-C", "E1-D"), ("E1-D", "E1-E"), ("E1-C", "E1-E"), ("E1-A", "E1-E")]
        y_sc = sc_meta["label_4"]
        y_va = va_meta["label_4"]
        hc_va = va_meta["charm_flag"].astype(bool)
        w74_va = va_meta["is_w184"].astype(bool)
        reg_va = va_meta["regime_obs_id"]
        w_sc_bg = sc_meta["ht_weight"][y_sc != 2]
        bg_sc = y_sc != 2
        sig_va = y_va == 2
        m_ch_glob = sig_va | ((~sig_va) & hc_va & w74_va)
        m_f30 = reg_va == 0
        m_ch_f30 = m_f30 & m_ch_glob

        for ra, rb in pairs:
            pa = out_dir / f"e1_preds_{_rung_slug(ra)}_s42.npz"
            pb = out_dir / f"e1_preds_{_rung_slug(rb)}_s42.npz"
            if pa.is_file() and pb.is_file():
                da = np.load(pa)
                db = np.load(pb)
                comp_a = compare_models_paired(
                    probs4_screen_a=da["probs4_screen"],
                    probs4_val_a=da["probs4_val"],
                    probs4_screen_b=db["probs4_screen"],
                    probs4_val_b=db["probs4_val"],
                    labels_screen=y_sc,
                    labels_val=y_va,
                    has_charm_val=hc_va,
                    is_w184_val=w74_va,
                    chunk_ids_val=va_meta["chunk_id"],
                    weights_screen=sc_meta["ht_weight"],
                    weights_val=va_meta["ht_weight"],
                    n_boot=2000,
                    seed=2026332,
                )
                # Direct paired tests on Head B s_np (matching reported s_np TPRs & Go/Kill gates!)
                sa_sc = da["s_np_screen"].astype(np.float64)
                sb_sc = db["s_np_screen"].astype(np.float64)
                sa_va = da["s_np_val"].astype(np.float64)
                sb_va = db["s_np_val"].astype(np.float64)
                mcn_np: dict[str, Any] = {}
                for af in (0.01, 0.001):
                    ta = weighted_upper_tail_threshold(sa_sc[bg_sc], af, weights_bg=w_sc_bg)
                    tb = weighted_upper_tail_threshold(sb_sc[bg_sc], af, weights_bg=w_sc_bg)
                    mcn_np[f"fpr_{af:g}"] = paired_mcnemar_exact(sa_va[sig_va] > ta, sb_va[sig_va] > tb)
                comp_a["head_b_s_np_paired"] = {
                    "paired_mcnemar_tpr": mcn_np,
                    "paired_delong_global_auroc": paired_delong_test(sa_va, sb_va, sig_va.astype(np.int64)),
                    "paired_delong_tau_vs_w184_charm": paired_delong_test(
                        sa_va[m_ch_glob], sb_va[m_ch_glob], sig_va[m_ch_glob].astype(np.int64)
                    ),
                    "paired_delong_front30_tau_vs_w184_charm": (
                        paired_delong_test(sa_va[m_ch_f30], sb_va[m_ch_f30], sig_va[m_ch_f30].astype(np.int64))
                        if int(np.sum(m_ch_f30 & sig_va)) >= 5 and int(np.sum(m_ch_f30 & (~sig_va))) >= 5
                        else {}
                    ),
                }
                paired_comparisons[f"{rb}_vs_{ra}"] = comp_a

        # Explicit E1-D DAMPE f_desat Go/Kill Verdict (>= 10% |err(p_T)| drop OR >= +0.3 pp Tau@1% FPR)
        f_desat_verdict: dict[str, Any] = {"evaluated": False}
        if "E1-C" in rungs_summary and "E1-D" in rungs_summary:
            pt_c = rungs_summary["E1-C"]["med_abs_err_pt_phys_gev"]["mean"]
            pt_d = rungs_summary["E1-D"]["med_abs_err_pt_phys_gev"]["mean"]
            evis_c = rungs_summary["E1-C"]["med_abs_err_evis_gev"]["mean"]
            evis_d = rungs_summary["E1-D"]["med_abs_err_evis_gev"]["mean"]
            t1_c = rungs_summary["E1-C"]["tau_at_1pct_fpr_pct"]["mean"]
            t1_d = rungs_summary["E1-D"]["tau_at_1pct_fpr_pct"]["mean"]

            pt_drop_pct = float((pt_c - pt_d) / max(pt_c, 1e-6) * 100.0)
            evis_drop_pct = float((evis_c - evis_d) / max(evis_c, 1e-6) * 100.0)
            delta_t1_pp = float(t1_d - t1_c)
            passes_pt_gate = bool(pt_drop_pct >= 10.0)
            passes_t1_gate = bool(delta_t1_pp >= 0.30)
            keep_f_desat = bool(passes_pt_gate or passes_t1_gate)
            f_desat_verdict = {
                "evaluated": True,
                "verdict": "GO (KEEP f_desat)" if keep_f_desat else "KILL (replace with analytical Tobit + flank summary)",
                "keep_f_desat": keep_f_desat,
                "E1-C_med_abs_err_pt_gev": float(pt_c),
                "E1-D_med_abs_err_pt_gev": float(pt_d),
                "pt_err_drop_pct": pt_drop_pct,
                "passes_10pct_pt_gate": passes_pt_gate,
                "E1-C_med_abs_err_evis_gev": float(evis_c),
                "E1-D_med_abs_err_evis_gev": float(evis_d),
                "evis_err_drop_pct": evis_drop_pct,
                "E1-C_tau_1pct_pct": float(t1_c),
                "E1-D_tau_1pct_pct": float(t1_d),
                "delta_tau_1pct_pp": delta_t1_pp,
                "passes_0p3pp_tau1_gate": passes_t1_gate,
                "per_bar_r11_rmse_drop_pct": rungs_summary["E1-D"].get("per_bar_desat_r11", {}).get("rmse_drop_pct"),
            }

        probes_path = out_dir / "e1_probes_fgh.json"
        probes = json.loads(probes_path.read_text()) if probes_path.is_file() else {}

        # Select best E1-E checkpoint by Dev-Val Tau@1% FPR
        best_e1e_ckpt = None
        best_e1e_t1 = -1.0
        for sd in seeds:
            key = f"E1-E_s{sd}"
            if key in per_seed_records:
                t1 = float(per_seed_records[key]["scorecard_dev_val"]["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"])
                if t1 > best_e1e_t1:
                    best_e1e_t1 = t1
                    best_e1e_ckpt = per_seed_records[key].get("checkpoint_path")

        consolidated = {
            "stage": 332,
            "phase": "phase1_e1_calorimeter_kinematics_ladder",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seal_violations": len(guard.violations),
            "deployable_rungs_summary": rungs_summary,
            "paired_statistical_tests": paired_comparisons,
            "f_desat_go_kill_verdict": f_desat_verdict,
            "diagnostic_probes_fgh": probes,
            "best_e1_e_checkpoint": best_e1e_ckpt,
            "per_seed_details": {
                k: {
                    "rung": v["rung"],
                    "seed": v["seed"],
                    "elapsed_total_s": v["elapsed_total_s"],
                    "n_params": v["n_params"],
                    "gate_a_truth_invariance": v["gate_a_truth_invariance"],
                    "gate_a_iid_invariance": v["gate_a_iid_invariance"],
                    "kinematic_resolution_dev_val": v["kinematic_resolution_dev_val"],
                    "per_bar_desat_r11_sidecar": v["per_bar_desat_r11_sidecar"],
                    "checkpoint_path": v["checkpoint_path"],
                }
                for k, v in per_seed_records.items()
            },
        }
        out_path = out_dir / "e1_ladder_results.json"
        _write_json(out_path, consolidated)
        print(f"[E1 MERGE DONE] Wrote {out_path} | f_desat verdict: {f_desat_verdict.get('verdict')}", flush=True)
        return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description="Gen5 Stage 332 Phase 1 E1-A..H Ladder Runner")
    parser.add_argument(
        "--mode",
        choices=("single_rung", "probes", "merge", "all_deployable"),
        required=True,
    )
    parser.add_argument("--rung", type=str, default="E1-E", help="Deployable rung E1-A..E for single_rung mode")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1.4e-3)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--base-ckpt", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "single_rung":
        run_single_deployable_rung(
            args.rung,
            args.seed,
            out_dir=args.out_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            eval_batch_size=args.eval_batch_size,
            lr=args.lr,
            n_boot=args.n_boot,
            device_str=args.device,
        )
    elif args.mode == "all_deployable":
        for rung in DEPLOYABLE_RUNGS:
            for sd in args.seeds:
                run_single_deployable_rung(
                    rung,
                    sd,
                    out_dir=args.out_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    eval_batch_size=args.eval_batch_size,
                    lr=args.lr,
                    n_boot=args.n_boot,
                    device_str=args.device,
                )
    elif args.mode == "probes":
        run_diagnostic_probes_fgh(
            out_dir=args.out_dir,
            base_ckpt=args.base_ckpt,
            seed=args.seed,
            device_str=args.device,
        )
    elif args.mode == "merge":
        merge_e1_ladder_results(out_dir=args.out_dir, seeds=args.seeds)


if __name__ == "__main__":
    main()
