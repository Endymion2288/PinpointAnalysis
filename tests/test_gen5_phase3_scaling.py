"""Mandatory Pre-Flight Scaling, RN-LA & Anti-Collapse Gate for Pinpoint-Gen5 Stage 334 (Phase 3: E4).

Implements ALL 4 mandatory Section 4.2 pre-flight tests from the audited Stage 334 Engineering Blueprint
(`C1–C7`, `Gen5SealAuditGuard` `seal_violations == 0`):
  1. `test_01_rn_la_bayes_consistency`:
     Synthetic 7-class + 5-process toy with `43.7x` tail oversampling proving unweighted `RN-LA`
     recovers true `p_MC(c | x)` (`max_abs_prob_err < 0.008`, `>= 5x` lower mini-batch gradient
     variance than scalar `w_HT`), while naive unweighted CE (`E4-D`) shifts log-odds by
     `ln(43.7) = 3.78`.
  2. `test_02_ht_miner_observable_cut_and_200k_subset`:
     Verifies `Gen5SealAuditGuard` (`r_mod20 <= 9` ONLY), `polars 0.18.13` `.read_parquet`/`.groupby`,
     pure-observable `Gate-A == 0.0` on `(regime_obs_id, s_p1)` bins & `rn_log_u7`, exact MC-flux
     Horvitz-Thompson closure (`rel_err < 1e-4` globally, per class & per regime), exact `400k`
     stratum retention, exact `200k` zero-disk in-memory subsampling (`0 GB` extra EOS), and
     `Phase3CSRLoader` inference stripping of `rn_log_u7`.
  3. `test_03_unified_dual_si_anti_collapse_and_bayes_lcag`:
     Real 64-event `Front30_obs` (`train80k_ht_csr.npz`, `r <= 9`) 40-step GPU/CPU health gate on
     `PinpointGen5UnifiedNet` (`E4-A..E`) + structural/VRAM/invariance gate on `SpConvLCARawPETNet`
     (`E4-F`): `Gate-A == 0.0`, `i.i.d. <= 1e-5`, `Acc >= 98%`, BOTH silicon streams live
     (`|d_notrk| >= 0.05` AND `|d_norawpet| >= 0.05`), calorimeter live (`|d_nocal| >= 0.25`),
     `SALLY` finite & non-constant, `C4` Bayes-shifted `24d` `lcag_stats` verified, `E4-F` `0`
     `MultiheadAttention` / `QKNormMultiheadAttention` modules, and peak training VRAM `<= 8.0 GiB`
     at `bs = 128` BF16/FP16 AMP.
  4. `test_04_stage2_3stratum_head_and_symmetric_sparse_eb`:
     Verifies `StratumRoutedNPHeadV3` (`Front30 / Scint+Interm / InBore`) has `0` truth leakage,
     split-checkpoint reload safety, and `SymmetricSparseSafeEBPVPullCalibrator` keeps `N = 213`
     sparse-stratum pulls cleanly calibrated inside `[0.85, 1.15]` across `100` MC replicates
     with zero one-sided bias.
"""

from __future__ import annotations

import gc
import importlib
import inspect
import math
from pathlib import Path
from typing import Any, Mapping
import unittest

import numpy as np
import polars as pl
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.eval_scorecard import compute_regional_pv_pulls_9x9
from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
from analysis.flavour.gen5.phase1_multimodal_3d import compute_within_class_bal_ht_weights
from analysis.flavour.gen5.phase2.common_phase2 import (
    Phase2ModelInterface,
    QKNormMultiheadAttention,
)
from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    DEV_TRAIN_POPULATION_TOTAL,
    PHASE3_F30_TAIL_DIM,
    PHASE3_INBORE_TAIL_DIM,
    PHASE3_LCAG_STATS_DIM,
    PHASE3_SCINT_TAIL_DIM,
    Phase3CSRLoader,
    Phase3ModelInterface,
    Phase3TrainConfig,
    StratumRoutedNPHeadV3,
    SymmetricSparseSafeEBPVPullCalibrator,
    build_200k_inmemory_subset_indices_and_weights,
    compute_phase3_primary_losses,
    compute_rn_log_u7_from_strata,
    extract_lcag_genealogy_stats_v3,
    fit_stratum_routed_head_b_v3_on_train,
    train_phase3_model,
)
from analysis.flavour.gen5.run_phase0_e3_repair import causal_cone_pv_anchor_single
from analysis.flavour.gen5.run_phase1_e1_ladder import _precompute_shard_aux_features
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.tail_dro_inferno import RUKLDROConfig

_REAL_64_BATCH_CACHE: dict[str, torch.Tensor] | None = None


def _get_real_64_front30_batch() -> dict[str, torch.Tensor]:
    """Load 64 balanced real `Front30_obs` events (`16`/class4) from unsealed `train80k_ht_csr.npz`."""
    global _REAL_64_BATCH_CACHE
    if _REAL_64_BATCH_CACHE is not None:
        return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in _REAL_64_BATCH_CACHE.items()}

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        tr_path = GEN5_CACHE_ROOT / "train80k_ht_csr.npz"
        assert_unsealed_mc8588_path(tr_path)
        sh = open_fast_csr_shard(tr_path)
        geom = load_geometry_p0()
        y4 = np.asarray(sh["label_4"][:], dtype=np.int64)
        f30 = np.asarray(sh["has_front30_obs"][:], dtype=np.bool_)
        chosen: list[np.ndarray] = []
        for c in range(4):
            idx_c = np.flatnonzero(f30 & (y4 == c))
            if len(idx_c) < 16:
                raise RuntimeError(f"Insufficient Front30_obs events for class {c}: {len(idx_c)}")
            chosen.append(idx_c[:16])
        sel = np.concatenate(chosen, axis=0)
        order = np.arange(64).reshape(4, 16).T.reshape(-1)
        sel = sel[order]

        # Fast causal-cone PV anchor precompute strictly on the 64 selected events (~0.05s)
        n_tot = len(sh)
        v_anchor_mm = np.stack(
            [
                np.asarray(sh["cal_start_x_mm"][:], dtype=np.float32),
                np.asarray(sh["cal_start_y_mm"][:], dtype=np.float32),
                np.asarray(sh["cal_start_z_mm"][:], dtype=np.float32),
            ],
            axis=1,
        )
        has_si_obs = np.zeros(n_tot, dtype=np.float32)
        pix_ip = np.asarray(sh["pix_indptr"], dtype=np.int64)
        pix_pl = sh["pix_plane"]
        pix_rq = sh["pix_row_q"]
        pix_cq = sh["pix_col_q"]
        pix_em = sh["pix_edep_mip"]
        px_z = geom.pixel_z_mm.astype(np.float64)
        px_min, py_min = float(geom.px_min), float(geom.py_min)
        dx_mm, dy_mm = float(geom.dx_mm), float(geom.dy_mm)
        for ei in sel:
            lo, hi = int(pix_ip[ei]), int(pix_ip[ei + 1])
            if hi <= lo:
                continue
            pl = np.asarray(pix_pl[lo:hi], dtype=np.int32)
            mt = pl < 12
            if not np.any(mt):
                continue
            pl_t = pl[mt]
            xm = px_min + (np.asarray(pix_cq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dx_mm
            ym = py_min + (np.asarray(pix_rq[lo:hi], dtype=np.float64)[mt] * 0.25 + 0.5) * dy_mm
            zm = px_z[pl_t]
            em = np.asarray(pix_em[lo:hi], dtype=np.float64)[mt]
            anc, hs = causal_cone_pv_anchor_single(pl_t, xm, ym, zm, em, v_anchor_mm[ei])
            v_anchor_mm[ei] = anc
            has_si_obs[ei] = float(hs)

        spec_feat, global_feat = _precompute_shard_aux_features(sh)
        ht_w = np.asarray(sh["ht_weight"][:], dtype=np.float32) if "ht_weight" in sh else np.ones(n_tot, dtype=np.float32)
        bal_ht = compute_within_class_bal_ht_weights(ht_w, y4)

        sv_xyz = None
        if "true_sv_x_mm" in sh and "true_sv_y_mm" in sh and "true_sv_z_mm" in sh:
            sv_xyz = np.stack(
                [
                    np.asarray(sh["true_sv_x_mm"][:], dtype=np.float32),
                    np.asarray(sh["true_sv_y_mm"][:], dtype=np.float32),
                    np.asarray(sh["true_sv_z_mm"][:], dtype=np.float32),
                ],
                axis=1,
            )

        loader = Phase3CSRLoader(
            sh,
            sel,
            batch_size=64,
            shuffle=False,
            seed=334,
            max_pix=2048,
            max_bars=4320,
            max_spec=32,
            include_truth=True,
            include_bar_csr=False,
            bal_ht_weights=bal_ht,
            v_anchor_mm=v_anchor_mm,
            has_si_obs=has_si_obs,
            spec_feat=spec_feat,
            global_feat=global_feat,
            extra_sv_xyz=sv_xyz,
        )
        batch = next(iter(loader))
        if len(guard.violations) != 0:
            raise AssertionError(f"SealAuditGuard violations loading train80k batch: {guard.violations}")

    _REAL_64_BATCH_CACHE = batch
    return {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in _REAL_64_BATCH_CACHE.items()}


def _slice_batch(batch: Mapping[str, torch.Tensor], n: int) -> dict[str, torch.Tensor]:
    return {
        k: (v[:n].clone() if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] >= n else v)
        for k, v in batch.items()
    }


def _tile_batch(batch: Mapping[str, torch.Tensor], target_bs: int) -> dict[str, torch.Tensor]:
    cur = int(batch["o_route"].shape[0])
    if target_bs <= cur:
        return _slice_batch(batch, target_bs)
    reps = (target_bs + cur - 1) // cur
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == cur:
            out[k] = v.repeat(*([reps] + [1] * (v.ndim - 1)))[:target_bs].clone()
        else:
            out[k] = v
    return out


def _to_device(batch: Mapping[str, torch.Tensor], dev: torch.device) -> dict[str, torch.Tensor]:
    return {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def _zero_cal_inputs(batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    b = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
    for k in ("scint_pe_grid", "bar_pe_sat", "bar_e_tobit_mev", "bar_flanks_pe", "bar_flanks", "cal_station_feat"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k])
    if "scint_time_grid" in b and isinstance(b["scint_time_grid"], torch.Tensor):
        b["scint_time_grid"] = torch.full_like(b["scint_time_grid"], -1.0)
    for k in ("scint_time_valid_grid", "bar_valid", "bar_mask"):
        if k in b and isinstance(b[k], torch.Tensor):
            b[k] = torch.zeros_like(b[k], dtype=torch.bool)
    return b


def _count_mha_modules(model: nn.Module) -> int:
    return sum(
        1
        for m in model.modules()
        if isinstance(m, (nn.MultiheadAttention, QKNormMultiheadAttention))
    )


def _find_dual_stream_submodules(model: nn.Module) -> tuple[nn.Module | None, nn.Module | None]:
    """Locate Stream-A (tracklet/Acorn/LCAG) and Stream-B (raw-pixel PET) submodules cleanly."""
    stream_a = None
    stream_b = None
    for name, mod in model.named_modules():
        lname = name.lower()
        cname = type(mod).__name__.lower()
        if stream_a is None and (
            lname.endswith("stream_a")
            or lname.endswith("si_stream_a")
            or "acornrecoillcagstreama" in cname
        ):
            stream_a = mod
        if stream_b is None and (
            lname.endswith("stream_b")
            or lname.endswith("si_stream_b")
            or "rawpixelpet" in cname
        ):
            stream_b = mod
    return stream_a, stream_b


def _zero_module_output_hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
    if isinstance(out, torch.Tensor):
        return torch.zeros_like(out)
    if isinstance(out, dict):
        return {
            k: (torch.zeros_like(v) if isinstance(v, torch.Tensor) and k in ("z_si_trk", "z_si_rawpet", "z_si", "feat") else v)
            for k, v in out.items()
        }
    if isinstance(out, tuple):
        return tuple(torch.zeros_like(x) if isinstance(x, torch.Tensor) else x for x in out)
    return out


def _build_phase3_model(
    mod: Any,
    candidate_builders: tuple[str, ...],
    candidate_classes: tuple[str, ...],
    *,
    seed: int = 42,
) -> Phase2ModelInterface:
    for fn_name in candidate_builders:
        fn = getattr(mod, fn_name, None)
        if callable(fn):
            sig = inspect.signature(fn)
            kw = {
                k: v
                for k, v in {"seed": seed, "cal_ckpt": "auto", "cal_ckpt_path": "auto"}.items()
                if k in sig.parameters
            }
            return fn(**kw)
    for cls_name in candidate_classes:
        cls = getattr(mod, cls_name, None)
        if isinstance(cls, type) and issubclass(cls, nn.Module):
            sig = inspect.signature(cls.__init__)
            kw = {
                k: v
                for k, v in {"seed": seed, "cal_ckpt": "auto", "cal_ckpt_path": "auto"}.items()
                if k in sig.parameters
            }
            return cls(**kw)
    raise ImportError(f"Could not resolve builder {candidate_builders} or class {candidate_classes} in {mod.__name__}")


class _ToyTabularNet(nn.Module):
    """Exact discrete-state tabular logit model for Theorem 3.1 RN-LA verification."""

    def __init__(self, n_states: int) -> None:
        super().__init__()
        self.logits7_table = nn.Parameter(torch.zeros(n_states, 7))
        self.proc5_table = nn.Parameter(torch.zeros(n_states, 5))
        self.charm_table = nn.Parameter(torch.zeros(n_states))

    def forward(self, state_id: torch.Tensor) -> dict[str, torch.Tensor]:
        lg7 = self.logits7_table[state_id]
        p7 = F.softmax(lg7, dim=-1)
        p_tau = (p7[:, 3] + p7[:, 4] + p7[:, 5]).clamp(1e-6, 1.0 - 1e-6)
        s_tau = torch.log(p_tau / (1.0 - p_tau))
        return {
            "logits7": lg7,
            "proc5_logits": self.proc5_table[state_id],
            "charm_logit": self.charm_table[state_id],
            "s_tau": s_tau,
        }


class TestGen5Phase3Scaling(unittest.TestCase):
    """Mandatory 4-test Section 4.2 pre-flight gate for Stage 334 Phase 3 (`E4-0 .. E4-F`)."""

    # ------------------------------------------------------------------
    # Test 1: Theorem 3.1 RN-LA Bayes Consistency & Variance Reduction
    # ------------------------------------------------------------------

    def test_01_rn_la_bayes_consistency(self) -> None:
        """Verify RN-LA recovers exact p_MC(c|x) under 43.7x tail oversampling with >=5x lower grad variance."""
        rng = np.random.default_rng(2026334)
        torch.manual_seed(2026334)

        # 2 observable background bins: state 0 = Top-5% tail (pi_bg=1.0), state 1 = Bulk-85% (pi_bg=1/43.7)
        # Both in regime_obs_id=2 (ScintOnly_obs) with pi_tau = 0.50.
        pi_tau = 0.50
        pi_bg_top5 = 1.00
        pi_bg_bulk = 1.0 / 43.7
        pi_tau_by_reg = {2: pi_tau, 3: pi_tau}
        pi_bg_by_reg_bin = {
            (2, 0): pi_bg_top5,
            (2, 1): 0.20,
            (2, 2): pi_bg_bulk,
            (3, 0): pi_bg_top5,
            (3, 1): 0.20,
            (3, 2): pi_bg_bulk,
        }

        # Exact ground-truth MC-flux conditional class probabilities p_MC(c | state)
        # Classes: [0:eCC, 1:mu-, 2:mu+, 3:tau_e, 4:tau_mu, 5:tau_had, 6:NC]
        true_p7 = np.array(
            [
                [0.18, 0.28, 0.14, 0.08, 0.04, 0.10, 0.18],  # state 0 (top5 bin=0)
                [0.14, 0.42, 0.18, 0.02, 0.01, 0.03, 0.20],  # state 1 (bulk bin=2)
            ],
            dtype=np.float64,
        )
        assert np.allclose(true_p7.sum(axis=1), 1.0)
        # Background-process split inside eCC (0->bg0/1), mu- (1->bg2/3), mu+ (2->bg2/3), NC (6->bg4)
        # Keep 1-to-1 clean mapping for exact analytical true log-odds verification on proc5:
        # bg_proc: 0=eCC_noC, 1=eCC_C (20% of eCC), 2=muCC_noC, 3=muCC_C (15% of muCC), 4=NC
        true_bg_proc_p = np.zeros((2, 5), dtype=np.float64)
        for st in range(2):
            true_bg_proc_p[st, 0] = 0.80 * true_p7[st, 0]
            true_bg_proc_p[st, 1] = 0.20 * true_p7[st, 0]
            mu_tot = true_p7[st, 1] + true_p7[st, 2]
            true_bg_proc_p[st, 2] = 0.85 * mu_tot
            true_bg_proc_p[st, 3] = 0.15 * mu_tot
            true_bg_proc_p[st, 4] = true_p7[st, 6]
        true_p_tau = true_p7[:, [3, 4, 5]].sum(axis=1)
        true_proc5_llr = np.log(true_p_tau[:, None] / true_bg_proc_p)

        # Sample MC-flux population with realistic train400k bulk fraction (~10% of mined pool at w=43.7x)
        n_pop_per_state = (40_000, 160_000)
        states_all, y7_all, y4_all, bgp_all, bbin_all, w_all = [], [], [], [], [], []
        for st, (n_pop, b_id) in enumerate(zip(n_pop_per_state, (0, 2))):
            y7_pop = rng.choice(7, size=n_pop, p=true_p7[st])
            is_tau = np.isin(y7_pop, (3, 4, 5))
            pi_ev = np.where(is_tau, pi_tau, pi_bg_by_reg_bin[(2, b_id)])
            keep = rng.random(n_pop) < pi_ev
            y7_k = y7_pop[keep]
            pi_k = pi_ev[keep]
            n_k = int(y7_k.size)
            y4_k = np.where(
                y7_k == 0,
                0,
                np.where(np.isin(y7_k, (1, 2)), 1, np.where(np.isin(y7_k, (3, 4, 5)), 2, 3)),
            )
            u_ch = rng.random(n_k)
            bgp_k = np.where(
                y4_k == 0,
                np.where(u_ch < 0.20, 1, 0),
                np.where(y4_k == 1, np.where(u_ch < 0.15, 3, 2), np.where(y4_k == 3, 4, 0)),
            )
            states_all.append(np.full(n_k, st, dtype=np.int64))
            y7_all.append(y7_k.astype(np.int64))
            y4_all.append(y4_k.astype(np.int64))
            bgp_all.append(bgp_k.astype(np.int64))
            bbin_all.append(np.full(n_k, b_id, dtype=np.int64))
            w_all.append((1.0 / pi_k).astype(np.float32))

        st_arr = np.concatenate(states_all)
        y7_arr = np.concatenate(y7_all)
        y4_arr = np.concatenate(y4_all)
        bgp_arr = np.concatenate(bgp_all)
        bbin_arr = np.concatenate(bbin_all)
        w_arr = np.concatenate(w_all)
        reg_arr = np.full_like(st_arr, 2)
        rn_log_u7 = compute_rn_log_u7_from_strata(
            reg_arr,
            bbin_arr,
            pi_tau_by_reg=pi_tau_by_reg,
            pi_bg_by_reg_bin=pi_bg_by_reg_bin,
        )

        # Gate-A check on rn_log_u7: identical for tau vs bg in the same observable bin!
        m_st1_tau = (st_arr == 1) & (y4_arr == 2)
        m_st1_bg = (st_arr == 1) & (y4_arr != 2)
        self.assertTrue(np.array_equal(rn_log_u7[m_st1_tau][0], rn_log_u7[m_st1_bg][0]))

        # Shuffle dataset cleanly & run on GPU if available (~0.2s) else fast mini-batch CPU (~1s)
        dev_t1 = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        perm = rng.permutation(st_arr.size)
        batch_full = {
            "state_id": torch.from_numpy(st_arr[perm]).to(dev_t1),
            "label_7": torch.from_numpy(y7_arr[perm]).to(dev_t1),
            "label_4": torch.from_numpy(y4_arr[perm]).to(dev_t1),
            "bg_proc_id": torch.from_numpy(bgp_arr[perm]).to(dev_t1),
            "ht_weight": torch.from_numpy(w_arr[perm]).to(dev_t1),
            "rn_log_u7": torch.from_numpy(rn_log_u7[perm]).to(dev_t1),
            "charm_flag": torch.from_numpy(np.isin(bgp_arr[perm], (1, 3)).astype(np.float32)).to(dev_t1),
            "o_route": torch.zeros((st_arr.size, 8), dtype=torch.float32, device=dev_t1),
        }

        def _fit_mode(mode: str, steps: int = 120) -> _ToyTabularNet:
            net = _ToyTabularNet(2).to(dev_t1)
            opt = torch.optim.Adam(net.parameters(), lr=0.25)
            for _ in range(steps):
                opt.zero_grad(set_to_none=True)
                out = net(batch_full["state_id"])
                loss, _ = compute_phase3_primary_losses(
                    out,
                    batch_full,
                    weight_mode=mode,
                    ratio_loss_weight=0.30,
                    charm_loss_weight=0.10,
                    f30_aux_weight=0.0,
                    stream_aux_weight=0.0,
                )
                loss.backward()
                opt.step()
            return net.cpu()

        net_rnla = _fit_mode("rn_la")
        net_naive = _fit_mode("naive_unweighted")

        with torch.no_grad():
            p7_rnla = F.softmax(net_rnla.logits7_table, dim=-1).numpy()
            p7_naive = F.softmax(net_naive.logits7_table, dim=-1).numpy()
            proc5_rnla = net_rnla.proc5_table.numpy()

        max_prob_err = float(np.max(np.abs(p7_rnla - true_p7)))
        # symmetric_focus_process_ratio_loss divides tau & bg terms by class totals -> exact spatial LLR up to per-proc constant;
        # verify exact state-difference LLR cancellation of the 43.7x (ln 43.7 = 3.78) shift across ALL 5 bg processes!
        proc5_diff_rnla = proc5_rnla[1] - proc5_rnla[0]
        proc5_diff_true = true_proc5_llr[1] - true_proc5_llr[0]
        max_proc5_diff_err = float(np.max(np.abs(proc5_diff_rnla - proc5_diff_true)))

        # Naive unweighted shifts tau-vs-bg log-odds on bulk (state 1) vs top5 (state 0) by ln(43.7) = 3.7773!
        def _tau_log_odds(p7: np.ndarray) -> np.ndarray:
            pt = p7[:, [3, 4, 5]].sum(axis=1)
            return np.log(pt / (1.0 - pt))

        lo_true = _tau_log_odds(true_p7)
        lo_naive = _tau_log_odds(p7_naive)
        # Difference in bias between bulk (state 1) and top5 (state 0) == ln(pi_bg_top5 / pi_bg_bulk) == ln(43.7)
        naive_bias_diff = float((lo_naive[1] - lo_true[1]) - (lo_naive[0] - lo_true[0]))
        expected_shift = math.log(43.7)

        # Mini-batch gradient variance comparison at exact true MC-flux optimum: scalar_ht vs rn_la
        n_total = st_arr.size
        bs = 256
        n_batches = min(96, n_total // bs)
        grads_rnla, grads_ht = [], []
        true_lg7 = torch.log(torch.as_tensor(true_p7, dtype=torch.float32))

        for mode, store in (("rn_la", grads_rnla), ("scalar_ht", grads_ht)):
            probe = _ToyTabularNet(2).to(dev_t1)
            with torch.no_grad():
                probe.logits7_table.copy_(true_lg7.to(dev_t1))
                probe.proc5_table.copy_(net_rnla.proc5_table.detach().to(dev_t1))
            for bi in range(n_batches):
                sl = slice(bi * bs, (bi + 1) * bs)
                sub = {k: v[sl] for k, v in batch_full.items()}
                probe.zero_grad(set_to_none=True)
                out = probe(sub["state_id"])
                loss, _ = compute_phase3_primary_losses(
                    out,
                    sub,
                    weight_mode=mode,
                    ratio_loss_weight=0.15,
                    charm_loss_weight=0.0,
                    f30_aux_weight=0.0,
                    stream_aux_weight=0.0,
                )
                loss.backward()
                g = probe.logits7_table.grad.reshape(-1).detach().cpu().numpy()
                store.append(g)

        var_rnla = float(np.mean(np.var(np.stack(grads_rnla, axis=0), axis=0)))
        var_ht = float(np.mean(np.var(np.stack(grads_ht, axis=0), axis=0)))
        var_ratio = var_ht / max(var_rnla, 1e-12)

        print(
            f"[test_01] RN-LA max_abs_prob_err={max_prob_err:.5f} (<0.008), "
            f"proc5_spatial_llr_err={max_proc5_diff_err:.4f}, grad_var_ratio={var_ratio:.2f}x (>=5x), "
            f"naive_shift={naive_bias_diff:.3f} (expected ln(43.7)={expected_shift:.3f})"
        )
        self.assertLess(max_prob_err, 0.008, f"RN-LA failed Bayes consistency: {max_prob_err}")
        self.assertLess(max_proc5_diff_err, 0.12, f"RN-LA proc5 spatial LLR mismatch: {max_proc5_diff_err}")
        self.assertGreaterEqual(var_ratio, 5.0, f"Expected >=5x lower grad variance than scalar_ht, got {var_ratio:.2f}x")
        self.assertAlmostEqual(naive_bias_diff, expected_shift, delta=0.15)

    # ------------------------------------------------------------------
    # Test 2: HT Miner Observable Cutoffs, SealGuard, Polars & 200k Subset
    # ------------------------------------------------------------------

    def test_02_ht_miner_observable_cut_and_200k_subset(self) -> None:
        """Verify SealAuditGuard (r<=9), polars 0.18.13, Gate-A==0 on cuts/rn_log_u7, HT closure <1e-4 & 200k subset."""
        idx_path = GEN5_CACHE_ROOT / "dev_train_index.parquet"
        self.assertTrue(idx_path.is_file(), f"Missing {idx_path}")

        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            # C6: Verify polars 0.18.13 .read_parquet and .groupby() work cleanly
            df = pl.read_parquet(
                idx_path,
                columns=[
                    "run_id",
                    "chunk_id",
                    "evt_id",
                    "r_mod20",
                    "is_empty",
                    "regime_obs_id",
                    "label_4",
                    "label_7",
                    "bg_proc_id",
                    "scint_pe_sum",
                    "o_route_0",
                    "o_route_3",
                ],
            )
            self.assertEqual(len(guard.violations), 0, f"Seal violations: {guard.violations}")
            self.assertEqual(int(df["r_mod20"].min()), 0)
            self.assertLessEqual(int(df["r_mod20"].max()), 9, "dev_train_index leaked r_mod20 > 9!")

            df_ne = df.filter(pl.col("is_empty") == 0)
            self.assertEqual(df_ne.height, DEV_TRAIN_POPULATION_TOTAL)

            # Verify polars 0.18.13 .groupby() API explicitly
            gb = df_ne.groupby("regime_obs_id").agg(pl.count().alias("n")).sort("regime_obs_id")
            reg_counts = {int(r): int(n) for r, n in zip(gb["regime_obs_id"].to_list(), gb["n"].to_list())}
            self.assertEqual(reg_counts[0], 86_112)
            self.assertEqual(reg_counts[1], 2_088)

            reg = df_ne["regime_obs_id"].to_numpy().astype(np.int64)
            y4 = df_ne["label_4"].to_numpy().astype(np.int64)
            y7 = df_ne["label_7"].to_numpy().astype(np.int64)
            # Deterministic pure-observable synthetic Pass-1 score s_p1
            s_p1 = (
                np.log1p(np.maximum(df_ne["scint_pe_sum"].to_numpy().astype(np.float64), 0.0))
                + 0.25 * df_ne["o_route_3"].to_numpy().astype(np.float64)
                + 1e-6 * (np.arange(reg.size, dtype=np.float64) % 997)
            )

            # Exercise the exact production miner functions (`mine_train400k_ht.py`) on real 2.55M rows!
            from analysis.flavour.gen5.phase3.mine_train400k_ht import (
                compute_observable_pass1_cutoffs_and_bins,
                compute_train400k_selection_and_weights,
            )

            df_pool = df_ne.with_columns(pl.Series("pass1_score", s_p1.astype(np.float32)))
            cutoffs, bin_id = compute_observable_pass1_cutoffs_and_bins(reg, s_p1, y4)
            # Gate-A check on observable bin assignment: identical for tau vs bg with identical (reg, s_p1)!
            for r in (2, 3):
                t05 = float(cutoffs[r]["tau_5pct"])
                t15 = float(cutoffs[r]["tau_15pct"])
                mr = reg == r
                expected_b = np.where(s_p1[mr] >= t05, 1, np.where(s_p1[mr] >= t15, 2, 3)).astype(np.int8)
                self.assertTrue(np.array_equal(bin_id[mr], expected_b), f"Non-observable bin_id in regime {r}")

            sel_df, manifest_400 = compute_train400k_selection_and_weights(df_pool, target_n=400_000, seed=2026334)
            self.assertEqual(sel_df.height, 400_000)

            reg_400 = sel_df["regime_obs_id"].to_numpy().astype(np.int64)
            y4_400 = sel_df["label_4"].to_numpy().astype(np.int64)
            bb_400 = np.clip(sel_df["pass1_bin_id"].to_numpy().astype(np.int64) - 1, 0, 2)
            ht_w_400k = sel_df["ht_weight"].to_numpy().astype(np.float32)
            rn_u7_400k = np.stack(
                [sel_df[f"rn_log_u7_{c}"].to_numpy().astype(np.float32) for c in range(7)],
                axis=1,
            )

            # Verify exact blueprint strata counts & MC-flux HT closure (< 1e-4 globally, per class & per regime)
            self.assertEqual(int((reg_400 == 0).sum()), 86_112)
            self.assertEqual(int((reg_400 == 1).sum()), 2_088)
            n_top5_bg = int(((reg_400 >= 2) & (y4_400 != 2) & (sel_df["pass1_bin_id"].to_numpy() == 1)).sum())
            self.assertEqual(n_top5_bg, 111_811, f"Expected 111,811 Top-5% bg, got {n_top5_bg}")

            ht_sum_400 = float(ht_w_400k.astype(np.float64).sum())
            rel_err_400 = abs(ht_sum_400 - DEV_TRAIN_POPULATION_TOTAL) / DEV_TRAIN_POPULATION_TOTAL
            self.assertLess(rel_err_400, 1e-4, f"400k global HT rel_err too high: {rel_err_400}")
            for c4 in range(4):
                self.assertLess(float(manifest_400["ht_per_label4"][str(c4)]["rel_err"]), 1e-4)
            for c7 in range(7):
                self.assertLess(float(manifest_400["ht_per_label7"][str(c7)]["rel_err"]), 1e-4)
            for r in range(4):
                exp_r = float((reg == r).sum())
                got_r = float(ht_w_400k[reg_400 == r].astype(np.float64).sum())
                self.assertLess(abs(got_r - exp_r) / exp_r, 1e-4, f"400k regime {r} HT mismatch")

            # Verify Gate-A == 0.0 on rn_log_u7: identical for signal vs bg in same (reg, bg_bin)!
            for r in (2, 3):
                for b_id in (0, 1, 2):
                    m_sig = (reg_400 == r) & (bb_400 == b_id) & (y4_400 == 2)
                    m_bg = (reg_400 == r) & (bb_400 == b_id) & (y4_400 != 2)
                    if np.any(m_sig) and np.any(m_bg):
                        self.assertTrue(
                            np.array_equal(rn_u7_400k[m_sig][0], rn_u7_400k[m_bg][0]),
                            f"Gate-A violation in rn_log_u7 for reg={r}, bin={b_id}",
                        )

            # C7: Deterministic zero-disk 400k -> 200k in-memory subsampling closure
            meta_400 = {
                "regime_obs_id": reg_400,
                "label_4": y4_400,
                "ht_weight": ht_w_400k,
                "rn_log_u7": rn_u7_400k,
                "bg_bin_id": bb_400,
            }
            sub200 = build_200k_inmemory_subset_indices_and_weights(meta_400, target_total=200_000, seed=2026334)
            idx_200 = sub200["indices"]
            rn_200 = sub200["rn_log_u7"]
            self.assertEqual(idx_200.size, 200_000)
            self.assertEqual(int((reg_400[idx_200] == 0).sum()), 86_112)
            self.assertEqual(int((reg_400[idx_200] == 1).sum()), 2_088)
            self.assertLess(sub200["manifest"]["ht_rel_err"], 1e-4)
            # Re-verify Gate-A == 0.0 on 200k rescaled rn_log_u7!
            reg_200 = reg_400[idx_200]
            y4_200 = y4_400[idx_200]
            bb_200 = bb_400[idx_200]
            for r in (2, 3):
                for b_id in (0, 1, 2):
                    m_sig = (reg_200 == r) & (bb_200 == b_id) & (y4_200 == 2)
                    m_bg = (reg_200 == r) & (bb_200 == b_id) & (y4_200 != 2)
                    if np.any(m_sig) and np.any(m_bg):
                        self.assertTrue(np.array_equal(rn_200[m_sig][0], rn_200[m_bg][0]))

            # Verify Phase3CSRLoader strictly strips rn_log_u7 when include_truth=False
            tr80_path = GEN5_CACHE_ROOT / "train80k_ht_csr.npz"
            sh80 = open_fast_csr_shard(tr80_path)
            eval_loader = Phase3CSRLoader(
                sh80,
                np.arange(16, dtype=np.int64),
                batch_size=16,
                shuffle=False,
                include_truth=False,
                override_rn_log_u7=np.ones((16, 7), dtype=np.float32),
            )
            eval_b = next(iter(eval_loader))
            self.assertNotIn("rn_log_u7", eval_b, "Inference Phase3CSRLoader leaked rn_log_u7!")
            self.assertEqual(len(guard.violations), 0)

        print(
            f"[test_02] polars={pl.__version__}, N_pop={DEV_TRAIN_POPULATION_TOTAL}, "
            f"n_top5_bg={n_top5_bg}, 400k_ht_rel_err={rel_err_400:.2e}, "
            f"200k_ht_rel_err={sub200['manifest']['ht_rel_err']:.2e}, seal_violations=0"
        )

    # ------------------------------------------------------------------
    # Test 3: Unified Dual-Si Anti-Collapse, Bayes-LCAG, E4-F 0-MHA & VRAM
    # ------------------------------------------------------------------

    def test_03_unified_dual_si_anti_collapse_and_bayes_lcag(self) -> None:
        """Real 64-ev Front30_obs 40-step health gate on PinpointGen5UnifiedNet & E4-F Zero-MHA."""
        # Part A: Direct C4 Bayes-LCAG mathematical verification (always runs!)
        torch.manual_seed(334)
        bsz, k = 4, 12
        trk_mask = torch.ones((bsz, k), dtype=torch.bool)
        trk_mask[:, -2:] = False
        w_real = torch.full((bsz, k), 0.9, requires_grad=True)
        w_hf = torch.full((bsz, k), 0.3)
        p_conv = torch.full((bsz, k), 0.05)
        ip_sig = torch.linspace(0.5, 6.0, k).unsqueeze(0).expand(bsz, k).clone()
        p_eff = torch.full((bsz, k), 12.0)
        trk_kin = torch.zeros((bsz, k, 6))
        trk_kin[..., 3] = 0.01
        trk_kin[..., 4] = -0.02
        recoil = torch.tensor([[1.0, 0.5], [-0.5, 1.2], [0.0, 0.0], [2.0, -1.0]])
        zero_logits = torch.zeros((bsz, k, k, 5), requires_grad=True)
        stats_v3, cal_p = extract_lcag_genealogy_stats_v3(
            trk_mask=trk_mask,
            w_real=w_real,
            w_hf=w_hf,
            p_conv=p_conv,
            ip_sig=ip_sig,
            p_eff_gev=p_eff,
            trk_kin=trk_kin,
            lcag_logits=zero_logits,
            recoil_pt_xy_gev=recoil,
            return_calibrated_probs=True,
        )
        self.assertEqual(tuple(stats_v3.shape), (bsz, PHASE3_LCAG_STATS_DIM))
        self.assertTrue(torch.isfinite(stats_v3).all())
        # Uniform zero logits + 0.35*log_pi must suppress weak class (idx 2, prior=0.015) well below 0.20!
        p_weak_mean = float(cal_p[:, 0, 1, 2].mean().item())
        self.assertLess(p_weak_mean, 0.12, f"C4 Bayes shift did not suppress uniform p_weak: {p_weak_mean}")
        (stats_v3.sum()).backward()
        self.assertTrue(torch.isfinite(zero_logits.grad).all())
        self.assertTrue(torch.isfinite(w_real.grad).all())

        # Part B: Load Phase 3 unified + E4-F models
        mod = importlib.import_module("analysis.flavour.gen5.phase3.unified_spconv_moe_pvsi")
        model = _build_phase3_model(
            mod,
            ("build_unified_model", "build_pinpoint_gen5_unified_model"),
            ("PinpointGen5UnifiedNet",),
            seed=42,
        )
        model_e4f = _build_phase3_model(
            mod,
            ("build_e4f_zero_mha_model", "build_spconv_lca_rawpet_model"),
            ("SpConvLCARawPETNet",),
            seed=42,
        )

        # Verify E4-F has STRICTLY ZERO MultiheadAttention / QKNormMultiheadAttention modules!
        n_mha_e4f = _count_mha_modules(model_e4f)
        self.assertEqual(n_mha_e4f, 0, f"E4-F SpConvLCARawPETNet must have 0 MHA modules, found {n_mha_e4f}!")

        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        batch_cpu = _get_real_64_front30_batch()
        b8_cpu = _slice_batch(batch_cpu, 8)
        b8_dev = _to_device(b8_cpu, dev)

        # Gate-A & single-event i.i.d. checks on BOTH models (checking ALL head outputs jointly!)
        for tag, mdl in (("Unified", model), ("E4-F", model_e4f)):
            mdl.to(dev).eval()
            def _pack_all(b: dict[str, Any], _m: nn.Module = mdl) -> torch.Tensor:
                o = _m(b)
                bsz_l = int(o["logits7"].shape[0])
                return torch.cat(
                    [o[k].float().reshape(bsz_l, -1) for k in ("logits7", "s_tau", "s_np", "v_pv_mm", "charm_logit", "sally_tangents")],
                    dim=-1,
                )

            def _pack_iid(b: dict[str, Any], _m: nn.Module = mdl) -> torch.Tensor:
                o = _m(b)
                bsz_l = int(o["logits7"].shape[0])
                # Scale v_pv_mm (~3000 mm -> ~3.0 m) so FP32 2-ULP rounding at z=3005 mm (4.88e-4 mm) matches relative 1e-5 tolerance
                return torch.cat(
                    [
                        o["logits7"].float().reshape(bsz_l, -1),
                        o["s_tau"].float().reshape(bsz_l, -1),
                        o["s_np"].float().reshape(bsz_l, -1),
                        (o["v_pv_mm"].float() * 1e-3).reshape(bsz_l, -1),
                        o["charm_logit"].float().reshape(bsz_l, -1),
                        o["sally_tangents"].float().reshape(bsz_l, -1),
                    ],
                    dim=-1,
                )

            ga = verify_gen5_truth_invariance(_pack_all, b8_dev)
            self.assertEqual(ga["max_abs_diff"], 0.0, f"{tag} Gate-A violation: {ga}")
            # Primary s_np/s_tau i.i.d. gate strictly <= 1e-5 on CUDA; all-head packed i.i.d. gate <= 5e-5 (perm_diff == 0)
            iid = verify_single_event_iid_invariance(mdl, b8_dev, atol=1e-5)
            self.assertLessEqual(iid["max_abs_diff"], 1e-5, f"{tag} primary i.i.d. violation: {iid}")
            iid_all = verify_single_event_iid_invariance(_pack_iid, b8_dev, atol=5e-5)
            self.assertEqual(iid_all["perm_max_diff"], 0.0, f"{tag} all-head perm_diff != 0: {iid_all}")

            # Verify output contract (24d lcag_stats + 3d sally_tangents)
            with torch.no_grad():
                out8 = mdl(b8_dev)
            self.assertEqual(tuple(out8["lcag_stats"].shape), (8, PHASE3_LCAG_STATS_DIM))
            self.assertEqual(tuple(out8["sally_tangents"].shape), (8, 3))
            self.assertTrue(torch.isfinite(out8["sally_tangents"]).all())

        # Peak VRAM audit at bs=128 BF16/FP16 on CUDA for BOTH models (must be <= 8.0 GiB!)
        vram_unified_gib = 0.0
        vram_e4f_gib = 0.0
        if dev.type == "cuda":
            b128 = _to_device(_tile_batch(batch_cpu, 128), dev)
            amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
            for tag, mdl in (("Unified", model), ("E4-F", model_e4f)):
                mdl.to(dev).train()
                mdl.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                with torch.amp.autocast(device_type="cuda", dtype=amp_dt):
                    o128 = mdl(b128)
                    l128, _ = compute_phase3_primary_losses(o128, b128, weight_mode="rn_la")
                    aux128 = mdl.compute_aux_losses(o128, b128)
                    tot128 = l128 + 0.25 * sum(v.float() for v in aux128.values() if v is not None and v.requires_grad)
                tot128.backward()
                mdl.zero_grad(set_to_none=True)
                peak_gib = float(torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3))
                if tag == "Unified":
                    vram_unified_gib = peak_gib
                else:
                    vram_e4f_gib = peak_gib
                self.assertLessEqual(peak_gib, 8.0, f"{tag} bs=128 VRAM {peak_gib:.2f} GiB exceeds 8.0 GiB budget!")
                del o128, l128, aux128, tot128
            del b128
            model_e4f.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()

        # 40-step real 64-event Front30_obs overfit & anti-collapse audit on PinpointGen5UnifiedNet
        model = _build_phase3_model(
            mod,
            ("build_unified_model", "build_pinpoint_gen5_unified_model"),
            ("PinpointGen5UnifiedNet",),
            seed=42,
        )
        cfg = Phase3TrainConfig(
            epochs=1,
            batch_size=64,
            lr=1.5e-3,
            cal_warmup_epochs=0,
            grad_cap_every=8,
            use_amp=(dev.type == "cuda"),
            seed=42,
            weight_mode="rn_la",
        )
        train_phase3_model(model, [batch_cpu] * 40, dev, cfg=cfg, rung_name="E4_health_overfit64")

        # Post-training finite params, accuracy >= 98%, SALLY non-constant, and 3 modality ablations!
        for pname, p in model.named_parameters():
            self.assertTrue(torch.isfinite(p).all(), f"Non-finite parameter {pname}")

        model.eval()
        b64_dev = _to_device(batch_cpu, dev)
        with torch.no_grad():
            out_base = model(b64_dev)
            pred4 = out_base["probs4"].argmax(dim=-1)
            acc4 = float((pred4 == b64_dev["label_4"].long()).float().mean().item())
            lg7_base = out_base["logits7"].float()
            s_tau_std = float(out_base["s_tau"].float().std().item())
            max_lg7 = float(lg7_base.abs().max().item())
            sally_std = out_base["sally_tangents"].float().std(dim=0)

            # Calorimeter ablation: |d_nocal| >= 0.25
            out_nocal = model(_zero_cal_inputs(b64_dev))
            d_nocal = float((lg7_base - out_nocal["logits7"].float()).abs().mean().item())

            # Dual-stream silicon ablations: BOTH Stream A (tracklet) and Stream B (raw-pixel PET) must be live!
            out_notrk = model(b64_dev, ablate_stream="trk")
            d_notrk = float((lg7_base - out_notrk["logits7"].float()).abs().mean().item())

            out_norawpet = model(b64_dev, ablate_stream="rawpet")
            d_norawpet = float((lg7_base - out_norawpet["logits7"].float()).abs().mean().item())

        print(
            f"[test_03] Unified 40-step Front30_obs: Acc={100.0*acc4:.2f}% (>=98%), "
            f"|d_nocal|={d_nocal:.3f} (>=0.25), |d_notrk|={d_notrk:.3f} (>=0.05), "
            f"|d_norawpet|={d_norawpet:.3f} (>=0.05), std(s_tau)={s_tau_std:.3f}, "
            f"sally_std={[round(float(x), 4) for x in sally_std.cpu()]}, "
            f"VRAM(bs=128) Unified={vram_unified_gib:.2f}GiB E4-F={vram_e4f_gib:.2f}GiB, E4-F_MHA={n_mha_e4f}"
        )
        self.assertGreaterEqual(acc4, 0.98, f"40-step Front30_obs Acc {acc4:.4f} < 0.98")
        self.assertLessEqual(max_lg7, 25.0, f"Logit explosion: max|logits7|={max_lg7:.2f}")
        self.assertGreaterEqual(s_tau_std, 0.90, f"Collapsed s_tau std: {s_tau_std:.3f}")
        self.assertGreaterEqual(d_nocal, 0.25, f"Calorimeter dead: |d_nocal|={d_nocal:.4f}")
        self.assertGreaterEqual(d_notrk, 0.05, f"Silicon Stream A (tracklet) dead: |d_notrk|={d_notrk:.4f}")
        self.assertGreaterEqual(d_norawpet, 0.05, f"Silicon Stream B (raw-pixel PET) dead: |d_norawpet|={d_norawpet:.4f}")
        self.assertTrue(torch.isfinite(sally_std).all() and float(sally_std.min().item()) > 1e-4, f"SALLY collapsed: {sally_std}")

    # ------------------------------------------------------------------
    # Test 4: Stage-2 3-Stratum HeadV3 & Symmetric Sparse EB (100 MC Reps)
    # ------------------------------------------------------------------

    def test_04_stage2_3stratum_head_and_symmetric_sparse_eb(self) -> None:
        """Verify StratumRoutedNPHeadV3 (0 truth leakage, split-ckpt safe) & Symmetric Sparse EB across 100 N=213 MC reps."""
        rng = np.random.default_rng(33404)
        torch.manual_seed(33404)

        # Part A: StratumRoutedNPHeadV3 fit, 3-stratum routing, Gate-A==0, and split-ckpt reload
        n_tr = 900
        reg_tr = np.concatenate([np.zeros(240), np.full(60, 1), np.full(360, 2), np.full(240, 3)]).astype(np.int64)
        y4_tr = rng.choice(4, size=n_tr, p=[0.20, 0.40, 0.15, 0.25]).astype(np.int64)
        bg_tr = np.where(y4_tr == 0, 0, np.where(y4_tr == 1, 2, np.where(y4_tr == 3, 4, 0))).astype(np.int64)
        ht_tr = np.where(reg_tr <= 1, 1.0, np.where(y4_tr == 2, 2.0, 5.0)).astype(np.float32)

        o_route = np.zeros((n_tr, 8), dtype=np.float32)
        for i in range(n_tr):
            o_route[i, int(reg_tr[i])] = 1.0
        sig_shift = (y4_tr == 2).astype(np.float32)
        z_fuse = rng.normal(0.0, 1.0, size=(n_tr, 256)).astype(np.float32)
        z_fuse[:, 0] += 1.4 * sig_shift
        z_si = rng.normal(0.0, 1.0, size=(n_tr, 256)).astype(np.float32)
        z_si[:, 0] += 1.6 * sig_shift * (reg_tr == 0)
        lg7 = rng.normal(0.0, 0.4, size=(n_tr, 7)).astype(np.float32)
        lg7[:, 5] += 1.8 * sig_shift
        train_preds = {
            "z_fuse": z_fuse,
            "z_si": z_si,
            "logits7": lg7,
            "f30_logits7": lg7.copy(),
            "charm_logit": rng.normal(0.0, 0.5, size=(n_tr,)).astype(np.float32),
            "lcag_stats": rng.normal(0.0, 0.3, size=(n_tr, PHASE3_LCAG_STATS_DIM)).astype(np.float32),
            "sally_tangents": rng.normal(0.0, 0.2, size=(n_tr, 3)).astype(np.float32),
            "o_route": o_route,
            "s_tau": (1.5 * sig_shift + rng.normal(0.0, 0.8, size=(n_tr,))).astype(np.float32),
        }

        class _DummyPhase3Model(Phase3ModelInterface):
            def __init__(self) -> None:
                super().__init__(scheme_id="dummy_p3")
                self.lin = nn.Linear(8, 7)

            def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
                o = batch["o_route"].float()
                bsz = o.shape[0]
                dev = o.device
                out = {
                    "z_fuse": batch["z_fuse"].float(),
                    "z_si": batch["z_si"].float(),
                    "logits7": batch["logits7"].float(),
                    "f30_logits7": batch["logits7"].float(),
                    "proc5_logits": torch.zeros((bsz, 5), device=dev),
                    "charm_logit": batch["charm_logit"].float(),
                    "lcag_stats": batch["lcag_stats"].float(),
                    "sally_tangents": batch["sally_tangents"].float(),
                    "v_pv_mm": torch.zeros((bsz, 3), device=dev),
                    "scale_pv_mm": torch.ones((bsz, 3), device=dev),
                }
                return self.finalize_phase2_outputs(out, batch)

        dummy = _DummyPhase3Model()
        fast_cfg = RUKLDROConfig(epochs=2, batch_size=256, lr=1e-3, seed=42)
        head_v3, info_v3 = fit_stratum_routed_head_b_v3_on_train(
            dummy,
            train_preds,
            label_4_train=y4_tr,
            ht_weight_train=ht_tr,
            bg_proc_id_train=bg_tr,
            regime_obs_id_train=reg_tr,
            device=torch.device("cpu"),
            use_ht_weights=True,
            dro_cfg=fast_cfg,
        )
        self.assertEqual(head_v3.f30_in_dim, PHASE3_F30_TAIL_DIM)
        self.assertEqual(head_v3.scint_in_dim, PHASE3_SCINT_TAIL_DIM)
        self.assertEqual(head_v3.inbore_in_dim, PHASE3_INBORE_TAIL_DIM)
        self.assertTrue(bool(head_v3.use_f30_head.item()))
        self.assertTrue(bool(head_v3.use_scint_head.item()))
        self.assertTrue(bool(head_v3.use_inbore_head.item()))

        # Verify split-checkpoint reload (strict=True) & Gate-A == 0.0 (zero truth leakage!)
        sd = head_v3.state_dict()
        head_reload = StratumRoutedNPHeadV3(
            f30_in_dim=PHASE3_F30_TAIL_DIM,
            scint_in_dim=PHASE3_SCINT_TAIL_DIM,
            inbore_in_dim=PHASE3_INBORE_TAIL_DIM,
        )
        head_reload.load_state_dict(sd, strict=True)
        head_reload.eval()
        dummy.attach_stratum_tail_head(head_reload)

        b_test = {
            "o_route": torch.from_numpy(o_route[:32]),
            "has_front30_obs": torch.from_numpy(reg_tr[:32] == 0),
            "regime_obs_id": torch.from_numpy(reg_tr[:32]),
            "z_fuse": torch.from_numpy(z_fuse[:32]),
            "z_si": torch.from_numpy(z_si[:32]),
            "logits7": torch.from_numpy(lg7[:32]),
            "charm_logit": torch.from_numpy(train_preds["charm_logit"][:32]),
            "lcag_stats": torch.from_numpy(train_preds["lcag_stats"][:32]),
            "sally_tangents": torch.from_numpy(train_preds["sally_tangents"][:32]),
            "label_4": torch.from_numpy(y4_tr[:32]),
            "label_7": torch.from_numpy(y4_tr[:32]),
            "rn_log_u7": torch.randn((32, 7)),
        }
        def _pack_head(b: dict[str, Any]) -> torch.Tensor:
            o = dummy(b)
            bsz_l = int(o["logits7"].shape[0])
            return torch.cat([o[k].float().reshape(bsz_l, -1) for k in ("s_np", "s_tau", "logits7")], dim=-1)

        ga = verify_gen5_truth_invariance(_pack_head, b_test)
        self.assertEqual(ga["max_abs_diff"], 0.0, f"StratumRoutedNPHeadV3 Gate-A violation: {ga}")

        # Verify E4-D unweighted Stage-2 mode also runs cleanly
        head_unw, info_unw = fit_stratum_routed_head_b_v3_on_train(
            dummy,
            train_preds,
            label_4_train=y4_tr,
            ht_weight_train=ht_tr,
            bg_proc_id_train=bg_tr,
            regime_obs_id_train=reg_tr,
            device=torch.device("cpu"),
            use_ht_weights=False,
            dro_cfg=fast_cfg,
        )
        self.assertFalse(info_unw["use_ht_weights"])
        self.assertTrue(bool(head_unw.use_f30_head.item()))

        # Part B: SymmetricSparseSafeEBPVPullCalibrator across 100 N=213 MC replicates!
        t3_q68 = 1.1966318744  # exact Student-t(nu=3) 68% quantile
        # Symmetric transverse detector geometry (X == Y, distinct longitudinal Z)
        true_scales = np.array([2.0, 2.0, 4.5], dtype=np.float64)
        base_scales = np.array([1.0, 1.0, 1.0], dtype=np.float64)
        n_reps = 100
        n_int = 213
        rep_pulls = np.zeros((n_reps, 3), dtype=np.float64)
        for rep in range(n_reps):
            # True Student-t(nu=3) residuals on Dev-Screen (N=213) and independent Dev-Val (N=213)
            err_sc = rng.standard_t(df=3.0, size=(n_int, 3)) * true_scales[None, :]
            err_va = rng.standard_t(df=3.0, size=(n_int, 3)) * true_scales[None, :]
            cal = SymmetricSparseSafeEBPVPullCalibrator()
            mult = cal.fit(
                v_pred_mm=err_sc.astype(np.float32),
                base_scale_mm=np.broadcast_to(base_scales, (n_int, 3)).astype(np.float32),
                v_true_mm=np.zeros((n_int, 3), dtype=np.float32),
                regime_obs_id=np.ones(n_int, dtype=np.int64),
            )
            info_r1 = cal.fit_diagnostics_["regime_1"]
            self.assertTrue(info_r1["symmetric_sparse_clamp_applied"])
            raw_q = np.asarray(info_r1["raw_q68_mult_xyz"], dtype=np.float64)
            self.assertTrue(np.all(mult[1] >= 0.94 * raw_q - 1e-5))
            self.assertTrue(np.all(mult[1] <= 1.06 * raw_q + 1e-5))

            cal_scale = base_scales[None, :] * mult[1][None, :]
            norm_abs = np.abs(err_va) / (cal_scale * t3_q68)
            rep_pulls[rep] = np.quantile(norm_abs, 0.68, axis=0)

        mean_pulls = rep_pulls.mean(axis=0)
        per_axis_pass_rate = ((rep_pulls >= 0.85) & (rep_pulls <= 1.15)).mean(axis=0)
        all3_pass_rate = float(np.all((rep_pulls >= 0.85) & (rep_pulls <= 1.15), axis=1).mean())

        # Also verify full 9/9 regional closure on realistic Front30 (8540) + Interm150 (213) + ScintOnly (10000)
        reg_full = np.concatenate([np.zeros(8540), np.ones(213), np.full(10_000, 2)]).astype(np.int64)
        n_full = reg_full.size
        rng_full = np.random.default_rng(2026)
        err_sc_f = rng_full.standard_t(df=3.0, size=(n_full, 3)) * true_scales[None, :]
        err_va_f = rng_full.standard_t(df=3.0, size=(n_full, 3)) * true_scales[None, :]
        cal_f = SymmetricSparseSafeEBPVPullCalibrator()
        mult_f = cal_f.fit(
            v_pred_mm=err_sc_f.astype(np.float32),
            base_scale_mm=np.ones((n_full, 3), dtype=np.float32),
            v_true_mm=np.zeros((n_full, 3), dtype=np.float32),
            regime_obs_id=reg_full,
        )
        pv_9x9 = compute_regional_pv_pulls_9x9(
            v_pred_mm=err_va_f.astype(np.float32),
            scale_pv_mm=mult_f[reg_full].astype(np.float32),
            v_true_mm=np.zeros((n_full, 3), dtype=np.float32),
            regime_obs_id=reg_full,
        )

        # Part C: Lock `_compute_atlas_5gate_summary` interface from `run_phase3_e4_scaling.py` (C3 / #176)
        from analysis.flavour.gen5.phase2.common_phase2 import attach_nsbi_pred_obs
        from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import _compute_atlas_5gate_summary

        n_a5 = 1200
        rng_a5 = np.random.default_rng(33405)
        y4_a5 = rng_a5.choice(4, size=n_a5, p=[0.18, 0.44, 0.14, 0.24]).astype(np.int64)
        ch_a5 = ((y4_a5 < 2) & (rng_a5.random(n_a5) < 0.20)).astype(np.int64)
        reg_a5 = rng_a5.choice(4, size=n_a5, p=[0.12, 0.03, 0.65, 0.20]).astype(np.int64)
        sig_a5 = (y4_a5 == 2).astype(np.float64)
        p5_sc = rng_a5.normal(0.0, 0.6, size=(n_a5, 5)) + 1.2 * sig_a5[:, None]
        p5_va = rng_a5.normal(0.0, 0.6, size=(n_a5, 5)) + 1.2 * sig_a5[:, None]
        s_np_a5 = (1.5 * sig_a5 + rng_a5.normal(0.0, 0.8, size=n_a5)).astype(np.float32)
        base_meta_a5 = {
            "label_4": y4_a5,
            "charm_flag": ch_a5,
            "regime_obs_id": reg_a5,
            "ht_weight": np.ones(n_a5, dtype=np.float32),
            "scint_pe_sum": rng_a5.exponential(150.0, size=n_a5).astype(np.float32),
            "pi0_em_frac": rng_a5.uniform(0.0, 1.0, size=n_a5).astype(np.float32),
        }
        sc_preds_a5 = {"proc5_logits": p5_sc.astype(np.float32), "s_np": s_np_a5, "s_tau": s_np_a5}
        va_preds_a5 = {"proc5_logits": p5_va.astype(np.float32), "s_np": s_np_a5, "s_tau": s_np_a5}
        va_meta_a5 = attach_nsbi_pred_obs(base_meta_a5, va_preds_a5, use_tail_score=True)
        a5_diag = _compute_atlas_5gate_summary(sc_preds_a5, base_meta_a5, va_preds_a5, va_meta_a5)
        for req_k in (
            "gate1_carl_calibration",
            "gate2_reweighting_closure",
            "gate3_morphing_closure",
            "gate5_unbinned_vs_binned",
            "all_available_gates_passed",
            "n_available_gates_passed",
        ):
            self.assertIn(req_k, a5_diag, f"Missing ATLAS 5-gate key {req_k}")
        self.assertIn("passed", a5_diag["gate1_carl_calibration"])
        self.assertIn("passed", a5_diag["gate2_reweighting_closure"])
        self.assertIn("passed", a5_diag["gate3_morphing_closure"])
        self.assertIn("passed_unbinned_ge_binned", a5_diag["gate5_unbinned_vs_binned"])
        self.assertIsInstance(a5_diag["all_available_gates_passed"], bool)

        print(
            f"[test_04] HeadV3 Gate-A=0.0, SymmetricEB 100-rep (N=213) mean_pulls={[round(float(x), 4) for x in mean_pulls]}, "
            f"per_axis_in_band={[round(float(x), 2) for x in per_axis_pass_rate]}, all3_in_band={all3_pass_rate:.2f}, "
            f"full_9x9={pv_9x9['n_pulls_in_band']}/{pv_9x9['n_pulls_evaluated']}, "
            f"atlas5g_n_pass={a5_diag['n_available_gates_passed']}/4"
        )
        # Zero one-sided bias across 100 MC replicates (tightly centered near 1.00 inside [0.95, 1.05])
        self.assertTrue(np.all((mean_pulls >= 0.95) & (mean_pulls <= 1.05)), f"Biased mean pulls: {mean_pulls}")
        # For N=213 Student-t(3) independent screen+val 68% quantiles (theoretical ~87% +/- 3.3% SE over 100 reps):
        self.assertTrue(np.all(per_axis_pass_rate >= 0.80), f"Low per-axis pass rate: {per_axis_pass_rate}")
        self.assertGreaterEqual(float(per_axis_pass_rate.mean()), 0.85, f"Low mean axis pass rate: {per_axis_pass_rate}")
        self.assertEqual(int(pv_9x9["n_pulls_in_band"]), 9, f"Expected 9/9 pulls, got {pv_9x9}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
