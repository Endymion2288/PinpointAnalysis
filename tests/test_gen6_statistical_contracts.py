"""Suite 5: Pinpoint-Gen6 Statistical Contracts — DynamicRNLALoss Exact Theorem 3.1
Fixed-Point Invariance, Horvitz-Thompson Weight Unbiasedness, K=5 Chunk-Modulo OOF
Zero-Overlap Disjointness, Single-Event i.i.d. Batch-Order & Batch-Size Invariance,
and Stage-2 SpectralTailHydraLoRA Provable 0.0000 Main-Head Drift.

Strictly follows roadmap/gen6/07_implementation_ready_technical_design.md (§0 G5/G6, §3.1, §4.1, §5).
Zero access to sealed datasets (Cal-A, Cut-B, Confirm, r >= 16).
"""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from analysis.flavour.gen6 import data_pipeline as dp_mod
from analysis.flavour.gen6.config import Gen6Config
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.losses_and_opt import DynamicRNLALoss
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet


def _uint16_dtype() -> torch.dtype:
    return getattr(torch, "uint16", torch.int32)


def _make_single_event_dict(event_idx: int, seed: int) -> dict[str, torch.Tensor]:
    """Build a single-event observable sample with distinct physical features per event_idx."""
    gen = torch.Generator(device="cpu").manual_seed(seed + event_idx * 97)
    regime = event_idx % 4  # 0:F30, 1:Interm, 2:ScintOnly, 3:InBore
    has_si = regime != 2

    n_bars = 12 + (event_idx % 5) * 3
    bar_pe = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 3000.0 + 20.0
    bar_t = torch.rand((n_bars,), generator=gen, dtype=torch.float32) * 3.0 + 10.0
    bar_st = torch.randint(0, 54, (n_bars,), generator=gen, dtype=torch.uint8)
    bar_vw = (
        torch.randint(0, 2, (n_bars,), generator=gen) * 40 + torch.randint(0, 40, (n_bars,), generator=gen)
    ).to(torch.uint8)

    if has_si:
        n_cl = 15 + (event_idx % 4) * 3
        cl_plane = (torch.arange(n_cl, dtype=torch.int64) % 15).to(torch.uint8)
        cl_col = (6000 + event_idx * 110 + torch.randint(-35, 36, (n_cl,), generator=gen)).clamp(0, 12787).to(
            _uint16_dtype()
        )
        cl_row = (4100 + event_idx * 85 + torch.randint(-35, 36, (n_cl,), generator=gen)).clamp(0, 8595).to(
            _uint16_dtype()
        )
        cl_morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        raw_parts = []
        for c in range(n_cl):
            is_multi = (c % 3) == 0
            n_pix = 2 if is_multi else 1
            cl_morph[c] = torch.tensor(
                [
                    2.0 if is_multi else 1.0,
                    1.0,
                    0.45 if is_multi else 0.0,
                    0.0,
                    0.0,
                    1.35 if is_multi else 1.0,
                    0.65 if is_multi else 1.0,
                    float((1 << 5) | n_pix),
                ]
            )
            if is_multi:
                raw_parts.append(torch.tensor([[0.0, 0.0, 0.85], [1.0, 0.0, 0.50]], dtype=torch.float32))
        raw_rcq = torch.cat(raw_parts, dim=0) if raw_parts else torch.empty((0, 3), dtype=torch.float32)
    else:
        cl_plane = torch.empty((0,), dtype=torch.uint8)
        cl_col = torch.empty((0,), dtype=_uint16_dtype())
        cl_row = torch.empty((0,), dtype=_uint16_dtype())
        cl_morph = torch.empty((0, 8), dtype=torch.float32)
        raw_rcq = torch.empty((0, 3), dtype=torch.float32)

    spec_xy = torch.zeros((32, 2), dtype=torch.float32)
    spec_st = torch.zeros((32,), dtype=torch.uint8)
    spec_valid = torch.zeros((32,), dtype=torch.bool)
    for s in range(3):
        spec_xy[s] = torch.tensor([5.0 + 1.3 * event_idx, -12.0 + 0.4 * s])
        spec_st[s] = s
        spec_valid[s] = True

    o_route = torch.zeros((8,), dtype=torch.float32)
    o_route[regime] = 1.0
    o_route[4:] = torch.rand((4,), generator=gen, dtype=torch.float32)

    return {
        "bar_pe_sat": bar_pe,
        "bar_time_ns": bar_t,
        "bar_station": bar_st,
        "bar_view_idx": bar_vw,
        "cl_plane": cl_plane,
        "cl_peak_col": cl_col,
        "cl_peak_row": cl_row,
        "cl_morph_feat": cl_morph,
        "raw_subpix_rcq": raw_rcq,
        "sim_diffusion_um": torch.tensor(0.0, dtype=torch.float32),
        "spec_xy_mm": spec_xy,
        "spec_station": spec_st,
        "spec_valid": spec_valid,
        "spec_feat_clean": torch.randn((10,), generator=gen, dtype=torch.float32),
        "global_feat_clean": torch.randn((23,), generator=gen, dtype=torch.float32),
        "o_route": o_route,
        "v_anchor_mm": torch.tensor([event_idx * 0.5, -12.0 + event_idx * 0.2, -2970.0], dtype=torch.float32),
        "regime_obs_id": torch.tensor(regime, dtype=torch.int64),
        "has_si_obs": torch.tensor(has_si, dtype=torch.bool),
        "mc_provenance_id": torch.tensor(0, dtype=torch.uint8),
    }


def _collate_events(events: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    bar_cu = [0]
    for ev in events:
        bar_cu.append(bar_cu[-1] + int(ev["bar_pe_sat"].shape[0]))

    cl_ptr = [0]
    ev_raw_ptr = [0]
    cl_planes, cl_cols, cl_rows, cl_morphs, raw_rcqs = [], [], [], [], []
    for ev in events:
        if bool(ev["has_si_obs"]):
            cl_planes.append(ev["cl_plane"])
            cl_cols.append(ev["cl_peak_col"])
            cl_rows.append(ev["cl_peak_row"])
            cl_morphs.append(ev["cl_morph_feat"])
            raw_rcqs.append(ev["raw_subpix_rcq"])
            cl_ptr.append(cl_ptr[-1] + int(ev["cl_plane"].shape[0]))
            ev_raw_ptr.append(ev_raw_ptr[-1] + int(ev["raw_subpix_rcq"].shape[0]))

    return {
        "bar_pe_sat": torch.cat([e["bar_pe_sat"] for e in events], dim=0),
        "bar_time_ns": torch.cat([e["bar_time_ns"] for e in events], dim=0),
        "bar_station": torch.cat([e["bar_station"] for e in events], dim=0),
        "bar_view_idx": torch.cat([e["bar_view_idx"] for e in events], dim=0),
        "bar_cu_seqlens": torch.tensor(bar_cu, dtype=torch.int32),
        "cl_plane": torch.cat(cl_planes, dim=0) if cl_planes else torch.empty((0,), dtype=torch.uint8),
        "cl_peak_col": torch.cat(cl_cols, dim=0) if cl_cols else torch.empty((0,), dtype=_uint16_dtype()),
        "cl_peak_row": torch.cat(cl_rows, dim=0) if cl_rows else torch.empty((0,), dtype=_uint16_dtype()),
        "cl_morph_feat": torch.cat(cl_morphs, dim=0) if cl_morphs else torch.empty((0, 8), dtype=torch.float32),
        "batch_cl_ptr": torch.tensor(cl_ptr, dtype=torch.int64),
        "raw_subpix_rcq": torch.cat(raw_rcqs, dim=0) if raw_rcqs else torch.empty((0, 3), dtype=torch.float32),
        "ev_raw_ptr": torch.tensor(ev_raw_ptr, dtype=torch.int64),
        "sim_diffusion_um": torch.stack([e["sim_diffusion_um"] for e in events], dim=0),
        "spec_xy_mm": torch.stack([e["spec_xy_mm"] for e in events], dim=0),
        "spec_station": torch.stack([e["spec_station"] for e in events], dim=0),
        "spec_valid": torch.stack([e["spec_valid"] for e in events], dim=0),
        "spec_feat_clean": torch.stack([e["spec_feat_clean"] for e in events], dim=0),
        "global_feat_clean": torch.stack([e["global_feat_clean"] for e in events], dim=0),
        "o_route": torch.stack([e["o_route"] for e in events], dim=0),
        "v_anchor_mm": torch.stack([e["v_anchor_mm"] for e in events], dim=0),
        "regime_obs_id": torch.stack([e["regime_obs_id"] for e in events], dim=0),
        "has_si_obs": torch.stack([e["has_si_obs"] for e in events], dim=0),
        "mc_provenance_id": torch.stack([e["mc_provenance_id"] for e in events], dim=0),
    }


class TestGen6StatisticalContracts(unittest.TestCase):
    def test_rn_la_piecewise_fixed_point_invariance(self) -> None:
        """Verify DynamicRNLALoss exact Theorem 3.1 fixed-point invariance between Stage 1A (w_HT=1)
        and Stage 1B OOF Cooldown (non-uniform class/stratum inclusion u7 with rn_log_u7_cool)."""
        torch.manual_seed(801)
        # True conditional 7-class probabilities for two distinct feature strata s in {0, 1}
        p7_true = torch.tensor(
            [
                [0.25, 0.20, 0.15, 0.12, 0.10, 0.08, 0.10],
                [0.05, 0.10, 0.10, 0.15, 0.20, 0.15, 0.25],
            ],
            dtype=torch.float64,
        )
        # Non-uniform Stage-1B OOF cooldown inclusion probabilities u7(s, c):
        # 100% tau (classes 5, 6), downsampled backgrounds (classes 0..4) differently per stratum
        u7_cool = torch.tensor(
            [
                [0.05, 0.10, 0.08, 0.15, 0.12, 1.00, 1.00],
                [0.20, 0.15, 0.12, 0.25, 0.18, 1.00, 1.00],
            ],
            dtype=torch.float64,
        )
        # Exact induced posterior under biased cooldown sampling: q(c|s) proportional to p(c|s) * u(s,c)
        q7_cool = p7_true * u7_cool
        q7_cool = q7_cool / q7_cool.sum(dim=-1, keepdim=True)

        # Optimize logits7 directly under DynamicRNLALoss (marginal_4=0, ratio=0, charm=0 -> pure Theorem 3.1 CE)
        loss_fn = DynamicRNLALoss(marginal_4_weight=0.0, ratio_loss_weight=0.0, charm_loss_weight=0.0)
        # Exact 7->4 class mapping matching DynamicRNLALoss: [0:eCC, 1:mu(1,2), 2:tau(3,4,5), 3:NC(6)]
        c7_to_c4 = [0, 1, 1, 2, 2, 2, 3]

        def _fit_logits(target_probs: torch.Tensor, rn_log_u7: torch.Tensor) -> torch.Tensor:
            # Build exact Monte-Carlo-free weighted expectation over all 7 classes per stratum
            logits = torch.zeros((2, 7), dtype=torch.float64, requires_grad=True)
            opt = torch.optim.LBFGS([logits], lr=1.0, max_iter=80, tolerance_grad=1e-12, tolerance_change=1e-12)
            dummy_proc5 = torch.zeros((1, 5), dtype=torch.float32)
            dummy_s_tau = torch.zeros((1,), dtype=torch.float32)
            dummy_charm = torch.zeros((1,), dtype=torch.float32)

            def _closure() -> torch.Tensor:
                opt.zero_grad()
                total = torch.zeros((), dtype=torch.float64)
                for s_idx in range(2):
                    for c in range(7):
                        y7 = torch.tensor([c], dtype=torch.int64)
                        y4 = torch.tensor([c7_to_c4[c]], dtype=torch.int64)
                        out_dict = {
                            "logits7": logits[s_idx : s_idx + 1],
                            "proc5_logits": dummy_proc5,
                            "s_tau": dummy_s_tau,
                            "charm_logit": dummy_charm,
                        }
                        meta = {
                            "label_7": y7,
                            "label_4": y4,
                            "rn_log_u7": rn_log_u7[s_idx : s_idx + 1],
                        }
                        l_c, _ = loss_fn(out_dict, meta)
                        total = total + target_probs[s_idx, c] * l_c.double()
                total.backward()
                return total

            opt.step(_closure)
            return logits.detach()

        logits_1a = _fit_logits(p7_true, torch.zeros((2, 7), dtype=torch.float64))
        logits_1b = _fit_logits(q7_cool, torch.log(u7_cool))

        probs_1a = F.softmax(logits_1a, dim=-1)
        probs_1b = F.softmax(logits_1b, dim=-1)

        max_err_1a = float((probs_1a - p7_true).abs().max().cpu())
        max_err_1b = float((probs_1b - p7_true).abs().max().cpu())
        max_fp_diff = float((probs_1a - probs_1b).abs().max().cpu())

        self.assertLess(max_err_1a, 1e-3, f"Stage-1A RN-LA failed to recover true posterior: err={max_err_1a}")
        self.assertLess(max_err_1b, 1e-3, f"Stage-1B OOF RN-LA failed Theorem 3.1 recovery: err={max_err_1b}")
        self.assertLess(
            max_fp_diff,
            1e-3,
            f"Theorem 3.1 fixed-point invariance violated between 1A and 1B: diff={max_fp_diff}",
        )

    def test_ht_weight_unbiasedness(self) -> None:
        """Horvitz-Thompson w_HT = 1 / pi_i must give unbiased population totals & 0.1% tail FPR estimates."""
        rng = np.random.default_rng(2026)
        n_pop = 200_000
        scores = rng.standard_normal(n_pop)
        thr_top15 = float(np.quantile(scores, 0.85))
        thr_tail = float(np.quantile(scores, 0.999))
        true_tail_rate = float(np.mean(scores > thr_tail))

        # OOF cooldown inclusion: 100% of Top-15% hard bg, 5% of bulk bg
        pi = np.where(scores >= thr_top15, 1.0, 0.05)
        keep = rng.random(n_pop) < pi
        w_ht = 1.0 / pi[keep]
        ind_tail = (scores[keep] > thr_tail).astype(np.float64)

        est_pop = float(np.sum(w_ht))
        rel_pop_err = abs(est_pop - n_pop) / n_pop
        est_tail_rate = float(np.sum(w_ht * ind_tail) / est_pop)
        kish_neff = float((np.sum(w_ht) ** 2) / np.sum(w_ht ** 2))

        self.assertLess(rel_pop_err, 0.015, f"HT population total biased: rel_err={rel_pop_err:.4f}")
        self.assertAlmostEqual(est_tail_rate, true_tail_rate, delta=1e-4)
        # In the pi=1.0 tail, HT sum equals exact count of tail events
        self.assertAlmostEqual(float(np.sum(w_ht * ind_tail)), float(np.sum(scores > thr_tail)), delta=1e-6)
        self.assertGreater(kish_neff, 10_000.0)

    def test_k5_oof_zero_overlap_assertion(self) -> None:
        """K=5 chunk-modulo r_mod20 in 0..9 OOF split must have strictly 0 overlap and full partition."""
        gen_fn = getattr(dp_mod, "generate_k5_chunk_modulo_oof_splits", None) or getattr(
            dp_mod, "build_k5_oof_splits", None
        )
        self.assertIsNotNone(
            gen_fn,
            "Expected data_pipeline to expose 'generate_k5_chunk_modulo_oof_splits' or 'build_k5_oof_splits'",
        )
        # Create realistic chunk IDs spanning 0..199 (only r_mod20 in 0..9 belong to Dev-Train)
        dev_train_chunks = [c for c in range(200) if (c % 20) in range(10)]
        folds = gen_fn(dev_train_chunks)
        self.assertEqual(len(folds), 5, f"Expected exactly 5 OOF folds, got {len(folds)}")

        all_val_chunks: set[int] = set()
        expected_mod_pairs = [{0, 1}, {2, 3}, {4, 5}, {6, 7}, {8, 9}]
        seen_mod_pairs: list[set[int]] = []

        for k, fold in enumerate(folds):
            if isinstance(fold, dict):
                train_c = set(fold["train_chunks"])
                val_c = set(fold["val_chunks"])
            else:
                train_c, val_c = set(fold[0]), set(fold[1])

            overlap = train_c & val_c
            self.assertEqual(len(overlap), 0, f"Fold {k} has non-zero train/val overlap: {len(overlap)}")
            self.assertEqual(len(all_val_chunks & val_c), 0, f"Fold {k} val chunks overlap another val fold!")
            # Zero contamination from r >= 10
            self.assertTrue(all((c % 20) < 10 for c in train_c | val_c), "Contamination from r >= 10 detected!")
            seen_mod_pairs.append({c % 20 for c in val_c})
            all_val_chunks.update(val_c)

        self.assertEqual(all_val_chunks, set(dev_train_chunks), "OOF val folds do not partition all Dev-Train chunks!")
        for pair in expected_mod_pairs:
            self.assertIn(pair, seen_mod_pairs, f"Expected modulo fold pair {pair} missing from {seen_mod_pairs}")

    def test_single_event_iid_invariance(self) -> None:
        """Outputs must be strictly invariant (<= 1e-5) across batch permutations and B=1 vs B=8."""
        torch.manual_seed(802)
        cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            dropout=0.0,
        )
        model = PinpointGen6UnifiedNet(cfg)
        model.eval()

        B = 8
        events = [_make_single_event_dict(i, seed=802) for i in range(B)]
        batch_full = _collate_events(events)

        perm = [5, 2, 7, 0, 4, 1, 6, 3]
        inv_perm = [0] * B
        for new_i, old_i in enumerate(perm):
            inv_perm[old_i] = new_i
        batch_perm = _collate_events([events[i] for i in perm])

        with torch.no_grad():
            out_full = model(batch_full)
            out_perm = model(batch_perm)
            out_singles = [model(_collate_events([ev])) for ev in events]

        keys_to_check = ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm")
        for key in keys_to_check:
            # 1. Batch permutation invariance
            # Note: v_pv_mm has |z| ~ 2950 mm where 1 FP32 ULP = 2.44e-4 mm (and 120*tanh(raw/6) amplifies x/y ULP);
            # allow 5e-4 mm on v_pv_mm matching B=1 tolerance below, keeping strict 1e-5 on all other heads.
            perm_tol = 5e-4 if key == "v_pv_mm" else 1e-5
            reordered = out_perm[key][inv_perm]
            perm_diff = float((out_full[key] - reordered).abs().max().cpu())
            self.assertLessEqual(
                perm_diff,
                perm_tol,
                f"Batch-order i.i.d. violation on '{key}': max_diff={perm_diff:.3e} > {perm_tol}",
            )

            # 2. B=1 vs B=8 invariance
            # Note: v_pv_mm has |z| ~ 2950 mm where 1 FP32 ULP = 2^(11-23) = 2.44140625e-4 mm;
            # allow 5e-4 mm (~2 FP32 ULPs) on v_pv_mm for BLAS sgemv (B=1) vs sgemm (B=8),
            # keeping strict 1e-5 on logits7, probs4, s_tau, and scale_pv_mm.
            b1_tol = 5e-4 if key == "v_pv_mm" else 1e-5
            stacked_b1 = torch.cat([o[key] for o in out_singles], dim=0)
            b1_diff = float((out_full[key] - stacked_b1).abs().max().cpu())
            self.assertLessEqual(
                b1_diff,
                b1_tol,
                f"B=1 vs B=8 i.i.d. violation on '{key}': max_diff={b1_diff:.3e} > {b1_tol}",
            )

    def test_stage2_zero_main_head_drift(self) -> None:
        """Optimizing SpectralTailHydraLoRAWrapper for 20 steps MUST leave Stage-1 main heads at 0.0000 drift."""
        torch.manual_seed(803)
        cfg = Gen6Config(
            tier="small_11m_fullpix",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            dropout=0.0,
        )
        stage1 = PinpointGen6UnifiedNet(cfg)
        stage1.eval()

        events = [_make_single_event_dict(i, seed=803) for i in range(4)]
        batch = _collate_events(events)

        # Snapshot Stage-1 reference outputs, parameter checksums & buffer checksums
        with torch.no_grad():
            ref_out = {k: v.clone() for k, v in stage1(batch).items() if isinstance(v, torch.Tensor)}
            ref_w0 = {name: p.detach().clone() for name, p in stage1.named_parameters()}
            ref_bufs = {name: b.detach().clone() for name, b in stage1.named_buffers()}

        wrapper = SpectralTailHydraLoRAWrapper(stage1, rank=16, max_spectral_norm=0.25, n_top_blocks=4)

        # Verify ALL Stage-1 base parameters are strictly frozen
        for name, p in stage1.named_parameters():
            self.assertFalse(p.requires_grad, f"Stage-1 parameter '{name}' was NOT frozen by HydraLoRA wrapper!")

        # Initial s_np must equal s_tau (zero-init B_m -> zero initial perturbation;
        # allow <=5e-6 for multi-threaded OpenBLAS FP32 reduction order; exact 0.0 under OPENBLAS_NUM_THREADS=1)
        wrapper.eval()
        with torch.no_grad():
            init_out = wrapper(batch)
            init_tail_diff = float((init_out["s_np"] - ref_out["s_tau"]).abs().max().cpu())
            self.assertLessEqual(init_tail_diff, 5e-6, f"Zero-init B_m violated: initial |s_np - s_tau|={init_tail_diff}")

        # Train ONLY the Stage-2 HydraLoRA parameters for 20 steps on a real target for s_np
        trainable = [p for p in wrapper.parameters() if p.requires_grad]
        self.assertGreater(len(trainable), 0, "SpectralTailHydraLoRAWrapper has zero trainable parameters!")
        opt = torch.optim.AdamW(trainable, lr=5e-3)
        y_tail = torch.tensor([1.0, 0.0, 1.0, 0.0], dtype=torch.float32)

        wrapper.train()
        for _ in range(20):
            opt.zero_grad(set_to_none=True)
            out_step = wrapper(batch)
            loss_tail = F.binary_cross_entropy_with_logits(out_step["s_np"], y_tail)
            self.assertTrue(torch.isfinite(loss_tail))
            loss_tail.backward()
            opt.step()

        wrapper.eval()
        with torch.no_grad():
            after_out = wrapper(batch)

        # 1. Tail score s_np MUST actually have updated (proving the optimizer did real work)
        s_np_change = float((after_out["s_np"] - init_out["s_np"]).abs().max().cpu())
        self.assertGreater(
            s_np_change,
            1e-4,
            f"Stage-2 HydraLoRA failed to update s_np over 20 steps: delta={s_np_change:.3e}",
        )

        # 2. Provable 0.0000 drift on ALL Stage-1 main heads & PV/SV outputs!
        # (Allow <=1.5e-5 [5e-4 for |z|~2950 mm v_pv_mm] only for multi-threaded OpenBLAS FP32 reduction non-associativity;
        #  exact 0.0 under OPENBLAS_NUM_THREADS=1, paired with strict bit-for-bit torch.equal on EVERY Stage-1 weight & buffer below.)
        for key in ("logits7", "probs4", "s_tau", "v_pv_mm", "scale_pv_mm", "v_sv_mm"):
            if key in ref_out and key in after_out:
                drift = float((after_out[key] - ref_out[key]).abs().max().cpu())
                drift_tol = 5e-4 if key in ("v_pv_mm", "v_sv_mm") else 1.5e-5
                self.assertLessEqual(
                    drift,
                    drift_tol,
                    f"Stage-2 SpectralTailHydraLoRA drifted immutable Stage-1 '{key}': max_diff={drift}",
                )

        # 3. Stage-1 base weights W0 AND all buffers bit-identical (strict 0.0)
        for name, p in stage1.named_parameters():
            self.assertTrue(
                torch.equal(p.detach(), ref_w0[name]),
                f"Stage-1 weight '{name}' mutated during Stage-2: diff={(p.detach() - ref_w0[name]).abs().max().item()}",
            )
        for name, b in stage1.named_buffers():
            self.assertTrue(
                torch.equal(b.detach(), ref_bufs[name]),
                f"Stage-1 buffer '{name}' mutated during Stage-2!",
            )

    def test_hydralora_forward_from_cached_trunk_preserves_shifted_stau_nuisance(self) -> None:
        """Gate-0 regression (#125): forward_from_cached_trunk() must preserve shifted s_tau(x^(+-k)) matching end-to-end."""
        from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer

        torch.manual_seed(804)
        cfg = Gen6Config(
            tier="small_8m_centroid",
            d_si=128,
            d_cal=128,
            d_fuse=256,
            enable_torch_compile=False,
            dropout=0.0,
        )
        stage1 = PinpointGen6UnifiedNet(cfg)
        stage1.eval()
        wrapper = SpectralTailHydraLoRAWrapper(stage1, rank=16, max_spectral_norm=0.25, n_top_blocks=4)
        wrapper.eval()

        dig = DifferentiablePinpointDigitizer()
        events = [_make_single_event_dict(i, seed=804) for i in range(4)]
        batch = _collate_events(events)
        # Non-zero calorimeter escale nuisance shift (index 2)
        nu_shifts = torch.zeros((1, 6), dtype=torch.float32)
        nu_shifts[0, 2] = 1.0  # +1 sigma escale

        cache = wrapper.precompute_frozen_trunk_cache(
            [batch],
            digitizer=dig,
            nu_det_shifts=nu_shifts,
        )
        self.assertIn("s_tau_nuis_pm", cache, "precompute_frozen_trunk_cache must store s_tau_nuis_pm!")

        with torch.no_grad():
            cached_out = wrapper.forward_from_cached_trunk(
                cache["h_l0_nominal"],
                cache["s_tau_frozen"],
                cache["regime_obs_id"],
                h_l0_nuis_pm=cache["h_l0_nuis_pm"],
                s_tau_nuis_pm=cache["s_tau_nuis_pm"],
            )
            # Compare against explicit end-to-end forward on b_plus and b_minus
            sh = nu_shifts[0].unsqueeze(0).expand(4, -1)
            out_p = wrapper(dig(batch, nu_det=sh, eval_canonical=True))
            out_m = wrapper(dig(batch, nu_det=-sh, eval_canonical=True))
            e2e_delta = 0.5 * (out_p["s_np"] - out_m["s_np"])

        cached_delta = cached_out["delta_g_nuis"][:, 0]
        self.assertGreater(
            float(e2e_delta.abs().max().cpu()),
            1e-5,
            "Test setup: end-to-end nuisance shift on s_np was unexpectedly zero!",
        )
        max_err = float((cached_delta - e2e_delta).abs().max().cpu())
        self.assertLess(
            max_err,
            1e-4,
            f"forward_from_cached_trunk dropped shifted s_tau(x^(+-k)): max_err={max_err:.3e} "
            f"(cached={cached_delta.tolist()} vs e2e={e2e_delta.tolist()})",
        )


if __name__ == "__main__":
    unittest.main()
