"""Unit tests for Gen5 SealAuditGuard, 6-tier r=0..15 split governance, and HT math."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from analysis.flavour.gen5.seal_and_splits import (
    BG_PROCESS_NAMES,
    GEN5_SPLIT_TIERS,
    PURE_OBS_KEYS,
    TRUTH_KEYS,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    assert_unsealed_split_tier,
    compute_ht_weights,
    ht_weighted_rate_and_var,
    kish_neff,
    parse_mc8588_chunk_id,
    split_tier_for_chunk,
    validate_ht_unbiasedness,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)


class TestGen5SealAndSplits(unittest.TestCase):
    def test_pure_obs_and_truth_keys_disjoint(self) -> None:
        self.assertEqual(PURE_OBS_KEYS.intersection(TRUTH_KEYS), frozenset())
        self.assertEqual(len(BG_PROCESS_NAMES), 5)

    def test_six_tier_split_registry_complete_and_disjoint(self) -> None:
        seen: set[int] = set()
        for tier, mods in GEN5_SPLIT_TIERS.items():
            self.assertTrue(len(mods) > 0, tier)
            self.assertEqual(seen.intersection(mods), set())
            seen.update(mods)
        self.assertEqual(seen, set(range(16)))
        self.assertEqual(split_tier_for_chunk(0), "dev_train")
        self.assertEqual(split_tier_for_chunk(29), "dev_train")
        self.assertEqual(split_tier_for_chunk(10), "dev_screen")
        self.assertEqual(split_tier_for_chunk(11), "dev_val")
        self.assertEqual(split_tier_for_chunk(12), "legacy_reg")
        self.assertEqual(split_tier_for_chunk(13), "legacy_reg")
        self.assertEqual(split_tier_for_chunk(14), "pure_ssl")
        self.assertEqual(split_tier_for_chunk(15), "dev_holdout")

    def test_sealed_chunks_and_deprecated_paths_blocked(self) -> None:
        for r in (16, 17, 18, 19, 36, 99):
            with self.assertRaises(SealViolationError):
                split_tier_for_chunk(r)
            with self.assertRaises(SealViolationError):
                assert_unsealed_mc8588_path(f"/eos/project-f/fasersim-bonn/public/pinpoint/data/10087/10087_{r:03d}.root")

        forbidden_paths = [
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10081/10081_000.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/v6_clean_v3/shards/000/a.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/l2_ssl_300k/cache.pkl",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/shards/125/confirm.parquet",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/sealed_truth_meta/meta.json",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/cal_a/eval.json",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/cut_b/eval.json",
        ]
        for p in forbidden_paths:
            with self.assertRaises(SealViolationError, msg=f"Failed to block {p}"):
                assert_unsealed_mc8588_path(p)

    def test_untouched_dev_holdout_lock_enforced(self) -> None:
        p15 = "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_015.root"
        with self.assertRaises(SealViolationError):
            assert_unsealed_mc8588_path(p15)
        with self.assertRaises(SealViolationError):
            assert_unsealed_split_tier("dev_holdout")
        with self.assertRaises(SealViolationError):
            assert_unsealed_mc8588_path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/cache/dev_holdout_index.parquet")

        # Explicitly unlocked ONLY when allow_untouched_holdout=True (still blocks r>=16!)
        self.assertEqual(assert_unsealed_split_tier("dev_holdout", allow_untouched_holdout=True), "dev_holdout")
        assert_unsealed_mc8588_path(p15, allow_untouched_holdout=True)
        with self.assertRaises(SealViolationError):
            assert_unsealed_mc8588_path(
                "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_016.root",
                allow_untouched_holdout=True,
            )

    def test_runtime_audit_guard_blocks_sealed_open(self) -> None:
        with Gen5SealAuditGuard() as guard:
            with self.assertRaises(SealViolationError):
                open("/eos/project-f/fasersim-bonn/public/pinpoint/data/10086/10086_016.root", "rb")
            self.assertGreaterEqual(len(guard.violations), 1)

    def test_parse_chunk_id(self) -> None:
        self.assertEqual(parse_mc8588_chunk_id("10085_000.root"), (10085, 0))
        self.assertEqual(parse_mc8588_chunk_id("/data/10088/10088_045.root"), (10088, 45))
        self.assertIsNone(parse_mc8588_chunk_id("/tmp/geometry_mc8588.json"))

    def test_ht_weights_unbiasedness_and_kish_neff(self) -> None:
        # Simulate exact Pass-2 hard-negative pool: 100% of Top-5% (pi=1.0) + 5% of bulk (pi=0.05)
        rng = np.random.default_rng(42)
        n_pop = 200_000
        scores = rng.normal(size=n_pop)
        thr_top5 = float(np.quantile(scores, 0.95))
        thr_01 = float(np.quantile(scores, 0.999))
        true_fpr = float(np.mean(scores > thr_01))

        pi = np.where(scores >= thr_top5, 1.0, 0.05)
        keep = rng.random(n_pop) < pi
        w_ht = compute_ht_weights(pi[keep])
        ind = (scores[keep] > thr_01).astype(np.float64)

        closure = validate_ht_unbiasedness(w_ht, float(n_pop), rtol=0.02)
        self.assertTrue(closure["passed"])
        stats = ht_weighted_rate_and_var(ind, w_ht)
        self.assertAlmostEqual(stats["rate"], true_fpr, delta=1e-4)
        # Inside the tail, every event has pi=1.0 -> N_eff_pass == exact count!
        self.assertAlmostEqual(stats["n_eff_pass"], float(np.sum(ind)), delta=1e-6)
        self.assertAlmostEqual(kish_neff(np.ones(100)), 100.0, delta=1e-9)

    def test_gate_a_truth_and_iid_invariance_helpers(self) -> None:
        batch = {
            "global_obs_feat": torch.randn(8, 6),
            "vertex_xyz_mm": torch.randn(8, 3),
            "label_4": torch.randint(0, 4, (8,)),
        }
        good_fn = lambda b: b["global_obs_feat"] * 2.0 + 1.0
        res_t = verify_gen5_truth_invariance(good_fn, batch, atol=0.0)
        res_i = verify_single_event_iid_invariance(good_fn, batch, atol=1e-6)
        self.assertTrue(res_t["passed"])
        self.assertEqual(res_t["max_abs_diff"], 0.0)
        self.assertTrue(res_i["passed"])

        # Leaky function must fail Gate-A
        leaky_fn = lambda b: b["global_obs_feat"] + b.get("vertex_xyz_mm", torch.zeros(8, 3)).mean(dim=-1, keepdim=True)
        with self.assertRaises(AssertionError):
            verify_gen5_truth_invariance(leaky_fn, batch, atol=0.0)

        # Batch-quantile function must fail single-event i.i.d. gate
        batch_dep_fn = lambda b: b["global_obs_feat"] - b["global_obs_feat"].mean(dim=0, keepdim=True)
        with self.assertRaises(AssertionError):
            verify_single_event_iid_invariance(batch_dep_fn, batch, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
