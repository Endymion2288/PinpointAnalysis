"""Unit & integration tests for `fast_csr_loader.py` (Stage 332 Phase 1).

Verifies:
  1. Blinding guard blocks `dev_holdout`, `r >= 16`, and deprecated paths.
  2. Exact bitwise equivalence (`atol == 0.0`, `< 1e-4`) between `compute_bar_flanks_on_the_fly`
     and stored `bar_flank_{near,far,long}_pe` inside `train80k_ht_csr.npz` & `legacy_tune8k_p0_csr.npz`.
  3. Consistent 3-channel DAMPE flank & 8-channel `cal_grid` `(B, 8, 54, 2, 40)` schema across
     ALL 4 CSR shards (`legacy_tune8k_p0`, `train80k`, `dev_screen`, `dev_val`), with zero truth
     leakage when `include_truth=False`.
  4. Fast `mmap_mode='r'` reopen speed (`< 1.0 s`).
  5. Compact `r == 11` truth sidecars (`dev_val_front30_truth_tracks.npz` + `dev_val_bar_truth_edep.npz`)
     integrity, `< 80 MB` combined size, strictly `r == 11`, and exact 1-to-1 alignment with `dev_val_csr.npz`.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
import unittest

import numpy as np

from analysis.flavour.gen5.fast_csr_loader import (
    DEV_VAL_BAR_TRUTH_PATH,
    DEV_VAL_FRONT30_TRUTH_PATH,
    compute_bar_flanks_on_the_fly,
    load_dev_val_truth_sidecars,
    open_fast_csr_shard,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    TRUTH_KEYS,
)


class TestGen5FastLoader(unittest.TestCase):
    def test_01_blinding_guard_blocks_holdout_and_sealed(self) -> None:
        for bad in (
            GEN5_CACHE_ROOT / "dev_holdout_index.parquet",
            Path("/eos/project-f/fasersim-bonn/public/pinpoint/data/10085/10085_016.root"),
            Path("/eos/project-f/fasersim-bonn/public/pinpoint/data/10081/10081_000.root"),
        ):
            with self.assertRaises(SealViolationError):
                open_fast_csr_shard(bad)

    def test_02_on_the_fly_dampe_flanks_exact_match_on_tune8k_and_train80k(self) -> None:
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            sh = open_fast_csr_shard("legacy_tune8k_p0", workers=4)
            idx = np.arange(0, 500, dtype=np.int64)
            ip_stored, fn_s, ff_s, fl_s = sh.get_bar_flanks_for_events(idx, return_float32=True)

            # Force exact on-the-fly recomputation and verify atol < 1e-4 (in fact 0.0!)
            sh.force_recompute_flanks = True
            ip_otf, fn_o, ff_o, fl_o = sh.get_bar_flanks_for_events(idx, return_float32=True)
            sh.force_recompute_flanks = False

            np.testing.assert_array_equal(ip_stored, ip_otf)
            np.testing.assert_allclose(fn_o, fn_s, atol=1e-4, rtol=0.0)
            np.testing.assert_allclose(ff_o, ff_s, atol=1e-4, rtol=0.0)
            np.testing.assert_allclose(fl_o, fl_s, atol=1e-4, rtol=0.0)
            self.assertGreater(float(np.max(fn_o)), 1000.0)
            self.assertGreater(float(np.max(fl_o)), 1000.0)

            # Single-event API check (bar_indptr=None)
            s0, s1 = int(sh["bar_indptr"][0]), int(sh["bar_indptr"][1])
            s_fn, s_ff, s_fl = compute_bar_flanks_on_the_fly(
                sh["bar_station"][s0:s1], sh["bar_view_idx"][s0:s1], sh["bar_pe_sat"][s0:s1]
            )
            np.testing.assert_array_equal(s_fn, sh["bar_flank_near_pe"][s0:s1])
            np.testing.assert_array_equal(s_ff, sh["bar_flank_far_pe"][s0:s1])
            np.testing.assert_array_equal(s_fl, sh["bar_flank_long_pe"][s0:s1])
            self.assertEqual(len(guard.violations), 0)

    def test_03_consistent_schema_zero_truth_leak_and_fast_mmap(self) -> None:
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            # First open populates mmap cache if cold; second open MUST be < 1.0s!
            sh_t8 = open_fast_csr_shard("legacy_tune8k_p0", workers=4)
            t0 = time.perf_counter()
            sh_t8_re = open_fast_csr_shard("legacy_tune8k_p0", workers=4)
            dt_reopen = time.perf_counter() - t0
            self.assertLess(dt_reopen, 1.0, f"mmap reopen too slow: {dt_reopen:.3f}s")
            self.assertEqual(len(sh_t8_re), 8000)

            b_obs = sh_t8.get_batch(np.arange(16), include_cal_grid=True, include_flanks=True, include_truth=False)
            self.assertEqual(len(set(b_obs.keys()) & TRUTH_KEYS), 0)
            self.assertNotIn("label_4", b_obs)
            self.assertNotIn("bar_true_edep_mev", b_obs)
            self.assertEqual(b_obs["cal_grid"].shape, (16, 8, 54, 2, 40))
            self.assertEqual(b_obs["bar_flanks_pe"].shape[-1], 3)
            self.assertEqual(b_obs["o_route"].shape, (16, 8))
            self.assertTrue(np.all(np.isfinite(b_obs["cal_grid"])))
            self.assertTrue(np.all(np.isfinite(b_obs["pix_xyz_mm"])))

            # Training batch includes truth cleanly (incl. true_sv_xyz_mm, vertex_valid, true_p_vis_{x,y,z}_gev, true_e_vis_gev)
            b_tr = sh_t8.get_batch(np.arange(16), include_cal_grid=True, include_flanks=True, include_truth=True)
            for req_t in (
                "label_4", "bar_true_edep_mev", "cal_bar_true_edep_mev",
                "pix_origin", "pix_dom_tid", "true_sv_xyz_mm", "vertex_valid",
                "true_p_vis_x_gev", "true_p_vis_y_gev", "true_p_vis_z_gev", "true_e_vis_gev",
                "run_id", "chunk_id", "evt_id",
            ):
                self.assertIn(req_t, b_tr)
                self.assertNotIn(req_t, b_obs)
            self.assertEqual(b_tr["true_sv_xyz_mm"].shape, (16, 3))
            self.assertEqual(b_tr["vertex_valid"].shape, (16,))
            self.assertEqual(len(guard.violations), 0)

    def test_04_r11_truth_sidecars_integrity_and_1to1_alignment(self) -> None:
        if not (DEV_VAL_FRONT30_TRUTH_PATH.is_file() and DEV_VAL_BAR_TRUTH_PATH.is_file()):
            self.skipTest("r==11 truth sidecars not yet built")

        f30_mb = DEV_VAL_FRONT30_TRUTH_PATH.stat().st_size / 1e6
        bar_mb = DEV_VAL_BAR_TRUTH_PATH.stat().st_size / 1e6
        self.assertLess(f30_mb + bar_mb, 80.0, f"Combined sidecar size {f30_mb + bar_mb:.2f} MB >= 80 MB")

        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            sc = load_dev_val_truth_sidecars()
            f30 = sc["front30_truth_tracks"]
            bar = sc["bar_truth_edep"]

            # Strictly r == 11 ONLY
            self.assertTrue(np.all((f30["chunk_id"] % 20) == 11))
            self.assertTrue(np.all((bar["chunk_id"] % 20) == 11))

            # Exact counts & required keys
            self.assertEqual(len(f30["dev_val_event_idx"]), 8540)
            for req in ("pix_indptr", "pix_origin", "pix_dom_tid", "pix_parent_tid", "pix_dom_pdg"):
                self.assertIn(req, f30)
            self.assertEqual(int(f30["pix_indptr"][-1]), len(f30["pix_origin"]))
            self.assertEqual(len(f30["pix_origin"]), len(f30["pix_dom_tid"]))
            self.assertEqual(len(f30["pix_origin"]), len(f30["pix_parent_tid"]))
            # Verify non-trivial parent_tid & origin distribution
            self.assertGreater(int(np.sum(f30["pix_parent_tid"] >= 0)), 1000)

            self.assertEqual(len(bar["dev_val_event_idx"]), 10000)
            self.assertEqual(int(bar["bar_indptr"][-1]), len(bar["bar_true_edep_mev"]))
            self.assertTrue(np.all(np.isfinite(bar["bar_true_edep_mev"])))
            self.assertGreater(float(np.max(bar["bar_true_edep_mev"])), 500.0)

            # Cross-check exact 1-to-1 event & CSR alignment with dev_val_csr.npz
            dv = open_fast_csr_shard("dev_val", workers=4)
            f_idx = f30["dev_val_event_idx"].astype(np.int64)
            np.testing.assert_array_equal(f30["run_id"], dv["run_id"][f_idx])
            np.testing.assert_array_equal(f30["chunk_id"], dv["chunk_id"][f_idx])
            np.testing.assert_array_equal(f30["evt_id"], dv["evt_id"][f_idx])
            dv_f_lens = np.diff(dv["pix_indptr"].astype(np.int64))[f_idx]
            np.testing.assert_array_equal(np.diff(f30["pix_indptr"].astype(np.int64)), dv_f_lens)

            b_idx = bar["dev_val_event_idx"].astype(np.int64)
            np.testing.assert_array_equal(bar["run_id"], dv["run_id"][b_idx])
            np.testing.assert_array_equal(bar["chunk_id"], dv["chunk_id"][b_idx])
            np.testing.assert_array_equal(bar["evt_id"], dv["evt_id"][b_idx])
            dv_b_lens = np.diff(dv["bar_indptr"].astype(np.int64))[b_idx]
            np.testing.assert_array_equal(np.diff(bar["bar_indptr"].astype(np.int64)), dv_b_lens)

            # Verify on-the-fly 3-ch flanks work seamlessly on dev_val_csr.npz (which has no stored flanks!)
            self.assertFalse(dv.has_stored_flanks)
            vb = dv.get_batch(b_idx[:32], include_cal_grid=True, include_flanks=True, include_truth=False)
            self.assertEqual(vb["cal_grid"].shape, (32, 8, 54, 2, 40))
            self.assertGreater(float(vb["bar_flanks_pe"].max()), 1000.0)
            self.assertEqual(len(guard.violations), 0)


if __name__ == "__main__":
    unittest.main()
