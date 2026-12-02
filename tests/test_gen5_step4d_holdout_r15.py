"""Mandatory Pre-Unblinding Unit Tests for Pinpoint-Gen5 Stage 337 (Step 4D: Dev-Holdout r == 15).

Implements ALL 4 mandatory `stage337_step4d_holdout_protocol.md` §4 tests (`T1-T4`) strictly with
ZERO reads of real `r == 15` files (`dev_holdout_index.parquet`, `dev_holdout_csr.npz`, or `r == 15` ROOT):
  1. `test_01_two_key_interlock_and_manifest_tamper_resistance` (`T1`)
  2. `test_02_permanent_seal_and_blinding_boundary` (`T2`)
  3. `test_03_bit_exact_dev_val_r11_zero_refit_reproduction` (`T3`)
  4. `test_04_synthetic_r15_chunk_modulus_guard_and_zero_frozen_diff` (`T4`)
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
import unittest

import numpy as np
import torch

from analysis.flavour.gen5.phase3.rn_la_and_stage2 import (
    PHASE3_RUNS_DIR,
    Phase3CSRLoader,
    load_phase3_shard_context,
)
from analysis.flavour.gen5.phase3.run_phase3_e4_scaling import _load_preds_dict_from_npz
from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import PHASE4_RUNS_DIR
from analysis.flavour.gen5.phase5.models_phase5 import reload_phase5_checkpoint_model
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import (
    PHASE5_RUNS_DIR,
    _locate_run_entry,
)
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    SealViolationError,
    assert_unsealed_mc8588_path,
    verify_gen5_truth_invariance,
)
from analysis.flavour.gen5.step4d_holdout.evaluate_holdout_r15 import (
    LOCKED_DEV_VAL_G_CAL_HASH,
    LOCKED_STAGE336_MANIFEST_PATH,
    LOCKED_STAGE336_MANIFEST_SHA256,
    enforce_two_key_holdout_interlock,
    parse_args as eval_parse_args,
    run_frozen_manifest_evaluation,
    run_step4d_holdout_r15_cli,
)
from analysis.flavour.gen5.step4d_holdout.holdout_io import (
    EXPECTED_STAGE336_MANIFEST_SHA256,
    STAGE336_FREEZE_MANIFEST_PATH,
    HoldoutFastCSRShard,
    enforce_step4d_two_key_interlock,
    load_holdout_shard_context,
)
from analysis.flavour.gen5.step4d_holdout.pack_holdout_r15_csr import (
    main as pack_main,
    pack_dev_holdout_r15_csr,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
FROZEN_STAGE331_336_PATHS: tuple[str, ...] = (
    "src/analysis/flavour/gen5/seal_and_splits.py",
    "src/analysis/flavour/gen5/fast_csr_loader.py",
    "src/analysis/flavour/gen5/build_csr_cache_rdf.py",
    "src/analysis/flavour/gen5/nsbi_atlas.py",
    "src/analysis/flavour/gen5/eval_scorecard.py",
    "src/analysis/flavour/gen5/phase1_multimodal_3d.py",
    "src/analysis/flavour/gen5/phase2",
    "src/analysis/flavour/gen5/phase3",
    "src/analysis/flavour/gen5/phase4",
    "src/analysis/flavour/gen5/phase5",
)


def _write_minimal_synthetic_csr_npz(
    path: Path,
    chunk_ids: list[int],
    r_mod20s: list[int] | None = None,
) -> Path:
    """Create a tiny valid Gen5 CSR `.npz` strictly in `tempfile` for modulus & truth-leak unit testing."""
    n = len(chunk_ids)
    cids = np.asarray(chunk_ids, dtype=np.int64)
    rmods = np.asarray(r_mod20s, dtype=np.int64) if r_mod20s is not None else (cids % 20)
    # 1 pixel hit, 1 bar hit, 1 spec hit per event so FastCSRShard.extract_batch exercises all code paths cleanly
    ind = np.arange(n + 1, dtype=np.uint32)
    arrays: dict[str, np.ndarray] = {
        "run_id": np.full(n, 10085, dtype=np.int32),
        "chunk_id": cids.astype(np.int32),
        "evt_id": np.arange(n, dtype=np.int32),
        "r_mod20": rmods.astype(np.int8),
        "label_4": np.array([i % 4 for i in range(n)], dtype=np.int8),
        "charm_flag": np.zeros(n, dtype=np.int8),
        "is_w184": np.ones(n, dtype=np.int8),
        "regime_obs_id": np.zeros(n, dtype=np.int8),
        "has_front30_obs": np.ones(n, dtype=np.int8),
        "has_interm150_obs": np.zeros(n, dtype=np.int8),
        "has_scintonly_obs": np.zeros(n, dtype=np.int8),
        "has_inbore_muon_obs": np.zeros(n, dtype=np.int8),
        "first_scint_station": np.zeros(n, dtype=np.int16),
        "first_si_plane": np.zeros(n, dtype=np.int16),
        "n_coinc_front_si_planes": np.full(n, 4, dtype=np.int16),
        "n_raw_clusters": np.ones(n, dtype=np.int32),
        "n_kept_clusters": np.ones(n, dtype=np.int32),
        "n_active_bars": np.ones(n, dtype=np.int32),
        "n_sat_bars": np.zeros(n, dtype=np.int32),
        "n_inbore_hits": np.zeros(n, dtype=np.int32),
        "n_nonbore_hits": np.zeros(n, dtype=np.int32),
        "n_inbore_tracks": np.zeros(n, dtype=np.int32),
        "o_route": np.tile(np.array([[1.0, 0.0, 0.0, 0.0, 0.2, 0.1, 0.0, 0.0]], dtype=np.float32), (n, 1)),
        "ht_weight": np.ones(n, dtype=np.float32),
        "inclusion_prob": np.ones(n, dtype=np.float32),
        "vertex_xyz_mm": np.zeros((n, 3), dtype=np.float32),
        "vertex_valid": np.ones(n, dtype=np.bool_),
        "e_nu_true_gev": np.full(n, 350.0, dtype=np.float32),
        "scint_pe_sum": np.full(n, 1200.0, dtype=np.float32),
        "scint_front_pe_sum": np.full(n, 400.0, dtype=np.float32),
        "scint_tobit_mev_sum": np.full(n, 120.0, dtype=np.float32),
        "cal_start_x_mm": np.zeros(n, dtype=np.float32),
        "cal_start_y_mm": np.zeros(n, dtype=np.float32),
        "cal_start_z_mm": np.full(n, 100.0, dtype=np.float32),
        "pix_double_mip_frac": np.zeros(n, dtype=np.float32),
        "pix_indptr": ind,
        "pix_plane": np.zeros(n, dtype=np.uint8),
        "pix_row_q": np.full(n, 100, dtype=np.uint16),
        "pix_col_q": np.full(n, 100, dtype=np.uint16),
        "pix_edep_mip": np.ones(n, dtype=np.float32),
        "pix_n_pix": np.ones(n, dtype=np.uint16),
        "bar_indptr": ind,
        "bar_station": np.zeros(n, dtype=np.uint8),
        "bar_view_idx": np.full(n, 10, dtype=np.uint8),
        "bar_pe_sat": np.full(n, 150.0, dtype=np.float32),
        "bar_time_ns": np.full(n, 2.5, dtype=np.float32),
        "spec_indptr": ind,
        "spec_station": np.zeros(n, dtype=np.uint8),
        "spec_zone": np.zeros(n, dtype=np.int8),
        "spec_x_mm": np.zeros(n, dtype=np.float32),
        "spec_y_mm": np.zeros(n, dtype=np.float32),
        "has_os_dimuon": np.zeros(n, dtype=np.int8),
        "lead_inbore_p_gev": np.zeros(n, dtype=np.float32),
        "lead_inbore_qp": np.zeros(n, dtype=np.float32),
        "dimuon_p_sum_gev": np.zeros(n, dtype=np.float32),
    }
    np.savez(path, **arrays)
    return path


class TestGen5Step4DHoldoutR15(unittest.TestCase):
    """Mandatory Stage 337 (Step 4D) pre-unblinding unit test gate (`T1-T4`, ZERO reads of real `r == 15`)."""

    # ------------------------------------------------------------------
    # T1: Two-Key Anti-Accident Interlock & Manifest Tamper Resistance
    # ------------------------------------------------------------------

    def test_01_two_key_interlock_and_manifest_tamper_resistance(self) -> None:
        """Verify missing human flag raises PermissionError, 1-char manifest tamper raises ValueError, real manifest passes."""
        # 1. Missing human authorization flag MUST raise PermissionError across all entrypoints
        with self.assertRaises(PermissionError):
            enforce_step4d_two_key_interlock(human_authorized=False, check_checkpoint_files=False)
        with self.assertRaises(PermissionError):
            enforce_two_key_holdout_interlock(human_authorized=False, check_checkpoint_files=False)
        with self.assertRaises(PermissionError):
            pack_dev_holdout_r15_csr(human_authorized=False)
        with self.assertRaises(PermissionError):
            pack_main([])
        with self.assertRaises(PermissionError):
            run_step4d_holdout_r15_cli(eval_parse_args([]))

        # 2. Tampering 1 character of a temp copy of Stage 336 freeze manifest MUST fail with ValueError
        raw_manifest = STAGE336_FREEZE_MANIFEST_PATH.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tampered_p = Path(td) / "tampered_manifest.json"
            obj = json.loads(raw_manifest)
            obj["git_branch"] = str(obj["git_branch"]) + "X"
            tampered_p.write_text(json.dumps(obj, indent=2), encoding="utf-8")

            with self.assertRaises(ValueError):
                enforce_step4d_two_key_interlock(
                    human_authorized=True,
                    manifest_path=tampered_p,
                    expected_manifest_sha256=EXPECTED_STAGE336_MANIFEST_SHA256,
                    check_checkpoint_files=False,
                )
            with self.assertRaises(ValueError):
                enforce_two_key_holdout_interlock(
                    manifest_path=tampered_p,
                    human_authorized=True,
                    expected_manifest_sha256=LOCKED_STAGE336_MANIFEST_SHA256,
                    check_checkpoint_files=False,
                )

        # 3. Real immutable Stage 336 freeze manifest passes BOTH interlocks with exact 13/13 SHA256 verification
        m_io, ver_io = enforce_step4d_two_key_interlock(
            human_authorized=True,
            manifest_path=STAGE336_FREEZE_MANIFEST_PATH,
            expected_manifest_sha256=EXPECTED_STAGE336_MANIFEST_SHA256,
            check_checkpoint_files=True,
        )
        m_ev, ver_ev = enforce_two_key_holdout_interlock(
            manifest_path=LOCKED_STAGE336_MANIFEST_PATH,
            human_authorized=True,
            expected_manifest_sha256=LOCKED_STAGE336_MANIFEST_SHA256,
            check_checkpoint_files=True,
        )
        self.assertEqual(m_io["manifest_content_sha256"], EXPECTED_STAGE336_MANIFEST_SHA256)
        self.assertEqual(m_ev["manifest_content_sha256"], LOCKED_STAGE336_MANIFEST_SHA256)
        self.assertEqual(int(ver_io["n_checkpoints_verified"]), 13)
        self.assertEqual(int(ver_ev["n_checkpoints_verified"]), 13)
        print(
            f"[Step4D-T1] Two-Key Interlock & Tamper OK: missing_flag=PermissionError, "
            f"1char_tamper=ValueError, real_manifest={EXPECTED_STAGE336_MANIFEST_SHA256[:16]}... (13/13 ckpts)"
        )

    # ------------------------------------------------------------------
    # T2: Permanent Seal & Blinding Boundary Enforcement
    # ------------------------------------------------------------------

    def test_02_permanent_seal_and_blinding_boundary(self) -> None:
        """Verify Cal-A/Cut-B/Confirm/sealed_truth_meta/10081-10084/v6_clean_v3 stay blocked under allow_untouched_holdout=True."""
        permanently_sealed_paths = (
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085_016.root",   # Cal-A r=16
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10086_037.root",   # Cal-A r=17
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10087_018.root",   # Cut-B r=18
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10088_039.root",   # Cut-B r=19
            "/eos/fake/Cal-A/dev.npz",
            "/eos/fake/Cut-B/dev.npz",
            "/eos/fake/Confirm/dev.npz",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/shards/100/10085_000.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/sealed_truth_meta/truth.parquet",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10081_000.root",
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10084_005.root",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/v6_clean_v3/data.parquet",
        )
        with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
            for bad_p in permanently_sealed_paths:
                with self.assertRaises(SealViolationError, msg=f"Failed to block permanently sealed path: {bad_p}"):
                    assert_unsealed_mc8588_path(bad_p, allow_untouched_holdout=True)
            for bad_r in (16, 17, 18, 19):
                with self.assertRaises(SealViolationError):
                    HoldoutFastCSRShard("/eos/fake/dev_val_csr.npz", expected_r_mod20=bad_r)
            self.assertEqual(len(guard.violations), 0)

        # Under allow_untouched_holdout=False, Dev-Holdout (r == 15) MUST still raise SealViolationError
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard_strict:
            for ho_p in (
                str(GEN5_CACHE_ROOT / "dev_holdout_csr.npz"),
                str(GEN5_CACHE_ROOT / "dev_holdout_index.parquet"),
                "/eos/project-f/fasersim-bonn/public/pinpoint/data/10085_015.root",
            ):
                with self.assertRaises(SealViolationError, msg=f"Strict guard failed to block r==15 path: {ho_p}"):
                    assert_unsealed_mc8588_path(ho_p, allow_untouched_holdout=False)
            self.assertEqual(len(guard_strict.violations), 0)
        print(
            f"[Step4D-T2] Permanent Seal OK: {len(permanently_sealed_paths)}/12 permanent sealed paths blocked "
            "under allow_untouched_holdout=True; r==15 blocked under allow_untouched_holdout=False"
        )

    # ------------------------------------------------------------------
    # T3: Bit-Exact Dev-Val (r == 11) Zero-Refit Reproduction Test
    # ------------------------------------------------------------------

    def test_03_bit_exact_dev_val_r11_zero_refit_reproduction(self) -> None:
        """Verify bit-exact Dev-Val (r==11) unified_g_cal_hash & metric reproduction + live 8-event reload parity."""
        dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            manifest = json.loads(LOCKED_STAGE336_MANIFEST_PATH.read_text(encoding="utf-8"))
            fam_map = manifest["locked_ensemble_spec"]["families"]
            search_dirs = [PHASE5_RUNS_DIR, PHASE4_RUNS_DIR, PHASE3_RUNS_DIR]

            # Load Dev-Screen (r==10) and Dev-Val (r==11 via HoldoutFastCSRShard expected_r_mod20=11!)
            sc_ctx = load_phase3_shard_context("dev_screen")
            va_ctx = load_holdout_shard_context(
                GEN5_CACHE_ROOT / "dev_val_csr.npz",
                workers=8,
                expected_r_mod20=11,
            )

            # Load cached Dev-Val predictions for all 13 locked models (ZERO reads of r == 15!)
            cached_va: dict[str, dict[str, np.ndarray]] = {}
            for tags in fam_map.values():
                for tag in tags:
                    ent = _locate_run_entry(tag, search_dirs)
                    _, vp = _load_preds_dict_from_npz(ent["preds_path"])
                    cached_va[str(tag)] = vp

            res, preds_npz = run_frozen_manifest_evaluation(
                manifest_path=LOCKED_STAGE336_MANIFEST_PATH,
                target_ctx=va_ctx,
                dev_screen_ctx=sc_ctx,
                device=dev,
                split_label="dev_val_r11_t3_repro",
                n_hit_perturb_events=0,
                n_wilks_toys=0,
                n_hermans_draws=0,
                n_boot=20,
                workers=1,
                eval_batch_size=512,
                seed=2026337,
                search_dirs=search_dirs,
                cached_per_model_target_preds=cached_va,
                cached_gate3_stress_out={
                    "stress_summary_table": {},
                    "gate3_shifted_realizations": {},
                    "pixdark_audit": {},
                },
                check_checkpoint_files=True,
            )

            # 1. BIT-EXACT unified_g_cal_hash reproduction against locked Stage 336 freeze manifest!
            nc = res["nsbi_closure"]
            self.assertEqual(
                nc["unified_g_cal_hash"],
                LOCKED_DEV_VAL_G_CAL_HASH,
                f"unified_g_cal_hash mismatch: got {nc['unified_g_cal_hash']}, expected {LOCKED_DEV_VAL_G_CAL_HASH}",
            )

            # 2. Exact Dev-Val (r==11) metric reproduction
            hl = res["ensemble_headline"]
            self.assertAlmostEqual(float(hl["Full_Target_Tau_at_1pct_FPR_pct"]), 21.53, delta=0.02)
            self.assertAlmostEqual(float(hl["Front30_obs_Tau_at_1pct_FPR_pct"]), 29.58, delta=0.02)
            self.assertAlmostEqual(float(hl["Front30_obs_PV_XY_median_mm"]), 0.1878, delta=5e-4)
            self.assertTrue(bool(res["pv_9x9"]["passed_9_of_9"]), f"Expected 9/9 PV pulls PASS, got {res['pv_9x9']}")

            g1 = nc["atlas_5_gates"]["gate1_carl_calibration"]
            g2 = nc["atlas_5_gates"]["gate2_reweighting_closure"]
            self.assertAlmostEqual(float(g1["max_abs_slope_err"]), 0.0468, delta=2e-4)
            self.assertAlmostEqual(float(g2["gate2_raw_mean_chi2_ndof"]), 2.5038, delta=2e-4)
            self.assertAlmostEqual(float(g2["gate2_finite_ncal_adjusted"]), 1.2527, delta=2e-4)

            # Both primary 10-nuis AND pure-manifest 7-nuis Dual Z0_sys must converge & match Stage 336
            dz10 = nc["dual_z0"]
            dz7 = nc["dual_z0_pure7_manifest_only"]
            z2t_10 = float(dz10["physical_2t_hllhc_mc8588_exact"]["z0_sys_2t"])
            zmc_10 = float(dz10["dev_val_mc_yield"]["z0_sys"])
            z2t_7 = float(dz7["physical_2t_hllhc_mc8588_exact"]["z0_sys_2t"])
            self.assertTrue(bool(dz10["physical_2t_hllhc_mc8588_exact"]["converged"]))
            self.assertTrue(bool(dz10["dev_val_mc_yield"]["converged"]))
            self.assertTrue(bool(dz7["physical_2t_hllhc_mc8588_exact"]["converged"]))
            self.assertTrue(bool(dz7["dev_val_mc_yield"]["converged"]))
            # Note: zero-refit g_cal_va is bit-exact; 3 SVD epistemic modes come from Dev-Screen per-seed
            # Bag5ResMLP fits (which can differ by O(1e-2) between H100 TF32 and T4 FP32), so check tight band
            # on 10-nuis AND strict convergence/finiteness on pure-7!
            self.assertAlmostEqual(z2t_10, 1.0766, delta=0.05)
            self.assertAlmostEqual(zmc_10, 75.67, delta=2.0)
            self.assertGreater(z2t_7, 0.95)
            self.assertEqual(res["r_mod20_min"], 11)
            self.assertEqual(res["r_mod20_max"], 11)
            self.assertIn("g_cal", preds_npz)

            # 3. Live Reload Parity Sub-Check on 8-event Front30_obs Dev-Val batch (NO double eb_multipliers!)
            ckpt_e5 = next(r["path"] for r in manifest["checkpoints"] if r["tag"] == "e5_0b_800k_s42")
            m_live, _ = reload_phase5_checkpoint_model(Path(ckpt_e5), dev)
            m_live.eval()
            reg_va = np.asarray(va_ctx["shard"]["regime_obs_id"][:], dtype=np.int64)
            f30_idx = np.flatnonzero(reg_va == 0)[:8]
            loader_truth = Phase3CSRLoader(
                va_ctx["shard"],
                f30_idx,
                batch_size=8,
                shuffle=False,
                include_truth=True,
                v_anchor_mm=va_ctx["v_anchor_mm"],
                has_si_obs=va_ctx["has_si_obs"],
                spec_feat=va_ctx["spec_feat"],
                global_feat=va_ctx["global_feat"],
            )
            b_probe = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in next(iter(loader_truth)).items()}
            ga = verify_gen5_truth_invariance(m_live, b_probe, atol=0.0)
            self.assertEqual(float(ga["max_abs_diff"]), 0.0)

            if torch.cuda.is_available():
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            with torch.no_grad():
                out_live = m_live(b_probe)
            saved_e5 = cached_va["e5_0b_800k_s42"]
            diff_snp = float(np.max(np.abs(out_live["s_np"].float().cpu().numpy() - saved_e5["s_np"][f30_idx])))
            diff_sc = float(np.max(np.abs(out_live["scale_pv_mm"].float().cpu().numpy() - saved_e5["scale_pv_mm"][f30_idx])))
            self.assertLess(diff_snp, 1e-3, f"Live s_np parity mismatch vs saved NPZ: {diff_snp:.2e}")
            self.assertLess(diff_sc, 1e-3, f"Live scale_pv_mm parity mismatch (double-EB bug?): {diff_sc:.2e}")
            self.assertEqual(len(guard.violations), 0)

        print(
            f"[Step4D-T3] Bit-Exact Dev-Val (r==11) Repro OK: g_cal_hash=EXACT, "
            f"Full_T1={hl['Full_Target_Tau_at_1pct_FPR_pct']:.2f}%, F30_T1={hl['Front30_obs_Tau_at_1pct_FPR_pct']:.2f}%, "
            f"PV_XY={hl['Front30_obs_PV_XY_median_mm']:.4f}mm (9/9), G1={g1['max_abs_slope_err']:.4f}, "
            f"G2_adj={g2['gate2_finite_ncal_adjusted']:.4f}, Z0_2t(10/7)={z2t_10:.4f}/{z2t_7:.4f}, "
            f"live_reload_diff=(snp={diff_snp:.2e}, scale={diff_sc:.2e}, Gate-A=0.0)"
        )

    # ------------------------------------------------------------------
    # T4: Synthetic r == 15 Chunk-Modulus Guard & Zero Frozen Diff
    # ------------------------------------------------------------------

    def test_04_synthetic_r15_chunk_modulus_guard_and_zero_frozen_diff(self) -> None:
        """Verify HoldoutFastCSRShard accepts pure r==15, blocks mixed r==11/r==16, and FROZEN_DIFF_BYTES == 0."""
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mmap_root = td_p / "mmap"

            # 1. Pure synthetic r == 15 shard opens cleanly & leaks ZERO truth keys with include_truth=False
            p_ok = _write_minimal_synthetic_csr_npz(td_p / "synthetic_r15_ok.npz", [15, 35, 55])
            shard_ok = HoldoutFastCSRShard(p_ok, mmap_root=mmap_root, workers=1, expected_r_mod20=15)
            self.assertEqual(len(shard_ok), 3)
            batch = shard_ok.get_batch(np.array([0, 1, 2], dtype=np.int64), include_truth=False)
            for forbidden_truth_key in ("label_4", "charm_flag", "is_w184", "vertex_xyz_mm", "e_nu_true_gev"):
                self.assertNotIn(forbidden_truth_key, batch, f"Truth leak in include_truth=False batch: {forbidden_truth_key}")

            # 2. Injecting ONE r == 11 event MUST raise SealViolationError
            p_bad11 = _write_minimal_synthetic_csr_npz(td_p / "synthetic_r15_mix11.npz", [15, 11, 55])
            with self.assertRaises(SealViolationError):
                HoldoutFastCSRShard(p_bad11, mmap_root=mmap_root, workers=1, expected_r_mod20=15)

            # 3. Injecting ONE permanently sealed r == 16 event MUST raise SealViolationError
            p_bad16 = _write_minimal_synthetic_csr_npz(td_p / "synthetic_r15_mix16.npz", [15, 35, 16])
            with self.assertRaises(SealViolationError):
                HoldoutFastCSRShard(p_bad16, mmap_root=mmap_root, workers=1, expected_r_mod20=15)

            # 4. Spoofing r_mod20 == 15 while chunk_id == 16 MUST STILL raise SealViolationError
            p_spoof = _write_minimal_synthetic_csr_npz(
                td_p / "synthetic_r15_spoof16.npz", [15, 16, 55], r_mod20s=[15, 15, 15]
            )
            with self.assertRaises(SealViolationError):
                HoldoutFastCSRShard(p_spoof, mmap_root=mmap_root, workers=1, expected_r_mod20=15)

        # 5. Verify FROZEN_DIFF_BYTES == 0 vs Stage 336 commit c737903 across ALL frozen Stage 331-336 files!
        proc = subprocess.run(
            ["git", "diff", "c737903", "--", *FROZEN_STAGE331_336_PATHS],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(
            len(proc.stdout.encode("utf-8")),
            0,
            f"Frozen Stage 331-336 files mutated (diff bytes={len(proc.stdout)}):\n{proc.stdout[:500]}",
        )
        print(
            "[Step4D-T4] Synthetic r==15 Modulus Guard & Zero Frozen Diff OK: "
            "r==15 clean (0 truth keys), mix(r=11/r=16/spoof16)=SealViolationError, FROZEN_DIFF_BYTES=0 vs c737903"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
