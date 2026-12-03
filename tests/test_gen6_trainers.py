"""Unit tests for Gen6 production training & evaluation CLIs:
- Pickle-safe multi-worker (`num_workers=2`) DataLoaders across Phase-0C, Phase-1, Phase-2, and Eval.
- Atomic `latest.pt` per-epoch checkpointing and epoch-advancing `--resume` without repeating epochs.
- Zero per-step host sync during training loops (`--log-every`).
"""

from __future__ import annotations

import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader

from analysis.flavour.gen5.geometry_p0 import SIPM_SAT_FLAG_PE
from analysis.flavour.gen6 import eval_and_profile, pretrain_phase0c, train_phase1_wsd, train_phase2_tail
from analysis.flavour.gen6.config import Gen6Config, load_gen6_yaml_bundle
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    PureSSLMixedBatchSampler,
    RegimeObservableOversampler,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.heads.ple_film_heads import CleanMoE54StHeads, ObservableFiLMTaskPLEHeads
from analysis.flavour.gen6.losses_and_opt import PrimaryFlooredEMAFAMO, student_t_vtx_nll_positive
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet


def _write_tiny_r3_shard(
    shard_dir: Path,
    *,
    n_events: int = 8,
    is_pure_ssl: bool = False,
    seed: int = 42,
) -> Path:
    """Create a physically self-consistent on-disk R3 mmap shard (`r00` labeled or `r14` pure-SSL)."""
    shard_dir.mkdir(parents=True, exist_ok=True)
    b = make_synthetic_gen6_batch(
        batch_size=n_events,
        clusters_per_event=16,
        bars_per_event=16,
        device="cpu",
        seed=seed,
        scatter_cal_grid=False,
    )
    # Force every event to have silicon clusters so batch_cl_ptr has exact length n_events + 1
    assert int(b["batch_cl_ptr"].shape[0]) == n_events + 1

    np.save(shard_dir / "batch_cl_ptr.npy", b["batch_cl_ptr"].numpy().astype(np.int64))
    np.save(shard_dir / "cl_plane.npy", b["cl_plane"].numpy().astype(np.uint8))
    np.save(shard_dir / "cl_peak_col.npy", b["cl_peak_col"].numpy().astype(np.uint16))
    np.save(shard_dir / "cl_peak_row.npy", b["cl_peak_row"].numpy().astype(np.uint16))
    np.save(shard_dir / "cl_morph_feat.npy", b["cl_morph_feat"].numpy().astype(np.float32))
    np.save(shard_dir / "raw_subpix_rcq.npy", b["raw_subpix_rcq"].numpy().astype(np.float32))
    np.save(shard_dir / "ev_raw_ptr.npy", b["ev_raw_ptr"].numpy().astype(np.int64))

    np.save(shard_dir / "bar_indptr.npy", b["bar_cu_seqlens"].numpy().astype(np.int64))
    np.save(shard_dir / "bar_pe_sat.npy", b["bar_pe_sat"].numpy().astype(np.float32))
    np.save(shard_dir / "bar_time_ns.npy", b["bar_time_ns"].numpy().astype(np.float32))
    np.save(shard_dir / "bar_station.npy", b["bar_station"].numpy().astype(np.uint8))
    np.save(shard_dir / "bar_view_idx.npy", b["bar_view_idx"].numpy().astype(np.uint8))

    np.save(shard_dir / "spec_xy_mm.npy", b["spec_xy_mm"].numpy().astype(np.float32))
    np.save(shard_dir / "spec_station.npy", b["spec_station"].numpy().astype(np.uint8))
    np.save(shard_dir / "spec_valid.npy", b["spec_valid"].numpy().astype(np.bool_))
    np.save(shard_dir / "spec_feat_clean.npy", b["spec_feat_clean"].numpy().astype(np.float32))
    np.save(shard_dir / "global_feat_clean.npy", b["global_feat_clean"].numpy().astype(np.float32))
    np.save(shard_dir / "o_route.npy", b["o_route"].numpy().astype(np.float32))
    np.save(shard_dir / "v_anchor_mm.npy", b["v_anchor_mm"].numpy().astype(np.float32))
    np.save(shard_dir / "regime_obs_id.npy", b["regime_obs_id"].numpy().astype(np.int64))
    np.save(shard_dir / "has_si_obs.npy", b["has_si_obs"].numpy().astype(np.bool_))
    np.save(shard_dir / "sim_diffusion_um.npy", b["sim_diffusion_um"].numpy().astype(np.float32))
    np.save(shard_dir / "mc_provenance_id.npy", b["mc_provenance_id"].numpy().astype(np.uint8))

    r_mod = 14 if is_pure_ssl else 0
    np.save(shard_dir / "r_mod20.npy", np.full((n_events,), r_mod, dtype=np.int64))

    if not is_pure_ssl:
        y4 = np.arange(n_events, dtype=np.int64) % 4
        y7 = np.where(y4 == 2, 3, np.where(y4 == 3, 6, y4)).astype(np.int64)
        bg_pid = np.where(y4 == 3, 4, np.clip(y4, 0, 3)).astype(np.int64)
        np.save(shard_dir / "label_4.npy", y4)
        np.save(shard_dir / "label_7.npy", y7)
        np.save(shard_dir / "bg_proc_id.npy", bg_pid)
        np.save(shard_dir / "charm_flag.npy", (y4 == 1).astype(np.int64))
        np.save(shard_dir / "is_w184.npy", np.ones((n_events,), dtype=np.bool_))
        np.save(shard_dir / "has_true_sv.npy", (y4 == 2).astype(np.bool_))
        np.save(
            shard_dir / "tau_decay_L3d_mm.npy",
            np.where(y4 == 2, 4.5, 0.0).astype(np.float32),
        )
        np.save(shard_dir / "vertex_xyz_mm.npy", (b["v_anchor_mm"].numpy() + 0.25).astype(np.float32))
        np.save(
            shard_dir / "true_p_vis_gev.npy",
            np.tile(np.array([[1.0, -0.5, 80.0]], dtype=np.float32), (n_events, 1)),
        )
        np.save(shard_dir / "init_e_gev.npy", np.full((n_events,), 140.0, dtype=np.float32))
        np.save(shard_dir / "sig44_label.npy", (np.arange(n_events, dtype=np.int64) % 44))
        np.save(shard_dir / "ht_weight.npy", np.ones((n_events,), dtype=np.float32))
        np.save(shard_dir / "rn_log_u7.npy", np.zeros((n_events, 7), dtype=np.float32))

    (shard_dir / "manifest.json").write_text(
        json.dumps(
            {
                "r_mod20": r_mod,
                "is_pure_ssl": is_pure_ssl,
                "n_events": n_events,
                "bar_view_idx_encoding": "linear40",
                "bar_pe_is_saturated": True,
                "pix_enc_applied_e": 10.0,
            }
        ),
        encoding="utf-8",
    )
    return shard_dir


def _write_micro_yaml(path: Path, *, ema_last_epochs: int = 0) -> Path:
    """Write a fast valid Gen6 YAML config for quick multi-epoch CLI tests."""
    content = f"""
tier: small_11m_fullpix
d_si: 64
d_cal: 64
d_fuse: 128
n_trk_slots: 16
n_vtx_slots: 9
n_cal_subclusters: 16
n_spec_slots: 8
n_particle_slots: 16

enable_p0_clean_fixes: true
pitch_x_mm: 0.020800
pitch_y_mm: 0.022800
ndive_sigma_reg_min_mm: 0.0025
enforce_sct_smearing: true
enable_renyi_time_cleanse: true
dark_safe_mip_thr: 0.24

fullpix_encoder_mode: foveapix_splitnet
vertex_kink_mode: floorless_triplet_ndive2
pixel_denoise_ssl_mode: static_mip_gate
enable_diffsensor_fullpix_bridge: false
pretrain_mode: none
cal_backbone: masked_stereo_nexus
silicon_mode: clean_dual_si
kalman_mode: clean_highland_fg
fusion_mode: clean_global_gated
enable_varsurprise_lupi: false
decay_mode: clean_lcag_fastmtt_v2
decay_equiv: mipart
enable_taushell_fmpe: false
mtl_head_mode: clean_moe_54st
stage2_mode: head_a_only
enable_torch_compile: false
dropout: 0.0

optimizer:
  type: adamw_wsd_famo
  adamw_group:
    lr: 1.0e-3
    betas: [0.9, 0.98]
    weight_decay: 1.0e-4
  grad_clip_norm: 5.0

schedule_wsd:
  phase1a_stable:
    epochs: 1
    warmup_frac: 0.1
    save_stable_ckpt: true
  phase1b_cooldown:
    epochs: 1
    decay_shape: cosine_to_0p02
    enable_late_physics_sam: false
    ema_weights_last_epochs: {ema_last_epochs}

stage2_tail:
  rank: 4
  max_spectral_norm: 0.25
  n_top_blocks: 2
"""
    path.write_text(content.strip() + "\n", encoding="utf-8")
    return path


class TestGen6TrainersProductionPolish(unittest.TestCase):
    @staticmethod
    def _test_device_str() -> str:
        return "cuda:0" if torch.cuda.is_available() else "cpu"

    def test_num_workers_2_dataloaders_pickle_safe_all_four_clis(self) -> None:
        """All 4 CLI DataLoaders + _MixedLabelSSLDataset work cleanly with num_workers=2."""
        # Verify picklability of top-level collate functions
        for fn in (
            train_phase1_wsd._collate_phase1_varlen,
            pretrain_phase0c._collate_mixed_ssl_tagged,
            pretrain_phase0c._collate_phase0c_varlen,
            train_phase2_tail._collate_phase2_varlen,
            eval_and_profile._collate_eval_varlen,
        ):
            self.assertIs(pickle.loads(pickle.dumps(fn)), fn)

        use_pin = torch.cuda.is_available()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lab_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=8, is_pure_ssl=False, seed=11)
            ssl_dir = _write_tiny_r3_shard(tmp_p / "r14", n_events=6, is_pure_ssl=True, seed=22)

            lab_ds = Gen6MmapR3Dataset([lab_dir], include_truth=True)
            ssl_ds = Gen6MmapR3Dataset([ssl_dir], is_pure_ssl=True)

            # 1. Phase-1 DataLoader
            p1_loader = DataLoader(
                lab_ds,
                batch_size=4,
                shuffle=True,
                num_workers=2,
                pin_memory=use_pin,
                persistent_workers=True,
                prefetch_factor=2,
                collate_fn=train_phase1_wsd._collate_phase1_varlen,
            )
            p1_batches = list(p1_loader)
            self.assertEqual(len(p1_batches), 2)
            self.assertEqual(int(p1_batches[0][0]["o_route"].shape[0]), 4)
            del p1_loader

            # 2. Phase-0C Mixed Label+SSL DataLoader
            mixed_ds = pretrain_phase0c._MixedLabelSSLDataset(lab_ds, ssl_ds)
            sampler = PureSSLMixedBatchSampler(
                len(lab_ds), len(ssl_ds), n_labeled_per_batch=2, n_ssl_per_batch=2, seed=7
            )
            sampler.set_epoch(0)
            p0c_loader = DataLoader(
                mixed_ds,
                batch_sampler=sampler,
                num_workers=2,
                pin_memory=use_pin,
                persistent_workers=True,
                prefetch_factor=2,
                collate_fn=pretrain_phase0c._collate_mixed_ssl_tagged,
            )
            p0c_batches = list(p0c_loader)
            self.assertEqual(len(p0c_batches), len(sampler))
            obs0, meta0 = p0c_batches[0]
            self.assertEqual(int(obs0["o_route"].shape[0]), 4)
            self.assertEqual(int(meta0["is_labeled_mc"].sum().item()), 2)
            # Second epoch on persistent worker pool with updated sampler epoch -> MUST produce distinct permutation!
            def _batch_sig(batches: list[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]]) -> list[tuple[list[int], list[int]]]:
                return [
                    (
                        meta["sig44_label"].long().tolist(),
                        torch.round(obs["scint_pe_grid"].float().sum(dim=(1, 2, 3)) * 100.0).long().tolist(),
                    )
                    for obs, meta in batches
                ]

            ep0_sig = _batch_sig(p0c_batches)
            sampler.set_epoch(1)
            p0c_batches_ep1 = list(p0c_loader)
            self.assertEqual(len(p0c_batches_ep1), len(sampler))
            ep1_sig = _batch_sig(p0c_batches_ep1)
            self.assertNotEqual(
                ep0_sig,
                ep1_sig,
                "PureSSLMixedBatchSampler.set_epoch(1) with persistent_workers=True repeated epoch-0 batch order!",
            )
            del p0c_loader

            # 3. Phase-2 DataLoader
            p2_loader = DataLoader(
                lab_ds,
                batch_size=4,
                shuffle=False,
                num_workers=2,
                pin_memory=use_pin,
                persistent_workers=True,
                prefetch_factor=2,
                collate_fn=train_phase2_tail._collate_phase2_varlen,
            )
            p2_batches = list(p2_loader)
            self.assertEqual(len(p2_batches), 2)
            del p2_loader

            # 4. Eval DataLoader
            ev_loader = DataLoader(
                lab_ds,
                batch_size=4,
                shuffle=False,
                num_workers=2,
                pin_memory=use_pin,
                persistent_workers=True,
                prefetch_factor=2,
                collate_fn=eval_and_profile._collate_eval_varlen,
            )
            ev_batches = list(ev_loader)
            self.assertEqual(len(ev_batches), 2)
            del ev_loader

    def test_phase1_latest_pt_resume_advances_epoch_and_avoids_per_step_sync(self) -> None:
        """Phase-1 writes atomic latest.pt, restores epoch/EMA on --resume, and syncs only at log intervals."""
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=8, is_pure_ssl=False, seed=31)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml", ema_last_epochs=2)
            out_dir = tmp_p / "phase1_out"

            # First run: 1 epoch (2 steps of bsz=4), nonexistent --resume must NOT crash!
            # Patch _materialize_phase1_metrics to prove it is NOT called on every step when log_every=100!
            orig_mat = train_phase1_wsd._materialize_phase1_metrics
            mat_calls: list[int] = []

            def _counting_mat(step_out: dict[str, torch.Tensor]) -> dict[str, object]:
                mat_calls.append(1)
                return orig_mat(step_out)

            with mock.patch.object(train_phase1_wsd, "_materialize_phase1_metrics", side_effect=_counting_mat):
                res1 = train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(out_dir / "nonexistent_latest.pt"),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "2",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "0",
                        "--log-every", "100",
                        "--seed", "42",
                    ]
                )

            # 2 steps executed, but metrics materialized ONLY ONCE (at epoch end, NOT per step!)
            self.assertEqual(res1["steps_executed"], 2)
            self.assertEqual(len(mat_calls), 1)
            self.assertEqual(res1["start_epoch"], 0)
            self.assertEqual(res1["last_completed_epoch"], 0)
            self.assertEqual(res1["ema_updates"], 2)

            latest_p = out_dir / "latest.pt"
            self.assertTrue(latest_p.is_file())
            self.assertFalse((out_dir / "latest.pt.tmp").exists())
            ckpt = torch.load(latest_p, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["epoch"], 0)
            self.assertEqual(ckpt["step"], 2)
            self.assertEqual(ckpt["ema_updates"], 2)
            self.assertIsNotNone(ckpt["ema_state"])
            for req_key in (
                "model_state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "famo_state_dict",
                "rng_state",
                "last_metrics",
            ):
                self.assertIn(req_key, ckpt)
            self.assertTrue((out_dir / "stage1a_stable.pt").is_file())

            # Second run: WSD-branch into 3-epoch schedule (1 stable + 2 cooldown -> total_steps=6)
            # MUST start at epoch 1, preserve new total_steps=6 & non-collapsed LR (M1), and report stable_ckpt_path (m3)!
            seen_lrs_run2: list[float] = []
            orig_step = train_phase1_wsd.Phase1WSDTrainer.train_step

            def _record_lr_step(self_t: train_phase1_wsd.Phase1WSDTrainer, *a: object, **kw: object) -> dict[str, torch.Tensor]:
                seen_lrs_run2.append(float(self_t.optimizer.param_groups[0]["lr"]))
                return orig_step(self_t, *a, **kw)  # type: ignore[arg-type]

            with mock.patch.object(train_phase1_wsd.Phase1WSDTrainer, "train_step", autospec=True, side_effect=_record_lr_step):
                res2 = train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(latest_p),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "2",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "2",
                        "--log-every", "100",
                        "--seed", "42",
                    ]
                )
            self.assertEqual(res2["start_epoch"], 1)
            self.assertEqual(res2["last_completed_epoch"], 2)
            self.assertEqual(res2["steps_executed"], 6)  # 2 previous + 4 new (epoch 0 NOT repeated!)
            self.assertEqual(res2["ema_updates"], 6)     # 2 restored + 4 new
            self.assertEqual(res2["stable_checkpoint"], str(out_dir / "stage1a_stable.pt"))
            ckpt2 = torch.load(latest_p, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["epoch"], 2)
            self.assertEqual(ckpt2["step"], 6)
            self.assertEqual(ckpt2["scheduler_state_dict"]["total_steps"], 6)
            self.assertEqual(ckpt2["scheduler_state_dict"]["decay_start_step"], 2)
            base_lr0 = float(ckpt2["scheduler_state_dict"]["base_lrs"][0])
            # First cooldown step (step 2) and mid-cooldown step (step 4) MUST NOT be collapsed to 0.02 * base_lr!
            self.assertEqual(len(seen_lrs_run2), 4)
            self.assertGreater(seen_lrs_run2[0], 0.90 * base_lr0)
            self.assertGreater(seen_lrs_run2[2], 0.25 * base_lr0)

            # Verify strict config_sha256 mismatch guard on --resume (m4)
            bad_cfg_path = tmp_p / "micro_other.yaml"
            bad_cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("d_fuse: 128", "d_fuse: 192"), encoding="utf-8")
            with self.assertRaises(ValueError):
                train_phase1_wsd.main(
                    [
                        "--config", str(bad_cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(latest_p),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "2",
                    ]
                )

    def test_phase0c_mixed_ssl_num_workers_2_and_latest_pt_resume(self) -> None:
        """Phase-0C uses num_workers=2 _MixedLabelSSLDataset and advances epoch cleanly on --resume."""
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lab_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=6, is_pure_ssl=False, seed=51)
            ssl_dir = _write_tiny_r3_shard(tmp_p / "r14", n_events=6, is_pure_ssl=True, seed=61)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml")
            out_dir = tmp_p / "phase0c_out"

            # 6 lab events, batch_size=4, ssl_per_batch=2 -> n_lab_per_batch=2 -> 3 steps/epoch
            orig_mat = pretrain_phase0c._materialize_phase0c_losses
            mat_calls: list[int] = []

            def _counting_mat(diag: dict[str, torch.Tensor]) -> dict[str, float]:
                mat_calls.append(1)
                return orig_mat(diag)

            with mock.patch.object(pretrain_phase0c, "_materialize_phase0c_losses", side_effect=_counting_mat):
                res1 = pretrain_phase0c.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(lab_dir),
                        "--ssl-shards", str(ssl_dir),
                        "--out-dir", str(out_dir),
                        "--device", dev_str,
                        "--epochs", "1",
                        "--batch-size", "4",
                        "--ssl-per-batch", "2",
                        "--num-workers", "2",
                        "--log-every", "100",
                        "--seed", "77",
                    ]
                )

            self.assertEqual(res1["steps_executed"], 3)
            self.assertEqual(len(mat_calls), 1)  # Only at epoch end, zero per-step sync!
            self.assertEqual(res1["start_epoch"], 0)
            self.assertEqual(res1["last_completed_epoch"], 0)

            latest_p = out_dir / "latest.pt"
            self.assertTrue(latest_p.is_file())
            self.assertFalse((out_dir / "latest.pt.tmp").exists())
            ckpt = torch.load(latest_p, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["epoch"], 0)
            self.assertEqual(ckpt["step"], 3)
            for req_key in (
                "model_state_dict",
                "wrapper_state_dict",
                "optimizer_state_dict",
                "scheduler_state_dict",
                "rng_state",
                "last_losses",
            ):
                self.assertIn(req_key, ckpt)

            # Resume into 2-epoch run -> MUST start at epoch 1, run 3 more steps (total 6), and preserve new total_steps=6 (M1)!
            res2 = pretrain_phase0c.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(lab_dir),
                    "--ssl-shards", str(ssl_dir),
                    "--out-dir", str(out_dir),
                    "--resume", str(latest_p),
                    "--device", dev_str,
                    "--epochs", "2",
                    "--batch-size", "4",
                    "--ssl-per-batch", "2",
                    "--num-workers", "2",
                    "--log-every", "100",
                    "--seed", "77",
                ]
            )
            self.assertEqual(res2["start_epoch"], 1)
            self.assertEqual(res2["last_completed_epoch"], 1)
            self.assertEqual(res2["steps_executed"], 6)
            ckpt2 = torch.load(latest_p, map_location="cpu", weights_only=False)
            self.assertEqual(ckpt2["epoch"], 1)
            self.assertEqual(ckpt2["step"], 6)
            self.assertEqual(ckpt2["scheduler_state_dict"]["total_steps"], 6)
            self.assertGreater(float(res2["lr_last"]), 0.05)

            # Verify strict config_sha256 mismatch guard on Phase-0C --resume (m4)
            bad_cfg_path = tmp_p / "micro_other_p0c.yaml"
            bad_cfg_path.write_text(cfg_path.read_text(encoding="utf-8").replace("d_fuse: 128", "d_fuse: 192"), encoding="utf-8")
            with self.assertRaises(ValueError):
                pretrain_phase0c.main(
                    [
                        "--config", str(bad_cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(lab_dir),
                        "--ssl-shards", str(ssl_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(latest_p),
                        "--device", dev_str,
                        "--epochs", "2",
                        "--batch-size", "4",
                        "--ssl-per-batch", "2",
                    ]
                )

    def test_phase2_and_eval_with_num_workers_2(self) -> None:
        """Phase-2 CLI and evaluate_dataset run cleanly end-to-end with num_workers=2."""
        dev_str = self._test_device_str()
        dev = torch.device(dev_str)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=8, is_pure_ssl=False, seed=81)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml")
            out_dir = tmp_p / "phase2_out"

            orig_mat = train_phase2_tail._materialize_phase2_metrics
            mat_calls: list[int] = []

            def _counting_mat(step_out: dict[str, torch.Tensor]) -> dict[str, float]:
                mat_calls.append(1)
                return orig_mat(step_out)

            with mock.patch.object(train_phase2_tail, "_materialize_phase2_metrics", side_effect=_counting_mat):
                res_p2 = train_phase2_tail.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "2",
                        "--epochs", "1",
                        "--log-every", "100",
                        "--seed", "91",
                    ]
                )
            self.assertEqual(res_p2["steps_executed"], 2)
            self.assertEqual(len(mat_calls), 1)
            self.assertTrue((out_dir / "phase2_hydralora_final.pt").is_file())

            # Eval dataset with num_workers=2
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            model = PinpointGen6UnifiedNet(cfg).to(dev)
            sc = eval_and_profile.evaluate_dataset(
                model,
                [shard_dir],
                batch_size=4,
                num_workers=2,
                device=dev,
                log_every=1,
            )
            self.assertIn("ba4", sc)
            self.assertIn("t_at_1pct_fpr", sc)

    def test_resume_rng_state_produces_distinct_shuffle_order_from_ep0(self) -> None:
        """Preemption --resume MUST restore saved rng_state so ep1 shuffle differs from ep0 (M2)."""
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 16 unique events so ep0 and ep1 shuffle permutations are overwhelmingly distinct
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=16, is_pure_ssl=False, seed=123)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml")
            out_dir = tmp_p / "phase1_rng"

            ep0_order: list[int] = []
            ep1_order: list[int] = []
            orig_step = train_phase1_wsd.Phase1WSDTrainer.train_step

            def _rec_ep0(self_t: train_phase1_wsd.Phase1WSDTrainer, obs_b: dict[str, torch.Tensor], meta_b: dict[str, torch.Tensor], *a: object, **kw: object) -> dict[str, torch.Tensor]:
                ep0_order.extend(meta_b["sig44_label"].detach().cpu().long().tolist())
                return orig_step(self_t, obs_b, meta_b, *a, **kw)  # type: ignore[arg-type]

            def _rec_ep1(self_t: train_phase1_wsd.Phase1WSDTrainer, obs_b: dict[str, torch.Tensor], meta_b: dict[str, torch.Tensor], *a: object, **kw: object) -> dict[str, torch.Tensor]:
                ep1_order.extend(meta_b["sig44_label"].detach().cpu().long().tolist())
                return orig_step(self_t, obs_b, meta_b, *a, **kw)  # type: ignore[arg-type]

            with mock.patch.object(train_phase1_wsd.Phase1WSDTrainer, "train_step", autospec=True, side_effect=_rec_ep0):
                train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "0",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "0",
                        "--seed", "42",
                    ]
                )

            with mock.patch.object(train_phase1_wsd.Phase1WSDTrainer, "train_step", autospec=True, side_effect=_rec_ep1):
                train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--resume", str(out_dir / "latest.pt"),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "0",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "1",
                        "--seed", "42",
                    ]
                )

            self.assertEqual(len(ep0_order), 16)
            self.assertEqual(len(ep1_order), 16)
            self.assertNotEqual(
                ep0_order,
                ep1_order,
                "Resumed epoch-1 replayed identical epoch-0 shuffle order!",
            )

    def test_grad_accum_2_phase1_and_phase0c_exact_steps_and_finite_grads(self) -> None:
        """--grad-accum 2 produces exact ceil(n_micro/2) optimizer steps & finite grads in Phase-1 and Phase-0C."""
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            # 12 events, batch_size=4 -> 3 micro-batches/epoch -> ceil(3/2) = 2 optimizer steps/epoch!
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=12, is_pure_ssl=False, seed=131)
            ssl_dir = _write_tiny_r3_shard(tmp_p / "r14", n_events=6, is_pure_ssl=True, seed=141)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml")

            # Phase-1: --grad-accum 2 with --enable-late-sam MUST fail fast with ValueError
            with self.assertRaises(ValueError):
                train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(tmp_p / "p1_sam_err"),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--grad-accum", "2",
                        "--enable-late-sam",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "0",
                    ]
                )

            # Phase-1 with --grad-accum 2 (3 micro-batches -> 2 optimizer steps, including partial tail window!)
            p1_out = tmp_p / "p1_ga2"
            res_p1 = train_phase1_wsd.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--out-dir", str(p1_out),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--grad-accum", "2",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "0",
                    "--log-every", "100",
                    "--seed", "42",
                ]
            )
            self.assertEqual(res_p1["grad_accum"], 2)
            self.assertEqual(res_p1["steps_executed"], 2)
            self.assertTrue(np.isfinite(float(res_p1["last_metrics"]["total_loss"])))
            p1_ckpt = torch.load(p1_out / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(p1_ckpt["scheduler_state_dict"]["total_steps"], 2)

            # Phase-0C with --grad-accum 2: 12 lab, bsz=4, ssl_per_batch=2 -> 6 micro-batches -> 3 opt steps/epoch!
            p0c_out = tmp_p / "p0c_ga2"
            res_p0c = pretrain_phase0c.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--ssl-shards", str(ssl_dir),
                    "--out-dir", str(p0c_out),
                    "--device", dev_str,
                    "--epochs", "1",
                    "--batch-size", "4",
                    "--ssl-per-batch", "2",
                    "--grad-accum", "2",
                    "--log-every", "100",
                    "--seed", "42",
                ]
            )
            self.assertEqual(res_p0c["grad_accum"], 2)
            self.assertEqual(res_p0c["steps_executed"], 3)
            self.assertTrue(np.isfinite(float(res_p0c["last_losses"]["loss_total"])))
            p0c_ckpt = torch.load(p0c_out / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(p0c_ckpt["scheduler_state_dict"]["total_steps"], 3)

    def test_phase2_fp16_preallocated_trunk_cache_and_max_steps_guard(self) -> None:
        """Phase-2 precompute_frozen_trunk_cache stores fp16 h_l0 with preallocation & guards m7 edge refresh."""
        from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
        from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper

        dev_str = self._test_device_str()
        dev = torch.device(dev_str)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cfg_path = _write_micro_yaml(tmp_p / "micro.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            stage1 = PinpointGen6UnifiedNet(cfg).to(dev)
            wrapper = SpectralTailHydraLoRAWrapper(stage1, rank=4, max_spectral_norm=0.25, n_top_blocks=2).to(dev)
            dig = DifferentiablePinpointDigitizer().to(dev)
            nu_shifts = torch.eye(6, dtype=torch.float32)

            b1 = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=16, bars_per_event=16, device="cpu", seed=1, scatter_cal_grid=True)
            b2 = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=16, bars_per_event=16, device="cpu", seed=2, scatter_cal_grid=True)

            # 1. Exact preallocation (n_total_hint == 8), fp16 cache + autocast + progress logging
            amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if dev.type == "cuda" else None)
            cache = wrapper.precompute_frozen_trunk_cache(
                [b1, b2],
                digitizer=dig,
                nu_det_shifts=nu_shifts,
                device=dev,
                amp_dtype=amp_dt,
                cache_dtype=torch.float16,
                n_total_hint=8,
                log_every=1,
            )
            self.assertEqual(cache["h_l0_nominal"].dtype, torch.float16)
            self.assertEqual(cache["h_l0_nuis_pm"].dtype, torch.float16)
            self.assertEqual(cache["s_tau_frozen"].dtype, torch.float32)
            self.assertEqual(cache["s_tau_nuis_pm"].dtype, torch.float32)
            self.assertEqual(cache["regime_obs_id"].dtype, torch.int64)
            self.assertEqual(tuple(cache["h_l0_nominal"].shape), (8, cfg.d_fuse))
            self.assertEqual(tuple(cache["h_l0_nuis_pm"].shape), (8, 6, 2, cfg.d_fuse))

            # 2. Truncation (n_total_hint > actual) and overflow fallback (n_total_hint < actual)
            cache_trunc = wrapper.precompute_frozen_trunk_cache(
                [b1, b2], digitizer=dig, nu_det_shifts=nu_shifts[:2], device=dev, n_total_hint=12
            )
            self.assertEqual(int(cache_trunc["h_l0_nominal"].shape[0]), 8)
            cache_over = wrapper.precompute_frozen_trunk_cache(
                [b1, b2], digitizer=dig, nu_det_shifts=nu_shifts[:2], device=dev, n_total_hint=4
            )
            self.assertEqual(int(cache_over["h_l0_nominal"].shape[0]), 8)

            # 3. forward_from_cached_trunk casts fp16 cleanly & produces finite float32 s_np and grads
            out_c = wrapper.forward_from_cached_trunk(
                cache["h_l0_nominal"].to(dev),
                cache["s_tau_frozen"].to(dev),
                cache["regime_obs_id"].to(dev),
                h_l0_nuis_pm=cache["h_l0_nuis_pm"].to(dev),
                s_tau_nuis_pm=cache["s_tau_nuis_pm"].to(dev),
            )
            self.assertEqual(out_c["s_np"].dtype, torch.float32)
            self.assertTrue(torch.isfinite(out_c["s_np"]).all().item())
            self.assertTrue(torch.isfinite(out_c["delta_g_nuis"]).all().item())
            (out_c["s_np"].pow(2).mean() + out_c["delta_g_nuis"].pow(2).mean()).backward()
            grads = [p.grad for p in wrapper.parameters() if p.requires_grad and p.grad is not None]
            self.assertGreater(len(grads), 0)
            self.assertTrue(all(torch.isfinite(g).all().item() for g in grads))

            # 4. Phase-2 CLI with --max-steps 1 MUST skip epoch-end INFERNO bin-edge refresh (m7)!
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00_p2", n_events=8, is_pure_ssl=False, seed=151)
            res_max1 = train_phase2_tail.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--out-dir", str(tmp_p / "p2_max1"),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--epochs", "1",
                    "--max-steps", "1",
                    "--log-every", "1",
                ]
            )
            self.assertEqual(res_max1["steps_executed"], 1)
            self.assertEqual(res_max1["edges_refreshed_epochs"], 0)

    def test_phase1_lupi_and_gram_teacher_under_autocast(self) -> None:
        """Phase-1 LUPI student and Gram teacher run cleanly inside autocast with finite loss/grads (#208 m4)."""
        import copy

        dev_str = self._test_device_str()
        dev = torch.device(dev_str)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = _write_micro_yaml(Path(tmp) / "micro_lupi.yaml")
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8").replace("enable_varsurprise_lupi: false", "enable_varsurprise_lupi: true"),
                encoding="utf-8",
            )
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            model = PinpointGen6UnifiedNet(cfg).to(dev)
            teacher = copy.deepcopy(model).eval()
            amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else (torch.float16 if dev.type == "cuda" else None)
            trainer = train_phase1_wsd.Phase1WSDTrainer(
                model,
                cfg,
                total_steps=4,
                gram_teacher=teacher,
                lambda_gram=0.15,
                enable_late_sam=False,
                enable_lupi_step=True,
                amp_dtype=amp_dt,
            )
            obs_b = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=16, bars_per_event=16, device=dev, seed=208, scatter_cal_grid=True)
            y4_s = torch.arange(4, dtype=torch.int64, device=dev) % 4
            meta_b = {
                "is_labeled_mc": torch.ones((4,), dtype=torch.bool, device=dev),
                "label_4": y4_s,
                "label_7": torch.where(y4_s == 2, torch.full_like(y4_s, 3), torch.where(y4_s == 3, torch.full_like(y4_s, 6), y4_s)),
                "bg_proc_id": torch.where(y4_s == 3, torch.full_like(y4_s, 4), y4_s.clamp(0, 3)),
                "charm_flag": (y4_s == 1).long(),
                "has_true_sv": (y4_s == 2).bool(),
                "tau_decay_L3d_mm": torch.where(y4_s == 2, torch.full((4,), 4.5, device=dev), torch.zeros((4,), device=dev)),
                "vertex_xyz_mm": obs_b["v_anchor_mm"].float() + 0.5,
                "true_p_vis_gev": torch.tensor([[1.0, -0.5, 80.0]], device=dev).expand(4, 3),
                "init_e_gev": torch.full((4,), 150.0, device=dev),
                "sig44_label": torch.arange(4, dtype=torch.int64, device=dev) % 44,
                "rn_log_u7": torch.zeros((4, 7), dtype=torch.float32, device=dev),
            }
            step_out = trainer.train_step(obs_b, meta_b, amp_dtype=amp_dt)
            self.assertTrue(torch.isfinite(step_out["total_loss"]).item())
            self.assertTrue(torch.isfinite(step_out["losses_4"]).all().item())

    def test_moe_and_taskple_heads_100x_h0_stress_all_experts_active_and_finite_zloss(self) -> None:
        """Stage 342(e): CleanMoE54StHeads & ObservableFiLMTaskPLEHeads keep all 4 experts active + finite router_z_loss under 100x h0 stress."""
        dev = torch.device(self._test_device_str())
        torch.manual_seed(3423)
        bsz, in_dim, d_fuse, d_cal = 16, 128, 128, 64
        # Balanced 4-regime batch (4 events per regime 0..3)
        o_route = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
        for i in range(bsz):
            o_route[i, i % 4] = 1.0
        event_feat = torch.randn((bsz, in_dim), dtype=torch.float32, device=dev) * 100.0
        st_h = torch.randn((bsz, 54, d_cal), dtype=torch.float32, device=dev) * 100.0
        v_anchor = torch.tensor([[0.0, -12.0, -2600.0]], dtype=torch.float32, device=dev).expand(bsz, 3)
        has_si_obs = o_route[:, 0] > 0.5
        fastmtt = torch.randn((bsz, 8), dtype=torch.float32, device=dev)

        for name, head in (
            ("CleanMoE54StHeads", CleanMoE54StHeads(in_dim, d_fuse, d_cal=d_cal, dropout=0.0).to(dev)),
            ("ObservableFiLMTaskPLEHeads", ObservableFiLMTaskPLEHeads(in_dim, d_fuse, d_cal=d_cal, dropout=0.0).to(dev)),
        ):
            # Also amplify in_norm (and in_film.norm on ObservableFiLMTaskPLEHeads) by 100x
            # so the router layer truly sees 100x scaled activations!
            with torch.no_grad():
                head.in_norm.weight.mul_(100.0)
                if hasattr(head, "in_film") and hasattr(head.in_film, "norm"):
                    head.in_film.norm.weight.mul_(100.0)
            out = head(event_feat, st_h, o_route, v_anchor, has_si_obs, fastmtt)
            self.assertTrue(torch.isfinite(out["router_z_loss"]).item(), f"{name}: non-finite router_z_loss")
            self.assertTrue(torch.isfinite(out["logits7"]).all().item(), f"{name}: non-finite logits7")
            mg = out["moe_gate_mean"].detach().cpu()
            self.assertEqual(tuple(mg.shape), (4,), f"{name}: wrong moe_gate_mean shape")
            self.assertAlmostEqual(float(mg.sum()), 1.0, places=4, msg=f"{name}: moe_gate_mean does not sum to 1")
            self.assertGreater(
                float(mg.min()),
                0.05,
                f"{name}: collapsed expert under 100x h0 stress: moe_gate_mean={mg.tolist()}",
            )
            loss = out["logits7"].pow(2).mean() + 0.01 * out["router_z_loss"]
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item())

    def test_clean_moe_front30_pv_reaches_beyond_45mm_not_clamped_15mm(self) -> None:
        """Stage 342(f): CleanMoE54StHeads Front30 PV reaches |dZ| > 45 mm (no legacy +-15 mm clamp)."""
        dev = torch.device(self._test_device_str())
        torch.manual_seed(3424)
        bsz, in_dim, d_fuse, d_cal = 4, 128, 128, 64
        head = CleanMoE54StHeads(in_dim, d_fuse, d_cal=d_cal, dropout=0.0).to(dev)
        o_route = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
        o_route[:, 0] = 1.0
        event_feat = torch.randn((bsz, in_dim), dtype=torch.float32, device=dev)
        st_h = torch.randn((bsz, 54, d_cal), dtype=torch.float32, device=dev)
        v_anchor = torch.tensor([[0.0, -12.0, -2950.0]], dtype=torch.float32, device=dev).expand(bsz, 3)
        has_si_obs = torch.ones((bsz,), dtype=torch.bool, device=dev)
        fastmtt = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)

        # Drive pv_head_si z-output strongly positive and negative (both with and without vtx_dict)
        vtx_dict = {
            "vtx_xyz_mm": v_anchor.unsqueeze(1).expand(bsz, 9, 3).clone(),
            "vtx_cov_mm2": torch.eye(3, device=dev).view(1, 1, 3, 3).expand(bsz, 9, 3, 3).clone() * 0.01,
            "trk_mask": torch.ones((bsz, 16), dtype=torch.bool, device=dev),
        }
        with torch.no_grad():
            head.pv_head_si[-1].weight.zero_()
            head.pv_head_si[-1].bias.zero_()
            head.pv_head_si[-1].bias[2] = 6.0  # 120 * tanh(1.0) ~= +91.4 mm
            out_pos = head(event_feat, st_h, o_route, v_anchor, has_si_obs, fastmtt, vtx_dict=vtx_dict)
            dz_pos = (out_pos["v_pv_mm"][:, 2] - v_anchor[:, 2]).abs()
            self.assertTrue(bool((dz_pos > 45.0).all().cpu()), f"Front30 PV +dZ clamped: {dz_pos.tolist()}")

            head.pv_head_si[-1].bias[2] = -6.0  # ~= -91.4 mm
            out_neg = head(event_feat, st_h, o_route, v_anchor, has_si_obs, fastmtt, vtx_dict=vtx_dict)
            dz_neg = (out_neg["v_pv_mm"][:, 2] - v_anchor[:, 2]).abs()
            self.assertTrue(bool((dz_neg > 45.0).all().cpu()), f"Front30 PV -dZ clamped: {dz_neg.tolist()}")

    def test_primary_floored_ema_famo_survives_nan_inf_injection(self) -> None:
        """Stage 342(g): PrimaryFlooredEMAFAMO survives injected NaN/Inf loss with 100% finite ema_loss & xi buffers."""
        dev = torch.device(self._test_device_str())
        famo = PrimaryFlooredEMAFAMO(n_tasks=4, primary_floor=0.45).to(dev)
        # Warm up 3 normal finite steps
        for step_vals in (
            [1.5, 2.5, 1.2, 0.8],
            [1.3, 2.2, 1.1, 0.7],
            [1.2, 2.0, 1.0, 0.6],
        ):
            losses = [torch.tensor(v, dtype=torch.float32, device=dev, requires_grad=True) for v in step_vals]
            tot, _ = famo(losses)
            self.assertTrue(torch.isfinite(tot).item())

        # Partial NaN/Inf injection on tasks 1 & 2
        bad_losses = [
            torch.tensor(1.1, dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(float("nan"), dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(float("inf"), dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(0.55, dtype=torch.float32, device=dev, requires_grad=True),
        ]
        tot_bad, diag_bad = famo(bad_losses)
        self.assertTrue(torch.isfinite(tot_bad).item(), f"Non-finite FAMO total_loss: {tot_bad}")
        self.assertTrue(torch.isfinite(famo.ema_loss).all().item(), f"Non-finite ema_loss: {famo.ema_loss}")
        self.assertTrue(torch.isfinite(famo.ema_log_ratio).all().item(), f"Non-finite ema_log_ratio: {famo.ema_log_ratio}")
        self.assertTrue(torch.isfinite(famo.xi).all().item(), f"Non-finite xi: {famo.xi}")
        self.assertGreaterEqual(float(diag_bad["famo_weights"][0].cpu()), 0.45 - 1e-6)
        # Verify .backward() under NaN/Inf injection keeps finite live grads on valid tasks & exact 0 on masked tasks
        tot_bad.backward()
        for idx_ok in (0, 3):
            g_ok = bad_losses[idx_ok].grad
            self.assertIsNotNone(g_ok)
            assert g_ok is not None
            self.assertTrue(torch.isfinite(g_ok).item(), f"Non-finite grad on valid task {idx_ok}: {g_ok}")
            self.assertGreater(float(g_ok.cpu()), 0.0)
        for idx_bad in (1, 2):
            g_bad = bad_losses[idx_bad].grad
            self.assertIsNotNone(g_bad)
            assert g_bad is not None
            self.assertTrue(torch.isfinite(g_bad).item(), f"Non-finite grad on NaN/Inf task {idx_bad}: {g_bad}")
            self.assertEqual(float(g_bad.cpu()), 0.0)

        # Full NaN/Inf injection across all 4 tasks
        all_bad = [
            torch.tensor(float("nan"), dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(float("inf"), dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(float("-inf"), dtype=torch.float32, device=dev, requires_grad=True),
            torch.tensor(float("nan"), dtype=torch.float32, device=dev, requires_grad=True),
        ]
        tot_all_bad, _ = famo(all_bad)
        self.assertTrue(torch.isfinite(tot_all_bad).item())
        tot_all_bad.backward()
        for idx_b, t_b in enumerate(all_bad):
            self.assertIsNotNone(t_b.grad)
            assert t_b.grad is not None
            self.assertTrue(torch.isfinite(t_b.grad).item(), f"Non-finite grad on all-bad task {idx_b}")
            self.assertEqual(float(t_b.grad.cpu()), 0.0)
        self.assertTrue(torch.isfinite(famo.ema_loss).all().item())
        self.assertTrue(torch.isfinite(famo.xi).all().item())

    def test_student_t_vtx_nll_positive_live_grad_all_regimes_unclipped(self) -> None:
        """Audit v2 (#299 M1): student_t_vtx_nll_positive has live non-zero grad_s at s=0.0025 (reg=0,1,None) & s=0.10 (reg=2,3)."""
        dev = torch.device(self._test_device_str())
        target = torch.zeros((4, 3), dtype=torch.float32, device=dev)

        # Silicon regimes reg=0, reg=1, and regime_obs_id=None at exact s=0.0025 mm & r=0 (worst-case minimum NLL)
        for reg_val in (0, 1, None):
            pred = torch.zeros((4, 3), dtype=torch.float32, device=dev, requires_grad=True)
            scale = torch.full((4, 3), 0.0025, dtype=torch.float32, device=dev, requires_grad=True)
            reg_t = None if reg_val is None else torch.full((4,), reg_val, dtype=torch.long, device=dev)
            nll = student_t_vtx_nll_positive(pred, scale, target, regime_obs_id=reg_t)
            self.assertTrue(torch.isfinite(nll).all().item())
            # log(0.0025/0.05) + 3.10 ~= 0.1043 > 0.05 (strictly unclipped!)
            self.assertTrue(bool((nll > 0.08).all().cpu()), f"reg={reg_val} clipped at s=2.5um: {nll.tolist()}")
            nll.mean().backward()
            self.assertIsNotNone(scale.grad)
            assert scale.grad is not None
            self.assertTrue(torch.isfinite(scale.grad).all().item())
            self.assertGreater(
                float(scale.grad.abs().min().cpu()),
                10.0,
                f"reg={reg_val}: dead grad_s at s=2.5um: {scale.grad}",
            )

        # Scintillator regimes reg=2, reg=3 at exact s=0.10 mm & r=0
        for reg_val in (2, 3):
            pred = torch.zeros((4, 3), dtype=torch.float32, device=dev, requires_grad=True)
            scale = torch.full((4, 3), 0.10, dtype=torch.float32, device=dev, requires_grad=True)
            reg_t = torch.full((4,), reg_val, dtype=torch.long, device=dev)
            nll = student_t_vtx_nll_positive(pred, scale, target, regime_obs_id=reg_t)
            self.assertTrue(torch.isfinite(nll).all().item())
            # log(0.10/2.0) + 3.10 ~= 0.1043 > 0.05 (strictly unclipped!)
            self.assertTrue(bool((nll > 0.08).all().cpu()), f"reg={reg_val} clipped at s=0.10mm: {nll.tolist()}")
            nll.mean().backward()
            self.assertIsNotNone(scale.grad)
            assert scale.grad is not None
            self.assertTrue(torch.isfinite(scale.grad).all().item())
            self.assertGreater(
                float(scale.grad.abs().min().cpu()),
                0.5,
                f"reg={reg_val}: dead grad_s at s=0.10mm: {scale.grad}",
            )

    def test_cl_trk_emb_contiguous_slice_live_attraction_and_zero_pos_gate(self) -> None:
        """Audit v2 (#299 M2): contiguous cl_trk_emb slice gives live pos attraction on multi-event batch & 0 repulsion when pos_cnt==0."""
        dev = torch.device(self._test_device_str())
        torch.manual_seed(3432)
        cfg = Gen6Config(
            tier="small_8m_centroid",
            d_si=32,
            d_cal=32,
            d_fuse=64,
            n_trk_slots=8,
            n_cal_subclusters=8,
            n_particle_slots=8,
            fullpix_encoder_mode="centroid_only",
            silicon_mode="clean_dual_si",
            cal_backbone="masked_stereo_nexus",
            fusion_mode="clean_global_gated",
            mtl_head_mode="clean_moe_54st",
            decay_mode="topodecay_mipart",
            enable_taushell_fmpe=False,
            enable_varsurprise_lupi=False,
            enable_diffsensor_fullpix_bridge=False,
        )
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        trainer = train_phase1_wsd.Phase1WSDTrainer(
            model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=torch.float32
        )

        # Multi-event batch with 8 events x 320 clusters = 2560 clusters >> 256 slice cap
        bsz, cl_per_ev = 8, 320
        obs_b = make_synthetic_gen6_batch(
            batch_size=bsz,
            clusters_per_event=cl_per_ev,
            bars_per_event=16,
            device=dev,
            seed=3432,
            scatter_cal_grid=False,
        )
        obs_b["has_si_obs"] = torch.ones((bsz,), dtype=torch.bool, device=dev)
        n_cl = int(obs_b["cl_plane"].shape[0])
        base_meta: dict[str, torch.Tensor] = {
            "label_4": torch.zeros((bsz,), dtype=torch.long, device=dev),
            "label_7": torch.zeros((bsz,), dtype=torch.long, device=dev),
            "bg_proc_id": torch.zeros((bsz,), dtype=torch.long, device=dev),
            "charm_flag": torch.zeros((bsz,), dtype=torch.float32, device=dev),
            "rn_log_u7": torch.zeros((bsz, 7), dtype=torch.float32, device=dev),
            "vertex_xyz_mm": obs_b["v_anchor_mm"].clone(),
        }

        # Case 1: Repeated same-track dom_tid per event (each event has 16 tracks x 20 hits) -> live positive attraction
        tid_pos = torch.arange(n_cl, dtype=torch.long, device=dev) % 16 + 1
        meta_pos = {**base_meta, "pix_dom_tid": tid_pos}
        model.zero_grad(set_to_none=True)
        out_pos = model(obs_b)
        losses_pos, _, _ = trainer.compute_four_losses(out_pos, obs_b, meta_pos, amp_dtype=torch.float32)
        losses_pos[3].backward()
        grad_pos = model.si_encoder.cl_trk_emb_head[-1].weight.grad
        self.assertIsNotNone(grad_pos)
        assert grad_pos is not None
        self.assertTrue(torch.isfinite(grad_pos).all().item())
        self.assertGreater(
            float(grad_pos.abs().max().cpu()),
            1e-6,
            "Contiguous cl_trk_emb slice failed to produce live positive-pair gradient!",
        )

        # Case 2: Zero positive pairs (every cluster has unique dom_tid) -> ZERO pure repulsion & ZERO grad!
        tid_unique = torch.arange(1, n_cl + 1, dtype=torch.long, device=dev)
        meta_zero_pos = {**base_meta, "pix_dom_tid": tid_unique}
        model.zero_grad(set_to_none=True)
        out_zp = model(obs_b)
        losses_zp, _, _ = trainer.compute_four_losses(out_zp, obs_b, meta_zero_pos, amp_dtype=torch.float32)
        with torch.no_grad():
            losses_no_tid, _, _ = trainer.compute_four_losses(out_zp, obs_b, base_meta, amp_dtype=torch.float32)
        losses_zp[3].backward()
        grad_zp = model.si_encoder.cl_trk_emb_head[-1].weight.grad
        if grad_zp is not None:
            self.assertEqual(
                float(grad_zp.abs().max().cpu()),
                0.0,
                f"Zero-positive batch applied non-zero repulsion grad: {grad_zp.abs().max()}",
            )
        # Also verify l3_topo matches baseline without pix_dom_tid (exact zero repulsion contribution!)
        self.assertAlmostEqual(float(losses_zp[3].detach().cpu()), float(losses_no_tid[3].detach().cpu()), places=5)

    def test_bar_true_edep_mev_sat_unsat_balanced_and_ple_ndive_sc_ok(self) -> None:
        """Audit v2 (#299 m1/m2): sat/unsat bar_true_edep_mev 50/50 weighting & ple_film_heads ndive_sc_ok fallback."""
        dev = torch.device(self._test_device_str())
        torch.manual_seed(3433)

        # 1. ple_film_heads.py:308: finite ndive_pv + non-finite ndive_cov -> exact scale_pv_neural (no ~0.86x shrink!)
        bsz, in_dim, d_fuse, d_cal = 2, 64, 64, 32
        head = CleanMoE54StHeads(in_dim, d_fuse, d_cal=d_cal, dropout=0.0).to(dev)
        o_route = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
        o_route[:, 0] = 1.0
        event_feat = torch.randn((bsz, in_dim), dtype=torch.float32, device=dev)
        st_h = torch.randn((bsz, 54, d_cal), dtype=torch.float32, device=dev)
        v_anchor = torch.tensor([[0.0, -12.0, -2950.0]], dtype=torch.float32, device=dev).expand(bsz, 3)
        has_si_obs = torch.ones((bsz,), dtype=torch.bool, device=dev)
        fastmtt = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)
        with torch.no_grad():
            out_no_ndive = head(event_feat, st_h, o_route, v_anchor, has_si_obs, fastmtt, vtx_dict=None)
            cov_nan = torch.full((bsz, 9, 3, 3), float("nan"), dtype=torch.float32, device=dev)
            vtx_dict_nan_cov = {
                "vtx_xyz_mm": v_anchor.unsqueeze(1).expand(bsz, 9, 3).clone(),
                "vtx_cov_mm2": cov_nan,
                "trk_mask": torch.ones((bsz, 8), dtype=torch.bool, device=dev),
            }
            out_nan_cov = head(event_feat, st_h, o_route, v_anchor, has_si_obs, fastmtt, vtx_dict=vtx_dict_nan_cov)
        diff_sc = float((out_nan_cov["scale_pv_mm"] - out_no_ndive["scale_pv_mm"]).abs().max().cpu())
        self.assertLess(diff_sc, 1e-6, f"Non-finite NDIVE cov shrank scale_pv_mm: diff={diff_sc}")

        # 2. bar_true_edep_mev sat/unsat weighting: 1 saturated bar out of 64 still drives l2_kin strongly
        cfg = Gen6Config(
            tier="small_8m_centroid",
            d_si=32,
            d_cal=32,
            d_fuse=64,
            n_trk_slots=8,
            n_cal_subclusters=8,
            n_particle_slots=8,
            fullpix_encoder_mode="centroid_only",
            silicon_mode="clean_dual_si",
            cal_backbone="masked_stereo_nexus",
            fusion_mode="clean_global_gated",
            mtl_head_mode="clean_moe_54st",
            decay_mode="topodecay_mipart",
            enable_taushell_fmpe=False,
            enable_varsurprise_lupi=False,
            enable_diffsensor_fullpix_bridge=False,
        )
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        model.eval()
        trainer = train_phase1_wsd.Phase1WSDTrainer(
            model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=torch.float32
        )
        obs_b = make_synthetic_gen6_batch(
            batch_size=2, clusters_per_event=8, bars_per_event=32, device=dev, seed=3433, scatter_cal_grid=False
        )
        n_bars = int(obs_b["bar_station"].shape[0])
        obs_b["bar_pe_sat"] = torch.full((n_bars,), 500.0, dtype=torch.float32, device=dev)
        obs_b["bar_pe_sat"][0] = float(SIPM_SAT_FLAG_PE) + 200.0  # exactly 1 saturated bar out of 64!
        bar_true_base = torch.full((n_bars,), 1.5, dtype=torch.float32, device=dev)
        bar_true_base[0] = 140.0  # near the ~136 MeV SiPM desat floor of a 14,000 PE saturated bar
        bar_true_big_sat = bar_true_base.clone()
        bar_true_big_sat[0] = 50000.0  # huge true edep on the single saturated bar
        meta_base = {
            "label_4": torch.zeros((2,), dtype=torch.long, device=dev),
            "label_7": torch.zeros((2,), dtype=torch.long, device=dev),
            "bg_proc_id": torch.zeros((2,), dtype=torch.long, device=dev),
            "charm_flag": torch.zeros((2,), dtype=torch.float32, device=dev),
            "rn_log_u7": torch.zeros((2, 7), dtype=torch.float32, device=dev),
            "vertex_xyz_mm": obs_b["v_anchor_mm"].clone(),
            "bar_true_edep_mev": bar_true_base,
        }
        meta_sat = {**meta_base, "bar_true_edep_mev": bar_true_big_sat}
        with torch.no_grad():
            out = model(obs_b)
            l_base, _, _ = trainer.compute_four_losses(out, obs_b, meta_base, amp_dtype=torch.float32)
            l_sat, _, _ = trainer.compute_four_losses(out, obs_b, meta_sat, amp_dtype=torch.float32)
        # Under 1/64 dilution, delta l2_kin would be < 0.03; with 50/50 weighting it is > 0.25!
        delta_l2 = float((l_sat[2] - l_base[2]).cpu())
        self.assertGreater(delta_l2, 0.25, f"Saturated bar was diluted in bar_true_edep_mev loss: delta={delta_l2}")

    def test_regime_observable_oversampler_multipliers_zero_truth_and_distinct_epochs(self) -> None:
        """Stage 342(h): RegimeObservableOversampler oversamples Front30 3x / InBore 1.5x with zero truth reads & distinct epochs."""
        with tempfile.TemporaryDirectory() as tmp:
            shard_dir = _write_tiny_r3_shard(Path(tmp) / "r14_pure_ssl", n_events=40, is_pure_ssl=True, seed=3425)
            # Confirm zero truth files exist on disk (proves zero truth reads!)
            for forbidden in ("label_4.npy", "label_7.npy", "vertex_xyz_mm.npy", "init_e_gev.npy"):
                self.assertFalse((shard_dir / forbidden).exists())
            # Overwrite pure-observable regime_obs_id with exact 10 events per regime [0, 1, 2, 3]
            reg_arr = np.repeat(np.array([0, 1, 2, 3], dtype=np.int64), 10)
            np.save(shard_dir / "regime_obs_id.npy", reg_arr)

            ds = Gen6MmapR3Dataset([shard_dir], is_pure_ssl=True)
            sampler = RegimeObservableOversampler(ds, seed=3425)
            # Picklability check for multi-worker DataLoader
            sampler_rt = pickle.loads(pickle.dumps(sampler))
            self.assertEqual(len(sampler_rt), 65)  # 10*3 + 10*1 + 10*1 + 10*1.5 = 65

            sampler.set_epoch(0)
            ep0 = list(sampler)
            self.assertEqual(len(ep0), 65)
            reg_ep0 = reg_arr[np.asarray(ep0, dtype=np.int64)]
            self.assertEqual(int((reg_ep0 == 0).sum()), 30)  # Front30 3.0x
            self.assertEqual(int((reg_ep0 == 1).sum()), 10)  # Interm 1.0x
            self.assertEqual(int((reg_ep0 == 2).sum()), 10)  # ScintOnly 1.0x
            self.assertEqual(int((reg_ep0 == 3).sum()), 15)  # InBore 1.5x

            sampler.set_epoch(1)
            ep1 = list(sampler)
            self.assertEqual(len(ep1), 65)
            reg_ep1 = reg_arr[np.asarray(ep1, dtype=np.int64)]
            self.assertEqual(int((reg_ep1 == 0).sum()), 30)
            self.assertEqual(int((reg_ep1 == 1).sum()), 10)
            self.assertEqual(int((reg_ep1 == 2).sum()), 10)
            self.assertEqual(int((reg_ep1 == 3).sum()), 15)
            self.assertNotEqual(ep0, ep1, "RegimeObservableOversampler repeated identical shuffle across epochs!")


if __name__ == "__main__":
    unittest.main()
