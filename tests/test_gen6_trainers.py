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

from analysis.flavour.gen6 import eval_and_profile, pretrain_phase0c, train_phase1_wsd, train_phase2_tail
from analysis.flavour.gen6.config import load_gen6_yaml_bundle
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    PureSSLMixedBatchSampler,
    make_synthetic_gen6_batch,
)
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


if __name__ == "__main__":
    unittest.main()
