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
from analysis.flavour.gen6.losses_and_opt import (
    KoLeoLoss,
    PrimaryFlooredEMAFAMO,
    RegimeSIGRegLoss,
    VICRegStdCovLoss,
    student_t_vtx_nll_positive,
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
                sigs: list[tuple[list[int], list[int]]] = []
                for obs, meta in batches:
                    if "scint_pe_grid" in obs:
                        pe_ev = obs["scint_pe_grid"].float().sum(dim=(1, 2, 3))
                    else:
                        cu = obs["bar_cu_seqlens"].long()
                        bsz_b = int(cu.shape[0]) - 1
                        pe_ev = torch.zeros((bsz_b,), dtype=torch.float32)
                        bar_pe = obs["bar_pe_sat"].float()
                        for bi in range(bsz_b):
                            pe_ev[bi] = bar_pe[int(cu[bi]) : int(cu[bi + 1])].sum()
                    sigs.append(
                        (
                            meta["sig44_label"].long().tolist(),
                            torch.round(pe_ev * 100.0).long().tolist(),
                        )
                    )
                return sigs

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
            self.assertEqual(res2["ema_updates"], 4)     # ep=0 dropped (start_epoch==ema_start_epoch==1); 4 new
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

    def test_stage343_sigreg_n_scale_vicreg_and_koleo_anti_collapse_losses(self) -> None:
        """Stage 343: RegimeSIGRegLoss(scale_by_n=True), VICRegStdCovLoss, and KoLeoLoss contracts."""
        dev = torch.device(self._test_device_str())
        torch.manual_seed(34301)

        # 1. RegimeSIGRegLoss scale_by_n=True multiplies EP by exact N
        z = torch.randn((16, 32), dtype=torch.float32, device=dev, requires_grad=True)
        sr_base = RegimeSIGRegLoss(n_directions=64, min_regime_batch=8, scale_by_n=False).to(dev)
        sr_n = RegimeSIGRegLoss(n_directions=64, min_regime_batch=8, scale_by_n=True).to(dev)
        torch.manual_seed(777)
        l_base = sr_base(z, None)
        torch.manual_seed(777)
        l_n = sr_n(z, None)
        self.assertAlmostEqual(float(l_n.detach().cpu()), 16.0 * float(l_base.detach().cpu()), places=4)
        l_n.backward()
        self.assertIsNotNone(z.grad)
        assert z.grad is not None
        self.assertTrue(torch.isfinite(z.grad).all().item())

        # 2. VICRegStdCovLoss: safe for N<2, low on isotropic N(0,I), high on rank-1 radial spike
        vic = VICRegStdCovLoss(gamma=1.0, eps=1e-4).to(dev)
        lv0, lc0, lm0 = vic(torch.randn((1, 32), device=dev))
        self.assertEqual((float(lv0), float(lc0), float(lm0)), (0.0, 0.0, 0.0))

        # Rank-1 radial spike: z = alpha * v0 with huge std along v0 -> VICReg MUST catch dead dims & cov!
        alpha = torch.randn((32, 1), device=dev) * 20.0
        v0 = torch.zeros((1, 32), device=dev)
        v0[0, 0] = 1.0
        z_r1 = (alpha @ v0).detach().requires_grad_(True)
        lv_r1, lc_r1, lm_r1 = vic(z_r1)
        self.assertGreater(float(lv_r1.detach().cpu()), 0.90, "VICReg failed to penalize rank-1 dead dims!")
        (lv_r1 + 0.04 * lc_r1 + 0.05 * lm_r1).backward()
        self.assertTrue(torch.isfinite(z_r1.grad).all().item())

        # Mask with < 2 active elements -> exact zero & finite
        m1 = torch.zeros((8,), dtype=torch.bool, device=dev)
        m1[0] = True
        lv_m1, lc_m1, lm_m1 = vic(torch.randn((8, 16), device=dev), mask=m1)
        self.assertEqual((float(lv_m1), float(lc_m1), float(lm_m1)), (0.0, 0.0, 0.0))

        # 3. KoLeoLoss: safe for B<2, penalizes identical collapsed vectors strongly with finite grads
        koleo = KoLeoLoss(eps=1e-4).to(dev)
        self.assertEqual(float(koleo(torch.randn((1, 32), device=dev))), 0.0)
        z_col = torch.ones((16, 32), dtype=torch.float32, device=dev, requires_grad=True)
        l_col = koleo(z_col)
        self.assertGreater(float(l_col.detach().cpu()), 7.0)
        l_col.backward()
        self.assertTrue(torch.isfinite(z_col.grad).all().item())
        z_iso = torch.randn((16, 32), dtype=torch.float32, device=dev)
        self.assertLess(float(koleo(z_iso).detach().cpu()), 1.0)

    def test_stage343_phase0c_yaml_parity_ema_resume_and_poison_proof_ckpt(self) -> None:
        """Stage 343: Phase-0C parses YAML optimizer/WSD, updates & persists EMA, resumes old ckpts, blocks NaN overwrite."""
        dev_str = self._test_device_str()
        dev = torch.device(dev_str)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            lab_dir = _write_tiny_r3_shard(tmp_p / "r00", n_events=8, is_pure_ssl=False, seed=343)
            ssl_dir = _write_tiny_r3_shard(tmp_p / "r14", n_events=8, is_pure_ssl=True, seed=344)
            cfg_path = _write_micro_yaml(tmp_p / "micro_p0c_v3.yaml")
            cfg_path.write_text(
                cfg_path.read_text(encoding="utf-8")
                .replace("weight_decay: 1.0e-4", "weight_decay: 1.0e-2")
                .replace("grad_clip_norm: 5.0", "grad_clip_norm: 2.0"),
                encoding="utf-8",
            )
            out_dir = tmp_p / "p0c_v3_out"
            res = pretrain_phase0c.main(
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
                    "--log-every", "2",
                    "--seed", "343",
                ]
            )
            self.assertAlmostEqual(float(res["grad_clip_norm"]), 2.0, places=6)
            self.assertAlmostEqual(float(res["adamw_lr"]), 1.0e-3, places=8)
            self.assertAlmostEqual(float(res["adamw_weight_decay"]), 1.0e-2, places=8)
            self.assertGreater(int(res["ema_updates"]), 0)
            self.assertIn("erank", res["last_health"])
            self.assertIn("moe_max", res["last_health"])

            latest_p = out_dir / "latest.pt"
            ckpt = torch.load(latest_p, map_location="cpu", weights_only=False)
            self.assertIn("ema_model_state_dict", ckpt)
            # Verify EMA weights differ slightly from online weights (updated via tau)
            diffs = [
                float((ckpt["model_state_dict"][k].float() - ckpt["ema_model_state_dict"][k].float()).abs().max())
                for k in ckpt["model_state_dict"]
                if ckpt["model_state_dict"][k].is_floating_point()
            ]
            self.assertGreater(max(diffs), 0.0, "EMA state did not track online updates cleanly!")

            # Backward-compatible resume from legacy checkpoint lacking ema_model_state_dict
            legacy_p = out_dir / "legacy.pt"
            legacy_ckpt = dict(ckpt)
            legacy_ckpt.pop("ema_model_state_dict", None)
            torch.save(legacy_ckpt, legacy_p)
            res_res = pretrain_phase0c.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(lab_dir),
                    "--ssl-shards", str(ssl_dir),
                    "--out-dir", str(out_dir),
                    "--resume", str(legacy_p),
                    "--device", dev_str,
                    "--epochs", "2",
                    "--batch-size", "4",
                    "--ssl-per-batch", "2",
                    "--log-every", "100",
                    "--seed", "343",
                ]
            )
            self.assertEqual(res_res["start_epoch"], 1)
            self.assertEqual(res_res["last_completed_epoch"], 1)

            # Poison-proof checkpointing: NaN loss or NaN weight MUST NOT overwrite healthy latest.pt!
            orig_bytes = latest_p.read_bytes()
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            model = PinpointGen6UnifiedNet(cfg).to(dev)
            wrapper = pretrain_phase0c.Phase0CPretrainWrapper(cfg).to(dev)
            opt = pretrain_phase0c.HybridMuonAdamW(model.named_parameters(), use_muon=False)
            sched = pretrain_phase0c.WSDScheduler(opt, total_steps=4)
            scaler = torch.amp.GradScaler("cuda", enabled=False)
            pretrain_phase0c._save_phase0c_checkpoint(
                latest_p,
                epoch=99,
                step=999,
                cfg=cfg,
                model=model,
                wrapper=wrapper,
                opt=opt,
                sched=sched,
                scaler=scaler,
                last_losses={"loss_total": float("nan")},
            )
            self.assertEqual(latest_p.read_bytes(), orig_bytes, "NaN loss corrupted latest.pt!")
            with torch.no_grad():
                next(model.parameters()).fill_(float("nan"))
            pretrain_phase0c._save_phase0c_checkpoint(
                latest_p,
                epoch=99,
                step=999,
                cfg=cfg,
                model=model,
                wrapper=wrapper,
                opt=opt,
                sched=sched,
                scaler=scaler,
                last_losses={"loss_total": 1.0},
            )
            self.assertEqual(latest_p.read_bytes(), orig_bytes, "NaN model weights corrupted latest.pt!")

            # Phase-1 poison-proof checkpoint guard
            p1_latest = out_dir / "p1_latest.pt"
            p1_latest.write_bytes(b"healthy_p1_sentinel")
            p1_trainer = train_phase1_wsd.Phase1WSDTrainer(
                model, cfg, total_steps=4, enable_late_sam=False, amp_dtype=torch.float32
            )
            train_phase1_wsd._save_phase1_checkpoint(
                p1_latest,
                step=10,
                cfg=cfg,
                model=model,
                trainer=p1_trainer,
                last_metrics={"total_loss": 1.0},
                stage="phase1a_stable",
                epoch=0,
            )
            self.assertEqual(p1_latest.read_bytes(), b"healthy_p1_sentinel", "NaN weights corrupted Phase-1 latest.pt!")

    def test_stage343_fp16_scaler_cap_and_nonfinite_skip(self) -> None:
        """Stage 343: FP16 GradScaler caps scale <= 8192.0 and skips opt/EMA step on non-finite total_norm."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for FP16 GradScaler verification")
        dev = torch.device("cuda:0")
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = _write_micro_yaml(Path(tmp) / "micro_fp16.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            model = PinpointGen6UnifiedNet(cfg).to(dev)
            trainer = train_phase1_wsd.Phase1WSDTrainer(
                model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=torch.float16
            )
            self.assertTrue(trainer.scaler.is_enabled())
            trainer.scaler = torch.amp.GradScaler("cuda", init_scale=16384.0, growth_interval=1, enabled=True)
            obs_b = make_synthetic_gen6_batch(
                batch_size=4, clusters_per_event=16, bars_per_event=16, device=dev, seed=3439, scatter_cal_grid=True
            )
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
            step_out = trainer.train_step(obs_b, meta_b, amp_dtype=torch.float16)
            self.assertTrue(torch.isfinite(step_out["total_loss"]).item())
            self.assertLessEqual(float(trainer.scaler.get_scale()), 8192.0)

            # Force non-finite clip_grad_norm_ -> weights must stay unchanged & finite, scale halves!
            w_before = {k: v.detach().clone() for k, v in model.state_dict().items()}
            trainer.scaler.update(4096.0)
            with mock.patch("torch.nn.utils.clip_grad_norm_", return_value=torch.tensor(float("inf"), device=dev)):
                trainer.train_step(obs_b, meta_b, amp_dtype=torch.float16)
            self.assertLessEqual(float(trainer.scaler.get_scale()), 2048.0)
            for k, v in model.state_dict().items():
                self.assertTrue(torch.equal(v, w_before[k]), f"Non-finite skip modified parameter {k}!")

    def test_stage343_zero_param_invariance_and_bf16_fp32_bit_exact_noop(self) -> None:
        """Stage 343: 0 params/buffers changed in PinpointGen6UnifiedNet & FP16 guards are bit-exact no-op on FP32/BF16."""
        dev = torch.device(self._test_device_str())
        for rel_cfg in (
            "roadmap/gen6/configs/pilot_a_superjepa.yaml",
            "roadmap/gen6/configs/pilot_p0c_edmamba_pixjepa.yaml",
            "roadmap/gen6/configs/pilot_d1_ple_famo_muon.yaml",
        ):
            cfg, _ = load_gen6_yaml_bundle(rel_cfg)
            m = PinpointGen6UnifiedNet(cfg).to(dev)
            sd_keys = set(m.state_dict().keys())
            # Zero wrapper/EMA/predictor keys leaked into PinpointGen6UnifiedNet!
            for forbidden in ("jepa_predictor", "cal_jepa", "si_jepa", "ema_model", "vicreg", "koleo", "ring"):
                self.assertFalse(any(forbidden in k for k in sd_keys), f"Unexpected trunk key matching {forbidden}")
            self.assertEqual(len(cfg.config_sha256()), 64)

        # 1. Exact bit-for-bit full-model FP32 forward+backward invariance on CPU (100% deterministic, zero atomicAdd jitter)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = _write_micro_yaml(Path(tmp) / "micro_inv.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            obs_cpu = make_synthetic_gen6_batch(
                batch_size=2, clusters_per_event=12, bars_per_event=16, device="cpu", seed=3437, scatter_cal_grid=True
            )
            torch.manual_seed(3437)
            m_cur = PinpointGen6UnifiedNet(cfg).eval()
            m_ref = PinpointGen6UnifiedNet(cfg).eval()
            m_ref.load_state_dict(m_cur.state_dict())

            out_cur = m_cur(obs_cpu)
            (out_cur["logits7"].pow(2).mean() + out_cur["z_event_trunk"].float().pow(2).mean()).backward()
            with mock.patch("analysis.flavour.gen6.heads.ple_film_heads._is_fp16_active", return_value=False), mock.patch(
                "analysis.flavour.gen6.fusion.mcs_hgpf_uot._is_fp16_active", return_value=False
            ):
                out_ref = m_ref(obs_cpu)
                (out_ref["logits7"].pow(2).mean() + out_ref["z_event_trunk"].float().pow(2).mean()).backward()

            self.assertIn("moe_weights", out_cur)
            self.assertTrue(out_cur["moe_weights"].requires_grad)
            for k in ("logits7", "z_event_trunk", "st_h", "v_pv_mm"):
                diff = float((out_cur[k].float() - out_ref[k].float()).abs().max())
                self.assertEqual(diff, 0.0, f"CPU FP32 key={k} non-zero diff={diff}")
            for (n1, p1), (n2, p2) in zip(m_cur.named_parameters(), m_ref.named_parameters()):
                self.assertEqual(n1, n2)
                if p1.grad is not None or p2.grad is not None:
                    assert p1.grad is not None and p2.grad is not None
                    gdiff = float((p1.grad - p2.grad).abs().max())
                    self.assertEqual(gdiff, 0.0, f"CPU FP32 grad {n1} non-zero diff={gdiff}")

        # 2. Verify _is_fp16_active trigger & bit-exact CUDA FP32/BF16 head+SwiGLU no-op (max_abs_diff == 0.0)
        from analysis.flavour.gen6.fusion.mcs_hgpf_uot import SwiGLUFFN, _is_fp16_active

        x_probe = torch.randn((4, 64), dtype=torch.float32, device=dev)
        self.assertFalse(_is_fp16_active(x_probe))
        if dev.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                self.assertTrue(_is_fp16_active(x_probe))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                self.assertFalse(_is_fp16_active(x_probe))

        dtypes_to_check = [torch.float32]
        if dev.type == "cuda" and torch.cuda.is_bf16_supported():
            dtypes_to_check.append(torch.bfloat16)
        for dt in dtypes_to_check:
            use_amp = (dt == torch.bfloat16) and (dev.type == "cuda")
            torch.manual_seed(3438)
            h_cur = CleanMoE54StHeads(128, 128, d_cal=64, dropout=0.0).to(dev).eval()
            h_ref = CleanMoE54StHeads(128, 128, d_cal=64, dropout=0.0).to(dev).eval()
            h_ref.load_state_dict(h_cur.state_dict())
            ef = torch.randn((4, 128), device=dev)
            sh = torch.randn((4, 54, 64), device=dev)
            orr = torch.zeros((4, 8), device=dev)
            orr[:, 0] = 1.0
            va = torch.zeros((4, 3), device=dev)
            hsi = torch.ones((4,), dtype=torch.bool, device=dev)
            fm = torch.randn((4, 8), device=dev)

            with torch.amp.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
                o1 = h_cur(ef, sh, orr, va, hsi, fm)
            (o1["logits7"].pow(2).mean() + o1["z_event_trunk"].float().pow(2).mean()).backward()
            with mock.patch("analysis.flavour.gen6.heads.ple_film_heads._is_fp16_active", return_value=False), mock.patch(
                "analysis.flavour.gen6.fusion.mcs_hgpf_uot._is_fp16_active", return_value=False
            ):
                with torch.amp.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
                    o2 = h_ref(ef, sh, orr, va, hsi, fm)
                (o2["logits7"].pow(2).mean() + o2["z_event_trunk"].float().pow(2).mean()).backward()

            for k in ("logits7", "z_event_trunk", "v_pv_mm"):
                self.assertEqual(float((o1[k].float() - o2[k].float()).abs().max().cpu()), 0.0)
            for (n1, p1), (n2, p2) in zip(h_cur.named_parameters(), h_ref.named_parameters()):
                if p1.grad is not None or p2.grad is not None:
                    assert p1.grad is not None and p2.grad is not None
                    self.assertEqual(float((p1.grad - p2.grad).abs().max().cpu()), 0.0, f"{dt} grad {n1}")
            # Also verify SwiGLUFFN directly
            sw = SwiGLUFFN(64, dropout=0.0).to(dev).eval()
            with torch.amp.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
                y1 = sw(x_probe)
            with mock.patch("analysis.flavour.gen6.fusion.mcs_hgpf_uot._is_fp16_active", return_value=False):
                with torch.amp.autocast(device_type=dev.type, dtype=dt, enabled=use_amp):
                    y2 = sw(x_probe)
            self.assertEqual(float((y1.float() - y2.float()).abs().max().cpu()), 0.0)

    def test_stage343_audit_telemetry_nan_guard_ple_lb_koleo_empty_and_p1_resume_cap(self) -> None:
        """Stage 343 audit fixes: NaN-safe telemetry, PLE [0.2,0.2,0.2,0.4] LB target, KoLeo B=0 w/ keys, Phase-1 resume cap."""
        dev = torch.device(self._test_device_str())

        # 1. MAJOR-1: Phase0CHealthTelemetry filters NaN rows cleanly before svdvals (zero crash, finite return)
        tel = pretrain_phase0c.Phase0CHealthTelemetry(d_fuse=32, device=dev, capacity=16)
        z_good = torch.randn((8, 32), dtype=torch.float32, device=dev)
        z_bad = torch.full((2, 32), float("nan"), dtype=torch.float32, device=dev)
        tel.update(z_good)
        tel.update(z_bad)
        metrics = tel.compute_metrics()
        for k in ("erank", "pr", "cos_sim", "max_act", "moe_max"):
            self.assertTrue(np.isfinite(float(metrics[k])), f"Telemetry metric {k} non-finite after NaN row: {metrics}")
        self.assertGreater(float(metrics["erank"]), 1.0)
        # All-NaN ring -> safe zero fallback without crash
        tel_nan = pretrain_phase0c.Phase0CHealthTelemetry(d_fuse=16, device=dev, capacity=4)
        tel_nan.update(torch.full((4, 16), float("nan"), dtype=torch.float32, device=dev))
        m_nan = tel_nan.compute_metrics()
        self.assertEqual(float(m_nan["erank"]), 0.0)
        self.assertEqual(float(m_nan["max_act"]), 0.0)

        # 2. MAJOR-2: observable_film_ple LB target is exact [0.2, 0.2, 0.2, 0.4] (zero regime distortion)
        o_skew = torch.zeros((16, 8), dtype=torch.float32, device=dev)
        o_skew[:, 2] = 1.0  # 100% ScintOnly batch
        w_ple_opt = torch.tensor([[0.2, 0.2, 0.2, 0.4]], dtype=torch.float32, device=dev).expand(16, 4)
        w_regime_skew = torch.tensor([[0.05, 0.05, 0.70, 0.20]], dtype=torch.float32, device=dev).expand(16, 4)
        l_ple_opt = pretrain_phase0c.Phase0CPretrainWrapper._moe_load_balance_loss(
            w_ple_opt, o_skew, mtl_head_mode="observable_film_ple"
        )
        l_ple_skew = pretrain_phase0c.Phase0CPretrainWrapper._moe_load_balance_loss(
            w_regime_skew, o_skew, mtl_head_mode="observable_film_ple"
        )
        self.assertLess(float(l_ple_opt.cpu()), 1e-5, f"PLE LB not zero at [0.2,0.2,0.2,0.4]: {l_ple_opt}")
        self.assertGreater(float(l_ple_skew.cpu()), 0.30, f"PLE LB failed to penalize regime skew: {l_ple_skew}")
        # CleanMoE54St still prefers regime-aligned distribution over mismatched uniform
        l_moe_skew = pretrain_phase0c.Phase0CPretrainWrapper._moe_load_balance_loss(
            w_regime_skew, o_skew, mtl_head_mode="clean_moe_54st"
        )
        self.assertTrue(torch.isfinite(l_moe_skew).item())

        # 3. Minor-5: KoLeoLoss with B=0 and non-empty keys returns exact 0.0
        koleo = KoLeoLoss(eps=1e-4).to(dev)
        l_empty = koleo(torch.empty((0, 32), dtype=torch.float32, device=dev), keys=torch.randn((8, 32), device=dev))
        self.assertEqual(float(l_empty.cpu()), 0.0)

        # 4. Minor-1: Phase-1 FP16 resume caps loaded GradScaler scale at 8192.0
        if dev.type == "cuda":
            with tempfile.TemporaryDirectory() as tmp:
                tmp_p = Path(tmp)
                shard_dir = _write_tiny_r3_shard(tmp_p / "r00_cap", n_events=8, is_pure_ssl=False, seed=3431)
                cfg_path = _write_micro_yaml(tmp_p / "micro_cap.yaml")
                out_dir = tmp_p / "p1_cap_out"
                train_phase1_wsd.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out_dir),
                        "--device", "cuda:0",
                        "--batch-size", "4",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "0",
                        "--log-every", "100",
                        "--seed", "3431",
                    ]
                )
                latest_p = out_dir / "latest.pt"
                ck = torch.load(latest_p, map_location="cpu", weights_only=False)
                if "scaler_state_dict" in ck:
                    ck["scaler_state_dict"]["scale"] = 65536.0
                    torch.save(ck, latest_p)
                    res2 = train_phase1_wsd.main(
                        [
                            "--config", str(cfg_path),
                            "--smoke-test-only",
                            "--train-shards", str(shard_dir),
                            "--out-dir", str(out_dir),
                            "--resume", str(latest_p),
                            "--device", "cuda:0",
                            "--batch-size", "4",
                            "--epochs-stable", "1",
                            "--epochs-cooldown", "1",
                            "--log-every", "100",
                            "--seed", "3431",
                        ]
                    )
                    self.assertEqual(res2["start_epoch"], 1)
                    ck2 = torch.load(latest_p, map_location="cpu", weights_only=False)
                    self.assertLessEqual(float(ck2["scaler_state_dict"]["scale"]), 8192.0)

    def test_stage344_sopa_s_exact_gradient_pos_seen_and_global_pos_idx(self) -> None:
        """Stage 344: SOPA-S exact FCCO gradient, first-visit pos_seen, Huber hinge, and global unique pos_idx."""
        from analysis.flavour.gen6.losses_and_opt import HTSOPAPAUCLoss

        torch.manual_seed(34401)
        # 1. First-visit pos_seen: initializes log_v_pos_state directly to L_batch (no warmup drift from 0.0)
        #    AND non-positives sharing pos_idx=0 MUST NOT overwrite positive slot 0!
        sopa = HTSOPAPAUCLoss(
            n_pos_max=32,
            band_lambdas=(0.35, 0.85),
            huber_delta=2.0,
            gamma_s=0.25,
            r_clip=4.0,
        )
        is_tau = torch.tensor([True, True, False, False, False, False], dtype=torch.bool)
        # Deliberately put pos_idx=0 on negatives to verify zero overwrite
        pos_idx = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.int64)
        ht_w = torch.tensor([1.0, 2.0, 1.0, 1.5, 0.5, 1.0], dtype=torch.float32)

        s1 = torch.tensor([0.5, -0.2, 0.8, 0.1, -0.5, 1.2], dtype=torch.float32, requires_grad=True)
        l1 = sopa(s1, {"is_tau": is_tau, "pos_idx": pos_idx, "ht_weight": ht_w})
        self.assertTrue(torch.isfinite(l1).item())
        self.assertTrue(bool(sopa.pos_seen[0, 0].item()) and bool(sopa.pos_seen[1, 0].item()))
        self.assertFalse(bool(sopa.pos_seen[2, 0].item()))

        # Compute exact L_batch for step 1 and verify pos_seen stored exact L_batch (not 0.25*L_batch)
        with torch.no_grad():
            diff1 = s1.detach()[:, None] - s1.detach()[None, :]
            u1 = torch.relu(1.0 - diff1)
            pl1 = torch.where(u1 <= 2.0, u1.pow(2), 4.0 * u1 - 4.0)
            w_neg_n = ht_w[2:] / ht_w[2:].sum()
            l_ref_b0 = torch.logsumexp(pl1[:2, 2:] / 0.35 + torch.log(w_neg_n)[None, :], dim=1)
        self.assertLess(float((sopa.log_v_pos_state[:2, 0] - l_ref_b0).abs().max()), 1e-5)

        # 2. Exact steady-state SOPA-S gradient: grad(r_i * lam * L_batch) == (lam / u_i^t) * grad(g_hat)
        s2 = torch.tensor([0.6, -0.1, 0.7, 0.2, -0.4, 1.1], dtype=torch.float32, requires_grad=True)
        l2 = sopa(s2, {"is_tau": is_tau, "pos_idx": pos_idx, "ht_weight": ht_w})
        l2.backward()
        g_auto = s2.grad.detach().clone()

        # Reference exact linear-space SOPA-S FCCO gradient
        s2_ref = s2.detach().clone().requires_grad_(True)
        diff2 = s2_ref[:, None] - s2_ref[None, :]
        u2 = torch.relu(1.0 - diff2)
        pl2 = torch.where(u2 <= 2.0, u2.pow(2), 4.0 * u2 - 4.0)
        w_pos = ht_w[:2]
        w_neg = ht_w[2:] / ht_w[2:].sum()
        fcco_surr = torch.zeros(())
        for b_idx, (lam, alpha_b) in enumerate(((0.35, 0.55), (0.85, 0.45))):
            # Use post-step-2 u_i^t directly from log_v_pos_state
            log_u_t = sopa.log_v_pos_state[:2, b_idx].detach()
            g_hat = (w_neg[None, :] * torch.exp(pl2[:2, 2:] / lam)).sum(dim=1)
            u_t = torch.exp(log_u_t)
            fcco_surr = fcco_surr + alpha_b * ((w_pos * (lam / u_t) * g_hat).sum() / w_pos.sum())
        fcco_surr.backward()
        g_ref = s2_ref.grad.detach()
        rel_err = float((g_auto - g_ref).abs().max() / g_ref.abs().max().clamp_min(1e-6))
        self.assertLess(rel_err, 1e-4, f"SOPA-S gradient deviated from exact FCCO: rel_err={rel_err:.3e}")

        # 3. Global unique pos_idx across 2 concatenated shards (no shard-local collision!)
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sh0 = _write_tiny_r3_shard(tmp_p / "r00", n_events=8, is_pure_ssl=False, seed=3441)
            sh1 = _write_tiny_r3_shard(tmp_p / "r01", n_events=8, is_pure_ssl=False, seed=3442)
            # Write colliding shard-local pos_idx (0..1 in both shards)
            for sh in (sh0, sh1):
                np.save(sh / "pos_idx.npy", np.array([0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int64))
            cfg_path = _write_micro_yaml(tmp_p / "micro_s344.yaml")
            res = train_phase2_tail.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(sh0), str(sh1),
                    "--out-dir", str(tmp_p / "p2_global_pos"),
                    "--device", dev_str,
                    "--batch-size", "8",
                    "--cache-batch-size", "8",
                    "--epochs", "1",
                    "--log-every", "100",
                ]
            )
            self.assertEqual(res["status"], "completed_smoke")
            self.assertEqual(res["feature_mode"], "rich_pre_moe")
            self.assertEqual(res["nuis_storage"], "delta")

    def test_stage344_scale_invariant_tail_refined_inferno_and_warm_start(self) -> None:
        """Stage 344: Scale-invariant INFERNO grad == d/dphi log([I^-1]_00), tail quantiles, and exact chunked warm_start."""
        from analysis.flavour.gen6.losses_and_opt import UnbinnedProfileINFERNOv2Loss

        torch.manual_seed(34402)
        B = 256
        P = 5
        inf_v2 = UnbinnedProfileINFERNOv2Loss(
            n_nuis=P,
            n_bins_per_regime=8,
            ema_beta=1.0,
            scale_invariant_log_var=True,
            tail_refined_quantiles=True,
        )
        inf_unif = UnbinnedProfileINFERNOv2Loss(
            n_nuis=P,
            n_bins_per_regime=8,
            ema_beta=1.0,
            scale_invariant_log_var=False,
            tail_refined_quantiles=False,
        )
        is_sig = torch.zeros((B,), dtype=torch.bool)
        is_sig[:40] = True
        reg = torch.arange(B, dtype=torch.int64) % 4
        scores = torch.randn((B,), dtype=torch.float32) * 1.8 + is_sig.float() * 2.5
        dg = torch.randn((B, P), dtype=torch.float32) * 0.2

        # 1. Tail-refined background quantiles push top edge well into the right tail vs uniform
        inf_v2.update_edges_from_scores(scores, reg, is_sig=is_sig)
        inf_unif.update_edges_from_scores(scores, reg)
        self.assertGreater(
            float(inf_v2.regime_edges_fp64[:, -1].mean()),
            float(inf_unif.regime_edges_fp64[:, -1].mean()) + 0.5,
        )

        # 2. Scale-invariant loss == -1.0 when I_batch == I_bar and exact FD grad == d/dphi log([I^-1]_00)
        s_req = scores.clone().requires_grad_(True)
        meta = {"is_tau": is_sig, "regime_obs_id": reg, "ht_weight": torch.ones((B,), dtype=torch.float32)}
        loss_v2, _ = inf_v2(s_req, dg, meta, update_ema=False)
        self.assertAlmostEqual(float(loss_v2.detach()), -1.0, places=4)
        loss_v2.backward()
        g_an = s_req.grad.detach().double()

        v = torch.randn((B,), dtype=torch.float64)
        v = v / v.norm()
        eps = 1e-4
        with torch.no_grad():
            def _log_inv00(sv: torch.Tensor) -> float:
                i_m, _, _ = inf_v2.compute_fisher_fp64(sv, dg, is_sig, reg, ht_weight=meta["ht_weight"])
                e0 = torch.zeros((i_m.shape[0],), dtype=torch.float64)
                e0[0] = 1.0
                return float(torch.log(torch.linalg.solve(i_m, e0)[0]))

            fd = (_log_inv00(scores.double() + eps * v) - _log_inv00(scores.double() - eps * v)) / (2.0 * eps)
        an = float((g_an * v).sum())
        self.assertLess(abs(an - fd) / max(abs(fd), abs(an), 1e-3), 1e-3)

        # 3. Chunked warm_start_fisher matches single-shot compute_fisher_fp64 to < 1e-10 FP64 precision
        ws = inf_v2.warm_start_fisher(scores, dg, meta, chunk_size=37)
        i_single, _, _ = inf_v2.compute_fisher_fp64(scores, dg, is_sig, reg, ht_weight=meta["ht_weight"])
        max_diff = float((ws["i_full_fp64"] - i_single).abs().max())
        self.assertLess(max_diff, 1e-10, f"Chunked warm_start_fisher mismatch: {max_diff:.3e}")

        # 4. Soft-clamped delta_g_nuis stays strictly finite under extreme 1e4 outliers
        dg_huge = dg.clone()
        dg_huge[0] = 1e4
        loss_h, _ = inf_v2(scores, dg_huge, meta, update_ema=False)
        self.assertTrue(torch.isfinite(loss_h).item())

    def test_stage344_total_bg_mixture_martingale_preserves_charm_hierarchy(self) -> None:
        """Stage 344: Total-BG mixture martingale vanishes at Bayes optimum where E_charm[L] > 1 > E_light[L]."""
        from analysis.flavour.gen6.losses_and_opt import MartingaleTailGuard, compute_mc_log_prior_by_regime

        # Construct exact total-BG mixture: 20% charm with L = 3.0, 80% light with L = 0.5 -> E_bg[L] = 0.2*3 + 0.8*0.5 = 1.0!
        n_sig, n_charm, n_light = 40, 80, 320
        n_tot = n_sig + n_charm + n_light
        y4 = torch.cat(
            [
                torch.full((n_sig,), 2, dtype=torch.int64),
                torch.full((n_charm,), 1, dtype=torch.int64),
                torch.full((n_light,), 0, dtype=torch.int64),
            ]
        )
        bg_pid = torch.cat(
            [
                torch.zeros((n_sig,), dtype=torch.int64),
                torch.full((n_charm,), 1, dtype=torch.int64),  # eCC_charm
                torch.zeros((n_light,), dtype=torch.int64),     # eCC_light
            ]
        )
        reg = torch.full((n_tot,), 2, dtype=torch.int64)
        lp_reg, lp_glob = compute_mc_log_prior_by_regime(y4 == 2, reg)
        self.assertAlmostEqual(float(lp_reg[2]), float(np.log(40.0 / 400.0)), places=5)
        self.assertAlmostEqual(lp_glob, float(np.log(40.0 / 400.0)), places=5)

        g_llr = torch.cat(
            [
                torch.full((n_sig,), 2.0, dtype=torch.float32),
                torch.full((n_charm,), float(np.log(3.0)), dtype=torch.float32),
                torch.full((n_light,), float(np.log(0.5)), dtype=torch.float32),
            ]
        )
        scores = g_llr + lp_reg[2]
        meta = {"label_4": y4, "bg_proc_id": bg_pid, "regime_obs_id": reg}

        mart_v2 = MartingaleTailGuard(
            g_cap=5.5,
            eta_tail=0.25,
            total_bg_mixture=True,
            min_regime_bg=50,
            log_prior_mc_by_regime=lp_reg,
        )
        mart_legacy = MartingaleTailGuard(
            g_cap=4.8,
            eta_tail=0.25,
            total_bg_mixture=False,
            log_prior_mc_by_regime=lp_reg,
        )
        l_v2 = float(mart_v2(scores, meta).detach())
        l_leg = float(mart_legacy(scores, meta).detach())
        self.assertLess(l_v2, 1e-5, f"Total-BG mixture martingale non-zero at exact Bayes optimum: {l_v2}")
        self.assertGreater(l_leg, 1.0, f"Legacy per-process martingale unexpectedly ignored charm/light hierarchy: {l_leg}")

        # Verify gentle quadratic-only tail cap above 5.5 (and zero below 5.5)
        s_tail = scores.clone()
        s_tail[n_sig] = 6.5 + lp_reg[2]  # g_llr = 6.5 -> excess = 1.0
        l_tail = float(mart_v2(s_tail, meta).detach())
        self.assertTrue(np.isfinite(l_tail))
        self.assertGreater(l_tail, l_v2)

    def test_stage344_rich_pre_moe_zero_digitizer_mismatch_and_eval_autodetect(self) -> None:
        """Stage 344: rich_pre_moe (zero s_tau shortcut), active-5 delta caching (0 mismatch vs eval), & v1/v2 autodetect."""
        from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
        from analysis.flavour.gen6.heads.tail_hydralora import (
            SpectralTailHydraLoRAWrapper,
            build_active_det_nuis_shifts,
            extract_tail_features,
        )

        dev = torch.device(self._test_device_str())
        torch.manual_seed(34404)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cfg_path = _write_micro_yaml(tmp_p / "micro_rich.yaml")
            cfg, raw_yaml = load_gen6_yaml_bundle(cfg_path)
            stage1 = PinpointGen6UnifiedNet(cfg).to(dev).eval()
            wrapper = SpectralTailHydraLoRAWrapper(
                stage1,
                rank=8,
                max_spectral_norm=0.25,
                n_top_blocks=2,
                delta_clip=3.0,
                feature_mode="rich_pre_moe",
            ).to(dev)
            self.assertFalse(wrapper.use_s_base)
            self.assertTrue(wrapper.spectral_cap_head)
            self.assertEqual(wrapper.d_feat_total, 2 * cfg.d_fuse + 160)

            b = make_synthetic_gen6_batch(
                batch_size=4, clusters_per_event=16, bars_per_event=16, device=dev, seed=34404, scatter_cal_grid=True
            )
            with torch.no_grad():
                out_s1 = stage1(b)
                f_orig = extract_tail_features(out_s1, b, "rich_pre_moe", d_trunk=cfg.d_fuse)
                self.assertEqual(tuple(f_orig.shape), (4, 2 * cfg.d_fuse + 160))
                # Zero s_tau / logits7 / proc5_logits / probs4 shortcut!
                out_pert = dict(out_s1)
                out_pert["s_tau"] = out_s1["s_tau"] + 123.4
                out_pert["logits7"] = out_s1["logits7"] - 99.0
                out_pert["proc5_logits"] = out_s1["proc5_logits"] + 77.0
                out_pert["probs4"] = torch.zeros_like(out_s1["probs4"])
                f_pert = extract_tail_features(out_pert, b, "rich_pre_moe", d_trunk=cfg.d_fuse)
                self.assertEqual(float((f_orig - f_pert).abs().max().cpu()), 0.0)

            # Active-5 delta cache: raw nominal matches e2e eval to < 1e-5!
            dig = DifferentiablePinpointDigitizer().to(dev)
            shifts5 = build_active_det_nuis_shifts()
            self.assertEqual(tuple(shifts5.shape), (5, 6))
            cache = wrapper.precompute_frozen_trunk_cache(
                [{k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in b.items()}],
                digitizer=dig,
                nu_det_shifts=shifts5,
                device=dev,
                cache_dtype=torch.float16,
                nuis_storage="delta",
            )
            self.assertEqual(tuple(cache["h_l0_nominal"].shape), (4, 2 * cfg.d_fuse + 160))
            self.assertEqual(tuple(cache["h_l0_nuis_delta"].shape), (4, 5, 2 * cfg.d_fuse + 160))
            self.assertEqual(tuple(cache["s_tau_nuis_delta"].shape), (4, 5))
            with torch.no_grad():
                e2e_s_tau = stage1(b)["s_tau"].float().cpu()
                mismatch = float((cache["s_tau_frozen"] - e2e_s_tau).abs().max())
            self.assertLess(mismatch, 1e-5, f"Digitizer nominal mismatch > 1e-5: {mismatch:.3e}")

            # forward_from_cached_trunk with delta tangents produces finite s_np, delta_g_nuis, and live grads
            out_c = wrapper.forward_from_cached_trunk(
                cache["h_l0_nominal"].to(dev),
                cache["s_tau_frozen"].to(dev),
                cache["regime_obs_id"].to(dev),
                h_l0_nuis_delta=cache["h_l0_nuis_delta"].to(dev),
                s_tau_nuis_delta=cache["s_tau_nuis_delta"].to(dev),
            )
            self.assertEqual(tuple(out_c["delta_g_nuis"].shape), (4, 5))
            self.assertEqual(float(out_c["delta_phi"].abs().max().cpu()), 0.0)
            (out_c["s_np"].pow(2).mean() + out_c["delta_g_nuis"].pow(2).mean()).backward()
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().max().cpu()) > 0.0 for p in wrapper.parameters() if p.requires_grad))

            # Auto-detect BOTH legacy v1 (no metadata) and new v2 checkpoints in eval_and_profile
            v1_wrap = SpectralTailHydraLoRAWrapper(stage1, rank=4, max_spectral_norm=0.25, n_top_blocks=2, feature_mode="trunk_only").to(dev)
            v1_sd = {k: v for k, v in v1_wrap.state_dict().items() if not k.startswith("frozen_stage1_model.")}
            kw_v1 = eval_and_profile._infer_phase2_wrapper_kwargs({"lora_state_dict": v1_sd}, v1_sd, raw_yaml, cfg.d_fuse)
            self.assertEqual(kw_v1["feature_mode"], "trunk_only")
            self.assertTrue(kw_v1["use_s_base"])
            self.assertFalse(kw_v1["spectral_cap_head"])
            self.assertEqual(kw_v1["delta_clip"], 5.0)

            v2_sd = {k: v for k, v in wrapper.state_dict().items() if not k.startswith("frozen_stage1_model.")}
            kw_v2 = eval_and_profile._infer_phase2_wrapper_kwargs({"lora_state_dict": v2_sd}, v2_sd, raw_yaml, cfg.d_fuse)
            self.assertEqual(kw_v2["feature_mode"], "rich_pre_moe")
            self.assertFalse(kw_v2["use_s_base"])
            self.assertTrue(kw_v2["spectral_cap_head"])
            self.assertEqual(kw_v2["delta_clip"], 3.0)

            # evaluate_dataset attaches phase2_delta_phi_stats when evaluating wrapper
            shard_dir = _write_tiny_r3_shard(tmp_p / "r00_ev", n_events=8, is_pure_ssl=False, seed=34405)
            sc = eval_and_profile.evaluate_dataset(wrapper, [shard_dir], batch_size=4, device=dev)
            self.assertIn("phase2_delta_phi_stats", sc)
            self.assertIn("sat_frac", sc["phase2_delta_phi_stats"])
            self.assertIn("std_ratio_bulk", sc["phase2_delta_phi_stats"])

    def test_stage344_phase2_trainer_50step_health_and_zero_main_head_drift(self) -> None:
        """Stage 344: 50-step Phase2TailTrainer real-MC-prior health check (<2% sat, std_ratio, 0.0 Stage-1 drift)."""
        from analysis.flavour.gen6.losses_and_opt import compute_mc_log_prior_by_regime

        dev = torch.device(self._test_device_str())
        torch.manual_seed(34406)
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = _write_micro_yaml(Path(tmp) / "micro_50s.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            stage1 = PinpointGen6UnifiedNet(cfg).to(dev).eval()
            w0_snap = {k: v.detach().clone() for k, v in stage1.named_parameters()}

            # Realistic MC prior (~9% tau, 91% bg) with calibrated Stage-1 s_tau and active-5 delta tangents
            n_tot = 512
            d_rich = 2 * cfg.d_fuse + 160
            is_tau = torch.zeros((n_tot,), dtype=torch.bool, device=dev)
            is_tau[:46] = True
            y4 = torch.randint(0, 4, (n_tot,), device=dev)
            y4[is_tau] = 2
            y4[(~is_tau) & (y4 == 2)] = 1
            bg_pid = torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
            reg = torch.full((n_tot,), 2, dtype=torch.int64, device=dev)
            reg[:64] = 0
            reg[64:160] = 3

            # Construct calibrated s_tau from exact Gaussian LLR: p(z|tau)=N(1.5,1), p(z|bg)=N(0,1)
            # -> log(p(z|tau)/p(z|bg)) = 1.5*z - 1.125 -> E_bg[exp(g_llr)] == 1.000!
            z_lat = torch.randn((n_tot,), device=dev) + is_tau.float() * 1.5
            lp_reg, lp_glob = compute_mc_log_prior_by_regime(is_tau, reg)
            s_tau = (1.5 * z_lat - 1.125) + lp_reg.to(dev)[reg]
            # Rich features contain an additional informative tail direction for Phase-2 to learn!
            h_nom = torch.randn((n_tot, d_rich), device=dev) * 0.4
            h_nom[:, 0] = z_lat
            h_nom[:, cfg.d_fuse] = is_tau.float() * 1.2 + torch.randn((n_tot,), device=dev) * 0.5
            dh_nuis = torch.randn((n_tot, 5, d_rich), device=dev) * 0.02
            ds_nuis = torch.randn((n_tot, 5), device=dev) * 0.05
            pos_idx = (torch.cumsum(is_tau.long(), dim=0) - 1).clamp_min(0)

            trainer = train_phase2_tail.Phase2TailTrainer(
                stage1,
                rank=8,
                max_spectral_norm=0.25,
                n_top_blocks=2,
                delta_clip=3.0,
                feature_mode="rich_pre_moe",
                n_nuis=5,
                lr=5e-4,
                total_steps=50,
                lambda_inferno=0.20,
                lambda_mart=0.30,
                lambda_kl=0.02,
                log_prior_mc_by_regime=lp_reg,
            )
            trainer.mart_loss.set_log_prior_by_regime(lp_reg, lp_glob)
            trainer.inferno_loss.update_edges_from_scores(s_tau, reg, is_sig=is_tau)
            meta_all = {
                "is_tau": is_tau,
                "label_4": y4,
                "bg_proc_id": bg_pid,
                "regime_obs_id": reg,
                "pos_idx": pos_idx,
                "ht_weight": torch.ones((n_tot,), device=dev),
            }
            loss_mart0 = float(trainer.mart_loss(s_tau, meta_all).detach().cpu())
            self.assertLess(loss_mart0, 0.25, f"Step-0 martingale loss inflated under exact MC prior: {loss_mart0}")
            trainer.inferno_loss.warm_start_fisher(s_tau, ds_nuis, meta_all)

            last_out: dict[str, torch.Tensor] = {}
            for _ in range(50):
                last_out = trainer.train_step_from_cache(
                    h_nom,
                    s_tau,
                    reg,
                    meta_all,
                    h_l0_nuis_delta=dh_nuis,
                    s_tau_nuis_delta=ds_nuis,
                )

            m = {k: float(v.detach().cpu()) for k, v in last_out.items()}
            self.assertTrue(all(np.isfinite(val) for val in m.values()), f"Non-finite metrics after 50 steps: {m}")
            self.assertLess(m["sat_frac"], 0.02, f"Excessive saturation after 50 steps: {m['sat_frac']:.4f}")
            self.assertLess(m["tail_sat_frac"], 0.05, f"Excessive tail saturation after 50 steps: {m['tail_sat_frac']:.4f}")
            self.assertGreaterEqual(m["std_ratio_all"], 0.70, f"Overall collapse: {m['std_ratio_all']:.4f}")
            self.assertLessEqual(m["std_ratio_all"], 1.40, f"Overall blowup: {m['std_ratio_all']:.4f}")
            self.assertGreaterEqual(m["std_ratio_bulk"], 0.70, f"Bulk collapse: {m['std_ratio_bulk']:.4f}")
            self.assertLessEqual(m["std_ratio_bulk"], 1.40, f"Bulk blowup: {m['std_ratio_bulk']:.4f}")
            self.assertGreater(m["delta_phi_std"], 1e-3, f"Dead delta_phi learning: {m['delta_phi_std']:.3e}")
            self.assertGreater(m["grad_norm"], 1e-5)

            # Bit-exact 0.0000 drift on ALL Stage-1 weights!
            for name, p in stage1.named_parameters():
                self.assertTrue(torch.equal(p.detach(), w0_snap[name]), f"Stage-1 weight {name} drifted!")

    def test_stage345_bounded_sopa_anti_contraction_and_zero_ema_freeze(self) -> None:
        """Stage 345: Bounded-score SOPA anti-contraction (loss(0.4*s) > loss(1.0*s)) & gamma_s=1.0 zero-EMA-freeze."""
        from analysis.flavour.gen6.losses_and_opt import HTSOPAPAUCLoss

        torch.manual_seed(34501)
        # 1. Pure bounded SOPA anti-contraction on separated scores: shrinking s -> 0.4*s increases loss!
        n_pos, n_neg = 40, 360
        is_tau = torch.zeros((n_pos + n_neg,), dtype=torch.bool)
        is_tau[:n_pos] = True
        s_sep = torch.cat([
            torch.randn((n_pos,)) * 0.4 + 1.2,
            torch.randn((n_neg,)) * 0.5 - 1.5,
        ])
        pos_idx = (torch.cumsum(is_tau.long(), dim=0) - 1).clamp_min(0)
        meta_sep = {"is_tau": is_tau, "pos_idx": pos_idx, "ht_weight": torch.ones_like(s_sep)}

        sopa_b = HTSOPAPAUCLoss(
            n_pos_max=128,
            bounded_score_mode=True,
            score_center=-0.3,
            score_temp=1.5,
            margin=0.25,
            band_lambdas=(0.04, 0.12),
            gamma_s=1.0,
        )
        l_10 = float(sopa_b(s_sep, meta_sep).detach())
        l_04 = float(sopa_b(0.4 * s_sep, meta_sep).detach())
        self.assertGreater(l_04, l_10, f"Bounded SOPA failed anti-contraction on separated scores: l(0.4)={l_04} <= l(1.0)={l_10}")

        # 2. Combined bounded SOPA + logit_l2 anchor anti-contraction on realistic negative-mean overlapping logits
        n_tot = 1024
        is_tau_r = torch.zeros((n_tot,), dtype=torch.bool)
        is_tau_r[:92] = True
        s_real = torch.randn((n_tot,)) * 1.3 - 2.9 + is_tau_r.float() * 1.4
        meta_real = {
            "is_tau": is_tau_r,
            "pos_idx": (torch.cumsum(is_tau_r.long(), dim=0) - 1).clamp_min(0),
            "ht_weight": torch.ones_like(s_real),
        }

        def _total_v3(c_scale: float) -> float:
            sc = c_scale * s_real
            dp = sc - s_real
            tail_m = (s_real >= -0.30).float()
            l_anc = (dp.pow(2).mean() + 1.5 * (dp.pow(2) * tail_m).sum() / tail_m.sum().clamp_min(1.0))
            return float((0.50 * sopa_b(sc, meta_real) + 0.25 * l_anc).detach())

        tot_10 = _total_v3(1.0)
        tot_08 = _total_v3(0.8)
        tot_06 = _total_v3(0.6)
        tot_04 = _total_v3(0.4)
        tot_02 = _total_v3(0.2)
        self.assertGreater(tot_08, tot_10)
        self.assertGreater(tot_06, tot_08)
        self.assertGreater(tot_04, tot_06)
        self.assertGreater(tot_02, tot_04)

        # 3. gamma_s=1.0 zero-EMA-freeze: poisoned log_v_pos_state=+50.0 MUST NOT attenuate loss or gradient!
        sopa_clean = HTSOPAPAUCLoss(n_pos_max=128, bounded_score_mode=True, gamma_s=1.0)
        sopa_poison = HTSOPAPAUCLoss(n_pos_max=128, bounded_score_mode=True, gamma_s=1.0)
        with torch.no_grad():
            sopa_poison.log_v_pos_state.fill_(50.0)
            sopa_poison.pos_seen.fill_(True)

        s_a = s_sep.clone().requires_grad_(True)
        s_b = s_sep.clone().requires_grad_(True)
        la = sopa_clean(s_a, meta_sep)
        lb = sopa_poison(s_b, meta_sep)
        la.backward()
        lb.backward()
        self.assertAlmostEqual(float(la.detach()), float(lb.detach()), places=6)
        self.assertLess(float((s_a.grad - s_b.grad).abs().max()), 1e-6)
        self.assertGreater(float(s_b.grad.norm()), 1e-4)

    def test_stage345_logit_l2_uniform_bulk_tail_curvature(self) -> None:
        """Stage 345: logit_l2 anchor gives O(1) curvature across bulk & 1.5x extra tail curvature vs vanishing Bernoulli KL."""
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = _write_micro_yaml(Path(tmp) / "micro_anc.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            stage1 = PinpointGen6UnifiedNet(cfg).eval()
            tr_l2 = train_phase2_tail.Phase2TailTrainer(stage1, rank=4, n_top_blocks=2, anchor_mode="logit_l2")
            tr_kl = train_phase2_tail.Phase2TailTrainer(stage1, rank=4, n_top_blocks=2, anchor_mode="bernoulli_kl")

            # 10 events: 8 bulk (s_tau = -4.0) + 2 tail (s_tau = +1.0)
            s_base = torch.tensor([-4.0] * 8 + [1.0] * 2, dtype=torch.float32)
            dp0 = torch.zeros_like(s_base, requires_grad=True)
            l0 = tr_l2.compute_anchor_loss(s_base + dp0, s_base, dp0)
            self.assertEqual(float(l0.detach()), 0.0)
            g0 = torch.autograd.grad(l0, dp0, create_graph=True)[0]
            self.assertEqual(float(g0.abs().max().detach()), 0.0)

            # Exact Hessian diagonal at delta_phi = 0
            h_bulk_l2 = float(torch.autograd.grad(g0[0], dp0, retain_graph=True)[0][0].detach())
            h_tail_l2 = float(torch.autograd.grad(g0[8], dp0, retain_graph=False)[0][8].detach())
            # Exact analytical values: bulk = 2/10 = 0.20, tail = 2/10 + 1.5*(2/2) = 1.70
            self.assertAlmostEqual(h_bulk_l2, 0.20, places=5)
            self.assertAlmostEqual(h_tail_l2, 1.70, places=5)

            # Compare bulk curvature against Bernoulli KL (p(1-p)/N ~ 0.00176 -> >100x weaker!)
            dp_kl = torch.zeros_like(s_base, requires_grad=True)
            l_kl = tr_kl.compute_anchor_loss(s_base + dp_kl, s_base, dp_kl)
            g_kl = torch.autograd.grad(l_kl, dp_kl, create_graph=True)[0]
            h_bulk_kl = float(torch.autograd.grad(g_kl[0], dp_kl, retain_graph=False)[0][0].detach())
            self.assertGreater(h_bulk_l2, 50.0 * h_bulk_kl)

    def test_stage345_mid_epoch_eval_every_steps_and_val_shards_r11_rejection(self) -> None:
        """Stage 345: mid-epoch --eval-every-steps saves best_r10.pt, removes dContam penalty, and rejects r11 val-shards."""
        dev_str = self._test_device_str()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            sh_r00 = _write_tiny_r3_shard(tmp_p / "r00", n_events=16, is_pure_ssl=False, seed=3451)
            sh_r10 = _write_tiny_r3_shard(tmp_p / "r10", n_events=16, is_pure_ssl=False, seed=3452)
            sh_r11 = _write_tiny_r3_shard(tmp_p / "r11", n_events=16, is_pure_ssl=False, seed=3453)
            # Tag r10 and r11 manifests & r_mod20.npy accurately
            for sh_dir, r_val in ((sh_r10, 10), (sh_r11, 11)):
                np.save(sh_dir / "r_mod20.npy", np.full((16,), r_val, dtype=np.int64))
                mf = json.loads((sh_dir / "manifest.json").read_text(encoding="utf-8"))
                mf["r_mod20"] = r_val
                (sh_dir / "manifest.json").write_text(json.dumps(mf), encoding="utf-8")

            # 1. Governance guard: r10 accepted, r11 rejected in non-smoke mode!
            train_phase2_tail._assert_val_shards_are_r10([str(sh_r10)])
            with self.assertRaises(ValueError):
                train_phase2_tail._assert_val_shards_are_r10([str(sh_r11)])

            cfg_path = _write_micro_yaml(tmp_p / "micro_s345.yaml")
            with mock.patch.object(
                train_phase2_tail,
                "enforce_startup_governance",
                return_value=(mock.MagicMock(__enter__=lambda s: s, __exit__=lambda *a: False), {"mocked": True}),
            ):
                with self.assertRaises(ValueError):
                    train_phase2_tail.main(
                        [
                            "--config", str(cfg_path),
                            "--train-shards", str(sh_r00),
                            "--val-shards", str(sh_r11),
                            "--out-dir", str(tmp_p / "p2_reject_r11"),
                            "--device", dev_str,
                        ]
                    )

            # 2. Mid-epoch --eval-every-steps 2 with --max-steps 3 triggers mid-epoch eval at step=2 & saves best_r10.pt
            #    AND verify lower Charm_vs_Light_Contam (-0.025) is NOT penalized when health & Tau_vs_W184_Charm pass!
            out_dir = tmp_p / "p2_mid_eval"
            fake_base = {
                "t_at_1pct_fpr": 0.150,
                "t_at_0p1pct_fpr": 0.050,
                "front30_t_at_1pct_fpr": 0.170,
                "Tau_vs_W184_Charm": 0.720,
                "Charm_vs_Light_Contam_on_s_tau": 0.550,
                "dp_sat_frac": 0.0,
                "dp_tail_sat_frac": 0.0,
                "dp_std_ratio_all": 1.0,
                "dp_std_ratio_bulk": 1.0,
                "dp_std": 0.0,
            }
            fake_mid = {
                "t_at_1pct_fpr": 0.152,
                "t_at_0p1pct_fpr": 0.052,
                "front30_t_at_1pct_fpr": 0.171,
                "Tau_vs_W184_Charm": 0.720,
                "Charm_vs_Light_Contam_on_s_tau": 0.525,  # -0.025 lower BG charm contam -> MUST BE ALLOWED!
                "dp_sat_frac": 0.001,
                "dp_tail_sat_frac": 0.005,
                "dp_std_ratio_all": 0.98,
                "dp_std_ratio_bulk": 0.99,
                "dp_std": 0.12,
            }
            call_n = {"k": 0}

            def _mock_sc(*_a: object, **_kw: object) -> dict[str, float]:
                call_n["k"] += 1
                return dict(fake_base if call_n["k"] == 1 else fake_mid)

            with mock.patch.object(train_phase2_tail, "_compute_val_scorecard_from_scores", side_effect=_mock_sc):
                res = train_phase2_tail.main(
                    [
                        "--config", str(cfg_path),
                        "--smoke-test-only",
                        "--train-shards", str(sh_r00),
                        "--val-shards", str(sh_r10),
                        "--out-dir", str(out_dir),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--cache-batch-size", "8",
                        "--epochs", "1",
                        "--max-steps", "3",
                        "--eval-every-steps", "2",
                        "--anchor-mode", "logit_l2",
                        "--lambda-anchor", "0.25",
                        "--log-every", "100",
                    ]
                )
            self.assertEqual(res["steps_executed"], 3)
            self.assertEqual(res["val_eval_count"], 1)
            self.assertEqual(res["best_r10_step"], 2)
            self.assertEqual(res["best_r10_epoch"], 1)
            self.assertEqual(res["anchor_mode"], "logit_l2")
            self.assertTrue(bool(res["best_r10_metrics"]["is_healthy"]))
            self.assertTrue((out_dir / "phase2_hydralora_best_r10.pt").is_file())

    def test_gen72b_no_dv_phantom_gradient_and_maskformer_step0_active(self) -> None:
        """Gen7.2b regression guard:
        (a) Production `Phase1WSDTrainer.compute_four_losses` MUST produce exact `0.0` diff in
            `grad(l4[1], out["v_pv_mm"])` between `has_true_sv=0` and `has_true_sv=1` for BOTH
            (i) `true_sv_xyz_mm` + `vertex_xyz_mm` (incl. `trk_mask=all-False` finite `best5_slots`)
            AND (ii) `tau_decay_L3d_mm` without `true_sv_xyz_mm`, permanently blocking BOTH forward
            and reverse-sign phantom PV gradients;
        (b) Fresh Step-0 `_Gen7MaskFormerTrackHead` + `Gen7BilloirNDIVE` MUST produce active
            multi-plane tracks (`has_2pl=True`, `trk_mask.sum(dim=1) >= 2`) with zero cold-start deadlock.
        """
        from analysis.flavour.gen6.encoders.silicon_gen7 import Gen7VertexSiFrontend

        torch.manual_seed(7201)
        cfg = Gen6Config(
            tier="small_8m_centroid",
            d_si=64,
            d_cal=64,
            d_fuse=128,
            n_trk_slots=16,
            n_vtx_slots=9,
            n_cal_subclusters=16,
            n_spec_slots=8,
            n_particle_slots=16,
            mtl_head_mode="observable_film_ple",
            gen7_anchor_routing=True,
            gen7_si_mode="split_path_g7",
            gen7_spec_mode="stratified_96_multitrk",
            gen7_cal_mode="sparse_2d_bar_desat_g7",
            gen7_fusion_mode="static_mipart_32",
            gen7_head_invcov_sv_scale=True,
            enable_torch_compile=False,
        )
        model = PinpointGen6UnifiedNet(cfg).eval()
        trainer = train_phase1_wsd.Phase1WSDTrainer(
            model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=torch.float32
        )
        obs_b = make_synthetic_gen6_batch(
            batch_size=4, clusters_per_event=20, bars_per_event=16, device="cpu", seed=7202, scatter_cal_grid=True
        )
        obs_b["has_vtx_si_obs"] = torch.ones((4,), dtype=torch.bool)
        obs_b["has_downstream_si_obs"] = torch.ones((4,), dtype=torch.bool)
        obs_b["first_real_st"] = torch.tensor([1, 1, 12, 12], dtype=torch.int64)
        obs_b["o_route"] = torch.zeros((4, 8), dtype=torch.float32)
        obs_b["o_route"][:2, 0] = 1.0  # Front30
        obs_b["o_route"][2:, 1] = 1.0  # Interm150

        out = model(obs_b)
        self.assertIn("dv_sv_mm", out)
        pv_tgt = obs_b["v_anchor_mm"].float() + torch.tensor([0.5, -0.3, 4.0])
        sv_tgt = pv_tgt + torch.tensor([0.1, 0.05, 8.0])

        base_meta: dict[str, torch.Tensor] = {
            "label_4": torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            "label_7": torch.tensor([0, 1, 3, 6], dtype=torch.int64),
            "bg_proc_id": torch.tensor([0, 1, 2, 4], dtype=torch.int64),
            "charm_flag": torch.tensor([0, 1, 0, 0], dtype=torch.int64),
            "vertex_xyz_mm": pv_tgt,
            "true_e_vis_gev": torch.full((4,), 100.0, dtype=torch.float32),
            "init_e_gev": torch.full((4,), 150.0, dtype=torch.float32),
            "sig44_label": torch.tensor([0, 1, 2, 3], dtype=torch.int64),
            "rn_log_u7": torch.zeros((4, 7), dtype=torch.float32),
        }

        # (a-i) Production Phase1WSDTrainer.compute_four_losses with true_sv_xyz_mm + vertex_xyz_mm
        meta_sv0 = dict(base_meta, has_true_sv=torch.zeros((4,), dtype=torch.bool), true_sv_xyz_mm=sv_tgt)
        meta_sv1 = dict(base_meta, has_true_sv=torch.ones((4,), dtype=torch.bool), true_sv_xyz_mm=sv_tgt)
        l4_sv0, _, _ = trainer.compute_four_losses(out, obs_b, meta_sv0)
        l4_sv1, _, _ = trainer.compute_four_losses(out, obs_b, meta_sv1)
        g_pv_sv0 = torch.autograd.grad(l4_sv0[1], out["v_pv_mm"], retain_graph=True)[0]
        g_pv_sv1 = torch.autograd.grad(l4_sv1[1], out["v_pv_mm"], retain_graph=True)[0]
        self.assertEqual(
            float((g_pv_sv1 - g_pv_sv0).abs().max().item()),
            0.0,
            "Phantom PV gradient leaked from true_sv_xyz_mm SV loss in Phase1WSDTrainer.compute_four_losses!",
        )
        # Verify SV head still receives non-zero finite gradient when has_true_sv=1
        g_sv_w = torch.autograd.grad(l4_sv1[1] - l4_sv0[1], model.heads.sv_head[0].weight, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(g_sv_w).all().item())
        self.assertGreater(float(g_sv_w.abs().max().item()), 0.0)

        # Verify best5_slots is finite when trk_mask is all-False (n_trk_sv == 0)
        out_notrk = dict(out)
        out_notrk["trk_mask"] = torch.zeros_like(out["trk_mask"])
        l4_notrk, _, _ = trainer.compute_four_losses(out_notrk, obs_b, meta_sv1)
        self.assertTrue(torch.isfinite(l4_notrk[1]).item())

        # (a-ii) Production Phase1WSDTrainer.compute_four_losses with tau_decay_L3d_mm WITHOUT true_sv_xyz_mm
        meta_l3d0 = dict(
            base_meta,
            has_true_sv=torch.zeros((4,), dtype=torch.bool),
            tau_decay_L3d_mm=torch.full((4,), 6.5, dtype=torch.float32),
        )
        meta_l3d1 = dict(
            base_meta,
            has_true_sv=torch.ones((4,), dtype=torch.bool),
            tau_decay_L3d_mm=torch.full((4,), 6.5, dtype=torch.float32),
        )
        l4_l3d0, _, _ = trainer.compute_four_losses(out, obs_b, meta_l3d0)
        l4_l3d1, _, _ = trainer.compute_four_losses(out, obs_b, meta_l3d1)
        g_pv_l3d0 = torch.autograd.grad(l4_l3d0[1], out["v_pv_mm"], retain_graph=True)[0]
        g_pv_l3d1 = torch.autograd.grad(l4_l3d1[1], out["v_pv_mm"], retain_graph=True)[0]
        self.assertEqual(
            float((g_pv_l3d1 - g_pv_l3d0).abs().max().item()),
            0.0,
            "Reverse-sign phantom PV gradient leaked from tau_decay_L3d_mm in Phase1WSDTrainer.compute_four_losses!",
        )

        # (b) Step-0 MaskFormer + BilloirNDIVE multi-plane track activation (no cold-start deadlock)
        torch.manual_seed(7203)
        si_fe = Gen7VertexSiFrontend(d_si=64, n_trk_slots=16, n_ptv3_blocks=2).eval()
        bsz = 2
        n_per_ev = 20  # 4 clusters/plane across planes 0..4
        planes_1 = torch.arange(5, dtype=torch.uint8).repeat_interleave(4)
        cl_plane = torch.cat([planes_1, planes_1], dim=0)
        tid_off = torch.arange(4, dtype=torch.int64).repeat(5 * bsz)
        cl_col = (4800 + 200 * tid_off).to(torch.uint16)
        cl_row = (4800 + 150 * tid_off).to(torch.uint16)
        cl_morph = torch.zeros((bsz * n_per_ev, 8), dtype=torch.float32)
        cl_morph[:, 0] = 1.0
        cl_morph[:, 1] = 1.0
        cl_morph[:, 5] = 1.2  # MIP deposit
        cl_morph[:, 6] = 1.0
        cl_morph[:, 7] = 1.0
        si_batch = {
            "batch_cl_ptr": torch.tensor([0, n_per_ev, bsz * n_per_ev], dtype=torch.int64),
            "cl_plane": cl_plane,
            "cl_peak_col": cl_col,
            "cl_peak_row": cl_row,
            "cl_morph_feat": cl_morph,
            "raw_subpix_rcq": torch.empty((0, 3), dtype=torch.float32),
            "v_anchor_mm": torch.tensor([[0.0, 0.0, -2970.825], [0.0, 0.0, -2970.825]], dtype=torch.float32),
        }
        cal_axis = torch.tensor([[0.0, 0.0, -2970.825, 0.0, 0.0], [0.0, 0.0, -2970.825, 0.0, 0.0]], dtype=torch.float32)
        with torch.no_grad():
            si_out = si_fe(si_batch, cal_coarse_axis=cal_axis)
        self.assertTrue(bool(si_out["trk_mask"].any().item()), "Step-0 MaskFormer produced 0 active tracks!")
        self.assertTrue(
            bool((si_out["trk_mask"].sum(dim=1) >= 2).all().item()),
            f"Step-0 MaskFormer cold-start deadlock: trk_mask counts={si_out['trk_mask'].sum(dim=1).tolist()}",
        )

    def test_phase1_nonfinite_grad_skips_optimizer_step_no_scaler(self) -> None:
        """Gen7.2c hardening (#876): non-finite grad under use_scaler=False (BF16/FP32) skips
        optimizer.step() (both non-SAM & SAM) leaving all weights finite & unchanged, and Phase-1
        DataLoader drop_last drops <B tail batches while preserving tiny len < B runs."""
        dev_str = self._test_device_str()
        dev = torch.device(dev_str)
        # Pick BF16 on Ampere+/Hopper CUDA (use_scaler=False) or FP32 elsewhere (also use_scaler=False)
        amp_dt = torch.bfloat16 if (dev.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float32

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cfg_path = _write_micro_yaml(tmp_p / "micro_nan_guard.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)
            obs_b = make_synthetic_gen6_batch(
                batch_size=4, clusters_per_event=16, bars_per_event=16, device=dev, seed=876, scatter_cal_grid=True
            )
            y4_s = torch.arange(4, dtype=torch.int64, device=dev) % 4
            meta_b = {
                "is_labeled_mc": torch.ones((4,), dtype=torch.bool, device=dev),
                "label_4": y4_s,
                "label_7": torch.where(
                    y4_s == 2, torch.full_like(y4_s, 3), torch.where(y4_s == 3, torch.full_like(y4_s, 6), y4_s)
                ),
                "bg_proc_id": torch.where(y4_s == 3, torch.full_like(y4_s, 4), y4_s.clamp(0, 3)),
                "charm_flag": (y4_s == 1).long(),
                "has_true_sv": (y4_s == 2).bool(),
                "tau_decay_L3d_mm": torch.where(
                    y4_s == 2, torch.full((4,), 4.5, device=dev), torch.zeros((4,), device=dev)
                ),
                "vertex_xyz_mm": obs_b["v_anchor_mm"].float() + 0.5,
                "true_p_vis_gev": torch.tensor([[1.0, -0.5, 80.0]], device=dev).expand(4, 3),
                "init_e_gev": torch.full((4,), 150.0, device=dev),
                "sig44_label": torch.arange(4, dtype=torch.int64, device=dev) % 44,
                "rn_log_u7": torch.zeros((4, 7), dtype=torch.float32, device=dev),
            }

            # 1. Non-SAM and SAM use_scaler=False branches: injected NaN grad MUST skip step & keep weights bit-exact
            for enable_sam in (False, True):
                torch.manual_seed(8760 + int(enable_sam))
                model = PinpointGen6UnifiedNet(cfg).to(dev)
                trainer = train_phase1_wsd.Phase1WSDTrainer(
                    model,
                    cfg,
                    total_steps=4,
                    enable_late_sam=enable_sam,
                    sam_start_frac=0.0,
                    enable_lupi_step=False,
                    amp_dtype=amp_dt,
                )
                self.assertFalse(trainer.scaler.is_enabled())
                before = {k: v.detach().clone() for k, v in model.named_parameters()}
                handle = model.heads.proj_logits7.weight.register_hook(
                    lambda g: torch.full_like(g, float("nan"))
                )
                try:
                    trainer.train_step(obs_b, meta_b, amp_dtype=amp_dt)
                finally:
                    handle.remove()

                self.assertEqual(trainer.nonfinite_grad_skips, 1, f"enable_sam={enable_sam}: skip counter not incremented")
                for name, p in model.named_parameters():
                    self.assertTrue(torch.isfinite(p).all().item(), f"enable_sam={enable_sam}: non-finite {name}")
                    self.assertTrue(
                        torch.equal(p.detach(), before[name]),
                        f"enable_sam={enable_sam}: parameter {name} modified despite NaN grad!",
                    )
                    self.assertIsNone(p.grad, f"enable_sam={enable_sam}: stale grad on {name}")

                # Subsequent clean step MUST succeed with finite updated weights
                trainer.train_step(obs_b, meta_b, amp_dtype=amp_dt)
                self.assertEqual(trainer.nonfinite_grad_skips, 1)
                self.assertTrue(all(torch.isfinite(p).all().item() for p in model.parameters()))

            # 2. DataLoader drop_last: 9 events w/ bsz=4 -> 2 steps (drops 1-event tail); 3 events w/ bsz=4 -> 1 step
            sh_9 = _write_tiny_r3_shard(tmp_p / "r00_n9", n_events=9, is_pure_ssl=False, seed=8761)
            res_9 = train_phase1_wsd.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(sh_9),
                    "--out-dir", str(tmp_p / "p1_n9"),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "0",
                    "--log-every", "100",
                    "--seed", "876",
                ]
            )
            self.assertEqual(res_9["steps_executed"], 2)
            ck_9 = torch.load(tmp_p / "p1_n9" / "latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ck_9["scheduler_state_dict"]["total_steps"], 2)

            sh_3 = _write_tiny_r3_shard(tmp_p / "r00_n3", n_events=3, is_pure_ssl=False, seed=8762)
            res_3 = train_phase1_wsd.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(sh_3),
                    "--out-dir", str(tmp_p / "p1_n3"),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "0",
                    "--log-every", "100",
                    "--seed", "876",
                ]
            )
            self.assertEqual(res_3["steps_executed"], 1)

    def test_gen73_final_merge_audit_c1_c2_c3_m2_regressions(self) -> None:
        """Final pre-merge audit regressions (#937):
        - C1: Phase-1 `--pretrain-ckpt` filters shape-mismatched keys (e.g. Gen7.2b->Gen7.3 vtx_expert) without crashing.
        - C2: `GEN6_CORE_AUDIT_FILES` includes all 3 Gen7 core source files and all exist on disk.
        - C3: Phase-2 `train_step_from_cache` skips `optimizer.step()` on non-finite grads & `_save_phase2_checkpoint`
          refuses to overwrite on non-finite loss or non-finite trainable weights.
        - M2: `Phase1WSDTrainer.compute_four_losses` stays 100% finite when `bar_true_edep_mev` or
          `true_nomad_cos_philH` contains `NaN` / `Inf` (zero `NaN * 0.0 == NaN` propagation).
        """
        from analysis.flavour.gen6.seal_and_governance import GEN6_CORE_AUDIT_FILES

        dev_str = self._test_device_str()
        dev = torch.device(dev_str)

        # C2: All 3 Gen7 core files MUST be in GEN6_CORE_AUDIT_FILES and exist on disk
        repo_root = Path(__file__).resolve().parents[1]
        for gen7_core in (
            "src/analysis/flavour/gen6/encoders/silicon_gen7.py",
            "src/analysis/flavour/gen6/encoders/calorimeter_gen7.py",
            "src/analysis/flavour/gen6/fusion/gen7_fusion.py",
        ):
            self.assertIn(gen7_core, GEN6_CORE_AUDIT_FILES)
            self.assertTrue((repo_root / gen7_core).is_file(), f"Missing core file: {gen7_core}")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            cfg_path = _write_micro_yaml(tmp_p / "micro_c1_c3.yaml")
            cfg, _ = load_gen6_yaml_bundle(cfg_path)

            # C1: Shape-mismatched pretrain checkpoint loads matched weights cleanly without RuntimeError
            sh_c1 = _write_tiny_r3_shard(tmp_p / "r00_c1", n_events=4, is_pure_ssl=False, seed=9371)
            ref_model = PinpointGen6UnifiedNet(cfg)
            bad_sd = {k: v.clone() for k, v in ref_model.state_dict().items()}
            # Corrupt shape of one parameter (simulating Gen7.2b vtx_expert 160 -> Gen7.3 256) + add unexpected key
            first_param_k = next(iter(bad_sd.keys()))
            bad_sd[first_param_k] = torch.zeros((1, 1, 1, 1, 1), dtype=bad_sd[first_param_k].dtype)
            bad_sd["legacy_unexpected.weight"] = torch.ones((4, 4), dtype=torch.float32)
            pretrain_p = tmp_p / "pretrain_mismatch.pt"
            torch.save({"model_state_dict": bad_sd}, pretrain_p)

            res_c1 = train_phase1_wsd.main(
                [
                    "--config", str(cfg_path),
                    "--smoke-test-only",
                    "--train-shards", str(sh_c1),
                    "--pretrain-ckpt", str(pretrain_p),
                    "--out-dir", str(tmp_p / "p1_c1"),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "0",
                    "--log-every", "100",
                    "--seed", "937",
                ]
            )
            self.assertEqual(res_c1["steps_executed"], 1)
            self.assertTrue(np.isfinite(float(res_c1["last_metrics"]["total_loss"])))

            # C3: Phase-2 non-finite grad skip & checkpoint save guard
            torch.manual_seed(9372)
            base_m = PinpointGen6UnifiedNet(cfg).to(dev)
            p2_trainer = train_phase2_tail.Phase2TailTrainer(
                base_m, total_steps=4, rank=4, n_top_blocks=1, n_nuis=2, lr=1e-3, grad_clip_norm=5.0
            )
            wrapper = p2_trainer.wrapper
            bsz_p2 = 8
            h_nom = torch.randn((bsz_p2, int(wrapper.d_feat_total)), dtype=torch.float32, device=dev)
            s_tau_f = torch.randn((bsz_p2,), dtype=torch.float32, device=dev)
            reg_id = torch.arange(bsz_p2, dtype=torch.int64, device=dev) % 4
            y4_p2 = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int64, device=dev)
            meta_p2 = {
                "label_4": y4_p2,
                "bg_proc_id": torch.where(y4_p2 == 3, torch.full_like(y4_p2, 4), y4_p2.clamp(0, 3)),
                "charm_flag": (y4_p2 == 1).long(),
            }
            trainable_named = [(n, p) for n, p in wrapper.named_parameters() if p.requires_grad]
            before_p2 = {n: p.detach().clone() for n, p in trainable_named}
            hook_param = trainable_named[0][1]
            h_nan = hook_param.register_hook(lambda g: torch.full_like(g, float("nan")))
            try:
                p2_trainer.train_step_from_cache(h_nom, s_tau_f, reg_id, meta_p2)
            finally:
                h_nan.remove()
            self.assertEqual(p2_trainer.nonfinite_grad_skips, 1)
            for n, p in trainable_named:
                self.assertTrue(torch.isfinite(p).all().item(), f"Phase-2 non-finite {n}")
                self.assertTrue(torch.equal(p.detach(), before_p2[n]), f"Phase-2 modified {n} on NaN grad!")
                self.assertIsNone(p.grad, f"Phase-2 stale grad on {n}")

            # `_save_phase2_checkpoint` refuses to write on non-finite total_loss OR non-finite trainable weight
            ckpt_p2 = tmp_p / "p2_guard.pt"
            train_phase2_tail._save_phase2_checkpoint(
                ckpt_p2, trainer=p2_trainer, cfg=cfg, epoch=0, last_metrics={"total_loss": float("nan")}
            )
            self.assertFalse(ckpt_p2.exists(), "_save_phase2_checkpoint wrote despite NaN total_loss!")
            train_phase2_tail._save_phase2_checkpoint(
                ckpt_p2, trainer=p2_trainer, cfg=cfg, epoch=0, last_metrics={"total_loss": 0.5}
            )
            self.assertTrue(ckpt_p2.is_file())
            orig_bytes = ckpt_p2.read_bytes()
            with torch.no_grad():
                hook_param.fill_(float("nan"))
            train_phase2_tail._save_phase2_checkpoint(
                ckpt_p2, trainer=p2_trainer, cfg=cfg, epoch=1, last_metrics={"total_loss": 0.4}
            )
            self.assertEqual(ckpt_p2.read_bytes(), orig_bytes, "_save_phase2_checkpoint overwrote with NaN weight!")

            # M2: NaN/Inf in bar_true_edep_mev & true_nomad_cos_philH MUST NOT produce NaN l2_kin or NaN grads
            import dataclasses

            cfg_g7 = dataclasses.replace(
                Gen6Config.from_yaml(repo_root / "roadmap/gen6/configs/gen7_small_g7f.yaml"),
                d_si=64,
                d_cal=64,
                d_fuse=64,
                n_trk_slots=16,
                n_cal_subclusters=16,
                n_particle_slots=16,
                enable_torch_compile=False,
            )
            m_g7 = PinpointGen6UnifiedNet(cfg_g7).to(dev)
            t_g7 = train_phase1_wsd.Phase1WSDTrainer(
                m_g7, cfg_g7, total_steps=4, enable_late_sam=False, amp_dtype=torch.float32
            )
            obs_g7 = make_synthetic_gen6_batch(
                batch_size=4, clusters_per_event=12, bars_per_event=16, n_spec_slots=96,
                device=dev, seed=9373, scatter_cal_grid=True,
            )
            y4_g7 = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=dev)
            n_bars_g7 = int(obs_g7["bar_station"].shape[0])
            bar_true_nan = torch.full((n_bars_g7,), 5.0, dtype=torch.float32, device=dev)
            bar_true_nan[0] = float("nan")
            bar_true_nan[1] = float("inf")
            cos_nan = torch.tensor([0.5, -0.3, float("nan"), float("nan")], dtype=torch.float32, device=dev)
            meta_g7 = {
                "is_labeled_mc": torch.ones((4,), dtype=torch.bool, device=dev),
                "label_4": y4_g7,
                "label_7": torch.tensor([0, 1, 3, 6], dtype=torch.int64, device=dev),
                "bg_proc_id": torch.tensor([0, 1, 2, 4], dtype=torch.int64, device=dev),
                "charm_flag": torch.tensor([0, 1, 0, 0], dtype=torch.int64, device=dev),
                "has_true_sv": torch.tensor([False, False, True, False], device=dev),
                "vertex_xyz_mm": obs_g7["v_anchor_mm"].float() + 0.5,
                "true_e_vis_gev": torch.full((4,), 100.0, device=dev),
                "true_e_had_gev": torch.full((4,), 60.0, device=dev),
                "bar_true_edep_mev": bar_true_nan,
                "true_nomad_cos_philH": cos_nan,
                "rn_log_u7": torch.zeros((4, 7), dtype=torch.float32, device=dev),
            }
            out_g7 = m_g7(obs_g7)
            l4_g7, _, _ = t_g7.compute_four_losses(out_g7, obs_g7, meta_g7)
            self.assertTrue(torch.isfinite(l4_g7).all().item(), f"M2 NaN leaked into losses_4: {l4_g7}")
            l4_g7[2].backward()
            bad_grads = [
                n for n, p in m_g7.named_parameters()
                if p.grad is not None and not bool(torch.isfinite(p.grad).all().item())
            ]
            self.assertEqual(bad_grads, [], f"M2 NaN grad leaked into: {bad_grads[:5]}")


if __name__ == "__main__":
    unittest.main()
