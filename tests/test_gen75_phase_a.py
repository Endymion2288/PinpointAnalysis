"""Comprehensive Gen7.5 Phase-A Gate-0 Unit & GPU Verification Suite.

Covers all mandatory Gate-0 criteria from Blueprint #1518 Section 4:
1. Bit-exact Gen7.3 & Gen7.4.1 `config_sha256` & `max|delta_logits7| == 0.0` parity when all `gen75_*` flags default `False`,
   plus mutual-exclusion, `[0, 1]` range guards, and YAML loading of all 7 orthogonal Gen7.5 screening configs.
2. Dual Gate-A purity (`a1 = a2 = scr = perm = 0.0`, `strict_b1_b16 <= 2e-5`, 0 non-finite) across ALL 3 rungs.
3. Rung 1A (`G75-5`): `Cl13EquivariantMVRMSNorm` exact `SO^+(1,3)` equivariance (`< 1e-5` FP32) at `alpha_null=0.0`,
   exact `SO(3)` (`< 1e-5`) and spurion-covariant `SO^+(1,3)` (`< 1e-5`) at `alpha_null=0.05`, extreme null-vector
   (`p^2=0, E=3000 GeV, dr=2500 mm`) bounded FP16 SDPA (`|q_sig.k_sd| << 65,504`, 0 NaN/Inf on Tesla T4 FP16 + GradScaler).
4. Rung 1B (`G75-2a`): `rescued_tau_mu > 0` inside `DynamicRNLALoss` when `out` omits `pmu_xyz_gev`, exact macro-4
   gradient parity `< 1e-6`, and NWJ-guarded unbiased `proc5` pinning `E_bg[exp(lg5)] -> ~1.0`.
5. Rung 2 (`G75-1`): CMOS dark (`0.1169 MIP`) 100% rejected, hot-column veto catches multi- and single-plane hot cols
   even under 3x dark while sparing beam muons and dense showers, `raw_subpix_rcq` & `active_si_cl_idx` alignment on
   clean & `inject_pixdark_and_hot_columns_with_meta` batches, Cauchy-IRLS PV outlier rejection, anchor-relative `seed_prio`,
   exact-(p1, p2) track fit, finite nonzero grads (incl. `sv_log_sigma_perp`), and `torch.compile(mode="default", dynamic=True)`.

STRICT SEAL GUARD: Synthetic batches only; NEVER touches sealed shards r12, r13, r15, or r>=16!
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn.functional as F

from analysis.flavour.gen5.geometry_p0 import PIXEL_NX, PIXEL_NY
from analysis.flavour.gen6.config import (
    Gen6Config,
    load_gen6_yaml_bundle,
    maybe_compile_gen6_submodules,
)
from analysis.flavour.gen6.data_pipeline import make_synthetic_gen6_batch
from analysis.flavour.gen6.digitizer_and_stress import (
    DiffCMOSSensorAugmentor,
    PIXEL_THR_MIP,
    inject_pixdark_and_hot_columns,
    inject_pixdark_and_hot_columns_with_meta,
)
from analysis.flavour.gen6.encoders import silicon_gen7 as _si_g7_mod
from analysis.flavour.gen6.encoders.silicon_gen7 import (
    FastExitIPTIntermEncoder,
    Gen7BilloirNDIVE,
    Gen7VertexSiFrontend,
    _PIXEL_Z_15_NP,
    cmos_physics_pregate_active_si,
    compute_cmos_physics_keep_mask,
    compute_gen7_hungarian_track_slot_loss,
    compute_is_vtx_trk_mask,
)
from analysis.flavour.gen6.fusion.gen7_fusion import (
    Cl13EquivariantMVRMSNorm,
    Gen7FlashLGATr,
)
from analysis.flavour.gen6.losses_and_opt import (
    DynamicRNLALoss,
    HybridMuonAdamW,
)
from analysis.flavour.gen6.models import unified_gen6 as _ug6_mod
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.seal_and_governance import (
    Gen6SealAuditGuard,
    assert_gen6_unsealed_path,
)
from analysis.flavour.gen6 import train_phase1_wsd as _p1_mod
from analysis.flavour.gen6.train_phase1_wsd import Phase1WSDTrainer
from analysis.flavour.nextgen.seal_guard import SealViolationError

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"

BASELINE_G7F_SHA256 = "b56ba1d2de750b3d8798f6b0750e0c30b2980fd4042041d8bd77dd3b65a5bc8b"
BASELINE_LGATR_SHA256 = "da69a2706744364f4c058b14840b342dfbabeda2a877365ef3f04b92bf709c65"


# ---------------------------------------------------------------------------
# Exact Cl(1,3) 16x16 Lorentz Representation Helpers (for equivariance tests)
# ---------------------------------------------------------------------------


def _build_lorentz_16x16(lam: torch.Tensor) -> torch.Tensor:
    """Build exact 16x16 grade-preserving `SO^+(1,3)` action matrix from 4x4 matrix `lam` (det=+1).

    Basis order matches `Gen7FlashLGATr`:
      [0: 1; 1..4: e0..e3; 5..10: e01,e02,e03,e12,e13,e23; 11..14: e012,e013,e023,e123; 15: e0123]
    """
    L = lam.to(torch.float64)
    M = torch.zeros((16, 16), dtype=torch.float64, device=L.device)
    M[0, 0] = 1.0
    M[1:5, 1:5] = L

    biv_pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
    for i, (a, b) in enumerate(biv_pairs):
        for j, (c, d) in enumerate(biv_pairs):
            M[5 + i, 5 + j] = L[a, c] * L[b, d] - L[a, d] * L[b, c]

    tri_triples = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    for i, (a, b, c) in enumerate(tri_triples):
        for j, (d, e, f) in enumerate(tri_triples):
            sub = L[torch.tensor([a, b, c]), :][:, torch.tensor([d, e, f])]
            M[11 + i, 11 + j] = torch.linalg.det(sub)

    M[15, 15] = torch.linalg.det(L)
    return M


def _make_so3_rotation_4x4(theta: float, phi: float, psi: float) -> torch.Tensor:
    """Build exact 4x4 spatial rotation matrix in `SO(3) subset SO^+(1,3)`."""
    cx, sx = math.cos(theta), math.sin(theta)
    cy, sy = math.cos(phi), math.sin(phi)
    cz, sz = math.cos(psi), math.sin(psi)
    rx = torch.tensor([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=torch.float64)
    ry = torch.tensor([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=torch.float64)
    rz = torch.tensor([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=torch.float64)
    R = rz @ ry @ rx
    L = torch.eye(4, dtype=torch.float64)
    L[1:4, 1:4] = R
    return L


def _make_lorentz_boost_4x4(beta_vec: tuple[float, float, float]) -> torch.Tensor:
    """Build exact 4x4 pure `SO^+(1,3)` Lorentz boost matrix for velocity `beta_vec` (|beta| < 1)."""
    b = torch.tensor(beta_vec, dtype=torch.float64)
    b2 = float((b * b).sum().item())
    gamma = 1.0 / math.sqrt(1.0 - b2)
    L = torch.eye(4, dtype=torch.float64)
    L[0, 0] = gamma
    L[0, 1:4] = -gamma * b
    L[1:4, 0] = -gamma * b
    if b2 > 1e-12:
        L[1:4, 1:4] = torch.eye(3, dtype=torch.float64) + (gamma - 1.0) / b2 * torch.outer(b, b)
    return L


def _slice_obs_single(batch: dict, idx: int) -> dict:
    """Extract single event `idx` from a batched pure-observable dict cleanly (including raw_subpix_rcq)."""
    out: dict = {}
    bsz = int(batch["o_route"].shape[0])
    c_ptr = batch["batch_cl_ptr"]
    c0, c1 = int(c_ptr[idx].item()), int(c_ptr[idx + 1].item())
    b_ptr = batch["bar_cu_seqlens"]
    b0, b1 = int(b_ptr[idx].item()), int(b_ptr[idx + 1].item())
    has_raw = "cl_raw_ptr" in batch and "raw_subpix_rcq" in batch
    r0 = int(batch["cl_raw_ptr"][c0].item()) if has_raw else 0
    r1 = int(batch["cl_raw_ptr"][c1].item()) if has_raw else 0
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        if k == "batch_cl_ptr":
            out[k] = torch.tensor([0, c1 - c0], dtype=v.dtype, device=v.device)
        elif k == "bar_cu_seqlens":
            out[k] = torch.tensor([0, b1 - b0], dtype=v.dtype, device=v.device)
        elif k in ("cl_plane", "cl_peak_col", "cl_peak_row", "cl_morph_feat"):
            out[k] = v[c0:c1]
        elif k in ("bar_station", "bar_view_idx", "bar_pe_sat", "bar_time_ns"):
            out[k] = v[b0:b1]
        elif k == "raw_subpix_rcq" and has_raw:
            out[k] = v[r0:r1]
        elif k == "cl_raw_ptr" and has_raw:
            out[k] = v[c0 : c1 + 1] - r0
        elif k == "ev_raw_ptr" and has_raw:
            out[k] = torch.tensor([0, r1 - r0], dtype=v.dtype, device=v.device)
        elif k.startswith("vtx_si_"):
            continue
        elif v.ndim >= 1 and int(v.shape[0]) == bsz:
            out[k] = v[idx : idx + 1]
        else:
            out[k] = v
    return out


def _permute_obs_batch(batch: dict, perm: list[int]) -> dict:
    """Permute event order in a pure-observable varlen batch for Dual Gate-A verification."""
    out: dict = {}
    bsz = int(batch["o_route"].shape[0])
    dev = batch["o_route"].device
    p_t = torch.tensor(perm, dtype=torch.long, device=dev)
    c_ptr = batch["batch_cl_ptr"]
    b_ptr = batch["bar_cu_seqlens"]
    c_slices = [slice(int(c_ptr[i].item()), int(c_ptr[i + 1].item())) for i in perm]
    b_slices = [slice(int(b_ptr[i].item()), int(b_ptr[i + 1].item())) for i in perm]
    c_lens = [s.stop - s.start for s in c_slices]
    b_lens = [s.stop - s.start for s in b_slices]
    new_c_ptr = torch.tensor([0] + np.cumsum(c_lens).tolist(), dtype=c_ptr.dtype, device=dev)
    new_b_ptr = torch.tensor([0] + np.cumsum(b_lens).tolist(), dtype=b_ptr.dtype, device=dev)
    has_raw = "cl_raw_ptr" in batch and "raw_subpix_rcq" in batch
    if has_raw:
        crp = batch["cl_raw_ptr"]
        r_slices = [slice(int(crp[s.start].item()), int(crp[s.stop].item())) for s in c_slices]
        r_lens = [rs.stop - rs.start for rs in r_slices]
        new_ev_raw_ptr = torch.tensor([0] + np.cumsum(r_lens).tolist(), dtype=crp.dtype, device=dev)
        cl_raw_diffs = [crp[s.start + 1 : s.stop + 1] - crp[s.start : s.stop] for s in c_slices]
        flat_diffs = torch.cat(cl_raw_diffs, dim=0) if cl_raw_diffs else torch.empty((0,), dtype=crp.dtype, device=dev)
        new_cl_raw_ptr = torch.cat(
            [torch.zeros((1,), dtype=crp.dtype, device=dev), torch.cumsum(flat_diffs, dim=0)], dim=0
        )
    for k, v in batch.items():
        if not isinstance(v, torch.Tensor):
            out[k] = v
            continue
        if k == "batch_cl_ptr":
            out[k] = new_c_ptr
        elif k == "bar_cu_seqlens":
            out[k] = new_b_ptr
        elif k in ("cl_plane", "cl_peak_col", "cl_peak_row", "cl_morph_feat"):
            out[k] = torch.cat([v[s] for s in c_slices], dim=0)
        elif k in ("bar_station", "bar_view_idx", "bar_pe_sat", "bar_time_ns"):
            out[k] = torch.cat([v[s] for s in b_slices], dim=0)
        elif k == "raw_subpix_rcq" and has_raw:
            out[k] = torch.cat([v[rs] for rs in r_slices], dim=0)
        elif k == "cl_raw_ptr" and has_raw:
            out[k] = new_cl_raw_ptr
        elif k == "ev_raw_ptr" and has_raw:
            out[k] = new_ev_raw_ptr
        elif k.startswith("vtx_si_"):
            continue
        elif v.ndim >= 1 and int(v.shape[0]) == bsz:
            out[k] = v.index_select(0, p_t)
        else:
            out[k] = v
    return out


def _make_full_train_meta(obs: dict, *, seed: int = 123) -> dict[str, torch.Tensor]:
    """Build complete synthetic `train_meta` aligned to `obs` (including per-cluster pix_* keys)."""
    rng = torch.Generator(device="cpu").manual_seed(seed)
    dev = obs["o_route"].device
    bsz = int(obs["o_route"].shape[0])
    n_cl = int(obs["cl_plane"].shape[0])
    y4 = torch.tensor([i % 4 for i in range(bsz)], dtype=torch.long, device=dev)
    y7 = torch.where(
        y4 == 0,
        torch.zeros_like(y4),
        torch.where(y4 == 1, torch.ones_like(y4), torch.where(y4 == 2, torch.full_like(y4, 3), torch.full_like(y4, 6))),
    )
    bg_pid = torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
    c_ptr = obs["batch_cl_ptr"].long()
    counts = (c_ptr[1:] - c_ptr[:-1]).clamp_min(0)
    cl_ev = torch.repeat_interleave(torch.arange(bsz, device=dev, dtype=torch.long), counts, output_size=n_cl)
    tid = ((torch.arange(n_cl, device=dev, dtype=torch.long) % 4) + 1) * (cl_ev + 1)
    ptid = torch.zeros_like(tid)
    ori = torch.zeros((n_cl,), dtype=torch.uint8, device=dev)
    pdg = torch.full((n_cl,), 211, dtype=torch.long, device=dev)
    return {
        "label_4": y4,
        "label_7": y7,
        "bg_proc_id": bg_pid,
        "charm_flag": (y4 == 1).float(),
        "is_labeled_mc": torch.ones((bsz,), dtype=torch.bool, device=dev),
        "rn_log_u7": torch.zeros((bsz, 7), dtype=torch.float32, device=dev),
        "vertex_xyz_mm": obs["v_anchor_mm"].float() + torch.randn((bsz, 3), generator=rng).to(dev) * 2.0,
        "true_p_vis_gev": torch.full((bsz, 3), 25.0, dtype=torch.float32, device=dev),
        "init_e_gev": torch.full((bsz,), 150.0, dtype=torch.float32, device=dev),
        "has_true_sv": (y4 == 2).float(),
        "tau_decay_L3d_mm": torch.where(y4 == 2, torch.full((bsz,), 6.0, device=dev), torch.zeros((bsz,), device=dev)),
        "true_sv_xyz_mm": obs["v_anchor_mm"].float() + torch.tensor([0.2, -0.1, 6.0], device=dev),
        "tau_branch": torch.where(y4 == 2, torch.zeros_like(y4), torch.full_like(y4, -1)),
        "tau_branch_valid": torch.ones((bsz,), dtype=torch.bool, device=dev),
        "true_e_lep_gev": torch.where(y4 == 2, torch.full((bsz,), 100.0, device=dev), torch.zeros((bsz,), device=dev)),
        "pix_dom_tid": tid,
        "pix_parent_tid": ptid,
        "pix_origin": ori,
        "pix_dom_pdg": pdg,
    }


def _cfg_g741_a(fusion_mode: str = "flash_lgatr_32", **overrides) -> Gen6Config:
    base = CFG_DIR / ("gen741_small_a_siclean_lgatr.yaml" if fusion_mode == "flash_lgatr_32" else "gen741_small_a_siclean.yaml")
    cfg = Gen6Config.from_yaml(base)
    kw: dict = dict(d_si=64, d_cal=64, d_fuse=128, n_trk_slots=16, n_particle_slots=16, enable_torch_compile=False)
    kw.update(overrides)
    return cfg.with_overrides(**kw)


class TestGen75ConfigAndParity(unittest.TestCase):
    """Gate-0 #1: Config SHA-256 parity, mutual-exclusion/range guards, YAML bundle checks, bit-exact forward parity."""

    def test_legacy_sha256_bit_exact_parity(self) -> None:
        cfg_g7f = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f.yaml")
        cfg_lgatr = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f_lgatr.yaml")
        self.assertEqual(cfg_g7f.config_sha256(), BASELINE_G7F_SHA256)
        self.assertEqual(cfg_lgatr.config_sha256(), BASELINE_LGATR_SHA256)
        # Explicitly toggling default False/0.0 preserves SHA bit-for-bit
        cfg_g741_a = Gen6Config.from_yaml(CFG_DIR / "gen741_small_a_siclean.yaml")
        cfg_g741_a_exp = cfg_g741_a.with_overrides(
            gen75_lgatr_mv_rmsnorm=False,
            gen75_clean_taumu_unbiased_proc5=False,
            gen75_cmos_gate_irls_ndive=False,
            gen75_cmos_noise_aug_prob=0.0,
        )
        self.assertEqual(cfg_g741_a.config_sha256(), cfg_g741_a_exp.config_sha256())
        # Turning any flag on changes the SHA-256 hash
        self.assertNotEqual(cfg_g741_a.config_sha256(), cfg_g741_a.with_overrides(gen75_lgatr_mv_rmsnorm=True).config_sha256())
        self.assertNotEqual(cfg_g741_a.config_sha256(), cfg_g741_a.with_overrides(gen75_clean_taumu_unbiased_proc5=True).config_sha256())
        self.assertNotEqual(cfg_g741_a.config_sha256(), cfg_g741_a.with_overrides(gen75_cmos_gate_irls_ndive=True).config_sha256())
        self.assertNotEqual(cfg_g741_a.config_sha256(), cfg_g741_a.with_overrides(gen75_cmos_noise_aug_prob=0.25).config_sha256())

    def test_mutual_exclusion_and_range_guards(self) -> None:
        base = Gen6Config.from_yaml(CFG_DIR / "gen741_small_a_siclean.yaml")
        with self.assertRaises(ValueError):
            base.with_overrides(gen75_clean_taumu_unbiased_proc5=True, gen741_calib_inbore=True)
        with self.assertRaises(ValueError):
            base.with_overrides(gen75_clean_taumu_unbiased_proc5=True, gen74_head10_rnla=True)
        with self.assertRaises(ValueError):
            base.with_overrides(gen75_cmos_noise_aug_prob=-0.01)
        with self.assertRaises(ValueError):
            base.with_overrides(gen75_cmos_noise_aug_prob=1.05)

    def test_all_seven_gen75_screening_yamls_valid_and_orthogonal(self) -> None:
        specs = [
            ("gen75_r1a_lgatr_mvnorm.yaml", "flash_lgatr_32", True, False, False, False, 0),
            ("gen75_r1a_lgatr_mvnorm_cmuon_ema.yaml", "flash_lgatr_32", True, False, False, True, 2),
            ("gen75_r1a_mipart_cmuon_ema.yaml", "static_mipart_32", False, False, False, True, 2),
            ("gen75_r1b_mipart_taumu_proc5.yaml", "static_mipart_32", False, True, False, False, 0),
            ("gen75_r1b_lgatr_taumu_proc5.yaml", "flash_lgatr_32", False, True, False, False, 0),
            ("gen75_r2a_mipart_cmos_ndive3.yaml", "static_mipart_32", False, False, True, False, 0),
            ("gen75_r2a_lgatr_cmos_ndive3.yaml", "flash_lgatr_32", False, False, True, False, 0),
        ]
        for fname, fmode, f_mv, f_tau, f_cmos, f_cmuon, ema_ep in specs:
            cfg, raw = load_gen6_yaml_bundle(CFG_DIR / fname)
            self.assertEqual(cfg.gen7_fusion_mode, fmode, fname)
            self.assertTrue(cfg.gen741_siclean, fname)
            self.assertEqual(cfg.gen75_lgatr_mv_rmsnorm, f_mv, fname)
            self.assertEqual(cfg.gen75_clean_taumu_unbiased_proc5, f_tau, fname)
            self.assertEqual(cfg.gen75_cmos_gate_irls_ndive, f_cmos, fname)
            self.assertEqual(cfg.enable_cautious_muon, f_cmuon, fname)
            self.assertEqual(cfg.gen75_cmos_noise_aug_prob, 0.0, fname)
            p1b = raw["schedule_wsd"]["phase1b_cooldown"]
            self.assertEqual(int(p1b.get("ema_weights_last_epochs", 0)), ema_ep, fname)

    def test_bit_exact_state_dict_and_forward_parity_when_flags_false(self) -> None:
        for fmode in ("static_mipart_32", "flash_lgatr_32"):
            cfg = _cfg_g741_a(fmode)
            torch.manual_seed(7501)
            m1 = PinpointGen6UnifiedNet(cfg).eval()
            torch.manual_seed(7501)
            m2 = PinpointGen6UnifiedNet(
                cfg.with_overrides(
                    gen75_lgatr_mv_rmsnorm=False,
                    gen75_clean_taumu_unbiased_proc5=False,
                    gen75_cmos_gate_irls_ndive=False,
                )
            ).eval()
            keys1 = set(m1.state_dict().keys())
            self.assertEqual(keys1, set(m2.state_dict().keys()))
            for bad_k in ("mv_norm_attn", "q_mv_norm", "mv_out_norm", "sv_log_sigma_perp"):
                self.assertFalse(any(bad_k in k for k in keys1), f"Unexpected Gen7.5 param {bad_k} when False!")
            obs = make_synthetic_gen6_batch(batch_size=3, clusters_per_event=18, seed=7501)
            with torch.no_grad():
                o1 = m1(obs)
                o2 = m2(obs)
            self.assertEqual(float((o1["logits7"] - o2["logits7"]).abs().max().item()), 0.0)


class TestGen75DualGateAPurity(unittest.TestCase):
    """Gate-0 #2: Dual Gate-A purity (`a1=a2=scr=perm=0.0`, `strict_b1_b16 <= 2e-5`, 0 non-finite) on ALL 3 rungs."""

    def _verify_dual_gate_a(self, cfg: Gen6Config, *, inject_noise: bool = False) -> None:
        torch.manual_seed(7510)
        model_cpu = PinpointGen6UnifiedNet(cfg).eval()
        obs_cpu = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=20, seed=7511)
        # Lock canonical Module-A routing fields (matching R3 cache shards) with mixed active/inactive vertex-Si
        obs_cpu["has_si_obs"] = torch.tensor([True, False, True, True], dtype=torch.bool)
        obs_cpu["has_vtx_si_obs"] = torch.tensor([True, False, True, True], dtype=torch.bool)
        obs_cpu["has_downstream_si_obs"] = torch.tensor([True, True, True, True], dtype=torch.bool)
        obs_cpu["first_real_st"] = torch.tensor([0, 15, 0, 2], dtype=torch.long)
        if inject_noise:
            obs_cpu = inject_pixdark_and_hot_columns(
                obs_cpu, n_dark_per_event=40, n_hot_columns=2, rng_seed=7512
            )

        # Gate-A1: forbidden truth key rejected immediately
        bad_obs = dict(obs_cpu)
        bad_obs["label_4"] = torch.zeros(4, dtype=torch.long)
        with self.assertRaises(ValueError):
            model_cpu(bad_obs)

        # Exact 0.0 same-shape cross-event isolation on CPU (mutate BOTH inactive ev 1 AND active ev 2 -> ev 0 == 0.0!)
        obs_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs_cpu.items()}
        obs_mut["spec_feat_clean"][1] = obs_mut["spec_feat_clean"][1] * 0.5 + 0.25
        obs_mut["spec_feat_clean"][2] = obs_mut["spec_feat_clean"][2] * 0.7 + 0.15
        c_ptr_m = obs_mut["batch_cl_ptr"]
        for ev_mut in (1, 2):
            ca, cb = int(c_ptr_m[ev_mut].item()), int(c_ptr_m[ev_mut + 1].item())
            if cb > ca:
                obs_mut["cl_morph_feat"][ca:cb, 5] = 17.0
                obs_mut["cl_peak_col"][ca:cb] = (
                    (obs_mut["cl_peak_col"][ca:cb].long() + 123).clamp(0, PIXEL_NX - 1).to(obs_mut["cl_peak_col"].dtype)
                )

        with torch.no_grad():
            out_b_cpu = model_cpu(obs_cpu)
            out_mut_cpu = model_cpu(obs_mut)
            for k, v in out_b_cpu.items():
                if isinstance(v, torch.Tensor) and v.is_floating_point():
                    self.assertTrue(torch.isfinite(v).all().item(), f"Non-finite output {k}")
            for k in ("logits7", "s_tau", "v_pv_mm", "v_sv_mm", "proc5_logits"):
                d_mut = float((out_b_cpu[k][0] - out_mut_cpu[k][0]).abs().max().item())
                self.assertEqual(d_mut, 0.0, f"Cross-event leak on {k}: {d_mut}")

            # Tight CPU permutation & B=1 vs B=4 invariance (deterministic scatter_add_)
            perm = [2, 0, 3, 1]
            p_idx_cpu = torch.tensor(perm, dtype=torch.long)
            out_p_cpu = model_cpu(_permute_obs_batch(obs_cpu, perm))
            for k in ("probs4", "s_tau", "logits7", "v_pv_mm", "v_sv_mm", "proc5_logits"):
                tol_c = 1e-4 if k in ("probs4", "s_tau") else (5e-3 if k == "v_sv_mm" else (1e-3 if k == "v_pv_mm" else 5e-4))
                diff_c = float((out_p_cpu[k] - out_b_cpu[k].index_select(0, p_idx_cpu)).abs().max().item())
                self.assertLessEqual(diff_c, tol_c, f"CPU permutation drift on {k}: {diff_c}")

        # GPU (when available) non-finite + permutation & B=1 vs B=4 invariance (matches test_gen741_gates_and_health.py:315)
        if torch.cuda.is_available():
            dev = torch.device("cuda")
            model = model_cpu.to(dev)
            obs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in obs_cpu.items()}
            with torch.no_grad():
                out_b = model(obs)
                for k, v in out_b.items():
                    if isinstance(v, torch.Tensor) and v.is_floating_point():
                        self.assertTrue(torch.isfinite(v).all().item(), f"Non-finite GPU output {k}")
                obs_p = _permute_obs_batch(obs, perm)
                out_p = model(obs_p)
                p_idx = torch.tensor(perm, dtype=torch.long, device=dev)
                for k in ("probs4", "s_tau", "logits7", "v_pv_mm", "v_sv_mm", "proc5_logits"):
                    tol_g = 2e-3 if k == "probs4" else (1e-2 if k == "s_tau" else (1e-1 if k in ("v_pv_mm", "v_sv_mm") else 2e-2))
                    diff = float((out_p[k] - out_b[k].index_select(0, p_idx)).abs().max().item())
                    self.assertLessEqual(diff, tol_g, f"GPU permutation drift on {k}: {diff}")

                for i in range(4):
                    obs_1 = _slice_obs_single(obs, i)
                    out_1 = model(obs_1)
                    for k in ("probs4", "s_tau", "logits7", "v_pv_mm", "v_sv_mm", "proc5_logits"):
                        tol_g = 2e-3 if k == "probs4" else (1e-2 if k == "s_tau" else (1e-1 if k in ("v_pv_mm", "v_sv_mm") else 2e-2))
                        diff = float((out_1[k][0] - out_b[k][i]).abs().max().item())
                        self.assertLessEqual(diff, tol_g, f"GPU B=1 vs B=4 drift on {k}[{i}]: {diff}")

    def test_gate_a_rung1a_lgatr_mvnorm(self) -> None:
        self._verify_dual_gate_a(_cfg_g741_a("flash_lgatr_32", gen75_lgatr_mv_rmsnorm=True))

    def test_gate_a_rung1b_taumu_proc5(self) -> None:
        self._verify_dual_gate_a(_cfg_g741_a("static_mipart_32", gen75_clean_taumu_unbiased_proc5=True))

    def test_gate_a_rung2_cmos_ndive3_clean_and_noisy(self) -> None:
        cfg_r2 = _cfg_g741_a("flash_lgatr_32", gen75_cmos_gate_irls_ndive=True, gen75_lgatr_mv_rmsnorm=True)
        self._verify_dual_gate_a(cfg_r2, inject_noise=False)
        self._verify_dual_gate_a(cfg_r2, inject_noise=True)


class TestGen75Rung1AMVRMSNorm(unittest.TestCase):
    """Gate-0 #3: Cl(1,3) MV-RMSNorm exact equivariance & extreme null-vector FP16 stability."""

    def test_exact_so13_and_so3_equivariance(self) -> None:
        torch.manual_seed(7520)
        R_so3 = _make_so3_rotation_4x4(0.41, -0.73, 1.12)
        B_boost = _make_lorentz_boost_4x4((0.35, -0.25, 0.65))  # |beta| = 0.781
        Lam_full = B_boost @ R_so3
        M_so3 = _build_lorentz_16x16(R_so3)
        M_full = _build_lorentz_16x16(Lam_full)

        # Sanity-check our 16x16 rep preserves Cl(1,3) metric signature identically
        norm_pure = Cl13EquivariantMVRMSNorm(c_mv=8, eps=1.0, alpha_null=0.0)
        sig = norm_pure._inner_sig.to(torch.float64)
        metric_err = float((M_full.T @ torch.diag(sig) @ M_full - torch.diag(sig)).abs().max().item())
        self.assertLess(metric_err, 1e-12)

        # Arbitrary non-null multivector across all 16 blades
        x = torch.randn((2, 8, 8, 16), dtype=torch.float32) * 3.0
        with torch.no_grad():
            norm_pure.gamma.copy_(torch.linspace(0.7, 1.4, 8).view(1, 1, 8, 1))
            # (a) alpha_null=0.0: exact SO^+(1,3) equivariance under combined boost + rotation (< 1e-5)
            x_tr = torch.einsum("ij,bmcj->bmci", M_full.float(), x)
            y_tr = norm_pure(x_tr)
            y_ref = torch.einsum("ij,bmcj->bmci", M_full.float(), norm_pure(x))
            err_so13 = float((y_tr - y_ref).abs().max().item())
            self.assertLess(err_so13, 1e-5, f"SO^+(1,3) equivariance error {err_so13}")

            # (b) alpha_null=0.05: exact SO(3) rotation equivariance (< 1e-5)
            norm_spur = Cl13EquivariantMVRMSNorm(c_mv=8, eps=1.0, alpha_null=0.05)
            norm_spur.gamma.copy_(norm_pure.gamma)
            x_rot = torch.einsum("ij,bmcj->bmci", M_so3.float(), x)
            y_rot = norm_spur(x_rot)
            y_rot_ref = torch.einsum("ij,bmcj->bmci", M_so3.float(), norm_spur(x))
            err_so3 = float((y_rot - y_rot_ref).abs().max().item())
            self.assertLess(err_so3, 1e-5, f"SO(3) equivariance error {err_so3}")

            # (c) alpha_null=0.05: exact spurion-covariant SO^+(1,3) identity
            # Under X -> M_full X and u_lab = e_0 -> u' = Lam e_0, Cartan Euclidean form wrt u' is ||M_full^{-1} X'||_E^2 = ||X||_E^2!
            M_inv = torch.linalg.inv(M_full).float()
            xf = x_tr.float()
            sq_u_prime = torch.einsum("ij,bmcj->bmci", M_inv, xf).pow(2)
            ms = (xf * xf) * norm_spur._inner_sig.view(1, 1, 1, 16)
            g_sum = (
                ms[..., 0:1].abs()
                + ms[..., 1:5].sum(dim=-1, keepdim=True).abs()
                + ms[..., 5:11].sum(dim=-1, keepdim=True).abs()
                + ms[..., 11:15].sum(dim=-1, keepdim=True).abs()
                + ms[..., 15:16].abs()
            ).mean(dim=-2, keepdim=True)
            s_spur_prime = sq_u_prime.mean(dim=(-2, -1), keepdim=True)
            y_cov = xf * (norm_spur.gamma.float() * torch.rsqrt(g_sum + 0.05 * s_spur_prime + 1.0))
            y_cov_ref = torch.einsum("ij,bmcj->bmci", M_full.float(), norm_spur(x))
            err_cov = float((y_cov - y_cov_ref).abs().max().item())
            self.assertLess(err_cov, 1e-5, f"Spurion-covariant SO^+(1,3) error {err_cov}")

    def test_extreme_null_vector_bounded_fp16_and_gpu_gradscaler(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(7521)
        lgatr = Gen7FlashLGATr(d_fuse=128, c_mv=8, n_layers=2, n_heads=4, mv_rmsnorm=True).to(dev)
        bsz, n_p = 2, 16
        part_feat = torch.randn((bsz, n_p, 128), device=dev, dtype=torch.float32) * 3.0
        # Pure massless/null 3 TeV 4-vectors (p^2 == 0 identically!) + 2500 mm displacements
        e_null = torch.full((bsz, n_p, 1), 3000.0, device=dev, dtype=torch.float32)
        part_p4 = torch.cat([e_null, torch.zeros_like(e_null), torch.zeros_like(e_null), e_null], dim=-1)
        part_xyz = torch.randn((bsz, n_p, 3), device=dev, dtype=torch.float32) * 2500.0
        v_pv_mm = torch.zeros((bsz, 3), device=dev, dtype=torch.float32)
        pair_18 = torch.randn((bsz, n_p, n_p, 18), device=dev, dtype=torch.float32)
        part_mask = torch.ones((bsz, n_p), device=dev, dtype=torch.bool)

        # Verify per-head QK inner product bound |q_sig . k_sd| << 65,504 even on raw huge null vectors
        q_norm = lgatr.layers[0]["q_mv_norm"]
        k_norm = lgatr.layers[0]["k_mv_norm"]
        null_mv = torch.zeros((bsz * 4, n_p, 2, 16), device=dev, dtype=torch.float32)
        null_mv[..., 1] = 1e5
        null_mv[..., 4] = 1e5  # p^2 = (1e5)^2 - (1e5)^2 == 0!
        qn = q_norm(null_mv)
        kn = k_norm(null_mv)
        max_qk = float((qn * lgatr._inner_sig.view(1, 1, 1, 16) * kn).sum(dim=(-2, -1)).abs().max().item())
        self.assertLess(max_qk, 1000.0, f"Null-vector QK dot product unbounded: {max_qk}")

        use_fp16 = dev.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", init_scale=1024.0, enabled=use_fp16)
        with torch.amp.autocast(device_type=dev.type, dtype=torch.float16, enabled=use_fp16):
            out = lgatr(part_feat, part_p4, part_xyz, v_pv_mm, pair_18, part_mask)
            loss = out.float().pow(2).mean()
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertTrue(torch.isfinite(loss).item())
        scaler.scale(loss).backward()
        scaler.unscale_(torch.optim.AdamW(lgatr.parameters(), lr=1e-3))
        for name, p in lgatr.named_parameters():
            if p.requires_grad:
                self.assertIsNotNone(p.grad, f"Missing grad on {name}")
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad on {name}")
        # Verify MV-RMSNorm gamma params (4D) are automatically excluded from Muon (routed to AdamW)
        opt = HybridMuonAdamW(lgatr.named_parameters(), use_muon=True)
        muon_ids = {id(p) for g in opt.param_groups if g.get("group_type") == "muon" for p in g["params"]}
        self.assertGreater(len(muon_ids), 0, "Expected non-empty Muon param group for Gen7FlashLGATr!")
        for name, p in lgatr.named_parameters():
            if "mv_norm" in name or "mv_out_norm" in name:
                self.assertNotIn(id(p), muon_ids, f"MV-RMSNorm param {name} must not enter Muon!")


class TestGen75Rung1BTauMuAndProc5(unittest.TestCase):
    """Gate-0 #4: Rung 1B delta-ray tau_mu rescue (Tighten #6), macro-4 grad parity < 1e-6, unbiased NWJ proc5."""

    def test_rescued_tau_mu_works_without_pmu_xyz_gev_and_never_flips_tau_had(self) -> None:
        bsz = 6
        y4 = torch.tensor([2, 2, 2, 1, 0, 3], dtype=torch.long)
        y7 = torch.tensor([3, 3, 5, 1, 0, 6], dtype=torch.long)  # [tau_e(resc), tau_e(no_mu), tau_had(NEVER), mu, e, nc]
        tau_br = torch.tensor([0, 0, 2, -1, -1, -1], dtype=torch.long)
        e_lep = torch.tensor([120.0, 120.0, 120.0, 0.0, 0.0, 0.0], dtype=torch.float32)

        spec_feat = torch.zeros((bsz, 10), dtype=torch.float32)
        # Event 0 & Event 2 have spectrometer muon matching ~115 GeV; Event 1 has NO muon
        spec_feat[0, 0] = 1.0
        spec_feat[0, 3] = math.log1p(115.0) / 8.0
        spec_feat[2, 0] = 1.0
        spec_feat[2, 3] = math.log1p(115.0) / 8.0

        obs_batch = {"spec_feat_clean": spec_feat}
        train_meta = {
            "label_4": y4,
            "label_7": y7,
            "tau_branch": tau_br,
            "tau_branch_valid": torch.ones((bsz,), dtype=torch.bool),
            "true_e_lep_gev": e_lep,
            "bg_proc_id": torch.tensor([0, 0, 0, 2, 0, 4], dtype=torch.long),
            "charm_flag": torch.zeros((bsz,), dtype=torch.float32),
            "is_labeled_mc": torch.ones((bsz,), dtype=torch.bool),
            "rn_log_u7": torch.zeros((bsz, 7), dtype=torch.float32),
        }
        # Deliberately OMIT `pmu_xyz_gev` from `out` (Tighten #6!)
        torch.manual_seed(7530)
        out = {
            "logits7": torch.randn((bsz, 7), requires_grad=True),
            "proc5_logits": torch.randn((bsz, 5), requires_grad=True),
            "s_tau": torch.randn((bsz,)),
            "charm_logit": torch.randn((bsz,), requires_grad=True),
        }
        resc = DynamicRNLALoss.compute_rescued_tau_mu(y4, train_meta, out, obs_batch)
        self.assertEqual(resc.tolist(), [True, False, False, False, False, False])

        loss_fn = DynamicRNLALoss(gen75_clean_taumu_unbiased_proc5=True, marginal_4_weight=0.75)
        l_with_obs, d_with = loss_fn(out, train_meta, obs_batch=obs_batch)
        l_no_obs, d_no = loss_fn(out, train_meta, obs_batch=None)
        self.assertGreater(abs(float(d_with["rnla_ce"].item()) - float(d_no["rnla_ce"].item())), 1e-4)
        self.assertTrue(torch.isfinite(l_with_obs).item())
        # Verify custom marginal_4_weight=0.75 matches legacy _menon_7_to_4_ce_zerosync(..., 0.75) when no rescue!
        l_ref_ce = DynamicRNLALoss._menon_7_to_4_ce_zerosync(out["logits7"], y7, y4, marginal_4_weight=0.75)
        self.assertLess(abs(float(d_no["rnla_ce"].item()) - float(l_ref_ce.item())), 1e-5)

    def test_exact_macro4_and_full_subbranch_gradient_parity(self) -> None:
        torch.manual_seed(7531)
        bsz = 32
        y4 = torch.randint(0, 4, (bsz,))
        y7 = torch.where(
            y4 == 0,
            torch.zeros_like(y4),
            torch.where(
                y4 == 1,
                torch.randint(1, 3, (bsz,)),
                torch.where(y4 == 2, torch.randint(3, 6, (bsz,)), torch.full_like(y4, 6)),
            ),
        )
        rn_u = torch.randn((bsz, 7)) * 0.3

        z_leg = torch.randn((bsz, 7), requires_grad=True)
        z_g75 = z_leg.detach().clone().requires_grad_(True)

        l_leg = DynamicRNLALoss._menon_7_to_4_ce_zerosync(z_leg + rn_u, y7, y4, marginal_4_weight=0.50)
        l_g75 = DynamicRNLALoss._chain_rule_7_to_4_ce_zerosync(
            z_g75, rn_u, y7, y4, rescued_tau_mu=None, w_macro4=1.50, w_mu_sub=1.00, w_tau_sub=1.00
        )
        l_leg.backward()
        l_g75.backward()
        self.assertLess(abs(float(l_leg.item()) - float(l_g75.item())), 1e-6)
        self.assertLess(float((z_leg.grad - z_g75.grad).abs().max().item()), 1e-6)

        # Also verify macro-4 gradient invariance even WITH active rescued_tau_mu flips!
        resc = (y4 == 2) & (y7 == 3)
        z_flip = z_leg.detach().clone().requires_grad_(True)
        l_flip = DynamicRNLALoss._chain_rule_7_to_4_ce_zerosync(
            z_flip, rn_u, y7, y4, rescued_tau_mu=resc, w_macro4=1.50, w_mu_sub=1.00, w_tau_sub=1.00
        )
        l_flip.backward()
        # Sum of gradients inside each macro group = dL / d(macro_4 logit) -> MUST be identical (< 1e-6)!
        g4_leg = torch.stack([z_leg.grad[:, 0], z_leg.grad[:, 1:3].sum(1), z_leg.grad[:, 3:6].sum(1), z_leg.grad[:, 6]], dim=1)
        g4_flip = torch.stack([z_flip.grad[:, 0], z_flip.grad[:, 1:3].sum(1), z_flip.grad[:, 3:6].sum(1), z_flip.grad[:, 6]], dim=1)
        self.assertLess(float((g4_leg - g4_flip).abs().max().item()), 1e-6)

    def test_unbiased_nwj_guarded_proc5_pins_e_bkg_near_one(self) -> None:
        torch.manual_seed(7532)
        n_sig, n_bg = 600, 600
        # 1D Gaussian signal N(+1.0, 1) vs background N(-0.5, 1) + flexible MLP head (matching neural proc5_logits)
        x_sig = torch.randn((n_sig,)) + 1.0
        x_bg = torch.randn((n_bg,)) - 0.5
        x_all = torch.cat([x_sig, x_bg], dim=0)
        # Inject rare extreme background outlier at x = +6.0 that linear-tail logistic alone would leave near lg5=+12
        x_all[n_sig] = 6.0
        pid6 = torch.cat([torch.zeros((n_sig,), dtype=torch.long), torch.ones((n_bg,), dtype=torch.long)], dim=0)
        rn_u = torch.zeros((n_sig + n_bg, 7), dtype=torch.float32)
        s_tau_det = x_all.detach()

        head = torch.nn.Sequential(
            torch.nn.Linear(1, 32),
            torch.nn.SiLU(),
            torch.nn.Linear(32, 5),
        )
        opt = torch.optim.Adam(head.parameters(), lr=0.02)
        for _ in range(400):
            opt.zero_grad()
            lg5 = head(x_all.unsqueeze(-1))
            loss = DynamicRNLALoss._unbiased_focus_process_ratio_zerosync(
                lg5, pid6, s_tau_det, rn_u, l2_reg=2e-4, nwj_weight=0.005
            )
            self.assertGreater(float(loss.item()), 0.0)
            loss.backward()
            opt.step()
        with torch.no_grad():
            lg_bg = head(x_all[n_sig:].unsqueeze(-1))[:, 0].clamp(-15.0, 20.0)
            e_bkg = float(torch.exp(lg_bg).mean().item())
        self.assertGreater(e_bkg, 0.75, f"proc5 E_bkg collapsed low: {e_bkg}")
        self.assertLess(e_bkg, 1.35, f"proc5 E_bkg exploded: {e_bkg}")


class TestGen75Rung2CMOSGateAndNDIVE3(unittest.TestCase):
    """Gate-0 #5: CMOS pre-gate, meta-aligned noise injection, Cauchy-IRLS PV, anchor-relative seeds, torch.compile."""

    def test_cmos_dark_floor_and_hot_column_veto_physics(self) -> None:
        # Build single event with:
        #   - 100 dark 1-pix hits @ 0.1169 MIP (including in cols adjacent to hot col!) -> 100% dropped
        #   - 2 multi-pixel clusters (n_pix=2) @ 0.15 MIP -> 100% kept (raw_subpix_rcq invariant!)
        #   - 10 multi-plane hot-column 1-pix hits in col 1000 @ 0.85 MIP, rows spanning 200..7000 -> 100% dropped
        #   - 6 single-plane hot-column 1-pix hits in col 2000 @ 0.85 MIP, rows spanning 100..4000 -> 100% dropped
        #   - 8 straight beam-muon 1-pix hits in col 3000 @ 0.90 MIP, rows spanning 500..515 (span=15 <= 50) -> 100% KEPT!
        #   - 8 dense-shower 1-pix hits in col 4000 + 4 hits in col 4001 @ 0.85 MIP, rows 100..2000 -> 100% KEPT!
        #   - 5 normal signal 1-pix hits @ 0.25 MIP in distinct cols -> 100% KEPT!
        cols: list[int] = []
        rows: list[int] = []
        edeps: list[float] = []
        npixs: list[int] = []
        tags: list[str] = []

        # Dark hits (including flooding col 999 & 1001 next to hot col 1000!)
        for k in range(100):
            c = 999 if k < 20 else (1001 if k < 40 else 500 + k * 13)
            cols.append(c)
            rows.append((k * 83) % PIXEL_NY)
            edeps.append(float(PIXEL_THR_MIP))
            npixs.append(1)
            tags.append("dark")

        # Low-edep multi-pixel clusters
        for k in range(2):
            cols.append(700 + k * 50)
            rows.append(1200 + k * 100)
            edeps.append(0.15)
            npixs.append(2)
            tags.append("mpix_low")

        # Multi-plane hot column (col 1000)
        for k in range(10):
            cols.append(1000)
            rows.append(200 + k * 700)
            edeps.append(0.85)
            npixs.append(1)
            tags.append("hot_multi")

        # Single-plane hot column (col 2000)
        for k in range(6):
            cols.append(2000)
            rows.append(100 + k * 700)
            edeps.append(0.85)
            npixs.append(1)
            tags.append("hot_single")

        # Straight beam muon (col 3000, tight row span = 14 <= 50)
        for k in range(8):
            cols.append(3000)
            rows.append(500 + k * 2)
            edeps.append(0.90)
            npixs.append(1)
            tags.append("beam_mu")

        # Dense shower (col 4000 has 8 hits, col 4001 has 4 hits -> 8 < 3*4+2 = 14 -> spared!)
        for k in range(8):
            cols.append(4000)
            rows.append(100 + k * 250)
            edeps.append(0.85)
            npixs.append(1)
            tags.append("shower")
        for k in range(4):
            cols.append(4001)
            rows.append(150 + k * 400)
            edeps.append(0.85)
            npixs.append(1)
            tags.append("shower")

        # Normal 1-pix signal hits >= 0.20 MIP
        for k in range(5):
            cols.append(5000 + k * 200)
            rows.append(2000 + k * 300)
            edeps.append(0.25)
            npixs.append(1)
            tags.append("sig_1pix")

        n_cl = len(cols)
        morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        morph[:, 5] = torch.tensor(edeps, dtype=torch.float32)
        morph[:, 7] = torch.tensor([(n & 0x1F) | (1 << 5) for n in npixs], dtype=torch.float32)
        keep = compute_cmos_physics_keep_mask(
            torch.tensor(cols, dtype=torch.uint16),
            torch.tensor(rows, dtype=torch.uint16),
            morph,
            torch.zeros((n_cl,), dtype=torch.int64),
            1,
        )
        for i, tag in enumerate(tags):
            if tag in ("dark", "hot_multi", "hot_single"):
                self.assertFalse(bool(keep[i].item()), f"{tag} hit at idx {i} was NOT rejected!")
            else:
                self.assertTrue(bool(keep[i].item()), f"{tag} hit at idx {i} was falsely vetoed!")

    def test_fast_exit_ipt_encoder_rejects_hot_column_fake_tracklets(self) -> None:
        bsz = 1
        # Place 12 hot-col hits across IPT planes 12, 13, 14 at col 1500
        n_cl = 12
        cl_plane = torch.tensor([12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14], dtype=torch.uint8)
        cl_col = torch.full((n_cl,), 1500, dtype=torch.uint16)
        cl_row = torch.tensor([500, 1000, 1500, 2000] * 3, dtype=torch.uint16)
        morph = torch.zeros((n_cl, 8), dtype=torch.float32)
        morph[:, 5] = 0.85
        morph[:, 7] = float((1 & 0x1F) | (1 << 5))
        batch = {
            "cl_plane": cl_plane,
            "cl_peak_col": cl_col,
            "cl_peak_row": cl_row,
            "cl_morph_feat": morph,
            "batch_cl_ptr": torch.tensor([0, n_cl], dtype=torch.int64),
        }
        spec_out = {
            "spec_xyz_mm": torch.zeros((bsz, 8, 3)),
            "spec_dir": torch.tensor([[[0.0, 0.0, 1.0]] * 8]),
            "spec_qp": torch.zeros((bsz, 8)),
            "spec_mask": torch.zeros((bsz, 8), dtype=torch.bool),
            "spec_cov_xy": torch.ones((bsz, 8, 2)),
            "spec_cov_txty": torch.ones((bsz, 8, 2)) * 1e-4,
        }
        down = torch.tensor([True])
        enc_off = FastExitIPTIntermEncoder(d_si=64, n_ipt_out=4, cmos_pregate=False).eval()
        enc_on = FastExitIPTIntermEncoder(d_si=64, n_ipt_out=4, cmos_pregate=True).eval()
        enc_on.load_state_dict(enc_off.state_dict())
        with torch.no_grad():
            o_off = enc_off(batch, spec_out, down)
            o_on = enc_on(batch, spec_out, down)
        self.assertGreater(float(o_off["n_ipt_cl"].item()), 0.0)
        self.assertEqual(float(o_on["n_ipt_cl"].item()), 0.0)
        self.assertFalse(bool(o_on["ipt_trk_mask"].any().item()))

    def test_cauchy_irls_reduces_displaced_track_pv_pull(self) -> None:
        torch.manual_seed(7540)
        nd_lin = Gen7BilloirNDIVE(d_si=32, min_scale_mm=0.0025, irls_axis_sv=False).eval()
        nd_irls = Gen7BilloirNDIVE(d_si=32, min_scale_mm=0.0025, irls_axis_sv=True).eval()
        # Load identical weights so the ONLY difference is 3-step Cauchy IRLS + rank-1 SV prior
        nd_irls.load_state_dict(nd_lin.state_dict(), strict=False)
        # Lock uniform high pi_pv weights and high track energy (low MCS) so geometry dominates cleanly
        with torch.no_grad():
            for m in (nd_lin, nd_irls):
                m.pv_weight_head[-1].weight.zero_()
                m.pv_weight_head[-1].bias.fill_(3.0)  # sigmoid(3) ~ 0.953 for every track
                m.logE_head[-1].weight.zero_()
                m.logE_head[-1].bias.copy_(torch.tensor([3.0, -3.0]))

        # True PV inside Front30 (12 mm upstream of Plane 1); 5 prompt tracks + 1 displaced outlier shifted +0.60 mm in X!
        n_act, m_trk = 1, 6
        z1_val = float(_PIXEL_Z_15_NP[1])
        z2_val = float(_PIXEL_Z_15_NP[2])
        z_pv = z1_val - 12.0
        dz = z1_val - z_pv
        tx_vals = torch.tensor([[0.05, -0.05, 0.03, -0.03, 0.01, 0.04]], dtype=torch.float32)
        ty_vals = torch.tensor([[0.02, 0.03, -0.04, -0.02, 0.05, -0.03]], dtype=torch.float32)
        x_off = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.60]], dtype=torch.float32)  # 600 um outlier!
        x1 = x_off + tx_vals * dz
        y1 = ty_vals * dz
        z1 = torch.full((n_act, m_trk), z1_val)
        z2 = torch.full((n_act, m_trk), z2_val)
        trk_state_0 = torch.stack([x1, y1, z1, tx_vals, ty_vals], dim=-1)
        cov = torch.eye(2).view(1, 1, 2, 2).expand(n_act, m_trk, 2, 2).clone() * (0.006 ** 2)
        trk_mask = torch.ones((n_act, m_trk), dtype=torch.bool)
        trk_feat = torch.zeros((n_act, m_trk, 32))
        v_anchor = torch.tensor([[0.0, 0.0, z_pv]])
        cal_axis = torch.tensor([[0.0, 0.0, z_pv, 0.02, 0.01, 1.0]])

        with torch.no_grad():
            o_lin = nd_lin(trk_feat, trk_state_0, z2, cov, cov, trk_mask, v_anchor, cal_coarse_axis=cal_axis)
            o_irls = nd_irls(trk_feat, trk_state_0, z2, cov, cov, trk_mask, v_anchor, cal_coarse_axis=cal_axis)

        pull_lin = abs(float(o_lin["vtx_xyz_mm"][0, 0, 0].item()))
        pull_irls = abs(float(o_irls["vtx_xyz_mm"][0, 0, 0].item()))
        self.assertGreater(pull_lin, 0.05, f"Expected linear Billoir to be pulled by 600 um outlier, got {pull_lin}")
        self.assertLess(pull_irls, pull_lin / 3.0, f"Cauchy IRLS did not suppress outlier pull: {pull_irls} vs {pull_lin}")

    def test_anchor_relative_seed_prio_and_exact_p1_p2_fit(self) -> None:
        torch.manual_seed(7541)
        fe = Gen7VertexSiFrontend(
            d_si=32, n_trk_slots=8, n_ptv3_blocks=1, gen741_siclean=True, gen75_cmos_gate_irls_ndive=True
        ).eval()
        # (a) Exact (p1, p2) fit: 1 true hit at p2 (w=0.85, x=1.0) + 20 halo hits at p2 (w=0.15, x=10.0)
        #     + 50 shower hits at p2+1 (w=0.95, x=50.0) -> p2+1 MUST contribute 0.0, and x2 MUST stay near 1.0!
        z1, z2, z3 = float(_PIXEL_Z_15_NP[1]), float(_PIXEL_Z_15_NP[2]), float(_PIXEL_Z_15_NP[3])
        n_cl = 1 + 1 + 20 + 50
        sub_xyz = torch.zeros((n_cl, 3))
        sub_xyz[0] = torch.tensor([0.0, 0.0, z1])
        sub_xyz[1] = torch.tensor([1.0, 0.0, z2])
        sub_xyz[2:22, 0] = 10.0
        sub_xyz[2:22, 2] = z2
        sub_xyz[22:, 0] = 50.0
        sub_xyz[22:, 2] = z3
        sub_cov = torch.eye(2).view(1, 2, 2).expand(n_cl, 2, 2).clone() * 1e-4
        hit_to_trk = torch.zeros((n_cl, 8))
        hit_to_trk[0, 0] = 0.90
        hit_to_trk[1, 0] = 0.85
        hit_to_trk[2:22, 0] = 0.15
        hit_to_trk[22:, 0] = 0.95
        cl_pl = torch.tensor([1] + [2] * 21 + [3] * 50, dtype=torch.int64)
        cl_ev = torch.zeros((n_cl,), dtype=torch.int64)
        v_anc = torch.tensor([[0.0, 0.0, z1]])
        with torch.no_grad():
            st, z2_e, _, _, has_2 = fe._fit_earliest_2plane_tracks_fp32(sub_xyz, sub_cov, hit_to_trk, cl_pl, cl_ev, v_anc, 1)
        self.assertTrue(bool(has_2[0, 0].item()))
        self.assertAlmostEqual(float(z2_e[0, 0].item()), z2, places=3)  # ZERO p2+1 bleed!
        x2_est = float(st[0, 0, 0].item() + st[0, 0, 3].item() * (z2 - z1))
        self.assertLess(abs(x2_est - 1.0), 0.35, f"Halo hits pulled x2_est={x2_est} away from true 1.0 mm!")

        # (b) Anchor-relative seed_prio: call trk_mask_head directly with Interm150 anchor at Plane 8!
        #     Construct 12 Plane-0 stray hits + 1 Plane-8 hit (with n_trk_slots=8, Plane 8 is pushed out of top-8
        #     by legacy head, whereas anchor-relative head promotes Plane 8 strictly to slot 0!)
        fe_leg = Gen7VertexSiFrontend(
            d_si=32, n_trk_slots=8, n_ptv3_blocks=1, gen741_siclean=True, gen75_cmos_gate_irls_ndive=False
        ).eval()
        fe_leg.trk_mask_head.load_state_dict(fe.trk_mask_head.state_dict())
        z_p8 = float(_PIXEL_Z_15_NP[8])
        n_seed_cl = 13
        sub_emb_s = torch.zeros((n_seed_cl, 32))
        sub_emb_s[:12, 0] = 1.0   # stray Plane-0 signature
        sub_emb_s[12, 1] = 3.0    # Interm150 Plane-8 signature
        cl_trk_s = torch.randn((n_seed_cl, 32))
        cl_pl_s = torch.tensor([0] * 12 + [8], dtype=torch.int64)
        edep_s = torch.full((n_seed_cl,), 1.0)
        wphys_s = torch.full((n_seed_cl,), 0.8)
        cl_ev_s = torch.zeros((n_seed_cl,), dtype=torch.int64)
        v_anc_p8 = torch.tensor([[0.0, 0.0, z_p8]])
        with torch.no_grad():
            _, q_rel = fe.trk_mask_head(sub_emb_s, cl_trk_s, cl_pl_s, edep_s, wphys_s, cl_ev_s, v_anc_p8)
            _, q_leg = fe_leg.trk_mask_head(sub_emb_s, cl_trk_s, cl_pl_s, edep_s, wphys_s, cl_ev_s, v_anc_p8)
            # Perturbing the Plane-8 cluster embedding MUST change slot-0 seed under anchor-relative priority,
            # while legacy priority (Planes 0..0 fill all 8 slots) sees Plane 8 only via KV attention, NOT slot-0 seed!
            sub_emb_s2 = sub_emb_s.clone()
            sub_emb_s2[12, 2] = 5.0
            _, q_rel2 = fe.trk_mask_head(sub_emb_s2, cl_trk_s, cl_pl_s, edep_s, wphys_s, cl_ev_s, v_anc_p8)
            _, q_leg2 = fe_leg.trk_mask_head(sub_emb_s2, cl_trk_s, cl_pl_s, edep_s, wphys_s, cl_ev_s, v_anc_p8)
        d_rel_slot0 = float((q_rel[0, 0] - q_rel2[0, 0]).abs().max().item())
        d_leg_slot0 = float((q_leg[0, 0] - q_leg2[0, 0]).abs().max().item())
        self.assertGreater(d_rel_slot0, d_leg_slot0 * 2.0 + 1e-2, f"Plane-8 did not take slot-0 seed: rel={d_rel_slot0}, leg={d_leg_slot0}")

    def test_cmos_edge_cases_bounds_all_dropped_and_precompact_parity(self) -> None:
        # (a) n_ev=0 returns deterministic all-False zeros (never uninitialized memory!)
        morph10 = torch.ones((10, 8), dtype=torch.float32)
        m_empty = compute_cmos_physics_keep_mask(
            torch.zeros((10,), dtype=torch.uint16),
            torch.zeros((10,), dtype=torch.uint16),
            morph10,
            torch.zeros((10,), dtype=torch.int64),
            0,
        )
        self.assertEqual(tuple(m_empty.shape), (10,))
        self.assertFalse(bool(m_empty.any().item()))

        # (b) OOB cl_ev clamp + float NaN/Inf inputs in col/row/morph[:,7] never crash or OOB
        morph_bad = torch.zeros((4, 8), dtype=torch.float32)
        morph_bad[:, 5] = 0.85
        morph_bad[:, 7] = torch.tensor([float("nan"), float("inf"), float("-inf"), 33.0])
        col_bad = torch.tensor([float("nan"), float("inf"), -5.0, 99999.0], dtype=torch.float32)
        row_bad = torch.tensor([float("-inf"), float("nan"), 99999.0, -10.0], dtype=torch.float32)
        m_bad = compute_cmos_physics_keep_mask(
            col_bad, row_bad, morph_bad, torch.tensor([0, 5, -3, 99], dtype=torch.int64), 1
        )
        self.assertEqual(tuple(m_bad.shape), (4,))
        self.assertEqual(m_bad.dtype, torch.bool)

        # (c) col==0 and col==PIXEL_NX-1 across 2 events: ZERO cross-event adjacency wrap-around!
        #     Event 0 has 6 hits at col=PIXEL_NX-1 (hot col!); Event 1 has 6 hits at col=0 (hot col!).
        #     If flattened 1D padding wrapped across events, adj_max would be 6 -> false spare!
        n_h = 6
        cols_b = torch.tensor([PIXEL_NX - 1] * n_h + [0] * n_h, dtype=torch.uint16)
        rows_b = torch.tensor([100 + 200 * k for k in range(n_h)] * 2, dtype=torch.uint16)
        ev_b = torch.tensor([0] * n_h + [1] * n_h, dtype=torch.int64)
        morph_b = torch.zeros((2 * n_h, 8), dtype=torch.float32)
        morph_b[:, 5] = 0.85
        morph_b[:, 7] = float((1 & 0x1F) | (1 << 5))
        keep_b = compute_cmos_physics_keep_mask(cols_b, rows_b, morph_b, ev_b, 2)
        self.assertFalse(bool(keep_b.any().item()), "Boundary hot cols (0 / PIXEL_NX-1) leaked across events!")

        # (d) All-dropped (n_kept==0) and single-event-all-dropped with first_real_st locked
        cfg = _cfg_g741_a("static_mipart_32", gen75_cmos_gate_irls_ndive=True)
        torch.manual_seed(7545)
        model = PinpointGen6UnifiedNet(cfg).eval()
        obs_d = make_synthetic_gen6_batch(batch_size=3, clusters_per_event=10, seed=7546)
        obs_d["has_si_obs"] = torch.tensor([True, True, False])
        obs_d["has_vtx_si_obs"] = torch.tensor([True, True, False])
        obs_d["has_downstream_si_obs"] = torch.tensor([True, True, False])
        obs_d["first_real_st"] = torch.tensor([0, 1, 20], dtype=torch.long)
        # Force all clusters in event 0 to be 1-pix dark hits (< 0.20 MIP) -> single-event all-dropped
        c_ptr = obs_d["batch_cl_ptr"]
        c0_end = int(c_ptr[1].item())
        obs_one = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs_d.items()}
        obs_one["cl_morph_feat"][:c0_end, 5] = float(PIXEL_THR_MIP)
        obs_one["cl_morph_feat"][:c0_end, 7] = float((1 & 0x1F) | (1 << 5))
        obs_all = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs_d.items()}
        obs_all["cl_morph_feat"][:, 5] = float(PIXEL_THR_MIP)
        obs_all["cl_morph_feat"][:, 7] = float((1 & 0x1F) | (1 << 5))
        with torch.no_grad():
            o_one = model(obs_one)
            o_all = model(obs_all)
        self.assertTrue(torch.isfinite(o_one["logits7"]).all().item())
        self.assertTrue(torch.isfinite(o_all["logits7"]).all().item())
        self.assertEqual(int(o_all["active_si_cl_idx"].shape[0]), 0)
        self.assertEqual(int(o_all["w_phys_logits"].shape[0]), 0)

        # (e) CPU-precomputed vtx_si_* compaction matches non-precompact path bit-for-bit (0.0 diff)
        obs_base = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=12, seed=7547)
        obs_base["has_si_obs"] = torch.tensor([True, False, True, False])
        obs_base["has_vtx_si_obs"] = torch.tensor([True, False, True, False])
        obs_base["has_downstream_si_obs"] = torch.tensor([True, True, True, False])
        obs_base["first_real_st"] = torch.tensor([0, 15, 1, 25], dtype=torch.long)
        # Build matching vtx_si_* keys for active events [0, 2]
        cp = obs_base["batch_cl_ptr"].long()
        cnt = cp[1:] - cp[:-1]
        cl_ev_p = torch.repeat_interleave(torch.arange(4, dtype=torch.long), cnt)
        vtx_mask = obs_base["has_vtx_si_obs"][cl_ev_p]
        vtx_idx = torch.nonzero(vtx_mask, as_tuple=False).squeeze(-1)
        act_ev = torch.tensor([0, 2], dtype=torch.long)
        vtx_ptr = torch.cat([torch.zeros((1,), dtype=torch.long), torch.cumsum(cnt[act_ev], dim=0)])
        ev_sp = obs_base["ev_raw_ptr"].long()
        sp_cnt = ev_sp[1:] - ev_sp[:-1]
        sp_ev = torch.repeat_interleave(torch.arange(4, dtype=torch.long), sp_cnt)
        sp_idx = torch.nonzero(obs_base["has_vtx_si_obs"][sp_ev], as_tuple=False).squeeze(-1)
        vtx_sp_ptr = torch.cat([torch.zeros((1,), dtype=torch.long), torch.cumsum(sp_cnt[act_ev], dim=0)])
        obs_pre = dict(obs_base)
        obs_pre["vtx_si_act_idx"] = act_ev
        obs_pre["vtx_si_cl_idx"] = vtx_idx
        obs_pre["vtx_si_cl_mask"] = vtx_mask
        obs_pre["vtx_si_cl_ptr"] = vtx_ptr
        obs_pre["vtx_si_sp_idx"] = sp_idx
        obs_pre["vtx_si_ev_raw_ptr"] = vtx_sp_ptr
        with torch.no_grad():
            o_fb = model(obs_base)
            o_pc = model(obs_pre)
        self.assertEqual(float((o_fb["logits7"] - o_pc["logits7"]).abs().max().item()), 0.0)
        self.assertTrue(torch.equal(o_fb["active_si_cl_idx"], o_pc["active_si_cl_idx"]))

    def test_malformed_batch_cl_ptr_raises_value_error(self) -> None:
        for flag in (False, True):
            cfg = _cfg_g741_a("static_mipart_32", gen75_cmos_gate_irls_ndive=flag)
            torch.manual_seed(7548)
            model = PinpointGen6UnifiedNet(cfg).eval()
            obs = make_synthetic_gen6_batch(batch_size=3, clusters_per_event=8, seed=7549)
            n_cl = int(obs["cl_plane"].shape[0])
            # Malformed batch_cl_ptr declares n_ptr_ev=4 > bsz=3
            obs["batch_cl_ptr"] = torch.tensor([0, 6, 12, 18, n_cl], dtype=torch.int64)
            with self.assertRaisesRegex(ValueError, r"Malformed batch_cl_ptr: n_ptr_ev=4 > bsz=3"):
                with torch.no_grad():
                    model(obs)

    def test_seal_guard_allows_hex_digests_and_blocks_deprecated_paths(self) -> None:
        allowed_paths = [
            "/tmp/inductor_cache/ek/3615781751511efcd836ddf78f372b5668c7b5ba5bb10084d1d042903e26b13b.best_config",
            "/tmp/triton/10081deadbeef0123456789abcdef012/kernel.cubin",
            "/tmp/cache/0123456789abcdef0123456789abcde10084abcd.pt",
            "/tmp/cache/deadbeef10082cafe0123456.bin",
        ]
        for p in allowed_paths:
            assert_gen6_unsealed_path(p)

        blocked_paths = [
            "/eos/project-f/fasersim-bonn/public/pinpoint/data/10081/00001.root",
            "/tmp/mc10084.parquet",
            "/tmp/run10082.root",
            "/tmp/10083a.pt",
            "/tmp/deadbeef_10084.parquet",
            "/tmp/deadbeef0123456789abcdef_10084.parquet",
            "/tmp/v6_clean_v3/r00.parquet",
            "/tmp/l2_ssl_300k/foo.pt",
            "/tmp/deadbeef10084cafe0123.bin",
        ]
        for p in blocked_paths:
            with self.assertRaises(SealViolationError, msg=f"Expected SealViolationError for {p}"):
                assert_gen6_unsealed_path(p)

        # Live audit-hook verification on exact 64-hex TorchInductor .best_config filename
        with tempfile.TemporaryDirectory(prefix="gen75_seal_hex_") as td:
            ek_dir = Path(td) / "inductor_cache" / "ek"
            ek_dir.mkdir(parents=True, exist_ok=True)
            cfg_file = ek_dir / "3615781751511efcd836ddf78f372b5668c7b5ba5bb10084d1d042903e26b13b.best_config"
            with Gen6SealAuditGuard() as guard:
                cfg_file.write_text('{"BLOCK_M": 64}\n', encoding="utf-8")
                self.assertEqual(cfg_file.read_text(encoding="utf-8").strip(), '{"BLOCK_M": 64}')
            self.assertEqual(guard.violations, [])

    def test_compact_active_si_ev_raw_ptr_variants_and_aug25_subpix_parity(self) -> None:
        cfg = _cfg_g741_a("flash_lgatr_32", gen75_lgatr_mv_rmsnorm=True, gen75_cmos_gate_irls_ndive=True)
        torch.manual_seed(7570)
        model = PinpointGen6UnifiedNet(cfg).eval()
        dev = torch.device("cpu")
        bsz = 4
        obs = make_synthetic_gen6_batch(batch_size=bsz, clusters_per_event=10, seed=7571)
        has_si = torch.tensor([True, False, True, False], dtype=torch.bool)
        obs["has_si_obs"] = has_si
        obs["has_vtx_si_obs"] = has_si
        obs["has_downstream_si_obs"] = torch.tensor([True, True, True, False], dtype=torch.bool)
        obs["first_real_st"] = torch.tensor([0, 15, 1, 25], dtype=torch.long)

        # Ensure every event has multi-pixel clusters (`n_pix = 3`) so n_sp_tot > 0 and ev_raw_ptr is strictly non-trivial
        n_cl = int(obs["cl_plane"].shape[0])
        cp = obs["batch_cl_ptr"].long()
        obs["cl_morph_feat"][:, 5] = 1.25  # well above 0.20 MIP dark floor
        obs["cl_morph_feat"][:, 7] = float((3 & 0x1F) | (1 << 5))  # n_pix=3 for every cluster
        n_sp_tot = 3 * n_cl
        raw_sp = torch.arange(n_sp_tot * 3, dtype=torch.float32).reshape(n_sp_tot, 3)
        ev_sp_valid = cp * 3
        obs["raw_subpix_rcq"] = raw_sp
        obs["ev_raw_ptr"] = ev_sp_valid
        v_anc = torch.zeros((bsz, 3), dtype=torch.float32)

        # 1. Valid ev_raw_ptr
        si_val, act_val, _, _, _ = model._compact_active_si_subbatch(obs, has_si, v_anc, bsz, dev, allow_precompact=False)
        self.assertIsNotNone(si_val)
        self.assertTrue(torch.equal(act_val, torch.tensor([0, 2], dtype=torch.int64)))
        expected_sp = torch.cat([raw_sp[ev_sp_valid[0]:ev_sp_valid[1]], raw_sp[ev_sp_valid[2]:ev_sp_valid[3]]], dim=0)
        self.assertTrue(torch.equal(si_val["raw_subpix_rcq"], expected_sp))
        self.assertIn("ev_raw_ptr", si_val)
        expected_ev_ptr = torch.tensor(
            [0, int(ev_sp_valid[1] - ev_sp_valid[0]), int((ev_sp_valid[1] - ev_sp_valid[0]) + (ev_sp_valid[3] - ev_sp_valid[2]))],
            dtype=torch.int64,
        )
        self.assertTrue(torch.equal(si_val["ev_raw_ptr"], expected_ev_ptr))

        # 2. Zero-filled, non-zero-start, mismatched-end, and negative-diff ev_raw_ptr -> fallback matches bit-for-bit!
        bad_ptrs = {
            "zero_filled": torch.zeros((bsz + 1,), dtype=torch.int64),
            "nonzero_start": torch.tensor([1, int(ev_sp_valid[1]), int(ev_sp_valid[2]), int(ev_sp_valid[3]), n_sp_tot], dtype=torch.int64),
            "mismatched_end": torch.tensor([0, int(ev_sp_valid[1]), int(ev_sp_valid[2]), int(ev_sp_valid[3]), n_sp_tot - 1], dtype=torch.int64),
            "negative_diff": torch.tensor([0, 20, 10, int(ev_sp_valid[3]), n_sp_tot], dtype=torch.int64),
        }
        for label, bad_p in bad_ptrs.items():
            obs_b = dict(obs)
            obs_b["ev_raw_ptr"] = bad_p
            si_b, _, _, _, _ = model._compact_active_si_subbatch(obs_b, has_si, v_anc, bsz, dev, allow_precompact=False)
            self.assertIsNotNone(si_b, msg=f"Failed {label}")
            self.assertNotIn("ev_raw_ptr", si_b, msg=f"Fallback did not pop bad ev_raw_ptr for {label}")
            self.assertTrue(torch.equal(si_b["raw_subpix_rcq"], expected_sp), msg=f"Subpix mismatch for {label}")

        # 3. Empty raw_subpix_rcq (n_sp_tot == 0)
        obs_emp = dict(obs)
        obs_emp["raw_subpix_rcq"] = torch.empty((0, 3), dtype=torch.float32)
        obs_emp["ev_raw_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64)
        si_emp, _, _, _, _ = model._compact_active_si_subbatch(obs_emp, has_si, v_anc, bsz, dev, allow_precompact=False)
        self.assertIsNotNone(si_emp)
        self.assertEqual(tuple(si_emp["raw_subpix_rcq"].shape), (0, 3))
        self.assertTrue(torch.equal(si_emp["ev_raw_ptr"], torch.zeros((3,), dtype=torch.int64)))

        # 4. inject_pixdark_and_hot_columns_with_meta -> _run_silicon (gen75_cmos_gate_irls_ndive=True, n_sp_tot > 0, uint8 pix_origin)
        #    Place original clusters safely away from deterministic hot cols [500, PIXEL_NX-500] so 100% of injected noise is vetoed
        #    and logits7 parity vs clean is strictly 0.0!
        obs_clean = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
        obs_clean["cl_peak_col"] = torch.full_like(obs_clean["cl_peak_col"], 2000)
        obs_clean["cl_peak_row"] = torch.full_like(obs_clean["cl_peak_row"], 2000)
        # Attach dummy vtx_si_* keys to prove inject_pixdark_and_hot_columns_with_meta pops all 6 stale keys
        for _pk in ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr"):
            obs_clean[_pk] = torch.zeros((1,), dtype=torch.int64)
        meta_clean = _make_full_train_meta(obs_clean, seed=7571)
        meta_clean["pix_origin"] = meta_clean["pix_origin"].to(torch.uint8)
        obs_inj, meta_inj = inject_pixdark_and_hot_columns_with_meta(
            obs_clean, meta_clean, n_dark_per_event=60, n_hot_columns=2, random_hot_cols=False, rng_seed=7572
        )
        for _pk in ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr"):
            self.assertNotIn(_pk, obs_inj)
            obs_clean.pop(_pk, None)
        self.assertTrue(torch.equal(obs_inj["raw_subpix_rcq"], obs_clean["raw_subpix_rcq"]))
        self.assertTrue(torch.equal(obs_inj["ev_raw_ptr"], obs_clean["ev_raw_ptr"]))
        self.assertEqual(meta_inj["pix_origin"].dtype, torch.uint8)
        self.assertEqual(int((meta_inj["pix_origin"] == 255).sum().item()), int(obs_inj["cl_plane"].shape[0]) - n_cl)
        with torch.no_grad():
            o_clean = model(obs_clean)
            o_inj = model(obs_inj)
        self.assertEqual(float((o_clean["logits7"] - o_inj["logits7"]).abs().max().item()), 0.0)
        self.assertEqual(int(o_inj["w_phys_logits"].shape[0]), int(o_clean["w_phys_logits"].shape[0]))
        self.assertEqual(int(o_inj["active_si_cl_idx"].shape[0]), int(o_clean["active_si_cl_idx"].shape[0]))

    def test_five_gen75_v3_combined_yamls_valid_unique_and_param_counts(self) -> None:
        base_lg_cfg, _ = load_gen6_yaml_bundle(CFG_DIR / "gen741_small_a_siclean_lgatr.yaml")
        base_mp_cfg, _ = load_gen6_yaml_bundle(CFG_DIR / "gen741_small_a_siclean.yaml")
        n_lg_base = sum(p.numel() for p in PinpointGen6UnifiedNet(base_lg_cfg).parameters())
        n_mp_base = sum(p.numel() for p in PinpointGen6UnifiedNet(base_mp_cfg).parameters())

        v3_specs = [
            ("gen75_r1a_r2a_lgatr.yaml", "flash_lgatr_32", True, True, 0.0, False, 0, n_lg_base + 65),
            ("gen75_r1a_r2a_lgatr_aug25.yaml", "flash_lgatr_32", True, True, 0.25, False, 0, n_lg_base + 65),
            ("gen75_r2a_mipart_aug25.yaml", "static_mipart_32", False, True, 0.25, False, 0, n_mp_base + 1),
            ("gen75_r1a_r2a_lgatr_aug25_cmuon_ema.yaml", "flash_lgatr_32", True, True, 0.25, True, 2, n_lg_base + 65),
            ("gen75_r2a_mipart_aug25_cmuon_ema.yaml", "static_mipart_32", False, True, 0.25, True, 2, n_mp_base + 1),
        ]
        # Collect all existing Phase-A + G741-A SHAs to prove strict uniqueness
        seen_shas = {base_lg_cfg.config_sha256(), base_mp_cfg.config_sha256()}
        for p_old in sorted(CFG_DIR.glob("gen75_*.yaml")):
            if p_old.name not in {s[0] for s in v3_specs} and not p_old.name.startswith("gen75_v4_"):
                c_old, _ = load_gen6_yaml_bundle(p_old)
                seen_shas.add(c_old.config_sha256())

        v3_shas: set[str] = set()
        for fname, fmode, mv_flag, cmos_flag, aug_p, cmuon, ema_ep, exp_params in v3_specs:
            p = CFG_DIR / fname
            self.assertTrue(p.is_file(), f"Missing v3 YAML: {p}")
            cfg, raw = load_gen6_yaml_bundle(p)
            self.assertEqual(cfg.gen7_fusion_mode, fmode)
            self.assertEqual(cfg.gen75_lgatr_mv_rmsnorm, mv_flag)
            self.assertFalse(cfg.gen75_clean_taumu_unbiased_proc5)
            self.assertEqual(cfg.gen75_cmos_gate_irls_ndive, cmos_flag)
            self.assertAlmostEqual(cfg.gen75_cmos_noise_aug_prob, aug_p, places=8)
            self.assertEqual(cfg.enable_cautious_muon, cmuon)
            p1b = raw["schedule_wsd"]["phase1b_cooldown"]
            self.assertEqual(int(p1b.get("ema_weights_last_epochs", 0)), ema_ep)
            if ema_ep > 0:
                self.assertAlmostEqual(float(p1b["ema_decay"]), 0.995, places=6)
            sha = cfg.config_sha256()
            self.assertNotIn(sha, v3_shas, f"Duplicate v3 SHA: {fname}")
            self.assertNotIn(sha, seen_shas, f"v3 SHA collided with existing config: {fname}")
            v3_shas.add(sha)
            n_params = sum(param.numel() for param in PinpointGen6UnifiedNet(cfg).parameters())
            self.assertEqual(n_params, exp_params, f"Param count mismatch for {fname}: {n_params} != {exp_params}")

    def test_meta_alignment_and_full_backward_on_clean_and_noisy_batches(self) -> None:
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        cfg = _cfg_g741_a(
            "flash_lgatr_32",
            gen75_lgatr_mv_rmsnorm=True,
            gen75_clean_taumu_unbiased_proc5=True,
            gen75_cmos_gate_irls_ndive=True,
        )
        torch.manual_seed(7542)
        model = PinpointGen6UnifiedNet(cfg).to(dev)
        trainer = Phase1WSDTrainer(
            model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=(torch.float16 if dev.type == "cuda" else None)
        )

        # Use batch_size=6 >= PrimaryFlooredEMAFAMO.min_valid_count (4) so ALL 4 FAMO task losses are strictly active!
        for mode in ("clean_partial_act", "noisy_partial_act", "noisy_all_act"):
            obs = make_synthetic_gen6_batch(batch_size=6, clusters_per_event=16, seed=7543)
            obs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
            if "partial" in mode:
                act_m = torch.tensor([True, False, True, True, False, True], device=dev)
            else:
                act_m = torch.tensor([True, True, True, True, True, True], device=dev)
            obs["has_si_obs"] = act_m
            obs["has_vtx_si_obs"] = act_m
            meta = _make_full_train_meta(obs, seed=7543)
            orig_raw_sp = obs["raw_subpix_rcq"].clone()
            n_orig_cl = int(obs["cl_plane"].shape[0])
            if "noisy" in mode:
                obs, meta = inject_pixdark_and_hot_columns_with_meta(
                    obs, meta, n_dark_per_event=50, n_hot_columns=2, random_hot_cols=True, rng_seed=7544
                )
                # Verify per-cluster truth expanded in exact lockstep, uint8 pix_origin filled with 255, & raw_subpix_rcq untouched
                self.assertEqual(int(meta["pix_dom_tid"].shape[0]), int(obs["cl_plane"].shape[0]))
                self.assertEqual(int(meta["pix_origin"].shape[0]), int(obs["cl_plane"].shape[0]))
                self.assertEqual(meta["pix_origin"].dtype, torch.uint8)
                self.assertEqual(int((meta["pix_origin"] == 255).sum().item()), int(obs["cl_plane"].shape[0]) - n_orig_cl)
                self.assertTrue(torch.equal(obs["raw_subpix_rcq"], orig_raw_sp))

            out = model(obs)
            self.assertEqual(int(out["active_si_cl_mask"].shape[0]), int(obs["cl_plane"].shape[0]))
            n_kept = int(out["active_si_cl_idx"].shape[0])
            self.assertEqual(int(out["w_phys_logits"].shape[0]), n_kept)
            self.assertEqual(int(out["trk_mask_logits"].shape[0]), n_kept)
            self.assertEqual(int(out["cl_origin_logits"].shape[0]), n_kept)
            self.assertEqual(int(out["cl_trk_emb"].shape[0]), n_kept)
            self.assertEqual(int(out["active_si_cl_ptr"][-1].item()), n_kept)
            if "noisy" in mode:
                # Dark + hot cols must have been strictly rejected so kept < total
                self.assertLess(n_kept, int(obs["cl_plane"].shape[0]))

            step_out = trainer.train_step(obs, meta, amp_dtype=(torch.float16 if dev.type == "cuda" else None))
            loss_val = float(step_out["total_loss"].item())
            self.assertTrue(math.isfinite(loss_val), f"Non-finite loss in {mode}")
            self.assertGreater(loss_val, 0.05, f"Vacuous near-zero loss in {mode}: {loss_val}")
            self.assertEqual(trainer.nonfinite_grad_skips, 0, f"Grad skip in {mode}")

            # Verify learnable NDIVE-v3 sv_log_sigma_perp received finite NON-ZERO gradient!
            sv_p = model.si_encoder.billoir_ndive.sv_log_sigma_perp
            self.assertIsNotNone(sv_p.grad)
            self.assertTrue(torch.isfinite(sv_p.grad).all().item())
            self.assertGreater(abs(float(sv_p.grad.item())), 0.0, f"Zero grad on sv_log_sigma_perp in {mode}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for torch.compile(dynamic=True) test")
    def test_torch_compile_dynamic_true_all_rungs_gpu(self) -> None:
        dev = torch.device("cuda")
        # 1. Zero-graph-break `fullgraph=True, dynamic=True` trace across BOTH backbones + all Gen7.5 submodules
        for fmode in ("flash_lgatr_32", "static_mipart_32"):
            cfg = _cfg_g741_a(
                fmode,
                enable_torch_compile=True,
                gen75_lgatr_mv_rmsnorm=(fmode == "flash_lgatr_32"),
                gen75_clean_taumu_unbiased_proc5=True,
                gen75_cmos_gate_irls_ndive=True,
            )
            torch.manual_seed(7550)
            model = PinpointGen6UnifiedNet(cfg).to(dev).train()
            for sub_name in ("cal_encoder", "spec_encoder", "fusion", "topodecay", "heads"):
                sub = getattr(model, sub_name, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)
            for si_attr in ("ptv3", "trk_mask_head", "billoir_ndive", "vtx_xattn"):
                sub = getattr(model.si_encoder, si_attr, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)
            model.si_exit_encoder._ipt_core.compile(backend="eager", fullgraph=True, dynamic=True)

            obs = make_synthetic_gen6_batch(batch_size=6, clusters_per_event=16, seed=7551)
            obs = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
            meta = _make_full_train_meta(obs, seed=7551)
            obs, meta = inject_pixdark_and_hot_columns_with_meta(
                obs, meta, n_dark_per_event=30, n_hot_columns=2, random_hot_cols=True, rng_seed=7552
            )
            trainer = Phase1WSDTrainer(model, cfg, total_steps=4, enable_late_sam=False, amp_dtype=torch.float16)
            step_out = trainer.train_step(obs, meta, amp_dtype=torch.float16)
            loss_val = float(step_out["total_loss"].item())
            self.assertTrue(math.isfinite(loss_val))
            self.assertGreater(loss_val, 0.05, f"Vacuous near-zero compiled loss on {fmode}: {loss_val}")
            self.assertEqual(trainer.nonfinite_grad_skips, 0)
            torch._dynamo.reset()

        # 2. Real Triton TorchInductor `mode="default", dynamic=True` codegen on Tesla T4 for ALL modified Gen7.5 modules!
        if importlib.util.find_spec("triton") is None:
            return
        torch.manual_seed(7560)
        lgatr = Gen7FlashLGATr(d_fuse=128, c_mv=8, n_layers=2, n_heads=4, mv_rmsnorm=True).to(dev).train()
        lgatr.compile(mode="default", dynamic=True)
        for bsz in (2, 3):
            pf = torch.randn((bsz, 16, 128), device=dev)
            e0 = torch.full((bsz, 16, 1), 1500.0, device=dev)
            p4 = torch.cat([e0, torch.zeros_like(e0), torch.zeros_like(e0), e0], dim=-1)
            xyz = torch.randn((bsz, 16, 3), device=dev) * 500.0
            vpv = torch.zeros((bsz, 3), device=dev)
            p18 = torch.randn((bsz, 16, 16, 18), device=dev)
            pm = torch.ones((bsz, 16), dtype=torch.bool, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                y_lg = lgatr(pf, p4, xyz, vpv, p18, pm)
                loss_lg = y_lg.float().pow(2).mean()
            self.assertTrue(torch.isfinite(loss_lg).item())
            loss_lg.backward()

        ndive = Gen7BilloirNDIVE(d_si=64, min_scale_mm=0.0025, irls_axis_sv=True).to(dev).train()
        ndive.compile(mode="default", dynamic=True)
        z1_v, z2_v = float(_PIXEL_Z_15_NP[1]), float(_PIXEL_Z_15_NP[2])
        for bsz in (2, 3):
            tf = torch.randn((bsz, 8, 64), device=dev)
            st = torch.zeros((bsz, 8, 5), device=dev)
            st[..., 2] = z1_v
            st[..., 3:5] = torch.randn((bsz, 8, 2), device=dev) * 0.05
            z2_t = torch.full((bsz, 8), z2_v, device=dev)
            cov = torch.eye(2, device=dev).view(1, 1, 2, 2).expand(bsz, 8, 2, 2).clone() * 1e-4
            tm = torch.ones((bsz, 8), dtype=torch.bool, device=dev)
            va = torch.tensor([[0.0, 0.0, z1_v - 12.0]], device=dev).expand(bsz, 3).clone()
            ax = torch.tensor([[0.0, 0.0, z1_v - 12.0, 0.01, -0.01, 1.0]], device=dev).expand(bsz, 6).clone()
            out_nd = ndive(tf, st, z2_t, cov, cov, tm, va, cal_coarse_axis=ax)
            loss_nd = out_nd["vtx_xyz_mm"].pow(2).mean() + out_nd["sv_slots_mm"].pow(2).mean()
            self.assertTrue(torch.isfinite(loss_nd).item())
            loss_nd.backward()
        self.assertIsNotNone(ndive.sv_log_sigma_perp.grad)
        self.assertTrue(torch.isfinite(ndive.sv_log_sigma_perp.grad).all().item())
        torch._dynamo.reset()


class TestGen75V4aHardeningAndSpeedups(unittest.TestCase):
    """Gen7.5 v4a unit tests per Blueprint #1668 §3 (Track A + Track B S1/S3 + Track C P2 + Track D)."""

    def test_v4_ev_raw_ptr_ndim_and_int64_wraparound_fallback(self) -> None:
        cfg = _cfg_g741_a("flash_lgatr_32", gen75_lgatr_mv_rmsnorm=True, gen75_cmos_gate_irls_ndive=True)
        torch.manual_seed(7580)
        model = PinpointGen6UnifiedNet(cfg).eval()
        dev = torch.device("cpu")
        bsz = 4
        obs = make_synthetic_gen6_batch(batch_size=bsz, clusters_per_event=6, seed=7581)
        has_si = torch.tensor([True, False, True, False], dtype=torch.bool)
        obs["has_si_obs"] = has_si
        obs["has_vtx_si_obs"] = has_si
        n_cl = int(obs["cl_plane"].shape[0])
        cp = obs["batch_cl_ptr"].long()
        obs["cl_morph_feat"][:, 5] = 1.25
        obs["cl_morph_feat"][:, 7] = float((3 & 0x1F) | (1 << 5))
        n_sp_tot = 3 * n_cl
        raw_sp = torch.arange(n_sp_tot * 3, dtype=torch.float32).reshape(n_sp_tot, 3)
        ev_sp_valid = cp * 3
        obs["raw_subpix_rcq"] = raw_sp
        obs["ev_raw_ptr"] = ev_sp_valid
        v_anc = torch.zeros((bsz, 3), dtype=torch.float32)

        expected_sp = torch.cat([raw_sp[ev_sp_valid[0]:ev_sp_valid[1]], raw_sp[ev_sp_valid[2]:ev_sp_valid[3]]], dim=0)

        bad_cases: dict[str, torch.Tensor] = {
            "ndim0": torch.tensor(0, dtype=torch.int64),
            "shape_b1_1": ev_sp_valid.unsqueeze(-1),
            "shape_b1_2": torch.stack([ev_sp_valid, ev_sp_valid], dim=-1),
            "int64_wraparound": torch.tensor([0, (1 << 63) - 10, -20, -10, n_sp_tot], dtype=torch.int64),
            "uint8_neg_diff": torch.tensor([0, 30, 10, 40, n_sp_tot], dtype=torch.uint8),
            "uint16_neg_diff": torch.tensor([0, 30, 10, 40, n_sp_tot], dtype=torch.uint16),
            "uint32_neg_diff": torch.tensor([0, 30, 10, 40, n_sp_tot], dtype=torch.uint32),
        }
        for name, bad_ptr in bad_cases.items():
            obs_bad = dict(obs)
            obs_bad["ev_raw_ptr"] = bad_ptr
            si_b, _, _, _, _ = model._compact_active_si_subbatch(obs_bad, has_si, v_anc, bsz, dev, allow_precompact=False)
            self.assertIsNotNone(si_b, msg=f"Unexpected None for {name}")
            self.assertNotIn("ev_raw_ptr", si_b, msg=f"Bad ev_raw_ptr was not popped for {name}")
            self.assertTrue(torch.equal(si_b["raw_subpix_rcq"], expected_sp), msg=f"Subpix mismatch for {name}")

    def test_v4_wsd_step0_warmup_and_resume_consistency(self) -> None:
        from tests.test_gen6_trainers import _write_micro_yaml, _write_tiny_r3_shard

        cfg = _cfg_g741_a("static_mipart_32")
        torch.manual_seed(7582)
        model = PinpointGen6UnifiedNet(cfg)
        # Verify step 0 executes at max(1e-3, 1/warmup_steps) * base_lr (1e-3 * base_lr when warmup_steps >= 1000, NEVER 1.0 * base_lr!)
        trainer_long = Phase1WSDTrainer(
            model,
            cfg,
            total_steps=2000,
            enable_late_sam=False,
            warmup_frac=0.50,
            stable_frac=0.40,
            amp_dtype=None,
        )
        base_lr_long = float(trainer_long.scheduler.base_lrs[0])
        self.assertEqual(trainer_long.scheduler.last_step, 0)
        self.assertAlmostEqual(float(trainer_long.optimizer.param_groups[0]["lr"]), 1e-3 * base_lr_long, places=9)

        trainer = Phase1WSDTrainer(
            model,
            cfg,
            total_steps=20,
            enable_late_sam=False,
            warmup_frac=0.25,
            stable_frac=0.50,
            amp_dtype=None,
        )
        base_lr0 = float(trainer.scheduler.base_lrs[0])
        self.assertEqual(trainer.scheduler.last_step, 0)
        self.assertAlmostEqual(
            float(trainer.optimizer.param_groups[0]["lr"]),
            trainer.scheduler.lr_multiplier(0) * base_lr0,
            places=9,
        )
        self.assertLess(float(trainer.optimizer.param_groups[0]["lr"]), 0.5 * base_lr0)

        obs = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=8, seed=7583)
        meta = _make_full_train_meta(obs, seed=7583)
        for s in range(6):
            exp_lr = trainer.scheduler.lr_multiplier(s) * base_lr0
            self.assertAlmostEqual(float(trainer.optimizer.param_groups[0]["lr"]), exp_lr, places=9)
            trainer.train_step(obs, meta, amp_dtype=None)
            self.assertEqual(trainer.step_count, s + 1)
            self.assertEqual(trainer.scheduler.last_step, s + 1)

        # Resume consistency: same-schedule, branched, and v3-style stale LR in optimizer_state_dict
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory(prefix="gen75_v4_wsd_") as td:
            td_p = Path(td)
            shard_dir = _write_tiny_r3_shard(td_p / "r00", n_events=8, is_pure_ssl=False, seed=7584)
            cfg_p = _write_micro_yaml(td_p / "micro.yaml", ema_last_epochs=2)
            out_dir = td_p / "out"
            _p1_mod.main(
                [
                    "--config", str(cfg_p),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--out-dir", str(out_dir),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "1",
                    "--log-every", "100",
                    "--seed", "42",
                ]
            )
            latest_p = out_dir / "latest.pt"
            ckpt = torch.load(latest_p, map_location="cpu", weights_only=False)
            # Rewind checkpoint to end of epoch 0 (step=2) and inject v3-style stale mult(step-1) LR!
            ckpt["epoch"] = 0
            ckpt["step"] = 2
            ckpt["scheduler_state_dict"]["last_step"] = 2
            for pg in ckpt["optimizer_state_dict"]["param_groups"]:
                pg["lr"] = 1e-7
            v3_ckpt_p = td_p / "v3_style_latest.pt"
            torch.save(ckpt, v3_ckpt_p)

            # (a) Same-schedule resume (1+1 -> total_steps=4, resumed_step=2) & (b) branched (1+2 -> total_steps=6, resumed_step=2)
            for ep_cd, exp_tot in ((1, 4), (2, 6)):
                seen_lrs: list[float] = []
                seen_exp: list[float] = []
                orig_step = _p1_mod.Phase1WSDTrainer.train_step

                def _rec_step(self_t: _p1_mod.Phase1WSDTrainer, *a: object, **kw: object) -> dict[str, torch.Tensor]:
                    seen_lrs.append(float(self_t.optimizer.param_groups[0]["lr"]))
                    seen_exp.append(
                        self_t.scheduler.lr_multiplier(self_t.step_count) * float(self_t.scheduler.base_lrs[0])
                    )
                    return orig_step(self_t, *a, **kw)  # type: ignore[arg-type]

                with mock.patch.object(_p1_mod.Phase1WSDTrainer, "train_step", autospec=True, side_effect=_rec_step):
                    res = _p1_mod.main(
                        [
                            "--config", str(cfg_p),
                            "--smoke-test-only",
                            "--train-shards", str(shard_dir),
                            "--out-dir", str(td_p / f"out_cd{ep_cd}"),
                            "--resume", str(v3_ckpt_p),
                            "--device", dev_str,
                            "--batch-size", "4",
                            "--num-workers", "0",
                            "--epochs-stable", "1",
                            "--epochs-cooldown", str(ep_cd),
                            "--log-every", "100",
                            "--seed", "42",
                        ]
                    )
                self.assertEqual(res["steps_executed"], exp_tot)
                self.assertGreaterEqual(len(seen_lrs), 2)
                for got_lr, want_lr in zip(seen_lrs, seen_exp):
                    self.assertAlmostEqual(got_lr, want_lr, places=9)

    def test_v4_ema_skip_gate_nonfinite_and_resume_reset_and_summary(self) -> None:
        from tests.test_gen6_trainers import _write_micro_yaml, _write_tiny_r3_shard

        # (a) Non-finite total_norm sets last_step_skipped=True; mocked GradScaler scale drop (1024->512) sets last_step_skipped=True
        cfg = _cfg_g741_a("static_mipart_32")
        torch.manual_seed(7585)
        model = PinpointGen6UnifiedNet(cfg)
        trainer = Phase1WSDTrainer(model, cfg, total_steps=10, enable_late_sam=False, amp_dtype=None)
        obs = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=8, seed=7586)
        meta = _make_full_train_meta(obs, seed=7586)

        with mock.patch.object(torch.nn.utils, "clip_grad_norm_", return_value=torch.tensor(float("nan"))):
            trainer.train_step(obs, meta, amp_dtype=None)
        self.assertTrue(trainer.last_step_skipped)
        self.assertEqual(trainer.nonfinite_grad_skips, 1)

        # Mock GradScaler scale drop 1024 -> 512 on scaler.update() (exercises real CUDA use_scaler branch when GPU available)
        if torch.cuda.is_available():
            dev_cu = torch.device("cuda")
            model_cu = PinpointGen6UnifiedNet(cfg).to(dev_cu)
            trainer_cu = Phase1WSDTrainer(model_cu, cfg, total_steps=10, enable_late_sam=False, amp_dtype=torch.float16)
            obs_cu = {k: (v.to(dev_cu) if isinstance(v, torch.Tensor) else v) for k, v in obs.items()}
            meta_cu = {k: (v.to(dev_cu) if isinstance(v, torch.Tensor) else v) for k, v in meta.items()}

            class _DropScaler:
                def __init__(self) -> None:
                    self._s = 1024.0

                def is_enabled(self) -> bool:
                    return True

                def scale(self, loss: torch.Tensor) -> torch.Tensor:
                    return loss

                def unscale_(self, opt: object) -> None:
                    return None

                def get_scale(self) -> float:
                    return self._s

                def step(self, opt: object) -> None:
                    return None

                def update(self, new_scale: float | None = None) -> None:
                    self._s = float(new_scale) if new_scale is not None else 512.0

            trainer_cu.scaler = _DropScaler()  # type: ignore[assignment]
            trainer_cu.train_step(obs_cu, meta_cu, amp_dtype=torch.float16)
            self.assertTrue(trainer_cu.last_step_skipped)

        # (b) & (c) End-to-end EMA skip gate, resume stale-EMA reset (start_epoch<=ema_start_epoch) vs mid-EMA restore, & summary epochs
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"
        with tempfile.TemporaryDirectory(prefix="gen75_v4_ema_") as td:
            td_p = Path(td)
            shard_dir = _write_tiny_r3_shard(td_p / "r00", n_events=8, is_pure_ssl=False, seed=7587)
            cfg_p = _write_micro_yaml(td_p / "micro.yaml", ema_last_epochs=2)
            out1 = td_p / "out1"

            # Skip 1st step via non-finite clip_grad_norm_, allow 2nd step -> ema_updates MUST be 1 (not 2!)
            call_n = [0]
            orig_clip = torch.nn.utils.clip_grad_norm_

            def _skip_first_clip(params: object, max_norm: float) -> torch.Tensor:
                call_n[0] += 1
                if call_n[0] == 1:
                    return torch.tensor(float("inf"))
                return orig_clip(params, max_norm)  # type: ignore[arg-type]

            with mock.patch.object(torch.nn.utils, "clip_grad_norm_", side_effect=_skip_first_clip):
                res1 = _p1_mod.main(
                    [
                        "--config", str(cfg_p),
                        "--smoke-test-only",
                        "--train-shards", str(shard_dir),
                        "--out-dir", str(out1),
                        "--device", dev_str,
                        "--batch-size", "4",
                        "--num-workers", "0",
                        "--epochs-stable", "1",
                        "--epochs-cooldown", "0",
                        "--log-every", "100",
                        "--seed", "42",
                    ]
                )
            self.assertEqual(res1["ema_updates"], 1)
            summ1 = json.loads((out1 / "stage1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ1["epochs_stable"], 1)
            self.assertEqual(summ1["epochs_cooldown"], 0)

            # Resume 1+0 -> 1+2 (start_epoch=1 <= ema_start_epoch=1): resets ep=0 EMA -> 4 new updates
            out2 = td_p / "out2"
            res2 = _p1_mod.main(
                [
                    "--config", str(cfg_p),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--out-dir", str(out2),
                    "--resume", str(out1 / "latest.pt"),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "2",
                    "--log-every", "100",
                    "--seed", "42",
                ]
            )
            self.assertEqual(res2["ema_updates"], 4)
            summ2 = json.loads((out2 / "stage1_summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summ2["epochs_stable"], 1)
            self.assertEqual(summ2["epochs_cooldown"], 2)

            # Mid-EMA resume: rewind out2/latest.pt to epoch=1 (start_epoch=2 > ema_start_epoch=1) with ema_updates=2 -> restores 2 + 2 new = 4
            ckpt_mid = torch.load(out2 / "latest.pt", map_location="cpu", weights_only=False)
            ckpt_mid["epoch"] = 1
            ckpt_mid["step"] = 4
            ckpt_mid["ema_updates"] = 2
            mid_p = td_p / "mid_ema.pt"
            torch.save(ckpt_mid, mid_p)
            out3 = td_p / "out3"
            res3 = _p1_mod.main(
                [
                    "--config", str(cfg_p),
                    "--smoke-test-only",
                    "--train-shards", str(shard_dir),
                    "--out-dir", str(out3),
                    "--resume", str(mid_p),
                    "--device", dev_str,
                    "--batch-size", "4",
                    "--num-workers", "0",
                    "--epochs-stable", "1",
                    "--epochs-cooldown", "2",
                    "--log-every", "100",
                    "--seed", "42",
                ]
            )
            self.assertEqual(res3["start_epoch"], 2)
            self.assertEqual(res3["ema_updates"], 4)  # 2 restored + 2 new

    def test_v4_checkpoint_tmpdir_staging_and_retry(self) -> None:
        cfg = _cfg_g741_a("static_mipart_32")
        torch.manual_seed(7588)
        model = PinpointGen6UnifiedNet(cfg)
        trainer = Phase1WSDTrainer(model, cfg, total_steps=4, enable_late_sam=False, amp_dtype=None)

        with tempfile.TemporaryDirectory(prefix="gen75_v4_ckpt_") as td:
            td_p = Path(td)
            stage_d = td_p / "stage_tmp"
            out_d = td_p / "eos_out"
            stage_d.mkdir()
            out_d.mkdir()
            ckpt_p = out_d / "latest.pt"

            real_stat = os.stat
            real_copyfile = shutil.copyfile

            class _FakeStat:
                def __init__(self, real_st: os.stat_result, dev_override: int) -> None:
                    self._r = real_st
                    self.st_dev = dev_override

                def __getattr__(self, name: str) -> object:
                    return getattr(self._r, name)

            def _sim_stat(p: object, *a: object, **kw: object) -> object:
                st = real_stat(p, *a, **kw)  # type: ignore[arg-type]
                ps = os.fspath(p)  # type: ignore[arg-type]
                if ps == str(stage_d):
                    return _FakeStat(st, 1001)
                if ps == str(out_d):
                    return _FakeStat(st, 2002)
                return st

            attempts = [0]

            def _flaky_copy(src: Path, dst: Path) -> Path:
                attempts[0] += 1
                if attempts[0] == 1:
                    raise OSError("Simulated transient EOS I/O error")
                if attempts[0] == 2:
                    # Short write (16 bytes)
                    Path(dst).write_bytes(b"short_write_data")
                    return dst
                return real_copyfile(src, dst)

            with (
                mock.patch.dict(os.environ, {"TMPDIR": str(stage_d)}),
                mock.patch.object(os, "stat", side_effect=_sim_stat),
                mock.patch.object(shutil, "copyfile", side_effect=_flaky_copy),
                mock.patch.object(_p1_mod.time, "sleep", return_value=None),
            ):
                _p1_mod._save_phase1_checkpoint(
                    ckpt_p,
                    step=1,
                    cfg=cfg,
                    model=model,
                    trainer=trainer,
                    last_metrics={"total_loss": 1.0},
                    stage="latest",
                    epoch=0,
                )

            self.assertEqual(attempts[0], 3)
            self.assertTrue(ckpt_p.is_file())
            loaded = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            self.assertEqual(loaded["step"], 1)
            self.assertEqual(list(stage_d.glob("*.tmp")), [])
            self.assertEqual(list(out_d.glob("*.tmp")), [])

            # 3rd consecutive failure raises OSError, cleans up all .tmp, and preserves existing latest.pt!
            orig_bytes = ckpt_p.read_bytes()
            with (
                mock.patch.dict(os.environ, {"TMPDIR": str(stage_d)}),
                mock.patch.object(os, "stat", side_effect=_sim_stat),
                mock.patch.object(shutil, "copyfile", side_effect=OSError("Persistent EOS failure")),
                mock.patch.object(_p1_mod.time, "sleep", return_value=None),
            ):
                with self.assertRaises(OSError):
                    _p1_mod._save_phase1_checkpoint(
                        ckpt_p,
                        step=2,
                        cfg=cfg,
                        model=model,
                        trainer=trainer,
                        last_metrics={"total_loss": 0.9},
                        stage="latest",
                        epoch=1,
                    )
            self.assertEqual(ckpt_p.read_bytes(), orig_bytes)
            self.assertEqual(list(stage_d.glob("*.tmp")), [])
            self.assertEqual(list(out_d.glob("*.tmp")), [])

    def test_v4_hungarian_loss_bit_exact_vs_reference_and_cpu_device(self) -> None:
        from scipy.optimize import linear_sum_assignment as _ref_lsa

        def _v3_ref_hungarian(
            trk_mask_logits: torch.Tensor,
            trk_exist_logits: torch.Tensor,
            cl_plane_act: torch.Tensor,
            cl_ptr_act: torch.Tensor,
            pix_dom_tid_act: torch.Tensor,
            active_ev_idx: torch.Tensor,
            *,
            max_true_tracks: int = 32,
            exist_pos_weight: float = 1.0,
            trk_origin_logits: torch.Tensor | None = None,
            trk_is_mu_logit: torch.Tensor | None = None,
            pix_origin_act: torch.Tensor | None = None,
            pix_dom_pdg_act: torch.Tensor | None = None,
            pix_parent_tid_act: torch.Tensor | None = None,
            filter_vtx_trk: bool = False,
        ) -> torch.Tensor:
            dev = trk_mask_logits.device
            n_cl, m_trk = int(trk_mask_logits.shape[0]), int(trk_mask_logits.shape[1])
            n_act = int(cl_ptr_act.shape[0]) - 1
            bsz = int(trk_exist_logits.shape[0])
            use_gn2_ori = (
                trk_origin_logits is not None
                and pix_origin_act is not None
                and int(pix_origin_act.shape[0]) == n_cl
                and int(trk_origin_logits.shape[0]) == bsz
                and int(trk_origin_logits.shape[1]) == m_trk
            )
            use_gn2_mu = (
                use_gn2_ori
                and trk_is_mu_logit is not None
                and pix_dom_pdg_act is not None
                and int(pix_dom_pdg_act.shape[0]) == n_cl
                and int(trk_is_mu_logit.shape[0]) == bsz
                and int(trk_is_mu_logit.shape[1]) == m_trk
            )
            if (
                n_act <= 0
                or n_cl == 0
                or m_trk <= 0
                or int(pix_dom_tid_act.shape[0]) != n_cl
                or int(cl_plane_act.shape[0]) != n_cl
                or int(active_ev_idx.shape[0]) != n_act
            ):
                z = 0.0 * (trk_mask_logits.float().sum() + trk_exist_logits.float().sum())
                if trk_origin_logits is not None:
                    z = z + 0.0 * trk_origin_logits.float().sum()
                if trk_is_mu_logit is not None:
                    z = z + 0.0 * trk_is_mu_logit.float().sum()
                return z
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                tid_eff_t = pix_dom_tid_act
                if (
                    filter_vtx_trk
                    and pix_parent_tid_act is not None
                    and pix_origin_act is not None
                    and pix_dom_pdg_act is not None
                    and int(pix_parent_tid_act.shape[0]) == n_cl
                    and int(pix_origin_act.shape[0]) == n_cl
                    and int(pix_dom_pdg_act.shape[0]) == n_cl
                ):
                    is_vtx_cl = compute_is_vtx_trk_mask(
                        pix_dom_tid_act.to(dev),
                        pix_parent_tid_act.to(dev),
                        pix_origin_act.to(dev),
                        pix_dom_pdg_act.to(dev),
                    )
                    tid_eff_t = torch.where(is_vtx_cl, pix_dom_tid_act.to(dev), torch.zeros_like(pix_dom_tid_act.to(dev)))
                ptr_cpu = cl_ptr_act.detach().to(torch.int64).cpu().numpy()
                tid_cpu = tid_eff_t.detach().to(torch.int64).cpu().numpy()
                pl_cpu = cl_plane_act.detach().to(torch.int64).cpu().numpy()
                act_ev_cpu = active_ev_idx.detach().to(torch.int64).cpu().numpy()
                ori_cpu = pix_origin_act.detach().to(torch.int64).cpu().numpy() if use_gn2_ori and pix_origin_act is not None else None
                pdg_cpu = pix_dom_pdg_act.detach().to(torch.int64).cpu().numpy() if use_gn2_mu and pix_dom_pdg_act is not None else None
                ev_valid_flags = np.zeros(n_act, dtype=bool)
                ev_k_true = np.zeros(n_act, dtype=np.int64)
                ev_n_cl = np.ones(n_act, dtype=np.float32)
                cl_k_col = np.full(n_cl, -1, dtype=np.int64)
                cl_ev_np = np.zeros(n_cl, dtype=np.int64)
                k_cap = max(1, int(max_true_tracks))
                trk_ori_by_ek: list[list[int]] = [[] for _ in range(n_act)] if use_gn2_ori else []
                trk_mu_by_ek: list[list[float]] = [[] for _ in range(n_act)] if use_gn2_mu else []
                k_max = 0
                for e in range(n_act):
                    c0 = max(0, min(int(ptr_cpu[e]), n_cl))
                    c1 = max(c0, min(int(ptr_cpu[e + 1]), n_cl))
                    if c1 > c0:
                        cl_ev_np[c0:c1] = e
                    if c1 - c0 < 2:
                        continue
                    tid_e = tid_cpu[c0:c1]
                    pl_e = pl_cpu[c0:c1]
                    in_vtx = (tid_e > 0) & (pl_e >= 0) & (pl_e <= 11)
                    if not np.any(in_vtx):
                        continue
                    t_v = tid_e[in_vtx]
                    p_v = pl_e[in_vtx]
                    uniq_t, inv_t, cnt_t = np.unique(t_v, return_inverse=True, return_counts=True)
                    cand_tids: list[tuple[int, int]] = []
                    for idx_u in range(int(uniq_t.shape[0])):
                        cnt_u = int(cnt_t[idx_u])
                        if cnt_u < 2:
                            continue
                        if int(np.unique(p_v[inv_t == idx_u]).size) >= 2:
                            cand_tids.append((cnt_u, int(uniq_t[idx_u])))
                    if not cand_tids:
                        continue
                    cand_tids.sort(reverse=True)
                    sel = [ut for _, ut in cand_tids[:k_cap]]
                    ke = len(sel)
                    ev_valid_flags[e] = True
                    ev_k_true[e] = ke
                    ev_n_cl[e] = float(c1 - c0)
                    if ke > k_max:
                        k_max = ke
                    slice_k = cl_k_col[c0:c1]
                    ori_e = ori_cpu[c0:c1] if ori_cpu is not None else None
                    pdg_e = pdg_cpu[c0:c1] if pdg_cpu is not None else None
                    for k_i, ut in enumerate(sel):
                        m_ut = tid_e == ut
                        slice_k[m_ut] = k_i
                        if ori_e is not None:
                            o_ut = ori_e[m_ut]
                            o_ok = o_ut[(o_ut >= 0) & (o_ut < 5)]
                            maj_o = int(np.bincount(o_ok, minlength=5).argmax()) if o_ok.size > 0 else -1
                            trk_ori_by_ek[e].append(maj_o)
                            if pdg_e is not None:
                                p_ut = pdg_e[m_ut]
                                is_pmu = 1.0 if (maj_o == 0 and np.mean((p_ut == 13) | (p_ut == -13)) >= 0.5) else 0.0
                                trk_mu_by_ek[e].append(is_pmu)
                if k_max == 0:
                    z = 0.0 * (trk_mask_logits.float().sum() + trk_exist_logits.float().sum())
                    if trk_origin_logits is not None:
                        z = z + 0.0 * trk_origin_logits.float().sum()
                    if trk_is_mu_logit is not None:
                        z = z + 0.0 * trk_is_mu_logit.float().sum()
                    return z
                cl_k_t = torch.from_numpy(cl_k_col).to(device=dev, dtype=torch.int64)
                cl_ev_t = torch.from_numpy(cl_ev_np).to(device=dev, dtype=torch.int64)
                ev_ncl_t = torch.from_numpy(ev_n_cl).to(device=dev, dtype=torch.float32).clamp_min(1.0)
                has_k = cl_k_t >= 0
                logits_f = trk_mask_logits.float()
                probs_f = torch.sigmoid(logits_f)
                with torch.no_grad():
                    p_det = probs_f.clamp(1e-5, 1.0 - 1e-5)
                    log_p = torch.log(p_det)
                    log_1mp = torch.log(1.0 - p_det)
                    diff_log = log_p - log_1mp
                    sum_log1mp = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
                    sum_p = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
                    sum_log1mp.index_add_(0, cl_ev_t, log_1mp)
                    sum_p.index_add_(0, cl_ev_t, p_det)
                    ek_sink = n_act * k_max
                    ek_bin = torch.where(has_k, cl_ev_t * k_max + cl_k_t.clamp_min(0), torch.full_like(cl_ev_t, ek_sink))
                    sum_diff_ek = torch.zeros((ek_sink + 1, m_trk), dtype=torch.float32, device=dev)
                    inter_ek = torch.zeros((ek_sink + 1, m_trk), dtype=torch.float32, device=dev)
                    cnt_ek = torch.zeros((ek_sink + 1,), dtype=torch.float32, device=dev)
                    sum_diff_ek.index_add_(0, ek_bin, diff_log)
                    inter_ek.index_add_(0, ek_bin, p_det)
                    cnt_ek.index_add_(0, ek_bin, has_k.float())
                    sum_diff = sum_diff_ek[:-1].view(n_act, k_max, m_trk).transpose(1, 2)
                    inter = inter_ek[:-1].view(n_act, k_max, m_trk).transpose(1, 2)
                    m_sum = cnt_ek[:-1].view(n_act, 1, k_max)
                    bce_cost = -(sum_log1mp.unsqueeze(-1) + sum_diff) / ev_ncl_t.view(n_act, 1, 1)
                    denom = sum_p.unsqueeze(-1) + m_sum + 1.0
                    dice_cost = 1.0 - (2.0 * inter + 1.0) / denom
                    cost_all_cpu = (bce_cost + dice_cost).cpu().numpy()
                row_mat = np.zeros((n_act, k_max), dtype=np.int64)
                col_mat = np.zeros((n_act, k_max), dtype=np.int64)
                pair_valid = np.zeros((n_act, k_max), dtype=np.float32)
                y_exist_np = np.zeros((n_act, m_trk), dtype=np.float32)
                exist_ev_valid = np.zeros(n_act, dtype=np.float32)
                y_trk_ori_np = np.full((n_act, k_max), -1, dtype=np.int64) if use_gn2_ori else None
                y_trk_mu_np = np.zeros((n_act, k_max), dtype=np.float32) if use_gn2_mu else None
                trk_mu_val_np = np.zeros((n_act, k_max), dtype=np.float32) if use_gn2_mu else None
                for e in range(n_act):
                    if not ev_valid_flags[e]:
                        continue
                    ke = int(ev_k_true[e])
                    cost_e = cost_all_cpu[e, :, :ke]
                    r_ind, c_ind = _ref_lsa(cost_e)
                    km = int(len(r_ind))
                    row_mat[e, :km] = r_ind
                    col_mat[e, :km] = c_ind
                    pair_valid[e, :km] = 1.0
                    ev_b = int(act_ev_cpu[e])
                    if 0 <= ev_b < bsz:
                        y_exist_np[e, r_ind] = 1.0
                        exist_ev_valid[e] = 1.0
                        if y_trk_ori_np is not None:
                            ori_list_e = trk_ori_by_ek[e]
                            for m_i in range(km):
                                ci = int(c_ind[m_i])
                                if ci < len(ori_list_e):
                                    y_trk_ori_np[e, m_i] = ori_list_e[ci]
                                    if y_trk_mu_np is not None and trk_mu_val_np is not None and ori_list_e[ci] >= 0:
                                        y_trk_mu_np[e, m_i] = trk_mu_by_ek[e][ci]
                                        trk_mu_val_np[e, m_i] = 1.0
                row_t = torch.from_numpy(row_mat).to(device=dev, dtype=torch.int64)
                col_t = torch.from_numpy(col_mat).to(device=dev, dtype=torch.int64)
                pv_t = torch.from_numpy(pair_valid).to(device=dev, dtype=torch.float32)
                y_exist_t = torch.from_numpy(y_exist_np).to(device=dev, dtype=torch.float32)
                ev_valid_t = torch.from_numpy(ev_valid_flags.astype(np.float32)).to(device=dev, dtype=torch.float32)
                ex_valid_t = torch.from_numpy(exist_ev_valid).to(device=dev, dtype=torch.float32)
                r_cl = row_t[cl_ev_t]
                c_cl = col_t[cl_ev_t]
                pred_lg = torch.gather(logits_f, 1, r_cl)
                pred_pr = torch.gather(probs_f, 1, r_cl)
                tgt_m = (has_k.unsqueeze(1) & (cl_k_t.unsqueeze(1) == c_cl)).float()
                bce_cl = F.binary_cross_entropy_with_logits(
                    pred_lg, tgt_m, pos_weight=torch.tensor(8.0, device=dev, dtype=torch.float32), reduction="none"
                )
                bce_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
                bce_ev.index_add_(0, cl_ev_t, bce_cl)
                bce_ev = bce_ev / ev_ncl_t.unsqueeze(-1)
                inter_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
                p_sum_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
                t_sum_ev = torch.zeros((n_act, k_max), dtype=torch.float32, device=dev)
                inter_ev.index_add_(0, cl_ev_t, pred_pr * tgt_m)
                p_sum_ev.index_add_(0, cl_ev_t, pred_pr)
                t_sum_ev.index_add_(0, cl_ev_t, tgt_m)
                dice_ev = 1.0 - (2.0 * inter_ev + 1.0) / (p_sum_ev + t_sum_ev + 1.0)
                k_cnt = pv_t.sum(dim=1).clamp_min(1.0)
                l_mask = ((0.25 * ((bce_ev * pv_t).sum(dim=1) / k_cnt) + 0.75 * ((dice_ev * pv_t).sum(dim=1) / k_cnt)) * ev_valid_t).sum() / ev_valid_t.sum().clamp_min(1.0)
                l_gn2_aux = torch.zeros((), dtype=torch.float32, device=dev)
                act_ev_clamped = active_ev_idx.detach().to(device=dev, dtype=torch.int64).clamp(0, bsz - 1)
                ex_lg = trk_exist_logits[act_ev_clamped].float()
                ex_bce_ev = F.binary_cross_entropy_with_logits(
                    ex_lg,
                    y_exist_t,
                    pos_weight=(torch.tensor(float(exist_pos_weight), device=dev) if abs(exist_pos_weight - 1.0) > 1e-6 else None),
                    reduction="none",
                ).mean(dim=1)
                has_ex = ex_valid_t.sum()
                l_exist = torch.where(has_ex > 0.5, (ex_bce_ev * ex_valid_t).sum() / has_ex.clamp_min(1.0), torch.zeros((), device=dev))
                if use_gn2_ori and trk_origin_logits is not None and y_trk_ori_np is not None:
                    y_ori_t = torch.from_numpy(y_trk_ori_np).to(device=dev, dtype=torch.int64)
                    ori_act = trk_origin_logits[act_ev_clamped].float()
                    ori_matched = torch.gather(ori_act, 1, row_t.unsqueeze(-1).expand(-1, -1, 5))
                    ori_m = ((pv_t > 0.5) & (y_ori_t >= 0) & (y_ori_t < 5) & (ex_valid_t.unsqueeze(-1) > 0.5)).float()
                    ce_ori = F.cross_entropy(ori_matched.reshape(-1, 5), y_ori_t.clamp(0, 4).reshape(-1), reduction="none").view(n_act, k_max)
                    l_gn2_aux = l_gn2_aux + 0.30 * torch.where(ori_m.sum() > 0.5, (ce_ori * ori_m).sum() / ori_m.sum().clamp_min(1.0), 0.0 * ori_matched.sum())
                if use_gn2_mu and trk_is_mu_logit is not None and y_trk_mu_np is not None and trk_mu_val_np is not None:
                    y_mu_t = torch.from_numpy(y_trk_mu_np).to(device=dev, dtype=torch.float32)
                    mu_val_t = torch.from_numpy(trk_mu_val_np).to(device=dev, dtype=torch.float32)
                    mu_act = trk_is_mu_logit[act_ev_clamped].float()
                    mu_matched = torch.gather(mu_act, 1, row_t)
                    mu_m = ((pv_t > 0.5) & (mu_val_t > 0.5) & (ex_valid_t.unsqueeze(-1) > 0.5)).float()
                    bce_mu = F.binary_cross_entropy_with_logits(mu_matched, y_mu_t, reduction="none")
                    l_gn2_aux = l_gn2_aux + 0.15 * torch.where(mu_m.sum() > 0.5, (bce_mu * mu_m).sum() / mu_m.sum().clamp_min(1.0), 0.0 * mu_matched.sum())
                return l_mask + 0.5 * l_exist + l_gn2_aux

        # Build rich synthetic batch with m_trk=48, cnt_u ties, planes 0..14, ori/mu ties, int64 min PDG
        bsz, n_act, m_trk = 6, 4, 48
        tid_parts, pl_parts, ori_parts, pdg_parts, ptid_parts = [], [], [], [], []
        counts = []
        # Event 0: 6 tracks including tied cnt_u=3 (tids 10, 20), pl in 12..14 tail, ori tie (0 vs 1), exact 50% mu tie (2/4), int64 min PDG
        t0 = [0, 0, 10, 10, 10, 10, 20, 20, 20, 30, 30, 30, 40, 40, 50, 50, 50, 50]
        p0 = [0, 1,  0,  1,  2, 13,  0,  1,  2,  3,  4, 14,  5,  5,  1,  2,  3,  4]  # tid=40 single plane -> excluded!
        o0 = [255, 255, 0, 0, 1, 1,  0,  0,  0,  2,  2,  2,  0,  0,  0,  0,  0,  0]  # tid=10 ori tie 0 vs 1 -> maj 0
        g0 = [0, 0, 13, -13, 211, -(1 << 63), 13, 211, 211, 211, 211, 211, 13, 13, -13, 13, 211, 211]  # tid=10: 2/4 mu -> 1.0; tid=20: 1/3 -> 0.0
        pt0 = [-1, -1, 0, 0, 0, 0, 0, 0, 0, 10, 10, 10, 0, 0, 0, 0, 0, 0]
        tid_parts.append(t0); pl_parts.append(p0); ori_parts.append(o0); pdg_parts.append(g0); ptid_parts.append(pt0); counts.append(len(t0))
        # Event 1: 35 distinct tracks (> max_true_tracks=32) with varying counts + noise hits
        t1, p1, o1, g1, pt1 = [0] * 12, [0] * 12, [255] * 12, [0] * 12, [-1] * 12
        for k_t in range(1, 36):
            n_h = 2 + (k_t % 4)
            for h_i in range(n_h):
                t1.append(100 + k_t)
                p1.append((h_i * 2) % 12)
                o1.append(k_t % 5)
                g1.append(13 if (k_t % 3 == 0) else 211)
                pt1.append(0)
        tid_parts.append(t1); pl_parts.append(p1); ori_parts.append(o1); pdg_parts.append(g1); ptid_parts.append(pt1); counts.append(len(t1))
        # Event 2: 0 positive tracks (noise only)
        t2, p2, o2, g2, pt2 = [0] * 10, [1] * 10, [255] * 10, [0] * 10, [-1] * 10
        tid_parts.append(t2); pl_parts.append(p2); ori_parts.append(o2); pdg_parts.append(g2); ptid_parts.append(pt2); counts.append(len(t2))
        # Event 3: tracks with invalid ori (-1 / 255) only
        t3 = [7, 7, 7, 8, 8]
        p3 = [0, 2, 4, 1, 3]
        o3 = [255, 255, 255, 1, 1]
        g3 = [13, 13, 13, 211, 211]
        pt3 = [0, 0, 0, 0, 0]
        tid_parts.append(t3); pl_parts.append(p3); ori_parts.append(o3); pdg_parts.append(g3); ptid_parts.append(pt3); counts.append(len(t3))

        ptr_base = torch.tensor([0] + np.cumsum(counts).tolist(), dtype=torch.int64)
        n_cl = int(ptr_base[-1].item())
        tid_base = torch.tensor(sum(tid_parts, []), dtype=torch.int64)
        pl_base = torch.tensor(sum(pl_parts, []), dtype=torch.int64)
        ori_base = torch.tensor(sum(ori_parts, []), dtype=torch.int64)
        pdg_base = torch.tensor(sum(pdg_parts, []), dtype=torch.int64)
        ptid_base = torch.tensor(sum(ptid_parts, []), dtype=torch.int64)
        act_ev_base = torch.tensor([0, 2, 3, 5], dtype=torch.int64)

        devs = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
        for dev in devs:
            for filt in (False, True):
                for case in ("standard", "short_ptr", "zero_pos"):
                    torch.manual_seed(7589)
                    lg_m1 = torch.randn((n_cl, m_trk), device=dev, requires_grad=True)
                    lg_e1 = torch.randn((bsz, m_trk), device=dev, requires_grad=True)
                    lg_o1 = torch.randn((bsz, m_trk, 5), device=dev, requires_grad=True)
                    lg_u1 = torch.randn((bsz, m_trk), device=dev, requires_grad=True)
                    lg_m2 = lg_m1.detach().clone().requires_grad_(True)
                    lg_e2 = lg_e1.detach().clone().requires_grad_(True)
                    lg_o2 = lg_o1.detach().clone().requires_grad_(True)
                    lg_u2 = lg_u1.detach().clone().requires_grad_(True)

                    if case == "short_ptr":
                        ptr_in = torch.tensor([0, counts[0], counts[0] + 10, counts[0] + 20, n_cl - 5], dtype=torch.int64, device=dev)
                    else:
                        ptr_in = ptr_base.to(dev)
                    tid_in = torch.zeros_like(tid_base, device=dev) if case == "zero_pos" else tid_base.to(dev)
                    pl_in = pl_base.to(dev)
                    ori_in = ori_base.to(dev)
                    pdg_in = pdg_base.to(dev)
                    ptid_in = ptid_base.to(dev)
                    act_in = act_ev_base.to(dev)

                    l_v4 = compute_gen7_hungarian_track_slot_loss(
                        lg_m1, lg_e1, pl_in, ptr_in, tid_in, act_in,
                        max_true_tracks=32, exist_pos_weight=2.0,
                        trk_origin_logits=lg_o1, trk_is_mu_logit=lg_u1,
                        pix_origin_act=ori_in, pix_dom_pdg_act=pdg_in, pix_parent_tid_act=ptid_in,
                        filter_vtx_trk=filt,
                    )
                    l_ref = _v3_ref_hungarian(
                        lg_m2, lg_e2, pl_in, ptr_in, tid_in, act_in,
                        max_true_tracks=32, exist_pos_weight=2.0,
                        trk_origin_logits=lg_o2, trk_is_mu_logit=lg_u2,
                        pix_origin_act=ori_in, pix_dom_pdg_act=pdg_in, pix_parent_tid_act=ptid_in,
                        filter_vtx_trk=filt,
                    )
                    self.assertLessEqual(abs(float(l_v4.item() - l_ref.item())), 1e-6, f"Loss diff on {dev}/{filt}/{case}")
                    l_v4.backward()
                    l_ref.backward()
                    tol_g = 0.0 if dev.type == "cpu" else 1e-6
                    for g1, g2, gname in (
                        (lg_m1.grad, lg_m2.grad, "mask"),
                        (lg_e1.grad, lg_e2.grad, "exist"),
                        (lg_o1.grad, lg_o2.grad, "ori"),
                        (lg_u1.grad, lg_u2.grad, "mu"),
                    ):
                        self.assertIsNotNone(g1)
                        self.assertIsNotNone(g2)
                        self.assertLessEqual(float((g1 - g2).abs().max().item()), tol_g, f"Grad {gname} diff on {dev}/{filt}/{case}")

        # CPU-input zero-.to(dev) spy: passing CPU pix_*/cl_plane_act MUST NOT call .to(target_dev) on them
        spy_dev = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        lg_m_s = torch.randn((n_cl, m_trk), device=spy_dev, requires_grad=True)
        lg_e_s = torch.randn((bsz, m_trk), device=spy_dev, requires_grad=True)
        lg_o_s = torch.randn((bsz, m_trk, 5), device=spy_dev, requires_grad=True)
        lg_u_s = torch.randn((bsz, m_trk), device=spy_dev, requires_grad=True)
        orig_to = torch.Tensor.to
        cpu_ids = {id(tid_base), id(pl_base), id(ori_base), id(pdg_base), id(ptid_base)}
        cuda_h2d_calls: list[int] = []

        def _spy_to(self_t: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
            if id(self_t) in cpu_ids:
                tgt = kwargs.get("device", args[0] if args else None)
                if isinstance(tgt, (torch.device, str)) and str(tgt).startswith("cuda"):
                    cuda_h2d_calls.append(id(self_t))
            return orig_to(self_t, *args, **kwargs)  # type: ignore[arg-type]

        with mock.patch.object(torch.Tensor, "to", new=_spy_to):
            l_cpu_in = compute_gen7_hungarian_track_slot_loss(
                lg_m_s, lg_e_s, pl_base, ptr_base.to(spy_dev), tid_base, act_ev_base.to(spy_dev),
                trk_origin_logits=lg_o_s, trk_is_mu_logit=lg_u_s,
                pix_origin_act=ori_base, pix_dom_pdg_act=pdg_base, pix_parent_tid_act=ptid_base,
                filter_vtx_trk=True,
            )
        self.assertTrue(torch.isfinite(l_cpu_in).item())
        self.assertEqual(cuda_h2d_calls, [], "CPU truth inputs must NOT be copied to CUDA inside Hungarian loss!")

    def test_v4_single_pass_cmos_pregate_parity_and_call_count(self) -> None:
        cfg = _cfg_g741_a("flash_lgatr_32", gen75_lgatr_mv_rmsnorm=True, gen75_cmos_gate_irls_ndive=True)
        torch.manual_seed(7590)
        model = PinpointGen6UnifiedNet(cfg).eval()
        bsz = 4

        orig_keep_fn = _si_g7_mod.compute_cmos_physics_keep_mask
        call_cnt = [0]

        def _counting_keep(*a: object, **kw: object) -> torch.Tensor:
            call_cnt[0] += 1
            return orig_keep_fn(*a, **kw)  # type: ignore[arg-type]

        def _run_counted(batch_in: dict[str, object]) -> dict[str, torch.Tensor]:
            call_cnt[0] = 0
            with (
                mock.patch.object(_si_g7_mod, "compute_cmos_physics_keep_mask", side_effect=_counting_keep),
                mock.patch.object(_ug6_mod, "compute_cmos_physics_keep_mask", side_effect=_counting_keep),
                torch.no_grad(),
            ):
                return model(batch_in)

        # (a) Call count == 1 across n_act in {0, 2, B}, n_cl_kept == 0, n_cl_kept == n_cl_orig, need_module_a_recompute=True, & adjacent hot cols!
        for case_name in ("n_act_0", "n_act_2", "n_act_B", "all_dropped", "all_kept", "mod_a_recompute", "adjacent_hot_cols"):
            obs = make_synthetic_gen6_batch(batch_size=bsz, clusters_per_event=10, seed=7591)
            obs["cl_morph_feat"][:, 5] = 1.25
            obs["cl_morph_feat"][:, 7] = float((2 & 0x1F) | (1 << 5))
            if case_name == "n_act_0":
                m_act = torch.zeros((bsz,), dtype=torch.bool)
                obs["has_si_obs"] = m_act
                obs["has_vtx_si_obs"] = m_act
                obs["has_downstream_si_obs"] = torch.tensor([True, False, True, False])
            elif case_name == "n_act_2":
                m_act = torch.tensor([True, False, True, False])
                obs["has_si_obs"] = m_act
                obs["has_vtx_si_obs"] = m_act
                obs["has_downstream_si_obs"] = torch.tensor([True, True, True, False])
                # Also inject 1-pix dark hits AND attach stale vtx_si_* to confirm popping when n_cl_kept < n_cl_orig
                obs["cl_morph_feat"][0, 5] = float(PIXEL_THR_MIP)
                obs["cl_morph_feat"][0, 7] = float((1 & 0x1F) | (1 << 5))
                for _pk in ("vtx_si_act_idx", "vtx_si_cl_idx", "vtx_si_cl_mask", "vtx_si_cl_ptr", "vtx_si_sp_idx", "vtx_si_ev_raw_ptr"):
                    obs[_pk] = torch.zeros((1,), dtype=torch.int64)
            elif case_name == "n_act_B":
                m_act = torch.ones((bsz,), dtype=torch.bool)
                obs["has_si_obs"] = m_act
                obs["has_vtx_si_obs"] = m_act
                obs["has_downstream_si_obs"] = m_act
            elif case_name == "all_dropped":
                m_act = torch.tensor([True, False, True, False])
                obs["has_si_obs"] = m_act
                obs["has_vtx_si_obs"] = m_act
                obs["cl_morph_feat"][:, 5] = float(PIXEL_THR_MIP)
                obs["cl_morph_feat"][:, 7] = float((1 & 0x1F) | (1 << 5))
            elif case_name == "mod_a_recompute":
                obs.pop("first_real_st", None)
                obs.pop("has_vtx_si_obs", None)
                obs.pop("has_downstream_si_obs", None)
            elif case_name == "adjacent_hot_cols":
                # Event 0 has 8 1-pix hits in col 3000 AND 8 1-pix hits in col 3001 (mutually spare each other in 1 pass!)
                m_act = torch.ones((bsz,), dtype=torch.bool)
                obs["has_si_obs"] = m_act
                obs["has_vtx_si_obs"] = m_act
                obs["cl_peak_col"][:4] = 3000
                obs["cl_peak_row"][:4] = torch.tensor([100, 300, 500, 700], dtype=obs["cl_peak_row"].dtype)
                obs["cl_peak_col"][4:8] = 3001
                obs["cl_peak_row"][4:8] = torch.tensor([150, 350, 550, 750], dtype=obs["cl_peak_row"].dtype)
                obs["cl_morph_feat"][:8, 5] = 0.85
                obs["cl_morph_feat"][:8, 7] = float((1 & 0x1F) | (1 << 5))

            out = _run_counted(obs)
            self.assertEqual(call_cnt[0], 1, f"Expected exactly 1 CMOS pregate call for {case_name}, got {call_cnt[0]}")
            self.assertTrue(torch.isfinite(out["logits7"]).all().item(), f"Non-finite logits7 in {case_name}")
            self.assertIn("active_si_cl_idx", out)
            self.assertIn("active_si_cl_mask", out)
            self.assertIn("active_si_cl_ptr", out)
            self.assertEqual(int(out["active_si_cl_mask"].shape[0]), int(obs["cl_plane"].shape[0]))

        # (b) Exact 0.0 logits7 & active_si_cl_* parity vs explicit 2-pass pre-cleaned batch (non-adjacent hot cols + dark hits)
        obs_p = make_synthetic_gen6_batch(batch_size=bsz, clusters_per_event=10, seed=7592)
        m_act_p = torch.tensor([True, False, True, False])
        obs_p["has_si_obs"] = m_act_p
        obs_p["has_vtx_si_obs"] = m_act_p
        obs_p["has_downstream_si_obs"] = torch.tensor([True, True, True, False])
        obs_p["cl_peak_col"] = torch.full_like(obs_p["cl_peak_col"], 2500)
        obs_p["cl_morph_feat"][:, 5] = 1.25
        obs_p["cl_morph_feat"][:, 7] = float((2 & 0x1F) | (1 << 5))
        obs_noisy = inject_pixdark_and_hot_columns(
            obs_p, n_dark_per_event=30, n_hot_columns=2, rng_seed=7593
        )
        # Single-pass on noisy batch MUST match clean batch (2-pass reference on clean hits) bit-for-bit (0.0 diff)!
        out_1pass = _run_counted(obs_noisy)
        self.assertEqual(call_cnt[0], 1)
        with torch.no_grad():
            out_clean = model(obs_p)
        self.assertEqual(float((out_1pass["logits7"] - out_clean["logits7"]).abs().max().item()), 0.0)
        self.assertTrue(torch.equal(out_1pass["active_si_cl_ptr"], out_clean["active_si_cl_ptr"]))
        self.assertTrue(torch.equal(out_1pass["active_si_ev_idx"], out_clean["active_si_ev_idx"]))
        self.assertEqual(int(out_1pass["active_si_cl_idx"].shape[0]), int(out_clean["active_si_cl_idx"].shape[0]))
        self.assertEqual(int(out_1pass["active_si_cl_mask"].sum().item()), int(out_clean["active_si_cl_mask"].sum().item()))

    def test_v4_diff_aug_prob_guard_and_six_yamls(self) -> None:
        # 1. Default 0.0 preserves legacy config_sha256; invalid values raise ValueError
        base_lg, _ = load_gen6_yaml_bundle(CFG_DIR / "gen741_small_a_siclean_lgatr.yaml")
        self.assertEqual(base_lg.gen75_cmos_diff_aug_prob, 0.0)
        self.assertEqual(base_lg.with_overrides(gen75_cmos_diff_aug_prob=0.0).config_sha256(), base_lg.config_sha256())
        self.assertNotEqual(base_lg.with_overrides(gen75_cmos_diff_aug_prob=0.30).config_sha256(), base_lg.config_sha256())
        for bad_p in (-0.01, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=f"Expected ValueError for gen75_cmos_diff_aug_prob={bad_p}"):
                base_lg.with_overrides(gen75_cmos_diff_aug_prob=bad_p)

        # 2. Zero RNG draws when gen75_cmos_diff_aug_prob=0.0; diff_aug BEFORE noise_aug preserves n_cl & pix_* & sim_diffusion_um=3.0 no-op
        obs = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=10, seed=7594)
        obs["sim_diffusion_um"] = torch.full((4,), 3.0, dtype=torch.float32)
        meta = _make_full_train_meta(obs, seed=7594)
        aug = DiffCMOSSensorAugmentor()
        with torch.no_grad():
            # Quadrature no-op: sigma_target_um == sim_diffusion_um == 3.0 -> cl_morph_feat bit-exact!
            obs_noop = aug(obs, sigma_target_um=3.0)
            self.assertTrue(torch.equal(obs_noop["cl_morph_feat"], obs["cl_morph_feat"]))
            self.assertEqual(int(obs_noop["cl_plane"].shape[0]), int(obs["cl_plane"].shape[0]))
            # Diffusion (sigma=4.5 > 3.0) BEFORE noise aug preserves n_cl before injection & pix_* alignment after injection
            obs_diff = aug(obs, sigma_target_um=4.5)
            self.assertEqual(int(obs_diff["cl_plane"].shape[0]), int(obs["cl_plane"].shape[0]))
            obs_both, meta_both = inject_pixdark_and_hot_columns_with_meta(
                obs_diff, meta, n_dark_per_event=20, n_hot_columns=2, random_hot_cols=True, rng_seed=7595
            )
            self.assertEqual(int(meta_both["pix_dom_tid"].shape[0]), int(obs_both["cl_plane"].shape[0]))
            self.assertEqual(int(meta_both["pix_origin"].shape[0]), int(obs_both["cl_plane"].shape[0]))

        # Zero RNG draws check when diff_aug_prob=0.0
        state_before = random.getstate()
        cfg_d0 = base_lg.with_overrides(gen75_cmos_diff_aug_prob=0.0)
        cmos_diff_p = float(getattr(cfg_d0, "gen75_cmos_diff_aug_prob", 0.0))
        aug_d0 = DiffCMOSSensorAugmentor() if (cfg_d0.enable_diffsensor_fullpix_bridge or cmos_diff_p > 0.0) else None
        self.assertIsNone(aug_d0)
        self.assertEqual(random.getstate(), state_before)

        # 3. Validate all 6 new gen75_v4_*.yaml configs
        v4_specs = [
            # (fname, fmode, d_fuse, mv, diff_p, muon_lr, adamw_lr, ep_s, ep_c, ema_decay, is_med)
            ("gen75_v4_s_lgatr_a25_d30_cme.yaml", "flash_lgatr_32", 256, True, 0.30, 1.5e-3, 1.0e-3, 5, 3, 0.995, False),
            ("gen75_v4_s_mipart_a25_d30_cme.yaml", "static_mipart_32", 256, False, 0.30, 1.5e-3, 1.0e-3, 5, 3, 0.995, False),
            ("gen75_v4_m_lgatr_a25_cme_b256_2p55m.yaml", "flash_lgatr_32", 384, True, 0.0, 1.4e-3, 9.2e-4, 9, 3, 0.9970, True),
            ("gen75_v4_m_mipart_a25_cme_b256_2p55m.yaml", "static_mipart_32", 384, False, 0.0, 1.4e-3, 9.2e-4, 9, 3, 0.9970, True),
            ("gen75_v4_s_lgatr_a25_cme_b256_2p55m.yaml", "flash_lgatr_32", 256, True, 0.0, 1.7e-3, 1.15e-3, 9, 3, 0.9970, False),
            ("gen75_v4_s_mipart_a25_cme_b256_2p55m.yaml", "static_mipart_32", 256, False, 0.0, 1.7e-3, 1.15e-3, 9, 3, 0.9970, False),
        ]
        existing_shas: dict[str, str] = {}
        for p_ex in sorted(CFG_DIR.glob("*.yaml")):
            if not p_ex.name.startswith("gen75_v4_"):
                c_ex, _ = load_gen6_yaml_bundle(p_ex)
                existing_shas[p_ex.name] = c_ex.config_sha256()
        existing_sha_set = set(existing_shas.values())

        v4_tuples: set[str] = set()
        for fname, fmode, d_fuse, mv, diff_p, mlr, alr, ep_s, ep_c, ema_d, is_med in v4_specs:
            p = CFG_DIR / fname
            self.assertTrue(p.is_file(), f"Missing v4 YAML: {p}")
            cfg_v4, raw_v4 = load_gen6_yaml_bundle(p)
            self.assertEqual(cfg_v4.gen7_fusion_mode, fmode)
            self.assertEqual(cfg_v4.d_fuse, d_fuse)
            self.assertEqual(cfg_v4.gen75_lgatr_mv_rmsnorm, mv)
            self.assertTrue(cfg_v4.gen75_cmos_gate_irls_ndive)
            self.assertAlmostEqual(cfg_v4.gen75_cmos_noise_aug_prob, 0.25, places=8)
            self.assertAlmostEqual(cfg_v4.gen75_cmos_diff_aug_prob, diff_p, places=8)
            self.assertTrue(cfg_v4.enable_cautious_muon)
            self.assertAlmostEqual(float(raw_v4["optimizer"]["muon_group"]["lr"]), mlr, places=9)
            self.assertAlmostEqual(float(raw_v4["optimizer"]["adamw_group"]["lr"]), alr, places=9)
            self.assertEqual(int(raw_v4["schedule_wsd"]["phase1a_stable"]["epochs"]), ep_s)
            self.assertEqual(int(raw_v4["schedule_wsd"]["phase1b_cooldown"]["epochs"]), ep_c)
            self.assertEqual(int(raw_v4["schedule_wsd"]["phase1b_cooldown"]["ema_weights_last_epochs"]), 2)
            self.assertAlmostEqual(float(raw_v4["schedule_wsd"]["phase1b_cooldown"]["ema_decay"]), ema_d, places=6)

            sha_v4 = cfg_v4.config_sha256()
            if diff_p > 0.0 or is_med:
                self.assertNotIn(sha_v4, existing_sha_set, f"{fname} collided with existing v1-v3 SHA!")
            else:
                parent_name = (
                    "gen75_r1a_r2a_lgatr_aug25_cmuon_ema.yaml"
                    if fmode == "flash_lgatr_32"
                    else "gen75_r2a_mipart_aug25_cmuon_ema.yaml"
                )
                self.assertEqual(sha_v4, existing_shas[parent_name], f"{fname} must match v3 parent SHA!")

            tup_sig = json.dumps(
                {"sha": sha_v4, "optimizer": raw_v4["optimizer"], "schedule_wsd": raw_v4["schedule_wsd"]},
                sort_keys=True,
            )
            self.assertNotIn(tup_sig, v4_tuples, f"Duplicate (sha, optimizer, schedule_wsd) tuple: {fname}")
            v4_tuples.add(tup_sig)

            n_params = sum(param.numel() for param in PinpointGen6UnifiedNet(cfg_v4).parameters())
            if is_med:
                self.assertGreater(n_params, 20_000_000, f"Medium model {fname} params={n_params} <= 20M")
            else:
                self.assertGreater(n_params, 9_000_000)
                self.assertLess(n_params, 11_000_000)


if __name__ == "__main__":
    unittest.main()
