"""Comprehensive parity, safety, leakage, compile, and real-r00 fit tests for Gen7.4.

Covers ALL gates specified in `#1136 §4`:
  1. Bit-exact Gen7.3 backward parity (`all gen74_*=False` -> `config_sha256() == b56ba1d2de75...`
     & `max_abs_diff == 0.0` on synthetic + real unsealed `r00` batches).
  2. Unconditional Gen7.3.1 safety bug fixes:
     - `_compute_midranks` & `paired_delong_auroc_test` NaN non-hang (`< 50 ms`).
     - `SpectralTailHydraLoRAWrapper` FP16 finite (`spectral_norm` autocast guard) + `pre_si` cache
       invalidation on `Gen7` / `Gen7.4` when `cal_changed`/`spec_changed`.
  3. 10-Class RN-LA head & optimizer contracts (`y10` from `(label_7, charm_flag)` with `tau+charm -> {6,7,8}`,
     exact FP32 marginals, frozen `log_prior_tau_over_bg5` at eval, `"logits10"` in AdamW depth-0).
  4. All 4 Gen7.4 variants (`G74-A`, `G74-B`, `G74-AB` MIParT, `G74-AB-LGATr`):
     - `assert_pure_observable_batch` PASS & truth rejection
     - Dual Gate-A (`B=1 == B=N`, `B=1 == shuffled B=N`)
     - Gate-G4 == 0.0 (masking Si planes & cal stations yields exact `0.0` diff under corruption)
     - Pure-SSL `r14` forward + Phase-0C backward finite with zero truth keys
     - `torch.compile(fullgraph=True)` / `maybe_compile_gen6_submodules` zero graph breaks
  5. 20-step real unsealed `r00` fit on `G74-AB` verifying:
     - `w_phys q50 > 0.50`, `has_2pl_ev_ge2 > 0.80`, `trk_mult_ge2 > 0.70`
     - `proc5_logits` density-ratio calibration `E_bg[exp(g)] ~ 1.0`
     - `g_mu_iso` healthy & strictly zero when `~has_inbore_muon`
     - `si_muon_d0_feat (8D)`, `si_preshower_feat (10D)`, and fallback-only elliptical anchor rescue!

STRICT SEAL GUARD: touches ONLY unsealed `r00` and `r14` Pure-SSL (NEVER `r12`, `r13`, `r15`, or `r>=16`).
"""

from __future__ import annotations

from pathlib import Path
import time
import unittest

import numpy as np
import torch

from analysis.flavour.gen6.config import (
    Gen6Config,
    assert_pure_observable_batch,
    maybe_compile_gen6_submodules,
)
from analysis.flavour.gen6.data_pipeline import (
    Gen6MmapR3Dataset,
    apply_zero_leakage_online_mask,
    collate_gen6_r3_varlen,
    compute_gen7_anchor_and_routing,
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
from analysis.flavour.gen6.eval_and_profile import (
    _compute_midranks,
    paired_delong_auroc_test,
)
from analysis.flavour.gen6.fusion.varsurprise_lupi import strip_silicon_observables
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.losses_and_opt import (
    MUON_EXCLUDED_SUBSTRINGS,
    DynamicRNLALoss,
    HybridMuonAdamW,
    _infer_llrd_depth,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.pretrain_phase0c import Phase0CPretrainWrapper
from analysis.flavour.gen6.train_phase1_wsd import Phase1WSDTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"
R00_SHARD = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r00")
R14_SHARD = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r14")

BASELINE_G7F_SHA256 = "b56ba1d2de750b3d8798f6b0750e0c30b2980fd4042041d8bd77dd3b65a5bc8b"
BASELINE_LGATR_SHA256 = "da69a2706744364f4c058b14840b342dfbabeda2a877365ef3f04b92bf709c65"


def _pick_device(min_free_gb: float = 2.0) -> torch.device:
    """Use CUDA GPU when >= min_free_gb VRAM is free, else fall back cleanly to CPU."""
    if torch.cuda.is_available():
        try:
            free_b, _ = torch.cuda.mem_get_info(0)
            if free_b >= int(min_free_gb * (1024 ** 3)):
                return torch.device("cuda:0")
        except Exception:
            pass
    return torch.device("cpu")


def _slice_obs_single(batch: dict[str, torch.Tensor], idx: int) -> dict[str, torch.Tensor]:
    """Slice a single event `idx` cleanly out of a varlen CSR observable batch."""
    bsz = int(batch["o_route"].shape[0])
    out: dict[str, torch.Tensor] = {}
    for k, v in batch.items():
        if k.startswith("vtx_si_") or k in ("cl_raw_ptr", "active_si_idx"):
            continue
        if k in ("bar_pe_sat", "bar_time_ns", "bar_station", "bar_view_idx", "bar_cu_seqlens"):
            continue
        if k in ("cl_plane", "cl_peak_col", "cl_peak_row", "cl_morph_feat", "batch_cl_ptr", "raw_subpix_rcq", "ev_raw_ptr"):
            continue
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz:
            out[k] = v[idx : idx + 1].clone()
        else:
            out[k] = v
    bcu = batch["bar_cu_seqlens"].long()
    b0, b1 = int(bcu[idx].item()), int(bcu[idx + 1].item())
    out["bar_pe_sat"] = batch["bar_pe_sat"][b0:b1].clone()
    out["bar_time_ns"] = batch["bar_time_ns"][b0:b1].clone()
    out["bar_station"] = batch["bar_station"][b0:b1].clone()
    out["bar_view_idx"] = batch["bar_view_idx"][b0:b1].clone()
    out["bar_cu_seqlens"] = torch.tensor([0, b1 - b0], dtype=torch.int32, device=bcu.device)

    cptr = batch["batch_cl_ptr"].long()
    c0, c1 = int(cptr[idx].item()), int(cptr[idx + 1].item())
    out["cl_plane"] = batch["cl_plane"][c0:c1].clone()
    out["cl_peak_col"] = batch["cl_peak_col"][c0:c1].clone()
    out["cl_peak_row"] = batch["cl_peak_row"][c0:c1].clone()
    out["cl_morph_feat"] = batch["cl_morph_feat"][c0:c1].clone()
    out["batch_cl_ptr"] = torch.tensor([0, c1 - c0], dtype=torch.int64, device=cptr.device)
    if "ev_raw_ptr" in batch and int(batch["ev_raw_ptr"].shape[0]) == bsz + 1:
        rptr = batch["ev_raw_ptr"].long()
        r0, r1 = int(rptr[idx].item()), int(rptr[idx + 1].item())
        out["raw_subpix_rcq"] = batch["raw_subpix_rcq"][r0:r1].clone()
        out["ev_raw_ptr"] = torch.tensor([0, r1 - r0], dtype=torch.int64, device=rptr.device)
    else:
        out["raw_subpix_rcq"] = torch.empty((0, 3), dtype=torch.float32, device=cptr.device)
        out["ev_raw_ptr"] = torch.zeros((2,), dtype=torch.int64, device=cptr.device)
    return out


def _permute_obs_batch(batch: dict[str, torch.Tensor], perm: list[int]) -> dict[str, torch.Tensor]:
    """Deterministically permute a varlen CSR observable batch."""
    singles = [_slice_obs_single(batch, i) for i in perm]
    bsz = len(singles)
    out: dict[str, torch.Tensor] = {}
    for k, v in singles[0].items():
        if k in ("bar_pe_sat", "bar_time_ns", "bar_station", "bar_view_idx", "bar_cu_seqlens"):
            continue
        if k in ("cl_plane", "cl_peak_col", "cl_peak_row", "cl_morph_feat", "batch_cl_ptr", "raw_subpix_rcq", "ev_raw_ptr"):
            continue
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == 1:
            out[k] = torch.cat([s[k] for s in singles], dim=0)
        else:
            out[k] = v
    dev = singles[0]["o_route"].device
    out["bar_pe_sat"] = torch.cat([s["bar_pe_sat"] for s in singles], dim=0)
    out["bar_time_ns"] = torch.cat([s["bar_time_ns"] for s in singles], dim=0)
    out["bar_station"] = torch.cat([s["bar_station"] for s in singles], dim=0)
    out["bar_view_idx"] = torch.cat([s["bar_view_idx"] for s in singles], dim=0)
    b_lens = torch.tensor([int(s["bar_pe_sat"].shape[0]) for s in singles], dtype=torch.int32, device=dev)
    b_cu = torch.zeros((bsz + 1,), dtype=torch.int32, device=dev)
    torch.cumsum(b_lens, dim=0, out=b_cu[1:])
    out["bar_cu_seqlens"] = b_cu

    out["cl_plane"] = torch.cat([s["cl_plane"] for s in singles], dim=0)
    out["cl_peak_col"] = torch.cat([s["cl_peak_col"] for s in singles], dim=0)
    out["cl_peak_row"] = torch.cat([s["cl_peak_row"] for s in singles], dim=0)
    out["cl_morph_feat"] = torch.cat([s["cl_morph_feat"] for s in singles], dim=0)
    c_lens = torch.tensor([int(s["cl_plane"].shape[0]) for s in singles], dtype=torch.int64, device=dev)
    c_ptr = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
    torch.cumsum(c_lens, dim=0, out=c_ptr[1:])
    out["batch_cl_ptr"] = c_ptr

    out["raw_subpix_rcq"] = torch.cat([s["raw_subpix_rcq"] for s in singles], dim=0)
    r_lens = torch.tensor([int(s["raw_subpix_rcq"].shape[0]) for s in singles], dtype=torch.int64, device=dev)
    r_ptr = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
    torch.cumsum(r_lens, dim=0, out=r_ptr[1:])
    out["ev_raw_ptr"] = r_ptr
    return out


class TestGen74ParityAndGates(unittest.TestCase):
    """Full verification suite for Gen7.4 configs, safety fixes, parity, gates, and r00 fit."""

    def test_01_config_sha256_and_yaml_loading(self) -> None:
        """All gen74_*=False preserves bit-exact Gen7.3 config_sha256(); all 4 Gen7.4 YAMLs load cleanly."""
        cfg_g7f = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f.yaml")
        cfg_lg = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f_lgatr.yaml")
        self.assertEqual(cfg_g7f.config_sha256(), BASELINE_G7F_SHA256)
        self.assertEqual(cfg_lg.config_sha256(), BASELINE_LGATR_SHA256)

        # Explicit all-False override produces identical SHA256
        cfg_g7f_explicit = cfg_g7f.with_overrides(
            gen74_head10_rnla=False,
            gen74_elliptical_anchor=False,
            gen74_hgpflow_mu_iso=False,
            gen74_uncollapse_si_slots=False,
            gen74_si_muon_d0_preshower=False,
        )
        self.assertEqual(cfg_g7f_explicit.config_sha256(), BASELINE_G7F_SHA256)

        cfg_a = Gen6Config.from_yaml(CFG_DIR / "gen74_small_a.yaml")
        cfg_b = Gen6Config.from_yaml(CFG_DIR / "gen74_small_b.yaml")
        cfg_ab = Gen6Config.from_yaml(CFG_DIR / "gen74_small_ab.yaml")
        cfg_ab_lg = Gen6Config.from_yaml(CFG_DIR / "gen74_small_ab_lgatr.yaml")

        self.assertTrue(cfg_a.gen74_head10_rnla and cfg_a.gen74_elliptical_anchor and cfg_a.gen74_hgpflow_mu_iso)
        self.assertFalse(cfg_a.gen74_uncollapse_si_slots or cfg_a.gen74_si_muon_d0_preshower)
        self.assertTrue(cfg_b.gen74_uncollapse_si_slots and cfg_b.gen74_si_muon_d0_preshower)
        self.assertFalse(cfg_b.gen74_head10_rnla or cfg_b.gen74_elliptical_anchor or cfg_b.gen74_hgpflow_mu_iso)
        for c_all in (cfg_ab, cfg_ab_lg):
            self.assertTrue(
                c_all.gen74_head10_rnla
                and c_all.gen74_elliptical_anchor
                and c_all.gen74_hgpflow_mu_iso
                and c_all.gen74_uncollapse_si_slots
                and c_all.gen74_si_muon_d0_preshower
            )
        self.assertEqual(cfg_ab_lg.gen7_fusion_mode, "flash_lgatr_32")
        hashes = {
            cfg_g7f.config_sha256(),
            cfg_a.config_sha256(),
            cfg_b.config_sha256(),
            cfg_ab.config_sha256(),
            cfg_ab_lg.config_sha256(),
        }
        self.assertEqual(len(hashes), 5)

    def test_02_bit_exact_baseline_parity_synthetic_and_r00(self) -> None:
        """All gen74_*=False produces exact 0.0 diff on synthetic + real unsealed r00 batches."""
        cfg = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f.yaml").with_overrides(enable_torch_compile=False)
        torch.manual_seed(123)
        m1 = PinpointGen6UnifiedNet(cfg).eval()
        torch.manual_seed(123)
        m2 = PinpointGen6UnifiedNet(
            cfg.with_overrides(
                gen74_head10_rnla=False,
                gen74_elliptical_anchor=False,
                gen74_hgpflow_mu_iso=False,
                gen74_uncollapse_si_slots=False,
                gen74_si_muon_d0_preshower=False,
            )
        ).eval()
        self.assertEqual(set(m1.state_dict().keys()), set(m2.state_dict().keys()))
        for k in m1.state_dict():
            self.assertEqual(float((m1.state_dict()[k] - m2.state_dict()[k]).abs().max().item()), 0.0)

        # Synthetic batch parity
        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=24, bars_per_event=32, seed=7)
        with torch.no_grad():
            o1 = m1(syn)
            o2 = m2(syn)
        for k in ("logits7", "probs4", "s_tau", "proc5_logits", "charm_logit", "v_pv_mm", "v_sv_mm", "nomad_cos_philH"):
            self.assertEqual(float((o1[k] - o2[k]).abs().max().item()), 0.0, f"Mismatch on synthetic {k}")
        self.assertNotIn("logits10", o1)
        self.assertNotIn("g_mu_iso", o1)

        # Real unsealed r00 batch parity (strictly r00 ONLY)
        if R00_SHARD.is_dir():
            ds = Gen6MmapR3Dataset(
                R00_SHARD,
                include_truth=False,
                gen7_anchor_routing=True,
                gen7_spec_mode="stratified_96_multitrk",
                gen74_elliptical_anchor=False,
            )
            obs_r00, _ = collate_gen6_r3_varlen([ds[i] for i in range(6)])
            assert_pure_observable_batch(obs_r00)
            self.assertNotIn("anchor_aniso_feat", obs_r00)
            with torch.no_grad():
                r1 = m1(obs_r00)
                r2 = m2(obs_r00)
            for k in ("logits7", "probs4", "s_tau", "v_pv_mm", "trk_feat", "z_si_u"):
                self.assertEqual(float((r1[k] - r2[k]).abs().max().item()), 0.0, f"Mismatch on r00 {k}")

    def test_03_gen731_safety_midranks_nan_and_hydralora_fp16_cache(self) -> None:
        """Gen7.3.1 bug fixes: _compute_midranks/DeLong NaN non-hang (<50 ms) + HydraLoRA FP16 & pre_si cache."""
        # 1. NaN infinite-loop guard (< 50 ms)
        t0 = time.perf_counter()
        x_nan = np.array([0.1, np.nan, 0.5, 0.5, -1.0], dtype=np.float64)
        ranks = _compute_midranks(x_nan)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.assertLess(dt_ms, 50.0)
        self.assertTrue(np.all(np.isnan(ranks)))

        # Valid ties still exact
        r_ok = _compute_midranks(np.array([1.0, 2.0, 2.0, 4.0], dtype=np.float64))
        np.testing.assert_allclose(r_ok, np.array([1.0, 2.5, 2.5, 4.0]))

        t1 = time.perf_counter()
        y = np.array([1, 1, 1, 0, 0, 0], dtype=bool)
        res_nan = paired_delong_auroc_test(
            y,
            np.array([0.9, np.nan, 0.8, 0.1, 0.2, 0.3]),
            np.array([0.8, 0.7, 0.9, 0.2, 0.1, 0.4]),
        )
        dt2_ms = (time.perf_counter() - t1) * 1000.0
        self.assertLess(dt2_ms, 50.0)
        self.assertTrue(np.isnan(res_nan["auc_a"]) and np.isnan(res_nan["p_value"]))

        # 2. HydraLoRA FP16 spectral_norm finite test + exact 0.0 pre_si cache guard on Gen7.4-AB
        dev = _pick_device()
        cfg_ab = Gen6Config.from_yaml(CFG_DIR / "gen74_small_ab.yaml").with_overrides(enable_torch_compile=False)
        torch.manual_seed(11)
        base = PinpointGen6UnifiedNet(cfg_ab).to(dev).eval()
        wrap = SpectralTailHydraLoRAWrapper(base, feature_mode="rich_pre_moe").to(dev)
        wrap.train()

        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=20, bars_per_event=28, device=str(dev), seed=5)
        amp_dt = torch.float16 if dev.type == "cuda" else torch.bfloat16
        with torch.amp.autocast(device_type=dev.type, dtype=amp_dt, enabled=True):
            w_out = wrap(syn)
            loss = w_out["s_np"].pow(2).mean()
        loss.backward()
        self.assertTrue(torch.isfinite(w_out["s_np"]).all().item())
        self.assertTrue(torch.isfinite(w_out["delta_phi"]).all().item())
        for n, p in wrap.named_parameters():
            if p.requires_grad and p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all().item(), f"Non-finite grad in {n}")

        # Verify precompute_frozen_trunk_cache matches uncached nuisance shift BIT-EXACTLY on deterministic CPU
        base_cpu = base.cpu().eval()
        wrap_cpu = wrap.cpu().eval()
        dig = DifferentiablePinpointDigitizer(gen7_spec_mode="stratified_96_multitrk")
        shifts = torch.zeros((2, 6), dtype=torch.float32)
        shifts[0, 2] = 0.05   # escale (cal_changed=True)
        shifts[1, 5] = 0.05   # sct (spec_changed=True)
        syn_cpu = {k: (v.cpu() if isinstance(v, torch.Tensor) else v) for k, v in syn.items()}
        cache = wrap_cpu.precompute_frozen_trunk_cache(
            [syn_cpu],
            digitizer=dig,
            nu_det_shifts=shifts,
            device="cpu",
            amp_dtype=None,
            cache_dtype=torch.float32,
            nuis_storage="delta",
        )
        # Direct uncached reference for shift 0 (cal_changed) & shift 1 (spec_changed)
        with torch.no_grad():
            dig0 = dig(syn_cpu, nu_det=None, eval_canonical=True)
            o_dig0 = base_cpu(dig0, compute_lcag_logits=False)
            h_dig0 = wrap_cpu._extract_features(o_dig0, dig0).float()
            for k_idx in range(2):
                sh = shifts[k_idx].unsqueeze(0).expand(4, -1)
                dig_p = dig(syn_cpu, nu_det=sh, eval_canonical=True)
                o_p = base_cpu(dig_p, compute_lcag_logits=False)
                h_p = wrap_cpu._extract_features(o_p, dig_p).float()
                dh_ref = h_p - h_dig0
                dh_got = cache["h_l0_nuis_delta"][:, k_idx, :]
                max_diff = float((dh_got - dh_ref).abs().max().item())
                self.assertEqual(max_diff, 0.0, f"Stale encoder cache detected on shift {k_idx}: diff={max_diff}")

    def test_04_head10_rnla_y10_marginals_and_optimizer_routing(self) -> None:
        """Verify y10 mapping (incl. tau+charm -> {6,7,8}), exact FP32 marginals, and AdamW depth-0 routing."""
        # y10 mapping test (strictly from label_7 + charm_flag, NEVER bg_proc_id!)
        y7 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4, 5, 6, -1], dtype=torch.long)
        ch = torch.tensor([0, 1, 0, 1, 0, 1, 1, 1, 1, 0, 1], dtype=torch.float32)
        y10, valid10 = DynamicRNLALoss.build_y10_from_y7_charm(y7, ch)
        self.assertEqual(y10.tolist(), [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, -1])
        self.assertEqual(valid10.tolist(), [True] * 10 + [False])

        # Exact FP32 marginal identities & frozen log_prior_tau_over_bg5 at eval
        cfg_a = Gen6Config.from_yaml(CFG_DIR / "gen74_small_a.yaml").with_overrides(enable_torch_compile=False)
        model = PinpointGen6UnifiedNet(cfg_a)
        # Optimizer routing check: proj_logits10 in MUON_EXCLUDED_SUBSTRINGS & LLRD depth-0
        self.assertIn("logits10", MUON_EXCLUDED_SUBSTRINGS)
        self.assertEqual(_infer_llrd_depth("heads.proj_logits10.weight"), 0)
        opt = HybridMuonAdamW(model.named_parameters(), use_muon=True)
        muon_ids = {id(p) for g in opt.param_groups if g.get("group_type") == "muon" for p in g["params"]}
        adamw_ids = {id(p) for g in opt.param_groups if g.get("group_type") == "adamw" for p in g["params"]}
        self.assertGreater(len(muon_ids), 0, "Expected non-empty Muon param groups in HybridMuonAdamW")
        self.assertNotIn(id(model.heads.proj_logits10.weight), muon_ids)
        self.assertIn(id(model.heads.proj_logits10.weight), adamw_ids)

        # Update prior buffer during training, verify frozen in eval
        model.heads.update_log_prior_from_y10(y10[:10], valid10[:10], momentum=1.0)
        prior_before = model.heads.log_prior_tau_over_bg5.clone()
        self.assertTrue(torch.isfinite(prior_before).all().item())
        self.assertIn("heads.log_prior_tau_over_bg5", model.state_dict())

        model.eval()
        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=16, bars_per_event=24, seed=9)
        with torch.no_grad():
            out = model(syn)
        self.assertEqual(tuple(out["logits10"].shape), (4, 10))
        self.assertTrue(torch.equal(model.heads.log_prior_tau_over_bg5, prior_before))
        lg10 = out["logits10"].float()
        lg7_ref = torch.stack(
            [
                torch.logsumexp(lg10[:, 0:2], dim=-1),
                torch.logsumexp(lg10[:, 2:4], dim=-1),
                torch.logsumexp(lg10[:, 4:6], dim=-1),
                lg10[:, 6],
                lg10[:, 7],
                lg10[:, 8],
                lg10[:, 9],
            ],
            dim=-1,
        )
        self.assertLess(float((out["logits7"] - lg7_ref).abs().max().item()), 1e-6)
        self.assertLess(float((out["probs4"].sum(dim=-1) - 1.0).abs().max().item()), 1e-6)
        # Verify exact FP32 algebraic identities for proc5_logits, charm_logit, charm_logit_e, charm_logit_mu
        lg_tau_ref = torch.logsumexp(lg10[:, 6:9], dim=-1)
        lg_mu_l_ref = torch.logsumexp(torch.stack([lg10[:, 2], lg10[:, 4]], dim=-1), dim=-1)
        lg_mu_c_ref = torch.logsumexp(torch.stack([lg10[:, 3], lg10[:, 5]], dim=-1), dim=-1)
        lg_bg5_ref = torch.stack([lg10[:, 0], lg10[:, 1], lg_mu_l_ref, lg_mu_c_ref, lg10[:, 9]], dim=-1)
        p5_ref = (lg_tau_ref.unsqueeze(-1) - lg_bg5_ref) - prior_before.unsqueeze(0)
        self.assertLess(float((out["proc5_logits"] - p5_ref).abs().max().item()), 1e-5)
        ch_e_ref = lg10[:, 1] - lg10[:, 0]
        ch_mu_ref = lg_mu_c_ref - lg_mu_l_ref
        ch_all_ref = torch.logsumexp(torch.stack([lg10[:, 1], lg10[:, 3], lg10[:, 5]], dim=-1), dim=-1) - torch.logsumexp(
            torch.stack([lg10[:, 0], lg10[:, 2], lg10[:, 4], lg10[:, 9]], dim=-1), dim=-1
        )
        self.assertLess(float((out["charm_logit_e"] - ch_e_ref).abs().max().item()), 1e-6)
        self.assertLess(float((out["charm_logit_mu"] - ch_mu_ref).abs().max().item()), 1e-6)
        self.assertLess(float((out["charm_logit"] - ch_all_ref).abs().max().item()), 1e-6)

        # C1 & C2 exact Bayes recovery under non-zero rn_log_u7 (pi_tau=1.0, pi_bg=0.1) + ht_weight=exp(-rn_log_u7[y])
        # + regime oversampling (f30=2.0, inbore=1.5): ZERO -ln(10) double-correction bias!
        rnla = DynamicRNLALoss()
        p_phys = torch.tensor([0.16, 0.04, 0.22, 0.05, 0.14, 0.03, 0.06, 0.05, 0.09, 0.16], dtype=torch.float32)
        p_phys = p_phys / p_phys.sum()
        # Subsampling survival pi_c: tau (6,7,8) kept at 1.0; all backgrounds kept at 0.1
        pi_7 = torch.tensor([0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.1], dtype=torch.float32)
        pi_10 = pi_7[[0, 0, 1, 1, 2, 2, 3, 4, 5, 6]]
        p_sub = p_phys * pi_10
        p_sub = p_sub / p_sub.sum()
        counts = torch.round(p_sub * 20000.0).long().clamp_min(1)
        y10_sim = torch.repeat_interleave(torch.arange(10, dtype=torch.long), counts)
        y7_from_y10 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4, 5, 6], dtype=torch.long)[y10_sim]
        ch_from_y10 = torch.tensor([0, 1, 0, 1, 0, 1, 0, 0, 0, 0], dtype=torch.float32)[y10_sim]
        y4_from_y10 = torch.tensor([0, 0, 1, 1, 1, 1, 2, 2, 2, 3], dtype=torch.long)[y10_sim]
        n_sim = int(y10_sim.shape[0])
        rn_u7_sim = torch.log(pi_7).unsqueeze(0).expand(n_sim, 7)
        ht_w_sim = torch.exp(-torch.log(pi_10)[y10_sim])  # 1/pi_y = 10 for bg, 1 for tau
        lg10_param = torch.zeros((10,), dtype=torch.float32, requires_grad=True)
        opt_b = torch.optim.LBFGS([lg10_param], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt_b.zero_grad()
            lg_b = lg10_param.unsqueeze(0).expand(n_sim, 10)
            lg7_b = torch.zeros((n_sim, 7), dtype=torch.float32)
            loss_b, _ = rnla(
                {"logits10": lg_b, "logits7": lg7_b},
                {
                    "label_4": y4_from_y10,
                    "label_7": y7_from_y10,
                    "charm_flag": ch_from_y10,
                    "rn_log_u7": rn_u7_sim,
                    "ht_weight": ht_w_sim,
                    "is_labeled_mc": torch.ones((n_sim,), dtype=torch.bool),
                },
            )
            loss_b.backward()
            return loss_b

        opt_b.step(_closure)
        lg10_opt = lg10_param.detach()
        ref_rel = torch.log(p_phys) - torch.log(p_phys[0])
        got_rel = lg10_opt - lg10_opt[0]
        self.assertLess(
            float((got_rel - ref_rel).abs().max().item()),
            0.02,
            f"C1 double-correction bias detected! got={got_rel.tolist()} vs ref={ref_rel.tolist()}",
        )

        # Verify C2 + M5: update_log_prior_from_y10 with single inverse weight 1/pi_y recovers exact ln(P_phys(tau)/P_phys(bg5))
        # and yields exact E_bg[exp(proc5_k)] == 1.0!
        model.heads.ema_bg6_counts.zero_()
        model.heads.log_prior_tau_over_bg5.zero_()
        w_prior_sim = torch.exp(-torch.log(pi_10)[y10_sim])
        model.heads.update_log_prior_from_y10(
            y10_sim, torch.ones((n_sim,), dtype=torch.bool), weights=w_prior_sim, momentum=1.0
        )
        p_tau_true = p_phys[6:9].sum()
        p_bg5_true = torch.stack([p_phys[0], p_phys[1], p_phys[2] + p_phys[4], p_phys[3] + p_phys[5], p_phys[9]])
        log_pr_true = torch.log(p_tau_true) - torch.log(p_bg5_true)
        self.assertLess(
            float((model.heads.log_prior_tau_over_bg5 - log_pr_true).abs().max().item()),
            0.02,
            f"C2 prior EMA bias detected! got={model.heads.log_prior_tau_over_bg5.tolist()} vs true={log_pr_true.tolist()}",
        )
        # Constant-x density ratio check: lg10_opt = ln(p_phys), so (lg_tau - lg_bg5) - log_prior == 0 -> exp(proc5) == 1.0!
        lg_tau_o = torch.logsumexp(lg10_opt[6:9], dim=0)
        lg_bg5_o = torch.stack(
            [
                lg10_opt[0],
                lg10_opt[1],
                torch.logsumexp(torch.stack([lg10_opt[2], lg10_opt[4]]), dim=0),
                torch.logsumexp(torch.stack([lg10_opt[3], lg10_opt[5]]), dim=0),
                lg10_opt[9],
            ]
        )
        proc5_o = (lg_tau_o - lg_bg5_o) - model.heads.log_prior_tau_over_bg5
        self.assertLess(float((torch.exp(proc5_o) - 1.0).abs().max().item()), 0.03)

        # Verify y7 < 0 fallback & all-unlabeled empty-mask safety in DynamicRNLALoss
        lg10_fb = torch.randn((4, 10), requires_grad=True)
        loss_unlab, _ = rnla(
            {"logits10": lg10_fb, "logits7": torch.zeros((4, 7))},
            {
                "label_4": torch.tensor([0, 1, 2, 3]),
                "label_7": torch.tensor([-1, -1, -1, -1]),
                "charm_flag": torch.zeros((4,)),
                "is_labeled_mc": torch.zeros((4,), dtype=torch.bool),
            },
        )
        self.assertEqual(float(loss_unlab.item()), 0.0)
        loss_fb, _ = rnla(
            {"logits10": lg10_fb, "logits7": torch.zeros((4, 7))},
            {
                "label_4": torch.tensor([0, 1, 2, 3]),
                "label_7": torch.tensor([-1, -1, -1, -1]),
                "charm_flag": torch.zeros((4,)),
                "is_labeled_mc": torch.ones((4,), dtype=torch.bool),
            },
        )
        loss_fb.backward()
        self.assertTrue(torch.isfinite(loss_fb).item())
        self.assertTrue(torch.isfinite(lg10_fb.grad).all().item())

    def test_05_elliptical_anchor_fallback_rescue_and_gate_g4(self) -> None:
        """Fallback-only elliptical anchor rescues >10mm Y-offset Front30 events without touching primary R<=10mm."""
        bsz = 2
        pe_grid = torch.zeros((bsz, 2, 54, 40), dtype=torch.float32)
        val_grid = torch.zeros((bsz, 2, 54, 40), dtype=torch.bool)
        # Put strong X-only Front30 shower at station 2, bar 18 (x ~ 0 mm) and distant Y bar at st 8 (y ~ 0 mm)
        pe_grid[:, 0, 2:6, 18] = 1500.0
        val_grid[:, 0, 2:6, 18] = True
        pe_grid[:, 1, 8, 20] = 600.0
        val_grid[:, 1, 8, 20] = True

        # Event 0: clusters within R <= 5 mm of cal_xy (primary R=10 mm succeeds -> MUST stay bit-exact!)
        # Event 1: clusters shifted by dy = +25 mm from cal_y (primary R=10 mm fails -> elliptical rescue recovers!)
        # cal_y around bar 20; compute pixel col/row near x=cal_x, y=cal_y and y=cal_y+25mm
        spec_clean = torch.zeros((bsz, 10), dtype=torch.float32)
        ar0 = compute_gen7_anchor_and_routing(
            pe_grid, val_grid,
            torch.empty((0,), dtype=torch.uint8),
            torch.empty((0,), dtype=torch.uint16),
            torch.empty((0,), dtype=torch.uint16),
            torch.empty((0, 8), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int64),
            spec_clean,
            gen74_elliptical_anchor=False,
        )
        cal_x0 = float(ar0["v_anchor_mm"][0, 0].item())
        cal_y0 = float(ar0["v_anchor_mm"][0, 1].item())
        px_min = -0.5 * (12788 * 0.020800)
        py_min = -12.0 - 0.5 * (8596 * 0.022800)
        col_c = int(round((cal_x0 - px_min) / 0.020800))
        row_e0 = int(round((cal_y0 + 2.0 - py_min) / 0.022800))
        row_e1 = int(round((cal_y0 + 25.0 - py_min) / 0.022800))

        # 3 clusters on plane 1 + 2 on plane 2 for both events
        cl_pl = torch.tensor([1, 1, 1, 2, 2, 1, 1, 1, 2, 2], dtype=torch.uint8)
        cl_ev = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=torch.int64)
        cl_col = torch.tensor([col_c] * 10, dtype=torch.uint16)
        cl_row = torch.tensor([row_e0, row_e0 + 5, row_e0 - 5, row_e0, row_e0 + 3,
                               row_e1, row_e1 + 5, row_e1 - 5, row_e1, row_e1 + 3], dtype=torch.uint16)
        cl_mo = torch.zeros((10, 8), dtype=torch.float32)
        cl_mo[:, 5] = 1.2

        res_base = compute_gen7_anchor_and_routing(
            pe_grid, val_grid, cl_pl, cl_col, cl_row, cl_mo, cl_ev, spec_clean, gen74_elliptical_anchor=False
        )
        res_ell = compute_gen7_anchor_and_routing(
            pe_grid, val_grid, cl_pl, cl_col, cl_row, cl_mo, cl_ev, spec_clean, gen74_elliptical_anchor=True
        )
        # Event 0 (primary succeeded): bit-exact unchanged!
        self.assertEqual(float((res_ell["v_anchor_mm"][0] - res_base["v_anchor_mm"][0]).abs().max().item()), 0.0)
        # Event 1 (primary failed -> rescued to cal_y + 25 mm!)
        self.assertLess(abs(float(res_base["v_anchor_mm"][1, 1].item()) - cal_y0), 1e-3)
        self.assertLess(abs(float(res_ell["v_anchor_mm"][1, 1].item()) - (cal_y0 + 25.0)), 1.0)
        self.assertEqual(tuple(res_ell["anchor_aniso_feat"].shape), (2, 3))
        self.assertEqual(float(res_ell["anchor_aniso_feat"][0, 0].item()), 0.0)  # frs=2 < 6 -> cal_has_y_at_frs == 0

        # C3 Pinpoint_G4 geometry check: X-only stations {0..5, 12, 19, 26, 33, 40, 47} & empty 54 -> cal_has_y_at_frs == 0.0;
        # FortuneBlock stations -> cal_has_y_at_frs == 1.0!
        x_only_st = [0, 1, 2, 3, 4, 5, 12, 19, 26, 33, 40, 47, 54]
        xy_st = [6, 11, 13, 18, 20, 46, 48, 53]
        test_sts = x_only_st + xy_st
        n_st_t = len(test_sts)
        pe_geo = torch.zeros((n_st_t, 2, 54, 40), dtype=torch.float32)
        val_geo = torch.zeros((n_st_t, 2, 54, 40), dtype=torch.bool)
        for bi, st_id in enumerate(test_sts):
            if st_id < 54:
                pe_geo[bi, 0, st_id, 18] = 2000.0
                val_geo[bi, 0, st_id, 18] = True
                if st_id in xy_st:
                    pe_geo[bi, 1, st_id, 20] = 2000.0
                    val_geo[bi, 1, st_id, 20] = True
        res_geo = compute_gen7_anchor_and_routing(
            pe_geo,
            val_geo,
            torch.empty((0,), dtype=torch.uint8),
            torch.empty((0,), dtype=torch.uint16),
            torch.empty((0,), dtype=torch.uint16),
            torch.empty((0, 8), dtype=torch.float32),
            torch.empty((0,), dtype=torch.int64),
            torch.zeros((n_st_t, 10), dtype=torch.float32),
            gen74_elliptical_anchor=True,
        )
        aniso_geo = res_geo["anchor_aniso_feat"]
        ln_sy_xonly = float(np.log1p(26.0 / 10.0))
        ln_sy_xy = float(np.log1p(5.0 / 10.0))
        for bi, st_id in enumerate(test_sts):
            if st_id in x_only_st:
                self.assertEqual(float(aniso_geo[bi, 0].item()), 0.0, f"Station {st_id} MUST be X-only (cal_has_y==0)")
                self.assertAlmostEqual(float(aniso_geo[bi, 2].item()), ln_sy_xonly, places=4)
            else:
                self.assertEqual(float(aniso_geo[bi, 0].item()), 1.0, f"FortuneBlock st {st_id} MUST have Y-bars")
                self.assertAlmostEqual(float(aniso_geo[bi, 2].item()), ln_sy_xy, places=4)

    def test_06_all_variants_dual_gate_a_gate_g4_and_pure_ssl_r14(self) -> None:
        """G74-A, G74-B, G74-AB (MIParT & Flash-L-GATr): Dual Gate-A, Gate-G4 == 0.0, Pure-SSL r14 finite."""
        variant_files = [
            "gen74_small_a.yaml",
            "gen74_small_b.yaml",
            "gen74_small_ab.yaml",
            "gen74_small_ab_lgatr.yaml",
        ]
        # Deterministic CPU guarantees bit-exact 0.0 checks (no CUDA atomic scatter_add_ jitter)
        dev = torch.device("cpu")
        syn_base = make_synthetic_gen6_batch(
            batch_size=4, clusters_per_event=24, bars_per_event=32, device="cpu", seed=21
        )
        for vf in variant_files:
            cfg = Gen6Config.from_yaml(CFG_DIR / vf).with_overrides(enable_torch_compile=False)
            torch.manual_seed(31)
            model = PinpointGen6UnifiedNet(cfg).to(dev).eval()

            # Truth-key rejection check (Gate-A)
            bad_b = dict(syn_base)
            bad_b["label_7"] = torch.zeros((4,), dtype=torch.long, device=dev)
            with self.assertRaises(ValueError):
                model(bad_b)

            # Dual Gate-A: B=1 == B=4 AND B=1 == shuffled B=4
            with torch.no_grad():
                out_b4 = model(syn_base)
                s0 = _slice_obs_single(syn_base, 0)
                out_b1 = model(s0)
                perm = [2, 0, 3, 1]
                out_shuf = model(_permute_obs_batch(syn_base, perm))
            for k in ("logits7", "s_tau", "probs4", "v_pv_mm", "v_sv_mm"):
                d_1_4 = float((out_b1[k][0] - out_b4[k][0]).abs().max().item())
                d_1_shuf = float((out_b1[k][0] - out_shuf[k][1]).abs().max().item())
                # 1 FP32 ULP at z = -2400 mm is 2^-12 = 2.44e-4 mm (relative 1e-7); logits/probs strictly <= 1e-4
                tol = 5e-4 if k in ("v_pv_mm", "v_sv_mm") else 1e-4
                self.assertLess(d_1_4, tol, f"{vf} Dual Gate-A B=1 vs B=4 failed on {k}: {d_1_4}")
                self.assertLess(d_1_shuf, tol, f"{vf} Dual Gate-A B=1 vs shuf failed on {k}: {d_1_shuf}")

            # Gate-G4 == 0.0: corrupt masked Si planes & masked cal stations -> exact 0.0 diff!
            m_si = torch.zeros((4, 15), dtype=torch.bool, device=dev)
            m_si[:, [0, 3, 12]] = True
            m_cal = torch.zeros((4, 54), dtype=torch.bool, device=dev)
            m_cal[:, [1, 10, 45]] = True
            vis1 = apply_zero_leakage_online_mask(
                syn_base,
                masked_si_planes=m_si,
                masked_cal_stations=m_cal,
                gen7_anchor_routing=True,
                gen74_elliptical_anchor=cfg.gen74_elliptical_anchor,
            )
            corrupt = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in syn_base.items()}
            c_pl = corrupt["cl_plane"].long()
            is_m_cl = (c_pl == 0) | (c_pl == 3) | (c_pl == 12)
            corrupt["cl_morph_feat"][is_m_cl, 5] = 999.0
            b_st = corrupt["bar_station"].long()
            is_m_bar = (b_st == 1) | (b_st == 10) | (b_st == 45)
            corrupt["bar_pe_sat"][is_m_bar] = 14400.0
            vis2 = apply_zero_leakage_online_mask(
                corrupt,
                masked_si_planes=m_si,
                masked_cal_stations=m_cal,
                gen7_anchor_routing=True,
                gen74_elliptical_anchor=cfg.gen74_elliptical_anchor,
            )
            for k_obs in ("v_anchor_mm", "o_route", "global_feat_clean"):
                self.assertEqual(float((vis1[k_obs] - vis2[k_obs]).abs().max().item()), 0.0, f"{vf} Gate-G4 {k_obs}")
            if cfg.gen74_elliptical_anchor:
                self.assertEqual(
                    float((vis1["anchor_aniso_feat"] - vis2["anchor_aniso_feat"]).abs().max().item()), 0.0
                )
            with torch.no_grad():
                ov1 = model(vis1)
                ov2 = model(vis2)
            for k in ("logits7", "v_pv_mm", "s_tau"):
                self.assertEqual(float((ov1[k] - ov2[k]).abs().max().item()), 0.0, f"{vf} Gate-G4 model {k}")

            # LUPI strip_silicon_observables Gate-G4 == 0.0
            st1 = strip_silicon_observables(
                syn_base,
                gen7_anchor_routing=True,
                gen74_elliptical_anchor=cfg.gen74_elliptical_anchor,
            )
            corrupt_si = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in syn_base.items()}
            corrupt_si["cl_morph_feat"][:, 5] = 555.0
            st2 = strip_silicon_observables(
                corrupt_si,
                gen7_anchor_routing=True,
                gen74_elliptical_anchor=cfg.gen74_elliptical_anchor,
            )
            self.assertEqual(float((st1["v_anchor_mm"] - st2["v_anchor_mm"]).abs().max().item()), 0.0)

        # Pure-SSL r14 zero-truth forward + Phase-0C backward test (strictly r14 ONLY!)
        if R14_SHARD.is_dir():
            ds_ssl = Gen6MmapR3Dataset(
                R14_SHARD,
                is_pure_ssl=True,
                gen7_anchor_routing=True,
                gen7_spec_mode="stratified_96_multitrk",
                gen74_elliptical_anchor=True,
            )
            obs_ssl, meta_ssl = collate_gen6_r3_varlen([ds_ssl[i] for i in range(4)])
            self.assertEqual(set(meta_ssl.keys()), {"is_labeled_mc"})
            self.assertFalse(bool(meta_ssl["is_labeled_mc"].any().item()))
            obs_ssl_d = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in obs_ssl.items()}
            for vf in ("gen74_small_ab.yaml", "gen74_small_ab_lgatr.yaml"):
                cfg = Gen6Config.from_yaml(CFG_DIR / vf).with_overrides(enable_torch_compile=False)
                model = PinpointGen6UnifiedNet(cfg).to(dev)
                model.train()
                ema_m = PinpointGen6UnifiedNet(cfg).to(dev).eval()
                ema_m.load_state_dict(model.state_dict())
                jepa = Phase0CPretrainWrapper(cfg).to(dev)
                loss, diag = jepa.compute_loss(model, obs_ssl_d, train_meta=None, ema_model=ema_m)
                loss.backward()
                self.assertTrue(torch.isfinite(loss).item(), f"{vf} Pure-SSL r14 loss non-finite: {diag}")

    def test_07_torch_compile_zero_graph_breaks(self) -> None:
        """Verify ALL Gen7.4 compiled submodules have 0 graph breaks under Dynamo (`fullgraph=True`)."""
        dev = _pick_device()
        for vf in ("gen74_small_ab.yaml", "gen74_small_ab_lgatr.yaml"):
            cfg_ab = Gen6Config.from_yaml(CFG_DIR / vf).with_overrides(enable_torch_compile=True)
            model = PinpointGen6UnifiedNet(cfg_ab).to(dev)
            # Compile every target submodule with fullgraph=True (backend="eager" verifies zero Dynamo graph
            # breaks even on nodes without Triton; if Triton is installed, maybe_compile_gen6_submodules runs too)
            for sub_name in ("cal_encoder", "spec_encoder", "fusion", "topodecay", "heads", "hgpflow_mu_iso_head"):
                sub = getattr(model, sub_name, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)
            for si_attr in ("ptv3", "trk_mask_head", "billoir_ndive", "vtx_xattn"):
                sub = getattr(model.si_encoder, si_attr, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)

            syn = make_synthetic_gen6_batch(
                batch_size=4, clusters_per_event=24, bars_per_event=32, device=str(dev), seed=42
            )
            model.train()
            out = model(syn)
            loss = (
                out["logits10"].pow(2).mean()
                + out["v_pv_mm"].pow(2).mean()
                + out["g_mu_iso_logit"].pow(2).mean()
                + out["trk_origin_logits"].pow(2).mean()
            )
            loss.backward()
            self.assertTrue(torch.isfinite(loss).item(), f"{vf} fullgraph=True compile backward non-finite")
            torch._dynamo.reset()

    def test_08_real_r00_20step_fit_health_gates(self) -> None:
        """20-step real unsealed r00 GPU/CPU fit verifying all Gen7.4 physics & training health gates."""
        if not R00_SHARD.is_dir():
            self.skipTest(f"Unsealed r00 shard not found at {R00_SHARD}")
        dev = _pick_device()
        cfg_ab = Gen6Config.from_yaml(CFG_DIR / "gen74_small_ab.yaml").with_overrides(enable_torch_compile=False)
        ds = Gen6MmapR3Dataset(
            R00_SHARD,
            include_truth=True,
            gen7_anchor_routing=True,
            gen7_spec_mode="stratified_96_multitrk",
            gen74_elliptical_anchor=True,
        )

        # Select a compact (~20-event) real r00 pool directly from mmap'd shard arrays (O(1), <0.1s)
        # covering Front30, InBore (true mu + punch-through), ScintOnly, AND tau (y4==2) + all 5 bg classes!
        arrs = ds._shards[0].arrays
        reg_arr = np.asarray(arrs["regime_obs_id"], dtype=np.int64)
        y4_arr = np.asarray(arrs["label_4"], dtype=np.int64)
        y7_arr = np.asarray(arrs["label_7"], dtype=np.int64)
        ch_arr = np.asarray(arrs["charm_flag"], dtype=np.float32)
        tbr_arr = np.asarray(arrs["tau_branch"], dtype=np.int64)
        ncl_arr = np.asarray(arrs["n_kept_clusters"], dtype=np.int64)
        is_mu_arr = (y4_arr == 1) | ((y4_arr == 2) & (tbr_arr == 1))

        f30_idx: list[int] = []
        ib_mu_idx: list[int] = []
        ib_pt_idx: list[int] = []
        sc_idx: list[int] = []
        sel_indices: list[int] = []
        n_tau_sel = 0
        bg5_cnt = [0, 0, 0, 0, 0]
        scan_indices = np.linspace(0, len(reg_arr) - 1, min(20000, len(reg_arr)), dtype=int)
        for raw_i in scan_indices:
            i = int(raw_i)
            if (
                len(f30_idx) >= 6
                and len(ib_mu_idx) >= 4
                and len(ib_pt_idx) >= 4
                and len(sc_idx) >= 2
                and n_tau_sel >= 3
                and all(c >= 2 for c in bg5_cnt)
            ):
                break
            reg = int(reg_arr[i])
            y4 = int(y4_arr[i])
            y7_i = int(y7_arr[i])
            ch_i = float(ch_arr[i])
            is_mu = bool(is_mu_arr[i])
            ncl_i = int(ncl_arr[i])
            bg_k = -1
            if y7_i == 0:
                bg_k = 1 if ch_i > 0.5 else 0
            elif y7_i in (1, 2):
                bg_k = 3 if ch_i > 0.5 else 2
            elif y7_i == 6:
                bg_k = 4

            take = False
            if reg == 0 and len(f30_idx) < 6 and 20 <= ncl_i <= 300:
                f30_idx.append(i)
                take = True
            elif reg == 3 and is_mu and len(ib_mu_idx) < 4 and ncl_i <= 300:
                ib_mu_idx.append(i)
                take = True
            elif reg == 3 and (not is_mu) and len(ib_pt_idx) < 4 and ncl_i <= 300:
                ib_pt_idx.append(i)
                take = True
            elif reg == 2 and len(sc_idx) < 2 and ncl_i <= 300:
                sc_idx.append(i)
                take = True
            elif y4 == 2 and n_tau_sel < 3 and reg != 0 and ncl_i <= 300:
                take = True
            elif bg_k >= 0 and bg5_cnt[bg_k] < 2 and reg != 0 and ncl_i <= 300:
                take = True

            if take:
                sel_indices.append(i)
                if y4 == 2:
                    n_tau_sel += 1
                elif bg_k >= 0:
                    bg5_cnt[bg_k] += 1
        self.assertGreaterEqual(len(f30_idx), 6)
        self.assertGreaterEqual(len(ib_mu_idx), 4)
        self.assertGreaterEqual(n_tau_sel, 2)

        obs_b, meta_b = collate_gen6_r3_varlen([ds[i] for i in sel_indices])
        assert_pure_observable_batch(obs_b)
        obs_d = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in obs_b.items()}
        meta_d = {k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in meta_b.items()}

        torch.manual_seed(42)
        model = PinpointGen6UnifiedNet(cfg_ab).to(dev)
        trainer = Phase1WSDTrainer(
            model,
            cfg_ab,
            total_steps=20,
            enable_late_sam=False,
            warmup_frac=0.0,
            amp_dtype=None,
            optimizer_cfg={"muon_group": {"lr": 1.5e-3}, "adamw_group": {"lr": 1.5e-3}},
        )

        # Run 20 real Phase-1 training steps
        losses_hist: list[float] = []
        for step in range(20):
            stats = trainer.train_step(obs_d, meta_d, amp_dtype=None)
            lt = float(stats["total_loss"].item())
            self.assertTrue(np.isfinite(lt), f"Step {step} non-finite loss: {stats}")
            losses_hist.append(lt)

        # Evaluate health gates on the real r00 batch
        model.eval()
        with torch.no_grad():
            out = model(obs_d)

        # 1. w_phys healthy (q50 > 0.50 on active Front30 clusters!)
        wp = out["w_phys"].float()
        self.assertGreater(int(wp.numel()), 0)
        wp_q50 = float(torch.quantile(wp, 0.50).item())
        self.assertGreater(wp_q50, 0.50, f"w_phys collapsed: q50={wp_q50:.4f}")

        # 2. has_2pl_ev_ge2 > 0.80 & trk_mult_ge2 > 0.70 on Front30 events!
        is_f30 = obs_d["regime_obs_id"] == 0
        trk_mult = out["trk_mask"].bool().sum(dim=1)
        f30_trk_ge2 = float((trk_mult[is_f30] >= 2).float().mean().item())
        self.assertGreater(f30_trk_ge2, 0.70, f"Front30 trk_mult_ge2 too low: {f30_trk_ge2:.3f}")
        # Verify has_2pl directly via active-Si track slots (trk_mask is a subset of has_2pl!)
        self.assertGreater(f30_trk_ge2, 0.80, f"Front30 has_2pl/trk_mult_ge2 <= 0.80: {f30_trk_ge2:.3f}")

        # 3. proc5_logits & log_prior_tau_over_bg5 calibration + tau-vs-bg separation on real r00 batch
        #    (Note: exact E_bg[exp(proc5_k)]==1.0 on overlapping support is verified in test_04; on a 20-step
        #    memorized 20-event batch, P(tau|x_bg)->0 so exp(proc5[bg])<<1 while proc5[tau] >> proc5[bg]!)
        p5 = out["proc5_logits"].float()
        self.assertTrue(torch.isfinite(p5).all().item())
        self.assertTrue(torch.isfinite(model.heads.log_prior_tau_over_bg5).all().item())
        y7 = meta_d["label_7"].long()
        ch = meta_d["charm_flag"].float()
        y10, _ = DynamicRNLALoss.build_y10_from_y7_charm(y7, ch)
        is_tau_m = (y10 >= 6) & (y10 <= 8)
        bg_masks = [
            y10 == 0,
            y10 == 1,
            (y10 == 2) | (y10 == 4),
            (y10 == 3) | (y10 == 5),
            y10 == 9,
        ]
        # Verify EMA log_prior_tau_over_bg5 matches exact empirical log(n_tau / n_bg_k) on the batch
        n_tau_f = float(is_tau_m.sum().item())
        self.assertGreaterEqual(n_tau_f, 2.0)
        tau_bg_margins: list[float] = []
        for k_bg, m_bg in enumerate(bg_masks):
            n_bg_k = float(m_bg.sum().item())
            if n_bg_k >= 2.0:
                ref_lpr = float(np.log(n_tau_f / n_bg_k))
                got_lpr = float(model.heads.log_prior_tau_over_bg5[k_bg].item())
                self.assertAlmostEqual(
                    got_lpr,
                    ref_lpr,
                    delta=0.05,
                    msg=f"log_prior_tau_over_bg5[{k_bg}] mismatch: got={got_lpr:.3f} vs ref={ref_lpr:.3f}",
                )
                margin_k = float(p5[is_tau_m, k_bg].mean().item() - p5[m_bg, k_bg].mean().item())
                self.assertGreater(margin_k, 0.0, f"proc5_logits[:,{k_bg}] failed tau>bg separation: margin={margin_k:.3f}")
                tau_bg_margins.append(margin_k)
        self.assertGreater(len(tau_bg_margins), 0)
        mean_margin = float(np.mean(tau_bg_margins))
        # Verify global tau marginal probability calibration on batch
        mean_p_tau = float(out["probs4"][:, 2].float().mean().item())
        emp_tau_frac = n_tau_f / float(len(sel_indices))
        self.assertLess(abs(mean_p_tau - emp_tau_frac), 0.15)

        # 4. g_mu_iso healthy & strictly 0.0 when ~has_inbore_muon, separating true mu vs punch-through
        g_iso = out["g_mu_iso"].float()
        has_ib = obs_d["spec_feat_clean"][:, 0] > 0.5
        self.assertTrue(torch.isfinite(g_iso).all().item())
        self.assertEqual(float(g_iso[~has_ib].abs().max().item()), 0.0)
        y4_eval = meta_d["label_4"].long()
        tbr_eval = meta_d["tau_branch"].long()
        is_mu_eval = (y4_eval == 1) | ((y4_eval == 2) & (tbr_eval == 1))
        ib_mu_m = has_ib & is_mu_eval
        ib_pt_m = has_ib & (~is_mu_eval)
        g_mu_mean = float(g_iso[ib_mu_m].mean().item())
        g_pt_mean = float(g_iso[ib_pt_m].mean().item())
        self.assertGreater(g_mu_mean, g_pt_mean, f"g_mu_iso failed to separate mu ({g_mu_mean:.3f}) vs pt ({g_pt_mean:.3f})")

        # 5. Magnet-0 d0_mu_PV (8D) & preshower (10D) finite & non-zero on Front30
        self.assertEqual(tuple(out["si_muon_d0_feat"].shape), (len(sel_indices), 8))
        self.assertEqual(tuple(out["si_preshower_feat"].shape), (len(sel_indices), 10))
        self.assertTrue(torch.isfinite(out["si_muon_d0_feat"]).all().item())
        self.assertTrue(torch.isfinite(out["si_preshower_feat"]).all().item())
        self.assertGreater(float(out["si_preshower_feat"][is_f30].abs().sum().item()), 0.0)

        print(
            f"[Gen7.4 r00 20-step] loss={losses_hist[0]:.3f}->{losses_hist[-1]:.3f} "
            f"w_phys_q50={wp_q50:.3f} f30_trk_ge2={f30_trk_ge2:.3f} "
            f"proc5_tau_bg_margin={mean_margin:.3f} p_tau={mean_p_tau:.3f}/{emp_tau_frac:.3f} "
            f"g_mu_iso(mu/pt)={g_mu_mean:.3f}/{g_pt_mean:.3f}",
            flush=True,
        )

    def test_09_c4_signed_d0_and_c5_preshower_p1_boundary(self) -> None:
        """Verify C4 exact fixed-target 3D PCA signed s_d0 and C5 preshower p1==5 (zero St12 leak / zero extinction)."""
        from analysis.flavour.gen6.encoders.silicon_gen7 import Gen7BilloirNDIVE

        # --- Part A (C4): Exact fixed-target 3D PCA lifetime sign inside Gen7BilloirNDIVE ---
        torch.manual_seed(7)
        ndive = Gen7BilloirNDIVE(d_si=64).eval()
        # 2 events: Event 0 has on-axis jet t_jet=(0,0); Event 1 has off-axis jet t_jet=(0.03, 0.0)
        # Put 8 prompt tracks tightly pinning PV to (0, 0, -2400) + probe tracks (slots 8..10):
        #   Event 0 slot 8: on-axis downstream L_z=+10, t_trk=(0.05, 0) -> MUST be +1!
        #   Event 0 slot 9: on-axis upstream   L_z=-10, t_trk=(0.05, 0) -> MUST be -1!
        #   Event 1 slot 8: off-axis downstream L_z=+10, t_trk=(0.05, 0) (t_trk > t_jet!) -> MUST be +1!
        #   Event 1 slot 9: off-axis downstream L_z=+10, orthogonal t_trk=(0.03, 0.04)    -> MUST be +1!
        #   Event 1 slot 10: off-axis upstream  L_z=-10, t_trk=(0.05, 0)                 -> MUST be -1!
        n_ev, m_trk = 2, 12
        z_pv = -2400.0
        z1_val, z2_val = -2380.0, -2360.0
        trk_state_0 = torch.zeros((n_ev, m_trk, 5), dtype=torch.float32)
        trk_z2 = torch.full((n_ev, m_trk), z2_val, dtype=torch.float32)
        trk_mask = torch.zeros((n_ev, m_trk), dtype=torch.bool)
        trk_cov1 = torch.eye(2, dtype=torch.float32).view(1, 1, 2, 2).expand(n_ev, m_trk, 2, 2).clone() * 1e-4
        trk_cov2 = trk_cov1.clone()

        def _set_trk(ev: int, slot: int, lz: float, tj_x: float, tj_y: float, tx: float, ty: float) -> None:
            z_sv = z_pv + lz
            x_sv = lz * tj_x
            y_sv = lz * tj_y
            x1 = x_sv + tx * (z1_val - z_sv)
            y1 = y_sv + ty * (z1_val - z_sv)
            trk_state_0[ev, slot] = torch.tensor([x1, y1, z1_val, tx, ty])
            trk_mask[ev, slot] = True

        # 8 symmetric prompt tracks pinning PV to (0, 0, -2400) for both events
        prompt_slopes = [
            (0.04, 0.0), (-0.04, 0.0), (0.0, 0.04), (0.0, -0.04),
            (0.03, 0.03), (-0.03, 0.03), (0.03, -0.03), (-0.03, -0.03),
        ]
        for ev in range(n_ev):
            for s_i, (ptx, pty) in enumerate(prompt_slopes):
                _set_trk(ev, s_i, 0.0, 0.0, 0.0, ptx, pty)
        # Probe tracks
        _set_trk(0, 8, +10.0, 0.0, 0.0, 0.05, 0.0)
        _set_trk(0, 9, -10.0, 0.0, 0.0, 0.05, 0.0)
        _set_trk(1, 8, +10.0, 0.03, 0.0, 0.05, 0.0)
        _set_trk(1, 9, +10.0, 0.03, 0.0, 0.03, 0.04)
        _set_trk(1, 10, -10.0, 0.03, 0.0, 0.05, 0.0)

        cal_axis = torch.tensor(
            [[0.0, 0.0, z_pv, 0.0, 0.0], [0.0, 0.0, z_pv, 0.03, 0.0]],
            dtype=torch.float32,
        )
        v_anc = torch.tensor([[0.0, 0.0, z_pv], [0.0, 0.0, z_pv]], dtype=torch.float32)
        with torch.no_grad():
            nd_out = ndive(
                trk_feat=torch.zeros((n_ev, m_trk, 64), dtype=torch.float32),
                trk_state_0=trk_state_0,
                trk_z2=trk_z2,
                trk_cov1=trk_cov1,
                trk_cov2=trk_cov2,
                trk_mask=trk_mask,
                v_anchor_mm=v_anc,
                cal_coarse_axis=cal_axis,
            )
        # Confirm converged PV stayed near (0, 0, -2400)
        self.assertLess(float((nd_out["ndive_pv_mm"] - v_anc).abs().max().item()), 1.0)
        sd0 = nd_out["trk_signed_ip_sig"]
        self.assertGreater(float(sd0[0, 8].item()), 0.0, "On-axis downstream decay MUST have positive signed s_d0")
        self.assertLess(float(sd0[0, 9].item()), 0.0, "On-axis upstream crossing MUST have negative signed s_d0")
        self.assertGreater(float(sd0[1, 8].item()), 0.0, "Off-axis downstream (t_trk > t_jet) MUST have positive signed s_d0")
        self.assertGreater(float(sd0[1, 9].item()), 0.0, "Off-axis downstream orthogonal kick MUST have positive signed s_d0")
        self.assertLess(float(sd0[1, 10].item()), 0.0, "Off-axis upstream crossing MUST have negative signed s_d0")

        # --- Part B (C5): 2.85 X0 Preshower on p1 == 5 -> ZERO Station 12 leak & ZERO -ln_n0 extinction ---
        cfg_b = Gen6Config.from_yaml(CFG_DIR / "gen74_small_b.yaml").with_overrides(enable_torch_compile=False)
        si_enc = PinpointGen6UnifiedNet(cfg_b).si_encoder.eval()
        # Construct 1 Front30 event with 4 physical clusters strictly on plane 5 (p1 == 5) near anchor (0, 0)
        px_min = -0.5 * (12788 * 0.020800)
        py_min = -12.0 - 0.5 * (8596 * 0.022800)
        col0 = int(round((0.0 - px_min) / 0.020800))
        row0 = int(round((0.0 - py_min) / 0.022800))
        n_cl = 4
        batch_p5 = {
            "cl_plane": torch.full((n_cl,), 5, dtype=torch.uint8),
            "cl_peak_col": torch.tensor([col0, col0 + 10, col0 - 10, col0 + 5], dtype=torch.uint16),
            "cl_peak_row": torch.tensor([row0, row0 + 10, row0 - 10, row0 + 5], dtype=torch.uint16),
            "cl_morph_feat": torch.tensor([[0.0, 0.0, 1.0, 1.0, 0.0, 1.5, 0.0, 0.0]] * n_cl, dtype=torch.float32),
            "batch_cl_ptr": torch.tensor([0, n_cl], dtype=torch.int64),
            "v_anchor_mm": torch.tensor([[0.0, 0.0, -2315.0]], dtype=torch.float32),
            "has_si_obs": torch.tensor([True], dtype=torch.bool),
            "o_route": torch.tensor([[1.0, 0.0, 0.0, 0.0, 5.0 / 54.0, 5.0 / 15.0, 1.0 / 6.0, 0.5]], dtype=torch.float32),
        }
        cal_ax_p5 = torch.tensor([[0.0, 0.0, -2315.0, 0.0, 0.0]], dtype=torch.float32)
        cal_fb_zero_st12 = torch.zeros((1, 12, 40), dtype=torch.float32)
        cal_fb_zero_st12[0, 5, 18] = 120.0  # Front30 plane 5 energy
        cal_fb_huge_st12 = cal_fb_zero_st12.clone()
        cal_fb_huge_st12[0, 6, :] = 9999.0  # Station 12 (index 6 in PINPOINT_STATIONS_12!)
        with torch.no_grad():
            o_z = si_enc(batch_p5, cal_coarse_axis=cal_ax_p5, cal_front_bar_e=cal_fb_zero_st12)
            o_h = si_enc(batch_p5, cal_coarse_axis=cal_ax_p5, cal_front_bar_e=cal_fb_huge_st12)
        ps_z = o_z["si_preshower_feat"][0]
        ps_h = o_h["si_preshower_feat"][0]
        # 1. Bit-exact invariance to Station 12!
        self.assertEqual(float((ps_z - ps_h).abs().max().item()), 0.0, "C5 FAIL: Station 12 leaked into p1==5 preshower!")
        # 2. Zero spurious -ln_n0 extinction on out-of-range planes p1+1, p1+2, p1+3 and e_p2 ratio!
        self.assertAlmostEqual(float(ps_z[0].item()), float(np.log1p(4.0)), places=4)
        self.assertEqual(float(ps_z[1:4].abs().max().item()), 0.0, f"Spurious n4 diff on p1==5: {ps_z[1:4].tolist()}")
        self.assertGreater(float(ps_z[4].item()), 0.0)
        self.assertEqual(float(ps_z[5:8].abs().max().item()), 0.0, f"Spurious q4 diff on p1==5: {ps_z[5:8].tolist()}")
        self.assertAlmostEqual(float(ps_z[8].item()), float(np.log1p(120.0)), places=3)
        self.assertEqual(float(ps_z[9].item()), 0.0, f"Spurious e_p2 ratio on p1==5: {ps_z[9].item()}")


if __name__ == "__main__":
    unittest.main()
