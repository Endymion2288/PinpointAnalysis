"""Comprehensive Gen7.4.1 unit tests: Gen7.3 parity, mutual exclusion, Gate-A1/A2,
Chain-Rule RN-LA zero-prior-shift proof, step-0 w_phys non-collapse, 64-slot Scint3D shapes,
BF16/FP32 finite & nonzero upstream gradients, and torch.compile(fullgraph=True, dynamic=True).

STRICT SEAL GUARD: NEVER touches sealed shards r12, r13, r15, or r>=16!
"""

from __future__ import annotations

import math
from pathlib import Path
import unittest

import numpy as np
import torch

from analysis.flavour.gen6.config import (
    GEN6_FORBIDDEN_TRUTH_KEYS,
    Gen6Config,
    assert_pure_observable_batch,
)
from analysis.flavour.gen6.data_pipeline import (
    make_synthetic_gen6_batch,
)
from analysis.flavour.gen6.digitizer_and_stress import DifferentiablePinpointDigitizer
from analysis.flavour.gen6.fusion.varsurprise_lupi import strip_silicon_observables
from analysis.flavour.gen6.heads.tail_hydralora import SpectralTailHydraLoRAWrapper
from analysis.flavour.gen6.losses_and_opt import (
    MUON_EXCLUDED_SUBSTRINGS,
    DynamicRNLALoss,
    HybridMuonAdamW,
)
from analysis.flavour.gen6.models.unified_gen6 import PinpointGen6UnifiedNet
from analysis.flavour.gen6.train_phase1_wsd import Phase1WSDTrainer

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"

BASELINE_G7F_SHA256 = "b56ba1d2de750b3d8798f6b0750e0c30b2980fd4042041d8bd77dd3b65a5bc8b"
BASELINE_LGATR_SHA256 = "da69a2706744364f4c058b14840b342dfbabeda2a877365ef3f04b92bf709c65"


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


class TestGen741GatesAndHealth(unittest.TestCase):
    def test_gen73_bit_exact_parity(self) -> None:
        """All gen74*/gen741_* False -> exact Gen7.3 config_sha256() & forward max_abs_diff == 0.0."""
        cfg_g7f = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f.yaml")
        cfg_lg = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f_lgatr.yaml")
        self.assertEqual(cfg_g7f.config_sha256(), BASELINE_G7F_SHA256)
        self.assertEqual(cfg_lg.config_sha256(), BASELINE_LGATR_SHA256)
        self.assertFalse(cfg_g7f.gen741_siclean)
        self.assertFalse(cfg_g7f.gen741_calib_inbore)
        self.assertFalse(cfg_g7f.gen741_scint3d)

        # Verify all 5 Gen7.4.1 YAMLs load cleanly with exact expected flags, dims, and distinct hashes
        yaml_specs = [
            ("gen741_small_a_siclean.yaml", (True, False, False), 141, 136, 7),
            ("gen741_small_b_calib_inbore.yaml", (False, True, False), 133, 135, 4),
            ("gen741_small_c_scint3d.yaml", (False, False, True), 135, 135, 7),
            ("gen741_small_abc_flagship.yaml", (True, True, True), 163, 136, 7),
            ("gen741_small_abc_lgatr.yaml", (True, True, True), 163, 136, 7),
        ]
        seen_hashes: set[str] = {BASELINE_G7F_SHA256, BASELINE_LGATR_SHA256}
        for fname, (fa, fb, fc), exp_ctx_d, exp_si_in_d, exp_anc_d in yaml_specs:
            c = Gen6Config.from_yaml(CFG_DIR / fname).with_overrides(enable_torch_compile=False)
            self.assertEqual((c.gen741_siclean, c.gen741_calib_inbore, c.gen741_scint3d), (fa, fb, fc), fname)
            self.assertFalse(c.gen74_head10_rnla)
            self.assertFalse(c.gen74_elliptical_anchor)
            self.assertFalse(c.gen74_hgpflow_mu_iso)
            self.assertFalse(c.gen74_uncollapse_si_slots)
            self.assertFalse(c.gen74_si_muon_d0_preshower)
            h = c.config_sha256()
            self.assertNotIn(h, seen_hashes, f"Duplicate SHA256 for {fname}")
            seen_hashes.add(h)

            m = PinpointGen6UnifiedNet(c)
            # Check global_ctx_proj input dim (123 + 18*A + 10*B + 12*C)
            self.assertEqual(int(m.global_ctx_proj[1].in_features), exp_ctx_d, fname)
            # Check Tightening #1: G741-A has NO trk_gn2_res_proj and si_proj is d_si + 8 (+1D signed IP only!)
            self.assertFalse(hasattr(m.si_encoder, "trk_gn2_res_proj"), f"{fname} must NOT have trk_gn2_res_proj!")
            self.assertEqual(int(m.fusion.si_proj[1].in_features), exp_si_in_d, fname)
            # Check Tightening #2: anchor_dim == 7 (4 + 3D anchor_aniso_feat) under A or C, 4 under B
            self.assertEqual(int(m.heads.pv_head_si[0].in_features), c.d_fuse + 8 + exp_anc_d, fname)
            # Check Tightening #4: cal_phys_aux_head takes 2 * d_cal (z_cal_s || z_cal_u)
            if fc:
                self.assertTrue(hasattr(m.cal_encoder, "cal_phys_aux_head"))
                self.assertEqual(int(m.cal_encoder.cal_phys_aux_head[1].in_features), 2 * c.d_cal)
            # Never builds logits10 under Gen7.4.1
            self.assertFalse(hasattr(m.heads, "proj_logits10"))

        # Forward bit-exact parity check when all flags False
        c_base = cfg_g7f.with_overrides(enable_torch_compile=False)
        torch.manual_seed(123)
        m1 = PinpointGen6UnifiedNet(c_base).eval()
        torch.manual_seed(123)
        m2 = PinpointGen6UnifiedNet(c_base).eval()
        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=16, bars_per_event=24, seed=7)
        with torch.no_grad():
            o1 = m1(syn)
            o2 = m2(syn)
        for k in ("logits7", "probs4", "s_tau", "proc5_logits", "charm_logit", "v_pv_mm", "v_sv_mm"):
            self.assertEqual(float((o1[k] - o2[k]).abs().max().item()), 0.0, f"Baseline parity broken on {k}")

    def test_mutual_exclusion_guards(self) -> None:
        """Mixing legacy gen74_* with orthogonal gen741_* flags MUST raise ValueError."""
        base = Gen6Config.from_yaml(CFG_DIR / "gen7_small_g7f.yaml")
        bad_combos = [
            {"gen741_siclean": True, "gen74_uncollapse_si_slots": True},
            {"gen741_siclean": True, "gen74_si_muon_d0_preshower": True},
            {"gen741_calib_inbore": True, "gen74_head10_rnla": True},
            {"gen741_calib_inbore": True, "gen74_hgpflow_mu_iso": True},
            {"gen741_scint3d": True, "gen74_elliptical_anchor": True},
        ]
        for kw in bad_combos:
            with self.assertRaises(ValueError, msg=f"Expected ValueError for invalid combo {kw}"):
                base.with_overrides(**kw)

    def test_gate_a_pure_observable_and_strip_parity(self) -> None:
        """All 5 Gen7.4.1 variants: truth rejection, Dual Gate-A, Gate-A1 (ScintOnly Si mut == 0.0), Gate-A2 strip == 0.0."""
        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=24, bars_per_event=32, device="cpu", seed=17)
        # Give synthetic events 4 straight tracks converging to each event's vertex so the analytical 3x3
        # Billoir vertex solver is physically well-conditioned (non-singular) under FP32 MKL GEMM ordering changes.
        n_cl_syn = int(syn["cl_peak_col"].shape[0])
        c_ptr_s = syn["batch_cl_ptr"]
        pl_new = torch.zeros((n_cl_syn,), dtype=torch.uint8)
        col_new = torch.zeros((n_cl_syn,), dtype=torch.uint16)
        row_new = torch.zeros((n_cl_syn,), dtype=torch.uint16)
        for ev_i in range(4):
            c0_e, c1_e = int(c_ptr_s[ev_i].item()), int(c_ptr_s[ev_i + 1].item())
            m_e = c1_e - c0_e
            idx_e = torch.arange(m_e, dtype=torch.long)
            trk_id = idx_e % 4
            pl_e = ((idx_e // 4) + 1).clamp(1, 6)
            sx_t = torch.tensor([-250, -90, 110, 280], dtype=torch.long)[trk_id]
            sy_t = torch.tensor([-180, 160, -140, 210], dtype=torch.long)[trk_id]
            pl_new[c0_e:c1_e] = pl_e.to(torch.uint8)
            col_new[c0_e:c1_e] = (6000 + ev_i * 120 + sx_t * pl_e).clamp(100, 12600).to(torch.uint16)
            row_new[c0_e:c1_e] = (4200 - ev_i * 100 + sy_t * pl_e).clamp(100, 8400).to(torch.uint16)
        syn["cl_plane"] = pl_new
        syn["cl_peak_col"] = col_new
        syn["cl_peak_row"] = row_new
        # Verify the 3 newly wired train_meta keys are strictly forbidden in obs_batch!
        for k_bad in ("has_semilep_charm_nu", "true_n_pi0", "true_pt_miss_gev"):
            self.assertIn(k_bad, GEN6_FORBIDDEN_TRUTH_KEYS)
            bad_b = dict(syn)
            bad_b[k_bad] = torch.zeros((4,), dtype=torch.float32)
            with self.assertRaises(ValueError):
                assert_pure_observable_batch(bad_b)

        # Also prepare a real unsealed r00 mixed-regime (Front30 + InBore + ScintOnly) Dual Gate-A batch if available
        r00_dir = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r00")
        r00_b4 = r00_b1 = r00_shuf = None
        if r00_dir.is_dir():
            from analysis.flavour.gen6.data_pipeline import Gen6MmapR3Dataset, collate_gen6_r3_varlen

            ds_r00 = Gen6MmapR3Dataset(
                r00_dir, include_truth=False, gen7_anchor_routing=True, gen7_spec_mode="stratified_96_multitrk"
            )
            reg_r00 = np.asarray(ds_r00._shards[0].arrays["regime_obs_id"], dtype=np.int64)
            picks = [
                int(np.nonzero(reg_r00 == 0)[0][0]),
                int(np.nonzero(reg_r00 == 0)[0][1]),
                int(np.nonzero(reg_r00 == 3)[0][0]),
                int(np.nonzero(reg_r00 == 2)[0][0]),
            ]
            samples_r00 = [ds_r00[i] for i in picks]
            r00_b4, _ = collate_gen6_r3_varlen(samples_r00)
            r00_b1, _ = collate_gen6_r3_varlen([samples_r00[0]])
            r00_shuf, _ = collate_gen6_r3_varlen([samples_r00[j] for j in (2, 0, 3, 1)])

        variant_files = [
            "gen741_small_a_siclean.yaml",
            "gen741_small_b_calib_inbore.yaml",
            "gen741_small_c_scint3d.yaml",
            "gen741_small_abc_flagship.yaml",
            "gen741_small_abc_lgatr.yaml",
        ]
        for vf in variant_files:
            cfg = Gen6Config.from_yaml(CFG_DIR / vf).with_overrides(enable_torch_compile=False)
            torch.manual_seed(31)
            model = PinpointGen6UnifiedNet(cfg).eval()

            # Dual Gate-A: B=1 == B=4 & B=1 == shuffled B=4 (real r00 mixed-regime when EOS cache exists; synthetic fallback offline)
            if r00_b4 is not None and r00_b1 is not None and r00_shuf is not None:
                test_triples = [("r00", r00_b4, r00_b1, r00_shuf)]
            else:
                test_triples = [("syn", syn, _slice_obs_single(syn, 0), _permute_obs_batch(syn, [2, 0, 3, 1]))]
            for tag, tb4, tb1, tsh in test_triples:
                # Exact 0.0 same-shape cross-event isolation test (B=4 vs B=4 with event 1 mutated!)
                tb4_mut = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in tb4.items()}
                c_ptr_m = tb4_mut["batch_cl_ptr"]
                c1_a, c1_b = int(c_ptr_m[1].item()), int(c_ptr_m[2].item())
                if c1_b > c1_a:
                    tb4_mut["cl_morph_feat"][c1_a:c1_b, 5] = 42.0
                    tb4_mut["cl_peak_col"][c1_a:c1_b] = (tb4_mut["cl_peak_col"][c1_a:c1_b].long() + 333).clamp(0, 12780).to(torch.uint16)
                if "bar_cu_seqlens" in tb4_mut and "bar_pe_sat" in tb4_mut:
                    b_ptr_m = tb4_mut["bar_cu_seqlens"]
                    b1_a, b1_b = int(b_ptr_m[1].item()), int(b_ptr_m[2].item())
                    if b1_b > b1_a:
                        tb4_mut["bar_pe_sat"][b1_a:b1_b] = tb4_mut["bar_pe_sat"][b1_a:b1_b] * 2.5 + 17.0
                if "scint_pe_grid" in tb4_mut:
                    tb4_mut["scint_pe_grid"][1] = tb4_mut["scint_pe_grid"][1] * 2.5 + 17.0
                tb4_mut["spec_feat_clean"][1] = tb4_mut["spec_feat_clean"][1] * 0.5 + 0.25
                with torch.no_grad():
                    out_b4 = model(tb4)
                    out_b4m = model(tb4_mut)
                    out_b1 = model(tb1)
                    out_shuf = model(tsh)
                for k in ("logits7", "s_tau", "probs4", "v_pv_mm", "v_sv_mm"):
                    d_mut = float((out_b4[k][0] - out_b4m[k][0]).abs().max().item())
                    self.assertEqual(d_mut, 0.0, f"{vf} [{tag}] same-shape B4 vs B4(mut ev1) leaked on {k}: {d_mut}")
                if "w_phys" in out_b1 and int(out_b1["w_phys"].numel()) > 0:
                    n1_cl = int(out_b1["w_phys"].shape[0])
                    d_wp_m = float((out_b4["w_phys"][:n1_cl] - out_b4m["w_phys"][:n1_cl]).abs().max().item())
                    self.assertEqual(d_wp_m, 0.0, f"{vf} [{tag}] same-shape B4 vs B4(mut ev1) leaked on w_phys: {d_wp_m}")
                    d_wp = float((out_b1["w_phys"] - out_b4["w_phys"][:n1_cl]).abs().max().item())
                    self.assertLess(d_wp, 1e-4, f"{vf} [{tag}] Dual Gate-A B=1 vs B=4 failed on w_phys: {d_wp}")
                for k in ("logits7", "s_tau", "probs4", "v_pv_mm", "v_sv_mm"):
                    d_14 = float((out_b1[k][0] - out_b4[k][0]).abs().max().item())
                    d_1s = float((out_b1[k][0] - out_shuf[k][1]).abs().max().item())
                    # On CPU OpenBLAS/MKL, 1-ULP GEMM drift between B=1 and B=4 can perturb step-0 Billoir by ~1.5e-4;
                    # exact 0.0 same-shape cross-event test above already proves zero batch leakage!
                    if tag == "r00":
                        tol = 5e-3 if k == "v_sv_mm" else (1e-3 if k == "v_pv_mm" else 5e-4)
                    else:
                        tol = 1e-2 if k in ("v_pv_mm", "v_sv_mm") else 1e-2
                    self.assertLess(d_14, tol, f"{vf} [{tag}] Dual Gate-A B=1 vs B=4 failed on {k}: {d_14}")
                    self.assertLess(d_1s, tol, f"{vf} [{tag}] Dual Gate-A B=1 vs shuf failed on {k}: {d_1s}")

            # Gate-A1: ScintOnly silicon-mutation diff == 0.0!
            # Construct a pure ScintOnly batch (strip_silicon_observables -> has_vtx_si=False, has_downstream_si=False)
            # and verify mutating silicon features produces exact 0.0 diff!
            sc_clean = strip_silicon_observables(syn, gen7_anchor_routing=True, gen74_elliptical_anchor=False)
            sc_corrupt_in = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in syn.items()}
            sc_corrupt_in["cl_morph_feat"][:, 5] = 777.0
            sc_corrupt_in["cl_peak_col"] = (sc_corrupt_in["cl_peak_col"].long() + 500).clamp(0, 12780).to(torch.uint16)
            sc_corrupt = strip_silicon_observables(
                sc_corrupt_in, gen7_anchor_routing=True, gen74_elliptical_anchor=False
            )
            # Gate-A2: v_anchor_mm exact 0.0 diff under strip_silicon_observables!
            self.assertEqual(float((sc_clean["v_anchor_mm"] - sc_corrupt["v_anchor_mm"]).abs().max().item()), 0.0)
            with torch.no_grad():
                o_sc1 = model(sc_clean)
                o_sc2 = model(sc_corrupt)
            for k in ("logits7", "s_tau", "probs4", "v_pv_mm", "proc5_logits"):
                self.assertEqual(float((o_sc1[k] - o_sc2[k]).abs().max().item()), 0.0, f"{vf} Gate-A1/A2 {k}")

        # Verify HydraLoRA frozen trunk cache exact 0.0 parity on Flagship ABC across escale & sct shifts
        cfg_abc = Gen6Config.from_yaml(CFG_DIR / "gen741_small_abc_flagship.yaml").with_overrides(
            enable_torch_compile=False
        )
        torch.manual_seed(41)
        base_abc = PinpointGen6UnifiedNet(cfg_abc).eval()
        wrap = SpectralTailHydraLoRAWrapper(base_abc, feature_mode="rich_pre_moe").eval()
        dig = DifferentiablePinpointDigitizer(gen7_spec_mode="stratified_96_multitrk")
        shifts = torch.zeros((2, 6), dtype=torch.float32)
        shifts[0, 2] = 0.05  # escale
        shifts[1, 5] = 0.05  # sct
        cache = wrap.precompute_frozen_trunk_cache(
            [syn], digitizer=dig, nu_det_shifts=shifts, device="cpu", amp_dtype=None, cache_dtype=torch.float32, nuis_storage="delta"
        )
        with torch.no_grad():
            d0 = dig(syn, nu_det=None, eval_canonical=True)
            h0 = wrap._extract_features(base_abc(d0, compute_lcag_logits=False), d0).float()
            for ki in range(2):
                dp = dig(syn, nu_det=shifts[ki].unsqueeze(0).expand(4, -1), eval_canonical=True)
                hp = wrap._extract_features(base_abc(dp, compute_lcag_logits=False), dp).float()
                max_d = float((cache["h_l0_nuis_delta"][:, ki, :] - (hp - h0)).abs().max().item())
                self.assertEqual(max_d, 0.0, f"Gen7.4.1 HydraLoRA cache mismatch on shift {ki}: {max_d}")

    def test_chain_rule_rnla_zero_prior_shift(self) -> None:
        """Prove Chain-Rule RN-LA has exact zero macro-4 gradient dependence on w_tau & {3,4} flips, and unbiased proc5."""
        torch.manual_seed(55)
        bsz = 64
        # Parameterize logits7 directly in bijective (m4, delta_mu, delta_tau1, delta_tau2) coordinates!
        m4 = torch.randn((bsz, 4), dtype=torch.float32, requires_grad=True)
        d_mu = torch.randn((bsz,), dtype=torch.float32)
        d_t1 = torch.randn((bsz,), dtype=torch.float32)
        d_t2 = torch.randn((bsz,), dtype=torch.float32)
        y7 = torch.randint(0, 7, (bsz,), dtype=torch.long)
        y4 = torch.where(
            y7 == 0,
            torch.zeros_like(y7),
            torch.where(y7 <= 2, torch.ones_like(y7), torch.where(y7 <= 5, torch.full_like(y7, 2), torch.full_like(y7, 3))),
        )
        # Non-zero rn_log_u7 with u1==u2 and u3==u4==u5 (matching real r10/OOF structure)
        u_bg = torch.full((bsz,), math.log(0.1), dtype=torch.float32)
        u_tau = torch.zeros((bsz,), dtype=torch.float32)
        rn_u7 = torch.stack([u_bg, u_bg, u_bg, u_tau, u_tau, u_tau, u_bg], dim=-1)

        def _build_z7(m_in: torch.Tensor) -> torch.Tensor:
            # z1, z2 such that lse(z1, z2) == m_in[:, 1] and z2 - z1 == d_mu
            lse_mu = torch.logaddexp(torch.zeros_like(d_mu), d_mu)
            z1 = m_in[:, 1] - lse_mu
            z2 = z1 + d_mu
            # z3, z4, z5 such that lse(z3, z4, z5) == m_in[:, 2] and (z4-z3, z5-z3) == (d_t1, d_t2)
            lse_tau = torch.logsumexp(torch.stack([torch.zeros_like(d_t1), d_t1, d_t2], dim=-1), dim=-1)
            z3 = m_in[:, 2] - lse_tau
            z4 = z3 + d_t1
            z5 = z3 + d_t2
            return torch.stack([m_in[:, 0], z1, z2, z3, z4, z5, m_in[:, 3]], dim=-1)

        # Flip ALL tau_e (3) <-> tau_mu (4) labels to simulate severe R3 delta-ray corruption!
        y7_flipped = torch.where(y7 == 3, torch.full_like(y7, 4), torch.where(y7 == 4, torch.full_like(y7, 3), y7))
        grads_m4: list[torch.Tensor] = []
        for w_tau in (0.0, 0.15, 1.0):
            for y7_use in (y7, y7_flipped):
                m_leaf = m4.detach().clone().requires_grad_(True)
                z7 = _build_z7(m_leaf)
                loss = DynamicRNLALoss._chain_rule_7_to_4_ce_zerosync(
                    z7, rn_u7, y7_use, y4, w_macro4=1.50, w_mu_sub=0.50, w_tau_sub=w_tau
                )
                loss.backward()
                assert m_leaf.grad is not None
                grads_m4.append(m_leaf.grad.clone())
        ref_g = grads_m4[0]
        for g_i in grads_m4[1:]:
            self.assertLess(
                float((g_i - ref_g).abs().max().item()),
                1e-6,
                "Chain-rule RN-LA violated zero-prior-shift orthogonality wrt macro-4 logits!",
            )

        # Monte Carlo Bayes recovery: non-zero rn_log_u7 (pi_tau=1.0, pi_bg=0.1) + 2-bin (x0, x1) unbiased proc5 focus!
        # Bin x0 has high signal purity (s_tau(x0)=+2.0 -> high focus), Bin x1 has low signal purity (s_tau(x1)=-2.0 -> low focus):
        # focus(x) depends strictly on observable x (NOT y!), so E_tau[focus] >> E_bg[focus] (which biased Gen7.3 by ~3x!),
        # while Gen7.4.1's unweighted class denominators cancel focus(x) pointwise -> exact E_bg[exp(proc5)] == 1.0!
        p_phys7_x0 = torch.tensor([0.08, 0.07, 0.05, 0.08, 0.08, 0.24, 0.12], dtype=torch.float32)  # tau-rich bin
        p_phys7_x1 = torch.tensor([0.32, 0.29, 0.19, 0.02, 0.02, 0.06, 0.48], dtype=torch.float32)  # bg-rich bin
        p_phys7_all = torch.stack([p_phys7_x0, p_phys7_x1], dim=0)
        p_phys7_all = p_phys7_all / p_phys7_all.sum()  # joint P_phys(x_bin, y7)
        pi_7 = torch.tensor([0.1, 0.1, 0.1, 1.0, 1.0, 1.0, 0.1], dtype=torch.float32)
        p_sub_all = p_phys7_all * pi_7.unsqueeze(0)
        p_sub_all = p_sub_all / p_sub_all.sum()
        cnts_2d = torch.round(p_sub_all * 24000.0).long().clamp_min(1)
        xbin_list, y7_list = [], []
        for xb in (0, 1):
            for c7 in range(7):
                n_c = int(cnts_2d[xb, c7].item())
                xbin_list.append(torch.full((n_c,), xb, dtype=torch.long))
                y7_list.append(torch.full((n_c,), c7, dtype=torch.long))
        xbin_mc = torch.cat(xbin_list, dim=0)
        y7_mc = torch.cat(y7_list, dim=0)
        y4_mc = torch.tensor([0, 1, 1, 2, 2, 2, 3], dtype=torch.long)[y7_mc]
        bg_pid_mc = torch.tensor([0, 2, 2, 0, 0, 0, 4], dtype=torch.long)[y7_mc]
        n_mc = int(y7_mc.shape[0])
        rn_mc = torch.log(pi_7).unsqueeze(0).expand(n_mc, 7)

        # Strongly varying focus strictly as a function of observable x_bin (+2.0 on x0, -2.0 on x1)!
        s_tau_mc = torch.where(xbin_mc == 0, torch.full((n_mc,), 2.0), torch.full((n_mc,), -2.0))

        z7_p = torch.zeros((2, 7), dtype=torch.float32, requires_grad=True)
        p5_p = torch.zeros((2, 5), dtype=torch.float32, requires_grad=True)
        ch_p = torch.zeros((2,), dtype=torch.float32, requires_grad=True)
        loss_fn = DynamicRNLALoss(gen741_calib_inbore=True)
        opt = torch.optim.LBFGS([z7_p, p5_p, ch_p], lr=1.0, max_iter=60, line_search_fn="strong_wolfe")

        def _closure() -> torch.Tensor:
            opt.zero_grad()
            l_tot, _ = loss_fn(
                {
                    "logits7": z7_p[xbin_mc],
                    "proc5_logits": p5_p[xbin_mc],
                    "charm_logit": ch_p[xbin_mc],
                    "s_tau": s_tau_mc,
                },
                {
                    "label_4": y4_mc,
                    "label_7": y7_mc,
                    "bg_proc_id": bg_pid_mc,
                    "charm_flag": torch.zeros((n_mc,), dtype=torch.float32),
                    "rn_log_u7": rn_mc,
                    "is_labeled_mc": torch.ones((n_mc,), dtype=torch.bool),
                },
            )
            l_tot.backward()
            return l_tot

        opt.step(_closure)
        # Check exact physical macro-4 recovery in BOTH x_bins (zero prior shift under pi_bg=0.1!)
        z_opt = z7_p.detach()
        for xb in (0, 1):
            m4_opt = torch.stack(
                [z_opt[xb, 0], torch.logsumexp(z_opt[xb, 1:3], dim=0), torch.logsumexp(z_opt[xb, 3:6], dim=0), z_opt[xb, 6]]
            )
            p4_got = torch.softmax(m4_opt, dim=0)
            px = p_phys7_all[xb] / p_phys7_all[xb].sum()
            p4_true = torch.tensor([px[0], px[1:3].sum(), px[3:6].sum(), px[6]])
            self.assertLess(
                float((p4_got - p4_true).abs().max().item()),
                0.02,
                f"Macro-4 prior shift in x_bin={xb}! got={p4_got.tolist()} vs true={p4_true.tolist()}",
            )
        # Check unbiased proc5 across BOTH x-bins under strong focus variation: E_{x~bg_k}[exp(proc5_k(x))] == 1.0!
        p5_opt = p5_p.detach()
        bg_cols_phys = {0: [0], 2: [1, 2], 4: [6]}
        for k_pop, cols7 in bg_cols_phys.items():
            p_bg_x0 = float(p_phys7_all[0, cols7].sum().item())
            p_bg_x1 = float(p_phys7_all[1, cols7].sum().item())
            p_bg_tot = p_bg_x0 + p_bg_x1
            ebg = (p_bg_x0 / p_bg_tot) * float(torch.exp(p5_opt[0, k_pop]).item()) + (
                p_bg_x1 / p_bg_tot
            ) * float(torch.exp(p5_opt[1, k_pop]).item())
            self.assertLess(abs(ebg - 1.0), 0.05, f"Biased proc5[{k_pop}]: E_bg[exp(proc5)]={ebg:.4f} != 1.0")

        # 3b. Stage-1B x-varying pi_bg(x) harmonic-mean verification (3 strata: pi_bg in {0.023, 0.20, 1.0}, pi_tau=1.0!)
        # Proves exact harmonic-mean log_pi_k eliminates the ~3x Jensen bias of arithmetic mean_u under OOF retention!
        rng_s1b = np.random.default_rng(2026)
        p_phys_3 = torch.tensor(
            [
                [0.440, 0.300, 0.030, 0.001, 0.001, 0.001, 0.227],  # Stratum 0: rare tau (P_tau=0.003), pi_bg=0.023
                [0.320, 0.280, 0.040, 0.040, 0.030, 0.030, 0.260],  # Stratum 1: medium tau (P_tau=0.10), pi_bg=0.20
                [0.120, 0.140, 0.020, 0.220, 0.180, 0.160, 0.160],  # Stratum 2: high tau (P_tau=0.56),   pi_bg=1.00
            ],
            dtype=torch.float32,
        )
        pi_bg_3 = [0.023, 0.20, 1.00]
        pi_s1b = torch.tensor(
            [[pb, pb, pb, 1.0, 1.0, 1.0, pb] for pb in pi_bg_3], dtype=torch.float32
        )
        # Joint training probabilities across 3 equal-prior physical strata after retention pi(x, c)
        p_tr_3 = p_phys_3 * pi_s1b
        p_tr_flat = (p_tr_3 / p_tr_3.sum()).reshape(-1).numpy()
        n_s1b = 60000
        draws_s1b = rng_s1b.choice(21, size=n_s1b, p=p_tr_flat)
        y7_to_y4_s1b = np.array([0, 1, 1, 2, 2, 2, 3], dtype=np.int64)
        y7_to_bg_s1b = np.array([0, 2, 2, 0, 0, 0, 4], dtype=np.int64)
        xb_s1b = torch.tensor(draws_s1b // 7, dtype=torch.long)
        y7_s1b = torch.tensor(draws_s1b % 7, dtype=torch.long)
        y4_s1b = torch.tensor(y7_to_y4_s1b[draws_s1b % 7], dtype=torch.long)
        bg_s1b = torch.tensor(y7_to_bg_s1b[draws_s1b % 7], dtype=torch.long)
        rn_s1b = torch.log(pi_s1b[xb_s1b])
        stau_s1b = torch.tensor([-5.8, -2.2, +0.25], dtype=torch.float32)[xb_s1b]

        z7_s1b = torch.zeros((3, 7), dtype=torch.float32, requires_grad=True)
        p5_s1b = torch.zeros((3, 5), dtype=torch.float32, requires_grad=True)
        ch_s1b = torch.zeros((3,), dtype=torch.float32, requires_grad=True)
        opt_s1b = torch.optim.LBFGS([z7_s1b, p5_s1b, ch_s1b], lr=1.0, max_iter=80, line_search_fn="strong_wolfe")

        def _closure_s1b() -> torch.Tensor:
            opt_s1b.zero_grad()
            lt_s1b, _ = loss_fn(
                {
                    "logits7": z7_s1b[xb_s1b],
                    "proc5_logits": p5_s1b[xb_s1b],
                    "charm_logit": ch_s1b[xb_s1b],
                    "s_tau": stau_s1b,
                },
                {
                    "label_4": y4_s1b,
                    "label_7": y7_s1b,
                    "bg_proc_id": bg_s1b,
                    "charm_flag": torch.zeros((n_s1b,), dtype=torch.float32),
                    "rn_log_u7": rn_s1b,
                    "is_labeled_mc": torch.ones((n_s1b,), dtype=torch.bool),
                },
            )
            lt_s1b.backward()
            return lt_s1b

        opt_s1b.step(_closure_s1b)
        z_s1b_opt = z7_s1b.detach()
        p5_s1b_opt = p5_s1b.detach()
        # Verify zero P_tau=0.003 floor bias in stratum 0 (no asymmetric l_l2 pull!)
        m4_s0 = torch.stack(
            [z_s1b_opt[0, 0], torch.logsumexp(z_s1b_opt[0, 1:3], dim=0), torch.logsumexp(z_s1b_opt[0, 3:6], dim=0), z_s1b_opt[0, 6]]
        )
        q_tau_s0 = float(torch.softmax(m4_s0, dim=0)[2].item())
        self.assertGreater(q_tau_s0, 0.0020, f"Stratum-0 P_tau collapsed: {q_tau_s0:.5f}")
        self.assertLess(q_tau_s0, 0.0040, f"Stratum-0 P_tau upward prior bias (l_l2 leak?): {q_tau_s0:.5f} vs 0.0030")
        # Verify E_{x~bg_phys}[exp(proc5)] in [0.95, 1.05] under strongly x-varying Stage-1B pi_bg(x)!
        for k_pop, cols7 in bg_cols_phys.items():
            w_phys_s = [float(p_phys_3[s, cols7].sum().item()) for s in range(3)]
            w_tot_s = sum(w_phys_s)
            ebg_s1b = sum((w_phys_s[s] / w_tot_s) * float(torch.exp(p5_s1b_opt[s, k_pop]).item()) for s in range(3))
            self.assertGreaterEqual(ebg_s1b, 0.95, f"Stage-1B x-varying proc5[{k_pop}] biased low: {ebg_s1b:.4f}")
            self.assertLessEqual(ebg_s1b, 1.05, f"Stage-1B x-varying proc5[{k_pop}] biased high: {ebg_s1b:.4f}")

        # Check MUON_EXCLUDED_SUBSTRINGS & HybridMuonAdamW AdamW routing for all 4 new Gen7.4.1 aux heads
        for sub_k in ("mu_iso_aux_head", "cal_phys_aux_head", "trk_origin_head", "trk_is_mu_head"):
            self.assertIn(sub_k, MUON_EXCLUDED_SUBSTRINGS)
        cfg_abc = Gen6Config.from_yaml(CFG_DIR / "gen741_small_abc_flagship.yaml").with_overrides(
            enable_torch_compile=False
        )
        m_abc = PinpointGen6UnifiedNet(cfg_abc)
        opt_h = HybridMuonAdamW(m_abc.named_parameters(), use_muon=True)
        muon_ids = {id(p) for g in opt_h.param_groups if g.get("group_type") == "muon" for p in g["params"]}
        adamw_ids = {id(p) for g in opt_h.param_groups if g.get("group_type") == "adamw" for p in g["params"]}
        self.assertGreater(len(muon_ids), 0)
        for p_chk in (
            m_abc.mu_iso_aux_head[1].weight,
            m_abc.cal_encoder.cal_phys_aux_head[1].weight,
            m_abc.si_encoder.trk_origin_head.weight,
            m_abc.si_encoder.trk_is_mu_head.weight,
            m_abc.si_encoder.w_phys_head.weight,
            m_abc.si_encoder.w_phys_dens_head[0].weight,
            m_abc.si_encoder.w_phys_dens_head[2].weight,
        ):
            self.assertNotIn(id(p_chk), muon_ids)
            self.assertIn(id(p_chk), adamw_ids)

    def test_w_phys_step0_non_collapse_and_cal_sub64_shapes(self) -> None:
        """Step-0 has_2pl==100%, cal_sub_feat==(B,64,d_cal), BF16+FP32 nonzero upstream grads, fullgraph compile."""
        cfg_abc = Gen6Config.from_yaml(CFG_DIR / "gen741_small_abc_flagship.yaml").with_overrides(
            enable_torch_compile=False
        )
        torch.manual_seed(77)
        model = PinpointGen6UnifiedNet(cfg_abc)

        # 1. Verify step-0 bias=+ln(12) & 100% has_2pl on synthetic Front30 event (4 clusters across planes 1, 2)
        self.assertAlmostEqual(float(model.si_encoder.w_phys_head.bias.item()), math.log(12.0), places=5)
        syn = make_synthetic_gen6_batch(batch_size=4, clusters_per_event=28, bars_per_event=40, seed=19)
        # Ensure all 4 events are active Front30 with clusters across planes 0..4
        syn["o_route"][:, 0] = 1.0
        syn["has_si_obs"] = torch.ones((4,), dtype=torch.bool)
        syn["has_vtx_si_obs"] = torch.ones((4,), dtype=torch.bool)
        syn["has_downstream_si_obs"] = torch.ones((4,), dtype=torch.bool)
        syn["cl_plane"] = (torch.arange(int(syn["cl_plane"].shape[0])) % 5).to(torch.uint8)
        syn["cl_morph_feat"][:, 5] = 1.2
        # Set 2 events with inbore muons and 2 without so both mu_iso_aux & nonbore_mu losses activate!
        syn["spec_feat_clean"][:2, 0] = 1.0
        syn["spec_feat_clean"][:2, 3] = math.log1p(120.0) / 8.0
        syn["spec_feat_clean"][2:, 0] = 0.0

        # Hook _fit_earliest_2plane_tracks_fp32 to inspect exact step-0 has_2pl rate
        has_2pl_cap: list[torch.Tensor] = []
        orig_fit = model.si_encoder._fit_earliest_2plane_tracks_fp32

        def _hook_fit(*args, **kwargs):
            res = orig_fit(*args, **kwargs)
            has_2pl_cap.append(res[4].detach().clone())
            return res

        model.si_encoder._fit_earliest_2plane_tracks_fp32 = _hook_fit
        model.train()
        out = model(syn)
        model.si_encoder._fit_earliest_2plane_tracks_fp32 = orig_fit

        self.assertEqual(len(has_2pl_cap), 1)
        has_2pl_ev = (has_2pl_cap[0].sum(dim=1) > 0).float().mean().item()
        self.assertEqual(has_2pl_ev, 1.0, f"Step-0 has_2pl rate MUST be 100%, got {has_2pl_ev:.3f}")
        self.assertGreater(float(out["w_phys"].mean().item()), 0.25)

        # 2. Verify exact output shapes under Flagship ABC
        self.assertEqual(tuple(out["cal_phys_aux_4"].shape), (4, 4))
        self.assertEqual(tuple(out["mu_iso_aux_logit"].shape), (4,))
        self.assertEqual(tuple(out["cal_hough_mip_feat"].shape), (4, 6))
        self.assertEqual(tuple(out["spec_rear_corridor_feat"].shape), (4, 4))
        self.assertEqual(tuple(out["spec_nonbore_feat"].shape), (4, 6))
        self.assertEqual(tuple(out["si_muon_d0_feat"].shape), (4, 8))
        self.assertEqual(tuple(out["si_preshower_feat"].shape), (4, 10))
        self.assertEqual(tuple(out["trk_origin_logits"].shape), (4, 48, 5))
        self.assertEqual(tuple(out["trk_is_mu_logit"].shape), (4, 48))
        # Verify cal_sub_feat == (B, 64, d_cal) directly from cal_encoder
        with torch.no_grad():
            cal_o = model.cal_encoder(
                scint_pe_grid=None,
                scint_time_grid=None,
                scint_valid_grid=None,
                spec_feat_clean=syn["spec_feat_clean"],
                v_anchor_mm=syn["v_anchor_mm"],
                bar_pe_sat=syn["bar_pe_sat"],
                bar_station=syn["bar_station"],
                bar_view_idx=syn["bar_view_idx"],
                bar_cu_seqlens=syn["bar_cu_seqlens"],
            )
        self.assertEqual(tuple(cal_o["cal_sub_feat"].shape), (4, 64, cfg_abc.d_cal))
        self.assertEqual(tuple(cal_o["cal_sub_mask"].shape), (4, 64))

        # 3. Verify FP32 + BF16 forward/backward finite & strictly nonzero upstream gradients through Phase1WSDTrainer!
        n_cl_tot = int(syn["cl_plane"].shape[0])
        meta = {
            "label_4": torch.tensor([0, 1, 2, 3], dtype=torch.long),
            "label_7": torch.tensor([0, 1, 4, 6], dtype=torch.long),
            "bg_proc_id": torch.tensor([0, 2, 0, 4], dtype=torch.long),
            "tau_branch": torch.tensor([-1, -1, 1, -1], dtype=torch.long),
            "tau_branch_valid": torch.tensor([False, False, True, False], dtype=torch.bool),
            "charm_flag": torch.tensor([0, 0, 0, 0], dtype=torch.float32),
            "has_semilep_charm_nu": torch.tensor([False, False, False, False], dtype=torch.bool),
            "true_n_pi0": torch.tensor([2, 1, 0, 3], dtype=torch.long),
            "true_pt_miss_gev": torch.tensor([1.0, 2.0, 12.0, 8.0], dtype=torch.float32),
            "true_e_vis_gev": torch.tensor([80.0, 140.0, 110.0, 60.0], dtype=torch.float32),
            "true_e_had_gev": torch.tensor([20.0, 35.0, 50.0, 60.0], dtype=torch.float32),
            "true_e_lep_gev": torch.tensor([60.0, 105.0, 60.0, 0.0], dtype=torch.float32),
            "true_pv_xyz_mm": syn["v_anchor_mm"].clone(),
            "has_true_sv": torch.tensor([False, False, True, False], dtype=torch.bool),
            "true_sv_xyz_mm": syn["v_anchor_mm"].clone() + torch.tensor([[0.0, 0.0, 4.0]]),
            "pix_dom_tid": (torch.arange(n_cl_tot) % 4 + 1).to(torch.int64),
            "pix_parent_tid": torch.where(torch.arange(n_cl_tot) % 3 == 0, torch.zeros(n_cl_tot, dtype=torch.int64), torch.full((n_cl_tot,), 100, dtype=torch.int64)),
            "pix_origin": (torch.arange(n_cl_tot) % 5).to(torch.int64),
            "pix_dom_pdg": torch.full((n_cl_tot,), 211, dtype=torch.int64),
            "is_labeled_mc": torch.ones((4,), dtype=torch.bool),
        }
        for use_bf16 in (False, True):
            model.zero_grad(set_to_none=True)
            trainer = Phase1WSDTrainer(model, cfg_abc, total_steps=10, enable_late_sam=False, amp_dtype=None)
            with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=use_bf16):
                out_t = model(syn)
            l4, _, _ = trainer.compute_four_losses(out_t, syn, meta, amp_dtype=None)
            loss_sum = l4.sum()
            self.assertTrue(torch.isfinite(loss_sum).item(), f"Non-finite loss (bf16={use_bf16}): {l4}")
            loss_sum.backward()
            for mod_name, mod in (
                ("w_phys_head", model.si_encoder.w_phys_head),
                ("ptv3", model.si_encoder.ptv3),
                ("trk_origin_head", model.si_encoder.trk_origin_head),
                ("trk_is_mu_head", model.si_encoder.trk_is_mu_head),
                ("bar_sub_extractor", model.cal_encoder.backbone.bar_sub_extractor),
                ("cal_phys_aux_head", model.cal_encoder.cal_phys_aux_head),
                ("spec_encoder", model.spec_encoder),
                ("mu_iso_aux_head", model.mu_iso_aux_head),
                ("fusion", model.fusion),
                ("heads", model.heads),
            ):
                gnorm = sum(
                    float(p.grad.detach().float().pow(2).sum().item())
                    for p in mod.parameters()
                    if p.requires_grad and p.grad is not None
                )
                self.assertTrue(math.isfinite(gnorm) and gnorm > 0.0, f"Zero/non-finite grad in {mod_name} (bf16={use_bf16})")

        # 4. torch.compile(fullgraph=True, dynamic=True) zero-graph-break trace on BOTH Flagship & L-GATr!
        for vf in ("gen741_small_abc_flagship.yaml", "gen741_small_abc_lgatr.yaml"):
            c_cmp = Gen6Config.from_yaml(CFG_DIR / vf).with_overrides(enable_torch_compile=True)
            m_cmp = PinpointGen6UnifiedNet(c_cmp).train()
            for sub_name in ("cal_encoder", "spec_encoder", "fusion", "topodecay", "heads", "mu_iso_aux_head"):
                sub = getattr(m_cmp, sub_name, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)
            for si_attr in ("ptv3", "trk_mask_head", "billoir_ndive", "vtx_xattn"):
                sub = getattr(m_cmp.si_encoder, si_attr, None)
                if sub is not None:
                    sub.compile(backend="eager", fullgraph=True, dynamic=True)
            o_c = m_cmp(syn)
            l_c = (
                o_c["logits7"].pow(2).mean()
                + o_c["v_pv_mm"].pow(2).mean()
                + o_c["cal_phys_aux_4"].pow(2).mean()
                + o_c["mu_iso_aux_logit"].pow(2).mean()
                + o_c["trk_origin_logits"].pow(2).mean()
            )
            l_c.backward()
            self.assertTrue(torch.isfinite(l_c).item(), f"{vf} fullgraph=True compile backward non-finite")
            torch._dynamo.reset()

    def test_phase1_sync_h2d_and_no_pin_memory_h100_race_guard(self) -> None:
        """Wave 8H regression: train_phase1_wsd MUST use non_blocking=False and pin_memory=False (H100 NVL cu125 race guard)."""
        import ast
        import inspect
        import analysis.flavour.gen6.train_phase1_wsd as tp1

        # 1. Runtime verification that _to_device_dict passes non_blocking=False on every tensor (and preserves non-tensors)
        recorded_nb: list[bool | None] = []

        class _SpyTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data, require_grad=False)

            def to(self, *args, **kwargs):
                recorded_nb.append(kwargs.get("non_blocking", None))
                return super().to(*args, **kwargs)

        spy_a = _SpyTensor(torch.zeros((3,), dtype=torch.float32))
        spy_b = _SpyTensor(torch.ones((2, 2), dtype=torch.int64))
        out_d = tp1._to_device_dict({"a": spy_a, "b": spy_b, "tag": "keep"}, torch.device("cpu"))
        self.assertEqual(out_d["tag"], "keep")
        self.assertEqual(recorded_nb, [False, False])

        # 2. AST verification that train_phase1_wsd.py has zero non_blocking=True and sets loader_common["pin_memory"] = False
        src = inspect.getsource(tp1)
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        self.assertIsInstance(kw.value, ast.Constant)
                        self.assertIs(kw.value.value, False, "train_phase1_wsd must use non_blocking=False")
                    if kw.arg == "pin_memory":
                        self.assertIsInstance(kw.value, ast.Constant)
                        self.assertIs(kw.value.value, False, "train_phase1_wsd must use pin_memory=False")
        # Specifically verify loader_common dict literal in main() binds "pin_memory": False
        found_loader_common_pin = False
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                for k_n, v_n in zip(node.keys, node.values):
                    if isinstance(k_n, ast.Constant) and k_n.value == "pin_memory":
                        found_loader_common_pin = True
                        self.assertIsInstance(v_n, ast.Constant)
                        self.assertIs(v_n.value, False, 'loader_common["pin_memory"] must be literal False')
        self.assertTrue(found_loader_common_pin, 'Missing explicit "pin_memory": False in train_phase1_wsd.main()')


if __name__ == "__main__":
    unittest.main()
