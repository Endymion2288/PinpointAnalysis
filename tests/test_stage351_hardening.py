"""Stage-351 Hardening Regression Tests:
1. TorchInductor joint_graph_passes _DisableAutocast guard (idempotency, fallback, & live GPU force_shape_pad=True).
2. Delimiter-bounded nextgen/gen6 seal_guard regex (allows Triton `logical_and` while blocking all sealed splits).
3. silicon_gen7 NaN-safe / in-bounds scatter & index_copy hardening + deterministic finite parity.
4. pretrain_phase0c sync H2D / pin_memory=False alignment, train_phase1_wsd skip logging (<=20 or %10==0),
   and all 8 tracked `roadmap/gen6/configs/gen741_*.yaml` (incl. 3 production G741-A YAMLs).
"""

from __future__ import annotations

import ast
import importlib.util
import inspect
import math
from pathlib import Path
import unittest
from unittest import mock
import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.config import (
    _install_inductor_joint_graph_autocast_guard,
    load_gen6_yaml_bundle,
    select_gen6_amp_dtype,
)
from analysis.flavour.gen6.encoders.silicon_gen7 import (
    Gen7PTv3Backbone,
    _FastExitIPTCore,
    _Gen7MaskFormerTrackHead,
    _Gen7RepulsiveVertexSubhitCrossAttn,
)
from analysis.flavour.gen6.seal_and_governance import assert_gen6_unsealed_path
from analysis.flavour.nextgen.seal_guard import SealViolationError, assert_unsealed_path

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG_DIR = REPO_ROOT / "roadmap" / "gen6" / "configs"


class _TopodecayPadMMRepro(nn.Module):
    """Minimal reproducer for PyTorch 2.7.1 joint_graph_passes pad_mm autocast dtype bug (`topodecay.py:1043-1070`)."""

    def __init__(self, d: int = 192) -> None:
        super().__init__()
        self.proj_q = nn.Linear(d, d, bias=False)
        self.proj_k = nn.Linear(d, 7, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Outer BF16/FP16 autocast active on projections; inner FP32 bmm + softmax + clamp inside autocast(enabled=False)
        q = self.proj_q(x)  # (B, 32, 192)
        k = self.proj_k(x)  # (B, 32, 7)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            q_f = q.float()
            k_f = k.float().transpose(1, 2)  # (B, 7, 32) -> actually make (B, 192, 7) matching topodecay bmm!
            # Build exact (B, 32, 192) @ (B, 192, 7) shape that triggers pad_mm bmm_replace!
            w_f = torch.einsum("bnd,bnm->bdm", q_f, k_f.transpose(1, 2)) / 32.0  # (B, 192, 7)
            logits = torch.bmm(q_f, w_f) / math.sqrt(float(q_f.shape[-1]))  # (B, 32, 7)
            assign = F.softmax(logits, dim=-1)
            p_weak = (assign[:, :, 2] + assign[:, :, 3]).clamp(1e-4, 1.0 - 1e-4)
        return assign, p_weak


class TestStage351Hardening(unittest.TestCase):
    def test_inductor_joint_graph_autocast_guard_idempotent_and_fallback(self) -> None:
        """_install_inductor_joint_graph_autocast_guard wraps once idempotently and falls back cleanly."""
        import torch._inductor.compile_fx as ind_cfx
        import torch._inductor.config as ind_cfg
        import torch._inductor.fx_passes.joint_graph as ind_jg

        orig_jg = ind_jg.joint_graph_passes
        orig_cfx = ind_cfx.joint_graph_passes
        orig_sp = ind_cfg.shape_padding
        try:
            self.assertFalse(getattr(orig_jg, "_pinpoint_disable_autocast_wrapped", False))
            self.assertFalse(getattr(orig_cfx, "_pinpoint_disable_autocast_wrapped", False))

            ok1 = _install_inductor_joint_graph_autocast_guard()
            self.assertTrue(ok1)
            fn_jg_1 = ind_jg.joint_graph_passes
            fn_cfx_1 = ind_cfx.joint_graph_passes
            self.assertIsNot(fn_jg_1, orig_jg)
            self.assertIsNot(fn_cfx_1, orig_cfx)
            self.assertTrue(getattr(fn_jg_1, "_pinpoint_disable_autocast_wrapped", False))
            self.assertTrue(getattr(fn_cfx_1, "_pinpoint_disable_autocast_wrapped", False))

            # Second call MUST be strictly idempotent (no double-wrapping!)
            ok2 = _install_inductor_joint_graph_autocast_guard()
            self.assertTrue(ok2)
            self.assertIs(ind_jg.joint_graph_passes, fn_jg_1)
            self.assertIs(ind_cfx.joint_graph_passes, fn_cfx_1)

            # Fallback test when _DisableAutocast is unavailable or non-callable: emits RuntimeWarning & sets shape_padding=False
            for bad_sentinel in (None, object()):
                ind_cfg.shape_padding = True
                with mock.patch.object(torch._C, "_DisableAutocast", bad_sentinel, create=True):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        ok_fb = _install_inductor_joint_graph_autocast_guard()
                self.assertFalse(ok_fb)
                self.assertFalse(ind_cfg.shape_padding)
                self.assertTrue(any(issubclass(w.category, RuntimeWarning) for w in caught))
        finally:
            ind_jg.joint_graph_passes = orig_jg
            ind_cfx.joint_graph_passes = orig_cfx
            ind_cfg.shape_padding = orig_sp

    def test_inductor_joint_graph_autocast_guard_aot_fx_no_triton(self) -> None:
        """No-Triton CUDA proof: aot_module + joint_graph_passes + force_shape_pad=True under outer AMP preserves FP32."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for aot_module joint_graph_passes autocast proof")

        from functorch.compile import aot_module, make_boxed_func
        from torch._functorch.partitioners import default_partition
        import torch._inductor.compile_fx as ind_cfx
        import torch._inductor.config as ind_cfg
        import torch._inductor.fx_passes.joint_graph as ind_jg

        dev = torch.device("cuda:0")
        amp_dtype = select_gen6_amp_dtype(dev) or torch.float16
        orig_jg = ind_jg.joint_graph_passes
        orig_cfx = ind_cfx.joint_graph_passes
        orig_sp = ind_cfg.shape_padding
        orig_fsp = getattr(ind_cfg, "force_shape_pad", False)
        torch._dynamo.reset()
        before_bmm_dtypes: list[torch.dtype] = []
        after_bmm_dtypes: list[torch.dtype] = []
        after_bmm_shapes: list[tuple[int, ...]] = []

        def _partition_with_joint_passes(gm, joint_inputs, *, num_fwd_outputs, **kwargs):
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target is torch.ops.aten.bmm.default:
                    val = node.meta.get("val", None)
                    if val is not None and hasattr(val, "dtype"):
                        before_bmm_dtypes.append(val.dtype)
            ind_cfx.joint_graph_passes(gm)
            for node in gm.graph.nodes:
                if node.op == "call_function" and node.target is torch.ops.aten.bmm.default:
                    val = node.meta.get("val", None)
                    if val is not None and hasattr(val, "dtype"):
                        after_bmm_dtypes.append(val.dtype)
                        after_bmm_shapes.append(tuple(int(s) for s in val.shape))
            return default_partition(gm, joint_inputs, num_fwd_outputs=num_fwd_outputs)

        try:
            self.assertTrue(_install_inductor_joint_graph_autocast_guard())
            ind_cfg.shape_padding = True
            ind_cfg.force_shape_pad = True

            torch.manual_seed(351)
            mod_eager = _TopodecayPadMMRepro(d=192).to(dev)
            mod_aot_base = _TopodecayPadMMRepro(d=192).to(dev)
            mod_aot_base.load_state_dict(mod_eager.state_dict())
            mod_aot = aot_module(
                mod_aot_base,
                fw_compiler=lambda gm, _ex: make_boxed_func(gm),
                bw_compiler=lambda gm, _ex: make_boxed_func(gm),
                partition_fn=_partition_with_joint_passes,
            )

            x_base = torch.randn((128, 32, 192), device=dev, dtype=torch.float32) * 0.5
            x_e = x_base.clone().detach().requires_grad_(True)
            x_a = x_base.clone().detach().requires_grad_(True)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                assign_e, pweak_e = mod_eager(x_e)
                loss_e = -(torch.log(pweak_e).sum() + 0.5 * torch.log(1.0 - pweak_e).sum())
            loss_e.backward()

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                assign_a, pweak_a = mod_aot(x_a)
                loss_a = -(torch.log(pweak_a).sum() + 0.5 * torch.log(1.0 - pweak_a).sum())
            loss_a.backward()
            torch.cuda.synchronize(dev)

            self.assertGreaterEqual(len(before_bmm_dtypes), 2, "Expected >=2 aten.bmm nodes in joint graph")
            self.assertEqual(
                after_bmm_dtypes,
                before_bmm_dtypes,
                f"joint_graph_passes mutated bmm dtypes: before={before_bmm_dtypes} after={after_bmm_dtypes}",
            )
            self.assertGreaterEqual(
                sum(dt == torch.float32 for dt in after_bmm_dtypes),
                2,
                f"Expected >=2 FP32 aten.bmm nodes preserved after pad_mm, got {after_bmm_dtypes}",
            )
            self.assertTrue(
                any(dt == torch.float32 and sh[-1] == 8 for dt, sh in zip(after_bmm_dtypes, after_bmm_shapes)),
                f"Expected pad_mm to pad FP32 bmm dim 7->8, got {list(zip(after_bmm_dtypes, after_bmm_shapes))}",
            )
            self.assertEqual(assign_a.dtype, torch.float32, f"Expected FP32 assign, got {assign_a.dtype}")
            self.assertEqual(pweak_a.dtype, torch.float32, f"Expected FP32 p_weak, got {pweak_a.dtype}")
            assert x_e.grad is not None and x_a.grad is not None
            self.assertTrue(torch.isfinite(x_a.grad).all().item())
            self.assertLess(abs(float(loss_a.item()) - float(loss_e.item())), 0.5)
            self.assertLess(float((x_a.grad - x_e.grad).abs().max().item()), 0.05)
        finally:
            ind_jg.joint_graph_passes = orig_jg
            ind_cfx.joint_graph_passes = orig_cfx
            ind_cfg.shape_padding = orig_sp
            ind_cfg.force_shape_pad = orig_fsp
            torch._dynamo.reset()

    def test_inductor_joint_graph_autocast_guard_live_gpu_force_shape_pad(self) -> None:
        """Live CUDA+Triton proof: with force_shape_pad=True under outer AMP, guard preserves exact FP32 assign/p_weak & grads."""
        if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
            self.skipTest("CUDA GPU + triton required for live Inductor force_shape_pad=True proof")
        try:
            import triton  # noqa: F401
        except Exception as exc:
            self.skipTest(f"triton import unavailable: {exc}")

        import torch._inductor.compile_fx as ind_cfx
        import torch._inductor.config as ind_cfg
        import torch._inductor.fx_passes.joint_graph as ind_jg

        dev = torch.device("cuda:0")
        amp_dtype = select_gen6_amp_dtype(dev) or torch.float16
        orig_jg = ind_jg.joint_graph_passes
        orig_cfx = ind_cfx.joint_graph_passes
        orig_sp = ind_cfg.shape_padding
        orig_fsp = getattr(ind_cfg, "force_shape_pad", False)
        torch._dynamo.reset()
        try:
            self.assertTrue(_install_inductor_joint_graph_autocast_guard())
            ind_cfg.shape_padding = True
            ind_cfg.force_shape_pad = True

            torch.manual_seed(351)
            mod_eager = _TopodecayPadMMRepro(d=192).to(dev)
            mod_comp = _TopodecayPadMMRepro(d=192).to(dev)
            mod_comp.load_state_dict(mod_eager.state_dict())
            mod_comp.compile(mode="default", dynamic=True)

            x_base = torch.randn((128, 32, 192), device=dev, dtype=torch.float32) * 0.5
            x_e = x_base.clone().detach().requires_grad_(True)
            x_c = x_base.clone().detach().requires_grad_(True)

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                assign_e, pweak_e = mod_eager(x_e)
                loss_e = -(torch.log(pweak_e).sum() + 0.5 * torch.log(1.0 - pweak_e).sum())
            loss_e.backward()

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=True):
                assign_c, pweak_c = mod_comp(x_c)
                loss_c = -(torch.log(pweak_c).sum() + 0.5 * torch.log(1.0 - pweak_c).sum())
            loss_c.backward()
            torch.cuda.synchronize(dev)

            self.assertEqual(assign_c.dtype, torch.float32, f"Expected FP32 assign, got {assign_c.dtype}")
            self.assertEqual(pweak_c.dtype, torch.float32, f"Expected FP32 p_weak, got {pweak_c.dtype}")
            self.assertTrue(torch.isfinite(loss_c).item())
            assert x_e.grad is not None and x_c.grad is not None
            self.assertTrue(torch.isfinite(x_c.grad).all().item())
            loss_diff = abs(float(loss_c.item()) - float(loss_e.item()))
            grad_diff = float((x_c.grad - x_e.grad).abs().max().item())
            self.assertLess(loss_diff, 0.5, f"Compiled loss diverged from eager: {loss_diff}")
            self.assertLess(grad_diff, 0.05, f"Compiled grad diverged from eager (pad_mm dtype bug?): {grad_diff}")
        finally:
            ind_jg.joint_graph_passes = orig_jg
            ind_cfx.joint_graph_passes = orig_cfx
            ind_cfg.shape_padding = orig_sp
            ind_cfg.force_shape_pad = orig_fsp
            torch._dynamo.reset()

    def test_seal_guard_logical_and_allowed_and_all_sealed_tokens_blocked(self) -> None:
        """Delimiter-bounded cal_a/cut_b regex allows Triton `logical_and` while strictly blocking all sealed splits."""
        # Benign Triton & normal paths that contain `cal_a` or `cut_b` strictly inside a word MUST pass
        benign_paths = (
            "/tmp/inductor_cache/yx/triton_poi_fused_add_div_ge_le_logical_and_mul_neg_rsub_scalar_tensor_where_30.py",
            "triton_poi_fused_logical_and_30.py",
            "/tmp/inductor_cache/scalar_tensor.py",
            "/scratch/work/elliptical_anchor.py",
            "/scratch/work/vertical_axis_fit.py",
            "/scratch/work/shortcut_branch.py",
            "/scratch/work/local_align.py",
        )
        for p_ok in benign_paths:
            assert_unsealed_path(p_ok)

        # Sealed split tokens with any non-letter boundary (digits, '=', '+', slashes, dots, etc.) MUST raise SealViolationError
        sealed_nextgen = (
            "cal_a",
            "cal-a",
            "cala",
            "cut_b",
            "cut-b",
            "cutb",
            "cal_a1",
            "/eos/x/cal_a1/y.parquet",
            "cut_b2",
            "cal_a200k.parquet",
            "split=cal_a.parquet",
            "cal_a+1",
            "/eos/project/cala/x.parquet",
            "/eos/project/cutb/y.parquet",
            "/eos/project/cal_a/shard_0000",
            "/eos/project/cal-a/eval.json",
            "/eos/project/preds_cal_a.parquet",
            "/eos/project/preds.cal_a.npz",
            "/eos/project/cut_b/shard_0001",
            "/eos/project/cut-b_scores.json",
            "/eos/project/eval.cut-b.parquet",
            "/eos/project/confirm/preds.parquet",
            "/eos/project/confirm200k/shard_0",
            "/eos/project/shards/100/data.npy",
            "/eos/project/sealed_truth_meta/m.parquet",
        )
        for p_bad in sealed_nextgen:
            with self.assertRaises(SealViolationError, msg=f"nextgen seal_guard failed to block {p_bad!r}"):
                assert_unsealed_path(p_bad)

        # Gen6 assert_gen6_unsealed_path must ALSO allow `logical_and` while blocking r12, r13, r15, r16, cal_a, cut_b, confirm
        for p_ok in benign_paths:
            assert_gen6_unsealed_path(p_ok, authorize_gen6_holdout_r12=False)
        for p_bad in (
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r12",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r13",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r15",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r16",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cache/r19",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cal_a/x.npy",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/cut_b/y.npy",
            "/eos/home-x/xcheng/FASER/Pinpoint/results/gen6/confirm/z.npy",
        ):
            with self.assertRaises(SealViolationError, msg=f"assert_gen6_unsealed_path failed to block {p_bad!r}"):
                assert_gen6_unsealed_path(p_bad, authorize_gen6_holdout_r12=False)

    def test_silicon_gen7_nan_safe_inbounds_and_deterministic_finite(self) -> None:
        """All 4 hardened silicon_gen7 scatter/index_copy blocks resist >cap NaN/Inf OOB & preserve exact ev1/ev2 isolation."""
        torch.manual_seed(351)
        bsz, n_ev0, n_ev1, n_ev2, d_si = 3, 40, 16, 16, 64
        n_cl = n_ev0 + n_ev1 + n_ev2
        cl_ev = torch.cat(
            [
                torch.zeros((n_ev0,), dtype=torch.int64),
                torch.ones((n_ev1,), dtype=torch.int64),
                torch.full((n_ev2,), 2, dtype=torch.int64),
            ]
        )

        # 1. _FastExitIPTCore: 39 NaN/Inf on qep=0 (pl=12) + 1 finite hit on qep=1 (pl=13) -> hits flat1=-3 on unhardened code,
        #    plus seeded straight 3-plane tracklets on ev1 & ev2 proving non-zero cross-event isolation!
        ipt_core = _FastExitIPTCore().eval()
        pl_ipt = torch.randint(12, 15, (n_cl,), dtype=torch.int64)
        pl_ipt[:39] = 12
        pl_ipt[39] = 13
        x_mm = torch.randn((n_cl,), dtype=torch.float32) * 30.0
        y_mm = torch.randn((n_cl,), dtype=torch.float32) * 30.0
        edep = torch.rand((n_cl,), dtype=torch.float32) * 3.0 + 0.3
        # Seed 1 straight 3-plane tracklet (pl=[12,13,14], shared x/y) in ev1 and ev2
        for base_idx, (x0, y0) in ((n_ev0, (5.0, -3.0)), (n_ev0 + n_ev1, (-4.0, 6.0))):
            pl_ipt[base_idx : base_idx + 3] = torch.tensor([12, 13, 14], dtype=torch.int64)
            x_mm[base_idx : base_idx + 3] = x0
            y_mm[base_idx : base_idx + 3] = y0
            edep[base_idx : base_idx + 3] = 1.2
        down_b = torch.ones((bsz,), dtype=torch.bool)
        s_xyz = torch.randn((bsz, 4, 3), dtype=torch.float32) * 10.0
        s_dir = F.normalize(torch.cat([torch.randn((bsz, 4, 2)) * 0.05, torch.ones((bsz, 4, 1))], dim=-1), dim=-1)
        s_qp = torch.randn((bsz, 4), dtype=torch.float32) * 0.01
        s_val = torch.ones((bsz, 4), dtype=torch.bool)
        s_cov_xy = torch.full((bsz, 4, 2), 0.1, dtype=torch.float32)
        s_cov_txty = torch.full((bsz, 4, 2), 1e-4, dtype=torch.float32)
        with torch.no_grad():
            ref_ipt = ipt_core(pl_ipt, edep, x_mm, y_mm, cl_ev, down_b, s_xyz, s_dir, s_qp, s_val, s_cov_xy, s_cov_txty)
            ref_ipt2 = ipt_core(pl_ipt, edep, x_mm, y_mm, cl_ev, down_b, s_xyz, s_dir, s_qp, s_val, s_cov_xy, s_cov_txty)
            for a, b in zip(ref_ipt, ref_ipt2):
                self.assertTrue(torch.equal(a, b))
            self.assertTrue(
                bool(ref_ipt[9][1:].any(dim=-1).all()),
                "Seeded ev1/ev2 straight 3-plane tracklets must be valid for non-vacuous isolation check",
            )
            x_nan = x_mm.clone()
            y_nan = y_mm.clone()
            x_nan[:36] = float("nan")
            y_nan[36:38] = float("inf")
            y_nan[38] = float("-inf")
            # Keep index 39 (qep=1, pl=13) finite so unhardened argsort produces negative flat1=-3!
            out_ipt_nan = ipt_core(pl_ipt, edep, x_nan, y_nan, cl_ev, down_b, s_xyz, s_dir, s_qp, s_val, s_cov_xy, s_cov_txty)
            self.assertTrue(bool(out_ipt_nan[9][1:].any(dim=-1).all()))
            for a, b in zip(out_ipt_nan, ref_ipt):
                self.assertEqual(a.shape, b.shape)
                self.assertTrue(torch.isfinite(a[1:]).all().item(), "Clean ev1/ev2 IPT outputs must remain finite")
                self.assertTrue(torch.equal(a[1:], b[1:]), "ev0 NaNs must NOT leak into clean ev1/ev2 IPT outputs")

        # 2. Gen7PTv3Backbone: >16 NaN/Inf xyz in ev0 -> 0 NaNs in output & exact ev1/ev2 isolation
        ptv3 = Gen7PTv3Backbone(in_dim=16, d_si=d_si, n_blocks=2, window_size=16, dropout=0.0).eval()
        cl_feat = torch.randn((n_cl, 16), dtype=torch.float32)
        xyz_mm = torch.randn((n_cl, 3), dtype=torch.float32) * 20.0
        xyz_mm[:, 2] = -2400.0 + torch.rand((n_cl,)) * 300.0
        va = torch.tensor([[0.0, 0.0, -2450.0]] * bsz, dtype=torch.float32)
        with torch.no_grad():
            r_pt1 = ptv3(cl_feat, xyz_mm, edep, cl_ev, va)
            r_pt2 = ptv3(cl_feat, xyz_mm, edep, cl_ev, va)
            self.assertTrue(torch.equal(r_pt1, r_pt2))
            xyz_nan = xyz_mm.clone()
            xyz_nan[:16, 0] = float("nan")
            xyz_nan[16:20, 1] = float("inf")
            xyz_nan[20:24, 2] = float("-inf")
            r_pt_nan = ptv3(cl_feat, xyz_nan, edep, cl_ev, va)
            self.assertEqual(r_pt_nan.shape, (n_cl, d_si))
            self.assertTrue(torch.isfinite(r_pt_nan).all().item(), "Gen7PTv3Backbone must emit 0 NaNs under xyz NaN/Inf")
            self.assertTrue(
                torch.equal(r_pt_nan[n_ev0:], r_pt1[n_ev0:]),
                "ev0 xyz NaNs must NOT leak into clean ev1/ev2 PTv3 outputs",
            )

        # 3. _Gen7RepulsiveVertexSubhitCrossAttn: >= 16 NaNs in ev0 (> subhit_cap=12) -> no OOB, finite, & exact ev1/ev2 isolation
        vtx_xa = _Gen7RepulsiveVertexSubhitCrossAttn(d_si=d_si, n_heads=4, subhit_cap=12, dropout=0.0).eval()
        sub_emb = torch.randn((n_cl, d_si), dtype=torch.float32)
        w_phys = torch.rand((n_cl,), dtype=torch.float32)
        vtx_xyz = torch.randn((bsz, 9, 3), dtype=torch.float32) * 10.0
        vtx_cov = torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3).expand(bsz, 9, 3, 3).clone()
        vtx_fsig = torch.rand((bsz, 9), dtype=torch.float32)
        with torch.no_grad():
            r_vx1 = vtx_xa(vtx_xyz, vtx_cov, vtx_fsig, va, sub_emb, xyz_mm, w_phys, cl_ev)
            r_vx2 = vtx_xa(vtx_xyz, vtx_cov, vtx_fsig, va, sub_emb, xyz_mm, w_phys, cl_ev)
            for a, b in zip(r_vx1, r_vx2):
                self.assertTrue(torch.equal(a, b))
            wp_nan = w_phys.clone()
            wp_nan[:16] = float("nan")
            wp_nan[16:18] = float("inf")
            wp_nan[18:20] = float("-inf")
            r_vx_nan = vtx_xa(vtx_xyz, vtx_cov, vtx_fsig, va, sub_emb, xyz_mm, wp_nan, cl_ev)
            self.assertEqual(r_vx_nan[0].shape, (bsz, 9, d_si))
            for t in r_vx_nan:
                self.assertTrue(torch.isfinite(t).all().item(), "vtx_xa outputs must stay finite under >cap ev0 NaNs")
            self.assertTrue(
                torch.equal(r_vx_nan[0][1:], r_vx1[0][1:]),
                "ev0 w_phys NaNs must NOT leak into clean ev1/ev2 vtx_xa token outputs",
            )
            self.assertTrue(
                torch.equal(r_vx_nan[1][1:], r_vx1[1][1:]),
                "ev0 w_phys NaNs must NOT leak into clean ev1/ev2 vtx_xa fov4 outputs",
            )

        # 4. _Gen7MaskFormerTrackHead: >= 16 NaNs in ev0 (> kv_cap=12) -> no OOB, finite, & exact ev1/ev2 isolation
        mf_head = _Gen7MaskFormerTrackHead(d_si=d_si, n_trk_slots=8, emb_dim=16, n_heads=4, kv_cap=12, dropout=0.0).eval()
        cl_trk_emb = torch.randn((n_cl, 16), dtype=torch.float32)
        cl_pl = torch.randint(0, 12, (n_cl,), dtype=torch.int64)
        with torch.no_grad():
            r_mf1 = mf_head(sub_emb, cl_trk_emb, cl_pl, edep, w_phys, cl_ev, va)
            r_mf2 = mf_head(sub_emb, cl_trk_emb, cl_pl, edep, w_phys, cl_ev, va)
            for a, b in zip(r_mf1, r_mf2):
                self.assertTrue(torch.equal(a, b))
            ed_nan = edep.clone()
            ed_nan[:16] = float("nan")
            ed_nan[16:18] = float("inf")
            ed_nan[18:20] = float("-inf")
            r_mf_nan = mf_head(sub_emb, cl_trk_emb, cl_pl, ed_nan, wp_nan, cl_ev, va)
            self.assertEqual(r_mf_nan[0].shape, (n_cl, 8))
            self.assertEqual(r_mf_nan[1].shape, (bsz, 8, d_si))
            self.assertTrue(torch.isfinite(r_mf_nan[0]).all().item(), "mf_head mask logits must stay finite")
            self.assertTrue(torch.isfinite(r_mf_nan[1]).all().item(), "mf_head slot embeddings must stay finite")
            self.assertTrue(
                torch.equal(r_mf_nan[0][n_ev0:], r_mf1[0][n_ev0:]),
                "ev0 NaNs must NOT leak into clean ev1/ev2 mf_head mask logits",
            )
            self.assertTrue(
                torch.equal(r_mf_nan[1][1:], r_mf1[1][1:]),
                "ev0 NaNs must NOT leak into clean ev1/ev2 mf_head slot embeddings",
            )

    def test_phase0c_sync_h2d_phase1_skip_log_and_g741_prod_yamls(self) -> None:
        """Verify pretrain_phase0c sync H2D/pin_memory=False, train_phase1_wsd skip logging, and all 8 G741 YAMLs."""
        import analysis.flavour.gen6.pretrain_phase0c as p0c
        import analysis.flavour.gen6.train_phase1_wsd as tp1

        # 1. pretrain_phase0c: runtime _to_device_dict non_blocking=False + AST check zero non_blocking=True/pin_memory!=False
        rec: list[bool | None] = []

        class _SpyT(torch.Tensor):
            @staticmethod
            def __new__(cls, data: torch.Tensor):
                return torch.Tensor._make_subclass(cls, data, require_grad=False)

            def to(self, *args, **kwargs):
                rec.append(kwargs.get("non_blocking", None))
                return super().to(*args, **kwargs)

        out_p0 = p0c._to_device_dict({"x": _SpyT(torch.zeros((2,))), "meta": 1}, torch.device("cpu"))
        self.assertEqual(out_p0["meta"], 1)
        self.assertEqual(rec, [False])

        tree_p0 = ast.parse(inspect.getsource(p0c))
        pin_count = 0
        for node in ast.walk(tree_p0):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if kw.arg == "non_blocking":
                        self.assertIsInstance(kw.value, ast.Constant)
                        self.assertIs(kw.value.value, False)
                    if kw.arg == "pin_memory":
                        pin_count += 1
                        self.assertIsInstance(kw.value, ast.Constant)
                        self.assertIs(kw.value.value, False)
        self.assertGreaterEqual(pin_count, 2, "Expected >=2 explicit pin_memory=False DataLoader calls in pretrain_phase0c")

        # 2. train_phase1_wsd skip log cadence: skips <= 20 or skips % 10 == 0 on BOTH SAM & standard branches
        src_p1 = inspect.getsource(tp1.Phase1WSDTrainer.train_step)
        self.assertEqual(
            src_p1.count("self.nonfinite_grad_skips <= 20 or (self.nonfinite_grad_skips % 10 == 0)"),
            2,
            "Expected skips <= 20 or % 10 == 0 log cadence on BOTH SAM and standard branches",
        )
        self.assertNotIn("self.nonfinite_grad_skips <= 5 or (self.nonfinite_grad_skips % 50 == 0)", src_p1)

        # 3. Verify ALL 8 tracked gen741_*.yaml configs exist, load cleanly, & have exact expected flags
        all_g741_yamls = (
            ("gen741_small_a_siclean.yaml", (128, 128, 256), "static_mipart_32", (True, False, False)),
            ("gen741_small_a_siclean_lgatr.yaml", (128, 128, 256), "flash_lgatr_32", (True, False, False)),
            ("gen741_small_b_calib_inbore.yaml", (128, 128, 256), "static_mipart_32", (False, True, False)),
            ("gen741_small_c_scint3d.yaml", (128, 128, 256), "static_mipart_32", (False, False, True)),
            ("gen741_small_abc_flagship.yaml", (128, 128, 256), "static_mipart_32", (True, True, True)),
            ("gen741_small_abc_lgatr.yaml", (128, 128, 256), "flash_lgatr_32", (True, True, True)),
            ("gen741_medium_a_siclean_mipart.yaml", (192, 192, 384), "static_mipart_32", (True, False, False)),
            ("gen741_medium_a_siclean_lgatr.yaml", (192, 192, 384), "flash_lgatr_32", (True, False, False)),
        )
        disk_g741 = sorted(p.name for p in CFG_DIR.glob("gen741_*.yaml"))
        self.assertEqual(disk_g741, sorted(x[0] for x in all_g741_yamls))
        for yname, exp_dims, exp_fusion, (exp_a, exp_b, exp_c) in all_g741_yamls:
            ypath = CFG_DIR / yname
            self.assertTrue(ypath.is_file(), f"Missing tracked G741 YAML: {ypath}")
            cfg, _ = load_gen6_yaml_bundle(ypath)
            self.assertEqual((cfg.d_si, cfg.d_cal, cfg.d_fuse), exp_dims)
            self.assertEqual(cfg.gen7_fusion_mode, exp_fusion)
            self.assertTrue(cfg.enable_torch_compile)
            self.assertEqual(cfg.gen741_siclean, exp_a)
            self.assertEqual(cfg.gen741_calib_inbore, exp_b)
            self.assertEqual(cfg.gen741_scint3d, exp_c)
            for k_ret in (
                "gen74_head10_rnla",
                "gen74_elliptical_anchor",
                "gen74_hgpflow_mu_iso",
                "gen74_uncollapse_si_slots",
                "gen74_si_muon_d0_preshower",
            ):
                self.assertFalse(getattr(cfg, k_ret), f"Retired flag {k_ret} must be False in {yname}")


if __name__ == "__main__":
    unittest.main()
