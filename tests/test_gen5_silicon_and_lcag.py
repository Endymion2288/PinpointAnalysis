"""Unit & Health Tests for Gen5 Phase 1 Silicon Tracking (`E2-A..F`),
Weak-Decay `LCAG` (`E2-G`), `Topographs` (`E2-H`), and `E2-I` Oracle (`Stage 332`).

Verifies:
  1. Exact Highland MCS angular variance scaling across 5 mm W plates (`1.427 X0`, `var ~ 1/p^2`).
  2. FISTA/L0 sparse EM core peeling suppresses dense EM core hits relative to isolated MIPs.
  3. All 6 silicon tracker modes (`E2-A..F`) produce finite outputs and finite non-zero gradients.
  4. Strict permutation equivariance & symmetry of `WeakDecayLCAGModule` (`LCAG(P X) == P LCAG(X) P^T`)
     and permutation invariance of `TopographsParentModule`.
  5. `E3-K` Gate-A truth invariance (`atol == 0.0`) & single-event batch-permutation/subset i.i.d.
     invariance (`atol <= 1e-5`) on real `train80k_ht_csr.npz` batches across `E2-E`, `E2-F`, `E2-G`, `E2-H`.
  6. `E3-A` 64-event real-data overfit health (`Acc == 100%`, `Front30 PV XY < 0.30 mm`, zero NaN).
  7. `E2-I` non-deployable oracle safety guard & 100%-purity truth track grouping.
"""

from __future__ import annotations

import math
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.geometry_p0 import X0_W_MM
from analysis.flavour.gen5.losses_and_health import (
    PerBranchEMAGradCapper,
    menon_logit_adjusted_ce,
    zero_offset_student_t_vertex_loss,
)
from analysis.flavour.gen5.seal_and_splits import (
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)
from analysis.flavour.gen5.silicon_tracker import (
    E2_MODES,
    P0_PIXEL_Z_MM,
    SiliconTrackerEncoder,
    compute_silicon_tracker_loss,
    compute_tracking_purity_metrics,
    fista_em_core_peeling,
    highland_mcs_theta_torch,
    highland_w_plate_variance_rad2,
)
from analysis.flavour.gen5.weak_decay_lcag import (
    Gen5E2MultimodalNet,
    MCTruthOracleSiEncoder,
    TopographsParentModule,
    WeakDecayLCAGModule,
    compute_lcag_and_topograph_loss,
    compute_lcag_metrics,
)


def _make_synthetic_silicon_batch(
    bsz: int = 4,
    n_pix: int = 96,
    seed: int = 332,
    device: torch.device = torch.device("cpu"),
) -> dict[str, torch.Tensor]:
    """Build a realistic synthetic P0 silicon + truth batch with straight PV + displaced tau/charm rays."""
    rng = np.random.default_rng(seed)
    xyz = np.zeros((bsz, n_pix, 3), dtype=np.float32)
    pl = np.zeros((bsz, n_pix), dtype=np.int64)
    edep = np.ones((bsz, n_pix), dtype=np.float32)
    npix = np.ones((bsz, n_pix), dtype=np.float32)
    valid = np.zeros((bsz, n_pix), dtype=bool)
    dom_tid = np.zeros((bsz, n_pix), dtype=np.int64)
    origin = np.full((bsz, n_pix), 4, dtype=np.int64)
    parent_tid = np.zeros((bsz, n_pix), dtype=np.int64)
    v_true = np.zeros((bsz, 3), dtype=np.float32)
    sv_true = np.zeros((bsz, 3), dtype=np.float32)
    cal_start = np.zeros((bsz, 3), dtype=np.float32)

    for i in range(bsz):
        vx, vy, vz = rng.uniform(-25.0, 25.0), rng.uniform(-25.0, 5.0), -2995.0
        v_true[i] = [vx, vy, vz]
        sv_true[i] = [vx + 0.4, vy - 0.3, vz + 12.0]
        cal_start[i] = [vx + rng.normal(0.0, 2.0), vy + rng.normal(0.0, 2.0), -2980.0]

        idx = 0
        # 4 PV primary tracks across planes 0..5
        for t in range(4):
            tx, ty = rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04)
            tid_v = 10 + t
            for p in range(6):
                if idx >= n_pix:
                    break
                zp = P0_PIXEL_Z_MM[p]
                xyz[i, idx] = [vx + tx * (zp - vz), vy + ty * (zp - vz), zp]
                pl[i, idx] = p
                edep[i, idx] = float(rng.uniform(0.85, 1.25))
                valid[i, idx] = True
                dom_tid[i, idx] = tid_v
                origin[i, idx] = 0
                parent_tid[i, idx] = 0
                idx += 1

        # 2 displaced weak-decay tracks starting at SV across planes 1..5
        wk_ori = 1 if (i % 2 == 0) else 2
        for t in range(2):
            tx, ty = rng.uniform(-0.06, 0.06), rng.uniform(-0.06, 0.06)
            tid_v = 200 + t
            for p in range(1, 6):
                if idx >= n_pix:
                    break
                zp = P0_PIXEL_Z_MM[p]
                xyz[i, idx] = [sv_true[i, 0] + tx * (zp - sv_true[i, 2]), sv_true[i, 1] + ty * (zp - sv_true[i, 2]), zp]
                pl[i, idx] = p
                edep[i, idx] = float(rng.uniform(0.9, 1.3))
                valid[i, idx] = True
                dom_tid[i, idx] = tid_v
                origin[i, idx] = wk_ori
                parent_tid[i, idx] = 100
                idx += 1

        # 2 gamma->e+e- conversion hits (2x MIP) across planes 2..5
        for t in range(2):
            tx, ty = 0.02 + 0.002 * t, -0.015
            tid_v = 500 + t
            for p in range(2, 6):
                if idx >= n_pix:
                    break
                zp = P0_PIXEL_Z_MM[p]
                xyz[i, idx] = [vx + 1.5 + tx * (zp - P0_PIXEL_Z_MM[2]), vy - 1.0 + ty * (zp - P0_PIXEL_Z_MM[2]), zp]
                pl[i, idx] = p
                edep[i, idx] = 2.15 if p == 2 else 1.05
                valid[i, idx] = True
                dom_tid[i, idx] = tid_v
                origin[i, idx] = 3
                parent_tid[i, idx] = 450
                idx += 1

    return {
        "pix_xyz_mm": torch.from_numpy(xyz).to(device),
        "pix_plane": torch.from_numpy(pl).to(device),
        "pix_edep_mip": torch.from_numpy(edep).to(device),
        "pix_n_pix": torch.from_numpy(npix).to(device),
        "pix_valid": torch.from_numpy(valid).to(device),
        "pix_dom_tid": torch.from_numpy(dom_tid).to(device),
        "pix_origin": torch.from_numpy(origin).to(device),
        "pix_parent_tid": torch.from_numpy(parent_tid).to(device),
        "cal_start_xyz_mm": torch.from_numpy(cal_start).to(device),
        "vertex_xyz_mm": torch.from_numpy(v_true).to(device),
        "vertex_valid": torch.ones(bsz, dtype=torch.bool, device=device),
        "true_sv_xyz_mm": torch.from_numpy(sv_true).to(device),
        "has_true_sv": torch.ones(bsz, dtype=torch.bool, device=device),
        "label_4": torch.tensor([2 if i % 2 == 0 else 1 for i in range(bsz)], dtype=torch.long, device=device),
        "charm_flag": torch.tensor([0 if i % 2 == 0 else 1 for i in range(bsz)], dtype=torch.long, device=device),
    }


def _csr_batch_to_torch(
    np_batch: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in np_batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v).to(device)
    if "pix_mask" in out and "pix_valid" not in out:
        out["pix_valid"] = out["pix_mask"]
    if "bar_mask" in out and "bar_valid" not in out:
        out["bar_valid"] = out["bar_mask"]
    if "spec_mask" in out and "spec_valid" not in out:
        out["spec_valid"] = out["spec_mask"]
    if "vertex_xyz_mm" in out and "vertex_valid" not in out:
        out["vertex_valid"] = torch.isfinite(out["vertex_xyz_mm"]).all(dim=-1)
    return out


class TestGen5SiliconAndLCAG(unittest.TestCase):
    def test_01_highland_mcs_scaling(self) -> None:
        """Verify exact 13.6 MeV Highland MCS scaling per 5 mm tungsten plate (`1.427 X0`)."""
        dx0_1plate = 5.0 / X0_W_MM
        self.assertAlmostEqual(dx0_1plate, 1.42694, places=4)

        th_10 = highland_mcs_theta_torch(torch.tensor(dx0_1plate), p_gev=10.0).item()
        th_20 = highland_mcs_theta_torch(torch.tensor(dx0_1plate), p_gev=20.0).item()
        expected_10 = (0.0136 / 10.0) * math.sqrt(dx0_1plate) * (1.0 + 0.038 * math.log(dx0_1plate))
        self.assertAlmostEqual(th_10, expected_10, places=7)
        # Exact 1/p momentum scaling
        self.assertAlmostEqual(th_10 / th_20, 2.0, places=6)

        v1 = highland_w_plate_variance_rad2(n_plates=1.0, p_gev=10.0).item()
        v2 = highland_w_plate_variance_rad2(n_plates=2.0, p_gev=10.0).item()
        v1_halfp = highland_w_plate_variance_rad2(n_plates=1.0, p_gev=5.0).item()
        self.assertAlmostEqual(v1_halfp / v1, 4.0, places=5)
        # 2 plates > 2x single-plate variance due to positive log(dX0) factor
        self.assertGreater(v2 / v1, 2.0)

    def test_02_fista_em_core_peeling(self) -> None:
        """Verify FISTA/L0 sparse EM core peeling flags dense EM cores and spares isolated MIPs."""
        b, n = 2, 120
        xyz = torch.zeros((b, n, 3), dtype=torch.float32)
        pl = torch.zeros((b, n), dtype=torch.long)
        edep = torch.ones((b, n), dtype=torch.float32)
        valid = torch.ones((b, n), dtype=torch.bool)
        anc = torch.tensor([[0.0, 0.0, -2995.0], [5.0, -5.0, -2995.0]], dtype=torch.float32)

        gen = torch.Generator().manual_seed(42)
        # 100 dense EM core clusters within 1.5 mm of anchor on plane 2 with 2x MIP energy
        xyz[:, :100, 0] = anc[:, None, 0] + torch.randn((b, 100), generator=gen) * 0.8
        xyz[:, :100, 1] = anc[:, None, 1] + torch.randn((b, 100), generator=gen) * 0.8
        xyz[:, :100, 2] = P0_PIXEL_Z_MM[2]
        pl[:, :100] = 2
        edep[:, :100] = 2.0

        # 20 isolated 1x MIP tracks 10 mm away from dense EM core
        xyz[:, 100:, 0] = anc[:, None, 0] + 10.0 + torch.linspace(-2.0, 2.0, 20)[None, :]
        xyz[:, 100:, 1] = anc[:, None, 1] + 8.0
        xyz[:, 100:, 2] = P0_PIXEL_Z_MM[2]
        pl[:, 100:] = 2
        edep[:, 100:] = 1.0

        rho, rmip, is_core = fista_em_core_peeling(xyz, pl, edep, valid, anc)
        self.assertTrue(torch.all(torch.isfinite(rho)))
        self.assertTrue(torch.all(torch.isfinite(rmip)))
        self.assertGreater(float(rho[:, :100].mean()), float(rho[:, 100:].mean()) * 5.0)
        self.assertLess(float(rmip[:, :100].mean()), float(rmip[:, 100:].mean()) * 0.4)
        self.assertTrue(bool(is_core[:, :100].float().mean() > 0.7))
        self.assertTrue(bool(is_core[:, 100:].float().mean() < 0.1))

    def test_03_all_e2a_to_e2f_modes_finite_and_grads(self) -> None:
        """Verify all 6 silicon tracking modes (`E2-A..F`) yield finite outputs, purity metrics & grads."""
        batch = _make_synthetic_silicon_batch(bsz=3, n_pix=96, seed=332)
        for mode in E2_MODES:
            torch.manual_seed(42)
            enc = SiliconTrackerEncoder(mode=mode, hidden_dim=64, out_dim=64, max_tracklets=48, top_k_tokens=16)
            out = enc(
                batch["pix_xyz_mm"],
                batch["pix_plane"],
                batch["pix_edep_mip"],
                batch["pix_n_pix"],
                batch["pix_valid"],
                batch["cal_start_xyz_mm"],
            )
            self.assertEqual(tuple(out["si_event_emb"].shape), (3, 64), msg=mode)
            self.assertTrue(torch.all(torch.isfinite(out["si_event_emb"])), msg=mode)
            self.assertTrue(torch.all(torch.isfinite(out["v_pv_mm"])), msg=mode)
            self.assertTrue(torch.all(torch.isfinite(out["scale_pv_mm"])), msg=mode)

            loss, st = compute_silicon_tracker_loss(out, batch, mode=mode)
            total = loss + 0.1 * out["si_event_emb"].square().mean()
            self.assertTrue(torch.isfinite(total), msg=f"{mode}: {st}")
            total.backward()
            grad_norms = [
                float(p.grad.norm().item())
                for p in enc.parameters()
                if p.requires_grad and p.grad is not None
            ]
            self.assertGreater(len(grad_norms), 5, msg=mode)
            self.assertTrue(all(math.isfinite(g) for g in grad_norms), msg=mode)
            self.assertGreater(sum(grad_norms), 1e-4, msg=mode)

            pm = compute_tracking_purity_metrics(
                out,
                batch["pix_dom_tid"],
                batch["pix_origin"],
                batch["pix_edep_mip"],
                batch["pix_valid"],
                pix_parent_tid=batch["pix_parent_tid"],
            )
            self.assertGreater(pm["n_tracks_eval"], 0.0, msg=mode)

    def test_04_lcag_permutation_equivariance_and_topographs_invariance(self) -> None:
        """Verify exact permutation equivariance `LCAG(P X) == P LCAG(X) P^T` & Topographs invariance."""
        torch.manual_seed(123)
        batch = _make_synthetic_silicon_batch(bsz=2, n_pix=96, seed=77)
        tracker = SiliconTrackerEncoder(mode="e2e_kalman_gnc", hidden_dim=64, out_dim=64, max_tracklets=48, top_k_tokens=12)
        lcag = WeakDecayLCAGModule(in_dim=64, hidden_dim=64, out_dim=64, n_layers=3)
        topo = TopographsParentModule(trk_dim=64, hidden_dim=64, out_dim=64, n_layers=3)
        tracker.eval()
        lcag.eval()
        topo.eval()

        with torch.no_grad():
            si = tracker(
                batch["pix_xyz_mm"], batch["pix_plane"], batch["pix_edep_mip"],
                batch["pix_n_pix"], batch["pix_valid"], batch["cal_start_xyz_mm"],
            )
            out1 = lcag(
                si["si_tokens"], si["top_trk_kin"], si["si_token_mask"],
                w_real=si["top_w_real"], w_hf=si["top_w_hf"], p_conv=si["top_p_conv"],
                ip_sig=si["top_ip_sig"], p_eff_gev=si["top_p_eff_gev"], orig_probs=si["top_orig_probs"],
            )
            topo1 = topo(
                out1, si["top_trk_kin"], si["si_token_mask"],
                w_real=si["top_w_real"], w_hf=si["top_w_hf"], p_conv=si["top_p_conv"],
                ip_sig=si["top_ip_sig"], p_eff_gev=si["top_p_eff_gev"], v_pv_mm=si["v_pv_mm"],
            )

            # Verify exact symmetry L_ij == L_ji
            sym_err = float((out1["lcag_logits"] - out1["lcag_logits"].transpose(1, 2)).abs().max().item())
            self.assertLessEqual(sym_err, 1e-6)

            # Permute track axis arbitrarily
            k = int(si["si_tokens"].shape[1])
            perm = torch.tensor([5, 0, 11, 2, 8, 1, 9, 4, 7, 3, 10, 6][:k], dtype=torch.long)
            inv_perm = torch.argsort(perm)

            out2 = lcag(
                si["si_tokens"][:, perm], si["top_trk_kin"][:, perm], si["si_token_mask"][:, perm],
                w_real=si["top_w_real"][:, perm], w_hf=si["top_w_hf"][:, perm], p_conv=si["top_p_conv"][:, perm],
                ip_sig=si["top_ip_sig"][:, perm], p_eff_gev=si["top_p_eff_gev"][:, perm], orig_probs=si["top_orig_probs"][:, perm],
            )
            topo2 = topo(
                out2, si["top_trk_kin"][:, perm], si["si_token_mask"][:, perm],
                w_real=si["top_w_real"][:, perm], w_hf=si["top_w_hf"][:, perm], p_conv=si["top_p_conv"][:, perm],
                ip_sig=si["top_ip_sig"][:, perm], p_eff_gev=si["top_p_eff_gev"][:, perm], v_pv_mm=si["v_pv_mm"],
            )

            # Unpermute LCAG matrix back: P^T LCAG(P X) P == LCAG(X)
            lcag_unperm = out2["lcag_logits"][:, inv_perm][:, :, inv_perm]
            eq_err = float((out1["lcag_logits"] - lcag_unperm).abs().max().item())
            ev_err = float((out1["lcag_event_emb"] - out2["lcag_event_emb"]).abs().max().item())
            topo_err = float((topo1["topograph_event_emb"] - topo2["topograph_event_emb"]).abs().max().item())
            self.assertLessEqual(eq_err, 1e-4, msg=f"LCAG equivariance err={eq_err}")
            self.assertLessEqual(ev_err, 1e-4, msg=f"LCAG summary invariance err={ev_err}")
            self.assertLessEqual(topo_err, 1e-4, msg=f"Topographs invariance err={topo_err}")

        # Verify finite LCAG + Topographs training loss & gradients
        lcag.train()
        topo.train()
        si = tracker(
            batch["pix_xyz_mm"], batch["pix_plane"], batch["pix_edep_mip"],
            batch["pix_n_pix"], batch["pix_valid"], batch["cal_start_xyz_mm"],
        )
        lo = lcag(
            si["si_tokens"], si["top_trk_kin"], si["si_token_mask"],
            w_real=si["top_w_real"], w_hf=si["top_w_hf"], p_conv=si["top_p_conv"],
            ip_sig=si["top_ip_sig"], p_eff_gev=si["top_p_eff_gev"], orig_probs=si["top_orig_probs"],
        )
        to = topo(
            lo, si["top_trk_kin"], si["si_token_mask"],
            w_real=si["top_w_real"], w_hf=si["top_w_hf"], p_conv=si["top_p_conv"],
            ip_sig=si["top_ip_sig"], p_eff_gev=si["top_p_eff_gev"], v_pv_mm=si["v_pv_mm"],
        )
        loss_lt, st_lt = compute_lcag_and_topograph_loss(lo, to, si["top_trk_cl_idx"], si["si_token_mask"], batch)
        self.assertTrue(torch.isfinite(loss_lt), msg=str(st_lt))
        loss_lt.backward()
        lm = compute_lcag_metrics(
            lo, si["top_trk_cl_idx"], si["si_token_mask"],
            batch["pix_dom_tid"], batch["pix_origin"], batch["pix_edep_mip"], batch["pix_valid"],
            pix_parent_tid=batch["pix_parent_tid"],
        )
        self.assertGreater(lm["lcag_n_pairs"], 0.0)

    def test_05_e3k_gate_a_truth_and_iid_invariance_real_csr(self) -> None:
        """E3-K Gate-A (`atol == 0.0` truth invariance) & i.i.d. invariance on real `train80k_ht_csr.npz`."""
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            sh = open_fast_csr_shard("train80k")
            f30_idx = np.flatnonzero(sh["has_front30_obs"].astype(bool))[:4]
            sc_idx = np.flatnonzero(~sh["has_front30_obs"].astype(bool))[:4]
            idx = np.concatenate([f30_idx, sc_idx])
            raw = sh.get_batch(idx, max_pix=1024, max_bars=512, max_spec=32, include_cal_grid=False, include_flanks=True, include_truth=False)
            dev_cpu = torch.device("cpu")
            dev_run = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch_cpu = _csr_batch_to_torch(raw, dev_cpu)
            batch_run = _csr_batch_to_torch(raw, dev_run)

            for rung_id in ("E2-E", "E2-F", "E2-G", "E2-H"):
                torch.manual_seed(42)
                # 1. Exact bitwise atol=0.0 on FULL Gen5E2MultimodalNet (CPU deterministic)
                model_cpu = Gen5E2MultimodalNet(rung_id=rung_id, d_model=64, z_dim=128, max_tracklets=48, top_k_tokens=16).to(dev_cpu)
                res_truth_full = verify_gen5_truth_invariance(model_cpu, batch_cpu, atol=0.0)
                self.assertTrue(res_truth_full["passed"], msg=f"{rung_id} full CPU")
                self.assertEqual(res_truth_full["max_abs_diff"], 0.0, msg=f"{rung_id} full CPU")

                # 2. Exact bitwise atol=0.0 on our silicon+LCAG+Topographs encoder on GPU/CUDA
                model_run = model_cpu.to(dev_run)
                res_truth_si = verify_gen5_truth_invariance(model_run.si_adapter_mod, batch_run, atol=0.0)
                self.assertTrue(res_truth_si["passed"], msg=f"{rung_id} si GPU")
                self.assertEqual(res_truth_si["max_abs_diff"], 0.0, msg=f"{rung_id} si GPU")

                # 3. Single-event batch-permutation & subset i.i.d. invariance on GPU/CUDA
                res_iid = verify_single_event_iid_invariance(model_run, batch_run, atol=1e-5)
                self.assertTrue(res_iid["passed"], msg=f"{rung_id}: {res_iid}")
            self.assertEqual(len(guard.violations), 0)

    def test_06_e3a_overfit_64_real_front30_health(self) -> None:
        """E3-A 64-event real MC 10085-10088 overfit health: Acc == 100%, Front30 PV XY < 0.30 mm & grad cap <= 0.50."""
        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            sh = open_fast_csr_shard("train80k")
            f30 = sh["has_front30_obs"].astype(bool)
            lbl = sh["label_4"]
            # Balanced 64-event Front30_obs batch (16 per class)
            picks = [np.flatnonzero(f30 & (lbl == c))[:16] for c in range(4)]
            idx = np.concatenate(picks)
            raw = sh.get_batch(idx, max_pix=1024, max_bars=512, max_spec=32, include_cal_grid=False, include_flanks=True, include_truth=True)
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch = _csr_batch_to_torch(raw, dev)

            torch.manual_seed(42)
            model = Gen5E2MultimodalNet(rung_id="E2-H", d_model=96, z_dim=192, dropout=0.0, max_tracklets=48, top_k_tokens=16).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=0.0)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=200, eta_min=2.0e-4)
            capper = PerBranchEMAGradCapper(cap_ratio=0.50, ema_beta=0.85, project_conflicts=True)
            branch_groups = model.shared_branch_groups()
            y4 = batch["label_4"].long()
            y7 = batch["label_7"].long()
            v_true = batch["vertex_xyz_mm"].float()
            vv = batch["vertex_valid"].bool()

            model.train()
            acc = 0.0
            med_dxy = 999.0
            max_cap_ratio = 0.0
            last_gammas: dict[str, float] = {}
            for step in range(200):
                opt.zero_grad(set_to_none=True)
                out = model(batch)
                l_ce = menon_logit_adjusted_ce(
                    out["logits7"], y7, marginal_7_to_4=True, label_4=y4, tau_adjust=0.0
                )
                l_pv = zero_offset_student_t_vertex_loss(
                    out["v_pv_mm"], out["scale_pv_mm"], v_true, vv, df=3.0, min_scale_mm=0.05
                )
                # XY-prioritized Huber warm-start matching Front30 sub-mm transverse precision
                l_pv_xy = F.smooth_l1_loss(out["v_pv_mm"][vv, :2], v_true[vv, :2], beta=0.15)
                l_pv_z = F.smooth_l1_loss(out["v_pv_mm"][vv, 2], v_true[vv, 2], beta=1.0)
                l_si, _ = compute_silicon_tracker_loss(
                    {k[3:]: v for k, v in out.items() if k.startswith("si_")},
                    batch,
                    mode="e2e_kalman_gnc",
                    include_pv_loss=False,
                )
                l_lt, _ = compute_lcag_and_topograph_loss(
                    {k[3:]: v for k, v in out.items() if k.startswith("si_lcag_")},
                    {k[3:]: v for k, v in out.items() if k.startswith("si_parent_") or k == "si_topograph_event_emb"},
                    out["si_top_trk_cl_idx"],
                    out["si_si_token_mask"],
                    batch,
                )
                aux_dict = {
                    "aux_pv": 0.25 * l_pv + 0.65 * l_pv_xy + 0.10 * l_pv_z,
                    "e2_track": 0.12 * l_si,
                    "e2_lcag": 0.12 * l_lt,
                }
                self.assertTrue(torch.isfinite(l_ce), msg=f"Non-finite l_ce at step {step}")
                if step % 6 == 0:
                    tel = capper.backward_with_cap(model, l_ce, aux_dict, branch_groups=branch_groups)
                    max_cap_ratio = max(max_cap_ratio, float(tel["max_post_cap_ratio"]))
                    for ak in aux_dict:
                        gs = [
                            float(tel["branches"][bn]["aux"][ak]["gamma"])
                            for bn in branch_groups
                            if bn in tel["branches"] and ak in tel["branches"][bn].get("aux", {})
                        ]
                        if gs:
                            last_gammas[ak] = min(gs)
                else:
                    # Keep dedicated PV head active on non-cap steps while primary CE stays dominant
                    total = l_ce + sum(
                        max(last_gammas.get(ak, 0.5), 0.30 if ak == "aux_pv" else 0.05) * av
                        for ak, av in aux_dict.items()
                    )
                    total.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()
                sched.step()

                if step >= 35:
                    pred = out["probs4"].argmax(dim=-1)
                    acc = float((pred == y4).float().mean().item())
                    dxy = torch.hypot(out["v_pv_mm"][:, 0] - v_true[:, 0], out["v_pv_mm"][:, 1] - v_true[:, 1])
                    med_dxy = float(torch.median(dxy).item())
                    if acc >= 1.0 and med_dxy < 0.28:
                        break

            self.assertEqual(acc, 1.0, msg=f"E3-A 64-ev overfit failed: Acc={acc:.3f}, med_dxy={med_dxy:.3f} mm")
            self.assertLess(med_dxy, 0.30, msg=f"E3-A 64-ev Front30 PV XY too large: {med_dxy:.3f} mm")
            self.assertLessEqual(max_cap_ratio, 0.505, msg=f"Grad cap violated: {max_cap_ratio:.4f}")
            self.assertEqual(len(guard.violations), 0)

    def test_07_e2i_oracle_guard_and_perfect_purity(self) -> None:
        """Verify `E2-I` Oracle blocks accidental deployment and yields 100% purity when acknowledged."""
        with self.assertRaises(RuntimeError):
            MCTruthOracleSiEncoder(acknowledge_non_deployable_oracle=False)

        batch = _make_synthetic_silicon_batch(bsz=2, n_pix=96, seed=99)
        oracle = MCTruthOracleSiEncoder(out_dim=64, max_oracle_tracks=16, acknowledge_non_deployable_oracle=True)
        self.assertTrue(oracle.NON_DEPLOYABLE_ORACLE)
        out = oracle(
            batch["pix_xyz_mm"],
            batch["pix_plane"],
            batch["pix_edep_mip"],
            batch["pix_valid"],
            batch["pix_dom_tid"],
            batch["pix_origin"],
            batch["cal_start_xyz_mm"],
            pix_parent_tid=batch["pix_parent_tid"],
        )
        self.assertTrue(torch.all(torch.isfinite(out["si_event_emb"])))
        self.assertEqual(float(out["oracle_purity"].mean().item()), 1.0)
        # Verify truth-grouped PV matches synthetic true PV to < 0.05 mm!
        dxy = torch.hypot(out["v_pv_mm"][:, 0] - batch["vertex_xyz_mm"][:, 0], out["v_pv_mm"][:, 1] - batch["vertex_xyz_mm"][:, 1])
        self.assertLess(float(dxy.max().item()), 0.05)

        # Verify strictly FLAVOUR-BLIND oracle: swapping tau (1) <-> charm (2) origin labels gives exact 0.0 diff!
        swapped_ori = batch["pix_origin"].clone()
        swapped_ori = torch.where(batch["pix_origin"] == 1, torch.full_like(swapped_ori, 2), torch.where(batch["pix_origin"] == 2, torch.ones_like(swapped_ori), swapped_ori))
        oracle.eval()
        with torch.no_grad():
            o1 = oracle(
                batch["pix_xyz_mm"], batch["pix_plane"], batch["pix_edep_mip"], batch["pix_valid"],
                batch["pix_dom_tid"], batch["pix_origin"], batch["cal_start_xyz_mm"],
                pix_parent_tid=batch["pix_parent_tid"],
            )
            o2 = oracle(
                batch["pix_xyz_mm"], batch["pix_plane"], batch["pix_edep_mip"], batch["pix_valid"],
                batch["pix_dom_tid"], swapped_ori, batch["cal_start_xyz_mm"],
                pix_parent_tid=batch["pix_parent_tid"],
            )
            fb_diff = float((o1["si_event_emb"] - o2["si_event_emb"]).abs().max().item())
            self.assertEqual(fb_diff, 0.0, msg=f"E2-I oracle leaked tau-vs-charm origin label! diff={fb_diff}")

    def test_08_e2_anti_collapse_health(self) -> None:
        """Stage 332 Mandatory Pre-Flight Anti-Collapse Gate (E1-E4 + P1-P3 end-to-end on real Front30_obs 64-ev)."""
        from pathlib import Path
        from analysis.flavour.gen5.geometry_p0 import load_geometry_p0
        from analysis.flavour.gen5.phase1_multimodal_3d import Phase1TrainConfig, train_phase1_rung
        from analysis.flavour.gen5.run_phase1_e1_ladder import (
            _precompute_shard_aux_features,
            _precompute_shard_pv_anchors,
        )
        from analysis.flavour.gen5.run_phase1_e2_ladder import (
            E2_CKPT_DIR,
            FastPrefetchCSRLoader,
            _build_e2_aux_loss_fn,
        )

        cal_ckpt = E2_CKPT_DIR / "e1_e_s42.pt"
        self.assertTrue(cal_ckpt.is_file(), msg=f"Missing audited E1-E checkpoint: {cal_ckpt}")

        with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
            geom = load_geometry_p0()
            sh = open_fast_csr_shard("train80k", geom=geom)
            f30 = sh["has_front30_obs"].astype(bool)
            lbl = sh["label_4"]
            idx = np.concatenate([np.flatnonzero(f30 & (lbl == c))[:16] for c in range(4)])

            # Precompute exact pure-obs anchors & aux features for these 64 events
            anc, hsi = _precompute_shard_pv_anchors(sh, geom)
            sf, gf = _precompute_shard_aux_features(sh)
            sv_xyz = np.stack([sh["true_sv_x_mm"], sh["true_sv_y_mm"], sh["true_sv_z_mm"]], axis=1).astype(np.float32)

            tr_loader = FastPrefetchCSRLoader(
                sh, idx, batch_size=64, shuffle=False, max_pix=1024, max_bars=1, max_spec=32,
                include_truth=True, bal_ht_weights=np.ones(len(sh), dtype=np.float32), extra_sv_xyz=sv_xyz,
                use_scint_grid=True, v_anchor_mm=anc, has_si_obs=hsi, spec_feat=sf, global_feat=gf,
            )
            pure_loader = FastPrefetchCSRLoader(
                sh, idx, batch_size=64, shuffle=False, max_pix=1024, max_bars=1, max_spec=32,
                include_truth=False,
                use_scint_grid=True, v_anchor_mm=anc, has_si_obs=hsi, spec_feat=sf, global_feat=gf,
            )
            dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            batch_tr = {k: v.to(dev) for k, v in tr_loader._build_one_batch(idx).items()}
            batch_pure_cpu = pure_loader._build_one_batch(idx[:8])
            batch_pure = {k: v.to(dev) for k, v in pure_loader._build_one_batch(idx).items()}

            class _RepeatSingleBatchLoader:
                def __init__(self, b_dict, steps: int = 1):
                    self._b = b_dict
                    self._steps = int(steps)

                def __len__(self) -> int:
                    return self._steps

                def __iter__(self):
                    for _ in range(self._steps):
                        yield self._b

            def _f30_prim_fn(out_d, b_d):
                f30_w = b_d["has_front30_obs"].float()
                y4_b = b_d["label_4"].long()
                y7_b = b_d["label_7"].long()
                return 0.40 * menon_logit_adjusted_ce(
                    out_d["f30_logits7"].float(), y7_b, marginal_7_to_4=True, label_4=y4_b, tau_adjust=0.0, sample_weight=f30_w
                )

            # 1. E2-E: frozen E1-E calorimeter alive (|d_lg7_nocal| > 0.15), gated_pur_strict >= 40%, PV XY <= 0.45 mm, Gate-A = 0.0
            torch.manual_seed(42)
            m_e = Gen5E2MultimodalNet(
                rung_id="E2-E", d_model=128, z_dim=256, dropout=0.0, max_tracklets=96, top_k_tokens=20,
                cal_ckpt_path=cal_ckpt, freeze_cal_encoder=True,
            ).to(dev)
            cfg_e = Phase1TrainConfig(
                epochs=80, batch_size=64, lr=2.0e-3, weight_decay=0.0, grad_cap_ratio=0.50, grad_cap_every=8,
                use_amp=(dev.type == "cuda"), seed=42, pv_loss_weight=0.30, sv_loss_weight=0.12,
                aux_custom_weight=0.28, enable_default_sv_reg=False,
            )
            train_phase1_rung(
                m_e, _RepeatSingleBatchLoader(batch_tr, steps=1), dev, cfg=cfg_e,
                extra_aux_loss_fn=_build_e2_aux_loss_fn("E2-E", "e2e_kalman_gnc"),
                extra_primary_loss_fn=_f30_prim_fn, rung_name="test08_E2E",
            )
            m_e.eval()
            with torch.no_grad():
                out_e = m_e(batch_pure)
                b_nocal = dict(batch_pure)
                b_nocal["scint_pe_grid"] = torch.zeros_like(batch_pure["scint_pe_grid"])
                d_nocal = float((m_e(b_nocal)["logits7"] - out_e["logits7"]).abs().mean().item())
                si_sub = {k[3:]: v for k, v in out_e.items() if k.startswith("si_")}
                pm_e = compute_tracking_purity_metrics(
                    si_sub, batch_tr["pix_dom_tid"], batch_tr["pix_origin"],
                    batch_tr["pix_edep_mip"], batch_tr["pix_valid"],
                )
                v_true = batch_tr["vertex_xyz_mm"].float()
                med_dxy = float(torch.median(torch.hypot(out_e["v_pv_mm"][:, 0] - v_true[:, 0], out_e["v_pv_mm"][:, 1] - v_true[:, 1])).item())
            m_e.to("cpu")
            gate_e = verify_gen5_truth_invariance(m_e, batch_pure_cpu, atol=0.0)
            self.assertEqual(gate_e["max_abs_diff"], 0.0, msg=f"E2-E Gate-A failed: {gate_e}")
            self.assertGreater(d_nocal, 0.15, msg=f"Calorimeter dead! |d_lg7_nocal|={d_nocal:.4f}")
            self.assertGreaterEqual(pm_e["gated_purity_strict"] * 100.0, 40.0, msg=f"E2-E gated_pur_strict={pm_e['gated_purity_strict']*100:.2f}% < 40%")
            self.assertLessEqual(med_dxy, 0.45, msg=f"E2-E F30 PV XY={med_dxy:.3f} mm > 0.45 mm")

            # 2. E2-F (MaskFormer): QK-Norm keeps max|mf_mask_logits| <= 20.0 & trk_mask_frac >= 0.30
            torch.manual_seed(42)
            m_f = Gen5E2MultimodalNet(
                rung_id="E2-F", d_model=128, z_dim=256, dropout=0.0, max_tracklets=96, top_k_tokens=20,
                cal_ckpt_path=cal_ckpt, freeze_cal_encoder=True,
            ).to(dev)
            cfg_f = Phase1TrainConfig(
                epochs=40, batch_size=64, lr=1.5e-3, weight_decay=0.0, grad_cap_ratio=0.50, grad_cap_every=8,
                use_amp=(dev.type == "cuda"), seed=42, pv_loss_weight=0.30, sv_loss_weight=0.12,
                aux_custom_weight=0.28, enable_default_sv_reg=False,
            )
            train_phase1_rung(
                m_f, _RepeatSingleBatchLoader(batch_tr, steps=1), dev, cfg=cfg_f,
                extra_aux_loss_fn=_build_e2_aux_loss_fn("E2-F", "e2f_maskformer"),
                extra_primary_loss_fn=_f30_prim_fn, rung_name="test08_E2F",
            )
            m_f.eval()
            with torch.no_grad():
                out_f = m_f(batch_pure)
                mf_max = float(out_f["si_mf_mask_logits"].abs().max().item())
                trk_frac = float(out_f["si_trk_mask"].float().mean().item())
            self.assertLessEqual(mf_max, 20.05, msg=f"MaskFormer logit explosion! max|ml|={mf_max:.2f}")
            self.assertGreaterEqual(trk_frac, 0.30, msg=f"MaskFormer query collapse! trk_mask_frac={trk_frac:.3f}")

            # 3. E2-H (LCAG + Topographs): non-constant >= 3 LCAG classes predicted & lcag_mF1 >= 0.35
            torch.manual_seed(42)
            m_h = Gen5E2MultimodalNet(
                rung_id="E2-H", d_model=128, z_dim=256, dropout=0.0, max_tracklets=96, top_k_tokens=20,
                cal_ckpt_path=cal_ckpt, freeze_cal_encoder=True,
            ).to(dev)
            cfg_h = Phase1TrainConfig(
                epochs=90, batch_size=64, lr=2.0e-3, weight_decay=0.0, grad_cap_ratio=0.50, grad_cap_every=8,
                use_amp=(dev.type == "cuda"), seed=42, pv_loss_weight=0.30, sv_loss_weight=0.12,
                aux_custom_weight=0.35, enable_default_sv_reg=False,
            )
            train_phase1_rung(
                m_h, _RepeatSingleBatchLoader(batch_tr, steps=1), dev, cfg=cfg_h,
                extra_aux_loss_fn=_build_e2_aux_loss_fn("E2-H", "e2e_kalman_gnc"),
                extra_primary_loss_fn=_f30_prim_fn, rung_name="test08_E2H",
            )
            m_h.eval()
            with torch.no_grad():
                out_h = m_h(batch_pure)
                lcag_sub = {k[3:]: v for k, v in out_h.items() if k.startswith("si_lcag_")}
                tm = out_h["si_si_token_mask"]
                pm = tm[:, :, None] & tm[:, None, :] & (~torch.eye(tm.shape[1], dtype=torch.bool, device=dev)[None])
                pred_cls = out_h["si_lcag_logits"][pm].argmax(dim=-1)
                n_distinct = int(torch.unique(pred_cls).numel())
                lm_h = compute_lcag_metrics(
                    lcag_sub, out_h["si_top_trk_cl_idx"], tm,
                    batch_tr["pix_dom_tid"], batch_tr["pix_origin"],
                    batch_tr["pix_edep_mip"], batch_tr["pix_valid"],
                )
            self.assertGreaterEqual(n_distinct, 3, msg=f"LCAG constant collapse! distinct_cls={n_distinct}")
            self.assertGreaterEqual(lm_h["lcag_macro_f1"], 0.35, msg=f"LCAG macro F1 too low: {lm_h}")
            self.assertEqual(len(guard.violations), 0)


if __name__ == "__main__":
    unittest.main()
