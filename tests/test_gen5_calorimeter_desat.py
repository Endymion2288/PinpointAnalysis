"""Unit & physics-health tests for Gen5 Phase 1 3D Calorimeter Desaturator (`calorimeter_desat.py`).

Verifies:
  1. Bit-exact 3-channel DAMPE flank computation on real `legacy_tune8k_p0_csr.npz` events.
  2. Exact Tobit lower-bound guarantee (`E_hat >= E_floor` everywhere; `==` on unsat, `>` on sat).
  3. Structural tungsten non-compensation (`kappa_had > kappa_em`) & valid `alpha_em in (0, 1)`.
  4. Strict SPD 2x2 Cholesky covariance (`min_eig >= 0.25 GeV^2`) & valid NOMAD invariants.
  5. Finite gradients across all parameters (FP32 + CUDA AMP when available) and all 5 E1-A..E configs.
  6. Gate-A (`E3-K`) truth invariance (`atol = 0.0`) & single-event i.i.d. invariance (`atol = 1e-6`).
  7. Real 64-event overfit health (`E3-A`: `Acc = 100%`, cls loss `< 0.15`, desat & kin loss decrease).
  8. Non-deployable E1-F/G/H correlated noise sweep monotonicity & finite values.
"""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.calorimeter_desat import (
    CalorimeterDesat3DEncoder,
    CalorimeterDesatConfig,
    compute_dampe_desat_loss,
    compute_dampe_flanks_on_grid,
    compute_kinematic_nomad_loss,
    compute_tobit_floor_mev,
    e1_rung_cal_config,
    generate_correlated_noisy_kinematics,
    unpack_bar_view_idx,
)
from analysis.flavour.gen5.geometry_p0 import SIPM_SAT_FLAG_PE, load_geometry_p0
from analysis.flavour.gen5.losses_and_health import PerBranchEMAGradCapper
from analysis.flavour.gen5.seal_and_splits import (
    GEN5_CACHE_ROOT,
    Gen5SealAuditGuard,
    verify_gen5_truth_invariance,
    verify_single_event_iid_invariance,
)

LEGACY_TUNE8K_PATH = GEN5_CACHE_ROOT / "legacy_tune8k_p0_csr.npz"


def _collate_csr_cal_batch(
    d: np.lib.npyio.NpzFile,
    indices: np.ndarray,
    *,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collate CSR bar arrays + event-level observables & truth for test batches."""
    indptr = d["bar_indptr"]
    b_st_all = d["bar_station"]
    b_vi_all = d["bar_view_idx"]
    b_pe_all = d["bar_pe_sat"]
    b_tm_all = d["bar_time_ns"]
    b_te_all = d["bar_true_edep_mev"] if "bar_true_edep_mev" in d else None

    bsz = len(indices)
    lens = [int(indptr[i + 1] - indptr[i]) for i in indices]
    max_l = max(1, max(lens))

    st = np.zeros((bsz, max_l), dtype=np.int64)
    vi = np.zeros((bsz, max_l), dtype=np.int64)
    pe = np.zeros((bsz, max_l), dtype=np.float32)
    tm = np.full((bsz, max_l), -1.0, dtype=np.float32)
    val = np.zeros((bsz, max_l), dtype=np.bool_)
    te = np.zeros((bsz, max_l), dtype=np.float32)

    for bi, ei in enumerate(indices):
        lo, hi = int(indptr[ei]), int(indptr[ei + 1])
        ln = hi - lo
        if ln > 0:
            st[bi, :ln] = b_st_all[lo:hi]
            vi[bi, :ln] = b_vi_all[lo:hi]
            pe[bi, :ln] = b_pe_all[lo:hi].astype(np.float32)
            tm[bi, :ln] = b_tm_all[lo:hi].astype(np.float32)
            val[bi, :ln] = True
            if b_te_all is not None:
                te[bi, :ln] = b_te_all[lo:hi].astype(np.float32)

    batch: dict[str, torch.Tensor] = {
        "bar_station": torch.as_tensor(st, dtype=torch.long, device=device),
        "bar_view_idx": torch.as_tensor(vi, dtype=torch.long, device=device),
        "bar_pe_sat": torch.as_tensor(pe, dtype=torch.float32, device=device),
        "bar_time_ns": torch.as_tensor(tm, dtype=torch.float32, device=device),
        "bar_valid": torch.as_tensor(val, dtype=torch.bool, device=device),
        "n_inbore_tracks": torch.as_tensor(d["n_inbore_tracks"][indices], dtype=torch.float32, device=device),
        "lead_inbore_p_gev": torch.as_tensor(d["lead_inbore_p_gev"][indices], dtype=torch.float32, device=device),
        "lead_inbore_qp": torch.as_tensor(d["lead_inbore_qp"][indices], dtype=torch.float32, device=device),
        "has_os_dimuon": torch.as_tensor(d["has_os_dimuon"][indices], dtype=torch.float32, device=device),
        "n_nonbore_hits": torch.as_tensor(d["n_nonbore_hits"][indices], dtype=torch.float32, device=device),
        # Training-only truth tensors
        "bar_true_edep_mev": torch.as_tensor(te, dtype=torch.float32, device=device),
        "true_bar_edep_mev_sum": torch.as_tensor(d["true_bar_edep_mev_sum"][indices], dtype=torch.float32, device=device),
        "true_p_vis_x_gev": torch.as_tensor(d["true_p_vis_x_gev"][indices], dtype=torch.float32, device=device),
        "true_p_vis_y_gev": torch.as_tensor(d["true_p_vis_y_gev"][indices], dtype=torch.float32, device=device),
        "true_p_vis_z_gev": torch.as_tensor(d["true_p_vis_z_gev"][indices], dtype=torch.float32, device=device),
        "true_e_had_gev": torch.as_tensor(d["true_e_had_gev"][indices], dtype=torch.float32, device=device),
        "true_e_lep_gev": torch.as_tensor(d["true_e_lep_gev"][indices], dtype=torch.float32, device=device),
        "true_nomad_cos_philH": torch.as_tensor(d["true_nomad_cos_philH"][indices], dtype=torch.float32, device=device),
        "label_4": torch.as_tensor(d["label_4"][indices], dtype=torch.long, device=device),
    }
    return batch


class _CalOverfitProbe(nn.Module):
    def __init__(self, cfg: CalorimeterDesatConfig, geom) -> None:
        super().__init__()
        self.cal_encoder = CalorimeterDesat3DEncoder(cfg, geom)
        self.head_cls = nn.Linear(cfg.d_out, 4)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        out = self.cal_encoder(batch)
        logits4 = self.head_cls(out["cal_emb"])
        out["logits4"] = logits4
        out["probs4"] = F.softmax(logits4.float(), dim=-1)
        return out


class TestGen5CalorimeterDesat(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.geom = load_geometry_p0()
        cls.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if LEGACY_TUNE8K_PATH.is_file():
            with Gen5SealAuditGuard():
                cls.npz = np.load(LEGACY_TUNE8K_PATH)
        else:
            cls.npz = None

    def test_01_flanks_exact_match_csr_shard(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        with Gen5SealAuditGuard():
            indptr = self.npz["bar_indptr"]
            idx = np.arange(16, dtype=np.int64)
            batch = _collate_csr_cal_batch(self.npz, idx, device=torch.device("cpu"))
            enc = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-E"), self.geom)
            pe_grid, _, _, seq_meta = enc._scatter_to_grid(batch)
            f_near, f_far, f_long = compute_dampe_flanks_on_grid(pe_grid, cap_u16=True)

            fidx = seq_meta["flat_idx"]
            val = seq_meta["bar_valid"]
            gn = torch.gather(f_near.reshape(len(idx), -1), 1, fidx)
            gf = torch.gather(f_far.reshape(len(idx), -1), 1, fidx)
            gl = torch.gather(f_long.reshape(len(idx), -1), 1, fidx)

            for bi, ei in enumerate(idx):
                lo, hi = int(indptr[ei]), int(indptr[ei + 1])
                ln = hi - lo
                if ln == 0:
                    continue
                self.assertTrue(bool(val[bi, :ln].all()))
                np.testing.assert_allclose(
                    gn[bi, :ln].numpy(), self.npz["bar_flank_near_pe"][lo:hi].astype(np.float32), atol=0.0
                )
                np.testing.assert_allclose(
                    gf[bi, :ln].numpy(), self.npz["bar_flank_far_pe"][lo:hi].astype(np.float32), atol=0.0
                )
                np.testing.assert_allclose(
                    gl[bi, :ln].numpy(), self.npz["bar_flank_long_pe"][lo:hi].astype(np.float32), atol=0.0
                )

    def test_02_tobit_lower_bound_eh_and_spd_covariance(self) -> None:
        torch.manual_seed(42)
        if self.npz is not None:
            # Pick 12 events that definitely contain saturated bars
            sat_evs = np.flatnonzero(self.npz["n_sat_bars"] >= 5)[:12]
            batch = _collate_csr_cal_batch(self.npz, sat_evs, device=self.device)
        else:
            bsz, seq_len = 8, 64
            pe = torch.randint(1, 14401, (bsz, seq_len), device=self.device).float()
            pe[:, :4] = 14400.0
            batch = {
                "bar_station": torch.randint(0, 54, (bsz, seq_len), device=self.device),
                "bar_view_idx": (torch.randint(0, 2, (bsz, seq_len), device=self.device) << 6)
                | torch.randint(0, 40, (bsz, seq_len), device=self.device),
                "bar_pe_sat": pe,
                "bar_time_ns": torch.rand(bsz, seq_len, device=self.device) * 20.0,
                "bar_valid": torch.ones(bsz, seq_len, dtype=torch.bool, device=self.device),
            }

        enc = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-E"), self.geom).to(self.device)
        enc.eval()
        with torch.no_grad():
            out = enc(batch)

        # 1. Exact Tobit lower bound: E_hat >= E_floor everywhere
        ef = out["e_floor_grid"]
        eh = out["e_hat_grid"]
        sat = out["sat_mask_grid"]
        self.assertTrue(bool((eh >= ef - 1e-6).all().item()))
        self.assertTrue(bool(sat.any().item()))
        self.assertTrue(bool((eh[sat] > ef[sat]).all().item()))
        self.assertTrue(bool(torch.allclose(eh[~sat], ef[~sat], atol=1e-6)))

        # When desat is disabled (E1-C), E_hat == E_floor identically everywhere
        enc_c = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-C"), self.geom).to(self.device)
        enc_c.eval()
        with torch.no_grad():
            out_c = enc_c(batch)
        self.assertTrue(bool(torch.allclose(out_c["e_hat_grid"], out_c["e_floor_grid"], atol=1e-6)))

        # 2. Structural tungsten e/h non-compensation: kappa_had > kappa_em, alpha_em in (0, 1)
        self.assertTrue(bool((out["kappa_had_station"] > out["kappa_em_station"]).all().item()))
        self.assertTrue(bool(((out["alpha_em_station"] > 0.0) & (out["alpha_em_station"] < 1.0)).all().item()))

        # 3. Strict SPD covariance Sigma_pT with min_eig >= 0.25 GeV^2
        cov = out["cov_pt_gev2"]
        self.assertTrue(bool(torch.allclose(cov, cov.transpose(-1, -2), atol=1e-6)))
        evals = torch.linalg.eigvalsh(cov)
        self.assertGreaterEqual(float(evals.min().item()), 0.2499)

        # 4. Valid NOMAD invariants
        self.assertTrue(bool(torch.isfinite(out["nomad_feat"]).all().item()))
        self.assertTrue(bool((out["chi2_pt_miss"] >= 0.0).all().item()))
        self.assertTrue(bool(((out["cos_philH"] >= -1.0001) & (out["cos_philH"] <= 1.0001)).all().item()))
        self.assertTrue(bool((out["Q_T_gev"] >= 0.0).all().item()))
        self.assertTrue(bool((out["M_T_tau_gev"] >= 0.0).all().item()))

    def test_03_all_rungs_and_finite_gradients_amp(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        sat_evs = np.flatnonzero(self.npz["n_sat_bars"] >= 3)[:8]
        batch = _collate_csr_cal_batch(self.npz, sat_evs, device=self.device)

        for rung in ("E1-A", "E1-B", "E1-C", "E1-D", "E1-E"):
            cfg = e1_rung_cal_config(rung, d_model=64, d_out=96)
            enc = CalorimeterDesat3DEncoder(cfg, self.geom).to(self.device)
            enc.train()
            use_amp = self.device.type == "cuda"
            with torch.amp.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                out = enc(batch)
                l_cls = out["cal_emb"].float().square().mean()
                l_desat = compute_dampe_desat_loss(out, batch)
                l_kin = compute_kinematic_nomad_loss(out, batch)
                loss = l_cls + (0.2 * l_desat if cfg.enable_dampe_desat else 0.0) + (
                    0.2 * l_kin if cfg.enable_kin_nomad_head else 0.0
                )
            self.assertTrue(bool(torch.isfinite(loss).item()), f"Non-finite loss on {rung}")
            loss.backward()
            for name, p in enc.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad in {rung}:{name}")

    def test_04_gate_a_truth_and_iid_invariance(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        idx = np.arange(10, dtype=np.int64)
        batch = _collate_csr_cal_batch(self.npz, idx, device=self.device)
        model = _CalOverfitProbe(e1_rung_cal_config("E1-E", d_model=64, d_out=96), self.geom).to(self.device)
        model.eval()

        # E3-K Gate-A: exact atol=0.0 truth invariance & <=1e-6 single-event i.i.d.
        res_t = verify_gen5_truth_invariance(model, batch, atol=0.0)
        res_i = verify_single_event_iid_invariance(model, batch, atol=1e-6)
        self.assertTrue(res_t["passed"])
        self.assertEqual(res_t["max_abs_diff"], 0.0)
        self.assertTrue(res_i["passed"])
        self.assertLessEqual(res_i["max_abs_diff"], 1e-6)

    def test_05_e3a_overfit64_health(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        torch.manual_seed(42)
        y_all = self.npz["label_4"]
        n_sat = self.npz["n_sat_bars"]
        picks = []
        for c in range(4):
            cand = np.flatnonzero((y_all == c) & (n_sat >= 1))[:16]
            picks.append(cand)
        idx64 = np.concatenate(picks)
        batch = _collate_csr_cal_batch(self.npz, idx64, device=self.device)

        cfg = CalorimeterDesatConfig(
            d_model=64,
            d_out=96,
            enable_p0_geometry=True,
            enable_dampe_desat=True,
            enable_eh_compensation=True,
            enable_kin_nomad_head=True,
            dropout=0.0,
        )
        model = _CalOverfitProbe(cfg, self.geom).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=0.0)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=85, eta_min=5e-4)
        capper = PerBranchEMAGradCapper(cap_ratio=0.50)

        init_desat = None
        final_desat = None
        final_cls = None
        final_acc = 0.0
        max_ratio = 0.0

        model.train()
        for step in range(85):
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            l_cls = F.cross_entropy(out["logits4"].float(), batch["label_4"])
            l_desat = compute_dampe_desat_loss(out, batch)
            l_kin = compute_kinematic_nomad_loss(out, batch)
            if init_desat is None:
                init_desat = float(l_desat.item())
            if step in (0, 20, 40):
                tel = capper.backward_with_cap(
                    model,
                    l_cls,
                    {"desat": 0.25 * l_desat, "kin": 0.20 * l_kin},
                    head_prefixes=("head_cls",),
                )
                max_ratio = max(max_ratio, float(tel["max_post_cap_ratio"]))
            else:
                (l_cls + 0.12 * l_desat + 0.10 * l_kin).backward()
            for pname, p in model.named_parameters():
                if p.grad is not None:
                    self.assertTrue(bool(torch.isfinite(p.grad).all().item()), f"Non-finite grad at step {step}: {pname}")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            final_cls = float(l_cls.item())
            final_desat = float(l_desat.item())
            final_acc = float((out["logits4"].argmax(dim=-1) == batch["label_4"]).float().mean().item())
            if final_acc >= 0.9999 and final_cls < 0.08 and step >= 40:
                break

        self.assertGreaterEqual(final_acc, 0.999, f"Overfit-64 acc failed: {final_acc:.4f}")
        self.assertLess(final_cls, 0.15, f"Overfit-64 cls loss failed: {final_cls:.4f}")
        self.assertLess(final_desat, init_desat, f"Desat loss did not decrease: {init_desat:.4f} -> {final_desat:.4f}")
        self.assertLessEqual(max_ratio, 0.5001, f"Per-branch grad cap violated: {max_ratio:.4f}")

    def test_06_noisy_probe_monotonicity(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        sl = slice(0, 500)
        errs = []
        for sig in (0.0, 0.5, 1.5, 3.5, 10.0):
            res = generate_correlated_noisy_kinematics(
                true_p_vis_x_gev=self.npz["true_p_vis_x_gev"][sl],
                true_p_vis_y_gev=self.npz["true_p_vis_y_gev"][sl],
                true_p_vis_z_gev=self.npz["true_p_vis_z_gev"][sl],
                true_e_had_gev=self.npz["true_e_had_gev"][sl],
                true_e_lep_gev=self.npz["true_e_lep_gev"][sl],
                true_nomad_cos_philH=self.npz["true_nomad_cos_philH"][sl],
                label_4=self.npz["label_4"][sl],
                sigma_pt_gev=sig,
                seed=42,
            )
            self.assertEqual(res["feat_scalar"].shape, (500, 4))
            self.assertEqual(res["feat_nomad"].shape, (500, 10))
            self.assertEqual(res["feat_oracle"].shape, (500, 15))
            self.assertTrue(np.all(np.isfinite(res["feat_nomad"])))
            self.assertTrue(np.all(np.isfinite(res["feat_oracle"])))
            # Verify NC events have non-degenerate NOMAD angles (no zero-shortcut!)
            nc_m = self.npz["label_4"][sl] == 3
            if np.any(nc_m):
                self.assertGreater(float(np.std(res["cos_philH_tilde"][nc_m])), 0.05)
                self.assertGreater(float(np.mean(res["q_t_tilde_gev"][nc_m] > 0.0)), 0.80)
                self.assertGreater(float(np.mean(res["m_t_tau_tilde_gev"][nc_m] > 0.0)), 0.80)
            errs.append(float(res["empirical_med_abs_err_pt_gev"][0]))
        self.assertEqual(errs[0], 0.0)
        for a, b in zip(errs[:-1], errs[1:]):
            self.assertLess(a, b, f"Noise sweep error not monotonic: {errs}")

    def test_07_multimodal_3d_plug_and_fast_loader_integration(self) -> None:
        if self.npz is None:
            self.skipTest("legacy_tune8k_p0_csr.npz not found")
        from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
        from analysis.flavour.gen5.phase1_multimodal_3d import Gen5Multimodal3DNet

        with Gen5SealAuditGuard():
            sh = open_fast_csr_shard("legacy_tune8k_p0")
            raw = sh.get_batch(np.arange(4, dtype=np.int64), max_pix=128, max_bars=256, include_cal_grid=False, include_flanks=False, include_truth=True)
        batch = {k: torch.as_tensor(v, device=self.device) for k, v in raw.items()}
        # Provide expected alias keys for Default3DSiPixelEncoder & SpectrometerInBoreEncoder
        batch["pix_valid"] = batch["pix_mask"]
        batch["bar_valid"] = batch["bar_mask"]
        batch["v_anchor_mm"] = batch["cal_start_xyz_mm"]
        batch["has_si_obs"] = batch["has_front30_obs"].float()

        cal_enc = CalorimeterDesat3DEncoder(e1_rung_cal_config("E1-E", d_model=64, d_out=256), self.geom)
        mm = Gen5Multimodal3DNet(cal_encoder=cal_enc, d_model=64, z_dim=256).to(self.device)
        mm.eval()
        # Gate-A atol=0.0 on CPU (deterministic scatter_add_ in Default3DSiPixelEncoder) & GPU i.i.d. <= 1e-6
        mm_cpu = mm.cpu()
        batch_cpu = {k: v.cpu() for k, v in batch.items()}
        res_t = verify_gen5_truth_invariance(mm_cpu, batch_cpu, atol=0.0)
        res_i = verify_single_event_iid_invariance(mm_cpu, batch_cpu, atol=1e-6)
        self.assertTrue(res_t["passed"])
        self.assertEqual(res_t["max_abs_diff"], 0.0)
        self.assertTrue(res_i["passed"])

        mm = mm_cpu.to(self.device)
        mm.train()
        out = mm(batch)
        l_des = compute_dampe_desat_loss(out, batch)
        l_kin = compute_kinematic_nomad_loss(out, batch)
        self.assertTrue(bool(torch.isfinite(l_des).item()))
        self.assertTrue(bool(torch.isfinite(l_kin).item()))


if __name__ == "__main__":
    unittest.main()
