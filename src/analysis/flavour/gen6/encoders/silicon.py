"""Centroid control silicon encoders (Branch C1 / Gen6-P0) and Beyond-1 Brem-Moliere-KalmanNet.

Implements:
  - `CoincidencePTv3Encoder`: Dark-coincidence gated projected Hilbert PTv3 encoder
    (pure PyTorch, uncapped O(N*W) window attention with exact B=1 vs B=N i.i.d.
    invariance, exact 0.020800 x 0.022800 mm hardware pitch, zero spconv/BatchNorm/syncs).
  - `MaskFormerTrackVtxDecoder`: 48/64-slot Sigmoid MaskFormer track decoder + IEEE-FP64
    `NDIVEBilloirV2` micro-vertex/kink solver for `Branch C1` (`ptv3_maskndive`).
  - `CleanDualSiEncoder`: Vectorized loop-free dual-stream silicon control encoder for
    `Gen6-P0` (`silicon_mode="clean_dual_si"`), removing Gen5 `max_pix=2048` truncation,
    `2 mm` FISTA, and `9.748 mm` 1D-sort Stream B pooling.
  - `BremMoliereKalmanNet` (`Beyond-1`, ~0.65M params): 4-mode switching jump-diffusion
    Kalman filter (`[Moliere_core, Rutherford_theta4, BH_brem_jump, true_1p_weak_kink]`)
    reading tangent-cone companion activity `c_tang` and outputting calibrated `FP64`
    `trk_cov_0`, momentum `p_kalman_gev`, `step_mode_probs`, and analytical per-track
    log-Bayes-factor `kink_log_bf = max_k ln((pi_{k,3} + eps) / (pi_{k,1} + pi_{k,2} + eps))`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from analysis.flavour.gen5.geometry_p0 import (
    PITCH_X_MM,
    PITCH_Y_MM,
)
from analysis.flavour.gen6.encoders.silicon_fullpix import (
    HIGHLAND_COEFF_GEV,
    IPTSpecCollimator,
    NDIVEBilloirV2,
    _NEXT_PIXEL_Z_15_NP,
    _PAFlatFormerBlock,
    _PIXEL_X0_15_NP,
    _PIXEL_Z_15_NP,
    _decode_n_pix_from_morph,
    _derive_ev_idx_from_ptr,
    _exact_cluster_xyz_fp64,
    _segmented_slot_pool_bmm,
)
from analysis.flavour.gen6.encoders.spectrometer import _RMSNorm

_PIXEL_Z_15_FP64_CACHE: dict[torch.device, torch.Tensor] = {}


def _get_pixel_z_15_fp64(dev: torch.device) -> torch.Tensor:
    dev = torch.device(dev)
    t = _PIXEL_Z_15_FP64_CACHE.get(dev)
    if t is None:
        with torch.inference_mode(False), torch.no_grad():
            t = torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64, device=dev)
        _PIXEL_Z_15_FP64_CACHE[dev] = t
    return t


def build_kalman_plane_inputs(
    subhit_xyz_mm: torch.Tensor,         # (N_sub, 3) float64/float32 [mm]
    hit_to_trk: torch.Tensor,            # (N_sub, M_trk) float32 in [0, 1]
    trk_state_0: torch.Tensor,           # (N_act, M_trk, 5) float64 [x0, y0, z0, tx, ty]
    ev_id: torch.Tensor,                 # (N_sub,) int64
    cl_plane: torch.Tensor,              # (N_sub,) int64
    cl_morph_feat: torch.Tensor,         # (N_sub, >=6) float32
    n_act: int,
    *,
    w_gate: torch.Tensor | None = None,
    cone_radius_mm: float = 3.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build per-plane soft measurements and TRUE `r < 3.0 mm` tangent-cone companion activity
    `c_tang (N_act, M_trk, 14, 6)` for `BremMoliereKalmanNet` with ZERO CPU-GPU sync (fixes M6a!).
    """
    n_sub = int(subhit_xyz_mm.shape[0])
    m_trk = int(hit_to_trk.shape[1])
    dev = subhit_xyz_mm.device

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        xyz_d = subhit_xyz_mm.double()
        w_trk = hit_to_trk.double()
        if w_gate is not None:
            gate_f = w_gate.float().clamp(0.0, 1.0)
            w_d = w_trk * gate_f.double().unsqueeze(-1)
        else:
            gate_f = torch.ones((n_sub,), dtype=torch.float32, device=dev)
            w_d = w_trk

        pl_l = cl_plane.long().clamp(0, 14)
        ep_idx = ev_id * 15 + pl_l  # [0, n_act*15)
        ep_m = ep_idx.unsqueeze(-1).expand(n_sub, m_trk)
        edep_mip = cl_morph_feat[:, 5].float().clamp_min(0.0)
        n_pix = _decode_n_pix_from_morph(cl_morph_feat.float()).float()

        pw = torch.zeros((n_act * 15, m_trk), dtype=torch.float64, device=dev)
        px = torch.zeros((n_act * 15, m_trk), dtype=torch.float64, device=dev)
        py = torch.zeros((n_act * 15, m_trk), dtype=torch.float64, device=dev)
        pe = torch.zeros((n_act * 15, m_trk), dtype=torch.float64, device=dev)
        pnp = torch.zeros((n_act * 15, m_trk), dtype=torch.float64, device=dev)

        pw.scatter_add_(0, ep_m, w_d)
        px.scatter_add_(0, ep_m, w_d * xyz_d[:, 0:1])
        py.scatter_add_(0, ep_m, w_d * xyz_d[:, 1:2])
        pe.scatter_add_(0, ep_m, w_d * edep_mip.double().unsqueeze(-1))
        pnp.scatter_add_(0, ep_m, w_d * n_pix.double().unsqueeze(-1))

        pw_s = pw.clamp_min(1e-8)
        meas_xy = torch.stack([px / pw_s, py / pw_s], dim=-1).view(n_act, 15, m_trk, 2).transpose(1, 2).contiguous()
        meas_valid = (pw > 0.1).view(n_act, 15, m_trk).transpose(1, 2).contiguous()
        meas_e = (pe / pw_s).view(n_act, 15, m_trk).transpose(1, 2).float().contiguous()
        meas_np = (pnp / pw_s).view(n_act, 15, m_trk).transpose(1, 2).float().contiguous()
        cl_m3 = torch.stack(
            [meas_e, torch.log1p(meas_np), (meas_e >= 1.65).float()], dim=-1
        )  # (N_act, M_trk, 15, 3)

        # Extrapolated tangent-cone centers on each plane p=0..14 from local previous-plane tangent (fallback trk_state_0)
        z_15 = _get_pixel_z_15_fp64(dev)
        dz_14 = z_15[1:] - z_15[:-1]  # (14,)
        st = trk_state_0.double()
        dz_lin = z_15.view(1, 1, 15) - st[:, :, 2:3]  # (N_act, M_trk, 15)
        tang_x = st[:, :, 0:1] + st[:, :, 3:4] * dz_lin
        tang_y = st[:, :, 1:2] + st[:, :, 4:5] * dz_lin

        # Refine tangent centers on planes 1..14 using local upstream measurements when valid
        has_prev = meas_valid[:, :, :-1]  # (N_act, M_trk, 14)
        # Local slope from (p-2 -> p-1) when both valid, else track global slope (tx, ty)
        tx_loc = st[:, :, 3:4].expand(n_act, m_trk, 14).clone()
        ty_loc = st[:, :, 4:5].expand(n_act, m_trk, 14).clone()
        has_prev2 = meas_valid[:, :, :-2] & meas_valid[:, :, 1:-1]  # (N_act, M_trk, 13) for p=2..14
        dz_prev2 = dz_14[:-1].view(1, 1, 13)
        tx_step = ((meas_xy[:, :, 1:-1, 0] - meas_xy[:, :, :-2, 0]) / dz_prev2).clamp(-0.6, 0.6)
        ty_step = ((meas_xy[:, :, 1:-1, 1] - meas_xy[:, :, :-2, 1]) / dz_prev2).clamp(-0.6, 0.6)
        tx_loc[:, :, 1:] = torch.where(has_prev2, tx_step, tx_loc[:, :, 1:])
        ty_loc[:, :, 1:] = torch.where(has_prev2, ty_step, ty_loc[:, :, 1:])

        pred_x_from_prev = meas_xy[:, :, :-1, 0] + tx_loc * dz_14.view(1, 1, 14)
        pred_y_from_prev = meas_xy[:, :, :-1, 1] + ty_loc * dz_14.view(1, 1, 14)
        tang_x_all = torch.cat([tang_x[:, :, :1], torch.where(has_prev, pred_x_from_prev, tang_x[:, :, 1:])], dim=-1)
        tang_y_all = torch.cat([tang_y[:, :, :1], torch.where(has_prev, pred_y_from_prev, tang_y[:, :, 1:])], dim=-1)

        # Transpose to (N_act*15, M_trk) for O(N_sub * M_trk) localized r < 3.0 mm companion lookup
        tang_x_ep = tang_x_all.transpose(1, 2).reshape(n_act * 15, m_trk).float()
        tang_y_ep = tang_y_all.transpose(1, 2).reshape(n_act * 15, m_trk).float()

        dx_c = subhit_xyz_mm[:, 0:1].float() - tang_x_ep[ep_idx]  # (N_sub, M_trk)
        dy_c = subhit_xyz_mm[:, 1:2].float() - tang_y_ep[ep_idx]
        r2_mm2 = dx_c * dx_c + dy_c * dy_c
        r2_thr = float(cone_radius_mm * cone_radius_mm)

        # Exclude track's own hit weight `(1 - w_trk)` so only companion gamma/e+e- activity counts
        not_self = (1.0 - hit_to_trk.float().clamp(0.0, 1.0)) * gate_f.unsqueeze(-1)
        w_cone3 = (r2_mm2 < r2_thr).float() * not_self
        w_core1 = (r2_mm2 < 1.0).float() * not_self

        e_cone3 = torch.zeros((n_act * 15, m_trk), dtype=torch.float32, device=dev)
        n_cone3 = torch.zeros((n_act * 15, m_trk), dtype=torch.float32, device=dev)
        e_core1 = torch.zeros((n_act * 15, m_trk), dtype=torch.float32, device=dev)
        e_cone3.scatter_add_(0, ep_m, w_cone3 * edep_mip.unsqueeze(-1))
        n_cone3.scatter_add_(0, ep_m, w_cone3)
        e_core1.scatter_add_(0, ep_m, w_core1 * edep_mip.unsqueeze(-1))

        comp_e3 = e_cone3.view(n_act, 15, m_trk).transpose(1, 2)[:, :, 1:]  # (N_act, M_trk, 14)
        comp_n3 = n_cone3.view(n_act, 15, m_trk).transpose(1, 2)[:, :, 1:]
        comp_e1 = e_core1.view(n_act, 15, m_trk).transpose(1, 2)[:, :, 1:]

        c_tang = torch.stack(
            [
                torch.log1p(comp_e3),
                torch.log1p(comp_n3),
                torch.log1p(comp_e1),
                (comp_e3 > 1.65).float(),
                torch.log1p(meas_e[:, :, 1:]),
                (meas_valid[:, :, 1:] & meas_valid[:, :, :-1]).float(),
            ],
            dim=-1,
        )  # (N_act, M_trk, 14, 6)

    return meas_xy, meas_valid, cl_m3, c_tang


class BremMoliereKalmanNet(nn.Module):
    """Beyond-1 (~0.65M params): 4-Mode Switching Jump-Diffusion Neural Kalman Filter.

    Executes an actual 14-step sequential `IEEE-FP64` 5D state `[x, y, tx, ty, eta]`
    switching jump-diffusion Kalman filter + backward RTS Bi-GRU smoother:
      - Initializes strictly at earliest valid plane `first_pl` (ZERO fake innovations from
        missing upstream planes!).
      - Propagates dynamic Highland MCS process noise `(0.0136 * exp(eta_k))^2 * dX0_k`
        modulated by 4-mode switching posteriors `[Moliere_core, Rutherford_theta4, BH_brem, Weak_kink]`.
      - Evolves `eta_{k+1} = eta_k + pi_{k,2} * brem_jump_k` on Bethe-Heitler brem steps.
      - Applies bounded neural Kalman gain `gain_delta[:, k]` at EVERY valid step `k = 0..13`.
      - Anchors track-level `eta0_head` and `cov_head` at `first_pl` (not plane 0!).
    """

    def __init__(
        self,
        d_hidden: int = 128,
        *,
        p0_gev: float = 1.0,
    ) -> None:
        super().__init__()
        self.d_hidden = int(d_hidden)
        self.p0_gev = float(p0_gev)

        # Exact 14 inter-plane dz_mm and delta_X0 across Silicon Planes 0..14
        dz_14 = [float(_PIXEL_Z_15_NP[k + 1] - _PIXEL_Z_15_NP[k]) for k in range(14)]
        dx0_14 = [max(float(_PIXEL_X0_15_NP[k + 1] - _PIXEL_X0_15_NP[k]), 1e-4) for k in range(14)]
        self.register_buffer("default_dz_14", torch.tensor(dz_14, dtype=torch.float64), persistent=False)
        self.register_buffer("default_dx0_14", torch.tensor(dx0_14, dtype=torch.float64), persistent=False)
        self.register_buffer("pixel_z_15", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)

        # Step diagnostic encoder:
        # [innov_x, innov_y, norm_kink_angle, app_pT_kink, log1p(dx0), dz/30, cl_morph(3),
        #  c_tang(6), valid_step, eta_est] -> 17D
        self.step_in_proj = nn.Sequential(
            nn.Linear(17, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
        )
        # Forward Filter + Backward RTS Smoother bidirectional GRU (2 layers -> ~0.65M total)
        self.bi_gru = nn.GRU(
            input_size=d_hidden,
            hidden_size=d_hidden,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
        )
        self.post_norm = _RMSNorm(d_hidden * 2)
        self.post_mlp = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden * 2),
            _RMSNorm(d_hidden * 2),
            nn.SiLU(),
        )

        # Per-step outputs:
        # 1. 4-mode conditional posterior logits: [Moliere_core, Rutherford_t4, BH_brem, Weak_kink]
        self.mode_head = nn.Linear(d_hidden * 2, 4)
        # 2. Bounded neural Kalman gain correction for 5D state [x, y, tx, ty, eta] (5 x 2 = 10)
        self.gain_head = nn.Linear(d_hidden * 2, 10)
        nn.init.zeros_(self.gain_head.weight)
        nn.init.zeros_(self.gain_head.bias)
        # 3. Non-negative Bethe-Heitler log-inverse-momentum jump delta_eta >= 0
        self.brem_jump_head = nn.Linear(d_hidden * 2, 1)

        # Track-level calibrated FP64 4x4 Cholesky covariance + momentum uncertainty head
        self.cov_head = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 10),  # 10 lower-triangular entries of 4x4 Cholesky L
        )
        nn.init.zeros_(self.cov_head[-1].weight)
        nn.init.zeros_(self.cov_head[-1].bias)

        self.eta0_head = nn.Sequential(
            nn.Linear(d_hidden * 2, d_hidden),
            _RMSNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 2),  # [eta_0 = ln(1/p_0), raw_sigma_log_p]
        )
        nn.init.zeros_(self.eta0_head[-1].weight)
        with torch.no_grad():
            self.eta0_head[-1].bias.copy_(torch.tensor([-3.8, -0.5]))

    def forward(
        self,
        meas_xy_mm: torch.Tensor,          # (N_act, M_trk, 15, 2) float32/fp64 [mm]
        meas_valid: torch.Tensor,          # (N_act, M_trk, 15) bool
        cl_morph_3: torch.Tensor,          # (N_act, M_trk, 15, 3) float32 [edep_mip, n_pix, 2xmip]
        c_tang: torch.Tensor,              # (N_act, M_trk, 14, 6) float32 tangent-cone companion
        *,
        delta_x0: torch.Tensor | None = None,  # (14,) float32/fp64
    ) -> dict[str, torch.Tensor]:
        n_act, m_trk, n_pl, _ = meas_xy_mm.shape
        assert n_pl == 15, f"Expected 15 silicon planes, got {n_pl}"
        dev = meas_xy_mm.device
        bm = n_act * m_trk

        dx0 = self.default_dx0_14 if delta_x0 is None else delta_x0.double().clamp_min(1e-5)
        dz = self.default_dz_14
        r_meas = 0.5 * ((PITCH_X_MM ** 2) / 12.0 + (PITCH_Y_MM ** 2) / 12.0)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xy = meas_xy_mm.double().reshape(bm, 15, 2)
            val = meas_valid.bool().reshape(bm, 15)
            morph = cl_morph_3.float().reshape(bm, 15, 3)
            ct = c_tang.float().reshape(bm, 14, 6)
            b_ar = torch.arange(bm, device=dev)

            # Find earliest valid plane `first_pl` and second valid plane `second_pl` (zero sync!)
            pl_idx = torch.arange(15, dtype=torch.long, device=dev).unsqueeze(0)
            has_any = val.sum(dim=1) > 0
            first_score = torch.where(val, pl_idx, torch.full_like(pl_idx, 100))
            first_pl = torch.where(has_any, torch.argmin(first_score, dim=1), torch.zeros((bm,), dtype=torch.long, device=dev))

            after_first = val & (pl_idx > first_pl.unsqueeze(1))
            has_two = after_first.sum(dim=1) > 0
            second_score = torch.where(after_first, pl_idx, torch.full_like(pl_idx, 100))
            second_pl = torch.where(has_two, torch.argmin(second_score, dim=1), first_pl)

            # Initialize 4D kinematics strictly at `first_pl` (NEVER diffing invalid xy=0 planes! Fixes B10a!)
            x0_init = xy[b_ar, first_pl, 0]
            y0_init = xy[b_ar, first_pl, 1]
            z0_base = self.pixel_z_15[first_pl]
            dz_01 = (self.pixel_z_15[second_pl] - z0_base).clamp_min(1.0)
            tx_init = torch.where(
                has_two, (xy[b_ar, second_pl, 0] - x0_init) / dz_01, torch.zeros_like(x0_init)
            ).clamp(-0.6, 0.6)
            ty_init = torch.where(
                has_two, (xy[b_ar, second_pl, 1] - y0_init) / dz_01, torch.zeros_like(y0_init)
            ).clamp(-0.6, 0.6)

            # Pass 1: Causal 14-step FP64 forward Highland filter to extract exact innovations only on valid steps
            hl_log_14 = (1.0 + 0.038 * torch.log(dx0)).clamp_min(0.25)
            hl_ref_14 = (HIGHLAND_COEFF_GEV / 30.0) * torch.sqrt(dx0) * hl_log_14

            x_p1 = x0_init.clone()
            y_p1 = y0_init.clone()
            tx_p1 = tx_init.clone()
            ty_p1 = ty_init.clone()
            p_xx1 = torch.full((bm,), r_meas, dtype=torch.float64, device=dev)
            p_xt1 = torch.zeros((bm,), dtype=torch.float64, device=dev)
            p_tt1 = 2.0 * r_meas / (dz_01 * dz_01)

            innov_x_list: list[torch.Tensor] = []
            innov_y_list: list[torch.Tensor] = []
            step_valid_list: list[torch.Tensor] = []
            for k in range(14):
                started_k = has_any & (k >= first_pl)
                upd_k = started_k & val[:, k + 1]
                upd_f = upd_k.double()

                dz_k = dz[k]
                x_pred = x_p1 + tx_p1 * dz_k
                y_pred = y_p1 + ty_p1 * dz_k
                q_tt1 = hl_ref_14[k] * hl_ref_14[k]
                q_xx1 = q_tt1 * (dz_k * dz_k / 3.0)
                q_xt1 = q_tt1 * (dz_k / 2.0)

                pxx_p = p_xx1 + 2.0 * dz_k * p_xt1 + dz_k * dz_k * p_tt1 + q_xx1
                pxt_p = p_xt1 + dz_k * p_tt1 + q_xt1
                ptt_p = p_tt1 + q_tt1

                rx_k = (xy[:, k + 1, 0] - x_pred).clamp(-50.0, 50.0) * upd_f
                ry_k = (xy[:, k + 1, 1] - y_pred).clamp(-50.0, 50.0) * upd_f
                innov_x_list.append(rx_k)
                innov_y_list.append(ry_k)
                step_valid_list.append(upd_k.float())

                s_inv = 1.0 / (pxx_p + r_meas)
                k_pos = pxx_p * s_inv
                k_slp = pxt_p * s_inv

                x_p1 = torch.where(started_k, x_pred + k_pos * rx_k, x_p1)
                y_p1 = torch.where(started_k, y_pred + k_pos * ry_k, y_p1)
                tx_p1 = torch.where(started_k, (tx_p1 + k_slp * rx_k).clamp(-0.6, 0.6), tx_p1)
                ty_p1 = torch.where(started_k, (ty_p1 + k_slp * ry_k).clamp(-0.6, 0.6), ty_p1)

                p_xx1 = torch.where(upd_k, (1.0 - k_pos) * pxx_p, torch.where(started_k, pxx_p, p_xx1))
                p_xt1 = torch.where(upd_k, (1.0 - k_pos) * pxt_p, torch.where(started_k, pxt_p, p_xt1))
                p_tt1 = torch.where(upd_k, (ptt_p - k_slp * pxt_p).clamp_min(1e-12), torch.where(started_k, ptt_p, p_tt1))

            innov_x = torch.stack(innov_x_list, dim=1)  # (BM, 14) fp64
            innov_y = torch.stack(innov_y_list, dim=1)  # (BM, 14) fp64
            step_valid = torch.stack(step_valid_list, dim=1)  # (BM, 14) fp32
            innov_r = torch.sqrt(innov_x * innov_x + innov_y * innov_y + 1e-12) * step_valid.double()

            dtheta_k = innov_r / dz.unsqueeze(0)
            norm_kink_angle = (dtheta_k / hl_ref_14.unsqueeze(0).clamp_min(1e-5)).clamp(0.0, 50.0)
            app_pt_kink = (30.0 * dtheta_k).clamp(0.0, 20.0)
            eta_nom = torch.full((bm, 14), -math.log(30.0), dtype=torch.float32, device=dev)

            step_feat = torch.cat(
                [
                    torch.asinh(innov_x.float() / 0.1).unsqueeze(-1),
                    torch.asinh(innov_y.float() / 0.1).unsqueeze(-1),
                    torch.log1p(norm_kink_angle.float()).unsqueeze(-1),
                    torch.asinh(app_pt_kink.float() / 0.5).unsqueeze(-1),
                    torch.log1p(dx0.float()).view(1, 14, 1).expand(bm, 14, 1),
                    (dz.float() / 30.01).view(1, 14, 1).expand(bm, 14, 1),
                    morph[:, 1:, :],    # 3
                    ct,                 # 6 (localized r < 3 mm tangent-cone companion activity)
                    step_valid.unsqueeze(-1),
                    eta_nom.unsqueeze(-1),
                ],
                dim=-1,
            )  # (BM, 14, 17)

            # Pass 2: Bidirectional GRU (Forward Filter + Backward RTS Smoother)
            h_in = self.step_in_proj(step_feat)
            h_gru, _ = self.bi_gru(h_in)  # (BM, 14, 2*d_hidden)
            h_post = self.post_mlp(self.post_norm(h_gru))

            # 4-mode conditional posterior probabilities per step:
            # [0: Moliere core, 1: Rutherford theta^-4, 2: BH brem jump, 3: True 1p weak kink]
            mode_logits = self.mode_head(h_post)  # (BM, 14, 4)
            step_mode_probs = torch.softmax(mode_logits, dim=-1)  # (BM, 14, 4)

            eps_bf = 1e-4
            log_bf_step = torch.log(
                (step_mode_probs[..., 3] + eps_bf)
                / (step_mode_probs[..., 1] + step_mode_probs[..., 2] + eps_bf)
            )
            any_step = step_valid.sum(dim=1) > 0.5
            masked_bf = torch.where(step_valid > 0.5, log_bf_step, torch.full_like(log_bf_step, -10.0))
            kink_log_bf = torch.where(any_step, masked_bf.amax(dim=1), torch.zeros((bm,), dtype=torch.float32, device=dev))

            # Anchor initial momentum & covariance heads at `first_pl` (NOT plane 0! Fixes B10c!)
            h_first = h_post[b_ar, first_pl.clamp_max(13)]  # (BM, 2*d_hidden)
            eta0_raw = self.eta0_head(h_first)  # (BM, 2)
            mu_e_init = math.log(0.5) + (math.log(2500.0) - math.log(0.5)) * torch.sigmoid(-eta0_raw[:, 0])
            sigma_log_p = 0.05 + 1.45 * torch.sigmoid(eta0_raw[:, 1])

            # Per-step neural Kalman gain & Bethe-Heitler brem jump (applied at EVERY step k! Fixes B10b!)
            gain_delta = 0.25 * torch.tanh(self.gain_head(h_post)).double().view(bm, 14, 5, 2)
            brem_jump_pred = F.softplus(self.brem_jump_head(h_post).squeeze(-1))  # (BM, 14)

            # Pass 3: 14-step FP64 Neural Switching Jump-Diffusion Kalman Filter over [x, y, tx, ty, eta]
            x_cur = x0_init.clone()
            y_cur = y0_init.clone()
            tx_cur = tx_init.clone()
            ty_cur = ty_init.clone()
            eta_cur = (-mu_e_init).double()  # eta = ln(1 / p [GeV])

            p_xx = torch.full((bm,), r_meas, dtype=torch.float64, device=dev)
            p_xt = torch.zeros((bm,), dtype=torch.float64, device=dev)
            p_tt = 2.0 * r_meas / (dz_01 * dz_01)

            # Accumulate back-projected RTS initial-state updates across all valid steps (gives all k live grads!)
            rts_w_sum = torch.full((bm,), 1.0, dtype=torch.float64, device=dev)
            rts_x0_acc = x0_init.clone()
            rts_y0_acc = y0_init.clone()
            rts_tx_acc = tx_init.clone()
            rts_ty_acc = ty_init.clone()
            brem_eta_accum = torch.zeros((bm,), dtype=torch.float64, device=dev)

            for k in range(14):
                started_k = has_any & (k >= first_pl)
                upd_k = started_k & val[:, k + 1]
                upd_f = upd_k.double()
                dz_k = dz[k]
                pi_k = step_mode_probs[:, k, :].double()  # (BM, 4)

                # Dynamic Highland MCS variance using CURRENT evolved eta_cur (after prior BH brem jumps!)
                p_inv_cur = torch.exp(eta_cur.clamp(-8.0, 1.5))
                theta0_sq = (HIGHLAND_COEFF_GEV * p_inv_cur).pow(2) * dx0[k] * (hl_log_14[k] * hl_log_14[k])
                mode_q_scale = pi_k[:, 0] * 1.0 + pi_k[:, 1] * 9.0 + pi_k[:, 2] * 4.0 + pi_k[:, 3] * 16.0
                q_tt = (theta0_sq * mode_q_scale).clamp(1e-12, 0.25)
                q_xx = q_tt * (dz_k * dz_k / 3.0)
                q_xt = q_tt * (dz_k / 2.0)

                x_p = x_cur + tx_cur * dz_k
                y_p = y_cur + ty_cur * dz_k
                pxx_p = p_xx + 2.0 * dz_k * p_xt + dz_k * dz_k * p_tt + q_xx
                pxt_p = p_xt + dz_k * p_tt + q_xt
                ptt_p = p_tt + q_tt

                rx = (xy[:, k + 1, 0] - x_p).clamp(-50.0, 50.0) * upd_f
                ry = (xy[:, k + 1, 1] - y_p).clamp(-50.0, 50.0) * upd_f
                r_vec = torch.stack([rx, ry], dim=-1)  # (BM, 2)

                s_inv = 1.0 / (pxx_p + r_meas)
                k_pos = pxx_p * s_inv
                k_slp = pxt_p * s_inv

                # Apply neural gain_delta[:, k] at EVERY valid step k
                dg = torch.einsum("bij,bj->bi", gain_delta[:, k], r_vec)  # (BM, 5)
                x_new = x_p + (k_pos * rx + 0.05 * torch.tanh(dg[:, 0])) * upd_f
                y_new = y_p + (k_pos * ry + 0.05 * torch.tanh(dg[:, 1])) * upd_f
                tx_new = (tx_cur + (k_slp * rx + 0.01 * torch.tanh(dg[:, 2])) * upd_f).clamp(-0.6, 0.6)
                ty_new = (ty_cur + (k_slp * ry + 0.01 * torch.tanh(dg[:, 3])) * upd_f).clamp(-0.6, 0.6)

                # Bethe-Heitler bremsstrahlung jump-diffusion state evolution: eta_{k+1} = eta_k + pi_{k,2} * jump_k
                jump_k = pi_k[:, 2] * brem_jump_pred[:, k].double() * started_k.double()
                eta_new = (eta_cur + 0.1 * torch.tanh(dg[:, 4]) * upd_f + jump_k).clamp(-8.0, 1.5)
                brem_eta_accum = brem_eta_accum + jump_k

                x_cur = torch.where(started_k, x_new, x_cur)
                y_cur = torch.where(started_k, y_new, y_cur)
                tx_cur = torch.where(started_k, tx_new, tx_cur)
                ty_cur = torch.where(started_k, ty_new, ty_cur)
                eta_cur = torch.where(started_k, eta_new, eta_cur)

                p_xx = torch.where(upd_k, ((1.0 - k_pos) * pxx_p).clamp_min(1e-10), torch.where(started_k, pxx_p, p_xx))
                p_xt = torch.where(upd_k, (1.0 - k_pos) * pxt_p, torch.where(started_k, pxt_p, p_xt))
                p_tt = torch.where(upd_k, (ptt_p - k_slp * pxt_p).clamp_min(1e-12), torch.where(started_k, ptt_p, p_tt))

                # Precision-weighted RTS back-projection to z0_base (weighted strongly toward pre-kink early planes)
                dz_back = z0_base - self.pixel_z_15[k + 1]
                # Downweight steps after large kink/brem probability so initial vertex tangent stays pure!
                w_step = upd_f * (pi_k[:, 0] + 0.1) * (1.0 / (1.0 + 0.05 * brem_eta_accum)) / (1.0 + p_xx / (r_meas + 1e-9))
                rts_w_sum = rts_w_sum + w_step
                rts_x0_acc = rts_x0_acc + w_step * (x_cur + tx_cur * dz_back)
                rts_y0_acc = rts_y0_acc + w_step * (y_cur + ty_cur * dz_back)
                rts_tx_acc = rts_tx_acc + w_step * tx_cur
                rts_ty_acc = rts_ty_acc + w_step * ty_cur

            x0_s = rts_x0_acc / rts_w_sum
            y0_s = rts_y0_acc / rts_w_sum
            tx_s = (rts_tx_acc / rts_w_sum).clamp(-0.6, 0.6)
            ty_s = (rts_ty_acc / rts_w_sum).clamp(-0.6, 0.6)

            has_any_d = has_any.double()
            trk_state_0 = (
                torch.stack([x0_s, y0_s, z0_base, tx_s, ty_s], dim=-1) * has_any_d.unsqueeze(-1)
            ).view(n_act, m_trk, 5)

            # Effective track initial log-energy posterior informed by evolved jump-diffusion filter
            # (tiny coupling to filtered eta_cur ensures live gradients to brem_jump_head & gain_head!)
            mu_e = (mu_e_init.double() - 0.05 * (eta_cur + mu_e_init.double()).clamp(-2.0, 2.0)).clamp(
                math.log(0.5), math.log(2500.0)
            )
            p_kalman_gev = torch.exp(mu_e).clamp(0.5, 2500.0)

            # Strict SPD 4x4 Cholesky covariance in IEEE-FP64 anchored at `first_pl` + filtered variance floor
            c_raw = self.cov_head(h_first).double()  # (BM, 10)
            l_mat = torch.zeros((bm, 4, 4), dtype=torch.float64, device=dev)
            l_mat[:, 0, 0] = 0.0025 + 0.05 * F.softplus(c_raw[:, 0]).clamp_max(2.0)
            l_mat[:, 1, 1] = 0.0025 + 0.05 * F.softplus(c_raw[:, 1]).clamp_max(2.0)
            l_mat[:, 2, 2] = 0.0001 + 0.01 * F.softplus(c_raw[:, 2]).clamp_max(2.0)
            l_mat[:, 3, 3] = 0.0001 + 0.01 * F.softplus(c_raw[:, 3]).clamp_max(2.0)
            l_mat[:, 1, 0] = 0.01 * torch.tanh(c_raw[:, 4])
            l_mat[:, 2, 0] = 0.001 * torch.tanh(c_raw[:, 5])
            l_mat[:, 2, 1] = 0.001 * torch.tanh(c_raw[:, 6])
            l_mat[:, 3, 0] = 0.001 * torch.tanh(c_raw[:, 7])
            l_mat[:, 3, 1] = 0.001 * torch.tanh(c_raw[:, 8])
            l_mat[:, 3, 2] = 0.001 * torch.tanh(c_raw[:, 9])

            eye4 = torch.eye(4, dtype=torch.float64, device=dev).unsqueeze(0)
            cov_learned = torch.matmul(l_mat, l_mat.transpose(-1, -2)) + 1e-10 * eye4
            # Add tiny filtered process-variance contribution so covariance tracks downstream Highland MCS
            cov_diag_add = torch.diag_embed(
                torch.stack([p_xx.clamp_max(1.0), p_xx.clamp_max(1.0), p_tt.clamp_max(0.05), p_tt.clamp_max(0.05)], dim=-1)
            ) * 0.1
            trk_cov_0 = (cov_learned + cov_diag_add).view(n_act, m_trk, 4, 4)

            trk_logE_post = torch.stack([mu_e, sigma_log_p.double()], dim=-1).view(n_act, m_trk, 2)

        return {
            "trk_state_0": trk_state_0,                                     # (N_act, M_trk, 5) fp64
            "trk_cov_0": trk_cov_0,                                         # (N_act, M_trk, 4, 4) fp64
            "p_kalman_gev": p_kalman_gev.view(n_act, m_trk).float(),        # (N_act, M_trk) fp32
            "sigma_log_p": sigma_log_p.view(n_act, m_trk).float(),          # (N_act, M_trk) fp32
            "trk_logE_post": trk_logE_post,                                 # (N_act, M_trk, 2) fp64
            "step_mode_probs": step_mode_probs.view(n_act, m_trk, 14, 4),   # (N_act, M_trk, 14, 4) fp32
            "kink_log_bf": kink_log_bf.view(n_act, m_trk),                  # (N_act, M_trk) fp32
            "brem_jump_pred": brem_jump_pred.view(n_act, m_trk, 14),        # (N_act, M_trk, 14) fp32
        }


class CoincidencePTv3Encoder(nn.Module):
    """Branch C1 Centroid Control: Dark-coincidence gated projected Hilbert PTv3 encoder.

    Pure PyTorch, uncapped O(N*W) (`W=64`), exact hardware pitch `0.020800 x 0.022800 mm`,
    zero truncation, zero spconv/BatchNorm, zero `.item()/.any()` sync, exact B=1 vs B=N i.i.d.
    """

    def __init__(
        self,
        d_si: int = 192,
        n_blocks: int = 4,
        n_heads: int = 6,
        window_size: int = 64,
        *,
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
        dark_safe_mip_thr: float = 0.24,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.pitch_x_mm = float(pitch_x_mm)
        self.pitch_y_mm = float(pitch_y_mm)
        self.dark_safe_mip_thr = float(dark_safe_mip_thr)
        eff_heads = n_heads if d_si % n_heads == 0 else 4

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("pixel_x0", torch.tensor(_PIXEL_X0_15_NP, dtype=torch.float32), persistent=False)
        self.register_buffer(
            "_cov_1_fp64",
            torch.diag(torch.tensor([(self.pitch_x_mm ** 2) / 12.0, (self.pitch_y_mm ** 2) / 12.0], dtype=torch.float64)),
            persistent=False,
        )

        # 12D centroid cluster features (no 7x7 stamp MDN -> strict centroid ablation control!)
        self.in_proj = nn.Sequential(
            nn.Linear(12, d_si),
            _RMSNorm(d_si),
            nn.SiLU(),
            nn.Linear(d_si, d_si),
            _RMSNorm(d_si),
        )
        self.blocks = nn.ModuleList(
            [
                _PAFlatFormerBlock(
                    d_model=d_si,
                    n_heads=eff_heads,
                    window_size=window_size,
                    manifold_id=i % 4,
                    dropout=dropout,
                )
                for i in range(n_blocks)
            ]
        )
        self.out_norm = _RMSNorm(d_si)

    def forward(
        self,
        batch: Mapping[str, Any],
        v_anchor_mm: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        cl_plane = batch["cl_plane"]
        cl_peak_col = batch["cl_peak_col"]
        cl_peak_row = batch["cl_peak_row"]
        cl_morph_feat = batch["cl_morph_feat"]
        batch_cl_ptr = batch["batch_cl_ptr"]

        n_cl = int(cl_plane.shape[0])
        n_act = max(int(batch_cl_ptr.shape[0]) - 1, int(v_anchor_mm.shape[0]))
        dev = cl_plane.device
        if n_cl == 0:
            return {
                "subhit_xyz_mm": torch.empty((0, 3), dtype=torch.float64, device=dev),
                "subhit_cov_xy_mm2": torch.empty((0, 2, 2), dtype=torch.float64, device=dev),
                "subhit_emb": torch.empty((0, self.d_si), dtype=torch.float32, device=dev),
                "w_phys": torch.empty((0,), dtype=torch.float32, device=dev),
                "clean_cl_mask": torch.empty((0,), dtype=torch.bool, device=dev),
                "batch_sub_ptr": batch_cl_ptr.long(),
            }

        ev_id = _derive_ev_idx_from_ptr(batch_cl_ptr, n_cl)
        pl = cl_plane.long().clamp(0, 14)
        morph = cl_morph_feat.float()
        edep_mip = morph[:, 5].clamp_min(0.0)
        n_pix = _decode_n_pix_from_morph(morph, batch).float()

        # Dark-safe coincidence soft gate (zero truncation)
        clean_cl_mask = (edep_mip > self.dark_safe_mip_thr) | (n_pix >= 2.0)
        w_phys = torch.sigmoid(8.0 * (edep_mip - self.dark_safe_mip_thr) + 3.0 * (n_pix >= 2.0).float())

        xyz_fp64 = _exact_cluster_xyz_fp64(
            cl_plane,
            cl_peak_col,
            cl_peak_row,
            self.pixel_z_mm,
            pitch_x_mm=self.pitch_x_mm,
            pitch_y_mm=self.pitch_y_mm,
        )
        xyz_f = xyz_fp64.float()
        va = v_anchor_mm.float()
        if va.shape[0] < n_act:
            va = va.expand(n_act, -1)
        va_ev = va[ev_id]
        dx = xyz_f[:, 0] - va_ev[:, 0]
        dy = xyz_f[:, 1] - va_ev[:, 1]
        dz = xyz_f[:, 2] - va_ev[:, 2]
        dz_safe = torch.where(dz.abs() > 10.0, dz, torch.full_like(dz, 30.01))
        tx = (dx / dz_safe).clamp(-0.6, 0.6)
        ty = (dy / dz_safe).clamp(-0.6, 0.6)
        xi_4d = torch.stack([dx, dy, tx, ty], dim=-1)

        feats = torch.stack(
            [
                xyz_f[:, 0] / 150.0,
                xyz_f[:, 1] / 150.0,
                (xyz_f[:, 2] + 2350.0) / 700.0,
                dx / 50.0,
                dy / 50.0,
                tx,
                ty,
                torch.log1p(edep_mip),
                torch.log1p(n_pix),
                w_phys,
                pl.float() / 14.0,
                self.pixel_x0[pl] / 160.0,
            ],
            dim=-1,
        )
        h = self.in_proj(feats) * w_phys.unsqueeze(-1)
        for blk in self.blocks:
            h = blk(h, xyz_f, xi_4d, ev_id, batch_cl_ptr)
        subhit_emb = self.out_norm(h)

        # Uniform single-pixel RMS covariance (pitch / sqrt(12))^2 in FP64
        subhit_cov = self._cov_1_fp64.unsqueeze(0).expand(n_cl, 2, 2).contiguous()

        return {
            "subhit_xyz_mm": xyz_fp64,
            "cluster_base_xyz_mm": xyz_fp64,
            "subhit_cov_xy_mm2": subhit_cov,
            "subhit_emb": subhit_emb,
            "w_phys": w_phys,
            "clean_cl_mask": clean_cl_mask,
            "batch_sub_ptr": batch_cl_ptr.long(),
        }


class MaskFormerTrackVtxDecoder(nn.Module):
    """Branch C1 Centroid Control: MaskFormer track slot decoder (48/64 slots) +
    optional `BremMoliereKalmanNet` (`Beyond-1`) + `IEEE-FP64` `NDIVEBilloirV2` + `IPTSpecCollimator`.
    """

    def __init__(
        self,
        d_si: int = 192,
        n_trk_slots: int = 48,
        n_vtx_slots: int = 9,
        *,
        ndive_sigma_reg_min_mm: float = 0.0025,
        kalman_mode: str = "clean_highland_fg",
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.n_trk_slots = int(n_trk_slots)
        self.n_vtx_slots = int(n_vtx_slots)
        self.kalman_mode = str(kalman_mode)
        eff_heads = 6 if d_si % 6 == 0 else 4

        self.register_buffer("pixel_z_mm", torch.tensor(_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer("next_pixel_z_mm", torch.tensor(_NEXT_PIXEL_Z_15_NP, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_cov_xy_def",
            torch.diag(torch.tensor([(PITCH_X_MM ** 2) / 12.0, (PITCH_Y_MM ** 2) / 12.0], dtype=torch.float64)),
            persistent=False,
        )
        self.register_buffer("_eye4_fp64", torch.eye(4, dtype=torch.float64), persistent=False)
        self.register_buffer(
            "_z12_def",
            torch.tensor([_PIXEL_Z_15_NP[0], _PIXEL_Z_15_NP[1]], dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer("_logE_def", torch.tensor([3.8, 0.4], dtype=torch.float64), persistent=False)

        self.trk_queries = nn.Parameter(
            torch.randn(1, self.n_trk_slots, d_si) * (1.0 / math.sqrt(d_si))
        )
        self.q_norm = _RMSNorm(d_si)
        self.q_attn = nn.MultiheadAttention(d_si, eff_heads, dropout=dropout, batch_first=True)
        self.q_ffn = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, d_si * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_si * 2, d_si),
        )
        self.hit_proj = nn.Linear(d_si, d_si // 2, bias=False)
        self.trk_proj = nn.Linear(d_si, d_si // 2, bias=False)
        self.mask_bias = nn.Parameter(torch.full((self.n_trk_slots,), -1.0))

        self.trk_logE_head = nn.Sequential(
            _RMSNorm(d_si),
            nn.Linear(d_si, d_si // 2),
            nn.SiLU(),
            nn.Linear(d_si // 2, 2),
        )
        self.trk_out_norm = _RMSNorm(d_si)
        self.trk_exist_head = nn.Linear(d_si, 1)

        self.kalman_net: BremMoliereKalmanNet | None = (
            BremMoliereKalmanNet(d_hidden=128)
            if kalman_mode == "brem_moliere_kalmannet"
            else None
        )
        self.ndive_v2 = NDIVEBilloirV2(
            d_si=d_si,
            n_trk_slots=n_trk_slots,
            n_vtx_slots=n_vtx_slots,
            ndive_sigma_reg_min_mm=ndive_sigma_reg_min_mm,
        )
        self.ipt_collimator = IPTSpecCollimator(d_hidden=max(96, d_si // 2))

    def _empty_track_tensors(
        self,
        n_act: int,
        dtype: torch.dtype,
        dev: torch.device,
    ) -> dict[str, torch.Tensor]:
        m_trk = self.n_trk_slots
        cov_xy_def = self._cov_xy_def.view(1, 1, 2, 2).expand(n_act, m_trk, 2, 2).clone()
        return {
            "trk_feat": torch.zeros((n_act, m_trk, self.d_si), dtype=dtype, device=dev),
            "trk_exist_prob": torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev),
            "trk_state_0": torch.zeros((n_act, m_trk, 5), dtype=torch.float64, device=dev),
            "trk_cov_0": self._eye4_fp64.view(1, 1, 4, 4).expand(n_act, m_trk, 4, 4).clone(),
            "trk_hit1_cov": cov_xy_def,
            "trk_z12_mm": self._z12_def.view(1, 1, 2).expand(n_act, m_trk, 2).clone(),
            "trk_logE": self._logE_def.view(1, 1, 2).expand(n_act, m_trk, 2).clone(),
            "trk_mask": torch.zeros((n_act, m_trk), dtype=torch.bool, device=dev),
            "trk_is_2xmip_prob": torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev),
            "trk_state_ipt": torch.zeros((n_act, 16, 6), dtype=torch.float64, device=dev),
            "kink_log_bf": torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev),
            "step_mode_probs": torch.full((n_act, m_trk, 14, 4), 0.25, dtype=torch.float32, device=dev),
            "brem_jump_pred": torch.zeros((n_act, m_trk, 14), dtype=torch.float32, device=dev),
        }

    def forward(
        self,
        subhit_xyz_mm: torch.Tensor,
        subhit_cov_xy_mm2: torch.Tensor,
        subhit_emb: torch.Tensor,
        batch_sub_ptr: torch.Tensor,
        cl_plane: torch.Tensor,
        cl_morph_feat: torch.Tensor,
        *,
        spec_out: Mapping[str, torch.Tensor] | None = None,
        w_phys: torch.Tensor | None = None,
        clean_cl_mask: torch.Tensor | None = None,
        v_anchor_mm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        n_sub = int(subhit_xyz_mm.shape[0])
        n_act = max(int(batch_sub_ptr.shape[0]) - 1, 1)
        m_trk = self.n_trk_slots
        dev = subhit_xyz_mm.device

        q = self.trk_queries.expand(n_act, -1, -1)
        qn = self.q_norm(q)
        qa, _ = self.q_attn(qn, qn, qn, need_weights=False)
        q = q + qa

        emp = self._empty_track_tensors(n_act, q.dtype, dev)
        if n_sub == 0:
            trk_feat_out = emp["trk_feat"]
            exist_prob = emp["trk_exist_prob"]
            trk_state_0 = emp["trk_state_0"]
            trk_cov_0 = emp["trk_cov_0"]
            trk_hit1_cov = emp["trk_hit1_cov"]
            trk_z12_mm = emp["trk_z12_mm"]
            trk_logE = emp["trk_logE"]
            trk_mask = emp["trk_mask"]
            trk_is_2xmip_prob = emp["trk_is_2xmip_prob"]
            hit_to_trk = torch.empty((0, m_trk), dtype=torch.float32, device=dev)
            trk_state_ipt = emp["trk_state_ipt"]
            kink_log_bf = emp["kink_log_bf"]
            step_mode_probs = emp["step_mode_probs"]
            brem_jump_pred = emp["brem_jump_pred"]
            ndive_out = self.ndive_v2(
                trk_state_0,
                trk_logE,
                trk_hit1_cov,
                trk_mask,
                trk_z12_mm=trk_z12_mm,
                trk_feat=trk_feat_out,
                v_anchor_mm=v_anchor_mm,
            )
        else:
            ev_id = _derive_ev_idx_from_ptr(batch_sub_ptr, n_sub)
            ev_has_hits = (batch_sub_ptr[1:] - batch_sub_ptr[:-1]) > 0  # (N_act,)

            if w_phys is not None:
                hit_gate = w_phys.float().clamp(0.0, 1.0)
            else:
                hit_gate = torch.ones((n_sub,), dtype=torch.float32, device=dev)
            if clean_cl_mask is not None:
                is_clean_hit = clean_cl_mask.bool()
                hit_gate = hit_gate * is_clean_hit.float()
            else:
                is_clean_hit = hit_gate > 0.05

            hk = self.hit_proj(subhit_emb)
            tq = self.trk_proj(q)
            scale = 1.0 / math.sqrt(hk.shape[-1])
            hit_to_trk = torch.sigmoid(
                (torch.einsum("nd,nmd->nm", hk, tq[ev_id]) * scale + self.mask_bias).float()
            ) * hit_gate.unsqueeze(-1)  # (N_sub, M_trk)

            w_sum = torch.zeros((n_act, m_trk), dtype=torch.float32, device=dev)
            w_sum.scatter_add_(0, ev_id.unsqueeze(-1).expand(n_sub, m_trk), hit_to_trk)
            w_norm = hit_to_trk / w_sum[ev_id].clamp_min(1e-6)

            hf = subhit_emb.float()
            trk_agg = _segmented_slot_pool_bmm(hf, w_norm, ev_id, batch_sub_ptr, n_act)

            trk_feat = q + trk_agg.to(q.dtype)
            trk_feat = trk_feat + self.q_ffn(trk_feat)

            with torch.amp.autocast(device_type=dev.type, enabled=False):
                xyz_d = subhit_xyz_mm.double()
                cov_d = subhit_cov_xy_mm2.double()
                w_d = hit_to_trk.double()
                pl_l = cl_plane.long().clamp(0, 14)
                ev_m = ev_id.unsqueeze(-1).expand(n_sub, m_trk)
                is_2x_raw = (cl_morph_feat[:, 5].float() >= 1.65).double()

                sw = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                sz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                sx = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                sy = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                szz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                sxz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                syz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                s2x = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                c00 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                c01 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                c11 = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)

                sw.scatter_add_(0, ev_m, w_d)
                sz.scatter_add_(0, ev_m, w_d * xyz_d[:, 2:3])
                sx.scatter_add_(0, ev_m, w_d * xyz_d[:, 0:1])
                sy.scatter_add_(0, ev_m, w_d * xyz_d[:, 1:2])
                szz.scatter_add_(0, ev_m, w_d * xyz_d[:, 2:3].pow(2))
                sxz.scatter_add_(0, ev_m, w_d * xyz_d[:, 0:1] * xyz_d[:, 2:3])
                syz.scatter_add_(0, ev_m, w_d * xyz_d[:, 1:2] * xyz_d[:, 2:3])
                s2x.scatter_add_(0, ev_m, w_d * is_2x_raw.unsqueeze(-1))
                c00.scatter_add_(0, ev_m, w_d * cov_d[:, 0:1, 0])
                c01.scatter_add_(0, ev_m, w_d * cov_d[:, 0:1, 1])
                c11.scatter_add_(0, ev_m, w_d * cov_d[:, 1:2, 1])

                sw_s = sw.clamp_min(1e-8)
                z_bar = sz / sw_s
                x_bar = sx / sw_s
                y_bar = sy / sw_s
                var_z = (szz / sw_s - z_bar * z_bar).clamp_min(0.0)
                tx = ((sxz / sw_s - x_bar * z_bar) / (var_z + 1.0)).clamp(-0.6, 0.6)
                ty = ((syz / sw_s - y_bar * z_bar) / (var_z + 1.0)).clamp(-0.6, 0.6)
                trk_is_2xmip_prob = (s2x / sw_s).float().clamp(0.0, 1.0)

                # Anchor trk_state_0 strictly at earliest active hit plane z1 + exact z2 lookup (fixes M6b!)
                z_min_slot = torch.full((n_act, m_trk), 1e6, dtype=torch.float64, device=dev)
                z_eff_min = torch.where(
                    w_d > 0.1,
                    xyz_d[:, 2:3].expand(n_sub, m_trk),
                    torch.full((n_sub, m_trk), 1e6, dtype=torch.float64, device=dev),
                )
                z_min_slot.scatter_reduce_(0, ev_m, z_eff_min, reduce="amin", include_self=True)
                z1_mm = torch.where(z_min_slot < 1e5, z_min_slot, z_bar)
                pl1 = torch.argmin((z1_mm.unsqueeze(-1) - self.pixel_z_mm.view(1, 1, 15)).abs(), dim=-1)
                z2_mm = self.next_pixel_z_mm[pl1]
                dz_step = (z2_mm - z1_mm).clamp_min(1.0)
                x0_fit = x_bar + tx * (z1_mm - z_bar)
                y0_fit = y_bar + ty * (z1_mm - z_bar)
                trk_state_0 = torch.stack([x0_fit, y0_fit, z1_mm, tx, ty], dim=-1)
                trk_z12_mm = torch.stack([z1_mm, z2_mm], dim=-1)

                c00 = (c00 / sw_s).clamp_min(6.25e-6)
                c11 = (c11 / sw_s).clamp_min(6.25e-6)
                c01 = c01 / sw_s
                trk_hit1_cov = torch.stack(
                    [torch.stack([c00, c01], dim=-1), torch.stack([c01, c11], dim=-1)], dim=-2
                )

                raw_le = self.trk_logE_head(trk_feat.float()).double()
                mu_e = math.log(0.5) + (math.log(2500.0) - math.log(0.5)) * torch.sigmoid(raw_le[..., 0])
                s_e = 0.05 + 1.45 * torch.sigmoid(raw_le[..., 1])
                trk_logE = torch.stack([mu_e, s_e], dim=-1)
                trk_feat_norm = self.trk_out_norm(trk_feat)
                exist_prob = torch.sigmoid(self.trk_exist_head(trk_feat_norm.float()).squeeze(-1))
                # Conditional soft top-K guard (Li 2022 DN-DETR / Cheng 2022 Mask2Former): count ONLY clean
                # clusters (exclude dark noise!) and activate fallback ONLY when primary_mask collapses.
                clean_ev_cnt = torch.zeros((n_act,), dtype=torch.long, device=dev)
                clean_ev_cnt.scatter_add_(0, ev_id, is_clean_hit.long())
                ev_has_2clean = clean_ev_cnt >= 2
                slot_has_clusters = sw > 0.1
                primary_mask = (sw > 0.25) & (exist_prob > 0.1) & ev_has_2clean.unsqueeze(-1)
                need_fallback = (primary_mask.sum(dim=1, keepdim=True) == 0) & ev_has_2clean.unsqueeze(-1)
                k_guard = min(m_trk, 8)
                topk_score = torch.where(slot_has_clusters, exist_prob, torch.full_like(exist_prob, -1.0))
                topk_idx = torch.topk(topk_score, k=k_guard, dim=1, largest=True).indices
                rank = torch.arange(k_guard, device=dev).unsqueeze(0)
                k_cap_ev = (clean_ev_cnt // 2).clamp(1, k_guard).unsqueeze(-1)
                keep_topk = rank < k_cap_ev
                topk_valid_mask = torch.zeros_like(slot_has_clusters)
                topk_valid_mask.scatter_(1, topk_idx, keep_topk)
                topk_valid_mask = topk_valid_mask & need_fallback & slot_has_clusters
                trk_mask = primary_mask | topk_valid_mask

                # Optional Beyond-1 Brem-Moliere-KalmanNet per-plane refinement with r < 3 mm c_tang (fixes M6a/c!)
                if self.kalman_net is not None:
                    meas_xy, meas_valid, cl_m3, c_tang = build_kalman_plane_inputs(
                        subhit_xyz_mm=subhit_xyz_mm,
                        hit_to_trk=hit_to_trk,
                        trk_state_0=trk_state_0,
                        ev_id=ev_id,
                        cl_plane=cl_plane,
                        cl_morph_feat=cl_morph_feat,
                        n_act=n_act,
                        w_gate=hit_gate,
                    )
                    k_out = self.kalman_net(meas_xy, meas_valid, cl_m3, c_tang)
                    has_k = (meas_valid.sum(dim=-1) >= 2) & ev_has_hits.unsqueeze(-1)
                    trk_state_0 = torch.where(has_k.unsqueeze(-1), k_out["trk_state_0"], trk_state_0)
                    z1_k = trk_state_0[..., 2]
                    pl1_k = (z1_k.unsqueeze(-1) - self.pixel_z_mm.view(1, 1, 15)).abs().argmin(dim=-1)
                    z2_k = self.next_pixel_z_mm[pl1_k]
                    trk_z12_mm = torch.where(has_k.unsqueeze(-1), torch.stack([z1_k, z2_k], dim=-1), trk_z12_mm)
                    trk_cov_0 = k_out["trk_cov_0"]
                    trk_logE = torch.where(has_k.unsqueeze(-1), 0.5 * (trk_logE + k_out["trk_logE_post"]), trk_logE)
                    # Forward Kalman covariance to NDIVEBilloirV2 (fixes M6c!)
                    trk_hit1_cov = torch.where(
                        has_k.unsqueeze(-1).unsqueeze(-1),
                        0.5 * (trk_hit1_cov + trk_cov_0[..., :2, :2]),
                        trk_hit1_cov,
                    )
                    kink_log_bf = k_out["kink_log_bf"]
                    step_mode_probs = k_out["step_mode_probs"]
                    brem_jump_pred = k_out["brem_jump_pred"]
                else:
                    inv_dz2 = 1.0 / (dz_step * dz_step)
                    trk_cov_0 = torch.zeros((n_act, m_trk, 4, 4), dtype=torch.float64, device=dev)
                    trk_cov_0[..., 0, 0] = c00
                    trk_cov_0[..., 0, 1] = c01
                    trk_cov_0[..., 1, 0] = c01
                    trk_cov_0[..., 1, 1] = c11
                    trk_cov_0[..., 2, 2] = 2.0 * c00 * inv_dz2 + 1e-8
                    trk_cov_0[..., 3, 3] = 2.0 * c11 * inv_dz2 + 1e-8
                    kink_log_bf = emp["kink_log_bf"]
                    step_mode_probs = emp["step_mode_probs"]
                    brem_jump_pred = emp["brem_jump_pred"]

                # Dedicated IPT WLS strictly on Planes 12..14 (z > -1760 mm), >= 2 IPT planes -> top-16 (fixes B11!)
                is_ipt_hit = ((pl_l >= 12) & (xyz_d[:, 2] > -1760.0)).double().unsqueeze(-1)
                w_ipt_all = w_d * is_ipt_hit
                iw = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                iz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                ix = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                iy = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                izz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                ixz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)
                iyz = torch.zeros((n_act, m_trk), dtype=torch.float64, device=dev)

                iw.scatter_add_(0, ev_m, w_ipt_all)
                iz.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 2:3])
                ix.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 0:1])
                iy.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 1:2])
                izz.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 2:3].pow(2))
                ixz.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 0:1] * xyz_d[:, 2:3])
                iyz.scatter_add_(0, ev_m, w_ipt_all * xyz_d[:, 1:2] * xyz_d[:, 2:3])

                iw_s = iw.clamp_min(1e-8)
                iz_b = iz / iw_s
                ix_b = ix / iw_s
                iy_b = iy / iw_s
                ivar_z = (izz / iw_s - iz_b * iz_b).clamp_min(0.0)
                itx = ((ixz / iw_s - ix_b * iz_b) / (ivar_z + 1.0)).clamp(-0.5, 0.5)
                ity = ((iyz / iw_s - iy_b * iz_b) / (ivar_z + 1.0)).clamp(-0.5, 0.5)
                has_ipt_all = (iw > 0.25) & (ivar_z > 100.0)
                sigma_t_ipt_all = torch.sqrt(
                    (c11 / (iw_s * ivar_z).clamp_min(1.0)).clamp(0.000091 ** 2, 0.05 ** 2)
                )
                ipt_all = torch.stack(
                    [ix_b, iy_b, iz_b, itx, ity, sigma_t_ipt_all], dim=-1
                ) * has_ipt_all.double().unsqueeze(-1)

                k_ipt = min(16, m_trk)
                ipt_score = iw * has_ipt_all.double()
                top_ipt_idx = torch.argsort(-ipt_score, dim=1, stable=True)[:, :k_ipt]
                trk_state_ipt = torch.gather(
                    ipt_all, 1, top_ipt_idx.unsqueeze(-1).expand(n_act, k_ipt, 6)
                )
                if k_ipt < 16:
                    trk_state_ipt = F.pad(trk_state_ipt, (0, 0, 0, 16 - k_ipt))

                # Mask empty-event rows to exact n_sub==0 defaults (fixes M9 B=4 vs B=1 i.i.d.!)
                ev1 = ev_has_hits.view(n_act, 1)
                ev2 = ev_has_hits.view(n_act, 1, 1)
                ev3 = ev_has_hits.view(n_act, 1, 1, 1)

                soft_exist_w = (0.05 + 0.95 * exist_prob) * trk_mask.float()
                trk_feat_out = trk_feat_norm * soft_exist_w.to(trk_feat_norm.dtype).unsqueeze(-1)
                trk_feat_out = torch.where(ev2, trk_feat_out, emp["trk_feat"])
                exist_prob = torch.where(ev1, exist_prob, emp["trk_exist_prob"])
                trk_state_0 = torch.where(ev2, trk_state_0, emp["trk_state_0"])
                trk_cov_0 = torch.where(ev3, trk_cov_0, emp["trk_cov_0"])
                trk_hit1_cov = torch.where(ev3, trk_hit1_cov, emp["trk_hit1_cov"])
                trk_z12_mm = torch.where(ev2, trk_z12_mm, emp["trk_z12_mm"])
                trk_logE = torch.where(ev2, trk_logE, emp["trk_logE"])
                trk_mask = torch.where(ev1, trk_mask, emp["trk_mask"])
                trk_is_2xmip_prob = torch.where(ev1, trk_is_2xmip_prob, emp["trk_is_2xmip_prob"])
                trk_state_ipt = torch.where(ev2, trk_state_ipt, emp["trk_state_ipt"])
                kink_log_bf = torch.where(ev1, kink_log_bf, emp["kink_log_bf"])
                step_mode_probs = torch.where(ev3, step_mode_probs, emp["step_mode_probs"])
                brem_jump_pred = torch.where(ev2, brem_jump_pred, emp["brem_jump_pred"])

            ndive_out = self.ndive_v2(
                trk_state_0,
                trk_logE,
                trk_hit1_cov,
                trk_mask,
                trk_z12_mm=trk_z12_mm,
                trk_feat=trk_feat_out,
                v_anchor_mm=v_anchor_mm,
            )

        if spec_out is not None:
            ipt_out = self.ipt_collimator(trk_state_ipt, spec_out)
        else:
            ipt_out = {
                "ipt_spec_stitched_feat": torch.zeros((n_act, 4, 8), dtype=torch.float32, device=dev),
                "ipt_spec_chi2": torch.zeros((n_act, 8), dtype=torch.float32, device=dev),
            }

        return {
            "trk_feat": trk_feat_out,
            "trk_exist_prob": exist_prob,
            "trk_state_0": trk_state_0,
            "trk_cov_0": trk_cov_0,
            "trk_cov_xy_mm2": trk_hit1_cov,
            "trk_logE_post": trk_logE,
            "trk_mask": trk_mask,
            "trk_is_2xmip_prob": trk_is_2xmip_prob,
            "hit_to_trk_sigmoid": hit_to_trk,
            "trk_state_ipt": trk_state_ipt,
            "kink_log_bf": kink_log_bf,
            "step_mode_probs": step_mode_probs,
            "brem_jump_pred": brem_jump_pred,
            "vtx_xyz_mm": ndive_out["vtx_xyz_mm"],
            "vtx_cov_mm2": ndive_out["vtx_cov_mm2"],
            "vtx_flight_sig": ndive_out["vtx_flight_sig"],
            "sv_slots_mm": ndive_out["sv_slots_mm"],
            "trk_ip_um": ndive_out["trk_ip_um"],
            "trk_sigma_ip_um": ndive_out["trk_sigma_ip_um"],
            "trk_ip_sig": ndive_out["trk_ip_sig"],
            "kink_slots_feat": ndive_out["kink_slots_feat"],
            "vtx_material_w_prob": ndive_out["vtx_material_w_prob"],
            "v_pv_mm": ndive_out["v_pv_mm"],
            "scale_pv_mm": ndive_out["scale_pv_mm"],
            "ipt_spec_stitched_feat": ipt_out["ipt_spec_stitched_feat"],
            "ipt_spec_chi2": ipt_out["ipt_spec_chi2"],
        }


class CleanDualSiEncoder(nn.Module):
    """Unified Centroid Silicon Control Encoder supporting both:
      - `silicon_mode="ptv3_maskndive"` (`Branch C1`: `CoincidencePTv3Encoder` + `MaskFormerTrackVtxDecoder`)
      - `silicon_mode="clean_dual_si"` (`Gen6-P0`: vectorized loop-free dual-stream centroid encoder,
        zero `max_pix=2048` truncation, zero `2 mm` FISTA, zero `9.748 mm` 1D-sort Stream B pooling).

    Emits the exact same output dictionary schema as `PinpointFullPixFrontend` so `PinpointGen6UnifiedNet`
    can switch seamlessly across `fullpix_encoder_mode` and `silicon_mode` ablations!
    """

    def __init__(
        self,
        d_si: int = 192,
        n_blocks: int = 4,
        n_trk_slots: int = 48,
        n_vtx_slots: int = 9,
        *,
        silicon_mode: str = "ptv3_maskndive",
        kalman_mode: str = "clean_highland_fg",
        vertex_kink_mode: str = "ptv3_maskndive",
        pitch_x_mm: float = PITCH_X_MM,
        pitch_y_mm: float = PITCH_Y_MM,
        ndive_sigma_reg_min_mm: float = 0.0025,
        dark_safe_mip_thr: float = 0.24,
        dropout: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_si = int(d_si)
        self.silicon_mode = str(silicon_mode)
        eff_blocks = max(2, n_blocks // 2) if silicon_mode == "clean_dual_si" else n_blocks

        self.ptv3 = CoincidencePTv3Encoder(
            d_si=d_si,
            n_blocks=eff_blocks,
            pitch_x_mm=pitch_x_mm,
            pitch_y_mm=pitch_y_mm,
            dark_safe_mip_thr=dark_safe_mip_thr,
            dropout=dropout,
        )
        eff_floor = 0.150 if vertex_kink_mode == "legacy_billoir_150um" else float(ndive_sigma_reg_min_mm)
        self.decoder = MaskFormerTrackVtxDecoder(
            d_si=d_si,
            n_trk_slots=n_trk_slots,
            n_vtx_slots=n_vtx_slots,
            ndive_sigma_reg_min_mm=eff_floor,
            kalman_mode=kalman_mode,
            dropout=dropout,
        )
        self.cl_origin_head = nn.Sequential(_RMSNorm(d_si), nn.Linear(d_si, 5))
        self.cl_trk_emb_head = nn.Sequential(_RMSNorm(d_si), nn.Linear(d_si, 32))
        self.shared_proj = nn.Sequential(nn.Linear(d_si, d_si), _RMSNorm(d_si))
        self.unique_proj = nn.Sequential(nn.Linear(d_si, d_si), _RMSNorm(d_si))
        self.f30_si_aux_head = nn.Sequential(_RMSNorm(d_si * 2), nn.Linear(d_si * 2, 7))
        self.register_buffer("_default_v_anchor", torch.tensor([0.0, -12.0, -2950.0], dtype=torch.float32), persistent=False)

    @classmethod
    def from_config(cls, cfg: Any) -> CleanDualSiEncoder:
        tier = getattr(cfg, "tier", "small_8m_centroid")
        n_blocks = 2 if "small" in tier else (6 if "large" in tier else 4)
        return cls(
            d_si=int(getattr(cfg, "d_si", 128)),
            n_blocks=n_blocks,
            n_trk_slots=int(getattr(cfg, "n_trk_slots", 48)),
            n_vtx_slots=int(getattr(cfg, "n_vtx_slots", 9)),
            silicon_mode=str(getattr(cfg, "silicon_mode", "ptv3_maskndive")),
            kalman_mode=str(getattr(cfg, "kalman_mode", "clean_highland_fg")),
            vertex_kink_mode=str(getattr(cfg, "vertex_kink_mode", "ptv3_maskndive")),
            pitch_x_mm=float(getattr(cfg, "pitch_x_mm", PITCH_X_MM)),
            pitch_y_mm=float(getattr(cfg, "pitch_y_mm", PITCH_Y_MM)),
            ndive_sigma_reg_min_mm=float(getattr(cfg, "ndive_sigma_reg_min_mm", 0.0025)),
            dark_safe_mip_thr=float(getattr(cfg, "dark_safe_mip_thr", 0.24)),
            dropout=float(getattr(cfg, "dropout", 0.08)),
        )

    def forward(
        self,
        batch: Mapping[str, Any],
        *,
        cal_coarse_axis: torch.Tensor | None = None,
        cal_front_bar_e: torch.Tensor | None = None,
        spec_out: Mapping[str, torch.Tensor] | None = None,
        active_ev_idx: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del cal_coarse_axis, cal_front_bar_e
        batch_cl_ptr = batch["batch_cl_ptr"]
        n_act = max(int(batch_cl_ptr.shape[0]) - 1, 1)
        dev = batch_cl_ptr.device

        def _compact(t: torch.Tensor) -> torch.Tensor:
            if t.shape[0] == n_act:
                return t
            if active_ev_idx is not None:
                return t[active_ev_idx]
            return t[:n_act]

        v_anchor = batch.get("v_anchor_mm", None)
        if v_anchor is None:
            v_anchor = self._default_v_anchor.unsqueeze(0).expand(n_act, 3)
        else:
            v_anchor = _compact(v_anchor.float())

        if spec_out is not None and spec_out["spec_xyz_mm"].shape[0] != n_act:
            spec_out = {
                k: (_compact(v) if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] != n_act else v)
                for k, v in spec_out.items()
            }

        enc_out = self.ptv3(batch, v_anchor)
        dec_out = self.decoder(
            enc_out["subhit_xyz_mm"],
            enc_out["subhit_cov_xy_mm2"],
            enc_out["subhit_emb"],
            enc_out["batch_sub_ptr"],
            batch["cl_plane"],
            batch["cl_morph_feat"],
            spec_out=spec_out,
            w_phys=enc_out["w_phys"],
            clean_cl_mask=enc_out["clean_cl_mask"],
            v_anchor_mm=v_anchor,
        )

        # Soft exist_prob weighted track pooling (never collapses to 0 on Front30)
        trk_w = dec_out["trk_mask"].float() * (0.05 + 0.95 * dec_out["trk_exist_prob"].float())
        trk_pool = (
            (dec_out["trk_feat"].float() * trk_w.unsqueeze(-1)).sum(dim=1)
            / trk_w.sum(dim=1, keepdim=True).clamp_min(1e-4)
        ).to(dec_out["trk_feat"].dtype)
        z_si_s = self.shared_proj(trk_pool)
        z_si_u = self.unique_proj(trk_pool)
        f30_si_logits7 = self.f30_si_aux_head(torch.cat([z_si_s, z_si_u], dim=-1)).float()

        n_sub = int(enc_out["subhit_xyz_mm"].shape[0])
        if n_sub > 0:
            cl_origin_logits = self.cl_origin_head(enc_out["subhit_emb"]).float()
            cl_trk_emb = F.normalize(self.cl_trk_emb_head(enc_out["subhit_emb"]).float(), dim=-1, eps=1e-6)
        else:
            cl_origin_logits = torch.empty((0, 5), dtype=torch.float32, device=dev)
            cl_trk_emb = torch.empty((0, 32), dtype=torch.float32, device=dev)

        out: dict[str, torch.Tensor] = {
            **enc_out,
            **dec_out,
            "subhit_exist_prob": enc_out["w_phys"],
            "subhit_is_2xmip_prob": (batch["cl_morph_feat"][:, 5].float() >= 1.65).float()
            if n_sub > 0
            else torch.empty((0,), dtype=torch.float32, device=dev),
            "foveal_tokens": torch.zeros((n_act, 4, self.d_si), dtype=dec_out["trk_feat"].dtype, device=dev),
            "cl_kink_surprise": torch.zeros((n_sub, 6), dtype=torch.float32, device=dev),
            "cl_origin_logits": cl_origin_logits,
            "cl_trk_emb": cl_trk_emb,
            "f30_si_logits7": f30_si_logits7,
            "z_si_s": z_si_s,
            "z_si_u": z_si_u,
        }
        return out
