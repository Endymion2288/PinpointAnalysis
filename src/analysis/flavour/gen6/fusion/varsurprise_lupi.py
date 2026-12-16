"""Stage III (Branch B2 + P0-D): 3-Mode M3-VarJEPA Physical Surprise & Full-Pixel -> ScintOnly LUPI.

Implements:
- 3-mode (EM / Hadronic / MIP) gated heteroscedastic Gaussian-mixture cross-detector world model
  across three causal pairs: (1) Si -> Cal_Front, (2) Cal_Front(0..17) -> Cal_Back(18..53),
  (3) (Si, Cal_Tail) -> Spec.
- Closed-form log-sum-exp NLL & PCME++ closed-form sampled distance (zero MC sampling).
- Detached H_null baseline density model outputting the 8D Mahalanobis Physical Surprise vector
  `surprise_vec (B, 8)` (pure-observable at inference, Gate-A == 0.0).
- `strip_silicon_observables(batch)`: physically strips all silicon inputs & recomputes
  scintillator-only `v_anchor_mm` / `o_route` so the LUPI ScintOnly student has exact 0.0 Si leakage.
- Foreground-masked `FullPix(Si+Cal) -> ScintOnly` LUPI distillation loss.

Zero BatchNorm, zero `.item()`/`.any()` host syncs, strictly single-event i.i.d.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.data_pipeline import (
    N_STATIONS_GEN6,
    SIPM_SAT_FLAG_PE,
    apply_zero_leakage_online_mask,
    compute_gen7_anchor_and_routing,
)
from analysis.flavour.gen6.fusion.mcs_hgpf_uot import RMSNorm

_SILICON_PREFIXES: tuple[str, ...] = ("cl_", "raw_subpix", "ev_raw_ptr", "batch_cl_ptr", "pix_", "vtx_si_")
_SILICON_EXACT_KEYS: frozenset[str] = frozenset(
    {"active_si_idx", "has_vtx_si_obs", "has_downstream_si_obs"}
)


def strip_silicon_observables(
    batch: Mapping[str, torch.Tensor],
    *,
    gen7_anchor_routing: bool | None = None,
    gen74_elliptical_anchor: bool | None = None,
) -> dict[str, Any]:
    """Physically strip ALL silicon observables from a batch for LUPI ScintOnly student pass.

    Guarantees that corrupting or modifying ANY silicon tensor OR ANY silicon-derived column of
    `global_feat_clean`, `o_route`, `v_anchor_mm`, `has_si_obs`, `regime_obs_id`, or
    `sim_diffusion_um` changes the stripped student batch by strictly `0.0`.
    Delegates directly to `data_pipeline.apply_zero_leakage_online_mask` whenever CSR bar tensors
    are present, with a bit-consistent pure-scintillator fallback for dense-grid-only unit tests.
    """
    stripped: dict[str, Any] = {}
    for k, v in batch.items():
        if k in _SILICON_EXACT_KEYS or any(k.startswith(p) for p in _SILICON_PREFIXES):
            continue
        stripped[k] = v

    # Determine batch size and device strictly from non-silicon tensors
    if "o_route" in stripped:
        ref = stripped["o_route"]
        bsz = int(ref.shape[0])
        dev = ref.device
    elif "scint_pe_grid" in stripped:
        ref = stripped["scint_pe_grid"]
        bsz = int(ref.shape[0])
        dev = ref.device
    elif "global_feat_clean" in stripped:
        ref = stripped["global_feat_clean"]
        bsz = int(ref.shape[0])
        dev = ref.device
    elif "spec_feat_clean" in stripped:
        ref = stripped["spec_feat_clean"]
        bsz = int(ref.shape[0])
        dev = ref.device
    else:
        ref = stripped["bar_cu_seqlens"]
        bsz = int(ref.shape[0]) - 1
        dev = ref.device

    # Provide canonical empty silicon placeholders (uint16 peak col/row matching R3 schema)
    stripped["cl_plane"] = torch.zeros((0,), dtype=torch.uint8, device=dev)
    stripped["cl_peak_col"] = torch.zeros((0,), dtype=torch.uint16, device=dev)
    stripped["cl_peak_row"] = torch.zeros((0,), dtype=torch.uint16, device=dev)
    stripped["cl_morph_feat"] = torch.zeros((0, 8), dtype=torch.float32, device=dev)
    stripped["cl_raw_ptr"] = torch.zeros((1,), dtype=torch.int64, device=dev)
    stripped["batch_cl_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
    stripped["raw_subpix_rcq"] = torch.zeros((0, 3), dtype=torch.float32, device=dev)
    stripped["ev_raw_ptr"] = torch.zeros((bsz + 1,), dtype=torch.int64, device=dev)
    # Zero sim_diffusion_um so global_feat_clean[:, 21] cannot carry silicon sensor information
    if "sim_diffusion_um" in stripped:
        stripped["sim_diffusion_um"] = torch.zeros((bsz,), dtype=torch.float32, device=dev)

    if "spec_feat_clean" not in stripped:
        stripped["spec_feat_clean"] = torch.zeros((bsz, 10), dtype=torch.float32, device=dev)
    if "o_route" not in stripped:
        stripped["o_route"] = torch.zeros((bsz, 8), dtype=torch.float32, device=dev)

    use_g7_ar = (
        bool(gen7_anchor_routing)
        if gen7_anchor_routing is not None
        else (("first_real_st" in batch) or ("has_vtx_si_obs" in batch))
    )
    use_g74_ell = (
        bool(gen74_elliptical_anchor)
        if gen74_elliptical_anchor is not None
        else ("anchor_aniso_feat" in batch)
    )

    # Canonical path: delegate to data_pipeline.apply_zero_leakage_online_mask (exact Pinpoint_G4 geometry!)
    if "bar_pe_sat" in stripped and "bar_cu_seqlens" in stripped:
        enc = stripped.get("bar_view_idx_encoding", "linear40")
        if not isinstance(enc, str):
            enc = "linear40"
        return dict(
            apply_zero_leakage_online_mask(
                stripped,  # type: ignore[arg-type]
                masked_si_planes=None,
                masked_cal_stations=None,
                view_idx_encoding=enc,  # type: ignore[arg-type]
                gen7_anchor_routing=use_g7_ar,
                gen74_elliptical_anchor=use_g74_ell,
            )
        )

    # Dense-grid-only fallback (synthetic unit tests without CSR bars): exact same Pinpoint_G4 formula
    if "scint_pe_grid" in stripped:
        pe_grid = stripped["scint_pe_grid"].float().clamp_min(0.0)
        val_grid = (
            stripped["scint_valid_grid"].bool()
            if "scint_valid_grid" in stripped
            else (pe_grid > 0.0)
        )
    else:
        pe_grid = torch.zeros((bsz, 2, N_STATIONS_GEN6, 40), dtype=torch.float32, device=dev)
        val_grid = torch.zeros((bsz, 2, N_STATIONS_GEN6, 40), dtype=torch.bool, device=dev)

    if use_g7_ar:
        g7_ar = compute_gen7_anchor_and_routing(
            pe_grid,
            val_grid,
            stripped["cl_plane"],
            stripped["cl_peak_col"],
            stripped["cl_peak_row"],
            stripped["cl_morph_feat"],
            torch.empty((0,), dtype=torch.int64, device=dev),
            stripped["spec_feat_clean"],
            sim_diffusion_um=stripped.get("sim_diffusion_um"),
            mc_provenance_id=stripped.get("mc_provenance_id"),
            gen74_elliptical_anchor=use_g74_ell,
        )
        stripped["v_anchor_mm"] = g7_ar["v_anchor_mm"]
        stripped["o_route"] = g7_ar["o_route"]
        stripped["regime_obs_id"] = g7_ar["regime_obs_id"]
        stripped["has_si_obs"] = g7_ar["has_vtx_si_obs"]
        stripped["has_vtx_si_obs"] = g7_ar["has_vtx_si_obs"]
        stripped["has_downstream_si_obs"] = g7_ar["has_downstream_si_obs"]
        stripped["first_real_st"] = g7_ar["first_real_st"]
        stripped["global_feat_clean"] = g7_ar["global_feat_clean"]
        if "anchor_aniso_feat" in g7_ar:
            stripped["anchor_aniso_feat"] = g7_ar["anchor_aniso_feat"]
        else:
            stripped.pop("anchor_aniso_feat", None)
        return stripped

    # When Gen7 anchor routing is explicitly disabled, drop any stale Gen7 routing key
    stripped.pop("first_real_st", None)
    stripped.pop("anchor_aniso_feat", None)

    from analysis.flavour.gen6.data_pipeline import _get_geom_tensors
    _, st_z_t, bar_x_t, bar_y_t, _ = _get_geom_tensors(dev)

    st_pe = pe_grid.sum(dim=(1, 3))
    pe_sum = st_pe.sum(dim=1)
    front_pe = st_pe[:, :6].sum(dim=1)
    n_sat = (pe_grid >= float(SIPM_SAT_FLAG_PE)).float().sum(dim=(1, 2, 3))
    n_bars = val_grid.float().sum(dim=(1, 2, 3))

    st_active = st_pe >= 50.0
    st_idx_grid = torch.arange(N_STATIONS_GEN6, device=dev, dtype=torch.int64).unsqueeze(0).expand(bsz, -1)
    first_st = torch.where(st_active, st_idx_grid, torch.full_like(st_idx_grid, N_STATIONS_GEN6)).amin(dim=1)

    wx = pe_grid[:, 0].sum(dim=1)
    wy = pe_grid[:, 1].sum(dim=1)
    sum_wx = wx.sum(dim=1)
    sum_wy = wy.sum(dim=1)
    vx = torch.where(sum_wx > 1.0, (wx * bar_x_t.unsqueeze(0)).sum(dim=1) / sum_wx.clamp_min(1.0), torch.full((bsz,), 77.0, device=dev))
    vy = torch.where(sum_wy > 1.0, (wy * bar_y_t.unsqueeze(0)).sum(dim=1) / sum_wy.clamp_min(1.0), torch.full((bsz,), -12.0, device=dev))
    vz = st_z_t[first_st.clamp(0, N_STATIONS_GEN6 - 1)]

    spec_f = stripped["spec_feat_clean"].float()
    has_inbore = spec_f[:, 0] > 0.5
    zeros_b = torch.zeros(bsz, dtype=torch.float32, device=dev)
    ones_b = torch.ones(bsz, dtype=torch.float32, device=dev)
    prov = stripped["mc_provenance_id"].float() if "mc_provenance_id" in stripped else zeros_b

    stripped["v_anchor_mm"] = torch.stack([vx, vy, vz], dim=-1)
    stripped["has_si_obs"] = torch.zeros((bsz,), dtype=torch.bool, device=dev)
    stripped["regime_obs_id"] = torch.where(
        has_inbore,
        torch.full((bsz,), 3, dtype=torch.int64, device=dev),
        torch.full((bsz,), 2, dtype=torch.int64, device=dev),
    )
    stripped["o_route"] = torch.stack(
        [
            zeros_b,
            zeros_b,
            ones_b,
            has_inbore.float(),
            first_st.float() / 54.0,
            ones_b,  # first_si_vis = 15 -> 15/15 = 1.0
            zeros_b,
            torch.log1p(front_pe) / 12.0,
        ],
        dim=-1,
    )
    stripped["global_feat_clean"] = torch.stack(
        [
            zeros_b,
            torch.log1p(n_bars) / 8.0,
            torch.log1p(n_sat) / 5.0,
            torch.log1p(pe_sum) / 14.0,
            torch.log1p(front_pe) / 12.0,
            first_st.float() / 54.0,
            ones_b,
            zeros_b,
            zeros_b,
            vx / 200.0,
            vy / 200.0,
            (vz + 2350.0) / 700.0,
            zeros_b,
            zeros_b,
            zeros_b,
            zeros_b,
            zeros_b,
            zeros_b,
            spec_f[:, 0],
            spec_f[:, 3],
            spec_f[:, 4],
            zeros_b,
            prov,
        ],
        dim=-1,
    )
    return stripped


def slice_obs_batch_for_lupi(
    batch: Mapping[str, Any],
    act_idx: torch.Tensor,
) -> dict[str, Any]:
    """Slice non-silicon pure observables in `batch` to indices `act_idx` (arbitrary order/duplicates safe)
    so LUPI student forward runs ONLY on `has_si_obs == True` events (`~8.6%` of batch; 100% exact!).
    """
    bsz = int(batch["o_route"].shape[0])
    dev = batch["o_route"].device
    idx = act_idx.to(device=dev, dtype=torch.int64).reshape(-1)
    n_act = int(idx.shape[0])
    sub: dict[str, Any] = {}

    bar_varlen_keys = {
        "bar_pe_sat",
        "bar_time_ns",
        "bar_station",
        "bar_view_idx",
        "bar_flank_near_pe",
        "bar_flank_far_pe",
        "bar_flank_long_pe",
    }
    for k, v in batch.items():
        if k in _SILICON_EXACT_KEYS or any(k.startswith(p) for p in _SILICON_PREFIXES):
            continue
        if k in bar_varlen_keys or k == "bar_cu_seqlens":
            continue
        if isinstance(v, torch.Tensor) and v.ndim >= 1 and int(v.shape[0]) == bsz:
            sub[k] = v.index_select(0, idx)
        else:
            sub[k] = v

    if "bar_cu_seqlens" in batch and "bar_pe_sat" in batch:
        cu = batch["bar_cu_seqlens"].to(device=dev, dtype=torch.int64)
        counts_b = (cu[1:] - cu[:-1]).clamp_min(0)
        sel_starts = cu.index_select(0, idx)
        sel_counts = counts_b.index_select(0, idx)
        new_cu = torch.zeros((n_act + 1,), dtype=torch.int32, device=dev)
        if n_act > 0:
            torch.cumsum(sel_counts.to(torch.int32), dim=0, out=new_cu[1:])
        n_bars = int(batch["bar_pe_sat"].shape[0])
        if n_bars > 0 and n_act > 0:
            # Order-preserving & duplicate-safe CSR gather matching `idx` order verbatim
            sel_ev = torch.repeat_interleave(
                torch.arange(n_act, device=dev, dtype=torch.int64), sel_counts
            )
            n_sel = int(sel_ev.shape[0])
            if n_sel > 0:
                new_cu_64 = new_cu.to(torch.int64)
                local_pos = torch.arange(n_sel, device=dev, dtype=torch.int64) - new_cu_64[sel_ev]
                bar_gather_idx = (sel_starts[sel_ev] + local_pos).clamp(0, n_bars - 1)
                for bk in bar_varlen_keys:
                    if bk in batch and isinstance(batch[bk], torch.Tensor):
                        sub[bk] = batch[bk].index_select(0, bar_gather_idx)
            else:
                empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
                for bk in bar_varlen_keys:
                    if bk in batch and isinstance(batch[bk], torch.Tensor):
                        sub[bk] = batch[bk].index_select(0, empty_i)
        else:
            empty_i = torch.empty((0,), dtype=torch.int64, device=dev)
            for bk in bar_varlen_keys:
                if bk in batch and isinstance(batch[bk], torch.Tensor):
                    sub[bk] = batch[bk].index_select(0, empty_i)
        sub["bar_cu_seqlens"] = new_cu

    return sub


class _ThreeModeGaussianPredictor(nn.Module):
    """3-mode (EM / Hadronic / MIP) heteroscedastic Gaussian-mixture conditional predictor."""

    def __init__(self, d_in: int, d_out: int, d_hidden: int = 128, n_modes: int = 3) -> None:
        super().__init__()
        self.d_out = d_out
        self.n_modes = n_modes
        self.norm = RMSNorm(d_in)
        self.gate = nn.Sequential(
            nn.Linear(d_in, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, n_modes),
        )
        self.experts = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_in, d_hidden),
                    nn.SiLU(),
                    nn.Linear(d_hidden, 2 * d_out),
                )
                for _ in range(n_modes)
            ]
        )

    def forward(
        self,
        ctx: torch.Tensor,
        tgt_mu: torch.Tensor,
        tgt_var: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute mixture NLL, aleatoric log-variance, max Mahalanobis z-score, and mode probs.

        All calculations performed in FP32 for exact numerical stability.
        """
        dev = ctx.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            h = self.norm(ctx.float())
            log_pi = F.log_softmax(self.gate(h), dim=-1)  # (B, K)
            pi = torch.exp(log_pi)

            mus = []
            log_vars = []
            for exp in self.experts:
                raw = exp(h)
                mu_k, lv_k = raw.chunk(2, dim=-1)
                mus.append(mu_k)
                log_vars.append(lv_k.clamp(-6.0, 4.0))

            mu_hat = torch.stack(mus, dim=1)  # (B, K, D)
            log_var_hat = torch.stack(log_vars, dim=1)  # (B, K, D)
            var_hat = torch.exp(log_var_hat)

            y_mu = tgt_mu.float().unsqueeze(1)  # (B, 1, D)
            y_var = tgt_var.float().clamp(1e-4, 10.0).unsqueeze(1)  # (B, 1, D)

            sq_diff = (y_mu - mu_hat).pow(2)
            # Closed-form expected Gaussian log-likelihood under target posterior N(y_mu, y_var)
            ll_k = -0.5 * (
                (sq_diff + y_var) / var_hat + log_var_hat + math.log(2.0 * math.pi)
            ).mean(dim=-1)  # (B, K) normalized by 1/D
            nll = -torch.logsumexp(log_pi + ll_k, dim=-1)  # (B,)

            # Expected aleatoric entropy proxy: sum_k pi_k * mean_d(log_var_k)
            aleatoric = (pi * log_var_hat.mean(dim=-1)).sum(dim=-1)  # (B,)

            # Expected max normalized Mahalanobis residual across dimensions
            z_abs = torch.sqrt(sq_diff / var_hat.clamp_min(1e-5) + 1e-6)  # (B, K, D)
            max_z = (pi * z_abs.max(dim=-1).values).sum(dim=-1)  # (B,)

            return nll, aleatoric, max_z, pi


class M3VarJEPASurpriseLUPI(nn.Module):
    """3-Mode M3-VarJEPA Cross-Detector Physical Surprise + FullPix -> ScintOnly LUPI module.

    Outputs:
    - `surprise_vec (B, 8)` float32:
        [0] s_si_to_cal (0.0 when !has_si_obs)
        [1] u_si_to_cal aleatoric log-var (0.0 when !has_si_obs)
        [2] s_cal_front_to_back (always active across all 4 regimes!)
        [3] u_cal_front_to_back
        [4] s_up_to_spec
        [5] u_up_to_spec
        [6] max_mahalanobis_si_cal (0.0 when !has_si_obs)
        [7] max_mahalanobis_cal_fb
    - `mode_gate_probs (B, 3)` float32: predicted [EM, Hadronic, MIP] transport mode probabilities.
    - `varpred_all_per_evt (B,)` float32: full-class variational ELBO NLL (trainable on r=0..9 & r=14).
    - `varpred_null_per_evt (B,)` float32: detached H_null baseline NLL (mask to light-bg in loss!).
    """

    def __init__(
        self,
        d_si: int = 192,
        d_cal: int = 192,
        d_spec: int = 128,
        d_latent: int = 64,
        d_hidden: int = 128,
    ) -> None:
        super().__init__()
        self.d_latent = d_latent

        # Variational posterior encoders q_phi(z | modality) -> (mu, log_var)
        self.enc_si = nn.Sequential(RMSNorm(d_si), nn.Linear(d_si, 2 * d_latent))
        self.enc_cal_front = nn.Sequential(RMSNorm(d_cal), nn.Linear(d_cal, 2 * d_latent))
        self.enc_cal_back = nn.Sequential(RMSNorm(d_cal), nn.Linear(d_cal, 2 * d_latent))
        self.enc_spec = nn.Sequential(RMSNorm(d_spec), nn.Linear(d_spec, 2 * d_latent))

        # Full-class 3-mode world-model predictors (all events + Pure-SSL r==14)
        self.pred_all_si_cal = _ThreeModeGaussianPredictor(d_latent + 3, d_latent, d_hidden=d_hidden)
        self.pred_all_cal_fb = _ThreeModeGaussianPredictor(d_latent + 3, d_latent, d_hidden=d_hidden)
        self.pred_all_up_spec = _ThreeModeGaussianPredictor(2 * d_latent + 3, d_latent, d_hidden=d_hidden)

        # H_null baseline predictors (operated on stop-gradient latent features -> pure surprise ruler!)
        self.pred_null_si_cal = _ThreeModeGaussianPredictor(d_latent + 3, d_latent, d_hidden=d_hidden)
        self.pred_null_cal_fb = _ThreeModeGaussianPredictor(d_latent + 3, d_latent, d_hidden=d_hidden)
        self.pred_null_up_spec = _ThreeModeGaussianPredictor(2 * d_latent + 3, d_latent, d_hidden=d_hidden)

        self.surprise_norm = nn.LayerNorm(8)

        # LUPI alignment projection (maps student 54-station features to teacher space)
        self.lupi_st_align = nn.Linear(d_cal, d_cal, bias=False)

    @staticmethod
    def _encode_gauss(enc: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = enc(x.float())
        mu, lv = raw.chunk(2, dim=-1)
        var = torch.exp(lv.clamp(-6.0, 2.0))
        return mu, var

    def forward(
        self,
        si_out: Mapping[str, torch.Tensor],
        cal_out: Mapping[str, torch.Tensor],
        spec_out: Mapping[str, torch.Tensor],
        v_anchor_mm: torch.Tensor,
        has_si_obs: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        st_h = cal_out["st_h"]  # (B, 54, d_cal)
        bsz, n_st, d_cal = st_h.shape
        dev = st_h.device

        # Split calorimeter into Front (0..17) and Back (18..53)
        n_split = min(18, max(1, n_st // 3))
        z_cal_front_in = st_h[:, :n_split, :].mean(dim=1)  # (B, d_cal)
        z_cal_back_in = st_h[:, n_split:, :].mean(dim=1)  # (B, d_cal)

        if "z_si_global" in si_out:
            z_si_in = si_out["z_si_global"]
        elif "trk_feat" in si_out:
            tf = si_out["trk_feat"]
            tm = si_out.get("trk_mask", torch.ones(tf.shape[:2], dtype=torch.bool, device=dev)).float()
            z_si_in = (tf * tm.unsqueeze(-1)).sum(dim=1) / tm.sum(dim=1, keepdim=True).clamp_min(1.0)
        else:
            z_si_in = torch.zeros((bsz, self.enc_si[0].weight.shape[0]), dtype=st_h.dtype, device=dev)

        if "z_spec_global" in spec_out:
            z_spec_in = spec_out["z_spec_global"]
        elif "z_spec_s" in spec_out:
            z_spec_in = spec_out["z_spec_s"]
        else:
            sf = spec_out["spec_feat"] if "spec_feat" in spec_out else (
                spec_out["spec_tok_feat"] if "spec_tok_feat" in spec_out else spec_out["spec_feat_tok"]
            )
            sm = spec_out.get(
                "spec_mask",
                spec_out.get("spec_tok_mask", spec_out.get("spec_valid", torch.ones(sf.shape[:2], dtype=torch.bool, device=dev))),
            ).float()[:, : sf.shape[1]]
            z_spec_in = (sf * sm.unsqueeze(-1)).sum(dim=1) / sm.sum(dim=1, keepdim=True).clamp_min(1.0)

        has_si_f = has_si_obs.to(device=dev, dtype=torch.float32)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g_geo = torch.stack(
                [
                    v_anchor_mm.float()[:, 0] / 150.0,
                    v_anchor_mm.float()[:, 1] / 150.0,
                    (v_anchor_mm.float()[:, 2] + 2400.0) / 700.0,
                ],
                dim=-1,
            )

            mu_si, var_si = self._encode_gauss(self.enc_si, z_si_in)
            mu_cf, var_cf = self._encode_gauss(self.enc_cal_front, z_cal_front_in)
            mu_cb, var_cb = self._encode_gauss(self.enc_cal_back, z_cal_back_in)
            mu_sp, var_sp = self._encode_gauss(self.enc_spec, z_spec_in)

            # Gate silicon latent to zero when !has_si_obs
            mu_si = mu_si * has_si_f.unsqueeze(-1)
            var_si = torch.where(has_si_f.unsqueeze(-1) > 0.5, var_si, torch.ones_like(var_si))

            # Full-class world model (gradients flow back into encoders)
            nll_all_sc, _, _, pi_sc = self.pred_all_si_cal(
                torch.cat([mu_si, g_geo], dim=-1), mu_cf, var_cf
            )
            nll_all_fb, _, _, pi_fb = self.pred_all_cal_fb(
                torch.cat([mu_cf, g_geo], dim=-1), mu_cb, var_cb
            )
            nll_all_sp, _, _, pi_sp = self.pred_all_up_spec(
                torch.cat([mu_si, mu_cb, g_geo], dim=-1), mu_sp, var_sp
            )
            varpred_all_per_evt = has_si_f * nll_all_sc + nll_all_fb + 0.5 * nll_all_sp

            # H_null baseline surprise ruler (strict stop-gradient on trunk latents!)
            s_sc, u_sc, mz_sc, _ = self.pred_null_si_cal(
                torch.cat([mu_si.detach(), g_geo], dim=-1), mu_cf.detach(), var_cf.detach()
            )
            s_fb, u_fb, mz_fb, _ = self.pred_null_cal_fb(
                torch.cat([mu_cf.detach(), g_geo], dim=-1), mu_cb.detach(), var_cb.detach()
            )
            s_sp, u_sp, _, _ = self.pred_null_up_spec(
                torch.cat([mu_si.detach(), mu_cb.detach(), g_geo], dim=-1), mu_sp.detach(), var_sp.detach()
            )
            varpred_null_per_evt = has_si_f * s_sc + s_fb + 0.5 * s_sp

            # 8D Physical Surprise vector (zero silicon-dependent entries when !has_si_obs)
            raw_surp = torch.stack(
                [
                    s_sc * has_si_f,
                    u_sc * has_si_f,
                    s_fb,
                    u_fb,
                    s_sp,
                    u_sp,
                    mz_sc * has_si_f,
                    mz_fb,
                ],
                dim=-1,
            ).clamp(-10.0, 20.0)
            # Detach raw_surp before feeding downstream classifier so supervised CE gradients
            # never corrupt the H_null background-only density ruler (`pred_null_*`)!
            surprise_vec = self.surprise_norm(raw_surp.detach())

            mode_gate_probs = (0.4 * pi_fb + 0.4 * has_si_f.unsqueeze(-1) * pi_sc + 0.2 * pi_sp)
            mode_gate_probs = mode_gate_probs / mode_gate_probs.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        return {
            "surprise_vec": surprise_vec,
            "surprise_raw": raw_surp,
            "mode_gate_probs": mode_gate_probs,
            "varpred_all_per_evt": varpred_all_per_evt,
            "varpred_null_per_evt": varpred_null_per_evt,
            "mu_cal_front": mu_cf,
            "mu_cal_back": mu_cb,
        }

    def compute_lupi_distillation_loss(
        self,
        teacher_out: Mapping[str, torch.Tensor],
        student_out: Mapping[str, torch.Tensor],
        station_energy_mev: torch.Tensor,
        has_si_obs: torch.Tensor,
        *,
        temp: float = 2.0,
        lambda_rel: float = 0.5,
        lambda_kd: float = 0.5,
        lambda_pv: float = 0.2,
        lambda_micro: float = 0.5,
    ) -> torch.Tensor:
        """Foreground-masked FullPix (Si+Cal) -> ScintOnly LUPI distillation loss.

        Zero `.item()`/`.any()` syncs; strictly stop-grad on teacher tensors.
        """
        st_s = student_out["st_h"].float()  # (B, 54, d_cal)
        st_t = teacher_out["st_h"].detach().float()
        dev = st_s.device
        si_w = has_si_obs.to(device=dev, dtype=torch.float32)  # (B,)
        denom_ev = si_w.sum().clamp_min(1.0)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            # Foreground station weights w_s^fg = log(1 + E_s) / sum log(1 + E_s')
            e_log = torch.log1p(station_energy_mev.float().clamp_min(0.0))  # (B, 54)
            w_fg = e_log / e_log.sum(dim=-1, keepdim=True).clamp_min(1e-4)  # (B, 54)

            st_s_aligned = self.lupi_st_align(st_s)
            l_feat = ((st_s_aligned - st_t).pow(2).mean(dim=-1) * w_fg).sum(dim=-1)  # (B,)

            # 54x54 longitudinal Gram relation distillation
            gs = torch.matmul(
                F.normalize(st_s_aligned, dim=-1, eps=1e-6),
                F.normalize(st_s_aligned, dim=-1, eps=1e-6).transpose(1, 2),
            )
            gt = torch.matmul(
                F.normalize(st_t, dim=-1, eps=1e-6),
                F.normalize(st_t, dim=-1, eps=1e-6).transpose(1, 2),
            )
            l_rel = (gs - gt).pow(2).mean(dim=(1, 2))  # (B,)

            total_per_evt = l_feat + lambda_rel * l_rel

            if "logits7" in teacher_out and "logits7" in student_out:
                p_t = F.softmax(teacher_out["logits7"].detach().float() / temp, dim=-1)
                log_p_s = F.log_softmax(student_out["logits7"].float() / temp, dim=-1)
                l_kd = (temp ** 2) * F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
                total_per_evt = total_per_evt + lambda_kd * l_kd

            if "v_pv_mm" in teacher_out and "v_pv_mm" in student_out:
                l_pv = (student_out["v_pv_mm"].float() - teacher_out["v_pv_mm"].detach().float()).abs().mean(dim=-1) / 50.0
                total_per_evt = total_per_evt + lambda_pv * l_pv

            if "cal_distilled_micro_feat" in student_out and "si_micro_target_5d" in teacher_out:
                l_mic = F.smooth_l1_loss(
                    student_out["cal_distilled_micro_feat"].float(),
                    teacher_out["si_micro_target_5d"].detach().float(),
                    reduction="none",
                ).mean(dim=-1)
                total_per_evt = total_per_evt + lambda_micro * l_mic

            return (total_per_evt * si_w).sum() / denom_ev
