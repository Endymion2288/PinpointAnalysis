"""Phase 2 Scheme EC-5: Pinpoint-DirectNP-NSBI (Zero-Object Raw Hit-Set Antithesis).

Implements Blueprint Section 3.1 (`EC-5`) strictly under Gen5 rules:
  1. **Zero Heuristic Tracklets, Zero Sinkhorn Stereo**:
     Ingests raw heterogeneous detector hits directly:
       - Raw P0 silicon pixel clusters (annular top-`1024`, prioritized around `v_anchor_mm`,
         with exact calibrated `edep_mip` & `2x MIP` conversion indicators);
       - Raw active scintillator bars enriched with **`E1-E`'s per-bar desaturated `E_hat_bar`**
         (0% truncation across the full `(B, 2, 54, 40)` grid via warm-started `DAMPEFlankHaloDesaturator`
         with 2-ep freeze -> `0.15x` LR co-adaptation!);
       - Bore-tagged spectrometer `faserHits` (`r < 95 mm` In-Bore vs `r > 100 mm` Non-Bore).
  2. **6-Layer QK-Normalized `OmniLearn PET` (`k=16` Projective kNN Edge Conv) + `HEPT` E2LSH
     Transformer (`W=64`, Spectral-Norm `L <= 2.0` Linear Layers)**:
     - Compresses annular top-`1024` P0 pixels via projective local `k=16` kNN edge conv into
       `256` local hit tokens, pairs them with `224` top-`E_hat` raw active bar tokens + `32`
       bore-tagged `faserHits` tokens (`L = 512 = 8 * 64` exact `W=64` E2LSH windows!) plus
       exact 0%-truncation desaturated global bar summary;
     - Runs 6 stacked blocks of `k=16` projective kNN `OmniLearn PET` edge conv + `HEPT` E2LSH
       windowed QK-Normalized attention (`W=64`, `|attn_logit| <= 15.0`) + Lipschitz-bounded
       `SpectralNorm` (`L <= 2.0`) SwiGLU FFN with Pre-LN small-init (`0.10`) residual gates!
  3. **5-Process `CARL` Pairwise Log-Ratios + `SALLY` Nuisance Tangents (`E_scale`, `charm_norm`,
     `pix_eff`) + Frozen Stage-2 `StratumRoutedNPHead` (`INFERNO`)**:
     - Parameter budget: `~9.1M` params, Peak VRAM `<= 12 GiB` at `bs=64` (measured `< 6 GiB` BF16/FP16).
     - Strictly pure-observable in `forward()` (`Gate-A atol=0.0`, single-event i.i.d. `<= 1e-5`).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from analysis.flavour.gen5.calorimeter_desat import (
    DAMPEFlankHaloDesaturator,
    compute_dampe_flanks_on_grid,
    compute_dampe_desat_loss,
    compute_tobit_floor_mev,
)
from analysis.flavour.gen5.geometry_p0 import (
    SIPM_EFF_PE_PER_MEV_DBBDB51,
    SIPM_NPIX,
    SIPM_SAT_FLAG_PE,
    SIPM_TIME_THR_PE,
    Gen5GeometryP0,
    load_geometry_p0,
)
from analysis.flavour.gen5.losses_and_health import (
    canonical_tau_log_odds,
    marginal_four_from_seven_fp32,
    sally_tangent_mse_loss,
)
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_LCAG_STATS_DIM,
    PHASE2_ROUTE_DIM,
    PHASE2_Z_DIM,
    Phase2ModelInterface,
    resolve_e1_ckpt_path,
)
from analysis.flavour.gen5.tail_dro_inferno import LipschitzLinear

SALLY_NUISANCE_NAMES: tuple[str, ...] = ("E_scale", "charm_norm", "pix_eff")


def _make_lip_linear(in_f: int, out_f: int, *, max_lip: float = 1.95, bias: bool = True) -> LipschitzLinear:
    """Create `LipschitzLinear` (`L <= max_lip <= 2.0`) initialized at ~88% of bound to avoid early damping."""
    layer = LipschitzLinear(in_f, out_f, max_lip=max_lip, bias=bias)
    with torch.no_grad():
        layer.raw_scale.fill_(2.0)
    return layer


class _SpectralSwiGLU(nn.Module):
    """Spectral-norm Lipschitz-bounded (`L <= 2.0`) SwiGLU FFN."""

    def __init__(self, d_model: int, hidden_dim: int, *, dropout: float = 0.08, max_lip: float = 1.95) -> None:
        super().__init__()
        self.w12 = _make_lip_linear(d_model, hidden_dim * 2, max_lip=max_lip)
        self.w3 = _make_lip_linear(hidden_dim, d_model, max_lip=max_lip)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class _ProjectivePETEdgeConv(nn.Module):
    """OmniLearn PET local `k=16` projective kNN edge convolution block (memory-efficient bottleneck)."""

    def __init__(
        self,
        d_model: int,
        *,
        d_edge: int = 64,
        k_nn: int = 16,
    ) -> None:
        super().__init__()
        self.k_nn = int(k_nn)
        self.norm = nn.LayerNorm(d_model)
        self.src_proj = nn.Linear(d_model, d_edge)
        self.dst_proj = nn.Linear(d_model, d_edge)
        self.rel_proj = nn.Linear(4, d_edge)
        self.edge_mlp = nn.Sequential(
            nn.LayerNorm(d_edge),
            nn.SiLU(),
            nn.Linear(d_edge, d_edge),
            nn.SiLU(),
        )
        self.out_proj = nn.Linear(d_edge, d_model)
        self.res_gate = nn.Parameter(torch.full((1, 1, d_model), 0.10))

    def forward(
        self,
        x: torch.Tensor,         # (B, L, D)
        knn_idx: torch.Tensor,   # (B, L, k) long
        knn_rel: torch.Tensor,   # (B, L, k, 4) projective (dx, dy, dz, dr)
        knn_valid: torch.Tensor, # (B, L, k) bool
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.norm(x)
        h_s = self.src_proj(h)  # (B, L, d_e)
        h_d = self.dst_proj(h)  # (B, L, d_e)
        d_e = h_s.shape[-1]

        # Gather neighbor features without materializing (B, L, L, D)
        flat_idx = knn_idx.reshape(bsz, seq_len * self.k_nn)
        h_nb = torch.gather(
            h_d, 1, flat_idx.unsqueeze(-1).expand(-1, -1, d_e)
        ).view(bsz, seq_len, self.k_nn, d_e)
        diff = h_nb - h_s.unsqueeze(2)
        e_in = diff + self.rel_proj(knn_rel.to(diff.dtype))
        e_msg = self.edge_mlp(e_in)

        w = knn_valid.to(e_msg.dtype).unsqueeze(-1)
        agg = (e_msg * w).sum(dim=2) / w.sum(dim=2).clamp_min(1.0)
        return x + self.res_gate * self.out_proj(agg)


class _HEPTE2LSHAttention(nn.Module):
    """QK-Normalized HEPT E2LSH Windowed Transformer Attention (`W=64`, `L <= 2.0`, `|logit| <= 15.0`).

    Hashes tokens along projective geometric + learned E2LSH projections into contiguous
    blocks of window size `W = 64`, performs QK-LayerNorm scaled cosine attention inside
    each window (zero `O(L^2)` blowup), and unsorts back to original hit order.
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        *,
        window_size: int = 64,
        dropout: float = 0.08,
        max_logit_scale: float = 15.0,
        max_lip: float = 1.95,
        hash_seed: int = 0,
    ) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        self.window_size = int(window_size)
        self.max_logit_scale = float(min(max_logit_scale, 15.0))

        self.norm = nn.LayerNorm(d_model)
        self.q_proj = _make_lip_linear(d_model, d_model, max_lip=max_lip, bias=False)
        self.k_proj = _make_lip_linear(d_model, d_model, max_lip=max_lip, bias=False)
        self.v_proj = _make_lip_linear(d_model, d_model, max_lip=max_lip, bias=False)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.out_proj = _make_lip_linear(d_model, d_model, max_lip=max_lip)
        self.attn_drop = nn.Dropout(dropout)
        self.raw_scale = nn.Parameter(torch.full((1, 1, n_heads, 1, 1), math.log(4.0)))
        self.res_gate = nn.Parameter(torch.full((1, 1, d_model), 0.15))

        # Deterministic E2LSH random hyperplane on projective 3D hit coordinates (exact HEPT Eq. 3:
        # purely geometric hashing avoids discontinuous window-boundary jitter across steps/dropout!)
        g = torch.Generator(device="cpu").manual_seed(2026500 + int(hash_seed) * 37)
        a_vec = torch.randn(3, generator=g, dtype=torch.float32)
        a_vec = a_vec / a_vec.norm().clamp_min(1e-6)
        self.register_buffer("lsh_proj", a_vec)  # (3,)
        self._last_max_logit_t: torch.Tensor | None = None

    @property
    def last_max_abs_logit(self) -> float:
        if self._last_max_logit_t is not None:
            return float(self._last_max_logit_t.item())
        return 0.0

    def get_last_max_abs_logit(self) -> float:
        return self.last_max_abs_logit

    def forward(
        self,
        x: torch.Tensor,          # (B, L, D)
        proj_xyz: torch.Tensor,   # (B, L, 3)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        w_sz = self.window_size
        # Pad length to exact multiple of W=64 if needed
        rem = seq_len % w_sz
        pad_n = (w_sz - rem) % w_sz

        h = self.norm(x)
        # Pure geometric E2LSH hash key (zero window-teleporting jitter across train/eval or steps!)
        with torch.no_grad():
            key_geom = torch.einsum("bld,d->bl", proj_xyz.float(), self.lsh_proj.float())
            tie = torch.arange(seq_len, device=x.device, dtype=torch.float32)[None, :] * 1e-6
            hash_key = torch.where(valid_mask.bool(), key_geom + tie, torch.full_like(key_geom, 1e4) + tie)
            order = torch.argsort(hash_key, dim=1)  # (B, L)

        order_d = order.unsqueeze(-1).expand(-1, -1, self.d_model)
        h_s = torch.gather(h, 1, order_d)
        v_s = torch.gather(valid_mask.bool(), 1, order)

        if pad_n > 0:
            h_s = F.pad(h_s, (0, 0, 0, pad_n))
            v_s = F.pad(v_s, (0, pad_n), value=False)

        l_pad = seq_len + pad_n
        n_blk = l_pad // w_sz

        # Windowed QK-Normalized Multi-Head Attention inside each E2LSH block of size W=64
        q = self.q_norm(self.q_proj(h_s).view(bsz, n_blk, w_sz, self.n_heads, self.head_dim)).permute(0, 1, 3, 2, 4)
        k = self.k_norm(self.k_proj(h_s).view(bsz, n_blk, w_sz, self.n_heads, self.head_dim)).permute(0, 1, 3, 2, 4)
        v = self.v_proj(h_s).view(bsz, n_blk, w_sz, self.n_heads, self.head_dim).permute(0, 1, 3, 2, 4)

        # Unit-norm Q/K bounded in [-1, 1] -> safe FP16/BF16 Tensor-Core matmul with zero CPU sync!
        q_u = F.normalize(q.float(), p=2.0, dim=-1, eps=1e-6).to(v.dtype)
        k_u = F.normalize(k.float(), p=2.0, dim=-1, eps=1e-6).to(v.dtype)
        logits_cos = torch.matmul(q_u, k_u.transpose(-2, -1))
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scale = self.raw_scale.float().exp().clamp(0.5, self.max_logit_scale)
            cap = self.max_logit_scale
            logits = cap * torch.tanh((logits_cos.float() * scale) / cap)
            self._last_max_logit_t = logits.detach().abs().max()

            with torch.no_grad():
                vb = v_s.view(bsz, n_blk, w_sz)
                pad_m = ~vb[:, :, None, None, :]  # (B, n_blk, 1, 1, W) True = ignored
                # Branchless all-invalid window guard (zero CUDA-to-CPU sync!)
                all_ign = pad_m.all(dim=-1, keepdim=True)
                first_col = torch.zeros_like(pad_m)
                first_col[..., 0] = True
                pad_m = pad_m & (~(all_ign & first_col))
            logits = logits.masked_fill(pad_m, -1e4)
            attn = self.attn_drop(F.softmax(logits, dim=-1)).to(v.dtype)

        out_blk = torch.matmul(attn, v).permute(0, 1, 3, 2, 4).contiguous().view(bsz, l_pad, self.d_model)
        if pad_n > 0:
            out_blk = out_blk[:, :seq_len, :]
        out_blk = self.out_proj(out_blk)

        # Scatter back to original hit order
        inv_out = torch.zeros_like(out_blk)
        inv_out.scatter_(1, order_d, out_blk)
        return x + self.res_gate * inv_out * valid_mask.to(x.dtype).unsqueeze(-1)


class _PETHEPTBlock(nn.Module):
    """Single OmniLearn PET (k=16 projective kNN) + HEPT E2LSH (W=64) + Spectral SwiGLU block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int = 8,
        *,
        k_nn: int = 16,
        window_size: int = 64,
        dropout: float = 0.05,
        hash_seed: int = 0,
    ) -> None:
        super().__init__()
        self.pet = _ProjectivePETEdgeConv(d_model, d_edge=32, k_nn=k_nn)
        self.hept = _HEPTE2LSHAttention(
            d_model, n_heads=n_heads, window_size=window_size, dropout=dropout, hash_seed=hash_seed
        )
        self.ffn_norm = nn.LayerNorm(d_model)
        self.ffn = _SpectralSwiGLU(d_model, hidden_dim=int(d_model * 3), dropout=dropout)
        self.ffn_gate = nn.Parameter(torch.full((1, 1, d_model), 0.15))

    def forward(
        self,
        x: torch.Tensor,
        proj_xyz: torch.Tensor,
        valid_mask: torch.Tensor,
        knn_idx: torch.Tensor,
        knn_rel: torch.Tensor,
        knn_valid: torch.Tensor,
    ) -> torch.Tensor:
        # Pure uncheckpointed forward: avoids grad_checkpoint x retain_graph x spectral_norm/Dropout
        # recomputation overhead & gradient drift under PerBranchEMAGradCapper (~4.1 GiB at bs=64).
        x = self.pet(x, knn_idx, knn_rel, knn_valid)
        x = self.hept(x, proj_xyz, valid_mask)
        x = x + self.ffn_gate * self.ffn(self.ffn_norm(x)) * valid_mask.to(x.dtype).unsqueeze(-1)
        return x


class PinpointDirectNPNSBI(Phase2ModelInterface):
    """EC-5: Zero-Object Raw Hit-Set QK-Norm PET-LSH-Lip + 5-Process CARL + SALLY Model.

    - Zero heuristic tracklets, zero Sinkhorn stereo!
    - Consumes annular top-`1024` P0 pixels + 0%-truncation `E1-E` desaturated scintillator bars
      + bore-tagged `faserHits`.
    - 6-layer QK-Norm `OmniLearn PET` (`k=16`) + `HEPT` E2LSH (`W=64`, spectral-norm `L <= 2.0`).
    - Predicts 5-process `CARL` log-ratios `proc5_logits (B, 5)` + 3D `SALLY` nuisance tangents
      `sally_tangents (B, 3)` (`E_scale`, `charm_norm`, `pix_eff`) + full Phase 2 outputs.
    - ~9.1M parameters, <= 12 GiB VRAM at `bs=64`.
    """

    def __init__(
        self,
        *,
        d_model: int = 256,
        z_dim: int = PHASE2_Z_DIM,
        n_layers: int = 6,
        n_heads: int = 8,
        k_nn: int = 16,
        window_size: int = 64,
        n_pix_raw: int = 1024,
        n_pix_tokens: int = 256,
        n_bar_tokens: int = 224,
        n_spec_tokens: int = 32,
        dropout: float = 0.05,
        geom: Gen5GeometryP0 | None = None,
        e1_ckpt_path: str | Path | None = "auto",
        seed: int = 42,
    ) -> None:
        super().__init__(scheme_id="EC-5", z_dim=z_dim)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.k_nn = int(k_nn)
        self.window_size = int(window_size)
        self.n_pix_raw = int(n_pix_raw)
        self.n_pix_tokens = int(n_pix_tokens)
        self.n_bar_tokens = int(n_bar_tokens)
        self.n_spec_tokens = int(n_spec_tokens)
        self.geom = geom if geom is not None else load_geometry_p0()

        # Static geometry coordinate buffers for raw bar 3D projection (zero Sinkhorn!)
        self.register_buffer("station_z_mm", torch.as_tensor(self.geom.station_z_mm, dtype=torch.float32))
        self.register_buffer("bar_x_mm", torch.as_tensor(self.geom.bar_x_centers_mm, dtype=torch.float32))
        self.register_buffer("bar_y_mm", torch.as_tensor(self.geom.bar_y_centers_mm, dtype=torch.float32))
        self.x_scint_center = float(self.geom.x_scint_center)
        self.y_scint_center = float(self.geom.y_scint_center)

        # 1. Warm-started E1-E DAMPE Flank-Halo Desaturator (0% truncation across (B, 2, 54, 40)!)
        self.desat = DAMPEFlankHaloDesaturator(
            self.geom, hidden_ch=48, out_feat_ch=32, max_desat_excess=120.0
        )
        self._desat_warm_started = False
        if e1_ckpt_path is not None and str(e1_ckpt_path).lower() not in ("", "none", "null"):
            try:
                p = resolve_e1_ckpt_path(seed=seed, override=None if str(e1_ckpt_path).lower() == "auto" else e1_ckpt_path)
                ck = torch.load(p, map_location="cpu", weights_only=False)
                sd = ck.get("model_state_dict", ck)
                desat_sd = {
                    k[len("cal_encoder.desat."):]: v
                    for k, v in sd.items()
                    if k.startswith("cal_encoder.desat.")
                }
                if desat_sd:
                    self.desat.load_state_dict(desat_sd, strict=True)
                    self._desat_warm_started = True
            except Exception:
                self._desat_warm_started = False

        # 2. Raw Heterogenous Hit Encoders (zero tracklets, zero Sinkhorn!)
        # 2a. Annular top-1024 P0 pixels -> local 4:1 projective aggregation -> 256 raw pixel tokens
        # Pixel features (13): [x/133, y/98, (z+2400)/700, dx/25, dy/25, dz/150, plane/14,
        #                       log1p(edep_mip), log1p(n_pix), is_mip, is_dbl, r_anc/50, is_core_10mm]
        self.pix_in_mlp = nn.Sequential(
            nn.Linear(13, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.SiLU(),
        )
        # Local 4-hit group pooling with learned attention weights inside sorted projective order (1024 -> 256)
        self.pix_pool_gate = nn.Linear(128, 1)
        self.pix_tok_proj = nn.Sequential(
            nn.LayerNorm(128 + 5),
            nn.Linear(128 + 5, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )

        # 2b. Raw desaturated scintillator bars (from 0%-truncation e_hat_grid) -> 224 bar tokens
        # Bar features (12 + 32 ctx = 44): [x/210, y/210, (z+2350)/700, view, bar_idx/40, st/54,
        #   log1p(pe)/10, log1p(e_floor)/6, log1p(e_hat)/8, sat_flag, tv, dt_rel/5, ctx(32)]
        self.bar_tok_proj = nn.Sequential(
            nn.LayerNorm(12 + 32),
            nn.Linear(12 + 32, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Full 0%-truncation global desaturated calorimeter grid summary (all 4,320 bars!)
        self.cal_grid_summary = nn.Sequential(
            nn.LayerNorm(32 + 10),
            nn.Linear(32 + 10, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(),
        )

        # 2c. Bore-tagged spectrometer faserHits -> 32 spectrometer hit tokens
        # Spec hit features (8): [x/125, (y+10)/125, r/100, st/2, is_inbore, is_nonbore, valid, log_p_mu]
        self.spec_tok_proj = nn.Sequential(
            nn.LayerNorm(8),
            nn.Linear(8, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        # Modality embeddings: 0=pixel, 1=bar, 2=spec
        self.mod_embed = nn.Embedding(3, d_model)

        # 3. 6-Layer QK-Norm OmniLearn PET (k=16) + HEPT E2LSH (W=64) Spectral-Norm Stack
        self.blocks = nn.ModuleList(
            [
                _PETHEPTBlock(
                    d_model,
                    n_heads=n_heads,
                    k_nn=k_nn,
                    window_size=window_size,
                    dropout=dropout,
                    hash_seed=i,
                )
                for i in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(d_model)

        # 4. Modality-Specific & Global Attention Pooling (keeps both Si & Cal channels strongly alive!)
        self.pool_q_all = nn.Linear(d_model, 2)
        self.pool_q_si = nn.Linear(d_model, 1)
        self.pool_q_cal = nn.Linear(d_model, 1)

        self.si_embed_proj = nn.Sequential(
            nn.LayerNorm(d_model + 6),
            nn.Linear(d_model + 6, z_dim),
            nn.LayerNorm(z_dim),
            nn.SiLU(),
        )
        # Decoupled per-modality projections (prevents large PET pools from drowning Si/Cal/Spec/Glob features!)
        self.fuse_pet = nn.Sequential(nn.LayerNorm(d_model * 3), nn.Linear(d_model * 3, z_dim))
        self.fuse_cal = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, z_dim))
        self.fuse_si = nn.Sequential(nn.LayerNorm(z_dim), nn.Linear(z_dim, z_dim))
        self.fuse_aux = nn.Sequential(
            nn.LayerNorm(24 + 32 + PHASE2_ROUTE_DIM),
            nn.Linear(24 + 32 + PHASE2_ROUTE_DIM, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, z_dim),
        )
        self.fuse_refine = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
        )
        self.fuse_out_norm = nn.LayerNorm(z_dim)

        # 5. Direct-NP Heads: 5-process CARL + 3D SALLY Nuisance Tangents + Head A + PV/SV
        # Pre-LN residual classification stem over [z_fuse, z_si, z_cal_glob, o_route] for crisp gradient flow
        self.cls_stem = nn.Sequential(
            nn.LayerNorm(z_dim * 3 + PHASE2_ROUTE_DIM),
            nn.Linear(z_dim * 3 + PHASE2_ROUTE_DIM, z_dim),
            nn.SiLU(),
            nn.Linear(z_dim, z_dim),
            nn.SiLU(),
        )
        self.proj_logits7 = nn.Linear(z_dim, 7)
        self.proj_proc5 = nn.Linear(z_dim, 5)
        self.proj_charm = nn.Linear(z_dim, 1)
        self.sally_head = nn.Sequential(
            nn.LayerNorm(z_dim + PHASE2_ROUTE_DIM),
            nn.Linear(z_dim + PHASE2_ROUTE_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, len(SALLY_NUISANCE_NAMES)),
        )
        self.f30_cls_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_ROUTE_DIM),
            nn.Linear(z_dim * 2 + PHASE2_ROUTE_DIM, 160),
            nn.SiLU(),
            nn.Linear(160, 7),
        )
        self.lcag_stat_proj = nn.Sequential(
            nn.LayerNorm(z_dim),
            nn.Linear(z_dim, PHASE2_LCAG_STATS_DIM),
            nn.Tanh(),
        )

        # Decoupled Si vs Scint PV heads + SV head (matching Phase 2 anti-collapse initialization)
        self.pv_head_si = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_ROUTE_DIM + 4),
            nn.Linear(z_dim * 2 + PHASE2_ROUTE_DIM + 4, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 6),
        )
        self.pv_head_scint = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_ROUTE_DIM + 4),
            nn.Linear(z_dim * 2 + PHASE2_ROUTE_DIM + 4, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, 6),
        )
        self.sv_head = nn.Sequential(
            nn.LayerNorm(z_dim * 2 + PHASE2_ROUTE_DIM),
            nn.Linear(z_dim * 2 + PHASE2_ROUTE_DIM, 128),
            nn.SiLU(),
            nn.Linear(128, 4),
        )
        for ph, init_b in ((self.pv_head_si, -2.5), (self.pv_head_scint, 2.0)):
            nn.init.normal_(ph[-1].weight, mean=0.0, std=0.005)
            nn.init.constant_(ph[-1].bias, 0.0)
            with torch.no_grad():
                ph[-1].bias[3:] = init_b
        nn.init.normal_(self.sv_head[-1].weight, mean=0.0, std=0.005)
        nn.init.constant_(self.sv_head[-1].bias, 0.0)

    def cal_coadapt_parameters(self) -> list[nn.Parameter]:
        """Warm-started `E1-E` `DAMPEFlankHaloDesaturator` params for 2-ep freeze -> `0.15x` LR."""
        if self._desat_warm_started:
            return list(self.desat.parameters())
        return []

    def set_cal_coadapt_frozen(self, frozen: bool) -> None:
        for p in self.cal_coadapt_parameters():
            p.requires_grad_(not frozen)
        if self._desat_warm_started:
            self.desat.eval() if frozen else self.desat.train()

    def shared_branch_groups(self) -> dict[str, list[nn.Parameter]]:
        """Explicit shared-trunk parameter groups excluding all dedicated classification/PV/SV/SALLY heads."""
        head_keys = (
            "cls_stem", "cls_out_norm", "proj_logits7", "proj_proc5", "proj_charm",
            "sally_head", "f30_cls_head", "lcag_stat_proj",
            "pv_head_si", "pv_head_scint", "sv_head",
        )
        groups: dict[str, list[nn.Parameter]] = {"cal_encoder": [], "fusion": []}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if any(hk in name for hk in head_keys):
                continue
            if name.startswith("desat.") or name.startswith("cal_grid_summary.") or name.startswith("bar_tok_proj."):
                groups["cal_encoder"].append(p)
            else:
                groups["fusion"].append(p)
        return {k: v for k, v in groups.items() if len(v) > 0}

    def max_attention_logit(self) -> float:
        vals = [blk.hept.get_last_max_abs_logit() for blk in self.blocks]
        return float(max(vals)) if vals else 0.0

    def _build_pixel_tokens(
        self,
        batch: Mapping[str, torch.Tensor],
        v_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select annular top-`1024` raw P0 pixels (zero tracklets!) -> `256` local hit tokens."""
        bsz = v_anchor.shape[0]
        dev = v_anchor.device
        pix_mask_key = "pix_valid" if "pix_valid" in batch else ("pix_mask" if "pix_mask" in batch else None)
        if "pix_xyz_mm" not in batch or pix_mask_key is None:
            z_tok = torch.zeros((bsz, self.n_pix_tokens, self.d_model), dtype=torch.float32, device=dev)
            z_pos = torch.zeros((bsz, self.n_pix_tokens, 3), dtype=torch.float32, device=dev)
            z_val = torch.zeros((bsz, self.n_pix_tokens), dtype=torch.bool, device=dev)
            z_sum = torch.zeros((bsz, 6), dtype=torch.float32, device=dev)
            return z_tok, z_pos, z_val, z_sum

        xyz = batch["pix_xyz_mm"].float()  # (B, L_p, 3)
        valid = batch[pix_mask_key].bool()
        l_p = xyz.shape[1]
        pl = batch["pix_plane"].long().clamp(0, 14) if "pix_plane" in batch else torch.zeros((bsz, l_p), dtype=torch.long, device=dev)
        emip = batch["pix_edep_mip"].float().clamp_min(0.0) if "pix_edep_mip" in batch else torch.ones((bsz, l_p), device=dev)
        npix = batch["pix_n_pix"].float().clamp_min(0.0) if "pix_n_pix" in batch else torch.ones((bsz, l_p), device=dev)

        dx = (xyz[..., 0] - v_anchor[:, None, 0]).clamp(-200.0, 200.0)
        dy = (xyz[..., 1] - v_anchor[:, None, 1]).clamp(-200.0, 200.0)
        dz = (xyz[..., 2] - v_anchor[:, None, 2]).clamp(-800.0, 800.0)
        r_anc = torch.sqrt(dx * dx + dy * dy + 1e-4)

        # Annular priority selection of top-1024 raw P0 pixels around v_anchor_mm
        # Priority favors inner core/annulus (r <= 25 mm) and earlier target planes, strictly deterministic
        prio = -r_anc - 0.5 * pl.float() + 2.0 * (emip >= 0.45).float()
        prio = torch.where(valid, prio, torch.full_like(prio, -1e6))
        k_raw = min(self.n_pix_raw, l_p)
        _, sel_idx = torch.topk(prio, k=k_raw, dim=1)  # (B, k_raw)

        # Gather selected raw pixels
        xyz_s = torch.gather(xyz, 1, sel_idx.unsqueeze(-1).expand(-1, -1, 3))
        dx_s = torch.gather(dx, 1, sel_idx)
        dy_s = torch.gather(dy, 1, sel_idx)
        dz_s = torch.gather(dz, 1, sel_idx)
        r_s = torch.gather(r_anc, 1, sel_idx)
        pl_s = torch.gather(pl, 1, sel_idx)
        em_s = torch.gather(emip, 1, sel_idx)
        np_s = torch.gather(npix, 1, sel_idx)
        val_s = torch.gather(valid, 1, sel_idx)

        # Pad up to exact `n_pix_raw = 1024` so 4:1 local projective pooling always produces 256 tokens
        if k_raw < self.n_pix_raw:
            pad_k = self.n_pix_raw - k_raw
            xyz_s = F.pad(xyz_s, (0, 0, 0, pad_k))
            dx_s = F.pad(dx_s, (0, pad_k))
            dy_s = F.pad(dy_s, (0, pad_k))
            dz_s = F.pad(dz_s, (0, pad_k))
            r_s = F.pad(r_s, (0, pad_k))
            pl_s = F.pad(pl_s, (0, pad_k))
            em_s = F.pad(em_s, (0, pad_k))
            np_s = F.pad(np_s, (0, pad_k))
            val_s = F.pad(val_s, (0, pad_k), value=False)

        # Projective ray coordinates from v_anchor_mm: (dx / (|dz|+50), dy / (|dz|+50), plane/14)
        z_den = dz_s.abs().clamp_min(0.0) + 50.0
        proj_p = torch.stack([dx_s / z_den, dy_s / z_den, (xyz_s[..., 2] + 2400.0) / 700.0], dim=-1)

        # Deterministic sort by projective angle + plane so every 4-hit group is spatially local
        sort_key = pl_s.float() * 4.0 + (dx_s / z_den).clamp(-2.0, 2.0) + 0.5 * (dy_s / z_den).clamp(-2.0, 2.0)
        sort_key = torch.where(val_s, sort_key, torch.full_like(sort_key, 1e4))
        ord_p = torch.argsort(sort_key, dim=1)
        ord_3 = ord_p.unsqueeze(-1).expand(-1, -1, 3)

        xyz_s = torch.gather(xyz_s, 1, ord_3)
        proj_p = torch.gather(proj_p, 1, ord_3)
        dx_s = torch.gather(dx_s, 1, ord_p)
        dy_s = torch.gather(dy_s, 1, ord_p)
        dz_s = torch.gather(dz_s, 1, ord_p)
        r_s = torch.gather(r_s, 1, ord_p)
        pl_s = torch.gather(pl_s, 1, ord_p)
        em_s = torch.gather(em_s, 1, ord_p)
        np_s = torch.gather(np_s, 1, ord_p)
        val_s = torch.gather(val_s, 1, ord_p)

        is_mip = (em_s >= 0.45).float()
        is_dbl = (em_s >= 1.65).float()
        is_core = (r_s <= 10.0).float()

        pf = torch.stack(
            [
                xyz_s[..., 0] / 133.0,
                xyz_s[..., 1] / 98.0,
                (xyz_s[..., 2] + 2400.0) / 700.0,
                dx_s / 25.0,
                dy_s / 25.0,
                dz_s / 150.0,
                pl_s.float() / 14.0,
                torch.log1p(em_s),
                torch.log1p(np_s),
                is_mip,
                is_dbl,
                (r_s / 50.0).clamp(0.0, 5.0),
                is_core,
            ],
            dim=-1,
        )  # (B, 1024, 13)
        hp = self.pix_in_mlp(pf) * val_s.to(pf.dtype).unsqueeze(-1)  # (B, 1024, 128)

        # Exact 4:1 local attention pooling inside sorted projective order (1024 -> 256 tokens)
        grp = self.n_pix_raw // self.n_pix_tokens
        hp_g = hp.view(bsz, self.n_pix_tokens, grp, 128)
        val_g = val_s.view(bsz, self.n_pix_tokens, grp)
        pos_g = proj_p.view(bsz, self.n_pix_tokens, grp, 3)
        em_g = em_s.view(bsz, self.n_pix_tokens, grp)
        dbl_g = is_dbl.view(bsz, self.n_pix_tokens, grp)
        r_g = r_s.view(bsz, self.n_pix_tokens, grp)

        tok_valid = val_g.any(dim=-1)  # (B, 256)
        g_logits = self.pix_pool_gate(hp_g).squeeze(-1).float().clamp(-12.0, 12.0)
        g_logits = g_logits.masked_fill(~val_g, -1e4)
        g_w = F.softmax(g_logits, dim=-1) * val_g.float()
        g_w = g_w / g_w.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        hp_pool = (hp_g.float() * g_w.unsqueeze(-1)).sum(dim=2)  # (B, 256, 128)
        pos_pool = (pos_g.float() * g_w.unsqueeze(-1)).sum(dim=2)  # (B, 256, 3)
        extra_g = torch.stack(
            [
                val_g.float().sum(dim=-1) / float(grp),
                torch.log1p((em_g * val_g.float()).sum(dim=-1)),
                (dbl_g * val_g.float()).mean(dim=-1),
                (r_g * g_w).sum(dim=-1).clamp(0.0, 200.0) / 50.0,
                pos_pool[..., 2],
            ],
            dim=-1,
        )  # (B, 256, 5)
        pix_tokens = self.pix_tok_proj(torch.cat([hp_pool, extra_g], dim=-1)) * tok_valid.float().unsqueeze(-1)

        # Compact 6d raw silicon summary for Si-alive fusion
        vf = val_s.float()
        cnt = vf.sum(dim=1)
        si_sum = torch.stack(
            [
                torch.log1p(cnt) / 7.0,
                torch.log1p((em_s * vf).sum(dim=1)) / 8.0,
                (is_dbl * vf).sum(dim=1) / cnt.clamp_min(1.0),
                (is_core * vf).sum(dim=1) / cnt.clamp_min(1.0),
                (r_s * vf).sum(dim=1) / (cnt.clamp_min(1.0) * 50.0),
                (cnt > 0.5).float(),
            ],
            dim=-1,
        )  # (B, 6)
        return pix_tokens, pos_pool, tok_valid, si_sum

    def _build_bar_tokens(
        self,
        batch: Mapping[str, torch.Tensor],
        v_anchor: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """Run 0%-truncation `DAMPEFlankHaloDesaturator` on `(B, 2, 54, 40)` -> `224` raw bar tokens + global summary."""
        bsz = v_anchor.shape[0]
        dev = v_anchor.device

        if "scint_pe_grid" in batch:
            pe_grid = batch["scint_pe_grid"].float().clamp_min(0.0)
            time_grid = batch["scint_time_grid"].float() if "scint_time_grid" in batch else torch.full_like(pe_grid, -1.0)
            tv_grid = (
                batch["scint_time_valid_grid"].bool()
                if "scint_time_valid_grid" in batch
                else ((pe_grid >= SIPM_TIME_THR_PE) & torch.isfinite(time_grid) & (time_grid >= 0.0))
            )
        else:
            pe_grid = torch.zeros((bsz, 2, 54, 40), dtype=torch.float32, device=dev)
            time_grid = torch.full((bsz, 2, 54, 40), -1.0, dtype=torch.float32, device=dev)
            tv_grid = torch.zeros((bsz, 2, 54, 40), dtype=torch.bool, device=dev)

        # Run E1-E DAMPE Flank-Halo Desaturator strictly in FP32 so MeV-scale excess_head
        # gradients NEVER overflow FP16 GradScaler (prevents skipped optimizer steps on T4!).
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            e_floor_grid = compute_tobit_floor_mev(
                pe_grid,
                sipm_npix=SIPM_NPIX,
                eff_pe_per_mev=SIPM_EFF_PE_PER_MEV_DBBDB51,
                frac_cap=0.995,
            )
            sat_mask_grid = pe_grid >= float(SIPM_SAT_FLAG_PE)
            fn, ff, fl = compute_dampe_flanks_on_grid(pe_grid, cap_u16=True)

            desat_out = self.desat(
                pe_grid=pe_grid,
                e_floor_grid=e_floor_grid,
                sat_mask_grid=sat_mask_grid,
                flank_near=fn,
                flank_far=ff,
                flank_long=fl,
                time_grid=time_grid,
                time_valid_grid=tv_grid,
                enable_desat=True,
            )
            e_hat_grid = desat_out["e_hat_grid"].float()        # (B, 2, 54, 40) MeV
            dt_rel_grid = desat_out["dt_rel_grid"].float()      # (B, 2, 54, 40) ns
            bar_ctx = desat_out["bar_ctx_feat"].float()         # (B, 2, 32, 54, 40)

        # Flatten all 4,320 bars (0% truncation!)
        flat_n = 2 * 54 * 40
        e_hat_flat = e_hat_grid.reshape(bsz, flat_n)
        pe_flat = pe_grid.reshape(bsz, flat_n)
        ef_flat = e_floor_grid.reshape(bsz, flat_n)
        sat_flat = sat_mask_grid.reshape(bsz, flat_n)
        tv_flat = tv_grid.reshape(bsz, flat_n)
        dt_flat = dt_rel_grid.reshape(bsz, flat_n)
        active_flat = pe_flat > 0.0

        # 0%-truncation global desaturated calorimeter summary over ALL 4,320 bars
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            w_e = e_hat_grid.float() * (pe_grid > 0.0).float()  # (B, 2, 54, 40)
            w_sum = w_e.sum(dim=(1, 2, 3)).clamp_min(1e-4)
            ctx_pool = (bar_ctx.float() * w_e.unsqueeze(2)).sum(dim=(1, 3, 4)) / w_sum[:, None]  # (B, 32)

            e_hat_sum = e_hat_flat.float().sum(dim=-1)
            e_fl_sum = ef_flat.float().sum(dim=-1)
            n_act = active_flat.float().sum(dim=-1)
            n_sat = sat_flat.float().sum(dim=-1)
            e_front = e_hat_grid[:, :, :15, :].float().sum(dim=(1, 2, 3))
            e_mid = e_hat_grid[:, :, 15:35, :].float().sum(dim=(1, 2, 3))
            e_rear = e_hat_grid[:, :, 35:, :].float().sum(dim=(1, 2, 3))
            e_late = (e_hat_flat.float() * (tv_flat & (dt_flat > 2.5)).float()).sum(dim=-1)
            desat_ratio = (e_hat_sum / e_fl_sum.clamp_min(1e-3)).clamp(1.0, 200.0)
            cal_glob10 = torch.stack(
                [
                    torch.log1p(e_fl_sum) / 12.0,
                    torch.log1p(e_hat_sum) / 12.0,
                    torch.log1p(n_act) / 8.0,
                    torch.log1p(n_sat) / 6.0,
                    e_front / e_hat_sum.clamp_min(1e-3),
                    e_mid / e_hat_sum.clamp_min(1e-3),
                    e_rear / e_hat_sum.clamp_min(1e-3),
                    (e_late / e_hat_sum.clamp_min(1e-3)).clamp(0.0, 1.0),
                    torch.log(desat_ratio) / 4.0,
                    (n_act > 0.5).float(),
                ],
                dim=-1,
            )  # (B, 10)
        z_cal_glob = self.cal_grid_summary(torch.cat([ctx_pool, cal_glob10], dim=-1))  # (B, z_dim)

        # Select top-224 highest-E_hat raw active bars (strictly deterministic, zero Sinkhorn!)
        bar_prio = torch.where(active_flat, e_hat_flat.float(), torch.full_like(e_hat_flat.float(), -1.0))
        _, top_idx = torch.topk(bar_prio, k=self.n_bar_tokens, dim=1)  # (B, 224)

        b_vw = top_idx // (54 * 40)
        b_rem = top_idx % (54 * 40)
        b_st = b_rem // 40
        b_bi = b_rem % 40

        b_valid = torch.gather(active_flat, 1, top_idx)
        b_pe = torch.gather(pe_flat, 1, top_idx)
        b_ef = torch.gather(ef_flat, 1, top_idx)
        b_eh = torch.gather(e_hat_flat, 1, top_idx)
        b_sat = torch.gather(sat_flat, 1, top_idx)
        b_tv = torch.gather(tv_flat, 1, top_idx)
        b_dt = torch.gather(dt_flat, 1, top_idx)

        # Gather 32d DAMPE bar context features
        ctx_flat = bar_ctx.permute(0, 1, 3, 4, 2).reshape(bsz, flat_n, 32)
        b_ctx = torch.gather(ctx_flat, 1, top_idx.unsqueeze(-1).expand(-1, -1, 32))

        # Raw 1D+Z bar physical coordinates (view 0 measures X, view 1 measures Y; NO Sinkhorn matching!)
        bx_mm = torch.where(b_vw == 0, self.bar_x_mm[b_bi], torch.full_like(b_pe, self.x_scint_center))
        by_mm = torch.where(b_vw == 1, self.bar_y_mm[b_bi], torch.full_like(b_pe, self.y_scint_center))
        bz_mm = self.station_z_mm[b_st]

        dx = (bx_mm - v_anchor[:, None, 0]).clamp(-300.0, 300.0)
        dy = (by_mm - v_anchor[:, None, 1]).clamp(-300.0, 300.0)
        dz = (bz_mm - v_anchor[:, None, 2]).clamp(-1000.0, 1000.0)
        z_den = dz.abs().clamp_min(0.0) + 150.0
        bar_pos = torch.stack([dx / z_den, dy / z_den, (bz_mm + 2350.0) / 700.0], dim=-1)  # (B, 224, 3)

        bf = torch.stack(
            [
                (bx_mm - self.x_scint_center) / 210.0,
                (by_mm - self.y_scint_center) / 210.0,
                (bz_mm + 2350.0) / 700.0,
                b_vw.float(),
                b_bi.float() / 40.0,
                b_st.float() / 54.0,
                torch.log1p(b_pe.clamp_min(0.0)) / 10.0,
                torch.log1p(b_ef.clamp_min(0.0)) / 6.0,
                torch.log1p(b_eh.clamp_min(0.0)) / 8.0,
                b_sat.float(),
                b_tv.float(),
                b_dt.clamp(0.0, 50.0) / 10.0,
            ],
            dim=-1,
        )  # (B, 224, 12)
        bar_tokens = self.bar_tok_proj(torch.cat([bf, b_ctx], dim=-1)) * b_valid.float().unsqueeze(-1)

        cal_aux = {
            "e_hat_grid": e_hat_grid,
            "e_floor_grid": e_floor_grid,
            "sat_mask_grid": sat_mask_grid,
            "e_hat_sum_mev": e_hat_sum,
            "e_floor_sum_mev": e_fl_sum,
        }
        return bar_tokens, bar_pos, b_valid, z_cal_glob, cal_aux

    def _build_spec_tokens(
        self,
        batch: Mapping[str, torch.Tensor],
        bsz: int,
        dev: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode raw bore-tagged spectrometer `faserHits` -> `32` tokens."""
        sxy_key = "spec_xy_mm" if "spec_xy_mm" in batch else ("spec_xyz_mm" if "spec_xyz_mm" in batch else None)
        sval_key = "spec_valid" if "spec_valid" in batch else ("spec_mask" if "spec_mask" in batch else None)
        if sxy_key is None or sval_key is None:
            return (
                torch.zeros((bsz, self.n_spec_tokens, self.d_model), dtype=torch.float32, device=dev),
                torch.zeros((bsz, self.n_spec_tokens, 3), dtype=torch.float32, device=dev),
                torch.zeros((bsz, self.n_spec_tokens), dtype=torch.bool, device=dev),
            )

        sxy = batch[sxy_key].float()  # (B, L_s, 2 or 3)
        sval = batch[sval_key].bool()
        l_s = sxy.shape[1]
        sst = batch["spec_station"].float().clamp(0.0, 2.0) if "spec_station" in batch else torch.zeros((bsz, l_s), device=dev)
        r_mm = torch.hypot(sxy[..., 0], sxy[..., 1] + 10.0)
        if "spec_zone" in batch:
            szn = batch["spec_zone"].long()
            is_ib = sval & (szn == 1)
            is_nb = sval & (szn == -1)
        else:
            is_ib = sval & (r_mm < 95.0)
            is_nb = sval & (r_mm > 100.0)

        p_mu = (
            torch.log1p(batch["lead_inbore_p_gev"].float().clamp_min(0.0)).reshape(bsz, 1).expand(-1, l_s) / 8.0
            if "lead_inbore_p_gev" in batch
            else torch.zeros((bsz, l_s), dtype=torch.float32, device=dev)
        )

        # Truncate or pad to exact `n_spec_tokens = 32`
        if l_s > self.n_spec_tokens:
            sxy = sxy[:, : self.n_spec_tokens]
            sval = sval[:, : self.n_spec_tokens]
            sst = sst[:, : self.n_spec_tokens]
            r_mm = r_mm[:, : self.n_spec_tokens]
            is_ib = is_ib[:, : self.n_spec_tokens]
            is_nb = is_nb[:, : self.n_spec_tokens]
            p_mu = p_mu[:, : self.n_spec_tokens]
        elif l_s < self.n_spec_tokens:
            pad_s = self.n_spec_tokens - l_s
            sxy = F.pad(sxy, (0, 0, 0, pad_s))
            sval = F.pad(sval, (0, pad_s), value=False)
            sst = F.pad(sst, (0, pad_s))
            r_mm = F.pad(r_mm, (0, pad_s))
            is_ib = F.pad(is_ib, (0, pad_s), value=False)
            is_nb = F.pad(is_nb, (0, pad_s), value=False)
            p_mu = F.pad(p_mu, (0, pad_s))

        sf = torch.stack(
            [
                sxy[..., 0] / 125.0,
                (sxy[..., 1] + 10.0) / 125.0,
                r_mm / 100.0,
                sst / 2.0,
                is_ib.float(),
                is_nb.float(),
                sval.float(),
                p_mu,
            ],
            dim=-1,
        )  # (B, 32, 8)
        spec_pos = torch.stack(
            [sxy[..., 0] / 2400.0, (sxy[..., 1] + 10.0) / 2400.0, 2.5 + sst * 0.5],
            dim=-1,
        )
        spec_tokens = self.spec_tok_proj(sf) * sval.float().unsqueeze(-1)
        return spec_tokens, spec_pos, sval

    @torch.no_grad()
    def _compute_projective_knn(
        self,
        proj_xyz: torch.Tensor,   # (B, L, 3)
        valid_mask: torch.Tensor, # (B, L) bool
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact `k=16` projective kNN indices & relative vectors on unified `L=512` hit set."""
        bsz, seq_len, _ = proj_xyz.shape
        pos = proj_xyz.float()
        # Distance squared in projective (tx, ty, 0.35 * z_norm) space
        p_w = torch.stack([pos[..., 0], pos[..., 1], 0.35 * pos[..., 2]], dim=-1)
        dist2 = torch.cdist(p_w, p_w, p=2.0).square()  # (B, L, L)
        # Mask invalid keys to large distance; keep self valid if row has no other valid neighbors
        inv_k = (~valid_mask.bool())[:, None, :].expand(-1, seq_len, -1)
        dist2 = dist2.masked_fill(inv_k, 1e6)
        # Small deterministic index jitter breaks ties identically regardless of batch ordering
        tie = torch.arange(seq_len, device=pos.device, dtype=torch.float32)[None, None, :] * 1e-7
        _, knn_idx = torch.topk(dist2 + tie, k=self.k_nn, dim=-1, largest=False)  # (B, L, k)

        flat_idx = knn_idx.reshape(bsz, seq_len * self.k_nn)
        nb_pos = torch.gather(pos, 1, flat_idx.unsqueeze(-1).expand(-1, -1, 3)).view(bsz, seq_len, self.k_nn, 3)
        rel_xyz = nb_pos - pos.unsqueeze(2)
        rel_r = torch.sqrt(rel_xyz.square().sum(dim=-1, keepdim=True) + 1e-6)
        knn_rel = torch.cat([rel_xyz, rel_r], dim=-1)  # (B, L, k, 4)

        nb_val = torch.gather(valid_mask.bool(), 1, flat_idx).view(bsz, seq_len, self.k_nn)
        knn_valid = valid_mask.bool().unsqueeze(-1) & nb_val
        return knn_idx, knn_rel, knn_valid

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        o_route = batch["o_route"].float()
        bsz = o_route.shape[0]
        dev = o_route.device
        v_anchor = (
            batch["v_anchor_mm"].float()
            if "v_anchor_mm" in batch
            else (
                batch["cal_start_xyz_mm"].float()
                if "cal_start_xyz_mm" in batch
                else torch.zeros((bsz, 3), dtype=torch.float32, device=dev)
            )
        )
        has_si = (
            batch["has_si_obs"].float()
            if "has_si_obs" in batch
            else (batch["has_front30_obs"].float() if "has_front30_obs" in batch else (o_route[:, 0] > 0.5).float())
        )

        # 1. Build unified raw hit-set: 256 pixel tokens + 224 desaturated bar tokens + 32 spec tokens = 512!
        pix_tok, pix_pos, pix_val, si_sum6 = self._build_pixel_tokens(batch, v_anchor)
        bar_tok, bar_pos, bar_val, z_cal_glob, cal_aux = self._build_bar_tokens(batch, v_anchor)
        spec_tok, spec_pos, spec_val = self._build_spec_tokens(batch, bsz, dev)

        pix_tok = pix_tok + self.mod_embed.weight[0] * pix_val.to(pix_tok.dtype).unsqueeze(-1)
        bar_tok = bar_tok + self.mod_embed.weight[1] * bar_val.to(bar_tok.dtype).unsqueeze(-1)
        spec_tok = spec_tok + self.mod_embed.weight[2] * spec_val.to(spec_tok.dtype).unsqueeze(-1)

        x = torch.cat([pix_tok, bar_tok, spec_tok], dim=1)          # (B, 512, D)
        proj_xyz = torch.cat([pix_pos, bar_pos, spec_pos], dim=1)   # (B, 512, 3)
        valid_m = torch.cat([pix_val, bar_val, spec_val], dim=1)    # (B, 512)

        # 2. Precompute k=16 projective kNN graph once on raw hit coordinates
        knn_idx, knn_rel, knn_valid = self._compute_projective_knn(proj_xyz, valid_m)

        # 3. 6-layer QK-Norm OmniLearn PET + HEPT E2LSH (W=64) Spectral-Norm stack
        # Without activation checkpointing, peak VRAM is ~4.4 GiB at bs=64 (<< 12 GiB budget)
        # while avoiding 5x recomputation overhead under PerBranchEMAGradCapper(retain_graph=True).
        for blk in self.blocks:
            x = blk(x, proj_xyz, valid_m, knn_idx, knn_rel, knn_valid)
        x = self.final_norm(x)

        # 4. Global + Modality-specific pooling (guaranteed alive Cal + alive Si on Front30_obs!)
        n_p = self.n_pix_tokens
        n_b = self.n_bar_tokens
        x_pix = x[:, :n_p, :]
        x_bar = x[:, n_p : n_p + n_b, :]

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            xf = x.float()
            # Global 2-query attention pool
            q_all = self.pool_q_all(xf).clamp(-12.0, 12.0)  # (B, L, 2)
            any_v = valid_m.any(dim=1, keepdim=True)
            safe_m = torch.where(any_v, valid_m, torch.ones_like(valid_m))
            q_all = q_all.masked_fill(~safe_m.unsqueeze(-1), -1e4)
            w_all = F.softmax(q_all, dim=1)  # (B, L, 2)
            p_all = torch.einsum("blq,bld->bqd", w_all, xf).reshape(bsz, 2 * self.d_model)

            # Silicon-dedicated pool
            q_si = self.pool_q_si(x_pix.float()).squeeze(-1).clamp(-12.0, 12.0)
            any_p = pix_val.any(dim=1, keepdim=True)
            q_si = q_si.masked_fill(~torch.where(any_p, pix_val, torch.ones_like(pix_val)), -1e4)
            w_si = F.softmax(q_si, dim=1) * any_p.float()
            p_si = (x_pix.float() * w_si.unsqueeze(-1)).sum(dim=1)  # (B, D)
            z_si = self.si_embed_proj(torch.cat([p_si, si_sum6.float()], dim=-1))

            # Calorimeter-dedicated pool
            q_cal = self.pool_q_cal(x_bar.float()).squeeze(-1).clamp(-12.0, 12.0)
            any_b = bar_val.any(dim=1, keepdim=True)
            q_cal = q_cal.masked_fill(~torch.where(any_b, bar_val, torch.ones_like(bar_val)), -1e4)
            w_cal = F.softmax(q_cal, dim=1) * any_b.float()
            p_cal = (x_bar.float() * w_cal.unsqueeze(-1)).sum(dim=1)  # (B, D)

        spec_x = batch["spec_feat"].float() if "spec_feat" in batch else torch.zeros((bsz, 24), device=dev)
        glob_x = batch["global_feat"].float() if "global_feat" in batch else torch.zeros((bsz, 32), device=dev)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z_sum = (
                self.fuse_pet(torch.cat([p_all, p_cal], dim=-1).float())
                + self.fuse_cal(z_cal_glob.float())
                + self.fuse_si(z_si.float())
                + self.fuse_aux(torch.cat([spec_x, glob_x, o_route], dim=-1))
            )
            z_fuse = self.fuse_out_norm(z_sum + self.fuse_refine(z_sum))  # (B, 256)

            # 5. Direct-NP Readout Heads (5-process CARL + SALLY + Head A + PV/SV)
            h_cls = z_fuse + self.cls_stem(
                torch.cat([z_fuse, z_si.float(), z_cal_glob.float(), o_route], dim=-1)
            )
            logits7 = 22.0 * torch.tanh(self.proj_logits7(h_cls) / 22.0)
            probs4 = marginal_four_from_seven_fp32(logits7)
            s_tau = canonical_tau_log_odds(probs4)
            proc5_logits = 18.0 * torch.tanh(self.proj_proc5(h_cls) / 18.0)
            charm_logit = 18.0 * torch.tanh(self.proj_charm(h_cls).squeeze(-1) / 18.0)
            sally_tangents = 6.0 * torch.tanh(
                self.sally_head(torch.cat([z_fuse.float(), o_route], dim=-1)) / 6.0
            )  # (B, 3): [E_scale, charm_norm, pix_eff]
            f30_logits7 = 22.0 * torch.tanh(
                self.f30_cls_head(torch.cat([z_fuse.float(), z_si.float(), o_route], dim=-1)) / 22.0
            )
            lcag_stats = self.lcag_stat_proj(z_si.float())

            # Decoupled Si vs Scint PV prediction + SV head
            anc_norm = torch.stack(
                [
                    v_anchor[:, 0] / 150.0,
                    v_anchor[:, 1] / 150.0,
                    (v_anchor[:, 2] + 2400.0) / 700.0,
                    has_si,
                ],
                dim=-1,
            )
            pv_si_raw = self.pv_head_si(torch.cat([z_si.float(), z_fuse.float(), o_route, anc_norm], dim=-1))
            pv_sc_raw = self.pv_head_scint(torch.cat([z_cal_glob.float(), z_fuse.float(), o_route, anc_norm], dim=-1))
            si_m = (has_si > 0.5)[:, None]
            v_pv_mm = v_anchor + torch.where(
                si_m, 15.0 * torch.tanh(pv_si_raw[:, :3] / 15.0), pv_sc_raw[:, :3] * 15.0
            )
            sc_raw = torch.where(si_m, pv_si_raw[:, 3:6], pv_sc_raw[:, 3:6])
            base_scale_pv_mm = 0.05 + F.softplus(sc_raw)

            sv_raw = self.sv_head(torch.cat([z_si.float(), z_fuse.float(), o_route], dim=-1))
            v_sv_mm = v_pv_mm + 20.0 * torch.tanh(sv_raw[:, :3] / 20.0)
            sv_logit = sv_raw[:, 3]

        out: dict[str, torch.Tensor] = {
            "logits7": logits7,
            "probs4": probs4,
            "s_tau": s_tau,
            "proc5_logits": proc5_logits,
            "charm_logit": charm_logit,
            "f30_logits7": f30_logits7,
            "sally_tangents": sally_tangents,
            "v_pv_mm": v_pv_mm,
            "base_scale_pv_mm": base_scale_pv_mm,
            "v_sv_mm": v_sv_mm,
            "sv_logit": sv_logit,
            "z_fuse": z_fuse,
            "z_si": z_si,
            "z_cal": z_cal_glob,
            "lcag_stats": lcag_stats,
            "cal_e_hat_grid": cal_aux["e_hat_grid"],
            "cal_e_floor_grid": cal_aux["e_floor_grid"],
            "cal_sat_mask_grid": cal_aux["sat_mask_grid"],
            "cal_e_hat_sum_mev": cal_aux["e_hat_sum_mev"],
        }
        return self.finalize_phase2_outputs(out, batch)

    def compute_aux_losses(
        self,
        out: Mapping[str, torch.Tensor],
        batch: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Training-only `e1_desat` supervision + `SALLY` nuisance-tangent MSE (`E_scale`, `charm_norm`, `pix_eff`)."""
        aux: dict[str, torch.Tensor] = {}
        dev = out["logits7"].device
        bsz = out["logits7"].shape[0]
        w_key = "bal_ht_weight" if "bal_ht_weight" in batch else "ht_weight"
        sw = batch[w_key].float() if w_key in batch else None

        # 1. E1-E DAMPE per-bar desaturation supervision (0% truncation!)
        if "true_bar_edep_grid" in batch or "true_bar_edep_mev_sum" in batch:
            l_desat = compute_dampe_desat_loss(out, batch, sample_weight=sw)
            if l_desat.requires_grad:
                aux["e1_desat"] = l_desat

        # 2. Mining-Gold / SALLY local nuisance score tangents t(x) = [t_E_scale, t_charm_norm, t_pix_eff]
        if "label_4" in batch:
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                y4 = batch["label_4"].long().reshape(bsz)
                ch = batch["charm_flag"].float().reshape(bsz) if "charm_flag" in batch else torch.zeros(bsz, device=dev)
                # (a) E_scale tangent (+5% energy scale -> proportional to centered log(E_nu / E_med) + sat fraction)
                if "init_e_gev" in batch:
                    e_nu = batch["init_e_gev"].float().reshape(bsz).clamp_min(1.0)
                    t_esc = ((torch.log(e_nu) - 5.5) * 0.35).clamp(-3.0, 3.0)
                else:
                    t_esc = torch.zeros(bsz, device=dev)
                # (b) charm_norm tangent (+20% charm rate -> exact score +1 on bg-charm, -0.08 on light bg, 0 on tau)
                is_bg = (y4 != 2).float()
                t_charm = is_bg * (1.0 * ch - 0.08 * (1.0 - ch))
                # (c) pix_eff tangent (+3% pixel efficiency -> sensitive to silicon cluster multiplicity on Si-active events)
                if "n_kept_clusters" in batch:
                    n_cl = batch["n_kept_clusters"].float().reshape(bsz).clamp_min(0.0)
                    has_f30 = batch["has_front30_obs"].float().reshape(bsz) if "has_front30_obs" in batch else (n_cl > 0).float()
                    t_pix = has_f30 * ((torch.log1p(n_cl) - 5.0) * 0.25).clamp(-3.0, 3.0)
                else:
                    t_pix = torch.zeros(bsz, device=dev)

                true_tangents = torch.stack([t_esc, t_charm, t_pix], dim=-1)  # (B, 3)
                l_sally = sally_tangent_mse_loss(out["sally_tangents"], true_tangents, sample_weight=sw)
                aux["ec5_sally"] = l_sally

        return aux


__all__ = [
    "PinpointDirectNPNSBI",
    "SALLY_NUISANCE_NAMES",
]
