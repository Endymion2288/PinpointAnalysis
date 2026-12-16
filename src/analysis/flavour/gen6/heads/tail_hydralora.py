"""Stage V Engine III: Zero-Drift Spectral-Tail-HydraLoRA Wrapper (`SpectralTailHydraLoRAWrapper`).

Mathematical guarantees:
1. Main-task zero drift (0.0000): All Stage-1 weights `W0` are strictly frozen (`requires_grad=False`,
   `eval()` mode, executed inside `torch.no_grad()`), so `logits7`, `probs4`, `s_tau`, `proc5_logits`,
   `charm_logit`, `v_pv_mm`, `scale_pv_mm`, `v_sv_mm` remain bit-identical after arbitrary Phase-2 updates.
2. Spectral-norm bounded HydraLoRA (`r=16, ||Delta W||_2 <= kappa`): Exact singular-value capping on
   the tiny rank-r factors (`A: (r, d_in)` and 4 regime-routed zero-initialized `B_m: (d_out, r)`)
   guarantees `sigma_max(Delta W(g)) <= kappa` strictly for every regime routing simplex vector g.
3. Zero-init identity start: `B_m = 0` and tail delta head zero-init guarantee `s_np == s_tau` at step 0.
4. One-time pre-Phase-2 frozen trunk caching: `precompute_frozen_trunk_cache()` +
   `forward_from_cached_trunk()` avoid re-executing the frozen lower 80% encoders during Phase-2 training.

Zero BatchNorm, zero `.item()`/`.any()` host syncs, strictly single-event i.i.d.
"""

from __future__ import annotations

import math
import time
from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.fusion.mcs_hgpf_uot import RMSNorm

# Active detector nuisance indices in DifferentiablePinpointDigitizer:
# [0: birks, 1: eh, 2: escale, 4: dark, 5: sct] (skips no-op idx 3 nu_tts under eval_canonical=True!)
ACTIVE_DET_NUIS_INDICES: tuple[int, ...] = (0, 1, 2, 4, 5)
PHYS_AUX_DIM: int = 32
Z_KIN_DIM: int = 128


def build_active_det_nuis_shifts(device: torch.device | str | None = None) -> torch.Tensor:
    """Return `(5, 6)` unit shift matrix for the 5 active detector nuisances `[birks, eh, escale, dark, sct]`."""
    shifts = torch.zeros((len(ACTIVE_DET_NUIS_INDICES), 6), dtype=torch.float32)
    for row_i, col_i in enumerate(ACTIVE_DET_NUIS_INDICES):
        shifts[row_i, col_i] = 1.0
    if device is not None:
        shifts = shifts.to(device)
    return shifts


def _extract_trunk_repr(stage1_out: Mapping[str, torch.Tensor], d_trunk: int) -> torch.Tensor:
    for key in ("z_event_trunk", "h_cls", "z_joint_shared", "z_iso"):
        if key in stage1_out:
            t = stage1_out[key]
            if t.shape[-1] == d_trunk:
                return t
    # Fallback: first tensor with matching last dim
    for v in stage1_out.values():
        if isinstance(v, torch.Tensor) and v.ndim in (2, 3) and v.shape[-1] == d_trunk:
            return v
    raise KeyError(f"Could not locate trunk representation of width {d_trunk} in Stage-1 output.")


def extract_tail_features(
    stage1_out: Mapping[str, torch.Tensor],
    obs_batch: Mapping[str, Any] | None = None,
    feature_mode: str = "trunk_only",
    *,
    d_trunk: int = 256,
) -> torch.Tensor:
    """Extract tail adaptation features strictly from existing frozen `PinpointGen6UnifiedNet` outputs.

    Modes:
      - `"trunk_only"` (legacy default): `(B, d_trunk)` from `z_event_trunk`.
      - `"rich_pre_moe"` (Stage 344 Phase-2 v2): `(B, 2*d_trunk + 160)` (`D_rich = 672` for `d_trunk=256`):
        `[z_event_trunk(d_trunk), z_iso(d_trunk), z_kin(128), phys_aux(32)]` where `phys_aux(32)` is
        `[charm_logit(1), sv_logit(1), kink_pred(4), energy_pred(2), si_micro_target_5d(5),
          cal_distilled_micro_feat(5), fastmtt_v2_feat(8), nomad_cos_philH(1), sv_pv_flight_5d(5)]`.
        STRICTLY ZERO `s_tau` / `logits7` / `proc5_logits` / `probs4` shortcut!
    """
    del obs_batch
    z_trunk = _extract_trunk_repr(stage1_out, d_trunk)
    if feature_mode == "trunk_only":
        return z_trunk
    if feature_mode != "rich_pre_moe":
        raise ValueError(f"Unknown feature_mode={feature_mode!r}; expected 'trunk_only' or 'rich_pre_moe'.")

    dev = z_trunk.device
    bsz = int(z_trunk.shape[0])

    def _get_2d(key: str, width: int) -> torch.Tensor:
        t = stage1_out.get(key)
        if not isinstance(t, torch.Tensor):
            return torch.zeros((bsz, width), dtype=torch.float32, device=dev)
        tf = t.float()
        if tf.ndim == 1:
            tf = tf.unsqueeze(-1)
        elif tf.ndim > 2:
            tf = tf.reshape(bsz, -1)
        if tf.shape[-1] == width:
            return tf
        if tf.shape[-1] > width:
            return tf[:, :width]
        pad = torch.zeros((bsz, width - int(tf.shape[-1])), dtype=torch.float32, device=dev)
        return torch.cat([tf, pad], dim=-1)

    z_trunk_f = z_trunk.float() if z_trunk.ndim == 2 else z_trunk.float().mean(dim=1)
    z_iso = _get_2d("z_iso", d_trunk)
    z_kin = _get_2d("z_kin", Z_KIN_DIM)

    charm_logit = _get_2d("charm_logit", 1)
    sv_logit = _get_2d("sv_logit", 1)
    kink_pred = _get_2d("kink_pred", 4)
    energy_pred = _get_2d("energy_pred", 2)
    si_micro = _get_2d("si_micro_target_5d", 5)
    cal_micro = _get_2d("cal_distilled_micro_feat", 5)
    fastmtt = _get_2d("fastmtt_v2_feat", 8)
    nomad_cos = _get_2d("nomad_cos_philH", 1)

    # Translation-invariant 5D SV-PV flight vector (prefer direct dv_sv_mm when present to avoid z-cancellation)
    if "dv_sv_mm" in stage1_out or ("v_sv_mm" in stage1_out and "v_pv_mm" in stage1_out):
        d_sv = (
            stage1_out["dv_sv_mm"].float()
            if "dv_sv_mm" in stage1_out
            else (stage1_out["v_sv_mm"].float() - stage1_out["v_pv_mm"].float())
        )  # (B, 3)
        dist = torch.linalg.norm(d_sv, dim=-1).clamp(0.0, 1e4)
        if "scale_sv_mm" in stage1_out:
            s_pv = stage1_out["scale_sv_mm"].float().clamp(1e-3, 1e3)
        elif "scale_pv_mm" in stage1_out:
            s_pv = stage1_out["scale_pv_mm"].float().clamp(1e-3, 1e3)
        else:
            s_pv = torch.ones((bsz, 3), dtype=torch.float32, device=dev)
        flight_sig = torch.linalg.norm(d_sv / s_pv, dim=-1).clamp(0.0, 1e4)
        s_xy = 0.5 * (s_pv[:, 0] + s_pv[:, 1])
        sv_pv_flight_5d = torch.stack(
            [
                torch.log1p(dist),
                torch.log1p(flight_sig),
                d_sv[:, 2] / dist.clamp_min(0.1),
                torch.log(s_xy.clamp_min(1e-3)),
                torch.log(s_pv[:, 2].clamp_min(1e-3)),
            ],
            dim=-1,
        )
    else:
        sv_pv_flight_5d = torch.zeros((bsz, 5), dtype=torch.float32, device=dev)

    phys_aux = torch.cat(
        [
            charm_logit,
            sv_logit,
            kink_pred,
            energy_pred,
            si_micro,
            cal_micro,
            fastmtt,
            nomad_cos,
            sv_pv_flight_5d,
        ],
        dim=-1,
    )
    phys_aux = torch.where(torch.isfinite(phys_aux), phys_aux, torch.zeros_like(phys_aux)).clamp(-20.0, 20.0)
    return torch.cat([z_trunk_f, z_iso, z_kin, phys_aux], dim=-1)


def _exact_largest_sv_small_rank(mat: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Compute exact largest singular value ||M||_2 via tiny (r x r) symmetric Gram matrix in FP32.

    For `M` of shape `(..., m, n)` with `min(m, n) == r <= 32`, forming the `(..., r, r)`
    Gram matrix and calling `torch.linalg.eigvalsh` is exact, fast, and differentiable.
    """
    with torch.amp.autocast(device_type=mat.device.type, enabled=False):
        m_f = mat.float()
        if m_f.shape[-2] <= m_f.shape[-1]:
            gram = torch.matmul(m_f, m_f.transpose(-2, -1))
        else:
            gram = torch.matmul(m_f.transpose(-2, -1), m_f)
        # Add tiny diagonal ridge for numerical stability of eigvalsh backward when M == 0
        r = gram.shape[-1]
        eye = torch.eye(r, dtype=torch.float32, device=gram.device)
        eigvals = torch.linalg.eigvalsh(gram + eps * eye)
        return torch.sqrt(eigvals[..., -1].clamp_min(eps))


class SpectralHydraLoRALinear(nn.Module):
    """Regime-routed asymmetric HydraLoRA linear bypass with strict ||Delta W||_2 <= kappa bound.

    Parameterization:
      - Shared down-projection `A`: `(rank, in_features)`
      - 4-regime up-projections `B`: `(n_regimes, out_features, rank)`, ZERO-INITIALIZED!
      - Capped factors:
          A_cap = A / max(1, ||A||_2 / sqrt(kappa))
          B_cap[m] = B[m] / max(1, ||B[m]||_2 / sqrt(kappa))
      - Effective delta matrix for convex weights g in Delta^{n_regimes-1}:
          Delta W(g) = sum_m g_m (B_cap[m] @ A_cap)
        Satisfies ||Delta W(g)||_2 <= sum_m g_m * ||B_cap[m]||_2 * ||A_cap||_2 <= kappa STRICTLY!
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        rank: int = 16,
        n_regimes: int = 4,
        max_spectral_norm: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.n_regimes = n_regimes
        self.max_spectral_norm = float(max_spectral_norm)

        self.lora_a = nn.Parameter(torch.empty((rank, in_features)))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5.0))
        # Zero-initialize B_m so Delta W == 0 identically at step 0
        self.lora_b = nn.Parameter(torch.zeros((n_regimes, out_features, rank)))

    def _capped_factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        sqrt_k = math.sqrt(self.max_spectral_norm)
        sv_a = _exact_largest_sv_small_rank(self.lora_a)  # scalar
        a_cap = self.lora_a.float() / (sv_a / sqrt_k).clamp_min(1.0)

        sv_b = _exact_largest_sv_small_rank(self.lora_b)  # (n_regimes,)
        b_cap = self.lora_b.float() / (sv_b / sqrt_k).clamp_min(1.0).view(-1, 1, 1)
        return a_cap, b_cap

    def effective_delta_w(self, regime_weights: torch.Tensor | None = None) -> torch.Tensor:
        """Return effective Delta W matrix `(out_features, in_features)` (or `(B, out, in)`).

        Used by numerical stability tests to verify `sigma_max(Delta W) <= max_spectral_norm`.
        """
        a_cap, b_cap = self._capped_factors()
        # (n_regimes, out, in)
        dw_all = torch.matmul(b_cap, a_cap.unsqueeze(0))
        if regime_weights is None:
            return dw_all.mean(dim=0)
        g = regime_weights.float()
        if g.ndim == 1:
            return torch.einsum("m,moi->oi", g, dw_all)
        return torch.einsum("bm,moi->boi", g, dw_all)

    def forward(self, x: torch.Tensor, regime_weights: torch.Tensor) -> torch.Tensor:
        """Compute spectral-bounded HydraLoRA delta `x @ Delta W(g)^T`."""
        orig_dtype = x.dtype
        dev = x.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            a_cap, b_cap = self._capped_factors()
            xf = x.float()
            # Project through shared A: (..., rank)
            z = F.linear(xf, a_cap)
            # Apply each regime's B_m and mix by convex regime_weights g: (B, n_regimes)
            g = regime_weights.float()
            if xf.ndim == 2:
                # z: (B, r), b_cap: (M, out, r) -> (B, M, out)
                y_all = torch.einsum("br,mor->bmo", z, b_cap)
                out = torch.einsum("bm,bmo->bo", g, y_all)
            elif xf.ndim == 3:
                # z: (B, N, r) -> (B, N, M, out)
                y_all = torch.einsum("bnr,mor->bnmo", z, b_cap)
                out = torch.einsum("bm,bnmo->bno", g, y_all)
            else:
                raise ValueError(f"Unsupported input rank {xf.ndim} for SpectralHydraLoRALinear")
        return out.to(orig_dtype)


class _TailHydraInteractionBlock(nn.Module):
    """Single top-layer residual tail block with spectral-norm-capped HydraLoRA bypasses."""

    def __init__(
        self,
        dim: int,
        *,
        rank: int = 16,
        n_regimes: int = 4,
        max_spectral_norm: float = 0.25,
    ) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        # Fixed identity-scale frozen projection + trainable spectral-bounded HydraLoRA delta
        self.lora_up = SpectralHydraLoRALinear(
            dim, dim, rank=rank, n_regimes=n_regimes, max_spectral_norm=max_spectral_norm
        )
        self.lora_gate = SpectralHydraLoRALinear(
            dim, dim, rank=rank, n_regimes=n_regimes, max_spectral_norm=max_spectral_norm
        )

    def forward(self, h: torch.Tensor, regime_weights: torch.Tensor) -> torch.Tensor:
        hn = self.norm(h)
        u = self.lora_up(hn, regime_weights)
        g = torch.sigmoid(self.lora_gate(hn, regime_weights))
        return h + u * g


class SpectralTailHydraLoRAWrapper(nn.Module):
    """Phase-2 wrapper freezing Stage-1 W0 with mathematically guaranteed 0.0000 main-head drift.

    Architecture:
    - `frozen_stage1_model`: 100% frozen (`requires_grad=False`, `eval()`), executed under
      `torch.no_grad()` to produce immutable Stage-1 predictions (`logits7`, `probs4`, `s_tau`,
      `v_pv_mm`, `scale_pv_mm`, `v_sv_mm`) and trunk hidden representation `H^(L0)`.
    - `top_tail_blocks`: `n_top_blocks=4` residual blocks carrying `r=16, ||dW||_2 <= kappa`
      regime-routed `SpectralHydraLoRALinear` adapters.
    - `tail_delta_head`: Zero-initialized smooth residual delta head outputting
      `s_np = s_tau.detach() + delta_phi`, guaranteeing `s_np == s_tau` at initialization!
    """

    def __init__(
        self,
        frozen_stage1_model: nn.Module,
        *,
        rank: int = 16,
        max_spectral_norm: float = 0.25,
        n_top_blocks: int = 4,
        d_trunk: int | None = None,
        n_regimes: int = 4,
        delta_clip: float = 5.0,
        feature_mode: str = "trunk_only",
        use_s_base: bool | None = None,
        spectral_cap_head: bool | None = None,
    ) -> None:
        super().__init__()
        if feature_mode not in ("trunk_only", "rich_pre_moe"):
            raise ValueError(f"Unsupported feature_mode={feature_mode!r}; expected 'trunk_only' or 'rich_pre_moe'.")
        self.frozen_stage1_model = frozen_stage1_model
        self.rank = int(rank)
        self.max_spectral_norm = float(max_spectral_norm)
        self.n_top_blocks = int(n_top_blocks)
        self.n_regimes = int(n_regimes)
        self.delta_clip = float(delta_clip)
        self.feature_mode = str(feature_mode)
        self.use_s_base = (self.feature_mode == "trunk_only") if use_s_base is None else bool(use_s_base)
        self.spectral_cap_head = (
            (self.feature_mode == "rich_pre_moe") if spectral_cap_head is None else bool(spectral_cap_head)
        )

        # Strictly freeze ALL Stage-1 W0 weights
        for p in self.frozen_stage1_model.parameters():
            p.requires_grad_(False)
        self.frozen_stage1_model.eval()

        # Infer trunk width from Stage-1 model config if not passed explicitly
        if d_trunk is None:
            cfg = getattr(frozen_stage1_model, "cfg", getattr(frozen_stage1_model, "config", None))
            d_trunk = int(getattr(cfg, "d_fuse", 384))
        self.d_trunk = int(d_trunk)

        if self.feature_mode == "rich_pre_moe":
            self.d_aux = self.d_trunk + Z_KIN_DIM + PHYS_AUX_DIM
            self.d_feat_total = self.d_trunk + self.d_aux
            self.aux_norm: RMSNorm | None = RMSNorm(self.d_aux)
            self.aux_proj: nn.Module | None = nn.utils.parametrizations.spectral_norm(
                nn.Linear(self.d_aux, self.d_trunk)
            )
        else:
            self.d_aux = 0
            self.d_feat_total = self.d_trunk
            self.aux_norm = None
            self.aux_proj = None

        self.top_tail_blocks = nn.ModuleList(
            [
                _TailHydraInteractionBlock(
                    self.d_trunk,
                    rank=self.rank,
                    n_regimes=self.n_regimes,
                    max_spectral_norm=self.max_spectral_norm,
                )
                for _ in range(self.n_top_blocks)
            ]
        )
        self.tail_norm = RMSNorm(self.d_trunk)
        head_in_dim = self.d_trunk + self.n_regimes + (1 if self.use_s_base else 0)
        lin0: nn.Module = nn.Linear(head_in_dim, self.d_trunk // 2)
        if self.spectral_cap_head:
            lin0 = nn.utils.parametrizations.spectral_norm(lin0)
        self.tail_delta_head = nn.Sequential(
            lin0,
            nn.SiLU(),
            nn.Linear(self.d_trunk // 2, 1),
        )
        # Zero-init final projection so delta_phi == 0 and s_np == s_tau at step 0!
        nn.init.zeros_(self.tail_delta_head[-1].weight)
        nn.init.zeros_(self.tail_delta_head[-1].bias)

    @property
    def cfg(self) -> Any:
        """Expose underlying frozen Stage-1 `Gen6Config` so evaluators inherit Gen7 routing/spec settings."""
        return getattr(self.frozen_stage1_model, "cfg", getattr(self.frozen_stage1_model, "config", None))

    def wrapper_metadata(self) -> dict[str, Any]:
        """Return architecture metadata persisted in Phase-2 checkpoints for exact reload."""
        return {
            "rank": self.rank,
            "max_spectral_norm": self.max_spectral_norm,
            "n_top_blocks": self.n_top_blocks,
            "d_trunk": self.d_trunk,
            "n_regimes": self.n_regimes,
            "delta_clip": self.delta_clip,
            "feature_mode": self.feature_mode,
            "use_s_base": self.use_s_base,
            "spectral_cap_head": self.spectral_cap_head,
        }

    def train(self, mode: bool = True) -> SpectralTailHydraLoRAWrapper:
        """Keep frozen Stage-1 trunk permanently in eval() mode (zero BN/Dropout drift)."""
        super().train(mode)
        self.frozen_stage1_model.eval()
        return self

    def iter_lora_layers(self) -> list[SpectralHydraLoRALinear]:
        """Return all SpectralHydraLoRALinear layers (for spectral norm auditing)."""
        return [m for m in self.modules() if isinstance(m, SpectralHydraLoRALinear)]

    def _regime_simplex(self, regime_obs_id: torch.Tensor) -> torch.Tensor:
        return F.one_hot(regime_obs_id.long().clamp(0, self.n_regimes - 1), num_classes=self.n_regimes).float()

    def _run_tail_blocks(
        self,
        h_l0: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        regime_obs_id: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run ONLY the pre-MoE aux projection (when rich_pre_moe) + top-4 HydraLoRA blocks + residual tail head."""
        dev = h_l0.device
        reg_w = self._regime_simplex(regime_obs_id.to(dev))
        hf = h_l0.float()
        if self.feature_mode == "rich_pre_moe":
            assert self.aux_norm is not None and self.aux_proj is not None
            with torch.amp.autocast(device_type=dev.type, enabled=False):
                z_trunk = hf[..., : self.d_trunk].float()
                aux_raw = hf[..., self.d_trunk :].float()
                h = z_trunk + self.aux_proj(self.aux_norm(aux_raw))
        else:
            h = hf

        for blk in self.top_tail_blocks:
            h = blk(h, reg_w)

        if h.ndim == 3:
            h_pool = self.tail_norm(h).mean(dim=1)
        else:
            h_pool = self.tail_norm(h)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_base = s_tau_frozen.detach().float()
            if self.use_s_base:
                head_in = torch.cat([h_pool.float(), reg_w, s_base.unsqueeze(-1)], dim=-1)
            else:
                head_in = torch.cat([h_pool.float(), reg_w], dim=-1)
            raw_delta = self.tail_delta_head(head_in).squeeze(-1)
            delta_phi = self.delta_clip * torch.tanh(raw_delta / self.delta_clip)
            s_np = s_base + delta_phi
        return s_np, delta_phi

    @staticmethod
    def _extract_trunk_repr(stage1_out: Mapping[str, torch.Tensor], d_trunk: int) -> torch.Tensor:
        return _extract_trunk_repr(stage1_out, d_trunk)

    def _extract_features(
        self,
        stage1_out: Mapping[str, torch.Tensor],
        obs_batch: Mapping[str, Any] | None = None,
    ) -> torch.Tensor:
        return extract_tail_features(
            stage1_out,
            obs_batch=obs_batch,
            feature_mode=self.feature_mode,
            d_trunk=self.d_trunk,
        )

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """End-to-end inference/forward path with strict 0.0000 main-head drift guarantee."""
        with torch.no_grad():
            main_out = (
                self.frozen_stage1_model(batch, compute_lcag_logits=False)
                if hasattr(self.frozen_stage1_model, "topodecay")
                else self.frozen_stage1_model(batch)
            )
            # Detach every Stage-1 output explicitly
            out: dict[str, torch.Tensor] = {
                k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in main_out.items()
            }

        h_l0 = self._extract_features(out, batch).detach()
        s_tau_frozen = out["s_tau"].detach()
        dev = s_tau_frozen.device
        if "regime_obs_id" in batch:
            regime_obs_id = batch["regime_obs_id"].to(dev)
        else:
            regime_obs_id = torch.full((s_tau_frozen.shape[0],), 2, dtype=torch.long, device=dev)

        s_np, delta_phi = self._run_tail_blocks(h_l0, s_tau_frozen, regime_obs_id)
        out["s_np"] = s_np
        out["delta_phi"] = delta_phi
        return out

    @torch.no_grad()
    def precompute_frozen_trunk_cache(
        self,
        batches: Iterable[Mapping[str, torch.Tensor]],
        *,
        digitizer: nn.Module | None = None,
        nu_det_shifts: torch.Tensor | None = None,
        device: torch.device | str | None = None,
        amp_dtype: torch.dtype | None = None,
        cache_dtype: torch.dtype = torch.float16,
        n_total_hint: int | None = None,
        log_every: int = 0,
        nuis_storage: str = "pm",
        use_raw_nominal: bool | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run frozen lower 80% Stage-1 model ONCE before Phase-2 to cache nominal & nuisance features.

        Args:
            batches: Iterable of observable batches.
            digitizer: Optional Layer-0 `DifferentiablePinpointDigitizer` for detector nuisance shifts.
            nu_det_shifts: Optional `(P_det, 6)` nuisance shift vectors.
            device: Target device for running frozen forward pass.
            amp_dtype: Optional autocast dtype (`bfloat16`/`float16`) for frozen Stage-1 passes.
            cache_dtype: CPU storage dtype for cached features (default `torch.float16`).
            n_total_hint: Optional total event count to preallocate CPU output buffers.
            log_every: Print periodic `[Phase2/cache]` progress every N batches when `> 0`.
            nuis_storage:
              - `"pm"` (legacy default): stores paired `(N, P_det, 2, D)` `h_l0_nuis_pm` and
                `(N, P_det, 2)` `s_tau_nuis_pm` from `dig(+e_k)` & `dig(-e_k)`.
              - `"delta"` (Phase-2 v2): computes nominal directly on raw `batch` (`0.0000` mismatch with
                Stage-1 & eval!) and differential tangents `dh_k = h(dig(+e_k)) - h(dig(0))`,
                `ds_k = s(dig(+e_k)) - s(dig(0))` (7 passes for active-5 vs 13 passes!) stored as
                `(N, P_det, D)` `h_l0_nuis_delta` and `(N, P_det)` `s_tau_nuis_delta`.
            use_raw_nominal: Override whether nominal pass uses raw `batch` (defaults to `True` when
                `nuis_storage == "delta"`, `False` when `nuis_storage == "pm"`).
        """
        if nuis_storage not in ("pm", "delta"):
            raise ValueError(f"Unsupported nuis_storage={nuis_storage!r}; expected 'pm' or 'delta'.")
        raw_nom = (nuis_storage == "delta") if use_raw_nominal is None else bool(use_raw_nominal)

        self.frozen_stage1_model.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device
        use_amp = (amp_dtype in (torch.float16, torch.bfloat16)) and (dev.type == "cuda")
        n_hint = int(n_total_hint) if (n_total_hint is not None and int(n_total_hint) > 0) else 0
        use_prealloc = n_hint > 0
        n_log = max(0, int(log_every))

        pre_h_nom: torch.Tensor | None = None
        pre_s_tau: torch.Tensor | None = None
        pre_reg: torch.Tensor | None = None
        pre_h_nuis: torch.Tensor | None = None
        pre_s_nuis: torch.Tensor | None = None
        offset = 0

        h_nom_list: list[torch.Tensor] = []
        s_tau_list: list[torch.Tensor] = []
        reg_list: list[torch.Tensor] = []
        h_nuis_list: list[torch.Tensor] = []
        s_nuis_list: list[torch.Tensor] = []

        shifts_dev = nu_det_shifts.to(dev, dtype=torch.float32) if nu_det_shifts is not None else None
        shifts_cpu_rows = shifts_dev.detach().cpu().tolist() if shifts_dev is not None else []
        p_det = int(shifts_dev.shape[0]) if shifts_dev is not None else 0
        supports_enc_cache = (
            hasattr(self.frozen_stage1_model, "cal_encoder")
            and hasattr(self.frozen_stage1_model, "spec_encoder")
            and hasattr(self.frozen_stage1_model, "si_encoder")
        )
        supports_lcag_gate = hasattr(self.frozen_stage1_model, "topodecay")
        use_fullpix_si = bool(getattr(self.frozen_stage1_model, "use_fullpix_si", False))
        is_g7_si = bool(getattr(self.frozen_stage1_model, "_is_g7_si", False))
        _s1_cfg = getattr(self.frozen_stage1_model, "cfg", None)
        has_g74_si_cal_spec = bool(getattr(_s1_cfg, "gen74_si_muon_d0_preshower", False)) or bool(
            getattr(_s1_cfg, "gen741_siclean", False)
        )
        has_g74_mu_iso = bool(getattr(_s1_cfg, "gen74_hgpflow_mu_iso", False))
        t0 = time.perf_counter()
        batches_done = 0

        h_nuis_key = "h_l0_nuis_delta" if nuis_storage == "delta" else "h_l0_nuis_pm"
        s_nuis_key = "s_tau_nuis_delta" if nuis_storage == "delta" else "s_tau_nuis_pm"

        for raw_batch in batches:
            batch = {
                k: (v.to(dev, non_blocking=True) if isinstance(v, torch.Tensor) else v)
                for k, v in raw_batch.items()
            }
            if raw_nom or digitizer is None:
                nom_in = batch
            else:
                nom_in = digitizer(batch, nu_det=None, eval_canonical=True)

            want_nom_cache = supports_enc_cache and (shifts_dev is not None and p_det > 0) and (not raw_nom or digitizer is None)
            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                if want_nom_cache:
                    nom_out = self.frozen_stage1_model(
                        nom_in, compute_lcag_logits=False, _return_encoder_cache=True
                    )
                elif supports_lcag_gate:
                    nom_out = self.frozen_stage1_model(nom_in, compute_lcag_logits=False)
                else:
                    nom_out = self.frozen_stage1_model(nom_in)
            h_nom_dev = self._extract_features(nom_out, nom_in).float()
            s_tau_dev = nom_out["s_tau"].float()
            h_nom_cpu = h_nom_dev.to(dtype=cache_dtype).cpu()
            s_tau_cpu = s_tau_dev.cpu()
            bsz = int(s_tau_cpu.shape[0])
            reg_cpu = (
                batch["regime_obs_id"].long().cpu()
                if "regime_obs_id" in batch
                else torch.full((bsz,), 2, dtype=torch.int64)
            )

            h_nuis_cpu: torch.Tensor | None = None
            s_nuis_cpu: torch.Tensor | None = None
            if shifts_dev is not None and p_det > 0:
                # Build invariant dig(0) encoder cache (si_out, spec_out, cal_out) ONCE per batch
                # so calorimeter-only shifts reuse invariant spec_out & (for centroid Si) si_out,
                # and silicon-only shifts reuse invariant cal_out & spec_out with 0.0 bit diff!
                dig0_cal_c: Mapping[str, torch.Tensor] | None = None
                dig0_spec_c: Mapping[str, torch.Tensor] | None = None
                dig0_si_c: Mapping[str, torch.Tensor] | None = None
                if want_nom_cache:
                    dig0_cal_c = nom_out.get("_cache_cal_out")
                    dig0_spec_c = nom_out.get("_cache_spec_out")
                    dig0_si_c = nom_out.get("_cache_si_out")

                def _forward_with_inv_cache(b_in: Mapping[str, Any], sh_row: list[float]) -> dict[str, torch.Tensor]:
                    # Guard against custom nuisance vectors with >6 columns (unknown perturbation axes)
                    if not supports_enc_cache or dig0_spec_c is None or len(sh_row) > 6:
                        return (
                            self.frozen_stage1_model(b_in, compute_lcag_logits=False)
                            if supports_lcag_gate
                            else self.frozen_stage1_model(b_in)
                        )
                    # Indices 0..4 (birks, eh, escale, tts, dark) all perturb calorimeter bar_pe_sat/bar_time_ns!
                    # Index 4 (dark) also perturbs silicon cl_morph_feat[:, 5]; index 5 (sct) perturbs spec (+ cal desat).
                    cal_changed = any(abs(sh_row[idx_c]) > 0.0 for idx_c in range(min(5, len(sh_row))))
                    si_changed = len(sh_row) > 4 and abs(sh_row[4]) > 0.0
                    spec_changed = len(sh_row) > 5 and abs(sh_row[5]) > 0.0
                    is_g7_spec = bool(getattr(self.frozen_stage1_model, "_is_g7_spec", False))
                    pre_spec = (
                        dig0_spec_c
                        if ((not spec_changed) and ((not is_g7_spec) or (not cal_changed)))
                        else None
                    )
                    pre_cal = (
                        dig0_cal_c
                        if ((not cal_changed) and (not spec_changed) and (not (has_g74_mu_iso and si_changed)))
                        else None
                    )
                    # CleanDualSiEncoder does not read cal_coarse_axis / cal_front_bar_e -> si_out is
                    # strictly invariant to calorimeter shifts; FullPixFrontend / Gen7VertexSiFrontend /
                    # Gen7.4 muon-d0+preshower & mu_iso read cal_out/spec_out when cal or spec changes.
                    si_depends_on_cal = use_fullpix_si or is_g7_si or has_g74_si_cal_spec or has_g74_mu_iso
                    pre_si = (
                        dig0_si_c
                        if ((not si_changed) and (not spec_changed) and ((not si_depends_on_cal) or (not cal_changed)))
                        else None
                    )
                    return self.frozen_stage1_model(
                        b_in,
                        compute_lcag_logits=False,
                        _precomputed_cal_out=pre_cal,
                        _precomputed_spec_out=pre_spec,
                        _precomputed_si_out=pre_si,
                    )

                if nuis_storage == "delta":
                    # Baseline dig(0) pass so dig(0) offset cancels identically in dh_k = h(dig(+e_k)) - h(dig(0))
                    if digitizer is not None:
                        if raw_nom:
                            dig0_in = digitizer(batch, nu_det=None, eval_canonical=True)
                            with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                                if supports_enc_cache:
                                    out_dig0 = self.frozen_stage1_model(
                                        dig0_in, compute_lcag_logits=False, _return_encoder_cache=True
                                    )
                                elif supports_lcag_gate:
                                    out_dig0 = self.frozen_stage1_model(dig0_in, compute_lcag_logits=False)
                                else:
                                    out_dig0 = self.frozen_stage1_model(dig0_in)
                            h_dig0 = self._extract_features(out_dig0, dig0_in).float()
                            s_dig0 = out_dig0["s_tau"].float()
                            if supports_enc_cache:
                                dig0_cal_c = out_dig0.get("_cache_cal_out")
                                dig0_spec_c = out_dig0.get("_cache_spec_out")
                                dig0_si_c = out_dig0.get("_cache_si_out")
                        else:
                            h_dig0 = h_nom_dev
                            s_dig0 = s_tau_dev
                    else:
                        h_dig0 = h_nom_dev
                        s_dig0 = s_tau_dev

                    dh_list = []
                    ds_list = []
                    for k_idx in range(p_det):
                        sh = shifts_dev[k_idx].unsqueeze(0).expand(bsz, -1)
                        b_plus = digitizer(batch, nu_det=sh, eval_canonical=True) if digitizer is not None else batch
                        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                            out_p = _forward_with_inv_cache(b_plus, shifts_cpu_rows[k_idx])
                        h_p = self._extract_features(out_p, b_plus).float()
                        s_p = out_p["s_tau"].float()
                        dh_list.append((h_p - h_dig0).to(dtype=cache_dtype))
                        ds_list.append((s_p - s_dig0).float())
                    h_nuis_cpu = torch.stack(dh_list, dim=1).to(dtype=cache_dtype).cpu()  # (B, P_det, D)
                    s_nuis_cpu = torch.stack(ds_list, dim=1).float().cpu()  # (B, P_det)
                else:
                    if supports_enc_cache and dig0_spec_c is None and digitizer is not None:
                        dig0_in = digitizer(batch, nu_det=None, eval_canonical=True)
                        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                            out_dig0 = self.frozen_stage1_model(
                                dig0_in, compute_lcag_logits=False, _return_encoder_cache=True
                            )
                        dig0_cal_c = out_dig0.get("_cache_cal_out")
                        dig0_spec_c = out_dig0.get("_cache_spec_out")
                        dig0_si_c = out_dig0.get("_cache_si_out")

                    pm_h_pairs = []
                    pm_s_pairs = []
                    for k_idx in range(p_det):
                        sh = shifts_dev[k_idx].unsqueeze(0).expand(bsz, -1)
                        if digitizer is not None:
                            b_plus = digitizer(batch, nu_det=sh, eval_canonical=True)
                            b_minus = digitizer(batch, nu_det=-sh, eval_canonical=True)
                        else:
                            b_plus = batch
                            b_minus = batch
                        with torch.no_grad(), torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
                            out_p = _forward_with_inv_cache(b_plus, shifts_cpu_rows[k_idx])
                            out_m = _forward_with_inv_cache(b_minus, shifts_cpu_rows[k_idx])
                        h_p = self._extract_features(out_p, b_plus).to(dtype=cache_dtype)
                        h_m = self._extract_features(out_m, b_minus).to(dtype=cache_dtype)
                        s_p = out_p["s_tau"].float()
                        s_m = out_m["s_tau"].float()
                        pm_h_pairs.append(torch.stack([h_p, h_m], dim=1))  # (B, 2, ..., D)
                        pm_s_pairs.append(torch.stack([s_p, s_m], dim=1))  # (B, 2)
                    h_nuis_cpu = torch.stack(pm_h_pairs, dim=1).to(dtype=cache_dtype).cpu()  # (B, P_det, 2, ..., D)
                    s_nuis_cpu = torch.stack(pm_s_pairs, dim=1).float().cpu()  # (B, P_det, 2)

            if use_prealloc:
                if pre_h_nom is None:
                    pre_h_nom = torch.empty((n_hint, *h_nom_cpu.shape[1:]), dtype=cache_dtype)
                    pre_s_tau = torch.empty((n_hint, *s_tau_cpu.shape[1:]), dtype=torch.float32)
                    pre_reg = torch.empty((n_hint, *reg_cpu.shape[1:]), dtype=torch.int64)
                    if h_nuis_cpu is not None and s_nuis_cpu is not None:
                        pre_h_nuis = torch.empty((n_hint, *h_nuis_cpu.shape[1:]), dtype=cache_dtype)
                        pre_s_nuis = torch.empty((n_hint, *s_nuis_cpu.shape[1:]), dtype=torch.float32)
                if offset + bsz <= n_hint:
                    pre_h_nom[offset : offset + bsz].copy_(h_nom_cpu)
                    assert pre_s_tau is not None and pre_reg is not None
                    pre_s_tau[offset : offset + bsz].copy_(s_tau_cpu)
                    pre_reg[offset : offset + bsz].copy_(reg_cpu)
                    if pre_h_nuis is not None and pre_s_nuis is not None and h_nuis_cpu is not None and s_nuis_cpu is not None:
                        pre_h_nuis[offset : offset + bsz].copy_(h_nuis_cpu)
                        pre_s_nuis[offset : offset + bsz].copy_(s_nuis_cpu)
                else:
                    # Clean fallback when actual event count exceeds n_total_hint
                    if offset > 0:
                        assert pre_s_tau is not None and pre_reg is not None
                        h_nom_list.append(pre_h_nom[:offset].clone())
                        s_tau_list.append(pre_s_tau[:offset].clone())
                        reg_list.append(pre_reg[:offset].clone())
                        if pre_h_nuis is not None and pre_s_nuis is not None:
                            h_nuis_list.append(pre_h_nuis[:offset].clone())
                            s_nuis_list.append(pre_s_nuis[:offset].clone())
                    pre_h_nom = pre_s_tau = pre_reg = pre_h_nuis = pre_s_nuis = None
                    use_prealloc = False
                    h_nom_list.append(h_nom_cpu)
                    s_tau_list.append(s_tau_cpu)
                    reg_list.append(reg_cpu)
                    if h_nuis_cpu is not None and s_nuis_cpu is not None:
                        h_nuis_list.append(h_nuis_cpu)
                        s_nuis_list.append(s_nuis_cpu)
            else:
                h_nom_list.append(h_nom_cpu)
                s_tau_list.append(s_tau_cpu)
                reg_list.append(reg_cpu)
                if h_nuis_cpu is not None and s_nuis_cpu is not None:
                    h_nuis_list.append(h_nuis_cpu)
                    s_nuis_list.append(s_nuis_cpu)

            offset += bsz
            batches_done += 1
            if n_log > 0 and (batches_done % n_log == 0):
                dt = max(time.perf_counter() - t0, 1e-6)
                tot_str = f"/{n_hint}" if n_hint > 0 else ""
                print(
                    f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [Phase2/cache] "
                    f"batches={batches_done} events={offset}{tot_str} "
                    f"evt/s={float(offset) / dt:.1f} dtype={cache_dtype} "
                    f"mode={self.feature_mode} nuis={nuis_storage}",
                    flush=True,
                )

        if use_prealloc and pre_h_nom is not None:
            assert pre_s_tau is not None and pre_reg is not None
            cache: dict[str, torch.Tensor] = {
                "h_l0_nominal": pre_h_nom if offset == n_hint else pre_h_nom[:offset].clone(),
                "s_tau_frozen": pre_s_tau if offset == n_hint else pre_s_tau[:offset].clone(),
                "regime_obs_id": pre_reg if offset == n_hint else pre_reg[:offset].clone(),
            }
            if pre_h_nuis is not None and pre_s_nuis is not None:
                cache[h_nuis_key] = pre_h_nuis if offset == n_hint else pre_h_nuis[:offset].clone()
                cache[s_nuis_key] = pre_s_nuis if offset == n_hint else pre_s_nuis[:offset].clone()
            return cache

        h_nom_cat = torch.cat(h_nom_list, dim=0)
        h_nom_list.clear()
        s_tau_cat = torch.cat(s_tau_list, dim=0)
        s_tau_list.clear()
        reg_cat = torch.cat(reg_list, dim=0)
        reg_list.clear()
        cache = {
            "h_l0_nominal": h_nom_cat,
            "s_tau_frozen": s_tau_cat,
            "regime_obs_id": reg_cat,
        }
        if h_nuis_list:
            cache[h_nuis_key] = torch.cat(h_nuis_list, dim=0)
            h_nuis_list.clear()
            cache[s_nuis_key] = torch.cat(s_nuis_list, dim=0)
            s_nuis_list.clear()
        return cache

    def forward_from_cached_trunk(
        self,
        h_l0_nominal: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        regime_obs_id: torch.Tensor,
        h_l0_nuis_pm: torch.Tensor | None = None,
        s_tau_nuis_pm: torch.Tensor | None = None,
        *,
        h_l0_nuis_delta: torch.Tensor | None = None,
        s_tau_nuis_delta: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fast Phase-2 training entry executing ONLY top-4 HydraLoRA blocks + tail head.

        Supports BOTH:
          - Legacy paired storage: `h_l0_nuis_pm (B, P_det, 2, ..., D)` & `s_tau_nuis_pm (B, P_det, 2)`.
          - Differential tangent storage (Phase-2 v2): `h_l0_nuis_delta (B, P_det, ..., D)` &
            `s_tau_nuis_delta (B, P_det)`, reconstructing `h_nom ± dh_k` and `s_nom ± ds_k`!
        """
        h_nom_f = h_l0_nominal.float()
        s_nom_f = s_tau_frozen.float()
        s_np, delta_phi = self._run_tail_blocks(h_nom_f, s_nom_f, regime_obs_id)
        res: dict[str, torch.Tensor] = {
            "s_np": s_np,
            "delta_phi": delta_phi,
        }
        if h_l0_nuis_delta is not None:
            p_det = int(h_l0_nuis_delta.shape[1])
            deltas = []
            for k_idx in range(p_det):
                dh_k = h_l0_nuis_delta[:, k_idx].float()
                ds_k = s_tau_nuis_delta[:, k_idx].float() if s_tau_nuis_delta is not None else torch.zeros_like(s_nom_f)
                g_plus, _ = self._run_tail_blocks(h_nom_f + dh_k, s_nom_f + ds_k, regime_obs_id)
                g_minus, _ = self._run_tail_blocks(h_nom_f - dh_k, s_nom_f - ds_k, regime_obs_id)
                deltas.append(0.5 * (g_plus - g_minus))
            res["delta_g_nuis"] = torch.stack(deltas, dim=-1)  # (B, P_det)
        elif h_l0_nuis_pm is not None:
            p_det = int(h_l0_nuis_pm.shape[1])
            deltas = []
            for k_idx in range(p_det):
                h_plus = h_l0_nuis_pm[:, k_idx, 0].float()
                h_minus = h_l0_nuis_pm[:, k_idx, 1].float()
                s_plus = s_tau_nuis_pm[:, k_idx, 0].float() if s_tau_nuis_pm is not None else s_nom_f
                s_minus = s_tau_nuis_pm[:, k_idx, 1].float() if s_tau_nuis_pm is not None else s_nom_f
                g_plus, _ = self._run_tail_blocks(h_plus, s_plus, regime_obs_id)
                g_minus, _ = self._run_tail_blocks(h_minus, s_minus, regime_obs_id)
                deltas.append(0.5 * (g_plus - g_minus))
            res["delta_g_nuis"] = torch.stack(deltas, dim=-1)  # (B, P_det)
        return res
