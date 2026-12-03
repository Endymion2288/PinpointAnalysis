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
from typing import Any, Iterable, Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F

from analysis.flavour.gen6.fusion.mcs_hgpf_uot import RMSNorm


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
    ) -> None:
        super().__init__()
        self.frozen_stage1_model = frozen_stage1_model
        self.rank = int(rank)
        self.max_spectral_norm = float(max_spectral_norm)
        self.n_top_blocks = int(n_top_blocks)
        self.n_regimes = int(n_regimes)
        self.delta_clip = float(delta_clip)

        # Strictly freeze ALL Stage-1 W0 weights
        for p in self.frozen_stage1_model.parameters():
            p.requires_grad_(False)
        self.frozen_stage1_model.eval()

        # Infer trunk width from Stage-1 model config if not passed explicitly
        if d_trunk is None:
            cfg = getattr(frozen_stage1_model, "cfg", getattr(frozen_stage1_model, "config", None))
            d_trunk = int(getattr(cfg, "d_fuse", 384))
        self.d_trunk = int(d_trunk)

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
        self.tail_delta_head = nn.Sequential(
            nn.Linear(self.d_trunk + self.n_regimes + 1, self.d_trunk // 2),
            nn.SiLU(),
            nn.Linear(self.d_trunk // 2, 1),
        )
        # Zero-init final projection so delta_phi == 0 and s_np == s_tau at step 0!
        nn.init.zeros_(self.tail_delta_head[-1].weight)
        nn.init.zeros_(self.tail_delta_head[-1].bias)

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
        """Run ONLY the top-4 HydraLoRA blocks + residual tail head."""
        dev = h_l0.device
        reg_w = self._regime_simplex(regime_obs_id.to(dev))
        h = h_l0
        for blk in self.top_tail_blocks:
            h = blk(h, reg_w)

        if h.ndim == 3:
            h_pool = self.tail_norm(h).mean(dim=1)
        else:
            h_pool = self.tail_norm(h)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_base = s_tau_frozen.detach().float()
            head_in = torch.cat([h_pool.float(), reg_w, s_base.unsqueeze(-1)], dim=-1)
            raw_delta = self.tail_delta_head(head_in).squeeze(-1)
            delta_phi = self.delta_clip * torch.tanh(raw_delta / self.delta_clip)
            s_np = s_base + delta_phi
        return s_np, delta_phi

    @staticmethod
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

    def forward(self, batch: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """End-to-end inference/forward path with strict 0.0000 main-head drift guarantee."""
        with torch.no_grad():
            main_out = self.frozen_stage1_model(batch)
            # Detach every Stage-1 output explicitly
            out: dict[str, torch.Tensor] = {
                k: (v.detach() if isinstance(v, torch.Tensor) else v) for k, v in main_out.items()
            }

        h_l0 = self._extract_trunk_repr(out, self.d_trunk).detach()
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
    ) -> dict[str, torch.Tensor]:
        """Run frozen lower 80% Stage-1 model ONCE before Phase-2 to cache nominal & +-nu_k H^(L0).

        Args:
            batches: Iterable of observable batches.
            digitizer: Optional Layer-0 `DifferentiablePinpointDigitizer` for +-1sigma nuisance shifts.
            nu_det_shifts: Optional `(P_det, 6)` nuisance shift vectors (each row applied as +shift and -shift).
            device: Target device for running frozen forward pass.

        Returns:
            Dictionary with concatenated CPU tensors:
              - `h_l0_nominal`: (N_tot, d_trunk) float32
              - `s_tau_frozen`: (N_tot,) float32
              - `regime_obs_id`: (N_tot,) int64
              - `h_l0_nuis_pm`: (N_tot, P_det, 2, d_trunk) float32 (if `nu_det_shifts` provided)
              - `s_tau_nuis_pm`: (N_tot, P_det, 2) float32 (if `nu_det_shifts` provided)
        """
        self.frozen_stage1_model.eval()
        dev = torch.device(device) if device is not None else next(self.parameters()).device

        h_nom_list: list[torch.Tensor] = []
        s_tau_list: list[torch.Tensor] = []
        reg_list: list[torch.Tensor] = []
        h_nuis_list: list[torch.Tensor] = []
        s_nuis_list: list[torch.Tensor] = []

        for raw_batch in batches:
            batch = {
                k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in raw_batch.items()
            }
            nom_in = digitizer(batch, nu_det=None, eval_canonical=True) if digitizer is not None else batch
            nom_out = self.frozen_stage1_model(nom_in)
            h_nom = self._extract_trunk_repr(nom_out, self.d_trunk).float()
            s_tau = nom_out["s_tau"].float()
            bsz = s_tau.shape[0]
            reg = (
                batch["regime_obs_id"].long().to(dev)
                if "regime_obs_id" in batch
                else torch.full((bsz,), 2, dtype=torch.long, device=dev)
            )
            h_nom_list.append(h_nom.cpu())
            s_tau_list.append(s_tau.cpu())
            reg_list.append(reg.cpu())

            if nu_det_shifts is not None:
                p_det = nu_det_shifts.shape[0]
                shifts_dev = nu_det_shifts.to(dev, dtype=torch.float32)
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
                    out_p = self.frozen_stage1_model(b_plus)
                    out_m = self.frozen_stage1_model(b_minus)
                    h_p = self._extract_trunk_repr(out_p, self.d_trunk).float()
                    h_m = self._extract_trunk_repr(out_m, self.d_trunk).float()
                    s_p = out_p["s_tau"].float()
                    s_m = out_m["s_tau"].float()
                    pm_h_pairs.append(torch.stack([h_p, h_m], dim=1))  # (B, 2, D)
                    pm_s_pairs.append(torch.stack([s_p, s_m], dim=1))  # (B, 2)
                h_nuis_list.append(torch.stack(pm_h_pairs, dim=1).cpu())  # (B, P_det, 2, D)
                s_nuis_list.append(torch.stack(pm_s_pairs, dim=1).cpu())  # (B, P_det, 2)

        cache: dict[str, torch.Tensor] = {
            "h_l0_nominal": torch.cat(h_nom_list, dim=0),
            "s_tau_frozen": torch.cat(s_tau_list, dim=0),
            "regime_obs_id": torch.cat(reg_list, dim=0),
        }
        if h_nuis_list:
            cache["h_l0_nuis_pm"] = torch.cat(h_nuis_list, dim=0)
            cache["s_tau_nuis_pm"] = torch.cat(s_nuis_list, dim=0)
        return cache

    def forward_from_cached_trunk(
        self,
        h_l0_nominal: torch.Tensor,
        s_tau_frozen: torch.Tensor,
        regime_obs_id: torch.Tensor,
        h_l0_nuis_pm: torch.Tensor | None = None,
        s_tau_nuis_pm: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Fast Phase-2 training entry executing ONLY top-4 HydraLoRA blocks + tail head.

        Args:
            h_l0_nominal: (B, ..., d_trunk) cached nominal trunk output.
            s_tau_frozen: (B,) detached Stage-1 base logit.
            regime_obs_id: (B,) int64 observable regime index in [0..3].
            h_l0_nuis_pm: Optional (B, P_det, 2, ..., d_trunk) cached (+nu_k, -nu_k) trunk outputs.
            s_tau_nuis_pm: Optional (B, P_det, 2) cached (+nu_k, -nu_k) Stage-1 `s_tau` logits.

        Returns:
            Dictionary with `s_np (B,)`, `delta_phi (B,)`, and (if `h_l0_nuis_pm` is provided)
            exact paired nuisance score shifts `delta_g_nuis (B, P_det) = 0.5 * (g(x^(+k)) - g(x^(-k)))`.
        """
        s_np, delta_phi = self._run_tail_blocks(h_l0_nominal, s_tau_frozen, regime_obs_id)
        res: dict[str, torch.Tensor] = {
            "s_np": s_np,
            "delta_phi": delta_phi,
        }
        if h_l0_nuis_pm is not None:
            p_det = h_l0_nuis_pm.shape[1]
            deltas = []
            for k_idx in range(p_det):
                h_plus = h_l0_nuis_pm[:, k_idx, 0]
                h_minus = h_l0_nuis_pm[:, k_idx, 1]
                s_plus = s_tau_nuis_pm[:, k_idx, 0] if s_tau_nuis_pm is not None else s_tau_frozen
                s_minus = s_tau_nuis_pm[:, k_idx, 1] if s_tau_nuis_pm is not None else s_tau_frozen
                g_plus, _ = self._run_tail_blocks(h_plus, s_plus, regime_obs_id)
                g_minus, _ = self._run_tail_blocks(h_minus, s_minus, regime_obs_id)
                deltas.append(0.5 * (g_plus - g_minus))
            res["delta_g_nuis"] = torch.stack(deltas, dim=-1)  # (B, P_det)
        return res
