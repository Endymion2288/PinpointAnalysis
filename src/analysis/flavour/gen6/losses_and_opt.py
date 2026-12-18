"""Pinpoint-Gen6 Losses, Optimizers, WSD Scheduler, Late Physics-SAM & Unbinned INFERNO-v2.

Implements all Stage-0/1/2 objectives and optimizers specified in `roadmap/gen6/07` §3:
1. `PrimaryFlooredEMAFAMO`: Single-backward O(1) multi-task balancer (w_0 >= 0.45 floor,
   strictly zero `.item()`/`.any()` syncs).
2. `HybridMuonAdamW`: Moonlight RMS-consistent (`0.2 * sqrt(max(m, n))`) 5-step Newton-Schulz
   Muon for internal 2D hidden matrices (`lr=2.0e-3`) + AdamW with LLRD (`0.85`) and
   `cal_desat_lr_mult=0.25` for 1D/embeddings/heads/LoRA.
3. `WSDScheduler` + late-stage `PhysicsSAM`.
4. `DINOv3GramAnchorLoss` (pre-fusion local tokens only).
5. `RegimeSIGRegLoss` (O(D) closed-form Epps-Pulley isotropic Gaussian regularizer per regime).
6. `TobitCensoredLoss` (right-censored Gaussian NLL at saturation threshold 13,800 PE).
7. `CrossPlaneSRDLoss` (zero-truth cross-plane spatial redundancy self-supervision).
8. `PermInvariantMDNLoss` (exact K<=3 permutation-invariant 2D Gaussian MDN NLL).
9. `DynamicRNLALoss` (exact Theorem 3.1 piecewise Radon-Nikodym Logit Adjustment, zero `.any()` sync).
10. `HTSOPAPAUCLoss` (Horvitz-Thompson dual-band beta in {0.001, 0.01} SOPA-pAUC; `pos_idx`
    strictly from `train_meta`, NEVER in `Gen6ObservableBatch`!).
11. `MartingaleTailGuard` / `MartingaleTailGuardLoss`.
12. `UnbinnedProfileINFERNOv2Loss` (exact 4-regime `mc8588_exact` 2t yields, boundary-indexed
    shared bandwidth Delta_edge_{r,b} telescoping soft-quantile kernels `|sum_b K_b - 1| < 1e-6`,
    strict IEEE-FP64 Fisher matrix assembly & unbiased EMA-inverse gradient `-(inv_col0 @ I_batch @ inv_col0)`).
"""

from __future__ import annotations

import importlib.util
import inspect
import itertools
import math
import re
import warnings
from typing import Any, Iterable, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim._functional as _opt_functional

_ADAMW_SUPPORTS_FUSED: bool = "fused" in inspect.signature(_opt_functional.adamw).parameters
_MUON_PAD_BANDS: tuple[tuple[int, int], ...] = ((128, 384), (128, 1024), (256, 1536))
_COMPILED_MUON_NS5_FN: Any = None
_COMPILED_MUON_NS5_DISABLED: bool = False
_NS5_BF16_CACHE: dict[torch.device, bool] = {}


def _device_supports_native_bf16(dev: torch.device) -> bool:
    cached = _NS5_BF16_CACHE.get(dev)
    if cached is not None:
        return cached
    ok = False
    if dev.type == "cuda" and getattr(torch.version, "hip", None) is None:
        try:
            ok = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            ok = torch.cuda.get_device_capability(dev)[0] >= 8
    _NS5_BF16_CACHE[dev] = ok
    return ok


def _muon_ns5_cautious_batched_eager(
    u_stack: torch.Tensor,
    g_stack: torch.Tensor | None,
    elem_cnt: torch.Tensor | None,
    rms_t: torch.Tensor | None,
    ns_steps: int,
    cautious: bool,
    use_bf16: bool,
) -> torch.Tensor:
    """Batched Newton-Schulz-5 + optional active-element-exact Cautious Muon + RMS scale (0 graph breaks)."""
    p_dtype = u_stack.dtype
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32
    a, b, c = 3.4445, -4.7750, 2.0315
    x_fp32 = u_stack.float()
    transposed = x_fp32.shape[-2] > x_fp32.shape[-1]
    if transposed:
        x_fp32 = x_fp32.transpose(-2, -1)
    norms = torch.linalg.vector_norm(x_fp32, dim=(-2, -1), keepdim=True)
    x = (x_fp32 / (norms + 1e-7)).to(dtype=work_dtype)
    for _ in range(int(ns_steps)):
        a_mat = torch.bmm(x, x.transpose(-2, -1))
        a2_mat = torch.bmm(a_mat, a_mat)
        b_mat = b * a_mat + c * a2_mat
        x = a * x + torch.bmm(b_mat, x)
    if transposed:
        x = x.transpose(-2, -1)
    orth = x.to(dtype=p_dtype)
    if cautious and g_stack is not None:
        phi = (orth * g_stack > 0).to(dtype=torch.float32)
        if elem_cnt is not None:
            phi_mean = phi.sum(dim=(-2, -1), keepdim=True) / elem_cnt
        else:
            phi_mean = phi.mean(dim=(-2, -1), keepdim=True)
        # Preserve exact Frobenius step norm (||orth * phi||_F ~= sqrt(phi_mean) * ||orth||_F)
        phi_scale = torch.rsqrt(phi_mean.clamp_min(1e-2)).to(dtype=p_dtype)
        orth = orth * phi.to(dtype=p_dtype) * phi_scale
    if rms_t is not None:
        orth = orth * rms_t
    return orth


def _get_muon_ns5_runner(device: torch.device, *, enable_torch_compile: bool = False) -> Any:
    """Return lazily compiled batched Muon NS5 runner strictly when `enable_torch_compile=True`,
    non-ROCm CUDA capability >= 7.0, and `triton` is importable; eager fallback otherwise.
    """
    global _COMPILED_MUON_NS5_FN, _COMPILED_MUON_NS5_DISABLED
    if (
        not enable_torch_compile
        or _COMPILED_MUON_NS5_DISABLED
        or device.type != "cuda"
        or not torch.cuda.is_available()
        or getattr(torch.version, "hip", None) is not None
        or not hasattr(torch, "compile")
    ):
        return _muon_ns5_cautious_batched_eager
    try:
        cap_major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        cap_major = 0
    if cap_major < 7:
        return _muon_ns5_cautious_batched_eager
    if _COMPILED_MUON_NS5_FN is None:
        if importlib.util.find_spec("triton") is None:
            _COMPILED_MUON_NS5_FN = _muon_ns5_cautious_batched_eager
        else:
            try:
                import triton  # noqa: F401
            except Exception:
                _COMPILED_MUON_NS5_FN = _muon_ns5_cautious_batched_eager
            else:
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                    try:
                        cur_lim = getattr(torch._dynamo.config, "cache_size_limit", 8)
                        if isinstance(cur_lim, int) and not isinstance(cur_lim, bool):
                            torch._dynamo.config.cache_size_limit = max(cur_lim, 32)
                    except Exception:
                        pass
                try:
                    _COMPILED_MUON_NS5_FN = torch.compile(
                        _muon_ns5_cautious_batched_eager, mode="default", dynamic=True
                    )
                except Exception:
                    _COMPILED_MUON_NS5_FN = _muon_ns5_cautious_batched_eager
    return _COMPILED_MUON_NS5_FN

# ---------------------------------------------------------------------------
# 1. Single-Backward O(1) Primary-Floored Stratified EMA-FAMO
# ---------------------------------------------------------------------------


class PrimaryFlooredEMAFAMO(nn.Module):
    """Single-backward O(1) multi-task balancer replacing 10-pass PerBranchEMAGradCapper.

    Maintains GPU buffers `ema_loss (K,)`, `ema_log_ratio (K,)`, `xi (K,)` with zero
    `.item()` / `.any()` host synchronizations. Enforces hard primary-task floor
    `w_0 >= primary_floor` (0.45) and scale-invariant normalization `L_k / ema_loss_k.detach()`.
    """

    def __init__(
        self,
        n_tasks: int = 4,
        *,
        primary_floor: float = 0.45,
        beta_loss: float = 0.98,
        beta_delta: float = 0.90,
        lr_xi: float = 0.025,
        gamma_xi: float = 1e-3,
        min_valid_count: int = 4,
    ) -> None:
        super().__init__()
        self.n_tasks = int(n_tasks)
        self.primary_floor = float(primary_floor)
        self.beta_loss = float(beta_loss)
        self.beta_delta = float(beta_delta)
        self.lr_xi = float(lr_xi)
        self.gamma_xi = float(gamma_xi)
        self.min_valid_count = float(min_valid_count)

        self.register_buffer("ema_loss", torch.ones(n_tasks, dtype=torch.float32))
        self.register_buffer("ema_log_ratio", torch.zeros(n_tasks, dtype=torch.float32))
        self.register_buffer("xi", torch.zeros(n_tasks, dtype=torch.float32))
        self.register_buffer("initialized", torch.zeros(n_tasks, dtype=torch.bool))

    def weights(self) -> torch.Tensor:
        """Compute current task weights w (K,) satisfying w_0 >= primary_floor and sum(w) == 1."""
        p = F.softmax(self.xi.float(), dim=-1)
        w = (1.0 - self.primary_floor) * p
        floor_vec = torch.zeros_like(w)
        floor_vec[0] = self.primary_floor
        return w + floor_vec

    def forward(
        self,
        losses: Sequence[torch.Tensor] | torch.Tensor,
        n_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Combine K non-negative scalar losses into a single scalar for ONE `.backward()` call.

        Args:
            losses: Sequence of K scalar tensors `[L0_rnla, L1_ndive_vtx, L2_cal_kin, L3_lcag_topo]`
                or `(K,)` tensor.
            n_valid: Optional `(K,)` valid sample counts per task; EMA/xi only updated where `>= 4`.
        """
        if isinstance(losses, torch.Tensor):
            loss_vec = losses.float()
        else:
            loss_vec = torch.stack([l.float() for l in losses], dim=0)
        dev = loss_vec.device
        finite_mask = torch.isfinite(loss_vec.detach())
        if n_valid is None:
            valid_mask = finite_mask
        else:
            valid_mask = (n_valid.to(device=dev, dtype=torch.float32) >= self.min_valid_count) & finite_mask

        with torch.no_grad():
            cur_det = torch.where(finite_mask, loss_vec.detach(), self.ema_loss.clamp_min(1e-4)).clamp_min(1e-4)
            prev_ema = self.ema_loss.clone()
            # Initialize on first valid step, then EMA update
            new_ema = torch.where(
                self.initialized,
                self.beta_loss * prev_ema + (1.0 - self.beta_loss) * cur_det,
                cur_det,
            )
            upd_ema = torch.where(valid_mask, new_ema, prev_ema)

            # Log improvement rate delta_k = log(prev_ema / new_ema)
            log_ratio = torch.log(prev_ema.clamp_min(1e-4) / upd_ema.clamp_min(1e-4)).clamp(-2.0, 2.0)
            new_delta = self.beta_delta * self.ema_log_ratio + (1.0 - self.beta_delta) * log_ratio
            upd_delta = torch.where(valid_mask & self.initialized, new_delta, self.ema_log_ratio)

            # Online exponentiated-gradient update of xi (zero autograd overhead)
            p = F.softmax(self.xi, dim=-1)
            mean_d = (p * upd_delta).sum()
            grad_xi = (1.0 - self.primary_floor) * p * (upd_delta - mean_d) + self.gamma_xi * self.xi
            # Update xi only on tasks that had valid finite samples
            new_xi = (self.xi - self.lr_xi * grad_xi).clamp(-4.0, 4.0)
            self.xi.copy_(torch.where(valid_mask, new_xi, self.xi))
            self.ema_loss.copy_(upd_ema)
            self.ema_log_ratio.copy_(upd_delta)
            self.initialized.copy_(self.initialized | valid_mask)

        w = self.weights().detach()
        scale = self.ema_loss.detach().clamp_min(1e-4)
        active = valid_mask.float()
        safe_loss_vec = torch.where(valid_mask, loss_vec, torch.zeros_like(loss_vec))
        total_loss = ((w / scale) * safe_loss_vec * active).sum()
        return total_loss, {
            "famo_weights": w,
            "famo_ema_loss": self.ema_loss.detach(),
            "famo_xi": self.xi.detach(),
        }

    def compute_weighted_loss(
        self,
        losses: Sequence[torch.Tensor] | torch.Tensor,
        n_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Read-only FAMO weighted loss for macro-batch gradient accumulation (does NOT mutate EMA/xi)."""
        loss_vec = losses.float() if isinstance(losses, torch.Tensor) else torch.stack([l.float() for l in losses], dim=0)
        dev = loss_vec.device
        finite_mask = torch.isfinite(loss_vec.detach())
        if n_valid is None:
            valid_mask = finite_mask
        else:
            valid_mask = (n_valid.to(device=dev, dtype=torch.float32) >= 1.0) & finite_mask
        w = self.weights().detach()
        cur_det = torch.where(finite_mask, loss_vec.detach(), self.ema_loss.clamp_min(1e-4)).clamp_min(1e-4)
        scale = torch.where(self.initialized, self.ema_loss.detach(), cur_det).clamp_min(1e-4)
        active = valid_mask.float()
        safe_loss_vec = torch.where(valid_mask, loss_vec, torch.zeros_like(loss_vec))
        total_loss = ((w / scale) * safe_loss_vec * active).sum()
        return total_loss, {
            "famo_weights": w,
            "famo_ema_loss": self.ema_loss.detach(),
            "famo_xi": self.xi.detach(),
        }

    @torch.no_grad()
    def update_from_macro_stats(
        self,
        loss_weighted_sum: torch.Tensor,  # (K,) sum_mb (L_k_mb * n_valid_k_mb)
        n_valid_sum: torch.Tensor,        # (K,) sum_mb (n_valid_k_mb)
    ) -> dict[str, torch.Tensor]:
        """Exact macro-batch sufficient-statistic FAMO state update (called strictly ONCE per opt step)."""
        n_v = n_valid_sum.to(device=self.ema_loss.device, dtype=torch.float32)
        macro_loss = loss_weighted_sum.to(device=self.ema_loss.device, dtype=torch.float32) / n_v.clamp_min(1.0)
        finite_mask = torch.isfinite(macro_loss)
        valid_mask = (n_v >= self.min_valid_count) & finite_mask

        cur_det = torch.where(finite_mask, macro_loss, self.ema_loss.clamp_min(1e-4)).clamp_min(1e-4)
        prev_ema = self.ema_loss.clone()
        new_ema = torch.where(
            self.initialized,
            self.beta_loss * prev_ema + (1.0 - self.beta_loss) * cur_det,
            cur_det,
        )
        upd_ema = torch.where(valid_mask, new_ema, prev_ema)
        log_ratio = torch.log(prev_ema.clamp_min(1e-4) / upd_ema.clamp_min(1e-4)).clamp(-2.0, 2.0)
        new_delta = self.beta_delta * self.ema_log_ratio + (1.0 - self.beta_delta) * log_ratio
        upd_delta = torch.where(valid_mask & self.initialized, new_delta, self.ema_log_ratio)

        p = F.softmax(self.xi, dim=-1)
        mean_d = (p * upd_delta).sum()
        grad_xi = (1.0 - self.primary_floor) * p * (upd_delta - mean_d) + self.gamma_xi * self.xi
        new_xi = (self.xi - self.lr_xi * grad_xi).clamp(-4.0, 4.0)
        self.xi.copy_(torch.where(valid_mask, new_xi, self.xi))
        self.ema_loss.copy_(upd_ema)
        self.ema_log_ratio.copy_(upd_delta)
        self.initialized.copy_(self.initialized | valid_mask)
        return {
            "famo_weights": self.weights().detach(),
            "famo_ema_loss": self.ema_loss.detach(),
            "famo_xi": self.xi.detach(),
        }


def student_t_vtx_nll_positive(
    pred_mm: torch.Tensor,
    scale_mm: torch.Tensor,
    target_mm: torch.Tensor,
    *,
    df: float = 3.0,
    min_scale_mm: float = 0.0025,
    regime_obs_id: torch.Tensor | None = None,
) -> torch.Tensor:
    """Strictly positive floorless Student-t(nu=3) vertex NLL with regime-referenced scale offset.

    Preserves exact undistorted Student-t NLL gradients everywhere (from `2.5 um` on silicon and
    `100 um` on scintillator up to `500 mm`) while stripping the artificial `+7.6` offset that
    downweighted `L1_vtx`. Uses regime-dependent reference scale `ref_s` & physical scale floor:
      - `Front30 (reg == 0)` & `Interm150 (reg == 1)`: `ref_s = 0.05 mm`, `s_min = min_scale_mm` (`2.5 um`)
      - `ScintOnly / InBore (reg in {2, 3})`: `ref_s = 2.0 mm`, `s_min = max(min_scale_mm, 0.10 mm)`
      - Fallback (`regime_obs_id is None`): `ref_s = 0.05 mm`, `s_min = min_scale_mm`
    With `+3.10` shift: `log(0.0025 / 0.05) + 3.10 = +0.1043 > 0.05` and
    `log(0.10 / 2.0) + 3.10 = +0.1043 > 0.05` (zero gradient clipping across all 4 regimes!).
    """
    dev = scale_mm.device
    if regime_obs_id is not None:
        reg = regime_obs_id.long().to(device=dev).clamp(0, 3)
        scint_min = max(float(min_scale_mm), 0.10)
        s_min_table = torch.tensor(
            [float(min_scale_mm), float(min_scale_mm), scint_min, scint_min],
            dtype=torch.float32,
            device=dev,
        )
        s_min = s_min_table[reg].unsqueeze(-1)
        s = torch.clamp(scale_mm.float(), min=s_min, max=torch.full_like(s_min, 500.0))
        ref_table = torch.tensor([0.05, 0.05, 2.0, 2.0], dtype=torch.float32, device=dev)
        log_ref: torch.Tensor | float = torch.log(ref_table[reg])
    else:
        s = scale_mm.float().clamp(min_scale_mm, 500.0)
        log_ref = math.log(0.05)
    z = (pred_mm.float() - target_mm.float()) / s
    nll_raw = (0.5 * (df + 1.0) * torch.log1p((z * z) / df) + torch.log(s)).mean(dim=-1)
    return (nll_raw - log_ref + 3.10).clamp_min(0.05)


# ---------------------------------------------------------------------------
# 2. Hybrid Muon (Moonlight RMS Scaling) + AdamW (LLRD=0.85)
# ---------------------------------------------------------------------------

MUON_EXCLUDED_SUBSTRINGS: tuple[str, ...] = (
    "embed",
    "stem",
    "logits7",
    "logits10",
    "proc5",
    "charm",
    "pv_head",
    "sv_head",
    "sv_scale_head",
    "sv_blend_scale_head",
    "tail_head",
    "tail_delta",
    "lora",
    "sophon44",
    "kink_head",
    "energy_head",
    "mu_iso_aux_head",
    "cal_phys_aux_head",
    "trk_origin_head",
    "trk_is_mu_head",
    "w_phys_head",
    "w_phys_dens_head",
)


def newton_schulz_orthogonalize_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz polar-factor orthogonalization (Jordan 2024; Moonlight 2025).

    Supports both single 2D `(m, n)` matrices and batched 3D `(K, m, n)` same-shape buckets.
    Uses hardware-native BF16 TensorCores on sm_80+ CUDA devices (matching Jordan 2024 / Moonlight
    2025), and exact FP32 on Turing T4 (`sm_75`), ROCm, and CPU.
    """
    a, b, c = 3.4445, -4.7750, 2.0315
    dev = g.device
    use_bf16 = False
    if dev.type == "cuda" and getattr(torch.version, "hip", None) is None:
        try:
            use_bf16 = bool(torch.cuda.is_bf16_supported(including_emulation=False))
        except TypeError:
            use_bf16 = torch.cuda.get_device_capability(dev)[0] >= 8
    work_dtype = torch.bfloat16 if use_bf16 else torch.float32

    # Normalize in FP32 BEFORE casting to work_dtype (prevents BF16 underflow on small-norm grads)
    x_fp32 = g.float()
    transposed = x_fp32.shape[-2] > x_fp32.shape[-1]
    if transposed:
        x_fp32 = x_fp32.transpose(-2, -1)
    norms = torch.linalg.vector_norm(x_fp32, dim=(-2, -1), keepdim=True)
    x = (x_fp32 / (norms + eps)).to(dtype=work_dtype)
    is_batched = x.ndim == 3
    for _ in range(int(steps)):
        a_mat = torch.bmm(x, x.transpose(-2, -1)) if is_batched else (x @ x.transpose(-2, -1))
        a2_mat = torch.bmm(a_mat, a_mat) if is_batched else (a_mat @ a_mat)
        b_mat = b * a_mat + c * a2_mat
        x = a * x + (torch.bmm(b_mat, x) if is_batched else (b_mat @ x))
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(dtype=g.dtype)


def _infer_llrd_depth(name: str) -> int:
    """Infer shallow->deep layer depth index for gentle LLRD=0.85 using token-boundary matching
    (fixes `"ple" in "triplet"` mis-routing `triplet_gnn` to depth=0 -> now exact depth=3!).
    """
    lower = name.lower()
    first_tok = lower.split(".", 1)[0]
    tokens = set(re.split(r"[._]", lower))
    if (
        first_tok in ("heads", "head", "top_tail_blocks", "tail_head", "delta_head", "aux_proj", "aux_norm")
        or first_tok.startswith("tail_")
        or bool(tokens & {"heads", "ple", "moe", "tail", "logits7", "logits10", "proc5", "charm", "sophon44"})
        or any(
            k in lower
            for k in (
                "proj_logits",
                "proj_proc",
                "proj_charm",
                "tail_",
                "mu_iso_aux_head",
                "cal_phys_aux_head",
                "w_phys_dens_head",
            )
        )
    ):
        return 0
    if bool(tokens & {"topo", "topodecay", "lcag", "fastmtt", "fmpe"}) or any(
        k in lower for k in ("topodecay", "fastmtt", "taushell")
    ):
        return 1
    if bool(tokens & {"fusion", "uot", "surprise", "lupi", "varsurprise"}) or "varsurprise" in lower:
        return 2
    if bool(tokens & {"ndive", "billoir", "triplet", "kalman", "ipt", "nexus", "hydra", "ptv3"}) or any(
        k in lower for k in ("ndive", "triplet", "kalman", "nexus", "hydra")
    ):
        return 3
    return 4


class HybridMuonAdamW(torch.optim.Optimizer):
    """Unified Hybrid Muon (2D hidden matrices) + AdamW (1D/embeddings/heads/LoRA with LLRD=0.85).

    Muon applies 5-step Newton-Schulz orthogonalization with Moonlight RMS-consistent scaling
    `0.2 * sqrt(max(m, n))` aligning its LR (`2.0e-3`) directly to AdamW scale (`1.5e-3`).
    Zero `.item()`/`.any()` host syncs inside `step()`.
    """

    def __init__(
        self,
        named_parameters: Iterable[tuple[str, nn.Parameter]],
        *,
        muon_lr: float = 2.0e-3,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        muon_weight_decay: float = 3.0e-4,
        adamw_lr: float = 1.5e-3,
        adamw_betas: tuple[float, float] = (0.9, 0.98),
        adamw_eps: float = 1e-8,
        adamw_weight_decay: float = 2.0e-4,
        llrd_decay: float = 0.85,
        cal_desat_lr_mult: float = 0.25,
        use_muon: bool = True,
        enable_cautious_muon: bool = False,
        enable_torch_compile: bool = False,
    ) -> None:
        muon_params: list[nn.Parameter] = []
        adamw_groups: dict[tuple[float, float], list[nn.Parameter]] = {}

        for name, p in named_parameters:
            if not p.requires_grad:
                continue
            lname = name.lower()
            is_muon_cand = (
                use_muon
                and p.ndim == 2
                and min(p.shape) >= 64
                and not any(k in lname for k in MUON_EXCLUDED_SUBSTRINGS)
            )
            if is_muon_cand:
                muon_params.append(p)
            else:
                depth = _infer_llrd_depth(name)
                lr_mult = llrd_decay ** depth
                if "desat" in lname or "dampe" in lname:
                    lr_mult *= cal_desat_lr_mult
                wd = 0.0 if (p.ndim < 2 or "norm" in lname or "bias" in lname) else adamw_weight_decay
                key = (round(adamw_lr * lr_mult, 10), wd)
                adamw_groups.setdefault(key, []).append(p)

        param_groups: list[dict[str, Any]] = []
        if muon_params:
            param_groups.append(
                {
                    "params": muon_params,
                    "group_type": "muon",
                    "lr": float(muon_lr),
                    "momentum": float(muon_momentum),
                    "ns_steps": int(muon_ns_steps),
                    "weight_decay": float(muon_weight_decay),
                    "cautious": bool(enable_cautious_muon),
                }
            )
        for (lr_val, wd_val), plist in adamw_groups.items():
            param_groups.append(
                {
                    "params": plist,
                    "group_type": "adamw",
                    "lr": float(lr_val),
                    "betas": adamw_betas,
                    "eps": float(adamw_eps),
                    "weight_decay": float(wd_val),
                }
            )

        if not param_groups:
            # Handle edge case of optimizer constructed on zero trainable params
            param_groups.append({"params": [], "group_type": "adamw", "lr": float(adamw_lr), "betas": adamw_betas, "eps": float(adamw_eps), "weight_decay": 0.0})

        super().__init__(param_groups, {})
        self.enable_torch_compile: bool = bool(enable_torch_compile)
        self._compiled_muon_failed: bool = False
        self._muon_bucket_cache: dict[Any, Any] = {}

    def _run_muon_ns5(
        self,
        dev: torch.device,
        u_stack: torch.Tensor,
        g_stack: torch.Tensor | None,
        elem_cnt: torch.Tensor | None,
        rms_t: torch.Tensor | None,
        ns_steps: int,
        cautious: bool,
        use_bf16: bool,
    ) -> torch.Tensor:
        global _COMPILED_MUON_NS5_DISABLED
        use_comp = self.enable_torch_compile and (not self._compiled_muon_failed) and (not _COMPILED_MUON_NS5_DISABLED)
        runner = _get_muon_ns5_runner(dev, enable_torch_compile=use_comp)
        if runner is _muon_ns5_cautious_batched_eager:
            return _muon_ns5_cautious_batched_eager(u_stack, g_stack, elem_cnt, rms_t, ns_steps, cautious, use_bf16)
        try:
            return runner(u_stack, g_stack, elem_cnt, rms_t, ns_steps, cautious, use_bf16)
        except Exception as exc:
            _COMPILED_MUON_NS5_DISABLED = True
            self._compiled_muon_failed = True
            warnings.warn(
                f"Compiled Muon NS5 execution failed ({exc}); permanently falling back to eager Muon NS5.",
                RuntimeWarning,
                stacklevel=2,
            )
            return _muon_ns5_cautious_batched_eager(u_stack, g_stack, elem_cnt, rms_t, ns_steps, cautious, use_bf16)

    @torch.no_grad()
    def step(self, closure: Any = None) -> torch.Tensor | None:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            gtype = group["group_type"]
            lr = group["lr"]
            wd = group["weight_decay"]

            if gtype == "muon":
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                # Collect active Muon params and batch same-(device, shape, dtype) buckets into
                # vectorized `_foreach_*` momentum/WD/step + batched Newton-Schulz GEMMs!
                active_params: list[nn.Parameter] = []
                active_grads: list[torch.Tensor] = []
                active_bufs: list[torch.Tensor] = []
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "momentum_buffer" not in st:
                        st["momentum_buffer"] = torch.zeros_like(g)
                    elif st["momentum_buffer"].device != g.device or st["momentum_buffer"].dtype != g.dtype:
                        st["momentum_buffer"] = st["momentum_buffer"].to(device=g.device, dtype=g.dtype)
                    active_params.append(p)
                    active_grads.append(g)
                    active_bufs.append(st["momentum_buffer"])

                if not active_params:
                    continue

                # Group by (device, dtype) for safe `_foreach_*` momentum & Nesterov lookahead
                dev_dtype_groups: dict[tuple[torch.device, torch.dtype], list[int]] = {}
                for idx_i, (p, g) in enumerate(zip(active_params, active_grads)):
                    dev_dtype_groups.setdefault((g.device, g.dtype), []).append(idx_i)

                u_tensors: list[torch.Tensor | None] = [None] * len(active_params)
                for idxs in dev_dtype_groups.values():
                    b_sub = [active_bufs[i] for i in idxs]
                    g_sub = [active_grads[i] for i in idxs]
                    torch._foreach_mul_(b_sub, beta)
                    torch._foreach_add_(b_sub, g_sub)
                    u_sub = torch._foreach_add(g_sub, b_sub, alpha=beta)
                    for i, u_t in zip(idxs, u_sub):
                        u_tensors[i] = u_t

                # Tight-bucket Muon NS5 (Gen7.1-Ultra):
                # - High-multiplicity exact shapes (`count >= 3`) run unpadded (zero FLOP bloat).
                # - Singleton/tail shapes (`count < 3`) zero-pad into <=3 canonical (r <= c) tight bands
                #   (0-ULP exact NS5 algebra; Cautious Muon denominator divides by exact active `m*n`!).
                cautious = bool(group.get("cautious", False))
                dd_buckets: dict[tuple[torch.device, torch.dtype, torch.dtype], list[int]] = {}
                for idx_i, (p, g) in enumerate(zip(active_params, active_grads)):
                    dd_buckets.setdefault((p.device, p.dtype, g.dtype), []).append(idx_i)

                for (dev, p_dtype, g_dtype), sub_idxs in dd_buckets.items():
                    cache_key = (
                        id(group),
                        dev,
                        p_dtype,
                        g_dtype,
                        cautious,
                        tuple(sub_idxs),
                        tuple((id(active_params[i]), tuple(active_params[i].shape)) for i in sub_idxs),
                    )
                    plan = self._muon_bucket_cache.get(cache_key)
                    if plan is None:
                        shape_counts: dict[tuple[int, int], list[int]] = {}
                        for i in sub_idxs:
                            shp = (int(active_params[i].shape[0]), int(active_params[i].shape[1]))
                            shape_counts.setdefault(shp, []).append(i)

                        exact_entries: list[tuple[tuple[int, int], list[int], float]] = []
                        pad_bands: dict[int, list[int]] = {}
                        for shp, idxs_s in shape_counts.items():
                            if len(idxs_s) >= 3:
                                exact_entries.append((shp, idxs_s, 0.2 * math.sqrt(max(shp[0], shp[1]))))
                            else:
                                r_s, c_s = min(shp[0], shp[1]), max(shp[0], shp[1])
                                bid = len(_MUON_PAD_BANDS)
                                for bi, (br_lim, bc_lim) in enumerate(_MUON_PAD_BANDS):
                                    if r_s <= br_lim and c_s <= bc_lim:
                                        bid = bi
                                        break
                                pad_bands.setdefault(bid, []).extend(idxs_s)

                        padded_entries: list[tuple[int, int, list[int], torch.Tensor, torch.Tensor]] = []
                        for idxs_b in pad_bands.values():
                            br = max(min(int(active_params[i].shape[0]), int(active_params[i].shape[1])) for i in idxs_b)
                            bc = max(max(int(active_params[i].shape[0]), int(active_params[i].shape[1])) for i in idxs_b)
                            ec_t = torch.tensor(
                                [float(active_params[i].shape[0] * active_params[i].shape[1]) for i in idxs_b],
                                dtype=torch.float32,
                                device=dev,
                            ).view(len(idxs_b), 1, 1)
                            rms_t = torch.tensor(
                                [0.2 * math.sqrt(max(int(active_params[i].shape[0]), int(active_params[i].shape[1]))) for i in idxs_b],
                                dtype=p_dtype,
                                device=dev,
                            ).view(len(idxs_b), 1, 1)
                            padded_entries.append((br, bc, idxs_b, ec_t, rms_t))

                        plan = (exact_entries, padded_entries)
                        if len(self._muon_bucket_cache) > 16:
                            self._muon_bucket_cache.clear()
                        self._muon_bucket_cache[cache_key] = plan

                    exact_entries, padded_entries = plan
                    use_bf16 = _device_supports_native_bf16(dev)

                    # 1. Exact high-multiplicity buckets (zero padding overhead)
                    for shp, idxs_e, rms_scale in exact_entries:
                        p_bkt = [active_params[i] for i in idxs_e]
                        u_stack = torch.stack([u_tensors[i].to(dtype=p_dtype) for i in idxs_e], dim=0)  # type: ignore[union-attr]
                        g_stack = (
                            torch.stack([active_grads[i].to(dtype=p_dtype) for i in idxs_e], dim=0)
                            if cautious
                            else None
                        )
                        orth_stack = self._run_muon_ns5(dev, u_stack, g_stack, None, None, ns_steps, cautious, use_bf16)
                        orth_list = list(orth_stack.unbind(dim=0))
                        if wd != 0.0:
                            torch._foreach_mul_(p_bkt, 1.0 - lr * wd)
                        torch._foreach_add_(p_bkt, orth_list, alpha=-lr * rms_scale)

                    # 2. Tight zero-padded buckets (<=3 bands for all singleton/tail shapes)
                    for br, bc, idxs_p, ec_t, rms_t in padded_entries:
                        k_b = len(idxs_p)
                        p_bkt = [active_params[i] for i in idxs_p]
                        if k_b == 1:
                            i0 = idxs_p[0]
                            u0 = u_tensors[i0].to(dtype=p_dtype).unsqueeze(0)  # type: ignore[union-attr]
                            g0 = active_grads[i0].to(dtype=p_dtype).unsqueeze(0) if cautious else None
                            o0 = self._run_muon_ns5(dev, u0, g0, ec_t, rms_t, ns_steps, cautious, use_bf16).squeeze(0)
                            orth_list = [o0]
                        else:
                            u_buf = torch.zeros((k_b, br, bc), dtype=p_dtype, device=dev)
                            g_buf = torch.zeros((k_b, br, bc), dtype=p_dtype, device=dev) if cautious else None
                            for pos, i in enumerate(idxs_p):
                                ui = u_tensors[i].to(dtype=p_dtype)  # type: ignore[union-attr]
                                m_i, n_i = int(ui.shape[0]), int(ui.shape[1])
                                if m_i > n_i:
                                    u_buf[pos, :n_i, :m_i].copy_(ui.transpose(0, 1))
                                    if g_buf is not None:
                                        g_buf[pos, :n_i, :m_i].copy_(active_grads[i].to(dtype=p_dtype).transpose(0, 1))
                                else:
                                    u_buf[pos, :m_i, :n_i].copy_(ui)
                                    if g_buf is not None:
                                        g_buf[pos, :m_i, :n_i].copy_(active_grads[i].to(dtype=p_dtype))
                            orth_b = self._run_muon_ns5(dev, u_buf, g_buf, ec_t, rms_t, ns_steps, cautious, use_bf16)
                            orth_list = []
                            for pos, i in enumerate(idxs_p):
                                m_i, n_i = int(active_params[i].shape[0]), int(active_params[i].shape[1])
                                if m_i > n_i:
                                    orth_list.append(orth_b[pos, :n_i, :m_i].transpose(0, 1).contiguous())
                                else:
                                    orth_list.append(orth_b[pos, :m_i, :n_i].contiguous())
                        if wd != 0.0:
                            torch._foreach_mul_(p_bkt, 1.0 - lr * wd)
                        torch._foreach_add_(p_bkt, orth_list, alpha=-lr)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                # Gen7.1-Ultra: `fused=True` single-kernel CUDA AdamW on non-ROCm CUDA (12 kernels vs 186!),
                # with exact `foreach=True` fallback on CPU / ROCm 2.3.1 / unsupported dtypes!
                is_non_rocm = getattr(torch.version, "hip", None) is None
                fused_by_dev: dict[
                    tuple[torch.device, torch.dtype],
                    tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
                ] = {}
                fe_params: list[torch.Tensor] = []
                fe_grads: list[torch.Tensor] = []
                fe_exp_avgs: list[torch.Tensor] = []
                fe_exp_avg_sqs: list[torch.Tensor] = []
                fe_state_steps: list[torch.Tensor] = []
                fallback_params: list[nn.Parameter] = []

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    has_exp_state = "exp_avg" in st and "exp_avg_sq" in st
                    strides_match = (p.stride() == g.stride()) and (
                        (not has_exp_state)
                        or (
                            st["exp_avg"].stride() == p.stride()
                            and st["exp_avg_sq"].stride() == p.stride()
                        )
                    )
                    can_fuse = (
                        _ADAMW_SUPPORTS_FUSED
                        and is_non_rocm
                        and p.device.type == "cuda"
                        and not p.is_complex()
                        and not g.is_sparse
                        and g.device == p.device
                        and p.dtype == g.dtype
                        and p.dtype in (torch.float32, torch.bfloat16, torch.float16)
                        and strides_match
                    )
                    if "step" not in st:
                        st["step"] = torch.tensor(
                            0.0, dtype=torch.float32, device=(p.device if can_fuse else torch.device("cpu"))
                        )
                        st["exp_avg"] = torch.zeros_like(p)
                        st["exp_avg_sq"] = torch.zeros_like(p)
                    elif not isinstance(st["step"], torch.Tensor):
                        st["step"] = torch.tensor(
                            float(st["step"]),
                            dtype=torch.float32,
                            device=(p.device if can_fuse else torch.device("cpu")),
                        )
                    elif can_fuse:
                        if st["step"].device != p.device or st["step"].dtype != torch.float32 or st["step"].ndim != 0:
                            st["step"] = st["step"].detach().reshape(-1)[0].to(device=p.device, dtype=torch.float32)
                    elif (
                        st["step"].device.type != "cpu"
                        or st["step"].dtype != torch.float32
                        or st["step"].ndim != 0
                    ):
                        st["step"] = torch.tensor(float(st["step"].detach().reshape(-1)[0].item()), dtype=torch.float32)

                    if (
                        p.is_complex()
                        or g.is_sparse
                        or g.device != p.device
                        or p.dtype != g.dtype
                        or st["exp_avg"].device != p.device
                        or st["exp_avg"].dtype != p.dtype
                        or st["exp_avg_sq"].device != p.device
                        or st["exp_avg_sq"].dtype != p.dtype
                    ):
                        fallback_params.append(p)
                    elif can_fuse:
                        bkt = fused_by_dev.setdefault((p.device, p.dtype), ([], [], [], [], []))
                        bkt[0].append(p)
                        bkt[1].append(g)
                        bkt[2].append(st["exp_avg"])
                        bkt[3].append(st["exp_avg_sq"])
                        bkt[4].append(st["step"])
                    else:
                        fe_params.append(p)
                        fe_grads.append(g)
                        fe_exp_avgs.append(st["exp_avg"])
                        fe_exp_avg_sqs.append(st["exp_avg_sq"])
                        fe_state_steps.append(st["step"])

                for fp_l, fg_l, fm_l, fv_l, fs_l in fused_by_dev.values():
                    _opt_functional.adamw(
                        fp_l,
                        fg_l,
                        fm_l,
                        fv_l,
                        [],
                        fs_l,
                        amsgrad=False,
                        beta1=beta1,
                        beta2=beta2,
                        lr=lr,
                        weight_decay=wd,
                        eps=eps,
                        maximize=False,
                        foreach=False,
                        capturable=False,
                        differentiable=False,
                        fused=True,
                        grad_scale=None,
                        found_inf=None,
                    )

                if fe_params:
                    _opt_functional.adamw(
                        fe_params,
                        fe_grads,
                        fe_exp_avgs,
                        fe_exp_avg_sqs,
                        [],
                        fe_state_steps,
                        amsgrad=False,
                        beta1=beta1,
                        beta2=beta2,
                        lr=lr,
                        weight_decay=wd,
                        eps=eps,
                        maximize=False,
                        foreach=True,
                        capturable=False,
                        differentiable=False,
                    )

                for p in fallback_params:
                    g = p.grad
                    if g is None:
                        continue
                    st = self.state[p]
                    st["step"] = st["step"] + 1.0
                    t = int(st["step"].item())
                    m = st["exp_avg"]
                    v = st["exp_avg_sq"]
                    m.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    v.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    step_size = lr / bc1
                    denom = (v.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(m, denom, value=-step_size)
        return loss


# ---------------------------------------------------------------------------
# 3. Warmup-Stable-Decay (WSD) Scheduler & Late-Stage Physics-SAM
# ---------------------------------------------------------------------------


class WSDScheduler:
    """Warmup-Stable-Decay learning rate scheduler supporting resumable stable-ckpt branching."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        total_steps: int,
        warmup_frac: float = 0.05,
        stable_frac: float = 0.75,
        min_lr_ratio: float = 0.02,
        decay_shape: str = "cosine_to_0p02",
    ) -> None:
        self.optimizer = optimizer
        self.total_steps = max(1, int(total_steps))
        self.warmup_steps = max(1, int(round(self.total_steps * float(warmup_frac))))
        self.decay_start_step = int(round(self.total_steps * float(warmup_frac + stable_frac)))
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_shape = decay_shape
        self.base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
        self.last_step = 0

    def lr_multiplier(self, step: int) -> float:
        if step < self.warmup_steps:
            return max(1e-3, float(step + 1) / float(self.warmup_steps))
        if step < self.decay_start_step:
            return 1.0
        decay_len = max(1, self.total_steps - self.decay_start_step)
        prog = min(1.0, max(0.0, float(step - self.decay_start_step) / float(decay_len)))
        if self.decay_shape == "sqrt":
            mult = 1.0 - math.sqrt(prog) * (1.0 - self.min_lr_ratio)
        else:
            mult = self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * prog))
        return max(self.min_lr_ratio, mult)

    def step(self, step_idx: int | None = None) -> float:
        s = self.last_step if step_idx is None else int(step_idx)
        mult = self.lr_multiplier(s)
        for base_lr, group in zip(self.base_lrs, self.optimizer.param_groups):
            group["lr"] = base_lr * mult
        self.last_step = s + 1
        return mult

    def state_dict(self) -> dict[str, Any]:
        return {
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "decay_start_step": self.decay_start_step,
            "min_lr_ratio": self.min_lr_ratio,
            "decay_shape": self.decay_shape,
            "base_lrs": list(self.base_lrs),
            "last_step": self.last_step,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.total_steps = int(state["total_steps"])
        self.warmup_steps = int(state["warmup_steps"])
        self.decay_start_step = int(state["decay_start_step"])
        self.min_lr_ratio = float(state["min_lr_ratio"])
        self.decay_shape = str(state["decay_shape"])
        self.base_lrs = [float(x) for x in state["base_lrs"]]
        self.last_step = int(state["last_step"])


class PhysicsSAM:
    """Late-stage sharpness-aware perturbation wrapper (`sam_start_frac=0.85`, `rho=0.05`).

    Zero `.item()` host synchronizations during perturbation.
    """

    def __init__(self, optimizer: torch.optim.Optimizer, *, rho: float = 0.05, eps: float = 1e-12) -> None:
        self.optimizer = optimizer
        self.rho = float(rho)
        self.eps = float(eps)
        self._saved_eps: dict[int, torch.Tensor] = {}

    @torch.no_grad()
    def first_step(self) -> None:
        norms = [
            p.grad.detach().float().norm(p=2)
            for g in self.optimizer.param_groups
            for p in g["params"]
            if p.grad is not None
        ]
        if not norms:
            return
        total_norm = torch.stack(norms).norm(p=2)
        # Zero-sync non-finite guard: if FP16 GradScaler step 1 overflowed, apply 0 perturbation
        # (never corrupt weights with NaN/Inf; also guard elementwise since 0.0 * inf == nan!).
        scale = torch.where(
            torch.isfinite(total_norm),
            self.rho / (total_norm + self.eps),
            torch.zeros_like(total_norm),
        )
        self._saved_eps.clear()
        for g in self.optimizer.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                g_det = p.grad.detach()
                e_w = torch.where(
                    torch.isfinite(g_det),
                    g_det * scale.to(p.dtype),
                    torch.zeros_like(p),
                )
                p.add_(e_w)
                self._saved_eps[id(p)] = e_w

    @torch.no_grad()
    def restore_weights(self) -> None:
        """Restore unperturbed weights `w = (w + e_w) - e_w` without calling `optimizer.step()`."""
        for g in self.optimizer.param_groups:
            for p in g["params"]:
                e_w = self._saved_eps.get(id(p))
                if e_w is not None:
                    p.sub_(e_w)
        self._saved_eps.clear()

    @torch.no_grad()
    def second_step(self) -> None:
        self.restore_weights()
        self.optimizer.step()


# ---------------------------------------------------------------------------
# 4. Pretraining & Geometry Regularization Losses (Phase-0C & Phase-1)
# ---------------------------------------------------------------------------


class DINOv3GramAnchorLoss(nn.Module):
    """DINOv3 second-order local Gram relation anchor (applied ONLY to pre-fusion local tokens)."""

    def forward(
        self,
        feat_student: torch.Tensor,
        feat_teacher: torch.Tensor,
        token_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            feat_student: (B, N, D) current fine-tuned local tokens (`F_si` or `st_h`).
            feat_teacher: (B, N, D) frozen Phase-0C teacher local tokens.
            token_mask: Optional (B, N) bool valid mask.
        """
        dev = feat_student.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            fs = F.normalize(feat_student.float(), dim=-1, eps=1e-6)
            ft = F.normalize(feat_teacher.detach().float(), dim=-1, eps=1e-6)
            gs = torch.matmul(fs, fs.transpose(1, 2))
            gt = torch.matmul(ft, ft.transpose(1, 2))
            diff2 = (gs - gt).pow(2)
            if token_mask is not None:
                m = token_mask.float()
                pm = m[:, :, None] * m[:, None, :]
                return (diff2 * pm).sum() / pm.sum().clamp_min(1.0)
            return diff2.mean()


class RegimeSIGRegLoss(nn.Module):
    """O(D) closed-form Epps-Pulley isotropic Gaussian regularizer computed independently per regime.

    Evaluates exact analytical Gaussian-weighted characteristic function discrepancy along
    K=64 random unit directions u_k in S^{D-1} for every regime r with B_r >= min_regime_batch.
    Zero numerical quadrature, zero `.item()` / `.any()` host syncs.
    """

    def __init__(
        self,
        n_directions: int = 64,
        min_regime_batch: int = 8,
        scale_by_n: bool = False,
    ) -> None:
        super().__init__()
        self.n_directions = int(n_directions)
        self.min_regime_batch = int(min_regime_batch)
        self.scale_by_n = bool(scale_by_n)

    def _epps_pulley_1d(self, proj: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        """Closed-form Epps-Pulley loss for masked batch projections `proj (B, K)`, `mask_f (B,)`."""
        n_eff = mask_f.sum().clamp_min(1.0)
        # Standardize masked samples to zero mean / unit variance? No: SIGReg drives the
        # raw projected distribution directly toward N(0, 1) (both mean=0 and var=1)!
        # Pairwise difference (B, B, K)
        diff = proj[:, None, :] - proj[None, :, :]
        pair_m = mask_f[:, None] * mask_f[None, :]  # (B, B)
        t1 = (torch.exp(-0.5 * diff.pow(2)) * pair_m.unsqueeze(-1)).sum(dim=(0, 1)) / (n_eff * n_eff)
        t2 = (torch.exp(-0.25 * proj.pow(2)) * mask_f.unsqueeze(-1)).sum(dim=0) * (2.0 / (math.sqrt(2.0) * n_eff))
        t3 = 1.0 / math.sqrt(3.0)
        ep = (t1 - t2 + t3).clamp_min(0.0).mean()
        if self.scale_by_n:
            ep = ep * n_eff
        return ep

    def forward(
        self,
        embeddings: torch.Tensor,
        regime_obs_id: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = embeddings.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            z = embeddings.float()  # (B, D)
            bsz, dim = z.shape
            u = F.normalize(torch.randn((dim, self.n_directions), dtype=torch.float32, device=dev), dim=0, eps=1e-6)
            proj = torch.matmul(z, u)  # (B, K)

            if regime_obs_id is None:
                m_all = torch.ones((bsz,), dtype=torch.float32, device=dev)
                return self._epps_pulley_1d(proj, m_all)

            reg = regime_obs_id.long().to(dev)
            total = torch.zeros((), dtype=torch.float32, device=dev)
            active_regimes = torch.zeros((), dtype=torch.float32, device=dev)
            for r in range(4):
                mr = (reg == r).float()
                cnt = mr.sum()
                use_r = (cnt >= float(self.min_regime_batch)).float()
                ep_r = self._epps_pulley_1d(proj, mr)
                total = total + use_r * ep_r
                active_regimes = active_regimes + use_r
            # Fallback to global batch when micro-batch has < min_regime_batch in every regime
            global_ep = self._epps_pulley_1d(proj, torch.ones((bsz,), dtype=torch.float32, device=dev))
            return torch.where(active_regimes > 0.5, total / active_regimes.clamp_min(1.0), global_ep)


class VICRegStdCovLoss(nn.Module):
    """FP32 VICReg per-dimension std hinge + off-diagonal covariance decorrelation + mean-zero anchor.

    Blocks dimensional collapse and rank-1 radial norm spikes across both global event embeddings
    and local token sets. Zero host syncs; returns exact zeros safely when effective `N < 2`.
    """

    def __init__(self, gamma: float = 1.0, eps: float = 1e-4) -> None:
        super().__init__()
        self.gamma = float(gamma)
        self.eps = float(eps)

    def forward(
        self,
        z: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        dev = z.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            zf = z.float().reshape(-1, int(z.shape[-1]))
            n_tot, dim = int(zf.shape[0]), int(zf.shape[1])
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            if n_tot < 2 or dim == 0:
                return zero, zero, zero

            if mask is not None:
                mf = mask.to(device=dev, dtype=torch.float32).reshape(-1)
                n_eff = mf.sum()
                valid_gate = (n_eff >= 2.0).float()
                n_safe = n_eff.clamp_min(2.0)
                w = mf.unsqueeze(-1)
                mean = (zf * w).sum(dim=0, keepdim=True) / n_safe
                zc = (zf - mean) * w
                var = zc.pow(2).sum(dim=0) / (n_safe - 1.0)
                cov = (zc.transpose(0, 1) @ zc) / (n_safe - 1.0)
            else:
                valid_gate = torch.ones((), dtype=torch.float32, device=dev)
                mean = zf.mean(dim=0, keepdim=True)
                zc = zf - mean
                var = zc.pow(2).sum(dim=0) / float(n_tot - 1)
                cov = (zc.transpose(0, 1) @ zc) / float(n_tot - 1)

            std = torch.sqrt(var.clamp_min(0.0) + self.eps)
            l_var = F.relu(self.gamma - std).mean()
            if dim > 1:
                eye = torch.eye(dim, dtype=torch.float32, device=dev)
                off_diag = cov * (1.0 - eye)
                l_cov = off_diag.pow(2).sum() / float(dim)
            else:
                l_cov = zero
            l_mean = mean.pow(2).mean()
            return l_var * valid_gate, l_cov * valid_gate, l_mean * valid_gate


class KoLeoLoss(nn.Module):
    """FP32 DINOv2 KoLeo nearest-neighbor hyperspherical uniform-spread regularizer.

    Computes `-mean(log(min_{j != i} ||z_hat_i - z_hat_j||_2 + eps))`. Zero host syncs;
    returns exact 0.0 when `B < 2`.
    """

    def __init__(self, eps: float = 1e-4) -> None:
        super().__init__()
        self.eps = float(eps)

    def forward(
        self,
        z: torch.Tensor,
        keys: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = z.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            zf = z.float().reshape(-1, int(z.shape[-1]))
            bsz = int(zf.shape[0])
            if bsz == 0:
                return torch.zeros((), dtype=torch.float32, device=dev)
            if keys is not None and int(keys.shape[0]) > 0:
                kf = keys.detach().float().reshape(-1, int(zf.shape[-1]))
                zn = F.normalize(zf, dim=-1, eps=1e-6)
                kn = torch.cat([zn, F.normalize(kf, dim=-1, eps=1e-6)], dim=0)
                dots = torch.matmul(zn, kn.transpose(0, 1))
                self_mask = torch.zeros_like(dots, dtype=torch.bool)
                self_mask[:, :bsz] = torch.eye(bsz, dtype=torch.bool, device=dev)
                dots = dots.masked_fill(self_mask, -2.0)
                nn_idx = dots.argmax(dim=-1)
                nn_dist = torch.sqrt((zn - kn[nn_idx]).pow(2).sum(dim=-1).clamp_min(0.0) + 1e-8)
                return -torch.log(nn_dist + self.eps).mean()
            if bsz < 2:
                return torch.zeros((), dtype=torch.float32, device=dev)
            zn = F.normalize(zf, dim=-1, eps=1e-6)
            dots = torch.matmul(zn, zn.transpose(0, 1))
            dots = dots.masked_fill(torch.eye(bsz, dtype=torch.bool, device=dev), -2.0)
            nn_idx = dots.argmax(dim=-1)
            nn_dist = torch.sqrt((zn - zn[nn_idx]).pow(2).sum(dim=-1).clamp_min(0.0) + 1e-8)
            return -torch.log(nn_dist + self.eps).mean()


class TobitCensoredLoss(nn.Module):
    """Exact Tobit right-censored Gaussian NLL for saturated calorimeter bars (PE >= 13,800)."""

    def __init__(self, pe_sat_threshold: float = 13800.0, min_sigma: float = 0.05) -> None:
        super().__init__()
        self.pe_sat_threshold = float(pe_sat_threshold)
        self.y_thr = math.log1p(self.pe_sat_threshold)
        self.min_sigma = float(min_sigma)

    def forward(
        self,
        mu_pred: torch.Tensor,
        log_sigma_pred: torch.Tensor,
        pe_sat_obs: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        dev = mu_pred.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mu = mu_pred.float()
            sigma = (F.softplus(log_sigma_pred.float()) + self.min_sigma).clamp(self.min_sigma, 10.0)
            pe = pe_sat_obs.float().clamp_min(0.0)
            y = torch.log1p(pe)

            is_censored = pe >= self.pe_sat_threshold
            # Exact uncensored Gaussian NLL including +0.5*log(2*pi) normalization constant
            nll_unc = 0.5 * ((y - mu) / sigma).pow(2) + torch.log(sigma) + 0.5 * math.log(2.0 * math.pi)
            # Right-censored survival probability: 1 - Phi(z) = Phi(-z) -> -log_ndtr(-z)
            z_thr = (self.y_thr - mu) / sigma
            nll_cen = -torch.special.log_ndtr(-z_thr.clamp(-12.0, 12.0))

            per = torch.where(is_censored, nll_cen, nll_unc)
            if mask is not None:
                m = mask.float()
                return (per * m).sum() / m.sum().clamp_min(1.0)
            return per.mean()


class CrossPlaneSRDLoss(nn.Module):
    """Zero-truth Cross-Plane Spatial Redundancy Denoising loss for Pinpoint-EDmamba."""

    def forward(
        self,
        srd_plane_logits: torch.Tensor,
        adj_plane_consensus: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Supervises blind-plane denoiser logits strictly against adjacent-plane consensus (0 truth!)."""
        dev = srd_plane_logits.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            logits = srd_plane_logits.float().reshape(-1)
            tgt = adj_plane_consensus.detach().float().clamp(0.0, 1.0).reshape(-1)
            per = F.binary_cross_entropy_with_logits(logits, tgt, reduction="none")
            if valid_mask is not None:
                m = valid_mask.float().reshape(-1)
                return (per * m).sum() / m.sum().clamp_min(1.0)
            return per.mean()


class PermInvariantMDNLoss(nn.Module):
    """Exact permutation-invariant K<=3 2D Gaussian MDN NLL for SmartPixStampNet sub-pixel splitting."""

    def __init__(self, max_components: int = 3, eps_var: float = 1e-8) -> None:
        super().__init__()
        self.max_components = int(max_components)
        self.eps_var = float(eps_var)
        self._perms = list(itertools.permutations(range(self.max_components)))

    def forward(
        self,
        pred_mu_mm: torch.Tensor,
        pred_cov_mm2: torch.Tensor,
        pred_mult_logits: torch.Tensor,
        tgt_mu_mm: torch.Tensor,
        tgt_valid_mask: torch.Tensor,
        tgt_mult_label: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Args:
            pred_mu_mm: (N, 3, 2) predicted daughter sub-hit positions [mm].
            pred_cov_mm2: (N, 3, 2, 2) predicted SPD 2x2 covariances [mm^2].
            pred_mult_logits: (N, 4) predicted multiplicity logits P(K=0,1,2,>=3).
            tgt_mu_mm: (N, 3, 2) target daughter sub-hit positions [mm].
            tgt_valid_mask: (N, 3) bool indicating active target daughters.
            tgt_mult_label: Optional (N,) int64 multiplicity in {0, 1, 2, 3}.
        """
        dev = pred_mu_mm.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            mu = pred_mu_mm.to(torch.float64)
            cov = pred_cov_mm2.to(torch.float64)
            tgt = tgt_mu_mm.to(torch.float64)
            vm = tgt_valid_mask.to(torch.float64)  # (N, 3)

            # Analytical 2x2 inverse and log-determinant in FP64
            c00 = cov[..., 0, 0].clamp_min(self.eps_var)
            c11 = cov[..., 1, 1].clamp_min(self.eps_var)
            c01 = cov[..., 0, 1]
            det = (c00 * c11 - c01 * c01).clamp_min(self.eps_var ** 2)
            inv00 = c11 / det
            inv11 = c00 / det
            inv01 = -c01 / det
            log_det = torch.log(det)

            perm_losses = []
            for perm in self._perms:
                idx = torch.tensor(perm, dtype=torch.long, device=dev)
                mu_p = mu[:, idx, :]
                dx = tgt[..., 0] - mu_p[..., 0]
                dy = tgt[..., 1] - mu_p[..., 1]
                maha = (
                    dx * dx * inv00[:, idx]
                    + 2.0 * dx * dy * inv01[:, idx]
                    + dy * dy * inv11[:, idx]
                ).clamp_min(0.0)
                nll_k = 0.5 * (maha + log_det[:, idx] + 2.0 * math.log(2.0 * math.pi))
                perm_losses.append((nll_k * vm).sum(dim=-1))

            min_nll = torch.stack(perm_losses, dim=-1).min(dim=-1).values
            has_tgt = (vm.sum(dim=-1) > 0.5).to(torch.float64)
            loss_pos = (min_nll * has_tgt).sum() / has_tgt.sum().clamp_min(1.0)

            if tgt_mult_label is not None:
                loss_mult = F.cross_entropy(pred_mult_logits.float(), tgt_mult_label.long().clamp(0, 3))
            else:
                k_lbl = vm.sum(dim=-1).long().clamp(0, 3)
                loss_mult = F.cross_entropy(pred_mult_logits.float(), k_lbl)

            return loss_pos.float() + loss_mult


# ---------------------------------------------------------------------------
# 5. Exact Theorem 3.1 Dynamic RN-LA Loss (Zero `.any()` / `.item()` Sync!)
# ---------------------------------------------------------------------------


class DynamicRNLALoss(nn.Module):
    """Exact Theorem 3.1 piecewise Radon-Nikodym Logit-Adjusted Primary Loss.

    Stage 1A (full 2.55M streaming): `rn_log_u7 == 0`, unit sample weights `1.0`.
    Stage 1B (K=5 OOF cooldown): piecewise-exact `rn_log_u7_cool`, unit sample weights `1.0`.
    Preserves exact Bayes-optimal physical posterior fixed point across both stages!
    Strictly ZERO `.item()` / `.any()` host syncs.
    """

    def __init__(
        self,
        *,
        marginal_4_weight: float = 0.50,
        ratio_loss_weight: float = 0.15,
        charm_loss_weight: float = 0.18,
        charm_pos_weight: float = 3.0,
        gen741_calib_inbore: bool = False,
        gen75_clean_taumu_unbiased_proc5: bool = False,
        w_mu_sub: float = 0.50,
        w_tau_sub: float = 0.15,
    ) -> None:
        super().__init__()
        self.marginal_4_weight = float(marginal_4_weight)
        self.ratio_loss_weight = float(ratio_loss_weight)
        self.charm_loss_weight = float(charm_loss_weight)
        self.charm_pos_weight = float(charm_pos_weight)
        self.gen741_calib_inbore = bool(gen741_calib_inbore)
        self.gen75_clean_taumu_unbiased_proc5 = bool(gen75_clean_taumu_unbiased_proc5)
        self.w_mu_sub = float(w_mu_sub)
        self.w_tau_sub = float(w_tau_sub)
        self.register_buffer(
            "_charm_pos_weight_t",
            torch.tensor(self.charm_pos_weight, dtype=torch.float32),
            persistent=False,
        )

    @staticmethod
    def compute_rescued_tau_mu(
        y4: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
        out: Mapping[str, torch.Tensor],
        obs_batch: Mapping[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact delta-ray tau->mu rescue mask (Catch A: ONLY flips tau_branch==0 (y7=3) -> y7=4, NEVER tau_had!)."""
        dev = y4.device
        tau_br = (
            train_meta["tau_branch"].long().to(dev)
            if "tau_branch" in train_meta
            else torch.full_like(y4, -1)
        )
        tau_br_valid = (
            train_meta["tau_branch_valid"].bool().to(dev)
            if "tau_branch_valid" in train_meta
            else torch.ones_like(y4, dtype=torch.bool)
        )
        e_lep = (
            train_meta["true_e_lep_gev"].float().to(dev).clamp_min(0.0)
            if "true_e_lep_gev" in train_meta
            else torch.zeros_like(y4, dtype=torch.float32)
        )
        if "pmu_xyz_gev" in out:
            p_mu_obs = torch.linalg.vector_norm(out["pmu_xyz_gev"].float().to(dev), dim=-1).clamp_min(0.0)
        elif obs_batch is not None and "spec_feat_clean" in obs_batch:
            sf = obs_batch["spec_feat_clean"].float().to(dev)
            has_t = (sf[:, 0] > 0.5).float()
            p_mu_obs = torch.expm1((sf[:, 3] * 8.0).clamp(0.0, 8.0)).clamp(0.0, 2400.0) * has_t
        else:
            p_mu_obs = torch.zeros_like(y4, dtype=torch.float32)
        return (
            (y4 == 2)
            & tau_br_valid
            & (tau_br == 0)
            & (e_lep > 5.0)
            & (p_mu_obs > 0.65 * e_lep)
            & (p_mu_obs < 1.35 * e_lep)
        )

    @staticmethod
    def _chain_rule_7_to_4_ce_zerosync(
        logits7: torch.Tensor,
        rn_log_u7: torch.Tensor,
        label_7: torch.Tensor,
        label_4: torch.Tensor,
        *,
        sample_weight: torch.Tensor | None = None,
        rescued_tau_mu: torch.Tensor | None = None,
        w_macro4: float = 1.50,
        w_mu_sub: float = 0.50,
        w_tau_sub: float = 0.15,
    ) -> torch.Tensor:
        """Exact Gen7.4.1 Chain-Rule Decomposed RN-LA CE (ZERO macro-4 prior shift for ANY w_mu, w_tau >= 0!).

        Because sub-branch terms depend strictly on intra-group differences (z_2 - z_1) and
        (z_4 - z_3, z_5 - z_3), their analytic gradient wrt macro-4 logits m = (z_0, lse(z_1:3),
        lse(z_3:6), z_6) is IDENTICALLY ZERO per sample!
        """
        z = logits7.float()
        z_tilde = z + rn_log_u7.float()
        y7 = label_7.long()
        y4 = label_4.long().clamp(0, 3)
        valid7 = (y7 >= 0) & (y7 < 7)

        log_p7_t = F.log_softmax(z_tilde, dim=-1)
        log_p4_t = torch.stack(
            [
                log_p7_t[:, 0],
                torch.logsumexp(log_p7_t[:, 1:3], dim=-1),
                torch.logsumexp(log_p7_t[:, 3:6], dim=-1),
                log_p7_t[:, 6],
            ],
            dim=-1,
        )
        ce4_per = F.nll_loss(log_p4_t, y4, reduction="none")

        y7_clean = torch.where(rescued_tau_mu, torch.full_like(y7, 4), y7) if rescued_tau_mu is not None else y7
        ce_mu_sub = F.cross_entropy(z_tilde[:, 1:3], (y7 - 1).clamp(0, 1), reduction="none")
        ce_tau_sub = F.cross_entropy(z_tilde[:, 3:6], (y7_clean - 3).clamp(0, 2), reduction="none")
        m_mu = ((y4 == 1) & valid7 & (y7 >= 1) & (y7 <= 2)).float()
        m_tau = ((y4 == 2) & valid7 & (y7_clean >= 3) & (y7_clean <= 5)).float()

        per = float(w_macro4) * ce4_per + float(w_mu_sub) * m_mu * ce_mu_sub + float(w_tau_sub) * m_tau * ce_tau_sub
        if sample_weight is None:
            return per.mean()
        w = sample_weight.float().clamp_min(0.0)
        has_w = (w.sum() > 0.5).float()
        return has_w * (per * w).sum() / w.sum().clamp_min(1e-6)

    @staticmethod
    def _unbiased_focus_process_ratio_zerosync(
        proc5_logits: torch.Tensor,
        pid6: torch.Tensor,
        s_tau_detach: torch.Tensor,
        rn_log_u7: torch.Tensor,
        *,
        sample_weight: torch.Tensor | None = None,
        l2_reg: float = 2e-4,
        nwj_weight: float = 0.0,
    ) -> torch.Tensor:
        """Gen7.4.1 Unbiased-Focus 5-Background Density-Ratio Loss (fixes Catch D & Stage-1B Jensen bias!).

        Dividing by unweighted class counts `is_sig.sum()` & `is_bg_c.sum()` cancels `focus_n(x)`
        pointwise identically at the Bayes optimum; harmonic-mean log-prior centering
        `log_pi_k = log(sum w_k) - logsumexp(log(w_k) - u_k)` is exact for arbitrary x-varying Stage-1B
        retention `pi_k(x) = exp(u_k(x))`, and `2e-4 * lg5^2` keeps tails bounded without bias!
        """
        lg5 = proc5_logits.float()  # (B, 5)
        w_lab = sample_weight.float().clamp_min(0.0) if sample_weight is not None else torch.ones_like(lg5[:, 0])
        is_sig = ((pid6 == 0).float()) * w_lab
        focus = torch.sigmoid(s_tau_detach.float()) + 0.15
        focus_n = focus / focus.mean().detach().clamp_min(0.1)
        w_sig = is_sig * focus_n
        sig_denom = is_sig.sum().clamp_min(1.0)
        has_sig = (is_sig.sum() > 0.5).float()

        u_tau = rn_log_u7[:, 3].float()
        sig_m = is_sig > 0.5
        lse_neg_u_sig = torch.logsumexp(
            torch.where(
                sig_m,
                torch.log(is_sig.clamp_min(1e-12)) + (-u_tau).clamp(-20.0, 20.0),
                torch.full_like(u_tau, -1e9),
            ),
            dim=0,
        )
        log_pi_sig = torch.where(has_sig > 0.5, torch.log(sig_denom) - lse_neg_u_sig, torch.zeros_like(sig_denom))
        bg_u_cols = (0, 0, 1, 1, 6)

        total = torch.zeros((), dtype=torch.float32, device=lg5.device)
        active_c = torch.zeros((), dtype=torch.float32, device=lg5.device)
        for c in range(5):
            is_bg_c = ((pid6 == (c + 1)).float()) * w_lab
            bg_denom = is_bg_c.sum().clamp_min(1.0)
            has_bg_c = (is_bg_c.sum() > 0.5).float()
            has_both_c = has_sig * has_bg_c
            u_bg_c = rn_log_u7[:, bg_u_cols[c]].float()
            bg_m = is_bg_c > 0.5
            lse_neg_u_bg = torch.logsumexp(
                torch.where(
                    bg_m,
                    torch.log(is_bg_c.clamp_min(1e-12)) + (-u_bg_c).clamp(-20.0, 20.0),
                    torch.full_like(u_bg_c, -1e9),
                ),
                dim=0,
            )
            log_pi_bg_c = torch.where(has_bg_c > 0.5, torch.log(bg_denom) - lse_neg_u_bg, torch.zeros_like(bg_denom))
            delta_x = has_both_c * ((u_tau - u_bg_c) - (log_pi_sig - log_pi_bg_c))
            lg5_c = lg5[:, c] + delta_x
            w_bg = is_bg_c * focus_n
            l_sig_c = (F.softplus(-lg5_c) * w_sig).sum() / sig_denom
            l_bg_c = (F.softplus(lg5_c) * w_bg).sum() / bg_denom
            total = total + has_both_c * 0.5 * (l_sig_c + l_bg_c)
            if float(nwj_weight) > 0.0:
                # Smooth C^2 capped exponential psi_M(z) at M=8.0 (r <= 2,981x): exact NWJ/KLIEP optimum
                # log(p_tau/p_bg_c), ZERO small-batch Jensen bias, exponentially crushes bg outliers at
                # lg5 > 8 -> pins E_bg[exp(lg5)] -> 1.00! Constant shift +(M+1) keeps term >= 0 (0 grad shift).
                _m_cap = 8.0
                z_bg = lg5_c.clamp(-15.0, 25.0)
                dz = F.relu(z_bg - _m_cap)
                psi_bg = torch.where(
                    z_bg <= _m_cap,
                    torch.exp(z_bg.clamp_max(_m_cap)),
                    math.exp(_m_cap) * (1.0 + dz + 0.5 * dz * dz),
                )
                z_sig = lg5_c.clamp(-10.0, _m_cap)
                l_nwj_c = ((psi_bg - 1.0) * is_bg_c).sum() / bg_denom - (z_sig * is_sig).sum() / sig_denom
                total = total + has_both_c * float(nwj_weight) * (l_nwj_c + (_m_cap + 1.0))
            active_c = active_c + has_both_c
        out_ratio = total / active_c.clamp_min(1.0) + float(l2_reg) * (lg5.pow(2)).mean()
        if float(nwj_weight) > 0.0:
            return out_ratio.clamp_min(1e-4)
        return out_ratio

    @staticmethod
    def _menon_7_to_4_ce_zerosync(
        logits7: torch.Tensor,
        label_7: torch.Tensor,
        label_4: torch.Tensor,
        marginal_4_weight: float = 0.50,
    ) -> torch.Tensor:
        """Zero-sync 7-class + exact marginalized 4-class cross-entropy in FP32."""
        lg = logits7.float()
        y7 = label_7.long()
        y4 = label_4.long().clamp(0, 3)

        valid7 = (y7 >= 0) & (y7 < 7)
        y7_safe = y7.clamp(0, 6)
        ce7_per = F.cross_entropy(lg, y7_safe, reduction="none")

        log_p7 = F.log_softmax(lg, dim=-1)
        # Marginalize 7 classes -> 4 classes: [0:eCC, 1:mu(1,2), 2:tau(3,4,5), 3:NC(6)]
        log_p4 = torch.stack(
            [
                log_p7[:, 0],
                torch.logsumexp(log_p7[:, 1:3], dim=-1),
                torch.logsumexp(log_p7[:, 3:6], dim=-1),
                log_p7[:, 6],
            ],
            dim=-1,
        )
        ce4_per = F.nll_loss(log_p4, y4, reduction="none")
        # For unresolved tau (y7 < 0, y4 == 2), use marginalized tau log-prob
        per = torch.where(valid7, ce7_per, ce4_per)
        return per.mean() + marginal_4_weight * ce4_per.mean()

    @staticmethod
    def _symmetric_focus_process_ratio_zerosync(
        proc5_logits: torch.Tensor,
        pid6: torch.Tensor,
        s_tau_detach: torch.Tensor,
    ) -> torch.Tensor:
        """Zero-sync balanced 5-background symmetric focus binary ratio loss (pid6: 0=tau, 1..5=bg_c).

        Uses separate normalized signal and background softplus denominators so the stationary point
        is exact `log(p(x | tau) / p(x | bg_c))` with ZERO class-prior imbalance bias!
        """
        lg5 = proc5_logits.float()  # (B, 5)
        is_sig = (pid6 == 0).float()  # (B,)
        focus = torch.sigmoid(s_tau_detach.float()) + 0.15  # (B,)
        w_sig = is_sig * focus
        sig_denom = w_sig.sum().clamp_min(1e-6)
        has_sig = (is_sig.sum() > 0.5).float()

        total = torch.zeros((), dtype=torch.float32, device=lg5.device)
        active_c = torch.zeros((), dtype=torch.float32, device=lg5.device)
        for c in range(5):
            is_bg_c = (pid6 == (c + 1)).float()
            w_bg = is_bg_c * focus
            bg_denom = w_bg.sum().clamp_min(1e-6)
            has_both_c = has_sig * (is_bg_c.sum() > 0.5).float()
            l_sig_c = (F.softplus(-lg5[:, c]) * w_sig).sum() / sig_denom
            l_bg_c = (F.softplus(lg5[:, c]) * w_bg).sum() / bg_denom
            total = total + has_both_c * 0.5 * (l_sig_c + l_bg_c)
            active_c = active_c + has_both_c
        return total / active_c.clamp_min(1.0)

    @staticmethod
    def build_y10_from_y7_charm(
        label_7: torch.Tensor,
        charm_flag: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build exhaustive 10-class targets strictly from `(label_7, charm_flag)` (NEVER `bg_proc_id`!).

        Class order: `0:eCC_l, 1:eCC_c, 2:mu-_l, 3:mu-_c, 4:mu+_l, 5:mu+_c, 6:tau_e, 7:tau_mu, 8:tau_had, 9:NC`.
        All `tau+charm` events map strictly to `{6, 7, 8}`; unresolved `y7 < 0` gets `valid10=False, y10=-1`.
        """
        y7 = label_7.long()
        ch = (charm_flag.float() > 0.5).long()
        valid10 = (y7 >= 0) & (y7 < 7)
        y10 = torch.where(
            y7 == 0,
            ch,
            torch.where(
                y7 == 1,
                2 + ch,
                torch.where(
                    y7 == 2,
                    4 + ch,
                    torch.where(
                        (y7 >= 3) & (y7 <= 5),
                        y7 + 3,
                        torch.full_like(y7, 9),
                    ),
                ),
            ),
        )
        y10 = torch.where(valid10, y10, torch.full_like(y10, -1))
        return y10, valid10

    def forward(
        self,
        out: Mapping[str, torch.Tensor],
        train_meta: Mapping[str, torch.Tensor],
        *,
        obs_batch: Mapping[str, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute exact RN-LA primary loss.

        Note: `rn_log_u7` and all truth labels (`label_4`, `label_7`, `bg_proc_id`, `charm_flag`)
        are passed exclusively in `train_meta` (NEVER inside `Gen6ObservableBatch`!).
        """
        logits7 = out["logits7"].float()
        dev = logits7.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            y4_src = train_meta["label_4"] if "label_4" in train_meta else train_meta["y4"]
            y4 = y4_src.long().to(dev)
            y7 = train_meta["label_7"].long().to(dev) if "label_7" in train_meta else torch.where(
                y4 == 0,
                torch.zeros_like(y4),
                torch.where(y4 == 1, torch.ones_like(y4), torch.where(y4 == 2, torch.full_like(y4, 3), torch.full_like(y4, 6))),
            )
            rn_log_u7 = (
                train_meta["rn_log_u7"].float().to(dev)
                if "rn_log_u7" in train_meta
                else torch.zeros_like(logits7)
            )
            if "logits10" in out:
                # Gen7.4 unified 10-class strictly proper Theorem 3.1 RN-LA loss (no conflicting proc5/charm BCE!):
                # Because `lg10_train = lg10 + rn_log_u10` already adjusts for `ln(pi_c(x))`, sample weights MUST
                # remain unit (`w_lab` only, matching the 7-class path below — NEVER multiply by `ht_weight`!).
                lg10 = out["logits10"].float()
                ch = (
                    train_meta["charm_flag"].float().to(dev)
                    if "charm_flag" in train_meta
                    else torch.zeros_like(y4, dtype=torch.float32)
                )
                y10, valid10 = self.build_y10_from_y7_charm(y7, ch)
                idx10 = torch.tensor([0, 0, 1, 1, 2, 2, 3, 4, 5, 6], dtype=torch.long, device=dev)
                rn_log_u10 = rn_log_u7.index_select(-1, idx10)
                lg10_train = lg10 + rn_log_u10
                y10_safe = y10.clamp(0, 9)
                ce10_per = F.cross_entropy(lg10_train, y10_safe, reduction="none")
                log_p10 = F.log_softmax(lg10_train, dim=-1)
                log_p4 = torch.stack(
                    [
                        torch.logsumexp(log_p10[:, 0:2], dim=-1),
                        torch.logsumexp(log_p10[:, 2:6], dim=-1),
                        torch.logsumexp(log_p10[:, 6:9], dim=-1),
                        log_p10[:, 9],
                    ],
                    dim=-1,
                )
                ce4_per = F.nll_loss(log_p4, y4.clamp(0, 3), reduction="none")
                per = torch.where(valid10, ce10_per, ce4_per)
                w_lab = (
                    train_meta["is_labeled_mc"].float().to(dev)
                    if "is_labeled_mc" in train_meta
                    else torch.ones_like(per)
                )
                has_lab = (w_lab.sum() > 0.5).float()
                w_den = w_lab.sum().clamp_min(1e-6)
                l_ce10 = has_lab * (per * w_lab).sum() / w_den
                l_ce4 = has_lab * (ce4_per * w_lab).sum() / w_den
                total = l_ce10 + self.marginal_4_weight * l_ce4
                z0 = torch.zeros((), dtype=torch.float32, device=dev)
                return total, {
                    "rnla_ce": l_ce10.detach(),
                    "rnla_ratio": z0,
                    "rnla_charm": z0,
                }
            if self.gen741_calib_inbore:
                # Gen7.4.1 G741-B: Exact Chain-Rule RN-LA + Gauge z-loss + Symmetric Centered-Logit L2 + Unbiased proc5
                w_lab = (
                    train_meta["is_labeled_mc"].float().to(dev)
                    if "is_labeled_mc" in train_meta
                    else torch.ones_like(y4, dtype=torch.float32)
                )
                rescued_tau_mu = self.compute_rescued_tau_mu(y4, train_meta, out, obs_batch)
                l_ce_base = self._chain_rule_7_to_4_ce_zerosync(
                    logits7,
                    rn_log_u7,
                    y7,
                    y4,
                    sample_weight=w_lab,
                    rescued_tau_mu=rescued_tau_mu,
                    w_macro4=1.50,
                    w_mu_sub=self.w_mu_sub,
                    w_tau_sub=self.w_tau_sub,
                )
                l_z = 1e-4 * (torch.logsumexp(logits7, dim=-1).pow(2)).mean()
                l_ce = l_ce_base + l_z

                bg_pid = (
                    train_meta["bg_proc_id"].long().to(dev)
                    if "bg_proc_id" in train_meta
                    else torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
                )
                pid6 = torch.where(y4 == 2, torch.zeros_like(y4), (bg_pid + 1).clamp(1, 5))
                l_ratio = self._unbiased_focus_process_ratio_zerosync(
                    out["proc5_logits"],
                    pid6,
                    out["s_tau"].detach(),
                    rn_log_u7,
                    sample_weight=w_lab,
                    l2_reg=2e-4,
                )

                ch = (
                    train_meta["charm_flag"].float().to(dev)
                    if "charm_flag" in train_meta
                    else torch.zeros_like(y4, dtype=torch.float32)
                )
                if "has_front30_obs" in train_meta:
                    has_f30 = train_meta["has_front30_obs"].bool().to(dev)
                elif "o_route" in out:
                    has_f30 = out["o_route"][:, 0].to(dev) > 0.5
                else:
                    has_f30 = torch.zeros_like(y4, dtype=torch.bool)
                charm_m = ((has_f30 | (y4 != 2)).float()) * w_lab
                has_ch = (charm_m.sum() > 0.5).float()
                pos_w = self._charm_pos_weight_t.to(device=dev)
                l_charm_per = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float(), ch, pos_weight=pos_w, reduction="none"
                )
                l_charm = has_ch * (l_charm_per * charm_m).sum() / charm_m.sum().clamp_min(1.0)

                total = l_ce + self.ratio_loss_weight * l_ratio + self.charm_loss_weight * l_charm
                return total, {
                    "rnla_ce": l_ce.detach(),
                    "rnla_ratio": l_ratio.detach(),
                    "rnla_charm": l_charm.detach(),
                }
            if self.gen75_clean_taumu_unbiased_proc5:
                # Gen7.5 Rung 1B (G75-2a): Clean y7 delta-ray tau_mu rescue at FULL w_tau_sub=1.0
                # (exact algebraic parity with legacy 1.0*CE7 + marginal_4_weight*CE4 -> 0.000 macro-4 shift, 0 l_z)
                # paired with NWJ-guarded unbiased proc5 denominator (E_bg[exp(lg5)] -> 1.00)!
                w_lab = (
                    train_meta["is_labeled_mc"].float().to(dev)
                    if "is_labeled_mc" in train_meta
                    else torch.ones_like(y4, dtype=torch.float32)
                )
                rescued_tau_mu = self.compute_rescued_tau_mu(y4, train_meta, out, obs_batch)
                l_ce = self._chain_rule_7_to_4_ce_zerosync(
                    logits7,
                    rn_log_u7,
                    y7,
                    y4,
                    sample_weight=w_lab,
                    rescued_tau_mu=rescued_tau_mu,
                    w_macro4=1.0 + float(self.marginal_4_weight),
                    w_mu_sub=1.00,
                    w_tau_sub=1.00,
                )

                bg_pid = (
                    train_meta["bg_proc_id"].long().to(dev)
                    if "bg_proc_id" in train_meta
                    else torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
                )
                pid6 = torch.where(y4 == 2, torch.zeros_like(y4), (bg_pid + 1).clamp(1, 5))
                l_ratio = self._unbiased_focus_process_ratio_zerosync(
                    out["proc5_logits"],
                    pid6,
                    out["s_tau"].detach(),
                    rn_log_u7,
                    sample_weight=w_lab,
                    l2_reg=2e-4,
                    nwj_weight=0.005,
                )

                ch = (
                    train_meta["charm_flag"].float().to(dev)
                    if "charm_flag" in train_meta
                    else torch.zeros_like(y4, dtype=torch.float32)
                )
                if "has_front30_obs" in train_meta:
                    has_f30 = train_meta["has_front30_obs"].bool().to(dev)
                elif "o_route" in out:
                    has_f30 = out["o_route"][:, 0].to(dev) > 0.5
                else:
                    has_f30 = torch.zeros_like(y4, dtype=torch.bool)
                charm_m = ((has_f30 | (y4 != 2)).float()) * w_lab
                has_ch = (charm_m.sum() > 0.5).float()
                pos_w = self._charm_pos_weight_t.to(device=dev)
                l_charm_per = F.binary_cross_entropy_with_logits(
                    out["charm_logit"].float(), ch, pos_weight=pos_w, reduction="none"
                )
                l_charm = has_ch * (l_charm_per * charm_m).sum() / charm_m.sum().clamp_min(1.0)

                total = l_ce + self.ratio_loss_weight * l_ratio + self.charm_loss_weight * l_charm
                return total, {
                    "rnla_ce": l_ce.detach(),
                    "rnla_ratio": l_ratio.detach(),
                    "rnla_charm": l_charm.detach(),
                }
            logits7_train = logits7 + rn_log_u7
            l_ce = self._menon_7_to_4_ce_zerosync(logits7_train, y7, y4, self.marginal_4_weight)

            # Symmetric focus 5-process ratio loss with exact delta_tau_bg shift
            bg_pid = (
                train_meta["bg_proc_id"].long().to(dev)
                if "bg_proc_id" in train_meta
                else torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
            )
            pid6 = torch.where(y4 == 2, torch.zeros_like(y4), (bg_pid + 1).clamp(1, 5))
            delta_tau_bg = rn_log_u7[:, 3] - rn_log_u7[:, 0]
            proc5_train = out["proc5_logits"].float() + delta_tau_bg.unsqueeze(-1)
            l_ratio = self._symmetric_focus_process_ratio_zerosync(proc5_train, pid6, out["s_tau"].detach())

            # Charm auxiliary BCE masked to Front30_obs | (y4 != 2) (zero-bias per Theorem 3.1)
            ch = (
                train_meta["charm_flag"].float().to(dev)
                if "charm_flag" in train_meta
                else torch.zeros_like(y4, dtype=torch.float32)
            )
            if "has_front30_obs" in train_meta:
                has_f30 = train_meta["has_front30_obs"].bool().to(dev)
            elif "o_route" in out:
                has_f30 = out["o_route"][:, 0].to(dev) > 0.5
            else:
                has_f30 = torch.zeros_like(y4, dtype=torch.bool)
            charm_m = (has_f30 | (y4 != 2)).float()
            pos_w = self._charm_pos_weight_t.to(device=dev)
            l_charm_per = F.binary_cross_entropy_with_logits(
                out["charm_logit"].float(), ch, pos_weight=pos_w, reduction="none"
            )
            l_charm = (l_charm_per * charm_m).sum() / charm_m.sum().clamp_min(1.0)

            total = l_ce + self.ratio_loss_weight * l_ratio + self.charm_loss_weight * l_charm
            return total, {
                "rnla_ce": l_ce.detach(),
                "rnla_ratio": l_ratio.detach(),
                "rnla_charm": l_charm.detach(),
            }


# ---------------------------------------------------------------------------
# 6. Phase-2 Tail Losses: HT SOPA-pAUC, Martingale Tail Guard & Unbinned INFERNO-v2
# ---------------------------------------------------------------------------


_UNSET: Any = object()


class HTSOPAPAUCLoss(nn.Module):
    """Horvitz-Thompson Dual-Band Overflow-Free SOPA-S pAUC Loss (arXiv:2203.00176).

    Tracks exact linear-space per-positive moving average u_i^t in log-domain using
    `logaddexp(log(1-gamma_s) + log_u_prev, log(gamma_s) + L_batch)` with first-visit
    `pos_seen` mask (eliminating upward warmup drift from 0.0). Applies stop-grad bounded
    importance ratio `r_i = exp(clamp(L_batch - log_u_curr, -r_clip, +r_clip)).detach()`
    so `grad(r_i * lam * L_batch) = (lam / u_i^t) * grad(g_hat)` in steady state while
    `r_i >= exp(-4.0) = 0.0183` eliminates FP32 underflow freeze!
    Supports Stage 345 Phase-2 v3 opt-in `bounded_score_mode=True` (default `False` for
    backward compatibility): maps unbounded logits into `[0, 1]` via
    `p = sigmoid((s_np - score_center) / score_temp)` matching arXiv:2203.00176's bounded
    score contract (`margin=0.25`, `band_lambdas=(0.04, 0.12)`), and supports batch-direct
    `gamma_s=1.0` (`r_i == 1.0`, zero stale EMA lag/freeze on large `B=2048` batches).
    CRITICAL GATE-A CONTRACT: `pos_idx` is read EXCLUSIVELY from `train_meta["pos_idx"]`,
    NEVER from `Gen6ObservableBatch`! Zero `.item()`/`.any()` syncs.
    """

    def __init__(
        self,
        n_pos_max: int = 262144,
        *,
        betas: tuple[float, float] = (0.001, 0.01),
        band_weights: tuple[float, float] = (0.55, 0.45),
        gamma_s: float = 0.20,
        margin: float | None = None,
        tau_dro: float = 10.0,
        band_lambdas: Any = _UNSET,
        huber_delta: float = 2.0,
        r_clip: float = 4.0,
        bounded_score_mode: bool = False,
        score_center: float = -0.3,
        score_temp: float = 1.5,
    ) -> None:
        super().__init__()
        self.n_pos_max = int(n_pos_max)
        self.betas = betas
        self.band_weights = band_weights
        self.gamma_s = float(gamma_s)
        self.bounded_score_mode = bool(bounded_score_mode)
        self.score_center = float(score_center)
        self.score_temp = max(float(score_temp), 1e-4)
        if margin is None:
            self.margin = 0.25 if self.bounded_score_mode else 1.0
        else:
            self.margin = float(margin)
        self.tau_dro = float(tau_dro)
        if band_lambdas is _UNSET:
            self.band_lambdas: tuple[float, float] | None = (
                (0.04, 0.12) if self.bounded_score_mode else (0.35, 0.85)
            )
        elif band_lambdas is None:
            self.band_lambdas = None
        else:
            self.band_lambdas = tuple(float(x) for x in band_lambdas)
        self.huber_delta = float(huber_delta)
        self.r_clip = float(r_clip)
        # Log-domain per-positive running state log(u_pos) and first-visit mask
        self.register_buffer("log_v_pos_state", torch.zeros((self.n_pos_max, 2), dtype=torch.float32))
        self.register_buffer("pos_seen", torch.zeros((self.n_pos_max, 2), dtype=torch.bool))

    @property
    def v_pos_state(self) -> torch.Tensor:
        return torch.exp(self.log_v_pos_state.clamp(-30.0, 30.0))

    def forward(
        self,
        scores: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        """Args:
            scores: (B,) float32 continuous tail score `s_np`.
            train_meta: Training-only metadata dict containing `label_4` (or `is_tau`),
                `pos_idx (B,)` int64, and optional `ht_weight (B,)` float32.
        """
        dev = scores.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s = scores.float()
            if "is_tau" in train_meta:
                is_pos = train_meta["is_tau"].bool().to(dev)
            elif "label_4" in train_meta:
                is_pos = train_meta["label_4"].long().to(dev) == 2
            else:
                is_pos = train_meta["y4"].long().to(dev) == 2
            w_ht = (
                train_meta["ht_weight"].float().to(dev).clamp_min(1e-4)
                if "ht_weight" in train_meta
                else torch.ones_like(s)
            )
            pos_idx = (
                train_meta["pos_idx"].long().to(dev).clamp(0, self.n_pos_max - 1)
                if "pos_idx" in train_meta
                else torch.arange(s.shape[0], dtype=torch.long, device=dev).clamp(0, self.n_pos_max - 1)
            )

            pos_m = is_pos.float()  # (B,)
            neg_m = (~is_pos).float()  # (B,)
            w_pos = pos_m * w_ht
            w_neg = neg_m * w_ht
            w_neg_sum = w_neg.sum().clamp_min(1e-6)
            w_pos_sum = w_pos.sum().clamp_min(1e-6)
            has_both = ((pos_m.sum() > 0.5) & (neg_m.sum() > 0.5)).float()

            # Bounded-score probability map per arXiv:2203.00176 when bounded_score_mode=True
            s_eval = (
                torch.sigmoid((s - self.score_center) / self.score_temp)
                if self.bounded_score_mode
                else s
            )

            # Pairwise C^1 Huberized squared-hinge margin loss l(s_i - s_j) for all (i, j)
            diff = s_eval[:, None] - s_eval[None, :]  # (B, B)
            u_hinge = F.relu(self.margin - diff)  # (B, B)
            if self.huber_delta > 0.0:
                dh = self.huber_delta
                pair_loss = torch.where(
                    u_hinge <= dh,
                    u_hinge.pow(2),
                    2.0 * dh * u_hinge - (dh * dh),
                )
            else:
                pair_loss = u_hinge.pow(2)

            # Log HT-normalized negative weights; masked positive columns get -1e9 (zero weight in logsumexp)
            log_w_neg = torch.where(
                ~is_pos,
                torch.log((w_ht / w_neg_sum).clamp_min(1e-30)),
                torch.full_like(s, -1e9),
            )

            batch_direct = self.gamma_s >= 1.0 - 1e-6
            g_s = min(max(self.gamma_s, 1e-6), 1.0 - 1e-6)
            log_g = math.log(g_s)
            log_one_minus_g = math.log(1.0 - g_s)
            upd_mask = is_pos & (has_both > 0.5)

            total = torch.zeros((), dtype=torch.float32, device=dev)
            for b_idx, (beta, alpha_b) in enumerate(zip(self.betas, self.band_weights)):
                if self.band_lambdas is not None and b_idx < len(self.band_lambdas):
                    lam = max(float(self.band_lambdas[b_idx]), 1e-3)
                else:
                    lam = max(self.tau_dro * float(beta), 1e-2)

                # Exact overflow-free log-domain negative risk L_batch = log(g_hat_i)
                log_u_batch = torch.logsumexp(pair_loss / lam + log_w_neg[None, :], dim=1)  # (B,)
                log_u_batch_det = log_u_batch.detach()

                if batch_direct:
                    # Batch-direct SOPA (gamma_s == 1.0): exact r_i == 1.0 with zero EMA lag/freeze
                    log_u_curr = log_u_batch_det
                    r_i = torch.ones_like(log_u_batch_det)
                else:
                    log_u_prev = self.log_v_pos_state[pos_idx, b_idx].detach()
                    seen_prev = self.pos_seen[pos_idx, b_idx]
                    log_ema = torch.logaddexp(
                        log_one_minus_g + log_u_prev,
                        log_g + log_u_batch_det,
                    )
                    # First-visit initialization avoids upward warmup drift from 0.0
                    log_u_curr = torch.where(seen_prev, log_ema, log_u_batch_det)
                    # Stop-grad bounded importance ratio r_i = exp(clamp(L_batch - log_u_curr, -r_clip, +r_clip))
                    r_i = torch.exp((log_u_batch_det - log_u_curr).clamp(-self.r_clip, self.r_clip)).detach()

                with torch.no_grad():
                    # Deterministic zero-sync positive-only buffer update (immune to negative pos_idx collisions!)
                    cnt_upd = torch.zeros((self.n_pos_max,), dtype=torch.float32, device=dev)
                    val_upd = torch.zeros((self.n_pos_max,), dtype=torch.float32, device=dev)
                    cnt_upd.index_add_(0, pos_idx, upd_mask.float())
                    val_upd.index_add_(
                        0,
                        pos_idx,
                        torch.where(upd_mask, log_u_curr.clamp(-30.0, 1e4), torch.zeros_like(log_u_curr)),
                    )
                    has_upd = cnt_upd > 0.5
                    avg_upd = val_upd / cnt_upd.clamp_min(1.0)
                    self.log_v_pos_state[:, b_idx].copy_(
                        torch.where(has_upd, avg_upd, self.log_v_pos_state[:, b_idx])
                    )
                    self.pos_seen[:, b_idx].copy_(self.pos_seen[:, b_idx] | has_upd)

                band_loss = (w_pos * r_i * lam * log_u_batch).sum() / w_pos_sum
                total = total + float(alpha_b) * band_loss

            return total * has_both


# Exact 4-regime 2t HL-LHC physical yields (`mc8588_exact`):
# Regimes: [0: Front30_obs, 1: Interm150_obs, 2: ScintOnly_obs, 3: InBore-Muon_obs]
# Signal sums to 40.0; 5 backgrounds [eCC_light, eCC_charm, muCC_light, muCC_charm, NC] sum to 13,300.0
# Distinct flavour compositions per regime (InBore is ~95% muCC; NEVER identical across regimes!).
MC8588_EXACT_SIG_2T: tuple[float, ...] = (1.42, 0.04, 30.28, 8.26)  # sum = 40.00
MC8588_EXACT_BG_2T: tuple[tuple[float, ...], ...] = (
    (73.2, 5.1, 241.0, 17.5, 113.2),      # Front30_obs (450.0)
    (1.8, 0.13, 6.2, 0.45, 2.92),          # Interm150_obs (11.5)
    (1612.0, 108.5, 4985.0, 345.0, 2608.0),# ScintOnly_obs (9658.5)
    (79.5, 6.4, 2810.0, 219.1, 65.0),      # InBore-Muon_obs (3180.0, ~95% muCC!)
)  # grand total = 13,300.00
MC8588_DEFAULT_LOG_PRIOR_TAU_BG: float = math.log(40.0 / 13300.0)
MC8588_LOG_PRIOR_BY_REGIME: tuple[float, ...] = tuple(
    math.log(s / sum(b)) for s, b in zip(MC8588_EXACT_SIG_2T, MC8588_EXACT_BG_2T)
)


def compute_mc_log_prior_by_regime(
    is_tau: torch.Tensor,
    regime_obs_id: torch.Tensor,
    ht_weight: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Compute exact HT-weighted MC training log-prior `log(W_tau_r / W_bg_r)` per regime `(4,)` and globally."""
    sig = is_tau.detach().bool().reshape(-1).cpu()
    reg = regime_obs_id.detach().long().reshape(-1).cpu().clamp(0, 3)
    w = (
        ht_weight.detach().to(torch.float64).reshape(-1).cpu().clamp_min(1e-6)
        if ht_weight is not None
        else torch.ones((sig.shape[0],), dtype=torch.float64)
    )
    w_sig_tot = float(w[sig].sum().item())
    w_bg_tot = float(w[~sig].sum().item())
    if w_sig_tot > 0.0 and w_bg_tot > 0.0:
        global_lp = math.log(w_sig_tot / w_bg_tot)
    else:
        global_lp = MC8588_DEFAULT_LOG_PRIOR_TAU_BG

    lp_by_reg = torch.full((4,), global_lp, dtype=torch.float32)
    for r in range(4):
        mr = reg == r
        ws = float(w[mr & sig].sum().item())
        wb = float(w[mr & (~sig)].sum().item())
        if ws > 0.0 and wb > 0.0:
            lp_by_reg[r] = float(math.log(ws / wb))
    return lp_by_reg, float(global_lp)


def build_pinpoint_rate_nuisance_matrix(
    is_sig: torch.Tensor,
    bg_proc_id: torch.Tensor,
    *,
    charm_sigma: float = 0.30,
    nc_sigma: float = 0.30,
    flux_sigma: float = 0.10,
) -> torch.Tensor:
    """Construct explicit `(B, 3)` physical background rate-nuisance `d(log w)/d(nu)` matrix.

    Columns (NEVER conflated onto detector shape nuisances!):
      0: `charm_norm` (+30% on eCC_charm `bg_proc_id==1` and muCC_charm `bg_proc_id==3`)
      1: `nc_norm`    (+30% on NC `bg_proc_id==4`)
      2: `flux_ratio` (+10% on all background processes)
    """
    is_bg = (~is_sig.bool()).to(torch.float64)
    bpid = bg_proc_id.long().clamp(0, 4)
    is_charm = ((bpid == 1) | (bpid == 3)).to(torch.float64) * is_bg
    is_nc = (bpid == 4).to(torch.float64) * is_bg
    return torch.stack(
        [
            float(charm_sigma) * is_charm,
            float(nc_sigma) * is_nc,
            float(flux_sigma) * is_bg,
        ],
        dim=-1,
    )


class MartingaleTailGuard(nn.Module):
    """Martingale likelihood-ratio calibration & right-tail guard.

    Converts posterior log-odds `s_np` to true likelihood ratios `exp(s_np - log_prior_tau_bg)`:
    - When `total_bg_mixture=True` (Phase-2 v2, arXiv:1506.02169 & arXiv:2101.07263):
      Enforces exact Bayes identity `E_{p(bg|r)}[exp(g_llr)] = 1` on the total-background mixture
      per active regime (`N_bg_r >= min_regime_bg`, fallback global total-bg) — preserving the exact
      Bayes-optimal charm-vs-light hierarchy `E_charm[L] > 1 > E_light[L]` — plus a gentle
      quadratic-only upper-tail cap `eta_tail * E_bg[ReLU(g_llr - g_cap)^2]`. Supports dynamic
      `log_prior_mc_by_regime (4,)` computed from training `cat_meta`.
    - When `total_bg_mixture=False` (legacy default for backward-compatible unit tests):
      Preserves original per-process martingale signature.
    Zero `.item()`/`.any()` syncs.
    """

    def __init__(
        self,
        *,
        g_cap: float = 4.8,
        eta_tail: float = 0.25,
        g_min: float = -8.0,
        g_max: float = 6.0,
        default_log_prior_tau_bg: float = MC8588_DEFAULT_LOG_PRIOR_TAU_BG,
        total_bg_mixture: bool = False,
        min_regime_bg: int = 50,
        log_prior_mc_by_regime: Sequence[float] | torch.Tensor | None = None,
    ) -> None:
        super().__init__()
        self.g_cap = float(g_cap)
        self.eta_tail = float(eta_tail)
        self.g_min = float(g_min)
        self.g_max = float(g_max)
        self.total_bg_mixture = bool(total_bg_mixture)
        self.min_regime_bg = int(min_regime_bg)

        if log_prior_mc_by_regime is not None:
            lp_t = torch.as_tensor(log_prior_mc_by_regime, dtype=torch.float32).reshape(4)
            self.default_log_prior_tau_bg = float(lp_t.mean().item())
        else:
            lp_t = torch.tensor(MC8588_LOG_PRIOR_BY_REGIME, dtype=torch.float32)
            self.default_log_prior_tau_bg = float(default_log_prior_tau_bg)
        self.register_buffer("log_prior_by_regime", lp_t, persistent=False)

    @torch.no_grad()
    def set_log_prior_by_regime(
        self,
        log_prior_mc_by_regime: Sequence[float] | torch.Tensor,
        global_log_prior: float | None = None,
    ) -> None:
        """Dynamically update per-regime MC training log-prior `(4,)` from training `cat_meta`."""
        lp_t = torch.as_tensor(log_prior_mc_by_regime, dtype=torch.float32, device=self.log_prior_by_regime.device).reshape(4)
        self.log_prior_by_regime.copy_(lp_t)
        if global_log_prior is not None:
            self.default_log_prior_tau_bg = float(global_log_prior)
        else:
            self.default_log_prior_tau_bg = float(lp_t.mean().item())

    def forward(
        self,
        scores: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
    ) -> torch.Tensor:
        dev = scores.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            g = scores.float()
            # Convert posterior log-odds s_np to true log likelihood ratio g_llr = s_np - log_prior
            if "log_prior_tau_bg" in train_meta:
                prior_shift = train_meta["log_prior_tau_bg"].float().to(dev)
            elif "regime_obs_id" in train_meta:
                reg_p = train_meta["regime_obs_id"].long().to(dev).clamp(0, 3)
                prior_shift = self.log_prior_by_regime.to(dev)[reg_p]
            else:
                prior_shift = torch.full_like(g, self.default_log_prior_tau_bg)

            g_llr = g - prior_shift

            if "is_tau" in train_meta:
                is_bg = (~train_meta["is_tau"].bool().to(dev)).float()
                y4 = None
            else:
                y4_src = train_meta["label_4"] if "label_4" in train_meta else train_meta["y4"]
                y4 = y4_src.long().to(dev)
                is_bg = (y4 != 2).float()
            w_ht = (
                train_meta["ht_weight"].float().to(dev).clamp_min(1e-4)
                if "ht_weight" in train_meta
                else torch.ones_like(g)
            )

            if self.total_bg_mixture:
                # Exact Bayes total-background mixture martingale (no tanh distortion in [-12, 8.5],
                # no per-process forcing, quadratic-only right-tail cap)
                exp_g = torch.exp(g_llr.clamp(-12.0, 8.5))
                tail_excess = F.relu(g_llr - self.g_cap).pow(2)

                w_bg_all = is_bg * w_ht
                w_bg_all_sum = w_bg_all.sum()
                has_bg_all = (is_bg.sum() > 0.5).float()
                mean_r_all = (w_bg_all * exp_g).sum() / w_bg_all_sum.clamp_min(1e-6)
                mean_tail_all = (w_bg_all * tail_excess).sum() / w_bg_all_sum.clamp_min(1e-6)
                loss_global = has_bg_all * ((mean_r_all - 1.0).pow(2) + self.eta_tail * mean_tail_all)

                if "regime_obs_id" not in train_meta:
                    return loss_global

                reg = train_meta["regime_obs_id"].long().to(dev).clamp(0, 3)
                total = torch.zeros((), dtype=torch.float32, device=dev)
                active_r = torch.zeros((), dtype=torch.float32, device=dev)
                for r in range(4):
                    mr = is_bg * (reg == r).float()
                    wr = mr * w_ht
                    w_sum = wr.sum()
                    use_r = (mr.sum() >= float(self.min_regime_bg)).float()
                    mean_r = (wr * exp_g).sum() / w_sum.clamp_min(1e-6)
                    mean_tail = (wr * tail_excess).sum() / w_sum.clamp_min(1e-6)
                    total = total + use_r * ((mean_r - 1.0).pow(2) + self.eta_tail * mean_tail)
                    active_r = active_r + use_r
                return torch.where(active_r > 0.5, total / active_r.clamp_min(1.0), loss_global)

            # Legacy mode (`total_bg_mixture=False`) preserved verbatim for backward compatibility
            mid = 0.5 * (self.g_min + self.g_max)
            half = 0.5 * (self.g_max - self.g_min)
            g_ratio = mid + half * torch.tanh((g_llr - mid) / half)

            if y4 is None:
                y4_src = train_meta["label_4"] if "label_4" in train_meta else train_meta["y4"]
                y4 = y4_src.long().to(dev)
            bg_pid = (
                train_meta["bg_proc_id"].long().to(dev)
                if "bg_proc_id" in train_meta
                else torch.where(y4 == 3, torch.full_like(y4, 4), y4.clamp(0, 3))
            )

            exp_g = torch.exp(g_ratio)
            tail_excess = F.relu(g_ratio - self.g_cap).pow(2) * torch.exp(0.5 * g_ratio.clamp_max(self.g_max))

            total = torch.zeros((), dtype=torch.float32, device=dev)
            active_c = torch.zeros((), dtype=torch.float32, device=dev)
            for c in range(5):
                mc = is_bg * (bg_pid == c).float()
                wc = mc * w_ht
                w_sum = wc.sum()
                has_c = (mc.sum() > 0.5).float()
                mean_r = (wc * exp_g).sum() / w_sum.clamp_min(1e-6)
                mean_tail = (wc * tail_excess).sum() / w_sum.clamp_min(1e-6)
                total = total + has_c * ((mean_r - 1.0).pow(2) + self.eta_tail * mean_tail)
                active_c = active_c + has_c
            return total / active_c.clamp_min(1.0)


# Alias matching roadmap/gen6/07 §3.1
MartingaleTailGuardLoss = MartingaleTailGuard


def telescoping_soft_quantile_kernel_fp64(
    scores: torch.Tensor,
    interior_edges: torch.Tensor,
    *,
    bandwidth_scale: float = 0.65,
    min_bandwidth: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Monotone quantile-warped equal-spaced telescoping soft-quantile kernels K_b(s) & K'_b(s) in FP64.

    Maps raw score `s` through a strictly increasing continuous piecewise-linear quantile warp
    `u(s)` such that every interior boundary `tau_b` maps to the equal-spaced knot `u(tau_b) = b`
    (`b = 1 .. B_r - 1`) with positive bin slopes `c_k = 1 / max(tau_{k+1} - tau_k, min_bandwidth)`.
    Evaluating the telescoping sigmoids in `u`-space with uniform bandwidth `Delta_u = bandwidth_scale`:
      S_b(s) = sigmoid((u(s) - b) / Delta_u)  for b = 1 .. B_r - 1
      S_0(s) = 1.0,  S_{B_r}(s) = 0.0
      K_b(s) = S_b(s) - S_{b+1}(s)  for b = 0 .. B_r - 1

    Simultaneously guarantees on ANY non-uniform edge spacing (`roadmap/gen6/07` §3.1):
      1. Exact algebraic telescoping: `sum_{b=0}^{B_r-1} K_b(s_i) == 1.0` to FP64 precision (~1e-16).
      2. Strict positivity everywhere: `K_b(s_i) > 0` for all `s_i` and all `b` (constant `Delta_u`).
      3. Exact chain-rule derivative: `K'_b(s) = (dK_b / du) * (du / ds)` summing to `0.0`.

    Args:
        scores: `(N,)` tensor of 1D continuous scores.
        interior_edges: `(B_r - 1,)` strictly increasing interior bin boundaries.

    Returns:
        K: `(N, B_r)` float64 strictly positive soft-quantile bin weights summing identically to 1.0.
        K_prime: `(N, B_r)` float64 exact analytic derivative dK_b / ds summing identically to 0.0.
    """
    dev = scores.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        s = scores.to(torch.float64)
        edges = interior_edges.to(device=dev, dtype=torch.float64)
        n_edges = int(edges.shape[0])
        if n_edges == 0:
            ones = torch.ones((s.shape[0], 1), dtype=torch.float64, device=dev)
            zeros = torch.zeros((s.shape[0], 1), dtype=torch.float64, device=dev)
            return ones, zeros

        delta_u = max(float(bandwidth_scale), min_bandwidth)
        if n_edges == 1:
            slope = torch.tensor(1.0, dtype=torch.float64, device=dev)
            u = 1.0 + (s - edges[0]) * slope
            du_ds = torch.full_like(s, 1.0)
        else:
            gaps = (edges[1:] - edges[:-1]).clamp_min(min_bandwidth)  # (n_edges - 1,)
            # Slopes c_k = 1 / gap_k for interior intervals [tau_k, tau_{k+1}];
            # left exterior uses c_0 = 1 / gap_0, right exterior uses c_{-1} = 1 / gap_{-1}
            inv_gaps = 1.0 / gaps  # (n_edges - 1,)
            c0 = inv_gaps[0]
            # Slope changes at interior knots tau_2 .. tau_{n_edges - 1} (indices 1 .. n_edges - 2)
            # At tau_1: left slope == right slope == c0 (change = 0)
            # At tau_{n_edges}: left slope == right slope == inv_gaps[-1] (change = 0)
            if n_edges > 2:
                delta_c = inv_gaps[1:] - inv_gaps[:-1]  # (n_edges - 2,)
                knots = edges[1:-1]                     # (n_edges - 2,)
                diff_k = s.unsqueeze(-1) - knots.unsqueeze(0)  # (N, n_edges - 2)
                u = 1.0 + c0 * (s - edges[0]) + (F.relu(diff_k) * delta_c.unsqueeze(0)).sum(dim=-1)
                step_k = torch.where(
                    diff_k > 0.0,
                    torch.ones_like(diff_k),
                    torch.where(diff_k == 0.0, torch.full_like(diff_k, 0.5), torch.zeros_like(diff_k)),
                )
                du_ds = (c0 + (step_k * delta_c.unsqueeze(0)).sum(dim=-1)).clamp_min(1e-9)
            else:
                # n_edges == 2: single constant positive slope across all s
                u = 1.0 + c0 * (s - edges[0])
                du_ds = torch.full_like(s, c0)

        u_knots = torch.arange(1, n_edges + 1, dtype=torch.float64, device=dev)  # (n_edges,)
        z = (u.unsqueeze(-1) - u_knots.unsqueeze(0)) / delta_u  # (N, n_edges)
        sig = torch.sigmoid(z)
        dsig_ds = (sig * (1.0 - sig) / delta_u) * du_ds.unsqueeze(-1)

        ones_col = torch.ones((s.shape[0], 1), dtype=torch.float64, device=dev)
        zeros_col = torch.zeros((s.shape[0], 1), dtype=torch.float64, device=dev)
        s_ext = torch.cat([ones_col, sig, zeros_col], dim=-1)        # (N, B_r + 1)
        ds_ext = torch.cat([zeros_col, dsig_ds, zeros_col], dim=-1)  # (N, B_r + 1)

        k_mat = s_ext[:, :-1] - s_ext[:, 1:]      # (N, B_r), strictly > 0 & telescoping sum == 1.0!
        kp_mat = ds_ext[:, :-1] - ds_ext[:, 1:]   # (N, B_r), telescoping sum == 0.0!
        return k_mat, kp_mat


class UnbinnedProfileINFERNOv2Loss(nn.Module):
    """Unbinned Profile Fisher INFERNO-v2 Loss locked strictly to IEEE-FP64 (`torch.float64`).

    Implements roadmap/gen6/07 §3.1 item 3 verbatim:
    - Exact 4-regime 2t HL-LHC yields (`mc8588_exact`: sum S_r = 40.0, sum B_{r,c} = 13,300.0).
    - Boundary-indexed shared-bandwidth `Delta^{edge}_{r,b}` telescoping soft-quantile kernels
      `K_b(s_i)` with `|sum_b K_b(s_i) - 1| < 1e-6` and exact continuity derivative `K'_b(s_i)`.
    - Differentiable Fisher information matrix `I_batch_fp64 (1+P, 1+P)` in FP64 with Gaussian
      unit prior `I_P` added ONLY to nuisance sub-block `[1:, 1:]` (NEVER to `[0, 0]`).
    - Unbiased EMA-inverse stochastic gradient estimator eliminating Jensen inversion bias:
        `inv_col0 = torch.linalg.solve(I_bar_fp64, e0_fp64)`
        `loss_inferno = -(inv_col0 @ I_batch_fp64 @ inv_col0)`
      Satisfying Schur complement inequality `z0_prof <= z0_stat + 1e-6`!
    """

    def __init__(
        self,
        n_nuis: int = 6,
        *,
        n_bins_per_regime: int = 8,
        ema_beta: float = 0.05,
        bandwidth_scale: float = 0.65,
        mu_asimov: float = 1.0,
        rate_syst_sigma: float = 0.10,
        scale_invariant_log_var: bool = False,
        tail_refined_quantiles: bool = False,
        nuis_delta_clip: float | None = None,
    ) -> None:
        super().__init__()
        self.n_nuis = int(n_nuis)
        self.n_bins_per_regime = int(n_bins_per_regime)
        self.ema_beta = float(ema_beta)
        self.bandwidth_scale = float(bandwidth_scale)
        self.mu_asimov = float(mu_asimov)
        self.rate_syst_sigma = float(rate_syst_sigma)
        self.scale_invariant_log_var = bool(scale_invariant_log_var)
        self.tail_refined_quantiles = bool(tail_refined_quantiles)
        if nuis_delta_clip is None:
            self.nuis_delta_clip = 5.0 if self.tail_refined_quantiles else 0.0
        else:
            self.nuis_delta_clip = float(nuis_delta_clip)

        self.register_buffer("sig_2t_by_reg", torch.tensor(MC8588_EXACT_SIG_2T, dtype=torch.float64))
        self.register_buffer("bg_2t_by_reg_proc", torch.tensor(MC8588_EXACT_BG_2T, dtype=torch.float64))
        # Default quantile edges per regime (4, B_r - 1); dynamically updated from HTScoreBank / batch
        init_edges = torch.linspace(-3.0, 3.0, max(1, n_bins_per_regime - 1), dtype=torch.float64)
        self.register_buffer("regime_edges_fp64", init_edges.unsqueeze(0).repeat(4, 1))
        # EMA Fisher matrix I_bar_fp64 (1+P, 1+P)
        dim = 1 + self.n_nuis
        self.register_buffer("i_bar_fp64", torch.eye(dim, dtype=torch.float64))
        self.register_buffer("i_bar_initialized", torch.tensor(False, dtype=torch.bool))

    def _quantile_grid(self, n_edges: int, dev: torch.device) -> torch.Tensor:
        if self.tail_refined_quantiles:
            if n_edges == 7:
                return torch.tensor(
                    [0.25, 0.55, 0.80, 0.92, 0.97, 0.99, 0.997],
                    dtype=torch.float64,
                    device=dev,
                )
            return 1.0 - torch.logspace(
                math.log10(0.75), math.log10(0.003), n_edges, dtype=torch.float64, device=dev
            )
        return torch.linspace(
            1.0 / (n_edges + 1), float(n_edges) / (n_edges + 1), n_edges, dtype=torch.float64, device=dev
        )

    @torch.no_grad()
    def update_edges_from_scores(
        self,
        scores: torch.Tensor,
        regime_obs_id: torch.Tensor,
        is_sig: torch.Tensor | None = None,
    ) -> None:
        """Anchor interior soft-quantile boundaries per regime from score bank (zero GPU-CPU sync!).

        When `tail_refined_quantiles=True`, uses tail-focused quantiles `[0.25, 0.55, 0.80, 0.92,
        0.97, 0.99, 0.997]` computed on background scores (`~is_sig`) when `is_sig` is supplied.
        """
        dev = scores.device
        s_f = scores.detach().to(torch.float64).reshape(-1)
        reg = regime_obs_id.long().to(dev).reshape(-1)
        n_edges = self.regime_edges_fp64.shape[1]
        n_tot = int(s_f.shape[0])
        if n_edges == 0 or n_tot == 0:
            return
        qs = self._quantile_grid(n_edges, dev)
        min_gap = 0.05
        min_cnt = max(25.0, float(n_edges + 2))
        big_val = torch.tensor(1e12, dtype=torch.float64, device=dev)

        # Global fallback quantiles (background-only when tail_refined_quantiles & is_sig provided)
        g_all_edges = torch.quantile(s_f, qs)
        for idx in range(1, n_edges):
            g_all_edges[idx] = torch.maximum(g_all_edges[idx], g_all_edges[idx - 1] + min_gap)

        if self.tail_refined_quantiles and is_sig is not None:
            bg_mask = ~is_sig.detach().bool().to(dev).reshape(-1)
            bg_cnt = bg_mask.to(torch.float64).sum()
            s_bg_masked = torch.where(bg_mask, s_f, big_val)
            s_bg_sorted, _ = torch.sort(s_bg_masked)
            pos_bg = qs * (bg_cnt - 1.0).clamp_min(0.0)
            lo_bg = pos_bg.floor().long().clamp(0, n_tot - 1)
            hi_bg = pos_bg.ceil().long().clamp(0, n_tot - 1)
            frac_bg = pos_bg - lo_bg.to(torch.float64)
            g_bg_edges = s_bg_sorted[lo_bg] * (1.0 - frac_bg) + s_bg_sorted[hi_bg] * frac_bg
            for idx in range(1, n_edges):
                g_bg_edges[idx] = torch.maximum(g_bg_edges[idx], g_bg_edges[idx - 1] + min_gap)
            g_edges = torch.where(bg_cnt >= min_cnt, g_bg_edges, g_all_edges)
        else:
            bg_mask = None
            g_edges = g_all_edges

        for r in range(4):
            mr = (reg == r) & bg_mask if bg_mask is not None else (reg == r)
            cnt = mr.to(torch.float64).sum()
            # Zero-sync masked quantile via sorting with +1e12 sentinel for non-regime entries
            s_masked = torch.where(mr, s_f, big_val)
            s_sorted, _ = torch.sort(s_masked)
            pos = qs * (cnt - 1.0).clamp_min(0.0)
            lo = pos.floor().long().clamp(0, n_tot - 1)
            hi = pos.ceil().long().clamp(0, n_tot - 1)
            frac = pos - lo.to(torch.float64)
            r_edges = s_sorted[lo] * (1.0 - frac) + s_sorted[hi] * frac
            for idx in range(1, n_edges):
                r_edges[idx] = torch.maximum(r_edges[idx], r_edges[idx - 1] + min_gap)
            use_r = cnt >= min_cnt
            self.regime_edges_fp64[r].copy_(torch.where(use_r, r_edges, g_edges))

    @torch.no_grad()
    def warm_start_fisher(
        self,
        scores: torch.Tensor,
        delta_g_nuis: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
        *,
        chunk_size: int = 32768,
    ) -> dict[str, torch.Tensor]:
        """Exact 1-pass full-cache FP64 Fisher matrix warm-start for `i_bar_fp64`."""
        dev = self.regime_edges_fp64.device
        n_tot = int(scores.shape[0])
        if n_tot == 0:
            inv_00 = torch.tensor(1.0, dtype=torch.float64, device=dev)
            return {
                "i_full_fp64": self.i_bar_fp64.detach().clone(),
                "z0_prof": torch.tensor(1.0, dtype=torch.float64, device=dev),
                "z0_stat": torch.tensor(1.0, dtype=torch.float64, device=dev),
                "inv_00": inv_00,
            }

        if "is_tau" in train_meta:
            is_sig_all = train_meta["is_tau"].detach().bool().reshape(-1)
        elif "label_4" in train_meta:
            is_sig_all = train_meta["label_4"].detach().long().reshape(-1) == 2
        else:
            is_sig_all = train_meta["y4"].detach().long().reshape(-1) == 2

        reg_all = (
            train_meta["regime_obs_id"].detach().long().reshape(-1).clamp(0, 3)
            if "regime_obs_id" in train_meta
            else torch.full((n_tot,), 2, dtype=torch.long)
        )
        bg_pid_all = train_meta.get("bg_proc_id")
        if bg_pid_all is not None:
            bg_pid_all = bg_pid_all.detach().long().reshape(-1).clamp(0, 4)
        ht_w_all = train_meta.get("ht_weight")
        if ht_w_all is not None:
            ht_w_all = ht_w_all.detach().to(torch.float64).reshape(-1).clamp_min(1e-6)
        rate_all = train_meta.get("rate_nuis_d_log_w")
        d_log_w_all = train_meta.get("d_log_w_d_nu")

        p_shape = int(delta_g_nuis.shape[1])
        p_dlog = int(d_log_w_all.shape[1]) if d_log_w_all is not None else 0
        p_rate = int(rate_all.shape[1]) if rate_all is not None else 0
        p_shape_eff = p_shape if (p_dlog == 0 or p_dlog == p_shape) else (p_shape + p_dlog)
        p_tot = p_shape_eff + p_rate
        n_bins = int(self.regime_edges_fp64.shape[1]) + 1

        # Pass A (lightweight vector sums): exact full-dataset physical normalization denominators
        sig_denom = torch.zeros((4,), dtype=torch.float64, device=dev)
        bg_denom_rc = torch.zeros((4, 5), dtype=torch.float64, device=dev)
        bg_denom_r = torch.zeros((4,), dtype=torch.float64, device=dev)
        cs = max(1, int(chunk_size))
        for st in range(0, n_tot, cs):
            sl = slice(st, min(n_tot, st + cs))
            sig_m = is_sig_all[sl].to(device=dev, dtype=torch.float64)
            bg_m = 1.0 - sig_m
            reg_c = reg_all[sl].to(dev)
            w_c = ht_w_all[sl].to(dev) if ht_w_all is not None else torch.ones_like(sig_m)
            bp_c = bg_pid_all[sl].to(dev) if bg_pid_all is not None else None
            for r in range(4):
                mr = (reg_c == r).to(torch.float64)
                sig_denom[r] += (mr * sig_m * w_c).sum()
                if bp_c is not None:
                    for c in range(5):
                        bg_denom_rc[r, c] += (mr * bg_m * (bp_c == c).to(torch.float64) * w_c).sum()
                else:
                    bg_denom_r[r] += (mr * bg_m * w_c).sum()

        # Pass B: accumulate exact J_all (4, B_r, 1 + P_tot) and N_bar_all (4, B_r)
        s_bar_all = torch.zeros((4, n_bins), dtype=torch.float64, device=dev)
        b_bar_all = torch.zeros((4, n_bins), dtype=torch.float64, device=dev)
        j_nu_all = torch.zeros((4, n_bins, p_tot), dtype=torch.float64, device=dev)

        for st in range(0, n_tot, cs):
            sl = slice(st, min(n_tot, st + cs))
            s_c = scores[sl].detach().to(device=dev, dtype=torch.float64)
            dg_c = delta_g_nuis[sl].detach().to(device=dev, dtype=torch.float64)
            if self.nuis_delta_clip > 0.0:
                dg_c = self.nuis_delta_clip * torch.tanh(dg_c / self.nuis_delta_clip)
            sig_m = is_sig_all[sl].to(device=dev, dtype=torch.float64)
            bg_m = 1.0 - sig_m
            reg_c = reg_all[sl].to(dev)
            w_c = ht_w_all[sl].to(dev) if ht_w_all is not None else torch.ones_like(sig_m)
            bp_c = bg_pid_all[sl].to(dev) if bg_pid_all is not None else None
            dlw_c = d_log_w_all[sl].detach().to(device=dev, dtype=torch.float64) if d_log_w_all is not None else None
            rw_c = rate_all[sl].detach().to(device=dev, dtype=torch.float64) if rate_all is not None else None

            for r in range(4):
                mr = (reg_c == r).to(torch.float64)
                k_mat, kp_mat = telescoping_soft_quantile_kernel_fp64(
                    s_c, self.regime_edges_fp64[r], bandwidth_scale=self.bandwidth_scale
                )
                has_sig_r = (sig_denom[r] > 1e-12).to(torch.float64)
                w_sig_phys = (mr * sig_m * w_c) * (self.sig_2t_by_reg[r] / sig_denom[r].clamp_min(1e-12)) * has_sig_r
                if bp_c is not None:
                    w_bg_phys = torch.zeros_like(s_c)
                    for c in range(5):
                        has_rc = (bg_denom_rc[r, c] > 1e-12).to(torch.float64)
                        w_rc = mr * bg_m * (bp_c == c).to(torch.float64) * w_c
                        w_bg_phys = w_bg_phys + w_rc * (self.bg_2t_by_reg_proc[r, c] / bg_denom_rc[r, c].clamp_min(1e-12)) * has_rc
                else:
                    has_bg_r = (bg_denom_r[r] > 1e-12).to(torch.float64)
                    bg_tot_r = self.bg_2t_by_reg_proc[r].sum()
                    w_bg_phys = (mr * bg_m * w_c) * (bg_tot_r / bg_denom_r[r].clamp_min(1e-12)) * has_bg_r

                w_tot_phys = self.mu_asimov * w_sig_phys + w_bg_phys
                s_bar_all[r] += torch.einsum("i,ib->b", w_sig_phys, k_mat)
                b_bar_all[r] += torch.einsum("i,ib->b", w_bg_phys, k_mat)

                j_shape = torch.einsum("i,ib,ik->bk", w_tot_phys, kp_mat, dg_c)
                if dlw_c is not None:
                    j_rate_in = torch.einsum("ik,ib->bk", w_tot_phys.unsqueeze(-1) * dlw_c, k_mat)
                    j_nu = j_shape + j_rate_in if j_rate_in.shape[-1] == p_shape else torch.cat([j_shape, j_rate_in], dim=-1)
                else:
                    j_nu = j_shape
                if rw_c is not None:
                    j_rate_sep = torch.einsum("ik,ib->bk", w_tot_phys.unsqueeze(-1) * rw_c, k_mat)
                    j_nu = torch.cat([j_nu, j_rate_sep], dim=-1)
                j_nu_all[r] += j_nu

        n_bar_all = (self.mu_asimov * s_bar_all + b_bar_all).clamp_min(1e-6)
        j_all = torch.cat([s_bar_all.unsqueeze(-1), j_nu_all], dim=-1)  # (4, B_r, 1 + P_tot)
        inv_n = 1.0 / n_bar_all
        i_full = torch.einsum("rba,rb,rbc->ac", j_all, inv_n, j_all)
        i_full = 0.5 * (i_full + i_full.transpose(0, 1))
        prior = torch.zeros_like(i_full)
        if p_tot > 0:
            prior[1:, 1:] = torch.eye(p_tot, dtype=torch.float64, device=dev)
        i_full = i_full + prior

        if self.i_bar_fp64.shape[0] != i_full.shape[0]:
            self.i_bar_fp64 = i_full.detach().clone()
        else:
            self.i_bar_fp64.copy_(i_full.detach())
        self.i_bar_initialized.fill_(True)

        i_solve = i_full.clone()
        i_solve[0, 0] = torch.where(
            i_solve[0, 0] > 1e-12, i_solve[0, 0], torch.tensor(1e-6, dtype=torch.float64, device=dev)
        )
        e0 = torch.zeros((i_solve.shape[0],), dtype=torch.float64, device=dev)
        e0[0] = 1.0
        inv_col0 = torch.linalg.solve(i_solve, e0)
        inv_00 = inv_col0[0].clamp_min(1e-12)
        return {
            "i_full_fp64": i_full.detach(),
            "z0_prof": torch.rsqrt(inv_00).detach(),
            "z0_stat": torch.sqrt(i_solve[0, 0].clamp_min(1e-12)).detach(),
            "inv_00": inv_00.detach(),
        }

    def compute_fisher_fp64(
        self,
        scores: torch.Tensor,
        delta_g_nuis: torch.Tensor,
        is_sig: torch.Tensor,
        regime_obs_id: torch.Tensor,
        *,
        bg_proc_id: torch.Tensor | None = None,
        ht_weight: torch.Tensor | None = None,
        d_log_w_d_nu: torch.Tensor | None = None,
        rate_nuis_d_log_w: torch.Tensor | None = None,
        edges_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Assemble exact FP64 batch Fisher matrix `I_batch_fp64 (1+P, 1+P)` via soft-quantile kernels."""
        dev = scores.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s = scores.to(torch.float64)  # (B,)
            dg = delta_g_nuis.to(torch.float64)  # (B, P_shape)
            if self.nuis_delta_clip > 0.0:
                dg = self.nuis_delta_clip * torch.tanh(dg / self.nuis_delta_clip)
            p_shape = dg.shape[1]
            p_rate = int(rate_nuis_d_log_w.shape[1]) if rate_nuis_d_log_w is not None else 0
            p_nuis = p_shape + p_rate
            sig_m = is_sig.to(device=dev, dtype=torch.float64)
            bg_m = 1.0 - sig_m
            reg = regime_obs_id.long().to(dev).clamp(0, 3)
            w_base = (
                ht_weight.to(device=dev, dtype=torch.float64).clamp_min(1e-6)
                if ht_weight is not None
                else torch.ones_like(s)
            )

            edges_all = (
                edges_override.to(device=dev, dtype=torch.float64)
                if edges_override is not None
                else self.regime_edges_fp64
            )
            j_list = []
            n_bar_list = []

            for r in range(4):
                mr = (reg == r).to(torch.float64)
                edges_r = edges_all[r] if edges_all.ndim == 2 else edges_all
                k_mat, kp_mat = telescoping_soft_quantile_kernel_fp64(
                    s, edges_r, bandwidth_scale=self.bandwidth_scale
                )  # (B, B_r)

                # Normalize physical 2t weights within regime r (exact mc8588_exact yields!)
                w_sig_raw = mr * sig_m * w_base
                sig_sum = w_sig_raw.sum()
                has_sig_r = (sig_sum > 1e-12).to(torch.float64)
                w_sig_phys = w_sig_raw * (self.sig_2t_by_reg[r] / sig_sum.clamp_min(1e-12)) * has_sig_r

                if bg_proc_id is not None:
                    bpid = bg_proc_id.long().to(dev).clamp(0, 4)
                    w_bg_phys = torch.zeros_like(s)
                    for c in range(5):
                        w_rc = mr * bg_m * (bpid == c).to(torch.float64) * w_base
                        rc_sum = w_rc.sum()
                        has_rc = (rc_sum > 1e-12).to(torch.float64)
                        w_bg_phys = w_bg_phys + w_rc * (self.bg_2t_by_reg_proc[r, c] / rc_sum.clamp_min(1e-12)) * has_rc
                else:
                    w_bg_raw = mr * bg_m * w_base
                    bg_sum = w_bg_raw.sum()
                    has_bg_r = (bg_sum > 1e-12).to(torch.float64)
                    bg_tot_r = self.bg_2t_by_reg_proc[r].sum()
                    w_bg_phys = w_bg_raw * (bg_tot_r / bg_sum.clamp_min(1e-12)) * has_bg_r

                w_tot_phys = self.mu_asimov * w_sig_phys + w_bg_phys  # (B,)

                # Soft yields per bin
                s_bar = torch.einsum("i,ib->b", w_sig_phys, k_mat)  # (B_r,)
                b_bar = torch.einsum("i,ib->b", w_bg_phys, k_mat)   # (B_r,)
                n_bar = (self.mu_asimov * s_bar + b_bar).clamp_min(1e-6)  # (B_r,)

                # Derivative wrt signal strength mu: J_{r, b, 0} = S_bar_{r, b}
                j_mu = s_bar.unsqueeze(-1)  # (B_r, 1)

                # Derivative wrt detector shape nuisances nu_k:
                # J_{r, b, k} = sum_i w_i^phys K'_b(s_i) delta_k g(x_i)
                j_shape = torch.einsum("i,ib,ik->bk", w_tot_phys, kp_mat, dg)  # (B_r, P_shape)
                if d_log_w_d_nu is not None:
                    dw = w_tot_phys.unsqueeze(-1) * d_log_w_d_nu.to(device=dev, dtype=torch.float64)
                    j_rate_in = torch.einsum("ik,ib->bk", dw, k_mat)
                    if j_rate_in.shape[-1] == p_shape:
                        j_nu = j_shape + j_rate_in
                    else:
                        j_nu = torch.cat([j_shape, j_rate_in], dim=-1)
                else:
                    j_nu = j_shape

                # Separate physical rate nuisances (charm_norm, nc_norm, flux_ratio) NEVER conflated onto shape cols!
                if rate_nuis_d_log_w is not None:
                    dw_r = w_tot_phys.unsqueeze(-1) * rate_nuis_d_log_w.to(device=dev, dtype=torch.float64)
                    j_rate_sep = torch.einsum("ik,ib->bk", dw_r, k_mat)  # (B_r, P_rate)
                    j_nu = torch.cat([j_nu, j_rate_sep], dim=-1)

                j_r = torch.cat([j_mu, j_nu], dim=-1)  # (B_r, 1 + P_tot)
                j_list.append(j_r)
                n_bar_list.append(n_bar)

            j_all = torch.stack(j_list, dim=0)         # (4, B_r, 1 + P_tot)
            n_bar_all = torch.stack(n_bar_list, dim=0) # (4, B_r)
            p_tot = j_all.shape[-1] - 1

            # Exact FP64 Fisher information matrix I_batch = sum_{r,b} (J_{r,b} J_{r,b}^T) / N_bar_{r,b}
            inv_n = 1.0 / n_bar_all.clamp_min(1e-6)
            i_batch = torch.einsum("rba,rb,rbc->ac", j_all, inv_n, j_all)
            # Symmetrize explicitly
            i_batch = 0.5 * (i_batch + i_batch.transpose(0, 1))
            # Add Gaussian unit prior I_P STRICTLY to nuisance sub-block [1:, 1:] (NEVER to [0, 0]!)
            prior = torch.zeros_like(i_batch)
            if p_tot > 0:
                prior[1:, 1:] = torch.eye(p_tot, dtype=torch.float64, device=dev)
            i_batch = i_batch + prior
            return i_batch, j_all, n_bar_all

    def forward(
        self,
        scores: torch.Tensor,
        delta_g_nuis: torch.Tensor,
        train_meta: Mapping[str, torch.Tensor],
        *,
        update_ema: bool = True,
        edges_override: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Compute unbiased EMA-inverse FP64 Profile INFERNO-v2 loss & diagnostics.

        Returns:
            loss_inferno: scalar float64/float32 tensor `-(inv_col0 @ I_batch_fp64 @ inv_col0)`
                whose gradient matches `d/dphi [I^{-1}]_{0, 0}` without Jensen inversion bias.
            diag: dict containing `i_batch_fp64`, `i_bar_fp64`, `z0_prof`, `z0_stat`, `inv_00`.
        """
        dev = scores.device
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            if "is_tau" in train_meta:
                is_sig = train_meta["is_tau"].bool().to(dev)
            elif "label_4" in train_meta:
                is_sig = train_meta["label_4"].long().to(dev) == 2
            else:
                is_sig = train_meta["y4"].long().to(dev) == 2
            reg = (
                train_meta["regime_obs_id"].long().to(dev)
                if "regime_obs_id" in train_meta
                else torch.full((scores.shape[0],), 2, dtype=torch.long, device=dev)
            )
            bg_pid = train_meta.get("bg_proc_id")
            ht_w = train_meta.get("ht_weight")
            d_log_w = train_meta.get("d_log_w_d_nu")
            rate_d_log_w = train_meta.get("rate_nuis_d_log_w")

            i_batch, _, _ = self.compute_fisher_fp64(
                scores,
                delta_g_nuis,
                is_sig,
                reg,
                bg_proc_id=bg_pid,
                ht_weight=ht_w,
                d_log_w_d_nu=d_log_w,
                rate_nuis_d_log_w=rate_d_log_w,
                edges_override=edges_override,
            )

            dim = i_batch.shape[0]
            if self.i_bar_fp64.shape[0] != dim:
                self.i_bar_fp64 = i_batch.detach().clone()
                self.i_bar_initialized.fill_(True)
            elif update_ema:
                with torch.no_grad():
                    new_bar = torch.where(
                        self.i_bar_initialized,
                        (1.0 - self.ema_beta) * self.i_bar_fp64 + self.ema_beta * i_batch.detach(),
                        i_batch.detach(),
                    )
                    self.i_bar_fp64.copy_(new_bar)
                    self.i_bar_initialized.fill_(True)

            # Use current I_bar_fp64 (or I_batch.detach() if update_ema=False and uninitialized)
            i_ref = self.i_bar_fp64.detach() if update_ema else i_batch.detach()
            # Ensure invertible only if I_00 == 0 on an all-background micro-batch (zero damping when I_00 > 0!)
            i_solve = i_ref.clone()
            i_solve[0, 0] = torch.where(i_solve[0, 0] > 1e-12, i_solve[0, 0], torch.tensor(1e-6, dtype=torch.float64, device=dev))

            e0 = torch.zeros((dim,), dtype=torch.float64, device=dev)
            e0[0] = 1.0
            inv_col0 = torch.linalg.solve(i_solve, e0).detach()  # (1 + P,) detached FP64

            inv_00 = inv_col0[0].clamp_min(1e-12)
            # Exact unbiased stochastic gradient of [I^{-1}]_{0, 0} (or log [I^{-1}]_{0, 0} when scale_invariant_log_var=True):
            # - scale_invariant_log_var=False: d/dphi [I^{-1}]_{0,0} = -(v_0^T (dI/dphi) v_0)
            # - scale_invariant_log_var=True:  d/dphi log [I^{-1}]_{0,0} = -2 d/dphi log Z0_prof = -(v_0^T (dI/dphi) v_0) / v_{0,0}
            quad = inv_col0 @ i_batch @ inv_col0
            loss_inferno_fp64 = -(quad / inv_00) if self.scale_invariant_log_var else -quad

            z0_prof = torch.rsqrt(inv_00)
            z0_stat = torch.sqrt(i_solve[0, 0].clamp_min(1e-12))

            return loss_inferno_fp64.float(), {
                "i_batch_fp64": i_batch.detach(),
                "i_bar_fp64": i_solve.detach(),
                "z0_prof": z0_prof.detach(),
                "z0_stat": z0_stat.detach(),
                "inv_00": inv_00.detach(),
            }
