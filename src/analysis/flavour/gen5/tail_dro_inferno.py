"""Gen5 Phase 0: Strictly decoupled frozen-backbone spectral-norm (L <= 2) dual-band
Rockafellar-Uryasev [0.1%, 1%] KL-DRO rare-tau head + full-dataset frozen-latent INFERNO.

Implements Deliverable C Scheme 1 Eq. (83-84) & Scheme 5 Eq. (623) with zero Stage 329 bugs:
  - 100% frozen backbone (`stop_grad` enforced structurally inside forward).
  - Spectral-norm bounded MLP (Lipschitz constant L <= 2.0) preventing single-hit tail spikes.
  - Joint minimization over (psi_NP, eta_1, eta_2) across BOTH 1% and 0.1% FPR bands using
    exact Horvitz-Thompson importance-weighted ScoreBank (M <= 65,536).
  - Zero `-4.423` shift into `6 * tanh(s / 6)` saturation; KL anchor lambda_kl >= 1.50.
  - Exact full-dataset differentiable Fisher-information INFERNO loss maximizing profiled Z_0^sys.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import spectral_norm

from analysis.flavour.gen5.losses_and_health import BACKGROUND_PROCESS_NAMES


class LipschitzLinear(nn.Module):
    """Linear layer with spectral norm strictly capped at `max_lip` (<= 2.0)."""

    def __init__(self, in_features: int, out_features: int, *, max_lip: float = 1.4, bias: bool = True) -> None:
        super().__init__()
        self.max_lip = float(max_lip)
        self.linear = spectral_norm(nn.Linear(in_features, out_features, bias=bias))
        # Learnable scale bounded smoothly in (0, max_lip] via sigmoid
        self.raw_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def effective_lipschitz(self) -> float:
        return float((self.max_lip * torch.sigmoid(self.raw_scale)).item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.max_lip * torch.sigmoid(self.raw_scale.float()).to(x.dtype)
        return self.linear(x) * scale


class SpectralNormNPHead(nn.Module):
    """Decoupled 100%-frozen-backbone spectral-norm (L <= 2.0) rare-tau & INFERNO head.

    Takes strictly detached backbone latent `z_backbone` (plus optional detached physics
    summaries), ensuring ZERO gradient flows back into the trunk.
    Total Lipschitz bound: L_1 * L_2 <= sqrt(max_lip) * sqrt(max_lip) = max_lip <= 2.0
    (since SiLU has max derivative ~1.10, we set per-layer bound <= sqrt(max_lip / 1.10)).
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 128,
        *,
        max_lipschitz: float = 2.0,
        n_inferno_bins: int = 12,
        inferno_temp: float = 0.25,
    ) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_lipschitz = float(max_lipschitz)
        self.n_inferno_bins = int(n_inferno_bins)
        self.inferno_temp = float(inferno_temp)

        # SiLU max derivative is ~1.10; enforce L1 * 1.10 * L2 <= max_lipschitz
        per_layer_lip = math.sqrt(max(0.25, self.max_lipschitz / 1.10))
        self.in_norm = nn.LayerNorm(in_dim)
        self.fc1 = LipschitzLinear(in_dim, hidden_dim, max_lip=per_layer_lip)
        self.fc2 = LipschitzLinear(hidden_dim, 1, max_lip=per_layer_lip)
        # Residual scalar connection from reference canonical log-odds (bounded <= 1.0)
        self.ref_alpha_raw = nn.Parameter(torch.tensor(2.2, dtype=torch.float32))
        self.bias_out = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        # Optional Stage-2 differentiable INFERNO soft-binning readout
        self.inferno_proj = LipschitzLinear(hidden_dim, n_inferno_bins, max_lip=per_layer_lip)

    def upper_lipschitz_bound(self) -> float:
        return self.fc1.effective_lipschitz() * 1.10 * self.fc2.effective_lipschitz()

    def forward(
        self,
        z_backbone: torch.Tensor,
        s_ref: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # Hard architectural stop_grad: backbone CANNOT receive tail gradients
        z = z_backbone.detach().float()
        h = F.silu(self.fc1(self.in_norm(z)))
        delta_s = self.fc2(h).squeeze(-1) + self.bias_out
        if s_ref is not None:
            alpha = torch.sigmoid(self.ref_alpha_raw.float())
            s_np = alpha * s_ref.detach().float() + delta_s
        else:
            s_np = delta_s
        bin_logits = self.inferno_proj(h) / max(self.inferno_temp, 1e-3)
        bin_probs = F.softmax(bin_logits, dim=-1)
        return {
            's_np': s_np,
            'delta_s': delta_s,
            'inferno_logits': bin_logits,
            'inferno_probs': bin_probs,
        }


class HTScoreBank(nn.Module):
    """Horvitz-Thompson importance-weighted circular ScoreBank (M <= 65,536) for tail KL-DRO."""

    def __init__(self, capacity: int = 65536) -> None:
        super().__init__()
        self.capacity = int(capacity)
        self.register_buffer('bg_scores', torch.zeros(self.capacity, dtype=torch.float32))
        self.register_buffer('bg_weights', torch.zeros(self.capacity, dtype=torch.float32))
        self.register_buffer('bg_valid', torch.zeros(self.capacity, dtype=torch.bool))
        self.register_buffer('ptr', torch.zeros(1, dtype=torch.long))

    @torch.no_grad()
    def reset(self) -> None:
        self.bg_scores.zero_()
        self.bg_weights.zero_()
        self.bg_valid.zero_()
        self.ptr.zero_()

    @torch.no_grad()
    def enqueue(
        self,
        scores: torch.Tensor,
        is_tau: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> None:
        bg_m = ~is_tau.bool()
        if not bg_m.any():
            return
        sc = scores.detach().float()[bg_m]
        w = (
            weights.detach().float().clamp_min(0.0)[bg_m]
            if weights is not None
            else torch.ones_like(sc)
        )
        n = int(sc.numel())
        if n >= self.capacity:
            self.bg_scores.copy_(sc[-self.capacity:])
            self.bg_weights.copy_(w[-self.capacity:])
            self.bg_valid.fill_(True)
            self.ptr.zero_()
            return
        p = int(self.ptr.item())
        end = p + n
        if end <= self.capacity:
            self.bg_scores[p:end] = sc
            self.bg_weights[p:end] = w
            self.bg_valid[p:end] = True
        else:
            first = self.capacity - p
            self.bg_scores[p:] = sc[:first]
            self.bg_weights[p:] = w[:first]
            self.bg_valid[p:] = True
            rem = n - first
            self.bg_scores[:rem] = sc[first:]
            self.bg_weights[:rem] = w[first:]
            self.bg_valid[:rem] = True
        self.ptr[0] = end % self.capacity

    def get_valid(self) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.bg_valid
        return self.bg_scores[m], self.bg_weights[m]

    @torch.no_grad()
    def kish_n_eff(self) -> float:
        _, w = self.get_valid()
        if w.numel() == 0:
            return 0.0
        w64 = w.double()
        denom = float((w64 * w64).sum().item())
        if denom <= 1e-30:
            return 0.0
        return float((w64.sum().item() ** 2) / denom)


def weighted_quantile_torch(values: torch.Tensor, weights: torch.Tensor, q: float) -> float:
    """Exact Horvitz-Thompson weighted quantile in FP64."""
    if values.numel() == 0:
        return 0.0
    v, order = torch.sort(values.detach().double())
    w = weights.detach().double().clamp_min(0.0)[order]
    tot = float(w.sum().item())
    if tot <= 1e-30:
        return float(torch.quantile(v, q).item())
    cdf = torch.cumsum(w, dim=0) / tot
    idx = int(torch.searchsorted(cdf, torch.tensor(float(q), dtype=torch.float64, device=v.device)).item())
    idx = max(0, min(idx, int(v.numel()) - 1))
    return float(v[idx].item())


@dataclass
class RUKLDROConfig:
    """Hyperparameters for decoupled frozen-backbone dual-band [0.1%, 1%] RU-KL-DRO."""

    fpr_bands: tuple[float, float] = (0.01, 0.001)
    band_alphas: tuple[float, float] = (0.60, 0.40)
    band_lambdas: tuple[float, float] = (1.50, 1.50)
    dro_temp: float = 0.25
    pos_temp: float = 0.35
    pos_margin: float = 0.15
    lambda_kl: float = 1.50
    detach_eta_in_pos: bool = True
    bank_capacity: int = 65536
    lr: float = 1.5e-3
    eta_lr: float = 1.5e-2
    weight_decay: float = 1.0e-4
    batch_size: int = 512
    epochs: int = 12
    grad_clip: float = 2.0
    seed: int = 42


def compute_ru_kl_dro_loss(
    s_np: torch.Tensor,
    s_ref: torch.Tensor,
    is_tau: torch.Tensor,
    eta_params: torch.Tensor,
    *,
    weights: torch.Tensor | None = None,
    bank: HTScoreBank | None = None,
    cfg: RUKLDROConfig | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Joint Rockafellar-Uryasev CVaR / KL-DRO minimization across dual FPR bands (Scheme 1 Eq. 83-84).

    Strictly convex in `eta_m`, with unique stationary point at the smooth HT-weighted
    (1 - beta_m)-quantile of background scores. Operates on unshifted log-odds (zero tanh clipping).
    """
    c = cfg or RUKLDROConfig()
    with torch.amp.autocast(device_type=s_np.device.type, enabled=False):
        sc = s_np.float()
        sr = s_ref.detach().float()
        pos_m = is_tau.bool()
        neg_m = ~pos_m
        w = (
            weights.float().clamp_min(0.0)
            if weights is not None
            else torch.ones_like(sc)
        )

        # Combine live batch backgrounds (with gradients) + detached HT ScoreBank
        bg_live_s = sc[neg_m]
        bg_live_w = w[neg_m]
        if bank is not None:
            bk_s, bk_w = bank.get_valid()
            if bk_s.numel() > 0:
                bg_all_s = torch.cat([bg_live_s, bk_s.detach()], dim=0)
                bg_all_w = torch.cat([bg_live_w, bk_w.detach()], dim=0)
            else:
                bg_all_s, bg_all_w = bg_live_s, bg_live_w
        else:
            bg_all_s, bg_all_w = bg_live_s, bg_live_w

        w_bg_tot = bg_all_w.sum().clamp_min(1e-8)
        tau_d = float(max(c.dro_temp, 1e-3))
        tau_p = float(max(c.pos_temp, 1e-3))

        loss_pos_tot = sc.sum() * 0.0
        loss_ru_tot = sc.sum() * 0.0
        stats: dict[str, float] = {}

        for m_idx, (beta_m, alpha_m, lam_m) in enumerate(zip(c.fpr_bands, c.band_alphas, c.band_lambdas)):
            eta_m = eta_params[m_idx].float()
            # Strictly convex Rockafellar-Uryasev upper bound on CVaR_{beta_m}(s_bg)
            if bg_all_s.numel() > 0:
                u_bg = (bg_all_s - eta_m) / tau_d
                phi_bg = tau_d * F.softplus(u_bg)
                ru_m = eta_m + (bg_all_w * phi_bg).sum() / (float(beta_m) * w_bg_tot)
                loss_ru_tot = loss_ru_tot + float(lam_m) * ru_m
            else:
                ru_m = sc.sum() * 0.0

            # Signal maximization above eta_m (smooth logistic recall surrogate)
            if pos_m.any():
                eta_ref = eta_m.detach() if c.detach_eta_in_pos else eta_m
                w_s = w[pos_m]
                pos_recall = torch.sigmoid((sc[pos_m] - eta_ref - float(c.pos_margin)) / tau_p)
                l_pos_m = -(w_s * pos_recall).sum() / w_s.sum().clamp_min(1e-8)
                loss_pos_tot = loss_pos_tot + float(alpha_m) * l_pos_m
            else:
                l_pos_m = sc.sum() * 0.0

            stats[f'eta_b{m_idx}'] = float(eta_m.detach().item())
            stats[f'ru_b{m_idx}'] = float(ru_m.detach().item())
            stats[f'pos_b{m_idx}'] = float(l_pos_m.detach().item())

        # Binary Bernoulli KL anchor D_KL(sigma(s_ref) || sigma(s_np)) preventing bulk drift
        p_ref = torch.sigmoid(sr).clamp(1e-6, 1.0 - 1e-6)
        log_p_np = F.logsigmoid(sc)
        log_1mp_np = F.logsigmoid(-sc)
        kl_ev = p_ref * (torch.log(p_ref) - log_p_np) + (1.0 - p_ref) * (torch.log1p(-p_ref) - log_1mp_np)
        loss_kl = (w * kl_ev).sum() / w.sum().clamp_min(1e-8)

        total = loss_pos_tot + loss_ru_tot + float(c.lambda_kl) * loss_kl
        stats.update({
            'loss_total': float(total.detach().item()),
            'loss_pos': float(loss_pos_tot.detach().item()),
            'loss_ru': float(loss_ru_tot.detach().item()),
            'loss_kl': float(loss_kl.detach().item()),
        })
        return total, stats


def compute_full_dataset_inferno_loss(
    bin_probs: torch.Tensor,
    proc_id_6: torch.Tensor,
    event_yield_weights: torch.Tensor,
    *,
    shape_morph_up: Mapping[str, torch.Tensor] | None = None,
    nuis_prior_stds: Mapping[str, float] | None = None,
    mu_nom: float = 1.0,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Full-dataset frozen-latent differentiable INFERNO loss (De Castro & Dorigo, CPC 2019).

    Maximizes exact profiled Fisher discovery significance Z0_Fisher = 1 / sqrt([I^-1]_{00})
    across K soft bins under simultaneous rate and shape systematic nuisances:
      - Rate nuisances (log-normal): `charm_norm` (30%), `nc_norm` (30%), `flux_nue_numu` (10%).
      - Optional shape nuisances (`shape_morph_up`): e.g., `e_scale` (+5% shifted bin_probs).
    """
    with torch.amp.autocast(device_type=bin_probs.device.type, enabled=False):
        p = bin_probs.float()  # (N, K)
        pid = proc_id_6.long()
        w = event_yield_weights.float().clamp_min(0.0)
        k_bins = int(p.shape[1])

        # Expected yields per bin for signal (0) and 5 background processes (1..5)
        # 1: eCC_light, 2: eCC_charm, 3: muCC_light, 4: muCC_charm, 5: NC
        y_proc = []
        for c_id in range(6):
            mc = pid == c_id
            if mc.any():
                y_proc.append((w[mc, None] * p[mc]).sum(dim=0))
            else:
                y_proc.append(torch.zeros(k_bins, dtype=torch.float32, device=p.device))

        s_bin = y_proc[0]
        b_ec_l, b_ec_c, b_mc_l, b_mc_c, b_nc = y_proc[1], y_proc[2], y_proc[3], y_proc[4], y_proc[5]
        b_tot = b_ec_l + b_ec_c + b_mc_l + b_mc_c + b_nc
        nu_tot = float(mu_nom) * s_bin + b_tot

        priors = dict(nuis_prior_stds or {'charm_norm': 0.30, 'nc_norm': 0.30, 'flux_ratio': 0.10, 'e_scale': 1.0})

        # Parameter Jacobian columns J[:, a] = d(nu_tot) / d(phi_a) at (mu=mu_nom, theta=0)
        # Parameter 0 is signal strength mu; parameters 1..d are standardized unit-normal nuisances
        jac_cols: list[torch.Tensor] = [s_bin]
        prior_prec: list[float] = [0.0]  # mu is unconstrained

        # 1. Forward charm rate nuisance (acts on eCC_charm + muCC_charm)
        sig_ch = float(priors.get('charm_norm', 0.30))
        jac_cols.append(sig_ch * (b_ec_c + b_mc_c))
        prior_prec.append(1.0)

        # 2. NC rate nuisance
        sig_nc = float(priors.get('nc_norm', 0.30))
        jac_cols.append(sig_nc * b_nc)
        prior_prec.append(1.0)

        # 3. nue vs numu flux ratio nuisance
        sig_fl = float(priors.get('flux_ratio', 0.10))
        jac_cols.append(sig_fl * ((b_ec_l + b_ec_c) - 0.30 * (b_mc_l + b_mc_c)))
        prior_prec.append(1.0)

        # 4. Optional shape-morphing nuisances (e.g., +1 sigma calorimeter energy scale)
        if shape_morph_up:
            for sname, p_up in shape_morph_up.items():
                pu = p_up.float()
                s_up = (w[pid == 0, None] * pu[pid == 0]).sum(dim=0) if (pid == 0).any() else torch.zeros_like(s_bin)
                b_up = (w[pid != 0, None] * pu[pid != 0]).sum(dim=0) if (pid != 0).any() else torch.zeros_like(b_tot)
                d_nu = (float(mu_nom) * s_up + b_up) - nu_tot
                jac_cols.append(d_nu)
                prior_prec.append(1.0 / max(float(priors.get(sname, 1.0)) ** 2, 1e-6))

        jac = torch.stack(jac_cols, dim=1)  # (K, P)
        inv_nu = 1.0 / (nu_tot + float(eps))
        fisher = torch.einsum('ka,k,kb->ab', jac, inv_nu, jac)
        p_diag = torch.tensor(prior_prec, dtype=torch.float32, device=p.device)
        fisher = fisher + torch.diag(p_diag) + 1e-5 * torch.eye(len(jac_cols), dtype=torch.float32, device=p.device)

        # Solve I^{-1} e_0 for exact profiled Var(mu_hat)
        e0 = torch.zeros(len(jac_cols), dtype=torch.float32, device=p.device)
        e0[0] = 1.0
        cov_col0 = torch.linalg.solve(fisher, e0)
        var_mu_prof = cov_col0[0].clamp_min(1e-6)
        z0_fisher = torch.rsqrt(var_mu_prof)
        z0_stat = torch.sqrt((s_bin.square() * inv_nu).sum().clamp_min(1e-8))

        loss = torch.log(var_mu_prof)
        return loss, {
            'inferno_loss': float(loss.detach().item()),
            'var_mu_prof': float(var_mu_prof.detach().item()),
            'z0_fisher_prof': float(z0_fisher.detach().item()),
            'z0_fisher_stat': float(z0_stat.detach().item()),
            'min_bin_bg': float(b_tot.detach().min().item()),
        }


def finetune_frozen_tail_head(
    z_train: torch.Tensor,
    s_ref_train: torch.Tensor,
    is_tau_train: torch.Tensor,
    *,
    weights_train: torch.Tensor | None = None,
    proc_id_6_train: torch.Tensor | None = None,
    yield_weights_train: torch.Tensor | None = None,
    enable_inferno: bool = False,
    lambda_inferno: float = 0.05,
    cfg: RUKLDROConfig | None = None,
    device: torch.device | None = None,
) -> tuple[SpectralNormNPHead, list[dict[str, float]]]:
    """Fast GPU/CPU Stage-2 training of 100%-frozen-backbone SpectralNormNPHead."""
    c = cfg or RUKLDROConfig()
    dev = device or z_train.device
    torch.manual_seed(c.seed)

    z_tr = z_train.detach().to(dev, dtype=torch.float32)
    sr_tr = s_ref_train.detach().to(dev, dtype=torch.float32)
    yt_tr = is_tau_train.detach().to(dev, dtype=torch.bool)
    w_tr = (
        weights_train.detach().to(dev, dtype=torch.float32).clamp_min(0.0)
        if weights_train is not None
        else torch.ones_like(sr_tr)
    )
    pid_tr = proc_id_6_train.detach().to(dev, dtype=torch.long) if proc_id_6_train is not None else None
    yw_tr = yield_weights_train.detach().to(dev, dtype=torch.float32) if yield_weights_train is not None else None

    head = SpectralNormNPHead(in_dim=int(z_tr.shape[1]), hidden_dim=128, max_lipschitz=2.0).to(dev)
    bank = HTScoreBank(capacity=c.bank_capacity).to(dev)

    # Pre-populate ScoreBank with initial scores to initialize eta_1, eta_2 at exact quantiles
    head.eval()
    with torch.no_grad():
        n_ev = int(z_tr.shape[0])
        for st in range(0, n_ev, 1024):
            out0 = head(z_tr[st:st + 1024], sr_tr[st:st + 1024])
            bank.enqueue(out0['s_np'], yt_tr[st:st + 1024], w_tr[st:st + 1024])
        bg_s0, bg_w0 = bank.get_valid()
        eta_init = [weighted_quantile_torch(bg_s0, bg_w0, 1.0 - b) for b in c.fpr_bands]

    eta_params = nn.Parameter(torch.tensor(eta_init, dtype=torch.float32, device=dev))
    opt = torch.optim.AdamW(
        [
            {'params': list(head.parameters()), 'lr': c.lr, 'weight_decay': c.weight_decay},
            {'params': [eta_params], 'lr': c.eta_lr, 'weight_decay': 0.0},
        ],
        betas=(0.9, 0.98),
    )
    steps_per_ep = max(1, math.ceil(int(z_tr.shape[0]) / c.batch_size))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, c.epochs * steps_per_ep), eta_min=c.lr * 0.1)

    history: list[dict[str, float]] = []
    for ep in range(1, c.epochs + 1):
        head.train()
        g_cpu = torch.Generator(device='cpu').manual_seed(c.seed + ep * 97)
        perm = torch.randperm(int(z_tr.shape[0]), generator=g_cpu).to(dev)
        sums: dict[str, float] = {}
        seen = 0
        for st in range(0, int(z_tr.shape[0]), c.batch_size):
            idx = perm[st:st + c.batch_size]
            opt.zero_grad(set_to_none=True)
            out = head(z_tr[idx], sr_tr[idx])
            loss, m_step = compute_ru_kl_dro_loss(
                out['s_np'], sr_tr[idx], yt_tr[idx], eta_params,
                weights=w_tr[idx], bank=bank, cfg=c,
            )
            if enable_inferno and pid_tr is not None and yw_tr is not None:
                l_inf, inf_m = compute_full_dataset_inferno_loss(
                    out['inferno_probs'], pid_tr[idx], yw_tr[idx]
                )
                loss = loss + float(lambda_inferno) * l_inf
                m_step.update(inf_m)

            if not torch.isfinite(loss):
                raise FloatingPointError(f'Non-finite RU-KL-DRO loss at ep={ep}: {m_step}')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), c.grad_clip)
            opt.step()
            sched.step()

            with torch.no_grad():
                bank.enqueue(out['s_np'], yt_tr[idx], w_tr[idx])
            bs = int(idx.numel())
            for k, v in m_step.items():
                sums[k] = sums.get(k, 0.0) + v * bs
            seen += bs

        # Optional full-dataset INFERNO refinement step at end of each epoch
        if enable_inferno and pid_tr is not None and yw_tr is not None:
            opt.zero_grad(set_to_none=True)
            out_full = head(z_tr, sr_tr)
            l_inf_full, inf_full = compute_full_dataset_inferno_loss(
                out_full['inferno_probs'], pid_tr, yw_tr
            )
            (float(lambda_inferno) * l_inf_full).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), c.grad_clip)
            opt.step()
            sums['z0_fisher_full'] = inf_full['z0_fisher_prof'] * seen

        row = {'epoch': float(ep), 'lip_bound': head.upper_lipschitz_bound(), 'kish_n_eff': bank.kish_n_eff()}
        for k, v in sums.items():
            row[k] = v / max(1, seen)
        history.append(row)

    head.eval()
    return head, history
