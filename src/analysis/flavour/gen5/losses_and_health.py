"""Gen5 Phase 0: Zero-offset Student-t vertex losses, Menon Logit-Adjusted CE,
symmetric-focus 5-process density-ratio + SALLY losses, per-branch EMA adaptive
gradient capping, and pre-flight logit/gradient health telemetry.

Eliminates Stage 329 failure modes proven in Stage 330 forensics:
  1. Hardcoded +6.0 / +4.5 additive vertex-loss offsets (73.8% loss floor in overfit-64).
  2. LORT smoothing (delta=0.08) + l_mag (0.01*var) 2.37x logit dynamic-range compression.
  3. 23.5x cal_pflow aux_kin & 6.2x si_vtx aux_vtx gradient dominance over primary cls.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

# Exact 5 non-empty physical background processes in official MC 10085-10088
# (MC 10088 NC has 0.00% charm events across all 4,059 unsealed chunks).
BACKGROUND_PROCESS_NAMES: tuple[str, ...] = (
    'eCC_light',
    'eCC_charm',
    'muCC_light',
    'muCC_charm',
    'NC',
)
NUM_BG_PROCESSES: int = len(BACKGROUND_PROCESS_NAMES)

# Physical HL-LHC 2t fiducial class priors [nue_CC, numu_CC, nutau_CC, NC]
PHYSICAL_CLASS4_PRIORS: tuple[float, ...] = (0.1695, 0.5783, 0.0030, 0.2492)
BALANCED_CLASS4_PRIORS: tuple[float, ...] = (0.25, 0.25, 0.25, 0.25)

# Student-t(nu=3) central 68.27% quantile for pull calibration
STUDENT_T3_Q68: float = 1.1969


def marginal_four_from_seven_fp32(logits7: torch.Tensor) -> torch.Tensor:
    """Exact marginalization from 7 fine classes [e, mu-, mu+, tau_e, tau_mu, tau_had, NC] -> 4."""
    p7 = F.softmax(logits7.float(), dim=-1)
    p4 = torch.stack(
        [
            p7[:, 0],
            p7[:, 1] + p7[:, 2],
            p7[:, 3] + p7[:, 4] + p7[:, 5],
            p7[:, 6],
        ],
        dim=-1,
    )
    return p4 / p4.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def canonical_tau_log_odds(probs4: torch.Tensor) -> torch.Tensor:
    """Canonical Neyman-Pearson rare-tau log-odds S_tau = ln(p_tau / (1 - p_tau)) in FP32."""
    p = probs4.float()
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    pt = p[:, 2].clamp(min=1e-7, max=1.0 - 1e-7)
    return torch.log(pt) - torch.log1p(-pt)


def zero_offset_student_t_vertex_loss(
    v_pred_mm: torch.Tensor,
    scale_mm: torch.Tensor,
    v_true_mm: torch.Tensor,
    vertex_valid: torch.Tensor,
    *,
    df: float = 3.0,
    min_scale_mm: float = 0.05,
    max_scale_mm: float = 250.0,
    sample_weight: torch.Tensor | None = None,
    denom_override: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """Zero-offset diagonal Student-t(df) NLL in FP32.

    Referenced to `min_scale_mm`:
        L_axis = 0.5 * (df + 1) * log(1 + ((v - v*) / sigma)^2 / df) + log(sigma / min_scale_mm)
    Properties:
      - Strictly >= 0 for all sigma >= min_scale_mm, attaining exact global minimum 0.0
        at v == v* and sigma == min_scale_mm (zero arbitrary +4.5/+6.0 constant floor!).
      - Exact same gradient wrt (v, sigma) as standard Student-t(df) NLL, preserving
        calibrated E[(df + 1) * r^2 / (df + r^2)] = 1 pull widths.
    """
    valid = vertex_valid > 0
    if not valid.any():
        return (v_pred_mm.sum() + scale_mm.sum()) * 0.0
    with torch.amp.autocast(device_type=v_pred_mm.device.type, enabled=False):
        vp = v_pred_mm[valid].float()
        vt = v_true_mm[valid].float()
        s_min = float(max(1e-4, min_scale_mm))
        sig = scale_mm[valid].float().clamp(min=s_min, max=float(max_scale_mm))
        nu = float(max(1.5, df))
        z2 = ((vp - vt) / sig).square()
        nll_axis = 0.5 * (nu + 1.0) * torch.log1p(z2 / nu) + torch.log(sig / s_min)
        nll_ev = nll_axis.mean(dim=-1)
        w = (
            sample_weight[valid].float().clamp_min(0.0)
            if sample_weight is not None
            else torch.ones_like(nll_ev)
        )
        denom = (
            torch.as_tensor(denom_override, dtype=torch.float32, device=nll_ev.device).clamp_min(1e-8)
            if denom_override is not None
            else w.sum().clamp_min(1e-8)
        )
        return (nll_ev * w).sum() / denom


def zero_offset_mv_student_t_vertex_loss(
    v_pred_mm: torch.Tensor,
    cov_mm2: torch.Tensor,
    v_true_mm: torch.Tensor,
    vertex_valid: torch.Tensor,
    *,
    df: float = 3.0,
    min_scale_mm: float = 0.05,
    max_var_mm2: float = 250.0 ** 2,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Zero-offset 3D multivariate Student-t(df) NLL in FP32 (replaces Stage 329 +6.0 offset).

    Referenced to isotropic floor `min_scale_mm^2 * I_3`:
        L = [0.5 * (df + 3) * log(1 + d_M^2 / df) + 0.5 * (logdet(Sigma) - 6 * log(min_scale_mm))] / 3.0
    Strictly >= 0 with exact global minimum 0.0 when v == v* and Sigma == min_scale_mm^2 * I_3.
    """
    valid = vertex_valid > 0
    if not valid.any():
        return (v_pred_mm.sum() + cov_mm2.sum()) * 0.0
    with torch.amp.autocast(device_type=v_pred_mm.device.type, enabled=False):
        vp = v_pred_mm[valid].float()
        vt = v_true_mm[valid].float()
        cov = cov_mm2[valid].float()
        cov = 0.5 * (cov + cov.transpose(-1, -2))
        s_min = float(max(1e-4, min_scale_mm))
        var_floor = s_min * s_min
        eye = torch.eye(3, dtype=torch.float32, device=vp.device)[None, :, :]
        # Smooth SPD floor at var_floor * I_3 via eigendecomposition (exact minimum logdet = 6*ln(s_min))
        evals, evecs = torch.linalg.eigh(cov)
        evals_c = evals.clamp(min=var_floor, max=float(max_var_mm2))
        diff = vp - vt  # (N, 3)
        proj = torch.einsum('nij,ni->nj', evecs, diff)
        d2 = (proj.square() / evals_c).sum(dim=-1).clamp_max(1e6)
        logdet_rel = torch.log(evals_c / var_floor).sum(dim=-1)  # >= 0 everywhere
        nu = float(max(1.5, df))
        # Per-axis normalized so scale matches zero_offset_student_t_vertex_loss
        nll_ev = (0.5 * (nu + 3.0) * torch.log1p(d2 / nu) + 0.5 * logdet_rel) / 3.0
        w = (
            sample_weight[valid].float().clamp_min(0.0)
            if sample_weight is not None
            else torch.ones_like(nll_ev)
        )
        return (nll_ev * w).sum() / w.sum().clamp_min(1e-8)


def compute_regional_student_t_pulls(
    v_pred_mm: np.ndarray,
    scale_mm: np.ndarray,
    v_true_mm: np.ndarray,
    region_masks: Mapping[str, np.ndarray],
    *,
    df: float = 3.0,
    pull_band: tuple[float, float] = (0.85, 1.15),
) -> dict[str, Any]:
    """Compute per-region Student-t(df) 68% pull widths & verify 9/9 closure in `pull_band`."""
    vp = np.asarray(v_pred_mm, dtype=np.float64)
    sc = np.maximum(np.asarray(scale_mm, dtype=np.float64), 1e-4)
    vt = np.asarray(v_true_mm, dtype=np.float64)
    t_q68 = STUDENT_T3_Q68 if abs(df - 3.0) < 0.1 else math.sqrt(df * (math.pow(0.3173, -2.0 / df) - 1.0) * 0.35 + 1.0)
    lo, hi = float(pull_band[0]), float(pull_band[1])

    per_region: dict[str, Any] = {}
    n_pass = 0
    n_total = 0
    for rname, rmask in region_masks.items():
        m = np.asarray(rmask, dtype=bool)
        if not np.any(m):
            per_region[rname] = {'n': 0, 'p68_pull_xyz': [float('nan')] * 3, 'dxy_med_mm': float('nan'), 'abs_dz_med_mm': float('nan')}
            continue
        diff = vp[m] - vt[m]
        norm_pull = np.abs(diff) / (sc[m] * t_q68)
        p68 = [float(np.quantile(norm_pull[:, ax], 0.6827)) for ax in range(3)]
        in_band = [bool(lo <= val <= hi) for val in p68]
        n_pass += sum(in_band)
        n_total += 3
        per_region[rname] = {
            'n': int(m.sum()),
            'p68_pull_xyz': p68,
            'in_band_xyz': in_band,
            'dxy_med_mm': float(np.median(np.hypot(diff[:, 0], diff[:, 1]))),
            'abs_dz_med_mm': float(np.median(np.abs(diff[:, 2]))),
            'signed_dz_med_mm': float(np.median(diff[:, 2])),
            'median_scale_xyz_mm': [float(np.median(sc[m, ax])) for ax in range(3)],
        }
    return {
        'per_region': per_region,
        'n_cells_in_band': int(n_pass),
        'n_cells_total': int(n_total),
        'all_closed': bool(n_total > 0 and n_pass == n_total),
        'pull_band': [lo, hi],
    }


def menon_logit_adjusted_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    sample_priors: Sequence[float] | torch.Tensor | None = None,
    tau_adjust: float = 1.0,
    sample_weight: torch.Tensor | None = None,
    label_4: torch.Tensor | None = None,
    marginal_7_to_4: bool = False,
) -> torch.Tensor:
    """Strictly proper Menon Logit-Adjusted Cross-Entropy in FP32 (zero LORT, zero l_mag).

    During training on sample distribution with class priors `pi_sample`:
        logits_train = logits + tau_adjust * log(pi_sample)
    At inference, adding log(pi_phys) yields exact Bayes-optimal physical posteriors
    without label-smoothing or logit-variance tail compression.
    """
    with torch.amp.autocast(device_type=logits.device.type, enabled=False):
        lg = logits.float()
        if sample_priors is not None and float(tau_adjust) != 0.0:
            pi = torch.as_tensor(sample_priors, dtype=torch.float32, device=lg.device).clamp_min(1e-8)
            pi = pi / pi.sum()
            lg = lg + float(tau_adjust) * torch.log(pi)[None, :]

        y = targets.long()
        if marginal_7_to_4 and lg.shape[-1] == 7 and label_4 is not None:
            y4 = label_4.long()
            valid7 = y >= 0
            per = torch.zeros(lg.shape[0], dtype=torch.float32, device=lg.device)
            if valid7.any():
                per[valid7] = F.cross_entropy(lg[valid7], y[valid7], reduction='none')
            unres_tau = (~valid7) & (y4 == 2)
            if unres_tau.any():
                log_p7 = F.log_softmax(lg[unres_tau], dim=-1)
                per[unres_tau] = -torch.logsumexp(log_p7[:, 3:6], dim=-1)
            use_m = valid7 | unres_tau
            if not use_m.any():
                return lg.sum() * 0.0
            per = per[use_m]
            w = sample_weight[use_m].float().clamp_min(0.0) if sample_weight is not None else torch.ones_like(per)
        else:
            valid = y >= 0
            if not valid.any():
                return lg.sum() * 0.0
            per = F.cross_entropy(lg[valid], y[valid], reduction='none')
            w = sample_weight[valid].float().clamp_min(0.0) if sample_weight is not None else torch.ones_like(per)
        return (per * w).sum() / w.sum().clamp_min(1e-8)


def apply_physical_prior_adjustment(
    logits: torch.Tensor,
    phys_priors: Sequence[float] | torch.Tensor = PHYSICAL_CLASS4_PRIORS,
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Convert raw Menon logits to physical-prior calibrated probabilities in FP32."""
    lg = logits.float()
    pi = torch.as_tensor(phys_priors, dtype=torch.float32, device=lg.device).clamp_min(1e-8)
    pi = pi / pi.sum()
    t = max(float(temperature), 1e-4)
    return F.softmax((lg + torch.log(pi)[None, :]) / t, dim=-1)


def symmetric_focus_process_ratio_loss(
    log_ratios_5: torch.Tensor,
    proc_id_6: torch.Tensor,
    *,
    sample_weight: torch.Tensor | None = None,
    focus_weights_5: torch.Tensor | None = None,
    l2_clip: float = 20.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Strictly proper symmetric-focus 5-process pairwise logistic Bregman loss (Scheme 5 Eq. 618).

    `proc_id_6`:
        0 = nutau_CC (signal)
        1 = eCC_light, 2 = eCC_charm, 3 = muCC_light, 4 = muCC_charm, 5 = NC.
    `focus_weights_5` (optional, shape (B, 5), strictly detached > 0):
        Frozen symmetric weight c_k(x) multiplying BOTH S_tau and B_k identically so the
        unique population minimizer remains exactly g_k*(x) = ln[p_tau(x) / p_k(x)] everywhere!
    """
    with torch.amp.autocast(device_type=log_ratios_5.device.type, enabled=False):
        g = log_ratios_5.float().clamp(-float(l2_clip), float(l2_clip))
        pid = proc_id_6.long()
        b = g.shape[0]
        w = (
            sample_weight.float().clamp_min(0.0)
            if sample_weight is not None
            else torch.ones(b, dtype=torch.float32, device=g.device)
        )
        c_f = (
            focus_weights_5.detach().float().clamp_min(1e-4)
            if focus_weights_5 is not None
            else torch.ones_like(g)
        )

        is_tau = pid == 0
        total = g.sum() * 0.0
        n_active = 0
        per_proc: dict[str, float] = {}
        for k_idx, pname in enumerate(BACKGROUND_PROCESS_NAMES):
            is_bk = pid == (k_idx + 1)
            if not (is_tau.any() and is_bk.any()):
                per_proc[pname] = 0.0
                continue
            w_s = w[is_tau] * c_f[is_tau, k_idx]
            w_b = w[is_bk] * c_f[is_bk, k_idx]
            # Normalize by sum of importance weights (exact Radon-Nikodym expectation)
            l_s = (w_s * F.softplus(-g[is_tau, k_idx])).sum() / w[is_tau].sum().clamp_min(1e-8)
            l_b = (w_b * F.softplus(+g[is_bk, k_idx])).sum() / w[is_bk].sum().clamp_min(1e-8)
            lk = l_s + l_b
            total = total + lk
            n_active += 1
            per_proc[pname] = float(lk.detach().item())

        if n_active > 0:
            total = total / float(n_active)
        return total, per_proc


def sally_tangent_mse_loss(
    pred_tangents: torch.Tensor,
    true_tangents: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Weighted MSE loss for Mining-Gold / SALLY nuisance score tangents t_c(x)."""
    with torch.amp.autocast(device_type=pred_tangents.device.type, enabled=False):
        pt = pred_tangents.float()
        tt = true_tangents.float()
        if valid_mask is not None:
            vm = valid_mask.bool()
            if not vm.any():
                return pt.sum() * 0.0
            pt = pt[vm]
            tt = tt[vm]
            w = sample_weight[vm].float().clamp_min(0.0) if sample_weight is not None else torch.ones(pt.shape[0], dtype=torch.float32, device=pt.device)
        else:
            w = sample_weight.float().clamp_min(0.0) if sample_weight is not None else torch.ones(pt.shape[0], dtype=torch.float32, device=pt.device)
        mse_ev = (pt - tt).square().reshape(pt.shape[0], -1).mean(dim=-1)
        return (mse_ev * w).sum() / w.sum().clamp_min(1e-8)


def infer_shared_branch_groups(
    model: nn.Module,
    *,
    head_prefixes: tuple[str, ...] = ('head.', 'event_head', 'charm_head', 'kin_head', 'ratio_head', 'tail_head'),
) -> dict[str, list[nn.Parameter]]:
    """Group shared trainable parameters by top-level branch name (excluding task readout heads)."""
    groups: dict[str, list[nn.Parameter]] = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(name.startswith(hp) for hp in head_prefixes):
            continue
        branch = name.split('.', 1)[0]
        groups.setdefault(branch, []).append(param)
    return groups


def _grad_l2(grads: Sequence[torch.Tensor | None]) -> float:
    terms = [g.detach().float().square().sum() for g in grads if g is not None]
    if not terms:
        return 0.0
    return math.sqrt(float(torch.stack(terms).sum().item()))


def _grad_cos(ga: Sequence[torch.Tensor | None], gb: Sequence[torch.Tensor | None]) -> float:
    na, nb = _grad_l2(ga), _grad_l2(gb)
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    terms = [
        (a.detach().float() * b.detach().float()).sum()
        for a, b in zip(ga, gb)
        if a is not None and b is not None
    ]
    if not terms:
        return 0.0
    dot = float(torch.stack(terms).sum().item())
    return dot / (na * nb)


class PerBranchEMAGradCapper:
    """Enforces per-branch ||grad(aux_m)||_2 <= cap_ratio * ||grad(primary)||_2.

    Directly solves Stage 329's 23.5x `cal_pflow` aux_kin and 6.2x `si_vtx` aux_vtx
    gradient dominance via exact per-branch gradient scaling (and EMA smoothing across steps).
    """

    def __init__(
        self,
        cap_ratio: float = 0.50,
        ema_beta: float = 0.85,
        eps: float = 1e-8,
        project_conflicts: bool = True,
    ) -> None:
        self.cap_ratio = float(cap_ratio)
        self.ema_beta = float(ema_beta)
        self.eps = float(eps)
        self.project_conflicts = bool(project_conflicts)
        self.ema_prim: dict[str, float] = {}
        self.ema_aux: dict[tuple[str, str], float] = {}

    def backward_with_cap(
        self,
        model: nn.Module,
        primary_loss: torch.Tensor,
        aux_losses: Mapping[str, torch.Tensor],
        *,
        branch_groups: Mapping[str, list[nn.Parameter]] | None = None,
        head_prefixes: tuple[str, ...] = ('head.', 'event_head', 'charm_head', 'kin_head', 'ratio_head', 'tail_head'),
        scale_factor: float = 1.0,
    ) -> dict[str, Any]:
        """Accumulate capped gradients into `.grad` for all parameters and return exact telemetry.

        - Non-shared head parameters receive exact unmodified gradients from all losses.
        - Shared branch parameters receive `g_prim + sum_m gamma_{b,m} * g_{aux_m}` where
          `gamma_{b,m}` enforces BOTH instantaneous and EMA `||gamma * g_aux|| <= cap_ratio * ||g_prim||`,
          and optionally projects out negative-cosine conflict against `g_prim` (`PCGrad` per branch!).
        """
        groups = (
            dict(branch_groups)
            if branch_groups is not None
            else infer_shared_branch_groups(model, head_prefixes=head_prefixes)
        )
        all_params = [p for p in model.parameters() if p.requires_grad]
        shared_id_to_branch: dict[int, str] = {}
        for bname, plist in groups.items():
            for p in plist:
                shared_id_to_branch[id(p)] = bname

        active_aux = [(k, v) for k, v in aux_losses.items() if v is not None and v.requires_grad]
        n_tasks = 1 + len(active_aux)

        # Compute gradients per task
        g_prim_all = torch.autograd.grad(
            primary_loss * scale_factor,
            all_params,
            retain_graph=(n_tasks > 1),
            allow_unused=True,
        )
        g_aux_all: dict[str, tuple[torch.Tensor | None, ...]] = {}
        for idx_a, (aname, aloss) in enumerate(active_aux):
            retain = idx_a < (len(active_aux) - 1)
            g_aux_all[aname] = torch.autograd.grad(
                aloss * scale_factor,
                all_params,
                retain_graph=retain,
                allow_unused=True,
            )

        # Compute per-branch norms, cosines, and adaptive caps
        branch_param_indices: dict[str, list[int]] = {b: [] for b in groups}
        head_indices: list[int] = []
        for idx_p, p in enumerate(all_params):
            bname = shared_id_to_branch.get(id(p))
            if bname is not None:
                branch_param_indices[bname].append(idx_p)
            else:
                head_indices.append(idx_p)

        telemetry: dict[str, Any] = {'branches': {}, 'max_post_cap_ratio': 0.0}
        # Prepare combined grads
        comb: list[torch.Tensor | None] = [
            (g.detach().clone() if g is not None else None) for g in g_prim_all
        ]
        # Head params: sum all task grads unmodified
        for idx_p in head_indices:
            acc = comb[idx_p]
            for aname, ga_list in g_aux_all.items():
                ga = ga_list[idx_p]
                if ga is not None:
                    acc = ga.detach().clone() if acc is None else (acc + ga.detach())
            comb[idx_p] = acc

        # Shared branch params: per-branch cap + optional negative-cosine conflict projection
        for bname, idxs in branch_param_indices.items():
            if not idxs:
                continue
            gp_b = [g_prim_all[i] for i in idxs]
            norm_p = _grad_l2(gp_b)
            prev_p = self.ema_prim.get(bname, norm_p)
            ema_p = self.ema_beta * prev_p + (1.0 - self.ema_beta) * norm_p
            self.ema_prim[bname] = ema_p

            br_info: dict[str, Any] = {'prim_l2': norm_p, 'aux': {}}
            for aname, ga_list in g_aux_all.items():
                ga_b = [ga_list[i] for i in idxs]
                norm_a_raw = _grad_l2(ga_b)
                cos_pa = _grad_cos(gp_b, ga_b)

                # Optional negative-cosine conflict projection onto orthogonal complement of g_prim
                if self.project_conflicts and cos_pa < 0.0 and norm_p > self.eps and norm_a_raw > self.eps:
                    dot_terms = [
                        (a.detach().float() * b.detach().float()).sum()
                        for a, b in zip(gp_b, ga_b)
                        if a is not None and b is not None
                    ]
                    dot_pa = float(torch.stack(dot_terms).sum().item()) if dot_terms else 0.0
                    proj_coeff = dot_pa / (norm_p * norm_p + self.eps)
                    ga_proj = [
                        (
                            (ga.detach() - proj_coeff * gp.detach())
                            if (ga is not None and gp is not None)
                            else (ga.detach() if ga is not None else None)
                        )
                        for gp, ga in zip(gp_b, ga_b)
                    ]
                else:
                    ga_proj = [ga.detach() if ga is not None else None for ga in ga_b]

                norm_a_eff = _grad_l2(ga_proj)
                prev_a = self.ema_aux.get((bname, aname), norm_a_eff)
                ema_a = self.ema_beta * prev_a + (1.0 - self.ema_beta) * norm_a_eff
                self.ema_aux[(bname, aname)] = ema_a

                # Enforce strict cap against BOTH instantaneous norm_p and EMA norm_p
                if norm_p > self.eps and norm_a_eff > self.eps:
                    cap_inst = (self.cap_ratio * norm_p) / (norm_a_eff + self.eps)
                    cap_ema = (self.cap_ratio * ema_p) / (ema_a + self.eps)
                    gamma = min(1.0, cap_inst, cap_ema)
                else:
                    gamma = 1.0

                post_ratio = (gamma * norm_a_eff) / max(norm_p, self.eps) if norm_p > self.eps else 0.0
                if post_ratio > telemetry['max_post_cap_ratio']:
                    telemetry['max_post_cap_ratio'] = post_ratio

                for local_k, idx_p in enumerate(idxs):
                    g_add = ga_proj[local_k]
                    if g_add is not None:
                        scaled = g_add * gamma
                        comb[idx_p] = scaled if comb[idx_p] is None else (comb[idx_p] + scaled)

                br_info['aux'][aname] = {
                    'raw_l2': norm_a_raw,
                    'raw_ratio': norm_a_raw / max(norm_p, self.eps) if norm_p > self.eps else 0.0,
                    'cos_with_prim': cos_pa,
                    'gamma': gamma,
                    'post_l2': gamma * norm_a_eff,
                    'post_ratio': post_ratio,
                }
            telemetry['branches'][bname] = br_info

        # Accumulate into parameter `.grad` buffers
        for p, g in zip(all_params, comb):
            if g is None:
                continue
            if p.grad is None:
                p.grad = g
            else:
                p.grad = p.grad + g
        return telemetry


def check_logit_and_tail_health(
    s_tau: np.ndarray,
    labels4: np.ndarray,
    *,
    min_bg_std: float = 1.1,
    max_abs_score: float = 25.0,
) -> dict[str, Any]:
    """Pre-flight logit dynamic-range & tail-inversion telemetry gate (Deliverable G.6 #3)."""
    s = np.asarray(s_tau, dtype=np.float64)
    y = np.asarray(labels4, dtype=np.int64)
    finite = bool(np.all(np.isfinite(s)))
    bg = s[y != 2]
    tau = s[y == 2]
    numu = s[y == 1]

    bg_std = float(np.std(bg)) if len(bg) else 0.0
    max_abs = float(np.max(np.abs(s))) if len(s) else float('inf')
    numu_q999 = float(np.quantile(numu, 0.999)) if len(numu) else float('nan')
    tau_q95 = float(np.quantile(tau, 0.95)) if len(tau) else float('nan')
    tau_max = float(np.max(tau)) if len(tau) else float('nan')
    no_numu_inversion = bool(np.isfinite(numu_q999) and np.isfinite(tau_max) and (numu_q999 < tau_max))
    strict_sep = bool(np.isfinite(numu_q999) and np.isfinite(tau_q95) and (numu_q999 < tau_q95))

    return {
        'finite': finite,
        'bg_std': bg_std,
        'max_abs_score': max_abs,
        'numu_q999': numu_q999,
        'tau_q95': tau_q95,
        'tau_max': tau_max,
        'no_numu_inversion': no_numu_inversion,
        'strict_numu_q999_lt_tau_q95': strict_sep,
        'passed_range_gate': bool(finite and bg_std >= min_bg_std and max_abs < max_abs_score and no_numu_inversion),
    }
