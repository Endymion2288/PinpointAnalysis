"""Gen5 zero-exception SealAuditGuard wrapper, clean 6-tier r=0..15 split governance,
Horvitz-Thompson importance-weighting utilities, and Gate-A truth/i.i.d. invariance checks.

Hard Blinding & Data Governance Contract (Stage 330/331):
- Official dataset ONLY: Bonn Pinpoint_G4 MC 10085-10088.
- Sealed chunks (`chunk_id % 20 in {16, 17, 18, 19}` -> Cal-A / Cut-B), sealed shards
  (`shards/100..149` -> Confirm), `sealed_truth_meta/`, and deprecated `10081-10084` /
  `v6_clean_v3` are strictly blocked via `SealViolationError`.
- Clean 6-tier unsealed partition (`r = chunk_id % 20 in {0..15}`):
    * `dev_train`:   r in {0..9}   (~2.54M raw events)
    * `dev_screen`:  r == 10       (~254k raw events; hyperparams, calibration, cut locking)
    * `dev_val`:     r == 11       (~254k raw events; ~231 real bg at 0.1% FPR)
    * `legacy_reg`:  r in {12, 13} (historical Tune_Screen/Tune6k regression only)
    * `pure_ssl`:    r == 14       (zero truth columns on disk)
    * `dev_holdout`: r == 15       (untouched one-shot Phase 8 freeze; blocked unless
                                    `allow_untouched_holdout=True`!)
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
import re
import sys
import threading
from typing import Any, Callable

import numpy as np
import torch

from analysis.flavour.nextgen.seal_guard import (
    SealAuditGuard,
    SealViolationError,
    assert_unsealed_path,
)

DEFAULT_MC8588_DATA_ROOT = Path("/eos/project-f/fasersim-bonn/public/pinpoint/data")
GEN5_RESULTS_ROOT = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen5")
GEN5_CACHE_ROOT = GEN5_RESULTS_ROOT / "cache"

MC8588_RUN_IDS: tuple[int, ...] = (10085, 10086, 10087, 10088)
RUN_TO_CLASS4: dict[int, int] = {10085: 0, 10086: 1, 10087: 2, 10088: 3}
CLASS4_NAMES: tuple[str, ...] = ("nue_CC", "numu_CC", "nutau_CC", "NC")
CLASS7_NAMES: tuple[str, ...] = (
    "e_CC",
    "mu_minus_CC",
    "mu_plus_CC",
    "tau_e",
    "tau_mu",
    "tau_had",
    "NC",
)
# Exact 5 non-empty physical background processes in MC 10085-10088 (10088 NC has 0.00% charm)
BG_PROCESS_NAMES: tuple[str, ...] = (
    "eCC_light",
    "eCC_charm",
    "muCC_light",
    "muCC_charm",
    "NC",
)

# 6-tier unsealed split registry (r = chunk_id % 20)
GEN5_SPLIT_TIERS: dict[str, frozenset[int]] = {
    "dev_train": frozenset(range(0, 10)),
    "dev_screen": frozenset({10}),
    "dev_val": frozenset({11}),
    "legacy_reg": frozenset({12, 13}),
    "pure_ssl": frozenset({14}),
    "dev_holdout": frozenset({15}),
}
SEALED_CHUNK_MODULI: frozenset[int] = frozenset({16, 17, 18, 19})

# Strict separation of deployable observables vs training-only truth/sidecar keys
PURE_OBS_KEYS: frozenset[str] = frozenset({
    # Silicon pixels (4,096 axis-prioritized clusters + calibrated single-pixel edep_mip)
    "pix_plane",
    "pix_xyz_mm",
    "pix_edep_mip",
    "pix_n_pix",
    "pix_is_double_mip",
    "pix_feat",
    "pix_plane_summary",
    "n_raw_clusters",
    "n_kept_clusters",
    # Scintillator bars (54 causal stations, 14,400 PE sat, <3 PE filter, 1st-PE walk)
    "bar_station",
    "bar_view",
    "bar_idx",
    "bar_pe_sat",
    "bar_e_tobit_mev",
    "bar_is_sat",
    "bar_time_ns",
    "bar_flank_sum_pe",
    "bar_feat",
    "station_summary",
    # Spectrometer (hard in-bore r<95mm vs non-bore r>100mm split + dimuon summary)
    "spec_inbore_feat",
    "spec_nonbore_feat",
    "spec_dimuon_feat",
    "spec_hits_xyz_mm",
    "spec_hits_station",
    "spec_hits_zone",
    "n_inbore_tracks",
    "n_nonbore_hits",
    # Deterministic pure-observable 4-regime routing (zero truth dependence)
    "regime_obs_id",
    "o_route",
    "has_front30_obs",
    "has_interm150_obs",
    "has_scintonly_obs",
    "has_inbore_muon_obs",
    "first_scint_station",
    "first_si_plane",
    "n_coinc_front_si_planes",
    # Compact global pure-observable summary vector
    "global_obs_feat",
    "batch_mask",
})

TRUTH_KEYS: frozenset[str] = frozenset({
    "run_id",
    "chunk_id",
    "evt_id",
    "label",
    "label_4",
    "label_7",
    "bg_proc_id",
    "tau_branch",
    "tau_branch_valid",
    "charm_flag",
    "has_charm",
    "charm_valid",
    "tgtZ",
    "is_w184",
    "region_true_id",
    "vertex_xyz_mm",
    "vertex_x_mm",
    "vertex_y_mm",
    "vertex_z_mm",
    "vertex_valid",
    "initX",
    "initY",
    "initZ",
    "initE",
    "Ev_GeV",
    "energy_nu_GeV",
    "true_p_vis_gev",
    "true_pz_vis_gev",
    "true_pt_vis_gev",
    "true_pt_miss_gev",
    "true_e_had_gev",
    "true_e_lep_gev",
    "true_nomad_cos_philH",
    "true_bar_edep_mev",
    "tau_decay_L3d_mm",
    "tau_decay_dz_mm",
    "charm_decay_L3d_mm",
    "has_semilep_charm_nu",
    "charm_nu_pt_gev",
    "sample_weight",
    "ht_weight",
    "inclusion_prob",
    "geom_weight",
    "pix_origin_target",
    "pix_ancestry_target",
    "pix_rel_target",
    "pix_rel_valid",
    "bar_rel_target",
    "trackID",
    "is_legacy_s329_val",
})

_MC8588_CHUNK_RE = re.compile(r"(?:^|[^0-9])(1008[5-8])[_-]+0*(\d+)(?:\.root)?(?:$|[^0-9])")
_DEPRECATED_DATASET_RE = re.compile(r"(?:^|[^0-9])1008[1-4](?:$|[^0-9])|v6_clean_v3|l2_ssl_300k")


def parse_mc8588_chunk_id(path: str | Path) -> tuple[int, int] | None:
    """Parse `(run_id, chunk_id)` from an official MC 10085-10088 ROOT path, or None."""
    raw = str(path).replace("\\", "/")
    base = raw.rsplit("/", 1)[-1]
    m = _MC8588_CHUNK_RE.search(base)
    if m is None:
        m = _MC8588_CHUNK_RE.search(raw)
    if m is None:
        return None
    return int(m.group(1)), int(m.group(2))


def split_tier_for_chunk(chunk_id: int) -> str:
    """Return canonical Gen5 split tier for `chunk_id`, raising on sealed `r in 16..19`."""
    if chunk_id < 0:
        raise ValueError(f"chunk_id must be >= 0, got {chunk_id}")
    r = int(chunk_id) % 20
    if r in SEALED_CHUNK_MODULI:
        raise SealViolationError(
            f"Chunk {chunk_id} (r={r}) belongs to sealed split (r in 16..19: Cal-A/Cut-B)."
        )
    for tier, moduli in GEN5_SPLIT_TIERS.items():
        if r in moduli:
            return tier
    raise RuntimeError(f"Unmapped modulus r={r} for chunk_id={chunk_id}")


def assert_unsealed_split_tier(
    tier: str,
    *,
    allow_untouched_holdout: bool = False,
) -> str:
    """Validate a Gen5 split tier name; block sealed tiers and locked `dev_holdout (r==15)`."""
    if not isinstance(tier, str) or not tier.strip():
        raise ValueError(f"Invalid empty split tier: {tier!r}")
    norm = tier.strip().lower()
    for bad in ("cal_a", "cal-a", "cala", "cut_b", "cut-b", "cutb", "confirm", "sealed", "test"):
        if bad in norm:
            raise SealViolationError(f"Sealed split tier strictly forbidden: {tier!r}")
    if norm not in GEN5_SPLIT_TIERS:
        raise ValueError(f"Unknown Gen5 split tier {tier!r}; allowed={sorted(GEN5_SPLIT_TIERS)}")
    if norm == "dev_holdout" and not allow_untouched_holdout:
        raise SealViolationError(
            "Untouched Dev-Holdout (r==15) is locked until Phase 8 one-shot freeze "
            "(pass allow_untouched_holdout=True only for authorized Phase 8 freeze or cache write)."
        )
    return norm


def assert_unsealed_mc8588_path(
    path: str | Path,
    *,
    allow_untouched_holdout: bool = False,
) -> Path:
    """Enforce Gen5 zero-exception blinding on file paths without touching disk (`os.stat`).

    Blocks:
      - Any legacy sealed path (`Cal-A`, `Cut-B`, `Confirm`, `shards/100..149`, `sealed_truth_meta/`)
      - Any deprecated `MC 10081-10084` or `v6_clean_v3` / `l2_ssl_300k` asset
      - Any official `MC 10085-10088` chunk with `chunk_id % 20 >= 16`
      - Any `dev_holdout` (`r == 15`) path unless `allow_untouched_holdout=True`
    """
    p = assert_unsealed_path(path)
    raw = str(p).replace("\\", "/")
    low = raw.lower()
    if _DEPRECATED_DATASET_RE.search(low) is not None:
        raise SealViolationError(
            f"Deprecated MC 10081-10084 / v6_clean_v3 / l2_ssl_300k asset forbidden in Gen5: {raw}"
        )
    if (not allow_untouched_holdout) and ("dev_holdout" in low):
        raise SealViolationError(
            f"Untouched Dev-Holdout (r==15) path is locked: {raw}"
        )
    parsed = parse_mc8588_chunk_id(raw)
    if parsed is not None:
        _, chunk_id = parsed
        tier = split_tier_for_chunk(chunk_id)  # raises SealViolationError if r >= 16
        if tier == "dev_holdout" and not allow_untouched_holdout:
            raise SealViolationError(
                f"Chunk {chunk_id} (r=15, Untouched Dev-Holdout) is locked: {raw}"
            )
    return p


_GEN5_LOCK = threading.Lock()
_ACTIVE_GEN5_GUARDS: list["Gen5SealAuditGuard"] = []
_GEN5_HOOK_INSTALLED = False


def _gen5_audit_hook(event: str, args: tuple[Any, ...]) -> None:
    if event not in ("open", "os.stat", "os.scandir", "os.listdir"):
        return
    if not _ACTIVE_GEN5_GUARDS or not args:
        return
    target = args[0]
    if isinstance(target, int):
        return
    try:
        path_str = os.fspath(target) if hasattr(target, "__fspath__") else str(target)
    except Exception:
        return
    if isinstance(path_str, bytes):
        path_str = path_str.decode("utf-8", errors="ignore")
    # Allow if ALL active guards permit holdout (still strictly blocks r>=16 & deprecated!)
    allow_ho = all(g.allow_untouched_holdout for g in list(_ACTIVE_GEN5_GUARDS))
    try:
        assert_unsealed_mc8588_path(path_str, allow_untouched_holdout=allow_ho)
    except SealViolationError as exc:
        for g in list(_ACTIVE_GEN5_GUARDS):
            g.violations.append(f"{event}:{path_str}")
        raise exc


class Gen5SealAuditGuard:
    """Context manager combining `nextgen.SealAuditGuard` with Gen5 `r<=15` & `r==15` holdout lock."""

    def __init__(self, *, allow_untouched_holdout: bool = False) -> None:
        self.allow_untouched_holdout = bool(allow_untouched_holdout)
        self.violations: list[str] = []
        self._inner = SealAuditGuard()

    def __enter__(self) -> "Gen5SealAuditGuard":
        global _GEN5_HOOK_INSTALLED
        self._inner.__enter__()
        with _GEN5_LOCK:
            if not _GEN5_HOOK_INSTALLED:
                sys.addaudithook(_gen5_audit_hook)
                _GEN5_HOOK_INSTALLED = True
            _ACTIVE_GEN5_GUARDS.append(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        with _GEN5_LOCK:
            if self in _ACTIVE_GEN5_GUARDS:
                _ACTIVE_GEN5_GUARDS.remove(self)
        self._inner.__exit__(exc_type, exc_val, exc_tb)
        self.violations.extend(
            v for v in self._inner.violations if v not in self.violations
        )
        return False


def list_unsealed_mc8588_chunks(
    data_root: str | Path = DEFAULT_MC8588_DATA_ROOT,
    *,
    tiers: tuple[str, ...] = ("dev_train", "dev_screen", "dev_val", "legacy_reg", "pure_ssl"),
    run_ids: tuple[int, ...] = MC8588_RUN_IDS,
    allow_untouched_holdout: bool = False,
) -> dict[str, list[Path]]:
    """List authorized unsealed ROOT chunks strictly matching requested tiers (`r <= 15`)."""
    allowed_moduli: set[int] = set()
    norm_tiers: list[str] = []
    for t in tiers:
        nt = assert_unsealed_split_tier(t, allow_untouched_holdout=allow_untouched_holdout)
        norm_tiers.append(nt)
        allowed_moduli.update(GEN5_SPLIT_TIERS[nt])

    root = assert_unsealed_mc8588_path(data_root, allow_untouched_holdout=allow_untouched_holdout)
    out: dict[str, list[Path]] = {t: [] for t in norm_tiers}
    for run_id in run_ids:
        if run_id not in RUN_TO_CLASS4:
            raise SealViolationError(f"Unauthorized run_id {run_id}; must be in {MC8588_RUN_IDS}")
        rdir = root / str(run_id)
        if not rdir.is_dir():
            continue
        # Only inspect filenames; never open or stat sealed chunk paths!
        for name in sorted(os.listdir(rdir)):
            if not name.endswith(".root"):
                continue
            parsed = parse_mc8588_chunk_id(name)
            if parsed is None:
                continue
            parsed_run, chunk_id = parsed
            if parsed_run != run_id:
                continue
            r = chunk_id % 20
            if r not in allowed_moduli:
                continue
            tier = split_tier_for_chunk(chunk_id)
            out[tier].append(rdir / name)
    return out


# ---------------------------------------------------------------------------
# Horvitz-Thompson importance-weighting & Kish N_eff utilities
# ---------------------------------------------------------------------------

def compute_ht_weights(
    inclusion_prob: np.ndarray,
    base_phys_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Compute exact Horvitz-Thompson weights `w_i = base_phys_weight_i / pi_i`."""
    pi = np.asarray(inclusion_prob, dtype=np.float64)
    if np.any(pi <= 0.0) or np.any(pi > 1.0 + 1e-12):
        raise ValueError("inclusion_prob must lie strictly in (0, 1].")
    base = np.ones_like(pi) if base_phys_weight is None else np.asarray(base_phys_weight, dtype=np.float64)
    if base.shape != pi.shape:
        raise ValueError(f"Shape mismatch: base_phys_weight {base.shape} vs inclusion_prob {pi.shape}")
    if np.any(base < 0.0):
        raise ValueError("base_phys_weight must be non-negative.")
    return base / pi


def kish_neff(weights: np.ndarray) -> float:
    """Compute Kish effective sample size `N_eff = (sum w)^2 / sum(w^2)`."""
    w = np.asarray(weights, dtype=np.float64)
    if w.size == 0:
        return 0.0
    if np.any(w < 0.0):
        raise ValueError("weights must be non-negative for Kish N_eff.")
    sw = float(np.sum(w))
    sw2 = float(np.sum(w * w))
    return 0.0 if sw2 <= 0.0 else (sw * sw) / sw2


def ht_weighted_rate_and_var(
    indicator: np.ndarray,
    weights: np.ndarray,
) -> dict[str, float]:
    """Exact Horvitz-Thompson weighted rate, variance, SE, and Kish N_eff."""
    ind = np.asarray(indicator, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if ind.shape != w.shape:
        raise ValueError(f"Shape mismatch: indicator {ind.shape} vs weights {w.shape}")
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return {"rate": 0.0, "var": 0.0, "se": 0.0, "n_eff": 0.0, "n_eff_pass": 0.0}
    rate = float(np.sum(w * ind) / w_sum)
    var = float(np.sum((w * w) * ((ind - rate) ** 2)) / (w_sum * w_sum))
    pass_w = w[ind > 0.5]
    return {
        "rate": rate,
        "var": var,
        "se": float(np.sqrt(max(var, 0.0))),
        "n_eff": kish_neff(w),
        "n_eff_pass": kish_neff(pass_w) if pass_w.size > 0 else 0.0,
    }


def validate_ht_unbiasedness(
    ht_weights: np.ndarray,
    expected_total_weight: float,
    *,
    rtol: float = 1e-4,
) -> dict[str, float | bool]:
    """Verify Horvitz-Thompson total weight closure `|sum(w) - W_exp| / W_exp <= rtol`."""
    w = np.asarray(ht_weights, dtype=np.float64)
    obs = float(np.sum(w))
    exp = float(expected_total_weight)
    rel_err = abs(obs - exp) / max(abs(exp), 1e-12)
    return {
        "passed": bool(rel_err <= rtol),
        "observed_sum": obs,
        "expected_sum": exp,
        "rel_error": rel_err,
        "n_eff": kish_neff(w),
    }


# ---------------------------------------------------------------------------
# Gate-A Truth-Invariance & Single-Event i.i.d. Invariance Verification
# ---------------------------------------------------------------------------

def _extract_primary_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out.detach().float()
    if isinstance(out, dict):
        for k in ("probs4", "logits4", "logits7", "logits", "s_tau", "o_route"):
            if k in out and isinstance(out[k], torch.Tensor):
                return out[k].detach().float()
        # Fall back to concatenating all tensor values deterministically
        tensors = [v.detach().float().reshape(v.shape[0], -1) for _, v in sorted(out.items()) if isinstance(v, torch.Tensor)]
        if tensors:
            return torch.cat(tensors, dim=-1)
    raise TypeError(f"Unsupported forward output type for Gate-A check: {type(out)}")


@torch.no_grad()
def verify_gen5_truth_invariance(
    model_or_fn: Callable[[dict[str, Any]], Any],
    batch: dict[str, Any],
    *,
    atol: float = 0.0,
) -> dict[str, float | bool]:
    """Gate-A check: mutating/NaN-corrupting/deleting all `TRUTH_KEYS` must yield `max_abs_diff <= atol`."""
    is_module = isinstance(model_or_fn, torch.nn.Module)
    was_training = model_or_fn.training if is_module else False
    if is_module:
        model_or_fn.eval()
    try:
        clean_batch = {k: v for k, v in batch.items() if k not in TRUTH_KEYS}
        ref_t = _extract_primary_tensor(model_or_fn(clean_batch))
        bsz = int(ref_t.shape[0])
        device = ref_t.device

        mutated = copy.copy(clean_batch)
        mutated["label"] = torch.full((bsz,), 3, dtype=torch.long, device=device)
        mutated["label_4"] = torch.full((bsz,), 3, dtype=torch.long, device=device)
        mutated["label_7"] = torch.full((bsz,), 6, dtype=torch.long, device=device)
        mutated["bg_proc_id"] = torch.full((bsz,), 4, dtype=torch.long, device=device)
        mutated["charm_flag"] = torch.ones((bsz,), dtype=torch.long, device=device)
        mutated["has_charm"] = torch.ones((bsz,), dtype=torch.bool, device=device)
        mutated["tgtZ"] = torch.full((bsz,), 13, dtype=torch.long, device=device)
        mutated["region_true_id"] = torch.full((bsz,), 99, dtype=torch.long, device=device)
        mutated["vertex_xyz_mm"] = torch.full((bsz, 3), float("nan"), dtype=torch.float32, device=device)
        mutated["initX"] = torch.full((bsz,), 999.0, dtype=torch.float32, device=device)
        mutated["initY"] = torch.full((bsz,), -999.0, dtype=torch.float32, device=device)
        mutated["initZ"] = torch.full((bsz,), -1234.0, dtype=torch.float32, device=device)
        mutated["energy_nu_GeV"] = torch.full((bsz,), float("nan"), dtype=torch.float32, device=device)
        mutated["true_p_vis_gev"] = torch.full((bsz, 3), -777.0, dtype=torch.float32, device=device)
        mutated["true_bar_edep_mev"] = torch.full((bsz, 1), 99999.0, dtype=torch.float32, device=device)

        mut_t = _extract_primary_tensor(model_or_fn(mutated))
        max_diff = float((ref_t - mut_t).abs().max().item()) if ref_t.numel() > 0 else 0.0
        passed = bool(np.isfinite(max_diff) and max_diff <= atol)
        if not passed:
            raise AssertionError(
                f"Gen5 Gate-A truth leakage detected: max_abs_diff={max_diff:.3e} > atol={atol:.3e}"
            )
        return {"passed": True, "max_abs_diff": max_diff}
    finally:
        if is_module:
            model_or_fn.train(was_training)


@torch.no_grad()
def verify_single_event_iid_invariance(
    model_or_fn: Callable[[dict[str, Any]], Any],
    batch: dict[str, Any],
    *,
    atol: float = 1e-6,
    seed: int = 331,
) -> dict[str, float | bool]:
    """Verify strict single-event i.i.d. inference: permuting or subsetting a batch cannot alter outputs.

    Permanently catches dataset/batch-dependent quantile routing bugs (Stage 329 nsbi_discovery.py:615-632).
    """
    is_module = isinstance(model_or_fn, torch.nn.Module)
    was_training = model_or_fn.training if is_module else False
    if is_module:
        model_or_fn.eval()
    try:
        clean = {k: v for k, v in batch.items() if k not in TRUTH_KEYS}
        ref_t = _extract_primary_tensor(model_or_fn(clean))
        bsz = int(ref_t.shape[0])
        if bsz < 2:
            raise ValueError("Need batch size >= 2 to test batch-permutation/subset i.i.d. invariance.")

        rng = np.random.default_rng(seed)
        perm = rng.permutation(bsz)
        inv_perm = np.argsort(perm)

        def _slice_batch(idx: np.ndarray) -> dict[str, Any]:
            idx_t = torch.as_tensor(idx, dtype=torch.long)
            sliced: dict[str, Any] = {}
            for k, v in clean.items():
                if isinstance(v, torch.Tensor) and v.ndim >= 1 and v.shape[0] == bsz:
                    sliced[k] = v[idx_t.to(v.device)]
                elif isinstance(v, np.ndarray) and v.ndim >= 1 and v.shape[0] == bsz:
                    sliced[k] = v[idx]
                elif isinstance(v, list) and len(v) == bsz:
                    sliced[k] = [v[i] for i in idx.tolist()]
                else:
                    sliced[k] = v
            return sliced

        perm_out = _extract_primary_tensor(model_or_fn(_slice_batch(perm)))
        perm_unshuffled = perm_out[torch.as_tensor(inv_perm, dtype=torch.long, device=perm_out.device)]
        perm_diff = float((ref_t - perm_unshuffled).abs().max().item())

        sub_idx = np.arange(0, max(1, bsz // 2))
        sub_out = _extract_primary_tensor(model_or_fn(_slice_batch(sub_idx)))
        sub_diff = float((ref_t[: len(sub_idx)] - sub_out).abs().max().item())

        max_diff = max(perm_diff, sub_diff)
        passed = bool(np.isfinite(max_diff) and max_diff <= atol)
        if not passed:
            raise AssertionError(
                f"Single-event i.i.d. invariance violated: perm_diff={perm_diff:.3e}, "
                f"sub_diff={sub_diff:.3e} > atol={atol:.3e}"
            )
        return {
            "passed": True,
            "perm_max_diff": perm_diff,
            "subset_max_diff": sub_diff,
            "max_abs_diff": max_diff,
        }
    finally:
        if is_module:
            model_or_fn.train(was_training)
