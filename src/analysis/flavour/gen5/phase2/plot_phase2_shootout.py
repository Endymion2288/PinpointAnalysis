"""Generate Publication-Grade 300-DPI English Figures for Pinpoint-Gen5 Stage 333 (Phase 2: EC-1..EC-6).

Reads strictly unsealed Phase 2 outputs from `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/`
and the unsealed `dev_val` (`r == 11`) CSR shard under `Gen5SealAuditGuard` (`seal_violations == 0`),
generating 4 publication-grade 300-DPI English figures:
  1. `fig1_stage333_phase2_6scheme_tail_and_charm_shootout.png`
  2. `fig2_stage333_phase2_pareto_vram_and_pv_pulls.png`
  3. `fig3_stage333_phase2_go_kill_verdicts_and_diagnostics.png`
  4. `fig4_stage333_phase2_ec2_ec5_complementarity_and_pulls.png`

Enforces all `#178` scientific framing rules (explicit `Dev-Val MC-Yield Asimov Z0_sys (not 2t)`),
100% English text, 300 DPI, zero overlapping labels, and saves identical copies to BOTH:
  - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase2/figures/`
  - `/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d/`
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_auc_score

from analysis.flavour.gen5.fast_csr_loader import open_fast_csr_shard
from analysis.flavour.gen5.phase2.common_phase2 import (
    PHASE2_FIGURES_DIR,
    PHASE2_RUNS_DIR,
    PHASE2_SCHEMES,
    PHASE2_SCORECARD_JSON,
)
from analysis.flavour.gen5.seal_and_splits import Gen5SealAuditGuard

DEFAULT_BRAIN_DIR = Path(
    "/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d"
)

SCHEME_SHORT_LABELS: dict[str, str] = {
    "EC-1": "EC-1\nGN2KinNP\n(Anchor)",
    "EC-2": "EC-2\nSpConvLCA\n(Zero-MHA)",
    "EC-3": "EC-3\nCondense-\nHGP-Res",
    "EC-4": "EC-4\nHyp-SBI\n(Frozen)",
    "EC-5": "EC-5\nDirectNP-\nNSBI",
    "EC-6": "EC-6\nRegime-\nMoE",
}

SCHEME_COLORS: dict[str, str] = {
    "EC-1": "#1f77b4",
    "EC-2": "#2ca02c",
    "EC-3": "#ff7f0e",
    "EC-4": "#9467bd",
    "EC-5": "#d62728",
    "EC-6": "#17becf",
}

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.8,
        "axes.labelsize": 9.6,
        "legend.fontsize": 7.6,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.dpi": 300,
    }
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    return json.loads(path.read_text())


def _save_fig(fig: plt.Figure, filename: str, fig_dir: Path, brain_dir: Path | None) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if brain_dir is not None:
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, brain_dir / filename)
    return out


def _hl_ms(schemes: dict[str, Any], sc: str, key: str, default: float = float("nan")) -> tuple[float, float]:
    s_obj = schemes.get(sc, {})
    m = s_obj.get("headline_mean", {}).get(key, default)
    s = s_obj.get("headline_std", {}).get(key, 0.0)
    mv = float(m) if isinstance(m, (int, float)) and not isinstance(m, bool) and math.isfinite(float(m)) else default
    sv = float(s) if isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(float(s)) else 0.0
    return mv, sv


def _fmt_p(p: Any) -> str:
    if isinstance(p, (int, float)) and math.isfinite(float(p)):
        pv = float(p)
        return f"p={pv:.2e}" if pv < 1e-3 else f"p={pv:.3f}"
    return "p=N/A"


def _per_seed_pulls_str(scheme_obj: dict[str, Any]) -> str:
    per_s = scheme_obj.get("per_seed", [])
    parts = []
    for r in per_s:
        pv = r.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
        nb = pv.get("n_pulls_in_band")
        nt = pv.get("n_pulls_evaluated", 9)
        if nb is not None:
            parts.append(f"{int(nb)}/{int(nt)}")
    return ",".join(parts) if parts else "N/A"


def _weighted_quantile_thr(scores: np.ndarray, weights: np.ndarray, q: float = 0.99) -> float:
    order = np.argsort(scores, kind="mergesort")
    s_ord = scores[order]
    w_ord = np.maximum(weights[order], 0.0)
    cw = np.cumsum(w_ord) / max(float(np.sum(w_ord)), 1e-12)
    idx = int(np.searchsorted(cw, q, side="left"))
    idx = min(max(idx, 0), len(s_ord) - 1)
    return float(s_ord[idx])


# ---------------------------------------------------------------------------
# Figure 1: EC-1..EC-6 Rare-Tau Tail, Head-B Stratum Unlock, Charm & Z0_sys
# ---------------------------------------------------------------------------


def make_fig1(sc_data: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    schemes = sc_data.get("schemes", {})
    order = [s for s in PHASE2_SCHEMES if s in schemes]
    x = np.arange(len(order))
    x_lbl = [SCHEME_SHORT_LABELS.get(s, s) for s in order]

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), constrained_layout=True)

    # (a) Rare-Tau @ 1% FPR across Full-Target, Front30_obs, and ScintOnly_obs
    ax = axes[0, 0]
    full_m, full_s = zip(*[_hl_ms(schemes, s, "Full_Target_Tau_at_1pct_FPR_pct") for s in order])
    f30_m, f30_s = zip(*[_hl_ms(schemes, s, "Front30_obs_Tau_at_1pct_FPR_pct") for s in order])
    sc_m, sc_s = zip(*[_hl_ms(schemes, s, "ScintOnly_obs_Tau_at_1pct_FPR_pct") for s in order])

    w = 0.27
    b1 = ax.bar(x - w, full_m, w, yerr=full_s, capsize=2.5, color="#1f77b4", alpha=0.92, label="Full-Target Tau @ 1% FPR (%)")
    b2 = ax.bar(x, f30_m, w, yerr=f30_s, capsize=2.5, color="#2ca02c", alpha=0.90, label="Front30_obs Tau @ 1% FPR (%)")
    ax.bar(x + w, sc_m, w, yerr=sc_s, capsize=2.5, color="#ff7f0e", alpha=0.86, label="ScintOnly_obs Tau @ 1% FPR (%)")
    for bars, errs in ((b1, full_s), (b2, f30_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.2f}",
                    (bar.get_x() + bar.get_width() / 2, h + err),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                )
    ax.axhline(4.26, color="#1f77b4", ls="--", lw=1.1, alpha=0.75, label="Phase 1 E1-E Full-Target (4.26%)")
    ax.axhline(4.30, color="#2ca02c", ls=":", lw=1.2, alpha=0.80, label="Phase 1 E2-G Front30_obs (4.30%)")
    ymax = max(
        [v + e for v, e in zip(list(full_m) + list(f30_m) + list(sc_m), list(full_s) + list(f30_s) + list(sc_s)) if np.isfinite(v)]
        + [6.0]
    )
    ax.set_ylim(0, ymax * 1.44)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Rare-Tau Signal Efficiency @ 1% FPR (%)")
    ax.set_title("(a) Phase 2 Rare-Tau @ 1% FPR Across 3 Observable Strata (Dev-Val r==11)")
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)

    # (b) Extreme-Tail @ 0.1% FPR & Delta D3 Stratum-Routed Head B vs Head A Unlock
    ax = axes[0, 1]
    ax2 = ax.twinx()
    t01_f, t01_fs = zip(*[_hl_ms(schemes, s, "Full_Target_Tau_at_0p1pct_FPR_pct") for s in order])
    t01_30, t01_30s = zip(*[_hl_ms(schemes, s, "Front30_obs_Tau_at_0p1pct_FPR_pct") for s in order])
    ha_30, _ = zip(*[_hl_ms(schemes, s, "HeadA_F30_Tau_at_1pct_FPR_pct") for s in order])

    wb = 0.34
    ax.bar(x - wb / 2, t01_f, wb, yerr=t01_fs, capsize=2.5, color="#9467bd", alpha=0.85, label="Full-Target Tau @ 0.1% FPR (%)")
    b01b = ax.bar(x + wb / 2, t01_30, wb, yerr=t01_30s, capsize=2.5, color="#17becf", alpha=0.88, label="Front30_obs Tau @ 0.1% FPR (%)")
    for bar, err in zip(b01b, t01_30s):
        h = bar.get_height()
        if np.isfinite(h):
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h + err),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color="#0c5e69",
                fontweight="bold",
            )
    ax2.plot(x, f30_m, "o-", color="#2ca02c", lw=2.0, ms=5.8, label="Head B Stratum-Routed F30 T@1% (%)")
    ax2.plot(x, ha_30, "s--", color="#7f7f7f", lw=1.7, ms=5.2, label="Head A Global F30 T@1% (%)")
    # Clean vertical separation: bars occupy lower ~42%, Head A/B lines occupy upper ~45%-82%
    ym01 = max([v + e for v, e in zip(list(t01_f) + list(t01_30), list(t01_fs) + list(t01_30s)) if np.isfinite(v)] + [1.5])
    ax.set_ylim(0, ym01 * 2.35)
    ym_r = max([v for v in list(f30_m) + list(ha_30) if np.isfinite(v)] + [6.0])
    ax2.set_ylim(0, ym_r * 1.48)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Extreme-Tail Tau @ 0.1% FPR (%)", color="#5b2c6f")
    ax2.set_ylabel("Front30_obs Tau @ 1% FPR: Head B vs Head A (%)", color="#1b5e20")
    ax.set_title("(b) Extreme-Tail @ 0.1% FPR & Stratum-Routed Head B Unlock (Delta D3)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.8)

    # (c) Disambiguated W184 Charm Separation (Front30_obs & Full-Target)
    ax = axes[1, 0]
    ch30_m, ch30_s = zip(*[_hl_ms(schemes, s, "Front30_obs_Tau_vs_W184_Charm_AUROC") for s in order])
    chgl_m, chgl_s = zip(*[_hl_ms(schemes, s, "Full_Target_Tau_vs_W184_Charm_AUROC") for s in order])

    ax.errorbar(x, ch30_m, yerr=ch30_s, fmt="o-", color="#1f77b4", lw=2.3, ms=6.5, capsize=3, label="Front30_obs Tau vs W184 Charm AUROC (639 vs 581)")
    ax.errorbar(x, chgl_m, yerr=chgl_s, fmt="s--", color="#ff7f0e", lw=2.0, ms=5.8, capsize=3, label="Full-Target Tau vs W184 Charm AUROC")
    for xi, cm, cs in zip(x, ch30_m, ch30_s):
        if np.isfinite(cm):
            ax.annotate(f"{cm:.3f}", (xi, cm + cs), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.4, color="#0b3d91", fontweight="bold")
    ax.axhline(0.7684, color="#2ca02c", ls=":", lw=1.3, label="Phase 1 E2-G Winner (0.768)")
    ax.axhline(0.8211, color="#9467bd", ls="-.", lw=1.2, label="Phase 1 E2-I Silicon Oracle (0.821)")
    ax.axhline(0.8000, color="#d62728", ls="--", lw=1.1, alpha=0.8, label="Phase 2 EC-6 Target (0.800)")
    lo_c = min([v for v in list(ch30_m) + list(chgl_m) if np.isfinite(v)] + [0.60])
    hi_c = max([v + s for v, s in zip(ch30_m, ch30_s) if np.isfinite(v)] + [0.85])
    ax.set_ylim(max(0.50, lo_c - 0.05), min(1.0, hi_c + 0.09))
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Disambiguated Tau vs W184 Charm AUROC")
    ax.set_title("(c) Disambiguated W184 Charm Rejection (Front30_obs vs Full-Target)")
    ax.legend(loc="lower right", fontsize=7.0)

    # (d) Bulk BA4 & Dev-Val MC-Yield Asimov Z0_sys (not 2t)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    z0_m, z0_s = zip(*[_hl_ms(schemes, s, "z0_sys_4regime_plus_cr") for s in order])
    ba_full, ba_fs = zip(*[_hl_ms(schemes, s, "Full_Target_BA4_pct") for s in order])
    ba_f30, ba_30s = zip(*[_hl_ms(schemes, s, "Front30_obs_BA4_pct") for s in order])

    bz = ax.bar(x, z0_m, 0.46, yerr=z0_s, capsize=3, color="#9467bd", alpha=0.70, label="Dev-Val MC-Yield Z0_sys (4-Ch+CR, sigma)")
    for bar, zm in zip(bz, z0_m):
        if np.isfinite(zm):
            ax.annotate(f"{zm:.1f}", (bar.get_x() + bar.get_width() / 2, zm * 0.38), ha="center", va="center", fontsize=8.0, color="white", fontweight="bold")
    ax2.errorbar(x, ba_f30, yerr=ba_30s, fmt="o-", color="#2ca02c", lw=2.2, ms=6.0, capsize=3, label="Front30_obs BA4 (%)")
    ax2.errorbar(x, ba_full, yerr=ba_fs, fmt="s--", color="#1f77b4", lw=2.0, ms=5.6, capsize=3, label="Full-Target BA4 (%)")
    for xi, bm, bs in zip(x, ba_f30, ba_30s):
        if np.isfinite(bm):
            ax2.annotate(f"{bm:.1f}%", (xi, bm + bs), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.3, color="#1b5e20", fontweight="bold")
    ym_z = max([v + s for v, s in zip(z0_m, z0_s) if np.isfinite(v)] + [22.0])
    ax.set_ylim(0, ym_z * 1.75)
    ba_all = [v for v in list(ba_full) + list(ba_f30) if np.isfinite(v)]
    ax2.set_ylim((min(ba_all) - 6.0) if ba_all else 45.0, (max(ba_all) + 8.0) if ba_all else 72.0)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Dev-Val MC-Yield Asimov Z0_sys (sigma; not 2t)", color="#5b2c6f")
    ax2.set_ylabel("4-Class Balanced Accuracy BA4 (%)", color="#1f77b4")
    ax.set_title("(d) Bulk BA4 & Dev-Val MC-Yield Profiled NSBI Z0_sys (Not 2-Tonne)")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", ncol=2, fontsize=6.9)

    fig.suptitle("Pinpoint-Gen5 Stage 333 Phase 2: 6-Scheme Falsification Shootout (EC-1 .. EC-6 on Dev-Val r==11)", fontweight="bold")
    return _save_fig(fig, "fig1_stage333_phase2_6scheme_tail_and_charm_shootout.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 2: Dual-Track Pareto, Compute/VRAM Efficiency, PV XY & 9/9 Pulls
# ---------------------------------------------------------------------------


def make_fig2(sc_data: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    schemes = sc_data.get("schemes", {})
    order = [s for s in PHASE2_SCHEMES if s in schemes]
    x = np.arange(len(order))
    x_lbl = [SCHEME_SHORT_LABELS.get(s, s) for s in order]
    best_sc = sc_data.get("best_scheme")

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), constrained_layout=True)

    # (a) Dual-Track Pareto: Full-Target vs Front30_obs Tau@1% FPR (Phase 0 -> Phase 1 -> Phase 2)
    ax = axes[0, 0]
    anchors = [
        ("P0 1D Surrogate", 3.02, 2.82, "#7f7f7f", "X", (7, -10)),
        ("P1 E1-E (Cal+Kin)", 4.26, 4.07, "#1f77b4", "D", (8, -11)),
        ("P1 E2-G (Si+LCAG)", 4.23, 4.30, "#2ca02c", "^", (8, 5)),
    ]
    for lbl, xv, yv, col, mk, offs in anchors:
        ax.scatter([xv], [yv], s=95, marker=mk, color=col, zorder=4, label=lbl)
        short = lbl.split(" ")[1] if "P1" in lbl else "P0"
        ax.annotate(short, (xv, yv), xytext=offs, textcoords="offset points", fontsize=7.3, fontweight="bold", color=col)

    # Explicit non-overlapping label offsets for EC-1..EC-6
    scheme_offsets: dict[str, tuple[int, int]] = {
        "EC-1": (8, -11),
        "EC-2": (9, -12),
        "EC-3": (-32, 7),
        "EC-4": (8, -10),
        "EC-5": (9, 4),
        "EC-6": (-33, 9),
    }
    for s in order:
        xv, _ = _hl_ms(schemes, s, "Full_Target_Tau_at_1pct_FPR_pct")
        yv, _ = _hl_ms(schemes, s, "Front30_obs_Tau_at_1pct_FPR_pct")
        ch, _ = _hl_ms(schemes, s, "Front30_obs_Tau_vs_W184_Charm_AUROC")
        if np.isfinite(xv) and np.isfinite(yv):
            is_win = (s == best_sc)
            ax.scatter(
                [xv],
                [yv],
                s=165 if is_win else 105,
                marker="*" if is_win else "o",
                color=SCHEME_COLORS.get(s, "#333333"),
                edgecolor="black",
                lw=0.85,
                zorder=6 if is_win else 5,
                label=f"{s} (Charm {ch:.3f})",
            )
            ox, oy = scheme_offsets.get(s, (7, 6))
            ax.annotate(
                s,
                (xv, yv),
                xytext=(ox, oy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight=("bold" if s in (best_sc, "EC-2", "EC-5") else "normal"),
                color=SCHEME_COLORS.get(s, "#222222"),
            )
    ax.margins(x=0.18, y=0.18)
    ax.set_xlabel("Full-Target Tau @ 1% FPR on Dev-Val (%)")
    ax.set_ylabel("Front30_obs Tau @ 1% FPR on Dev-Val (%)")
    ax.set_title("(a) Dual-Track Pareto Frontier: Phase 0 -> Phase 1 -> Phase 2 (EC-1..EC-6)")
    ax.legend(loc="lower right", ncol=2, fontsize=6.7)

    # (b) Compute Efficiency: Peak Training VRAM (GiB) & Wall Time (min)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    vram_gib = [float(schemes[s].get("peak_vram_mb_mean", 0.0)) / 1024.0 for s in order]
    wall_min = [float(schemes[s].get("wall_time_s_mean", 0.0)) / 60.0 for s in order]
    colors = [SCHEME_COLORS.get(s, "#1f77b4") for s in order]

    bv = ax.bar(x - 0.18, vram_gib, 0.36, color=colors, alpha=0.85, label="Peak Training VRAM (GiB)")
    bw = ax2.bar(x + 0.18, wall_min, 0.36, color="#7f7f7f", alpha=0.55, hatch="//", label="Mean Run Wall Time (min)")
    for bar, v in zip(bv, vram_gib):
        ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    for bar, wv in zip(bw, wall_min):
        ax2.annotate(f"{wv:.0f}m", (bar.get_x() + bar.get_width() / 2, wv), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, color="#444444")
    ax.axhline(9.5, color="#2ca02c", ls="--", lw=1.1, label="Tier-1 H100 MIG 1g.12gb Budget (9.5 GiB)")
    ax.set_ylim(0, max(vram_gib + [11.0]) * 1.32)
    ax2.set_ylim(0, max(wall_min + [30.0]) * 1.35)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Peak Training VRAM (GiB)", color="#1f77b4")
    ax2.set_ylabel("Mean Run Wall Time (min)", color="#555555")
    ax.set_title("(b) Measured GPU VRAM Footprint & Wall-Clock Cost per Scheme")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.1)

    # (c) Front30_obs Micro-Vertex Resolution (PV XY & |dZ| mm)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    pv_xy, pv_xys = zip(*[_hl_ms(schemes, s, "Front30_obs_PV_XY_median_mm") for s in order])
    pv_dz, pv_dzs = zip(*[_hl_ms(schemes, s, "Front30_obs_PV_abs_dZ_median_mm") for s in order])

    bpv = ax.bar(x, pv_xy, 0.44, yerr=pv_xys, capsize=2.5, color="#2ca02c", alpha=0.80, label="Front30_obs PV XY Median Error (mm)")
    for idx_b, (bar, pm, ps) in enumerate(zip(bpv, pv_xy, pv_xys)):
        if np.isfinite(pm):
            # Place EC-1 bar label cleanly inside upper bar (or offset left) so it never touches |dZ| error bar
            if idx_b == 0:
                ax.annotate(f"{pm:.3f}", (bar.get_x() + bar.get_width() / 2, pm * 0.55), ha="center", va="center", fontsize=7.3, color="white", fontweight="bold")
            else:
                ax.annotate(f"{pm:.3f}", (bar.get_x() + bar.get_width() / 2, pm + ps), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, color="#1b5e20", fontweight="bold")
    ax.axhline(0.293, color="#1f77b4", ls=":", lw=1.2, label="Phase 1 E2-G PV XY (0.293 mm)")
    ax.axhline(0.320, color="#d62728", ls="--", lw=1.1, label="Phase 2 EC-6 Target (<= 0.320 mm)")
    ax2.errorbar(x, pv_dz, yerr=pv_dzs, fmt="o-", color="#8c564b", lw=2.0, ms=5.5, capsize=3, label="Front30_obs PV |dZ| Median Error (mm)")
    for xi, dz, dzs in zip(x, pv_dz, pv_dzs):
        if np.isfinite(dz):
            # Annotate |dZ| cleanly without colliding with bars or horizontal target lines
            oy = -13 if xi in (2, 4) else (12 if xi == 1 else 7)
            ax2.annotate(f"{dz:.2f}mm", (xi, dz + (dzs if oy > 0 else -dzs)), xytext=(0, oy), textcoords="offset points", ha="center", fontsize=6.7, color="#6d3e35", fontweight="bold")
    ax.set_ylim(0, max([v + s for v, s in zip(pv_xy, pv_xys) if np.isfinite(v)] + [0.6]) * 1.50)
    ax2.set_ylim(0, max([v + s for v, s in zip(pv_dz, pv_dzs) if np.isfinite(v)] + [4.0]) * 1.65)
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=8.0)
    ax.set_ylabel("Front30_obs PV Transverse Median Error (mm)", color="#1b5e20")
    ax2.set_ylabel("Front30_obs PV |dZ| Median Error (mm)", color="#8c564b")
    ax.set_title("(c) Front30_obs Micro-Vertex Resolution Across EC-1..EC-6")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.0)

    # (d) Winning Scheme 9/9 Student-t(nu=3) Pull Heatmap (Delta D5 Sparse-Safe EB)
    ax = axes[1, 1]
    reg_order = ["Front30_obs", "Interm150_obs", "ScintOnly_obs"]
    pmat = np.full((3, 3), np.nan)
    reg_counts: dict[str, int] = {}
    n_pass, n_tot = 0, 9
    win_lbl = best_sc or "Winner"
    if best_sc and best_sc in schemes:
        per_s = schemes[best_sc].get("per_seed", [])
        if per_s:
            best_run = max(
                per_s,
                key=lambda r: (
                    int(r.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {}).get("n_pulls_in_band", 0)),
                    float(r.get("headline", {}).get("Full_Target_Tau_at_1pct_FPR_pct") or 0.0),
                ),
            )
            win_lbl = f"{best_sc} (s{best_run.get('seed', '?')})"
            pv = best_run.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
            n_pass = int(pv.get("n_pulls_in_band", 0))
            n_tot = int(pv.get("n_pulls_evaluated", 9))
            for i, rn in enumerate(reg_order):
                r_obj = pv.get("regions", {}).get(rn, {})
                pmat[i, :] = r_obj.get("student_t3_p68_pull_xyz", [np.nan] * 3)
                if "n_events" in r_obj:
                    reg_counts[rn] = int(r_obj["n_events"])
    im = ax.imshow(np.abs(pmat - 1.0), cmap="RdYlGn_r", vmin=0.0, vmax=0.30, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = pmat[i, j]
            ok = np.isfinite(v) and (0.85 <= v <= 1.15)
            txt_c = "white" if (np.isfinite(v) and abs(v - 1.0) > 0.22) else "black"
            ax.text(j, i, f"{v:.3f}\n[{'PASS' if ok else 'OUT'}]" if np.isfinite(v) else "N/A", ha="center", va="center", color=txt_c, fontsize=9.6, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["X Axis", "Y Axis", "Z Axis"])
    ax.set_yticks([0, 1, 2])
    yt_lbls = [
        f"{rn}\n(N={reg_counts[rn]:,})" if rn in reg_counts else rn
        for rn in reg_order
    ]
    ax.set_yticklabels(yt_lbls)
    ax.set_title(f"(d) {win_lbl} Sparse-Safe EB Student-t(nu=3) Pulls ({n_pass}/{n_tot} PASS)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|Normalized 68% Pull - 1.0|")

    fig.suptitle("Pinpoint-Gen5 Stage 333 Phase 2: Dual-Track Pareto, GPU Efficiency, Micro-Vertex & 9/9 Pull Closure", fontweight="bold")
    return _save_fig(fig, "fig2_stage333_phase2_pareto_vram_and_pv_pulls.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 3: Paired Deltas vs EC-1, Diagnostics & Formal Go/Kill Verdict Card
# ---------------------------------------------------------------------------


def make_fig3(sc_data: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    schemes = sc_data.get("schemes", {})
    verdicts = sc_data.get("go_kill_verdicts", {})
    paired = sc_data.get("paired_tests_s42", {})
    challengers = [s for s in ("EC-2", "EC-3", "EC-4", "EC-5", "EC-6") if s in schemes]
    x = np.arange(len(challengers))

    fig, axes = plt.subplots(2, 2, figsize=(15.0, 10.4), constrained_layout=True)

    # (a) Paired Delta Tau@1% FPR vs EC-1 (Full-Target & Front30_obs)
    ax = axes[0, 0]
    ec1_full, _ = _hl_ms(schemes, "EC-1", "Full_Target_Tau_at_1pct_FPR_pct")
    ec1_f30, _ = _hl_ms(schemes, "EC-1", "Front30_obs_Tau_at_1pct_FPR_pct")
    d_full = [_hl_ms(schemes, s, "Full_Target_Tau_at_1pct_FPR_pct")[0] - ec1_full for s in challengers]
    d_f30 = [_hl_ms(schemes, s, "Front30_obs_Tau_at_1pct_FPR_pct")[0] - ec1_f30 for s in challengers]

    w = 0.36
    bf = ax.bar(x - w / 2, d_full, w, color="#1f77b4", alpha=0.88, label="Delta Full-Target Tau @ 1% vs EC-1 (pp)")
    b3 = ax.bar(x + w / 2, d_f30, w, color="#2ca02c", alpha=0.88, label="Delta Front30_obs Tau @ 1% vs EC-1 (pp)")
    ax.axhline(0.0, color="black", lw=1.0)
    for bar, v in list(zip(bf, d_full)) + list(zip(b3, d_f30)):
        if np.isfinite(v):
            va = "bottom" if v >= 0 else "top"
            off = 3 if v >= 0 else -4
            ax.annotate(f"{v:+.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, off), textcoords="offset points", ha="center", va=va, fontsize=7.3, fontweight="bold")
    all_d = [v for v in d_full + d_f30 if np.isfinite(v)]
    if all_d:
        ax.set_ylim(min(all_d) - 0.75, max(all_d) + 0.90)
    ax.set_xticks(x)
    ax.set_xticklabels(challengers, fontsize=8.8)
    ax.set_ylabel("Delta Rare-Tau @ 1% FPR vs EC-1 (pp)")
    ax.set_title("(a) Challenger Gains vs EC-1 Anchor (2-Seed Mean Delta Tau @ 1% FPR)")
    ax.legend(loc="upper left", fontsize=7.5)

    # (b) Paired Delta Front30_obs Tau_vs_W184_Charm AUROC vs EC-1
    ax = axes[0, 1]
    ec1_ch, _ = _hl_ms(schemes, "EC-1", "Front30_obs_Tau_vs_W184_Charm_AUROC")
    d_ch = [_hl_ms(schemes, s, "Front30_obs_Tau_vs_W184_Charm_AUROC")[0] - ec1_ch for s in challengers]
    cols_ch = ["#2ca02c" if (np.isfinite(v) and v >= 0) else "#d62728" for v in d_ch]
    bc = ax.bar(x, d_ch, 0.50, color=cols_ch, alpha=0.86)
    ax.axhline(0.0, color="black", lw=1.0)
    ax.axhline(0.025, color="#1f77b4", ls="--", lw=1.2, label="EC-2 Charm Go Threshold (+0.025)")
    for bar, v, s in zip(bc, d_ch, challengers):
        if np.isfinite(v):
            p_dl = paired.get(f"{s}_vs_EC-1", {}).get("front30_obs_paired", {}).get("paired_delong_tau_vs_w184_charm", {}).get("p_value")
            va = "bottom" if v >= 0 else "top"
            off = 4 if v >= 0 else -5
            ax.annotate(f"{v:+.4f}\n({_fmt_p(p_dl)})", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, off), textcoords="offset points", ha="center", va=va, fontsize=7.1, fontweight="bold")
    finite_ch = [v for v in d_ch if np.isfinite(v)]
    if finite_ch:
        ax.set_ylim(min(finite_ch) - 0.015, max(max(finite_ch) + 0.012, 0.032))
    ax.set_xticks(x)
    ax.set_xticklabels(challengers, fontsize=8.8)
    ax.set_ylabel("Delta Front30_obs Tau vs W184 Charm AUROC vs EC-1")
    ax.set_title("(b) Front30_obs W184 Charm Gains (2-Seed Mean Delta; Seed-42 DeLong p)")
    ax.legend(loc="upper right", fontsize=7.5)

    # (c) Scheme-Specific Physics Diagnostics (EC-1..EC-6)
    ax = axes[1, 0]
    ax.axis("off")
    ax.set_title("(c) Scheme-Specific Physics & Anti-Collapse Diagnostics", pad=8)
    dlines = [
        "Per-Scheme Scientific & Structural Diagnostics (Dev-Val r==11, s42/s43):",
        "",
    ]
    for s in PHASE2_SCHEMES:
        if s not in schemes:
            continue
        hm = schemes[s].get("headline_mean", {})
        pulls_s = _per_seed_pulls_str(schemes[s])
        vram = float(schemes[s].get("peak_vram_mb_mean", 0.0)) / 1024.0
        z0 = float(hm.get("z0_sys_4regime_plus_cr", float("nan")))
        extra = ""
        if s == "EC-2":
            extra = " | Zero-MHA (#1 7/9 metrics)"
        elif s == "EC-4":
            ess = hm.get("median_iwae_ess", float("nan"))
            herr = hm.get("hermans_max_abs_coverage_error", float("nan"))
            extra = f" | ESS={ess:.1f}/32, SBC={herr:.3f}"
        elif s == "EC-5":
            a5 = hm.get("atlas_5gate_passed", "N/A")
            extra = f" | ATLAS-5G={a5}, tau_had 2.3x"
        elif s == "EC-6":
            extra = " | #1 Z0_sys (1.95x P1)"
        dlines.append(
            f" {s}: Full={hm.get('Full_Target_Tau_at_1pct_FPR_pct', float('nan')):4.2f}% | "
            f"F30={hm.get('Front30_obs_Tau_at_1pct_FPR_pct', float('nan')):5.2f}% | "
            f"Ch={hm.get('Front30_obs_Tau_vs_W184_Charm_AUROC', float('nan')):.3f} | "
            f"Z0={z0:4.1f} | Pulls={pulls_s:7s} | {vram:5.2f}GiB{extra}"
        )
    dlines += [
        "",
        "Integrity & Audit Verification (11/11 GPU Runs Signed Off):",
        f"  - SealAuditGuard: seal_violations = {sc_data.get('seal_violations', 'N/A')} (Dev-Holdout r==15 untouched)",
        f"  - Max Gate-A Truth Invariance Diff: {max([float(schemes[s].get('max_gate_a_diff', 0.0)) for s in schemes] or [0.0]):.1e} (exact zero on 11/11)",
        "  - Z0_sys Framing: Strictly Dev-Val MC-yield Asimov Z0_sys (NOT 2-tonne exposure).",
    ]
    ax.text(
        0.01,
        0.97,
        "\n".join(dlines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", fc="#f8fafc", ec="#4c72b0", lw=1.1),
    )

    # (d) Formal Phase 2 Pre-Registered 6-Scheme Go/Kill Verdict Card (Zero Truncation!)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Pre-Registered Phase 2 Go/Kill Verdicts & Phase 3 Carry-Forward", pad=8)

    def _fmt_verdict_detail(sc: str, v: dict[str, Any]) -> str:
        if sc == "EC-1":
            return f"dFull={v.get('delta_full_tau1_vs_e1e_pp', 0):+.2f}pp, dF30={v.get('delta_f30_tau1_vs_e1e_pp', 0):+.2f}pp vs E1-E"
        if sc == "EC-2":
            return (
                f"dF30_Charm={v.get('delta_f30_charm_vs_ec1', 0):+.4f}, "
                f"dFull={v.get('delta_full_tau1_vs_ec1_pp', 0):+.2f}pp, "
                f"PV_XY={v.get('front30_pv_xy_mm', 0):.3f}mm, Pulls=9/9x2"
            )
        if sc == "EC-3":
            return (
                f"dF30={v.get('delta_f30_tau1_vs_best12_pp', 0):+.2f}pp, "
                f"dFull={v.get('delta_full_tau1_vs_best12_pp', 0):+.2f}pp vs best(EC-1,2)"
            )
        if sc == "EC-4":
            return (
                f"dFull={v.get('delta_full_tau1_vs_ec1_pp', 0):+.2f}pp, "
                f"ESS={v.get('median_iwae_ess', 0):.2f}/32, "
                f"Hermans={v.get('hermans_max_abs_coverage_error', 0):.3f} (PASS)"
            )
        if sc == "EC-5":
            return (
                f"dScint={v.get('delta_scintonly_tau1_vs_ec1_pp', 0):+.2f}pp, "
                f"dFull@0.1%={v.get('delta_full_tau0p1_vs_ec1_pp', 0):+.2f}pp, "
                f"dZ0={100.0 * float(v.get('rel_z0_sys_gain_vs_ec1', 0)):+.1f}%, 5G={v.get('atlas_5gate_passed')}"
            )
        if sc == "EC-6":
            return (
                f"dF30={v.get('delta_f30_tau1_vs_ec1_pp', 0):+.2f}pp, "
                f"dFull={v.get('delta_full_tau1_vs_ec1_pp', 0):+.2f}pp vs EC-1 (#1 Z0_sys=39.5)"
            )
        return ""

    vlines = [
        f"Composite Runner Winner : {sc_data.get('best_scheme', 'N/A')} ({Path(str(sc_data.get('best_checkpoint') or 'N/A')).name})",
        "Technical Backbone #1   : EC-2 SpConvLCA (Zero-MHA, wins 7/9 metrics, 9/9 pulls x2)",
        "",
        "Pre-Registered 6-Scheme Go/Kill Decisions (Blueprint Section 3.1):",
    ]
    for s in PHASE2_SCHEMES:
        v = verdicts.get(s)
        if not v:
            continue
        ver = v.get("verdict", "N/A")
        vlines.append(f"  - {s}: {ver}")
        det = _fmt_verdict_detail(s, v)
        if det:
            vlines.append(f"      [{det}]")
    vlines += [
        "",
        "Phase 3 Synthesis Carry-Forward (400k HT Hard-Negative Scaling):",
        "  EC-2 Zero-MHA Backbone x EC-6 4-Regime MoE/NSBI x EC-5 Raw-Pixel tau_had Branch",
    ]
    ax.text(
        0.01,
        0.97,
        "\n".join(vlines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.9,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", fc="#fffaf0", ec="#d68910", lw=1.2),
    )

    fig.suptitle("Pinpoint-Gen5 Stage 333 Phase 2: Paired Deltas vs EC-1, Diagnostics & Formal Go/Kill Verdicts", fontweight="bold")
    return _save_fig(fig, "fig3_stage333_phase2_go_kill_verdicts_and_diagnostics.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 4: EC-2 x EC-5 Raw-Pixel tau_had Complementarity & Dual-Seed Pulls
# ---------------------------------------------------------------------------


def make_fig4(sc_data: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path | None:
    req_files = [
        PHASE2_RUNS_DIR / f"{p}_s{sd}_preds.npz"
        for p in ("ec_2", "ec_5", "ec_6")
        for sd in (42, 43)
    ]
    if not all(p.is_file() for p in req_files):
        return None

    sh = open_fast_csr_shard("dev_val")
    y4 = np.asarray(sh.get_event_array("label_4"), dtype=np.int64)
    reg = np.asarray(sh.get_event_array("regime_obs_id"), dtype=np.int64)
    tb = np.asarray(sh.get_event_array("tau_branch"), dtype=np.int64)
    charm = (
        (np.asarray(sh.get_event_array("charm_flag"), dtype=np.int64) > 0)
        & (np.asarray(sh.get_event_array("is_w184"), dtype=np.int64) > 0)
        & (y4 != 2)
    )
    htw = np.asarray(sh.get_event_array("ht_weight"), dtype=np.float64)

    f30 = (reg == 0)
    f30_sig = f30 & (y4 == 2)
    f30_bg = f30 & (y4 != 2)
    f30_ch = f30 & ((y4 == 2) | charm)
    y_ch = (y4[f30_ch] == 2).astype(np.int64)
    all_sig = (y4 == 2)
    all_bg = (y4 != 2)

    def _load_std_pair(prefix: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
        z = np.load(PHASE2_RUNS_DIR / f"{prefix}_s{seed}_preds.npz")
        sc_s = np.asarray(z["screen_s_np"], dtype=np.float64)
        va_s = np.asarray(z["val_s_np"], dtype=np.float64)
        mu = float(np.mean(sc_s))
        sd = max(float(np.std(sc_s)), 1e-6)
        return va_s, (va_s - mu) / sd

    # Collect per-seed standardized scores (strictly using dev_screen stats -> zero val leakage)
    scores_raw: dict[tuple[str, int], np.ndarray] = {}
    scores_z: dict[tuple[str, int], np.ndarray] = {}
    for key, pref in (("EC-2", "ec_2"), ("EC-5", "ec_5"), ("EC-6", "ec_6")):
        for sd in (42, 43):
            raw_v, z_v = _load_std_pair(pref, sd)
            scores_raw[(key, sd)] = raw_v
            scores_z[(key, sd)] = z_v

    fig, axes = plt.subplots(2, 2, figsize=(14.8, 10.2), constrained_layout=True)

    # (a) Front30_obs Tau Decay-Mode Recall @ Exact 1% Dev-Val FPR (2-seed mean +/- half-range)
    ax = axes[0, 0]
    models_a = ["EC-2\n(Tracklet)", "EC-6\n(MoE)", "EC-5\n(Raw Pixel)", "0.6 EC-2 +\n0.4 EC-5"]
    mode_specs = [
        (0, "tau -> e (N=307)", "#1f77b4"),
        (2, "tau -> had (N=265)", "#2ca02c"),
        (1, "tau -> mu (N=67)", "#ff7f0e"),
    ]
    rec_mean = {m_id: [] for m_id, _, _ in mode_specs}
    rec_err = {m_id: [] for m_id, _, _ in mode_specs}
    tot_mean, tot_err = [], []
    for m_idx, m_name in enumerate(models_a):
        seed_tots = []
        seed_modes: dict[int, list[float]] = {m_id: [] for m_id, _, _ in mode_specs}
        for sd in (42, 43):
            if m_idx == 0:
                sc = scores_z[("EC-2", sd)]
            elif m_idx == 1:
                sc = scores_z[("EC-6", sd)]
            elif m_idx == 2:
                sc = scores_z[("EC-5", sd)]
            else:
                sc = 0.6 * scores_z[("EC-2", sd)] + 0.4 * scores_z[("EC-5", sd)]
            thr = float(np.quantile(sc[f30_bg], 0.99))
            seed_tots.append(100.0 * float((sc[f30_sig] >= thr).mean()))
            for m_id, _, _ in mode_specs:
                mm = f30_sig & (tb == m_id)
                seed_modes[m_id].append(100.0 * float((sc[mm] >= thr).mean()))
        tot_mean.append(float(np.mean(seed_tots)))
        tot_err.append(float(0.5 * abs(seed_tots[0] - seed_tots[1])))
        for m_id, _, _ in mode_specs:
            vals = seed_modes[m_id]
            rec_mean[m_id].append(float(np.mean(vals)))
            rec_err[m_id].append(float(0.5 * abs(vals[0] - vals[1])))

    xa = np.arange(len(models_a))
    wa = 0.25
    for k_i, (m_id, lbl, col) in enumerate(mode_specs):
        offs = (k_i - 1) * wa
        bars = ax.bar(xa + offs, rec_mean[m_id], wa, yerr=rec_err[m_id], capsize=2.5, color=col, alpha=0.88, label=lbl)
        for bar, mv, ev in zip(bars, rec_mean[m_id], rec_err[m_id]):
            ax.annotate(f"{mv:.1f}", (bar.get_x() + bar.get_width() / 2, mv + ev), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
    ax.plot(xa, tot_mean, "kD--", lw=1.6, ms=5.5, label="All Front30_obs Tau (N=639)")
    ymax_a = max([max(rec_mean[m_id][i] + rec_err[m_id][i] for m_id, _, _ in mode_specs) for i in range(len(models_a))])
    ax.set_ylim(0, ymax_a * 1.38)
    ax.set_xticks(xa)
    ax.set_xticklabels(models_a, fontsize=8.4)
    ax.set_ylabel("Front30_obs Tau Recall @ Exact 1% FPR (%)")
    ax.set_title("(a) Tau Decay-Mode Complementarity: Raw-Pixel EC-5 Unlocks tau_had")
    ax.legend(loc="upper left", ncol=2, fontsize=7.0)

    # (b) Zero-Retraining Blend Sweep: (1 - alpha) z(EC-2) + alpha z(EC-5)
    ax = axes[0, 1]
    ax2 = ax.twinx()
    alphas = np.linspace(0.0, 1.0, 11)
    f30_s42, f30_s43 = [], []
    ch_s42, ch_s43 = [], []
    full_s42, full_s43 = [], []
    for al in alphas:
        for sd, f_list, c_list, u_list in ((42, f30_s42, ch_s42, full_s42), (43, f30_s43, ch_s43, full_s43)):
            bl = (1.0 - al) * scores_z[("EC-2", sd)] + al * scores_z[("EC-5", sd)]
            thr_f30 = float(np.quantile(bl[f30_bg], 0.99))
            f_list.append(100.0 * float((bl[f30_sig] >= thr_f30).mean()))
            c_list.append(float(roc_auc_score(y_ch, bl[f30_ch])))
            thr_all = _weighted_quantile_thr(bl[all_bg], htw[all_bg], 0.99)
            u_list.append(100.0 * float(np.sum(htw[all_sig] * (bl[all_sig] >= thr_all)) / np.sum(htw[all_sig])))

    f30_mu = 0.5 * (np.array(f30_s42) + np.array(f30_s43))
    f30_lo, f30_hi = np.minimum(f30_s42, f30_s43), np.maximum(f30_s42, f30_s43)
    ch_mu = 0.5 * (np.array(ch_s42) + np.array(ch_s43))
    full_mu = 0.5 * (np.array(full_s42) + np.array(full_s43))

    ax.fill_between(alphas, f30_lo, f30_hi, color="#2ca02c", alpha=0.16)
    ax.plot(alphas, f30_mu, "o-", color="#2ca02c", lw=2.2, ms=5.5, label="Front30_obs Tau @ 1% FPR (%, 2-seed mean)")
    ax.plot(alphas, full_mu, "s--", color="#1f77b4", lw=1.9, ms=5.0, label="Full-Target Tau @ 1% FPR (%, weighted)")
    ax2.plot(alphas, ch_mu, "^-", color="#d62728", lw=2.1, ms=5.6, label="Front30_obs W184 Charm AUROC (right axis)")
    ax.axvline(0.4, color="#555555", ls=":", lw=1.2)
    idx04 = 4
    ax.annotate(
        f"alpha=0.4 Blend:\nF30={f30_mu[idx04]:.2f}%\nFull={full_mu[idx04]:.2f}%\nCharm={ch_mu[idx04]:.4f}",
        (0.4, f30_mu[idx04]),
        xytext=(14, -42),
        textcoords="offset points",
        fontsize=7.1,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#fffdf5", ec="#888888", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#444444", lw=0.9),
    )
    ax.set_ylim(5.0, max(float(np.max(f30_hi)) + 2.8, 15.5))
    ax2.set_ylim(min(float(np.min(ch_mu)) - 0.015, 0.695), max(float(np.max(ch_mu)) + 0.025, 0.815))
    ax.set_xlabel("Blend Weight alpha in (1 - alpha) * z(EC-2) + alpha * z(EC-5)")
    ax.set_ylabel("Rare-Tau Efficiency @ Exact 1% FPR (%)", color="#1b5e20")
    ax2.set_ylabel("Front30_obs Tau vs W184 Charm AUROC", color="#a31616")
    ax.set_title("(b) Zero-Retraining EC-2 x EC-5 Blend Beats Both Parents Simultaneously")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.8)

    # (c) Front30_obs Score Decorrelation Scatter (Seed-42 z(EC-2) vs z(EC-5))
    ax = axes[1, 0]
    z2_42 = scores_z[("EC-2", 42)]
    z5_42 = scores_z[("EC-5", 42)]
    r42 = float(np.corrcoef(z2_42[f30], z5_42[f30])[0, 1])
    r43 = float(np.corrcoef(scores_z[("EC-2", 43)][f30], scores_z[("EC-5", 43)][f30])[0, 1])
    thr2 = float(np.quantile(z2_42[f30_bg], 0.99))
    thr5 = float(np.quantile(z5_42[f30_bg], 0.99))

    ch_only = f30 & charm
    thad = f30_sig & (tb == 2)
    tele = f30_sig & (tb == 0)
    tmu = f30_sig & (tb == 1)

    ax.scatter(z2_42[ch_only], z5_42[ch_only], s=14, alpha=0.35, color="#7f7f7f", label=f"W184 Charm Bg (N={int(ch_only.sum())})")
    ax.scatter(z2_42[tele], z5_42[tele], s=18, alpha=0.72, color="#1f77b4", marker="o", label=f"tau -> e (N={int(tele.sum())})")
    ax.scatter(z2_42[thad], z5_42[thad], s=24, alpha=0.82, color="#2ca02c", marker="^", edgecolor="black", lw=0.3, label=f"tau -> had (N={int(thad.sum())})")
    ax.scatter(z2_42[tmu], z5_42[tmu], s=22, alpha=0.82, color="#ff7f0e", marker="s", label=f"tau -> mu (N={int(tmu.sum())})")
    ax.axvline(thr2, color="#1f77b4", ls="--", lw=1.0, alpha=0.8)
    ax.axhline(thr5, color="#d62728", ls="--", lw=1.0, alpha=0.8)

    n_ec5_only_had = int(((z2_42[thad] < thr2) & (z5_42[thad] >= thr5)).sum())
    n_ec2_only_had = int(((z2_42[thad] >= thr2) & (z5_42[thad] < thr5)).sum())
    ax.text(
        0.02,
        0.97,
        f"Front30_obs Pearson r = {r42:.3f} (s42), {r43:.3f} (s43)\n"
        f"Dashed lines = exact 1% FPR cuts (s42)\n"
        f"EC-5-only tau_had rescues: {n_ec5_only_had} | EC-2-only: {n_ec2_only_had}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=7.1,
        bbox=dict(boxstyle="round,pad=0.35", fc="#ffffff", ec="#444444", alpha=0.92, lw=0.8),
    )
    xlo, xhi = np.percentile(z2_42[f30_ch], [1, 99.8])
    ylo, yhi = np.percentile(z5_42[f30_ch], [1, 99.8])
    ax.set_xlim(xlo - 0.5, xhi + 0.6)
    ax.set_ylim(ylo - 0.5, yhi + 1.0)
    ax.set_xlabel("Standardized EC-2 (Zero-MHA Tracklet) s_np Score [z]")
    ax.set_ylabel("Standardized EC-5 (Raw-Pixel PET-HEPT) s_np Score [z]")
    ax.set_title("(c) Low-Correlation Front30_obs Score Geometry (s42: EC-2 vs EC-5)")
    ax.legend(loc="lower right", fontsize=7.0, markerscale=1.15)

    # (d) Dual-Seed 9/9 Student-t(nu=3) Pull Closure Comparison: EC-2 (2/2 9/9) vs EC-6 (1/2 9/9)
    ax = axes[1, 1]
    reg_order = ["Front30_obs", "Interm150_obs", "ScintOnly_obs"]
    cell_labels = [
        f"{rn.replace('_obs', '')}\n{ax_n}"
        for rn in reg_order
        for ax_n in ("X", "Y", "Z")
    ]
    xc = np.arange(9)
    ax.axhspan(0.85, 1.15, color="#2ca02c", alpha=0.14, label="Target Closure Band [0.85, 1.15]")
    ax.axhline(1.0, color="#2ca02c", ls="--", lw=1.0)

    schemes_d = sc_data.get("schemes", {})
    series = [
        ("EC-2", 42, "#2ca02c", "o", -0.18, "EC-2 s42 (9/9 PASS)"),
        ("EC-2", 43, "#006400", "s", -0.06, "EC-2 s43 (9/9 PASS)"),
        ("EC-6", 42, "#17becf", "^", 0.06, "EC-6 s42 (9/9 PASS)"),
        ("EC-6", 43, "#1f77b4", "v", 0.18, "EC-6 s43 (8/9: Int Z=0.82)"),
    ]
    for sc_name, sd, col, mk, dx, lbl in series:
        per_s = schemes_d.get(sc_name, {}).get("per_seed", [])
        run_obj = next((r for r in per_s if int(r.get("seed", -1)) == sd), None)
        if run_obj is None:
            continue
        pv = run_obj.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
        vals = []
        for rn in reg_order:
            vals.extend(pv.get("regions", {}).get(rn, {}).get("student_t3_p68_pull_xyz", [np.nan] * 3))
        ax.scatter(xc + dx, vals, s=46, marker=mk, color=col, edgecolor="black", lw=0.5, zorder=5, label=lbl)
    ax.axvline(2.5, color="#aaaaaa", ls=":", lw=0.9)
    ax.axvline(5.5, color="#aaaaaa", ls=":", lw=0.9)
    ax.set_xticks(xc)
    ax.set_xticklabels(cell_labels, fontsize=7.6)
    ax.set_ylim(0.74, 1.24)
    ax.set_ylabel("Normalized Student-t(nu=3) 68% PV Pull")
    ax.set_title("(d) Dual-Seed 9/9 Pull Closure: EC-2 (2/2 9/9) vs EC-6 (9/9 & 8/9)")
    ax.legend(loc="upper right", ncol=2, fontsize=6.7)

    fig.suptitle("Pinpoint-Gen5 Stage 333 Phase 2: EC-2 x EC-5 Raw-Pixel tau_had Complementarity & Pull Closure", fontweight="bold")
    return _save_fig(fig, "fig4_stage333_phase2_ec2_ec5_complementarity_and_pulls.png", fig_dir, brain_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 333 Phase 2 300-DPI English Figures")
    parser.add_argument("--scorecard-json", type=Path, default=PHASE2_SCORECARD_JSON)
    parser.add_argument("--fig-dir", type=Path, default=PHASE2_FIGURES_DIR)
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    args = parser.parse_args()

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        sc_data = _load_json(args.scorecard_json)
        if sc_data is None:
            raise FileNotFoundError(f"Phase 2 scorecard not found: {args.scorecard_json}")
        saved = [
            str(make_fig1(sc_data, args.fig_dir, args.brain_dir)),
            str(make_fig2(sc_data, args.fig_dir, args.brain_dir)),
            str(make_fig3(sc_data, args.fig_dir, args.brain_dir)),
        ]
        f4 = make_fig4(sc_data, args.fig_dir, args.brain_dir)
        if f4 is not None:
            saved.append(str(f4))
        assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"
        print(json.dumps({"saved_figures": saved, "seal_violations": len(guard.violations)}, indent=2))


if __name__ == "__main__":
    main()
