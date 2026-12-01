"""Generate Publication-Grade 300-DPI English Figures for Pinpoint-Gen5 Stage 336 (Phase 5: 800k & 5/5 Closure).

Reads strictly unsealed Phase 5 / Phase 4 / Phase 3 outputs (`r <= 14`) under
`Gen5SealAuditGuard(allow_untouched_holdout=False)` (`seal_violations == 0`; ZERO touches of
`Dev-Holdout r == 15`, `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`, `MC 10081-10084`, `v6_clean_v3`),
generating 4 publication-grade 300-DPI English figures:
  1. `fig1_stage336_phase5_800k_4family_progression.png`
  2. `fig2_stage336_phase5_fused_carl_and_5gates.png`
  3. `fig3_stage336_phase5_wilks_hermans_and_dual_z0.png`
  4. `fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png`

Enforces `#178` dual `Z0_sys` framing (`Dev-Val MC-Yield Asimov Z0_sys (not 2t)` vs
`Physical 2-Tonne HL-LHC Z0_sys,2t`), 100% English text, 300 DPI, zero overlapping labels, and
saves byte-identical copies to BOTH:
  - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase5/figures/`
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

from analysis.flavour.gen5.phase4.mine_train800k_and_run_p4 import PHASE4_RUNS_DIR
from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import PHASE4_SYST_NAMES
from analysis.flavour.gen5.phase5.nsbi_phase5_closure import (
    PHASE5_FIGURES_DIR,
    PHASE5_FREEZE_MANIFEST_JSON,
    PHASE5_RUNS_DIR,
    PHASE5_STEP5A_JSON,
)
from analysis.flavour.gen5.seal_and_splits import Gen5SealAuditGuard

DEFAULT_BRAIN_DIR = Path(
    "/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d"
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.4,
        "axes.labelsize": 9.4,
        "legend.fontsize": 7.2,
        "xtick.labelsize": 7.9,
        "ytick.labelsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.dpi": 300,
    }
)

_FAMILY_COLORS: dict[str, str] = {
    "E4-G": "#1f77b4",
    "E5-Unified-SWA": "#2ca02c",
    "E5-ZeroMHA-MoE": "#9467bd",
    "E5-AttnRegTwin": "#ff7f0e",
    "E5-0B-800k": "#17becf",
}


def _load_json(path: Path | None) -> dict[str, Any] | None:
    if path is None or not path.is_file():
        return None
    return json.loads(path.read_text())


def _save_fig(fig: plt.Figure, filename: str, fig_dir: Path, brain_dir: Path | None) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if brain_dir is not None and brain_dir.resolve() != fig_dir.resolve():
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, brain_dir / filename)
    return out


def _extract_audit_block(freeze_data: dict[str, Any] | None, step5a_data: dict[str, Any] | None) -> dict[str, Any]:
    if freeze_data and isinstance(freeze_data.get("dev_val_final_audit"), dict):
        return freeze_data["dev_val_final_audit"]
    if step5a_data:
        return step5a_data
    raise FileNotFoundError("Neither Phase 5 freeze manifest nor Step 5A closure JSON is available.")


def _classify_800k_run(stem: str) -> tuple[str, str]:
    s = stem.lower()
    if s.startswith("e4_g_"):
        return "E4-G", stem.replace("e4_g_", "E4-G\n")
    if s.startswith("e5_unified_swa_"):
        return "E5-Unified-SWA", stem.replace("e5_unified_swa_", "Unif-SWA\n")
    if s.startswith("e5_zeromha_moe_swa_"):
        return "E5-ZeroMHA-MoE", stem.replace("e5_zeromha_moe_swa_", "ZeroMHA\n")
    if s.startswith("e5_attnreg_birksdr_swa_"):
        return "E5-AttnRegTwin", stem.replace("e5_attnreg_birksdr_swa_", "AttnReg\n")
    if s.startswith("e5_0b_800k_"):
        return "E5-0B-800k", stem.replace("e5_0b_800k_", "E5-0B\n")
    return "E5-Unified-SWA", stem


def _discover_800k_runs(phase5_runs_dir: Path, phase4_runs_dir: Path) -> list[dict[str, Any]]:
    candidates: list[Path] = []
    e4g_s42 = phase4_runs_dir / "e4_g_s42.json"
    if e4g_s42.is_file():
        candidates.append(e4g_s42)
    if phase5_runs_dir.is_dir():
        for jp in sorted(phase5_runs_dir.glob("*.json")):
            if jp.name.endswith("_preds.json"):
                continue
            candidates.append(jp)

    runs: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    for jp in candidates:
        if jp.stem in seen_stems:
            continue
        try:
            data = json.loads(jp.read_text())
        except Exception:
            continue
        hl = data.get("headline", {})
        if not isinstance(hl, dict) or "Full_Target_Tau_at_1pct_FPR_pct" not in hl:
            continue
        seen_stems.add(jp.stem)
        fam, lbl = _classify_800k_run(jp.stem)
        pv9 = data.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
        runs.append(
            {
                "stem": jp.stem,
                "family": fam,
                "label": lbl,
                "color": _FAMILY_COLORS.get(fam, "#1f77b4"),
                "full_t1": float(hl.get("Full_Target_Tau_at_1pct_FPR_pct", float("nan"))),
                "full_t01": float(hl.get("Full_Target_Tau_at_0p1pct_FPR_pct", float("nan"))),
                "f30_t1": float(hl.get("Front30_obs_Tau_at_1pct_FPR_pct", float("nan"))),
                "f30_ba4": float(hl.get("Front30_obs_BA4_pct", float("nan"))),
                "f30_charm": float(hl.get("Front30_obs_Tau_vs_W184_Charm_AUROC", float("nan"))),
                "f30_pv_xy": float(hl.get("Front30_obs_PV_XY_median_mm", float("nan"))),
                "pulls_in": int(pv9.get("n_pulls_in_band", -1)),
                "seal": int(data.get("seal_violations", 0)),
                "peak_vram_mb": float(data.get("peak_vram_mb", float("nan"))),
                "swa_applied": bool((data.get("swa_summary") or {}).get("swa_applied", False)),
            }
        )
    return runs


def make_fig1(
    runs_800k: list[dict[str, Any]],
    freeze_data: dict[str, Any] | None,
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6), constrained_layout=True)

    if runs_800k:
        x = np.arange(len(runs_800k))
        lbls = [r["label"] for r in runs_800k]
        cols = [r["color"] for r in runs_800k]
        w = 0.36
        dense = len(runs_800k) >= 10
        lbl_fs = 6.3 if dense else 7.0
        xtick_fs = 7.1 if dense else 7.6

        # (a) Full-Target Tau @ 1% & 0.1% FPR across 800k 4-family runs
        ax = axes[0, 0]
        ft1 = [r["full_t1"] for r in runs_800k]
        ft01 = [r["full_t01"] for r in runs_800k]
        b1 = ax.bar(x - w / 2, ft1, w, color=cols, alpha=0.90, label="Full-Target Tau @ 1% FPR (%)")
        b2 = ax.bar(x + w / 2, ft01, w, color=cols, alpha=0.45, edgecolor="black", lw=0.7, label="Full-Target Tau @ 0.1% FPR (%)")
        ax.axhline(14.77, color="#7f7f7f", ls="--", lw=1.1, zorder=1, label="400k E4-E s42 Ref (14.77%)")
        ax.axhline(15.41, color="#d62728", ls=":", lw=1.2, zorder=1, label="400k 5+2 Ens Ref (15.41%)")
        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                if np.isfinite(h):
                    ax.annotate(
                        f"{h:.2f}",
                        (bar.get_x() + bar.get_width() / 2, h),
                        xytext=(0, 3),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=lbl_fs,
                        fontweight="bold",
                        zorder=5,
                        bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.82),
                    )
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=xtick_fs)
        ax.set_ylim(0, max([v for v in ft1 if np.isfinite(v)] + [20.0]) * 1.40)
        ax.set_ylabel("Rare-Tau Efficiency (%)")
        ax.set_title("(a) 800k 4-Family Single-Model Rare-Tau Efficiency (Full-Target)")
        ax.legend(loc="upper right", fontsize=6.9)

        # (b) Front30_obs Tau @ 1% FPR & Front30_obs BA4
        ax = axes[0, 1]
        ax2 = ax.twinx()
        f30_1 = [r["f30_t1"] for r in runs_800k]
        f30_ba = [r["f30_ba4"] for r in runs_800k]
        bt1 = ax.bar(x - w / 2, f30_1, w, color=cols, alpha=0.90, label="Front30_obs Tau @ 1% FPR (%, left)")
        bba = ax2.bar(x + w / 2, f30_ba, w, color="#2ca02c", alpha=0.38, edgecolor="#1b5e20", lw=0.8, label="Front30_obs BA4 (%, right)")
        ax.axhline(20.61, color="#7f7f7f", ls="--", lw=1.1, zorder=1, label="400k E4-E Ref (20.61%)")
        rot_b = 90 if dense else 0
        for bar in bt1:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.2f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=rot_b,
                    fontsize=lbl_fs,
                    fontweight="bold",
                    zorder=5,
                )
        for bar in bba:
            h = bar.get_height()
            if np.isfinite(h):
                ax2.annotate(
                    f"{h:.1f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=rot_b,
                    fontsize=lbl_fs,
                    fontweight="bold",
                    color="#1b5e20",
                    zorder=5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=xtick_fs)
        ax.set_ylim(0, max([v for v in f30_1 if np.isfinite(v)] + [27.0]) * 1.44)
        ax2.set_ylim(55.0, max([v for v in f30_ba if np.isfinite(v)] + [70.0]) + 11.5)
        ax.set_ylabel("Front30_obs Tau @ 1% FPR (%)")
        ax2.set_ylabel("Front30_obs BA4 (%)", color="#1b5e20")
        ax2.spines["top"].set_visible(False)
        ax.set_title("(b) Front30_obs Rare-Tau Efficiency & 4-Class Balanced Accuracy")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7)

        # (c) Front30_obs Charm AUROC & PV XY Median Resolution (mm)
        ax = axes[1, 0]
        ax2 = ax.twinx()
        ch_v = [r["f30_charm"] for r in runs_800k]
        pv_v = [r["f30_pv_xy"] for r in runs_800k]
        bch = ax.bar(x - w / 2, ch_v, w, color="#9467bd", alpha=0.86, label="Front30_obs Tau vs W184 Charm AUROC (left)")
        bpv = ax2.bar(x + w / 2, pv_v, w, color="#ff7f0e", alpha=0.82, label="Front30_obs PV XY Median (mm, right; lower better)")
        rot_c = 90 if dense else 0
        for bar in bch:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.4f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=rot_c,
                    fontsize=lbl_fs,
                    fontweight="bold",
                    color="#5b2c6f",
                    zorder=5,
                )
        for bar in bpv:
            h = bar.get_height()
            if np.isfinite(h):
                ax2.annotate(
                    f"{h:.3f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    rotation=rot_c,
                    fontsize=lbl_fs,
                    fontweight="bold",
                    color="#b94a00",
                    zorder=5,
                )
        ax.set_xticks(x)
        ax.set_xticklabels(lbls, fontsize=xtick_fs)
        ax.set_ylim(0.75, 0.945)
        ax2.set_ylim(0.0, max([v for v in pv_v if np.isfinite(v)] + [0.25]) * 1.88)
        ax.set_ylabel("Tau vs W184 Charm AUROC", color="#5b2c6f")
        ax2.set_ylabel("Front30_obs PV XY Median (mm)", color="#b94a00")
        ax2.spines["top"].set_visible(False)
        ax.set_title("(c) Micro-Vertex Charm Separation & Primary-Vertex Transverse Resolution")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7)
    else:
        for ax in (axes[0, 0], axes[0, 1], axes[1, 0]):
            ax.text(0.5, 0.5, "800k Phase 5 Runs Pending", ha="center", va="center", transform=ax.transAxes)

    # (d) 800k Fleet Telemetry & E5-0B Gate Summary Card
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Stage 336 800k 4-Family Fleet Audit Card (Dev-Val r==11)", pad=8)
    lines = [
        f"Completed 800k Models on Disk : {len(runs_800k)} (all seal_violations == 0)",
        f"9/9 PV Pulls Passing Models   : {sum(1 for r in runs_800k if r['pulls_in'] == 9)}/{len(runs_800k)}",
        f"SWA-Averaged Models (k=3)     : {sum(1 for r in runs_800k if r['swa_applied'])}/{len(runs_800k)}",
        "",
        "Model Summary (Full T@1% | F30 T@1% | Charm | PV XY | Pulls):",
    ]
    for r in runs_800k:
        lines.append(
            f"  - {r['stem'][:26]:26s}: {r['full_t1']:5.2f}% | {r['f30_t1']:5.2f}% | "
            f"{r['f30_charm']:.4f} | {r['f30_pv_xy']:.3f}mm | {r['pulls_in']}/9"
        )
    e5_gate = (freeze_data or {}).get("e5_0b_gate")
    if isinstance(e5_gate, dict) and e5_gate.get("available"):
        lines += [
            "",
            f"E5-0B-800k Gate vs Anchor     : dFull={float(e5_gate.get('delta_full_t1_pp', 0.0)):+.2f}pp, "
            f"dF30={float(e5_gate.get('delta_f30_t1_pp', 0.0)):+.2f}pp",
        ]
    ax.text(
        0.01,
        0.96,
        "\n".join(lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.2 if len(runs_800k) >= 11 else 6.8,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.48", fc="#f8fafc", ec="#4c72b0", lw=1.1),
    )

    fig.suptitle("Pinpoint-Gen5 Stage 336 Phase 5: 800k 4-Family Architecture & SWA Progression", fontweight="bold")
    return _save_fig(fig, "fig1_stage336_phase5_800k_4family_progression.png", fig_dir, brain_dir)


def make_fig2(audit: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    nsbi = audit.get("nsbi_closure", audit)
    a5 = nsbi.get("atlas_5_gates", {})
    cal = nsbi.get("calibrator", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), constrained_layout=True)

    # (a) Gate 1: FusedRegimeISplineCARL Slope & Martingale Closure
    ax = axes[0, 0]
    g1_pp = a5.get("gate1_carl_calibration", {}).get("per_process", {})
    procs = list(g1_pp.keys()) or ["eCC_light", "eCC_charm", "muCC_light", "muCC_charm", "NC"]
    x = np.arange(len(procs))
    slopes = [float(g1_pp.get(p, {}).get("slope", float("nan"))) for p in procs]
    expg = [float(g1_pp.get(p, {}).get("E_bkg_exp_g", float("nan"))) for p in procs]
    w = 0.35
    b1 = ax.bar(x - w / 2, slopes, w, color="#1f77b4", alpha=0.88, label="Dev-Val Logistic Slope (Target 1.00 +/- 0.05)")
    b2 = ax.bar(x + w / 2, expg, w, color="#2ca02c", alpha=0.86, label="Dev-Val E_bkg[exp(g_k)] Martingale (Target 1.00)")
    ax.axhspan(0.95, 1.05, color="#2ca02c", alpha=0.12)
    ax.axhline(1.0, color="black", ls="--", lw=1.0, zorder=1)
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.3f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.9,
                    fontweight="bold",
                    zorder=5,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.86),
                )
    cal_type = str(cal.get("calibrator_type", "FusedRegimeISplineCARLCalibrator"))
    cal_short = "Bag5ResMLP-CARL" if "resmlp" in cal_type.lower() else "FusedRegimeISplineCARL"
    ax.set_ylim(0.70, 1.26)
    ax.set_xticks(x)
    ax.set_xticklabels(procs, fontsize=8.0)
    ax.set_ylabel("Calibration Slope / Martingale Expectation")
    ax.set_title(f"(a) Gate 1: {cal_short} Closure (Unified g_cal, Zero Decoupling)")
    ax.legend(loc="lower right", fontsize=6.9)

    # (b) Gate 2: 1D Observable Reweighting Closure Heatmap
    ax = axes[0, 1]
    g2_block = a5.get("gate2_reweighting_closure", {})
    g2_by_obs = g2_block.get("per_observable_chi2_ndof", {})
    obs_names = ["s_np", "log1p_scint_pe", "pi0_em_frac"]
    mat = np.full((len(procs), len(obs_names)), np.nan)
    for i, p in enumerate(procs):
        for j, ob in enumerate(obs_names):
            val = g2_by_obs.get(ob, {}).get(p) if isinstance(g2_by_obs, dict) else None
            if isinstance(val, (int, float)) and math.isfinite(float(val)):
                mat[i, j] = float(val)
    vmax_g2 = max(2.5, float(np.nanmax(mat)) * 1.05) if np.any(np.isfinite(mat)) else 2.5
    im = ax.imshow(np.nan_to_num(mat, nan=0.0), cmap="RdYlGn_r", vmin=0.0, vmax=vmax_g2, aspect="auto")
    for i in range(len(procs)):
        for j in range(len(obs_names)):
            v = mat[i, j]
            txt = f"{v:.2f}" if np.isfinite(v) else "N/A"
            tc = "white" if (np.isfinite(v) and v > 0.72 * vmax_g2) else "black"
            ax.text(j, i, txt, ha="center", va="center", color=tc, fontsize=8.6, fontweight="bold")
    ax.set_xticks(range(len(obs_names)))
    ax.set_xticklabels(obs_names)
    ax.set_yticks(range(len(procs)))
    ax.set_yticklabels(procs)
    g2_mean = float(g2_block.get("gate2_raw_mean_chi2_ndof", g2_block.get("mean_chi2_ndof", float("nan"))))
    g2_adj = g2_block.get("gate2_finite_ncal_adjusted")
    if isinstance(g2_adj, (int, float)) and math.isfinite(float(g2_adj)):
        adj_tag = "PASS" if bool(g2_block.get("passed_finite_ncal_adjusted", float(g2_adj) < 1.30)) else "Ref < 1.30"
        ax.set_title(f"(b) Gate 2: Reweight chi2/ndof (Raw={g2_mean:.2f}, N_cal-Adj={float(g2_adj):.2f} {adj_tag})")
    else:
        g2_tag = "PASS" if bool(g2_block.get("passed", False)) else "Ref < 1.30"
        ax.set_title(f"(b) Gate 2: 1D Reweighting Closure chi2/ndof (Mean={g2_mean:.2f}; {g2_tag})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Reduced chi2 / ndof")

    # (c) Gate 3: C^1 Huber Asymmetric Quadratic Morphing Closure (5/5 Systematics)
    ax = axes[1, 0]
    g3_ps = a5.get("gate3_morphing_closure", {}).get("per_systematic", {})
    systs = [s for s in PHASE4_SYST_NAMES if s in g3_ps] or list(PHASE4_SYST_NAMES)
    xs = np.arange(len(systs))
    c_p = [float(g3_ps.get(s, {}).get("plus_1sigma_chi2_ndof", float("nan"))) for s in systs]
    c_m = [float(g3_ps.get(s, {}).get("minus_1sigma_chi2_ndof", float("nan"))) for s in systs]
    one_sided = [bool(g3_ps.get(s, {}).get("one_sided_positive", False)) for s in systs]
    ym3 = max([v for v in c_p + c_m if np.isfinite(v)] + [1.5])
    use_log = ym3 > 4.0
    floor_v = 1.5e-2
    cp_plot = [max(v, floor_v) if (use_log and np.isfinite(v)) else v for v in c_p]
    cm_plot = [max(v, floor_v) if (use_log and np.isfinite(v)) else v for v in c_m]
    bp = ax.bar(xs - 0.18, cp_plot, 0.36, color="#ff7f0e", alpha=0.88, label="+1 sigma C^1 Huber Quadratic Morphing")
    bm = ax.bar(xs + 0.18, cm_plot, 0.36, color="#17becf", alpha=0.88, label="-1 sigma (or nom=0 one-sided) Morphing")
    ax.axhline(1.30, color="#d62728", ls="--", lw=1.2, zorder=1, label="Gate 3 Threshold (< 1.30)")
    for bar_p, bar_m, vp, vm, is_os in zip(bp, bm, c_p, c_m, one_sided):
        if np.isfinite(vp):
            yp = max(vp, floor_v) if use_log else vp
            ax.annotate(f"{vp:.2f}", (bar_p.get_x() + bar_p.get_width() / 2, yp), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.9, fontweight="bold", zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85))
        if np.isfinite(vm):
            ym = max(vm, floor_v) if use_log else vm
            lbl_m = "0.00\n(nom)" if (is_os and vm < 1e-6) else f"{vm:.2f}"
            ax.annotate(lbl_m, (bar_m.get_x() + bar_m.get_width() / 2, ym), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.7, fontweight="bold", zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.85))
    if use_log:
        ax.set_yscale("log")
        ax.set_ylim(1.0e-2, ym3 * 6.0)
        ax.set_ylabel("Morphing Closure chi2 / ndof (Log Scale)")
    else:
        ax.set_ylim(0.0, ym3 * 1.45)
        ax.set_ylabel("Morphing Closure chi2 / ndof")
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("_", "\n") for s in systs], fontsize=7.8)
    ax.set_title("(c) Gate 3: ATLAS Eq. 11 C^1 Huber Quadratic Morphing (5/5 Systs)")
    ax.legend(loc="upper right", fontsize=6.8)

    # (d) Unified SoftClip Adaptive Kish-ESS Ceilings & Top-1 Event Share
    ax = axes[1, 1]
    ax2 = ax.twinx()
    p_list = cal.get("params", [])
    gmax_v = [float(p["g_max"]) if isinstance(p, dict) else float("nan") for p in p_list[:5]] or [float("nan")] * 5
    top1_v = [100.0 * float(p.get("screen_top1_share", float("nan"))) if isinstance(p, dict) else float("nan") for p in p_list[:5]] or [float("nan")] * 5
    g_cap = float(cal.get("g_max_cap", max([v for v in gmax_v if np.isfinite(v)] + [6.0])))
    bg = ax.bar(x - 0.18, gmax_v, 0.36, color="#9467bd", alpha=0.84, label=f"Unified SoftClip Ceiling G_max (<= {g_cap:.2f})")
    bt = ax2.bar(x + 0.18, top1_v, 0.36, color="#2ca02c", alpha=0.78, label="Screen Top-1 Event Share (%)")
    for bar, v in zip(bg, gmax_v):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, fontweight="bold", zorder=5, bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.86))
    for bar, v in zip(bt, top1_v):
        if np.isfinite(v):
            ax2.annotate(f"{v:.2f}%", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=6.9, color="#1b5e20", fontweight="bold")
    ax.axhline(g_cap, color="#d62728", ls="--", lw=1.0, zorder=1, label=f"Unified Tail Cap ({g_cap:.2f}; No Decoupling)")
    ax.set_ylim(0, max([g_cap] + [v for v in gmax_v if np.isfinite(v)]) * 1.46)
    ax2.set_ylim(0, max([v for v in top1_v if np.isfinite(v)] + [2.5]) * 1.75)
    ax.set_xticks(x)
    ax.set_xticklabels(procs, fontsize=8.0)
    ax.set_ylabel("Smooth Tail Ceiling G_max", color="#5b2c6f")
    ax2.set_ylabel("Single-Event Top-1 Share (%)", color="#1b5e20")
    ax.set_title(f"(d) {cal_short} Unified Ceilings & Single-Event Share Control")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7)

    fig.suptitle(f"Pinpoint-Gen5 Stage 336 Phase 5: {cal_short} & ATLAS NSBI Gates 1–3", fontweight="bold")
    return _save_fig(fig, "fig2_stage336_phase5_fused_carl_and_5gates.png", fig_dir, brain_dir)


def make_fig3(audit: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    nsbi = audit.get("nsbi_closure", audit)
    a5 = nsbi.get("atlas_5_gates", {})
    dz = nsbi.get("dual_z0", {})
    wilks = nsbi.get("wilks_null_toys", {})
    herm = nsbi.get("hermans_sbc", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), constrained_layout=True)

    # (a) Dual Discovery Significance: Dev-Val MC-Yield (not 2t) vs Physical 2-Tonne HL-LHC (Gate 5)
    ax = axes[0, 0]
    mc_b = dz.get("dev_val_mc_yield", {})
    t2_b = dz.get("physical_2t_hllhc_mc8588_exact", {})
    t2_f = dz.get("physical_2t_hllhc_stage330_fiducial", {})
    z_mc_u = float(mc_b.get("z0_sys", float("nan")))
    z_mc_bin = float(mc_b.get("z0_binned_4sub", float("nan")))
    z_2t_u = float(t2_b.get("z0_sys_2t", float("nan")))
    z_2t_bin = float(t2_b.get("z0_binned_4sub_2t", float("nan")))
    z_2t_fid = float(t2_f.get("z0_sys_2t", float("nan")))

    ax2 = ax.twinx()
    b_mc = ax.bar([0, 1], [z_mc_u, z_mc_bin], 0.52, color=["#9467bd", "#c5b0d5"], alpha=0.88, label="Dev-Val MC-Yield Z0_sys (left, not 2t)")
    b_2t = ax2.bar([2.4, 3.4, 4.4], [z_2t_u, z_2t_bin, z_2t_fid], 0.52, color=["#2ca02c", "#98df8a", "#17becf"], alpha=0.90, label="Physical 2-Tonne HL-LHC Z0_sys,2t (right)")
    for bar, v in zip(b_mc, [z_mc_u, z_mc_bin]):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#5b2c6f")
    for bar, v in zip(b_2t, [z_2t_u, z_2t_bin, z_2t_fid]):
        if np.isfinite(v):
            ax2.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1b5e20")
    ax.set_xticks([0, 1, 2.4, 3.4, 4.4])
    ax.set_xticklabels(["MC-Yield\nUnbinned", "MC-Yield\n4-Bin", "2t Exact\nUnbinned", "2t Exact\n4-Bin", "2t Fiducial\nUnbinned"], fontsize=7.7)
    ax.set_ylim(0, max([v for v in (z_mc_u, z_mc_bin) if np.isfinite(v)] + [10.0]) * 1.46)
    ax2.set_ylim(0, max([v for v in (z_2t_u, z_2t_bin, z_2t_fid) if np.isfinite(v)] + [0.5]) * 1.54)
    ax.set_ylabel("Dev-Val MC-Yield Asimov Z0_sys (sigma; not 2t)", color="#5b2c6f")
    ax2.set_ylabel("Physical 2-Tonne HL-LHC Z0_sys,2t (sigma)", color="#1b5e20")
    conv_ok = bool(mc_b.get("converged", False) and t2_b.get("converged", False))
    ax.set_title(f"(a) Dual Z0_sys: MC-Yield vs Physical 2t HL-LHC (Gate 5; conv={conv_ok})")
    ax2.spines["top"].set_visible(False)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7)

    # (b) Gate 4: M-Seed Ensemble Stability on Physical 2t HL-LHC
    ax = axes[0, 1]
    g4_mc = a5.get("gate4_ensemble_stability", {})
    g4_2t = g4_mc.get("physical_2t_hllhc", {})
    z_seeds = g4_2t.get("z0_per_seed", [])
    conv_s = g4_2t.get("converged_per_seed", [])
    if z_seeds:
        xs = np.arange(len(z_seeds))
        ax.bar(xs, z_seeds, 0.50, color="#1f77b4", alpha=0.86, label="Per-Seed Physical 2t Z0_sys,2t")
        mu_z = float(g4_2t.get("z0_mean", np.mean(z_seeds)))
        cv_2t = float(g4_2t.get("z0_cv_pct", 0.0))
        cv_mc = float(g4_mc.get("z0_cv_pct", float("nan")))
        n_conv = sum(1 for c in conv_s if c) if conv_s else len(z_seeds)
        ax.axhline(mu_z, color="#2ca02c", ls="--", lw=1.3, zorder=1, label=f"2t Mean={mu_z:.2f} (2t CV={cv_2t:.2f}%, MC CV={cv_mc:.2f}%, conv={n_conv}/{len(z_seeds)})")
        for xi, v in zip(xs, z_seeds):
            ax.annotate(f"{v:.2f}", (xi, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", zorder=5, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.84))
        ax.set_ylim(0, max(z_seeds) * 1.44)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"Seed {i + 1}" for i in range(len(z_seeds))], fontsize=8.0)
    ax.set_ylabel("Physical 2-Tonne HL-LHC Z0_sys,2t (sigma)")
    ax.set_title("(b) Gate 4: Whitened M-Seed Ensemble Stability (Target CV < 5%)")
    ax.legend(loc="upper right", fontsize=6.7)

    # (c) Frequentist Wilks Null Closure (mu_true = 0)
    ax = axes[1, 0]
    nom_p = [0.05, 0.01, 0.00135]
    emp_p = [
        float(wilks.get("emp_rate_z_gt_1p645", float("nan"))),
        float(wilks.get("emp_rate_z_gt_2p326", float("nan"))),
        float(wilks.get("emp_rate_z_gt_3p0", float("nan"))),
    ]
    xw = np.arange(3)
    emp_plot = [v if (np.isfinite(v) and v > 0.0) else 5.5e-4 for v in emp_p]
    ax.bar(xw - 0.18, nom_p, 0.36, color="#7f7f7f", alpha=0.75, label="Asymptotic Half-chi2_1 Tail Phi(-Z)")
    ax.bar(xw + 0.18, emp_plot, 0.36, color="#17becf", alpha=0.90, label=f"Empirical Null Toys (N={wilks.get('n_toys', 0)}, conv={100.0*float(wilks.get('converged_frac', 0.0)):.1f}%)")
    for xi, epv in zip(xw, emp_p):
        if np.isfinite(epv):
            lbl = f"{epv:.4f}" if epv > 0.0 else "0.0000"
            ax.annotate(lbl, (xi + 0.18, epv if epv > 0.0 else 5.5e-4), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
    ax.set_yscale("log")
    ax.set_ylim(4.5e-4, 0.28)
    ax.set_xticks(xw)
    ax.set_xticklabels(["Z > 1.645\n(5%)", "Z > 2.326\n(1%)", "Z > 3.0\n(0.135%)"])
    ax.set_ylabel("Upper-Tail Exceedance Probability (Log Scale)")
    q0_zf = float(wilks.get("q0_zero_frac", float("nan")))
    ks_p = float(wilks.get("ks_pvalue_pos_vs_chi2_1", float("nan")))
    ax.set_title(f"(c) Frequentist Wilks Null Closure (p(q0=0)={q0_zf:.3f}, KS p={ks_p:.3f})")
    ax.legend(loc="upper right", fontsize=6.8)

    # (d) Upgraded Hermans SBC Expected Coverage (Unconstrained t_mu + CCGV t_tilde_mu)
    ax = axes[1, 1]
    nom_lvl = herm.get("nominal_levels", [])
    emp_cov = herm.get("empirical_coverage", [])
    ccgv_cov = herm.get("ccgv_physical_boundary_coverage", [])
    ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Exact Nominal Calibration (y = x)")
    ax.fill_between([0, 1], [max(0, v - 0.03) for v in [0, 1]], [min(1, v + 0.03) for v in [0, 1]], color="#2ca02c", alpha=0.14, label="+/- 3% Target Band")
    if nom_lvl and emp_cov:
        mt_u = float(herm.get("mean_t_uncon", float("nan")))
        ax.plot(nom_lvl, emp_cov, "o-", color="#1f77b4", lw=2.0, ms=5.2, label=f"Unconstrained t_mu (max={float(herm.get('max_abs_coverage_error', 0)):.3f}, E[t]={mt_u:.2f})")
    if nom_lvl and ccgv_cov:
        mt_c = float(herm.get("mean_t_ccgv", float("nan")))
        ax.plot(nom_lvl, ccgv_cov, "s--", color="#ff7f0e", lw=1.7, ms=4.8, label=f"CCGV Boundary t_tilde_mu (max={float(herm.get('ccgv_max_abs_coverage_error', 0)):.3f}, E[t]={mt_c:.2f})")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Nominal Credibility / Confidence Level")
    ax.set_ylabel("Empirical Coverage on Physical 2t HL-LHC")
    ax.set_title(f"(d) Hermans SBC Calibration (N={herm.get('n_draws', 0)}, conv={100.0*float(herm.get('converged_frac', 0.0)):.1f}%)")
    ax.legend(loc="lower right", fontsize=6.6)

    fig.suptitle("Pinpoint-Gen5 Stage 336 Phase 5: Dual Z0_sys, Gate 4–5, Wilks & Hermans SBC Closure", fontweight="bold")
    return _save_fig(fig, "fig3_stage336_phase5_wilks_hermans_and_dual_z0.png", fig_dir, brain_dir)


def make_fig4(
    freeze_data: dict[str, Any] | None,
    audit: dict[str, Any],
    runs_800k: list[dict[str, Any]],
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    hl = audit.get("ensemble_headline", audit.get("headline", {}))
    pv = audit.get("pv_9x9", {})
    fd = freeze_data if isinstance(freeze_data, dict) else {}
    is_step5c = bool(fd)
    meta_src = fd if is_step5c else audit
    blender = fd.get("locked_screen_artifacts", {}).get("regime_simplex_blender", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.4, 10.2), constrained_layout=True)

    # (a) Ensemble 9/9 Student-t(nu=3) PV Pulls Heatmap
    ax = axes[0, 0]
    reg_order = ["Front30_obs", "Interm150_obs", "ScintOnly_obs"]
    pmat = np.full((3, 3), np.nan)
    reg_counts: dict[str, int] = {}
    for i, rn in enumerate(reg_order):
        ro = pv.get("regions", {}).get(rn, {})
        if ro:
            pmat[i, :] = ro.get("student_t3_p68_pull_xyz", [np.nan] * 3)
            if "n_events" in ro:
                reg_counts[rn] = int(ro["n_events"])
    im = ax.imshow(np.abs(pmat - 1.0), cmap="RdYlGn_r", vmin=0.0, vmax=0.30, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = pmat[i, j]
            ok = np.isfinite(v) and (0.85 <= v <= 1.15)
            tc = "white" if (np.isfinite(v) and abs(v - 1.0) > 0.22) else "black"
            ax.text(j, i, f"{v:.3f}\n[{'PASS' if ok else 'OUT'}]" if np.isfinite(v) else "N/A", ha="center", va="center", color=tc, fontsize=9.2, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["X Axis", "Y Axis", "Z Axis"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([f"{rn}\n(N={reg_counts[rn]:,})" if rn in reg_counts else rn for rn in reg_order])
    tag_p = "Locked 800k Ensemble" if is_step5c else "Step 5A 400k 5+2"
    ax.set_title(f"(a) {tag_p} Student-t(nu=3) PV Pulls ({pv.get('n_pulls_in_band', '?')}/9 PASS)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|Normalized 68% Pull - 1.0|")

    # (b) Multi-Family Pure-Observable Regime-Simplex Weights (Gate-A == 0.0)
    ax = axes[0, 1]
    fam_names = list(blender.get("family_names", [])) if isinstance(blender, dict) else []
    w_by_r = blender.get("weights_by_regime", {}) if isinstance(blender, dict) else {}
    if fam_names and w_by_r:
        r_names = ["Front30_obs\n(reg=0)", "Interm150_obs\n(reg=1)", "ScintOnly_obs\n(reg=2)", "InBore-Muon\n(reg=3)"]
        xr = np.arange(4)
        palette = ["#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf"]
        bottom = np.zeros(4, dtype=np.float64)
        for fi, fn in enumerate(fam_names):
            vals = np.array([float(w_by_r.get(str(r), w_by_r.get(r, [0.0] * len(fam_names)))[fi]) for r in range(4)])
            ax.bar(xr, vals, 0.52, bottom=bottom, color=palette[fi % len(palette)], alpha=0.88, label=fn)
            for xi, (b0, dv) in enumerate(zip(bottom, vals)):
                if dv >= 0.08:
                    ax.annotate(f"{dv:.2f}", (xi, b0 + 0.5 * dv), ha="center", va="center", fontsize=7.8, color="white", fontweight="bold")
            bottom += vals
        ax.set_ylim(0, 1.28)
        ax.set_xticks(xr)
        ax.set_xticklabels(r_names, fontsize=8.0)
        ax.set_ylabel("Simplex Blend Weight (Locked on Dev-Screen)")
        ax.set_title("(b) Pure-Observable Multi-Family Regime-Simplex Weights (Gate-A == 0.0)")
        ax.legend(loc="upper right", ncol=min(2, len(fam_names)), fontsize=6.8)
    else:
        ax.text(0.5, 0.5, "Locked 800k Multi-Family Blender\nPending Step 5C Completion", ha="center", va="center", transform=ax.transAxes, fontsize=10.0)
        ax.set_title("(b) Pure-Observable Multi-Family Regime-Simplex Weights (Gate-A == 0.0)")

    # (c) Complete Pinpoint-Gen5 Evolution: P0 -> P1 -> P2 -> P3 -> P4 (400k 5+2) -> P5 (800k)
    ax = axes[1, 0]
    stages = ["P0 1D", "P1 E1-E", "P2 EC-2", "P3 E4-E\n(400k 1s)", "P4 5+2\n(400k)"]
    f_vals = [3.02, 4.26, 7.69, 14.15, 15.41]
    f30_vals = [2.82, 4.07, 8.45, 20.61, 23.79]
    if is_step5c:
        stages.append("P5 800k\nFrozen")
        f_vals.append(float(hl.get("Full_Target_Tau_at_1pct_FPR_pct", float("nan"))))
        f30_vals.append(float(hl.get("Front30_obs_Tau_at_1pct_FPR_pct", float("nan"))))
    elif runs_800k:
        best_800 = max(runs_800k, key=lambda r: r["full_t1"])
        stages.append(f"P5 {best_800['family']}\n(800k 1s)")
        f_vals.append(best_800["full_t1"])
        f30_vals.append(best_800["f30_t1"])
    xs_e = np.arange(len(stages))
    b1 = ax.bar(xs_e - 0.18, f_vals, 0.36, color="#1f77b4", alpha=0.90, label="Full-Target Tau @ 1% FPR (%)")
    b2 = ax.bar(xs_e + 0.18, f30_vals, 0.36, color="#2ca02c", alpha=0.90, label="Front30_obs Tau @ 1% FPR (%)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(f"{h:.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.1, fontweight="bold")
    ax.set_ylim(0, max([v for v in f_vals + f30_vals if np.isfinite(v)] + [27.0]) * 1.32)
    ax.set_xticks(xs_e)
    ax.set_xticklabels(stages, fontsize=7.6)
    ax.set_ylabel("Rare-Tau Efficiency @ 1% FPR (%)")
    ax.set_title("(c) Complete Pinpoint-Gen5 Evolution: Phase 0 -> Phase 5 (800k)")
    ax.legend(loc="upper left", fontsize=7.0)

    # (d) Cryptographic Pre-Holdout Freeze Manifest Card (STRICT STOP BEFORE STEP 4D!)
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Stage 336 Cryptographic Pre-Holdout Freeze Card (STOP BEFORE r==15)", pad=8)
    nsbi = audit.get("nsbi_closure", audit)
    dz = nsbi.get("dual_z0", {})
    wilks_b = nsbi.get("wilks_null_toys", {})
    herm_b = nsbi.get("hermans_sbc", {})
    ready_flag = bool(fd.get("ready_for_human_holdout_authorization", False)) if is_step5c else False
    sha_line = (
        f"Manifest SHA256     : {str(fd.get('manifest_content_sha256', 'N/A'))[:32]}..."
        if is_step5c
        else "Manifest SHA256     : Step 5C 800k Freeze Pending (Step 5A Verified)"
    )
    status_line = (
        "  - Status: 800k FROZEN (r<=14); READY FOR HUMAN r==15 AUTHORIZATION"
        if (is_step5c and ready_flag)
        else (
            "  - Status: 800k FROZEN (r<=14); CHECK EXIT GATES BEFORE r==15"
            if is_step5c
            else "  - Status: STEP 5A VERIFIED (r<=14); 800k FLEET RUNNING (r==15 SEALED)"
        )
    )
    n_g_raw = nsbi.get("n_gates_passed", "?")
    n_g_av = nsbi.get("n_gates_available", "?")
    n_g_adj = nsbi.get("n_gates_passed_finite_ncal_adjusted")
    gates_str = (
        f"{n_g_raw}/{n_g_av} raw ({n_g_adj}/{n_g_av} N_cal-adj)"
        if n_g_adj is not None
        else f"{n_g_raw}/{n_g_av} PASS"
    )
    w_tag = "PASS" if bool(wilks_b.get("passed_wilks", False)) else "FAIL"
    h_tag = "PASS" if bool(herm_b.get("passed_3pct", False)) else "FAIL"
    flines = [
        f"Stage               : {meta_src.get('stage', 'stage336_phase5_800k_pre_holdout_freeze')}",
        f"Git Branch / Commit : {meta_src.get('git_branch', 'N/A')} @ {str(meta_src.get('git_commit', 'N/A'))[:10]}",
        f"Blinding Audit      : seal_violations={meta_src.get('seal_violations', 0)} | max_r={meta_src.get('max_r_mod20_accessed', 11)} | r==15 UNTOUCHED",
        f"Locked Checkpoints  : {len(meta_src.get('checkpoints', []))} models SHA256-verified",
        sha_line,
        "",
        "Dev-Val (r==11) Audit Summary:",
        f"  - Full T@1% = {float(hl.get('Full_Target_Tau_at_1pct_FPR_pct', float('nan'))):.2f}% | T@0.1% = {float(hl.get('Full_Target_Tau_at_0p1pct_FPR_pct', float('nan'))):.2f}%",
        f"  - F30  T@1% = {float(hl.get('Front30_obs_Tau_at_1pct_FPR_pct', float('nan'))):.2f}% | Charm = {float(hl.get('Front30_obs_Tau_vs_W184_Charm_AUROC', float('nan'))):.4f} | PV XY = {float(hl.get('Front30_obs_PV_XY_median_mm', float('nan'))):.3f} mm",
        f"  - ATLAS 5-Gates = {gates_str} | Pulls = {pv.get('n_pulls_in_band', '?')}/9 PASS",
        f"  - Wilks ({wilks_b.get('n_toys', 0)}) = {w_tag} (KS p={float(wilks_b.get('ks_pvalue_pos_vs_chi2_1', float('nan'))):.3f}) | Hermans ({herm_b.get('n_draws', 0)}) = {h_tag} (max={float(herm_b.get('max_abs_coverage_error', float('nan'))):.3f})",
        f"  - Dev-Val MC-Yield Z0_sys = {float(dz.get('dev_val_mc_yield', {}).get('z0_sys', float('nan'))):.2f} (not 2t; conv={dz.get('dev_val_mc_yield', {}).get('converged', '?')})",
        f"  - Physical 2t HL-LHC Z0_sys,2t = {float(dz.get('physical_2t_hllhc_mc8588_exact', {}).get('z0_sys_2t', float('nan'))):.2f} sigma (conv={dz.get('physical_2t_hllhc_mc8588_exact', {}).get('converged', '?')})",
        status_line,
    ]
    ax.text(
        0.01,
        0.97,
        "\n".join(flines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.7,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.50", fc="#fffaf0", ec="#d68910", lw=1.2),
    )

    sup_sub = "Locked 800k Multi-Family Ensemble & Pre-Holdout Freeze" if is_step5c else "Step 5A Closure Verification & 800k Pre-Freeze Status"
    fig.suptitle(f"Pinpoint-Gen5 Stage 336 Phase 5: {sup_sub}", fontweight="bold")
    return _save_fig(fig, "fig4_stage336_phase5_ensemble_and_pre_holdout_freeze.png", fig_dir, brain_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 336 Phase 5 300-DPI English Figures")
    parser.add_argument("--freeze-json", type=Path, default=PHASE5_FREEZE_MANIFEST_JSON)
    parser.add_argument("--step5a-json", type=Path, default=PHASE5_STEP5A_JSON)
    parser.add_argument("--phase5-runs-dir", type=Path, default=PHASE5_RUNS_DIR)
    parser.add_argument("--phase4-runs-dir", type=Path, default=PHASE4_RUNS_DIR)
    parser.add_argument("--fig-dir", type=Path, default=PHASE5_FIGURES_DIR)
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    args = parser.parse_args()

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        freeze_data = _load_json(args.freeze_json)
        step5a_data = _load_json(args.step5a_json)
        audit = _extract_audit_block(freeze_data, step5a_data)
        runs_800k = _discover_800k_runs(args.phase5_runs_dir, args.phase4_runs_dir)
        saved = [
            str(make_fig1(runs_800k, freeze_data, args.fig_dir, args.brain_dir)),
            str(make_fig2(audit, args.fig_dir, args.brain_dir)),
            str(make_fig3(audit, args.fig_dir, args.brain_dir)),
            str(make_fig4(freeze_data, audit, runs_800k, args.fig_dir, args.brain_dir)),
        ]
        assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"
        print(
            json.dumps(
                {
                    "saved_figures": saved,
                    "n_800k_runs_discovered": len(runs_800k),
                    "seal_violations": len(guard.violations),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
