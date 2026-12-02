"""Generate Publication-Grade 300-DPI English Figures for Pinpoint-Gen5 Stage 337 (Step 4D: Dev-Holdout r == 15).

Reads strictly unsealed Stage 337 (`step4d_holdout_r15_results.json`) and Stage 336 reference
(`phase5_pre_holdout_freeze_manifest.json`) JSONs under `Gen5SealAuditGuard(allow_untouched_holdout=True)`
(`seal_violations == 0`; ZERO touches of `Cal-A`, `Cut-B`, `Confirm`, `sealed_truth_meta/`,
`MC 10081-10084`, or `v6_clean_v3`), generating 3 publication-grade 300-DPI English figures (§5.2):
  1. `fig1_stage337_holdout_r15_vs_devval_generalization.png`
  2. `fig2_stage337_holdout_r15_atlas_5gate_closure.png`
  3. `fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png`

Enforces `#178` dual `Z0_sys` framing (`Dev-Holdout MC-Yield Asimov Z0_sys (not 2t)` vs
`Physical 2-Tonne HL-LHC Z0_sys,2t`), 100% English text, 300 DPI, zero overlapping labels, and
saves byte-identical copies to BOTH:
  - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/step4d_holdout_r15/figures/`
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

from analysis.flavour.gen5.phase4.nsbi_spline_and_sally import PHASE4_SYST_NAMES
from analysis.flavour.gen5.seal_and_splits import Gen5SealAuditGuard
from analysis.flavour.gen5.step4d_holdout.evaluate_holdout_r15 import (
    DEFAULT_RESULTS_JSON_PATH,
    DEFAULT_STEP4D_OUT_DIR,
    LOCKED_STAGE336_MANIFEST_PATH,
)

DEFAULT_FIG_DIR = DEFAULT_STEP4D_OUT_DIR / "figures"
DEFAULT_BRAIN_DIR = Path(
    "/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d"
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.3,
        "axes.labelsize": 9.3,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "savefig.dpi": 300,
    }
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSON not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_fig(fig: plt.Figure, filename: str, fig_dir: Path, brain_dir: Path | None) -> Path:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / filename
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    if brain_dir is not None and brain_dir.resolve() != fig_dir.resolve():
        brain_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out, brain_dir / filename)
    return out


def make_fig1(
    ho: dict[str, Any],
    manifest: dict[str, Any],
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    """Fig 1: Generalization (r==11 vs r==15), 9/9 PV Pulls, Locked Tong/CRC Cuts & Per-Family Breakdown."""
    ref_hl = manifest.get("dev_val_final_audit", {}).get("ensemble_headline", {})
    ho_hl = ho.get("ensemble_headline", {})
    pv = ho.get("pv_9x9", {})
    cuts = ho.get("locked_cuts_audit", {})
    pf = ho.get("per_family_breakdown", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), constrained_layout=True)

    # (a) Paired Dev-Val (r==11) vs Blind Dev-Holdout (r==15) Headline Metrics
    ax = axes[0, 0]
    metric_specs = [
        ("Full\nT@1%", "Full_Target_Tau_at_1pct_FPR_pct", 20.5),
        ("Full\nT@0.1%", "Full_Target_Tau_at_0p1pct_FPR_pct", 8.2),
        ("Front30\nT@1%", "Front30_obs_Tau_at_1pct_FPR_pct", 26.5),
        ("ScintOnly\nT@1%", "ScintOnly_obs_Tau_at_1pct_FPR_pct", 20.0),
        ("Full\nBA4", "Full_Target_BA4_pct", 57.0),
        ("Front30\nBA4", "Front30_obs_BA4_pct", 68.5),
    ]
    xm = np.arange(len(metric_specs))
    v_ref = [float(ref_hl.get(k, float("nan"))) for _, k, _ in metric_specs]
    v_ho = [float(ho_hl.get(k, float("nan"))) for _, k, _ in metric_specs]
    v_thr = [thr for _, _, thr in metric_specs]
    w = 0.36
    b1 = ax.bar(xm - w / 2, v_ref, w, color="#1f77b4", alpha=0.84, label="Dev-Val (r==11, Stage 336 Ref)")
    b2 = ax.bar(xm + w / 2, v_ho, w, color="#2ca02c", alpha=0.90, label="Blind Dev-Holdout (r==15, Zero-Refit)")
    for xi, thr in zip(xm, v_thr):
        ax.plot([xi - 0.42, xi + 0.42], [thr, thr], color="#d62728", ls="--", lw=1.2, zorder=4)
    ax.plot([], [], color="#d62728", ls="--", lw=1.2, label="Pre-Registered PASS Floor (§3)")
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
                    fontsize=6.9,
                    fontweight="bold",
                    zorder=5,
                    bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.84),
                )
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for lbl, _, _ in metric_specs], fontsize=8.0)
    ax.set_ylim(0, max([v for v in v_ref + v_ho if np.isfinite(v)] + [72.0]) * 1.24)
    ax.set_ylabel("Efficiency / Balanced Accuracy (%)")
    ax.set_title("(a) Paired Generalization: Dev-Val (r==11) vs Blind Dev-Holdout (r==15)")
    ax.legend(loc="upper left", fontsize=6.9)

    # (b) 9/9 EB Student-t(nu=3) PV Pulls Heatmap on Blind Dev-Holdout (r==15)
    ax = axes[0, 1]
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
            ax.text(
                j,
                i,
                f"{v:.3f}\n[{'PASS' if ok else 'OUT'}]" if np.isfinite(v) else "N/A",
                ha="center",
                va="center",
                color=tc,
                fontsize=9.1,
                fontweight="bold",
            )
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["X Axis", "Y Axis", "Z Axis"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels([f"{rn}\n(N={reg_counts[rn]:,})" if rn in reg_counts else rn for rn in reg_order])
    ax.set_title(
        f"(b) Blind r==15 Frozen-EB Student-t(nu=3) PV Pulls ({pv.get('n_pulls_in_band', '?')}/9 "
        f"{'PASS' if pv.get('passed_9_of_9') else 'WARN'}; F30 XY={float(ho_hl.get('Front30_obs_PV_XY_median_mm', float('nan'))):.3f} mm)"
    )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|Normalized 68% Pull - 1.0|")

    # (c) Locked Dev-Screen Tong NP (delta=0.05) & Conformal CRC Empirical FPR vs alpha
    ax = axes[1, 0]
    alphas = np.array([0.001, 0.01, 0.05, 0.10], dtype=np.float64)
    ax.plot([6e-4, 0.15], [6e-4, 0.15], "k--", lw=1.2, label="Nominal FPR = alpha")
    for mkey, lbl, col, mk, mult in (
        ("tong_np_delta0p05", "Tong NP (delta=0.05, Locked r==10)", "#1f77b4", "o", 0.92),
        ("conformal_crc", "Conformal CRC (Locked r==10)", "#ff7f0e", "s", 1.08),
    ):
        pa = cuts.get(mkey, {}).get("per_alpha", {})
        xs_a, ys_f, lo_e, hi_e = [], [], [], []
        for a in alphas:
            e = pa.get(f"alpha_{a:g}")
            if not isinstance(e, dict):
                continue
            fpr = float(e["empirical_fpr"])
            lo = float(e["fpr_ci95_lo"])
            hi = float(e["fpr_ci95_hi"])
            xs_a.append(a * mult)
            ys_f.append(max(fpr, 1e-5))
            lo_e.append(max(fpr - lo, 0.0))
            hi_e.append(max(hi - fpr, 0.0))
        if xs_a:
            ax.errorbar(
                xs_a,
                ys_f,
                yerr=[lo_e, hi_e],
                fmt=f"{mk}-",
                color=col,
                lw=1.6,
                ms=5.6,
                capsize=3.2,
                label=lbl,
            )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(6e-4, 0.16)
    ax.set_ylim(6e-4, 0.16)
    ax.set_xticks(alphas)
    ax.set_xticklabels(["0.001", "0.01", "0.05", "0.10"])
    ax.set_xlabel("Target Nominal Background FPR alpha (Log Scale)")
    ax.set_ylabel("Empirical Blind r==15 FPR +/- 95% Clopper-Pearson CI")
    ax.set_title("(c) Locked Distribution-Free Cut Calibration on Blind Dev-Holdout (r==15)")
    ax.legend(loc="lower right", fontsize=7.0)

    # (d) Per-Family Standalone vs Locked 13-Model Ensemble Breakdown on r==15
    ax = axes[1, 1]
    ax2 = ax.twinx()
    f_names = list(pf.get("family_names", []))
    pf_map = pf.get("per_family", {})
    labels_d = f_names + ["Locked\n13m Ens"]
    ft1_d = [float(pf_map.get(fn, {}).get("Full_Target_Tau_at_1pct_FPR_pct", float("nan"))) for fn in f_names] + [
        float(ho_hl.get("Full_Target_Tau_at_1pct_FPR_pct", float("nan")))
    ]
    f30_d = [float(pf_map.get(fn, {}).get("Front30_obs_Tau_at_1pct_FPR_pct", float("nan"))) for fn in f_names] + [
        float(ho_hl.get("Front30_obs_Tau_at_1pct_FPR_pct", float("nan")))
    ]
    w184_d = [float(pf_map.get(fn, {}).get("Front30_obs_Tau_vs_W184_Charm_AUROC", float("nan"))) for fn in f_names] + [
        float(ho_hl.get("Front30_obs_Tau_vs_W184_Charm_AUROC", float("nan")))
    ]
    xd = np.arange(len(labels_d))
    wd = 0.27
    bd1 = ax.bar(xd - wd, ft1_d, wd, color="#1f77b4", alpha=0.88, label="Full-Target Tau @ 1% FPR (%, left)")
    bd2 = ax.bar(xd, f30_d, wd, color="#2ca02c", alpha=0.88, label="Front30_obs Tau @ 1% FPR (%, left)")
    bd3 = ax2.bar(xd + wd, w184_d, wd, color="#9467bd", alpha=0.84, label="Front30 W184 Charm AUROC (right)")
    for bars in (bd1, bd2):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                ax.annotate(
                    f"{h:.1f}",
                    (bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold",
                )
    for bar in bd3:
        h = bar.get_height()
        if np.isfinite(h):
            ax2.annotate(
                f"{h:.3f}",
                (bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=6.7,
                fontweight="bold",
                color="#5b2c6f",
            )
    ax.set_xticks(xd)
    ax.set_xticklabels(labels_d, fontsize=8.0)
    ax.set_ylim(0, max([v for v in ft1_d + f30_d if np.isfinite(v)] + [30.0]) * 1.38)
    ax2.set_ylim(0.75, 0.94)
    ax.set_ylabel("Rare-Tau Efficiency @ 1% FPR (%)")
    ax2.set_ylabel("Front30 Tau vs W184 Charm AUROC", color="#5b2c6f")
    ax2.spines["top"].set_visible(False)
    ax.set_title("(d) Per-Family Standalone vs Locked 13-Model Ensemble (Blind r==15)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=6.7)

    fig.suptitle(
        "Pinpoint-Gen5 Stage 337 (Step 4D): One-Shot Zero-Tuning Blind Dev-Holdout (r==15) Generalization",
        fontweight="bold",
    )
    return _save_fig(fig, "fig1_stage337_holdout_r15_vs_devval_generalization.png", fig_dir, brain_dir)


def make_fig2(
    ho: dict[str, Any],
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    """Fig 2: Blind r==15 ATLAS 5-Gate Closure (Gates 1-5 & Dual Z0_sys 10-Nuis + Pure-7)."""
    nsbi = ho.get("nsbi_closure", {})
    a5 = nsbi.get("atlas_5_gates", {})
    dz10 = nsbi.get("dual_z0", {})
    dz7 = nsbi.get("dual_z0_pure7_manifest_only", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), constrained_layout=True)

    # (a) Gate 1: Frozen Bag5ResMLP-CARL Calibration on Blind r==15
    ax = axes[0, 0]
    g1_pp = a5.get("gate1_carl_calibration", {}).get("per_process", {})
    procs = list(g1_pp.keys()) or ["eCC_light", "eCC_charm", "muCC_light", "muCC_charm", "NC"]
    x = np.arange(len(procs))
    slopes = [float(g1_pp.get(p, {}).get("slope", float("nan"))) for p in procs]
    expg = [float(g1_pp.get(p, {}).get("E_bkg_exp_g", float("nan"))) for p in procs]
    w = 0.35
    b1 = ax.bar(x - w / 2, slopes, w, color="#1f77b4", alpha=0.88, label="Blind r==15 Logistic Slope (Target 1.00 +/- 0.05)")
    b2 = ax.bar(x + w / 2, expg, w, color="#2ca02c", alpha=0.86, label="Blind r==15 E_bkg[exp(g_k)] Martingale (Target 1.00)")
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
    g1_max = float(a5.get("gate1_carl_calibration", {}).get("max_abs_slope_err", float("nan")))
    ax.set_ylim(0.70, max([v for v in slopes + expg if np.isfinite(v)] + [1.22]) + 0.08)
    ax.set_xticks(x)
    ax.set_xticklabels(procs, fontsize=8.0)
    ax.set_ylabel("Calibration Slope / Martingale Expectation")
    ax.set_title(f"(a) Gate 1: Frozen Bag5ResMLP-CARL on Blind r==15 (max|sl-1|={g1_max:.4f})")
    ax.legend(loc="lower right", fontsize=6.9)

    # (b) Gate 2: 1D Observable Reweighting Closure Heatmap on Blind r==15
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
    g2_raw = float(g2_block.get("gate2_raw_mean_chi2_ndof", g2_block.get("mean_chi2_ndof", float("nan"))))
    g2_adj = float(g2_block.get("gate2_finite_ncal_adjusted", float("nan")))
    adj_tag = "PASS" if bool(g2_block.get("passed_finite_ncal_adjusted", False)) else "WARN"
    ax.set_title(f"(b) Gate 2: Blind r==15 Reweight chi2/ndof (Raw={g2_raw:.2f}, N_cal-Adj={g2_adj:.2f} {adj_tag})")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Reduced chi2 / ndof")

    # (c) Gate 3: LIVE Blind 5/5 Systematic Quadratic Morphing Closure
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
    bp = ax.bar(xs - 0.18, cp_plot, 0.36, color="#ff7f0e", alpha=0.88, label="+1 sigma Frozen C^1 Huber Quadratic Morphing")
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
        ax.set_ylim(0.0, ym3 * 1.48)
        ax.set_ylabel("Morphing Closure chi2 / ndof")
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("_", "\n") for s in systs], fontsize=7.8)
    ax.set_title("(c) Gate 3: LIVE Blind r==15 Quadratic Morphing Closure (5/5 Systematics)")
    ax.legend(loc="upper right", fontsize=6.8)

    # (d) Gate 4 (Seed Stability) & Gate 5 Dual Z0_sys (10-Nuis + Pure-7 Zero-Refit)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    mc_key = "dev_holdout_mc_yield" if "dev_holdout_mc_yield" in dz10 else "dev_val_mc_yield"
    mc_b = dz10.get(mc_key, {})
    t2_b = dz10.get("physical_2t_hllhc_mc8588_exact", {})
    t2_f = dz10.get("physical_2t_hllhc_stage330_fiducial", {})
    t2_p7 = dz7.get("physical_2t_hllhc_mc8588_exact", {})
    g4_mc = a5.get("gate4_ensemble_stability", {})
    g4_2t = g4_mc.get("physical_2t_hllhc", {})

    z_mc_u = float(mc_b.get("z0_sys", float("nan")))
    z_mc_bin = float(mc_b.get("z0_binned_4sub", float("nan")))
    z_2t_u = float(t2_b.get("z0_sys_2t", float("nan")))
    z_2t_bin = float(t2_b.get("z0_binned_4sub_2t", float("nan")))
    z_2t_fid = float(t2_f.get("z0_sys_2t", float("nan")))
    z_2t_p7 = float(t2_p7.get("z0_sys_2t", float("nan")))

    b_mc = ax.bar([0, 1], [z_mc_u, z_mc_bin], 0.54, color=["#9467bd", "#c5b0d5"], alpha=0.88, label="Blind r==15 MC-Yield Z0_sys (left, not 2t)")
    b_2t = ax2.bar(
        [2.3, 3.3, 4.3, 5.3],
        [z_2t_u, z_2t_bin, z_2t_fid, z_2t_p7],
        0.54,
        color=["#2ca02c", "#98df8a", "#17becf", "#1f77b4"],
        alpha=0.90,
        label="Physical 2t HL-LHC Z0_sys,2t (right)",
    )
    for bar, v in zip(b_mc, [z_mc_u, z_mc_bin]):
        if np.isfinite(v):
            ax.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#5b2c6f")
    for bar, v in zip(b_2t, [z_2t_u, z_2t_bin, z_2t_fid, z_2t_p7]):
        if np.isfinite(v):
            ax2.annotate(f"{v:.2f}", (bar.get_x() + bar.get_width() / 2, v), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#1b5e20")
    ax.set_xticks([0, 1, 2.3, 3.3, 4.3, 5.3])
    ax.set_xticklabels(
        ["MC-Yield\nUnbin", "MC-Yield\n4-Bin", "2t Exact\n(10-nuis)", "2t Exact\n4-Bin", "2t Fiduc.\n(10-nuis)", "2t Exact\n(Pure-7)"],
        fontsize=7.4,
    )
    ax.set_ylim(0, max([v for v in (z_mc_u, z_mc_bin) if np.isfinite(v)] + [10.0]) * 1.48)
    ax2.set_ylim(0, max([v for v in (z_2t_u, z_2t_bin, z_2t_fid, z_2t_p7) if np.isfinite(v)] + [0.5]) * 1.56)
    ax.set_ylabel("Dev-Holdout MC-Yield Z0_sys (sigma; not 2t)", color="#5b2c6f")
    ax2.set_ylabel("Physical 2-Tonne HL-LHC Z0_sys,2t (sigma)", color="#1b5e20")
    ax2.spines["top"].set_visible(False)
    cv_mc = float(g4_mc.get("z0_cv_pct", float("nan")))
    cv_2t = float(g4_2t.get("z0_cv_pct", float("nan")))
    ax.set_title(f"(d) Gate 4–5 Dual Z0_sys (10-Nuis & Pure-7; MC CV={cv_mc:.2f}%, 2t CV={cv_2t:.2f}%)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=6.7)

    fig.suptitle(
        "Pinpoint-Gen5 Stage 337 (Step 4D): Blind Dev-Holdout (r==15) ATLAS 5-Gate NSBI Closure",
        fontweight="bold",
    )
    return _save_fig(fig, "fig2_stage337_holdout_r15_atlas_5gate_closure.png", fig_dir, brain_dir)


def make_fig3(
    ho: dict[str, Any],
    manifest: dict[str, Any],
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    """Fig 3: Blind r==15 Wilks Null Closure, Hermans SBC, Paired Stress400 & Cryptographic Sign-Off Card."""
    nsbi = ho.get("nsbi_closure", {})
    wilks = nsbi.get("wilks_null_toys", {})
    herm = nsbi.get("hermans_sbc", {})
    st_ho = ho.get("stress_summary_table", {})
    st_ref = manifest.get("dev_val_final_audit", {}).get("stress_summary_table", {})

    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4), constrained_layout=True)

    # (a) 2,000-Toy Frequentist Wilks Null Closure on Blind r==15
    ax = axes[0, 0]
    nom_p = [0.05, 0.01, 0.00135]
    emp_p = [
        float(wilks.get("emp_rate_z_gt_1p645", float("nan"))),
        float(wilks.get("emp_rate_z_gt_2p326", float("nan"))),
        float(wilks.get("emp_rate_z_gt_3p0", float("nan"))),
    ]
    xw = np.arange(3)
    emp_plot = [v if (np.isfinite(v) and v > 0.0) else 5.5e-4 for v in emp_p]
    ax.bar(xw - 0.18, nom_p, 0.36, color="#7f7f7f", alpha=0.75, label="Asymptotic Half-chi2_1 Tail Phi(-Z)")
    ax.bar(
        xw + 0.18,
        emp_plot,
        0.36,
        color="#17becf",
        alpha=0.90,
        label=f"Blind r==15 Null Toys (N={wilks.get('n_toys', 0)}, conv={100.0*float(wilks.get('converged_frac', 0.0)):.1f}%)",
    )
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
    ax.set_title(f"(a) Blind r==15 Wilks Null Closure (p(q0=0)={q0_zf:.3f}, KS p={ks_p:.3f})")
    ax.legend(loc="upper right", fontsize=6.8)

    # (b) 1,000-Draw Hermans SBC Expected Coverage on Blind r==15
    ax = axes[0, 1]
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
    ax.set_ylabel("Empirical Coverage on Physical 2t HL-LHC (r==15)")
    ax.set_title(f"(b) Blind r==15 Hermans SBC Calibration (N={herm.get('n_draws', 0)}, conv={100.0*float(herm.get('converged_frac', 0.0)):.1f}%)")
    ax.legend(loc="lower right", fontsize=6.6)

    # (c) Paired 5-Systematic Stress400 Response: Dev-Val (r==11) vs Blind Dev-Holdout (r==15)
    ax = axes[1, 0]
    systs = list(PHASE4_SYST_NAMES)
    xs = np.arange(len(systs))
    d_ref = [float(st_ref.get(s, {}).get("delta_full_t1_pp", float("nan"))) for s in systs]
    d_ho = [float(st_ho.get(s, {}).get("delta_full_t1_pp", float("nan"))) for s in systs]
    b_r = ax.bar(xs - 0.18, d_ref, 0.36, color="#1f77b4", alpha=0.84, label="Dev-Val (r==11) +1 sigma Delta Full T@1% (pp)")
    b_h = ax.bar(xs + 0.18, d_ho, 0.36, color="#ff7f0e", alpha=0.88, label="Blind Dev-Holdout (r==15) +1 sigma Delta Full T@1% (pp)")
    ax.axhline(0.0, color="black", lw=0.9)
    for bars in (b_r, b_h):
        for bar in bars:
            h = bar.get_height()
            if np.isfinite(h):
                va = "bottom" if h >= 0 else "top"
                oy = 3 if h >= 0 else -3
                ax.annotate(f"{h:+.2f}", (bar.get_x() + bar.get_width() / 2, h), xytext=(0, oy), textcoords="offset points", ha="center", va=va, fontsize=6.7, fontweight="bold")
    all_d = [v for v in d_ref + d_ho if np.isfinite(v)] or [-1.0, 1.0]
    lo_y, hi_y = min(all_d + [-1.0]), max(all_d + [1.0])
    span = max(hi_y - lo_y, 2.0)
    ax.set_ylim(lo_y - 0.28 * span, hi_y + 0.32 * span)
    ax.set_xticks(xs)
    ax.set_xticklabels([s.replace("_", "\n") for s in systs], fontsize=7.8)
    ax.set_ylabel("Shift in Full-Target Tau @ 1% FPR (pp)")
    ax.set_title("(c) 5-Systematic Stress400 Stability: Dev-Val (r==11) vs Blind r==15")
    ax.legend(loc="lower right", fontsize=6.7)

    # (d) Cryptographic Stage 337 (Step 4D) Blind Verification Sign-Off Card
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Stage 337 Cryptographic Step 4D Blind Verification Sign-Off Card", pad=8)
    hl = ho.get("ensemble_headline", {})
    pv = ho.get("pv_9x9", {})
    acc = ho.get("pre_registered_acceptance_audit", {})
    dz10 = nsbi.get("dual_z0", {})
    dz7 = nsbi.get("dual_z0_pure7_manifest_only", {})
    mc_key = "dev_holdout_mc_yield" if "dev_holdout_mc_yield" in dz10 else "dev_val_mc_yield"
    w_tag = "PASS" if (float(wilks.get("emp_rate_z_gt_1p645", 1.0)) <= 0.060 and float(wilks.get("converged_frac", 0.0)) >= 0.999) else "WARN"
    h_tag = "PASS" if bool(herm.get("passed_3pct", False)) else "WARN"
    slines = [
        f"Stage / Split       : Stage 337 Step 4D | {ho.get('split_label', 'dev_holdout_r15')} (N={int(ho.get('n_events', 0)):,})",
        f"Blinding Audit      : seal={ho.get('seal_violations', 0)} | r_mod20=[{ho.get('r_mod20_min', '?')},{ho.get('r_mod20_max', '?')}] | Gate-A={float(ho.get('live_gate_a_diff', 0.0)):.1f}",
        "Permanent Seal      : Cal-A / Cut-B / Confirm / sealed_truth_meta UNTOUCHED",
        f"Parent Manifest SHA : {str(ho.get('parent_manifest_sha256', 'N/A'))[:32]}...",
        f"Holdout CSR SHA256  : {str(ho.get('dev_holdout_csr_sha256', 'N/A'))[:32]}...",
        f"Results JSON SHA256 : {str(ho.get('results_content_sha256', 'N/A'))[:32]}...",
        f"Unified g_cal Hash  : {str(nsbi.get('unified_g_cal_hash', 'N/A'))[:32]}...",
        "",
        "Blind Dev-Holdout (r==15) Zero-Refit Audit Summary:",
        f"  - Full T@1% = {float(hl.get('Full_Target_Tau_at_1pct_FPR_pct', float('nan'))):.2f}% | T@0.1% = {float(hl.get('Full_Target_Tau_at_0p1pct_FPR_pct', float('nan'))):.2f}% | BA4 = {float(hl.get('Full_Target_BA4_pct', float('nan'))):.2f}%",
        f"  - F30  T@1% = {float(hl.get('Front30_obs_Tau_at_1pct_FPR_pct', float('nan'))):.2f}% | W184 = {float(hl.get('Front30_obs_Tau_vs_W184_Charm_AUROC', float('nan'))):.4f} | PV XY = {float(hl.get('Front30_obs_PV_XY_median_mm', float('nan'))):.3f} mm ({pv.get('n_pulls_in_band', '?')}/9)",
        f"  - ATLAS Gates = {nsbi.get('n_gates_passed', '?')}/5 raw ({nsbi.get('n_gates_passed_finite_ncal_adjusted', '?')}/5 N_cal-adj) | Gate 3 = {'5/5 PASS' if nsbi.get('atlas_5_gates', {}).get('gate3_morphing_closure', {}).get('passed') else 'CHECK'}",
        f"  - Dual Z0: MC={float(dz10.get(mc_key, {}).get('z0_sys', float('nan'))):.2f} (not 2t) | 2t(10-nuis)={float(dz10.get('physical_2t_hllhc_mc8588_exact', {}).get('z0_sys_2t', float('nan'))):.2f} | 2t(Pure-7)={float(dz7.get('physical_2t_hllhc_mc8588_exact', {}).get('z0_sys_2t', float('nan'))):.2f}",
        f"  - Wilks ({wilks.get('n_toys', 0)}) = {w_tag} (Z>1.645={100*float(wilks.get('emp_rate_z_gt_1p645', float('nan'))):.2f}%) | Hermans ({herm.get('n_draws', 0)}) = {h_tag} (max={float(herm.get('max_abs_coverage_error', float('nan'))):.3f})",
        f"  - Pre-Registered §3 Checks: {acc.get('n_checks_passed', '?')}/{acc.get('n_checks_evaluated', '?')} PASS (ZERO Post-Hoc Retuning!)",
    ]
    ax.text(
        0.01,
        0.97,
        "\n".join(slines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
        family="monospace",
        bbox=dict(boxstyle="round,pad=0.48", fc="#f4fbf7", ec="#2ca02c", lw=1.2),
    )

    fig.suptitle(
        "Pinpoint-Gen5 Stage 337 (Step 4D): Frequentist Calibration, Stress400 & Cryptographic Sign-Off",
        fontweight="bold",
    )
    return _save_fig(fig, "fig3_stage337_holdout_r15_wilks_hermans_and_signoff.png", fig_dir, brain_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 337 Step 4D 300-DPI English Figures")
    parser.add_argument("--results-json", type=Path, default=DEFAULT_RESULTS_JSON_PATH)
    parser.add_argument("--manifest-json", type=Path, default=LOCKED_STAGE336_MANIFEST_PATH)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    args = parser.parse_args()

    with Gen5SealAuditGuard(allow_untouched_holdout=True) as guard:
        ho = _load_json(args.results_json)
        manifest = _load_json(args.manifest_json)
        saved = [
            str(make_fig1(ho, manifest, args.fig_dir, args.brain_dir)),
            str(make_fig2(ho, args.fig_dir, args.brain_dir)),
            str(make_fig3(ho, manifest, args.fig_dir, args.brain_dir)),
        ]
        assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"
        print(
            json.dumps(
                {
                    "saved_figures": saved,
                    "n_events": int(ho.get("n_events", 0)),
                    "r_mod20": [ho.get("r_mod20_min"), ho.get("r_mod20_max")],
                    "seal_violations": len(guard.violations),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
