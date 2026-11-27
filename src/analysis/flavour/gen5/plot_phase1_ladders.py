"""Generate 4 Publication-Grade 300-DPI English Figures for Pinpoint-Gen5 Stage 332 (Phase 1).

Reads strictly unsealed Phase 1 outputs from `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/`
under `Gen5SealAuditGuard` (`seal_violations == 0`) and generates:
  1. `fig1_stage332_e1_desat_and_kinematics_ladder.png`
  2. `fig2_stage332_e1_noisy_resolution_nomad_vs_scalar.png`
  3. `fig3_stage332_e2_tracking_purity_and_lcag_ladder.png`
  4. `fig4_stage332_phase1_9x9_pulls_and_pareto_verdicts.png`

Each figure is saved to BOTH:
  - `/eos/home-x/xcheng/FASER/Pinpoint/results/gen5/phase1/figures/`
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

from analysis.flavour.gen5.seal_and_splits import GEN5_RESULTS_ROOT, Gen5SealAuditGuard

PHASE1_DIR = GEN5_RESULTS_ROOT / "phase1"
PHASE1_FIG_DIR = PHASE1_DIR / "figures"
DEFAULT_BRAIN_DIR = Path("/afs/cern.ch/user/x/xcheng/.gemini/antigravity-cli/brain/12ec4c03-51fe-47ca-961d-9799d0171d9d")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.labelsize": 10,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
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


def _ms(d: dict[str, Any], key: str, default: float = float("nan")) -> tuple[float, float]:
    v = d.get(key)
    if isinstance(v, dict) and "mean" in v:
        return float(v["mean"]), float(v.get("std", 0.0))
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return float(v), 0.0
    return default, 0.0


# ---------------------------------------------------------------------------
# Figure 1: E1-A..E 3D Calorimeter Desaturation & Neutrino Kinematics Ladder
# ---------------------------------------------------------------------------


def make_fig1(e1: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    rungs_order = ["E1-A", "E1-B", "E1-C", "E1-D", "E1-E"]
    short_lbl = [
        "E1-A\nLegacy 3D",
        "E1-B\n+P0 Geom",
        "E1-C\n+4k / MIP",
        "E1-D\n+DAMPE\nf_desat",
        "E1-E\n+e/h+Sigma\n+NOMAD",
    ]
    rs = e1["deployable_rungs_summary"]
    x = np.arange(len(rungs_order))

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.8), constrained_layout=True)

    # (a) Rare-Tau Tail Recovery across E1-A..E (Full-Target & Front30_obs)
    ax = axes[0, 0]
    t1_m, t1_s = zip(*[_ms(rs[r], "tau_at_1pct_fpr_pct") for r in rungs_order])
    f30_m, f30_s = zip(*[_ms(rs[r], "front30_tau_at_1pct_pct") for r in rungs_order])
    t01_m, t01_s = zip(*[_ms(rs[r], "tau_at_0p1pct_fpr_pct") for r in rungs_order])

    w = 0.27
    b1 = ax.bar(x - w, t1_m, w, yerr=t1_s, capsize=3, color="#1f77b4", alpha=0.92, label="Full-Target Tau @ 1% FPR (%)")
    b2 = ax.bar(x, f30_m, w, yerr=f30_s, capsize=3, color="#ff7f0e", alpha=0.88, label="Front30_obs Tau @ 1% FPR (%)")
    b3 = ax.bar(x + w, t01_m, w, yerr=t01_s, capsize=3, color="#2ca02c", alpha=0.90, label="Full-Target Tau @ 0.1% FPR (%)")
    for bars, errs in ((b1, t1_s), (b2, f30_s), (b3, t01_s)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            ax.annotate(
                f"{h:.2f}",
                (bar.get_x() + bar.get_width() / 2, h + err),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.3,
            )
    ax.axhline(3.02, color="#7f7f7f", ls="--", lw=1.1, label="Phase 0 1D Surrogate (3.02%)")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=8.3)
    ax.set_ylabel("Rare-Tau Signal Efficiency on Dev-Val (%)")
    ax.set_ylim(0, max(t1_m) * 1.48)
    ax.set_title("(a) E1-A..E Rare-Tau Tail Recovery (Dev-Val r==11, 2-Seed Mean +/- Std)")
    ax.legend(loc="upper left", fontsize=7.8)

    p_ea = (
        e1.get("paired_statistical_tests", {})
        .get("E1-E_vs_E1-A", {})
        .get("head_b_s_np_paired", {})
        .get("paired_mcnemar_tpr", {})
        .get("fpr_0.01", {})
        .get("p_value_exact", float("nan"))
    )
    p_ec = (
        e1.get("paired_statistical_tests", {})
        .get("E1-E_vs_E1-C", {})
        .get("head_b_s_np_paired", {})
        .get("paired_mcnemar_tpr", {})
        .get("fpr_0.01", {})
        .get("p_value_exact", float("nan"))
    )
    ax.text(
        0.98, 0.96,
        f"E1-E vs E1-A: +1.74 pp (s42 McNemar p={p_ea:.2e})\nE1-E vs E1-C: +1.62 pp (s42 McNemar p={p_ec:.2e})\nBest Seed E1-E s43: 4.85% @ 1%, 0.77% @ 0.1%",
        transform=ax.transAxes, ha="right", va="top", fontsize=7.5,
        bbox=dict(boxstyle="round,pad=0.32", fc="#eef6ee", ec="#2ca02c", alpha=0.94),
    )

    # (b) Unseen r==11 Saturated-Bar Energy Recovery (230,237 bars across 10,000 events)
    ax = axes[0, 1]
    pb = rs["E1-E"].get("per_bar_desat_r11", {})
    pc = pb.get("per_class", {})
    cls_keys = ["nue_CC", "numu_CC", "nutau_CC", "NC", "ALL"]
    cls_lbl = ["nue CC\n(82.9k)", "numu CC\n(45.0k)", "nutau CC\n(57.7k)", "NC\n(44.7k)", "All Sat Bars\n(230.2k)"]
    tob_rmse = [float(pc[c]["tobit_floor"]["rmse_mev"]) for c in cls_keys[:-1]] + [float(pb["tobit_floor"]["rmse_mev"])]
    des_rmse = [float(pc[c]["dampe_desat"]["rmse_mev"]) for c in cls_keys[:-1]] + [float(pb["dampe_desat"]["rmse_mev"])]
    drops = [float(pc[c]["rmse_drop_pct"]) for c in cls_keys[:-1]] + [float(pb["rmse_drop_pct"])]

    xc = np.arange(len(cls_keys))
    wc = 0.36
    bt = ax.bar(xc - wc / 2, tob_rmse, wc, color="#d62728", alpha=0.82, label="Analytical Tobit Lower Bound RMSE (MeV)")
    bd = ax.bar(xc + wc / 2, des_rmse, wc, color="#1f77b4", alpha=0.92, label="E1-E DAMPE Flank Desaturator RMSE (MeV)")
    for i, (b_a, b_b, dr) in enumerate(zip(bt, bd, drops)):
        ax.annotate(f"{b_a.get_height():.0f}", (b_a.get_x() + b_a.get_width() / 2, b_a.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.6)
        ax.annotate(f"{b_b.get_height():.0f}\n(-{dr:.1f}%)", (b_b.get_x() + b_b.get_width() / 2, b_b.get_height()), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.4, color="#0b3d91", fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels(cls_lbl, fontsize=8.3)
    ax.set_ylabel("Per-Bar Energy RMSE on Saturated Bars (MeV)")
    ax.set_ylim(0, max(tob_rmse) * 1.24)
    ax.set_title("(b) Unseen Dev-Val (r==11) Saturated-Bar Desaturation RMSE")
    ax.legend(loc="upper right", fontsize=8.0)

    # (c) Event-Level Visible Energy & Bayes-Shrunk vs Lever-Arm p_T Resolution (E1-A..E)
    ax = axes[1, 0]
    ax2 = ax.twinx()
    evis_m, evis_s = zip(*[_ms(rs[r], "med_abs_err_evis_gev") for r in rungs_order])
    pt_m, pt_s = zip(*[_ms(rs[r], "med_abs_err_pt_gev") for r in rungs_order])
    pt_phys_m, _ = zip(*[_ms(rs[r], "med_abs_err_pt_phys_gev") for r in rungs_order])
    rel_m, _ = zip(*[_ms(rs[r], "med_rel_err_evis") for r in rungs_order])

    l1 = ax.errorbar(x, evis_m, yerr=evis_s, fmt="o-", color="#1f77b4", lw=2.3, ms=6.2, capsize=3, label="Median |err(E_vis)| (GeV, genuine recovery)")
    l2 = ax2.errorbar(x, pt_m, yerr=pt_s, fmt="s--", color="#d62728", lw=2.1, ms=5.8, capsize=3, label="Head |err(p_T)| (GeV; E1-E Bayes-shrunk)")
    l3 = ax2.plot(x, pt_phys_m, "^:", color="#8c564b", lw=1.6, ms=5.5, label="Raw Lever-Arm |err(p_T)| (GeV)")
    ev_offs = [(8, -28), (0, 9), (0, 9), (28, 6), (4, 10)]
    pt_offs = [(6, 10), (0, -16), (0, -16), (0, 10), (-14, 10)]
    for i, (xi, ev, rv, pt) in enumerate(zip(x, evis_m, rel_m, pt_m)):
        ha_ev = "left" if i == 0 else ("center" if i < 4 else "center")
        ha_pt = "left" if i == 0 else ("right" if i == 4 else "center")
        ax.annotate(
            f"{ev:.1f} GeV\n({rv*100:.1f}%)",
            (xi, ev),
            xytext=ev_offs[i],
            textcoords="offset points",
            ha=ha_ev,
            fontsize=7.3,
            color="#1f77b4",
            fontweight="bold" if i >= 3 else "normal",
        )
        ax2.annotate(
            f"{pt:.2f} GeV",
            (xi, pt),
            xytext=pt_offs[i],
            textcoords="offset points",
            ha=ha_pt,
            fontsize=7.3,
            color="#b22222",
            fontweight="bold",
        )
    ax2.annotate(
        f"Raw: {pt_phys_m[-1]:.2f} GeV",
        (x[-1], pt_phys_m[-1]),
        xytext=(-6, 7),
        textcoords="offset points",
        ha="right",
        fontsize=7.3,
        color="#6b3e26",
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=8.3)
    ax.set_xlim(-0.48, 4.48)
    ax.set_ylabel("Median |err(E_vis)| (GeV)", color="#1f77b4")
    ax2.set_ylabel("Median |err(p_T)| (GeV)", color="#d62728")
    ax.set_ylim(45.0, max(evis_m) * 1.28)
    ax2.set_ylim(-2.5, max(pt_phys_m) * 1.24)
    ax.set_title("(c) Event-Level E_vis Recovery & p_T Head vs Raw Lever-Arm")
    ax2.spines["top"].set_visible(False)
    lines = [l1, l2, l3[0]]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.4)
    ax.text(
        0.02, 0.25,
        f"Note: Dev-Val med(true p_T)=0.43 GeV;\nE1-E {pt_m[-1]:.2f} GeV is Bayes-shrunk (raw={pt_phys_m[-1]:.2f} GeV).",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f4f6f9", ec="#7f8c8d", alpha=0.92),
    )

    # (d) Bulk BA4 & Dev-Val MC-Yield Asimov Z0_sys + f_desat Verdict Box
    ax = axes[1, 1]
    ax2 = ax.twinx()
    ba4_m, ba4_s = zip(*[_ms(rs[r], "ba4_pct") for r in rungs_order])
    z0_m, z0_s = zip(*[_ms(rs[r], "z0_sys_4regime_plus_cr") for r in rungs_order])

    b_z = ax.bar(x, z0_m, 0.46, yerr=z0_s, capsize=3, color="#9467bd", alpha=0.72, label="Dev-Val MC-Yield Z0_sys (4-Ch+CR, sigma)")
    for bar, zm in zip(b_z, z0_m):
        ax.annotate(
            f"{zm:.1f}",
            (bar.get_x() + bar.get_width() / 2, zm * 0.42),
            xytext=(0, 0),
            textcoords="offset points",
            ha="center",
            va="center",
            fontsize=8.0,
            color="white",
            fontweight="bold",
        )
    l_ba = ax2.errorbar(x, ba4_m, yerr=ba4_s, fmt="o-", color="#1f77b4", lw=2.3, ms=6.2, capsize=3, label="Full-Target BA4 (%)")
    for i, (xi, bm, bs) in enumerate(zip(x, ba4_m, ba4_s)):
        ax2.annotate(f"{bm:.1f}%", (xi, bm + bs), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=7.7, color="#0b3d91", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_lbl, fontsize=8.3)
    ax.set_ylabel("Dev-Val MC-Yield Asimov Z0_sys (sigma; not 2t)", color="#5b2c6f")
    ax2.set_ylabel("4-Class Balanced Accuracy BA4 (%)", color="#1f77b4")
    ax.set_ylim(0, max(z0_m) * 2.05)
    ax2.set_ylim(43.5, 61.5)
    ax.set_title("(d) Bulk BA4, Dev-Val MC-Yield Z0_sys & Pre-Registered f_desat Verdict")
    ax2.spines["top"].set_visible(False)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper left", fontsize=7.2)

    vbox = (
        "Standalone E1-D Gate: KILL standalone (p_T -5.0%, T@1% +0.10 pp, p=0.93)\n"
        "Combined E1-E (f_desat+e/h+Sigma+NOMAD): KEEP FOR PHASE 2\n"
        "  Sat-bar RMSE -69.5% | E_vis 189.8->86.5 GeV (-54.4%) | BA4 +5.19 pp | 9/9 Pulls"
    )
    ax.text(
        0.98, 0.83, vbox, transform=ax.transAxes, ha="right", va="top", fontsize=6.7,
        bbox=dict(boxstyle="round,pad=0.28", fc="#fff8e8", ec="#d68910", alpha=0.95),
    )

    fig.suptitle("Pinpoint-Gen5 Stage 332 Phase 1: E1 3D Calorimeter Desaturation & Neutrino Kinematics Ladder", fontweight="bold")
    return _save_fig(fig, "fig1_stage332_e1_desat_and_kinematics_ladder.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 2: E1-F/G/H Non-Deployable Correlated Resolution Sweep (NOMAD vs Scalar)
# ---------------------------------------------------------------------------


def make_fig2(e1: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    fg = e1["diagnostic_probes_fgh"]
    sig_keys = ["sigma_0.5_GeV", "sigma_1.5_GeV", "sigma_3_GeV", "sigma_3.5_GeV", "sigma_5_GeV", "sigma_10_GeV"]
    sigmas = np.array([0.5, 1.5, 3.0, 3.5, 5.0, 10.0], dtype=np.float64)

    det = fg["detector_only_anchor"].get("scorecard_dev_val", fg["detector_only_anchor"])
    e1h = fg["E1-H"].get("scorecard_dev_val", fg["E1-H"])

    def _extract_series(branch: str):
        t1, t01, ba4, charm, z0 = [], [], [], [], []
        for sk in sig_keys:
            raw = fg[branch][sk]
            sc = raw.get("scorecard_dev_val", raw)
            t1.append(float(sc["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"]))
            t01.append(float(sc["group2_extreme_tail"]["operating_points"]["0.001"]["tpr_pct"]))
            ba4.append(float(sc["group1_bulk_calibration"]["ba4_pct"]))
            charm.append(float(sc["group4_three_way_charm_auroc"]["Tau_vs_W184_Charm_AUROC"]["auroc"]))
            z0.append(float(sc["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"]))
        return np.array(t1), np.array(t01), np.array(ba4), np.array(charm), np.array(z0)

    f_t1, f_t01, f_ba4, f_ch, f_z0 = _extract_series("E1-F")
    g_t1, g_t01, g_ba4, g_ch, g_z0 = _extract_series("E1-G")

    det_t1 = float(det["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"])
    det_t01 = float(det["group2_extreme_tail"]["operating_points"]["0.001"]["tpr_pct"])
    det_ba4 = float(det["group1_bulk_calibration"]["ba4_pct"])
    det_ch = float(det["group4_three_way_charm_auroc"]["Tau_vs_W184_Charm_AUROC"]["auroc"])
    det_z0 = float(det["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"])

    h_t1 = float(e1h["group2_extreme_tail"]["operating_points"]["0.01"]["tpr_pct"])
    h_t01 = float(e1h["group2_extreme_tail"]["operating_points"]["0.001"]["tpr_pct"])
    h_ba4 = float(e1h["group1_bulk_calibration"]["ba4_pct"])
    h_ch = float(e1h["group4_three_way_charm_auroc"]["Tau_vs_W184_Charm_AUROC"]["auroc"])
    h_z0 = float(e1h["group7_matched_sys_nsbi"]["z0_sys_4regime_plus_cr"])

    s35 = fg.get("summary_at_sigma_3p5_GeV", {})
    p_mc = s35.get("paired_test_E1-G_vs_E1-F_3p5GeV", {}).get("paired_mcnemar_tpr", {}).get("fpr_0.01", {}).get("p_value_exact", float("nan"))
    p_dl = s35.get("paired_test_E1-G_vs_E1-F_3p5GeV", {}).get("paired_delong_tau_vs_w184_charm", {}).get("p_value", float("nan"))

    fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.6), constrained_layout=True)

    # (a) Tau @ 1% FPR vs sigma_pT
    ax = axes[0, 0]
    ax.plot(sigmas, g_t1, "o-", color="#1f77b4", lw=2.4, ms=6.5, label="E1-G: + Covariance-Whitened NOMAD Angles")
    ax.plot(sigmas, f_t1, "s--", color="#d62728", lw=2.2, ms=6.0, label="E1-F: Scalar |p_T| + p_z Only")
    ax.fill_between(sigmas, f_t1, g_t1, color="#1f77b4", alpha=0.12, label="NOMAD Angular Advantage (E1-G - E1-F)")
    ax.axhline(det_t1, color="#7f7f7f", ls=":", lw=1.4, label=f"Detector-Only Anchor ({det_t1:.2f}%)")
    ax.axvline(3.5, color="#2ca02c", ls="--", lw=1.2, alpha=0.8)
    t1_gain_mult = (g_t1[3] - det_t1) / max(f_t1[3] - det_t1, 1e-6)
    ax.annotate(
        f"+{g_t1[3] - f_t1[3]:.2f} pp @ 3.5 GeV ({t1_gain_mult:.2f}x gain)\n({f_t1[3]:.2f}% -> {g_t1[3]:.2f}%)\nMcNemar p={p_mc:.1e}",
        xy=(3.5, g_t1[3]), xytext=(4.8, g_t1[3] + 5.2),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=7.9, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6ee", ec="#2ca02c", alpha=0.95),
    )
    ax.text(0.98, 0.96, f"Non-Deployable E1-H Oracle (sigma=0):\nFull Tau@1% = {h_t1:.2f}% | F30 = 82.16%", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f9", ec="#4c72b0", alpha=0.92))
    ax.set_xlabel(r"Injected Correlated $\sigma_{p_T}$ Resolution (GeV) [+12% Neutral-Hadron Tail]")
    ax.set_ylabel("Full-Target Tau @ 1% FPR (%)")
    ax.set_ylim(0, max(g_t1) * 1.24)
    ax.set_title("(a) Rare-Tau @ 1% FPR: NOMAD Angles vs Scalar |p_T|")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.80), fontsize=7.6)

    # (b) Tau @ 0.1% FPR vs sigma_pT
    ax = axes[0, 1]
    ax.plot(sigmas, g_t01, "o-", color="#1f77b4", lw=2.4, ms=6.5, label="E1-G: + Whitened NOMAD Angles")
    ax.plot(sigmas, f_t01, "s--", color="#d62728", lw=2.2, ms=6.0, label="E1-F: Scalar |p_T| + p_z Only")
    ax.fill_between(sigmas, f_t01, g_t01, color="#1f77b4", alpha=0.12)
    ax.axhline(det_t01, color="#7f7f7f", ls=":", lw=1.4, label=f"Detector-Only Anchor ({det_t01:.2f}%)")
    ax.axvline(3.5, color="#2ca02c", ls="--", lw=1.2, alpha=0.8)
    ax.annotate(
        f"3.1x @ 3.5 GeV\n({f_t01[3]:.2f}% -> {g_t01[3]:.2f}%)",
        xy=(3.5, g_t01[3]), xytext=(4.8, 2.55),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=8.2, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6ee", ec="#2ca02c", alpha=0.95),
    )
    ax.text(0.98, 0.96, f"E1-H Oracle (sigma=0): Tau@0.1% = {h_t01:.2f}%", transform=ax.transAxes, ha="right", va="top", fontsize=7.8, bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f9", ec="#4c72b0", alpha=0.92))
    ax.set_xlabel(r"Injected Correlated $\sigma_{p_T}$ Resolution (GeV)")
    ax.set_ylabel("Full-Target Tau @ 0.1% FPR (%)")
    ax.set_ylim(0, max(g_t01) * 1.25)
    ax.set_title("(b) Extreme-Tail Tau @ 0.1% FPR Under Correlated Noise")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=8.0)

    # (c) Bulk BA4 & Tau_vs_W184_Charm AUROC vs sigma_pT
    ax = axes[1, 0]
    ax2 = ax.twinx()
    l1 = ax.plot(sigmas, g_ba4, "o-", color="#1f77b4", lw=2.2, ms=6, label="E1-G BA4 (%)")
    l2 = ax.plot(sigmas, f_ba4, "s--", color="#ff7f0e", lw=2.0, ms=5.5, label="E1-F BA4 (%)")
    l3 = ax2.plot(sigmas, g_ch, "^-", color="#2ca02c", lw=2.2, ms=6, label="E1-G Tau vs W184 Charm AUROC")
    l4 = ax2.plot(sigmas, f_ch, "v--", color="#d62728", lw=2.0, ms=5.5, label="E1-F Tau vs W184 Charm AUROC")
    ax.axvline(3.5, color="#2ca02c", ls="--", lw=1.1, alpha=0.7)
    ax.set_xlabel(r"Injected Correlated $\sigma_{p_T}$ Resolution (GeV)")
    ax.set_ylabel("4-Class Balanced Accuracy BA4 (%)", color="#1f77b4")
    ax2.set_ylabel("Tau vs W184 Charm AUROC", color="#2ca02c")
    ax.set_ylim(45.0, max(g_ba4) * 1.12)
    ax2.set_ylim(0.58, 0.90)
    ax.set_title("(c) Bulk BA4 & W184 Charm Rejection (E1-G vs E1-F)")
    ax2.spines["top"].set_visible(False)
    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper right", fontsize=7.6)
    ax.text(
        0.03, 0.05,
        f"@ 3.5 GeV: BA4 +{g_ba4[3]-f_ba4[3]:.2f} pp | Charm +{g_ch[3]-f_ch[3]:.4f} (DeLong p={p_dl:.1e})\nE1-H Oracle: BA4={h_ba4:.2f}%, Charm={h_ch:.4f}",
        transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f9", ec="#4c72b0", alpha=0.92),
    )

    # (d) Matched-Systematics ATLAS NSBI Z0_sys vs sigma_pT
    ax = axes[1, 1]
    ax.plot(sigmas, g_z0, "o-", color="#1f77b4", lw=2.4, ms=6.5, label="E1-G: + Whitened NOMAD Angles")
    ax.plot(sigmas, f_z0, "s--", color="#d62728", lw=2.2, ms=6.0, label="E1-F: Scalar |p_T| + p_z Only")
    ax.fill_between(sigmas, f_z0, g_z0, color="#1f77b4", alpha=0.12)
    ax.axhline(det_z0, color="#7f7f7f", ls=":", lw=1.4, label=f"Detector-Only Anchor ({det_z0:.2f} sigma)")
    ax.axvline(3.5, color="#2ca02c", ls="--", lw=1.2, alpha=0.8)
    z0_gain_mult = (g_z0[3] - det_z0) / max(f_z0[3] - det_z0, 1e-6)
    ax.annotate(
        f"+{g_z0[3] - f_z0[3]:.2f} sigma @ 3.5 GeV\n({f_z0[3]:.1f} -> {g_z0[3]:.1f} sigma)\n{z0_gain_mult:.2f}x Z0_sys gain over DetOnly",
        xy=(3.5, g_z0[3]), xytext=(4.8, g_z0[3] + 15.0),
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.3),
        fontsize=8.0, fontweight="bold", color="#1b5e20",
        bbox=dict(boxstyle="round,pad=0.3", fc="#eef6ee", ec="#2ca02c", alpha=0.95),
    )
    ax.text(0.98, 0.96, f"E1-H Oracle (sigma=0): MC-Yield Z0_sys = {h_z0:.1f} sigma", transform=ax.transAxes, ha="right", va="top", fontsize=7.6, bbox=dict(boxstyle="round,pad=0.3", fc="#f4f6f9", ec="#4c72b0", alpha=0.92))
    ax.set_xlabel(r"Injected Correlated $\sigma_{p_T}$ Resolution (GeV)")
    ax.set_ylabel("Dev-Val MC-Yield Asimov Z0_sys (4-Ch+CR, sigma; not 2t)")
    ax.set_ylim(0, max(g_z0) * 1.18)
    ax.set_title("(d) Dev-Val MC-Yield Profiled NSBI Z0_sys Under Correlated Noise")
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.86), fontsize=8.0)

    fig.suptitle("Pinpoint-Gen5 Stage 332 Phase 1: Non-Deployable Correlated Resolution Sweep (E1-F Scalar vs E1-G NOMAD vs E1-H Oracle)", fontweight="bold")
    return _save_fig(fig, "fig2_stage332_e1_noisy_resolution_nomad_vs_scalar.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 3: E2-A..I Silicon Tracking, Purity, MaskFormer Gate & LCAG/Topographs
# ---------------------------------------------------------------------------


def make_fig3(e2: dict[str, Any], fig_dir: Path, brain_dir: Path | None) -> Path:
    rungs_dep = [r for r in ["E2-A", "E2-B", "E2-C", "E2-D", "E2-E", "E2-F", "E2-G", "E2-H"] if r in e2.get("rungs", {})]
    lbl_map = {
        "E2-A": "E2-A\nGreedy\n3-Hit",
        "E2-B": "E2-B\n+2xMIP\ndE/dx",
        "E2-C": "E2-C\n+FISTA\nPeel",
        "E2-D": "E2-D\n+GN2\nSoftTrk",
        "E2-E": "E2-E\n+Kalman\nMCS",
        "E2-F": "E2-F\nMask-\nFormer",
        "E2-G": "E2-G\n+LCAG\nMatrix",
        "E2-H": "E2-H\n+Topo-\ngraphs",
    }
    rs = e2["rungs"]
    e2i = rs.get("E2-I", {}).get("headline_mean", {})
    x = np.arange(len(rungs_dep))
    x_lbl = [lbl_map[r] for r in rungs_dep]

    def _get_hl(r: str, k: str, default: float = float("nan")) -> tuple[float, float]:
        m = rs[r].get("headline_mean", {}).get(k, default)
        s = rs[r].get("headline_std", {}).get(k, 0.0)
        return (float(m) if m is not None else default), (float(s) if s is not None else 0.0)

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), constrained_layout=True)

    # (a) Front30_obs Tau@1% & Tau@0.1% FPR across E2-A..H + MaskFormer Kill Gate
    ax = axes[0, 0]
    f1_m, f1_s = zip(*[_get_hl(r, "Front30_obs_Tau_at_1pct_FPR_pct") for r in rungs_dep])
    f01_m, f01_s = zip(*[_get_hl(r, "Front30_obs_Tau_at_0p1pct_FPR_pct") for r in rungs_dep])
    full1_m, _ = zip(*[_get_hl(r, "Full_Target_Tau_at_1pct_FPR_pct") for r in rungs_dep])

    w = 0.28
    b1 = ax.bar(x - w, f1_m, w, yerr=f1_s, capsize=2.5, color="#1f77b4", alpha=0.92, label="Front30_obs Tau @ 1% FPR (%)")
    b2 = ax.bar(x, full1_m, w, color="#9467bd", alpha=0.80, label="Full-Target Tau @ 1% FPR (%)")
    b3 = ax.bar(x + w, f01_m, w, yerr=f01_s, capsize=2.5, color="#2ca02c", alpha=0.90, label="Front30_obs Tau @ 0.1% FPR (%)")
    for bar, err in zip(b1, f1_s):
        h = bar.get_height()
        if np.isfinite(h):
            ax.annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + err), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    gate_line_y = float("nan")
    if "E2-E" in rungs_dep:
        e_idx = rungs_dep.index("E2-E")
        gate_line_y = f1_m[e_idx] + 2.0
        ax.axhline(gate_line_y, color="#d62728", ls="--", lw=1.2, label=f"MaskFormer Keep Gate (E2-E + 2.0 pp = {gate_line_y:.2f}%)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=7.8)
    ax.set_ylabel("Rare-Tau Signal Efficiency (%)")
    cand_y = [v + s for v, s in zip(f1_m, f1_s) if np.isfinite(v)] + [v for v in full1_m if np.isfinite(v)]
    if np.isfinite(gate_line_y):
        cand_y.append(gate_line_y)
    ymax = max(cand_y + [3.0])
    ax.set_ylim(0, ymax * 1.55)
    ax.set_title("(a) E2-A..H Front30_obs & Full-Target Rare-Tau Tail Ladder")
    ax.legend(loc="upper left", fontsize=7.4)

    mf = e2.get("maskformer_hard_kill_gate", {})
    e2i_t1 = float(e2i.get("Front30_obs_Tau_at_1pct_FPR_pct", float("nan")))
    e2i_t01 = float(e2i.get("Front30_obs_Tau_at_0p1pct_FPR_pct", float("nan")))
    mf_txt = (
        f"MaskFormer (E2-F vs E2-E): {mf.get('verdict', 'N/A')}\n"
        f"  Delta F30 Tau@1% = {mf.get('delta_Front30_Tau_at_1pct_pp', float('nan')):+.2f} pp (gate >= +2.00 pp)\n"
        f"Non-Deployable E2-I Oracle (Front30_obs N=8,540):\n"
        f"  Tau@1% = {e2i_t1:.2f}% | Tau@0.1% = {e2i_t01:.2f}%"
    )
    ax.text(
        0.98, 0.96, mf_txt, transform=ax.transAxes, ha="right", va="top", fontsize=7.2,
        bbox=dict(boxstyle="round,pad=0.30", fc="#fff8e8", ec="#d68910", alpha=0.95),
    )

    # (b) Front30_obs Silicon Track Purity & Conversion Rejection
    ax = axes[0, 1]
    tp_strict = [float(rs[r].get("tracking_purity_front30_mean", {}).get("gated_purity_strict_pct", float("nan"))) for r in rungs_dep]
    tp_seg = [float(rs[r].get("tracking_purity_front30_mean", {}).get("gated_purity_seg_pct", float("nan"))) for r in rungs_dep]
    tp_conv = [float(rs[r].get("tracking_purity_front30_mean", {}).get("conv_rejection_pct", float("nan"))) for r in rungs_dep]

    ax.plot(x, tp_seg, "o-", color="#1f77b4", lw=2.2, ms=6, label="Gated Track Segment Purity (%)")
    ax.plot(x, tp_strict, "s--", color="#2ca02c", lw=2.0, ms=5.5, label="Gated Strict All-Hit Purity (%)")
    if any(np.isfinite(v) for v in tp_conv):
        ax.plot(x, tp_conv, "^:", color="#ff7f0e", lw=2.0, ms=6, label="2x MIP Conversion Rejection (%)")
    for xi, ps, pst in zip(x, tp_seg, tp_strict):
        if np.isfinite(ps):
            ax.annotate(f"{ps:.1f}%", (xi, ps), xytext=(0, 5), textcoords="offset points", ha="center", fontsize=7.2, color="#1f77b4")
        if np.isfinite(pst) and (pst >= 50.0 or pst <= 5.0):
            off_y = -12 if pst >= 50.0 else 6
            ax.annotate(f"{pst:.1f}%", (xi, pst), xytext=(0, off_y), textcoords="offset points", ha="center", fontsize=7.1, color="#1b5e20", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=7.8)
    ax.set_ylabel("Dev-Val Front30_obs Silicon Tracking Metric (%)")
    ax.set_ylim(-4.0, 122.0)
    ax.set_title("(b) Front30_obs Ghost-Free Track Purity & Conversion Rejection")
    ax.legend(loc="upper center", ncol=2, fontsize=7.5, framealpha=0.95)

    # (c) Disambiguated Front30_obs Tau_vs_W184_Charm AUROC vs Charm_Head AUROC
    ax = axes[1, 0]
    ch_tau_m, ch_tau_s = zip(*[_get_hl(r, "Front30_obs_Tau_vs_W184_Charm_AUROC") for r in rungs_dep])
    ch_hd_m, ch_hd_s = zip(*[_get_hl(r, "Front30_obs_Charm_Head_AUROC") for r in rungs_dep])

    ax.errorbar(x, ch_tau_m, yerr=ch_tau_s, fmt="o-", color="#1f77b4", lw=2.3, ms=6.2, capsize=3, label="True Tau_vs_W184_Charm AUROC (639 tau vs 581 charm)")
    ax.errorbar(x, ch_hd_m, yerr=ch_hd_s, fmt="s--", color="#ff7f0e", lw=2.0, ms=5.8, capsize=3, label="Auxiliary Charm_Head AUROC (charm_logit)")
    e2i_ch = float(e2i.get("Front30_obs_Tau_vs_W184_Charm_AUROC", float("nan")))
    if np.isfinite(e2i_ch):
        ax.axhline(e2i_ch, color="#2ca02c", ls=":", lw=1.4, label=f"E2-I Truth-Track+LCAG Oracle ({e2i_ch:.3f})")
    ax.axhline(0.87, color="#d62728", ls="--", lw=1.1, alpha=0.8, label="Phase 1 Target (0.870)")
    for xi, cm, cs in zip(x, ch_tau_m, ch_tau_s):
        if np.isfinite(cm):
            ax.annotate(f"{cm:.3f}", (xi, cm + cs), xytext=(0, 4), textcoords="offset points", ha="center", fontsize=7.3, color="#1f77b4", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=7.8)
    ax.set_ylabel("Front30_obs AUROC (Dev-Val r==11)")
    finite_ch = [v for v in list(ch_tau_m) + list(ch_hd_m) if np.isfinite(v)]
    ch_lo = min(0.50, (min(finite_ch) - 0.04) if finite_ch else 0.50)
    ax.set_ylim(max(0.40, ch_lo), 1.02)
    ax.set_title("(c) Disambiguated W184 Charm Separation on Front30_obs")
    ax.legend(loc="lower right", fontsize=7.6)

    # (d) Front30_obs PV XY Median Resolution (mm) & Front30_obs BA4 (%)
    ax = axes[1, 1]
    ax2 = ax.twinx()
    pv_m, pv_s = zip(*[_get_hl(r, "Front30_obs_PV_XY_median_mm") for r in rungs_dep])
    ba_m, ba_s = zip(*[_get_hl(r, "Front30_obs_BA4_pct") for r in rungs_dep])

    bpv = ax.bar(x, pv_m, 0.50, yerr=pv_s, capsize=2.5, color="#2ca02c", alpha=0.78, label="Front30_obs PV XY Median Error (mm)")
    ax.axhline(0.50, color="#2ca02c", ls="--", lw=1.2, label="Phase 1 PV Target (<= 0.50 mm)")
    ax.axhline(1.27, color="#9467bd", ls=":", lw=1.2, label="Ref-L1-GN2+DRO (1.27 mm)")
    for bar, pm, ps in zip(bpv, pv_m, pv_s):
        if np.isfinite(pm):
            ax.annotate(f"{pm:.2f}", (bar.get_x() + bar.get_width() / 2, pm + ps), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, color="#1b5e20", fontweight="bold")
    l_ba = ax2.errorbar(x, ba_m, yerr=ba_s, fmt="o-", color="#1f77b4", lw=2.2, ms=6, capsize=3, label="Front30_obs BA4 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(x_lbl, fontsize=7.8)
    ax.set_ylabel("Front30_obs PV Transverse Median Error (mm)", color="#1b5e20")
    ax2.set_ylabel("Front30_obs Balanced Accuracy BA4 (%)", color="#1f77b4")
    ax.set_ylim(0, max([v for v in pv_m if np.isfinite(v)] + [1.4]) * 1.35)
    b_lo = min([v for v in ba_m if np.isfinite(v)] + [45.0]) - 5.0
    b_hi = max([v for v in ba_m if np.isfinite(v)] + [60.0]) + 6.0
    ax2.set_ylim(b_lo, b_hi)
    ax.set_title("(d) Front30_obs Micro-Vertex Resolution & Bulk BA4")
    ax2.spines["top"].set_visible(False)
    h1, lb1 = ax.get_legend_handles_labels()
    h2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, lb1 + lb2, loc="upper right", fontsize=7.4)

    fig.suptitle("Pinpoint-Gen5 Stage 332 Phase 1: E2 3D Silicon Micro-Vertex Tracking, MaskFormer Gate & LCAG/Topographs Ladder", fontweight="bold")
    return _save_fig(fig, "fig3_stage332_e2_tracking_purity_and_lcag_ladder.png", fig_dir, brain_dir)


# ---------------------------------------------------------------------------
# Figure 4: 9/9 Student-t(nu=3) Pull Closure, Dual-Track Pareto & Go/Kill Verdicts
# ---------------------------------------------------------------------------


def make_fig4(
    e1: dict[str, Any] | None,
    e2: dict[str, Any] | None,
    phase1_dir: Path,
    fig_dir: Path,
    brain_dir: Path | None,
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(14.2, 9.8), constrained_layout=True)

    # (a) Stage 332 Empirical-Bayes 9/9 Pull Closure Heatmap (Best E1-E s43 on Dev-Val N=252,667)
    ax = axes[0, 0]
    e1e_s43 = _load_json(phase1_dir / "e1_rung_e1_e_s43.json")
    reg_order = ["Front30_obs", "Interm150_obs", "ScintOnly_obs"]
    pmat = np.full((3, 3), np.nan)
    n_pass, n_tot = 0, 9
    if e1e_s43 is not None:
        pv = e1e_s43.get("scorecard_dev_val", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
        n_pass = int(pv.get("n_pulls_in_band", 0))
        n_tot = int(pv.get("n_pulls_evaluated", 9))
        for i, rn in enumerate(reg_order):
            vals = pv.get("regions", {}).get(rn, {}).get("student_t3_p68_pull_xyz", [np.nan] * 3)
            pmat[i, :] = vals
    dev_mat = np.abs(pmat - 1.0)
    im = ax.imshow(dev_mat, cmap="RdYlGn_r", vmin=0.0, vmax=0.30, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = pmat[i, j]
            ok = np.isfinite(v) and (0.85 <= v <= 1.15)
            tag = "PASS" if ok else "OUT"
            txt_c = "white" if (np.isfinite(v) and abs(v - 1.0) > 0.22) else "black"
            ax.text(j, i, f"{v:.3f}\n[{tag}]" if np.isfinite(v) else "N/A", ha="center", va="center", color=txt_c, fontsize=9.8, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["X Axis", "Y Axis", "Z Axis"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Front30_obs\n(N=8,540)", "Interm150_obs\n(N=213)", "ScintOnly_obs\n(N=191,178)"])
    ax.set_title(f"(a) E1-E (s43) Empirical-Bayes Student-t(nu=3) Pulls ({n_pass}/{n_tot} PASS)")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="|Normalized 68% Pull - 1.0|")

    # (b) Winning E2 Rung 9/9 Pull Closure Heatmap (or Stage 331 -> Stage 332 comparison)
    ax = axes[0, 1]
    pmat2 = np.full((3, 3), np.nan)
    win_lbl = "Winning E2"
    n_pass2, n_tot2 = 0, 9
    if e2 is not None and e2.get("winning_deployable_rung") in e2.get("rungs", {}):
        wr = e2["winning_deployable_rung"]
        per_s = e2["rungs"][wr].get("per_seed", [])
        if per_s:
            best_s = max(per_s, key=lambda r: (int(r.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {}).get("n_pulls_in_band", 0)), float(r.get("headline", {}).get("Front30_obs_Tau_at_1pct_FPR_pct") or 0.0)))
            win_lbl = f"{wr} (s{best_s.get('seed', '?')})"
            pv2 = best_s.get("scorecard", {}).get("group5_physics_reconstruction", {}).get("pv_9x9", {})
            n_pass2 = int(pv2.get("n_pulls_in_band", 0))
            n_tot2 = int(pv2.get("n_pulls_evaluated", 9))
            for i, rn in enumerate(reg_order):
                vals = pv2.get("regions", {}).get(rn, {}).get("student_t3_p68_pull_xyz", [np.nan] * 3)
                pmat2[i, :] = vals
        else:
            win_lbl = wr
    dev_mat2 = np.abs(pmat2 - 1.0)
    im2 = ax.imshow(dev_mat2, cmap="RdYlGn_r", vmin=0.0, vmax=0.30, aspect="auto")
    for i in range(3):
        for j in range(3):
            v = pmat2[i, j]
            ok = np.isfinite(v) and (0.85 <= v <= 1.15)
            tag = "PASS" if ok else "OUT"
            txt_c = "white" if (np.isfinite(v) and abs(v - 1.0) > 0.22) else "black"
            ax.text(j, i, f"{v:.3f}\n[{tag}]" if np.isfinite(v) else "Pending E2", ha="center", va="center", color=txt_c, fontsize=9.8, fontweight="bold")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["X Axis", "Y Axis", "Z Axis"])
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["Front30_obs\n(N=8,540)", "Interm150_obs\n(N=213)", "ScintOnly_obs\n(N=191,178)"])
    ax.set_title(f"(b) {win_lbl} Empirical-Bayes Student-t(nu=3) Pulls ({n_pass2}/{n_tot2} PASS)")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="|Normalized 68% Pull - 1.0|")

    # (c) Dual-Track Pareto Frontier: Full-Target vs Front30_obs Tau@1% FPR
    ax = axes[1, 0]
    ax.scatter([3.02], [2.82], s=110, marker="X", color="#7f7f7f", zorder=5, label="Phase 0 1D Surrogate (Dev-Val)")
    ax.annotate("P0 Surrogate", (3.02, 2.82), xytext=(6, -10), textcoords="offset points", fontsize=7.6, color="#555555")

    if e1 is not None:
        rs1 = e1["deployable_rungs_summary"]
        e1_x = [_ms(rs1[r], "tau_at_1pct_fpr_pct")[0] for r in ["E1-A", "E1-B", "E1-C", "E1-D", "E1-E"]]
        e1_y = [_ms(rs1[r], "front30_tau_at_1pct_pct")[0] for r in ["E1-A", "E1-B", "E1-C", "E1-D", "E1-E"]]
        e1_ba = [_ms(rs1[r], "ba4_pct")[0] for r in ["E1-A", "E1-B", "E1-C", "E1-D", "E1-E"]]
        ax.plot(e1_x, e1_y, "o-", color="#1f77b4", lw=1.8, ms=7.5, label="E1-A..E (Calorimeter & Kinematics)")
        e1_offs = {
            "E1-A": (-6, 8),
            "E1-B": (8, -4),
            "E1-C": (8, 6),
            "E1-D": (8, -2),
            "E1-E": (6, -13),
        }
        for r, xv, yv, bv in zip(["E1-A", "E1-B", "E1-C", "E1-D", "E1-E"], e1_x, e1_y, e1_ba):
            ha_r = "right" if r == "E1-A" else "left"
            ax.annotate(
                f"{r} ({bv:.1f}%)",
                (xv, yv),
                xytext=e1_offs[r],
                textcoords="offset points",
                ha=ha_r,
                fontsize=7.4,
                color="#0b3d91",
                fontweight=("bold" if r == "E1-E" else "normal"),
            )

    if e2 is not None:
        rs2 = e2["rungs"]
        e2_keys = [r for r in ["E2-A", "E2-B", "E2-C", "E2-D", "E2-E", "E2-F", "E2-G", "E2-H"] if r in rs2]
        e2_x = [float(rs2[r]["headline_mean"].get("Full_Target_Tau_at_1pct_FPR_pct") or np.nan) for r in e2_keys]
        e2_y = [float(rs2[r]["headline_mean"].get("Front30_obs_Tau_at_1pct_FPR_pct") or np.nan) for r in e2_keys]
        ax.plot(e2_x, e2_y, "s--", color="#2ca02c", lw=1.8, ms=7.0, label="E2-A..H (Silicon Tracking & LCAG)")
        e2_offs = {
            "E2-A": (-8, 5),
            "E2-B": (7, 5),
            "E2-C": (-8, -11),
            "E2-D": (-8, -10),
            "E2-E": (8, -10),
            "E2-F": (-8, -10),
            "E2-G": (8, 1),
            "E2-H": (7, 5),
        }
        for r, xv, yv in zip(e2_keys, e2_x, e2_y):
            if np.isfinite(xv) and np.isfinite(yv):
                dx_o, dy_o = e2_offs.get(r, (6, 4))
                ha_e = "right" if dx_o < 0 else "left"
                ax.annotate(
                    r,
                    (xv, yv),
                    xytext=(dx_o, dy_o),
                    textcoords="offset points",
                    ha=ha_e,
                    fontsize=7.3,
                    color="#1b5e20",
                    fontweight=("bold" if r == e2.get("winning_deployable_rung") else "normal"),
                )

    ax.margins(x=0.14, y=0.14)
    ax.set_xlabel("Full-Target Tau @ 1% FPR on Dev-Val (%)")
    ax.set_ylabel("Front30_obs Tau @ 1% FPR on Dev-Val (%)")
    ax.set_title("(c) Dual-Track Phase 1 Pareto Progression (Full-Target vs Front30_obs)")
    ax.legend(loc="lower right", fontsize=7.8)

    # (d) Formal Phase 1 Pre-Registered Hard Go/Kill Decision Card
    ax = axes[1, 1]
    ax.axis("off")
    ax.set_title("(d) Phase 1 Pre-Registered Hard Gates & Phase 2 Carry-Forward", pad=8)

    lines = [
        "1. DAMPE Flank Desaturator (E1-D vs E1-C):",
        "   - Pre-reg standalone gate (|err(p_T)| -10% OR Tau@1% +0.3 pp): KILL standalone",
        "     (raw lever-arm |err(p_T)| -5.0%, Tau@1% +0.10 pp, McNemar p=0.928)",
        "   - Combined E1-E (f_desat + e/h + Sigma_pT + NOMAD): KEEP FOR PHASE 2",
        "     (Sat-bar RMSE -69.5%, E_vis 189.8->86.5 GeV [-54.4%],",
        "      Bayes-shrunk p_T=0.90 vs raw 30.79 GeV; Tau@1% 4.26% [s43: 4.85%],",
        "      BA4 53.52%, NLL 1.0418, Dev-Val MC-yield Z0_sys +36.5%, p=1.14e-7)",
        "",
        "2. Correlated Kinematic Resolution Sweep (E1-G vs E1-F @ 3.5 GeV):",
        "   - Whitened NOMAD angles add +4.73 pp Tau@1% (p=2.30e-116),",
        "     3.1x Tau@0.1%, +13.83 pp BA4, +20.05 Dev-Val MC-yield Z0_sys (not 2t).",
        "",
    ]
    if e2 is not None and e2.get("maskformer_hard_kill_gate", {}).get("evaluated"):
        mf = e2["maskformer_hard_kill_gate"]
        win = e2.get("winning_deployable_rung", "N/A")
        wh = e2["rungs"].get(win, {}).get("headline_mean", {})
        p_mf = mf.get("paired_mcnemar_p_value_s42")
        if p_mf is None:
            p_mf = (
                e2.get("paired_tests", {})
                .get("E2-F_vs_E2-E", {})
                .get("front30_obs_paired", {})
                .get("paired_mcnemar_s_np", {})
                .get("fpr_0.01", {})
                .get("p_value_exact")
            )
        p_str = f"p={p_mf:.3g}" if isinstance(p_mf, (int, float)) and np.isfinite(p_mf) else "p=N/A"
        lines += [
            f"3. MaskFormer Hard Kill Gate (E2-F vs E2-E, gate >= +2.0 pp F30 Tau@1%):",
            f"   - VERDICT: {mf.get('verdict')} (E2-E={mf.get('E2_E_Front30_Tau_at_1pct_pct', float('nan')):.2f}%, "
            f"E2-F={mf.get('E2_F_Front30_Tau_at_1pct_pct', float('nan')):.2f}%, "
            f"Delta={mf.get('delta_Front30_Tau_at_1pct_pp', float('nan')):+.2f} pp, {p_str})",
            f"   - Winning E2 Rung: {win} (F30 Tau@1%={wh.get('Front30_obs_Tau_at_1pct_FPR_pct', float('nan')):.2f}%, "
            f"Charm={wh.get('Front30_obs_Tau_vs_W184_Charm_AUROC', float('nan')):.3f}, "
            f"PV XY={wh.get('Front30_obs_PV_XY_median_mm', float('nan')):.3f} mm)",
            "",
        ]
    else:
        lines += [
            "3. MaskFormer Hard Kill Gate (E2-F vs E2-E): Pending E2 aggregation",
            "",
        ]
    e2_pull_txt = f"E2 {win_lbl}: {n_pass2}/{n_tot2}" if (e2 is not None and e2.get("winning_deployable_rung")) else "E2: pending"
    lines += [
        "4. Phase 0/1 Integrity & Uncertainty Closure (Dev-Val r==11, N=252,667):",
        f"   - Empirical-Bayes Student-t(nu=3) Pulls: E1-E {n_pass}/{n_tot} | {e2_pull_txt}",
        "     (Fixed Stage 331 sparse Interm150_obs Y=1.446 -> 0.901 PASS on E1-E)",
        "   - Gate-A Truth Invariance: max_diff = 0.0 | Single-Event i.i.d. <= 1e-6",
        "   - SealAuditGuard: seal_violations = 0 (Dev-Holdout r==15 & Cal/Cut/Confirm untouched)",
    ]

    ax.text(
        0.02, 0.96, "\n".join(lines), transform=ax.transAxes, ha="left", va="top",
        fontsize=7.8, family="monospace",
        bbox=dict(boxstyle="round,pad=0.52", fc="#f8fafc", ec="#34495e", lw=1.2),
    )

    fig.suptitle("Pinpoint-Gen5 Stage 332 Phase 1: 9/9 Regional Pull Closure, Dual-Track Pareto & Pre-Registered Verdicts", fontweight="bold")
    return _save_fig(fig, "fig4_stage332_phase1_9x9_pulls_and_pareto_verdicts.png", fig_dir, brain_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Stage 332 Phase 1 300-DPI English Figures")
    parser.add_argument("--phase1-dir", type=Path, default=PHASE1_DIR)
    parser.add_argument("--fig-dir", type=Path, default=PHASE1_FIG_DIR)
    parser.add_argument("--brain-dir", type=Path, default=DEFAULT_BRAIN_DIR)
    args = parser.parse_args()

    with Gen5SealAuditGuard(allow_untouched_holdout=False) as guard:
        e1 = _load_json(args.phase1_dir / "e1_ladder_results.json")
        e2 = _load_json(args.phase1_dir / "e2_ladder_results.json")
        saved: list[str] = []
        if e1 is not None:
            saved.append(str(make_fig1(e1, args.fig_dir, args.brain_dir)))
            saved.append(str(make_fig2(e1, args.fig_dir, args.brain_dir)))
        if e2 is not None:
            saved.append(str(make_fig3(e2, args.fig_dir, args.brain_dir)))
        if e1 is not None or e2 is not None:
            saved.append(str(make_fig4(e1, e2, args.phase1_dir, args.fig_dir, args.brain_dir)))

        assert len(guard.violations) == 0, f"Seal violations: {guard.violations}"
        print(json.dumps({"saved_figures": saved, "seal_violations": len(guard.violations)}, indent=2))


if __name__ == "__main__":
    main()
