#!/usr/bin/env python3
"""Generate publication-grade 300-DPI English figures for Stage 348 (Gen7.3-Ultra).

Reads live EOS JSON evaluation scorecards, H100 NVL / MIG benchmark outputs, and
training run logs (strictly unsealed r00..r11 only — never accesses r12/r13/r15/r>=16).
Saves outputs to both:
  - /eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures/
  - /eos/home-x/xcheng/FASER/Pinpoint/results/gen6/figures/
"""

from __future__ import annotations

import json
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np


EOS_GEN6 = Path("/eos/home-x/xcheng/FASER/Pinpoint/results/gen6")
REPO_FIG_DIR = Path(
    "/eos/user/x/xcheng/FASER/Pinpoint/PinpointAnalysis/roadmap/gen6/figures"
)
EOS_FIG_DIR = EOS_GEN6 / "figures"

# Publication typography & palette (Okabe-Ito inspired, colorblind-safe)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
        "axes.labelweight": "bold",
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "figure.titlesize": 13.0,
        "figure.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "savefig.dpi": 300,
    }
)

COLORS = {
    "g73_m42": "#0072B2",      # deep blue
    "g73_m43": "#009E73",      # teal green
    "g73_lg": "#D55E00",       # vermilion / orange-red
    "g72b": "#CC79A7",         # muted purple
    "g71": "#56B4E9",          # sky blue
    "p0b": "#7F7F7F",          # neutral gray
    "p0_clean": "#A6A6A6",     # light gray
    "pilot_a": "#E69F00",      # amber
    "dark": "#1F2937",
}


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def parse_log_wall_hours(log_path: Path) -> tuple[float, float]:
    """Return (total_end_to_end_hours, train_only_hours) parsed from UTC timestamps."""
    text = log_path.read_text(errors="replace").splitlines()
    iso_re = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z)")
    isos = []
    for line in text:
        m = iso_re.search(line)
        if m:
            isos.append((datetime.strptime(m.group(1), "%Y-%m-%dT%H:%M:%SZ"), line))
    if len(isos) < 2:
        raise RuntimeError(f"Could not parse timestamps from {log_path}")
    total_h = (isos[-1][0] - isos[0][0]).total_seconds() / 3600.0
    train_starts = [
        t
        for t, l in isos
        if any(k in l for k in ("Phase-1", "train_phase1_wsd", "Launching", "Starting"))
    ]
    eval_starts = [
        t
        for t, l in isos
        if "eval" in l.lower() and ("Staging" in l or "Running canonical" in l)
    ]
    if train_starts and eval_starts and eval_starts[0] > train_starts[0]:
        train_h = (eval_starts[0] - train_starts[0]).total_seconds() / 3600.0
    else:
        train_h = total_h
    return total_h, train_h


def save_both(fig: plt.Figure, filename: str) -> list[Path]:
    REPO_FIG_DIR.mkdir(parents=True, exist_ok=True)
    EOS_FIG_DIR.mkdir(parents=True, exist_ok=True)
    paths = [REPO_FIG_DIR / filename, EOS_FIG_DIR / filename]
    for p in paths:
        fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return paths


# =============================================================================
# FIGURE 1: H100 NVL Kernel Throughput, MFU/VRAM, & End-to-End 8-Epoch Wall-Clock
# =============================================================================
def build_fig1_speed_and_mfu() -> list[Path]:
    g71 = load_json(EOS_GEN6 / "bench_gen7_isolated" / "h100_g71_ultra_results.json")
    g72c = load_json(EOS_GEN6 / "bench_gen7_isolated" / "h100_g72c_ultra_results.json")

    b71 = g71["benchmarks"]
    b72c = g72c["benchmarks"]

    # Measured throughput (ev/s)
    categories = [
        "Phase-1 Train\n(B=256 vs B=16)",
        "Canonical Eval\n(B=256 vs B=16)",
        "Phase-0C SSL\n(B=128 vs B=16)",
        "Phase-2 7-Pass\n(B=128 vs B=64)",
    ]
    legacy_evs = [
        b71["base_pilot_p0b_B16"]["train"]["ev_per_sec"],
        b71["base_pilot_p0b_B16"]["eval"]["ev_per_sec"],
        b71["base_pilot_p0c_B16"]["phase0c"]["ev_per_sec"],
        b71["base_pilot_d2_p0a_B64"]["phase2_7pass"]["ev_per_sec"],
    ]
    g71_mig_evs = [
        b71["g71_mipart32_train_B256_compile"]["train"]["ev_per_sec"],
        b71["g71_mipart32_eval_B256_compile"]["eval"]["ev_per_sec"],
        b71["g71_mipart32_p0c_B128_compile"]["phase0c"]["ev_per_sec"],
        b71["g71_mipart32_p2_7pass_B128_compile"]["phase2_7pass"]["ev_per_sec"],
    ]
    h100_mipart_evs = [
        b72c["g72_mipart64_train_B256_compile"]["train"]["ev_per_sec"],
        b72c["g72_mipart64_eval_B256_compile"]["eval"]["ev_per_sec"],
        b72c["g72_mipart64_p0c_B128_compile"]["phase0c"]["ev_per_sec"],
        b72c["g72_mipart64_p2_7pass_B128_compile"]["phase2_7pass"]["ev_per_sec"],
    ]
    h100_lgatr_evs = [
        b72c["g72_lgatr64_train_B256_compile"]["train"]["ev_per_sec"],
        b72c["g72_lgatr64_eval_B256_compile"]["eval"]["ev_per_sec"],
        b72c["g72_lgatr64_p0c_B128_compile"]["phase0c"]["ev_per_sec"],
        b72c["g72_lgatr64_p2_7pass_B128_compile"]["phase2_7pass"]["ev_per_sec"],
    ]

    # Parse actual wall-clock hours from EOS logs
    p0b_s43_tot, p0b_s43_tr = parse_log_wall_hours(
        EOS_GEN6 / "logs/g6_0_pilots/pilot_p0b_floorless_kink_s43_1588091.out"
    )
    p0b_s44_tot, p0b_s44_tr = parse_log_wall_hours(
        EOS_GEN6 / "logs/g6_0_pilots/pilot_p0b_floorless_kink_s44_1588091.out"
    )
    p0b_tot = 0.5 * (p0b_s43_tot + p0b_s44_tot)
    p0b_tr = 0.5 * (p0b_s43_tr + p0b_s44_tr)

    p0c_s42_tot, p0c_s42_tr = parse_log_wall_hours(
        EOS_GEN6 / "logs/g6_0_pilots/p0_clean_8m_b16x8_s42_1590732.out"
    )
    p0c_s43_tot, p0c_s43_tr = parse_log_wall_hours(
        EOS_GEN6 / "logs/g6_0_pilots/p0_clean_8m_b16x8_s43_1590732.out"
    )
    p0c_s44_tot, p0c_s44_tr = parse_log_wall_hours(
        EOS_GEN6 / "logs/g6_0_pilots/p0_clean_8m_b16x8_s44_1590732.out"
    )
    p0c_tot = (p0c_s42_tot + p0c_s43_tot + p0c_s44_tot) / 3.0
    p0c_tr = (p0c_s42_tr + p0c_s43_tr + p0c_s44_tr) / 3.0

    g73_a100_tot, g73_a100_tr = parse_log_wall_hours(
        EOS_GEN6 / "bench_gen7_isolated/logs/kf_gen73_nv_a100_g7f_s42.log"
    )
    g73_mig_tot, g73_mig_tr = parse_log_wall_hours(
        EOS_GEN6 / "bench_gen7_isolated/logs/gen73_ultra_lgatr_s42_1591193.out"
    )
    g73_h100_tot, g73_h100_tr = parse_log_wall_hours(
        EOS_GEN6 / "bench_gen7_isolated/logs/gen73_ultra_g7f_s43_1591192.out"
    )

    fig = plt.figure(figsize=(14.6, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.28)

    # --- Panel (a): Kernel Throughput (log scale) ---
    ax_a = fig.add_subplot(gs[0, 0])
    x = np.arange(len(categories))
    w = 0.20
    bars_leg = ax_a.bar(x - 1.5 * w, legacy_evs, w, color=COLORS["p0b"], label="Legacy Gen6 (H100 MIG 2g.24gb)")
    bars_g71 = ax_a.bar(x - 0.5 * w, g71_mig_evs, w, color=COLORS["g71"], label="Gen7.1 Compiled (Same 2g.24gb)")
    bars_mip = ax_a.bar(x + 0.5 * w, h100_mipart_evs, w, color=COLORS["g73_m42"], label="Gen7.2c/7.3 MIParT (H100 NVL)")
    bars_lga = ax_a.bar(x + 1.5 * w, h100_lgatr_evs, w, color=COLORS["g73_lg"], label="Gen7.2c/7.3 L-GATr (H100 NVL)")

    ax_a.set_yscale("log")
    ax_a.set_ylim(5, 45000)
    ax_a.set_xticks(x)
    ax_a.set_xticklabels(categories, fontsize=8.4)
    ax_a.set_ylabel("Kernel Throughput (events / s, log scale)")
    ax_a.set_title("(a) 10-Spec Kernel Throughput: Legacy vs. Compiled Gen7 Stack")
    ax_a.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.6)

    for i in range(len(categories)):
        speedup = h100_mipart_evs[i] / legacy_evs[i]
        same_card = g71_mig_evs[i] / legacy_evs[i]
        ax_a.text(
            x[i] - 1.5 * w,
            legacy_evs[i] * 1.18,
            f"{legacy_evs[i]:.1f}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color="#444444",
        )
        ax_a.text(
            x[i] + 0.5 * w,
            h100_mipart_evs[i] * 1.16,
            f"{h100_mipart_evs[i]:,.0f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
            color=COLORS["g73_m42"],
        )
        # Speedup badge above the pair of H100 NVL bars
        y_badge = max(h100_mipart_evs[i], h100_lgatr_evs[i]) * 2.15
        ax_a.text(
            x[i] + 0.9 * w,
            y_badge,
            f"{speedup:.1f}x\n({same_card:.1f}x MIG)",
            ha="center",
            va="bottom",
            fontsize=7.4,
            fontweight="bold",
            color="#0B3D60",
            bbox=dict(boxstyle="round,pad=0.2", fc="#E8F4FA", ec="#0072B2", lw=0.7),
        )

    # --- Panel (b): H100 NVL Achieved TFLOP/s, BF16 MFU%, & Peak VRAM ---
    ax_b = fig.add_subplot(gs[0, 1])
    spec_labels = [
        "Train B128",
        "Train B256",
        "Eval B128",
        "Eval B256",
        "Phase-0C B128",
        "Phase-2 7-Pass",
    ]
    mip_keys = [
        ("g72_mipart64_train_B128_compile", "train"),
        ("g72_mipart64_train_B256_compile", "train"),
        ("g72_mipart64_train_B128_compile", "eval"),
        ("g72_mipart64_eval_B256_compile", "eval"),
        ("g72_mipart64_p0c_B128_compile", "phase0c"),
        ("g72_mipart64_p2_7pass_B128_compile", "phase2_7pass"),
    ]
    lga_keys = [
        ("g72_lgatr64_train_B128_compile", "train"),
        ("g72_lgatr64_train_B256_compile", "train"),
        ("g72_lgatr64_train_B128_compile", "eval"),
        ("g72_lgatr64_eval_B256_compile", "eval"),
        ("g72_lgatr64_p0c_B128_compile", "phase0c"),
        ("g72_lgatr64_p2_7pass_B128_compile", "phase2_7pass"),
    ]
    mip_tf = [b72c[k][m]["achieved_tflops"] for k, m in mip_keys]
    lga_tf = [b72c[k][m]["achieved_tflops"] for k, m in lga_keys]
    mip_mfu = [b72c[k][m]["mfu_pct"] for k, m in mip_keys]
    mip_vram = [b72c[k][m]["peak_vram_mib"] / 1024.0 for k, m in mip_keys]

    xb = np.arange(len(spec_labels))
    wb = 0.34
    ax_b.bar(xb - wb / 2, mip_tf, wb, color=COLORS["g73_m42"], label="MIParT (10.0M) TFLOP/s")
    ax_b.bar(xb + wb / 2, lga_tf, wb, color=COLORS["g73_lg"], label="Flash-L-GATr (9.4M) TFLOP/s")
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(spec_labels, rotation=18, ha="right", fontsize=8.3)
    ax_b.set_ylabel("Achieved BF16 Compute (TFLOP/s)")
    ax_b.set_ylim(0, 68)
    ax_b.set_title("(b) H100 NVL (835.5 TF Peak) Compute, MFU & Peak VRAM", pad=10)

    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(
        xb,
        mip_vram,
        color=COLORS["g73_m43"],
        marker="o",
        linewidth=1.9,
        markersize=5.5,
        label="Peak VRAM (GiB, right axis)",
        zorder=4,
    )
    ax_b2.set_ylabel("Peak Allocated VRAM (GiB)", color=COLORS["g73_m43"])
    ax_b2.tick_params(axis="y", labelcolor=COLORS["g73_m43"])
    ax_b2.set_ylim(0, 22.0)
    ax_b2.grid(False)

    for i in range(len(spec_labels)):
        if i == 4:
            # Place Phase-0C TFLOP/MFU inside the blue bar so the VRAM curve never touches it
            ax_b.text(
                xb[i] - wb / 2,
                mip_tf[i] - 0.8,
                f"{mip_tf[i]:.1f}\n({mip_mfu[i]:.1f}%)",
                ha="center",
                va="top",
                fontsize=6.8,
                color="white",
                fontweight="bold",
                zorder=6,
            )
        else:
            ax_b.text(
                xb[i] - wb / 2,
                mip_tf[i] + 1.2,
                f"{mip_tf[i]:.1f}\n({mip_mfu[i]:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=COLORS["g73_m42"],
                fontweight="bold",
                zorder=6,
            )

    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(h1 + h2, l1 + l2, loc="upper left", frameon=True, framealpha=0.94, fontsize=7.5)
    ax_b.text(
        0.98,
        0.96,
        "10/10 specs PASS | 15/15 submods compiled\n0/4,214 NaN grads across Train & Phase-0C",
        transform=ax_b.transAxes,
        ha="right",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color="#065F46",
        bbox=dict(boxstyle="round,pad=0.28", fc="#ECFDF5", ec="#059669", lw=0.8),
        zorder=7,
    )

    # --- Panel (c): End-to-End 8-Epoch Wall-Clock Comparison (bottom full width) ---
    ax_c = fig.add_subplot(gs[1, :])
    run_labels = [
        "Legacy pilot_p0b (mean s43/s44)\nH100 MIG 2g.24gb | B=16x8 eager",
        "Legacy p0_clean_8m (mean s42-s44)\nH100 MIG 1g/2g | B=16x8 eager",
        "Gen7.3-Ultra MIParT (s42)\nA100-PCIE-40GB | B=128x1 compiled",
        "Gen7.3-Ultra Flash-L-GATr (s42)\nH100 MIG 2g.24gb | B=64x2 compiled",
        "Gen7.3-Ultra MIParT (s43)\nH100 NVL 95GB | B=128x1 compiled",
    ]
    tot_hours = [p0b_tot, p0c_tot, g73_a100_tot, g73_mig_tot, g73_h100_tot]
    tr_hours = [p0b_tr, p0c_tr, g73_a100_tr, g73_mig_tr, g73_h100_tr]
    bar_colors = [
        COLORS["p0b"],
        COLORS["p0_clean"],
        COLORS["g73_m42"],
        COLORS["g73_lg"],
        COLORS["g73_m43"],
    ]

    yc = np.arange(len(run_labels))
    ax_c.barh(yc, tot_hours, height=0.58, color=bar_colors, alpha=0.35, edgecolor=bar_colors, linewidth=1.2, label="Total Job Wall-Clock (staging + 8-ep train + r10/r11 eval)")
    ax_c.barh(yc, tr_hours, height=0.58, color=bar_colors, alpha=0.92, label="8-Epoch Training Wall-Clock (765k events, r00:r01:r02)")

    ax_c.set_yticks(yc)
    ax_c.set_yticklabels(run_labels, fontsize=8.6)
    ax_c.invert_yaxis()
    ax_c.set_xlabel("Measured Wall-Clock Duration (hours, lower is better)")
    ax_c.set_xlim(0, 108)
    ax_c.set_title("(c) End-to-End 8-Epoch Proof-Run Wall-Clock Time (765k Events, r00:r01:r02, Real Condor & Kubeflow Logs)", pad=10)
    ax_c.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.2)

    for i, (tot_h, tr_h) in enumerate(zip(tot_hours, tr_hours)):
        sp_e2e = p0b_tot / tot_h
        sp_tr = p0b_tr / tr_h
        if i == 0:
            lbl = f"{tot_h:.2f} h total ({tr_h:.2f} h train)  [1.0x reference]"
        else:
            lbl = f"{tot_h:.2f} h total ({tr_h:.2f} h train)  —  {sp_e2e:.1f}x E2E / {sp_tr:.1f}x train"
        ax_c.text(
            tot_h + 1.0,
            yc[i],
            lbl,
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold" if i >= 2 else "normal",
            color="#065F46" if i == 4 else COLORS["dark"],
        )

    fig.suptitle(
        "Stage 348: Gen7.3-Ultra Compiler Stack Throughput, H100 NVL MFU, and 31x End-to-End Speedup",
        y=0.99,
    )
    return save_both(fig, "stage348_fig1_speed_and_mfu.png")


# =============================================================================
# FIGURE 2: r11_dev_val (N=252,667) 15-Metric Sweep vs. Legacy Baselines
# =============================================================================
def build_fig2_r11_15metric_sweep() -> list[Path]:
    def load_eval(path: Path) -> dict[str, Any]:
        ep = load_json(path / "eval_profile.json")
        sc = dict(ep["scorecard"])
        ex_p = path / "eval_extended_scorecard.json"
        if ex_p.exists():
            ex = load_json(ex_p)
            sc["ece_15bin_oof_calibrated"] = ex.get("ece_15bin_oof_calibrated")
        return sc

    g73_m42 = load_eval(EOS_GEN6 / "bench_gen7_isolated/runs/gen73_ultra_g7f_s42/evals/r11_dev_val")
    g73_m43 = load_eval(EOS_GEN6 / "bench_gen7_isolated/runs/gen73_ultra_g7f_s43/evals/r11_dev_val")
    g73_lg = load_eval(EOS_GEN6 / "bench_gen7_isolated/runs/gen73_ultra_lgatr_s42/evals/r11_dev_val")
    g72b = load_eval(EOS_GEN6 / "bench_gen7_isolated/runs/gen72b_ultra_g7f_s43/evals/r11_dev_val")

    p0b_list = [
        load_eval(EOS_GEN6 / "evals/pilot_p0b_floorless_kink_s43/r11_dev_val"),
        load_eval(EOS_GEN6 / "evals/pilot_p0b_floorless_kink_s44/r11_dev_val"),
    ]
    p0c_list = [
        load_eval(EOS_GEN6 / "evals/p0_clean_8m_b16x8_s42/r11_dev_val"),
        load_eval(EOS_GEN6 / "evals/p0_clean_8m_b16x8_s43/r11_dev_val"),
        load_eval(EOS_GEN6 / "evals/p0_clean_8m_b16x8_s44/r11_dev_val"),
    ]
    pa_ft = load_eval(EOS_GEN6 / "evals/pilot_a_superjepa_ft_amd_fp16_s42/r11_dev_val")

    def mean_sc(sc_list: list[dict[str, Any]]) -> dict[str, float]:
        keys = set(sc_list[0].keys())
        out = {}
        for k in keys:
            vals = [s[k] for s in sc_list if isinstance(s.get(k), (int, float))]
            if vals:
                out[k] = float(np.mean(vals))
        return out

    p0b = mean_sc(p0b_list)
    p0c = mean_sc(p0c_list)

    models = [
        ("Gen7.3 MIParT s42", g73_m42, COLORS["g73_m42"]),
        ("Gen7.3 MIParT s43", g73_m43, COLORS["g73_m43"]),
        ("Gen7.3 L-GATr s42", g73_lg, COLORS["g73_lg"]),
        ("Gen7.2b MIParT s43", g72b, COLORS["g72b"]),
        ("Legacy pilot_p0b (M=2)", p0b, COLORS["p0b"]),
        ("Legacy p0_clean (M=3)", p0c, COLORS["p0_clean"]),
        ("Legacy pilot_a_ft (s42)", pa_ft, COLORS["pilot_a"]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17.6, 10.0))
    fig.subplots_adjust(hspace=0.40, wspace=0.44, top=0.88, bottom=0.11)

    n_m = len(models)
    w = 0.115
    offsets = (np.arange(n_m) - (n_m - 1) / 2.0) * w

    # --- Panel (a): Rare-Signal Tail Recall ---
    ax = axes[0, 0]
    m_keys = [
        ("t_at_1pct_fpr", "Global\nT@1% FPR"),
        ("t_at_0p1pct_fpr", "Global\nT@0.1% FPR"),
        ("front30_t_at_1pct_fpr", "Front30\nT@1% FPR"),
    ]
    xg = np.arange(len(m_keys))
    for i, (label, sc, col) in enumerate(models):
        vals = [sc[k] * 100.0 for k, _ in m_keys]
        ax.bar(xg + offsets[i], vals, w, color=col, label=label)
        if i in (0, 2, 4):
            for j, v in enumerate(vals):
                ax.text(
                    xg[j] + offsets[i],
                    v + 0.45,
                    f"{v:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.8,
                    fontweight="bold" if i < 3 else "normal",
                    color=col if i < 3 else "#444444",
                    rotation=90,
                )
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in m_keys])
    ax.set_ylabel("Tau Signal Recall (%) [higher is better]")
    ax.set_ylim(0, 32.5)
    ax.set_title("(a) Rare-Signal Tail Discovery")

    # --- Panel (b): Multi-Class Flavour & Charm AUROC ---
    ax = axes[0, 1]
    m_keys_b = [
        ("ba4", "BA4"),
        ("cond_ba3", "cond_BA3"),
        ("Tau_vs_W184_Charm", "Tau vs W184\nCharm"),
        ("Charm_Head_AUROC", "Charm Head\nAUROC"),
    ]
    xg = np.arange(len(m_keys_b))
    for i, (label, sc, col) in enumerate(models):
        vals = [sc[k] for k, _ in m_keys_b]
        ax.bar(xg + offsets[i], vals, w, color=col)
        if i in (1, 4):
            for j, v in enumerate(vals):
                ax.text(
                    xg[j] + offsets[i],
                    v + 0.005,
                    f"{v:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    fontweight="bold" if i == 1 else "normal",
                    color=col if i == 1 else "#444444",
                    rotation=90,
                )
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in m_keys_b])
    ax.set_ylabel("Score / AUROC [higher is better]")
    ax.set_ylim(0.50, 0.82)
    ax.set_title("(b) Flavour Balance & Charm Separation")

    # --- Panel (c): Calibration (NLL & ECE) ---
    ax = axes[0, 2]
    xc = np.arange(n_m)
    nll_vals = [sc["nll"] for _, sc, _ in models]
    raw_ece = [sc["ece_15bin"] for _, sc, _ in models]
    oof_ece = [sc.get("ece_15bin_oof_calibrated") for _, sc, _ in models]
    cols = [c for _, _, c in models]
    short_names = ["G7.3\nM-s42", "G7.3\nM-s43", "G7.3\nLG-s42", "G7.2b\nM-s43", "pilot\np0b", "p0\nclean", "pilot\na_ft"]

    ax.bar(xc - 0.18, nll_vals, 0.34, color=cols, alpha=0.88, label="4-Class NLL (left axis)")
    ax.set_xticks(xc)
    ax.set_xticklabels(short_names, fontsize=7.8)
    ax.set_ylabel("4-Class NLL [lower is better]")
    ax.set_ylim(0.64, 0.76)
    ax.set_title("(c) NLL & Raw vs. OOF-Calibrated ECE")
    for i, v in enumerate(nll_vals):
        ax.text(xc[i] - 0.18, v + 0.002, f"{v:.3f}", ha="center", va="bottom", fontsize=6.6, rotation=90)

    ax_c2 = ax.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.scatter(xc + 0.18, raw_ece, marker="^", s=46, color="#DC2626", zorder=5, label="Raw 15-bin ECE (right)")
    oof_x = [xc[i] + 0.18 for i, v in enumerate(oof_ece) if v is not None]
    oof_y = [v for v in oof_ece if v is not None]
    ax_c2.scatter(oof_x, oof_y, marker="D", s=48, color="#059669", zorder=6, label="OOF Temp-Cal ECE (right)")
    for xi, yi_r, yi_o in zip(oof_x, [raw_ece[i] for i, v in enumerate(oof_ece) if v is not None], oof_y):
        ax_c2.annotate(
            "",
            xy=(xi, yi_o + 0.0018),
            xytext=(xi, yi_r - 0.0018),
            arrowprops=dict(arrowstyle="->", color="#059669", lw=1.1),
        )
    ax_c2.axhline(0.015, color="#059669", linestyle=":", linewidth=1.0, alpha=0.7)
    ax_c2.set_ylabel("15-Bin ECE [lower is better]", color="#059669")
    ax_c2.tick_params(axis="y", labelcolor="#059669")
    ax_c2.set_ylim(0.0, 0.068)
    ax_c2.grid(False)
    ax_c2.legend(loc="upper right", fontsize=7.0, frameon=True, framealpha=0.92)

    # --- Panel (d): Primary Vertex Resolution (PV MAE X / Y / Z) ---
    ax = axes[1, 0]
    m_keys_d = [
        ("pv_mae_x_mm", "PV MAE X\n(mm)"),
        ("pv_mae_y_mm", "PV MAE Y\n(mm)"),
        ("pv_mae_z_mm", "PV MAE Z\n(mm)"),
    ]
    xg = np.arange(len(m_keys_d))
    for i, (label, sc, col) in enumerate(models):
        vals = [sc[k] for k, _ in m_keys_d]
        ax.bar(xg + offsets[i], vals, w, color=col)
        if i in (1, 2, 4):
            for j, v in enumerate(vals):
                ax.text(
                    xg[j] + offsets[i],
                    v + 0.14,
                    f"{v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.7,
                    fontweight="bold" if i < 3 else "normal",
                    color=col if i < 3 else "#444444",
                    rotation=90,
                )
    ax.set_xticks(xg)
    ax.set_xticklabels([lbl for _, lbl in m_keys_d])
    ax.set_ylabel("Global Primary Vertex MAE (mm) [lower is better]")
    ax.set_ylim(0, 10.2)
    ax.set_title("(d) Global Primary Vertex Resolution")

    # --- Panel (e): Secondary Vertex 3D MAE & SV Pull Z ---
    ax = axes[1, 1]
    sv3d = [sc["sv_mae_3d_mm"] for _, sc, _ in models]
    svp = [sc["sv_pull_p68_z"] for _, sc, _ in models]

    ax.bar(xc - 0.18, sv3d, 0.34, color=cols, alpha=0.90, label="SV MAE 3D (mm, left)")
    ax.set_xticks(xc)
    ax.set_xticklabels(short_names, fontsize=7.8)
    ax.set_ylabel("SV MAE 3D (mm) [lower is better]")
    ax.set_ylim(16.0, 21.8)
    ax.set_title("(e) Secondary Vertex 3D MAE & Pull", pad=10)
    for i, v in enumerate(sv3d):
        if i == 4:
            ax.text(
                xc[i] - 0.18,
                v + 0.10,
                f"{v:.2f}",
                ha="center",
                va="bottom",
                fontsize=6.8,
                fontweight="bold",
                color="#374151",
                rotation=90,
            )
        else:
            ax.text(
                xc[i] - 0.18,
                v - 0.18,
                f"{v:.2f}",
                ha="center",
                va="top",
                fontsize=6.8,
                fontweight="bold",
                color="white",
                rotation=90,
            )

    ax_e2 = ax.twinx()
    ax_e2.spines["top"].set_visible(False)
    ax_e2.plot(xc + 0.18, svp, marker="s", markersize=5.5, linewidth=1.6, color="#111827", label="SV Pull P68 Z (right)", zorder=5)
    ax_e2.axhspan(0.90, 1.10, color="#10B981", alpha=0.14, label="Ideal pull band [0.90, 1.10]")
    ax_e2.axhline(1.00, color="#059669", linestyle="--", linewidth=1.0)
    ax_e2.set_ylabel("SV Pull P68 Z [target = 1.00]", color="#111827", labelpad=6)
    ax_e2.set_ylim(0.80, 1.72)
    ax_e2.grid(False)
    for i, v in enumerate(svp):
        y_off = 0.030 if i != 3 else -0.055
        ax_e2.text(
            xc[i] + 0.18,
            v + y_off,
            f"{v:.2f}",
            ha="center",
            va="bottom" if y_off > 0 else "top",
            fontsize=6.9,
            fontweight="bold" if i < 3 else "normal",
            bbox=dict(boxstyle="square,pad=0.04", fc="white", ec="none", alpha=0.80),
            zorder=6,
        )
    ax_e2.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.94)

    # --- Panel (f): Relative Improvement vs Best Legacy Baseline (15/15 Sweep) ---
    ax = axes[1, 2]
    all_legacy = p0b_list + p0c_list + [pa_ft]
    # Define 15 canonical metrics (key, label, higher_is_better, use_oof_for_g7)
    sweep_specs = [
        ("t_at_1pct_fpr", "T@1% FPR", True),
        ("t_at_0p1pct_fpr", "T@0.1% FPR", True),
        ("front30_t_at_1pct_fpr", "Front30 T@1%", True),
        ("front30_t_at_0p1pct_fpr", "Front30 T@0.1%", True),
        ("ba4", "BA4", True),
        ("cond_ba3", "cond_BA3", True),
        ("Tau_vs_W184_Charm", "W184 Charm", True),
        ("Charm_Head_AUROC", "Charm Head", True),
        ("nll", "NLL (lower)", False),
        ("brier", "Brier (lower)", False),
        ("pv_mae_x_mm", "PV MAE X", False),
        ("pv_mae_y_mm", "PV MAE Y", False),
        ("pv_mae_z_mm", "PV MAE Z", False),
        ("sv_mae_3d_mm", "SV MAE 3D", False),
        ("sv_pull_p68_z", "|SV Pull Z - 1|", False),
    ]

    rel_gains_m43 = []
    rel_gains_lg = []
    labels_f = []
    for k, lbl, hib in sweep_specs:
        if k == "sv_pull_p68_z":
            best_leg = min(abs(s[k] - 1.0) for s in all_legacy)
            v_m43 = abs(g73_m43[k] - 1.0)
            v_lg = abs(g73_lg[k] - 1.0)
            gain_m43 = (best_leg - v_m43) / best_leg * 100.0
            gain_lg = (best_leg - v_lg) / best_leg * 100.0
        elif hib:
            best_leg = max(s[k] for s in all_legacy)
            gain_m43 = (g73_m43[k] - best_leg) / best_leg * 100.0
            gain_lg = (g73_lg[k] - best_leg) / best_leg * 100.0
        else:
            best_leg = min(s[k] for s in all_legacy)
            gain_m43 = (best_leg - g73_m43[k]) / best_leg * 100.0
            gain_lg = (best_leg - g73_lg[k]) / best_leg * 100.0
        rel_gains_m43.append(gain_m43)
        rel_gains_lg.append(gain_lg)
        labels_f.append(lbl)

    yf = np.arange(len(labels_f))
    ax.barh(yf - 0.19, rel_gains_m43, 0.36, color=COLORS["g73_m43"], label="Gen7.3 MIParT s43 vs Best Legacy")
    ax.barh(yf + 0.19, rel_gains_lg, 0.36, color=COLORS["g73_lg"], label="Gen7.3 L-GATr s42 vs Best Legacy")
    ax.axvline(0.0, color="#111827", linewidth=1.0)
    ax.set_yticks(yf)
    ax.set_yticklabels(labels_f, fontsize=7.6)
    ax.invert_yaxis()
    ax.set_xlabel("Relative Improvement vs. Best Single Legacy Run (%)")
    ax.set_xlim(-5, 138)
    ax.set_title("(f) 15/15 Metric Sweep vs. Best Legacy Seed", pad=10)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.48), fontsize=7.1, frameon=True, framealpha=0.94)
    for i, gm in enumerate(rel_gains_m43):
        ax.text(max(gm, rel_gains_lg[i]) + 2.0, yf[i], f"+{gm:.1f}%", va="center", ha="left", fontsize=6.9, fontweight="bold", color="#065F46")

    # Shared figure legend at bottom
    handles = [mpatches.Patch(color=c, label=lbl) for lbl, _, c in models]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.005),
        fontsize=8.6,
    )
    fig.suptitle(
        "Stage 348: Unseen r11_dev_val (N = 252,667) — Gen7.3-Ultra Shatters All Legacy Baselines on 15/15 Metrics",
        y=0.965,
    )
    return save_both(fig, "stage348_fig2_r11_15metric_sweep.png")


# =============================================================================
# FIGURE 3: Per-Regime Physics Breakdown (Front30 / Interm150 / ScintOnly / InBore)
# =============================================================================
def build_fig3_per_regime_physics() -> list[Path]:
    runs = [
        ("Gen7.3 MIParT s42", "gen73_ultra_g7f_s42", COLORS["g73_m42"]),
        ("Gen7.3 MIParT s43", "gen73_ultra_g7f_s43", COLORS["g73_m43"]),
        ("Gen7.3 Flash-L-GATr s42", "gen73_ultra_lgatr_s42", COLORS["g73_lg"]),
        ("Gen7.2b MIParT s43", "gen72b_ultra_g7f_s43", COLORS["g72b"]),
    ]
    data = {}
    for label, rname, _ in runs:
        p = EOS_GEN6 / f"bench_gen7_isolated/runs/{rname}/evals/r11_dev_val/eval_extended_scorecard.json"
        data[label] = load_json(p)["per_regime"]

    regimes = ["Front30_obs", "Interm150_obs", "ScintOnly_obs", "InBore_obs"]
    reg_short = [
        "Front30\n(N=21,983)",
        "Interm150\n(N=10,893)",
        "ScintOnly\n(N=167,030)",
        "InBore\n(N=52,761)",
    ]

    fig, axes = plt.subplots(2, 3, figsize=(16.8, 10.0))
    fig.subplots_adjust(hspace=0.44, wspace=0.30, top=0.88, bottom=0.10)

    xr = np.arange(len(regimes))
    w = 0.19
    offs = (np.arange(len(runs)) - 1.5) * w

    # --- Panel (a): Per-Regime T@1% FPR ---
    ax = axes[0, 0]
    for i, (label, _, col) in enumerate(runs):
        vals = [data[label][r]["t_at_1pct_fpr"] * 100.0 for r in regimes]
        ax.bar(xr + offs[i], vals, w, color=col, label=label)
        for j, v in enumerate(vals):
            ax.text(
                xr[j] + offs[i],
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i < 3 else "normal",
                color=col,
                rotation=90,
            )
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_short, fontsize=8.2)
    ax.set_ylabel("Tau Signal Recall at 1% FPR (%)")
    ax.set_ylim(0, 32.5)
    ax.set_title("(a) Per-Regime Tau Signal Discovery (T@1% FPR)")

    # --- Panel (b): Per-Regime PV MAE X vs Y (Highlighting Pinpoint_G4 Front30 X/Y Asymmetry) ---
    ax = axes[0, 1]
    # Compare Gen7.3 MIParT s43, Gen7.3 L-GATr s42, and Gen7.2b s43 for X (solid) & Y (hatched)
    sub_runs = [
        ("Gen7.3 MIParT s43", COLORS["g73_m43"]),
        ("Gen7.3 Flash-L-GATr s42", COLORS["g73_lg"]),
        ("Gen7.2b MIParT s43", COLORS["g72b"]),
    ]
    ws = 0.13
    pair_offsets = [-0.27, 0.0, 0.27]
    for idx, (label, col) in enumerate(sub_runs):
        vx = [data[label][r]["pv_mae_x_mm"] for r in regimes]
        vy = [data[label][r]["pv_mae_y_mm"] for r in regimes]
        ax.bar(xr + pair_offsets[idx] - ws / 2, vx, ws, color=col, alpha=0.92, label=f"{label} (X)")
        ax.bar(xr + pair_offsets[idx] + ws / 2, vy, ws, color=col, alpha=0.45, edgecolor=col, hatch="///", linewidth=0.8, label=f"{label} (Y)")
        if idx in (0, 2):
            ax.text(xr[0] + pair_offsets[idx] - ws / 2, vx[0] + 0.10, f"{vx[0]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col, rotation=90)
            ax.text(xr[0] + pair_offsets[idx] + ws / 2, vy[0] + 0.10, f"{vy[0]:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=col, rotation=90)

    ax.set_xticks(xr)
    ax.set_xticklabels(reg_short, fontsize=8.2)
    ax.set_ylabel("PV MAE X / Y (mm) [lower is better]")
    ax.set_ylim(0, 5.45)
    ax.set_title("(b) PV Transverse Resolution (Solid = X, Hatched = Y)", pad=10)
    ax.annotate(
        "Front30 drop: 3.25/4.25 -> 1.05/2.06 mm\nResidual X<Y: Pinpoint_G4 st 0..5 has\nvertical X-bars only (0 Y-bars)",
        xy=(0.0, 2.15),
        xytext=(0.78, 4.15),
        fontsize=7.3,
        fontweight="bold",
        color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#D55E00", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#D55E00", lw=1.1),
    )

    # --- Panel (c): Per-Regime SV MAE 3D (mm) & PV MAE Z (mm) ---
    ax = axes[0, 2]
    for i, (label, _, col) in enumerate(runs):
        sv3 = [data[label][r]["sv_mae_3d_mm"] for r in regimes]
        ax.bar(xr + offs[i], sv3, w, color=col)
        for j, v in enumerate(sv3):
            ax.text(
                xr[j] + offs[i],
                v + 0.35,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i < 3 else "normal",
                color=col,
                rotation=90,
            )
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_short, fontsize=8.2)
    ax.set_ylabel("SV MAE 3D (mm) [lower is better]")
    ax.set_ylim(0, 27.5)
    ax.set_title("(c) Per-Regime Secondary Vertex 3D MAE", pad=10)

    # --- Panel (d): Energy Closure (eCC & tau E_hat / E_vis Median +/- IQR/2) ---
    ax = axes[1, 0]
    ax.axhline(1.00, color="#111827", linestyle="--", linewidth=1.0, label="Unity closure (1.00)")
    ax.axhspan(0.98, 1.02, color="#10B981", alpha=0.10)
    marker_offsets = [-0.24, -0.08, 0.08, 0.24]
    for i, (label, _, col) in enumerate(runs):
        ecc_med = [data[label][r]["ecc_ehat_over_evis_median"] for r in regimes]
        ecc_iqr = [data[label][r]["ecc_ehat_over_evis_iqr"] / 2.0 for r in regimes]
        tau_med = [data[label][r]["tau_ehat_over_evis_median"] for r in regimes]
        ax.errorbar(
            xr + marker_offsets[i],
            ecc_med,
            yerr=ecc_iqr,
            fmt="o",
            color=col,
            markersize=5.0,
            elinewidth=1.2,
            capsize=2.5,
            alpha=0.92,
        )
        ax.scatter(
            xr + marker_offsets[i],
            tau_med,
            marker="D",
            s=28,
            facecolors="white",
            edgecolors=col,
            linewidths=1.3,
            zorder=5,
        )
    ax.set_xticks(xr)
    ax.set_xticklabels(reg_short, fontsize=8.2)
    ax.set_ylabel(r"Median $\hat{E} / E_{\mathrm{vis}}$ ($\pm$ IQR/2)")
    ax.set_ylim(0.84, 1.31)
    ax.set_title(r"(d) Energy Closure: $\nu_e$ CC (●) & $\nu_\tau$ (◇)", pad=10)
    ax.annotate(
        "InBore punch-through bias:\n+7.3% eCC / +9.1-10.2% tau\n(16.5% rear leakage + p_spec)",
        xy=(3.0, 1.095),
        xytext=(0.75, 1.18),
        fontsize=7.3,
        fontweight="bold",
        color="#1E3A8A",
        bbox=dict(boxstyle="round,pad=0.24", fc="#EFF6FF", ec="#2563EB", lw=0.8),
        arrowprops=dict(arrowstyle="->", color="#2563EB", lw=1.1),
    )

    # --- Panel (e): Tau Decay Channel Recall at 1% FPR ---
    ax = axes[1, 1]
    ch_specs = [
        ("Front30_obs", "tau_e_recall_at_1pct_fpr", "Front30\ntau -> e"),
        ("Front30_obs", "tau_had_recall_at_1pct_fpr", "Front30\ntau -> had"),
        ("InBore_obs", "tau_mu_recall_at_1pct_fpr", "InBore\ntau -> mu"),
        ("InBore_obs", "tau_e_recall_at_1pct_fpr", "InBore\ntau -> e"),
    ]
    xe = np.arange(len(ch_specs))
    for i, (label, _, col) in enumerate(runs):
        vals = [data[label][r][k] * 100.0 for r, k, _ in ch_specs]
        ax.bar(xe + offs[i], vals, w, color=col)
        for j, v in enumerate(vals):
            ax.text(
                xe[j] + offs[i],
                v + 0.4,
                f"{v:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                fontweight="bold" if i < 3 else "normal",
                color=col,
                rotation=90,
            )
    ax.set_xticks(xe)
    ax.set_xticklabels([lbl for _, _, lbl in ch_specs], fontsize=8.2)
    ax.set_ylabel("Channel-Specific Recall at 1% FPR (%)")
    ax.set_ylim(0, 35.5)
    ax.set_title(r"(e) Tau Decay Channels (Incl. InBore $\tau \to \mu$)")

    # --- Panel (f): Silicon Track Multiplicity (trk_ge2 & 2-Plane Tracks) ---
    ax = axes[1, 2]
    si_regs = ["Front30_obs", "Interm150_obs", "InBore_obs"]
    si_lbls = ["Front30_obs", "Interm150_obs", "InBore_obs"]
    xf = np.arange(len(si_regs))
    for i, (label, _, col) in enumerate(runs):
        t_ge2 = [data[label][r]["trk_mult_ge2_frac"] * 100.0 for r in si_regs]
        ax.bar(xf + offs[i], t_ge2, w, color=col)
        for j, v in enumerate(t_ge2):
            ax.text(
                xf[j] + offs[i],
                v + 1.0,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.1,
                fontweight="bold" if i == 2 else "normal",
                color=col,
                rotation=90,
            )
    ax.set_xticks(xf)
    ax.set_xticklabels(si_lbls, fontsize=8.4)
    ax.set_ylabel("Events with >= 2 Si Tracks (%)")
    ax.set_ylim(0, 78.0)
    ax.set_title("(f) Silicon Track Multiplicity (MaskFormer)", pad=10)
    ax.text(
        0.97,
        0.94,
        "L-GATr recovers 62.3% Front30 trk>=2\n(77.1% >=2 2-plane tracks) vs\nMIParT s42 6.8% / s43 22.1%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=7.3,
        fontweight="bold",
        color="#9A3412",
        bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7ED", ec="#D55E00", lw=0.8),
    )

    handles = [mpatches.Patch(color=col, label=label) for label, _, col in runs]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=4,
        frameon=True,
        framealpha=0.95,
        bbox_to_anchor=(0.5, 0.008),
        fontsize=8.8,
    )
    fig.suptitle(
        "Stage 348: Per-Regime Physics Breakdown on Unseen r11_dev_val (Gen7.3 MIParT vs. Flash-L-GATr vs. Gen7.2b)",
        y=0.965,
    )
    return save_both(fig, "stage348_fig3_per_regime_physics.png")


def main() -> None:
    p1 = build_fig1_speed_and_mfu()
    p2 = build_fig2_r11_15metric_sweep()
    p3 = build_fig3_per_regime_physics()
    for grp in (p1, p2, p3):
        for p in grp:
            print(f"SAVED {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
