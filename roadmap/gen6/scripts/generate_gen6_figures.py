#!/usr/bin/env python3
"""Generate 5 publication-grade 300-DPI English scientific figures for Pinpoint-Gen6.

Outputs written to `roadmap/gen6/figures/`:
  1. fig1_e50b_vs_gen6_architecture.png
  2. fig2_hierarchical_particle_decay_flow.png
  3. fig3_three_phase_training_and_tail_adaptation.png
  4. fig4_controlled_experimental_roadmap_and_scaling.png
  5. fig5_full_pixel_resolution_pipeline.png

All numerical values for Gen5/E5-0B are strictly code- and log-verified measurements;
all Gen6 target regimes and estimates are explicitly labeled as Hypotheses / [Est.].
"""

from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np


# ---------------------------------------------------------------------------
# Colorblind-safe CERN / Nature muted academic palette (Okabe-Ito inspired)
# ---------------------------------------------------------------------------
PAL = {
    "navy": "#1B4965",
    "navy_bg": "#EAF2F8",
    "teal": "#00798C",
    "teal_bg": "#E6F4F7",
    "green": "#2E7D32",
    "green_bg": "#EBF6EC",
    "amber": "#B86B00",
    "amber_bg": "#FFF5E4",
    "crimson": "#B83227",
    "crimson_bg": "#FDECEB",
    "purple": "#6A4C93",
    "purple_bg": "#F3EEF9",
    "slate": "#1E293B",
    "muted": "#475569",
    "border": "#CBD5E1",
    "panel_bg": "#F8FAFC",
    "white": "#FFFFFF",
}


def setup_rcparams() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.edgecolor": PAL["muted"],
            "axes.linewidth": 0.9,
            "xtick.color": PAL["slate"],
            "ytick.color": PAL["slate"],
            "text.color": PAL["slate"],
            "savefig.dpi": 300,
            "figure.facecolor": PAL["white"],
            "axes.facecolor": PAL["white"],
        }
    )


def draw_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str = "",
    body: str = "",
    facecolor: str = PAL["white"],
    edgecolor: str = PAL["navy"],
    title_color: str | None = None,
    lw: float = 1.4,
    ls: str = "-",
    title_size: float = 8.6,
    body_size: float = 7.5,
    rounding: float = 0.012,
    ha: str = "center",
    zorder: int = 3,
    badge: tuple[str, str, str] | None = None,  # (text, bg, fg)
) -> FancyBboxPatch:
    """Draw a rounded card with cleanly separated title, body, and optional corner badge."""
    box = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad=0.004,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(box)

    cx = x + w / 2.0 if ha == "center" else x + 0.012
    if title and body:
        # Place title near top, body centered in remaining vertical space
        n_title = title.count("\n") + 1
        top_frac = 0.23 if n_title == 1 else 0.31
        title_y = y + h * (1.0 - top_frac * 0.58)
        body_y = y + h * (1.0 - top_frac) * 0.48
        ax.text(
            cx,
            title_y,
            title,
            ha=ha,
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or edgecolor,
            zorder=zorder + 1,
            linespacing=1.18,
        )
        ax.text(
            cx,
            body_y,
            body,
            ha=ha,
            va="center",
            fontsize=body_size,
            color=PAL["slate"],
            zorder=zorder + 1,
            linespacing=1.22,
        )
    elif title:
        ax.text(
            cx,
            y + h / 2.0,
            title,
            ha=ha,
            va="center",
            fontsize=title_size,
            fontweight="bold",
            color=title_color or edgecolor,
            zorder=zorder + 1,
            linespacing=1.2,
        )
    elif body:
        ax.text(
            cx,
            y + h / 2.0,
            body,
            ha=ha,
            va="center",
            fontsize=body_size,
            color=PAL["slate"],
            zorder=zorder + 1,
            linespacing=1.22,
        )

    if badge is not None:
        btxt, bbg, bfg = badge
        ax.text(
            x + w - 0.007,
            y + h - 0.006,
            btxt,
            ha="right",
            va="top",
            fontsize=6.6,
            fontweight="bold",
            color=bfg,
            bbox=dict(
                boxstyle="round,pad=0.22,rounding_size=0.2",
                facecolor=bbg,
                edgecolor="none",
            ),
            zorder=zorder + 2,
        )
    return box


def draw_arrow(
    ax: plt.Axes,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: str = PAL["muted"],
    lw: float = 1.4,
    ls: str = "-",
    rad: float = 0.0,
    style: str = "-|>",
    mutation: float = 11.0,
    zorder: int = 4,
    label: str = "",
    label_offset: tuple[float, float] = (0.0, 0.0),
    label_size: float = 7.0,
) -> None:
    arr = FancyArrowPatch(
        p0,
        p1,
        connectionstyle=f"arc3,rad={rad}",
        arrowstyle=style,
        mutation_scale=mutation,
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)
    if label:
        mx = 0.5 * (p0[0] + p1[0]) + label_offset[0]
        my = 0.5 * (p0[1] + p1[1]) + label_offset[1]
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=label_size,
            color=color,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor=PAL["white"], edgecolor="none", alpha=0.88),
            zorder=zorder + 1,
        )


def draw_panel_frame(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    header: str,
    header_bg: str,
    border_color: str,
    bg: str = PAL["panel_bg"],
    header_h: float = 0.044,
    header_size: float = 9.5,
) -> None:
    frame = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.003,rounding_size=0.015",
        facecolor=bg,
        edgecolor=border_color,
        linewidth=1.6,
        zorder=1,
    )
    ax.add_patch(frame)
    hdr = FancyBboxPatch(
        (x + 0.004, y + h - header_h - 0.004),
        w - 0.008,
        header_h,
        boxstyle="round,pad=0.002,rounding_size=0.010",
        facecolor=header_bg,
        edgecolor="none",
        zorder=2,
    )
    ax.add_patch(hdr)
    ax.text(
        x + w / 2.0,
        y + h - header_h / 2.0 - 0.004,
        header,
        ha="center",
        va="center",
        fontsize=header_size,
        fontweight="bold",
        color=PAL["white"],
        zorder=3,
    )


# ---------------------------------------------------------------------------
# Figure 1: E5-0B Bottlenecks vs Unified PinpointGen6UnifiedNet
# ---------------------------------------------------------------------------
def make_fig1(out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 9.8))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.91])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "Pinpoint-Gen6 Architectural Leap: E5-0B Code-Verified Bottlenecks vs. PinpointGen6UnifiedNet",
        fontsize=14.0,
        fontweight="bold",
        color=PAL["slate"],
        y=0.975,
    )
    fig.text(
        0.5,
        0.942,
        "Left: Code-audited Gen5 E5-0B (7.78M trunk + 0.15M frozen Stage-2, 245 evt/s on H100 MIG)   |   "
        "Right: Single unified Gen6 family (3 converged engines, nested 8.0M / 18.5M / 32.0M tiers, 10 orthogonal causal branch switches)",
        ha="center",
        fontsize=9.2,
        color=PAL["muted"],
    )

    # ---- LEFT PANEL: E5-0B ----
    lx, lw = 0.012, 0.435
    draw_panel_frame(
        ax,
        lx,
        0.02,
        lw,
        0.955,
        "Current Baseline: Gen5 E5-0B (7.78M Trunk + 0.15M Stage-2)",
        PAL["crimson"],
        PAL["crimson"],
        bg="#FFFDFD",
    )

    # Row 1: Raw Input Issues
    draw_box(
        ax,
        lx + 0.015,
        0.815,
        lw - 0.030,
        0.100,
        title="Pure-Observable Inputs (Audited Leakage & Artifact Risks)",
        body=(
            "• Unconditional double-saturation on 48a9e3d (caps at 9,102 PE)\n"
            "• Unsmeared FaserSD.cc:46 (0 um vs 17/580 um)  |  dbbdb51 f_late >2.5ns artifact\n"
            "• Missing pix_parent_tid in CSR  |  spec_feat[10:24] & global_feat[23:32] dead zeros"
        ),
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        title_size=8.3,
        body_size=7.2,
        ha="left",
        badge=("LEAK / BUG", PAL["crimson"], PAL["white"]),
    )

    # Row 2: 3 Isolated Encoders
    bw3 = (lw - 0.050) / 3.0
    y_enc = 0.635
    h_enc = 0.145
    draw_box(
        ax,
        lx + 0.015,
        y_enc,
        bw3,
        h_enc,
        title="Calorimeter\n(2.20M, 28.4%)",
        body="Dense Conv2d +\nPre-Mask GN bias\nNOMAD pmu_xy=0\n-> z_cal (256d)",
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.6,
        body_size=6.85,
        ha="left",
        badge=("BUG", PAL["crimson"], PAL["white"]),
    )
    draw_box(
        ax,
        lx + 0.025 + bw3,
        y_enc,
        bw3,
        h_enc,
        title="Dual-Si\n(1.86M, 24.0%)",
        body="Pointwise ACORN\n39-loop 8GeV cone\nStream-B 1D pool\n-> z_si (256d)",
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.6,
        body_size=6.85,
        ha="left",
        badge=("TRUNC", PAL["amber"], PAL["white"]),
    )
    draw_box(
        ax,
        lx + 0.035 + 2 * bw3,
        y_enc,
        bw3,
        h_enc,
        title="Spectrometer\n(0.30M, 3.8%)",
        body="0 um unsmeared\n14/24 zero cols\nNo track-muon match\n-> z_spec (256d)",
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.6,
        body_size=6.85,
        ha="left",
        badge=("LEAK", PAL["crimson"], PAL["white"]),
    )

    # Arrows input -> encoders
    for i in range(3):
        xc = lx + 0.015 + i * (bw3 + 0.010) + bw3 / 2.0
        draw_arrow(ax, (xc, 0.815), (xc, y_enc + h_enc), color=PAL["muted"], lw=1.2)

    # Row 3: 3x256d Global Bottleneck
    y_bot = 0.485
    h_bot = 0.115
    draw_box(
        ax,
        lx + 0.015,
        y_bot,
        lw - 0.030,
        h_bot,
        title="PRIMARY BOTTLENECK: 3 x 256d Global Pooled Fusion (1.07M)",
        body=(
            "Compresses 54x40 Cal + 96 Tracklets + 512 Pixels + Spec into 3 global vectors (z_cal, z_si, z_spec)\n"
            "• ZERO particle-level track-to-shower or track-to-muon spatial association\n"
            "• Explains 24.4 pp Front30 gap (30.35% vs E2-I 54.77%) & tau vs W184 charm confusion"
        ),
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        lw=2.0,
        title_size=8.4,
        body_size=7.2,
        ha="left",
        badge=("P0 BOTTLENECK", PAL["crimson"], PAL["white"]),
    )
    for i in range(3):
        xc = lx + 0.015 + i * (bw3 + 0.010) + bw3 / 2.0
        draw_arrow(ax, (xc, y_enc), (xc, y_bot + h_bot), color=PAL["crimson"], lw=1.3)

    # Row 4: MoE + Stage-1 Bugs
    y_moe = 0.340
    h_moe = 0.112
    draw_box(
        ax,
        lx + 0.015,
        y_moe,
        lw - 0.030,
        h_moe,
        title="4-Regime Dense MoE (1.58M) & Stage-1 Training (0.77M Heads)",
        body=(
            "• e2_interm slices st_h[:, :18, :] -> BLIND to 5/6 intermediate PinpointBlocks!\n"
            "• LCAG fallback labels (no pix_parent_tid) | FastMTT_4d: 1-trk, 2x pT, sym Gauss m_T\n"
            "• Dead sally_head (68k) | 10-pass / 2-pass GradCapper -> 245 evt/s (15.8% H100 VRAM)"
        ),
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=8.2,
        body_size=7.1,
        ha="left",
        badge=("BUG + SLOW", PAL["amber"], PAL["white"]),
    )
    draw_arrow(ax, (lx + lw / 2, y_bot), (lx + lw / 2, y_moe + h_moe), color=PAL["muted"], lw=1.4)

    # Row 5: Frozen Stage-2 & Broken INFERNO
    y_s2 = 0.195
    h_s2 = 0.112
    draw_box(
        ax,
        lx + 0.015,
        y_s2,
        lw - 0.030,
        h_s2,
        title="Frozen Stage-2 StratumRoutedNPHeadV3 (0.15M, L <= 2.0) & INFERNO",
        body=(
            "• 100% frozen 256d trunk saturates at 800k: s_np vs Stage-1 s_tau = +0.00 pp (r=15)\n"
            "• INFERNO has 0 shape syst, discarded 12-bin proj, wrong InBore priors, min_bin ~1e-13\n"
            "• Uncorrected r=15 Gate 2 raw = 3.45 (adj 1.73 > 1.30); eCC_charm Gate 1 = 0.062 > 0.05"
        ),
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        title_size=8.2,
        body_size=7.1,
        ha="left",
        badge=("SATURATED", PAL["crimson"], PAL["white"]),
    )
    draw_arrow(ax, (lx + lw / 2, y_moe), (lx + lw / 2, y_s2 + h_s2), color=PAL["muted"], lw=1.4)

    # Row 6: 9-Model Homogeneous Active Ensemble
    draw_box(
        ax,
        lx + 0.015,
        0.038,
        lw - 0.030,
        0.120,
        title="Deployment Audit: '13-Model Blend' = 9 Homogeneous Models",
        body=(
            "• AttnReg (2 seeds) & ZeroMHA (2 seeds) receive 0.0% weight across all 4 regimes\n"
            "• E5-0B s42/43/44 share ONE 400k pretrain trunk (n=2 indep. pretrains -> Gate 4 CV=5.80%)\n"
            "• 4-seed E5-0B alone beats 13-model blend on 6/8 r=15 metrics (T@0.1%: 9.35% vs 9.05%)\n"
            "• 1.75M (68.6%) non-Si Dev-Train bulk & 252k Pure-SSL (r=14) left completely unused"
        ),
        facecolor="#F1F5F9",
        edgecolor=PAL["muted"],
        title_color=PAL["slate"],
        title_size=8.1,
        body_size=7.1,
        ha="left",
        badge=("FACT", PAL["muted"], PAL["white"]),
    )
    draw_arrow(ax, (lx + lw / 2, y_s2), (lx + lw / 2, 0.158), color=PAL["muted"], lw=1.4)

    # ---- CENTER BRIDGE ARROW ----
    draw_arrow(
        ax,
        (lx + lw + 0.004, 0.52),
        (lx + lw + 0.044, 0.52),
        color=PAL["navy"],
        lw=3.0,
        mutation=18.0,
    )
    ax.text(
        lx + lw + 0.024,
        0.568,
        "Gen6\nRedesign",
        ha="center",
        va="center",
        fontsize=8.2,
        fontweight="bold",
        color=PAL["navy"],
    )

    # ---- RIGHT PANEL: PinpointGen6UnifiedNet ----
    rx, rw = 0.495, 0.493
    draw_panel_frame(
        ax,
        rx,
        0.02,
        rw,
        0.955,
        "Proposed Single Strong Family: PinpointGen6UnifiedNet (3 Converged Engines)",
        PAL["navy"],
        PAL["navy"],
        bg="#FAFCFE",
    )

    # Layer 0: Gen6-P0 + DiffDigit
    draw_box(
        ax,
        rx + 0.015,
        0.822,
        rw - 0.030,
        0.094,
        title="Layer 0: Gen6-P0 Clean Physics + DifferentiablePinpointDigitizer (Core-P0 / P6)",
        body=(
            "• Provenance Single-Sat Guard | Real 17/580 um SCT Smear + 0.1 mm Dedup | True 3D (px,py,pz)\n"
            "• Renyi 3rd-PE Time (kills f_late) | >0.24 MIP Dark-Safe Pre-Gate (16,489 PixDark safe) | Asym e/h Birks\n"
            "• Exports pix_parent_tid & Sophon-44 labels (r<=14) | GPU CSR Scatter + 8-Bucket Static Shapes"
        ),
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        title_size=8.3,
        body_size=7.1,
        ha="left",
        badge=("MANDATORY P0", PAL["green"], PAL["white"]),
    )

    # Engine 1: Particle-Level Hierarchy
    draw_box(
        ax,
        rx + 0.015,
        0.565,
        rw - 0.030,
        0.228,
        title="Engine 1: Particle-Level Association & Decay Hierarchy (P2 + C-1 + C-2 + Beyond-1/2/3)",
        body=(
            "1. Sub-Detector Encoders (bf16): Dark-Gated Projective-Hilbert PTv3 (Si) | 54-st MaskedRMSNorm Cal\n"
            "   (<=64 3D subclusters; opt. Transport-Hydra) | 10-feat Clean Spectrometer (0 dead zeros)\n"
            "2. Differentiable Vertices (fp32/FP64): MaskFormer (48 trk + 8 vtx/kink slots: 1 PV, 4 SV, 2 1p-Kink, 1 W)\n"
            "   -> Brem-Moliere-KalmanNet (opt.) -> IEEE-FP64 Forward-Regularized NDIVE-Billoir (3x3 Cholesky)\n"
            "3. MCS-HGPF-UOT (fp32): Highland-MCS cone + 5-step Log-Sinkhorn w/ dustbin -> <=64 energy-conserving\n"
            "   particle tokens (explicit charged E/p + neutral pi0/gamma eta_neu + muon) | opt. M3-VarJEPA Surprise\n"
            "4. TopoDecayReasoner: Single-pass FP64 64x64 DCA -> MIParT (opt. Broken-Cl(1,3)-GATr) + Ultrametric\n"
            "   True-LCAG + 7-Node Topographs + CleanFastMTT-v2 (opt. 5D TauShell-FMPE) + [z_iso || z_bulk || z_kin]"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        lw=1.7,
        title_size=8.3,
        body_size=7.05,
        ha="left",
        badge=("ENGINE 1", PAL["teal"], PAL["white"]),
    )
    draw_arrow(ax, (rx + rw / 2, 0.822), (rx + rw / 2, 0.793), color=PAL["navy"], lw=1.5)

    # Engine 2 & Engine 3 side-by-side
    ew = (rw - 0.042) / 2.0
    y_e23 = 0.315
    h_e23 = 0.220
    draw_box(
        ax,
        rx + 0.015,
        y_e23,
        ew,
        h_e23,
        title="Engine 2: Scaling & Optimization\n(P4 + D-1 + P1 Pretraining)",
        body=(
            "• Observable-FiLM x 2-Layer 3-Cluster\n"
            "  Task-PLE (Cls | Vtx | Kin-Topo)\n"
            "• Single-backward O(1) Primary-\n"
            "  Floored EMA-FAMO (kills GradCapper)\n"
            "• Muon(2D) + AdamW(LLRD=0.85)\n"
            "• Full 2.55M WSD (w_HT=1) -> K=5 OOF\n"
            "  RN-LA cooldown + DINOv3 Gram Anchor\n"
            "• torch.compile + T4 fix: 3.5-6.0x [Est.]"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        lw=1.6,
        title_size=8.0,
        body_size=6.95,
        ha="left",
        badge=("ENGINE 2", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        rx + 0.027 + ew,
        y_e23,
        ew,
        h_e23,
        title="Engine 3: Zero-Drift Tail & NSBI\n(D-2 + P6 Differentiable Profile)",
        body=(
            "• Frozen Stage-1 W0 -> 0.0000 drift on\n"
            "  BA4, NLL, ECE, 9/9 PV Pulls\n"
            "• Top-4 Spectral-Tail-HydraLoRA\n"
            "  (r=16, ||dW||_2<=0.25, +0.42M)\n"
            "• HT Dual-Band [0.1%, 1%] SOPA-pAUC\n"
            "• Unbinned-Profile-INFERNO-v2 driven\n"
            "  by DiffDigit JVP/paired shape tangents\n"
            "• Martingale-Tail + Support-Damped CARL"
        ),
        facecolor=PAL["purple_bg"],
        edgecolor=PAL["purple"],
        lw=1.6,
        title_size=8.0,
        body_size=6.95,
        ha="left",
        badge=("ENGINE 3", PAL["purple"], PAL["white"]),
    )
    draw_arrow(ax, (rx + 0.015 + ew / 2, 0.565), (rx + 0.015 + ew / 2, y_e23 + h_e23), color=PAL["navy"], lw=1.5)
    draw_arrow(ax, (rx + 0.027 + 1.5 * ew, 0.565), (rx + 0.027 + 1.5 * ew, y_e23 + h_e23), color=PAL["purple"], lw=1.5)
    draw_arrow(ax, (rx + 0.015 + ew, y_e23 + h_e23 * 0.5), (rx + 0.027 + ew, y_e23 + h_e23 * 0.5), color=PAL["purple"], lw=1.4)

    # Bottom Box 1: Nested Scaling Tiers
    draw_box(
        ax,
        rx + 0.015,
        0.168,
        rw - 0.030,
        0.118,
        title="Nested IsoFLOP Scaling Tiers & Truly Independent Seed Governance (M >= 4)",
        body=(
            "• Gen6-S (Iso-Param): ~8.0M (+0.32M LoRA) | (128,128,256) | ~1,100 evt/s [Est.]  |  ~4.0 GPU-h/seed\n"
            "• Gen6-M (Flagship):  ~18.5M (+0.42M LoRA) | (192,192,384) | ~750 evt/s [Est.]   |  ~5.9 GPU-h/seed\n"
            "• Gen6-L (Ceiling):   ~32.0M (+0.58M LoRA) | (256,256,512) | ~480 evt/s [Est.]   |  ~9.2 GPU-h/seed\n"
            "• Strict Gate-4 Contract: M >= 4 seeds with 100% independent pretraining trunks (distinct SHA-256) on bf16"
        ),
        facecolor=PAL["white"],
        edgecolor=PAL["navy"],
        title_size=8.1,
        body_size=7.0,
        ha="left",
        badge=("3x4 ISOFLOP", PAL["navy"], PAL["white"]),
    )
    draw_arrow(ax, (rx + rw / 2, y_e23), (rx + rw / 2, 0.286), color=PAL["navy"], lw=1.4)

    # Bottom Box 2: 10 Orthogonal Causal Branch Switches
    draw_box(
        ax,
        rx + 0.015,
        0.038,
        rw - 0.030,
        0.105,
        title="10 Orthogonal Gen6Config Causal Branch Switches (1 Switch = 1 Falsifiable Hypothesis)",
        body=(
            "Core-P0 (Mandatory) | Branch A: SuperJEPA + Pure-SSL r=14 | Branch B1: MCS-HGPF-UOT + PID-CoMM\n"
            "Branch B2: M3-VarJEPA Surprise + LUPI | Branch C1: Dark-PTv3 + MaskNDIVE | Branch C2: TopoDecay-MIParT\n"
            "Branch D1: PLE-FAMO-Muon-WSD | Branch D2: Tail-HydraLoRA + INFERNO-v2 | Beyond-1/2/3: KalmanNet / FMPE / Hydra+GATr"
        ),
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.9,
        body_size=6.85,
        ha="left",
        badge=("ZERO BLOAT", PAL["amber"], PAL["white"]),
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Hierarchical Physical Particle & Decay Flow + Exact Tensor Specs
# ---------------------------------------------------------------------------
def make_fig2(out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 9.0))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.89])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "Pinpoint-Gen6 Hierarchical Particle & Decay Reconstruction Flow with Stratified Precision Contracts",
        fontsize=13.8,
        fontweight="bold",
        color=PAL["slate"],
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        "End-to-end physical hierarchy: Raw Detector Hits -> Dark-Safe Pre-Gate -> Sub-Detector Encoders -> Tracklets/Vertices/Kinks -> "
        "MCS-HGPF-UOT (<=64 Particles) -> True-LCAG & Topographs -> Anti-Drowning Readout",
        ha="center",
        fontsize=9.0,
        color=PAL["muted"],
    )

    # Precision legend strip at top
    leg_items = [
        ("bf16 Tensor-Core Trunk", PAL["navy_bg"], PAL["navy"]),
        ("fp32 Physics / Sinkhorn / Kinematics", PAL["teal_bg"], PAL["teal"]),
        ("IEEE-FP64 Geometry / Cholesky / Skew-DCA", PAL["amber_bg"], PAL["amber"]),
        ("Zero-Truth Inference Contract (Gate-A = 0.0)", PAL["green_bg"], PAL["green"]),
        ("Optional Beyond-5 Causal Branch", PAL["purple_bg"], PAL["purple"]),
    ]
    lx_cur = 0.025
    for txt, bg, col in leg_items:
        w_l = 0.016 + len(txt) * 0.00445
        draw_box(
            ax,
            lx_cur,
            0.935,
            w_l,
            0.044,
            title=txt,
            facecolor=bg,
            edgecolor=col,
            lw=1.2,
            title_size=7.3,
            rounding=0.008,
        )
        lx_cur += w_l + 0.012

    # --- ROW 1 (Top Row: Stage 0 -> Stage I -> Stage II) ---
    # Stage 0: Inputs & Dark-Safe Pre-Gate
    s0_x, s0_y, s0_w, s0_h = 0.015, 0.530, 0.235, 0.382
    draw_panel_frame(ax, s0_x, s0_y, s0_w, s0_h, "Stage 0: Pure-Obs Inputs & Pre-Gate", PAL["green"], PAL["green"])
    draw_box(
        ax,
        s0_x + 0.010,
        0.752,
        s0_w - 0.020,
        0.104,
        title="Silicon Pixel Clusters (15 Planes)",
        body="pix_xyz_mm: (B, L_p<=4096, 3) [mm]\npix_edep_mip [MIP], n_pix, plane [0..14]\nDark-Safe Key: edep>0.24 MIP || n_pix>=2",
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s0_x + 0.010,
        0.636,
        s0_w - 0.020,
        0.102,
        title="Scintillator Bars (54 Causal Stations)",
        body="scint_bars_csr -> GPU scatter:\nscint_pe_grid: (B, 2, 54, 40) [0..14400 PE]\nSingle-Sat Guard + Renyi 3rd-PE time [ns]",
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s0_x + 0.010,
        0.540,
        s0_w - 0.020,
        0.084,
        title="Smeared Spectrometer + Routing",
        body="spec_hits: (B,32,6) [mm,rad] (0.58/0.017mm)\nspec_feat_clean: (B,10) | o_route: (B,8)",
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )

    # Stage I: Sub-Detector Encoders
    s1_x, s1_y, s1_w, s1_h = 0.275, 0.530, 0.270, 0.382
    draw_panel_frame(ax, s1_x, s1_y, s1_w, s1_h, "Stage I: Sub-Detector Encoders", PAL["navy"], PAL["navy"])
    draw_box(
        ax,
        s1_x + 0.010,
        0.752,
        s1_w - 0.020,
        0.104,
        title="Active-Si Projective-Hilbert PTv3",
        body="Coincidence-gated (ScintOnly = 0 FLOPs)\nF_si: (N_act, L_p, d_si) [bf16]\ng_dark: (N_act, L_p) in (0,1) [fp32]",
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("bf16", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        s1_x + 0.010,
        0.636,
        s1_w - 0.020,
        0.102,
        title="54-Station Cal + MaskedRMSNorm",
        body="Clean DAMPEDesat + Stereo-Nexus (0 air bias)\nV_cal: (B,<=64,d_c) [bf16], E_hat_sub [MeV]\nst_h: (B,54,d_c) | Opt: Transport-Hydra (X0/lam)",
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("bf16/fp32", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        s1_x + 0.010,
        0.540,
        s1_w - 0.020,
        0.084,
        title="Clean Spectrometer Encoder",
        body="True 3D (pmu_x, pmu_y, pmu_z) + q/p + cov\nV_spec: (B, <=8, d_sp) [bf16]",
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("bf16", PAL["navy"], PAL["white"]),
    )

    for yy in [0.804, 0.687, 0.582]:
        draw_arrow(ax, (s0_x + s0_w, yy), (s1_x, yy), color=PAL["navy"], lw=1.4)

    # Stage II: Differentiable Tracklets, Kinks & Vertices
    s2_x, s2_y, s2_w, s2_h = 0.570, 0.530, 0.415, 0.382
    draw_panel_frame(ax, s2_x, s2_y, s2_w, s2_h, "Stage II: Tracklets, 1-Prong Kinks & Implicit FP64 Vertices", PAL["amber"], PAL["amber"])
    draw_box(
        ax,
        s2_x + 0.012,
        0.752,
        s2_w - 0.024,
        0.104,
        title="MaskFormer Tracklet & 8-Slot Vertex/Kink Decoder (Branch C1)",
        body=(
            "• 48 Soft Track Slots + Dark Sink -> T_si: (N_act, 48, d_si) [bf16], trk_state_0: (N_act, 48, 5) [fp32]\n"
            "• 8 Semantic Vertex/Kink Slots: [1 PV | 4 Heavy-Flavour SV | 2 1-Prong Kink | 1 W-Interaction]"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.9,
        body_size=6.85,
        ha="left",
        badge=("bf16/fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s2_x + 0.012,
        0.638,
        0.192,
        0.098,
        title="Brem-Moliere-KalmanNet\n(Beyond-1 / Clean Highland)",
        body="4-mode jump-diffusion\n(2.85 X0/step W-target)\np_kalman [GeV], kink_log_bf",
        facecolor=PAL["purple_bg"],
        edgecolor=PAL["purple"],
        title_size=7.4,
        body_size=6.65,
        ha="left",
        badge=("fp32/64", PAL["purple"], PAL["white"]),
    )
    draw_box(
        ax,
        s2_x + 0.214,
        0.638,
        0.189,
        0.098,
        title="Forward-Reg. NDIVE\nBilloir + Plane-Z",
        body="Implicit diff 3x3 Cholesky\n+ W-plate prior Lambda_0\nv_hat_k (B,8,3) [mm]",
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.4,
        body_size=6.65,
        ha="left",
        badge=("FP64", PAL["amber"], PAL["white"]),
    )
    draw_box(
        ax,
        s2_x + 0.012,
        0.540,
        s2_w - 0.024,
        0.084,
        title="Geometry Outputs Propagated Downstream (Zero Hard Pruning)",
        body="v_hat_k: (B,8,3) [mm] | C_hat_k: (B,8,3,3) [mm^2] | Flight Significance S_L: (B,8) | trk_cov_0: (N_act,48,4,4) [FP64]",
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.7,
        body_size=6.8,
        ha="left",
        badge=("IEEE-FP64", PAL["amber"], PAL["white"]),
    )
    draw_arrow(ax, (s1_x + s1_w, 0.804), (s2_x, 0.804), color=PAL["teal"], lw=1.6, label="F_si", label_offset=(0, 0.016))
    draw_arrow(ax, (s2_x + 0.11, 0.752), (s2_x + 0.11, 0.736), color=PAL["purple"], lw=1.3)
    draw_arrow(ax, (s2_x + 0.204, 0.687), (s2_x + 0.214, 0.687), color=PAL["amber"], lw=1.3)
    draw_arrow(ax, (s2_x + 0.308, 0.638), (s2_x + 0.308, 0.624), color=PAL["amber"], lw=1.3)

    # --- ROW 2 (Bottom Row: Stage III -> Stage IV -> Stage V) ---
    # Stage III: MCS-HGPF-UOT Particle Association
    s3_x, s3_y, s3_w, s3_h = 0.015, 0.032, 0.315, 0.415
    draw_panel_frame(ax, s3_x, s3_y, s3_w, s3_h, "Stage III: MCS-HGPF-UOT Association", PAL["teal"], PAL["teal"])
    draw_box(
        ax,
        s3_x + 0.012,
        0.285,
        s3_w - 0.024,
        0.106,
        title="Highland-MCS Cone + Magnetic Extrapolation",
        body=(
            "Inputs: <=48 Si Tracks + <=64 Cal Subclusters + <=8 Spec Hits\n"
            "Physics Bias: -log(1 + d_MCS^2) & magnetic bore d_mag^2\n"
            "Runs under @autocast(enabled=False) for log stability"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s3_x + 0.012,
        0.162,
        s3_w - 0.024,
        0.106,
        title="5-Step Log-Sinkhorn Row-Stochastic HGPF",
        body=(
            "Incidence matrix I_ve: (B, <=120, 65) [64 slots + dustbin]\n"
            "Strict Energy Conservation: sum_e I_ve === 1.0 per bar\n"
            "Outputs <=64 Unified Particle Tokens: Z_part (B,64,d_f),\n"
            "part_p4_gev (B,64,4) [GeV], explicit neutral pi0/gamma eta_neu"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        lw=1.6,
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s3_x + 0.012,
        0.045,
        s3_w - 0.024,
        0.098,
        title="Optional Branch B2: M3-VarJEPA Surprise & LUPI",
        body=(
            "3-mode heteroscedastic world model (Si <-> Cal <-> Spec)\n"
            "-> 8D H_null escape-neutrino surprise_vec: (B, 8) [fp32]\n"
            "-> Front30 (Si+Cal) -> ScintOnly (Cal-Only) distillation"
        ),
        facecolor=PAL["purple_bg"],
        edgecolor=PAL["purple"],
        title_size=7.6,
        body_size=6.7,
        ha="left",
        badge=("OPT B2", PAL["purple"], PAL["white"]),
    )
    draw_arrow(ax, (s3_x + s3_w / 2, 0.285), (s3_x + s3_w / 2, 0.268), color=PAL["teal"], lw=1.4)
    draw_arrow(ax, (s3_x + s3_w / 2, 0.162), (s3_x + s3_w / 2, 0.143), color=PAL["purple"], lw=1.2, ls="--")

    # Clean orthogonal bus routing in the horizontal channel (y in [0.447, 0.530]) — zero frame grazing!
    # Cal + Spec -> Stage III
    ax.plot([0.335, 0.335, 0.175], [0.530, 0.498, 0.498], color=PAL["navy"], lw=1.5, zorder=4)
    draw_arrow(ax, (0.175, 0.498), (0.175, 0.447), color=PAL["navy"], lw=1.5)
    ax.text(
        0.255,
        0.500,
        "V_cal, V_spec",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=PAL["navy"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["white"], edgecolor=PAL["navy"], lw=0.7),
        zorder=5,
    )
    # Stage II -> Stage III
    ax.plot([0.640, 0.640, 0.280], [0.530, 0.474, 0.474], color=PAL["amber"], lw=1.6, zorder=4)
    draw_arrow(ax, (0.280, 0.474), (0.280, 0.447), color=PAL["amber"], lw=1.6)
    ax.text(
        0.470,
        0.474,
        "T_si, v_hat_k, C_hat_k, S_L",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
        color=PAL["amber"],
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["white"], edgecolor=PAL["amber"], lw=0.7),
        zorder=5,
    )

    # Stage IV: Decay Graph & Clean Kinematics
    s4_x, s4_y, s4_w, s4_h = 0.355, 0.032, 0.330, 0.415
    draw_panel_frame(ax, s4_x, s4_y, s4_w, s4_h, "Stage IV: Decay Graph & Clean Kinematics", PAL["navy"], PAL["navy"])
    draw_box(
        ax,
        s4_x + 0.012,
        0.285,
        s4_w - 0.024,
        0.106,
        title="Single-Pass FP64 64x64 Skew-DCA + MIParT",
        body=(
            "Computes 64x64 pairwise skew-DCA once (-78% geom FLOPs)\n"
            "High-dim edge interaction attention (Branch C2)\n"
            "Opt. Beyond-3: Light-Cone FP32 Broken-Cl(1,3)-Plucker-GATr"
        ),
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("FP64+bf16", PAL["amber"], PAL["white"]),
    )
    draw_box(
        ax,
        s4_x + 0.012,
        0.162,
        s4_w - 0.024,
        0.106,
        title="Ultrametric True-LCAG & 7-Node Topographs",
        body=(
            "true_lcag_logits: (B,64,64,7) [trained w/ pix_parent_tid]\n"
            "Differentiable ultrametric triangle penalty R_ultra\n"
            "7 Latent Mother Nodes: PV-had, l-prim, tau, D1, D2, gam, W\n"
            "topograph_probs: (B, 64, 7) [fp32]"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        s4_x + 0.012,
        0.045,
        s4_w - 0.024,
        0.098,
        title="CleanFastMTT-v2 + 3D NOMAD (+ Opt. FMPE)",
        body=(
            "Multi-prong vis sum, ZERO double-count, asym Jacobian m_T\n"
            "fastmtt_v2_feat: (B, 8) [fp32] + true 3D cos(phi_lH)\n"
            "Opt. Beyond-2: 5D TauShell-FMPE (OT-CFM 6-step/1-step)"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.7,
        body_size=6.75,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_arrow(ax, (s3_x + s3_w, 0.215), (s4_x, 0.338), color=PAL["teal"], lw=1.6, label="<=64\nPart.", label_offset=(0, 0.028))
    draw_arrow(ax, (s4_x + s4_w / 2, 0.285), (s4_x + s4_w / 2, 0.268), color=PAL["navy"], lw=1.4)
    draw_arrow(ax, (s4_x + s4_w / 2, 0.162), (s4_x + s4_w / 2, 0.143), color=PAL["teal"], lw=1.4)

    # Stage V: Anti-Drowning Readout & Task-PLE
    s5_x, s5_y, s5_w, s5_h = 0.710, 0.032, 0.275, 0.415
    draw_panel_frame(ax, s5_x, s5_y, s5_w, s5_h, "Stage V: Anti-Drowning Readout", PAL["green"], PAL["green"])
    draw_box(
        ax,
        s5_x + 0.012,
        0.285,
        s5_w - 0.024,
        0.106,
        title="Orthogonal Subspace Readout",
        body=(
            "[z_iso || z_bulk || z_kin] (B, d_f)\n"
            "Prevents DIS hadronic shower from\n"
            "drowning 1-prong tau/lepton signal\n"
            "Penalty: ||P_iso P_bulk^T||_F^2"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        s5_x + 0.012,
        0.162,
        s5_w - 0.024,
        0.106,
        title="Observable-FiLM x 3-Cluster PLE",
        body=(
            "2-Layer Progressive Layered Extraction:\n"
            "• Shared + Cls (Flavour/Charm/Tau)\n"
            "• Vtx (PV/SV/Kink) | Kin-Topo (E/LCAG)\n"
            "• Modulated by o_route (all 54 stations!)"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        s5_x + 0.012,
        0.045,
        s5_w - 0.024,
        0.098,
        title="Calibrated Main + Tail Outputs",
        body=(
            "Main (W0): logits7(B,7), probs4(B,4),\n"
            "  v_pv_mm(B,3), scale_pv(B,3), s_tau(B,)\n"
            "Tail Bypass: s_np(B,) -> Unbinned NSBI"
        ),
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        lw=1.6,
        title_size=7.8,
        body_size=6.8,
        ha="left",
        badge=("fp32", PAL["green"], PAL["white"]),
    )
    draw_arrow(ax, (s4_x + s4_w, 0.215), (s5_x, 0.338), color=PAL["navy"], lw=1.6)
    draw_arrow(ax, (s4_x + s4_w, 0.094), (s5_x, 0.312), color=PAL["teal"], lw=1.3, rad=-0.10)
    draw_arrow(ax, (s5_x + s5_w / 2, 0.285), (s5_x + s5_w / 2, 0.268), color=PAL["teal"], lw=1.4)
    draw_arrow(ax, (s5_x + s5_w / 2, 0.162), (s5_x + s5_w / 2, 0.143), color=PAL["green"], lw=1.4)

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Three-Phase Training Lifecycle & Zero-Drift Tail Adaptation
# ---------------------------------------------------------------------------
def make_fig3(out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 9.0))
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.89])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        "Pinpoint-Gen6 Three-Phase Training Protocol, Gradient Boundaries & Zero-Drift Tail Adaptation",
        fontsize=13.8,
        fontweight="bold",
        color=PAL["slate"],
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        "Strict causal isolation across phases: Teacher-Free Hybrid Pretraining -> Full-2.55M WSD + K=5 OOF RN-LA -> "
        "Frozen W0 (0.0000 main-head drift) + Spectral-Tail-HydraLoRA + DiffDigit Unbinned-Profile-INFERNO-v2",
        ha="center",
        fontsize=9.0,
        color=PAL["muted"],
    )

    col_w = 0.296
    gap = 0.041
    c0_x = 0.015
    c1_x = c0_x + col_w + gap
    c2_x = c1_x + col_w + gap
    py, ph = 0.035, 0.925

    # ---- COLUMN 1: Phase-0C ----
    draw_panel_frame(ax, c0_x, py, col_w, ph, "Phase-0C: Teacher-Free Hybrid Pretraining", PAL["purple"], PAL["purple"])
    draw_box(
        ax,
        c0_x + 0.012,
        0.775,
        col_w - 0.024,
        0.120,
        title="Dual-Pool Mixed Batch (B = 256)",
        body=(
            "• 192 Labeled MC: Gen6-Train (r in 0..9)\n"
            "• 64 Unlabeled: Gen6-Pure-SSL (r == 14, 252k,\n"
            "  0 truth cols; 3x Front30/Interm150 oversample)\n"
            "• M >= 4 truly independent seeds (distinct SHA)"
        ),
        facecolor=PAL["purple_bg"],
        edgecolor=PAL["purple"],
        title_size=8.0,
        body_size=6.9,
        ha="left",
    )
    draw_box(
        ax,
        c0_x + 0.012,
        0.625,
        col_w - 0.024,
        0.125,
        title="Zero-Leakage Online Masking Contract",
        body=(
            "• Mask 1-2 active Si planes (N_pl >= 4) & 4-8\n"
            "  contiguous Cal stations (N_st >= 6)\n"
            "• Recompute v_anchor & o_route strictly on\n"
            "  VISIBLE hits only (test_mask_invariance = 0.0)\n"
            "• Sonata relative coords block 3D shortcuts"
        ),
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        title_size=8.0,
        body_size=6.9,
        ha="left",
        badge=("MASK-SAFE", PAL["green"], PAL["white"]),
    )
    draw_box(
        ax,
        c0_x + 0.012,
        0.340,
        col_w - 0.024,
        0.258,
        title="Unified Single-Backward Pretraining Loss",
        body=(
            "L_Phase0C = Labeled Branch (m_lab = 1):\n"
            "  + L_phys-rel + 0.40 L_Sophon-44 (44 decay sigs)\n"
            "  + 0.25 L_UOT-PF (particle-flow supervision)\n"
            "\n"
            "Self-Supervised Branch (MC + Pure-SSL r=14):\n"
            "  + w_tail * (L_JEPA + 0.25 L_Tobit [14.4k PE])\n"
            "  + 0.50 L_PID-CoMM ([Shared || Unique] R+U+S)\n"
            "  + 0.20 I_si * L_LUPI (Front30 -> ScintOnly)\n"
            "  + 0.08 L_SIGReg^regime (O(D) Epps-Pulley)\n"
            "NO EMA teacher  |  NO stop-grad collapse!"
        ),
        facecolor=PAL["white"],
        edgecolor=PAL["purple"],
        title_size=8.0,
        body_size=6.85,
        ha="left",
    )
    draw_box(
        ax,
        c0_x + 0.012,
        0.195,
        col_w - 0.024,
        0.115,
        title="Pretrained Trunk Checkpoint: theta_pre",
        body=(
            "• Strip all pretraining-only heads\n"
            "• All modules pretrained (Si + Cal + Spec +\n"
            "  Micro-Vertex -> fixes Stage 328 J1 failure!)"
        ),
        facecolor=PAL["purple_bg"],
        edgecolor=PAL["purple"],
        title_size=8.0,
        body_size=6.9,
        ha="left",
    )
    draw_box(
        ax,
        c0_x + 0.012,
        0.055,
        col_w - 0.024,
        0.110,
        title="FROZEN Copy: DINOv3 Physics-Gram Teacher",
        body=(
            "STOP-GRADIENT WALL: theta_pre frozen forever\n"
            "Anchors pairwise track/station Gram matrices\n"
            "in Phase-1 to prevent local topology forgetting"
        ),
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        ls="--",
        lw=1.7,
        title_size=7.9,
        body_size=6.85,
        ha="left",
        badge=("STOP-GRAD", PAL["crimson"], PAL["white"]),
    )
    for y0, y1 in [(0.775, 0.750), (0.625, 0.598), (0.340, 0.310), (0.195, 0.165)]:
        draw_arrow(ax, (c0_x + col_w / 2, y0), (c0_x + col_w / 2, y1), color=PAL["purple"], lw=1.4)

    # ---- COLUMN 2: Phase-1 ----
    draw_panel_frame(ax, c1_x, py, col_w, ph, "Phase-1: Full-2.55M WSD + K=5 OOF RN-LA", PAL["navy"], PAL["navy"])
    draw_box(
        ax,
        c1_x + 0.012,
        0.775,
        col_w - 0.024,
        0.120,
        title="Stage 1A: Warmup (5%) + Stable (75%)",
        body=(
            "• Stream FULL Gen6-Train: 2,547,939 events x 5 ep\n"
            "• Exact w_HT == 1.0, rn_log_u7 == 0.0\n"
            "• Kish N_eff = 2.55M (9.5x over Gen5 800k!)\n"
            "• Reusable stable checkpoint for multi-branch WSD"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        title_size=8.0,
        body_size=6.9,
        ha="left",
        badge=("w_HT = 1.0", PAL["navy"], PAL["white"]),
    )
    draw_box(
        ax,
        c1_x + 0.012,
        0.615,
        col_w - 0.024,
        0.132,
        title="Stage 1B: Cooldown (20%) + K=5 OOF RN-LA",
        body=(
            "• Switch to K=5 chunk-modulo OOF 800k boundary\n"
            "  pool (0.0% in-sample overlap -> fixes -12.1% bias)\n"
            "• Exact piecewise RN-LA offset delta_b(x) preserves\n"
            "  unbiased Bayes posterior fixed point\n"
            "• Decay LR to 0.02*lr + final 15% Physics-SAM"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        title_size=8.0,
        body_size=6.85,
        ha="left",
        badge=("0% OOF BIAS", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        c1_x + 0.012,
        0.340,
        col_w - 0.024,
        0.248,
        title="Single-Backward O(1) FAMO + Gram Anchor",
        body=(
            "L_Phase1(theta) = sum_{k=0..3} [w_k / L_bar_k] * L_k\n"
            "                + lambda_gram(t) * L_Gram(F, F_pre)\n"
            "\n"
            "• L_0: Primary RN-LA (hard floor w_0 >= 0.45)\n"
            "• L_1: NDIVE Student-t PV/SV/Kink (no ep<3 jump)\n"
            "• L_2: Cal Desat + 3D NOMAD Kinematics\n"
            "• L_3: Ultrametric True-LCAG + Ortho [z_iso||z_bulk]\n"
            "Optimizer: Muon (2D hidden) + AdamW (1D/LLRD=0.85)\n"
            "Eliminates 10-pass & 2-pass GradCapper (3.5-6x!)"
        ),
        facecolor=PAL["white"],
        edgecolor=PAL["navy"],
        title_size=8.0,
        body_size=6.85,
        ha="left",
    )
    draw_box(
        ax,
        c1_x + 0.012,
        0.175,
        col_w - 0.024,
        0.135,
        title="Stage-1 Converged Backbone: W0",
        body=(
            "• Calibrated Main Predictions Locked Here:\n"
            "  logits7, probs4 (ECE), BA4, v_pv_mm, scale_pv\n"
            "  (9/9 EB PV Pulls), v_sv_mm, s_tau (Head-A)\n"
            "• Zero dead sally_head | Zero TF32 tail jitter"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        lw=1.6,
        title_size=8.0,
        body_size=6.9,
        ha="left",
    )
    draw_box(
        ax,
        c1_x + 0.012,
        0.055,
        col_w - 0.024,
        0.095,
        title="HARD FREEZE WALL BEFORE PHASE-2",
        body="requires_grad = False on 100% of W0!\nOne-time pre-cache of (H^(L0)(x^0), H^(L0)(x^(+-k))) under no_grad()",
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        ls="--",
        lw=2.0,
        title_size=8.0,
        body_size=7.0,
        ha="center",
        badge=("FROZEN W0", PAL["crimson"], PAL["white"]),
    )
    for y0, y1 in [(0.775, 0.747), (0.615, 0.588), (0.340, 0.310), (0.175, 0.150)]:
        draw_arrow(ax, (c1_x + col_w / 2, y0), (c1_x + col_w / 2, y1), color=PAL["navy"], lw=1.4)

    # Arrows Phase-0C -> Phase-1
    draw_arrow(ax, (c0_x + col_w, 0.255), (c1_x, 0.835), color=PAL["purple"], lw=1.6, rad=-0.12, label="Init\ntheta_pre", label_offset=(0.0, 0.05))
    draw_arrow(ax, (c0_x + col_w, 0.110), (c1_x, 0.425), color=PAL["crimson"], lw=1.4, ls="--", rad=0.14, label="Gram\nRef", label_offset=(0.0, -0.02))

    # ---- COLUMN 3: Phase-2 ----
    draw_panel_frame(ax, c2_x, py, col_w, ph, "Phase-2: Zero-Drift Tail & Profile-INFERNO", PAL["green"], PAL["green"])
    draw_box(
        ax,
        c2_x + 0.012,
        0.765,
        col_w - 0.024,
        0.130,
        title="Main Path (W0 Frozen): 0.0000 Drift Guarantee",
        body=(
            "• Direct forward through frozen W0 ->\n"
            "  probs4, BA4, NLL, ECE, non-tau BA3, 9/9 PV Pulls\n"
            "• MATHEMATICALLY IDENTICAL to Stage-1:\n"
            "  Delta(Main Metrics) === 0.0000 by construction!"
        ),
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        lw=1.8,
        title_size=8.0,
        body_size=6.9,
        ha="left",
        badge=("0.0000 DRIFT", PAL["green"], PAL["white"]),
    )
    draw_box(
        ax,
        c2_x + 0.012,
        0.595,
        col_w - 0.024,
        0.142,
        title="Top-4 Spectral-Tail-HydraLoRA Bypass (+0.42M)",
        body=(
            "• Attached ONLY to top 4 cross-modal/readout layers\n"
            "• Shared A + 4-regime B_m (r=16, zero-init B_m=0\n"
            "  so step-0 s_np === s_tau Head-A: 100% safe)\n"
            "• Spectral Norm Cap: ||Delta W_r||_2 <= 0.25\n"
            "• Breaks frozen 256d +0.00 pp saturation ceiling!"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        lw=1.6,
        title_size=8.0,
        body_size=6.85,
        ha="left",
        badge=("||dW||<=0.25", PAL["teal"], PAL["white"]),
    )
    draw_box(
        ax,
        c2_x + 0.012,
        0.320,
        col_w - 0.024,
        0.248,
        title="Tail & Differentiable Profile Fisher Objective",
        body=(
            "L_Phase2(phi) = L_SOPA-pAUC^[0.1%, 1%] (HT unbiased)\n"
            "              + lambda_inf * L_Unbinned-INFERNO-v2\n"
            "              + lambda_mart * R_Martingale-Tail\n"
            "              + lambda_kl * L_KL(g_phi || s_tau)\n"
            "\n"
            "• DiffDigit provides exact JVP / paired +-1 sigma\n"
            "  physical shape tangents (Birks, SCT, PixDark)\n"
            "• Unbiased EMA-inverse Fisher gradient + prior I_P\n"
            "  STRICTLY on nuisance block -> I_prof <= I_stat\n"
            "• Zero empty bins (fixes E5-0B 1e-13 collapse!)"
        ),
        facecolor=PAL["white"],
        edgecolor=PAL["green"],
        title_size=8.0,
        body_size=6.85,
        ha="left",
    )
    draw_box(
        ax,
        c2_x + 0.012,
        0.168,
        col_w - 0.024,
        0.125,
        title="Downstream Calibration (Locked on Screen r=10)",
        body=(
            "• M >= 4 independent seeds -> SupportDampedBag5CARL\n"
            "• Per-bin N_eff,bin >= 25 guard + g_max_cap in [4.5, 5.5]\n"
            "• Targets strict UNADJUSTED raw Gate 1 <= 0.05 &\n"
            "  raw Gate 2 < 1.30 (no /2.0 relaxation needed)"
        ),
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        title_size=7.9,
        body_size=6.85,
        ha="left",
        badge=("RAW GATES", PAL["amber"], PAL["white"]),
    )
    draw_box(
        ax,
        c2_x + 0.012,
        0.055,
        col_w - 0.024,
        0.090,
        title="Deployment Output (Zero Truth, Gate-A = 0.0)",
        body="Asymmetric C1 Morphing + WhitenedQuadraticNSBI\n-> Unbinned 2t HL-LHC Discovery Sensitivity Z0_sys,2t",
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        lw=1.6,
        title_size=8.0,
        body_size=7.0,
        ha="center",
    )
    draw_arrow(ax, (c2_x + col_w / 2, 0.595), (c2_x + col_w / 2, 0.568), color=PAL["teal"], lw=1.4)
    draw_arrow(ax, (c2_x + col_w / 2, 0.320), (c2_x + col_w / 2, 0.293), color=PAL["amber"], lw=1.4)
    draw_arrow(ax, (c2_x + col_w / 2, 0.168), (c2_x + col_w / 2, 0.145), color=PAL["green"], lw=1.4)

    # Arrows Phase-1 -> Phase-2
    draw_arrow(ax, (c1_x + col_w, 0.240), (c2_x, 0.825), color=PAL["green"], lw=1.6, rad=-0.10, label="Frozen\nW0", label_offset=(0.0, 0.05))
    draw_arrow(ax, (c1_x + col_w, 0.100), (c2_x, 0.665), color=PAL["crimson"], lw=1.5, ls="--", rad=0.10, label="No-Grad\nFeatures", label_offset=(0.0, -0.04))

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Empirical Scaling Evidence & Four-Stage Controlled Roadmap
# ---------------------------------------------------------------------------
def make_fig4(out_path: Path) -> None:
    fig = plt.figure(figsize=(16.5, 8.6))
    fig.suptitle(
        "Pinpoint-Gen6 Empirical Scaling Evidence (Gen5 Measured) & Controlled Four-Stage Experimental Roadmap",
        fontsize=13.6,
        fontweight="bold",
        color=PAL["slate"],
        y=0.972,
    )
    fig.text(
        0.5,
        0.935,
        "Panel A: Code- & log-verified Gen5 RN-LA scaling + Front30 headroom (Gen6 target bands strictly marked as untested Hypotheses)   |   "
        "Panel B: Gate-controlled 4-stage ladder (~254 GPU-h) & Data Seal Charter",
        ha="center",
        fontsize=8.9,
        color=PAL["muted"],
    )

    # ---- PANEL A1 (Top Left): Clean RN-LA Scaling Curve ----
    ax1 = fig.add_axes([0.055, 0.515, 0.415, 0.365])
    # Verified Dev-Val r=11 measurements (same 7.78M Unified architecture, RN-LA)
    n_train = np.array([200.0, 400.0, 800.0])  # thousands
    t1_mean = np.array([10.42, 14.17, 18.11])
    t1_err = np.array([0.23, 0.92, 0.68])

    ax1.errorbar(
        n_train,
        t1_mean,
        yerr=t1_err,
        fmt="-o",
        color=PAL["navy"],
        linewidth=2.2,
        markersize=7.0,
        capsize=4,
        label="Gen5 Unified 7.78M RN-LA (Scratch, Dev-Val)",
        zorder=5,
    )
    # E5-0B 800k measured point (4-seed mean 20.53%, note n=2 indep pretrains)
    ax1.scatter(
        [800.0],
        [20.53],
        marker="D",
        s=75,
        color=PAL["green"],
        edgecolor=PAL["slate"],
        linewidth=0.8,
        zorder=6,
        label="E5-0B 800k (+Phase-0B, 4-seed mean: 20.53%*)",
    )
    # Stage 337 r=15 blind ensemble point
    ax1.scatter(
        [800.0],
        [21.41],
        marker="*",
        s=130,
        color=PAL["amber"],
        edgecolor=PAL["slate"],
        linewidth=0.7,
        zorder=7,
        label="S337 r=15 Blind Ensemble (9 active models: 21.41%)",
    )

    # Untested Gen6 target regime (strictly shaded & labeled Hypothesis, NO fabricated data points!)
    x_fut = np.array([800.0, 1600.0, 2550.0])
    y_lo = np.array([20.53, 22.8, 24.5])
    y_hi = np.array([21.41, 25.0, 27.5])
    ax1.fill_between(
        x_fut,
        y_lo,
        y_hi,
        color=PAL["teal"],
        alpha=0.14,
        zorder=2,
        label="Untested Gen6 Target Band [Hypothesis — NOT Measured]",
    )
    ax1.plot(x_fut, 0.5 * (y_lo + y_hi), "--", color=PAL["teal"], lw=1.4, alpha=0.85, zorder=3)
    ax1.axvline(800.0, color=PAL["muted"], linestyle=":", linewidth=1.1, zorder=2)
    ax1.axvspan(800.0, 2750.0, color="#F1F5F9", alpha=0.55, zorder=1)

    # Annotations for measured points
    ax1.annotate("10.42%\n(Kish 67k)", (200, 10.42), xytext=(185, 13.0), fontsize=7.4, fontweight="bold", color=PAL["navy"], ha="center")
    ax1.annotate("14.17%\n(+3.75 pp)", (400, 14.17), xytext=(405, 11.1), fontsize=7.4, fontweight="bold", color=PAL["navy"], ha="center")
    ax1.annotate("18.11%\n(+3.94 pp)", (800, 18.11), xytext=(860, 14.5), fontsize=7.4, fontweight="bold", color=PAL["navy"], ha="center", arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.9, shrinkA=2, shrinkB=4))
    ax1.annotate(
        "1.75M Unused Non-Si Bulk\n(Full 2.55M -> 9.5x Kish N_eff,\nw_HT = 1.0, +252k Pure-SSL)",
        xy=(1950, 25.0),
        xytext=(1820, 14.8),
        fontsize=7.2,
        color=PAL["teal"],
        fontweight="bold",
        ha="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor=PAL["white"], edgecolor=PAL["teal"], lw=1.0),
        arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=1.2),
    )

    ax1.set_xscale("log")
    ax1.set_xticks([200, 400, 800, 1600, 2550])
    ax1.set_xticklabels(["200k", "400k", "800k\n(Gen5 Max)", "1.6M\n(OOF)", "2.55M\n(Full Train)"], fontsize=8.0)
    ax1.set_xlim(155, 2900)
    ax1.set_ylim(8.5, 29.8)
    ax1.set_ylabel("Full-Target Tau TPR @ 1% FPR [%]", fontsize=8.8, fontweight="bold")
    ax1.set_title("A1. Verified Gen5 Clean RN-LA Scaling & Unexploited 1.75M Bulk Data", fontsize=9.6, fontweight="bold", color=PAL["slate"], pad=7)
    ax1.grid(True, which="major", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor=PAL["white"], framealpha=0.92)
    ax1.text(0.985, 0.03, "*E5-0B s42-44 share 400k trunk (indep. s45=20.52%); Dev-Val (r=11) blend: 21.53%", transform=ax1.transAxes, ha="right", va="bottom", fontsize=6.4, color=PAL["muted"], style="italic")

    # ---- PANEL A2 (Bottom Left): Front30 Headroom vs E2-I Ceiling ----
    ax2 = fig.add_axes([0.055, 0.085, 0.415, 0.335])
    labels = [
        "E4-B\n200k",
        "E4-E\n400k",
        "E5-Uni\n800k",
        "E5-0B\n800k",
        "S337 Blend\n(r=15)",
        "E2-I Oracle\n(Si Truth, 80k)",
    ]
    vals = [17.45, 20.19, 24.00, 28.21, 30.35, 54.77]
    colors = [PAL["navy_bg"], "#B8D4E8", "#7BAFD4", PAL["teal"], PAL["green"], PAL["amber"]]
    edges = [PAL["navy"], PAL["navy"], PAL["navy"], PAL["teal"], PAL["green"], PAL["amber"]]

    x_pos = np.arange(len(labels))
    bars = ax2.bar(x_pos, vals, width=0.58, color=colors, edgecolor=edges, linewidth=1.3, zorder=3)
    for bar, v in zip(bars, vals):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            v + 1.0,
            f"{v:.2f}%",
            ha="center",
            va="bottom",
            fontsize=7.8,
            fontweight="bold",
            color=PAL["slate"],
        )

    # Double-headed headroom annotation: 30.35% -> 54.77% = 24.42 pp
    ax2.plot([4.0, 5.0], [30.35, 30.35], ":", color=PAL["crimson"], lw=1.2)
    ax2.annotate(
        "",
        xy=(4.42, 54.77),
        xytext=(4.42, 30.35),
        arrowprops=dict(arrowstyle="<->", color=PAL["crimson"], lw=2.0),
    )
    ax2.text(
        3.12,
        43.5,
        "24.4 pp Architectural Headroom\n(100% Front30 labels already used;\nneeds MaskNDIVE + MCS-HGPF-UOT\n+ True-LCAG + Brem-KalmanNet)",
        ha="center",
        va="center",
        fontsize=7.3,
        fontweight="bold",
        color=PAL["crimson"],
        bbox=dict(boxstyle="round,pad=0.32", facecolor=PAL["crimson_bg"], edgecolor=PAL["crimson"], lw=1.1),
    )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, 63.0)
    ax2.set_ylabel("Front30_obs Tau TPR @ 1% FPR [%]", fontsize=8.6, fontweight="bold")
    ax2.set_title("A2. Verified Front30_obs Progression vs. E2-I Silicon-Truth Upper Bound", fontsize=9.6, fontweight="bold", color=PAL["slate"], pad=7)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax2.text(0.015, 0.96, "Dev-Val (r=11) blend: 29.58% (Full: 21.53%) vs S337 r=15: 30.35% (Full: 21.41%)", transform=ax2.transAxes, ha="left", va="top", fontsize=6.5, color=PAL["muted"], style="italic")

    # ---- PANEL B (Right): Four-Stage Controlled Go/No-Go Experimental Ladder ----
    axb = fig.add_axes([0.505, 0.035, 0.482, 0.875])
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)
    axb.axis("off")

    draw_panel_frame(
        axb,
        0.005,
        0.005,
        0.990,
        0.990,
        "Panel B: Controlled Four-Stage Experimental Ladder (~254 GPU-h, ~12-14 Wall Days)",
        PAL["navy"],
        PAL["navy"],
        bg="#FAFCFE",
        header_h=0.048,
        header_size=9.2,
    )

    # Stage G6-0
    draw_box(
        axb,
        0.025,
        0.790,
        0.950,
        0.138,
        title="Stage G6-0: Gen6-P0 Clean Physics Baseline & 4x GPU Speedup Stack",
        body=(
            "• Fix 6 audited bugs (48a9e3d double-sat, 17/580um SCT, e2[:18], pmu_xy, pix_parent_tid, kill f_late/sally)\n"
            "• Build StressGen6-Realistic (16,489 PixDark, asym Birks) + 4x stack (O(1) FAMO, GPU CSR, compile)\n"
            "• Establish matched-compute 8-ep & 16-ep Scratch + M=4 indep. Phase-0B baselines\n"
            "GATE G6-0: Speedup >= 3.5x (>=850 evt/s) | Gate-A == 0.0 | i.i.d. <= 1e-5 | Mask-Leak == 0.0"
        ),
        facecolor=PAL["green_bg"],
        edgecolor=PAL["green"],
        lw=1.5,
        title_size=8.1,
        body_size=6.9,
        ha="left",
        badge=("~14 GPU-h", PAL["green"], PAL["white"]),
    )

    # Stage G6-1 (8 Pilots)
    draw_box(
        axb,
        0.025,
        0.530,
        0.950,
        0.222,
        title="Stage G6-1: 8 Isolated Single-Factor Pilots on Fixed 800k (M = 3 Truly Indep. Seeds Each)",
        body=(
            "  Pilot-1 [D-1]: OrthoPLE + FAMO + Muon/WSD-SAM (~12h)  |  Pilot-2 [D-2+P6T]: Tail-HydraLoRA + INFERNO-v2 (~6h)\n"
            "  Pilot-3 [P2]:  MCS-UOT & PID-CoMM iso-param 7.8M (~14h)|  Pilot-4 [C-1/C-2/B5-1]: PTv3+MaskNDIVE / Kalman / Topo (~22h)\n"
            "  Pilot-5 [P1]:  SuperJEPA + Pure-SSL r=14 vs 16-ep (~16h)|  Pilot-6 [P3]:  M3-VarJEPA Surprise + LUPI (~9h)\n"
            "  Pilot-7 [P5]:  CleanFastMTT vs 5D TauShell-FMPE (~8h)  |  Pilot-8 [B5-2+P6D]: Transport-Hydra + Cl(1,3)-GATr (~12h)\n"
            "GATE G6-1 (Go / Pivot / Kill): Paired McNemar or DeLong p < 0.01 | Zero non-tau BA3 / PV-Pull / ECE regression\n"
            "  | Pass Iso-Param & Matched-Compute Control -> KEEP Winners ONLY; KILL Non-Performing Branches"
        ),
        facecolor=PAL["teal_bg"],
        edgecolor=PAL["teal"],
        lw=1.5,
        title_size=8.0,
        body_size=6.75,
        ha="left",
        badge=("~99 GPU-h", PAL["teal"], PAL["white"]),
    )
    draw_arrow(axb, (0.50, 0.790), (0.50, 0.752), color=PAL["green"], lw=1.8, label="PASS", label_offset=(0.065, 0.002), label_size=6.8)

    # Stage G6-2
    draw_box(
        axb,
        0.025,
        0.320,
        0.950,
        0.172,
        title="Stage G6-2: Additive Composition, OOF Bias Test & 3x4 IsoFLOP Scaling",
        body=(
            "• Additive causal composition into SINGLE PinpointGen6UnifiedNet (C0 -> C1 -> C2 -> C3; zero bloat)\n"
            "• 3-Way Sampling Test (1.6M): In-Sample Pass-1 vs K=5 OOF Pass-1 vs Full 2.55M Zero-Weight WSD\n"
            "• 3x4 IsoFLOP Matrix: {8.0M, 18.5M, 32.0M} x {400k-OOF, 800k-OOF, 1.6M-OOF, 2.55M-Full + Pure-SSL}\n"
            "• Flagship M = 4 truly independent end-to-end seeds (unified NVIDIA bf16 + IEEE-FP64 geometry)\n"
            "GATE G6-2 (Dev-Val r=11): Raw Gate 1 <= 0.05 & Raw Gate 2 < 1.30 | Indep Gate 4 CV < 4.5% | 9/9 Pulls"
        ),
        facecolor=PAL["navy_bg"],
        edgecolor=PAL["navy"],
        lw=1.5,
        title_size=8.0,
        body_size=6.85,
        ha="left",
        badge=("~125 GPU-h", PAL["navy"], PAL["white"]),
    )
    draw_arrow(axb, (0.50, 0.530), (0.50, 0.492), color=PAL["teal"], lw=1.8, label="Winners", label_offset=(0.075, 0.002), label_size=6.8)

    # Stage G6-3
    draw_box(
        axb,
        0.025,
        0.145,
        0.950,
        0.138,
        title="Stage G6-3: 48a9e3d Robustness Closure & One-Shot Blind Gen6-Holdout-Int (r = 12)",
        body=(
            "• Zero-retrain stress closure on StressGen6-Realistic & non-sealed v6_clean_v3 cross-sim probe\n"
            "• Lock all calibrators on Gen6-Screen (r=10); 2,000 Wilks + 1,000 Hermans SBC; Git + SHA-256 Freeze\n"
            "• ONE-SHOT blind unlock on clean untouched Gen6-Holdout-Int (r == 12 \\ Tune2k, 250,000 events)"
        ),
        facecolor=PAL["amber_bg"],
        edgecolor=PAL["amber"],
        lw=1.5,
        title_size=8.0,
        body_size=6.9,
        ha="left",
        badge=("~16 GPU-h", PAL["amber"], PAL["white"]),
    )
    draw_arrow(axb, (0.50, 0.320), (0.50, 0.283), color=PAL["navy"], lw=1.8, label="Freeze SHA", label_offset=(0.088, 0.002), label_size=6.8)

    # Permanent Seal Box
    draw_box(
        axb,
        0.025,
        0.022,
        0.950,
        0.095,
        title="PERMANENT DATA GOVERNANCE & SEAL CHARTER (Gen6SealAuditGuard Enforced)",
        body=(
            "• Cal-A (r=16..17) & Cut-B (r=18..19) [1,006 files, ~1.006M events]: ZERO ACCESS — reserved for final TDR/paper\n"
            "• Dev-Holdout (r=15): PERMANENTLY RETIRED (consumed in Stage 337)  |  r=13 (246k clean): Gen7 backup reserve"
        ),
        facecolor=PAL["crimson_bg"],
        edgecolor=PAL["crimson"],
        lw=1.8,
        ls="--",
        title_size=7.9,
        body_size=6.85,
        ha="left",
        badge=("0 ACCESS", PAL["crimson"], PAL["white"]),
    )
    draw_arrow(axb, (0.50, 0.145), (0.50, 0.117), color=PAL["crimson"], lw=1.5, ls="--")

    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 5: Priority #1 Full Pixel Resolution Audit & Engine 0 Architecture
# ---------------------------------------------------------------------------
def make_fig5(out_path: Path) -> None:
    fig = plt.figure(figsize=(17.4, 10.8))

    fig.suptitle(
        "Pinpoint-Gen6 Priority #1 Track (Engine 0): Native 20.8 \u00d7 22.8 \u03bcm Pixel Resolution Audit & Architecture",
        fontsize=14.2,
        fontweight="bold",
        color=PAL["slate"],
        y=0.978,
    )
    fig.text(
        0.5,
        0.946,
        "Measured on Dev-Train (2.55M index + 12,000 r=0..5 raw ROOT Hits/pixelHits, Pinpoint_G4 dbbdb51 & 48a9e3d)   |   "
        "Front30 \u03bd_\u03c4 charged daughter median E = 61.3 GeV (>75% pixel-pitch limited)",
        ha="center",
        fontsize=9.3,
        color=PAL["muted"],
    )

    # ---- PANEL A1 (Top-Left): Measured Resolution Scale Ladder (log-um) ----
    ax1 = fig.add_axes([0.195, 0.562, 0.375, 0.345])
    ax1.set_xscale("log")
    ax1.set_xlim(1.8, 120000.0)
    ax1.set_ylim(-0.7, 9.75)

    # Background physics vs destruction zones
    ax1.axvspan(1.8, 75.0, color=PAL["green_bg"], alpha=0.55, zorder=0)
    ax1.axvspan(120.0, 120000.0, color=PAL["crimson_bg"], alpha=0.45, zorder=0)
    ax1.axvline(20.8, color=PAL["navy"], linestyle="--", linewidth=1.25, alpha=0.85, zorder=2)

    # Zone headers at top of A1
    ax1.text(
        11.0,
        9.45,
        "Pixel-Pitch-Limited Signal Zone",
        fontsize=7.1,
        fontweight="bold",
        color=PAL["green"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["white"], edgecolor=PAL["green"], lw=0.7, alpha=0.92),
        zorder=6,
    )
    ax1.text(
        3400.0,
        9.45,
        "E5-0B Resolution Destruction Zone (16\u00d7\u2013470\u00d7)",
        fontsize=7.1,
        fontweight="bold",
        color=PAL["crimson"],
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.18", facecolor=PAL["white"], edgecolor=PAL["crimson"], lw=0.7, alpha=0.92),
        zorder=6,
    )

    labels_a1 = [
        "48a9e3d Sub-Pixel Centroid\n(3.0 \u03bcm diff., 53.3% n_pix \u2265 2)",
        "2-Plane IP Error (100 GeV)\n(5.8/8.7 \u03bcm; 6.0/9.1 @ 12.5 mm)",
        "61.3 GeV 1-Mod Front30 MCS\n(2.97 X_0, 30.01 mm)",
        "Native CMOS Pixel Pitch\n(20.8 \u00d7 22.8 \u03bcm, 10 \u03bcm Si)",
        "1-Prong \u03c4 Median d_0\n(86.7% < 150 \u03bcm)",
        "3-Prong \u03c4 1st-Plane Min Sep.\n(50% < 50 \u03bcm; 54\u201384% merged)",
        "E5-0B Billoir Hard Floor\n(blinds 86.7% of 1p-\u03c4!)",
        "E5-0B Tracklet Window\n(hardcoded p = 8 GeV)",
        "E5-0B FISTA EM Peeling Grid\n(2 mm coarse grid)",
        "E5-0B Stream-B 1D 4:1 Pool\n(median XY span, 4.48% x-pl)",
    ]
    vals_a1 = [3.86, 5.8, 7.3, 20.8, 24.7, 54.6, 150.0, 388.0, 2000.0, 9748.0]
    colors_a1 = [
        PAL["green"],
        PAL["green"],
        PAL["teal"],
        PAL["navy"],
        PAL["teal"],
        PAL["teal"],
        PAL["amber"],
        PAL["amber"],
        PAL["crimson"],
        PAL["crimson"],
    ]
    annots_a1 = [
        "3.86 \u03bcm",
        "5.8 \u03bcm (8.7 dbbdb51)",
        "7.3 \u03bcm (< 20.8 \u03bcm!)",
        "20.8 \u03bcm (native pitch)",
        "24.7 \u03bcm (3\u201310\u03c3)",
        "54.6 \u03bcm",
        "150 \u03bcm (17\u201326\u00d7)",
        "388 \u03bcm (19\u00d7)",
        "2,000 \u03bcm (96\u00d7)",
        "9,748 \u03bcm (469\u00d7!)",
    ]
    y_pos_a1 = np.arange(len(labels_a1))[::-1]
    ax1.barh(y_pos_a1, vals_a1, height=0.64, color=colors_a1, edgecolor=PAL["slate"], linewidth=0.7, zorder=3)
    ax1.set_yticks(y_pos_a1)
    ax1.set_yticklabels(labels_a1, fontsize=7.5)
    ax1.set_xlabel("Transverse Spatial Scale [\u03bcm] (Log Scale)", fontsize=8.8, fontweight="bold")
    ax1.set_title(
        "A1. Measured Resolution Scale Ladder: True Signal vs. E5-0B Coarsening",
        fontsize=9.6,
        fontweight="bold",
        color=PAL["slate"],
        pad=8,
    )
    ax1.grid(axis="x", which="major", linestyle=":", alpha=0.55, zorder=1)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for yp, val, txt, col in zip(y_pos_a1, vals_a1, annots_a1, colors_a1):
        ax1.text(
            val * 1.18,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color=col if col != PAL["amber"] else "#8A4F00",
            bbox=dict(boxstyle="round,pad=0.12", facecolor=PAL["white"], edgecolor="none", alpha=0.96),
            zorder=6,
        )

    # ---- PANEL A2 (Top-Right): Measured True-tau Cluster Retention (%) ----
    ax2 = fig.add_axes([0.695, 0.562, 0.288, 0.345])
    ax2.set_xlim(0, 134)
    ax2.set_ylim(-1.40, 5.70)

    labels_a2 = [
        "Gen6 Lossless R3\n(0% cap, dark-gated)",
        "E5-0B Loader max_pix=2048\n(clean dbbdb51)",
        "E5-0B Stream B\n(256+256 ring)",
        "E5-0B Tracklets\n(64/plane cap)",
        "E5-0B ACORN\n(max_points=384)",
        "E5-0B max_pix=2048\n(48a9e3d PixDark=1e-5)",
    ]
    vals_a2 = [100.0, 79.43, 32.69, 25.79, 25.30, 23.71]
    colors_a2 = [
        PAL["green"],
        PAL["amber"],
        PAL["crimson"],
        PAL["crimson"],
        PAL["crimson"],
        "#7F1D1D",
    ]
    annots_a2 = [
        "100.0%",
        "79.4% (-20.6%)",
        "32.7% (-67.3%)",
        "25.8% (-74.2%)",
        "25.3% (-74.7%)",
        "23.7% (-76.3% p0..5!)",
    ]
    y_pos_a2 = np.arange(len(labels_a2))[::-1]
    ax2.barh(y_pos_a2, vals_a2, height=0.60, color=colors_a2, edgecolor=PAL["slate"], linewidth=0.7, zorder=3)
    ax2.set_yticks(y_pos_a2)
    ax2.set_yticklabels(labels_a2, fontsize=7.5)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Retained True-\u03c4 Clusters [%]", fontsize=8.8, fontweight="bold")
    ax2.set_title(
        "A2. Measured True-\u03c4 Cluster Retention (Front30_true)",
        fontsize=9.6,
        fontweight="bold",
        color=PAL["slate"],
        pad=8,
    )
    ax2.axvline(100.0, color=PAL["green"], linestyle="--", linewidth=1.0, alpha=0.7, zorder=1)
    ax2.grid(axis="x", linestyle=":", alpha=0.55, zorder=1)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for yp, val, txt, col in zip(y_pos_a2, vals_a2, annots_a2, colors_a2):
        ax2.text(
            val + 2.2,
            yp,
            txt,
            va="center",
            ha="left",
            fontsize=7.3,
            fontweight="bold",
            color=col if col != PAL["amber"] else "#8A4F00",
            zorder=4,
        )

    # Physics honesty callout inside A2 bottom space
    ax2.text(
        67.0,
        -0.95,
        "10 \u03bcm zero-B Si caveat: 0.18\u20130.74 \u03bcm lateral sweep \u2192 ZERO single-plane angle signal.\n"
        "2D pixel stamps target sub-px centroid (3.86 \u03bcm), 15\u201355 \u03bcm splitting, 2\u00d7-MIP & PixDark rejection.",
        ha="center",
        va="center",
        fontsize=6.7,
        color=PAL["navy"],
        bbox=dict(boxstyle="round,pad=0.34", facecolor=PAL["navy_bg"], edgecolor=PAL["navy"], lw=0.9),
        zorder=5,
    )

    # ---- PANEL B (Bottom): Engine 0 Architecture + Mandatory G1-G7 Pre-Training Audit Gate ----
    axb = fig.add_axes([0.012, 0.016, 0.976, 0.492])
    axb.set_xlim(0, 1)
    axb.set_ylim(0, 1)
    axb.axis("off")

    draw_panel_frame(
        axb,
        0.002,
        0.008,
        0.996,
        0.985,
        "B. Priority #1 Engine 0 Full-Pixel Architecture (P0-PixA/B/C/D) & Mandatory Fresh-Subagent Pre-Training Audit Gate (G1\u2013G7)",
        PAL["navy"],
        PAL["navy"],
        bg="#FAFCFE",
        header_h=0.068,
        header_size=9.8,
    )

    def draw_snug_card(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fcol: str,
        ecol: str,
        badge: tuple[str, str, str],
        title_size: float = 8.1,
        body_size: float = 7.35,
        lw: float = 1.5,
        title_top_pad: float = 0.056,
        body_top_pad: float = 0.168,
    ) -> None:
        box = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.003,rounding_size=0.012",
            facecolor=fcol,
            edgecolor=ecol,
            linewidth=lw,
            zorder=3,
        )
        axb.add_patch(box)
        btxt, bbg, bfg = badge
        axb.text(
            x + w - 0.006,
            y + h - 0.012,
            btxt,
            ha="right",
            va="top",
            fontsize=6.5,
            fontweight="bold",
            color=bfg,
            bbox=dict(boxstyle="round,pad=0.20,rounding_size=0.2", facecolor=bbg, edgecolor="none"),
            zorder=5,
        )
        axb.text(
            x + 0.009,
            y + h - title_top_pad,
            title,
            ha="left",
            va="top",
            fontsize=title_size,
            fontweight="bold",
            color=ecol,
            linespacing=1.18,
            zorder=4,
        )
        div_y = y + h - body_top_pad + 0.018
        axb.plot([x + 0.009, x + w - 0.009], [div_y, div_y], color=ecol, alpha=0.28, lw=0.9, zorder=4)
        axb.text(
            x + 0.009,
            y + h - body_top_pad,
            body,
            ha="left",
            va="top",
            fontsize=body_size,
            color=PAL["slate"],
            linespacing=1.36,
            zorder=4,
        )

    n_cards = 6
    x_start = 0.012
    x_end = 0.988
    gap = 0.014
    cw = (x_end - x_start - (n_cards - 1) * gap) / n_cards
    cy = 0.352
    ch = 0.542

    cards = [
        (
            "Raw Hits/pixelHits\n& Pitch Lock",
            "\u2022 12,788 \u00d7 8,596 \u00d7 15\n  (1.649B ITS3 pixels)\n"
            "\u2022 Exact 20.8000 \u00d7\n  22.8000 \u03bcm pitch\n  (fixes +9.6/11.2 \u03bcm)\n"
            "\u2022 0.0% truncation\n"
            "\u2022 2.55M R3 obs-only:\n  16.4\u201324.6 GB EOS\n  (22.0\u201330.1 GB w/ truth)",
            PAL["green_bg"],
            PAL["green"],
            ("LOSSLESS", PAL["green"], PAL["white"]),
        ),
        (
            "Stage 0: EDmamba +\nCross-Plane SRD",
            "\u2022 Proposal P0-PixC/D\n"
            "\u2022 86.4K params, O(N)\n"
            "\u2022 Spatial-SSM + \u0394X_0\n  Bidir Depth-SSM\n"
            "\u2022 Cuts >99.6% of 16,489\n  raw (~8,245 leg. ENC)\n"
            "\u2022 >99.7% signal recall\n"
            "\u2022 Zero-truth SRD calib.\n"
            "\u2022 DiffSensor erf co-train",
            PAL["teal_bg"],
            PAL["teal"],
            ("P0-PixC/D", PAL["teal"], PAL["white"]),
        ),
        (
            "Stage 1: R3 CSR +\nSmartPixStampNet",
            "\u2022 Proposal P0-PixA\n"
            "\u2022 14B morph + ragged\n  n_pix \u2265 2 raw pixels\n"
            "\u2022 7\u00d77 FiLM(axis) MDN\n  (0 single-plane angle)\n"
            "\u2022 Splits 15\u201355 \u03bcm 3p\n  merged clusters\n"
            "\u2022 Sub-px (3.6\u20136.0 \u03bcm)\n  + SPD Cov + 2\u00d7-MIP",
            PAL["teal_bg"],
            PAL["teal"],
            ("P0-PixA", PAL["teal"], PAL["white"]),
        ),
        (
            "Stage 2: PA-FlatFormer\n+ Foveal-DeepCore",
            "\u2022 Proposal P0-PixA/C\n"
            "\u2022 Pure PyTorch O(N\u00b7W)\n  (0 custom CUDA ops)\n"
            "\u2022 Continuous \u03bcm-to-mm\n  4D-nD-RoPE (W=64)\n"
            "\u2022 Online Ray-Sheared\n  4\u00d76\u00d764\u00d764 @ 20.8 \u03bcm\n"
            "\u2022 2.5D ConvNeXt retina\n  + 2.0 \u03bcm PixelJEPA",
            PAL["navy_bg"],
            PAL["navy"],
            ("P0-PixA/C", PAL["navy"], PAL["white"]),
        ),
        (
            "Stage 3: Triplet-Kink\n+ Floorless NDIVE-v2",
            "\u2022 Proposal P0-PixB\n"
            "\u2022 ETX4VELO 4-state\n  shared-hit triplets\n"
            "\u2022 Kills 150 \u03bcm floor\n  & p=8 GeV window!\n"
            "\u2022 Energy-adapt. MCS:\n  5.8\u20138.7 \u03bcm IP limit\n"
            "\u2022 X_0(z) 1p-Kink LLR\n"
            "\u2022 0.091\u20130.155 mrad IPT",
            PAL["purple_bg"],
            PAL["purple"],
            ("P0-PixB", PAL["purple"], PAL["white"]),
        ),
        (
            "Engine I Coupling:\nSplit-MCS-HGPF-UOT",
            "\u2022 P0-PixD + P2 + C2\n"
            "\u2022 Kills 2,000 \u03bcm FISTA\n  & 9.75 mm Stream B\n"
            "\u2022 5-step Log-Sinkhorn\n  to 54-st Cal + Spec\n"
            "\u2022 2\u00d7-MIP \u03c00 conv tag\n"
            "\u2022 F30 \u2192 Scint LUPI\n"
            "\u2022 Total Engine 0:\n  ~1.95 GB, ~5.8 GFLOPs",
            PAL["amber_bg"],
            PAL["amber"],
            ("ENGINE 0\u2192I", PAL["amber"], PAL["white"]),
        ),
    ]

    for idx, (title, body, fcol, ecol, badge) in enumerate(cards):
        cx = x_start + idx * (cw + gap)
        draw_snug_card(cx, cy, cw, ch, title, body, fcol, ecol, badge)
        if idx < n_cards - 1:
            draw_arrow(
                axb,
                (cx + cw + 0.001, cy + ch * 0.50),
                (cx + cw + gap - 0.001, cy + ch * 0.50),
                color=PAL["navy"],
                lw=1.7,
                mutation=11.0,
            )

    draw_snug_card(
        0.012,
        0.026,
        0.976,
        0.280,
        title="MANDATORY FRESH-SUBAGENT LINE-BY-LINE CODE & PHYSICS AUDIT (G1\u2013G7) BEFORE ANY TRAINING",
        body=(
            "Zero-waiver hard gates signed by an independent fresh audit subagent before ANY HTCondor / Kubeflow Gen6 run:\n"
            "\u2022 [G1] Exact 0.020800 \u00d7 0.022800 mm pitch (0.00 \u03bcm drift), provenance single-sat/ENC/diffusion guard, 17/580 \u03bcm SCT smear + 3D pmu_xyz\n"
            "\u2022 [G2] Zero silent truncation (grep 0\u00d7 2048/4096/384/64/256+256/top20); >99.5% true-\u03c4 retention under 16,489 raw (~8,245 leg. ENC) PixDark\n"
            "\u2022 [G3] Native 20.8 \u03bcm preserved (0\u00d7 >100 \u03bcm Si grid, 0\u00d7 1D pool, 0\u00d7 150 \u03bcm floor / p=8 GeV); synthetic 100 GeV 2-plane IP test < 12.0 \u03bcm\n"
            "\u2022 [G4] Gate-A == 0.0 (truth invariance); masked SSL & LUPI student pixel-tamper diff == 0.0   |   [G5] Gen6SealAuditGuard (r\u226515/16) & i.i.d. \u2264 1e-5\n"
            "\u2022 [G6] T4 BF16 guard (including_emulation=False), FP64 geom, 0 host syncs/step, 20-step overfit   |   [G7] FlopCounter, VRAM < 10 GB, \u2265800 evt/s, SHA-256"
        ),
        fcol=PAL["crimson_bg"],
        ecol=PAL["crimson"],
        badge=("HARD GATE G1\u2013G7", PAL["crimson"], PAL["white"]),
        title_size=9.1,
        body_size=7.35,
        lw=2.2,
        title_top_pad=0.026,
        body_top_pad=0.078,
    )

    draw_arrow(
        axb,
        (0.50, 0.352),
        (0.50, 0.308),
        color=PAL["crimson"],
        lw=2.0,
        ls="--",
        mutation=12.0,
    )

    fig.savefig(out_path, dpi=300)
    plt.close(fig)

def main() -> None:
    setup_rcparams()
    repo_root = Path(__file__).resolve().parents[3]
    fig_dir = repo_root / "roadmap" / "gen6" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        ("fig1_e50b_vs_gen6_architecture.png", make_fig1),
        ("fig2_hierarchical_particle_decay_flow.png", make_fig2),
        ("fig3_three_phase_training_and_tail_adaptation.png", make_fig3),
        ("fig4_controlled_experimental_roadmap_and_scaling.png", make_fig4),
        ("fig5_full_pixel_resolution_pipeline.png", make_fig5),
    ]
    for fname, fn in targets:
        out = fig_dir / fname
        fn(out)
        print(f"Generated {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
