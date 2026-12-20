#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates a clean, publication-grade schematic diagram of the 16-Channel ITU-T
Optical FFT / WDM Demultiplexer (4-stage binary Cooley-Tukey tree with 15 MZI
nodes and 30 inverse-designed 92-tooth SWG 2x2 MMI couplers) for Section 6.
Pure vector PDF + 300-DPI PNG, white background, Times/STIX typography, Paul Tol palette.
"""

import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif", "serif"],
    "mathtext.fontset": "stix",
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OBS_ART_FIG = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/03_Artigo_Optics_Express_Smart_PSoC/figuras")
OBS_ANEXOS_1 = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/03_ANEXOS_FIGURAS_E_GRAFICOS")
OBS_ANEXOS_2 = Path("/home/segatto/Dropbox/Obsidian/Anexos")

C_BLUE = "#004488"
C_TEAL = "#009988"
C_ORANGE = "#EE7733"
C_RED = "#CC3311"
C_DARK = "#222222"
C_LIGHT_BLUE = "#EBF3FA"
C_LIGHT_TEAL = "#EAF6F4"
C_LIGHT_GRAY = "#F6F7F9"


def draw_box(ax, x, y, w, h, text, fc, ec, fontsize=7.5, bold=False, text_color=C_DARK, lw=1.0):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color=text_color, zorder=4
    )


def main():
    fig, ax = plt.subplots(figsize=(7.2, 4.7))
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 9.4)
    ax.axis("off")

    # =========================================================================
    # TOP PANEL: 4-Stage Binary Cooley-Tukey Optical FFT / WDM Demux Tree (1x16)
    # =========================================================================
    top_bg = FancyBboxPatch(
        (0.15, 3.65), 14.1, 5.55, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1
    )
    ax.add_patch(top_bg)
    ax.text(0.4, 9.02, "A. Four-Stage Optical FFT / 16-Channel ITU-T WDM Demultiplexer (1 Input to 16 Outputs, 15 MZI Nodes)",
            fontsize=8.2, fontweight="bold", color=C_DARK, va="center")

    # Stage x positions & labels
    x_in = 0.42
    stage_xs = [2.45, 4.85, 7.25, 9.65]
    stage_titles = [
        "Stage 1 (1 MZI)\nFSR = 1.6 nm\n" + r"$\tau_1 = 5.0$ ps",
        "Stage 2 (2 MZIs)\nFSR = 3.2 nm\n" + r"$\tau_2 = 2.5$ ps",
        "Stage 3 (4 MZIs)\nFSR = 6.4 nm\n" + r"$\tau_3 = 1.25$ ps",
        "Stage 4 (8 MZIs)\nFSR = 12.8 nm\n" + r"$\tau_4 = 0.625$ ps",
    ]
    y_min_t, y_max_t = 3.90, 7.90

    for sx, stitle in zip(stage_xs, stage_titles):
        ax.text(sx + 0.60, 8.38, stitle, ha="center", va="center", fontsize=6.6, color=C_BLUE, fontweight="bold")

    # Input block
    y_mid = 0.5 * (y_min_t + y_max_t)
    draw_box(ax, x_in, y_mid - 0.50, 1.55, 1.00,
             "Input Bus\n16 ITU-T Chs\n1544.5–1556.6 nm\n" + r"$\Delta\lambda = 0.8$ nm",
             C_LIGHT_GRAY, C_DARK, fontsize=6.4, bold=True)

    # Compute node vertical centers for each stage
    node_ys = []
    for s in range(4):
        n = 2 ** s
        ys = [y_max_t - (k + 0.5) * (y_max_t - y_min_t) / n for k in range(n)]
        node_ys.append(ys)

    # Draw input arrow to Stage 1
    ax.annotate("", xy=(stage_xs[0], y_mid), xytext=(x_in + 1.58, y_mid),
                arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.1), zorder=2)

    # Draw MZI nodes and inter-stage routing
    box_w = 1.20
    for s in range(4):
        n = 2 ** s
        box_h = 0.72 if s == 0 else (0.56 if s == 1 else (0.44 if s == 2 else 0.36))
        fsize = 6.8 if s <= 1 else (6.2 if s == 2 else 5.8)
        for k, yc in enumerate(node_ys[s]):
            draw_box(ax, stage_xs[s], yc - box_h / 2, box_w, box_h,
                     f"MZI {s+1}.{k+1}", C_LIGHT_BLUE, C_BLUE, fontsize=fsize, bold=True)
            if s < 3:
                # Connect to two children in stage s+1
                y_c0 = node_ys[s + 1][2 * k]
                y_c1 = node_ys[s + 1][2 * k + 1]
                x_r = stage_xs[s] + box_w
                x_l_next = stage_xs[s + 1]
                x_mid = 0.5 * (x_r + x_l_next)
                for y_child, dy_out in [(y_c0, box_h * 0.22), (y_c1, -box_h * 0.22)]:
                    ax.plot([x_r, x_mid, x_mid, x_l_next], [yc + dy_out, yc + dy_out, y_child, y_child],
                            color=C_DARK, lw=0.85, zorder=2)
            else:
                # Connect Stage 4 outputs to 16 ITU-T output ports
                x_r = stage_xs[3] + box_w
                x_out = 11.55
                for sub_i, dy_out in enumerate([box_h * 0.26, -box_h * 0.26]):
                    ch_num = 2 * k + sub_i + 1
                    y_port = yc + dy_out
                    ax.plot([x_r, x_out], [y_port, y_port], color=C_TEAL, lw=0.95, zorder=2)
                    ax.plot(x_out, y_port, "o", color=C_TEAL, ms=2.6, zorder=4)
                    if ch_num == 1:
                        lbl = "Ch 1 (1544.53 nm)"
                    elif ch_num == 8:
                        lbl = "Ch 8 (1550.12 nm, ITU 34)"
                    elif ch_num == 16:
                        lbl = "Ch 16 (1556.55 nm)"
                    else:
                        lbl = ""
                    if lbl:
                        ax.text(x_out + 0.14, y_port, lbl, ha="left", va="center",
                                fontsize=6.0, color=C_DARK, fontweight="bold" if ch_num == 8 else "normal")

    # Clean non-overlapping summary callout on right side
    ax.text(12.90, 6.85, "16 Separated\nITU-T Outputs\n(0.8 nm Grid)", ha="center", va="center",
            fontsize=6.6, color=C_TEAL, fontweight="bold")

    # =========================================================================
    # BOTTOM-LEFT PANEL: Anatomy of Each MZI Node (2 SWG MMIs + Delay + Phase Trim)
    # =========================================================================
    bl_bg = FancyBboxPatch(
        (0.15, 0.20), 7.55, 3.15, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1
    )
    ax.add_patch(bl_bg)
    ax.text(0.40, 3.10, "B. Internal Structure of Each MZI Node (15 Nodes Total)",
            fontsize=8.2, fontweight="bold", color=C_DARK, va="center")

    # Input line
    ax.annotate("", xy=(1.25, 2.05), xytext=(0.45, 2.05),
                arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.1))
    ax.text(0.82, 2.25, "In", ha="center", fontsize=6.8, color=C_DARK)

    # First SWG MMI
    draw_box(ax, 1.25, 1.30, 1.35, 1.15, "SWG 2x2\nMMI #1\n(50/50)", C_LIGHT_TEAL, C_TEAL, fontsize=6.8, bold=True)

    # Upper arm: Delay line + JAX phase trim
    ax.plot([2.60, 3.10], [2.15, 2.15], color=C_BLUE, lw=1.2)
    draw_box(ax, 3.10, 1.85, 1.35, 0.60, "Delay Arm\n" + r"$\Delta L_s$ ($n_g=4.20$)", C_LIGHT_BLUE, C_BLUE, fontsize=6.4, bold=True)
    ax.plot([4.45, 4.70], [2.15, 2.15], color=C_BLUE, lw=1.2)
    draw_box(ax, 4.70, 1.85, 0.90, 0.60, "Phase\n" + r"$\phi_k$ (JAX)", "#FFF4EB", C_ORANGE, fontsize=6.4, bold=True)
    ax.plot([5.60, 5.95], [2.15, 2.15], color=C_BLUE, lw=1.2)

    # Lower arm: Reference waveguide
    ax.plot([2.60, 5.95], [1.55, 1.55], color=C_DARK, lw=1.2)
    ax.text(4.28, 1.32, "Reference Arm (500 x 220 nm)", ha="center", fontsize=6.1, color="#555555")

    # Second SWG MMI
    draw_box(ax, 5.95, 1.30, 1.35, 1.15, "SWG 2x2\nMMI #2\n(50/50)", C_LIGHT_TEAL, C_TEAL, fontsize=6.8, bold=True)

    # Two outputs
    ax.annotate("", xy=(7.60, 2.15), xytext=(7.30, 2.15), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.0))
    ax.annotate("", xy=(7.60, 1.55), xytext=(7.30, 1.55), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.0))

    ax.text(3.92, 0.55, "Each node uses two inverse-designed SWG 2x2 MMIs (30 MMIs across 4 stages)\nand one JAX-calibrated phase trim to suppress inter-channel crosstalk below -32 dB.",
            ha="center", va="center", fontsize=6.6, color="#333333")

    # =========================================================================
    # BOTTOM-RIGHT PANEL: Inverse-Designed 92-Tooth Discrete SWG 2x2 MMI Geometry
    # =========================================================================
    br_bg = FancyBboxPatch(
        (7.95, 0.20), 6.30, 3.15, boxstyle="round,pad=0.05,rounding_size=0.12",
        facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1
    )
    ax.add_patch(br_bg)
    ax.text(8.18, 3.10, "C. Inverse-Designed SWG 2x2 MMI (SOI 220 nm)",
            fontsize=7.8, fontweight="bold", color=C_DARK, va="center")

    # Draw stylized discrete SWG teeth (representative 22 teeth drawn crisply)
    x0_swg, y0_swg = 9.45, 1.15
    w_swg_vis, h_swg_vis = 3.30, 1.35
    n_vis = 22
    pitch_vis = w_swg_vis / n_vis
    for i in range(n_vis):
        rect = Rectangle((x0_swg + i * pitch_vis, y0_swg), pitch_vis * 0.52, h_swg_vis,
                         facecolor=C_BLUE, edgecolor=C_DARK, linewidth=0.35, zorder=3)
        ax.add_patch(rect)

    # Draw 4 tapered access waveguides
    for side, x_edge, x_far in [(-1, x0_swg, 8.35), (1, x0_swg + w_swg_vis, 13.85)]:
        x_tap = x_edge + side * 0.45
        for dy in [0.34, 1.01]:
            yc = y0_swg + dy
            ax.fill([x_edge, x_edge, x_tap, x_tap], [yc - 0.16, yc + 0.16, yc + 0.08, yc - 0.08],
                    facecolor=C_BLUE, edgecolor=C_DARK, lw=0.5, zorder=3)
            ax.fill([min(x_tap, x_far), max(x_tap, x_far), max(x_tap, x_far), min(x_tap, x_far)],
                    [yc - 0.08, yc - 0.08, yc + 0.08, yc + 0.08],
                    facecolor=C_BLUE, edgecolor=C_DARK, lw=0.5, zorder=3)

    # Dimension callouts
    ax.annotate("", xy=(x0_swg + w_swg_vis, 2.66), xytext=(x0_swg, 2.66),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=0.9))
    ax.text(x0_swg + w_swg_vis / 2, 2.79, r"$L_{\mathrm{MMI}} = 22.08\,\mu\mathrm{m}$ (92 teeth, $\Lambda=240$ nm, $f=0.50$)",
            ha="center", va="center", fontsize=6.4, color=C_RED, fontweight="bold")

    ax.annotate("", xy=(13.98, y0_swg + h_swg_vis), xytext=(13.98, y0_swg),
                arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=0.8))
    ax.text(14.08, y0_swg + h_swg_vis / 2, r"$W=3.6\,\mu$m", ha="center", va="center", rotation=90, fontsize=6.2, color=C_DARK)

    ax.text(11.10, 0.62, "MFS = 120 nm (Si tooth / SiO2 gap >= 100 nm DRC clean)\nEL = 0.40 dB | Imbalance = 0.10 dB | Phase = -92.5 deg",
            ha="center", va="center", fontsize=6.5, color="#333333")

    plt.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig6_fft16_architecture.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        for dst in (OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2):
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, dst / out.name)
    plt.close(fig)
    print("Generated and synced fig6_fft16_architecture.{pdf,png} successfully!")


if __name__ == "__main__":
    main()
