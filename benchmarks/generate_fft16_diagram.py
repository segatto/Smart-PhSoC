#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Clean, minimal schematic diagram of the 16-Channel Optical Demultiplexer
(4-stage binary MZI tree + single MZI node + identical SWG 2x2 MMI block).
Designed for maximum visual clarity for non-specialist readers.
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


def draw_box(ax, x, y, w, h, text, fc, ec, fontsize=7.2, bold=False, lw=1.0):
    box = FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, fontweight="bold" if bold else "normal", color=C_DARK, zorder=4)


def main():
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.set_xlim(0.0, 14.4)
    ax.set_ylim(0.0, 9.0)
    ax.axis("off")

    # =========================================================================
    # TOP PANEL: Clean 4-Stage Binary Demultiplexer Tree
    # =========================================================================
    ax.add_patch(FancyBboxPatch((0.15, 3.45), 14.1, 5.35, boxstyle="round,pad=0.05,rounding_size=0.12",
                                facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1))
    ax.text(0.40, 8.55, "A. 16-Channel Optical Demultiplexer Architecture",
            fontsize=8.6, fontweight="bold", color=C_DARK, va="center")

    x_in = 0.42
    stage_xs = [2.45, 4.85, 7.25, 9.65]
    stage_labels = ["Stage 1\n1 MZI", "Stage 2\n2 MZIs", "Stage 3\n4 MZIs", "Stage 4\n8 MZIs"]
    y_min_t, y_max_t = 3.70, 7.65

    for sx, slbl in zip(stage_xs, stage_labels):
        ax.text(sx + 0.60, 8.05, slbl, ha="center", va="center", fontsize=7.2, color=C_BLUE, fontweight="bold")

    y_mid = 0.5 * (y_min_t + y_max_t)
    draw_box(ax, x_in, y_mid - 0.45, 1.50, 0.90, "Input\n16 Channels\n0.8 nm grid", C_LIGHT_GRAY, C_DARK, fontsize=6.8, bold=True)
    ax.annotate("", xy=(stage_xs[0], y_mid), xytext=(x_in + 1.53, y_mid),
                arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.1), zorder=2)

    node_ys = [[y_max_t - (k + 0.5) * (y_max_t - y_min_t) / (2 ** s) for k in range(2 ** s)] for s in range(4)]
    box_w = 1.20
    for s in range(4):
        box_h = 0.70 if s == 0 else (0.54 if s == 1 else (0.42 if s == 2 else 0.34))
        fsize = 7.0 if s <= 1 else (6.3 if s == 2 else 5.8)
        for k, yc in enumerate(node_ys[s]):
            draw_box(ax, stage_xs[s], yc - box_h / 2, box_w, box_h, f"MZI {s+1}.{k+1}", C_LIGHT_BLUE, C_BLUE, fontsize=fsize, bold=True)
            if s < 3:
                x_r, x_l = stage_xs[s] + box_w, stage_xs[s + 1]
                xm = 0.5 * (x_r + x_l)
                for y_ch, dy in [(node_ys[s + 1][2 * k], box_h * 0.22), (node_ys[s + 1][2 * k + 1], -box_h * 0.22)]:
                    ax.plot([x_r, xm, xm, x_l], [yc + dy, yc + dy, y_ch, y_ch], color=C_DARK, lw=0.85, zorder=2)
            else:
                x_r, x_out = stage_xs[3] + box_w, 11.65
                for sub_i, dy in enumerate([box_h * 0.26, -box_h * 0.26]):
                    ch = 2 * k + sub_i + 1
                    yp = yc + dy
                    ax.plot([x_r, x_out], [yp, yp], color=C_TEAL, lw=0.95, zorder=2)
                    ax.plot(x_out, yp, "o", color=C_TEAL, ms=2.6, zorder=4)
                    if ch == 1:
                        ax.text(x_out + 0.16, yp, "Ch 1: 1544.5 nm", ha="left", va="center", fontsize=6.4, color=C_DARK)
                    elif ch == 8:
                        ax.text(x_out + 0.16, yp, "Ch 8: 1550.1 nm", ha="left", va="center", fontsize=6.4, color=C_DARK, fontweight="bold")
                    elif ch == 16:
                        ax.text(x_out + 0.16, yp, "Ch 16: 1556.6 nm", ha="left", va="center", fontsize=6.4, color=C_DARK)

    ax.text(12.95, 6.70, "16 Separated\nOutputs", ha="center", va="center", fontsize=7.2, color=C_TEAL, fontweight="bold")

    # =========================================================================
    # BOTTOM-LEFT PANEL: Single MZI Node
    # =========================================================================
    ax.add_patch(FancyBboxPatch((0.15, 0.20), 7.55, 2.95, boxstyle="round,pad=0.05,rounding_size=0.12",
                                facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1))
    ax.text(0.40, 2.90, "B. Single MZI Building Block", fontsize=8.4, fontweight="bold", color=C_DARK, va="center")

    ax.annotate("", xy=(1.25, 1.85), xytext=(0.45, 1.85), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.1))
    ax.text(0.82, 2.05, "Input", ha="center", fontsize=6.8, color=C_DARK)

    draw_box(ax, 1.25, 1.10, 1.30, 1.15, "SWG\nMMI #1\n50 / 50", C_LIGHT_TEAL, C_TEAL, fontsize=6.8, bold=True)
    ax.plot([2.55, 3.05], [1.95, 1.95], color=C_BLUE, lw=1.2)
    draw_box(ax, 3.05, 1.65, 1.35, 0.60, "Delay Arm\n" + r"$\Delta L_s$", C_LIGHT_BLUE, C_BLUE, fontsize=6.8, bold=True)
    ax.plot([4.40, 4.70], [1.95, 1.95], color=C_BLUE, lw=1.2)
    draw_box(ax, 4.70, 1.65, 0.95, 0.60, "Phase\n" + r"$\phi_k$", "#FFF4EB", C_ORANGE, fontsize=6.8, bold=True)
    ax.plot([5.65, 6.00], [1.95, 1.95], color=C_BLUE, lw=1.2)

    ax.plot([2.55, 6.00], [1.35, 1.35], color=C_DARK, lw=1.2)
    ax.text(4.28, 1.10, "Reference Arm", ha="center", fontsize=6.6, color="#444444")

    draw_box(ax, 6.00, 1.10, 1.30, 1.15, "SWG\nMMI #2\n50 / 50", C_LIGHT_TEAL, C_TEAL, fontsize=6.8, bold=True)
    ax.annotate("", xy=(7.60, 1.95), xytext=(7.30, 1.95), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.0))
    ax.annotate("", xy=(7.60, 1.35), xytext=(7.30, 1.35), arrowprops=dict(arrowstyle="-|>", color=C_DARK, lw=1.0))

    ax.text(3.92, 0.55, "All 30 MMIs across the 15 MZI nodes are identical.",
            ha="center", va="center", fontsize=6.8, color="#333333")

    # =========================================================================
    # BOTTOM-RIGHT PANEL: Identical SWG 2x2 MMI Coupler
    # =========================================================================
    ax.add_patch(FancyBboxPatch((7.95, 0.20), 6.30, 2.95, boxstyle="round,pad=0.05,rounding_size=0.12",
                                facecolor="#FFFFFF", edgecolor="#CCCCCC", linewidth=0.9, zorder=1))
    ax.text(8.20, 2.90, "C. Identical SWG 2x2 MMI Coupler", fontsize=8.4, fontweight="bold", color=C_DARK, va="center")

    x0_swg, y0_swg = 9.45, 1.00
    w_swg_vis, h_swg_vis = 3.30, 1.30
    n_vis = 22
    pitch_vis = w_swg_vis / n_vis
    for i in range(n_vis):
        ax.add_patch(Rectangle((x0_swg + i * pitch_vis, y0_swg), pitch_vis * 0.52, h_swg_vis,
                               facecolor=C_BLUE, edgecolor=C_DARK, linewidth=0.35, zorder=3))

    for side, x_edge, x_far in [(-1, x0_swg, 8.35), (1, x0_swg + w_swg_vis, 13.80)]:
        x_tap = x_edge + side * 0.45
        for dy in [0.32, 0.98]:
            yc = y0_swg + dy
            ax.fill([x_edge, x_edge, x_tap, x_tap], [yc - 0.15, yc + 0.15, yc + 0.08, yc - 0.08],
                    facecolor=C_BLUE, edgecolor=C_DARK, lw=0.5, zorder=3)
            ax.fill([min(x_tap, x_far), max(x_tap, x_far), max(x_tap, x_far), min(x_tap, x_far)],
                    [yc - 0.08, yc - 0.08, yc + 0.08, yc + 0.08],
                    facecolor=C_BLUE, edgecolor=C_DARK, lw=0.5, zorder=3)

    ax.annotate("", xy=(x0_swg + w_swg_vis, 2.46), xytext=(x0_swg, 2.46),
                arrowprops=dict(arrowstyle="<->", color=C_RED, lw=0.9))
    ax.text(x0_swg + w_swg_vis / 2, 2.62, r"$L = 22.08\,\mu\mathrm{m}$, 92 teeth, pitch 240 nm",
            ha="center", va="center", fontsize=6.6, color=C_RED, fontweight="bold")

    ax.annotate("", xy=(13.95, y0_swg + h_swg_vis), xytext=(13.95, y0_swg),
                arrowprops=dict(arrowstyle="<->", color=C_DARK, lw=0.8))
    ax.text(14.08, y0_swg + h_swg_vis / 2, r"$W=3.6\,\mu$m", ha="center", va="center", rotation=90, fontsize=6.4, color=C_DARK)

    ax.text(11.10, 0.55, "120 nm silicon teeth, 120 nm silica gaps",
            ha="center", va="center", fontsize=6.8, color="#333333")

    plt.tight_layout(pad=0.2)
    for ext in ("pdf", "png"):
        out = FIG_DIR / f"fig6_fft16_architecture.{ext}"
        fig.savefig(out, bbox_inches="tight", facecolor="white")
        for dst in (OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2):
            dst.mkdir(parents=True, exist_ok=True)
            shutil.copy2(out, dst / out.name)
    plt.close(fig)
    print("Generated simplified Fig. 6 successfully!")


if __name__ == "__main__":
    main()
