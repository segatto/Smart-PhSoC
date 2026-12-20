#!/usr/bin/env python3
"""
Generate clean, publication-grade Figure 1(a) and Figure 1(b) for Smart-PhSoC.
Follows strict simplicity guidelines: zero subtext inside blocks, zero duplicate
acronyms, serif typography, and Paul Tol / IEEE colorblind-safe palette.
"""

from pathlib import Path
import shutil
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def draw_box(ax, x, y, w, h, text, facecolor, edgecolor, textcolor,
             fontsize=10.5, fontweight="bold", lw=1.4, rounding=0.14):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.02,rounding_size={rounding}",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=lw,
        zorder=3,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2.0, y + h / 2.0, text,
        ha="center", va="center",
        color=textcolor, fontsize=fontsize, fontweight=fontweight,
        linespacing=1.22, zorder=4,
    )


def draw_arrow(ax, x0, y0, x1, y1, color="#222222", lw=1.5, style="-|>", ls="-"):
    ax.annotate(
        "",
        xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle=style,
            color=color,
            lw=lw,
            linestyle=ls,
            mutation_scale=13,
            shrinkA=0,
            shrinkB=0,
        ),
        zorder=2,
    )


def make_fig1a(out_pdf: Path, out_png: Path):
    fig, ax = plt.subplots(figsize=(7.2, 3.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.35)
    ax.axis("off")

    # Top banner: Layer 1 (no subtext)
    draw_box(
        ax, 0.10, 3.68, 9.80, 0.54,
        "LAYER 1: COGNITIVE REASONING CORE",
        facecolor="#003366", edgecolor="#003366", textcolor="white",
        fontsize=11.0, rounding=0.10,
    )

    # Four agent boxes in a row (matching Section 2.1 roles)
    bw, bh = 2.05, 0.92
    by = 1.92
    xs = [0.10, 2.68, 5.26, 7.85]
    specs = [
        ("1. Specification\nPlanner", "#004488"),
        ("2. Physics & Mesh\nAuditor", "#007755"),
        ("3. Circuit & Layout\nSynthesizer", "#663399"),
        ("4. Diagnostic ReAct\nController", "#BB2233"),
    ]
    for x, (label, ec) in zip(xs, specs):
        draw_box(
            ax, x, by, bw, bh, label,
            facecolor="#FFFFFF", edgecolor=ec, textcolor=ec,
            fontsize=8.8, lw=1.5, rounding=0.12,
        )

    # Clean forward arrows between agents (no cluttered sub-labels)
    cy = by + bh / 2.0
    arrow_cols = ["#004488", "#007755", "#663399"]
    for i, col in enumerate(arrow_cols):
        x0 = xs[i] + bw + 0.04
        x1 = xs[i + 1] - 0.04
        draw_arrow(ax, x0, cy, x1, cy, color=col, lw=1.6)

    # Red dashed feedback loop from Box 4 back to Box 2
    fx_start = xs[3] + bw / 2.0
    fx_end = xs[1] + bw / 2.0
    fy_top = 3.36
    ax.plot([fx_start, fx_start], [by + bh + 0.04, fy_top],
            color="#BB2233", lw=1.5, ls="--", zorder=2)
    ax.plot([fx_start, fx_end], [fy_top, fy_top],
            color="#BB2233", lw=1.5, ls="--", zorder=2)
    draw_arrow(ax, fx_end, fy_top, fx_end, by + bh + 0.04,
               color="#BB2233", lw=1.5, ls="--")
    ax.text(
        (fx_start + fx_end) / 2.0, fy_top - 0.14,
        "Diagnostic Feedback",
        ha="center", va="top", color="#BB2233",
        fontsize=8.5, fontweight="bold",
    )

    # PDK Knowledge Base below Box 1
    draw_box(
        ax, 0.10, 0.86, 2.05, 0.64,
        "PDK\nKnowledge Base",
        facecolor="#FFFFFF", edgecolor="#AA5500", textcolor="#AA5500",
        fontsize=8.8, lw=1.5, rounding=0.12,
    )
    draw_arrow(
        ax, 0.10 + bw / 2.0, 0.86 + 0.64 + 0.04,
        0.10 + bw / 2.0, by - 0.04,
        color="#AA5500", lw=1.6,
    )

    # Dispatch arrow from Box 3 to bottom banner
    dx = xs[2] + bw / 2.0
    draw_arrow(ax, dx, by - 0.04, dx, 0.68, color="#663399", lw=1.6)

    # Bottom banner: Dispatch to Layer 2 (no subtext, no (MCP))
    draw_box(
        ax, 0.10, 0.10, 9.80, 0.54,
        "DISPATCH TO LAYER 2: MODEL CONTEXT PROTOCOL BUS",
        facecolor="#003366", edgecolor="#003366", textcolor="white",
        fontsize=10.5, rounding=0.10,
    )

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig1b(out_pdf: Path, out_png: Path):
    fig, ax = plt.subplots(figsize=(7.2, 3.35))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.75)
    ax.axis("off")

    # Layer 2 banner (single clean banner, no duplicate MCP, no subtext)
    draw_box(
        ax, 0.10, 4.10, 9.80, 0.54,
        "LAYER 2: MODEL CONTEXT PROTOCOL TOOL BUS",
        facecolor="#005F56", edgecolor="#005F56", textcolor="white",
        fontsize=10.8, rounding=0.10,
    )

    # Arrow Layer 2 -> Layer 3
    draw_arrow(ax, 5.0, 4.08, 5.0, 3.74, color="#222222", lw=1.6)

    # Layer 3 banner (no subtext)
    draw_box(
        ax, 0.10, 3.16, 9.80, 0.54,
        "LAYER 3: OPEN-SOURCE MULTI-PHYSICS SOLVERS",
        facecolor="#1E293B", edgecolor="#1E293B", textcolor="white",
        fontsize=10.8, rounding=0.10,
    )

    # Four solver engines (clean Paul Tol muted palette, no subtext)
    bw, bh = 2.05, 0.78
    by = 1.94
    xs = [0.10, 2.68, 5.26, 7.85]
    solvers = [
        ("Modal FEM\nEngine", "#007755"),
        ("Full-Wave FDTD\nEngine", "#004488"),
        ("Circuit Synthesis\nEngine", "#663399"),
        ("Transfer Matrix\nEngine", "#AA5500"),
    ]
    for x, (label, fc) in zip(xs, solvers):
        cx = x + bw / 2.0
        draw_arrow(ax, cx, 3.14, cx, by + bh + 0.04, color="#222222", lw=1.4)
        draw_box(
            ax, x, by, bw, bh, label,
            facecolor=fc, edgecolor=fc, textcolor="white",
            fontsize=9.5, lw=1.2, rounding=0.12,
        )
        draw_arrow(ax, cx, by - 0.04, cx, 1.56, color="#222222", lw=1.4)

    # Layer 4 banner (no subtext, no parentheses)
    draw_box(
        ax, 0.10, 0.98, 9.80, 0.54,
        "LAYER 4: LAYOUT SYNTHESIS & DRC VERIFICATION",
        facecolor="#1E293B", edgecolor="#1E293B", textcolor="white",
        fontsize=10.5, rounding=0.10,
    )

    # Arrow Layer 4 -> Delivery
    draw_arrow(ax, 5.0, 0.96, 5.0, 0.68, color="#222222", lw=1.6)

    # Bottom banner: Foundry delivery (no subtext, no parentheses)
    draw_box(
        ax, 0.10, 0.10, 9.80, 0.54,
        "FOUNDRY-READY GDSII DELIVERY",
        facecolor="#005F56", edgecolor="#005F56", textcolor="white",
        fontsize=10.8, rounding=0.10,
    )

    fig.savefig(out_pdf, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(out_png, dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def main():
    repo_figs = Path("/home/segatto/Projetos/pesquisa/Smart-PhSoC/figures")
    repo_figs.mkdir(parents=True, exist_ok=True)

    f1a_pdf = repo_figs / "fig1a_cognitive_pipeline.pdf"
    f1a_png = repo_figs / "fig1a_cognitive_pipeline.png"
    f1b_pdf = repo_figs / "fig1b_mcp_solvers.pdf"
    f1b_png = repo_figs / "fig1b_mcp_solvers.png"

    make_fig1a(f1a_pdf, f1a_png)
    make_fig1b(f1b_pdf, f1b_png)

    # Sync to Obsidian manuscript & vaults
    targets = [
        Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/03_Artigo_Optics_Express_Smart_PSoC/figuras"),
        Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/03_ANEXOS_FIGURAS_E_GRAFICOS"),
        Path("/home/segatto/Dropbox/Obsidian/Anexos"),
    ]
    for tgt in targets:
        if tgt.exists():
            for src in (f1a_pdf, f1a_png, f1b_pdf, f1b_png):
                shutil.copy2(src, tgt / src.name)

    print("Generated and synced clean Fig 1a & Fig 1b successfully.")


if __name__ == "__main__":
    main()
