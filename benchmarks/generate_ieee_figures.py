#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC v2 (arXiv Audited Revision) — Publication Figure Generator
Strictly enforces IEEE Transactions single-column standards (3.5 x 2.625 in,
Times/STIX 9pt/8pt, explicit axis bounds, zero subplots, zero internal labels,
Paul Tol colorblind-safe palette, white-background RdBu_r field maps).
All plotted data originates strictly from audited desktop-lab executions.
"""

import json
import os
import shutil
import sys
from pathlib import Path

sys.path.append("/home/segatto/Dropbox/IA/templates_graficos_ieee")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ieee_plot import (
    IEEE_COLORS,
    create_ieee_figure,
    save_ieee_figure,
    set_ieee_limits,
)

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OBS_ART_FIG = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/03_Artigo_Optics_Express_Smart_PSoC/figuras")
OBS_ANEXOS_1 = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/03_ANEXOS_FIGURAS_E_GRAFICOS")
OBS_ANEXOS_2 = Path("/home/segatto/Dropbox/Obsidian/Anexos")


def plot_b1_dispersion_and_mesh():
    d = np.load(RES_DIR / "b1_slot_paired.npz")
    wl = d["wavelengths"]
    nf = d["neff_femwell"]
    nl = d["neff_lumerical"]

    # Fig 2a: Modal Dispersion
    fig, ax = create_ieee_figure()
    ax.plot(wl, nf, "o-", color=IEEE_COLORS["blue"], ms=3.5, lw=1.3, label="Smart-PhSoC (femwell FEM)")
    ax.plot(wl, nl, "s--", color=IEEE_COLORS["red"], ms=3.2, lw=1.2, label="Ansys Lumerical MODE")
    ax.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    ax.set_ylabel(r"Effective Index, $n_{\mathrm{eff}}$")
    set_ieee_limits(ax, xlim=(1.50, 1.60), ylim=(1.60, 1.70), num_xticks=6, num_yticks=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
    save_ieee_figure(fig, "fig2a_modal_dispersion", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 2b: Mesh Convergence (25 nm -> 2.5 nm)
    res_nm = d["mesh_res_nm"]
    mf = d["mesh_fem_neff"]
    ml = d["mesh_lum_neff"]
    fig, ax = create_ieee_figure()
    ax.plot(res_nm, mf, "o-", color=IEEE_COLORS["blue"], ms=4.0, lw=1.3, label="Smart-PhSoC (femwell)")
    ax.plot(res_nm, ml, "s--", color=IEEE_COLORS["red"], ms=3.5, lw=1.2, label="Ansys Lumerical MODE")
    ax.set_xlabel("Core Mesh Resolution (nm)")
    ax.set_ylabel(r"Slot Mode $n_{\mathrm{eff}}$ at 1.55 $\mu$m")
    ax.set_xlim(25.0, 2.5)
    ax.set_xticks([25.0, 20.0, 15.0, 10.0, 5.0, 2.5])
    ax.set_xticklabels(["25", "20", "15", "10", "5", "2.5"])
    set_ieee_limits(ax, ylim=(1.640, 1.652), num_yticks=5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    save_ieee_figure(fig, "fig2b_mesh_convergence", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_b2_mrr_fdtd():
    d = np.load(RES_DIR / "b2_mrr_paired.npz")
    wl_mp = d["wl_meep_um"]
    t_mp = d["trans_db_meep"]
    wl_lum = d["wl_lum_um"]
    t_lum = d["trans_db_lum"]

    # Fig 3a: Broadband 2D-FDTD MRR Spectrum
    fig, ax = create_ieee_figure()
    ax.plot(wl_mp, t_mp, "-", color=IEEE_COLORS["blue"], lw=1.3, label="Smart-PhSoC (PyMeep FDTD)")
    ax.plot(wl_lum, t_lum, "--", color=IEEE_COLORS["red"], lw=1.2, label="Ansys Lumerical FDTD")
    ax.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    ax.set_ylabel("Through-Port Transmission (dB)")
    set_ieee_limits(ax, xlim=(1.50, 1.60), ylim=(-25.0, 0.0), num_xticks=6, num_yticks=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)
    save_ieee_figure(fig, "fig3a_mrr_broadband", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 3b: Real Hz Field Map with WHITE background (RdBu_r) & dark dielectric contours
    hz = d["hz_field_meep"].T
    eps = d["eps_map_meep"].T
    vmax = float(np.percentile(np.abs(hz), 99.2))
    fig, ax = create_ieee_figure()
    extent = [-7.0, 7.0, -7.0, 7.0]
    im = ax.imshow(hz, extent=extent, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="equal")
    ax.contour(eps, levels=[5.0], extent=extent, origin="lower", colors="#222222", linewidths=0.7)
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"$y$ ($\mu$m)")
    set_ieee_limits(ax, xlim=(-7.0, 7.0), ylim=(-7.0, 7.0), num_xticks=5, num_yticks=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label(r"$H_z$ (a.u.)", fontsize=8.0)
    save_ieee_figure(fig, "fig3b_mrr_field_hz", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_b3_mzi_optimization():
    with open(RES_DIR / "b3_mzi_real_summary.json", "r", encoding="utf-8") as f:
        s = json.load(f)

    # Fig 4a: Loss Convergence (16-stage MZI, 33 parameters)
    jax_h = np.array(s["stages_16"]["jax_history"])
    nm_h = np.array(s["stages_16"]["nm_history"][:250])
    fig, ax = create_ieee_figure()
    ax.semilogy(np.arange(1, len(jax_h) + 1), np.maximum(jax_h, 1e-12), "o-", color=IEEE_COLORS["blue"], ms=2.5, markevery=5, lw=1.3, label="SAX+JAX Autodiff (Adam)")
    ax.semilogy(np.arange(1, len(nm_h) + 1), np.maximum(nm_h, 1e-12), "--", color=IEEE_COLORS["red"], lw=1.2, label="SciPy Nelder-Mead")
    ax.axhline(1e-6, color=IEEE_COLORS["grey"], ls=":", lw=1.0, label=r"Target MSE ($10^{-6}$)")
    ax.set_xlabel("Evaluations / Iterations")
    ax.set_ylabel("Mean Squared Error (MSE)")
    ax.set_xlim(0, 250)
    ax.set_xticks([0, 50, 100, 150, 200, 250])
    ax.set_ylim(1e-10, 1e0)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.5)
    save_ieee_figure(fig, "fig4a_mzi_convergence", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 4b: Evaluations to Convergence vs. MZI Stages
    stages = [2, 4, 8, 16]
    jax_it = [s[f"stages_{k}"]["jax_converged_iter"] for k in stages]
    nm_ev = [s[f"stages_{k}"]["nm_converged_eval"] for k in stages]
    x = np.arange(len(stages))
    w = 0.34
    fig, ax = create_ieee_figure()
    ax.bar(x - w / 2, jax_it, width=w, color=IEEE_COLORS["blue"], label="SAX+JAX Autodiff")
    ax.bar(x + w / 2, nm_ev, width=w, color=IEEE_COLORS["red"], label="SciPy Nelder-Mead")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k} stg\n({2*k+1}p)" for k in stages])
    ax.set_xlabel("Cascaded MZI Mesh Scale")
    ax.set_ylabel(r"Steps to MSE $< 10^{-6}$")
    set_ieee_limits(ax, ylim=(0, 300), num_yticks=7)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    save_ieee_figure(fig, "fig4b_mzi_scaling", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_suite_10_and_overhead():
    df = pd.read_csv(RES_DIR / "suite_10_oe_audited_real.csv")

    # Fig 5: Physical Discrepancy Across 10 Audited Topologies
    fig, ax = create_ieee_figure()
    ids = df["ID"].values
    errs = np.maximum(df["Rel_Err_pct"].values, 1e-4)
    colors = [IEEE_COLORS["blue"] if "FEM" in d else (IEEE_COLORS["teal"] if "FDTD" in d else IEEE_COLORS["orange"]) for d in df["Domain"]]
    ax.bar(ids, errs, color=colors, width=0.62, edgecolor="#222222", linewidth=0.5)
    ax.set_yscale("log")
    ax.set_xlabel("Audited Topology ID (Table II)")
    ax.set_ylabel("Relative Discrepancy (%)")
    ax.set_xlim(0.3, 10.7)
    ax.set_xticks(ids)
    ax.set_ylim(1e-4, 1e1)
    # Legend proxies
    from matplotlib.patches import Patch
    handles = [
        Patch(facecolor=IEEE_COLORS["blue"], edgecolor="#222222", label="FEM vs. Lumerical MODE"),
        Patch(facecolor=IEEE_COLORS["teal"], edgecolor="#222222", label="FDTD vs. Lumerical FDTD"),
        Patch(facecolor=IEEE_COLORS["orange"], edgecolor="#222222", label="JAX vs. NumPy/FD"),
    ]
    ax.legend(handles=handles, loc="lower left", frameon=True, framealpha=0.92, fontsize=7.0)
    save_ieee_figure(fig, "fig5_suite10_discrepancy", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 6: Transparent Wall-Clock Comparison (Open-Source vs. Lumerical across FEM & FDTD)
    sub = df[df["ID"] <= 8]
    fig, ax = create_ieee_figure()
    x = np.arange(len(sub))
    w = 0.36
    ax.bar(x - w / 2, sub["T_OS_s"].values, width=w, color=IEEE_COLORS["blue"], label="Smart-PhSoC (Open-Source)")
    ax.bar(x + w / 2, sub["T_Ref_s"].values, width=w, color=IEEE_COLORS["red"], label="Ansys Lumerical")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([f"#{i:02d}" for i in sub["ID"].values])
    ax.set_xlabel("Paired Electromagnetic Topology ID")
    ax.set_ylabel("Solver Wall-Clock Time (s)")
    ax.set_ylim(1.0, 200.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9)
    save_ieee_figure(fig, "fig6_solver_wallclock_paired", output_dir=str(FIG_DIR))
    plt.close(fig)


def sync_figures_to_obsidian():
    for dst in [OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2]:
        dst.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("fig*.*"):
        shutil.copy2(f, OBS_ART_FIG / f.name)
        if f.suffix in (".png", ".pdf"):
            shutil.copy2(f, OBS_ANEXOS_1 / f.name)
            shutil.copy2(f, OBS_ANEXOS_2 / f.name)
    print(f"Synced {len(list(FIG_DIR.glob('fig*.*')))} audited figure files to Obsidian & LaTeX dirs.")


if __name__ == "__main__":
    plot_b1_dispersion_and_mesh()
    plot_b2_mrr_fdtd()
    plot_b3_mzi_optimization()
    plot_suite_10_and_overhead()
    sync_figures_to_obsidian()
    print("All IEEE-standard audited figures generated successfully!")
