#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC v2.1 (20-Topology Audited Paired Suite) — Publication Figure Generator
Strictly enforces IEEE Transactions single-column standards (3.5 x 2.625 in,
Times/STIX 9pt/8pt, explicit axis bounds, zero subplots, zero internal labels,
Paul Tol colorblind-safe palette, white-background RdBu_r field maps).
100% of figures directly compare Smart-PhSoC (open-source) vs. Ansys Lumerical
(MODE / FDTD) executed on identical desktop-lab hardware with PyMeep MPI-12.
"""

import shutil
import sys
from pathlib import Path

sys.path.append("/home/segatto/Dropbox/IA/templates_graficos_ieee")

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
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


def plot_fig2_b1_slot():
    d = np.load(RES_DIR / "b1_slot_paired.npz")
    wl, nf, nl = d["wavelengths"], d["neff_femwell"], d["neff_lumerical"]

    fig, ax = create_ieee_figure()
    ax.plot(wl, nf, "o-", color=IEEE_COLORS["blue"], ms=3.5, lw=1.3, label="Smart-PhSoC (femwell FEM)")
    ax.plot(wl, nl, "s--", color=IEEE_COLORS["red"], ms=3.2, lw=1.2, label="Ansys Lumerical MODE")
    ax.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    ax.set_ylabel(r"Effective Index, $n_{\mathrm{eff}}$")
    set_ieee_limits(ax, xlim=(1.50, 1.60), ylim=(1.60, 1.70), num_xticks=6, num_yticks=6)
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)
    save_ieee_figure(fig, "fig2a_modal_dispersion", output_dir=str(FIG_DIR))
    plt.close(fig)

    res_nm, mf, ml = d["mesh_res_nm"], d["mesh_fem_neff"], d["mesh_lum_neff"]
    fig, ax = create_ieee_figure()
    ax.plot(res_nm, mf, "o-", color=IEEE_COLORS["blue"], ms=4.0, lw=1.3, label="Smart-PhSoC (femwell)")
    ax.plot(res_nm, ml, "s--", color=IEEE_COLORS["red"], ms=3.5, lw=1.2, label="Ansys Lumerical MODE")
    ax.set_xlabel("Core Mesh Resolution (nm)")
    ax.set_ylabel(r"Slot Mode $n_{\mathrm{eff}}$ at 1.55 $\mu$m")
    ax.set_xlim(25.0, 2.5)
    ax.set_xticks([25.0, 20.0, 15.0, 10.0, 5.0, 2.5])
    ax.set_xticklabels(["25", "20", "15", "10", "5", "2.5"])
    set_ieee_limits(ax, ylim=(1.640, 1.652), num_yticks=5)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    save_ieee_figure(fig, "fig2b_mesh_convergence", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_fig3_b2_mrr():
    mp_d = np.load(RES_DIR / "b2_mrr_meep_mpi.npz")
    lm_d = np.load(RES_DIR / "b2_mrr_lumerical_20.npz")

    fig, ax = create_ieee_figure()
    ax.plot(mp_d["wl_um"], mp_d["trans_db"], "-", color=IEEE_COLORS["blue"], lw=1.3, label="Smart-PhSoC (PyMeep MPI-12)")
    ax.plot(lm_d["wl_um"], lm_d["trans_db"], "--", color=IEEE_COLORS["red"], lw=1.2, label="Ansys Lumerical FDTD")
    ax.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    ax.set_ylabel("Through-Port Transmission (dB)")
    set_ieee_limits(ax, xlim=(1.50, 1.60), ylim=(-25.0, 0.0), num_xticks=6, num_yticks=6)
    ax.legend(loc="lower left", frameon=True, framealpha=0.92)
    save_ieee_figure(fig, "fig3a_mrr_broadband", output_dir=str(FIG_DIR))
    plt.close(fig)

    hz = mp_d["hz_field"].T
    eps = mp_d["eps_map"].T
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


def plot_fig4_b3_bragg():
    """New Figure 4 (Benchmark 3): 100% Paired Bragg Grating (PyMeep MPI-12 vs. Ansys Lumerical FDTD)."""
    mp_d = np.load(RES_DIR / "b3_bragg_meep_mpi.npz")
    lm_d = np.load(RES_DIR / "b3_bragg_lumerical.npz")

    fig, ax = create_ieee_figure()
    ax.plot(mp_d["wl_um"], mp_d["trans_db"], "o-", color=IEEE_COLORS["blue"], ms=2.2, markevery=4, lw=1.3, label="Smart-PhSoC (PyMeep MPI-12)")
    ax.plot(lm_d["wl_um"], lm_d["trans_db"], "--", color=IEEE_COLORS["red"], lw=1.2, label="Ansys Lumerical FDTD")
    ax.set_xlabel(r"Wavelength, $\lambda$ ($\mu$m)")
    ax.set_ylabel("Bragg Transmission (dB)")
    set_ieee_limits(ax, xlim=(1.48, 1.62), ylim=(-20.0, 0.0), num_xticks=8, num_yticks=5)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.5)
    save_ieee_figure(fig, "fig4a_bragg_spectrum", output_dir=str(FIG_DIR))
    plt.close(fig)

    hz = mp_d["hz_field"].T
    eps = mp_d["eps_map"].T
    vmax = float(np.percentile(np.abs(hz), 99.0))
    fig, ax = create_ieee_figure()
    extent = [-8.34, 8.34, -1.5, 1.5]
    im = ax.imshow(hz, extent=extent, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.contour(eps, levels=[5.0], extent=extent, origin="lower", colors="#222222", linewidths=0.6)
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"$y$ ($\mu$m)")
    set_ieee_limits(ax, xlim=(-8.0, 8.0), ylim=(-1.5, 1.5), num_xticks=5, num_yticks=4)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label(r"$H_z$ (a.u.)", fontsize=8.0)
    save_ieee_figure(fig, "fig4b_bragg_field_hz", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_fig5_suite20():
    df = pd.read_csv(RES_DIR / "suite_20_oe_audited_real.csv").sort_values("ID")
    ids = df["ID"].values
    errs = np.maximum(df["Rel_Err_pct"].values, 1e-3)
    colors = [IEEE_COLORS["blue"] if i <= 10 else IEEE_COLORS["teal"] for i in ids]

    # Fig 5a: Relative Discrepancy across all 20 paired Lumerical topologies
    fig, ax = create_ieee_figure()
    ax.bar(ids, errs, color=colors, width=0.68, edgecolor="#222222", linewidth=0.4)
    ax.set_yscale("log")
    ax.set_xlabel("Audited Topology ID (Table III)")
    ax.set_ylabel("Relative Discrepancy (%)")
    ax.set_xlim(0.2, 20.8)
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.set_ylim(1e-2, 1e1)
    handles = [
        Patch(facecolor=IEEE_COLORS["blue"], edgecolor="#222222", label="#01-#10: FEM vs. Lumerical MODE"),
        Patch(facecolor=IEEE_COLORS["teal"], edgecolor="#222222", label="#11-#20: FDTD MPI-12 vs. Lumerical"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)
    save_ieee_figure(fig, "fig5a_suite20_discrepancy", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 5b: Paired Wall-Clock Runtime across all 20 topologies (FEM + FDTD MPI-12 vs. Ansys Lumerical)
    fig, ax = create_ieee_figure()
    x = np.arange(len(ids))
    w = 0.38
    ax.bar(x - w / 2, df["T_OS_dev_s"].values, width=w, color=IEEE_COLORS["blue"], label="Smart-PhSoC (FEM / MPI-12)")
    ax.bar(x + w / 2, df["T_Ref_s"].values, width=w, color=IEEE_COLORS["red"], label="Ansys Lumerical (MODE / FDTD)")
    ax.set_yscale("log")
    ax.set_xlim(-0.7, 19.7)
    ax.set_xticks([0, 4, 9, 14, 19])
    ax.set_xticklabels(["#01", "#05", "#10", "#15", "#20"])
    ax.set_xlabel("Audited Topology ID (Table III)")
    ax.set_ylabel("Solver Wall-Clock Time (s)")
    ax.set_ylim(0.5, 100.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)
    save_ieee_figure(fig, "fig5b_suite20_wallclock", output_dir=str(FIG_DIR))
    plt.close(fig)


def sync_figures():
    for dst in [OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2]:
        dst.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("fig*.*"):
        shutil.copy2(f, OBS_ART_FIG / f.name)
        if f.suffix in (".png", ".pdf"):
            shutil.copy2(f, OBS_ANEXOS_1 / f.name)
            shutil.copy2(f, OBS_ANEXOS_2 / f.name)
    print(f"Synced {len(list(FIG_DIR.glob('fig*.*')))} figures to Obsidian & LaTeX directories.")


if __name__ == "__main__":
    plot_fig2_b1_slot()
    plot_fig3_b2_mrr()
    plot_fig4_b3_bragg()
    plot_fig5_suite20()
    sync_figures()
    print("All 20-topology IEEE figures (100% Lumerical paired) generated successfully!")
