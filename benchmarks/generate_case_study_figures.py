#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Case Study (Section 6) — IEEE Publication Figure Generator
Generates all individual IEEE-standard figures (3.5 x 2.625 in, Times/STIX,
explicit axis bounds, zero subplots, zero internal labels, white-background
field maps with dark dielectric contours) and updates Fig. 5b Y-axis label.
"""

import shutil
import sys
from pathlib import Path

sys.path.append("/home/segatto/Dropbox/IA/templates_graficos_ieee")

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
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
CS_DIR = RES_DIR / "case_study_fft16"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

OBS_ART_FIG = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/03_Artigo_Optics_Express_Smart_PSoC/figuras")
OBS_ANEXOS_1 = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/03_ANEXOS_FIGURAS_E_GRAFICOS")
OBS_ANEXOS_2 = Path("/home/segatto/Dropbox/Obsidian/Anexos")


def update_fig5b_label():
    """Update Fig. 5b Y-axis label to 'Elapsed Execution Time (s)' for optical readership clarity."""
    df = pd.read_csv(RES_DIR / "suite_20_oe_audited_real.csv").sort_values("ID")
    ids = df["ID"].values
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
    ax.set_ylabel("Elapsed Execution Time (s)")
    ax.set_ylim(0.5, 100.0)
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=6.8)
    save_ieee_figure(fig, "fig5b_suite20_wallclock", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_fig6_swg_mmi():
    mp_d = np.load(CS_DIR / "swg_mmi2x2_meep_opt.npz")
    lm_d = np.load(CS_DIR / "swg_mmi2x2_lumerical_val.npz")

    # Fig 6a: Bar & Cross Transmission of Inverse-Designed SWG 2x2 MMI (PyMeep vs. Lumerical)
    fig, ax = create_ieee_figure()
    ax.plot(mp_d["wl_um"] * 1e3, 10 * np.log10(np.clip(mp_d["p_bar"], 1e-6, 1.0)), "-", color=IEEE_COLORS["blue"], lw=1.3, label="Smart-PhSoC Bar")
    ax.plot(mp_d["wl_um"] * 1e3, 10 * np.log10(np.clip(mp_d["p_cross"], 1e-6, 1.0)), "-", color=IEEE_COLORS["teal"], lw=1.3, label="Smart-PhSoC Cross")
    ax.plot(lm_d["wl_um"] * 1e3, 10 * np.log10(np.clip(lm_d["p_bar"], 1e-6, 1.0)), "--", color=IEEE_COLORS["red"], lw=1.2, label="Lumerical Bar")
    ax.plot(lm_d["wl_um"] * 1e3, 10 * np.log10(np.clip(lm_d["p_cross"], 1e-6, 1.0)), ":", color=IEEE_COLORS["orange"], lw=1.4, label="Lumerical Cross")
    ax.set_xlabel(r"Wavelength, $\lambda$ (nm)")
    ax.set_ylabel("Transmission (dB)")
    set_ieee_limits(ax, xlim=(1540.0, 1562.0), ylim=(-4.5, -2.5), num_xticks=5, num_yticks=5)
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.6)
    save_ieee_figure(fig, "fig6a_swg_mmi_spectrum", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 6b: Genuine Hz Field inside Discrete 92-Tooth SWG 2x2 MMI (White background RdBu_r)
    hz = mp_d["hz_field"].T
    eps = mp_d["eps_map"].T
    ext = mp_d["field_extent"]
    vmax = float(np.percentile(np.abs(hz), 99.0))
    fig, ax = create_ieee_figure()
    im = ax.imshow(hz, extent=ext, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    # Draw crisp dark contours ONLY on input/output waveguides and tapers (|x| > 11.05 um),
    # and a clean outer boundary + subtle shading for the 92-tooth SWG core so dense teeth
    # do not obscure the self-imaging Hz field inside the MMI.
    xs = np.linspace(ext[0], ext[1], eps.shape[1])
    eps_io = np.where(np.abs(xs)[None, :] > 11.05, eps, 1.444**2)
    ax.contour(eps_io, levels=[5.0], extent=ext, origin="lower", colors="#222222", linewidths=0.65)
    # Subtle gray tint showing the 92-tooth SWG silicon regions without hiding the field
    swg_mask = np.where((np.abs(xs)[None, :] <= 11.05) & (eps > 5.0), 1.0, np.nan)
    ax.imshow(swg_mask, extent=ext, origin="lower", cmap="Greys", vmin=0.0, vmax=2.5, alpha=0.14, aspect="auto", interpolation="nearest")
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle((-11.04, -1.80), 22.08, 3.60, fill=False, edgecolor="#222222", lw=0.65, ls="--"))
    ax.set_xlabel(r"$x$ ($\mu$m)")
    ax.set_ylabel(r"$y$ ($\mu$m)")
    set_ieee_limits(ax, xlim=(-15.0, 15.0), ylim=(-3.0, 3.0), num_xticks=7, num_yticks=5)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=7.5)
    cbar.set_label(r"$H_z$ (a.u.)", fontsize=8.0)
    save_ieee_figure(fig, "fig6b_swg_mmi_field_hz", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_fig7_fft16_itu():
    d = np.load(CS_DIR / "fft16_itu_spectra_paired.npz")
    wl_nm = d["wl_dense_um"] * 1e3
    T_mp = d["T_dense_meep"]
    T_lm = d["T_dense_lumerical"]
    target = d["target_mat"]

    # Sort ports by ITU channel wavelength order (Ch 1 .. Ch 16)
    ch_order = np.argsort([int(np.argmax(target[p])) for p in range(16)])
    palette = [IEEE_COLORS["blue"], IEEE_COLORS["teal"], IEEE_COLORS["orange"], IEEE_COLORS["purple"]]

    # Fig 7a: All 16 ITU-T channels (Smart-PhSoC)
    fig, ax = create_ieee_figure()
    for idx, p in enumerate(ch_order):
        t_db = 10.0 * np.log10(np.clip(T_mp[p], 1e-6, 1.0))
        ax.plot(wl_nm, t_db, lw=0.95, color=palette[idx % 4])
    ax.set_xlabel(r"Wavelength, $\lambda$ (nm)")
    ax.set_ylabel("Channel Transmission (dB)")
    set_ieee_limits(ax, xlim=(1544.0, 1557.0), ylim=(-40.0, 0.0), num_xticks=6, num_yticks=5)
    save_ieee_figure(fig, "fig7a_fft16_all_channels", output_dir=str(FIG_DIR))
    plt.close(fig)

    # Fig 7b: Direct Smart-PhSoC vs. Ansys Lumerical zoom around central ITU-T Ch 34 (1550.12 nm)
    # Find port assigned to channel closest to 1550.12 nm
    itu_nm = d["itu_wls_um"] * 1e3
    c_target = int(np.argmin(np.abs(itu_nm - 1550.12)))
    p_center = int(np.argmax(target[:, c_target]))
    p_adj = int(np.argmax(target[:, c_target + 1]))

    fig, ax = create_ieee_figure()
    ax.plot(wl_nm, 10.0 * np.log10(np.clip(T_mp[p_center], 1e-6, 1.0)), "-", color=IEEE_COLORS["blue"], lw=1.3, label="Smart-PhSoC Ch 34")
    ax.plot(wl_nm, 10.0 * np.log10(np.clip(T_lm[p_center], 1e-6, 1.0)), "--", color=IEEE_COLORS["red"], lw=1.2, label="Lumerical Ch 34")
    ax.plot(wl_nm, 10.0 * np.log10(np.clip(T_mp[p_adj], 1e-6, 1.0)), "-", color=IEEE_COLORS["teal"], lw=1.1, label="Smart-PhSoC Ch 35")
    ax.plot(wl_nm, 10.0 * np.log10(np.clip(T_lm[p_adj], 1e-6, 1.0)), ":", color=IEEE_COLORS["orange"], lw=1.3, label="Lumerical Ch 35")
    ax.set_xlabel(r"Wavelength, $\lambda$ (nm)")
    ax.set_ylabel("Transmission (dB)")
    set_ieee_limits(ax, xlim=(1548.5, 1551.5), ylim=(-40.0, 0.0), num_xticks=4, num_yticks=5)
    ax.legend(loc="lower center", ncol=2, frameon=True, framealpha=0.92, fontsize=6.5)
    save_ieee_figure(fig, "fig7b_fft16_lumerical_zoom", output_dir=str(FIG_DIR))
    plt.close(fig)


def plot_fig8_4wavelength_routing():
    """4 individual white-background full-wave field maps (lambda_1..lambda_4 coupling into Ports 1..4)."""
    d = np.load(CS_DIR / "field_4wavelengths_routing.npz")
    eps = d["eps_map"].T
    ext = d["extent"]
    wls_nm = d["drop_wls_um"] * 1e3
    xc_list = d["x_centers_um"]
    maps = [d["int_p1"].T, d["int_p2"].T, d["int_p3"].T, d["int_p4"].T]
    names = ["fig8a_route_p1", "fig8b_route_p2", "fig8c_route_p3", "fig8d_route_p4"]

    for idx, (fmap, fname) in enumerate(zip(maps, names)):
        # Normalize using 98.5th percentile + PowerNorm(gamma=0.55) so input bus AND selected output port stand out crisply on pure white background
        f_norm = fmap / max(float(np.percentile(fmap, 98.5)), 1e-12)
        f_norm = np.clip(f_norm, 0.0, 1.2)

        fig, ax = create_ieee_figure()
        im = ax.imshow(
            f_norm, extent=ext, origin="lower", cmap="YlOrRd",
            norm=PowerNorm(gamma=0.60, vmin=0.0, vmax=1.0), aspect="auto"
        )
        ax.contour(eps, levels=[5.0], extent=ext, origin="lower", colors="#222222", linewidths=0.55)
        # Subtle clean port markers (P1..P4) above each drop output waveguide
        for p_i, xc in enumerate(xc_list):
            fw = "bold" if p_i == idx else "normal"
            col = IEEE_COLORS["red"] if p_i == idx else "#444444"
            ax.text(xc, 4.15, f"P{p_i+1}", ha="center", va="bottom", fontsize=7.5, fontweight=fw, color=col)
        ax.text(-13.4, -4.55, f"In ({wls_nm[idx]:.1f} nm)", ha="left", va="bottom", fontsize=7.2, color="#222222")

        ax.set_xlabel(r"$x$ ($\mu$m)")
        ax.set_ylabel(r"$y$ ($\mu$m)")
        set_ieee_limits(ax, xlim=(-14.0, 14.0), ylim=(-5.0, 5.0), num_xticks=5, num_yticks=5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.2)
        cbar.set_label("Norm. Intensity", fontsize=7.5)
        save_ieee_figure(fig, fname, output_dir=str(FIG_DIR))
        plt.close(fig)
        print(f"  Generated {fname} for Port {idx+1} at lambda = {wls_nm[idx]:.2f} nm")


def sync_all():
    for dst in [OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2]:
        dst.mkdir(parents=True, exist_ok=True)
    for f in FIG_DIR.glob("fig*.*"):
        shutil.copy2(f, OBS_ART_FIG / f.name)
        if f.suffix in (".png", ".pdf"):
            shutil.copy2(f, OBS_ANEXOS_1 / f.name)
            shutil.copy2(f, OBS_ANEXOS_2 / f.name)
    print(f"Synced all Case Study figures to Obsidian & LaTeX directories.")


if __name__ == "__main__":
    update_fig5b_label()
    plot_fig6_swg_mmi()
    plot_fig7_fft16_itu()
    plot_fig8_4wavelength_routing()
    sync_all()
    print("All Section 6 IEEE figures generated successfully!")
