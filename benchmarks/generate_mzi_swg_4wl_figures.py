#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Generates 4 individual IEEE-standard white-background full-wave field maps
for ONE complete MZI-SWG node (two identical 92-tooth SWG 2x2 MMIs + smooth
U-shaped delay arm) at 4 alternating wavelengths (Lower/Upper/Lower/Upper).
Replaces the old ring-based Fig. 8 completely (ZERO rings!).
"""

import shutil
import sys
from pathlib import Path

sys.path.append("/home/segatto/Dropbox/IA/templates_graficos_ieee")

import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
from ieee_plot import IEEE_COLORS, create_ieee_figure, save_ieee_figure, set_ieee_limits

ROOT = Path(__file__).resolve().parent.parent
CS_DIR = ROOT / "results" / "case_study_fft16"
FIG_DIR = ROOT / "figures"

OBS_ART_FIG = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/06_MANUSCRITOS_E_RELATORIOS_LATEX/03_Artigo_Optics_Express_Smart_PSoC/figuras")
OBS_ANEXOS_1 = Path("/home/segatto/Dropbox/Obsidian/Smart_PSoC_Consorcio/03_ANEXOS_FIGURAS_E_GRAFICOS")
OBS_ANEXOS_2 = Path("/home/segatto/Dropbox/Obsidian/Anexos")


def main():
    d = np.load(CS_DIR / "mzi_swg_4wavelengths_routing.npz")
    eps = d["eps_map"].T
    ext = d["extent"]  # [xmin, xmax, ymin, ymax]
    wls_nm = d["wls_um"] * 1e3
    ports = [str(p) for p in d["ports"]]
    maps = [d["int_0"].T, d["int_1"].T, d["int_2"].T, d["int_3"].T]
    names = ["fig8a_mzi_swg_wl1", "fig8b_mzi_swg_wl2", "fig8c_mzi_swg_wl3", "fig8d_mzi_swg_wl4"]

    for idx, (fmap, fname) in enumerate(zip(maps, names)):
        f_norm = fmap / max(float(np.percentile(fmap, 98.5)), 1e-12)
        f_norm = np.clip(f_norm, 0.0, 1.2)

        fig, ax = create_ieee_figure()
        im = ax.imshow(
            f_norm, extent=ext, origin="lower", cmap="YlOrRd",
            norm=PowerNorm(gamma=0.55, vmin=0.0, vmax=1.0), aspect="auto"
        )
        ax.contour(eps, levels=[5.0], extent=ext, origin="lower", colors="#222222", linewidths=0.18, alpha=0.45)

        is_upper = "Upper" in ports[idx]
        ax.text(ext[1] - 1.2, 2.3, "Upper (Even)", ha="right", va="bottom", fontsize=6.6,
                fontweight="bold" if is_upper else "normal", color=IEEE_COLORS["red"] if is_upper else "#555555")
        ax.text(ext[1] - 1.2, -2.3, "Lower (Odd)", ha="right", va="top", fontsize=6.6,
                fontweight="bold" if not is_upper else "normal", color=IEEE_COLORS["red"] if not is_upper else "#555555")
        ax.text(ext[0] + 1.5, 11.8, f"{wls_nm[idx]:.1f} nm", ha="left", va="top",
                fontsize=7.2, fontweight="bold", color="#222222")

        ax.set_xlabel(r"$x$ ($\mu$m)")
        ax.set_ylabel(r"$y$ ($\mu$m)")
        set_ieee_limits(ax, xlim=(-36.0, 36.0), ylim=(-4.0, 13.0), num_xticks=5, num_yticks=5)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.ax.tick_params(labelsize=7.0)
        cbar.set_label("Norm. Intensity", fontsize=7.5)
        save_ieee_figure(fig, fname, output_dir=str(FIG_DIR))
        plt.close(fig)
        print(f"  Generated {fname} ({wls_nm[idx]:.2f} nm -> {ports[idx]})")

    for dst in (OBS_ART_FIG, OBS_ANEXOS_1, OBS_ANEXOS_2):
        dst.mkdir(parents=True, exist_ok=True)
        for nm in names:
            for ext_f in (".pdf", ".png"):
                shutil.copy2(FIG_DIR / f"{nm}{ext_f}", dst / f"{nm}{ext_f}")
    print("Synced all 4 unified MZI-SWG field figures!")


if __name__ == "__main__":
    main()
