#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC IEEE TCAD Phase 2A:
Genuine 3D-FDTD Validation & Mesh Convergence of the 92-Tooth SWG 2x2 MMI
on desktop-lab using MPI-parallel PyMeep (`mpirun -np 12`).

Physics:
  - True 220 nm SOI silicon slab (n_Si = 3.4777) in SiO2 cladding (n_SiO2 = 1.4440).
  - Exact Z-mirror symmetry (mp.Mirror(mp.Z, phase=+1)) for fundamental TE mode
    (halves 3D memory and compute with zero physical approximation).
  - Evaluates dx = 30 nm (33.3 px/um) and dx = 25 nm (40 px/um) to quantify
    3D mesh convergence and 2D-vs-3D discrepancy.
"""

import json
import time
from pathlib import Path

import meep as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "tcad_3d_swg"
if mp.am_master():
    RES_DIR.mkdir(parents=True, exist_ok=True)

N_SI = 3.4777
N_SIO2 = 1.4440
H_SI = 0.220       # 220 nm SOI thickness
W_WG = 0.500
W_MMI = 3.600
N_PER = 92
PITCH = 0.240
FF = 0.500
Y_PORT = 0.900
W_TAP = 1.100
L_TAP = 2.000
L_MMI = N_PER * PITCH  # 22.08 um

WL_MIN, WL_MAX = 1.540, 1.562
FCEN = 0.5 * (1.0 / WL_MIN + 1.0 / WL_MAX)
DF = (1.0 / WL_MIN - 1.0 / WL_MAX)


def log(msg: str):
    if mp.am_master():
        print(msg, flush=True)


def run_3d_meep(dx_nm: float, n_freq: int = 15):
    res_px = 1000.0 / dx_nm
    pml = 0.8
    sx = L_MMI + 2.0 * L_TAP + 5.6
    sy = W_MMI + 3.2
    sz = 1.80  # +/- 0.90 um around 220 nm Si core (with Z-mirror symmetry)
    x_src = -(L_MMI / 2.0 + L_TAP + 1.4)
    x_mon = +(L_MMI / 2.0 + L_TAP + 1.2)

    si = mp.Medium(index=N_SI)
    sio2 = mp.Medium(index=N_SIO2)
    cell = mp.Vector3(sx, sy, sz)
    sym = [mp.Mirror(mp.Z, phase=+1)]  # Exact TE symmetry (Hz even, Ez odd)

    src = [
        mp.EigenModeSource(
            src=mp.GaussianSource(FCEN, fwidth=0.08),
            center=mp.Vector3(x_src, Y_PORT, 0),
            size=mp.Vector3(0, 1.3, 0.9),
            eig_band=1,
            eig_parity=mp.EVEN_Z + mp.ODD_Y,
            eig_match_freq=True,
        )
    ]

    # 1. Reference straight waveguide normalization
    t0 = time.perf_counter()
    sim_r = mp.Simulation(
        cell_size=cell,
        boundary_layers=[mp.PML(pml)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_WG, H_SI), center=mp.Vector3(0, Y_PORT, 0), material=si)],
        default_material=sio2,
        sources=src,
        resolution=res_px,
        symmetries=sym,
        eps_averaging=True,
    )
    fr_r = sim_r.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, Y_PORT, 0), size=mp.Vector3(0, 1.3, 0.9)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(15, mp.Ey, mp.Vector3(x_mon, Y_PORT, 0), 1e-3))
    res_r = sim_r.get_eigenmode_coefficients(fr_r, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y)
    a_in = np.array(res_r.alpha[0, :, 0])
    freqs = np.array(mp.get_flux_freqs(fr_r))
    sim_r.reset_meep()
    t_norm = time.perf_counter() - t0
    log(f"  [3D Meep dx={dx_nm:.0f}nm] Normalization pass done in {t_norm:.2f} s")

    # 2. Full 3D 92-tooth SWG 2x2 MMI
    geom = []
    x0 = -L_MMI / 2.0
    tooth_len = PITCH * FF
    for k in range(N_PER):
        xc = x0 + (k + 0.5) * PITCH
        geom.append(mp.Block(size=mp.Vector3(tooth_len, W_MMI, H_SI), center=mp.Vector3(xc, 0, 0), material=si))
    for sx_sign in (-1.0, 1.0):
        x_mmi_edge = sx_sign * (L_MMI / 2.0)
        x_tap_end = sx_sign * (L_MMI / 2.0 + L_TAP)
        x_wg_ctr = sx_sign * (L_MMI / 2.0 + L_TAP + 2.5)
        for sy_sign in (-1.0, 1.0):
            yc = sy_sign * Y_PORT
            verts = [
                mp.Vector3(x_mmi_edge, yc - W_TAP / 2.0, -H_SI / 2.0),
                mp.Vector3(x_mmi_edge, yc + W_TAP / 2.0, -H_SI / 2.0),
                mp.Vector3(x_tap_end, yc + W_WG / 2.0, -H_SI / 2.0),
                mp.Vector3(x_tap_end, yc - W_WG / 2.0, -H_SI / 2.0),
            ]
            geom.append(mp.Prism(vertices=verts, height=H_SI, material=si))
            geom.append(mp.Block(size=mp.Vector3(5.0, W_WG, H_SI), center=mp.Vector3(x_wg_ctr, yc, 0), material=si))

    t1 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=[mp.PML(pml)],
        geometry=geom,
        default_material=sio2,
        sources=src,
        resolution=res_px,
        symmetries=sym,
        eps_averaging=True,
    )
    fr_bar = sim.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, +Y_PORT, 0), size=mp.Vector3(0, 1.3, 0.9)))
    fr_crs = sim.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, -Y_PORT, 0), size=mp.Vector3(0, 1.3, 0.9)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ey, mp.Vector3(x_mon, +Y_PORT, 0), 1e-3))
    t_dev = time.perf_counter() - t1

    c_bar = np.array(sim.get_eigenmode_coefficients(fr_bar, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y).alpha[0, :, 0])
    c_crs = np.array(sim.get_eigenmode_coefficients(fr_crs, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y).alpha[0, :, 0])
    sim.reset_meep()

    s_bar = c_bar / a_in
    s_crs = c_crs / a_in
    p_bar = np.abs(s_bar) ** 2
    p_crs = np.abs(s_crs) ** 2
    wl_um = 1.0 / freqs
    el_db = -10.0 * np.log10(np.clip(p_bar + p_crs, 1e-6, 1.0))
    imb_db = np.abs(10.0 * np.log10(np.clip(p_bar, 1e-6, 1.0) / np.clip(p_crs, 1e-6, 1.0)))
    phase_deg = np.degrees(np.angle(s_crs / s_bar))

    out = {
        "dx_nm": dx_nm,
        "t_norm_s": round(t_norm, 2),
        "t_dev_s": round(t_dev, 2),
        "t_total_s": round(t_norm + t_dev, 2),
        "mean_el_db": round(float(np.mean(el_db)), 4),
        "mean_imb_db": round(float(np.mean(imb_db)), 4),
        "mean_phase_deg": round(float(np.mean(phase_deg)), 3),
        "wl_um": wl_um.tolist(),
        "p_bar": p_bar.tolist(),
        "p_crs": p_crs.tolist(),
    }
    log(f"  [3D Meep dx={dx_nm:.0f}nm] Device={t_dev:.2f}s | EL={out['mean_el_db']:.3f} dB | Imb={out['mean_imb_db']:.3f} dB | Phase={out['mean_phase_deg']:.2f} deg")
    return out


def main():
    log("=== Starting 3D-FDTD PyMeep MPI-12 Validation of 92-Tooth SWG 2x2 MMI ===")
    results = []
    for dx in (30.0, 25.0):
        results.append(run_3d_meep(dx_nm=dx, n_freq=15))
    if mp.am_master():
        out_path = RES_DIR / "swg_mmi_3d_meep_results.json"
        out_path.write_text(json.dumps({"solver": "PyMeep 3D-FDTD (MPI-12)", "runs": results}, indent=2), encoding="utf-8")
        log(f"Saved 3D-FDTD PyMeep results to {out_path}")


if __name__ == "__main__":
    main()
