#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC IEEE TCAD Phase 2B:
Independent Ansys Lumerical 3D-FDTD Validation of the 92-Tooth SWG 2x2 MMI
on desktop-lab via headless `lumapi.FDTD`.
Matches exact 220 nm SOI geometry, n_Si=3.4777, n_SiO2=1.4440, and Z-mirror TE symmetry.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/segatto/lumerical/v261/api/python")
import lumapi

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "tcad_3d_swg"
RES_DIR.mkdir(parents=True, exist_ok=True)

N_SI = 3.4777
N_SIO2 = 1.4440
H_SI = 0.220e-6
W_WG = 0.500e-6
W_MMI = 3.600e-6
N_PER = 92
PITCH = 0.240e-6
FF = 0.500
Y_PORT = 0.900e-6
W_TAP = 1.100e-6
L_TAP = 2.000e-6
L_MMI = N_PER * PITCH


def run_3d_lumerical(dx_nm: float):
    dx = dx_nm * 1e-9
    sx = L_MMI + 2.0 * L_TAP + 4.4e-6
    sy = W_MMI + 2.4e-6
    sz = 1.60e-6
    x_src = -(L_MMI / 2.0 + L_TAP + 1.2e-6)
    x_mon = +(L_MMI / 2.0 + L_TAP + 1.0e-6)
    fsp_path = str(RES_DIR / f"swg_mmi_3d_lum_dx{int(dx_nm)}nm.fsp")

    t0 = time.perf_counter()
    with lumapi.FDTD(hide=True) as fdtd:
        fdtd.addfdtd()
        fdtd.set("dimension", "3D")
        fdtd.set("x", 0.0)
        fdtd.set("x span", sx)
        fdtd.set("y", 0.0)
        fdtd.set("y span", sy)
        fdtd.set("z", 0.0)
        fdtd.set("z span", sz)
        fdtd.set("z min bc", "Symmetric")  # Exact TE parity
        fdtd.set("background index", N_SIO2)
        fdtd.set("mesh type", "uniform")
        fdtd.set("dx", dx)
        fdtd.set("dy", dx)
        fdtd.set("dz", dx)
        fdtd.set("simulation time", 1500e-15)
        fdtd.set("auto shutoff min", 1e-4)

        # 92 discrete SWG teeth
        x0 = -L_MMI / 2.0
        tooth_len = PITCH * FF
        for k in range(N_PER):
            xc = x0 + (k + 0.5) * PITCH
            fdtd.addrect()
            fdtd.set("name", f"t_{k}")
            fdtd.set("x", xc)
            fdtd.set("x span", tooth_len)
            fdtd.set("y", 0.0)
            fdtd.set("y span", W_MMI)
            fdtd.set("z", 0.0)
            fdtd.set("z span", H_SI)
            fdtd.set("index", N_SI)

        # Tapers + access waveguides
        for sx_sign in (-1.0, 1.0):
            x_edge = sx_sign * (L_MMI / 2.0)
            x_tend = sx_sign * (L_MMI / 2.0 + L_TAP)
            x_wg = sx_sign * (L_MMI / 2.0 + L_TAP + 2.5e-6)
            for sy_sign in (-1.0, 1.0):
                yc = sy_sign * Y_PORT
                verts = np.array([
                    [x_edge, yc - W_TAP / 2.0],
                    [x_edge, yc + W_TAP / 2.0],
                    [x_tend, yc + W_WG / 2.0],
                    [x_tend, yc - W_WG / 2.0],
                ])
                fdtd.addpoly()
                fdtd.set("vertices", verts)
                fdtd.set("z", 0.0)
                fdtd.set("z span", H_SI)
                fdtd.set("index", N_SI)

                fdtd.addrect()
                fdtd.set("x", x_wg)
                fdtd.set("x span", 5.0e-6)
                fdtd.set("y", yc)
                fdtd.set("y span", W_WG)
                fdtd.set("z", 0.0)
                fdtd.set("z span", H_SI)
                fdtd.set("index", N_SI)

        # Mode source (fundamental TE)
        fdtd.addmode()
        fdtd.set("name", "src")
        fdtd.set("injection axis", "x-axis")
        fdtd.set("direction", "Forward")
        fdtd.set("x", x_src)
        fdtd.set("y", Y_PORT)
        fdtd.set("y span", 1.3e-6)
        fdtd.set("z", 0.0)
        fdtd.set("z span", 0.9e-6)
        fdtd.set("wavelength start", 1.540e-6)
        fdtd.set("wavelength stop", 1.562e-6)
        fdtd.set("mode selection", "fundamental TE mode")

        # Output mode expansion monitors (Bar and Cross)
        for name, yc in (("bar", +Y_PORT), ("crs", -Y_PORT)):
            fdtd.addpower()
            fdtd.set("name", f"mon_{name}")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", x_mon)
            fdtd.set("y", yc)
            fdtd.set("y span", 1.3e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 0.9e-6)
            fdtd.set("override global monitor settings", 1)
            fdtd.set("frequency points", 15)

            fdtd.addmodeexpansion()
            fdtd.set("name", f"exp_{name}")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", x_mon)
            fdtd.set("y", yc)
            fdtd.set("y span", 1.3e-6)
            fdtd.set("z", 0.0)
            fdtd.set("z span", 0.9e-6)
            fdtd.set("override global monitor settings", 1)
            fdtd.set("frequency points", 15)
            fdtd.set("mode selection", "fundamental TE mode")
            fdtd.setexpansion(name, f"mon_{name}")

        fdtd.save(fsp_path)
        t_run0 = time.perf_counter()
        fdtd.run()
        t_run = time.perf_counter() - t_run0

        eb = fdtd.getresult("exp_bar", "expansion for bar")
        ec = fdtd.getresult("exp_crs", "expansion for crs")
        wl_um = (np.squeeze(eb["lambda"]) * 1e6).astype(float)
        t_bar = np.squeeze(eb["T_forward"]).astype(float)
        t_crs = np.squeeze(ec["T_forward"]).astype(float)
        a_bar = np.squeeze(eb["a"])
        a_crs = np.squeeze(ec["a"])
        phase_deg = np.degrees(np.angle(a_crs / a_bar))

    el_db = -10.0 * np.log10(np.clip(t_bar + t_crs, 1e-6, 1.0))
    imb_db = np.abs(10.0 * np.log10(np.clip(t_bar, 1e-6, 1.0) / np.clip(t_crs, 1e-6, 1.0)))
    out = {
        "dx_nm": dx_nm,
        "t_run_s": round(t_run, 2),
        "t_total_s": round(time.perf_counter() - t0, 2),
        "mean_el_db": round(float(np.mean(el_db)), 4),
        "mean_imb_db": round(float(np.mean(imb_db)), 4),
        "mean_phase_deg": round(float(np.mean(phase_deg)), 3),
        "wl_um": wl_um.tolist(),
        "p_bar": t_bar.tolist(),
        "p_crs": t_crs.tolist(),
        "fsp_file": fsp_path,
    }
    print(f"  [3D Lumerical dx={dx_nm:.0f}nm] Run={t_run:.2f}s | EL={out['mean_el_db']:.3f} dB | Imb={out['mean_imb_db']:.3f} dB | Phase={out['mean_phase_deg']:.2f} deg", flush=True)
    return out


def main():
    print("=== Starting Independent Ansys Lumerical 3D-FDTD Validation of 92-Tooth SWG 2x2 MMI ===", flush=True)
    runs = []
    for dx in (30.0, 25.0):
        runs.append(run_3d_lumerical(dx))
    out_path = RES_DIR / "swg_mmi_3d_lumerical_results.json"
    out_path.write_text(json.dumps({"solver": "Ansys Lumerical 3D-FDTD", "runs": runs}, indent=2), encoding="utf-8")
    print(f"Saved 3D-FDTD Lumerical results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
