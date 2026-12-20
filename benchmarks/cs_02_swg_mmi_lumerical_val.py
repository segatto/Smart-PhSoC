#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC End-to-End Case Study — Stage 2:
Independent Cross-Validation of the Inverse-Designed SWG 2x2 MMI & Delay Line
in Ansys Lumerical (MODE + 2D-FDTD via lumapi) on desktop-lab.
Exports exact complex S-parameters S_bar(lambda) and S_cross(lambda) + .fsp file.
"""

import json
import os
import sys
import tempfile
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
from shapely.geometry import Polygon
from skfem import Basis, ElementTriP0, Mesh
from femwell.mesh import mesh_from_OrderedDict
from femwell.maxwell.waveguide import compute_modes

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "case_study_fft16"

N_SLAB_TE = 2.8400
N_SIO2 = 1.4440
DX_UM = 0.020
W_WG = 0.50
WL_MIN, WL_MAX = 1.540, 1.562
WL_C = 1.55012


def sellmeier_si(wl_um: float) -> float:
    w2 = wl_um ** 2
    return float(np.sqrt(1.0 + 10.6684293 * w2 / (w2 - 0.301516485 ** 2) + 0.0030434748 * w2 / (w2 - 1.13475115 ** 2) + 1.54133408 * w2 / (w2 - 1104.0 ** 2)))


def sellmeier_sio2(wl_um: float) -> float:
    w2 = wl_um ** 2
    return float(np.sqrt(1.0 + 0.6961663 * w2 / (w2 - 0.0684043 ** 2) + 0.4079426 * w2 / (w2 - 0.1162414 ** 2) + 0.8974794 * w2 / (w2 - 9.896161 ** 2)))


def compute_delay_wg_ng_paired():
    """Extract exact group index n_g of 500x220 nm SOI routing waveguide in BOTH femwell and Lumerical MODE."""
    wls = np.array([1.54512, 1.55012, 1.55512])
    # 1. Femwell
    t0 = time.perf_counter()
    polys = OrderedDict([
        ("core", Polygon([(-0.25, -0.11), (0.25, -0.11), (0.25, 0.11), (-0.25, 0.11)])),
        ("clad", Polygon([(-1.3, -1.0), (1.3, -1.0), (1.3, 1.0), (-1.3, 1.0)])),
    ])
    res_map = {"core": {"resolution": 0.010, "distance": 0.05}, "clad": {"resolution": 0.06, "distance": 0.25}}
    with tempfile.TemporaryDirectory() as tmpdir:
        msh = os.path.join(tmpdir, "wg.msh")
        mesh_from_OrderedDict(polys, res_map, filename=msh, default_resolution_max=0.20)
        mesh = Mesh.load(msh)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    neff_f = []
    for wl in wls:
        eps = basis0.zeros()
        eps[basis0.get_dofs(elements="core")] = sellmeier_si(wl) ** 2
        eps[basis0.get_dofs(elements="clad")] = sellmeier_sio2(wl) ** 2
        modes = compute_modes(basis0, eps, wavelength=float(wl), num_modes=2, n_guess=2.45)
        neff_f.append(float(np.real(modes[0].n_eff)))
    neff_f = np.array(neff_f)
    ng_fem = float(neff_f[1] - WL_C * (neff_f[2] - neff_f[0]) / (wls[2] - wls[0]))
    t_fem = time.perf_counter() - t0

    # 2. Lumerical MODE
    t0 = time.perf_counter()
    neff_l = []
    with lumapi.MODE(hide=True) as mode:
        mode.addrect(name="clad", x=0, x_span=1e-6, y=0, y_span=2.6e-6, z=0, z_span=2.0e-6, index=sellmeier_sio2(WL_C), override_mesh_order_from_material_database=True, mesh_order=3)
        mode.addrect(name="core", x=0, x_span=1e-6, y=0, y_span=0.50e-6, z=0, z_span=0.22e-6, index=sellmeier_si(WL_C), override_mesh_order_from_material_database=True, mesh_order=2)
        mode.addfde()
        mode.set("solver type", "2D X normal"); mode.set("x", 0); mode.set("y", 0); mode.set("y span", 2.6e-6); mode.set("z", 0); mode.set("z span", 2.0e-6)
        mode.set("define y mesh by", "maximum mesh step"); mode.set("define z mesh by", "maximum mesh step"); mode.set("dy", 0.04e-6); mode.set("dz", 0.04e-6)
        mode.addmesh(name="cm"); mode.set("x", 0); mode.set("x span", 1e-6); mode.set("y", 0); mode.set("y span", 0.8e-6); mode.set("z", 0); mode.set("z span", 0.45e-6)
        mode.set("override x mesh", False); mode.set("dy", 0.010e-6); mode.set("dz", 0.010e-6)
        for wl in wls:
            mode.switchtolayout()
            mode.setnamed("core", "index", sellmeier_si(float(wl)))
            mode.setnamed("clad", "index", sellmeier_sio2(float(wl)))
            mode.setanalysis("wavelength", float(wl) * 1e-6)
            mode.setanalysis("number of trial modes", 3); mode.setanalysis("search", "near n"); mode.setanalysis("use max index", False); mode.setanalysis("n", 2.45)
            mode.findmodes()
            neff_l.append(float(np.real(mode.getdata("mode1", "neff")).item()))
    neff_l = np.array(neff_l)
    ng_lum = float(neff_l[1] - WL_C * (neff_l[2] - neff_l[0]) / (wls[2] - wls[0]))
    t_lum = time.perf_counter() - t0
    print(f"  [Delay WG 500x220 nm] Femwell: neff={neff_f[1]:.5f}, ng={ng_fem:.4f} ({t_fem:.2f}s) | Lumerical MODE: neff={neff_l[1]:.5f}, ng={ng_lum:.4f} ({t_lum:.2f}s)", flush=True)
    return {"neff_fem": float(neff_f[1]), "ng_fem": ng_fem, "t_fem_s": t_fem, "neff_lum": float(neff_l[1]), "ng_lum": ng_lum, "t_lum_s": t_lum}


def validate_swg_mmi_lumerical(params: dict):
    w_mmi = params["w_mmi"]
    n_periods = int(params["n_periods"])
    pitch = params["pitch"]
    ff = params["ff"]
    y_port = params["y_port"]
    w_tap = params["w_tap"]
    l_tap = params["l_tap"]
    l_mmi = n_periods * pitch
    pml = 1.0
    sx = l_mmi + 2.0 * l_tap + 8.0
    sy = w_mmi + 4.4
    x_src = -(l_mmi / 2.0 + l_tap + 2.0)
    x_mon = +(l_mmi / 2.0 + l_tap + 1.6)

    print(f"  [Lumerical 2D-FDTD] Validating inverse-designed SWG 2x2 MMI (N={n_periods}, L={l_mmi:.2f} um, dx=20 nm)...", flush=True)
    t0 = time.perf_counter()
    fsp_path = str(RES_DIR / "case_study_swg_mmi2x2_opt.fsp")

    with lumapi.FDTD(hide=True) as fdtd:
        fdtd.addfdtd()
        fdtd.set("dimension", "2D")
        fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
        fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
        fdtd.set("background index", N_SIO2)
        fdtd.set("mesh type", "uniform")
        fdtd.set("dx", DX_UM * 1e-6); fdtd.set("dy", DX_UM * 1e-6)
        fdtd.set("simulation time", 1500e-15)

        # Discrete SWG teeth
        x0 = -l_mmi / 2.0
        tooth_len = pitch * ff
        for k in range(n_periods):
            xc = x0 + (k + 0.5) * pitch
            fdtd.addrect(name=f"swg_{k}", x=xc * 1e-6, x_span=tooth_len * 1e-6, y=0, y_span=w_mmi * 1e-6, index=N_SLAB_TE)

        # Tapers + access waveguides
        for idx_s, sx_sign in enumerate((-1.0, 1.0)):
            x_edge = sx_sign * (l_mmi / 2.0)
            x_tend = sx_sign * (l_mmi / 2.0 + l_tap)
            x_wg = sx_sign * (l_mmi / 2.0 + l_tap + 3.0)
            for idx_y, sy_sign in enumerate((-1.0, 1.0)):
                yc = sy_sign * y_port
                verts = np.array([
                    [x_edge, yc - w_tap / 2.0],
                    [x_edge, yc + w_tap / 2.0],
                    [x_tend, yc + W_WG / 2.0],
                    [x_tend, yc - W_WG / 2.0],
                ]) * 1e-6
                fdtd.addpoly(name=f"tap_{idx_s}_{idx_y}", vertices=verts, index=N_SLAB_TE)
                fdtd.addrect(name=f"wg_{idx_s}_{idx_y}", x=x_wg * 1e-6, x_span=6.0e-6, y=yc * 1e-6, y_span=W_WG * 1e-6, index=N_SLAB_TE)

        # Mode source at top-left input
        fdtd.addmode()
        fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
        fdtd.set("x", x_src * 1e-6); fdtd.set("y", y_port * 1e-6); fdtd.set("y span", 1.3e-6)
        fdtd.set("wavelength start", WL_MIN * 1e-6); fdtd.set("wavelength stop", WL_MAX * 1e-6)
        fdtd.set("mode selection", "fundamental TE mode")

        # Mode expansion monitors at bar (+y_port) and cross (-y_port)
        for nm, yy in [("bar", y_port), ("cross", -y_port)]:
            fdtd.addpower(name=f"mon_{nm}")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", x_mon * 1e-6); fdtd.set("y", yy * 1e-6); fdtd.set("y span", 1.3e-6)
            fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 81)

            fdtd.addmodeexpansion(name=f"exp_{nm}")
            fdtd.set("monitor type", "2D X-normal")
            fdtd.set("x", x_mon * 1e-6); fdtd.set("y", yy * 1e-6); fdtd.set("y span", 1.3e-6)
            fdtd.set("mode selection", "fundamental TE mode")
            fdtd.setexpansion(f"out_{nm}", f"mon_{nm}")

        fdtd.save(fsp_path)
        fdtd.run()

        res_bar = fdtd.getresult("exp_bar", "expansion for out_bar")
        res_cross = fdtd.getresult("exp_cross", "expansion for out_cross")
        wl_um = np.squeeze(res_bar["lambda"]) * 1e6
        # Forward transmission S-parameter amplitude (a) and power (T_forward)
        s_bar = np.squeeze(res_bar["a"])
        s_cross = np.squeeze(res_cross["a"])
        p_bar = np.real(np.squeeze(res_bar["T_forward"]))
        p_cross = np.real(np.squeeze(res_cross["T_forward"]))

    t_lum = time.perf_counter() - t0
    order = np.argsort(wl_um)
    wl_um, s_bar, s_cross, p_bar, p_cross = wl_um[order], s_bar[order], s_cross[order], p_bar[order], p_cross[order]
    p_tot = p_bar + p_cross
    el_db = -10.0 * np.log10(np.clip(p_tot, 1e-6, 1.0))
    imb_db = np.abs(10.0 * np.log10(np.clip(p_bar, 1e-6, 1.0) / np.clip(p_cross, 1e-6, 1.0)))
    phase_diff_deg = np.degrees(np.angle(s_cross / s_bar))

    print(f"  [Lumerical 2D-FDTD] Done in {t_lum:.2f}s | EL={np.mean(el_db):.3f} dB | Imb={np.mean(imb_db):.3f} dB | Phase={np.mean(phase_diff_deg):.2f} deg", flush=True)
    np.savez(RES_DIR / "swg_mmi2x2_lumerical_val.npz", wl_um=wl_um, s_bar=s_bar, s_cross=s_cross, p_bar=p_bar, p_cross=p_cross)
    return {
        "t_lumerical_fdtd_s": t_lum,
        "mean_el_db": float(np.mean(el_db)),
        "mean_imb_db": float(np.mean(imb_db)),
        "mean_phase_diff_deg": float(np.mean(phase_diff_deg)),
        "fsp_file": fsp_path,
    }


def main():
    print("=== Case Study Stage 2: Ansys Lumerical MODE & 2D-FDTD Independent Validation ===", flush=True)
    meta = json.loads((RES_DIR / "swg_mmi2x2_meep_meta.json").read_text(encoding="utf-8"))
    ng_data = compute_delay_wg_ng_paired()
    lum_mmi = validate_swg_mmi_lumerical(meta["optimal_params"])
    out = {"delay_wg_ng": ng_data, "lumerical_swg_mmi": lum_mmi}
    (RES_DIR / "case_study_lumerical_validation.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved Stage 2 validation to case_study_lumerical_validation.json", flush=True)


if __name__ == "__main__":
    main()
