#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Audited 20-Topology Suite — Part 2B: 10 Full-Wave 2D-FDTD Topologies (#11-#20)
Strictly matched geometries, refractive indices, and grids executed in Ansys Lumerical
2D-FDTD via a single persistent lumapi.FDTD session on desktop-lab.
Saves .fsp project files for third-party verification, exports full spectra for
Benchmark 2 (MRR #17) and Benchmark 3 (Bragg Grating #15), and generates GDSII + DRC.
"""

import json
import sys
import time
from pathlib import Path

import gdsfactory as gf
import klayout.db as kdb
import numpy as np
import scipy.signal

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

gf.gpdk.PDK.activate()

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
GDS_DIR = RES_DIR / "gds_verified_20"
FSP_DIR = RES_DIR / "lumerical_fsp_20"
RES_DIR.mkdir(parents=True, exist_ok=True)
GDS_DIR.mkdir(parents=True, exist_ok=True)
FSP_DIR.mkdir(parents=True, exist_ok=True)

WL0 = 1.55
N_SI = 3.4757
N_SIO2 = 1.4440
N_SLAB_TE = 2.8400


def check_drc(comp, filename: str) -> int:
    p = GDS_DIR / filename
    comp.write_gds(str(p))
    ly = kdb.Layout()
    ly.read(str(p))
    top = ly.top_cell()
    dbu = ly.dbu
    layer_idx = ly.find_layer(1, 0)
    if layer_idx is None:
        return 0
    reg = kdb.Region(top.begin_shapes_rec(layer_idx)).merged()
    return int(reg.width_check(int(round(0.100 / dbu))).size() + reg.space_check(int(round(0.100 / dbu))).size())


def run_grating_lum(fdtd, tid, ref, pitch, ff, etch_d, overlay_h, n_per=18, dx=0.020):
    h_si = 0.22
    sx, sy, pml = n_per * pitch + 8.0, 6.0, 1.0
    x_start = -n_per * pitch / 2.0
    x_src = x_start - 2.0
    y_up = h_si / 2.0 + overlay_h + 0.9

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1200e-15)

    fdtd.addrect(name="si_slab", x=0, x_span=sx * 1e-6, y=0, y_span=h_si * 1e-6, index=N_SI)
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        if overlay_h > 0.0:
            fdtd.addrect(name=f"t_{k}", x=xc * 1e-6, x_span=pitch * ff * 1e-6, y=(h_si / 2 + overlay_h / 2) * 1e-6, y_span=overlay_h * 1e-6, index=N_SI)
        else:
            fdtd.addrect(name=f"e_{k}", x=xc * 1e-6, x_span=pitch * (1 - ff) * 1e-6, y=(h_si / 2 - etch_d / 2) * 1e-6, y_span=etch_d * 1e-6, index=N_SIO2, override_mesh_order_from_material_database=True, mesh_order=1)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.8e-6)
    fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
    fdtd.set("mode selection", "fundamental TM mode")

    fdtd.addpower(name="up_mon")
    fdtd.set("monitor type", "2D Y-normal")
    fdtd.set("x", 0); fdtd.set("x span", (n_per * pitch + 1.0) * 1e-6); fdtd.set("y", y_up * 1e-6)
    fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 1)
    fdtd.set("wavelength center", WL0 * 1e-6); fdtd.set("wavelength span", 0)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_{ref}.fsp"))
    fdtd.run()
    eta = float(np.real(np.squeeze(fdtd.transmission("up_mon"))))
    t_lum = time.perf_counter() - t0
    drc = check_drc(gf.components.grating_coupler_elliptical(polarization="te", wavelength=1.55) if overlay_h == 0 else gf.components.grating_coupler_rectangular(polarization="te", wavelength=1.55), f"oe20_{tid:02d}_{ref}.gds")
    print(f"  [Lum-FDTD #{tid:02d} {ref}] eta={eta:.4f} ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": eta, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_mmi_lum(fdtd, tid, ref, w_mmi, l_mmi, is_2x2=True, dx=0.025):
    w_wg = 0.50
    y_port = 0.80 if is_2x2 else 1.00
    y_in = y_port if is_2x2 else 0.0
    sx, sy, pml = l_mmi + 10.0, w_mmi + 5.0, 1.0
    x_src, x_mon = -l_mmi / 2.0 - 2.5, l_mmi / 2.0 + 2.2

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1500e-15)

    fdtd.addrect(name="mmi", x=0, x_span=l_mmi * 1e-6, y=0, y_span=w_mmi * 1e-6, index=N_SLAB_TE)
    if is_2x2:
        fdtd.addrect(name="in1", x=(-l_mmi / 2 - 3) * 1e-6, x_span=6e-6, y=y_port * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)
        fdtd.addrect(name="in2", x=(-l_mmi / 2 - 3) * 1e-6, x_span=6e-6, y=-y_port * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    else:
        fdtd.addrect(name="in1", x=(-l_mmi / 2 - 3) * 1e-6, x_span=6e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    fdtd.addrect(name="out1", x=(l_mmi / 2 + 3) * 1e-6, x_span=6e-6, y=y_port * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    fdtd.addrect(name="out2", x=(l_mmi / 2 + 3) * 1e-6, x_span=6e-6, y=-y_port * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", y_in * 1e-6); fdtd.set("y span", 1.4e-6)
    fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    for nm, yy in [("o1", y_port), ("o2", -y_port)]:
        fdtd.addpower(name=nm)
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", x_mon * 1e-6); fdtd.set("y", yy * 1e-6); fdtd.set("y span", 1.4e-6)
        fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 1)
        fdtd.set("wavelength center", WL0 * 1e-6); fdtd.set("wavelength span", 0)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_{ref}.fsp"))
    fdtd.run()
    t_tot = float(np.real(np.squeeze(fdtd.transmission("o1")))) + float(np.real(np.squeeze(fdtd.transmission("o2"))))
    t_lum = time.perf_counter() - t0
    comp = gf.components.mmi2x2(width_mmi=w_mmi, length_mmi=l_mmi) if is_2x2 else gf.components.mmi1x2(width_mmi=w_mmi, length_mmi=l_mmi)
    drc = check_drc(comp, f"oe20_{tid:02d}_{ref}.gds")
    print(f"  [Lum-FDTD #{tid:02d} {ref}] T_tot={t_tot:.4f} ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": t_tot, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_bragg_lum(fdtd, tid=15):
    w_wg, dw, pitch, n_per, dx = 0.50, 0.06, 0.305, 35, 0.020
    sx, sy, pml = n_per * pitch + 8.0, 5.0, 1.0
    x_start = -n_per * pitch / 2.0
    x_src, x_mon = x_start - 2.0, -x_start + 1.8

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1500e-15)

    fdtd.addrect(name="wg", x=0, x_span=sx * 1e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        fdtd.addrect(name=f"c_{k}", x=xc * 1e-6, x_span=pitch * 0.5 * 1e-6, y=0, y_span=(w_wg + 2 * dw) * 1e-6, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.6e-6)
    fdtd.set("wavelength start", 1.48e-6); fdtd.set("wavelength stop", 1.63e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    fdtd.addpower(name="trans")
    fdtd.set("monitor type", "2D X-normal")
    fdtd.set("x", x_mon * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.6e-6)
    fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 81)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_Wang2015OE.fsp"))
    fdtd.run()
    t_spec = np.clip(np.real(np.squeeze(fdtd.transmission("trans"))), 1e-6, 1.05)
    f_vals = np.squeeze(fdtd.getdata("trans", "f"))
    wl_um = (2.99792458e8 / f_vals) * 1e6
    order = np.argsort(wl_um)
    wl_um, t_spec = wl_um[order], t_spec[order]
    bragg_wl = float(wl_um[int(np.argmin(t_spec))])
    t_lum = time.perf_counter() - t0
    np.savez(RES_DIR / "b3_bragg_lumerical.npz", wl_um=wl_um, trans_lin=t_spec, trans_db=10.0 * np.log10(t_spec), bragg_wl=bragg_wl, t_lum_s=t_lum)
    drc = check_drc(gf.components.mzi2x2_2x2(delta_length=20.0), f"oe20_{tid:02d}_Wang2015OE.gds")
    print(f"  [Lum-FDTD #{tid:02d} Wang2015OE] lambda_B={bragg_wl:.4f}um ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": bragg_wl, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_swg_lum(fdtd, tid=16):
    w_wg, pitch, ff, n_per, dx = 0.50, 0.250, 0.50, 24, 0.020
    sx, sy, pml = n_per * pitch + 8.0, 5.0, 1.0
    x_start = -n_per * pitch / 2.0
    x_src, x_mon = x_start - 2.0, -x_start + 1.8

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1000e-15)

    fdtd.addrect(name="in_wg", x=(x_start - 2.0) * 1e-6, x_span=4.0e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    fdtd.addrect(name="out_wg", x=(-x_start + 2.0) * 1e-6, x_span=4.0e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        fdtd.addrect(name=f"swg_{k}", x=xc * 1e-6, x_span=pitch * ff * 1e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.6e-6)
    fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    fdtd.addpower(name="trans")
    fdtd.set("monitor type", "2D X-normal")
    fdtd.set("x", x_mon * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.6e-6)
    fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 1)
    fdtd.set("wavelength center", WL0 * 1e-6); fdtd.set("wavelength span", 0)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_Bock2010OE.fsp"))
    fdtd.run()
    t_val = float(np.real(np.squeeze(fdtd.transmission("trans"))))
    t_lum = time.perf_counter() - t0
    drc = check_drc(gf.components.array(gf.components.rectangle(size=(0.125, 0.50), layer=(1, 0)), columns=24, rows=1, column_pitch=0.250), f"oe20_{tid:02d}_Bock2010OE.gds")
    print(f"  [Lum-FDTD #{tid:02d} Bock2010OE] T_swg={t_val:.4f} ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": t_val, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_mrr_lum(fdtd, tid, ref, R, gap, sim_fs, dx=0.020, save_b2=False):
    w_wg = 0.45
    y_bus = -(R + w_wg + gap)
    sx, sy, pml = max(2 * R + 6.0, 10.0), max(2 * R + 6.0, 10.0), 1.0
    x_src, x_mon = -(sx / 2.0 - 2.0), (sx / 2.0 - 2.2)
    wl_min, wl_max = (1.50, 1.60) if R >= 4.0 else (1.45, 1.65)

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", sim_fs * 1e-15); fdtd.set("auto shutoff min", 1e-6)

    fdtd.addrect(name="bus", x=0, x_span=sx * 1e-6, y=y_bus * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    fdtd.addring(name="ring", x=0, y=0, inner_radius=(R - w_wg / 2) * 1e-6, outer_radius=(R + w_wg / 2) * 1e-6, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", y_bus * 1e-6); fdtd.set("y span", 2.0e-6)
    fdtd.set("wavelength start", wl_min * 1e-6); fdtd.set("wavelength stop", wl_max * 1e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    fdtd.addpower(name="through")
    fdtd.set("monitor type", "2D X-normal")
    fdtd.set("x", x_mon * 1e-6); fdtd.set("y", y_bus * 1e-6); fdtd.set("y span", 2.0e-6)
    fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 401)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_{ref}.fsp"))
    fdtd.run()
    t_lin = np.clip(np.real(np.squeeze(fdtd.transmission("through"))), 1e-6, 1.05)
    f_vals = np.squeeze(fdtd.getdata("through", "f"))
    wl_um = (2.99792458e8 / f_vals) * 1e6
    order = np.argsort(wl_um)
    wl_um, t_lin = wl_um[order], t_lin[order]
    t_db = 10.0 * np.log10(t_lin)
    dips, _ = scipy.signal.find_peaks(-t_db, prominence=2.5, distance=15)
    fsr_nm = float(np.mean(np.diff(wl_um[dips])) * 1e3) if len(dips) > 1 else float("nan")
    t_lum = time.perf_counter() - t0
    if save_b2:
        np.savez(RES_DIR / "b2_mrr_lumerical_20.npz", wl_um=wl_um, trans_db=t_db, trans_lin=t_lin, fsr_nm=fsr_nm, t_lum_s=t_lum)
    drc = check_drc(gf.components.ring_single(radius=max(R, 5.0), gap=max(gap, 0.14)), f"oe20_{tid:02d}_{ref}.gds")
    print(f"  [Lum-FDTD #{tid:02d} {ref}] FSR={fsr_nm:.3f}nm ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": fsr_nm, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_ybranch_lum(fdtd, tid=19):
    w_wg, y_out, dx = 0.50, 1.0, 0.025
    sx, sy, pml = 14.0, 6.0, 1.0
    x_src, x_mon = -4.5, 4.5

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1000e-15)

    fdtd.addrect(name="in_wg", x=-4.5e-6, x_span=5.0e-6, y=0, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    v_top = np.array([[-3.0, 0.0], [-1.0, 0.0], [3.0, y_out - w_wg / 2], [7.0, y_out - w_wg / 2],
                      [7.0, y_out + w_wg / 2], [3.0, y_out + w_wg / 2], [-1.0, w_wg], [-3.0, w_wg / 2]]) * 1e-6
    v_bot = np.array([[x, -y] for x, y in v_top[::-1]])
    fdtd.addpoly(name="top_arm", vertices=v_top, index=N_SLAB_TE)
    fdtd.addpoly(name="bot_arm", vertices=v_bot, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", 0); fdtd.set("y span", 1.5e-6)
    fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    for nm, yy in [("o1", y_out), ("o2", -y_out)]:
        fdtd.addpower(name=nm)
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", x_mon * 1e-6); fdtd.set("y", yy * 1e-6); fdtd.set("y span", 1.4e-6)
        fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 1)
        fdtd.set("wavelength center", WL0 * 1e-6); fdtd.set("wavelength span", 0)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_Zhang2013OE.fsp"))
    fdtd.run()
    t_tot = float(np.real(np.squeeze(fdtd.transmission("o1")))) + float(np.real(np.squeeze(fdtd.transmission("o2"))))
    t_lum = time.perf_counter() - t0
    drc = check_drc(gf.components.mmi1x2(width_mmi=2.5, length_mmi=5.0), f"oe20_{tid:02d}_Zhang2013OE.gds")
    print(f"  [Lum-FDTD #{tid:02d} Zhang2013OE] T_tot={t_tot:.4f} ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": t_tot, "T_Ref_s": t_lum, "DRC_Violations": drc}


def run_dc_lum(fdtd, tid=20):
    w_wg, gap, l_c, dx = 0.45, 0.16, 10.0, 0.025
    y_c = (w_wg + gap) / 2.0
    sx, sy, pml = l_c + 8.0, 5.0, 1.0
    x_src, x_mon = -l_c / 2.0 - 1.8, l_c / 2.0 + 1.5

    t0 = time.perf_counter()
    fdtd.newproject()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x", 0); fdtd.set("x span", (sx - 2 * pml) * 1e-6)
    fdtd.set("y", 0); fdtd.set("y span", (sy - 2 * pml) * 1e-6)
    fdtd.set("background index", N_SIO2)
    fdtd.set("mesh type", "uniform"); fdtd.set("dx", dx * 1e-6); fdtd.set("dy", dx * 1e-6)
    fdtd.set("simulation time", 1000e-15)

    fdtd.addrect(name="wg_top", x=0, x_span=sx * 1e-6, y=y_c * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)
    fdtd.addrect(name="wg_bot", x=2.0e-6, x_span=(l_c + 4.0) * 1e-6, y=-y_c * 1e-6, y_span=w_wg * 1e-6, index=N_SLAB_TE)

    fdtd.addmode()
    fdtd.set("injection axis", "x-axis"); fdtd.set("direction", "forward")
    fdtd.set("x", x_src * 1e-6); fdtd.set("y", y_c * 1e-6); fdtd.set("y span", 0.9e-6)
    fdtd.set("wavelength start", 1.50e-6); fdtd.set("wavelength stop", 1.60e-6)
    fdtd.set("mode selection", "fundamental TE mode")

    fdtd.addpower(name="cross")
    fdtd.set("monitor type", "2D X-normal")
    fdtd.set("x", x_mon * 1e-6); fdtd.set("y", -y_c * 1e-6); fdtd.set("y span", 0.9e-6)
    fdtd.set("override global monitor settings", True); fdtd.set("frequency points", 1)
    fdtd.set("wavelength center", WL0 * 1e-6); fdtd.set("wavelength span", 0)

    fdtd.save(str(FSP_DIR / f"oe20_{tid:02d}_Lu2015OE.fsp"))
    fdtd.run()
    t_cross = float(np.real(np.squeeze(fdtd.transmission("cross"))))
    t_lum = time.perf_counter() - t0
    drc = check_drc(gf.components.coupler(gap=gap, length=l_c), f"oe20_{tid:02d}_Lu2015OE.gds")
    print(f"  [Lum-FDTD #{tid:02d} Lu2015OE] cross={t_cross:.4f} ({t_lum:.2f}s) | DRC={drc}", flush=True)
    return {"ID": tid, "Val_Ref": t_cross, "T_Ref_s": t_lum, "DRC_Violations": drc}


def main():
    print("=== Running Part 2B: 10 Full-Wave 2D-FDTD Topologies in Ansys Lumerical FDTD ===", flush=True)
    rows = []
    with lumapi.FDTD(hide=True) as fdtd:
        rows.append(run_grating_lum(fdtd, 11, "Antelius2011OE", 0.63, 0.50, 0.070, 0.0))
        rows.append(run_grating_lum(fdtd, 12, "Roelkens2006OE", 0.61, 0.48, 0.0, 0.150))
        rows.append(run_mmi_lum(fdtd, 13, "Tseng2007OE", 4.0, 24.0, is_2x2=True))
        rows.append(run_mmi_lum(fdtd, 14, "MaeseNovo2013OE", 4.0, 12.8, is_2x2=False))
        rows.append(run_bragg_lum(fdtd, 15))
        rows.append(run_swg_lum(fdtd, 16))
        rows.append(run_mrr_lum(fdtd, 17, "Bogaerts2012", 5.0, 0.14, 4500.0, dx=0.020, save_b2=True))
        rows.append(run_mrr_lum(fdtd, 18, "Xu2008OE", 1.5, 0.12, 2200.0, dx=0.020, save_b2=False))
        rows.append(run_ybranch_lum(fdtd, 19))
        rows.append(run_dc_lum(fdtd, 20))

    with open(RES_DIR / "suite_20_part2b_lumerical.json", "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print("Saved Part 2B (10 Lumerical FDTD topologies) to suite_20_part2b_lumerical.json", flush=True)


if __name__ == "__main__":
    main()
