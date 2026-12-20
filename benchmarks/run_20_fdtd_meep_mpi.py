#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Audited 20-Topology Suite — Part 2A: 10 Full-Wave 2D-FDTD Topologies (#11-#20)
Executed in PARALLEL via `mpirun -np 12` using PyMeep on desktop-lab (matching
Lumerical FDTD's multi-core execution on the same Intel Core i9-12900KF CPU).
Records device-only FDTD time AND reference-normalization time transparently.
Also exports full broadband spectra & Hz field snapshots for Benchmark 2 (MRR #17)
and Benchmark 3 (Bragg Grating #15 -> new Figure 4).
"""

import json
import time
from pathlib import Path

import meep as mp
import numpy as np
import scipy.signal

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results"
if mp.am_master():
    RES_DIR.mkdir(parents=True, exist_ok=True)

WL0 = 1.55
N_SI = 3.4757
N_SIO2 = 1.4440
N_SLAB_TE = 2.8400
C_UM_PER_FS = 0.299792458


def log(msg: str):
    if mp.am_master():
        print(msg, flush=True)


def run_grating(tid, ref, topo, pitch, ff, etch_d, overlay_h, n_per=18, dx=0.020):
    h_si = 0.22
    sx = n_per * pitch + 8.0
    sy = 6.0
    pml = 1.0
    x_start = -n_per * pitch / 2.0
    x_src = x_start - 2.0
    y_up = h_si / 2.0 + overlay_h + 0.9
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    si_m, ox_m = mp.Medium(index=N_SI), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.8, 0), eig_band=1)]

    # Reference slab
    t_r0 = time.perf_counter()
    geom_ref = [mp.Block(size=mp.Vector3(mp.inf, h_si, mp.inf), center=mp.Vector3(0, 0, 0), material=si_m)]
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom_ref, default_material=ox_m, sources=src, resolution=res, eps_averaging=True)
    fr_in = sim_r.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_start - 0.8, 0, 0), size=mp.Vector3(0, 1.8, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Ez, mp.Vector3(x_start - 0.8, 0, 0), 1e-4))
    p_in = float(mp.get_fluxes(fr_in)[0])
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    # Device run
    t0 = time.perf_counter()
    geom = list(geom_ref)
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        if overlay_h > 0.0:
            geom.append(mp.Block(size=mp.Vector3(pitch * ff, overlay_h, mp.inf), center=mp.Vector3(xc, h_si / 2.0 + overlay_h / 2.0, 0), material=si_m))
        else:
            geom.append(mp.Block(size=mp.Vector3(pitch * (1.0 - ff), etch_d, mp.inf), center=mp.Vector3(xc, h_si / 2.0 - etch_d / 2.0, 0), material=ox_m))
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=ox_m, sources=src, resolution=res, eps_averaging=True)
    fr_up = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(0, y_up, 0), size=mp.Vector3(n_per * pitch + 1.0, 0, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Ez, mp.Vector3(0, y_up, 0), 1e-4))
    eta = max(0.0, min(1.0, float(mp.get_fluxes(fr_up)[0]) / max(p_in, 1e-12)))
    t_dev = time.perf_counter() - t0
    sim.reset_meep()
    log(f"  [MPI-Meep #{tid:02d} {ref}] eta={eta:.4f} | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": ref, "Topology": topo, "Metric": "Upward eta", "Val_OS": eta, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_mmi(tid, ref, topo, w_mmi, l_mmi, is_2x2=True, dx=0.025):
    w_wg = 0.50
    y_port = 0.80 if is_2x2 else 1.00
    y_in = y_port if is_2x2 else 0.0
    sx, sy, pml = l_mmi + 10.0, w_mmi + 5.0, 1.0
    x_src = -l_mmi / 2.0 - 2.5
    x_mon = l_mmi / 2.0 + 2.2
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.06), center=mp.Vector3(x_src, y_in, 0), size=mp.Vector3(0, 1.4, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_in, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, y_in, 0), size=mp.Vector3(0, 1.4, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, y_in, 0), 1e-4))
    p_in = float(mp.get_fluxes(fr_r)[0])
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    geom = [mp.Block(size=mp.Vector3(l_mmi, w_mmi, mp.inf), center=mp.Vector3(0, 0, 0), material=core)]
    if is_2x2:
        geom += [
            mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(-l_mmi / 2 - 3, y_port, 0), material=core),
            mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(-l_mmi / 2 - 3, -y_port, 0), material=core),
        ]
    else:
        geom += [mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(-l_mmi / 2 - 3, 0, 0), material=core)]
    geom += [
        mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(l_mmi / 2 + 3, y_port, 0), material=core),
        mp.Block(size=mp.Vector3(6.0, w_wg, mp.inf), center=mp.Vector3(l_mmi / 2 + 3, -y_port, 0), material=core),
    ]
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    f1 = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, y_port, 0), size=mp.Vector3(0, 1.4, 0)))
    f2 = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -y_port, 0), size=mp.Vector3(0, 1.4, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_port, 0), 1e-4))
    t_tot = (float(mp.get_fluxes(f1)[0]) + float(mp.get_fluxes(f2)[0])) / max(p_in, 1e-12)
    t_dev = time.perf_counter() - t0
    sim.reset_meep()
    log(f"  [MPI-Meep #{tid:02d} {ref}] T_tot={t_tot:.4f} | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": ref, "Topology": topo, "Metric": "Total T", "Val_OS": t_tot, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_bragg_b3(tid=15):
    """#15 Wang2015OE Sidewall Bragg Grating — also exports full spectrum & Hz field for Benchmark 3 / Figure 4!"""
    w_wg, dw, pitch, n_per, dx = 0.50, 0.06, 0.305, 35, 0.020
    sx, sy, pml = n_per * pitch + 8.0, 5.0, 1.0
    x_start = -n_per * pitch / 2.0
    x_src, x_mon = x_start - 2.0, -x_start + 1.8
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.08), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.6, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, 0, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, 0.06, 81, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.6, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    p_ref = np.array(mp.get_fluxes(fr_r))
    freqs = np.array(mp.get_flux_freqs(fr_r))
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    geom = [mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, 0, 0), material=core)]
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        geom.append(mp.Block(size=mp.Vector3(pitch * 0.5, w_wg + 2 * dw, mp.inf), center=mp.Vector3(xc, 0, 0), material=core))
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_t = sim.add_flux(fcen, 0.06, 81, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.6, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    t_spec = np.clip(np.array(mp.get_fluxes(fr_t)) / np.maximum(p_ref, 1e-12), 1e-6, 1.05)
    t_dev = time.perf_counter() - t0

    # Capture steady-state Bragg stopband field at lambda_B
    wl_um = 1.0 / freqs
    order = np.argsort(wl_um)
    wl_um, t_spec = wl_um[order], t_spec[order]
    bragg_wl = float(wl_um[int(np.argmin(t_spec))])
    sim.reset_meep()

    # Quick CW snapshot at Bragg wavelength for white-background Figure 4b
    sim_cw = mp.Simulation(
        cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad,
        sources=[mp.EigenModeSource(src=mp.ContinuousSource(frequency=1.0 / bragg_wl, width=5.0), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.6, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y)],
        resolution=res, eps_averaging=True,
    )
    sim_cw.run(until=90.0)
    hz_arr = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Hz)
    eps_arr = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Dielectric)
    sim_cw.reset_meep()

    if mp.am_master():
        np.savez(RES_DIR / "b3_bragg_meep_mpi.npz", wl_um=wl_um, trans_lin=t_spec, trans_db=10.0 * np.log10(t_spec), bragg_wl=bragg_wl, hz_field=hz_arr, eps_map=eps_arr, t_dev_s=t_dev, t_total_s=t_dev + t_ref_norm)
    log(f"  [MPI-Meep #{tid:02d} Wang2015OE] lambda_B={bragg_wl:.4f}um | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": "Wang2015OE", "Topology": "Sidewall Bragg Grating (35 per.)", "Metric": "Bragg lambda_B (um)", "Val_OS": bragg_wl, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_swg(tid=16):
    """#16 Bock2010OE Subwavelength Grating (SWG) Waveguide (pitch=250nm, ff=0.5, dx=20nm compliant with Auditor!)."""
    w_wg, pitch, ff, n_per, dx = 0.50, 0.250, 0.50, 24, 0.020
    sx, sy, pml = n_per * pitch + 8.0, 5.0, 1.0
    x_start = -n_per * pitch / 2.0
    x_src, x_mon = x_start - 2.0, -x_start + 1.8
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.06), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.6, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, 0, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.6, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    p_in = float(mp.get_fluxes(fr_r)[0])
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    geom = [
        mp.Block(size=mp.Vector3(4.0, w_wg, mp.inf), center=mp.Vector3(x_start - 2.0, 0, 0), material=core),
        mp.Block(size=mp.Vector3(4.0, w_wg, mp.inf), center=mp.Vector3(-x_start + 2.0, 0, 0), material=core),
    ]
    for k in range(n_per):
        xc = x_start + (k + 0.5) * pitch
        geom.append(mp.Block(size=mp.Vector3(pitch * ff, w_wg, mp.inf), center=mp.Vector3(xc, 0, 0), material=core))
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_t = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.6, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    t_val = float(mp.get_fluxes(fr_t)[0]) / max(p_in, 1e-12)
    t_dev = time.perf_counter() - t0
    sim.reset_meep()
    log(f"  [MPI-Meep #{tid:02d} Bock2010OE] T_swg={t_val:.4f} | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": "Bock2010OE", "Topology": "SWG Periodic Waveguide (250nm pitch)", "Metric": "Trans. T @ 1.55um", "Val_OS": t_val, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_mrr(tid, ref, topo, R, gap, sim_fs, dx=0.020, save_b2=False):
    w_wg = 0.45
    y_bus = -(R + w_wg + gap)
    sx = max(2 * R + 6.0, 10.0)
    sy = max(2 * R + 6.0, 10.0)
    pml = 1.0
    x_src = -(sx / 2.0 - 2.0)
    x_mon = (sx / 2.0 - 2.2)
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    wl_min, wl_max = (1.50, 1.60) if R >= 4.0 else (1.45, 1.65)
    fcen = 0.5 * (1.0 / wl_min + 1.0 / wl_max)
    df = 1.0 / wl_min - 1.0 / wl_max
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=df * 1.4), center=mp.Vector3(x_src, y_bus, 0), size=mp.Vector3(0, 2.0, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_bus, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, df, 401, mp.FluxRegion(center=mp.Vector3(x_mon, y_bus, 0), size=mp.Vector3(0, 2.0, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_bus, 0), 1e-4))
    p_ref = np.array(mp.get_fluxes(fr_r))
    freqs = np.array(mp.get_flux_freqs(fr_r))
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_bus, 0), material=core),
        mp.Cylinder(radius=R + w_wg / 2.0, center=mp.Vector3(0, 0, 0), height=mp.inf, material=core),
        mp.Cylinder(radius=R - w_wg / 2.0, center=mp.Vector3(0, 0, 0), height=mp.inf, material=clad),
    ]
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_t = sim.add_flux(fcen, df, 401, mp.FluxRegion(center=mp.Vector3(x_mon, y_bus, 0), size=mp.Vector3(0, 2.0, 0)))
    sim.run(until=sim_fs * C_UM_PER_FS)
    t_lin = np.clip(np.array(mp.get_fluxes(fr_t)) / np.maximum(p_ref, 1e-12), 1e-6, 1.05)
    t_dev = time.perf_counter() - t0
    hz_arr = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Hz) if save_b2 else None
    eps_arr = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Dielectric) if save_b2 else None
    sim.reset_meep()

    wl_um = 1.0 / freqs
    order = np.argsort(wl_um)
    wl_um, t_lin = wl_um[order], t_lin[order]
    t_db = 10.0 * np.log10(t_lin)
    dips, _ = scipy.signal.find_peaks(-t_db, prominence=2.5, distance=15)
    fsr_nm = float(np.mean(np.diff(wl_um[dips])) * 1e3) if len(dips) > 1 else float("nan")
    if save_b2 and mp.am_master():
        np.savez(RES_DIR / "b2_mrr_meep_mpi.npz", wl_um=wl_um, trans_db=t_db, trans_lin=t_lin, fsr_nm=fsr_nm, hz_field=hz_arr, eps_map=eps_arr, t_dev_s=t_dev, t_total_s=t_dev + t_ref_norm)
    log(f"  [MPI-Meep #{tid:02d} {ref}] FSR={fsr_nm:.3f}nm | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": ref, "Topology": topo, "Metric": "FSR (nm)", "Val_OS": fsr_nm, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_ybranch(tid=19):
    """#19 Zhang2013OE Compact Low-Loss Y-Junction Splitter."""
    w_wg, l_taper, l_sep, y_out, dx = 0.50, 2.0, 5.0, 1.0, 0.025
    sx, sy, pml = 14.0, 6.0, 1.0
    x_src, x_mon = -4.5, 4.5
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.06), center=mp.Vector3(x_src, 0, 0), size=mp.Vector3(0, 1.5, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, 0, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, 0, 0), size=mp.Vector3(0, 1.5, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, 0, 0), 1e-4))
    p_in = float(mp.get_fluxes(fr_r)[0])
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    # Clean polygonal Y-junction (input wg -> 2-um linear flare -> 2 angled arms -> straight outputs)
    verts_top = [mp.Vector3(-3.0, 0.0), mp.Vector3(-1.0, 0.0), mp.Vector3(3.0, y_out - w_wg / 2), mp.Vector3(7.0, y_out - w_wg / 2),
                 mp.Vector3(7.0, y_out + w_wg / 2), mp.Vector3(3.0, y_out + w_wg / 2), mp.Vector3(-1.0, w_wg), mp.Vector3(-3.0, w_wg / 2)]
    verts_bot = [mp.Vector3(v.x, -v.y) for v in reversed(verts_top)]
    geom = [
        mp.Block(size=mp.Vector3(5.0, w_wg, mp.inf), center=mp.Vector3(-4.5, 0, 0), material=core),
        mp.Prism(vertices=verts_top, height=mp.inf, material=core),
        mp.Prism(vertices=verts_bot, height=mp.inf, material=core),
    ]
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    f1 = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, y_out, 0), size=mp.Vector3(0, 1.4, 0)))
    f2 = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -y_out, 0), size=mp.Vector3(0, 1.4, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_out, 0), 1e-4))
    t_tot = (float(mp.get_fluxes(f1)[0]) + float(mp.get_fluxes(f2)[0])) / max(p_in, 1e-12)
    t_dev = time.perf_counter() - t0
    sim.reset_meep()
    log(f"  [MPI-Meep #{tid:02d} Zhang2013OE] T_tot={t_tot:.4f} | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": "Zhang2013OE", "Topology": "Compact SOI Y-Junction Splitter", "Metric": "Total T", "Val_OS": t_tot, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def run_dc(tid=20):
    """#20 Lu2015OE Silicon Directional Coupler (w=450nm, gap=160nm, L=10um)."""
    w_wg, gap, l_c, dx = 0.45, 0.16, 10.0, 0.025
    y_c = (w_wg + gap) / 2.0
    sx, sy, pml = l_c + 8.0, 5.0, 1.0
    x_src, x_mon = -l_c / 2.0 - 1.8, l_c / 2.0 + 1.5
    res = int(round(1.0 / dx))
    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    fcen = 1.0 / WL0
    src = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=0.06), center=mp.Vector3(x_src, y_c, 0), size=mp.Vector3(0, 0.9, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    t_r0 = time.perf_counter()
    sim_r = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=[mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_c, 0), material=core)], default_material=clad, sources=src, resolution=res, eps_averaging=True)
    fr_r = sim_r.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, y_c, 0), size=mp.Vector3(0, 0.9, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, y_c, 0), 1e-4))
    p_in = float(mp.get_fluxes(fr_r)[0])
    sim_r.reset_meep()
    t_ref_norm = time.perf_counter() - t_r0

    t0 = time.perf_counter()
    geom = [
        mp.Block(size=mp.Vector3(mp.inf, w_wg, mp.inf), center=mp.Vector3(0, y_c, 0), material=core),
        mp.Block(size=mp.Vector3(l_c + 4.0, w_wg, mp.inf), center=mp.Vector3(2.0, -y_c, 0), material=core),
    ]
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src, resolution=res, eps_averaging=True)
    f_bar = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, y_c, 0), size=mp.Vector3(0, 0.9, 0)))
    f_cross = sim.add_flux(fcen, 0, 1, mp.FluxRegion(center=mp.Vector3(x_mon, -y_c, 0), size=mp.Vector3(0, 0.9, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_c, 0), 1e-4))
    t_bar = float(mp.get_fluxes(f_bar)[0]) / max(p_in, 1e-12)
    t_cross = float(mp.get_fluxes(f_cross)[0]) / max(p_in, 1e-12)
    t_dev = time.perf_counter() - t0
    sim.reset_meep()
    log(f"  [MPI-Meep #{tid:02d} Lu2015OE] T_tot={t_bar+t_cross:.4f} (cross={t_cross:.4f}) | t_dev={t_dev:.2f}s (+ref={t_ref_norm:.2f}s)")
    return {"ID": tid, "Ref": "Lu2015OE", "Topology": "SOI Directional Coupler (gap 160nm)", "Metric": "Cross Coupling kappa^2", "Val_OS": t_cross, "T_OS_dev_s": t_dev, "T_OS_total_s": t_dev + t_ref_norm}


def main():
    log(f"=== Running Part 2A: 10 Full-Wave 2D-FDTD Topologies in PyMeep MPI ({mp.count_processors()} processes) ===")
    rows = [
        run_grating(11, "Antelius2011OE", "SOI Surface Grating Coupler (70nm etch)", 0.63, 0.50, 0.070, 0.0),
        run_grating(12, "Roelkens2006OE", "Poly-Si Overlay Grating Coupler (150nm)", 0.61, 0.48, 0.0, 0.150),
        run_mmi(13, "Tseng2007OE", "2x2 MMI Coupler (4.0x24.0 um)", 4.0, 24.0, is_2x2=True),
        run_mmi(14, "MaeseNovo2013OE", "1x2 Symmetric MMI Splitter (4.0x12.8 um)", 4.0, 12.8, is_2x2=False),
        run_bragg_b3(15),
        run_swg(16),
        run_mrr(17, "Bogaerts2012", "SOI All-Pass Microring (R=5.0 um)", 5.0, 0.14, 4500.0, dx=0.020, save_b2=True),
        run_mrr(18, "Xu2008OE", "Ultra-Compact Microring (R=1.5 um)", 1.5, 0.12, 2200.0, dx=0.020, save_b2=False),
        run_ybranch(19),
        run_dc(20),
    ]
    if mp.am_master():
        with open(RES_DIR / "suite_20_part2a_meep_mpi.json", "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        log("Saved Part 2A (10 PyMeep MPI-12 FDTD topologies) to suite_20_part2a_meep_mpi.json")


if __name__ == "__main__":
    main()
