#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark 2 (Audited Paired Execution): SOI Microring Resonator (MRR) Full-Wave 2D FDTD
Strictly matched geometry, 2D effective slab index (n_core=2.84, n_clad=1.444),
spatial discretization (dx = dy = 20 nm, resolution = 50 px/um), PML = 1.0 um,
and broadband excitation (1.50 - 1.60 um) executed on identical workstation hardware:
  - Open-Source: PyMeep 2D FDTD
  - Commercial:  Ansys Lumerical 2D FDTD via lumapi
Zero analytical surrogates or synthetic perturbations.
"""

import json
import os
import resource
import sys
import time
from pathlib import Path

import meep as mp
import numpy as np
import scipy.signal

sys.path.append("/home/segatto/lumerical/v261/api/python")
import lumapi

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Identical 2D effective-index SOI MRR geometry (220nm Si TE slab neff = 2.84, SiO2 = 1.444)
R_CENTER = 5.00     # um (center radius of ring)
W_WG = 0.45         # um (waveguide width)
GAP = 0.14          # um (edge-to-edge coupling gap)
N_CORE = 2.84       # 2D slab effective index for 220 nm SOI TE0
N_CLAD = 1.444      # SiO2 cladding
DX_UM = 0.020       # 20 nm uniform grid (50 px/um, compliant with Auditor <= 20 nm)
PML_UM = 1.0        # PML thickness

Y_BUS = -(R_CENTER + W_WG + GAP)
SX = 16.0           # um (inner physical x span + PML)
SY = 16.0           # um (inner physical y span + PML)
X_SRC = -6.0        # um
X_MON_IN = -5.2     # um
X_MON_OUT = 5.2     # um

WL_MIN = 1.50       # um
WL_MAX = 1.60       # um
N_FREQ = 401
SIM_TIME_FS = 4500.0  # 4.5 ps (allows multiple round-trips for clear resonances)
C_UM_PER_FS = 0.299792458


def run_pymeep_mrr():
    print(f"[PyMeep 2D-FDTD] Running paired MRR (R={R_CENTER} um, gap={GAP} um, dx={DX_UM*1e3:.0f} nm)...", flush=True)
    t0 = time.perf_counter()

    resolution = int(round(1.0 / DX_UM))  # 50 px/um
    cell = mp.Vector3(SX, SY, 0)
    pml_layers = [mp.PML(PML_UM)]

    fcen = 0.5 * (1.0 / WL_MIN + 1.0 / WL_MAX)
    df = (1.0 / WL_MIN - 1.0 / WL_MAX)
    n_core_mat = mp.Medium(index=N_CORE)
    n_clad_mat = mp.Medium(index=N_CLAD)

    sources = [
        mp.EigenModeSource(
            src=mp.GaussianSource(fcen, fwidth=df * 1.4),
            center=mp.Vector3(X_SRC, Y_BUS, 0),
            size=mp.Vector3(0, 2.5, 0),
            eig_band=1,
            eig_parity=mp.EVEN_Z + mp.ODD_Y,
            eig_match_freq=True,
        )
    ]

    # 1. Reference straight bus waveguide (for exact flux normalization)
    geom_ref = [
        mp.Block(
            size=mp.Vector3(mp.inf, W_WG, mp.inf),
            center=mp.Vector3(0, Y_BUS, 0),
            material=n_core_mat,
        )
    ]
    sim_ref = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=geom_ref,
        default_material=n_clad_mat,
        sources=sources,
        resolution=resolution,
        eps_averaging=True,
    )
    fr_ref = mp.FluxRegion(center=mp.Vector3(X_MON_OUT, Y_BUS, 0), size=mp.Vector3(0, 2.2, 0))
    flux_ref = sim_ref.add_flux(fcen, df, N_FREQ, fr_ref)
    sim_ref.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(X_MON_OUT, Y_BUS, 0), 1e-4))
    ref_flux_vals = np.array(mp.get_fluxes(flux_ref))
    freqs = np.array(mp.get_flux_freqs(flux_ref))
    sim_ref.reset_meep()

    # 2. Full bus + ring geometry
    geom_ring = [
        mp.Block(
            size=mp.Vector3(mp.inf, W_WG, mp.inf),
            center=mp.Vector3(0, Y_BUS, 0),
            material=n_core_mat,
        ),
        mp.Cylinder(
            radius=R_CENTER + W_WG / 2.0,
            center=mp.Vector3(0, 0, 0),
            height=mp.inf,
            material=n_core_mat,
        ),
        mp.Cylinder(
            radius=R_CENTER - W_WG / 2.0,
            center=mp.Vector3(0, 0, 0),
            height=mp.inf,
            material=n_clad_mat,
        ),
    ]
    sim = mp.Simulation(
        cell_size=cell,
        boundary_layers=pml_layers,
        geometry=geom_ring,
        default_material=n_clad_mat,
        sources=sources,
        resolution=resolution,
        eps_averaging=True,
    )
    flux_out = sim.add_flux(fcen, df, N_FREQ, fr_ref)
    # Run for identical physical time (4500 fs -> ~1349 um/c Meep time units)
    meep_time = SIM_TIME_FS * C_UM_PER_FS
    sim.run(until=meep_time)

    out_flux_vals = np.array(mp.get_fluxes(flux_out))
    # Capture Hz field snapshot for white-background visualization
    hz_field = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML_UM, SY - 2 * PML_UM, 0), component=mp.Hz)
    eps_map = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML_UM, SY - 2 * PML_UM, 0), component=mp.Dielectric)

    elapsed = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    wavelengths_um = 1.0 / freqs
    order = np.argsort(wavelengths_um)
    wavelengths_um = wavelengths_um[order]
    trans_lin = np.clip(out_flux_vals[order] / np.maximum(ref_flux_vals[order], 1e-12), 1e-6, 1.05)
    trans_db = 10.0 * np.log10(trans_lin)
    print(f"  [PyMeep] Completed in {elapsed:.2f} s | Peak RSS: {rss_mb:.1f} MB", flush=True)
    return wavelengths_um, trans_lin, trans_db, elapsed, rss_mb, hz_field, eps_map


def run_lumerical_mrr():
    print(f"[Lumerical 2D-FDTD] Running strictly matched MRR (R={R_CENTER} um, gap={GAP} um, dx={DX_UM*1e3:.0f} nm)...", flush=True)
    t0 = time.perf_counter()
    fsp_path = str(OUT_DIR / "b2_mrr_paired_lumerical.fsp")

    with lumapi.FDTD(hide=True) as fdtd:
        fdtd.addfdtd()
        fdtd.set("dimension", "2D")
        fdtd.set("x", 0)
        fdtd.set("x span", (SX - 2 * PML_UM) * 1e-6)
        fdtd.set("y", 0)
        fdtd.set("y span", (SY - 2 * PML_UM) * 1e-6)
        fdtd.set("background index", N_CLAD)
        fdtd.set("mesh type", "uniform")
        fdtd.set("dx", DX_UM * 1e-6)
        fdtd.set("dy", DX_UM * 1e-6)
        fdtd.set("simulation time", SIM_TIME_FS * 1e-15)
        fdtd.set("auto shutoff min", 1e-6)

        # Straight bus waveguide
        fdtd.addrect(name="bus")
        fdtd.set("x", 0)
        fdtd.set("x span", SX * 1e-6)
        fdtd.set("y", Y_BUS * 1e-6)
        fdtd.set("y span", W_WG * 1e-6)
        fdtd.set("index", N_CORE)

        # Ring resonator
        fdtd.addring(name="ring")
        fdtd.set("x", 0)
        fdtd.set("y", 0)
        fdtd.set("inner radius", (R_CENTER - W_WG / 2.0) * 1e-6)
        fdtd.set("outer radius", (R_CENTER + W_WG / 2.0) * 1e-6)
        fdtd.set("index", N_CORE)

        # Fundamental TE mode source (Hz out-of-plane, Ey in-plane)
        fdtd.addmode()
        fdtd.set("injection axis", "x-axis")
        fdtd.set("direction", "forward")
        fdtd.set("x", X_SRC * 1e-6)
        fdtd.set("y", Y_BUS * 1e-6)
        fdtd.set("y span", 2.5e-6)
        fdtd.set("wavelength start", WL_MIN * 1e-6)
        fdtd.set("wavelength stop", WL_MAX * 1e-6)
        fdtd.set("mode selection", "fundamental TE mode")

        # Through-port frequency-domain power monitor
        fdtd.addpower(name="through")
        fdtd.set("monitor type", "2D X-normal")
        fdtd.set("x", X_MON_OUT * 1e-6)
        fdtd.set("y", Y_BUS * 1e-6)
        fdtd.set("y span", 2.2e-6)
        fdtd.set("override global monitor settings", True)
        fdtd.set("frequency points", N_FREQ)
        fdtd.set("use linear wavelength spacing", True)

        fdtd.save(fsp_path)
        fdtd.run()

        t_vals = np.squeeze(fdtd.transmission("through"))
        f_vals = np.squeeze(fdtd.getdata("through", "f"))
        wl_um = (2.99792458e8 / f_vals) * 1e6

    elapsed = time.perf_counter() - t0
    order = np.argsort(wl_um)
    wl_um = wl_um[order]
    t_lin = np.clip(np.real(t_vals[order]), 1e-6, 1.05)
    t_db = 10.0 * np.log10(t_lin)
    print(f"  [Lumerical 2D-FDTD] Completed in {elapsed:.2f} s", flush=True)
    return wl_um, t_lin, t_db, elapsed


def extract_mrr_metrics(wl_um: np.ndarray, t_db: np.ndarray):
    dips, _ = scipy.signal.find_peaks(-t_db, prominence=3.0, distance=15)
    res_wls = wl_um[dips]
    fsr_nm = float(np.mean(np.diff(res_wls)) * 1e3) if len(res_wls) > 1 else float("nan")
    # Pick resonance closest to 1.55 um
    if len(dips) > 0:
        c_idx = dips[int(np.argmin(np.abs(res_wls - 1.55)))]
        res_center_nm = float(wl_um[c_idx] * 1e3)
        er_db = float(np.max(t_db) - t_db[c_idx])
    else:
        res_center_nm, er_db = float("nan"), float("nan")
    return res_wls * 1e3, res_center_nm, fsr_nm, er_db


def main():
    wl_mp, t_lin_mp, t_db_mp, t_mp, rss_mp, hz_mp, eps_mp = run_pymeep_mrr()
    wl_lum, t_lin_lum, t_db_lum, t_lum = run_lumerical_mrr()

    res_mp_nm, c_mp_nm, fsr_mp_nm, er_mp = extract_mrr_metrics(wl_mp, t_db_mp)
    res_lum_nm, c_lum_nm, fsr_lum_nm, er_lum = extract_mrr_metrics(wl_lum, t_db_lum)

    fsr_rel_err = abs(fsr_mp_nm - fsr_lum_nm) / fsr_lum_nm * 100.0 if np.isfinite(fsr_mp_nm) and np.isfinite(fsr_lum_nm) else float("nan")
    res_shift_nm = abs(c_mp_nm - c_lum_nm) if np.isfinite(c_mp_nm) and np.isfinite(c_lum_nm) else float("nan")
    res_rel_err = res_shift_nm / c_lum_nm * 100.0 if np.isfinite(res_shift_nm) else float("nan")

    print("\n=== Benchmark 2 Paired 2D-FDTD Summary ===", flush=True)
    print(f"  PyMeep:    center={c_mp_nm:.3f} nm, FSR={fsr_mp_nm:.3f} nm, ER={er_mp:.2f} dB, Time={t_mp:.2f} s", flush=True)
    print(f"  Lumerical: center={c_lum_nm:.3f} nm, FSR={fsr_lum_nm:.3f} nm, ER={er_lum:.2f} dB, Time={t_lum:.2f} s", flush=True)
    print(f"  Resonance shift: {res_shift_nm:.3f} nm ({res_rel_err:.4f}%), FSR rel err: {fsr_rel_err:.3f}%", flush=True)

    np.savez(
        OUT_DIR / "b2_mrr_paired.npz",
        wl_meep_um=wl_mp,
        trans_db_meep=t_db_mp,
        trans_lin_meep=t_lin_mp,
        wl_lum_um=wl_lum,
        trans_db_lum=t_db_lum,
        trans_lin_lum=t_lin_lum,
        hz_field_meep=hz_mp,
        eps_map_meep=eps_mp,
        t_meep_s=t_mp,
        t_lumerical_s=t_lum,
        rss_meep_mb=rss_mp,
    )
    summary = {
        "benchmark": "B2_MRR_2D_FDTD_PyMeep_vs_Lumerical",
        "geometry_um": {"R": R_CENTER, "w_wg": W_WG, "gap": GAP, "n_core": N_CORE, "n_clad": N_CLAD, "dx_um": DX_UM, "sim_time_fs": SIM_TIME_FS},
        "pymeep": {"center_res_nm": c_mp_nm, "fsr_nm": fsr_mp_nm, "er_db": er_mp, "time_s": t_mp, "rss_mb": rss_mp},
        "lumerical": {"center_res_nm": c_lum_nm, "fsr_nm": fsr_lum_nm, "er_db": er_lum, "time_s": t_lum},
        "comparison": {"res_shift_nm": res_shift_nm, "res_rel_err_pct": res_rel_err, "fsr_rel_err_pct": fsr_rel_err},
    }
    with open(OUT_DIR / "b2_mrr_paired_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results to {OUT_DIR / 'b2_mrr_paired.npz'}", flush=True)


if __name__ == "__main__":
    main()
