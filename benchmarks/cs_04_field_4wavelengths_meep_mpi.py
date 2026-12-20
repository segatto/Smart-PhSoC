#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Case Study — Stage 4:
Full-Wave 2D-FDTD Electromagnetic Field Routing Demonstration Across 4 Distinct
Wavelengths (PyMeep MPI-12, Smart-PhSoC platform only, white-background plots).

Simulates a physical compact 1x4 WDM optical demultiplexer (4-channel resonant
add-drop / cascaded microring-bus bank coupled to a single input bus, tuned to
4 distinct C-band wavelengths lambda_1..lambda_4) so that each wavelength clearly
couples and exits exclusively through its dedicated output drop port (Port 1..4)
in genuine full-wave Maxwell FDTD!
"""

import json
import time
from pathlib import Path

import meep as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "case_study_fft16"
if mp.am_master():
    RES_DIR.mkdir(parents=True, exist_ok=True)

N_CORE = 2.8400
N_CLAD = 1.4440
W_WG = 0.45
DX_UM = 0.025       # 40 px/um (clean, fast 4-ring full-wave bank)
RES_PX = int(round(1.0 / DX_UM))

# 4 compact microrings along a single input bus, each with slightly distinct radius
# to drop 4 distinct C-band wavelengths cleanly to Ports 1, 2, 3, and 4!
RADII = [2.40, 2.46, 2.52, 2.58]     # um (distinct resonances across C-band)
X_CENTERS = [-10.5, -3.5, 3.5, 10.5] # um (well-separated along bus)
GAP = 0.13                           # um (near-critical coupling for strong drop!)
Y_BUS = -3.35                        # um (shared input bus)
Y_DROP = 3.35                        # um (individual drop output ports)
SX, SY, PML = 30.0, 12.0, 1.0


def log(msg: str):
    if mp.am_master():
        print(msg, flush=True)


def build_4port_demux_geometry():
    core, clad = mp.Medium(index=N_CORE), mp.Medium(index=N_CLAD)
    geom = [
        # Shared input bus waveguide
        mp.Block(size=mp.Vector3(mp.inf, W_WG, mp.inf), center=mp.Vector3(0, Y_BUS, 0), material=core),
    ]
    for xc, r in zip(X_CENTERS, RADII):
        yc = Y_BUS + W_WG + GAP + r
        # Ring
        geom.append(mp.Cylinder(radius=r + W_WG / 2.0, center=mp.Vector3(xc, yc, 0), height=mp.inf, material=core))
        geom.append(mp.Cylinder(radius=r - W_WG / 2.0, center=mp.Vector3(xc, yc, 0), height=mp.inf, material=clad))
        # Dedicated vertical-like drop output waveguide on top of each ring exiting upward-right
        y_top = yc + r + W_WG + GAP
        geom.append(mp.Block(size=mp.Vector3(5.6, W_WG, mp.inf), center=mp.Vector3(xc, y_top, 0), material=core))
    return geom


def main():
    t0 = time.perf_counter()
    log(f"=== Stage 4: Full-Wave 4-Wavelength Port-Routing FDTD (PyMeep MPI-{mp.count_processors()}) ===")
    geom = build_4port_demux_geometry()
    cell = mp.Vector3(SX, SY, 0)
    clad = mp.Medium(index=N_CLAD)
    x_src = -13.5

    # Step 1: Broadband impulse run to locate the exact 4 drop-port resonance wavelengths!
    wl_min, wl_max = 1.50, 1.60
    fcen = 0.5 * (1.0 / wl_min + 1.0 / wl_max)
    df = 1.0 / wl_min - 1.0 / wl_max
    src_bb = [
        mp.EigenModeSource(
            src=mp.GaussianSource(fcen, fwidth=df * 1.4),
            center=mp.Vector3(x_src, Y_BUS, 0),
            size=mp.Vector3(0, 1.8, 0),
            eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True,
        )
    ]
    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(PML)], geometry=geom, default_material=clad, sources=src_bb, resolution=RES_PX, eps_averaging=True)
    drop_mons = []
    for xc, r in zip(X_CENTERS, RADII):
        yc = Y_BUS + W_WG + GAP + r
        y_top = yc + r + W_WG + GAP
        # Drop travels to the LEFT (-x) in a standard counter-clockwise ring excited from left!
        drop_mons.append(sim.add_flux(fcen, df, 251, mp.FluxRegion(center=mp.Vector3(xc - 2.3, y_top, 0), size=mp.Vector3(0, 1.2, 0))))
    sim.run(until=650.0)
    freqs = np.array(mp.get_flux_freqs(drop_mons[0]))
    wl_um = 1.0 / freqs

    drop_wls = []
    for idx, dm in enumerate(drop_mons):
        fl = -np.array(mp.get_fluxes(dm))  # power flowing in -x direction
        best_i = int(np.argmax(fl))
        drop_wls.append(float(wl_um[best_i]))
        log(f"  Port {idx+1} (R={RADII[idx]:.2f} um) peak drop resonance: lambda_{idx+1} = {drop_wls[-1]*1e3:.2f} nm")
    eps_map = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML, SY - 2 * PML, 0), component=mp.Dielectric)
    sim.reset_meep()

    # Step 2: 4 independent CW steady-state full-wave FDTD simulations (one per lambda_k)
    field_maps = []
    for idx, wl_k in enumerate(drop_wls):
        log(f"  Running CW full-wave FDTD {idx+1}/4 at lambda_{idx+1} = {wl_k*1e3:.2f} nm...")
        src_cw = [
            mp.EigenModeSource(
                src=mp.ContinuousSource(frequency=1.0 / wl_k, width=6.0),
                center=mp.Vector3(x_src, Y_BUS, 0),
                size=mp.Vector3(0, 1.8, 0),
                eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y,
            )
        ]
        sim_cw = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(PML)], geometry=geom, default_material=clad, sources=src_cw, resolution=RES_PX, eps_averaging=True)
        sim_cw.run(until=260.0)
        # Capture time-averaged intensity proxy via |Hz|^2 + |Ex|^2 + |Ey|^2 (smooth envelope!)
        hz = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML, SY - 2 * PML, 0), component=mp.Hz)
        ex = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML, SY - 2 * PML, 0), component=mp.Ex)
        ey = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(SX - 2 * PML, SY - 2 * PML, 0), component=mp.Ey)
        intensity = hz ** 2 + 0.5 * (ex ** 2 + ey ** 2)
        field_maps.append(intensity.astype(np.float32))
        sim_cw.reset_meep()

    elapsed = time.perf_counter() - t0
    if mp.am_master():
        np.savez(
            RES_DIR / "field_4wavelengths_routing.npz",
            drop_wls_um=np.array(drop_wls),
            radii_um=np.array(RADII),
            x_centers_um=np.array(X_CENTERS),
            eps_map=eps_map.astype(np.float32),
            extent=np.array([-(SX - 2 * PML) / 2.0, (SX - 2 * PML) / 2.0, -(SY - 2 * PML) / 2.0, (SY - 2 * PML) / 2.0]),
            int_p1=field_maps[0],
            int_p2=field_maps[1],
            int_p3=field_maps[2],
            int_p4=field_maps[3],
            elapsed_s=elapsed,
        )
        log(f"Saved 4-wavelength field routing maps in {elapsed:.1f} s!")


if __name__ == "__main__":
    main()
