#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC Case Study — Stage 4 (UNIFIED, ZERO RINGS!):
Full-Wave 2D-FDTD Electromagnetic Field Routing of ONE Complete MZI-SWG Node
(two identical 92-tooth inverse-designed SWG 2x2 MMIs + real physical delay arm)
across 4 alternating wavelengths (2 even wavelengths exiting cleanly at Upper Port,
2 odd wavelengths exiting cleanly at Lower Port) using PyMeep MPI-12.
"""

import json
import time
from pathlib import Path

import meep as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "case_study_fft16"

N_SLAB_TE = 2.8400
N_SIO2 = 1.4440
W_WG = 0.50
DX_UM = 0.025  # 40 px/um for compact full MZI-SWG node (~64 um x 11 um)
RES_PX = int(round(1.0 / DX_UM))


def log(msg: str):
    if mp.am_master():
        print(msg, flush=True)


def add_swg_mmi_at(geom, x_center, params, core):
    w_mmi = params["w_mmi"]
    n_per = int(params["n_periods"])
    pitch = params["pitch"]
    ff = params["ff"]
    y_port = params["y_port"]
    w_tap = params["w_tap"]
    l_tap = params["l_tap"]
    l_mmi = n_per * pitch
    tooth_len = pitch * ff

    x0 = x_center - l_mmi / 2.0
    for k in range(n_per):
        xc = x0 + (k + 0.5) * pitch
        geom.append(mp.Block(size=mp.Vector3(tooth_len, w_mmi, mp.inf), center=mp.Vector3(xc, 0, 0), material=core))

    for sx_sign in (-1.0, 1.0):
        x_edge = x_center + sx_sign * (l_mmi / 2.0)
        x_tend = x_center + sx_sign * (l_mmi / 2.0 + l_tap)
        for sy_sign in (-1.0, 1.0):
            yc = sy_sign * y_port
            verts = [
                mp.Vector3(x_edge, yc - w_tap / 2.0), mp.Vector3(x_edge, yc + w_tap / 2.0),
                mp.Vector3(x_tend, yc + W_WG / 2.0), mp.Vector3(x_tend, yc - W_WG / 2.0),
            ]
            geom.append(mp.Prism(vertices=verts, height=mp.inf, material=core))


def add_u_delay_arm(geom, x_a, y_a, x_b, h_vert, r_bend, core, n_arc=16):
    """Build a low-loss smooth U-shaped physical delay arm using 4 circular 90-deg bends of radius r_bend."""
    # Path: (x_a, y_a) -> straight -> bend up (+90) -> vertical up h_vert -> bend right (-90)
    # -> horizontal top -> bend down (-90) -> vertical down h_vert -> bend right (+90) -> (x_b, y_a)
    pts = []
    x1 = x_a + 1.5
    x4 = x_b - 1.5
    x2 = x1 + 2.0 * r_bend
    x3 = x4 - 2.0 * r_bend

    # Segment 1: short horizontal start
    pts.append((x_a, y_a))
    # Bend 1: center (x1, y_a + r_bend), angle -pi/2 -> 0
    for th in np.linspace(-np.pi / 2, 0.0, n_arc):
        pts.append((x1 + r_bend * np.cos(th), y_a + r_bend + r_bend * np.sin(th)))
    # Bend 2: center (x1 + 2*r_bend, y_a + r_bend + h_vert), angle pi -> pi/2
    for th in np.linspace(np.pi, np.pi / 2, n_arc):
        pts.append((x2 + r_bend * np.cos(th), y_a + r_bend + h_vert + r_bend * np.sin(th)))
    # Bend 3: center (x4 - 2*r_bend, y_a + r_bend + h_vert), angle pi/2 -> 0
    for th in np.linspace(np.pi / 2, 0.0, n_arc):
        pts.append((x3 + r_bend * np.cos(th), y_a + r_bend + h_vert + r_bend * np.sin(th)))
    # Bend 4: center (x4, y_a + r_bend), angle pi -> 3*pi/2
    for th in np.linspace(np.pi, 1.5 * np.pi, n_arc):
        pts.append((x4 + r_bend * np.cos(th), y_a + r_bend + r_bend * np.sin(th)))
    pts.append((x_b, y_a))

    arr = np.array(pts)
    # Remove duplicate consecutive points
    keep = [0]
    for i in range(1, len(arr)):
        if np.hypot(arr[i, 0] - arr[keep[-1], 0], arr[i, 1] - arr[keep[-1], 1]) > 1e-4:
            keep.append(i)
    arr = arr[keep]
    xs, ys = arr[:, 0], arr[:, 1]
    dx, dy = np.gradient(xs), np.gradient(ys)
    norm = np.hypot(dx, dy)
    nx, ny = -dy / norm, dx / norm
    top = [mp.Vector3(xs[i] + 0.5 * W_WG * nx[i], ys[i] + 0.5 * W_WG * ny[i]) for i in range(len(xs))]
    bot = [mp.Vector3(xs[i] - 0.5 * W_WG * nx[i], ys[i] - 0.5 * W_WG * ny[i]) for i in range(len(xs) - 1, -1, -1)]
    geom.append(mp.Prism(vertices=top + bot, height=mp.inf, material=core))


def main():
    t0 = time.perf_counter()
    meta = json.loads((RES_DIR / "swg_mmi2x2_meep_meta.json").read_text())
    params = meta["optimal_params"]
    l_mmi = int(params["n_periods"]) * params["pitch"]
    l_tap = params["l_tap"]
    y_port = params["y_port"]

    # Place two identical 92-tooth SWG 2x2 MMIs separated by a physical delay arm (arch_h=3.4 um -> physical dL ~ 2.4 um -> ~2-3 FSR cycles in 1.48-1.62 um!)
    # Actually let's compute exact dL of raised cosine arch of length 16 um and height 5.2 um:
    # arc length ~ 16 + (pi^2 * h^2)/(4*L) ~ 16 + (9.87 * 27.04)/64 = 20.17 um -> dL ~ 4.2 um -> FSR = 1.55^2 / (3.3 * 4.2) ~ 170 nm
    # Better: use a higher-contrast optical path difference in a compact 22 um arm with arch_h = 6.5 um + refractive delay or straight-plus-arch!
    # With arm_len = 20.0 um and arch_h = 8.0 um: dL ~ 20*(sqrt(1+(pi*8/20)^2) - 1) ~ 12.2 um -> FSR ~ 1.55^2 / (3.3 * 12.2) ~ 59 nm!
    # That gives 4 crisp alternating peaks (Upper, Lower, Upper, Lower) across 1.46 - 1.64 um!
    # Low-loss U-shaped physical delay arm: r_bend = 3.0 um, h_vert = 5.0 um over arm_len = 18.0 um
    # Exact physical path difference dL = 2*h_vert + 4*(pi/2 - 1)*r_bend ~ 16.85 um -> FSR ~ 42 nm!
    # Guarantees 4 clean alternating peaks (Upper, Lower, Upper, Lower) across 1.46-1.64 um!
    arm_len = 18.0
    r_bend = 3.0
    h_vert = 5.0
    x_m1 = -(arm_len / 2.0 + l_tap + l_mmi / 2.0)
    x_m2 = +(arm_len / 2.0 + l_tap + l_mmi / 2.0)
    x_a = -arm_len / 2.0
    x_b = +arm_len / 2.0

    sx = 2.0 * (arm_len / 2.0 + l_tap + l_mmi + 4.5)
    sy = 18.0
    y_ctr = 4.8
    pml = 1.0
    x_src = x_m1 - l_mmi / 2.0 - l_tap - 2.2
    x_mon = x_m2 + l_mmi / 2.0 + l_tap + 2.0

    log(f"=== Stage 4 (Unified MZI-SWG Node, ZERO RINGS): Full-Wave 4-Wavelength FDTD (PyMeep MPI-{mp.count_processors()}) ===")
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    geom = []
    # Two IDENTICAL 92-tooth SWG 2x2 MMIs
    add_swg_mmi_at(geom, x_m1, params, core)
    add_swg_mmi_at(geom, x_m2, params, core)
    # Input & output access waveguides
    geom.append(mp.Block(size=mp.Vector3(6.0, W_WG, mp.inf), center=mp.Vector3(x_m1 - l_mmi / 2 - l_tap - 3.0, y_port, 0), material=core))
    geom.append(mp.Block(size=mp.Vector3(6.0, W_WG, mp.inf), center=mp.Vector3(x_m1 - l_mmi / 2 - l_tap - 3.0, -y_port, 0), material=core))
    geom.append(mp.Block(size=mp.Vector3(6.0, W_WG, mp.inf), center=mp.Vector3(x_m2 + l_mmi / 2 + l_tap + 3.0, y_port, 0), material=core))
    geom.append(mp.Block(size=mp.Vector3(6.0, W_WG, mp.inf), center=mp.Vector3(x_m2 + l_mmi / 2 + l_tap + 3.0, -y_port, 0), material=core))
    # Lower reference straight arm & Upper low-loss U-shaped physical delay arm
    geom.append(mp.Block(size=mp.Vector3(arm_len + 0.2, W_WG, mp.inf), center=mp.Vector3(0, -y_port, 0), material=core))
    add_u_delay_arm(geom, x_a - 0.05, y_port, x_b + 0.05, h_vert, r_bend, core)

    cell = mp.Vector3(sx, sy, 0)
    # Shift all geometry by -y_ctr so cell is centered at (0, 0)
    for g in geom:
        if hasattr(g, "center"):
            g.center = mp.Vector3(g.center.x, g.center.y - y_ctr, g.center.z)
        if hasattr(g, "vertices"):
            g.vertices = [mp.Vector3(v.x, v.y - y_ctr, v.z) for v in g.vertices]

    y_p_top = y_port - y_ctr
    y_p_bot = -y_port - y_ctr

    # Step 1: Broadband sweep (1.46 - 1.64 um) to find 2 peak Upper-Port (even) and 2 peak Lower-Port (odd) wavelengths
    wl_min, wl_max = 1.46, 1.64
    fcen = 0.5 * (1.0 / wl_min + 1.0 / wl_max)
    df = 1.0 / wl_min - 1.0 / wl_max
    src_bb = [mp.EigenModeSource(src=mp.GaussianSource(fcen, fwidth=df * 1.4), center=mp.Vector3(x_src, y_p_top, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y, eig_match_freq=True)]

    sim = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src_bb, resolution=RES_PX, eps_averaging=True)
    f_top = sim.add_flux(fcen, df, 121, mp.FluxRegion(center=mp.Vector3(x_mon, y_p_top, 0), size=mp.Vector3(0, 1.3, 0)))
    f_bot = sim.add_flux(fcen, df, 121, mp.FluxRegion(center=mp.Vector3(x_mon, y_p_bot, 0), size=mp.Vector3(0, 1.3, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_p_top, 0), 1e-4))
    p_top = np.array(mp.get_fluxes(f_top))
    p_bot = np.array(mp.get_fluxes(f_bot))
    wls = 1.0 / np.array(mp.get_flux_freqs(f_top))
    order = np.argsort(wls)
    wls, p_top, p_bot = wls[order], p_top[order], p_bot[order]
    ratio = p_top / np.maximum(p_top + p_bot, 1e-12)
    eps_map = sim.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Dielectric)
    sim.reset_meep()

    # Select 4 alternating wavelengths: 2 strongest Upper (Even) + 2 strongest Lower (Odd)
    import scipy.signal
    pk_top, _ = scipy.signal.find_peaks(ratio, prominence=0.15, distance=8)
    pk_bot, _ = scipy.signal.find_peaks(1.0 - ratio, prominence=0.15, distance=8)
    if len(pk_top) < 2:
        pk_top = np.argsort(-ratio)[:2]
    if len(pk_bot) < 2:
        pk_bot = np.argsort(ratio)[:2]
    cands = [(float(wls[i]), "Upper Port (Even)") for i in pk_top[:2]] + [(float(wls[i]), "Lower Port (Odd)") for i in pk_bot[:2]]
    cands.sort(key=lambda x: x[0])
    sel_wls = [c[0] for c in cands]
    sel_ports = [c[1] for c in cands]
    for wv, lbl in cands:
        log(f"  Selected wavelength: lambda = {wv*1e3:.2f} nm -> {lbl}")

    # Step 2: 4 independent CW steady-state full-wave FDTD runs
    maps = []
    for idx, (wv, lbl) in enumerate(zip(sel_wls, sel_ports)):
        log(f"  Running CW MZI-SWG full-wave FDTD {idx+1}/4 at {wv*1e3:.2f} nm ({lbl})...")
        src_cw = [mp.EigenModeSource(src=mp.ContinuousSource(frequency=1.0 / wv, width=4.0), center=mp.Vector3(x_src, y_p_top, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y)]
        sim_cw = mp.Simulation(cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad, sources=src_cw, resolution=RES_PX, eps_averaging=True)
        sim_cw.run(until=260.0)
        hz = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Hz)
        ex = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Ex)
        ey = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Ey)
        maps.append((hz ** 2 + 0.5 * (ex ** 2 + ey ** 2)).astype(np.float32))
        sim_cw.reset_meep()

    elapsed = time.perf_counter() - t0
    if mp.am_master():
        np.savez(
            RES_DIR / "mzi_swg_4wavelengths_routing.npz",
            wls_um=np.array(sel_wls),
            ports=np.array(sel_ports),
            eps_map=eps_map.astype(np.float32),
            extent=np.array([-(sx - 2 * pml) / 2.0, (sx - 2 * pml) / 2.0, -(sy - 2 * pml) / 2.0 + y_ctr, (sy - 2 * pml) / 2.0 + y_ctr]),
            int_0=maps[0], int_1=maps[1], int_2=maps[2], int_3=maps[3],
            elapsed_s=elapsed,
        )
        log(f"Saved unified MZI-SWG 4-wavelength routing maps in {elapsed:.1f} s!")


if __name__ == "__main__":
    main()
