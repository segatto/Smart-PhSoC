#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark 1 (Audited Paired Execution): SOI Slot Waveguide Modal Analysis
Strictly matched geometry, refractive indices (identical Sellmeier dispersion),
domain size, and mesh sweep executed on identical workstation hardware:
  - Open-Source: femwell + scikit-fem (FEM)
  - Commercial:  Ansys Lumerical MODE (FDE) via lumapi
"""

import json
import os
import resource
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

OUT_DIR = Path(__file__).resolve().parent.parent / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Identical physical geometry (Barrios et al. / standard 220nm SOI slot waveguide)
W_RAIL = 0.22   # um
W_SLOT = 0.10   # um
H_CORE = 0.22   # um
W_SIM = 2.60    # um
H_SIM = 2.00    # um
N_CLAD = 1.3330 # Water analyte cladding


def sellmeier_si(wl_um: float) -> float:
    w2 = wl_um ** 2
    return float(np.sqrt(
        1.0
        + 10.6684293 * w2 / (w2 - 0.301516485 ** 2)
        + 0.0030434748 * w2 / (w2 - 1.13475115 ** 2)
        + 1.54133408 * w2 / (w2 - 1104.0 ** 2)
    ))


def sellmeier_sio2(wl_um: float) -> float:
    w2 = wl_um ** 2
    return float(np.sqrt(
        1.0
        + 0.6961663 * w2 / (w2 - 0.0684043 ** 2)
        + 0.4079426 * w2 / (w2 - 0.1162414 ** 2)
        + 0.8974794 * w2 / (w2 - 9.896161 ** 2)
    ))


def build_femwell_mesh(res_core_um: float) -> Mesh:
    poly_rail1 = Polygon([
        (-W_SLOT / 2 - W_RAIL, -H_CORE / 2),
        (-W_SLOT / 2, -H_CORE / 2),
        (-W_SLOT / 2, H_CORE / 2),
        (-W_SLOT / 2 - W_RAIL, H_CORE / 2),
    ])
    poly_rail2 = Polygon([
        (W_SLOT / 2, -H_CORE / 2),
        (W_SLOT / 2 + W_RAIL, -H_CORE / 2),
        (W_SLOT / 2 + W_RAIL, H_CORE / 2),
        (W_SLOT / 2, H_CORE / 2),
    ])
    poly_box = Polygon([
        (-W_SIM / 2, -H_SIM / 2),
        (W_SIM / 2, -H_SIM / 2),
        (W_SIM / 2, -H_CORE / 2),
        (-W_SIM / 2, -H_CORE / 2),
    ])
    poly_clad = Polygon([
        (-W_SIM / 2, -H_SIM / 2),
        (W_SIM / 2, -H_SIM / 2),
        (W_SIM / 2, H_SIM / 2),
        (-W_SIM / 2, H_SIM / 2),
    ])
    polygons = OrderedDict([
        ("rail1", poly_rail1),
        ("rail2", poly_rail2),
        ("box", poly_box),
        ("clad", poly_clad),
    ])
    resolutions = {
        "rail1": {"resolution": res_core_um, "distance": 0.05},
        "rail2": {"resolution": res_core_um, "distance": 0.05},
        "box": {"resolution": max(res_core_um * 4.0, 0.05), "distance": 0.25},
        "clad": {"resolution": max(res_core_um * 4.0, 0.05), "distance": 0.25},
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        msh_path = os.path.join(tmpdir, "slot.msh")
        mesh_from_OrderedDict(polygons, resolutions, filename=msh_path, default_resolution_max=0.20)
        return Mesh.load(msh_path)


def run_femwell_dispersion(wavelengths: np.ndarray, res_core_um: float = 0.010):
    print(f"[Femwell] Running dispersion sweep ({len(wavelengths)} wavelengths, res={res_core_um*1e3:.1f} nm)...", flush=True)
    t0 = time.perf_counter()
    mesh = build_femwell_mesh(res_core_um)
    basis0 = Basis(mesh, ElementTriP0(), intorder=4)
    neff_list = []

    for wl in wavelengths:
        n_si = sellmeier_si(wl)
        n_sio2 = sellmeier_sio2(wl)
        eps = basis0.zeros()
        eps[basis0.get_dofs(elements="rail1")] = n_si ** 2
        eps[basis0.get_dofs(elements="rail2")] = n_si ** 2
        eps[basis0.get_dofs(elements="box")] = n_sio2 ** 2
        eps[basis0.get_dofs(elements="clad")] = N_CLAD ** 2

        modes = compute_modes(basis0, eps, wavelength=float(wl), num_modes=3, n_guess=1.65)
        # Select fundamental TE-like slot mode (highest TE fraction, neff > 1.45)
        best = None
        for m in modes:
            nr = float(np.real(m.n_eff))
            if nr > 1.45 and m.te_fraction > 0.7:
                best = nr
                break
        if best is None:
            best = float(np.real(modes[0].n_eff))
        neff_list.append(best)

    elapsed = time.perf_counter() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return np.array(neff_list), elapsed, rss_mb, int(mesh.p.shape[1])


def run_lumerical_dispersion(wavelengths: np.ndarray, dx_um: float = 0.010):
    print(f"[Lumerical MODE] Running strictly matched dispersion sweep ({len(wavelengths)} wavelengths, dx={dx_um*1e3:.1f} nm)...", flush=True)
    t0 = time.perf_counter()
    neff_list = []

    with lumapi.MODE(hide=True) as mode:
        # Build exact same 2D cross-section (in Y-Z plane, propagation along X)
        mode.addrect(name="clad", x=0, x_span=1e-6, y=0, y_span=W_SIM * 1e-6,
                     z=0, z_span=H_SIM * 1e-6, index=N_CLAD, override_mesh_order_from_material_database=True, mesh_order=4)
        mode.addrect(name="box", x=0, x_span=1e-6, y=0, y_span=W_SIM * 1e-6,
                     z_min=-H_SIM / 2 * 1e-6, z_max=-H_CORE / 2 * 1e-6,
                     index=sellmeier_sio2(1.55), override_mesh_order_from_material_database=True, mesh_order=3)
        mode.addrect(name="rail1", x=0, x_span=1e-6,
                     y_min=(-W_SLOT / 2 - W_RAIL) * 1e-6, y_max=(-W_SLOT / 2) * 1e-6,
                     z=0, z_span=H_CORE * 1e-6,
                     index=sellmeier_si(1.55), override_mesh_order_from_material_database=True, mesh_order=2)
        mode.addrect(name="rail2", x=0, x_span=1e-6,
                     y_min=(W_SLOT / 2) * 1e-6, y_max=(W_SLOT / 2 + W_RAIL) * 1e-6,
                     z=0, z_span=H_CORE * 1e-6,
                     index=sellmeier_si(1.55), override_mesh_order_from_material_database=True, mesh_order=2)

        mode.addfde()
        mode.set("solver type", "2D X normal")
        mode.set("x", 0)
        mode.set("y", 0)
        mode.set("y span", W_SIM * 1e-6)
        mode.set("z", 0)
        mode.set("z span", H_SIM * 1e-6)
        mode.set("define y mesh by", "maximum mesh step")
        mode.set("define z mesh by", "maximum mesh step")
        mode.set("dy", 0.04e-6)
        mode.set("dz", 0.04e-6)
        mode.set("mesh refinement", "conformal variant 0")

        # Local mesh override covering both rails + slot identically
        mode.addmesh(name="core_mesh")
        mode.set("x", 0)
        mode.set("x span", 1e-6)
        mode.set("y", 0)
        mode.set("y span", (2 * W_RAIL + W_SLOT + 0.16) * 1e-6)
        mode.set("z", 0)
        mode.set("z span", (H_CORE + 0.16) * 1e-6)
        mode.set("override x mesh", False)
        mode.set("dy", dx_um * 1e-6)
        mode.set("dz", dx_um * 1e-6)

        for wl in wavelengths:
            mode.switchtolayout()
            n_si = sellmeier_si(float(wl))
            n_sio2 = sellmeier_sio2(float(wl))
            mode.setnamed("rail1", "index", n_si)
            mode.setnamed("rail2", "index", n_si)
            mode.setnamed("box", "index", n_sio2)
            mode.setnamed("clad", "index", N_CLAD)
            mode.setanalysis("wavelength", float(wl) * 1e-6)
            mode.setanalysis("number of trial modes", 4)
            mode.setanalysis("search", "near n")
            mode.setanalysis("use max index", False)
            mode.setanalysis("n", 1.65)
            n_found = int(mode.findmodes())
            best_neff = None
            for idx in range(1, n_found + 1):
                te_pol = float(mode.getdata(f"mode{idx}", "TE polarization fraction"))
                neff_val = float(np.real(mode.getdata(f"mode{idx}", "neff")).item())
                if te_pol > 0.7 and neff_val > 1.45:
                    best_neff = neff_val
                    break
            if best_neff is None:
                best_neff = float(np.real(mode.getdata("mode1", "neff")).item())
            neff_list.append(best_neff)

    elapsed = time.perf_counter() - t0
    return np.array(neff_list), elapsed


def run_mesh_convergence():
    resolutions_nm = np.array([25.0, 15.0, 10.0, 5.0, 2.5])
    wl = 1.55
    n_si = sellmeier_si(wl)
    n_sio2 = sellmeier_sio2(wl)

    fem_neff, fem_times, fem_nodes = [], [], []
    lum_neff, lum_times = [], []

    print("\n[Mesh Study] Running Femwell vs. Lumerical MODE from 25 nm down to 2.5 nm...", flush=True)
    # 1. Femwell mesh sweep
    for res_nm in resolutions_nm:
        res_um = float(res_nm) * 1e-3
        t0 = time.perf_counter()
        mesh = build_femwell_mesh(res_um)
        basis0 = Basis(mesh, ElementTriP0(), intorder=4)
        eps = basis0.zeros()
        eps[basis0.get_dofs(elements="rail1")] = n_si ** 2
        eps[basis0.get_dofs(elements="rail2")] = n_si ** 2
        eps[basis0.get_dofs(elements="box")] = n_sio2 ** 2
        eps[basis0.get_dofs(elements="clad")] = N_CLAD ** 2
        modes = compute_modes(basis0, eps, wavelength=wl, num_modes=3, n_guess=1.65)
        f_neff = next((float(np.real(m.n_eff)) for m in modes if float(np.real(m.n_eff)) > 1.45 and m.te_fraction > 0.7), float(np.real(modes[0].n_eff)))
        f_t = time.perf_counter() - t0
        fem_neff.append(f_neff)
        fem_times.append(f_t)
        fem_nodes.append(int(mesh.p.shape[1]))
        print(f"  [Femwell] res={res_nm:4.1f} nm | neff={f_neff:.6f} | nodes={mesh.p.shape[1]} | t={f_t:.2f}s", flush=True)

    # 2. Lumerical MODE mesh sweep (single persistent session for socket stability)
    with lumapi.MODE(hide=True) as mode:
        mode.addrect(name="clad", x=0, x_span=1e-6, y=0, y_span=W_SIM * 1e-6,
                     z=0, z_span=H_SIM * 1e-6, index=N_CLAD, override_mesh_order_from_material_database=True, mesh_order=4)
        mode.addrect(name="box", x=0, x_span=1e-6, y=0, y_span=W_SIM * 1e-6,
                     z_min=-H_SIM / 2 * 1e-6, z_max=-H_CORE / 2 * 1e-6,
                     index=n_sio2, override_mesh_order_from_material_database=True, mesh_order=3)
        mode.addrect(name="rail1", x=0, x_span=1e-6,
                     y_min=(-W_SLOT / 2 - W_RAIL) * 1e-6, y_max=(-W_SLOT / 2) * 1e-6,
                     z=0, z_span=H_CORE * 1e-6, index=n_si, override_mesh_order_from_material_database=True, mesh_order=2)
        mode.addrect(name="rail2", x=0, x_span=1e-6,
                     y_min=(W_SLOT / 2) * 1e-6, y_max=(W_SLOT / 2 + W_RAIL) * 1e-6,
                     z=0, z_span=H_CORE * 1e-6, index=n_si, override_mesh_order_from_material_database=True, mesh_order=2)
        mode.addfde()
        mode.set("solver type", "2D X normal")
        mode.set("x", 0); mode.set("y", 0); mode.set("y span", W_SIM * 1e-6)
        mode.set("z", 0); mode.set("z span", H_SIM * 1e-6)
        mode.set("define y mesh by", "maximum mesh step")
        mode.set("define z mesh by", "maximum mesh step")
        mode.set("dy", 0.04e-6); mode.set("dz", 0.04e-6)
        mode.set("mesh refinement", "conformal variant 0")
        mode.addmesh(name="core_mesh")
        mode.set("x", 0); mode.set("x span", 1e-6)
        mode.set("y", 0); mode.set("y span", (2 * W_RAIL + W_SLOT + 0.16) * 1e-6)
        mode.set("z", 0); mode.set("z span", (H_CORE + 0.16) * 1e-6)
        mode.set("override x mesh", False)

        for idx_r, res_nm in enumerate(resolutions_nm):
            res_um = float(res_nm) * 1e-3
            t0 = time.perf_counter()
            mode.switchtolayout()
            mode.setnamed("core_mesh", "dy", res_um * 1e-6)
            mode.setnamed("core_mesh", "dz", res_um * 1e-6)
            mode.setanalysis("wavelength", wl * 1e-6)
            mode.setanalysis("number of trial modes", 4)
            mode.setanalysis("search", "near n")
            mode.setanalysis("use max index", False)
            mode.setanalysis("n", 1.65)
            n_found = int(mode.findmodes())
            l_neff = None
            for idx in range(1, n_found + 1):
                if float(mode.getdata(f"mode{idx}", "TE polarization fraction")) > 0.7:
                    val = float(np.real(mode.getdata(f"mode{idx}", "neff")).item())
                    if val > 1.45:
                        l_neff = val
                        break
            if l_neff is None:
                l_neff = float(np.real(mode.getdata("mode1", "neff")).item())
            l_t = time.perf_counter() - t0
            lum_neff.append(l_neff)
            lum_times.append(l_t)
            rel_err = abs(fem_neff[idx_r] - l_neff) / l_neff * 100.0
            print(f"  [Paired]  res={res_nm:4.1f} nm | Femwell={fem_neff[idx_r]:.6f} ({fem_times[idx_r]:.2f}s) | Lumerical={l_neff:.6f} ({l_t:.2f}s) | rel_err={rel_err:.3f}%", flush=True)

    return resolutions_nm, np.array(fem_neff), np.array(fem_times), np.array(fem_nodes), np.array(lum_neff), np.array(lum_times)


def main():
    wavelengths = np.linspace(1.50, 1.60, 11)
    neff_fem, t_fem, rss_fem_mb, nodes_disp = run_femwell_dispersion(wavelengths, res_core_um=0.010)
    neff_lum, t_lum = run_lumerical_dispersion(wavelengths, dx_um=0.010)

    abs_err = np.abs(neff_fem - neff_lum)
    rel_err_pct = abs_err / neff_lum * 100.0
    print("\n=== Benchmark 1 Dispersion Summary (10 nm core mesh) ===", flush=True)
    print(f"  Femwell @ 1.55 um:   {neff_fem[5]:.6f} (Time: {t_fem:.2f} s, Nodes: {nodes_disp})", flush=True)
    print(f"  Lumerical @ 1.55 um: {neff_lum[5]:.6f} (Time: {t_lum:.2f} s)", flush=True)
    print(f"  Mean |Delta neff|:   {np.mean(abs_err):.5f} ({np.mean(rel_err_pct):.3f}%)", flush=True)
    print(f"  Max  |Delta neff|:   {np.max(abs_err):.5f} ({np.max(rel_err_pct):.3f}%)", flush=True)

    res_nm, m_fem_neff, m_fem_t, m_fem_nodes, m_lum_neff, m_lum_t = run_mesh_convergence()

    np.savez(
        OUT_DIR / "b1_slot_paired.npz",
        wavelengths=wavelengths,
        neff_femwell=neff_fem,
        neff_lumerical=neff_lum,
        abs_err=abs_err,
        rel_err_pct=rel_err_pct,
        t_femwell_s=t_fem,
        t_lumerical_s=t_lum,
        rss_femwell_mb=rss_fem_mb,
        mesh_res_nm=res_nm,
        mesh_fem_neff=m_fem_neff,
        mesh_fem_times=m_fem_t,
        mesh_fem_nodes=m_fem_nodes,
        mesh_lum_neff=m_lum_neff,
        mesh_lum_times=m_lum_t,
    )
    summary = {
        "benchmark": "B1_Slot_Waveguide_FEM_vs_Lumerical_MODE",
        "geometry_um": {"w_rail": W_RAIL, "w_slot": W_SLOT, "h_core": H_CORE, "w_sim": W_SIM, "h_sim": H_SIM, "n_clad": N_CLAD},
        "dispersion_10nm": {
            "neff_femwell_1550": float(neff_fem[5]),
            "neff_lumerical_1550": float(neff_lum[5]),
            "mean_rel_err_pct": float(np.mean(rel_err_pct)),
            "max_rel_err_pct": float(np.max(rel_err_pct)),
            "t_femwell_s": float(t_fem),
            "t_lumerical_s": float(t_lum),
        },
        "mesh_convergence_2p5nm": {
            "neff_femwell": float(m_fem_neff[-1]),
            "neff_lumerical": float(m_lum_neff[-1]),
            "rel_err_pct": float(abs(m_fem_neff[-1] - m_lum_neff[-1]) / m_lum_neff[-1] * 100.0),
            "t_femwell_s": float(m_fem_t[-1]),
            "t_lumerical_s": float(m_lum_t[-1]),
        },
    }
    with open(OUT_DIR / "b1_slot_paired_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved results to {OUT_DIR / 'b1_slot_paired.npz'}", flush=True)


if __name__ == "__main__":
    main()
