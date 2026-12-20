#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC End-to-End Case Study — Stage 1:
Inverse Design of a Broadband 2x2 Subwavelength Grating (SWG) MMI Coupler
for a 16-Channel ITU-T G.694.1 (100 GHz / 0.8 nm) Optical FFT Demultiplexer.

Strictly obeys Electromagnetic Auditor rules:
  - Discrete nanometric SWG teeth (NO Rytov effective-medium approximation).
  - Spatial discretization dx = dy = 20 nm (resolution = 50 px/um).
  - Minimum Feature Size (MFS) >= 100 nm enforced on pitch*ff and pitch*(1-ff).
  - Executed in parallel via `mpirun -np 12` on desktop-lab.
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

N_SLAB_TE = 2.8400   # 220 nm SOI TE0 effective slab index
N_SIO2 = 1.4440      # SiO2 cladding
DX_UM = 0.020        # 20 nm uniform grid (50 px/um, Auditor compliant)
RES_PX = int(round(1.0 / DX_UM))
W_WG = 0.50          # Access waveguide width (um)
WL_MIN, WL_MAX = 1.540, 1.562
WL_C = 1.55012       # ITU-T Ch 34 (193.4 THz)
FCEN = 0.5 * (1.0 / WL_MIN + 1.0 / WL_MAX)
DF = (1.0 / WL_MIN - 1.0 / WL_MAX)


def log(msg: str):
    if mp.am_master():
        print(msg, flush=True)


def build_swg_mmi_geometry(w_mmi: float, n_periods: int, pitch: float, ff: float, y_port: float, w_tap: float, l_tap: float):
    """Build discrete nanometric SWG 2x2 MMI geometry (all features >= 100 nm)."""
    core = mp.Medium(index=N_SLAB_TE)
    l_mmi = n_periods * pitch
    geom = []

    # Discrete SWG teeth inside multimode region
    x0 = -l_mmi / 2.0
    tooth_len = pitch * ff
    for k in range(n_periods):
        xc = x0 + (k + 0.5) * pitch
        geom.append(mp.Block(size=mp.Vector3(tooth_len, w_mmi, mp.inf), center=mp.Vector3(xc, 0, 0), material=core))

    # Linear tapers + straight access waveguides (2 inputs left, 2 outputs right)
    for sx_sign in (-1.0, 1.0):
        x_mmi_edge = sx_sign * (l_mmi / 2.0)
        x_tap_end = sx_sign * (l_mmi / 2.0 + l_tap)
        x_wg_ctr = sx_sign * (l_mmi / 2.0 + l_tap + 3.0)
        for sy_sign in (-1.0, 1.0):
            yc = sy_sign * y_port
            verts = [
                mp.Vector3(x_mmi_edge, yc - w_tap / 2.0),
                mp.Vector3(x_mmi_edge, yc + w_tap / 2.0),
                mp.Vector3(x_tap_end, yc + W_WG / 2.0),
                mp.Vector3(x_tap_end, yc - W_WG / 2.0),
            ]
            geom.append(mp.Prism(vertices=verts, height=mp.inf, material=core))
            geom.append(mp.Block(size=mp.Vector3(6.0, W_WG, mp.inf), center=mp.Vector3(x_wg_ctr, yc, 0), material=core))

    return geom, l_mmi


def eval_swg_mmi(params: dict, n_freq: int = 21, capture_field: bool = False):
    w_mmi = params["w_mmi"]
    n_periods = int(params["n_periods"])
    pitch = params["pitch"]
    ff = params["ff"]
    y_port = params["y_port"]
    w_tap = params["w_tap"]
    l_tap = params["l_tap"]

    # Enforce MFS >= 100 nm guardrail
    if pitch * ff < 0.100 or pitch * (1.0 - ff) < 0.100:
        return {"fom": 1e3, "valid": False}

    geom, l_mmi = build_swg_mmi_geometry(w_mmi, n_periods, pitch, ff, y_port, w_tap, l_tap)
    pml = 1.0
    sx = l_mmi + 2.0 * l_tap + 8.0
    sy = w_mmi + 4.4
    x_src = -(l_mmi / 2.0 + l_tap + 2.0)
    x_mon = +(l_mmi / 2.0 + l_tap + 1.6)

    cell = mp.Vector3(sx, sy, 0)
    core, clad = mp.Medium(index=N_SLAB_TE), mp.Medium(index=N_SIO2)
    src = [
        mp.EigenModeSource(
            src=mp.GaussianSource(FCEN, fwidth=DF * 1.8),
            center=mp.Vector3(x_src, y_port, 0),
            size=mp.Vector3(0, 1.3, 0),
            eig_band=1,
            eig_parity=mp.EVEN_Z + mp.ODD_Y,
            eig_match_freq=True,
        )
    ]

    # Reference straight waveguide for exact S-parameter normalization
    sim_r = mp.Simulation(
        cell_size=cell, boundary_layers=[mp.PML(pml)],
        geometry=[mp.Block(size=mp.Vector3(mp.inf, W_WG, mp.inf), center=mp.Vector3(0, y_port, 0), material=core)],
        default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True,
    )
    fr_r = sim_r.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, y_port, 0), size=mp.Vector3(0, 1.3, 0)))
    sim_r.run(until_after_sources=mp.stop_when_fields_decayed(20, mp.Hz, mp.Vector3(x_mon, y_port, 0), 1e-4))
    res_r = sim_r.get_eigenmode_coefficients(fr_r, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y)
    a_in = np.array(res_r.alpha[0, :, 0])  # forward complex amplitude
    freqs = np.array(mp.get_flux_freqs(fr_r))
    sim_r.reset_meep()

    # Full discrete SWG 2x2 MMI simulation
    t0 = time.perf_counter()
    sim = mp.Simulation(
        cell_size=cell, boundary_layers=[mp.PML(pml)],
        geometry=geom, default_material=clad, sources=src, resolution=RES_PX, eps_averaging=True,
    )
    m_bar = sim.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, y_port, 0), size=mp.Vector3(0, 1.3, 0)))
    m_cross = sim.add_mode_monitor(FCEN, DF, n_freq, mp.ModeRegion(center=mp.Vector3(x_mon, -y_port, 0), size=mp.Vector3(0, 1.3, 0)))
    sim.run(until_after_sources=mp.stop_when_fields_decayed(25, mp.Hz, mp.Vector3(x_mon, y_port, 0), 1e-4))
    t_dev = time.perf_counter() - t0

    c_bar = np.array(sim.get_eigenmode_coefficients(m_bar, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y).alpha[0, :, 0])
    c_cross = np.array(sim.get_eigenmode_coefficients(m_cross, [1], eig_parity=mp.EVEN_Z + mp.ODD_Y).alpha[0, :, 0])
    sim.reset_meep()

    wl_um = 1.0 / freqs
    order = np.argsort(wl_um)
    wl_um = wl_um[order]
    s_bar = (c_bar / a_in)[order]
    s_cross = (c_cross / a_in)[order]

    p_bar = np.abs(s_bar) ** 2
    p_cross = np.abs(s_cross) ** 2
    p_tot = p_bar + p_cross
    el_db = -10.0 * np.log10(np.clip(p_tot, 1e-6, 1.0))
    imb_db = np.abs(10.0 * np.log10(np.clip(p_bar, 1e-6, 1.0) / np.clip(p_cross, 1e-6, 1.0)))
    phase_diff_deg = np.degrees(np.angle(s_cross / s_bar))

    # Broadband FOM: minimize deviation from 50/50 split + excess loss across ITU-T C-band window
    fom = float(np.mean((p_bar - 0.5) ** 2 + (p_cross - 0.5) ** 2) + 0.5 * np.mean((1.0 - p_tot) ** 2))

    out = {
        "valid": True,
        "fom": fom,
        "t_dev_s": t_dev,
        "wl_um": wl_um,
        "s_bar": s_bar,
        "s_cross": s_cross,
        "p_bar": p_bar,
        "p_cross": p_cross,
        "mean_el_db": float(np.mean(el_db)),
        "mean_imb_db": float(np.mean(imb_db)),
        "mean_phase_diff_deg": float(np.mean(phase_diff_deg)),
        "l_mmi_um": l_mmi,
    }

    if capture_field:
        sim_cw = mp.Simulation(
            cell_size=cell, boundary_layers=[mp.PML(pml)], geometry=geom, default_material=clad,
            sources=[mp.EigenModeSource(src=mp.ContinuousSource(frequency=1.0 / WL_C, width=4.0), center=mp.Vector3(x_src, y_port, 0), size=mp.Vector3(0, 1.3, 0), eig_band=1, eig_parity=mp.EVEN_Z + mp.ODD_Y)],
            resolution=RES_PX, eps_averaging=True,
        )
        sim_cw.run(until=95.0)
        out["hz_field"] = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Hz)
        out["eps_map"] = sim_cw.get_array(center=mp.Vector3(0, 0, 0), size=mp.Vector3(sx - 2 * pml, sy - 2 * pml, 0), component=mp.Dielectric)
        out["field_extent"] = [-(sx - 2 * pml) / 2.0, (sx - 2 * pml) / 2.0, -(sy - 2 * pml) / 2.0, (sy - 2 * pml) / 2.0]
        sim_cw.reset_meep()

    return out


def main():
    t_start = time.perf_counter()
    log(f"=== Case Study Stage 1: Inverse Design of SWG 2x2 MMI (PyMeep MPI-{mp.count_processors()}, dx=20 nm) ===")

    # Initial physically-grounded seed from Smart-PhSoC Knowledge Base (W=3.6 um, paired interference 2x2 MMI -> y_port = W/6 = 0.60 um or general W/4 = 0.90 um)
    # Using general 2x2 MMI (ports at +/- W/4): L_3dB ~ 1.5 * L_pi, reduced by SWG index engineering!
    best_p = {
        "w_mmi": 3.60,
        "n_periods": 60,   # L_mmi = 60 * 0.24 = 14.4 um
        "pitch": 0.240,    # 240 nm (MFS: 120 nm tooth / 120 nm gap >= 100 nm)
        "ff": 0.54,        # 129.6 nm Si / 110.4 nm SiO2
        "y_port": 0.90,
        "w_tap": 1.10,
        "l_tap": 2.00,
    }

    history = []
    # Stage A: Coarse length & width exploration (self-guided coordinate sweep)
    log("[Phase A] Coarse SWG length (N_periods) exploration for 3-dB self-imaging...")
    best_res = None
    for n_per in [48, 56, 64, 72, 80, 88]:
        cand = dict(best_p, n_periods=n_per)
        r = eval_swg_mmi(cand, n_freq=15)
        history.append({"iter": len(history) + 1, "phase": "coarse_N", "params": cand, "fom": r["fom"], "el_db": r["mean_el_db"], "imb_db": r["mean_imb_db"]})
        log(f"  Iter {len(history):02d} | N={n_per:2d} (L={r['l_mmi_um']:.2f}um) | FOM={r['fom']:.5f} | EL={r['mean_el_db']:.2f} dB | Imb={r['mean_imb_db']:.2f} dB")
        if best_res is None or r["fom"] < best_res["fom"]:
            best_res = r
            best_p = dict(cand)

    # Stage B: Fine multi-parameter inverse optimization (N_periods, ff, y_port, w_tap)
    log("[Phase B] Fine inverse refinement of N_periods, SWG duty-cycle (ff), and port offset (y_port)...")
    # Refine N_periods around best
    n0 = best_p["n_periods"]
    for n_per in [n0 - 4, n0 - 2, n0 + 2, n0 + 4]:
        if n_per < 36:
            continue
        cand = dict(best_p, n_periods=n_per)
        r = eval_swg_mmi(cand, n_freq=15)
        history.append({"iter": len(history) + 1, "phase": "fine_N", "params": cand, "fom": r["fom"], "el_db": r["mean_el_db"], "imb_db": r["mean_imb_db"]})
        log(f"  Iter {len(history):02d} | N={n_per:2d} | FOM={r['fom']:.5f} | EL={r['mean_el_db']:.2f} dB | Imb={r['mean_imb_db']:.2f} dB")
        if r["fom"] < best_res["fom"]:
            best_res, best_p = r, dict(cand)

    # Refine SWG duty cycle ff (respecting MFS >= 100 nm -> 0.42 <= ff <= 0.58 for pitch=240 nm)
    for ff_val in [0.46, 0.50, 0.58]:
        cand = dict(best_p, ff=ff_val)
        r = eval_swg_mmi(cand, n_freq=15)
        history.append({"iter": len(history) + 1, "phase": "fine_ff", "params": cand, "fom": r["fom"], "el_db": r["mean_el_db"], "imb_db": r["mean_imb_db"]})
        log(f"  Iter {len(history):02d} | ff={ff_val:.2f} | FOM={r['fom']:.5f} | EL={r['mean_el_db']:.2f} dB | Imb={r['mean_imb_db']:.2f} dB")
        if r["fom"] < best_res["fom"]:
            best_res, best_p = r, dict(cand)

    # Refine y_port and w_tap
    for yp in [0.80, 0.85, 0.95, 1.00]:
        cand = dict(best_p, y_port=yp)
        r = eval_swg_mmi(cand, n_freq=15)
        history.append({"iter": len(history) + 1, "phase": "fine_yport", "params": cand, "fom": r["fom"], "el_db": r["mean_el_db"], "imb_db": r["mean_imb_db"]})
        log(f"  Iter {len(history):02d} | y_port={yp:.2f} | FOM={r['fom']:.5f} | EL={r['mean_el_db']:.2f} dB | Imb={r['mean_imb_db']:.2f} dB")
        if r["fom"] < best_res["fom"]:
            best_res, best_p = r, dict(cand)

    # Stage C: Final high-resolution spectral extraction (81 wavelengths) + Hz field snapshot
    log("[Phase C] High-resolution 81-point C-band S-parameter extraction + CW Hz field capture...")
    final_res = eval_swg_mmi(best_p, n_freq=81, capture_field=True)
    total_opt_s = time.perf_counter() - t_start

    log(
        f"\n=== SWG 2x2 MMI Inverse Design Completed in {total_opt_s:.1f} s ({len(history)} FDTD evaluations) ===\n"
        f"  Optimal Params: {best_p}\n"
        f"  Mean Excess Loss: {final_res['mean_el_db']:.3f} dB | Mean Imbalance: {final_res['mean_imb_db']:.3f} dB | "
        f"Phase Diff: {final_res['mean_phase_diff_deg']:.2f} deg | Single-run time: {final_res['t_dev_s']:.2f} s"
    )

    if mp.am_master():
        np.savez(
            RES_DIR / "swg_mmi2x2_meep_opt.npz",
            wl_um=final_res["wl_um"],
            s_bar=final_res["s_bar"],
            s_cross=final_res["s_cross"],
            p_bar=final_res["p_bar"],
            p_cross=final_res["p_cross"],
            hz_field=final_res["hz_field"],
            eps_map=final_res["eps_map"],
            field_extent=np.array(final_res["field_extent"]),
        )
        meta = {
            "optimal_params": best_p,
            "total_opt_wall_s": total_opt_s,
            "n_fdtd_evals": len(history),
            "single_run_meep_mpi12_s": final_res["t_dev_s"],
            "mean_el_db": final_res["mean_el_db"],
            "mean_imb_db": final_res["mean_imb_db"],
            "mean_phase_diff_deg": final_res["mean_phase_diff_deg"],
            "history": history,
        }
        (RES_DIR / "swg_mmi2x2_meep_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
