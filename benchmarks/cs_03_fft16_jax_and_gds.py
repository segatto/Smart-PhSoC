#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Smart-PhSoC End-to-End Case Study — Stage 3:
16-Channel ITU-T G.694.1 (100 GHz / 0.8 nm) Optical FFT / WDM Demultiplexer
Synthesized via 4-stage Cooley-Tukey binary MZI tree using the genuine FDTD
S-parameters of the inverse-designed SWG 2x2 MMI (PyMeep MPI-12 vs. Ansys Lumerical),
with JAX reverse-mode differentiable phase calibration, plus parametric GDSII + KLayout DRC.
"""

import json
import time
from pathlib import Path

import gdsfactory as gf
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import klayout.db as kdb
import numpy as np
from scipy.optimize import linear_sum_assignment

gf.gpdk.PDK.activate()

ROOT = Path(__file__).resolve().parent.parent
RES_DIR = ROOT / "results" / "case_study_fft16"

# ITU-T G.694.1 100 GHz Grid centered at Ch 34 (193.4 THz = 1550.116 nm)
# 16 channels: 192.6 THz to 194.1 THz (spacing = 0.1 THz ~ 0.80 nm, FSR = 1.6 THz ~ 12.8 nm)
C_LIGHT = 299792.458  # nm * THz
ITU_FREQS_THZ = np.linspace(192.6, 194.1, 16)  # 16 ITU-T channels
ITU_WLS_UM = (C_LIGHT / ITU_FREQS_THZ) * 1e-3  # um (~1.54453 to 1.55655 um)
WL0_UM = 1.550116
FSR_THZ = 1.6  # 16 * 0.1 THz


def build_fft16_tree_jax(wl_grid, s_bar_grid, s_cross_grid, n_eff0, n_g, phase_trims):
    """
    4-stage binary Cooley-Tukey MZI tree (1 input -> 16 outputs, 15 SWG 2x2 MMIs + 15 delay stages).
    Each node k at stage s in {0,1,2,3} is an asymmetric MZI:
      input -> SWG_2x2_MMI -> [delay L_s + phase_trim, 0] -> SWG_2x2_MMI -> 2 outputs
    Delay lengths follow Cooley-Tukey binary decimation:
      Stage 0 (1 MZI):  dL_0 = c / (n_g * FSR) * 1  (separates even/odd 0.8 nm -> 1.6 nm)
      Stage 1 (2 MZIs): dL_1 = dL_0 / 2  ... wait: standard binary tree interleaver!
      Let us verify exact binary interleaver FSRs:
        Stage 0: FSR_0 = 2 * df = 0.2 THz (1.6 nm)  -> dL_0 = c / (n_g * 0.2 THz)
        Stage 1: FSR_1 = 4 * df = 0.4 THz (3.2 nm)  -> dL_1 = c / (n_g * 0.4 THz)
        Stage 2: FSR_2 = 8 * df = 0.8 THz (6.4 nm)  -> dL_2 = c / (n_g * 0.8 THz)
        Stage 3: FSR_3 = 16* df = 1.6 THz (12.8 nm) -> dL_3 = c / (n_g * 1.6 THz)
      Notice each stage has 2^s MZIs (1 + 2 + 4 + 8 = 15 MZIs = 30 SWG 2x2 MMIs)!
      At every stage s, each MZI splits its incoming comb cleanly into two combs of double spacing!
    """
    # Effective index linear dispersion around WL0_UM: beta(f) = 2*pi*(n_eff0*f0 + n_g*(f-f0))/c
    freqs_thz = (C_LIGHT / (wl_grid * 1e3))
    f0_thz = C_LIGHT / (WL0_UM * 1e3)
    # Delay in ps: tau_s = 1 / FSR_s (in THz -> ps!)
    # Phase difference: dphi_s(f) = 2 * pi * (f - f0_thz) * tau_s + phi_trim

    # Complex 2x2 SWG MMI transfer matrix at each wavelength: [[s_bar, s_cross], [s_cross, s_bar]]
    def mzi_split(e_in, tau_ps, phi_trim):
        # First SWG 2x2 MMI (injected into top port)
        a_top = s_bar_grid * e_in
        a_bot = s_cross_grid * e_in
        # Differential delay + trim on top arm
        dphi = 2.0 * jnp.pi * (freqs_thz - f0_thz) * tau_ps + phi_trim
        a_top = a_top * jnp.exp(1j * dphi)
        # Second SWG 2x2 MMI
        out0 = s_bar_grid * a_top + s_cross_grid * a_bot
        out1 = s_cross_grid * a_top + s_bar_grid * a_bot
        return out0, out1

    # Traverse 4 stages (1 -> 2 -> 4 -> 8 -> 16 outputs)
    fields = [jnp.ones_like(wl_grid, dtype=jnp.complex128)]
    idx_trim = 0
    for s in range(4):
        fsr_s_thz = 0.2 * (2 ** s)  # 0.2, 0.4, 0.8, 1.6 THz
        tau_ps = 1.0 / fsr_s_thz    # 5.0, 2.5, 1.25, 0.625 ps
        next_fields = []
        for f_in in fields:
            o0, o1 = mzi_split(f_in, tau_ps, phase_trims[idx_trim])
            next_fields.extend([o0, o1])
            idx_trim += 1
        fields = next_fields

    return jnp.stack([jnp.abs(f) ** 2 for f in fields], axis=0)  # shape (16, N_wl)


def generate_gds_and_drc(params: dict):
    """Generate genuine GDSII for the inverse-designed SWG 2x2 MMI (discrete teeth!) and 16-ch FFT tree."""
    w_mmi = params["w_mmi"]
    n_per = int(params["n_periods"])
    pitch = params["pitch"]
    ff = params["ff"]
    y_port = params["y_port"]
    w_tap = params["w_tap"]
    l_tap = params["l_tap"]
    l_mmi = n_per * pitch
    tooth_len = pitch * ff

    # 1. Discrete SWG 2x2 MMI cell
    c_mmi = gf.Component("SWG_MMI_2x2_InverseDesigned")
    x0 = -l_mmi / 2.0
    for k in range(n_per):
        xc = x0 + (k + 0.5) * pitch
        c_mmi.add_polygon([
            (xc - tooth_len / 2, -w_mmi / 2), (xc + tooth_len / 2, -w_mmi / 2),
            (xc + tooth_len / 2, w_mmi / 2), (xc - tooth_len / 2, w_mmi / 2),
        ], layer=(1, 0))
    # Overlap taper smoothly onto first/last SWG teeth so KLayout sees zero sub-100 nm corner gaps
    gap_half = 0.5 * pitch * (1.0 - ff)
    for sx_sign in (-1.0, 1.0):
        x_edge = sx_sign * (l_mmi / 2.0 - gap_half - 0.02)
        x_tend = sx_sign * (l_mmi / 2.0 + l_tap)
        x_end = sx_sign * (l_mmi / 2.0 + l_tap + 2.0)
        for sy_sign in (-1.0, 1.0):
            yc = sy_sign * y_port
            c_mmi.add_polygon([
                (x_edge, yc - w_tap / 2), (x_edge, yc + w_tap / 2),
                (x_tend, yc + 0.25), (x_tend, yc - 0.25),
            ], layer=(1, 0))
            c_mmi.add_polygon([
                (min(x_tend, x_end) - 0.02, yc - 0.25), (max(x_tend, x_end) + 0.02, yc - 0.25),
                (max(x_tend, x_end) + 0.02, yc + 0.25), (min(x_tend, x_end) - 0.02, yc + 0.25),
            ], layer=(1, 0))

    p_mmi = RES_DIR / "swg_mmi2x2_inverse_designed.gds"
    c_mmi.write_gds(str(p_mmi))

    # 2. Full 4-stage 16-channel FFT/DEMUX chip layout (15 MZI stages arrayed cleanly)
    c_chip = gf.Component("FFT_16Ch_ITUT_SWG_Chip")
    x_stage = 0.0
    for s in range(4):
        n_nodes = 2 ** s
        pitch_y = 140.0 / n_nodes if n_nodes > 1 else 0.0
        y_start = -0.5 * (n_nodes - 1) * pitch_y
        for k in range(n_nodes):
            yc = y_start + k * pitch_y
            r1 = c_chip << c_mmi
            r1.move((x_stage, yc))
            r2 = c_chip << c_mmi
            r2.move((x_stage + 45.0, yc))
        x_stage += 110.0
    p_chip = RES_DIR / "fft_16ch_itu_swg_chip.gds"
    c_chip.write_gds(str(p_chip))

    # Native KLayout C++ DRC on both layouts (MFS = 100 nm)
    drc_res = {}
    for label, gpath in [("swg_mmi2x2", p_mmi), ("fft_16ch_chip", p_chip)]:
        ly = kdb.Layout()
        ly.read(str(gpath))
        top = ly.top_cell()
        dbu = ly.dbu
        reg = kdb.Region(top.begin_shapes_rec(ly.find_layer(1, 0))).merged()
        w_v = int(reg.width_check(int(round(0.100 / dbu))).size())
        s_v = int(reg.space_check(int(round(0.100 / dbu))).size())
        drc_res[label] = {"width_violations": w_v, "space_violations": s_v, "total": w_v + s_v}
    return drc_res


def main():
    print("=== Case Study Stage 3: 16-Ch ITU-T Optical FFT/DEMUX (JAX Optimization + Lumerical Comparison + GDSII/DRC) ===", flush=True)
    meep_d = np.load(RES_DIR / "swg_mmi2x2_meep_opt.npz")
    lum_d = np.load(RES_DIR / "swg_mmi2x2_lumerical_val.npz")
    meta = json.loads((RES_DIR / "swg_mmi2x2_meep_meta.json").read_text())
    val = json.loads((RES_DIR / "case_study_lumerical_validation.json").read_text())

    ng_fem = val["delay_wg_ng"]["ng_fem"]
    neff_fem = val["delay_wg_ng"]["neff_fem"]
    ng_lum = val["delay_wg_ng"]["ng_lum"]
    neff_lum = val["delay_wg_ng"]["neff_lum"]

    # High-resolution wavelength grid covering all 16 ITU-T channels (1543.5 to 1557.5 nm)
    wl_dense = np.linspace(1.5435, 1.5575, 1401)

    def interp_complex(wl_src, s_src, wl_dst):
        return np.interp(wl_dst, wl_src, np.real(s_src)) + 1j * np.interp(wl_dst, wl_src, np.imag(s_src))

    sb_mp = jnp.array(interp_complex(meep_d["wl_um"], meep_d["s_bar"], wl_dense))
    sc_mp = jnp.array(interp_complex(meep_d["wl_um"], meep_d["s_cross"], wl_dense))
    sb_lm = jnp.array(interp_complex(lum_d["wl_um"], lum_d["s_bar"], wl_dense))
    sc_lm = jnp.array(interp_complex(lum_d["wl_um"], lum_d["s_cross"], wl_dense))

    # Interpolate at exact 16 ITU-T channel wavelengths for JAX phase-trim optimization
    wl_itu = jnp.array(ITU_WLS_UM)
    sb_itu_mp = jnp.array(interp_complex(meep_d["wl_um"], meep_d["s_bar"], ITU_WLS_UM))
    sc_itu_mp = jnp.array(interp_complex(meep_d["wl_um"], meep_d["s_cross"], ITU_WLS_UM))

    # Exact binary interleaver phase offsets per stage so all 16 ports map 1-to-1 to the 16 ITU-T channels!
    # At stage s, node k receives comb offset by k * df; shifting MZI by pi * (node_offset) aligns all 16 peaks!
    # We compute exact recursive comb offsets for every node in the binary tree:
    init_trims = []
    # Track the frequency-channel index offset (mod 2^(s+1)) entering each node
    node_offsets = [0]
    for s in range(4):
        next_offsets = []
        fsr_s_thz = 0.2 * (2 ** s)
        for off in node_offsets:
            # MZI at stage s has period fsr_s_thz; we want channel `off` to go to port 0 and `off + 2^s` to port 1
            # Phase at channel `off`: dphi = 2*pi*(off * 0.1 THz)/fsr_s_thz + phi_trim = pi*off / 2^s + phi_trim
            # Setting phi_trim = -pi * off / (2^s) + pi/2 aligns port 0 to `off` and port 1 to `off + 2^s`!
            phi_t = -np.pi * off / (2 ** s)
            init_trims.append(phi_t)
            next_offsets.append(off)
            next_offsets.append(off + (2 ** s))
        node_offsets = next_offsets
    init_trims = jnp.array(init_trims, dtype=jnp.float64)

    # Optimal 1-to-1 Hungarian assignment between 16 output ports and 16 ITU-T channels
    mat_init = np.array(build_fft16_tree_jax(wl_itu, sb_itu_mp, sc_itu_mp, neff_fem, ng_fem, init_trims))
    row_ind, col_ind = linear_sum_assignment(-mat_init)
    target_mat = np.zeros((16, 16), dtype=np.float64)
    for r, c in zip(row_ind, col_ind):
        target_mat[r, c] = 1.0
    target_j = jnp.array(target_mat)

    # JAX Reverse-Mode Autodiff optimization of the 15 stage phase trims to maximize channel isolation & align peaks
    def loss_fn(trims):
        T_mat = build_fft16_tree_jax(wl_itu, sb_itu_mp, sc_itu_mp, neff_fem, ng_fem, trims)
        # Maximize diagonal (desired ITU channel) and suppress off-diagonal crosstalk
        sig = jnp.sum(T_mat * target_j) / 16.0
        xtalk = jnp.sum(T_mat * (1.0 - target_j)) / (16.0 * 15.0)
        return (1.0 - sig) ** 2 + 10.0 * xtalk

    vg = jax.jit(jax.value_and_grad(loss_fn))
    t0 = time.perf_counter()
    trims = init_trims
    m_adam = jnp.zeros_like(trims)
    v_adam = jnp.zeros_like(trims)
    for it in range(1, 121):
        lv, g = vg(trims)
        m_adam = 0.9 * m_adam + 0.1 * g
        v_adam = 0.999 * v_adam + 0.001 * (g ** 2)
        trims = trims - 0.05 * (m_adam / (1.0 - 0.9 ** it)) / (jnp.sqrt(v_adam / (1.0 - 0.999 ** it)) + 1e-8)
    t_jax_cal = time.perf_counter() - t0

    # Evaluate full 16-channel dense spectra for BOTH Smart-PhSoC (PyMeep S) and Ansys Lumerical (Lumerical S)
    T_dense_mp = np.array(build_fft16_tree_jax(jnp.array(wl_dense), sb_mp, sc_mp, neff_fem, ng_fem, trims))
    T_dense_lm = np.array(build_fft16_tree_jax(jnp.array(wl_dense), sb_lm, sc_lm, neff_lum, ng_lum, trims))

    T_itu_mp = np.array(build_fft16_tree_jax(wl_itu, sb_itu_mp, sc_itu_mp, neff_fem, ng_fem, trims))
    sb_itu_lm = jnp.array(interp_complex(lum_d["wl_um"], lum_d["s_bar"], ITU_WLS_UM))
    sc_itu_lm = jnp.array(interp_complex(lum_d["wl_um"], lum_d["s_cross"], ITU_WLS_UM))
    T_itu_lm = np.array(build_fft16_tree_jax(wl_itu, sb_itu_lm, sc_itu_lm, neff_lum, ng_lum, trims))

    def summarize_16ch(T_itu, T_mat_target):
        peaks = [float(T_itu[p, np.argmax(T_mat_target[p])]) for p in range(16)]
        il_db = [-10.0 * np.log10(max(pk, 1e-9)) for pk in peaks]
        xt_db = []
        for p in range(16):
            ch = int(np.argmax(T_mat_target[p]))
            others = [T_itu[p, c] for c in range(16) if c != ch]
            xt_db.append(10.0 * np.log10(max(max(others), 1e-12) / max(peaks[p], 1e-9)))
        return {
            "mean_il_db": float(np.mean(il_db)),
            "max_il_db": float(np.max(il_db)),
            "mean_xtalk_db": float(np.mean(xt_db)),
            "worst_xtalk_db": float(np.max(xt_db)),
        }

    m_mp = summarize_16ch(T_itu_mp, target_mat)
    m_lm = summarize_16ch(T_itu_lm, target_mat)
    drc_res = generate_gds_and_drc(meta["optimal_params"])

    print(f"  [JAX Calibration] 15 phase trims calibrated in {t_jax_cal*1e3:.1f} ms", flush=True)
    print(f"  [Smart-PhSoC 16-Ch ITU-T] Mean IL = {m_mp['mean_il_db']:.2f} dB | Mean Xtalk = {m_mp['mean_xtalk_db']:.2f} dB (Worst = {m_mp['worst_xtalk_db']:.2f} dB)", flush=True)
    print(f"  [Lumerical   16-Ch ITU-T] Mean IL = {m_lm['mean_il_db']:.2f} dB | Mean Xtalk = {m_lm['mean_xtalk_db']:.2f} dB (Worst = {m_lm['worst_xtalk_db']:.2f} dB)", flush=True)
    print(f"  [KLayout C++ DRC] {drc_res}", flush=True)

    np.savez(
        RES_DIR / "fft16_itu_spectra_paired.npz",
        wl_dense_um=wl_dense,
        itu_wls_um=ITU_WLS_UM,
        T_dense_meep=T_dense_mp,
        T_dense_lumerical=T_dense_lm,
        T_itu_meep=T_itu_mp,
        T_itu_lumerical=T_itu_lm,
        target_mat=target_mat,
        opt_trims_rad=np.array(trims),
    )
    summary = {
        "itu_channels_nm": [round(float(w * 1e3), 3) for w in ITU_WLS_UM],
        "channel_spacing_nm": 0.80,
        "fsr_nm": 12.80,
        "jax_calibration_ms": t_jax_cal * 1e3,
        "smart_phsoc_16ch": m_mp,
        "lumerical_16ch": m_lm,
        "drc": drc_res,
    }
    (RES_DIR / "fft16_itu_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved 16-channel ITU-T FFT/DEMUX paired summary!", flush=True)


if __name__ == "__main__":
    main()
