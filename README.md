# Smart-PhSoC: Open-Source Agentic Framework for MCP-Orchestrated Photonic Integrated Circuit Design

**Author:** Prof. Marcelo E. V. Segatto  
**Affiliation:** IN-Foton (National Institute of Photonics for Digital Transformation) / Telecommunications Laboratory (LabTel) / Department of Electrical Engineering / Federal University of Espírito Santo (UFES), Vitória, ES, Brazil.

This repository contains the complete, audited open-source codebase, Model Context Protocol (MCP) server, 220 nm SOI PDK knowledge base, paired Ansys Lumerical (`lumapi` & `.fsp`) comparison scripts, OS execution scripts, raw telemetry logs, and GDSII layouts accompanying our arXiv preprint. *(Per author policy, the LaTeX manuscript source is intentionally excluded from this repository.)*

---

## Repository Structure

```text
Smart-PhSoC/
├── mcp_server/
│   └── smart_phsoc_mcp.py                 # Live FastMCP (mcp v1.30.0) JSON-RPC 2.0 server with Pydantic + KLayout C++ DRC
├── knowledge_base/
│   └── soi_220nm_pdk.json                 # Machine-readable 220 nm SOI PDK rules, Sellmeier dispersion & numerical guardrails
├── benchmarks/
│   ├── run_all_on_desktop_lab.sh          # End-to-end OS/systemd orchestration script executed on desktop-lab
│   ├── run_agentic_telemetry.py           # 20-call MCP reliability suite + 3 real closed-loop self-healing workflows
│   ├── b1_slot_waveguide_fem_vs_lumerical.py   # Benchmark 1: femwell FEM vs. Ansys Lumerical MODE (dispersion + 25->2.5 nm mesh)
│   ├── b2_mrr_fdtd_pymeep_vs_lumerical.py      # Benchmark 2: PyMeep 2D-FDTD vs. Ansys Lumerical 2D-FDTD (dx=20 nm, 4500 fs)
│   ├── b3_mzi_mesh_jax_vs_nelder_mead.py       # Benchmark 3: SAX+JAX autodiff vs. SciPy Nelder-Mead (2, 4, 8, 16 MZI stages)
│   ├── suite_oe_verified_paired.py             # 10-topology audited Optics Express paired benchmark suite
│   ├── fix_topologies_02_07_08_09.py           # Post-audit surgical polarization/energy-conservation fix script
│   └── generate_ieee_figures.py                # IEEE-standard figure generator (3.5 x 2.625 in, white-background field maps)
├── results/
│   ├── *.json, *.csv, *.npz               # Raw audited datasets from desktop-lab
│   ├── *.fsp                              # Ansys Lumerical FDTD project files for third-party verification
│   └── gds_verified/*.gds                 # Parametric gdsfactory GDSII layouts verified by KLayout C++ DRC
├── telemetry_logs/
│   ├── agentic_telemetry_report.json      # Raw JSON traces for SH-01, SH-02, SH-03 and 20-call reliability stats
│   └── sh03_attempt*.gds                  # Pre- and post-self-healing GDSII masks (12 DRC violations -> 0)
├── logs/
│   ├── master_run.log                     # Full workstation execution log
│   └── fix_run.log                        # Post-audit verification log
└── docs/
    └── AUDITORIA_FORENSE_V1.md            # Internal forensic audit report documenting all v1->v2 corrections
```

---

## Hardware & Software Environment (`desktop-lab`)

- **CPU / RAM:** 12th Gen Intel Core i9-12900KF (16 cores / 24 threads), 64 GB DDR4 RAM, Ubuntu Linux x86_64.
- **Open-Source Python Stack (`photonic` Conda env, Python 3.12):** `femwell 0.1.12`, `scikit-fem 12.0.2`, `PyMeep` (OpenMPI 4.1), `sax 0.18.2`, `jax 0.9.2`, `gdsfactory 9.50.0`, `klayout 0.30.12`, `mcp 1.30.0`, `scipy 1.18.1`, `matplotlib 3.11.2`.
- **Commercial Baseline:** Ansys Lumerical v261 (`MODE 7.27.4572`, `FDTD 8.35.4572`) via headless `lumapi`.
- **LLM Reasoning Layer:** Google Gemini 2.5 Pro / Flash via HTTPS API (0 GB local GPU VRAM).

---

## Quick Reproduction

```bash
# Run the complete audited suite via systemd-run (immune to SSH disconnect)
systemd-run --user --unit=smart-phsoc-audit \
  /bin/bash /home/segatto/Projetos/Smart-PhSoC/benchmarks/run_all_on_desktop_lab.sh

# Or launch the live MCP server
python mcp_server/smart_phsoc_mcp.py
```
