# Smart-PhSoC: Open-Source Agentic Framework for MCP-Orchestrated Photonic Integrated Circuit Design

**Author:** Prof. Marcelo E. V. Segatto  
**Affiliation:** IN-Foton (National Institute of Photonics for Digital Transformation) / Telecommunications Laboratory (LabTel) / Department of Electrical Engineering / Federal University of Espírito Santo (UFES), Vitória, ES, Brazil.

This repository contains the complete, audited open-source codebase, Model Context Protocol (MCP) server, 220 nm SOI PDK knowledge base, **20 strictly paired Ansys Lumerical (`lumapi` & `.fsp`) benchmarks** (10 vectorial FEM + 10 MPI-12 full-wave 2D-FDTD), OS execution scripts, raw telemetry logs, and GDSII layouts accompanying our arXiv preprint. *(Per author policy, the LaTeX manuscript source is intentionally excluded from this repository.)*

---

## Key Audited Results (`desktop-lab`: Intel Core i9-12900KF, 64 GB RAM)

- **MCP Reliability & Self-Healing:** 14/14 nominal first-pass success, 6/6 injected fault interception (0.1 ms Pydantic/PDK guardrails; 0.62 s KLayout C++ DRC), and 3/3 autonomous closed-loop recoveries (`SH-01`, `SH-02`, `SH-03`).
- **20 Audited Topologies (100% Paired Against Ansys Lumerical MODE & FDTD):**
  - **#01–#10 (2D Vectorial FEM — `femwell` vs. Lumerical MODE):** Mean discrepancy **0.121%** (range 0.013%–0.508%); `femwell` faster on 8/10 structures (0.89–2.29 s vs. 2.14–2.38 s).
  - **#11–#20 (2D Full-Wave FDTD — `PyMeep mpirun -np 12` vs. Lumerical FDTD):** Mean discrepancy **0.727%** (median 0.142%); `PyMeep` MPI-12 achieves up to **1.55× speedup** on compact devices (#19 Y-junction, #20 directional coupler) and 0.016%–0.066% error on gratings, Bragg stopbands, SWGs, and ultra-compact microrings.
  - **Overall 20-Topology Agreement:** Mean discrepancy **0.424%**, median **0.087%**.

---

## Repository Structure

```text
Smart-PhSoC/
├── mcp_server/smart_phsoc_mcp.py          # Live FastMCP (mcp v1.30.0) JSON-RPC 2.0 server
├── knowledge_base/soi_220nm_pdk.json      # Curated 220 nm SOI PDK rules, Sellmeier models & guardrails
├── benchmarks/
│   ├── run_20_mpi_on_desktop_lab.sh       # Master OS script (FEM + PyMeep mpirun -np 12 + Lumerical FDTD)
│   ├── run_20_fem_part.py                 # Topologies #01-#10: femwell vs. Lumerical MODE
│   ├── run_20_fdtd_meep_mpi.py            # Topologies #11-#20: PyMeep 2D-FDTD under mpirun -np 12
│   ├── run_20_fdtd_lumerical.py           # Topologies #11-#20: Ansys Lumerical 2D-FDTD via lumapi
│   ├── merge_20_suite.py                  # Unified 20-topology verification & CSV/JSON export
│   ├── b1_slot_waveguide_fem_vs_lumerical.py  # Benchmark 1: Dispersion + 25->2.5 nm mesh study
│   ├── run_agentic_telemetry.py           # 20-call MCP reliability + 3 self-healing traces
│   └── generate_ieee_figures.py           # IEEE-standard figure generator (3.5 x 2.625 in, white-bg fields)
├── results/
│   ├── suite_20_oe_audited_real.{csv,json}# Complete 20-topology paired dataset
│   ├── lumerical_fsp_20/*.fsp             # All 10 Ansys Lumerical FDTD project files (#11-#20)
│   └── gds_verified_20/*.gds              # All 20 parametric gdsfactory GDSII layouts
├── telemetry_logs/                        # Raw JSON self-healing traces & pre/post DRC GDSII
└── logs/master_20_mpi.log                 # Complete workstation execution log
```
