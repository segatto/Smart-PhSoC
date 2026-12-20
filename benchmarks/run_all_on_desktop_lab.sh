#!/usr/bin/env bash
set -euo pipefail

PY="/home/segatto/miniforge3/envs/photonic/bin/python"
BASE="/home/segatto/Projetos/Smart-PhSoC"
LOG="${BASE}/logs/master_run.log"
mkdir -p "${BASE}/logs" "${BASE}/results" "${BASE}/telemetry_logs"

export DISPLAY=""
export OMP_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=8

echo "============================================================" | tee "${LOG}"
echo "Smart-PhSoC Audited Suite Execution Started: $(date)" | tee -a "${LOG}"
echo "Host: $(hostname) | Cores: $(nproc)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

if [[ ! -f "${BASE}/telemetry_logs/agentic_telemetry_report.json" ]]; then
    echo "[1/5] Running Agentic MCP Telemetry & Self-Healing Suite..." | tee -a "${LOG}"
    "${PY}" "${BASE}/benchmarks/run_agentic_telemetry.py" 2>&1 | tee -a "${LOG}"
else
    echo "[1/5] Skipping Agentic Telemetry (already completed)." | tee -a "${LOG}"
fi

if [[ ! -f "${BASE}/results/b3_mzi_real_summary.json" ]]; then
    echo "[2/5] Running Benchmark 3 (JAX Autodiff vs. SciPy Nelder-Mead)..." | tee -a "${LOG}"
    "${PY}" "${BASE}/benchmarks/b3_mzi_mesh_jax_vs_nelder_mead.py" 2>&1 | tee -a "${LOG}"
else
    echo "[2/5] Skipping Benchmark 3 (already completed)." | tee -a "${LOG}"
fi

if [[ ! -f "${BASE}/results/b1_slot_paired_summary.json" ]]; then
    echo "[3/5] Running Benchmark 1 (Slot Waveguide FEM vs. Lumerical MODE)..." | tee -a "${LOG}"
    "${PY}" "${BASE}/benchmarks/b1_slot_waveguide_fem_vs_lumerical.py" 2>&1 | tee -a "${LOG}"
    sleep 3
else
    echo "[3/5] Skipping Benchmark 1 (already completed)." | tee -a "${LOG}"
fi

if [[ ! -f "${BASE}/results/b2_mrr_paired_summary.json" ]]; then
    echo "[4/5] Running Benchmark 2 (MRR 2D-FDTD PyMeep vs. Lumerical FDTD)..." | tee -a "${LOG}"
    "${PY}" "${BASE}/benchmarks/b2_mrr_fdtd_pymeep_vs_lumerical.py" 2>&1 | tee -a "${LOG}"
    sleep 3
else
    echo "[4/5] Skipping Benchmark 2 (already completed)." | tee -a "${LOG}"
fi

if [[ ! -f "${BASE}/results/suite_10_oe_audited_real.json" ]]; then
    echo "[5/5] Running 10-Topology Audited Optics Express Paired Suite..." | tee -a "${LOG}"
    "${PY}" "${BASE}/benchmarks/suite_oe_verified_paired.py" 2>&1 | tee -a "${LOG}"
else
    echo "[5/5] Skipping 10-Topology Suite (already completed)." | tee -a "${LOG}"
fi

echo "============================================================" | tee -a "${LOG}"
echo "ALL AUDITED SIMULATIONS COMPLETED SUCCESSFULLY: $(date)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
