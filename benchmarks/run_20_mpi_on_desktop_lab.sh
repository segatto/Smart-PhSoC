#!/usr/bin/env bash
set -euo pipefail

ENV_BIN="/home/segatto/miniforge3/envs/photonic/bin"
PY="${ENV_BIN}/python"
MPIRUN="${ENV_BIN}/mpirun"
BASE="/home/segatto/Projetos/Smart-PhSoC"
LOG="${BASE}/logs/master_20_mpi.log"
mkdir -p "${BASE}/logs" "${BASE}/results"

export DISPLAY=""

echo "============================================================" | tee "${LOG}"
echo "Smart-PhSoC 20-Topology Paired Suite (MPI-12 vs Lumerical): $(date)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

echo "[1/4] Part 1: 10 Vectorial FEM Topologies (Femwell vs. Lumerical MODE)..." | tee -a "${LOG}"
OMP_NUM_THREADS=8 "${PY}" "${BASE}/benchmarks/run_20_fem_part.py" 2>&1 | tee -a "${LOG}"

echo "[2/4] Part 2A: 10 Full-Wave 2D-FDTD Topologies (PyMeep mpirun -np 12)..." | tee -a "${LOG}"
OMP_NUM_THREADS=1 "${MPIRUN}" -np 12 "${PY}" "${BASE}/benchmarks/run_20_fdtd_meep_mpi.py" 2>&1 | tee -a "${LOG}"

echo "[3/4] Part 2B: 10 Full-Wave 2D-FDTD Topologies (Ansys Lumerical FDTD)..." | tee -a "${LOG}"
"${PY}" "${BASE}/benchmarks/run_20_fdtd_lumerical.py" 2>&1 | tee -a "${LOG}"

echo "[4/4] Merging & Validating 20-Topology Paired Suite..." | tee -a "${LOG}"
"${PY}" "${BASE}/benchmarks/merge_20_suite.py" 2>&1 | tee -a "${LOG}"

echo "============================================================" | tee -a "${LOG}"
echo "ALL 20 PAIRED TOPOLOGIES COMPLETED: $(date)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
