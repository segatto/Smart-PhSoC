#!/usr/bin/env bash
set -euo pipefail

ENV_BIN="/home/segatto/miniforge3/envs/photonic/bin"
PY="${ENV_BIN}/python"
MPIRUN="${ENV_BIN}/mpirun"
BASE="/home/segatto/Projetos/Smart-PhSoC"
LOG="${BASE}/logs/case_study_fft16.log"
mkdir -p "${BASE}/logs" "${BASE}/results/case_study_fft16"

export DISPLAY=""

echo "============================================================" | tee "${LOG}"
echo "Smart-PhSoC Case Study: 16-Ch ITU-T SWG Optical FFT: $(date)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"

echo "[1/3] Stage 1: SWG 2x2 MMI Inverse Design (PyMeep mpirun -np 12, dx=20nm)..." | tee -a "${LOG}"
OMP_NUM_THREADS=1 "${MPIRUN}" -np 12 "${PY}" "${BASE}/benchmarks/cs_01_swg_mmi_inverse_meep_mpi.py" 2>&1 | tee -a "${LOG}"

echo "[2/3] Stage 2: Independent Validation in Ansys Lumerical MODE & 2D-FDTD..." | tee -a "${LOG}"
OMP_NUM_THREADS=8 "${PY}" "${BASE}/benchmarks/cs_02_swg_mmi_lumerical_val.py" 2>&1 | tee -a "${LOG}"

echo "[3/3] Stage 3: 16-Channel ITU-T FFT Tree (JAX + GDSII + KLayout DRC)..." | tee -a "${LOG}"
OMP_NUM_THREADS=8 "${PY}" "${BASE}/benchmarks/cs_03_fft16_jax_and_gds.py" 2>&1 | tee -a "${LOG}"

echo "============================================================" | tee -a "${LOG}"
echo "CASE STUDY FFT-16 COMPLETED SUCCESSFULLY: $(date)" | tee -a "${LOG}"
echo "============================================================" | tee -a "${LOG}"
