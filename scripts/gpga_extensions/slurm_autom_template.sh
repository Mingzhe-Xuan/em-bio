#!/usr/bin/env bash
#SBATCH --job-name=gpga-autom
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/gpga-autom-%j.out

# Template Slurm submission script (compliant with AGENTS.md) for running
# GPGA-AutoM (LODO-CV 1-SE + BMA) and gene-level Bootstrap 95% CI on
# preprocessed Pancreas / PBMC / Mixtures .npz panels on Guqq2.
#
# Usage:
#   mkdir -p logs
#   PANEL_NPZ=/path/to/pancreas_panel.npz OUT_DIR=outputs/pancreas_autom \
#     sbatch scripts/gpga_extensions/slurm_autom_template.sh

set -euo pipefail

: "${PANEL_NPZ:?Set PANEL_NPZ=/path/to/panel.npz before submitting}"
: "${OUT_DIR:?Set OUT_DIR=/path/to/output_dir before submitting}"

CANDIDATES="${CANDIDATES:-1 2 4 8 16}"
N_BOOT="${N_BOOT:-200}"
SEED="${SEED:-20261220}"

export PYTHONPATH="src:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

python scripts/gpga_extensions/run_real_panel.py \
  --input "${PANEL_NPZ}" \
  --out "${OUT_DIR}" \
  --candidates ${CANDIDATES} \
  --n-boot "${N_BOOT}" \
  --seed "${SEED}"
