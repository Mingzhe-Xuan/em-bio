#!/usr/bin/env bash
#SBATCH --job-name=emfm-cpu
#SBATCH --partition=compute
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "${SLURM_SUBMIT_DIR:?}"
unset ALL_PROXY HTTP_PROXY HTTPS_PROXY all_proxy http_proxy https_proxy
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export NUMEXPR_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
task_source_commit=$(git rev-parse HEAD)
export EMFM_JOB_SOURCE_COMMIT="$task_source_commit"
task_started_at=$(date -u +%Y-%m-%dT%H:%M:%SZ)
task_finish() {
  task_exit=$?
  printf '{"job_id":"%s","source_commit":"%s","exit_code":%d,"started_at":"%s","finished_at":"%s"}\n' \
    "$SLURM_JOB_ID" "$task_source_commit" "$task_exit" "$task_started_at" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    > "logs/job-$SLURM_JOB_ID-status.json.tmp"
  mv "logs/job-$SLURM_JOB_ID-status.json.tmp" "logs/job-$SLURM_JOB_ID-status.json"
  exit "$task_exit"
}
trap task_finish EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
.venv/bin/python "$@"
