#!/usr/bin/env bash
#SBATCH --partition=compute
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
set -euo pipefail
test -n "${SLURM_JOB_ID:-}"
cd "${SLURM_SUBMIT_DIR:?}"
task_source_commit="$1"; shift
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
task_launcher="/data/users/xmz/em-bio/cache/external-source-launchers/$task_source_commit-$SLURM_JOB_ID.py"
mkdir -p /data/users/xmz/em-bio/cache/external-source-launchers
git show "$task_source_commit:scripts/external_baselines/snapshot.py" > "$task_launcher"
.venv/bin/python "$task_launcher" --source "$task_source_commit" "$@"
