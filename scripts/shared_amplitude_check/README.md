# Run the direct hypothesis check

`run.py` requires Slurm, the exact submitted source, an owned persistent task
root and SHA-pinned successful original program/state producers. It uses the
existing scientific Python environment; no downloads or new model weights.

Required flags: `--program-parent`, `--program-status`, `--state-input`,
`--state-status`, `--storage-root`, `--run-id`, `--expected-source`.
The default plan is `configs/deconvolution-shared-amplitude-check-v1.json`.
Submit with the existing `scripts/external_baselines/slurm_snapshot.sh` wrapper,
1 CPU,8 GiB host memory, no GPU and a30-minute limit. Outputs go to a new
`runs/deconvolution-shared-amplitude-check/<run-id>` directory; existing runs
are never overwritten. A completed manifest requires the whole eight-donor
diagnostic and all bootstrap refits to qualify.
