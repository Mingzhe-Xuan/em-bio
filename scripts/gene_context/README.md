# Slurm-only gene-context entry

`run.py` requires raw input plus baseline, sampling, numerical-regression,
initialization and capacity screen directories, their independent status files,
owned storage root, fresh run ID and exact submitted source. The frozen plan
pins every parent manifest, successful source, protocol and full payload SHA.
It rejects non-Slurm execution before accessing actual data. Existing historical
run directories, parameters and targets are preserved.

New outputs go to the task root under `runs/deconvolution-gene-context/<run-id>`.
Completion is written only after original fixed-baseline replay and all frozen
denominators pass; fit failures and convergence failures remain in the results.
