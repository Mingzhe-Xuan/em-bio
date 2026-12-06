# Localized response on the fixed benchmark

Use [run.py](run.py) with the [frozen plan](../../configs/deconvolution-localized-program-cv-v1.json)
under the existing Slurm CPU wrapper. Arguments are the unchanged raw,
baseline, Kang, Baron and pancreas inputs/statuses, plus `--profile-input` and
`--profile-status` for the prior 3634 producer. Supply a fresh run ID, owned
persistent storage root and exact submitted source.

All parent source/protocol/manifest/status and artifact hashes are checked
before original cases are reconstructed. Raw-count, old-context and full-four
controls are replayed against the prior producer; failed replay withholds
completion while preserving diagnostics. No download, GPU, new package or new
benchmark is needed. Real fitting, score computation and parent trace parsing
remain Slurm-only. Output category: `deconvolution-localized-program-cv`.

All fit events, common gene folds, scores, catalogues, selections and prediction
rows must be SFTP-adopted with complete SHA-256 and independent successful Slurm
status before reporting. See the [model](../../src/emfm/models/localized_program_cv/README.md)
and [evaluation](../../src/emfm/evaluation/localized_program_cv/README.md) contracts.
