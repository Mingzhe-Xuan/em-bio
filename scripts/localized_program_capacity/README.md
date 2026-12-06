# Frozen localized-response capacity diagnostic

[run.py](run.py) requires Slurm, the [plan](../../configs/deconvolution-localized-program-capacity-v1.json),
original parent 3635 input/status, owned persistent root, fresh run ID and exact
source. All parent artifact/status/source/protocol hashes are checked before
reading numerical traces. It fits no models and evaluates no new data.

Outputs in `deconvolution-localized-program-capacity` retain every candidate
error/score, explicitly truth-using oracle lower bounds, parent method rows,
selection regret and separate capacity checks. The original primary remains a
failed inference method. Source truth is used only for this post hoc diagnosis.
Read the [diagnostic contract](../../src/emfm/evaluation/localized_program_capacity/README.md)
before interpreting the bounds. Adopt every output and independent Slurm exit
record through SFTP/full SHA-256; do not parse actual traces locally.
