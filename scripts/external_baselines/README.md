# External baseline matrix

All actual data preparation, fitting, encoding, training and compilation runs
inside Slurm. The preparation entry requires the existing raw/baseline/Kang/
Baron/pancreas/profile/coherent/program inputs and statuses used by the frozen
source pipeline, plus storage-root, a unique run ID and exact submitted source.

The generated bundle preserves every original fold, gene axis, target and
calibration budget. Native technical references are explicitly labelled.
Evaluation truth is separate from inference inputs. Every run checks exact
source/status/protocol and all artifact hashes; original source files are
edited locally and synchronized by Git only.
