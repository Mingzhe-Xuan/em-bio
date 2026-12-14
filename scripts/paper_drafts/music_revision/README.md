# MuSiC manuscript integration

This module extends the current editable `docs/paper/iclr_draft` article using
the sealed MuSiC major-baseline collection (package job 4798). It leaves the
earlier manuscript producers and all estimators unchanged.

- `data.py` verifies the evidence inputs, exports the three-dataset paper scope,
  and formats tables. Main and clinical comparisons use prespecified seed
  20261214, retaining the original complete fold aggregation. Additional seed
  records remain in the supplementary data.
- `diagnostics.py` exports saved first-seed predictions and original weighted
  type errors under Slurm, without refitting estimators.
- `figures.py` renders the extended comparisons from those exports.
- `check.py` checks numerical continuity, coverage, units and source structure.
- `build.py` copies the current editable article, updates evidence and figures,
  compiles it and renders every PDF page for review in an immutable Slurm job.

Inputs are an SHA-pinned ZIP of the current figures, original source-data archive
and sealed clinical comparisons, plus the verified MuSiC transfer directory.
The asset manifest records every legacy source hash and producer. Outputs are
editable TeX tables, PDF/SVG figures, `source-data.zip`, `draft.pdf`, page previews
and a sealed result bundle. Compilation can also be repeated directly with the
article's `compile.py`; statistical fitting is never part of compilation.

Run from the repository root with `python scripts/paper_drafts/music_revision/build.py
--assets <zip> --assets-sha256 <sha> --music <transfer-v4> --output <new-directory>`
through `scripts/external_baselines/slurm_snapshot.sh`. Figures and compilation
require Slurm. Lightweight source/table checks and synthetic tests can run locally.
