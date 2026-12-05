# Raw physical-pool input audit

This separate module audits the versioned author Plate7/Plate8 CSV inputs and
metadata RDS from the herpesvirus study. Plate8 nominally received two cells per
well, Plate7 one. Four empty controls and possible sorting/library failures mean
the sorting design is not proof of the actual occupancy of every well.

`audit.R INPUT_DIR OUTPUT_DIR` uses base R only. It checks all 96 well columns,
raw integer counts, gene alignment, metadata fields and matching axes. It writes
per-well totals and plate/schema reports; it does not filter, normalize, fit
states or infer unknown cell fractions. Metadata cell counts remain design
annotations. Unknown latent-state labels must not be treated as independent truth.

`run_audit.py` is Slurm-only, validates the submitted source commit, uses the
existing privately owned persistent root, checks the pinned asset sizes and
records full hashes of inputs and all outputs. Raw inputs must already exist in
a separate task directory. No author code is executed, and no new R packages
are required. Source/protocol:
[`physical-cell-pool-source-v1.json`](../../configs/physical-cell-pool-source-v1.json).

```text
python scripts/physical_cell_pool/run_audit.py --help
```

Tiny local fixture tests use the already present base R. Actual matrices and
bulk checks must run through Slurm. All raw scientific arrays remain on the
server; small complete audit artifacts may be adopted through verified SFTP.
