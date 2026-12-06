# Independent single-condition Slurm entry

`run.py --help` lists the audited Baron input, prior strict discovery run,
independent producer status files, persistent storage root and exact source.
Actual data processing requires Slurm. Every source/protocol/payload SHA is
checked before fitting; no model parameter is tuned on this cohort. Results
go to a fresh `runs/deconvolution-baron-context-validation/<run-id>` with a
full artifact manifest. Keep inputs, logs and outputs outside Git.
