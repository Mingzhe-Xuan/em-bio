# Paired-source predictivity Slurm runner

`PYTHONPATH=src python scripts/paired_predictivity/run.py --help` lists the raw/parent input and exact source arguments. The runner requires Slurm and the submitted source, validates all frozen parent protocols/statuses/full payload hashes and owned persistent storage, then writes a fresh complete manifest.

The [protocol](../../configs/deconvolution-paired-predictivity-v1.json) freezes 16 source audits, 32 query splits, 128 oracle prediction attempts and 3,840 scalar scores. All actual preparation, projections and scoring run in the CPU Slurm job. No new package or GPU is needed. Results are adopted through SFTP/full SHA only after independent Slurm success.
