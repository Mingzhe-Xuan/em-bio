# Cell-reliability Slurm runner

`PYTHONPATH=src python scripts/cell_reliability/run.py --help` lists all frozen raw/parent inputs. Actual data require Slurm, exact submitted source, successful independent parent statuses and full artifact hashes, and owned persistent storage. All numerical source preparation, fitting and scoring run in the CPU job.

The [protocol](../../configs/deconvolution-cell-reliability-v1.json) freezes 440 target fits and 80 source covariance preparations. No new packages or GPU are needed. Adopt all outputs with SFTP and full SHA checks only after the independent Slurm terminal record succeeds.
