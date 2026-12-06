# Source precision runner

Run `PYTHONPATH=src python scripts/source_precision/run.py --help` for exact inputs. Actual data use requires Slurm and an exact source commit. The runner validates frozen raw input, all successful parent status/source/protocol/full-payload hashes, and the owned persistent storage marker before fitting. It writes a fresh run directory and hashes every output before `completed.json`.

Use [the frozen protocol](../../configs/deconvolution-source-precision-v1.json). All fits, scoring and large numerical parsing belong in the Slurm CPU job, including parent validation. No new environment packages or GPU are required. The independent Slurm wrapper terminal record must succeed before results are adopted over SFTP with full SHA verification.
