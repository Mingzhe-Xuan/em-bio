# Source fraction risk runner

Run `PYTHONPATH=src python scripts/source_fraction_risk/run.py --help` for the six pinned input/status pairs and persistent storage arguments. Actual processing requires the existing CPU Slurm wrapper and exact submitted source. The runner revalidates every parent artifact SHA and independent successful exit/source/protocol before rebuilding unchanged counts and cases. It uses the existing environment and downloads nothing.

Protocol: [source-fraction-risk-v1](../../docs/research/deconvolution-source-fraction-risk-v1.md). Outputs are ignored generated artifacts; adopt through bounded SFTP, verify size/SHA, then rename. Keep logs and connection records local.
