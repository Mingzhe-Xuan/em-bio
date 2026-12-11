# GPGA downstream biological applications

This additive module evaluates real bulk cohorts with independent biological
phenotypes. It preserves the original estimators and four accuracy benchmarks.

`audit.py` verifies the existing clinical blood cache and original phenotype
identity, exports public MuSiC ExpressionSet resources under Slurm, and records
axes, count units, missingness and reference coverage. It does not fit models or
select settings using phenotypes. `export_eset.R` reads original S4 attributes
without changing or reconstructing the downloaded assay.

Inputs: the immutable original blood cache/metadata and downloaded islet bulk
and independently collected healthy-reference RDS files. Output: a new task-run
directory with source checksums, exported count matrices/metadata and audit JSON.
Generated data stay outside Git. All actual processing and fits require Slurm.

Run from an immutable repository snapshot with `PYTHONPATH=src`:

```bash
python scripts/downstream_applications/audit.py --plan configs/downstream-applications-v1.json --storage-root /data/users/xmz/em-bio --run-id discovery-v1 --rscript /home/xmz/projects/em-bio/.venv-emixed-r/bin/Rscript
```

The [prospective protocol](../../docs/research/downstream-applications-v1.md)
defines biological questions, independent validation and multi-size analysis.
