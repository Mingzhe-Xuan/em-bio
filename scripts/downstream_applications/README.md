# GPGA downstream biological applications

`figures.py --presentation applications` adds the optional application-focused
main figure: the prespecified islet RNA--HbA1c scatter, measured versus held-out
immune-aging associations, and independent flow concordance. It verifies the
frozen endpoint and islet-prediction producers against the publication summary
`docs/paper/english/applications-evidence.json`. `application_layout.py` owns
this layout. Both Nature and ICML vectors are produced; the complete original
comparison/negative-sensitivity figures are copied unchanged as supplement
assets. The original `--presentation comparisons` remains the default.
This changes presentation only; it refits no estimator or supervised readout.

`blend.py --fit-directory <frozen-fit> --parent-manifest-sha256 <exact-SHA> --source-cache <pinned-author-cache>
--archive-cache <cache> --rscript <native-Rscript> --storage-root <root> --run-id <id>`
adds both native BLEND default/mixSQP and EMMAP outputs without refitting or
changing any existing prediction. Its reference matrices are exactly GPGA's
positive per-template profiles, omitting numerical padding aliases. The native
default filter sees the same unlabeled query batch; no flow or clinical label
is passed to either author solver. Native filtering and original-panel RNA
readout remain explicit. Run the existing `analyze.py` and `robustness.py` on
the extended outputs for unchanged downstream roles and readout budgets.
An optional `--methods blend-default-full-rna` (or the EMMAP setting) runs a
solver in its own Slurm job. Omitting the flag retains both original settings.
Independent scheduling changes neither the inputs nor the native solver; it
lets the official default comparison finish while the slower EMMAP core runs.

This additive module evaluates real bulk cohorts with independent biological
phenotypes. It preserves the original estimators and four accuracy benchmarks.

`audit.py` verifies the existing clinical blood cache and original phenotype
identity, exports public MuSiC ExpressionSet resources under Slurm, and records
axes, count units, missingness and reference coverage. It does not fit models or
select settings using phenotypes. `export_eset.R` reads original S4 attributes
without changing or reconstructing the downloaded assay.

`run.py --case blood|pancreas --reference-scope core|full --audit-directory <verified-discovery-run>` takes
the same storage/run/Rscript arguments and fits all three panels with fixed
GPGA settings. It saves full sample predictions, qualification flags, source
programs and query optimizer/identification diagnostics. Native EMixed's RNA
core is called through the existing checksum-verified wrapper; its scope is
explicitly the RNA core on the same panel, not the multimodal paper pipeline.
Blood requires `full` (all six types). Pancreas uses `core` (the prespecified six
major pancreatic types) as primary and `full` (all 14 original labels) as a
reference-complexity sensitivity analysis; these are separate retained runs.

`analyze.py --fit-directory <completed-run> --storage-root <root> --run-id <id>`
verifies every fit artifact, then evaluates independent phenotypes. It keeps
the complete prespecified nested sample sizes, failed/ineligible settings,
raw and adjusted islet associations, and subject-held-out blood-flow calibration.
Only the 1000-gene, complete eligible cohort is primary. It reports estimates
and paired uncertainty without automatically declaring an application successful.

`robustness.py --blood-fit <completed-blood-fit> --pancreas-fits <core-fit> <full-fit>`
uses the same storage/run arguments. For the prespecified primary panel it
resamples original subjects, keeps all copies of a subject in its original fold,
and refits every supervised flow readout within each of 2000 bootstrap draws.
It also compares islet correlations using paired, common-subject resamples.
This supplements intervals conditional on the original fitted readouts; a
smaller association p value alone does not establish superiority.

`figures.py --storage-root <root> --run-id <id>` verifies the four adopted
endpoint/uncertainty producers and renders the islet and blood applications
as separate compact PDF/SVG figures in both Nature and ICML styles. Negative
full-reference results, small-sample degradation and intervals crossing zero
remain visible. It reuses the existing manuscript typography settings and
does not change the original paper figures.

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
