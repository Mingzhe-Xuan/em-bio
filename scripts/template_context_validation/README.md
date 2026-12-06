# Strict template/context validation entry

Run `PYTHONPATH=src python scripts/template_context_validation/run.py --help`
for the required raw/baseline/template directories and independent status files.
Actual evaluation requires Slurm and an exact `EMFM_JOB_SOURCE_COMMIT` match.
Use `configs/deconvolution-template-context-validation-v1.json`; output is a
fresh persistent `runs/deconvolution-template-context-validation/<run-id>`.
Every artifact is recorded with size and SHA-256 on successful completion.
No data or results belong in Git. The old nested entry and defaults remain.
