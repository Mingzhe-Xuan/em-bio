# Program-amplitude profile estimator

Run [run.py](run.py) under the existing Slurm CPU wrapper with the
[frozen plan](../../configs/deconvolution-program-profile-v1.json).
Supply original raw/baseline/Kang/Baron/pancreas input directories and independent
status records, an owned persistent storage root, fresh run ID and exact source.
The entrypoint validates all frozen parent source/protocol/manifest/status and
artifact digests before rebuilding cases through the unchanged original recipe.

Actual data preparation and fitting are Slurm-only. No new data, package or GPU
is required. The output category is `deconvolution-program-profile`. Complete
producer artifacts and independent exit status must be adopted by SFTP before
results are reported. See [evaluation](../../src/emfm/evaluation/program_profile/README.md)
and [model](../../src/emfm/models/program_profile/README.md) for the target
fraction transformation, information limitations and complete comparisons.
