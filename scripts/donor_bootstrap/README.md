# Biological donor bootstrap pilot

`run.py` is a separate Slurm-only entry for original Kang or Baron, preserving
all original panels, query identities, type order, truth and estimator budgets.
It verifies the original3661/3688/3690 producers/statuses/artifact hashes, then
refits and checks the all-ones original cohort before any bootstrap replicate.
Use `--replay-only` for this first actual-data gate. Pilot chunks use explicit
`--start/--stop` intervals of one shared200-draw cohort design; no per-fold draws
or repeated resampling until the model fits are allowed.

`collect.py` accepts a SHA-pinned complete chunk layout, validates every producer
and requires exactly all200 rows. Every structurally unsupported draw and fit
failure remains. Missing cases or failed repetitions cannot be dropped to
produce quantiles. The output is a feasibility/refitting pilot, not a nominal
population confidence interval. See [module](../../src/emfm/evaluation/donor_bootstrap/README.md).

The [separate frozen plan](../../configs/deconvolution-donor-bootstrap-v1.json)
pins original parents, model/author manifest bytes,200 repeats and the independent
training-donor support rule. A replay-only producer proves neither completion
of the pilot nor nominal interval coverage; pilot chunks must be adopted and
collected separately. Existing fixed-prediction sensitivity results stay intact.
