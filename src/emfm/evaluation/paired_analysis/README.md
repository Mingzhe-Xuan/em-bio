# Paired errors on original evaluation units

`stats.py` calculates original fold/composition macro weights, delta MSE and
delta RMSE, weighted within-unit errors and delete-unit influence without refits.
Fixed-prediction cluster reweighting is explicitly a sensitivity analysis:
shared source/program/calibration fits are not resampled and no nominal
population CI, equivalence or new biological replication is claimed.

Kang keeps both conditions under the same donor; Baron retains all four donors.
CellBench describes platform/held-amount/composition units, GSE its recipes.
Evaluation libraries sharing identities are merged across units before any
reweighting. This does not establish independent technical preparation or remove
dependence from overlapping reference/calibration roles.

`io.py` pairs exact original fold/sample/component/target axes against the
complete external input bundle. Biological main outputs additionally replay
gene-position hashes, donor/condition and type labels. Native predictions retain
the original calibration. Missing/failed folds stay in the expected denominator;
no partial-success macro result is substituted. This module does not fit a
deconvolution model or select a method/hyperparameter using evaluation truth.

Real prediction loading, statistics and figures require the Slurm entry point.
Raw arrays remain ignored artifacts. The underlying successful source/status/
protocol and full artifact manifests must be checked before any array reads.
The input producer and its downstream method producers can have distinct
protocol revisions; each hash must come from that producer's own manifest.
Full-procedure donor bootstrap/refitting is a separate outstanding analysis.
