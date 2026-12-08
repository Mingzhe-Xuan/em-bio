# Original-unit paired error analysis

Submit `run.py --layout LAYOUT.json --layout-sha256 SHA --storage-root ROOT
--run-id UNIQUE --expected-source COMMIT [--plots]` through the immutable Slurm
snapshot launcher. The frozen plan pins original count-program biology/native
producers, original four-dataset input bundle and complete EMixed/two DWLS runs.
LAYOUT maps those named parents to owned run directories and durable job statuses;
it contains paths only, not replacement scientific settings.

Every producer's source/job/protocol/status and complete artifact SHA is checked
before prediction arrays are read. The score replay uses the existing1e-7
tolerance. Expected16/4/8/6folds and exact sample/type/target identities must match;
all failures remain explicit. Calibration is already included in predictions
and is not refit or retuned by this analysis.

Outputs: paired sample/unit TSV, delta MSE and delta RMSE JSON, identity audit,
complete failure summary, sensitivity assumptions/seeds and optional PNG/SVG
paired-unit figures. Use an environment with existing NumPy; `--plots` also needs
Matplotlib. This entry point computes frozen-prediction sensitivity only.
Full global donor-cluster resampling with source/program/calibration refitting
remains a separate experiment, not an alternative label for these quantiles.

The optional `--plan configs/deconvolution-paired-analysis-rnasieve-v1.json`
adds the complete original RNA-Sieve producer (job3732) to these same comparisons.
It preserves all twelve original comparisons, seeds, repeat counts and weights;
the complete design is then sixteen comparisons. Add its named parent to LAYOUT.
The original default plan is unchanged. `--plots` exports the paired descriptive
unit errors; it does not turn fixed-prediction quantiles into confidence intervals.

`--plan configs/deconvolution-paired-analysis-statistical-complete-v1.json`
also includes the existing MEAD uniform-weight point core and both original
EPIC settings, retaining the earlier sixteen comparisons exactly. Its full
matrix is28 dataset/comparator records, including incomplete EPIC datasets;
missing qualification keeps the entire paired effect null. MEAD's uniform
point core is not relabelled as its full native weighted pipeline. No seed,
weight, reference, calibration or inference budget changes in this extension.

For the previously declared BayesPrism full-RNA3810 and BLEND EMMAP3964 producers,
submit the separate `deferred.py --request REQUEST.json --request-sha256 SHA
--storage-root ROOT --run-id UNIQUE --expected-source COMMIT [--plots]` after
both original full jobs finish. The request must be an immutable owned file in
`ROOT/cache/paired-analysis-v1`, mapping the original three main producers,
`input-bundle`, `bayesprism-full-rna` and `blend-emmap-full-rna` to `directory`
and `status` paths. The public `deconvolution-paired-deferred-strong-v1.json`
pins the original jobs/sources/run names and unchanged base paired plan. Every
original artifact and all34 fold identities are verified before statistics;
runtime hashes and original four-dataset scores are frozen in `settings.json`.
The result has eight comparisons with complete original denominators, including
any null failed datasets. Old results are preserved. These 2000 fixed-prediction
reweightings remain sensitivity quantiles, with no population CI or new refit.
