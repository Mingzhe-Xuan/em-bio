# Optional real recorded-count prediction study

This experiment implements the previously
[proposed observed-count mixture](lineage-observed-mixture-hypothesis-v1.md)
as a statistical baseline. It does not modify the older physical-family model,
its defaults, its failed fits, or the earlier known-mask audit. The model is not
claimed as a novel mixture or as an identified biological mechanism.

The question is whether a joint law of recorded early abundance and later
output can forecast the latter under additional, known loss of early
observations. Outcomes include future zeros and unbounded positive counts. The
statistical observation-channel calculation avoids unknown physical capture
rates; it does not recover unobserved biological clone sizes or rates.

The [fixed protocol](../../configs/lineage-observed-study-v1.json) uses all six
audited task domains and their unchanged global barcode folds. K=1/2/4 source
mixtures are fitted by EM and identical-likelihood direct maximization, with the
same three initial vectors per K, the same parameter domains, and the same
projected-score threshold. Both valid and failed fits remain in the denominator.
Three shape blocks have declared interior probability bounds. Weight ratios
are unrestricted for both optimizers. EM monotonicity and budget exhaustion are
recorded; convergence is not a global-optimality guarantee.

Each optimizer selects K using validation barcodes only, minimizing the equally
weighted average of four retention-level mean count NLLs. Each thinned level
averages five fixed technical masks; retention one counts once. The main
ignore-retention ablation reuses the same selected source fit/K, so its only
change is the observation-channel calculation. All K results remain available
for comparisons on common converged fits and same K. Test outcomes never choose
K, starts, shape families, or smoothing.

Strong controls are nine-parameter NB and twelve-parameter hurdle-geometric
regressions with nonlinear log-count/log-retention features. They see the same
training clones, all fixed training masks, retention metadata, and late labels.
Their augmented objectives weight retention levels, masks, then eligible clones
equally, without treating copies as independent biological replicates. The
mixture's joint and regressions' conditional training likelihoods differ and
must not be directly ranked. Held-out NLL, zero Brier score, and predicted-mean
absolute error use exactly matched eligible barcode rows.

There are 48 fits, 132 initialization attempts, and 2688 validation/test
prediction groups before validation selection. Point predictions, coverage,
every candidate/failure, fit/preparation/prediction time, and completion hashes
are saved. Every real operation runs in Slurm; local tests use mathematical
fixtures only. Instructions and input/output contracts are in the
[study module](../../scripts/lineage_observed_study/README.md).

Early-count eligibility changes cohorts as retention changes. Results must be
reported by level, with coverage; the validation averaging rule does not imply
monotone risk across changing cohorts. Five masks are technical repeats. The
six domains are not verified independent physical cultures and can share
barcodes, so future uncertainty estimation must preserve global barcode
dependence. Since inventory statistics were inspected while designing this
exploratory study, a strong final claim also requires external confirmation.

The hypothesis fails here if proper transport does not help its shared-fit
ablation or cannot compete with strong augmented count controls. An EM optimizer
claim additionally requires evidence against identical-likelihood direct
optimization; a structured model's benefit alone is insufficient. A positive
result would justify a later RNA/FM comparison using exactly retained early
cells, with count/retention covariates and matched heads/tuning. This version has
no RNA or FM input, and neither a top-conference contribution nor the full
research objective is established by passing implementation tests.
