# MuSiC / MuSiC2 baseline execution

`native.R` sources the exact author `analysis.R`, `construct.R`, `utils.R` and
`music2.R`. It calls `music_prop` or `music2_prop` with the original defaults.
No TOAST or simulation function is used; the optional packages for those
functions are not required to source and run these inference kernels.

The evaluation uses real single-cell reference rows and original donor IDs.
Unmodified native cell fractions, removed genes, convergence reports and warnings
are preserved, alongside the separately labeled source-yield RNA conversion.
The same-column singleton workaround applies only to MuSiC's matrix interface,
never to MuSiC2's cohort/resampling data. See the [module](../../src/emfm/evaluation/music2_baseline/README.md).

`install.py` compiles the fixed nnls1.6 tarball into a separate task R library
under Slurm. `run.py --kind toy` checks both native kernels before real data;
`--kind main --dataset kang|baron` evaluates MuSiC on all original biological
folds. `--kind state` evaluates the unchanged 25-query measured-state set for
one whole-donor exclusion and one of three fixed seeds.

The `native-cohort` setting uses the original five zero-strength controls and
twenty positive-strength queries as two groups. Positive strengths form a
heterogeneous treated group, rather than one homogeneous response magnitude.
The `reference-auxiliary` setting also adds seven measured training-donor pools
per condition, excluding the query donor. Only auxiliary pool library totals
are normalized to the original query median; original query counts stay exact.
This setting uses additional training stimulated-expression information and is
reported separately. Technical references are not relabeled as biological
single-cell donors. Clinical HbA1c-derived groups are not used to claim a
phenotype-blind HbA1c association.

`collect.py` validates the exact submitted roster and successful producer
receipts/artifact seals, retains every donor/seed/mode, replays the original
state metric definitions, and reports native convergence separately from finite
budget outputs. A missing donor invalidates that setting's aggregate; incomplete
seed sets never acquire a mean or standard deviation from successful subsets.

`--compressed-reference` optionally uses compressed sparse column storage for
the same measured reference matrix. The author inference functions, defaults,
counts and random seeds stay fixed. A Slurm diagnostic checks exact count and
native basis-array equality plus full MuSiC prediction agreement before this
representation is used. The original triplet path remains available.

`--dense-reference` is another explicit representation option for these small
selected-gene reference matrices. It is mutually exclusive with compressed
storage and must pass the same exact-count/native-basis/prediction checks.
Representation is an implementation choice, never selected by test error.

`full_storage_check.R` additionally compares complete native MuSiC2 returns
against the original triplet run at the same RNG seed. All six prepared input
files must have identical SHA-256 hashes, output IDs and convergence/iteration/DE
fields must match, and the full native return plus cell fractions must agree
within 1e-12. Run this check under Slurm before replacing any pending run with
an alternative storage representation; preserve all original evidence.

`collect.py --recover-native-export` optionally repairs the early wrapper's
post-fit `writeLines(NULL)` export error. `recover_native_export.R` reads the
already saved native RDS and verifies it against the complete written matrix,
IDs and source yields; it never calls an estimator. The Python recovery module
also checks the original producer seals, exact 25 original count vectors and
whole-donor exclusion. Original failures and native convergence remain visible;
new files use a separate collection directory. Missing native DE/timing/warning
fields are reported as unavailable, rather than inferred from empty exports.

`collect.py --only-mode reference-auxiliary` can summarize that complete
prespecified setting before the diagnostic setting finishes. The submitted
roster must contain every donor and seed in the selected mode; each seed still
requires all 200 queries. Omitting this option retains the original two-mode
analysis. This changes analysis scheduling, not data or inference.
