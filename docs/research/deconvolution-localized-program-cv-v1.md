# Frozen same-benchmark hypothesis: stable background and a localized coherent response

The [previous 120-fit probe](deconvolution-program-profile-results-v1.md) did not
pass its frozen donor/control gates. The next hypothesis is that giving every
source expression group an unrestricted query response is inappropriate:
stable background genes may coexist with only one coherent response. Previous
source grouping also contains singleton groups, which cannot supply independent
within-program gene replication. These facts motivate a constrained candidate
catalogue and a predictive coherence check, not a switch of datasets.

The [new plan](../../configs/deconvolution-localized-program-cv-v1.json) keeps
the exact existing 20 Kang/Baron cases, reference templates, gene panels, query
pools, donor exclusions, observed UMI-source target and evaluation metrics.
The CellBench/GSE220605 main comparison remains unchanged. No RNA-age data,
new assay channel, annotation, external cohort or label budget is introduced.

## Biological hypothesis and eligible estimators

The source-only four-group construction from the previous probe is frozen.
The stable candidate is ordinary count MLE. For each group with at least four
genes and at least four genes outside it, a local candidate allows one common
amplitude for the group relative to the pooled stable background. Every
unsupported candidate remains in the catalogue with its reason. The grouping
is statistical co-response, not verified pathway annotation. Shared response
across cell types and transfer of within-group patterns are hypotheses.

The candidate likelihood and post-response RNA-share conversion are those of
the independent [program-profile model](../../src/emfm/models/program_profile/README.md).
This uses standard conditional likelihood, nuisance profiling and constrained
optimization. It is not a new likelihood family or a claim that generic CV is
novel. The biological question is whether requiring localized, cross-gene
coherence makes source-fraction estimation more reliable on these same data.

## Common held-out genes and correct transfer

Each gene participates in validation exactly once in two internal gene folds.
The same folds are used for the source and size-matched random grouping. A
source-only bipartite-incidence linear program balances floor/ceiling half gene
counts simultaneously in both partitions; its integral result and all balances
are checked. Thus an eligible four-gene group contributes two training and two
validation genes in either family. Singletons remain in the original panel but
cannot independently define an eligible local response. Query counts and true
proportions do not enter this split. Gene folds are not independent animals.

For each fold, a fresh raw-count fit on training genes supplies one seed, with
uniform and case-seeded Dirichlet seeds as the other two. No full-query fitted
weight initializes a fold fit. The fitting API accepts training counts only;
held-out counts are supplied to a separate scorer.

If s[c]=sum_train phi[g,c], the training reference columns are phi_train/s[c].
Therefore the fitted pre-response weights must be transferred by
`u_global[c] proportional to u_train[c]/s[c]`. Fitted response amplitudes then
transfer up to one common scale, which cancels in held-out probabilities.
Held-out gene probabilities are proportional to
`a[group(g)]*sum_c phi[g,c]*u_global[c]`, normalized over the common held-out
genes. Amplitudes are not refitted on validation genes. Using training-panel
weights directly would give an incorrect prediction when column masses differ.

Selection minimizes complete, count-weighted, held-out multinomial negative
log likelihood across both folds. All eligible training fits must be certified;
a numerical fit failure invalidates the family. A valid fitted model assigning
zero probability to an observed held-out gene receives infinite proper loss,
recorded without clipping. A fixed 1e-8-per-count numerical tie favors the
earlier catalogue entry, with the stable model first. No proportion truth is
used for selection, tie resolution or initialization.

All eligible candidates are independently refitted on the full original panel.
Reported fractions remain the original post-response panel UMI shares after
the response-yield transformation. In-sample likelihood selection on these
same candidates is a control. All full/fold fits and unsupported candidates are
retained, including failures; shared computations have explicit cost records.

## Same-task controls and fixed acceptance

There are seven method rows per case, **140 rows** in total:

1. Original strict count MLE.
2. Original log-context ECME.
3. Prior fixed full-four response estimator.
4. Source localized held-out-gene selection, **primary**.
5. Source localized in-sample selection.
6. Matched-random localized held-out-gene selection.
7. Matched-random localized in-sample selection, secondary.

The primary must beat methods 1, 2, 3, 5 and 6 in aggregate MSE and for at least
six of eight Kang donors and three of four Baron donors, with the existing
converged-pool requirements and certified controls. Secondary methods cannot
rescue a failed primary. The two cohorts already informed development and are
not relabelled independent. Good held-out RNA likelihood does not guarantee
accurate source proportions; that is an empirical question for these gates.

Original free likelihood/fraction values are replayed, and three full-panel
controls per case are checked against complete prior 3634 artifacts. With P
eligible local candidates across both families, each complete case has 5+3P
distinct fit events; source-only eligibility determines P. All event costs,
three-start trials, scores, failures and final rows are kept. Total controller
time is the union cost; shared per-method timings must not be added together.

## Implementation and evidence requirements

The [model](../../src/emfm/models/localized_program_cv/README.md),
[evaluation](../../src/emfm/evaluation/localized_program_cv/README.md),
[entrypoint](../../scripts/localized_program_cv/README.md) and tests are separate
optional additions. All old code/defaults, protocols and failed results remain.
Tests cover support eligibility, joint integral split, source/control balance,
subpanel mass/gauge transfer, training-only interfaces, constructed known local
response, infinite proper loss, invalid-fit handling, complete fixture event
denominators and original control replay. Actual numerical work requires Slurm
and all producer/status artifacts must be fully SFTP-adopted with SHA-256.

A positive result would still need a clear distinction from existing
context/robust deconvolution, confirmation on the fixed main FM benchmark and
an adequate biological mechanism before a conference-level claim. A negative
result changes the hypothesis on the same data, not the benchmark.
