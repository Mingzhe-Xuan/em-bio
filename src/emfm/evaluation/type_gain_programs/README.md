# Frozen-source gain mechanism test

`evaluate_source_unit` accepts original source gene counts/context names,
frozen full-source gene labels, original disjoint source halves and the exact
old count-program source-validation record. It never refits a gene partition.
For each A/B direction, only its already qualified training partition is used;
an old nonconverged partition remains a failure for every new comparison.

`program_counts` aggregates all original genes into those fixed labels.
`fit_source` compares pooled program masses, common gains, learned type gains,
a refitted type-gain permutation control, and saturated source probabilities.
Each comparison uses one training partition and one explicit source prior.
The largest training-RNA program is the reference: this background choice is a
model assumption, not evidence of a biologically unresponsive pathway.

Validation counts only score frozen probabilities. No new query fit, query
truth, calibration label or target profile enters this mechanism test.
`summarize_units` preserves all unavailable units, failed directions and paired
denominators, with both RNA- and type-weighted scores. Partially qualified
comparisons remain explicit diagnostics, never full-method success. Overlapping
outer training sources are not new independent patients. Real data run in Slurm.
