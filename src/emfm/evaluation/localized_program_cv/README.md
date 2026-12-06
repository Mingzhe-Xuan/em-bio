# Local response selection on the frozen existing cases

Original Kang/Baron cases are reconstructed through the unchanged original
recipe. Parent manifests/status/source/protocol and payload hashes are frozen.
The prior program-profile run additionally supplies independent control fits
for replay; raw count, old log-context and full-four-group outputs must agree.

The seven prediction methods are raw count MLE, old log-context, fixed full four
groups, primary localized held-out-gene selection, localized in-sample
selection, matched-random localized held-out selection, and its in-sample
control. No new gene panel, target, donor split, label or measurement is used.
Two gene folds are internal predictive checks, not benchmark splits or
independent biological replicates. All genes remain in the final full fit.

Both families use the same source-only jointly balanced folds. Each has the
stable model plus eligible one-versus-rest groups with at least four genes.
All unsupported candidates and their reasons are retained. Fold seeds use
only training genes; the full query MLE is never reused as a fold seed.
Held-out amplitudes are not refitted. Final full fits are independent of model
selection and preserve post-response UMI-source truth. All expected fold/full
fits must be certified; failed fits invalidate selection instead of triggering
an implicit fallback.

For P eligible local candidates across both families, each complete case has
5+3P distinct fit events: two shared fold raw fits, two folds of local fits,
shared full raw, full local fits, fixed full-four and old log-context. Candidate
counts are source-defined, not selected from proportion accuracy. Every method
produces one row per case, including failures. Costs shared by methods are
flagged; distinct event cost and total controller time are reported separately.

The primary must beat raw count, old log-context, fixed full-four, in-sample
local selection and matched-random held-out selection in aggregate MSE and for
six Kang donors/three Baron donors, with the existing convergence thresholds.
Both cohorts remain development data. This standard likelihood/CV estimator is
a biological hypothesis probe, not proof of novelty or FM replacement.

Outputs retain every fit/start, proper fold score (including infinite loss),
candidate catalogue, common gene-fold assignments, full-panel selection,
prediction, target identity, all costs and frozen-gate summary. Real computation
is Slurm-only; synthetic unit fixtures are local.
