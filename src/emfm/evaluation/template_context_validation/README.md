# Strict template/context validation

`run_template_context_validation` reconstructs the original Kang labeled view,
training-only panels, references, sixteen pools and RNA-source targets. Frozen
parent source, status, protocol and every payload SHA are validated by the CLI.
The nested parent is a replay check; its results never initialize these fits.

Six settings per pool give 96 new attempts: strict convex free, mean direct,
own-mean sign direct, native GEM, mean ECME and own-mean sign ECME. The new
strict free fit starts uniform and supplies the shared positive-floor seed;
its cost is inside the 96 attempts. Every failed attempt remains in the output.
An unavailable seed or changed parent replay withholds completion. Failed
convergence gates remain completed scientific outcomes, not discarded jobs.

The primary mean ECME must cover all pools, converge in at least fourteen,
improve donor mean MSE in six of eight against strict free and its own sign
ECME, and agree with direct MAP to 1e-6 in every pool. All strict free fits
must have conditional convex-gap certificates. Original stationarity and
objective tolerances are unchanged. Same-cohort selection is exploratory.

The sign control preserves the ordinary mean basis's raw per-gene variances,
Gram matrix and dimension, with the same solver. Normalization within each
reference template can change induced variances; equivalence after that
normalization is not claimed. The old cross-type sign control is retained.

Summaries include all donor effects, type/condition errors, every donor
leave-out aggregate, all-cost timing, and ECME/direct objective and type
differences. These are RNA-source fractions, not calibrated cell counts.
