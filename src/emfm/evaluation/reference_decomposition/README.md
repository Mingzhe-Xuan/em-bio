# Development test of one shared context per sample

`inputs.prepare_cases` rebuilds the original twenty pools and training-only
reference axes without changing targets. `run_reference_decomposition` compares
eight optional settings in every pool: raw free/raw ECME, residual free/ECME/
direct/own-sign ECME, mismatched free/ECME. All three family seeds start cold;
their cost is counted in the 160 new attempts. The raw parent free likelihood
and type marginals must replay. All failed/unconverged attempts remain.

The primary residual ECME must beat each of raw free, raw ECME, residual fixed,
own-sign ECME and mismatched ECME in at least six of eight Kang donors and
three of four Baron donors. Require complete predictions, the original
fourteen/sixteen and four/four convergence gates, every strict baseline
certificate, and every residual ECME/direct MAP difference at most 1e-6.
Do not switch primary methods or relax thresholds after results. Every donor,
type, leave-out aggregate and optimizer cost is retained in producer outputs.

Both cohorts are now development data. Failure of the first independent
validation is not erased by later improvements; a genuinely new held-out
cohort and neighboring-method comparisons would still be required.
