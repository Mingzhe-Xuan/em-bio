# MuSiC-family major baselines

`contracts.py` declares the physical reference unit, source-only computational
probes, exact query/type axes and full-grid summaries. `native.py` invokes pinned
author functions through the separate R adapter. No original module is replaced.

Biological references retain real cells and donor groups. Purified RNA libraries
are normalized to equal RNA exposure and retain one measured library per native
reference group; their variance represents technical source variation, never
biological donor variation. Native coefficients are mapped using the full-panel
source RNA yields. Source-type filtering is an error by default; explicit zero
extension is a separately flagged sensitivity option.

MuSiC2-T uses `music2_prop_t_statistics` at the original defaults. The known
upstream matrix `exprs()` dispatch error is handled by a declared identity
accessor for matrices, delegating genuine ExpressionSets to Biobase. Author
files and update rules stay unchanged. The legacy function remains selectable.

The reference-control adapter constructs fixed Dirichlet mixtures from the
reference design alone. These are computational probes, not new independent
observations. When actual query cohorts are too small to support resampling,
source-derived case probes regularize the single-query working problem; no
query is duplicated as a biological replicate. Native known-condition cohorts
remain available without this adaptation. Age, HbA1c, flow measurements and
evaluation composition never enter inference.

Optional deterministic basis caching preserves the native calculations; it is
tested against direct native calls. Additional marker/zero-count checks are
required before extending this optimization to a new native code path.
It caches reference statistics only. Independent source matrices never share
a cache. Full cold/warm accounting retains query-dependent fitting work.

`analysis.py` averages seed-specific losses before the existing paired-unit
sensitivity analysis. Predictions are not averaged into a more accurate ensemble.
All original fold identities must be retained at every seed.
