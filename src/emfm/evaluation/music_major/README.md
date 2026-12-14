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

MuSiC's one-column matrix simplification is handled using an identical axis alias
that is discarded after its independent per-query fit. This is a dimension-only
compatibility workaround, not biological replication; it is not used to provide
cohort support to MuSiC2. The raw legacy `author_stopped` sentinel for MuSiC means
successful native return. The collector reports its outer stopping score as
unavailable and retains the inner iteration diagnostics separately.

Optional deterministic basis caching preserves the native calculations; it is
tested against direct native calls. Additional marker/zero-count checks are
required before extending this optimization to a new native code path.
It caches reference statistics only. Independent source matrices never share
a cache. Full cold/warm accounting retains query-dependent fitting work.

`analysis.py` averages seed-specific losses before the existing paired-unit
sensitivity analysis. Predictions are not averaged into a more accurate ensemble.
All original fold identities must be retained at every seed.

Inference requests retain the original uint32 seed and its explicit modulo
mapping to R's integer seed range. Mapping precedes integer conversion, avoiding
overflow before `set.seed`; configured primary seeds are unchanged. Earlier
standalone timing failures caused by overflow remain diagnostic records. Primary
matched timing replays the original configured seed, as specified before those
diagnostics ran.
