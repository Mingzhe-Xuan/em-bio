# Optional program-amplitude profile estimator on fixed benchmarks

This independent module uses only the existing RNA counts and reference
templates. It does not use RNA-age measurements, new datasets or labels.
The biological hypothesis is that cell activation can change the common
amplitude of a group of co-regulated genes; relative expression within that
group may retain composition information. This common response across types
is an assumption to test, not a verified property of every pathway or tissue.

`source_partition(reference, groups)` clusters training-only common log-response
vectors across reference donors using deterministic farthest initialization and
Lloyd updates. Gene amplitudes are not rescaled before grouping. These groups
are statistical response groups, not annotated pathways. A size-matched random
partition is a required control. Query donors, bulk counts and truth never
enter group learning. Degenerate/empty groups fail rather than being invented.

For reference-unit weights u, normalized signatures phi and gene groups m,
let mu[g]=sum phi[g,c]*u[c] and B[m,c]=sum_{g in m}phi[g,c]. A common amplitude
a[m] gives Poisson means L*a[m]*mu[g]. Conditioning on group totals, or
profiling a[m], gives

`ell(u)=sum_g y[g]*log(mu[g]) - sum_m N[m]*log(sum_c B[m,c]*u[c])`.

This standard conditional likelihood is optimized by three fixed SLSQP starts,
with the full returned feasibility/objective/score checks. It is not globally
concave in u; no global optimum or new optimizer claim is made. The original
joint gene-count EM and prior shared-context models remain unchanged.

The target must remain the original **observed panel RNA/UMI source share**.
Returning u would change the benchmark. With f[m]=N[m]/N, the profiled amplitude
is a[m]=f[m]/sum B[m,c]*u[c]. A component's response yield is
z[c]=sum_m a[m]*B[m,c], so its post-response RNA share is v[c]=u[c]*z[c]. These
v values sum to one and marginalize over the original type/template axis.
The reconstructed probability a[m(g)]*mu[g] matches each observed group mass.

This is exactly a reparameterization of a shared multiplicative **block**
context model with unrestricted amplitudes and no prior, not a novel generative
family. Any useful contribution must come from a validated way to find stable
biological contrasts and from fixed-benchmark evidence. Direct nuisance
profiling is compared as a statistical estimator; EM is optional.

One group recovers the original count MLE. One group per gene eliminates all
composition information. The local information audit explicitly measures
whether data-null directions alter post-response type shares, allowing
redundant donor templates while rejecting unidentifiable type fractions.
This is local and uses ambient directions at boundaries, not a global or
boundary-identification theorem. Conditioning can discard useful information
without a true group response. Conditional objectives across different
partitions are not comparable as model-selection scores.

API: `ProgramProfile(counts, reference, groups)` accepts the original integer
gene counts and gene/type(/template) positive normalized references.
`fit_program_profile(prepared, starts)` returns original-target fractions,
pre-response weights, profiled amplitudes, all optimizer attempts, costs and
identification checks. No silent clipping of biological inputs, fallback to a
different model or truth-dependent start/partition selection is performed.

Optional `allow_fractional_counts=True` permits the identical conditional
objective as a working likelihood for original fractional RSEM count weights.
The default still requires integer counts. No counts are rounded or rescaled.
