# Fixed-benchmark probe: separate group activation from RNA source proportions

Scope follows the user's instruction: **change the method, keep the existing
benchmark**. No RNA-age/Dyna-vivo dataset, new tag channel, inferred annotation,
replacement panel or changed truth is used. RNA-age exploration is frozen.
The existing CellBench/GSE220605 main comparisons remain fixed; this initial
method screen reuses the already established Kang/Baron diagnostic cases.

## Biological hypothesis and statistical estimator

A cell-state response may raise or lower a co-regulated gene group's overall
RNA output without making its within-group expression pattern match a different
cell type. Ordinary count likelihood can mistake a changed group amplitude for
a changed cell contribution. The candidate profiles an unrestricted common
amplitude for each source-learned group and uses conditional within-group
structure to estimate reference-unit weights. This common response across
types is a testable assumption. Type-specific responses, changed within-group
patterns and noisy source grouping can all defeat it.

For a fixed original gene/type/template reference phi, u denotes reference-unit
weights. Write mu[g]=sum_c phi[g,c]u[c] and B[m,c]=sum_{g in m}phi[g,c]. With
shared group amplitudes a[m], observed counts have means proportional to
a[m(g)]mu[g]. Profiling the amplitudes gives conditional negative log likelihood

`L(u) = -sum_g f[g] log(mu[g]) + sum_m f[m] log(sum_c B[m,c]u[c])`.

Generic conditioning and nuisance profiling are established statistics. This
is a reparameterization of an unrestricted shared multiplicative block-context
model; it is **not a new likelihood family or a new EM algorithm**. The purpose
of this probe is to test whether a biological grouping/invariance hypothesis
addresses a measured failure on the old task. It cannot establish novelty by
itself. Direct constrained likelihood optimization is used so the generative
assumption is evaluated separately from the choice of EM solver.

## Preserve the actual benchmark target

u is not the target RNA proportion after group activation. Reporting it would
silently change the task. The profiled amplitude is a[m]=f[m]/(B[m,:]u); each
component's RNA yield is z[c]=sum_m a[m]B[m,c]. The reported original-target RNA
shares are v[c]=u[c]z[c], marginalized over the original template axis. The
reconstructed distribution matches the observed group totals exactly. No cell
number interpretation is introduced. This conversion is checked against a tiny
constructed example with different pre- and post-response proportions.

One group recovers the original count MLE. One group per gene leaves no
composition information. A local information audit checks whether conditional
null directions alter the reported post-response type fractions; redundant
donor-template coordinates alone do not force rejection. This is a local,
ambient check, including infeasible directions at a boundary, not a global
identification theorem. Conditioning loses useful information if its common
amplitude assumption is unnecessary.

## Frozen same-data comparisons

The [plan](../../configs/deconvolution-program-profile-v1.json) preserves all
20 existing observed pools: Kang's eight held-out donors in both states and
Baron's four held-out donors. It retains their exact panel, normalized original
references, selected-panel UMI truth, biological unit and reference/query
separation. The unchanged original reconstruction recipe validates these
against the fixed parent artifacts. Parent likelihoods and fractions are
replayed before fitting. Both cohorts are already development data.

Source groups cluster the training donors' common log-expression response
vectors after within-type donor centering and per-donor gene centering. A
deterministic farthest-point initialization and Lloyd updates use no target
counts, labels, truth or query donor. These statistical response clusters are
not named biological pathways. The primary has four groups; two/eight groups
are secondary ablations. An exact group-size-matched random gene permutation
controls the grouping hypothesis.

All six methods run on every case: original strict count MLE, original
log-context ECME, primary four groups, matched random four groups, two groups,
eight groups. Every profiled method uses three identical predeclared start
rules: uniform, newly paid strict-count fit, and case-seeded Dirichlet weights.
Best conditional objective selects a start within a method, never a partition
or model after seeing truth. All starts, errors, identification/convergence
failures and costs are retained. There are 120 method/case attempts and up to
240 profiled optimizer starts; a failed source partition remains a failed row.

The primary must beat strict count MLE, old log-context and matched random in
aggregate MSE and for at least six of eight Kang donors and three of four Baron
donors. Original minimum converged-pool requirements remain. All controls must
be certified; secondary group counts cannot rescue the primary. Raw conditional
losses across different partitions are not model-selection scores.

## Implementation and acceptance

The [model](../../src/emfm/models/program_profile/README.md),
[evaluation](../../src/emfm/evaluation/program_profile/README.md) and
[Slurm entrypoint](../../scripts/program_profile/README.md) are independent
optional modules. Older code/defaults and every negative result remain intact.
Tiny tests check likelihood/profile equivalence, target conversion, score
derivatives, exact one-group MLE, singleton nonidentifiability, redundant source
templates, reference-only groups, matched random sizes, guards, full original
fixture denominators/replays and explicit source-failure retention. Real fits
require Slurm and complete producer/status/SFTP verification.

A failed probe triggers a new biological/statistical hypothesis **on these
same data**, not another benchmark switch. A positive probe would still require
source-group reproducibility, a clear distinction from known robust/context
deconvolution and confirmation on the fixed CellBench/GSE220605 main comparison
before any FM or conference-level conclusion.
