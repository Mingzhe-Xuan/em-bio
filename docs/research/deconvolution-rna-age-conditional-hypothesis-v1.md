# Can an internal RNA tag ratio protect deconvolution against gene recovery bias?

This optional hypothesis was derived from the measurement problem, while the
[actual RNA-age source audit](deconvolution-rna-age-data-probe-v1.md) was being
prepared. It is implemented independently in the
[conditional model module](../../src/emfm/models/rna_age_conditional/README.md).
It is not yet a validated biological method or a novelty claim.

## Measurement motivation and explicit assumptions

Reference-based RNA deconvolution can confuse sample-dependent gene recovery
with cell composition. Differences in library preparation and assayed cellular
compartments are documented sources of deconvolution error; see the
[review of cell-size and assay biases](https://doi.org/10.1186/s13059-023-03123-4).
The candidate internal control is the positive-call fraction **within the same
gene** in a common RNA library, rather than its absolute recovered abundance.

Assume a query-specific recovery factor a[g] affects both positive and negative
molecules equally, across all types. Fixed reference expression phi[g,k] and
positive-call probabilities q[g,k] define U[g]=sum theta*phi*q and
V[g]=sum theta*phi*(1-q). Positive and negative counts have Poisson means
L*a[g]*U[g] and L*a[g]*V[g]. Profiling a[g] gives
`a_hat[g]=N[g]/(L*(U[g]+V[g]))`; the resulting likelihood is binomial conditional
on the gene total, with success probability U/(U+V). The arbitrary a[g] cancels.

Theta means reference-panel RNA-source shares before the **additional target
gene distortion**, not cell counts or automatically unbiased whole-tissue RNA
shares. Source calibration still matters. Genes with zero observed total
contribute no information. The current numerical API requires explicitly
smoothed positive reference signatures and interior tag probabilities; no input
is silently clipped.

This does not remove age-dependent recovery, cell-type-specific loss, uptake or
conversion differences, transcript isoform changes, or a biological change in
q between source and target. Different extraction efficiencies of chemically
separated labelled/unlabelled fractions invalidate the common-factor argument;
such normalization issues are already discussed in
[metabolic labelling experiment design](https://doi.org/10.1371/journal.pcbi.1007252).
Corrected posterior new-RNA counts must not be treated as observed binomial
integers, and an observed positive call is not automatically a truly new RNA.

## EM and identifiability

The E-step assigns each positive/negative read probabilistically to its source
type. Let A[k] be the expected total assigned to type k. With
beta[k]=log(theta[k]/theta[K]) and beta[K]=0, the M-step maximizes

`Q = sum_k A[k]*beta[k] - sum_g N[g]*logsumexp_k(log(phi[g,k])+beta[k])`.

This function is concave in beta; its negative Hessian is a weighted sum of
categorical covariance matrices. A checked BFGS step monitors Q, observed
likelihood and the observed simplex stationarity gap. Concavity of this
M-step does not establish global concavity or a global optimum for the observed
conditional objective. Direct likelihood optimization is a necessary comparator.

For rho[g,k]=theta[k]*phi[g,k]/sum theta*phi and r[g]=sum rho*q,
`dr[g]/dbeta[k]=rho[g,k]*(q[g,k]-r[g])`. The K-1 dimensional Fisher matrix must
have full rank for local identification with known references. If all types
have the same q within each gene, conditional composition information is zero,
even when their total expression signatures differ. Without technical bias,
conditioning discards information carried by total gene abundance and can lose
precision. Ordinary joint gene/tag EM is retained as an explicit control with
exactly the same channels and fixed reference.

## What has actually been verified

Six tiny mathematical unit tests check Poisson-profile equivalence, Q gradient
and Hessian, concavity, monotone Q/observed likelihood, observed-score finite
differences, direct-SLSQP agreement from three starts, an information-loss
example, rank-zero nonidentifiability and strict raw-input guards. Together with
the data-auditor and previous deconvolution tests, 94 tests pass. These are
synthetic fixtures, not new biological measurements.

A four-gene, two-type fixture uses

```text
phi = [[.6,.1], [.1,.5], [.2,.1], [.1,.3]]
q   = [[.1,.7], [.6,.2], [.3,.8], [.8,.4]]
theta = [.3,.7], a = [8,.2,.5,3], L = 1,000,000
n = round(L*a*U), old = round(L*a*V), N = n+old
```

| Estimator, both with known phi and q | First type RNA share |
|---|---:|
| Constructed pre-target-distortion truth | 0.30000000 |
| Conditional tag EM | 0.30000025 |
| Ordinary joint gene/tag EM | 0.81090425 |

Both fit stationarity criteria. With a=1, both recover the constructed truth.
The biased example verifies the cancellation algebra under a deliberately
chosen assumption. It provides no evidence that actual biological datasets have
this bias, that q transfers, or that this method beats existing methods or FMs.
The two objectives have different normalizers; their raw likelihood values
must not be compared as a model-selection score.

## Prior work and the next scientific gate

Conditioning, Poisson nuisance profiling, mixture responsibilities, softmax
offsets and concave M-steps are standard tools. DNA methylation methods already
deconvolve binary states conditional on coverage: the published
[CelFiE model](https://doi.org/10.1038/s41467-021-22901-x) uses methylated and
unmethylated reads and latent read types. Its published model assigns shared
type proportions across loci; here the conditional type weights contain
gene-expression offsets phi and a parameter-dependent denominator. That
mathematical distinction is not evidence of novelty. The existing
[methylCC model](https://doi.org/10.1186/s13059-019-1827-8) also uses biological
states and EM to address platform-dependent deconvolution. Neither broad
platform robustness nor binomial EM can be presented as our original idea.

RNA-age inference itself has established mixture methods such as
[GRAND-SLAM](https://doi.org/10.1093/bioinformatics/bty256). A targeted literature
search found no decisive novelty confirmation for the exact candidate; absence
of a search result does not establish originality. This remains an optional
diagnostic model until the closest literature and actual data are assessed.

Required real-data sequence: verify raw nested channels and author annotations;
split by biological source; estimate phi/q from source cells only; compare
joint/conditional/direct-likelihood methods on the same observed channels;
test unchanged q versus changed q, shared versus age-dependent recovery, source
reference uncertainty and depth. Controlled perturbations of actual counts
test a mechanism only. An observed cross-library improvement and independent
biological validation would be needed for a practical contribution. No method
or assumption replaces earlier implementations or failed results.
