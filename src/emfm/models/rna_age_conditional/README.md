# Optional within-gene tag deconvolution

This is a first-principles hypothesis and tiny mathematical verification, not
a validated biological result or an established novel algorithm. It leaves all
older models and defaults intact. It does not infer true RNA ages or turnover
rates. Both `phi[g,k]` (normalized type expression) and `q[g,k]` (positive-call
probability) are fixed reference inputs, not learned from the target.

Biological/measurement motivation: gene recovery can vary between reference
and target assays. If a target-specific factor `a[g]` affects positive and
negative molecules of the same gene equally, it cancels in their conditional
ratio. This assumption is more plausible for conversion calls in a common
library than for chemically separated libraries; it still requires validation.
It does not remove type-specific recovery, changes in incorporation efficiency,
isoform-dependent age bias or changes in the reference tag probabilities.

For RNA shares theta before this capture distortion, let
`U[g]=sum theta[k]*phi[g,k]*q[g,k]` and
`V[g]=sum theta[k]*phi[g,k]*(1-q[g,k])`.
Poisson positive/negative counts have means `L*a[g]*U[g]` and `L*a[g]*V[g]`.
Profiling the unrestricted positive nuisance gives `a_hat[g]=N[g]/(L*(U+V))`.
Up to parameter-independent constants the resulting likelihood is

`ell = sum_g n[g]*log(U[g]) + (N[g]-n[g])*log(V[g]) - N[g]*log(U[g]+V[g])`.

This is just the binomial likelihood conditional on each gene's total. Such
conditioning and Poisson profiling are standard statistical tools. No
originality follows merely from this equivalence or from using EM.

Latent read-type responsibilities assign expected total reads `A[k]` to each
type. With `beta[k]=log(theta[k]/theta[K])` and beta[K]=0, the M-step maximizes

`Q(beta) = sum_k A[k]*beta[k] - sum_g N[g]*logsumexp_k(log(phi[g,k])+beta[k])`.

Q is concave in beta. Its negative Hessian is a weighted sum of categorical
covariance matrices. The implementation uses a checked BFGS M-step, monitors Q
and observed-likelihood monotonicity, and requires an observed simplex score
gap. This is a stationarity certificate for the conditional objective, not a
global optimum guarantee. The separate `conditional=False` control is ordinary
joint gene/tag mixture EM, with the same fixed reference and no extra channels.

Conditional Fisher information is computed in the K-1 beta coordinates from
`dr[g]/dbeta[k]=rho[g,k]*(q[g,k]-r[g])`, where
`rho[g,k]=theta[k]*phi[g,k]/sum theta*phi`. If all types have identical q for
each gene, the conditional objective contains no composition information,
regardless of how different their expression profiles are. Local full rank is
necessary evidence, not proof of correct calibration or global identifiability.
Conditioning discards total-expression information; without capture bias it can
lose precision compared with the joint likelihood. Neither model dominates.

API: `fit_age_mixture(new,total,phi,q, conditional=True, initial=None, ...)`
returns weights, full likelihood/Q traces, convergence/reason, local information
and costs. Inputs must be integer nested raw counts, positive normalized phi
and strictly interior q. Any smoothing/calibration must be explicit upstream;
the implementation does not clip inputs or silently turn inferred counts into
observations. Shares refer to the pre-capture reference RNA panel, not the
post-distortion observed RNA shares or cell-number fractions.

Future biological tests must separate training/query animals, check that q
transfers, and test age-dependent recovery as a failure control. A synthetic
gene-bias construction establishes algebra only. Broader novelty must be
assessed against methylation/allelic conditional deconvolution and existing
RNA labelling models before any conference-level claim.
