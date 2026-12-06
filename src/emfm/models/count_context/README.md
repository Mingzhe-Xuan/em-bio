# Count-supported common reference context

Nonexpressed or low-count source genes provide little evidence for a fold
change. Equal averaging of type log profiles ignores this precision difference.
`fit_count_context` instead fits smoothed observed source counts to
`M[g,k,d]=A[g,k] B[g,d] C[k,d]`. Matching the observed type/donor UMI totals
makes this equivalent to a conditional multinomial model with common gene
effects `log B`. Type/donor exposures do not estimate cell numbers.

The inner tool is existing pairwise Poisson iterative proportional fitting,
not an original algorithm. Each margin projection decreases Poisson divergence;
stop only when all three relative margin errors and objective change meet the
frozen tolerances. Return warnings/failures, full loss history, factor
reconstruction checks, conditional scores and all costs. Stationarity is not
claimed as a finite global objective-error or unique-factor certificate.

Center `log B` over donors and genes. `count_context_bases` builds its empirical
covariance basis with rank no larger than the old log basis. The own-sign
control exactly preserves raw gene variances. A second control uses old log
directions with the new covariance spectrum to distinguish direction from
prior scale. Covariance statements apply before template normalization.

Raw type-template references, target data, RNA-fraction interpretation, Gaussian
prior and existing EM/ECME/direct solvers remain unchanged. This is a source
estimation hypothesis, not a new optimizer or a validated biological mechanism.
Both source pseudocount settings and all controls must be retained.
