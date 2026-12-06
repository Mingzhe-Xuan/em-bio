# Cell-replicated common reference variation

This optional model asks whether finite sampled cells create common reference directions that fail to replicate in other cells. It leaves raw target templates and all existing likelihoods unchanged.

`common_effect(integer_GKD, pseudocount=...)` forms the same gene/type/donor-centered log-count common effect as the original reference covariance, separately in each disjoint cell half. `cross_half_bases(A, B, old_basis, sign_seed=...)` estimates `C=(A B.T+B A.T)/(2(D-1))`. A thin QR computes the exact nonzero spectrum without forming a G×G matrix. Its positive part supplies the prior basis, capped at the old rank. Zero positive rank is explicitly ineligible; no artificial directions or alternate model are substituted.

Controls retain the new raw spectrum while using original reference directions or average within-half covariance directions. An own-sign control preserves each raw gene variance exactly. This equivalence is before nonlinear template normalization. A cyclic donor mismatch spectrum is diagnostic only: with three centered donors and identical halves its symmetrized covariance can be a negative scalar multiple of the matched covariance, so forcing an equal-positive-rank target control would be invalid.

Cross-covariance is established statistics. Independence and zero-mean half errors are assumptions; finite-cell selection, log smoothing bias and persistent technical effects are not automatically removed. Positive empirical eigenvalues are not statistical significance certificates. This module alone makes no novelty or accuracy claim.
