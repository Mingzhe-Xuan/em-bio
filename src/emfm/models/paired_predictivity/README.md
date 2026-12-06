# Paired-source predictivity capacity

This is an optional **oracle diagnostic**, not a deployed deconvolution method. It checks whether paired source donors support state-changing background prediction before implementing another joint EM.

`source_pair(counts, pseudocount, gamma=.5)` accepts integer 2×G×K×D **training-only** tensors. Per state it estimates mean CLR type profiles M and donor-centered common effects F, then an explicit numerical-rank pseudoinverse. The conditional Gaussian mean for an input common vector v is `gamma*F_out*pinv(F_in)*v`. No validation expression is accepted. Zero source rank is ineligible; no invented axes or fallback map is allowed.

`predict_profiles(source, input_state, input_counts)` uses labelled query type counts **only in the input state/half** to estimate v. It returns positive normalized output-state profiles for no coupling, stable copy, stable half-copy, paired half-prediction, and mismatched source-donor prediction. Validation-state counts never enter fitting. This oracle input is unavailable in a normal bulk task, so a positive result cannot establish bulk fraction accuracy.

Cyclic permutation changes donor correspondence in F_out while preserving both source marginal covariances exactly. Gamma is frozen at 0.5; two smoothing settings test sensitivity rather than permit post-hoc selection. Pseudoinverses, linear conditional prediction and Gaussian covariance coupling are existing statistics, not new algorithms. Known repeated-measure/EM predecessors must be compared before a narrower contribution is claimed.
