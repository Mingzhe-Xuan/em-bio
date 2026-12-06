# Paired perturbation deconvolution: a narrower candidate, not an established contribution

This is a design audit while the [cell-reliability experiment](deconvolution-cell-reliability-v1.md) runs. No paired algorithm has been implemented or tested here. The candidate comes from the biological design: aliquots from the same donor are observed before/after stimulation. Composition may change, but some person-specific expression deviations may remain correlated. Treating the two bulks independently discards that information; forcing identical expression across states would also be inappropriate.

The intended question is whether **partially shared, state-dependent expression nuisance**, while leaving each sample's composition free, improves deconvolution of paired changes. This is distinct from assuming equal compositions, equal RNA yields, identical expression before/after stimulation, or a globally stable cross-condition gene bias. Earlier failed stable-bias diagnostics remain relevant negative evidence.

## Existing work rules out the broad novelty claim

[MIND](https://github.com/randel/MIND/blob/master/MIND.md) already uses repeated tissue measurements for subject/type-specific expression with pre-estimated fractions. [bMIND's documented interface](https://randel.github.io/MIND/reference/bMIND.html) supports subject IDs and can obtain initial fractions using NNLS/Bisque. Repeated measurements and subject effects are therefore established ingredients.

[imply](https://pmc.ncbi.nlm.nih.gov/articles/PMC11057104/) already estimates personalized references from repeated measurements and then re-estimates proportions. Its documented formulation shares a subject's reference across measurements. It also discusses EM-based ISLET as a predecessor and identifies within-person expression variation as a limitation/future direction. Thus “personalized repeated-measure deconvolution using EM” is already occupied; replacing an optimizer or adding a generic random effect does not establish novelty.

These sources were inspected to challenge a problem-derived candidate, not to adopt an existing algorithm as our contribution. The narrower idea below remains adjacent to this literature and requires full equation/source comparison, actual author baselines, and evidence beyond a favorable Kang result. No claim that nobody has done it is justified.

## A controlled mathematical hypothesis

Let F0 and F1 be source-donor-centered common gene effects for control and stimulated states, on the same training-only gene panel. Training donor columns correspond across states. With D training donors, define

`C0=F0 F0.T/(D-1)`, `C1=F1 F1.T/(D-1)`, `C01=F0 F1.T/(D-1)`.

For 0≤gamma≤1, use the joint nuisance covariance

`C(gamma) = [[C0, gamma*C01], [gamma*C01.T, C1]]`.

It is positive semidefinite because it equals gamma times the covariance of vertically stacked `[F0;F1]`, plus `(1-gamma)*diag(C0,C1)`. Both per-state marginal covariances remain **exactly unchanged**. For gamma<1, its support equals the direct sum of the two marginal supports: coupling changes the prior relationship, not each state's available expression directions. State-specific template weights and type fractions remain independent parameters; the model does not force their agreement. Gamma=1 is a separate rank-restricting hypothesis and cannot silently replace the primary partial-correlation version.

Permuting only F1's donor columns preserves C1 and changes C01. This provides a biologically specific source-pairing control with identical marginal variances and the same target samples. Gamma=0 must reproduce the existing independent per-state model numerically before any benefit can be attributed to pairing. Correctly paired and mismatched variants must use identical per-state likelihoods, target inputs and optimization budgets. No query type labels or query reference profiles enter fitting.

An EM/ECME derivation would keep separate latent read origins and conditional mixture updates for each state, with a joint concave Gaussian-prior nuisance Q-step. Direct MAP, score/monotonicity checks, all costs and failures would still be required. This is a proposed model construction, not a new general EM principle or a proven accuracy result.

## Data and decision limits

Kang already supplies eight paired donors with control/6-hour IFN-beta aliquots. The whole query donor must be excluded in both states when constructing F0/F1 and templates. These are paired donor aliquots, not tracked identical cells. The existing selected-panel UMI source shares give separate per-state truth; their difference is an **RNA-source-share change**, not a cell-number change. Short treatment alone does not justify equal cell counts or constant RNA yield.

Baron has one condition and cannot be converted into artificial paired data. Both datasets are development sources. A paired method would need another genuinely paired, unobserved validation cohort and, for cell-number claims, independent suitable truth/calibration. Do not claim success from smaller paired-change error while hiding worse individual-sample error: both would be reported, along with wrong-pairing and no-coupling controls.

The broad repeated-measure/EM idea is rejected as novel. Whether partially correlated, state-changing nuisance adds anything technically and biologically useful is **unresolved**. The next [paired-source predictivity diagnostic](deconvolution-paired-predictivity-v1.md) checks its premise without implementing a new joint EM.

## Fixed author-source follow-up

The author's [ISLET repository at cc47bfd](https://github.com/haoharryfeng/ISLET/tree/cc47bfdcde72f16db168a9be2ceae19babce16c3) was statically inspected: ten R files were retrieved with Git blob SHA-1 and local SHA-256 agreement; none was executed. This GitHub snapshot is not asserted identical to the latest Bioconductor release.

[`dataprep_slope.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/dataprep_slope.R) already constructs cell-fraction×age and group interactions in the fixed-effect design. Its random-effect design uses subject/type fraction columns. [`islet.solve.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/islet.solve.R) explicitly rejects slope input; [`islet.test.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/islet.test.R) includes slope tests. Thus “handles time variation” is not a defensible novelty distinction, and the capability of estimation versus testing must be stated precisely.

[`islet.est.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/islet.est.R) implements Gaussian subject/type latent effects with EM. [`imply.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/imply.R) and [`utils.R`](https://github.com/haoharryfeng/ISLET/blob/cc47bfdcde72f16db168a9be2ceae19babce16c3/R/utils.R) estimate subject references through mixed effects, then use them in NNLS fraction re-estimation. No broad random-effect, personalized-reference, temporal-deconvolution or EM originality claim follows from our proposed covariance. Further release/equation comparisons and an actual author baseline would still be required before a contribution claim.

The restricted [paired-source prediction experiment](deconvolution-paired-predictivity-results-v1.md) is now complete and failed its primary gates. A joint paired EM has not been implemented on this premise.
