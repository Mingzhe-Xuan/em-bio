# Direct shared-amplitude structure check

This optional diagnostic preserves the frozen main method, panels, groups and
eight donors. It accepts paired gene-by-type integer counts from producer3764
and original disjoint response/validation cell halves audited by4012. All parent
artifacts, donor/type/gene axes, whole-donor exclusions and per-gene half sums
must replay. It does not fit a deconvolution method or select new groups.

`statistics.conditional_fit(control, stimulated, labels)` conditions on each
gene/type's two-condition total T. The shared-amplitude null is
`stim_count | T ~ Binomial(T, logistic(beta[program] + gamma[type]))`.
Type intercepts absorb library depth and type-specific profile normalization;
beta0=0 fixes the arbitrary global scale. This is a necessary simplified paired
response implication, not a universal test of the entire multi-template model.

The exact deviance decomposition separates departure of genes inside a
program/type from program-by-type interaction. A499-replicate conditional
parametric calibration fixes observed T, simulates under the fitted shared
null and refits each draw. Any failed draw leaves that donor's calibration
incomplete; no successful-subset p value. The24 conditional-model tails are
adjusted together only when all eight donors are complete. These rely on
independent binomial count sampling and do not model gene/cell correlation or
overdispersion. Small p means lack of fit under that working model; it is not
a population test, and a large p does not prove equivalence or shared biology.

`response_projection` additionally decomposes type-centered log2 responses into
shared-program, program/type interaction and within-program components. Weights
are fixed training-source RNA weights. `split_reproducibility` reports products
of corresponding residuals in disjoint cell halves; negative products remain
negative. It is descriptive, not a variance estimator or causal proof. All
predeclared pseudocounts0.1/0.5/1 are reported, without choosing the best one.
No source-supported mass in a group is a qualification failure, never repaired.

`study.run` returns full donor results, null samples, source/cell identity
audits, complete failures, all group/type responses and compressed gene-level
diagnostics. `figures.plot` displays every donor, fold-local group numbers,
conditional calibration and half reproducibility; no algorithm leaderboard.
All actual data processing, bootstrap and plots run only through Slurm.
