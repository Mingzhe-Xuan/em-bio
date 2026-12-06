# Cell-reliability deconvolution evaluation

Input cases come from the unchanged [source-precision adapter](../source_precision/README.md), including all original source count/reference/panel/target guards. Source cells are split using dataset/source-donor/condition identities; overlapping outer folds reuse cell assignments. No query pure-type profile enters covariance or optimization.

Two seeds and two pseudocounts produce four variants. Each runs cross-half ECME, same-model direct MAP, own-sign, old-direction/new-spectrum, and within-half-direction/new-spectrum controls. Fresh strict free and old full-reference log covariance baselines run once per pool. Source covariances, both cell-half common effects, all split audits, full target traces, seeds, costs and failures are retained.

Each variant must beat all five controls in 6/8 Kang and 3/4 Baron donors, satisfy frozen stationarity/convergence rules, and agree with same-model direct MAP. All variants must pass; no post-hoc seed/smoothing selection. Both cohorts are development data. Unavailable source directions produce explicit missing fits, never a fallback context. Underlying covariance and ECME tools are not claimed as new algorithms.
