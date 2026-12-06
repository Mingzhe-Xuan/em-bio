# Independent unpaired validation

`run_baron_context_validation` holds out each of four author human donors.
The six common types and twenty-cell support rule come from the prior source
audit. All source cells remain on disk; the benchmark is conditional on these
types and selected genes. Author labels are not external physical-bulk truth.

There is one real baseline condition. Training aggregates have donor, gene
and type axes; no conditions are duplicated. Identity genes use the same
training-only Jensen-Shannon criterion, 500 identity genes, minimum total 100
and pseudocount 0.5 as the discovery protocol's identity component. The paired
response component is inapplicable. No target expression selects this panel.

Twelve settings cover fixed mean/free-template families, ordinary covariance
with direct/ECME, the own-mean sign ECME control, native template GEM and the
previous cross-type covariance ablation. Forty-eight attempts include both
strict cold-start family seeds in each donor. All failures and costs remain.
Primary template ECME is frozen before scores: all four predictions/converged,
both strict baselines certified, at least three donor MSE improvements against
strict free and own-sign ECME, and each same-MAP direct difference at most
1e-6. Four donors provide limited evidence even if the gate passes. The
existing summary key `exploratory_gates` contains the independent gate records;
each uses `passes_independent_gate`, without a same-cohort selection claim.
