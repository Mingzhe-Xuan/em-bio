# Optional raw-pair working-model estimators

`fit_raw_pairs(G, H, lags, optimizer='gem'|'direct', settings=RawPairSettings(...))`
accepts a nonnegative symmetric `(2,2)` early factorial Gram and two `(2,2)` cross-
time pair tables, plus two increasing positive lags. Float population moments are
accepted for exact checks; real one-hot clone counts produce integer pair sums.
No inverse, eigenvalue clipping, logarithm of an empirical operator, pretrained
representation, hidden true counts or capture oracle is used.

`settings.py` contains all search/model options. `kernel.py` computes the trace-zero
two-state exponential and analytic derivatives. `working.py` implements the same
Poisson composite objective, latent remaining-sister-state allocations, and exact
box-constrained K/D conditional updates. `fit.py` implements generalized EM and
direct L-BFGS-B on that identical objective, bounds and fixed starts.

The data use one common positive normalization; this changes objective scale, not
the target. K is symmetric nonnegative (not forcibly PSD), with explicit positive
joint-fit search bounds. The fixed-K ablation uses the observed Gram exactly,
including permitted zero entries. Upper Gram entries are counted once by default;
ordered off-diagonal weighting is a separate ablation. Initialization smoothing
affects starts only. Conditional updates projected to explicit search bounds are
constrained maximizers; bound hits and final boundary fits are reported.

GEM retains the objective/score and A-optimizer acceptance trace for every iteration.
Every fixed start, exhausted budget, boundary, monotonicity or near-equal-solution
ambiguity remains visible. The best working-objective candidate is selected even
if it failed convergence; a weaker converged start cannot silently replace it.
Only an interior, converged, nonambiguous candidate passes the point-report gate.
The empirical rank gate is conservative and does not prove population nonidentifiability.

This is a **composite working model**, not an independent-pair or true branching
count likelihood. A fit does not establish constant dynamics, state closure,
complete discrete moment realizability, calibrated uncertainty, physical individual
switch rates, global optimality, novelty, or an EM speed advantage. Full state/time
capture bias is absorbed into row exposures and a constant early-type similarity.
No old EM/operator default or source is changed. See the [derivation](../../../../docs/research/lineage-raw-pair-em-hypothesis-v1.md).
