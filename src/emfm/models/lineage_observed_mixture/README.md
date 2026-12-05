# Optional observed-count mixture and regression controls

This module forecasts recorded later clone counts from recorded early counts.
It changes no older physical-family model or default. Its assumptions and EM
derivation are in the [hypothesis note](../../../../docs/research/lineage-observed-mixture-hypothesis-v1.md).
The latent classes describe statistical heterogeneity, not identified cell
types, potency labels, or physical growth/death rates.

`model.py` defines `ObservedModelSettings`, `PreparedObserved(X,Y)`,
`observed_score(prepared,theta)`, and `predictive(theta,X,Y,s,mode=...)`.
Within each class the source early count is shifted geometric above a declared
early-only threshold, and later count is zero/hurdle-geometric on 0..infinity.
The parameter vector contains K-1 unrestricted log weight ratios followed by
K early-shape, K zero, and K late-tail probabilities. The three probability
blocks share a declared closed interior interval; probabilities are not floored
after prediction. The joint source likelihood is normalized in its enrolled
population. Prediction marginalizes the known additional binomial observation
mask analytically, including its change in class enrollment. The ignore-retention
mode uses the exact same fitted parameters with s set to one.

`fit.py` provides `initial_parameters` and `fit_mixture`. Standard EM has closed
M-steps with box-constrained scalar shape updates. The same-likelihood direct
L-BFGS-B control uses exactly the same shape domain, unrestricted weight ratios,
and initial vectors. Both require the same projected-score threshold. EM also
requires a small likelihood change. All starts, EM traces, budgets, candidates,
and non-convergence are retained. Failed candidates are not valid fit outputs.
An empty component terminates its start. A component with numerically zero
positive-outcome responsibility either retains and flags its prior tail
parameter (flat complete-data objective) or terminates, as configured.

`regression.py` provides `fit_regression` and `predictive_regression` for
nine-parameter negative-binomial and twelve-parameter hurdle-geometric controls.
Mean/head features are 1, log X, (log X)^2, log s, log X log s, (log s)^2;
NB dispersion additionally varies with log X and log s. Weighted augmented
training gives both controls the same saved mask observations and retention
metadata. Their training objectives and the mixture's joint objective differ;
compare held-out predictive distributions, not raw training likelihood values.

All fitting returns source parameters and full convergence records. Prediction
returns log probability of the supplied observed outcome, zero probability,
and predicted mean. The mixture also returns class posterior weights determined
by X/s, independent of the supplied Y. Inputs are aligned observed integer
counts; early eligibility never depends on later Y. Invalid count domains are
rejected rather than clipped. No biological or simulated latent truth is an
input. No RNA, foundation model, or novel-algorithm claim is contained here.
