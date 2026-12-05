# Optional estimator hypothesis: latent observed-count classes with exact thinning

Status: proposed baseline, not implemented or scored in this version. This is
derived from the measurable prediction task rather than an assumed physical
growth process. Finite mixtures, geometric count laws, and EM are standard
ingredients; this construction alone is not an originality claim.

## Why consider this model

The [real audit](lineage-predictive-audit-results-v1.md) shows early count
heterogeneity, future zeros, and positive count tails. A finite physical initial
size support and known physical capture are not justified by these released
observations. Instead, estimate a joint distribution of the **observed** early
and late counts, then propagate an explicitly known additional observation mask.
This can test whether accounting for observation loss helps prediction before
introducing RNA or expensive representations.

Clones can differ in recorded abundance and later output, making an unobserved
class a compact statistical description of heterogeneity. The classes are not
certified cell states, potency types, growth rates, or causal mechanisms.
Conditional independence within a class is a modeling assumption to test.

## Source likelihood and exact transport

Fit only training barcodes with observed source early count \(X_0\ge2\).
Let \(Z\in\{1,\ldots,K\}\), with source-cohort weights \(w_z\). A deliberately
small, full-support candidate is

\[
f_z(t)=(1-b_z)b_z^{t-2},\quad t=2,3,\ldots,
\qquad
h_z(y)=\begin{cases}
a_z,& y=0,\\
(1-a_z)(1-r_z)r_z^{y-1},&y\ge1.
\end{cases}
\]

Here \(b_z,a_z,r_z\) are observed-count shape/zero probabilities. For the
initial candidate, all three are constrained to a predeclared interior interval
to ensure full support. These are parameter constraints, not a probability
floor applied to predictions. The source log likelihood is

\[
\ell=\sum_i\log\sum_z w_z f_z(x_i)h_z(y_i).
\]

After independently retaining each early observation with probability \(s\),
the component mass for a target \(x\ge2\) is exactly

\[
g_s(x;b)=\sum_{t\ge x}f(t){t\choose x}s^x(1-s)^{t-x}
=\frac{(1-b)b^{x-2}s^x}{[1-b(1-s)]^{x+1}}.
\]

It sums over \(x\ge2\) to \(s^2/[1-b(1-s)]^2\), not one. This is the
component's probability of passing the *new* target filter. Retention changes
component frequencies. Normalizing every component separately while retaining
the source weights would discard this selection effect. The conditional
forecast is instead

\[
p_s(y\mid x)=\sum_z\widetilde w_z(x,s)h_z(y),\qquad
\widetilde w_z(x,s)=\frac{w_z g_s(x;b_z)}{\sum_j w_j g_s(x;b_j)}.
\]

The final conditioning on \(x\) cancels the cohort-level enrollment
normalizer. No original physical capture probability or unseen biological
population size is identified. The formula holds for additional independent
thinning inside the fixed released population under the proposed joint model.

## EM derivation and required controls

At the source, compute responsibilities
\(R_{iz}\propto w_zf_z(x_i)h_z(y_i)\). Define
\(N_z=\sum_iR_{iz}\), \(A_z=\sum_iR_{iz}\mathbf1_{\{y_i=0\}}\),
\(E_z=\sum_iR_{iz}(x_i-2)\),
\(L_z=\sum_iR_{iz}\mathbf1_{\{y_i>0\}}(y_i-1)\).
For occupied components the unconstrained M-step is

\[
w_z=N_z/n,\quad b_z=\frac{E_z}{N_z+E_z},\quad
a_z=A_z/N_z,\quad r_z=\frac{L_z}{N_z-A_z+L_z}.
\]

The three scalar shape updates project to their declared parameter interval.
Weights use their proper simplex update; numerical collapse must be recorded,
not repaired by silently flooring predictive probabilities. A component with no
positive late observations has an unidentified positive-tail parameter; a
declared rule or explicit failure is required. Source likelihood monotonicity,
stationarity, all starts, and budget failures must be retained.

Before real fitting, independently configure:

- Component counts and initialization seeds, selected using validation barcodes
  only. They are not biological state labels.
- Proper transport versus a shared-fit ablation that treats the retained count
  as the unthinned count. The same fitted source parameters must be used.
- EM versus direct maximization of the exact same source likelihood, with
  matching parameter domain, starts, convergence checks, and time accounting.
- Flexible count regressions with access to mask-augmented training examples
  and retention metadata. An unaugmented source-only regression is insufficient
  as the sole baseline for a method given the observation channel.
- Later RNA/FM features computed from exactly the retained early cells, with
  matched labels, folds, output distributions, and tuning budget.

All these are optional new study settings, not replacements for older defaults.
If exact transport does not improve over its shared-fit ablation or strong
augmented regressions, reject the observation-model advantage for this setting.
If direct optimization is preferable, retain that result rather than claiming
an EM contribution. Even a positive result would still need external
confirmation and a deeper methodological contribution before a top-conference
story is warranted.
