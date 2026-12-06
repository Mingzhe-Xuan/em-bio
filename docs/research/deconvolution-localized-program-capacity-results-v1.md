# Finite candidate capacity: single-response capacity fails on Kang

The post hoc diagnostic separates two obstacles. On Kang, even the best fitted
single-local-response candidate is worse than the existing full-four estimator,
so tuning its expression-loss selector alone cannot solve the problem within
that finite family. On Baron, source-fraction risk and expression-prediction
risk disagree, but random grouping has at least as much available accuracy.
These conclusions use the original data and frozen fits, not a new benchmark.

Slurm **3636**, source `6ed5d6eed5e7d6bb2a2e069f66f319d5f5fc1806`, exited 0.
The [diagnostic protocol](deconvolution-localized-program-capacity-v1.md) reads
only the complete parent 3635 producer. All 20 original cases, 140 parent rows
and 60 explicitly truth-using oracle rows are accounted for. Target/MSE and
control-event replay checks pass, as do all finite-family lower-bound orderings.
No new model was fitted and no primary result changed.

## Diagnostic lower bounds, not inference methods

Each oracle uses the **query truth** to select the fitted candidate with the
smallest source-fraction MSE. This is deliberately unavailable to a deployed
method. A low oracle error neither rescues the failed selector nor proves that
a target-blind selector can reach it.

| Fitted result or finite-family oracle | Kang RMSE | Baron RMSE |
|---|---:|---:|
| Actual localized held-out selector | 0.05478985 | 0.02575438 |
| Best source local candidate, truth-using oracle | 0.05271450 | 0.02488616 |
| Existing full four-group estimator, actual method | 0.03713307 | 0.02497191 |
| Best source local or full-four fit, truth-using oracle | 0.03546613 | 0.02453685 |
| Best random local candidate, truth-using oracle | 0.07295561 | 0.02305210 |

Kang's source local oracle improves seven donors over count MLE, but only three
over old log-context and five over full-four. Its aggregate RMSE remains worse
than both old log-context and full-four, failing the diagnostic capacity check.
The finite single-response family, not only the selector, is insufficient for
the desired robust improvement there. This does not prove that all biological
single-response models are incapable; the statement concerns the exact
source-defined, eligible, fitted family retained from 3635.

Baron's source local oracle improves four donors over count MLE, three over
old log-context and three over full-four, passing the separate capacity check.
The actual selector does not achieve that result. However, the matched-random
local oracle is still better in aggregate. The current statistical grouping
has no established general biological advantage.

Adding the already fitted full-four control to the source local oracle set
passes both diagnostic capacity checks: Kang improves **7/8** versus count MLE,
**6/8** versus old log-context and **6/8** versus full-four; Baron improves
**4/4, 4/4 and 3/4**, respectively. This confirms that the finite union contains
useful alternatives. It is not a new algorithm or a truth-free selection rule.
All actual 3635 inference gates remain failed.

## Consequence for the next method

Do not spend another iteration only tuning the same single-response gene CV.
Kang requires a larger or differently structured response family than those
single-local candidates; full-four already provides an available capacity
control. A candidate selection principle must be assessed for **source-fraction
risk**, not assumed correct merely because it predicts held-out expression.
Baron's random-control result also demands evidence for the chosen response
structure, rather than labelling co-response clusters as biological pathways.

Existing shared immune-response, common-context, type-response and paired-map
hypotheses are retained; their failures rule out presenting a renamed version
as a fresh advance. A next optional estimator can investigate how existing
training reference-cell heterogeneity supports target-fraction risk assessment
or constrained multi-program response. It must first be distinguished from
those existing models and standard model selection, use no query truth for
inference, and be tested on these same benchmark cases. No accuracy or novelty
claim is made for an unimplemented continuation.

## Complete evidence and scope

All **seven files**, **238,464 bytes**, including all candidate errors and
predictive scores, truth-using choices, per-case selection regret, complete
parent/oracle rows, manifest and independent exit/submission records, were
SFTP-adopted with full lengths and SHA-256. The producer manifest digest is
`d852f0a2d91250613a66c5c4ca1499e91d22ae95166f8d735332ece07641218a`;
the independent exit-record digest is
`ccee4ef6f8c182f370273be69a7cac3dcc1295922bde789dae7bb6e3c9c50300`.
All 120 implementation/regression tests pass. The one-second Slurm wrapper is
a diagnostic cost, not a zero-cost oracle estimator or FM speed comparison.
No numerical trace was parsed or rescored locally. The complete research goal
remains unfinished; these results establish neither a new deployable method
nor a conference-ready contribution.
