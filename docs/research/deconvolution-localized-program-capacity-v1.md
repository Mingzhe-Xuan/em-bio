# Post hoc capacity versus selection-risk diagnostic on frozen results

The [localized response selector failed](deconvolution-localized-program-cv-results-v1.md)
despite certified fits and original-control replay. Before changing algorithms
again, distinguish two questions on the exact saved candidates: was an accurate
decomposition available, and did held-out expression loss select it?

This [diagnostic plan](../../configs/deconvolution-localized-program-capacity-v1.json)
uses only complete parent **3635** artifacts, with fixed manifest, independent
exit, source and protocol SHA-256. It changes no data, fit, panel, label budget,
benchmark split, prediction row or primary gate. All numerical parsing/scoring
occurs under Slurm. The biological question remains whether the allowed
localized common gene response can separate altered expression from altered
RNA contribution in the old samples.

For every original case, evaluate three finite fitted sets:

- Stable count model plus all source-eligible local response candidates.
- Stable count model plus all matched-random eligible local candidates.
- The source local family plus the previously fixed full-four estimator.

The minimum true post-response source-fraction MSE within a set is an empirical
**oracle lower bound**, not an inference method. It deliberately uses target
truth for post hoc diagnosis. A finite set with an uncertified eligible fit is
incomplete; a missing candidate is an error, not a reason to form a favorable
partial oracle. Unsupported source candidates remain explicitly recorded.

The diagnostic replays all parent target/MSE definitions and full control
events, then verifies that each complete oracle is no worse than the actual
selection in its family. The enlarged source family must also be no worse than
both the original source oracle and the fixed full-four control. Per-case
outputs pair each candidate's true error with its held-out expression loss and
report the selected model's fraction-MSE regret relative to its finite oracle.

Aggregate and donor comparisons against strict count, old log-context and fixed
full-four use the existing thresholds only as **capacity checks**. They are
labelled separately from development gates. Passing such a check cannot rescue
the failed selector or support an FM-replacement result; an unavailable
truth-using choice cannot be deployed. Both cohorts remain development data.

If even the local oracle is insufficient, improving its selector cannot solve
the tested problem within that finite set. If its oracle is accurate but the
selected model is poor, selection and fraction-risk alignment deserve closer
study. The enlarged oracle can indicate whether the single-response restriction
excluded useful existing fits. These are conditional diagnostic conclusions,
not claims about all possible biological response models.

The independent [diagnostic module](../../src/emfm/evaluation/localized_program_capacity/README.md)
and [entrypoint](../../scripts/localized_program_capacity/README.md) fit no new
models. Tests cover known oracle/regret values, a predictive-score versus
fraction-risk counterexample, unsupported/incomplete candidates, missing or
duplicate fit/score records, target/simplex/control inconsistencies and the
Slurm guard. Every output and independent successful status must be adopted
through bounded SFTP with full SHA-256 before reporting.
