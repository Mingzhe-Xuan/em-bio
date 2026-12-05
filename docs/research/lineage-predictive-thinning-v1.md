# Optional hypothesis: forecast recorded clone output under known observation loss

Status: a mathematical task definition and opt-in data audit. No learned
estimator, real-data prediction score, foundation-model advantage, or algorithmic
novelty is established by this note. All earlier physical-family models and
failed optimization results remain unchanged.

## Biological question and measurable outcome

An early, destructive single-cell measurement records only part of a barcoded
population. Can the available early observations predict how many cells of that
barcode will be recorded at a later time, including zero? Extra loss of early
observations should affect uncertainty. This is a count-distribution prediction
problem, rather than a cell-type classification task.

The proposed first task uses the released LARRY in-vitro barcode membership and
metadata from [Weinreb et al.](https://doi.org/10.1126/science.aaw3381), with
[author data documentation](https://github.com/AllonKleinLab/paper-data/blob/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation/README.md).
It predicts recorded day-6 barcode counts from recorded day-4 counts. A recorded
zero can reflect biological extinction, unobserved progeny, or both. These are
not distinguished, and physical growth or death rates are not the target.

Library-name partitions (`LSK_`, `LK_`, and unprefixed `d...`) and the two `Well`
sets define six observational tasks. The available documentation does not prove
that these six tasks are six independent cultures. A barcode can occur in more
than one task, so a single global barcode split is mandatory.

## A prediction identity without physical capture calibration

Let \(X_0\) be the released early count and \(Y\) the recorded late count for a
barcode within a fixed released population. Independently retain each early
observation with a known probability \(s\), producing

\[
X_s\mid X_0=t,Y \sim \operatorname{Binomial}(t,s).
\]

For an observation with positive probability,

\[
P_s(Y=y\mid X_s=x)=
\frac{\sum_{t\ge x}P_0(X_0=t,Y=y){t\choose x}s^x(1-s)^{t-x}}
{\sum_{t\ge x}P_0(X_0=t){t\choose x}s^x(1-s)^{t-x}}.
\]

This follows by marginalizing the known observation channel, then conditioning.
It does not invert the original unknown physical capture process. It does not
require knowing the true pre-harvest clone size, biological offspring law, or
physical capture probability.

If the target requires \(x\ge a\), only \(t\ge a\) contributes. Replacing the
source joint law by \(P_0(X_0,Y\mid X_0\ge a)\) multiplies numerator and
denominator by the same factor, which cancels. Thus the released zero/singleton
catalog is unnecessary for this conditional identity at \(a=2\). The claim is
about an *additional randomized mask within the fixed released population*;
release selection can still prevent generalization to the full biological
population. It is not a claim that missing original clones can be recovered.

This identity is standard marginalization of a known channel. Its derivation
alone is not a novel statistical algorithm. A publishable contribution would
need a justified estimator, a substantive unresolved biological use, and fair
comparisons that actually demonstrate a benefit.

## Predeclared audit and comparison constraints

The independent [protocol](../../configs/lineage-predictive-audit-v1.json) fixes
six tasks, keep probabilities 1, .75, .5, .25, five saved nested cell masks, and
one global 60/20/20 barcode split. Every task and mask is reported. Eligibility
depends only on the available early count being at least two; late zeros stay.
As retention decreases, different barcodes pass this filter. Coverage and late
zero frequency must be reported alongside any score; risks on changing cohorts
do not establish a monotone information-loss theorem. Repeated masks do not
increase the biological replication count.

A future model must fit source training barcodes only, use validation barcodes
for any model-size or smoothing choice, and evaluate held-out barcodes without
fitting to their late outcomes. RNA features must use exactly the same retained
early cells. Relevant controls include direct optimization of the same
likelihood, flexible count regressions, mask-augmented predictive models, and
RNA/FM features with a matched output head and training information. Any
out-of-support prediction is a failure unless a full-support model was declared
before scoring; arbitrary probability floors must not hide it.

For the initial audit there is no model fitting, no RNA download, and no FM
comparison. Unassigned library rows, task sample sizes, global-fold consistency,
and surviving test coverage determine whether this task is worth fitting.
