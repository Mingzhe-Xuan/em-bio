# Real clone-count forecasts: observation modeling helps its ablation, overall baseline advantage unproven

Correctly accounting for additional early-observation loss improves the
shared-fit ignore-retention ablation in this pilot. It does **not** establish
overall superiority to strong mask-augmented count regressions, an EM optimizer
advantage, a foundation-model replacement, or a novel algorithm.

## Completed evidence and denominators

Run 3507 used source `ed9d8af23d4b2bff98cdd8d2eb12a84c02246bf4` and the fixed
[prediction protocol](../../configs/lineage-observed-study-v1.json). It completed
48 fit calls, 132 initialization attempts, 2688 validation/test prediction
groups, and 576 selected-method test groups in 48.556 seconds. All 72 artifacts
were adopted with full SHA-256 verification, including failed fits, compressed
EM traces, point predictions, validation selections, and receipts. Generated
datasets and predictions remain outside ordinary Git.

Run 3508 used source `3e7897297f0bb5acc0df603c09a7ca03476c0dfa` and the separate
[uncertainty protocol](../../configs/lineage-count-uncertainty-v1.json). Its eight
artifacts were fully adopted. The calculation used 544 unique held-out global
barcode columns, 5000 shared multinomial draws, seven comparisons, and 672
paired mask groups; runtime was 3.398 seconds. It did not refit predictors.

The [study plan](lineage-observed-study-v1.md) fixes six task domains, K=1/2/4,
three shared source-training initial vectors, validation-only K selection, and
proper/ignore-retention predictions from the same selected source fit. Both
regression controls see the same training clones' saved masks, retention
metadata, and late labels. Eligibility depends only on retained early count
being at least two; future zeros remain outcomes. Every task and retention is
reported. The latent classes are statistical, not identified biological states.

## Optimization results

| Method | Valid fit calls / planned | Converged starts / planned | Median fit seconds, all calls | Total fit seconds |
|---|---:|---:|---:|---:|
| Observed-count EM | 14/18 | 39/54 | 0.61837 | 38.89248 |
| Same-likelihood direct | 18/18 | 53/54 | 0.09028 | 4.30058 |
| Augmented NB, 9 parameters | 6/6 | 12/12 | 0.02945 | 0.17843 |
| Augmented hurdle geometric, 12 parameters | 6/6 | 12/12 | 0.05592 | 0.34756 |

Four EM calls exhausted their fixed budget. Among starts, 15 EM starts exhausted
their budget and one direct start failed the score threshold. No threshold was
relaxed. All 29,929 recorded EM steps passed the 1e-9 monotonicity check, which
did not ensure convergence. On the 14 same-K pairs with valid EM and direct
fits, EM took a median 3.83 times as long. Neither algorithm certifies a global
optimum.

| Domain | Validation-selected K, EM | Validation-selected K, direct |
|---|---:|---:|
| LSK-prefix, well set 1 | 2 | 2 |
| LSK-prefix, well set 2 | 1 | 2 |
| LK-prefix, well set 1 | 4 | 4 |
| LK-prefix, well set 2 | 4 | 4 |
| Unprefixed-d, well set 1 | 2 | 4 |
| Unprefixed-d, well set 2 | 4 | 4 |

EM's K=1 choice for LSK well set 2 occurs after its higher-K candidates fail
convergence; it must not be interpreted as evidence of one biological state.
Different selected K can affect the end-to-end EM/direct comparison. All K
results remain available separately.

## Held-out count NLL

Lower is better. Each entry below averages the five fixed mask risks within a
retention level, then weights the six domains equally. Retention one is counted
once. Eligibility changes with retention; these rows do not establish monotone
risk for a fixed cohort.

| Retention | EM proper | EM ignore | Direct proper | Direct ignore | Augmented NB | Augmented hurdle |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 2.815774 | 2.815774 | 2.812021 | 2.812021 | 2.813436 | 2.835571 |
| .75 | 2.893793 | 2.896947 | 2.890472 | 2.894791 | 2.889921 | 2.915001 |
| .5 | 3.039262 | 3.062145 | 3.034872 | 3.062722 | 3.045760 | 3.069178 |
| .25 | 3.230518 | 3.321632 | 3.219262 | 3.323325 | 3.253751 | 3.254297 |

The direct proper model wins 16/18 masked domain-level comparisons against its
shared-fit ignore-retention ablation. Against augmented NB it wins only 8/18:
the mean difference is -0.014942 nats but the median difference is +0.000982.
Thus an average improvement does not describe the majority of task-level
outcomes. Results vary substantially by domain:

| Domain | EM proper, masked mean | Direct proper, masked mean | Augmented NB, masked mean | Augmented hurdle, masked mean |
|---|---:|---:|---:|---:|
| LSK-prefix, well set 1 | 2.777730 | 2.777730 | 2.772138 | 2.764040 |
| LSK-prefix, well set 2 | 3.005188 | 3.003793 | 2.996526 | 2.977188 |
| LK-prefix, well set 1 | 3.756368 | 3.758179 | 3.742462 | 3.818689 |
| LK-prefix, well set 2 | 3.566383 | 3.566386 | 3.741933 | 3.668068 |
| Unprefixed-d, well set 1 | 2.456427 | 2.418076 | 2.472355 | 2.561837 |
| Unprefixed-d, well set 2 | 2.765050 | 2.765050 | 2.653450 | 2.687132 |

These means cover .75/.5/.25 equally. The six domains and repeated masks are
not independent biological replicates. Per-level denominators, zero Brier
scores, predicted-mean errors, and every candidate are retained in the output.

## Conditional global-barcode uncertainty

Delta is NLL(first)-NLL(second), averaged over all 18 masked domain levels.
Negative favors the first method. Every paired risk uses identical held-out
barcodes and outcomes. The bootstrap shares each barcode's weight across all
domains, levels, masks, and methods, preserving their overlap.

| First minus second | Point delta | Conditional 95% percentile interval |
|---|---:|---:|
| EM proper minus EM ignore | -0.039050 | [-0.072218, -0.003287] |
| Direct proper minus direct ignore | -0.045411 | [-0.077647, -0.009716] |
| EM proper minus augmented NB | -0.008620 | [-0.047505, 0.024134] |
| Direct proper minus augmented NB | -0.014942 | [-0.054003, 0.017187] |
| EM proper minus augmented hurdle | -0.024968 | [-0.063083, 0.009282] |
| Direct proper minus augmented hurdle | -0.031290 | [-0.070268, 0.003705] |
| EM proper minus direct proper | 0.006322 | [-0.001247, 0.014230] |

Each masked-macro interval uses 4999/5000 draws. One draw left an eligible
technical-mask cohort empty and was marked invalid for every aggregate
requiring it; it was not imputed, replaced, or resampled. Retention-one/.75/.5
domain-macro intervals each use all 5000 draws. At .25, proper-minus-ignore
domain-macro intervals are below zero for both optimizers; their .75/.5
intervals cross zero.

These are empirical intervals conditional on the fitted predictors, selected K,
observed domains, and released barcode cohort. They do not include training
variation, repeated model selection, new cultures, or external biological
generalization. The reported negative-draw fraction is not a p value. This
exploratory pilot is not an independent confirmatory experiment.

## Decision

Retain correct observation modeling as an optional supported mechanism. Do not
claim EM is the preferred optimizer or that this model beats strong regressions
overall. Stop tuning new distribution families on this same inspected test
split as a substitute for confirmation. The next step is an independent human
lineage input audit and a fair RNA/FM route, with count and retention covariates
given to every relevant comparator. The
[FM input audit](lineage-fm-input-audit-v1.md) records the current contract
limitations. Algorithmic novelty beyond the generic mixture/channel baseline,
actual FM comparisons, and external confirmation remain outstanding.
