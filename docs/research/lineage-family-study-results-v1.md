# Unknown-family controlled study: results and hypothesis decisions

This experiment does **not** support an EM optimization advantage. A structured
family likelihood often predicts better than the flexible count regression in
this simulation, but direct maximization of that same likelihood is much faster
and converges more reliably than the implemented generalized EM.

Run 3504 completed all 24 predeclared datasets and 96 fit attempts in 175.996
seconds. Its source is `fbe77668458ebb7a4489230b5af0b9e926818aad`, and the fixed
[protocol](../../configs/lineage-family-study-v1.json) SHA-256 is
`d514364d806cfec685f1761f8666a9fe9c87a981bc73bdc3551e373c48a73e5a`.
All 129 artifacts, including failed fits, parameter traces, source receipts,
opaque simulation arrays, and the completion manifest, were adopted with full
SHA-256 verification. Generated artifacts remain outside ordinary Git.

## What was tested

The model learns an unknown initial-size distribution on candidate sizes 2–8
and two unknown parameters for an unbounded zero/geometric observed-offspring
law. It conditions on early-only enrollment `X >= 2`, retaining every late zero.
The controlled simulator includes destructive early harvesting and imperfect
observation. Physical harvest and technical capture are supplied as known design
metadata, not estimated. Training uses capture .4/.8; independent test barcodes
use .6. True latent counts and parameters never enter fitting; an oracle is
scored only after fitting as a simulation reference.

The same-objective direct optimizer shares EM's parameter bounds and two starts.
The flexible conditional negative-binomial regression has eight parameters,
matching the family model's count; both its mean and dispersion depend on early
count and capture. All methods see the same observed training information.
The [study design](lineage-family-study-v1.md) and
[model note](lineage-family-hypothesis-v1.md) describe the likelihood and controls.

## Convergence and time

| Method | Valid fits / planned | Other outcomes | Median fit seconds, all attempts |
|---|---:|---|---:|
| Selection-aware family GEM | 8/24 | 16 iteration-budget exhausted | 3.45429 |
| Same-likelihood direct maximization | 23/24 | 1 score not converged | 0.09973 |
| Ignore-enrollment family GEM | 9/24 | 15 iteration-budget exhausted | 3.79990 |
| Conditional negative binomial | 24/24 | None | 0.03512 |

Convergence thresholds were not relaxed after seeing results. On the eight
datasets where both correct-family optimizers converged, EM took a median
37.91 times the direct optimizer's fitting time. EM's mean test NLL was 0.000549
higher, with wins on only 3/8. No recorded EM likelihood step decreased by more
than 1e-9, but monotonicity did not ensure practical convergence. Neither
optimizer has a global-optimality certificate, and root-weight boundary
solutions are common.

## Matched held-out predictions

NLL is mean `-log p(Y | X, design)` per enrolled test clone; lower is better.
The table compares **the same datasets** where the direct family fit and NB
both converged. Three repetitions per group are too few for a universal
superiority claim. The missing 24th direct fit remains a failure.

| Initial law | Offspring case | Source train clones | Valid paired datasets | Family direct NLL | Matched NB NLL |
|---|---|---:|---:|---:|---:|
| Mixed 2/4/6 | Higher output | 500 | 2/3 | 1.970833 | 1.983358 |
| Mixed 2/4/6 | Higher output | 2000 | 3/3 | 1.952765 | 1.959531 |
| Mixed 2/4/6 | Lower output | 500 | 3/3 | 1.294541 | 1.318393 |
| Mixed 2/4/6 | Lower output | 2000 | 3/3 | 1.257095 | 1.255290 |
| Fixed 4 | Higher output | 500 | 3/3 | 1.608450 | 1.630007 |
| Fixed 4 | Higher output | 2000 | 3/3 | 1.607738 | 1.619487 |
| Fixed 4 | Lower output | 500 | 3/3 | 1.018374 | 1.027461 |
| Fixed 4 | Lower output | 2000 | 3/3 | 0.981721 | 0.984190 |

Across these 23 pairs the family direct fit wins 20 times, with a mean NLL
difference of -0.010699 nats per enrolled test clone. NB wins the mixed/lower
output/2000 group on average. The EM-versus-NB comparison has only eight valid
pairs; its eight wins cannot replace the full 8/24 convergence denominator.

Correct-family EM and ignore-enrollment EM have seven common converged datasets.
Correct conditioning improves test NLL on 6/7, with mean difference -0.018138.
This is a small controlled subset, not evidence of an identified physical
process. Their differently normalized training objectives must not be ranked
as the same likelihood. Failed candidates' scores remain separately labeled
and do not count as successful MLE predictions.

## Decisions and next falsifiable hypothesis

1. **EM is the preferred optimizer here:** unsupported. Retain EM, its traces,
   and its iteration budget as an optional baseline; do not replace the direct
   control or hide failures by reporting only converged runs.
2. **A structured observation model can improve count prediction:** partial
   support within its generating family. Test on real data and against stronger
   count predictors before attributing any biological value.
3. **Known physical capture makes this immediately applicable to LARRY:** not
   established. The real effective capture and latent physical sizes remain
   uncalibrated; simulation does not remove that obstacle.
4. **A prediction task can avoid physical-rate identification:** test the
   independent [known post-observation thinning hypothesis](lineage-predictive-thinning-v1.md).
   It targets recorded future counts in a fixed released population. First audit
   real coverage, then predeclare an estimator and matched baselines.

No RNA model, foundation model, real-data fit, novel algorithm, or top-conference
claim follows from this controlled study. Every new hypothesis remains opt-in;
the earlier implementations, default protocols, and negative results are kept.
