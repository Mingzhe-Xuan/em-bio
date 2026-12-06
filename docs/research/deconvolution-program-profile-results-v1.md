# Program-response profiling on the unchanged benchmark: first result

The primary hypothesis **does not pass the frozen development gates**.
Average error improves on both existing cohorts relative to the older common
log-context model, but donor-level robustness and the random-group control
prevent a positive mechanism claim. No new dataset, channel, label, panel,
split, target definition or metric was introduced.

Slurm **3634**, source `e2e9b5c8ccd1303dcf253bfccef2a3c671bb2b26`, exited 0.
The [protocol](deconvolution-program-profile-v1.md) and
[configuration](../../configs/deconvolution-program-profile-v1.json) were fixed
before this run. All 120 method/case fits have feasible, certified solutions;
all 60 training-source grouping attempts succeed. All 240 profiled optimizer
starts are retained. Original parent free-likelihood/fraction replays pass on
every case. There are no source or fit exceptions. The same 16 Kang pools and
four Baron pools use their original post-response selected-panel UMI truth.

## Accuracy and frozen controls

The values below are the producer's RMSE across each cohort's complete cases.
Kang has two equally represented conditions per donor. Both cohorts have
already informed development; neither is a fresh independent test.

| Method | Kang RMSE | Baron RMSE |
|---|---:|---:|
| Original strict count MLE | 0.07312550 | 0.02536276 |
| Original common log-context ECME | 0.03922223 | 0.02710610 |
| Four source-response groups, primary | **0.03713307** | 0.02497191 |
| Size-matched random four groups | 0.07277896 | **0.02368106** |
| Two groups, secondary | 0.06885632 | 0.02601929 |
| Eight groups, secondary | 0.03828055 | 0.02923875 |

For Kang the primary improves **5/8 donors** against each of strict count MLE,
old log-context and matched random, below the required six. Aggregate MSE is
better than all controls, but the largest gain against old log-context is from
donor 1039 (MSE difference -0.00136443); donor 1016 worsens (+0.00051485).
The overall reduction must not be presented as broad donor robustness.

For Baron it improves **2/4 donors** against strict count MLE, **4/4** against
old log-context and **2/4** against matched random. The random control has lower
aggregate error. Thus the data do not establish a general benefit from the
source-learned biological grouping. Secondary group counts do not rescue a
failed primary. All controls meet convergence requirements, so these failures
cannot be attributed to an uncertified comparator.

## Costs and what they mean

The complete computation took **36.36 seconds**; the independent Slurm wrapper
ran for about 41 seconds. All source grouping (two/four/eight groups across all
cases) took 0.30 seconds. The following are complete method-attempt times from
the producer, including all three starts for each profiled fit:

| Method | Kang, 16 cases | Baron, four cases |
|---|---:|---:|
| Strict count MLE | 0.56 s | 0.04 s |
| Original log-context ECME | 25.35 s | 1.92 s |
| Four source-response groups | 1.92 s | 0.11 s |
| Random four groups | 1.60 s | 0.10 s |

The profiled estimator is faster than the old context ECME and slower than
plain count MLE. Source grouping and newly paid free-fit seed preparation are
additional costs; they must not disappear from an end-to-end comparison. No FM
was rerun in this probe, so these timings are not a new matched FM speed test.

## Scientific consequence and continuation on the same data

The result supports investigating conditional within-group expression as an
optional statistical estimator. It does not validate a stable biological
program partition or establish algorithm novelty: the model is an unpenalized
block-context reparameterization with standard likelihood profiling. The
explicit conversion to post-response RNA shares was necessary to preserve the
benchmark; pre-response reference-unit weights were never scored as truth.

An unresolved biological assumption is that every source-defined group should
be allowed its own unrestricted response amplitude in every query. Many genes
may be unchanged in a given condition, while within-group response patterns
may fail to transfer. A next optional hypothesis should distinguish a stable
background from a localized coherent response and test whether a response
learned from some genes predicts held-out genes in the same group. This must
use the original training/query information and preserve all current controls;
it is not a justification to change cohorts, choose a favorable group count,
or claim predictive RNA fit automatically guarantees proportion accuracy.

The current implementation and all negative outcomes remain available for
ablations. No new EM advantage, foundation-model replacement result or
conference-ready contribution follows from this probe.

## Complete evidence

All ten original producer/manifest/status/submission files, **1,596,429 bytes**,
were adopted through bounded SFTP with full byte counts and SHA-256 before
reporting. Compressed traces include every start; partition arrays and all
prediction rows are retained. The producer manifest digest is
`e0de6620ddd337eebdaa0991066561074b885549f10dc6afe826ee66c863d869`;
the independent exit-record digest is
`3076d6cad7c64b5e97fefe3725727c3e87ca255ec8c635254827156d1cee08f8`.
The implementation passed 104 tiny regression tests, including nine new tests
of target preservation, original-case replay, identifiability, source-only
grouping, complete failure denominators and Slurm guards. No real matrix or
scientific result array was locally fitted or rescored.
