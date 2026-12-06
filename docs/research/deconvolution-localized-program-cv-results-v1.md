# Localized response with held-out genes: negative result on the same benchmark

The primary hypothesis **fails both frozen development gates**. Its held-out
gene criterion does not improve source-fraction accuracy over the existing
four-group estimator, and it does not beat in-sample selection. All fits and
control replays pass, so this is a scientific negative result rather than an
optimizer failure. The original benchmark, panels, references, pools, query
donor exclusions and post-response UMI-source target remain unchanged.

Slurm **3635**, source `503047a9aa3f2f5291eb62946e6dbfa6e721662a`, exited 0.
The [protocol](deconvolution-localized-program-cv-v1.md) and
[configuration](../../configs/deconvolution-localized-program-cv-v1.json) were
published before this run. All 140 method/case predictions are present and
certified. There are **460 distinct fit events**, matching the source-defined
candidate denominators, and **1,140 profiled optimizer starts**. There are no
source errors, training-fit failures or infinite held-out losses. The original
parent free fits and all **60 prior full-panel control replays** pass.

## Complete accuracy comparison

These are the producer's RMSE across all original cases. Both cohorts remain
development data; gene folds are internal predictive checks, not biological
replicates or a replacement test split.

| Method | Kang, 16 pools | Baron, four pools |
|---|---:|---:|
| Original count MLE | 0.07312550 | 0.02536276 |
| Original log-context ECME | 0.03922223 | 0.02710610 |
| Prior full four-group estimator | **0.03713307** | 0.02497191 |
| Localized held-out-gene selection, primary | 0.05478985 | 0.02575438 |
| Localized in-sample selection | 0.05367043 | 0.02560659 |
| Random localized held-out selection | 0.07308504 | 0.02530010 |
| Random localized in-sample selection | 0.07304241 | **0.02368743** |

Against count MLE, old log-context, full four-group, localized in-sample and
random localized held-out selection, the primary improves **4/8, 2/8, 0/8,
2/8 and 4/8 Kang donors**, respectively. The corresponding Baron counts are
**1/4, 3/4, 2/4, 1/4 and 2/4**. Required donor thresholds remain six and three;
aggregate error also fails the required all-control comparison. Every control
is certified. No secondary model, seed or group count rescues the primary.

The selector chooses a local response in 12/16 Kang cases and 3/4 Baron cases;
the remaining cases select the stable count model. Thus failure is not caused
by always rejecting local candidates. Coherent multi-gene candidates were
source-defined with minimum support, and the same balanced held-out genes were
used by source and random partitions. No held-out amplitude or initializer was
fitted using validation counts.

## Interpretation and next diagnostic

The result rejects this particular single-local-response family plus proper
gene-prediction selector. It does not establish that every biological response
is nonlocal or that all conditional estimators fail. Two explanations still
need separation: the finite eligible candidate family may lack a sufficiently
accurate decomposition, or expression-prediction loss may select the wrong
decomposition despite an accurate candidate being available.

A post hoc capacity diagnostic can inspect the saved full-panel candidates:
the lowest source-fraction error achievable within that finite family is an
**oracle lower bound**, explicitly using target truth only for diagnosis. It
must not become an inference method or replace the frozen primary. Comparing
this bound with the selected error and fixed full-four control will indicate
whether the next change should address model capacity or selection risk.
Everything remains on the same data. Predicting held-out genes well must not
be treated as proof of accurate source fractions.

## Costs and provenance

Controller time is **60.19 seconds**; distinct fit attempts account for 58.72
seconds and source preparation for 0.39 seconds. The wrapper ran for about 65
seconds. Source/random candidate fits share caches, so their displayed
per-method shared times cannot be added together. All model fitting and
scientific score computation were performed under Slurm; no FM was rerun.

All **31 producer/manifest/status/submission files**, **2,576,996 bytes**, were
fully SFTP-adopted in two bounded connections with byte and SHA-256 checks.
The complete fit/start events, paired gene folds, catalogues, held-out scores,
all per-case selections and predictions are retained. The producer manifest
digest is `405765021e42cf204542d9d138749dbf7907e27056b8b802abb3e3fa8d3bd24c`;
the independent exit-record digest is
`cd47d63cf9f8d7bff75933094593b0e34a288705ee45b229c4c89e2da5ee10b4`.
All 115 implementation/regression tests pass. Older implementations/defaults,
the previous negative results and the original primary gates are preserved.
Generic likelihood profiling and CV are not claimed as novel algorithms, and
this result supplies no new FM-replacement or conference-ready claim.
