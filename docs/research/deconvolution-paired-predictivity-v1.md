# Is donor pairing predictive when expression changes with stimulation?

The [paired-nuisance design audit](deconvolution-paired-nuisance-design-audit-v1.md) identified a narrower biological premise to check before adding another joint EM. Aliquots from the same donor may share expression background across control and IFN-beta stimulation, while their reference profiles and RNA-source compositions change. Prior strict stable-bias tests failed; this diagnostic does not assume identical expression across conditions.

For each of eight whole-query-donor exclusions, reproduce the original training-only gene panel, reference means, observed UMI pools/truth and parent free-model likelihood/type margins. Training donor columns correspond across the two real conditions. From smoothed source log profiles, form a state-specific CLR type mean M and G×D donor-centered common effect F. A restricted conditional predictor maps input common vector v to `0.5*F_out*pinv(F_in)*v`, with a frozen numerical-rank cutoff. This is an established linear Gaussian tool, not a novel algorithm.

Query cells are split by donor/condition/type into disjoint A/B halves with full coverage, using fixed seeds 2026120601/02. **Oracle input-state query type profiles** estimate v. Predict opposite-state, opposite-half raw counts. Validation-state counts never enter fitting. Both pseudocounts 0.5/0.001 run. Source halves and query labels are not secretly supplied to any bulk baseline: no deployable bulk inference is claimed in this diagnostic.

Compare five fixed predictors:

1. No coupling: the training output-state type mean.
2. Stable copy: reuse the input-state common background without changing direction.
3. Stable half-copy: reuse half the input background, controlling shrinkage.
4. Paired half-prediction: source-aligned state-changing map at gamma=0.5.
5. Mismatched half-prediction: cyclically permute output-state **training** donors; preserve both source marginal covariances exactly. Reverse conditioning uses the inverse permutation of the same joint covariance.

Forward **control→stimulated** prediction is primary. Reverse prediction is a prespecified secondary analysis. Raw unsmoothed held-out conditional multinomial NLL/read is averaged over cell types, split seeds and half directions **within actual query donors**. Every panel gene counts, including training/input zeros. For each pseudocount, paired prediction must improve at least 6/8 donors against **each** of the other four predictors, with complete primary coverage and eligible source maps. Both pseudocounts must pass. Reverse performance cannot rescue primary failure.

Retain 16 source audits (32 directional maps), 32 query split audits, 128 prediction scenarios and **3,840 scalar score rows**. Empty libraries, failed/zero-rank source maps, split errors and invalid/underflowed probabilities remain explicit missing scores; there is no substitute estimator or clipping to hide failure. Save every source projection factor, oracle common vector, paired/mismatched prediction, score, cost and attempt.

The input query labels are unavailable in normal bulk deconvolution. A positive result supports a restricted paired-background premise, not better composition accuracy or a new EM algorithm. A negative result rejects this tested predictor/gate, not all possible paired information: numerical-rank pseudoinversion, point prediction, smoothing and source mean estimation are choices. Panels remain conditional fixed panels; Kang is development data. Baron has no second condition and is not used as an artificial pair.

The [exact protocol](../../configs/deconvolution-paired-predictivity-v1.json), [source model](../../src/emfm/models/paired_predictivity/README.md), [evaluation](../../src/emfm/evaluation/paired_predictivity/README.md), and [Slurm runner](../../scripts/paired_predictivity/README.md) preserve every prior implementation and failure.

Completed: [all results](deconvolution-paired-predictivity-results-v1.md). Both primary and both secondary gates failed despite full valid coverage and eligible maps.
