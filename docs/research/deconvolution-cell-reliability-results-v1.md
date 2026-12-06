# Cell-replicated reference covariance: all development gates failed

The [frozen cell-reliability experiment](deconvolution-cell-reliability-v1.md) completed all 440 target fits and 80 source covariance preparations, with all target fits converged, all source directions eligible, zero exceptions, and all 20 original free-reference likelihood/fraction replays. Source cells and held-out donors remained disjoint. The proposed change did **not** meet its biological improvement gates; numerical convergence is not the failure explanation.

Baseline selected-panel RNA-source RMSE: Kang strict free **0.07312550**, old full-reference log context **0.03922223**; Baron strict free **0.02536276**, old log context **0.02710610**. These are donor-held-out observed-cell pseudobulks with author type labels, not physical bulk or independent cell-number truth. Both cohorts are development data.

## All variants and controls

Lower RMSE is better. Each row includes every original pool: 16 Kang or four Baron. S1/S2 are fixed seeds 2026120601/02. Old-spectrum and within-spectrum controls use the new cross-half eigenvalues with alternative directions.

| Cohort | Half pseudocount / seed | Cross ECME | Same-model direct | Own sign | Old directions/new spectrum | Within-half directions/new spectrum |
|---|---|---:|---:|---:|---:|---:|
| kang | 0.5 / S1 | 0.04661798 | 0.04661664 | 0.06215324 | 0.03922256 | 0.04046317 |
| kang | 0.5 / S2 | 0.04637732 | 0.04637784 | 0.05967636 | 0.03922257 | 0.04042631 |
| kang | 0.001 / S1 | 0.05879405 | 0.05879414 | 0.05997234 | 0.03922027 | 0.05791485 |
| kang | 0.001 / S2 | 0.05849436 | 0.05849471 | 0.05803852 | 0.03922028 | 0.05888435 |
| baron | 0.5 / S1 | 0.02526900 | 0.02526892 | 0.02445400 | 0.02710609 | 0.02531708 |
| baron | 0.5 / S2 | 0.02674992 | 0.02674976 | 0.02608450 | 0.02710609 | 0.02666345 |
| baron | 0.001 / S1 | 0.02636944 | 0.02636948 | 0.02512087 | 0.02710610 | 0.02638572 |
| baron | 0.001 / S2 | 0.02690383 | 0.02690389 | 0.02186870 | 0.02710610 | 0.02676031 |

Every variant must improve donor-average MSE against all five controls in at least 6/8 Kang and 3/4 Baron donors. Every required source/free/convergence/same-model objective check passed; every biological gate below failed.

| Cohort | Variant | Wins vs free | Old log | Own sign | Old-spectrum | Within-spectrum | Gate |
|---|---|---:|---:|---:|---:|---:|---|
| kang | half_p5_s1 | 7/8 | 6/8 | 7/8 | 6/8 | 4/8 | FAIL |
| kang | half_p5_s2 | 5/8 | 5/8 | 7/8 | 5/8 | 4/8 | FAIL |
| kang | half_low_s1 | 4/8 | 1/8 | 3/8 | 1/8 | 4/8 | FAIL |
| kang | half_low_s2 | 5/8 | 2/8 | 3/8 | 2/8 | 6/8 | FAIL |
| baron | half_p5_s1 | 2/4 | 3/4 | 2/4 | 3/4 | 3/4 | FAIL |
| baron | half_p5_s2 | 1/4 | 3/4 | 2/4 | 3/4 | 2/4 | FAIL |
| baron | half_low_s1 | 2/4 | 2/4 | 2/4 | 2/4 | 2/4 | FAIL |
| baron | half_low_s2 | 2/4 | 2/4 | 1/4 | 2/4 | 1/4 | FAIL |

Kang 0.5/S1 improves over old log context in 6/8 donors, yet its overall RMSE is worse (0.04661798 versus 0.03922223). The source-donor-1039 target fold has an MSE increase of +0.00524120 versus old log; donor 101 also worsens. Excluding 1039 yields 0.03253464 versus 0.03288921, a small improvement, which cannot replace the frozen all-donor comparison. Against within-half directions/new spectrum, only 4/8 improve.

Baron 0.5/S1 slightly improves overall free RMSE (0.02526900 versus 0.02536276), but only 2/4 donors improve and the own-sign control is better overall. The seed-2 result worsens. Low-pseudocount variants also fail. Do not promote the favorable seed or a control with lower aggregate error to primary after observing outcomes.

Original reference directions carrying the new spectra nearly reproduce old-log results. This does not support attributing the large changes to prior scale alone. Cross-half directions and half-profile smoothing change together relative to the original full-reference covariance; the within-half/same-spectrum controls were retained to expose that distinction. Independent cell splitting does not automatically establish a more useful nuisance space for deconvolution.

## Optimization, costs and provenance

All same-model ECME/direct MAP objective differences are at most 2.59e-10 per read. This is an objective/stationarity check, not a uniqueness or global optimum guarantee for the nonconvex context model.

Core elapsed time: 275.054 s; preparation 4.277 s, including source attempts 1.926 s; target attempts 266.229 s. Inner mixture calls: 15,537; known objective evaluations: 536,763; unknown inner/Q cost steps: zero. The independent job status records 284 s end to end.

For Kang 0.5/S1, ECME costs 19.261 s over 16 pools versus 2.627 s for same-model direct optimization. There is no EM-solver speed advantage in this comparison, and no foundation model was newly evaluated in this experiment.

Source `6117b2dcbfaecdf61bd8e7fc9079fe8977bf48bf`, Slurm job 3619, independent terminal exit 0. All 11 original files (27,264,884 bytes), including every fit trace, source basis/half effect, split audit, prediction and paid seed, were adopted over bounded resumable SFTP with full SHA-256 verification. No local numerical trace decoding or rescoring.

- Completed manifest SHA-256: `90b741bf65fd4142994c5b64eb51d561242ed49bf87aceffcf8294edddb840c6`.
- Independent status SHA-256: `366630fc7c7d626a354fade3e8b64904911bf2d4d95bd448c44ddea0136f3cb1`.
- 68 unit/regression tests passed. Every original model, default, optional hypothesis and failure remains available.

## Next research decision

Source-count weighting and cell-replicated covariance have now both failed the joint gates. Keep these options for ablation, and examine whether additional biological information from a real paired perturbation design can help before changing statistical frameworks. The [paired-nuisance design audit](deconvolution-paired-nuisance-design-audit-v1.md) rejects broad repeated-measure/personalized-reference/EM novelty claims because strong predecessors already exist. A narrower partial, state-changing coupling remains untested; it is not an established contribution or a top-conference-ready story. No new paired experiment is claimed here.
