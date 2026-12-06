# Source-cell repeatability: cohort-dependent, joint gate failed

The [frozen diagnostic](deconvolution-source-precision-v1.md) completed with all 17,856 primary score rows valid, all 160 source IPF fits converged, all 248 cell-split audits valid, zero exceptions, and every original source count/reference replay. This does **not** support a universal extra type/donor expression-error model.

Loss is raw opposite-half multinomial negative log likelihood per UMI, averaged within actual source donors before averaging donors. Lower is better. Repeated panels, conditions, seeds, directions and types are not additional biological replicates.

| Cohort | Pseudocount | Saturated | Count-common | Log-common | Saturated wins vs count / log | Frozen gate |
|---|---:|---:|---:|---:|---:|---|
| kang | 0.5 | 4.81144585 | 4.79764740 | 4.81139053 | 2/8; 4/8 | FAIL |
| kang | 0.001 | 4.82607049 | 4.79858904 | 4.85020875 | 0/8; 8/8 | FAIL |
| baron | 0.5 | 3.71052670 | 3.72157252 | 3.76746400 | 4/4; 4/4 | PASS |
| baron | 0.001 | 3.71394891 | 3.72233309 | 3.83599521 | 4/4; 4/4 | PASS |

Baron retains reproducible type/donor differences beyond both common-effect models: all four source donors improve at both pseudocounts. Kang does not pass the prespecified 6/8 threshold against the count-common model: only 2/8 and 0/8 improve. At 0.001, beating log-common in 8/8 donors cannot rescue losing against the stronger count-common model. The required joint gate therefore fails.

The result is a predictive comparison, not proof that Kang lacks biological heterogeneity. Finite source cells, sparse genes and smoothing affect the bias/variance tradeoff. Conversely, reproducible Baron differences can include persistent technical effects; this split cannot establish their biological cause. Panels were selected using both source halves, so these are conditional fixed-panel results, not selection-free genome-wide validation. Secondary supported-gene scores remain in the producer summary and cannot change the primary gate.

Core diagnostic time was 8.281 s, including 3.809 s of source attempts. The independent Slurm status records 17 s end to end, including parent validation and input preparation. No bulk compositions or foundation-model comparisons were run in this diagnostic.

## Consequence for the next hypothesis

Do not add Gamma-Poisson/type-specific state parameters on the premise that both cohorts established the same error source. A separate biological question is whether finite sampled cells create **unstable directions** in reference-derived common effects. Existing covariance uses every observed donor direction, even when its variation is not reproduced by other cells. A next optional diagnostic/model can estimate shared variation between two disjoint cell halves and compare it with mismatched donor pairing, gene-sign controls, and old directions carrying the same spectrum. This is a noise-reliability hypothesis, not a reinterpretation of the failed interaction gate. Cross-covariance estimation itself is established statistics, not a novelty claim.

## Provenance

Source `a6c4801998638ec9ab10ae2edccbdff35c61713e`; Slurm job 3617, independent terminal exit 0. All ten files (2,977,636 bytes), including every score, source fit, cell audit and objective history, were adopted over bounded resumable SFTP and verified against complete producer SHA-256 records. No local rescoring or numerical trace decoding.

- Completed manifest SHA-256: `7af32a62469d825a812f0d8f08a00c42034e190c6ab839465b8fcc9a95c9a2d4`.
- Independent status SHA-256: `9aad882ee6b77673e28601c45ccbbba9f78e8df67c9ad1b7317ef17d4bb1a03b`.
- 61 unit/regression tests passed. All old models/defaults/failures remain available.
