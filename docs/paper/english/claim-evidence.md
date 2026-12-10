# Scientific question and claim-to-evidence map

The question is: **How can reference count evidence determine a parsimonious
resolution of expression adaptation for quantitative RNA deconvolution?**

The biological ambiguity is that bulk RNA responds to both cell-type RNA
contributions and expression changes within types. Multi-subject references
provide observed variation with unequal count support. Allowing adaptation
changes the composition-identifying contrasts. The method therefore learns
which gene totals can adapt together, fits within-group contrasts, and converts
the fitted coordinates to the resulting RNA contributions.

| Manuscript element | Scientific role | Evidence or derivation |
|---|---|---|
| Multi-source reference motivation | Use actual heterogeneity and preserve its measurement support | MuSiC; SCDC; RNA-Sieve; BayesPrism; BLEND; original donor/library inputs |
| Count-supported conditional grouping | Compare gene template allocations conditional on type-specific totals | Equations 1--3 and Supplementary Methods; exact source implementation; disjoint-half RNA-weighted allocation prediction |
| A compact program partition | Define adaptation capacity from reference data | Count vs log partitions, five size-matched random controls, M=1/2/4/8/16 grid |
| Program amplitudes in bulk | Low-dimensional working regularization of expression adaptation | Profile/conditional-likelihood derivation; fixed-configuration quantitative benchmarks |
| Yield-aware RNA output | Match the output to the model-generated RNA mass | Algebraic normalization and component-yield derivation; original task-unit audit |
| Quantitative performance | Measure the same fixed M4 across original tasks | [Comparison](../../research/comparison.md), [BayesPrism](../../research/deconvolution-bayesprism-results-v1.md), original main tables |
| Functional organization | Describe biologically annotated gene content | [Frozen Reactome/KEGG analysis](../../research/deconvolution-reactome-kegg-results-v1.md); panel background and expression/detection-matched null |
| Actual expression-state ambiguity | Challenge inference while holding type-level RNA truth fixed | [Eight-donor state mixtures](../../research/deconvolution-state-mixture-results-v1.md); full eight-method curves retained in supplement |
| Reference-identity stability | Enumerate full refits after actual identity deletion | [Reference deletion](../../research/deconvolution-reference-uncertainty-results-v1.md), strong-neighbor extensions and paired reports |
| Low computational cost | Measure charged full-pipeline work, resident queries and memory | [22-pipeline efficiency ledger](../../research/deconvolution-efficiency-results-v1.md); two original workloads and two recorded batches |

The manuscript names the implementation CSPA and retains the original method
identifier `shared_count4`. MAP-EM is the source-learning algorithm; SLSQP solves
the separate bulk objective. Standard EM, profiling, and multiple references
are credited to the appropriate statistical and deconvolution literature. The
scientific contribution is their task-specific count-informed adaptation
structure, matched RNA accounting, and the linked empirical evidence.

The program-amplitude assumption is stated as a working approximation. It is
evaluated through prediction and quantification. Functional enrichment supplies
annotation evidence. The original direct paired-IFN structure diagnostic is
preserved in [its independent report](../../research/deconvolution-shared-amplitude-check-results-v1.md).
The article does not depend on a claim that shared amplitudes are a universal
biological law. Main paragraphs use affirmative, explicitly scoped statements.

All four tasks were used during development. Donors, technical recipes,
conditions, cell halves, noise seeds, reference deletions, and timing repeats
retain their original sampling levels. Reference-deletion extrema are
finite-cohort sensitivity ranges, and fixed-prediction weight ranges retain
their named estimand. Claims about accuracy use the original macro RMSE; the
efficiency folds have their own same-query errors in the supplement.

The Nature and ICML visual versions contain identical scientific evidence.
Author-specific administrative fields remain explicitly marked for completion.
