# Scientific question and claim-to-evidence map

The question is: **How can gene-program structure guide expression adaptation
while retaining the contrasts needed for quantitative RNA deconvolution?**

The biological ambiguity is that bulk RNA responds to both cell-type RNA
contributions and expression changes within types. Multi-subject references
provide observed variation with unequal count support. Allowing adaptation
changes the composition-identifying contrasts. The method therefore learns
which gene totals can adapt together, fits within-group contrasts, and converts
the fitted coordinates to the resulting RNA contributions. The framework
specifies a program-level parameter-sharing structure, a conditional estimator,
and a matched RNA readout. The evaluated GPGA implementation learns its partition
from conditional reference counts.

| Manuscript element | Scientific role | Evidence or derivation |
|---|---|---|
| Multi-source reference motivation | Use actual heterogeneity and preserve its measurement support | MuSiC; SCDC; RNA-Sieve; BayesPrism; BLEND; original donor/library inputs |
| Program-guided adaptation | Define shared expression amplitudes and within-program contrasts for composition inference | Conditional-likelihood derivation; fixed-configuration quantitative benchmarks |
| A compact program partition | Specify the parameter-sharing structure and adaptation capacity | Count vs log partitions, five size-matched random controls, M=1/2/4/8/16 grid |
| Count-supported structure learning | Estimate the partition from within-type reference allocations | Equations 1--3; established mixture/MAP-EM tools; disjoint-half RNA-weighted allocation prediction |
| Yield-aware RNA output | Match the output to the model-generated RNA mass | Algebraic normalization and component-yield derivation; original task-unit audit |
| Quantitative performance | Measure the same fixed M4 across original tasks | [Comparison](../../research/comparison.md), [BayesPrism](../../research/deconvolution-bayesprism-results-v1.md), original main tables |
| Functional organization | Describe biologically annotated gene content | [Frozen Reactome/KEGG analysis](../../research/deconvolution-reactome-kegg-results-v1.md); panel background and expression/detection-matched null |
| Actual expression-state ambiguity | Challenge inference while holding type-level RNA truth fixed | [Eight-donor state mixtures](../../research/deconvolution-state-mixture-results-v1.md); full eight-method curves retained in supplement |
| Reference-identity stability | Enumerate full refits after actual identity deletion | [Reference deletion](../../research/deconvolution-reference-uncertainty-results-v1.md), strong-neighbor extensions and paired reports |
| Low computational cost | Measure charged full-pipeline work, resident queries and memory | [22-pipeline efficiency ledger](../../research/deconvolution-efficiency-results-v1.md); two original workloads and two recorded batches |

The manuscript uses GPGA for Gene Program-Guided Adaptation and retains the original method
identifier `shared_count4`. MAP-EM is the source-learning algorithm; SLSQP solves
the separate bulk objective. Standard EM, profiling, and multiple references
are credited to the appropriate statistical and deconvolution literature. The
scientific contribution is the program-guided adaptation framework connecting
parameter sharing, conditional composition inference, and matched RNA
accounting, supported by the linked empirical evidence. CountClust, scHPF,
and count-based deconvolution supply prior statistical context. The paper's
title foregrounds the framework; GPGA and `shared_count4` continue to identify
the same evaluated implementation.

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

## Biological application presentation

The application main figure reports the prespecified 1,000-gene GPGA endpoints:
islet beta-cell RNA/HbA1c in 77 donors and independent flow readouts in 156
blood donors. The islet association remains after age/BMI/sex adjustment; the
held-out supervised flow readout recovers the three prespecified aging directions.
Complete method comparisons, small-cohort checks, full-reference failures and
paired readout-refit uncertainty remain in the supplement and original research
reports. Primary selection, predictions and model settings are unchanged.
The aggregate evidence is `applications-evidence.json`; the optional figure
producer is `scripts/downstream_applications/figures.py --presentation applications`.
