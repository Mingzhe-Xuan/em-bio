# Independent paired response evidence

This optional read-only module consumes the exact original program-evidence
producer, replays its gene and grouped responses, and retains all eight control
program cases. No source/query model is refit. All actual statistics and figures
run through Slurm; the original Reactome analysis and program assignments remain.

`response_statistics` measures source-RNA-weighted gene sign coherence and the
RMS of the double-centered program-by-type paired log2 response matrix. A common
program amplitude yields additive program/type log responses, hence zero
interaction in the noise-free model. Small interaction is necessary, not
sufficient; the statistic does not test absolute RNA or infer causal activation.

`matched_comparison` shuffles gene labels within original training-only expression
and detection strata, preserving program size and each stratum's program counts.
Every gene permutation is shared across types. Source gene weights are fixed.
A null group with zero source RNA contributes conservatively to the upper tail;
an observed unsupported group has p=1 and stays in the denominator. Single-gene
coherence is explicitly trivial. All1000 null arrays are retained.

`run` checks every original donor/type/gene/program identity and both response
replays before computing192 coherence and8 interaction comparisons. These200
comparisons form one BH family. They compare source-matched random partitions,
not randomized biological conditions. Matching does not remove gene correlation
or establish exchangeability/global FDR control. Folds, types, programs and
permutations add no independent donors. The analysis is posthoc and exploratory.
`plot` exports heatmaps and matched interaction boxplots as PDF/SVG; every donor
and unsuccessful comparison remains visible.
