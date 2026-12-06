# Fixed-benchmark program profiling study

Input cases are rebuilt by the unchanged `reference_decomposition.inputs`
recipe. The study preserves the original gene panels, training/query donor
separation, reference type/template axes, observed pools and selected-panel
UMI-source truth. Parent free-likelihood values and fractions are replayed
before fitting. No new dataset or molecular observation is used.

Six optional methods are evaluated on all existing cases: strict raw MLE,
original log-context ECME, four source-response groups (primary), its exact
size-matched random grouping, and two/eight groups as secondary ablations.
Every profiled fit uses the same three truth-independent starts: uniform,
newly paid strict raw fit, and a case-seeded Dirichlet draw. All attempts,
exceptions, rank failures and costs are retained. Partitions are learned from
training references only. Generic response clusters are not named pathways.

The fixed original donor gates require the primary to beat all three controls
in aggregate and for at least six Kang donors and three Baron donors, with
original convergence requirements. A secondary group count cannot rescue a
failed primary. Both cohorts have already informed development; neither is
relabelled independent. This is a model hypothesis probe, not a novelty or FM
advantage claim. Conditional likelihood values across partitions must not be
used to choose a favorable partition after seeing target truth.

Outputs: compressed complete fit traces, all prediction rows, partition NPZ,
source audits, case identity record and producer summary. Real evaluation
requires the Slurm entrypoint; local tests use tiny synthetic cases only.
