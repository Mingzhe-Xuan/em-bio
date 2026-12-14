# MuSiC and MuSiC2 as major baselines

The comparison covers the existing four composition benchmarks (16 Kang, 4 Baron,
8 CellBench, 6 GSE220605 folds), the original 8-donor state challenge, the blood
and two pancreatic reference scopes, paired errors, reference sensitivity and
matched efficiency. Original estimators, targets, queries, gene panels and
calibration splits remain unchanged. Paper inclusion is a separate decision.

## Native estimators and physical reference units

The pinned author implementation and its defaults are retained. `MuSiC` uses
`music_prop`; `MuSiC2-T` uses `music2_prop_t_statistics`. The original
`music2_prop` state results remain available as a separate variant. The T variant
has an explicit matrix expression accessor compatibility shim (upstream issue
121); author files are not patched. Deterministic source-basis caching must match
uncached predictions to absolute tolerance 1e-12 in a Slurm integration test.

Actual single cells retain their real donor labels. Pure RNA measurements in
CellBench, GSE220605 and the blood reference are actual library units, normalized
to equal RNA exposure before native inference. Each measured library is one
technical reference group. This estimates technical variation, not cross-donor
biological variation; synthetic cells and invented donors are prohibited.
RNA contributions are recovered from native coefficients using the source RNA
yields, with the transfer assumption stated explicitly.

## General-query MuSiC2 adaptation

An additional, separately named **reference-control** setting constructs 32 fixed
Dirichlet mixtures of source-only type profiles as a matched reference domain.
The unchanged unlabeled real queries form the target domain. When the case arm
cannot support the native half-sample regression, 32 separately drawn source-only
case probes provide an explicitly synthetic numerical support design. These
probes are not independent measured bulk samples or biological replicates.
Evaluation fractions, flow, age, HbA1c and diagnosis are never inference inputs.
Library-depth balancing is explicit. This adapter enables an operational
comparison; it is not presented as the original clinical MuSiC2 protocol.

The state benchmark additionally evaluates the original known control/case
assignment without depth balancing or source probes. Single-query and cohort
settings have separate names and information budgets. Previously obtained native
and measured-reference-auxiliary results are retained rather than replaced.

## Complete-grid reporting

All original folds and subjects, including errors, missing native types and
nonconverged outputs, are retained. Finite-budget estimates and author-stop
qualified estimates have separate columns. No mean is calculated over a selected
successful subset. Three inference seeds are used for MuSiC2; deterministic
MuSiC does not receive an artificial random-seed standard deviation. Reference
probes use their own fixed seed. Original biological blocks determine paired
uncertainty; overlapping folds are not independent biological replicates.

MuSiC has no outer convergence flag corresponding to MuSiC2's outer stopping
criterion. Its finite native return is reported as such; inner iteration-stop
diagnostics are retained, and a MuSiC2-style strict outer-stop score is unavailable.
Finite reference-deletion effects average stochastic losses, preserve both fixed
original-query and whole-cohort estimands and reuse sealed GPGA refits. They are
finite-cohort sensitivity ranges, not population confidence intervals.

Clinical panels are exactly the archived 500/1000/2000-gene panels. Real original
subjects and downstream readout rules are retained. A reference type represented
in only one actual donor cannot acquire native variance support through invented
replicates; this is reported as a native input limitation, not silently repaired.
Program-capacity plots can show fixed MuSiC-family references, but program number
is not a parameter of these baselines. Functional enrichment is not fabricated
for methods that do not learn gene programs.

Efficiency measures charge native reference estimation, R startup, cohort inputs
and fresh prediction calls. Source-statistic caching is declared; answer caching
is prohibited. Resources and cold/warm repetition protocols match the existing
major-baseline protocol. Primary confirmation alternates GPGA, DSSC, MuSiC and
MuSiC2 in one exclusive allocation; all cold runs include fresh Python startup,
and all predictions must replay the original first fold and configured seed.
Standalone timing jobs remain diagnostics rather than replacing this matched
confirmation. See [configuration](../../configs/music-major-v1.json),
[implementation](../../src/emfm/evaluation/music_major/README.md) and
[runner](../../scripts/music_major/README.md).
