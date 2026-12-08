# Global original-donor bootstrap with refitting

This optional analysis retains the original four-benchmark study and primary
method. It addresses biological Kang/Baron uncertainty conditional on the
existing gene panels, fixed M4 settings, development choices and author budgets.
It does not cover earlier feature selection or introduce new independent donors.

`design.py` draws each cohort's original donor IDs once per replicate, shared by
every fold and method; Kang conditions stay paired. The original query donor and
all its copies are excluded from training. Duplicate IDs are empirical bootstrap
likelihood weights, not independent reference donors. At least two distinct
training donors are required. Exact occupancy counts audit structural support
before any inference; unsupported draws stay in the full denominator.

`inputs.py` reconstructs integer source counts from the original external input
bundle and replays the original reference and pooled author signature. An
`InferenceCase` contains no scoring truth. Raw counts, targets, panels and source
identities remain immutable. Repeated source columns represent the empirical
resampled cohort, including the original per-source regularization; they do not
increase biological replication.

`fitting.py` relearns count programs, reconstructs the reference, recomputes the
original strict-free initialization, runs the unchanged shared-count estimator,
and refits the pinned author EMixed RNA core. The pooled signature adds its
original pseudocount once after pooling; primary profiles use their original
per-source smoothing. Biological queries have no calibration-label budget.

Every real input aggregation, fit, bootstrap score and scientific plot requires
Slurm. Local checks use tiny artificial cohorts. Actual original-all-ones replay
of partitions (up to label naming), predictions and scores must pass before a
200-draw pilot. Original predictions are never substituted for bootstrap refits.
Identical multiplicity vectors may reuse their already refitted deterministic
results; actual unique calls and reuse are reported separately.
The pinned EMixed core initializes theta uniformly and contains no random draw
in this RNA-core path; the original primary initializations also keep their
fixed seeds. Reuse is within one immutable source/environment/parameter design,
including failed deterministic fits, and never substitutes an old prediction.

`study.py` scores each present donor with its global empirical multiplicity,
sharing that donor's weight equally across its original conditions. One failed
query invalidates that method's whole replicate score. Original-all-ones gates
check every query and each cohort's published macro RMSE. Chunk collection
requires exactly200 original global draws, with no overlap or omitted failure.

Pilot failures are retained as null replicate scores. Successful-only quantiles
are forbidden. The pilot does not claim nominal population confidence coverage;
any later interval requires a separate supported, budgeted analysis and the
original small-donor and posthoc-development qualifications.
