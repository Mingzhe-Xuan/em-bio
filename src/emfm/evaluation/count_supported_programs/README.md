# Original benchmark, source count programs

`fitting.prepare_count_programs` fits count programs using actual permitted
source counts. The frozen old common/type log groups and a balanced random
partition initialize the same source likelihood. A converged source solution
defines the count partition; its size-matched random control is independent.
All starts, failures, source profiles and gene responsibilities are retained.

`fit_case` passes only a new gene partition to the **unchanged** old
shared-amplitude bulk estimator and its same three starts. No new bulk data,
gene filtering, calibration labels or RNA-to-cell target conversion is added.

`inputs` extracts real source columns without padding as count evidence.
Biological source cell splits have disjoint complete cell coverage, with the
entire query donor absent. Native source library splits require two actual
libraries in every type/source group; otherwise independent validation is
explicitly unavailable, never fabricated by read thinning. Technical pure RNA
library replicates are not independent biological donors.

`validation.validate_source_halves` learns from A and scores B, then reverses.
Observed validation RNA depth is an exposure offset, not program-learning data.
The old fixed panel was selected using all outer training cells: this is not
fully nested gene selection. Report every failed comparison and both RNA- and
type-weighted scores; no query accuracy chooses a method or stopping rule.

Real source learning, validation, bulk fitting and rescoring run through Slurm.
These mechanism diagnostics are not new benchmarks or evidence of novelty.

`diagnostics.summarize_source_validation` reads frozen validation records and
classifies EM fixed-point, empty hard-program, exception and scoring failures.
Every direction and unavailable geometry remains in its original denominator.
It performs no new fits; numerical failure alone does not establish biological
misspecification. Trial summaries retain convergence settings and outcomes.

An explicit optional source-evidence policy invokes the separate
[unit adapters](../source_unit_programs/README.md) on full or training-half
units. `count_program_model` supplies optional model settings, including zero
gene collapse. With neither setting, the original numerical path is unchanged.
