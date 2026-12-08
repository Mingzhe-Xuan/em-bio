# Fixed realized RNA composition under expression changes

Separate optional mechanism analysis on the original eight paired Kang donors.
No model, program, main benchmark, calibration or stopping rule is replaced.
This is a conditional count simulation grounded in held-out expression, not
new independent biological replication or a new observed-mixture benchmark.

`inputs.py` reconstructs original control training sources, gene/type/donor
axes, external source cells and query counts. It replays the original main
reference, fitted program amplitudes and RNA readout. Whole query donors stay
excluded in both conditions. Programs and their original size-matched random
partition remain frozen at M=4.

`generation.py` first fixes integer type RNA contributions by deterministic
largest remainders. Reference-template budgets are allocated within these
fixed type totals. Every strength and noise seed draws separately within each
source budget, so the **realized observed RNA-origin truth** stays identical,
not merely its expectation or a pre-response mixture coordinate.

Five scenarios, all strengths 0/.25/.5/1 and five declared seeds:

1. Shared program amplitudes on the original reference: an intentionally
   favorable mathematical implementation control; pre-response coordinates
   proportional to post-response source shares divided by component yields
   recover the fixed truth.
2. Independent observed control-to-stimulated type profiles from the held-out
   donor. The zero endpoint is smoothed control and the unit endpoint is
   smoothed stimulated expression, using a fixed 0.5 count pseudocount.
3. The same measured response vectors shuffled within training-only expression
   and actual-source detection strata. Direction vectors retain cross-type
   relationships; their strength is numerically matched to the RNA-weighted
   KL change at each strength. Unreachable matches remain failures.
4. Type-specific program amplitudes, violating the shared-across-types model.
5. Opposing gene responses inside original programs, violating program coherence.

The reference-based controls and held-out-based scenarios have different
baseline profiles. Their zero anchors are not interchangeable and a shared
numerical strength is not claimed to imply equal biological perturbation.
Only paired/shuffled directions have the explicit magnitude-matching claim.
Curves also report paired error increments relative to each scenario's own
zero anchor, so baseline reference mismatch is not conflated with added change.
Sampling replicates do not model all cell variability or add patient numbers.

`inference.py` receives only allowed sources, frozen programs and one query.
It runs unchanged strict free/reference and shared-amplitude solvers, plus
unchanged EMixed, pooled DWLS and RNA-Sieve author wrappers. RNA-Sieve sees one
query at a time; it cannot jointly learn from other perturbations or strengths.
The true generating expression, direction, source counts and fractions never
enter its inference context. Exact repeated query counts reuse the same fit.

`study.py` retains the full 800-query/4800-method-row grid. Noise averages are
nested inside eight donor units. A failed query prevents a complete curve
score; no successful-only main average, post-hoc method switching, nominal CI
or claim of universal robustness is produced. Generation validity and method
qualification failures are distinguished. All traces and count-role metadata
are retained in ignored producer outputs.

`figures.py` plots each scenario separately, including paired MSE increments
from its own zero anchor. Unqualified points remain missing; they are neither
zero errors nor connected through an imputed curve. The collector can request
PDF/SVG figures in a verified Matplotlib environment without changing fits.

All real aggregation, generation, fitting, scoring and scientific plotting
require Slurm. Tests use tiny artificial arrays; the CLI checks submitted
source, full parent manifests/statuses and original source/role identities.
