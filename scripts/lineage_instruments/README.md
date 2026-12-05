# Independent bounded-instrument replay and size stress

`run_study.py` is Slurm-only. It verifies both immutable temporal/raw input runs,
all artifact hashes and old denominators before reusing the original 50 observation
snapshots. Every old raw method row and temporal baseline row is copied byte-for-
byte. `common.py` exposes an observation-only fitting interface; no rates, initial
sizes or capture values enter either unchanged solver.

The [frozen protocol](../../configs/lineage-bounded-study-v1.json) fixes c=0/1/4,
the same-denominator negative control, and direct-working/moment solvers. The replay
has 400 attempts. Stress adds 40 datasets and 400 attempts, including a raw-statistic
control, using the unchanged general Gillespie simulator through a fixed source-
file import. Old scripts/defaults are not modified.

`stress.py` draws S=floor(1+Pareto(3)) or S in {1,2} with the same theoretical mean
zeta(3), independently of state composition. It scales the original initial clone
composition, then applies the same serial harvest and rates. Resource overflow is
a recorded dataset failure; no clipping, truncation or resampling is allowed.
Both laws and every offset remain in results. New stress counts are saved, then
only observed snapshots are loaded for fitting through the prior sentinel-tested
reader. Original 50 observations are never regenerated.

Required arguments: `--temporal-input`, `--raw-input`, `--storage-root`, exclusive
`--run-id`, and exact `--expected-source`. Output includes all 800 attempt rows,
stress NPZ arrays or explicit failure receipts, dataset diagnostics, parent-baseline
bytes, config/input/source/version receipts, summaries and full size/SHA inventory.
Run via the existing Slurm CPU wrapper/isolated environment, not locally or on a
login node. Statistical work and all actual arrays stay under Slurm.

The working loss on fractional weighted moments is a mean-based criterion, not a
true Poisson count likelihood. Point success is not state-closure/capture validation.
Primary c=1/direct is fixed before results; no best-offset performance claim is made.
There is no calibrated CI, biological effect, global optimum or novelty claim.
