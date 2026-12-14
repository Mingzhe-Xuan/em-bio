# Convergence recovery on frozen evaluation inputs

The configuration pins the original runs, terminal receipts, and input
producers. The Slurm scripts produce new private records and preserve the
original fit and paper directories.

The clinical script takes a case, storage root, new run ID and exact source
commit. It verifies the saved reference geometry, sample axis, counts and old
fits. The islet fit retains the original SLSQP starts, constraints, stationarity
and local RNA-identification gates. It evaluates the same scale-invariant
objective at intermediate trial coordinates. Blood uses the original SQUAREM
solver and fixed-point tolerance with an expanded map budget. Only failed rows
are eligible for replacement in the derived fit. The original cohort analyst
uses the saved sample membership, targets and fold roles.

The EPIC script takes the same storage/source arguments and the original
native R executable, author source cache and archive cache. It checks the
original failure and reproduces it with an explicit default cap before trying
the larger caps. It repeats five cold processes and five fresh warm queries
with the selected cap and records whether every call qualifies. These are
standalone measurements under the recovery budget.
