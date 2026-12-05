# Independent three-time clone experiment

`simulation.py` simulates two-state linear birth/death/switch events with separate
rates for each state. `simulate_serial` samples early cells, evolves only those
remaining, takes the second harvest, then evolves the second remaining population.
The original pure/mixed two-time simulators and protocols are unchanged.

Input: [frozen plan](../../configs/lineage-temporal-finite-v1.json). Output: every
method/readout attempt and failure, all synthetic count arrays, truth metadata,
times, versions and source/protocol/output hashes in private persistent task storage.
Actual data batches require Slurm, the existing isolated environment, storage root,
exclusive run ID and exact submitted source commit. Tiny local fixtures are allowed.

Controls retain ordinary regression, intersection selection, and a same-information
[full-operator moment fit](../../src/emfm/models/lineage_temporal/README.md).
Known capture is an explicitly labeled extra-information oracle. Time-varying-A
has no single constant-generator target and is not scored against the first rate.
Zero reverse flow and weak coupling remain negative/weak-information controls.
Five repetitions are a pilot, not a general significance or coverage claim.
