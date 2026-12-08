# Additional random programs over the original grid

Run `run.py` via the immutable Slurm snapshot launcher in the original capacity
environment. Supply `--layout`, its exact `--layout-sha256`, `--storage-root`,
`--run-id`, and `--expected-source`. The layout contains the fixed3771 evidence
producer/status plus all eight original biological parent paths/statuses.

First run each of `kang-baron`, `cellbench`, `gse220605` with `--program-count 4`
and `--anchor`; both learned and original random M4 scores must replay. Then
`--array-task` selects the complete fixed75-task grid from `SLURM_ARRAY_TASK_ID`.
Alternatively give the exact dataset, M and one declared additional seed.
Use independent run IDs; all original child/controller results remain intact.

The only new inference option changes the size-matched random partition seed.
Source learning and the learned method must replay against the original
capacity results at every M, including original incomplete points. Random
failures retain complete query/fold denominators. No seed selects M or replaces
the primary method. M1 is a trivial partition; seeds are algorithmic controls,
never additional biological replication. All fitting/scoring/plotting is Slurm.

`collect.py` accepts a SHA-pinned layout containing the original reference,
all three original M4 anchor records and exactly75 completed additional-seed
controller records with status/source/manifest SHAs. It
rechecks every scientific child's complete manifest, requires all100 unique
points, retains failed seeds and produces descriptive ranges only when all five
scores exist. Four PDF/SVG panels show RMSE and complete-unit qualification;
no algorithmic seed range is called a biological confidence interval.
