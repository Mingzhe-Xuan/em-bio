# Capacity evidence entry

Submit `run.py --layout LAYOUT --layout-sha256 SHA --storage-root ROOT --run-id
UNIQUE --expected-source COMMIT` through the immutable Slurm snapshot launcher.
Use an existing NumPy/Matplotlib environment. The optional plan pins all15 actual
capacity jobs, statuses and complete controller/child manifests. LAYOUT maps each
named parent to `controller`, `child` and `status` paths. Scientific settings and
original outputs are not modified. Both manifests and all artifacts are verified
before reading original traces and arrays.

Output JSON contains40 original-score/failure/cost points, full source fits,
A/B gene-partition stability, source validation differences and bulk fit failures.
Four PDF/SVG figures keep missing values as gaps. These are descriptive diagnostics,
not confidence intervals, new independent donors or a new choice of main M.
