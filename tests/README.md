# Correctness tests

Run with `PYTHONPATH=src python -m unittest discover -s tests -v`.
On PowerShell, set `$env:PYTHONPATH = 'src'` before invoking Python.

Tests exercise failure modes that would invalidate the comparison: fabricated
control identity, mismatched sample annotations, incorrect replicate grouping,
boundary errors in primary hash QC, and ambiguous observation alignment.
Synthetic fixtures are deliberately small; scientific performance is evaluated
separately on held-out experimental conditions.

Condition-adapter tests additionally protect train-only dose scaling and
explicit label coverage: an unrepresented query may not silently become a
control prediction. They do not execute a foundation model or validate its
scientific accuracy.

Gene-alignment fixtures verify model column order, preserved cell rows and
values, sparse/dense consistency, explicit missing-gene padding, and rejection
of ambiguous or reused source mappings. They validate an interface contract;
gene-annotation proposals and scientific outcomes need separate evidence.

Platform-shift fixtures preserve complete original query roles while matching reference/calibration availability, including an empty pure group and permuted common gene axes. Complete tiny controllers cover80 training cases/160 targets for classical, State and Geneformer views, exact source/audit checks and the persistent-space guard. Compact readout tests verify source-row/feature hashes, both kernel replay and invariance to outer targets; they do not establish real-data accuracy or biological independence.
Volatile-output fixtures cover exact task identity and no-overwrite/space protections. Opaque evidence fixtures verify all four successful source jobs, every archived member and full SHA, and reject source corruption, unsafe paths, omitted families and existing archives. Packaging tests use synthetic bytes only.
Scalar summary fixtures require every2880 predeclared score, reject missing/duplicate/nonfinite/inconsistent axes or query counts, preserve calibration invariance of raw weights and distinguish equal-fold sqrt(meanMSE) from averagingRMSE or weighting wells. Complete synthetic package-to-summary tests reject changed archive/member/manifest bytes before output; no real biological arrays are read.

Pseudomixture fixtures check batch-independent count/recipe replay, exact library totals, marker recovery and rejection of forbidden/invalid references. Synthetic MLP tests verify learning, fixed seeds, simplex output and complete numeric checkpoint replay. Complete tiny original8/6 controllers preserve calibration/validation roles, rehash every artifact and prove outer-label mutations cannot change selected heads or predictions. They use synthetic arrays only and establish no real-data accuracy.

Pseudo evidence fixtures require both successful8/6 source jobs and matching protocol/config/source hashes, verify every opaque archived member and exclusive publication, and reject missing/failing/corrupt/unsafe evidence. The original full platform-bundle regression tests also exercise the shared opaque writer.

HTTP resource-part tests exercise exact requested offsets/tail, at most four concurrent ranges, old prefix preservation, no-overwrite SHA publication and subsequent complete publisher assembly. Corrupt old parts or plans refuse before network; a failed wave starts no subsequent wave. Tiny Slurm plumbing enforces actual proxy selection,40s deadlines and zero request retries; original range/full-file regressions retain unchanged defaults and integrity checks.

Cancer evidence fixtures require all seven assembly/native jobs, exact publisher-model adoption, both native replays and both6/8 readouts; an optional declared HTTP step must also succeed. A successful SFTP-supplied chain retains the same full publisher assembly. Full opaque archives and CLI/provenance checks refuse missing/failed producers, altered manifests/bytes, wrong folds/models, absent native artifacts and unsafe paths. Original platform/pseudo bundling regressions remain enabled.

Native pseudo-adapter fixtures use tiny mocked author tokenization/extraction to check explicit row/metadata axes, absence of target labels, all fixed native views, same-token author-extractor replay and dropped-row rejection. Existing tiny strict publisher/extraction tests remain enabled. This is not a substitute for an actual Slurm/native integration gate or full pseudo-trained comparison.

Durable phase-reservation tests enforce the exact free-space threshold, double estimated output, fixed scope/caps and strict integer fields. Complete tiny8/6 controllers replay identically under explicit durable and default modes; budget SHA/provenance is persisted. Both typed package entries exercise the explicit plan, reject oversized actual payload before archive creation, and keep original platform-package regressions unchanged.

Full native pseudo-controller fixtures preserve all original8/6 roles with mocked label-free native interfaces, independently bind measured cache/publisher/source gates, save/replay every head and feature cache, and retain all fixed-view plus inner-selected results. Changing only outer target labels cannot change selections, generated features, heads or predictions. A wrong original-cache source refuses before model loading. Actual native GPU integration and scientific accuracy remain separate acceptance gates.
