# Major DSSC comparator

`native.R` calls the pinned author `DSSC` and `cross_validation` without
changing their updates. `helpers.R` supplies exact source-profile assignment,
the equivalent rounded score helper, native masks, panel normalization and
independent objective diagnostics. Assignment works for larger clinical type
axes without factorial enumeration.

The [plan](../../configs/dssc-major-v1.json) freezes the union of the published
paper grid and author-code grid (252 candidates, five folds), plus the earlier
quick grid on the same broader finite-support panel. Paper-default PCC is the
primary selector; code-default PCC, reconstruction RMSE and positive-structure
selectors remain separate. None is selected by evaluation error.

Inputs are immutable original folds or separately pinned original analysis
cases. Native files contain reference expression and unlabeled bulk expression
only. Full tuning, fixed-parameter fit, final initialization variability and
actual inference/resource measurements are recorded separately. Clinical and
state cohorts use their actual available unlabeled query batches; singleton
biological main folds retain the declared reference-only auxiliary inputs.

Source/reference-scored CV describes its recovery target. Native CV still
fits masked unlabeled query expression; native-mask support checks also use
that expression. Query donors are excluded from the reference, and query
composition labels and clinical phenotypes never enter selection. Only the
exploratory query-count control restricts CV inputs to reference-derived rows.

No paper source is modified by these scripts. Old v1-v5 results remain intact.

Entry points:

- `run.py`: prepare/search/finish/collect stages for the original 34 main folds.
- `cohort.py`: full native grid on the existing state or clinical cohort, with
  exact frozen parent SHA and original query identities. Native budget output
  and the stricter stationarity flag are retained separately.
- `query_control.py`: exploratory state diagnostic proposed after observing
  the native-cohort results. Tune only on 32 reference-derived anchors, then
  fix the panel/reference/parameters across one-real-query and 25-real-query
  batches with those same anchors. Retain three initializations and all
  original queries; this does not replace the primary native-cohort setting.
- `fixed_signature.py`: deterministic, non-adaptive NNLS with DSSC's exact
  source signature on the original full panel or frozen marker panel. Reuse
  original calibration and retained-RNA correction on the main tasks and
  state controls. This diagnoses input selection and adaptation; it is not a
  replacement for the native DSSC method or a new benchmark.
- `paired.py`: join original GPGA and new DSSC predictions, replay macro MSE,
  preserve reused-library/donor clusters, and report type-level errors.
- `state_summary.py`: add all eight DSSC donor cohorts to the original eight
  methods, replay every old state curve/area, and report total error, excess
  error and false composition drift over the full fixed state interval.
- `audit.py`: independently replay every saved readout for all folds/selectors/
  initializations and report both native-budget and strict mean/SD without
  selecting the best seed or omitting failures. Optional full-objective traces
  use the first fixed fold of each dataset, source-selected primary/positive
  penalties and 100/300/1000/3000/10000 iterations; the extended budget remains
  diagnostic and never replaces the primary scores.
- `efficiency.py`: under one 12-CPU allocation, run three cold fresh processes
  per method/dataset and five conditional refits after one warmup. The cold
  DSSC workflow defaults to the 216-candidate paper grid (1080 native CV fits),
  excluding the extra code endpoint and quick-grid controls. Each cold GPGA
  call learns its source partition again; all saved predictions are replayed.
  Fixed-query timing excludes CV for DSSC and source learning for GPGA and is
  explicitly conditional on those fitted objects. No query answer is reused.
- `efficiency_worker.py`: one owned child process used by the timing controller.

Optional `--search-mode certified-pcc` on clinical/timing entries preserves the
author's exact rounded source-PCC criterion and first-maximum rule. The zero-
graph block comes first; once its score is exactly 1, the Pearson upper bound
certifies the same argmax without evaluating later ties. A merely near-one
score does not certify; the unchanged full grid is the fallback. The code and
paper reference grids retain their distinct endpoint order. This option does
not evaluate the reconstruction-RMSE alternative. Full-grid mode remains the
default, and the main34 exhaustive outputs remain unchanged.

`certified_audit.py` checks the source criterion/parameters on all completed
main folds; `clinical_equivalence.py` compares available completed original
clinical panels to the certified path, requiring identical matrices, exact
parameters and prediction differences at most1e-10 before any superseding run
is adopted. Optional timing records actual CV work and certificate status.

"Strict" and the internal `stationarity_qualified` field mean that the native
relative squared iterate-change criterion was met before the cap. They are
not KKT or global-optimality certificates. Complete finite budget outputs are
reported alongside these stopping flags because the paper allows capped runs.
