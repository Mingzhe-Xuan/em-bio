# Oracle cross-cell-half response capacity

`inputs.prepare_oracle_cases` first replays the original panels, pools, targets
and references. It then attaches raw training donor/type sums and target type
cell groups. `run_type_response_capacity` learns directions solely from training
donors, fits coordinates on one target cell half, and scores the other half in
both directions. This uses pure target labels and is explicitly **oracle**,
not deployed RNA-fraction inference. No new EM is implemented by this module.

Twenty original pools × two pseudocounts × two split seeds × two directions ×
four settings give 640 records. Each pseudocount applies to all training and
target profiles in that setting. Every failure remains; zero rank is ineligible.
The primary type-dependent response must improve donor-average validation CLR
MSE against no change, homogeneous response and mismatched donor correspondence
in at least six of eight Kang and three of four Baron donors at **both** frozen
pseudocounts. All records must be valid and equal-rank eligible. Repeated seeds,
halves and conditions do not create independent donors. Both cohorts are now
development data; passing only warrants testing a new EM model.

Outputs contain all scores/coefficients, source spectra/ranks/basis hashes and
split index hashes with complete denominators. Immutable source inputs and
deterministic code reconstruct full matrices; large duplicated profile tensors
are not emitted as indented JSON. Source covariance does not prove biological
causation; finite cell sampling and log-pseudocount bias remain limitations.
