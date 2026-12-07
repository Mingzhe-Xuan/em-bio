# Program RNA allocation on existing benchmarks

`fitting.py` prepares common-response, type-specific-response and size-matched
random groups using references only. `study.py` retains the original twenty
Kang/Baron pools and frozen raw/log/program-4 and shared-donor controls. Query
truth only scores predictions; all attempted models remain in the denominator.
Same-family direct, EM and SQUAREM fits distinguish statistical assumptions from
optimization. No new benchmark, genes or target definition.

`native.py` uses all original CellBench eight and GSE six folds, references and
calibration roles. Group references remain based on every real pure source,
including the original ragged-source representation; padding adds no span.
Calibration applies to aggregated post-response RNA shares, never to an
unweighted average of within-group cell fractions. Fractional GSE RSEM counts
require explicit working-likelihood permission. Failed source group construction
or type-readout identification cannot become a partial-fold success.
