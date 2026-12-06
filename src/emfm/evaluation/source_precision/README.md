# Source-only cell-half repeatability

`prepare_precision_cases(*old_nine_input_arguments)` rebuilds frozen Kang/Baron panels and reference counts through the unchanged count-context adapter, then attaches CSR cells for each training donor/type. Whole query donors remain excluded; source-cell sums must replay the original counts exactly.

`run_source_precision(cases, plan, output)` splits cells using dataset/source-donor/condition/type identities, independent of outer query fold, expression values, and panel size. Both A→B and B→A, both seeds, and both pseudocounts run. Source IPF failures retain unavailable count-common scores; saturated/log-common scores remain when available. Split failures retain every planned row. There is no fallback estimator or target inference.

Outputs include every scalar held-out score (`scores.jsonl.gz`), all source fit costs/certificates, original cell and split hashes, compressed objective histories, and producer summary. Repeated outer panels, states, types, seeds and directions are averaged **within each actual source donor** before comparing donors. Raw all-gene NLL/read determines the frozen gate. Supported-gene scores are secondary and never replace it.

Panels were selected using all source cells before this diagnostic. Results measure repeatability conditional on these fixed panels, not selection-free genome-wide prediction. Both cohorts are development data. Better source prediction is not evidence of better bulk fractions, causal cell states, cell-number identifiability, or algorithm novelty.
