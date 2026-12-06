# Donor-paired background prediction capacity

`prepare_paired_cases(raw_counts, metadata, baseline, cohort, strict_parent)` reproduces the original Kang missing-label policy, whole-query-donor exclusions, training-only gene panels, source reference means, observed pools, RNA-source truth, and parent free-model likelihood/type margins. It attaches query cells only for the explicitly labelled oracle diagnostic. Single-condition cohorts are not turned into artificial pairs.

`run_paired_predictivity(cases, plan, output)` retains all five predictors, both seeds/smoothing values, both A→B/B→A half directions, and both state directions. Forward control→stimulated prediction is primary. Reverse prediction is secondary and cannot rescue failed primary gates. Every raw-count score, split, source rank, projection factor, prediction attempt/cost and failure is retained. Missing source/inputs never trigger a fallback map.

Scores average within actual query donors over type/seed/halves. A primary setting must beat all four controls in at least 6/8 donors at both pseudocounts with complete coverage and eligible source maps. Query input-state labels are oracle information; even success would not demonstrate bulk deconvolution or innovative EM. Panels are the frozen training panels and both cohorts have already been observed as development data.
