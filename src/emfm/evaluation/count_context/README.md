# Count-supported source context under fixed target models

`inputs.prepare_count_cases` replays the original twenty cases and attaches
whole-training-donor count sums. `run_count_context` compares ten target
settings per pool, including a new cold strict free fit, the old mean-log
context and count/own-sign/same-spectrum-old-direction contexts with ECME and
same-MAP direct. Two fixed source pseudocounts require forty source IPF fits.
All source work is included in preparation and overall cost, not hidden behind
the 200 target attempts. Every target setting shares the same newly paid seed.

The old raw reference smoothing, selected panels, observed pools, RNA targets,
prior, solver budgets and defaults remain unchanged. Source IPF failures yield
explicit missing context fits; no log-context fallback. Both source smoothing
settings must satisfy the frozen donor gates against free, old log, own-sign
and same-spectrum controls, with full coverage/source convergence/free
certificates and ECME/direct agreement. Both cohorts are development data.

All source audits/predictions remain JSONL. Complete target traces stream to
`fit-traces.jsonl.gz`; source common effects/bases and full objective histories
use compressed NPZ. Producer manifests hash every file. No duplicated large
gene/type/donor tensors are written as indented JSON. Source/cell covariance
is still imperfectly modeled: count weighting does not prove independence of
transcripts or biological causality, and existing IPF/ECME are not novelty claims.
