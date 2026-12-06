# Optional gene-context screen

`run_gene_context(counts, metadata, baseline, plan, frozen, output)` replays
the original gene panels, full observed pools and selected-gene UMI-origin
targets. New fitting receives only each held-out bulk count vector and reference
data from other donors. Target type labels are used to construct/evaluate the
same observed pseudobulk, and never enter covariance estimation or optimization.

Four optional settings × two solvers × sixteen pools = 128 new attempts/rows.
Rank-zero fixed profiles semantically replay the original baseline. Every failed
fit and unmet gate stays in JSONL. Missing original replays retain all outputs
but prevent completion certification. Imported 32 free-reference fits and their
full original fit cost are reported separately. Preparation includes covariance
construction; no optimizer-only efficiency claim is permitted.

The cross-type covariance hypothesis is exploratory on the same eight donors
used to select it. A frozen advancement gate requires all sixteen predictions,
at least fourteen convergence gates, and improvement over free references and
variance-matched gene-sign control in at least six of eight donor mean MSEs.
This is not a significance test, final acceptance criterion or novelty proof.
Output includes reference/basis audits, predictions, complete fit traces, cases
and scalar summaries. There are no physical bulk or cell-number ground truths.
