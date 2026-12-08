# Original query and gene-loss sensitivity

Use `run.py --help` for the Slurm-only optional interface. A published immutable
source, six-parent SHA-pinned combined original layout, and existing EMixed R
runtime are required. No new data, reference role, real label budget, main M or
main-table row is substituted. The raw query's type labels are used only for
intervention generation and actual retained-RNA scoring, never inference.

Run separate dataset/scenario IDs for Kang/Baron and `query_depth`,
`random_gene_loss`, `marker_gene_loss`. Full retained molecule rates are
1/.5/.25/.1; full retained gene rates are 1/.9/.75/.5, with five fixed technical
seeds. All original16/4 queries and original type axes remain. The marker score
is the largest minus smallest training pooled type relative RNA expression.
It neither sees query expression/labels nor uses learned programs to define
the stress. All original/zero-stress inputs and predictions must replay first.

The [module](../../src/emfm/evaluation/measurement_robustness/README.md) documents
the changed target denominator and full failure rule. CLI output keeps exact
gene masks, molecule/type totals, target, new fit records, cost and complete
donor-first curves. Aggregation, numerical scoring and PDF/SVG generation run
within the allocated job; local work is limited to synthetic checks, editing,
rendering, SHA verification and transferring adopted artifacts.
