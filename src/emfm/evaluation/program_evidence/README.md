# Fixed-program biological evidence

Optional post-fit evaluation; original models, panels, predictions and methods
remain unchanged. Input annotations never enter training or query inference.

`statistics.py` describes source allocation relative to actual panel exposure,
held-out paired **relative panel RNA** response, exact unique-symbol mapping,
panel/source-supported overrepresentation and source-expression/detection
matched label permutations. `annotations.py` accepts frozen human symbol GMTs
with versions, URLs, retrieval dates, complete SHA and size. GO GMTs must state
their ontology/annotation versions and upstream propagation; this module does
not generate GO ancestor memberships or silently mix resource versions.

Each fold jointly adjusts all supplied databases × programs × tested terms;
all zero-hit tests remain in the family. The matched null preserves every
program's size in every source-only expression/detection stratum. Degenerate
strata and missing/duplicate/unsupported IDs are reported. Permutations are
conditional annotation controls, not additional donors. Only uniquely mapped,
source-supported genes annotated by that database enter its background.
Neither low p-values nor a heatmap prove pathway activation or causality.

`study.py` and the separate Slurm CLI reconstruct original biological source
axes and replay saved references/profiles/query amplitudes before description.
For Kang, whole query donors are excluded from source reconstruction; control
programs are tested against that donor's paired control/stimulated counts.
Each fold is shown separately; numeric program IDs are not aligned across
folds. Baron has no invented treatment axis. This initial module covers the
20 original biological cases; technical-fold plots, capacity diagnostics and
perturbation/refit experiments remain separate unfinished tasks.

Output tables retain all genes, terms, fold identities, support/qualification
failures and matched-null diagnostics. PDF/SVG figures require Matplotlib,
which is optional and must be provided by a verified private environment.
All actual biological aggregation, enrichment and scientific plotting run
under Slurm. Local tests use tiny artificial data only.
