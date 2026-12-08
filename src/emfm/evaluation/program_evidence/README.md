# Fixed-program biological evidence

Optional post-fit evaluation; original models, panels, predictions and methods
remain unchanged. Input annotations never enter training or query inference.

`statistics.py` describes source allocation relative to actual panel exposure,
held-out paired **relative panel RNA** response, exact unique-symbol mapping,
panel/source-supported overrepresentation and source-expression/detection
matched label permutations. `annotations.py` accepts frozen human symbol GMTs
with versions, URLs, retrieval dates, complete SHA and size. GO GMTs must state
their ontology/annotation versions and upstream propagation. The optional
`go_resources.py` preparer requires GAF2.2's declared ontology date to equal
the go-basic date. It builds human BP memberships using only `is_a` and
`part_of`, excluding NOT, nonhuman, non-BP, obsolete and unknown annotations
with explicit audit counts. It resolves ontology alternate IDs exactly but
does not guess gene aliases or obsolete replacements. `regulates` does not
make a regulator participate in the regulated process and is not propagated.
Malformed/cyclic graphs, missing parents and cross-aspect edges fail loudly.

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

`prepare_annotations` creates deterministic GO symbol GMT and a separate
combined GO/Reactome/KEGG manifest. Raw resource bytes stay unchanged. GO uses
official human UniProt GAF symbols with exact matching to the original feature
symbols; absence or ambiguity remains a coverage limitation. The KEGG file is
an Enrichr-curated 2021 human snapshot, not a current official KEGG export.
Preparing resources is not an enrichment result. Running all three libraries
creates a new per-case joint BH family; retain the original Reactome-only
analysis separately and do not pool the two families' adjusted values.

The optional `configs/program-human-reactome-kegg-snapshot-v1.json` supplies
the same frozen Reactome database and the smaller curated KEGG2021 snapshot
independently of the GO graph download. Pass a full-SHA cache copy to the
existing evidence CLI with both unchanged GMT files in its annotation root.
This runs the same original 20 cases, exact source-supported backgrounds and
1,000 expression/detection-matched permutations, with a new joint two-database
BH family per case. It does not complete GO preprocessing or replace the
original Reactome-only analysis. Never copy adjusted values between families.

Enrichment PDF/SVG exports include tight bounds and explicit padding so the
multi-line case title stays inside the page. The synthetic two-library layout
check uses PyMuPDF in the test environment to inspect every text span, including
short and wrapped labels; it also requires unchanged input TSV bytes. PyMuPDF
is a development check dependency and is not needed by the Slurm plot runtime.
