# RNA/FM input audit for the observed-count route

No RNA foundation model has been evaluated on the new count-prediction task.
The current LARRY barcode/metadata audit and count scores are not RNA encoding
evidence. Before comparing models, their input units, species vocabulary, cell
selection, and output head must be checked against the actual released data.

## Released mouse input

The [author documentation](https://github.com/AllonKleinLab/paper-data/blob/master/Lineage_tracing_on_transcriptional_landscapes_links_state_to_fate_during_differentiation/README.md)
describes mouse bone-marrow progenitors and an expression matrix normalized by
each cell's total. The gene-name and cell-metadata files provide positional row
and column alignment. The expression matrix has not been downloaded in this
new route; its raw-library-depth recovery and numerical units are not verified.
Normalized expression must not simply be relabeled as raw UMI counts.

## Current primary-code checks, 2026-12-05 UTC

| Candidate | Verified primary documentation/code | Unresolved before use |
|---|---|---|
| scGPT | The inspected [official model zoo](https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo) recommends whole-human and supplies paired vocabularies. | A mouse-native checkpoint or an explicitly justified species adaptation has not been selected. Do not assume the default human vocabulary is native mouse input. |
| TranscriptFormer | [Official documentation](https://github.com/czi-ai/transcriptformer#input-data-format-and-preprocessing) includes mouse in TF-Exemplar/Metazoa, expects Ensembl identifiers and unnormalized counts, and documents a normalize-to-scale option. | Check the exact pinned preprocessing order and whether that documented option can faithfully accept the released normalized data. Support for mouse alone does not certify count-unit compatibility. |
| UCE | The [official interface](https://github.com/snap-stanford/UCE#embedding-a-new-dataset) expects count input. [Preprocessing](https://github.com/snap-stanford/UCE/blob/main/data_proc/data_utils.py) writes integer count arrays; the [loader](https://github.com/snap-stanford/UCE/blob/main/eval_data.py) samples genes using log1p count weights. Mouse protein embeddings are listed in the code. | Blind integer conversion of normalized expression would change the input. A valid original-count source or a verified alternative representation is required. |
| GeneCompass | The [author repository](https://github.com/xCompass-AI/GeneCompass) includes human/mouse models. The inspected [preprocessing script](https://github.com/xCompass-AI/GeneCompass/blob/main/preprocess/preprocess.py) emits expression values as well as ranked gene tokens. | Its active normalization divides by gene medians; the per-cell total normalization formula is commented in that function. Rank invariance alone does not establish invariance of emitted values. Species-specific dictionaries and value units need a pinned runtime check. |

These are documentation/source inspections, not runtime validations or claims
that any candidate is intrinsically unsuitable. Upstream `main` references are
inspection locations; a real adapter must pin an exact commit and asset hashes.
Do not create an apparent EM win by passing a model the wrong species, rounded
normalized values, missing count covariates, or a weaker output distribution.

## Independent human input route

The [cHSPCTrack author repository](https://github.com/tanaylab/cHSPCTrack)
describes human HSPC clones and an openly downloadable S3 cells HDF5. Its
version and size are fixed in the existing
[source plan](../../configs/lineage-inputs-v1.json). A new, independent
[acquisition entry](../../scripts/lineage_external_acquisition/README.md) checks
compute-node network access, exact author ETag/size, full first-observed SHA,
and readable structural metadata. It deliberately does not read expression
values or assume that a group named `raw` proves raw counts.

This input could support external confirmation and native human FM comparisons,
but actual clone/time/condition completeness, gene identifiers, and expression
units still require audit. Data acquisition alone establishes none of those.

Every later RNA/FM comparator must use exactly the retained early cells from
the same global barcode folds and receive early count/retention covariates.
Match labels, predictive outcome distributions, validation tuning, and failure
denominators. Include count-only and RNA-feature controls with the same head.
Separate frozen-representation probes from fine-tuning claims, and account for
encoding, preprocessing, tuning, training, and prediction in efficiency reports.
