# Data identity and experimental units

`sciplex2.py` reads observation metadata directly from H5AD and reconstructs
identity using the original authors' versioned sample sheet and analysis rules.
No expression model is fitted by this module.

Input: a harmonized H5AD and the original `hashSampleSheet.txt`.
Output: one record per cell, preserving its observation identifier, explicit
acceptance/exclusion reasons, encoded dose, solvent, culture plate, original
replicate label, and culture-unit identifier.

The original authors define vehicle as dose zero, Dex solvent as ethanol and
the other solvents as DMSO. Their replicate label is derived cyclically from
well columns. Plate plus replicate is an experimental stratum; its existence
does not prove six independent biological replicates. No cross-solvent control
pooling is performed here.

Hash QC follows the primary analysis: ratio > 10, demultiplexing q < 0.01,
and hash UMIs > 30. These conditions are separate from any later RNA QC.
Unknown or malformed sample identities fail closed, including the original
manifest's `SAHA_100_E09` anomaly. The anomaly is reported, not silently fixed.

Dose is an encoded within-drug level. Physical units and the external CTG
table's relation to RNA samples must be verified before cross-drug physical
dose comparisons or claims about viability.

Source: `cole-trapnell-lab/sci-plex`, commit
`079639c50811dd43a206a779ab2f0199a147c98f`, files under `small_screen/`.

`splits.py` holds out whole drug-dose conditions, optionally across plates.
`preprocessing.py` learns variable-gene selection and PCA from training counts
only. Library-size normalization uses each input cell's own observed count sum.
No preprocessing is fitted on validation/test cells.

`prediction_task.py` exports paired training RNA/embedding arrays and separate
evaluation RNA targets. Evaluation files contain no query embeddings. Each
payload holds out whole doses and culture units within one drug and fits its
variable genes/PCA only on its own training rows. It verifies frozen-cache
identity/order and replays the saved PCA projection for predicted genes.

`download_file` preserves strict HTTP-range and whole-file SHA256 validation.
Public datasets that supply MD5 may explicitly pass `expected_sha256=None` and
`expected_md5=...`; providing both requires both to match. No checksum means
failure, and mismatching prefixes never become final files. Record a derived
SHA256 separately after publisher-MD5 verification; it is not a publisher signature.

`h5ad_audit.py` scans CSR/CSC storage in bounded blocks, including empty rows,
raw-count validity, index/pointer consistency and table dimensions. It summarizes
modern/legacy categorical and nullable metadata without interpreting missing
labels as controls. Candidate joint labels are descriptive, not proof of drug,
vehicle, dose-unit or replicate identity. Dense matrices need a separate scanner.
The Slurm entry requires the exact completed download record, independent exit,
publisher MD5 and observed SHA256 before opening the H5AD; no partials are read.
Nonnegative integer values are a representation check, not proof of raw-count
origin: `raw_count_provenance_verified` remains false pending source-history audit.

Download provenance version 2 fixes the execution commit before network work,
preferring the Slurm wrapper's `EMFM_JOB_SOURCE_COMMIT`. Earlier records used
HEAD at completion, which could change during a long download. Keep such legacy
records; revalidate the complete artifact in a new job before a strict source-
matched audit, rather than rewriting provenance or weakening the audit gate.

The optional curl task DNS cache accepts public IP addresses for direct HTTPS
only. It retains the original hostname/TLS checks, validates the exact returned
range, and does not change resolver configuration or enable insecure TLS.

sciplex3.py reads the GEO R-quoted table with explicit row-name/cell agreement,
joins the two original hash axes, checks the original catalog/dose/vehicle labels,
and restores the authors' >=5 hash-count/purity thresholds and rt_well exclusion.
Missing labels never become controls. It checks harmonized labels separately.
The 24h cohort is separate from 72h, with no RNA QC or train/test modeling here.
The large-screen nM dose mapping is independently supported by the original
[paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7289078/) plus the pinned author
dose-key source. This verification does not resolve sciPlex2 encoded units.

h5ad_rows.py reads explicitly selected unique cell rows and optional gene
columns directly from CSR HDF5. It preserves caller row/column order and values,
and bounds each input span by chunk_entries (except an indivisible larger row).
Scratch excludes the required selected output and its assembly copies; it never
loads the whole X/data or fits normalization/QC/features. Use source integrity
and biological-identity gates before real task preparation.

external_cohort.py selects source-verified 24h catalog/cell-line panels with
explicit vehicle/dose agreement and unique cell/row IDs. Human RNA diagnostics
canonicalize sparse storage on a copy. The primary rule retains all positive
human libraries after author hash QC; extra pilot RNA thresholds are recorded
as sensitivity flags, preserving potential treatment-related RNA changes.

Prepared external cohorts use schema_version 1 with an independently recorded
config SHA and exact artifact set. load_prepared_cohort requires the independent
Slurm exit, all hashes, positive human libraries, unique source row/cell axes and
explicit human gene identities before downstream encoding or task preparation.

state_input.py prepares explicit log1p(raw UMI) input for the pinned native SE
collator, without library normalization. Its raw/log heuristic can misread small
integer counts; the helper records that numerical diagnostic and verifies that
explicit log input satisfies the native log-branch bounds. Existing raw-input
results remain separate. The external encoder also records an input gene mask:
native-vocabulary mode actually restricts the input, whereas restricting output
genes alone does not establish equal model inputs.

external_prediction.py requires a full native cache with matching source,
config/loading/artifact hashes, independent exit and exact cell/gene axes. It
creates separate catalog/cell-line task IDs while preserving original drug and
unit identities in the source cohort. Eligibility uses per-dose replicate cell
counts before fitting; excluded cases are explicit. Outer and inner whole-dose
holdouts each fit their own training features/PCA. Payloads preserve global and
cohort rows, replicate labels and culture units; query embeddings are omitted.
prepare_external_prediction.py handles one outer/validation-dose pairing per
directory, so downstream trainers can reuse the same numerical implementation.
The optional cells-per-condition-replicate cap uses a deterministic seed/cell-ID
hash ordering, nested across budgets. It applies to training and inner validation;
outer evaluation keeps all eligible query cells. Eligibility is checked on the
original cohort before sampling. All methods consume identical saved payloads.

cellbench.py reads the pinned author RNA mixture CSV pairs, aligns metadata by
exact sample ID and retains the original gene axis and raw annotation strings.
It refuses ambiguous identities and noninteger count representations, reports
invalid fraction rows without imputation, and distinguishes standard ERCC spike
IDs from human ERCC gene symbols. The Slurm audit entry checks independent source
exit, full SHA256 and publisher Git blob hashes before caching arrays and a small
audit. It verifies count/fraction axes only: RNA-mass/read/cell proportion
calibration and predictive performance remain separate requirements.
Both explicit index headers and R CSVs that omit the index-header placeholder
are detected by exact first-row width. Every later row retains strict width;
the first sample/gene is never discarded to repair an apparent offset.

cellbench_task.py revalidates the independent cache exit and all artifacts, then
constructs whole-amount/whole-composition tasks from the pinned source design.
Pure references and equal-mixture calibration use other RNA input amounts;
skewed mixtures never enter training. Source 0.33 values are retained, and only
the verified equal-mixture IDs receive the explicit nominal 1/3 assumption.
reference_profiles pools pure training counts with a fixed positive pseudocount.
# Native CellBench representations

`cellbench_embedding` reads the byte-verified publisher symbol dictionary from
the pinned source ZIP with a restricted plain-dictionary unpickler. Exact Ensembl
mapping removes versions, drops ambiguous native candidates, and sums columns
sharing one native symbol. It takes no fraction labels. Saved column maps permit
an identical-input count baseline; representation caches require independent
successful job records, all artifact hashes, and exact sample order.
`independent_mixture` audits the separate GSE220605 study: exact bulk CSV axes,
original GEO SOFT sample titles/processing metadata, and the published XLSX cell
coordinates without evaluating formulas. It rejects nonfinite/negative values,
duplicate genes/samples and unmapped sample identities. Fractional bulk expression
is preserved and never silently recast as raw UMI counts or RNA-mass truth.
`scripts/audit_independent_mixture.py` runs all real-data parsing in Slurm after
source archive/member checksum checks; prediction requires a separate protocol.
`reference_validation_split` deterministically reserves a stratified SHA-256
subset of the existing training pure-reference wells for inner readout tuning.
It keeps at least three training and one validation pure well per source;
outer wells never enter this operation. The final fit can then reuse all
original training labels after selection, as specified by the protocol.
`independent_mixture.cell_number_truth` reads the exact original GSE220605
Composition sheet (column D primary cell-number target; flow/scRNA measurements
kept separately). `independent_sample_axes` enforces all 36 exact library names,
the explicit Thp1/THP1 alias, and six leave-whole-composition-out folds. Preparation
audits mixed Ensembl/symbol identities without guessing unknown identifiers.
`independent_task` checks the complete normalized cache and keeps all six outer
compositions separate. Generic pure-reference profiles and group-balanced
centered log-ratio source-yield calibration support six cell types. Calibration
labels must be positive known cell fractions and come only from training mixtures.
`independent_embedding` maps mixed original gene symbols/Ensembl IDs without
using fractions, retains exact native symbols, drops unknown/ambiguous mappings,
and sums shared native columns. It verifies completed native-cache provenance,
full artifact checksums and exact sample order before any readout comparison.
`native_tokens` creates input information controls from captured native token IDs
and actual quantized weights. It preserves zero-weight token presence/repetition
and separates the learned CLS token. Repeated gene tokens must have the same
weight. Original and recaptured native outputs are checked before attribution.
`adaptation_roles` defines the independent native adaptation control's fixed
training-only pure-library and whole-composition validation split. Its final
label budget remains all 18 pure references plus 15 permitted mixtures; the
original five-inner-composition kernel protocol remains a separate strong control.
`resource_parts.assemble_checked_parts` streams ordered SFTP parts into a new
temporary resource, checks each part and the complete publisher SHA256, and
publishes with an atomic link that refuses to overwrite an existing target.
Existing valid targets are fully reverified. Failures preserve all source parts
and existing formal files; only this call's temporary assembly file is removed.
Use `scripts/assemble_model_parts.py` in Slurm for real model assets.
`geneformer_inputs` verifies the pinned installed native code/dictionaries before
tokenizer construction. It converts exact symbols/versioned Ensembl IDs into
original Ensembl IDs, merges shared columns, keeps original library totals, and
records the native tokenizer's final vocabulary separately. Unresolved IDs are
reported, never guessed. `original_task_blocks` preserves every measured sample
and creates only the original training-pure reference pools; it exports no target
fractions to tokenizer metadata.
Resource assembly also accepts the explicit `.bin.sftp-partial` input suffix;
these staging files remain unadopted until all part and publisher hashes pass.
A whole resource may be a single temporary part with its publisher SHA. Source
staging files are preserved and no intermediate verified filename is assumed.
`original_mixture_tasks` exposes the unchanged eight CellBench and six independent
outer folds to author-core controls. It returns each count matrix, ordered
reference/calibration/query indices, target units and the original smoothing and
count-convergence settings. Query rows are excluded from references/calibration.
RNA mass targets and cell-number targets stay distinct; it does not change the
previous DWLS or representation entry points or construct missing omics data.

`hadaca3.audit_hadaca3(directory)` checks only the published bulk reference,
paired in-vitro halves and truth HDF5 files. It requires unique axes and exact
sets, explicitly records any within-half reordering, and reports missing values,
numeric ranges, fraction totals and cross-half duplicate samples/profiles.
It fits no parameters and never certifies raw-count provenance from integer
values. Output is a JSON-compatible audit; no benchmark is frozen by this step.
Real matrices and resource hashes are processed only in Slurm.

`clinical_blood_audit` calls the base-R resource inspector for immutable CSV/RDS
objects. It returns original object metadata, axis identifiers and numeric
summaries, then checks exact or partial sample joins without changing values.
Ambiguous/duplicate axes are reported, never guessed. Reference cell classes,
exact shared genes and observed fraction totals are recorded; donor grouping,
count provenance and biological class mapping remain explicitly uncertified.
Full original axes stay in inspection TSV artifacts, while the JSON report is
compact. Use the Slurm CLI for real resources; local fixtures are synthetic.
The inspector supports named label vectors and the explicit two-column
`sample/pure_cell_type` label table, preserving its sample column instead of
automatic data-frame row names. Label pairing requires unique, complete IDs
and nonmissing labels; this verifies sample alignment, not biological class
equivalence. Per-class sample counts are emitted only after alignment passes.

`morandini_metadata.audit_morandini_metadata(path, sample_ids)` reads the pinned
original Subject/GSM/SRR metadata. It accepts only complete unambiguous literal
joins, records repeated donors as groups, and reports original nested flow
totals without rescaling them. Matching donor identifiers does not certify flow
denominators or a model evaluation split. Prefix guessing is not performed.

`geneformer_embeddings` verifies independently successful native integration and complete label-free embedding caches. All artifacts are hashed; replay binds exact token-input config and publisher manifest. V1 mean and V2 mean/CLS views retain last and penultimate layers and original explicit row order, including interleaved reference pools. Incomplete, extra, nonfinite views or duplicate axes are rejected. This certifies representation integrity, not task accuracy.

`cross_platform.audit_platform_design(data, plan)` audits both original CellBench platforms and all four held amounts before shifted model evaluation. It records exact common gene support/hash, original fold eligibility and measured-well counts by RNA amount/composition, including unequal availability and matched per-group minima. It does not sample references, fit models or freeze a benchmark; shared RNA stocks remain technical replication.

`resource_parts.stage_verified_parts(source, destination, asset)` rehashes every available complete canonical part before copying into an independent cache. Original partial files remain untouched and missing; corrupt/symlinked inputs and different existing destination files are refused. It preserves the full canonical part manifest, uses atomic no-overwrite publication, and explicitly does not adopt the whole model. Complete assembly still requires all part hashes and the full publisher asset SHA.

`cross_platform.matched_platform_cases(data, original, protocol)` aligns exact sorted common genes and all original measured rows. It returns80 reference/calibration training cases, each with both complete original query platforms, plus every selected well ID. Five fixed SHA allocations match availability per platform/amount/composition, preserve empty groups and exclude all held-amount/skewed rows from training. The original pure-reference inner split is reused; this is a technical platform stress design, not biological replication.

`resource_budget.cancer_recovery_budget(plan, asset, free_bytes)` binds the single417,571,156-byte cancer publisher asset to an explicit durable recovery reservation. It includes a complete part cache plus assembled model,512MiB output/ZIP allowance,64MiB scratch and a4GiB remaining reserve. It rejects different assets, multiple simultaneous models, reduced allowances and insufficient actual space. This scoped recovery plan replaces a stale generic estimate only for this resource; all publisher SHA, Slurm and existing experiment guards remain unchanged.

`pseudomixture.select_pure_references` enforces explicit allowed pure rows and forbidden validation/query/calibration rows. `pseudomixture_batches` samples one permitted library per declared component, independent Dirichlet read shares and training-reference library totals, then generates integer multinomial counts. Every recipe retains source IDs and generating read shares; these are not nominal RNA/cell fractions or EM predictions. Batch size does not change the sequence. Missing components, duplicate IDs and invalid counts/specifications are rejected.

`pseudomixture_task.load_pseudomixture_task(dataset)` verifies original successful input caches and preserves all eight CellBench or six GSE220605 folds. Inner pure references, real calibration, original validation and outer queries remain disjoint; final fitting reunites only original training roles. This is a standard synthetic-supervision control, not a new biological dataset. Real generation remains Slurm-only.

`resource_http.download_missing_parts` fills only missing canonical parts from exact pinned publisher byte ranges, after checking every old formal part and full incoming prefix. Four-request waves are the maximum; any failed wave stops before starting more requests. Each fetched part must match complete size/SHA before exclusive publication; old partial prefixes remain unchanged. It certifies parts only, so full publisher-model assembly remains mandatory. `curl_chunk` permits an explicit bounded deadline/retry count while preserving its original defaults and exact Content-Range validation.

`resource_budget.bounded_output_reservation` is an opt-in fixed phase reservation for original raw-control reruns and raw/cancer evidence packages after actual loss of task RAM outputs. It retains at least4GiB plus the stricter absolute baseline-minus3GiB free-space floor, caps a single estimated payload at1GiB, and requires double estimated output plus64MiB scratch. Packagers also enforce the actual payload cap and existing double-size filesystem check. Defaults outside this explicit plan remain unchanged; this does not allow new environments, datasets or models.
The same fixed floor/cap now includes original8/6 native pseudo controls using the already declared V1/cancer assets. Their estimate includes both full generated-feature caches, all fixed-view heads, the inner-selected head copy, normalization and recipe overhead. Adding a kind does not increase the3GiB phase-growth limit or permit new resources.

`partial_gate_task.load_original_read_weights` accepts only the independently successful original GSE220605 author cache with exact config, protocol, source, artifact SHA and six-fold role identities. Every one of the18 mixed libraries occurs exactly once as an original query, allowing its label-free read weights to be reused in permitted calibration folds under the same pure reference. Original full-calibration predictions remain a replay control; cached nominal fractions are not consumed by the partial-label fitter. The fixed small screen has a16MiB payload estimate under the unchanged durable phase floor/caps; it introduces no model or dataset allowance.

`resource_budget.original316_recovery_budget` scopes one original1,265,455,076-byte publisher model to a single incoming/formal inode,256MiB native artifact/package allowance and64MiB scratch above4GiB. Any prefix subtraction requires independent successful full-prefix SHA verification by the caller; size alone is insufficient. A full part cache plus assembled copy is forbidden under this plan. It authorizes no new environment, dataset or adaptation checkpoint and changes neither existing cancer recovery nor previous phase/default guards. Exact full publisher adoption and native author replay remain mandatory.

`clinical_flow.audit_original_flow_link` compares every processed flow observable to its explicitly mapped original percentage divided by100 under literal GSM/unique Subject linkage. It never normalizes a sample vector or certifies unknown gate denominators, complete cell coverage or leaf fractions. Numeric differences remain a failed gate with per-field diagnostics; invalid/missing/duplicate axes or original values refuse. `prospective_donor_roles` hashes original subjects into fixed outer folds and confines every inner split to its selected training-label budget. Actual data linkage uses Slurm; local tests are synthetic.

`clinical_flow_inputs.read_count_export` preserves literal gene/sample IDs and exact nonnegative integer counts. `assemble_clinical_inputs` requires original159 RNA/114 reference axes, exact156 paired IDs, original six reference-class counts and previously frozen subject roles. It returns sparse paired RNA/reference counts, eight unnormalized measured targets, and a positive class signature built only from external reference profiles on shared genes. Targets cannot affect reference features; the resulting EM features are not certified clinical leaf proportions.

`clinical_native.clinical_native_blocks(plan)` verifies the exact independently successful original clinical count cache and protocol, then returns three label-free blocks: measured RNA, individual external references and class-pooled raw reference counts. Reference IDs are explicitly namespaced and all original class/sample counts are enforced. Observed assay targets and subject metadata are never loaded into model inputs. Gene/sample identities and distinct row kinds are retained; common-gene restriction is not imposed on native model vocabulary preprocessing.

`clinical_native.align_clinical_state_blocks` applies the already verified State symbol rules to each clinical block and merges the exact native symbol union, preserving every source ID/kind and row count. `reference_feature_spaces` retains every raw native view plus cosine features against individual-reference class means, separately encoded raw-count pools, and raw coordinates with reference cosines. These are standard controls granting FMs the same external class information as count EM, not a new method; cosines are not probabilities. Target arrays never enter this interface. Zero norms are finite and explicitly counted; source row order is immaterial and missing/extra references refuse.
