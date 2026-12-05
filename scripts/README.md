# Research entry points

`fetch_sciplex2_sources.py` downloads small primary-source files and records
their URLs, commit, byte lengths, and locally observed SHA-256 hashes. It does
not download or execute arbitrary repository scripts. Files are research
inputs under the ignored `data/sciplex2/sources/` directory.

Remote training, inference, preprocessing and evaluation entry points must be
submitted through Slurm. Downloads and short metadata diagnostics are light
management operations under the project instructions.

`check_publish_history.py` checks both the current tree and all history
reachable from the branch to be published. It rejects tracked generated
artifacts and every blob at or above 10 MiB; a new ignore rule does not remove
an already committed blob from history.

`bootstrap_cpu_env.sh` creates only this task's venv, verifies bootstrap wheels,
and installs pinned binary dependencies without requiring system ensurepip.
`slurm_cpu.sh` executes Python entry points under the scheduler. The exploratory
`benchmark_sciplex2.py` compares empirical distributions and EM mixtures on
whole-dose holdouts; it labels results as statistical baselines without FM claims.

`download_sciplex2.py` requests verified HTTP ranges and resumes its `.partial`
prefix after an interruption. Only a full reference-hash match creates the final
H5AD. It uses the explicit task proxy through curl when run on the login node.

The benchmark now also writes per-initialization `*.fits.json` records and
selected `*.parameters.npz` snapshots. Fit time excludes artifact writing, which
is separately reported. Centered SW1 is a shape diagnostic alongside, not a
replacement for, the original SW1 and mean errors. New runs use new run IDs so
the original pilot remains intact.

`probe_fm_resources.py` must run under Slurm. It uses at most four concurrent
bounded public-resource requests, reads only 1024 bytes per response and saves
availability metadata under ignored logs. Success of the script is not proof
that every resource is accessible, that weights downloaded, or that a model ran.

`bootstrap_fm_python.py` validates the pinned public uv wheel, extracts only a
task-local Linux executable, and prepares managed Python 3.12 under `cache/`.
It then uses that interpreter's `python -m venv` to create `.venv-fm`, refuses
to overwrite an existing environment, and records actual Python/pip versions.
It must run in Slurm and does not install model dependencies. Global links,
shell profiles and the existing CPU environment are not modified.
The bootstrap wheel uses the shared exact-range downloader in 1 MiB chunks;
an interrupted prefix is retained and only a whole-file publisher-hash match
permits extraction. Curl ignores implicit configuration and bounds each body.

`download_model_assets.py` fetches only the explicitly pinned files in its
manifest. Mirror transport is separate from publisher revision/hash provenance;
all full hashes must match before a completion record is written. It runs in
Slurm and writes only under this task's ignored `models/` directory. This is an
integrity step, not a model loading or inference check.

`install_fm_runtime.py` requires the completed Python bootstrap record, installs
the pinned CUDA Torch and minimal SE runtime into that existing venv, retrieves
the fixed official State source archive, and writes freeze/version records only
after `pip check`. `slurm_fm.sh` allocates one GPU and uses the FM environment;
`smoke_fm_cuda.py` separately verifies actual BF16 GEMM/attention kernels. No
kernel smoke result should be presented as pretrained-model performance.

`encode_sciplex2_state.py` runs the native frozen SE encoder in a single-GPU
allocation, first checking the audited count-file hash and exact cell identity.
It applies the same QC as the statistical benchmark, uses exact gene symbols,
checks native batch row order, and exports finite embeddings plus original row
indices/IDs. Use `--max-cells 32` for the initial integration smoke. Full observed
cell embeddings are later training targets/evaluation artifacts; held-out target
cell embeddings must never be supplied as inputs to a perturbation predictor.

`benchmark_sciplex2.py --include-shared-states` explicitly adds stable-state
proportion models with diagonal/full covariance for each requested K. The
original nine methods and defaults remain available, and all models use the
same training-only representation and held-out conditions. This extension is
exploratory and refuses dose extrapolation. Artifact export records its distinct
model family/parameters; selection remains training likelihood only.

`probe_package_mirrors.py` compares two documented package mirrors using one
approximately 10MB publisher-pinned CUDA wheel. Each route has a bounded index
read and download timeout; only a complete PyPI hash match validates the file.
It runs in Slurm, does not install packages, and writes per-route outcomes so
a successful probe process cannot be mistaken for success of every mirror.

`audit_state_transition.py` validates the pinned ST assets and reads the
checkpoint using CPU placement and `weights_only=True`. It records every tensor
shape and the saved dimensions without instantiating the model or executing
stored objects. Run it through a CPU Slurm allocation using `.venv-fm/bin/python`;
its output is a contract audit, not a prediction result.

`install_fm_runtime.py --profile st` adds the pinned Transformers dependency to
the existing SE environment. `smoke_state_transition.py` then checks the full
native ST checkpoint with strict tensor loading, synthetic forward shapes and
finite nonzero backbone gradients in a single-GPU allocation. Its categorical
inputs and gene head remain unchanged; this smoke is not a task-adapted model.

`prepare_sciplex2_prediction.py` checks the audited count hash and complete
embedding cache, then exports nested inner/outer dose splits. The inner dose 5
is reserved for training-budget selection. Separate representations are fitted
on inner and outer training rows; query embeddings are never exported. Use
expected width 2058 for released ST inputs; 1034 is only for an explicit SE-100M
readout experiment, not an interchangeable input to the released ST.

`train_sciplex2_state_dose.py` performs nested fine-tuning and exports restored-
checkpoint RNA samples. It reads inner validation targets and outer training
data, never outer target RNA. New head definitions, all validation curves and
training/search/artifact timings are retained. `--integration-smoke` labels a
short pipeline check. `evaluate_state_dose.py` runs final metrics separately in
the CPU environment and refuses these smoke outputs as model comparisons.

`benchmark_nested_statistics.py` uses the same nested payloads while skipping
all embedding arrays. It selects mixture size/model family only on inner dose 5,
then refits on outer training rows before opening outer evaluation targets.
It retains all validation candidates, empirical controls and a direct-optimizer
comparison at the polynomial EM's selected component count. Run it in CPU Slurm;
search, fit and prediction/evaluation costs are recorded separately.

`audit_state_task_metadata.py` verifies all publisher-pinned metadata digests
before reading perturbation labels and variable dimensions. NumPy string keys
use a narrowly scoped weights-only reader; candidate label matches are reported
as leads, not verified chemical/dose identity mappings.

`train_sciplex2_state_dose.py --drugs Dex --condition-initialization published-drug-mean`
retains the verified native Dexamethasone/control identity vectors in its initial
condition projection, without matching numerical dose units. The default zero
initialization and its feature width remain unchanged; both variants use the
same inner-validation search, full backbone training and strict checkpoint replay.

`diagnose_state_predictions.py` runs in CPU Slurm after independent evaluation.
It diagnoses PCA covariance, effective rank and gene zero patterns without
changing predictions. Observation-level dispersion does not separate biological
heterogeneity from count-measurement noise; this is a failure-analysis endpoint.

`calibrate_state_variance.py` loads a completed task checkpoint in single-GPU
Slurm, samples all observed training conditions, fits a global trace scale in
the saved training PCA space and transforms the original query forecasts about
their own means. It never opens query targets. Save to a separate run and use
the independent CPU evaluator. This fixed post-processing control differs from
`train_sciplex2_state_dose.py --variance-calibration training-trace`, which also
selects training budgets on calibrated inner-validation forecasts. Both retain
all source provenance, calibration conditions, negative-value fraction and costs.

`download_validation_data.py --dataset sciplex3_13350497` downloads the exact
Zenodo version selected in the external-validation manifest through CPU Slurm.
It resumes strict ranges, verifies publisher MD5 before naming the final file,
and records an observed SHA256 plus source/version/exit provenance. This only
establishes file integrity; matrix, QC and biological identity need separate audits.

`--transport scverse` explicitly selects the registered official mirror after
compute-node route verification. It retains the fixed publisher length/MD5;
other dataset versions cannot silently inherit that transport. The default
remains the publisher URL, and all complete-file checks still apply.

`audit_validation_h5ad.py` checks the exact downloaded version, independent job
exit and complete publisher MD5/SHA before a bounded CSR/CSC scan. It reports
count-storage validity, observation/feature dimensions, identifiers and candidate
metadata groups. Completion is an audit result, not automatic author-QC,
biological identity or training readiness. Run it in CPU Slurm after download.

CPU/FM wrappers export `EMFM_JOB_SOURCE_COMMIT` from their captured start commit.
New download records use provenance version 2 and explicitly identify reuse of
an existing full artifact. For a legacy download still running while code is
pulled, queue a separate successful full-file revalidation and make the audit
depend on that record; the original history is retained.

For verified transient DNS failures on the registered scverse route, the external
downloader accepts repeated --resolve-address plus --resolve-source describing the
current lookup and time. This explicit per-process curl --resolve cache keeps the
original HTTPS URL and certificate verification. It has no default IP, changes no
system DNS, and never replaces range or whole-file integrity checks.

download_source_assets.py obtains the six fixed assets in
configs/sciplex3-source-assets.json under Slurm, including the original GEO
pData. Exact reference bytes/lengths are checked; these observed SHA values are
not independent publisher signatures. It saves execution and immutable manifest
provenance, supports an explicit GEO task DNS cache, and does no biological join.

audit_sciplex3_metadata.py requires successful fixed-matrix and source-asset
records plus their independent exits. It rechecks actual reference bytes, streams
the original gzip to EOF (including its checksum), requires every matrix cell ID
to match exactly once, and reports all label conflicts/exclusions. The 24h cohort
contains only matched, source-verified, hash-QC-passing, label-consistent rows.
It makes no RNA-QC, independent-replicate, prediction or causal claim.

Source asset records mark existing_complete_file_revalidated per file when an
already complete artifact (including a verified SFTP copy) is reused. The
reference URL does not claim the bytes were transferred by that route.

Source acquisition accepts --chunk-mib 1/2/4/8 (default 4). Choose a chunk that
can complete within the measured transfer timeout; smaller verified ranges can
accumulate on slow links while full-file reference validation stays mandatory.

audit_validation_genes.py checks an independently completed matrix audit and
current full SHA, inventories Ensembl species prefixes, and verifies five fixed
row extractions against separate raw HDF reads. An explicit human-column read
must also match the full-row subset. It reports per-row UMI totals and annotation
agreement; those few rows are not population coverage or biological QC results.

prepare_sciplex3_cohort.py verifies a completed original-metadata audit, its
independent exit and exact cohort/matrix bytes, selects the predefined catalog
panel, and extracts only human gene columns through bounded CSR reads. It
exports counts.npz, genes.npz, source-linked cohort rows and RNA-QC diagnostics,
with full artifact hashes. It does no learned preprocessing or model fitting.

encode_validation_cohort_state.py applies the same publisher-verified native
SE-600M encoder to a complete external cohort without changing its weights.
It exports 2058-dimensional embeddings with raw H5AD rows/cell IDs and an exact
vocabulary mask, reports cohort UMI coverage by cell line, and measures GPU
cost. --max-cells marks integration-only caches, which cannot be task baselines.
Run a small Slurm smoke before the full cache, both with exactly one GPU.
# CellBench native representation comparison

Under `slurm_fm.sh`, `encode_cellbench_state.py --run-id NAME` uses the strict
native SE loader and input representation, producing all measured-well embeddings
and fold-specific pooled pure-reference embeddings. No query proportion enters
encoding. Under `slurm_cpu.sh`, `run_cellbench_representations.py
--representation-cache runs/deconvolution/NAME --run-id READOUT` uses the frozen
eight folds, both reference constructions, two reference solvers and matched
supervised ridge. `run_cellbench_counts.py --representation-cache ...` reruns
the existing statistics on exactly the encoder-visible aggregated gene counts.
SE-100M uses its own `--model-dir` and `--asset-manifest`; it is a size control
within one model family. The full encoding cache cost is shared across folds.
`sftp_server_gate.sh` is the remote command for native Windows OpenSSH SFTP:
`sftp -o ClearAllForwardings=yes -s "/bin/bash /home/xmz/projects/em-bio/scripts/sftp_server_gate.sh" Guqq2`.
It verifies the existing loopback proxy and pulls the task repository before
starting the system SFTP server. Diagnostics go to stderr; stdout is protocol
only. Transfer to a separate partial file, verify any resumed prefix first, and
check the complete publisher checksum before adopting the final filename.
`install_geneformer_runtime.py --network-mode direct` selects a process-only
direct route after probing the actual package page. The default remains
`loopback-socks`. Both keep full asset, bootstrap and State-environment integrity
checks; a package-index root HEAD response does not decide package reachability.
`run_cellbench_counts.py --include-squarem` adds the separately frozen standard
accelerated-EM control from `configs/cellbench-count-optimization-v1.json` while
retaining the original model, all solvers, calibration and supervised baseline.
For an isolated accelerated-EM pipeline cost, add `--squarem-only` together with
`--include-squarem`. It retains the same eight folds/references/calibration and
data integrity checks, omits unrelated optimizers and supervised readouts, and
reports time from entry plus Linux process RSS. Complete comparisons remain
the default. Cached FM readout and native cache construction are separate costs.
`run_cellbench_strong_readouts.py --representation-cache ... --run-id NAME`
uses the post-pilot `configs/cellbench-strong-readout-v1.json`: native cell-only,
full and auxiliary-dataset features, centered linear/RBF readouts, and matched
all-human/native-vocabulary raw-expression controls. A fixed subset of training
pure references supplements balanced inner validation. It selects only on that
inner validation, refits every original training label, and verifies checkpoint
replay. Existing eight outer folds and pilot outputs remain separate.
Add --report-native-parts to the stronger readout entry to report each fixed
cell/full/dataset subspace after selecting its own kernel parameters only on
inner validation. The joint-selected and raw baselines remain; all six outputs
are evaluated without outer-score selection. Candidate-selection cost is shared
and must not be added across these diagnostic controls.
retire_integration_cache.py defaults to a Slurm-only audit plan for six explicitly
named, completed, replay-verified integration-smoke-only checkpoints of at most
two steps, plus the verified Torch wheel after successful isolated runtime
installation. It does not target scientific checkpoints or other artifacts.
--apply-plan requires the exact audited task-local plan and revalidates the
entire path/content/provenance set before unlinking any regular file. It preserves
configs, predictions, logs and an explicit retirement ledger and checks both
installed environments. Retired smoke checkpoints can be regenerated by their
recorded integration jobs; their original binary hashes remain in the ledger.
`install_geneformer_native.py --run-id NAME` verifies the pinned publisher source
archive and every member before installing unchanged source, offline and without
dependency resolution, only in `.venv-gf`. It checks installed Python/dictionary
bytes, native imports, and the unchanged State environment fingerprint. Use a
Slurm CPU job; this is package validation, not a model prediction result.
`prepare_independent_mixture.py --run-id NAME` runs only in Slurm, checks the
independent source audit and every artifact, preserves original truth measurement
types, prepares six composition-held-out folds, and audits exact gene identities.
It produces no prediction scores; freeze the comparison after inspecting units
and ID coverage.
`audit_cellbench_rounding.py --run-id NAME` verifies completed eight-fold
predictions and audits shared nominal-label rounding across the original count
and native fixed/readout controls. Run in Slurm; it performs no new fitting.
`run_independent_counts.py --run-id NAME` applies the frozen six-source protocol:
count EM/SQUAREM/direct-MLE/NNLS, training-only cell-yield calibration, raw nested
linear/RBF readouts and simple baselines, with all six held compositions retained.
`encode_independent_state.py` caches the strict native State model outputs for
36 measured bulk libraries and six pure reference pools. It uses the unambiguous
raw-input branch, reports token capacity, and stores label-free mixed gene-ID
alignment for common-count controls. `run_independent_representations.py` applies
the frozen five-inner-composition kernel grid to every fixed native subspace and
both raw feature supports; all saved readouts are replayed before completion.
The State encoding scripts accept `--save-native-inputs` in separate run IDs.
The strong/readout scripts accept `--native-input-features` plus the original
`--reference-representation-cache`. They verify native replay within declared
BF16 tolerance and add the same nested kernel control on the actual token-weight
and presence bags plus separate CLS weight. No raw counts, omitted genes or
library-depth feature is supplied to this control. It is a post-pilot diagnostic,
not a new primary method or an assertion that encoding must lose information.
`check_native_lowrank.py` performs only two GPU adaptation steps on permitted
training rows from one fold. It verifies native token replay, finite gradients,
unchanged frozen weights and adapter-only checkpoint replay. Its explicit
integration-smoke-only scope excludes it from scientific model comparisons.
`run_native_proportion_adaptation.py` follows the frozen finite-budget protocol,
requires a successful exact-input GPU integration record, retains zero-step
adaptation as an inner-selected candidate, refits on the original final labels,
and verifies adapter-only checkpoint replay on every original outer fold.
`run_independent_counts.py --squarem-only` isolates the accelerated-EM cold
pipeline without changing its six-fold references/calibration/predictions. It
skips other optimizers and supervised HPO, records full main-entry wall time and
Linux process RSS, and retains the default complete 66-row comparison separately.
The v2 native adaptation protocol addresses the v1 inner-optimization saturation:
train unprojected linear-score MSE and project only at prediction, with smaller
independent head/adapter rates. `--inner-only --first-fold-only` records only
training/validation diagnostics and produces no fitted query predictions or outer
metrics. This diagnostic never counts as a completed scientific comparison.
`run_author_dwls.py` evaluates pinned, unchanged author Python DWLS functions on
the exact original tasks, with both pooled-smoothed and mean-library-CPM pure
references and all raw/calibrated outcomes. It validates the small source archive
first; use Slurm CPU jobs. This is not a claim of reproducing the original R package.
The optional publisher-function test needs the manifest-pinned source archive;
ordinary synthetic signature tests remain offline and independent of that cache.
`assemble_model_parts.py --parts-directory ... --model-dir ... --asset-manifest
... --run-id ...` verifies small publisher metadata and assembles all SFTP model
parts against both part hashes and the full publisher SHA256. Run through Slurm
CPU; resource adoption does not count as model inference or a comparison result.
`prepare_geneformer_inputs.py --dataset cellbench|gse220605 --model-version V1|V2
--run-id NAME` runs the fixed original Geneformer tokenizer and saves all exact
sample IDs, pure-reference pool IDs, native vocabulary mapping and token datasets.
Run with `sbatch scripts/slurm_gf.sh ...` in the existing isolated `.venv-gf`;
this wrapper requests CPU by default and writes durable exit/source records.
Tokenization is preparation, not model inference or a scientific comparison.
`check_geneformer_native.py --input-dir ... --model-dir ... --asset-manifest ...
--run-id ...` validates complete published assets, strict retained tensors and
two unsupervised native input rows against the author's original loader and
extractor at tolerance 1e-4. Submit with `sbatch --gpus=1 scripts/slurm_gf.sh ...`.
Keep this integration gate separate from full cache construction and evaluation.
`run_calibration_budget.py --representation-cache ... --count-anchor ...
--readout-anchor ... --run-id ...` evaluates all fixed calibration allocations
under matched label budgets, retaining every outer fold and original parent
hyperparameter grid. Original 15-label count and native/raw predictions must
reproduce before completion. Selected native checkpoints are saved/replayed;
other fixed-space predictions and full selection recipes are preserved.
Run via Slurm CPU; allocation seeds are not biological confidence intervals.
For unadopted SFTP staging files use `assemble_model_parts.py --incoming-parts`.
The same per-part and complete publisher checks apply before formal publication;
the flag changes only the accepted temporary input filename suffix.
`emixed_rna_core.R` is a base-R caller for the exact external author source.
Use it through `emfm.models.author_emixed.author_emixed_rna`, which checks source
integrity and input shapes before execution. Its eight positional arguments are
source file, counts TSV (samples by genes), profiles TSV (genes by components),
cell-size TSV, output TSV, iteration limit, stopping tolerance and neutral DNAm
compatibility beta. No query labels are accepted. Synthetic native-R checks may
run locally; all real biological inputs must run through Slurm. It bypasses the
package's DNAm preprocessing wrapper for RNA-only comparisons and must be named
as an author-core control, not an exact reproduction of the full paper pipeline.
`run_author_emixed.py` evaluates all original eight or six folds, preserving
reference profiles and training-only yield calibration. It records the unmodified
R core's default 500-iteration/1e-4 output and same-information external paper
correction, alongside a converged control for the same multinomial likelihood.
Identical signature/expression/sample raw fits are reused without sharing labels.
Supply an explicitly verified Linux `--rscript` path and the exact pinned source
archive in `cache/foundation-source-archives`; real runs require Slurm. Example:
`sbatch --cpus-per-task=2 --mem=8G --time=03:00:00 scripts/slurm_cpu.sh scripts/run_author_emixed.py --dataset gse220605 --run-id gse220605_author_emixed_v1 --rscript /home/xmz/projects/em-bio/.venv-emixed-r/bin/Rscript`.
The example runtime path must exist before submission; its environment is not
implicitly installed. This is a matched RNA author-core control, not a claim that
the complete EMixed multi-omics paper has been reproduced.
`package_emixed_core.py` verifies the complete publisher source ZIP, then writes
only its unchanged R core into a deterministic stored ZIP. Run with
`PYTHONPATH=src python scripts/package_emixed_core.py`; defaults use the ignored
`cache/emixed-audit` source/output directory and the pinned EMixed manifest.
The printed descriptor belongs in the source manifest; generated source ZIPs
stay out of Git. Uploads still require SFTP temporary files and full SHA before
adoption. This changes transport size, not source code or numerical behavior.

`install_emixed_r.py` uses the pinned Ubuntu 22.04 package sizes/SHA-256 in
`configs/emixed-r-runtime-v1.json`. Submit with
`sbatch --cpus-per-task=2 --mem=2G --time=00:15:00 scripts/slurm_cpu.sh scripts/install_emixed_r.py`.
It verifies each actual compute-node download over an explicit direct route,
retains the 8 GiB disk floor, creates `.venv-emixed-r` with Python venv
(`--without-pip`; no Python packages are installed in it), extracts
without root, and relocates only private R configuration/launchers. It refuses
an existing environment. Native library resolution, R 4.1.2 matrix algebra and
an unchanged EMixed synthetic oracle must pass before `completed.json` appears.
Then use the absolute `.venv-emixed-r/bin/Rscript` path for real benchmarks.
This is a headless base-R environment; no system apt/CRAN installation occurs.

`audit_hadaca3.py` verifies the six pinned Zenodo resources with both publisher
MD5 and SHA-256 before checking bulk axes, within-half pairing and numeric units.
Submit with `sbatch --cpus-per-task=2 --mem=4G --time=01:00:00 scripts/slurm_cpu.sh scripts/audit_hadaca3.py`.
Its actual resource requests explicitly test the compute-node direct route;
it does not assume the login node's loopback proxy works there. Original halves
remain separate. The output is `runs/data-audits/<run-id>/audit.json` plus a
hashed completion record, and is not a biological prediction or proof of count
units. Duplicate axes are rejected; missing numerical values are reported.
An explicit `--network-mode loopback-socks` first checks the proxy end to end
inside the computation job, then verifies each real resource range and complete
checksum. Failure of either route stops acquisition; it does not change data.

`audit_clinical_blood.py --rscript /home/xmz/projects/em-bio/.venv-emixed-r/bin/Rscript --run-id clinical_blood_audit_v1`
verifies the eight pinned Figshare resources and invokes
`inspect_clinical_resource.R` with base R. Submit through `scripts/slurm_cpu.sh`
with 2 CPUs, 4G RAM and a one-hour limit. Direct networking is explicit; optional
`--network-mode loopback-socks` first probes the actual compute-node proxy.
Existing complete resources are reverified. Original matrices are not
normalized or fitted; all axes and numeric summaries remain in hashed output
artifacts. Sample-axis ambiguity, absent classes and unverified donor grouping
prevent treating the inspection as a frozen benchmark.
Optional `--original-metadata-manifest configs/morandini-original-source-v1.json`
adds the pinned original subject/accession and nested-gating audit. It verifies
the additional metadata bytes, performs literal identifier joins and records
the source hash separately. The original eight-resource scope is unchanged;
matching metadata never silently normalizes the FACS targets.
The base-R inspector also accepts the original explicit `sample/pure_cell_type`
label table; unknown schemas remain unsupported. Table order and sample IDs
are retained, and missing/duplicate IDs cannot certify reference alignment.
`--shared-memory-output` writes the complete same audit into a private,
owner/repository-checked `/dev/shm/em-bio-<uid>-clinical/<run-id>` directory.
This preserves persistent disk scratch. Record the actual output path from
`config.json`/submission, retrieve every artifact with full SHA before scientific
adoption, and then remove only that exact task-owned run. Source matrices stay
unchanged in task data; no existing output is overwritten.

`run_partial_gate_screen.py --run-id <unique-id>` is a Slurm-only CPU feasibility screen under `configs/partial-gate-screen-v1.json`. It preserves all original six GSE220605 folds, verifies cached native/converged read weights and replays the original full-supervision calibration before fitting any fixed partial-label panel. Both existing solvers see only declared observed training ratios; full query labels score predictions after fitting. It saves observed labels, gains, predictions and144 score rows. A failed fold remains explicit and prevents that method's six-fold aggregate; the controller never averages only successful folds. Timings exclude original count/reference fitting, and training-recipe aggregates do not certify real FACS measurements or foundation-model superiority under partial supervision.

`bundle_partial_gate_evidence.py --submission-receipt <screen-receipt> --run-id <unique-id>` packages the entire successful screen plus its verified original read-cache evidence in Slurm. The existing fixed durable phase floor, maximum payload and double-size scratch check remain enforced. Full archive/member SHA must pass after SFTP before any outcome is adopted.

`prune_assembled_parts.py --plan configs/redundant-cancer-parts-v1.json --backup-proof-json <verified-local-proof> --run-id <unique-id>` rehashes the retained formal publisher model and all selected canonical transport parts in Slurm. Each exact cache directory requires its own durable preflight before unlink. The original model, manifests, unfinished prefixes and scientific results remain. Its completion records bytes actually removed; existing files outside the named verified part list are never swept.

`check_original316_incoming.py --expected-prefix-size <bytes> --expected-prefix-sha256 <local-prefix-sha> --run-id <unique-id>` runs only in Slurm. It verifies the entire existing incoming prefix against the exact local publisher prefix plus all installed publisher metadata before allowing verified-prefix budget subtraction. `--adopt` requires complete original316 size/publisher SHA and publishes by exclusive hard link plus incoming-name removal, retaining a single inode. No model loading or biological inference occurs. Independent successful exit/config/prefix records are required before native SFTP `reput` or subsequent author-loader validation; an existing unrelated formal file is never overwritten.

`audit_clinical_flow.py --rscript <base-Rscript> --run-id <unique-id>` runs only in Slurm with `configs/clinical-flow-observables-v1.json`. It rehashes the five pinned existing resources, uses the small immutable RDS-to-TSV exporter in a subprocess pipe and compares all156x8 original assay entries to metadata percentages/100. It freezes six donor folds and within-budget inner roles only after complete target identity succeeds. A numerically failed gate remains explicitly false and emits no frozen roles; no model is fitted. Output is limited to1MiB above the existing absolute free-space floor; original matrices and metadata are unchanged.

`bundle_native_pseudo_replay.py --submission-receipt <single-original-task-receipt> --run-id <unique-id>` runs in Slurm after the complete6/8 native producer succeeds. It verifies all source artifacts and includes every fixed/selected head, prediction, truth, recipe, training/count/token digest plus measured/native parent evidence. Two generated training feature caches per fold remain unchanged on server and are explicitly indexed; the transfer is a compact deployment replay package rather than a full training-file backup. All archive/member SHA and unchanged output-floor/double-payload gates apply. Completing one dataset does not complete the other original dataset.

`encode_geneformer.py --input-dir <native-input> --model-dir <publisher-model> --asset-manifest <pinned-assets> --integration-dir <successful-native-integration> --run-id <unique-id>` runs via `scripts/slurm_gf.sh` with one allocated GPU. Same-input native replay must independently succeed first. It encodes every measured row and pure pool with fixed native last/penultimate mean (plus V2 CLS) views, preserves explicit axes, verifies replay rows at1e-4 and records synchronized GPU time, peak allocation and full artifact hashes. Batch size defaults to4. No labels, task fitting or accuracy claims are involved.

`run_geneformer_readouts.py --representation-cache <successful-native-encoding> --run-id <unique-id>` runs via CPU Slurm. It binds original task/cache hashes, preserves all six independent mixture folds or eight CellBench platform/amount folds, matches measured IDs around interleaved pools and uses the same linear/RBF grids and inner label splits as strong State readouts. Native layer/pooling and concatenated-view selection uses inner validation only. Every fitted checkpoint is replayed and hashed; fixed-view and selected-view results remain separate. This frozen control does not substitute for task fine-tuning or clinical validation.

`audit_cross_platform_design.py --run-id <unique-id>` runs via `scripts/slurm_cpu.sh` and verifies the original CellBench protocol/cache before auditing all source/amount/composition roles and exact shared human gene support. Its JSON output is design evidence only, with complete source/config/artifact hashes; no shifted predictions or model choices are made.

`stage_model_parts.py --source-directory <old-parts> --destination-directory <reserved-task-parts> --asset-manifest <pinned-assets> --run-id <unique-id>` runs via CPU Slurm. It requires pre-reserved destination space for all parts, the full model and64MiB scratch, rehashes/copies complete old parts without changing the source, and records missing indices and copied byte counts. Whole-model adoption and inference remain separate gates.

`run_platform_shift.py --family <classical|state-se600m|state-se100m|geneformer-v1|geneformer-cancer104m> --run-id <unique-id>` runs via CPU Slurm under the fixed platform-shift protocol. It requires the original counts/cache and independently successful pre-fit design audit, then runs all80 matched reference/calibration cases and160 target folds. Classical count fits are shared across calibration choices (40 reference fits), with all raw/calibrated EM/NNLS, uniform and strong raw-expression heads retained. Native families use their declared successful full caches, original inputs and identical training/selection labels; all fixed views and inner selection are saved. Compact heads replay from exact source rows, every artifact is hashed, existing outputs are refused and the original8GiB persistent reserve remains enforced.
Optional `--shared-memory-output` reserves a private `/dev/shm/em-bio-<uid>-platform-shift/<run-id>` when persistent scratch is unavailable, checks the actual RAM-filesystem space and records the node/path/volatile status. Submit on the accessible fixed node; retrieve every artifact before adoption or cleanup. The default persistent reserve is unchanged.

`bundle_platform_evidence.py --submission-receipt <four-family-receipt> --run-id <unique-id> [--shared-memory-output]` runs in CPU Slurm after all source jobs succeed on their recorded node. It validates all four complete80/160 runs, source commits/config hashes and every artifact, creates an exclusive opaque archive/internal manifest and records the archive size/SHA. RAM output uses the separate task-owned `evidence` category; the default persistent path retains8GiB plus package scratch. The resulting archive and every member must pass SFTP-side SHA before scientific adoption.

`summarize_platform_shift.py --evidence-directory <fully-adopted-members> --bundle <complete-zip> --bundle-metadata <verified-bundle-json> --output <new-json>` may run locally after full SFTP adoption. It rehashes the complete opaque ZIP and every member, checks the internal manifest and independently successful full source jobs, and reads scalar JSON scores/diagnostics only. It does not open count, prediction or embedding arrays. Output retains all four match conditions, both directions, fixed views, allocation sensitivity and convergence diagnostics, without biological confidence intervals or altered prediction selection.

`run_raw_pseudomixtures.py --dataset <cellbench|gse220605> --run-id <unique-id> --device cuda [--shared-memory-output]` runs all original eight/six folds through Slurm with at most one allocated GPU. It generates training-pure-only read mixtures, selects a standard MLP using real inner calibration and validation, then regenerates/refits on final permitted references and calibrates with final real training mixtures. Recipes, count digests, selections, full heads, replay and all query predictions are hashed. Persistent output keeps the default8GiB reserve; explicit private RAM output checks actual space and must be completely retrieved before adoption. This raw-expression control does not stand in for native foundation-model pseudo adaptation.

`bundle_pseudomixture_evidence.py --submission-receipt <two-dataset-receipt> --run-id <unique-id> [--shared-memory-output]` verifies and packages both full original8/6 raw-control runs in CPU Slurm. Source, protocol and independent terminal records must agree before copying any opaque artifact; full package/member SHA and source manifest are retained for SFTP adoption. It reuses the existing platform-package writer without changing its source-scope gates.

`recover_cancer_parts_http.py --run-id <unique-id> [--workers 1|2|4]` runs only in CPU Slurm, under the exact published durable cancer-resource budget. It validates the actual compute-job SOCKS path; the default is one40s/no-retry official range at a time, capped at256KiB/s per request after observed Vlab closes during four-way traffic. This is a conservative transport experiment, not a proven failure diagnosis. Complete checked parts are published without overwriting old formal or partial files. Stop the SFTP uploader before this writer starts. Any failed wave stops; successful parts remain resumable. All200 parts and final publisher SHA are still required by `assemble_model_parts.py` before inference.

`bundle_cancer_evidence.py --submission-receipt <complete-native-receipt> --run-id <unique-id> [--shared-memory-output]` runs in CPU Slurm after full resource/native/readout success. It requires all seven publisher-assembly/native jobs, same-source author replay and both original task fold sets; if HTTP acquisition is declared as an eighth job it must also succeed. SFTP-supplied bytes retain the identical whole-model SHA requirement. Full archive/member hashes remain mandatory on SFTP adoption.

The raw pseudo controller and both typed packagers accept `--durable-budget configs/durable-output-phase-v1.json` instead of volatile output. The fixed phase plan checks the actual persistent filesystem, an absolute remaining-space floor and per-output bounds; its SHA and computed reservation are saved. It cannot be combined with `--shared-memory-output`. The default8GiB path is unchanged when no explicit plan is provided. Real source/result RAM paths were observed missing within20minutes on the same node, so future scientific adoption must use durable outputs rather than assume a long retention window.

`run_geneformer_pseudomixtures.py --dataset <cellbench|gse220605> --representation-cache <successful-original-native-cache> --model-dir <verified-publisher-model> --asset-manifest <pinned-assets> --run-id <unique-id>` runs via GPU Slurm with one GPU. It verifies original counts, measured native-cache identity and its independent author-loader gate before encoding any generated rows. The frozen1024-row synthesis/head budget uses only permitted pure references and each candidate's own real training calibration; all native layer/pooling/concatenated views select head hyperparameters inside training. Every fixed view and the separately inner-selected view refit on final references and report complete original8/6 queries. Recipes, count/token/feature digests, all synthetic features, heads, numeric replay, author-extractor pseudo gate and query predictions are saved with full SHA. Output is persistent under the bounded phase reservation; timing includes main-entry imports/model loading/adaptation but excludes original measured-cache construction and pretraining. The encoder stays frozen; author task fine-tuning and other families are separate controls.

`run_geneformer_author_nnls.py --dataset <cellbench|gse220605> --representation-cache <successful-native-cache> --asset-manifest <pinned-assets> --run-id <unique-id>` runs in CPU Slurm using the existing native environment. It verifies original task/cache and independent author-loader identity, then calls the pinned unchanged normalized NNLS on every fixed native view/concatenation. Encode-of-pooled-raw-reference and mean-of-pure-embeddings remain separate, with unchanged raw fractions and additional same-information empirical calibration. It saves full signatures, predictions, calibrations and source provenance; no outer selection. Pooled raw counts are not claimed equivalent to paper mean CPM, and the frozen function control does not replace reference-classification fine-tuning/316M. The bounded phase adds only this existing-cache output kind without changing space caps/floors.

`bundle_pseudomixture_evidence.py` also accepts the complete original8/6 native pseudo family. Both datasets must share exact family/publisher/protocol and successful same-token author replay; all native features/recipes/heads/predictions are included with unchanged full artifact, archive and SFTP SHA requirements. Mixing a raw run with a native run is rejected.

Optional `--compression deflate` losslessly compresses the complete pseudo evidence ZIP for SFTP; the default remains `stored`. Every original member byte/SHA, exact scope/source/native gate and full archive/adoption check remains mandatory. Free-space reservation uses twice the uncompressed source size even when compression is requested. Repackaging changes transport bytes only, never feature generation, fitting or scores.

`prune_adopted_archive.py --plan configs/redundant-raw-archive-v1.json --backup-proof-json <independently-verified-local-proof> --run-id <unique-id>` runs in CPU Slurm only. It revalidates the exact successful package, entire archive and every original persistent source/member, compares the local backup's canonical member index and writes a durable preflight before unlinking the one declared ZIP. All source artifacts and package metadata stay present. Unsafe/unowned/symlink paths, changed sources, incomplete backups or a changed file identity refuse deletion. It never recursively deletes or lowers storage guards.

`prepare_clinical_flow_inputs.py --rscript <private-Rscript> --run-id <unique-id>` requires CPU Slurm, the independently successful original-flow identity gate, exact source SHA and frozen subject roles. Base R exports original counts/labels into a task-local temporary folder; Python saves replay-verified CSR counts, literal axes, reference signature and donor roles. It fits no predictor, does not renormalize overlapping flow readouts, refuses existing outputs, and reserves64MiB output plus verification/scratch above the declared persistent floor. Actual native R export remains a separate acceptance gate.

The clinical input preparer, native Geneformer pseudo controller and single-native replay packager accept `--storage-root /data/users/xmz/em-bio`. This root must already have the exact private project marker; source, source caches and logs remain in the original Git checkout. Only the new run outputs use the explicitly selected persistent filesystem. Default paths and published scientific protocols remain unchanged. The external root retains8GiB reserve plus payload/scratch, while the original phase payload bounds and source/native/SHA checks still apply. Do not replace this option with unverified symlinks or volatile RAM.

`run_clinical_flow_classical.py --storage-root /data/users/xmz/em-bio --rscript <private-Rscript> --run-id <unique-id>` runs in CPU Slurm under the immutable clinical model plan. It verifies the original successful count cache/protocol/roles, computes target-independent EM/direct/native-EMixed reference features and raw logcounts, and evaluates every frozen donor fold and label budget with independent bounded linear/RBF heads plus trainingmean. Every numerical head and query prediction is saved and replayed; all fixed feature families stay reported. Temporary nativeR files use the reserved output filesystem. `bundle_clinical_flow_classical.py --submission-receipt <receipt> --storage-root <same-root> --run-id <unique-id>` validates all source/parent/status/config/head evidence in Slurm and packages the complete outputs/count cache for mandatory full SFTP SHA adoption. These controllers do not run native foundation-model prediction or establish novelty by themselves.

Native Geneformer preparation additionally accepts `--dataset morandini-raw-flow-observables --clinical-plan configs/clinical-native-inputs-v1.json`. It uses the exact successful3370 cache:156measured rows,114individual references and6reference pools, all under unchanged publisher tokenization. `prepare_geneformer_inputs.py`, `check_geneformer_native.py` and `encode_geneformer.py` accept explicit `--storage-root` with verified private persistent output; original task/default paths remain unchanged. Clinical caches explicitly count `reference-individual` rows; original cache validators reject that kind unless the clinical scope is declared. Source/whole-model/author-loader/numerical replay checks remain mandatory before scientific adoption.

`encode_clinical_state.py --model-dir <verified-State-size> --asset-manifest <pinned-assets> --storage-root /data/users/xmz/em-bio --run-id <unique-id>` runs in single-GPU Slurm using the same verified clinical native plan and three count blocks. It reuses the exact pinned strict State loader and native raw-count/dataloader branch, merges unambiguous publisher symbols without labels, saves every measured/individual/pool row, all fixed cell/dataset coordinates, actual postcollation token IDs/weights/masks, vocabularies and hashes. Model loading and encoding/total timings are separate. No task fitting or clinical performance follows from successful representation caching alone.

`audit_native_pseudo_results.py --submission-receipt <original-producer-receipt> --storage-root /data/users/xmz/em-bio --run-id <unique-id>` uses `configs/native-pseudo-results-audit-v1.json` in CPU Slurm under the existing Geneformer environment. It independently replays all fixed/selected heads, training calibration and original query errors, with immutable original archive anchors. Transfer the entire small `audited-predictions.zip` and check its full/internal SHA before using results. The existing large deployment archive remains a distinct, incomplete local backup until its own full transfer. `--device cuda` is an explicit single-GPU alternative for diagnosed numerical replay issues, not permission to change tolerances or fitting. No model/data processing is allowed on the login node.
