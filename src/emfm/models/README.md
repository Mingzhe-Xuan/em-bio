# Conditional distribution models

The independently derived [finite-cell-pool prototype](cell_pool/README.md) is
an optional research module. Its hypothesis settings and ablations preserve the
existing count-mixture EM implementation and defaults. It requires known-size
random small pools; it must not be substituted into conventional bulk tasks.

`mixture_regression.py` implements a finite mixture of dose regressions with
diagonal component covariance and dose-dependent softmax gating. It uses exact
responsibilities, weighted least squares, constrained variance updates, and a
numerical gating update accepted only when its objective improves. The model
records the penalized observed likelihood and rejects decreasing iterations.
This is a generalized EM implementation, not a claim of global optimality.

Input: encoded nonnegative doses and a fixed continuous target representation.
Output: conditional means, log densities and samples in that same target space.
The dose-design scale is fitted using training doses only. Components are
statistical approximations, not validated cell types or biological mechanisms.

Setting one component provides a unimodal regression baseline. Model selection,
representation fitting, experimental splitting and timing belong to the
benchmark protocol, not this model. Synthetic tests check numerical behavior;
they cannot establish scientific superiority.

`direct_regression.py` is a matched L-BFGS-B control for the same mixture family,
initialization, gate penalty and variance constraint. Its observed-likelihood
gradient is checked against finite differences. It may outperform EM; the
comparison is intended to separate optimizer and modeling contributions.

## Fit diagnostics

Mixture fits record accepted penalized objectives and phase timings. GEM
histories contain initialization plus accepted EM iterations; direct-optimizer
histories contain only initial/final objectives and separately report SciPy's
actual iteration count, success flag and message. They are not interchangeable
convergence traces. Timing adds instrumentation overhead; compare it explicitly
with the original pilot timings.

`diagnostics.write_fit_artifacts` saves every initialization's JSON record and
the selected predictor's numerical parameters in NPZ format (no pickle). The
selection uses only the training penalized objective. `coefficients`, `variances`,
`gate`, `dose_scale`, `degree`, and `components` are sufficient to replay the
conditional density/mean/sampling formulas; this is not an executable checkpoint.

## Optional pretrained State encoder

`state_embedding.load_state_embedding` imports Torch/official State only when
called. It verifies all complete asset hashes, instantiates the pinned official
architecture, and strictly loads every serialized parameter. The dataset-class
count is explicitly recovered from the published head shape because the released
configuration differs by two classes; no learned tensors are dropped. Native
protein ordering, BF16 inference and the official encoder/dataloader are retained.
This module exports representations, not chemical perturbation predictions.
The official architecture initially leaves `pe_embedding` unset. The adapter
registers this external table before strict loading and requires exact equality
between the checkpoint rows and the published protein dictionary in insertion
order. It refuses mismatches and retains the saved table after loading.

## Exploratory shared states

`SharedStateDoseEM` tests a different biological assumption: doses change the
proportions of stable Gaussian states. Means/covariances are shared across doses;
each observed dose has maximum-likelihood weights. Responsibility counts and
weighted moments give closed M steps, including a covariance eigenvalue floor.
Both diagonal and full covariance versions are available. Predicted weights
interpolate in log1p dose; queries outside observed support fail explicitly.
These states are not verified cell types, and this is a classical statistical
comparator, not an algorithmic novelty claim. Its parameter snapshot contains
`means`, `covariances`, `observed_doses`, and `dose_weights` instead of regression
coefficients. It must not be interpreted as the same family as polynomial GEM.

## Native State ST

`load_state_transition` checks pinned assets, safely reads the checkpoint, uses
the official architecture/hyperparameters, and loads every tensor strictly. It
also verifies saved values after loading, including shared parameter aliases.
The fixed source's legacy `vci` imports point to the identical official
`state.emb` module objects; conflicting installed modules are refused. This
loader retains the published categorical condition and gene heads. Chemical
dose/batch/output adaptations must be explicit and trained separately.

`state_dose_adapter.py` retains the ST backbone and condition encoder, prepends
numeric dose features, and explicitly retargets dataset/gene heads. Target gene
order is saved; task checkpoints restore every tensor strictly. `state_dose_training.py`
warms the decoder with paired training data and then uses the native population
energy objective, with averaged gradients across independent cell sets. Its
sampler uses training controls and the requested dose; it accepts no query cell
embeddings. The standalone trainer selects budgets on the inner dose and refits
on outer training data. These modules implement an adapted baseline, not a new
biological or algorithmic contribution by themselves.

The default condition projection starts at zero with three numeric features.
The legacy Dex `published-drug-mean` control uses a fourth positive-dose
indicator: its initial native input is the released generic control one-hot at
zero and the mean of the three published Dexamethasone one-hots at positive
doses. All four projection columns remain trainable. This retains known drug
identity without asserting that the two datasets' physical dose units or
vehicles match. The exact label map must pass its pinned full-file digest;
unknown identities are refused. Task restore derives the feature width from
saved adaptation metadata and still verifies every tensor.

For verified SciPlex3 S1030 tasks, `published-drug-mean` can instead use the
audited Panobinostat labels. `published-panobinostat-dose` adds four fixed
concentration basis values to the three numeric features; the trainable
7-to-native projection initially reproduces each published condition input at
its node. All original condition-encoder weights are retained. The adapter's
condition_spec travels with the checkpoint and is restored for training,
prediction and calibration. Native nodes constrain initialization only; later
adaptation can move them. Zero/mean/dose variants are reported as separate
baseline pipelines, without choosing a weaker one using outer scores.

`training_trace_calibration` samples only observed training conditions. The
optional `--variance-calibration training-trace` pipeline estimates the scale
inside each inner-validation checkpoint, selects the original learning-rate and
step grid on calibrated validation scores, and refits/recalibrates using only
outer training data. The default `none` path is unchanged. A separate fixed
post-processing entry also calibrates completed, unmodified source forecasts.

count_mixture.py fits measurable read shares against fixed positive, column-
normalized gene profiles. It provides exact multinomial EM and a matched convex
SLSQP control with the same observed likelihood and initialization. Records keep
actual convergence, iteration counts and the distinction between a complete EM
trace and the direct solver's two endpoint objectives. Reference smoothing and
gene selection must be fixed using training data. RNA mass conversion requires
supplied positive source yields; their biological calibration is not inferred by
this module. This is a classical comparator, without an optimizer novelty claim.

The model-asset download entry accepts an optional process-local DNS cache only
with an explicit matching original host, public address list and lookup source.
It records those inputs and retains original HTTPS/TLS, exact ranges and full
publisher hashes; it does not change machine-wide resolver configuration.

deconvolution_baselines.py provides a shared diagonal correction learned from
known training mixtures, Euclidean simplex projection and training-standardized
ridge readouts. The ridge path solves a sample-space Gram system, with all
standardization fitted on supplied training rows. It accepts no query labels.
The same interface can compare raw expression and frozen pretrained features;
calibration success alone does not establish physical RNA mass identifiability.
# RNA representation readouts

`deconvolution_baselines.reference_embedding_weights` compares both normalized
NNLS and simplex-constrained least squares in native embedding coordinates,
including negative coordinates. Zero NNLS mass uses an explicitly reported
uniform fallback. The existing supervised ridge path and training-only source
correction use exactly the same labels and validation grid as raw expression.
These readouts do not claim that embeddings mix linearly or replace fine-tuning.
The optional `count_mixture` solver `squarem` uses the established squared EM
extrapolation formula with positive-simplex and monotone fallback safeguards.
Its budget counts every EM map including rejected stabilization trials; stopping
uses an ordinary EM fixed-point residual. The vanilla EM/direct controls stay
available. All fits now report a convex Frank-Wolfe objective-gap diagnostic.
This is an optimization baseline, not a proposed new statistical model.
`fit_rbf_path` / `predict_rbf` provide centered Gaussian-kernel regression with
a free intercept and training-only feature standardization. Kernel bandwidths
scale squared distance by feature dimension; validation chooses bandwidth and
ridge penalty, and predictions are projected to the probability simplex.
This is a stronger frozen readout control, not task fine-tuning of the encoder.
`composition_readout` selects linear/RBF hyperparameters by whole-composition
inner folds and refits on exactly the original pure-reference/mixture labels.
Query labels never enter model fitting or selection. This is a strong standard
adaptation control, not a proposed new learning algorithm.
`lowrank_adaptation` is a standard task-adaptation baseline for the pinned native
State Linear layout. It freezes every original weight, installs FP32 low-rank
residuals initialized to exactly zero output, and verifies complete adapter-only
checkpoints before restoring any tensor. It does not replace strict initial
publisher-weight loading or represent full-parameter fine-tuning as completed.
`proportion_adaptation` initializes a simplex-projected native head from a
training-only ridge readout, trains standard adapters/head with composition-balanced
batches, and keeps validation selection separate from final refitting. No query
labels enter the fitting engine. The original frozen controls remain available.
`author_dwls` validates the pinned DECONVersation module against full SHA256 and
publisher Git blob, then compiles four unchanged author FunctionDef nodes. This
is the author's Python implementation, distinct from the original DWLS R package.
It keeps original defaults and uses explicit CPM-scale pure-reference signatures,
avoiding numerical floors being applied to unit-sum probabilities by accident.
`geneformer_embedding` instantiates the exact publisher BERT architecture and
loads every serialized tensor strictly. Only actual shared-storage aliases may
fill Safetensors omitted tied keys. Older publisher position/type buffers are
registered persistently only after exact comparison to the native values.
Native `get_embs` extracts the actual final layer, with original mean pooling
and V2 CLS reported separately; no layer number from a larger variant is reused.
`calibration_budget` allocates only permitted mixed training libraries using nested
composition-balanced SHA prefixes. The frozen v1 protocol counts measured libraries;
three libraries sharing one known recipe are one composition annotation. The v2
composition protocol selects whole recipe groups, retaining all three measured
libraries for each selected composition in the same metadata-only group order.
Outputs state both the library and distinct-composition counts. Legacy `mixed_labels`
always means selected libraries, while `budget_value` uses the explicit `budget_unit`.
It fits the unchanged count-yield correction and parent nested native/raw kernel
readouts under identical available measurements and annotations.
Even a one-composition budget uses inner validation and final refitting; outer
labels never select samples or hyperparameters. Seeds measure allocation
sensitivity, not biological replication. Full-budget predictions must reproduce
the original independently successful baselines in the scientific entry point.
Geneformer extraction may request both final and penultimate native layers; the
author's EmbExtractor default is penultimate (`emb_layer=-1`). Original `get_embs`
pooling is retained. An input-checked cache reuses one actual forward per batch
across requested layer/pooling views, rather than inflating the encoding cost by
recomputing the same batch. Source order and the old last-only call are retained.
The frozen BERT backbone skips only unused MLM logits; every publisher parameter
is retained. Integration compares against the author's full original MLM forward
and pooling, so both sides do not share the optimized forward implementation.
`author_emixed` validates the full pinned original source ZIP and the exact R
core bytes, then runs the unedited `EM_deconv` under a native R interpreter.
It also accepts an explicitly declared 6,599-byte single-member transport made
from the full verified publisher ZIP. Both paths require the original core SHA;
transport metadata must point back to the publisher archive hash. The execution
record distinguishes the verified transport from a full publisher archive check.
`package_emixed_core.py` reproduces this ZIP without compression-dependent bytes;
extra members, source corruption, unsafe names and links are rejected.
The RNA-only compatibility caller uses neutral valid DNAm arrays with `omega=0`;
these are explicitly not measured methylation or a full-package/QN reproduction.
The published core's `cell_size` argument has no effect in the pinned version.
Outputs keep native RNA fractions and the externally applied paper cell-size
correction separate. Provide the same training-only calibration information to
the EMixed control before attributing an accuracy difference to a new method.
The tiny R oracle demonstrates equivalence to the existing multinomial count MLE;
it does not count as a real-data EMixed benchmark. The R runtime is optional for
other modules; source corruption is rejected before launching it.

`native_view_readout.fit_native_views` jointly selects a frozen native layer/pooling view and linear/RBF regression hyperparameters using only declared inner training/validation splits. It refits on the original final reference/calibration rows, saves each per-view head and reports the validation-selected view. Query targets are never read during fitting; overlapping roles are rejected. This is a standard strong readout control, not a novel algorithm.

`compact_readout.pack_readout/restore_readout` retains every learned standard linear/RBF parameter, exact training row indices and a canonical standardized-training-feature SHA. RBF source rows are reconstructed from independently verified feature caches instead of duplicating large training arrays per head. Restoring requires the independently declared row order and exact feature hash; saved heads are replayed before adoption. This changes storage only, not fitting or predictions.

`synthetic_readout.fit_synthetic_heads/predict_synthetic_head` implements a standard GELU MLP with simplex read-fraction outputs. Feature normalization uses synthetic training rows only; AdamW, steps, seed and widths follow an explicit fixed budget. Full numeric weights/normalization replay without pickle. Float32 network outputs are normalized in float64 before entering the unchanged strict simplex calibration interface. This supervised baseline contains no EM teacher or new algorithm.

`author_nnls.load_author_nnls` reuses the exact pinned archive/source/Git-blob checks before extracting the unedited original `run_deconv` FunctionDef. Only its normalized NNLS backend is called; unused Torch/plotting/other solver imports are not required. `author_nnls_fractions` preserves explicit feature/sample/component axes and refuses nonfinite or all-zero invalid simplex outputs rather than substituting uniform fractions. Signed native features remain signed. This function-level control does not reproduce the paper's complete reference construction, cell-classification fine-tuning or316M pipeline.

`geneformer_embedding.native_variant_shape` explicitly binds V1-10M, cancer104M and originalV2-316M to their pinned layer/hidden/position/vocabulary shapes. Original316M uses18layers/1152hidden/4096positions/20275tokens; full publisher metadata/weight SHA and strict serialized tensor checks still precede inference. `geneformer_embeddings.validate_embedding_axes(..., variant=...)` permits1152 only for explicit316 identity from the verified loading metadata or publisher manifest. Omitting variant retains the previous256/768 defaults. Runtime support is not model adoption or an actual316M comparison; source tokenization and author-loader replay remain mandatory.

`pseudo_geneformer.NativePseudoGeneformer` is a label-free count-to-feature adapter for the pinned original/cancer models. It verifies installed author files and full publisher weights, uses unchanged native tokenization on explicit pseudo IDs, rejects dropped/extra rows, and retains mean/CLS last/penultimate plus concatenated views. The first two generated token rows replay through the author's extractor on the same retained model; the full task controller also requires an independent measured-cache loader gate. `run_geneformer_pseudomixtures.py` implements the complete frozen protocol; V1 full8/6 evidence is separately adopted in the research report. Adapter synthetic tests alone do not certify real performance or cancer-domain generalization.

`partial_gate_calibration.fit_partial_gate_yields` accepts only read fractions, observed scalar ratios/masks, explicit numerator/parent component sets and training composition groups. It fits positive inverse yields by existing algebraic constrained least squares or direct gate-residual least squares; hidden leaf/query labels are absent from this interface. `measure_gates` leaves zero-parent measurements missing. Outputs retain gains, replay diagnostics, observed-label counts and exact-model rank qualifications; noisy rank never certifies population identifiability. These are feasibility baselines, not a new EM algorithm or an established clinical calibration method.

`observable_readout.fit_observable_views` uses the same standard linear/RBF ridge families with a fixed training-only1e-8 scale floor, pools inner validation subject error, and retains every fixed view plus training-selected view. `predict_observables` clips each assay output independently to[0,1]; overlapping targets need not sum toone. Query labels are absent from fitting, roles must exactly partition permitted training subjects, and compact heads replay on fixed source rows. Existing simplex predictors/default fit scales are unchanged. This is a fair benchmark head, not a new model. `author_emixed_rna(..., scratch_directory=...)` can place its own automatically cleaned temporary TSV/R files on explicitly reserved storage; default scratch behavior and original author code stay unchanged.
