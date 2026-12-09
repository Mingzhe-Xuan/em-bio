# External author-method comparison

All original folds are retained, including failed author outputs. Complete RMSE
is reported only when every fold is eligible. Author functions receive source
measurements, fixed signatures and query counts, never evaluation fractions.
Native calibration uses only the original permitted training mixtures.

Source/status/protocol and every bundle artifact hash are checked before array
loading. Author files are pinned by immutable commit and SHA256. EMixed and
DECONVersation DWLS reuse the existing unmodified function wrappers. EPIC runs
the unedited author function with the complete custom signature, known-type
constraint and its RNA contribution output. Both author-supported equal-weight
and source-only variability-weighted settings are fixed in advance.

Technical pure RNA libraries remain explicitly technical. Methods requiring
cell-level variances or biological donor replication must declare any working
input adaptation; no new cells or donors are fabricated. Native stop criteria
are recorded and are not silently replaced by another algorithm.

`advanced.py` uses unchanged RNA-Sieve `find_mixtures`, BLADE `Framework`,
BayesPrism installed namespace, DCQ and BLEND EMMAP functions. Joint inference
methods run each complete fold as a batch; their query predictions cannot be
reused across different transductive batches. Source variances use actual cells
on Kang/Baron and actual technical libraries on the two native RNA benchmarks.
RNA-Sieve/BLADE native cell coefficients are retained and converted explicitly
using inferred RNA profile mass. This is a task readout adaptation, not evidence
of biological cell variance in technical wells. BLADE selects positive source
log-CPM variance genes to define its native prior; all author search/restart
budgets are preserved. BLEND uses real source donor/type aggregated references
and the original EMMAP core with native reference-support filtering, not its
default mixSQP or full edgeR bulk-filtering pipeline. DCQ relative output is
retained as inapplicable to an absolute fraction score; a separately named
positive-part normalization adaptation is run without altering DCQ.

`frozen.py` adds a separate, uniform native frozen-encoder/author-NNLS control
on all four datasets. Exact duplicate input gene IDs are summed without count
loss before native dictionary mapping. Source references are actual pooled
counts; query fractions never enter the encoder/readout. Geneformer uses the
native last-layer mean view and State its native concatenated main/dataset
features. These rows must stay separate from the stronger train-selected kernel,
pseudomixture supervised and LoRA readouts already reported. Native raw and
original-calibrated outputs are both retained. Very deep State reference pools
use the native unambiguous raw-count path; other rows use the existing log path,
with every row format recorded and no downsampling.

MEAD has a separately named `mead-core` working baseline: the original documented
`MEAD_est(w=NULL, calc_var=FALSE)` point interface. On biological data its mean
and full covariance use actual complete donor/type groups; on technical data
the documented diagonal `Vg` interface receives independent reference-library
mean variances. It does not fabricate donor pairing or stand in for MEAD's full
SCE filtering and vashr-weighted pipeline. Both scope and units are recorded.

Readout audit: the initial BLADE adapter multiplies native coefficients by RNA
mass over its selected positive-variance genes. This is conditional selected-panel
RNA, and is retained as a legacy diagnostic rather than silently treated as the
complete original-panel target. The author coefficients are preserved. The
source-only `audit_blade_inputs.py` measures retained type RNA shares without
reading evaluation fractions. `readouts.py` provides a separately named optional
conditional-to-full conversion; its biological assumption is transfer of those
type-specific source gene shares. Original native calibration, when present,
must be recomputed on the permitted calibration labels for each declared readout.
Optional native weighted MEAD and BLEND settings preserve earlier providers.
`mead-native-weighted` executes the unedited default source preprocessing,
vashr weights and point equation (intervals omitted), requires actual biological
donors, and declares its source retained-RNA transfer for the original target.
Technical library IDs are never relabelled as biological donors.
`blend-default-full-rna` uses the installed original default mixSQP pipeline,
including its own gene filter. Its native within-type reference-mixture weights
invert each retained-reference RNA share, assuming the fixed full source
profiles transfer. `blend-emmap-full-rna` applies the same declared readout to
the unmodified EMMAP core. Native coefficients/weights are retained. The legacy
`blend-emmap-core` remains available as a modeled-panel diagnostic. A one-query
BLEND API workaround internally repeats only that query to preserve native
matrix dimensions; it never increases the number of evaluation units.

`buddi-author-core` runs unchanged native buddi3 models, 100 epochs, batch500,
native losses and the original interface's legacy Adam. Its separate explicit
RNA-task adaptation uses 2048 source-generated RNA mixtures and known generated
RNA labels, actual complete donor profiles for biological sources, or unpaired
technical library profiles. The MinMax/log1p CPM preprocessing includes unlabeled
queries, so this is labelled transductive. No evaluated proportion labels enter
inference. One unknown query is internally repeated only for the native sampler;
it remains one evaluation unit. This is not the full perturbation pipeline.
The `buddi-core` resource option creates a separate TF2.13 CPU environment and
keeps the original heavier `buddi` package set untouched.

BayesPrism panel audit: native `new.prism` filters bulk outliers and source-zero
genes, then normalizes its reference on the intersection. The legacy `bayesprism`
name preserves native final theta. The optional `bayesprism-full-rna` runs the
same unedited author defaults and exports the actual selected gene IDs and native
theta before applying a separately labelled full-panel extrapolation. The source
retained RNA ratio uses raw counts pooled within type, matching native `collapse`,
not mean per-cell relative expression. Metadata retain the exact gene positions,
removed query RNA mass and native output. The extrapolation assumes type-specific
source retained-RNA shares transfer to updated query expression; native reference
adaptation and smoothing do not guarantee this. No evaluation fractions enter it.
Preserve both method names and original runs; use distinct output directories.

`study.run(..., save_error_tracebacks=True)` additionally preserves the complete
exception chain for each failed fold. The default remains false. This changes
only failure records, retaining every original fold, null failed score, input,
seed, native fitting budget and calibration role. A recorded traceback is a
diagnostic artifact, not an accuracy result or a recovered failed comparison.

`completion.complete_blade_replay` resolves a finished diagnostic producer by
its exact job/source identity, verifies every recorded artifact and all 34
original ordered folds, and requires full traceback artifacts for exceptions.
It preserves unqualified nulls and does not rerun the author algorithm. The
optional `blade_readouts_after_complete.py` entry freezes that complete parent
hash inside Slurm before invoking the unchanged original-panel readout, using
the same source-RNA audit and calibration budget. This allows an already
running full replay to have a dependent readout without supplying a guessed
manifest hash. A queued continuation is not a completed accuracy result.
