# Baseline alignment audit

Status: model suitability review, not experimental results. Every proposed
baseline must pass an actual input/output smoke test before it enters a table
of measured comparisons.

| Method | Role | Current evidence and remaining work |
| --- | --- | --- |
| Empirical nearest dose / adjacent mixture | Statistical distribution baselines | Real pilot completed; strongest current distribution baselines overall |
| One-component dose regression | Unimodal statistical baseline | Implemented in the same mixture family; tests passed |
| Two/three-component dose GEM | Candidate | Real pilot and diagnostics completed; generally below empirical baselines, with exploratory local candidates only |
| GPerturb | Published statistical/neural-parameterized comparator | Public dose implementation exists; must reproduce and validate version migration |
| CPA / chemCPA | Dose-capable deep perturbation comparators | Published implementations support dose; neither is automatically a foundation model |
| scGPT | Pretrained cell representation / perturbation pipeline candidate | Original tutorial uses gene flags; State also supplies a chemical variant, but that variant reduces condition vectors by argmax and needs modification for continuous dose |
| scFoundation | Pretrained representation / perturbation pipeline candidate | Cell embedding export, GEARS and DeepCDR are documented; these do not establish a ready-made chemical-dose transcriptome generator |
| State SE / ST | Pretrained representation / chemical-response pipeline candidate | ST consumes numerical perturbation vectors; cell-load supports custom features, allowing a dose adapter. Released Tahoe checkpoints use categorical drug-dose vectors; unchanged continuous-dose transfer is not established |
| CellFlow | Conditional generative deep comparator | Official continuous-time and drug-combination examples plus numerical covariate code support a proposed dose adaptation; this alone does not make it a pretrained foundation model |

Primary implementation sources:

- [GPerturb](https://github.com/hwxing3259/GPerturb)
- [CPA](https://github.com/theislab/cpa)
- [chemCPA](https://github.com/theislab/chemCPA)
- [scGPT](https://github.com/bowang-lab/scGPT)
- [scFoundation](https://github.com/biomap-research/scFoundation)
- [State](https://github.com/ArcInstitute/state)
- [CellFlow](https://github.com/theislab/cellflow)

Comparison questions are distinct:

1. Does a pretrained cell representation improve an otherwise matched readout?
2. Does a released or appropriately adapted perturbation pipeline beat the small
   statistical model on the same observed inputs and held-out outputs?
3. Does EM improve optimization speed/stability over direct optimization of the
   same statistical model?

An answer to one question does not automatically answer the others. In
particular, a chemical dose task cannot fairly defeat a gene-knockout-only
recipe by withholding the required adaptation. A deterministic-mean model's
failure to reproduce variance should also be contextualized with appropriate
generative comparators and mean-prediction metrics.

Before confirmatory comparison, record package/source commit, checkpoint URL
and license, pretraining overlap, original and adapted input contract, target
space, optimization budget, hyperparameter selection, hardware and cost. This
audit remains incomplete until those entries and measured results exist.

## Source-level findings, checked 2026-12-03

Versions below are the actual upstream commits inspected. Source code and
notebooks are cached under ignored `cache/baseline_sources/`; they are not
vendored into this repository.

| Repository | Inspected commit |
| --- | --- |
| ArcInstitute/state | `9bbfe78a434a55205e4de834e1ea99f85f7a3add` |
| ArcInstitute/cell-load | `9ba45e59f6f8117bb7a21371ad38d67175586d53` |
| theislab/cellflow | `78d35180bbbcc80cedfe4ee665b7ffd5ed5ae0d9` |
| bowang-lab/scGPT | `cebd6fae655b9c585a4807daa3ac31bb764f06b4` |
| biomap-research/scFoundation | `397631c495eddf9ad6644fc00c6ea8139e651245` |

### State: an adapter is possible, but not automatic

ST applies an MLP to `batch["pert_emb"]` and combines it with control-cell
representations. It does not inherently require one-hot vectors. The companion
data module accepts a Torch dictionary through `perturbation_features_file`.
This permits a numerical drug-dose vector such as a drug-specific
`[1, t, t**2]` block with train-scaled `t = log1p(encoded_dose)`.
See [ST forward](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/tx/models/state_transition.py#L388)
and [custom feature loading](https://github.com/ArcInstitute/cell-load/blob/9ba45e59f6f8117bb7a21371ad38d67175586d53/src/cell_load/data_modules/perturbation_dataloader.py#L569).

Two defaults can silently invalidate a comparison: missing custom labels become
zero vectors in cell-load; unmapped inference labels can use the control vector.
Validate complete condition coverage before invoking either interface. An
unmapped dose must fail rather than produce an apparent poor prediction.
See [inference fallback](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/_cli/_tx/_infer.py#L799).

The inspected released Tahoe configuration uses `pert_rep: onehot` and
`pert_col: drugname_drugconc`. A changed feature width requires replacing its
condition encoder and training the replacement; the remaining pretrained
weights may be retained only with an explicit compatible loading audit. This
is an adapted model, not unchanged zero-shot inference. Frozen SE with a newly
trained ST is another valid pipeline, but is not the same experiment as
transferring a pretrained ST checkpoint.
[Released configuration](https://huggingface.co/arcinstitute/ST-HVG-Tahoe/blob/ef2f1e13966a2a8f61fb3e8d178fae2b46aad195/zeroshot/state_generalization_zeroshot_X_hvg/config.yaml).

### Released State ST input dimensions

Released ST-SE compatibility was checked against the fixed official
[hparams](https://huggingface.co/arcinstitute/ST-SE-Tahoe/blob/cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293/zeroshot/state_generalization_zeroshot_X_state/version_0/hparams.yaml)
and [configuration](https://huggingface.co/arcinstitute/ST-SE-Tahoe/blob/cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293/zeroshot/state_generalization_zeroshot_X_state/config.yaml).
The input and latent output are 2058-dimensional, perturbation width is 1138,
batch width is 1344, and the gene decoder width is 2000. SE-100M's 1034-dimensional
output cannot be passed directly to this checkpoint. The compatible SE-600M
configuration has output_dim=2048 plus 10 dataset dimensions. Both official YAML
files were checked against their publisher Git blobs; they do not prove that
continuous-dose transfer or target-gene alignment works.

The minimal pinned SE-600M and ST-SE-Tahoe file manifests are respectively
configs/state-se600m-assets.json and configs/state-st-se-tahoe-assets.json.
They total 3271168142 and 1123988195 bytes, excluding dependencies and caches.
They omit the repositories' very large saved prediction datasets and optimizer
variants. The 1138-dimensional categorical condition input, 1344 batch input,
and 2000-gene output still require an explicit adaptation/alignment audit;
download success cannot substitute for it. A frozen representation comparison
and a released ST transfer comparison remain separate experiments.

### scGPT and scFoundation: use their actual interfaces

The original scGPT perturbation notebook uses gene perturbation flags. State's
bundled scGPT chemical variant adds a drug-token path. In its Lightning model,
`batch["pert_emb"].argmax(dim=1)` selects a categorical ID: supplying polynomial
dose vectors here would discard dose information. It needs an explicit
continuous-conditioning model change, not just a features file.
[Chemical configuration](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/configs/model/scgpt-chemical.yaml),
[categorical conversion](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/tx/models/scgpt/lightning_model.py#L164).

scFoundation documents cell/gene embedding export and frozen or partially tuned
downstream integration. Its GEARS example addresses genetic perturbations;
DeepCDR predicts drug response through a different downstream task. Neither
inspected recipe establishes this study's chemical-dose transcriptome
distribution task. Use a matched representation experiment or develop and label
a task-specific adapter. Do not relabel a DeepCDR viability output as a
transcriptome prediction.
[Embedding interface](https://github.com/biomap-research/scFoundation/blob/397631c495eddf9ad6644fc00c6ea8139e651245/model/README.md),
[GEARS](https://github.com/biomap-research/scFoundation/blob/397631c495eddf9ad6644fc00c6ea8139e651245/GEARS/README.md),
[DeepCDR](https://github.com/biomap-research/scFoundation/blob/397631c495eddf9ad6644fc00c6ea8139e651245/DeepCDR/README.md).

### CellFlow: a relevant generative comparator

The official continuous-time example passes numeric `logtime` through
`sample_covariates`; its data manager preserves numeric covariate values. The
drug-combination example supplies compound representations. A proposed dose
variant can use numerical log dose with per-drug controls; it still requires an
actual fit/predict smoke test. Evaluate generated cells in the same fixed output
space and use the same available control populations. This tests conditional
generative modeling and must be reported separately from foundation-model
pretraining.
[Continuous example](https://github.com/theislab/cellflow/blob/78d35180bbbcc80cedfe4ee665b7ffd5ed5ae0d9/docs/notebooks/201_zebrafish_continuous.ipynb),
[numeric sample covariates](https://github.com/theislab/cellflow/blob/78d35180bbbcc80cedfe4ee665b7ffd5ed5ae0d9/src/cellflow/data/_datamanager.py#L467),
[drug example](https://github.com/theislab/cellflow/blob/78d35180bbbcc80cedfe4ee665b7ffd5ed5ae0d9/docs/notebooks/500_combosciplex.ipynb).

## Checkpoint resource audit

These are metadata-reported file sizes from the official Hugging Face API,
not measured VRAM, downloaded weights, or successful model loads.

| Official model repository | Inspected revision | Selected artifact bytes |
| --- | --- | --- |
| [SE-100M](https://huggingface.co/arcinstitute/SE-100M/tree/bc72702320639217128df42673e94a9658f67d24) | `bc72702320639217128df42673e94a9658f67d24` | `model.safetensors`: 869154536; `protein_embeddings.pt`: 411105891 |
| [SE-600M](https://huggingface.co/arcinstitute/SE-600M/tree/5a9a80f44f7ce32ce57059933ef0d735d7c10ce5) | `5a9a80f44f7ce32ce57059933ef0d735d7c10ce5` | `model.safetensors`: 2860276816; `protein_embeddings.pt`: 410886729 |
| [ST-HVG-Tahoe](https://huggingface.co/arcinstitute/ST-HVG-Tahoe/tree/ef2f1e13966a2a8f61fb3e8d178fae2b46aad195) | `ef2f1e13966a2a8f61fb3e8d178fae2b46aad195` | zeroshot `final.ckpt`: 1084165727 |
| [ST-SE-Tahoe](https://huggingface.co/arcinstitute/ST-SE-Tahoe/tree/cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293) | `cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293` | zeroshot `final.ckpt`: 1123195723 |

SE-100M 加载前的新检查：固定官方 safetensors 头部读取为 HTTP 206、15424
字节 JSON、142 个张量。当前固定源码的 Inference.load_model 使用 Lightning
load_from_checkpoint，不能直接把该文件交给 CLI。另有一处发布元数据不一致：
config 的当前数据集 num_datasets=14420，权重 dataset_encoder.4.weight/bias 的
输出维为 14418。若按权重形状修正这一个架构元数据，必须显式记录并严格加载
全部键，不能静默丢弃分类头或使用随机参数。该头部检查不等于完整权重验证。
上述来源分别为[官方配置](https://huggingface.co/arcinstitute/SE-100M/blob/bc72702320639217128df42673e94a9658f67d24/config.yaml)、
[官方权重](https://huggingface.co/arcinstitute/SE-100M/blob/bc72702320639217128df42673e94a9658f67d24/model.safetensors)
和[固定加载器](https://github.com/ArcInstitute/state/blob/9bbfe78a434a55205e4de834e1ea99f85f7a3add/src/state/emb/inference.py)。

configs/state-se100m-assets.json 单独记录发布 revision／LFS 摘要与公共镜像的
传输地址。镜像不提供新的模型事实；完整发布摘要匹配后才能使用。State 官方
固定源码归档约 2.79MB，其本地观察摘要见 configs/state-source.json；该摘要
不是发布者独立签名。仅准备 SE 最小推理依赖和原始官方源码，不改其业务代码，
实际 GPU kernel／严格模型加载／原生预处理输出仍须分别验证。

Download only the selected checkpoint and its required configuration/mappings.
The SE-600M repository also contains individual approximately 11.55 GB training
checkpoints; the ST repositories contain saved evaluation H5ADs exceeding
100 GB each. A whole-repository download would exhaust the server's recorded
free disk. Safetensors loading with the selected current State version remains
an untested compatibility requirement. The cards also contain older CLI syntax;
prefer the inspected current source's `state emb transform` interface.

No clean pretraining-overlap conclusion has been established for sci-Plex2.
Keep overlap status unknown until dataset manifests/accessions and exact
train/test conditions are checked. All weights remain untested on the 5090.

## Concrete order of comparisons

1. Run the existing no-change/empirical/one-component/GEM/direct-optimization
   pilot first. If reproducible dose-response signal or statistical competitiveness
   is absent, diagnose it before expensive model adaptation.
2. Compare PCA and at least two frozen pretrained representations using a
   matched conditional readout and a train-fitted output decoder, plus a random
   encoder control where feasible. Evaluate in a common gene/output space,
   not each encoder's own geometry. Charge embedding and decoder fitting costs.
   This isolates the value of pretraining and does not by itself defeat a full
   released perturbation predictor.
3. Add a distributional deep baseline (CPA/CellFlow) with actual numerical dose
   input and, if feasible, SE plus ST with custom dose features. Distinguish a
   newly trained ST from a transferred Tahoe checkpoint. Select adapter capacity,
   fine-tuning scope and early stopping with validation conditions only.
4. A transferred Tahoe ST requires an explicit condition-encoder replacement,
   compatible gene/output ordering, correct solvent controls and a successful
   checkpoint-loading report. Do not count it as a completed comparator until
   these checks and measured test results exist.

The numerical covariate helper in `emfm.adapters` is tested on tiny condition
tables. Native State SE-100M encoding has now completed on 12,163 QC-passing
cells; see [the integration evidence](native-state-integration.md). State ST
perturbation prediction and the other model pipelines have not yet run. This
contract audit does not establish predictive benchmark outcomes.

## Novelty risks from current primary literature

[Zhang et al., 2026](https://arxiv.org/abs/2611.05849) already analyze a low-rank
ST decoder bottleneck across pretrained encoders and propose a prediction
reliability score. Thus encoder independence, low-dimensional responses, and
simple baselines matching average accuracy cannot be claimed as new alone.
[DeMixPert, 2026](https://arxiv.org/abs/2608.23114) already combines systematic,
perturbation-specific and heterogeneous response components using conditional
Gaussian mixtures and a neural mapping. A mixture for heterogeneity is not a
sufficient novelty claim either.

Potential new questions are conditional on evidence: can measured dose-induced
changes in the *distribution*, rather than only its mean, be predicted with a
small identifiable-enough statistical family; when can a pretrained pipeline be
replaced at a prespecified accuracy margin; and what observable training-data
properties predict failure of that replacement? These are research questions,
not established gaps or results. They need a wider literature check, independent
datasets, a serious generative comparator and failure cases. Do not promise a
top-conference contribution from the present implementation alone.

## Current publisher revision rechecked during external preparation

The official [model API](https://huggingface.co/api/models/arcinstitute/ST-SE-Tahoe)
was re-read on 2026-12-03: main remains cc18b5b489d0ba0a4d1a15e8a36b0a26981e8293,
last modified 2026-11-12. The publisher-listed final checkpoint SHA256
9e1554c8b25221832be4376ffae9c8c745db9c9aa558f9e27fe21190fdf9d7cd
already equals our pinned asset. The November refresh therefore does not require
a silent baseline replacement or duplicate download. API/card copies are cached
under cache/baseline-refresh-audit; a second task-compatible pretrained pipeline
remains outstanding, and related State variants are not independent FM families.

## Current RNA deconvolution: structured baseline audit (2026-12-13)

The earlier sections preserve the perturbation-task history. For the current
four deconvolution tasks, see the [DSSC / CSCD / Linseed source and applicability
audit](structured-baselines-audit.md). DSSC is a priority candidate on the
existing CellBench / GSE220605 multi-bulk inputs; single-query biological folds
cannot directly supply its bulk-derived gene correlations. CSCD has an
additional centering and reference-subject contract, and Linseed needs cohort
geometry plus independent type annotation. MEAD's native weighted point
pipeline already has biological results, while its native uncertainty pipeline
has not been compared. Source pins and tiny synthetic checks support these
scope decisions; no new benchmark accuracy is reported by this audit.

## MuSiC / MuSiC2 as major comparators (2026-12-14)

MuSiC and MuSiC2 now follow the same major-baseline evidence requirements as
DSSC and BLEND: all four original composition tasks, the state challenge,
matched efficiency, paired errors and real downstream applications. The
[full-task protocol](music-major-baseline-plan-v1.md) and
[optional configuration](../../configs/music-major-v1.json) preserve the earlier
implementation and all historical results. Additional whole-donor reference
deletions and subject-level readout bootstraps are included. All 34 MuSiC folds
and all three seeds of 34 MuSiC2-T folds now pass independent sealed score replay.
The [result report](music-major-baseline-results-v1.md) includes every main score,
algorithm SD and paired fixed-prediction sensitivity range. All state, clinical
and actual-reference-deletion attempts and their complete-grid analyses have
finished. Blood uncertainty refits the supervised readout in 2,000 paired subject
resamples; islet analyses retain both reference scopes and all three gene panels
and nested subject sizes. Primary matched timing alternates GPGA, DSSC, MuSiC
and MuSiC2 in one exclusive allocation, with three fresh-process cold starts,
five new fixed-input solves and exact original-prediction replay. These comparisons
retain opposing task rankings and all stopping and input-support limitations.
All 64 matched worker blocks and 16 method-by-dataset groups now pass complete
three-cold/five-query repetition and original-prediction replay. Final timing,
RSS, the 12 native panel ledgers and all 27 panel-by-subject-size settings have
been adopted with full artifact hashes and source-specific receipts.

Native single-cell references, measured-RNA-library adapters and MuSiC2
reference-control adapters are separately named. Source-derived computational
probes never count as independent biological samples. MuSiC's completed native
return and MuSiC2's outer stopping flag have different meanings. The original
native-input audit below remains the historical record, rather than a claim
that technical-reference adaptation is universally impossible.

### Earlier native-input audit and measurements

The pinned author MuSiC kernel completed all original Kang16/Baron4 folds.
Source-yield RNA conversion gives macro RMSE 0.045207/0.037222, compared with
the existing GPGA values 0.037293/0.021210. Native cell fractions are retained
separately. The conversion assumes original-panel source cell RNA yields
transfer to the query; it does not supply target cell counts or condition-specific
RNA yields.

These are **MuSiC initial estimates, not MuSiC2 results**. The original main
interface lacks the two-condition cohorts required by `music2_prop`; technical
RNA references are not relabeled as biological cells or donors. Native MuSiC2
completed all 48 original-state calls: eight donors, 200 original queries,
three fixed seeds, and two declared cohort settings. MSE area is
0.006683 +/- 0.000465 for the original cohort and 0.005634 +/- 0.000214 with
actual training-donor auxiliary pseudobulks, versus the existing GPGA 0.016622
and DSSC paper-PCC 0.012971. Both MuSiC2 settings also have lower excess-error
and L1-drift areas. These results do not support a GPGA state-error advantage.

All calls have finite complete predictions; author stopping flags hold for
3/24 and 15/24 calls, respectively. Thirty post-fit null-list export errors
were repaired from sealed native RDS files without refitting, retaining the
original failures and stopping flags. The original cohort's resampled control
design has at most two rows for six type-specific coefficients; it remains a
limited-input diagnostic. The auxiliary setting additionally uses training-side
stimulated expression. Both use known condition groups and batch queries, and
neither is a matched single-query replacement. No partial-donor or successful-seed
subset was substituted for the declared full-grid result. See the
[dedicated report](music2-baseline-results-v1.md) for complete scores and limits.

## DSSC as a major structural-adaptation comparator (2026-12-13)

DSSC is now a priority main comparator for reference adaptation using expression
relationships. Its [major-baseline protocol](dssc-major-baseline-plan-v1.md)
requires full reference-scored tuning, a defensible input panel, matched efficiency,
paired errors, state/reference stress tests and real downstream applications.
The existing [four-task quick-search results](dssc-four-datasets-results-v1.md)
remain a preliminary setting; a zero-graph selection and capped positive-graph
fits are disclosed. This designation does not certify missing experiments or
modify the manuscript. Program-count and enrichment analyses retain their
GPGA-specific interpretation.

The [independent major-comparator evidence report](dssc-major-baseline-results-v1.md)
contains the complete full-grid 34-fold main evaluation, replay of all 510 stored
setting/initialization records, paired grouped errors, per-type errors and the
original 200-query state challenge. Blood (156 subjects) and both islet reference
scopes (89 fitted subjects; 77 with HbA1c) now include DSSC, with 2,000 paired
subject resamples and refitted blood readouts. Core and full islet results are
retained together. Matched efficiency is tracked in the report's readiness table.
Default native CV fits masked, unlabeled query expression and scores reference
recovery; it excludes query donors from the reference and never uses evaluation
proportions or downstream phenotypes. Exploratory query-count and fixed-signature
controls assess the interpretation of DSSC's state advantage. The optional
certified score-ceiling search preserves the original selection criterion and
first maximum; main-fold and clinical prediction equivalence are checked before
adoption. Paper insertion remains pending review.
