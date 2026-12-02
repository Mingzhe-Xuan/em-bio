# Baseline alignment audit

Status: model suitability review, not experimental results. Every proposed
baseline must pass an actual input/output smoke test before it enters a table
of measured comparisons.

| Method | Role | Current evidence and remaining work |
| --- | --- | --- |
| Empirical nearest dose / adjacent mixture | Statistical distribution baselines | Implemented; preserve observed heterogeneity; real-data pilot pending |
| One-component dose regression | Unimodal statistical baseline | Implemented in the same mixture family; tests passed |
| Two/three-component dose GEM | Candidate | Implemented; synthetic and split tests passed; no real superiority result |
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
tables. No State, scGPT, scFoundation or CellFlow model has yet run in this
project; this audit establishes implementation options, not benchmark outcomes.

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
