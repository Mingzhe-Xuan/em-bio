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
| scGPT | Pretrained cell representation / perturbation pipeline candidate | Official perturbation recipe targets genes; chemical dose adaptation is not assumed to exist without inspection |
| scFoundation | Pretrained representation / perturbation pipeline candidate | Public gene-perturbation and other downstream tasks exist; must establish a matched drug-dose response adapter |
| State SE / ST | Pretrained representation / chemical-response pipeline candidate | Public embedding and perturbation interfaces; continuous unseen-dose input and checkpoint overlap still require verification |

Primary implementation sources:

- [GPerturb](https://github.com/hwxing3259/GPerturb)
- [CPA](https://github.com/theislab/cpa)
- [chemCPA](https://github.com/theislab/chemCPA)
- [scGPT](https://github.com/bowang-lab/scGPT)
- [scFoundation](https://github.com/biomap-research/scFoundation)
- [State](https://github.com/ArcInstitute/state)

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
