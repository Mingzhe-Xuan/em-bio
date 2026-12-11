# Gene program-guided adaptation: manuscript positioning

The manuscript is titled **Gene Program-Guided Adaptation for Multi-Reference
RNA Deconvolution**. GPGA abbreviates Gene Program-Guided Adaptation;
the scientific configuration remains `shared_count4`.

The introduction follows a biological inference problem: tissue expression
changes mix cell-type RNA contributions with transcriptional changes within
types. Existing reliability weighting, reference integration, and expression
estimation motivate a structured adaptation model. Gene programs specify shared
multiplicative changes; program-conditioned inference uses within-program
contrasts; adapted yields recover type-level RNA contributions. Conditional
reference counts and standard MAP-EM learn the partition used in this framework.

## Related work and the modeling choices

| Prior work | Verified role | Connection to the present model |
|---|---|---|
| [BEDwARS](https://doi.org/10.1186/s13059-023-03007-7) | Joint signature/contribution estimation with reference-informed uncertainty | Context for the regularization of expression adaptation |
| [BLEND](https://doi.org/10.1186/s13059-025-03765-6) | Individualized references within convex hulls of observed type-specific profiles | Strong multi-reference comparator; program amplitudes provide an additional adaptation structure |
| [Linear-signature deconvolution](https://doi.org/10.1038/s41467-019-09990-5) | Uses relationships among gene expression profiles to recover mixture components | Precedent for using expression structure in deconvolution |
| [CountClust](https://doi.org/10.1371/journal.pgen.1006599) | Count-based grade-of-membership modeling of transcriptomic samples | Established statistical tools for expression structure learning |
| [scHPF](https://doi.org/10.15252/msb.20188557) | Hierarchical Poisson factorization for expression signature discovery | Established count-based discovery of latent expression structure |

The task-specific design connects a gene partition to nuisance-parameter sharing
in deconvolution. Its reference model allows type-specific source allocations;
its query model imposes amplitudes shared across templates. The latter is an
additional working approximation. Functional annotation describes the groups,
and quantitative experiments evaluate their use in inference.

For a fixed nonempty partition, the conditional estimator and RNA readout can
be stated independently of the grouping algorithm. Existing count/log/random
group comparisons test specific alternative partitions. Their results support
the evaluated implementation within the recorded tasks and budgets. Priority
and broader generality require comparison with the relevant structured models
under their own assumptions and evaluation settings.

## Writing and evidence

The contribution is stated affirmatively as program-guided reference adaptation
coupled to conditional composition inference and matched RNA accounting.
The abstract and introduction foreground that design, then describe the
count-based learner as its implementation. The empirical summary reports four
fixed development benchmarks and the lowest error on two among compared methods.
Results, sampling levels, negative evidence, and model qualification are retained.

Both English editions use the same introduction and abstract; the Chinese
[research draft](../paper/draft.md) follows the same logic. The
[claim-to-evidence map](../paper/english/claim-evidence.md) connects model choices
to the existing analyses. Four additional references have primary-paper and
DOI metadata verification in
[the reference registry](../paper/english/reference-verification.json).

## Verified delivery

The compiled source is `6d159d61f0f2360d65b2a541952b67a0a1448ec9`.
Both main English editions cite all 53 verified references. All 66 PDF pages
were rendered and visually inspected. Both compact figure styles were rendered
from `582e89af42c970a937f1e2ca195bc08c45cac930` with GPGA labels; all ten figure
pages preserve their original numerical content.

- [MDPI Nature-figure article](../../output/pdf/cspa/manuscript-nature.pdf): 16 pages.
- [MDPI ICML-figure article](../../output/pdf/cspa/manuscript-icml-figures.pdf): 16 pages.
- [Supporting information](../../output/pdf/cspa/supporting-information.pdf): 8 pages.
- [ICLR paper](../../output/pdf/cspa-iclr/cspa-iclr2027.pdf): 8 main pages, 26 total.
- [Editable MDPI source and compilation](../paper/english/README.md): all 37 archive files and 35 compiler inputs match.
- [Editable ICLR source and compilation](../paper/iclr/README.md): all 35 archive files and 28 compiler inputs match.

The output folders retain the standalone archives, source reproduction proofs
and artifact checksums. The pre-framing and pre-renaming deliveries are archived
under `revisions/before-program-guided-intro-20261211/` and
`revisions/before-gpga-rename-20261211/` in each folder. Current prose, figure
labels and tables consistently use **GPGA (Gene Program-Guided Adaptation)**.
The internal identifier `shared_count4` and legacy `cspa` file paths preserve
experiment traceability. All experimental values, mathematical objectives and
scientific code remain unchanged; no scientific experiment was rerun for this
naming revision.
