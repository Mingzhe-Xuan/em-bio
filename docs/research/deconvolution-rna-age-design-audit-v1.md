# Can mixed-tissue RNA renewal be separated from cell composition?

This is a biological problem and data-feasibility audit after the [paired-source prediction failure](deconvolution-paired-predictivity-results-v1.md). It remains within deconvolution and uses RNA count measurements; images are not required. No new RNA-age model or actual RNA-age matrix has been fitted in this audit.

The question is quantitative: **when a mixed tissue's newly labelled RNA fraction changes, which cell types changed their RNA renewal, and how much of the apparent change comes from composition?** Total RNA abundance alone does not answer this. A measured labelling channel adds information, but its interpretation and identifiability must be established before selecting an EM model.

## A checked biological confounding example

Under a stated steady-state single-pulse model, a gene with cell-type half-life h[k] retains old-RNA fraction `r[k]=2^(-t/h[k])` after labelling duration t. If w[k] is the gene's RNA contribution from each type, the mixed old fraction is `Q=sum_k w[k]*r[k]`. Applying a single-component formula yields `h_apparent=-t*ln(2)/ln(Q)`.

Two types have unchanged half-lives of **1 h and 8 h**, with a 2 h pulse:

| Gene-specific RNA contributions | Mixed old fraction | Apparent mixed half-life |
|---|---:|---:|
| 0.8 / 0.2 | 0.36817928 | 1.38742473 h |
| 0.2 / 0.8 | 0.72271713 | 4.26897077 h |

The apparent half-life changes while both underlying rates stay fixed. This exact small mathematical example was checked locally; it is not an experimental result or a new mixture theorem. The weights are **gene-specific RNA shares**, not cell-number fractions. During infection or stimulation, steady-state assumptions can fail, so the primary biological readout should initially be a calibrated renewal fraction; a half-life interpretation requires separate justification.

## A candidate generative model and its limits

Let `phi[g,k]` be normalized total-RNA type signatures on a defined panel, `theta[i,k]` sample RNA-source shares, and `q[g,k]` a type/gene probability of a positive labelling call within a specified biological condition. An initial observed-count model is

`P(g,tag=1|i)=sum_k theta[i,k]*phi[g,k]*q[g,k]`,

`P(g,tag=0|i)=sum_k theta[i,k]*phi[g,k]*(1-q[g,k])`.

It requires `tag-positive + tag-negative = total`, with integer raw counts and aligned axes. State-specific reference signatures and q are allowed; different infection times must not be pooled under an unexplained common q.

Latent read type gives ordinary EM responsibilities proportional to the corresponding component terms. The M-step updates each theta from assigned total counts and each q from assigned positive/total counts across samples. These are standard mixture updates, **not a sufficient algorithm novelty claim**. If tag assignment is uncertain, a further measurement likelihood must link raw conversion evidence to transcript age rather than treating inferred age as truth. Joint proportion/activity uncertainty and appropriate alternatives still require derivation and benchmarking.

With known theta, the conditional tag fraction for gene g has design rows `rho[i,g,k]=theta[i,k]*phi[g,k]/sum_l theta[i,l]*phi[g,l]`. A single mixture cannot identify K independent type-specific q values. Multiple diverse mixtures can identify them when the relevant design has full column rank; types with zero/negligible expression remain unsupported. A small numerical example checked full-rank recovery and a single-mixture nullspace counterexample. This is a design requirement, not a new identifiability theorem. If phi is unrestricted and unknown, or all mixtures have the same composition, adding an EM loop does not solve the ambiguity.

Moreover, a raw positive call obeys a relation such as `q_tag=e_background+(e_detection-e_background)*R_new`. Unknown detection efficiency and true renewal can be confounded. Converted UMIs, corrected posterior counts, and true molecular ages must remain distinct.

An optional, more biologically constrained version would link multiple labelling durations through `R_new[g,k,t]=1-exp(-delta[g,k]*t)` **within a justified steady-state condition**, while allowing each sample its own composition. Conditional expected old/new counts o[i] and n[i] give the rate Q-function `Q(delta)=-delta*sum_i o[i]*t[i]+sum_i n[i]*log(1-exp(-delta*t[i]))`. Its derivative is monotone and its Hessian nonpositive, permitting a one-dimensional rate M-step with explicit zero/infinite boundaries. A small known-assignment example checked its derivatives, concavity and rate recovery. This is a proposed coupling to measured RNA kinetics, not an implemented algorithm or novel root-finding result. Different detection efficiencies across libraries still need independent calibration or raw conversion evidence; multi-time-point data alone do not excuse that assumption.

## Public data: metadata verified, numerical readiness not established

Four series records, four official supplement listings/file lists, and **all 93 GSM brief metadata records** were retrieved with bounded static requests and recorded SHA-256 provenance. The sample/file audit contains 97 successful records including the four file lists. No actual count matrix was downloaded or parsed locally.

| Candidate | Verified public listing | Concrete unresolved requirements |
|---|---|---|
| [GSE141851, scNT-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE141851) | 38 GSM records; 28 C/T file pairs plus other assay/control files; archive 172,615,680 bytes | Labels/biological replicate mapping, conversion calibration, aligned matrix axes and count integrity still need actual verification |
| [GSE279651, bone marrow scIVNL-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE279651) | 12 GSM records; 11 new/total pairs; archive 256,225,280 bytes | Raw tag semantics versus corrected counts; author cell annotations; mice versus batch/time units; reference control has no processed supplement |
| [GSE280764, small-intestine scIVNL-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE280764) | Five GSM records; four new/total pairs; archive 493,424,640 bytes | Same channel/annotation requirements; time points are not independent replicate cohorts; reference control has no processed supplement |
| [GSE249405, scNT-seq2/spatial NT-seq](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE249405) | 38 H5AD files within a 7,161,559,040-byte superseries archive; selected single-cell files can be fetched separately | Actual layer/obs schema, labels, mice versus sections, raw versus corrected counts; image files are unnecessary |

Three concrete integrity findings affect any loader:

- [GSM4512669](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM4512669) documents labelled **C** and unlabelled **T** UMI matrices. Here total is C+T; T must not be treated as total. KCl 0 min still has a 2 h 4sU pulse.
- [GSM8577499](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8577499) lists files named new and total, while one processing description refers to old-RNA files. The naming/description inconsistency must be resolved against actual counts and source code, including `new<=total`; the `0h` title denotes post-infection timing, not an unlabelled control. [GSM8577506](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8577506) and [GSM8605581](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM8605581) are reference samples with no processed supplementary file.
- [GSM7945725](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7945725) describes Dynast count layers for spliced, unspliced, labelled and total RNA. Its single-cell H5AD is **134,600,178 bytes**. The description does not prove that cell-type labels or corrected NTR are present in the actual file.

Twelve GSM libraries must not be reported as twelve independent mice. Public text does not yet establish the required animal/section grouping. Source annotations and kinetic estimates would also be assay/model-derived reference measurements, not independent exact truth.

## Existing methods constrain the contribution

[GRAND-SLAM](https://doi.org/10.1093/bioinformatics/bty256) already models nucleotide-conversion evidence as an old/new binomial mixture and estimates NTR uncertainty. [grandR](https://www.nature.com/articles/s41467-023-39163-4) and [bakR](https://rnajournal.cshlp.org/content/29/7/958.full) already address kinetic analysis and biological variability. Basic age-mixture EM, generic uncertainty propagation or nonlinear half-life conversion cannot be our contribution.

The 2026 [spatial NT-seq/RNAkinetoScope study](https://www.nature.com/articles/s41593-026-02420-y) already analyses RNA kinetics and separately applies cell2location for cell-type mapping. Its kinetic workflow includes labelling correction and neighbourhood/cluster analysis. These features must be treated as prior work; our limited source audit does not establish that joint type-specific turnover is absent everywhere in that project or literature.

Static source checks add two practical constraints:

- The scIVNL paper's original GitHub address returned 404. The [published Zenodo release](https://zenodo.org/records/15878358) remains available: 43,773 bytes, publisher MD5 `3dd0c54f274a24e7e898bc01099c5d4b`, local SHA-256 `0eaaccc2c00c75943e37570c0fe335598fed9fa94cc3d140714e4322ccbf8a43`. Fourteen static R/Python/README files were checked without execution. The archive identifies the repository as scnasRNA-seq. Its cell-annotation scripts load author-local Seurat objects; those annotation objects are not contained in this code archive. The source acknowledgement identifies Dynast-derived conversion/estimation code.
- [RNAkinetoScope at b5cd23a](https://github.com/hongjie7/RNAkinetoScope/tree/b5cd23a475e9fa9d988514b0ea65694e08b90594) was checked across nine static files with Git blob and SHA agreement. It expects supplied groups/layers and supports group/metacell kinetics; this is not proof that public H5ADs already contain the required labels. No author code was executed.

## Next concrete gate

Before implementing the candidate model, inspect actual numerical data **under Slurm**. A bounded first probe can use the bone-marrow baseline pair (new 6,389,045 bytes; total 12,212,423 bytes) or the single 134.6 MB P7 H5AD. Validate full source bytes, exact sparse/dense schema, integer versus corrected values, nonnegative/disjoint or subset relations as appropriate, gene/cell identity, labels, biological-unit metadata, and conversion controls. No complete benchmark exists until these gates pass.

After that, test composition-only changes and genuine within-type renewal changes separately, with identifiable mixture designs and source/query biological separation. Compare against total-RNA deconvolution followed by conditional tag regression, the relevant kinetic workflow, and joint versus fixed-composition versions. Any later foundation-model comparison must receive the same observed channels and information budget. A positive controlled pilot would still need independent biological validation and a technically substantive improvement beyond standard expanded-mixture EM before a top-conference story could be justified.
