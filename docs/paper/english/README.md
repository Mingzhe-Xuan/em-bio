# GPGA: English MDPI journal manuscript

`manuscript.tex` is the complete English article; `supporting-information.tex`
contains derivations and extended numerical results. The scientific manuscript
uses the supplied MDPI **ACS reference-style** template. ACS here identifies
MDPI's citation style. The journal option remains `journal` until a target
MDPI journal is chosen. Authorship, affiliations, corresponding address,
funding, CRediT roles, and conflict declarations are explicit author fields to
complete before actual submission; no personal details have been invented.

The title is **Gene Program-Guided Adaptation for Multi-Reference RNA
Deconvolution**. GPGA abbreviates Gene Program-Guided Adaptation and retains the existing, unchanged
`shared_count4` pipeline. The Chinese research draft and all earlier methods,
optional settings, result reports, and negative evidence remain intact.

The argument follows the problem-to-method-to-validation progression used by
MuSiC: a biological measurement ambiguity motivates a specific statistical
design, the design is stated mathematically, and each empirical section tests
a distinct part of it. Prose and vector figures are newly authored. The article
centers program-guided adaptation and conditional composition inference, with
count modeling supplying the learned sharing structure. It uses
scoped affirmative claims supported by the recorded experiments.

## Files and provenance

The compiled article, supporting information, two style galleries, and editable
source archive are described in the [completed manuscript notes](release-notes.md).

- `Definitions/`: byte-identical files extracted from the user-supplied
  `../MDPI_template_ACS.zip`, SHA-256
  `f6d5ae546a3d246bd73ee1dbaefc60a8b7398496ef7cfc8e10b7cc83d26067b7`.
  The class and publisher assets retain their original notices.
- `references.bib`: verified primary method, dataset, statistical, annotation,
  and software references. `reference-verification.json` records the DOI and
  metadata source for each entry. Crossref metadata were checked against titles;
  published BLEND, EMixed, and SQUID records supersede preprint citations.
- `evidence.json`: compact author-curated manuscript summaries, with scientific
  report provenance and pins for the two original biology tables. These are
  publication table/figure inputs, not raw study data or operational logs.
- `claim-evidence.md`: the contribution and claim-to-experiment map.
- `../../../scripts/manuscript/`: reproduction, validation, vector rendering,
  timing-table formatting, and Slurm-only PDF compilation.

## Figures and build

The introduction develops the composition/state ambiguity, prior reference
strategies, biological program motivation, structured adaptation, and the
reference-count learner in that order. CountClust and scHPF provide statistical
context; BEDwARS and linear-signature deconvolution broaden the related work.
The modeling and empirical contribution is stated through affirmative,
task-specific claims. See the [framing notes](../../research/program-guided-framing.md).

The current Method uses the same actual template index in both stages and
direct conditional multinomial models. Supplementary Methods give the MAP-EM
objective, count-weighted KL interpretation and equivalent profiling argument;
the optional Poisson interpretation is confined to the supplement. This is an
equivalent description of the existing algorithm and does not refit experiments.

The same five panel compositions are rendered first in Nature style and then
in ICML style. Data, axes, method subsets, gene groups, term selection, and
qualification rules are fixed between styles. Nature uses compact sans-serif
type and fine strokes. ICML uses serif type, stronger strokes, and redundant
point symbols for two-column use. All figures are vector PDF/SVG; no generative
image model is used. The original first control case fixes the biological
example. Its enrichment display takes the eight terms with the lowest minimum
ordinary adjusted q-value over programs, with alphabetical tie-breaking.

Use the Slurm commands in the plotting module README. Compilation produces
`manuscript-nature.pdf`, `manuscript-icml-figures.pdf`, and
`supporting-information.pdf`, plus separate five-page style galleries. Main
figures use the template's full-width figure mechanism. Float limits are two
per page; final page review checks whitespace, caption placement, proximity to
related text, clipping, citations, and typography. The build uses the original
template without modifying `mdpi.cls`.

The local directory exposes the exact compiled `.tex` sources, bibliography,
original publisher assets, `tables/`, and both PDF/SVG figure sets in
`figures/nature/` and `figures/icml/`. With Python and TeX Live installed,
compile all three PDFs directly from the project root:

```powershell
F:/Anaconda/python.exe docs/paper/english/compile.py --tex-bin F:/texlive/2025/bin/windows
```

Outputs are written under `docs/paper/english/build/`. On another computer,
copy this complete directory and run `python compile.py` within it. The same
script is used for the delivered PDFs. It never regenerates figures, overwrites
user edits, or reads experimental data. Actual production compilation in this
workspace uses Slurm, as required by the project rules.
Original publisher EPS logos are converted explicitly with TeX Live's
`epstopdf` into `build/Definitions/`; TeX runs with `-no-shell-escape` and the
original `Definitions/` assets remain byte-identical.

Generated PDFs/SVGs, LaTeX auxiliary files, review images, and build logs are
ignored. A verified deliverable set is placed in the local `output/pdf/`
folder and linked from the completion report. Source commits contain only
research content, code, and compact publication summaries.

## Biological applications

The main application section and compact figure connect GPGA to islet glycemic
associations and subject-held-out blood immunophenotype prediction. Complete
method comparisons, scale grids, reference-design sensitivities and readout-refit
intervals are retained in the supporting information. Blood readouts explicitly
use training-donor flow labels. `applications-evidence.json` records the adopted
aggregate inputs; the source archive includes all vectors for direct compilation.
