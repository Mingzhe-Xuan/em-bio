# CSPA: English MDPI journal manuscript

`manuscript.tex` is the complete English article; `supporting-information.tex`
contains derivations and extended numerical results. The scientific manuscript
uses the supplied MDPI **ACS reference-style** template. ACS here identifies
MDPI's citation style. The journal option remains `journal` until a target
MDPI journal is chosen. Authorship, affiliations, corresponding address,
funding, CRediT roles, and conflict declarations are explicit author fields to
complete before actual submission; no personal details have been invented.

The title is **Count-Supported Program Adaptation for Multi-Reference RNA
Deconvolution**. CSPA is the manuscript name for the existing, unchanged
`shared_count4` pipeline. The Chinese research draft and all earlier methods,
optional settings, result reports, and negative evidence remain intact.

The argument follows the problem-to-method-to-validation progression used by
MuSiC: a biological measurement ambiguity motivates a specific statistical
design, the design is stated mathematically, and each empirical section tests
a distinct part of it. Prose and vector figures are newly authored. The article
centers count-informed adaptation as a working statistical model and uses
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

Generated PDFs/SVGs, LaTeX auxiliary files, review images, and build logs are
ignored. A verified deliverable set is placed in the local `output/pdf/`
folder and linked from the completion report. Source commits contain only
research content, code, and compact publication summaries.
