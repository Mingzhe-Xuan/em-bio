# English manuscript figures and build

Both production builders accept optional `--applications <completed-run>`.
The separate application producer is verified against the paper's aggregate
`applications-evidence.json`, including every vector's full size and SHA-256.
The main application figure and unchanged full supplement displays are staged
alongside the five original manuscript figures. Source archives include those
assets and the publication evidence; direct `compile.py` requires no server or
research data. Omitting this option preserves the historical builder behavior.

`review_applications.py --mdpi <build> --iclr <build> --figures <application-run>
--output <fresh-review>` verifies both builders and all artifact hashes, checks
the nine-page ICLR main limit and the main 55-reference bibliography, and exports
all PDF pages plus contact sheets for visual inspection. It requires Slurm;
its successful structural receipt is not a substitute for visual review.
The separate supplement bibliography is checked against its own actual cited
source keys; it need not cite every entry in the shared bibliography file.

The additional editable ICLR edition is in `docs/paper/iclr/`. Its local
`compile.py` builds the exact paper inputs without regenerating user-edited
sources or figures. `build_iclr.py` stages that same self-contained tree and
the verified ICML vector assets for production compilation through Slurm.
`audit_iclr.py` checks template preservation, references, cross-references,
publication values, and the existing journal edition.

`aligned.py` provides the optional `render.py --layout aligned` layout. It uses
equal plotting rectangles for comparable panels, panel letters without repeated
headings, horizontal or wrapped ticks, dedicated colorbar gutters, and compact
legends. Biology retains its complete heatmap, eight fixed-ranked terms, all
20 cases and the same recurrence counts; its case-support matrix is transposed
to use the page width. Both vector styles use identical evidence and panel
semantics. The default `--layout original` remains available. Real rendering,
including a layout-only revision, still runs through Slurm.

The current paper uses **GPGA (Gene Program-Guided Adaptation)**. Render with
`--method-name GPGA` to change the visible method labels without changing the
frozen evidence, numeric artists, colors or source identifiers. The original
`--method-name CSPA` default remains for historical reproduction. The journal
builder reads the paper's method macro, checks it against the figure manifest,
and applies the same name to the generated timing tables.

This module renders the fixed, adopted CSPA manuscript evidence. It does not
refit a deconvolution method, change a benchmark, choose a capacity, or rerun an
enrichment test. `render.py` produces two complete vector figure sets from the
same numeric data and panel specifications: Nature-style sans-serif figures
and ICML-style serif figures. `build.py` compiles the original MDPI ACS class
with either set and the supporting information.

`docs/paper/english/compile.py` directly compiles the exposed editable MDPI
sources into both article styles and the supporting PDF without changing input
files. `build.py` stages the verified compact vectors and timing tables, then
calls that exact script inside Slurm and packages it with the standalone source.

Install optional local review dependencies in an isolated environment with
`python -m pip install -e ".[manuscript]"`. The real server figure jobs reuse
the recorded scientific environment; TeX is a separate task-only installation.

Inputs are the author-curated aggregate `docs/paper/english/evidence.json`, the
SHA-pinned original source-allocation/enrichment tables under `--storage-root`,
and the manuscript sources. Output is a new ignored result directory with
PDF/SVG figures, style review galleries, TeX tables, compiled manuscripts,
dependency/build logs, and a SHA-256 manifest. Existing artifacts are never
overwritten: use a fresh output directory for each revision.

Real evidence rendering and compilation require `SLURM_JOB_ID`. Synthetic
software tests can import the validation and table-formatting functions.

```bash
python scripts/manuscript/render.py \
  --evidence docs/paper/english/evidence.json \
  --storage-root /path/to/task-storage --output /path/to/new-result/figures \
  --layout aligned --method-name GPGA
python scripts/manuscript/build.py \
  --source docs/paper/english --figures /path/to/new-result/figures \
  --output /path/to/new-result/build --tex-bin /path/to/tex/bin
```

Both styles retain the same axes, data, displayed terms, method subsets, and
qualifications. The Nature style uses fine axes and compact sans-serif labels;
the ICML style uses serif labels, stronger strokes, and shape-redundant marks
suited to a two-column figure. All graphics are original vector layouts, with
small lettered panels and readable captions. The method diagram is explicitly
schematic. The default article uses Nature-style figures; a second MDPI PDF
uses the ICML-style set for direct visual comparison.

`review.py` is a local PDF-inspection utility (PyMuPDF, with optional Poppler).
It exports every page and checks text bounds, unresolved glyph/reference tokens,
actual bibliography labels, and the main-paper limit of two figure captions and
two table captions per page. Human inspection of every exported page remains
the acceptance step for whitespace, proximity, overlap, and visual quality.

Successful builds also create `cspa-manuscript-source.zip`, a standalone TeX
source package with the original publisher assets, bibliography, generated
tables, both vector figure sets, and compilation instructions. Runtime logs
and producer manifests are excluded. The final build receipt hashes this
archive alongside the three compiled PDFs.
