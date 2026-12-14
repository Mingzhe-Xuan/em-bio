# GPGA: complete ICLR draft

Entry: `draft.tex`. Sections, editable tables, bibliography and local figures are
contained here. `draft.pdf` is the reviewed compiled article with appendices.
The official ICLR 2027 single-column style is retained; this working version has
no page cap. The user outline is `../intro.md` and is preserved.

From this directory, run `python compile.py` locally with pdfLaTeX and BibTeX
on PATH (or pass `--tex-bin PATH_TO_TEX_BIN`). The script builds the bibliography
and resolves citations before replacing `draft.pdf`.
`figure/` contains generated schematics and evidence-based PDF/SVG plots;
`tables/` contains editable evidence tables. `evidence-manifest.json` records the
exact input package and all output hashes. No new estimator experiments are used.

The current editorial version keeps Baron grouping/capacity in the main text,
with additional datasets and measured-state analyses in named, linked appendix
sections. Islet applications report GPGA's association, sensitivity and matched statistical comparisons; blood
comparisons retain their original supervised-readout protocol. The ICLR-only
producer and verification commands are documented in
`../../../scripts/paper_drafts/README.md`; this workflow leaves the Nature draft
and original experiment packages unchanged. `BUILD.md` identifies the compiled
source and `REVIEW.md` records the final visual inspection.

The introduction keeps seven narrative paragraphs: biological significance,
reference heterogeneity, adaptation--composition confounding, program-level
sharing, count-supported structure learning, conditional inference, and empirical
findings. Each paragraph answers its scientific question and motivates the next.
The writing presents the results through a continuous academic argument, with
concrete experimental findings establishing benefits and scope. Avoid habitual
defensive negations, repeated contrast formulas, excessive apposition and
unnecessary colons or dashes.

Authors, affiliations, funding and final release accession identifiers require
the authors' completion before submission. Results and references are populated.

RMSE units appear as (%) in table captions and axis or colorbar labels. Table
cells, ticks and heatmap values show plain numbers; prose estimates retain
their percent signs.

Results 4.4 retains the functional-enrichment summary. Source allocation,
program sizes, functional recurrence and the original two-panel figure appear
in Appendix F. The previous main section is retained verbatim as LaTeX comments
between SAVED MAIN PROGRAM SECTION markers; the active replacement and moved
appendix content are marked separately for restoration.
To restore the earlier layout, uncomment the saved section and comment out the
ENRICHMENT-ONLY MAIN SECTION and MOVED PROGRAM DETAILS blocks.

MuSiC and MuSiC2-T have the same comparison status as the other statistical
baselines in the main table and the state, reference, diagnostic and clinical
analyses. MuSiC2-T denotes the reference-control adapter documented in Appendix C.
Its main-table SD comes from three inference seeds. Matched efficiency uses
a single four-method allocation. The isolated producer is
`../../../scripts/paper_drafts/music_revision/`; `music-integration.json`
records the evidence and numerical checks.
