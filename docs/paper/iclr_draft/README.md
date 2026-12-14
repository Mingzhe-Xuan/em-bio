# GPGA: complete ICLR draft

Entry: `draft.tex`. Sections, editable tables, bibliography and local figures are
contained here. `draft.pdf` is the reviewed compiled article with appendices.
The official ICLR 2027 single-column style is retained; this working version has
no page cap. The user outline is `../intro.md` and is preserved.

Build with `python compile.py --tex-bin PATH_TO_TEX_BIN`. Normal pdfLaTeX/BibTeX
commands also work. The agent compiles through Slurm as required by AGENTS.md.
`figure/` contains generated schematics and evidence-based PDF/SVG plots;
`tables/` contains editable evidence tables. `evidence-manifest.json` records the
exact input package and all output hashes. No new estimator experiments are used.

The current editorial version keeps Baron grouping/capacity in the main text,
with additional datasets and measured-state analyses in named, linked appendix
sections. Islet applications report GPGA's association and sensitivity; blood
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
