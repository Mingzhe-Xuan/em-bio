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

Authors, affiliations, funding and final release accession identifiers require
the authors' completion before submission. Results and references are populated.
