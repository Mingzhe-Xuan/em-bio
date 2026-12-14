# Text-only manuscript compilation

`build.py` compiles the current editable ICLR sources from an immutable Slurm
export. It copies the PDF/SVG/PNG figures and source-data archive from an
SHA-pinned completed manuscript build, without regenerating tables, figures,
statistics or estimator outputs. It preserves current author edits to the
abstract, declarations, preamble and appendix structure.

Inputs are `--parent`, `--parent-manifest-sha256`, `--applications-sha256` and a
new `--output` directory. The applications hash pins the reviewed text edit.
The producer verifies scientific assets, compiles with the article's `compile.py`,
checks PDF text/links/units/layout, renders all pages into contact sheets and
saves full-size previews of the main text and final page. Its compressed result
contains changed artifacts; remaining files are recovered from the verified
parent using their exact sizes and SHA-256 values.

Run `scripts/paper_drafts/text_revision/build.py` through
`scripts/external_baselines/slurm_snapshot.sh`. The article can also be compiled
directly from its directory using `python compile.py` and pdfLaTeX/BibTeX.

`--rename-datasets` applies the ICLR display names Mixtures, Pancreas and PBMC
when redrawing the two grouping/capacity figures and matched efficiency figure.
The source-data archive and all other figures remain byte-identical to the
verified parent. Historical figure naming defaults and the Nature producer are
unchanged. Both PDF and editable SVG versions are exported.
