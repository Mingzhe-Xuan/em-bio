# Compiled ICLR revision

- [Article](draft.pdf): 37 pages, including references and appendices.
- Four main figures and one main comparison table; 22 figures and 23 tables in total.
- Immutable Slurm job 4807, source `7d78065dda9ef90696ec520b73e3a8cecbc555a9`.
- Main benchmark comparison uses plain single-run multi-fold estimates for all
  13 methods. MuSiC and MuSiC2 use the same fixed primary run across datasets;
  Avg. is calculated from unrounded errors. The original 33 estimates are retained.
- Main-table SD, extra method suffixes and duplicate clinical seed rows have
  been removed. Repeated-run provenance remains in the protocol and source data.
- Four pdfLaTeX passes and one BibTeX pass succeeded; no overfull boxes,
  unresolved references/citations or missing glyphs. All pages were reviewed.
- [Evidence index](evidence-manifest.json), [integration report](music-integration.json)
  and [source data](source-data.zip) identify the original results and this build.
- Editable sections, tables, PDF/SVG figures and bibliography are local.
  Run `python compile.py` here with pdfLaTeX/BibTeX, or pass `--tex-bin`.

PDF SHA-256: `ce7bef61f93d313d6304c230fc86e4e68b9b9f5c86b5e3205dbac39dd7683e8e`. Both delivery copies match.
