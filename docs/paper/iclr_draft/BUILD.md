# Compiled ICLR revision

- [Article](draft.pdf): 36 pages, including references and appendices.
- Four main figures and one main comparison table; 22 figures and 23 tables in total.
- Scientific results from immutable Slurm job 4807, source `7d78065dda9ef90696ec520b73e3a8cecbc555a9`.
- Current text-only build: Slurm 4808, source `58cc345668ed34424f229f4a32b1faa303f4d847`.
  The main islet MuSiC-family comparison paragraph is removed; all 43 scientific assets are unchanged.
- Main benchmark comparison uses plain single-run multi-fold estimates for all
  13 methods. MuSiC and MuSiC2 use the same fixed primary run across datasets;
  Avg. is calculated from unrounded errors. The original 33 estimates are retained.
- Main-table SD, extra method suffixes and duplicate clinical seed rows have
  been removed. Repeated-run provenance remains in the protocol and source data.
- Four pdfLaTeX passes and one BibTeX pass succeeded; no overfull boxes,
  unresolved references/citations or missing glyphs. All pages were reviewed.
- [Evidence index](evidence-manifest.json), [integration report](music-integration.json)
  and [source data](source-data.zip) identify the original results and this build.
- Figure 4 remains at the top of page 8. The three declarations end on page 8; references begin on page 8.
- Editable sections, tables, PDF/SVG figures and bibliography are local.
  Run `python compile.py` here with pdfLaTeX/BibTeX, or pass `--tex-bin`.

PDF SHA-256: `82403e91dd2444a6f7c36166533d7a74e72de421a0462ba3ea82cd0cf8edd370`. Both delivery copies match.
