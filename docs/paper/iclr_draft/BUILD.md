# Compiled ICLR revision

- [Article](draft.pdf): 36 pages, including references and appendices.
- Four main figures and one main comparison table; 22 figures and 23 tables in total.
- Scientific results from immutable Slurm job 4807, source `7d78065dda9ef90696ec520b73e3a8cecbc555a9`.
- Current presentation build: Slurm 4809, source `bdb368473ae85ca90da59e1db9e45185d4d00c02`.
  Dataset names are Mixtures, Pancreas and PBMC throughout the article and figures.
- Main benchmark comparison uses plain single-run multi-fold estimates for all
  13 methods. MuSiC and MuSiC2 use the same fixed primary run across datasets;
  Avg. is calculated from unrounded errors. The original 33 estimates are retained.
- Main-table SD, extra method suffixes and duplicate clinical seed rows have
  been removed. Repeated-run provenance remains in the protocol and source data.
- Four pdfLaTeX passes and one BibTeX pass succeeded; no overfull boxes,
  unresolved references/citations or missing glyphs. All pages were reviewed.
- [Evidence index](evidence-manifest.json), [integration report](music-integration.json)
  and [source data](source-data.zip) identify the original results and this build.
- Figure 4 remains at the top of page 8. The three declarations end on page 8; references begin on page 9.
- Editable sections, tables, PDF/SVG figures and bibliography are local.
  Run `python compile.py` here with pdfLaTeX/BibTeX, or pass `--tex-bin`.

PDF SHA-256: `bc146bbbc29dc30255299f145d150d498459008845b04d27ea413343bfe0e0d8`. Both delivery copies match.

The two grouping/capacity figures and matched efficiency figure were redrawn
with the requested dataset labels, in both PDF and editable SVG. The source-data
archive, numerical results and all other scientific figure assets are unchanged.
