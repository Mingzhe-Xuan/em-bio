# Compiled ICLR revision

- [Article](draft.pdf): 37 pages, including references and appendices.
- Four main figures and one main comparison table; 22 figures and 23 tables in total.
- Immutable Slurm job 4806, source `2c3ea5db56d1313dad4329c4fde47237f77590aa`.
- Four pdfLaTeX passes and one BibTeX pass succeeded; no overfull boxes,
  unresolved references/citations or missing glyphs.
- The main table includes 13 methods and 39 method--dataset entries. The original
  33 estimates and four best/second-best ranking pairs are preserved. MuSiC2-T
  includes sample SD over three inference seeds.
- Source data, original macro weights, clinical endpoints, and matched timing
  were checked against their sealed producers. Estimators were not refitted.
- All 37 pages were visually reviewed. The final donor-state figure uses a
  common range covering every displayed curve. Twelve appendix PDF links pass.
- The editable sections, tables, PDF/SVG figures and bibliography are local.
  Run `python compile.py` here with pdfLaTeX/BibTeX on PATH, or supply `--tex-bin`.
- [Evidence index](evidence-manifest.json), [integration report](music-integration.json)
  and [source data](source-data.zip) identify the original results and this build.

PDF SHA-256: `51b2574cb8a2d3f5f0c651cc59ff240cd5cca82a345b95e9c4259ee7cf7f65d2`. The copy in
`output/pdf/gpga-drafts/manuscript-iclr.pdf` is byte-identical.
