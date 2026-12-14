# Compiled ICLR revision

- [Article](draft.pdf): 37 pages, including references and appendices.
- Four main figures and one main comparison table; 22 figures and 23 tables in total.
- Main scientific estimates retain Slurm 4807 and the Mixtures/Pancreas/PBMC presentation from Slurm 4809.
- Appendix analysis: Slurm 4811, source `4bb63b31a9347be66949273ce8d7f677d868fd32`.
- Current text-only build: Slurm 4812, source `09b2bba7603ba0fb29f653341b87c300d2e5bd0d`.
- Appendix Table 12 covers all 12 Table 1 comparators on all three datasets.
  It uses 2,000 shared cluster-weight resamples per dataset and the main table's saved runs.
  MuSiC/MuSiC2 use seed 20261214; DSSC uses initialization 1.
- All 39 main scores replay; main estimates, 13 averages and ranking formats are preserved.
  The shared implementation macro now links the anonymous repository from the abstract and
  Reproducibility Statement. Both PDF link locations target the supplied HTTPS URL.
- All 42 scientific figure files and every existing source-data member are byte-identical.
  Four supplementary members retain the paired effects, primary predictions and shared draws.
- Four pdfLaTeX passes and one BibTeX pass succeeded. No overfull boxes, unresolved
  references/citations or missing glyphs. All pages and the expanded table were visually reviewed.
- [Evidence index](evidence-manifest.json) and [source data](source-data.zip) record the analysis.
- Editable author sections, tables, figures and bibliography remain local.
  Run `python compile.py` here with pdfLaTeX/BibTeX, or pass `--tex-bin`.

PDF SHA-256: `b865386beaa81659a8a4923f96970123a0cac811fa4d2188a17f58cdf800cd1b`. Both delivery copies match.
