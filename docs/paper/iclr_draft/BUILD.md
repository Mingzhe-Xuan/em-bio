# Compiled ICLR revision

- [Article](draft.pdf): 34 pages including references and appendices.
- Five main figures and one main comparison table; 22 figures and 21 tables in total.
- Build: Slurm 4797; source `1df380488f163cd960a095249f7b413f7b364d45`.
- Four pdfLaTeX passes and one BibTeX pass succeeded. No overfull boxes,
  unresolved references/citations or missing glyphs. Twelve named appendix
  targets were verified against actual PDF GoTo actions and target headings.
- Numerical exports were compared with their sealed original records.
  All page previews were rendered for visual review.
- [Evidence and data hashes](evidence-manifest.json); [source data](source-data.zip).

The immutable publication parent is Slurm 4580. This revision changes
presentation and dataset/application scope without refitting estimators.
Final visual-review evidence is recorded separately after inspection.

## Pending enrichment-layout build

The editable source now keeps enrichment results in Results 4.4 and moves the
original Figure 4 with allocation/recurrence prose to Appendix F. The old main
section is preserved verbatim in LaTeX comments and restores exactly.

Slurm 4802, source `534f443cdcd7cb7f77264351d62c72cca5935944`, is awaiting
compilation verification. At the last successful check, the sole compute node
was occupied by exclusive timing job 4787. Subsequent SSH interruption prevented
further verification. The current PDF remains the validated build 4797.
See the [handoff](../../agents/enrichment-main-handoff.md) for the exact job,
output, source and safe resume procedure.
