# Final editorial review

The compiled article has 34 pages, five main figures and one main table
(22 figures and 21 tables including appendices). Build: Slurm `4797`, source
`1df380488f163cd960a095249f7b413f7b364d45`.

| Requested change | Verified final placement |
|---|---|
| Introduction | Seven narrative paragraphs answer significance, reference heterogeneity, confounding, program sharing, count-supported structure learning, conditional inference and empirical findings. Figure 1 and its caption/crop are preserved. |
| Dataset scope | Three benchmarks throughout text, protocol, comparisons and diagnostics; the excluded dataset and its citation are absent from the compiled article. |
| Islet application | Section 5.1 and Appendix J.1 report GPGA associations and panel/reference sensitivity only. |
| Ablation | Figure 3 contains Baron grouping and capacity side by side. Figure 6 contains the other benchmarks in Appendix D. All random bars use five-seed means and sample standard deviations, without seed dots. |
| Perturbation | Appendix E contains the state construction, aggregate results, all variants and donor curves. |
| Efficiency | Appendix I contains the full timing subsection, figure, measurement protocol and earlier resource ledger; Setups retains a short pointer. |
| Appendix pointers | References display only the appendix number. All twelve PDF GoTo targets resolve to the corresponding headings. |
| RMSE notation | Captions and axis/colorbar labels state RMSE (%). Table cells, ticks and heatmap annotations show plain numbers. Narrative estimates retain percent signs. |
| Main comparison summary | Avg. is the unweighted mean of the three unrounded dataset errors. Every numeric column marks the best value in bold and the second-best with an underline. |
| Main DSSC row | Dataset point estimates retain the original complete-fold aggregation; no standard deviations or additional caption note. |
| Functional figure | Figure 4 retains source allocation and term recurrence. The example-term panel is removed; the functional conclusions remain in Section 4.4. |
| Evaluation organization | Section 4.1 gives brief setups; Appendix B contains the detailed protocols and metrics. |
| Conclusion | Section 6 contains one paragraph summarizing the formulation and core results. |

All 34 pages were visually checked after simplifying RMSE unit labels.
RMSE tables and all eleven RMSE figures show percentage units once in captions
or axis/colorbar labels. Numeric entries, ticks and heatmap cells have no percent
suffix; prose retains the original percentage estimates. All narrative sections,
including the seven-paragraph introduction, are unchanged. The original 33 main
scores, 11 unrounded averages, four ranking pairs and 31 raw evidence members
are preserved. All twelve appendix links and both schematic crops remain valid.
No clipped labels, overlapping elements, figure-only pages or large float gaps
remain. Four pdfLaTeX passes and one BibTeX pass succeeded, with no overfull
boxes, unresolved references/citations or missing glyphs.

The producer verified numerical exports against their original sealed records.
No estimators were refitted. The Nature manuscript's 115 protected files retain
their original hashes. [Build details](BUILD.md),
[provenance](evidence-manifest.json) and [source data](source-data.zip) accompany
the [article](draft.pdf).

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
