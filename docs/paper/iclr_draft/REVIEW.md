# Final editorial review

The compiled article has 34 pages, five main figures and one main table
(22 figures and 21 tables including appendices). Build: Slurm `4795`, source
`b1807fb9bd31487c064df8e6ad81f23d205cf074`.

| Requested change | Verified final placement |
|---|---|
| Introduction | Seven narrative paragraphs answer significance, reference heterogeneity, confounding, program sharing, count-supported structure learning, conditional inference and empirical findings. Figure 1 and its caption/crop are preserved. |
| Dataset scope | Three benchmarks throughout text, protocol, comparisons and diagnostics; the excluded dataset and its citation are absent from the compiled article. |
| Islet application | Section 5.1 and Appendix J.1 report GPGA associations and panel/reference sensitivity only. |
| Ablation | Figure 3 contains Baron grouping and capacity side by side. Figure 6 contains the other benchmarks in Appendix D. All random bars use five-seed means and sample standard deviations, without seed dots. |
| Perturbation | Appendix E contains the state construction, aggregate results, all variants and donor curves. |
| Efficiency | Appendix I contains the full timing subsection, figure, measurement protocol and earlier resource ledger; Setups retains a short pointer. |
| Appendix pointers | References display only the appendix number. All twelve PDF GoTo targets resolve to the corresponding headings. |
| RMSE notation | Absolute composition RMSE is expressed as a percentage in the abstract, prose, all RMSE table entries and eleven RMSE figures, including ticks and heatmap annotations. Scientific values and raw source-data fields remain unchanged. |
| Main comparison summary | Avg. is the unweighted mean of the three unrounded dataset errors. Every numeric column marks the best value in bold and the second-best with an underline. |
| Main DSSC row | Dataset point estimates retain the original complete-fold aggregation; no standard deviations or additional caption note. |
| Functional figure | Figure 4 retains source allocation and term recurrence. The example-term panel is removed; the functional conclusions remain in Section 4.4. |
| Evaluation organization | Section 4.1 gives brief setups; Appendix B contains the detailed protocols and metrics. |
| Conclusion | Section 6 contains one paragraph summarizing the formulation and core results. |

All 34 pages were visually checked after rewriting the introduction.
The seven paragraphs follow the scientific questions and connect each modeling
choice to the problem it addresses. Empirical findings summarize the observed
benefits and performance across settings. Wording follows the recorded academic
writing convention. All 42 figure assets are byte-identical to the reviewed
percentage RMSE build 4790; the concept caption/crop and all experimental sections
are preserved. The 31 raw evidence members, 33 main scores, 11 means and four
ranking pairs remain unchanged. All twelve appendix links resolve correctly.
No clipped labels, overlapping elements, figure-only pages or large float gaps
remain. Four pdfLaTeX passes and one BibTeX pass succeeded, with no overfull
boxes, unresolved references/citations or missing glyphs.

The producer verified numerical exports against their original sealed records.
No estimators were refitted. The Nature manuscript's 115 protected files retain
their original hashes. [Build details](BUILD.md),
[provenance](evidence-manifest.json) and [source data](source-data.zip) accompany
the [article](draft.pdf).
