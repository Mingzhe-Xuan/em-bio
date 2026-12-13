# Final editorial review

The compiled article has 34 pages, five main figures and one main table
(22 figures and 21 tables including appendices). Build: Slurm `4643`, source
`3f89b113efc01ad4c87a9bcd6f55f05e2f2a44ff`.

| Requested change | Verified final placement |
|---|---|
| Dataset scope | Three benchmarks throughout text, protocol, comparisons and diagnostics; the excluded dataset and its citation are absent from the compiled article. |
| Islet application | Section 5.1 and Appendix J.1 report GPGA associations and panel/reference sensitivity only. |
| Ablation | Figure 3 contains Baron grouping and capacity side by side. Figure 6 contains the other benchmarks in Appendix D. All random bars use five-seed means and sample standard deviations, without seed dots. |
| Perturbation | Appendix E contains the state construction, aggregate results, all variants and donor curves. |
| Efficiency | Appendix I contains the full timing subsection, figure, measurement protocol and earlier resource ledger; Setups retains a short pointer. |
| Appendix pointers | References display only the appendix number. All twelve PDF GoTo targets resolve to the corresponding headings. |
| Main comparison summary | Avg. is the unweighted mean of the three unrounded dataset errors. Every numeric column marks the best value in bold and the second-best with an underline. |
| Main DSSC row | Dataset point estimates retain the original complete-fold aggregation; no standard deviations or additional caption note. |
| Functional figure | Figure 4 retains source allocation and term recurrence. The example-term panel is removed; the functional conclusions remain in Section 4.4. |
| Evaluation organization | Section 4.1 gives brief setups; Appendix B contains the detailed protocols and metrics. |
| Conclusion | Section 6 contains one paragraph summarizing the formulation and core results. |

All 34 pages were visually checked after moving the complete efficiency
subsection and figure to Appendix I. Its narrative starts on page 29 and
Figure 22 appears on page 30, followed by the detailed protocol and full timing
table. The earlier resource ledger remains in the same appendix. Results keeps
only a brief pointer to Appendix I; five figures remain in the main article.
Timing values, the figure caption and the figure asset are unchanged. Figure
numbers and all twelve appendix links resolve correctly. Table 1 retains Avg.
and the four best/second-best pairs, with all 33 scores and 11 means verified.
Figures 1 and 2 retain their footer-label crops.
No clipped labels, overlapping elements, figure-only pages or large float gaps
remain. Four pdfLaTeX passes and one BibTeX pass succeeded, with no overfull
boxes, unresolved references/citations or missing glyphs.

The producer verified numerical exports against their original sealed records.
No estimators were refitted. The Nature manuscript's 114 protected files retain
their original hashes. [Build details](BUILD.md),
[provenance](evidence-manifest.json) and [source data](source-data.zip) accompany
the [article](draft.pdf).
