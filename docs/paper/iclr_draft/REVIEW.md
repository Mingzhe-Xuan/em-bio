# Final editorial review

The compiled article has 34 pages, four main figures and one main table
(22 figures and 21 tables including appendices). Build: Slurm `4804`, source
`19c3175341e280dd054e61f01d85682dd1a609fe`.

| Requested change | Verified final placement |
|---|---|
| Introduction | Seven narrative paragraphs answer significance, reference heterogeneity, confounding, program sharing, count-supported structure learning, conditional inference and empirical findings. Figure 1 and its caption/crop are preserved. |
| Dataset scope | Three benchmarks throughout text, protocol, comparisons and diagnostics; the excluded dataset and its citation are absent from the compiled article. |
| Islet application | Section 5.1 and Appendix J.1 report GPGA associations and panel/reference sensitivity only. |
| Ablation | Figure 3 contains Baron grouping and capacity side by side. Figure 5 contains the other benchmarks in Appendix D. All random bars use five-seed means and sample standard deviations, without seed dots. |
| Perturbation | Appendix E contains the state construction, aggregate results, all variants and donor curves. |
| Efficiency | Appendix I contains the full timing subsection, figure, measurement protocol and earlier resource ledger; Setups retains a short pointer. |
| Appendix pointers | References display only the appendix number. All twelve PDF GoTo targets resolve to the corresponding headings. |
| RMSE notation | Captions and axis/colorbar labels state RMSE (%). Table cells, ticks and heatmap annotations show plain numbers. Narrative estimates retain percent signs. |
| Main comparison summary | Avg. is the unweighted mean of the three unrounded dataset errors. Every numeric column marks the best value in bold and the second-best with an underline. |
| Main DSSC row | Dataset point estimates retain the original complete-fold aggregation; no standard deviations or additional caption note. |
| Functional results | Results 4.4 retains enrichment only. Source allocation, program sizes, recurrence and the original figure are in Appendix F as Figure 8. The former main section is preserved verbatim as comments. |
| Evaluation organization | Section 4.1 gives brief setups; Appendix B contains the detailed protocols and metrics. |
| Conclusion | Section 6 contains one paragraph summarizing the formulation and core results. |

All 34 pages were visually checked using six contact sheets and enlarged pages
7, 22 and 34. Main application Figure 4 and additional-ablation Figure 5 resolve
correctly. The former Figure 4 is now Figure 8 on page 22, within Appendix F.
Original main content restores exactly from the saved comments. Appendix-only
float and paragraph gaps avoid an isolated 35th-page tail; original appendix
input settings remain commented for restoration. The final reproducibility
section occupies the final page with normal end-of-document whitespace.
No clipped labels or overlapping elements were found. Four pdfLaTeX passes
and one BibTeX pass succeeded, without overfull boxes, unresolved citations,
unresolved references or missing glyphs. All 42 figure assets, 31 evidence
members, 33 main scores, 11 averages, four ranking pairs, percentage conventions,
schematic crops and twelve live appendix links are preserved in this build.

The delivered PDF is the verified source snapshot above. A subsequent local
edit to `sections/introduction.tex` appeared after compilation. That newer
uncommitted source was preserved verbatim and is not included in this PDF.

The producer verified numerical exports against their original sealed records.
No estimators were refitted. The Nature manuscript's 115 protected files retain
their original hashes. [Build details](BUILD.md),
[provenance](evidence-manifest.json) and [source data](source-data.zip) accompany
the [article](draft.pdf).
