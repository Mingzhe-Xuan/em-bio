# Final editorial review

The compiled article has 34 pages, six main figures and one main table
(22 figures and 21 tables including appendices). Build: Slurm `4638`, source
`0943e505777b6fc807f8d2b6523215ddf69578cd`.

| Requested change | Verified final placement |
|---|---|
| Dataset scope | Three benchmarks throughout text, protocol, comparisons and diagnostics; the excluded dataset and its citation are absent from the compiled article. |
| Islet application | Section 5.1 and Appendix J.1 report GPGA associations and panel/reference sensitivity only. |
| Ablation | Figure 3 contains Baron grouping and capacity side by side. Figure 7 contains the other benchmarks in Appendix D. All random bars use five-seed means and sample standard deviations, without seed dots. |
| Perturbation | Appendix E contains the state construction, aggregate results, all variants and donor curves. |
| Appendix pointers | Twelve targets display their appendix number and section title. Actual PDF GoTo actions resolve to the corresponding headings. |
| Main DSSC row | Three point estimates with the original complete-fold aggregation; no standard deviations or additional caption note. |
| Functional figure | Figure 4 retains source allocation and term recurrence. The example-term panel is removed; the functional conclusions remain in Section 4.4. |
| Evaluation organization | Section 4.1 gives brief setups; Appendix B contains the detailed protocols and metrics. |
| Conclusion | Section 6 contains one paragraph summarizing the formulation and core results. |

All 34 pages were visually checked. In the footer-label revision,
31 page renders match the previously inspected version; pages 2, 3 and 4 were
checked again individually and in the contact sheet. Figure 1 clips 82 bp from
the image bottom and Figure 2 clips 44 bp, removing the standalone schematic
labels while retaining both enclosing frames and all diagram contents.
The original PNG hashes remain unchanged.
No clipped labels, overlapping elements, figure-only pages or large float gaps
remain. Four pdfLaTeX passes and one BibTeX pass succeeded, with no overfull
boxes, unresolved references/citations or missing glyphs.

The producer verified numerical exports against their original sealed records.
No estimators were refitted. The Nature manuscript's 114 protected files retain
their original hashes. [Build details](BUILD.md),
[provenance](evidence-manifest.json) and [source data](source-data.zip) accompany
the [article](draft.pdf).
