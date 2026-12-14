# Complete manuscript production

`produce.py` renders publication-size vector figures and evidence tables from the
sealed `display-no-nll-v1` package, then compiles the two editable manuscripts.
It never fits an estimator or changes a metric. Inputs are the immutable package,
the local manuscript sources and two imagegen conceptual illustrations. Outputs
are self-contained draft directories, PDFs, a page audit and SHA-256 provenance.
All rendering and TeX compilation by the agent runs under Slurm.

`python scripts/paper_drafts/produce.py --evidence PACKAGE --assets ASSETS --output NEW_DIRECTORY`

The output directory must not exist. The official ICLR style files are copied
unchanged; Nature Communications uses standard LaTeX article format and a separate
supplement. No conference page cap is enforced in these completeness-first drafts.

`check.py` performs lightweight source, citation and protected-file validation.

`revise_iclr.py --parent COMPLETE_DRAFTS_V5 --output NEW_DIRECTORY` produces the
ICLR-only editorial revision from the SHA-pinned Slurm 4580 package. It copies
verified unchanged assets, redraws the Baron and supplementary ablations with
five-seed means and sample standard deviations, and redraws the two-panel
functional figure. It exports only the retained dataset and application records;
the original parent and Nature manuscript remain unchanged. The single complete
DSSC initialization was drawn once and is frozen in
`iclr_revision_selection.json`. This metadata is separate from article captions.

`check_iclr_revision.py --pending-figures` checks the source requirements before
publication. The producer also runs source, original-number, PDF-text, TeX-log
and actual PDF GoTo checks, then renders all pages for visual review. No model
fitting is performed. Agent compilation and figure rendering require Slurm.

`slurm_step.py` supports a short manuscript build inside spare resources of an
existing Slurm allocation. It uses a Git archive of the exact published source,
records the full `allocation.step` identifier and writes a separate editorial
receipt. It never overwrites the allocation's experiment/source-export receipts.
The caller must verify ownership, free allocated CPU/memory and separate outputs.

The ICLR revision derives Table 1 with `tables.main_comparison` from the retained
33 adopted scores. `Avg.` is the equal-weight arithmetic mean of the three
unrounded RMSE values; each column marks the best estimate in bold and the
second-best with an underline. The checker independently uses Decimal arithmetic
for every displayed score/average and verifies the four frozen ranking pairs.

The ICLR article expresses absolute composition RMSE as percentages. Captions and
axis labels state RMSE (%); table cells, ticks and heatmap annotations show plain
numbers. Narrative estimates retain percent signs. `percentages.py` redraws the
retained state, type-error and reference-deletion panels from the sealed archive;
`revise_iclr.py` formats the two grouping/capacity figures the same way. The raw
archive fields and numerical values are retained. MSE, drift, timing and
correlation units are unchanged; the original Nature production path is separate.

Text-only revisions can reuse verified figures with `--figure-parent BUILD_ROOT
--figure-parent-sha COMPLETED_JSON_SHA256`. Both options are required together.
The producer verifies the prior completion manifest, evidence manifest and every
copied PDF/SVG/PNG against its recorded hash, retains the original numerical
audit and records the figure provenance. It then compiles and reviews the new
article through the normal Slurm workflow.

The main functional subsection reports enrichment results; Appendix F contains
the source-allocation/recurrence figure and supporting prose. The former main
section is preserved as comments. Source validation ignores TeX comments while
preserving escaped percent signs, so archived figures and labels remain outside
the compiled figure counts and references.
