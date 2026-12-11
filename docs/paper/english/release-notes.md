# English manuscript and two figure styles

The English article is titled **Gene Program-Guided Adaptation for
Multi-Reference RNA Deconvolution**. Its scientific question is how reference
count evidence can determine a parsimonious resolution of expression adaptation.
The argument connects conditional source-count learning, within-program bulk
inference, adapted-yield RNA accounting, and the corresponding empirical checks.

The method is named **GPGA (Gene Program-Guided Adaptation)** throughout the
current manuscripts, tables and figures. The completed manuscript source is
revision `6d159d61f0f2360d65b2a541952b67a0a1448ec9`. The original supplied MDPI ACS class
and publisher assets are preserved byte for byte. The earlier Chinese draft,
existing estimators, evaluation tasks, and numerical evidence are retained.

| Deliverable | Contents |
|---|---|
| Nature figure version | 16-page MDPI article; five compact vector figures and two tables |
| ICML figure version | 16-page MDPI article with the alternative figure typography and strokes |
| Supporting information | Eight pages; unified conditional-model derivations, implementation and preprocessing, nine tables, and an overview figure |
| Two style galleries | Five pages per gallery, using identical scientific evidence |
| Standalone source archive | 37 files: TeX, bibliography, original publisher assets, tables, both PDF/SVG figure sets, portable compiler and build instructions |

This revision applies the approved compact layout to all five figures in both
styles. The main Method and supplementary mathematics use one actual template
index and direct two-stage conditional multinomial modeling. Only the learned
partition is transferred between stages; the query's shared amplitude remains
an additional modeling assumption. The Poisson interpretation is optional and
appears only in the supplement. Algorithms, target definitions and numerical
results are unchanged, with no new scientific experiments.

The article cites 53 distinct verified references. Its main accuracy table
contains the original four-task results for ten specified method settings.
The supplementary material includes the complete evaluated pretrained-readout
matrix, capacity/random-group results, eight-method state-mixture comparison,
reference-sensitivity summaries, and the 22-pipeline computational-cost ledger.

The final PDFs passed checks for unresolved citations and references, missing
glyphs, text outside the page, and the main-paper maximum of two figure captions
and two table captions per page. Every page was visually reviewed. Supporting
pages combine explanation with figures or tables, and the final timing tables
remain with their workload and measurement descriptions. The source archive
was checked against the exact producing Git revision and original publisher
asset hashes. Both figure styles use the same evidence identity:
`2e97906bdcba663df47d7ccee07741c98bf64b0666d0612cf476795a0cc2b9b1`.
All 40 article/supporting pages were rendered and visually checked. Both style
galleries retain the five previously inspected final figures. The 35 inputs
recorded by the actual compiler match the exposed local source and archive
byte for byte; `source-reproduction-proof.json` records the identities.

Generated deliverables are provided locally under `output/pdf/cspa/`, together
with an artifact checksum manifest. Generated PDFs, graphics, and archives remain
outside ordinary source commits. The editable research sources are
[the article](manuscript.tex), [supporting information](supporting-information.tex),
[bibliography](references.bib), and [claim-to-evidence map](claim-evidence.md).
The [rendering and build module](../../../scripts/manuscript/README.md) documents
the reproduction interface. Eight synthetic manuscript-pipeline and PDF-review
tests passed, along with the template, reference, numerical-table, and source
audits.

The full sources are exposed in this directory, including `figures/nature/`,
`figures/icml/`, `tables/`, and [the direct compiler](compile.py). See the
[README](README.md) for the one-command build of all three PDFs. The same
compiler produced the delivered PDFs. It explicitly converts the original EPS
logos under `build/Definitions/` and runs TeX with shell escape disabled.
Four synthetic compiler checks cover both logo conversion and all three
targets, preserving edited input files and rejecting failed or unresolved
builds. The earlier 19 manuscript checks also passed.

The previous MDPI PDFs, galleries, source archive and delivery manifest are
retained locally under
`output/pdf/cspa/revisions/before-aligned-template-20261210/`.
The earlier MDPI layout synchronization preserved the then-current ICLR edition.

The subsequent program-guided framing revision synchronizes the title,
abstract, introduction, discussion, conclusion and contribution map in both
English editions and the Chinese introduction. Gene-program parameter sharing,
conditional composition inference and RNA recovery lead the narrative;
reference counts and standard MAP-EM supply the evaluated structure learner.
BEDwARS, CountClust, scHPF and linear-signature deconvolution provide four
additional verified references. Mathematical objectives, algorithms, settings,
numerical results and negative evidence retain their prior values.
The current MDPI delivery remains 16 + 16 + 8 pages; the ICLR version is
26 pages with eight pages of main text. All 66 pages were visually inspected.
The pre-framing deliveries are retained in each output directory under
`revisions/before-program-guided-intro-20261211/`. See the
[framing and delivery record](../../research/program-guided-framing.md).

The GPGA naming revision synchronizes the visible method name in both English
editions, the Chinese draft, both figure styles, the supplementary material and
the computational-cost tables. The figures were rendered from source
`582e89af42c970a937f1e2ca195bc08c45cac930`; all ten figure pages have the same
numbers as their predecessors, with method labels updated. Twenty-seven
targeted manuscript/compiler checks passed. Both articles, the supplement and
the ICLR paper were recompiled and all 66 pages visually inspected. Their
standalone archives match every exposed file and all 35/28 recorded compiler
inputs. The internal experiment identifier `shared_count4`, evidence records
and original result values remain unchanged. Earlier deliveries are retained
under `revisions/before-gpga-rename-20261211/` in each output folder. Existing
`cspa` folder and archive names are retained to preserve links and reproduction
paths; the scientific method name displayed in the PDFs is GPGA.

Author names, affiliations, correspondence, CRediT roles, funding, conflicts,
and the target journal are explicitly marked for author completion before
submission. Both article versions retain the MDPI journal layout; the ICML
version changes the figures rather than the article template.

## Current biological-application presentation (2026-12-11)

The current main text presents the prespecified islet metabolic association and
subject-held-out blood immunophenotype prediction as biological applications.
Complete method comparisons, scale grids, readout-refit uncertainty and
reference-design sensitivities remain in the supplement and original research
reports. The new main figure uses the same frozen predictions in Nature and
ICML styles. See the [application presentation notes](../../research/application-presentation-v1.md).

Current PDFs are 18 pages per MDPI article style and 13 pages of supporting
information. The ICLR edition has nine main pages and 31 total pages. Actual
builds 4087/4088 use source `95fdb261afdb15b900589bf2139ee2020c637dce`; the
application figure producer is 4084/source `2ce0372b42a5a2214dd3bd67b51ab3a0d0c6c112`.
QA 4090 passed all 86 rendered manuscript/gallery pages, followed by complete
visual page review. Main bibliographies contain 55 verified entries; the
standalone supplement resolves its own five cited entries. Exact editable
sources and all figures have been adopted from the verified source archives.
Prior deliveries remain in each output directory's
`revisions/before-application-presentation-20261211/`.
