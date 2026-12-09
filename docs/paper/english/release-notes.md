# English manuscript and two figure styles

The English article is titled **Count-Supported Program Adaptation for
Multi-Reference RNA Deconvolution**. Its scientific question is how reference
count evidence can determine a parsimonious resolution of expression adaptation.
The argument connects conditional source-count learning, within-program bulk
inference, adapted-yield RNA accounting, and the corresponding empirical checks.

The completed manuscript source is revision
`8becfa3676e8022ab819039b7e12b62dd679bf83`. The original supplied MDPI ACS class
and publisher assets are preserved byte for byte. The earlier Chinese draft,
existing estimators, evaluation tasks, and numerical evidence are retained.

| Deliverable | Contents |
|---|---|
| Nature figure version | 17-page MDPI article; five vector figures and two tables |
| ICML figure version | 17-page MDPI article with the alternative figure typography and strokes |
| Supporting information | Seven pages; derivations, implementation and preprocessing, nine tables, and an overview figure |
| Two style galleries | Five pages per gallery, using identical scientific evidence |
| Standalone source archive | TeX, bibliography, original publisher assets, generated tables, both PDF/SVG figure sets, and build instructions |

The article cites 49 distinct verified references. Its main accuracy table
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

Generated deliverables are provided locally under `output/pdf/cspa/`, together
with an artifact checksum manifest. Generated PDFs, graphics, and archives remain
outside ordinary source commits. The editable research sources are
[the article](manuscript.tex), [supporting information](supporting-information.tex),
[bibliography](references.bib), and [claim-to-evidence map](claim-evidence.md).
The [rendering and build module](../../../scripts/manuscript/README.md) documents
the reproduction interface. Eight synthetic manuscript-pipeline and PDF-review
tests passed, along with the template, reference, numerical-table, and source
audits.

Author names, affiliations, correspondence, CRediT roles, funding, conflicts,
and the target journal are explicitly marked for author completion before
submission. Both article versions retain the MDPI journal layout; the ICML
version changes the figures rather than the article template.
