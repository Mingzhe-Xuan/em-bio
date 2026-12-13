# GPGA: Nature Communications draft

`draft.tex` / `draft.pdf`: complete article with Introduction, Results,
Discussion, Methods and declarations. `supplement.tex` / `supplement.pdf`:
supplementary methods, full comparisons and sensitivity analyses. This is a
standard LaTeX article draft, not the legacy MDPI manuscript.

Build with `python compile.py --tex-bin PATH_TO_TEX_BIN`. All content, references,
tables and figures are local. Data provenance is in `evidence-manifest.json`.
The scientific evidence matches the ICLR draft, while the organization and
numeric citation format follow Nature Communications. Initial completeness
takes priority over a submission word limit, as requested.

Author identity, funding and final data/code release identifiers remain clearly
marked for the authors; experimental results are filled from completed records.

```text
python compile.py --tex-bin PATH_TO_TEX_BIN --entry draft
python compile.py --tex-bin PATH_TO_TEX_BIN --entry supplement
```
