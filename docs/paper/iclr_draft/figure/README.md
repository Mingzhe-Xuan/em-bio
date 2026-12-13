# Figures

`concept.png` and `workflow.png` are imagegen conceptual illustrations. They
contain no empirical measurements. All PDF/SVG results are drawn from the sealed
evidence package by `scripts/paper_drafts/produce.py`; no generated image is used
to depict a scientific result. Figures are sized for a 5.5-inch text width.

The ICLR layout clips 82 bp from the bottom of `concept.png` and 44 bp from
`workflow.png` to omit their footer labels. The original PNGs remain unchanged;
the two `includegraphics` calls apply the crop while retaining the diagram frames.
