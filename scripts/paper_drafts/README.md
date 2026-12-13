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
