# Complete missing manuscript evidence

`reference.py` refits the frozen DSSC paper-PCC main pipeline after removal of
one actual reference donor. The original observed panel and query counts are
unchanged; marker selection, reference profiles, reference-derived anchors,
native reference-recovery parameter search and final fits are rebuilt.
CV includes unlabeled query expression and reference-derived auxiliary inputs;
the score uses reference recovery and never query proportions or clinical labels.
The exact certified-PCC search has the original full grid as fallback. All
three original final initializations are retained.

`collect.py` verifies original/main/refit producer manifests and complete
denominators, then exports predictions and absolute deletion errors for both
fixed-query and changing-cohort designs. It never tunes from query outcomes.

Run each dataset/reference-identity deletion through an immutable Slurm
snapshot with the original input bundle, prepared/main fit roots, pinned author
cache and recorded R executable. Use a fresh `runs/dssc-completion-v1` output.
Original results and already-running clinical/efficiency jobs remain intact.

`display.py` uses an exact-hash runtime source plan to validate saved producers,
replay all original comparison scores, and export absolute main/type/scatter,
learning/state/cost/reference tables, complete three-database enrichment, and
standalone PDF/SVG figure drafts. No estimator is fitted. `figures.py` renders
only these exported tables. Main DSSC results average all three initializations;
paired type/scatter diagnostics explicitly retain initialization zero.

`replot.py` validates a complete adopted display parent and redraws from exact
copies of its data files. It does not score predictions or fit estimators.
The grouping/capacity figure contains two rows of three dataset panels; the
held-out source loss is retained only in archived results. Grouping errors
start at zero, efficiency uses grouped bars on an explicitly labeled log-time
axis with recorded SD, and omitted-reference identities use grouped bars.
The random grouping bar is the five-seed median with every seed and its min-max
range shown. Ordered state/capacity curves, enrichment matrices and literal
truth/prediction scatter plots retain their original graphical roles.
