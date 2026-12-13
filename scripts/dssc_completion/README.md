# Complete missing manuscript evidence

`reference.py` refits the frozen DSSC paper-PCC main pipeline after removal of
one actual reference donor. The original observed panel and query counts are
unchanged; marker selection, reference profiles, reference-derived anchors,
source-only parameter search and final fits are rebuilt from retained sources.
The exact certified-PCC search has the original full grid as fallback. All
three original final initializations are retained.

`collect.py` verifies original/main/refit producer manifests and complete
denominators, then exports predictions and absolute deletion errors for both
fixed-query and changing-cohort designs. It never tunes from query outcomes.

Run each dataset/reference-identity deletion through an immutable Slurm
snapshot with the original input bundle, prepared/main fit roots, pinned author
cache and recorded R executable. Use a fresh `runs/dssc-completion-v1` output.
Original results and already-running clinical/efficiency jobs remain intact.
