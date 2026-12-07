# Existing-benchmark RNA-program tests

`run.py` validates all frozen biological parents, including the previous shared
donor fits, and runs the original sixteen Kang/four Baron pools. Supply the
same six parent arguments as the coherent runner plus `--coherent-input` and
`--coherent-status`. `run_native.py --dataset cellbench|gse220605` retains all
original eight/six folds and calibration roles. Both require Slurm, exact
`--expected-source`, persistent `--storage-root` and exclusive `--run-id`.
Default plan: `configs/deconvolution-programwise-rna-v1.json`.

Models independently estimate RNA origins within source-defined programs and
aggregate by observed program mass. Common/type-specific/random grouping and
shared-amplitude controls separate the biological assumptions. Biological
queries additionally compare same-family ordinary EM and SQUAREM. Native fits
use direct optimization. Fractional GSE counts are explicit working weights.

Source grouping failures or unidentified positive-mass groups remain failures;
they cannot be removed from full-fold metrics. Every reference library remains
in the model. Ragged-source full-type grouping omits artificial padding columns;
common grouping only uses actual aligned groups and can legitimately be
unavailable when none vary. All original methods and defaults remain.

`replay_readouts.py` additionally requires `--program-input`/`--program-status`
for the complete original program producer. Default plan:
`configs/deconvolution-programwise-physical-readout-v1.json`. It performs zero
new fits and preserves old predictions while auditing boundary identifiability.
