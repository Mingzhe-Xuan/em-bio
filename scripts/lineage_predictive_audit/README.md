# Released-count prediction and known observation masks

This is an independent, opt-in data audit. It changes no previous estimator,
configuration, input artifact, or default. Its fixed protocol is
[lineage-predictive-audit-v1.json](../../configs/lineage-predictive-audit-v1.json).

`audit.py` accepts the author's cell-by-barcode membership matrix, aligned
metadata, and a protocol dictionary. It returns six task dictionaries with count
arrays, masks, global barcode folds, and scalar coverage inventories. The input
must have binary membership with at most one barcode per cell. Metadata row
order is the author's positional alignment contract; this does not independently
prove that contract correct.

Each task forecasts the **recorded day-6 count** from a day-4 count. The three
library-name partitions and two `Well` sets define task domains; they are not
certified independent physical cultures or biological replicates. All released
barcode columns are retained before early-only eligibility is applied. A zero
late count is a valid outcome and is never a filtering criterion.

Folds are assigned once by global barcode-column hash. A barcode shared by
partitions or well sets always has the same fold. Post-observation thinning uses
saved independent cell uniforms, nested across keep probabilities. Repeated
masks are technical replicates. The arrays retain source cell rows so a later
RNA model can receive exactly the same retained cells. No RNA is read here.

`run_audit.py` requires Slurm and an exact submitted source commit before reading
inputs. It verifies the two pinned author assets and writes six compressed NPZ
files plus JSON inventories and a complete SHA-256 manifest. Actual input
reading, mask generation, and batch hashing run only in Slurm. Local tests use
tiny mathematical fixtures; adopted real NPZ files remain opaque locally.

```bash
python scripts/lineage_predictive_audit/run_audit.py \
  --inputs /TASKROOT/datasets/lineage-inputs/larry_invitro \
  --storage-root /TASKROOT --run-id lineage_predictive_audit_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

The existing isolated NumPy/SciPy/pandas environment is sufficient. CPU 1,
2 GiB, and five minutes are the initial audit resource budget. This is data
readiness evidence, not a fitted model, FM comparison, or novel algorithm.
The exact prediction identity and its limits are documented in
[the hypothesis note](../../docs/research/lineage-predictive-thinning-v1.md).
