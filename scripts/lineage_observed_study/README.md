# Real observed-count study with optional exact-mask prediction

The independent [protocol](../../configs/lineage-observed-study-v1.json) fixes
six previously audited LARRY task domains, K=1/2/4, EM/direct, three identical
train-only initial vectors per K, and two strong mask-augmented count regressions.
There are 48 fit calls, 132 starts, and 2688 validation/test prediction groups.
All older code, defaults, and failures stay unchanged.

`common.py` reads only observed counts, saved masks, and global barcode folds
from the already adopted audit NPZ files. It returns a single requested role,
retains late zeros, counts retention-one once, and uses the inherited nested
early masks. Regression augmentation assigns equal mass to each retention
level, then mask replicate, then eligible training barcode row. Collapsing
identical weighted patterns preserves that objective. Augmented rows and mask
replicates do not increase biological replication.

`run_study.py` requires Slurm and the exact submitted source, verifies the pinned
input completion manifest and every input artifact SHA-256, then fits only the
training role. Validation chooses K by equal-weight average of four retention
level mean NLLs; smaller K wins exact ties. Each optimizer selects independently.
The ignore-retention ablation shares the selected source fit/K with its proper
transport method. Selection is saved before requesting the held-out test role.
Every K, optimizer, failed candidate, and prediction group is retained. No
failed candidate enters validation selection or valid-fit summaries.

Outputs include compressed full fit JSON, training augmentation inventories,
all prediction-group JSONL, validation selection records, selected-method test
JSONL, optional per-task point-prediction NPZ, summary, and a complete hash
manifest. Group metrics are count NLL, late-zero Brier score, and predicted-mean
absolute error, with eligibility denominators. Keep probabilities change the
eligible population; cross-level average selection risk is not a theorem about
information loss. The six domains are not certified independent cultures and
share global barcode folds.

```bash
python scripts/lineage_observed_study/run_study.py \
  --inputs /TASKROOT/runs/lineage-predictive-audit/lineage_predictive_audit_20261206_v1 \
  --storage-root /TASKROOT --run-id lineage_observed_study_20261206_v1 \
  --expected-source SUBMITTED_COMMIT
```

Use the existing isolated NumPy/SciPy environment, CPU1/8GiB/20min initially.
All real input reading, fitting, scoring, and batch hashing execute in Slurm.
Local tests are tiny deterministic mathematical fixtures. Adopted real NPZ
artifacts stay opaque locally. There is no RNA/FM run or originality claim.
Later RNA/FM controls must receive early count and retention metadata as well
as RNA features from exactly the same retained early cells, with matched folds,
labels, output heads, and validation budgets.
