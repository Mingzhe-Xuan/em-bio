# External model condition adapters

`DrugDoseFeatures` fits only drug names and dose scales from training conditions.
It encodes a query as one active drug block `[1, t, ..., t**degree]`, where
`t = log1p(encoded_dose) / max(1, max_train_log_dose_for_that_drug)`.
Query doses are not clipped, and query expression is never an input. Drug blocks
keep separately sourced vehicle groups distinct at zero dose. Unknown drugs
are rejected: this adapter supports held-out doses, not unseen compounds.

```python
from emfm.adapters import DrugDoseFeatures, require_condition_features

encoder = DrugDoseFeatures(degree=2).fit(["Dex", "Dex"], [0, 10])
features = encoder.condition_map(
    ["Dex_vehicle", "Dex_dose_10", "Dex_query_1"],
    ["Dex", "Dex", "Dex"], [0, 10, 1])
width = require_condition_features(features, features.keys())
```

State's `cell-load` module can consume a Torch dictionary of these vectors via
`perturbation_features_file`. Convert arrays to float32 tensors and save the
dictionary inside the Slurm preparation job. Validate coverage of every label
before calling the upstream code: missing vectors may otherwise become zero
vectors, and missing inference labels may become a control vector.

This module is not yet an end-to-end State integration. A changed feature width
requires a newly initialized condition encoder, so a pretrained ST checkpoint
cannot be loaded unchanged. Frozen SE plus a newly trained ST is a different
pipeline from an unchanged pretrained ST. State's bundled scGPT-chemical path
uses `argmax` on perturbation vectors and cannot use these continuous covariates
without a model change. See [the capability audit](../../../docs/research/baselines.md).

## Gene ordering

`GeneAlignment` builds an explicit one-to-one plan from source columns to a
model's ordered vocabulary. It accepts dense arrays and SciPy sparse matrices,
preserving cell order and values. Missing genes raise by default. Optional
zero-padding must be requested explicitly and is listed in `report()`.

```python
from emfm.adapters import GeneAlignment

alignment = GeneAlignment(
    source_genes=["AARS", "TSPAN6"], target_genes=["TSPAN6", "AARS1"],
    source_for_target={"AARS1": "AARS"})  # requires external identity evidence
aligned = alignment.apply([[2, 7]])  # [[7, 2]]
```

The helper does not invent aliases, strip suffixes, aggregate columns, or
normalize expression. Explicit mappings must have their own provenance and
cannot reuse a source column or override an exact name match. Validate aliases
against a frozen annotation release, then retain the mapping and `report()`
inside the run artifacts. Do not treat an unmatched name as proof that the gene
was biologically unmeasured. See [the metadata audit](../../../docs/research/data-audit.md).

Each encoder must still follow its documented expression preprocessing. A
correct gene-order plan alone does not validate an embedding or prediction.

`state_metadata.load_condition_map` reads a publisher-digest-verified condition
map with `weights_only=True`. It allows only the NumPy scalar/dtype primitives
needed for string keys under NumPy 1.x/2.x paths, refuses unrelated globals, and
requires string labels and tensor values. It does not replace the caller's
full-file integrity or logical one-hot-vector checks.
The shared `load_publisher_metadata` uses the same narrow weights-only/global
allowlist for other already hash-verified publisher files. Its generic return
value must be inspected separately; it does not relax the condition-map schema.
The published configuration uses `batch_col: sample` and `cell_type_key:
cell_name`; matching a cell-type label does not establish a batch-embedding row.

`load_dexamethasone_prior` checks the fixed ST condition map's full-file hash and
uses only the exact audited Dexamethasone and generic control labels. Its output
initializes a trainable four-column projection; numerical target dose units
remain separate. This is a baseline fairness control, not a validated physical
dose or vehicle conversion.

`published_dose.py` validates the source-bound S1030 task and explicit physical
nM dose basis. `load_panobinostat_prior` verifies the published condition-map
digest and the reviewed exact labels in `configs/panobinostat-published-prior.json`.
The mean variant supplies chemical identity; the dose variant initializes four
hat-basis columns with the native control and 50/500/5000 nM one-hots. Three
numeric residual columns start at zero. The basis is convex in log1p(nM) and
clips beyond published support. It is an initialization, not a guarantee that
fine-tuned responses preserve the publisher's curve or that vehicles match.

`resolve_gene_symbols` reads either an explicitly named `gene_symbol` index or
an explicit symbol column. It preserves order and refuses conflicting sources,
duplicates, empty names, and an undeclared index. This covers H5AD files whose
symbol array is the DataFrame index rather than a regular AnnData column.
