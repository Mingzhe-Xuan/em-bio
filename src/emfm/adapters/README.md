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
