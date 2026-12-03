# Reproducible environment and experiment configuration

`requirements-cpu.txt` pins the initial data/statistical environment for Python
3.10. It intentionally contains no GPU or foundation-model dependency. Those
will use separately documented environments compatible with the selected
checkpoints and GPU. This separation avoids modifying unrelated user projects.

`external-validation-data.json` pins official Zenodo file sizes and publisher
MD5 values. SciPlex3 records 10044268 and 13350497 have the same filename but
different content; only 13350497 is the current selected validation candidate.
The existing sciPlex2 full file also matches the publisher MD5; its observed
SHA256 is a reproducibility identifier, not a publisher signature. Full-file
integrity does not establish QC, feature identity or biological replication.

The optional scverse transport for SciPlex3 was verified by a bounded compute-
node prefix request matching the selected version's exact file length. It is
only a transport lead: the complete publisher MD5 remains mandatory, and the
source record and transport URL are both retained in the download result.

Experiment conditions and selection rules must be recorded before confirmatory
evaluation. Exploratory runs are explicitly labeled as such.

`fm-resource-probe.json` lists official PyPI/PyTorch endpoints and State SE-100M
configuration/weight URLs at a pinned Hugging Face revision for bounded
compute-node network probes. It does not install dependencies or download full
weights. Python and CUDA environments must be inspected and documented first.

sciplex3-source-assets.json pins six original-source/reference assets, including
the GEO pData. Their observed reference SHA values are distinguished from
publisher signatures; the author and processing Git revisions are explicit.
It enables exact metadata recovery after independent whole-matrix verification.

sciplex3-cohort.json fixes the five-catalog/three-cell-line/24h extraction panel
and RNA diagnostic policy before external forecasts. Primary cells preserve
author hash QC and positive human libraries; pilot-style additional thresholds
are sensitivity flags. Condition eligibility/model selection is a later audit.
