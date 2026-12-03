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

Experiment conditions and selection rules must be recorded before confirmatory
evaluation. Exploratory runs are explicitly labeled as such.

`fm-resource-probe.json` lists official PyPI/PyTorch endpoints and State SE-100M
configuration/weight URLs at a pinned Hugging Face revision for bounded
compute-node network probes. It does not install dependencies or download full
weights. Python and CUDA environments must be inspected and documented first.
