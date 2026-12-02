# Reproducible environment and experiment configuration

`requirements-cpu.txt` pins the initial data/statistical environment for Python
3.10. It intentionally contains no GPU or foundation-model dependency. Those
will use separately documented environments compatible with the selected
checkpoints and GPU. This separation avoids modifying unrelated user projects.

Experiment conditions and selection rules must be recorded before confirmatory
evaluation. Exploratory runs are explicitly labeled as such.
