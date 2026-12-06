# Slurm initialization diagnostic

`run.py` uses the independent `configs/deconvolution-context-initialization-v1.json`, a fresh run ID, the exact submitted source and owned storage root. Required inputs/status pairs are the original raw data, original screen, coupled screen, sampling-v1 and direct-v2. Manifests, independent terminal records, producer source and every declared artifact SHA must match before numerical processing. The entry refuses non-Slurm execution.

The default protocol retains 16 observed pools and both fixed/context-dependent yield models, with four prespecified starts and GEM/direct controls. It records all 400 new attempts plus inherited upstream costs and every failed gate. The frozen research document explains the motivation and limits; this is numerical diagnosis of existing biological models, not a new algorithm claim. Generated arrays, logs, traces and results stay outside Git. Existing numeric dependencies are reused.
