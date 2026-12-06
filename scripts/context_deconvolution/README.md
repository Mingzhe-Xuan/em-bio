# Optional coupled-context experiment

Run `run.py` only through `scripts/slurm_cpu.sh` with the frozen `configs/deconvolution-coupled-context-v1.json`, original raw input/status, original screen/status, completed eligibility input/status, owned storage root, unique run ID and exact submitted source commit. The CLI requires Slurm before loading numeric data; all raw/source artifact hashes are checked there.

The protocol is a separate mechanism prototype: 16 pools, 10 settings and two solvers, 320 total fit attempts. No old default is changed. Outputs include every prediction and fit trace, per-donor scalar results, preserved failures and convex free-family bounds. Raw data, logs and generated output stay outside Git. See the model and evaluation module READMEs for biology, estimand and novelty limits.
