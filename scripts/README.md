# Research entry points

`fetch_sciplex2_sources.py` downloads small primary-source files and records
their URLs, commit, byte lengths, and locally observed SHA-256 hashes. It does
not download or execute arbitrary repository scripts. Files are research
inputs under the ignored `data/sciplex2/sources/` directory.

Remote training, inference, preprocessing and evaluation entry points must be
submitted through Slurm. Downloads and short metadata diagnostics are light
management operations under the project instructions.

`check_publish_history.py` checks both the current tree and all history
reachable from the branch to be published. It rejects tracked generated
artifacts and every blob at or above 10 MiB; a new ignore rule does not remove
an already committed blob from history.

`bootstrap_cpu_env.sh` creates only this task's venv, verifies bootstrap wheels,
and installs pinned binary dependencies without requiring system ensurepip.
`slurm_cpu.sh` executes Python entry points under the scheduler. The exploratory
`benchmark_sciplex2.py` compares empirical distributions and EM mixtures on
whole-dose holdouts; it labels results as statistical baselines without FM claims.

`download_sciplex2.py` requests verified HTTP ranges and resumes its `.partial`
prefix after an interruption. Only a full reference-hash match creates the final
H5AD. It uses the explicit task proxy through curl when run on the login node.
