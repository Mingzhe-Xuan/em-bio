# RNA-age data probe

Inputs: [frozen plan](../../configs/rna-age-data-probe-v1.json), an existing owned
persistent storage root, and exact published/pulled Git source. Stage and audit
are separate so that login nodes perform only bounded HTTPS byte transport.

After the prescribed proxy health and source-pull gate:

```bash
PYTHONPATH=src ALL_PROXY=socks5h://127.0.0.1:1080 \
HTTP_PROXY=socks5h://127.0.0.1:1080 HTTPS_PROXY=socks5h://127.0.0.1:1080 \
.venv-lineage/bin/python scripts/rna_age/stage.py \
  --storage-root /data/users/xmz/em-bio --expected-source FULL_COMMIT \
  --socks-proxy socks5h://127.0.0.1:1080 --http-proxy http://127.0.0.1:7897
```

Repeat bounded staging until all three exact lengths are available. Existing
chunks are retained; changed source/range/validators fail closed. This step
does not read numerical matrices or certify whole-file checksums.

```bash
sbatch --cpus-per-task=1 --mem=8G --time=01:00:00 scripts/slurm_cpu.sh \
  -c 'import os,sys;os.execv(sys.argv[1],sys.argv[1:])' \
  /home/xmz/projects/em-bio/.venv-lineage/bin/python scripts/rna_age/audit.py \
  --storage-root /data/users/xmz/em-bio --run-id UNIQUE_RUN \
  --expected-source FULL_COMMIT
```

The audit requires Slurm and pins the source through the existing wrapper.
Input sources remain in `datasets/rna-age-probe-v1`; output JSON records are in
`runs/rna-age-data-probe/UNIQUE_RUN`. Source failures stop the job; a numerical
schema failure is recorded as a failed audit, not a valid dataset. A completed
producer manifest means the diagnostic finished, not that a benchmark is ready.
No GPU, author code execution, annotation inference or new environment is needed.

The independent [v2 plan](../../configs/rna-age-data-probe-v2.json) pins the
first actual probe's source SHA-256 values and names the observed TC and
ambiguous layers explicitly. For a follow-up, pass `--plan
configs/rna-age-data-probe-v2.json` to the audit and use a fresh run ID. It reuses
the verified input cache and never replaces the original diagnostic output.
