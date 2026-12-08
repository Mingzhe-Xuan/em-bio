# Original biological program interpretation

Run `run.py --help` for the separate Slurm-only interface. It requires an
exact SHA-pinned layout for the original main-biology, raw, Baron and discovery
cohort producers, plus a versioned human symbol-GMT annotation manifest.
The CLI validates successful durable statuses and every parent artifact SHA
before reading counts. A template descriptor is documented by the module;
resource content belongs under the ignored persistent task cache.

Submit through the existing `scripts/external_baselines/slurm_snapshot.sh`
with a published immutable source and a verified private Python environment
containing NumPy, SciPy, pandas and (only with `--plots`) Matplotlib. The original
default deconvolution entrypoints and model settings are not changed.

Annotation-manifest format:

```json
{"species":"Homo sapiens","databases":[{
  "name":"Reactome","format":"gmt_symbol","version":"ACTUAL_RELEASE",
  "downloaded_at":"ACTUAL_TIMESTAMP","url":"ACTUAL_PUBLISHER_URL",
  "file":"human-symbols.gmt","size":0,"sha256":"ACTUAL_FULL_FILE_SHA256"
}]}
```

These are placeholders, not an acquired resource or successful experiment.
All files require actual size/SHA. No online-service default background or
unverified gene alias mapping is accepted. GO requires an appropriate frozen,
already propagated human symbol-GMT; ontology construction is not implemented.
Per-case PDFs/SVGs use the original numeric labels independently, preserving
uninformative/failed cases rather than selecting only attractive heatmaps.

`replot.py` validates a successful exact parent and all artifact SHAs, copies
the scientific tables byte-for-byte to a separate result directory, and repairs
figure layout without repeating enrichment or model fitting. Its descriptive
report counts fold-wise ORA/matched-null BH discoveries at 0.05, retains every
program, and reports annotation coverage. Cross-fold recurrence is descriptive:
references overlap and numeric program labels are not aligned. No across-fold
FDR control, independent biological replicates or pathway activation is claimed.

See [module](../../src/emfm/evaluation/program_evidence/README.md) and
[analysis protocol](../../docs/research/deconvolution-biology-capacity-robustness-v1.md).
