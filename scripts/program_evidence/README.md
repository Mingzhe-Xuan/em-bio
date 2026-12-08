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
already propagated human symbol-GMT. The optional `prepare_annotations.py`
entry now constructs one from exact version-matched human GAF and go-basic
resources, without changing the existing interpretation entry or its defaults.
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

Human annotation preparation requires the four exact raw resources in
[the snapshot descriptor](../../configs/program-human-annotation-resources-v1.json)
under an owned persistent cache. Run `prepare_annotations.py --resource-root
<cache> --storage-root <root> --run-id <new-id> --expected-source <published-commit>`
through the immutable Slurm launcher. The job verifies all raw sizes/SHA, the
GAF-declared ontology version, and the graph before writing GO BP GMT, an audit,
Reactome/KEGG copies and `annotation-manifest.json`. A new prepared cache is
written under `cache/annotations/prepared/<run-id>`; existing attempts are never
overwritten. Its printed manifest SHA can be passed to a separately named
`run.py` analysis. Keep the earlier Reactome-only run and all original programs.

The human GAF and matched ontology both declare 2026-07-26 for GO; retrieval
time is separate from that ontology date. The descriptor freezes downloaded
content hashes, rather than claiming independently advertised publisher SHA.
This follows [GO's version guidance](https://geneontology.org/docs/download-go-annotations/)
and uses the [human UniProt resource](https://geneontology.org/docs/download-go-annotations/downloads/).
The [Enrichr library metadata](https://maayanlab.cloud/Enrichr/datasetStatistics)
identifies `KEGG_2021_Human`; it does not establish a newer KEGG release.

`--acquire-missing` optionally fetches missing raw GO/KEGG files in the same
Slurm job; it is off by default. Supply the already frozen extracted Reactome
GMT first. The job verifies its direct-SOCKS network path, downloads bounded
exact ranges into retained temporary files, and requires the descriptor's
complete size/SHA before any annotation parsing. Existing mismatched files
fail without overwrite. These pins identify retrieved snapshots; they are
not advertised publisher hashes. Preparation cannot silently replace an
upstream resource if its current URL has changed content.

For diagnosed HTTP/2 framing failures, `--http1-only` explicitly requests
HTTP/1.1; default protocol negotiation is preserved. `--chunk-bytes` and
`--range-seconds` bound optional acquisition ranges (defaults 1 MiB/60 seconds,
maximum 1 MiB/120 seconds). Retained prefixes and full resource SHA checks
remain mandatory. Resource acquisition and GO construction still run in Slurm.

The actual version-matched three-database preparation is frozen in
[the joint snapshot descriptor](../../configs/program-human-go-reactome-kegg-snapshot-v1.json).
It contains 13,799 nonempty GO BP terms, alongside the original Reactome and
Enrichr KEGG libraries. This is a completed resource preparation, not an
enrichment result. A separate original-case analysis must recompute the full
joint multiple-testing family; keep the earlier one/two-database analyses.
