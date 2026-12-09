# Canonical original316 resource recovery

Submit `split_prefix.py --manifest ROOT/cache/original316-canonical-parts-v1/manifest.json
--manifest-sha256 SHA --prefix-size BYTES --prefix-sha256 SOURCE_PREFIX_SHA
--storage-root ROOT --expected-source COMMIT --run-id UNIQUE` through the immutable
Slurm snapshot launcher. The fixed input is the previous independent temporary
`ROOT/cache/original316-sftp-fallback-v1/part-00000.bin.sftp-partial`. Stop and verify
the exact previous writer before submission; no concurrent append is allowed.

The new plan must describe the same pinned original316 publisher asset using
two-MiB parts. The source prefix remains intact. Outputs are canonical temporary
parts in the separate cache and small status/config/split manifests in the
`resource-prefix-splits` category. Neither successful prefix splitting nor part
upload completes model adoption. Once all parts are present, use the existing
`assemble_model_parts.py --incoming-parts` in Slurm with the native original316
asset manifest; preserve all part and whole-file publisher SHA checks.
