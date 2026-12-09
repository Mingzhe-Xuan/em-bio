# Preserved model prefix to bounded canonical parts

`validate_plan(plan, asset)` checks the exact publisher asset and complete,
contiguous, ordered part plan with at most two MiB per part. A smaller fixture
chunk is allowed for tests. It does not download, inspect model tensors or fit.

`split_verified_prefix(prefix, directory, plan, asset, size, sha256)` first verifies
the entire unchanged source prefix, then materializes complete canonical parts
and at most one partial tail as `.bin.sftp-partial` files. Complete parts must
match the source part SHA. Existing matching files are reused; different files,
symlinks or changed source identities are refused. The original prefix is kept.

This optional recovery path preserves the older whole-file upload and all failed
attempts. Subsequent uploads can validate/resume each small part independently,
without enlarging the prefix-hash limit as the full model grows. Actual model
hashing and splitting use the Slurm entry point. Final adoption still uses the
unchanged `data.resource_parts.assemble_checked_parts`: every complete part and
the assembled full publisher SHA must agree before atomic model publication.
Part recovery is resource integrity evidence, never native loading or accuracy.
