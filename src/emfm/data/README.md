# Data identity and experimental units

`sciplex2.py` reads observation metadata directly from H5AD and reconstructs
identity using the original authors' versioned sample sheet and analysis rules.
No expression model is fitted by this module.

Input: a harmonized H5AD and the original `hashSampleSheet.txt`.
Output: one record per cell, preserving its observation identifier, explicit
acceptance/exclusion reasons, encoded dose, solvent, culture plate, original
replicate label, and culture-unit identifier.

The original authors define vehicle as dose zero, Dex solvent as ethanol and
the other solvents as DMSO. Their replicate label is derived cyclically from
well columns. Plate plus replicate is an experimental stratum; its existence
does not prove six independent biological replicates. No cross-solvent control
pooling is performed here.

Hash QC follows the primary analysis: ratio > 10, demultiplexing q < 0.01,
and hash UMIs > 30. These conditions are separate from any later RNA QC.
Unknown or malformed sample identities fail closed, including the original
manifest's `SAHA_100_E09` anomaly. The anomaly is reported, not silently fixed.

Dose is an encoded within-drug level. Physical units and the external CTG
table's relation to RNA samples must be verified before cross-drug physical
dose comparisons or claims about viability.

Source: `cole-trapnell-lab/sci-plex`, commit
`079639c50811dd43a206a779ab2f0199a147c98f`, files under `small_screen/`.

`splits.py` holds out whole drug-dose conditions, optionally across plates.
`preprocessing.py` learns variable-gene selection and PCA from training counts
only. Library-size normalization uses each input cell's own observed count sum.
No preprocessing is fitted on validation/test cells.

`prediction_task.py` exports paired training RNA/embedding arrays and separate
evaluation RNA targets. Evaluation files contain no query embeddings. Each
payload holds out whole doses and culture units within one drug and fits its
variable genes/PCA only on its own training rows. It verifies frozen-cache
identity/order and replays the saved PCA projection for predicted genes.

`download_file` preserves strict HTTP-range and whole-file SHA256 validation.
Public datasets that supply MD5 may explicitly pass `expected_sha256=None` and
`expected_md5=...`; providing both requires both to match. No checksum means
failure, and mismatching prefixes never become final files. Record a derived
SHA256 separately after publisher-MD5 verification; it is not a publisher signature.
