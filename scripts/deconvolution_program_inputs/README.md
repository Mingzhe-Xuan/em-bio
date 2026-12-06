# Paired immune-response source audit

Submit `acquire.py --storage-root OWNED_ROOT --run-id UNIQUE_RUN --rscript
EXISTING_PRIVATE_RSCRIPT --expected-source EXACT_COMMIT` through Slurm. The
source plan pins official muscData EH2259 bytes and first-observed full SHA.
Data and all generated arrays remain outside ordinary Git.

Acquisition uses an explicitly selected direct or SOCKS route, no automatic
transport fallback or retries. The unchanged downloader requires the full
SHA/MD5 before adoption. Existing valid files are reused and invalid final
files are not overwritten. Actual R object interpretation and sparse export
run only on Slurm, using the existing task-private R wrapper and base R.

The raw S4 export preserves unfiltered cells/genes and checks concrete stored
slots; unsupported layouts fail with retained source and logs. Python validates
orientation, axes and raw integer counts, then reports donor, stimulus and cell
annotation coverage. This is data integrity, not deconvolution validation.
