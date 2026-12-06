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

The EH2259 legacy `ShallowSimpleListAssays` stores its list in an `.xData`
environment; current direct `data` slots are also supported. Raw access uses
`typeof` and concrete attributes, avoiding S4 superclass predicates that request
unavailable historic packages. Gene metadata is selected from the declared row
slots by its required fields; absent or conflicting candidates fail. Tiny base-R
fixtures exercise direct/legacy active-binding access and empty/conflicting row
metadata before the real export runs. No guessed counts or normalized fallback
is substituted for an unsupported source layout.
