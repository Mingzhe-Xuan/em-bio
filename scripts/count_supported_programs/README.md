# Count-supported gene response programs

Submit `run.py` (original Kang/Baron) or `run_native.py --dataset
cellbench|gse220605` through `scripts/slurm_cpu.sh`, with the exact committed
source, owned persistent root and `configs/deconvolution-count-supported-programs-v1.json`.
Biological parent arguments/pins match the preceding budget experiment; source
counts/cells are reconstructed on the exact original panels, with the whole
query donor absent. All source/status/protocol/artifact hashes are checked.

Independent source cells/pure libraries are split and validated before bulk
fitting. Where no actual independent replicate exists, validation is explicitly
unavailable; no read thinning or invented counts substitute for it. Source
validation is a mechanism diagnostic and never selects query parameters.

The primary changes only the gene program partition. The old shared-amplitude
bulk estimator, starts, all genes, native calibration labels and targets remain
unchanged. Actual source count evidence excludes duplicate padding. All fixed
source starts and size-matched random groups are saved; empty programs or failed
EM/source fits remain in full denominators. Generated NPZ/gzip/JSON artifacts
belong in ignored result directories, not ordinary Git.

`diagnose.py` runs through Slurm on a completed native parent. Supply
`--parent-input`, `--parent-status`, their frozen `--parent-manifest-sha` and
`--parent-status-sha`, `--parent-source`, `--expected-source`, `--storage-root`
and a unique `--run-id`. It verifies the successful parent source, protocol and
all artifact hashes before reading the source-validation trace. Its output
classifies every source-fit/score failure without refitting or selecting a
query method; outputs use the separate count-program-diagnostics category.

The optional `--plan configs/deconvolution-source-unit-programs-v1.json` uses
source-unit evidence and collapsed EM, with `unit-only-v1` and
`collapse-only-v1` configurations as fixed ablations. The existing run entry
points and all parent pins stay the same; outputs use separate source-unit
program categories. Original defaults and configurations remain unchanged.

`diagnose_units.py --parents-json ... --expected-source ... --storage-root ...
--run-id ...` is a Slurm-only zero-refit diagnostic for completed source-unit
experiments. Each explicit parent record supplies a unique label, dataset,
input directory, status, exact source, protocol and manifest/status SHA-256.
Every original artifact is verified before trace parsing. Source-fit failure
is separated from downstream bulk failure and all original attempts remain.
