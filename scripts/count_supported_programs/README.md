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
