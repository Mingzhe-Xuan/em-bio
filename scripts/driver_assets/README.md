# Optional derived CUDA assets

`derive.py --package <official-deb> --output <new-task-cache>` is a short opaque
resource operation. It verifies the entire fixed official parent SHA and Debian
identity before selecting and compressing exact ELF members. It runs no library,
model or scientific data operation. Local derivation additionally needs
`zstandard` for the official Debian archive; the server installer uses only
Python's built-in gzip support. Generated payloads/manifests remain ignored.

Transfer each payload using SFTP temporary files and exact compressed SHA before
final adoption. Transfer the derivation manifest with its own SHA; submit that
exact value as `--manifest-sha256` to `validate.py`, together with `--asset-root`,
`--storage-root`, `--run-id`, `--expected-source`, via the snapshot Slurm launcher
and one allocated GPU. No system driver or existing runtime is overwritten.

The separate `cuda-native-580.178.04-assets-v1` Python venv receives the libraries.
Only successful actual native CUDA/NVML initialization, matrix arithmetic and
private mapped-library checks create its ready marker. Compiler/JIT libraries
are absent; model-specific end-to-end operations remain required. The original
whole-package [installer](../external_baselines/prepare_native_driver.py) and
all original baseline/readout/budget settings remain available unchanged.
# Existing canonical package prefix

`reconstruct_from_prefix.py` is an optional Slurm-only recovery path. Supply
`--prefix`, `--asset-root`, `--storage-root`, `--run-id` and `--expected-source`
to the immutable source snapshot launcher. The default production plan pins
the existing original package prefix and both complete target file hashes.
It writes a new reconstruction run, then publishes the exact original gzip
with a same-filesystem non-overwriting link. It does not overwrite the earlier
transport partial or mark the full package complete. Stage the original small
asset manifest only after all four payloads pass full SHA; then run the existing
allocated GPU validator. Local synthetic checks defer real `dpkg` streaming
and symlink checks to an allocated Linux job; both must pass before production.
