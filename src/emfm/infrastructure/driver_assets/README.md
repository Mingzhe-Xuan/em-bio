# Optional native CUDA resource assets

This module handles opaque runtime files, never biological measurements or
model fitting. The original whole-deb installer remains available unchanged.
`resources.py` derives four exact ELF libraries from the fully SHA-verified
official Ubuntu package in [the parent descriptor](../../../../configs/external-cuda-native-runtime-v1.json).
It verifies Debian control identity, regular member types and bounded sizes,
then writes gzip payloads plus both compressed and expanded SHA-256 digests.
It never extracts arbitrary archive paths. Derivation may run locally as a
short mechanical resource operation, without running any library or model.

Child hashes are derived from that verified package; they are not advertised
as independently published vendor hashes. Their exact manifest SHA travels in
the Slurm submission receipt. SFTP uses temporary files and full SHA before
adoption. Server validation rechecks the fixed parent identity and every
compressed/expanded child, in a different task-owned Python venv.

Included libraries are native CUDA, NVML and the two versioned PKCS11 modules.
Compiler/JIT libraries are explicitly absent. A ready marker requires actual
Slurm GPU initialization, native NVML version, tensor arithmetic and private
mapped CUDA/NVML paths. This is no claim that later model operations or JIT
compilation have passed; every strong baseline still needs actual end-to-end
execution with its original inputs, readout and budget.

All server unpacking and GPU work runs through Slurm. Original runtimes,
system drivers and existing results remain untouched. Failed extraction or
validation is preserved and never treated as an accuracy result.
