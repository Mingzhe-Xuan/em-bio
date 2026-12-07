# External runtime resources

Only new task-owned Python virtual environments may be configured. Numerical
dependencies use fixed binary wheels, and R dependencies use versioned Ubuntu
packages with vendor SHA256 checks. Existing FM, Geneformer, CPU and base-R
environments remain untouched.

New environments live under the task's persistent environments/external-
baselines-v1 directory, and package/compilation temporary files use its private
cache. The earlier empty failed repository-local Python environment is retained
as a diagnostic record rather than overwritten or used by running methods.

All resource installers require Slurm before I/O. Each computing job separately
checks the authorized reverse SOCKS path before downloads; a listening login
port is insufficient. A temporary HTTP relay binds only computing-node loopback
and connects through the existing SOCKS holder to the existing Windows proxy.
It creates no SSH forwarding and shuts down when its context exits.

Package extraction, R relocation, author package installation, sourceCpp and
namespace checks run in Slurm. Package versions, checksums, installation output
and Python freeze/check records belong to the private environment and generated
result directory, never ordinary Git.
# Offline fallback

`resources.py --offline-store <task-cache>` installs only publisher-verified
wheel/deb payloads received by SFTP. Every file is checked against the complete
resource manifest before installation; offline mode has no network fallback.
The R vendor dependency/version snapshot travels with its exact Ubuntu hashes.
This supports unstable reverse proxies without changing scientific packages or
author inference budgets. All package installation/extraction/compilation stays
inside Slurm, in the same new private virtual environments.
