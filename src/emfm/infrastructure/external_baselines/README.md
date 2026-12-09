# External runtime resources

`publisher_mirrors.py` optionally rewrites only the transport base of fixed
Ubuntu package URLs to the approved USTC/TUNA HTTPS mirrors. The caller must
explicitly opt in; defaults and non-Ubuntu publishers are unchanged. The
canonical inventory, package versions, byte ranges, sizes and full publisher
hashes remain exact. A mirror HEAD200 is only route evidence; adoption still
requires every full original file hash, and installation remains Slurm-only.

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

`network_health(attempts=1)` retains the original single exact HTTPS/HTTP200
check by default. An explicit budget of at most three attempts records each
failed status and error before a later success; exhaustion raises before any
payload request. This accommodates transient CONNECT timeouts without treating
a listening port or an earlier successful range as current network health.
`direct_socks=True` optionally checks the same dedicated SOCKS1080 holder
without the second HTTP7897 proxy. This uses native SOCKS remote DNS and the
same TLS/HTTP200 requirement and deadlines. The original chain is the default.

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

Queued external jobs can use `slurm_snapshot.sh <full-published-commit>` with
`--environment <absolute-python> <tracked-script> <arguments>`. Inside Slurm the
launcher exports that exact already-pulled Git object to a private temporary
source directory; it never patches the canonical server checkout. Imports,
new R adapters and protocol/author manifests resolve from that export, while
the working directory and persistent-workspace identity remain canonical.
Status records identify the submitted scientific commit. This lets serial GPU
jobs retain their submitted code when main advances during the queue wait.

GPU recovery is optional: `prepare_native_driver.py` verifies the official
Launchpad package hash and the actually loaded kernel version, creates a new
task Python venv, then only extracts native user-space libraries there. It does
not invoke system package installation. A ready marker requires a separately
launched CUDA initialization and actual matrix test using that private library.
`snapshot.py --cuda-runtime <validated-task-venv>` selects it only for that job
and rechecks the unchanged kernel and library hashes. Without that option the
original process environment remains in use.

`blade_parallel.py` diagnoses native BLADE `ExpF` calls on artificial arrays
through two actual loky workers. It records worker interpreters/import paths,
small-array and large-array transport with/without memory mapping, and full
chained exceptions for every failed phase. It loads no biological observations,
runs no `Framework` search and changes no baseline defaults. Completing this
diagnostic is distinct from passing every probe or recovering a benchmark.
`blade_transport.in_memory` is an explicit joblib array-transfer context for
the unchanged BLADE call. It changes only `max_nbytes=None`; it does not select
another backend or worker count. `svr_initialization` applies the original
source-only positive log-variance mask and per-query full-depth CPM transform,
then calls the native SVR initializer on every original query with twelve
workers. It validates output axes, finiteness, fractions and the original
no-feature-selection rule. This is a component diagnostic, not a substitute
for complete native Framework/search/restarts or a deconvolution score.
