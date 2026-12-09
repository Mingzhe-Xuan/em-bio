# External baseline matrix

All actual data preparation, fitting, encoding, training and compilation runs
inside Slurm. The preparation entry requires the existing raw/baseline/Kang/
Baron/pancreas/profile/coherent/program inputs and statuses used by the frozen
source pipeline, plus storage-root, a unique run ID and exact submitted source.

The generated bundle preserves every original fold, gene axis, target and
calibration budget. Native technical references are explicitly labelled.
Evaluation truth is separate from inference inputs. Every run checks exact
source/status/protocol and all artifact hashes; original source files are
edited locally and synchronized by Git only.

The run.py entry accepts a method, dataset (or all), complete input bundle,
input-status/source/manifest-SHA, source-cache, archive-cache, base-R executable
and the standard storage/run-ID/current-source arguments. It keeps every failed
fold in the producer summary. count-pooled-squarem is a mandatory original
native baseline replay, not an external algorithm. Both DWLS signatures and
both EPIC variability settings are predetermined, with no evaluation selection.

install_authors.py defaults to BayesPrism. The optional --group weighted,
blend or all installs the pinned source dependency closure in topological order
inside the task-private R library, with exact versions and source markers.
Compilation is Slurm-only; an unrelated existing package is never overwritten.
R version comparisons use native `package_version` semantics: a DESCRIPTION
version such as `2.0-3` is equivalent to the installed representation `2.0.3`.
Source archive hashes, exact source markers and installed-library paths remain
mandatory. An existing unmarked package is refused even when its version agrees;
an interrupted task installation must be separately audited and quarantined
before the same pinned source is rebuilt.

`audit_blade_inputs.py` measures retained source RNA only, without evaluation
labels. Once the original BLADE run completes, `blade_readouts.py` validates
both completed parents and every artifact, then derives a separate zero-refit
full-panel RNA readout under the explicit source retained-mass transfer
assumption. Original coefficients, conditional predictions, native calibration
budget and all parent failed folds remain preserved. Neither source audit nor
real readout scoring may execute outside Slurm.

For resource recovery, `recover_payloads.py --native-proxy-chain` is an optional
transport through the same authorized SOCKS1080 then local HTTP7897 path as the
compute-node health check. It uses curl's native `--preproxy` and `--proxy` instead
of the Python HTTP relay. The default remains the relay. Every job still checks
its compute-node network path, exact byte ranges, retained prefixes and complete
publisher SHA before adopting a resource. The chosen transport is recorded in
the producer config; a successful HEAD alone does not prove the payload transfer.
`--network-health-attempts {1,2,3}` optionally budgets up to three fresh compute
health checks, recording every attempt. Its default remains one; no timeout,
TLS requirement, byte-range check or publisher checksum is relaxed.
`--direct-socks` is a separate optional transport through that same dedicated
SOCKS1080 holder without HTTP7897. It is exclusive with `--native-proxy-chain`,
uses a matching fresh direct-SOCKS compute-node health check, and never starts
the HTTP relay. All exact-range and full publisher SHA checks are unchanged;
the original relay/chain defaults remain available for comparison.

`recover_payloads.py --ubuntu-mirror https://mirrors.ustc.edu.cn/ubuntu/`
optionally uses an approved HTTPS mirror for the same pinned Ubuntu packages;
the TUNA base is also supported. Only the requested URL changes. Keep the
original inventory and all publisher SHA/size/version pins; the completed
resource manifest is byte-identical to that original inventory. Default URLs,
transport choices and every prefix/full-file check remain available unchanged.

`--http1-only` explicitly requests HTTP/1.1 when a resource path has a diagnosed
HTTP/2 framing failure. Default negotiation is unchanged. Use the existing
range size/deadline options for bounded requests; no truncated body can extend
a verified prefix and full publisher hashes are still required for adoption.

`run.py --method bayesprism-full-rna` is a separate optional full original-panel
RNA readout of the unchanged default BayesPrism pipeline. Preserve the legacy
`bayesprism` run and use a new run ID. The native selected gene IDs/final theta,
raw pooled source retained-RNA mass and removed query mass are saved in the author
details. Extrapolation uses a declared source-to-query retained-mass assumption;
the author's reference update does not guarantee it. This option changes no
native fitting settings or calibration label budget.

`download_316m.py --transport direct-socks` is an optional resource-only recovery
for the exact already pinned original316M publisher assets. The default remains
`http-relay`. The direct option first verifies the actual compute-node SOCKS1080
path, then requests exact bounded HTTPS ranges through that proxy with HTTP/1.1;
it does not call the HTTP7897 relay. Complete publisher sizes and SHA are required
before the independent persistent model files become formal assets. Old home
partials are preserved. Asset acquisition and hashing run in Slurm, and neither
download success nor a health check counts as model integration or accuracy.

`diagnose_runtime.py --kind blade-parallel` is a separate Slurm-only synthetic
software check for the pinned BLADE source and original literal interpreter.
Request two CPUs. It compares native `ExpF` calls on small and larger-than-1MiB
artificial arrays through loky, with memory mapping enabled and disabled, and
saves full exception chains. It does not reduce the original baseline worker
count or fitting grid. The original `blade` and `cuda` diagnostics remain
unchanged; neither a successful diagnostic job nor passing these transport
checks establishes that real technical folds have been recovered.

`run.py --save-error-tracebacks` optionally writes each failed fold's full
exception chain to a separate ignored run artifact and records its filename.
Use a new run ID when diagnosing an existing failure. The original concise
error remains; neither failed folds nor author search/worker budgets are
removed or changed. This flag is off by default and does not alter successful
predictions, source roles or the comparison protocol.

`blade_readouts_after_complete.py` is an optional Slurm continuation for a full
diagnostic BLADE replay. Supply the exact `--parent-job` and `--parent-source`
instead of a not-yet-existent parent manifest hash, plus the original input
and source-mass audit pins accepted by `blade_readouts.py`. Use `afterok` on
the replay job and a new output run ID. It verifies the terminal parent, all
34 ordered folds, every artifact and exception traceback before freezing the
parent hash and invoking the unchanged zero-refit RNA readout. Failed folds
remain null; the old producer and old readout are never replaced.

`run.py --blade-in-memory-joblib` optionally disables joblib's automatic array
memory maps around the unchanged native BLADE run. The default is unchanged;
the flag is rejected for other methods. Worker count, backend, reference/query
arrays, native search/restarts and RNA readout are not modified. This targets
the observed temporary-memmap truncation traceback and can increase RAM use.
Use a new run ID and retain prior failures. Joblib documents the transport
setting in [parallel_config](https://joblib.readthedocs.io/en/stable/generated/joblib.parallel_config.html).

`diagnose_blade_svr.py` checks that transport on an entire predeclared original
technical fold using all original queries, the unchanged source-variable-gene
rule, the three original SVR nu candidates and twelve workers. It requires
Slurm, exact original input pins and the diagnosed selected-gene count. It
does not read evaluation fractions or run Framework/HPO, and passing it is
not recovered full-baseline accuracy. The old synthetic diagnostics remain.
