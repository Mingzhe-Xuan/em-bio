# Task infrastructure

`windows_proxy.WindowsProxyCommand(command_line)` adapts the stdout/stdin pipes
of one owned OpenSSH process to Paramiko's socket interface. Queue-based reads
avoid selecting a Windows pipe; sends return the actual unbuffered write count,
allowing Paramiko Transport to retry short writes. Zero means no bytes written.

The adapter records `proxy_send_calls`, `proxy_short_writes` and
`proxy_sent_bytes`. These are transport diagnostics, not scientific results or
evidence that short writes caused a particular observed failure.

Closing terminates only the exact process this object created, is idempotent,
and uses a bounded wait. The class neither discovers nor terminates other SSH
sessions, modifies SSH configuration, creates extra proxy holders, or bypasses
the remote health/source synchronization gates. Paramiko is an optional local
management dependency; model and data modules do not import this package.

`r_runtime.runtime_target(root)` reserves only a new `.venv-emixed-r` task
environment and refuses existing or linked targets. `relocate_r(venv)` operates
only on the pinned Debian payload already extracted into that venv's `runtime`
directory: it redirects R's configuration symlinks, relocates two shell launchers
and writes a dedicated `bin/Rscript` wrapper. It does not edit author EMixed R
code, the operating system, or other Python/R environments. Inputs are the
verified OS-matched packages; output is a relocation record. Use only through
the Slurm installer, which first creates the Python venv, checks shared-library
resolution and executes both base-R linear algebra and the unchanged author's
tiny oracle. Tcl/Tk and package compilation are outside this headless runtime.

`audit_workspace.shared_audit_output(repository, run_id)` reserves an output
under `/dev/shm/em-bio-<uid>-clinical` with an exact owner/repository marker and
private parent permissions. It checks the actual output filesystem's free
space and refuses unknown directories, links or any existing run. This is
volatile scratch for small audits when persistent disk must retain its buffer;
full artifacts must be transferred and SHA-verified before adopting results or
removing the exact owned run. It does not delete or move any files itself.

`audit_workspace.shared_task_output(repository, run_id, category)` reserves a separate owner/repository/category-marked private directory under `/dev/shm/em-bio-<uid>-<category>`. Unknown identities, links, existing runs, unsafe names and insufficient actual output space are refused. Node-local experiment outputs must record their node and volatile status, be retrieved with full SHA, and only then be removed by exact task scope. Existing clinical audit paths/identity remain unchanged.

`evidence.bundle_platform_evidence(receipt, target)` requires all four declared80/160 platform-stress runs and independent successful matching Slurm statuses. It rehashes every config and artifact, streams opaque files into an exclusive ZIP_STORED archive with an internal source/size/SHA manifest, rechecks bytes while copying and reports the full archive SHA. Bulk validation and packaging run in Slurm; source files are never changed. Local SFTP archive and member hashes remain mandatory before adopting scientific outcomes.

`evidence.bundle_pseudomixture_evidence(receipt, target)` uses the same opaque writer after requiring both independently successful raw-expression controls, all original8/6 folds, identical frozen protocol and matching source/job/config hashes. Every recipe, numeric head and prediction artifact is included and rehashed. Missing/changed sources, unsafe relative names and existing output are refused; no scientific arrays are parsed during packaging.

`evidence.bundle_cancer_evidence` requires all seven assembly/native jobs, independently successful statuses, full200-part/417,571,156-byte publisher assembly, both author-loader/native replays and both full6/8 readouts. A declared eighth HTTP acquisition job must also succeed with matching source/manifest; SFTP acquisition does not require an HTTP job. It includes every artifact plus publisher/resource manifests and uses the same exclusive opaque writer. Missing native evidence, unsafe/corrupt members and pending/failed declared producers are refused. Acquisition transport never replaces the full publisher-model SHA gate.

`archive_pruning.prune_verified_archive` removes one exact redundant transport ZIP only after complete independent local backup proof, successful original package, entire archive and every retained source/member hash agree. It restricts paths/ownership, compares the canonical member index and checks file identity again after a durable caller-supplied preflight. No original source or metadata is deleted; no recursive deletion or storage-budget reduction occurs. Real validation/pruning uses the dedicated Slurm entry; tests use tiny opaque files.

`partial_gate_evidence.bundle_partial_gate_evidence` requires independently successful original six-fold/144-row screen provenance, all24 unique complete summaries with explicit failures, and the exact independently successful original author read-cache source. It includes every artifact/status/config from both sources in a lossless exclusive ZIP with member SHA and the unchanged double-payload storage reservation. It refuses reduced scope, corrupt sources, mismatched provenance or existing output. Actual packaging uses Slurm, and complete SFTP/archive/member verification precedes scientific adoption.

`resource_pruning.prune_assembled_parts` removes only canonical formal model transport parts inside explicitly named task cache directories. Full retained publisher model and independent local backup SHA must agree; the contiguous manifest and every selected part are rehashed before a durable preflight and identity recheck. Complete and explicitly declared subset caches are separate modes. It retains the formal model, manifests, incoming prefixes and all other files. No recursive removal occurs; real validation/unlink uses Slurm. One directory's completed prune does not imply another directory succeeded; retain each durable preflight when a later directory fails.

`native_pseudo_replay.bundle_native_pseudo_replay` packages one complete original6/8 cancer-native pseudo-control, every fixed and selected head/query/recipe/selection, and its complete measured-feature and native-loader parent evidence. Every producer artifact is rehashed, including the two generated training feature caches per fold that remain unchanged on server. Only those reconstructible caches are omitted from transfer, with explicit full source paths/size/SHA in `retained-source-caches.json`. This is complete deployment replay evidence, not a copy of every training byte; reports must retain that distinction. Failed/incomplete source/view/fold/native/parent evidence refuses. The existing writer retains double included-payload storage reservation and exclusive lossless ZIP/SFTP SHA gates.

`persistent_workspace.validated_persistent_root(repository, root)` accepts only an existing absolute, current-UID-owned private directory whose workspace.json exactly identifies this repository/remote/UID/purpose. Symlink ancestors/marker, unknown identity and unwritable storage refuse. `persistent_task_output` creates an exclusive private runs/category/run directory after checking the actual output filesystem for8GiB reserve plus twice the estimated payload and at least64MiB scratch. It never migrates source/data or changes environments. Real use requires Slurm; local tests use tiny opaque/synthetic files and emulate POSIX permission metadata on Windows.

`clinical_evidence.bundle_clinical_classical` requires independently successful complete six-fold clinical classic controls, every declared subject-label budget/fixed baseline, all replayed heads, unmodified author-R execution and the exact successful raw-count parent cache. It packages every producer and parent artifact, source/config/status and frozen plans in a lossless archive with complete member SHA. No generated feature cache is omitted. Real bulk validation runs through Slurm with the actual output-filesystem8GiB reserve plus double payload/scratch; full SFTP/archive/member verification is required before adopting held-out scores.

`source_admission.prove_standalone_additions(repository, submitted_commit, execution_commit, allowed_additions)` compares Git blob identities for every pre-existing runtime source/configuration file and refuses any changed/missing file or undeclared addition. Its narrow use is admitting new standalone, unreferenced audit tools while older jobs wait in Slurm. It is not a general program-equivalence proof. Preserve original submission receipts and separately record the proof, actual execution commit and allowed new files; native/data/publisher gates still apply. Modified scientific entrypoints or imported modules require a separate experiment/source decision, not this exception. The module uses only standard-library provenance operations and never imports model code.
