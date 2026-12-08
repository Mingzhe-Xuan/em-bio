# Independent fixed-RNA mechanism experiment

`run.py --help` declares the Slurm-only interface. Each job attempts the entire
100-query/600-method-row grid of one original donor, including failures. A full
first-donor job can serve as an environment/integration pilot and then be reused
as one of the eight producers; it is not a smaller substitute for the final
experiment. No scientific query is generated or fitted on the login node.

Inputs are SHA-pinned original main-biology/raw/discovery/input-bundle producers
and an immutable layout. Existing author source/archive caches and Rscript are
passed explicitly. Run through `scripts/external_baselines/slurm_snapshot.sh`
with the published source and a verified CPU environment that contains the
dependencies of all three external methods. No new GPU is needed.

Tracked configuration pins refer to exact bytes from the published Git blob,
not a Windows checkout with CRLF conversion. Producer input pins still refer
to their own immutable completed manifests and status files.

`summarize.py` requires all eight complete original donor identities, a shared
donor-source version, full artifact/status SHAs and the same protocol. The
result is donor-balanced, preserves failed denominators and keeps these
mechanism curves separate from the original four benchmark main table.
Its optional `--plots` requires Matplotlib and saves separate PDF/SVG curves;
the existing verified plotting environment can run this collector without
installing anything into the author fitting environments.

Outputs include generation arrays/role metadata, the full integer query grid,
original replay audit, unique-query fit traces, every method result, failure
list, donor curves and complete-grid summary. Failed generator rows in the
count archive have a separate validity mask and are never sent to inference.

See [module contract](../../src/emfm/evaluation/fixed_rna_mechanism/README.md)
and [analysis protocol](../../docs/research/deconvolution-biology-capacity-robustness-v1.md).
