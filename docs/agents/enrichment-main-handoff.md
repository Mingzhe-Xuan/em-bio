# Enrichment-only main text

The editable ICLR source is complete. Results 4.4 contains the enrichment summary
and an Appendix F link. The original two-panel Figure 4, source allocation,
program sizes and functional recurrence prose are placed in Appendix F.

The original main section is preserved verbatim as LaTeX comments between
`SAVED MAIN PROGRAM SECTION` markers in
[results.tex](../paper/iclr_draft/sections/results.tex). Its active replacement
and the Appendix F addition have separate markers. The archived content was
reconstructed exactly during validation. Restore instructions are in the
[draft README](../paper/iclr_draft/README.md).

Source checks pass: four main figures, 22 total figures, 21 tables, unchanged
active numeric facts, 33 main scores, 11 averages, four ranking pairs, 42 citation
keys and 12 appendix targets. Escaped percent signs are preserved while source
checks ignore comments. All 31 evidence members and protected Nature files
retain their hashes. The seven-paragraph introduction and RMSE conventions are
unchanged.

PDF verification is pending. The current local PDF remains the validated build
4797. Slurm job **4802** was submitted from source
`534f443cdcd7cb7f77264351d62c72cca5935944` to
`/data/users/xmz/em-bio/runs/manuscript-publication/iclr-enrichment-main-v1`.
It reuses the exact figure assets from build 4797, whose completed-manifest SHA
is `76ec939a1f33a34356180d35f855d03c71ccbeec4f08b7fa0c895f20c0828883`.

At the last successful inspection, job 4802 was pending and node42's 48 CPUs
were allocated to exclusive timing job 4787. That measurement allocation was
preserved. Later Paramiko handshake EOF and native OpenSSH gateway closure
prevented further management access. No duplicate job was submitted, no job was
cancelled and the requested time-limit change was never executed.

Dedicated local proxy 20168 and all local SSH processes subsequently exited.
Remote port 1080 release could not be verified after the route dropped. Before
starting another proxy, perform the permitted network-only diagnostic and
attribute any remaining listener under the AGENTS.md procedure.

Resume by recording the connection purpose, restoring and verifying the network
route, pulling the latest source, and checking **4802** before submitting any
replacement. If it completed, fetch its manifest and receipt, validate all
artifact hashes and inspect the full PDF. Expected figure numbers are application
4, additional ablation 5 and the former Figure 4 as appendix Figure 8. Verify its
page falls within Appendix F, the 12 live appendix links and page layout. Adopt
only after the compiled TeX matches the current editable sources.

Local scratch helpers are in `tmp/iclr-enrichment-main/`: `remote.py`,
`review_checks.py`, `adopt.py` and `check.py`. They are workspace conveniences;
the immutable Slurm source and output identifiers above are authoritative.
