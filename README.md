# EM versus foundation models in biological response prediction

This project tests whether a constrained statistical model fitted with EM can
replace pretrained models on a meaningful biological prediction task while
improving computational cost and preserving or improving predictive accuracy.
The initial task is held-out drug-dose response distribution prediction using
sci-Plex2. This is an unproven research hypothesis, not an established result.

Research status and operating rules are in `AGENTS.md` and `docs/agents/`.
The candidate rationale is recorded in `docs/candidates.md`.

Code modules will live in `src/emfm/`, executable entry points in `scripts/`,
and targeted correctness checks in `tests/`. Raw data, models, environments,
logs, checkpoints, and generated results are excluded from Git.

All material remote compute must run through Slurm. Source edits are made
locally and synchronized to the server through a confirmed Git remote.
