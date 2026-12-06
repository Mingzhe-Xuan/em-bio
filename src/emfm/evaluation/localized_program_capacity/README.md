# Post hoc finite-family capacity diagnostic

This reads the complete frozen localized-program producer. It fits no models
and changes no benchmark or primary result. **Query truth is used for diagnosis
only**, never inference or model selection in the original experiment.

The source and matched-random eligible local families each include the stable
model. A third finite family adds the fixed prior full-four estimator to the
source local family. Per-case minimum true MSE supplies an empirical oracle
lower bound within that finite fitted set. All eligible candidates must have
certified full fits for a complete bound; failed or missing candidates cannot
silently become a favorable partial oracle. Unsupported source candidates
remain explicitly recorded.

Outputs include every candidate's true error and proper held-out score, selected
versus oracle fraction-risk regret, per-donor comparisons and separate oracle
capacity checks. Original MSE definitions and finite-family lower-bound
orderings are verified. Parent primary gates cannot be rescued by an oracle.
This distinguishes finite-family capacity from model-selection error on these
development cohorts; it is not a universal expressivity or identifiability
theorem and cannot establish that a deployable selector exists.

All actual fit-trace parsing and numerical diagnostics run under Slurm. Local
unit fixtures are synthetic; all generated results require complete SFTP/SHA
adoption and an independently successful producer status.
