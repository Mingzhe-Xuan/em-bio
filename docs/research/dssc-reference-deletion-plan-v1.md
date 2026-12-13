# DSSC whole-reference deletion completion

This adds DSSC to the existing finite-reference sensitivity analysis on the
original Kang and Baron tasks. The primary setting is the completed major
comparison's paper-PCC selector and original three final initializations.
The original estimator, author updates and source-to-original-panel RNA
readout remain unchanged.

## Inputs and refits

Use the frozen original input bundle from job3688 and the adopted major main
prepared/fitted/aggregate producers. Each observed panel, query count vector,
type axis, evaluation truth and original query weight remains fixed. Remove
all actual source cells belonging to the selected identity, then rebuild
source profiles, 32 reference-derived auxiliary inputs, marker selection,
native reference-recovery CV and final fits from the remaining donors. CV
uses the unlabeled query expression together with the reference-derived
auxiliary inputs and scores reference recovery; it never sees query
proportions or clinical labels. Each query's whole
donor remains excluded and at least two real donor/type sources must remain.
The auxiliary inputs are never evaluated or given extra observed labels.

The exact certified-PCC search uses the same native rounded criterion,
first-maximum order and full-grid fallback as the independently checked major
comparison. The choice is fixed before these deletion outcomes. Keep the
source-preparation seed and the three original final initialization offsets;
query evaluation outcomes do not select parameters, starts or panels.

## Designs and denominators

There are eight Kang and four Baron reference identities. Removing a donor
leaves112 Kang and12 Baron query-condition refits over the complete designs;
all three initializations produce372 planned prediction records. First run
one identity in each dataset as an input/readout pilot, then extend the same
implementation to every remaining identity.

The fixed-query design retains every original query. The removed donor's
own query already excluded that identity and therefore reuses its exact saved
original prediction. The changing-cohort design uses the same new fits but
also omits that donor's queries. Report absolute MSE/RMSE for each identity,
design and initialization; initialization mean/SD are separate summaries.

Every failed fit remains represented. Incomplete settings have null aggregate
errors and explicit complete denominators. Native iteration stopping flags
are reported alongside finite budget outputs. Enumerated identity deletions
describe the available cohort; they are not independent population draws.

## Validation and delivery

Seven synthetic contract tests cover source removal, exclusion/support,
unchanged-anchor reuse, source-only auxiliary inputs, both aggregation designs,
failure denominators and target/error tampering. Real fitting and aggregation
run only through immutable Slurm snapshots. Verify exact job/source/status,
all producer artifact sizes/SHA-256 and complete query axes before adopting
compact results through temporary SFTP files and full SHA checks.

Implementations: [module](../../src/emfm/evaluation/dssc_completion/README.md),
[entry points](../../scripts/dssc_completion/README.md),
[frozen design](../../configs/dssc-reference-deletion-v1.json).
Existing clinical/efficiency jobs and all old results remain intact.
