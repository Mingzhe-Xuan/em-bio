# Paired-source background prediction: primary gates failed

The [frozen diagnostic](deconvolution-paired-predictivity-v1.md) completed all 3,840 raw held-out count scores, 16 eligible source audits, 32 valid query cell splits and 128 prediction attempts, with zero source/prediction/scoring exceptions. All original training panels/references, observed pools/RNA-source truth and parent free-model likelihood/type margins replayed. Both primary gates failed, so no joint paired EM is implemented on this evidence.

This is a restricted **oracle** prediction test: input-state query type profiles are known, whole query donors are excluded from source fitting, and opposite-state validation counts do not fit. It is not a bulk composition experiment, a universal oracle bound, or proof that all paired biological information is absent.

## Complete scores and controls

Raw conditional NLL/read is averaged over types/seeds/halves within each actual query donor, then across eight donors. Lower is better. Forward control→stimulated is primary; reverse is secondary.

| Pseudocount | Direction | No coupling | Stable copy | Stable half-copy | Paired half | Mismatched half |
|---:|---|---:|---:|---:|---:|---:|
| 0.5 | forward | 4.98510694 | 4.96285813 | 4.96451247 | 4.96751967 | 5.01105174 |
| 0.5 | reverse | 4.71246998 | 4.67531003 | 4.68474352 | 4.71315300 | 4.71754853 |
| 0.001 | forward | 4.99179510 | 5.06817526 | 4.99715924 | 4.99043519 | 4.99797229 |
| 0.001 | reverse | 4.72075725 | 4.70518733 | 4.69860677 | 4.72514252 | 4.72097558 |

Paired prediction must improve at least 6/8 donors against **each** of the four controls at **both** pseudocounts. All score coverage and source eligibility checks passed; donor-level gates did not.

| Pseudocount | Direction | Wins vs no coupling | Stable copy | Stable half | Mismatched half | Gate |
|---:|---|---:|---:|---:|---:|---|
| 0.5 | forward | 4/8 | 7/8 | 3/8 | 5/8 | FAIL |
| 0.5 | reverse | 3/8 | 6/8 | 4/8 | 3/8 | FAIL |
| 0.001 | forward | 2/8 | 7/8 | 7/8 | 4/8 | FAIL |
| 0.001 | reverse | 1/8 | 7/8 | 7/8 | 1/8 | FAIL |

At 0.5, the paired model improves aggregate forward loss over no coupling, but only 4/8 donors improve; donor 1039 contributes a large loss reduction (-0.14042726), while several others worsen. Beating stable copy in 7/8 donors does not establish superiority over stable half-copy (3/8) or mismatched pairing (5/8). At 0.001, only 2/8 improve over no coupling and 4/8 over mismatching. Favorable comparisons cannot replace the frozen joint controls.

Reverse prediction also fails; it was never permitted to rescue the primary direction. Pseudoinverse projection, point conditional prediction, source smoothing and limited training donors remain estimation choices. These results do not establish that every possible condition-dependent model would fail. They do withhold support for implementing the proposed paired Gaussian coupling as our next successful improvement.

## Costs, integrity and scope

Core elapsed time was 1.197 s, including source attempts 0.278 s and prediction attempts 0.085 s. The independent Slurm terminal record reports 5 s end to end. No GPU, new package, bulk fraction fit or foundation-model comparison was used.

Source `2fa7634c804ef42f167fcf8f71241dc286ea30a6`, Slurm job 3621, independent terminal exit 0. All 11 files (6,246,889 bytes), including every score, source/projection factor, oracle prediction, cell audit and attempt, were adopted over bounded resumable SFTP and checked against full producer SHA-256 records. An interrupted dedicated SSH holder was diagnosed as terminal with its local PID absent and remote loopback port released; a single fresh holder resumed the same byte prefixes without re-running the experiment. No local numerical trace decoding or rescoring.

- Completed manifest SHA-256: `7cef0a7d9017ddc609c345bc2ce3049287741aff34467cffa11febb203b26e23`.
- Independent status SHA-256: `fd484e18add09bffa37f23ea5e10e4df7e0c3d4330c293261e895f4d3c550044`.
- 76 unit/regression tests passed; every old model/default/hypothesis/failure remains available.

The [fixed ISLET/imply source audit](deconvolution-paired-nuisance-design-audit-v1.md) also rules out broad temporal/random-effect/EM novelty claims. Next research will examine whether another measured biological quantity, such as nascent/pre-existing RNA, can constrain deconvolution. Dataset channel semantics, independent biological units, identifiability and existing kinetic/deconvolution methods must be audited before implementation; no new result or novelty is claimed for that direction.
