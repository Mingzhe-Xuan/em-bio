# Paired main-benchmark sensitivity

This module extends the existing appendix Table 12 to every Table 1 comparator.
It reads saved predictions and never fits a model. `analysis.py` validates the
original query/type axes, targets, macro weights and evaluation clusters, replaces
DSSC's archived diagnostic initialization with the main table's saved initialization
1, and replays all 39 main scores. MuSiC and MuSiC2 use seed 20261214.

In `source-data.zip`, `paired-main-effects.json` and `paired-main-effects.tsv`
contain the current Table 12 results. `paired-main-primary-predictions.tsv`
and `paired-main-cluster-draws.npz` retain their inputs. The older
`music-paired-effects.json` records the previous three-seed loss-average
analysis; `music-main-results.json` retains the individual seed results.
Those historical entries remain unchanged as provenance.

Point differences use unrounded RMSE from the same saved predictions as Table 1.
For example, Pancreas GPGA and MuSiC2 have RMSE 2.12098431 and 3.77816982 percent,
giving a difference of -1.65718551 percentage points and a displayed range
[-2.260, -1.228]. The older seed-loss average gave MuSiC2 RMSE 4.72560922 percent
and the superseded difference -2.60462491. The build checks all 39 primary-run
scores against the main export before formatting the 36 paired differences.

For each dataset, all methods share the same 2,000 multinomial cluster draws.
Original macro weights are multiplied by cluster multiplicities and normalized
before taking square roots of weighted MSE. Mixtures has six physical-composition
clusters, Pancreas four donors and PBMC eight donors. Technical libraries and
both PBMC conditions retain their within-cluster relationship. The reported
percentiles quantify fixed-prediction weight sensitivity conditional on reference
fits and calibration. Inference seeds, reference fits and calibration are fixed.

`build.py` runs only within an immutable Slurm source snapshot. Inputs are the
SHA-pinned prior manuscript build, original sealed evaluation bundle, and DSSC
primary prediction producers. It produces the 36 paired effects, 39-score replay,
shared draw matrices, primary-prediction/provenance exports, an appendix table,
and a compiled editable article with page previews and a transfer manifest.
Existing source-data members and scientific figures are retained byte for byte.
All non-appendix author TeX is checked against the pinned parent.

Example, within the repository's Slurm snapshot launcher:

```text
scripts/paper_drafts/paired_revision/build.py --parent PRIOR_BUILD
  --parent-manifest-sha256 SHA256 --input ORIGINAL_BUNDLE
  --dssc-root DSSC_PRIMARY_FITS --output NEW_BUILD
```

Local lightweight validation:

```text
python -m pytest tests/test_paired_article.py
```
