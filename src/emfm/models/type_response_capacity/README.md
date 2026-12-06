# Same environment, type-dependent response capacity

`response_bases(reference)` receives positive gene × type × training-donor
profiles. Center log profiles over genes, then donors. The shared environment
has three alternative response spaces: identical gene effects across types,
type-specific gene effects with a shared donor coordinate, and independent
cyclic donor shifts for each type. The shifts preserve each type's full gene
covariance while destroying cross-type correspondence. All use the same
geometric-mean baseline and the minimum positive algebraic rank across spaces.
Rank zero is explicitly ineligible, without zero padding or a capacity claim.
Covariance preservation refers to the full permuted source tensor before rank
truncation; retained basis variances are not asserted identical. These are
equal-dimension subspace comparisons, not matched covariance-prior comparisons.

These are orthonormal **subspaces** for a representation diagnostic. Removing
singular-value scaling isolates direction from prior strength; this is not a
fitted biological factor model or an original SVD algorithm. Spectra, ranks,
permutations and observed basis hashes are returned without large tensors.

`split_cells` deterministically partitions every target type's observed cells
into disjoint halves. `clr_profile` forms pseudocount-smoothed centered log
profiles. `fit_projection(mean,basis,fit_clr)` fits coefficients using only the
fit half; the validation half is absent from its interface. Evaluate the other
half and reverse directions. Pure target type labels are oracle information:
no deployable deconvolution or RNA-fraction accuracy follows from these scores.
