# MuSiC / MuSiC2 baseline execution

`native.R` sources the exact author `analysis.R`, `construct.R`, `utils.R` and
`music2.R`. It calls `music_prop` or `music2_prop` with the original defaults.
No TOAST or simulation function is used; the optional packages for those
functions are not required to source and run these inference kernels.

The evaluation uses real single-cell reference rows and original donor IDs.
Unmodified native cell fractions, removed genes, convergence reports and warnings
are preserved, alongside the separately labeled source-yield RNA conversion.
The same-column singleton workaround applies only to MuSiC's matrix interface,
never to MuSiC2's cohort/resampling data. See the [module](../../src/emfm/evaluation/music2_baseline/README.md).
