# Optional measurement-order model

`PowerObservation(R)` takes all original positive normalized pure-source gene
profiles. For a known composition `theta`, type scales `eta` and positive power
`beta`, it models a physical mixture before a shared power response:

`p_g ∝ [sum_k theta_k (R_gk exp eta_k)^(1/beta)]^beta`.

`components` returns normalized log probabilities and analytic scores. `fit`
fits type scales, optionally power, on known calibration wells. `predict`
scores independent wells without refitting. `information` projects the power
score against type-yield nuisance scores and reports local information.

Pure samples give the same pure profile at every power and type scale. The
linear `beta=1` submodel uses the same calibration likelihood and labels.
The last type scale is zero to fix a gauge. No hard bound or prior on power
creates artificial identification. Failed/nonstationary trials remain visible.

This is a phenomenological power-mean family and direct likelihood fitting,
not a new EM algorithm or a validated UMI collision model. Shared power,
stable source profiles and transferable type scales are optional assumptions;
arbitrary gene-specific assay bias remains a competing explanation. Local
information conditional on a source estimate does not establish biological
truth, global uniqueness or uncertainty coverage. Original models are unchanged.

The separate query.fit_query holds calibrated power and type yields fixed and
estimates physical composition on the simplex, including zero faces. It uses
symmetric SLSQP starts and a first-order stationarity check; for nonlinear power
this is not a global optimality certificate or an EM step. At power one the
readout agrees with count mixing plus the supplied type-yield conversion.
Failed calibration skips query fitting explicitly.

During constrained optimization, trial coordinates can temporarily miss the
sum-to-one equality. The objective uses its exact homogeneous extension to
positive-total nonnegative coordinates. This leaves the simplex likelihood and
gradient unchanged; the public physical validator and final feasibility/KKT
criteria remain strict. It does not clip compositions into feasibility.
