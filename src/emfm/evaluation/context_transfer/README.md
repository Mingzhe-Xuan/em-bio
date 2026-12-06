# Cross-type paired-reference eligibility

Biological question: does donor/sample context inferred from other immune types
help predict one left-out type's expression? This is a mechanism prerequisite
for shared reference adaptation, not a deployable deconvolution method.

`fit_anchor_context` accepts only gene x anchor-type x reference-template
profiles and observed anchor counts. The target type is absent from this API.
It uses known anchor RNA shares and the unchanged fixed-mixture EM/direct
solver to estimate reference-template coordinates, not actual donor identity.

`target_profiles_by_alignment` keeps the anchor fit fixed while cycling only
target-type reference donor labels through all nonidentity offsets. Uniform
reference marginals stay unchanged. `score_profile` evaluates the observed
left-out type; only a separately flagged in-sample oracle fits that type.

`run_context_transfer` preserves the old genes, donor holdouts and source
pools. It compares all other types versus prespecified CD4/CD8 and CD14/FCGR3A
partners. All raw query counts/fits/rows and failures are retained; the biological
unit is the donor. Pure-type anchors are unavailable oracle inputs. Even a
positive result does not prove genetic causation, deployable proportion accuracy
or novelty: shared handling and biology can both explain context covariance,
and SCDC/BLEND already address reference weighting.

Real source processing/scoring is Slurm-only; local fixtures are tiny. No old
model, default, reference or result is replaced.
