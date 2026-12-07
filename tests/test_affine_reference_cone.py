import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from emfm.models.affine_reference_cone import AffineReferenceCone,fit_affine_cone
from emfm.models.affine_reference_cone.fit import linear_certificate
from emfm.models.template_gene_context import TemplateGeneContext
from emfm.models.template_gene_context.ecme import fit_strict_free


def example():
    reference=np.array([[.4,.5,.1,.1],[.4,.3,.1,.1],[.1,.1,.3,.4],[.1,.1,.5,.4]]).reshape(4,2,2)
    counts=np.array([1400000,600000,900000,1100000])
    return counts,reference


class AffineReferenceConeTests(unittest.TestCase):
    def test_original_convex_family_embeds_with_correct_physical_mass(self):
        counts,r=example();m=AffineReferenceCone(counts,r);w=np.array([[.1,.4],[.2,.3]])
        b=m.from_joint_weights(w);a=m.evaluate(b)
        np.testing.assert_allclose(a['probability'],r.reshape(4,4)@w.reshape(-1),atol=1e-15)
        np.testing.assert_allclose(a['weights'],w.sum(axis=1),atol=1e-15)
        self.assertGreater(a['minimum_type_gene_contribution'],0);self.assertLess(a['mass_error'],1e-14)
        self.assertTrue(m.identification['type_identified'])

    def test_signed_coordinates_and_proper_gradient(self):
        counts,r=example();m=AffineReferenceCone(counts,r);w=np.array([[-.5,1],[.25,.25]])
        b=np.concatenate([q.T@(r[:,k,:]@w[k]) for k,q in enumerate(m.bases)]);a=m.evaluate(b)
        np.testing.assert_allclose(a['probability'],counts/counts.sum(),atol=1e-15);np.testing.assert_allclose(a['weights'],[.5,.5],atol=1e-15)
        for i in range(m.dimension):
            delta=np.zeros(m.dimension);delta[i]=1e-7
            difference=(m.evaluate(b+delta)['objective']-m.evaluate(b-delta)['objective'])/2e-7
            self.assertAlmostEqual(difference,a['gradient'][i],places=7)
        info=m.reference_coordinates(b);np.testing.assert_allclose(info['minimum_norm_reference_coordinates'],w,atol=1e-14)
        self.assertTrue(all(info['reference_coordinates_unique_by_type']));self.assertAlmostEqual(info['negative_coordinate_mass'][0],.5)

    def test_convex_solver_recovers_extrapolated_true_fraction_and_global_bound(self):
        counts,r=example();old=fit_strict_free(TemplateGeneContext(counts,r,np.empty((4,0))));m=AffineReferenceCone(counts,r)
        fit=fit_affine_cone(m,initial_joint_weights=np.asarray(old['joint_weights']))
        self.assertTrue(fit['converged'],fit['status']);np.testing.assert_allclose(fit['weights'],[.5,.5],atol=2e-5)
        self.assertGreater(old['weights'][0],.51);self.assertLess(fit['negative_log_score_per_read'],old['negative_log_score_per_read'])
        certificate=fit['final_linear_certificate'];self.assertLessEqual(certificate['gap'],1e-6)
        truth_loss=-float((counts/counts.sum())@np.log(counts/counts.sum()))
        self.assertLessEqual(certificate['global_objective_lower_bound'],truth_loss+1e-12)
        self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-12));self.assertFalse(fit['probabilities_clipped'])

    def test_dual_residual_correction_independent_of_primal_oracle(self):
        counts,r=example();m=AffineReferenceCone(counts,r);b=m.anchor
        actual=linear_certificate(m,b);self.assertTrue(actual['converged']);self.assertGreater(actual['gap'],0)
        gradient=m.evaluate(b)['gradient'];nu=actual['dual_mass_multiplier'];lam=actual['dual_nonnegative_cone_multipliers']
        resid=gradient-(m.constraint.T@lam+m.mass*nu)
        self.assertAlmostEqual(actual['linear_objective_lower_bound'],nu-2*np.linalg.norm(resid),places=12)
        for fraction in np.linspace(0,1,11):
            w=np.array([[fraction/2,fraction/2],[(1-fraction)/2,(1-fraction)/2]])
            point=m.from_joint_weights(w)
            self.assertGreaterEqual(float(gradient@point)+1e-12,actual['linear_objective_lower_bound'])

    def test_duplicate_within_type_preserves_readout_but_across_type_does_not(self):
        counts,r=example();within=np.repeat(r[:,:,:1],3,axis=2);m=AffineReferenceCone(counts,within)
        self.assertTrue(m.identification['type_identified']);self.assertEqual(m.dimension,2)
        fit=fit_affine_cone(m);self.assertTrue(fit['converged']);self.assertFalse(any(fit['reference_coordinates_unique_by_type']))
        across=np.repeat(r[:,:1,:],2,axis=1);bad=AffineReferenceCone(counts,across)
        self.assertFalse(bad.identification['type_identified'])
        result=fit_affine_cone(bad);self.assertTrue(result['likelihood_certified']);self.assertFalse(result['converged']);self.assertEqual(result['status'],'type_readout_unidentified')

    def test_parameter_repair_is_explicit_and_typewise_not_only_total(self):
        counts,r=example();m=AffineReferenceCone(counts,r)
        bad=np.concatenate([q.T@(r[:,k,:]@w) for k,(q,w) in enumerate(zip(m.bases,[np.array([-1.9,2.4]),np.array([.25,.25])]))])
        a=m.evaluate(bad);self.assertLess(a['minimum_type_gene_contribution'],0)
        with self.assertRaisesRegex(ValueError,'typewise'):m.repair(bad)
        repaired,info=m.repair(m.anchor);np.testing.assert_allclose(repaired,m.anchor,atol=1e-15);self.assertFalse(info['probabilities_clipped'])
        with self.assertRaises(ValueError):m.repair(2*m.anchor)

    def test_optimizer_success_never_overrides_failed_oracle(self):
        counts,r=example();m=AffineReferenceCone(counts,r)
        with patch('emfm.models.affine_reference_cone.fit.linear_certificate',return_value={'converged':False,'status':'linear_oracle_failed'}):
            fit=fit_affine_cone(m,max_fw_steps=0)
        self.assertFalse(fit['converged']);self.assertEqual(len(fit['optimizer_trials']),1);self.assertEqual(len(fit['linear_oracle_steps']),1)
        with self.assertRaises(ValueError):fit_affine_cone(m,score_tolerance=-1)

    def test_invalid_inputs_and_zero_probability_are_not_clipped(self):
        counts,r=example()
        for y,ref in [(counts+.1,r),(counts,r*2),(counts,np.zeros_like(r))]:
            with self.assertRaises(ValueError):AffineReferenceCone(y,ref)
        m=AffineReferenceCone(counts,r)
        with self.assertRaises(FloatingPointError):m.evaluate(np.zeros(m.dimension))

    def test_geometry_reuse_and_explicit_fractional_working_likelihood(self):
        counts,r=example();m=AffineReferenceCone(counts,r)
        with self.assertRaises(ValueError):m.with_counts(counts+.1)
        new=m.with_counts(counts+.1,allow_fractional_counts=True)
        self.assertIs(new.design,m.design);self.assertFalse(new.integer_counts_input);self.assertTrue(m.integer_counts_input)
        np.testing.assert_array_equal(m.counts,counts);np.testing.assert_allclose(new.frequency,(counts+.1)/(counts+.1).sum())

    def test_feasible_FW_polishes_unsuccessful_optimizer_without_flag_override(self):
        counts,r=example();m=AffineReferenceCone(counts,r)
        result=SimpleNamespace(x=m.anchor,success=False,message='injected proposal failure',nit=0,nfev=1)
        with patch('emfm.models.affine_reference_cone.fit.minimize',return_value=result):fit=fit_affine_cone(m)
        self.assertTrue(fit['converged'],fit['status']);self.assertFalse(fit['optimizer_trials'][0]['optimizer_success'])
        self.assertGreater(len(fit['linear_oracle_steps']),1);np.testing.assert_allclose(fit['weights'],[.5,.5],atol=3e-5)
        self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-12))

    def test_nonfinite_optimizers_or_duals_cannot_be_serialized_as_certificates(self):
        import json
        counts,r=example();m=AffineReferenceCone(counts,r)
        result=SimpleNamespace(x=np.full(m.dimension,np.nan),success=False,message='nonfinite proposal',nit=0,nfev=1)
        with patch('emfm.models.affine_reference_cone.fit.minimize',return_value=result):fit=fit_affine_cone(m)
        self.assertTrue(fit['converged']);self.assertFalse(fit['optimizer_trials'][0]['raw_final_coordinates_finite'])
        json.dumps(fit,default=lambda value:value.tolist(),allow_nan=False)
        bad=SimpleNamespace(success=True,x=m.anchor,ineqlin=SimpleNamespace(marginals=np.full(m.genes*m.types,np.nan)),eqlin=SimpleNamespace(marginals=[0.]))
        with patch('emfm.models.affine_reference_cone.fit.linprog',return_value=bad):certificate=linear_certificate(m,m.anchor)
        self.assertFalse(certificate['converged']);self.assertEqual(certificate['status'],'nonfinite_linear_oracle')


if __name__=='__main__':unittest.main()
