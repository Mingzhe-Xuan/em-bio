import unittest
import numpy as np
from emfm.models.coherent_reference_cone import CoherentReferenceCone,fit_coherent_reference
from emfm.models.context_deconvolution import ContextMixture,relative_alignment
from emfm.models.affine_reference_cone import AffineReferenceCone,fit_affine_cone
from emfm.models.affine_reference_cone.certificate import sharp_coordinate_bound as model_bound
from emfm.evaluation.affine_reference_cone.recertification import sharp_coordinate_bound as original_bound


def tiny():
    r=np.array([[.4,.5,.1,.1],[.4,.3,.1,.1],[.1,.1,.3,.4],[.1,.1,.5,.4]]).reshape(4,2,2)
    theta=np.array([.4,.6]);rho=np.array([-1.,2.]);profiles=np.einsum('gkd,d->gk',r,rho)
    return np.rint(4e6*(profiles@theta)),r,theta,rho


def starts(model):
    return [(np.array([.5,.5]),model.context.anchor.copy()),(np.array([.3,.7]),model.from_reference_coordinates(np.array([.3,.7]))),
        (np.array([.7,.3]),model.from_reference_coordinates(np.array([.8,.2])))]


class CoherentReferenceTests(unittest.TestCase):
    def test_positive_sharing_is_existing_context_family_not_new(self):
        y,r,_,_=tiny();model=CoherentReferenceCone(y,r.mean(axis=2),r,mode='simplex');old=ContextMixture(y,r,[0,0])
        theta=np.array([.3,.7]);rho=np.array([.2,.8]);new=model.evaluate(theta,rho);prior=old.evaluate(theta,rho[None,:])
        self.assertAlmostEqual(new['objective'],prior['objective'],places=13)
        np.testing.assert_allclose(new['gradient_theta'],prior['gradient_theta'],atol=1e-13)
        np.testing.assert_allclose(new['gradient_context'],prior['gradient_context'][0],atol=1e-13)
        np.testing.assert_allclose(new['allocation'].sum(axis=0),old.allocation(theta,rho[None,:]).sum(axis=1),atol=1e-13)

    def test_shared_affine_physical_profile_and_gradient(self):
        y,r,theta,rho=tiny();model=CoherentReferenceCone(y,r.mean(axis=2),r);x=model.from_reference_coordinates(rho);answer=model.evaluate(theta,x)
        np.testing.assert_allclose(answer['profiles'],np.einsum('gkd,d->gk',r,rho),atol=1e-14)
        self.assertGreater(answer['type_profile_minimum'],0);np.testing.assert_allclose(answer['allocation'].sum(axis=1),y/y.sum(),atol=1e-14)
        direction=np.array([1.,-1.]);eps=1e-7
        value=(model.evaluate(theta+eps*direction,x)['objective']-model.evaluate(theta-eps*direction,x)['objective'])/(2*eps)
        self.assertAlmostEqual(value,float(answer['gradient_theta']@direction),places=7)
        # A tangent direction preserves context normalization.
        m=model.context.mass;d=np.array([m[1],-m[0]]);d/=np.linalg.norm(d)
        value=(model.evaluate(theta,x+eps*d)['objective']-model.evaluate(theta,x-eps*d)['objective'])/(2*eps)
        self.assertAlmostEqual(value,float(answer['gradient_context']@d),places=7)

    def test_virtual_basis_scale_is_not_an_extra_statistical_assumption(self):
        y,r,theta,rho=tiny();profiles=[]
        for scale in [.1,.2,.4]:
            model=CoherentReferenceCone(y,r.mean(axis=2),r,virtual_scale=scale);x=model.from_reference_coordinates(rho);profiles.append(model.evaluate(theta,x)['profiles'])
        for value in profiles:np.testing.assert_allclose(value,profiles[0],atol=1e-14)
        positive=CoherentReferenceCone(y,r.mean(axis=2),r,mode='simplex')
        with self.assertRaises(ValueError):positive.from_reference_coordinates(rho)

    def test_direct_recovers_common_extrapolation_and_mismatch_is_falsifiable(self):
        y,r,theta,_=tiny();model=CoherentReferenceCone(y,r.mean(axis=2),r);fit=fit_coherent_reference(model,starts(model))
        self.assertTrue(fit['converged'],fit['status']);np.testing.assert_allclose(fit['weights'],theta,atol=3e-5)
        self.assertFalse(fit['global_optimum_claim']);self.assertFalse(fit['target_truth_used_for_selection'])
        wrong=CoherentReferenceCone(y,r.mean(axis=2),relative_alignment(r,1));mismatch=fit_coherent_reference(wrong,starts(wrong))
        self.assertTrue(mismatch['converged'],mismatch['status']);self.assertGreater(mismatch['negative_log_score_per_read'],fit['negative_log_score_per_read']+1e-5)

    def test_type_only_EM_is_monotone_and_matches_same_family_direct(self):
        y,r,theta,_=tiny();model=CoherentReferenceCone(y,r.mean(axis=2),r)
        direct=fit_coherent_reference(model,starts(model));em=fit_coherent_reference(model,starts(model),solver='em',max_em_iterations=300)
        self.assertTrue(em['converged'],em['status']);self.assertAlmostEqual(em['negative_log_score_per_read'],direct['negative_log_score_per_read'],places=9)
        np.testing.assert_allclose(em['weights'],theta,atol=5e-5)
        for attempt in em['attempts']:
            fit=attempt['fit'];self.assertTrue(np.all(np.diff(fit['objective_history_per_read'])<=1e-10))
            for step in fit['EM_steps']:
                if 'conditional_Q_loss_after' in step:self.assertLessEqual(step['conditional_Q_loss_after'],step['conditional_Q_loss_before']+1e-11)

    def test_all_source_anchor_preserved_with_only_a_subset_of_complete_groups(self):
        y,r,theta,_=tiny();baseline=np.array([[.3,.2],[.3,.2],[.2,.3],[.2,.3]])
        model=CoherentReferenceCone(y,baseline,r);np.testing.assert_allclose(model.profiles(model.context.anchor),baseline,atol=1e-14)
        fixed=CoherentReferenceCone(y,baseline,r[:,:,:1]);np.testing.assert_allclose(fixed.profiles(fixed.context.anchor),baseline,atol=1e-14)
        self.assertEqual(fixed.context.dimension,1)

    def test_new_convex_solver_options_preserve_defaults_and_old_sharp_helper(self):
        y,r,_,_=tiny();prepared=AffineReferenceCone(y,r);legacy=fit_affine_cone(prepared)
        warm=fit_affine_cone(prepared,initial_span_coordinates=legacy['span_coordinates'],certificate_norm_bound='sharp')
        self.assertTrue(warm['converged']);self.assertEqual(legacy['final_linear_certificate']['coefficient_norm_bound'],2.)
        self.assertLess(warm['final_linear_certificate']['coefficient_norm_bound'],1.00001)
        np.testing.assert_allclose(warm['weights'],legacy['weights'],atol=1e-5)
        self.assertEqual(model_bound(prepared.bases),original_bound(prepared.bases))
        with self.assertRaises(ValueError):fit_affine_cone(prepared,initial_joint_weights=np.full((2,2),.25),initial_span_coordinates=prepared.anchor)


if __name__=='__main__':unittest.main()
