import unittest
import numpy as np
from scipy.optimize import minimize
from emfm.models.rna_age_conditional import fit_age_mixture,information,likelihood,validate_inputs
from emfm.models.rna_age_conditional.fit import conditional_Q


def example(capture):
    phi=np.array([[.6,.1],[.1,.5],[.2,.1],[.1,.3]])
    q=np.array([[.1,.7],[.6,.2],[.3,.8],[.8,.4]])
    truth=np.array([.3,.7]);scale=1_000_000*np.asarray(capture)
    new=np.rint(scale*((phi*q)@truth));old=np.rint(scale*((phi*(1-q))@truth))
    return new,new+old,phi,q,truth


class ConditionalAgeTests(unittest.TestCase):
    def test_profile_Poisson_nuisance_equals_conditional_likelihood(self):
        n,t,p,q,_=example([8,.2,.5,3]);differences=[]
        for theta in [np.array([.2,.8]),np.array([.7,.3])]:
            plus=(p*q)@theta;minus=(p*(1-q))@theta;a=t/(plus+minus)
            profile=float(n@np.log(a*plus)+(t-n)@np.log(a*minus)-(a*(plus+minus)).sum())
            differences.append(profile-likelihood(theta,n,t,p,q,conditional=True)[0])
        self.assertAlmostEqual(differences[0],differences[1],places=6)

    def test_conditional_Q_derivatives_concavity_and_EM_monotonicity(self):
        n,t,p,q,_=example([8,.2,.5,3]);beta=np.array([.4]);assigned=np.array([.4,.6])*t.sum();eps=1e-5
        value,gradient,hessian=conditional_Q(beta,assigned,t,p)
        numeric=(conditional_Q(beta+eps,assigned,t,p)[0]-conditional_Q(beta-eps,assigned,t,p)[0])/(2*eps)
        numeric_h=(conditional_Q(beta+eps,assigned,t,p)[1]-conditional_Q(beta-eps,assigned,t,p)[1])/(2*eps)
        np.testing.assert_allclose(gradient,[numeric],atol=1e-9);np.testing.assert_allclose(hessian[:,0],numeric_h,atol=1e-9)
        self.assertLess(np.linalg.eigvalsh(hessian).max(),0.)
        fit=fit_age_mixture(n,t,p,q,conditional=True)
        self.assertTrue(fit['converged'],fit['reason']);self.assertFalse(fit['global_optimum_certified'])
        self.assertTrue(np.all(np.diff([r['log_likelihood'] for r in fit['trace']])>=-1e-6))
        for row in fit['trace']:
            if 'Q_after_per_count' in row:self.assertGreaterEqual(row['Q_after_per_count']+1e-12,row['Q_before_per_count'])

    def test_shared_gene_bias_cancels_and_pre_capture_truth_is_distinct(self):
        n,t,p,q,truth=example([8,.2,.5,3])
        conditional=fit_age_mixture(n,t,p,q);joint=fit_age_mixture(n,t,p,q,conditional=False)
        self.assertTrue(conditional['converged']);self.assertTrue(joint['converged'])
        np.testing.assert_allclose(conditional['theta'],truth,atol=1e-5)
        self.assertGreater(np.linalg.norm(np.asarray(joint['theta'])-truth),.1)
        self.assertTrue(conditional['information']['locally_identifiable'])
        for theta in [np.array([.4,.6]),truth]:
            s=p@theta;r=(p*q)@theta/s
            for bias in [np.ones(4),np.array([.01,10,3,.7])]:
                np.testing.assert_allclose((bias*((p*q)@theta))/(bias*s),r)

    def test_direct_MLE_multistart_agreement_and_observed_score_derivative(self):
        n,t,p,q,_=example([8,.2,.5,3]);theta=np.array([.4,.6]);eps=1e-6
        for conditional in [False,True]:
            score=likelihood(theta,n,t,p,q,conditional=conditional)[1]
            derivative=(likelihood(theta+np.array([eps,-eps]),n,t,p,q,conditional=conditional)[0]-likelihood(theta-np.array([eps,-eps]),n,t,p,q,conditional=conditional)[0])/(2*eps)
            self.assertAlmostEqual(derivative/t.sum(),(score[0]-score[1])/t.sum(),places=7)
            def objective(x):
                value,gradient=likelihood(x,n,t,p,q,conditional=conditional);return -value/t.sum(),-gradient/t.sum()
            direct=minimize(objective,theta,jac=True,method='SLSQP',bounds=[(1e-8,1-1e-8)]*2,
                constraints={'type':'eq','fun':lambda x:x.sum()-1,'jac':lambda x:np.ones(2)},options={'ftol':1e-13,'maxiter':500})
            self.assertTrue(direct.success,direct.message)
            for start in [[.1,.9],[.5,.5],[.9,.1]]:
                fit=fit_age_mixture(n,t,p,q,conditional=conditional,initial=start)
                self.assertTrue(fit['converged'],fit['reason']);np.testing.assert_allclose(fit['theta'],direct.x,atol=2e-6)

    def test_conditioning_loses_total_gene_information_without_bias(self):
        n,t,p,q,theta=example([1,1,1,1]);size=t.sum();plus=(p*q)@theta;minus=(p*(1-q))@theta
        du=theta[:-1][None,:]*(p[:,:-1]*q[:,:-1]-plus[:,None]);dv=theta[:-1][None,:]*(p[:,:-1]*(1-q[:,:-1])-minus[:,None])
        joint=size*(du.T@(du/plus[:,None])+dv.T@(dv/minus[:,None]))
        conditional=np.asarray(information(theta,t,p,q)['beta_fisher'])
        self.assertGreater(np.linalg.eigvalsh(joint-conditional).min(),0.)
        for mode in [True,False]:
            fit=fit_age_mixture(n,t,p,q,conditional=mode);self.assertTrue(fit['converged']);np.testing.assert_allclose(fit['theta'],theta,atol=2e-6)

    def test_equal_type_tag_probabilities_are_unidentified_and_guards_do_not_clip(self):
        n,t,p,q,_=example([1,1,1,1]);same=np.tile(np.array([.2,.4,.6,.8])[:,None],(1,2))
        info=information(np.array([.5,.5]),t,p,same);self.assertEqual(info['rank'],0);self.assertFalse(info['locally_identifiable'])
        left=likelihood(np.array([.2,.8]),n,t,p,same,conditional=True)[0];right=likelihood(np.array([.8,.2]),n,t,p,same,conditional=True)[0]
        self.assertAlmostEqual(left,right,places=7)
        for bad in [(n+.5,t,p,q),(t+1,t,p,q),(n,t,p*2,q),(n,t,p,q*0),(n,t,p,q*np.nan)]:
            with self.assertRaises(ValueError):validate_inputs(*bad)
        with self.assertRaises(ValueError):fit_age_mixture(n,t,p,q,initial=[.5,.6])


if __name__=='__main__':unittest.main()
