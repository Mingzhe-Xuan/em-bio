import unittest
import numpy as np
from scipy.special import softmax
from emfm.models.type_gain_programs import ProgramMassSource,fit_common,fit_type_gain,predict_source,gain_permutation


def fixture():
    c=np.array([[-1.8,-2.1],[-2.,-1.6],[-1.7,-1.9]])
    b=np.array([[1.,.6],[-.8,1.2],[.3,-.9]])
    t=np.array([[-1.3,-.4],[-.6,1.1],[.1,-1.],[.7,.6],[1.2,-.3]])
    logits=np.zeros((3,3,5));logits[:,:2,:]=c[:,:,None]+b[:,:,None]*t.T[None,:,:]
    p=softmax(logits,axis=1);counts=[np.rint(3000*row).astype(int) for row in p]
    model=ProgramMassSource(counts,[list('abcde')]*3,alignment_semantics='same_donor')
    assert model.background==2
    return model,c,b,t,counts


class TypeGainSourceTests(unittest.TestCase):
    def test_proper_likelihood_gradient_gauge_and_fixed_physical_depth(self):
        model,c,b,t,raw=fixture();answer=model.evaluate(c,b,t)
        np.testing.assert_allclose(answer['probability'].sum(axis=1),1,atol=1e-14)
        np.testing.assert_array_equal(model.exposures,np.stack(raw).sum(axis=1))
        self.assertEqual(model.total,float(sum(x.sum() for x in raw)))
        for index,(param,key) in enumerate(zip([c,b,t],['gradient_c','gradient_b','gradient_t'])):
            for position in np.ndindex(param.shape):
                plus=[x.copy() for x in [c,b,t]];minus=[x.copy() for x in [c,b,t]]
                plus[index][position]+=1e-5;minus[index][position]-=1e-5
                derivative=(model.evaluate(*plus)['objective']-model.evaluate(*minus)['objective'])/2e-5
                self.assertAlmostEqual(derivative,answer[key][position],places=8)
        gauged=model.gauge(c,b,t)
        np.testing.assert_allclose(model.evaluate(*gauged)['probability'],answer['probability'],atol=1e-14)
        np.testing.assert_allclose(gauged[2].mean(axis=0),0,atol=1e-14)
        np.testing.assert_allclose(np.mean(gauged[1]**2,axis=0),1,atol=1e-14)
        for block in range(3):
            direction=np.ones_like([c,b,t][block])*.3
            plus=[x.copy() for x in [c,b,t]];minus=[x.copy() for x in [c,b,t]]
            plus[block]+=direction;minus[block]-=direction
            self.assertLessEqual(answer['objective'],(model.evaluate(*plus)['objective']+model.evaluate(*minus)['objective'])/2+1e-13)

    def test_opposing_gains_recovered_under_same_count_likelihood(self):
        model,_,_,_,raw=fixture()
        common=fit_common(model);fit=fit_type_gain(model,seed=17,max_outer_iterations=100)
        self.assertTrue(common['converged']);self.assertTrue(fit['converged'])
        self.assertTrue(fit['locally_identified_source_gains'])
        self.assertLess(fit['objective'],common['objective']-.005)
        self.assertLess(fit['gains'][0,0]*fit['gains'][1,0],0)
        for trial in fit['trials']:self.assertTrue(np.all(np.diff(trial['objective_history'])<=1e-11))
        before=fit['gains'].copy();score=predict_source(model,fit,raw,[list('abcde')]*3)
        np.testing.assert_array_equal(before,fit['gains']);self.assertFalse(score['validation_used_for_learning'])

    def test_missing_sources_are_masked_without_fabricated_replicates(self):
        _,_,_,_,raw=fixture();indices=[np.array([0,1,2,3,4]),np.array([0,1,2,3]),np.array([0,1,3,4])]
        model=ProgramMassSource([x[:,i] for x,i in zip(raw,indices)],[[list('abcde')[j] for j in i] for i in indices],alignment_semantics='same_donor')
        self.assertTrue(model.availability['eligible']);self.assertEqual(int(model.mask.sum()),13)
        self.assertTrue(np.all(model.adjusted.transpose(0,2,1)[~model.mask]==0))
        self.assertFalse(model.availability['missing_entries_are_observations'])
        untrusted=ProgramMassSource(raw,[list('abcde')]*3,alignment_semantics='unverified_technical_repeat')
        self.assertFalse(fit_type_gain(untrusted)['converged'])
        two=ProgramMassSource([x[:,:2] for x in raw],[list('ab')]*3,alignment_semantics='same_donor')
        self.assertFalse(two.availability['eligible'])
        with self.assertRaises(ValueError):ProgramMassSource(raw,[list('aaaaa')]*3,alignment_semantics='same_donor')

    def test_scale_equivalent_type_permutation_is_not_negative_evidence(self):
        _,audit=gain_permutation(np.array([[1.,2.],[-1.,-2.]]),seed=2)
        self.assertFalse(audit['not_scale_sign_equivalent_for_at_least_one_program'])
        _,audit=gain_permutation(np.array([[1.,2.],[.4,-.1],[-2.,.3]]),seed=2)
        self.assertTrue(audit['not_scale_sign_equivalent_for_at_least_one_program'])

    def test_explicit_fractional_zero_and_degenerate_contracts(self):
        _,_,_,_,raw=fixture();fractional=[x+.1 for x in raw]
        with self.assertRaises(ValueError):ProgramMassSource(fractional,[list('abcde')]*3,alignment_semantics='same_donor')
        model=ProgramMassSource(fractional,[list('abcde')]*3,alignment_semantics='same_donor',allow_fractional_counts=True)
        self.assertFalse(model.integer_input)
        one=ProgramMassSource([np.array([[1,2,3]])]*2,[list('abc')]*2,alignment_semantics='same_donor')
        result=fit_common(one);self.assertTrue(result['converged']);np.testing.assert_array_equal(result['probability'],1.)
        self.assertFalse(fit_type_gain(one)['converged'])
        with self.assertRaises(ValueError):fit_type_gain(model,max_outer_iterations=0)
        with self.assertRaises(ValueError):ProgramMassSource([np.zeros((3,2))],[list('ab')],alignment_semantics='same_donor')


if __name__=='__main__':unittest.main()
