import copy
import json
import unittest
import numpy as np
from scipy import sparse

from emfm.models.measurement_order.power import PowerObservation, PowerFit
from emfm.models.measurement_order.query import query_loss_gradient, fit_query
from emfm.evaluation.measurement_order.query import fit_fold
from emfm.models.count_mixture import fit_count_mixture, rna_fractions_from_read_weights


class QueryMeasurementTest(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(910)
        r=rng.lognormal(0,1.3,(19,3));r/=r.sum(axis=0)
        self.model=PowerObservation(r)
        self.cal=PowerFit(np.array([.2,-.3,0.]),.8,True,[],0.)

    def test_theta_gradient_on_simplex_and_at_zero_face(self):
        y=np.arange(1.,20.)
        for theta in [np.array([.2,.3,.5]),np.array([0.,.4,.6])]:
            value,gradient=query_loss_gradient(self.model,theta,y,self.cal.eta,self.cal.beta)
            for j in [0,1]:
                direction=np.eye(3)[j]-np.eye(3)[2];step=1e-6
                first=query_loss_gradient(self.model,theta+step*direction,y,self.cal.eta,self.cal.beta)[0]
                second=query_loss_gradient(self.model,theta+2*step*direction,y,self.cal.eta,self.cal.beta)[0]
                actual=(-3*value+4*first-second)/(2*step)
                self.assertAlmostEqual(actual,float(gradient@direction),places=5)

    def test_noiseless_composition_recovery_interior_and_boundary(self):
        for theta in [np.array([.2,.3,.5]),np.array([0.,.4,.6]),np.array([1.,0.,0.])]:
            y=1e5*np.exp(self.model.components(theta,self.cal.eta,self.cal.beta)[0])
            fit=fit_query(self.model,y,self.cal)
            self.assertTrue(fit['qualified'],fit)
            np.testing.assert_allclose(fit['theta'],theta,atol=2e-6)
            self.assertEqual(len(fit['trials']),4)

    def test_homogeneous_extension_accepts_optimizer_probes_without_relaxing_physics(self):
        theta=np.array([.2,.3,.5]);y=np.arange(1.,20.)
        value,gradient=query_loss_gradient(self.model,theta,y,self.cal.eta,self.cal.beta)
        extended,scaled=query_loss_gradient(self.model,theta*1.03,y,self.cal.eta,self.cal.beta)
        self.assertAlmostEqual(extended,value,places=13)
        np.testing.assert_allclose(scaled,gradient/1.03,atol=1e-13)
        self.assertAlmostEqual(float(gradient@theta),0.,places=13)
        with self.assertRaises(ValueError):
            self.model.components(theta*1.03,self.cal.eta,self.cal.beta)
        step=1e-6
        for k in range(3):
            shift=np.eye(3)[k]*step
            plus=query_loss_gradient(self.model,theta*1.03+shift,y,self.cal.eta,self.cal.beta)[0]
            minus=query_loss_gradient(self.model,theta*1.03-shift,y,self.cal.eta,self.cal.beta)[0]
            self.assertAlmostEqual((plus-minus)/(2*step),scaled[k],places=7)

    def test_linear_readout_matches_count_em_with_supplied_yields(self):
        cal=PowerFit(self.cal.eta,1.,True,[],0.);y=np.arange(1.,20.)
        direct=fit_query(self.model,y,cal)
        original=fit_count_mixture(y,self.model.reference,solver='squarem',max_iter=2000,tol=1e-10)
        self.assertTrue(original['converged']);self.assertTrue(direct['qualified'])
        converted=rna_fractions_from_read_weights(original['weights'],np.exp(cal.eta))
        np.testing.assert_allclose(direct['theta'],converted,atol=2e-6)

    def test_failed_calibration_skips_and_failed_queries_keep_all_trials(self):
        failed=PowerFit(np.zeros(3),1.,False,[],0.)
        self.assertEqual(fit_query(self.model,np.ones(19),failed)['reason'],'calibration_ineligible')
        result=fit_query(self.model,np.arange(1.,20.),self.cal,max_iter=0)
        self.assertFalse(result['qualified']);self.assertEqual(len(result['trials']),4)

    def test_evaluation_truth_does_not_enter_native_predictions(self):
        reference=self.model.reference
        profiles=np.vstack([reference[:,k]*5000 for k in range(3)])
        mixture=np.ones(3)/3;cal=reference@mixture*6000
        query=reference@np.array([.7,.15,.15])*7000
        counts=np.vstack([profiles,cal,cal*1.2,query])
        task={'counts':sparse.csr_matrix(counts),'reference':np.arange(3),'calibration':np.array([3,4]),
              'evaluation':np.array([5]),'labels':np.vstack([np.eye(3),mixture,mixture,[.7,.15,.15]]),
              'pure':np.array([0,1,2,-1,-1,-1]),'groups':np.array(['p0','p1','p2','1','2','6']),
              'ids':np.array([str(i) for i in range(6)]),'source':'tiny','fold':'tiny'}
        meta={'pseudocount':.5,'floor':1e-8,'count_settings':{'max_iter':2000,'tolerance':1e-10}}
        plan={'calibration_optimizer':{'max_iter':2000,'tolerance':1e-7},
              'query_optimizer':{'max_iter':1000,'tolerance':1e-12,'kkt_tolerance':1e-7}}
        a=fit_fold(task,'cellbench',meta,plan,{})
        changed=copy.deepcopy(task);changed['labels'][5]=[0,0,1]
        b=fit_fold(changed,'cellbench',meta,plan,{})
        for name in a['methods']:
            self.assertEqual(a['methods'][name]['prediction'],b['methods'][name]['prediction'])
            self.assertEqual(a['methods'][name]['qualified'],b['methods'][name]['qualified'])
        json.dumps(a,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x,allow_nan=False)


if __name__=='__main__':unittest.main()
