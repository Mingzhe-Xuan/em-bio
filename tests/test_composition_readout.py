import unittest
import numpy as np
from emfm.models.composition_readout import fit_composition_readout
from emfm.models.deconvolution_baselines import predict_ridge,predict_rbf


class CompositionReadoutTests(unittest.TestCase):
    def test_nested_selection_and_refit_never_use_query_labels(self):
        rng=np.random.default_rng(32);labels=np.vstack([np.eye(6),rng.dirichlet(np.ones(6),size=9)])
        x=labels@rng.normal(size=(6,10))+rng.normal(size=(15,10))*.01
        groups=np.asarray(['pure']*6+['M1']*3+['M2']*3+['M3']*3)
        fold={'reference':np.arange(6),'training_mixture':np.arange(6,12),'evaluation':np.arange(12,15)}
        plan={'ridge_alphas':[.01,1],'rbf_bandwidths':[1.]}
        a,model,selection=fit_composition_readout(x,labels,fold,groups,plan)
        changed=labels.copy();changed[12:]=changed[12:,::-1]
        b,other,reselected=fit_composition_readout(x,changed,fold,groups,plan)
        np.testing.assert_array_equal(a,b);self.assertEqual(selection,reselected)
        self.assertEqual(selection['final_rows'],list(range(12)))
        self.assertTrue(all(r['validation_compositions']==2 for r in selection['choices']))
        predict=predict_ridge if selection['selected']['kernel']=='linear' else predict_rbf
        np.testing.assert_allclose(a,predict(x[12:],model))
