import copy
import unittest
import numpy as np
try:
    import torch
except ImportError:torch=None


@unittest.skipIf(torch is None,'Optional Torch runtime')
class ProportionAdaptationTests(unittest.TestCase):
    def test_raw_score_loss_restores_gradient_at_an_incorrect_saturated_prediction(self):
        from emfm.models.proportion_adaptation import project_simplex_torch
        scores=torch.tensor([[10.,-10.,-10.]],requires_grad=True);truth=torch.tensor([[0.,1.,0.]])
        projected=torch.mean((project_simplex_torch(scores)-truth)**2);projected.backward()
        torch.testing.assert_close(scores.grad,torch.zeros_like(scores.grad),atol=0,rtol=0)
        scores.grad=None;raw=torch.mean((scores-truth)**2);raw.backward()
        self.assertGreater(torch.linalg.vector_norm(scores.grad).item(),0)

    def test_projection_matches_numpy_and_keeps_finite_piecewise_gradients(self):
        from emfm.models.proportion_adaptation import project_simplex_torch
        from emfm.models.deconvolution_baselines import project_simplex
        x=torch.tensor([[.2,.3,.7],[2.,-.5,-2.],[1/3,1/3,1/3]],requires_grad=True)
        y=project_simplex_torch(x);np.testing.assert_allclose(y.detach().numpy(),project_simplex(x.detach().numpy()),atol=1e-7)
        y.square().sum().backward();self.assertTrue(torch.isfinite(x.grad).all())

    def test_training_and_validation_do_not_use_changed_outer_labels(self):
        self._query_invariance(False)

    def test_unprojected_training_preserves_query_isolation_and_reports_training_diagnostics(self):
        self._query_invariance(True)

    def _query_invariance(self,raw):
        from emfm.models.proportion_adaptation import project_simplex_torch,train_fraction_readout,predict_fraction_readout
        from torch import nn
        class Fixture(nn.Module):
            def __init__(self):super().__init__();self.encoder=nn.Linear(3,3);self.head=nn.Linear(3,3)
            def raw_scores(self,ids,weights,masks):return self.head(self.encoder(weights))
            def forward(self,ids,weights,masks):return project_simplex_torch(self.raw_scores(ids,weights,masks))
        torch.manual_seed(42);initial=Fixture();a=copy.deepcopy(initial);b=copy.deepcopy(initial)
        rng=np.random.default_rng(42);labels=rng.dirichlet(np.ones(3),size=12);changed=labels.copy();changed[10:]=changed[10:,::-1]
        tokens={'token_ids':torch.zeros((12,3),dtype=torch.long),'weights':torch.tensor(rng.normal(size=(12,3)),dtype=torch.float32),'masks':torch.zeros((12,3),dtype=torch.bool)}
        groups=np.asarray(['p','q','r']*4);train=np.arange(6);validation=np.arange(6,10)
        plan={'batch_size':4,'steps':[5,10],'head_learning_rate':.01,'weight_decay':.0001,'gradient_clip':1.}
        if raw:plan['training_objective']='unprojected-mse'
        first=train_fraction_readout(a,tokens,labels,groups,train,plan,.001,10,0,validation)
        second=train_fraction_readout(b,tokens,changed,groups,train,plan,.001,10,0,validation)
        self.assertEqual(first,second)
        if raw:self.assertTrue(all(np.isfinite(r['training_macro_raw_mse']) for r in first))
        for x,y in zip(a.parameters(),b.parameters()):torch.testing.assert_close(x,y,atol=0,rtol=0)
        np.testing.assert_array_equal(predict_fraction_readout(a,tokens,[10,11],4),predict_fraction_readout(b,tokens,[10,11],4))
        with self.assertRaises(ValueError):train_fraction_readout(a,tokens,labels,groups,train,plan,.001,10,0,[5,6])
