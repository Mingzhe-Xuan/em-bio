import copy
from pathlib import Path
import tempfile
import unittest
import numpy as np
import torch

from emfm.models.synthetic_readout import fit_synthetic_heads,predict_synthetic_head


class SyntheticReadoutTests(unittest.TestCase):
    def fixture(self):
        rng=np.random.default_rng(2);q=rng.dirichlet(np.ones(3),size=96)
        x=np.c_[q,q[:,0]-q[:,1],np.ones(len(q))]
        spec={'hidden_widths':[16],'learning_rates':[.02],'steps':[10,100],
            'seed':0,'batch_size':32,'weight_decay':.0001,'gradient_clip':1.}
        return x,q,spec

    def test_learns_simplex_signal_and_exact_numeric_checkpoint_replay(self):
        x,q,spec=self.fixture();torch.set_num_threads(1);models=fit_synthetic_heads(x,q,spec)
        self.assertEqual(len(models),2);self.assertLess(models[-1]['training_read_fraction_mse'],models[0]['training_read_fraction_mse']/3)
        self.assertEqual(models[-1]['feature_scale'][-1],1)
        predicted=predict_synthetic_head(x,models[-1]);np.testing.assert_allclose(predicted.sum(axis=1),1,atol=1e-12,rtol=0)
        self.assertTrue(np.all(predicted>=0));self.assertLess(np.mean((predicted-q)**2),.003)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'head.npz';np.savez_compressed(path,**models[-1])
            with np.load(path,allow_pickle=False) as values:loaded={k:values[k] for k in values.files}
        np.testing.assert_array_equal(predict_synthetic_head(x,loaded),predicted)
        again=fit_synthetic_heads(x,q,spec)
        for key in models[-1]:np.testing.assert_array_equal(models[-1][key],again[-1][key])

    def test_invalid_labels_features_and_checkpoint_shape_refused(self):
        x,q,spec=self.fixture()
        for fault in ('nan','labels','steps','seed'):
            a=x.copy();b=q.copy();plan=copy.deepcopy(spec)
            if fault=='nan':a[0,0]=np.nan
            elif fault=='labels':b[0]=[-1,1,1]
            elif fault=='steps':plan['steps']=[100,10]
            else:plan['seed']=True
            with self.assertRaises(ValueError):fit_synthetic_heads(a,b,plan)
        model=fit_synthetic_heads(x,q,{**spec,'steps':[1]})[0];model['0.weight']=model['0.weight'][:1]
        with self.assertRaises(ValueError):predict_synthetic_head(x,model)


if __name__=='__main__':unittest.main()
