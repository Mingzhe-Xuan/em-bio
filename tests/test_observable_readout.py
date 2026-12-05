import copy
import unittest

import numpy as np

from emfm.models.deconvolution_baselines import fit_ridge_path,fit_rbf_path,predict_ridge,predict_rbf
from emfm.models.observable_readout import fit_observable_views,predict_observables
from emfm.models.compact_readout import pack_readout,restore_readout


def fixture():
    t=np.linspace(-1,1,12);x=np.column_stack([t,np.ones(12),t*1e-12])
    y=np.column_stack([.7+.1*t,.6-.1*t])
    final=np.arange(9);query=np.arange(9,12)
    splits=[(np.asarray([j for j in final if j%3!=i]),final[i::3]) for i in range(3)]
    return x,y,splits,final,query


class ObservableReadoutTests(unittest.TestCase):
    def test_overlapping_targets_recover_without_simplex_and_old_projection_unchanged(self):
        x,y,_,final,query=fixture()
        for kernel in ('linear','rbf'):
            model=fit_ridge_path(x[final],y[final],[1e-9],scale_floor=1e-8)[0] if kernel=='linear' else fit_rbf_path(x[final],y[final],[1e-9],[1],scale_floor=1e-8)[0]
            predicted=predict_observables(x[final],model)
            np.testing.assert_allclose(predicted,y[final],atol=2e-5)
            self.assertTrue(np.all(predicted.sum(axis=1)>1.2))
            self.assertTrue(np.all(model['feature_scale']>=1e-8))
            old=predict_ridge(x[query],model) if kernel=='linear' else predict_rbf(x[query],model)
            np.testing.assert_allclose(old.sum(axis=1),1,atol=1e-12)

    def test_query_labels_not_read_fixed_views_retained_and_checkpoint_replays(self):
        x,y,splits,final,query=fixture();views={'linear-signal':x,'constant':np.ones((12,2))}
        y[query]=np.nan
        first=fit_observable_views(views,y,splits,final,query,[1e-6,.1],[.25,1])
        y[query]=[.01,.99];second=fit_observable_views(views,y,splits,final,query,[1e-6,.1],[.25,1])
        self.assertEqual(first[2],second[2]);self.assertEqual(set(first[0]),set(views)|{'inner-selected'})
        self.assertEqual(first[2]['inner-selected']['selected_feature_space'],'linear-signal')
        for name,model in first[1].items():
            np.testing.assert_array_equal(first[0][name],second[0][name])
            saved=pack_readout(model,views[name],final);restored=restore_readout(saved,views[name],final)
            np.testing.assert_allclose(predict_observables(views[name][query],restored),first[0][name],rtol=0,atol=1e-14)

    def test_clipping_independently_preserves_overlap(self):
        model={'feature_mean':np.zeros(1),'feature_scale':np.ones(1),'coefficients':np.array([[2.,-2.]]),'target_mean':np.array([.8,.8])}
        predicted=predict_observables(np.array([[-1.],[0.],[1.]]),model)
        np.testing.assert_array_equal(predicted,[[0,1],[.8,.8],[1,0]])

    def test_outer_leakage_duplicate_or_incomplete_validation_roles_refuse(self):
        x,y,splits,final,query=fixture()
        for fault in ('outer','duplicate','coverage','float'):
            changed=copy.deepcopy(splits)
            if fault=='outer':changed[0]=(np.r_[changed[0][0],query[0]],changed[0][1])
            if fault=='duplicate':changed[0]=(np.r_[changed[0][0],changed[0][0][0]],changed[0][1])
            if fault=='coverage':changed=changed[:2]
            if fault=='float':changed[0]=(changed[0][0].astype(float),changed[0][1])
            with self.subTest(fault=fault),self.assertRaises(ValueError):
                fit_observable_views({'x':x},y,changed,final,query,[.1],[1])
        y[final[0],0]=1.1
        with self.assertRaises(ValueError):fit_observable_views({'x':x},y,splits,final,query,[.1],[1])


if __name__=='__main__':unittest.main()
