import copy
import unittest
import numpy as np
from scipy import sparse

from emfm.data.pseudomixture import select_pure_references,pseudomixture_batches


class PseudomixtureTests(unittest.TestCase):
    def fixture(self):
        x=np.repeat(np.eye(3)*20000,2,axis=0);labels=np.repeat(np.arange(3),2);ids=np.array(['r'+str(i) for i in range(6)])
        spec={'samples':80,'pure_per_component':2,'dirichlet_alphas':[.2,1,5],'seed':4,'minimum_references_per_component':2}
        return x,labels,ids,spec

    def collect(self,x,c,ids,spec,batch):
        result=list(pseudomixture_batches(x,c,ids,spec,component_count=3,batch_size=batch))
        return {name:np.concatenate([r[name].toarray() if name=='counts' else r[name] for r in result],axis=0)
                for name in ('counts','read_fractions','source_reference_ids','source_reference_rows','library_totals','dirichlet_alpha')}

    def test_batched_replay_read_targets_library_totals_and_marker_recovery(self):
        x,c,ids,spec=self.fixture();a=self.collect(x,c,ids,spec,7);b=self.collect(x,c,ids,spec,16)
        for name in a:np.testing.assert_array_equal(a[name],b[name])
        np.testing.assert_array_equal(a['counts'].sum(axis=1),a['library_totals'])
        self.assertTrue(np.issubdtype(a['counts'].dtype,np.integer));self.assertTrue(np.all(a['counts']>=0))
        np.testing.assert_allclose(a['read_fractions'].sum(axis=1),1)
        np.testing.assert_array_equal(a['read_fractions'][:6],np.tile(np.eye(3),(2,1)))
        np.testing.assert_array_equal(c[a['source_reference_rows']],np.tile(np.arange(3),(80,1)))
        self.assertGreater(len(np.unique(a['read_fractions'][6:],axis=0)),60)
        np.testing.assert_allclose(a['counts']/a['library_totals'][:,None],a['read_fractions'],atol=.02,rtol=0)

    def test_forbidden_rows_and_held_expression_do_not_enter_references(self):
        x,c,ids,spec=self.fixture();values=np.r_[x,np.ones((3,3))];components=np.r_[c,[-1,-1,-1]];all_ids=np.r_[ids,['query','validation','calibration']]
        a=select_pure_references(values,components,all_ids,np.arange(6),np.arange(6,9))
        values[6:]=1e12;b=select_pure_references(values,components,all_ids,np.arange(6),np.arange(6,9))
        np.testing.assert_array_equal(a[0].toarray(),b[0].toarray())
        for rows,forbidden in [(np.array([0,1,6]),np.array([6])),(np.array([0,0]),np.array([6])),(np.array([6]),np.array([8]))]:
            with self.assertRaises(ValueError):select_pure_references(values,components,all_ids,rows,forbidden)

    def test_invalid_sources_and_specification_refused(self):
        for fault in ('duplicate','missing','negative','nan','zero','seed','alpha','batch'):
            x,c,ids,spec=self.fixture();batch=8
            if fault=='duplicate':ids[1]=ids[0]
            elif fault=='missing':c[-2:]=1
            elif fault=='negative':x[0,0]=-1
            elif fault=='nan':x[0,0]=np.nan
            elif fault=='zero':x[0]=0
            elif fault=='seed':spec['seed']=True
            elif fault=='alpha':spec['dirichlet_alphas']=[0]
            else:batch=0
            with self.assertRaises(ValueError,msg=fault):list(pseudomixture_batches(x,c,ids,spec,component_count=3,batch_size=batch))


if __name__=='__main__':unittest.main()
