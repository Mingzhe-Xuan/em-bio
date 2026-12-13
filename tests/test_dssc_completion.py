from copy import deepcopy
import unittest

import numpy as np
from scipy import sparse

from emfm.evaluation.dssc_completion.reference import remove_reference, deletion_summary
from emfm.evaluation.dssc_baseline.anchors import reference_anchor_batch


class CompletionTests(unittest.TestCase):
    def sources(self):
        source = sparse.csr_matrix([[10,1,2],[1,10,2],[11,1,2],[1,11,2],[12,1,2],[1,12,2]])
        return source, np.asarray([0,1,0,1,0,1]), np.asarray(['a','a','b','b','c','c'])

    def test_actual_donor_cells_removed_without_changing_genes_or_original(self):
        source, types, groups = self.sources()
        old = source.toarray().copy()
        result, t, g, audit = remove_reference(source,types,groups,donor='held',allowed=['a','b','c'],omitted='b',kinds=2)
        self.assertEqual(result.shape,(4,3))
        np.testing.assert_array_equal(result.toarray(),old[[0,1,4,5]])
        np.testing.assert_array_equal(source.toarray(),old)
        self.assertEqual(g.tolist(),['a','a','c','c'])
        self.assertEqual(t.tolist(),[0,1,0,1])
        self.assertEqual(audit['source_donors'],['a','c'])
        self.assertEqual(audit['removed_cells'],2)

    def test_exclusion_unknown_identity_and_minimum_real_support(self):
        source,t,g = self.sources()
        with self.assertRaisesRegex(ValueError,'exclusion'):
            remove_reference(source,t,g,donor='a',allowed=['a','b','c'],omitted='b',kinds=2)
        with self.assertRaisesRegex(ValueError,'actual original'):
            remove_reference(source,t,g,donor='held',allowed=['a','b','c'],omitted='invented',kinds=2)
        with self.assertRaisesRegex(ValueError,'At least two'):
            remove_reference(source[:4],t[:4],g[:4],donor='held',allowed=['a','b'],omitted='b',kinds=2)
        bad=source.toarray();bad[-1]=0
        with self.assertRaisesRegex(ValueError,'positive support'):
            remove_reference(bad,t,g,donor='held',allowed=['a','b','c'],omitted='a',kinds=2)

    def test_removed_query_identity_reuses_unchanged_reference(self):
        source,t,g=self.sources()
        reduced,_,remaining,audit=remove_reference(source,t,g,donor='held',allowed=['a','b','c'],omitted='held',kinds=2)
        np.testing.assert_array_equal(reduced.toarray(),source.toarray())
        self.assertEqual(audit['removed_cells'],0)
        self.assertEqual(remaining.tolist(),g.tolist())

    def test_reduced_reference_anchors_are_independent_of_query(self):
        source,t,g=self.sources()
        reduced,t,g,audit=remove_reference(source,t,g,donor='held',allowed=['a','b','c'],omitted='b',kinds=2)
        first=np.asarray([[3.,4,1]])
        one,meta=reference_anchor_batch(first,reduced,t,g,2,17,count=32,heldout_donor='held',allowed_donors=audit['source_donors'])
        other,second=reference_anchor_batch(first*13,reduced,t,g,2,17,count=32,heldout_donor='held',allowed_donors=audit['source_donors'])
        np.testing.assert_array_equal(one[1:],other[1:])
        self.assertEqual(meta['derived_rna_weights'],second['derived_rna_weights'])
        self.assertEqual(set(meta['anchor_reference_donors']),{'a','c'})

    def fixture(self):
        donors=['a','b','c'];conditions=['ctrl','stim'];seeds=[0,1,2]
        anchors=[dict(donor=d,condition=c,initialization=i,prediction=[.5,.5],truth=[.5,.5],MSE=0.,native_stopped=True)
                 for d in donors for c in conditions for i in seeds]
        fitted=[]
        for omitted in donors:
            for donor in donors:
                if omitted==donor:continue
                for condition in conditions:
                    for seed in seeds:
                        e=(seed+1)*.01
                        fitted.append(dict(omitted=omitted,donor=donor,condition=condition,initialization=seed,
                                           prediction=[.5+e,.5-e],truth=[.5,.5],MSE=e*e,native_stopped=True))
        return donors,conditions,seeds,anchors,fitted

    def test_fixed_query_anchor_and_changing_cohort_absolute_errors(self):
        donors,conditions,seeds,anchors,rows=self.fixture()
        out=deletion_summary(anchors,rows,donors,conditions,seeds)
        fixed=next(r for r in out['absolute_errors'] if r['omitted']=='a' and r['scope']=='fixed-query')
        cohort=next(r for r in out['absolute_errors'] if r['omitted']=='a' and r['scope']=='changing-cohort')
        self.assertAlmostEqual(fixed['mean_RMSE'],.02*np.sqrt(2/3))
        self.assertAlmostEqual(cohort['mean_RMSE'],.02)
        self.assertAlmostEqual(cohort['sd_RMSE'],.01)
        self.assertEqual(out['expected_refit_records'],36)
        self.assertTrue(out['all_predictions_complete'])
        self.assertEqual(len(out['initialization_errors']),18)

    def test_failure_keeps_denominator_and_suppresses_aggregate(self):
        donors,conditions,seeds,anchors,rows=self.fixture()
        rows[0].update(prediction=None,MSE=None,error='native failure')
        out=deletion_summary(anchors,rows,donors,conditions,seeds)
        self.assertFalse(out['all_predictions_complete'])
        for r in out['absolute_errors']:
            if r['omitted']=='a':self.assertIsNone(r['mean_RMSE'])
        selected=next(r for r in out['initialization_errors'] if r['omitted']=='a' and r['scope']=='fixed-query' and r['initialization']==0)
        self.assertEqual(selected['queries'],6)
        self.assertIsNone(selected['RMSE'])
        self.assertFalse(out['successful_subset_scores_produced'])

    def test_missing_duplicate_or_changed_truth_rejected(self):
        donors,conditions,seeds,anchors,rows=self.fixture()
        with self.assertRaisesRegex(ValueError,'Every planned'):
            deletion_summary(anchors,rows[:-1],donors,conditions,seeds)
        with self.assertRaisesRegex(ValueError,'Duplicate'):
            deletion_summary(anchors,rows+[rows[0]],donors,conditions,seeds)
        for failed in [False,True]:
            altered=deepcopy(rows);altered[0]['truth']=[.6,.4]
            if failed:altered[0].update(prediction=None,MSE=None)
            with self.subTest(failed=failed),self.assertRaisesRegex(ValueError,'truth'):
                deletion_summary(anchors,altered,donors,conditions,seeds)
        altered=deepcopy(rows);altered[0]['MSE']=.123
        with self.assertRaisesRegex(ValueError,'MSE replay'):
            deletion_summary(anchors,altered,donors,conditions,seeds)


if __name__=='__main__':
    unittest.main()
