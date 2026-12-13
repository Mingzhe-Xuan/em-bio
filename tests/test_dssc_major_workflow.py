import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from emfm.evaluation.dssc_major.workflow import (full_search,extend_predictions,original_state_rows,
    source_tuning_anchors,fixed_panel_batch)
from emfm.evaluation.dssc_major.efficiency import gpga_geometry
from emfm.evaluation.dssc_major.analysis import state_summary,initialization_summary


class WorkflowTests(unittest.TestCase):
    def test_query_count_control_uses_reference_only_anchors_and_identical_frozen_panel(self):
        from scipy import sparse
        source=sparse.csr_matrix([[10,1,2],[2,10,1],[9,1,3],[2,9,3]])
        anchors,detail=source_tuning_anchors(source,np.asarray([0,1,0,1]),np.asarray(['d1','d1','d2','d2']),
            2,17,{'donor':'held','source_donors':['d1','d2']})
        self.assertEqual(anchors.shape,(32,3));self.assertEqual(detail['original_query_rows'],0)
        np.testing.assert_allclose(anchors.sum(1),1e6)
        with tempfile.TemporaryDirectory(dir='tmp') as directory:
            root=Path(directory);template=root/'template';template.mkdir()
            np.savez_compressed(template/'panel.npz',positions=np.asarray([2,0]),retained=[.2,.3],reference=np.ones((2,2)))
            (template/'reference.tsv').write_text('2\t3\n4\t5\n')
            first=np.asarray([[2.,9,1]])
            one=fixed_panel_batch(template,np.concatenate([first,anchors]),root/'one')
            many=fixed_panel_batch(template,np.concatenate([first,first*7,anchors]),root/'many')
            a=np.loadtxt(one/'bulk.tsv');b=np.loadtxt(many/'bulk.tsv')
            np.testing.assert_allclose(a[:,0],b[:,0]);np.testing.assert_allclose(a[:,1:],b[:,2:])
            np.testing.assert_allclose(a.sum(0),1e6)
            for name in ['panel.npz','reference.tsv']:
                self.assertEqual((one/name).read_bytes(),(template/name).read_bytes())
                self.assertEqual((many/name).read_bytes(),(template/name).read_bytes())
            with self.assertRaisesRegex(ValueError,'positive selected-panel'):
                fixed_panel_batch(template,np.asarray([[0,9,0],[0,8,0]]),root/'bad')

    def test_initialization_variation_is_not_best_seed_or_successful_fold_selection(self):
        folds=[[{'initialization':seed,'fixed_budget_MSE':score**2,'qualified':True}
                for seed,score in enumerate([.1,.2,.3])] for _ in range(4)]
        summary=initialization_summary(folds,[0,1,2],4)
        self.assertAlmostEqual(summary['native_budget_mean_RMSE'],.2)
        self.assertAlmostEqual(summary['native_budget_sd_RMSE'],.1)
        folds[2][1]['qualified']=False
        summary=initialization_summary(folds,[0,1,2],4)
        self.assertIsNone(summary['strict_mean_RMSE'])
        self.assertAlmostEqual(summary['native_budget_mean_RMSE'],.2)
        folds[2].pop()
        self.assertIsNone(initialization_summary(folds,[0,1,2],4)['native_budget_mean_RMSE'])
        with self.assertRaisesRegex(ValueError,'denominator'):initialization_summary(folds[:-1],[0,1,2],4)

    def test_state_areas_weight_donors_and_keep_drift_separate_from_accuracy(self):
        rows=[]
        for donor,scale in [('a',.1),('b',.2)]:
            for rho in [0,.25,.5,.75,1]:
                for noise in [11,23,37,53,71]:
                    q=[.5+scale*rho,.5-scale*rho]
                    rows.append(dict(donor=donor,method='new',strength=rho,noise_seed=noise,truth=[.5,.5],
                        prediction=q,MSE=(scale*rho)**2,native_budget_output_valid=True,stationarity_qualified=False))
        curves,areas,donors=state_summary(rows,['a','b'],['new'])
        self.assertAlmostEqual(areas[0]['MSE_area'],.025*.34375)
        self.assertAlmostEqual(areas[0]['L1_drift_area'],.15)
        self.assertEqual(areas[0]['stationary_queries'],0)
        self.assertEqual(len(donors),10)
        with self.assertRaisesRegex(ValueError,'Every original'):state_summary(rows[:-1],['a','b'],['new'])

    def test_clinical_extension_preserves_14_type_axes_and_all_original_arrays(self):
        q=np.ones((3,14))/14
        original={'sample_ids':np.asarray(['a','b','c']),'type_names':np.asarray([str(i) for i in range(14)]),
                  'GPGA':q.copy(),'GPGA__qualified':np.ones(3,bool),'old_method':np.arange(42).reshape(3,14)}
        result=extend_predictions(original,{'DSSC-paper-pcc':(q.copy(),np.ones(3,bool))})
        for key in original:np.testing.assert_array_equal(result[key],original[key])
        result['GPGA'][0,0]=999
        self.assertEqual(original['GPGA'][0,0],1/14)
        for bad in [{'GPGA':(q,np.ones(3,bool))},{'DSSC-new':(q[:2],np.ones(3,bool))}]:
            with self.assertRaises(ValueError):extend_predictions(original,bad)

    def test_original_state_grid_replays_all_counts_and_rejects_tampering(self):
        x=np.arange(100).reshape(25,4)
        rows=[dict(strength=r,noise_seed=n,counts_sha256=hashlib.sha256(np.asarray(a,dtype='<i8').tobytes()).hexdigest())
              for (r,n),a in zip([(r,n) for r in [0,.25,.5,.75,1] for n in [11,23,37,53,71]],x)]
        self.assertEqual(original_state_rows(rows,x,np.ones(25,bool)),rows)
        bad=x.copy();bad[7,0]+=1
        with self.assertRaisesRegex(ValueError,'hash'):original_state_rows(rows,bad,np.ones(25,bool))
        with self.assertRaisesRegex(ValueError,'Complete'):original_state_rows(rows[:-1],x,np.ones(25,bool))

    def test_paper_only_timing_grid_does_not_charge_code_extra_endpoint(self):
        plan=json.loads(Path('configs/dssc-major-v1.json').read_text())
        def fake(mode,author,out,seed,extra,rscript):
            out.mkdir(parents=True)
            refs=[float(s) for s in str(extra[-1]).split(',')]
            lines=['lambda1,lambda2,lambdaC,PCC.C,RMSE.T']
            for a in plan['lambda_graph']:
                for b in plan['lambda_graph']:
                    for c in refs:lines.append(f'{a},{b},{c},0.5,1')
            (out/'cv.csv').write_text('\n'.join(lines)+'\n')
            return .1
        with tempfile.TemporaryDirectory(dir='tmp') as directory,patch('emfm.evaluation.dssc_major.workflow.rscript_call',fake):
            rows,detail=full_search(Path(directory),None,Path(directory)/'search',1,plan,None,workers=2,paper_only=True)
            self.assertEqual(len(rows),216)
            self.assertEqual(detail['native_cv_fits'],1080)
            self.assertNotIn(.1,{r['lambdaC'] for r in rows})

    def test_technical_gpga_geometry_replays_actual_source_groups_and_original_partition(self):
        from scipy import sparse
        from emfm.evaluation.count_supported_programs.inputs import source_reference
        counts=[np.asarray([[3,5],[7,2],[1,4]],float),np.asarray([[2,6],[8,4],[3,9]],float)]
        groups=[['donorA','donorB'],['donorA','donorB']]
        ref,common=source_reference(counts,[.25,.25],group_names=groups)
        data={'source_types':np.asarray([0,0,1,1]),'source_groups':np.asarray(['a','b','a','b'])}
        source=sparse.csr_matrix(np.vstack([x.T for x in counts]));labels=np.asarray([0,1,0])
        item={'dataset':'gse220605','fold':'first','pseudocount':.5}
        def fake(reference,observed,plan,identity,**kwargs):
            self.assertEqual(identity,'geometry0');self.assertTrue(kwargs['allow_fractional_counts'])
            for x,y in zip(observed,counts):np.testing.assert_array_equal(x,y)
            np.testing.assert_allclose(kwargs['common_reference'],common)
            return {'count':labels.copy()},{},{'converged':True}
        with tempfile.TemporaryDirectory(dir='tmp') as directory:
            root=Path(directory)
            (root/'program-audits.json').write_text(json.dumps([{'first_fold':'first','geometry':'geometry0',
                'reference':{'actual_groups_by_type':groups,'source_libraries':[
                    {'type':kind,'group':group,'source_ids':[library]}
                    for kind in range(2) for group,library in zip(groups[kind],['a','b'])]}}]))
            np.savez_compressed(root/'program-references.npz',geometry0_reference=ref,geometry0_count=labels)
            with patch('emfm.evaluation.count_supported_programs.fitting.prepare_count_programs',fake):
                for learn in [True,False]:
                    r,parts=gpga_geometry(root,item,data,source,{},learn=learn)
                    np.testing.assert_array_equal(parts['count'],labels)
                    np.testing.assert_allclose(r,ref)
            changed={**data,'source_groups':data['source_groups'].copy()}
            changed['source_groups'][3]='x'
            with self.assertRaisesRegex(ValueError,'pure-library identities'):
                gpga_geometry(root,item,changed,source,{},learn=False)


if __name__=='__main__':unittest.main()
