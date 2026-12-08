from dataclasses import fields,replace
from pathlib import Path
import json,os,subprocess,sys,tempfile,unittest
import numpy as np
from emfm.evaluation.donor_bootstrap.inputs import InferenceCase
from emfm.evaluation.measurement_robustness.perturb import measurement_case,LEVELS
from emfm.evaluation.measurement_robustness.study import run,plots


def fixture(donor='a'):
    genes=np.arange(20);donors=['a','b','c','d'];sources=tuple(d for d in donors if d!=donor)
    x=np.arange(1,61).reshape(20,3)*100
    query=np.column_stack([np.arange(1,21)*100,np.arange(20,0,-1)*100])
    context=InferenceCase('toy',donor,donor,'ctrl',('T','B'),query.sum(axis=1),sources,(x,x[::-1].copy()),.5,.5)
    return context,genes,query


class MeasurementRobustnessTests(unittest.TestCase):
    def test_all_anchors_immutable_and_replay_actual_target(self):
        c,g,q=fixture();before=[x.copy() for x in c.source_by_type]
        for scenario in LEVELS:
            new,truth,audit=measurement_case(c,g,q,scenario,1.,7)
            np.testing.assert_array_equal(new.observed,c.observed)
            np.testing.assert_array_equal(truth,q.sum(axis=0)/q.sum())
            for x,y in zip(new.source_by_type,before):np.testing.assert_array_equal(x,y)
            self.assertEqual(audit['retained_gene_positions'],g.tolist())
            self.assertEqual(audit['retained_query_type_totals'],q.sum(axis=0).tolist())
            self.assertFalse(audit['query_labels_supplied_to_inference'])
            self.assertEqual([x.name for x in fields(new)],[x.name for x in fields(c)])
            self.assertFalse(new.observed.flags.writeable)
        for x,y in zip(c.source_by_type,before):np.testing.assert_array_equal(x,y)

    def test_nested_query_thinning_is_identity_stable_and_scores_retained_counts(self):
        c,g,q=fixture();previous=np.sum(q)
        for level in [.5,.25,.1]:
            new,truth,audit=measurement_case(c,g,q,'query_depth',level,9)
            self.assertLessEqual(new.observed.sum(),previous);previous=new.observed.sum()
            totals=np.asarray(audit['retained_query_type_totals'])
            np.testing.assert_array_equal(truth,totals/totals.sum())
            self.assertEqual(int(new.observed.sum()),audit['retained_query_total'])
            order=np.arange(len(g))[::-1]
            reordered=replace(c,observed=c.observed[order],source_by_type=tuple(x[order] for x in c.source_by_type))
            other,ot,oa=measurement_case(reordered,g[order],q[order],'query_depth',level,9)
            np.testing.assert_array_equal(other.observed[::-1],new.observed)
            np.testing.assert_array_equal(ot,truth)
            self.assertEqual(oa['retained_query_type_totals'],audit['retained_query_type_totals'])

    def test_gene_masks_are_nested_and_marker_uses_no_query_information(self):
        c,g,q=fixture()
        for scenario in ['random_gene_loss','marker_gene_loss']:
            previous=set(g)
            for level in [.9,.75,.5]:
                new,truth,audit=measurement_case(c,g,q,scenario,level,9)
                kept=set(audit['retained_gene_positions']);self.assertTrue(kept<=previous);previous=kept
                self.assertEqual(len(kept),int(np.ceil(level*len(g))))
                index=np.array([gene in kept for gene in g])
                np.testing.assert_array_equal(new.observed,q[index].sum(axis=1))
                np.testing.assert_array_equal(truth,q[index].sum(axis=0)/q[index].sum())
                # Query counts and labels may differ; mask still uses only genes/source.
                altered=q[:,::-1]*3
                changed=replace(c,observed=altered.sum(axis=1))
                _,_,other=measurement_case(changed,g,altered,scenario,level,9)
                self.assertEqual(other['retained_gene_positions'],audit['retained_gene_positions'])

    def test_marker_removes_highest_training_contrast_and_target_denominator_changes(self):
        c,g,q=fixture()
        a=np.ones((20,3))*5;b=a.copy();a[0]=100000;b[1]=100000
        c=replace(c,source_by_type=(a,b))
        new,truth,audit=measurement_case(c,g,q,'marker_gene_loss',.9,1)
        self.assertNotIn(0,audit['retained_gene_positions']);self.assertNotIn(1,audit['retained_gene_positions'])
        np.testing.assert_array_equal(truth,q[2:].sum(axis=0)/q[2:].sum())
        self.assertFalse(np.allclose(truth,q.sum(axis=0)/q.sum()))
        self.assertTrue(audit['marker_ranking_uses_training_reference_only'])

    def test_invalid_identity_and_zero_depth_are_not_silently_repaired(self):
        c,g,q=fixture()
        for bad in [g*0,g[:-1]]:
            with self.assertRaises(ValueError):measurement_case(c,bad,q,'query_depth',.5,1)
        with self.assertRaises(ValueError):measurement_case(replace(c,source_donors=('a','b','c')),g,q,'query_depth',.5,1)
        with self.assertRaises(ValueError):measurement_case(c,g,q+.1,'query_depth',.5,1)
        zero=np.zeros_like(q)
        _,truth,audit=measurement_case(replace(c,observed=zero.sum(axis=1)),g,zero,'query_depth',.1,1)
        self.assertIsNone(truth);self.assertEqual(audit['retained_query_total'],0)
        self.assertTrue(audit['zero_query_never_redrawn'])

    def test_full_engine_keeps_all_failed_rows_and_original_anchor(self):
        cases=[];genes={};queries={};called=[]
        for donor in ['a','b','c','d']:
            c,g,q=fixture(donor);genes[c.case_id]=g;queries[c.case_id]=q
            cases.append({'inference':c,'truth':np.array([.5,.5]),'original_labels':g%4,
                'original_predictions':{'shared_count4':np.array([.5,.5]),'emixed-rna':np.array([.5,.5])}})
        settings={'methods':['shared_count4','emixed-rna'],'datasets':{'toy':{'donors':['a','b','c','d'],'conditions_per_donor':1}},
            'replay_tolerance':1e-7,'replay_RMSE':{'toy':{'shared_count4':0.,'emixed-rna':0.}}}
        def fit(context,donors,multiplicity):
            self.assertIsInstance(context,InferenceCase);self.assertFalse(hasattr(context,'truth'))
            self.assertEqual(len(context.types),2);called.append(len(context.observed))
            if len(context.observed)<20:raise ValueError('toy unavailable masked fit')
            return {'methods':{m:{'prediction':[.5,.5],'qualified':True,'status':'ok'} for m in settings['methods']},
                'raw_initialization':{'weights':[.5,.5],'converged':True,'status':'ok'},'count_labels':np.arange(20)%4}
        with tempfile.TemporaryDirectory() as d:
            summary=run(cases,genes,queries,settings,'toy',d,fit,[1,2],'marker_gene_loss')
            self.assertEqual(summary['method_rows'],4*4*2*3)
            self.assertEqual(len(json.loads((Path(d)/'query-method-results.json').read_text())),96)
            for point in summary['points']:
                self.assertEqual(point['expected_query_seed_rows'],8)
                self.assertEqual(point['RMSE'],0 if point['level']==1 else None)
                self.assertFalse(point['successful_subset_score_produced'])
            self.assertFalse(summary['truth_supplied_to_inference'])
        self.assertEqual(called.count(20),4)

    def test_slurm_gate_precedes_any_real_input_read(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        cmd=[sys.executable,'scripts/measurement_robustness/run.py','--dataset','kang','--scenario','query_depth']
        for flag in ['layout','layout-sha256','archive-cache','rscript','storage-root','expected-source','run-id']:cmd+=['--'+flag,'missing']
        p=subprocess.run(cmd,capture_output=True,encoding='utf-8',env=env)
        self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)

    def test_plot_retains_missing_points_and_page_bounds(self):
        import fitz
        points=[{'method':m,'level':x,'complete':x!=.5,'RMSE':.05 if x!=.5 else None,
            'qualified_query_seed_rows':8 if x!=.5 else 7,'expected_query_seed_rows':8}
            for m in ['shared_count4','raw_free','emixed-rna'] for x in [1.,.9,.75,.5]]
        with tempfile.TemporaryDirectory() as d:
            plots(points,d,'kang','random_gene_loss')
            with fitz.open(Path(d)/'measurement-robustness.pdf') as doc:
                self.assertEqual(len(doc),1);page=doc[0]
                self.assertIn('Retained-query panel RNA RMSE',page.get_text())
                for block in page.get_text('dict')['blocks']:
                    for line in block.get('lines',[]):
                        for span in line['spans']:
                            x0,y0,x1,y1=span['bbox'];self.assertGreaterEqual(min(x0,y0),0)
                            self.assertLessEqual(x1,page.rect.width);self.assertLessEqual(y1,page.rect.height)


if __name__=='__main__':unittest.main()
