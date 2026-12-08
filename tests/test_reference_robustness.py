import json,os,subprocess,sys,tempfile,unittest
from dataclasses import replace
from pathlib import Path
import numpy as np
from emfm.evaluation.donor_bootstrap.inputs import InferenceCase
from emfm.evaluation.reference_robustness.perturb import perturbed_case
from emfm.evaluation.reference_robustness.study import aggregate,run,plots,checked_plot_points


def case(donor='a',condition='ctrl'):
    donors=['a','b','c','d'];sources=tuple(d for d in donors if d!=donor)
    x=np.array([[100,200,300],[50,70,90],[2,4,8]],float)
    return InferenceCase('toy',donor+'|'+condition,donor,condition,('T','B'),np.array([100,60,20]),sources,(x,x+3),.5,.5)


class ReferenceRobustnessTests(unittest.TestCase):
    def test_anchor_immutable(self):
        c=case();original=[x.copy() for x in c.source_by_type]
        for scenario in ['reference_depth','reference_units']:
            new,ds,audit=perturbed_case(c,[10,20,30],['a','b','c','d'],scenario,1.,1)
            for x,y in zip(new.source_by_type,original):np.testing.assert_array_equal(x,y)
            self.assertIs(new.observed,c.observed);self.assertEqual(ds,['a','b','c','d']);self.assertTrue(audit['whole_query_identity_excluded'])
            self.assertTrue(all(not x.flags.writeable for x in new.source_by_type))
        for x,y in zip(c.source_by_type,original):np.testing.assert_array_equal(x,y)

    def test_nested_integer_thinning(self):
        c=case();previous=c.source_by_type
        for level in [.5,.25,.1]:
            new,_,_=perturbed_case(c,[10,20,30],['a','b','c','d'],'reference_depth',level,5)
            for x,y in zip(new.source_by_type,previous):
                self.assertTrue(np.all(x<=y));self.assertTrue(np.all(x==np.rint(x)))
            previous=new.source_by_type

    def test_fold_overlap_gene_identity(self):
        c=case();reordered=replace(c,case_id='anotherfold',observed=c.observed[[2,0]],source_by_type=tuple(x[[2,0]] for x in c.source_by_type))
        a,_,_=perturbed_case(c,[10,20,30],['a','b','c','d'],'reference_depth',.25,9)
        b,_,_=perturbed_case(reordered,[30,10],['a','b','c','d'],'reference_depth',.25,9)
        for x,y in zip(a.source_by_type,b.source_by_type):np.testing.assert_array_equal(x[[2,0]],y)

    def test_real_donors_no_copies(self):
        c=case();a,ds,audit=perturbed_case(c,[10,20,30],['a','b','c','d'],'reference_units',.5,3)
        self.assertEqual(len(a.source_donors),2);self.assertEqual(len(ds),3);self.assertNotIn('a',a.source_donors)
        self.assertEqual(len(set(a.source_donors)),2)
        for x,y in zip(a.source_by_type,c.source_by_type):np.testing.assert_array_equal(x,y[:,[c.source_donors.index(d) for d in a.source_donors]])
        self.assertEqual(audit['distinct_training_donors'],2)

    def test_empty_sources_not_redrawn(self):
        c=case();c=replace(c,source_by_type=(np.zeros((3,3)),np.zeros((3,3))))
        new,_,audit=perturbed_case(c,[10,20,30],['a','b','c','d'],'reference_depth',.1,1)
        self.assertEqual(len(audit['empty_type_donor_sources']),6);self.assertEqual(sum(x.sum() for x in new.source_by_type),0)

    def test_invalid_identity_or_fraction_rejected(self):
        for genes,ds,scenario,level in [([1,1,3],['a','b','c','d'],'reference_depth',.5),([1,2,3],['a','b','c'],'reference_depth',.5),([1,2,3],['a','b','c','d'],'reference_depth',.2)]:
            with self.assertRaises(ValueError):perturbed_case(case(),genes,ds,scenario,level,1)

    def test_complete_failure_denominator(self):
        cases=[{'inference':case(d)} for d in ['a','b','c','d']]
        rows=[dict(scenario='reference_depth',level=.5,method='m',case_id=c['inference'].case_id,donor=c['inference'].query_donor,seed=s,qualified=True,MSE=.04) for c in cases for s in [1,2]]
        self.assertAlmostEqual(aggregate(rows,cases,[1,2],'reference_depth',.5,['m'])[0]['RMSE'],.2)
        rows[0].update(qualified=False,MSE=None)
        self.assertIsNone(aggregate(rows,cases,[1,2],'reference_depth',.5,['m'])[0]['RMSE'])
        with self.assertRaises(ValueError):aggregate(rows[1:],cases,[1,2],'reference_depth',.5,['m'])

    def test_donor_not_condition_weighting(self):
        contexts=[case('a'),case('a','stim'),case('b')];cases=[{'inference':c} for c in contexts]
        rows=[dict(scenario='reference_units',level=.5,method='m',case_id=c.case_id,donor=c.query_donor,seed=1,qualified=True,MSE=0 if c.query_donor=='a' else 1) for c in contexts]
        self.assertAlmostEqual(aggregate(rows,cases,[1],'reference_units',.5,['m'])[0]['RMSE'],np.sqrt(.5))

    def test_fake_engine_replay_and_retained_fit_errors(self):
        cases=[{'inference':case(d),'truth':np.array([.5,.5]),'original_labels':np.array([0,0,1]),'original_predictions':{'shared_count4':np.array([.5,.5]),'emixed-rna':np.array([.5,.5])}} for d in ['a','b','c','d']]
        settings={'methods':['shared_count4','emixed-rna'],'datasets':{'toy':{'donors':['a','b','c','d'],'conditions_per_donor':1}},'replay_tolerance':1e-7,'replay_RMSE':{'toy':{'shared_count4':0.,'emixed-rna':0.}}}
        def fit(context,donors,m):
            if len(donors)<4:raise ValueError('toy unsupported fit')
            return {'methods':{m:{'qualified':True,'prediction':[.5,.5],'status':'ok'} for m in settings['methods']},'count_labels':[0,0,1],
                'raw_initialization':{'converged':True,'weights':[.5,.5],'status':'ok'},'source_program_qualified':True}
        with tempfile.TemporaryDirectory() as temp:
            s=run(cases,{c['inference'].case_id:[1,2,3] for c in cases},settings,{},'toy',temp,fit,[1,2],'reference_units')
            self.assertEqual(s['method_rows'],4*2*3*3)
            points=json.loads((Path(temp)/'curve-points.json').read_text())
            self.assertTrue(all(p['RMSE'] is None for p in points if p['level']==.5));self.assertTrue(all(p['RMSE']==0 for p in points if p['level']==1))
            audits=json.loads((Path(temp)/'source-audits.json').read_text())
            self.assertTrue(all(r['ARI_to_original_partition']==1 for r in audits if r['level']==1))
            self.assertTrue(all(r['ARI_to_original_partition'] is None for r in audits if r['level']==.5))

    def test_slurm_guard(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        cmd=[sys.executable,'scripts/reference_robustness/run.py','--dataset','kang','--scenario','reference_depth']
        for key in ['layout','layout-sha256','archive-cache','rscript','storage-root','run-id','expected-source']:cmd+=['--'+key,'x']
        p=subprocess.run(cmd,capture_output=True,text=True,env=env);self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)

    def test_complete_plot_grid_and_padding(self):
        import fitz
        points=[dict(scenario='reference_depth',level=x,method=m,RMSE=.037+x*.002,complete=True,
            independent_original_donors=8,expected_query_seed_rows=80,qualified_query_seed_rows=80,
            successful_subset_score_produced=False,seeds_are_technical_not_biological_replicates=True)
            for x in [1.,.5,.25,.1] for m in ['shared_count4','raw_free','emixed-rna']]
        with tempfile.TemporaryDirectory() as temp:
            plots(points,temp,dataset='kang',scenario='reference_depth')
            with fitz.open(Path(temp)/'reference-robustness.pdf') as doc:
                self.assertEqual(len(doc),1);page=doc[0];self.assertIn('Kang: reference RNA depth',page.get_text())
                for block in page.get_text('dict')['blocks']:
                    for line in block.get('lines',[]):
                        for s in line['spans']:
                            x0,y0,x1,y1=s['bbox'];self.assertGreaterEqual(x0,0);self.assertGreaterEqual(y0,0)
                            self.assertLessEqual(x1,page.rect.width);self.assertLessEqual(y1,page.rect.height)
            self.assertGreater((Path(temp)/'reference-robustness.svg').stat().st_size,1000)
        for bad in [points[:-1],points+[points[0]]]:
            with self.assertRaises(ValueError):checked_plot_points(bad,'kang','reference_depth')
        points[0]['complete']=False
        with self.assertRaises(ValueError):checked_plot_points(points,'kang','reference_depth')

    def test_readonly_replot_slurm_guard(self):
        env={k:v for k,v in os.environ.items() if k not in ['SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT']}
        cmd=[sys.executable,'scripts/reference_robustness/replot.py']
        for key in ['layout','layout-sha256','storage-root','run-id','expected-source']:cmd+=['--'+key,'x']
        p=subprocess.run(cmd,capture_output=True,text=True,env=env);self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)

    def test_replot_storage_budget_integration(self):
        import hashlib,runpy
        from unittest.mock import patch
        import emfm.infrastructure.persistent_workspace as storage
        class AcceptedBudget(Exception):pass
        original=storage.persistent_task_output
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'workspace.json').write_text('{}')
            layout=root/'layout.json';layout.write_text(json.dumps([{'dataset':d,'scenario':s} for d in ['kang','baron'] for s in ['reference_depth','reference_units']]))
            argv=['replot.py','--layout',str(layout),'--layout-sha256',hashlib.sha256(layout.read_bytes()).hexdigest(),
                '--storage-root',str(root),'--run-id','toy-readonly','--expected-source','toy']
            def guarded(*args,**kwargs):
                folder,budget=original(*args,**kwargs)
                self.assertTrue(folder.is_dir());self.assertGreaterEqual(budget['scratch_bytes'],64*2**20)
                raise AcceptedBudget()
            entry=runpy.run_path('scripts/reference_robustness/replot.py')['main']
            with patch.object(sys,'argv',argv),patch.dict(os.environ,SLURM_JOB_ID='toy',EMFM_JOB_SOURCE_COMMIT='toy'), \
                    patch.object(storage,'validated_persistent_root',return_value=root),patch.object(storage,'_uid',return_value=0), \
                    patch.object(storage,'_private_directory'),patch.object(storage.shutil,'disk_usage',return_value=type('Space',(),{'free':100*2**30})()), \
                    patch.object(storage,'persistent_task_output',side_effect=guarded):
                with self.assertRaises(AcceptedBudget):entry()


if __name__=='__main__':unittest.main()
