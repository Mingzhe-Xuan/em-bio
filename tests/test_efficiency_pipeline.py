import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.evaluation.efficiency.primary import original_sources,run_primary
from emfm.evaluation.efficiency.native import ridge_predictions,load_task
from emfm.evaluation.efficiency.telemetry import StageRecorder


class PipelineTests(unittest.TestCase):
    def fixture(self,root):
        directory=Path(root)/'kang_0';directory.mkdir()
        counts=sparse.csr_matrix([[3,1,2],[2,1,1],[1,4,2],[1,3,3]])
        types=np.array([0,0,1,1]);groups=np.array(['a','b','a','b'])
        pooled=np.column_stack([np.asarray(counts[types==k].sum(0)).ravel()+.5 for k in range(2)]);pooled/=pooled.sum(0)
        data=dict(source_types=types,source_groups=groups,gene_ids=np.array(['g1','g2','g3']),
            queries=np.array([[4,5,2.]]),calibration_labels=np.empty((0,2)),pooled_profile=pooled)
        np.savez(directory/'input.npz',**data);sparse.save_npz(directory/'source-counts.npz',counts)
        item=dict(dataset='kang',fold='q|ctrl',directory='kang_0',components=['x','y'],query_ids=['q|ctrl'],
            calibration_rows=0,evaluation_rows=1,genes=3,source_measurements=4,pseudocount=.5,
            original_case_audit=dict(donor='q',source_donors=['a','b']))
        return item,data,counts

    def test_all_original_sources_and_actual_donor_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            item,data,counts=self.fixture(tmp);item['original_case_audit']['source_donors']=['b','a']
            values=original_sources(data,counts,item)
            np.testing.assert_array_equal(values[0],counts[[1,0]].toarray().T)
            np.testing.assert_array_equal(values[1],counts[[3,2]].toarray().T)
            data['source_groups'][0]='q'
            with self.assertRaisesRegex(ValueError,'identity'):original_sources(data,counts,item)

    def test_unsupported_source_measurements_are_not_silently_dropped(self):
        with tempfile.TemporaryDirectory() as tmp:
            item,data,counts=self.fixture(tmp);data['source_types'][0]=2
            with self.assertRaises(ValueError):original_sources(data,counts,item)
            data['source_types'][:]=[0,0,1,1];data['source_groups'][3]='a'
            with self.assertRaisesRegex(ValueError,'pool'):original_sources(data,counts,item)

    def test_warm_recomputes_mandatory_raw_initialization_and_query(self):
        with tempfile.TemporaryDirectory() as tmp:
            item,data,counts=self.fixture(tmp);out=Path(tmp)/'out';out.mkdir()
            source_calls=[];raw_calls=[];fit_calls=[]
            def prepare(reference,source,plan,identity):
                source_calls.append(identity);return {'count':np.array([0,1,0])},{},{'converged':True}
            def raw(context,settings):raw_calls.append(1);return {'joint_weights':np.ones((2,2))/4}
            def fit(y,reference,method,parts,plan,raw_joint):
                fit_calls.append(raw_joint.copy());return {'weights':np.array([.4,.6]),'converged':True}
            plan={'biological_reference_pseudocount':{'kang':.5},'fit_settings':{}}
            with patch('emfm.evaluation.count_supported_programs.fitting.prepare_count_programs',prepare),patch('emfm.models.template_gene_context.ecme.fit_strict_free',raw),patch('emfm.evaluation.count_supported_programs.fitting.fit_case',fit):
                r=run_primary(tmp,item,plan,mode='warm',output=out,recorder=StageRecorder(sampler_factory=None))
            self.assertEqual(source_calls,['kang|q|ctrl']);self.assertEqual(len(raw_calls),6);self.assertEqual(len(fit_calls),6)
            self.assertEqual(len(r['calls']),6);self.assertFalse(r['query_truth_loaded'])
            self.assertTrue(all(x['raw_initialization_recomputed'] and not x['answer_cache_used'] for x in r['calls']))
            self.assertFalse((Path(tmp)/'kang_0/evaluation.npz').exists())
            with np.load(out/'outputs.npz') as z:self.assertEqual(len([k for k in z.files if k.endswith('_prediction')]),6)

    def test_failed_source_learning_cannot_be_a_fast_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            item,_,_=self.fixture(tmp);out=Path(tmp)/'out';out.mkdir()
            with patch('emfm.evaluation.count_supported_programs.fitting.prepare_count_programs',return_value=({}, {}, {'converged':False})):
                with self.assertRaisesRegex(ValueError,'qualification'):
                    run_primary(tmp,item,{'biological_reference_pseudocount':{'kang':.5}},mode='cold',output=out,recorder=StageRecorder(sampler_factory=None))
            self.assertFalse((out/'timings.json').exists())

    def test_full_frozen_readout_dispatch_and_train_selected_view(self):
        from emfm.models.deconvolution_baselines import fit_ridge_path,fit_rbf_path,predict_ridge,predict_rbf
        x=np.array([[0.,1],[1,0],[2,1],[1,2]]);y=np.array([[.1,.9],[.9,.1],[.6,.4],[.4,.6]])
        linear=fit_ridge_path(x,y,[1])[0];rbf=fit_rbf_path(x,y,[1],[1])[0]
        views={'a':x[:2],'b':x[:2]+.1};models={'a':linear,'b':rbf}
        selections={'a':{'selected':{'kernel':'linear'}},'b':{'selected':{'kernel':'rbf'}},
            'native-inner-selected':{'selected_feature_space':'b'}}
        values=ridge_predictions(views,models,selections)
        np.testing.assert_array_equal(values['a'],predict_ridge(views['a'],linear))
        np.testing.assert_array_equal(values['b'],predict_rbf(views['b'],rbf))
        np.testing.assert_array_equal(values['native-inner-selected'],values['b'])

    def test_cli_requires_slurm_and_same_source(self):
        env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None)
        command=[sys.executable,'scripts/efficiency/pipeline_worker.py','--input','x','--item','x','--output','x',
            '--method','shared_count4','--expected-source','a'*40,'--mode','cold']
        r=subprocess.run(command,env=env,capture_output=True,encoding='utf-8',timeout=20)
        self.assertNotEqual(r.returncode,0);self.assertIn('Slurm and exact submitted source',r.stderr)


if __name__=='__main__':unittest.main()
