import json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from scipy import sparse
from emfm.evaluation.efficiency.statistical import run_provider
from emfm.evaluation.efficiency.telemetry import StageRecorder


def fixture(root):
    source=sparse.csr_matrix([[1,2,3],[2,4,6],[3,2,1],[6,4,2]])
    types=np.array([0,0,1,1]);pool=np.column_stack([np.asarray(source[types==k].sum(axis=0)).ravel()+.5 for k in range(2)]);pool/=pool.sum(axis=0)
    folder=root/'kang_0';folder.mkdir();sparse.save_npz(folder/'source-counts.npz',source)
    np.savez_compressed(folder/'input.npz',queries=np.array([[10,20,30]]),pooled_profile=pool,calibration_labels=np.empty((0,2)),
        source_types=types,source_groups=np.array(['a','b','a','b']),gene_ids=np.array(['g1','g2','g3']))
    return {'directory':'kang_0','dataset':'kang','fold':'d0|ctrl','genes':3,'source_measurements':4,
        'components':['a','b'],'query_ids':['d0|ctrl'],'pseudocount':.5,'calibration_rows':0,'evaluation_rows':1}


class EfficiencyStatisticalTests(unittest.TestCase):
    def test_warm_means_five_real_native_recomputations_plus_separate_warmup_without_truth(self):
        calls=[]
        class Provider:
            seed=20261208;batch_dependent=True
            def infer(self,x,pool,source,types,seed,metadata):
                selftest='truth' not in metadata and x.shape==(1,3) and source.shape==(4,3)
                if not selftest:raise AssertionError('Changed workload or truth leaked')
                calls.append(x.copy());return np.array([[.3,.7]]),np.array([True]),{'synthetic':True},0.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);item=fixture(root);out=root/'out';out.mkdir()
            result=run_provider(root,item,'synthetic',lambda _:Provider(),mode='warm',output=out,
                recorder=StageRecorder(sampler_factory=None))
            self.assertFalse((root/'kang_0/evaluation.npz').exists())
            with np.load(out/'outputs.npz',allow_pickle=False) as z:self.assertEqual(len(z.files),13)
        self.assertEqual(len(calls),6);self.assertEqual(result['calls'][0]['label'],'warmup_query')
        self.assertTrue(all(r['new_native_inference_called'] and not r['answer_cache_used'] for r in result['calls']))
        self.assertEqual(len(result['stages']),13);self.assertFalse(result['query_truth_loaded'])

    def test_cold_uses_exactly_one_full_call_and_retains_ineligible_status(self):
        calls=[]
        class Provider:
            seed=20261208;batch_dependent=False
            def infer(self,*args):calls.append(args);return np.array([[.3,.7]]),np.array([False]),{},0.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);item=fixture(root);out=root/'out';out.mkdir()
            result=run_provider(root,item,'synthetic',lambda _:Provider(),mode='cold',output=out,recorder=StageRecorder(sampler_factory=None))
        self.assertEqual(len(calls),1);self.assertFalse(result['calls'][0]['qualified'])
        self.assertEqual(result['calls'][0]['source_queries'],1)

    def test_missing_original_rows_or_changed_source_profile_rejected_before_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);item=fixture(root);out=root/'out';out.mkdir();item['evaluation_rows']=2
            with self.assertRaises(ValueError):run_provider(root,item,'unused',lambda _:None,mode='cold',output=out,recorder=StageRecorder(sampler_factory=None))

    def test_technical_native_call_retains_all_calibration_and_query_rows_without_evaluation_truth(self):
        seen=[]
        class Provider:
            seed=20261208;batch_dependent=True
            def infer(self,x,pool,source,types,seed,metadata):
                seen.append(x.copy());return np.array([[.1,.9],[.6,.4],[.3,.7],[.7,.3]]),np.ones(4,bool),{},0.
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);item=fixture(root);item.update(dataset='cellbench',fold='p_heldpg_1',
                calibration_rows=2,evaluation_rows=2,query_ids=['cal1','cal2','q1','q2'])
            path=root/'kang_0/input.npz'
            with np.load(path,allow_pickle=False) as z:data={k:z[k].copy() for k in z.files}
            data['queries']=np.tile(data['queries'],(4,1));data['calibration_labels']=np.array([[.2,.8],[.2,.8]])
            np.savez_compressed(path,**data);out=root/'out';out.mkdir()
            result=run_provider(root,item,'synthetic',lambda _:Provider(),mode='cold',output=out,recorder=StageRecorder(sampler_factory=None))
            with np.load(out/'outputs.npz',allow_pickle=False) as z:
                self.assertEqual(z['cold_query_prediction'].shape,(2,2));self.assertEqual(z['sample_ids'].tolist(),['q1','q2'])
                self.assertFalse(np.allclose(z['cold_query_prediction'],z['cold_query_raw'][2:]))
                self.assertTrue(np.allclose(z['cold_query_prediction'].sum(axis=1),1))
        self.assertEqual(seen[0].shape,(4,3));self.assertEqual(result['calls'][0]['calibration_rows'],2)

    def test_slurm_source_guard_precedes_actual_provider_imports(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        args=[sys.executable,'scripts/efficiency/statistical_worker.py','--mode','cold','--method','unused','--expected-source','a'*40]
        for key in ['input','item','source-cache','archive-cache','rscript','output']:args+=['--'+key,'absent']
        result=subprocess.run(args,env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(result.returncode,0);self.assertIn('requires Slurm',result.stderr)


if __name__=='__main__':unittest.main()
