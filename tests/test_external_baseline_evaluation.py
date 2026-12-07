from pathlib import Path
import json
import shutil
import tempfile
import unittest
import os,subprocess,sys,hashlib
import numpy as np
from scipy import sparse
from emfm.evaluation.external_baselines.providers import Provider
from emfm.evaluation.external_baselines.study import calibrated_prediction,summarize,run
from emfm.data.external_baselines.inputs import assemble,save_folds
from emfm.evaluation.external_baselines.io import validated_bundle


class ExternalEvaluationTest(unittest.TestCase):
    def test_original_native_calibration_balances_compositions_and_excludes_query_truth(self):
        labels=np.array([[.2,.8],[.2,.8],[.7,.3]])
        yields=np.array([2.,1.]);raw=labels*yields;raw/=raw.sum(axis=1,keepdims=True)
        query=np.array([.4,.6])*yields;query/=query.sum()
        q=np.vstack([raw,query])
        prediction,gain=calibrated_prediction('gse220605',q,labels,['a','a','b'])
        np.testing.assert_allclose(prediction,[[.4,.6]],atol=1e-12)
        canonical=[json.dumps(row.tolist(),separators=(',',':')) for row in labels]
        other,_=calibrated_prediction('gse220605',q,labels,canonical)
        np.testing.assert_allclose(other,prediction,atol=1e-12)
        no_labels,_=calibrated_prediction('kang',q,np.empty((0,2)),[])
        np.testing.assert_array_equal(no_labels,q)

    def test_failed_fold_keeps_full_denominator_and_no_partial_mean(self):
        rows=[{'dataset':'kang','qualified':True,'MSE':.1},{'dataset':'kang','qualified':False,'MSE':None}]
        answer=summarize(rows,{'kang':2},'external')
        self.assertEqual(answer[0]['qualified_folds'],1);self.assertIsNone(answer[0]['RMSE'])
        with self.assertRaises(ValueError):summarize(rows,{'kang':3},'external')

    def test_all_original_folds_no_eval_truth_in_provider_predictions(self):
        class TinyProvider:
            method='tiny';seed=1
            def infer(self,x,profile,source,types,seed):
                return x/x.sum(axis=1,keepdims=True),np.ones(len(x),bool),{},0.
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);input_dir=root/'inputs';input_dir.mkdir();folds=[]
            for dataset,n in [('kang',16),('baron',4),('cellbench',8),('gse220605',6)]:
                for j in range(n):
                    calibration=[] if dataset in ['kang','baron'] else [[.5,.5]]
                    queries=np.array([[8.,2.]]) if not calibration else np.array([[5.,5.],[8.,2.]])
                    ids=['q'] if not calibration else ['cal','q']
                    folds.append(assemble(dataset,str(j),[[sparse.csr_matrix([[5,1]])],[sparse.csr_matrix([[1,5]])]],
                        [['s1'],['s1']],['g1','g2'],['a','b'],queries,ids,calibration,[[.6,.4]],['q'],
                        pseudocount=.5,source_unit='tiny',target='RNA'))
            index=save_folds(folds,input_dir)
            a=root/'a';a.mkdir();s=run(input_dir,index,TinyProvider(),a,['kang','baron','cellbench','gse220605'])
            self.assertEqual([v['folds'] for v in s['metrics']],[16,4,8,6])
            q1=np.load(a/'kang_0-predictions.npz')['prediction'].copy()
            p=input_dir/'kang_0/evaluation.npz';np.savez_compressed(p,truth=[[.1,.9]],groups=['q'])
            b=root/'b';b.mkdir();run(input_dir,index,TinyProvider(),b,['kang','baron','cellbench','gse220605'])
            np.testing.assert_array_equal(q1,np.load(b/'kang_0-predictions.npz')['prediction'])

    def test_unedited_author_epic_tiny(self):
        rscript=shutil.which('Rscript') or 'C:/Program Files/R/R-4.5.2/bin/Rscript.exe'
        if not Path(rscript).is_file():self.skipTest('Local base R unavailable; real execution still required in Slurm')
        source=sparse.csr_matrix([[8,2,1],[16,4,2],[1,2,9],[2,4,18]])
        types=np.array([0,0,1,1]);profile=np.array([[8,1],[2,2],[1,9]],float);profile/=profile.sum(axis=0)
        x=(profile@np.array([.25,.75]))[None]*10000
        for method in ['epic','epic-variance']:
            provider=Provider(method,'cache/external-baselines/author-sources','unused',rscript)
            q,eligible,detail,seconds=provider.infer(x,profile,source,types,1)
            self.assertTrue(eligible.all(),detail)
            np.testing.assert_allclose(q,[[.25,.75]],atol=2e-3)
            self.assertGreaterEqual(seconds,0.)

    def test_bundle_full_hash_guard_rejects_changed_file_before_array_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);index=[{'dataset':d} for d,n in [('kang',16),('baron',4),('cellbench',8),('gse220605',6)] for _ in range(n)]
            (root/'folds.json').write_text(json.dumps(index))
            (root/'config.json').write_text(json.dumps({'source_commit':'source','protocol_sha256':'protocol'}))
            (root/'array.bin').write_bytes(b'opaque array bytes')
            artifacts={p.name:{'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in root.iterdir()}
            done={'complete':True,'job_id':'1','source_commit':'source','protocol_sha256':'protocol','artifacts':artifacts}
            (root/'completed.json').write_text(json.dumps(done));signature=hashlib.sha256((root/'completed.json').read_bytes()).hexdigest()
            (root/'status.json').write_text(json.dumps({'exit_code':0,'job_id':'1','source_commit':'source'}))
            validated_bundle(root,root/'status.json','source',signature)
            (root/'array.bin').write_bytes(b'changed')
            with self.assertRaises(ValueError):validated_bundle(root,root/'status.json','source',signature)

    def test_run_guard_precedes_real_bundle_read(self):
        args=[sys.executable,'scripts/external_baselines/run.py','--method','epic']
        for name in ['input','input-status','source-cache','archive-cache','rscript','storage-root',
                     'input-source','input-manifest-sha256','run-id','expected-source']:
            args+=['--'+name,'missing']
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        r=subprocess.run(args,capture_output=True,text=True,env=env)
        self.assertNotEqual(r.returncode,0);self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)


if __name__=='__main__':unittest.main()
