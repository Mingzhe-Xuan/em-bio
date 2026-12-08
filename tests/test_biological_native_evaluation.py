import ast,os,subprocess,sys,tempfile,unittest,types
from pathlib import Path
import numpy as np
from emfm.models.biological_fm.evaluation import score_original_cases
from emfm.data.download import sha256_file


def fixture(root):
    original=[];encoded=[];pred=root/'pred';truth=root/'truth';pred.mkdir();truth.mkdir()
    for d,n in [('kang',16),('baron',4)]:
        for i in range(n):
            name=d+'_'+str(i);(pred/name).mkdir();(truth/name).mkdir()
            original.append({'dataset':d,'fold':str(i),'directory':name,'query_ids':[name+'-q'],
                'components':['a','b'],'calibration_rows':0,'evaluation_rows':1,'source_unit':'donor','target':'panel RNA'})
            encoded.append({'dataset':d,'fold':str(i),'directory':name,'checkpoint_replay_verified':True})
            np.savez_compressed(pred/name/'predictions.npz',sample_ids=np.array([name+'-q']),
                **{'native-inner-selected':np.array([[.25,.75]]),'concatenated-native-views':np.array([[.4,.6]])})
            np.savez_compressed(truth/name/'evaluation.npz',truth=np.array([[.2,.8]]),groups=np.array(['q']))
    return original,encoded,pred,truth


class BiologicalNativeEvaluationTests(unittest.TestCase):
    def test_every_original_case_macro_units_and_readonly_scores(self):
        with tempfile.TemporaryDirectory() as d:
            original,encoded,pred,truth=fixture(Path(d));paths=list(pred.rglob('*.npz'))+list(truth.rglob('*.npz'))
            hashes={p:sha256_file(p) for p in paths}
            rows,metrics=score_original_cases(original,encoded,pred,truth,'geneformer-v1')
            self.assertEqual(len(rows),40);self.assertEqual(len(metrics),4)
            for m in metrics:
                self.assertEqual(m['folds'],16 if m['dataset']=='kang' else 4)
                self.assertEqual(m['qualified_folds'],m['folds'])
                self.assertAlmostEqual(m['RMSE'],.05 if m['method'].endswith('native-inner-selected') else .2)
            self.assertEqual(hashes,{p:sha256_file(p) for p in paths})

    def test_exact_query_identity_checked_before_truth_is_opened(self):
        with tempfile.TemporaryDirectory() as d:
            original,encoded,pred,truth=fixture(Path(d));p=pred/'kang_0/predictions.npz'
            np.savez_compressed(p,sample_ids=['wrong'],**{'native-inner-selected':[[.2,.8]]})
            (truth/'kang_0/evaluation.npz').unlink()
            with self.assertRaisesRegex(ValueError,'query ID'):score_original_cases(original,encoded,pred,truth,'geneformer-v1')

    def test_invalid_simplex_or_shape_rejected_before_truth(self):
        with tempfile.TemporaryDirectory() as d:
            original,encoded,pred,truth=fixture(Path(d));(truth/'kang_0/evaluation.npz').unlink()
            for values in [[[1.,1.]],[[np.nan,1]],[[.5,.3,.2]]]:
                np.savez_compressed(pred/'kang_0/predictions.npz',sample_ids=['kang_0-q'],**{'native-inner-selected':values})
                with self.subTest(values=values),self.assertRaisesRegex(ValueError,'simplex'):
                    score_original_cases(original,encoded,pred,truth,'geneformer-v1')

    def test_missing_or_duplicate_cases_are_never_successful_subset_means(self):
        with tempfile.TemporaryDirectory() as d:
            original,encoded,pred,truth=fixture(Path(d))
            for cases in [encoded[:-1],[*encoded[:-1],encoded[0]]]:
                with self.assertRaisesRegex(ValueError,'complete original20'):score_original_cases(original,cases,pred,truth,'geneformer-v1')

    def test_every_fixed_readout_and_checkpoint_required_on_every_case(self):
        with tempfile.TemporaryDirectory() as d:
            original,encoded,pred,truth=fixture(Path(d))
            np.savez_compressed(pred/'kang_1/predictions.npz',sample_ids=['kang_1-q'],**{'native-inner-selected':[[.2,.8]]})
            with self.assertRaisesRegex(ValueError,'Every fixed'):score_original_cases(original,encoded,pred,truth,'geneformer-v1')
            encoded[0]['checkpoint_replay_verified']=False
            with self.assertRaisesRegex(ValueError,'replayed checkpoint'):score_original_cases(original,encoded,pred,truth,'geneformer-v1')

    def test_real_cli_guard_precedes_producer_and_truth_reads(self):
        script=Path(__file__).resolve().parents[1]/'scripts/biological_fm/score_frozen.py';env=os.environ.copy();env.pop('SLURM_JOB_ID',None)
        args=[sys.executable,str(script)]
        for key in ['producers','runs-root','original-input','original-status','storage-root','run-id','expected-source']:args.extend(['--'+key,'absent'])
        r=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(r.returncode,0)
        self.assertIn('requires Slurm',r.stderr);self.assertNotIn('FileNotFoundError',r.stderr)

    def test_actual_evaluator_reservation_obeys_owned_workspace_contract(self):
        from unittest.mock import patch
        import test_persistent_workspace as existing
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        script=Path(__file__).resolve().parents[1]/'scripts/biological_fm/score_frozen.py'
        calls=[n for n in ast.walk(ast.parse(script.read_text())) if isinstance(n,ast.Call)
               and isinstance(n.func,ast.Name) and n.func.id=='persistent_task_output']
        self.assertEqual(len(calls),1)
        kwargs={k.arg:eval(compile(ast.Expression(k.value),str(script),'eval'),{'__builtins__':{}},{}) for k in calls[0].keywords}
        fixture=existing.PersistentWorkspaceTests('test_exact_owned_root_actual_filesystem_budget_and_exclusive_output')
        fixture.setUp()
        try:
            with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)):
                output,record=persistent_task_output(fixture.repo,fixture.root,'tiny-evaluation','tiny',**kwargs)
            self.assertTrue(output.is_dir());self.assertGreaterEqual(record['scratch_bytes'],64*2**20)
        finally:fixture.doCleanups()


if __name__=='__main__':unittest.main()
