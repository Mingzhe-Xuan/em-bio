from pathlib import Path
import ast,json,os,subprocess,sys,tempfile,types,unittest
from unittest.mock import patch
import numpy as np
from emfm.data.download import sha256_file
from emfm.models.biological_fm.adapted_evaluation import MODELS,validate_adaptation

REPO=Path(__file__).resolve().parents[1]


def refresh(root,done):
    done['artifacts']={p.relative_to(root).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)}
                      for p in root.rglob('*') if p.is_file() and p.name!='completed.json'}
    (root/'completed.json').write_text(json.dumps(done));return sha256_file(root/'completed.json')


def fixture(root,model='state100m'):
    root.mkdir();stage=MODELS[model];index=[]
    views={'mean-last','mean-penultimate','concatenated-native-views'}
    if model=='geneformer-cancer104m':views|={'cls-last','cls-penultimate'}
    for dataset,n in [('kang',16),('baron',4)]:
        for i in range(n):
            name=dataset+'_'+str(i);folder=root/name;folder.mkdir()
            index.append({'dataset':dataset,'fold':str(i),'directory':name,'checkpoint_replay_verified':True})
            audit={'checkpoint_replay_verified':True,'evaluation_truth_loaded':False}
            if stage=='lora':
                audit.update(candidate_checkpoints=37,frozen_base_versions_unchanged=True,query_predictions_written=True,
                    checkpoint_replay_scope='outer-query',captured_token_replay_maximum_difference=0.)
                (folder/'adaptation.pt').write_bytes(b'tiny opaque checkpoint; real replay is tested separately')
            else:
                audit.update(actual_pseudo_samples_per_phase=1024,real_mixture_training_labels=0,native_views=sorted(views),candidate_checkpoints=6*len(views))
                for view in views:np.savez_compressed(folder/(view+'_head.npz'),weights=np.zeros((2,2)))
            (folder/'audit.json').write_text(json.dumps(audit));(folder/'selection.json').write_text('{}')
            np.savez_compressed(folder/'predictions.npz',sample_ids=[name+'-q'],**{'native-inner-selected':[[.2,.8]]})
    (root/'index.json').write_text(json.dumps(index))
    frozen=json.loads((REPO/'configs/deconvolution-biological-native-frozen-v1.json').read_text())['input_parent']
    native=json.loads((REPO/'configs/deconvolution-biological-native-frozen-producers-v1.json').read_text())[model]
    budget='native-proportion-adaptation-v2.json' if stage=='lora' else 'pseudomixture-readout-v1.json'
    done={'source_commit':'a'*40,'job_id':'tiny','complete':True,'model':model,'original_cases':20,
        'query_predictions_written':True,'native_loader_replay_verified':True,'checkpoint_replay_verified':True,
        'frozen_base_versions_unchanged':True,'evaluation_truth_loaded':False,'real_mixture_training_labels':0,
        'parents':{'prepared':frozen,'native':native},'protocol_sha256':sha256_file(REPO/('configs/deconvolution-biological-'+stage+'-v1.json')),
        'budget_sha256':sha256_file(REPO/'configs'/budget),'diagnostic_only':False,'checkpoint_replay_scope':'outer-query',
        'integration':{'synthetic_fixture':True}}
    sha=refresh(root,done);status=root.parent/'status.json';status.write_text(json.dumps({'exit_code':0,'source_commit':'a'*40,'job_id':'tiny'}))
    return done,status,sha


class BiologicalAdaptedEvaluationTests(unittest.TestCase):
    def test_all_four_full_adaptation_identities_and_complete20_case_artifacts(self):
        with tempfile.TemporaryDirectory() as d:
            for model in MODELS:
                root=Path(d)/model;done,status,sha=fixture(root,model)
                index,result=validate_adaptation(root,status,'a'*40,sha,model,REPO)
                self.assertEqual(len(index),20);self.assertEqual(result['model'],model)

    def test_diagnostic_nonblind_extra_label_or_frozen_protocol_cannot_substitute(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';done,status,sha=fixture(root)
            for key,value in [('original_cases',2),('diagnostic_only',True),('evaluation_truth_loaded',True),
                              ('real_mixture_training_labels',1),('query_predictions_written',False),
                              ('protocol_sha256',sha256_file(REPO/'configs/deconvolution-biological-native-frozen-v1.json'))]:
                changed={**done,key:value};sha=refresh(root,changed)
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'adapted producer'):
                    validate_adaptation(root,status,'a'*40,sha,'state100m',REPO)

    def test_each_lora_case_requires37_choices_and_outer_checkpoint_replay(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';done,status,sha=fixture(root);p=root/'kang_0/audit.json';original=json.loads(p.read_text())
            for key,value in [('candidate_checkpoints',36),('checkpoint_replay_scope','inner-validation-only'),
                              ('captured_token_replay_maximum_difference',.001),('frozen_base_versions_unchanged',False)]:
                p.write_text(json.dumps({**original,key:value}));sha=refresh(root,done)
                with self.subTest(key=key),self.assertRaisesRegex(ValueError,'original37'):validate_adaptation(root,status,'a'*40,sha,'state100m',REPO)

    def test_pseudo_case_requires_complete1024_samples_and_all_native_fixed_heads(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';done,status,sha=fixture(root,'geneformer-v1');p=root/'kang_0/audit.json';original=json.loads(p.read_text())
            p.write_text(json.dumps({**original,'actual_pseudo_samples_per_phase':1023}));sha=refresh(root,done)
            with self.assertRaisesRegex(ValueError,'original1024'):validate_adaptation(root,status,'a'*40,sha,'geneformer-v1',REPO)
            p.write_text(json.dumps(original));(root/'kang_0/concatenated-native-views_head.npz').unlink();sha=refresh(root,done)
            with self.assertRaisesRegex(ValueError,'original1024'):validate_adaptation(root,status,'a'*40,sha,'geneformer-v1',REPO)

    def test_artifact_damage_or_successful_case_subset_cannot_be_adopted(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'run';done,status,sha=fixture(root);p=root/'kang_0/predictions.npz';p.write_bytes(p.read_bytes()+b'bad')
            with self.assertRaisesRegex(ValueError,'artifact SHA'):validate_adaptation(root,status,'a'*40,sha,'state100m',REPO)
            q=root/'index.json';q.write_text(json.dumps(json.loads(q.read_text())[:-1]));sha=refresh(root,done)
            with self.assertRaisesRegex(ValueError,'original20'):validate_adaptation(root,status,'a'*40,sha,'state100m',REPO)

    def test_actual_scorer_reservation_uses_required_persistent_allocator_budget(self):
        import test_persistent_workspace as existing
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        script=REPO/'scripts/biological_fm/score_adapted.py';calls=[n for n in ast.walk(ast.parse(script.read_text())) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='persistent_task_output'];self.assertEqual(len(calls),1)
        kwargs={k.arg:eval(compile(ast.Expression(k.value),str(script),'eval'),{'__builtins__':{}},{}) for k in calls[0].keywords}
        case=existing.PersistentWorkspaceTests('test_exact_owned_root_actual_filesystem_budget_and_exclusive_output');case.setUp()
        try:
            with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)):
                out,r=persistent_task_output(case.repo,case.root,'tiny-adapted-scoring','one',**kwargs)
            self.assertTrue(out.is_dir());self.assertGreaterEqual(r['scratch_bytes'],64*2**20)
        finally:case.doCleanups()

    def test_cli_guard_precedes_fitting_producer_and_truth_reads(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);args=[sys.executable,str(REPO/'scripts/biological_fm/score_adapted.py')]
        for k in ['producers','runs-root','original-input','original-status','storage-root','run-id','expected-source']:args.extend(['--'+k,'absent'])
        p=subprocess.run(args,env=env,capture_output=True,encoding='utf-8');self.assertNotEqual(p.returncode,0)
        self.assertIn('requires Slurm',p.stderr);self.assertNotIn('FileNotFoundError',p.stderr)


if __name__=='__main__':unittest.main()
