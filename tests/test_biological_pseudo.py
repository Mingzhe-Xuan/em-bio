from copy import deepcopy
from pathlib import Path
import ast,hashlib,json,os,subprocess,sys,tempfile,types,unittest
from unittest.mock import patch
import numpy as np
from scipy import sparse
from emfm.models.biological_fm.pseudo import check_budget,fit_pseudo_case,synthesize
from emfm.models.synthetic_readout import predict_synthetic_head
import test_biological_native_frozen as tiny

REPO=Path(__file__).resolve().parents[1]


class Encoder:
    def __init__(self,gate=True):self.gate=gate;self.calls=[]
    @staticmethod
    def features(x):
        x=np.asarray(sparse.csr_matrix(x).toarray(),float);a=np.log1p(x);b=x/x.sum(1,keepdims=True)
        return {'mean-last':a,'mean-penultimate':b,'concatenated-native-views':np.c_[a,b]}
    def encode(self,counts,genes,ids):
        self.calls.append((counts.copy(),list(ids)))
        return self.features(counts),{}, {'sample_ids':list(ids),'native_loader_gate':
            {'independent_author_loader_replay':self.gate,'same_tokens':self.gate}}


def fixture():
    task,counts=tiny.task();encoder=Encoder();views=encoder.features(counts)
    plan={'synthesis':{'samples':12,'pure_per_component':1,'dirichlet_alphas':[.2,1.],'seed':0,'minimum_references_per_component':2},
          'head':{'hidden_widths':[4,8],'learning_rates':[.01],'steps':[1,2],'batch_size':4,
                  'weight_decay':.0001,'gradient_clip':1.,'seed':0}}
    return task,counts,encoder,views,plan


class BiologicalPseudoTests(unittest.TestCase):
    def test_original_budget_and_committed_source_pins(self):
        plan=json.loads((REPO/'configs/pseudomixture-readout-v1.json').read_text());check_budget(plan)
        for section,key,value in [('synthesis','samples',12),('synthesis','minimum_references_per_component',1),
                                  ('head','steps',[1,2]),('head','hidden_widths',[4,8])]:
            changed=deepcopy(plan);changed[section][key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'original1024'):check_budget(changed)
        wrapper=json.loads((REPO/'configs/deconvolution-biological-pseudo-v1.json').read_text())
        for name,sha in wrapper['pinned_files'].items():self.assertEqual(hashlib.sha256(subprocess.check_output(['git','show','HEAD:'+name])).hexdigest(),sha)

    def test_full_source_roles_all_fixed_heads_and_independent_checkpoint_replay(self):
        task,counts,encoder,views,plan=fixture()
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d);selection,audit=fit_pseudo_case(encoder,counts,task,views,plan,folder,2,device='cpu')
            self.assertEqual(audit['candidate_checkpoints'],12);self.assertTrue(audit['checkpoint_replay_verified'])
            self.assertEqual(audit['real_mixture_training_labels'],0);self.assertFalse(audit['evaluation_truth_loaded'])
            for stem,allowed in [('inner',task['inner_training']),('final',task['final_training'])]:
                with np.load(folder/(stem+'_recipes.npz'),allow_pickle=False) as z:
                    self.assertEqual(z['read_fractions'].shape,(12,2))
                    self.assertEqual(set(z['reference_ids']),set(task['sample_ids'][allowed]))
                    self.assertTrue(set(z['source_reference_ids'].ravel())<=set(task['sample_ids'][allowed]))
            with np.load(folder/'predictions.npz',allow_pickle=False) as prediction:
                self.assertEqual(set(prediction.files),set(views)|{'native-inner-selected','sample_ids'})
                self.assertNotIn('truth',prediction.files)
                for view in views:
                    with np.load(folder/(view+'_head.npz'),allow_pickle=False) as z:model={k:z[k] for k in z.files}
                    np.testing.assert_allclose(predict_synthetic_head(views[view][task['evaluation']],model),prediction[view],atol=1e-6,rtol=1e-6)
                    with np.load(folder/'final_features.npz',allow_pickle=False) as z:
                        np.testing.assert_allclose(model['feature_mean'],z[view].mean(0),atol=1e-10,rtol=1e-10)

    def test_changed_original_query_counts_and_views_do_not_change_synthesis_selection_or_weights(self):
        task,counts,encoder,views,plan=fixture();changed=counts.toarray();changed[-1]=[100000,1,1];changed=sparse.csr_matrix(changed)
        other=Encoder();changed_views=other.features(changed)
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b';a.mkdir();b.mkdir()
            sa,_=fit_pseudo_case(encoder,counts,task,views,plan,a,3,device='cpu')
            sb,_=fit_pseudo_case(other,changed,task,changed_views,plan,b,3,device='cpu');self.assertEqual(sa,sb)
            for stem in ['inner','final']:
                self.assertEqual(json.loads((a/(stem+'_synthesis.json')).read_text())['generated_count_sha256'],
                                 json.loads((b/(stem+'_synthesis.json')).read_text())['generated_count_sha256'])
                with np.load(a/(stem+'_recipes.npz'),allow_pickle=False) as x,np.load(b/(stem+'_recipes.npz'),allow_pickle=False) as y:
                    for key in x.files:np.testing.assert_array_equal(x[key],y[key])
            for view in views:
                with np.load(a/(view+'_head.npz'),allow_pickle=False) as x,np.load(b/(view+'_head.npz'),allow_pickle=False) as y:
                    for key in x.files:np.testing.assert_array_equal(x[key],y[key])

    def test_missing_native_author_gate_stops_before_any_head_training(self):
        task,counts,_,views,plan=fixture();encoder=Encoder(gate=False)
        with tempfile.TemporaryDirectory() as d,patch('emfm.models.biological_fm.pseudo.fit_synthetic_heads') as train:
            with self.assertRaisesRegex(ValueError,'author-loader replay'):fit_pseudo_case(encoder,counts,task,views,plan,Path(d),0,device='cpu')
            train.assert_not_called();self.assertEqual(list(Path(d).iterdir()),[])

    def test_changed_query_targets_and_forbidden_references_rejected(self):
        task,counts,encoder,views,plan=fixture();changed={k:v.copy() for k,v in task.items()};changed['labels'][-1]=[.2,.8]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'NaN query'):fit_pseudo_case(encoder,counts,changed,views,plan,Path(d),0,device='cpu')
            with self.assertRaisesRegex(ValueError,'disjoint'):
                synthesize(encoder,counts,task,views,task['final_training'],task['inner_validation'],plan['synthesis'],Path(d),'inner')

    def test_real_cli_guard_precedes_any_native_input_or_model_read(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);script=REPO/'scripts/biological_fm/pseudo.py'
        args=[sys.executable,str(script)]
        for name in ['input','input-status','native-root','storage-root','model','run-id','expected-source']:args.extend(['--'+name,'absent'])
        p=subprocess.run(args,env=env,capture_output=True,encoding='utf-8');self.assertNotEqual(p.returncode,0)
        self.assertIn('require Slurm',p.stderr);self.assertNotIn('FileNotFoundError',p.stderr)

    def test_actual_controller_reservation_obeys_persistent_allocator(self):
        import test_persistent_workspace as existing
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        script=REPO/'scripts/biological_fm/pseudo.py';calls=[n for n in ast.walk(ast.parse(script.read_text())) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='persistent_task_output'];self.assertEqual(len(calls),1)
        kwargs={k.arg:eval(compile(ast.Expression(k.value),str(script),'eval'),{'__builtins__':{}},{}) for k in calls[0].keywords}
        case=existing.PersistentWorkspaceTests('test_exact_owned_root_actual_filesystem_budget_and_exclusive_output');case.setUp()
        try:
            with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)):
                out,r=persistent_task_output(case.repo,case.root,'tiny-pseudo','one',**kwargs)
            self.assertTrue(out.is_dir());self.assertGreaterEqual(r['scratch_bytes'],64*2**20)
        finally:case.doCleanups()


if __name__=='__main__':unittest.main()
