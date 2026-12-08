from copy import deepcopy
import ast,json,os,subprocess,sys,tempfile,types,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from torch import nn
from emfm.models.biological_fm.lora import fit_lora_case,check_budget
from emfm.models.state_token_adaptation import native_token_embeddings
from emfm.models.lowrank_adaptation import install_state_lowrank,adapter_record,restore_adapters,frozen_parameter_versions
from emfm.models.proportion_adaptation import NativeFractionReadout,predict_fraction_readout
from emfm.data.biological_fm.native import diagnostic_entries,load_native_case,load_native_context
from emfm.data.download import sha256_file
import test_biological_native_frozen as tiny

REPO=Path(__file__).resolve().parents[1]


class Block(nn.Module):
    def __init__(self):
        super().__init__();self.qkv_proj=nn.Linear(8,24);self.out_proj=nn.Linear(8,8)
        self.linear1=nn.Linear(8,16);self.linear2=nn.Linear(16,8)
    def forward(self,x):return x+self.out_proj(self.qkv_proj(x)[:,:8])+self.linear2(torch.tanh(self.linear1(x)))


class TinyState(nn.Module):
    def __init__(self):
        super().__init__();self.pe_embedding=nn.Embedding(16,8);self.encoder=nn.Sequential(nn.Linear(8,8))
        self.transformer_encoder=nn.Module();self.transformer_encoder.layers=nn.ModuleList([Block()])
        self.decoder=nn.Sequential(nn.Identity(),nn.Linear(8,8));self.dataset_embedder=nn.Linear(8,2)
    def _compute_embedding_for_batch(self,batch):
        x=(self.pe_embedding(batch[0])*batch[7].unsqueeze(-1)).sum(1)
        x=self.decoder(self.transformer_encoder.layers[0](self.encoder(x)))
        return None,None,None,x,x


def fixture():
    torch.manual_seed(17);model=TinyState().eval().requires_grad_(False);task,_=tiny.task()
    tokens={'token_ids':torch.tensor([[0,1+i,8+i] for i in range(7)]),
            'weights':torch.tensor([[0.,.4,.6]]*7),'masks':torch.zeros((7,3),dtype=torch.bool)}
    with torch.no_grad():features=native_token_embeddings(model,**tokens).numpy()
    install_state_lowrank(model,2,2);initial=adapter_record(model)
    plan={'ridge_alphas':[.1,1.],'adapter_learning_rates':[.001,.01],'head_learning_rates':[.01],
        'steps':[1,2],'batch_size':2,'seed':0,'head_learning_rate':.01,'weight_decay':1e-4,
        'gradient_clip':1.,'training_objective':'unprojected-mse'}
    return model,initial,features,tokens,task,plan


class BiologicalLoRATests(unittest.TestCase):
    def test_original_budget_kept_and_not_replaced_by_the_tiny_fixture_budget(self):
        original=json.loads((REPO/'configs/native-proportion-adaptation-v2.json').read_text());check_budget(original)
        for key,value in [('rank',2),('steps',[1,2]),('head_learning_rates',[.01]),('training_objective','projected-mse')]:
            changed=deepcopy(original);changed[key]=value
            with self.subTest(key=key),self.assertRaisesRegex(ValueError,'original native'):check_budget(changed)
        plan=json.loads((REPO/'configs/deconvolution-biological-lora-v1.json').read_text())
        for name,sha in plan['pinned_files'].items():
            actual=subprocess.check_output(['git','show','HEAD:'+name]);import hashlib
            self.assertEqual(hashlib.sha256(actual).hexdigest(),sha)

    def test_full_refit_reset_frozen_base_and_independent_saved_checkpoint_replay(self):
        model,initial,features,tokens,task,plan=fixture();versions=frozen_parameter_versions(model)
        before={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);a=root/'a';b=root/'b';a.mkdir();b.mkdir()
            sa,aa=fit_lora_case(model,initial,features,tokens,task,plan,a,0)
            sb,ab=fit_lora_case(model,initial,features,tokens,task,plan,b,0)
            self.assertEqual(sa,sb);self.assertEqual(aa['candidate_checkpoints'],5);self.assertTrue(aa['checkpoint_replay_verified'])
            self.assertEqual(frozen_parameter_versions(model),versions)
            for n,p in model.named_parameters():
                if n in before:torch.testing.assert_close(p,before[n],atol=0,rtol=0);self.assertIsNone(p.grad)
            checkpoint=torch.load(a/'adaptation.pt',weights_only=True)
            ridge={'coefficients':checkpoint['head']['weight'].numpy().T,'target_mean':checkpoint['head']['bias'].numpy(),
                   'feature_mean':checkpoint['feature_mean'].numpy(),'feature_scale':checkpoint['feature_scale'].numpy()}
            head=NativeFractionReadout(model,ridge);restore_adapters(model,checkpoint['adapters'])
            actual=predict_fraction_readout(head,tokens,task['evaluation'],2)
            with np.load(a/'predictions.npz',allow_pickle=False) as z:
                np.testing.assert_allclose(actual,z['native-inner-selected'],atol=1e-5,rtol=1e-5)
                self.assertNotIn('truth',z.files)
            with np.load(a/'predictions.npz',allow_pickle=False) as x,np.load(b/'predictions.npz',allow_pickle=False) as y:
                np.testing.assert_array_equal(x['native-inner-selected'],y['native-inner-selected'])

    def test_unlabeled_query_changes_do_not_change_training_or_selection(self):
        model,initial,features,tokens,task,plan=fixture()
        other={k:v.clone() for k,v in tokens.items()};other['weights'][-1]=torch.tensor([0.,.9,.1])
        with torch.no_grad():changed=native_token_embeddings(model,**other).numpy()
        with tempfile.TemporaryDirectory() as d:
            a=Path(d)/'a';b=Path(d)/'b';a.mkdir();b.mkdir()
            sa,_=fit_lora_case(model,initial,features,tokens,task,plan,a,3)
            sb,_=fit_lora_case(model,initial,changed,other,task,plan,b,3)
            self.assertEqual(sa,sb)
            x=torch.load(a/'adaptation.pt',weights_only=True);y=torch.load(b/'adaptation.pt',weights_only=True)
            for section in ['head']:
                for k in x[section]:torch.testing.assert_close(x[section][k],y[section][k],atol=0,rtol=0)
            for k in x['adapters']['weights']:torch.testing.assert_close(x['adapters']['weights'][k],y['adapters']['weights'][k],atol=0,rtol=0)

    def test_diagnostic_has_no_final_refit_or_query_prediction(self):
        import emfm.models.biological_fm.lora as module
        model,initial,features,tokens,task,plan=fixture();predict=module.predict_fraction_readout;ridge=module.fit_ridge_path
        def safe_predict(head,values,rows,batch):
            self.assertFalse(set(rows)&set(task['evaluation']));return predict(head,values,rows,batch)
        def safe_fit(x,y,alphas):
            self.assertEqual(len(x),len(task['inner_training']));return ridge(x,y,alphas)
        with tempfile.TemporaryDirectory() as d,patch.object(module,'predict_fraction_readout',side_effect=safe_predict),patch.object(module,'fit_ridge_path',side_effect=safe_fit):
            _,audit=fit_lora_case(model,initial,features,tokens,task,plan,Path(d),0,inner_only=True)
            self.assertFalse(audit['query_predictions_written']);self.assertFalse((Path(d)/'predictions.npz').exists())
            self.assertFalse((Path(d)/'adaptation.pt').exists())
            self.assertTrue((Path(d)/'inner-adaptation.pt').is_file());self.assertTrue(audit['checkpoint_replay_verified'])
            self.assertEqual(audit['checkpoint_replay_scope'],'inner-validation-only')

    def test_changed_query_labels_and_wrong_native_replay_rejected_before_fitting(self):
        model,initial,features,tokens,task,plan=fixture()
        changed={k:v.copy() for k,v in task.items()};changed['labels'][-1]=[.2,.8]
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'NaN query'):fit_lora_case(model,initial,features,tokens,changed,plan,Path(d),0)
            bad=features.copy();bad[0,0]+=1
            with self.assertRaises(AssertionError):fit_lora_case(model,initial,bad,tokens,task,plan,Path(d),0)
            self.assertEqual(list(Path(d).iterdir()),[])

    def test_diagnostic_retains_original_case_positions_and_first_case_per_dataset(self):
        index=[{'dataset':'kang','directory':'k0'},{'dataset':'kang','directory':'k1'},
               {'dataset':'baron','directory':'b0'},{'dataset':'baron','directory':'b1'}]
        self.assertEqual(diagnostic_entries(index),[(0,index[0]),(2,index[2])])
        with self.assertRaises(ValueError):diagnostic_entries(index[:2])

    def test_real_cli_source_and_diagnostic_gates_precede_data_reads(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);script=REPO/'scripts/biological_fm/lora.py'
        args=[sys.executable,str(script)]
        for key in ['input','input-status','native-root','storage-root','model','run-id','expected-source']:args.extend(['--'+key,'absent'])
        p=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('requires Slurm',p.stderr)
        env.update(SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='absent')
        p=subprocess.run(args,env=env,capture_output=True,text=True);self.assertNotEqual(p.returncode,0);self.assertIn('successful two-case diagnostic',p.stderr)
        self.assertNotIn('FileNotFoundError',p.stderr)

    def test_actual_controller_reservation_obeys_persistent_allocator(self):
        import test_persistent_workspace as existing
        from emfm.infrastructure.persistent_workspace import persistent_task_output
        script=REPO/'scripts/biological_fm/lora.py';calls=[n for n in ast.walk(ast.parse(script.read_text())) if isinstance(n,ast.Call)
            and isinstance(n.func,ast.Name) and n.func.id=='persistent_task_output'];self.assertEqual(len(calls),1)
        kwargs={k.arg:eval(compile(ast.Expression(k.value),str(script),'eval'),{'__builtins__':{}},{}) for k in calls[0].keywords}
        case=existing.PersistentWorkspaceTests('test_exact_owned_root_actual_filesystem_budget_and_exclusive_output');case.setUp()
        try:
            with patch('shutil.disk_usage',return_value=types.SimpleNamespace(free=2**40)):
                out,r=persistent_task_output(case.repo,case.root,'tiny-lora','one',**kwargs)
            self.assertTrue(out.is_dir());self.assertGreaterEqual(r['scratch_bytes'],64*2**20)
        finally:case.doCleanups()


if __name__=='__main__':unittest.main()
