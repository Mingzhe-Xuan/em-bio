import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
import numpy as np
try:
    import torch
except ImportError:torch=None
from emfm.data.download import sha256_file
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from emfm.data.adaptation_roles import independent_adaptation_roles
from test_independent_truth import synthetic_table

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('native_adapt_entry',ROOT/'scripts/run_native_proportion_adaptation.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


@unittest.skipIf(torch is None,'Optional Torch runtime')
class NativeAdaptationEntryTests(unittest.TestCase):
    def test_six_fold_orchestration_selection_final_budget_and_checkpoint_replay(self):
        self._run_entry(False,False)

    def test_stable_grid_selects_both_rates_and_refits_all_original_folds(self):
        self._run_entry(False,True)

    def test_first_fold_inner_diagnostic_never_predicts_queries_or_writes_outer_metrics(self):
        self._run_entry(True,True)

    def _run_entry(self,inner_only,stable):
        from torch import nn
        from emfm.models.state_token_adaptation import native_token_embeddings
        from emfm.models.proportion_adaptation import predict_fraction_readout as actual_predict
        class Block(nn.Module):
            def __init__(self):
                super().__init__();self.qkv_proj=nn.Linear(8,24);self.out_proj=nn.Linear(8,8);self.linear1=nn.Linear(8,16);self.linear2=nn.Linear(16,8)
            def forward(self,x):return x+self.out_proj(self.qkv_proj(x)[:,:8])+self.linear2(self.linear1(x))
        class NativeFixture(nn.Module):
            def __init__(self):
                super().__init__();self.pe_embedding=nn.Embedding(8,8);self.encoder=nn.Sequential(nn.Linear(8,8));self.transformer_encoder=nn.Module();self.transformer_encoder.layers=nn.ModuleList([Block()]);self.decoder=nn.Sequential(nn.Identity(),nn.Linear(8,8));self.dataset_embedder=nn.Linear(8,2)
            def _compute_embedding_for_batch(self,batch):
                x=self.encoder((self.pe_embedding(batch[0])*batch[7].unsqueeze(-1)).sum(dim=1));x=self.transformer_encoder.layers[0](x);x=self.decoder(x)
                return None,None,None,torch.nn.functional.normalize(x,dim=1),x
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]+['Mix'+str(m)+'_'+r for m in range(1,7) for r in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()));rng=np.random.default_rng(2)
        tokens={'token_ids':np.tile(np.arange(8),(36,1)).astype(np.int32),'weights':rng.uniform(.1,1,(36,8)).astype(np.float32),'masks':np.zeros((36,8),dtype=bool),'protein_rows':np.asarray(8)}
        torch.manual_seed(0);native=NativeFixture()
        with torch.no_grad():features=native_token_embeddings(native,*[torch.from_numpy(tokens[k]) for k in ('token_ids','weights','masks')]).numpy()
        task={'labels':axes['labels'],'groups':axes['groups'],'tokens':tokens,'sample_ids':np.asarray(samples),'arrays':{'embeddings':features},
            'folds':{m:independent_adaptation_roles(f,axes['pure_components'],axes['groups'],samples) for m,f in axes['folds'].items()},
            'cache_config':{'model_dir':'models/state-se100m'},'cache_done':{'config_sha256':'synthetic'},'source_protocol_sha256':'synthetic'}
        calls=[]
        def checked_predict(head,tokens,rows,batch_size):
            if inner_only:
                first=next(iter(task['folds'].values()))
                self.assertTrue(set(rows)<=set(first['inner_validation']))
                self.assertFalse(set(rows)&set(first['evaluation']))
            return actual_predict(head,tokens,rows,batch_size)
        def fitting_stub(head,tokens,labels,groups,rows,plan,learning_rate,steps,seed,validation=None):
            calls.append({'rows':set(rows),'validation':None if validation is None else set(validation),'steps':steps})
            with torch.no_grad():head.head.bias[0].add_(steps*.001)
            if validation is None:return []
            best=(learning_rate==max(plan['adapter_learning_rates']) and plan['head_learning_rate']==min(plan.get('head_learning_rates',[plan['head_learning_rate']])))
            return [{'steps':s,'adapter_learning_rate':learning_rate,'head_learning_rate':plan['head_learning_rate'],
                     'validation_macro_mse':0. if best and s==25 else .5} for s in plan['steps']]
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);Path('logs').mkdir();Path('integration').mkdir()
                filename='configs/native-proportion-adaptation-v2.json' if stable else 'configs/native-proportion-adaptation-v1.json'
                plan=json.loads((ROOT/filename).read_text());Path('plan.json').write_text(json.dumps(plan))
                Path('integration/config.json').write_text(json.dumps({'commit':'synthetic'}))
                Path('integration/completed.json').write_text(json.dumps({'job_id':'integration','commit':'synthetic','config_sha256':sha256_file('integration/config.json'),'scope':'integration-smoke-only','representation_config_sha256':'synthetic','checkpoint_replay_verified':True,'frozen_base_versions_unchanged':True}))
                Path('logs/job-integration-status.json').write_text(json.dumps({'source_commit':'synthetic','exit_code':0}))
                argv=['entry','--run-id','synthetic','--dataset','gse220605','--representation-cache','fixture','--integration-dir','integration','--protocol','plan.json']
                if inner_only:argv+=['--inner-only','--first-fold-only']
                with patch('sys.argv',argv),patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'),patch('torch.cuda.device_count',return_value=1),patch('torch.cuda.reset_peak_memory_stats'),patch('torch.cuda.max_memory_allocated',return_value=0),patch('emfm.data.native_adaptation.load_native_adaptation_task',return_value=task),patch('emfm.models.state_embedding.load_state_embedding',return_value=(types.SimpleNamespace(model=native),{'protein_rows':8})),patch('emfm.models.proportion_adaptation.train_fraction_readout',side_effect=fitting_stub),patch('emfm.models.proportion_adaptation.predict_fraction_readout',side_effect=checked_predict),contextlib.redirect_stdout(io.StringIO()):module.main()
                output=Path('runs/native-adaptation-inner' if inner_only else 'runs/native-adaptation')/'synthetic'
                if inner_only:
                    self.assertFalse((output/'metrics.jsonl').exists());self.assertFalse(list(output.rglob('predictions.npz')));self.assertFalse(list(output.rglob('adaptation.pt')))
                    self.assertFalse(json.loads((output/'completed.json').read_text())['outer_queries_evaluated'])
                else:
                    metrics=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
                    self.assertEqual(len(metrics),12);self.assertTrue(all(r['checkpoint_replay_verified'] for r in metrics))
                count=len(plan['adapter_learning_rates'])*len(plan.get('head_learning_rates',[plan['head_learning_rate']]))
                items=list(task['folds'].items())[:1] if inner_only else list(task['folds'].items())
                self.assertEqual(len(calls),len(items)*(count+(0 if inner_only else 1)))
                for i,(name,roles) in enumerate(items):
                    start=i*(count+(0 if inner_only else 1));inner_calls=calls[start:start+count]
                    for c in inner_calls:
                        self.assertEqual(c['rows'],set(roles['inner_training']));self.assertEqual(c['validation'],set(roles['inner_validation']))
                        self.assertFalse(c['rows']&set(roles['evaluation']))
                    if not inner_only:
                        final=calls[start+count];self.assertEqual(final['rows'],set(roles['final_training']));self.assertIsNone(final['validation']);self.assertEqual(final['steps'],25)
                        self.assertFalse(final['rows']&set(roles['evaluation']))
                    selection=json.loads((output/name/'selection.json').read_text());self.assertEqual(selection['selected']['steps'],25)
                    self.assertEqual(selection['selected']['adapter_learning_rate'],max(plan['adapter_learning_rates']))
                    self.assertEqual(selection['selected']['head_learning_rate'],min(plan.get('head_learning_rates',[plan['head_learning_rate']])))
            finally:os.chdir(previous)
