import copy
import importlib.util
import io
import json
import os
from contextlib import contextmanager,redirect_stdout
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.pseudomixture_task import load_pseudomixture_task
from emfm.data.cellbench import COMPONENTS
from emfm.data.cellbench_task import SOURCE_COMPOSITIONS


ROOT=Path(__file__).resolve().parents[1]


def tiny_cellbench():
    records=[];labels=[];values=[]
    for amount in (3.75,7.5,15,30):
        for group,raw in SOURCE_COMPOSITIONS.items():
            for repeat in range(2):
                name=f'{amount}_{group}_{repeat}';meta={'mix':group,'mRNA_amount':str(amount),'cell_name':name}
                meta.update({c+'_prop':str(v) for c,v in zip(COMPONENTS,raw)})
                records.append({'cell_id':name,'source_metadata':meta});labels.append(raw)
                q=np.asarray([1/3]*3 if group in ('1','2') else raw)*[1,2,4]
                values.append(np.rint(10000*(.9*q+.1*q.sum()/3)))
    item={'records':records,'fractions':np.asarray(labels),'counts':sparse.csr_matrix(values),
          'gene_ids':np.asarray(['ENSG1','ENSG2','ENSG3'])}
    plan=json.loads((ROOT/'configs/cellbench-counts-pilot-v1.json').read_text())
    return {'celseq2':item,'sortseq':item},{'author_git_commit':plan['source_design']['author_commit']},{'config_sha256':'a'*64}


def tiny_independent():
    rng=np.random.default_rng(2);labels=np.r_[np.repeat(np.eye(6),3,axis=0),np.repeat(rng.dirichlet(np.ones(6),6),3,axis=0)]
    groups=np.asarray(['pure']*18+[f'M{i}' for i in range(1,7) for _ in range(3)])
    pure=np.r_[np.repeat(np.arange(6),3),[-1]*18]
    data={'values':sparse.csr_matrix(np.rint((labels*[1,2,3,4,5,6]+.01)*10000)),
        'gene_ids':np.asarray(['ENSG'+str(i) for i in range(6)]),'sample_ids':np.asarray(['s'+str(i) for i in range(36)]),
        'labels':labels,'groups':groups,'pure_components':pure}
    folds={g:{'reference':np.arange(18),'training_mixture':np.flatnonzero((pure<0)&(groups!=g)),
        'evaluation':np.flatnonzero(groups==g)} for g in np.unique(groups[18:])}
    return data,folds,{'config_sha256':'a'*64}


@contextmanager
def original_task_directory():
    previous=Path.cwd()
    with tempfile.TemporaryDirectory() as directory:
        os.chdir(directory)
        try:
            Path('configs').mkdir()
            for name in ('cellbench-counts-pilot-v1.json','independent-cellmix-v1.json'):
                Path('configs',name).write_bytes((ROOT/'configs'/name).read_bytes())
            yield
        finally:os.chdir(previous)


class PseudomixtureTaskTests(unittest.TestCase):
    def test_mutually_exclusive_output_modes_refuse_before_loading_any_data(self):
        from contextlib import redirect_stderr
        spec=importlib.util.spec_from_file_location('pseudo_mode_entry',ROOT/'scripts/run_raw_pseudomixtures.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with patch('sys.argv',['entry','--dataset','cellbench','--run-id','unused','--shared-memory-output','--durable-budget','unused']), \
                patch('emfm.data.pseudomixture_task.load_pseudomixture_task',side_effect=AssertionError('Must not load')),redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):module.main()

    def folds(self,dataset):
        with patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=tiny_cellbench()), \
             patch('emfm.data.independent_task.load_independent_cache',return_value=tiny_independent()):
            return load_pseudomixture_task(dataset)

    def test_complete_original_roles_have_train_only_pure_sources(self):
        with original_task_directory():
            for dataset,n,k in (('cellbench',8,3),('gse220605',6,6)):
                folds,source=self.folds(dataset);self.assertEqual(len(folds),n)
                self.assertEqual(len(source['protocol_sha256']),64)
                for f in folds:
                    ir=f['inner_reference'];fr=f['final_reference'];c=f['pure_components']
                    self.assertTrue(np.all(c[ir]>=0));self.assertTrue(np.all(c[fr]>=0))
                    self.assertTrue(np.all(c[f['inner_calibration']]<0))
                    self.assertFalse(set(fr)&set(f['query']))
                    self.assertEqual(set(np.r_[ir,f['inner_calibration'],f['validation']]),set(np.r_[fr,f['final_calibration']]))
                    for component in range(k):self.assertGreaterEqual(np.sum(c[ir]==component),2)
                    if dataset=='gse220605':
                        self.assertEqual(len(ir),12);self.assertEqual(len(fr),18)
                        self.assertEqual(len(f['inner_calibration']),12);self.assertEqual(len(f['validation']),9)
                        self.assertEqual(len(f['final_calibration']),15);self.assertEqual(len(f['query']),3)
                    else:self.assertEqual(len(f['query']),6)

    def test_full_tiny_controllers_artifacts_replay_and_outer_label_independence(self):
        import torch
        torch.set_num_threads(1)
        spec=importlib.util.spec_from_file_location('pseudo_entry',ROOT/'scripts/run_raw_pseudomixtures.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        with original_task_directory():
            plan=json.loads((ROOT/'configs/pseudomixture-readout-v1.json').read_text())
            plan['synthesis'].update(samples=64,pure_per_component=2)
            plan['head'].update(hidden_widths=[8],steps=[2,8],batch_size=16)
            Path('protocol.json').write_text(json.dumps(plan))
            Path('phase.json').write_bytes((ROOT/'configs/durable-output-phase-v1.json').read_bytes())
            for dataset,expected in (('cellbench',8),('gse220605',6)):
                folds,source=self.folds(dataset)
                for change in (False,True):
                    changed=copy.deepcopy(folds)
                    if change:
                        for f in changed:
                            f['labels']=f['labels'].copy()
                            f['labels'][f['query']]=np.full((len(f['query']),f['labels'].shape[1]),1/f['labels'].shape[1])
                    name=dataset+('_changed' if change else '')
                    with patch.dict(os.environ,{'SLURM_JOB_ID':'tiny','EMFM_JOB_SOURCE_COMMIT':'b'*40}), \
                         patch('sys.argv',['entry','--dataset',dataset,'--protocol','protocol.json','--run-id',name,'--device','cpu']+([] if change else ['--durable-budget','phase.json'])), \
                         patch('emfm.data.pseudomixture_task.load_pseudomixture_task',return_value=(changed,source)), \
                         patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):
                        module.main()
                    output=Path('runs/pseudomixture-control')/name
                    done=json.loads((output/'completed.json').read_text());self.assertEqual(done['eligible_folds'],expected)
                    if not change:
                        self.assertEqual(done['durable_output_budget']['kind'],'pseudomixture-control')
                        self.assertEqual(len(done['durable_budget_sha256']),64)
                    from emfm.data.download import sha256_file
                    for rel,asset in done['artifacts'].items():
                        self.assertEqual((output/rel).stat().st_size,asset['size']);self.assertEqual(sha256_file(output/rel),asset['sha256'])
                    self.assertTrue(all(m['checkpoint_replay_verified'] for m in json.loads((output/'metrics.json').read_text())))
                    for f in changed:
                        folder=output/f['name']
                        for phase,key in (('inner','inner_reference'),('final','final_reference')):
                            with np.load(folder/(phase+'_recipes.npz'),allow_pickle=False) as recipes:
                                allowed=set(f['sample_ids'][f[key]]);used=set(recipes['source_reference_ids'].ravel())
                                self.assertTrue(used<=allowed);self.assertFalse(used&set(f['sample_ids'][f['query']]))
                        if change:
                            first=Path('runs/pseudomixture-control')/dataset/f['name']
                            self.assertEqual(json.loads((first/'selection.json').read_text()),json.loads((folder/'selection.json').read_text()))
                            for artifact in ('head.npz','predictions.npz'):
                                with np.load(first/artifact,allow_pickle=False) as a,np.load(folder/artifact,allow_pickle=False) as b:
                                    for key in a.files:
                                        if key!='nominal_fractions':np.testing.assert_array_equal(a[key],b[key])


if __name__=='__main__':unittest.main()
