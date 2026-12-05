import copy
from contextlib import redirect_stdout
import importlib.util
import io
import json
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

import test_pseudomixture_task as fixtures
from emfm.data.download import sha256_file
from emfm.data.original_mixture_tasks import original_mixture_tasks
from emfm.data.partial_gate_task import load_original_read_weights,FAMILIES
from emfm.data.independent_task import logratio_source_yields
from emfm.models.count_mixture import rna_fractions_from_read_weights

ROOT=Path(__file__).resolve().parents[1]


class PartialScreenTests(unittest.TestCase):
    def inputs(self):
        with patch('emfm.data.independent_task.load_independent_cache',return_value=fixtures.tiny_independent()):
            tasks,parent,path,metadata=original_mixture_tasks('gse220605')
        cache=Path('original-author');cache.mkdir();gain=np.arange(1,7,dtype=float)
        base=tasks[0]['labels']*gain;base/=base.sum(axis=1,keepdims=True)
        raw={FAMILIES[0]:base*.999+.001/6,FAMILIES[1]:base}
        config={'commit':'a'*40,'job_id':'old','dataset':'gse220605','parent_protocol_sha256':sha256_file(path),
                'source_manifest_sha256':sha256_file('configs/emixed-source-v1.json'),
                'source_config':metadata['source'],'author_source':{'tiny':True}}
        (cache/'config.json').write_text(json.dumps(config))
        for task in tasks:
            folder=cache/task['fold'];folder.mkdir();cal=task['calibration'];query=task['evaluation'];predictions={}
            for family in FAMILIES:
                fit=logratio_source_yields(raw[family][cal],task['labels'][cal],task['groups'][cal],1e-8)
                predictions[family+'_read']=raw[family][query]
                predictions[family+'_matched-calibration']=rna_fractions_from_read_weights(raw[family][query],fit['relative_source_yields'])
            np.savez_compressed(folder/'predictions.npz',**predictions,cell_ids=task['ids'][query],nominal_fractions=task['labels'][query])
            (folder/'split.json').write_text(json.dumps({role:task['ids'][task[role]].tolist() for role in ('reference','calibration','evaluation')}))
        done={**config,'config_sha256':sha256_file(cache/'config.json'),'eligible_folds':6,'unique_raw_author_fits':18,'native_process_calls':1,
              'artifacts':{p.relative_to(cache).as_posix():{'size':p.stat().st_size,'sha256':sha256_file(p)} for p in cache.rglob('*') if p.is_file() and p.name!='config.json'}}
        (cache/'completed.json').write_text(json.dumps(done));Path('logs').mkdir()
        Path('logs/job-old-status.json').write_text(json.dumps({'exit_code':0,'job_id':'old','source_commit':'a'*40}))
        plan=json.loads((ROOT/'configs/partial-gate-screen-v1.json').read_text())
        plan['author_cache'].update(directory=str(cache),config_sha256=done['config_sha256'])
        Path('protocol.json').write_text(json.dumps(plan));Path('budget.json').write_bytes((ROOT/'configs/durable-output-phase-v1.json').read_bytes())
        return tasks,parent,path,metadata,plan

    def entry(self):
        spec=importlib.util.spec_from_file_location('tiny_partial_screen',ROOT/'scripts/run_partial_gate_screen.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

    def invoke(self,module,run_id,inputs):
        argv=['entry','--protocol','protocol.json','--durable-budget','budget.json','--run-id',run_id]
        with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='b'*40),patch('sys.argv',argv), \
             patch('emfm.data.original_mixture_tasks.original_mixture_tasks',return_value=inputs), \
             patch('shutil.disk_usage',return_value=type('Free',(),{'free':2**40})()),redirect_stdout(io.StringIO()):
            module.main()

    def test_full_six_scope_source_replay_and_query_truth_independence(self):
        module=self.entry()
        with fixtures.original_task_directory():
            Path('configs/emixed-source-v1.json').write_bytes((ROOT/'configs/emixed-source-v1.json').read_bytes())
            tasks,parent,path,metadata,plan=self.inputs()
            for changed in (False,True):
                current=copy.deepcopy(tasks)
                for task in current:
                    task['labels']=task['labels'].copy()
                    if changed:task['labels'][task['evaluation']]=1/6
                name='changed' if changed else 'original'
                self.invoke(module,name,(current,parent,path,metadata));root=Path('runs/partial-gate-screen')/name
                done=json.loads((root/'completed.json').read_text());self.assertEqual(done['metrics'],144)
                self.assertTrue(done['original_full_calibration_replay_verified']);self.assertEqual(done['eligible_folds'],6)
                rows=json.loads((root/'summary.json').read_text());self.assertEqual(len(rows),24)
                self.assertTrue(all(r['folds']==6 for r in rows))
                for name_,asset in done['artifacts'].items():
                    self.assertEqual((root/name_).stat().st_size,asset['size']);self.assertEqual(sha256_file(root/name_),asset['sha256'])
                if changed:
                    first=Path('runs/partial-gate-screen/original')
                    for file in root.rglob('*.npz'):
                        with np.load(first/file.relative_to(root),allow_pickle=False) as a,np.load(file,allow_pickle=False) as b:
                            for key in a.files:
                                if key!='nominal_fractions':np.testing.assert_array_equal(a[key],b[key])
                    for task in tasks:
                        for file in (root/task['fold']).glob('*.json'):
                            self.assertEqual(json.loads((first/file.relative_to(root)).read_text()),json.loads(file.read_text()))

    def test_failed_fold_stays_in_scope_and_forbids_success_only_average(self):
        module=self.entry()
        from emfm.models.partial_gate_calibration import fit_partial_gate_yields
        with fixtures.original_task_directory():
            Path('configs/emixed-source-v1.json').write_bytes((ROOT/'configs/emixed-source-v1.json').read_bytes())
            tasks,parent,path,metadata,plan=self.inputs();calls=[0]
            def one_failure(*args,**kwargs):
                calls[0]+=1
                if calls[0]==1:raise RuntimeError('Injected single tiny fit failure')
                return fit_partial_gate_yields(*args,**kwargs)
            with patch('emfm.models.partial_gate_calibration.fit_partial_gate_yields',side_effect=one_failure):
                self.invoke(module,'failure',(tasks,parent,path,metadata))
            root=Path('runs/partial-gate-screen/failure');rows=json.loads((root/'summary.json').read_text())
            bad=[r for r in rows if r['failed_folds']];self.assertEqual(len(bad),1)
            self.assertEqual(bad[0]['failed_folds'],1);self.assertIsNone(bad[0]['macro_rmse'])
            self.assertEqual(len(json.loads((root/'metrics.json').read_text())),144)

    def test_corrupt_source_and_wrong_fixed_reference_refuse(self):
        with fixtures.original_task_directory():
            Path('configs/emixed-source-v1.json').write_bytes((ROOT/'configs/emixed-source-v1.json').read_bytes())
            tasks,parent,path,metadata,plan=self.inputs();spec=plan['author_cache']
            call=lambda current:load_original_read_weights(spec['directory'],current,path,metadata,spec['config_sha256'],spec['source_manifest'],6)
            call(tasks)
            bad=copy.deepcopy(tasks);bad[1]['reference']=bad[1]['reference'][1:]
            with self.assertRaises(ValueError):call(bad)
            file=Path(spec['directory'])/'M1/predictions.npz';file.write_bytes(file.read_bytes()[:-1])
            with self.assertRaisesRegex(ValueError,'artifact'):call(tasks)


if __name__=='__main__':unittest.main()
