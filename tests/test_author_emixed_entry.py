import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from emfm.data.independent_mixture import cell_number_truth,independent_sample_axes
from emfm.data.original_mixture_tasks import original_mixture_tasks
from test_independent_truth import synthetic_table
from test_cellbench_task import fixture_data

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('emixed_entry',ROOT/'scripts/run_author_emixed.py')
entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)


class EMixedEntryTests(unittest.TestCase):
    @contextlib.contextmanager
    def workspace(self):
        previous=Path.cwd()
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            try:
                os.chdir(directory);Path('configs').mkdir()
                for name in ('cellbench-counts-pilot-v1.json','independent-cellmix-v1.json'):
                    Path('configs',name).write_bytes((ROOT/'configs'/name).read_bytes())
                yield
            finally:os.chdir(previous)

    def test_full_cellbench_builder_preserves_original_eight_folds_and_reference_profiles(self):
        records,labels,x=fixture_data();data={tech:{'records':copy.deepcopy(records),'fractions':labels.copy(),
            'counts':x.copy(),'gene_ids':np.asarray(['g0','g1','g2'])} for tech in ('celseq2','sortseq')}
        with self.workspace(),patch('emfm.data.cellbench_task.load_cellbench_cache',return_value=(data,{},{})):
            tasks,parent,path,meta=original_mixture_tasks('cellbench')
        self.assertEqual(len(tasks),8);self.assertEqual(meta['pseudocount'],.5)
        for t in tasks:
            self.assertFalse(set(t['evaluation'])&(set(t['reference'])|set(t['calibration'])))
            self.assertTrue(all(str(t['groups'][i]) in ('1','2') for i in t['calibration']))

    def test_actual_R_complete_six_fold_controller_and_outer_labels_do_not_fit(self):
        r=shutil.which('Rscript');source=ROOT/'cache/emixed-audit';manifest=ROOT/'configs/emixed-source-v1.json'
        if r is None or not (source/json.loads(manifest.read_text())['archive_filename']).is_file():
            self.skipTest('Optional native R or exact author source resource absent')
        samples=[c+'_'+str(i) for c in ('Jurkat','Thp1','BT474','MCF7','T47D','hMSC') for i in (1,2,3)]
        samples+=['Mix'+str(m)+'_'+suffix for m in range(1,7) for suffix in 'abc']
        axes=independent_sample_axes(samples,cell_number_truth(synthetic_table()))
        data={**axes,'sample_ids':np.asarray(samples),'gene_ids':np.asarray(['g'+str(i) for i in range(6)]),
              'values':np.rint(axes['labels']*np.arange(1,7)*10000+2)}
        with self.workspace():
            observed=[]
            for run in ('before','after'):
                if run=='after':data['labels'][axes['folds']['M1']['evaluation']]=1/6
                argv=['emixed','--dataset','gse220605','--run-id',run,'--archive-directory',str(source),
                      '--source-manifest',str(manifest),'--rscript',r]
                with patch('emfm.data.independent_task.load_independent_cache',return_value=(data,axes['folds'],{'config_sha256':'tiny'})), \
                     patch.dict(os.environ,SLURM_JOB_ID='synthetic',EMFM_JOB_SOURCE_COMMIT='synthetic'), \
                     patch('sys.argv',argv),contextlib.redirect_stdout(io.StringIO()):entry.main()
                folder=Path('runs/author-emixed')/run;done=json.loads((folder/'completed.json').read_text())
                self.assertEqual(done['eligible_folds'],6);self.assertEqual(done['unique_raw_author_fits'],18)
                self.assertEqual(done['native_process_calls'],1)
                rows=[json.loads(s) for s in (folder/'metrics.jsonl').read_text().splitlines()];self.assertEqual(len(rows),24)
                for name,record in done['artifacts'].items():self.assertEqual(hashlib.sha256((folder/name).read_bytes()).hexdigest(),record['sha256'])
                with np.load(folder/'M1/predictions.npz',allow_pickle=False) as z:
                    observed.append({k:z[k] for k in z.files if k!='nominal_fractions'})
                self.assertEqual(json.loads((folder/'M1/split.json').read_text())['evaluation'],samples[18:21])
            for name in observed[0]:np.testing.assert_array_equal(observed[0][name],observed[1][name])
