from contextlib import contextmanager,redirect_stdout
import copy
import gzip
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from scipy import sparse

from emfm.data.cellbench import COMPONENTS
from emfm.data.cellbench_task import SOURCE_COMPOSITIONS,load_cellbench_cache,reference_profiles,split_cellbench_records
from emfm.models.deconvolution_baselines import fit_ridge_path,predict_ridge,project_simplex,source_yield_calibration


def fixture_data():
    records=[];fractions=[];counts=[]
    profiles=np.full((3,3),.1);np.fill_diagonal(profiles,.8)
    yields=np.array([1.,2.,4.])
    for amount in (3.75,7.5,15,30):
        for mix,raw in SOURCE_COMPOSITIONS.items():
            cell=f'well{amount}_{mix}';meta={'mix':mix,'mRNA_amount':str(amount),'cell_name':cell}
            meta.update({k+'_prop':str(v) for k,v in zip(COMPONENTS,raw)})
            records.append({'cell_id':cell,'source_metadata':meta});fractions.append(raw)
            nominal=np.array([1/3]*3) if mix in ('1','2') else np.array(raw)
            counts.append(np.rint(profiles@(nominal*yields)*3000*(amount/3.75)))
    return records,np.array(fractions),sparse.csr_matrix(np.array(counts))


def protocol():
    return json.loads((Path(__file__).resolve().parents[1]/'configs/cellbench-counts-pilot-v1.json').read_text())


class CellbenchTaskTests(unittest.TestCase):
    def test_whole_composition_and_amount_roles_keep_raw_rounded_labels(self):
        records,raw,counts=fixture_data();fold=split_cellbench_records(records,raw,3.75,protocol()['split'])
        self.assertTrue(fold['eligible']);roles=fold['roles']
        self.assertEqual(len(roles['reference']),9)
        self.assertEqual(len(roles['evaluation']),3)
        self.assertEqual(len(roles['final_calibration']),6)
        for a in ('reference','inner_calibration','validation'):
            self.assertFalse(set(roles[a]) & set(roles['evaluation']))
            self.assertTrue(np.all(fold['amounts_pg'][roles[a]]!=3.75))
        np.testing.assert_array_equal(raw[roles['inner_calibration']],[ [.33]*3 ]*3)
        np.testing.assert_allclose(fold['nominal_fractions'][roles['inner_calibration']],1/3)
        profiles=reference_profiles(counts,roles['reference'],fold['pure_components'],.5)
        changed=counts.toarray();changed[roles['evaluation']]=1e9
        np.testing.assert_array_equal(profiles,reference_profiles(sparse.csr_matrix(changed),roles['reference'],fold['pure_components'],.5))

    def test_source_design_contradictions_and_ineligible_counts_are_not_repaired(self):
        records,raw,_=fixture_data()
        bad=copy.deepcopy(records);bad[0]['source_metadata']['H1975_prop']='0.5'
        with self.assertRaises(ValueError):split_cellbench_records(bad,raw,3.75,protocol()['split'])
        bad=raw.copy();bad[0]=[.5,.25,.25]
        with self.assertRaises(ValueError):split_cellbench_records(records,bad,3.75,protocol()['split'])
        limits=protocol()['split'];limits['minimum_reference_per_component']=10
        self.assertFalse(split_cellbench_records(records,raw,3.75,limits)['eligible'])

    def test_simplex_projection_ridge_and_known_training_yield_correction(self):
        np.testing.assert_allclose(project_simplex([[2.,-1.,0.],[.2,.3,.5]]),[[1,0,0],[.2,.3,.5]])
        features=np.array([[1,0,0,7],[0,1,0,7],[0,0,1,7],[1/3,1/3,1/3,7]])
        labels=features[:,:3];model=fit_ridge_path(features,labels,[1e-6])[0]
        np.testing.assert_allclose(predict_ridge(features,model),labels,atol=1e-6)
        gain=source_yield_calibration(np.array([[1,2,4],[1,2,4]])/7,np.full((2,3),1/3),1e-8)
        np.testing.assert_allclose(gain['relative_source_yields'],np.array([1,2,4])*3/7)
        self.assertEqual(gain['floored_components'],[])


class CellbenchTaskEntryTests(unittest.TestCase):
    @contextmanager
    def fixture(self,bad_exit=False):
        path=Path(__file__).resolve().parents[1]/'scripts/run_cellbench_counts.py'
        spec=importlib.util.spec_from_file_location('cellbench_counts_entry_fixture',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        plan=protocol();previous=Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            os.chdir(directory)
            try:
                cache=Path(plan['cache_directory']);cache.mkdir(parents=True);Path('logs').mkdir()
                records,raw,counts=fixture_data();artifacts={}
                config={'commit':'a'*40,'job_id':'source','author_git_commit':plan['source_design']['author_commit']}
                (cache/'config.json').write_text(json.dumps(config));digest=hashlib.sha256((cache/'config.json').read_bytes()).hexdigest()
                for tech in ('celseq2','sortseq'):
                    folder=cache/tech;folder.mkdir();sparse.save_npz(folder/'counts.npz',counts)
                    np.savez_compressed(folder/'axes.npz',cell_ids=np.array([r['cell_id'] for r in records]),
                        gene_ids=np.array(['ENSG1','ENSG2','ENSG3']),fractions=raw)
                    with gzip.open(folder/'metadata.jsonl.gz','wt') as handle:
                        for r in records:handle.write(json.dumps(r)+'\n')
                    (folder/'audit.json').write_text(json.dumps({'fraction_component_order':list(COMPONENTS)}))
                    for p in folder.iterdir():artifacts[p.relative_to(cache).as_posix()]={'size':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                done={**config,'config_sha256':digest,'artifacts':artifacts}
                (cache/'completed.json').write_text(json.dumps(done))
                Path('logs/job-source-status.json').write_text(json.dumps({'source_commit':'a'*40,'exit_code':1 if bad_exit else 0}))
                plan['cache_config_sha256']=digest;Path('protocol.json').write_text(json.dumps(plan))
                with patch.dict(os.environ,{'SLURM_JOB_ID':'fixture','EMFM_JOB_SOURCE_COMMIT':'b'*40}), \
                     patch('sys.argv',['run','--protocol','protocol.json','--run-id','fixture']),redirect_stdout(io.StringIO()):
                    yield module,Path('runs/deconvolution/fixture'),plan
            finally:os.chdir(previous)

    def test_complete_calibrated_prediction_recovers_known_RNA_fractions_and_saves_full_artifacts(self):
        with self.fixture() as (module,output,plan):
            module.main();done=json.loads((output/'completed.json').read_text())
            self.assertEqual(done['eligible_folds'],8);self.assertEqual(done['commit'],'b'*40)
            rows=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),64)
            em=[r for r in rows if r['model']=='multinomial_em_calibrated']
            raw=[r for r in rows if r['model']=='multinomial_em_raw']
            self.assertLess(max(r['nominal_fraction_macro_rmse'] for r in em),1e-3)
            self.assertGreater(min(r['nominal_fraction_macro_rmse'] for r in raw),.05)
            for name,asset in done['artifacts'].items():
                self.assertEqual(hashlib.sha256((output/name).read_bytes()).hexdigest(),asset['sha256'])

    def test_failed_independent_cache_status_refuses_before_arrays_are_read(self):
        with self.fixture(bad_exit=True) as (_,_,plan):
            with patch('scipy.sparse.load_npz',side_effect=AssertionError('must not open arrays')):
                with self.assertRaisesRegex(ValueError,'Independent successful'):
                    load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])

    def test_acceleration_is_additional_and_keeps_original_models(self):
        optimization=json.loads((Path(__file__).resolve().parents[1]/'configs/cellbench-count-optimization-v1.json').read_text())
        with self.fixture() as (module,output,plan):
            Path('configs').mkdir();Path('configs/cellbench-count-optimization-v1.json').write_text(json.dumps(optimization))
            with patch('sys.argv',['entry','--protocol','protocol.json','--run-id','fixture','--include-squarem']):
                module.main()
            rows=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),80)
            self.assertEqual(len([r for r in rows if r['model']=='multinomial_em_calibrated']),8)
            self.assertEqual(len([r for r in rows if r['model']=='multinomial_squarem_calibrated']),8)
            for p in output.glob('*/fit_diagnostics.json'):
                trace=json.loads(p.read_text())['multinomial_squarem']
                self.assertTrue(all(r['em_map_evaluations']<=2000 for r in trace))
                self.assertTrue(all(r['frank_wolfe_gap_per_read']>=0 for r in trace))

    def test_standalone_acceleration_cost_does_not_run_other_solvers_or_ridge(self):
        optimization=json.loads((Path(__file__).resolve().parents[1]/'configs/cellbench-count-optimization-v1.json').read_text())
        with self.fixture() as (module,output,plan):
            Path('configs').mkdir();Path('configs/cellbench-count-optimization-v1.json').write_text(json.dumps(optimization))
            with patch('sys.argv',['entry','--protocol','protocol.json','--run-id','fixture','--include-squarem','--squarem-only']),\
                    patch('emfm.models.deconvolution_baselines.fit_ridge_path',side_effect=AssertionError('unrelated readout')):
                module.main()
            done=json.loads((output/'completed.json').read_text())
            rows=[json.loads(x) for x in (output/'metrics.jsonl').read_text().splitlines()]
            self.assertEqual(len(rows),24);self.assertTrue(done['squarem_only'])
            self.assertEqual({r['model'] for r in rows},{'uniform','multinomial_squarem_raw','multinomial_squarem_calibrated'})
            self.assertGreaterEqual(done['seconds_from_main_including_optional_imports'],done['seconds'])

    def test_changed_cached_counts_are_refused_before_array_loading(self):
        with self.fixture() as (_,_,plan):
            path=Path(plan['cache_directory'])/'celseq2/counts.npz'
            path.write_bytes(path.read_bytes()+b'changed')
            with patch('scipy.sparse.load_npz',side_effect=AssertionError('must not open arrays')):
                with self.assertRaisesRegex(ValueError,'integrity failed'):
                    load_cellbench_cache(plan['cache_directory'],plan['cache_config_sha256'])
