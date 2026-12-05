import copy
import json
from pathlib import Path
import unittest
import tempfile
import os
import importlib.util
import contextlib
import io
from unittest.mock import patch

from emfm.data.resource_budget import cancer_recovery_budget,bounded_output_reservation


class CancerRecoveryBudgetTests(unittest.TestCase):
    def fixture(self):
        root=Path(__file__).resolve().parents[1]
        plan=json.loads((root/'configs/geneformer-cancer-recovery-v1.json').read_text())
        assets=json.loads((root/plan['asset_manifest']).read_text())['assets']
        return plan,next(a for a in assets if a['filename']=='model.safetensors')

    def test_real_bound_threshold_and_all_complete_copies_included(self):
        plan,asset=self.fixture();r=cancer_recovery_budget(plan,asset,8292691968)
        self.assertEqual(r['maximum_additional_bytes'],2*417571156+512*1024**2+64*1024**2)
        self.assertGreaterEqual(r['minimum_remaining_bytes'],4*1024**3)
        required=r['required_free_bytes'];self.assertEqual(cancer_recovery_budget(plan,asset,required)['minimum_remaining_bytes'],4*1024**3)
        with self.assertRaises(ValueError):cancer_recovery_budget(plan,asset,required-1)

    def test_wrong_asset_multiple_models_reduced_reserve_or_noninteger_refused(self):
        for key,value in [('weight_size',417571155),('weight_sha256','0'*64),('reserve_bytes',4*1024**3-1),
                ('artifact_allowance_bytes',1),('scratch_bytes',1),('maximum_simultaneous_models',2),('reserve_bytes',True)]:
            plan,asset=self.fixture();plan[key]=value
            with self.assertRaises(ValueError):cancer_recovery_budget(plan,asset,2**40)
        plan,asset=self.fixture();asset=copy.deepcopy(asset);asset['sha256']='0'*64
        with self.assertRaises(ValueError):cancer_recovery_budget(plan,asset,2**40)
        with self.assertRaises(ValueError):cancer_recovery_budget(plan,self.fixture()[1],float(2**40))

    def test_slurm_staging_binds_recovery_plan_and_persists_budget(self):
        script=Path(__file__).resolve().parents[1]/'scripts/stage_model_parts.py'
        spec=importlib.util.spec_from_file_location('tiny_durable_stage',script);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        plan,asset=self.fixture()
        with tempfile.TemporaryDirectory() as directory:
            old=Path.cwd()
            try:
                os.chdir(directory);Path('parent').mkdir();Path('assets.json').write_text(json.dumps({'assets':[asset]}))
                plan.update(asset_manifest='assets.json',parts_directory='parent/parts')
                Path('recovery.json').write_text(json.dumps(plan))
                def stage(source,dest,asset):
                    dest.mkdir();(dest/'manifest.json').write_text('{}')
                    return {'full_model_adopted':False,'verified_parts':[],'missing_indices':list(range(200))}
                argv=['stage','--source-directory','source','--destination-directory','parent/parts',
                    '--asset-manifest','assets.json','--recovery-plan','recovery.json','--run-id','tiny']
                with patch.dict(os.environ,SLURM_JOB_ID='tiny',EMFM_JOB_SOURCE_COMMIT='a'*40),patch('sys.argv',argv),\
                     patch('emfm.data.resource_parts.stage_verified_parts',side_effect=stage),contextlib.redirect_stdout(io.StringIO()):
                    with patch('shutil.disk_usage',return_value=type('Space',(),{'free':2*1024**3})()):
                        with self.assertRaises(ValueError):module.main()
                    self.assertFalse(Path('runs').exists())
                    with patch('shutil.disk_usage',return_value=type('Space',(),{'free':8292691968})()):module.main()
                done=json.loads(Path('runs/resource-staging/tiny/completed.json').read_text())
                self.assertEqual(done['recovery_budget']['reserve_bytes'],4*1024**3)
                self.assertFalse(done['full_model_adopted']);self.assertEqual(len(done['recovery_plan_sha256']),64)
            finally:os.chdir(old)


class OutputReservationTests(unittest.TestCase):
    def plan(self):return json.loads((Path(__file__).resolve().parents[1]/'configs/durable-output-phase-v1.json').read_text())

    def test_exact_phase_floor_double_output_and_free_threshold(self):
        plan=self.plan();bound=300*1024**2
        budget=bounded_output_reservation(plan,'pseudomixture-control',bound,8045084672)
        self.assertEqual(budget['reserve_bytes'],8045084672-3*1024**3)
        self.assertGreaterEqual(budget['reserve_bytes'],4*1024**3)
        required=budget['reserve_bytes']+2*bound+64*1024**2;self.assertEqual(budget['required_free_bytes'],required)
        bounded_output_reservation(plan,'pseudomixture-control',bound,required)
        with self.assertRaises(ValueError):bounded_output_reservation(plan,'pseudomixture-control',bound,required-1)
        self.assertEqual(bounded_output_reservation(plan,'cancer-evidence',0,required)['estimated_output_bytes'],0)

    def test_wrong_scope_cap_floor_boolean_or_estimate_refused(self):
        for field,value in [('reserve_bytes',3*1024**3),('baseline_free_bytes',8045084671),
                ('maximum_phase_growth_bytes',4*1024**3),('maximum_single_output_bytes',2*1024**3),
                ('scratch_bytes',1),('reserve_bytes',True),('allowed_kinds',['unrelated'])]:
            plan=self.plan();plan[field]=value
            with self.assertRaises(ValueError,msg=field):bounded_output_reservation(plan,'pseudomixture-control',1,2**40)
        for kind,bound,free in [('unrelated',1,2**40),('pseudomixture-control',-1,2**40),
                ('pseudomixture-control',True,2**40),('pseudomixture-control',2*1024**3,2**40),('pseudomixture-control',1,float(2**40))]:
            with self.assertRaises(ValueError):bounded_output_reservation(self.plan(),kind,bound,free)


if __name__=='__main__':unittest.main()
