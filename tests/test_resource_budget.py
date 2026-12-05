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

from emfm.data.resource_budget import cancer_recovery_budget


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


if __name__=='__main__':unittest.main()
