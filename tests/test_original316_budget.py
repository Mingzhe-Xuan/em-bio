import copy
import json
from pathlib import Path
import unittest

from emfm.data.resource_budget import original316_recovery_budget


class Original316BudgetTests(unittest.TestCase):
    def fixture(self):
        root=Path(__file__).resolve().parents[1]
        plan=json.loads((root/'configs/geneformer-original316-recovery-v1.json').read_text())
        asset=next(a for a in json.loads((root/plan['asset_manifest']).read_text())['assets'] if a['filename']=='model.safetensors')
        return plan,asset

    def test_one_copy_threshold_and_verified_prefix_accounting(self):
        plan,asset=self.fixture();expected=4*1024**3+asset['size']+256*1024**2+64*1024**2
        budget=original316_recovery_budget(plan,asset,expected)
        self.assertEqual(budget['required_free_bytes'],expected)
        self.assertEqual(budget['minimum_remaining_bytes'],4*1024**3)
        with self.assertRaises(ValueError):original316_recovery_budget(plan,asset,expected-1)
        complete=original316_recovery_budget(plan,asset,expected-asset['size'],verified_existing_bytes=asset['size'])
        self.assertEqual(complete['required_free_bytes'],4*1024**3+256*1024**2+64*1024**2)
        for size in (16121856,asset['size']//2):
            self.assertEqual(original316_recovery_budget(plan,asset,expected-size,verified_existing_bytes=size)['minimum_remaining_bytes'],4*1024**3)

    def test_wrong_asset_lowered_allowances_copy_count_or_invalid_bytes_refuse(self):
        original,asset=self.fixture()
        for field,value in [('reserve_bytes',3*1024**3),('artifact_allowance_bytes',128*1024**2),('scratch_bytes',1),
                            ('model_copy_count',2),('model_copy_count',True),('weight_size',417571156),('weight_sha256','0'*64)]:
            plan=copy.deepcopy(original);plan[field]=value
            with self.assertRaises(ValueError,msg=field):original316_recovery_budget(plan,asset,2**40)
        with self.assertRaises(ValueError):original316_recovery_budget(original,{**asset,'sha256':'0'*64},2**40)
        for prefix in (-1,asset['size']+1,True,1.5):
            with self.assertRaises(ValueError):original316_recovery_budget(original,asset,2**40,verified_existing_bytes=prefix)
        for free in (-1,True,float(2**40)):
            with self.assertRaises(ValueError):original316_recovery_budget(original,asset,free)


if __name__=='__main__':unittest.main()
