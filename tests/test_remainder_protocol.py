import json
from pathlib import Path
import unittest


class RemainderProtocolTests(unittest.TestCase):
    def test_remainder_completes_original_scope_and_preserves_base_budget(self):
        root=Path(__file__).resolve().parents[1]/'configs'
        parent=json.loads((root/'sciplex3-prediction-v1.json').read_text())
        expansion=json.loads((root/'sciplex3-s1030-expansion-v1.json').read_text())
        plan=json.loads((root/'sciplex3-remainder-v1.json').read_text())
        tasks=set(parent['expected_eligible_tasks'])-{t for t in parent['expected_eligible_tasks'] if t.startswith('S1030_')}
        self.assertEqual(set(plan['tasks']),tasks);self.assertEqual(len(plan['tasks']),8)
        self.assertEqual(len(plan['tasks'])*len(plan['outer_doses']),16)
        self.assertEqual(plan['outer_doses'],[100,1000]);self.assertEqual(plan['data'],expansion['data'])
        for key in ('learning_rates','steps','warmup_steps','set_size','sets_per_step'):
            self.assertEqual(plan[key],parent['state'][key])
        self.assertEqual(plan['condition_initialization'],parent['state']['condition_initialization'])
        self.assertEqual(plan['selection_metric'],parent['selection_metric'])
        self.assertEqual(plan['resources']['start_after_native_cellbench_encoding_jobs'],[3016,3019])
