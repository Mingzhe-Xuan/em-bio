import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from emfm.data.download import sha256_file

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('retirement_fixture',ROOT/'scripts/retire_integration_cache.py')
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)


def add_run(root,name,scope='integration-smoke-only',steps=(2,),job='1'):
    folder=root/'runs/state-dose'/name;folder.mkdir(parents=True)
    config={'run_id':name,'scope':scope,'steps':list(steps),'job_id':job,'commit':'a'}
    (folder/'config.json').write_text(json.dumps(config))
    (folder/'completed.json').write_text(json.dumps({'commit':'a','job_id':job,
        'folds':[{'drug':'Drug','dose_encoded':1.,'checkpoint_replay_verified':True}]}))
    logs=root/'logs';logs.mkdir(exist_ok=True)
    (logs/('job-'+job+'-status.json')).write_text(json.dumps({'source_commit':'a','exit_code':0}))
    checkpoint=folder/'Drug_1/task_state.pt';checkpoint.parent.mkdir();checkpoint.write_bytes(b'fixture checkpoint')
    return checkpoint


class RetirementTests(unittest.TestCase):
    def test_dry_plan_and_apply_keep_scientific_and_unlisted_artifacts(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            root=Path(d).resolve();self.assertTrue(root.is_relative_to(ROOT/'tmp'))
            eligible=add_run(root,module.SMOKE_RUNS[0])
            scientific=add_run(root,module.SMOKE_RUNS[1],scope='exploratory-nested-State-ST-forecast',steps=(100,),job='2')
            unlisted=add_run(root,'other_unlisted_smoke',job='3')
            plan=module.make_plan(root)
            self.assertEqual([r['path'] for r in plan['candidates']],[eligible.relative_to(root).as_posix()])
            self.assertTrue(eligible.exists());self.assertTrue(scientific.exists());self.assertTrue(unlisted.exists())
            module.apply_plan(root,plan)
            self.assertFalse(eligible.exists());self.assertTrue(scientific.exists());self.assertTrue(unlisted.exists())
            self.assertTrue((eligible.parents[1]/'config.json').exists())

    def test_changed_content_and_outside_plan_refuse_before_any_unlink(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            root=Path(d).resolve();self.assertTrue(root.is_relative_to(ROOT/'tmp'))
            first=add_run(root,module.SMOKE_RUNS[0]);second=add_run(root,module.SMOKE_RUNS[1],job='2')
            plan=module.make_plan(root);second.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError,'changed'):module.apply_plan(root,plan)
            self.assertTrue(first.exists());self.assertTrue(second.exists())
            plan=module.make_plan(root);plan['candidates'].append({'path':'../outside','size':1,'sha256':'x'})
            with self.assertRaises(ValueError):module.apply_plan(root,plan)
            with self.assertRaises(ValueError):module.regular_task_file(root,'../outside')
            self.assertTrue(first.exists())

    def test_only_exact_completed_publisher_wheel_is_eligible(self):
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as d:
            root=Path(d).resolve();self.assertTrue(root.is_relative_to(ROOT/'tmp'))
            (root/'logs').mkdir();(root/'configs').mkdir();(root/'cache/fm-wheels').mkdir(parents=True)
            (root/'logs/gf-runtime-3025.json').write_text(json.dumps({'commit':'a','base_fingerprint_verified_unchanged':True}))
            (root/'logs/job-3025-status.json').write_text(json.dumps({'exit_code':0,'source_commit':'a'}))
            wheel=root/'cache/fm-wheels/torch-2.7.1+cu128-fixture.whl';wheel.write_bytes(b'public wheel fixture')
            spec={'filename':wheel.name,'size':wheel.stat().st_size,'sha256':sha256_file(wheel)}
            (root/'configs/torch-cu128-wheel.json').write_text(json.dumps(spec))
            plan=module.make_plan(root);self.assertEqual(len(plan['candidates']),1)
            wheel.write_bytes(b'tampered')
            with self.assertRaises(ValueError):module.apply_plan(root,plan)
            self.assertTrue(wheel.exists())


if __name__=='__main__':unittest.main()
