import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from emfm.evaluation.paired_analysis.deferred import settings_for_completed, BASE_PARENTS


def fixture():
    base=json.loads(Path('configs/deconvolution-paired-strong-neighbors-v1.json').read_text())
    plan=json.loads(Path('configs/deconvolution-paired-deferred-strong-v1.json').read_text())
    index=[dict(dataset=d,fold=str(i)) for d,n in base['expected_folds'].items() for i in range(n)]
    complete={}
    for method,declared in plan['baselines'].items():
        spec={**declared,'manifest_sha256':'a'*64,'status_sha256':'b'*64}
        done=dict(method=method,job_id=spec['job_id'],source_commit=spec['source'],
                  input_source=base['parents']['input-bundle']['source'],
                  input_manifest_sha256=base['parents']['input-bundle']['manifest_sha256'],protocol_sha256='c'*64)
        folds=[dict(**r,qualified=True) for r in index]
        summary=dict(method=method,metrics=[dict(dataset=d,method=method,folds=n,qualified_folds=n,RMSE=.1)
                                          for d,n in base['expected_folds'].items()])
        complete[method]=dict(spec=spec,done=done,folds=folds,summary=summary)
    return base,plan,complete,index


class DeferredPairedTests(unittest.TestCase):
    def test_only_two_additional_methods_keep_original_2000_draw_statistics_and_main(self):
        args=fixture();before=copy.deepcopy(args[0]);settings,audit=settings_for_completed(*args)
        self.assertEqual(args[0],before)
        self.assertEqual(settings['comparators'],['bayesprism-full-rna','blend-emmap-full-rna'])
        self.assertEqual(set(settings['parents']),set(BASE_PARENTS)|set(args[1]['baselines']))
        self.assertEqual(settings['replay_RMSE']['shared_count4'],before['replay_RMSE']['shared_count4'])
        for k in ['seed','expected_folds','sensitivity_repeats','replay_tolerance']:
            self.assertEqual(settings[k],before[k])
        self.assertTrue(all(v['qualified_folds']==34 for v in audit.values()))

    def test_missing_comparator_or_fold_and_duplicate_fold_rejected(self):
        args=fixture();args[2].pop('bayesprism-full-rna')
        with self.assertRaises(ValueError):settings_for_completed(*args)
        for duplicate in (False,True):
            args=fixture();rows=args[2]['bayesprism-full-rna']['folds'];rows.pop()
            if duplicate:rows.append(copy.deepcopy(rows[0]))
            with self.assertRaisesRegex(ValueError,'original34'):settings_for_completed(*args)

    def test_failed_fits_keep_full_denominator_and_null_replay(self):
        args=fixture();data=args[2]['bayesprism-full-rna'];data['folds'][0]['qualified']=False
        with self.assertRaisesRegex(ValueError,'failed-fold'):settings_for_completed(*args)
        data['summary']['metrics'][0].update(qualified_folds=15,RMSE=None)
        settings,audit=settings_for_completed(*args)
        self.assertIsNone(settings['replay_RMSE']['bayesprism-full-rna']['kang'])
        self.assertEqual(audit['bayesprism-full-rna']['qualified_folds'],33)
        self.assertEqual(len(data['folds']),34)

    def test_changed_producer_inputs_method_or_missing_pin_rejected(self):
        for section,key in [('spec','source'),('spec','job_id'),('spec','status_sha256'),
                            ('spec','manifest_sha256'),('done','input_source'),('done','input_manifest_sha256'),
                            ('done','protocol_sha256'),('done','source_commit'),('done','job_id'),('done','method')]:
            args=fixture();args[2]['bayesprism-full-rna'][section][key]='changed'
            with self.assertRaises(ValueError):settings_for_completed(*args)

    def test_ambiguous_qualification_and_nonfinite_score_rejected(self):
        args=fixture();args[2]['bayesprism-full-rna']['folds'][0]['qualified']=1
        with self.assertRaises(ValueError):settings_for_completed(*args)
        args=fixture();args[2]['bayesprism-full-rna']['summary']['metrics'][0]['RMSE']=float('nan')
        with self.assertRaises(ValueError):settings_for_completed(*args)

    def test_cli_refuses_missing_slurm_and_wrong_source_before_request_read(self):
        env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None)
        args=[sys.executable,'scripts/paired_analysis/deferred.py','--request','missing',
              '--request-sha256','0'*64,'--storage-root','missing','--run-id','test','--expected-source','a'*40]
        for wrong_source in (False,True):
            if wrong_source:env.update(SLURM_JOB_ID='1',EMFM_JOB_SOURCE_COMMIT='b'*40)
            r=subprocess.run(args,env=env,capture_output=True,encoding='utf-8',timeout=20)
            self.assertNotEqual(r.returncode,0);self.assertIn('Slurm and exact source',r.stderr)


if __name__=='__main__':unittest.main()
