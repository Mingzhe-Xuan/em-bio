import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import numpy as np
from emfm.evaluation.localized_program_capacity import diagnose_capacity


def fixture():
    plan=json.loads(Path('configs/deconvolution-localized-program-capacity-v1.json').read_text());plan.update(expected_pools=4,expected_parent_prediction_rows=28)
    plan['datasets']={d:{'expected_pools':2,'expected_donors':2,'minimum_converged_pools':2,'required_improved_donors':2} for d in ['kang','baron']}
    cases=[];events=[];audits=[];scores=[];rows=[]
    weights={'stable':[.5,.5],'old_log_context':[.42,.58],'full4':[.4,.6],'source_local_0':[.3,.7],'source_local_1':[.6,.4],
        'random_local_0':[.45,.55],'random_local_1':[.65,.35]}
    alias={'raw_free':'stable','old_log_context':'old_log_context','program_4':'full4','localized_cv':'source_local_1','localized_in_sample':'source_local_0',
        'random_localized_cv':'stable','random_localized_in_sample':'random_local_0'}
    for dataset in plan['datasets']:
        for i in range(2):
            info={'dataset':dataset,'case_id':'d'+str(i)+'|ctrl','donor':'d'+str(i),'condition':'ctrl','types':['a','b']};truth=np.array([.3,.7]);cases.append({**info,'truth':truth})
            catalogue=[{'name':'stable','eligible':True},{'name':'local_0','eligible':True},{'name':'local_1','eligible':True},{'name':'local_2','eligible':False,'reason':'singleton'}]
            audits.append({**info,'catalogues':{'source':copy.deepcopy(catalogue),'random':copy.deepcopy(catalogue)}})
            for name,p in weights.items():events.append({**info,'stage':'full_panel','candidate':name,'fit':{'converged':True,'weights':p}})
            for family in ['source','random']:
                for name,loss in [('stable',1.2),('local_0',1.4),('local_1',1.)]:
                    for fold in [0,1]:scores.append({**info,'family':family,'candidate':name,'fold':fold,'validation_counts':10,'loss_sum':10*loss})
            for method in plan['parent_methods']:
                p=np.array(weights[alias[method]]);selected='stable' if alias[method]=='stable' else alias[method].removeprefix('source_').removeprefix('random_')
                rows.append({**info,'method':method,'converged':True,'prediction':p,'MSE':float(np.mean((p-truth)**2)),
                    'UMI_source_truth':truth,'selected_candidate':selected,'attempt_wall_seconds':0.})
    return cases,events,audits,scores,rows,plan


class LocalizedCapacityTests(unittest.TestCase):
    def test_truth_using_oracle_bound_and_predictive_risk_counterexample(self):
        result=diagnose_capacity(*fixture());summary=result['summary'];case=result['case_diagnostics'][0]
        self.assertEqual(summary['oracle_rows'],12);self.assertTrue(summary['all_lower_bound_orderings_validated']);self.assertTrue(summary['query_truth_used_for_diagnostic_only'])
        self.assertEqual(case['oracle_choices']['source_local_oracle']['selected_candidate'],'local_0')
        self.assertAlmostEqual(case['selection_regret']['source']['fraction_MSE_regret'],.09)
        self.assertFalse(case['oracle_choices']['source_local_oracle']['inference_method']);self.assertFalse(summary['changes_to_original_primary'])
        self.assertEqual(len(case['candidate_errors_and_predictive_scores']),8)
        self.assertTrue(all(row['diagnostic_only'] and not row['actual_inference_gate_rescued'] for row in summary['capacity_checks']))
        self.assertFalse(any('passes_development_gate' in row for row in summary['capacity_checks']))

    def test_failed_eligible_candidate_does_not_become_partial_best_oracle(self):
        values=list(fixture());cases,events,audits,scores,rows,plan=values
        for event in events:
            if event['candidate']=='source_local_1':event['fit']['converged']=False
        for row in rows:
            if row['method'] in ['localized_cv','localized_in_sample']:row.update(converged=False,prediction=None,MSE=None)
        result=diagnose_capacity(*values)
        self.assertTrue(all(c['oracle_choices']['source_local_oracle']['MSE'] is None for c in result['case_diagnostics']))
        self.assertTrue(all(not g['passes_capacity_threshold'] for g in result['summary']['capacity_checks'] if g['oracle_method']=='source_local_oracle'))

    def test_missing_duplicate_scores_or_candidates_are_not_silently_dropped(self):
        for mode in ['missing_fit','duplicate_fit','missing_score']:
            values=list(fixture())
            if mode=='missing_fit':values[1]=[e for e in values[1] if not(e['dataset']=='kang' and e['case_id']=='d0|ctrl' and e['candidate']=='source_local_0')]
            if mode=='duplicate_fit':values[1].append(values[1][0])
            if mode=='missing_score':values[3].pop()
            with self.subTest(mode=mode),self.assertRaises(ValueError):diagnose_capacity(*values)

    def test_wrong_target_or_invalid_simplex_and_control_replay_fail(self):
        for mode in ['wrong_mse','simplex','control']:
            values=list(fixture())
            if mode=='wrong_mse':values[4][0]['MSE']+=.1
            if mode=='simplex':next(e for e in values[1] if e['candidate']=='source_local_0')['fit']['weights']=[1.,1.]
            if mode=='control':next(e for e in values[1] if e['candidate']=='stable')['fit']['weights']=[.6,.4]
            with self.subTest(mode=mode),self.assertRaises(ValueError):diagnose_capacity(*values)

    def test_real_diagnostic_CLI_requires_Slurm(self):
        env={k:v for k,v in os.environ.items() if k not in ('SLURM_JOB_ID','EMFM_JOB_SOURCE_COMMIT')}
        args=[sys.executable,'scripts/localized_program_capacity/run.py','--parent-input','/missing','--parent-status','/missing','--storage-root','/missing','--run-id','tiny','--expected-source','a'*40]
        result=subprocess.run(args,env=env,capture_output=True,text=True);self.assertEqual(result.returncode,2);self.assertIn('require Slurm',result.stderr)


if __name__=='__main__':unittest.main()
