import inspect,json,os,subprocess,sys,tempfile,unittest
from pathlib import Path
import numpy as np
from emfm.evaluation.state_mixture.summary import grid_area,prediction_drift,half_response_agreement,summarize_state_mixture
from emfm.evaluation.fixed_rna_mechanism.figures import plot_curves


def fixture(fail=False):
    settings={'donors':['d0','d1'],'strengths':[0,.25,.5,.75,1],'noise_seeds':[11],
        'methods':['ours','baseline'],'scenarios':['heldout_state_mixture']};rows=[]
    for donor in settings['donors']:
        for rho in settings['strengths']:
            for method,coefficient in [('ours',.1),('baseline',.2)]:
                good=not(fail and donor=='d0' and method=='ours' and rho==.5)
                prediction=[.5+coefficient*rho,.5-coefficient*rho] if good else None
                rows.append({'donor':donor,'scenario':'heldout_state_mixture','strength':rho,'noise_seed':11,
                    'method':method,'qualified':good,'MSE':coefficient**2*rho**2 if good else None,
                    'prediction':prediction,'truth':[.5,.5],'actual_type_counts':[50,50],'status':'valid' if good else 'failed'})
    return rows,settings


class StateMixtureSummaryTests(unittest.TestCase):
    def test_complete_grid_area_known_exact_trapezoids_missing_and_nonfinite(self):
        x=[0,.25,.5,.75,1]
        self.assertAlmostEqual(grid_area(x,[0,.25,.5,.75,1]),.5)
        self.assertAlmostEqual(grid_area(x,[1,1,1,1,1]),1)
        self.assertIsNone(grid_area(x,[0,.2,None,.6,.8]))
        with self.assertRaises(ValueError):grid_area(x,[0,.1,float('nan'),.3,.4])
        with self.assertRaises(ValueError):grid_area([0,.5,1],[0,.5,1])

    def test_drift_tracks_false_composition_change_and_keeps_all_donors(self):
        rows,settings=fixture();curves,pairs=prediction_drift(rows,settings)
        self.assertEqual(len(curves),10);self.assertEqual(len(pairs),20)
        for row in curves:
            expected=(.2 if row['method']=='ours' else .4)*row['strength']
            self.assertAlmostEqual(row['donor_macro_L1_drift'],expected)
            self.assertEqual(row['qualified_pairs'],2);self.assertFalse(row['successful_subset_score_produced'])
        self.assertTrue(all(r['true_type_RNA_change']==0 for r in pairs))

    def test_failures_changed_truth_quota_duplicate_or_missing_cannot_form_valid_curve(self):
        rows,settings=fixture(True);curves,pairs=prediction_drift(rows,settings)
        failed=next(r for r in curves if r['method']=='ours' and r['strength']==.5)
        self.assertIsNone(failed['donor_macro_L1_drift']);self.assertEqual(failed['qualified_pairs'],1)
        for broken in [rows[:-1],[*rows,rows[0]]]:
            with self.assertRaises(ValueError):prediction_drift(broken,settings)
        rows,settings=fixture();rows[3]['truth']=[.6,.4]
        with self.assertRaisesRegex(ValueError,'fixed'):prediction_drift(rows,settings)
        rows,settings=fixture();rows[3]['actual_type_counts']=[60,40]
        with self.assertRaisesRegex(ValueError,'fixed'):prediction_drift(rows,settings)

    def test_measured_half_agreement_all_genes_and_constant_response_undefined(self):
        first=np.array([[1,0],[0,0],[-1,0]],float);second=first*2
        rows=half_response_agreement(first,second,['a','b'],'d0')
        self.assertAlmostEqual(rows[0]['gene_log2_response_Pearson'],1)
        self.assertIsNone(rows[1]['gene_log2_response_Pearson']);self.assertIsNone(rows[0]['p_value_or_population_CI'])
        self.assertEqual(rows[0]['panel_genes'],3);self.assertTrue(rows[0]['all_panel_genes_retained'])

    def test_complete_tiny_producer_flow_preserves_failure_in_areas(self):
        for fail in [False,True]:
            rows,settings=fixture(fail)
            with tempfile.TemporaryDirectory() as directory:
                root=Path(directory);parents=[]
                for donor in settings['donors']:
                    p=root/donor;p.mkdir();parents.append(p)
                    (p/'summary.json').write_text(json.dumps({'donor':donor}))
                    (p/'query-results.json').write_text(json.dumps([r for r in rows if r['donor']==donor]))
                    (p/'input-audit.json').write_text(json.dumps({'response_half_not_used_for_generation':True,
                        'learned_programs_not_used_for_generation':True,'independent_cell_split':[{'disjoint':True}],'types':['a','b']}))
                    a=np.array([[1,.4],[0,-.3],[-1,.2]])
                    np.savez_compressed(p/'generation-arrays.npz',response_half_log2_direction=a,validation_half_log2_direction=a*2)
                output=root/'output';output.mkdir();summary=summarize_state_mixture(parents,settings,output)
                ours=next(r for r in summary['full_range_areas'] if r['method']=='ours')
                if fail:
                    self.assertIsNone(ours['integrated_MSE']);self.assertIsNone(ours['integrated_L1_prediction_drift'])
                else:
                    self.assertAlmostEqual(ours['integrated_MSE'],.0034375)
                    self.assertAlmostEqual(ours['integrated_L1_prediction_drift'],.1)
                self.assertEqual(summary['method_rows'],20);self.assertFalse(summary['nominal_confidence_intervals'])
                self.assertTrue(summary['all_original_query_type_RNA_quotas_verified_fixed'])

    def test_scientific_cli_guard_and_original_plot_label_default(self):
        env=os.environ.copy();env.pop('SLURM_JOB_ID',None);env.pop('EMFM_JOB_SOURCE_COMMIT',None)
        command=[sys.executable,'scripts/state_mixture/summarize.py','--layout','absent','--layout-sha256','a'*64,
            '--storage-root','absent','--run-id','tiny','--expected-source','a'*40]
        p=subprocess.run(command,env=env,capture_output=True,encoding='utf-8')
        self.assertNotEqual(p.returncode,0);self.assertIn('require Slurm',p.stderr)
        self.assertEqual(inspect.signature(plot_curves).parameters['x_label'].default,'Expression perturbation strength')


if __name__=='__main__':unittest.main()
