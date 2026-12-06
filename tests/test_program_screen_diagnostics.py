import copy
import unittest
from emfm.evaluation.program_screen.diagnose import diagnose_predictions


class DiagnosticTests(unittest.TestCase):
    def fixture(self):
        rows=[];fits=[]
        for donor in ['a','b']:
            for condition in ['ctrl','stim']:
                case=donor+'|'+condition
                for method,error in [('known_condition',.1),('shared_convex',.05)]:
                    for solver,extra in [('em',.001),('direct',0.)]:
                        fit_id=case+'|'+method+'|'+solver
                        row={'fit_id':fit_id,'case_id':case,'donor':donor,'condition':condition,'method':method,'solver':solver,
                             'prediction':[.3+error+extra,.3-error-extra,.4],'UMI_source_truth':[.3,.3,.4],
                             'negative_log_score_per_read':1.+extra,'converged':not(donor=='a' and solver=='em'),
                             'reused_fixed_condition_fit':False}
                        rows.append(row)
                        fits.append({'fit_id':fit_id,'converged':row['converged'],'status':'tiny','response':.5,'information':{},'iterations':10})
        return rows,fits,['CD4 T cells','CD8 T cells','B cells']

    def test_lineage_cancellation_solver_pairs_donor_units_and_failed_gates(self):
        rows,fits,types=self.fixture();result=diagnose_predictions(rows,fits,types)
        self.assertEqual((result['cases'],result['biological_units'],result['actual_fits']),(4,2,16))
        known=next(x for x in result['per_type_and_lineage'] if x['method']=='known_condition' and x['solver']=='direct')
        self.assertAlmostEqual(known['lineage_diagnostics']['T_cells']['sum_RMSE'],0.)
        self.assertAlmostEqual(known['lineage_diagnostics']['T_cells']['within_difference_RMSE'],.2)
        numeric=result['same_model_solver_pairs'][0]
        self.assertEqual(numeric['returned_pairs'],4)
        self.assertAlmostEqual(numeric['pairs'][0]['maximum_composition_difference'],.001)
        paired=next(x for x in result['donor_paired_comparisons'] if x['solver']=='direct')
        self.assertTrue(all(x['candidate_minus_reference_MSE']<0 for x in paired['donors']))
        expected_failed={condition+'|'+method+'|em' for condition in ['a|ctrl','a|stim'] for method in ['known_condition','shared_convex']}
        self.assertEqual({item['fit_id'] for item in result['failed_convergence_gates']},expected_failed)

    def test_exception_prediction_keeps_original_case_and_pair_denominators(self):
        rows,fits,types=self.fixture()
        rows[0]['prediction']=None
        fits[0]={'fit_id':fits[0]['fit_id'],'status':'fit_exception','converged':False,'error':'deliberate tiny failure'}
        result=diagnose_predictions(rows,fits,types)
        known=next(x for x in result['per_type_and_lineage'] if x['method']=='known_condition' and x['solver']=='em')
        self.assertEqual((known['expected_cases'],known['feasible_cases']),(4,3))
        numeric=next(x for x in result['same_model_solver_pairs'] if x['method']=='known_condition')
        self.assertEqual((numeric['expected_pairs'],numeric['returned_pairs']),(4,3))
        self.assertTrue(any(item['status']=='fit_exception' for item in result['failed_convergence_gates']))

    def test_different_truth_axes_or_duplicate_rows_are_rejected(self):
        rows,fits,types=self.fixture()
        bad=copy.deepcopy(rows);bad[0]['UMI_source_truth']=[.4,.3,.3]
        with self.assertRaises(ValueError):diagnose_predictions(bad,fits,types)
        with self.assertRaises(ValueError):diagnose_predictions(rows+[rows[0]],fits,types)


if __name__=='__main__':unittest.main()
