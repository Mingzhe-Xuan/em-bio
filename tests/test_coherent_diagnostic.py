import unittest
from emfm.evaluation.coherent_reference_cone.diagnostic import summarize_fit_records


class CoherentDiagnosticTests(unittest.TestCase):
    def test_distinguishes_rank_unmet_gap_and_rejected_proposal_without_truth(self):
        rows=[{'geometry':'g','sample_id':str(i),'method':'shared_affine','fit':{'converged':False,'status':'failed','attempts':[{'fit':{
            'status':'direct_proposal_complete','stationarity':{'theta_gap':.1,'context_gap':2e-6,'context_certificate_valid':True},
            'identification':{'local_type_identified':False},'optimizer_trials':[{'accepted':False,'rejection':'physical constraint'}]}}]}} for i in range(2)]
        out=summarize_fit_records(rows);entry=out['methods']['shared_affine'];self.assertEqual(entry['records'],2);self.assertEqual(entry['qualified'],0)
        self.assertEqual(entry['examples'][0]['attempts'][0]['theta_gap'],.1);self.assertFalse(entry['examples'][0]['attempts'][0]['type_rank']);self.assertFalse(out['query_truth_used'])
        self.assertEqual(out['new_fits'],0);self.assertFalse(out['accuracy_or_full_benchmark_claim'])
        with self.assertRaises(ValueError):summarize_fit_records(rows+rows[:1])

    def test_empty_or_nonfinite_diagnostics_reject(self):
        with self.assertRaises(ValueError):summarize_fit_records([])
        with self.assertRaises(ValueError):summarize_fit_records([{'sample_id':'a','method':'m','fit':{'converged':False,'status':'bad','stationarity':{'theta_gap':float('nan')}}}])


if __name__=='__main__':unittest.main()
