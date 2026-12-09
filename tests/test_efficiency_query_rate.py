import copy
import unittest
from emfm.evaluation.efficiency.comparison import summarize_timings


def observations():
    rows=[dict(method='m',dataset='kang',fold='original',mode='cold',repeat=i,accepted=True,
               process=dict(wall_seconds_including_process_startup=10+i,sampled_process_tree_peak_RSS_bytes=100)) for i in range(5)]
    stages=[]
    for i,seconds in enumerate([1,1,1,1,6],1):
        for suffix,elapsed in [('',seconds),('_raw_initialization',.5),('_calibration',.5)]:
            stages.append(dict(stage='warm_query_'+str(i)+suffix,wall_seconds=elapsed,complete=True))
    stages.append(dict(stage='warmup_query',wall_seconds=9999,complete=True))
    rows.append(dict(method='m',dataset='kang',fold='original',mode='warm',repeat=0,accepted=True,
                     process=dict(wall_seconds_including_process_startup=20000,sampled_process_tree_peak_RSS_bytes=100),
                     report=dict(stages=stages)))
    return rows


class QueryRateTests(unittest.TestCase):
    def test_rate_uses_all_five_calls_and_all_charged_stages(self):
        result=summarize_timings(observations())[0]
        self.assertTrue(result['complete']);self.assertEqual(result['warm_timed_queries'],5)
        self.assertEqual(result['warm_query_stage_seconds_total'],15)
        self.assertAlmostEqual(result['warm_serial_queries_per_second'],1/3)
        self.assertEqual(result['warm_query_seconds_median'],2)
        self.assertNotEqual(result['warm_serial_queries_per_second'],1/result['warm_query_seconds_median'])

    def test_any_failed_or_missing_block_censors_entire_rate(self):
        original=observations()
        for rows in [original[:-1],original[:2]+original[3:],copy.deepcopy(original)]:
            if len(rows)==6:rows[0]['accepted']=False
            result=summarize_timings(rows)[0]
            self.assertFalse(result['complete'])
            for key in ['warm_timed_queries','warm_query_stage_seconds_total','warm_serial_queries_per_second']:
                self.assertIsNone(result[key])

    def test_missing_or_incomplete_query_stage_censors_rate(self):
        for incomplete in [True,False]:
            rows=observations()
            if incomplete:rows[-1]['report']['stages'][0]['complete']=False
            else:rows[-1]['report']['stages']=[s for s in rows[-1]['report']['stages'] if not s['stage'].startswith('warm_query_5')]
            self.assertIsNone(summarize_timings(rows)[0]['warm_serial_queries_per_second'])

    def test_zero_time_never_produces_infinite_rate_or_changes_latency(self):
        rows=observations()
        for s in rows[-1]['report']['stages']:s['wall_seconds']=0
        result=summarize_timings(rows)[0]
        self.assertTrue(result['complete']);self.assertEqual(result['warm_query_seconds_median'],0)
        self.assertEqual(result['warm_query_stage_seconds_total'],0);self.assertIsNone(result['warm_serial_queries_per_second'])


if __name__=='__main__':unittest.main()
