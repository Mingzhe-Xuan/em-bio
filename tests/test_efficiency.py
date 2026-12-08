from pathlib import Path
import json,sys,tempfile,unittest
from emfm.evaluation.efficiency.telemetry import StageRecorder,tree_rss_bytes,TreeSampler,measure_process


class FakeCuda:
    def __init__(self,events):self.events=events
    def synchronize(self):self.events.append('sync')
    def reset_peak_memory_stats(self):self.events.append('reset')
    def max_memory_allocated(self):return 1234
    def max_memory_reserved(self):return 5678


class EfficiencyTests(unittest.TestCase):
    def test_stage_synchronizes_before_timer_and_after_work_then_records_absolute_peaks(self):
        events=[];ticks=iter([10.,13.])
        def clock():events.append('clock');return next(ticks)
        recorder=StageRecorder(cuda=FakeCuda(events),clock=clock,sampler_factory=None)
        with recorder.stage('query'):events.append('work')
        self.assertEqual(events,['sync','reset','clock','work','sync','clock'])
        row=recorder.records[0];self.assertEqual(row['wall_seconds'],3)
        self.assertEqual(row['peak_cuda_allocated_bytes'],1234);self.assertEqual(row['peak_cuda_reserved_bytes'],5678)
        self.assertTrue(row['complete']);self.assertTrue(row['cuda_synchronized_at_boundaries'])

    def test_stage_failure_is_retained_reraised_and_does_not_poison_next_stage(self):
        recorder=StageRecorder(sampler_factory=None)
        with self.assertRaisesRegex(ValueError,'original failure'):
            with recorder.stage('failed'):raise ValueError('original failure')
        with recorder.stage('next'):pass
        self.assertFalse(recorder.records[0]['complete']);self.assertIn('original failure',recorder.records[0]['error'])
        self.assertTrue(recorder.records[1]['complete'])

    def test_nested_stages_rejected_to_avoid_resetting_outer_gpu_peak(self):
        recorder=StageRecorder(sampler_factory=None)
        with recorder.stage('outer'):
            with self.assertRaises(ValueError):
                with recorder.stage('inner'):pass
        self.assertEqual(len(recorder.records),1)

    def test_gpu_boundary_failure_stops_sampler_and_remains_failed(self):
        events=[]
        class Cuda(FakeCuda):
            def synchronize(self):
                if events:raise RuntimeError('GPU boundary failed')
                events.append('initial sync')
            def reset_peak_memory_stats(self):pass
        class Monitor:
            def __init__(self,pid):pass
            def start(self):return self
            def stop(self):events.append('monitor stopped');return {}
        recorder=StageRecorder(cuda=Cuda(events),sampler_factory=Monitor)
        with self.assertRaisesRegex(RuntimeError,'GPU boundary failed'):
            with recorder.stage('query'):pass
        self.assertIn('monitor stopped',events);self.assertFalse(recorder.records[0]['complete'])
        self.assertIsNone(recorder.records[0]['peak_cuda_allocated_bytes']);self.assertFalse(recorder.active)

    def test_process_tree_rss_sums_current_owned_descendants_once_and_handles_exit_race(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            for pid,resident,children in [(11,10,'12 13'),(12,4,'14'),(13,3,'14'),(14,2,'')]:
                p=root/str(pid);(p/'task'/str(pid)).mkdir(parents=True)
                (p/'statm').write_text('100 '+str(resident)+' 0')
                (p/'task'/str(pid)/'children').write_text(children)
            self.assertEqual(tree_rss_bytes(11,proc=root,page_size=4096),19*4096)
            (root/'11/task/15').mkdir();(root/'11/task/15/children').write_text('14')
            self.assertEqual(tree_rss_bytes(11,proc=root,page_size=4096),19*4096)
            (root/'14/statm').unlink()
            self.assertEqual(tree_rss_bytes(11,proc=root,page_size=4096),17*4096)
        with self.assertRaises(ValueError):tree_rss_bytes(-1)

    def test_sampler_records_interval_shared_page_and_sampling_limit_labels(self):
        samples=iter([10,30,20]);sampler=TreeSampler(11,read=lambda _:next(samples))
        sampler.sample();sampler.sample();result=sampler.stop()
        self.assertEqual(result['sampled_process_tree_peak_RSS_bytes'],30)
        self.assertEqual(result['process_tree_RSS_sample_count'],3)
        self.assertTrue(result['between_sample_peaks_may_be_missed']);self.assertTrue(result['shared_pages_may_be_counted_repeatedly'])

    def test_failed_sampler_does_not_report_zero_as_peak(self):
        def broken(pid):raise OSError('synthetic proc failure')
        result=TreeSampler(11,read=broken).stop()
        self.assertIsNone(result['sampled_process_tree_peak_RSS_bytes']);self.assertIn('synthetic proc failure',result['sampler_error'])

    def test_fresh_process_includes_startup_and_retains_nonzero_status_and_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);out=root/'out';err=root/'err'
            result=measure_process([sys.executable,'-c',"print('fresh');raise SystemExit(7)"],stdout=out,stderr=err,timeout=10,sampler_factory=None)
            self.assertEqual(result['exit_code'],7);self.assertFalse(result['complete']);self.assertFalse(result['timed_out'])
            self.assertIn('fresh',out.read_text());self.assertGreater(result['wall_seconds_including_process_startup'],0)
            with self.assertRaises(FileExistsError):
                measure_process([sys.executable,'-c','pass'],stdout=out,stderr=root/'err2',timeout=10,sampler_factory=None)

    def test_timeout_is_censored_and_owned_process_reaped(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            result=measure_process([sys.executable,'-c','import time;time.sleep(10)'],stdout=root/'out',stderr=root/'err',timeout=.1,sampler_factory=None)
        self.assertTrue(result['timed_out']);self.assertFalse(result['complete']);self.assertFalse(result['failed_process_treated_as_fast_success'])


if __name__=='__main__':unittest.main()
