import os,subprocess,sys,unittest
from emfm.evaluation.efficiency.environment import worker_temp_path


class TemporaryPathTests(unittest.TestCase):
    def test_short_unique_job_root_reserves_room_for_actual_listener_suffix(self):
        path=worker_temp_path('/tmp/emfm-e-123456-abcd1234',239)
        self.assertEqual(path,'/tmp/emfm-e-123456-abcd1234/t0239')
        self.assertLess(len((path+'/pymp-12345678/listener-12345678').encode('utf-8')),108)

    def test_long_persistent_or_traversal_tmp_paths_are_rejected(self):
        for root in ['/data/users/task/runs/long/result/trial/temporary','/tmp/other-project','relative/emfm-e-1','/tmp/emfm-e-1/../emfm-e-2','/tmp/emfm-e-'+('a'*60)]:
            with self.assertRaises(ValueError):worker_temp_path(root,0)
        for value in [-1,True,100000]:
            with self.assertRaises(ValueError):worker_temp_path('/tmp/emfm-e-1-abcd',value)

    def test_socket_budget_uses_UTF8_bytes_instead_of_characters(self):
        with self.assertRaises(ValueError):worker_temp_path('/tmp/emfm-e-'+('细胞'*8),1)

    def test_actual_torch_probe_is_guarded_by_slurm_before_import_or_work(self):
        env={**os.environ,'PYTHONPATH':'src'};env.pop('SLURM_JOB_ID',None)
        r=subprocess.run([sys.executable,'scripts/efficiency/ipc_probe.py','--expected-source','a'*40],env=env,capture_output=True,encoding='utf-8',timeout=20)
        self.assertNotEqual(r.returncode,0);self.assertIn('Slurm and exact source',r.stderr)


if __name__=='__main__':unittest.main()
