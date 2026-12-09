import copy
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from emfm.data.download import sha256_file
from emfm.evaluation.state_mixture.completion import completed_donor_layout


class CompleteMechanismContinuationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.repo = self.root / 'repository'
        (self.repo / 'logs').mkdir(parents=True)
        self.storage = self.root / 'storage'
        self.code = Path(__file__).resolve().parents[1]
        self.plan = self.code / 'configs/deconvolution-state-mixture-strong-blend-v1.json'
        self.donors = json.loads(self.plan.read_text())['donors']
        self.protocol = sha256_file(self.plan)
        self.roster = {}
        for i, donor in enumerate(self.donors):
            folder = self.storage / 'runs/deconvolution-state-mixture' / donor
            folder.mkdir(parents=True)
            job = str(7000 + i)
            status = self.repo / 'logs' / ('job-' + job + '-status.json')
            payload = folder / 'synthetic.json'
            payload.write_text('{"tiny_software_fixture":true}')
            done = dict(complete=True, source_commit='a' * 40, job_id=job,
                donor=donor, protocol_sha256=self.protocol,
                artifacts={payload.name: dict(size=payload.stat().st_size, sha256=sha256_file(payload))})
            (folder / 'completed.json').write_text(json.dumps(done))
            status.write_text(json.dumps(dict(source_commit='a' * 40, job_id=job, exit_code=0)))
            self.roster[donor] = dict(directory=str(folder), status=str(status),
                                      job_id=job, source='a' * 40)

    def resolve(self):
        return completed_donor_layout(self.roster, self.donors, storage_root=self.storage,
                                      repository=self.repo, protocol=self.protocol)

    def mutate(self, filename, change):
        spec = self.roster[self.donors[0]]
        p = Path(spec['status']) if filename == 'status' else Path(spec['directory']) / filename
        content = json.loads(p.read_text())
        change(content)
        p.write_text(json.dumps(content))

    def test_all_eight_exact_terminal_jobs_freeze_actual_hashes_without_changing_roster(self):
        old = copy.deepcopy(self.roster)
        result = self.resolve()
        self.assertEqual(list(result), self.donors)
        self.assertEqual(self.roster, old)
        for donor, spec in result.items():
            self.assertEqual(spec['manifest_sha256'], sha256_file(Path(spec['directory']) / 'completed.json'))
            self.assertEqual(spec['status_sha256'], sha256_file(Path(spec['status'])))
            self.assertEqual(spec['source'], self.roster[donor]['source'])

    def test_missing_donor_or_reused_job_is_rejected(self):
        donor = self.donors[0]
        saved = self.roster.pop(donor)
        with self.assertRaises(ValueError): self.resolve()
        self.roster[donor] = saved
        self.roster[self.donors[1]]['job_id'] = saved['job_id']
        with self.assertRaises(ValueError): self.resolve()

    def test_failed_missing_or_wrong_source_status_never_yields_a_subset(self):
        p = Path(self.roster[self.donors[0]]['status'])
        old = p.read_text()
        for field, value in [('exit_code', 1), ('source_commit', 'b' * 40), ('job_id', '9999')]:
            self.mutate('status', lambda x: x.update({field: value}))
            with self.assertRaises(ValueError): self.resolve()
            p.write_text(old)
        p.unlink()
        with self.assertRaises(FileNotFoundError): self.resolve()

    def test_wrong_donor_protocol_or_declared_job_is_rejected(self):
        p = Path(self.roster[self.donors[0]]['directory']) / 'completed.json'
        old = p.read_text()
        for field, value in [('donor', 'other'), ('protocol_sha256', 'changed'), ('complete', False)]:
            self.mutate('completed.json', lambda x: x.update({field: value}))
            with self.assertRaises(ValueError): self.resolve()
            p.write_text(old)
        self.roster[self.donors[0]]['job_id'] = 7000
        with self.assertRaises(ValueError): self.resolve()

    def test_corrupted_artifact_is_rejected_before_layout_return(self):
        p = Path(self.roster[self.donors[-1]]['directory']) / 'synthetic.json'
        p.write_text('corrupted')
        with self.assertRaises(ValueError): self.resolve()

    def test_foreign_path_and_mixed_source_are_rejected(self):
        donor = self.donors[0]
        old = copy.deepcopy(self.roster[donor])
        self.roster[donor]['directory'] = str(self.root / 'unowned')
        with self.assertRaises(ValueError): self.resolve()
        self.roster[donor] = old
        self.mutate('status', lambda x: x.update(source_commit='b' * 40))
        self.mutate('completed.json', lambda x: x.update(source_commit='b' * 40))
        self.roster[donor]['source'] = 'b' * 40
        with self.assertRaisesRegex(ValueError, 'source-version'): self.resolve()

    def test_cli_guard_runs_before_any_actual_data_read(self):
        args = []
        for name in ['roster', 'roster-sha256', 'original-layout', 'original-layout-sha256',
                     'storage-root', 'expected-source', 'run-id']:
            args += ['--' + name, 'absent']
        env = os.environ.copy()
        env.pop('SLURM_JOB_ID', None)
        env.pop('EMFM_JOB_SOURCE_COMMIT', None)
        command = [sys.executable, str(self.code / 'scripts/state_mixture/summarize_blend_after_complete.py'), *args]
        run = subprocess.run(command, env=env, capture_output=True, text=True)
        self.assertEqual(run.returncode, 2)
        self.assertIn('require Slurm and exact source', run.stderr)

    def test_continuation_passes_frozen_full_layout_to_unchanged_replay_summary(self):
        script = self.code / 'scripts/state_mixture/summarize_blend_after_complete.py'
        spec = importlib.util.spec_from_file_location('mechanism_completion_entry', script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        roster = self.root / 'roster.json'
        roster.write_text(json.dumps(self.roster))
        output = self.storage / 'continuation-fixture'
        output.mkdir()
        arguments = [str(script), '--roster', str(roster), '--roster-sha256', sha256_file(roster),
            '--original-layout', 'original-frozen.json', '--original-layout-sha256', 'old-digest',
            '--storage-root', str(self.storage), '--expected-source', 'c' * 40,
            '--run-id', 'complete-eight', '--plots']
        with (patch.object(sys, 'argv', arguments),
              patch.dict(os.environ, SLURM_JOB_ID='8000', EMFM_JOB_SOURCE_COMMIT='c' * 40),
              patch.object(module.Path, 'cwd', return_value=self.repo),
              patch('emfm.infrastructure.persistent_workspace.validated_persistent_root', return_value=self.storage),
              patch('emfm.infrastructure.persistent_workspace.persistent_task_output', return_value=(output, {})),
              patch.object(module.subprocess, 'run') as child):
            child.side_effect = subprocess.CalledProcessError(1, 'replay-summary')
            with self.assertRaises(subprocess.CalledProcessError):
                module.main()
            self.assertFalse((output / 'completed.json').exists())
            child.side_effect = None
            module.main()
        command = child.call_args.args[0]
        self.assertEqual(Path(command[1]).name, 'summarize_blend.py')
        frozen = Path(command[command.index('--layout') + 1])
        self.assertEqual(set(json.loads(frozen.read_text())), set(self.donors))
        self.assertEqual(command[command.index('--layout-sha256') + 1], sha256_file(frozen))
        self.assertEqual(command[command.index('--original-layout-sha256') + 1], 'old-digest')
        self.assertIn('--plots', command)
        self.assertEqual(child.call_args.kwargs, {'check': True})
        done = json.loads((output / 'completed.json').read_text())
        self.assertTrue(done['no_refits'])
        self.assertTrue(done['all_producer_artifacts_audited'])
        self.assertEqual(done['original_donors'], self.donors)


if __name__ == '__main__':
    unittest.main()
