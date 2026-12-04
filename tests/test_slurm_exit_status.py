import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]
BASH=shutil.which('bash') if os.name!='nt' else next((str(p) for p in (Path('F:/Git/bin/bash.exe'),Path('C:/Program Files/Git/bin/bash.exe')) if p.is_file()),None)


@unittest.skipIf(BASH is None,'Git Bash or POSIX bash is needed for wrapper contract tests')
class SlurmExitTests(unittest.TestCase):
    def test_all_wrappers_record_success_failure_and_termination_consistently(self):
        for wrapper,environment in [('slurm_cpu.sh','.venv'),('slurm_fm.sh','.venv-fm'),('slurm_gf.sh','.venv-gf')]:
            for mode,expected in [('success',0),('failure',7),('terminate',143)]:
                with self.subTest(wrapper=wrapper,mode=mode),tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
                    root=Path(directory);(root/'logs').mkdir();python=root/environment/'bin/python';python.parent.mkdir(parents=True)
                    python.write_text('#!/usr/bin/env bash\ncase "$1" in\nsuccess) exit 0;;\nfailure) exit 7;;\nterminate) kill -TERM "$PPID"; exit 0;;\nesac\n',encoding='utf-8');python.chmod(0o755)
                    env=dict(os.environ,SLURM_JOB_ID='synthetic',SLURM_SUBMIT_DIR=root.as_posix(),SLURM_CPUS_PER_TASK='1')
                    process=subprocess.run([BASH,str(ROOT/'scripts'/wrapper),mode],cwd=root,env=env,capture_output=True,text=True,timeout=20)
                    self.assertEqual(process.returncode,expected,process.stderr)
                    result=json.loads((root/'logs/job-synthetic-status.json').read_text())
                    self.assertEqual(result['exit_code'],expected);self.assertEqual(result['job_id'],'synthetic')
                    self.assertEqual(len(result['source_commit']),40);self.assertIn('started_at',result);self.assertIn('finished_at',result)
